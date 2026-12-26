// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::eliminate_outer_join::EliminateOuterJoin;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Column, DFSchema, NullEquality, Result, internal_err};
use datafusion_expr::logical_plan::{Filter, Join, Projection, SubqueryAlias};
use datafusion_expr::utils::{conjunction, split_conjunction_owned};
use datafusion_expr::{Expr, JoinType, LogicalPlan};

/// Removes the NULL-filled rows of an outer join below a join whose equality keys are NULL on
/// those rows, so that the outer join becomes inner, or a full join becomes left or right.
///
/// The join above must drop each row of that input that has no match, and compare its keys
/// with `=`, so a row whose key is NULL never reaches its output. [`EliminateOuterJoin`]
/// decides which inputs of the outer join the keys reject, through casts and strict
/// functions, as it does for a filter over the outer join.
#[derive(Debug, Default)]
pub struct EliminateOuterJoinBelowJoin;

impl OptimizerRule for EliminateOuterJoinBelowJoin {
    fn name(&self) -> &str {
        "eliminate_outer_join_below_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = plan else {
            return Ok(Transformed::no(plan));
        };
        if join.on.is_empty()
            || join.null_equality != NullEquality::NullEqualsNothing
            || join.null_aware
        {
            return Ok(Transformed::no(LogicalPlan::Join(join)));
        }
        // The inputs whose rows without a match the join drops. A mark is NULL only for a
        // null-aware join.
        let (left_drops, right_drops) = join.join_type.on_lr_is_preserved();
        let left = match left_drops {
            true => reject_null_keys(&join.left, join.on.iter().map(|(key, _)| key), config)?,
            false => None,
        };
        let right = match right_drops {
            true => reject_null_keys(&join.right, join.on.iter().map(|(_, key)| key), config)?,
            false => None,
        };
        if left.is_none() && right.is_none() {
            return Ok(Transformed::no(LogicalPlan::Join(join)));
        }
        Ok(Transformed::yes(LogicalPlan::Join(Join {
            left: left.map(Arc::new).unwrap_or(join.left),
            right: right.map(Arc::new).unwrap_or(join.right),
            ..join
        })))
    }
}

fn reject_null_keys<'a>(
    input: &LogicalPlan,
    keys: impl Iterator<Item = &'a Expr>,
    config: &dyn OptimizerConfig,
) -> Result<Option<LogicalPlan>> {
    if !reaches_outer_join(input) {
        return Ok(None);
    }
    match conjunction(keys.map(|key| key.clone().is_not_null())) {
        Some(predicate) => reject_nulls(input, predicate, config),
        None => Ok(None),
    }
}

/// The plan with the outer joins below it changed where `predicate`, which holds on every
/// row of the plan that the join above can output, rejects the rows that they fill with
/// NULLs, or `None` when nothing changes.
///
/// The walk passes filters, projections, aliases and joins, and takes each conjunct into the
/// input of a join that holds all of its columns. An outer join still fills an input with
/// NULLs only when no conjunct over that input is strict in its columns, and such conjuncts
/// change no join below it. The walk stops at a volatile expression, whose values depend on
/// the rows before, and at a column that it does not find in the schema it reads.
fn reject_nulls(
    plan: &LogicalPlan,
    predicate: Expr,
    config: &dyn OptimizerConfig,
) -> Result<Option<LogicalPlan>> {
    let rewritten = match plan {
        LogicalPlan::Filter(filter) => {
            if filter.predicate.is_volatile() {
                return Ok(None);
            }
            let Some(input) = reject_nulls(&filter.input, predicate, config)? else {
                return Ok(None);
            };
            LogicalPlan::Filter(Filter::try_new(filter.predicate.clone(), Arc::new(input))?)
        }
        LogicalPlan::Projection(projection) => {
            if projection.expr.iter().any(Expr::is_volatile) {
                return Ok(None);
            }
            let Some(predicate) = replace_columns(predicate, &projection.schema, |index| {
                projection.expr[index].clone().unalias()
            })?
            else {
                return Ok(None);
            };
            let Some(input) = reject_nulls(&projection.input, predicate, config)? else {
                return Ok(None);
            };
            LogicalPlan::Projection(Projection::try_new_with_schema(
                projection.expr.clone(),
                Arc::new(input),
                Arc::clone(&projection.schema),
            )?)
        }
        LogicalPlan::SubqueryAlias(alias) => {
            let Some(predicate) = replace_columns(predicate, &alias.schema, |index| {
                let (qualifier, field) = alias.input.schema().qualified_field(index);
                Expr::Column(Column::new(qualifier.cloned(), field.name()))
            })?
            else {
                return Ok(None);
            };
            let Some(input) = reject_nulls(&alias.input, predicate, config)? else {
                return Ok(None);
            };
            LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(
                Arc::new(input),
                alias.alias.clone(),
            )?)
        }
        LogicalPlan::Join(join) => match reject_nulls_in_join(join, predicate, config)? {
            Some(join) => LogicalPlan::Join(join),
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some(rewritten))
}

fn reject_nulls_in_join(
    join: &Join,
    predicate: Expr,
    config: &dyn OptimizerConfig,
) -> Result<Option<Join>> {
    let volatile = join.filter.as_ref().is_some_and(Expr::is_volatile)
        || join
            .on
            .iter()
            .any(|(left, right)| left.is_volatile() || right.is_volatile());
    if volatile {
        return Ok(None);
    }
    let join_type = match join.join_type.is_outer() {
        true => eliminate_outer_join(join, predicate.clone(), config)?,
        false => None,
    };
    let (mut left, mut right) = (vec![], vec![]);
    for conjunct in split_conjunction_owned(predicate) {
        let columns = conjunct.column_refs();
        if columns.is_empty() {
            continue;
        }
        let in_left = columns
            .iter()
            .all(|column| join.left.schema().has_column(column));
        let in_right = columns
            .iter()
            .all(|column| join.right.schema().has_column(column));
        match (in_left, in_right) {
            (true, false) => left.push(conjunct),
            (false, true) => right.push(conjunct),
            _ => {}
        }
    }
    let left = match conjunction(left) {
        Some(predicate) if reaches_outer_join(&join.left) => {
            reject_nulls(&join.left, predicate, config)?
        }
        _ => None,
    };
    let right = match conjunction(right) {
        Some(predicate) if reaches_outer_join(&join.right) => {
            reject_nulls(&join.right, predicate, config)?
        }
        _ => None,
    };
    if join_type.is_none() && left.is_none() && right.is_none() {
        return Ok(None);
    }
    Ok(Some(Join {
        left: left.map_or_else(|| Arc::clone(&join.left), Arc::new),
        right: right.map_or_else(|| Arc::clone(&join.right), Arc::new),
        join_type: join_type.unwrap_or(join.join_type),
        ..join.clone()
    }))
}

/// The join type that [`EliminateOuterJoin`] gives the outer join under a filter with the
/// predicate, or `None` when it keeps the type.
fn eliminate_outer_join(
    join: &Join,
    predicate: Expr,
    config: &dyn OptimizerConfig,
) -> Result<Option<JoinType>> {
    let input = Arc::new(LogicalPlan::Join(join.clone()));
    let filtered = LogicalPlan::Filter(Filter::try_new(predicate, input)?);
    let rewritten = EliminateOuterJoin::new().rewrite(filtered, config)?;
    if !rewritten.transformed {
        return Ok(None);
    }
    let LogicalPlan::Filter(filtered) = rewritten.data else {
        return internal_err!("eliminating an outer join must keep the filter over it");
    };
    let LogicalPlan::Join(rewritten) = filtered.input.as_ref() else {
        return internal_err!("eliminating an outer join must keep the join below the filter");
    };
    Ok(Some(rewritten.join_type))
}

/// Whether an outer join lies below the plan through the nodes that [`reject_nulls`] passes.
fn reaches_outer_join(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Filter(Filter { input, .. })
        | LogicalPlan::Projection(Projection { input, .. })
        | LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. }) => reaches_outer_join(input),
        LogicalPlan::Join(join) => {
            join.join_type.is_outer()
                || reaches_outer_join(&join.left)
                || reaches_outer_join(&join.right)
        }
        _ => false,
    }
}

/// The expression with each column replaced by the expression for its index in the schema,
/// or `None` when the schema lacks one of its columns.
fn replace_columns(
    expr: Expr,
    schema: &DFSchema,
    replacement: impl Fn(usize) -> Expr,
) -> Result<Option<Expr>> {
    let mut found = true;
    let expr = expr
        .transform_up(|expr| {
            let Expr::Column(column) = &expr else {
                return Ok(Transformed::no(expr));
            };
            match schema.maybe_index_of_column(column) {
                Some(index) => Ok(Transformed::yes(replacement(index))),
                None => {
                    found = false;
                    Ok(Transformed::no(expr))
                }
            }
        })
        .data()?;
    Ok(found.then_some(expr))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::datasource::provider_as_source;
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion::prelude::{coalesce, random};
    use datafusion_common::tree_node::TreeNodeRecursion;
    use datafusion_expr::{LogicalPlanBuilder, col, lit};

    use super::*;

    fn scan(name: &str) -> Result<LogicalPlanBuilder> {
        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]);
        LogicalPlanBuilder::scan(
            name,
            provider_as_source(Arc::new(EmptyTable::new(Arc::new(schema)))),
            None,
        )
    }

    fn keys(left: &str, right: &str) -> (Vec<Column>, Vec<Column>) {
        (
            vec![Column::from_qualified_name(left)],
            vec![Column::from_qualified_name(right)],
        )
    }

    /// `a` joined with `b` on `k`.
    fn outer(join_type: JoinType) -> Result<LogicalPlanBuilder> {
        scan("a")?.join(scan("b")?.build()?, join_type, keys("a.k", "b.k"), None)
    }

    fn optimize(plan: LogicalPlan) -> Result<LogicalPlan> {
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateOuterJoinBelowJoin)];
        let context = OptimizerContext::new();
        let optimized =
            Optimizer::with_rules(rules.clone()).optimize(plan.clone(), &context, |_, _| {})?;
        assert!(
            optimized
                .schema()
                .logically_equivalent_names_and_types(plan.schema()),
            "{optimized}"
        );
        Ok(optimized)
    }

    /// The join types of the plan, from the top.
    fn join_types(plan: &LogicalPlan) -> Result<Vec<JoinType>> {
        let mut types = vec![];
        plan.apply(|node| {
            if let LogicalPlan::Join(join) = node {
                types.push(join.join_type);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(types)
    }

    #[test]
    fn a_join_on_a_key_that_an_outer_join_fills_makes_it_inner() -> Result<()> {
        for join_type in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::LeftMark,
            JoinType::RightSemi,
        ] {
            let plan = scan("c")?
                .join(
                    outer(JoinType::Left)?.build()?,
                    join_type,
                    keys("c.k", "b.v"),
                    None,
                )?
                .build()?;
            let expected = vec![join_type, JoinType::Inner];
            assert_eq!(join_types(&optimize(plan)?)?, expected, "{join_type}");
        }
        for join_type in [
            JoinType::Inner,
            JoinType::Right,
            JoinType::LeftSemi,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::RightMark,
        ] {
            let plan = outer(JoinType::Right)?
                .join(scan("c")?.build()?, join_type, keys("a.v", "c.k"), None)?
                .build()?;
            let expected = vec![join_type, JoinType::Inner];
            assert_eq!(join_types(&optimize(plan)?)?, expected, "{join_type}");
        }
        Ok(())
    }

    #[test]
    fn a_key_of_the_kept_input_leaves_the_outer_join() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("a.v", "c.k"),
                None,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Left]
        );
        Ok(())
    }

    #[test]
    fn a_join_that_keeps_unmatched_rows_leaves_the_outer_join() -> Result<()> {
        for join_type in [
            JoinType::Left,
            JoinType::LeftAnti,
            JoinType::LeftMark,
            JoinType::Full,
        ] {
            let plan = outer(JoinType::Left)?
                .join(scan("c")?.build()?, join_type, keys("b.v", "c.k"), None)?
                .build()?;
            let expected = vec![join_type, JoinType::Left];
            assert_eq!(join_types(&optimize(plan)?)?, expected, "{join_type}");
        }
        for join_type in [JoinType::Right, JoinType::RightAnti, JoinType::RightMark] {
            let plan = scan("c")?
                .join(
                    outer(JoinType::Left)?.build()?,
                    join_type,
                    keys("c.k", "b.v"),
                    None,
                )?
                .build()?;
            let expected = vec![join_type, JoinType::Left];
            assert_eq!(join_types(&optimize(plan)?)?, expected, "{join_type}");
        }
        Ok(())
    }

    #[test]
    fn null_safe_keys_leave_the_outer_join() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join_detailed(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("b.v", "c.k"),
                None,
                NullEquality::NullEqualsNull,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Left]
        );
        Ok(())
    }

    #[test]
    fn keys_reject_nulls_through_projections_and_filters() -> Result<()> {
        let plan = outer(JoinType::Full)?
            .project(vec![col("a.k"), (col("b.v") + lit(1_i64)).alias("w")])?
            .filter(col("a.k").gt(lit(1_i64)))?
            .join(scan("c")?.build()?, JoinType::Inner, keys("w", "c.k"), None)?
            .build()?;
        // The rows that the full join fills on the side of `b` have a NULL key, and the rows
        // that it fills on the side of `a` stay.
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Right]
        );
        Ok(())
    }

    #[test]
    fn keys_reject_nulls_through_aliases_and_other_joins() -> Result<()> {
        // A derived table with a filter below its projection.
        let plan = outer(JoinType::Left)?
            .filter(col("a.k").gt(lit(1_i64)))?
            .project(vec![col("a.k"), col("b.v")])?
            .alias("t")?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("t.v", "c.k"),
                None,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Inner]
        );
        // An inner join and a left join between the outer join and the join on its key.
        for (middle, expected) in [
            (JoinType::Inner, JoinType::Inner),
            (JoinType::Left, JoinType::Left),
        ] {
            let plan = outer(JoinType::Left)?
                .join(scan("c")?.build()?, middle, keys("a.k", "c.k"), None)?
                .join(
                    scan("d")?.build()?,
                    JoinType::Inner,
                    keys("b.v", "d.k"),
                    None,
                )?
                .build()?;
            assert_eq!(
                join_types(&optimize(plan)?)?,
                vec![JoinType::Inner, expected, JoinType::Inner],
                "{middle}"
            );
        }
        Ok(())
    }

    /// `a` left joined with `b` on `k`, as `t` with the columns `k` of `a` and `v` of `b`.
    fn derived_table() -> Result<LogicalPlan> {
        outer(JoinType::Left)?
            .project(vec![col("a.k"), col("b.v")])?
            .alias("t")?
            .build()
    }

    #[test]
    fn keys_reject_nulls_in_the_filled_input_of_an_outer_join_between() -> Result<()> {
        // `d` joined with `t` on `k`, then `t.v` or `d.v` joined with `c.k`.
        for (middle, key, expected) in [
            (JoinType::Left, "t.v", [JoinType::Inner, JoinType::Inner]),
            (JoinType::Full, "t.v", [JoinType::Right, JoinType::Inner]),
            (JoinType::Full, "d.v", [JoinType::Left, JoinType::Left]),
        ] {
            let plan = scan("d")?
                .join(derived_table()?, middle, keys("d.k", "t.k"), None)?
                .join(scan("c")?.build()?, JoinType::Inner, keys(key, "c.k"), None)?
                .build()?;
            let expected = [vec![JoinType::Inner], expected.to_vec()].concat();
            assert_eq!(join_types(&optimize(plan)?)?, expected, "{middle} {key}");
        }
        Ok(())
    }

    #[test]
    fn a_key_that_is_not_strict_leaves_the_outer_joins() -> Result<()> {
        let plan = scan("d")?
            .join(derived_table()?, JoinType::Left, keys("d.k", "t.k"), None)?
            .join_with_expr_keys(
                scan("c")?.build()?,
                JoinType::Inner,
                (
                    vec![coalesce(vec![col("t.v"), lit(0_i64)])],
                    vec![col("c.k")],
                ),
                None,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Left, JoinType::Left]
        );
        Ok(())
    }

    #[test]
    fn a_key_over_both_inputs_of_a_join_between_leaves_the_outer_join() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("a.k", "c.k"),
                None,
            )?
            .project(vec![(col("b.v") + col("c.v")).alias("w")])?
            .join(scan("d")?.build()?, JoinType::Inner, keys("w", "d.k"), None)?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Inner, JoinType::Left]
        );
        Ok(())
    }

    #[test]
    fn a_volatile_expression_leaves_the_outer_join() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("a.k", "c.k"),
                Some(random().gt(lit(0.5))),
            )?
            .join(
                scan("d")?.build()?,
                JoinType::Inner,
                keys("b.v", "d.k"),
                None,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Inner, JoinType::Left]
        );
        let plan = outer(JoinType::Left)?
            .project(vec![col("b.v"), random().alias("r")])?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("b.v", "c.k"),
                None,
            )?
            .build()?;
        assert_eq!(
            join_types(&optimize(plan)?)?,
            vec![JoinType::Inner, JoinType::Left]
        );
        Ok(())
    }
}
