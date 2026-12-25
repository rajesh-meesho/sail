// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::metadata::FieldMetadata;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Column, NullEquality, Result, ScalarValue};
use datafusion_expr::logical_plan::{Filter, Join, Projection};
use datafusion_expr::utils::{conjunction, split_conjunction_owned};
use datafusion_expr::{Expr, JoinType, LogicalPlan};

use crate::eliminate_sorts::{contains_subquery, is_ambiguous, is_deterministic};
use crate::semi_join_through_join::is_selective_relation;

/// Replaces a filter that keeps the unmatched rows of an outer join, `b.k IS NULL` for an
/// equality key `b.k` of the input that the join fills with NULLs, with an anti join.
///
/// A matched row has a non-NULL key, since the keys are compared with `=`, so the rows that
/// pass are the unmatched rows, and their columns of that input are all NULL. A projection
/// over the anti join gives those columns as typed NULLs, and the other conjuncts of the
/// filter stay above it.
#[derive(Debug, Default)]
pub struct OuterJoinUnmatchedToAntiJoin;

impl OptimizerRule for OuterJoinUnmatchedToAntiJoin {
    fn name(&self) -> &str {
        "outer_join_unmatched_to_anti_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Filter(filter) = plan else {
            return Ok(Transformed::no(plan));
        };
        match unmatched_to_anti_join(&filter)? {
            Some(plan) => Ok(Transformed::yes(plan)),
            None => Ok(Transformed::no(LogicalPlan::Filter(filter))),
        }
    }
}

fn unmatched_to_anti_join(filter: &Filter) -> Result<Option<LogicalPlan>> {
    let LogicalPlan::Join(join) = filter.input.as_ref() else {
        return Ok(None);
    };
    let (anti_type, left_nulled) = match join.join_type {
        JoinType::Left => (JoinType::LeftAnti, false),
        JoinType::Right => (JoinType::RightAnti, true),
        _ => return Ok(None),
    };
    if join.null_equality != NullEquality::NullEqualsNothing
        || join.null_aware
        || filter.predicate.is_volatile()
        || contains_subquery(&filter.predicate)
    {
        return Ok(None);
    }
    let keys = join
        .on
        .iter()
        .filter_map(|(left, right)| if left_nulled { left } else { right }.try_as_col())
        .collect::<Vec<_>>();
    let mut conjuncts = split_conjunction_owned(filter.predicate.clone());
    let Some(position) = conjuncts.iter().position(|conjunct| {
        matches!(conjunct, Expr::IsNull(expr)
            if matches!(expr.as_ref(), Expr::Column(column) if keys.contains(&column)))
    }) else {
        return Ok(None);
    };
    conjuncts.remove(position);
    let left_len = join.left.schema().fields().len();
    let mut exprs = Vec::with_capacity(join.schema.fields().len());
    for (i, (qualifier, field)) in join.schema.iter().enumerate() {
        if (i < left_len) != left_nulled {
            exprs.push(Expr::Column(Column::from((qualifier, field.as_ref()))));
            continue;
        }
        let Ok(null) = ScalarValue::try_from(field.data_type()) else {
            return Ok(None);
        };
        let metadata =
            (!field.metadata().is_empty()).then(|| FieldMetadata::from(field.metadata()));
        exprs.push(Expr::Literal(null, metadata).alias_qualified(qualifier.cloned(), field.name()));
    }
    let anti = Join::try_new(
        Arc::clone(&join.left),
        Arc::clone(&join.right),
        join.on.clone(),
        join.filter.clone(),
        anti_type,
        join.join_constraint,
        join.null_equality,
        false,
    )?;
    let plan = LogicalPlan::Projection(Projection::try_new(
        exprs,
        Arc::new(LogicalPlan::Join(anti)),
    )?);
    Ok(Some(match conjunction(conjuncts) {
        Some(predicate) => LogicalPlan::Filter(Filter::try_new(predicate, Arc::new(plan))?),
        None => plan,
    }))
}

/// Moves an outer, semi or anti join above the inner joins over the input whose rows it
/// returns, when one of those inner joins reads a filtered table, so that the inner joins
/// remove rows before the outer join reads them, and form one region for join reordering.
///
/// `(a X b) JOIN c ON q` and `(a JOIN c ON q) X b` are equal when `q` reads no column of `b`,
/// for `X` a left outer, semi or anti join, and likewise for the right joins. A run of inner
/// joins is moved through up to the highest one whose other input is filtered (see
/// [`is_selective_relation`]); the inner joins between them may read unfiltered tables. A
/// projection keeps the column order of the inner joins. Joins with volatile conditions or
/// subqueries, and null-aware anti joins, are neither moved nor moved through.
///
/// A semi or anti join against a filtered table is left in place:
/// [`crate::semi_join_through_join::PushDownLeftSemiAntiJoinThroughJoin`] moves it the
/// other way.
#[derive(Debug, Default)]
pub struct PullUpOuterJoinThroughInnerJoins;

impl OptimizerRule for PullUpOuterJoinThroughInnerJoins {
    fn name(&self) -> &str {
        "pull_up_outer_join_through_inner_joins"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = plan else {
            return Ok(Transformed::no(plan));
        };
        match pull_up(&join)? {
            Some(plan) => Ok(Transformed::yes(plan)),
            None => Ok(Transformed::no(LogicalPlan::Join(join))),
        }
    }
}

/// The input of a join whose rows it returns, for the joins this rule moves.
fn moving_input(join: &Join) -> Option<usize> {
    let (kept, semi) = match join.join_type {
        JoinType::Left => (0, false),
        JoinType::LeftSemi | JoinType::LeftAnti => (0, true),
        JoinType::Right => (1, false),
        JoinType::RightSemi | JoinType::RightAnti => (1, true),
        _ => return None,
    };
    let other = if kept == 0 { &join.right } else { &join.left };
    // A semi or anti join against a filtered input, such as an aggregate with a filter on
    // its result, may remove most rows, and is better kept below the inner joins.
    let movable = !join.null_aware
        && has_plain_condition(join)
        && !(semi && (is_selective_relation(other) || contains_filter(other)));
    movable.then_some(kept)
}

/// Returns whether the plan has a filter, a scan with filters, or a join with a filter.
fn contains_filter(plan: &LogicalPlan) -> bool {
    plan.exists(|node| {
        Ok(match node {
            LogicalPlan::Filter(_) => true,
            LogicalPlan::TableScan(scan) => !scan.filters.is_empty(),
            LogicalPlan::Join(join) => join.filter.is_some(),
            _ => false,
        })
    })
    .unwrap_or(true)
}

fn has_plain_condition(join: &Join) -> bool {
    is_deterministic(join)
        && !join
            .on
            .iter()
            .any(|(left, right)| contains_subquery(left) || contains_subquery(right))
        && !join.filter.as_ref().is_some_and(contains_subquery)
}

fn is_inner(join: &Join) -> bool {
    join.join_type == JoinType::Inner && has_plain_condition(join)
}

/// Splits a projection without volatile expressions or subqueries off the top of the plan.
fn split_projection(plan: &LogicalPlan) -> (Option<&Projection>, &LogicalPlan) {
    match plan {
        LogicalPlan::Projection(projection)
            if !projection
                .expr
                .iter()
                .any(|expr| expr.is_volatile() || contains_subquery(expr)) =>
        {
            (Some(projection), &projection.input)
        }
        _ => (None, plan),
    }
}

fn input(join: &Join, side: usize) -> &Arc<LogicalPlan> {
    if side == 0 { &join.left } else { &join.right }
}

/// The inner joins from `join` down to the join that moves, each with the side of its input
/// that holds it, or `None` if there is no such join below a run of inner joins.
fn find_path(join: &Join) -> Option<Vec<(&Join, usize)>> {
    let mut path = vec![];
    let mut node = join;
    loop {
        if !is_inner(node) {
            return None;
        }
        let mut next = None;
        for side in [0, 1] {
            let child = input(node, side).as_ref();
            if let (_, LogicalPlan::Join(below)) = split_projection(child)
                && moving_input(below).is_some()
            {
                path.push((node, side));
                return Some(path);
            }
            if next.is_none()
                && let LogicalPlan::Join(below) = child
                && is_inner(below)
            {
                next = Some((side, below));
            }
        }
        let (side, below) = next?;
        path.push((node, side));
        node = below;
    }
}

fn pull_up(join: &Join) -> Result<Option<LogicalPlan>> {
    let Some(path) = find_path(join) else {
        return Ok(None);
    };
    // `moved[i]` replaces the input of `path[i]` that holds the moving join, once the
    // inner joins below it are moved through, and `moved_up[i]` replaces `path[i]` itself.
    let mut moved_up: Vec<Option<LogicalPlan>> = vec![None; path.len()];
    let mut child: Option<LogicalPlan> = None;
    for (i, (inner, side)) in path.iter().enumerate().rev() {
        let current = match &child {
            Some(plan) => plan,
            None => input(inner, *side).as_ref(),
        };
        let Some(plan) = move_through(inner, *side, current)? else {
            break;
        };
        moved_up[i] = Some(plan.clone());
        child = Some(plan);
    }
    // The highest inner join moved through whose other input is filtered.
    let Some(top) = (0..path.len())
        .find(|&i| moved_up[i].is_some() && is_selective_relation(input(path[i].0, 1 - path[i].1)))
    else {
        return Ok(None);
    };
    let Some(mut plan) = moved_up[top].take() else {
        return Ok(None);
    };
    for (inner, side) in path[..top].iter().rev() {
        let mut inner = (*inner).clone();
        if *side == 0 {
            inner.left = Arc::new(plan);
        } else {
            inner.right = Arc::new(plan);
        }
        plan = LogicalPlan::Join(inner);
    }
    Ok(Some(plan))
}

/// Moves the join below `child`, the input `side` of `inner`, above `inner`. Returns a
/// projection with the columns of `inner` over the moved join, or `None` if the condition
/// of `inner` reads a column of the other input of the moved join, or a name would become
/// ambiguous.
fn move_through(inner: &Join, side: usize, child: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let (projection, below) = split_projection(child);
    let LogicalPlan::Join(join) = below else {
        return Ok(None);
    };
    let Some(kept) = moving_input(join) else {
        return Ok(None);
    };
    let (rows, other) = (input(join, kept), input(join, 1 - kept));
    let sibling = input(inner, 1 - side);
    let mut valid = true;
    let mut rewrite = |expr: Expr| -> Result<Expr> {
        expr.transform(|expr| {
            let Expr::Column(column) = &expr else {
                return Ok(Transformed::no(expr));
            };
            if sibling.schema().has_column(column) {
                return Ok(Transformed::no(expr));
            }
            let replacement = match projection {
                Some(projection) => match projection.schema.maybe_index_of_column(column) {
                    Some(index) => projection.expr[index].clone().unalias(),
                    None => {
                        valid = false;
                        return Ok(Transformed::no(expr));
                    }
                },
                None => expr.clone(),
            };
            // A projected literal, such as a NULL column of an anti join, is left in place.
            let columns = replacement.column_refs();
            let reads_rows = !columns.is_empty()
                && columns.iter().all(|column| {
                    rows.schema().has_column(column) && !other.schema().has_column(column)
                });
            if reads_rows {
                Ok(Transformed::yes(replacement))
            } else {
                valid = false;
                Ok(Transformed::no(expr))
            }
        })
        .data()
    };
    let mut on = Vec::with_capacity(inner.on.len());
    for (left, right) in &inner.on {
        on.push(if side == 0 {
            (rewrite(left.clone())?, right.clone())
        } else {
            (left.clone(), rewrite(right.clone())?)
        });
    }
    let filter = inner.filter.clone().map(&mut rewrite).transpose()?;
    if !valid {
        return Ok(None);
    }
    let (left, right) = if side == 0 {
        (Arc::clone(rows), Arc::clone(sibling))
    } else {
        (Arc::clone(sibling), Arc::clone(rows))
    };
    if is_ambiguous(&on, filter.as_ref(), left.schema(), right.schema()) {
        return Ok(None);
    }
    let Ok(joined) = Join::try_new(
        left,
        right,
        on,
        filter,
        JoinType::Inner,
        inner.join_constraint,
        inner.null_equality,
        false,
    ) else {
        return Ok(None);
    };
    let joined = Arc::new(LogicalPlan::Join(joined));
    if is_ambiguous(
        &join.on,
        join.filter.as_ref(),
        joined.schema(),
        other.schema(),
    ) {
        return Ok(None);
    }
    let (left, right) = if kept == 0 {
        (joined, Arc::clone(other))
    } else {
        (Arc::clone(other), joined)
    };
    let Ok(moved) = Join::try_new(
        left,
        right,
        join.on.clone(),
        join.filter.clone(),
        join.join_type,
        join.join_constraint,
        join.null_equality,
        false,
    ) else {
        return Ok(None);
    };
    let child_exprs = match projection {
        Some(projection) => projection.expr.clone(),
        None => join
            .schema
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect(),
    };
    let sibling_exprs = sibling
        .schema()
        .columns()
        .into_iter()
        .map(Expr::Column)
        .collect::<Vec<_>>();
    let exprs = if side == 0 {
        [child_exprs, sibling_exprs].concat()
    } else {
        [sibling_exprs, child_exprs].concat()
    };
    let Ok(projection) = Projection::try_new(exprs, Arc::new(LogicalPlan::Join(moved))) else {
        return Ok(None);
    };
    if !projection
        .schema
        .logically_equivalent_names_and_types(&inner.schema)
    {
        return Ok(None);
    }
    Ok(Some(LogicalPlan::Projection(projection)))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::datasource::provider_as_source;
    use datafusion::optimizer::{Optimizer, OptimizerContext};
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

    fn filtered(name: &str) -> Result<LogicalPlan> {
        scan(name)?
            .filter(col(format!("{name}.v")).gt(lit(1_i64)))?
            .build()
    }

    fn keys(left: &str, right: &str) -> (Vec<Column>, Vec<Column>) {
        (
            vec![Column::from_qualified_name(left)],
            vec![Column::from_qualified_name(right)],
        )
    }

    fn outer(join_type: JoinType) -> Result<LogicalPlanBuilder> {
        scan("a")?.join(scan("b")?.build()?, join_type, keys("a.k", "b.k"), None)
    }

    fn optimize(plan: LogicalPlan) -> Result<LogicalPlan> {
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> = vec![
            Arc::new(OuterJoinUnmatchedToAntiJoin),
            Arc::new(PullUpOuterJoinThroughInnerJoins),
        ];
        let context = OptimizerContext::new().with_max_passes(16);
        let optimized =
            Optimizer::with_rules(rules.clone()).optimize(plan.clone(), &context, |_, _| {})?;
        assert!(
            optimized
                .schema()
                .logically_equivalent_names_and_types(plan.schema()),
            "{optimized}"
        );
        let again =
            Optimizer::with_rules(rules).optimize(optimized.clone(), &context, |_, _| {})?;
        assert_eq!(again, optimized, "the plan is not stable");
        Ok(optimized)
    }

    fn lines(plan: &LogicalPlan) -> Vec<String> {
        plan.display_indent()
            .to_string()
            .lines()
            .map(|line| line.trim_end().to_string())
            .collect()
    }

    /// The depth of the first line of the plan that starts with `prefix`.
    fn depth(plan: &LogicalPlan, prefix: &str) -> Option<usize> {
        lines(plan).iter().find_map(|line| {
            let trimmed = line.trim_start();
            trimmed
                .starts_with(prefix)
                .then_some(line.len() - trimmed.len())
        })
    }

    fn is_below(plan: &LogicalPlan, lower: &str, upper: &str) -> bool {
        matches!((depth(plan, lower), depth(plan, upper)), (Some(l), Some(u)) if l > u)
    }

    #[test]
    fn unmatched_rows_of_outer_joins_become_anti_joins() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .filter(col("b.k").is_null().and(col("a.v").gt(lit(1_i64))))?
            .project(vec![col("a.k"), col("b.v")])?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(depth(&optimized, "LeftAnti Join").is_some(), "{optimized}");
        assert!(depth(&optimized, "Left Join").is_none(), "{optimized}");
        assert!(
            is_below(&optimized, "LeftAnti Join", "Filter: a.v > Int64(1)"),
            "{optimized}"
        );

        let plan = scan("a")?
            .join(
                scan("b")?.build()?,
                JoinType::Right,
                keys("a.k", "b.k"),
                None,
            )?
            .filter(col("a.k").is_null())?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(depth(&optimized, "RightAnti Join").is_some(), "{optimized}");
        Ok(())
    }

    #[test]
    fn unmatched_rows_are_kept_only_for_plain_equality_keys() -> Result<()> {
        // A non-key column can be NULL in a matched row.
        let plan = outer(JoinType::Left)?
            .filter(col("b.v").is_null())?
            .build()?;
        assert!(depth(&optimize(plan)?, "Left Join").is_some());
        // The preserved side of the join.
        let plan = outer(JoinType::Left)?
            .filter(col("a.k").is_null())?
            .build()?;
        assert!(depth(&optimize(plan)?, "Left Join").is_some());
        // `<=>` matches NULL keys.
        let plan = scan("a")?
            .join_detailed(
                scan("b")?.build()?,
                JoinType::Left,
                keys("a.k", "b.k"),
                None,
                NullEquality::NullEqualsNull,
            )?
            .filter(col("b.k").is_null())?
            .build()?;
        assert!(depth(&optimize(plan)?, "Left Join").is_some());
        Ok(())
    }

    #[test]
    fn outer_joins_move_above_inner_joins_with_filtered_tables() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Inner Join", "Left Join"),
            "{optimized}"
        );

        let plan = scan("c")?
            .filter(col("c.v").gt(lit(1_i64)))?
            .join(
                outer(JoinType::Left)?.build()?,
                JoinType::Inner,
                keys("c.k", "a.v"),
                None,
            )?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Inner Join", "Left Join"),
            "{optimized}"
        );

        let plan = scan("b")?
            .join(
                scan("a")?.build()?,
                JoinType::Right,
                keys("b.k", "a.k"),
                None,
            )?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Inner Join", "Right Join"),
            "{optimized}"
        );
        Ok(())
    }

    #[test]
    fn outer_joins_stay_below_inner_joins_with_unfiltered_tables() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(
                scan("c")?.build()?,
                JoinType::Inner,
                keys("a.v", "c.k"),
                None,
            )?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Left Join", "Inner Join"),
            "{optimized}"
        );
        Ok(())
    }

    #[test]
    fn runs_of_inner_joins_move_up_to_the_highest_filtered_table() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(
                scan("d")?.build()?,
                JoinType::Inner,
                keys("a.k", "d.k"),
                None,
            )?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .join(
                scan("e")?.build()?,
                JoinType::Inner,
                keys("a.v", "e.k"),
                None,
            )?
            .build()?;
        let optimized = optimize(plan)?;
        let lines = lines(&optimized);
        let depth_of = |prefix: &str| {
            lines
                .iter()
                .filter_map(|line| {
                    let trimmed = line.trim_start();
                    trimmed
                        .starts_with(prefix)
                        .then_some(line.len() - trimmed.len())
                })
                .collect::<Vec<_>>()
        };
        let left = depth_of("Left Join");
        let inner = depth_of("Inner Join");
        assert_eq!(left.len(), 1, "{optimized}");
        // The join with `e` stays above, the joins with `c` and `d` move below.
        assert_eq!(
            inner.iter().filter(|&&d| d > left[0]).count(),
            2,
            "{optimized}"
        );
        assert_eq!(
            inner.iter().filter(|&&d| d < left[0]).count(),
            1,
            "{optimized}"
        );
        Ok(())
    }

    #[test]
    fn inner_joins_on_the_columns_of_the_outer_join_are_not_moved_through() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .join(filtered("c")?, JoinType::Inner, keys("b.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Left Join", "Inner Join"),
            "{optimized}"
        );
        let plan = outer(JoinType::Left)?
            .join(
                filtered("c")?,
                JoinType::Inner,
                keys("a.v", "c.k"),
                Some(col("b.v").lt(col("c.v"))),
            )?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Left Join", "Inner Join"),
            "{optimized}"
        );
        Ok(())
    }

    #[test]
    fn anti_joins_move_above_inner_joins_unless_their_table_is_filtered() -> Result<()> {
        let plan = outer(JoinType::Left)?
            .filter(col("b.k").is_null())?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "Inner Join", "LeftAnti Join"),
            "{optimized}"
        );

        let plan = scan("a")?
            .join(filtered("b")?, JoinType::LeftAnti, keys("a.k", "b.k"), None)?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "LeftAnti Join", "Inner Join"),
            "{optimized}"
        );

        // A filter on the result of an aggregate may remove most keys.
        let having = scan("b")?
            .aggregate(
                vec![col("b.k")],
                vec![datafusion::functions_aggregate::expr_fn::sum(col("b.v")).alias("s")],
            )?
            .filter(col("s").gt(lit(1_i64)))?
            .build()?;
        let plan = scan("a")?
            .join(having, JoinType::LeftSemi, keys("a.k", "b.k"), None)?
            .join(filtered("c")?, JoinType::Inner, keys("a.v", "c.k"), None)?
            .build()?;
        let optimized = optimize(plan)?;
        assert!(
            is_below(&optimized, "LeftSemi Join", "Inner Join"),
            "{optimized}"
        );
        Ok(())
    }
}
