// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, DFSchema, Result};
use datafusion_expr::logical_plan::{Distinct, Join};
use datafusion_expr::{Expr, JoinType, LogicalPlan};

use crate::eliminate_sorts::{
    Condition, condition_below, contains_subquery, is_ambiguous, is_deterministic,
    semi_join_pass_through,
};

/// Moves a left semi or anti join below the joins of its left input, as Spark's
/// `PushLeftSemiLeftAntiThroughJoin` does, so that it removes rows before they are joined.
///
/// The join moves into an input of a join below it when that input holds every column of
/// the left input that the condition refers to and the other input holds none of them: the
/// left input of an inner, left outer, left semi or left anti join, or the right input of an
/// inner or right outer join. Between joins it moves through filters without volatile
/// expressions or subqueries, and through the nodes that
/// [`crate::push_down_left_semi_anti_join`] moves through, with the condition rewritten in
/// terms of their inputs. It is placed below the lowest join it reaches, and is left in place
/// if it reaches none. Joins with a volatile condition are neither moved nor moved through.
///
/// Only a join with an equality condition whose right input keeps some rows of one table, or
/// reads a list of values, is moved (see [`is_selective_relation`]). Checking every row of a
/// large input against such an input is cheap, while a join against a large right input, or
/// a nested loop join, costs less above the joins that remove rows of its left input first.
/// For the same reason the join does not move below an inner join whose other input is such
/// a relation too, since either join may be the one that removes more rows.
#[derive(Debug, Default)]
pub struct PushDownLeftSemiAntiJoinThroughJoin;

impl OptimizerRule for PushDownLeftSemiAntiJoinThroughJoin {
    fn name(&self) -> &str {
        "push_down_left_semi_anti_join_through_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Join(join) => push_through_joins(join),
            plan => Ok(Transformed::no(plan)),
        }
    }
}

/// The columns of the left input that the condition refers to.
fn left_columns<'a>((on, filter): &'a Condition, right: &DFSchema) -> Vec<&'a Column> {
    on.iter()
        .flat_map(|(left, _)| left.column_refs())
        .chain(filter.iter().flat_map(Expr::column_refs))
        .filter(|column| !right.has_column(column))
        .collect()
}

/// Returns whether the plan reads one table and keeps only the rows of some filter, or reads
/// a list of values, through projections, aliases, duplicate eliminations and repartitions.
pub(crate) fn is_selective_relation(plan: &LogicalPlan) -> bool {
    let mut filtered = false;
    let mut node = plan;
    loop {
        if node.expressions().iter().any(contains_subquery) {
            return false;
        }
        node = match node {
            LogicalPlan::Filter(filter) => {
                filtered = true;
                &filter.input
            }
            LogicalPlan::Projection(projection) => &projection.input,
            LogicalPlan::SubqueryAlias(alias) => &alias.input,
            LogicalPlan::Distinct(Distinct::All(input)) => input,
            LogicalPlan::Aggregate(aggregate) if aggregate.aggr_expr.is_empty() => &aggregate.input,
            LogicalPlan::Repartition(repartition) => &repartition.input,
            LogicalPlan::TableScan(scan) => return filtered || !scan.filters.is_empty(),
            LogicalPlan::Values(_) => return true,
            _ => return false,
        };
    }
}

fn push_through_joins(join: Join) -> Result<Transformed<LogicalPlan>> {
    if !matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
        || join.on.is_empty()
        || !is_deterministic(&join)
        || !is_selective_relation(&join.right)
    {
        return Ok(Transformed::no(LogicalPlan::Join(join)));
    }
    let left = Arc::clone(&join.left);
    let right_schema = join.right.schema();
    if is_ambiguous(&join.on, join.filter.as_ref(), left.schema(), right_schema) {
        return Ok(Transformed::no(LogicalPlan::Join(join)));
    }
    // Each step is a node and the index of its input that the join moves into.
    // `conditions[i]` is the condition in terms of the input reached after `i` steps.
    let mut path: Vec<(&LogicalPlan, usize)> = vec![];
    let mut conditions: Vec<Condition> = vec![(join.on.clone(), join.filter.clone())];
    let mut below_join = 0;
    let mut node = left.as_ref();
    while let Some(condition) = conditions.last() {
        let columns = left_columns(condition, right_schema);
        if columns.is_empty() {
            break;
        }
        let (index, below) = match node {
            LogicalPlan::Join(input) if is_deterministic(input) => {
                let holds = |plan: &LogicalPlan| {
                    columns
                        .iter()
                        .all(|column| plan.schema().has_column(column))
                };
                let (in_left, in_right) = (holds(&input.left), holds(&input.right));
                let index = match input.join_type {
                    JoinType::Inner | JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti
                        if in_left && !in_right =>
                    {
                        0
                    }
                    JoinType::Inner | JoinType::Right if in_right && !in_left => 1,
                    _ => break,
                };
                let other = if index == 0 {
                    &input.right
                } else {
                    &input.left
                };
                if input.join_type == JoinType::Inner && is_selective_relation(other) {
                    break;
                }
                (index, condition.clone())
            }
            LogicalPlan::Join(_) => break,
            LogicalPlan::Filter(filter)
                if !filter.predicate.is_volatile() && !contains_subquery(&filter.predicate) =>
            {
                (0, condition.clone())
            }
            _ if semi_join_pass_through(node).is_some() => {
                match condition_below(node, condition.clone(), right_schema)? {
                    Some(below) => (0, below),
                    None => break,
                }
            }
            _ => break,
        };
        path.push((node, index));
        conditions.push(below);
        if matches!(node, LogicalPlan::Join(_)) {
            below_join = path.len();
        }
        node = node.inputs()[index];
    }
    if below_join == 0 {
        return Ok(Transformed::no(LogicalPlan::Join(join)));
    }
    path.truncate(below_join);
    let (on, filter) = conditions.swap_remove(below_join);
    let Some(&(lowest, index)) = path.last() else {
        return Ok(Transformed::no(LogicalPlan::Join(join)));
    };
    let input = Arc::new(lowest.inputs()[index].clone());
    if is_ambiguous(&on, filter.as_ref(), input.schema(), right_schema) {
        return Ok(Transformed::no(LogicalPlan::Join(join)));
    }
    let mut moved = Join::try_new(
        input,
        Arc::clone(&join.right),
        on,
        filter,
        join.join_type,
        join.join_constraint,
        join.null_equality,
        join.null_aware,
    )?;
    moved.null_aware_value_keys = join.null_aware_value_keys;
    let mut plan = LogicalPlan::Join(moved);
    for (node, index) in path.into_iter().rev() {
        plan = match node {
            // A left semi or anti join has the schema of its left input, so the join keeps
            // its schema with the moved join below it.
            LogicalPlan::Join(input) => {
                let mut input = input.clone();
                if index == 0 {
                    input.left = Arc::new(plan);
                } else {
                    input.right = Arc::new(plan);
                }
                LogicalPlan::Join(input)
            }
            _ => node.with_new_exprs(node.expressions(), vec![plan])?,
        };
    }
    Ok(Transformed::yes(plan))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::datasource::provider_as_source;
    use datafusion::functions::math::expr_fn::random;
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion_expr::{LogicalPlanBuilder, col, lit};

    use super::*;

    fn scan(name: &str) -> Result<LogicalPlanBuilder> {
        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, true),
        ]);
        LogicalPlanBuilder::scan(
            name,
            provider_as_source(Arc::new(EmptyTable::new(Arc::new(schema)))),
            None,
        )
    }

    fn column(name: &str) -> Column {
        Column::from_qualified_name(name)
    }

    fn joined(join_type: JoinType) -> Result<LogicalPlanBuilder> {
        scan("a")?.join(
            scan("b")?.build()?,
            join_type,
            (vec![column("a.k")], vec![column("b.k")]),
            None,
        )
    }

    fn semi(input: LogicalPlanBuilder, join_type: JoinType, key: &str) -> Result<LogicalPlan> {
        input
            .join(
                scan("c")?.filter(col("c.k").gt(lit(1_i64)))?.build()?,
                join_type,
                (vec![column(key)], vec![column("c.v")]),
                None,
            )?
            .build()
    }

    fn optimize(plan: LogicalPlan) -> Result<Vec<String>> {
        let plan = Optimizer::with_rules(vec![Arc::new(PushDownLeftSemiAntiJoinThroughJoin)])
            .optimize(plan, &OptimizerContext::new(), |_, _| {})?;
        Ok(plan
            .display_indent()
            .to_string()
            .lines()
            .map(|line| line.trim_end().to_string())
            .collect())
    }

    /// The line of the plan that starts with `prefix` after the indentation, and its depth.
    fn find(plan: &[String], prefix: &str) -> Option<(usize, usize)> {
        plan.iter().enumerate().find_map(|(i, line)| {
            let depth = line.len() - line.trim_start().len();
            line.trim_start().starts_with(prefix).then_some((i, depth))
        })
    }

    fn is_below(plan: &[String], lower: &str, upper: &str) -> bool {
        match (find(plan, lower), find(plan, upper)) {
            (Some((_, l)), Some((_, u))) => l > u,
            _ => false,
        }
    }

    #[test]
    fn semi_and_anti_joins_move_into_the_input_holding_their_columns() -> Result<()> {
        for join_type in [JoinType::LeftSemi, JoinType::LeftAnti] {
            let name = if join_type == JoinType::LeftSemi {
                "LeftSemi"
            } else {
                "LeftAnti"
            };
            for (key, input) in [("a.v", "TableScan: a"), ("b.v", "TableScan: b")] {
                let plan = optimize(semi(joined(JoinType::Inner)?, join_type, key)?)?;
                assert!(is_below(&plan, name, "Inner Join"), "{plan:#?}");
                let (semi_line, semi_depth) = find(&plan, name).unwrap_or_default();
                let (scan_line, scan_depth) = find(&plan, input).unwrap_or_default();
                assert!(
                    scan_line > semi_line && scan_depth > semi_depth,
                    "{plan:#?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn semi_joins_move_only_into_the_preserved_input_of_an_outer_join() -> Result<()> {
        let plan = optimize(semi(joined(JoinType::Left)?, JoinType::LeftSemi, "a.v")?)?;
        assert!(is_below(&plan, "LeftSemi", "Left Join"), "{plan:#?}");
        let plan = optimize(semi(joined(JoinType::Left)?, JoinType::LeftSemi, "b.v")?)?;
        assert!(is_below(&plan, "Left Join", "LeftSemi"), "{plan:#?}");
        let plan = optimize(semi(joined(JoinType::Right)?, JoinType::LeftAnti, "a.v")?)?;
        assert!(is_below(&plan, "Right Join", "LeftAnti"), "{plan:#?}");
        let plan = optimize(semi(joined(JoinType::Full)?, JoinType::LeftSemi, "a.v")?)?;
        assert!(is_below(&plan, "Full Join", "LeftSemi"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn stacked_semi_joins_move_through_each_other_and_projections() -> Result<()> {
        let inner = joined(JoinType::Inner)?.project(vec![col("a.k"), col("a.v"), col("b.v")])?;
        let first = semi(inner, JoinType::LeftSemi, "a.v")?;
        let projected =
            LogicalPlanBuilder::from(first).project(vec![col("a.k"), col("a.v"), col("b.v")])?;
        let plan = optimize(semi(projected, JoinType::LeftAnti, "b.v")?)?;
        assert!(is_below(&plan, "LeftSemi", "Inner Join"), "{plan:#?}");
        assert!(is_below(&plan, "LeftAnti", "Inner Join"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn semi_joins_move_through_deterministic_filters_only() -> Result<()> {
        let filtered = joined(JoinType::Inner)?.filter(col("b.v").gt(lit(1_i64)))?;
        let plan = optimize(semi(filtered, JoinType::LeftSemi, "a.v")?)?;
        assert!(is_below(&plan, "LeftSemi", "Inner Join"), "{plan:#?}");
        let filtered = joined(JoinType::Inner)?.filter(random().gt(lit(0.5)))?;
        let plan = optimize(semi(filtered, JoinType::LeftSemi, "a.v")?)?;
        assert!(is_below(&plan, "Inner Join", "LeftSemi"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn semi_joins_against_unfiltered_tables_or_joins_are_not_moved() -> Result<()> {
        let against = |right: LogicalPlan| -> Result<Vec<String>> {
            optimize(
                joined(JoinType::Inner)?
                    .join(
                        right,
                        JoinType::LeftSemi,
                        (vec![column("a.v")], vec![column("c.v")]),
                        None,
                    )?
                    .build()?,
            )
        };
        let plan = against(scan("c")?.build()?)?;
        assert!(is_below(&plan, "Inner Join", "LeftSemi"), "{plan:#?}");
        let joined_right = scan("c")?
            .join(
                scan("d")?.build()?,
                JoinType::Inner,
                (vec![column("c.k")], vec![column("d.k")]),
                None,
            )?
            .filter(col("d.v").gt(lit(1_i64)))?
            .build()?;
        let plan = against(joined_right)?;
        assert!(
            find(&plan, "LeftSemi").is_some_and(|(_, depth)| depth == 0),
            "{plan:#?}"
        );
        let values = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?
            .project(vec![col("column1").alias("v")])?
            .alias("c")?
            .build()?;
        let plan = against(values)?;
        assert!(is_below(&plan, "LeftSemi", "Inner Join"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn semi_joins_without_an_equality_condition_are_not_moved() -> Result<()> {
        let plan = optimize(
            joined(JoinType::Inner)?
                .join(
                    scan("c")?.filter(col("c.k").gt(lit(1_i64)))?.build()?,
                    JoinType::LeftSemi,
                    (Vec::<Column>::new(), Vec::<Column>::new()),
                    Some(col("a.v").lt(col("c.v"))),
                )?
                .build()?,
        )?;
        assert!(is_below(&plan, "Inner Join", "LeftSemi"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn semi_joins_stay_above_inner_joins_with_a_filtered_table() -> Result<()> {
        let with_filtered = |join_type: JoinType| {
            scan("a")?.join(
                scan("b")?.filter(col("b.v").gt(lit(1_i64)))?.build()?,
                join_type,
                (vec![column("a.k")], vec![column("b.k")]),
                None,
            )
        };
        let plan = optimize(semi(
            with_filtered(JoinType::Inner)?,
            JoinType::LeftSemi,
            "a.v",
        )?)?;
        assert!(is_below(&plan, "Inner Join", "LeftSemi"), "{plan:#?}");
        // A left join keeps every row of its left input.
        let plan = optimize(semi(
            with_filtered(JoinType::Left)?,
            JoinType::LeftSemi,
            "a.v",
        )?)?;
        assert!(is_below(&plan, "LeftSemi", "Left Join"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn joins_with_volatile_conditions_are_not_moved_through() -> Result<()> {
        let volatile = scan("a")?.join(
            scan("b")?.build()?,
            JoinType::Inner,
            (vec![column("a.k")], vec![column("b.k")]),
            Some(random().gt(lit(0.5))),
        )?;
        let plan = optimize(semi(volatile, JoinType::LeftSemi, "a.v")?)?;
        assert!(is_below(&plan, "Inner Join", "LeftSemi"), "{plan:#?}");
        Ok(())
    }

    #[test]
    fn moved_null_aware_anti_joins_keep_their_value_keys() -> Result<()> {
        let LogicalPlan::Join(mut anti) =
            semi(joined(JoinType::Inner)?, JoinType::LeftAnti, "a.v")?
        else {
            return Err(datafusion_common::DataFusionError::Internal(
                "not a join".into(),
            ));
        };
        anti.null_aware = true;
        anti.null_aware_value_keys = 1;
        let moved = push_through_joins(anti)?;
        assert!(moved.transformed);
        let mut found = None;
        moved.data.apply(|plan| {
            if let LogicalPlan::Join(join) = plan
                && join.join_type == JoinType::LeftAnti
            {
                found = Some((join.null_aware, join.null_aware_value_keys));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(found, Some((true, 1)));
        Ok(())
    }
}
