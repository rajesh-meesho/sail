// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr,
    IsNullExpr, LikeExpr, Literal, NotExpr, TryCastExpr,
};
use datafusion::physical_expr::utils::split_conjunction;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateInputMode, PhysicalGroupBy};
use datafusion::physical_plan::filter::{FilterExec, FilterExecBuilder};
use datafusion::physical_plan::joins::utils::JoinFilter;
use datafusion::physical_plan::joins::{
    HashJoinExec, HashJoinExecBuilder, NestedLoopJoinExec, NestedLoopJoinExecBuilder,
    SortMergeJoinExec,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use sail_physical_plan::grouping_set_expand::GroupingSetExpandExec;
use sail_physical_plan::guarded_boolean::{GuardedBooleanExpr, GuardedConjunctExpr};

use crate::correlation_cast::same_properties;

/// Evaluates each side of an AND or OR only on the rows that the other side leaves
/// undecided when evaluating both sides raises an error, as Spark does.
///
/// The AND and OR expressions whose sides may raise an error become [`GuardedBooleanExpr`]s in
/// filters, projections, the arguments, filters and grouping expressions of aggregates, and
/// join filters. The top conjunction of a filter predicate stays native, with
/// [`GuardedConjunctExpr`]s for its conjuncts that may raise an error. The rule runs after the
/// other rules, which match the native expressions.
#[derive(Debug, Default)]
pub struct GuardBooleanEvaluation;

impl PhysicalOptimizerRule for GuardBooleanEvaluation {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(rewrite_plan).map(|result| result.data)
    }

    fn name(&self) -> &str {
        "GuardBooleanEvaluation"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Guards the projections of [`GuardBooleanEvaluation`] before projection pushdown, which moves
/// projections into file scans, where that rule does not reach them.
#[derive(Debug, Default)]
pub struct GuardProjectionEvaluation;

impl PhysicalOptimizerRule for GuardProjectionEvaluation {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| match plan.downcast_ref::<ProjectionExec>() {
            Some(projection) => guard_projection(projection, Arc::clone(&plan)),
            None => Ok(Transformed::no(plan)),
        })
        .map(|result| result.data)
    }

    fn name(&self) -> &str {
        "GuardProjectionEvaluation"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Keeps `result` in place of `plan` if it has the same schema and properties.
fn if_same_properties(
    plan: Arc<dyn ExecutionPlan>,
    result: Arc<dyn ExecutionPlan>,
) -> Transformed<Arc<dyn ExecutionPlan>> {
    if result.schema() == plan.schema() && same_properties(plan.properties(), result.properties()) {
        Transformed::yes(result)
    } else {
        Transformed::no(plan)
    }
}

fn rewrite_plan(plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let predicate = guard_predicate(filter.predicate(), &filter.input().schema())?;
        if !predicate.transformed {
            return Ok(Transformed::no(plan));
        }
        // A conjunct that may raise an error is opaque to the statistics of the filter, so its
        // properties may lose what that conjunct implies, but no more.
        let result = FilterExecBuilder::from(filter)
            .with_predicate(predicate.data)
            .build()?;
        return Ok(Transformed::yes(Arc::new(result)));
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        return guard_projection(projection, Arc::clone(&plan));
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        return guard_aggregate(aggregate, Arc::clone(&plan));
    }
    if let Some(expand) = plan.downcast_ref::<GroupingSetExpandExec>() {
        return guard_grouping_set_expand(expand, Arc::clone(&plan));
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        let Some(filter) = guard_join_filter(join.filter())? else {
            return Ok(Transformed::no(plan));
        };
        let result = Arc::new(
            HashJoinExecBuilder::from(join)
                .with_filter(Some(filter))
                .build()?,
        );
        return Ok(if_same_properties(plan, result));
    }
    if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
        let Some(filter) = guard_join_filter(join.filter())? else {
            return Ok(Transformed::no(plan));
        };
        let result = Arc::new(
            NestedLoopJoinExecBuilder::from(join)
                .with_filter(Some(filter))
                .build()?,
        );
        return Ok(if_same_properties(plan, result));
    }
    if let Some(join) = plan.downcast_ref::<SortMergeJoinExec>() {
        let Some(filter) = guard_join_filter(join.filter().as_ref())? else {
            return Ok(Transformed::no(plan));
        };
        let result = Arc::new(
            SortMergeJoinExec::try_new(
                Arc::clone(join.left()),
                Arc::clone(join.right()),
                join.on().to_vec(),
                Some(filter),
                join.join_type(),
                join.sort_options().to_vec(),
                join.null_equality(),
            )?
            .with_projection(join.projection.clone())?,
        );
        return Ok(if_same_properties(plan, result));
    }
    Ok(Transformed::no(plan))
}

fn guard_projection(
    projection: &ProjectionExec,
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let schema = projection.input().schema();
    let mut changed = false;
    let expressions = projection
        .expr()
        .iter()
        .map(|expression| {
            let expr = guard_expr(&expression.expr, &schema)?;
            changed |= expr.transformed;
            Ok(ProjectionExpr::new(expr.data, expression.alias.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    if !changed {
        return Ok(Transformed::no(plan));
    }
    let result = Arc::new(ProjectionExec::try_new_with_schema_metadata(
        expressions,
        Arc::clone(projection.input()),
        &projection.schema(),
    )?);
    Ok(if_same_properties(plan, result))
}

/// Guards the arguments, filters and grouping expressions of an aggregate that reads input
/// rows. The other aggregates read the states of earlier ones.
fn guard_aggregate(
    aggregate: &AggregateExec,
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    if aggregate.mode().input_mode() != AggregateInputMode::Raw {
        return Ok(Transformed::no(plan));
    }
    let schema = aggregate.input().schema();
    let mut changed = false;
    let aggr_expr = aggregate
        .aggr_expr()
        .iter()
        .map(|function| {
            let mut args = vec![];
            let mut function_changed = false;
            for arg in function.expressions() {
                let arg = guard_expr(&arg, &schema)?;
                function_changed |= arg.transformed;
                args.push(arg.data);
            }
            let order_by = function
                .order_bys()
                .iter()
                .map(|sort| Arc::clone(&sort.expr))
                .collect();
            Ok(
                match function_changed
                    .then(|| function.with_new_expressions(args, order_by))
                    .flatten()
                {
                    Some(function) => {
                        changed = true;
                        Arc::new(function)
                    }
                    None => Arc::clone(function),
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut rebuild = false;
    let filter_expr = aggregate
        .filter_expr()
        .iter()
        .map(|filter| {
            filter
                .as_ref()
                .map(|filter| {
                    let filter = guard_expr(filter, &schema)?;
                    rebuild |= filter.transformed;
                    Ok(filter.data)
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let group_by = aggregate.group_expr();
    let mut guard_group = |exprs: &[(Arc<dyn PhysicalExpr>, String)]| {
        exprs
            .iter()
            .map(|(expr, name)| {
                let expr = guard_expr(expr, &schema)?;
                rebuild |= expr.transformed;
                Ok((expr.data, name.clone()))
            })
            .collect::<Result<Vec<_>>>()
    };
    let group_expr = guard_group(group_by.expr())?;
    let null_expr = guard_group(group_by.null_expr())?;
    // An aggregate with a limit is specialized for its expressions and is kept as it is.
    if !rebuild || aggregate.limit_options().is_some() {
        if !changed {
            return Ok(Transformed::no(plan));
        }
        return Ok(Transformed::yes(Arc::new(
            aggregate.with_new_aggr_exprs(aggr_expr),
        )));
    }
    // The filters (`FILTER (WHERE ...)`, which `count_if` also uses) and grouping expressions
    // can only be set by building the aggregate again.
    let result = Arc::new(AggregateExec::try_new(
        *aggregate.mode(),
        PhysicalGroupBy::new(
            group_expr,
            null_expr,
            group_by.groups().to_vec(),
            group_by.has_grouping_set(),
        ),
        aggr_expr,
        filter_expr,
        Arc::clone(aggregate.input()),
        aggregate.input_schema(),
    )?);
    Ok(if_same_properties(plan, result))
}

/// Guards the grouping keys that a [`GroupingSetExpandExec`] computes for the partial aggregate
/// above it.
fn guard_grouping_set_expand(
    expand: &GroupingSetExpandExec,
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let schema = expand.input().schema();
    let group_by = expand.group_by();
    let mut changed = false;
    let mut guard_group = |exprs: &[(Arc<dyn PhysicalExpr>, String)]| {
        exprs
            .iter()
            .map(|(expr, name)| {
                let expr = guard_expr(expr, &schema)?;
                changed |= expr.transformed;
                Ok((expr.data, name.clone()))
            })
            .collect::<Result<Vec<_>>>()
    };
    let group_expr = guard_group(group_by.expr())?;
    let null_expr = guard_group(group_by.null_expr())?;
    if !changed {
        return Ok(Transformed::no(plan));
    }
    Ok(Transformed::yes(Arc::new(GroupingSetExpandExec::try_new(
        Arc::clone(expand.input()),
        Arc::new(PhysicalGroupBy::new(
            group_expr,
            null_expr,
            group_by.groups().to_vec(),
            true,
        )),
    )?)))
}

fn guard_join_filter(filter: Option<&JoinFilter>) -> Result<Option<JoinFilter>> {
    let Some(filter) = filter else {
        return Ok(None);
    };
    let expression = guard_expr(filter.expression(), filter.schema())?;
    Ok(expression.transformed.then(|| {
        JoinFilter::new(
            expression.data,
            filter.column_indices().to_vec(),
            Arc::clone(filter.schema()),
        )
    }))
}

/// Guards a filter predicate, keeping its top conjunction native. Each conjunct that may raise
/// an error becomes a [`GuardedConjunctExpr`] with the guarded predicate, unless the predicate
/// has a volatile part, which the guarded predicate would evaluate again.
fn guard_predicate(
    predicate: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
    if split_conjunction(predicate).len() < 2 || is_volatile(predicate) {
        return guard_expr(predicate, schema);
    }
    let guarded = guard_expr(predicate, schema)?.data;
    guard_conjuncts(predicate, &guarded, schema)
}

fn guard_conjuncts(
    expr: &Arc<dyn PhysicalExpr>,
    guarded: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::And
    {
        let left = guard_conjuncts(binary.left(), guarded, schema)?;
        let right = guard_conjuncts(binary.right(), guarded, schema)?;
        if !left.transformed && !right.transformed {
            return Ok(Transformed::no(Arc::clone(expr)));
        }
        return Ok(Transformed::yes(Arc::new(BinaryExpr::new(
            left.data,
            Operator::And,
            right.data,
        ))));
    }
    if !may_fail(expr, schema) {
        return Ok(Transformed::no(Arc::clone(expr)));
    }
    let conjunct = guard_expr(expr, schema)?.data;
    Ok(Transformed::yes(Arc::new(GuardedConjunctExpr::new(
        conjunct,
        Arc::clone(guarded),
    ))))
}

/// Replaces the AND and OR expressions in `expr` whose sides may raise an error with
/// [`GuardedBooleanExpr`]s. Those with a volatile side are kept, since evaluating a side again
/// would give other values.
pub(crate) fn guard_expr(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
    Arc::clone(expr).transform_up(|expr| {
        let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
            return Ok(Transformed::no(expr));
        };
        if !matches!(binary.op(), Operator::And | Operator::Or)
            || !(may_fail(binary.left(), schema) || may_fail(binary.right(), schema))
            || is_volatile(binary.left())
            || is_volatile(binary.right())
        {
            return Ok(Transformed::no(expr));
        }
        Ok(Transformed::yes(Arc::new(GuardedBooleanExpr::try_new(
            Arc::clone(binary.left()),
            *binary.op(),
            Arc::clone(binary.right()),
        )?) as _))
    })
}

fn is_volatile(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut volatile = false;
    let _ = expr.apply(|node| {
        volatile = node.is_volatile_node();
        Ok(if volatile {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    volatile
}

/// Whether evaluating `expr` may raise an error. Only expressions known not to raise one are
/// treated as such.
fn may_fail(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    let is_floating =
        |expr: &Arc<dyn PhysicalExpr>| expr.data_type(schema).is_ok_and(|t| t.is_floating());
    // A guarded conjunct guards itself, and the conjunction around it stays native.
    if expr.is::<GuardedConjunctExpr>() {
        return false;
    }
    let node_may_fail = if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        match binary.op() {
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom
            | Operator::And
            | Operator::Or
            | Operator::LikeMatch
            | Operator::ILikeMatch
            | Operator::NotLikeMatch
            | Operator::NotILikeMatch
            | Operator::RegexMatch
            | Operator::RegexIMatch
            | Operator::RegexNotMatch
            | Operator::RegexNotIMatch => false,
            // Floating-point arithmetic gives infinity or NaN instead of an error; integer and
            // decimal arithmetic may raise on overflow.
            Operator::Plus | Operator::Minus | Operator::Multiply => {
                !is_floating(binary.left()) || !is_floating(binary.right())
            }
            _ => true,
        }
    } else if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        !cast.cast_options().safe
            && !cast
                .expr()
                .data_type(schema)
                .is_ok_and(|from| cast.is_bigger_cast(&from))
    } else {
        // A dynamic filter compares its columns with the values that a join has seen.
        !(expr.is::<Column>()
            || expr.is::<Literal>()
            || expr.is::<DynamicFilterPhysicalExpr>()
            || expr.is::<GuardedBooleanExpr>()
            || expr.is::<CaseExpr>()
            || expr.is::<TryCastExpr>()
            || expr.is::<InListExpr>()
            || expr.is::<LikeExpr>()
            || expr.is::<NotExpr>()
            || expr.is::<IsNullExpr>()
            || expr.is::<IsNotNullExpr>())
    };
    node_may_fail
        || expr
            .children()
            .into_iter()
            .any(|child| may_fail(child, schema))
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::compute::SortOptions;
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::common::{JoinSide, JoinType, NullEquality, ScalarValue};
    use datafusion::physical_expr::ScalarFunctionExpr;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::joins::utils::ColumnIndex;

    use super::*;

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int32, true),
            Field::new("k", DataType::Int32, true),
        ]))
    }

    fn binary(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, op, right))
    }

    fn int(value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(Literal::new(ScalarValue::Int32(Some(value))))
    }

    /// `b <> 0 AND 10 / b > 1` on the column `b`.
    fn guarded_division(b: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        let guard = binary(Arc::clone(&b), Operator::NotEq, int(0));
        let quotient = binary(int(10), Operator::Divide, b);
        binary(guard, Operator::And, binary(quotient, Operator::Gt, int(1)))
    }

    fn count<T: PhysicalExpr>(expr: &Arc<dyn PhysicalExpr>) -> usize {
        let mut count = 0;
        expr.apply(|node| {
            count += usize::from(node.is::<T>());
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        count
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        GuardBooleanEvaluation
            .optimize(plan, &ConfigOptions::default())
            .unwrap()
    }

    #[test]
    fn a_filter_keeps_its_conjunction_and_properties() {
        let schema = schema();
        let b = col("b", &schema).unwrap();
        let k = binary(col("k", &schema).unwrap(), Operator::Eq, int(5));
        let predicate = binary(guarded_division(b), Operator::And, k);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            FilterExec::try_new(Arc::clone(&predicate), Arc::new(EmptyExec::new(schema))).unwrap(),
        );
        let result = optimize(Arc::clone(&plan));
        let filter = result.downcast_ref::<FilterExec>().unwrap();
        let conjuncts = split_conjunction(filter.predicate());
        assert_eq!(conjuncts.len(), 3);
        assert_eq!(
            conjuncts
                .iter()
                .filter(|c| c.is::<GuardedConjunctExpr>())
                .count(),
            1
        );
        assert_eq!(filter.predicate().to_string(), predicate.to_string());
        assert!(same_properties(plan.properties(), result.properties()));
    }

    #[test]
    fn a_projection_guards_nested_expressions_but_not_volatile_ones() {
        let schema = schema();
        let b = col("b", &schema).unwrap();
        let not: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(guarded_division(Arc::clone(&b))));
        let case: Arc<dyn PhysicalExpr> = Arc::new(
            CaseExpr::try_new(None, vec![(guarded_division(Arc::clone(&b)), int(1))], None)
                .unwrap(),
        );
        let random: Arc<dyn PhysicalExpr> = Arc::new(
            ScalarFunctionExpr::try_new(
                datafusion::functions::math::random(),
                vec![],
                &schema,
                Arc::new(ConfigOptions::default()),
            )
            .unwrap(),
        );
        let half = Arc::new(Literal::new(ScalarValue::Float64(Some(0.5))));
        let sampled = binary(
            binary(random, Operator::Lt, half),
            Operator::And,
            guarded_division(b),
        );
        let plan = Arc::new(
            ProjectionExec::try_new(
                vec![
                    (not, "not".to_string()),
                    (case, "case".to_string()),
                    (sampled, "sampled".to_string()),
                ],
                Arc::new(EmptyExec::new(schema)),
            )
            .unwrap(),
        );
        let result = optimize(plan);
        let projection = result.downcast_ref::<ProjectionExec>().unwrap();
        let counts: Vec<_> = projection
            .expr()
            .iter()
            .map(|e| count::<GuardedBooleanExpr>(&e.expr))
            .collect();
        assert_eq!(counts, vec![1, 1, 1]);
        assert!(projection.expr()[2].expr.is::<BinaryExpr>());
    }

    #[test]
    fn projections_are_guarded_before_the_other_operators() {
        let schema = schema();
        let b = col("b", &schema).unwrap();
        let k = binary(col("k", &schema).unwrap(), Operator::Eq, int(5));
        let predicate = binary(guarded_division(b), Operator::And, k);
        let filter: Arc<dyn ExecutionPlan> = Arc::new(
            FilterExec::try_new(Arc::clone(&predicate), Arc::new(EmptyExec::new(schema))).unwrap(),
        );
        let plan = Arc::new(
            ProjectionExec::try_new(
                vec![(
                    guarded_division(col("b", &filter.schema()).unwrap()),
                    "x".to_string(),
                )],
                filter,
            )
            .unwrap(),
        );
        let result = GuardProjectionEvaluation
            .optimize(plan, &ConfigOptions::default())
            .unwrap();
        let projection = result.downcast_ref::<ProjectionExec>().unwrap();
        assert!(projection.expr()[0].expr.is::<GuardedBooleanExpr>());
        let filter = projection.input().downcast_ref::<FilterExec>().unwrap();
        assert_eq!(count::<GuardedConjunctExpr>(filter.predicate()), 0);
        assert_eq!(count::<GuardedBooleanExpr>(filter.predicate()), 0);
    }

    #[test]
    fn an_aggregate_guards_its_grouping_expressions() {
        let schema = schema();
        let group_by = PhysicalGroupBy::new_single(vec![(
            guarded_division(col("b", &schema).unwrap()),
            "flag".to_string(),
        )]);
        let plan = Arc::new(
            AggregateExec::try_new(
                datafusion::physical_plan::aggregates::AggregateMode::Single,
                group_by,
                vec![],
                vec![],
                Arc::new(EmptyExec::new(Arc::clone(&schema))),
                schema,
            )
            .unwrap(),
        );
        let result = optimize(plan);
        let aggregate = result.downcast_ref::<AggregateExec>().unwrap();
        assert!(
            aggregate.group_expr().expr()[0]
                .0
                .is::<GuardedBooleanExpr>()
        );
    }

    #[test]
    fn a_sort_merge_join_guards_its_filter() {
        let schema = schema();
        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let filter_schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Int32, true)]));
        let filter = JoinFilter::new(
            guarded_division(col("b", &filter_schema).unwrap()),
            vec![ColumnIndex {
                index: 0,
                side: JoinSide::Right,
            }],
            filter_schema,
        );
        let k = col("k", &schema).unwrap();
        let plan = Arc::new(
            SortMergeJoinExec::try_new(
                left,
                right,
                vec![(Arc::clone(&k), k)],
                Some(filter),
                JoinType::Inner,
                vec![SortOptions::default()],
                NullEquality::NullEqualsNothing,
            )
            .unwrap()
            .with_projection(Some(vec![1, 2]))
            .unwrap(),
        );
        let result = optimize(plan);
        let join = result.downcast_ref::<SortMergeJoinExec>().unwrap();
        assert_eq!(join.projection, Some(vec![1, 2]));
        assert!(
            join.filter()
                .as_ref()
                .unwrap()
                .expression()
                .is::<GuardedBooleanExpr>()
        );
    }
}
