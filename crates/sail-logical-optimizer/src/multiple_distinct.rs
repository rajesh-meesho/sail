// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::functions_aggregate::bit_and_or_xor::bit_or_udaf;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::alias::AliasGenerator;
use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, DFSchema, Result, ScalarValue};
use datafusion_expr::expr::{AggregateFunction, Case};
use datafusion_expr::{
    Aggregate, AggregateUDF, Expr, ExprSchemable, GroupingSet, LogicalPlan, Operator, Projection,
    ScalarUDF, and, binary_expr, lit, when,
};
use sail_common_datafusion::min_max::min_max_agg::Max;
use sail_function::scalar::conditional::coalesce::CoalesceFunc;

/// Rewrites an aggregate whose `DISTINCT` aggregates take two or more different arguments
/// into two aggregates.
///
/// The inner aggregate groups by grouping sets: the keys with each distinct value, which
/// leaves one row for each distinct value, and the keys alone, where it computes the other
/// aggregates. The outer aggregate groups by the keys and applies each distinct aggregate,
/// without `DISTINCT`, to the rows of its grouping set, which the grouping ID tells apart.
/// With a single grouping set, the inner aggregate groups by that set alone.
/// Both group rows by hash and can spill, while a `DISTINCT` aggregate holds the values of
/// each group in memory.
///
/// A distinct argument `CASE WHEN condition THEN value END`, which `IF(condition, value, NULL)`
/// also becomes, shares the grouping set of `value`. Each condition has a bit in a mask that the
/// inner aggregate combines with `bit_or`, and the outer aggregate keeps the values whose bit is
/// set. When every distinct argument of a value has a condition, the key of the value is NULL for
/// the rows where no condition holds, so those rows make one row for each group.
///
/// The rule applies when each distinct aggregate takes one argument and has no filter or
/// ordering, and the other aggregates are `count`, `sum`, `avg`, `min` or `max` without
/// ordering, whose state is small enough to be computed in every grouping set.
#[derive(Debug, Default)]
pub struct MultipleDistinctToGroupingSets;

impl OptimizerRule for MultipleDistinctToGroupingSets {
    fn name(&self) -> &str {
        "multiple_distinct_aggregation_to_grouping_sets"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = plan else {
            return Ok(Transformed::no(plan));
        };
        match rewrite_aggregate(&aggregate, config.alias_generator())? {
            Some(plan) => Ok(Transformed::yes(plan)),
            None => Ok(Transformed::no(LogicalPlan::Aggregate(aggregate))),
        }
    }
}

fn unalias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => unalias(&alias.expr),
        _ => expr,
    }
}

/// The key of the inner aggregate for an expression, and the column of its output that holds
/// the key.
fn inner_key(expr: &Expr, alias: &AliasGenerator) -> (Expr, Expr) {
    match unalias(expr) {
        Expr::Column(column) => (Expr::Column(column.clone()), Expr::Column(column.clone())),
        other => {
            let name = alias.next("__distinct_key");
            (
                other.clone().alias(&name),
                Expr::Column(Column::from_name(name)),
            )
        }
    }
}

/// The value of a distinct argument, and the condition under which the argument takes the value
/// instead of NULL, both without aliases.
fn conditional_value<'a>(arg: &'a Expr, schema: &DFSchema) -> Result<(&'a Expr, Option<&'a Expr>)> {
    let arg = unalias(arg);
    if let Expr::Case(Case {
        expr: None,
        when_then_expr,
        else_expr,
    }) = arg
        && let [(condition, value)] = when_then_expr.as_slice()
        && else_expr
            .as_deref()
            .is_none_or(|expr| matches!(expr, Expr::Literal(value, _) if value.is_null()))
        && condition.get_type(schema)? == DataType::Boolean
        && value.get_type(schema)? == arg.get_type(schema)?
    {
        return Ok((unalias(value), Some(unalias(condition))));
    }
    Ok((arg, None))
}

/// The indexes of the value and the condition of a distinct aggregate.
#[derive(Clone, Copy)]
struct DistinctArg {
    value: usize,
    condition: Option<usize>,
}

fn position_or_push<T: PartialEq>(items: &mut Vec<T>, item: T) -> usize {
    match items.iter().position(|x| *x == item) {
        Some(index) => index,
        None => {
            items.push(item);
            items.len() - 1
        }
    }
}

fn rewrite_aggregate(aggregate: &Aggregate, alias: &AliasGenerator) -> Result<Option<LogicalPlan>> {
    if aggregate
        .group_expr
        .iter()
        .any(|expr| matches!(expr, Expr::GroupingSet(_)) || expr.contains_outer())
        || aggregate
            .input
            .schema()
            .has_column_with_unqualified_name(Aggregate::INTERNAL_GROUPING_ID)
    {
        return Ok(None);
    }

    let schema = aggregate.input.schema();
    // Each aggregate with its distinct argument, if it is a distinct aggregate.
    let mut functions: Vec<(&AggregateFunction, Option<DistinctArg>)> = vec![];
    let mut distinct_args: Vec<&Expr> = vec![];
    let mut distinct_values: Vec<&Expr> = vec![];
    let mut conditions: Vec<&Expr> = vec![];
    for expr in &aggregate.aggr_expr {
        let Expr::AggregateFunction(function) = unalias(expr) else {
            return Ok(None);
        };
        let params = &function.params;
        if params.distinct {
            let [arg] = params.args.as_slice() else {
                return Ok(None);
            };
            if params.filter.is_some()
                || !params.order_by.is_empty()
                || arg.is_volatile()
                || arg.contains_outer()
            {
                return Ok(None);
            }
            position_or_push(&mut distinct_args, arg);
            let (value, condition) = conditional_value(arg, schema)?;
            let value = position_or_push(&mut distinct_values, value);
            let condition = condition.map(|condition| position_or_push(&mut conditions, condition));
            functions.push((function, Some(DistinctArg { value, condition })));
        } else {
            if !params.order_by.is_empty()
                || !matches!(
                    function.func.name(),
                    "count" | "sum" | "avg" | "min" | "max"
                )
            {
                return Ok(None);
            }
            functions.push((function, None));
        }
    }
    if distinct_args.len() < 2 {
        return Ok(None);
    }

    let (keys, key_columns): (Vec<Expr>, Vec<Expr>) = aggregate
        .group_expr
        .iter()
        .map(|expr| inner_key(expr, alias))
        .unzip();
    // The conditions of each distinct value, or `None` if an aggregate takes the value without one.
    let mut value_conditions: Vec<Option<Vec<usize>>> = vec![Some(vec![]); distinct_values.len()];
    for (_, arg) in &functions {
        if let Some(DistinctArg { value, condition }) = *arg {
            match (&mut value_conditions[value], condition) {
                (Some(conditions), Some(condition)) => {
                    position_or_push(conditions, condition);
                }
                (slot, _) => *slot = None,
            }
        }
    }
    // A distinct value that is a grouping key adds no key to its grouping set. A value taken
    // only under conditions is NULL in its key for the rows where no condition holds, which then
    // make one row for each group.
    let mut value_keys: Vec<Option<Expr>> = vec![];
    let mut value_columns: Vec<Expr> = vec![];
    for (value, value_conditions) in distinct_values.iter().zip(&value_conditions) {
        match aggregate
            .group_expr
            .iter()
            .position(|expr| unalias(expr) == *value)
        {
            Some(index) => {
                value_keys.push(None);
                value_columns.push(key_columns[index].clone());
            }
            None => {
                let key = match value_conditions.as_deref() {
                    Some([first, rest @ ..]) => {
                        let any = rest.iter().fold(conditions[*first].clone(), |any, index| {
                            any.or(conditions[*index].clone())
                        });
                        when(any, (*value).clone()).end()?
                    }
                    _ => (*value).clone(),
                };
                let (key, column) = inner_key(&key, alias);
                value_keys.push(Some(key));
                value_columns.push(column);
            }
        }
    }

    let mut sets: Vec<Vec<Expr>> = vec![];
    let value_sets = value_keys
        .iter()
        .map(|key| {
            let mut set = keys.clone();
            set.extend(key.clone());
            position_or_push(&mut sets, set)
        })
        .collect::<Vec<_>>();
    let other_set = functions
        .iter()
        .any(|(_, arg)| arg.is_none())
        .then(|| position_or_push(&mut sets, keys.clone()));
    if sets == [keys.clone()] {
        return Ok(None);
    }

    // The grouping ID of a grouping set has a bit for each distinct key of the inner aggregate,
    // in the order the keys first appear, the last key in the lowest bit, set when the key is
    // not in the set. Two values can share a key, such as one column under two aliases.
    let all_keys = GroupingSet::GroupingSets(sets.clone())
        .distinct_expr()
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    if all_keys.len() > 64 {
        return Ok(None);
    }
    let id_type = Aggregate::grouping_id_type(all_keys.len(), 0);
    let set_filter = |set: usize| -> Result<Option<Expr>> {
        if sets.len() == 1 {
            return Ok(None);
        }
        let id = all_keys.iter().fold(0u64, |id, key| {
            (id << 1) | u64::from(!sets[set].contains(key))
        });
        let id = ScalarValue::UInt64(Some(id)).cast_to(&id_type)?;
        Ok(Some(
            Expr::Column(Column::from_name(Aggregate::INTERNAL_GROUPING_ID)).eq(lit(id)),
        ))
    };

    let mut inner_aggr_expr = vec![];
    let mut flag_columns = Vec::with_capacity(conditions.len());
    for chunk in conditions.chunks(63) {
        let name = alias.next("__distinct_mask");
        let mut mask = None;
        for (index, condition) in chunk.iter().enumerate() {
            let bit = lit(1_i64 << index);
            let value = when((*condition).clone(), bit.clone()).otherwise(lit(0_i64))?;
            mask = Some(match mask {
                Some(mask) => binary_expr(mask, Operator::BitwiseOr, value),
                None => value,
            });
            let masked = binary_expr(
                Expr::Column(Column::from_name(&name)),
                Operator::BitwiseAnd,
                bit,
            );
            flag_columns.push(binary_expr(masked, Operator::NotEq, lit(0_i64)));
        }
        if let Some(mask) = mask {
            inner_aggr_expr.push(bit_or_udaf().call(vec![mask]).alias(&name));
        }
    }
    let mut outer_aggr_expr = vec![];
    for (function, arg) in &functions {
        let (func, column, set, flag) = match arg {
            Some(DistinctArg { value, condition }) => (
                Arc::clone(&function.func),
                value_columns[*value].clone(),
                value_sets[*value],
                condition.map(|condition| flag_columns[condition].clone()),
            ),
            None => {
                let name = alias.next("__distinct_other");
                inner_aggr_expr.push(Expr::AggregateFunction((*function).clone()).alias(&name));
                // The keys alone make one row for each group, whose value either function
                // picks with the type of the value.
                let func = if matches!(function.func.name(), "min" | "max") {
                    Arc::clone(&function.func)
                } else {
                    Arc::new(AggregateUDF::from(Max::new()))
                };
                let Some(set) = other_set else {
                    return Ok(None);
                };
                (func, Expr::Column(Column::from_name(name)), set, None)
            }
        };
        let filter = match (set_filter(set)?, flag) {
            (Some(set), Some(flag)) => Some(and(set, flag)),
            (set, flag) => set.or(flag),
        };
        let null_treatment = if arg.is_some() {
            function.params.null_treatment
        } else {
            None
        };
        outer_aggr_expr.push(
            Expr::AggregateFunction(AggregateFunction::new_udf(
                func,
                vec![column],
                false,
                filter.map(Box::new),
                vec![],
                null_treatment,
            ))
            .alias(alias.next("__distinct_value")),
        );
    }

    let inner_group_expr = if sets.len() == 1 {
        sets.swap_remove(0)
    } else {
        vec![Expr::GroupingSet(GroupingSet::GroupingSets(sets))]
    };
    let inner = Aggregate::try_new(
        Arc::clone(&aggregate.input),
        inner_group_expr,
        inner_aggr_expr,
    )?;
    let outer = Aggregate::try_new(
        Arc::new(LogicalPlan::Aggregate(inner)),
        key_columns,
        outer_aggr_expr,
    )?;
    if outer.schema.fields().len() != aggregate.schema.fields().len()
        || outer
            .schema
            .fields()
            .iter()
            .zip(aggregate.schema.fields())
            .any(|(new, old)| new.data_type() != old.data_type())
    {
        return Ok(None);
    }

    let mut expr = Vec::with_capacity(aggregate.schema.fields().len());
    for (index, (qualifier, field)) in aggregate.schema.iter().enumerate() {
        let mut value = Expr::Column(Column::from(outer.schema.qualified_field(index)));
        // Every grouping set holds the keys, so a key is never NULL, but the grouping sets
        // make its column nullable. The value that `coalesce` adds keeps it non-nullable.
        if index < aggregate.group_expr.len() && !field.is_nullable() {
            let Ok(default) = ScalarValue::new_default(field.data_type()) else {
                return Ok(None);
            };
            value = ScalarUDF::from(CoalesceFunc::new()).call(vec![value, lit(default)]);
        }
        // An aggregate over no rows, such as `count`, can have a value that the outer
        // aggregate does not see when the inner one makes no row.
        if let Some((function, None)) = index
            .checked_sub(aggregate.group_expr.len())
            .and_then(|index| functions.get(index))
        {
            let default = function.func.default_value(field.data_type())?;
            if !default.is_null() {
                value = ScalarUDF::from(CoalesceFunc::new()).call(vec![value, lit(default)]);
            }
        }
        expr.push(value.alias_qualified(qualifier.cloned(), field.name()));
    }
    Ok(Some(LogicalPlan::Projection(Projection::try_new(
        expr,
        Arc::new(LogicalPlan::Aggregate(outer)),
    )?)))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::datasource::provider_as_source;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_aggregate::expr_fn::{array_agg, count, count_distinct, sum};
    use datafusion::optimizer::OptimizerContext;
    use datafusion_expr::{ExprFunctionExt, LogicalPlanBuilder, col};

    use super::*;

    fn plan(group: Vec<Expr>, aggregates: Vec<Expr>) -> Result<LogicalPlan> {
        let schema = Schema::new(vec![
            Field::new("g", DataType::Int64, true),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Int64, true),
            Field::new("k", DataType::Utf8, false),
        ]);
        LogicalPlanBuilder::scan(
            "t",
            provider_as_source(Arc::new(EmptyTable::new(Arc::new(schema)))),
            None,
        )?
        .aggregate(group, aggregates)?
        .build()
    }

    /// The rewritten plan, after checking that it keeps the names and types of the columns.
    fn rewrite(plan: LogicalPlan) -> Result<Option<String>> {
        let schema = Arc::clone(plan.schema());
        let rewritten = MultipleDistinctToGroupingSets.rewrite(plan, &OptimizerContext::new())?;
        assert!(
            rewritten
                .data
                .schema()
                .logically_equivalent_names_and_types(&schema)
        );
        Ok(rewritten
            .transformed
            .then(|| rewritten.data.display_indent().to_string()))
    }

    #[test]
    fn test_distinct_aggregates_of_different_arguments_group_by_grouping_sets() -> Result<()> {
        let plan = plan(
            vec![col("g")],
            vec![
                count_distinct(col("a")),
                count_distinct(col("b")),
                sum(col("c")),
                count(lit(1_i64)),
            ],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: t.g AS g, __distinct_value_1 AS count(DISTINCT t.a), __distinct_value_2 AS count(DISTINCT t.b), __distinct_value_4 AS sum(t.c), coalesce(__distinct_value_6, Int64(0)) AS count(Int64(1))\
                \n  Aggregate: groupBy=[[t.g]], aggr=[[count(t.a) FILTER (WHERE __grouping_id = UInt8(1)) AS __distinct_value_1, count(t.b) FILTER (WHERE __grouping_id = UInt8(2)) AS __distinct_value_2, max(__distinct_other_3) FILTER (WHERE __grouping_id = UInt8(3)) AS __distinct_value_4, max(__distinct_other_5) FILTER (WHERE __grouping_id = UInt8(3)) AS __distinct_value_6]]\
                \n    Aggregate: groupBy=[[GROUPING SETS ((t.g, t.a), (t.g, t.b), (t.g))]], aggr=[[sum(t.c) AS __distinct_other_3, count(Int64(1)) AS __distinct_other_5]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_distinct_argument_that_is_a_key_adds_no_key() -> Result<()> {
        let plan = plan(
            vec![col("a")],
            vec![count_distinct(col("a")), count_distinct(col("b"))],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: t.a AS a, __distinct_value_1 AS count(DISTINCT t.a), __distinct_value_2 AS count(DISTINCT t.b)\
                \n  Aggregate: groupBy=[[t.a]], aggr=[[count(t.a) FILTER (WHERE __grouping_id = UInt8(1)) AS __distinct_value_1, count(t.b) FILTER (WHERE __grouping_id = UInt8(0)) AS __distinct_value_2]]\
                \n    Aggregate: groupBy=[[GROUPING SETS ((t.a), (t.a, t.b))]], aggr=[[]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_count_without_grouping_keys_is_zero_without_rows() -> Result<()> {
        let plan = plan(
            vec![],
            vec![
                count_distinct(col("a")),
                count_distinct(col("b")),
                count(col("c")),
            ],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: __distinct_value_1 AS count(DISTINCT t.a), __distinct_value_2 AS count(DISTINCT t.b), coalesce(__distinct_value_4, Int64(0)) AS count(t.c)\
                \n  Aggregate: groupBy=[[]], aggr=[[count(t.a) FILTER (WHERE __grouping_id = UInt8(1)) AS __distinct_value_1, count(t.b) FILTER (WHERE __grouping_id = UInt8(2)) AS __distinct_value_2, max(__distinct_other_3) FILTER (WHERE __grouping_id = UInt8(3)) AS __distinct_value_4]]\
                \n    Aggregate: groupBy=[[GROUPING SETS ((t.a), (t.b), ())]], aggr=[[count(t.c) AS __distinct_other_3]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_keys_that_are_not_null_stay_not_null() -> Result<()> {
        let plan = plan(
            vec![col("k")],
            vec![count_distinct(col("a")), count_distinct(col("b"))],
        )?;
        let rewritten = MultipleDistinctToGroupingSets.rewrite(plan, &OptimizerContext::new())?;
        assert!(rewritten.transformed);
        assert!(!rewritten.data.schema().field(0).is_nullable());
        assert!(
            rewritten
                .data
                .display_indent()
                .to_string()
                .starts_with("Projection: coalesce(t.k, Utf8(\"\")) AS k,")
        );
        Ok(())
    }

    #[test]
    fn test_grouping_id_wider_than_eight_bits() -> Result<()> {
        let keys = (1..=8_i64).map(|i| col("g") + lit(i)).collect();
        let plan = plan(
            keys,
            vec![count_distinct(col("a")), count_distinct(col("b"))],
        )?;
        let rewritten = rewrite(plan)?.unwrap_or_default();
        // Ten keys of the inner aggregate: the eight grouping keys, then `a` and `b`.
        assert!(rewritten.contains("count(t.a) FILTER (WHERE __grouping_id = UInt16(1))"));
        assert!(rewritten.contains("count(t.b) FILTER (WHERE __grouping_id = UInt16(2))"));
        Ok(())
    }

    fn when(threshold: i64) -> Result<Expr> {
        datafusion_expr::when(col("c").gt(lit(threshold)), col("a")).end()
    }

    #[test]
    fn test_conditions_on_one_value_share_its_grouping_key() -> Result<()> {
        let plan = plan(
            vec![col("g")],
            vec![
                count_distinct(when(0)?),
                count_distinct(when(1)?),
                count_distinct(col("a")),
            ],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: t.g AS g, __distinct_value_2 AS count(DISTINCT CASE WHEN t.c > Int64(0) THEN t.a END), __distinct_value_3 AS count(DISTINCT CASE WHEN t.c > Int64(1) THEN t.a END), __distinct_value_4 AS count(DISTINCT t.a)\
                \n  Aggregate: groupBy=[[t.g]], aggr=[[count(t.a) FILTER (WHERE __distinct_mask_1 & Int64(1) != Int64(0)) AS __distinct_value_2, count(t.a) FILTER (WHERE __distinct_mask_1 & Int64(2) != Int64(0)) AS __distinct_value_3, count(t.a) AS __distinct_value_4]]\
                \n    Aggregate: groupBy=[[t.g, t.a]], aggr=[[bit_or(CASE WHEN t.c > Int64(0) THEN Int64(1) ELSE Int64(0) END | CASE WHEN t.c > Int64(1) THEN Int64(2) ELSE Int64(0) END) AS __distinct_mask_1]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_condition_with_null_else_shares_the_value() -> Result<()> {
        let if_null = datafusion_expr::when(col("c").gt(lit(2_i64)), col("a"))
            .otherwise(lit(ScalarValue::Int64(None)))?;
        let plan = plan(
            vec![],
            vec![count_distinct(when(0)?), count_distinct(if_null)],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: __distinct_value_3 AS count(DISTINCT CASE WHEN t.c > Int64(0) THEN t.a END), __distinct_value_4 AS count(DISTINCT CASE WHEN t.c > Int64(2) THEN t.a ELSE Int64(NULL) END)\
                \n  Aggregate: groupBy=[[]], aggr=[[count(__distinct_key_1) FILTER (WHERE __distinct_mask_2 & Int64(1) != Int64(0)) AS __distinct_value_3, count(__distinct_key_1) FILTER (WHERE __distinct_mask_2 & Int64(2) != Int64(0)) AS __distinct_value_4]]\
                \n    Aggregate: groupBy=[[CASE WHEN t.c > Int64(0) OR t.c > Int64(2) THEN t.a END AS __distinct_key_1]], aggr=[[bit_or(CASE WHEN t.c > Int64(0) THEN Int64(1) ELSE Int64(0) END | CASE WHEN t.c > Int64(2) THEN Int64(2) ELSE Int64(0) END) AS __distinct_mask_2]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_conditions_combine_with_grouping_sets() -> Result<()> {
        let plan = plan(
            vec![col("g")],
            vec![
                count_distinct(when(0)?),
                count_distinct(col("b")),
                sum(col("c")),
            ],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: t.g AS g, __distinct_value_3 AS count(DISTINCT CASE WHEN t.c > Int64(0) THEN t.a END), __distinct_value_4 AS count(DISTINCT t.b), __distinct_value_6 AS sum(t.c)\
                \n  Aggregate: groupBy=[[t.g]], aggr=[[count(__distinct_key_1) FILTER (WHERE __grouping_id = UInt8(1) AND __distinct_mask_2 & Int64(1) != Int64(0)) AS __distinct_value_3, count(t.b) FILTER (WHERE __grouping_id = UInt8(2)) AS __distinct_value_4, max(__distinct_other_5) FILTER (WHERE __grouping_id = UInt8(3)) AS __distinct_value_6]]\
                \n    Aggregate: groupBy=[[GROUPING SETS ((t.g, CASE WHEN t.c > Int64(0) THEN t.a END AS __distinct_key_1), (t.g, t.b), (t.g))]], aggr=[[bit_or(CASE WHEN t.c > Int64(0) THEN Int64(1) ELSE Int64(0) END) AS __distinct_mask_2, sum(t.c) AS __distinct_other_5]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_conditions_beyond_63_use_another_mask() -> Result<()> {
        let aggregates = (0..64)
            .map(|threshold| Ok(count_distinct(when(threshold)?)))
            .collect::<Result<Vec<_>>>()?;
        let rewritten = rewrite(plan(vec![col("g")], aggregates)?)?.unwrap_or_default();
        assert_eq!(rewritten.matches("bit_or(").count(), 2);
        assert!(rewritten.contains(
            "count(__distinct_key_1) FILTER (WHERE __distinct_mask_3 & Int64(1) != Int64(0))"
        ));
        Ok(())
    }

    #[test]
    fn test_arguments_that_share_a_key_count_it_once_in_the_grouping_id() -> Result<()> {
        let distinct = |alias: &str| {
            Expr::AggregateFunction(AggregateFunction::new_udf(
                count_udaf(),
                vec![col("a").alias(alias)],
                true,
                None,
                vec![],
                None,
            ))
        };
        let plan = plan(
            vec![col("g")],
            vec![distinct("x"), distinct("y"), count(lit(1_i64))],
        )?;
        assert_eq!(
            rewrite(plan)?.as_deref(),
            Some(
                "Projection: t.g AS g, __distinct_value_1 AS count(DISTINCT x), __distinct_value_2 AS count(DISTINCT y), coalesce(__distinct_value_4, Int64(0)) AS count(Int64(1))\
                \n  Aggregate: groupBy=[[t.g]], aggr=[[count(t.a) FILTER (WHERE __grouping_id = UInt8(0)) AS __distinct_value_1, count(t.a) FILTER (WHERE __grouping_id = UInt8(0)) AS __distinct_value_2, max(__distinct_other_3) FILTER (WHERE __grouping_id = UInt8(1)) AS __distinct_value_4]]\
                \n    Aggregate: groupBy=[[GROUPING SETS ((t.g, t.a), (t.g))]], aggr=[[count(Int64(1)) AS __distinct_other_3]]\
                \n      TableScan: t"
            )
        );
        Ok(())
    }

    #[test]
    fn test_case_with_other_else_is_its_own_value() -> Result<()> {
        let other_else =
            datafusion_expr::when(col("c").gt(lit(3_i64)), col("a")).otherwise(lit(0_i64))?;
        let plan = plan(
            vec![col("g")],
            vec![count_distinct(when(0)?), count_distinct(other_else)],
        )?;
        let rewritten = rewrite(plan)?.unwrap_or_default();
        assert!(rewritten.contains(
            "GROUPING SETS ((t.g, CASE WHEN t.c > Int64(0) THEN t.a END AS __distinct_key_1), (t.g, CASE WHEN t.c > Int64(3) THEN t.a ELSE Int64(0) END AS __distinct_key_2))"
        ));
        Ok(())
    }

    #[test]
    fn test_conditions_on_a_key_are_kept() -> Result<()> {
        let plan = plan(
            vec![col("a")],
            vec![count_distinct(when(0)?), count_distinct(when(1)?)],
        )?;
        assert_eq!(rewrite(plan)?, None);
        Ok(())
    }

    #[test]
    fn test_other_aggregates_are_kept() -> Result<()> {
        let two_arguments = Expr::AggregateFunction(AggregateFunction::new_udf(
            count_udaf(),
            vec![col("a"), col("c")],
            true,
            None,
            vec![],
            None,
        ));
        for aggregates in [
            vec![count_distinct(col("a")), sum(col("a")).distinct().build()?],
            vec![
                count_distinct(col("a")),
                count(col("b"))
                    .distinct()
                    .filter(col("c").gt(lit(0_i64)))
                    .build()?,
            ],
            vec![
                count_distinct(col("a")),
                count_distinct(col("b")),
                array_agg(col("c")),
            ],
            vec![count_distinct(col("b")), two_arguments],
        ] {
            assert_eq!(rewrite(plan(vec![col("g")], aggregates)?)?, None);
        }
        Ok(())
    }
}
