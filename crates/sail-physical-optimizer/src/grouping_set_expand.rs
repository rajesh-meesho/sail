// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion::physical_expr::expressions::{CaseExpr, CastExpr, Column, Literal};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, GroupClusteringMode, PhysicalGroupBy,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion_expr::Aggregate;
use sail_physical_plan::grouping_set_expand::GroupingSetExpandExec;

use crate::PhysicalOptimizerRule;
use crate::guarded_boolean::guard_expr;

/// The prefix of the names of the aggregate arguments and filters that the rule computes in a
/// projection below the expansion.
const ARGUMENT_PREFIX: &str = "__sail_grouping_set_argument_";

/// Aggregates a partial aggregate with grouping sets at its finest set first when the sets
/// allow it, as [`aggregate_finest_set_first`] describes. Otherwise, it writes the input of a
/// partial aggregate with grouping sets once per set with
/// [`GroupingSetExpandExec`], and aggregates the expanded rows with one grouping set.
///
/// DataFusion skips partial aggregation when the keys are mostly distinct only for an
/// aggregate with one grouping set. With the rows expanded, the partial aggregate compares the
/// groups with the expanded rows, so it skips for distinct keys such as those of
/// `count(DISTINCT a), count(DISTINCT b)` and keeps aggregating for a rollup whose coarse sets
/// reduce the rows.
///
/// Aggregate arguments and filters that are not columns or literals are computed once per input
/// row in a projection below the expansion. An argument of an aggregate with a filter is
/// computed only on the rows that the filter selects, as the aggregate computes it, and the AND
/// and OR guards cover the projection as they cover the arguments of an aggregate.
#[derive(Debug, Default)]
pub struct ExpandPartialGroupingSets;

impl PhysicalOptimizerRule for ExpandPartialGroupingSets {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let skips_partial_aggregation = config
            .execution
            .skip_partial_aggregation_probe_ratio_threshold
            < 1.0;
        plan.transform_up(|node| {
            let Some(aggregate) = node.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(node));
            };
            if !is_partial_with_grouping_sets(aggregate) {
                return Ok(Transformed::no(node));
            }
            if let Some(plan) = aggregate_finest_set_first(aggregate)? {
                return Ok(Transformed::yes(plan));
            }
            if !skips_partial_aggregation {
                return Ok(Transformed::no(node));
            }
            match expand_grouping_sets(aggregate)? {
                Some(plan) => Ok(Transformed::yes(plan)),
                None => Ok(Transformed::no(node)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "ExpandPartialGroupingSets"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn is_partial_with_grouping_sets(aggregate: &AggregateExec) -> bool {
    let group_by = aggregate.group_expr();
    *aggregate.mode() == AggregateMode::Partial
        && !group_by.is_single()
        && !group_by.expr().is_empty()
        && aggregate.limit_options().is_none()
        && aggregate.dynamic_expressions_produced().is_empty()
        && matches!(aggregate.group_clustering_mode(), GroupClusteringMode::None)
        && aggregate
            .aggr_expr()
            .iter()
            .all(|expr| expr.order_bys().is_empty())
}

/// The aggregate functions whose states merge to the same result whichever rows each state
/// covers, provided that the states hold no floating-point values.
const EXACT_MERGE_FUNCTIONS: &[&str] = &[
    "count", "sum", "avg", "min", "max", "bool_and", "bool_or", "bit_and", "bit_or", "bit_xor",
];

/// The aggregate functions whose states merge exactly for any type, since the merge picks one
/// of the values.
const SELECTING_FUNCTIONS: &[&str] = &["min", "max"];

/// Returns whether the aggregate is `avg` of an integer of at most 32 bits cast to a double.
/// The sum in its state then holds whole numbers, which a double adds exactly in any order
/// while the sum stays within 2^53.
fn is_average_of_small_integers(expr: &AggregateFunctionExpr, schema: &Schema) -> Result<bool> {
    let arguments = expr.expressions();
    let [argument] = arguments.as_slice() else {
        return Ok(false);
    };
    let Some(cast) = argument.downcast_ref::<CastExpr>() else {
        return Ok(false);
    };
    Ok(expr.fun().name() == "avg"
        && *cast.cast_type() == DataType::Float64
        && matches!(
            cast.expr().data_type(schema)?,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
        ))
}

/// Aggregates a partial aggregate with grouping sets at the set that holds the keys of all the
/// other sets, as ROLLUP and CUBE have, writes the partial states once per set with
/// [`GroupingSetExpandExec`], and merges the states per set with a `PartialReduce` aggregate.
/// Each input row then updates one group, and each set reads the groups of the finest set. The
/// merge sends the final aggregate one state per group of each set, so the coarse sets, such as
/// the grand total, do not send it a state for each group of the finest set.
///
/// The final aggregate merges the states of each set's groups, so the rule applies only when
/// each state merges to the same result whichever rows it covers: no DISTINCT, and no
/// floating-point state other than that of `min` and `max` and of `avg` of small integers.
fn aggregate_finest_set_first(aggregate: &AggregateExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let group_by = aggregate.group_expr();
    // A mask is `true` for a key that is NULL in the set.
    let groups = group_by.groups();
    let finest = (0..group_by.expr().len())
        .map(|index| groups.iter().all(|group| group[index]))
        .collect::<Vec<_>>();
    if groups.len() < 2 || !groups.contains(&finest) {
        return Ok(None);
    }
    let input_schema = aggregate.input_schema();
    for expr in aggregate.aggr_expr() {
        let name = expr.fun().name();
        if expr.is_distinct() || !EXACT_MERGE_FUNCTIONS.contains(&name) {
            return Ok(None);
        }
        let float_state = expr
            .state_fields()?
            .iter()
            .any(|field| field.data_type().is_floating());
        if float_state
            && !SELECTING_FUNCTIONS.contains(&name)
            && !is_average_of_small_integers(expr, &input_schema)?
        {
            return Ok(None);
        }
    }

    let partial = Arc::new(AggregateExec::try_new(
        AggregateMode::Partial,
        PhysicalGroupBy::new_single(group_by.expr().to_vec()),
        aggregate.aggr_expr().to_vec(),
        aggregate.filter_expr().to_vec(),
        Arc::clone(aggregate.input()),
        Arc::clone(&input_schema),
    )?);
    let partial_schema = partial.schema();
    let key_count = group_by.expr().len();
    let partial_keys = group_by
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (_, name))| {
            (
                Arc::new(Column::new(partial_schema.field(index).name(), index))
                    as Arc<dyn PhysicalExpr>,
                name.clone(),
            )
        })
        .collect::<Vec<_>>();
    let sets = PhysicalGroupBy::new(
        partial_keys,
        group_by.null_expr().to_vec(),
        groups.to_vec(),
        true,
    );
    let expand = Arc::new(GroupingSetExpandExec::try_new(partial, Arc::new(sets))?);

    // The merging aggregate reads the keys and the grouping ID, followed by the states.
    let expand_schema = expand.schema();
    let state_count = partial_schema.fields().len() - key_count;
    let key_offset = partial_schema.fields().len();
    let column = |index: usize, name: &str| {
        ProjectionExpr::new(
            Arc::new(Column::new(expand_schema.field(index).name(), index))
                as Arc<dyn PhysicalExpr>,
            name.to_string(),
        )
    };
    let mut projection = group_by
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (_, name))| column(key_offset + index, name))
        .collect::<Vec<_>>();
    projection.push(column(
        key_offset + key_count,
        Aggregate::INTERNAL_GROUPING_ID,
    ));
    projection.extend(
        (key_count..key_count + state_count)
            .map(|index| column(index, partial_schema.field(index).name())),
    );
    let projection = Arc::new(ProjectionExec::try_new(projection, expand)?);
    let projection_schema = projection.schema();
    let merge_keys = (0..=key_count)
        .map(|index| {
            let name = projection_schema.field(index).name();
            (
                Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>,
                name.clone(),
            )
        })
        .collect::<Vec<_>>();
    let merged = AggregateExec::try_new(
        AggregateMode::PartialReduce,
        PhysicalGroupBy::new_single(merge_keys),
        aggregate.aggr_expr().to_vec(),
        vec![None; aggregate.aggr_expr().len()],
        projection,
        input_schema,
    )?;
    // The aggregate above reads the output by position, so the rule keeps the plan unless the
    // output fields are the same.
    if merged.schema().fields() != aggregate.schema().fields() {
        return Ok(None);
    }
    Ok(Some(Arc::new(merged)))
}

fn expand_grouping_sets(aggregate: &AggregateExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let group_by = aggregate.group_expr();
    let input = aggregate.input();
    let input_schema = input.schema();
    let mut arguments = ComputedArguments::new(input_schema.fields().len());
    let mut aggr_args = Vec::with_capacity(aggregate.aggr_expr().len());
    for (expr, filter) in aggregate.aggr_expr().iter().zip(aggregate.filter_expr()) {
        let mut args = vec![];
        for arg in expr.expressions() {
            let arg = match filter {
                Some(filter) if !is_column_or_literal(&arg) => Arc::new(CaseExpr::try_new(
                    None,
                    vec![(Arc::clone(filter), arg)],
                    None,
                )?)
                    as Arc<dyn PhysicalExpr>,
                _ => arg,
            };
            args.push(arguments.column_for(&arg, &input_schema)?);
        }
        aggr_args.push(args);
    }
    let filter_expr = aggregate
        .filter_expr()
        .iter()
        .map(|filter| {
            filter
                .as_ref()
                .map(|filter| arguments.column_for(filter, &input_schema))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;

    let input = if arguments.exprs.is_empty() {
        Arc::clone(input)
    } else {
        let mut projection = input_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                ProjectionExpr::new(
                    Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                    field.name().clone(),
                )
            })
            .collect::<Vec<_>>();
        projection.extend(
            arguments
                .exprs
                .into_iter()
                .map(|e| ProjectionExpr::new(e.guarded, e.name)),
        );
        Arc::new(ProjectionExec::try_new(projection, Arc::clone(input))?)
    };

    let expand = Arc::new(GroupingSetExpandExec::try_new(
        input,
        Arc::new(group_by.clone()),
    )?);
    let expand_schema = expand.schema();
    let key_offset = expand_schema.fields().len() - group_by.expr().len() - 1;
    let mut keys = group_by
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (_, name))| {
            let column = key_offset + index;
            (
                Arc::new(Column::new(expand_schema.field(column).name(), column))
                    as Arc<dyn PhysicalExpr>,
                name.clone(),
            )
        })
        .collect::<Vec<_>>();
    let id = expand_schema.fields().len() - 1;
    keys.push((
        Arc::new(Column::new(expand_schema.field(id).name(), id)),
        Aggregate::INTERNAL_GROUPING_ID.to_string(),
    ));

    // Some aggregate functions read the input schema when they create their accumulators, so
    // each aggregate is built again for the expanded input. The rule keeps the plan unless each
    // keeps its output field.
    let mut aggr_expr = Vec::with_capacity(aggr_args.len());
    for (expr, args) in aggregate.aggr_expr().iter().zip(aggr_args) {
        let mut builder = AggregateExprBuilder::new(Arc::new(expr.fun().clone()), args)
            .schema(Arc::clone(&expand_schema))
            .alias(expr.name())
            .with_ignore_nulls(expr.ignore_nulls())
            .with_distinct(expr.is_distinct())
            .with_reversed(expr.is_reversed());
        if let Some(display) = expr.human_display() {
            builder = builder.human_display(display);
        }
        if let Some(alias) = expr.human_display_alias() {
            builder = builder.human_display_alias(alias);
        }
        let Ok(rebuilt) = builder.build() else {
            return Ok(None);
        };
        if rebuilt.field() != expr.field() {
            return Ok(None);
        }
        aggr_expr.push(Arc::new(rebuilt) as Arc<AggregateFunctionExpr>);
    }

    let expanded = AggregateExec::try_new(
        AggregateMode::Partial,
        PhysicalGroupBy::new_single(keys),
        aggr_expr,
        filter_expr,
        expand,
        Arc::clone(&expand_schema),
    )?;
    // The aggregate above reads the output by position, so the rule keeps the plan unless the
    // output fields are the same.
    if expanded.schema().fields() != aggregate.schema().fields() {
        return Ok(None);
    }
    Ok(Some(Arc::new(expanded)))
}

fn is_column_or_literal(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Column>().is_some() || expr.downcast_ref::<Literal>().is_some()
}

/// An aggregate argument or filter that is computed in a projection below the expansion.
struct ComputedArgument {
    /// The expression as the aggregate holds it.
    expr: Arc<dyn PhysicalExpr>,
    /// The expression as the projection computes it, with its guards.
    guarded: Arc<dyn PhysicalExpr>,
    name: String,
}

/// The aggregate arguments and filters that are computed in a projection below the expansion.
struct ComputedArguments {
    offset: usize,
    exprs: Vec<ComputedArgument>,
}

impl ComputedArguments {
    fn new(offset: usize) -> Self {
        Self {
            offset,
            exprs: vec![],
        }
    }

    /// Returns the expression as it is if it is a column or a literal, and otherwise a column of
    /// the projection that computes it.
    fn column_for(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        if is_column_or_literal(expr) {
            return Ok(Arc::clone(expr));
        }
        let index = match self.exprs.iter().position(|e| &e.expr == expr) {
            Some(index) => index,
            None => {
                self.exprs.push(ComputedArgument {
                    expr: Arc::clone(expr),
                    guarded: guard_expr(expr, schema)?.data,
                    name: format!("{ARGUMENT_PREFIX}{}", self.exprs.len()),
                });
                self.exprs.len() - 1
            }
        };
        Ok(Arc::new(Column::new(
            &self.exprs[index].name,
            self.offset + index,
        )))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Float64Array, Int32Array, Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::ScalarValue;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::functions_aggregate::average::avg_udaf;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_aggregate::min_max::{max_udaf, min_udaf};
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::AggregateUDF;
    use datafusion::physical_expr::expressions::{BinaryExpr, lit};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::SessionContext;

    use super::*;

    fn input() -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
            Field::new("d", DataType::Float64, true),
            Field::new("i", DataType::Int32, true),
        ]));
        let batch = |a: Vec<Option<i64>>, b: Vec<Option<i64>>, v: Vec<Option<i64>>| {
            let d = v
                .iter()
                .map(|v| v.map(|v| v as f64 / 3.0))
                .collect::<Vec<_>>();
            let i = v
                .iter()
                .map(|v| v.map(|v| v as i32 * 1_000_003))
                .collect::<Vec<_>>();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(a)),
                    Arc::new(Int64Array::from(b)),
                    Arc::new(Int64Array::from(v)),
                    Arc::new(Float64Array::from(d)),
                    Arc::new(Int32Array::from(i)),
                ],
            )
        };
        let first = batch(
            vec![Some(1), Some(1), Some(1), Some(2), None],
            vec![Some(10), Some(10), None, Some(20), Some(10)],
            vec![Some(1), Some(2), Some(3), None, Some(5)],
        )?;
        let second = batch(
            vec![Some(1), Some(2), Some(2), None, None],
            vec![None, Some(20), Some(30), None, Some(10)],
            vec![Some(7), Some(8), Some(9), Some(10), None],
        )?;
        Ok(MemorySourceConfig::try_new_exec(
            &[vec![first], vec![second]],
            schema,
            None,
        )?)
    }

    /// ROLLUP(a, b), with `true` for a key that is NULL in the set.
    const ROLLUP: &[[bool; 2]] = &[[false, false], [false, true], [true, true]];

    /// A ROLLUP over `a` and `b`, aggregated in two phases.
    fn rollup(
        input: Arc<dyn ExecutionPlan>,
        functions: &[(Arc<AggregateUDF>, &str)],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        grouping_sets(input, functions, ROLLUP)
    }

    /// Grouping sets over `a` and `b`, aggregated in two phases.
    fn grouping_sets(
        input: Arc<dyn ExecutionPlan>,
        functions: &[(Arc<AggregateUDF>, &str)],
        sets: &[[bool; 2]],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = input.schema();
        let column = |name: &str| -> Result<Arc<dyn PhysicalExpr>> {
            Ok(Arc::new(Column::new_with_schema(name, &schema)?))
        };
        let null = lit(ScalarValue::Int64(None));
        let group_by = PhysicalGroupBy::new(
            vec![
                (column("a")?, "a".to_string()),
                (column("b")?, "b".to_string()),
            ],
            vec![
                (Arc::clone(&null), "a".to_string()),
                (null, "b".to_string()),
            ],
            sets.iter().map(|set| set.to_vec()).collect(),
            true,
        );
        let mut aggr_expr = vec![];
        let mut filter_expr = vec![];
        for (index, (function, argument)) in functions.iter().enumerate() {
            // `double:x` is `x` cast to a double.
            let argument = match argument.strip_prefix("double:") {
                Some(name) => Arc::new(CastExpr::new(column(name)?, DataType::Float64, None)),
                None => column(argument)?,
            };
            aggr_expr.push(Arc::new(
                AggregateExprBuilder::new(Arc::clone(function), vec![argument])
                    .schema(Arc::clone(&schema))
                    .alias(format!("agg{index}"))
                    .build()?,
            ));
            // The last aggregate reads the rows with `v > 2` only.
            filter_expr.push((index + 1 == functions.len()).then(|| {
                Arc::new(BinaryExpr::new(
                    Arc::new(Column::new("v", 2)),
                    datafusion::logical_expr::Operator::Gt,
                    lit(2_i64),
                )) as Arc<dyn PhysicalExpr>
            }));
        }
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggr_expr.clone(),
            filter_expr,
            input,
            Arc::clone(&schema),
        )?);
        Ok(Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggr_expr.clone(),
            vec![None; aggr_expr.len()],
            Arc::new(CoalescePartitionsExec::new(partial)),
            schema,
        )?))
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Result<Vec<String>> {
        let batches = collect(plan, SessionContext::new().task_ctx()).await?;
        let text = pretty_format_batches(&batches)?.to_string();
        let mut lines = text.lines().map(str::to_string).collect::<Vec<_>>();
        lines.sort();
        Ok(lines)
    }

    fn display(plan: &Arc<dyn ExecutionPlan>) -> String {
        displayable(plan.as_ref()).indent(true).to_string()
    }

    /// Whether the plan expands the states of a partial aggregate, which the display lists
    /// above the aggregate, and merges them.
    fn aggregates_finest_set_first(text: &str) -> bool {
        match (
            text.find("GroupingSetExpandExec"),
            text.find("AggregateExec: mode=Partial,"),
        ) {
            (Some(expand), Some(partial)) => {
                expand < partial && text.contains("AggregateExec: mode=PartialReduce")
            }
            _ => false,
        }
    }

    #[tokio::test]
    async fn rollups_aggregate_the_finest_set_first() -> Result<()> {
        let functions = [
            (sum_udaf(), "v"),
            (count_udaf(), "v"),
            (min_udaf(), "d"),
            (max_udaf(), "v"),
            (sum_udaf(), "v"),
        ];
        let plan = rollup(input()?, &functions)?;
        let optimized =
            ExpandPartialGroupingSets.optimize(Arc::clone(&plan), &ConfigOptions::default())?;
        let text = display(&optimized);
        assert!(aggregates_finest_set_first(&text), "{text}");
        assert!(
            text.contains("mode=Partial, gby=[a@0 as a, b@1 as b]"),
            "{text}"
        );
        assert_eq!(run(optimized).await?, run(plan).await?);
        Ok(())
    }

    #[tokio::test]
    async fn sets_with_a_set_of_all_keys_aggregate_the_finest_set_first() -> Result<()> {
        let functions = [(sum_udaf(), "v"), (count_udaf(), "v")];
        for (sets, rewritten) in [
            // (a, b), (a), (b)
            (&[[false, false], [false, true], [true, false]][..], true),
            // (a), (b), ()
            (&[[false, true], [true, false], [true, true]][..], false),
            // (a, b) twice
            (&[[false, false], [false, false]][..], true),
        ] {
            let plan = grouping_sets(input()?, &functions, sets)?;
            let optimized =
                ExpandPartialGroupingSets.optimize(Arc::clone(&plan), &ConfigOptions::default())?;
            let text = display(&optimized);
            assert_eq!(aggregates_finest_set_first(&text), rewritten, "{text}");
            assert_eq!(run(optimized).await?, run(plan).await?);
        }
        Ok(())
    }

    #[tokio::test]
    async fn rollups_average_small_integers_at_the_finest_set_first() -> Result<()> {
        for (argument, rewritten) in [("double:i", true), ("double:v", false)] {
            let plan = rollup(input()?, &[(avg_udaf(), argument), (count_udaf(), "v")])?;
            let optimized =
                ExpandPartialGroupingSets.optimize(Arc::clone(&plan), &ConfigOptions::default())?;
            let text = display(&optimized);
            assert_eq!(aggregates_finest_set_first(&text), rewritten, "{text}");
            assert_eq!(run(optimized).await?, run(plan).await?);
        }
        Ok(())
    }

    #[tokio::test]
    async fn rollups_with_floating_point_states_keep_the_sets_in_one_aggregate() -> Result<()> {
        for functions in [
            vec![(sum_udaf(), "v"), (sum_udaf(), "d")],
            vec![(avg_udaf(), "d"), (count_udaf(), "v")],
        ] {
            let plan = rollup(input()?, &functions)?;
            let optimized =
                ExpandPartialGroupingSets.optimize(Arc::clone(&plan), &ConfigOptions::default())?;
            let text = display(&optimized);
            assert!(!aggregates_finest_set_first(&text), "{text}");
            assert_eq!(run(optimized).await?, run(plan).await?);
        }
        Ok(())
    }
}
