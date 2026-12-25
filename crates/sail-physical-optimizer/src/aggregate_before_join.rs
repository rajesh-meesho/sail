// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{JoinType, NullEquality};
use datafusion::config::ConfigOptions;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::error::Result;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_expr::expressions::{Column, UnKnownColumn};
use datafusion::physical_expr::projection::update_expr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, GroupClusteringMode, PhysicalGroupBy,
};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};
use sail_common_datafusion::data_type::contains_float;
use sail_physical_plan::skippable_reduce::SkippableReduceExec;

use crate::PhysicalOptimizerRule;
use crate::aggregate_merge::merges_exactly;
use crate::fallible::may_fail;

/// The prefix of the names of the keys of the partial aggregate that the rule adds.
const KEY_PREFIX: &str = "__sail_join_aggregate_key_";

/// Aggregates the rows of one input of a partitioned inner join by its join key before the
/// join, when a partial aggregate above the join takes all its aggregate arguments from that
/// input.
///
/// The added partial aggregate groups the input by its join key and by the group keys that
/// come from it, after the hash repartition on its join key, so all rows of a key are in one
/// partition. The states pass through the join, and a `PartialReduce` aggregate merges them by
/// the original keys in place of the partial aggregate above it. A state that matches several
/// rows of the other input is merged once per match, as its rows would be, so the aggregates
/// must merge exactly. Both aggregates skip a partition whose keys are mostly distinct, as
/// DataFusion does for a partial aggregate, which bounds their cost when they do not reduce the
/// rows, so the rule only runs when that skip is enabled.
///
/// The added aggregate reads rows that the join may drop, so the rule only applies to a join on
/// one key whose other input reads every row of a scan. It only moves group keys and aggregate
/// arguments that cannot fail, and sums and averages of numbers. Keys holding floating-point
/// values are not grouped before the join, since the value that stands for equal keys such as
/// 0.0 and -0.0 would depend on the grouping. Volatile keys and arguments are left alone, since
/// the rule changes the number of rows they are evaluated for.
#[derive(Debug, Default)]
pub struct AggregateBeforeJoin;

impl PhysicalOptimizerRule for AggregateBeforeJoin {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config
            .execution
            .skip_partial_aggregation_probe_ratio_threshold
            >= 1.0
        {
            return Ok(plan);
        }
        plan.transform_up(|node| {
            let Some(aggregate) = node.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(node));
            };
            match aggregate_before_join(aggregate)? {
                Some(plan) => Ok(Transformed::yes(plan)),
                None => Ok(Transformed::no(node)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "AggregateBeforeJoin"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn aggregate_before_join(aggregate: &AggregateExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(matched) = AggregatedJoin::try_new(aggregate)? else {
        return Ok(None);
    };
    let Some(side) = matched.aggregated_side() else {
        return Ok(None);
    };
    let Some(partial) = matched.partial_aggregate(side)? else {
        return Ok(None);
    };
    let states = matched.join_states(side, &partial)?;
    merge_states(aggregate, states)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

impl Side {
    fn other(self) -> Self {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }
}

/// A partial aggregate over an inner join on one key, with its group keys and aggregate
/// arguments in terms of the output of the join.
struct AggregatedJoin<'a> {
    aggregate: &'a AggregateExec,
    join: &'a HashJoinExec,
    left_key: &'a Arc<dyn PhysicalExpr>,
    right_key: &'a Arc<dyn PhysicalExpr>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    arguments: Vec<Vec<Arc<dyn PhysicalExpr>>>,
}

/// The partial aggregate added below the join, and the positions of its keys.
struct PartialAggregate {
    plan: Arc<dyn ExecutionPlan>,
    key_count: usize,
    /// The key of each group key of the original aggregate that comes from the aggregated input.
    key_positions: Vec<Option<usize>>,
    join_key_position: usize,
}

impl<'a> AggregatedJoin<'a> {
    /// Matches a partial aggregate that the rule applies to, over projections of a join.
    fn try_new(aggregate: &'a AggregateExec) -> Result<Option<Self>> {
        let group_by = aggregate.group_expr();
        if *aggregate.mode() != AggregateMode::Partial
            || !group_by.is_single()
            || group_by.expr().is_empty()
            || aggregate.limit_options().is_some()
            || !aggregate.dynamic_expressions_produced().is_empty()
            || !matches!(aggregate.group_clustering_mode(), GroupClusteringMode::None)
            || aggregate.filter_expr().iter().any(Option::is_some)
            || aggregate.properties().output_ordering().is_some()
        {
            return Ok(None);
        }
        let input_schema = aggregate.input_schema();
        for expr in aggregate.aggr_expr() {
            if !merges_after_join(expr, &input_schema)? {
                return Ok(None);
            }
        }

        let mut keys = group_by
            .expr()
            .iter()
            .map(|(expr, _)| Arc::clone(expr))
            .collect::<Vec<_>>();
        let mut arguments = aggregate
            .aggr_expr()
            .iter()
            .map(|expr| expr.expressions())
            .collect::<Vec<_>>();
        let mut input = aggregate.input();
        while let Some(projection) = input.downcast_ref::<ProjectionExec>() {
            let inline = |exprs: &[Arc<dyn PhysicalExpr>]| {
                exprs
                    .iter()
                    .map(|expr| update_expr(expr, projection.expr(), true))
                    .collect::<Result<Option<Vec<_>>>>()
            };
            let Some(inlined) = inline(&keys)? else {
                return Ok(None);
            };
            keys = inlined;
            let Some(inlined) = arguments
                .iter()
                .map(|exprs| inline(exprs))
                .collect::<Result<Option<Vec<_>>>>()?
            else {
                return Ok(None);
            };
            arguments = inlined;
            input = projection.input();
        }
        if keys
            .iter()
            .chain(arguments.iter().flatten())
            .any(is_volatile)
        {
            return Ok(None);
        }

        let Some(join) = input.downcast_ref::<HashJoinExec>() else {
            return Ok(None);
        };
        let [(left_key, right_key)] = join.on() else {
            return Ok(None);
        };
        if *join.join_type() != JoinType::Inner
            || join.filter().is_some()
            || *join.partition_mode() != PartitionMode::Partitioned
            || join.null_equality() != NullEquality::NullEqualsNothing
            || join.null_aware
            || join.fetch().is_some()
        {
            return Ok(None);
        }
        Ok(Some(Self {
            aggregate,
            join,
            left_key,
            right_key,
            keys,
            arguments,
        }))
    }

    /// The aggregated input and the other input.
    fn inputs(&self, side: Side) -> (&'a Arc<dyn ExecutionPlan>, &'a Arc<dyn ExecutionPlan>) {
        match side {
            Side::Left => (self.join.left(), self.join.right()),
            Side::Right => (self.join.right(), self.join.left()),
        }
    }

    fn join_key(&self, side: Side) -> &'a Arc<dyn PhysicalExpr> {
        match side {
            Side::Left => self.left_key,
            Side::Right => self.right_key,
        }
    }

    /// The input and the column of that input of an output column of the join.
    fn source(&self, index: usize) -> (Side, usize) {
        let index = self
            .join
            .projection
            .as_ref()
            .map_or(index, |projection| projection[index]);
        let left_width = self.join.left().schema().fields().len();
        if index < left_width {
            (Side::Left, index)
        } else {
            (Side::Right, index - left_width)
        }
    }

    fn sides_of(&self, expr: &Arc<dyn PhysicalExpr>) -> Vec<Side> {
        let mut sides = collect_columns(expr)
            .iter()
            .map(|column| self.source(column.index()).0)
            .collect::<Vec<_>>();
        sides.sort_by_key(|side| *side == Side::Right);
        sides.dedup();
        sides
    }

    /// Replaces each column of the join output in `expr` with `column` of its index in its input.
    fn rebind(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        column: impl Fn(usize) -> Arc<dyn PhysicalExpr>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Arc::clone(expr)
            .transform(|node| match node.downcast_ref::<Column>() {
                Some(found) => Ok(Transformed::yes(column(self.source(found.index()).1))),
                None => Ok(Transformed::no(node)),
            })
            .data()
    }

    /// The input that holds every aggregate argument. Without arguments, the input that holds
    /// fewer group keys is tried first, the right one on a tie. Each group key must come from
    /// one input, the other input must read every row, and the aggregated input must be
    /// hash-partitioned on its join key, so that all rows of a key are in one partition.
    fn aggregated_side(&self) -> Option<Side> {
        let key_sides = self
            .keys
            .iter()
            .map(|expr| self.sides_of(expr))
            .collect::<Vec<_>>();
        if key_sides.iter().any(|sides| sides.len() > 1) {
            return None;
        }
        let argument_sides = self
            .arguments
            .iter()
            .flatten()
            .flat_map(|expr| self.sides_of(expr))
            .collect::<Vec<_>>();
        let candidates = match argument_sides.first() {
            Some(side) if argument_sides.iter().all(|other| other == side) => vec![*side],
            Some(_) => return None,
            None => {
                let count = |side: Side| key_sides.iter().filter(|s| s.contains(&side)).count();
                if count(Side::Left) < count(Side::Right) {
                    vec![Side::Left, Side::Right]
                } else {
                    vec![Side::Right, Side::Left]
                }
            }
        };
        candidates.into_iter().find(|side| {
            let (aggregated, other) = self.inputs(*side);
            let key = self.join_key(*side);
            reads_every_row(other)
                && aggregated
                    .downcast_ref::<RepartitionExec>()
                    .is_some_and(|repartition| {
                        !repartition.preserve_order()
                            && matches!(
                                repartition.partitioning(),
                                Partitioning::Hash(exprs, _)
                                    if exprs.len() == 1 && exprs.iter().all(|expr| expr == key)
                            )
                    })
        })
    }

    /// The partial aggregate of the aggregated input, grouped by the group keys that come from
    /// it and by its join key, each once.
    fn partial_aggregate(&self, side: Side) -> Result<Option<PartialAggregate>> {
        let (aggregated, _) = self.inputs(side);
        let schema = aggregated.schema();
        let input_column = |index: usize| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(schema.field(index).name(), index))
        };
        let join_key = self.join_key(side);
        if contains_float(&join_key.data_type(&schema)?) {
            return Ok(None);
        }
        let mut keys: Vec<Arc<dyn PhysicalExpr>> = vec![];
        let mut position = |expr: Arc<dyn PhysicalExpr>| -> usize {
            match keys.iter().position(|key| key.as_ref() == expr.as_ref()) {
                Some(index) => index,
                None => {
                    keys.push(expr);
                    keys.len() - 1
                }
            }
        };
        let mut key_positions = vec![];
        for expr in &self.keys {
            if self.sides_of(expr).first() != Some(&side) {
                key_positions.push(None);
                continue;
            }
            let expr = self.rebind(expr, input_column)?;
            if may_fail(&expr, &schema) || contains_float(&expr.data_type(&schema)?) {
                return Ok(None);
            }
            key_positions.push(Some(position(expr)));
        }
        let join_key_position = position(Arc::clone(join_key));
        let mut aggregates = vec![];
        for (expr, arguments) in self.aggregate.aggr_expr().iter().zip(&self.arguments) {
            let arguments = arguments
                .iter()
                .map(|argument| self.rebind(argument, input_column))
                .collect::<Result<Vec<_>>>()?;
            if arguments.iter().any(|argument| may_fail(argument, &schema)) {
                return Ok(None);
            }
            let Some(rebound) = expr.with_new_expressions(arguments, vec![]) else {
                return Ok(None);
            };
            aggregates.push(Arc::new(rebound));
        }
        let key_count = keys.len();
        let group_by = keys
            .into_iter()
            .enumerate()
            .map(|(index, expr)| (expr, format!("{KEY_PREFIX}{index}")))
            .collect();
        let plan = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_by),
            aggregates,
            vec![None; self.aggregate.aggr_expr().len()],
            Arc::clone(aggregated),
            Arc::clone(&schema),
        )?);
        Ok(Some(PartialAggregate {
            plan,
            key_count,
            key_positions,
            join_key_position,
        }))
    }

    /// Joins the states of the partial aggregate with the other input, and projects the group
    /// keys followed by the states, as the original partial aggregate outputs them.
    fn join_states(
        &self,
        side: Side,
        partial: &PartialAggregate,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (_, other) = self.inputs(side);
        let partial_schema = partial.plan.schema();
        let partial_key = Arc::new(Column::new(
            partial_schema.field(partial.join_key_position).name(),
            partial.join_key_position,
        )) as Arc<dyn PhysicalExpr>;
        let other_key = Arc::clone(self.join_key(side.other()));
        let (left, right, on, partial_offset, other_offset) = match side {
            Side::Left => (
                Arc::clone(&partial.plan),
                Arc::clone(other),
                (partial_key, other_key),
                0,
                partial_schema.fields().len(),
            ),
            Side::Right => (
                Arc::clone(other),
                Arc::clone(&partial.plan),
                (other_key, partial_key),
                other.schema().fields().len(),
                0,
            ),
        };
        let joined = Arc::new(HashJoinExec::try_new(
            left,
            right,
            vec![on],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?) as Arc<dyn ExecutionPlan>;
        let joined_schema = joined.schema();
        let joined_column = |index: usize| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(joined_schema.field(index).name(), index))
        };
        let mut exprs = vec![];
        let names = self
            .aggregate
            .group_expr()
            .expr()
            .iter()
            .map(|(_, name)| name);
        for ((expr, name), position) in self.keys.iter().zip(names).zip(&partial.key_positions) {
            let expr = match position {
                Some(position) => joined_column(partial_offset + position),
                None => self.rebind(expr, |index| joined_column(other_offset + index))?,
            };
            exprs.push(ProjectionExpr::new(expr, name.clone()));
        }
        for index in partial.key_count..partial_schema.fields().len() {
            exprs.push(ProjectionExpr::new(
                joined_column(partial_offset + index),
                partial_schema.field(index).name().clone(),
            ));
        }
        Ok(Arc::new(ProjectionExec::try_new(exprs, joined)?))
    }
}

/// Merges the joined states by the group keys of the original partial aggregate, in its place.
fn merge_states(
    aggregate: &AggregateExec,
    states: Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let schema = states.schema();
    // The states pass through the merge unchanged when it is skipped, so they already have the
    // fields of its output.
    if schema.fields() != aggregate.schema().fields() {
        return Ok(None);
    }
    let keys = aggregate
        .group_expr()
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (_, name))| {
            let key = Column::new(schema.field(index).name(), index);
            (Arc::new(key) as Arc<dyn PhysicalExpr>, name.clone())
        })
        .collect();
    let merged = Arc::new(SkippableReduceExec::new(Arc::new(AggregateExec::try_new(
        AggregateMode::PartialReduce,
        PhysicalGroupBy::new_single(keys),
        aggregate.aggr_expr().to_vec(),
        vec![None; aggregate.aggr_expr().len()],
        states,
        aggregate.input_schema(),
    )?)));
    // The final aggregate above reads the states by position, and may rely on a hash
    // partitioning on output columns. A key that is not an output column is unknown and
    // satisfies nothing.
    if merged.schema().fields() != aggregate.schema().fields() {
        return Ok(None);
    }
    let partitioning = aggregate.properties().output_partitioning();
    if let Partitioning::Hash(exprs, _) = partitioning
        && exprs
            .iter()
            .all(|expr| expr.downcast_ref::<UnKnownColumn>().is_none())
        && merged.properties().output_partitioning() != partitioning
    {
        return Ok(None);
    }
    Ok(Some(merged))
}

/// Returns whether the plan returns every row of a file scan without a filter, or of a table
/// in memory.
fn reads_every_row(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.fetch().is_some() {
        return false;
    }
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        return reads_every_row(repartition.input());
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        return reads_every_row(projection.input());
    }
    let Some(scan) = plan.downcast_ref::<DataSourceExec>() else {
        return false;
    };
    let source = scan.data_source();
    source.downcast_ref::<MemorySourceConfig>().is_some()
        || source
            .downcast_ref::<FileScanConfig>()
            .is_some_and(|config| config.file_source().filter().is_none())
}

/// Returns whether the partial states of the aggregate can be merged after the join, given the
/// input schema of the aggregate. The added aggregate also adds the states of rows that the
/// join drops, so a sum or an average is only moved over numbers, whose addition does not
/// raise errors.
fn merges_after_join(expr: &AggregateFunctionExpr, schema: &Schema) -> Result<bool> {
    if !expr.order_bys().is_empty() || !merges_exactly(expr, schema)? {
        return Ok(false);
    }
    if matches!(expr.fun().name(), "sum" | "avg") {
        return Ok(expr
            .state_fields()?
            .iter()
            .all(|field| field.data_type().is_numeric()));
    }
    Ok(true)
}
