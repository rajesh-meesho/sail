// SPDX-License-Identifier: Apache-2.0

//! Filters on the probe input of the partitioned hash joins of a job, from a summary of the
//! build keys (see [`sail_physical_plan::join_filter`]).

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    ColumnStatistics, JoinSide, JoinType, NullEquality, Result, internal_err,
};
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr, IsNotNullExpr};
use datafusion::physical_expr::projection::update_expr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{
    EquivalenceProperties, Partitioning, PhysicalExpr, split_conjunction,
};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::filter_pushdown::{
    ChildFilterPushdownResult, ChildPushdownResult, FilterPushdownPhase,
};
use datafusion::physical_plan::joins::utils::build_join_schema;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use sail_physical_optimizer::sail_statistics_registry;
use sail_physical_plan::join_filter::{
    JoinFilterExec, JoinFilterSummaryExec, JoinFilterValueLimits,
};

use super::planner::contains_file_scan;
use crate::job_graph::JoinFilterOptions;

/// Adds a [`JoinFilterExec`] to the probe input of each partitioned hash join whose build
/// input is small and drops rows, below the exchanges of the probe input. The summary of the
/// build keys reads the stage that shuffles the build input for the join.
///
/// Each join is judged on the plan before any join filter is added, since the operators that
/// this adds have no statistics, and by the statistics that Sail plans joins with.
pub(super) fn plan_join_filters(
    plan: Arc<dyn ExecutionPlan>,
    options: &JoinFilterOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    let statistics = StatisticsContext::new_with_registry(sail_statistics_registry());
    let mut id = 0;
    plan.transform_down(|plan| {
        let Some(rewritten) = add_join_filter(&plan, options, &statistics, id)? else {
            return Ok(Transformed::no(plan));
        };
        id += 1;
        Ok(Transformed::yes(rewritten))
    })
    .data()
}

fn add_join_filter(
    plan: &Arc<dyn ExecutionPlan>,
    options: &JoinFilterOptions,
    statistics: &StatisticsContext,
    id: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    // The join must not output probe rows without a match, and null keys must not match.
    let drops_unmatched_probe_rows = matches!(
        join.join_type(),
        JoinType::Inner
            | JoinType::Left
            | JoinType::LeftSemi
            | JoinType::LeftAnti
            | JoinType::LeftMark
            | JoinType::RightSemi
    );
    if *join.partition_mode() != PartitionMode::Partitioned {
        return Ok(None);
    }
    if !drops_unmatched_probe_rows {
        return no_join_filter(join, format_args!("it outputs unmatched probe rows"));
    }
    if join.null_equality() != NullEquality::NullEqualsNothing {
        return no_join_filter(join, format_args!("its null keys match"));
    }
    if join.null_aware {
        return no_join_filter(join, format_args!("it is null-aware"));
    }
    let (build_schema, probe_schema) = (join.left().schema(), join.right().schema());
    for (left, right) in join.on() {
        let (build_type, probe_type) = (
            left.data_type(&build_schema)?,
            right.data_type(&probe_schema)?,
        );
        if !is_join_filter_key_type(&build_type) || probe_type != build_type {
            return no_join_filter(
                join,
                format_args!(
                    "the keys {left} and {right} have types {build_type} and {probe_type}"
                ),
            );
        }
    }
    let (build_keys, probe_keys): (Vec<_>, Vec<_>) = join
        .on()
        .iter()
        .map(|(left, right)| (Arc::clone(left), Arc::clone(right)))
        .unzip();
    // The summary reads the rows that the build input shuffles, whose keys include the keys
    // of the build rows.
    let Some((shuffle, build_keys)) = find_build_shuffle(join.left(), build_keys)? else {
        return no_join_filter(join, format_args!("the build keys reach no shuffle"));
    };
    let Some(shuffle_input) = shuffle
        .downcast_ref::<RepartitionExec>()
        .map(|repartition| repartition.input())
    else {
        return internal_err!("the build input of a join filter must be shuffled");
    };
    let build_schema = shuffle.schema();
    // The summary reads only the columns of the build keys.
    let (projection, build_keys) = project_keys(&build_schema, build_keys)?;
    let read_columns = match &projection {
        Some(projection) => projection.clone(),
        None => (0..build_schema.fields().len()).collect(),
    };
    let build_statistics = statistics.compute(shuffle.as_ref(), &StatisticsArgs::new())?;
    let Some(&rows) = build_statistics.num_rows.get_value() else {
        return no_join_filter(join, format_args!("the build input has no row estimate"));
    };
    let bytes = estimated_bytes(
        rows,
        &build_schema,
        &build_statistics.column_statistics,
        &read_columns,
    );
    if rows > options.max_build_rows {
        return no_join_filter(join, format_args!("the build input has {rows} rows"));
    }
    if bytes > options.max_build_key_bytes {
        return no_join_filter(
            join,
            format_args!("the build keys have {bytes} bytes in {rows} rows"),
        );
    }
    if !drops_rows(shuffle_input)? {
        return no_join_filter(join, format_args!("the build input drops no rows"));
    }
    // The probe input must be much larger than the build input, or scan files when its size
    // is unknown, so that the rows it drops pay for reading the build input a second time in
    // the summary stage.
    let probe_rows = statistics
        .compute(join.right().as_ref(), &StatisticsArgs::new())?
        .num_rows;
    let large_probe = match probe_rows.get_value() {
        Some(&probe_rows) => probe_rows >= rows.saturating_mul(10),
        None => contains_file_scan(join.right())?,
    };
    if !large_probe {
        return no_join_filter(
            join,
            format_args!("the probe input has {probe_rows:?} rows for {rows} build rows"),
        );
    }
    let stage = Arc::new(OnceLock::new());
    let reference = Arc::new(JoinFilterBuildRefExec::try_new(
        id,
        &build_schema,
        projection,
        Arc::clone(&stage),
    )?);
    // Every probe task receives the summary, so its lists stay short, and its Bloom filter is
    // sized for the largest build input that gets a join filter.
    // The summary stops reading when the build input exceeds the limits that its estimates
    // are within.
    let summary = Arc::new(
        JoinFilterSummaryExec::try_new(
            reference,
            build_keys.clone(),
            JoinFilterValueLimits {
                max_values: options.max_values,
                max_bytes: MAX_VALUE_BYTES,
                bloom_values: options.max_build_rows.min(MAX_BLOOM_VALUES),
            },
        )?
        .with_max_input(options.max_build_rows, options.max_build_key_bytes),
    ) as Arc<dyn ExecutionPlan>;
    let Some(probe) = place_join_filter(
        join.right(),
        probe_keys,
        false,
        &summary,
        options.max_scan_wait,
    )?
    else {
        return no_join_filter(join, format_args!("the probe keys reach no exchange"));
    };
    // The marker holds the repartitioning, so that the stage it records shuffles the rows that
    // the summary reads.
    let marker = Arc::new(JoinFilterBuildExec {
        id,
        input: Arc::clone(&shuffle),
        stage,
    });
    let build = replace_node(join.left(), &shuffle, marker)?;
    log::debug!(
        "the hash join on {} gets join filter {id} with summary keys {}: the build input has {rows} rows with {bytes} bytes of keys, and the probe input has {probe_rows:?} rows",
        join_keys(join),
        build_keys
            .iter()
            .map(|key| key.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(replace_children(plan, vec![build, probe])?))
}

/// Logs why a partitioned hash join gets no join filter, and returns none.
fn no_join_filter(
    join: &HashJoinExec,
    reason: std::fmt::Arguments,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    log::debug!(
        "the hash join on {} gets no join filter: {reason}",
        join_keys(join)
    );
    Ok(None)
}

/// The equality keys of the join, as they appear in its plan.
fn join_keys(join: &HashJoinExec) -> String {
    join.on()
        .iter()
        .map(|(left, right)| format!("{left} = {right}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The plan with `node`, which lies on its path of single inputs, replaced.
fn replace_node(
    plan: &Arc<dyn ExecutionPlan>,
    node: &Arc<dyn ExecutionPlan>,
    replacement: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if std::ptr::addr_eq(Arc::as_ptr(plan), Arc::as_ptr(node)) {
        return Ok(replacement);
    }
    let [child] = plan.children()[..] else {
        return internal_err!("the build input of a join filter must have one input");
    };
    let child = replace_node(child, node, replacement)?;
    replace_children(plan, vec![child])
}

/// A repartitioning of build rows, and the build keys over its output.
type BuildShuffle = (Arc<dyn ExecutionPlan>, Vec<Arc<dyn PhysicalExpr>>);

/// The hash repartitioning that the build input of a join reads, with the build keys over its
/// output, or none. The path to it passes aggregates that group by the keys, and
/// projections and filters that keep the keys as columns, so that every key of the build rows
/// is a key of the repartitioned rows. A filter above the repartitioning drops rows that the
/// summary still reads, so the summary may have more keys than the build rows.
fn find_build_shuffle(
    plan: &Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
) -> Result<Option<BuildShuffle>> {
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        let hashed = matches!(repartition.partitioning(), Partitioning::Hash(..));
        return Ok(hashed.then(|| (Arc::clone(plan), keys)));
    }
    if !columns(&keys) {
        return Ok(None);
    }
    if let Some(cooperative) = plan.downcast_ref::<CooperativeExec>() {
        return find_build_shuffle(cooperative.input(), keys);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let keys = keys_below_filter(filter, keys)?;
        return find_build_shuffle(filter.input(), keys);
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let mapped = keys
            .iter()
            .map(|key| update_expr(key, projection.expr(), true))
            .collect::<Result<Option<Vec<_>>>>()?;
        return match mapped {
            Some(mapped) if columns(&mapped) => find_build_shuffle(projection.input(), mapped),
            _ => Ok(None),
        };
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>()
        && aggregate.group_expr().is_single()
    {
        // The grouping keys lead the output of the aggregate, and each one is the grouping
        // expression of its position, which must be a column of the input.
        let groups = aggregate.group_expr().expr();
        let mut mapped = vec![];
        for key in &keys {
            let group = key
                .downcast_ref::<Column>()
                .and_then(|column| groups.get(column.index()))
                .filter(|(expr, _)| expr.downcast_ref::<Column>().is_some());
            let Some((expr, _)) = group else {
                return Ok(None);
            };
            mapped.push(Arc::clone(expr));
        }
        return find_build_shuffle(aggregate.input(), mapped);
    }
    Ok(None)
}

/// The keys over the input of a filter, for keys that are columns of its output.
fn keys_below_filter(
    filter: &FilterExec,
    keys: Vec<Arc<dyn PhysicalExpr>>,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let Some(projection) = filter.projection() else {
        return Ok(keys);
    };
    let schema = filter.input().schema();
    keys.iter()
        .map(|key| {
            let Some(column) = key.downcast_ref::<Column>() else {
                return internal_err!("a join filter key must be a column: {key}");
            };
            let Some(&index) = projection.get(column.index()) else {
                return internal_err!("a join filter key is not in the projection");
            };
            Ok(Arc::new(Column::new(schema.field(index).name(), index)) as Arc<dyn PhysicalExpr>)
        })
        .collect()
}

/// The key types whose bounds and values the summary keeps, and which compare as Spark
/// compares them. Floating-point keys are not supported, since joins treat NaN and signed
/// zeros apart from their order.
fn is_join_filter_key_type(data_type: &DataType) -> bool {
    data_type.is_integer()
        || data_type.is_decimal()
        || data_type.is_string()
        || data_type.is_binary()
        || matches!(
            data_type,
            DataType::Date32
                | DataType::Date64
                | DataType::Timestamp(_, _)
                | DataType::Time32(_)
                | DataType::Time64(_)
        )
}

/// The most bytes of the distinct values of a build key that a summary lists.
const MAX_VALUE_BYTES: usize = 1 << 20;

/// The most distinct keys that a Bloom filter is sized for, which keeps the filter that every
/// probe task receives within a few MiB.
const MAX_BLOOM_VALUES: usize = 4_000_000;

/// The width assumed for a value of a type without a fixed width.
const VARIABLE_WIDTH: usize = 32;

/// The size of the given columns of the rows: the fixed width of a column for each row, or, for
/// a type without one, the size that the statistics give, but at least an assumed width for
/// each row. The size of a string column in a file can be far below the size of its values,
/// as it is encoded with a dictionary. The size of a fixed-width column in the statistics is not
/// used, since above a join it can describe the rows of an input.
fn estimated_bytes(
    rows: usize,
    schema: &Schema,
    statistics: &[ColumnStatistics],
    columns: &[usize],
) -> usize {
    columns
        .iter()
        .map(|&i| match schema.field(i).data_type().primitive_width() {
            Some(width) => rows.saturating_mul(width),
            None => statistics
                .get(i)
                .and_then(|column| column.byte_size.get_value().copied())
                .unwrap_or(0)
                .max(rows.saturating_mul(VARIABLE_WIDTH)),
        })
        .fold(0, usize::saturating_add)
}

/// The columns that build keys read, by their positions, and the keys over those columns.
type ProjectedKeys = (Option<Vec<usize>>, Vec<Arc<dyn PhysicalExpr>>);

/// The columns of the build input that the build keys read, by their positions, with the
/// keys over those columns alone. There is no projection when the keys read every column, or
/// none, as for a literal key.
fn project_keys(schema: &Schema, keys: Vec<Arc<dyn PhysicalExpr>>) -> Result<ProjectedKeys> {
    let mut columns = keys
        .iter()
        .flat_map(|key| {
            collect_columns(key)
                .into_iter()
                .map(|column| column.index())
        })
        .collect::<Vec<_>>();
    columns.sort_unstable();
    columns.dedup();
    if columns.is_empty() || columns.len() == schema.fields().len() {
        return Ok((None, keys));
    }
    let keys = keys
        .into_iter()
        .map(|key| {
            key.transform(|expr| {
                let Some(column) = expr.downcast_ref::<Column>() else {
                    return Ok(Transformed::no(expr));
                };
                let Ok(index) = columns.binary_search(&column.index()) else {
                    return internal_err!("a build key reads a column outside its projection");
                };
                Ok(Transformed::yes(
                    Arc::new(Column::new(column.name(), index)) as Arc<dyn PhysicalExpr>,
                ))
            })
            .data()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((Some(columns), keys))
}

/// Whether the plan drops rows of its inputs by a predicate, a join or a limit, so that its
/// keys may cover a small part of their domain. A group-by keeps every key, and so does a
/// predicate that only drops null keys.
fn drops_rows(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|node| {
        let predicate = match node.downcast_ref::<FilterExec>() {
            Some(filter) => Some(Arc::clone(filter.predicate())),
            None => scan_predicate(node),
        };
        Ok(
            predicate.is_some_and(|predicate| selects_values(&predicate))
                || node.is::<HashJoinExec>()
                || node.fetch().is_some(),
        )
    })
}

/// The predicate that a file scan evaluates when the filter is pushed into it.
fn scan_predicate(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn PhysicalExpr>> {
    plan.downcast_ref::<DataSourceExec>()
        .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
        .and_then(|config| config.file_source().filter())
}

/// Whether the predicate has a conjunct that the query states and that does more than drop
/// the nulls of a column.
fn selects_values(predicate: &Arc<dyn PhysicalExpr>) -> bool {
    split_conjunction(predicate).iter().any(|conjunct| {
        let drops_nulls = conjunct
            .downcast_ref::<IsNotNullExpr>()
            .is_some_and(|expr| expr.arg().downcast_ref::<Column>().is_some());
        !drops_nulls
            && conjunct
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .is_none()
    })
}

fn columns(keys: &[Arc<dyn PhysicalExpr>]) -> bool {
    keys.iter()
        .all(|key| key.downcast_ref::<Column>().is_some())
}

/// The probe input with a [`JoinFilterExec`] at the lowest point that the keys reach through
/// exchanges, projections, filters and the probe input of collected hash joins, or none when
/// no exchange lies above that point.
///
/// The walk stops at a limit, since rows dropped below it would let other rows through, and
/// at a volatile expression, whose values depend on the rows before. It passes a filter only
/// when every key is a column, so that the join filter evaluates no expression on rows that
/// the filter drops.
///
/// A task waits for the summary up to `max_scan_wait` when the join filter reaches a file
/// scan, so that the scan can skip files and row groups. Otherwise it reads its input at once,
/// alongside the build input, and filters the rows that come after the summary.
fn place_join_filter(
    plan: &Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    exchange: bool,
    summary: &Arc<dyn ExecutionPlan>,
    max_scan_wait: Duration,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let below = |child: &Arc<dyn ExecutionPlan>, keys, exchange| {
        place_join_filter(child, keys, exchange, summary, max_scan_wait)?
            .map(|child| replace_children(plan, vec![child]))
            .transpose()
    };
    if plan.fetch().is_none() {
        if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
            return below(repartition.input(), keys, true);
        }
        if let Some(cooperative) = plan.downcast_ref::<CooperativeExec>() {
            return below(cooperative.input(), keys, exchange);
        }
        if let Some(filter) = plan.downcast_ref::<FilterExec>()
            && columns(&keys)
            && !is_volatile(filter.predicate())
        {
            let keys = keys_below_filter(filter, keys)?;
            return below(filter.input(), keys, exchange);
        }
        if let Some(join) = plan.downcast_ref::<HashJoinExec>()
            && let Some(probe_keys) = probe_keys_of_collected_join(join, &keys)
        {
            let Some(probe) =
                place_join_filter(join.right(), probe_keys, exchange, summary, max_scan_wait)?
            else {
                return Ok(None);
            };
            return Ok(Some(replace_children(
                plan,
                vec![Arc::clone(join.left()), probe],
            )?));
        }
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>()
            && !projection.expr().iter().any(|expr| is_volatile(&expr.expr))
        {
            let mapped = keys
                .iter()
                .map(|key| update_expr(key, projection.expr(), true))
                .collect::<Result<Option<Vec<_>>>>()?;
            if let Some(mapped) = mapped
                && columns(&mapped)
            {
                return below(projection.input(), mapped, exchange);
            }
        }
    }
    if !exchange {
        return Ok(None);
    }
    let join_filter = JoinFilterExec::try_new(Arc::clone(plan), Arc::clone(summary), keys)?;
    let Some(input) = push_filter_into_scan(plan, join_filter.filter(), join_filter.keys())? else {
        return Ok(Some(Arc::new(join_filter.with_max_wait(Duration::ZERO))));
    };
    Ok(Some(Arc::new(
        JoinFilterExec::try_new_with_filter(
            input,
            Arc::clone(summary),
            join_filter.keys().to_vec(),
            Arc::clone(join_filter.filter()),
        )?
        .with_max_wait(max_scan_wait),
    )))
}

fn replace_children(
    plan: &Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(plan).replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}

/// The keys as columns of the probe input of a collected hash join, when each key is a column
/// of the join output that the probe input gives, and each output row comes from one probe
/// row. A row that the join filter drops from the probe input then takes with it only output
/// rows that it would drop above the join.
fn probe_keys_of_collected_join(
    join: &HashJoinExec,
    keys: &[Arc<dyn PhysicalExpr>],
) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    let emits_probe_rows = matches!(
        join.join_type(),
        JoinType::Inner
            | JoinType::Right
            | JoinType::RightSemi
            | JoinType::RightAnti
            | JoinType::RightMark
    );
    if *join.partition_mode() != PartitionMode::CollectLeft
        || !emits_probe_rows
        || join
            .filter()
            .is_some_and(|filter| is_volatile(filter.expression()))
    {
        return None;
    }
    let probe_schema = join.right().schema();
    let (_, column_indices) =
        build_join_schema(&join.left().schema(), &probe_schema, join.join_type());
    keys.iter()
        .map(|key| {
            let index = key.downcast_ref::<Column>()?.index();
            let index = match &join.projection {
                Some(projection) => *projection.get(index)?,
                None => index,
            };
            let column = column_indices.get(index)?;
            (column.side == JoinSide::Right).then(|| {
                Arc::new(Column::new(
                    probe_schema.field(column.index).name(),
                    column.index,
                )) as Arc<dyn PhysicalExpr>
            })
        })
        .collect()
}

/// The file scan with the dynamic filter of a join filter, which it uses to skip files and
/// row groups, or none for other plans. The scan gets the filter only when it has no limit
/// and reads each key from its files as is, so that the filter evaluates no expression on
/// rows that the scan predicate drops.
fn push_filter_into_scan(
    plan: &Arc<dyn ExecutionPlan>,
    filter: &Arc<dyn PhysicalExpr>,
    keys: &[Arc<dyn PhysicalExpr>],
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(config) = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
    else {
        return Ok(None);
    };
    let projection = config.file_source().projection();
    let read_as_is = keys.iter().all(|key| {
        key.downcast_ref::<Column>().is_some_and(|column| {
            projection.is_none_or(|projection| {
                projection
                    .iter()
                    .nth(column.index())
                    .is_some_and(|expr| expr.expr.downcast_ref::<Column>().is_some())
            })
        })
    });
    if plan.fetch().is_some() || !read_as_is {
        return Ok(None);
    }
    let result = plan.handle_child_pushdown_result(
        FilterPushdownPhase::Post,
        ChildPushdownResult {
            parent_filters: vec![ChildFilterPushdownResult {
                filter: Arc::clone(filter),
                child_results: vec![],
            }],
            self_filters: vec![],
        },
        &ConfigOptions::default(),
    )?;
    Ok(result.updated_node)
}

/// The repartitioning that the build input of a partitioned join with a join filter reads.
/// The job graph planner plans its input in its place, and records the stage of that
/// repartitioning for [`JoinFilterBuildRefExec`]. It never runs.
#[derive(Debug)]
pub(super) struct JoinFilterBuildExec {
    pub(super) id: usize,
    pub(super) input: Arc<dyn ExecutionPlan>,
    /// The stage that shuffles the input, once planned.
    pub(super) stage: Arc<OnceLock<usize>>,
}

impl DisplayAs for JoinFilterBuildExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "JoinFilterBuildExec: id={}", self.id)
    }
}

impl ExecutionPlan for JoinFilterBuildExec {
    fn name(&self) -> &'static str {
        "JoinFilterBuildExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("{} requires exactly one child", self.name());
        };
        Ok(Arc::new(Self {
            id: self.id,
            input: Arc::clone(input),
            stage: Arc::clone(&self.stage),
        }))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        internal_err!("{} runs only as a stage of a job", self.name())
    }
}

/// All the rows of the stage that its [`JoinFilterBuildExec`] records. The job graph planner
/// replaces it with an input of that stage, so it never runs.
#[derive(Debug)]
pub(super) struct JoinFilterBuildRefExec {
    pub(super) id: usize,
    /// The stage that [`JoinFilterBuildExec`] records.
    pub(super) stage: Arc<OnceLock<usize>>,
    /// The columns of the stage that it reads, by their positions. All columns when absent.
    pub(super) projection: Option<Vec<usize>>,
    properties: Arc<PlanProperties>,
}

impl JoinFilterBuildRefExec {
    fn try_new(
        id: usize,
        build_schema: &SchemaRef,
        projection: Option<Vec<usize>>,
        stage: Arc<OnceLock<usize>>,
    ) -> Result<Self> {
        let schema = match &projection {
            Some(projection) => Arc::new(build_schema.project(projection)?),
            None => Arc::clone(build_schema),
        };
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            id,
            stage,
            projection,
            properties,
        })
    }
}

impl DisplayAs for JoinFilterBuildRefExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "JoinFilterBuildRefExec: id={}", self.id)?;
        if let Some(projection) = &self.projection {
            write!(f, ", projection={projection:?}")?;
        }
        Ok(())
    }
}

impl ExecutionPlan for JoinFilterBuildRefExec {
    fn name(&self) -> &'static str {
        "JoinFilterBuildRefExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("{} has no children", self.name());
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        internal_err!("{} runs only as an input of a job stage", self.name())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::Field;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::ScalarFunctionExpr;
    use datafusion::physical_expr::expressions::{binary, col, lit};
    use datafusion::physical_plan::filter::FilterExecBuilder;
    use datafusion::physical_plan::projection::ProjectionExpr;

    use super::*;
    use crate::job_graph::{InputMode, JobGraph, JobGraphOptions, Stage};
    use crate::shuffle::{ShuffleBackendKind, ShuffleCompression};

    fn options() -> JobGraphOptions {
        JobGraphOptions {
            shuffle_backend: ShuffleBackendKind::Flight {
                compression: ShuffleCompression::None,
                connection_count: std::num::NonZeroUsize::MIN,
                initial_stream_window_size: None,
                initial_connection_window_size: None,
            },
            join_filter: Some(join_filter_options()),
        }
    }

    fn join_filter_options() -> JoinFilterOptions {
        JoinFilterOptions {
            max_build_rows: 1000,
            max_build_key_bytes: 1 << 20,
            max_values: 150,
            max_scan_wait: Duration::from_secs(1),
        }
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]))
    }

    fn rows(n: i64) -> Arc<dyn ExecutionPlan> {
        let batch = |range: std::ops::Range<i64>| {
            RecordBatch::try_new(
                schema(),
                vec![Arc::new(Int64Array::from_iter_values(range))],
            )
            .unwrap()
        };
        MemorySourceConfig::try_new_exec(
            &[vec![batch(0..n / 2)], vec![batch(n / 2..n)]],
            schema(),
            None,
        )
        .unwrap()
    }

    /// Rows with a column `a` and the key `k`.
    fn two_columns(n: i64) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("k", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n)),
                Arc::new(Int64Array::from_iter_values(0..n)),
            ],
        )
        .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    fn key_of(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Arc<dyn PhysicalExpr> {
        col(name, &plan.schema()).unwrap()
    }

    fn hashed_on(plan: Arc<dyn ExecutionPlan>, key: &str) -> Arc<dyn ExecutionPlan> {
        let key = key_of(&plan, key);
        Arc::new(RepartitionExec::try_new(plan, Partitioning::Hash(vec![key], 4)).unwrap())
    }

    fn hashed(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        hashed_on(plan, "k")
    }

    fn less_than(plan: &Arc<dyn ExecutionPlan>, name: &str, value: i64) -> Arc<dyn PhysicalExpr> {
        binary(key_of(plan, name), Operator::Lt, lit(value), &plan.schema()).unwrap()
    }

    fn filtered_build() -> Arc<dyn ExecutionPlan> {
        let build = rows(100);
        Arc::new(FilterExec::try_new(less_than(&build, "k", 10), build).unwrap())
    }

    fn hash_join(
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
        probe_key: &str,
        join_type: JoinType,
        null_equality: NullEquality,
    ) -> Arc<dyn ExecutionPlan> {
        let on = vec![(key_of(&build, "k"), key_of(&probe, probe_key))];
        Arc::new(
            HashJoinExec::try_new(
                build,
                probe,
                on,
                None,
                &join_type,
                None,
                PartitionMode::Partitioned,
                null_equality,
                false,
            )
            .unwrap(),
        )
    }

    fn join(
        join_type: JoinType,
        null_equality: NullEquality,
        filtered: bool,
    ) -> Arc<dyn ExecutionPlan> {
        let build = if filtered {
            filtered_build()
        } else {
            rows(100)
        };
        hash_join(
            hashed(build),
            hashed(rows(2000)),
            "k",
            join_type,
            null_equality,
        )
    }

    /// The probe input of a filtered build joined on `key`.
    fn probe_join(probe: Arc<dyn ExecutionPlan>, key: &str) -> Arc<dyn ExecutionPlan> {
        hash_join(
            hashed(filtered_build()),
            probe,
            key,
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )
    }

    fn join_filters(plan: Arc<dyn ExecutionPlan>) -> Vec<(Arc<dyn ExecutionPlan>, String)> {
        let plan = plan_join_filters(plan, &join_filter_options()).unwrap();
        let mut found = vec![];
        plan.apply(|node| {
            if let Some(join_filter) = node.downcast_ref::<JoinFilterExec>() {
                let keys = join_filter.keys().iter().map(|k| k.to_string());
                found.push((
                    Arc::clone(join_filter.input()),
                    keys.collect::<Vec<_>>().join(", "),
                ));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        found
    }

    fn only_join_filter(plan: Arc<dyn ExecutionPlan>) -> (Arc<dyn ExecutionPlan>, String) {
        let mut found = join_filters(plan);
        assert_eq!(found.len(), 1);
        found.pop().unwrap()
    }

    fn stages_with<T: ExecutionPlan>(graph: &JobGraph) -> Vec<usize> {
        graph
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| stage.plan.exists(|node| Ok(node.is::<T>())).unwrap())
            .map(|(index, _)| index)
            .collect()
    }

    fn only(values: Vec<usize>) -> usize {
        assert_eq!(values.len(), 1, "{values:?}");
        values.first().copied().unwrap()
    }

    fn input_of(stage: &Stage, mode: fn(&InputMode) -> bool) -> Vec<usize> {
        stage
            .inputs
            .iter()
            .filter(|input| mode(&input.mode))
            .map(|input| input.stage)
            .collect()
    }

    #[test]
    fn joins_that_drop_unmatched_probe_rows_filter_their_probe_input() {
        for (join_type, filtered) in [
            (JoinType::Inner, true),
            (JoinType::Left, true),
            (JoinType::LeftSemi, true),
            (JoinType::LeftAnti, true),
            (JoinType::LeftMark, true),
            (JoinType::RightSemi, true),
            (JoinType::Right, false),
            (JoinType::Full, false),
            (JoinType::RightAnti, false),
            (JoinType::RightMark, false),
        ] {
            let plan = join(join_type, NullEquality::NullEqualsNothing, true);
            let graph = JobGraph::try_new(plan, options()).unwrap();
            assert_eq!(
                stages_with::<JoinFilterExec>(&graph).len(),
                usize::from(filtered),
                "{join_type}"
            );
        }
    }

    /// Statistics of `rows` rows of `k` and `v`, whose keys span 1 to `max_key`.
    fn statistics_exec(rows: usize, max_key: i64) -> Arc<dyn ExecutionPlan> {
        use datafusion::common::stats::Precision;
        use datafusion::common::{ScalarValue, Statistics};
        use datafusion::physical_plan::test::exec::StatisticsExec;

        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]);
        let column = |max: i64| ColumnStatistics {
            min_value: Precision::Inexact(ScalarValue::Int64(Some(1))),
            max_value: Precision::Inexact(ScalarValue::Int64(Some(max))),
            byte_size: Precision::Inexact(rows * 8),
            ..ColumnStatistics::new_unknown()
        };
        let statistics = Statistics {
            num_rows: Precision::Inexact(rows),
            total_byte_size: Precision::Inexact(rows * 16),
            column_statistics: vec![column(max_key), column(9)],
        };
        Arc::new(StatisticsExec::new(statistics, schema))
    }

    #[test]
    fn the_byte_estimate_takes_the_column_sizes_that_the_statistics_give() {
        use datafusion::common::stats::Precision;

        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("s", DataType::Utf8, true),
        ]);
        let sized = |byte_size| ColumnStatistics {
            byte_size,
            ..ColumnStatistics::new_unknown()
        };
        let both = [0, 1];
        assert_eq!(
            estimated_bytes(1000, &schema, &[], &both),
            1000 * (8 + VARIABLE_WIDTH)
        );
        // The size of a fixed-width column in the statistics is not taken.
        let columns = [
            sized(Precision::Inexact(900_000)),
            sized(Precision::Inexact(200_000)),
        ];
        assert_eq!(
            estimated_bytes(1000, &schema, &columns, &both),
            8000 + 200_000
        );
        assert_eq!(estimated_bytes(1000, &schema, &columns, &[1]), 200_000);
        assert_eq!(estimated_bytes(1000, &schema, &columns, &[0]), 8000);
        // A string column whose size in a file is below the assumed width of its values.
        let columns = [sized(Precision::Absent), sized(Precision::Inexact(500))];
        assert_eq!(
            estimated_bytes(1000, &schema, &columns, &both),
            8000 + 1000 * VARIABLE_WIDTH
        );
    }

    #[test]
    fn a_semi_join_over_a_selective_inner_join_is_a_small_build() {
        // 100 dimension rows join 10,000,000 fact rows whose keys span 1,000,000 values, so
        // the inner join keeps about 1,000 rows, of which a semi join keeps 100. The semi join
        // sums the byte sizes of its columns, which the join statistics of Sail scale to the
        // rows of the inner join.
        let on = |left: &Arc<dyn ExecutionPlan>, right: &Arc<dyn ExecutionPlan>| {
            vec![(key_of(left, "k"), key_of(right, "k"))]
        };
        let collected = |build: Arc<dyn ExecutionPlan>,
                         probe: Arc<dyn ExecutionPlan>,
                         join_type: JoinType,
                         projection: Option<Vec<usize>>| {
            let on = on(&build, &probe);
            Arc::new(
                HashJoinExec::try_new(
                    build,
                    probe,
                    on,
                    None,
                    &join_type,
                    projection,
                    PartitionMode::CollectLeft,
                    NullEquality::NullEqualsNothing,
                    false,
                )
                .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let inner = collected(
            statistics_exec(100, 1_000_000),
            statistics_exec(10_000_000, 1_000_000),
            JoinType::Inner,
            Some(vec![0, 3]),
        );
        let semi = collected(
            inner,
            statistics_exec(100, 1_000_000),
            JoinType::LeftSemi,
            None,
        );
        let plan = hash_join(
            hashed(semi),
            hashed(statistics_exec(100_000_000, 1_000_000)),
            "k",
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        );
        let options = JoinFilterOptions {
            max_build_rows: 100_000,
            ..join_filter_options()
        };
        let plan = plan_join_filters(plan, &options).unwrap();
        assert!(plan.exists(|node| Ok(node.is::<JoinFilterExec>())).unwrap());
    }

    #[test]
    fn joins_without_a_small_filtered_build_do_not_filter_their_probe_input() {
        let plans = [
            join(JoinType::Inner, NullEquality::NullEqualsNull, true),
            join(JoinType::Inner, NullEquality::NullEqualsNothing, false),
        ];
        for plan in plans {
            let graph = JobGraph::try_new(plan, options()).unwrap();
            assert!(stages_with::<JoinFilterExec>(&graph).is_empty());
        }
        let mut options = options();
        options.join_filter = None;
        let graph = JobGraph::try_new(
            join(JoinType::Inner, NullEquality::NullEqualsNothing, true),
            options,
        )
        .unwrap();
        assert!(stages_with::<JoinFilterExec>(&graph).is_empty());
    }

    #[test]
    fn the_summary_reads_the_build_shuffle_and_the_probe_reads_the_summary() {
        let plan = join(JoinType::Inner, NullEquality::NullEqualsNothing, true);
        let graph = JobGraph::try_new(plan, options()).unwrap();
        let summary = only(stages_with::<JoinFilterSummaryExec>(&graph));
        let probe = only(stages_with::<JoinFilterExec>(&graph));
        let join = only(stages_with::<HashJoinExec>(&graph));
        let build = only(input_of(&graph.stages[summary], |mode| {
            matches!(mode, InputMode::Merge)
        }));
        assert_eq!(graph.stages[summary].inputs.len(), 1);
        assert!(
            input_of(&graph.stages[probe], |mode| matches!(
                mode,
                InputMode::Broadcast
            ))
            .contains(&summary)
        );
        let shuffled = input_of(&graph.stages[join], |mode| {
            matches!(mode, InputMode::Shuffle)
        });
        assert!(
            shuffled.contains(&build) && shuffled.contains(&probe),
            "{shuffled:?}"
        );
        // The probe scan is in the probe stage, below the join filter.
        assert!(
            graph.stages[probe]
                .plan
                .exists(|node| Ok(node.is::<DataSourceExec>()))
                .unwrap()
        );
    }

    #[test]
    fn the_filter_maps_its_keys_through_projections() {
        // A filter that projects its input.
        let input = two_columns(2000);
        let filter = FilterExecBuilder::new(less_than(&input, "a", 5000), input)
            .apply_projection(Some(vec![1]))
            .unwrap()
            .build()
            .unwrap();
        let (input, keys) = only_join_filter(probe_join(hashed(Arc::new(filter)), "k"));
        assert!(input.is::<DataSourceExec>());
        assert_eq!(keys, "k@1");
        // A projection that renames the key.
        let input = two_columns(2000);
        let key = key_of(&input, "k");
        let projection = ProjectionExec::try_new(vec![ProjectionExpr::new(key, "x")], input);
        let (input, keys) = only_join_filter(probe_join(
            hashed_on(Arc::new(projection.unwrap()), "x"),
            "x",
        ));
        assert!(input.is::<DataSourceExec>());
        assert_eq!(keys, "k@1");
    }

    /// A Parquet scan of the columns `a` and `k`.
    fn file_scan() -> Arc<dyn ExecutionPlan> {
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::execution::object_store::ObjectStoreUrl;

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("k", DataType::Int64, true),
        ]));
        let groups = (0..2)
            .map(|i| FileGroup::new(vec![PartitionedFile::new(format!("probe-{i}.parquet"), 1)]))
            .collect();
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(schema)),
        )
        .with_file_groups(groups)
        .build();
        DataSourceExec::from_data_source(config)
    }

    /// A collected join of a small input `k` with a scan of `a, k` on `a`, whose output starts
    /// with `a, k` of the scan, or with `k` of the build input then `a` for `build_key`.
    fn collected_join(join_type: JoinType, build_key: bool) -> Arc<dyn ExecutionPlan> {
        let (build, probe) = (rows(10), file_scan());
        let on = vec![(key_of(&build, "k"), key_of(&probe, "a"))];
        let projection = match join_type {
            JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => None,
            _ if build_key => Some(vec![0, 1]),
            _ => Some(vec![1, 2]),
        };
        Arc::new(
            HashJoinExec::try_new(
                build,
                probe,
                on,
                None,
                &join_type,
                projection,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap(),
        )
    }

    #[test]
    fn the_filter_reaches_the_probe_input_of_collected_joins_that_emit_probe_rows() {
        for join_type in [
            JoinType::Inner,
            JoinType::Right,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::RightMark,
        ] {
            let plan = probe_join(hashed(collected_join(join_type, false)), "k");
            let (input, keys) = only_join_filter(plan);
            assert!(input.is::<DataSourceExec>(), "{join_type}");
            assert_eq!(keys, "k@1", "{join_type}");
        }
        for (join_type, build_key) in [
            (JoinType::Left, false),
            (JoinType::Full, false),
            (JoinType::Inner, true),
        ] {
            let plan = probe_join(hashed(collected_join(join_type, build_key)), "k");
            let (input, _) = only_join_filter(plan);
            assert!(input.is::<HashJoinExec>(), "{join_type}");
        }
    }

    #[test]
    fn the_filter_stops_above_a_computed_key_a_limit_and_a_volatile_expression() {
        let input = two_columns(2000);
        let schema = input.schema();
        let computed = binary(key_of(&input, "k"), Operator::Plus, lit(1i64), &schema).unwrap();
        let projection = ProjectionExec::try_new(vec![ProjectionExpr::new(computed, "x")], input);
        let (input, keys) = only_join_filter(probe_join(
            hashed_on(Arc::new(projection.unwrap()), "x"),
            "x",
        ));
        assert!(input.is::<ProjectionExec>());
        assert_eq!(keys, "x@0");

        let input = rows(2000);
        let limited = FilterExec::try_new(less_than(&input, "k", 5000), input)
            .unwrap()
            .with_fetch(Some(500))
            .unwrap();
        let (input, _) = only_join_filter(probe_join(hashed(limited), "k"));
        assert!(input.is::<FilterExec>() && input.fetch() == Some(500));

        let input = rows(2000);
        let random = Arc::new(
            ScalarFunctionExpr::try_new(
                datafusion::functions::math::random(),
                vec![],
                &input.schema(),
                Arc::new(ConfigOptions::default()),
            )
            .unwrap(),
        );
        let projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(key_of(&input, "k"), "k"),
                ProjectionExpr::new(random, "r"),
            ],
            input,
        );
        let (input, _) = only_join_filter(probe_join(hashed(Arc::new(projection.unwrap())), "k"));
        assert!(input.is::<ProjectionExec>());
    }

    #[test]
    fn the_filter_needs_an_exchange_and_a_small_build_that_drops_rows() {
        assert!(join_filters(probe_join(rows(2000), "k")).is_empty());
        // A build that only drops null keys keeps every key.
        let build = rows(100);
        let not_null = Arc::new(IsNotNullExpr::new(key_of(&build, "k")));
        let build = Arc::new(FilterExec::try_new(not_null, build).unwrap());
        let plan = hash_join(
            hashed(build),
            hashed(rows(2000)),
            "k",
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        );
        assert!(join_filters(plan).is_empty());
        let mut options = join_filter_options();
        options.max_build_rows = 10;
        let plan = join(JoinType::Inner, NullEquality::NullEqualsNothing, true);
        let plan = plan_join_filters(plan, &options).unwrap();
        assert!(!plan.exists(|node| Ok(node.is::<JoinFilterExec>())).unwrap());
    }

    #[test]
    fn the_summary_reads_the_shuffle_below_a_final_aggregate_of_the_build() {
        use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};

        let input = filtered_build();
        let group_by = PhysicalGroupBy::new_single(vec![(key_of(&input, "k"), "k".to_string())]);
        let partial = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Partial,
                group_by.clone(),
                vec![],
                vec![],
                Arc::clone(&input),
                input.schema(),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        let shuffle = hashed(Arc::clone(&partial));
        let build = Arc::new(
            AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                group_by.as_final(),
                vec![],
                vec![],
                shuffle,
                partial.schema(),
            )
            .unwrap(),
        );
        let plan = hash_join(
            build,
            hashed(rows(2000)),
            "k",
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        );
        let graph = JobGraph::try_new(Arc::clone(&plan), options()).unwrap();
        let summary = only(stages_with::<JoinFilterSummaryExec>(&graph));
        let build = only(input_of(&graph.stages[summary], |mode| {
            matches!(mode, InputMode::Merge)
        }));
        // The summary reads the stage of the partial aggregate.
        assert!(
            graph.stages[build]
                .plan
                .exists(|node| Ok(node
                    .downcast_ref::<AggregateExec>()
                    .is_some_and(|a| matches!(a.mode(), AggregateMode::Partial))))
                .unwrap()
        );
    }

    #[test]
    fn the_summary_reads_only_the_columns_of_its_keys() {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("p", DataType::Utf8, true),
            Field::new("k", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]);
        let column = |name, index| Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>;
        let names = |keys: &[Arc<dyn PhysicalExpr>]| {
            keys.iter().map(|key| key.to_string()).collect::<Vec<_>>()
        };
        // A key that is not the first column.
        let (projection, keys) = project_keys(&schema, vec![column("k", 2)]).unwrap();
        assert_eq!(projection, Some(vec![2]));
        assert_eq!(names(&keys), ["k@0"]);
        // A key over two columns, and a key used twice.
        let sum = binary(column("b", 3), Operator::Plus, column("a", 0), &schema).unwrap();
        let (projection, keys) =
            project_keys(&schema, vec![sum, column("k", 2), column("k", 2)]).unwrap();
        assert_eq!(projection, Some(vec![0, 2, 3]));
        assert_eq!(names(&keys), ["b@2 + a@0", "k@1", "k@1"]);
        // A literal key reads no column, and the summary then reads every column.
        let (projection, keys) = project_keys(&schema, vec![lit(1i64)]).unwrap();
        assert_eq!(projection, None);
        assert_eq!(names(&keys), ["1"]);
    }

    /// The projection and the columns of each build reference in the plan.
    fn build_references(plan: &Arc<dyn ExecutionPlan>) -> Vec<(Option<Vec<usize>>, Vec<String>)> {
        let mut references = vec![];
        plan.apply(|node| {
            if let Some(reference) = node.downcast_ref::<JoinFilterBuildRefExec>() {
                let schema = reference.schema();
                let columns = schema.fields().iter().map(|f| f.name().clone()).collect();
                references.push((reference.projection.clone(), columns));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        references
    }

    #[test]
    fn the_summary_maps_the_build_keys_to_the_shuffled_columns() {
        use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};

        // Rows (a, k) grouped by (a, k) below the shuffle, then filtered with a projection to
        // (k, a), then projected to (a, k) again: the key is k@1 of the shuffled rows, which
        // the summary reads alone.
        let input = two_columns(100);
        let input = Arc::new(FilterExec::try_new(less_than(&input, "k", 10), input).unwrap())
            as Arc<dyn ExecutionPlan>;
        let group_by = PhysicalGroupBy::new_single(vec![
            (key_of(&input, "a"), "a".to_string()),
            (key_of(&input, "k"), "k".to_string()),
        ]);
        let partial = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Partial,
                group_by.clone(),
                vec![],
                vec![],
                Arc::clone(&input),
                input.schema(),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        let shuffle = hashed(Arc::clone(&partial));
        let last = Arc::new(
            AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                group_by.as_final(),
                vec![],
                vec![],
                shuffle,
                partial.schema(),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        let filter = FilterExecBuilder::new(less_than(&last, "a", 50), Arc::clone(&last))
            .apply_projection(Some(vec![1, 0]))
            .unwrap()
            .build()
            .unwrap();
        let filter = Arc::new(filter) as Arc<dyn ExecutionPlan>;
        let projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(key_of(&filter, "a"), "a"),
                ProjectionExpr::new(key_of(&filter, "k"), "k"),
            ],
            filter,
        )
        .unwrap();
        let plan = hash_join(
            Arc::new(projection),
            hashed(rows(2000)),
            "k",
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        );
        let plan = plan_join_filters(plan, &join_filter_options()).unwrap();
        let mut summaries = vec![];
        plan.apply(|node| {
            if let Some(summary) = node.downcast_ref::<JoinFilterSummaryExec>() {
                summaries.push(
                    summary
                        .keys()
                        .iter()
                        .map(|k| k.to_string())
                        .collect::<Vec<_>>(),
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        assert_eq!(summaries, vec![vec!["k@0".to_string()]]);
        assert_eq!(
            build_references(&plan),
            vec![(Some(vec![1]), vec!["k".to_string()])]
        );
        // The marker holds the shuffle itself.
        assert!(
            plan.exists(|node| Ok(node
                .downcast_ref::<JoinFilterBuildExec>()
                .is_some_and(|marker| marker.input.is::<RepartitionExec>())))
                .unwrap()
        );
    }

    #[test]
    fn a_join_whose_build_holds_a_filtered_join_filters_its_probe_input_too() {
        let inner = hash_join(
            hashed(filtered_build()),
            hashed(rows(2000)),
            "k",
            JoinType::LeftSemi,
            NullEquality::NullEqualsNothing,
        );
        let plan = hash_join(
            hashed(inner),
            hashed(rows(2000)),
            "k",
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        );
        assert_eq!(join_filters(plan).len(), 2);
    }
}
