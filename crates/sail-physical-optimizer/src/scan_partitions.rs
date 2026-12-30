// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use datafusion::common::Result;
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::output_requirements::OutputRequirementExec;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::scalar_subquery::ScalarSubqueryExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, replace_children_if_necessary,
};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::{FileRange, PartitionedFile};
use sail_common_datafusion::data_type::contains_float;
use sail_common_datafusion::input_file::InputFileMetadataSource;
use sail_common_datafusion::scan::ParquetScanMetadata;
use sail_data_source::formats::csv::CsvSource;
use sail_function::aggregate::order::{is_order_irrelevant, stops_at_overflow};
use sail_physical_plan::shared_cte::SharedCteExec;
use sail_physical_plan::value_set_filter::ValueSetFilterExec;

use crate::aggregate_merge::is_average_of_small_integers;

/// Adjust automatic parallelism for Parquet row groups and limited CSV scans.
/// Runs after EnsureRequirements, which otherwise splits files by byte size and
/// treats filtered (inexact) row counts as a reason to add round-robin exchanges.
///
/// With `parallel_probes`, the probe input of a `CollectLeft` hash join, and the input
/// of a value set filter, keeps its parallelism: a scan whose row groups are fewer than
/// its byte ranges is followed by a round-robin exchange to the number of byte ranges,
/// and a round-robin exchange above the scan is kept, so the join does not probe in
/// fewer partitions than the scan was planned with. The exchange changes the order of
/// the joined rows, so it is only added where that order cannot change the result, and
/// it has no more partitions than its input has batches.
#[derive(Debug, Default)]
pub struct OptimizeScanPartitions {
    pub parallel_probes: bool,
}

impl PhysicalOptimizerRule for OptimizeScanPartitions {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        rewrite(plan, config, false, false, true, self.parallel_probes)
    }

    fn name(&self) -> &str {
        "OptimizeScanPartitions"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Rewrites the scans of the plan. `limited` is set below an operator with a fetch that does
/// not consume all of its input first. `probe` is set below the probe input of a `CollectLeft`
/// hash join or the input of a value set filter, through filters and projections, when
/// `parallel_probes` is set and the order of the rows cannot change the result, which
/// `order_free` tells, as [`input_order_free`] describes.
fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    config: &ConfigOptions,
    limited: bool,
    probe: bool,
    order_free: bool,
    parallel_probes: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    // Blocking operators must consume their input even when their output is limited.
    let limited = (limited || plan.fetch().is_some())
        && plan.properties().emission_type != EmissionType::Final;
    let children = plan.children();
    let collect_left_join = plan
        .downcast_ref::<HashJoinExec>()
        .is_some_and(|join| join.mode == PartitionMode::CollectLeft);
    // A value set filter reads its values in full, and its partitions are those of its input.
    let value_set_filter = plan.is::<ValueSetFilterExec>();
    let passes_probe =
        plan.is::<FilterExec>() || plan.is::<ProjectionExec>() || plan.is::<CooperativeExec>();
    // Unknown scan partition counts may shrink through unary operators, unions,
    // collect-left joins and value set filters. Keep partition alignment for other
    // multi-input operators (e.g. InterleaveExec). Explicit exchanges retain their outputs.
    let allow_count_change =
        children.len() <= 1 || plan.is::<UnionExec>() || collect_left_join || value_set_filter;
    let children = children
        .into_iter()
        .enumerate()
        .map(|(index, child)| {
            let child_order_free = parallel_probes && input_order_free(&plan, index, order_free)?;
            let child_probe = child_order_free
                && (((collect_left_join || value_set_filter) && index == 1)
                    || (probe && passes_probe));
            let rewritten = rewrite(
                Arc::clone(child),
                config,
                limited,
                child_probe,
                child_order_free,
                parallel_probes,
            )?;
            if !allow_count_change
                && rewritten.output_partitioning().partition_count()
                    != child.output_partitioning().partition_count()
            {
                Ok(Arc::clone(child))
            } else {
                Ok(rewritten)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let plan = replace_children_if_necessary(plan, children)?;
    if config.optimizer.repartition_file_scans
        && let Some(source) = plan.downcast_ref::<DataSourceExec>()
        && let Some(scan) = source.data_source().downcast_ref::<FileScanConfig>()
        && scan.file_source.is::<ParquetSource>()
        && let Some(groups) =
            repartition_row_groups(scan, config.optimizer.repartition_file_min_size)
    {
        let ranges = scan.file_groups.len();
        let scan = FileScanConfigBuilder::from(scan.clone())
            .with_file_groups(groups)
            .build();
        let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(scan);
        if probe {
            let target = cap_at_batches(&scan, ranges, config)?;
            if scan.output_partitioning().partition_count() < target {
                return Ok(Arc::new(RepartitionExec::try_new(
                    scan,
                    Partitioning::RoundRobinBatch(target),
                )?));
            }
        }
        return Ok(scan);
    }
    if let Some(exchange) = plan.downcast_ref::<RepartitionExec>()
        && let Partitioning::RoundRobinBatch(partitions) = *exchange.partitioning()
        && !exchange.preserve_order()
        && let Some(count) = scan_partition_count(exchange.input(), limited)
        && count <= partitions
    {
        // ExplicitRepartitionExec is intentionally not matched. Preserve the
        // scan's row-group parallelism even when it produces multiple batches,
        // without making filtered statistics exact.
        let input = Arc::clone(exchange.input());
        if !probe {
            return Ok(input);
        }
        let target = cap_at_batches(&input, partitions, config)?;
        if count >= target {
            return Ok(input);
        }
        if target < partitions {
            return Ok(Arc::new(RepartitionExec::try_new(
                input,
                Partitioning::RoundRobinBatch(target),
            )?));
        }
    }
    Ok(plan)
}

/// Caps `partitions` at the number of batches that the estimated rows of `plan` fill, if the
/// rows are estimated.
fn cap_at_batches(
    plan: &Arc<dyn ExecutionPlan>,
    partitions: usize,
    config: &ConfigOptions,
) -> Result<usize> {
    let statistics = StatisticsContext::new_with_registry(crate::sail_statistics_registry())
        .compute(plan.as_ref(), &StatisticsArgs::new())?;
    Ok(statistics.num_rows.get_value().map_or(partitions, |rows| {
        partitions.min(rows.div_ceil(config.execution.batch_size.get()))
    }))
}

/// Returns whether the order of the rows of input `index` of `plan` cannot change the result,
/// given whether the order of the output rows of `plan` cannot. The order of the rows of a query
/// without a sort is not part of its result, and below a sort with a fetch it only decides
/// between ties. Aggregates, filters, projections, joins, exchanges, sorts and scalar subqueries
/// pass the order of their output on, unless they limit their rows or evaluate a volatile
/// expression. An aggregate also needs functions that ignore the order of their input, and no
/// floating-point keys or arguments, since the order decides which of two equal floating-point
/// values, such as 0.0 and -0.0, it keeps. A shared CTE passes the order on to its main input
/// only, since the operators that read a CTE sit above its references.
fn input_order_free(plan: &Arc<dyn ExecutionPlan>, index: usize, order_free: bool) -> Result<bool> {
    if plan.is::<SortExec>() && plan.fetch().is_some() {
        return Ok(true);
    }
    if !order_free || plan.fetch().is_some() {
        return Ok(false);
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        return Ok(aggregate_order_free(aggregate).unwrap_or(false));
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return Ok(!join
            .filter()
            .is_some_and(|filter| is_volatile(filter.expression())));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        return Ok(!is_volatile(filter.predicate()));
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        return Ok(!projection.expr().iter().any(|expr| is_volatile(&expr.expr)));
    }
    if let Some(exchange) = plan.downcast_ref::<RepartitionExec>() {
        return Ok(!exchange.preserve_order());
    }
    if plan.is::<SharedCteExec>() {
        return Ok(index == 0);
    }
    Ok(plan.is::<CooperativeExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<UnionExec>()
        || plan.is::<SortExec>()
        || plan.is::<SortPreservingMergeExec>()
        || plan.is::<OutputRequirementExec>()
        || plan.is::<ScalarSubqueryExec>()
        || plan.is::<ValueSetFilterExec>())
}

/// Returns whether the order of the input rows of the aggregate cannot change its result, as
/// [`input_order_free`] describes. An expression whose type cannot be computed counts against it.
fn aggregate_order_free(aggregate: &AggregateExec) -> Result<bool> {
    if aggregate.limit_options().is_some()
        || aggregate.filter_expr().iter().flatten().any(is_volatile)
    {
        return Ok(false);
    }
    let input_schema = aggregate.input().schema();
    for (expr, _) in aggregate.group_expr().expr() {
        if is_volatile(expr) || contains_float(&expr.data_type(&input_schema)?) {
            return Ok(false);
        }
    }
    let schema = aggregate.input_schema();
    for expr in aggregate.aggr_expr() {
        if !expr.order_bys().is_empty()
            || stops_at_overflow(expr.fun())
            || expr.expressions().iter().any(is_volatile)
        {
            return Ok(false);
        }
        if is_average_of_small_integers(expr, &schema)? {
            continue;
        }
        let first_argument_type = expr
            .expressions()
            .first()
            .map(|argument| argument.data_type(&schema))
            .transpose()?;
        if first_argument_type.as_ref().is_some_and(contains_float)
            || !is_order_irrelevant(expr.fun(), || Ok(first_argument_type))?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn scan_partition_count(plan: &Arc<dyn ExecutionPlan>, limited: bool) -> Option<usize> {
    if plan.is::<FilterExec>() || plan.is::<ProjectionExec>() || plan.is::<CooperativeExec>() {
        let children = plan.children();
        let [child] = children.as_slice() else {
            return None;
        };
        return scan_partition_count(child, limited);
    }
    let source = plan.downcast_ref::<DataSourceExec>()?;
    let scan = source.data_source().downcast_ref::<FileScanConfig>()?;
    if limited {
        // Round-robin exchanges coalesce sparse batches before the residual
        // filter can satisfy LIMIT, potentially reading the entire CSV file.
        let source = scan
            .file_source
            .downcast_ref::<InputFileMetadataSource>()
            .map_or(&scan.file_source, InputFileMetadataSource::file_source);
        if source
            .downcast_ref::<CsvSource>()
            .is_some_and(|csv| !csv.eq_filters().is_empty())
        {
            return Some(plan.output_partitioning().partition_count());
        }
    }
    if !scan.file_source.is::<ParquetSource>() {
        return None;
    }
    // Only apply this to scans with row-group planning metadata.
    scan.file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .all(|file| file.extensions.get::<ParquetScanMetadata>().is_some())
        .then_some(plan.output_partitioning().partition_count())
}

fn repartition_row_groups(scan: &FileScanConfig, min_size: usize) -> Option<Vec<FileGroup>> {
    // Retain file-group partitioning and ordering contracts. Limit pushdown can
    // also make the identity/order of a file group observable.
    if scan.file_groups.len() <= 1
        || scan.output_partitioning.is_some()
        || !scan.output_ordering.is_empty()
        || scan.preserve_order
        || scan.limit.is_some()
    {
        return None;
    }

    let mut units: Vec<(u64, PartitionedFile)> = Vec::new();
    for file in scan.file_groups.iter().flat_map(FileGroup::iter) {
        let metadata = file.extensions.get::<ParquetScanMetadata>()?;
        let file_end = i64::try_from(file.object_meta.size).ok()?;
        // Parquet range pruning uses the first column's first page, not the
        // row group's metadata offset or the projected column's offset.
        if metadata
            .row_groups
            .iter()
            .any(|group| group.offset < 0 || group.offset >= file_end)
            || metadata
                .row_groups
                .windows(2)
                .any(|groups| groups[0].offset >= groups[1].offset)
        {
            return None;
        }
        for (index, group) in metadata.row_groups.iter().enumerate() {
            if file
                .range
                .as_ref()
                .is_some_and(|range| !range.contains(group.offset))
            {
                continue;
            }
            let mut unit = file.clone();
            unit.range = Some(FileRange {
                start: group.offset,
                end: metadata
                    .row_groups
                    .get(index + 1)
                    .map_or(file_end, |group| group.offset),
            });
            // Whole-file statistics are not valid for an individual row group.
            // The scan's aggregate statistics remain unchanged.
            unit.statistics = None;
            units.push((group.compressed_size.max(1), unit));
        }
    }
    if units.is_empty() {
        return None;
    }
    let total_size = units
        .iter()
        .try_fold(0u64, |total, (size, _)| total.checked_add(*size))?;
    let by_size = total_size.div_ceil(min_size.max(1) as u64).max(1);
    let count = scan
        .file_groups
        .len()
        .min(units.len())
        .min(usize::try_from(by_size).unwrap_or(usize::MAX));
    // Even when the count does not decrease, align byte ranges to row groups to
    // eliminate empty ranges caused by unevenly sized row groups.
    units.sort_by_key(|(size, _)| Reverse(*size));
    let mut groups = vec![vec![]; count];
    let mut sizes: BinaryHeap<_> = (0..count).map(|index| Reverse((0u64, index))).collect();
    for (size, file) in units {
        let Reverse((used, index)) = sizes.pop()?;
        groups[index].push(file);
        sizes.push(Reverse((used.saturating_add(size), index)));
    }
    Some(groups.into_iter().map(FileGroup::new).collect())
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::common::{JoinType, NullEquality, Statistics, plan_datafusion_err};
    use datafusion::config::ConfigNonZeroUsize;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::AggregateUDF;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::{CastExpr, Column, col, lit};
    use datafusion::physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr};
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::limit::GlobalLimitExec;
    use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
    use datafusion::physical_plan::scalar_subquery::ScalarSubqueryLink;
    use sail_common_datafusion::min_max::min_max_agg::Min;
    use sail_common_datafusion::scan::ParquetRowGroup;
    use sail_physical_plan::shared_cte::SharedCte;

    use super::*;

    /// A scan of one file with one row group, planned as `ranges` byte ranges.
    fn scan(ranges: i64) -> Result<Arc<dyn ExecutionPlan>> {
        scan_with_rows(ranges, None)
    }

    /// A scan of one file with one row group of `rows` rows if they are known, planned as
    /// `ranges` byte ranges.
    fn scan_with_rows(ranges: i64, rows: Option<usize>) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let size = 1000;
        let groups = (0..ranges)
            .map(|index| {
                let mut file = PartitionedFile::new("f.parquet", size as u64);
                if ranges > 1 {
                    file.range = Some(FileRange {
                        start: index * size / ranges,
                        end: (index + 1) * size / ranges,
                    });
                }
                file.extensions.insert(ParquetScanMetadata {
                    row_groups: vec![ParquetRowGroup {
                        offset: 4,
                        compressed_size: 900,
                        num_rows: 100,
                    }],
                });
                FileGroup::new(vec![file])
            })
            .collect();
        let mut statistics = Statistics::new_unknown(&schema);
        if let Some(rows) = rows {
            statistics.num_rows = Precision::Exact(rows);
        }
        let scan = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(schema)),
        )
        .with_file_groups(groups)
        .with_statistics(statistics)
        .build();
        Ok(DataSourceExec::from_data_source(scan))
    }

    /// An aggregate without keys of `function` over `k` of the input, as a double if `double`.
    fn aggregate(
        input: Arc<dyn ExecutionPlan>,
        function: Arc<datafusion::logical_expr::AggregateUDF>,
        double: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = input.schema();
        let mut argument = Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>;
        if double {
            argument = Arc::new(CastExpr::new(argument, DataType::Float64, None));
        }
        let expr = AggregateExprBuilder::new(function, vec![argument])
            .schema(Arc::clone(&schema))
            .alias("a")
            .build()?;
        Ok(Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(expr)],
            vec![None],
            input,
            schema,
        )?))
    }

    /// The number of partitions of the probe input of the first collected join in the plan.
    fn first_probe_partitions(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
        if plan.is::<HashJoinExec>() {
            return Some(plan.children()[1].output_partitioning().partition_count());
        }
        plan.children().into_iter().find_map(first_probe_partitions)
    }

    fn probe_partitions_below(
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Option<usize>> {
        let rule = OptimizeScanPartitions {
            parallel_probes: true,
        };
        Ok(first_probe_partitions(&rule.optimize(plan, config)?))
    }

    /// A join that collects a table in memory and probes it with `probe`.
    fn join(probe: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = probe.schema();
        let build = MemorySourceConfig::try_new_exec(&[vec![]], Arc::clone(&schema), None)?;
        let key = || Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>;
        Ok(Arc::new(HashJoinExec::try_new(
            build,
            probe,
            vec![(key(), key())],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    /// The number of partitions of the probe input of the first collected join in the plan, after
    /// all physical rules.
    fn probe_partitions_after_all_rules(plan: Arc<dyn ExecutionPlan>) -> Result<Option<usize>> {
        let options = crate::PhysicalOptimizerOptions {
            parallel_collect_left_probes: true,
            ..Default::default()
        };
        let mut config = ConfigOptions::default();
        config.execution.target_partitions = 4;
        let mut plan = plan;
        for rule in crate::get_physical_optimizers(options) {
            plan = rule.optimize(plan, &config)?;
        }
        Ok(first_probe_partitions(&plan))
    }

    fn probe_partitions(plan: Arc<dyn ExecutionPlan>, parallel_probes: bool) -> Result<usize> {
        let rule = OptimizeScanPartitions { parallel_probes };
        let plan = rule.optimize(plan, &ConfigOptions::default())?;
        Ok(plan.children()[1].output_partitioning().partition_count())
    }

    #[test]
    fn a_collected_join_probes_in_the_partitions_of_its_scan() -> Result<()> {
        // One row group read as four ranges becomes one partition, unless it is a probe.
        assert_eq!(probe_partitions(join(scan(4)?)?, false)?, 1);
        assert_eq!(probe_partitions(join(scan(4)?)?, true)?, 4);
        // A round-robin exchange above a probe scan, below a filter, is kept.
        let exchange = Arc::new(RepartitionExec::try_new(
            scan(1)?,
            Partitioning::RoundRobinBatch(4),
        )?);
        let filter = || -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(FilterExec::try_new(lit(true), exchange.clone())?))
        };
        assert_eq!(probe_partitions(join(filter()?)?, false)?, 1);
        assert_eq!(probe_partitions(join(filter()?)?, true)?, 4);
        Ok(())
    }

    #[test]
    fn a_value_set_filter_reads_its_input_in_the_partitions_of_its_scan() -> Result<()> {
        let filter = || -> Result<Arc<dyn ExecutionPlan>> {
            let (values, input) = (scan(4)?, scan(4)?);
            let values_key = col("k", &values.schema())?;
            let input_key = col("k", &input.schema())?;
            Ok(Arc::new(ValueSetFilterExec::try_new(
                values, values_key, input, input_key, false,
            )?))
        };
        // One row group read as four ranges becomes one partition, unless it is a probe.
        assert_eq!(probe_partitions(filter()?, false)?, 1);
        assert_eq!(probe_partitions(filter()?, true)?, 4);
        Ok(())
    }

    #[test]
    fn a_collected_join_probes_in_parallel_only_where_row_order_cannot_change_the_result()
    -> Result<()> {
        let config = ConfigOptions::default();
        let counted = aggregate(join(scan(4)?)?, count_udaf(), false)?;
        assert_eq!(probe_partitions_below(counted, &config)?, Some(4));
        let summed = aggregate(join(scan(4)?)?, sum_udaf(), false)?;
        assert_eq!(probe_partitions_below(summed, &config)?, Some(4));
        // A floating-point sum depends on the order of its input.
        let summed = aggregate(join(scan(4)?)?, sum_udaf(), true)?;
        assert_eq!(probe_partitions_below(summed, &config)?, Some(1));
        // Of two equal floating-point values, the order decides which one is kept.
        let min = || Arc::new(AggregateUDF::from(Min::new()));
        let least = aggregate(join(scan(4)?)?, min(), false)?;
        assert_eq!(probe_partitions_below(least, &config)?, Some(4));
        let least = aggregate(join(scan(4)?)?, min(), true)?;
        assert_eq!(probe_partitions_below(least, &config)?, Some(1));
        // A limit without a sort returns the rows that come first.
        let limited = Arc::new(GlobalLimitExec::new(join(scan(4)?)?, 0, Some(10)));
        assert_eq!(probe_partitions_below(limited, &config)?, Some(1));
        Ok(())
    }

    #[test]
    fn a_collected_join_below_a_sorted_limit_probes_in_parallel_after_all_rules() -> Result<()> {
        // Below a sort with a fetch, the order of the rows only decides between ties.
        let joined = join(scan(4)?)?;
        let ordering =
            LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("k", 0)))])
                .ok_or_else(|| plan_datafusion_err!("expected an ordering"))?;
        let sorted = Arc::new(SortExec::new(ordering, joined).with_fetch(Some(10)));
        assert_eq!(probe_partitions_after_all_rules(sorted)?, Some(4));
        let limited = Arc::new(GlobalLimitExec::new(join(scan(4)?)?, 0, Some(10)));
        assert_eq!(probe_partitions_after_all_rules(limited)?, Some(1));
        // The operator that the first rule adds at the root passes the order on.
        let counted = aggregate(join(scan(4)?)?, count_udaf(), false)?;
        assert_eq!(probe_partitions_after_all_rules(counted)?, Some(4));
        Ok(())
    }

    #[test]
    fn a_collected_join_probes_in_parallel_below_a_scalar_subquery() -> Result<()> {
        let subquery = Arc::new(PlaceholderRowExec::new(Arc::new(Schema::empty())));
        let plan = Arc::new(ScalarSubqueryExec::new(
            join(scan(4)?)?,
            vec![ScalarSubqueryLink {
                plan: subquery,
                index: SubqueryIndex::new(0),
            }],
            ScalarSubqueryResults::new(1),
        ));
        let config = ConfigOptions::default();
        assert_eq!(probe_partitions_below(plan, &config)?, Some(4));
        Ok(())
    }

    #[test]
    fn a_collected_join_in_a_shared_cte_keeps_the_partitions_of_its_scan() -> Result<()> {
        // The operators that read the CTE sit above its references, not above the CTE plan.
        let cte = Arc::new(SharedCte::new(
            0,
            "c".to_string(),
            Partitioning::UnknownPartitioning(1),
        ));
        // The CTE plan has one output partition whatever its probe input has, so the rule can
        // change the partitions below it.
        let cte_plan = Arc::new(CoalescePartitionsExec::new(join(scan(4)?)?));
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SharedCteExec::new(join(scan(4)?)?, vec![(cte, cte_plan)]));
        let rule = OptimizeScanPartitions {
            parallel_probes: true,
        };
        let plan = rule.optimize(plan, &ConfigOptions::default())?;
        let probes = plan
            .children()
            .into_iter()
            .map(first_probe_partitions)
            .collect::<Vec<_>>();
        assert_eq!(probes, [Some(4), Some(1)]);
        Ok(())
    }

    #[test]
    fn a_collected_join_probes_in_no_more_partitions_than_its_scan_has_batches() -> Result<()> {
        let mut config = ConfigOptions::default();
        config.execution.batch_size = ConfigNonZeroUsize::try_new(50)?;
        assert_eq!(
            probe_partitions_below(join(scan_with_rows(4, Some(100))?)?, &config)?,
            Some(2)
        );
        config.execution.batch_size = ConfigNonZeroUsize::try_new(1000)?;
        assert_eq!(
            probe_partitions_below(join(scan_with_rows(4, Some(100))?)?, &config)?,
            Some(1)
        );
        // The same holds for a round-robin exchange above the scan.
        let exchanged = || -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(RepartitionExec::try_new(
                scan_with_rows(1, Some(100))?,
                Partitioning::RoundRobinBatch(4),
            )?))
        };
        config.execution.batch_size = ConfigNonZeroUsize::try_new(50)?;
        assert_eq!(
            probe_partitions_below(join(exchanged()?)?, &config)?,
            Some(2)
        );
        config.execution.batch_size = ConfigNonZeroUsize::try_new(1000)?;
        assert_eq!(
            probe_partitions_below(join(exchanged()?)?, &config)?,
            Some(1)
        );
        Ok(())
    }

    #[test]
    fn the_build_input_of_a_collected_join_keeps_the_partitions_of_its_row_groups() -> Result<()> {
        let build = scan(4)?;
        let plan = HashJoinExec::try_new(
            build,
            scan(4)?,
            vec![(
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        let rule = OptimizeScanPartitions {
            parallel_probes: true,
        };
        let plan = rule.optimize(Arc::new(plan), &ConfigOptions::default())?;
        let children = plan.children();
        assert_eq!(children[0].output_partitioning().partition_count(), 1);
        assert_eq!(children[1].output_partitioning().partition_count(), 4);
        Ok(())
    }
}
