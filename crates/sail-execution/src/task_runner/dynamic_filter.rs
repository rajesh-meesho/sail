// SPDX-License-Identifier: Apache-2.0

//! DataFusion's hash join dynamic filters within one task.
//!
//! A hash join fills its dynamic filter once every partition that builds a hash table has
//! reported, and it counts those partitions from the partitioning of its inputs. A task runs one
//! partition of its stage, so a join that the task runs at one of several partitions would wait
//! for reports that never come. The task gives each such join inputs of one partition, then lets
//! DataFusion push the join filters into the scans of the task.
//!
//! A value set filter reads all of its values in each task, so it fills its dynamic filter
//! without waiting for other partitions.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{JoinType, Result, internal_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase, FilterPushdownPropagation,
};
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode, SortMergeJoinExec,
};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties, replace_children_if_necessary,
};
use datafusion::prelude::SessionConfig;
use sail_physical_plan::coalesce::CoalesceExec;
use sail_physical_plan::join_filter::JoinFilterExec;
use sail_physical_plan::key_distribution::KeyDistributionExec;
use sail_physical_plan::range_repartition::RangeRepartitionExec;
use sail_physical_plan::repartition::ExplicitRepartitionExec;
use sail_physical_plan::value_set_filter::ValueSetFilterExec;

/// Marks a job context whose tasks push the dynamic filters of their collected hash joins and
/// value set filters into their scans.
pub(crate) struct BroadcastJoinFilters;

/// The context with [`BroadcastJoinFilters`].
pub(crate) fn with_broadcast_join_filters(context: &TaskContext) -> Arc<TaskContext> {
    let mut config = context.session_config().clone();
    config.set_extension(Arc::new(BroadcastJoinFilters));
    Arc::new(with_config(context, config))
}

/// The task plan with the dynamic filters of its collected hash joins and value set filters
/// pushed into its scans, and a context in which those nodes fill them, when the context carries
/// [`BroadcastJoinFilters`], the options keep dynamic filters on, and every join gets the build
/// reports that it counts.
/// `partition` is the partition of the plan that the task runs.
pub(super) fn push_join_dynamic_filters(
    plan: Arc<dyn ExecutionPlan>,
    partition: usize,
    context: Arc<TaskContext>,
) -> Result<(Arc<dyn ExecutionPlan>, Arc<TaskContext>)> {
    let config = context.session_config();
    if config.get_extension::<BroadcastJoinFilters>().is_none()
        || !config.options().optimizer.enable_dynamic_filter_pushdown
    {
        return Ok((plan, context));
    }
    let Some(plan) = filtered_plan(&plan, partition, config.options())? else {
        return Ok((plan, context));
    };
    let mut config = config.clone();
    config
        .options_mut()
        .optimizer
        .enable_join_dynamic_filter_pushdown = true;
    Ok((plan, Arc::new(with_config(&context, config))))
}

fn with_config(context: &TaskContext, config: SessionConfig) -> TaskContext {
    TaskContext::new(
        context.task_id(),
        context.session_id(),
        config,
        context.scalar_functions().clone(),
        context.higher_order_functions().clone(),
        context.aggregate_functions().clone(),
        context.window_functions().clone(),
        context.runtime_env(),
    )
}

/// The task plan with the dynamic filters of its hash joins and value set filters pushed into
/// its scans, or none when the plan has neither a collected hash join nor a value set filter, a
/// join with a filter has a build key of a nested type, or a join would wait for a partition
/// that the task does not run. In the last two cases the value set filters of the plan run
/// without dynamic filters too.
fn filtered_plan(
    plan: &Arc<dyn ExecutionPlan>,
    partition: usize,
    options: &ConfigOptions,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if !any_node(plan, fills_filter_in_task)? {
        return Ok(None);
    }
    let plan = view_joins(plan, Runs::One(partition))?;
    let mut options = options.clone();
    options.optimizer.enable_join_dynamic_filter_pushdown = true;
    // The driver has pushed the TopK and aggregate dynamic filters that the session enables.
    options.optimizer.enable_topk_dynamic_filter_pushdown = false;
    options.optimizer.enable_aggregate_dynamic_filter_pushdown = false;
    let plan = FilterPushdown::new_post_optimization().optimize(plan, &options)?;
    if any_node(&plan, has_nested_filter_key)? {
        log::debug!(
            "partition {partition} runs without dynamic filters of joins and value set filters: a \
            hash join with a filter has a nested build key"
        );
        return Ok(None);
    }
    if !reports_arrive(&plan, Runs::One(partition))? {
        log::debug!(
            "partition {partition} runs without dynamic filters of joins and value set filters: a \
            hash join with a filter would not get every build report"
        );
        return Ok(None);
    }
    Ok(Some(plan))
}

/// The partitions of a node that a task runs.
#[derive(Clone, Copy)]
enum Runs {
    /// Every partition, each once, as in one process.
    All,
    /// One partition.
    One(usize),
    /// No partition.
    Never,
}

/// The partition of a node of several partitions that the task runs alone.
fn one_of_many(plan: &Arc<dyn ExecutionPlan>, runs: Runs) -> Option<usize> {
    match runs {
        Runs::One(partition) if plan.output_partitioning().partition_count() > 1 => Some(partition),
        _ => None,
    }
}

/// The plan with each collected hash join that the task runs at one of several partitions
/// reading one partition of its probe input, so that it counts one build report. A join that
/// emits its unmatched build rows does so after its last probe partition, which in a view of
/// one partition every task would be, so such a join keeps its input (see [`is_viewable_join`]).
fn view_joins(plan: &Arc<dyn ExecutionPlan>, runs: Runs) -> Result<Arc<dyn ExecutionPlan>> {
    let Some(partition) = one_of_many(plan, runs) else {
        return Ok(Arc::clone(plan));
    };
    let Some(child_runs) = child_runs(plan.as_ref(), partition) else {
        return Ok(Arc::clone(plan));
    };
    let mut children = plan
        .children()
        .into_iter()
        .zip(child_runs)
        .map(|(child, runs)| view_joins(child, runs))
        .collect::<Result<Vec<_>>>()?;
    if !is_viewable_join(plan) {
        return replace_children_if_necessary(Arc::clone(plan), children);
    }
    let Some(probe) = children.pop() else {
        return internal_err!("a hash join has two children");
    };
    children.push(PartitionMapExec::single(probe, partition));
    let join = replace_children_if_necessary(Arc::clone(plan), children)?;
    Ok(Arc::new(PartitionMapExec::new(
        join,
        0,
        partition,
        Arc::clone(plan.properties()),
    )))
}

/// Whether each hash join with a dynamic filter gets the build reports that it counts: the task
/// runs every partition of the join, or the join reads inputs of one partition.
fn reports_arrive(plan: &Arc<dyn ExecutionPlan>, runs: Runs) -> Result<bool> {
    // Views of one partition exist only where the task runs one partition, so a node that it
    // runs whole gets every report. A node of one partition can still read a view below it.
    let Runs::One(partition) = runs else {
        return Ok(true);
    };
    let many = plan.output_partitioning().partition_count() > 1;
    if many && has_join_filter(plan) {
        return Ok(false);
    }
    let Some(child_runs) = child_runs(plan.as_ref(), partition) else {
        // A node of one partition reads every partition of its children.
        return Ok(!many || !any_node(plan, has_join_filter)?);
    };
    for (child, runs) in plan.children().into_iter().zip(child_runs) {
        if !reports_arrive(child, runs)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The partitions of each child of a node that a task runs when it runs one partition of the
/// node, or none for a node whose partitions are not known to map to those of its children.
/// A node that runs another partition of a child than this mapping says fails the task in
/// [`PartitionMapExec`], whose only partition is the one the mapping gives.
fn child_runs(plan: &dyn ExecutionPlan, partition: usize) -> Option<Vec<Runs>> {
    let one = Runs::One(partition);
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return match join.partition_mode() {
            PartitionMode::CollectLeft => Some(vec![Runs::All, one]),
            PartitionMode::Partitioned => Some(vec![one, one]),
            PartitionMode::Auto => None,
        };
    }
    if let Some(map) = plan.downcast_ref::<PartitionMapExec>() {
        return Some(vec![Runs::One(map.input_partition)]);
    }
    if plan.is::<CrossJoinExec>()
        || plan.is::<NestedLoopJoinExec>()
        || plan.is::<ValueSetFilterExec>()
    {
        return Some(vec![Runs::All, one]);
    }
    if plan.is::<SortMergeJoinExec>() {
        return Some(vec![one, one]);
    }
    // The summary input of a join filter has one partition, which every partition reads.
    if plan.is::<JoinFilterExec>() {
        return Some(vec![one, Runs::All]);
    }
    if let Some(union) = plan.downcast_ref::<UnionExec>() {
        let mut first = 0;
        let runs = union
            .children()
            .into_iter()
            .map(|child| {
                let count = child.output_partitioning().partition_count();
                let runs = if (first..first + count).contains(&partition) {
                    Runs::One(partition - first)
                } else {
                    Runs::Never
                };
                first += count;
                runs
            })
            .collect();
        return Some(runs);
    }
    let repartitions = plan.is::<RepartitionExec>()
        || plan.is::<ExplicitRepartitionExec>()
        || plan.is::<KeyDistributionExec>()
        || plan.is::<RangeRepartitionExec>()
        || plan.is::<CoalesceExec>();
    match plan.children().as_slice() {
        [] => Some(vec![]),
        // A node with one input of as many partitions runs each partition of the input as its
        // partition of the same number, unless it moves rows between partitions.
        [child]
            if !repartitions
                && child.output_partitioning().partition_count()
                    == plan.output_partitioning().partition_count() =>
        {
            Some(vec![one])
        }
        _ => None,
    }
}

/// Whether a node can fill a dynamic filter from what the task reads.
fn fills_filter_in_task(plan: &Arc<dyn ExecutionPlan>) -> bool {
    is_viewable_join(plan) || plan.is::<ValueSetFilterExec>()
}

/// Whether a plan is a collected hash join that can get a dynamic filter, which needs every
/// probe row to require a match, and that emits no build row without a match.
fn is_viewable_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<HashJoinExec>().is_some_and(|join| {
        *join.partition_mode() == PartitionMode::CollectLeft
            && matches!(join.join_type(), JoinType::Inner | JoinType::RightSemi)
    })
}

fn has_join_filter(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<HashJoinExec>() && !plan.dynamic_expressions_produced().is_empty()
}

/// Whether a hash join with a dynamic filter has a build key of a nested type. The join fills
/// the filter with the minimum and maximum of each build key, which DataFusion cannot compute
/// for a list of structs.
fn has_nested_filter_key(plan: &Arc<dyn ExecutionPlan>) -> bool {
    has_join_filter(plan)
        && plan.downcast_ref::<HashJoinExec>().is_some_and(|join| {
            let schema = join.left().schema();
            join.on()
                .iter()
                .any(|(key, _)| match key.data_type(&schema) {
                    Ok(data_type) => data_type.is_nested(),
                    Err(_) => true,
                })
        })
}

fn any_node(
    plan: &Arc<dyn ExecutionPlan>,
    predicate: fn(&Arc<dyn ExecutionPlan>) -> bool,
) -> Result<bool> {
    let mut found = false;
    plan.apply(|node| {
        found = predicate(node);
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(found)
}

/// Runs one partition of its input as one partition of its own.
#[derive(Debug)]
struct PartitionMapExec {
    input: Arc<dyn ExecutionPlan>,
    /// The partition of the input that this node reads.
    input_partition: usize,
    /// The only partition of this node that runs.
    output_partition: usize,
    properties: Arc<PlanProperties>,
}

impl PartitionMapExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        input_partition: usize,
        output_partition: usize,
        properties: Arc<PlanProperties>,
    ) -> Self {
        Self {
            input,
            input_partition,
            output_partition,
            properties,
        }
    }

    /// A node of one partition that reads the given partition of its input.
    fn single(input: Arc<dyn ExecutionPlan>, partition: usize) -> Arc<dyn ExecutionPlan> {
        let properties = PlanProperties::clone(input.properties())
            .with_partitioning(Partitioning::UnknownPartitioning(1));
        Arc::new(Self::new(input, partition, 0, Arc::new(properties)))
    }
}

impl DisplayAs for PartitionMapExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "PartitionMapExec: input_partition={}, output_partition={}",
            self.input_partition, self.output_partition
        )
    }
}

impl ExecutionPlan for PartitionMapExec {
    fn name(&self) -> &'static str {
        "PartitionMapExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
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

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    /// The properties stay those of the plan that the task was given, which hold for a child
    /// with filters pushed into it.
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("{} requires exactly one child", self.name());
        };
        Ok(Arc::new(Self::new(
            Arc::clone(input),
            self.input_partition,
            self.output_partition,
            Arc::clone(&self.properties),
        )))
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        FilterDescription::from_children(parent_filters, &self.children())
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        Ok(FilterPushdownPropagation::if_all(child_pushdown_result))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != self.output_partition {
            return internal_err!(
                "{} runs partition {} only, not {partition}",
                self.name(),
                self.output_partition
            );
        }
        self.input.execute(self.input_partition, context)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::time::Duration;

    use datafusion::arrow::array::{Int64Array, ListArray, RecordBatch, StructArray};
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
    use datafusion::common::NullEquality;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::coop::CooperativeExec;
    use datafusion::physical_plan::sorts::sort::SortExec;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::{SessionConfig, SessionContext};
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use url::Url;

    use super::*;

    type TestResult<T = ()> = std::result::Result<T, Box<dyn Error>>;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
    }

    fn batch(ids: Vec<i64>) -> TestResult<RecordBatch> {
        Ok(RecordBatch::try_new(
            schema(),
            vec![Arc::new(Int64Array::from(ids))],
        )?)
    }

    fn rows(ids: Vec<i64>) -> TestResult<Arc<dyn ExecutionPlan>> {
        Ok(MemorySourceConfig::try_new_exec(
            &[vec![batch(ids)?]],
            schema(),
            None,
        )?)
    }

    /// A Parquet scan of the store `name` with one file for each partition.
    async fn scan(
        ctx: &SessionContext,
        name: &str,
        files: Vec<Vec<i64>>,
    ) -> TestResult<Arc<dyn ExecutionPlan>> {
        let files = files.into_iter().map(batch).collect::<TestResult<_>>()?;
        scan_batches(ctx, name, schema(), files).await
    }

    /// A Parquet scan of the store `name` with a file of one batch for each partition.
    async fn scan_batches(
        ctx: &SessionContext,
        name: &str,
        schema: SchemaRef,
        files: Vec<RecordBatch>,
    ) -> TestResult<Arc<dyn ExecutionPlan>> {
        let url = format!("memory://{name}/");
        let store = Arc::new(InMemory::new());
        ctx.register_object_store(&Url::parse(&url)?, store.clone());
        let mut groups = vec![];
        for (index, file) in files.into_iter().enumerate() {
            let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None)?;
            writer.write(&file)?;
            let bytes = writer.into_inner()?;
            let path = format!("p{index}.parquet");
            let size = bytes.len() as u64;
            store
                .put(&ObjectPath::from(path.as_str()), bytes.into())
                .await?;
            groups.push(FileGroup::from(vec![PartitionedFile::new(path, size)]));
        }
        Ok(DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(
                ObjectStoreUrl::parse(&url)?,
                Arc::new(ParquetSource::new(TableSchema::from(schema))),
            )
            .with_file_groups(groups)
            .build(),
        ))
    }

    /// A join that collects `build` and probes `probe` by `id`. An inner join keeps the
    /// column of `probe` only.
    fn join(
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
    ) -> TestResult<Arc<dyn ExecutionPlan>> {
        let on = vec![(col("id", &schema())?, col("id", &schema())?)];
        let projection = (join_type == JoinType::Inner).then(|| vec![1]);
        Ok(Arc::new(HashJoinExec::try_new(
            build,
            probe,
            on,
            None,
            &join_type,
            projection,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    fn options(ctx: &SessionContext) -> ConfigOptions {
        ConfigOptions::clone(ctx.state().config_options())
    }

    fn text(plan: &Arc<dyn ExecutionPlan>) -> String {
        displayable(plan.as_ref()).indent(true).to_string()
    }

    /// The rows of a partition of the plan, run as a task with join filters runs it.
    async fn run(
        ctx: &SessionContext,
        plan: &Arc<dyn ExecutionPlan>,
        partition: usize,
    ) -> TestResult<usize> {
        let mut config = ctx.copied_config();
        config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;
        let context = Arc::new(TaskContext::from(&ctx.state()).with_session_config(config));
        let stream = plan.execute(partition, context)?;
        let batches = tokio::time::timeout(
            Duration::from_secs(10),
            datafusion::physical_plan::common::collect(stream),
        )
        .await??;
        Ok(batches.iter().map(|batch| batch.num_rows()).sum())
    }

    #[tokio::test]
    async fn a_task_fills_the_filter_of_a_collected_join_from_its_own_build() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let probe = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        // A node with one input of as many partitions runs the partition of the same number.
        let plan: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(join(
            rows(vec![3])?,
            probe,
            JoinType::Inner,
        )?));
        let Some(plan) = filtered_plan(&plan, 1, &options(&ctx))? else {
            return Err("the join gets no filter".into());
        };
        assert!(text(&plan).contains("DynamicFilter"), "{}", text(&plan));
        assert_eq!(plan.output_partitioning().partition_count(), 2);
        assert_eq!(run(&ctx, &plan, 1).await?, 1);
        assert!(run(&ctx, &plan, 0).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn a_task_fills_the_filter_of_a_value_set_filter_from_its_own_values() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let input = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        let values = rows(vec![3])?;
        let values_key = col("id", &values.schema())?;
        let input_key = col("id", &input.schema())?;
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ValueSetFilterExec::try_new(
            values, values_key, input, input_key, false,
        )?);
        let Some(plan) = filtered_plan(&plan, 1, &options(&ctx))? else {
            return Err("the value set filter gets no filter".into());
        };
        assert!(text(&plan).contains("DynamicFilter"), "{}", text(&plan));
        assert_eq!(run(&ctx, &plan, 1).await?, 1);
        assert_eq!(run(&ctx, &plan, 0).await?, 0);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_pushes_the_filters_of_stacked_joins_into_one_scan() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let probe = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        let lower = join(rows(vec![2, 3])?, probe, JoinType::Inner)?;
        let plan = join(rows(vec![3])?, lower, JoinType::Inner)?;
        let Some(plan) = filtered_plan(&plan, 1, &options(&ctx))? else {
            return Err("the joins get no filter".into());
        };
        let text = text(&plan);
        let scan = text
            .lines()
            .find(|line| line.contains("file_type=parquet"))
            .unwrap_or_default();
        assert_eq!(scan.matches("DynamicFilter").count(), 2, "{text}");
        assert_eq!(run(&ctx, &plan, 1).await?, 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_maps_a_partition_of_a_union_to_the_partition_of_its_input() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let first = join(
            rows(vec![1, 2])?,
            scan(&ctx, "a", vec![vec![1], vec![2]]).await?,
            JoinType::Inner,
        )?;
        let second = join(
            rows(vec![4])?,
            scan(&ctx, "b", vec![vec![3], vec![4]]).await?,
            JoinType::Inner,
        )?;
        let plan = UnionExec::try_new(vec![first, second])?;
        // Partition 3 of the union is partition 1 of the second join.
        let Some(plan) = filtered_plan(&plan, 3, &options(&ctx))? else {
            return Err("the join gets no filter".into());
        };
        let text = text(&plan);
        assert_eq!(text.matches("PartitionMapExec").count(), 2, "{text}");
        assert!(
            text.contains("input_partition=1, output_partition=0"),
            "{text}"
        );
        assert_eq!(run(&ctx, &plan, 3).await?, 1);
        assert!(run(&ctx, &plan, 2).await.is_err());
        Ok(())
    }

    /// Rows of a column `id`, each a list of one struct whose field `x` is the given value, and
    /// a column `n` with the value.
    fn nested_batch(values: Vec<i64>) -> TestResult<RecordBatch> {
        let fields = Fields::from(vec![Field::new("x", DataType::Int64, false)]);
        let element = Arc::new(Field::new_list_field(
            DataType::Struct(fields.clone()),
            false,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::List(Arc::clone(&element)), false),
            Field::new("n", DataType::Int64, false),
        ]));
        let numbers = Arc::new(Int64Array::from(values));
        let offsets = OffsetBuffer::from_lengths(vec![1; numbers.len()]);
        let structs = StructArray::try_new(fields, vec![numbers.clone()], None)?;
        let lists = ListArray::try_new(element, offsets, Arc::new(structs), None)?;
        Ok(RecordBatch::try_new(
            schema,
            vec![Arc::new(lists), numbers],
        )?)
    }

    #[tokio::test]
    async fn a_task_leaves_a_join_on_a_list_of_structs() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let build = nested_batch(vec![3])?;
        let schema = build.schema();
        let files = vec![nested_batch(vec![1, 2])?, nested_batch(vec![3, 4])?];
        let probe = scan_batches(&ctx, "t", Arc::clone(&schema), files).await?;
        // The scan cannot use a filter on a nested column, so the sort above it puts the filter
        // of the join below itself, and the join has to fill it from its build key.
        let order = LexOrdering::new(vec![PhysicalSortExpr::new_default(col("n", &schema)?)])
            .ok_or("a sort needs an ordering")?;
        let probe = Arc::new(SortExec::new(order, probe).with_preserve_partitioning(true));
        let build = MemorySourceConfig::try_new_exec(&[vec![build]], schema, None)?;
        let plan = join(build, probe, JoinType::Inner)?;
        let pushed = FilterPushdown::new_post_optimization()
            .optimize(view_joins(&plan, Runs::One(1))?, &options(&ctx))?;
        assert!(any_node(&pushed, has_join_filter)?, "{}", text(&pushed));
        assert!(filtered_plan(&plan, 1, &options(&ctx))?.is_none());
        let rows: usize = collect(plan, ctx.task_ctx())
            .await?
            .iter()
            .map(|batch| batch.num_rows())
            .sum();
        assert_eq!(rows, 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_leaves_a_join_that_emits_unmatched_build_rows() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let probe = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        let plan = join(rows(vec![3, 5])?, probe, JoinType::Left)?;
        assert!(filtered_plan(&plan, 1, &options(&ctx))?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn a_task_leaves_a_join_below_an_unknown_mapping_of_partitions() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let probe = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        let plan: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            join(rows(vec![3])?, probe, JoinType::Inner)?,
            Partitioning::RoundRobinBatch(2),
        )?);
        assert!(filtered_plan(&plan, 1, &options(&ctx))?.is_none());
        // Every partition of the plan reads the whole join, as in one process.
        let rows: usize = collect(plan, ctx.task_ctx())
            .await?
            .iter()
            .map(|batch| batch.num_rows())
            .sum();
        assert_eq!(rows, 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_leaves_a_partitioned_join_below_a_collected_join() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        // A partitioned join gets a filter only over inputs partitioned alike by its keys.
        let hashed = |plan| -> TestResult<Arc<dyn ExecutionPlan>> {
            let keys = vec![col("id", &schema())?];
            Ok(Arc::new(RepartitionExec::try_new(
                plan,
                Partitioning::Hash(keys, 2),
            )?))
        };
        let files = || vec![vec![1, 2], vec![3, 4]];
        let on = vec![(col("id", &schema())?, col("id", &schema())?)];
        // The task would give the partitioned join one of its two build reports.
        let partitioned = Arc::new(HashJoinExec::try_new(
            hashed(scan(&ctx, "a", files()).await?)?,
            hashed(scan(&ctx, "b", files()).await?)?,
            on,
            None,
            &JoinType::Inner,
            Some(vec![1]),
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        let plan = join(rows(vec![3])?, partitioned, JoinType::Inner)?;
        assert!(filtered_plan(&plan, 1, &options(&ctx))?.is_none());
        let rows: usize = collect(plan, ctx.task_ctx())
            .await?
            .iter()
            .map(|batch| batch.num_rows())
            .sum();
        assert_eq!(rows, 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_filters_only_with_the_marker_and_dynamic_filters_on() -> TestResult {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        let probe = scan(&ctx, "t", vec![vec![1, 2], vec![3, 4]]).await?;
        let plan = join(rows(vec![3])?, probe, JoinType::Inner)?;
        let filters = |context: Arc<TaskContext>| -> TestResult<bool> {
            let (pushed, context) = push_join_dynamic_filters(Arc::clone(&plan), 1, context)?;
            let flag = context
                .session_config()
                .options()
                .optimizer
                .enable_join_dynamic_filter_pushdown;
            Ok(!Arc::ptr_eq(&pushed, &plan) && flag)
        };
        let mut config = ctx.copied_config();
        config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = false;
        let context = TaskContext::from(&ctx.state()).with_session_config(config.clone());
        assert!(!filters(Arc::new(with_config(&context, config.clone())))?);
        assert!(filters(with_broadcast_join_filters(&context))?);
        config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = false;
        let context = TaskContext::from(&ctx.state()).with_session_config(config);
        assert!(!filters(with_broadcast_join_filters(&context))?);
        Ok(())
    }
}
