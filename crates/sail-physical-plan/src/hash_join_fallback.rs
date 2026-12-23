// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{JoinType, NullEquality};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::joins::utils::{JoinFilter, JoinOn};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode, SortMergeJoinExec};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{
    DataFusionError, Result, Statistics, exec_datafusion_err, exec_err, plan_datafusion_err,
};
use futures::{StreamExt, TryStreamExt};
use sail_common_datafusion::session::task_slots::WorkerTaskSlots;

/// Runs each partition of a partitioned hash join as a sort-merge join when the build side
/// of the partition grows beyond a size or the hash join runs out of memory as it builds.
///
/// A hash join holds the build side of a partition in memory, while a sort-merge join sorts
/// both inputs and can spill them to disk. Each partition reads its build side first, in a
/// reservation of the memory pool. Once the rows read exceed `max_build_bytes`, or a smaller
/// size that a memory pool with a limit sets (see [`partition_build_limit`]), or the pool has
/// no room for them, they and the rest of the build side are sorted and merged with the
/// sorted probe side. Otherwise the hash join runs the partition over the rows read, and a
/// sort-merge join runs it over the same rows if the hash join runs out of memory before it
/// reads the probe side. No input is read twice, and the build side is read to its end
/// before the probe side.
///
/// The input is the hash join, whose inputs are [`HashJoinFallbackInputExec`] nodes through
/// which this node passes the streams of each partition to the hash join. Each partition
/// starts the hash join when it starts, and drops it if it runs as a sort-merge join, which
/// reports the partition as canceled to a dynamic filter of the hash join, so the other
/// partitions do not wait for it and its probe rows pass the filter.
#[derive(Debug)]
pub struct HashJoinFallbackExec {
    input: Arc<dyn ExecutionPlan>,
    max_build_bytes: usize,
    metrics: ExecutionPlanMetricsSet,
}

impl HashJoinFallbackExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, max_build_bytes: usize) -> Self {
        Self {
            input,
            max_build_bytes,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Wraps a partitioned hash join whose partitions can run as sort-merge joins with the
    /// same output, with a [`HashJoinFallbackInputExec`] above each input of the join.
    /// Returns `None` for other plans, for null-aware joins, joins with a limit or an output
    /// ordering, joins that are wrapped already, and joins whose sort-merge plan would have
    /// another schema.
    pub fn try_wrap(plan: &Arc<dyn ExecutionPlan>, max_build_bytes: usize) -> Result<Option<Self>> {
        let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
            return Ok(None);
        };
        if !is_eligible(join) || join.left().is::<HashJoinFallbackInputExec>() {
            return Ok(None);
        }
        let children = vec![
            Arc::new(HashJoinFallbackInputExec::new(Arc::clone(join.left()))) as _,
            Arc::new(HashJoinFallbackInputExec::new(Arc::clone(join.right()))) as _,
        ];
        // The inputs keep the properties of the join's inputs, and the join keeps its own.
        let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep);
        let Ok(wrapped) = Arc::clone(plan).replace_children(children, options) else {
            return Ok(None);
        };
        let Some(parts) = JoinParts::of(&wrapped) else {
            return Ok(None);
        };
        let Ok(sort_merge) = parts.sort_merge_plan() else {
            return Ok(None);
        };
        if sort_merge.schema().fields() != plan.schema().fields()
            || wrapped.schema().fields() != plan.schema().fields()
        {
            return Ok(None);
        }
        Ok(Some(Self::new(wrapped, max_build_bytes)))
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn max_build_bytes(&self) -> usize {
        self.max_build_bytes
    }
}

/// A partitioned hash join without a limit or an output ordering, whose build side has a
/// key that is not a literal, since a sort by literal keys does not read its input before
/// its first batch.
fn is_eligible(join: &HashJoinExec) -> bool {
    *join.partition_mode() == PartitionMode::Partitioned
        && !join.null_aware
        && join.fetch().is_none()
        && join.properties().output_ordering().is_none()
        && !join.on().iter().all(|(left, _)| left.is::<Literal>())
}

/// The streams of each partition that an input of the hash join returns.
type Slots = Arc<Mutex<HashMap<usize, SendableRecordBatchStream>>>;

fn put(slots: &Slots, partition: usize, stream: SendableRecordBatchStream) -> Result<()> {
    slots
        .lock()
        .map_err(|_| exec_datafusion_err!("hash join input lock is poisoned"))?
        .insert(partition, stream);
    Ok(())
}

/// The inputs and the definition of a wrapped hash join.
struct JoinParts {
    /// The inputs below the [`HashJoinFallbackInputExec`] nodes.
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    left_slots: Slots,
    right_slots: Slots,
    on: JoinOn,
    filter: Option<JoinFilter>,
    join_type: JoinType,
    projection: Option<Vec<usize>>,
    null_equality: NullEquality,
}

impl JoinParts {
    fn of(plan: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let join = plan.downcast_ref::<HashJoinExec>()?;
        let left = join.left().downcast_ref::<HashJoinFallbackInputExec>()?;
        let right = join.right().downcast_ref::<HashJoinFallbackInputExec>()?;
        is_eligible(join).then(|| Self {
            left: Arc::clone(left.input()),
            right: Arc::clone(right.input()),
            left_slots: Arc::clone(&left.slots),
            right_slots: Arc::clone(&right.slots),
            on: join.on().to_vec(),
            filter: join.filter().cloned(),
            join_type: *join.join_type(),
            projection: join
                .projection
                .as_ref()
                .map(|projection| projection.to_vec()),
            null_equality: join.null_equality(),
        })
    }

    /// Removes the streams of a partition that the inputs of the hash join did not take.
    fn clear(&self, partition: usize) -> Result<()> {
        for slots in [&self.left_slots, &self.right_slots] {
            slots
                .lock()
                .map_err(|_| exec_datafusion_err!("hash join input lock is poisoned"))?
                .remove(&partition);
        }
        Ok(())
    }

    /// Passes the streams of a partition to the inputs of the hash join.
    fn put(
        &self,
        partition: usize,
        build: SendableRecordBatchStream,
        probe: SendableRecordBatchStream,
    ) -> Result<()> {
        put(&self.left_slots, partition, build)?;
        put(&self.right_slots, partition, probe)
    }

    fn sorted(
        input: Arc<dyn ExecutionPlan>,
        keys: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let ordering = LexOrdering::new(
            keys.into_iter()
                .map(|key| PhysicalSortExpr::new(key, SortOptions::default())),
        )
        .ok_or_else(|| plan_datafusion_err!("a sort-merge join requires join keys"))?;
        Ok(Arc::new(SortExec::new(ordering, input)))
    }

    fn left_keys(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.on.iter().map(|(left, _)| Arc::clone(left)).collect()
    }

    fn right_keys(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.on.iter().map(|(_, right)| Arc::clone(right)).collect()
    }

    /// The sort-merge join of inputs sorted by the join keys, with the output of the hash join.
    fn merge(
        &self,
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let merge: Arc<dyn ExecutionPlan> = Arc::new(SortMergeJoinExec::try_new(
            left,
            right,
            self.on.clone(),
            self.filter.clone(),
            self.join_type,
            vec![SortOptions::default(); self.on.len()],
            self.null_equality,
        )?);
        let Some(projection) = &self.projection else {
            return Ok(merge);
        };
        let schema = merge.schema();
        let columns = projection
            .iter()
            .map(|&index| {
                let name = schema.field(index).name().to_string();
                let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(&name, index));
                (column, name)
            })
            .collect::<Vec<_>>();
        Ok(Arc::new(ProjectionExec::try_new(columns, merge)?))
    }

    /// The sort-merge join of the inputs of the hash join.
    fn sort_merge_plan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        let left = Self::sorted(Arc::clone(&self.left), self.left_keys())?;
        let right = Self::sorted(Arc::clone(&self.right), self.right_keys())?;
        self.merge(left, right)
    }

    /// Runs a partition as a sort-merge join. The build side is sorted to its end before the
    /// probe side is read, as the hash join reads them, whichever side the sort-merge join
    /// streams: the stages that produce the inputs may rely on that order.
    async fn sort_merge(
        &self,
        build: Arc<dyn ExecutionPlan>,
        probe: SendableRecordBatchStream,
        context: Arc<TaskContext>,
        spills: SpillMetrics,
    ) -> Result<SendableRecordBatchStream> {
        let sorted_build = Self::sorted(build, self.left_keys())?;
        let mut rows = sorted_build.execute(0, Arc::clone(&context))?;
        let schema = rows.schema();
        // A sort reads all of its input before it returns its first batch.
        let first = rows.next().await;
        let left = one_shot(schema, futures::stream::iter(first).chain(rows));
        let right = Self::sorted(one_shot_of(probe), self.right_keys())?;
        let merge = self.merge(left, right)?;
        let stream = merge.execute(0, context)?;
        Ok(Box::pin(SpillReporting {
            stream,
            plans: vec![sorted_build, merge],
            spills,
        }))
    }
}

impl DisplayAs for HashJoinFallbackExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{}: max_build_bytes={}",
            Self::static_name(),
            self.max_build_bytes
        )
    }
}

impl ExecutionPlan for HashJoinFallbackExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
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
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [child] = children
            .try_into()
            .map_err(|_| plan_datafusion_err!("HashJoinFallbackExec requires exactly one child"))?;
        Ok(Arc::new(Self::new(child, self.max_build_bytes)))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(parts) = JoinParts::of(&self.input) else {
            return self.input.execute(partition, context);
        };
        let max_build_bytes = partition_build_limit(
            self.max_build_bytes,
            &context,
            self.properties().partitioning.partition_count(),
        );
        let sort_merge_partitions =
            MetricBuilder::new(&self.metrics).global_counter("sort_merge_partitions");
        let spills = SpillMetrics::new(&self.metrics, partition);
        let mut build = parts.left.execute(partition, Arc::clone(&context))?;
        let probe = parts.right.execute(partition, Arc::clone(&context))?;
        let handoff = Arc::new(Mutex::new(Handoff {
            held: None,
            passed: 0,
            built: false,
            probe: Some(probe),
        }));
        parts.put(
            partition,
            Handoff::build_stream(&handoff, parts.left.schema()),
            Handoff::probe_stream(&handoff, parts.right.schema()),
        )?;
        // The hash join of the partition exists for as long as this stream, or until the
        // partition runs as a sort-merge join. Dropping it before it has built reports the
        // partition as canceled to a dynamic filter that the partitions of the join share.
        let mut hash = match self.input.execute(partition, Arc::clone(&context)) {
            Ok(hash) => hash,
            Err(e) => {
                parts.clear(partition)?;
                return Err(e);
            }
        };
        let reservation = MemoryConsumer::new(format!("HashJoinFallbackInput[{partition}]"))
            .register(context.memory_pool());
        let stream = futures::stream::once(async move {
            let mut held = HeldRows::new(reservation);
            let mut within_limit = true;
            while within_limit && let Some(batch) = build.next().await {
                within_limit = held.push(batch?) && held.bytes <= max_build_bytes;
            }
            if !within_limit {
                drop(hash);
                sort_merge_partitions.add(1);
                let schema = build.schema();
                let rows = held.into_stream().chain(build);
                let probe = Handoff::take_probe(&handoff)?;
                return parts
                    .sort_merge(one_shot(schema, rows), probe, context, spills)
                    .await;
            }
            let build_schema = build.schema();
            drop(build);
            lock(&handoff)?.held = Some(held);
            let first = futures::future::poll_fn(|cx| {
                let poll = hash.poll_next_unpin(cx);
                // The hash join builds as soon as it has read the last row, within the same
                // poll, so a join that waits once it has read them all has built from them.
                if poll.is_pending()
                    && let Ok(mut state) = handoff.lock()
                    && state.built
                {
                    state.held = None;
                }
                poll
            })
            .await;
            if let Some(Err(e)) = &first
                && is_resources_exhausted(e)
                && let Some((held, probe)) = Handoff::take_back(&handoff)?
            {
                // The hash join ran out of memory as it built, before it read the probe side
                // or reported to a dynamic filter, and dropping it cancels its report and
                // releases its reservation.
                drop(hash);
                held.reserve_all();
                sort_merge_partitions.add(1);
                return parts
                    .sort_merge(
                        one_shot(build_schema, held.into_stream()),
                        probe,
                        context,
                        spills,
                    )
                    .await;
            }
            lock(&handoff)?.held = None;
            let schema = hash.schema();
            let output: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
                schema,
                futures::stream::iter(first).chain(hash),
            ));
            Ok(output)
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        match input_stats {
            [stats] => Ok(Arc::clone(stats)),
            _ => exec_err!("HashJoinFallbackExec requires the statistics of one input"),
        }
    }
}

/// An input of a hash join below a [`HashJoinFallbackExec`]. Each partition returns the
/// stream that the [`HashJoinFallbackExec`] passes to it, which reads the input itself.
pub struct HashJoinFallbackInputExec {
    input: Arc<dyn ExecutionPlan>,
    slots: Slots,
}

impl HashJoinFallbackInputExec {
    pub fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            slots: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
}

impl std::fmt::Debug for HashJoinFallbackInputExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HashJoinFallbackInputExec")
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for HashJoinFallbackInputExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", Self::static_name())
    }
}

impl ExecutionPlan for HashJoinFallbackInputExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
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
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [child] = children.try_into().map_err(|_| {
            plan_datafusion_err!("HashJoinFallbackInputExec requires exactly one child")
        })?;
        Ok(Arc::new(Self::new(child)))
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.slots
            .lock()
            .map_err(|_| exec_datafusion_err!("hash join input lock is poisoned"))?
            .remove(&partition)
            .ok_or_else(|| {
                exec_datafusion_err!(
                    "partition {partition} of a hash join input was not passed by HashJoinFallbackExec"
                )
            })
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        match input_stats {
            [stats] => Ok(Arc::clone(stats)),
            _ => exec_err!("HashJoinFallbackInputExec requires the statistics of one input"),
        }
    }
}

/// The rows of the build side of a partition that a [`HashJoinFallbackExec`] has read, in
/// a reservation of the memory pool.
struct HeldRows {
    /// The rows with the bytes of each that the reservation holds.
    rows: Vec<(RecordBatch, usize)>,
    /// The bytes of the rows, counting a buffer that several rows share once.
    bytes: usize,
    counter: RecordBatchMemoryCounter,
    reservation: MemoryReservation,
}

impl HeldRows {
    fn new(reservation: MemoryReservation) -> Self {
        Self {
            rows: vec![],
            bytes: 0,
            counter: RecordBatchMemoryCounter::new(),
            reservation,
        }
    }

    /// Puts all of the rows in the reservation again, once the hash join that read them has
    /// released its own reservation for them.
    fn reserve_all(&self) {
        let reserved = self.rows.iter().map(|(_, size)| size).sum::<usize>();
        self.reservation
            .grow(reserved.saturating_sub(self.reservation.size()));
    }

    /// Holds a batch, and returns whether the pool has room for it.
    fn push(&mut self, batch: RecordBatch) -> bool {
        let size = self.counter.count_batch(&batch);
        self.bytes = self.bytes.saturating_add(size);
        let reserved = self.reservation.try_grow(size).is_ok();
        self.rows.push((batch, if reserved { size } else { 0 }));
        reserved
    }

    /// A stream of the rows that releases the memory of each batch as it passes it on.
    fn into_stream(self) -> impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static {
        let Self {
            rows, reservation, ..
        } = self;
        futures::stream::iter(rows).map(move |(batch, size)| -> Result<RecordBatch> {
            reservation.shrink(size.min(reservation.size()));
            Ok(batch)
        })
    }
}

/// The inputs of the hash join that runs a partition. The rows of the build side that the
/// hash join reads stay held until it has built from them, so that a sort-merge join can
/// run the partition over them if the hash join runs out of memory as it builds.
struct Handoff {
    held: Option<HeldRows>,
    /// The number of held rows that the hash join has read.
    passed: usize,
    /// Whether the hash join has read all of the held rows.
    built: bool,
    probe: Option<SendableRecordBatchStream>,
}

fn lock(handoff: &Mutex<Handoff>) -> Result<std::sync::MutexGuard<'_, Handoff>> {
    handoff
        .lock()
        .map_err(|_| exec_datafusion_err!("hash join fallback state lock is poisoned"))
}

impl Handoff {
    /// The build side for the hash join: the held rows, each of which leaves the reservation
    /// of the held rows as the hash join, which reserves what it reads, takes it.
    fn build_stream(handoff: &Arc<Mutex<Self>>, schema: SchemaRef) -> SendableRecordBatchStream {
        let handoff = Arc::clone(handoff);
        let rows = futures::stream::poll_fn(move |_| {
            let mut guard = match lock(&handoff) {
                Ok(guard) => guard,
                Err(e) => return Poll::Ready(Some(Err(e))),
            };
            let state = &mut *guard;
            if state.built {
                return Poll::Ready(None);
            }
            let Some(held) = &state.held else {
                return Poll::Ready(Some(exec_err!(
                    "the build side of a hash join was read before it was passed"
                )));
            };
            let Some((batch, size)) = held.rows.get(state.passed) else {
                state.built = true;
                return Poll::Ready(None);
            };
            held.reservation
                .shrink((*size).min(held.reservation.size()));
            let batch = batch.clone();
            state.passed += 1;
            Poll::Ready(Some(Ok(batch)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, rows))
    }

    /// The probe side for the hash join, which reads it once it has built.
    fn probe_stream(handoff: &Arc<Mutex<Self>>, schema: SchemaRef) -> SendableRecordBatchStream {
        let handoff = Arc::clone(handoff);
        let probe = futures::stream::once(async move {
            let mut state = lock(&handoff)?;
            state.held = None;
            state
                .probe
                .take()
                .ok_or_else(|| exec_datafusion_err!("the probe side was already read"))
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(schema, probe))
    }

    fn take_probe(handoff: &Mutex<Self>) -> Result<SendableRecordBatchStream> {
        lock(handoff)?
            .probe
            .take()
            .ok_or_else(|| exec_datafusion_err!("the probe side was already read"))
    }

    /// The held rows and the probe side, if the hash join still holds neither.
    fn take_back(handoff: &Mutex<Self>) -> Result<Option<(HeldRows, SendableRecordBatchStream)>> {
        let mut state = lock(handoff)?;
        if state.held.is_none() || state.probe.is_none() {
            return Ok(None);
        }
        Ok(state.held.take().zip(state.probe.take()))
    }
}

/// The spills of the sorts and the sort-merge join that run a partition, which are not in
/// the plan tree.
struct SpillMetrics {
    count: Count,
    bytes: Count,
    rows: Count,
}

impl SpillMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            count: MetricBuilder::new(metrics).spill_count(partition),
            bytes: MetricBuilder::new(metrics).spilled_bytes(partition),
            rows: MetricBuilder::new(metrics).spilled_rows(partition),
        }
    }

    fn add(&self, plan: &Arc<dyn ExecutionPlan>) {
        if let Some(metrics) = plan.metrics() {
            self.count.add(metrics.spill_count().unwrap_or(0));
            self.bytes.add(metrics.spilled_bytes().unwrap_or(0));
            self.rows.add(metrics.spilled_rows().unwrap_or(0));
        }
        for child in plan.children() {
            self.add(child);
        }
    }
}

/// The output of a partition that runs as a sort-merge join, which adds the spills of the
/// plans that produce it to the metrics of the [`HashJoinFallbackExec`] when it is dropped.
struct SpillReporting {
    stream: SendableRecordBatchStream,
    plans: Vec<Arc<dyn ExecutionPlan>>,
    spills: SpillMetrics,
}

impl futures::Stream for SpillReporting {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.poll_next_unpin(cx)
    }
}

impl RecordBatchStream for SpillReporting {
    fn schema(&self) -> SchemaRef {
        self.stream.schema()
    }
}

impl Drop for SpillReporting {
    fn drop(&mut self) {
        for plan in &self.plans {
            self.spills.add(plan);
        }
    }
}

/// The size of the build side of one partition beyond which the partition runs as a
/// sort-merge join: `max_build_bytes`, and, in a memory pool with a limit, at most a quarter
/// of the share of the pool of each partition that runs at once: as many as the task slots
/// of a worker process, otherwise as many as the target partitions. A hash join holds about
/// three times the size of the build side it reads: the rows read, a copy that concatenates
/// them, and the hash table.
fn partition_build_limit(
    max_build_bytes: usize,
    context: &TaskContext,
    partitions: usize,
) -> usize {
    let MemoryLimit::Finite(limit) = context.memory_pool().memory_limit() else {
        return max_build_bytes;
    };
    let config = context.session_config();
    let at_once = config
        .get_extension::<WorkerTaskSlots>()
        .map_or_else(|| config.target_partitions(), |slots| slots.slots());
    let concurrent = partitions.min(at_once).max(1);
    max_build_bytes.min(limit / concurrent / 4)
}

fn is_resources_exhausted(error: &DataFusionError) -> bool {
    match error {
        DataFusionError::ResourcesExhausted(_) => true,
        DataFusionError::Shared(error) => is_resources_exhausted(error),
        DataFusionError::Context(_, error) => is_resources_exhausted(error),
        _ => matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
    }
}

fn one_shot(
    schema: SchemaRef,
    rows: impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> Arc<dyn ExecutionPlan> {
    one_shot_of(Box::pin(RecordBatchStreamAdapter::new(schema, rows)))
}

fn one_shot_of(stream: SendableRecordBatchStream) -> Arc<dyn ExecutionPlan> {
    Arc::new(OneShotExec::new(stream))
}

/// A plan with one partition that returns a stream it holds, once.
struct OneShotExec {
    stream: Mutex<Option<SendableRecordBatchStream>>,
    properties: Arc<PlanProperties>,
}

impl std::fmt::Debug for OneShotExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneShotExec").finish_non_exhaustive()
    }
}

impl OneShotExec {
    fn new(stream: SendableRecordBatchStream) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(stream.schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Self {
            stream: Mutex::new(Some(stream)),
            properties: Arc::new(properties),
        }
    }
}

impl DisplayAs for OneShotExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "OneShotExec")
    }
}

impl ExecutionPlan for OneShotExec {
    fn name(&self) -> &str {
        "OneShotExec"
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
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            exec_err!("OneShotExec has no children")
        }
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return exec_err!("OneShotExec has one partition, not partition {partition}");
        }
        self.stream
            .lock()
            .map_err(|_| plan_datafusion_err!("OneShotExec stream lock is poisoned"))?
            .take()
            .ok_or_else(|| plan_datafusion_err!("OneShotExec stream was already taken"))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::JoinSide;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryPool, MemoryReservation, UnboundedMemoryPool,
    };
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, lit};
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::utils::ColumnIndex;
    use datafusion::physical_plan::repartition::RepartitionExec;

    use super::*;

    /// Two partitions of `(k, <name>)` rows: partition `p` holds keys `p * 1000 + i` for `i`
    /// in `first..first + rows`, in batches of 100 rows, and a value of ten times the key.
    fn input(first: i64, rows: i64, name: &str) -> Result<Arc<dyn ExecutionPlan>> {
        input_with_nulls(first, rows, name, false)
    }

    /// Like [`input`], with null keys and values in place of the keys that are multiples
    /// of seven when `nulls` is set.
    fn input_with_nulls(
        first: i64,
        rows: i64,
        name: &str,
        nulls: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, nulls),
            Field::new(name, DataType::Int64, nulls),
        ]));
        let partitions = (0..2i64)
            .map(|p| {
                (first..first + rows)
                    .step_by(100)
                    .map(|start| {
                        let keys = (start..(start + 100).min(first + rows))
                            .map(|i| p * 1000 + i)
                            .map(|k| (!nulls || k % 7 != 0).then_some(k));
                        RecordBatch::try_new(
                            Arc::clone(&schema),
                            vec![
                                Arc::new(keys.clone().collect::<Int64Array>()),
                                Arc::new(keys.map(|k| k.map(|k| k * 10)).collect::<Int64Array>()),
                            ],
                        )
                        .map_err(Into::into)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MemorySourceConfig::try_new_exec(&partitions, schema, None)?)
    }

    fn on() -> JoinOn {
        vec![(
            Arc::new(Column::new("k", 0)) as _,
            Arc::new(Column::new("k", 0)) as _,
        )]
    }

    fn join(join_type: JoinType, projection: Option<Vec<usize>>) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(HashJoinExec::try_new(
            input(0, 500, "a")?,
            input(300, 400, "b")?,
            on(),
            None,
            &join_type,
            projection,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    /// The sorted rows of the plan, with each value as text so that every column type and
    /// nulls compare.
    async fn rows(
        plan: Arc<dyn ExecutionPlan>,
        context: Arc<TaskContext>,
    ) -> Result<Vec<Vec<String>>> {
        sorted_rows(collect(plan, context).await?)
    }

    fn sorted_rows(batches: Vec<RecordBatch>) -> Result<Vec<Vec<String>>> {
        let mut rows = vec![];
        for batch in batches {
            for i in 0..batch.num_rows() {
                let row = batch
                    .columns()
                    .iter()
                    .map(|column| {
                        datafusion::common::ScalarValue::try_from_array(column, i)
                            .map(|value| value.to_string())
                    })
                    .collect::<Result<Vec<_>>>()?;
                rows.push(row);
            }
        }
        rows.sort();
        Ok(rows)
    }

    fn sort_merge_partitions(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
        plan.metrics()?
            .sum_by_name("sort_merge_partitions")
            .map(|value| value.as_usize())
    }

    fn wrap(
        plan: &Arc<dyn ExecutionPlan>,
        max_build_bytes: usize,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(
            HashJoinFallbackExec::try_wrap(plan, max_build_bytes)?
                .ok_or_else(|| plan_datafusion_err!("expected a wrapped join"))?,
        ))
    }

    #[tokio::test]
    async fn test_partitions_beyond_the_size_run_as_sort_merge_joins() -> Result<()> {
        let context = Arc::new(TaskContext::default());
        for (join_type, projection) in [
            (JoinType::Inner, None),
            (JoinType::Inner, Some(vec![3, 0])),
            (JoinType::Left, None),
            (JoinType::Right, None),
            (JoinType::Full, None),
            (JoinType::LeftSemi, None),
            (JoinType::LeftAnti, None),
            (JoinType::RightSemi, None),
            (JoinType::RightAnti, None),
            (JoinType::LeftMark, None),
            (JoinType::RightMark, None),
        ] {
            let plan = join(join_type, projection)?;
            let expected = rows(Arc::clone(&plan), Arc::clone(&context)).await?;
            assert!(!expected.is_empty(), "{join_type}");
            for (max_build_bytes, merged) in [(usize::MAX, 0), (0, 2)] {
                let fallback = wrap(&plan, max_build_bytes)?;
                assert_eq!(fallback.schema(), plan.schema());
                let actual = rows(Arc::clone(&fallback), Arc::clone(&context)).await?;
                assert_eq!(actual, expected, "{join_type} {max_build_bytes}");
                assert_eq!(sort_merge_partitions(&fallback), Some(merged));
            }
        }
        Ok(())
    }

    /// A pool that refuses memory to the consumers whose names start with a prefix only.
    #[derive(Debug)]
    struct RefusingPool {
        prefix: &'static str,
        pool: UnboundedMemoryPool,
    }

    impl RefusingPool {
        fn context(prefix: &'static str) -> Result<Arc<TaskContext>> {
            let pool = Self {
                prefix,
                pool: UnboundedMemoryPool::default(),
            };
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::new(pool))
                .build_arc()?;
            Ok(Arc::new(TaskContext::default().with_runtime(runtime)))
        }
    }

    impl std::fmt::Display for RefusingPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RefusingPool({})", self.prefix)
        }
    }

    impl MemoryPool for RefusingPool {
        fn name(&self) -> &str {
            "RefusingPool"
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.pool.grow(reservation, additional)
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.pool.shrink(reservation, shrink)
        }

        fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
            if reservation.consumer().name().starts_with(self.prefix) {
                return Err(DataFusionError::ResourcesExhausted(format!(
                    "{additional} bytes for {}",
                    reservation.consumer().name()
                )));
            }
            self.pool.try_grow(reservation, additional)
        }

        fn reserved(&self) -> usize {
            self.pool.reserved()
        }
    }

    #[tokio::test]
    async fn test_partitions_whose_hash_join_runs_out_of_memory_run_as_sort_merge_joins()
    -> Result<()> {
        let context = RefusingPool::context("HashJoinInput")?;
        for join_type in [JoinType::Inner, JoinType::Full, JoinType::LeftAnti] {
            let plan = join(join_type, None)?;
            let expected = rows(Arc::clone(&plan), Arc::new(TaskContext::default())).await?;
            assert!(
                rows(Arc::clone(&plan), Arc::clone(&context)).await.is_err(),
                "{join_type}"
            );
            let fallback = wrap(&plan, usize::MAX)?;
            let actual = rows(Arc::clone(&fallback), Arc::clone(&context)).await?;
            assert_eq!(actual, expected, "{join_type}");
            assert_eq!(sort_merge_partitions(&fallback), Some(2));
        }
        Ok(())
    }

    #[test]
    fn test_pools_with_a_limit_cap_the_build_side_of_each_partition() -> Result<()> {
        let context = |pool: Arc<dyn MemoryPool>, slots: Option<usize>| -> Result<TaskContext> {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .build_arc()?;
            let mut config = datafusion::prelude::SessionConfig::new().with_target_partitions(4);
            if let Some(slots) = slots {
                config = config.with_extension(Arc::new(WorkerTaskSlots::new(slots)));
            }
            Ok(TaskContext::default()
                .with_session_config(config)
                .with_runtime(runtime))
        };
        let limited = context(Arc::new(GreedyMemoryPool::new(1_600_000)), None)?;
        // Four partitions run at once, so each one has 400,000 bytes of the pool.
        assert_eq!(partition_build_limit(usize::MAX, &limited, 10), 100_000);
        assert_eq!(partition_build_limit(usize::MAX, &limited, 2), 200_000);
        assert_eq!(partition_build_limit(1_000, &limited, 10), 1_000);
        // A worker with two task slots runs two partitions at once, whatever the target.
        let worker = context(Arc::new(GreedyMemoryPool::new(1_600_000)), Some(2))?;
        assert_eq!(partition_build_limit(usize::MAX, &worker, 10), 200_000);
        let unlimited = context(Arc::new(UnboundedMemoryPool::default()), None)?;
        assert_eq!(partition_build_limit(5_000_000, &unlimited, 10), 5_000_000);
        Ok(())
    }

    /// A join of hash-partitioned inputs with a dynamic filter, whose partitions report
    /// their build sides to one accumulator and wait for each other. The build side holds
    /// 20,000 rows of key 7 and one row of each key in `0..100`, the probe side one row of
    /// each key in `0..100`.
    /// Batches of `(k, <name>)` rows with the keys and a value equal to the key, in batches
    /// of 100 rows.
    fn batches(keys: &[i64], name: &str) -> Result<(SchemaRef, Vec<RecordBatch>)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new(name, DataType::Int64, false),
        ]));
        let batches = keys
            .chunks(100)
            .map(|keys| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(keys.to_vec())),
                        Arc::new(Int64Array::from(keys.to_vec())),
                    ],
                )
                .map_err(Into::into)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((schema, batches))
    }

    /// The rows of [`batches`] in two partitions by the hash of the key.
    fn hashed(keys: Vec<i64>, name: &str) -> Result<Arc<dyn ExecutionPlan>> {
        let (schema, batches) = batches(&keys, name)?;
        let input = MemorySourceConfig::try_new_exec(&[batches], schema, None)?;
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
        Ok(Arc::new(RepartitionExec::try_new(
            input,
            Partitioning::Hash(vec![key], 2),
        )?))
    }

    async fn within_seconds<T>(
        seconds: u64,
        future: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        tokio::time::timeout(Duration::from_secs(seconds), future)
            .await
            .map_err(|_| exec_datafusion_err!("the join did not finish"))?
    }

    #[expect(deprecated)]
    fn join_with_dynamic_filter() -> Result<(Arc<dyn ExecutionPlan>, Arc<DynamicFilterPhysicalExpr>)>
    {
        let build = std::iter::repeat_n(7, 20_000).chain(0..100).collect();
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("k", 0)) as _],
            datafusion::physical_expr::expressions::lit(true),
        ));
        let join = HashJoinExec::try_new(
            hashed(build, "a")?,
            hashed((0..100).collect(), "b")?,
            on(),
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?
        .with_dynamic_filter_expr(Arc::clone(&filter))?;
        Ok((Arc::new(join), filter))
    }

    #[tokio::test]
    async fn test_partitions_that_leave_the_hash_join_do_not_hold_up_its_dynamic_filter()
    -> Result<()> {
        let context = Arc::new(TaskContext::default());
        let (plan, _) = join_with_dynamic_filter()?;
        let expected = rows(plan, Arc::clone(&context)).await?;
        assert_eq!(expected.len(), 20_100);
        // The repartition gives batches with room for 8,192 rows of 16 bytes, so the
        // partition of key 7 holds three of them, and the other one batch of about 50 rows.
        let (plan, filter) = join_with_dynamic_filter()?;
        let fallback = wrap(&plan, 200_000)?;
        let actual = within_seconds(30, rows(Arc::clone(&fallback), context)).await?;
        assert_eq!(actual, expected);
        assert_eq!(sort_merge_partitions(&fallback), Some(1));
        assert!(filter.is_complete());
        Ok(())
    }

    #[tokio::test]
    async fn test_partitions_dropped_before_they_build_do_not_hold_up_the_dynamic_filter()
    -> Result<()> {
        // The build side of the outer join holds key 7 only, so the partition of the outer
        // join without it finishes without reading the inner join, which drops that
        // partition of the inner join before it starts.
        let (inner, filter) = join_with_dynamic_filter()?;
        let outer: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            hashed(vec![7], "c")?,
            wrap(&inner, usize::MAX)?,
            on(),
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        let batches = within_seconds(30, collect(outer, Arc::new(TaskContext::default()))).await?;
        let rows = batches.iter().map(|batch| batch.num_rows()).sum::<usize>();
        // The inner join gives 20,001 rows of key 7: 20,001 build rows and one probe row.
        assert_eq!(rows, 20_001);
        assert!(filter.is_complete());
        Ok(())
    }

    type Log = Arc<Mutex<Vec<&'static str>>>;

    fn record(log: &Log, event: &'static str) {
        if let Ok(mut log) = log.lock() {
            log.push(event);
        }
    }

    /// A plan with one partition of the batches, which records when it is first read and
    /// when it has no more rows.
    fn recorded(
        (schema, batches): (SchemaRef, Vec<RecordBatch>),
        log: &Log,
        name: &'static str,
    ) -> Arc<dyn ExecutionPlan> {
        let (first, last) = (Arc::clone(log), Arc::clone(log));
        let rows = futures::stream::once(async move {
            record(&first, name);
            futures::stream::iter(batches.into_iter().map(Ok))
        })
        .flatten()
        .chain(futures::stream::poll_fn(move |_| {
            record(&last, "end");
            Poll::Ready(None)
        }));
        one_shot(schema, rows)
    }

    #[tokio::test]
    async fn test_partitions_that_run_as_sort_merge_joins_read_the_build_side_first() -> Result<()>
    {
        for join_type in [
            JoinType::Inner,
            JoinType::Full,
            JoinType::Right,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::RightMark,
        ] {
            let log: Log = Arc::default();
            let keys = (0..1_000).collect::<Vec<_>>();
            let plan: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
                recorded(batches(&keys, "a")?, &log, "build"),
                recorded(batches(&keys[500..], "b")?, &log, "probe"),
                on(),
                None,
                &join_type,
                None,
                PartitionMode::Partitioned,
                NullEquality::NullEqualsNothing,
                false,
            )?);
            let fallback = wrap(&plan, 0)?;
            collect(Arc::clone(&fallback), Arc::new(TaskContext::default())).await?;
            assert_eq!(sort_merge_partitions(&fallback), Some(1));
            let log = log
                .lock()
                .map_err(|_| exec_datafusion_err!("log lock is poisoned"))?
                .clone();
            assert_eq!(log[..3], ["build", "end", "probe"], "{join_type}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_partitions_that_the_pool_has_no_room_for_run_as_sort_merge_joins() -> Result<()> {
        let context = RefusingPool::context("HashJoinFallbackInput")?;
        for join_type in [JoinType::Inner, JoinType::Right, JoinType::LeftAnti] {
            let plan = join(join_type, None)?;
            let expected = rows(Arc::clone(&plan), Arc::clone(&context)).await?;
            let fallback = wrap(&plan, usize::MAX)?;
            let actual = rows(Arc::clone(&fallback), Arc::clone(&context)).await?;
            assert_eq!(actual, expected, "{join_type}");
            assert_eq!(sort_merge_partitions(&fallback), Some(2));
        }
        Ok(())
    }

    /// `(a + b) % 30 = 0` over the values of the two sides.
    fn filter() -> JoinFilter {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let sum = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("a", 0)),
            Operator::Plus,
            Arc::new(Column::new("b", 1)),
        ));
        let remainder = Arc::new(BinaryExpr::new(sum, Operator::Modulo, lit(30i64)));
        JoinFilter::new(
            Arc::new(BinaryExpr::new(remainder, Operator::Eq, lit(0i64))),
            vec![
                ColumnIndex {
                    index: 1,
                    side: JoinSide::Left,
                },
                ColumnIndex {
                    index: 1,
                    side: JoinSide::Right,
                },
            ],
            schema,
        )
    }

    #[tokio::test]
    async fn test_sort_merge_partitions_keep_join_filters_and_null_keys() -> Result<()> {
        let context = Arc::new(TaskContext::default());
        for null_equality in [
            NullEquality::NullEqualsNothing,
            NullEquality::NullEqualsNull,
        ] {
            for join_type in [
                JoinType::Inner,
                JoinType::Left,
                JoinType::Right,
                JoinType::Full,
                JoinType::LeftSemi,
                JoinType::LeftAnti,
                JoinType::RightSemi,
                JoinType::RightAnti,
                JoinType::LeftMark,
                JoinType::RightMark,
            ] {
                let plan: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
                    input_with_nulls(0, 500, "a", true)?,
                    input_with_nulls(300, 400, "b", true)?,
                    on(),
                    Some(filter()),
                    &join_type,
                    None,
                    PartitionMode::Partitioned,
                    null_equality,
                    false,
                )?);
                let expected = rows(Arc::clone(&plan), Arc::clone(&context)).await?;
                let fallback = wrap(&plan, 0)?;
                let actual = rows(Arc::clone(&fallback), Arc::clone(&context)).await?;
                assert_eq!(actual, expected, "{join_type} {null_equality:?}");
                assert_eq!(sort_merge_partitions(&fallback), Some(2));
            }
        }
        Ok(())
    }

    #[test]
    fn test_only_partitioned_hash_joins_are_wrapped() -> Result<()> {
        let collect_left: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            input(0, 10, "a")?,
            input(0, 10, "b")?,
            on(),
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        let wrapped = wrap(&join(JoinType::Inner, None)?, 1)?;
        let wrapped = wrapped
            .downcast_ref::<HashJoinFallbackExec>()
            .ok_or_else(|| plan_datafusion_err!("expected a wrapped join"))?;
        assert!(HashJoinFallbackExec::try_wrap(wrapped.input(), 1)?.is_none());
        assert!(HashJoinFallbackExec::try_wrap(&collect_left, 1)?.is_none());
        let literal_keys: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            input(0, 10, "a")?,
            input(0, 10, "b")?,
            vec![(lit(1i64), Arc::new(Column::new("k", 0)) as _)],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        assert!(HashJoinFallbackExec::try_wrap(&literal_keys, 1)?.is_none());
        assert!(HashJoinFallbackExec::try_wrap(&input(0, 10, "a")?, 1)?.is_none());
        Ok(())
    }
}
