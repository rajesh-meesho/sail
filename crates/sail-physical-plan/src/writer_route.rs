// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, AsArray, OffsetSizeTrait, RecordBatch, RecordBatchOptions, UInt32Array, UInt64Array,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::compute::{concat_batches, partition, take, take_arrays, take_record_batch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::HashMap;
use datafusion::common::hash_utils::create_hashes;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
    RangePartitioning,
};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::repartition::{REPARTITION_RANDOM_STATE, RepartitionExec};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use datafusion_common::{Result, ScalarValue, SplitPoint, internal_err, plan_err};
use futures::{StreamExt, TryStreamExt, stream};
use sail_common_datafusion::session::task_slots::WorkerTaskSlots;

/// The name of the channel column that [`WriterRouteExec`] appends.
pub const WRITER_ROUTE_CHANNEL_COLUMN: &str = "__sail_writer_route_channel";

/// The held rows and the tracked keys of a task take at most this many times the target bytes,
/// and at most [`MAX_HELD_BYTES`].
const HELD_TARGETS: usize = 2;

/// The most memory that the held rows and the tracked keys of a task take, whatever the target
/// bytes, since the routing does not spill. A key keeps the channel of its task once it reaches
/// the target bytes or this many bytes, so that a task need not hold more to keep a key.
const MAX_HELD_BYTES: usize = 256 << 20;

/// The held rows of the input partitions that run at once take at most this fraction of a
/// bounded memory pool, so that the sort after the routing keeps the rest.
const HELD_POOL_DIVISOR: usize = 4;

/// The memory of one tracked key besides the bytes of its row format.
const KEY_ENTRY_BYTES: usize = size_of::<Key>() + size_of::<(Box<[u8]>, u32)>();

/// The key index of rows whose key the task does not track.
const UNTRACKED: u32 = u32::MAX;

/// Held batches with fewer rows than the batch size merge once this many of them follow the
/// last held batch with more rows, so that their memory stays close to the memory of their rows.
const SMALL_HELD_BATCHES: usize = 16;

/// A held column is copied when its buffers exceed the bytes of its rows by more than an eighth
/// and this many bytes, which covers the alignment of the buffers of small columns.
const BUFFER_SLACK: usize = 512;

/// The longest value that a view of a view column holds in place.
const INLINED_VIEW_BYTES: usize = 12;

/// A task changes the channel of a moving key only after it has sent the target bytes divided
/// by this number of the key on the current channel, so that a key that one task holds takes
/// few channels.
const MOVE_STEPS: usize = 8;

/// Appends a channel column that sends the small parts of a key to a few writer tasks.
///
/// A task adds up the bytes of the values of each key in its input partition. Once a key
/// reaches `target_bytes`, or 256 MiB when the target is larger, its rows keep the channel of
/// the task. The rows of a key that stays below that move to the channels that follow the
/// channel given by the hash of the key.
/// A task estimates the bytes of the key in all input partitions as its own bytes so far times
/// the number of input partitions, and spreads the moving parts of the key by input partition
/// over one channel for each `target_bytes` of that estimate. A task changes the channel of a
/// moving key as the estimate grows, after it has sent an eighth of the target on the current
/// channel. With no key columns, all rows have one key.
///
/// A task holds the rows of a key until the key keeps its channel or the input ends. The held
/// rows and the tracked keys take at most twice the target and at most 256 MiB, and with a bounded
/// memory pool at most an equal share of a quarter of the pool among the input partitions that run
/// at once on that pool: the task slots of a worker process, which has a pool of its own, and
/// otherwise all of them, since a local execution and the workers of a local cluster share the
/// pool of their process. When they would take more, or the pool cannot hold them, the keys with
/// the fewest held bytes move, and so do their later rows until the key keeps its channel. A task
/// tracks keys while their memory stays within half of that limit. The rows of a key that it does
/// not track take the channel given by the hash of the key.
///
/// The channel is the last column, of type `UInt64`, with values in `0..channels`. The rows do
/// not keep the order of the input.
#[derive(Debug, Clone)]
pub struct WriterRouteExec {
    input: Arc<dyn ExecutionPlan>,
    key_columns: Vec<usize>,
    channels: usize,
    target_bytes: usize,
    /// The most memory of held rows and tracked keys, and the most bytes of a key before it
    /// keeps the channel of its task.
    max_held_bytes: usize,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl WriterRouteExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        key_columns: Vec<usize>,
        channels: usize,
        target_bytes: usize,
    ) -> Result<Self> {
        if channels == 0 {
            return plan_err!("WriterRouteExec requires at least one channel");
        }
        if target_bytes == 0 {
            return plan_err!("WriterRouteExec requires positive target bytes");
        }
        let input_schema = input.schema();
        if let Some(index) = key_columns
            .iter()
            .find(|index| **index >= input_schema.fields().len())
        {
            return plan_err!("WriterRouteExec key column {index} is out of range");
        }
        if input_schema
            .column_with_name(WRITER_ROUTE_CHANNEL_COLUMN)
            .is_some()
        {
            return plan_err!(
                "WriterRouteExec input already has the column {WRITER_ROUTE_CHANNEL_COLUMN}"
            );
        }
        let mut fields = input_schema.fields().to_vec();
        fields.push(Arc::new(Field::new(
            WRITER_ROUTE_CHANNEL_COLUMN,
            DataType::UInt64,
            false,
        )));
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            input_schema.metadata().clone(),
        ));
        // The rows stay in their input partition, so the equal and constant columns of the
        // input still hold, but the rows lose their order.
        let mut eq_properties = EquivalenceProperties::new(schema);
        eq_properties.add_equivalence_group(input.equivalence_properties().eq_group().clone())?;
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        Ok(Self {
            input,
            key_columns,
            channels,
            target_bytes,
            max_held_bytes: MAX_HELD_BYTES,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    #[cfg(test)]
    fn with_max_held_bytes(mut self, bytes: usize) -> Self {
        self.max_held_bytes = bytes;
        self
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn key_columns(&self) -> &[usize] {
        &self.key_columns
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn target_bytes(&self) -> usize {
        self.target_bytes
    }
}

impl DisplayAs for WriterRouteExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "WriterRouteExec: key_columns={:?}, channels={}, target_bytes={}",
            self.key_columns, self.channels, self.target_bytes
        )
    }
}

impl ExecutionPlan for WriterRouteExec {
    fn name(&self) -> &'static str {
        "WriterRouteExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("WriterRouteExec requires one child");
        };
        let mut exec = Self::try_new(
            Arc::clone(input),
            self.key_columns.clone(),
            self.channels,
            self.target_bytes,
        )?;
        exec.max_held_bytes = self.max_held_bytes;
        Ok(Arc::new(exec))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input_partitions = self.input.output_partitioning().partition_count().max(1);
        let concurrent = context
            .session_config()
            .get_extension::<WorkerTaskSlots>()
            .map_or(input_partitions, |slots| {
                input_partitions.min(slots.slots().max(1))
            });
        let held_limit = {
            let limit = self
                .target_bytes
                .saturating_mul(HELD_TARGETS)
                .min(self.max_held_bytes);
            match context.memory_pool().memory_limit() {
                MemoryLimit::Finite(bytes) => limit.min(bytes / (HELD_POOL_DIVISOR * concurrent)),
                MemoryLimit::Infinite | MemoryLimit::Unknown => limit,
            }
        };
        let batch_size = context.session_config().batch_size().max(1);
        // The held rows and the keys stay within their limits, so the routing registers as a
        // consumer that does not spill, which leaves the shares of the sorts in a fair pool
        // unchanged.
        let reservation = MemoryConsumer::new(format!("WriterRouteExec[{partition}]"))
            .register(context.memory_pool());
        let input = self.input.execute(partition, context)?;
        let input_schema = self.input.schema();
        let converter = if self.key_columns.is_empty() {
            None
        } else {
            Some(RowConverter::new(
                self.key_columns
                    .iter()
                    .map(|index| SortField::new(input_schema.field(*index).data_type().clone()))
                    .collect(),
            )?)
        };
        let router = Router {
            schema: self.schema(),
            key_columns: self.key_columns.clone(),
            channels: self.channels as u64,
            partition: partition as u64,
            input_partitions: input_partitions as u64,
            target_bytes: self.target_bytes,
            keep_bytes: self.target_bytes.min(self.max_held_bytes),
            move_step: (self.target_bytes / MOVE_STEPS).max(1),
            held_limit,
            key_limit: held_limit / 2,
            batch_size,
            converter,
            index: HashMap::new(),
            keys: vec![],
            key_memory: 0,
            held: vec![],
            held_size: 0,
            reservation,
            kept_rows: MetricBuilder::new(&self.metrics).counter("kept_rows", partition),
            moved_rows: MetricBuilder::new(&self.metrics).counter("moved_rows", partition),
            value_bytes: MetricBuilder::new(&self.metrics).counter("value_bytes", partition),
        };
        let output = stream::try_unfold(Some((input, router)), route_next)
            .map_ok(|batches| stream::iter(batches.into_iter().map(Ok)))
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            output,
        )))
    }
}

/// Repartitions rows into `channels` partitions by the channel that [`WriterRouteExec`]
/// gives them: the small parts of a key meet in a few partitions, and larger parts stay in the
/// partition of their own input partition, or a partition that shares its channel.
///
/// In a local execution, a range repartitioning on the channel column moves the rows. A
/// distributed execution writes the channel column to a shuffle that routes each row by it.
/// The output partitions have no order.
#[derive(Debug, Clone)]
pub struct WriterRepartitionExec {
    input: Arc<dyn ExecutionPlan>,
    key_columns: Vec<usize>,
    channels: usize,
    target_bytes: usize,
    local: Arc<RepartitionExec>,
    properties: Arc<PlanProperties>,
}

impl WriterRepartitionExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        key_columns: Vec<usize>,
        channels: usize,
        target_bytes: usize,
    ) -> Result<Self> {
        let route = Arc::new(WriterRouteExec::try_new(
            Arc::clone(&input),
            key_columns.clone(),
            channels,
            target_bytes,
        )?);
        let channel = route.schema().fields().len() - 1;
        let Some(ordering) = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(
            Column::new(WRITER_ROUTE_CHANNEL_COLUMN, channel),
        ))]) else {
            return internal_err!("WriterRepartitionExec has no channel ordering");
        };
        // Channel `c` is at or after split point `c` and before split point `c + 1`.
        let split_points = (1..channels as u64)
            .map(|c| SplitPoint::new(vec![ScalarValue::UInt64(Some(c))]))
            .collect();
        let local = Arc::new(RepartitionExec::try_new(
            route,
            Partitioning::Range(RangePartitioning::try_new(ordering, split_points)?),
        )?);
        // The rows of the input partitions mix, so only the constants that hold across all
        // input partitions still hold, as in a repartitioning.
        let mut eq_properties = input.equivalence_properties().clone();
        eq_properties.clear_orderings();
        eq_properties.clear_per_partition_constants();
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(channels),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        Ok(Self {
            input,
            key_columns,
            channels,
            target_bytes,
            local,
            properties,
        })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn key_columns(&self) -> &[usize] {
        &self.key_columns
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn target_bytes(&self) -> usize {
        self.target_bytes
    }

    /// The input with its channel column, for a shuffle that routes rows by it.
    pub fn routed_input(&self, input: Arc<dyn ExecutionPlan>) -> Result<WriterRouteExec> {
        WriterRouteExec::try_new(
            input,
            self.key_columns.clone(),
            self.channels,
            self.target_bytes,
        )
    }
}

impl DisplayAs for WriterRepartitionExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "WriterRepartitionExec: key_columns={:?}, channels={}, target_bytes={}, \
             local=WriterRouteExec then RepartitionExec by channel",
            self.key_columns, self.channels, self.target_bytes
        )
    }
}

impl ExecutionPlan for WriterRepartitionExec {
    fn name(&self) -> &'static str {
        "WriterRepartitionExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    #[expect(deprecated)]
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _: datafusion::physical_plan::ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.with_new_children(children)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("WriterRepartitionExec requires one child");
        };
        Ok(Arc::new(Self::try_new(
            Arc::clone(input),
            self.key_columns.clone(),
            self.channels,
            self.target_bytes,
        )?))
    }

    /// The metrics of the routing and of the repartitioning in a local execution.
    fn metrics(&self) -> Option<MetricsSet> {
        let mut metrics = MetricsSet::new();
        let route = self.local.input().metrics();
        for set in [route, self.local.metrics()].into_iter().flatten() {
            for metric in set.iter() {
                metrics.push(Arc::clone(metric));
            }
        }
        Some(metrics)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let columns = (0..schema.fields().len()).collect::<Vec<_>>();
        let output_schema = Arc::clone(&schema);
        let output = self
            .local
            .execute(partition, context)?
            .and_then(move |batch| {
                let columns = columns
                    .iter()
                    .map(|index| Arc::clone(batch.column(*index)))
                    .collect();
                let batch = RecordBatch::try_new(Arc::clone(&output_schema), columns);
                async move { Ok(batch?) }
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
    }
}

type RouteState = (SendableRecordBatchStream, Router);

/// Routes the next input batch, or the held rows at the end of the input.
async fn route_next(
    state: Option<RouteState>,
) -> Result<Option<(Vec<RecordBatch>, Option<RouteState>)>> {
    let Some((mut input, mut router)) = state else {
        return Ok(None);
    };
    match input.next().await {
        Some(batch) => {
            let output = router.push(&batch?)?;
            Ok(Some((output, Some((input, router)))))
        }
        None => Ok(Some((router.finish()?, None))),
    }
}

/// How a task routes the rows of one key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// The rows wait in the task until the key keeps its channel or the input ends.
    Hold,
    /// The rows take the channel of the moving parts of the key until the key keeps its
    /// channel. The channel follows the bytes of the key so far, in steps of an eighth of the
    /// target.
    Move,
    /// The rows take the channel of the task.
    Keep,
}

/// One key of the input partition of a task.
struct Key {
    /// The channel given by the hash of the key.
    hash_channel: u64,
    /// The channel of the moving rows of the key in this task, once the key moves.
    channel: u64,
    route: Route,
    /// The bytes of the values of the rows of the key so far.
    bytes: usize,
    /// The bytes of the values of the held rows of the key.
    held_bytes: usize,
    held_rows: usize,
    /// The bytes of the values of the rows of the key in the batch being routed.
    batch_bytes: usize,
    in_batch: bool,
    /// The bytes of the key before its rows took the current channel.
    channel_start: usize,
}

impl Key {
    fn new(hash_channel: u64) -> Self {
        Self {
            hash_channel,
            channel: hash_channel,
            route: Route::Hold,
            bytes: 0,
            held_bytes: 0,
            held_rows: 0,
            batch_bytes: 0,
            in_batch: false,
            channel_start: 0,
        }
    }
}

/// Held rows, in runs of rows with one key.
struct Held {
    batch: RecordBatch,
    /// The index of the key and the number of rows of each run, in the order of the rows.
    runs: Vec<(u32, usize)>,
}

/// Consecutive rows of a batch with one key.
struct Run {
    rows: Range<usize>,
    /// The index of the key in the keys of the task, or [`UNTRACKED`].
    id: u32,
    /// The channel given by the hash of the key.
    hash_channel: u64,
}

struct Router {
    schema: SchemaRef,
    key_columns: Vec<usize>,
    channels: u64,
    /// The input partition of the task.
    partition: u64,
    input_partitions: u64,
    /// The bytes of the moving parts of a key that one channel receives.
    target_bytes: usize,
    /// The bytes of a key that the task keeps: the target bytes, and at most the most memory of
    /// held rows, so that a large key in a task stays in that task.
    keep_bytes: usize,
    /// The bytes of a moving key that the task sends on one channel before it changes the
    /// channel.
    move_step: usize,
    /// The most memory of held rows and tracked keys.
    held_limit: usize,
    /// The most memory of tracked keys, half of `held_limit`.
    key_limit: usize,
    /// The most rows of a batch of released or held rows.
    batch_size: usize,
    /// The converter of the key columns, or nothing without key columns.
    converter: Option<RowConverter>,
    /// The index in `keys` of each tracked key, by the row format of its key columns.
    index: HashMap<Box<[u8]>, u32>,
    keys: Vec<Key>,
    /// The memory of the tracked keys.
    key_memory: usize,
    held: Vec<Held>,
    /// The memory of the held rows.
    held_size: usize,
    reservation: MemoryReservation,
    kept_rows: Count,
    moved_rows: Count,
    /// The bytes of the values of the routed rows, as the bin size counts them.
    value_bytes: Count,
}

impl Router {
    fn own_channel(&self) -> u64 {
        self.partition % self.channels
    }

    /// Routes a batch. The rows of keys that have a channel leave in one batch, after the
    /// held rows of keys that reach the target in this batch.
    fn push(&mut self, batch: &RecordBatch) -> Result<Vec<RecordBatch>> {
        let mut output = vec![];
        if batch.num_rows() == 0 {
            return Ok(output);
        }
        let runs = self.key_runs(batch)?;
        let mut touched = vec![];
        let run_bytes = run_value_bytes(batch, &runs);
        self.value_bytes.add(run_bytes.iter().sum());
        for (run, bytes) in runs.iter().zip(run_bytes) {
            let Some(key) = self.keys.get_mut(run.id as usize) else {
                continue;
            };
            if !key.in_batch {
                key.in_batch = true;
                touched.push(run.id);
            }
            key.batch_bytes += bytes;
        }
        let mut release = false;
        for id in touched {
            let key = &mut self.keys[id as usize];
            key.in_batch = false;
            let bytes = std::mem::take(&mut key.batch_bytes);
            key.bytes += bytes;
            if key.route != Route::Keep && key.bytes >= self.keep_bytes {
                release |= key.held_rows > 0;
                key.route = Route::Keep;
            } else if key.route == Route::Hold {
                key.held_bytes += bytes;
            } else if key.route == Route::Move {
                let sent = key.bytes - bytes - key.channel_start;
                let channel = move_channel(
                    key,
                    self.partition,
                    self.input_partitions,
                    self.channels,
                    self.target_bytes,
                );
                if sent >= self.move_step && channel != key.channel {
                    key.channel = channel;
                    key.channel_start = key.bytes - bytes;
                }
            }
        }
        if release {
            self.release(&mut output)?;
        }
        let own_channel = self.own_channel();
        // The channel of each run, or nothing for a run that the task holds.
        let mut routes = Vec::with_capacity(runs.len());
        let (mut kept, mut moved, mut held) = (0, 0, 0);
        for run in &runs {
            let rows = run.rows.len();
            routes.push(match self.keys.get_mut(run.id as usize) {
                Some(key) => match key.route {
                    Route::Hold => {
                        key.held_rows += rows;
                        held += rows;
                        None
                    }
                    Route::Move => {
                        moved += rows;
                        Some(key.channel)
                    }
                    Route::Keep => {
                        kept += rows;
                        Some(own_channel)
                    }
                },
                None => {
                    moved += rows;
                    Some(run.hash_channel)
                }
            });
        }
        self.kept_rows.add(kept);
        self.moved_rows.add(moved);
        if held == 0 {
            let channels = runs
                .iter()
                .zip(&routes)
                .flat_map(|(run, channel)| run_repeat(run, channel.unwrap_or(own_channel)))
                .collect();
            output.push(with_channels(&self.schema, batch, channels)?);
        } else if held == batch.num_rows() {
            let held_runs = runs.iter().map(|run| (run.id, run.rows.len())).collect();
            self.hold(compact(batch.clone())?, held_runs)?;
        } else {
            let (mut decided, mut channels) = (vec![], vec![]);
            let (mut held_rows, mut held_runs) = (vec![], vec![]);
            for (run, route) in runs.iter().zip(&routes) {
                let rows = run.rows.start as u32..run.rows.end as u32;
                match route {
                    Some(channel) => {
                        decided.extend(rows);
                        channels.extend(run_repeat(run, *channel));
                    }
                    None => {
                        held_rows.extend(rows);
                        held_runs.push((run.id, run.rows.len()));
                    }
                }
            }
            if !decided.is_empty() {
                let rows = take_record_batch(batch, &UInt32Array::from(decided))?;
                output.push(with_channels(&self.schema, &rows, channels)?);
            }
            // The held rows are copied, so that they do not keep the buffers of other rows.
            let rows = take_record_batch(batch, &UInt32Array::from(held_rows))?;
            self.hold(compact(rows)?, held_runs)?;
        }
        self.limit_held(&mut output)?;
        Ok(output)
    }

    /// Adds held rows, with the index of the key and the number of rows of each run.
    fn hold(&mut self, batch: RecordBatch, runs: Vec<(u32, usize)>) -> Result<()> {
        self.held_size += batch.get_array_memory_size();
        self.held.push(Held { batch, runs });
        let (before, after) = merge_small_held(&mut self.held, self.batch_size)?;
        self.held_size = self.held_size - before + after;
        Ok(())
    }

    /// The runs of rows with one key in a batch. Only the first row of each run is converted
    /// and hashed.
    fn key_runs(&mut self, batch: &RecordBatch) -> Result<Vec<Run>> {
        let num_rows = batch.num_rows();
        let Some(converter) = &self.converter else {
            if self.keys.is_empty() {
                self.keys.push(Key::new(0));
            }
            return Ok(vec![Run {
                rows: 0..num_rows,
                id: 0,
                hash_channel: 0,
            }]);
        };
        let columns = self
            .key_columns
            .iter()
            .map(|index| Arc::clone(batch.column(*index)))
            .collect::<Vec<_>>();
        let ranges = partition(&columns)?.ranges();
        let firsts = if ranges.len() == num_rows {
            columns
        } else {
            let starts = UInt32Array::from_iter_values(ranges.iter().map(|r| r.start as u32));
            take_arrays(&columns, &starts, None)?
        };
        let rows = converter.convert_columns(&firsts)?;
        let mut hashes = vec![0; ranges.len()];
        create_hashes(
            &firsts,
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes,
        )?;
        let mut runs = Vec::with_capacity(ranges.len());
        for (index, (range, hash)) in ranges.into_iter().zip(hashes).enumerate() {
            let key = rows.row(index);
            let hash_channel = hash % self.channels;
            let id = match self.index.get(key.as_ref()) {
                Some(id) => *id,
                None => {
                    let memory = key.as_ref().len() + KEY_ENTRY_BYTES;
                    match u32::try_from(self.keys.len()) {
                        Ok(id) if id < UNTRACKED && self.key_memory + memory <= self.key_limit => {
                            self.key_memory += memory;
                            self.index.insert(key.as_ref().into(), id);
                            self.keys.push(Key::new(hash_channel));
                            id
                        }
                        _ => UNTRACKED,
                    }
                }
            };
            runs.push(Run {
                rows: range,
                id,
                hash_channel,
            });
        }
        Ok(runs)
    }

    /// Moves the rows of a key below the bytes that the task keeps.
    fn move_key(&mut self, id: usize) {
        let key = &mut self.keys[id];
        key.channel = move_channel(
            key,
            self.partition,
            self.input_partitions,
            self.channels,
            self.target_bytes,
        );
        key.route = Route::Move;
    }

    /// Moves the keys with the fewest held bytes until the held rows and the keys fit in the
    /// limit and in the memory pool.
    fn limit_held(&mut self, output: &mut Vec<RecordBatch>) -> Result<()> {
        loop {
            let budget = self.held_limit.saturating_sub(self.key_memory);
            if self.held_size <= budget
                && self
                    .reservation
                    .try_resize(self.held_size + self.key_memory)
                    .is_ok()
            {
                return Ok(());
            }
            let held = self
                .keys
                .iter()
                .enumerate()
                .filter(|(_, key)| key.route == Route::Hold && key.held_rows > 0)
                .map(|(id, key)| (key.held_bytes, id))
                .collect::<Vec<_>>();
            if held.is_empty() {
                self.reservation.resize(self.held_size + self.key_memory);
                return Ok(());
            }
            let held_bytes = held.iter().map(|(bytes, _)| *bytes).sum::<usize>();
            for id in keys_to_move(held, held_bytes.min(budget) / 2) {
                self.move_key(id);
            }
            self.release(output)?;
        }
    }

    /// Sends the held rows of the keys that have a channel, and keeps the other held rows.
    /// Only the held batches with rows that leave and rows that stay are copied.
    fn release(&mut self, output: &mut Vec<RecordBatch>) -> Result<()> {
        let own_channel = self.own_channel();
        let (mut kept, mut moved) = (0, 0);
        let mut held = Vec::with_capacity(self.held.len());
        for rows in std::mem::take(&mut self.held) {
            // The channel of each run, or nothing for a run that stays held.
            let mut routes = Vec::with_capacity(rows.runs.len());
            for (id, len) in &rows.runs {
                let key = &mut self.keys[*id as usize];
                let channel = match key.route {
                    Route::Hold => None,
                    Route::Move => {
                        moved += len;
                        Some(key.channel)
                    }
                    Route::Keep => {
                        kept += len;
                        Some(own_channel)
                    }
                };
                if channel.is_some() {
                    key.held_bytes = 0;
                    key.held_rows = 0;
                }
                routes.push(channel);
            }
            if routes.iter().all(Option::is_none) {
                held.push(rows);
                continue;
            }
            let (mut released, mut channels) = (vec![], vec![]);
            let (mut remaining, mut remaining_runs) = (vec![], vec![]);
            let mut start = 0;
            for ((id, len), route) in rows.runs.iter().zip(&routes) {
                let range = start..start + *len as u32;
                start = range.end;
                match route {
                    Some(channel) => {
                        released.extend(range);
                        channels.extend(std::iter::repeat_n(*channel, *len));
                    }
                    None => {
                        remaining.extend(range);
                        remaining_runs.push((*id, *len));
                    }
                }
            }
            if remaining.is_empty() {
                self.send(&rows.batch, channels, output)?;
                continue;
            }
            let batch = take_record_batch(&rows.batch, &UInt32Array::from(released))?;
            self.send(&batch, channels, output)?;
            let batch = take_record_batch(&rows.batch, &UInt32Array::from(remaining))?;
            held.push(Held {
                batch: compact(batch)?,
                runs: remaining_runs,
            });
        }
        self.held = held;
        self.held_size = self
            .held
            .iter()
            .map(|rows| rows.batch.get_array_memory_size())
            .sum();
        self.reservation.shrink(
            self.reservation
                .size()
                .saturating_sub(self.held_size + self.key_memory),
        );
        self.kept_rows.add(kept);
        self.moved_rows.add(moved);
        Ok(())
    }

    /// Sends rows with their channels, in batches of at most the batch size.
    fn send(
        &self,
        batch: &RecordBatch,
        channels: Vec<u64>,
        output: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        let batch = with_channels(&self.schema, batch, channels)?;
        let mut offset = 0;
        while offset < batch.num_rows() {
            let len = self.batch_size.min(batch.num_rows() - offset);
            output.push(batch.slice(offset, len));
            offset += len;
        }
        Ok(())
    }

    /// Sends the held rows at the end of the input. The keys below the bytes that the task keeps
    /// move.
    fn finish(&mut self) -> Result<Vec<RecordBatch>> {
        let mut output = vec![];
        for id in 0..self.keys.len() {
            if self.keys[id].route == Route::Hold {
                self.move_key(id);
            }
        }
        self.release(&mut output)?;
        self.reservation.free();
        Ok(output)
    }
}

/// The channel of the moving rows of a key in input partition `partition`. The input partitions
/// estimate the bytes of the key in all of them as their own bytes so far times the number of
/// input partitions, and spread the moving rows by input partition over one channel for each
/// `target_bytes` of that estimate, from the channel given by the hash of the key.
fn move_channel(
    key: &Key,
    partition: u64,
    input_partitions: u64,
    channels: u64,
    target_bytes: usize,
) -> u64 {
    let estimate = key.bytes.saturating_mul(input_partitions as usize);
    let spread = (estimate.div_ceil(target_bytes) as u64).clamp(1, channels);
    (key.hash_channel + partition % spread) % channels
}

/// Merges the held batches after the last one with at least `batch_size` rows once there are
/// [`SMALL_HELD_BATCHES`] of them. Returns the memory of the merged batches before and after.
fn merge_small_held(held: &mut Vec<Held>, batch_size: usize) -> Result<(usize, usize)> {
    let start = held
        .iter()
        .rposition(|rows| rows.batch.num_rows() >= batch_size)
        .map_or(0, |index| index + 1);
    if held.len() - start < SMALL_HELD_BATCHES {
        return Ok((0, 0));
    }
    let small = held.split_off(start);
    let before = small
        .iter()
        .map(|rows| rows.batch.get_array_memory_size())
        .sum();
    let batch = concat_batches(
        &small[0].batch.schema(),
        small.iter().map(|rows| &rows.batch),
    )?;
    let after = batch.get_array_memory_size();
    held.push(Held {
        batch,
        runs: small.into_iter().flat_map(|rows| rows.runs).collect(),
    });
    Ok((before, after))
}

/// The keys to move, from `(held bytes, key)` pairs: the keys with the fewest held bytes, until
/// the other keys hold at most `target` bytes, and at least one key.
fn keys_to_move(mut held: Vec<(usize, usize)>, target: usize) -> Vec<usize> {
    held.sort_unstable();
    let mut remaining = held.iter().map(|(bytes, _)| bytes).sum::<usize>();
    let mut keys = vec![];
    for (bytes, id) in held {
        if !keys.is_empty() && remaining <= target {
            break;
        }
        keys.push(id);
        remaining -= bytes;
    }
    keys
}

/// Copies the columns that keep the bytes of other rows, as the columns of a slice of a larger
/// batch and the views into a shared buffer do, so that held rows do not keep them.
fn compact(batch: RecordBatch) -> Result<RecordBatch> {
    let copy = batch
        .columns()
        .iter()
        .map(keeps_other_bytes)
        .collect::<Vec<_>>();
    if !copy.contains(&true) {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .zip(copy)
        .map(|(array, copy)| {
            if !copy {
                return Ok(Arc::clone(array));
            }
            Ok(match array.data_type() {
                DataType::Utf8View => Arc::new(array.as_string_view().gc()) as ArrayRef,
                DataType::BinaryView => Arc::new(array.as_binary_view().gc()) as ArrayRef,
                _ => {
                    let rows = UInt32Array::from_iter_values(0..array.len() as u32);
                    take(array.as_ref(), &rows, None)?
                }
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &options,
    )?)
}

/// Whether the buffers of a column are larger than the bytes of its rows by more than an
/// eighth and [`BUFFER_SLACK`].
fn keeps_other_bytes(array: &ArrayRef) -> bool {
    let rows = match array.data_type() {
        DataType::Utf8View => view_bytes(array.as_string_view().views(), array.nulls()),
        DataType::BinaryView => view_bytes(array.as_binary_view().views(), array.nulls()),
        _ => match array.to_data().get_slice_memory_size() {
            Ok(bytes) => bytes,
            Err(_) => return true,
        },
    };
    array.get_buffer_memory_size() > rows + rows / 8 + BUFFER_SLACK
}

/// The bytes of the views, of the values that the views do not inline, and of the nulls of a
/// view column.
fn view_bytes(views: &[u128], nulls: Option<&NullBuffer>) -> usize {
    let values = views
        .iter()
        .map(|view| *view as u32 as usize)
        .filter(|length| *length > INLINED_VIEW_BYTES)
        .sum::<usize>();
    size_of_val(views) + values + nulls.map_or(0, |nulls| nulls.len().div_ceil(8))
}

fn with_channels(
    schema: &SchemaRef,
    batch: &RecordBatch,
    channels: Vec<u64>,
) -> Result<RecordBatch> {
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(UInt64Array::from(channels)));
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

/// A value for each row of a run.
fn run_repeat<T: Copy>(run: &Run, value: T) -> impl Iterator<Item = T> {
    std::iter::repeat_n(value, run.rows.len())
}

/// The bytes of the values of the rows of each run of a batch. For fixed-width, string and
/// binary columns, a value counts its own bytes and not the buffers it shares with other rows.
/// Each row of a column of another type counts an equal share of the buffers of the column.
fn run_value_bytes(batch: &RecordBatch, runs: &[Run]) -> Vec<usize> {
    let mut sizes = vec![0; runs.len()];
    for array in batch.columns() {
        add_value_bytes(array, runs, &mut sizes);
    }
    sizes
}

fn add_value_bytes(array: &ArrayRef, runs: &[Run], sizes: &mut [usize]) {
    match array.data_type() {
        DataType::Boolean => add_each(runs, sizes, 1),
        DataType::Utf8 => add_offset_bytes(array.as_string::<i32>().value_offsets(), runs, sizes),
        DataType::LargeUtf8 => {
            add_offset_bytes(array.as_string::<i64>().value_offsets(), runs, sizes)
        }
        DataType::Binary => add_offset_bytes(array.as_binary::<i32>().value_offsets(), runs, sizes),
        DataType::LargeBinary => {
            add_offset_bytes(array.as_binary::<i64>().value_offsets(), runs, sizes)
        }
        DataType::Utf8View => add_view_lengths(array.as_string_view().views(), runs, sizes),
        DataType::BinaryView => add_view_lengths(array.as_binary_view().views(), runs, sizes),
        DataType::FixedSizeBinary(width) => {
            add_each(runs, sizes, usize::try_from(*width).unwrap_or(0))
        }
        data_type => match data_type.primitive_width() {
            Some(width) => add_each(runs, sizes, width),
            None => {
                let rows = array.len().max(1);
                let bytes = array.to_data().get_slice_memory_size().unwrap_or(8 * rows);
                add_each(runs, sizes, bytes.div_ceil(rows));
            }
        },
    }
}

/// Adds the same bytes for each row of each run.
fn add_each(runs: &[Run], sizes: &mut [usize], bytes: usize) {
    for (size, run) in sizes.iter_mut().zip(runs) {
        *size += bytes * run.rows.len();
    }
}

/// Adds the bytes of the values and of the offsets of each run.
fn add_offset_bytes<O: OffsetSizeTrait>(offsets: &[O], runs: &[Run], sizes: &mut [usize]) {
    for (size, run) in sizes.iter_mut().zip(runs) {
        let values = offsets[run.rows.end] - offsets[run.rows.start];
        *size += values.as_usize() + size_of::<O>() * run.rows.len();
    }
}

/// Adds the lengths of the values of each run, which are the low 32 bits of each view, and the
/// bytes of the offsets that the values have in a `Utf8` or `Binary` array, so that a view
/// column counts as many bytes as the same values in those types.
fn add_view_lengths(views: &[u128], runs: &[Run], sizes: &mut [usize]) {
    for (size, run) in sizes.iter_mut().zip(runs) {
        *size += views[run.rows.clone()]
            .iter()
            .map(|view| *view as u32 as usize)
            .sum::<usize>()
            + size_of::<i32>() * run.rows.len();
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::collections::HashSet;

    use datafusion::arrow::array::{Array, Int32Array, StringArray, StringViewArray};
    use datafusion::arrow::datatypes::{Int32Type, UInt64Type};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::common::collect;
    use datafusion::physical_plan::test::TestMemoryExec;
    use datafusion::prelude::SessionConfig;

    use super::*;

    fn input(partitions: Vec<Vec<RecordBatch>>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
        TestMemoryExec::try_new_exec(&partitions, schema, None).unwrap()
    }

    fn batch(schema: &SchemaRef, keys: &[&str], values: &[i32]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from(values.to_vec())),
                Arc::new(StringArray::from(keys.to_vec())),
            ],
        )
        .unwrap()
    }

    /// The channel of each row of one output partition, as `(key, value, channel)`.
    async fn route_with(
        exec: &WriterRouteExec,
        partition: usize,
        context: TaskContext,
    ) -> Vec<(String, i32, u64)> {
        let batches = collect(exec.execute(partition, Arc::new(context)).unwrap())
            .await
            .unwrap();
        let mut rows = vec![];
        for batch in batches {
            let values = batch.column(0).as_primitive::<Int32Type>();
            let keys = batch.column(1).as_string::<i32>();
            let channels = batch.column(2).as_primitive::<UInt64Type>();
            for i in 0..batch.num_rows() {
                rows.push((
                    keys.value(i).to_string(),
                    values.value(i),
                    channels.value(i),
                ));
            }
        }
        rows
    }

    async fn route(exec: &WriterRouteExec, partition: usize) -> Vec<(String, i32, u64)> {
        route_with(exec, partition, TaskContext::default()).await
    }

    /// The channels that the rows of a key take.
    fn channels_of(rows: &[(String, i32, u64)], key: &str) -> HashSet<u64> {
        rows.iter()
            .filter(|(k, _, _)| k == key)
            .map(|(_, _, c)| *c)
            .collect()
    }

    fn metric(exec: &WriterRouteExec, name: &str) -> usize {
        exec.metrics()
            .unwrap()
            .sum_by_name(name)
            .unwrap()
            .as_usize()
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int32, false),
            Field::new("k", DataType::Utf8, false),
        ]))
    }

    #[tokio::test]
    async fn test_small_parts_of_a_key_share_a_channel() -> Result<()> {
        let schema = schema();
        let partitions = vec![
            vec![batch(&schema, &["a", "b"], &[1, 2])],
            vec![batch(&schema, &["b", "a"], &[3, 4])],
            vec![batch(&schema, &["a"], &[5])],
        ];
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 3, 1024)?;
        let mut channel_of = std::collections::HashMap::new();
        for partition in 0..3 {
            for (key, _, channel) in route(&exec, partition).await {
                assert!(channel < 3);
                assert_eq!(*channel_of.entry(key).or_insert(channel), channel);
            }
        }
        assert_eq!(channel_of.len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn test_large_keys_keep_their_partition() -> Result<()> {
        let schema = schema();
        let values = (0..100).collect::<Vec<_>>();
        let keys = vec!["a"; 100];
        let partitions = vec![
            vec![batch(&schema, &keys, &values)],
            vec![batch(&schema, &keys, &values)],
        ];
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 2, 500)?;
        for partition in 0..2 {
            let rows = route(&exec, partition).await;
            assert_eq!(rows.len(), 100);
            assert!(
                rows.iter()
                    .all(|(_, _, channel)| *channel == partition as u64)
            );
        }
        assert_eq!(metric(&exec, "kept_rows"), 200);
        // Each row has a 4-byte value and a 1-byte key with its 4-byte offset.
        assert_eq!(metric(&exec, "value_bytes"), 200 * 9);
        Ok(())
    }

    #[tokio::test]
    async fn test_moving_parts_spread_over_channels() -> Result<()> {
        let schema = schema();
        let values = (0..10).collect::<Vec<_>>();
        let keys = vec!["a"; 10];
        // Each input partition has 90 bytes of the key, so the estimate is 360 bytes and the
        // moving parts take two channels.
        let partitions = (0..4)
            .map(|_| vec![batch(&schema, &keys, &values)])
            .collect();
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 4, 200)?;
        let mut channel_of = vec![];
        for partition in 0..4 {
            let channels = channels_of(&route(&exec, partition).await, "a");
            assert_eq!(channels.len(), 1);
            channel_of.extend(channels);
        }
        assert_eq!(channel_of[0], channel_of[2]);
        assert_eq!(channel_of[1], channel_of[3]);
        assert_ne!(channel_of[0], channel_of[1]);
        assert_eq!(metric(&exec, "moved_rows"), 40);
        Ok(())
    }

    #[tokio::test]
    async fn test_key_size_does_not_depend_on_batches() -> Result<()> {
        let schema = schema();
        let values = (0..40).collect::<Vec<_>>();
        let key = "a".repeat(100);
        let keys = vec![key.as_str(); 40];
        let whole = batch(&schema, &keys, &values);
        let split = (0..40)
            .step_by(7)
            .map(|start| {
                let end = 40.min(start + 7);
                batch(&schema, &keys[start..end], &values[start..end])
            })
            .collect::<Vec<_>>();
        // The key has 40 rows of 108 bytes.
        for bytes in [1000, 4319, 4320, 4321, 10_000] {
            let one = WriterRouteExec::try_new(
                input(vec![vec![whole.clone()]], Arc::clone(&schema)),
                vec![1],
                4,
                bytes,
            )?;
            let many = WriterRouteExec::try_new(
                input(vec![split.clone()], Arc::clone(&schema)),
                vec![1],
                4,
                bytes,
            )?;
            let mut one = route(&one, 0).await;
            let mut many = route(&many, 0).await;
            one.sort();
            many.sort();
            assert_eq!(one, many);
            let kept = one.iter().filter(|(_, _, channel)| *channel == 0).count();
            if bytes <= 4320 {
                assert_eq!(kept, 40, "target {bytes}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_interleaved_keys_take_one_channel() -> Result<()> {
        let schema = schema();
        let partitions = vec![vec![
            batch(&schema, &["a", "b", "a"], &[1, 2, 3]),
            batch(&schema, &["b", "a"], &[4, 5]),
        ]];
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 8, 1024)?;
        let rows = route(&exec, 0).await;
        assert_eq!(rows.len(), 5);
        assert_eq!(channels_of(&rows, "a").len(), 1);
        assert_eq!(channels_of(&rows, "b").len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_without_keys_small_partitions_go_to_channel_zero() -> Result<()> {
        let schema = schema();
        let partitions = vec![
            vec![batch(&schema, &["a"], &[1])],
            vec![batch(&schema, &["b"], &[2])],
        ];
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![], 2, 1024)?;
        for partition in 0..2 {
            assert!(
                route(&exec, partition)
                    .await
                    .iter()
                    .all(|(_, _, channel)| *channel == 0)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_untracked_keys_take_the_channel_of_their_hash() -> Result<()> {
        let schema = schema();
        let names = (0..10).map(|i| format!("k{i}")).collect::<Vec<_>>();
        let keys = names.iter().map(String::as_str).collect::<Vec<_>>();
        let values = (0..10).collect::<Vec<_>>();
        let partitions = vec![vec![batch(&schema, &keys, &values)]];
        // The keys may take 200 bytes, which is less than the memory of ten keys.
        let untracked = WriterRouteExec::try_new(
            input(partitions.clone(), Arc::clone(&schema)),
            vec![1],
            8,
            200,
        )?;
        let tracked =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 8, 1 << 20)?;
        let untracked_rows = route(&untracked, 0).await;
        let tracked_rows = route(&tracked, 0).await;
        assert_eq!(untracked_rows.len(), 10);
        assert_eq!(metric(&untracked, "kept_rows"), 0);
        assert_eq!(metric(&untracked, "moved_rows"), 10);
        for key in &keys {
            assert_eq!(
                channels_of(&untracked_rows, key),
                channels_of(&tracked_rows, key)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_moving_parts_spread_as_the_key_grows() -> Result<()> {
        let schema = schema();
        let keys = vec!["a"; 100];
        // Each batch has 900 bytes of the key, which the held limit of 400 bytes cannot hold, so
        // the key moves in the first batch with an estimate of 3600 bytes, below one target.
        // Each later batch adds 3600 bytes to the estimate.
        let partitions = (0..4)
            .map(|_| {
                (0..4)
                    .map(|b| {
                        batch(
                            &schema,
                            &keys,
                            &(b * 100..b * 100 + 100).collect::<Vec<_>>(),
                        )
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        let plan = input(partitions, Arc::clone(&schema));
        let exec = WriterRouteExec::try_new(plan, vec![1], 8, 4000)?;
        let context = || {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(400 * HELD_POOL_DIVISOR * 4, 1.0)
                .build_arc()
                .unwrap();
            TaskContext::default().with_runtime(runtime)
        };
        let first = route_with(&exec, 0, context()).await;
        let hash = *channels_of(&first, "a").iter().next().unwrap();
        assert_eq!(channels_of(&first, "a").len(), 1);
        // The batches of input partition 3 take the channels at offsets 0, 1, 0 and 3.
        let last = route_with(&exec, 3, context()).await;
        let channel_of_batch = |index: i32| {
            last.iter()
                .filter(|(_, value, _)| value / 100 == index)
                .map(|(_, _, channel)| (channel + 8 - hash) % 8)
                .collect::<HashSet<_>>()
        };
        assert_eq!(
            (0..4).map(channel_of_batch).collect::<Vec<_>>(),
            vec![
                HashSet::from([0]),
                HashSet::from([1]),
                HashSet::from([0]),
                HashSet::from([3])
            ]
        );
        assert_eq!(metric(&exec, "kept_rows"), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_moving_key_of_one_partition_keeps_its_channel_for_a_step() -> Result<()> {
        let schema = schema();
        let keys = vec!["a"; 100];
        // Only input partition 15 of 16 has the key, in batches of 900 bytes. The held limit of
        // 400 bytes moves the key in the first batch. Each batch adds 14,400 bytes to the
        // estimate, so the spread grows with each batch, but the channel changes only once the
        // task has sent 2000 bytes, an eighth of the target, on the current channel.
        let mut partitions = vec![vec![]; 15];
        partitions.push(
            (0..4)
                .map(|b| {
                    batch(
                        &schema,
                        &keys,
                        &(b * 100..b * 100 + 100).collect::<Vec<_>>(),
                    )
                })
                .collect(),
        );
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 16, 16_000)?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(400 * HELD_POOL_DIVISOR * 16, 1.0)
            .build_arc()?;
        let rows = route_with(&exec, 15, TaskContext::default().with_runtime(runtime)).await;
        let hash = rows[0].2;
        let offset_of_batch = |index: i32| {
            rows.iter()
                .filter(|(_, value, _)| value / 100 == index)
                .map(|(_, _, channel)| (channel + 16 - hash) % 16)
                .collect::<HashSet<_>>()
        };
        // The fourth batch follows 2700 bytes on the first channel and takes a spread of 4.
        assert_eq!(
            (0..4).map(offset_of_batch).collect::<Vec<_>>(),
            vec![
                HashSet::from([0]),
                HashSet::from([0]),
                HashSet::from([0]),
                HashSet::from([3])
            ]
        );
        Ok(())
    }

    #[test]
    fn test_small_held_batches_merge() -> Result<()> {
        let schema = schema();
        let mut held = vec![];
        let mut size = 0;
        for value in 0..40 {
            let rows = batch(&schema, &["a"], &[value]);
            size += rows.get_array_memory_size();
            held.push(Held {
                batch: rows,
                runs: vec![(value as u32, 1)],
            });
            let (before, after) = merge_small_held(&mut held, 32)?;
            size = size - before + after;
        }
        // The first 16 batches merge, then the merged batch and 15 more merge.
        assert_eq!(
            held.iter()
                .map(|rows| rows.batch.num_rows())
                .collect::<Vec<_>>(),
            vec![31, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!(
            size,
            held.iter()
                .map(|rows| rows.batch.get_array_memory_size())
                .sum::<usize>()
        );
        let keys = held
            .iter()
            .flat_map(|rows| rows.runs.iter().map(|(id, _)| *id).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(keys, (0..40).collect::<Vec<_>>());
        let values = held
            .iter()
            .flat_map(|rows| {
                rows.batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(values, (0..40).collect::<Vec<_>>());
        Ok(())
    }

    #[tokio::test]
    async fn test_view_null_and_two_column_keys() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int32, false),
            Field::new("k", DataType::Utf8View, true),
            Field::new("n", DataType::Int32, true),
        ]));
        let rows = |keys: Vec<Option<&str>>, numbers: Vec<Option<i32>>| {
            let values = (0..keys.len() as i32).collect::<Vec<_>>();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(values)),
                    Arc::new(StringViewArray::from(keys)),
                    Arc::new(Int32Array::from(numbers)),
                ],
            )
            .unwrap()
        };
        let long = "a key that is longer than twelve bytes";
        let first = rows(
            vec![Some("x"), None, Some(long), None, Some(long), Some("x")],
            vec![Some(1), Some(1), None, None, None, Some(2)],
        );
        let second = rows(
            vec![Some(long), None, Some("x"), None],
            vec![None, None, Some(1), Some(1)],
        );
        // Sliced batches share their buffers with rows outside the slice.
        let partitions = vec![vec![first.slice(1, 5)], vec![second.slice(0, 4)]];
        let exec = WriterRouteExec::try_new(input(partitions, schema), vec![1, 2], 4, 1 << 20)?;
        let mut channel_of = std::collections::HashMap::new();
        let mut count = 0;
        for partition in 0..2 {
            let batches =
                collect(exec.execute(partition, Arc::new(TaskContext::default()))?).await?;
            for batch in batches {
                let keys = batch.column(1).as_string_view();
                let numbers = batch.column(2).as_primitive::<Int32Type>();
                let channels = batch.column(3).as_primitive::<UInt64Type>();
                for i in 0..batch.num_rows() {
                    let key = (
                        keys.is_valid(i).then(|| keys.value(i).to_string()),
                        numbers.is_valid(i).then(|| numbers.value(i)),
                    );
                    let channel = channels.value(i);
                    assert_eq!(*channel_of.entry(key).or_insert(channel), channel);
                    count += 1;
                }
            }
        }
        assert_eq!(count, 9);
        // (null, 1), (long, null), (null, null), (x, 2) and (x, 1).
        assert_eq!(channel_of.len(), 5);
        Ok(())
    }

    #[tokio::test]
    async fn test_repartition_moves_small_parts_and_keeps_large_parts() -> Result<()> {
        let schema = schema();
        let large_values = (0..200).collect::<Vec<_>>();
        let large_keys = vec!["big"; 200];
        let partitions = vec![
            vec![
                batch(&schema, &large_keys, &large_values),
                batch(&schema, &["c"], &[1]),
                batch(&schema, &large_keys, &large_values),
            ],
            vec![batch(&schema, &["c", "d"], &[2, 3])],
            vec![batch(&schema, &["c"], &[4])],
        ];
        let exec = WriterRepartitionExec::try_new(
            input(partitions, Arc::clone(&schema)),
            vec![1],
            3,
            2000,
        )?;
        assert_eq!(exec.schema(), schema);
        assert!(exec.properties().output_ordering().is_none());
        let mut rows = 0;
        let mut partitions_of = std::collections::HashMap::<String, Vec<usize>>::new();
        for partition in 0..3 {
            let batches =
                collect(exec.execute(partition, Arc::new(TaskContext::default()))?).await?;
            for batch in batches {
                assert_eq!(batch.schema(), schema);
                rows += batch.num_rows();
                let keys = batch.column(1).as_string::<i32>();
                for i in 0..batch.num_rows() {
                    partitions_of
                        .entry(keys.value(i).to_string())
                        .or_default()
                        .push(partition);
                }
            }
        }
        assert_eq!(rows, 404);
        // The large key stays in the partition of its input partition.
        assert!(partitions_of["big"].iter().all(|p| *p == 0));
        // The small parts of `c` from three input partitions meet in one partition.
        let c = &partitions_of["c"];
        assert_eq!(c.len(), 3);
        assert!(c.iter().all(|p| *p == c[0]));
        Ok(())
    }

    #[tokio::test]
    async fn test_repartition_into_one_channel() -> Result<()> {
        let schema = schema();
        let partitions = vec![
            vec![batch(&schema, &["a", "b"], &[1, 2])],
            vec![batch(&schema, &["a"], &[3])],
        ];
        let exec =
            WriterRepartitionExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 1, 1)?;
        assert_eq!(exec.properties().partitioning.partition_count(), 1);
        let batches = collect(exec.execute(0, Arc::new(TaskContext::default()))?).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
        Ok(())
    }

    #[test]
    fn test_compact_copies_only_columns_that_keep_other_rows() -> Result<()> {
        let values = (0..10_000).collect::<Vec<_>>();
        let long = (0..10_000)
            .map(|i| format!("value-of-row-{i:08}"))
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int32, false),
            Field::new("s", DataType::Utf8View, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(values)),
                Arc::new(StringViewArray::from_iter_values(long.iter())),
            ],
        )?;
        // A batch with its own buffers is held as it is.
        let whole = compact(batch.clone())?;
        for (before, after) in batch.columns().iter().zip(whole.columns()) {
            assert!(Arc::ptr_eq(before, after));
        }
        // A slice keeps the buffers of the other rows, so both columns are copied.
        let slice = batch.slice(100, 10);
        let copied = compact(slice.clone())?;
        assert_eq!(copied, slice);
        assert!(copied.get_array_memory_size() * 10 < slice.get_array_memory_size());
        assert!(!copied.columns().iter().any(keeps_other_bytes));
        Ok(())
    }

    #[test]
    fn test_constant_keys_stay_constant() -> Result<()> {
        use datafusion::arrow::compute::SortOptions;
        use datafusion::physical_expr::expressions::lit;
        use datafusion::physical_plan::projection::ProjectionExec;

        let schema = schema();
        let partitions = vec![
            vec![batch(&schema, &["a"], &[1])],
            vec![batch(&schema, &["b"], &[2])],
        ];
        // `v` is a column of the input and `k` is a literal of every input partition.
        let projection: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                (
                    Arc::new(Column::new("v", 0)) as Arc<dyn PhysicalExpr>,
                    "v".to_string(),
                ),
                (lit("x"), "k".to_string()),
            ],
            input(partitions, Arc::clone(&schema)),
        )?);
        let k: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 1));
        let v: Arc<dyn PhysicalExpr> = Arc::new(Column::new("v", 0));
        let ordering = [PhysicalSortExpr::new(
            Arc::clone(&k),
            SortOptions {
                descending: false,
                nulls_first: false,
            },
        )];
        let route = WriterRouteExec::try_new(Arc::clone(&projection), vec![1], 4, 1)?;
        let repartition = WriterRepartitionExec::try_new(projection, vec![1], 4, 1)?;
        for properties in [
            &route.properties().eq_properties,
            &repartition.properties().eq_properties,
        ] {
            assert!(properties.is_expr_constant(&k).is_some());
            assert!(properties.is_expr_constant(&v).is_none());
            // A sort by the key adds nothing, so the optimizer can remove it.
            assert!(properties.ordering_satisfy(ordering.clone())?);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_held_rows_leave_in_batches_of_the_batch_size() -> Result<()> {
        let schema = schema();
        let names = (0..50).map(|i| format!("k{i:02}")).collect::<Vec<_>>();
        let keys = names.iter().map(String::as_str).collect::<Vec<_>>();
        let values = (0..50).collect::<Vec<_>>();
        let partitions = vec![vec![batch(&schema, &keys, &values)]];
        let exec =
            WriterRouteExec::try_new(input(partitions, Arc::clone(&schema)), vec![1], 4, 1 << 20)?;
        let context =
            TaskContext::default().with_session_config(SessionConfig::new().with_batch_size(16));
        let batches = collect(exec.execute(0, Arc::new(context))?).await?;
        // Every key is below the target, so all rows wait for the end of the input.
        assert_eq!(
            batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
            vec![16, 16, 16, 2]
        );
        assert_eq!(metric(&exec, "moved_rows"), 50);
        assert_eq!(metric(&exec, "kept_rows"), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_memory_limit_moves_held_keys() -> Result<()> {
        let schema = schema();
        let a = "a".repeat(50);
        let b = "b".repeat(50);
        let mut first = vec![b.as_str()];
        first.extend(vec![a.as_str(); 100]);
        let partitions = vec![vec![
            batch(&schema, &first, &(0..101).collect::<Vec<_>>()),
            batch(
                &schema,
                &vec![a.as_str(); 200],
                &(101..301).collect::<Vec<_>>(),
            ),
        ]];
        let plan = input(partitions, Arc::clone(&schema));
        // Each row has 58 bytes, so `a` reaches the target in the second batch. A pool of 8000
        // bytes holds fewer rows than the first batch, and a pool of 1 byte tracks no keys.
        for (limit, kept) in [(None, 300), (Some(8000), 200), (Some(1), 0)] {
            let exec = WriterRouteExec::try_new(Arc::clone(&plan), vec![1], 2, 10_000)?;
            let mut context = TaskContext::default();
            if let Some(limit) = limit {
                let runtime = RuntimeEnvBuilder::new()
                    .with_memory_limit(limit, 1.0)
                    .build_arc()?;
                context = context.with_runtime(runtime);
            }
            let rows = route_with(&exec, 0, context).await;
            assert_eq!(rows.len(), 301);
            assert_eq!(metric(&exec, "kept_rows"), kept, "limit {limit:?}");
            assert_eq!(metric(&exec, "moved_rows"), 301 - kept, "limit {limit:?}");
            assert_eq!(channels_of(&rows, &b).len(), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_memory_share_follows_the_task_slots_of_a_worker() -> Result<()> {
        let schema = schema();
        let a = "a".repeat(50);
        let mut partitions = vec![vec![]; 3];
        partitions.insert(
            0,
            vec![
                batch(
                    &schema,
                    &vec![a.as_str(); 100],
                    &(0..100).collect::<Vec<_>>(),
                ),
                batch(
                    &schema,
                    &vec![a.as_str(); 200],
                    &(100..300).collect::<Vec<_>>(),
                ),
            ],
        );
        let plan = input(partitions, Arc::clone(&schema));
        // A pool of 32,000 bytes gives each of four partitions 2000 bytes, less than the first
        // batch, but a worker with one task slot gives its task 8000 bytes, which holds the
        // batch until the key reaches the target in the second batch.
        for (slots, kept) in [(None, 200), (Some(4), 200), (Some(1), 300)] {
            let exec = WriterRouteExec::try_new(Arc::clone(&plan), vec![1], 4, 10_000)?;
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(32_000, 1.0)
                .build_arc()?;
            let mut config = SessionConfig::new();
            if let Some(slots) = slots {
                config = config.with_extension(Arc::new(WorkerTaskSlots::new(slots)));
            }
            let context = TaskContext::default()
                .with_session_config(config)
                .with_runtime(runtime);
            let rows = route_with(&exec, 0, context).await;
            assert_eq!(rows.len(), 300);
            assert_eq!(metric(&exec, "kept_rows"), kept, "slots {slots:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_large_key_keeps_its_channel_at_the_held_limit() -> Result<()> {
        let schema = schema();
        let keys = vec!["a"; 100];
        // Each batch of each input partition has 900 bytes of the one key of rows without key
        // columns, which has the channel 0 as the channel of its hash.
        let partitions = (0..4)
            .map(|_| {
                (0..4)
                    .map(|b| {
                        batch(
                            &schema,
                            &keys,
                            &(b * 100..b * 100 + 100).collect::<Vec<_>>(),
                        )
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        let plan = input(partitions, Arc::clone(&schema));
        let channels_of_batches = |rows: &[(String, i32, u64)]| {
            (0..4)
                .map(|index| {
                    rows.iter()
                        .filter(|(_, value, _)| value / 100 == index)
                        .map(|(_, _, channel)| *channel)
                        .collect::<HashSet<_>>()
                })
                .collect::<Vec<_>>()
        };
        let small_pool = || {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(400 * HELD_POOL_DIVISOR * 4, 1.0)
                .build_arc()
                .unwrap();
            TaskContext::default().with_runtime(runtime)
        };
        // The target is above the held limit, so the task holds the first batch and keeps the
        // key once it reaches the held limit in the second batch.
        let exec = WriterRouteExec::try_new(Arc::clone(&plan), vec![], 8, 100_000)?
            .with_max_held_bytes(1800);
        let rows = route(&exec, 3).await;
        assert_eq!(channels_of_batches(&rows), vec![HashSet::from([3]); 4]);
        // A pool that holds less than a batch moves the key in the first batch, and the key keeps
        // its channel once it reaches the held limit in the third batch.
        let exec = WriterRouteExec::try_new(Arc::clone(&plan), vec![], 8, 100_000)?
            .with_max_held_bytes(2000);
        let rows = route_with(&exec, 3, small_pool()).await;
        assert_eq!(
            channels_of_batches(&rows),
            vec![
                HashSet::from([0]),
                HashSet::from([0]),
                HashSet::from([3]),
                HashSet::from([3])
            ]
        );
        // With the default held limit, the key stays below the target and every batch moves.
        let exec = WriterRouteExec::try_new(plan, vec![], 8, 100_000)?;
        let rows = route_with(&exec, 3, small_pool()).await;
        assert_eq!(channels_of_batches(&rows), vec![HashSet::from([0]); 4]);
        Ok(())
    }

    #[test]
    fn test_keys_to_move_start_with_the_fewest_held_bytes() {
        let held = vec![(58, 0), (580, 1), (5, 2)];
        assert_eq!(keys_to_move(held.clone(), 600), vec![2, 0]);
        assert_eq!(keys_to_move(held.clone(), 10_000), vec![2]);
        assert_eq!(keys_to_move(held, 0), vec![2, 0, 1]);
    }

    #[test]
    fn test_rejects_bad_arguments() {
        let schema = schema();
        let plan = input(vec![vec![]], Arc::clone(&schema));
        assert!(WriterRouteExec::try_new(Arc::clone(&plan), vec![1], 0, 1).is_err());
        assert!(WriterRouteExec::try_new(Arc::clone(&plan), vec![1], 1, 0).is_err());
        assert!(WriterRouteExec::try_new(Arc::clone(&plan), vec![2], 1, 1).is_err());
        let routed = Arc::new(WriterRouteExec::try_new(plan, vec![1], 1, 1).unwrap());
        assert!(WriterRouteExec::try_new(routed, vec![1], 1, 1).is_err());
    }
}
