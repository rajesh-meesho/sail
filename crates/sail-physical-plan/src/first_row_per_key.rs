// SPDX-License-Identifier: Apache-2.0

//! [`FirstRowPerKeyExec`] keeps the first row of each key by an ordering, which is
//! `ROW_NUMBER() OVER (PARTITION BY keys ORDER BY order) = 1`.

use std::fmt::Formatter;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, RecordBatch, RecordBatchOptions, UInt32Array,
    UInt64Array,
};
use datafusion::arrow::compute::{cast, interleave_record_batch, take_arrays, take_record_batch};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::arrow::row::{RowConverter, Rows, SortField};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::EmitTo;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::aggregates::group_values::{GroupValues, new_group_values};
use datafusion::physical_plan::aggregates::order::GroupClustering;
use datafusion::physical_plan::execution_plan::{CardinalityEffect, EmissionType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, RecordOutput,
    SpillMetrics,
};
use datafusion::physical_plan::sorts::streaming_merge::{SortedSpillFile, StreamingMergeBuilder};
use datafusion::physical_plan::spill::{SpillManager, get_record_batch_memory_size};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, ReplaceChildrenOptions,
};
use datafusion_common::{Result, internal_datafusion_err, plan_err};
use futures::{Stream, StreamExt};
use sail_common_datafusion::utils::items::ItemTaker;

/// Where the operator runs relative to the repartitioning on the keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstRowMode {
    /// Before the repartitioning. It keeps the first row of each key among the rows it
    /// holds, outputs them and starts again when they reach [`PARTIAL_MAX_BYTES`] (less
    /// with a bounded memory pool) or do not fit in memory, and passes the rest of its
    /// input through once the keys turn out to be mostly distinct. The rows it outputs
    /// still need the final operator.
    Partial,
    /// After the repartitioning, where all rows of a key are in one input partition.
    Final,
}

/// The memory of rows the partial operator holds before it outputs them.
pub const PARTIAL_MAX_BYTES: usize = 64 * 1024 * 1024;

/// With a bounded memory pool, the partial operators of `target_partitions` partitions
/// together hold at most this fraction of it.
const PARTIAL_POOL_DIVISOR: usize = 4;

/// The bounds of the memory of each batch the final operator writes to disk. Merging the
/// files needs memory for a few batches of every file it reads at once.
const MIN_SPILL_BATCH_BYTES: usize = 64 * 1024;
const MAX_SPILL_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// The number of batches the rows written to disk at once are cut into, within the batch
/// bounds above, so that one merge pass reads several files in the memory they were held
/// in.
const SPILL_BATCHES_PER_FILE: usize = 16;

/// The least memory per column of each batch written to disk, within the batch bounds
/// above. The spill writer makes a write for each buffer of each column of a batch.
const SPILL_BATCH_BYTES_PER_COLUMN: usize = 32 * 1024;

/// The least memory of rows the final operator writes to disk when it runs out of memory.
/// With less held, it fails, so that memory taken by other operators does not turn into
/// many small files.
pub const MIN_SPILL_BYTES: usize = 16 * MIN_SPILL_BATCH_BYTES;

/// Keeps the first row of each distinct value of `keys` by `order`. Of rows that are equal
/// by `order`, the one read first is kept.
///
/// The final operator outputs the kept rows when its input ends, in no particular order.
/// When they do not fit in memory, it writes them to disk sorted by key and starts again,
/// and at the end merges what it wrote. With a row number field it appends that column,
/// holding 1 for every row.
#[derive(Debug, Clone)]
pub struct FirstRowPerKeyExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    order: LexOrdering,
    mode: FirstRowMode,
    row_number_field: Option<FieldRef>,
    partial_max_bytes: usize,
    min_spill_bytes: usize,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl FirstRowPerKeyExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        keys: Vec<Arc<dyn PhysicalExpr>>,
        order: LexOrdering,
        mode: FirstRowMode,
        row_number_field: Option<FieldRef>,
    ) -> Result<Self> {
        if keys.is_empty() {
            return plan_err!("FirstRowPerKeyExec requires at least one key");
        }
        if mode == FirstRowMode::Partial && row_number_field.is_some() {
            return plan_err!("FirstRowPerKeyExec in partial mode cannot add a row number");
        }
        if let Some(field) = &row_number_field
            && !field.data_type().is_integer()
        {
            return plan_err!(
                "FirstRowPerKeyExec cannot output a row number of type {}",
                field.data_type()
            );
        }
        let input_schema = input.schema();
        let key_fields = keys
            .iter()
            .map(|key| Ok(SortField::new(key.data_type(&input_schema)?)))
            .collect::<Result<Vec<_>>>()?;
        if !RowConverter::supports_fields(&key_fields)
            || !RowConverter::supports_fields(&order_fields(&order, &input_schema)?)
        {
            return plan_err!("FirstRowPerKeyExec does not support the key or order types");
        }
        let schema = match &row_number_field {
            Some(field) => {
                let mut fields = input_schema.fields().to_vec();
                fields.push(Arc::clone(field));
                Arc::new(Schema::new_with_metadata(
                    fields,
                    input_schema.metadata().clone(),
                ))
            }
            None => input_schema,
        };
        let partitioning = match input.output_partitioning() {
            Partitioning::Hash(exprs, n) => Partitioning::Hash(exprs.clone(), *n),
            other => Partitioning::UnknownPartitioning(other.partition_count()),
        };
        let emission_type = match mode {
            FirstRowMode::Partial => EmissionType::Both,
            FirstRowMode::Final => EmissionType::Final,
        };
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            partitioning,
            emission_type,
            input.boundedness(),
        ));
        Ok(Self {
            input,
            keys,
            order,
            mode,
            row_number_field,
            partial_max_bytes: PARTIAL_MAX_BYTES,
            min_spill_bytes: MIN_SPILL_BYTES,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    #[cfg(test)]
    fn with_partial_max_bytes(mut self, bytes: usize) -> Self {
        self.partial_max_bytes = bytes;
        self
    }

    #[cfg(test)]
    fn with_min_spill_bytes(mut self, bytes: usize) -> Self {
        self.min_spill_bytes = bytes;
        self
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn keys(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.keys
    }

    pub fn order(&self) -> &LexOrdering {
        &self.order
    }

    pub fn mode(&self) -> FirstRowMode {
        self.mode
    }

    pub fn row_number_field(&self) -> Option<&FieldRef> {
        self.row_number_field.as_ref()
    }
}

impl DisplayAs for FirstRowPerKeyExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        let keys = self
            .keys
            .iter()
            .map(|k| k.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "FirstRowPerKeyExec: mode={:?}, keys=[{keys}], order=[{}]",
            self.mode, self.order
        )?;
        if let Some(field) = &self.row_number_field {
            write!(f, ", row_number={}", field.name())?;
        }
        Ok(())
    }
}

impl ExecutionPlan for FirstRowPerKeyExec {
    fn name(&self) -> &'static str {
        "FirstRowPerKeyExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        match self.mode {
            FirstRowMode::Partial => vec![Distribution::UnspecifiedDistribution],
            FirstRowMode::Final => vec![Distribution::KeyPartitioned(self.keys.clone())],
        }
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![self.mode == FirstRowMode::Final]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for expr in self
            .keys
            .iter()
            .chain(self.order.iter().map(|sort| &sort.expr))
        {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input = children
            .one()
            .map_err(|_| internal_datafusion_err!("FirstRowPerKeyExec should have one child"))?;
        match options.children_properties {
            ChildrenPropertiesMode::Keep => Ok(Arc::new(Self {
                input,
                metrics: ExecutionPlanMetricsSet::new(),
                ..self.as_ref().clone()
            })),
            ChildrenPropertiesMode::Recompute => Ok(Arc::new(Self {
                partial_max_bytes: self.partial_max_bytes,
                min_spill_bytes: self.min_spill_bytes,
                ..Self::try_new(
                    input,
                    self.keys.clone(),
                    self.order.clone(),
                    self.mode,
                    self.row_number_field.clone(),
                )?
            })),
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::LowerEqual
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, Arc::clone(&context))?;
        let can_spill = self.mode == FirstRowMode::Final
            && context.runtime_env().disk_manager.tmp_files_enabled();
        let reservation = MemoryConsumer::new(format!("FirstRowPerKeyExec[{partition}]"))
            .with_can_spill(can_spill)
            .register(context.memory_pool());
        let options = context.session_config().options();
        let partial = match self.mode {
            FirstRowMode::Partial => Some(PartialLimits {
                probe_rows: options
                    .execution
                    .skip_partial_aggregation_probe_rows_threshold,
                probe_ratio: options
                    .execution
                    .skip_partial_aggregation_probe_ratio_threshold,
                max_bytes: match context.memory_pool().memory_limit() {
                    MemoryLimit::Finite(limit) => self.partial_max_bytes.min(
                        limit / (PARTIAL_POOL_DIVISOR * options.execution.target_partitions.max(1)),
                    ),
                    MemoryLimit::Infinite | MemoryLimit::Unknown => self.partial_max_bytes,
                },
            }),
            FirstRowMode::Final => None,
        };
        let input_schema = self.input.schema();
        let state = FirstRows::try_new(
            self.keys.clone(),
            &self.order,
            &input_schema,
            reservation,
            can_spill,
        )?;
        Ok(Box::pin(FirstRowStream {
            schema: self.schema(),
            run_schema: run_schema(&input_schema),
            input_schema,
            input,
            state,
            context: Arc::clone(&context),
            metrics: self.metrics.clone(),
            partition,
            min_spill_bytes: self.min_spill_bytes,
            runs: None,
            merged: None,
            last_key: None,
            phase: Phase::Reading,
            partial,
            input_rows: 0,
            earlier_keys: 0,
            probed: false,
            batch_size: context.session_config().batch_size(),
            baseline: BaselineMetrics::new(&self.metrics, partition),
            passed_through_rows: MetricBuilder::new(&self.metrics)
                .counter("passed_through_rows", partition),
            spilled_runs: MetricBuilder::new(&self.metrics).counter("spilled_runs", partition),
        }))
    }
}

/// When the partial operator outputs the rows it holds.
#[derive(Debug, Clone, Copy)]
struct PartialLimits {
    /// After this many input rows, the keys seen are compared with the rows read.
    probe_rows: usize,
    /// The ratio of keys to rows at or above which the rest of the input passes through.
    probe_ratio: f64,
    /// The memory at which the held rows are output and holding starts again.
    max_bytes: usize,
}

/// The row a key keeps: a slot of stored rows and a row in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowRef {
    slot: u32,
    row: u32,
}

/// A key whose first row is in the batch being read, at this row.
const CURRENT: u32 = u32::MAX;

/// Rows stored from one input batch, with their encoded order values. A batch in which
/// most rows are the first row of their key is stored whole, so some of its rows may not
/// be kept.
struct Slot {
    batch: RecordBatch,
    order: Rows,
    /// The rows of the slot that are the first row of their key.
    live: usize,
    /// The memory the slot holds.
    size: usize,
}

impl Slot {
    fn new(batch: RecordBatch, order: Rows, live: usize) -> Result<Self> {
        let (batch, size) = compacted(batch)?;
        Ok(Self {
            batch,
            size: size + order.size(),
            order,
            live,
        })
    }
}

struct FirstRows {
    keys: Vec<Arc<dyn PhysicalExpr>>,
    order: Vec<Arc<dyn PhysicalExpr>>,
    group_values: Box<dyn GroupValues>,
    groups: Vec<usize>,
    /// The kept row of each key, by the key's group index.
    best: Vec<RowRef>,
    slots: Vec<Option<Slot>>,
    /// Slots that are empty.
    free: Vec<usize>,
    /// Slots with no row kept, to be emptied.
    dead: Vec<usize>,
    /// The rows of all slots.
    stored_rows: usize,
    /// The memory of all slots.
    stored_size: usize,
    order_converter: RowConverter,
    reservation: MemoryReservation,
    /// Whether the rows can be written to disk, which needs memory for the sorted keys.
    can_spill: bool,
    /// Encodes the keys of the rows written to disk, the same way for every file.
    key_converter: Option<RowConverter>,
}

impl FirstRows {
    fn try_new(
        keys: Vec<Arc<dyn PhysicalExpr>>,
        order: &LexOrdering,
        input_schema: &Schema,
        reservation: MemoryReservation,
        can_spill: bool,
    ) -> Result<Self> {
        let key_fields = keys
            .iter()
            .enumerate()
            .map(|(i, key)| {
                Ok(Field::new(
                    format!("key_{i}"),
                    key.data_type(input_schema)?,
                    key.nullable(input_schema)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let order_fields = order_fields(order, input_schema)?;
        Ok(Self {
            keys,
            order: order.iter().map(|sort| Arc::clone(&sort.expr)).collect(),
            group_values: new_group_values(
                Arc::new(Schema::new(key_fields)),
                &GroupClustering::None,
            )?,
            groups: vec![],
            best: vec![],
            slots: vec![],
            free: vec![],
            dead: vec![],
            stored_rows: 0,
            stored_size: 0,
            order_converter: RowConverter::new(order_fields)?,
            reservation,
            can_spill,
            key_converter: None,
        })
    }

    /// Reads the rows of a batch. Every row of the batch is held when this returns, also
    /// when it fails for lack of memory, so the rows held can still be output.
    fn insert(&mut self, batch: &RecordBatch) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let keys = evaluate(&self.keys, batch)?;
        let order = evaluate(&self.order, batch)?;
        self.group_values.intern(&keys, &mut self.groups)?;
        let rows = self.order_converter.convert_columns(&order)?;

        let first_new_group = self.best.len();
        self.best.resize(
            self.group_values.len(),
            RowRef {
                slot: CURRENT,
                row: u32::MAX,
            },
        );
        // Groups first seen in this batch start with no row; `u32::MAX` marks that.
        for (i, &group) in self.groups.iter().enumerate() {
            let best = self.best[group];
            let replace = if best.slot == CURRENT {
                best.row == u32::MAX || rows.row(i) < rows.row(best.row as usize)
            } else {
                let slot = self.slots[best.slot as usize]
                    .as_ref()
                    .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                rows.row(i) < slot.order.row(best.row as usize)
            };
            if replace {
                if best.slot != CURRENT {
                    let slot = self.slots[best.slot as usize]
                        .as_mut()
                        .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                    slot.live -= 1;
                    if slot.live == 0 {
                        self.dead.push(best.slot as usize);
                    }
                }
                self.best[group] = RowRef {
                    slot: CURRENT,
                    row: i as u32,
                };
            }
        }
        debug_assert!(
            self.best[first_new_group..]
                .iter()
                .all(|b| b.row != u32::MAX)
        );

        // Store the rows of this batch that are the first row of their key: the whole
        // batch when they are at least half of it and it holds no buffers of other rows, or
        // else a copy of just those rows.
        let is_kept = |(i, &group): (usize, &usize), best: &[RowRef]| {
            best[group]
                == RowRef {
                    slot: CURRENT,
                    row: i as u32,
                }
        };
        let kept = self
            .groups
            .iter()
            .enumerate()
            .filter(|&row| is_kept(row, &self.best))
            .count();
        self.drop_dead_slots();
        if kept == 0 {
            return self.update_reservation();
        }
        let whole = 2 * kept >= num_rows && !holds_unused_buffers(batch);
        let slot_index = self.free_slot();
        let mut indices = Vec::with_capacity(if whole { 0 } else { kept });
        for (i, &group) in self.groups.iter().enumerate() {
            if is_kept((i, &group), &self.best) {
                let row = if whole { i } else { indices.len() };
                self.best[group] = RowRef {
                    slot: slot_index as u32,
                    row: row as u32,
                };
                if !whole {
                    indices.push(i as u32);
                }
            }
        }
        let slot = if whole {
            Slot::new(batch.clone(), rows, kept)?
        } else {
            let stored = take_record_batch(batch, &UInt32Array::from(indices.clone()))?;
            let mut order = self
                .order_converter
                .empty_rows(kept, kept * rows.row(0).as_ref().len());
            for &i in &indices {
                order.push(rows.row(i as usize));
            }
            Slot::new(stored, order, kept)?
        };
        self.stored_rows += slot.batch.num_rows();
        self.stored_size += slot.size;
        self.slots[slot_index] = Some(slot);
        self.update_reservation()?;
        self.compact_slots_if_sparse()
    }

    fn free_slot(&mut self) -> usize {
        match self.free.pop() {
            Some(index) => index,
            None => {
                self.slots.push(None);
                self.slots.len() - 1
            }
        }
    }

    fn drop_dead_slots(&mut self) {
        for index in self.dead.drain(..) {
            if let Some(slot) = self.slots[index].take() {
                self.stored_rows -= slot.batch.num_rows();
                self.stored_size -= slot.size;
                self.free.push(index);
            }
        }
    }

    /// Drops all rows and keys, keeping the expressions.
    fn clear(&mut self) {
        self.group_values.clear_shrink(0);
        self.groups = vec![];
        self.best = vec![];
        self.slots = vec![];
        self.free = vec![];
        self.dead = vec![];
        self.stored_rows = 0;
        self.stored_size = 0;
        self.reservation.free();
    }

    /// Copies the kept rows into new slots when the stored rows are more than twice the
    /// kept rows, so that rows no longer kept do not hold memory.
    fn compact_slots_if_sparse(&mut self) -> Result<()> {
        let live = self.best.len();
        if self.stored_rows <= 2 * live + 8192 {
            return Ok(());
        }
        // The copy is made while the stored rows are still held.
        self.reservation
            .try_grow(self.stored_size / self.stored_rows * live)?;
        let slots = std::mem::take(&mut self.slots);
        let batches = slots
            .iter()
            .map(|s| s.as_ref().map(|s| &s.batch))
            .collect::<Vec<_>>();
        let mut new_slots = Vec::new();
        for chunk_start in (0..self.best.len()).step_by(8192) {
            let chunk = &mut self.best[chunk_start..(chunk_start + 8192).min(live)];
            let mut source_batches = Vec::new();
            let mut source_of_slot = vec![usize::MAX; batches.len()];
            let mut indices = Vec::with_capacity(chunk.len());
            let mut order_rows = None::<Rows>;
            for best in chunk.iter() {
                let slot = best.slot as usize;
                let batch = batches[slot]
                    .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                if source_of_slot[slot] == usize::MAX {
                    source_of_slot[slot] = source_batches.len();
                    source_batches.push(batch);
                }
                indices.push((source_of_slot[slot], best.row as usize));
                let rows = &slots[slot]
                    .as_ref()
                    .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?
                    .order;
                let row = rows.row(best.row as usize);
                order_rows
                    .get_or_insert_with(|| {
                        self.order_converter
                            .empty_rows(chunk.len(), chunk.len() * row.as_ref().len())
                    })
                    .push(row);
            }
            let batch = interleave_record_batch(&source_batches, &indices)?;
            let slot_index = new_slots.len() as u32;
            for (row, best) in chunk.iter_mut().enumerate() {
                *best = RowRef {
                    slot: slot_index,
                    row: row as u32,
                };
            }
            let order =
                order_rows.ok_or_else(|| internal_datafusion_err!("empty first-row chunk"))?;
            let live = batch.num_rows();
            new_slots.push(Some(Slot::new(batch, order, live)?));
        }
        self.stored_rows = live;
        self.stored_size = new_slots.iter().flatten().map(|s| s.size).sum();
        self.slots = new_slots;
        self.free.clear();
        self.dead.clear();
        self.update_reservation()
    }

    fn memory_size(&self) -> usize {
        // Writing the rows to disk encodes the keys and sorts the key indices, so that
        // memory is reserved while the rows are held.
        let spill = if self.can_spill {
            self.group_values.size() + self.best.len() * size_of::<usize>()
        } else {
            0
        };
        self.stored_size
            + self.group_values.size()
            + self.best.capacity() * size_of::<RowRef>()
            + self.groups.capacity() * size_of::<usize>()
            + spill
    }

    fn update_reservation(&mut self) -> Result<()> {
        self.reservation.try_resize(self.memory_size())
    }

    /// The kept rows of the keys in `groups`, in that order.
    fn gather(&self, groups: &[usize]) -> Result<RecordBatch> {
        let batches = self
            .slots
            .iter()
            .map(|s| s.as_ref().map(|s| &s.batch))
            .collect::<Vec<_>>();
        let mut source_batches = Vec::new();
        let mut source_of_slot = vec![usize::MAX; batches.len()];
        let mut indices = Vec::with_capacity(groups.len());
        for &group in groups {
            let best = self.best[group];
            let slot = best.slot as usize;
            let batch =
                batches[slot].ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
            if source_of_slot[slot] == usize::MAX {
                source_of_slot[slot] = source_batches.len();
                source_batches.push(batch);
            }
            indices.push((source_of_slot[slot], best.row as usize));
        }
        Ok(interleave_record_batch(&source_batches, &indices)?)
    }

    /// Takes up to `batch_size` kept rows, starting at key `start`, in key order.
    fn output(&self, start: usize, batch_size: usize, schema: &SchemaRef) -> Result<RecordBatch> {
        let end = (start + batch_size).min(self.best.len());
        let groups = (start..end).collect::<Vec<_>>();
        with_row_number(self.gather(&groups)?, schema)
    }

    /// Writes the kept rows to a new file sorted by their encoded keys, with the encoded
    /// key and order values as two more columns, and drops all rows and keys.
    fn spill(&mut self, manager: &SpillManager, batch_size: usize) -> Result<Option<SpilledRun>> {
        let keys = self.group_values.emit(EmitTo::All)?;
        let key_converter = match &mut self.key_converter {
            Some(converter) => converter,
            None => self.key_converter.insert(RowConverter::new(
                keys.iter()
                    .map(|key| SortField::new(key.data_type().clone()))
                    .collect(),
            )?),
        };
        let key_rows = key_converter.convert_columns(&keys)?;
        drop(keys);
        if key_rows.num_rows() != self.best.len() {
            return Err(internal_datafusion_err!(
                "{} keys for {} kept rows",
                key_rows.num_rows(),
                self.best.len()
            ));
        }
        let mut groups = (0..self.best.len()).collect::<Vec<_>>();
        groups.sort_unstable_by(|&a, &b| key_rows.row(a).cmp(&key_rows.row(b)));

        let row_bytes = self.stored_size / self.stored_rows.max(1) + 1;
        let least_bytes = (manager.schema().fields().len() * SPILL_BATCH_BYTES_PER_COLUMN)
            .clamp(MIN_SPILL_BATCH_BYTES, MAX_SPILL_BATCH_BYTES);
        let batch_bytes =
            (self.stored_size / SPILL_BATCHES_PER_FILE).clamp(least_bytes, MAX_SPILL_BATCH_BYTES);
        let chunk_rows = (batch_bytes / row_bytes).clamp(1, batch_size.max(1));
        let mut file = manager.create_in_progress_file("FirstRowPerKeyExec")?;
        let mut max_record_batch_memory = 0;
        for chunk in groups.chunks(chunk_rows) {
            let batch = self.gather(chunk)?;
            let mut order = Vec::with_capacity(chunk.len());
            for &group in chunk {
                let best = self.best[group];
                let slot = self.slots[best.slot as usize]
                    .as_ref()
                    .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                order.push(slot.order.row(best.row as usize));
            }
            let mut columns = batch.columns().to_vec();
            columns.push(Arc::new(BinaryArray::from_iter_values(
                chunk.iter().map(|&group| key_rows.row(group)),
            )));
            columns.push(Arc::new(BinaryArray::from_iter_values(order)));
            let (batch, size) = compacted(RecordBatch::try_new_with_options(
                Arc::clone(manager.schema()),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(chunk.len())),
            )?)?;
            max_record_batch_memory = max_record_batch_memory.max(size);
            file.append_batch(&batch)?;
        }
        self.clear();
        Ok(file.finish()?.map(|file| SpilledRun {
            file: SortedSpillFile {
                file,
                max_record_batch_memory,
            },
            batch_rows: chunk_rows,
            batch_bytes,
            row_bytes,
        }))
    }
}

/// A file of kept rows sorted by key, with how its batches were cut.
struct SpilledRun {
    file: SortedSpillFile,
    batch_rows: usize,
    batch_bytes: usize,
    /// The average memory of a row when the rows were held.
    row_bytes: usize,
}

/// Compacts the view columns of `batch` and measures its memory. A batch made by `take`
/// or `interleave` shares the view buffers of the batches it came from, and its memory is
/// measured only once it holds just its own values.
fn compacted(batch: RecordBatch) -> Result<(RecordBatch, usize)> {
    let batch = compact(batch)?;
    let size = get_record_batch_memory_size(&batch);
    Ok((batch, size))
}

/// Appends the row number column when the schema has one more field than the batch. It
/// holds 1 for every row.
fn with_row_number(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    if batch.num_columns() == schema.fields().len() {
        return Ok(batch);
    }
    let data_type = schema.field(schema.fields().len() - 1).data_type();
    let ones: ArrayRef = Arc::new(UInt64Array::from_value(1, batch.num_rows()));
    let ones = if data_type == &DataType::UInt64 {
        ones
    } else {
        cast(&ones, data_type)?
    };
    let mut columns = batch.columns().to_vec();
    columns.push(ones);
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// The schema of the rows written to disk: the input's fields, then the encoded key and
/// the encoded order of each row.
fn run_schema(input_schema: &Schema) -> SchemaRef {
    let mut fields = input_schema.fields().to_vec();
    fields.push(Arc::new(Field::new(
        "__first_row_key",
        DataType::Binary,
        false,
    )));
    fields.push(Arc::new(Field::new(
        "__first_row_order",
        DataType::Binary,
        false,
    )));
    Arc::new(Schema::new(fields))
}

fn order_fields(order: &LexOrdering, input_schema: &Schema) -> Result<Vec<SortField>> {
    order
        .iter()
        .map(|sort| {
            Ok(SortField::new_with_options(
                sort.expr.data_type(input_schema)?,
                sort.options,
            ))
        })
        .collect()
}

/// Whether a column of the batch holds buffers much larger than its rows need, as a slice
/// of a larger batch does.
fn holds_unused_buffers(batch: &RecordBatch) -> bool {
    batch
        .columns()
        .iter()
        .any(|array| match array.to_data().get_slice_memory_size() {
            Ok(used) => array.get_array_memory_size() > used.saturating_mul(2).saturating_add(4096),
            Err(_) => true,
        })
}

fn evaluate(exprs: &[Arc<dyn PhysicalExpr>], batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
    exprs
        .iter()
        .map(|expr| expr.evaluate(batch)?.into_array(batch.num_rows()))
        .collect()
}

/// Copies the view columns whose buffers hold much more than the values of their rows, so
/// that a few kept rows do not hold the buffers of a whole input batch.
fn compact(batch: RecordBatch) -> Result<RecordBatch> {
    let needs_gc = |array: &ArrayRef| match array.data_type() {
        DataType::Utf8View => {
            let a = array.as_string_view();
            let held: usize = a.data_buffers().iter().map(|b| b.len()).sum();
            held > 2 * a.total_buffer_bytes_used() + 4096
        }
        DataType::BinaryView => {
            let a = array.as_binary_view();
            let held: usize = a.data_buffers().iter().map(|b| b.len()).sum();
            held > 2 * a.total_buffer_bytes_used() + 4096
        }
        _ => false,
    };
    if !batch.columns().iter().any(needs_gc) {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .map(|array| match array.data_type() {
            DataType::Utf8View if needs_gc(array) => {
                Arc::new(array.as_string_view().gc()) as ArrayRef
            }
            DataType::BinaryView if needs_gc(array) => {
                Arc::new(array.as_binary_view().gc()) as ArrayRef
            }
            _ => Arc::clone(array),
        })
        .collect::<Vec<_>>();
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// What the operator does once it has output the rows it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterOutput {
    /// Keep reading, starting with no rows held.
    Read,
    /// Pass the rest of the input through.
    PassThrough,
    Done,
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    Reading,
    /// Outputting the held rows from this key on.
    Outputting {
        next: usize,
        then: AfterOutput,
    },
    PassingThrough,
    /// Outputting the first row of each key from the merged files.
    Merging,
    Done,
}

/// The files the final operator has written, each sorted by key.
struct Runs {
    manager: SpillManager,
    files: Vec<SortedSpillFile>,
    /// The most rows and the most memory of a batch in any file, and the widest rows of
    /// any file. The merge writes and outputs batches of the most rows, but no more of the
    /// widest rows than fit in the most memory, so that the files it writes in between
    /// need no more memory per batch to read than the files it reads.
    batch_rows: usize,
    batch_bytes: usize,
    row_bytes: usize,
}

struct FirstRowStream {
    schema: SchemaRef,
    input_schema: SchemaRef,
    run_schema: SchemaRef,
    input: SendableRecordBatchStream,
    state: FirstRows,
    context: Arc<TaskContext>,
    metrics: ExecutionPlanMetricsSet,
    partition: usize,
    min_spill_bytes: usize,
    /// Set once the final operator has written rows to disk.
    runs: Option<Runs>,
    merged: Option<SendableRecordBatchStream>,
    /// The encoded key of the last row read from `merged`.
    last_key: Option<Vec<u8>>,
    phase: Phase,
    /// Set for the partial operator.
    partial: Option<PartialLimits>,
    input_rows: usize,
    /// Keys of the rows output before the ones held, counted for the probe.
    earlier_keys: usize,
    probed: bool,
    batch_size: usize,
    baseline: BaselineMetrics,
    passed_through_rows: Count,
    /// Files written from held rows, not counting those the merge writes in between.
    spilled_runs: Count,
}

impl FirstRowStream {
    /// Reads one batch. Returns what to do after outputting the held rows, if they are to be
    /// output now.
    fn read(&mut self, batch: &RecordBatch) -> Result<Option<AfterOutput>> {
        self.input_rows += batch.num_rows();
        let Some(limits) = self.partial else {
            match self.state.insert(batch) {
                Ok(()) => {}
                // The rows of the batch are held, so writing them to disk loses none.
                Err(e)
                    if self.state.can_spill
                        && is_resources_exhausted(&e)
                        && self.state.stored_size >= self.min_spill_bytes =>
                {
                    self.spill()?
                }
                Err(e) => return Err(e),
            }
            return Ok(None);
        };
        match self.state.insert(batch) {
            Ok(()) => {}
            // The rows of the batch are held, so outputting them loses none.
            Err(e) if is_resources_exhausted(&e) => return Ok(Some(AfterOutput::Read)),
            Err(e) => return Err(e),
        }
        if !self.probed && self.input_rows >= limits.probe_rows {
            self.probed = true;
            let keys = self.earlier_keys + self.state.best.len();
            if keys as f64 >= limits.probe_ratio * self.input_rows as f64 {
                return Ok(Some(AfterOutput::PassThrough));
            }
        }
        if self.state.memory_size() > limits.max_bytes {
            return Ok(Some(AfterOutput::Read));
        }
        Ok(None)
    }
}

impl FirstRowStream {
    /// Writes the held rows to a new file.
    fn spill(&mut self) -> Result<()> {
        let runs = match &mut self.runs {
            Some(runs) => runs,
            None => self.runs.insert(Runs {
                manager: SpillManager::new(
                    self.context.runtime_env(),
                    SpillMetrics::new(&self.metrics, self.partition),
                    Arc::clone(&self.run_schema),
                )
                .with_compression_type(self.context.session_config().spill_compression()),
                files: vec![],
                batch_rows: 1,
                batch_bytes: 0,
                row_bytes: 1,
            }),
        };
        if let Some(run) = self.state.spill(&runs.manager, self.batch_size)? {
            runs.files.push(run.file);
            runs.batch_rows = runs.batch_rows.max(run.batch_rows);
            runs.batch_bytes = runs.batch_bytes.max(run.batch_bytes);
            runs.row_bytes = runs.row_bytes.max(run.row_bytes);
            self.spilled_runs.add(1);
        }
        Ok(())
    }

    /// Starts merging the files, after writing the held rows to the last one.
    fn merge(&mut self) -> Result<SendableRecordBatchStream> {
        if !self.state.best.is_empty() {
            self.spill()?;
        }
        let Runs {
            manager,
            files,
            batch_rows,
            batch_bytes,
            row_bytes,
        } = self
            .runs
            .take()
            .ok_or_else(|| internal_datafusion_err!("no first-row files to merge"))?;
        let fields = self.run_schema.fields().len();
        let ordering = LexOrdering::new([fields - 2, fields - 1].map(|index| {
            PhysicalSortExpr::new_default(Arc::new(Column::new(
                self.run_schema.field(index).name(),
                index,
            )))
        }))
        .ok_or_else(|| internal_datafusion_err!("empty first-row merge ordering"))?;
        StreamingMergeBuilder::new()
            .with_sorted_spill_files(files)
            .with_spill_manager(manager)
            .with_schema(Arc::clone(&self.run_schema))
            .with_expressions(&ordering)
            .with_metrics(self.baseline.intermediate())
            .with_batch_size(batch_rows.min(batch_bytes / row_bytes).max(1))
            .with_reservation(self.state.reservation.new_empty())
            .build()
    }

    /// The first row of each key in a merged batch, where a key's rows are adjacent and
    /// its first row is the one to keep.
    fn first_of_each_key(&mut self, batch: &RecordBatch) -> Result<Option<RecordBatch>> {
        let fields = batch.num_columns();
        let keys = batch.column(fields - 2).as_binary::<i32>();
        let mut indices = vec![];
        for i in 0..batch.num_rows() {
            let key = keys.value(i);
            match &mut self.last_key {
                Some(last) if last.as_slice() == key => continue,
                Some(last) => {
                    last.clear();
                    last.extend_from_slice(key);
                }
                None => self.last_key = Some(key.to_vec()),
            }
            indices.push(i as u32);
        }
        if indices.is_empty() {
            return Ok(None);
        }
        let columns = take_arrays(
            &batch.columns()[..fields - 2],
            &UInt32Array::from(indices),
            None,
        )?;
        let rows = columns.first().map_or(0, |c| c.len());
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&self.input_schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )?;
        with_row_number(batch, &self.schema).map(Some)
    }
}

fn is_resources_exhausted(e: &datafusion_common::DataFusionError) -> bool {
    matches!(
        e.find_root(),
        datafusion_common::DataFusionError::ResourcesExhausted(_)
    )
}

impl Stream for FirstRowStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            match this.phase {
                Phase::Reading => match ready!(this.input.poll_next_unpin(cx)) {
                    Some(Ok(batch)) => {
                        let elapsed = this.baseline.elapsed_compute().clone();
                        let timer = elapsed.timer();
                        let next = this.read(&batch);
                        timer.done();
                        match next {
                            Ok(Some(then)) => {
                                this.earlier_keys += this.state.best.len();
                                this.phase = Phase::Outputting { next: 0, then };
                            }
                            Ok(None) => {}
                            Err(e) => return Poll::Ready(Some(Err(e))),
                        }
                    }
                    Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                    None if this.runs.is_some() => match this.merge() {
                        Ok(merged) => {
                            this.merged = Some(merged);
                            this.phase = Phase::Merging;
                        }
                        Err(e) => return Poll::Ready(Some(Err(e))),
                    },
                    None => {
                        this.phase = Phase::Outputting {
                            next: 0,
                            then: AfterOutput::Done,
                        }
                    }
                },
                Phase::Merging => {
                    let Some(merged) = this.merged.as_mut() else {
                        return Poll::Ready(Some(Err(internal_datafusion_err!(
                            "first-row merge is gone"
                        ))));
                    };
                    match ready!(merged.poll_next_unpin(cx)) {
                        Some(Ok(batch)) => {
                            let elapsed = this.baseline.elapsed_compute().clone();
                            let timer = elapsed.timer();
                            let batch = this.first_of_each_key(&batch);
                            timer.done();
                            match batch {
                                Ok(Some(batch)) => {
                                    return Poll::Ready(Some(Ok(
                                        batch.record_output(&this.baseline)
                                    )));
                                }
                                Ok(None) => {}
                                Err(e) => return Poll::Ready(Some(Err(e))),
                            }
                        }
                        Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                        None => {
                            this.merged = None;
                            this.phase = Phase::Done;
                        }
                    }
                }
                Phase::Outputting { next, then } => {
                    if next < this.state.best.len() {
                        let elapsed = this.baseline.elapsed_compute().clone();
                        let timer = elapsed.timer();
                        let batch = this.state.output(next, this.batch_size, &this.schema);
                        timer.done();
                        this.phase = Phase::Outputting {
                            next: next + this.batch_size,
                            then,
                        };
                        return Poll::Ready(Some(
                            batch.map(|batch| batch.record_output(&this.baseline)),
                        ));
                    }
                    this.state.clear();
                    this.phase = match then {
                        AfterOutput::Read => Phase::Reading,
                        AfterOutput::PassThrough => Phase::PassingThrough,
                        AfterOutput::Done => Phase::Done,
                    };
                }
                Phase::PassingThrough => match ready!(this.input.poll_next_unpin(cx)) {
                    Some(Ok(batch)) => {
                        this.passed_through_rows.add(batch.num_rows());
                        return Poll::Ready(Some(Ok(batch.record_output(&this.baseline))));
                    }
                    Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                    None => this.phase = Phase::Done,
                },
                Phase::Done => {
                    this.baseline.done();
                    return Poll::Ready(None);
                }
            }
        }
    }
}

impl RecordBatchStream for FirstRowStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use datafusion::arrow::array::{Int64Array, StringViewArray, TimestampMillisecondArray};
    use datafusion::arrow::compute::SortOptions;
    use datafusion::arrow::datatypes::TimeUnit;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::PhysicalSortExpr;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::common::collect;
    use datafusion::prelude::{SessionConfig, SessionContext};

    use super::*;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Millisecond, None), true),
            Field::new("v", DataType::Int64, false),
        ]))
    }

    /// Batches of rows with keys drawn from `distinct` values, timestamps with ties and
    /// nulls, and `v` numbering the rows in input order.
    fn batches(rows: usize, distinct: u64, batch_rows: usize) -> Result<Vec<RecordBatch>> {
        let mut out = vec![];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut v = 0i64;
        for start in (0..rows).step_by(batch_rows) {
            let n = batch_rows.min(rows - start);
            let mut keys = vec![];
            let mut ts = vec![];
            let mut vs = vec![];
            for _ in 0..n {
                let r = next();
                keys.push(if r % 97 == 0 {
                    None
                } else {
                    Some(format!("key-{:020}", r % distinct))
                });
                ts.push(if r % 31 == 0 {
                    None
                } else {
                    Some((r >> 20) as i64 % 50)
                });
                vs.push(v);
                v += 1;
            }
            out.push(RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(StringViewArray::from(keys)),
                    Arc::new(TimestampMillisecondArray::from(ts)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?);
        }
        Ok(out)
    }

    /// The first row of each key by `ts DESC NULLS LAST`, then by input order.
    fn expected(batches: &[RecordBatch]) -> HashMap<Option<String>, i64> {
        let mut best: HashMap<Option<String>, (Option<i64>, i64)> = HashMap::new();
        for batch in batches {
            let k = batch.column(0).as_string_view();
            let ts = batch
                .column(1)
                .as_primitive::<datafusion::arrow::datatypes::TimestampMillisecondType>();
            let v = batch
                .column(2)
                .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                let key = k.is_valid(i).then(|| k.value(i).to_string());
                let t = ts.is_valid(i).then(|| ts.value(i));
                let better = |old: Option<i64>| match (t, old) {
                    (Some(a), Some(b)) => a > b,
                    (Some(_), None) => true,
                    _ => false,
                };
                match best.get(&key) {
                    Some((old, _)) if !better(*old) => {}
                    _ => {
                        best.insert(key, (t, v.value(i)));
                    }
                }
            }
        }
        best.into_iter().map(|(k, (_, v))| (k, v)).collect()
    }

    fn order() -> Result<LexOrdering> {
        LexOrdering::new(vec![PhysicalSortExpr::new(
            col("ts", &schema())?,
            SortOptions {
                descending: true,
                nulls_first: false,
            },
        )])
        .ok_or_else(|| internal_datafusion_err!("empty test ordering"))
    }

    async fn run(exec: Arc<dyn ExecutionPlan>, ctx: &SessionContext) -> Result<Vec<RecordBatch>> {
        let mut out = vec![];
        for partition in 0..exec.output_partitioning().partition_count() {
            out.extend(collect(exec.execute(partition, ctx.task_ctx())?).await?);
        }
        Ok(out)
    }

    fn kept(batches: &[RecordBatch]) -> HashMap<Option<String>, i64> {
        let mut out = HashMap::new();
        for batch in batches {
            let k = batch.column(0).as_string_view();
            let v = batch
                .column(2)
                .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                let key = k.is_valid(i).then(|| k.value(i).to_string());
                assert!(
                    out.insert(key.clone(), v.value(i)).is_none(),
                    "key {key:?} kept twice"
                );
            }
        }
        out
    }

    #[tokio::test]
    async fn test_final_keeps_first_row_per_key() -> Result<()> {
        let ctx = SessionContext::new();
        for (rows, distinct, batch_rows) in [
            (10_000, 10, 1000),
            (50_000, 40_000, 777),
            (50_000, 1_000_000, 4096),
            (3, 2, 1),
        ] {
            let input = batches(rows, distinct, batch_rows)?;
            let source =
                MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema(), None)?;
            let exec = Arc::new(FirstRowPerKeyExec::try_new(
                source,
                vec![col("k", &schema())?],
                order()?,
                FirstRowMode::Final,
                Some(Arc::new(Field::new("rn", DataType::Int32, false))),
            )?);
            let output = run(exec, &ctx).await?;
            assert_eq!(
                kept(&output),
                expected(&input),
                "rows={rows} distinct={distinct}"
            );
            for batch in &output {
                assert_eq!(batch.num_columns(), 4);
                let rn = batch
                    .column(3)
                    .as_primitive::<datafusion::arrow::datatypes::Int32Type>();
                assert!(rn.values().iter().all(|&x| x == 1));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_then_final_keeps_first_row_per_key() -> Result<()> {
        for (distinct, probe_rows) in [(50, 100_000), (900_000, 1_000)] {
            let ctx = SessionContext::new_with_config(SessionConfig::new().set_usize(
                "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
                probe_rows,
            ));
            let input = batches(40_000, distinct, 1024)?;
            let parts = input.chunks(10).map(|c| c.to_vec()).collect::<Vec<_>>();
            let source = MemorySourceConfig::try_new_exec(&parts, schema(), None)?;
            let partial = Arc::new(FirstRowPerKeyExec::try_new(
                source,
                vec![col("k", &schema())?],
                order()?,
                FirstRowMode::Partial,
                None,
            )?);
            let partial_output = run(partial, &ctx).await?;
            let partial_rows: usize = partial_output.iter().map(|b| b.num_rows()).sum();
            if distinct == 50 {
                assert!(
                    partial_rows <= 51 * parts.len(),
                    "partial kept {partial_rows} rows"
                );
            } else {
                assert!(partial_rows > 30_000, "partial should pass rows through");
            }
            // The final operator reads all partial rows in one partition, in order.
            let source = MemorySourceConfig::try_new_exec(&[partial_output], schema(), None)?;
            let exec = Arc::new(FirstRowPerKeyExec::try_new(
                source,
                vec![col("k", &schema())?],
                order()?,
                FirstRowMode::Final,
                None,
            )?);
            assert_eq!(kept(&run(exec, &ctx).await?), expected(&input));
        }
        Ok(())
    }

    #[test]
    fn test_stored_rows_stay_bounded() -> Result<()> {
        use datafusion::execution::memory_pool::{MemoryPool, UnboundedMemoryPool};

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut state = FirstRows::try_new(
            vec![col("k", &schema())?],
            &order()?,
            &schema(),
            MemoryConsumer::new("test").register(&pool),
            false,
        )?;
        // Each batch repeats the same keys with new random timestamps, so the rows kept
        // are spread over many batches.
        let input = batches(200_000, 20_000, 20_000)?;
        let mut reclaimed = false;
        for batch in &input {
            let before = state.stored_rows;
            state.insert(batch)?;
            reclaimed |= state.stored_rows < before + batch.num_rows() / 2;
            let slots = state.slots.iter().flatten().collect::<Vec<_>>();
            assert_eq!(
                state.stored_rows,
                slots.iter().map(|s| s.batch.num_rows()).sum::<usize>()
            );
            assert_eq!(
                state.stored_size,
                slots.iter().map(|s| s.size).sum::<usize>()
            );
            assert!(slots.iter().all(|s| s.live > 0));
            assert!(state.stored_rows <= 2 * state.best.len() + 8192);
            assert!(state.reservation.size() >= state.stored_size);
        }
        assert!(reclaimed, "no stored rows were released");
        let output = (0..state.best.len())
            .step_by(4096)
            .map(|start| state.output(start, 4096, &schema()))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(kept(&output), expected(&input));
        Ok(())
    }

    fn partial(source: Arc<dyn ExecutionPlan>) -> Result<FirstRowPerKeyExec> {
        FirstRowPerKeyExec::try_new(
            source,
            vec![col("k", &schema())?],
            order()?,
            FirstRowMode::Partial,
            None,
        )
    }

    async fn final_of(
        partial_output: Vec<RecordBatch>,
        ctx: &SessionContext,
    ) -> Result<Vec<RecordBatch>> {
        let source = MemorySourceConfig::try_new_exec(&[partial_output], schema(), None)?;
        let exec = Arc::new(FirstRowPerKeyExec::try_new(
            source,
            vec![col("k", &schema())?],
            order()?,
            FirstRowMode::Final,
            None,
        )?);
        run(exec, ctx).await
    }

    #[tokio::test]
    async fn test_partial_outputs_and_starts_again_at_its_memory_limit() -> Result<()> {
        let ctx = SessionContext::new();
        let input = batches(40_000, 2_000, 1024)?;
        let source =
            MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema(), None)?;
        let exec = Arc::new(partial(source)?.with_partial_max_bytes(64 * 1024));
        let output = run(exec, &ctx).await?;
        let rows: usize = output.iter().map(|b| b.num_rows()).sum();
        // Each output holds at most one row per key, and there are several outputs.
        assert!(rows > 2_100 && rows < 40_000, "partial output {rows} rows");
        assert_eq!(kept(&final_of(output, &ctx).await?), expected(&input));
        Ok(())
    }

    #[tokio::test]
    async fn test_memory_pool_limit() -> Result<()> {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(256 * 1024)))
            .build_arc()?;
        let small = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        let input = batches(40_000, 20_000, 1024)?;

        // The partial operator outputs what it holds and loses no row.
        let source =
            MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema(), None)?;
        let output = run(Arc::new(partial(source)?), &small).await?;
        let rows: usize = output.iter().map(|b| b.num_rows()).sum();
        assert!(
            rows > expected(&input).len(),
            "partial never ran out of memory"
        );
        let ctx = SessionContext::new();
        assert_eq!(kept(&final_of(output, &ctx).await?), expected(&input));

        // The final operator fails, holding too little to write to disk.
        let source =
            MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema(), None)?;
        let exec = Arc::new(FirstRowPerKeyExec::try_new(
            source,
            vec![col("k", &schema())?],
            order()?,
            FirstRowMode::Final,
            None,
        )?);
        let error = run(exec, &small)
            .await
            .err()
            .ok_or_else(|| internal_datafusion_err!("the final operator fit in memory"))?;
        assert!(is_resources_exhausted(&error), "{error}");
        Ok(())
    }

    /// For each key, the `ts` of its first rows by `ts DESC NULLS LAST` and their `v`.
    fn first_rows(batches: &[RecordBatch]) -> HashMap<Option<String>, (Option<i64>, Vec<i64>)> {
        let mut out: HashMap<Option<String>, (Option<i64>, Vec<i64>)> = HashMap::new();
        for batch in batches {
            let k = batch.column(0).as_string_view();
            let ts = batch
                .column(1)
                .as_primitive::<datafusion::arrow::datatypes::TimestampMillisecondType>();
            let v = batch
                .column(2)
                .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                let key = k.is_valid(i).then(|| k.value(i).to_string());
                let t = ts.is_valid(i).then(|| ts.value(i));
                let entry = out.entry(key).or_insert((t, vec![]));
                let better = match (t, entry.0) {
                    (Some(a), Some(b)) => a > b,
                    (Some(_), None) => true,
                    _ => false,
                };
                if better {
                    *entry = (t, vec![]);
                }
                if t == entry.0 {
                    entry.1.push(v.value(i));
                }
            }
        }
        out
    }

    /// The batches with a string column of `bytes` bytes per row added.
    fn with_payload(batches: Vec<RecordBatch>, bytes: usize) -> Result<Vec<RecordBatch>> {
        let mut fields = schema().fields().to_vec();
        fields.push(Arc::new(Field::new("p", DataType::Utf8, false)));
        let schema = Arc::new(Schema::new(fields));
        batches
            .into_iter()
            .map(|batch| {
                let v = batch
                    .column(2)
                    .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
                let payload = datafusion::arrow::array::StringArray::from_iter_values(
                    v.values().iter().map(|x| format!("{x:0bytes$}")),
                );
                let mut columns = batch.columns().to_vec();
                columns.push(Arc::new(payload));
                Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
            })
            .collect()
    }

    #[tokio::test]
    async fn test_final_writes_rows_to_disk_when_out_of_memory() -> Result<()> {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024)))
            .build_arc()?;
        let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        // Most keys appear in every file; keys and timestamps include nulls and ties.
        let input = with_payload(batches(200_000, 100_000, 1024)?, 300)?;
        let schema = input[0].schema();
        let source = MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema, None)?;
        let exec = final_exec(source, 64 * 1024)?;
        let output = run(Arc::clone(&exec) as Arc<dyn ExecutionPlan>, &ctx).await?;

        let metrics = exec
            .metrics()
            .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
        assert!(spilled_runs(&metrics) >= 3, "{metrics}");
        assert!(metrics.spilled_bytes().unwrap_or(0) > 0, "{metrics}");
        assert!(metrics.spilled_rows().unwrap_or(0) > 0, "{metrics}");
        assert_first_rows(&input, &output)
    }

    fn spilled_runs(metrics: &MetricsSet) -> usize {
        metrics
            .sum_by_name("spilled_runs")
            .map_or(0, |value| value.as_usize())
    }

    /// Checks that the output holds one first row of each key of the input, with a row
    /// number of 1. Rows that tie on `ts` in different files may be kept in any order.
    fn assert_first_rows(input: &[RecordBatch], output: &[RecordBatch]) -> Result<()> {
        let first = first_rows(input);
        let kept = kept(output);
        assert_eq!(kept.len(), first.len());
        for (key, v) in &kept {
            let (_, candidates) = first
                .get(key)
                .ok_or_else(|| internal_datafusion_err!("unknown key {key:?}"))?;
            assert!(candidates.contains(v), "key {key:?} kept row {v}");
        }
        for batch in output {
            let rn = batch
                .column(batch.num_columns() - 1)
                .as_primitive::<datafusion::arrow::datatypes::Int32Type>();
            assert!(rn.values().iter().all(|&x| x == 1));
        }
        Ok(())
    }

    fn final_exec(
        input: Arc<dyn ExecutionPlan>,
        min_spill_bytes: usize,
    ) -> Result<Arc<FirstRowPerKeyExec>> {
        let schema = input.schema();
        Ok(Arc::new(
            FirstRowPerKeyExec::try_new(
                input,
                vec![col("k", &schema)?],
                order()?,
                FirstRowMode::Final,
                Some(Arc::new(Field::new("rn", DataType::Int32, false))),
            )?
            .with_min_spill_bytes(min_spill_bytes),
        ))
    }

    #[tokio::test]
    async fn test_final_writes_rows_to_disk_in_partitions_sharing_a_fair_pool() -> Result<()> {
        use datafusion::execution::memory_pool::FairSpillPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::physical_plan::collect_partitioned;
        use datafusion::physical_plan::repartition::RepartitionExec;

        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(FairSpillPool::new(16 * 1024 * 1024)))
            .build_arc()?;
        let ctx = SessionContext::new_with_config_rt(
            SessionConfig::new().with_target_partitions(4),
            runtime,
        );
        let input = with_payload(batches(200_000, 100_000, 1024)?, 300)?;
        let schema = input[0].schema();
        let partitions = (0..4)
            .map(|p| input.iter().skip(p).step_by(4).cloned().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let source = MemorySourceConfig::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let repartition = Arc::new(RepartitionExec::try_new(
            source,
            Partitioning::Hash(vec![col("k", &schema)?], 4),
        )?);
        let exec = final_exec(repartition, 64 * 1024)?;
        let output =
            collect_partitioned(Arc::clone(&exec) as Arc<dyn ExecutionPlan>, ctx.task_ctx())
                .await?
                .concat();

        let metrics = exec
            .metrics()
            .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
        assert!(spilled_runs(&metrics) >= 4, "{metrics}");
        assert_first_rows(&input, &output)
    }

    #[tokio::test]
    async fn test_final_merges_wide_rows_in_several_passes() -> Result<()> {
        use datafusion::execution::disk_manager::DiskManagerBuilder;
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        // A merge pass reads two files, so merging many files writes files in between.
        // A batch of the session's batch size of these rows is larger than the pool.
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024)))
            .with_disk_manager_builder(DiskManagerBuilder::default().with_max_spill_merge_fan_in(2))
            .build_arc()?;
        let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        let input = with_payload(batches(8_000, 2_000, 256)?, 4096)?;
        let schema = input[0].schema();
        let source = MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema, None)?;
        let exec = final_exec(source, 64 * 1024)?;
        let output = run(Arc::clone(&exec) as Arc<dyn ExecutionPlan>, &ctx).await?;

        let metrics = exec
            .metrics()
            .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
        let runs = spilled_runs(&metrics);
        assert!(runs >= 3, "{metrics}");
        assert!(metrics.spill_count().unwrap_or(0) > runs, "{metrics}");
        assert_first_rows(&input, &output)
    }

    #[tokio::test]
    async fn test_final_merges_files_of_narrow_and_wide_rows() -> Result<()> {
        use datafusion::execution::disk_manager::DiskManagerBuilder;
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        // The first files hold narrow rows in batches of many rows and the later files
        // hold wide rows. A merge pass reads two files, so it writes files in between.
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024)))
            .with_disk_manager_builder(DiskManagerBuilder::default().with_max_spill_merge_fan_in(2))
            .build_arc()?;
        let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        let all = batches(80_000, 40_000, 256)?;
        let (narrow, wide) = all.split_at(all.len() / 2);
        let mut input = with_payload(narrow.to_vec(), 8)?;
        input.extend(with_payload(wide.to_vec(), 4096)?);
        let schema = input[0].schema();
        let source = MemorySourceConfig::try_new_exec(std::slice::from_ref(&input), schema, None)?;
        let exec = final_exec(source, 64 * 1024)?;
        let output = run(Arc::clone(&exec) as Arc<dyn ExecutionPlan>, &ctx).await?;

        let metrics = exec
            .metrics()
            .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
        assert!(
            metrics.spill_count().unwrap_or(0) > spilled_runs(&metrics),
            "{metrics}"
        );
        assert_first_rows(&input, &output)
    }

    #[test]
    fn test_holds_unused_buffers() -> Result<()> {
        let input = batches(10_000, 100, 10_000)?.remove(0);
        assert!(!holds_unused_buffers(&input));
        assert!(holds_unused_buffers(&input.slice(0, 100)));
        Ok(())
    }

    #[test]
    fn test_compact_copies_only_view_columns_that_hold_other_rows() -> Result<()> {
        let input = batches(10_000, 100, 10_000)?.remove(0);
        assert!(Arc::ptr_eq(
            compact(input.clone())?.column(0),
            input.column(0)
        ));
        let few = take_record_batch(
            &input,
            &datafusion::arrow::array::UInt32Array::from(vec![1, 5]),
        )?;
        let compacted = compact(few)?;
        assert!(compacted.column(0).get_array_memory_size() < 4096);
        Ok(())
    }
}
