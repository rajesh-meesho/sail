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
use datafusion::arrow::compute::{
    cast, interleave, interleave_record_batch, take_arrays, take_record_batch,
};
use datafusion::arrow::datatypes::{
    ArrowNativeTypeOp, DataType, Field, FieldRef, Schema, SchemaRef,
};
use datafusion::arrow::downcast_primitive_array;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::float_semantics::{has_float_leaf, normalize_floats};
use datafusion::common::hash_utils::{RandomState, create_hashes};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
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
use hashbrown::HashTable;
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
/// by `order`, the one read first is kept, unless the rows were written to disk, when any of
/// them may be. Floating-point keys are equal when DataFusion groups them as equal, which
/// makes -0.0 equal to 0.0.
///
/// The final operator outputs the kept rows when its input ends, in no particular order.
/// When they do not fit in memory, it writes them to disk sorted by the hash of the key and
/// then the key, starts again, and at the end merges what it wrote. With a row number field
/// it appends that column, holding 1 for every row.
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

/// A key: the hash of its values and the row it keeps.
#[derive(Debug, Clone, Copy)]
struct Group {
    hash: u64,
    best: RowRef,
}

/// Hashes the key values, with a seed of its own so that the hashes do not follow the
/// hashes the rows were partitioned by.
const KEY_HASH_STATE: RandomState = RandomState::with_seed(0x2545_F491_4F6C_DD1D);

/// Compaction starts once the stored rows that are not kept outnumber the kept rows by this
/// many, and copies the kept rows into slots of about this many rows.
const COMPACT_ROWS: usize = 8192;

/// The encoded order values of the rows of a slot, which compare as bytes. Values of one
/// width are stored without offsets.
struct OrderValues {
    data: Vec<u8>,
    layout: OrderLayout,
}

enum OrderLayout {
    /// Every value has this many bytes.
    Fixed(usize),
    /// The end of each value in the data.
    Variable(Vec<usize>),
}

impl OrderValues {
    fn new(values: &[&[u8]]) -> Self {
        let width = values.first().map_or(0, |value| value.len());
        let fixed = values.iter().all(|value| value.len() == width);
        let mut data = Vec::with_capacity(values.iter().map(|value| value.len()).sum());
        let mut ends = Vec::with_capacity(if fixed { 0 } else { values.len() });
        for value in values {
            data.extend_from_slice(value);
            if !fixed {
                ends.push(data.len());
            }
        }
        let layout = if fixed {
            OrderLayout::Fixed(width)
        } else {
            OrderLayout::Variable(ends)
        };
        Self { data, layout }
    }

    fn get(&self, row: usize) -> &[u8] {
        match &self.layout {
            OrderLayout::Fixed(width) => &self.data[row * width..(row + 1) * width],
            OrderLayout::Variable(ends) => {
                let start = if row == 0 { 0 } else { ends[row - 1] };
                &self.data[start..ends[row]]
            }
        }
    }

    fn size(&self) -> usize {
        let ends = match &self.layout {
            OrderLayout::Fixed(_) => 0,
            OrderLayout::Variable(ends) => ends.capacity() * size_of::<usize>(),
        };
        self.data.capacity() + ends
    }
}

/// Rows stored from one input batch, with their encoded order values. A batch in which
/// most rows are the first row of their key is stored whole, so some of its rows may not
/// be kept. The batch holds the input columns, then the compared key values that are not
/// input columns.
struct Slot {
    batch: RecordBatch,
    order: OrderValues,
    /// The rows of the slot that are the first row of their key.
    live: usize,
    /// The memory the slot holds.
    size: usize,
}

impl Slot {
    fn new(batch: RecordBatch, order: OrderValues, live: usize) -> Result<Self> {
        let (batch, size) = compacted(batch)?;
        Ok(Self {
            batch,
            size: size + order.size(),
            order,
            live,
        })
    }
}

/// The values keys are hashed and compared by, and the columns of the stored rows that
/// hold them. Keys with floating-point values are compared with -0.0 made 0.0, so they are
/// not compared by the input column.
struct KeyLayout {
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    /// Set when a key has a type whose values are not compared directly. All keys are then
    /// compared by one binary value that encodes them.
    encoder: Option<RowConverter>,
    /// The column of a stored batch that holds each compared value.
    columns: Vec<usize>,
    /// The compared values that are not input columns, which a stored batch holds after
    /// the input columns.
    appended: Vec<usize>,
    stored_schema: SchemaRef,
}

impl KeyLayout {
    fn try_new(exprs: Vec<Arc<dyn PhysicalExpr>>, input_schema: &SchemaRef) -> Result<Self> {
        let width = input_schema.fields().len();
        let types = exprs
            .iter()
            .map(|expr| expr.data_type(input_schema))
            .collect::<Result<Vec<_>>>()?;
        let mut fields = input_schema.fields().to_vec();
        let mut columns = vec![];
        let mut appended = vec![];
        let encoder = if types.iter().all(compares_directly) {
            for (i, (expr, data_type)) in exprs.iter().zip(&types).enumerate() {
                match expr.downcast_ref::<Column>() {
                    Some(column) if column.index() < width && !has_float_leaf(data_type) => {
                        columns.push(column.index())
                    }
                    _ => {
                        columns.push(fields.len());
                        appended.push(i);
                        fields.push(Arc::new(Field::new(
                            format!("__first_row_key_{i}"),
                            data_type.clone(),
                            true,
                        )));
                    }
                }
            }
            None
        } else {
            columns.push(fields.len());
            appended.push(0);
            fields.push(Arc::new(Field::new(
                "__first_row_key",
                DataType::Binary,
                false,
            )));
            Some(RowConverter::new(
                types.into_iter().map(SortField::new).collect(),
            )?)
        };
        let stored_schema = if appended.is_empty() {
            Arc::clone(input_schema)
        } else {
            Arc::new(Schema::new(fields))
        };
        Ok(Self {
            exprs,
            encoder,
            columns,
            appended,
            stored_schema,
        })
    }

    /// The values the keys of the rows of `batch` are hashed and compared by.
    fn compared(&self, batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
        let keys = evaluate(&self.exprs, batch)?
            .into_iter()
            .map(|key| {
                if has_float_leaf(key.data_type()) {
                    normalize_floats(&key)
                } else {
                    key
                }
            })
            .collect::<Vec<_>>();
        match &self.encoder {
            None => Ok(keys),
            Some(encoder) => {
                let rows = encoder.convert_columns(&keys)?;
                Ok(vec![Arc::new(BinaryArray::from_iter_values(rows.iter()))])
            }
        }
    }

    /// The batch with the compared values that are not input columns after its columns.
    fn stored(&self, batch: &RecordBatch, compared: &[ArrayRef]) -> Result<RecordBatch> {
        if self.appended.is_empty() {
            return Ok(batch.clone());
        }
        let mut columns = batch.columns().to_vec();
        columns.extend(self.appended.iter().map(|&i| Arc::clone(&compared[i])));
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.stored_schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?)
    }
}

/// Whether values of the type are compared one by one, as [`value_eq`] does.
fn compares_directly(data_type: &DataType) -> bool {
    data_type.is_primitive()
        || matches!(
            data_type,
            DataType::Null
                | DataType::Boolean
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_)
        )
}

/// Whether row `i` of `a` and row `j` of `b`, arrays of one type that compares directly,
/// hold the same value, or `None` for a type that does not. Nulls are the same as each
/// other. Floating-point values are compared by their bits, which for keys have -0.0 made
/// 0.0.
fn value_eq(a: &dyn Array, i: usize, b: &dyn Array, j: usize) -> Option<bool> {
    fn both<T>(a: Option<T>, b: Option<T>, eq: impl FnOnce(T, T) -> bool) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => eq(a, b),
            _ => false,
        }
    }
    match (a.is_valid(i), b.is_valid(j)) {
        (true, true) => {}
        (false, false) => return Some(true),
        _ => return Some(false),
    }
    downcast_primitive_array!(
        a => Some(both(Some(a), b.as_any().downcast_ref(), |a, b| a.value(i).is_eq(b.value(j)))),
        DataType::Null => Some(true),
        DataType::Boolean => Some(both(a.as_boolean_opt(), b.as_boolean_opt(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::Utf8 => Some(both(a.as_string_opt::<i32>(), b.as_string_opt::<i32>(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::LargeUtf8 => Some(both(a.as_string_opt::<i64>(), b.as_string_opt::<i64>(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::Utf8View => Some(both(a.as_string_view_opt(), b.as_string_view_opt(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::Binary => Some(both(a.as_binary_opt::<i32>(), b.as_binary_opt::<i32>(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::LargeBinary => Some(both(a.as_binary_opt::<i64>(), b.as_binary_opt::<i64>(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::BinaryView => Some(both(a.as_binary_view_opt(), b.as_binary_view_opt(), |a, b| {
            a.value(i) == b.value(j)
        })),
        DataType::FixedSizeBinary(_) => Some(both(
            a.as_fixed_size_binary_opt(),
            b.as_fixed_size_binary_opt(),
            |a, b| a.value(i) == b.value(j)
        )),
        _ => None,
    )
}

/// Whether row `i` of the compared values `keys` of the batch being read has the key of
/// the row `best`, or `None` when the slot of `best` is missing or a key type does not
/// compare directly.
fn same_key(
    keys: &[ArrayRef],
    i: usize,
    best: RowRef,
    slots: &[Option<Slot>],
    columns: &[usize],
) -> Option<bool> {
    let j = best.row as usize;
    let slot = if best.slot == CURRENT {
        None
    } else {
        Some(slots.get(best.slot as usize)?.as_ref()?)
    };
    for (key, &c) in keys.iter().zip(columns) {
        let stored = match slot {
            Some(slot) => slot.batch.column(c).as_ref(),
            None => key.as_ref(),
        };
        if !value_eq(key.as_ref(), i, stored, j)? {
            return Some(false);
        }
    }
    Some(true)
}

struct FirstRows {
    input_schema: SchemaRef,
    layout: KeyLayout,
    order: Vec<Arc<dyn PhysicalExpr>>,
    /// The index of each key in `groups`, by the hash of the key.
    table: HashTable<u32>,
    /// The keys, in the order they were first read.
    groups: Vec<Group>,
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
    /// Encodes the compared key values of the rows written to disk, the same way for
    /// every file.
    key_converter: RowConverter,
    reservation: MemoryReservation,
    /// Whether the rows can be written to disk, which needs memory to sort the keys.
    can_spill: bool,
    /// The hash and the key of each row of the batch being read.
    hashes: Vec<u64>,
    row_groups: Vec<u32>,
}

impl FirstRows {
    fn try_new(
        keys: Vec<Arc<dyn PhysicalExpr>>,
        order: &LexOrdering,
        input_schema: &SchemaRef,
        reservation: MemoryReservation,
        can_spill: bool,
    ) -> Result<Self> {
        let layout = KeyLayout::try_new(keys, input_schema)?;
        let key_converter = RowConverter::new(
            layout
                .columns
                .iter()
                .map(|&c| SortField::new(layout.stored_schema.field(c).data_type().clone()))
                .collect(),
        )?;
        let order_fields = order_fields(order, input_schema)?;
        Ok(Self {
            input_schema: Arc::clone(input_schema),
            layout,
            order: order.iter().map(|sort| Arc::clone(&sort.expr)).collect(),
            table: HashTable::new(),
            groups: vec![],
            slots: vec![],
            free: vec![],
            dead: vec![],
            stored_rows: 0,
            stored_size: 0,
            order_converter: RowConverter::new(order_fields)?,
            key_converter,
            reservation,
            can_spill,
            hashes: vec![],
            row_groups: vec![],
        })
    }

    /// Reads the rows of a batch. Every row of the batch is held when this returns, also
    /// when it fails for lack of memory, so the rows held can still be output.
    fn insert(&mut self, batch: &RecordBatch) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let keys = self.layout.compared(batch)?;
        let order = evaluate(&self.order, batch)?;
        let rows = self.order_converter.convert_columns(&order)?;
        self.hashes.clear();
        self.hashes.resize(num_rows, 0);
        create_hashes(&keys, &KEY_HASH_STATE, &mut self.hashes)?;
        self.row_groups.clear();

        let Self {
            layout,
            table,
            groups,
            slots,
            dead,
            hashes,
            row_groups,
            ..
        } = self;
        for (i, &hash) in hashes.iter().enumerate() {
            let mut missing = false;
            let found = table
                .find(hash, |&g| {
                    let group = &groups[g as usize];
                    group.hash == hash
                        && same_key(&keys, i, group.best, &slots[..], &layout.columns)
                            .unwrap_or_else(|| {
                                missing = true;
                                false
                            })
                })
                .copied();
            if missing {
                return Err(internal_datafusion_err!(
                    "cannot compare first-row keys: missing slot or key type"
                ));
            }
            let row = RowRef {
                slot: CURRENT,
                row: i as u32,
            };
            let g = match found {
                Some(g) => {
                    let best = groups[g as usize].best;
                    let replace = if best.slot == CURRENT {
                        rows.row(i) < rows.row(best.row as usize)
                    } else {
                        let slot = slots[best.slot as usize]
                            .as_ref()
                            .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                        rows.row(i).data() < slot.order.get(best.row as usize)
                    };
                    if replace {
                        if best.slot != CURRENT {
                            let slot = slots[best.slot as usize].as_mut().ok_or_else(|| {
                                internal_datafusion_err!("missing first-row slot")
                            })?;
                            slot.live -= 1;
                            if slot.live == 0 {
                                dead.push(best.slot as usize);
                            }
                        }
                        groups[g as usize].best = row;
                    }
                    g
                }
                None => {
                    let g = u32::try_from(groups.len())
                        .map_err(|_| internal_datafusion_err!("too many first-row keys"))?;
                    groups.push(Group { hash, best: row });
                    table.insert_unique(hash, g, |&g| groups[g as usize].hash);
                    g
                }
            };
            row_groups.push(g);
        }

        // Store the rows of this batch that are the first row of their key: the whole
        // batch when they are at least half of it and it holds no buffers of other rows, or
        // else a copy of just those rows.
        let is_kept = |i: usize, g: u32, groups: &[Group]| {
            groups[g as usize].best
                == RowRef {
                    slot: CURRENT,
                    row: i as u32,
                }
        };
        let kept = self
            .row_groups
            .iter()
            .enumerate()
            .filter(|&(i, &g)| is_kept(i, g, &self.groups))
            .count();
        self.drop_dead_slots();
        if kept == 0 {
            return self.update_reservation();
        }
        let whole = 2 * kept >= num_rows && !holds_unused_buffers(batch);
        let slot_index = self.free_slot();
        let mut indices = Vec::with_capacity(if whole { 0 } else { kept });
        for (i, &g) in self.row_groups.iter().enumerate() {
            if is_kept(i, g, &self.groups) {
                let row = if whole { i } else { indices.len() };
                self.groups[g as usize].best = RowRef {
                    slot: slot_index as u32,
                    row: row as u32,
                };
                if !whole {
                    indices.push(i as u32);
                }
            }
        }
        let stored = self.layout.stored(batch, &keys)?;
        let slot = if whole {
            let values = (0..num_rows)
                .map(|i| rows.row(i).data())
                .collect::<Vec<_>>();
            Slot::new(stored, OrderValues::new(&values), kept)?
        } else {
            let values = indices
                .iter()
                .map(|&i| rows.row(i as usize).data())
                .collect::<Vec<_>>();
            let stored = take_record_batch(&stored, &UInt32Array::from(indices))?;
            Slot::new(stored, OrderValues::new(&values), kept)?
        };
        self.stored_rows += slot.batch.num_rows();
        self.stored_size += slot.size;
        self.slots[slot_index] = Some(slot);
        self.update_reservation()?;
        self.compact_slots_if_sparse()
    }

    fn slot(&self, index: u32) -> Result<&Slot> {
        self.slots
            .get(index as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))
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
        self.table = HashTable::new();
        self.groups = vec![];
        self.slots = vec![];
        self.free = vec![];
        self.dead = vec![];
        self.hashes = vec![];
        self.row_groups = vec![];
        self.stored_rows = 0;
        self.stored_size = 0;
        self.reservation.free();
    }

    /// Copies the kept rows into new slots when the stored rows that are not kept
    /// outnumber the kept rows, so that rows no longer kept do not hold memory. The slots
    /// are copied in turn, and each is dropped once its kept rows are copied.
    fn compact_slots_if_sparse(&mut self) -> Result<()> {
        let live = self.groups.len();
        if self.stored_rows <= 2 * live + COMPACT_ROWS {
            return Ok(());
        }
        let slot_count = self.slots.len();
        // Each copy is made while the slots it is copied from are held. It holds fewer than
        // `COMPACT_ROWS` kept rows plus the kept rows of one slot.
        let largest = self
            .slots
            .iter()
            .flatten()
            .map(|s| s.live)
            .max()
            .unwrap_or(0);
        let row_bytes = self.stored_size / self.stored_rows.max(1) + 1;
        // Without memory for the copy, the rows stay as they are.
        if self
            .reservation
            .try_grow(
                (COMPACT_ROWS + largest) * row_bytes
                    + live * size_of::<u32>()
                    + 2 * (slot_count + 1) * size_of::<usize>(),
            )
            .is_err()
        {
            return Ok(());
        }

        // The keys by the slot of their kept row.
        let mut starts = vec![0usize; slot_count + 1];
        for group in &self.groups {
            let start = starts
                .get_mut(group.best.slot as usize + 1)
                .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
            *start += 1;
        }
        for s in 0..slot_count {
            starts[s + 1] += starts[s];
        }
        let mut by_slot = vec![0u32; live];
        let mut next = starts[..slot_count].to_vec();
        for (g, group) in self.groups.iter().enumerate() {
            let s = group.best.slot as usize;
            by_slot[next[s]] = g as u32;
            next[s] += 1;
        }
        drop(next);

        let mut old = std::mem::take(&mut self.slots);
        let mut new_slots = Vec::new();
        let mut first = 0;
        for s in 0..slot_count {
            let (begin, end) = (starts[first], starts[s + 1]);
            if end - begin < COMPACT_ROWS && s + 1 < slot_count {
                continue;
            }
            if end > begin {
                let chunk = &by_slot[begin..end];
                let mut batches = Vec::new();
                let mut source_of_slot = vec![usize::MAX; s + 1 - first];
                let mut indices = Vec::with_capacity(chunk.len());
                let mut order = Vec::with_capacity(chunk.len());
                for &g in chunk {
                    let best = self.groups[g as usize].best;
                    let local = best.slot as usize - first;
                    let slot = old[best.slot as usize]
                        .as_ref()
                        .ok_or_else(|| internal_datafusion_err!("missing first-row slot"))?;
                    if source_of_slot[local] == usize::MAX {
                        source_of_slot[local] = batches.len();
                        batches.push(&slot.batch);
                    }
                    indices.push((source_of_slot[local], best.row as usize));
                    order.push(slot.order.get(best.row as usize));
                }
                let batch = interleave_record_batch(&batches, &indices)?;
                let slot = Slot::new(batch, OrderValues::new(&order), chunk.len())?;
                let index = new_slots.len() as u32;
                for (row, &g) in chunk.iter().enumerate() {
                    self.groups[g as usize].best = RowRef {
                        slot: index,
                        row: row as u32,
                    };
                }
                new_slots.push(Some(slot));
            }
            for slot in &mut old[first..=s] {
                *slot = None;
            }
            first = s + 1;
        }
        self.stored_rows = live;
        self.stored_size = new_slots.iter().flatten().map(|s| s.size).sum();
        self.slots = new_slots;
        self.free.clear();
        self.dead.clear();
        self.update_reservation()
    }

    fn memory_size(&self) -> usize {
        // Writing the rows to disk sorts the keys, so that memory is reserved while the
        // rows are held.
        let spill = if self.can_spill {
            self.groups.len() * size_of::<u32>()
        } else {
            0
        };
        self.stored_size
            + self.slots.capacity() * size_of::<Option<Slot>>()
            + (self.free.capacity() + self.dead.capacity()) * size_of::<usize>()
            + self.table.allocation_size()
            + self.groups.capacity() * size_of::<Group>()
            + self.hashes.capacity() * size_of::<u64>()
            + self.row_groups.capacity() * size_of::<u32>()
            + spill
    }

    fn update_reservation(&mut self) -> Result<()> {
        self.reservation.try_resize(self.memory_size())
    }

    /// The values of `columns` of the stored batches in the kept rows of `groups`.
    fn gather_columns(&self, groups: &[u32], columns: &[usize]) -> Result<Vec<ArrayRef>> {
        let mut batches = Vec::new();
        let mut source_of_slot = vec![usize::MAX; self.slots.len()];
        let mut indices = Vec::with_capacity(groups.len());
        for &g in groups {
            let best = self.groups[g as usize].best;
            let batch = &self.slot(best.slot)?.batch;
            let source = &mut source_of_slot[best.slot as usize];
            if *source == usize::MAX {
                *source = batches.len();
                batches.push(batch);
            }
            indices.push((*source, best.row as usize));
        }
        columns
            .iter()
            .map(|&c| {
                let arrays = batches
                    .iter()
                    .map(|batch| batch.column(c).as_ref())
                    .collect::<Vec<_>>();
                Ok(interleave(&arrays, &indices)?)
            })
            .collect()
    }

    /// The kept rows of the keys in `groups`, in that order.
    fn gather(&self, groups: &[u32]) -> Result<RecordBatch> {
        let columns = (0..self.input_schema.fields().len()).collect::<Vec<_>>();
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.input_schema),
            self.gather_columns(groups, &columns)?,
            &RecordBatchOptions::new().with_row_count(Some(groups.len())),
        )?)
    }

    /// Takes up to `batch_size` kept rows, starting at key `start`, in key order.
    fn output(&self, start: usize, batch_size: usize, schema: &SchemaRef) -> Result<RecordBatch> {
        let end = (start + batch_size).min(self.groups.len());
        let groups = (start as u32..end as u32).collect::<Vec<_>>();
        with_row_number(self.gather(&groups)?, schema)
    }

    /// The keys of `groups` encoded as bytes that are equal only for equal keys.
    fn encoded_keys(&self, groups: &[u32]) -> Result<BinaryArray> {
        let keys = self.gather_columns(groups, &self.layout.columns)?;
        let rows = self.key_converter.convert_columns(&keys)?;
        Ok(BinaryArray::from_iter_values(rows.iter()))
    }

    /// The keys in the order of a file written to disk: by hash, then by encoded key.
    fn run_order(&self) -> Result<Vec<u32>> {
        let mut order = (0..self.groups.len() as u32).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&g| self.groups[g as usize].hash);
        let mut start = 0;
        while start < order.len() {
            let hash = self.groups[order[start] as usize].hash;
            let end = start
                + order[start..]
                    .iter()
                    .take_while(|&&g| self.groups[g as usize].hash == hash)
                    .count();
            if end - start > 1 {
                let keys = self.encoded_keys(&order[start..end])?;
                let mut tied = (0..end - start).collect::<Vec<_>>();
                tied.sort_unstable_by(|&a, &b| keys.value(a).cmp(keys.value(b)));
                let groups = tied.iter().map(|&k| order[start + k]).collect::<Vec<_>>();
                order[start..end].copy_from_slice(&groups);
            }
            start = end;
        }
        Ok(order)
    }

    /// Writes the kept rows to a new file in [`Self::run_order`], with the hash, the
    /// encoded key and the encoded order of each as three more columns, and drops all rows
    /// and keys.
    fn spill(&mut self, manager: &SpillManager, batch_size: usize) -> Result<Option<SpilledRun>> {
        let keys = self.run_order()?;
        let row_bytes = self.stored_size / self.stored_rows.max(1) + 1;
        let least_bytes = (manager.schema().fields().len() * SPILL_BATCH_BYTES_PER_COLUMN)
            .clamp(MIN_SPILL_BATCH_BYTES, MAX_SPILL_BATCH_BYTES);
        let batch_bytes =
            (self.stored_size / SPILL_BATCHES_PER_FILE).clamp(least_bytes, MAX_SPILL_BATCH_BYTES);
        let chunk_rows = (batch_bytes / row_bytes).clamp(1, batch_size.max(1));
        let mut file = manager.create_in_progress_file("FirstRowPerKeyExec")?;
        let mut max_record_batch_memory = 0;
        for chunk in keys.chunks(chunk_rows) {
            let batch = self.gather(chunk)?;
            let mut order = Vec::with_capacity(chunk.len());
            for &g in chunk {
                let best = self.groups[g as usize].best;
                order.push(self.slot(best.slot)?.order.get(best.row as usize));
            }
            let mut columns = batch.columns().to_vec();
            columns.push(Arc::new(UInt64Array::from_iter_values(
                chunk.iter().map(|&g| self.groups[g as usize].hash),
            )));
            columns.push(Arc::new(self.encoded_keys(chunk)?));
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

/// A file of kept rows sorted by the hash of their key, then by key, with how its batches
/// were cut.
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

/// The schema of the rows written to disk: the input's fields, then the hash of the key,
/// the encoded key and the encoded order of each row.
fn run_schema(input_schema: &Schema) -> SchemaRef {
    let mut fields = input_schema.fields().to_vec();
    fields.push(Arc::new(Field::new(
        "__first_row_hash",
        DataType::UInt64,
        false,
    )));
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
            let keys = self.earlier_keys + self.state.groups.len();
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
        if !self.state.groups.is_empty() {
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
        let ordering = LexOrdering::new([fields - 3, fields - 2, fields - 1].map(|index| {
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
        let rows = indices.len();
        let columns = take_arrays(
            &batch.columns()[..fields - 3],
            &UInt32Array::from(indices),
            None,
        )?;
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
                                this.earlier_keys += this.state.groups.len();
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
                    if next < this.state.groups.len() {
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
            assert!(state.stored_rows <= 2 * state.groups.len() + COMPACT_ROWS);
            assert!(state.reservation.size() >= state.stored_size);
        }
        assert!(reclaimed, "no stored rows were released");
        let output = (0..state.groups.len())
            .step_by(4096)
            .map(|start| state.output(start, 4096, &schema()))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(kept(&output), expected(&input));
        Ok(())
    }

    #[test]
    fn test_run_order_sorts_keys_of_equal_hashes_by_key() -> Result<()> {
        use datafusion::execution::memory_pool::{MemoryPool, UnboundedMemoryPool};

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut state = FirstRows::try_new(
            vec![col("k", &schema())?],
            &order()?,
            &schema(),
            MemoryConsumer::new("test").register(&pool),
            true,
        )?;
        for batch in &batches(5_000, 500, 1000)? {
            state.insert(batch)?;
        }
        // Many keys share each hash, as distinct keys with equal hashes would.
        for (g, group) in state.groups.iter_mut().enumerate() {
            group.hash = (g % 3) as u64;
        }
        let order = state.run_order()?;
        assert_eq!(order.len(), state.groups.len());
        let keys = state.encoded_keys(&order)?;
        for i in 1..order.len() {
            let previous = (state.groups[order[i - 1] as usize].hash, keys.value(i - 1));
            let current = (state.groups[order[i] as usize].hash, keys.value(i));
            assert!(previous < current, "keys {} and {i} out of order", i - 1);
        }
        Ok(())
    }

    /// The batches with the key `k` as a dictionary, `kd`, after their columns.
    fn with_dictionary_key(batches: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
        let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let Some(first) = batches.first() else {
            return Ok(batches);
        };
        let mut fields = first.schema().fields().to_vec();
        fields.push(Arc::new(Field::new("kd", dictionary.clone(), true)));
        let schema = Arc::new(Schema::new(fields));
        batches
            .into_iter()
            .map(|batch| {
                let mut columns = batch.columns().to_vec();
                columns.push(cast(batch.column(0), &dictionary)?);
                Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
            })
            .collect()
    }

    #[tokio::test]
    async fn test_keys_of_every_layout() -> Result<()> {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let input = with_dictionary_key(with_payload(batches(60_000, 30_000, 1024)?, 300)?)?;
        let schema = input[0].schema();
        let k = col("k", &schema)?;
        let kd = col("kd", &schema)?;
        // Each list of keys groups the rows as `k` does: an input column twice, a value
        // computed from it, a type compared through its encoding, and both kinds together.
        let layouts: Vec<Vec<Arc<dyn PhysicalExpr>>> = vec![
            vec![Arc::clone(&k), Arc::clone(&k)],
            vec![datafusion::physical_expr::expressions::cast(
                Arc::clone(&k),
                &schema,
                DataType::Utf8,
            )?],
            vec![Arc::clone(&kd)],
            vec![Arc::clone(&kd), Arc::clone(&k)],
        ];
        let small = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024)))
            .build_arc()?;
        for keys in layouts {
            let exec = |source| -> Result<Arc<FirstRowPerKeyExec>> {
                Ok(Arc::new(
                    FirstRowPerKeyExec::try_new(
                        source,
                        keys.clone(),
                        order()?,
                        FirstRowMode::Final,
                        Some(Arc::new(Field::new("rn", DataType::Int32, false))),
                    )?
                    .with_min_spill_bytes(64 * 1024),
                ))
            };
            let source = MemorySourceConfig::try_new_exec(
                std::slice::from_ref(&input),
                Arc::clone(&schema),
                None,
            )?;
            let output = run(exec(source)?, &SessionContext::new()).await?;
            assert_eq!(kept(&output), expected(&input), "keys {keys:?}");

            let source = MemorySourceConfig::try_new_exec(
                std::slice::from_ref(&input),
                Arc::clone(&schema),
                None,
            )?;
            let spilling = exec(source)?;
            let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), Arc::clone(&small));
            let output = run(Arc::clone(&spilling) as Arc<dyn ExecutionPlan>, &ctx).await?;
            let metrics = spilling
                .metrics()
                .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
            assert!(spilled_runs(&metrics) >= 2, "keys {keys:?}: {metrics}");
            assert_first_rows(&input, &output)?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_float_keys_with_signed_zeros_are_one_key() -> Result<()> {
        use datafusion::arrow::array::{Float64Array, StructArray};
        use datafusion::arrow::datatypes::Int64Type;
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        // `x` takes 30,000 values, each in two rows; zero is 0.0 in one of its rows and -0.0
        // in the other. `sx` is a struct of `x`.
        let input = with_payload(batches(60_000, 30_000, 1024)?, 300)?;
        let x_field = Field::new("x", DataType::Float64, false);
        let mut fields = input[0].schema().fields().to_vec();
        fields.push(Arc::new(x_field.clone()));
        fields.push(Arc::new(Field::new(
            "sx",
            DataType::Struct(vec![x_field.clone()].into()),
            false,
        )));
        let schema = Arc::new(Schema::new(fields));
        let input = input
            .into_iter()
            .map(|batch| {
                let v = batch.column(2).as_primitive::<Int64Type>();
                let x = Arc::new(Float64Array::from_iter_values(v.values().iter().map(
                    |&v| {
                        let x = (v % 30_000) as f64;
                        if x == 0.0 && v / 30_000 == 1 { -0.0 } else { x }
                    },
                ))) as ArrayRef;
                let sx = Arc::new(StructArray::new(
                    vec![x_field.clone()].into(),
                    vec![Arc::clone(&x)],
                    None,
                )) as ArrayRef;
                let mut columns = batch.columns().to_vec();
                columns.push(x);
                columns.push(sx);
                Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let small = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024)))
            .build_arc()?;
        for key in ["x", "sx"] {
            for spill in [false, true] {
                let ctx = if spill {
                    SessionContext::new_with_config_rt(SessionConfig::new(), Arc::clone(&small))
                } else {
                    SessionContext::new()
                };
                let source = MemorySourceConfig::try_new_exec(
                    std::slice::from_ref(&input),
                    Arc::clone(&schema),
                    None,
                )?;
                let exec = Arc::new(
                    FirstRowPerKeyExec::try_new(
                        source,
                        vec![col(key, &schema)?],
                        order()?,
                        FirstRowMode::Final,
                        None,
                    )?
                    .with_min_spill_bytes(64 * 1024),
                );
                let output = run(Arc::clone(&exec) as Arc<dyn ExecutionPlan>, &ctx).await?;
                let rows: usize = output.iter().map(|b| b.num_rows()).sum();
                assert_eq!(rows, 30_000, "key {key}, spill {spill}");
                if spill {
                    let metrics = exec
                        .metrics()
                        .ok_or_else(|| internal_datafusion_err!("no metrics"))?;
                    assert!(spilled_runs(&metrics) >= 2, "key {key}: {metrics}");
                }
            }
        }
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
