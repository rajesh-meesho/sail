// SPDX-License-Identifier: Apache-2.0

//! Filters on the probe input of a partitioned hash join, from a summary of its build keys,
//! for distributed execution.
//!
//! In a job, the two inputs of a partitioned join are shuffled by different stages, so the
//! dynamic filter of the join cannot reach the scan of its probe input.
//! [`JoinFilterSummaryExec`] reads every build row and emits one row with the bounds of each
//! key, its distinct values when they are few, and a Bloom filter of the keys taken together.
//! [`JoinFilterExec`] reads that row in each task of the probe input, waiting for it before its
//! first input row up to a limit, and drops the rows whose keys cannot find a match. It also updates a dynamic filter
//! that the probe scan holds, with the bounds and the values, so that the scan can skip files
//! and row groups.

use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BooleanArray, ListArray, RecordBatch, UInt64Array,
};
use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
use datafusion::arrow::compute::{and, filter_record_batch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::hash_utils::create_hashes;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{Accumulator, Operator};
use datafusion::physical_expr::expressions::{
    BinaryExpr, DynamicFilterPhysicalExpr, InListExpr, lit,
};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter_pushdown::{
    ChildFilterDescription, ChildPushdownResult, FilterDescription, FilterPushdownPhase,
    FilterPushdownPropagation,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time,
};
use datafusion::physical_plan::repartition::REPARTITION_RANDOM_STATE;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    apply_expression_roots, collect, execute_stream,
};
use datafusion_common::{DataFusionError, Result, ScalarValue, internal_err};
use futures::StreamExt;
use futures::future::BoxFuture;
use hashbrown::HashSet;
use parquet::bloom_filter::Sbbf;
use sail_common_datafusion::min_max::common::{MaxAccumulator, MinAccumulator};
use tokio::sync::OnceCell;

use crate::memory_size::batch_memory_size;

/// The column of [`JoinFilterSummaryExec`] with the number of build rows.
const ROWS_COLUMN: &str = "rows";

/// The column of [`JoinFilterSummaryExec`] with the Bloom filter of the build keys.
const BLOOM_FILTER_COLUMN: &str = "bloom_filter";

/// The false positive rate that the Bloom filter of the build keys is folded to.
const BLOOM_FILTER_FPP: f64 = 0.01;

/// The highest false positive rate of a Bloom filter that the summary keeps. A filter reaches it
/// when the build has many more distinct keys than the filter is sized for.
const MAX_BLOOM_FILTER_FPP: f64 = 0.5;

/// What [`JoinFilterSummaryExec`] keeps of the distinct build keys. A key with more than
/// `max_values` distinct values, or values of more than `max_bytes`, gets no list of them. The
/// Bloom filter of the keys is sized for `bloom_values` distinct keys, and is left out when that
/// is zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JoinFilterValueLimits {
    pub max_values: usize,
    pub max_bytes: usize,
    pub bloom_values: usize,
}

fn key_names(keys: &[Arc<dyn PhysicalExpr>]) -> String {
    keys.iter()
        .map(|key| key.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The schema of a summary: the number of rows, then the minimum, the maximum and the
/// distinct values of each key, then the Bloom filter of the keys. A bound is null when no row
/// has a non-null key. The values are null when they pass a limit. Every column is null when
/// the input has more rows or bytes than the summary reads.
fn summary_schema(key_types: &[DataType]) -> SchemaRef {
    let mut fields = vec![Field::new(ROWS_COLUMN, DataType::UInt64, true)];
    for (i, data_type) in key_types.iter().enumerate() {
        fields.push(Field::new(format!("min_{i}"), data_type.clone(), true));
        fields.push(Field::new(format!("max_{i}"), data_type.clone(), true));
        fields.push(Field::new(
            format!("values_{i}"),
            DataType::List(Arc::new(Field::new_list_field(data_type.clone(), true))),
            true,
        ));
    }
    fields.push(Field::new(BLOOM_FILTER_COLUMN, DataType::Binary, true));
    Arc::new(Schema::new(fields))
}

/// Emits one row that summarizes the join keys of all input rows (see [`summary_schema`]).
#[derive(Debug, Clone)]
pub struct JoinFilterSummaryExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    limits: JoinFilterValueLimits,
    max_input_rows: usize,
    max_input_bytes: usize,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl JoinFilterSummaryExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        keys: Vec<Arc<dyn PhysicalExpr>>,
        limits: JoinFilterValueLimits,
    ) -> Result<Self> {
        if keys.is_empty() {
            return internal_err!("a join filter summary needs at least one key");
        }
        let input_schema = input.schema();
        let key_types = keys
            .iter()
            .map(|key| key.data_type(&input_schema))
            .collect::<Result<Vec<_>>>()?;
        let schema = summary_schema(&key_types);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            keys,
            limits,
            max_input_rows: usize::MAX,
            max_input_bytes: usize::MAX,
            schema,
            properties,
        })
    }

    /// Sets the most rows and bytes that the summary reads of its input. At the batch that
    /// exceeds either, the summary stops and summarizes nothing, so that the join filter keeps
    /// every row: the statistics that admitted the join filter may be far below the real build
    /// input. Without it, the summary reads all of its input.
    pub fn with_max_input(mut self, max_input_rows: usize, max_input_bytes: usize) -> Self {
        self.max_input_rows = max_input_rows;
        self.max_input_bytes = max_input_bytes;
        self
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn keys(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.keys
    }

    pub fn limits(&self) -> JoinFilterValueLimits {
        self.limits
    }

    pub fn max_input_rows(&self) -> usize {
        self.max_input_rows
    }

    pub fn max_input_bytes(&self) -> usize {
        self.max_input_bytes
    }
}

impl DisplayAs for JoinFilterSummaryExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "JoinFilterSummaryExec: keys=[{}], max_values={}, max_bytes={}, bloom_values={}, max_input_rows={}, max_input_bytes={}",
            key_names(&self.keys),
            self.limits.max_values,
            self.limits.max_bytes,
            self.limits.bloom_values,
            self.max_input_rows,
            self.max_input_bytes
        )
    }
}

impl ExecutionPlan for JoinFilterSummaryExec {
    fn name(&self) -> &'static str {
        "JoinFilterSummaryExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.keys.iter(), f)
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

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("{} requires exactly one child", self.name());
        };
        Ok(Arc::new(
            Self::try_new(Arc::clone(input), self.keys.clone(), self.limits)?
                .with_max_input(self.max_input_rows, self.max_input_bytes),
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("{} has one partition, not {partition}", self.name());
        }
        let input = Arc::clone(&self.input);
        let keys = self.keys.clone();
        let limits = self.limits;
        let (max_input_rows, max_input_bytes) = (self.max_input_rows, self.max_input_bytes);
        let schema = self.schema();
        let output = futures::stream::once(async move {
            let input_schema = input.schema();
            let mut summaries = keys
                .iter()
                .map(|key| KeySummary::try_new(&key.data_type(&input_schema)?, limits))
                .collect::<Result<Vec<_>>>()?;
            let mut bloom_filter = if limits.bloom_values > 0 {
                Some(KeysBloomFilter::try_new(limits.bloom_values)?)
            } else {
                None
            };
            let (mut rows, mut bytes) = (0usize, 0usize);
            let mut stream = execute_stream(input, context)?;
            while let Some(batch) = stream.next().await {
                let batch = batch?;
                rows += batch.num_rows();
                bytes = bytes.saturating_add(batch_memory_size(&batch));
                if rows > max_input_rows || bytes > max_input_bytes {
                    log::debug!(
                        "join filter summary on {}: stops after {rows} build rows and {bytes} bytes",
                        key_names(&keys)
                    );
                    return stopped_summary_batch(&schema);
                }
                let values = evaluate_keys(&keys, &batch)?;
                for (values, summary) in values.iter().zip(summaries.iter_mut()) {
                    summary.update(values)?;
                }
                if let Some(bloom_filter) = &mut bloom_filter {
                    bloom_filter.insert(&values, batch.num_rows())?;
                }
            }
            log::debug!(
                "join filter summary on {}: {rows} build rows and {bytes} bytes",
                key_names(&keys)
            );
            let bloom_filter = bloom_filter.map(KeysBloomFilter::finish).transpose()?;
            summary_batch(
                Arc::clone(&schema),
                rows as u64,
                summaries,
                bloom_filter.flatten(),
            )
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            output,
        )))
    }
}

/// The bounds and the distinct values of one key.
struct KeySummary {
    min: MinAccumulator,
    max: MaxAccumulator,
    values: Option<KeyValues>,
}

impl KeySummary {
    fn try_new(data_type: &DataType, limits: JoinFilterValueLimits) -> Result<Self> {
        let values = if limits.max_values > 0 {
            Some(KeyValues {
                converter: RowConverter::new(vec![SortField::new(data_type.clone())])?,
                rows: HashSet::new(),
                bytes: 0,
                limits,
            })
        } else {
            None
        };
        Ok(Self {
            min: MinAccumulator::try_new(data_type)?,
            max: MaxAccumulator::try_new(data_type)?,
            values,
        })
    }

    fn update(&mut self, values: &ArrayRef) -> Result<()> {
        self.min.update_batch(std::slice::from_ref(values))?;
        self.max.update_batch(std::slice::from_ref(values))?;
        if let Some(distinct) = &mut self.values
            && !distinct.insert(values)?
        {
            self.values = None;
        }
        Ok(())
    }
}

/// The distinct non-null values of a key, in the row format.
struct KeyValues {
    converter: RowConverter,
    rows: HashSet<Box<[u8]>>,
    bytes: usize,
    limits: JoinFilterValueLimits,
}

impl KeyValues {
    /// Adds the values, and returns whether they stay within the limits.
    fn insert(&mut self, values: &ArrayRef) -> Result<bool> {
        let rows = self
            .converter
            .convert_columns(std::slice::from_ref(values))?;
        let nulls = values.logical_nulls();
        for (i, row) in rows.iter().enumerate() {
            if nulls.as_ref().is_some_and(|nulls| nulls.is_null(i)) {
                continue;
            }
            let row = row.as_ref();
            if self.rows.contains(row) {
                continue;
            }
            self.bytes += row.len();
            if self.rows.len() >= self.limits.max_values || self.bytes > self.limits.max_bytes {
                return Ok(false);
            }
            self.rows.insert(row.into());
        }
        Ok(true)
    }

    fn finish(self) -> Result<ArrayRef> {
        let parser = self.converter.parser();
        let mut arrays = self
            .converter
            .convert_rows(self.rows.iter().map(|row| parser.parse(row)))?;
        match arrays.pop() {
            Some(array) if arrays.is_empty() => Ok(array),
            _ => internal_err!("the values of a join key must be one column"),
        }
    }
}

fn evaluate_keys(keys: &[Arc<dyn PhysicalExpr>], batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
    keys.iter()
        .map(|key| key.evaluate(batch)?.into_array(batch.num_rows()))
        .collect()
}

/// The hashes of the keys of each row, which every process computes alike.
fn hash_keys(keys: &[ArrayRef], num_rows: usize, hashes: &mut Vec<u64>) -> Result<()> {
    hashes.clear();
    hashes.resize(num_rows, 0);
    create_hashes(keys, REPARTITION_RANDOM_STATE.random_state(), hashes)?;
    Ok(())
}

/// A Bloom filter of the keys of the rows whose keys are all non-null, by their hashes.
struct KeysBloomFilter {
    filter: Sbbf,
    hashes: Vec<u64>,
}

impl KeysBloomFilter {
    fn try_new(values: usize) -> Result<Self> {
        Ok(Self {
            filter: Sbbf::new_with_ndv_fpp(values as u64, BLOOM_FILTER_FPP)?,
            hashes: vec![],
        })
    }

    fn insert(&mut self, keys: &[ArrayRef], num_rows: usize) -> Result<()> {
        hash_keys(keys, num_rows, &mut self.hashes)?;
        let nulls = keys.iter().fold(None, |nulls: Option<NullBuffer>, key| {
            NullBuffer::union(nulls.as_ref(), key.logical_nulls().as_ref())
        });
        for (i, &hash) in self.hashes.iter().enumerate() {
            if nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i)) {
                self.filter.insert_hash(hash);
            }
        }
        Ok(())
    }

    /// The bits of the filter, folded to the target rate, or none when the rate is too high.
    fn finish(mut self) -> Result<Option<Vec<u8>>> {
        self.filter.fold_to_target_fpp(BLOOM_FILTER_FPP);
        if self.filter.estimated_fpp() > MAX_BLOOM_FILTER_FPP {
            log::debug!(
                "join filter summary: the Bloom filter has too many keys for its size, and is left out"
            );
            return Ok(None);
        }
        let mut bytes = vec![];
        self.filter.write_bitset(&mut bytes)?;
        Ok(Some(bytes))
    }
}

/// The summary of an input with more rows or bytes than the summary reads, with every column
/// null.
fn stopped_summary_batch(schema: &SchemaRef) -> Result<RecordBatch> {
    let columns = schema
        .fields()
        .iter()
        .map(|field| datafusion::arrow::array::new_null_array(field.data_type(), 1))
        .collect();
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

fn summary_batch(
    schema: SchemaRef,
    rows: u64,
    summaries: Vec<KeySummary>,
    bloom_filter: Option<Vec<u8>>,
) -> Result<RecordBatch> {
    let mut columns: Vec<ArrayRef> = vec![Arc::new(UInt64Array::from(vec![rows]))];
    for (i, mut summary) in summaries.into_iter().enumerate() {
        columns.push(summary.min.evaluate()?.to_array()?);
        columns.push(summary.max.evaluate()?.to_array()?);
        let field = schema.field(3 * i + 3);
        let DataType::List(item) = field.data_type() else {
            return internal_err!("the values of a join key must be a list");
        };
        let values: ArrayRef = match summary.values {
            Some(values) => {
                let values = values.finish()?;
                Arc::new(ListArray::try_new(
                    Arc::clone(item),
                    OffsetBuffer::from_lengths([values.len()]),
                    values,
                    None,
                )?)
            }
            None => datafusion::arrow::array::new_null_array(field.data_type(), 1),
        };
        columns.push(values);
    }
    columns.push(Arc::new(BinaryArray::from(vec![bloom_filter.as_deref()])));
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// The probe rows that may find a match, from the summary of the build keys.
#[derive(Debug, Clone)]
enum JoinFilterPredicate {
    /// No probe row can find a match: the build has no rows, or a key that is null in every
    /// row.
    Nothing,
    /// Every probe row may find a match: the summary stopped reading its input.
    Everything,
    /// The probe rows for which the predicate is true, and whose keys the Bloom filter may
    /// contain when there is one. The scan gets the predicate.
    Rows {
        predicate: Arc<dyn PhysicalExpr>,
        bloom_filter: Option<Arc<Sbbf>>,
    },
}

/// Drops the input rows whose keys cannot match a build row of a join, from the rows that
/// the second child emits (see [`JoinFilterSummaryExec`]). The join must not emit probe
/// rows without a match, and its keys must not match nulls.
///
/// Each partition waits for the summary before its first input row, up to the longest wait.
/// It then updates the dynamic filter, which the scan of the input may hold too. After that
/// wait, it emits the input rows as they come, and filters them from the first batch after the
/// summary arrives.
#[derive(Debug)]
pub struct JoinFilterExec {
    input: Arc<dyn ExecutionPlan>,
    summary: Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    filter: Arc<dyn PhysicalExpr>,
    max_wait: Duration,
    predicate: Arc<OnceCell<JoinFilterPredicate>>,
    metrics: ExecutionPlanMetricsSet,
}

impl JoinFilterExec {
    /// Creates the operator with a new dynamic filter over the keys.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        summary: Arc<dyn ExecutionPlan>,
        keys: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Self> {
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(keys.clone(), lit(true)));
        Self::try_new_with_filter(input, summary, keys, filter)
    }

    /// Creates the operator with the dynamic filter that it updates, which must have been
    /// created over the keys.
    pub fn try_new_with_filter(
        input: Arc<dyn ExecutionPlan>,
        summary: Arc<dyn ExecutionPlan>,
        keys: Vec<Arc<dyn PhysicalExpr>>,
        filter: Arc<dyn PhysicalExpr>,
    ) -> Result<Self> {
        if summary.output_partitioning().partition_count() != 1 {
            return internal_err!("a join filter needs the summary in one partition");
        }
        let summary_schema = summary.schema();
        if summary_schema.fields().len() != 2 + 3 * keys.len() {
            return internal_err!(
                "a join filter over {} keys needs {} summary columns, found {}",
                keys.len(),
                2 + 3 * keys.len(),
                summary_schema.fields().len()
            );
        }
        // The bounds and the values compare with the keys without a cast.
        let input_schema = input.schema();
        for (i, key) in keys.iter().enumerate() {
            let key_type = key.data_type(&input_schema)?;
            let build_type = summary_schema.field(3 * i + 1).data_type();
            if &key_type != build_type {
                return internal_err!(
                    "a join filter key of type {key_type} needs a build key of the same type, found {build_type}"
                );
            }
        }
        if filter.downcast_ref::<DynamicFilterPhysicalExpr>().is_none() {
            return internal_err!("a join filter needs a dynamic filter, found {filter}");
        }
        // The predicate that the operator stores in the filter is over its keys.
        if !filter.children().into_iter().eq(keys.iter()) {
            return internal_err!("a join filter needs a dynamic filter over its keys");
        }
        Ok(Self {
            input,
            summary,
            keys,
            filter,
            max_wait: Duration::ZERO,
            predicate: Arc::new(OnceCell::new()),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Sets the longest time that each partition waits for the summary before it reads its
    /// input. Without it, a partition reads its input at once.
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.max_wait = max_wait;
        self
    }

    pub fn max_wait(&self) -> Duration {
        self.max_wait
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn summary(&self) -> &Arc<dyn ExecutionPlan> {
        &self.summary
    }

    pub fn keys(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.keys
    }

    pub fn filter(&self) -> &Arc<dyn PhysicalExpr> {
        &self.filter
    }
}

impl DisplayAs for JoinFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "JoinFilterExec: keys=[{}], max_wait={}ms",
            key_names(&self.keys),
            self.max_wait.as_millis()
        )
    }
}

impl ExecutionPlan for JoinFilterExec {
    fn name(&self) -> &'static str {
        "JoinFilterExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input, &self.summary]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.keys.iter(), f)
    }

    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        vec![Arc::clone(&self.filter)]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true, false]
    }

    /// Filters from above reach the input, whose rows this node only drops.
    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &datafusion::common::config::ConfigOptions,
    ) -> Result<FilterDescription> {
        Ok(FilterDescription::new()
            .with_child(ChildFilterDescription::from_child(
                &parent_filters,
                &self.input,
            )?)
            .with_child(ChildFilterDescription::all_unsupported(&parent_filters)))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &datafusion::common::config::ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        Ok(FilterPushdownPropagation::if_any(child_pushdown_result))
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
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
        let [input, summary] = children.as_slice() else {
            return internal_err!("{} requires exactly two children", self.name());
        };
        Ok(Arc::new(
            Self::try_new_with_filter(
                Arc::clone(input),
                Arc::clone(summary),
                self.keys.clone(),
                Arc::clone(&self.filter),
            )?
            .with_max_wait(self.max_wait),
        ))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let summary = Arc::clone(&self.summary);
        let keys = self.keys.clone();
        let filter = Arc::clone(&self.filter);
        let cell = Arc::clone(&self.predicate);
        let schema = self.input.schema();
        let summary_context = Arc::clone(&context);
        let predicate: BoxFuture<'static, Result<JoinFilterPredicate>> = Box::pin(async move {
            let predicate = cell
                .get_or_try_init(|| async {
                    let batches = collect(summary, summary_context).await?;
                    let predicate = join_filter_predicate(&batches, &keys, &schema)?;
                    let dynamic = filter
                        .downcast_ref::<DynamicFilterPhysicalExpr>()
                        .ok_or_else(|| {
                            DataFusionError::Internal("a join filter needs a dynamic filter".into())
                        })?;
                    dynamic.update(match &predicate {
                        JoinFilterPredicate::Nothing => lit(false),
                        JoinFilterPredicate::Everything => lit(true),
                        JoinFilterPredicate::Rows { predicate, .. } => Arc::clone(predicate),
                    })?;
                    dynamic.mark_complete();
                    Ok::<_, DataFusionError>(predicate)
                })
                .await?;
            Ok(predicate.clone())
        });
        // The input is executed before it is read, so that dropping it releases the inputs it
        // reads from other stages even when no row can match.
        let input = self.input.execute(partition, context)?;
        let probe = Probe {
            state: ProbeState::Waiting(predicate, input),
            keys: self.keys.clone(),
            max_wait: self.max_wait,
            hashes: vec![],
            baseline: BaselineMetrics::new(&self.metrics, partition),
            wait_time: MetricBuilder::new(&self.metrics)
                .subset_time("summary_wait_time", partition),
            input_rows: MetricBuilder::new(&self.metrics).counter("input_rows", partition),
            unfiltered_rows: MetricBuilder::new(&self.metrics)
                .counter("unfiltered_rows", partition),
        };
        let output = futures::stream::unfold(probe, |mut probe| async move {
            let batch = probe.next().await?;
            Some((batch, probe))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            output,
        )))
    }
}

/// The state of a partition of [`JoinFilterExec`].
enum ProbeState {
    /// The summary is pending, and the input is not read yet.
    Waiting(
        BoxFuture<'static, Result<JoinFilterPredicate>>,
        SendableRecordBatchStream,
    ),
    /// The summary is pending, and the input rows are emitted as they come.
    Reading(
        BoxFuture<'static, Result<JoinFilterPredicate>>,
        SendableRecordBatchStream,
    ),
    /// The input rows are emitted as they come, since every row may find a match.
    Passing(SendableRecordBatchStream),
    /// The input rows are filtered.
    Filtering {
        predicate: Arc<dyn PhysicalExpr>,
        bloom_filter: Option<Arc<Sbbf>>,
        input: SendableRecordBatchStream,
    },
    Done,
}

/// What a partition that reads its input before the summary receives first.
enum ProbeEvent {
    Summary(Result<JoinFilterPredicate>),
    Batch(Option<Result<RecordBatch>>),
}

struct Probe {
    state: ProbeState,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    max_wait: Duration,
    hashes: Vec<u64>,
    baseline: BaselineMetrics,
    /// The time spent waiting for the summary before reading the input.
    wait_time: Time,
    input_rows: Count,
    /// The input rows emitted without a filter: before the summary arrived, or after a summary
    /// that stopped reading its input.
    unfiltered_rows: Count,
}

impl Probe {
    async fn next(&mut self) -> Option<Result<RecordBatch>> {
        loop {
            match std::mem::replace(&mut self.state, ProbeState::Done) {
                ProbeState::Waiting(mut summary, input) => {
                    let predicate = {
                        let _timer = self.wait_time.timer();
                        tokio::time::timeout(self.max_wait, summary.as_mut())
                            .await
                            .ok()
                    };
                    match predicate {
                        Some(Ok(predicate)) => self.start(predicate, input),
                        Some(Err(e)) => return Some(Err(e)),
                        None => self.state = ProbeState::Reading(summary, input),
                    }
                }
                ProbeState::Reading(mut summary, mut input) => {
                    // The summary comes first when both are ready, so that filtering starts
                    // as early as it can.
                    let event = tokio::select! {
                        biased;
                        predicate = summary.as_mut() => ProbeEvent::Summary(predicate),
                        batch = input.next() => ProbeEvent::Batch(batch),
                    };
                    match event {
                        ProbeEvent::Summary(Ok(predicate)) => self.start(predicate, input),
                        ProbeEvent::Summary(Err(e)) => return Some(Err(e)),
                        // The summary is dropped when the input ends first, so that the stage
                        // it reads is released.
                        ProbeEvent::Batch(None) => return None,
                        ProbeEvent::Batch(Some(batch)) => {
                            self.state = ProbeState::Reading(summary, input);
                            if let Ok(batch) = &batch {
                                self.input_rows.add(batch.num_rows());
                                self.unfiltered_rows.add(batch.num_rows());
                                self.baseline.record_output(batch.num_rows());
                            }
                            return Some(batch);
                        }
                    }
                }
                ProbeState::Filtering {
                    predicate,
                    bloom_filter,
                    mut input,
                } => {
                    let batch = match input.next().await? {
                        Ok(batch) => batch,
                        Err(e) => return Some(Err(e)),
                    };
                    let filtered = self.filter(&predicate, bloom_filter.as_deref(), &batch);
                    self.state = ProbeState::Filtering {
                        predicate,
                        bloom_filter,
                        input,
                    };
                    match filtered {
                        Ok(batch) if batch.num_rows() == 0 => continue,
                        result => return Some(result),
                    }
                }
                ProbeState::Passing(mut input) => {
                    let batch = input.next().await?;
                    self.state = ProbeState::Passing(input);
                    if let Ok(batch) = &batch {
                        self.input_rows.add(batch.num_rows());
                        self.unfiltered_rows.add(batch.num_rows());
                        self.baseline.record_output(batch.num_rows());
                    }
                    return Some(batch);
                }
                ProbeState::Done => return None,
            }
        }
    }

    /// Filters the input with the predicate from the summary. The input is dropped when no
    /// row can match, so that the inputs it reads from other stages are released.
    fn start(&mut self, predicate: JoinFilterPredicate, input: SendableRecordBatchStream) {
        self.state = match predicate {
            JoinFilterPredicate::Nothing => ProbeState::Done,
            JoinFilterPredicate::Everything => ProbeState::Passing(input),
            JoinFilterPredicate::Rows {
                predicate,
                bloom_filter,
            } => ProbeState::Filtering {
                predicate,
                bloom_filter,
                input,
            },
        };
    }

    fn filter(
        &mut self,
        predicate: &Arc<dyn PhysicalExpr>,
        bloom_filter: Option<&Sbbf>,
        batch: &RecordBatch,
    ) -> Result<RecordBatch> {
        self.input_rows.add(batch.num_rows());
        let _timer = self.baseline.elapsed_compute().timer();
        let mut mask = predicate
            .evaluate(batch)?
            .into_array(batch.num_rows())?
            .as_boolean_opt()
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Internal("a join filter predicate must be boolean".into())
            })?;
        if let Some(bloom_filter) = bloom_filter {
            let values = evaluate_keys(&self.keys, batch)?;
            hash_keys(&values, batch.num_rows(), &mut self.hashes)?;
            let found = BooleanArray::new(bloom_filter.check_hashes(&self.hashes), None);
            mask = and(&mask, &found)?;
        }
        let batch = filter_record_batch(batch, &mask)?;
        self.baseline.record_output(batch.num_rows());
        Ok(batch)
    }
}

/// The predicate over the probe keys for the summary row. A probe row may find a match only
/// if each key is within the bounds of that build key and among its values when the summary
/// has them, and if the Bloom filter may contain its keys. The Bloom filter is used when a key
/// has no values or there are several keys, since the values of each key alone do not tell
/// which combinations of them the build has.
fn join_filter_predicate(
    batches: &[RecordBatch],
    keys: &[Arc<dyn PhysicalExpr>],
    schema: &Schema,
) -> Result<JoinFilterPredicate> {
    let mut summaries = batches.iter().filter(|batch| batch.num_rows() > 0);
    let (Some(summary), None) = (summaries.next(), summaries.next()) else {
        return internal_err!("a join filter needs one summary batch");
    };
    if summary.num_rows() != 1 {
        return internal_err!("a join filter needs one summary row");
    }
    let Some(rows) = summary
        .column(0)
        .as_primitive_opt::<datafusion::arrow::datatypes::UInt64Type>()
    else {
        return internal_err!("the first summary column must be the number of rows");
    };
    if rows.is_null(0) {
        return Ok(JoinFilterPredicate::Everything);
    }
    if rows.value(0) == 0 {
        return Ok(JoinFilterPredicate::Nothing);
    }
    let mut conjuncts: Vec<Arc<dyn PhysicalExpr>> = vec![];
    let mut use_bloom_filter = keys.len() > 1;
    for (i, key) in keys.iter().enumerate() {
        let min = ScalarValue::try_from_array(summary.column(3 * i + 1), 0)?;
        let max = ScalarValue::try_from_array(summary.column(3 * i + 2), 0)?;
        if min.is_null() || max.is_null() {
            return Ok(JoinFilterPredicate::Nothing);
        }
        conjuncts.push(Arc::new(BinaryExpr::new(
            Arc::clone(key),
            Operator::GtEq,
            lit(min),
        )));
        conjuncts.push(Arc::new(BinaryExpr::new(
            Arc::clone(key),
            Operator::LtEq,
            lit(max),
        )));
        let lists = summary.column(3 * i + 3).as_list::<i32>();
        if lists.is_null(0) {
            use_bloom_filter = true;
            continue;
        }
        conjuncts.push(Arc::new(InListExpr::try_new_from_array(
            Arc::clone(key),
            lists.value(0),
            false,
            schema,
        )?));
    }
    let bloom_filter = summary.column(3 * keys.len() + 1).as_binary::<i32>();
    let bloom_filter = (use_bloom_filter && bloom_filter.is_valid(0))
        .then(|| bloom_filter.value(0))
        .filter(|bytes| !bytes.is_empty())
        .map(|bytes| Arc::new(Sbbf::new(bytes)));
    Ok(JoinFilterPredicate::Rows {
        predicate: datafusion::physical_expr::utils::conjunction(conjuncts),
        bloom_filter,
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{Int64Type, UInt64Type};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::test::TestMemoryExec;
    use datafusion::physical_plan::test::exec::MockExec;
    use datafusion::prelude::SessionContext;

    use super::*;

    /// A wait long enough for a summary from memory, so that a test sees filtered rows only.
    const WAIT: Duration = Duration::from_secs(60);

    const LIMITS: JoinFilterValueLimits = JoinFilterValueLimits {
        max_values: 10,
        max_bytes: 1024,
        bloom_values: 1000,
    };

    fn int_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]))
    }

    fn ints(values: Vec<Option<i64>>) -> RecordBatch {
        RecordBatch::try_new(int_schema(), vec![Arc::new(Int64Array::from(values))]).unwrap()
    }

    fn key() -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new("k", 0))
    }

    fn summary(
        partitions: Vec<Vec<RecordBatch>>,
        limits: JoinFilterValueLimits,
    ) -> Arc<dyn ExecutionPlan> {
        let input = TestMemoryExec::try_new_exec(&partitions, int_schema(), None).unwrap();
        Arc::new(JoinFilterSummaryExec::try_new(input, vec![key()], limits).unwrap())
    }

    async fn summary_row(summary: Arc<dyn ExecutionPlan>) -> RecordBatch {
        let batches = collect(summary, SessionContext::new().task_ctx())
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        batches.into_iter().find(|b| b.num_rows() == 1).unwrap()
    }

    fn sorted_ints(values: &dyn Array) -> Vec<i64> {
        let mut values = values.as_primitive::<Int64Type>().values().to_vec();
        values.sort_unstable();
        values
    }

    async fn probe_keys(
        input: Arc<dyn ExecutionPlan>,
        summary: Arc<dyn ExecutionPlan>,
    ) -> (Vec<Option<i64>>, Arc<dyn PhysicalExpr>) {
        let exec = Arc::new(
            JoinFilterExec::try_new(input, summary, vec![key()])
                .unwrap()
                .with_max_wait(WAIT),
        );
        let filter = Arc::clone(exec.filter());
        let batches = collect(exec, SessionContext::new().task_ctx())
            .await
            .unwrap();
        let keys = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect();
        (keys, filter)
    }

    #[tokio::test]
    async fn the_summary_has_the_bounds_and_the_distinct_values_of_each_key() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        let batch = |k: Vec<Option<i64>>, s: Vec<Option<&str>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(k)),
                    Arc::new(StringArray::from(s)),
                ],
            )
            .unwrap()
        };
        let partitions = vec![
            vec![batch(
                vec![Some(3), None, Some(1)],
                vec![Some("b"), Some("a"), None],
            )],
            vec![batch(vec![Some(3)], vec![Some("c")])],
        ];
        let input = TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None).unwrap();
        let keys: Vec<Arc<dyn PhysicalExpr>> = vec![key(), Arc::new(Column::new("s", 1))];
        let row = summary_row(Arc::new(
            JoinFilterSummaryExec::try_new(input, keys, LIMITS).unwrap(),
        ))
        .await;
        assert_eq!(row.column(0).as_primitive::<UInt64Type>().value(0), 4);
        assert_eq!(row.column(1).as_primitive::<Int64Type>().value(0), 1);
        assert_eq!(row.column(2).as_primitive::<Int64Type>().value(0), 3);
        assert_eq!(
            sorted_ints(row.column(3).as_list::<i32>().value(0).as_ref()),
            vec![1, 3]
        );
        assert_eq!(row.column(4).as_string::<i32>().value(0), "a");
        assert_eq!(row.column(5).as_string::<i32>().value(0), "c");
        let strings = row.column(6).as_list::<i32>().value(0);
        let mut strings = strings
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect::<Vec<_>>();
        strings.sort_unstable();
        assert_eq!(strings, vec!["a", "b", "c"]);
    }

    #[tokio::test]
    async fn the_summary_drops_the_values_over_a_limit() {
        let partitions = vec![vec![ints(vec![Some(1), Some(2), Some(3)])]];
        for limits in [
            JoinFilterValueLimits {
                max_values: 2,
                ..LIMITS
            },
            JoinFilterValueLimits {
                max_bytes: 4,
                ..LIMITS
            },
        ] {
            let row = summary_row(summary(partitions.clone(), limits)).await;
            assert_eq!(row.column(1).as_primitive::<Int64Type>().value(0), 1);
            assert_eq!(row.column(2).as_primitive::<Int64Type>().value(0), 3);
            assert!(row.column(3).is_null(0));
        }
    }

    #[tokio::test]
    async fn the_summary_of_no_rows_has_no_bounds() {
        let row = summary_row(summary(vec![vec![]], LIMITS)).await;
        assert_eq!(row.column(0).as_primitive::<UInt64Type>().value(0), 0);
        assert!(row.column(1).is_null(0));
        assert!(row.column(2).is_null(0));
    }

    #[tokio::test]
    async fn the_filter_keeps_the_rows_among_the_build_values() {
        let build = summary(vec![vec![ints(vec![Some(3), Some(1), None])]], LIMITS);
        let probe = vec![
            vec![ints(vec![Some(0), Some(1), Some(2)])],
            vec![ints(vec![Some(3), Some(4), None])],
        ];
        let input = TestMemoryExec::try_new_exec(&probe, int_schema(), None).unwrap();
        let (mut keys, filter) = probe_keys(input, build).await;
        keys.sort_unstable();
        assert_eq!(keys, vec![Some(1), Some(3)]);
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        assert!(dynamic.is_complete());
        let current = dynamic.current().unwrap().to_string();
        assert!(
            current.contains(">=") && current.contains("IN"),
            "{current}"
        );
    }

    fn stopping_summary(
        partitions: Vec<Vec<RecordBatch>>,
        max_input_rows: usize,
        max_input_bytes: usize,
    ) -> Arc<dyn ExecutionPlan> {
        let input = TestMemoryExec::try_new_exec(&partitions, int_schema(), None).unwrap();
        Arc::new(
            JoinFilterSummaryExec::try_new(input, vec![key()], LIMITS)
                .unwrap()
                .with_max_input(max_input_rows, max_input_bytes),
        )
    }

    #[tokio::test]
    async fn the_summary_stops_at_the_batch_that_exceeds_its_rows_or_bytes() {
        let partitions = vec![vec![
            ints(vec![Some(1), Some(2)]),
            ints(vec![Some(3), Some(4)]),
        ]];
        let bytes: usize = partitions[0].iter().map(batch_memory_size).sum();
        for (max_rows, max_bytes) in [(3, usize::MAX), (usize::MAX, bytes - 1)] {
            let row = summary_row(stopping_summary(partitions.clone(), max_rows, max_bytes)).await;
            assert!(row.columns().iter().all(|column| column.is_null(0)));
        }
        let row = summary_row(stopping_summary(partitions, 4, bytes)).await;
        assert_eq!(row.column(0).as_primitive::<UInt64Type>().value(0), 4);
    }

    #[tokio::test]
    async fn the_filter_keeps_every_row_after_a_summary_that_stopped() {
        let build = stopping_summary(vec![vec![ints(vec![Some(3), Some(1)])]], 1, usize::MAX);
        let probe = vec![
            vec![ints(vec![Some(0), Some(1), Some(2)])],
            vec![ints(vec![Some(3), Some(4), None])],
        ];
        let input = TestMemoryExec::try_new_exec(&probe, int_schema(), None).unwrap();
        let (keys, filter) = probe_keys(input, build).await;
        assert_eq!(keys.len(), 6);
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        assert!(dynamic.is_complete());
        assert_eq!(dynamic.current().unwrap().to_string(), "true");
    }

    #[tokio::test]
    async fn the_filter_uses_the_bloom_filter_when_the_build_has_many_values() {
        let limits = JoinFilterValueLimits {
            max_values: 2,
            ..LIMITS
        };
        let build = summary(vec![vec![ints(vec![Some(3), Some(1), Some(5)])]], limits);
        let probe = vec![vec![ints(vec![
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
        ])]];
        let input = TestMemoryExec::try_new_exec(&probe, int_schema(), None).unwrap();
        let (keys, filter) = probe_keys(input, build).await;
        assert_eq!(keys, vec![Some(1), Some(3), Some(5)]);
        let current = filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .current()
            .unwrap()
            .to_string();
        assert!(
            current.contains(">=") && !current.contains("IN"),
            "{current}"
        );
    }

    #[test]
    fn the_keys_must_have_the_types_of_the_build_keys() {
        let build = summary(vec![vec![ints(vec![Some(1)])]], LIMITS);
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, true)]));
        let input = TestMemoryExec::try_new_exec(&[vec![]], schema, None).unwrap();
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
        assert!(JoinFilterExec::try_new(input, build, vec![key]).is_err());
    }

    #[tokio::test]
    async fn the_filter_keeps_the_rows_within_the_bounds_without_values() {
        let limits = JoinFilterValueLimits {
            max_values: 0,
            max_bytes: 0,
            bloom_values: 0,
        };
        let build = summary(vec![vec![ints(vec![Some(3), Some(1)])]], limits);
        let probe = vec![vec![ints(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            None,
        ])]];
        let input = TestMemoryExec::try_new_exec(&probe, int_schema(), None).unwrap();
        let (keys, _) = probe_keys(input, build).await;
        assert_eq!(keys, vec![Some(1), Some(2), Some(3)]);
    }

    #[tokio::test]
    async fn the_filter_does_not_read_its_input_when_no_build_key_can_match() {
        for build in [vec![], vec![ints(vec![None, None])]] {
            let build = summary(vec![build], LIMITS);
            // The input fails when it is read.
            let input = Arc::new(MockExec::new(
                vec![datafusion_common::exec_err!("the input was read")],
                int_schema(),
            ));
            let exec = Arc::new(
                JoinFilterExec::try_new(input, build, vec![key()])
                    .unwrap()
                    .with_max_wait(WAIT),
            );
            let filter = Arc::clone(exec.filter());
            let batches = collect(exec, SessionContext::new().task_ctx())
                .await
                .unwrap();
            assert!(batches.is_empty());
            let current = filter
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .unwrap()
                .current()
                .unwrap();
            assert_eq!(current.to_string(), "false");
        }
    }

    #[tokio::test]
    async fn the_partitions_of_one_filter_read_the_summary_once() {
        let build = summary(vec![vec![ints(vec![Some(2)])]], LIMITS);
        let probe = vec![
            vec![ints(vec![Some(2)])],
            vec![ints(vec![Some(2), Some(5)])],
        ];
        let input = TestMemoryExec::try_new_exec(&probe, int_schema(), None).unwrap();
        let exec = Arc::new(
            JoinFilterExec::try_new(input, build, vec![key()])
                .unwrap()
                .with_max_wait(WAIT),
        );
        let filter = Arc::clone(exec.filter());
        let batches = collect(exec, SessionContext::new().task_ctx())
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        // The filter is created at the first generation and updated once.
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        assert_eq!(dynamic.snapshot_generation(), 2);
    }

    /// A partition whose batches the test sends.
    #[derive(Debug)]
    struct ChannelPartition {
        schema: SchemaRef,
        receiver: std::sync::Mutex<Option<tokio::sync::mpsc::Receiver<Result<RecordBatch>>>>,
    }

    impl datafusion::physical_plan::streaming::PartitionStream for ChannelPartition {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
            let receiver = self.receiver.lock().unwrap().take().unwrap();
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                tokio_stream::wrappers::ReceiverStream::new(receiver),
            ))
        }
    }

    fn channel(
        schema: SchemaRef,
    ) -> (
        tokio::sync::mpsc::Sender<Result<RecordBatch>>,
        Arc<dyn ExecutionPlan>,
    ) {
        let (sender, receiver) = tokio::sync::mpsc::channel(4);
        let partition = Arc::new(ChannelPartition {
            schema: Arc::clone(&schema),
            receiver: std::sync::Mutex::new(Some(receiver)),
        });
        let exec = datafusion::physical_plan::streaming::StreamingTableExec::try_new(
            schema,
            vec![partition],
            None,
            vec![],
            false,
            None,
        )
        .unwrap();
        (sender, Arc::new(exec))
    }

    fn keys_of(batch: &RecordBatch) -> Vec<Option<i64>> {
        batch.column(0).as_primitive::<Int64Type>().iter().collect()
    }

    #[tokio::test]
    async fn the_filter_emits_rows_before_a_late_summary_and_filters_the_rows_after_it() {
        let ready = summary(vec![vec![ints(vec![Some(1), Some(3)])]], LIMITS);
        let row = summary_row(Arc::clone(&ready)).await;
        let (summary_sender, late) = channel(ready.schema());
        let (input_sender, input) = channel(int_schema());
        let exec = JoinFilterExec::try_new(input, late, vec![key()])
            .unwrap()
            .with_max_wait(Duration::ZERO);
        let mut stream = exec.execute(0, SessionContext::new().task_ctx()).unwrap();
        input_sender
            .send(Ok(ints(vec![Some(0), Some(1)])))
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(keys_of(&first), vec![Some(0), Some(1)]);
        summary_sender.send(Ok(row)).await.unwrap();
        drop(summary_sender);
        input_sender
            .send(Ok(ints(vec![Some(2), Some(3)])))
            .await
            .unwrap();
        drop(input_sender);
        let second = stream.next().await.unwrap().unwrap();
        assert_eq!(keys_of(&second), vec![Some(3)]);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn the_filter_drops_its_input_when_a_late_summary_says_no_row_can_match() {
        let empty = summary(vec![vec![ints(vec![])]], LIMITS);
        let row = summary_row(Arc::clone(&empty)).await;
        let (summary_sender, late) = channel(empty.schema());
        let (input_sender, input) = channel(int_schema());
        let exec = JoinFilterExec::try_new(input, late, vec![key()])
            .unwrap()
            .with_max_wait(Duration::ZERO);
        let mut stream = exec.execute(0, SessionContext::new().task_ctx()).unwrap();
        input_sender
            .send(Ok(ints(vec![Some(0), Some(1)])))
            .await
            .unwrap();
        assert_eq!(
            keys_of(&stream.next().await.unwrap().unwrap()),
            vec![Some(0), Some(1)]
        );
        summary_sender.send(Ok(row)).await.unwrap();
        drop(summary_sender);
        assert!(stream.next().await.is_none());
        assert!(input_sender.is_closed());
    }

    #[tokio::test]
    async fn the_filter_passes_every_row_after_a_late_summary_that_stopped() {
        let stopped = stopping_summary(vec![vec![ints(vec![Some(3), Some(1)])]], 1, usize::MAX);
        let row = summary_row(Arc::clone(&stopped)).await;
        let (summary_sender, late) = channel(stopped.schema());
        let (input_sender, input) = channel(int_schema());
        let exec = JoinFilterExec::try_new(input, late, vec![key()])
            .unwrap()
            .with_max_wait(Duration::ZERO);
        let mut stream = exec.execute(0, SessionContext::new().task_ctx()).unwrap();
        input_sender
            .send(Ok(ints(vec![Some(0), Some(1)])))
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(keys_of(&first), vec![Some(0), Some(1)]);
        summary_sender.send(Ok(row)).await.unwrap();
        drop(summary_sender);
        input_sender
            .send(Ok(ints(vec![Some(2), None])))
            .await
            .unwrap();
        drop(input_sender);
        let second = stream.next().await.unwrap().unwrap();
        assert_eq!(keys_of(&second), vec![Some(2), None]);
        assert!(stream.next().await.is_none());
        let metrics = exec.metrics().unwrap();
        let count = |name| metrics.sum_by_name(name).unwrap().as_usize();
        assert_eq!(count("input_rows"), 4);
        assert_eq!(count("unfiltered_rows"), 4);
    }

    #[tokio::test]
    async fn the_filter_filters_the_first_batch_when_the_summary_arrives_within_its_wait() {
        let ready = summary(vec![vec![ints(vec![Some(1), Some(3)])]], LIMITS);
        let row = summary_row(Arc::clone(&ready)).await;
        let (summary_sender, summary) = channel(ready.schema());
        let (input_sender, input) = channel(int_schema());
        let exec = JoinFilterExec::try_new(input, summary, vec![key()])
            .unwrap()
            .with_max_wait(WAIT);
        let mut stream = exec.execute(0, SessionContext::new().task_ctx()).unwrap();
        input_sender
            .send(Ok(ints(vec![Some(0), Some(1)])))
            .await
            .unwrap();
        drop(input_sender);
        summary_sender.send(Ok(row)).await.unwrap();
        drop(summary_sender);
        assert_eq!(
            keys_of(&stream.next().await.unwrap().unwrap()),
            vec![Some(1)]
        );
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn the_filter_ends_with_its_input_when_the_summary_does_not_arrive() {
        let ready = summary(vec![vec![ints(vec![Some(1)])]], LIMITS);
        let (summary_sender, late) = channel(ready.schema());
        let (input_sender, input) = channel(int_schema());
        let exec = JoinFilterExec::try_new(input, late, vec![key()])
            .unwrap()
            .with_max_wait(Duration::ZERO);
        let mut stream = exec.execute(0, SessionContext::new().task_ctx()).unwrap();
        input_sender
            .send(Ok(ints(vec![Some(0), Some(1)])))
            .await
            .unwrap();
        drop(input_sender);
        assert_eq!(
            keys_of(&stream.next().await.unwrap().unwrap()),
            vec![Some(0), Some(1)]
        );
        assert!(stream.next().await.is_none());
        // The summary stream was dropped with the partition.
        assert!(summary_sender.is_closed());
    }

    #[tokio::test]
    async fn the_filter_keeps_the_pairs_of_keys_that_the_build_has() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let pairs = |a: Vec<i64>, b: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(a)), Arc::new(Int64Array::from(b))],
            )
            .unwrap()
        };
        let keys: Vec<Arc<dyn PhysicalExpr>> =
            vec![Arc::new(Column::new("a", 0)), Arc::new(Column::new("b", 1))];
        let build = TestMemoryExec::try_new_exec(
            &[vec![pairs(vec![1, 2], vec![10, 20])]],
            Arc::clone(&schema),
            None,
        )
        .unwrap();
        let build = Arc::new(JoinFilterSummaryExec::try_new(build, keys.clone(), LIMITS).unwrap());
        let probe = TestMemoryExec::try_new_exec(
            &[vec![pairs(vec![1, 2, 1, 2], vec![20, 10, 10, 20])]],
            Arc::clone(&schema),
            None,
        )
        .unwrap();
        let exec = Arc::new(
            JoinFilterExec::try_new(probe, build, keys)
                .unwrap()
                .with_max_wait(WAIT),
        );
        let batches = collect(exec, SessionContext::new().task_ctx())
            .await
            .unwrap();
        let rows = batches
            .iter()
            .flat_map(|batch| {
                let a = batch.column(0).as_primitive::<Int64Type>();
                let b = batch.column(1).as_primitive::<Int64Type>();
                (0..batch.num_rows())
                    .map(|i| (a.value(i), b.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, vec![(1, 10), (2, 20)]);
    }
}
