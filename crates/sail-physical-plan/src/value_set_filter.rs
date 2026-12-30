// SPDX-License-Identifier: Apache-2.0

//! A filter of rows by whether their key is one of the values that another plan emits.

use std::fmt::{Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, BooleanBuilder, RecordBatch, UInt32Array,
};
use datafusion::arrow::compute::{cast, is_null, or_kleene, partition, take};
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::config::{ConfigOptions, OptimizerOptions};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, HashSet, Result, ScalarValue, Statistics, internal_err};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{ColumnarValue, Operator};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, DynamicFilterPhysicalExpr, InListExpr, IsNullExpr, lit,
};
use datafusion::physical_expr::utils::conjunction;
use datafusion::physical_plan::coalesce::LimitedBatchCoalescer;
use datafusion::physical_plan::filter_pushdown::{
    ChildFilterDescription, ChildPushdownResult, FilterDescription, FilterPushdownPhase,
    FilterPushdownPropagation,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory, MetricValue,
    MetricsSet, RecordOutput, Time,
};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, PlanProperties,
    apply_expression_roots, execute_stream, plan_contains_expression_id,
};
use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};

type SharedResult<T> = std::result::Result<T, Arc<DataFusionError>>;

/// One read of the values, which every partition awaits and any of them can drive.
type ValuesFuture = Shared<BoxFuture<'static, SharedResult<Arc<ValueSet>>>>;

/// Keeps the rows of its input whose key is one of the keys of the rows that its first
/// child emits, and the rows whose key is null if `keep_nulls` is set.
///
/// The values are read in full before the first input row, once for all partitions of
/// this node, so they should be few. Unlike a semi join, the side that is read in full
/// is fixed, whatever the statistics of the two children. Keys are compared by their
/// Arrow row encoding, so nested and floating-point keys are not supported.
///
/// When dynamic join filters are on, a node below, such as a scan, can take a filter of
/// the input keys. This node sets it from the values before the input is read: the
/// bounds of the values, and the values as an IN list within the limits of a hash join's
/// IN list, or as a lookup in the set past them. A scan that holds the key as a constant
/// of each file, such as a partition value, skips every file whose key is not a value.
#[derive(Debug)]
pub struct ValueSetFilterExec {
    values: Arc<dyn ExecutionPlan>,
    /// The key of each row of `values`.
    values_key: Arc<dyn PhysicalExpr>,
    input: Arc<dyn ExecutionPlan>,
    /// The key of each row of `input`.
    input_key: Arc<dyn PhysicalExpr>,
    keep_nulls: bool,
    /// The filter of the input keys that a node below holds, if any.
    dynamic_filter: Option<Arc<DynamicFilterPhysicalExpr>>,
    /// The read of the values for all output partitions of this node. Each copy of the
    /// node has its own, so that a reset plan reads them again.
    state: Arc<OnceLock<ValuesFuture>>,
    metrics: ExecutionPlanMetricsSet,
}

impl ValueSetFilterExec {
    pub fn try_new(
        values: Arc<dyn ExecutionPlan>,
        values_key: Arc<dyn PhysicalExpr>,
        input: Arc<dyn ExecutionPlan>,
        input_key: Arc<dyn PhysicalExpr>,
        keep_nulls: bool,
    ) -> Result<Self> {
        let values_type = values_key.data_type(&values.schema())?;
        let input_type = input_key.data_type(&input.schema())?;
        let (values_type, input_type) = (plain_type(&values_type), plain_type(&input_type));
        if values_type != input_type {
            return internal_err!(
                "value set filter compares {input_type} keys with {values_type} values"
            );
        }
        if input_type.is_nested() || input_type.is_floating() {
            return internal_err!("value set filter does not support {input_type} keys");
        }
        Ok(Self {
            values,
            values_key,
            input,
            input_key,
            keep_nulls,
            dynamic_filter: None,
            state: Arc::new(OnceLock::new()),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// A copy over new children that keeps the dynamic filter of the input keys.
    fn with_children(
        &self,
        values: Arc<dyn ExecutionPlan>,
        input: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        let mut node = Self::try_new(
            values,
            Arc::clone(&self.values_key),
            input,
            Arc::clone(&self.input_key),
            self.keep_nulls,
        )?;
        node.dynamic_filter = self.dynamic_filter.clone();
        Ok(node)
    }

    /// The read of the values, created by the first partition to run. It sets the dynamic
    /// filter once the values are read.
    fn values_future(&self, context: &Arc<TaskContext>) -> ValuesFuture {
        self.state
            .get_or_init(|| {
                let values = Arc::clone(&self.values);
                let values_key = Arc::clone(&self.values_key);
                let context = Arc::clone(context);
                let dynamic_filter = self.dynamic_filter.clone();
                let input_key = Arc::clone(&self.input_key);
                let input_schema = self.input.schema();
                let keep_nulls = self.keep_nulls;
                let count = MetricBuilder::new(&self.metrics).global_counter("values");
                let time = Time::new();
                MetricBuilder::new(&self.metrics)
                    .with_category(MetricCategory::Timing)
                    .build(MetricValue::Time {
                        name: "values_read_time".into(),
                        time: time.clone(),
                    });
                async move {
                    let timer = time.timer();
                    let set = ValueSet::try_collect(values, &values_key, Arc::clone(&context));
                    let set = Arc::new(set.await?);
                    count.add(set.rows.len());
                    if let Some(filter) = &dynamic_filter {
                        let options = &context.session_config().options().optimizer;
                        let predicate =
                            set.predicate(&input_key, &input_schema, keep_nulls, options)?;
                        filter.update(predicate)?;
                        filter.mark_complete();
                    }
                    timer.done();
                    Ok(set)
                }
                .map_err(Arc::new)
                .boxed()
                .shared()
            })
            .clone()
    }

    pub fn values(&self) -> &Arc<dyn ExecutionPlan> {
        &self.values
    }

    pub fn values_key(&self) -> &Arc<dyn PhysicalExpr> {
        &self.values_key
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn input_key(&self) -> &Arc<dyn PhysicalExpr> {
        &self.input_key
    }

    pub fn keep_nulls(&self) -> bool {
        self.keep_nulls
    }
}

impl DisplayAs for ValueSetFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "ValueSetFilterExec: key={}, values={}, keep_nulls={}",
            self.input_key, self.values_key, self.keep_nulls
        )
    }
}

impl ExecutionPlan for ValueSetFilterExec {
    fn name(&self) -> &'static str {
        "ValueSetFilterExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.values, &self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots([&self.values_key, &self.input_key], f)
    }

    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.dynamic_filter
            .iter()
            .map(|filter| Arc::clone(filter) as Arc<dyn PhysicalExpr>)
            .collect()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![
            Distribution::SinglePartition,
            Distribution::UnspecifiedDistribution,
        ]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false, true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
    }

    /// Filters from above reach the input, whose rows this node only drops. After the
    /// other rules, the input is also offered the dynamic filter of its keys.
    fn gather_filters_for_pushdown(
        &self,
        phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        let mut input = ChildFilterDescription::from_child(&parent_filters, &self.input)?;
        if phase == FilterPushdownPhase::Post
            && self.dynamic_filter.is_none()
            && config.optimizer.enable_join_dynamic_filter_pushdown
        {
            input = input.with_self_filter(Arc::new(DynamicFilterPhysicalExpr::new(
                vec![Arc::clone(&self.input_key)],
                lit(true),
            )));
        }
        Ok(FilterDescription::new()
            .with_child(ChildFilterDescription::all_unsupported(&parent_filters))
            .with_child(input))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let offered = child_pushdown_result
            .self_filters
            .get(1)
            .and_then(|filters| filters.first())
            .map(|filter| Arc::clone(&filter.predicate));
        let mut result: FilterPushdownPropagation<Arc<dyn ExecutionPlan>> =
            FilterPushdownPropagation::if_any(child_pushdown_result);
        // A node that keeps the filter only to prune may report that it does not take it,
        // so the filter is kept when the input holds it at all.
        if let Some(offered) = offered
            && let Ok(filter) = Arc::downcast::<DynamicFilterPhysicalExpr>(offered)
            && let Some(id) = filter.expression_id()
            && plan_contains_expression_id(&self.input, id)?
        {
            let mut node = self.with_children(Arc::clone(&self.values), Arc::clone(&self.input))?;
            node.dynamic_filter = Some(filter);
            result = result.with_updated_node(Arc::new(node));
        }
        Ok(result)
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
        let [values, input] = children.as_slice() else {
            return internal_err!("{} requires exactly two children", self.name());
        };
        Ok(Arc::new(
            self.with_children(Arc::clone(values), Arc::clone(input))?,
        ))
    }

    /// The copy reads the values again, and the dynamic filter keeps every row until then.
    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        if let Some(filter) = &self.dynamic_filter {
            filter.reset();
        }
        Ok(Arc::new(self.with_children(
            Arc::clone(&self.values),
            Arc::clone(&self.input),
        )?))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let values = self.values_future(&context);
        let input = Arc::clone(&self.input);
        let filter = Filter {
            key: Arc::clone(&self.input_key),
            keep_nulls: self.keep_nulls,
            batch_size: context.session_config().batch_size(),
            baseline: BaselineMetrics::new(&self.metrics, partition),
        };
        let output = futures::stream::once(async move {
            let set = values.await.map_err(DataFusionError::Shared)?;
            // A scan below opens its files only now, with the dynamic filter set.
            let input = input.execute(partition, context)?;
            Ok::<_, DataFusionError>(filter.stream(input, set))
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            output,
        )))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::Skip, ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(Arc::new(input_stats[1].as_ref().clone().to_inexact()))
    }
}

/// The filtering of one output partition.
struct Filter {
    key: Arc<dyn PhysicalExpr>,
    keep_nulls: bool,
    batch_size: usize,
    baseline: BaselineMetrics,
}

impl Filter {
    /// The rows of `input` that `set` keeps, in batches of about the batch size, so that
    /// inputs with few kept rows do not give many small batches. A batch of more than half
    /// the batch size whose rows are all kept can pass through without a copy.
    fn stream(
        self,
        input: SendableRecordBatchStream,
        set: Arc<ValueSet>,
    ) -> impl futures::Stream<Item = Result<RecordBatch>> + Send {
        let coalescer = LimitedBatchCoalescer::new(input.schema(), self.batch_size, None);
        let state = (self, input, set, coalescer, false);
        futures::stream::unfold(
            state,
            |(filter, mut input, set, mut coalescer, mut done)| async move {
                loop {
                    if let Some(batch) = coalescer.next_completed_batch() {
                        let batch = batch.record_output(&filter.baseline);
                        return Some((Ok(batch), (filter, input, set, coalescer, done)));
                    }
                    if done {
                        filter.baseline.done();
                        return None;
                    }
                    let pushed = match input.next().await {
                        Some(Ok(batch)) => {
                            let _timer = filter.baseline.elapsed_compute().timer();
                            filter.keep(&set, batch, &mut coalescer)
                        }
                        Some(Err(e)) => Err(e),
                        None => {
                            done = true;
                            coalescer.finish()
                        }
                    };
                    if let Err(e) = pushed {
                        return Some((Err(e), (filter, input, set, coalescer, true)));
                    }
                }
            },
        )
    }

    fn keep(
        &self,
        set: &ValueSet,
        batch: RecordBatch,
        coalescer: &mut LimitedBatchCoalescer,
    ) -> Result<()> {
        let keys = self.key.evaluate(&batch)?.into_array(batch.num_rows())?;
        let matches = set.matches(&keys)?;
        // A null key gives a null match, which the filter drops unless it keeps null keys.
        let predicate = if self.keep_nulls && matches.null_count() > 0 {
            or_kleene(&matches, &is_null(&matches)?)?
        } else {
            matches
        };
        // Without a fetch, the coalescer always takes more rows.
        coalescer.push_batch_with_filter(batch, &predicate)?;
        Ok(())
    }
}

/// The type whose values a key of the given type is compared by: the value type of a
/// dictionary.
fn plain_type(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, value_type) => plain_type(value_type),
        other => other,
    }
}

/// The distinct non-null values, in the row format.
struct ValueSet {
    data_type: DataType,
    converter: RowConverter,
    rows: HashSet<Box<[u8]>>,
    /// The bytes of the rows in `rows`.
    row_bytes: usize,
    bounds: Option<Bounds>,
    reservation: MemoryReservation,
}

impl std::fmt::Debug for ValueSet {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueSet")
            .field("data_type", &self.data_type)
            .field("values", &self.rows.len())
            .finish()
    }
}

/// The least and the greatest value in the row format, which orders values by their bytes.
struct Bounds {
    min: Box<[u8]>,
    max: Box<[u8]>,
}

impl ValueSet {
    async fn try_collect(
        values: Arc<dyn ExecutionPlan>,
        key: &Arc<dyn PhysicalExpr>,
        context: Arc<TaskContext>,
    ) -> Result<Self> {
        let data_type = plain_type(&key.data_type(&values.schema())?).clone();
        let reservation = MemoryConsumer::new("ValueSetFilterExec").register(context.memory_pool());
        let mut set = Self {
            converter: RowConverter::new(vec![SortField::new(data_type.clone())])?,
            data_type,
            rows: HashSet::new(),
            row_bytes: 0,
            bounds: None,
            reservation,
        };
        let mut stream = execute_stream(values, context)?;
        while let Some(batch) = stream.next().await {
            let batch = batch?;
            let column = key.evaluate(&batch)?.into_array(batch.num_rows())?;
            set.insert(&set.plain(&column)?)?;
            set.reservation.try_resize(set.size())?;
        }
        Ok(set)
    }

    fn insert(&mut self, column: &ArrayRef) -> Result<()> {
        let rows = self.converter.convert_columns(&[Arc::clone(column)])?;
        for (i, row) in rows.iter().enumerate() {
            if column.is_null(i) || self.rows.contains(row.as_ref()) {
                continue;
            }
            let row: Box<[u8]> = row.as_ref().into();
            self.bounds = Some(match self.bounds.take() {
                None => Bounds {
                    min: row.clone(),
                    max: row.clone(),
                },
                Some(Bounds { min, max }) if row < min => Bounds {
                    min: row.clone(),
                    max,
                },
                Some(Bounds { min, max }) if row > max => Bounds {
                    min,
                    max: row.clone(),
                },
                Some(bounds) => bounds,
            });
            self.row_bytes += row.len();
            self.rows.insert(row);
        }
        Ok(())
    }

    /// The memory that the set holds: the table, the rows and the bounds.
    fn size(&self) -> usize {
        let bounds = self
            .bounds
            .as_ref()
            .map_or(0, |bounds| bounds.min.len() + bounds.max.len());
        self.rows.allocation_size() + self.row_bytes + bounds
    }

    /// Converts a key or value array to the type that the set compares.
    fn plain(&self, array: &ArrayRef) -> Result<ArrayRef> {
        if array.data_type() == &self.data_type {
            Ok(Arc::clone(array))
        } else {
            Ok(cast(array, &self.data_type)?)
        }
    }

    /// Whether each key is in the set, or null where the key is null.
    fn matches(&self, keys: &ArrayRef) -> Result<BooleanArray> {
        if let Some(dictionary) = keys.as_any_dictionary_opt() {
            // Each distinct value is looked up once, and each key takes the result of
            // its value.
            let values = self.matches(dictionary.values())?;
            let matches = take(&values, dictionary.keys(), None)?;
            return Ok(matches.as_boolean().clone());
        }
        let keys = self.plain(keys)?;
        // Keys often come in runs, such as the rows of one file, so when fewer than half of
        // the keys start a run, the first key of each run is looked up for the whole run.
        let runs = partition(&[Arc::clone(&keys)])?.ranges();
        if runs.len() >= keys.len().div_ceil(2) {
            return self.lookup(&keys);
        }
        let firsts = runs
            .iter()
            .map(|run| u32::try_from(run.start))
            .collect::<std::result::Result<UInt32Array, _>>()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let found = self.lookup(&take(&keys, &firsts, None)?)?;
        let mut matches = BooleanBuilder::with_capacity(keys.len());
        for (run, found) in runs.iter().zip(found.iter()) {
            match found {
                Some(found) => matches.append_n(run.len(), found),
                None => matches.append_nulls(run.len()),
            }
        }
        Ok(matches.finish())
    }

    /// Whether each key of the plain type is in the set, or null where the key is null.
    fn lookup(&self, keys: &ArrayRef) -> Result<BooleanArray> {
        let rows = self.converter.convert_columns(&[Arc::clone(keys)])?;
        Ok(rows
            .iter()
            .enumerate()
            .map(|(i, row)| keys.is_valid(i).then(|| self.rows.contains(row.as_ref())))
            .collect())
    }

    /// A predicate over `key` that is true exactly for the keys that the set holds, and
    /// for null keys if `keep_nulls` is set. The bounds of the values come first, for
    /// pruning by statistics. The values follow as an IN list within the IN list limits
    /// of `options`, and as a lookup in this set past them.
    fn predicate(
        self: &Arc<Self>,
        key: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        keep_nulls: bool,
        options: &OptimizerOptions,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let listed = match &self.bounds {
            None => lit(false),
            Some(Bounds { min, max }) => {
                // The bounds take the type of the key, so that they compare without a cast.
                let key_type = key.data_type(schema)?;
                let parser = self.converter.parser();
                let bounds = self
                    .converter
                    .convert_rows([parser.parse(min), parser.parse(max)])?;
                let [bounds] = bounds.as_slice() else {
                    return internal_err!("a value set has one column");
                };
                let min = ScalarValue::try_from_array(bounds, 0)?.cast_to(&key_type)?;
                let max = ScalarValue::try_from_array(bounds, 1)?.cast_to(&key_type)?;
                let list = (self.rows.len()
                    <= options.hash_join_inlist_pushdown_max_distinct_values)
                    .then(|| {
                        self.converter
                            .convert_rows(self.rows.iter().map(|row| parser.parse(row)))
                    })
                    .transpose()?
                    .and_then(|list| list.into_iter().next())
                    .filter(|list| {
                        list.get_array_memory_size() <= options.hash_join_inlist_pushdown_max_size
                    });
                let values: Arc<dyn PhysicalExpr> = match list {
                    Some(list) => Arc::new(InListExpr::try_new_from_array(
                        Arc::clone(key),
                        list,
                        false,
                        schema,
                    )?),
                    None => Arc::new(ValueSetLookupExpr {
                        key: Arc::clone(key),
                        set: Arc::clone(self),
                    }),
                };
                conjunction([
                    Arc::new(BinaryExpr::new(Arc::clone(key), Operator::GtEq, lit(min))) as _,
                    Arc::new(BinaryExpr::new(Arc::clone(key), Operator::LtEq, lit(max))) as _,
                    values,
                ])
            }
        };
        Ok(if keep_nulls {
            Arc::new(BinaryExpr::new(
                Arc::new(IsNullExpr::new(Arc::clone(key))),
                Operator::Or,
                listed,
            ))
        } else {
            listed
        })
    }
}

/// Whether each key is one of the values of a set, or null where the key is null. It is
/// evaluated as a constant when the key is one, such as the partition value of a file.
/// It has no encoding: it only appears in a dynamic filter, which each task creates for its
/// own plan.
#[derive(Debug)]
struct ValueSetLookupExpr {
    key: Arc<dyn PhysicalExpr>,
    set: Arc<ValueSet>,
}

impl PartialEq for ValueSetLookupExpr {
    fn eq(&self, other: &Self) -> bool {
        self.key.eq(&other.key) && Arc::ptr_eq(&self.set, &other.set)
    }
}

impl Eq for ValueSetLookupExpr {}

impl Hash for ValueSetLookupExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
        Arc::as_ptr(&self.set).hash(state);
    }
}

impl Display for ValueSetLookupExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} IN ({} values)", self.key, self.set.rows.len())
    }
}

impl PhysicalExpr for ValueSetLookupExpr {
    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(true)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let keys = self.key.evaluate(batch)?.into_array(batch.num_rows())?;
        Ok(ColumnarValue::Array(Arc::new(self.set.matches(&keys)?)))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.key]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [key] = children.as_slice() else {
            return internal_err!("a value set lookup has one child");
        };
        Ok(Arc::new(Self {
            key: Arc::clone(key),
            set: Arc::clone(&self.set),
        }))
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.key.fmt_sql(f)?;
        write!(f, " IN ({} values)", self.set.rows.len())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{DictionaryArray, Int64Array, StringArray};
    use datafusion::arrow::compute::filter_record_batch;
    use datafusion::arrow::datatypes::{Field, Int32Type};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{FileGroup, FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::test::TestMemoryExec;
    use datafusion::physical_plan::{
        ChildrenPropertiesMode, ReplaceChildrenOptions, collect, displayable,
    };
    use datafusion::prelude::{SessionConfig, SessionContext};
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use parquet::arrow::ArrowWriter;

    use super::*;

    /// A filter of the input by its column `input_column`, with the values in column "path".
    fn keyed(
        values: Arc<dyn ExecutionPlan>,
        input: Arc<dyn ExecutionPlan>,
        input_column: &str,
        keep_nulls: bool,
    ) -> Result<ValueSetFilterExec> {
        let values_key = col("path", &values.schema())?;
        let input_key = col(input_column, &input.schema())?;
        ValueSetFilterExec::try_new(values, values_key, input, input_key, keep_nulls)
    }

    fn values(paths: Vec<Option<&str>>) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new("path", DataType::Utf8, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(paths))],
        )
        .unwrap();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// The batches of each partition, with a dictionary of paths if `dictionary` is set.
    fn batches(
        partitions: Vec<Vec<(i64, Option<&str>)>>,
        dictionary: bool,
    ) -> (SchemaRef, Vec<Vec<RecordBatch>>) {
        let path_type = if dictionary {
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        } else {
            DataType::Utf8
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("path", path_type, true),
        ]));
        let partitions = partitions
            .into_iter()
            .map(|rows| {
                let ids = Int64Array::from_iter_values(rows.iter().map(|(id, _)| *id));
                let paths: ArrayRef = if dictionary {
                    Arc::new(
                        rows.iter()
                            .map(|(_, path)| *path)
                            .collect::<DictionaryArray<Int32Type>>(),
                    )
                } else {
                    Arc::new(rows.iter().map(|(_, path)| *path).collect::<StringArray>())
                };
                vec![RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), paths]).unwrap()]
            })
            .collect::<Vec<_>>();
        (schema, partitions)
    }

    fn input(
        partitions: Vec<Vec<(i64, Option<&str>)>>,
        dictionary: bool,
    ) -> Arc<dyn ExecutionPlan> {
        let (schema, partitions) = batches(partitions, dictionary);
        TestMemoryExec::try_new_exec(&partitions, schema, None).unwrap()
    }

    async fn ids(plan: Arc<dyn ExecutionPlan>) -> Vec<i64> {
        let batches = collect(plan, SessionContext::new().task_ctx())
            .await
            .unwrap();
        let mut ids = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<datafusion::arrow::datatypes::Int64Type>()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids
    }

    fn rows() -> Vec<Vec<(i64, Option<&'static str>)>> {
        vec![
            vec![(1, Some("a")), (2, Some("b")), (3, None)],
            vec![(4, Some("c")), (5, Some("a")), (6, None)],
        ]
    }

    #[tokio::test]
    async fn rows_with_a_listed_key_are_kept_and_null_keys_as_requested() {
        for dictionary in [false, true] {
            let listed = values(vec![Some("a"), Some("c"), None, Some("a")]);
            let plan = keyed(
                Arc::clone(&listed),
                input(rows(), dictionary),
                "path",
                false,
            )
            .unwrap();
            assert_eq!(ids(Arc::new(plan)).await, vec![1, 4, 5]);
            let plan = keyed(listed, input(rows(), dictionary), "path", true).unwrap();
            assert_eq!(ids(Arc::new(plan)).await, vec![1, 3, 4, 5, 6]);
        }
    }

    #[tokio::test]
    async fn no_values_keep_only_null_keys() {
        let plan = keyed(values(vec![]), input(rows(), false), "path", true).unwrap();
        assert_eq!(ids(Arc::new(plan)).await, vec![3, 6]);
    }

    #[tokio::test]
    async fn the_output_keeps_the_input_partitions() {
        let plan =
            Arc::new(keyed(values(vec![Some("a")]), input(rows(), false), "path", false).unwrap());
        assert_eq!(plan.properties().output_partitioning().partition_count(), 2);
        let context = SessionContext::new().task_ctx();
        let first = collect_partition(&plan, 0, Arc::clone(&context)).await;
        let second = collect_partition(&plan, 1, context).await;
        assert_eq!((first, second), (vec![1], vec![5]));
    }

    async fn collect_partition(
        plan: &Arc<ValueSetFilterExec>,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Vec<i64> {
        let batches = plan
            .execute(partition, context)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<datafusion::arrow::datatypes::Int64Type>()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    #[test]
    fn keys_and_values_of_different_types_are_rejected() {
        let schema = Arc::new(Schema::new(vec![Field::new("path", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![Some(1)]))],
        )
        .unwrap();
        let listed = TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap();
        assert!(keyed(listed, input(rows(), false), "path", false).is_err());
    }

    /// The node with a dynamic filter, as the planner gives it when a scan below takes one.
    fn with_filter(
        node: ValueSetFilterExec,
    ) -> (Arc<ValueSetFilterExec>, Arc<DynamicFilterPhysicalExpr>) {
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(node.input_key())],
            lit(true),
        ));
        let mut node = node;
        node.dynamic_filter = Some(Arc::clone(&filter));
        (Arc::new(node), filter)
    }

    /// The ids of the input rows for which the current filter is true.
    fn kept_by(filter: &DynamicFilterPhysicalExpr, dictionary: bool) -> Vec<i64> {
        let mut ids = vec![];
        for partition in batches(rows(), dictionary).1 {
            for batch in &partition {
                let kept = filter
                    .current()
                    .unwrap()
                    .evaluate(batch)
                    .unwrap()
                    .into_array(batch.num_rows())
                    .unwrap();
                let kept = filter_record_batch(batch, kept.as_boolean()).unwrap();
                ids.extend(
                    kept.column(0)
                        .as_primitive::<datafusion::arrow::datatypes::Int64Type>()
                        .values()
                        .iter(),
                );
            }
        }
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn keys_in_runs_are_matched_by_run() {
        let keys = [
            Some("a"),
            Some("a"),
            Some("a"),
            Some("b"),
            Some("b"),
            None,
            None,
            Some("a"),
        ];
        let rows = keys
            .into_iter()
            .enumerate()
            .map(|(i, key)| (i64::try_from(i).unwrap(), key))
            .collect::<Vec<_>>();
        for (keep_nulls, expected) in [(false, vec![0, 1, 2, 7]), (true, vec![0, 1, 2, 5, 6, 7])] {
            let plan = keyed(
                values(vec![Some("a")]),
                input(vec![rows.clone()], false),
                "path",
                keep_nulls,
            )
            .unwrap();
            assert_eq!(ids(Arc::new(plan)).await, expected);
        }
    }

    #[tokio::test]
    async fn a_batch_whose_rows_are_all_kept_passes_through() {
        let rows = (0..6).map(|id| (id, Some("a"))).collect::<Vec<_>>();
        let (schema, partitions) = batches(vec![rows], false);
        let ids = partitions[0][0].column(0).to_data().buffers()[0].as_ptr();
        let input = TestMemoryExec::try_new_exec(&partitions, schema, None).unwrap();
        let plan = keyed(values(vec![Some("a")]), input, "path", false).unwrap();
        let context = SessionContext::new_with_config(SessionConfig::new().with_batch_size(8));
        let output = collect(Arc::new(plan), context.task_ctx()).await.unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].num_rows(), 6);
        assert_eq!(output[0].column(0).to_data().buffers()[0].as_ptr(), ids);
    }

    /// Values that arrive after one pending poll, or an error, from a plan that counts how
    /// often it runs.
    #[derive(Debug)]
    struct SlowValues {
        schema: SchemaRef,
        fail: bool,
        runs: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl datafusion::physical_plan::streaming::PartitionStream for SlowValues {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
            self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let schema = Arc::clone(&self.schema);
            let fail = self.fail;
            let stream = futures::stream::once(async move {
                tokio::task::yield_now().await;
                if fail {
                    return Err(DataFusionError::Execution("no values".to_string()));
                }
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(StringArray::from(vec![Some("a")]))],
                )?)
            });
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                stream,
            ))
        }
    }

    fn slow_values(fail: bool) -> (Arc<dyn ExecutionPlan>, Arc<std::sync::atomic::AtomicUsize>) {
        let schema = Arc::new(Schema::new(vec![Field::new("path", DataType::Utf8, true)]));
        let runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let partition = Arc::new(SlowValues {
            schema: Arc::clone(&schema),
            fail,
            runs: Arc::clone(&runs),
        });
        let plan = datafusion::physical_plan::streaming::StreamingTableExec::try_new(
            schema,
            vec![partition],
            None,
            vec![],
            false,
            None,
        )
        .unwrap();
        (Arc::new(plan), runs)
    }

    #[tokio::test]
    async fn a_partition_dropped_while_the_values_are_read_leaves_the_read_to_the_others() {
        let (listed, runs) = slow_values(false);
        let plan = keyed(listed, input(rows(), false), "path", false).unwrap();
        let context = SessionContext::new().task_ctx();
        let mut first = plan.execute(0, Arc::clone(&context)).unwrap();
        assert!(futures::poll!(first.next()).is_pending());
        drop(first);
        let second = plan.execute(1, context).unwrap();
        let batches = second.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_error_reading_the_values_reaches_every_partition() {
        let (listed, runs) = slow_values(true);
        let plan = keyed(listed, input(rows(), false), "path", false).unwrap();
        let context = SessionContext::new().task_ctx();
        for partition in 0..2 {
            let stream = plan.execute(partition, Arc::clone(&context)).unwrap();
            let error = stream.try_collect::<Vec<_>>().await.unwrap_err();
            assert!(error.to_string().contains("no values"), "{error}");
        }
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn few_kept_rows_are_gathered_into_full_batches() {
        // Ten batches of three rows, each with one listed key.
        let partition = (0..10)
            .map(|batch| {
                let rows = vec![
                    (batch * 3, Some("a")),
                    (batch * 3 + 1, Some("b")),
                    (batch * 3 + 2, None),
                ];
                batches(vec![rows], false).1.remove(0).remove(0)
            })
            .collect::<Vec<_>>();
        let schema = partition[0].schema();
        let input = TestMemoryExec::try_new_exec(&[partition], schema, None).unwrap();
        let plan = Arc::new(keyed(values(vec![Some("a")]), input, "path", false).unwrap());
        let context = SessionContext::new_with_config(SessionConfig::new().with_batch_size(8));
        let output = collect(Arc::clone(&plan) as _, context.task_ctx())
            .await
            .unwrap();
        let sizes = output
            .iter()
            .map(|batch| batch.num_rows())
            .collect::<Vec<_>>();
        assert_eq!(sizes, vec![8, 2]);
        let metrics = plan.metrics().unwrap();
        assert_eq!(metrics.output_rows(), Some(10));
        assert_eq!(
            metrics.sum_by_name("values").map(|value| value.as_usize()),
            Some(1)
        );
    }

    #[test]
    fn floating_point_keys_are_rejected() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "path",
            DataType::Float64,
            true,
        )]));
        let plan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[vec![]], schema, None).unwrap();
        assert!(keyed(Arc::clone(&plan), plan, "path", false).is_err());
    }

    #[tokio::test]
    async fn a_null_value_of_a_dictionary_is_a_null_key() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "path",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
        ]));
        // Keys 1 and 2 point at the null value of the dictionary.
        let paths = DictionaryArray::<Int32Type>::try_new(
            vec![0, 1, 1].into(),
            Arc::new(StringArray::from(vec![Some("a"), None])),
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3])), Arc::new(paths)],
        )
        .unwrap();
        for (keep_nulls, expected) in [(false, vec![1]), (true, vec![1, 2, 3])] {
            let input =
                TestMemoryExec::try_new_exec(&[vec![batch.clone()]], Arc::clone(&schema), None)
                    .unwrap();
            let plan = keyed(values(vec![Some("a")]), input, "path", keep_nulls).unwrap();
            assert_eq!(ids(Arc::new(plan)).await, expected);
        }
    }

    #[test]
    fn the_dynamic_filter_is_kept_only_by_an_input_that_holds_it() {
        let config = ConfigOptions::default();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(keyed(values(vec![Some("a")]), input(rows(), false), "path", false).unwrap());
        let plan = FilterPushdown::new_post_optimization()
            .optimize(plan, &config)
            .unwrap();
        let node = plan.downcast_ref::<ValueSetFilterExec>().unwrap();
        assert!(node.dynamic_filter.is_none());
        assert!(node.dynamic_expressions_produced().is_empty());
    }

    #[tokio::test]
    async fn a_filter_from_above_reaches_the_input_and_not_the_values() {
        let mut config = SessionConfig::new();
        config.options_mut().execution.parquet.pushdown_filters = true;
        let ctx = SessionContext::new_with_config(config);
        let listed = scan(&ctx, "v", vec![vec![(1, Some("a")), (2, Some("b"))]]).await;
        let scan = scan(&ctx, "t", vec![vec![(1, Some("a")), (2, Some("a"))]]).await;
        let node = keyed(listed, scan, "path", false).unwrap();
        let predicate = Arc::new(BinaryExpr::new(
            col("id", &node.schema()).unwrap(),
            Operator::Gt,
            lit(1i64),
        ));
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExec::try_new(predicate, Arc::new(node)).unwrap());
        let plan = FilterPushdown::new()
            .optimize(plan, ctx.state().config_options())
            .unwrap();
        let node = plan.downcast_ref::<ValueSetFilterExec>().unwrap();
        let input = displayable(node.input().as_ref()).one_line().to_string();
        assert!(input.contains("predicate=id@0 > 1"), "{input}");
        let listed = displayable(node.values().as_ref()).one_line().to_string();
        assert!(!listed.contains("predicate"), "{listed}");
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
    }

    #[test]
    fn new_children_keep_the_dynamic_filter() {
        let (plan, filter) = with_filter(
            keyed(values(vec![Some("a")]), input(rows(), false), "path", false).unwrap(),
        );
        let children = plan.children().into_iter().cloned().collect();
        let plan = (plan as Arc<dyn ExecutionPlan>)
            .replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
            .unwrap();
        let produced = plan.dynamic_expressions_produced();
        assert_eq!(produced.len(), 1);
        assert_eq!(
            produced.first().unwrap().expression_id(),
            filter.expression_id()
        );
    }

    #[tokio::test]
    async fn the_dynamic_filter_lists_the_values_once_they_are_read() {
        for dictionary in [false, true] {
            for keep_nulls in [false, true] {
                let (plan, filter) = with_filter(
                    keyed(
                        values(vec![Some("a"), Some("c"), None]),
                        input(rows(), dictionary),
                        "path",
                        keep_nulls,
                    )
                    .unwrap(),
                );
                let kept = ids(plan).await;
                assert!(filter.is_complete());
                assert_eq!(
                    kept_by(&filter, dictionary),
                    kept,
                    "{}",
                    filter.current().unwrap()
                );
            }
        }
    }

    #[tokio::test]
    async fn past_the_in_list_limits_the_dynamic_filter_looks_the_keys_up_in_the_set() {
        let mut config = SessionConfig::new();
        config
            .options_mut()
            .optimizer
            .hash_join_inlist_pushdown_max_distinct_values = 1;
        let context = SessionContext::new_with_config(config).task_ctx();
        let (plan, filter) = with_filter(
            keyed(
                values(vec![Some("a"), Some("c")]),
                input(rows(), true),
                "path",
                false,
            )
            .unwrap(),
        );
        collect(plan, context).await.unwrap();
        // Key "b" lies within the bounds but is not a value.
        assert_eq!(kept_by(&filter, true), vec![1, 4, 5]);
        assert!(
            filter
                .current()
                .unwrap()
                .to_string()
                .contains("IN (2 values)")
        );
    }

    #[tokio::test]
    async fn no_values_give_a_dynamic_filter_that_keeps_only_null_keys() {
        for keep_nulls in [false, true] {
            let (plan, filter) = with_filter(
                keyed(values(vec![None]), input(rows(), false), "path", keep_nulls).unwrap(),
            );
            ids(plan).await;
            let expected = if keep_nulls { vec![3, 6] } else { vec![] };
            assert_eq!(kept_by(&filter, false), expected);
        }
    }

    #[tokio::test]
    async fn a_reset_copy_keeps_every_row_until_it_reads_the_values() {
        let (plan, filter) = with_filter(
            keyed(values(vec![Some("a")]), input(rows(), false), "path", false).unwrap(),
        );
        ids(Arc::clone(&plan) as Arc<dyn ExecutionPlan>).await;
        assert_eq!(kept_by(&filter, false), vec![1, 5]);
        let reset = plan.reset_state().unwrap();
        assert!(!filter.is_complete());
        assert_eq!(kept_by(&filter, false), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(ids(reset).await, vec![1, 5]);
        assert!(filter.is_complete());
    }

    /// A Parquet scan of an in-memory store with one file of one batch for each partition.
    async fn scan(
        ctx: &SessionContext,
        store: &str,
        partitions: Vec<Vec<(i64, Option<&str>)>>,
    ) -> Arc<dyn ExecutionPlan> {
        let url = ObjectStoreUrl::parse(format!("memory://{store}/")).unwrap();
        let store = Arc::new(InMemory::new());
        ctx.register_object_store(url.as_ref(), store.clone());
        let (schema, partitions) = batches(partitions, false);
        let mut groups = vec![];
        for (index, partition) in partitions.iter().enumerate() {
            let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None).unwrap();
            for batch in partition {
                writer.write(batch).unwrap();
            }
            let bytes = writer.into_inner().unwrap();
            let path = format!("p{index}.parquet");
            let size = bytes.len() as u64;
            store
                .put(&ObjectPath::from(path.as_str()), bytes.into())
                .await
                .unwrap();
            groups.push(FileGroup::from(vec![PartitionedFile::new(path, size)]));
        }
        DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(
                url,
                Arc::new(ParquetSource::new(TableSchema::from(schema))),
            )
            .with_file_groups(groups)
            .build(),
        )
    }

    #[tokio::test]
    async fn a_scan_below_skips_the_files_without_a_listed_key() {
        let ctx = SessionContext::new();
        let scan = scan(
            &ctx,
            "t",
            vec![
                vec![(1, Some("a")), (2, Some("b"))],
                vec![(3, Some("c")), (4, Some("d"))],
            ],
        )
        .await;
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(keyed(values(vec![Some("a")]), scan, "path", false).unwrap());
        let plan = FilterPushdown::new_post_optimization()
            .optimize(plan, ctx.state().config_options())
            .unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(text.contains("DynamicFilter"), "{text}");
        let node = plan.downcast_ref::<ValueSetFilterExec>().unwrap();
        assert!(node.dynamic_filter.is_some());
        let scan = Arc::clone(node.input());
        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
        // The second file has no listed key, so the scan emits the rows of the first file
        // only.
        assert_eq!(scan.metrics().unwrap().output_rows(), Some(2));
    }

    /// A Parquet scan of an in-memory store with one file of the given ids for each
    /// value of the partition column `file`.
    async fn partitioned_scan(
        ctx: &SessionContext,
        files: Vec<(&str, Vec<i64>)>,
    ) -> Arc<dyn ExecutionPlan> {
        let url = ObjectStoreUrl::parse("memory://p/").unwrap();
        let store = Arc::new(InMemory::new());
        ctx.register_object_store(url.as_ref(), store.clone());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut groups = vec![];
        for (file, ids) in files {
            let batch =
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                    .unwrap();
            let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None).unwrap();
            writer.write(&batch).unwrap();
            let bytes = writer.into_inner().unwrap();
            let path = format!("{file}.parquet");
            let size = bytes.len() as u64;
            store
                .put(&ObjectPath::from(path.as_str()), bytes.into())
                .await
                .unwrap();
            groups.push(FileGroup::from(vec![
                PartitionedFile::new(path, size)
                    .with_partition_values(vec![ScalarValue::from(file)]),
            ]));
        }
        let table_schema = TableSchema::builder(schema)
            .with_table_partition_cols(vec![Arc::new(Field::new("file", DataType::Utf8, false))])
            .build();
        DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(url, Arc::new(ParquetSource::new(table_schema)))
                .with_file_groups(groups)
                .build(),
        )
    }

    #[tokio::test]
    async fn a_scan_below_skips_the_files_whose_partition_value_is_not_a_value() {
        // The IN list holds the values within the first limit and not within the second.
        for max_distinct_values in [150, 1] {
            let mut config = SessionConfig::new();
            config
                .options_mut()
                .optimizer
                .hash_join_inlist_pushdown_max_distinct_values = max_distinct_values;
            let ctx = SessionContext::new_with_config(config);
            let scan = partitioned_scan(
                &ctx,
                vec![("a", vec![1, 2]), ("b", vec![3, 4]), ("c", vec![5, 6])],
            )
            .await;
            let plan: Arc<dyn ExecutionPlan> =
                Arc::new(keyed(values(vec![Some("a"), Some("c")]), scan, "file", false).unwrap());
            let plan = FilterPushdown::new_post_optimization()
                .optimize(plan, ctx.state().config_options())
                .unwrap();
            let scan = Arc::clone(plan.children()[1]);
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
            assert_eq!(
                batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                4
            );
            // File "b" lies within the bounds of the values, and the scan skips it.
            assert_eq!(
                scan.metrics().unwrap().output_rows(),
                Some(4),
                "max_distinct_values={max_distinct_values}"
            );
        }
    }
}
