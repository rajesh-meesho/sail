// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::config::ConfigOptions;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::filter_pushdown::{FilterDescription, FilterPushdownPhase};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::{EmptyRecordBatchStream, RecordBatchStreamAdapter};
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use datafusion_common::{DataFusionError, Result, Statistics, internal_err};
use futures::stream::BoxStream;
use futures::{Stream, StreamExt, TryStreamExt, stream};

/// Merges partial aggregate states by their group keys through its child, a `PartialReduce`
/// aggregate, unless merging the first rows of a partition leaves most of them as separate
/// groups. The rest of that partition then passes through unmerged, since the final aggregate
/// accepts states that are not merged. The number of rows and the ratio of groups to rows are
/// DataFusion's options for skipping partial aggregation, which DataFusion applies to `Partial`
/// aggregates but not to `PartialReduce` aggregates.
///
/// A child that is not an unordered `PartialReduce` aggregate whose input and output have the
/// same fields is executed as it is. Otherwise the child runs as a copy over the probed rows and
/// the rest of its input, so the metrics and traces of the child itself stay empty.
#[derive(Debug)]
pub struct SkippableReduceExec {
    input: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
}

impl SkippableReduceExec {
    pub fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// Whether a partition of the child's input can pass through unmerged.
    pub fn can_skip(&self) -> bool {
        self.merge().is_some()
    }

    /// The child aggregate, if it merges states that can pass through. The merge outputs groups
    /// in hash order, so a child that reports an ordering is not merged here. The child may be
    /// wrapped by an operator that delegates downcasts to it, so the aggregate is returned as it
    /// is found, rather than as the child.
    fn merge(&self) -> Option<&AggregateExec> {
        let aggregate = self.input.downcast_ref::<AggregateExec>()?;
        (*aggregate.mode() == AggregateMode::PartialReduce
            && self.input.properties().output_ordering().is_none()
            && aggregate.input().schema().fields() == self.input.schema().fields())
        .then_some(aggregate)
    }
}

impl DisplayAs for SkippableReduceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "SkippableReduceExec")
    }
}

impl ExecutionPlan for SkippableReduceExec {
    fn name(&self) -> &'static str {
        "SkippableReduceExec"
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

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("SkippableReduceExec requires exactly one child");
        };
        Ok(Arc::new(Self::new(Arc::clone(input))))
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        // The output holds the rows of the child, with the same fields.
        FilterDescription::from_children(parent_filters, &self.children())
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
            [stats] => Ok(Arc::new(stats.as_ref().clone().to_inexact())),
            _ => internal_err!("SkippableReduceExec requires exactly one child"),
        }
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(aggregate) = self.merge() else {
            return self.input.execute(partition, context);
        };
        let options = &context.session_config().options().execution;
        let probe_rows = options.skip_partial_aggregation_probe_rows_threshold;
        let ratio = options.skip_partial_aggregation_probe_ratio_threshold;
        let skipped = MetricBuilder::new(&self.metrics).counter("skipped_partitions", partition);
        let output_rows = MetricBuilder::new(&self.metrics).output_rows(partition);
        let schema = self.input.schema();
        let states_schema = aggregate.input().schema();
        let mut input = aggregate.input().execute(partition, Arc::clone(&context))?;
        let aggregate: Arc<dyn ExecutionPlan> = Arc::new(aggregate.clone());
        let output = stream::once(async move {
            let mut probe = vec![];
            let mut rows = 0;
            let mut ended = false;
            while rows < probe_rows {
                match input.next().await {
                    Some(batch) => {
                        let batch = batch?;
                        rows += batch.num_rows();
                        probe.push(batch);
                    }
                    None => {
                        ended = true;
                        break;
                    }
                }
            }
            let merged = reduce(
                &aggregate,
                partition,
                &context,
                &states_schema,
                stream::iter(probe.into_iter().map(Ok)),
            )?
            .try_collect::<Vec<_>>()
            .await?;
            let groups = merged.iter().map(RecordBatch::num_rows).sum::<usize>();
            let merged = stream::iter(merged.into_iter().map(Ok));
            let output: BoxStream<'static, Result<RecordBatch>> = if ended {
                merged.boxed()
            } else if groups as f64 >= ratio * rows as f64 {
                skipped.add(1);
                merged.chain(input).boxed()
            } else {
                reduce(
                    &aggregate,
                    partition,
                    &context,
                    &states_schema,
                    merged.chain(input),
                )?
                .boxed()
            };
            Ok::<_, DataFusionError>(output)
        })
        .try_flatten()
        .inspect_ok(move |batch| output_rows.add(batch.num_rows()));
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
    }
}

/// Executes partition `partition` of the aggregate over the given states.
fn reduce(
    aggregate: &Arc<dyn ExecutionPlan>,
    partition: usize,
    context: &Arc<TaskContext>,
    schema: &SchemaRef,
    states: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> Result<SendableRecordBatchStream> {
    let source: Arc<dyn PartitionStream> = Arc::new(OneStream {
        schema: Arc::clone(schema),
        stream: Mutex::new(Some(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(schema),
            states,
        )))),
    });
    let input = StreamingTableExec::try_new(
        Arc::clone(schema),
        vec![source; partition + 1],
        None,
        vec![],
        false,
        None,
    )?;
    Arc::clone(aggregate)
        .replace_children(
            vec![Arc::new(input)],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?
        .execute(partition, Arc::clone(context))
}

/// A stream that the first execution takes. Later executions are empty.
struct OneStream {
    schema: SchemaRef,
    stream: Mutex<Option<SendableRecordBatchStream>>,
}

impl std::fmt::Debug for OneStream {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("OneStream")
            .field("schema", &self.schema)
            .finish()
    }
}

impl PartitionStream for OneStream {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let stream = self.stream.lock().ok().and_then(|mut stream| stream.take());
        stream.unwrap_or_else(|| Box::pin(EmptyRecordBatchStream::new(Arc::clone(&self.schema))))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::aggregates::PhysicalGroupBy;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_common::DataFusionError;

    use super::*;

    /// An operator over one input that delegates downcasts to it, as execution tracing does.
    #[derive(Debug)]
    struct Delegating(Arc<dyn ExecutionPlan>);

    impl DisplayAs for Delegating {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "Delegating")
        }
    }

    impl ExecutionPlan for Delegating {
        fn name(&self) -> &'static str {
            "Delegating"
        }

        fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
            Some(self.0.as_ref())
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            self.0.properties()
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.0]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let child = children
                .pop()
                .ok_or_else(|| DataFusionError::Internal("expected a child".to_string()))?;
            Ok(Arc::new(Delegating(child)))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            self.0.execute(partition, context)
        }
    }

    /// A merge of the sums of `v` by `k` over two batches of states in one partition, with the
    /// aggregate below a [`Delegating`] operator if `delegated` is true.
    fn merge(delegated: bool) -> Result<Arc<SkippableReduceExec>> {
        let rows = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let sum = AggregateExprBuilder::new(sum_udaf(), vec![col("v", &rows)?])
            .schema(Arc::clone(&rows))
            .alias("s")
            .build()?;
        let states = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("s[sum]", DataType::Int64, true),
        ]));
        let batch = |keys: Vec<i64>, sums: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&states),
                vec![
                    Arc::new(Int64Array::from(keys)),
                    Arc::new(Int64Array::from(sums)),
                ],
            )
        };
        let input = MemorySourceConfig::try_new_exec(
            &[vec![
                batch(vec![1, 1, 2], vec![1, 2, 3])?,
                batch(vec![1, 2, 2], vec![4, 5, 6])?,
            ]],
            Arc::clone(&states),
            None,
        )?;
        let reduce = AggregateExec::try_new(
            AggregateMode::PartialReduce,
            PhysicalGroupBy::new_single(vec![(col("k", &states)?, "k".to_string())]),
            vec![Arc::new(sum)],
            vec![None],
            input,
            rows,
        )?;
        let reduce: Arc<dyn ExecutionPlan> = Arc::new(reduce);
        let reduce = if delegated {
            Arc::new(Delegating(reduce))
        } else {
            reduce
        };
        Ok(Arc::new(SkippableReduceExec::new(reduce)))
    }

    /// Returns the number of output rows, the sums by key, and the number of skipped partitions.
    async fn run(
        probe: Option<(usize, f64)>,
        delegated: bool,
    ) -> Result<(usize, Vec<(i64, i64)>, usize)> {
        let mut config = SessionConfig::new();
        if let Some((rows, ratio)) = probe {
            let execution = &mut config.options_mut().execution;
            execution.skip_partial_aggregation_probe_rows_threshold = rows;
            execution.skip_partial_aggregation_probe_ratio_threshold = ratio;
        }
        let merge = merge(delegated)?;
        assert!(merge.can_skip());
        let plan = Arc::clone(&merge) as Arc<dyn ExecutionPlan>;
        let batches = collect(plan, SessionContext::new_with_config(config).task_ctx()).await?;
        let mut sums = std::collections::BTreeMap::new();
        let mut rows = 0;
        for batch in &batches {
            let column = |index: usize| {
                batch
                    .column(index)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .cloned()
                    .ok_or_else(|| DataFusionError::Internal("expected Int64".to_string()))
            };
            let (keys, values) = (column(0)?, column(1)?);
            for row in 0..batch.num_rows() {
                *sums.entry(keys.value(row)).or_insert(0) += values.value(row);
            }
            rows += batch.num_rows();
        }
        let skipped = merge
            .metrics()
            .and_then(|metrics| metrics.sum_by_name("skipped_partitions"))
            .map_or(0, |value| value.as_usize());
        Ok((rows, sums.into_iter().collect(), skipped))
    }

    #[tokio::test]
    async fn states_are_merged_or_pass_through_after_the_probe() -> Result<()> {
        let sums = vec![(1, 7), (2, 14)];
        for delegated in [false, true] {
            // The input ends within the probe, and is merged.
            assert_eq!(run(None, delegated).await?, (2, sums.clone(), 0));
            // The first batch is merged, and the second passes through.
            assert_eq!(run(Some((1, 0.0)), delegated).await?, (5, sums.clone(), 1));
            // The first batch reduces its rows enough, so all rows are merged.
            assert_eq!(run(Some((1, 1.5)), delegated).await?, (2, sums.clone(), 0));
        }
        Ok(())
    }
}
