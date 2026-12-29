// SPDX-License-Identifier: Apache-2.0

use std::any::Any;
use std::mem::DropGuard;
use std::sync::Arc;
use std::time::Instant;

use datafusion::arrow::datatypes::Schema;
use datafusion::catalog::memory::DataSourceExec;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::datasource::physical_plan::{FileScanConfig, FileScanConfigBuilder, ParquetSource};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PiecewiseMergeJoinExec, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::unnest::UnnestExec;
use datafusion::physical_plan::windows::WindowAggExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, replace_children_if_necessary,
};
use datafusion_proto::protobuf::PhysicalPlanNode;
use futures::{StreamExt, TryStreamExt};
use log::debug;
use sail_common::actor::ActorHandle;
use sail_common_datafusion::extension::{TaskAttemptNumber, task_context_with_extension};
use sail_common_datafusion::schema_evolution::SchemaEvolutionPhysicalExprAdapterFactory;
use sail_physical_plan::first_row_per_key::FirstRowPerKeyExec;
use sail_physical_plan::hash_join_fallback::HashJoinFallbackExec;
use sail_telemetry::telemetry::global_metrics;
use sail_telemetry::{TracingExecOptions, trace_execution_plan};
use tokio_util::sync::CancellationToken;

use crate::error::{ExecutionError, ExecutionResult};
use crate::id::{TaskKey, TaskKeyDisplay};
use crate::plan::{
    CooperativeOutputExec, ShuffleReadExec, ShuffleWriteExec, StageInputExec,
    requires_eager_shuffle,
};
use crate::proto::{RemoteExecutionCodec, proto_to_physical_plan};
use crate::stream::accessor::TaskStreamFactory;
use crate::task::definition::{TaskDefinition, TaskInput, TaskOutput};
use crate::task_runner::{TaskRunnerActor, dynamic_filter};

pub(super) struct TaskPreparation {
    pub session_id: String,
    pub handle: ActorHandle<TaskRunnerActor>,
    pub celeborn: bool,
}

impl TaskPreparation {
    /// The returned schema belongs to ShuffleWriteExec's completion stream, not the stage's data.
    pub fn stream(
        self,
        key: TaskKey,
        definition: Arc<TaskDefinition>,
        proto: Arc<PhysicalPlanNode>,
        context: Arc<TaskContext>,
    ) -> SendableRecordBatchStream {
        preparation_stream(key.clone(), move |canceled| {
            self.execute_plan(&key, &definition, &proto, &canceled, context)
        })
    }

    fn execute_plan(
        &self,
        key: &TaskKey,
        definition: &TaskDefinition,
        proto: &PhysicalPlanNode,
        canceled: &CancellationToken,
        context: Arc<TaskContext>,
    ) -> ExecutionResult<SendableRecordBatchStream> {
        let context =
            task_context_with_extension(&context, Arc::new(TaskAttemptNumber(key.attempt)));
        let plan = proto_to_physical_plan(&context, &RemoteExecutionCodec, proto)?;
        let plan = self.rewrite_file_scans(plan)?;
        let (plan, execution_context) =
            dynamic_filter::push_join_dynamic_filters(plan, key.partition, Arc::clone(&context))?;
        let plan = self.rewrite_shuffle(
            key,
            &definition.inputs,
            &definition.output,
            plan,
            context.clone(),
        )?;
        let mut reads = vec![];
        plan.apply(|node| {
            if let Some(read) = node.downcast_ref::<ShuffleReadExec>() {
                reads.push(read.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        debug!(
            "{} execution plan\n{}",
            TaskKeyDisplay(key),
            DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
        );
        let plan = trace_execution_plan(
            plan,
            TracingExecOptions {
                metrics: global_metrics(),
                session_id: Some(self.session_id.clone()),
                job_id: Some(key.job_id.into()),
                stage: Some(key.stage),
                attempt: Some(key.attempt),
                operator_id: None,
            },
        )?;
        // The operators are wrapped after tracing, so that the wrappers take no operator IDs and
        // each traced operator keeps its own metrics.
        let plan = cooperative_outputs(plan)?;
        if canceled.is_cancelled() {
            return Err(ExecutionError::InternalError(
                "task canceled during preparation".into(),
            ));
        }
        let stream = plan.execute(key.partition, execution_context)?;
        Ok(release_unexecuted_on_drop(stream, reads))
    }

    fn rewrite_file_scans(
        &self,
        plan: Arc<dyn ExecutionPlan>,
    ) -> ExecutionResult<Arc<dyn ExecutionPlan>> {
        let result = plan.transform(|node| {
            if let Some(ds) = node.downcast_ref::<DataSourceExec>()
                && let Some(base_config) = ds.data_source().downcast_ref::<FileScanConfig>()
            {
                // DataFusion file scans can use process-local sibling state to let
                // partitions steal work from a shared queue of all file groups. In Sail
                // cluster mode each partition runs as an isolated task with its own
                // deserialized plan, so that queue would be recreated in every task and
                // every task would scan every file. Preserve-order disables sibling
                // work sharing and keeps each task on its own file group.
                let mut builder =
                    FileScanConfigBuilder::from(base_config.clone()).with_preserve_order(true);
                if ds.downcast_to_file_source::<ParquetSource>().is_some()
                    && base_config.expr_adapter_factory.is_none()
                {
                    let adapter_factory: Arc<dyn PhysicalExprAdapterFactory> =
                        Arc::new(SchemaEvolutionPhysicalExprAdapterFactory {});
                    builder = builder.with_expr_adapter(Some(adapter_factory));
                }
                return Ok(Transformed::yes(
                    DataSourceExec::from_data_source(builder.build()) as Arc<dyn ExecutionPlan>,
                ));
            }
            Ok(Transformed::no(node))
        });
        Ok(result.data()?)
    }

    fn rewrite_shuffle(
        &self,
        key: &TaskKey,
        inputs: &[TaskInput],
        output: &TaskOutput,
        plan: Arc<dyn ExecutionPlan>,
        context: Arc<TaskContext>,
    ) -> ExecutionResult<Arc<dyn ExecutionPlan>> {
        let mappers = plan.output_partitioning().partition_count();
        let streams =
            TaskStreamFactory::new(self.handle.clone(), context.clone(), self.celeborn, mappers);
        let result = {
            let streams = streams.clone();
            plan.transform(move |node| {
                if let Some(placeholder) = node.downcast_ref::<StageInputExec<usize>>() {
                    let Some(input) = inputs.get(*placeholder.input()) else {
                        return internal_err!(
                            "stage input index {} out of bounds for {}",
                            placeholder.input(),
                            TaskKeyDisplay(key)
                        );
                    };
                    return Ok(Transformed::yes(Arc::new(ShuffleReadExec::new(
                        streams.reader(key.clone(), input.clone(), placeholder.schema()),
                        placeholder.properties().clone(),
                        input.replicated,
                    ))));
                }
                Ok(Transformed::no(node))
            })
        };
        let plan = result.data()?;
        let schema = plan.schema();
        let partitioning = output.shuffle_partitioning(&context, &schema, &RemoteExecutionCodec)?;
        // The writer encodes the rows as they are written, without a channel column.
        let writer = streams.writer(
            key.clone(),
            output.clone(),
            partitioning.payload_schema(&schema),
        );
        let eager = requires_eager_shuffle(plan.as_ref());
        Ok(Arc::new(
            ShuffleWriteExec::new(plan, writer, partitioning).with_eager_flush(eager),
        ))
    }
}

/// Wraps each operator that can produce many batches without polling its inputs in
/// [`CooperativeOutputExec`], so that the task yields to the runtime while the operator produces
/// its output. A stop signal aborts a task only when the task yields.
fn cooperative_outputs(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    wrap_outputs(plan, true)
}

fn wrap_outputs(plan: Arc<dyn ExecutionPlan>, wrap: bool) -> Result<Arc<dyn ExecutionPlan>> {
    // A node that takes its type from its child, as a tracing wrapper does, is wrapped as a
    // whole, so that child is not wrapped again.
    let wrap_children = plan.downcast_delegate().is_none();
    let children = plan
        .children()
        .into_iter()
        .map(|child| wrap_outputs(Arc::clone(child), wrap_children))
        .collect::<Result<Vec<_>>>()?;
    let plan = replace_children_if_necessary(plan, children)?;
    let wrapped = (plan.as_ref() as &dyn Any).is::<CooperativeOutputExec>();
    if wrap && !wrapped && produces_output_without_input(&plan) {
        Ok(Arc::new(CooperativeOutputExec::new(plan)))
    } else {
        Ok(plan)
    }
}

/// A join or an unnest can produce many batches for one input batch. A sort, an aggregate, a
/// window over whole partitions, or a first row per key produces its output from memory once its
/// input ends.
fn produces_output_without_input(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<HashJoinExec>()
        || plan.is::<HashJoinFallbackExec>()
        || plan.is::<NestedLoopJoinExec>()
        || plan.is::<CrossJoinExec>()
        || plan.is::<SortMergeJoinExec>()
        || plan.is::<SymmetricHashJoinExec>()
        || plan.is::<PiecewiseMergeJoinExec>()
        || plan.is::<UnnestExec>()
        || plan.is::<SortExec>()
        || plan.is::<AggregateExec>()
        || plan.is::<WindowAggExec>()
        || plan.is::<FirstRowPerKeyExec>()
}

/// Releases the inputs the task never executed once its stream is dropped,
/// which happens when the task succeeds, fails, or is canceled.
fn release_unexecuted_on_drop(
    stream: SendableRecordBatchStream,
    reads: Vec<ShuffleReadExec>,
) -> SendableRecordBatchStream {
    let guard = DropGuard::new(reads, |reads| {
        for read in &reads {
            read.release_unexecuted();
        }
    });
    let schema = stream.schema();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream.map(move |item| {
            let _ = &guard;
            item
        }),
    ))
}

/// Dropping the pending stream cancels preparation cooperatively. The blocking task owns
/// its inputs and result, so Tokio drops an abandoned result even after the monitor exits.
fn preparation_stream(
    key: TaskKey,
    prepare: impl FnOnce(CancellationToken) -> ExecutionResult<SendableRecordBatchStream>
    + Send
    + 'static,
) -> SendableRecordBatchStream {
    let stream = futures::stream::once(async move {
        let canceled = CancellationToken::new();
        let _cancel_on_drop = canceled.clone().drop_guard();
        let queued = Instant::now();
        let span = fastrace::Span::enter_with_local_parent("TaskPreparation");
        tokio::task::spawn_blocking(move || {
            let _parent = span.set_local_parent();
            let started = Instant::now();
            if canceled.is_cancelled() {
                return Err(ExecutionError::InternalError(
                    "task canceled before preparation".into(),
                ));
            }
            let result = prepare(canceled);
            debug!(
                "{} preparation wait={:?} duration={:?}",
                TaskKeyDisplay(&key),
                started.duration_since(queued),
                started.elapsed()
            );
            result
        })
        .await
        .map_err(|error| DataFusionError::External(Box::new(error)))?
        .map_err(|error| DataFusionError::External(Box::new(error)))
    })
    .try_flatten();
    Box::pin(RecordBatchStreamAdapter::new(
        Arc::new(Schema::empty()),
        stream,
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use datafusion::arrow::array::{Int64Array, RecordBatch};
    use datafusion::arrow::compute::{SortOptions, concat_batches};
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::common::{JoinType, NullEquality};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::PartitionMode;
    use datafusion::prelude::SessionConfig;
    use futures::StreamExt;
    use tokio::sync::oneshot;

    use super::*;
    use crate::id::JobId;

    /// A hash join of `rows` rows with `rows` rows, all with the same key, from one batch on
    /// each side.
    #[expect(deprecated)]
    fn join_on_one_key(mode: PartitionMode, rows: i64) -> Result<Arc<dyn ExecutionPlan>> {
        let side = |name: &str| -> Result<Arc<dyn ExecutionPlan>> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new(name, DataType::Int64, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values((0..rows).map(|_| 0))),
                    Arc::new(Int64Array::from_iter_values(0..rows)),
                ],
            )?;
            let exec: Arc<dyn ExecutionPlan> =
                MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None)?;
            Ok(exec)
        };
        let on = vec![(
            Arc::new(Column::new("k", 0)) as _,
            Arc::new(Column::new("k", 0)) as _,
        )];
        Ok(Arc::new(HashJoinExec::try_new(
            side("a")?,
            side("b")?,
            on,
            None,
            &JoinType::Inner,
            None,
            mode,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    /// A sort of `batches` batches of 16,384 rows each, in the reverse order of the input.
    fn sort_in_reverse(batches: i64) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let input = (0..batches)
            .map(|batch| {
                let values = Int64Array::from_iter_values(batch * 16_384..(batch + 1) * 16_384);
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[input], Arc::clone(&schema), None)?;
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new(
            Arc::new(Column::new("v", 0)),
            SortOptions::default().desc(),
        )])
        .ok_or_else(|| DataFusionError::Internal("empty ordering".to_string()))?;
        Ok(Arc::new(SortExec::new(ordering, input)))
    }

    /// The wrapper at the root of the plan, if the root is wrapped.
    fn wrapper(plan: &Arc<dyn ExecutionPlan>) -> Option<&CooperativeOutputExec> {
        (plan.as_ref() as &dyn Any).downcast_ref()
    }

    /// Drains the plan in a task of batches of 1,024 rows and aborts the task once it yields.
    /// Returns whether the abort stopped the task, and the number of batches it received.
    async fn drain_and_abort(
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<(bool, usize), Box<dyn std::error::Error>> {
        let config = SessionConfig::new().with_batch_size(1_024);
        let context = Arc::new(TaskContext::default().with_session_config(config));
        let mut stream = plan.execute(0, context)?;
        let batches = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&batches);
        let task = tokio::spawn(async move {
            while let Some(batch) = stream.next().await {
                batch?;
                counted.fetch_add(1, Ordering::SeqCst);
            }
            Ok::<_, DataFusionError>(())
        });
        tokio::task::yield_now().await;
        task.abort();
        let aborted = task.await.is_err_and(|error| error.is_cancelled());
        Ok((aborted, batches.load(Ordering::SeqCst)))
    }

    // The task runs until it yields. Each operator below reads all of its input before its first
    // batch, so only the wrapper can make the task yield before the output ends.

    #[tokio::test]
    async fn a_task_is_aborted_while_a_join_produces_its_output()
    -> Result<(), Box<dyn std::error::Error>> {
        let plan = cooperative_outputs(join_on_one_key(PartitionMode::CollectLeft, 2_000)?)?;
        let (aborted, batches) = drain_and_abort(plan).await?;
        assert!(aborted);
        assert!(batches < 2_000 * 2_000 / 1_024);
        Ok(())
    }

    #[tokio::test]
    async fn a_task_is_aborted_while_a_sort_produces_its_output()
    -> Result<(), Box<dyn std::error::Error>> {
        let plan = cooperative_outputs(sort_in_reverse(64)?)?;
        let (aborted, batches) = drain_and_abort(plan).await?;
        assert!(aborted);
        assert!(batches < 64 * 16_384 / 1_024);
        Ok(())
    }

    #[test]
    fn a_hash_join_fallback_finds_its_wrapped_hash_join() -> Result<(), Box<dyn std::error::Error>>
    {
        let join = join_on_one_key(PartitionMode::Partitioned, 2_000)?;
        let fallback = HashJoinFallbackExec::try_wrap(&join, 1 << 20)?
            .ok_or("the hash join cannot fall back")?;
        let plan = cooperative_outputs(Arc::new(fallback))?;
        let fallback = wrapper(&plan)
            .ok_or("the fallback is not wrapped")?
            .children()[0]
            .downcast_ref::<HashJoinFallbackExec>()
            .ok_or("the wrapped plan is not the fallback")?;
        assert!(wrapper(fallback.input()).is_some());
        assert!(fallback.input().is::<HashJoinExec>());
        Ok(())
    }

    #[tokio::test]
    async fn a_wrapped_join_returns_the_rows_of_the_join() -> Result<(), Box<dyn std::error::Error>>
    {
        let join = join_on_one_key(PartitionMode::CollectLeft, 200)?;
        let context = Arc::new(TaskContext::default());
        let expected = collect(Arc::clone(&join), Arc::clone(&context)).await?;
        let actual = collect(cooperative_outputs(join)?, context).await?;
        assert_eq!(
            concat_batches(&expected[0].schema(), &expected)?.num_rows(),
            200 * 200
        );
        assert_eq!(
            concat_batches(&expected[0].schema(), &expected)?,
            concat_batches(&actual[0].schema(), &actual)?
        );
        Ok(())
    }

    #[test]
    fn a_wrapped_plan_is_not_wrapped_again() -> Result<(), Box<dyn std::error::Error>> {
        let plan = cooperative_outputs(join_on_one_key(PartitionMode::CollectLeft, 2_000)?)?;
        assert!(Arc::ptr_eq(&cooperative_outputs(Arc::clone(&plan))?, &plan));
        Ok(())
    }

    #[test]
    fn a_traced_join_is_wrapped_as_a_whole() -> Result<(), Box<dyn std::error::Error>> {
        let traced = trace_execution_plan(
            join_on_one_key(PartitionMode::CollectLeft, 2_000)?,
            TracingExecOptions::default(),
        )?;
        let plan = cooperative_outputs(Arc::clone(&traced))?;
        let wrapper = wrapper(&plan).ok_or("the traced join is not wrapped")?;
        assert!(Arc::ptr_eq(wrapper.children()[0], &traced));
        Ok(())
    }

    fn key() -> TaskKey {
        TaskKey {
            job_id: JobId::from(1),
            stage: 0,
            partition: 0,
            attempt: 0,
        }
    }

    #[tokio::test]
    async fn dropping_an_unpolled_stream_does_not_prepare() {
        let started = Arc::new(AtomicBool::new(false));
        let flag = started.clone();
        let stream = preparation_stream(key(), move |_| {
            flag.store(true, Ordering::SeqCst);
            Err(ExecutionError::InternalError("should never start".into()))
        });
        assert!(stream.schema().fields().is_empty());
        drop(stream);
        assert!(!started.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn preparation_errors_and_panics_are_stream_errors()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut stream = preparation_stream(key(), |_| {
            Err(ExecutionError::InvalidArgument("bad plan".into()))
        });
        assert!(
            stream
                .next()
                .await
                .ok_or("missing preparation error")?
                .is_err()
        );
        assert!(stream.next().await.is_none());
        let mut stream = preparation_stream(key(), |_| {
            std::panic::resume_unwind(Box::new("construction panic"))
        });
        assert!(stream.next().await.ok_or("missing panic error")?.is_err());
        Ok(())
    }

    struct DropSignal(Option<oneshot::Sender<()>>);

    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    #[tokio::test]
    async fn cancellation_during_preparation_drops_the_abandoned_result()
    -> Result<(), Box<dyn std::error::Error>> {
        let (started, ready) = oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let (observed, canceled) = oneshot::channel();
        let (dropped, result_dropped) = oneshot::channel();
        let mut stream = preparation_stream(key(), move |token| {
            let _ = started.send(());
            blocked
                .recv()
                .map_err(|e| ExecutionError::InternalError(e.to_string()))?;
            let _ = observed.send(token.is_cancelled());
            let guard = DropSignal(Some(dropped));
            let inner = futures::stream::once(async move {
                let _guard = guard;
                futures::future::pending().await
            });
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::new(Schema::empty()),
                inner,
            )))
        });
        let mut next = Box::pin(stream.next());
        assert!(futures::poll!(next.as_mut()).is_pending());
        ready.await?;
        drop(next);
        drop(stream);
        release.send(())?;
        assert!(canceled.await?);
        tokio::time::timeout(std::time::Duration::from_secs(5), result_dropped).await??;
        Ok(())
    }
}
