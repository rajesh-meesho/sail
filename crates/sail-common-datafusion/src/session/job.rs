// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result, exec_err};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::SessionContext;
use futures::{Stream, StreamExt, TryStreamExt, future, stream};
use tokio_util::sync::CancellationToken;

use crate::extension::{SessionExtension, SessionExtensionAccessor};
pub use crate::session::access_cleanup::{
    AccessCleanupExec, AccessCleanupNode, AccessCleanupStream, extract_access_cleanups,
    strip_access_cleanup_nodes,
};

#[tonic::async_trait]
pub trait JobRunner: Send + Sync + 'static {
    /// Executes a plan.
    async fn execute(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<SendableRecordBatchStream>;

    /// Returns the distributed execution plan for EXPLAIN output.
    fn explain(&self, plan: Arc<dyn ExecutionPlan>) -> Result<String>;

    async fn stop(&self);
}

pub struct JobService {
    runner: Box<dyn JobRunner>,
}

impl JobService {
    pub fn new(runner: Box<dyn JobRunner>) -> Self {
        Self { runner }
    }

    pub fn runner(&self) -> &dyn JobRunner {
        self.runner.as_ref()
    }

    /// Executes the plan of a statement, then the post-commit jobs that its commits ask for,
    /// once its output has ended without an error. The jobs run with `ctx`, which has no job
    /// list, so the commits of the jobs ask for no further jobs.
    pub async fn execute(
        &self,
        ctx: &SessionContext,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<SendableRecordBatchStream> {
        let jobs = Arc::new(PostCommitJobs::default());
        // The statement runs with a copy of the session state that carries the job list. A
        // runner takes only the extensions, the task context and the runtime from it, so
        // nothing that the statement writes to the session is lost with the copy.
        let mut state = ctx.state();
        state.config_mut().set_extension(Arc::clone(&jobs));
        let input = self
            .runner
            .execute(&SessionContext::new_with_state(state), plan)
            .await?;
        let schema = input.schema();
        let failed = Arc::new(AtomicBool::new(false));
        let input = input.inspect_err({
            let failed = Arc::clone(&failed);
            move |_| failed.store(true, Ordering::Relaxed)
        });
        let ctx = ctx.clone();
        let jobs = stream::once(async move {
            if !failed.load(Ordering::Relaxed) {
                jobs.run(&ctx).await?;
            }
            Ok::<_, DataFusionError>(None::<RecordBatch>)
        })
        .try_filter_map(future::ok);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            input.chain(jobs),
        )))
    }
}

impl SessionExtension for JobService {
    fn name() -> &'static str {
        "JobService"
    }
}

/// Work that a commit leaves for after its statement, such as compacting the files that it
/// wrote. It runs as a job of its own once the output of the statement has ended.
///
/// `finish` is not called when the statement fails, when it is cancelled, or when its output
/// is dropped while a job runs. A job releases what it holds when it is dropped.
#[tonic::async_trait]
pub trait PostCommitJob: Send + Sync + 'static {
    /// Plans the job, or returns nothing when there is no work left.
    async fn plan(&self, ctx: &SessionContext) -> Result<Option<Arc<dyn ExecutionPlan>>>;

    /// Receives the outcome of planning and running the job. An error that it returns fails
    /// the statement, and the jobs after it do not run.
    fn finish(&self, result: Result<()>) -> Result<()>;
}

/// The post-commit jobs of one statement, in the order that its commits ask for them. A commit
/// that does not run under [`JobService::execute`], such as a commit of a streaming query or of
/// EXPLAIN ANALYZE, has no such list and leaves no jobs.
#[derive(Default)]
pub struct PostCommitJobs {
    jobs: Mutex<Vec<Arc<dyn PostCommitJob>>>,
}

impl PostCommitJobs {
    pub fn push(&self, job: Arc<dyn PostCommitJob>) {
        self.jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(job);
    }

    fn take(&self) -> Vec<Arc<dyn PostCommitJob>> {
        std::mem::take(&mut *self.jobs.lock().unwrap_or_else(PoisonError::into_inner))
    }

    async fn run(&self, ctx: &SessionContext) -> Result<()> {
        let jobs = self.take();
        if jobs.is_empty() {
            return Ok(());
        }
        let service = ctx.extension::<JobService>()?;
        for job in jobs {
            let result = async {
                let Some(plan) = job.plan(ctx).await? else {
                    return Ok(());
                };
                service
                    .runner()
                    .execute(ctx, plan)
                    .await?
                    .try_for_each(|_| future::ok(()))
                    .await
            }
            .await;
            job.finish(result)?;
        }
        Ok(())
    }
}

impl SessionExtension for PostCommitJobs {
    fn name() -> &'static str {
        "PostCommitJobs"
    }
}

/// Cancels query consumers when their server or driver shuts down.
#[derive(Default)]
pub struct QueryCancellation {
    signal: CancellationToken,
}

impl QueryCancellation {
    pub fn cancel(&self) {
        self.signal.cancel();
    }

    pub async fn cancelled(&self) {
        self.signal.cancelled().await;
    }

    fn from_context(ctx: &SessionContext) -> Option<Arc<Self>> {
        ctx.state_ref().read().config().get_extension::<Self>()
    }

    pub fn cancel_stream_on_shutdown(
        ctx: &SessionContext,
        input: SendableRecordBatchStream,
    ) -> SendableRecordBatchStream {
        let Some(shutdown) = Self::from_context(ctx) else {
            return input;
        };
        let schema = input.schema();
        let stream = shutdown.cancel_stream(input, || {
            exec_err!("query cancelled because the server is shutting down")
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    /// Observe shutdown at the consumer, even if the producer is still finishing a batch.
    pub fn cancel_stream<T>(
        self: Arc<Self>,
        mut input: impl Stream<Item = T> + Unpin,
        cancelled_item: impl Fn() -> T,
    ) -> impl Stream<Item = T> {
        let mut cancelled = Box::pin(self.signal.clone().cancelled_owned());
        let mut done = false;
        stream::poll_fn(move |cx| {
            if done {
                return Poll::Ready(None);
            }

            if cancelled.as_mut().poll(cx).is_pending() {
                let next = Pin::new(&mut input).poll_next(cx);
                // Shutdown can also wake the inner stream and make it report EOF.
                if !self.signal.is_cancelled() {
                    done = matches!(next, Poll::Ready(None));
                    return next;
                }
            }

            // Deliver the error before dropping the input. Its cleanup may wait for a Python UDF.
            done = true;
            Poll::Ready(Some(cancelled_item()))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use datafusion::arrow::datatypes::Schema;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::prelude::SessionConfig;

    use super::*;

    type Log = Arc<Mutex<Vec<String>>>;

    fn entries(log: &Log) -> Vec<String> {
        log.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn record(log: &Log, entry: impl Into<String>) {
        log.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(entry.into());
    }

    /// Runs a plan to an empty output, or to an error for a failing statement. A plan that
    /// runs with a job list moves the jobs of `jobs` into it, as a commit does.
    struct TestRunner {
        jobs: Mutex<Vec<Arc<dyn PostCommitJob>>>,
        fail: bool,
        log: Log,
    }

    #[tonic::async_trait]
    impl JobRunner for TestRunner {
        async fn execute(
            &self,
            ctx: &SessionContext,
            plan: Arc<dyn ExecutionPlan>,
        ) -> Result<SendableRecordBatchStream> {
            if let Some(list) = ctx.state().config().get_extension::<PostCommitJobs>() {
                record(&self.log, "statement");
                let jobs =
                    std::mem::take(&mut *self.jobs.lock().unwrap_or_else(PoisonError::into_inner));
                for job in jobs {
                    list.push(job);
                }
            }
            let output: Vec<Result<RecordBatch>> = if self.fail {
                vec![exec_err!("statement failed")]
            } else {
                vec![]
            };
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                plan.schema(),
                stream::iter(output),
            )))
        }

        fn explain(&self, _plan: Arc<dyn ExecutionPlan>) -> Result<String> {
            Ok(String::new())
        }

        async fn stop(&self) {}
    }

    #[derive(Default, Clone, Copy)]
    enum Outcome {
        #[default]
        Run,
        FailPlan,
        FailFinish,
        Wait,
    }

    struct TestJob {
        name: &'static str,
        outcome: Outcome,
        log: Log,
    }

    impl Drop for TestJob {
        fn drop(&mut self) {
            record(&self.log, format!("drop {}", self.name));
        }
    }

    #[tonic::async_trait]
    impl PostCommitJob for TestJob {
        async fn plan(&self, _ctx: &SessionContext) -> Result<Option<Arc<dyn ExecutionPlan>>> {
            record(&self.log, format!("plan {}", self.name));
            match self.outcome {
                Outcome::FailPlan => exec_err!("plan failed"),
                Outcome::Wait => future::pending().await,
                Outcome::Run | Outcome::FailFinish => {
                    Ok(Some(Arc::new(EmptyExec::new(Arc::new(Schema::empty())))))
                }
            }
        }

        fn finish(&self, result: Result<()>) -> Result<()> {
            let outcome = match &result {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            };
            record(&self.log, format!("finish {} {outcome}", self.name));
            match self.outcome {
                Outcome::FailFinish => exec_err!("finish failed"),
                _ => Ok(()),
            }
        }
    }

    fn statement(
        jobs: &[(&'static str, Outcome)],
        fail: bool,
    ) -> (SessionContext, Arc<dyn ExecutionPlan>, Log) {
        let log = Log::default();
        let runner = TestRunner {
            jobs: Mutex::new(
                jobs.iter()
                    .map(|(name, outcome)| {
                        Arc::new(TestJob {
                            name,
                            outcome: *outcome,
                            log: Arc::clone(&log),
                        }) as Arc<dyn PostCommitJob>
                    })
                    .collect(),
            ),
            fail,
            log: Arc::clone(&log),
        };
        let config =
            SessionConfig::new().with_extension(Arc::new(JobService::new(Box::new(runner))));
        let plan = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        (SessionContext::new_with_config(config), plan, log)
    }

    async fn run(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> Result<()> {
        ctx.extension::<JobService>()?
            .execute(ctx, plan)
            .await?
            .try_for_each(|_| future::ok(()))
            .await
    }

    #[tokio::test]
    async fn jobs_run_in_order_after_the_output_ends() -> Result<()> {
        let (ctx, plan, log) = statement(&[("a", Outcome::Run), ("b", Outcome::Run)], false);
        let stream = ctx.extension::<JobService>()?.execute(&ctx, plan).await?;
        assert_eq!(entries(&log), ["statement"]);
        stream.try_for_each(|_| future::ok(())).await?;
        // The jobs run with the caller's context, so their own plans push no further jobs.
        assert_eq!(
            entries(&log),
            [
                "statement",
                "plan a",
                "finish a ok",
                "drop a",
                "plan b",
                "finish b ok",
                "drop b"
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn no_job_runs_after_an_output_error() -> Result<()> {
        let (ctx, plan, log) = statement(&[("a", Outcome::Run)], true);
        assert!(run(&ctx, plan).await.is_err());
        assert_eq!(entries(&log), ["statement", "drop a"]);
        Ok(())
    }

    #[tokio::test]
    async fn an_error_from_finish_fails_the_statement_and_skips_later_jobs() -> Result<()> {
        let (ctx, plan, log) = statement(&[("a", Outcome::FailFinish), ("b", Outcome::Run)], false);
        let error = run(&ctx, plan).await.err().map(|e| e.to_string());
        assert!(error.is_some_and(|e| e.contains("finish failed")));
        assert_eq!(
            entries(&log),
            ["statement", "plan a", "finish a ok", "drop a", "drop b"]
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_plan_error_reaches_finish() -> Result<()> {
        let (ctx, plan, log) = statement(&[("a", Outcome::FailPlan), ("b", Outcome::Run)], false);
        run(&ctx, plan).await?;
        let log = entries(&log);
        assert!(log[2].starts_with("finish a ") && log[2].contains("plan failed"));
        assert_eq!(log[3..], ["drop a", "plan b", "finish b ok", "drop b"]);
        Ok(())
    }

    #[tokio::test]
    async fn dropping_the_output_during_a_job_drops_the_job() -> Result<()> {
        let (ctx, plan, log) = statement(&[("a", Outcome::Wait)], false);
        let mut stream = ctx.extension::<JobService>()?.execute(&ctx, plan).await?;
        let next = tokio::time::timeout(Duration::from_millis(50), stream.next()).await;
        assert!(next.is_err());
        assert_eq!(entries(&log), ["statement", "plan a"]);
        drop(stream);
        assert_eq!(entries(&log), ["statement", "plan a", "drop a"]);
        Ok(())
    }
}
