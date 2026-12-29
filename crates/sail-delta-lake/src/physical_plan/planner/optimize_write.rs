// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::compute::SortOptions;
use datafusion::common::{DataFusionError, Result};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, LexRequirement, PhysicalSortExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use sail_common_datafusion::datasource::RowLevelCommand;
use sail_physical_plan::writer_route::WriterRepartitionExec;

use super::context::PlannerContext;
use super::utils::prepare_delta_writer_input;
use crate::options::{
    session_merge_repartitions_before_write, session_optimize_write,
    session_optimize_write_bin_size,
};
use crate::physical_plan::create_projection;

const OPTIMIZE_WRITE_PROPERTY: &str = "delta.autoOptimize.optimizeWrite";

/// Whether a write of new rows is optimized, from the write option, then the session
/// configuration, then the table property, as in Delta Lake.
pub(super) fn optimize_write_enabled(ctx: &PlannerContext<'_>) -> Result<bool> {
    let configuration = match (&ctx.config().create_actions, ctx.table_snapshot()) {
        (Some((_, metadata)), _) => metadata.configuration(),
        (None, Some(snapshot)) => snapshot.metadata().configuration(),
        (None, None) => ctx.metadata_configuration(),
    };
    optimize_write_setting(ctx, configuration)
}

/// Whether a write is optimized, from the write option, then the session configuration, then
/// the table property in `configuration`.
fn optimize_write_setting(
    ctx: &PlannerContext<'_>,
    configuration: &HashMap<String, String>,
) -> Result<bool> {
    if let Some(enabled) = ctx.options().optimize_write {
        return Ok(enabled);
    }
    if let Some(enabled) = session_optimize_write(ctx.session().config())? {
        return Ok(enabled);
    }
    configuration
        .get(OPTIMIZE_WRITE_PROPERTY)
        .map(|value| {
            value.to_ascii_lowercase().parse::<bool>().map_err(|_| {
                DataFusionError::Plan(format!(
                    "{OPTIMIZE_WRITE_PROPERTY} must be a boolean, got: {value}"
                ))
            })
        })
        .transpose()
        .map(|enabled| enabled.unwrap_or(false))
}

/// The input of a `DeltaWriterExec`, with the bin size of the write when it is optimized.
pub(super) struct WriterInput {
    pub plan: Arc<dyn ExecutionPlan>,
    pub bin_size: Option<u64>,
}

impl WriterInput {
    fn plain(plan: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            plan,
            bin_size: None,
        }
    }
}

/// Builds the input of a `DeltaWriterExec` for a write of new rows, optimized when the write
/// asks for it and has no file sort order or clustering.
pub(super) fn prepare_write_input(
    ctx: &PlannerContext<'_>,
    input: Arc<dyn ExecutionPlan>,
    sort_order: Option<LexRequirement>,
) -> Result<WriterInput> {
    if sort_order.is_none() && ctx.config().cluster_by.is_none() && optimize_write_enabled(ctx)? {
        prepare_optimized_delta_writer_input(ctx, input, ctx.partition_columns())
    } else {
        prepare_delta_writer_input(input, ctx.partition_columns(), sort_order)
            .map(WriterInput::plain)
    }
}

/// Builds the input of a `DeltaWriterExec` for a DELETE, UPDATE or MERGE that rewrites rows,
/// optimized when the write asks for it or the table property in `configuration` does, and for a
/// MERGE into a partitioned table unless `spark.databricks.delta.merge.repartitionBeforeWrite.enabled`
/// is `false`.
pub(super) fn prepare_row_level_write_input(
    ctx: &PlannerContext<'_>,
    command: &RowLevelCommand,
    configuration: &HashMap<String, String>,
    input: Arc<dyn ExecutionPlan>,
    partition_columns: &[String],
) -> Result<WriterInput> {
    // Delta Lake repartitions the rows that a MERGE writes by the partition columns, so one task
    // writes each table partition. The route keeps the few files per table partition and writes a
    // large table partition with several tasks.
    let merge_route = matches!(command, RowLevelCommand::Merge)
        && !partition_columns.is_empty()
        && session_merge_repartitions_before_write(ctx.session().config())?;
    if merge_route || optimize_write_setting(ctx, configuration)? {
        prepare_optimized_delta_writer_input(ctx, input, partition_columns)
    } else {
        prepare_delta_writer_input(input, partition_columns, None).map(WriterInput::plain)
    }
}

/// Builds the input of a `DeltaWriterExec` for an optimized write.
///
/// Each task adds up the bytes of each table partition in its rows. A table partition that
/// reaches the bin size stays in its task. The rows of a smaller one move to a few tasks that
/// start at the task given by the hash of their partition values, about one task for each bin
/// size of the table partition, so its small parts from every task are written together. Each
/// writer task then sorts the rows that it receives by the partition columns. The partitions
/// that the query asks for do not change this, as in Delta Lake.
///
/// The bin size is `spark.databricks.delta.optimizeWrite.binSize` and counts uncompressed value
/// bytes, where Delta Lake counts the compressed bytes of its shuffle, so a bin holds fewer rows
/// than in Delta Lake.
fn prepare_optimized_delta_writer_input(
    ctx: &PlannerContext<'_>,
    input: Arc<dyn ExecutionPlan>,
    partition_columns: &[String],
) -> Result<WriterInput> {
    // The optimizer sets the partitions of the input later, so the writer tasks follow the
    // target partitions of the session.
    let tasks = ctx.session().config().target_partitions().max(1);
    let input: Arc<dyn ExecutionPlan> = if partition_columns.is_empty() {
        input
    } else {
        create_projection(input, partition_columns.to_vec())?
    };
    let schema = input.schema();
    let columns = schema.fields().len();
    let key_columns = (columns - partition_columns.len()..columns).collect::<Vec<_>>();
    let bin_size = session_optimize_write_bin_size(ctx.session().config())?;
    let target_bytes =
        usize::try_from(bin_size).map_err(|e| DataFusionError::Plan(e.to_string()))?;
    let repartition: Arc<dyn ExecutionPlan> = Arc::new(WriterRepartitionExec::try_new(
        input,
        key_columns.clone(),
        tasks,
        target_bytes,
    )?);
    // The order that `DeltaWriterExec` requires of the partition columns.
    let ordering = LexOrdering::new(key_columns.iter().map(|index| {
        PhysicalSortExpr::new(
            Arc::new(Column::new(schema.field(*index).name(), *index)),
            SortOptions {
                descending: false,
                nulls_first: false,
            },
        )
    }));
    let plan = match ordering {
        Some(ordering) => {
            Arc::new(SortExec::new(ordering, repartition).with_preserve_partitioning(true))
        }
        None => repartition,
    };
    Ok(WriterInput {
        plan,
        bin_size: Some(bin_size),
    })
}
