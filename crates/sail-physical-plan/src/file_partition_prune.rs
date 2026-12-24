// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, OnceLock};

use datafusion::arrow::array::{Array, ArrayRef, AsArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, apply_expression_roots,
    replace_children_if_necessary,
};
use datafusion_common::{Result, ScalarValue, Statistics, plan_datafusion_err, plan_err};
use sail_common_datafusion::input_file::file_reading_source;

/// Reads only the files of a file scan whose partition values satisfy a predicate.
///
/// The predicate refers to the partition columns of the scan by their position among
/// them, or to no column. It is evaluated when the node is first executed, so it may read
/// the results of scalar subqueries. Each selected file stays in its file group, so every
/// partition reads a subset of its own files whatever the other partitions select, as when
/// each task of a cluster stage selects on its own.
///
/// The input is the scan, possibly below operators with a single input that keep its
/// rows, such as those added to trace execution. A file whose partition values the
/// predicate cannot evaluate is read.
#[derive(Debug)]
pub struct FilePartitionPruneExec {
    input: Arc<dyn ExecutionPlan>,
    predicate: Arc<dyn PhysicalExpr>,
    /// The input over the selected files, created when the node is first executed.
    selected: OnceLock<Arc<dyn ExecutionPlan>>,
    metrics: ExecutionPlanMetricsSet,
}

impl FilePartitionPruneExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, predicate: Arc<dyn PhysicalExpr>) -> Self {
        Self {
            input,
            predicate,
            selected: OnceLock::new(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// The schema of the partition columns of the file scan of `input`, which the
    /// predicate is evaluated against.
    pub fn partition_schema(input: &Arc<dyn ExecutionPlan>) -> Result<SchemaRef> {
        let config = find_file_scan(input).ok_or_else(|| {
            plan_datafusion_err!("FilePartitionPruneExec requires a file scan input")
        })?;
        Ok(partition_schema_of(config))
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn predicate(&self) -> &Arc<dyn PhysicalExpr> {
        &self.predicate
    }

    fn select(&self) -> Arc<dyn ExecutionPlan> {
        match self.try_select() {
            Ok(Some(plan)) => plan,
            Ok(None) | Err(_) => Arc::clone(&self.input),
        }
    }

    fn try_select(&self) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(config) = find_file_scan(&self.input) else {
            return Ok(None);
        };
        let files = config
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .collect::<Vec<_>>();
        if files.is_empty() {
            return Ok(None);
        }
        let schema = partition_schema_of(config);
        let keep = match evaluate_partition_predicate(&self.predicate, &schema, &files) {
            Ok(keep) => keep.into_iter().map(Some).collect::<Vec<_>>(),
            // An error for the values of one file, such as a value that a cast rejects,
            // fails the whole batch, so each file is evaluated on its own.
            Err(_) => files
                .iter()
                .map(|file| {
                    evaluate_partition_predicate(&self.predicate, &schema, &[*file])
                        .ok()
                        .and_then(|keep| keep.first().copied())
                })
                .collect(),
        };
        let pruned = keep.iter().filter(|keep| **keep == Some(false)).count();
        let unevaluated = keep.iter().filter(|keep| keep.is_none()).count();
        MetricBuilder::new(&self.metrics)
            .global_counter("files_pruned")
            .add(pruned);
        MetricBuilder::new(&self.metrics)
            .global_counter("files_selected")
            .add(files.len() - pruned);
        MetricBuilder::new(&self.metrics)
            .global_counter("files_unevaluated")
            .add(unevaluated);
        if pruned == 0 {
            return Ok(None);
        }

        let mut keep = keep.into_iter().map(|keep| keep.unwrap_or(true));
        let groups = config
            .file_groups
            .iter()
            .map(|group| {
                FileGroup::new(
                    group
                        .iter()
                        .filter(|_| keep.next().unwrap_or(true))
                        .cloned()
                        .collect(),
                )
            })
            .collect();
        let scan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_file_groups(groups)
                .build(),
        );
        replace_file_scan(&self.input, scan).map(Some)
    }
}

fn partition_schema_of(config: &FileScanConfig) -> SchemaRef {
    Arc::new(Schema::new(
        file_reading_source(config)
            .table_schema()
            .table_partition_cols()
            .iter()
            .cloned()
            .collect::<Vec<_>>(),
    ))
}

/// Returns the configuration of the file scan that `plan` is, or that is below operators
/// of `plan` with a single input.
fn find_file_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<&FileScanConfig> {
    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        return source.data_source().downcast_ref::<FileScanConfig>();
    }
    match plan.children().as_slice() {
        [child] => find_file_scan(child),
        _ => None,
    }
}

fn replace_file_scan(
    plan: &Arc<dyn ExecutionPlan>,
    scan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if plan.is::<DataSourceExec>() {
        return Ok(scan);
    }
    match plan.children().as_slice() {
        [child] => {
            let child = replace_file_scan(child, scan)?;
            replace_children_if_necessary(Arc::clone(plan), vec![child])
        }
        _ => plan_err!("FilePartitionPruneExec requires a file scan input"),
    }
}

/// Returns, for each file, whether its partition values satisfy the predicate.
fn evaluate_partition_predicate(
    predicate: &Arc<dyn PhysicalExpr>,
    partition_schema: &SchemaRef,
    files: &[&PartitionedFile],
) -> Result<Vec<bool>> {
    let columns = partition_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| -> Result<ArrayRef> {
            let values = files
                .iter()
                .map(|file| {
                    file.partition_values.get(index).cloned().ok_or_else(|| {
                        plan_datafusion_err!("file has no value for partition column {index}")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let array = ScalarValue::iter_to_array(values)?;
            if array.data_type() == field.data_type() {
                Ok(array)
            } else {
                Ok(cast(&array, field.data_type())?)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    // Partition values may be null even when the column is declared non-nullable.
    let schema = Arc::new(Schema::new(
        partition_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(files.len())),
    )?;
    let result = predicate.evaluate(&batch)?.into_array(files.len())?;
    let Some(result) = result.as_boolean_opt() else {
        return plan_err!("partition predicate is not a boolean expression");
    };
    Ok((0..files.len())
        .map(|i| result.is_valid(i) && result.value(i))
        .collect())
}

impl DisplayAs for FilePartitionPruneExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: predicate={}", Self::static_name(), self.predicate)
    }
}

impl ExecutionPlan for FilePartitionPruneExec {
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
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots([&self.predicate], f)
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
        let [child] = children.try_into().map_err(|_| {
            plan_datafusion_err!("FilePartitionPruneExec requires exactly one child")
        })?;
        Ok(Arc::new(Self::new(child, Arc::clone(&self.predicate))))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.selected
            .get_or_init(|| self.select())
            .execute(partition, context)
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
        Ok(Arc::clone(&input_stats[0]))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::compute::CastOptions;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::datasource::physical_plan::ParquetSource;
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, CastExpr, Column, Literal};

    use super::*;

    fn file(name: &str, value: ScalarValue) -> PartitionedFile {
        let mut file = PartitionedFile::new(name, 10);
        file.partition_values = vec![value];
        file
    }

    fn day(name: &str, day: Option<i32>) -> PartitionedFile {
        file(name, ScalarValue::Date32(day))
    }

    fn scan(partition: Field, groups: Vec<Vec<PartitionedFile>>) -> Arc<dyn ExecutionPlan> {
        let file_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(vec![Arc::new(partition)])
            .build();
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(table_schema)),
        )
        .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
        .build();
        DataSourceExec::from_data_source(config)
    }

    fn day_scan(groups: Vec<Vec<PartitionedFile>>) -> Arc<dyn ExecutionPlan> {
        scan(Field::new("dt", DataType::Date32, true), groups)
    }

    fn day_equals(day: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("dt", 0)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Date32(Some(day)))),
        ))
    }

    fn selected_groups(exec: &FilePartitionPruneExec) -> Vec<Vec<String>> {
        let selected = exec.select();
        find_file_scan(&selected)
            .map(|config| config.file_groups.as_slice())
            .unwrap_or_default()
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|file| file.object_meta.location.to_string())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn test_selected_files_stay_in_their_groups() -> Result<()> {
        let input = day_scan(vec![
            vec![day("a", Some(1)), day("b", Some(2))],
            vec![day("c", Some(2)), day("d", None)],
            vec![day("e", Some(1))],
        ]);
        let exec = FilePartitionPruneExec::new(input, day_equals(2));
        assert_eq!(
            selected_groups(&exec),
            vec![vec!["b".to_string()], vec!["c".to_string()], vec![]]
        );
        Ok(())
    }

    #[test]
    fn test_files_of_scans_with_input_file_metadata_are_selected() -> Result<()> {
        use datafusion::datasource::physical_plan::FileSource;
        use sail_common_datafusion::input_file::InputFileMetadataSource;

        let input = day_scan(vec![
            vec![day("a", Some(1)), day("b", Some(2))],
            vec![day("c", Some(2)), day("d", None)],
        ]);
        let config = find_file_scan(&input)
            .ok_or_else(|| plan_datafusion_err!("expected a file scan"))?
            .clone();
        let source = Arc::new(InputFileMetadataSource::try_new(Arc::clone(
            &config.file_source,
        ))?) as Arc<dyn FileSource>;
        let input = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config)
                .with_source(source)
                .build(),
        );
        let exec = FilePartitionPruneExec::new(input, day_equals(2));
        assert_eq!(
            selected_groups(&exec),
            vec![vec!["b".to_string()], vec!["c".to_string()]]
        );
        Ok(())
    }

    #[test]
    fn test_files_are_evaluated_one_by_one_when_the_batch_fails() -> Result<()> {
        let value = |v: &str| ScalarValue::Utf8(Some(v.to_string()));
        let input = scan(
            Field::new("p", DataType::Utf8, true),
            vec![vec![
                file("a", value("1")),
                file("b", value("x")),
                file("c", value("2")),
            ]],
        );
        let strict = CastOptions {
            safe: false,
            ..Default::default()
        };
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(CastExpr::new(
                Arc::new(Column::new("p", 0)),
                DataType::Int32,
                Some(strict),
            )),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(2)))),
        )) as Arc<dyn PhysicalExpr>;
        let exec = FilePartitionPruneExec::new(input, predicate);
        assert_eq!(
            selected_groups(&exec),
            vec![vec!["b".to_string(), "c".to_string()]]
        );
        Ok(())
    }

    #[test]
    fn test_all_files_are_read_when_the_predicate_fails() -> Result<()> {
        let input = day_scan(vec![vec![day("a", Some(1)), day("b", Some(2))]]);
        let predicate = Arc::new(Column::new("dt", 0)) as Arc<dyn PhysicalExpr>;
        let exec = FilePartitionPruneExec::new(input, predicate);
        assert_eq!(
            selected_groups(&exec),
            vec![vec!["a".to_string(), "b".to_string()]]
        );
        Ok(())
    }
}
