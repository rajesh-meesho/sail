// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::sync::Arc;

use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, ScalarValue};
use datafusion::config::ConfigOptions;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder};
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion::physical_expr::scalar_subquery::ScalarSubqueryExpr;
use datafusion::physical_expr::utils::{collect_columns, conjunction, split_conjunction};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use sail_common_datafusion::input_file::file_reading_source;
use sail_physical_plan::file_partition_prune::FilePartitionPruneExec;

/// Selects the files of a file scan by the result of a scalar subquery when the scan
/// is executed.
///
/// A predicate pushed into a file scan is evaluated against the files' partition values
/// when the scan is planned, unless it reads the result of a scalar subquery, which is
/// known only when the query runs. For each scan whose pushed predicate has such a
/// conjunct that refers to partition columns only, or to no column, this rule adds a
/// [`FilePartitionPruneExec`] above the scan, which evaluates those conjuncts against
/// the partition values of each file once the subquery results are available.
///
/// Such a scan also spreads its files over its file groups by partition value (see
/// [`spread_files_by_partition_values`]), since the files that the subquery selects are
/// not known when the files are grouped.
///
/// The rule runs after the other rules, which match scans by their type.
#[derive(Debug, Default)]
pub struct PruneFilePartitionsAtExecution;

impl PhysicalOptimizerRule for PruneFilePartitionsAtExecution {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let Some(predicate) = partition_subquery_predicate(&plan)? else {
                return Ok(Transformed::no(plan));
            };
            let plan = spread_files_by_partition_values(&plan, &predicate).unwrap_or(plan);
            Ok(Transformed::yes(
                Arc::new(FilePartitionPruneExec::new(plan, predicate)) as _,
            ))
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "PruneFilePartitionsAtExecution"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Returns the conjuncts of the predicate pushed into the file scan `plan` that read the
/// result of a scalar subquery and refer to partition columns only, or to no column, with
/// each column referring to its position among the partition columns.
fn partition_subquery_predicate(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let Some(config) = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|source| source.data_source().downcast_ref::<FileScanConfig>())
    else {
        return Ok(None);
    };
    let source = file_reading_source(config);
    let partition_count = source.table_schema().table_partition_cols().len();
    let Some(filter) = source.filter() else {
        return Ok(None);
    };
    // The pushed predicate refers to the file columns followed by the partition columns.
    let file_count = source.table_schema().file_schema().fields().len();
    let mut conjuncts = vec![];
    for conjunct in split_conjunction(&filter) {
        if let Some(conjunct) = partition_subquery_conjunct(conjunct, file_count, partition_count)?
        {
            conjuncts.push(conjunct);
        }
    }
    if conjuncts.is_empty() {
        return Ok(None);
    }
    Ok(Some(conjunction(conjuncts)))
}

/// Spreads the files of a file scan over its file groups in the order of their partition
/// values, the values of the columns that `predicate` refers to first, each to the group with
/// the fewest bytes so far. Files with the same or adjacent values of those columns then go
/// to different groups, so the files that the predicate selects are spread over the groups,
/// whose files a task of a cluster stage reads.
///
/// Returns `None` for scans with a limit or whose file groups define their partitioning or
/// their order, whose order a limit can make visible, and for scans whose files do not
/// share the type of each partition value.
fn spread_files_by_partition_values(
    plan: &Arc<dyn ExecutionPlan>,
    predicate: &Arc<dyn PhysicalExpr>,
) -> Option<Arc<dyn ExecutionPlan>> {
    let config = plan
        .downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref::<FileScanConfig>()?;
    let group_count = config.file_groups.len();
    if group_count < 2
        || file_reading_source(config)
            .table_schema()
            .table_partition_cols()
            .is_empty()
        || config.output_partitioning.is_some()
        || !config.output_ordering.is_empty()
        || config.preserve_order
        || config.limit.is_some()
    {
        return None;
    }
    let files = config
        .file_groups
        .iter()
        .flat_map(|group| group.iter().cloned())
        .collect::<Vec<_>>();
    let width = files.first()?.partition_values.len();
    if files
        .iter()
        .any(|file| file.partition_values.len() != width)
    {
        return None;
    }
    // The predicate refers to partition values by their position.
    let referenced = collect_columns(predicate)
        .iter()
        .map(|column| column.index())
        .filter(|&index| index < width)
        .collect::<BTreeSet<_>>();
    let positions = referenced
        .iter()
        .copied()
        .chain((0..width).filter(|index| !referenced.contains(index)));
    // An array of each position fails unless the files share its type, and the row format
    // orders the values of any type totally.
    let columns = positions
        .map(|index| {
            ScalarValue::iter_to_array(files.iter().map(|file| {
                file.partition_values
                    .get(index)
                    .cloned()
                    .unwrap_or(ScalarValue::Null)
            }))
        })
        .collect::<Result<Vec<_>>>()
        .ok()?;
    let fields = columns
        .iter()
        .map(|column| SortField::new(column.data_type().clone()))
        .collect();
    let rows = RowConverter::new(fields)
        .ok()?
        .convert_columns(&columns)
        .ok()?;
    let start = |file: &PartitionedFile| file.range.as_ref().map_or(0, |range| range.start);
    let mut order = (0..files.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        rows.row(a)
            .cmp(&rows.row(b))
            .then_with(|| {
                files[a]
                    .object_meta
                    .location
                    .cmp(&files[b].object_meta.location)
            })
            .then_with(|| start(&files[a]).cmp(&start(&files[b])))
    });
    // The group with the fewest bytes, the first of those with as few.
    let mut loads = (0..group_count)
        .map(|group| Reverse((0u64, group)))
        .collect::<BinaryHeap<_>>();
    let mut groups = vec![vec![]; group_count];
    for index in order {
        let file = files.get(index)?.clone();
        let bytes = file.range.as_ref().map_or(file.object_meta.size, |range| {
            u64::try_from(range.end.saturating_sub(range.start)).unwrap_or(0)
        });
        let Reverse((load, group)) = loads.pop()?;
        groups.get_mut(group)?.push(file);
        // A file without bytes still counts, so that such files are spread too.
        loads.push(Reverse((load.saturating_add(bytes.max(1)), group)));
    }
    let config = FileScanConfigBuilder::from(config.clone())
        .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
        .build();
    Some(DataSourceExec::from_data_source(config))
}

fn partition_subquery_conjunct(
    conjunct: &Arc<dyn PhysicalExpr>,
    file_count: usize,
    partition_count: usize,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut subquery = false;
    let mut supported = true;
    conjunct.apply(|expr| {
        if let Some(c) = expr.downcast_ref::<Column>() {
            supported &= c.index() >= file_count && c.index() < file_count + partition_count;
        } else if expr.is::<ScalarSubqueryExpr>() {
            subquery = true;
        } else if expr.is::<DynamicFilterPhysicalExpr>() || expr.is_volatile_node() {
            supported = false;
        }
        Ok(if supported {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    if !(supported && subquery) {
        return Ok(None);
    }
    let conjunct = Arc::clone(conjunct)
        .transform_up(|expr| {
            let Some(c) = expr.downcast_ref::<Column>() else {
                return Ok(Transformed::no(expr));
            };
            Ok(Transformed::yes(
                Arc::new(Column::new(c.name(), c.index() - file_count)) as _,
            ))
        })?
        .data;
    Ok(Some(conjunct))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Int64Array, StringArray, StructArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{ScalarValue, plan_datafusion_err};
    use datafusion::datasource::physical_plan::ParquetSource;
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::logical_expr::Operator;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};

    use super::*;

    fn scan(predicate: Arc<dyn PhysicalExpr>) -> Arc<dyn ExecutionPlan> {
        DataSourceExec::from_data_source(scan_config(predicate).build())
    }

    fn scan_config(predicate: Arc<dyn PhysicalExpr>) -> FileScanConfigBuilder {
        scan_config_with(vec![Field::new("dt", DataType::Date32, true)], predicate)
    }

    fn scan_config_with(
        partition_columns: Vec<Field>,
        predicate: Arc<dyn PhysicalExpr>,
    ) -> FileScanConfigBuilder {
        let file_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(
                partition_columns
                    .into_iter()
                    .map(Arc::new)
                    .collect::<Vec<_>>(),
            )
            .build();
        let source = ParquetSource::new(table_schema).with_predicate(predicate);
        FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
    }

    fn file(name: &str, values: Vec<ScalarValue>, bytes: u64) -> PartitionedFile {
        let mut file = PartitionedFile::new(name, bytes);
        file.partition_values = values;
        file
    }

    /// Groups of files named by their day, each of 10 bytes.
    fn days(groups: &[&[i32]]) -> Vec<FileGroup> {
        groups
            .iter()
            .map(|days| {
                FileGroup::new(
                    days.iter()
                        .map(|&day| {
                            file(&format!("d{day}"), vec![ScalarValue::Date32(Some(day))], 10)
                        })
                        .collect(),
                )
            })
            .collect()
    }

    /// The names of the files of each file group of the scan below the plan.
    fn file_names(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<Vec<String>>> {
        let prune = plan
            .downcast_ref::<FilePartitionPruneExec>()
            .ok_or_else(|| plan_datafusion_err!("expected FilePartitionPruneExec"))?;
        let config = prune
            .input()
            .downcast_ref::<DataSourceExec>()
            .and_then(|source| source.data_source().downcast_ref::<FileScanConfig>())
            .ok_or_else(|| plan_datafusion_err!("expected a file scan"))?;
        Ok(config
            .file_groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|file| file.object_meta.location.to_string())
                    .collect()
            })
            .collect())
    }

    fn eq(left: Arc<dyn PhysicalExpr>, right: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, Operator::Eq, right))
    }

    fn and(left: Arc<dyn PhysicalExpr>, right: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, Operator::And, right))
    }

    fn subquery() -> Arc<dyn PhysicalExpr> {
        subquery_of(DataType::Date32)
    }

    fn subquery_of(data_type: DataType) -> Arc<dyn PhysicalExpr> {
        Arc::new(ScalarSubqueryExpr::new(
            data_type,
            true,
            SubqueryIndex::new(0),
            ScalarSubqueryResults::new(1),
        ))
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        PruneFilePartitionsAtExecution.optimize(plan, &ConfigOptions::default())
    }

    #[test]
    fn test_partition_conjuncts_with_subqueries_select_files() -> Result<()> {
        let day = Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let value = Arc::new(Column::new("v", 0)) as Arc<dyn PhysicalExpr>;
        let literal = Arc::new(Literal::new(ScalarValue::Int64(Some(1)))) as _;
        let plan = optimize(scan(and(
            eq(Arc::clone(&day), subquery()),
            eq(value, literal),
        )))?;
        let prune = plan
            .downcast_ref::<FilePartitionPruneExec>()
            .ok_or_else(|| plan_datafusion_err!("expected FilePartitionPruneExec"))?;
        assert_eq!(
            prune.predicate().to_string(),
            "dt@0 = scalar_subquery(<pending>)"
        );
        Ok(())
    }

    #[test]
    fn test_conjuncts_with_subqueries_and_no_column_select_files() -> Result<()> {
        let date = || Arc::new(Literal::new(ScalarValue::Date32(Some(1)))) as _;
        let plan = optimize(scan(eq(date(), subquery())))?;
        assert!(plan.is::<FilePartitionPruneExec>(), "{plan:?}");
        let file_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let source = ParquetSource::new(TableSchema::from(file_schema))
            .with_predicate(eq(date(), subquery()));
        let unpartitioned = DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .build(),
        );
        let plan = optimize(unpartitioned)?;
        assert!(plan.is::<FilePartitionPruneExec>(), "{plan:?}");
        Ok(())
    }

    #[test]
    fn test_files_are_spread_over_the_groups_by_partition_value() -> Result<()> {
        let day = || Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let config = scan_config(eq(day(), subquery()))
            .with_file_groups(days(&[&[5, 1, 2], &[3, 6, 4]]))
            .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        assert_eq!(file_names(&plan)?, [["d1", "d3", "d5"], ["d2", "d4", "d6"]]);
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::new(
            Column::new("v", 0),
        ))])
        .ok_or_else(|| plan_datafusion_err!("expected an ordering"))?;
        let ordered = scan_config(eq(day(), subquery()))
            .with_file_groups(days(&[&[1, 2, 3], &[4, 5, 6]]))
            .with_output_ordering(vec![ordering])
            .build();
        let plan = optimize(DataSourceExec::from_data_source(ordered))?;
        assert_eq!(file_names(&plan)?, [["d1", "d2", "d3"], ["d4", "d5", "d6"]]);
        let limited = scan_config(eq(day(), subquery()))
            .with_file_groups(days(&[&[1, 2, 3], &[4, 5, 6]]))
            .with_limit(Some(10))
            .build();
        let plan = optimize(DataSourceExec::from_data_source(limited))?;
        assert_eq!(file_names(&plan)?, [["d1", "d2", "d3"], ["d4", "d5", "d6"]]);
        Ok(())
    }

    #[test]
    fn test_scans_with_input_file_metadata_select_and_spread_files() -> Result<()> {
        use datafusion::datasource::physical_plan::FileSource;
        use sail_common_datafusion::input_file::InputFileMetadataSource;

        let day = Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let config = scan_config(eq(day, subquery()))
            .with_file_groups(days(&[&[5, 1, 2], &[3, 6, 4]]))
            .build();
        let source = Arc::new(InputFileMetadataSource::try_new(Arc::clone(
            &config.file_source,
        ))?) as Arc<dyn FileSource>;
        let config = FileScanConfigBuilder::from(config)
            .with_source(source)
            .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        let prune = plan
            .downcast_ref::<FilePartitionPruneExec>()
            .ok_or_else(|| plan_datafusion_err!("expected FilePartitionPruneExec"))?;
        assert_eq!(
            prune.predicate().to_string(),
            "dt@0 = scalar_subquery(<pending>)"
        );
        assert_eq!(file_names(&plan)?, [["d1", "d3", "d5"], ["d2", "d4", "d6"]]);
        Ok(())
    }

    #[test]
    fn test_files_with_partition_values_of_other_types_keep_their_groups() -> Result<()> {
        let day = Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let mut groups = days(&[&[3, 1], &[2, 4]]);
        groups.push(FileGroup::new(vec![file(
            "unknown",
            vec![ScalarValue::Null],
            10,
        )]));
        let config = scan_config(eq(day, subquery()))
            .with_file_groups(groups)
            .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        assert_eq!(
            file_names(&plan)?,
            vec![vec!["d3", "d1"], vec!["d2", "d4"], vec!["unknown"]]
        );
        Ok(())
    }

    #[test]
    fn test_files_with_dictionary_and_per_file_values_are_spread() -> Result<()> {
        // A Delta scan wraps partition values in dictionaries and adds values of each file
        // after the partition columns: file metadata, the path and the commit version.
        let dictionary = |value: ScalarValue| {
            ScalarValue::Dictionary(Box::new(DataType::UInt16), Box::new(value))
        };
        let delta_file = |day: i32| -> Result<PartitionedFile> {
            let name = format!("d{day}");
            let metadata = StructArray::try_new(
                vec![
                    Field::new("path", DataType::Utf8, true),
                    Field::new("size", DataType::Int64, true),
                ]
                .into(),
                vec![
                    Arc::new(StringArray::from(vec![name.clone()])),
                    Arc::new(Int64Array::from(vec![10])),
                ],
                None,
            )?;
            Ok(file(
                &name,
                vec![
                    dictionary(ScalarValue::Date32(Some(day))),
                    ScalarValue::Struct(Arc::new(metadata)),
                    dictionary(ScalarValue::Utf8(Some(name.clone()))),
                    ScalarValue::Int64(Some(i64::from(day))),
                ],
                10,
            ))
        };
        let groups = [[5, 1, 2], [3, 6, 4]]
            .iter()
            .map(|days| {
                Ok(FileGroup::new(
                    days.iter()
                        .map(|&day| delta_file(day))
                        .collect::<Result<_>>()?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let day = Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let config = scan_config(eq(day, subquery()))
            .with_file_groups(groups)
            .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        assert_eq!(file_names(&plan)?, [["d1", "d3", "d5"], ["d2", "d4", "d6"]]);
        Ok(())
    }

    #[test]
    fn test_files_without_bytes_are_spread() -> Result<()> {
        let day = Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let groups = vec![
            FileGroup::new(
                (1..=4)
                    .map(|day| file(&format!("d{day}"), vec![ScalarValue::Date32(Some(day))], 0))
                    .collect(),
            ),
            FileGroup::new(vec![]),
        ];
        let config = scan_config(eq(day, subquery()))
            .with_file_groups(groups)
            .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        assert_eq!(file_names(&plan)?, [["d1", "d3"], ["d2", "d4"]]);
        Ok(())
    }

    #[test]
    fn test_files_are_spread_by_the_columns_of_the_predicate_first() -> Result<()> {
        let b = Arc::new(Column::new("b", 2)) as Arc<dyn PhysicalExpr>;
        let ab = |a: i32, b: i32| {
            file(
                &format!("a{a}b{b}"),
                vec![ScalarValue::Int32(Some(a)), ScalarValue::Int32(Some(b))],
                10,
            )
        };
        let config = scan_config_with(
            vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Int32, true),
            ],
            eq(b, subquery_of(DataType::Int32)),
        )
        .with_file_groups(vec![
            FileGroup::new(vec![ab(1, 1), ab(1, 2)]),
            FileGroup::new(vec![ab(2, 1), ab(2, 2)]),
        ])
        .build();
        let plan = optimize(DataSourceExec::from_data_source(config))?;
        // Each group holds one file of each value of `b`.
        assert_eq!(file_names(&plan)?, [["a1b1", "a1b2"], ["a2b1", "a2b2"]]);
        Ok(())
    }

    #[test]
    fn test_other_conjuncts_do_not_select_files() -> Result<()> {
        let day = || Arc::new(Column::new("dt", 1)) as Arc<dyn PhysicalExpr>;
        let value = || Arc::new(Column::new("v", 0)) as Arc<dyn PhysicalExpr>;
        let date = Arc::new(Literal::new(ScalarValue::Date32(Some(1)))) as _;
        for predicate in [
            eq(day(), date),
            eq(value(), subquery()),
            eq(
                Arc::new(BinaryExpr::new(day(), Operator::Plus, value())),
                subquery(),
            ),
        ] {
            let plan = optimize(scan(predicate))?;
            assert!(plan.is::<DataSourceExec>(), "{plan:?}");
        }
        Ok(())
    }
}
