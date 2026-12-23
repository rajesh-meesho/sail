// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion::physical_expr::scalar_subquery::ScalarSubqueryExpr;
use datafusion::physical_expr::utils::{conjunction, split_conjunction};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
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
    let partition_count = config.table_partition_cols().len();
    let Some(filter) = config.file_source().filter() else {
        return Ok(None);
    };
    // The pushed predicate refers to the file columns followed by the partition columns.
    let file_count = config.file_schema().fields().len();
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
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{ScalarValue, plan_datafusion_err};
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::logical_expr::Operator;
    use datafusion::logical_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};

    use super::*;

    fn scan(predicate: Arc<dyn PhysicalExpr>) -> Arc<dyn ExecutionPlan> {
        let file_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(vec![Arc::new(Field::new("dt", DataType::Date32, true))])
            .build();
        let source = ParquetSource::new(table_schema).with_predicate(predicate);
        DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .build(),
        )
    }

    fn eq(left: Arc<dyn PhysicalExpr>, right: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, Operator::Eq, right))
    }

    fn and(left: Arc<dyn PhysicalExpr>, right: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, Operator::And, right))
    }

    fn subquery() -> Arc<dyn PhysicalExpr> {
        Arc::new(ScalarSubqueryExpr::new(
            DataType::Date32,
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
