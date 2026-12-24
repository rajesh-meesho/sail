// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::aggregates::{PhysicalGroupBy, evaluate_group_by};
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use datafusion_common::stats::Precision;
use datafusion_common::{Result, Statistics, internal_err, plan_err};
use datafusion_expr::Aggregate;
use futures::{StreamExt, stream};

/// The prefix of the names of the grouping key columns that [`GroupingSetExpandExec`] appends.
pub const GROUPING_SET_KEY_PREFIX: &str = "__sail_grouping_set_key_";
/// The name of the grouping ID column that [`GroupingSetExpandExec`] appends.
pub const GROUPING_SET_ID_NAME: &str = "__sail_grouping_set_id";

/// Writes each input row once per grouping set, as Spark's `Expand` does. An output row holds
/// the input columns, then the grouping keys of the set (NULL for a key the set leaves out),
/// then the grouping ID that DataFusion's aggregate gives the set.
///
/// An aggregate with one grouping set over the appended columns then computes what the
/// aggregate with the grouping sets computes, and it can skip partial aggregation when its keys
/// are mostly distinct, which DataFusion only allows for one grouping set.
#[derive(Debug, Clone)]
pub struct GroupingSetExpandExec {
    input: Arc<dyn ExecutionPlan>,
    group_by: Arc<PhysicalGroupBy>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl GroupingSetExpandExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, group_by: Arc<PhysicalGroupBy>) -> Result<Self> {
        if group_by.is_single() || group_by.expr().is_empty() {
            return plan_err!("GroupingSetExpandExec requires grouping sets with keys");
        }
        let schema = Self::expanded_schema(&input.schema(), &group_by)?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            input.output_partitioning().clone(),
            EmissionType::Incremental,
            input.boundedness(),
        ));
        Ok(Self {
            input,
            group_by,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    fn expanded_schema(input: &Schema, group_by: &PhysicalGroupBy) -> Result<SchemaRef> {
        let mut fields = input.fields().iter().cloned().collect::<Vec<_>>();
        for (index, ((expr, _), set_nullable)) in group_by
            .expr()
            .iter()
            .zip(group_by.exprs_nullable())
            .enumerate()
        {
            let field = expr.return_field(input)?;
            fields.push(Arc::new(
                Field::new(
                    format!("{GROUPING_SET_KEY_PREFIX}{index}"),
                    field.data_type().clone(),
                    set_nullable || field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            ));
        }
        fields.push(Arc::new(Field::new(
            GROUPING_SET_ID_NAME,
            Aggregate::grouping_id_type(
                group_by.expr().len(),
                max_duplicate_ordinal(group_by.groups()),
            ),
            false,
        )));
        Ok(Arc::new(Schema::new_with_metadata(
            fields,
            input.metadata().clone(),
        )))
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn group_by(&self) -> &Arc<PhysicalGroupBy> {
        &self.group_by
    }
}

/// The highest number of earlier occurrences of a grouping set among the sets, which decides
/// the width of DataFusion's grouping ID.
fn max_duplicate_ordinal(groups: &[Vec<bool>]) -> usize {
    let mut counts: HashMap<&[bool], usize> = HashMap::with_capacity(groups.len());
    for group in groups {
        *counts.entry(group).or_insert(0) += 1;
    }
    counts.into_values().max().unwrap_or(0).saturating_sub(1)
}

impl DisplayAs for GroupingSetExpandExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let keys = self
            .group_by
            .expr()
            .iter()
            .map(|(expr, name)| format!("{expr} as {name}"))
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "GroupingSetExpandExec: keys=[{keys}], sets={}",
            self.group_by.groups().len()
        )
    }
}

impl ExecutionPlan for GroupingSetExpandExec {
    fn name(&self) -> &'static str {
        "GroupingSetExpandExec"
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
        for (expr, _) in self.group_by.expr().iter().chain(self.group_by.null_expr()) {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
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
            return internal_err!("GroupingSetExpandExec requires exactly one child");
        };
        Ok(Arc::new(Self::try_new(
            Arc::clone(input),
            Arc::clone(&self.group_by),
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = Arc::clone(&self.schema);
        let group_by = Arc::clone(&self.group_by);
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let output = input.flat_map(move |batch| {
            let batches = batch.and_then(|batch| {
                let _timer = metrics.elapsed_compute().timer();
                let sets = evaluate_group_by(&group_by, &batch)?;
                sets.into_iter()
                    .map(|keys| {
                        let mut columns = batch.columns().to_vec();
                        columns.extend(keys);
                        let output = RecordBatch::try_new(Arc::clone(&schema), columns)?;
                        metrics.record_output(output.num_rows());
                        Ok(output)
                    })
                    .collect::<Result<Vec<_>>>()
            });
            match batches {
                Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
                Err(e) => stream::iter(vec![Err(e)]),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            output,
        )))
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
        let mut stats = Statistics::new_unknown(&self.schema);
        if let Some(input) = input_stats.first() {
            stats.num_rows = input
                .num_rows
                .multiply(&Precision::Exact(self.group_by.groups().len()))
                .to_inexact();
        }
        Ok(Arc::new(stats))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::{Int32Array, UInt8Array};
    use datafusion::arrow::datatypes::DataType;
    use datafusion::physical_expr::expressions::{Column, lit};
    use datafusion::physical_plan::test::TestMemoryExec;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::SessionContext;
    use datafusion_common::ScalarValue;

    use super::*;

    #[tokio::test]
    async fn test_grouping_set_expand_writes_each_row_once_per_set() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![3, 4])),
            ],
        )?;
        let input = TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;
        let null = lit(ScalarValue::Int32(None));
        let group_by = PhysicalGroupBy::new(
            vec![
                (Arc::new(Column::new("a", 0)), "a".to_string()),
                (Arc::new(Column::new("b", 1)), "b".to_string()),
            ],
            vec![
                (Arc::clone(&null), "a".to_string()),
                (null, "b".to_string()),
            ],
            vec![vec![false, true], vec![true, false]],
            true,
        );
        let expand = Arc::new(GroupingSetExpandExec::try_new(input, Arc::new(group_by))?);
        assert_eq!(
            displayable(expand.as_ref()).one_line().to_string().trim(),
            "GroupingSetExpandExec: keys=[a@0 as a, b@1 as b], sets=2"
        );
        let output = collect(expand, SessionContext::new().task_ctx()).await?;
        assert_eq!(output.len(), 2);
        let key_a = output[0]
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let key_b = output[0]
            .column(3)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let id = output[0]
            .column(4)
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();
        assert_eq!(key_a, &Int32Array::from(vec![1, 2]));
        assert_eq!(key_b, &Int32Array::from(vec![None, None]));
        assert_eq!(id, &UInt8Array::from(vec![1, 1]));
        let key_a = output[1]
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let key_b = output[1]
            .column(3)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let id = output[1]
            .column(4)
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();
        assert_eq!(key_a, &Int32Array::from(vec![None, None]));
        assert_eq!(key_b, &Int32Array::from(vec![3, 4]));
        assert_eq!(id, &UInt8Array::from(vec![2, 2]));
        Ok(())
    }
}
