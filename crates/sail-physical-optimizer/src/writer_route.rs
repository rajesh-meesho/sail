// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use sail_physical_plan::writer_route::WriterRepartitionExec;

/// Removes a [`WriterRepartitionExec`] whose input has one partition. The rows of one task
/// already meet in one writer task, so routing them would only spread them over the writer
/// tasks. Runs after the rules that change the partitions of the input.
#[derive(Debug, Default)]
pub struct RemoveSinglePartitionWriterRoute;

impl PhysicalOptimizerRule for RemoveSinglePartitionWriterRoute {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| match plan.downcast_ref::<WriterRepartitionExec>() {
            Some(repartition)
                if repartition.input().output_partitioning().partition_count() <= 1 =>
            {
                Ok(Transformed::yes(Arc::clone(repartition.input())))
            }
            _ => Ok(Transformed::no(plan)),
        })
        .data()
    }

    fn name(&self) -> &str {
        "RemoveSinglePartitionWriterRoute"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::config::ConfigOptions;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
    use sail_physical_plan::writer_route::WriterRepartitionExec;

    use super::RemoveSinglePartitionWriterRoute;

    fn route(input_partitions: usize) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("p", DataType::Int32, false),
        ]));
        let input = Arc::new(EmptyExec::new(schema).with_partitions(input_partitions));
        Arc::new(WriterRepartitionExec::try_new(input, vec![1], 8, 1 << 20).unwrap())
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        RemoveSinglePartitionWriterRoute
            .optimize(plan, &ConfigOptions::default())
            .unwrap()
    }

    #[test]
    fn removes_the_route_of_one_input_partition() {
        let plan = optimize(route(1));
        assert!(plan.downcast_ref::<EmptyExec>().is_some());
        assert_eq!(plan.output_partitioning().partition_count(), 1);
    }

    #[test]
    fn keeps_the_route_of_several_input_partitions() {
        let plan = optimize(route(2));
        assert!(plan.downcast_ref::<WriterRepartitionExec>().is_some());
        assert_eq!(plan.output_partitioning().partition_count(), 8);
    }
}
