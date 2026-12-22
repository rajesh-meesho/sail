// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_expr::Partitioning;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::execution_plan::replace_children_if_necessary;
use datafusion::physical_plan::repartition::RepartitionExec;
use sail_physical_plan::first_row_per_key::{FirstRowMode, FirstRowPerKeyExec};

use crate::PhysicalOptimizerRule;

/// Puts a partial [`FirstRowPerKeyExec`] below the hash repartitioning that feeds a final
/// one, so that fewer rows go through the repartitioning. The partial operator passes rows
/// through when the keys are mostly distinct.
///
/// The rule runs after the distribution requirements are enforced, which is when the
/// repartitioning exists. It leaves out keys or orders with a volatile expression, which
/// the two operators would evaluate to different values.
#[derive(Debug, Default)]
pub struct PartialFirstRowPerKey;

impl PhysicalOptimizerRule for PartialFirstRowPerKey {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !config.optimizer.enable_window_topn {
            return Ok(plan);
        }
        plan.transform_down(|node| {
            let Some(first_row) = node.downcast_ref::<FirstRowPerKeyExec>() else {
                return Ok(Transformed::no(node));
            };
            if first_row.mode() != FirstRowMode::Final {
                return Ok(Transformed::no(node));
            }
            let child = first_row.input();
            let Some(repartition) = child.downcast_ref::<RepartitionExec>() else {
                return Ok(Transformed::no(node));
            };
            let has_partial = repartition
                .input()
                .downcast_ref::<FirstRowPerKeyExec>()
                .is_some_and(|input| {
                    input.mode() == FirstRowMode::Partial
                        && input.keys() == first_row.keys()
                        && input.order() == first_row.order()
                });
            let volatile = first_row
                .keys()
                .iter()
                .chain(first_row.order().iter().map(|sort| &sort.expr))
                .any(is_volatile);
            if !matches!(repartition.partitioning(), Partitioning::Hash(..))
                || repartition.preserve_order()
                || has_partial
                || volatile
            {
                return Ok(Transformed::no(node));
            }
            let partial = Arc::new(FirstRowPerKeyExec::try_new(
                Arc::clone(repartition.input()),
                first_row.keys().to_vec(),
                first_row.order().clone(),
                FirstRowMode::Partial,
                None,
            )?);
            let child = replace_children_if_necessary(Arc::clone(child), vec![partial])?;
            let node = replace_children_if_necessary(node, vec![child])?;
            Ok(Transformed::new(node, true, TreeNodeRecursion::Jump))
        })
        .data()
    }

    fn name(&self) -> &str {
        "PartialFirstRowPerKey"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::compute::SortOptions;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::functions::math::random;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, ScalarFunctionExpr,
    };
    use datafusion::physical_plan::displayable;
    use datafusion_common::internal_datafusion_err;

    use super::*;

    fn plan(order: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
        ]));
        let source =
            MemorySourceConfig::try_new_exec(&[vec![], vec![]], Arc::clone(&schema), None)?;
        let key = col("k", &schema)?;
        let repartition = Arc::new(RepartitionExec::try_new(
            source,
            Partitioning::Hash(vec![Arc::clone(&key)], 4),
        )?);
        let order = LexOrdering::new([PhysicalSortExpr::new(order, SortOptions::default())])
            .ok_or_else(|| internal_datafusion_err!("empty test ordering"))?;
        Ok(Arc::new(FirstRowPerKeyExec::try_new(
            repartition,
            vec![key],
            order,
            FirstRowMode::Final,
            None,
        )?))
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Result<String> {
        let mut config = ConfigOptions::default();
        config.optimizer.enable_window_topn = true;
        let plan = PartialFirstRowPerKey.optimize(plan, &config)?;
        let plan = PartialFirstRowPerKey.optimize(plan, &config)?;
        Ok(displayable(plan.as_ref()).indent(true).to_string())
    }

    #[test]
    fn test_adds_one_partial_operator_below_the_repartitioning() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
        ]);
        let display = optimize(plan(col("ts", &schema)?)?)?;
        assert_eq!(display.matches("mode=Partial").count(), 1, "{display}");
        let partial = display.find("mode=Partial").unwrap_or_default();
        let repartition = display.find("RepartitionExec").unwrap_or_default();
        assert!(repartition < partial, "{display}");
        Ok(())
    }

    #[test]
    fn test_leaves_out_a_volatile_order() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
        ]);
        let order: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            random(),
            vec![],
            &schema,
            Arc::new(ConfigOptions::default()),
        )?);
        let display = optimize(plan(order)?)?;
        assert!(!display.contains("mode=Partial"), "{display}");
        Ok(())
    }
}
