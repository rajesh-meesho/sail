// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use sail_physical_plan::hash_join_fallback::HashJoinFallbackExec;

/// Wraps each partitioned hash join in a [`HashJoinFallbackExec`], which runs a partition
/// as a sort-merge join when its build side grows beyond `max_partition_build_bytes` or the
/// hash join runs out of memory as it builds. The rule leaves the plan unchanged when the
/// size is zero.
#[derive(Debug)]
pub struct HashJoinFallback {
    max_partition_build_bytes: usize,
}

impl HashJoinFallback {
    pub fn new(max_partition_build_bytes: usize) -> Self {
        Self {
            max_partition_build_bytes,
        }
    }
}

impl PhysicalOptimizerRule for HashJoinFallback {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if self.max_partition_build_bytes == 0 {
            return Ok(plan);
        }
        plan.transform_up(|node| {
            match HashJoinFallbackExec::try_wrap(&node, self.max_partition_build_bytes)? {
                Some(fallback) => Ok(Transformed::yes(Arc::new(fallback) as _)),
                None => Ok(Transformed::no(node)),
            }
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "HashJoinFallback"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{JoinType, NullEquality, Statistics};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::test::exec::StatisticsExec;

    use super::*;

    #[test]
    fn test_partitioned_hash_joins_are_wrapped_once() -> Result<()> {
        let schema = Schema::new(vec![Field::new("k", DataType::Int64, false)]);
        let input = || -> Arc<dyn ExecutionPlan> {
            Arc::new(StatisticsExec::new(
                Statistics::new_unknown(&schema),
                schema.clone(),
            ))
        };
        let join: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            input(),
            input(),
            vec![(
                Arc::new(Column::new("k", 0)) as _,
                Arc::new(Column::new("k", 0)) as _,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        let config = ConfigOptions::default();
        let show =
            |plan: &Arc<dyn ExecutionPlan>| displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(
            show(&HashJoinFallback::new(0).optimize(Arc::clone(&join), &config)?),
            show(&join)
        );
        let once = HashJoinFallback::new(1 << 20).optimize(join, &config)?;
        assert!(once.is::<HashJoinFallbackExec>(), "{}", show(&once));
        let twice = HashJoinFallback::new(1 << 20).optimize(Arc::clone(&once), &config)?;
        assert_eq!(show(&twice), show(&once));
        Ok(())
    }
}
