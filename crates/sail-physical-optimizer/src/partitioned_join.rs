// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::common::JoinType;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};

/// Runs a `CollectLeft` hash join as a partitioned join when both inputs are already
/// hash-partitioned on the join keys, in the order of the keys and into the same number of
/// partitions, so that collecting the build side into one partition moves rows that are
/// already where a partitioned join needs them.
///
/// The choice of `CollectLeft` rests on an estimate of the build side, which can be far too
/// low below joins with filtered tables; this choice needs no estimate, since no row moves
/// that did not move before. It runs after the distribution requirements are enforced, when
/// the repartitions that place the rows exist, and only when the hash partitioning of each
/// input comes from hash repartitions, as [`partitioned_by_repartitions`] checks. A rule that
/// is not enabled leaves the plan as it is.
#[derive(Debug)]
pub struct PartitionCollectLeftJoinOverPartitionedInputs {
    enabled: bool,
}

impl PartitionCollectLeftJoinOverPartitionedInputs {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }
}

impl PhysicalOptimizerRule for PartitionCollectLeftJoinOverPartitionedInputs {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !self.enabled {
            return Ok(plan);
        }
        let result = plan.transform_up(|node| {
            let Some(join) = node.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            match partitioned(join)? {
                Some(plan) => Ok(Transformed::yes(plan)),
                None => Ok(Transformed::no(node)),
            }
        })?;
        Ok(result.data)
    }

    fn name(&self) -> &str {
        "PartitionCollectLeftJoinOverPartitionedInputs"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn partitioned(join: &HashJoinExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if join.mode != PartitionMode::CollectLeft || join.null_aware || join.on().is_empty() {
        return Ok(None);
    }
    let Some(coalesce) = join.left().downcast_ref::<CoalescePartitionsExec>() else {
        return Ok(None);
    };
    if coalesce.fetch().is_some() {
        return Ok(None);
    }
    let build = Arc::clone(coalesce.input());
    let probe = Arc::clone(join.right());
    if !partitioned_by_repartitions(&build) || !partitioned_by_repartitions(&probe) {
        return Ok(None);
    }
    let (
        Partitioning::Hash(build_exprs, build_count),
        Partitioning::Hash(probe_exprs, probe_count),
    ) = (build.output_partitioning(), probe.output_partitioning())
    else {
        return Ok(None);
    };
    if build_count != probe_count
        || *build_count < 2
        || build_exprs.len() != join.on().len()
        || probe_exprs.len() != join.on().len()
    {
        return Ok(None);
    }
    let (build_schema, probe_schema) = (build.schema(), probe.schema());
    // The rows of a key are in the same partition on both sides only when the keys hash
    // alike, so the key types must be equal as well.
    for ((left, right), (build_expr, probe_expr)) in join
        .on()
        .iter()
        .zip(build_exprs.iter().zip(probe_exprs.iter()))
    {
        let same_type = left.data_type(&build_schema)? == right.data_type(&probe_schema)?;
        if !same_type || !same_expr(left, build_expr) || !same_expr(right, probe_expr) {
            return Ok(None);
        }
    }
    let plan = join
        .builder()
        .with_partition_mode(PartitionMode::Partitioned)
        .with_new_children(vec![build, probe])?
        .recompute_properties()
        .build_exec()?;
    Ok(Some(plan))
}

/// Returns whether the partitioning of the plan comes from hash repartitions, through
/// DataFusion operators whose output partitioning is that of the inputs they read it from.
/// Other operators that report a hash partitioning may compute it differently from a hash
/// repartition, so the rule keeps joins over them as they are.
fn partitioned_by_repartitions(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        return matches!(repartition.partitioning(), Partitioning::Hash(..));
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return match join.mode {
            PartitionMode::Partitioned => {
                partitioned_by_repartitions(join.left())
                    && partitioned_by_repartitions(join.right())
            }
            // In a cluster, a `CollectLeft` join of the other types is planned again with a
            // partitioning of its own, after the optimizer rules.
            PartitionMode::CollectLeft => {
                !join.null_aware
                    && matches!(
                        join.join_type(),
                        JoinType::Inner
                            | JoinType::Right
                            | JoinType::RightSemi
                            | JoinType::RightAnti
                            | JoinType::RightMark
                    )
                    && partitioned_by_repartitions(join.right())
            }
            PartitionMode::Auto => false,
        };
    }
    let keeps_partitioning =
        plan.is::<ProjectionExec>() || plan.is::<FilterExec>() || plan.is::<AggregateExec>();
    let children = plan.children();
    keeps_partitioning
        && !children.is_empty()
        && children.into_iter().all(partitioned_by_repartitions)
}

fn same_expr(left: &Arc<dyn PhysicalExpr>, right: &Arc<dyn PhysicalExpr>) -> bool {
    left.as_ref() == right.as_ref()
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::NullEquality;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::projection::ProjectionExpr;

    use super::*;

    fn unpartitioned() -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        Arc::new(EmptyExec::new(schema))
    }

    fn hashed(columns: &[(&str, usize)], count: usize) -> Result<Arc<dyn ExecutionPlan>> {
        let exprs = columns
            .iter()
            .map(|(name, index)| Arc::new(Column::new(name, *index)) as Arc<dyn PhysicalExpr>)
            .collect();
        Ok(Arc::new(RepartitionExec::try_new(
            unpartitioned(),
            Partitioning::Hash(exprs, count),
        )?))
    }

    fn join(
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let on = vec![
            (
                Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
            ),
            (
                Arc::new(Column::new("b", 1)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("b", 1)) as Arc<dyn PhysicalExpr>,
            ),
        ];
        Ok(Arc::new(HashJoinExec::try_new(
            Arc::new(CoalescePartitionsExec::new(build)),
            probe,
            on,
            None,
            &join_type,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    fn mode(plan: &Arc<dyn ExecutionPlan>) -> Option<PartitionMode> {
        plan.downcast_ref::<HashJoinExec>().map(|join| join.mode)
    }

    #[test]
    fn joins_over_inputs_partitioned_on_the_keys_are_partitioned() -> Result<()> {
        let rule = PartitionCollectLeftJoinOverPartitionedInputs::new(true);
        let config = ConfigOptions::default();
        for join_type in [
            JoinType::Inner,
            JoinType::Right,
            JoinType::RightAnti,
            JoinType::Left,
            JoinType::LeftAnti,
            JoinType::Full,
        ] {
            let plan = join(
                hashed(&[("a", 0), ("b", 1)], 4)?,
                hashed(&[("a", 0), ("b", 1)], 4)?,
                join_type,
            )?;
            let optimized = rule.optimize(plan, &config)?;
            assert_eq!(mode(&optimized), Some(PartitionMode::Partitioned));
            let children = optimized.children();
            assert!(children[0].downcast_ref::<RepartitionExec>().is_some());
            assert_eq!(optimized.output_partitioning().partition_count(), 4);
        }
        Ok(())
    }

    #[test]
    fn a_rule_that_is_not_enabled_keeps_the_joins() -> Result<()> {
        let rule = PartitionCollectLeftJoinOverPartitionedInputs::new(false);
        let plan = join(
            hashed(&[("a", 0), ("b", 1)], 4)?,
            hashed(&[("a", 0), ("b", 1)], 4)?,
            JoinType::Inner,
        )?;
        let optimized = rule.optimize(plan, &ConfigOptions::default())?;
        assert_eq!(mode(&optimized), Some(PartitionMode::CollectLeft));
        Ok(())
    }

    #[test]
    fn joins_over_inputs_partitioned_otherwise_are_kept() -> Result<()> {
        let rule = PartitionCollectLeftJoinOverPartitionedInputs::new(true);
        let config = ConfigOptions::default();
        for (build, probe) in [
            // Keys in another order.
            (
                hashed(&[("b", 1), ("a", 0)], 4)?,
                hashed(&[("a", 0), ("b", 1)], 4)?,
            ),
            // A different number of partitions.
            (
                hashed(&[("a", 0), ("b", 1)], 4)?,
                hashed(&[("a", 0), ("b", 1)], 8)?,
            ),
            // Part of the keys.
            (hashed(&[("a", 0)], 4)?, hashed(&[("a", 0)], 4)?),
        ] {
            let plan = join(build, probe, JoinType::Inner)?;
            let optimized = rule.optimize(plan, &config)?;
            assert_eq!(mode(&optimized), Some(PartitionMode::CollectLeft));
        }
        Ok(())
    }

    #[test]
    fn joins_over_collect_left_joins_of_the_left_types_are_kept() -> Result<()> {
        let rule = PartitionCollectLeftJoinOverPartitionedInputs::new(true);
        let config = ConfigOptions::default();
        for join_type in [JoinType::Left, JoinType::LeftAnti, JoinType::Full] {
            // The join below keeps its mode, since its build side has no hash partitioning.
            let below = join(
                unpartitioned(),
                hashed(&[("a", 0), ("b", 1)], 4)?,
                join_type,
            )?;
            let plan = join(hashed(&[("a", 0), ("b", 1)], 4)?, below, JoinType::Inner)?;
            let optimized = rule.optimize(plan, &config)?;
            assert_eq!(mode(&optimized), Some(PartitionMode::CollectLeft));
            assert_eq!(
                mode(&optimized.children()[1].clone()),
                Some(PartitionMode::CollectLeft)
            );
        }
        Ok(())
    }

    #[test]
    fn joins_over_partitioning_not_from_repartitions_are_kept() -> Result<()> {
        use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
        use datafusion::physical_plan::sorts::sort::SortExec;

        let rule = PartitionCollectLeftJoinOverPartitionedInputs::new(true);
        let config = ConfigOptions::default();
        let projected = |input: Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>> {
            let exprs = ["a", "b"].into_iter().enumerate().map(|(index, name)| {
                ProjectionExpr::new(
                    Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>,
                    name.to_string(),
                )
            });
            Ok(Arc::new(ProjectionExec::try_new(exprs, input)?))
        };
        // A projection keeps the partitioning of the repartition below it.
        let plan = join(
            projected(hashed(&[("a", 0), ("b", 1)], 4)?)?,
            hashed(&[("a", 0), ("b", 1)], 4)?,
            JoinType::Inner,
        )?;
        let optimized = rule.optimize(plan, &config)?;
        assert_eq!(mode(&optimized), Some(PartitionMode::Partitioned));

        // A sort is not among the operators the rule follows to a repartition.
        let ordering =
            LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("a", 0)))])
                .ok_or_else(|| datafusion::error::DataFusionError::Internal("ordering".into()))?;
        let sorted = Arc::new(
            SortExec::new(ordering, hashed(&[("a", 0), ("b", 1)], 4)?)
                .with_preserve_partitioning(true),
        );
        let plan = join(sorted, hashed(&[("a", 0), ("b", 1)], 4)?, JoinType::Inner)?;
        let optimized = rule.optimize(plan, &config)?;
        assert_eq!(mode(&optimized), Some(PartitionMode::CollectLeft));
        Ok(())
    }
}
