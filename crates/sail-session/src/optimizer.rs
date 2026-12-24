// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::{AnalyzerRule, OptimizerRule};
use sail_common::config::OptimizerConfig;
use sail_logical_optimizer::MultipleDistinctToGroupingSets;

mod file_metadata;
mod input_file_metadata;

pub fn default_analyzer_rules() -> Vec<Arc<dyn AnalyzerRule + Send + Sync>> {
    let mut rules = sail_logical_optimizer::default_analyzer_rules();
    rules.push(Arc::new(input_file_metadata::ResolveInputFileMetadata));
    rules
}

pub fn default_optimizer_rules(
    config: &OptimizerConfig,
) -> Vec<Arc<dyn OptimizerRule + Send + Sync>> {
    let rules = sail_logical_optimizer::default_optimizer_rules();
    rules
        .into_iter()
        .filter(|r| r.name() != "push_down_leaf_projections")
        .filter(|r| {
            config.distinct_aggregates_as_grouping_sets
                || r.name() != MultipleDistinctToGroupingSets.name()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use sail_common::config::AppConfig;
    use sail_common::error::CommonResult;

    use super::*;

    #[test]
    fn default_rules_skip_leaf_projection_pushdown() -> CommonResult<()> {
        let rules = default_optimizer_rules(&AppConfig::load()?.optimizer);
        assert!(
            !rules
                .iter()
                .any(|rule| rule.name() == "push_down_leaf_projections")
        );
        Ok(())
    }

    #[test]
    fn distinct_aggregates_run_as_grouping_sets_unless_disabled() -> CommonResult<()> {
        let mut config = AppConfig::load()?.optimizer;
        let has_rule = |config: &OptimizerConfig| {
            default_optimizer_rules(config)
                .iter()
                .any(|rule| rule.name() == MultipleDistinctToGroupingSets.name())
        };
        assert!(has_rule(&config));
        config.distinct_aggregates_as_grouping_sets = false;
        assert!(!has_rule(&config));
        Ok(())
    }
}
