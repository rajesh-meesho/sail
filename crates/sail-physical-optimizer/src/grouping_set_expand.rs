// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::error::Result;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion::physical_expr::expressions::{CaseExpr, Column, Literal};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, GroupClusteringMode, PhysicalGroupBy,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion_expr::Aggregate;
use sail_physical_plan::grouping_set_expand::GroupingSetExpandExec;

use crate::PhysicalOptimizerRule;
use crate::guarded_boolean::guard_expr;

/// The prefix of the names of the aggregate arguments and filters that the rule computes in a
/// projection below the expansion.
const ARGUMENT_PREFIX: &str = "__sail_grouping_set_argument_";

/// Writes the input of a partial aggregate with grouping sets once per set with
/// [`GroupingSetExpandExec`], and aggregates the expanded rows with one grouping set.
///
/// DataFusion skips partial aggregation when the keys are mostly distinct only for an
/// aggregate with one grouping set. With the rows expanded, the partial aggregate compares the
/// groups with the expanded rows, so it skips for distinct keys such as those of
/// `count(DISTINCT a), count(DISTINCT b)` and keeps aggregating for a rollup whose coarse sets
/// reduce the rows.
///
/// Aggregate arguments and filters that are not columns or literals are computed once per input
/// row in a projection below the expansion. An argument of an aggregate with a filter is
/// computed only on the rows that the filter selects, as the aggregate computes it, and the AND
/// and OR guards cover the projection as they cover the arguments of an aggregate.
#[derive(Debug, Default)]
pub struct ExpandPartialGroupingSets;

impl PhysicalOptimizerRule for ExpandPartialGroupingSets {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config
            .execution
            .skip_partial_aggregation_probe_ratio_threshold
            >= 1.0
        {
            return Ok(plan);
        }
        plan.transform_up(|node| {
            let Some(aggregate) = node.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(node));
            };
            match expand_grouping_sets(aggregate)? {
                Some(plan) => Ok(Transformed::yes(plan)),
                None => Ok(Transformed::no(node)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "ExpandPartialGroupingSets"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn expand_grouping_sets(aggregate: &AggregateExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let group_by = aggregate.group_expr();
    if *aggregate.mode() != AggregateMode::Partial
        || group_by.is_single()
        || group_by.expr().is_empty()
        || aggregate.limit_options().is_some()
        || !aggregate.dynamic_expressions_produced().is_empty()
        || !matches!(aggregate.group_clustering_mode(), GroupClusteringMode::None)
        || aggregate
            .aggr_expr()
            .iter()
            .any(|expr| !expr.order_bys().is_empty())
    {
        return Ok(None);
    }

    let input = aggregate.input();
    let input_schema = input.schema();
    let mut arguments = ComputedArguments::new(input_schema.fields().len());
    let mut aggr_args = Vec::with_capacity(aggregate.aggr_expr().len());
    for (expr, filter) in aggregate.aggr_expr().iter().zip(aggregate.filter_expr()) {
        let mut args = vec![];
        for arg in expr.expressions() {
            let arg = match filter {
                Some(filter) if !is_column_or_literal(&arg) => Arc::new(CaseExpr::try_new(
                    None,
                    vec![(Arc::clone(filter), arg)],
                    None,
                )?)
                    as Arc<dyn PhysicalExpr>,
                _ => arg,
            };
            args.push(arguments.column_for(&arg, &input_schema)?);
        }
        aggr_args.push(args);
    }
    let filter_expr = aggregate
        .filter_expr()
        .iter()
        .map(|filter| {
            filter
                .as_ref()
                .map(|filter| arguments.column_for(filter, &input_schema))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;

    let input = if arguments.exprs.is_empty() {
        Arc::clone(input)
    } else {
        let mut projection = input_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                ProjectionExpr::new(
                    Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                    field.name().clone(),
                )
            })
            .collect::<Vec<_>>();
        projection.extend(
            arguments
                .exprs
                .into_iter()
                .map(|e| ProjectionExpr::new(e.guarded, e.name)),
        );
        Arc::new(ProjectionExec::try_new(projection, Arc::clone(input))?)
    };

    let expand = Arc::new(GroupingSetExpandExec::try_new(
        input,
        Arc::new(group_by.clone()),
    )?);
    let expand_schema = expand.schema();
    let key_offset = expand_schema.fields().len() - group_by.expr().len() - 1;
    let mut keys = group_by
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (_, name))| {
            let column = key_offset + index;
            (
                Arc::new(Column::new(expand_schema.field(column).name(), column))
                    as Arc<dyn PhysicalExpr>,
                name.clone(),
            )
        })
        .collect::<Vec<_>>();
    let id = expand_schema.fields().len() - 1;
    keys.push((
        Arc::new(Column::new(expand_schema.field(id).name(), id)),
        Aggregate::INTERNAL_GROUPING_ID.to_string(),
    ));

    // Some aggregate functions read the input schema when they create their accumulators, so
    // each aggregate is built again for the expanded input. The rule keeps the plan unless each
    // keeps its output field.
    let mut aggr_expr = Vec::with_capacity(aggr_args.len());
    for (expr, args) in aggregate.aggr_expr().iter().zip(aggr_args) {
        let mut builder = AggregateExprBuilder::new(Arc::new(expr.fun().clone()), args)
            .schema(Arc::clone(&expand_schema))
            .alias(expr.name())
            .with_ignore_nulls(expr.ignore_nulls())
            .with_distinct(expr.is_distinct())
            .with_reversed(expr.is_reversed());
        if let Some(display) = expr.human_display() {
            builder = builder.human_display(display);
        }
        if let Some(alias) = expr.human_display_alias() {
            builder = builder.human_display_alias(alias);
        }
        let Ok(rebuilt) = builder.build() else {
            return Ok(None);
        };
        if rebuilt.field() != expr.field() {
            return Ok(None);
        }
        aggr_expr.push(Arc::new(rebuilt) as Arc<AggregateFunctionExpr>);
    }

    let expanded = AggregateExec::try_new(
        AggregateMode::Partial,
        PhysicalGroupBy::new_single(keys),
        aggr_expr,
        filter_expr,
        expand,
        Arc::clone(&expand_schema),
    )?;
    // The aggregate above reads the output by position, so the rule keeps the plan unless the
    // output fields are the same.
    if expanded.schema().fields() != aggregate.schema().fields() {
        return Ok(None);
    }
    Ok(Some(Arc::new(expanded)))
}

fn is_column_or_literal(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Column>().is_some() || expr.downcast_ref::<Literal>().is_some()
}

/// An aggregate argument or filter that is computed in a projection below the expansion.
struct ComputedArgument {
    /// The expression as the aggregate holds it.
    expr: Arc<dyn PhysicalExpr>,
    /// The expression as the projection computes it, with its guards.
    guarded: Arc<dyn PhysicalExpr>,
    name: String,
}

/// The aggregate arguments and filters that are computed in a projection below the expansion.
struct ComputedArguments {
    offset: usize,
    exprs: Vec<ComputedArgument>,
}

impl ComputedArguments {
    fn new(offset: usize) -> Self {
        Self {
            offset,
            exprs: vec![],
        }
    }

    /// Returns the expression as it is if it is a column or a literal, and otherwise a column of
    /// the projection that computes it.
    fn column_for(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        if is_column_or_literal(expr) {
            return Ok(Arc::clone(expr));
        }
        let index = match self.exprs.iter().position(|e| &e.expr == expr) {
            Some(index) => index,
            None => {
                self.exprs.push(ComputedArgument {
                    expr: Arc::clone(expr),
                    guarded: guard_expr(expr, schema)?.data,
                    name: format!("{ARGUMENT_PREFIX}{}", self.exprs.len()),
                });
                self.exprs.len() - 1
            }
        };
        Ok(Arc::new(Column::new(
            &self.exprs[index].name,
            self.offset + index,
        )))
    }
}
