// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::ListArray;
use datafusion::arrow::datatypes::Float64Type;
use datafusion::functions_nested::expr_fn::array_element;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, Result, ScalarValue};
use datafusion_expr::expr::{AggregateFunction, AggregateFunctionParams};
use datafusion_expr::logical_plan::{Aggregate, Projection};
use datafusion_expr::{Expr, ExprSchemable, LogicalPlan, lit};
use sail_function::aggregate::approx_percentile::ApproxPercentileCont;

/// Computes the `percentile_approx` calls of an aggregate that read the same value with the same
/// accuracy and filter as one call with a list of percentages, so that the calls share one
/// summary. A projection takes each call's percentile out of the list and keeps the output
/// schema of the aggregate.
#[derive(Debug, Default)]
pub struct ShareApproxPercentileSummaries;

/// The calls of one shared summary: the index of each in the aggregate expressions, and its
/// percentage.
struct SharedSummary {
    call: AggregateFunction,
    members: Vec<(usize, f64)>,
}

impl OptimizerRule for ShareApproxPercentileSummaries {
    fn name(&self) -> &str {
        "share_approx_percentile_summaries"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = plan else {
            return Ok(Transformed::no(plan));
        };
        let mut summaries: Vec<SharedSummary> = vec![];
        for (index, expr) in aggregate.aggr_expr.iter().enumerate() {
            let Some((call, percentage)) = shareable_call(expr, &aggregate)? else {
                continue;
            };
            match summaries.iter_mut().find(|s| same_summary(&s.call, &call)) {
                Some(summary) => summary.members.push((index, percentage)),
                None => summaries.push(SharedSummary {
                    call,
                    members: vec![(index, percentage)],
                }),
            }
        }
        summaries.retain(|s| s.members.len() > 1);
        if summaries.is_empty() {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        }

        let shared = |index: usize| {
            summaries.iter().enumerate().find_map(|(i, s)| {
                s.members
                    .iter()
                    .position(|(member, _)| *member == index)
                    .map(|position| (i, position))
            })
        };
        let names = aggregate
            .schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>();
        let summary_name = |i: usize| {
            let mut name = format!("__percentile_approx_summary_{i}");
            while names.contains(&name) {
                name.push('_');
            }
            name
        };
        let Aggregate {
            input,
            group_expr,
            aggr_expr: original_aggr_expr,
            schema,
            ..
        } = aggregate;
        let mut aggr_expr = original_aggr_expr
            .iter()
            .enumerate()
            .filter(|(index, _)| shared(*index).is_none())
            .map(|(_, expr)| expr.clone())
            .collect::<Vec<_>>();
        let kept = aggr_expr.len();
        for (i, summary) in summaries.iter().enumerate() {
            let percentages = summary.members.iter().map(|(_, p)| Some(*p));
            let list = ListArray::from_iter_primitive::<Float64Type, _, _>([Some(percentages)]);
            let mut call = summary.call.clone();
            call.params.args[1] = lit(ScalarValue::List(Arc::new(list)));
            aggr_expr.push(Expr::AggregateFunction(call).alias(summary_name(i)));
        }
        let rewritten = Aggregate::try_new(input, group_expr, aggr_expr)?;
        let group_count = schema.fields().len() - original_aggr_expr.len();
        let column =
            |index: usize| Expr::Column(Column::from(rewritten.schema.qualified_field(index)));
        let mut exprs = (0..group_count).map(column).collect::<Vec<_>>();
        let mut next_kept = 0;
        for index in 0..original_aggr_expr.len() {
            let (qualifier, field) = schema.qualified_field(group_count + index);
            match shared(index) {
                Some((i, position)) => exprs.push(
                    array_element(column(group_count + kept + i), lit(position as i64 + 1))
                        .alias_qualified(qualifier.cloned(), field.name()),
                ),
                None => {
                    exprs.push(column(group_count + next_kept));
                    next_kept += 1;
                }
            }
        }
        let projection = Projection::try_new_with_schema(
            exprs,
            Arc::new(LogicalPlan::Aggregate(rewritten)),
            schema,
        )?;
        Ok(Transformed::yes(LogicalPlan::Projection(projection)))
    }
}

/// A `percentile_approx` call with one constant percentage, and the percentage, if the call can
/// share its summary. A value with field metadata is left alone, as the list element would not
/// carry it.
fn shareable_call(expr: &Expr, aggregate: &Aggregate) -> Result<Option<(AggregateFunction, f64)>> {
    let Expr::AggregateFunction(call) = (match expr {
        Expr::Alias(alias) => alias.expr.as_ref(),
        expr => expr,
    }) else {
        return Ok(None);
    };
    let AggregateFunctionParams {
        args,
        distinct,
        order_by,
        null_treatment,
        ..
    } = &call.params;
    if !call.func.inner().is::<ApproxPercentileCont>()
        || *distinct
        || !order_by.is_empty()
        || null_treatment.is_some()
    {
        return Ok(None);
    }
    let Some(Expr::Literal(ScalarValue::Float64(Some(percentage)), None)) = args.get(1) else {
        return Ok(None);
    };
    let (_, field) = args[0].to_field(aggregate.input.schema().as_ref())?;
    if !field.metadata().is_empty() {
        return Ok(None);
    }
    Ok(Some((call.clone(), *percentage)))
}

/// Whether two calls read the same value with the same accuracy and filter.
fn same_summary(a: &AggregateFunction, b: &AggregateFunction) -> bool {
    a.func == b.func
        && a.params.args[0] == b.params.args[0]
        && a.params.args.get(2) == b.params.args.get(2)
        && a.params.filter == b.params.filter
}
