// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::functions_aggregate::sum::Sum;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{DFSchema, Result};
use datafusion_expr::logical_plan::Aggregate;
use datafusion_expr::{AggregateUDF, Expr, ExprSchemable, LogicalPlan};
use sail_function::aggregate::row_order_sum::RowOrderSum;

/// Replaces the sum of doubles in an aggregate with [`RowOrderSum`]. Without grouping keys it adds
/// the values in the order of the rows, as Spark does. It also declines the rewrite of
/// `sum(x + a), sum(x + b)` into `sum(x) + a * count(x)`, which rounds differently for doubles, so
/// it runs before `SimplifyExpressions`, and again last for sums that later rules create.
#[derive(Debug, Default)]
pub struct WrapRowOrderSums;

impl OptimizerRule for WrapRowOrderSums {
    fn name(&self) -> &str {
        "wrap_row_order_sums"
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
        let schema = aggregate.input.schema();
        let mut found = false;
        for expr in &aggregate.aggr_expr {
            found = expr.exists(|expr| is_double_sum(expr, schema))?;
            if found {
                break;
            }
        }
        if !found {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        }
        let Aggregate {
            input,
            group_expr,
            aggr_expr,
            schema,
            ..
        } = aggregate;
        let mut changed = false;
        let aggr_expr = aggr_expr
            .into_iter()
            .map(|expr| {
                let result = expr.transform_up(|expr| wrap_row_order_sum(expr, input.schema()))?;
                changed |= result.transformed;
                Ok(result.data)
            })
            .collect::<Result<Vec<_>>>()?;
        let aggregate = Aggregate::try_new_with_schema(input, group_expr, aggr_expr, schema)?;
        Ok(Transformed::new_transformed(
            LogicalPlan::Aggregate(aggregate),
            changed,
        ))
    }
}

fn wrap_row_order_sum(expr: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    if !is_double_sum(&expr, schema)? {
        return Ok(Transformed::no(expr));
    }
    let Expr::AggregateFunction(mut function) = expr else {
        return Ok(Transformed::no(expr));
    };
    function.func = Arc::new(AggregateUDF::from(RowOrderSum::new()));
    Ok(Transformed::yes(Expr::AggregateFunction(function)))
}

/// Returns whether the expression is DataFusion's sum of one double argument, without DISTINCT.
fn is_double_sum(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    let Expr::AggregateFunction(function) = expr else {
        return Ok(false);
    };
    if !function.func.inner().is::<Sum>() || function.params.distinct {
        return Ok(false);
    }
    match function.params.args.as_slice() {
        [arg] => Ok(arg.get_type(schema)? == DataType::Float64),
        _ => Ok(false),
    }
}
