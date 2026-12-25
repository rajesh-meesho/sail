// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::Result;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_expr::expr::WindowFunctionDefinition;
use datafusion_expr::logical_plan::Window;
use datafusion_expr::{AggregateUDF, Expr, LogicalPlan};
use sail_function::aggregate::sliding_frame::SlidingFrameAggregate;

/// Wraps aggregate functions of window expressions in [`SlidingFrameAggregate`], so that they
/// are evaluated over each frame as Spark does. It wraps every aggregate whose frame does not
/// grow, and the sum and average over any frame, which add doubles in the order of the rows.
/// It runs after the other rules, which read the aggregates as they are.
#[derive(Debug, Default)]
pub struct WrapSlidingFrameAggregates;

impl OptimizerRule for WrapSlidingFrameAggregates {
    fn name(&self) -> &str {
        "wrap_sliding_frame_aggregates"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Window(window) = plan else {
            return Ok(Transformed::no(plan));
        };
        let Window {
            input,
            window_expr,
            schema,
        } = window;
        let mut changed = false;
        let window_expr = window_expr
            .into_iter()
            .map(|expr| {
                let result = expr.transform_up(wrap_sliding_frame_aggregate)?;
                changed |= result.transformed;
                Ok(result.data)
            })
            .collect::<Result<Vec<_>>>()?;
        let window = if changed {
            Window::try_new_with_schema(window_expr, input, schema)?
        } else {
            Window {
                input,
                window_expr,
                schema,
            }
        };
        Ok(Transformed::new_transformed(
            LogicalPlan::Window(window),
            changed,
        ))
    }
}

fn wrap_sliding_frame_aggregate(expr: Expr) -> Result<Transformed<Expr>> {
    let Expr::WindowFunction(mut function) = expr else {
        return Ok(Transformed::no(expr));
    };
    match &function.fun {
        WindowFunctionDefinition::AggregateUDF(udaf)
            if !udaf.inner().is::<SlidingFrameAggregate>()
                && (!function.params.window_frame.is_ever_expanding()
                    || matches!(udaf.name(), "sum" | "avg")) =>
        {
            function.fun = WindowFunctionDefinition::AggregateUDF(Arc::new(AggregateUDF::from(
                SlidingFrameAggregate::new(Arc::clone(udaf)),
            )));
            Ok(Transformed::yes(Expr::WindowFunction(function)))
        }
        _ => Ok(Transformed::no(Expr::WindowFunction(function))),
    }
}
