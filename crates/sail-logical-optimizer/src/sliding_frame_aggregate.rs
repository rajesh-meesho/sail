// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{DFSchema, Result, ScalarValue};
use datafusion_expr::expr::{WindowFunction, WindowFunctionDefinition};
use datafusion_expr::logical_plan::Window;
use datafusion_expr::{
    AggregateUDF, Expr, ExprSchemable, LogicalPlan, WindowFrameBound, WindowFrameUnits,
};
use sail_function::aggregate::frame_lanes::{FRAME_LANES, LaneFrame, evaluates_in_lanes};
use sail_function::aggregate::sliding_frame::SlidingFrameAggregate;

/// Wraps aggregate functions of window expressions in [`SlidingFrameAggregate`], so that they
/// are evaluated over each frame as Spark does. It wraps every aggregate whose frame does not
/// grow, and the sum and average over any frame, which add doubles in the order of the rows.
/// A ROWS frame from a row at or before the current row to a row at or after it, of an aggregate
/// that evaluates frames in lanes, is planned to end `FRAME_LANES` rows later.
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
                let name = expr.schema_name().to_string();
                let result =
                    expr.transform_up(|expr| wrap_sliding_frame_aggregate(expr, input.schema()))?;
                changed |= result.transformed;
                // A planned frame that differs from the frame as written changes the name.
                Ok(if result.data.schema_name().to_string() == name {
                    result.data
                } else {
                    result.data.alias(name)
                })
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

fn wrap_sliding_frame_aggregate(expr: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    let Expr::WindowFunction(mut function) = expr else {
        return Ok(Transformed::no(expr));
    };
    match &function.fun {
        WindowFunctionDefinition::AggregateUDF(udaf)
            if !udaf.inner().is::<SlidingFrameAggregate>()
                && (!function.params.window_frame.is_ever_expanding()
                    || matches!(udaf.name(), "sum" | "avg")) =>
        {
            let udaf = Arc::clone(udaf);
            let row_ordered = matches!(udaf.name(), "sum" | "avg")
                && function
                    .params
                    .args
                    .iter()
                    .map(|arg| arg.get_type(schema))
                    .collect::<Result<Vec<_>>>()?
                    .iter()
                    .any(|data_type| data_type.is_floating());
            let wrapped = match lane_frame(&function, &udaf, schema)? {
                Some(lanes) => {
                    function.params.window_frame.end_bound = WindowFrameBound::Following(
                        ScalarValue::UInt64(Some(lanes.following + FRAME_LANES as u64)),
                    );
                    SlidingFrameAggregate::with_lanes(udaf, lanes)
                }
                None => SlidingFrameAggregate::new(udaf),
            }
            .with_row_order(row_ordered);
            function.fun =
                WindowFunctionDefinition::AggregateUDF(Arc::new(AggregateUDF::from(wrapped)));
            Ok(Transformed::yes(Expr::WindowFunction(function)))
        }
        _ => Ok(Transformed::no(Expr::WindowFunction(function))),
    }
}

/// The ROWS frame of `function`, if its frames are evaluated in lanes: one from a row at or
/// before the current row to a row at or after it, of an aggregate that supports lanes.
fn lane_frame(
    function: &WindowFunction,
    udaf: &AggregateUDF,
    schema: &DFSchema,
) -> Result<Option<LaneFrame>> {
    let frame = &function.params.window_frame;
    if frame.units != WindowFrameUnits::Rows || function.params.filter.is_some() {
        return Ok(None);
    }
    let preceding = match &frame.start_bound {
        WindowFrameBound::CurrentRow
        | WindowFrameBound::Following(ScalarValue::UInt64(Some(0))) => 0,
        WindowFrameBound::Preceding(ScalarValue::UInt64(Some(n))) => *n,
        _ => return Ok(None),
    };
    let following = match &frame.end_bound {
        WindowFrameBound::CurrentRow
        | WindowFrameBound::Preceding(ScalarValue::UInt64(Some(0))) => 0,
        WindowFrameBound::Following(ScalarValue::UInt64(Some(n)))
            if n.checked_add(FRAME_LANES as u64).is_some() =>
        {
            *n
        }
        _ => return Ok(None),
    };
    let arg_types = function
        .params
        .args
        .iter()
        .map(|arg| arg.get_type(schema))
        .collect::<Result<Vec<_>>>()?;
    Ok(
        evaluates_in_lanes(udaf, &arg_types, function.params.distinct).then_some(LaneFrame {
            preceding,
            following,
        }),
    )
}
