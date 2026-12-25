// SPDX-License-Identifier: Apache-2.0

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::error::Result;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_expr::expressions::CastExpr;
use sail_common_datafusion::data_type::contains_float;

/// The aggregate functions whose states merge to the same result whichever rows each state
/// covers, provided that the states hold no floating-point values.
const EXACT_MERGE_FUNCTIONS: &[&str] = &[
    "count", "sum", "avg", "min", "max", "bool_and", "bool_or", "bit_and", "bit_or", "bit_xor",
];

/// The aggregate functions whose states merge exactly for any type, since the merge picks one
/// of the values.
const SELECTING_FUNCTIONS: &[&str] = &["min", "max"];

/// Returns whether merging the states of the aggregate gives the same result however its input
/// rows are divided among the states, `schema` being the input schema of the aggregate. A state
/// merged once for each copy of its rows then also gives the result of the copied rows.
pub(crate) fn merges_exactly(expr: &AggregateFunctionExpr, schema: &Schema) -> Result<bool> {
    let name = expr.fun().name();
    if expr.is_distinct() || !EXACT_MERGE_FUNCTIONS.contains(&name) {
        return Ok(false);
    }
    let float_state = expr
        .state_fields()?
        .iter()
        .any(|field| contains_float(field.data_type()));
    Ok(!float_state
        || SELECTING_FUNCTIONS.contains(&name)
        || is_average_of_small_integers(expr, schema)?)
}

/// Returns whether the aggregate is `avg` of an integer of at most 32 bits cast to a double.
/// The sum in its state then holds whole numbers, which a double adds exactly in any order
/// while the sum stays within 2^53.
pub(crate) fn is_average_of_small_integers(
    expr: &AggregateFunctionExpr,
    schema: &Schema,
) -> Result<bool> {
    let arguments = expr.expressions();
    let [argument] = arguments.as_slice() else {
        return Ok(false);
    };
    let Some(cast) = argument.downcast_ref::<CastExpr>() else {
        return Ok(false);
    };
    Ok(expr.fun().name() == "avg"
        && *cast.cast_type() == DataType::Float64
        && matches!(
            cast.expr().data_type(schema)?,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
        ))
}
