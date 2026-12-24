// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field};
use datafusion_common::ScalarValue;
use datafusion_expr::{ExprSchemable, ScalarUDF, ScalarUDFImpl, cast, expr, lit, when};
use datafusion_functions::math::expr_fn::abs;
use datafusion_functions_nested::expr_fn;
use sail_common_datafusion::utils::items::ItemTaker;
use sail_function::scalar::array::array_from_values::ArrayFromValues;
use sail_function::scalar::collection::concat::Concat;
use sail_function::scalar::collection::element::{array_element, map_element};
use sail_function::scalar::collection::reverse::Reverse;
use sail_function::scalar::conditional::coalesce::CoalesceFunc;
use sail_function::scalar::conversion::to_string::ToUtf8;
use sail_function::scalar::misc::raise_error::RaiseError;

use crate::error::{PlanError, PlanResult};
use crate::function::common::{ScalarFunction, ScalarFunctionInput};
use crate::function::scalar::string::with_string_arguments;
use crate::resolver::spark_interval_metadata_for_expression;

/// Spark concatenates arrays with different element types by casting them to the common
/// element type that the `array` function gives the same values. Element types that the
/// rules below do not cover are left to the `concat` type check:
/// - With ANSI mode off, a string mixes only with integer and DATE elements, whose list cast
///   to string gives Spark's text. With ANSI mode on, Spark casts the string to the other type.
/// - Struct fields must have the same names in the same order, as in Spark.
fn concat(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        arguments,
        function_context,
    } = input;
    let fields = arguments
        .iter()
        .map(|arg| Ok(arg.to_field(function_context.schema)?.1))
        .collect::<PlanResult<Vec<_>>>()?;
    let items = fields
        .iter()
        .map(|field| match field.data_type() {
            DataType::List(item) => Some(item),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    let call = |arguments| ScalarUDF::from(Concat::new()).call(arguments);
    let Some(items) = items else {
        // Spark casts FLOAT and DOUBLE arguments to strings in Java notation, such as `1.0E20`,
        // and DECIMAL arguments too with ANSI mode off, such as `1.00E-8`.
        let java_decimal_notation = !function_context.plan_config.ansi_mode;
        let arguments = arguments
            .into_iter()
            .zip(&fields)
            .map(|(arg, field)| match field.data_type() {
                DataType::Float16
                | DataType::Float32
                | DataType::Float64
                | DataType::Decimal128(..)
                | DataType::Decimal256(..) => Ok(ScalarUDF::from(
                    ToUtf8::new().with_java_decimal_notation(java_decimal_notation),
                )
                .call(vec![arg])),
                // A TIMESTAMP_NTZ is written without trailing zeros in the fraction, as CAST does.
                DataType::Timestamp(_, None) => Ok(ScalarUDF::from(ToUtf8::new()).call(vec![arg])),
                // An interval is written as its literal, such as `INTERVAL '3' DAY`.
                DataType::Duration(_) | DataType::Interval(_) => {
                    match spark_interval_metadata_for_expression(&arg, function_context.schema)? {
                        Some(interval) => {
                            let interval = lit(interval.to_json()?);
                            Ok(ScalarUDF::from(ToUtf8::new()).call(vec![arg, interval]))
                        }
                        None => Ok(arg),
                    }
                }
                _ => Ok(arg),
            })
            .collect::<PlanResult<Vec<_>>>()?;
        return Ok(call(arguments));
    };
    let item_types = items
        .iter()
        .map(|item| item.data_type().clone())
        .filter(|data_type| !data_type.is_null())
        .collect::<Vec<_>>();
    if item_types
        .windows(2)
        .all(|pair| pair[0].equals_datatype(&pair[1]))
    {
        return Ok(call(arguments));
    }
    let ansi_mode = function_context.plan_config.ansi_mode;
    if item_types.iter().any(|data_type| data_type.is_string())
        && !item_types.iter().all(|data_type| {
            data_type.is_string()
                || (!ansi_mode && (data_type.is_integer() || *data_type == DataType::Date32))
        })
    {
        return Ok(call(arguments));
    }
    if !item_types
        .windows(2)
        .all(|pair| struct_names_match(&pair[0], &pair[1]))
    {
        return Ok(call(arguments));
    }
    let Some(item_type) = ArrayFromValues::new()
        .coerce_types(&item_types)
        .ok()
        .and_then(|types| types.into_iter().next())
    else {
        return Ok(call(arguments));
    };
    // With ANSI mode on, Spark widens an integer and a FLOAT to DOUBLE.
    let item_type = if ansi_mode
        && item_type == DataType::Float32
        && item_types.iter().any(|data_type| data_type.is_integer())
    {
        DataType::Float64
    } else {
        item_type
    };
    let nullable = items.iter().any(|item| item.is_nullable());
    let list_type = DataType::List(Arc::new(Field::new_list_field(item_type, nullable)));
    let arguments = arguments
        .into_iter()
        .zip(items)
        .map(|(arg, item)| {
            if item.data_type().is_null() {
                arg
            } else {
                cast(arg, list_type.clone())
            }
        })
        .collect();
    Ok(call(arguments))
}

/// Whether structs at the same position in two types have the same field names in order.
fn struct_names_match(left: &DataType, right: &DataType) -> bool {
    match (left, right) {
        (DataType::Struct(left), DataType::Struct(right)) => {
            left.len() == right.len()
                && left.iter().zip(right.iter()).all(|(left, right)| {
                    left.name() == right.name()
                        && struct_names_match(left.data_type(), right.data_type())
                })
        }
        (DataType::List(left), DataType::List(right)) => {
            struct_names_match(left.data_type(), right.data_type())
        }
        // Compare map keys and values, not the names of the Arrow entry struct.
        (DataType::Map(left, _), DataType::Map(right, _)) => {
            match (left.data_type(), right.data_type()) {
                (DataType::Struct(left), DataType::Struct(right)) => {
                    left.len() == right.len()
                        && left.iter().zip(right.iter()).all(|(left, right)| {
                            struct_names_match(left.data_type(), right.data_type())
                        })
                }
                _ => true,
            }
        }
        _ => true,
    }
}

fn size(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let value = input.arguments.one()?;

    let result = match value.get_type(input.function_context.schema)? {
        DataType::List(_)
        | DataType::ListView(_)
        | DataType::FixedSizeList(..)
        | DataType::LargeList(_)
        | DataType::LargeListView(_) => Ok(cast(expr_fn::array_length(value), DataType::Int32)),
        DataType::Map(..) => Ok(cast(expr_fn::cardinality(value), DataType::Int32)),
        DataType::Null => Ok(lit(ScalarValue::Int32(None))),
        wrong_type => Err(PlanError::InvalidArgument(format!(
            "size expects List or Map as argument, got {wrong_type:?}"
        ))),
    }?;

    let config = input.function_context.plan_config;
    if config.legacy_size_of_null && !config.ansi_mode {
        Ok(ScalarUDF::from(CoalesceFunc::new()).call(vec![result, lit(-1_i32)]))
    } else {
        // TODO: Preserve input nullability in nonlegacy mode; see the size/cardinality schema tests.
        Ok(result)
    }
}

fn element_at(input: ScalarFunctionInput, is_try: bool) -> PlanResult<expr::Expr> {
    let (collection, element) = input.arguments.two()?;
    let name = if is_try {
        "try_element_at"
    } else {
        "element_at"
    };
    let null_or_out_of_bounds = if is_try || !input.function_context.plan_config.ansi_mode {
        lit(ScalarValue::Null)
    } else {
        ScalarUDF::from(RaiseError::new()).call(vec![lit("element_at: the index is out of bounds")])
    };

    Ok(match collection.get_type(input.function_context.schema)? {
        DataType::List(_)
        | DataType::ListView(_)
        | DataType::FixedSizeList(..)
        | DataType::LargeList(_)
        | DataType::LargeListView(_) => {
            when(element.clone().eq(lit(0)), ScalarUDF::from(RaiseError::new()).call(
            vec![lit(format!("{name}: the index 0 is invalid. An index shall be either < 0 or > 0 (the first element has index 1)"))]
                )).when( abs(element.clone()).not_between(lit(1), expr_fn::array_length(collection.clone())),
                null_or_out_of_bounds
                )
                .when(lit(true), array_element(collection, element)).end()?
        }
        DataType::Map(..) => map_element(collection, element),
        wrong_type => ScalarUDF::from(RaiseError::new()).call(vec![lit(format!(
            "{name} expects List or Map type as first argument, got {wrong_type:?}",
        ))]),
    })
}

pub(super) fn list_built_in_collection_functions() -> Vec<(&'static str, ScalarFunction)> {
    use crate::function::common::ScalarFunctionBuilder as F;

    vec![
        ("cardinality", F::custom(size)),
        ("deep_size", F::unary(expr_fn::cardinality)),
        ("element_at", F::custom(|input| element_at(input, false))),
        ("size", F::custom(size)),
        ("array_concat", F::udf(Concat::new())),
        ("concat", F::custom(concat)),
        (
            "reverse",
            with_string_arguments(|_| true, F::udf(Reverse::new())),
        ),
        ("try_element_at", F::custom(|input| element_at(input, true))),
    ]
}
