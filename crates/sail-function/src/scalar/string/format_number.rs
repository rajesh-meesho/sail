// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, Int32Array, StringArray};
use datafusion::arrow::datatypes::{
    DataType, Decimal128Type, Field, FieldRef, Float64Type, Int64Type,
};
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};

use super::utils::decimal_format::{
    FormatInput, format_with_parsed_pattern, insert_grouping, parse_pattern,
};

/// Formats a number to a string with comma grouping or a DecimalFormat pattern.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct FormatNumber {
    signature: Signature,
}

impl Default for FormatNumber {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatNumber {
    /// Creates a new `FormatNumber` instance.
    pub fn new() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for FormatNumber {
    fn name(&self) -> &str {
        "format_number"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    /// Spark: `FormatNumber.nullable = true`, unconditional.
    /// <https://github.com/apache/spark/blob/v4.2.0/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/stringExpressions.scala#L3367>
    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;
        if args.len() != 2 {
            return exec_err!("`format_number` requires 2 arguments, got {}", args.len());
        }

        match &args[1] {
            ColumnarValue::Scalar(s) => match s {
                ScalarValue::Int8(Some(d)) => {
                    format_with_scalar_spec(&args[0], |v| format_number_fixed(v, *d as i32))
                }
                ScalarValue::Int16(Some(d)) => {
                    format_with_scalar_spec(&args[0], |v| format_number_fixed(v, *d as i32))
                }
                ScalarValue::Int32(Some(d)) => {
                    format_with_scalar_spec(&args[0], |v| format_number_fixed(v, *d))
                }
                ScalarValue::Int64(Some(d)) => {
                    format_with_scalar_spec(&args[0], |v| format_number_fixed(v, *d as i32))
                }
                ScalarValue::Utf8(Some(pattern)) => {
                    let parsed = parse_pattern(pattern)?;
                    format_with_scalar_spec(&args[0], |v| {
                        Some(format_with_parsed_pattern(&v, &parsed))
                    })
                }
                ScalarValue::Int8(None)
                | ScalarValue::Int16(None)
                | ScalarValue::Int32(None)
                | ScalarValue::Int64(None)
                | ScalarValue::Utf8(None) => Ok(ColumnarValue::Scalar(ScalarValue::Utf8(None))),
                other => exec_err!(
                    "`format_number` second argument must be INT or STRING, got {}",
                    other.data_type()
                ),
            },
            ColumnarValue::Array(arr) => {
                let dt = arr.data_type();
                if dt.is_integer() {
                    format_with_per_row_decimal_places(&args[0], arr)
                } else if matches!(
                    dt,
                    DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8
                ) {
                    format_with_per_row_pattern(&args[0], arr)
                } else {
                    exec_err!(
                        "`format_number` second argument must be INT or STRING, got {:?}",
                        dt
                    )
                }
            }
        }
    }
}

/// Formats a number with `d` decimal places and comma-separated thousands.
fn format_number_fixed(value: FormatInput, decimal_places: i32) -> Option<String> {
    if decimal_places < 0 {
        return None;
    }
    if let Some(text) = value.non_finite_text() {
        return Some(text.to_string());
    }
    Some(insert_grouping(&value.to_fixed(decimal_places as usize), 3))
}

/// Formats numbers using a single scalar format spec broadcast across all rows.
fn format_with_scalar_spec(
    number: &ColumnarValue,
    fmt: impl Fn(FormatInput) -> Option<String>,
) -> Result<ColumnarValue> {
    match number {
        ColumnarValue::Scalar(scalar) => {
            let value = scalar_to_input(scalar)?;
            Ok(ColumnarValue::Scalar(ScalarValue::Utf8(
                value.and_then(&fmt),
            )))
        }
        ColumnarValue::Array(arr) => {
            let inputs = array_to_inputs(arr)?;
            let result: StringArray = inputs.into_iter().map(|opt| opt.and_then(&fmt)).collect();
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }
}

/// Formats numbers where each row has its own decimal places spec.
fn format_with_per_row_decimal_places(
    number: &ColumnarValue,
    decimal_arr: &ArrayRef,
) -> Result<ColumnarValue> {
    let casted = datafusion::arrow::compute::cast(decimal_arr, &DataType::Int32)?;
    let d_arr = casted
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| {
            datafusion_common::DataFusionError::Internal(
                "Failed to cast decimal places to Int32Array".to_string(),
            )
        })?;

    match number {
        ColumnarValue::Array(arr) => {
            let inputs = array_to_inputs(arr)?;
            let result: StringArray = inputs
                .into_iter()
                .zip(d_arr.iter())
                .map(|(v_opt, d_opt)| match (v_opt, d_opt) {
                    (Some(v), Some(d)) => format_number_fixed(v, d),
                    _ => None,
                })
                .collect();
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
        ColumnarValue::Scalar(scalar) => {
            let value = scalar_to_input(scalar)?;
            let result: StringArray = d_arr
                .iter()
                .map(|d_opt| match (value, d_opt) {
                    (Some(v), Some(d)) => format_number_fixed(v, d),
                    _ => None,
                })
                .collect();
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }
}

/// Formats numbers where each row has its own pattern string spec.
fn format_with_per_row_pattern(
    number: &ColumnarValue,
    pattern_arr: &ArrayRef,
) -> Result<ColumnarValue> {
    let casted = datafusion::arrow::compute::cast(pattern_arr, &DataType::Utf8)?;
    let p_arr = casted
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| {
            datafusion_common::DataFusionError::Internal(
                "Failed to cast pattern to StringArray".to_string(),
            )
        })?;

    match number {
        ColumnarValue::Array(arr) => {
            let inputs = array_to_inputs(arr)?;
            let result: Result<Vec<Option<String>>> = inputs
                .into_iter()
                .zip(p_arr.iter())
                .map(|(v_opt, p_opt)| match (v_opt, p_opt) {
                    (Some(v), Some(p)) => {
                        let parsed = parse_pattern(p)?;
                        Ok(Some(format_with_parsed_pattern(&v, &parsed)))
                    }
                    _ => Ok(None),
                })
                .collect();
            let arr: StringArray = result?.into_iter().collect();
            Ok(ColumnarValue::Array(Arc::new(arr)))
        }
        ColumnarValue::Scalar(scalar) => {
            let value = scalar_to_input(scalar)?;
            let result: Result<Vec<Option<String>>> = p_arr
                .iter()
                .map(|p_opt| match (value, p_opt) {
                    (Some(v), Some(p)) => {
                        let parsed = parse_pattern(p)?;
                        Ok(Some(format_with_parsed_pattern(&v, &parsed)))
                    }
                    _ => Ok(None),
                })
                .collect();
            let arr: StringArray = result?.into_iter().collect();
            Ok(ColumnarValue::Array(Arc::new(arr)))
        }
    }
}

/// Reads a scalar as Spark passes it to `DecimalFormat`: integers and DECIMAL values exactly, and
/// FLOAT values widened to DOUBLE.
fn scalar_to_input(scalar: &ScalarValue) -> Result<Option<FormatInput>> {
    let exact = |v: Option<i64>| {
        v.map(|v| FormatInput::Exact {
            unscaled: i128::from(v),
            scale: 0,
        })
    };
    match scalar {
        ScalarValue::Float64(v) => Ok(v.map(FormatInput::Float)),
        ScalarValue::Float32(v) => Ok(v.map(|x| FormatInput::Float(f64::from(x)))),
        ScalarValue::Int8(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::Int16(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::Int32(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::Int64(v) => Ok(exact(*v)),
        ScalarValue::UInt8(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::UInt16(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::UInt32(v) => Ok(exact(v.map(i64::from))),
        ScalarValue::UInt64(v) => Ok(v.map(|v| FormatInput::Exact {
            unscaled: i128::from(v),
            scale: 0,
        })),
        ScalarValue::Decimal128(v, _, scale) if *scale >= 0 => Ok(v.map(|v| FormatInput::Exact {
            unscaled: v,
            scale: *scale as u32,
        })),
        ScalarValue::Null => Ok(None),
        other if other.data_type().is_numeric() => {
            let value = other.cast_to(&DataType::Float64)?;
            match value {
                ScalarValue::Float64(v) => Ok(v.map(FormatInput::Float)),
                _ => Ok(None),
            }
        }
        other => exec_err!(
            "`format_number` first argument must be numeric, got {}",
            other.data_type()
        ),
    }
}

/// Reads an array as [`scalar_to_input`] reads a scalar.
fn array_to_inputs(arr: &ArrayRef) -> Result<Vec<Option<FormatInput>>> {
    match arr.data_type() {
        DataType::Decimal128(_, scale) if *scale >= 0 => {
            let scale = *scale as u32;
            Ok(arr
                .as_primitive::<Decimal128Type>()
                .iter()
                .map(|v| v.map(|unscaled| FormatInput::Exact { unscaled, scale }))
                .collect())
        }
        data_type if data_type.is_integer() => {
            let casted = datafusion::arrow::compute::cast(arr, &DataType::Int64)?;
            Ok(casted
                .as_primitive::<Int64Type>()
                .iter()
                .map(|v| {
                    v.map(|v| FormatInput::Exact {
                        unscaled: i128::from(v),
                        scale: 0,
                    })
                })
                .collect())
        }
        DataType::Null => Ok(vec![None; arr.len()]),
        _ => {
            let casted = datafusion::arrow::compute::cast(arr, &DataType::Float64)?;
            Ok(casted
                .as_primitive::<Float64Type>()
                .iter()
                .map(|v| v.map(FormatInput::Float))
                .collect())
        }
    }
}
