// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, StringArray, as_primitive_array};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Int32Type};
use datafusion_common::cast::as_generic_string_array;
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};

use crate::error::{
    invalid_arg_count_exec_err, unsupported_data_type_exec_err, unsupported_data_types_exec_err,
};

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Conv {
    signature: Signature,
}

impl Default for Conv {
    fn default() -> Self {
        Self::new()
    }
}

impl Conv {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for Conv {
    fn name(&self) -> &str {
        "spark_conv"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let data_type = match args.arg_fields.first().map(|f| f.data_type()) {
            Some(DataType::Utf8) => DataType::Utf8,
            Some(DataType::Utf8View) => DataType::Utf8View,
            Some(DataType::LargeUtf8) => DataType::LargeUtf8,
            _ => DataType::Utf8,
        };
        Ok(Arc::new(Field::new(self.name(), data_type, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        let [num, from_base, to_base] = args.as_slice() else {
            return Err(invalid_arg_count_exec_err("spark_conv", (3, 3), args.len()));
        };

        if matches!(num, ColumnarValue::Array(_)) {
            return invoke_vectorized(num, from_base, to_base);
        }

        let num_str = match num {
            ColumnarValue::Scalar(scalar) if scalar.is_null() => {
                return Ok(ColumnarValue::Scalar(ScalarValue::Utf8(None)));
            }
            ColumnarValue::Scalar(scalar) => scalar.to_string(),
            _ => {
                return Err(unsupported_data_type_exec_err(
                    "spark_conv",
                    "Scalar String or Int",
                    &num.data_type(),
                ));
            }
        };

        match (from_base, to_base) {
            (
                ColumnarValue::Scalar(ScalarValue::Int32(Some(from))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(to))),
            ) => Ok(ColumnarValue::Scalar(ScalarValue::Utf8(spark_conv(
                &num_str, *from, *to,
            )))),
            _ => {
                let types = vec![num.data_type(), from_base.data_type(), to_base.data_type()];
                Err(unsupported_data_types_exec_err(
                    "spark_conv",
                    "(Utf8 | Utf8View | LargeUtf8 | Int32, Int32, Int32)",
                    &types,
                ))
            }
        }
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        let [input_type, from_base_type, to_base_type] = types else {
            return Err(invalid_arg_count_exec_err(
                "spark_conv",
                (3, 3),
                types.len(),
            ));
        };

        // Spark casts the number to a string, so other numeric types are read as that text.
        let input_type = match input_type {
            DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8 | DataType::Int32 => {
                Some(input_type.clone())
            }
            DataType::Null => Some(DataType::Utf8),
            other if other.is_numeric() => Some(DataType::Utf8),
            _ => None,
        };
        let valid_from: bool = matches!(from_base_type, DataType::Int32);
        let valid_to: bool = matches!(to_base_type, DataType::Int32);

        if let Some(input_type) = input_type
            && valid_from
            && valid_to
        {
            Ok(vec![
                input_type,
                from_base_type.clone(),
                to_base_type.clone(),
            ])
        } else {
            Err(unsupported_data_types_exec_err(
                "spark_conv",
                "Utf8 | Utf8View | LargeUtf8 | Int32, Int32, Int32",
                types,
            ))
        }
    }
}

fn invoke_vectorized(
    num: &ColumnarValue,
    from_base: &ColumnarValue,
    to_base: &ColumnarValue,
) -> Result<ColumnarValue> {
    let from: i32 = match from_base {
        ColumnarValue::Scalar(ScalarValue::Int32(Some(v))) => *v,
        _ => {
            return Err(unsupported_data_types_exec_err(
                "spark_conv",
                "(..., Int32, Int32)",
                &[num.data_type(), from_base.data_type(), to_base.data_type()],
            ));
        }
    };

    let to: i32 = match to_base {
        ColumnarValue::Scalar(ScalarValue::Int32(Some(v))) => *v,
        _ => {
            return Err(unsupported_data_types_exec_err(
                "spark_conv",
                "(..., Int32, Int32)",
                &[num.data_type(), from_base.data_type(), to_base.data_type()],
            ));
        }
    };

    let array: &ArrayRef = match num {
        ColumnarValue::Array(array) => array,
        _ => {
            return exec_err!("Expected array input for `num` in spark_conv");
        }
    };

    let len: usize = array.len();

    if !(2..=36).contains(&from) || !(2..=36).contains(&to.unsigned_abs()) {
        return Ok(ColumnarValue::Array(Arc::new(StringArray::from_iter(
            std::iter::repeat_n(None::<String>, len),
        ))));
    }
    let result: StringArray = match array.data_type() {
        DataType::Utf8 => {
            let strings = as_generic_string_array::<i32>(array)?;
            strings
                .iter()
                .map(|opt| opt.and_then(|s| spark_conv(s, from, to)))
                .collect()
        }
        DataType::LargeUtf8 => {
            let strings = as_generic_string_array::<i64>(array)?;
            strings
                .iter()
                .map(|opt| opt.and_then(|s| spark_conv(s, from, to)))
                .collect()
        }
        DataType::Int32 => {
            let ints = as_primitive_array::<Int32Type>(array);
            ints.iter()
                .map(|opt| opt.and_then(|v| spark_conv(&v.to_string(), from, to)))
                .collect()
        }
        _ => {
            return Err(unsupported_data_types_exec_err(
                "spark_conv",
                "(Utf8 | LargeUtf8 | Int32, Int32, Int32)",
                &[
                    array.data_type().clone(),
                    from_base.data_type(),
                    to_base.data_type(),
                ],
            ));
        }
    };

    Ok(ColumnarValue::Array(Arc::new(result)))
}

/// Converts a number between bases as Spark's `NumberConverter` does. Spaces around the number
/// are ignored. The digits after an
/// optional `-` are read up to the first character that is not a digit in `from`, as an unsigned
/// 64-bit value that becomes all ones on overflow. A negative number is written in two's
/// complement when `to` is positive, and with a sign when `to` is negative.
fn spark_conv(num: &str, from: i32, to: i32) -> Option<String> {
    let num = num.trim_matches(' ');
    if !(2..=36).contains(&from) || !(2..=36).contains(&to.unsigned_abs()) || num.is_empty() {
        return None;
    }
    let (mut negative, digits) = match num.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, num),
    };
    let from = from as u32;
    let mut value: u64 = 0;
    for c in digits.chars() {
        let Some(digit) = c.to_digit(from) else {
            break;
        };
        match value
            .checked_mul(from as u64)
            .and_then(|v| v.checked_add(digit as u64))
        {
            Some(v) => value = v,
            None => {
                value = u64::MAX;
                break;
            }
        }
    }
    if negative && to > 0 {
        value = if (value as i64) < 0 {
            u64::MAX
        } else {
            value.wrapping_neg()
        };
    }
    if to < 0 && (value as i64) < 0 {
        value = value.wrapping_neg();
        negative = true;
    }
    let mut text = to_unsigned_radix_string(value, to.unsigned_abs());
    if negative && to < 0 {
        text.insert(0, '-');
    }
    Some(text)
}

fn to_unsigned_radix_string(mut n: u64, radix: u32) -> String {
    let mut digits = vec![];
    loop {
        let digit = (n % radix as u64) as u32;
        digits.push(
            char::from_digit(digit, radix)
                .map(|c| c.to_ascii_uppercase())
                .unwrap_or('?'),
        );
        n /= radix as u64;
        if n == 0 {
            break;
        }
    }
    digits.iter().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_conv_matches_spark() {
        assert_eq!(spark_conv("10", 10, 2).as_deref(), Some("1010"));
        assert_eq!(spark_conv("255", 10, 16).as_deref(), Some("FF"));
        assert_eq!(spark_conv("ff", 16, 10).as_deref(), Some("255"));
        assert_eq!(spark_conv("0", 10, 36).as_deref(), Some("0"));
        assert_eq!(
            spark_conv("-7", 10, 16).as_deref(),
            Some("FFFFFFFFFFFFFFF9")
        );
        assert_eq!(
            spark_conv("-2147483648", 10, 16).as_deref(),
            Some("FFFFFFFF80000000")
        );
        assert_eq!(spark_conv("-7", 10, -16).as_deref(), Some("-7"));
        assert_eq!(
            spark_conv("FFFFFFFFFFFFFFF9", 16, -10).as_deref(),
            Some("-7")
        );
        assert_eq!(spark_conv("12x4", 10, 16).as_deref(), Some("C"));
        assert_eq!(spark_conv("x", 10, 16).as_deref(), Some("0"));
        assert_eq!(
            spark_conv("99999999999999999999999", 10, 16).as_deref(),
            Some("FFFFFFFFFFFFFFFF")
        );
        assert_eq!(spark_conv("", 10, 16), None);
        assert_eq!(spark_conv(" 7", 10, 16).as_deref(), Some("7"));
        assert_eq!(spark_conv("-", 10, 16).as_deref(), Some("0"));
        assert_eq!(spark_conv("zz", 36, 10).as_deref(), Some("1295"));
        assert_eq!(spark_conv("10", 1, 16), None);
        assert_eq!(spark_conv("10", 10, 37), None);
    }
}
