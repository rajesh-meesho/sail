// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, BooleanArray};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::cast::{as_large_string_array, as_string_array, as_string_view_array};
use datafusion_common::{Result, exec_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;

use crate::error::{invalid_arg_count_exec_err, unsupported_data_type_exec_err};
use crate::scalar::conversion::cast_string_to_int32::is_spark_trim_byte;

/// Casts a string to BOOLEAN the way Spark does.
///
/// Leading and trailing whitespace and control characters are trimmed, and the rest is
/// compared without case: `t`, `true`, `y`, `yes` and `1` are true, and `f`, `false`, `n`, `no`
/// and `0` are false. Any other string is NULL when `null_on_invalid` is set, as for TRY_CAST
/// and with ANSI mode off, and an error otherwise.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CastStringToBoolean {
    signature: Signature,
    null_on_invalid: bool,
}

impl CastStringToBoolean {
    pub const NAME: &'static str = "spark_cast_string_to_boolean";
    pub const TRY_NAME: &'static str = "spark_try_cast_string_to_boolean";

    pub fn new(null_on_invalid: bool) -> Self {
        Self {
            signature: Signature::uniform(
                1,
                vec![DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View],
                Volatility::Immutable,
            ),
            null_on_invalid,
        }
    }

    /// Whether a string that is not a boolean gives NULL rather than an error.
    pub fn null_on_invalid(&self) -> bool {
        self.null_on_invalid
    }

    fn cast(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [array] = args else {
            return Err(invalid_arg_count_exec_err(self.name(), (1, 1), args.len()));
        };
        match array.data_type() {
            DataType::Utf8 => self.cast_values(as_string_array(array)?.iter()),
            DataType::LargeUtf8 => self.cast_values(as_large_string_array(array)?.iter()),
            DataType::Utf8View => self.cast_values(as_string_view_array(array)?.iter()),
            other => Err(unsupported_data_type_exec_err(self.name(), "STRING", other)),
        }
    }

    fn cast_values<'a>(&self, values: impl Iterator<Item = Option<&'a str>>) -> Result<ArrayRef> {
        let values = values
            .map(|value| match value {
                None => Ok(None),
                Some(value) => match parse_spark_boolean(value) {
                    Some(value) => Ok(Some(value)),
                    None if self.null_on_invalid => Ok(None),
                    None => exec_err!(
                        "[CAST_INVALID_INPUT] The value '{value}' of the type \"STRING\" cannot be cast to \"BOOLEAN\" because it is malformed. Correct the value as per the syntax, or change its target type. Use `try_cast` to tolerate malformed input and return NULL instead."
                    ),
                },
            })
            .collect::<Result<BooleanArray>>()?;
        Ok(Arc::new(values))
    }
}

fn parse_spark_boolean(value: &str) -> Option<bool> {
    let value = value
        .trim_start_matches(|c: char| c.is_ascii() && is_spark_trim_byte(c as u8))
        .trim_end_matches(|c: char| c.is_ascii() && is_spark_trim_byte(c as u8));
    const TRUE_STRINGS: [&str; 5] = ["t", "true", "y", "yes", "1"];
    const FALSE_STRINGS: [&str; 5] = ["f", "false", "n", "no", "0"];
    if TRUE_STRINGS.iter().any(|s| value.eq_ignore_ascii_case(s)) {
        Some(true)
    } else if FALSE_STRINGS.iter().any(|s| value.eq_ignore_ascii_case(s)) {
        Some(false)
    } else {
        None
    }
}

impl ScalarUDFImpl for CastStringToBoolean {
    fn name(&self) -> &str {
        if self.null_on_invalid {
            Self::TRY_NAME
        } else {
            Self::NAME
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    /// The result is nullable when the input is, or when an invalid string becomes NULL.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable =
            self.null_on_invalid || args.arg_fields.iter().any(|field| field.is_nullable());
        Ok(Arc::new(Field::new(
            self.name(),
            DataType::Boolean,
            nullable,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(|args| self.cast(args), vec![])(&args.args)
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, AsArray, StringArray};

    use super::*;

    #[test]
    fn parses_spark_boolean_strings() {
        for value in ["t", "TRUE", " true ", "\ttrue\n", "y", "Yes", "1"] {
            assert_eq!(parse_spark_boolean(value), Some(true), "{value:?}");
        }
        for value in ["f", "False", "n", "NO", "0", " 0 "] {
            assert_eq!(parse_spark_boolean(value), Some(false), "{value:?}");
        }
        for value in ["on", "off", "x", "", "  ", "tru", "10"] {
            assert_eq!(parse_spark_boolean(value), None, "{value:?}");
        }
    }

    #[test]
    fn invalid_strings_are_null_or_an_error() -> Result<()> {
        let input: ArrayRef = Arc::new(StringArray::from(vec![Some("yes"), None, Some("on")]));
        let output = CastStringToBoolean::new(true).cast(&[Arc::clone(&input)])?;
        let output = output.as_boolean();
        assert!(output.value(0));
        assert!(output.is_null(1));
        assert!(output.is_null(2));
        assert!(CastStringToBoolean::new(false).cast(&[input]).is_err());
        Ok(())
    }
}
