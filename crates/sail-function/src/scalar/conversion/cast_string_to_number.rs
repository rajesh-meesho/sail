// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Float32Array, Float64Array, Int8Array, Int16Array, Int64Array,
};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::cast::{as_large_string_array, as_string_array, as_string_view_array};
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;

use crate::scalar::conversion::cast_string_to_int32::parse_spark_legacy_string_to_i64;

/// Spark's non-ANSI cast of a string to TINYINT, SMALLINT, BIGINT, FLOAT or DOUBLE, which gives
/// NULL for a string that is not a number of the target type. The ANSI cast to FLOAT or DOUBLE
/// parses the same strings and raises `CAST_INVALID_INPUT` for the others.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CastStringToNumber {
    signature: Signature,
    target: DataType,
    ansi: bool,
}

impl CastStringToNumber {
    pub const INT8: &'static str = "spark_cast_string_to_int8";
    pub const INT16: &'static str = "spark_cast_string_to_int16";
    pub const INT64: &'static str = "spark_cast_string_to_int64";
    pub const FLOAT32: &'static str = "spark_cast_string_to_float32";
    pub const FLOAT64: &'static str = "spark_cast_string_to_float64";
    pub const ANSI_FLOAT32: &'static str = "spark_ansi_cast_string_to_float32";
    pub const ANSI_FLOAT64: &'static str = "spark_ansi_cast_string_to_float64";

    /// Returns `None` unless `target` is `Int8`, `Int16`, `Int64`, `Float32` or `Float64`.
    pub fn try_new(target: &DataType) -> Option<Self> {
        match target {
            DataType::Int8
            | DataType::Int16
            | DataType::Int64
            | DataType::Float32
            | DataType::Float64 => Some(Self {
                signature: Signature::uniform(
                    1,
                    vec![DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View],
                    Volatility::Immutable,
                ),
                target: target.clone(),
                ansi: false,
            }),
            _ => None,
        }
    }

    /// The ANSI cast, which raises an error for a string that is not a number.
    /// Returns `None` unless `target` is `Float32` or `Float64`.
    pub fn try_new_ansi(target: &DataType) -> Option<Self> {
        match target {
            DataType::Float32 | DataType::Float64 => {
                Self::try_new(target).map(|udf| Self { ansi: true, ..udf })
            }
            _ => None,
        }
    }

    /// Whether text that is not a number gives NULL, which holds unless ANSI mode is on.
    pub fn null_on_invalid(&self) -> bool {
        !self.ansi
    }

    pub fn target(&self) -> &DataType {
        &self.target
    }

    /// The function with the given name, as [`ScalarUDFImpl::name`] gives it.
    pub fn from_name(name: &str) -> Option<Self> {
        let target = match name {
            Self::INT8 => DataType::Int8,
            Self::INT16 => DataType::Int16,
            Self::INT64 => DataType::Int64,
            Self::FLOAT32 => DataType::Float32,
            Self::FLOAT64 => DataType::Float64,
            Self::ANSI_FLOAT32 => return Self::try_new_ansi(&DataType::Float32),
            Self::ANSI_FLOAT64 => return Self::try_new_ansi(&DataType::Float64),
            _ => return None,
        };
        Self::try_new(&target)
    }
}

impl ScalarUDFImpl for CastStringToNumber {
    fn name(&self) -> &str {
        match (&self.target, self.ansi) {
            (DataType::Int8, _) => Self::INT8,
            (DataType::Int16, _) => Self::INT16,
            (DataType::Int64, _) => Self::INT64,
            (DataType::Float32, false) => Self::FLOAT32,
            (DataType::Float32, true) => Self::ANSI_FLOAT32,
            (_, false) => Self::FLOAT64,
            (_, true) => Self::ANSI_FLOAT64,
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), self.target.clone(), true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let target = self.target.clone();
        let ansi = self.ansi;
        make_scalar_function(
            move |args: &[ArrayRef]| cast_strings(args, &target, ansi),
            vec![],
        )(&args.args)
    }
}

fn cast_strings(args: &[ArrayRef], target: &DataType, ansi: bool) -> Result<ArrayRef> {
    let [array] = args else {
        return exec_err!(
            "string to number cast expects 1 argument, got {}",
            args.len()
        );
    };
    let values: Box<dyn Iterator<Item = Option<&str>>> = match array.data_type() {
        DataType::Utf8 => Box::new(as_string_array(array)?.iter()),
        DataType::LargeUtf8 => Box::new(as_large_string_array(array)?.iter()),
        DataType::Utf8View => Box::new(as_string_view_array(array)?.iter()),
        other => return exec_err!("string to number cast does not support {other}"),
    };
    let integer = |v: Option<&str>| v.and_then(parse_spark_legacy_string_to_i64);
    let result: ArrayRef = match target {
        DataType::Int8 => Arc::new(
            values
                .map(|v| integer(v).and_then(|n| i8::try_from(n).ok()))
                .collect::<Int8Array>(),
        ),
        DataType::Int16 => Arc::new(
            values
                .map(|v| integer(v).and_then(|n| i16::try_from(n).ok()))
                .collect::<Int16Array>(),
        ),
        DataType::Int64 => Arc::new(values.map(integer).collect::<Int64Array>()),
        DataType::Float32 => Arc::new(
            values
                .map(|v| parse_or_raise(v, parse_spark_string_to_f32, ansi, "FLOAT"))
                .collect::<Result<Float32Array>>()?,
        ),
        DataType::Float64 => Arc::new(
            values
                .map(|v| parse_or_raise(v, parse_spark_string_to_f64, ansi, "DOUBLE"))
                .collect::<Result<Float64Array>>()?,
        ),
        other => return internal_err!("string to number cast does not support {other}"),
    };
    Ok(result)
}

/// Parses a string, giving NULL for a string that is not a number, or an error in ANSI mode.
fn parse_or_raise<T>(
    value: Option<&str>,
    parse: fn(&str) -> Option<T>,
    ansi: bool,
    target: &str,
) -> Result<Option<T>> {
    let Some(value) = value else {
        return Ok(None);
    };
    match parse(value) {
        Some(number) => Ok(Some(number)),
        None if ansi => exec_err!(
            "[CAST_INVALID_INPUT] The value '{value}' of the type \"STRING\" cannot be cast to \"{target}\" because it is malformed. Correct the value as per the syntax, or change its target type. Use `try_cast` to tolerate malformed input and return NULL instead."
        ),
        None => Ok(None),
    }
}

/// Spark's non-ANSI string to DOUBLE cast, which is Java's `Double.parseDouble` followed by the
/// special values `inf`, `infinity` and `nan` in any case. Hexadecimal input gives `None`.
pub fn parse_spark_string_to_f64(value: &str) -> Option<f64> {
    match java_decimal_float_text(value) {
        Some(text) => text.parse().ok(),
        None => special_float_literal(value),
    }
}

/// Spark's non-ANSI string to FLOAT cast, which is Java's `Float.parseFloat` followed by the
/// special values `inf`, `infinity` and `nan` in any case. Hexadecimal input gives `None`.
pub fn parse_spark_string_to_f32(value: &str) -> Option<f32> {
    match java_decimal_float_text(value) {
        Some(text) => text.parse().ok(),
        None => special_float_literal(value).map(|v| v as f32),
    }
}

/// The text that Java's floating-point parser accepts, trimmed and without a `d`, `D`, `f` or
/// `F` suffix, in a form that Rust's parser reads to the same value: an optionally signed `NaN` or
/// `Infinity`, or an optionally signed decimal number with an optional exponent.
fn java_decimal_float_text(value: &str) -> Option<&str> {
    let text = value.trim_matches(|c: char| c <= ' ');
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    if unsigned == "Infinity" {
        return Some(text);
    }
    if unsigned == "NaN" {
        return Some("NaN");
    }
    let text = text.strip_suffix(['d', 'D', 'f', 'F']).unwrap_or(text);
    let bytes = text.strip_prefix(['+', '-']).unwrap_or(text).as_bytes();
    let mut i = 0;
    let integer_digits = count_digits(&bytes[i..]);
    i += integer_digits;
    let mut fraction_digits = 0;
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        fraction_digits = count_digits(&bytes[i..]);
        i += fraction_digits;
    }
    if integer_digits == 0 && fraction_digits == 0 {
        return None;
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exponent_digits = count_digits(&bytes[i..]);
        if exponent_digits == 0 {
            return None;
        }
        i += exponent_digits;
    }
    (i == bytes.len()).then_some(text)
}

fn count_digits(bytes: &[u8]) -> usize {
    bytes.iter().take_while(|b| b.is_ascii_digit()).count()
}

fn special_float_literal(value: &str) -> Option<f64> {
    match value
        .trim_matches(|c: char| c <= ' ')
        .to_ascii_lowercase()
        .as_str()
    {
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_spark_string_to_f64() {
        let cases = [
            ("12", Some(12.0)),
            (" 7 ", Some(7.0)),
            ("\t3\n", Some(3.0)),
            ("1e3", Some(1000.0)),
            ("1E-2", Some(0.01)),
            ("+5", Some(5.0)),
            ("5.", Some(5.0)),
            (".5", Some(0.5)),
            ("-0", Some(-0.0)),
            ("1d", Some(1.0)),
            ("1F", Some(1.0)),
            ("1e400", Some(f64::INFINITY)),
            ("Infinity", Some(f64::INFINITY)),
            ("-Infinity", Some(f64::NEG_INFINITY)),
            ("inf", Some(f64::INFINITY)),
            ("-INF", Some(f64::NEG_INFINITY)),
            ("abc", None),
            ("", None),
            (".", None),
            ("1,000", None),
            ("0x1F", None),
            ("1e", None),
            ("1 2", None),
            ("infinityd", None),
            ("--1", None),
        ];
        for (input, expected) in cases {
            assert_eq!(
                parse_spark_string_to_f64(input),
                expected,
                "input: {input:?}"
            );
        }
        assert!(parse_spark_string_to_f64("NaN").is_some_and(f64::is_nan));
        assert!(parse_spark_string_to_f64(" nan ").is_some_and(f64::is_nan));
        assert!(parse_spark_string_to_f64("-NaN").is_some_and(f64::is_nan));
    }

    #[test]
    fn test_parse_spark_string_to_f32() {
        assert_eq!(parse_spark_string_to_f32("1.9"), Some(1.9_f32));
        assert_eq!(parse_spark_string_to_f32("abc"), None);
        assert_eq!(parse_spark_string_to_f32("-inf"), Some(f32::NEG_INFINITY));
    }

    #[test]
    fn test_ansi_cast_strings_to_doubles_raises_for_malformed_input() -> Result<()> {
        let input: ArrayRef = Arc::new(datafusion::arrow::array::StringArray::from(vec![
            Some(" 1d "),
            Some("2F"),
            Some("-inf"),
            None,
        ]));
        let output = cast_strings(&[input], &DataType::Float64, true)?;
        let expected: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(1.0),
            Some(2.0),
            Some(f64::NEG_INFINITY),
            None,
        ]));
        assert_eq!(&output, &expected);
        let malformed: ArrayRef =
            Arc::new(datafusion::arrow::array::StringArray::from(vec![Some(
                "1x",
            )]));
        let error = cast_strings(&[Arc::clone(&malformed)], &DataType::Float32, true)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(
            error.contains("[CAST_INVALID_INPUT] The value '1x' of the type \"STRING\" cannot be cast to \"FLOAT\""),
            "{error}"
        );
        let output = cast_strings(&[malformed], &DataType::Float32, false)?;
        assert_eq!(output.null_count(), 1);
        Ok(())
    }

    #[test]
    fn test_ansi_cast_names_round_trip() {
        for target in [DataType::Float32, DataType::Float64] {
            let udf = CastStringToNumber::try_new_ansi(&target);
            let decoded = udf
                .as_ref()
                .and_then(|udf| CastStringToNumber::from_name(udf.name()));
            assert_eq!(decoded, udf);
        }
        assert_eq!(CastStringToNumber::try_new_ansi(&DataType::Int64), None);
    }

    #[test]
    fn test_cast_strings_to_integers() -> Result<()> {
        let input: ArrayRef = Arc::new(datafusion::arrow::array::StringArray::from(vec![
            Some("12"),
            Some("300"),
            Some("abc"),
            Some(" -7.9 "),
            None,
        ]));
        let output = cast_strings(&[Arc::clone(&input)], &DataType::Int8, false)?;
        let expected: ArrayRef =
            Arc::new(Int8Array::from(vec![Some(12), None, None, Some(-7), None]));
        assert_eq!(&output, &expected);
        let output = cast_strings(&[input], &DataType::Int64, false)?;
        let expected: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(12),
            Some(300),
            None,
            Some(-7),
            None,
        ]));
        assert_eq!(&output, &expected);
        Ok(())
    }
}
