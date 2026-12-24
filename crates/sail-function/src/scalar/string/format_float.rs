// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Float64Type};
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use sail_common_datafusion::java_float::f64_decimal_digits;

/// Writes a DOUBLE as one `%e`, `%E`, `%f`, `%g` or `%G` conversion of Java's `Formatter`, whose
/// flags, width, precision and conversion are given as a string such as `-+12.3e`. A NULL value
/// is written as `null`, cut to the precision and padded to the width, as Java writes it.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct FormatFloatConversion {
    signature: Signature,
}

impl Default for FormatFloatConversion {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatFloatConversion {
    pub const NAME: &'static str = "spark_format_float_conversion";

    pub fn new() -> Self {
        Self {
            signature: Signature::exact(
                vec![DataType::Float64, DataType::Utf8],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for FormatFloatConversion {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("`return_type` should not be called, call `return_field_from_args` instead")
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, false)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [value, ColumnarValue::Scalar(ScalarValue::Utf8(Some(spec)))] = args.args.as_slice()
        else {
            return exec_err!("{} requires a DOUBLE and a literal conversion", Self::NAME);
        };
        let Some(conversion) = FloatConversion::parse(spec) else {
            return exec_err!("{}: invalid conversion '{spec}'", Self::NAME);
        };
        match value {
            ColumnarValue::Scalar(ScalarValue::Float64(value)) => Ok(ColumnarValue::Scalar(
                ScalarValue::Utf8(Some(conversion.format(*value))),
            )),
            ColumnarValue::Array(array) => {
                let output: StringArray = array
                    .as_primitive::<Float64Type>()
                    .iter()
                    .map(|value| Some(conversion.format(value)))
                    .collect();
                Ok(ColumnarValue::Array(Arc::new(output) as ArrayRef))
            }
            other => exec_err!(
                "{} requires a DOUBLE, got {}",
                Self::NAME,
                other.data_type()
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatForm {
    Scientific,
    Decimal,
    General,
}

/// A floating-point conversion of Java's `Formatter`, for the `Locale.US` formatter of Spark's
/// `format_string`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatConversion {
    left_justify: bool,
    alternate: bool,
    plus: bool,
    leading_space: bool,
    zero_pad: bool,
    group: bool,
    parentheses: bool,
    width: Option<usize>,
    precision: Option<usize>,
    form: FloatForm,
    upper: bool,
}

impl FloatConversion {
    /// Parses flags, width, precision and conversion, such as `-+12.3e`. Returns `None` for a
    /// conversion that Java's formatter rejects, such as `%,e`, `%#g` or `%-e` without a width.
    pub fn parse(spec: &str) -> Option<Self> {
        let bytes = spec.as_bytes();
        let mut conversion = Self {
            left_justify: false,
            alternate: false,
            plus: false,
            leading_space: false,
            zero_pad: false,
            group: false,
            parentheses: false,
            width: None,
            precision: None,
            form: FloatForm::Decimal,
            upper: false,
        };
        let mut i = 0;
        while let Some(&b) = bytes.get(i) {
            let flag = match b {
                b'-' => &mut conversion.left_justify,
                b'#' => &mut conversion.alternate,
                b'+' => &mut conversion.plus,
                b' ' => &mut conversion.leading_space,
                b'0' => &mut conversion.zero_pad,
                b',' => &mut conversion.group,
                b'(' => &mut conversion.parentheses,
                _ => break,
            };
            if *flag {
                return None;
            }
            *flag = true;
            i += 1;
        }
        let digits = |i: usize| bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count();
        let n = digits(i);
        if n > 0 {
            conversion.width = Some(parse_count(&spec[i..i + n])?);
            i += n;
        }
        if bytes.get(i) == Some(&b'.') {
            let n = digits(i + 1);
            if n == 0 {
                return None;
            }
            conversion.precision = Some(parse_count(&spec[i + 1..i + 1 + n])?);
            i += n + 1;
        }
        (conversion.form, conversion.upper) = match &bytes[i..] {
            [b'e'] => (FloatForm::Scientific, false),
            [b'E'] => (FloatForm::Scientific, true),
            [b'f'] => (FloatForm::Decimal, false),
            [b'g'] => (FloatForm::General, false),
            [b'G'] => (FloatForm::General, true),
            _ => return None,
        };
        let invalid = (conversion.width.is_none()
            && (conversion.left_justify || conversion.zero_pad))
            || (conversion.plus && conversion.leading_space)
            || (conversion.left_justify && conversion.zero_pad)
            || (conversion.form == FloatForm::Scientific && conversion.group)
            || (conversion.form == FloatForm::General && conversion.alternate);
        (!invalid).then_some(conversion)
    }

    /// Writes `value` as Java's `Formatter` writes a `Double` for this conversion.
    pub fn format(&self, value: Option<f64>) -> String {
        let Some(value) = value else {
            let mut text = "null".to_string();
            if let Some(precision) = self.precision {
                text.truncate(precision);
            }
            if self.upper {
                text.make_ascii_uppercase();
            }
            return self.justify(text);
        };
        let mut text = String::new();
        if value.is_nan() {
            text.push_str(if self.upper { "NAN" } else { "NaN" });
        } else {
            // Java takes `-0.0` as negative.
            let negative = value.is_sign_negative();
            if negative {
                text.push(if self.parentheses { '(' } else { '-' });
            } else if self.plus {
                text.push('+');
            } else if self.leading_space {
                text.push(' ');
            }
            let magnitude = value.abs();
            match f64_decimal_digits(magnitude) {
                Some((digits, exponent)) => {
                    self.write_magnitude(&mut text, magnitude, digits, exponent, negative)
                }
                None => text.push_str(if self.upper { "INFINITY" } else { "Infinity" }),
            }
            if negative && self.parentheses {
                text.push(')');
            }
        }
        self.justify(text)
    }

    fn write_magnitude(
        &self,
        text: &mut String,
        magnitude: f64,
        mut digits: Vec<u8>,
        exponent: i32,
        negative: bool,
    ) {
        let exponent_char = if self.upper { 'E' } else { 'e' };
        match self.form {
            FloatForm::Scientific => {
                let precision = self.precision.unwrap_or(6);
                let exponent = round_digits(&mut digits, exponent, precision as i64 + 1);
                let mut mantissa = scientific_mantissa(&digits, precision);
                add_zeros(&mut mantissa, precision);
                if self.alternate && precision == 0 {
                    mantissa.push('.');
                }
                let exponent = if magnitude == 0.0 {
                    "+00".to_string()
                } else {
                    scientific_exponent(exponent)
                };
                let width = self.magnitude_width(exponent.len() + 1, negative);
                self.write_digits(text, &mantissa, width);
                text.push(exponent_char);
                text.push_str(&exponent);
            }
            FloatForm::Decimal => {
                let precision = self.precision.unwrap_or(6);
                let exponent =
                    round_digits(&mut digits, exponent, exponent as i64 + precision as i64);
                let mut mantissa = decimal_mantissa(&digits, exponent, precision as i64);
                add_zeros(&mut mantissa, precision);
                if self.alternate && precision == 0 {
                    mantissa.push('.');
                }
                let width = self.magnitude_width(0, negative);
                self.write_digits(text, &mantissa, width);
            }
            FloatForm::General => {
                // The precision is the number of significant digits.
                let significant = match self.precision {
                    None => 6,
                    Some(0) => 1,
                    Some(p) => p,
                };
                let (mut mantissa, fraction_digits, exponent) = if magnitude == 0.0 {
                    ("0".to_string(), significant - 1, None)
                } else {
                    let exponent = round_digits(&mut digits, exponent, significant as i64);
                    let scientific =
                        exponent - 1 < -4 || (exponent - 1) as i64 >= significant as i64;
                    if scientific {
                        let mantissa = scientific_mantissa(&digits, significant - 1);
                        (
                            mantissa,
                            significant - 1,
                            Some(scientific_exponent(exponent)),
                        )
                    } else {
                        // `exponent` is at most `significant` here.
                        let fraction_digits = (significant as i64 - exponent as i64) as usize;
                        let mantissa = decimal_mantissa(&digits, exponent, fraction_digits as i64);
                        (mantissa, fraction_digits, None)
                    }
                };
                add_zeros(&mut mantissa, fraction_digits);
                let width =
                    self.magnitude_width(exponent.as_ref().map_or(0, |e| e.len() + 1), negative);
                self.write_digits(text, &mantissa, width);
                if let Some(exponent) = exponent {
                    text.push(exponent_char);
                    text.push_str(&exponent);
                }
            }
        }
    }

    /// The width that zero padding of the digits fills, leaving room for an exponent of
    /// `suffix` characters and for the closing parenthesis of a negative value.
    fn magnitude_width(&self, suffix: usize, negative: bool) -> Option<usize> {
        let parenthesis = usize::from(negative && self.parentheses);
        self.width
            .map(|width| width.saturating_sub(suffix + parenthesis))
    }

    /// Appends the digits with grouping separators, then pads `text` with zeros after the sign
    /// up to `width` when the zero flag is set.
    fn write_digits(&self, text: &mut String, mantissa: &str, width: Option<usize>) {
        let begin = text.len();
        let dot = mantissa.find('.').unwrap_or(mantissa.len());
        for (j, c) in mantissa.char_indices() {
            text.push(c);
            if self.group && j + 1 < dot && (dot - j) % 3 == 1 {
                text.push(',');
            }
        }
        if let Some(width) = width
            && self.zero_pad
            && text.len() < width
        {
            text.insert_str(begin, &"0".repeat(width - text.len()));
        }
    }

    fn justify(&self, text: String) -> String {
        match self.width {
            Some(width) if text.len() < width => {
                let padding = " ".repeat(width - text.len());
                if self.left_justify {
                    text + &padding
                } else {
                    padding + &text
                }
            }
            _ => text,
        }
    }
}

fn parse_count(text: &str) -> Option<usize> {
    text.parse::<i32>().ok().map(|n| n as usize)
}

/// Rounds the digits half up to `count` significant digits, as Java's
/// `FormattedFloatingDecimal.applyPrecision` does, and returns the exponent, which grows by one
/// when the rounding carries out of the first digit. A negative count leaves the digits as they
/// are, and a count of zero rounds to a single digit 0 or 1.
fn round_digits(digits: &mut [u8], exponent: i32, count: i64) -> i32 {
    if count < 0 || count >= digits.len() as i64 {
        return exponent;
    }
    let count = count as usize;
    if count == 0 {
        if digits[0] >= 5 {
            digits[0] = 1;
            digits[1..].fill(0);
            return exponent + 1;
        }
        digits.fill(0);
        return exponent;
    }
    if digits[count] < 5 {
        digits[count..].fill(0);
        return exponent;
    }
    let mut i = count - 1;
    while digits[i] == 9 && i > 0 {
        i -= 1;
    }
    if digits[i] == 9 {
        digits[0] = 1;
        digits[1..].fill(0);
        return exponent + 1;
    }
    digits[i] += 1;
    digits[i + 1..].fill(0);
    exponent
}

fn digit(d: u8) -> char {
    char::from(b'0' + d)
}

/// The first digit, then up to `precision` more after a point.
fn scientific_mantissa(digits: &[u8], precision: usize) -> String {
    let fraction = (digits.len() - 1).min(precision);
    let mut mantissa = String::with_capacity(fraction + 2);
    mantissa.push(digit(digits[0]));
    if fraction > 0 {
        mantissa.push('.');
        mantissa.extend(digits[1..=fraction].iter().map(|&d| digit(d)));
    }
    mantissa
}

/// The exponent of a scientific form, with a sign and at least two digits, for digits read as
/// `0.d1d2...` times `10^exponent`.
fn scientific_exponent(exponent: i32) -> String {
    let (sign, value) = if exponent <= 0 {
        ('-', 1 - exponent)
    } else {
        ('+', exponent - 1)
    };
    format!("{sign}{value:02}")
}

/// The digits in plain notation with at most `precision` digits after the point, as Java's
/// `FormattedFloatingDecimal.fillDecimal` writes them.
fn decimal_mantissa(digits: &[u8], exponent: i32, precision: i64) -> String {
    let count = digits.len() as i64;
    let exponent = exponent as i64;
    let mut mantissa = String::new();
    if exponent > 0 {
        let integer = exponent as usize;
        if count < exponent {
            mantissa.extend(digits.iter().map(|&d| digit(d)));
            mantissa.extend(std::iter::repeat_n('0', integer - digits.len()));
        } else {
            mantissa.extend(digits[..integer].iter().map(|&d| digit(d)));
            let fraction = (count - exponent).min(precision);
            if fraction > 0 {
                mantissa.push('.');
                let end = integer + fraction as usize;
                mantissa.extend(digits[integer..end].iter().map(|&d| digit(d)));
            }
        }
    } else {
        let zeros = (-exponent).min(precision).max(0) as usize;
        let significant = count.min(precision + exponent).max(0) as usize;
        if zeros > 0 || significant > 0 {
            mantissa.push_str("0.");
            mantissa.extend(std::iter::repeat_n('0', zeros));
            mantissa.extend(digits[..significant].iter().map(|&d| digit(d)));
        } else {
            mantissa.push('0');
        }
    }
    mantissa
}

/// Pads the digits after the point with zeros up to `precision`, adding the point if needed.
fn add_zeros(mantissa: &mut String, precision: usize) {
    let (fraction, has_point) = match mantissa.find('.') {
        Some(dot) => (mantissa.len() - dot - 1, true),
        None => (0, false),
    };
    if fraction >= precision {
        return;
    }
    if !has_point {
        mantissa.push('.');
    }
    mantissa.extend(std::iter::repeat_n('0', precision - fraction));
}

#[cfg(test)]
#[expect(clippy::panic)]
mod tests {
    use super::*;

    fn format(spec: &str, value: Option<f64>) -> String {
        FloatConversion::parse(spec)
            .unwrap_or_else(|| panic!("invalid conversion {spec}"))
            .format(value)
    }

    #[test]
    fn test_scientific() {
        assert_eq!(format("e", Some(0.0)), "0.000000e+00");
        assert_eq!(format("e", Some(-0.0)), "-0.000000e+00");
        assert_eq!(format(".0e", Some(0.0)), "0e+00");
        assert_eq!(format("e", Some(1234.5)), "1.234500e+03");
        assert_eq!(format(".2e", Some(1234.5)), "1.23e+03");
        assert_eq!(format(".1e", Some(0.125)), "1.3e-01");
        assert_eq!(format(".2E", Some(9.995)), "1.00E+01");
        assert_eq!(format("e", Some(1e-300)), "1.000000e-300");
        assert_eq!(format("+12.2e", Some(1.5)), "   +1.50e+00");
        assert_eq!(format("012.2e", Some(-1.5)), "-0001.50e+00");
        assert_eq!(format("(12.2e", Some(-1.5)), "  (1.50e+00)");
        assert_eq!(format("#.0e", Some(3.0)), "3.e+00");
    }

    #[test]
    fn test_decimal() {
        assert_eq!(format(".1f", Some(-0.04)), "-0.0");
        assert_eq!(format(".2f", Some(1.005)), "1.01");
        assert_eq!(format(".0f", Some(0.5)), "1");
        assert_eq!(format(".0f", Some(9.5)), "10");
        assert_eq!(format(".1f", Some(0.006)), "0.0");
        assert_eq!(format("f", Some(1e10)), "10000000000.000000");
        assert_eq!(format(",.2f", Some(1234567.891)), "1,234,567.89");
        assert_eq!(format("08.2f", Some(-0.0)), "-0000.00");
        assert_eq!(format("(10.1f", Some(-2.25)), "     (2.3)");
        assert_eq!(format("-8.1f", Some(2.0)), "2.0     ");
    }

    #[test]
    fn test_general() {
        assert_eq!(format("g", Some(1.0)), "1.00000");
        assert_eq!(format("g", Some(0.0)), "0.00000");
        assert_eq!(format("g", Some(-0.0)), "-0.00000");
        assert_eq!(format(".0g", Some(0.0)), "0");
        assert_eq!(format("g", Some(123456789.0)), "1.23457e+08");
        assert_eq!(format("g", Some(0.0001)), "0.000100000");
        assert_eq!(format("g", Some(0.00001)), "1.00000e-05");
        assert_eq!(format(".2g", Some(0.000099999)), "0.00010");
        assert_eq!(format("G", Some(1e-10)), "1.00000E-10");
        assert_eq!(format(",g", Some(12345.6)), "12,345.6");
    }

    #[test]
    fn test_special_values() {
        assert_eq!(format("e", Some(f64::NAN)), "NaN");
        assert_eq!(format("+08.2E", Some(f64::NAN)), "     NAN");
        assert_eq!(format("+f", Some(f64::INFINITY)), "+Infinity");
        assert_eq!(format("(012f", Some(f64::NEG_INFINITY)), "  (Infinity)");
        assert_eq!(format(".2e", None), "nu");
        assert_eq!(format("-6G", None), "NULL  ");
    }

    #[test]
    fn test_invalid_conversions() {
        for spec in [
            "-e", "0f", "+ f", "-08f", ",e", "#g", "++f", ".f", "F", "d", "e1",
        ] {
            assert!(FloatConversion::parse(spec).is_none(), "{spec}");
        }
    }
}
