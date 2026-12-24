// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, Float64Array};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Float64Type, Int32Type};
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use sail_common_datafusion::display::spark_f64_to_string;

/// Spark's `round` of a DOUBLE: the decimal of `Double.toString` rounded half up at the scale,
/// then read back as a DOUBLE. `round(1.005D, 2)` is `1.01`, although the nearest double to
/// `1.005` is slightly below it.
///
/// [`RoundDouble::keeping_zero_sign`] gives a zero result the sign of the value, as Java's
/// formatter writes `-0.0` for `%.1f` of `-0.04`, where `round` gives `0.0`.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RoundDouble {
    signature: Signature,
    keep_zero_sign: bool,
}

impl Default for RoundDouble {
    fn default() -> Self {
        Self::new()
    }
}

impl RoundDouble {
    pub const NAME: &'static str = "spark_round_double";
    pub const NAME_KEEPING_ZERO_SIGN: &'static str = "spark_format_round_double";

    pub fn new() -> Self {
        Self {
            signature: Signature::exact(
                vec![DataType::Float64, DataType::Int32],
                Volatility::Immutable,
            ),
            keep_zero_sign: false,
        }
    }

    pub fn keeping_zero_sign() -> Self {
        Self {
            keep_zero_sign: true,
            ..Self::new()
        }
    }

    fn evaluate(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [values, scales] = args else {
            return exec_err!("{} requires 2 arguments, got {}", Self::NAME, args.len());
        };
        let values = values.as_primitive::<Float64Type>();
        let scales = scales.as_primitive::<Int32Type>();
        let output: Float64Array = values
            .iter()
            .zip(scales.iter())
            .map(|(value, scale)| {
                let value = value?;
                let rounded = spark_round_f64(value, scale?, false);
                if self.keep_zero_sign && rounded == 0.0 {
                    Some(rounded.copysign(value))
                } else {
                    Some(rounded)
                }
            })
            .collect();
        Ok(Arc::new(output))
    }
}

impl ScalarUDFImpl for RoundDouble {
    fn name(&self) -> &str {
        if self.keep_zero_sign {
            Self::NAME_KEEPING_ZERO_SIGN
        } else {
            Self::NAME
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
        Ok(Arc::new(Field::new(self.name(), DataType::Float64, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if let [_, ColumnarValue::Scalar(scale)] = args.args.as_slice()
            && !matches!(scale, ScalarValue::Int32(_))
        {
            return internal_err!("{}: the scale must be an INT", Self::NAME);
        }
        make_scalar_function(|args| self.evaluate(args), vec![])(&args.args)
    }
}

/// Rounds the decimal that `Double.toString` gives for `value` at `scale` decimal places, half up
/// or half to even, and returns the nearest double to the result. NaN and infinity are kept.
pub fn spark_round_f64(value: f64, scale: i32, half_even: bool) -> f64 {
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        // A decimal zero has no sign.
        return 0.0;
    }
    round_away_from_ties(value, scale).unwrap_or_else(|| round_java_digits(value, scale, half_even))
}

/// Rounds the decimal digits of `Double.toString` for a finite nonzero `value`.
fn round_java_digits(value: f64, scale: i32, half_even: bool) -> f64 {
    let text = spark_f64_to_string(value);
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.as_str()),
    };
    let (mantissa, exponent) = match text.split_once('E') {
        Some((mantissa, exponent)) => match exponent.parse::<i32>() {
            Ok(exponent) => (mantissa, exponent),
            Err(_) => return value,
        },
        None => (text, 0),
    };
    // `Double.toString` gives at most 17 significant digits.
    let (mut digits, mut fraction_digits, mut point) = (0_u128, 0_i32, false);
    for byte in mantissa.bytes() {
        if byte == b'.' {
            point = true;
        } else {
            digits = digits * 10 + u128::from(byte - b'0');
            fraction_digits += i32::from(point);
        }
    }
    // The value is `digits * 10^(exponent - fraction_digits)`.
    let dropped = -(exponent - fraction_digits + scale);
    if dropped <= 0 {
        return value;
    }
    let Some(divisor) = 10_u128.checked_pow(dropped.unsigned_abs()) else {
        return 0.0;
    };
    let (quotient, remainder) = (digits / divisor, digits % divisor);
    let half = divisor / 2;
    let round_up = if half_even {
        remainder > half || (remainder == half && quotient % 2 == 1)
    } else {
        remainder >= half
    };
    let quotient = quotient + u128::from(round_up);
    if quotient == 0 {
        // A decimal zero has no sign.
        return 0.0;
    }
    let sign = if negative { "-" } else { "" };
    format!("{sign}{quotient}e{}", -scale)
        .parse::<f64>()
        .unwrap_or(value)
}

/// Rounds `value` at `scale` decimal places when `value * 10^scale` is not near a tie.
///
/// `Double.toString` gives a decimal within half an ulp of `value`, so it rounds as the exact
/// binary value does unless a tie lies within that half ulp. Away from ties the result is the
/// nearest integer to the exact `value * 10^scale`, divided by `10^scale`, which is correctly
/// rounded because both operands are exact doubles. Returns `None` near a tie, and outside the
/// ranges where these operations are exact.
fn round_away_from_ties(value: f64, scale: i32) -> Option<f64> {
    const POWERS_OF_TEN: [f64; 16] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    let factor = *POWERS_OF_TEN.get(usize::try_from(scale).ok()?)?;
    let magnitude = value.abs();
    if !magnitude.is_normal() {
        return None;
    }
    let product = magnitude * factor;
    // Bounds the integer part well inside the 53-bit significand.
    if product >= (1u64 << 50) as f64 {
        return None;
    }
    // `product + error` is the exact `magnitude * factor`.
    let error = magnitude.mul_add(factor, -product);
    let integer = product.floor();
    let fraction = (product - integer) + error;
    let ulp = f64::from_bits(magnitude.to_bits() + 1) - magnitude;
    // `Double.toString` moves the value by at most half an ulp, and computing `fraction` adds an
    // error below `f64::EPSILON`. The margin is twice their sum, in units of the last kept digit.
    let margin = 2.0 * ulp * factor + f64::EPSILON;
    if (fraction - 0.5).abs() <= margin || margin >= 0.25 {
        return None;
    }
    let rounded = if fraction > 0.5 {
        integer + 1.0
    } else {
        integer
    };
    if rounded == 0.0 {
        // A decimal zero has no sign.
        return Some(0.0);
    }
    Some((rounded / factor).copysign(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Doubles a few ulps either side of each tie `(n + 0.5) / 10^scale`, the
    /// region where the fast path must hand over to the digit path.
    #[test]
    fn fast_path_matches_java_digits_next_to_ties() {
        let mut answered = 0;
        for scale in 0..6 {
            let factor = 10f64.powi(scale);
            for n in [0_i64, 1, 2, 7, 12, 99, 267, 1_004, 123_456, 9_999_999] {
                let tie = (n as f64 + 0.5) / factor;
                for sign in [1.0, -1.0] {
                    let tie = tie * sign;
                    let bits = tie.to_bits();
                    for step in 1..=16_u64 {
                        for value in [f64::from_bits(bits + step), f64::from_bits(bits - step)] {
                            for half_even in [false, true] {
                                if let Some(fast) = round_away_from_ties(value, scale) {
                                    assert_eq!(
                                        fast.to_bits(),
                                        round_java_digits(value, scale, half_even).to_bits(),
                                        "round({value:?}, {scale}), half_even = {half_even}"
                                    );
                                    answered += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(answered > 0);
    }

    #[test]
    fn fast_path_matches_rounding_java_digits() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0;
        for i in 0..100_000_u64 {
            let r = next();
            let value = match i % 4 {
                // Values with a few decimal places, including exact ties such as 2.675.
                0 => (r % 1_000_000) as f64 / 1000.0,
                1 => ((r % 37) as f64 / 100.0) * ((r >> 8) % 9 + 1) as f64,
                2 => (r % 100_000) as f64 / 7.0,
                _ => f64::from_bits(0x3e00_0000_0000_0000 + (r % 0x0a00_0000_0000_0000)),
            };
            let value = if r & 1 == 1 { -value } else { value };
            for scale in 0..6 {
                if let Some(fast) = round_away_from_ties(value, scale) {
                    for half_even in [false, true] {
                        assert_eq!(
                            fast.to_bits(),
                            round_java_digits(value, scale, half_even).to_bits(),
                            "round({value:?}, {scale}), half_even = {half_even}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 500_000, "{checked}");
    }

    #[test]
    fn test_round_half_up_matches_spark() {
        assert_eq!(spark_round_f64(1.005, 2, false), 1.01);
        assert_eq!(spark_round_f64(2.675, 2, false), 2.68);
        assert_eq!(spark_round_f64(0.125, 2, false), 0.13);
        assert_eq!(spark_round_f64(-2.5, 0, false), -3.0);
        assert_eq!(spark_round_f64(2.5, 0, false), 3.0);
        assert_eq!(spark_round_f64(1e20, -19, false), 1e20);
        assert_eq!(spark_round_f64(1234.5, -2, false), 1200.0);
        assert_eq!(spark_round_f64(1.5, 3, false), 1.5);
        assert_eq!(
            spark_round_f64(-0.001, 2, false).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(spark_round_f64(1e-300, 2, false), 0.0);
        assert!(spark_round_f64(f64::NAN, 2, false).is_nan());
        assert!(spark_round_f64(-0.0, 2, false).is_sign_positive());
        assert!(spark_round_f64(-0.001, 2, false).is_sign_positive());
        assert_eq!(spark_round_f64(f64::INFINITY, 2, false), f64::INFINITY);
        assert_eq!(
            spark_round_f64(123_456_789.123_456_79, 4, false),
            123456789.1235
        );
    }

    #[test]
    fn test_round_half_even_matches_spark() {
        assert_eq!(spark_round_f64(2.5, 0, true), 2.0);
        assert_eq!(spark_round_f64(3.5, 0, true), 4.0);
        assert_eq!(spark_round_f64(0.125, 2, true), 0.12);
        assert_eq!(spark_round_f64(1.005, 2, true), 1.0);
        assert_eq!(spark_round_f64(-2.5, 0, true), -2.0);
    }
}
