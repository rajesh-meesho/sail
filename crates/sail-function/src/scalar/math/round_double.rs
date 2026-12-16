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
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RoundDouble {
    signature: Signature,
}

impl Default for RoundDouble {
    fn default() -> Self {
        Self::new()
    }
}

impl RoundDouble {
    pub const NAME: &'static str = "spark_round_double";

    pub fn new() -> Self {
        Self {
            signature: Signature::exact(
                vec![DataType::Float64, DataType::Int32],
                Volatility::Immutable,
            ),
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
            .map(|(value, scale)| Some(spark_round_f64(value?, scale?, false)))
            .collect();
        Ok(Arc::new(output))
    }
}

impl ScalarUDFImpl for RoundDouble {
    fn name(&self) -> &str {
        Self::NAME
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

#[cfg(test)]
mod tests {
    use super::*;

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
