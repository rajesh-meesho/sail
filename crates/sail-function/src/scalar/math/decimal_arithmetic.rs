// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanBufferBuilder, PrimitiveArray};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::datatypes::{DataType, Decimal128Type, DecimalType, Field, FieldRef, i256};
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;

use crate::error::{invalid_arg_count_exec_err, unsupported_data_types_exec_err};

const MAX_PRECISION: i32 = 38;
const MINIMUM_ADJUSTED_SCALE: i32 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecimalOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
}

impl DecimalOperator {
    pub fn name(&self) -> &'static str {
        match self {
            DecimalOperator::Add => "spark_decimal_add",
            DecimalOperator::Subtract => "spark_decimal_subtract",
            DecimalOperator::Multiply => "spark_decimal_multiply",
            DecimalOperator::Divide => "spark_decimal_divide",
        }
    }

    /// The result type of the operation on `DECIMAL(p1, s1)` and `DECIMAL(p2, s2)`, following
    /// Spark's `resultDecimalType` with `spark.sql.decimalOperations.allowPrecisionLoss` enabled.
    pub fn result_type(&self, p1: u8, s1: i8, p2: u8, s2: i8) -> (u8, i8) {
        let (p1, s1, p2, s2) = (i32::from(p1), i32::from(s1), i32::from(p2), i32::from(s2));
        let (precision, scale) = match self {
            DecimalOperator::Add | DecimalOperator::Subtract => {
                let scale = s1.max(s2);
                ((p1 - s1).max(p2 - s2) + scale + 1, scale)
            }
            DecimalOperator::Multiply => (p1 + p2 + 1, s1 + s2),
            DecimalOperator::Divide => {
                let scale = MINIMUM_ADJUSTED_SCALE.max(s1 + p2 + 1);
                (p1 - s1 + s2 + scale, scale)
            }
        };
        adjust_precision_scale(precision, scale)
    }
}

/// Spark's `DecimalType.adjustPrecisionScale`: a type wider than 38 digits keeps its integral
/// digits and gives up scale, but keeps at least 6 digits of scale where it had them.
fn adjust_precision_scale(precision: i32, scale: i32) -> (u8, i8) {
    let (precision, scale) = if precision <= MAX_PRECISION {
        (precision, scale)
    } else {
        let integral_digits = precision - scale;
        let minimum_scale = scale.min(MINIMUM_ADJUSTED_SCALE);
        (
            MAX_PRECISION,
            (MAX_PRECISION - integral_digits).max(minimum_scale),
        )
    };
    // Both values are within 0..=38 here for operands with a scale in 0..=38.
    (precision as u8, scale as i8)
}

/// Decimal `+`, `-`, `*` and `/` the way Spark computes them.
///
/// The exact result is rounded half up to the scale of the result type given by
/// [`DecimalOperator::result_type`]. A result that does not fit the result type is NULL, or an
/// error when `fail_on_overflow` is set (ANSI mode). Division by zero is NULL, or an error when
/// `fail_on_overflow` is set.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DecimalArithmetic {
    signature: Signature,
    operator: DecimalOperator,
    precision: u8,
    scale: i8,
    fail_on_overflow: bool,
}

impl DecimalArithmetic {
    pub fn new(
        operator: DecimalOperator,
        precision: u8,
        scale: i8,
        fail_on_overflow: bool,
    ) -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
            operator,
            precision,
            scale,
            fail_on_overflow,
        }
    }

    pub fn operator(&self) -> DecimalOperator {
        self.operator
    }

    pub fn precision(&self) -> u8 {
        self.precision
    }

    pub fn scale(&self) -> i8 {
        self.scale
    }

    pub fn fail_on_overflow(&self) -> bool {
        self.fail_on_overflow
    }

    fn evaluate(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [left, right] = args else {
            return Err(invalid_arg_count_exec_err(self.name(), (2, 2), args.len()));
        };
        let (s1, s2) = match (left.data_type(), right.data_type()) {
            (DataType::Decimal128(_, s1), DataType::Decimal128(_, s2)) if *s1 >= 0 && *s2 >= 0 => {
                (i32::from(*s1), i32::from(*s2))
            }
            (l, r) => {
                return Err(unsupported_data_types_exec_err(
                    self.name(),
                    "DECIMAL with a non-negative scale",
                    &[l.clone(), r.clone()],
                ));
            }
        };
        let Some(&maximum) =
            Decimal128Type::MAX_FOR_EACH_PRECISION.get(usize::from(self.precision))
        else {
            return internal_err!("invalid decimal precision: {}", self.precision);
        };
        let scale = i32::from(self.scale);
        let left = left.as_primitive::<Decimal128Type>();
        let right = right.as_primitive::<Decimal128Type>();
        let overflow = Cell::new(false);
        let division_by_zero = Cell::new(false);
        // When no rounding is needed, the result is computed in `i128` and only an overflow
        // there falls back to the exact `i256` computation below.
        let fast = FastPath::new(self.operator, s1, s2, scale);
        let compute = |a: i128, b: i128| -> Option<i128> {
            if let Some(value) = fast.compute(a, b)
                && (-maximum..=maximum).contains(&value)
            {
                return Some(value);
            }
            let value = match self.operator {
                DecimalOperator::Add => add(a, s1, b, s2, scale),
                DecimalOperator::Subtract => add(a, s1, b.checked_neg()?, s2, scale),
                DecimalOperator::Multiply => multiply(a, s1, b, s2, scale),
                DecimalOperator::Divide => {
                    if b == 0 {
                        division_by_zero.set(true);
                        return None;
                    }
                    divide(a, s1, b, s2, scale)
                }
            };
            let value = value
                .and_then(|v| v.to_i128())
                .filter(|v| (-maximum..=maximum).contains(v));
            if value.is_none() {
                overflow.set(true);
            }
            value
        };
        let input_nulls = NullBuffer::union(left.nulls(), right.nulls());
        let mut values = Vec::with_capacity(left.len());
        let mut validity = BooleanBufferBuilder::new(left.len());
        for (i, (a, b)) in left.values().iter().zip(right.values().iter()).enumerate() {
            let value = if input_nulls.as_ref().is_some_and(|n| n.is_null(i)) {
                None
            } else {
                compute(*a, *b)
            };
            values.push(value.unwrap_or_default());
            validity.append(value.is_some());
        }
        let output = PrimitiveArray::<Decimal128Type>::new(
            values.into(),
            Some(NullBuffer::new(validity.finish())),
        );
        if division_by_zero.get() && self.fail_on_overflow {
            return exec_err!(
                "[DIVIDE_BY_ZERO] Division by zero. Use `try_divide` to tolerate divisor being 0 and return NULL instead. If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error."
            );
        }
        if overflow.get() && self.fail_on_overflow {
            return exec_err!(
                "[NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION] The result of the decimal operation cannot be represented as Decimal({}, {}). If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error, and return NULL instead.",
                self.precision,
                self.scale
            );
        }
        Ok(Arc::new(
            output.with_precision_and_scale(self.precision, self.scale)?,
        ))
    }
}

impl ScalarUDFImpl for DecimalArithmetic {
    fn name(&self) -> &str {
        self.operator.name()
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
        Ok(Arc::new(Field::new(
            self.name(),
            DataType::Decimal128(self.precision, self.scale),
            true,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(|args| self.evaluate(args), vec![])(&args.args)
    }
}

/// An `i128` computation of a sum, difference or product that needs no rounding: the result scale
/// is the larger operand scale for `+` and `-`, or the sum of the operand scales for `*`. A
/// quotient is computed in `i128` when the scaled operands fit, rounded as [`divide`] rounds.
#[derive(Clone, Copy)]
enum FastPath {
    Add {
        left_factor: i128,
        right_factor: i128,
    },
    Subtract {
        left_factor: i128,
        right_factor: i128,
    },
    Multiply,
    Divide {
        left_factor: i128,
        right_factor: i128,
    },
    None,
}

impl FastPath {
    fn new(operator: DecimalOperator, s1: i32, s2: i32, scale: i32) -> Self {
        let factor = |n: i32| u32::try_from(n).ok().and_then(|n| 10i128.checked_pow(n));
        match operator {
            DecimalOperator::Add | DecimalOperator::Subtract if scale == s1.max(s2) => {
                match (factor(scale - s1), factor(scale - s2)) {
                    (Some(left_factor), Some(right_factor)) => {
                        if operator == DecimalOperator::Add {
                            FastPath::Add {
                                left_factor,
                                right_factor,
                            }
                        } else {
                            FastPath::Subtract {
                                left_factor,
                                right_factor,
                            }
                        }
                    }
                    _ => FastPath::None,
                }
            }
            DecimalOperator::Multiply if scale == s1 + s2 => FastPath::Multiply,
            DecimalOperator::Divide => {
                let shift = s2 + scale - s1;
                match (factor(shift.max(0)), factor((-shift).max(0))) {
                    (Some(left_factor), Some(right_factor)) => FastPath::Divide {
                        left_factor,
                        right_factor,
                    },
                    _ => FastPath::None,
                }
            }
            _ => FastPath::None,
        }
    }

    /// Returns `None` when the `i128` computation overflows or does not apply.
    #[inline]
    fn compute(self, a: i128, b: i128) -> Option<i128> {
        match self {
            FastPath::Add {
                left_factor,
                right_factor,
            } => a
                .checked_mul(left_factor)?
                .checked_add(b.checked_mul(right_factor)?),
            FastPath::Subtract {
                left_factor,
                right_factor,
            } => a
                .checked_mul(left_factor)?
                .checked_sub(b.checked_mul(right_factor)?),
            FastPath::Multiply => a.checked_mul(b),
            FastPath::Divide {
                left_factor,
                right_factor,
            } => {
                let numerator = a.checked_mul(left_factor)?;
                let denominator = b.checked_mul(right_factor)?;
                let quotient = numerator.checked_div(denominator)?;
                let remainder = numerator.checked_rem(denominator)?.unsigned_abs();
                let denominator_abs = denominator.unsigned_abs();
                if remainder >= denominator_abs - remainder {
                    if (numerator < 0) != (denominator < 0) {
                        quotient.checked_sub(1)
                    } else {
                        quotient.checked_add(1)
                    }
                } else {
                    Some(quotient)
                }
            }
            FastPath::None => None,
        }
    }
}

/// `10^n` for `n` in `0..=76`, the range an `i256` holds.
fn pow10(n: i32) -> Option<i256> {
    u32::try_from(n)
        .ok()
        .filter(|n| *n <= 76)
        .and_then(|n| i256::from_i128(10).checked_pow(n))
}

/// Divides `numerator` by `denominator`, rounding half away from zero.
fn divide_half_up(numerator: i256, denominator: i256) -> Option<i256> {
    let (quotient, remainder) = numerator.checked_div_rem(denominator)?;
    let remainder = remainder.wrapping_abs();
    let denominator_abs = denominator.wrapping_abs();
    if remainder >= denominator_abs.wrapping_sub(remainder) {
        if numerator.is_negative() != denominator.is_negative() {
            quotient.checked_sub(i256::ONE)
        } else {
            quotient.checked_add(i256::ONE)
        }
    } else {
        Some(quotient)
    }
}

/// Changes the scale of an unscaled value, rounding half away from zero.
fn rescale(value: i256, from: i32, to: i32) -> Option<i256> {
    if to >= from {
        value.checked_mul(pow10(to - from)?)
    } else {
        divide_half_up(value, pow10(from - to)?)
    }
}

fn add(a: i128, s1: i32, b: i128, s2: i32, scale: i32) -> Option<i256> {
    let common = s1.max(s2);
    let a = rescale(i256::from_i128(a), s1, common)?;
    let b = rescale(i256::from_i128(b), s2, common)?;
    rescale(a.checked_add(b)?, common, scale)
}

fn multiply(a: i128, s1: i32, b: i128, s2: i32, scale: i32) -> Option<i256> {
    let product = i256::from_i128(a).checked_mul(i256::from_i128(b))?;
    rescale(product, s1 + s2, scale)
}

/// The unscaled quotient is `a * 10^(s2 + scale - s1) / b`. When the numerator does not fit in
/// an `i256`, the quotient exceeds 38 digits, since `|b| < 10^38`, so `None` means overflow.
fn divide(a: i128, s1: i32, b: i128, s2: i32, scale: i32) -> Option<i256> {
    let shift = s2 + scale - s1;
    let (numerator, denominator) = if shift >= 0 {
        (
            i256::from_i128(a).checked_mul(pow10(shift)?)?,
            i256::from_i128(b),
        )
    } else {
        (
            i256::from_i128(a),
            i256::from_i128(b).checked_mul(pow10(-shift)?)?,
        )
    };
    divide_half_up(numerator, denominator)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion::arrow::array::Decimal128Array;

    use super::*;

    fn decimal(values: &[Option<i128>], precision: u8, scale: i8) -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values.to_vec())
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        )
    }

    fn evaluate(
        operator: DecimalOperator,
        (left, p1, s1): (&[Option<i128>], u8, i8),
        (right, p2, s2): (&[Option<i128>], u8, i8),
        fail_on_overflow: bool,
    ) -> Result<(u8, i8, Vec<Option<i128>>)> {
        let (precision, scale) = operator.result_type(p1, s1, p2, s2);
        let udf = DecimalArithmetic::new(operator, precision, scale, fail_on_overflow);
        let output = udf.evaluate(&[decimal(left, p1, s1), decimal(right, p2, s2)])?;
        let output = output.as_primitive::<Decimal128Type>();
        Ok((precision, scale, output.iter().collect()))
    }

    #[test]
    fn test_fast_path_matches_exact_computation() {
        let values = [
            0,
            1,
            -1,
            2,
            -2,
            5,
            -5,
            8,
            -8,
            15,
            12_345,
            -99_999,
            i128::from(i64::MAX),
            i128::from(i64::MIN),
            10i128.pow(37) - 1,
            -(10i128.pow(37) - 1),
            i128::MAX / 3,
        ];
        let mut cases = vec![];
        for (s1, s2) in [(0, 0), (2, 0), (2, 4), (10, 3), (12, 0), (0, 18)] {
            cases.push((DecimalOperator::Add, s1, s2, s1.max(s2)));
            cases.push((DecimalOperator::Subtract, s1, s2, s1.max(s2)));
            cases.push((DecimalOperator::Multiply, s1, s2, s1 + s2));
            cases.push((DecimalOperator::Divide, s1, s2, 0));
            cases.push((DecimalOperator::Divide, s1, s2, 6));
        }
        for (operator, s1, s2, scale) in cases {
            let fast = FastPath::new(operator, s1, s2, scale);
            for &a in &values {
                for &b in &values {
                    let exact = match operator {
                        DecimalOperator::Add => add(a, s1, b, s2, scale),
                        DecimalOperator::Subtract => add(a, s1, -b, s2, scale),
                        DecimalOperator::Multiply => multiply(a, s1, b, s2, scale),
                        DecimalOperator::Divide if b == 0 => continue,
                        DecimalOperator::Divide => divide(a, s1, b, s2, scale),
                    };
                    if let Some(value) = fast.compute(a, b) {
                        assert_eq!(
                            Some(i256::from_i128(value)),
                            exact,
                            "{operator:?} {a} (scale {s1}) and {b} (scale {s2})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_fast_path_divides_ties_half_up() {
        let fast = FastPath::new(DecimalOperator::Divide, 0, 0, 0);
        assert_eq!(fast.compute(5, 2), Some(3));
        assert_eq!(fast.compute(-5, 2), Some(-3));
        assert_eq!(fast.compute(5, -2), Some(-3));
        assert_eq!(fast.compute(-5, -2), Some(3));
        assert_eq!(fast.compute(7, 4), Some(2));
        assert_eq!(fast.compute(-7, 4), Some(-2));
    }

    #[test]
    fn test_result_types_match_spark() {
        use DecimalOperator::*;
        let cases = [
            (Add, (38, 6, 38, 30), (38, 6)),
            (Add, (10, 2, 10, 2), (11, 2)),
            (Multiply, (38, 18, 38, 18), (38, 6)),
            (Multiply, (18, 2, 1, 0), (20, 2)),
            (Multiply, (10, 3, 10, 1), (21, 4)),
            (Divide, (18, 2, 18, 2), (38, 20)),
            (Divide, (38, 0, 38, 0), (38, 6)),
            (Divide, (38, 10, 1, 0), (38, 10)),
            (Divide, (10, 2, 1, 0), (14, 6)),
            (Divide, (28, 2, 20, 0), (38, 12)),
            (Divide, (18, 2, 1, 0), (22, 6)),
        ];
        for (operator, (p1, s1, p2, s2), expected) in cases {
            assert_eq!(
                operator.result_type(p1, s1, p2, s2),
                expected,
                "{operator:?} ({p1},{s1}) ({p2},{s2})"
            );
        }
    }

    #[test]
    fn test_division_rounds_half_up() -> Result<()> {
        // 2.00 / 3, 1.50 / 7, -2.00 / 3, 1.00 / 8 at scale 6
        let (_, scale, values) = evaluate(
            DecimalOperator::Divide,
            (&[Some(200), Some(150), Some(-200), Some(100)], 10, 2),
            (&[Some(3), Some(7), Some(3), Some(8)], 1, 0),
            false,
        )?;
        assert_eq!(scale, 6);
        assert_eq!(
            values,
            vec![Some(666_667), Some(214_286), Some(-666_667), Some(125_000)]
        );
        Ok(())
    }

    #[test]
    fn test_division_by_zero_and_nulls_are_null() -> Result<()> {
        let (_, _, values) = evaluate(
            DecimalOperator::Divide,
            (&[Some(100), None, Some(100)], 10, 2),
            (&[Some(0), Some(1), None], 10, 2),
            false,
        )?;
        assert_eq!(values, vec![None, None, None]);
        let result = evaluate(
            DecimalOperator::Divide,
            (&[Some(100)], 10, 2),
            (&[Some(0)], 10, 2),
            true,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn test_reduced_scale_rounds_half_up() -> Result<()> {
        // 1.0000005 * 1 at DECIMAL(38,18) * DECIMAL(38,18) keeps 6 digits of scale.
        let one = 10_i128.pow(18);
        let (_, scale, values) = evaluate(
            DecimalOperator::Multiply,
            (
                &[
                    Some(1_000_000_500_000_000_000),
                    Some(-1_000_000_500_000_000_000),
                ],
                38,
                18,
            ),
            (&[Some(one), Some(one)], 38, 18),
            false,
        )?;
        assert_eq!(scale, 6);
        assert_eq!(values, vec![Some(1_000_001), Some(-1_000_001)]);
        // 1 + 1 at DECIMAL(38,6) + DECIMAL(38,30) is 2.000000.
        let (_, scale, values) = evaluate(
            DecimalOperator::Add,
            (&[Some(1_000_000)], 38, 6),
            (&[Some(10_i128.pow(30))], 38, 30),
            false,
        )?;
        assert_eq!(scale, 6);
        assert_eq!(values, vec![Some(2_000_000)]);
        Ok(())
    }

    #[test]
    fn test_subtract() -> Result<()> {
        let (_, scale, values) = evaluate(
            DecimalOperator::Subtract,
            (&[Some(150), Some(-5)], 5, 2),
            (&[Some(25), Some(1)], 3, 1),
            false,
        )?;
        assert_eq!(scale, 2);
        assert_eq!(values, vec![Some(-100), Some(-15)]);
        Ok(())
    }

    #[test]
    fn test_overflow_is_null_or_error() -> Result<()> {
        let max = 10_i128.pow(38) - 1;
        let (_, _, values) = evaluate(
            DecimalOperator::Add,
            (&[Some(max), Some(1)], 38, 0),
            (&[Some(max), Some(1)], 38, 0),
            false,
        )?;
        assert_eq!(values, vec![None, Some(2)]);
        let result = evaluate(
            DecimalOperator::Add,
            (&[Some(max)], 38, 0),
            (&[Some(max)], 38, 0),
            true,
        );
        assert!(result.is_err());
        // The numerator of this division does not fit in an i256.
        let (_, _, values) = evaluate(
            DecimalOperator::Divide,
            (&[Some(max)], 38, 0),
            (&[Some(1)], 38, 38),
            false,
        )?;
        assert_eq!(values, vec![None]);
        Ok(())
    }
}
