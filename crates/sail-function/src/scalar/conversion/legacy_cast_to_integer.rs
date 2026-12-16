// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, ArrowPrimitiveType, AsArray, PrimitiveArray};
use datafusion::arrow::datatypes::{
    DataType, Decimal128Type, Field, FieldRef, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type,
};
use datafusion_common::{Result, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;

use crate::error::{invalid_arg_count_exec_err, unsupported_data_type_exec_err};

/// Casts integer, FLOAT and DOUBLE values to an integer type the way Spark does when ANSI mode
/// is off, which follows Java's primitive conversions.
///
/// An integer keeps its low-order bits, so `300` as TINYINT is `44`. A FLOAT or DOUBLE is
/// rounded toward zero and saturates at the range of INT, or of BIGINT for a BIGINT target, and
/// NaN is `0`. For a TINYINT or SMALLINT target the INT result then keeps its low-order bits.
/// Rust's `as` conversions follow the same rules. A DECIMAL is rounded toward zero to a BIGINT
/// that keeps the low-order 64 bits, as Spark's `Decimal.toLong` does, and then converted as a
/// BIGINT.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct LegacyCastToInteger {
    signature: Signature,
    target: DataType,
}

impl LegacyCastToInteger {
    /// Whether Spark with ANSI mode off wraps or saturates this cast where the Arrow cast fails:
    /// the target is an integer type and the source is FLOAT, DOUBLE or a wider integer type.
    pub fn applies(from: &DataType, to: &DataType) -> bool {
        is_integer(to)
            && (matches!(from, DataType::Float32 | DataType::Float64)
                || matches!(from, DataType::Decimal128(_, scale) if *scale >= 0)
                || (is_integer(from) && from.primitive_width() > to.primitive_width()))
    }

    /// `target` is one of `Int8`, `Int16`, `Int32` and `Int64`.
    pub fn new(target: DataType) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            target,
        }
    }

    pub fn target(&self) -> &DataType {
        &self.target
    }

    #[expect(clippy::cast_possible_truncation)]
    fn cast(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [array] = args else {
            return Err(invalid_arg_count_exec_err(self.name(), (1, 1), args.len()));
        };
        match &self.target {
            DataType::Int8 => cast_to::<Int8Type>(array, |v| v as i8, |v| v as i32 as i8),
            DataType::Int16 => cast_to::<Int16Type>(array, |v| v as i16, |v| v as i32 as i16),
            DataType::Int32 => cast_to::<Int32Type>(array, |v| v as i32, |v| v as i32),
            DataType::Int64 => cast_to::<Int64Type>(array, |v| v, |v| v as i64),
            other => exec_err!("{} does not support the target type {other}", self.name()),
        }
    }
}

/// Applies `from_integer` to an integer input, widened to `i64`, and `from_float` to a FLOAT or
/// DOUBLE input, widened to `f64`. Widening a FLOAT to DOUBLE is exact, so it does not change the
/// result of the conversion.
fn cast_to<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    from_integer: impl Fn(i64) -> T::Native,
    from_float: impl Fn(f64) -> T::Native,
) -> Result<ArrayRef> {
    let output: PrimitiveArray<T> = match array.data_type() {
        DataType::Int8 => array
            .as_primitive::<Int8Type>()
            .unary(|v| from_integer(i64::from(v))),
        DataType::Int16 => array
            .as_primitive::<Int16Type>()
            .unary(|v| from_integer(i64::from(v))),
        DataType::Int32 => array
            .as_primitive::<Int32Type>()
            .unary(|v| from_integer(i64::from(v))),
        DataType::Int64 => array.as_primitive::<Int64Type>().unary(&from_integer),
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .unary(|v| from_float(f64::from(v))),
        DataType::Float64 => array.as_primitive::<Float64Type>().unary(&from_float),
        DataType::Decimal128(_, scale) if *scale >= 0 => {
            let divisor = 10i128.pow(*scale as u32);
            array
                .as_primitive::<Decimal128Type>()
                .unary(|v| from_integer((v / divisor) as i64))
        }
        other => {
            return Err(unsupported_data_type_exec_err(
                "spark_legacy_cast_to_integer",
                "an integer, FLOAT or DOUBLE",
                other,
            ));
        }
    };
    Ok(Arc::new(output))
}

impl ScalarUDFImpl for LegacyCastToInteger {
    fn name(&self) -> &str {
        "spark_legacy_cast_to_integer"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.target.clone())
    }

    /// Every non-null input has a result, so the result is nullable only when the input is.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = args.arg_fields.iter().any(|field| field.is_nullable());
        Ok(Arc::new(Field::new(
            self.name(),
            self.target.clone(),
            nullable,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(|args| self.cast(args), vec![])(&args.args)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types {
            [
                data_type @ (DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Float32
                | DataType::Float64),
            ] => Ok(vec![data_type.clone()]),
            [data_type @ DataType::Decimal128(_, scale)] if *scale >= 0 => {
                Ok(vec![data_type.clone()])
            }
            _ => plan_err!(
                "{} expects one integer, FLOAT, DOUBLE or DECIMAL argument, got {arg_types:?}",
                self.name()
            ),
        }
    }
}

fn is_integer(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    )
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, Float32Array, Float64Array, Int8Array, Int64Array};

    use super::*;

    fn cast(target: DataType, array: ArrayRef) -> Result<ArrayRef> {
        LegacyCastToInteger::new(target).cast(&[array])
    }

    #[test]
    fn decimal_to_integer_follows_spark() -> Result<()> {
        use datafusion::arrow::array::Decimal128Array;
        let input: ArrayRef = Arc::new(
            Decimal128Array::from(vec![
                12_345_678_901_234_567_890_123_456_780_123_456_789,
                123_456_789_012_345_678,
                -35,
                99_999_999_999_999_999_999_999_999_999_999_999_999,
            ])
            .with_precision_and_scale(38, 10)?,
        );
        let output = cast(DataType::Int64, Arc::clone(&input))?;
        assert_eq!(
            output.as_primitive::<Int64Type>().values().to_vec(),
            vec![
                7_888_470_988_696_384_334,
                12_345_678,
                0,
                4_477_988_020_393_345_023
            ]
        );
        let input: ArrayRef = Arc::new(
            Decimal128Array::from(vec![123_456_789_012_345_678, -35_000])
                .with_precision_and_scale(20, 4)?,
        );
        let output = cast(DataType::Int32, input)?;
        assert_eq!(
            output.as_primitive::<Int32Type>().values().to_vec(),
            vec![1_942_892_530, -3]
        );
        Ok(())
    }

    #[test]
    fn double_to_integer_follows_java() -> Result<()> {
        let input: ArrayRef = Arc::new(Float64Array::from(vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e10,
            70000.7,
            -129.9,
            -2.9,
            1e19,
        ]));
        let output = cast(DataType::Int32, Arc::clone(&input))?;
        assert_eq!(
            output.as_primitive::<Int32Type>().values().to_vec(),
            vec![0, i32::MAX, i32::MIN, i32::MAX, 70000, -129, -2, i32::MAX]
        );
        let output = cast(DataType::Int8, Arc::clone(&input))?;
        assert_eq!(
            output.as_primitive::<Int8Type>().values().to_vec(),
            vec![0, -1, 0, -1, 112, 127, -2, -1]
        );
        let output = cast(DataType::Int16, Arc::clone(&input))?;
        assert_eq!(
            output.as_primitive::<Int16Type>().values().to_vec(),
            vec![0, -1, 0, -1, 4464, -129, -2, -1]
        );
        let output = cast(DataType::Int64, input)?;
        assert_eq!(
            output.as_primitive::<Int64Type>().values().to_vec(),
            vec![
                0,
                i64::MAX,
                i64::MIN,
                10_000_000_000,
                70000,
                -129,
                -2,
                i64::MAX
            ]
        );
        Ok(())
    }

    #[test]
    fn float_to_integer_keeps_nulls() -> Result<()> {
        let input: ArrayRef = Arc::new(Float32Array::from(vec![Some(f32::NAN), None, Some(3e9)]));
        let output = cast(DataType::Int32, input)?;
        let output = output.as_primitive::<Int32Type>();
        assert_eq!(output.null_count(), 1);
        assert_eq!(output.value(0), 0);
        assert_eq!(output.value(2), i32::MAX);
        Ok(())
    }

    #[test]
    fn integer_to_integer_keeps_low_order_bits() -> Result<()> {
        let output = cast(
            DataType::Int8,
            Arc::new(Int64Array::from(vec![300, -129, 3_000_000_000])),
        )?;
        assert_eq!(
            output.as_primitive::<Int8Type>().values().to_vec(),
            vec![44, 127, 0]
        );
        let output = cast(
            DataType::Int32,
            Arc::new(Int64Array::from(vec![3_000_000_000])),
        )?;
        assert_eq!(
            output.as_primitive::<Int32Type>().values().to_vec(),
            vec![-1_294_967_296]
        );
        let output = cast(DataType::Int64, Arc::new(Int8Array::from(vec![-5])))?;
        assert_eq!(
            output.as_primitive::<Int64Type>().values().to_vec(),
            vec![-5]
        );
        Ok(())
    }
}
