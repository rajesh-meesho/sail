// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion_expr::{Expr, ScalarUDF};
use sail_function::scalar::conversion::cast_string_to_boolean::CastStringToBoolean;
use sail_function::scalar::conversion::cast_string_to_int32::CastStringToInt32;
use sail_function::scalar::conversion::cast_string_to_number::CastStringToNumber;
use sail_function::scalar::conversion::float_to_decimal::FloatToDecimal;
use sail_function::scalar::conversion::legacy_cast_to_integer::LegacyCastToInteger;
use sail_function::scalar::conversion::to_string::{ToLargeUtf8, ToUtf8, ToUtf8View};

/// A function that Sail plans for a Spark CAST of one value, so the correlation key rules key it
/// like the cast it stands for.
pub(crate) struct CastFunction<'a> {
    pub function: &'a Arc<ScalarUDF>,
    pub input: &'a Expr,
    pub target: DataType,
    /// Whether a value it cannot cast gives NULL, as with TRY_CAST.
    pub null_on_failure: bool,
}

pub(crate) fn cast_function(expression: &Expr) -> Option<CastFunction<'_>> {
    let Expr::ScalarFunction(function) = expression else {
        return None;
    };
    // An extra argument carries interval metadata, which only a cast from an interval has.
    let [input] = function.args.as_slice() else {
        return None;
    };
    let inner = function.func.inner();
    let (target, null_on_failure) = if let Some(decimal) = inner.downcast_ref::<FloatToDecimal>() {
        (
            DataType::Decimal128(decimal.precision(), decimal.scale()),
            decimal.null_on_overflow(),
        )
    } else if let Some(integer) = inner.downcast_ref::<LegacyCastToInteger>() {
        (integer.target().clone(), false)
    } else if let Some(number) = inner.downcast_ref::<CastStringToNumber>() {
        (number.target().clone(), number.null_on_invalid())
    } else if inner.is::<CastStringToInt32>() {
        (DataType::Int32, true)
    } else if let Some(boolean) = inner.downcast_ref::<CastStringToBoolean>() {
        (DataType::Boolean, boolean.null_on_invalid())
    } else if inner.is::<ToUtf8>() {
        (DataType::Utf8, false)
    } else if inner.is::<ToLargeUtf8>() {
        (DataType::LargeUtf8, false)
    } else if inner.is::<ToUtf8View>() {
        (DataType::Utf8View, false)
    } else {
        return None;
    };
    Some(CastFunction {
        function: &function.func,
        input,
        target,
        null_on_failure,
    })
}

#[cfg(test)]
mod tests {
    use datafusion_expr::{col, lit};

    use super::*;

    fn classify(
        function: impl datafusion_expr::ScalarUDFImpl + 'static,
    ) -> Option<(DataType, bool)> {
        let expression = ScalarUDF::new_from_impl(function).call(vec![col("k")]);
        cast_function(&expression).map(|cast| {
            assert_eq!(cast.input, &col("k"));
            (cast.target, cast.null_on_failure)
        })
    }

    #[test]
    fn classifies_the_functions_planned_for_casts() {
        assert_eq!(classify(ToUtf8::new()), Some((DataType::Utf8, false)));
        assert_eq!(
            classify(ToLargeUtf8::new()),
            Some((DataType::LargeUtf8, false))
        );
        assert_eq!(
            classify(ToUtf8View::new()),
            Some((DataType::Utf8View, false))
        );
        assert_eq!(
            classify(FloatToDecimal::new(10, 2, false)),
            Some((DataType::Decimal128(10, 2), false))
        );
        assert_eq!(
            classify(FloatToDecimal::new(10, 2, true)),
            Some((DataType::Decimal128(10, 2), true))
        );
        assert_eq!(
            classify(LegacyCastToInteger::new(DataType::Int16)),
            Some((DataType::Int16, false))
        );
        assert_eq!(
            classify(CastStringToInt32::new()),
            Some((DataType::Int32, true))
        );
        let number = CastStringToNumber::try_new(&DataType::Int64);
        assert_eq!(number.and_then(classify), Some((DataType::Int64, true)));
        let number = CastStringToNumber::try_new_ansi(&DataType::Float64);
        assert_eq!(number.and_then(classify), Some((DataType::Float64, false)));
        assert_eq!(
            classify(CastStringToBoolean::new(true)),
            Some((DataType::Boolean, true))
        );
        assert_eq!(
            classify(CastStringToBoolean::new(false)),
            Some((DataType::Boolean, false))
        );
    }

    #[test]
    fn an_interval_string_cast_is_not_a_cast_function() {
        let expression = ScalarUDF::new_from_impl(ToUtf8::new()).call(vec![col("k"), lit("{}")]);
        assert!(cast_function(&expression).is_none());
    }
}
