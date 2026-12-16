// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, TimeUnit};
use datafusion_expr::{ExprSchemable, ScalarUDF, expr};
use sail_common_datafusion::utils::items::ItemTaker;
use sail_function::scalar::conversion::cast_string_to_boolean::CastStringToBoolean;
use sail_function::scalar::conversion::legacy_cast_to_integer::LegacyCastToInteger;
use sail_function::scalar::conversion::to_string::ToUtf8;
use sail_function::scalar::datetime::date::Date;
use sail_function::scalar::datetime::time::Time;

use super::datetime::to_timestamp;
use crate::error::PlanResult;
use crate::function::common::{
    ScalarFunction, ScalarFunctionInput, is_legacy_string_number_target,
    legacy_cast_string_to_number,
};

/// `int(x)`, `double(x)` and the other numeric conversion functions are casts in Spark.
fn cast_to_number(target: DataType) -> ScalarFunction {
    Arc::new(move |input: ScalarFunctionInput| {
        let arg = input.arguments.one()?;
        let from = arg.get_type(input.function_context.schema)?;
        if input.function_context.plan_config.ansi_mode {
            return Ok(datafusion_expr::cast(arg, target.clone()));
        }
        if from.is_string() {
            if is_legacy_string_number_target(&target) {
                return Ok(legacy_cast_string_to_number(arg, &target));
            }
            return Ok(datafusion_expr::try_cast(arg, target.clone()));
        }
        if LegacyCastToInteger::applies(&from, &target) {
            Ok(ScalarUDF::new_from_impl(LegacyCastToInteger::new(target.clone())).call(vec![arg]))
        } else {
            Ok(datafusion_expr::cast(arg, target.clone()))
        }
    })
}

pub(crate) fn cast_to_date(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = input.arguments.one()?;
    let data_type = arg
        .to_field(input.function_context.schema)?
        .1
        .data_type()
        .clone();
    if matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    ) {
        Ok(expr::Expr::ScalarFunction(expr::ScalarFunction {
            func: Arc::new(ScalarUDF::from(Date::new(
                !input.function_context.plan_config.ansi_mode,
            ))),
            args: vec![arg],
        }))
    } else {
        Ok(expr::Expr::Cast(expr::Cast::new(
            Box::new(arg),
            DataType::Date32,
        )))
    }
}

fn cast_to_time(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = input.arguments.one()?;
    let data_type = arg
        .to_field(input.function_context.schema)?
        .1
        .data_type()
        .clone();
    if matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    ) {
        Ok(expr::Expr::ScalarFunction(expr::ScalarFunction {
            func: Arc::new(ScalarUDF::from(Time::new(false))),
            args: vec![arg],
        }))
    } else {
        Ok(expr::Expr::Cast(expr::Cast::new(
            Box::new(arg),
            DataType::Time64(TimeUnit::Microsecond),
        )))
    }
}

fn cast_to_timestamp(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    if input.arguments.len() != 1 {
        return Err(crate::error::PlanError::invalid(
            "timestamp requires 1 argument",
        ));
    }
    to_timestamp(input, false)
}

fn cast_to_string(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let value = input.arguments.one()?;
    let data_type = value.get_type(input.function_context.schema)?;
    if matches!(
        data_type,
        DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
            | DataType::Timestamp(_, _)
            | DataType::List(_)
            | DataType::LargeList(_)
            | DataType::FixedSizeList(_, _)
            | DataType::Struct(_)
            | DataType::Map(_, _)
    ) {
        // `string(x)` is `CAST(x AS STRING)` in Spark, so it writes values as that cast does.
        let config = &input.function_context.plan_config;
        let timezone = Arc::clone(&config.session_timezone);
        Ok(ScalarUDF::from(
            ToUtf8::new()
                .with_timezone(Some(timezone))
                .with_java_decimal_notation(!config.ansi_mode),
        )
        .call(vec![value]))
    } else {
        Ok(datafusion_expr::cast(value, DataType::Utf8))
    }
}

/// `boolean(x)` is a cast in Spark, so a string follows Spark's string to BOOLEAN rule.
fn cast_to_boolean(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = input.arguments.one()?;
    if arg.get_type(input.function_context.schema)?.is_string() {
        let ansi_mode = input.function_context.plan_config.ansi_mode;
        Ok(ScalarUDF::new_from_impl(CastStringToBoolean::new(!ansi_mode)).call(vec![arg]))
    } else {
        Ok(datafusion_expr::cast(arg, DataType::Boolean))
    }
}

pub(super) fn list_built_in_conversion_functions() -> Vec<(&'static str, ScalarFunction)> {
    use crate::function::common::ScalarFunctionBuilder as F;

    vec![
        ("bigint", cast_to_number(DataType::Int64)),
        ("binary", F::cast(DataType::Binary)),
        ("boolean", F::custom(cast_to_boolean)),
        ("cast", F::unknown("cast")),
        ("date", F::custom(cast_to_date)),
        ("decimal", cast_to_number(DataType::Decimal128(10, 0))),
        ("double", cast_to_number(DataType::Float64)),
        ("float", cast_to_number(DataType::Float32)),
        ("int", cast_to_number(DataType::Int32)),
        ("smallint", cast_to_number(DataType::Int16)),
        ("string", F::custom(cast_to_string)),
        ("time", F::custom(cast_to_time)),
        ("timestamp", F::custom(cast_to_timestamp)),
        ("tinyint", cast_to_number(DataType::Int8)),
    ]
}
