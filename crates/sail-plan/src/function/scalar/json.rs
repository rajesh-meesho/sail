// SPDX-License-Identifier: Apache-2.0

use datafusion::arrow::datatypes::DataType;
use datafusion_common::ScalarValue;
use datafusion_expr::{Expr, ScalarUDF, cast, expr};
use datafusion_spark::expr_fn::json_tuple as df_json_tuple;
use sail_common_datafusion::literal::LiteralEvaluator;
use sail_function::scalar::array::array_from_values::ArrayFromValues;
use sail_function::scalar::explode::{Explode, ExplodeKind};
use sail_function::scalar::json::{
    FromJson, GetJsonObject, SchemaOfJson, ToJson, json_length_udf, json_object_keys_udf,
};

use crate::error::{PlanError, PlanResult};
use crate::function::common::{ScalarFunction, ScalarFunctionBuilder as F, ScalarFunctionInput};

fn get_json_object(expr: expr::Expr, path: expr::Expr) -> PlanResult<expr::Expr> {
    Ok(ScalarUDF::from(GetJsonObject::new()).call(vec![expr, path]))
}

fn json_array_length(json_data: expr::Expr) -> expr::Expr {
    cast(json_length_udf().call(vec![json_data]), DataType::Int32)
}

fn json_object_keys(json_data: expr::Expr) -> expr::Expr {
    json_object_keys_udf().call(vec![json_data])
}

fn to_json(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    // to_json accepts 1 or 2 arguments:
    // - to_json(expr) - convert expr to JSON string
    // - to_json(expr, options) - convert expr to JSON string with options
    // Note: the ToJson UDF detects Variant inputs and delegates to variant_to_json,
    // which ignores any options provided.
    // See: https://docs.databricks.com/en/sql/language-manual/functions/to_json.html
    match input.arguments.len() {
        1 | 2 => Ok(ScalarUDF::from(
            ToJson::new(input.function_context.plan_config.session_timezone.clone())
                .with_ignore_null_fields(
                    input
                        .function_context
                        .plan_config
                        .json_generator_ignore_null_fields,
                ),
        )
        .call(input.arguments)),
        n => Err(PlanError::invalid(format!(
            "to_json expects 1 or 2 arguments, got {n}"
        ))),
    }
}

fn from_json(
    ScalarFunctionInput {
        mut arguments,
        function_context,
    }: ScalarFunctionInput,
) -> PlanResult<expr::Expr> {
    let tz = function_context.plan_config.session_timezone.clone();
    // Try to constant-fold the schema argument (index 1) if it's not already a literal.
    // This handles cases like `from_json(col, schema_of_json(lit(...)))` where the schema
    // is a constant expression that can be evaluated at planning time.
    if arguments.len() >= 2 && !matches!(&arguments[1], expr::Expr::Literal(_, _)) {
        let evaluator = LiteralEvaluator::new();
        if let Ok(scalar) = evaluator.evaluate(&arguments[1]) {
            arguments[1] = expr::Expr::Literal(scalar, None);
        }
    }
    let udf = ScalarUDF::from(FromJson::new(tz));
    Ok(udf.call(arguments))
}

fn json_tuple(input: ScalarFunctionInput) -> PlanResult<Expr> {
    let ScalarFunctionInput { arguments, .. } = input;

    // Split into (json_expr, field_name_exprs)
    let (_json_expr, field_names) = arguments.split_first().ok_or_else(|| {
        PlanError::invalid(
            "json_tuple requires at least 2 arguments (json string and at least one field name)",
        )
    })?;

    // Validate field names are string literals
    for expr in field_names {
        match expr {
            Expr::Literal(ScalarValue::Utf8(Some(_)), _) => (),
            _ => {
                return Err(PlanError::invalid(
                    "json_tuple field names must be string literals",
                ));
            }
        }
    }

    // Build the json_tuple call with all field names
    let json_tuple_expr = df_json_tuple(arguments);

    // Wrap in array and explode with Inline
    let array_expr = ScalarUDF::from(ArrayFromValues::new()).call(vec![json_tuple_expr]);
    Ok(ScalarUDF::from(Explode::new(ExplodeKind::Inline)).call(vec![array_expr]))
}

pub(super) fn list_built_in_json_functions() -> Vec<(&'static str, ScalarFunction)> {
    vec![
        ("from_json", F::custom(from_json)),
        ("get_json_object", F::binary(get_json_object)),
        ("json_array_length", F::unary(json_array_length)),
        ("json_object_keys", F::unary(json_object_keys)),
        ("json_tuple", F::custom(json_tuple)),
        ("schema_of_json", F::udf(SchemaOfJson::new())),
        ("to_json", F::custom(to_json)),
    ]
}
