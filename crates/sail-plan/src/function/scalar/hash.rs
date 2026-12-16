// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::functions::expr_fn;
use datafusion_common::ScalarValue;
use datafusion_expr::{ExprSchemable, ScalarUDF, ScalarUDFImpl, cast, expr};
use datafusion_spark::function::hash::expr_fn as hash_fn;
use datafusion_spark::function::hash::xxhash64::SparkXxhash64;
use datafusion_spark::function::math::hex::SparkHex;
use sail_common_datafusion::utils::items::ItemTaker;
use sail_function::scalar::hash::decimal_hash_bytes::SparkDecimalHashBytes;
use sail_function::scalar::hash::murmur3_hash::Murmur3Hash;
use sail_function::scalar::string::lower::LowerFunc;

use crate::error::PlanResult;
use crate::function::common::{ScalarFunction, ScalarFunctionInput};

fn sha2(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput { arguments, .. } = input;
    let (expr, bit_length) = arguments.two()?;
    let result = match bit_length {
        expr::Expr::Literal(ScalarValue::Int32(Some(0)), _metadata)
        | expr::Expr::Literal(ScalarValue::Int32(Some(256)), _metadata) => expr_fn::sha256(expr),
        expr::Expr::Literal(ScalarValue::Int32(Some(224)), _metadata) => expr_fn::sha224(expr),
        expr::Expr::Literal(ScalarValue::Int32(Some(384)), _metadata) => expr_fn::sha384(expr),
        expr::Expr::Literal(ScalarValue::Int32(Some(512)), _metadata) => expr_fn::sha512(expr),
        _ => {
            return Err(crate::error::PlanError::invalid(
                "The second argument of sha2 must be a literal integer.",
            ));
        }
    };
    let hex = expr::Expr::ScalarFunction(expr::ScalarFunction {
        func: Arc::new(ScalarUDF::from(SparkHex::new())),
        args: vec![result],
    });
    Ok(ScalarUDF::from(LowerFunc::new()).call(vec![hex]))
}

/// A hash function whose untyped NULL arguments are typed as INT, since the hashers do not accept
/// the NULL type. Spark skips a NULL argument of any type, so the hash is unchanged.
///
/// With `decimal_as_bytes`, a top-level DECIMAL argument whose precision is above 18 is passed as
/// the bytes Spark hashes for it, for a hasher that does not hash such decimals as Spark does.
fn hash_skipping_null_type(
    udf: impl ScalarUDFImpl + 'static,
    decimal_as_bytes: bool,
) -> impl Fn(ScalarFunctionInput) -> PlanResult<expr::Expr> + Send + Sync + 'static {
    let udf = Arc::new(ScalarUDF::new_from_impl(udf));
    move |input: ScalarFunctionInput| {
        let schema = input.function_context.schema;
        let arguments = input
            .arguments
            .into_iter()
            .map(|arg| {
                Ok(match arg.get_type(schema)? {
                    DataType::Null => cast(arg, DataType::Int32),
                    DataType::Decimal128(precision, _) if decimal_as_bytes && precision > 18 => {
                        ScalarUDF::from(SparkDecimalHashBytes::new()).call(vec![arg])
                    }
                    _ => arg,
                })
            })
            .collect::<PlanResult<Vec<_>>>()?;
        Ok(udf.call(arguments))
    }
}

pub(super) fn list_built_in_hash_functions() -> Vec<(&'static str, ScalarFunction)> {
    use crate::function::common::ScalarFunctionBuilder as F;

    vec![
        ("crc32", F::unary(hash_fn::crc32)),
        (
            "hash",
            F::custom(hash_skipping_null_type(Murmur3Hash::new(), false)),
        ),
        ("md5", F::unary(expr_fn::md5)),
        ("sha", F::unary(hash_fn::sha1)),
        ("sha1", F::unary(hash_fn::sha1)),
        ("sha2", F::custom(sha2)),
        (
            "xxhash64",
            F::custom(hash_skipping_null_type(SparkXxhash64::new(), true)),
        ),
    ]
}
