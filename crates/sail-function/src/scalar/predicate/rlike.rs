// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef};
use datafusion::arrow::array::{ArrayRef, BooleanBuilder};
use datafusion_common::{
    Result, ScalarValue, exec_err, internal_err, plan_datafusion_err, plan_err,
};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::regex::regexp_like;
use sail_common_datafusion::type_coercion::binary_type_coercion::regex_coercion;

use crate::scalar::string::java_regex::{Patterns, Strings};

/// `RLIKE` with a Java regular expression, as Spark evaluates it.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RLike {
    signature: Signature,
}

impl Default for RLike {
    fn default() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RLike {
    fn name(&self) -> &str {
        "spark_rlike"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [input, pattern] = arg_types else {
            return plan_err!("RLIKE expects two arguments, got {}", arg_types.len());
        };
        let common = regex_coercion(input, pattern).ok_or_else(|| {
            plan_datafusion_err!(
                "Cannot infer common argument type for regex operation {input} ~ {pattern}"
            )
        })?;
        Ok(vec![common.clone(), common])
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(
            self.name(),
            DataType::Boolean,
            args.arg_fields.iter().any(|f| f.is_nullable()),
        )))
    }

    fn simplify(&self, args: Vec<Expr>, info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        // DataFusion rewrites a column matched against a literal pattern to LIKE, or to its
        // regex operator, which follows the regex crate. This is kept for patterns of plain
        // characters, `^` and `|`, which mean the same in Java and in the regex crate. Rewriting
        // alternations can reference the input more than once, which would repeat a volatile
        // expression, so only columns are rewritten.
        if let [Expr::Column(_), Expr::Literal(pattern, _)] = args.as_slice()
            && let Some(Some(pattern)) = pattern.try_as_str()
            && !pattern.contains(['\\', '[', '$', '.', '(', ')', '?', '*', '+', '{'])
        {
            regexp_like().simplify(args, info)
        } else {
            Ok(ExprSimplifyResult::Original(args))
        }
    }

    fn should_evaluate_const(&self, args: &[&ScalarValue]) -> bool {
        regexp_like().should_evaluate_const(args)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [input, pattern] = args.args.as_slice() else {
            return exec_err!("RLIKE expects two arguments, got {}", args.args.len());
        };
        let scalar = matches!(input, ColumnarValue::Scalar(_))
            && matches!(pattern, ColumnarValue::Scalar(_));
        let rows = if scalar { 1 } else { args.number_rows };
        let input = input.to_array(rows)?;
        let strings = Strings::try_new(&input)?;
        let mut patterns = Patterns::try_new(pattern)?;
        let mut builder = BooleanBuilder::with_capacity(rows);
        for row in 0..rows {
            // The pattern of a row is compiled only when the input is not null.
            let Some(value) = strings.get(row) else {
                builder.append_null();
                continue;
            };
            match patterns.get(row)? {
                Some(regex) => builder.append_value(regex.is_match(value)?),
                None => builder.append_null(),
            }
        }
        let result: ArrayRef = std::sync::Arc::new(builder.finish());
        if scalar {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(result))
        }
    }
}
