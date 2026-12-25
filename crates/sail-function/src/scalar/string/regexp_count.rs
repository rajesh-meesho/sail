// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::Int32Builder;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Result, exec_datafusion_err, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};

use crate::scalar::string::java_regex::{Patterns, Strings, coerce_arguments, finish, rows};

/// `regexp_count`: the number of matches of a Java regular expression, as repeated
/// `Matcher.find` calls count them.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpCount {
    signature: Signature,
}

impl Default for RegexpCount {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpCount {
    pub const NAME: &'static str = "spark_regexp_count";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RegexpCount {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        coerce_arguments("regexp_count", arg_types, 2, 0)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = args
            .arg_fields
            .iter()
            .any(|f| f.is_nullable() || f.data_type().is_null());
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, nullable)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [input, pattern] = args.args.as_slice() else {
            return exec_err!("regexp_count expects 2 arguments, got {}", args.args.len());
        };
        let (rows, scalar) = rows(&args.args, args.number_rows);
        let input = input.to_array(rows)?;
        let strings = Strings::try_new(&input)?;
        let mut patterns = Patterns::try_new(pattern)?;
        let mut builder = Int32Builder::with_capacity(rows);
        for row in 0..rows {
            // The pattern of a row is compiled only when the input is not null.
            let Some(value) = strings.get(row) else {
                builder.append_null();
                continue;
            };
            let Some(regex) = patterns.get(row)? else {
                builder.append_null();
                continue;
            };
            let count = regex.count_matches(value)?;
            builder
                .append_value(i32::try_from(count).map_err(|_| {
                    exec_datafusion_err!("regexp_count result does not fit in INT")
                })?);
        }
        finish(Arc::new(builder.finish()), scalar)
    }
}
