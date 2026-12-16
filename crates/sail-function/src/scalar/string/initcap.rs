// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, StringBuilder};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;

/// Spark's `initcap`: the string in lower case, with the first character and every character
/// after a space in title case. Other separators, such as `-` or `_`, do not start a word.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct InitCap {
    signature: Signature,
}

impl Default for InitCap {
    fn default() -> Self {
        Self::new()
    }
}

impl InitCap {
    pub const NAME: &'static str = "spark_initcap";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }

    fn evaluate(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [array] = args else {
            return exec_err!("{} requires 1 argument, got {}", Self::NAME, args.len());
        };
        let array = array.as_string::<i32>();
        let mut builder = StringBuilder::with_capacity(array.len(), array.value_data().len());
        let mut buffer = String::new();
        for i in 0..array.len() {
            if array.is_null(i) {
                builder.append_null();
            } else {
                buffer.clear();
                initcap(array.value(i), &mut buffer);
                builder.append_value(&buffer);
            }
        }
        Ok(Arc::new(builder.finish()))
    }
}

fn initcap(value: &str, output: &mut String) {
    let mut word_start = true;
    for c in value.chars() {
        if word_start {
            // Java's `Character.toTitleCase` maps one character to one character, so a character
            // whose upper case is longer, such as `ß`, is kept.
            let mut upper = c.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(u), None) => output.push(u),
                _ => output.push(c),
            }
        } else {
            output.extend(c.to_lowercase());
        }
        word_start = c == ' ';
    }
}

impl ScalarUDFImpl for InitCap {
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

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, nullable)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types {
            [DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null] => {
                Ok(vec![DataType::Utf8])
            }
            _ => exec_err!(
                "{} expects one STRING argument, got {arg_types:?}",
                Self::NAME
            ),
        }
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(|args| self.evaluate(args), vec![])(&args.args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(value: &str) -> String {
        let mut output = String::new();
        initcap(value, &mut output);
        output
    }

    #[test]
    fn test_initcap_matches_spark() {
        assert_eq!(run("hello wORLD foo-bar a_b"), "Hello World Foo-bar A_b");
        assert_eq!(run("  two  spaces"), "  Two  Spaces");
        assert_eq!(run("tab\there"), "Tab\there");
        assert_eq!(run("élan ßa"), "Élan ßa");
        assert_eq!(run(""), "");
        assert_eq!(run("1st place"), "1st Place");
    }
}
