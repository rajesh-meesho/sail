// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, StringBuilder};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Int32Type};
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};

use crate::scalar::string::java_regex::{
    Patterns, Replacement, Strings, coerce_arguments, finish, rows,
};

/// `regexp_replace(str, regexp, rep[, position])` with a Java regular expression and the
/// replacement syntax of `Matcher.appendReplacement`. Matching starts at `position`, counted
/// from 1 in characters, and the string is returned unchanged when `position` is past its last
/// character.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplace {
    signature: Signature,
}

impl Default for RegexpReplace {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpReplace {
    pub const NAME: &'static str = "spark_regexp_replace";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

/// The byte offset of the character at character offset `offset`, or `None` when the string is
/// not longer than `offset`.
fn byte_offset(value: &str, offset: usize) -> Option<usize> {
    value.char_indices().nth(offset).map(|(index, _)| index)
}

impl ScalarUDFImpl for RegexpReplace {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        coerce_arguments("regexp_replace", arg_types, 3, 1)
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
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, nullable)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let (input, pattern, replacement, position) = match args.args.as_slice() {
            [input, pattern, replacement] => (input, pattern, replacement, None),
            [input, pattern, replacement, position] => {
                (input, pattern, replacement, Some(position))
            }
            _ => {
                return exec_err!(
                    "regexp_replace expects 3 or 4 arguments, got {}",
                    args.args.len()
                );
            }
        };
        let (rows, scalar) = rows(&args.args, args.number_rows);
        let input = input.to_array(rows)?;
        let strings = Strings::try_new(&input)?;
        let mut patterns = Patterns::try_new(pattern)?;
        let replacement = replacement.to_array(rows)?;
        let replacements = Strings::try_new(&replacement)?;
        let position = position.map(|p| p.to_array(rows)).transpose()?;
        let positions = position.as_ref().map(|p| p.as_primitive::<Int32Type>());
        let mut builder = StringBuilder::with_capacity(rows, 0);
        let mut parsed: Option<(String, String, Replacement)> = None;
        let mut out = String::new();
        for row in 0..rows {
            // The pattern of a row is compiled only when the other arguments are not null.
            let (Some(value), Some(replacement)) = (strings.get(row), replacements.get(row)) else {
                builder.append_null();
                continue;
            };
            let position = match positions {
                Some(positions) if positions.is_null(row) => {
                    builder.append_null();
                    continue;
                }
                Some(positions) => positions.value(row),
                None => 1,
            };
            let Some(regex) = patterns.get(row)? else {
                builder.append_null();
                continue;
            };
            let Some(offset) = usize::try_from(position)
                .ok()
                .and_then(|p| p.checked_sub(1))
            else {
                return exec_err!(
                    "regexp_replace position must be a positive integer, got {position}"
                );
            };
            let from = if offset == 0 {
                Some(0)
            } else {
                byte_offset(value, offset)
            };
            let Some(from) = from else {
                builder.append_value(value);
                continue;
            };
            let reuse = parsed
                .as_ref()
                .is_some_and(|(p, r, _)| p == regex.as_str() && r == replacement);
            if !reuse {
                parsed = Some((
                    regex.as_str().to_string(),
                    replacement.to_string(),
                    regex.replacement(replacement),
                ));
            }
            let Some((_, _, replacement)) = &parsed else {
                return internal_err!("regexp_replace replacement was not parsed");
            };
            out.clear();
            regex.replace_all(value, from, replacement, &mut regex.groups(), &mut out)?;
            builder.append_value(&out);
        }
        finish(Arc::new(builder.finish()), scalar)
    }
}

#[cfg(test)]
mod tests {
    use super::byte_offset;

    #[test]
    fn byte_offsets_count_characters() {
        assert_eq!(byte_offset("abc", 0), Some(0));
        assert_eq!(byte_offset("abc", 2), Some(2));
        assert_eq!(byte_offset("abc", 3), None);
        assert_eq!(byte_offset("😀a", 1), Some(4));
        assert_eq!(byte_offset("😀a", 2), None);
        assert_eq!(byte_offset("éa", 1), Some(2));
    }
}
