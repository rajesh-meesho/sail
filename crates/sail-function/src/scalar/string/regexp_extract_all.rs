// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, GenericStringArray, Int64Array, ListArray, ListBuilder, OffsetSizeTrait,
    StringBuilder,
};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::function::Hint;
use datafusion_expr::{ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl};
use datafusion_expr_common::columnar_value::ColumnarValue;
use datafusion_expr_common::signature::{Signature, Volatility};
use datafusion_functions::utils::make_scalar_function;

use crate::error::{generic_exec_err, generic_internal_err, unsupported_data_types_exec_err};
use crate::scalar::string::java_regex::{Groups, JavaRegex};
use crate::scalar::string::utils::memo::StrMemo;
use crate::utils::nested::opt_downcast_arg;

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpExtract {
    signature: Signature,
}

impl Default for RegexpExtract {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpExtract {
    pub const NAME: &'static str = "regexp_extract";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RegexpExtract {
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
        let nullable = args
            .arg_fields
            .iter()
            .any(|f| f.is_nullable() || f.data_type().is_null());
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, nullable)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        coerce_regexp_extract_types(Self::NAME, arg_types)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { mut args, .. } = args;
        if args.len() == 2 {
            args.push(ColumnarValue::Scalar(ScalarValue::Int64(Some(1))));
        }
        make_scalar_function(
            regexp_extract_inner,
            vec![Hint::Pad, Hint::AcceptsSingular, Hint::AcceptsSingular],
        )(&args)
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpExtractAll {
    signature: Signature,
}

impl Default for RegexpExtractAll {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpExtractAll {
    pub const NAME: &'static str = "regexp_extract_all";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RegexpExtractAll {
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
        let nullable = args
            .arg_fields
            .iter()
            .any(|f| f.is_nullable() || f.data_type().is_null());
        Ok(Arc::new(Field::new(
            self.name(),
            DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
            nullable,
        )))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        coerce_regexp_extract_types(Self::NAME, arg_types)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { mut args, .. } = args;
        if args.len() == 2 {
            args.push(ColumnarValue::Scalar(ScalarValue::Int64(Some(1))));
        }
        make_scalar_function(
            regexp_extract_all_inner,
            vec![Hint::Pad, Hint::AcceptsSingular, Hint::AcceptsSingular],
        )(&args)
    }
}

fn regexp_extract_inner(args: &[ArrayRef]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::LargeUtf8 => regexp_extract_downcast::<i64>(args),
        _ => regexp_extract_downcast::<i32>(args),
    }
}

fn regexp_extract_downcast<O: OffsetSizeTrait>(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [values_arr, pattern_arr, idx_arr] = take_function_args(RegexpExtract::NAME, args)?;
    let values = values_arr.as_any().downcast_ref::<GenericStringArray<O>>();
    let pattern = string_array_like(pattern_arr);
    let idx = opt_downcast_arg!(idx_arr, Int64Array);

    match (values, pattern.as_deref(), idx.as_ref()) {
        (Some(values), Some(pattern), Some(idx)) => {
            let pattern_len = pattern.len_();
            let idx_len = idx.len();

            // A scalar pattern is compiled when a row first needs it.
            let mut pattern_scalar_opt = None;
            let idx_scalar_opt = (idx_len == 1 && idx.is_valid(0)).then(|| idx.value(0));
            let is_pattern_null = pattern_len == 1 && pattern.is_null_(0);
            let is_idx_null = idx_len == 1 && idx.is_null(0);

            let mut builder = StringBuilder::new();
            // Compile each distinct column pattern once per batch, not per row.
            let mut regex_memo = StrMemo::new();
            for i in 0..args[0].len() {
                let pattern_is_null = if pattern_len == 1 {
                    is_pattern_null
                } else {
                    pattern.is_null_(i)
                };
                let idx_is_null = if idx_len == 1 {
                    is_idx_null
                } else {
                    idx.is_null(i)
                };

                if pattern_is_null || idx_is_null || values.is_null(i) {
                    builder.append_null();
                } else {
                    if pattern_len == 1 && pattern_scalar_opt.is_none() {
                        pattern_scalar_opt =
                            Some(owned_regex(RegexpExtract::NAME, pattern.value_(0)).map(matcher)?);
                    }
                    let (re, groups) = regex_memo.resolve(
                        pattern_scalar_opt.as_ref(),
                        || pattern.value_(i),
                        |p| parse_regex(RegexpExtract::NAME, p).map(matcher),
                    )?;
                    let group_idx = idx_scalar_opt.unwrap_or_else(|| idx.value(i));
                    builder.append_value(extract_first_match(
                        RegexpExtract::NAME,
                        values.value(i),
                        re,
                        &mut groups.borrow_mut(),
                        group_idx,
                    )?);
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(generic_internal_err(
            RegexpExtract::NAME,
            "Could not downcast arguments to arrow arrays",
        )),
    }
}

fn regexp_extract_all_inner(args: &[ArrayRef]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::LargeUtf8 => regexp_extract_all_downcast::<i64>(args),
        _ => regexp_extract_all_downcast::<i32>(args),
    }
}

fn regexp_extract_all_downcast<O: OffsetSizeTrait>(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [values_arr, pattern_arr, idx_arr] = take_function_args(RegexpExtractAll::NAME, args)?;
    let values = values_arr.as_any().downcast_ref::<GenericStringArray<O>>();
    let pattern = string_array_like(pattern_arr);
    let idx = opt_downcast_arg!(idx_arr, Int64Array);

    match (values, pattern.as_deref(), idx.as_ref()) {
        (Some(values), Some(pattern), Some(idx)) => {
            let pattern_len = pattern.len_();
            let idx_len = idx.len();

            // A scalar pattern is compiled when a row first needs it.
            let mut pattern_scalar_opt = None;
            let idx_scalar_opt = (idx_len == 1 && idx.is_valid(0)).then(|| idx.value(0));
            let is_pattern_null = pattern_len == 1 && pattern.is_null_(0);
            let is_idx_null = idx_len == 1 && idx.is_null(0);

            let mut builder = ListBuilder::new(StringBuilder::new());
            // Compile each distinct column pattern once per batch, not per row.
            let mut regex_memo = StrMemo::new();
            for i in 0..args[0].len() {
                let pattern_is_null = if pattern_len == 1 {
                    is_pattern_null
                } else {
                    pattern.is_null_(i)
                };
                let idx_is_null = if idx_len == 1 {
                    is_idx_null
                } else {
                    idx.is_null(i)
                };

                if pattern_is_null || idx_is_null || values.is_null(i) {
                    builder.append_null();
                } else {
                    if pattern_len == 1 && pattern_scalar_opt.is_none() {
                        pattern_scalar_opt = Some(
                            owned_regex(RegexpExtractAll::NAME, pattern.value_(0)).map(matcher)?,
                        );
                    }
                    let (re, groups) = regex_memo.resolve(
                        pattern_scalar_opt.as_ref(),
                        || pattern.value_(i),
                        |p| parse_regex(RegexpExtractAll::NAME, p).map(matcher),
                    )?;
                    let group_idx = idx_scalar_opt.unwrap_or_else(|| idx.value(i));
                    let matches = extract_all_matches(
                        RegexpExtractAll::NAME,
                        values.value(i),
                        re,
                        &mut groups.borrow_mut(),
                        group_idx,
                    )?;
                    builder.append_value(matches);
                }
            }
            let array: ListArray = builder.finish();
            Ok(Arc::new(array))
        }
        _ => Err(generic_internal_err(
            RegexpExtractAll::NAME,
            "Could not downcast arguments to arrow arrays",
        )),
    }
}

fn coerce_regexp_extract_types(
    function_name: &str,
    arg_types: &[DataType],
) -> Result<Vec<DataType>> {
    if !(2..=3).contains(&arg_types.len()) {
        return Err(unsupported_data_types_exec_err(
            function_name,
            "Expected (STRING, STRING) or (STRING, STRING, INT)",
            arg_types,
        ));
    }

    let mut res_types = vec![];
    for i in 0..=1 {
        res_types.push(match arg_types.get(i) {
            Some(DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8) => {
                Ok(arg_types[i].clone())
            }
            Some(DataType::Null) => Ok(DataType::Utf8),
            _ => Err(unsupported_data_types_exec_err(
                function_name,
                "Expected (STRING, STRING) or (STRING, STRING, INT)",
                arg_types,
            )),
        });
    }
    if arg_types.len() == 3 {
        res_types.push(if arg_types[2].is_null() || arg_types[2].is_integer() {
            Ok(DataType::Int64)
        } else {
            Err(unsupported_data_types_exec_err(
                function_name,
                "Expected (STRING, STRING) or (STRING, STRING, INT)",
                arg_types,
            ))
        });
    }
    res_types.into_iter().collect::<Result<Vec<_>>>()
}

trait StringArrayLike {
    fn len_(&self) -> usize;
    fn is_null_(&self, i: usize) -> bool;
    fn value_(&self, i: usize) -> &str;
}

impl<O: OffsetSizeTrait> StringArrayLike for GenericStringArray<O> {
    fn len_(&self) -> usize {
        self.len()
    }
    fn is_null_(&self, i: usize) -> bool {
        self.is_null(i)
    }
    fn value_(&self, i: usize) -> &str {
        self.value(i)
    }
}

fn string_array_like(array: &ArrayRef) -> Option<Box<dyn StringArrayLike + '_>> {
    if let Some(array) = array.as_any().downcast_ref::<GenericStringArray<i32>>() {
        Some(Box::new(array))
    } else {
        array
            .as_any()
            .downcast_ref::<GenericStringArray<i64>>()
            .map(|array| Box::new(array) as Box<dyn StringArrayLike>)
    }
}

impl<T: StringArrayLike + ?Sized> StringArrayLike for &T {
    fn len_(&self) -> usize {
        (**self).len_()
    }
    fn is_null_(&self, i: usize) -> bool {
        (**self).is_null_(i)
    }
    fn value_(&self, i: usize) -> &str {
        (**self).value_(i)
    }
}

/// A compiled pattern with the spans of its matches, which the rows that use the pattern share:
/// making the spans for each row would update the reference counts that every thread matching
/// the pattern shares.
type Matcher = (Arc<JavaRegex>, RefCell<Groups>);

fn matcher(regex: Arc<JavaRegex>) -> Matcher {
    let groups = RefCell::new(regex.groups());
    (regex, groups)
}

fn parse_regex(function_name: &str, pattern: &str) -> Result<Arc<JavaRegex>> {
    JavaRegex::shared(pattern).map_err(|e| generic_exec_err(function_name, &e.to_string()))
}

fn owned_regex(function_name: &str, pattern: &str) -> Result<Arc<JavaRegex>> {
    JavaRegex::owned(pattern).map_err(|e| generic_exec_err(function_name, &e.to_string()))
}

fn validate_group_idx(function_name: &str, group_idx: i64) -> Result<usize> {
    usize::try_from(group_idx).map_err(|_| {
        generic_exec_err(
            function_name,
            &format!("The group index must be non-negative, but got {group_idx}"),
        )
    })
}

/// The text of a group of a match, checking the index against the number of groups.
fn extract_group<'a>(
    function_name: &str,
    value: &'a str,
    groups: &Groups,
    re: &JavaRegex,
    group_idx: usize,
) -> Result<&'a str> {
    let max_group_idx = re.group_count();
    if group_idx > max_group_idx {
        return Err(generic_exec_err(
            function_name,
            &format!("Expects group index between 0 and {max_group_idx}, but got {group_idx}"),
        ));
    }
    Ok(groups
        .get(group_idx)
        .map(|(start, end)| &value[start..end])
        .unwrap_or_default())
}

fn extract_first_match<'a>(
    function_name: &str,
    value: &'a str,
    re: &JavaRegex,
    groups: &mut Groups,
    group_idx: i64,
) -> Result<&'a str> {
    let group_idx = validate_group_idx(function_name, group_idx)?;
    if !re.captures(value, groups)? {
        return Ok("");
    }
    extract_group(function_name, value, groups, re, group_idx)
}

fn extract_all_matches<'a>(
    function_name: &str,
    value: &'a str,
    re: &JavaRegex,
    groups: &mut Groups,
    group_idx: i64,
) -> Result<Vec<Option<&'a str>>> {
    let group_idx = validate_group_idx(function_name, group_idx)?;
    let mut results = Vec::new();
    re.for_each_captures(value, groups, |groups| {
        results.push(Some(extract_group(
            function_name,
            value,
            groups,
            re,
            group_idx,
        )?));
        Ok(())
    })?;
    Ok(results)
}

#[cfg(test)]
#[expect(clippy::expect_used)]
mod tests {
    use datafusion::arrow::array::{Int64Array, ListArray, StringArray};

    use super::*;

    fn strings(values: Vec<Option<&str>>) -> ArrayRef {
        Arc::new(StringArray::from(values))
    }

    /// A pattern supplied as a column selects the regex per row; null patterns
    /// yield null outputs and an invalid pattern in the column errors.
    #[test]
    fn extract_with_column_pattern() -> Result<()> {
        let values = strings(vec![Some("a11b"), Some("a22b"), Some("xyz"), Some("a33b")]);
        let patterns = strings(vec![
            Some("([0-9]+)"),
            Some("([0-9]+)"),
            None,
            Some("([a-z]+)"),
        ]);
        let idx: ArrayRef = Arc::new(Int64Array::from(vec![1i64, 1, 1, 1]));
        let output = regexp_extract_inner(&[values.clone(), patterns, idx.clone()])?;
        let output = output
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string output");
        assert_eq!(output.value(0), "11");
        assert_eq!(output.value(1), "22");
        assert!(output.is_null(2));
        assert_eq!(output.value(3), "a");

        let invalid = strings(vec![Some("("), Some("("), Some("("), Some("(")]);
        assert!(regexp_extract_inner(&[values, invalid, idx]).is_err());
        Ok(())
    }

    #[test]
    fn extract_all_with_column_pattern() -> Result<()> {
        let values = strings(vec![Some("1a2"), Some("3b4"), Some("5c6")]);
        let patterns = strings(vec![Some("[0-9]"), Some("[a-z]"), Some("[0-9]")]);
        let idx: ArrayRef = Arc::new(Int64Array::from(vec![0i64, 0, 0]));
        let output = regexp_extract_all_inner(&[values, patterns, idx])?;
        let output = output
            .as_any()
            .downcast_ref::<ListArray>()
            .expect("list output");
        let digits = output.value(0);
        let digits = digits
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string matches");
        assert_eq!(
            (digits.len(), digits.value(0), digits.value(1)),
            (2, "1", "2")
        );
        let letters = output.value(1);
        let letters = letters
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string matches");
        assert_eq!((letters.len(), letters.value(0)), (1, "b"));
        // Row 2 reuses "[0-9]" after row 0 compiled it: the memoized regex
        // must extract exactly as a fresh compile would.
        let reused = output.value(2);
        let reused = reused
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string matches");
        assert_eq!(
            (reused.len(), reused.value(0), reused.value(1)),
            (2, "5", "6")
        );
        Ok(())
    }
}
