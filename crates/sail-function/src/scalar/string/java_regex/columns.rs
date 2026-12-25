// SPDX-License-Identifier: Apache-2.0

//! Access to the string and pattern arguments of the regular expression functions.

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray};
use datafusion::arrow::datatypes::DataType;
use datafusion_common::{Result, ScalarValue, exec_err};
use datafusion_expr::ColumnarValue;

use super::JavaRegex;
use crate::scalar::string::utils::memo::StrMemo;

/// The values of a `Utf8`, `LargeUtf8` or `Utf8View` array, or of a `Null` array.
pub(crate) enum Strings<'a> {
    Null,
    Utf8(&'a datafusion::arrow::array::StringArray),
    LargeUtf8(&'a datafusion::arrow::array::LargeStringArray),
    Utf8View(&'a datafusion::arrow::array::StringViewArray),
}

impl<'a> Strings<'a> {
    pub(crate) fn try_new(array: &'a ArrayRef) -> Result<Self> {
        match array.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(array.as_string::<i32>())),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(array.as_string::<i64>())),
            DataType::Utf8View => Ok(Self::Utf8View(array.as_string_view())),
            DataType::Null => Ok(Self::Null),
            other => exec_err!("expected a string array, got {other}"),
        }
    }

    pub(crate) fn get(&self, index: usize) -> Option<&'a str> {
        match self {
            Self::Null => None,
            Self::Utf8(array) => array.is_valid(index).then(|| array.value(index)),
            Self::LargeUtf8(array) => array.is_valid(index).then(|| array.value(index)),
            Self::Utf8View(array) => array.is_valid(index).then(|| array.value(index)),
        }
    }
}

/// The expressions of a pattern argument: one for a scalar pattern, with match caches of its
/// own, or one per distinct pattern of a column, shared with other threads. A pattern is
/// compiled when a row first needs it, so an invalid pattern raises only for rows whose other
/// arguments are not null, as in Spark.
pub(crate) enum Patterns<'a> {
    Scalar(Option<&'a str>, Option<Arc<JavaRegex>>),
    Column(Strings<'a>, StrMemo<'a, Arc<JavaRegex>>),
}

impl<'a> Patterns<'a> {
    pub(crate) fn try_new(value: &'a ColumnarValue) -> Result<Self> {
        match value {
            ColumnarValue::Scalar(scalar) => match scalar {
                ScalarValue::Utf8(pattern)
                | ScalarValue::LargeUtf8(pattern)
                | ScalarValue::Utf8View(pattern) => Ok(Self::Scalar(pattern.as_deref(), None)),
                ScalarValue::Null => Ok(Self::Scalar(None, None)),
                other => exec_err!("expected a string pattern, got {}", other.data_type()),
            },
            ColumnarValue::Array(array) => {
                Ok(Self::Column(Strings::try_new(array)?, StrMemo::new()))
            }
        }
    }

    /// The expression for a row, or `None` for a null pattern.
    pub(crate) fn get(&mut self, index: usize) -> Result<Option<&JavaRegex>> {
        match self {
            Self::Scalar(None, _) => Ok(None),
            Self::Scalar(Some(pattern), regex) => {
                if regex.is_none() {
                    *regex = Some(JavaRegex::owned(pattern)?);
                }
                Ok(regex.as_deref())
            }
            Self::Column(patterns, memo) => match patterns.get(index) {
                Some(pattern) => memo
                    .get_or_try_insert_ref(pattern, JavaRegex::shared)
                    .map(|regex| Some(regex.as_ref())),
                None => Ok(None),
            },
        }
    }
}

/// Coerces string arguments to a string type and integer arguments to `Int32`.
pub(crate) fn coerce_arguments(
    name: &str,
    arg_types: &[DataType],
    strings: usize,
    integers: usize,
) -> Result<Vec<DataType>> {
    if !(strings..=strings + integers).contains(&arg_types.len()) {
        return datafusion_common::plan_err!(
            "{name} expects {strings} to {} arguments, got {}",
            strings + integers,
            arg_types.len()
        );
    }
    arg_types
        .iter()
        .enumerate()
        .map(|(i, data_type)| match data_type {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View if i < strings => {
                Ok(data_type.clone())
            }
            DataType::Null if i < strings => Ok(DataType::Utf8),
            DataType::Null => Ok(DataType::Int32),
            t if i >= strings && t.is_integer() => Ok(DataType::Int32),
            t => datafusion_common::plan_err!("{name} does not accept an argument of type {t}"),
        })
        .collect()
}

/// The number of rows to evaluate, and whether every argument is a scalar, in which case one
/// row is evaluated and the result is a scalar.
pub(crate) fn rows(args: &[ColumnarValue], number_rows: usize) -> (usize, bool) {
    let scalar = args.iter().all(|a| matches!(a, ColumnarValue::Scalar(_)));
    (if scalar { 1 } else { number_rows }, scalar)
}

pub(crate) fn finish(result: ArrayRef, scalar: bool) -> Result<ColumnarValue> {
    if scalar {
        Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
            &result, 0,
        )?))
    } else {
        Ok(ColumnarValue::Array(result))
    }
}
