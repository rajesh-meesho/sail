// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, Int32Builder, NullArray, UInt64Array, make_array, new_null_array,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::compute::{CastOptions, cast_with_options, take_arrays};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Result, exec_datafusion_err, exec_err};
use datafusion_expr::{
    ColumnarValue, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs, HigherOrderSignature,
    HigherOrderUDFImpl, LambdaParametersProgress, ValueOrLambda, Volatility,
};

use crate::scalar::string::java_regex::{Patterns, Strings};
use crate::scalar::utils::lambda::{evaluate_lambda_rows, scatter_active_rows};

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpInstr {
    signature: HigherOrderSignature,
    ansi_mode: bool,
}

impl RegexpInstr {
    pub fn new(ansi_mode: bool) -> Self {
        Self {
            signature: HigherOrderSignature::variadic_any(Volatility::Immutable),
            ansi_mode,
        }
    }

    pub fn ansi_mode(&self) -> bool {
        self.ansi_mode
    }
}

impl HigherOrderUDFImpl for RegexpInstr {
    fn name(&self) -> &str {
        "spark_regexp_instr"
    }

    fn signature(&self) -> &HigherOrderSignature {
        &self.signature
    }

    fn lambda_parameters(
        &self,
        _step: usize,
        fields: &[ValueOrLambda<FieldRef, Option<FieldRef>>],
    ) -> Result<LambdaParametersProgress> {
        regexp_instr_arguments(fields)?;
        Ok(LambdaParametersProgress::Complete(vec![vec![Arc::new(
            Field::new("", DataType::Null, true),
        )]]))
    }

    fn return_field_from_args(&self, args: HigherOrderReturnFieldArgs) -> Result<FieldRef> {
        let (string, pattern, index) = regexp_instr_arguments(args.arg_fields)?;
        let nullable = string.is_nullable()
            || pattern.is_nullable()
            || index.is_nullable()
            || index.data_type().is_string();
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, nullable)))
    }

    fn short_circuits(&self) -> bool {
        true
    }

    fn invoke_with_args(&self, args: HigherOrderFunctionArgs) -> Result<ColumnarValue> {
        let (string, pattern, index) = regexp_instr_arguments(&args.args)?;
        let string = string.to_array(args.number_rows)?;
        let pattern = pattern.to_array(args.number_rows)?;
        let nulls = NullBuffer::union(string.nulls(), pattern.nulls());
        let active_rows = if nulls.as_ref().is_none_or(|nulls| nulls.null_count() == 0) {
            None
        } else {
            Some(
                (0..args.number_rows)
                    .filter(|row| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(*row)))
                    .map(|row| {
                        u64::try_from(row).map_err(|_| {
                            exec_datafusion_err!("regexp_instr row index does not fit in u64")
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        };
        if args.number_rows == 0 || active_rows.as_ref().is_some_and(Vec::is_empty) {
            return Ok(ColumnarValue::Array(new_null_array(
                args.return_type(),
                args.number_rows,
            )));
        }

        // Convert the index only where both evaluated search arguments are non-null.
        let index = if let Some(rows) = &active_rows {
            evaluate_lambda_rows(index, rows)?
        } else {
            let dummy = || Ok(Arc::new(NullArray::new(args.number_rows)) as _);
            index
                .evaluate(&[&dummy], |arrays| Ok(arrays.to_vec()))?
                .into_array(args.number_rows)?
        };
        let index = if self.ansi_mode {
            cast_with_options(
                index.as_ref(),
                &DataType::Int32,
                &CastOptions {
                    safe: false,
                    ..Default::default()
                },
            )?
        } else {
            index
        };
        let search = if let Some(rows) = &active_rows {
            take_arrays(&[string, pattern], &UInt64Array::from(rows.clone()), None)?
        } else {
            vec![string, pattern]
        };
        let [string, pattern] = search.as_slice() else {
            return exec_err!("regexp_instr requires two search arguments");
        };
        let string = make_array(
            string
                .to_data()
                .into_builder()
                .nulls(index.logical_nulls())
                .build()?,
        );
        let result = match_positions(&string, pattern)?;
        let result = match active_rows {
            Some(rows) => scatter_active_rows(result, &rows, args.number_rows)?,
            None => result,
        };
        Ok(ColumnarValue::Array(result))
    }
}

/// The position of the first match in each row, counted from 1 in characters, or 0 when nothing
/// matches.
fn match_positions(string: &ArrayRef, pattern: &ArrayRef) -> Result<ArrayRef> {
    let strings = Strings::try_new(string)?;
    let pattern = ColumnarValue::Array(Arc::clone(pattern));
    let mut patterns = Patterns::try_new(&pattern)?;
    let mut builder = Int32Builder::with_capacity(string.len());
    for row in 0..string.len() {
        // The pattern of a row is compiled only when the other arguments are not null.
        let Some(value) = strings.get(row) else {
            builder.append_null();
            continue;
        };
        let Some(regex) = patterns.get(row)? else {
            builder.append_null();
            continue;
        };
        let position = match regex.find(value)? {
            Some((start, _)) => value[..start].chars().count() + 1,
            None => 0,
        };
        builder.append_value(
            i32::try_from(position)
                .map_err(|_| exec_datafusion_err!("regexp_instr position does not fit in INT"))?,
        );
    }
    Ok(Arc::new(builder.finish()))
}

fn regexp_instr_arguments<V, L>(args: &[ValueOrLambda<V, L>]) -> Result<(&V, &V, &L)> {
    match args {
        [
            ValueOrLambda::Value(string),
            ValueOrLambda::Value(pattern),
            ValueOrLambda::Lambda(index),
        ] => Ok((string, pattern, index)),
        _ => exec_err!("regexp_instr requires two search arguments and an index lambda"),
    }
}
