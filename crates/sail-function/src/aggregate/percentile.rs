// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

use datafusion::arrow;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, Float64Array, Int64Array, ListArray, RecordBatch, RecordBatchOptions,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Float64Type, Int64Type, IntervalDayTime, IntervalDayTimeType,
    IntervalMonthDayNano, IntervalMonthDayNanoType, IntervalUnit, IntervalYearMonthType, Schema,
    TimeUnit,
};
use datafusion::common::{HashMap, ScalarValue, exec_err, internal_err, plan_err};
use datafusion::error::Result;
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{Accumulator, AggregateUDFImpl, Signature, Volatility};
use datafusion::physical_expr::PhysicalExpr;
use datafusion_common::DataFusionError;
use datafusion_expr_common::columnar_value::ColumnarValue;
use ordered_float::OrderedFloat;
use sail_common_datafusion::literal::LiteralValue;

/// The exact percentile of a set of values, as Spark's `percentile` computes it.
///
/// It takes the value, a percentage or an array of percentages, and an optional integral
/// frequency, the number of times each row counts. Numbers are read as DOUBLE values and give a
/// DOUBLE result, interpolated linearly between the values around the position; intervals and
/// durations give a result of their own type, truncated to their unit.
#[derive(PartialEq, Eq, Hash)]
pub struct Percentile {
    signature: Signature,
    /// Whether the values are ordered from the largest, as for `percentile_cont` with
    /// `ORDER BY ... DESC`.
    reverse: bool,
}

impl Debug for Percentile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Percentile")
            .field("signature", &self.signature)
            .field("reverse", &self.reverse)
            .finish()
    }
}

impl Default for Percentile {
    fn default() -> Self {
        Self::new()
    }
}

impl Percentile {
    pub fn new() -> Self {
        Self::with_reverse(false)
    }

    pub fn with_reverse(reverse: bool) -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
            reverse,
        }
    }
}

impl AggregateUDFImpl for Percentile {
    fn name(&self) -> &str {
        if self.reverse {
            "percentile_reverse"
        } else {
            "percentile"
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("`return_type` should not be called; `return_field` is used instead")
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef> {
        let [value, percentage, rest @ ..] = arg_fields else {
            return exec_err!(
                "percentile expects 2 or 3 arguments, got {}",
                arg_fields.len()
            );
        };
        match rest {
            [] => {}
            [frequency]
                if frequency.data_type().is_integer()
                    || frequency.data_type() == &DataType::Null => {}
            [frequency] => {
                return plan_err!(
                    "The third parameter of percentile requires the INTEGRAL type, got {}",
                    frequency.data_type()
                );
            }
            _ => {
                return exec_err!(
                    "percentile expects 2 or 3 arguments, got {}",
                    arg_fields.len()
                );
            }
        }
        let output_type = match value.data_type() {
            DataType::Boolean => {
                return plan_err!("percentile requires a numeric or interval value, got BOOLEAN");
            }
            data_type @ (DataType::Interval(_) | DataType::Duration(_)) => data_type.clone(),
            _ => DataType::Float64,
        };
        // An array of percentages gives an array of results whose elements are never NULL.
        let data_type = match percentage.data_type() {
            DataType::List(_) => {
                DataType::List(Arc::new(Field::new_list_field(output_type, false)))
            }
            _ => output_type,
        };
        Ok(Arc::new(Field::new(self.name(), data_type, true)))
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let data_type = acc_args.exprs[0].data_type(acc_args.schema)?;
        let Some(percentage) = acc_args.exprs.get(1) else {
            return exec_err!("percentile() requires a second argument (percentile value)");
        };
        let (percentiles, array) = match extract_percentiles_array(percentage) {
            Ok(percentiles) => (percentiles, true),
            Err(_) => {
                let percentile = extract_literal(percentage).map_err(|e| {
                    DataFusionError::Execution(format!(
                        "Failed to extract percentile value in percentile(): {e}"
                    ))
                })?;
                (vec![percentile], false)
            }
        };
        if let Some(percentile) = percentiles.iter().find(|p| !(0.0..=1.0).contains(*p)) {
            return exec_err!("Percentile value {percentile} is out of range [0.0, 1.0]");
        }
        let distinct = acc_args.is_distinct;
        match data_type {
            DataType::Interval(_) | DataType::Duration(_) => Ok(Box::new(
                PercentileAccumulator::new(
                    IntervalInput { data_type },
                    percentiles,
                    array,
                    distinct,
                )
                .reversed(self.reverse),
            )),
            _ => Ok(Box::new(
                PercentileAccumulator::new(DoubleInput, percentiles, array, distinct)
                    .reversed(self.reverse),
            )),
        }
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let value_type = match args.input_fields[0].data_type() {
            DataType::Interval(_) | DataType::Duration(_) => DataType::Int64,
            _ => DataType::Float64,
        };
        let list = |data_type| DataType::List(Arc::new(Field::new_list_field(data_type, true)));
        Ok(vec![
            Field::new("values", list(value_type), true).into(),
            Field::new("counts", list(DataType::Int64), true).into(),
        ])
    }
}

/// The values a percentile reads, and the type of its result.
trait Input: Debug + Send + Sync + 'static {
    /// A value, ordered as Spark sorts it.
    type Key: Copy + Eq + Hash + Ord + Debug + Send + Sync + 'static;

    /// The type of the result for one percentage.
    fn output_type(&self) -> DataType;
    fn read(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>>;
    fn read_state(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>>;
    fn write_state(&self, keys: &[Self::Key]) -> ArrayRef;
    /// The value as a DISTINCT aggregate groups it.
    fn distinct(&self, key: Self::Key) -> Self::Key;
    fn to_f64(&self, key: Self::Key) -> f64;
    fn output(&self, value: f64) -> Result<ScalarValue>;
}

/// Numbers, which Spark reads as DOUBLE values. NaN sorts after every other value, and `-0.0`
/// equals `0.0`.
#[derive(Debug)]
struct DoubleInput;

impl Input for DoubleInput {
    type Key = OrderedFloat<f64>;

    fn output_type(&self) -> DataType {
        DataType::Float64
    }

    fn read(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>> {
        let array = arrow::compute::cast(array, &DataType::Float64)?;
        Ok(array
            .as_primitive::<Float64Type>()
            .iter()
            .map(|value| value.map(OrderedFloat))
            .collect())
    }

    fn read_state(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>> {
        self.read(array)
    }

    fn write_state(&self, keys: &[Self::Key]) -> ArrayRef {
        Arc::new(Float64Array::from_iter_values(keys.iter().map(|key| key.0)))
    }

    fn distinct(&self, key: Self::Key) -> Self::Key {
        if key.0 == 0.0 {
            OrderedFloat(0.0)
        } else if key.0.is_nan() {
            OrderedFloat(f64::NAN)
        } else {
            key
        }
    }

    fn to_f64(&self, key: Self::Key) -> f64 {
        key.0
    }

    fn output(&self, value: f64) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(Some(value)))
    }
}

/// Intervals and durations, read as a number of their smallest unit. The result is truncated to
/// that unit, as Spark does.
#[derive(Debug)]
struct IntervalInput {
    data_type: DataType,
}

const MILLIS_PER_DAY: i64 = 86_400_000;
const NANOS_PER_DAY: i64 = 86_400_000_000_000;
/// A month is 30 days when a calendar interval is read as a number.
const NANOS_PER_MONTH: i64 = 30 * NANOS_PER_DAY;

impl Input for IntervalInput {
    type Key = i64;

    fn output_type(&self) -> DataType {
        self.data_type.clone()
    }

    fn read(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>> {
        let values = match array.data_type() {
            DataType::Interval(IntervalUnit::YearMonth) => array
                .as_primitive::<IntervalYearMonthType>()
                .iter()
                .map(|value| value.map(i64::from))
                .collect(),
            DataType::Interval(IntervalUnit::DayTime) => array
                .as_primitive::<IntervalDayTimeType>()
                .iter()
                .map(|value| value.map(|v| v.days as i64 * MILLIS_PER_DAY + v.milliseconds as i64))
                .collect(),
            DataType::Interval(IntervalUnit::MonthDayNano) => array
                .as_primitive::<IntervalMonthDayNanoType>()
                .iter()
                .map(|value| {
                    value.map(|v| {
                        v.months as i64 * NANOS_PER_MONTH
                            + v.days as i64 * NANOS_PER_DAY
                            + v.nanoseconds
                    })
                })
                .collect(),
            DataType::Duration(_) => {
                let array = arrow::compute::cast(array, &DataType::Int64)?;
                array.as_primitive::<Int64Type>().iter().collect()
            }
            other => return exec_err!("percentile does not support values of type {other}"),
        };
        Ok(values)
    }

    fn read_state(&self, array: &ArrayRef) -> Result<Vec<Option<Self::Key>>> {
        Ok(array.as_primitive::<Int64Type>().iter().collect())
    }

    fn write_state(&self, keys: &[Self::Key]) -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(keys.iter().copied()))
    }

    fn distinct(&self, key: Self::Key) -> Self::Key {
        key
    }

    fn to_f64(&self, key: Self::Key) -> f64 {
        key as f64
    }

    fn output(&self, value: f64) -> Result<ScalarValue> {
        // `as` truncates toward zero, as Spark converts the interpolated value.
        let value = value as i64;
        let scalar = match &self.data_type {
            DataType::Interval(IntervalUnit::YearMonth) => {
                ScalarValue::IntervalYearMonth(Some(value as i32))
            }
            DataType::Interval(IntervalUnit::DayTime) => {
                ScalarValue::IntervalDayTime(Some(IntervalDayTime {
                    days: (value / MILLIS_PER_DAY) as i32,
                    milliseconds: (value % MILLIS_PER_DAY) as i32,
                }))
            }
            DataType::Interval(IntervalUnit::MonthDayNano) => {
                let remainder = value % NANOS_PER_MONTH;
                ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNano {
                    months: (value / NANOS_PER_MONTH) as i32,
                    days: (remainder / NANOS_PER_DAY) as i32,
                    nanoseconds: remainder % NANOS_PER_DAY,
                }))
            }
            DataType::Duration(TimeUnit::Second) => ScalarValue::DurationSecond(Some(value)),
            DataType::Duration(TimeUnit::Millisecond) => {
                ScalarValue::DurationMillisecond(Some(value))
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                ScalarValue::DurationMicrosecond(Some(value))
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                ScalarValue::DurationNanosecond(Some(value))
            }
            other => return exec_err!("percentile does not support values of type {other}"),
        };
        Ok(scalar)
    }
}

/// Counts the values of the rows by their frequency, the optional third argument, and computes
/// the percentiles over them as Spark does.
#[derive(Debug)]
struct PercentileAccumulator<I: Input> {
    input: I,
    percentiles: Vec<f64>,
    /// Whether the result is an array, for an array of percentages.
    array: bool,
    /// The count of each value.
    counts: HashMap<I::Key, u64>,
    /// With DISTINCT, the distinct pairs of a value and a frequency, which Spark counts once each.
    distinct: Option<HashSet<(I::Key, u64)>>,
    /// Whether the positions are counted from the largest value.
    reverse: bool,
}

impl<I: Input> PercentileAccumulator<I> {
    fn new(input: I, percentiles: Vec<f64>, array: bool, distinct: bool) -> Self {
        Self {
            input,
            percentiles,
            array,
            counts: HashMap::new(),
            distinct: distinct.then(HashSet::new),
            reverse: false,
        }
    }

    fn reversed(self, reverse: bool) -> Self {
        Self { reverse, ..self }
    }

    /// The value and frequency of each row that counts: a row whose value or frequency is NULL,
    /// or whose frequency is 0, does not count.
    fn rows(&self, values: &[ArrayRef]) -> Result<Vec<(I::Key, u64)>> {
        let Some(array) = values.first() else {
            return Ok(vec![]);
        };
        let keys = self.input.read(array)?;
        let Some(frequencies) = values.get(2) else {
            return Ok(keys.into_iter().flatten().map(|key| (key, 1)).collect());
        };
        let frequencies = arrow::compute::cast(frequencies, &DataType::Int64)?;
        let mut rows = Vec::with_capacity(keys.len());
        for (key, frequency) in keys
            .into_iter()
            .zip(frequencies.as_primitive::<Int64Type>().iter())
        {
            let (Some(key), Some(frequency)) = (key, frequency) else {
                continue;
            };
            match u64::try_from(frequency) {
                Ok(0) => {}
                Ok(frequency) => rows.push((key, frequency)),
                Err(_) => {
                    return exec_err!(
                        "Found the negative value in the frequency of percentile: {frequency}, but expected a positive integral value"
                    );
                }
            }
        }
        Ok(rows)
    }

    fn add(&mut self, key: I::Key, count: u64) {
        match &mut self.distinct {
            Some(pairs) => {
                pairs.insert((self.input.distinct(key), count));
            }
            None => *self.counts.entry(key).or_insert(0) += count,
        }
    }

    fn output_type(&self) -> DataType {
        let output_type = self.input.output_type();
        if self.array {
            DataType::List(Arc::new(Field::new_list_field(output_type, false)))
        } else {
            output_type
        }
    }
}

impl<I: Input> Accumulator for PercentileAccumulator<I> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        for (key, count) in self.rows(values)? {
            self.add(key, count);
        }
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if self.distinct.is_some() {
            return internal_err!("percentile with DISTINCT does not retract rows");
        }
        for (key, count) in self.rows(values)? {
            if let Some(current) = self.counts.get_mut(&key) {
                *current = current.saturating_sub(count);
                if *current == 0 {
                    self.counts.remove(&key);
                }
            }
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        self.distinct.is_none()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let mut entries: Vec<(I::Key, u64)> = match &self.distinct {
            Some(pairs) => {
                let mut counts = HashMap::<I::Key, u64>::new();
                for &(key, count) in pairs {
                    *counts.entry(key).or_insert(0) += count;
                }
                counts.into_iter().collect()
            }
            None => self
                .counts
                .iter()
                .map(|(&key, &count)| (key, count))
                .collect(),
        };
        // Spark's percentile is NULL with no values or an empty array of percentages.
        if entries.is_empty() || self.percentiles.is_empty() {
            return ScalarValue::try_from(&self.output_type());
        }
        entries.sort_unstable_by_key(|(key, _)| *key);
        if self.reverse {
            entries.reverse();
        }
        let results = spark_percentiles(&entries, &self.percentiles, |key| self.input.to_f64(key))
            .into_iter()
            .map(|value| self.input.output(value))
            .collect::<Result<Vec<_>>>()?;
        match (self.array, results.as_slice()) {
            (true, _) => Ok(ScalarValue::List(ScalarValue::new_list(
                &results,
                &self.input.output_type(),
                false,
            ))),
            (false, [result]) => Ok(result.clone()),
            (false, _) => internal_err!("percentile expects one result for one percentage"),
        }
    }

    fn size(&self) -> usize {
        let entry = size_of::<(I::Key, u64)>();
        size_of_val(self)
            + self.counts.capacity() * entry
            + self
                .distinct
                .as_ref()
                .map_or(0, |pairs| pairs.capacity() * entry)
            + self.percentiles.capacity() * size_of::<f64>()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let (keys, counts): (Vec<_>, Vec<_>) = match &self.distinct {
            Some(pairs) => pairs.iter().copied().unzip(),
            None => self
                .counts
                .iter()
                .map(|(&key, &count)| (key, count))
                .unzip(),
        };
        let counts = Int64Array::from_iter_values(counts.into_iter().map(|count| count as i64));
        Ok(vec![
            single_list(self.input.write_state(&keys)),
            single_list(Arc::new(counts)),
        ])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let [keys, counts] = states else {
            return internal_err!("percentile expects 2 state arrays, got {}", states.len());
        };
        let (keys, counts) = (keys.as_list::<i32>(), counts.as_list::<i32>());
        for row in 0..keys.len() {
            if keys.is_null(row) || counts.is_null(row) {
                continue;
            }
            let row_keys = self.input.read_state(&keys.value(row))?;
            let row_counts = counts.value(row);
            for (key, count) in row_keys
                .into_iter()
                .zip(row_counts.as_primitive::<Int64Type>().iter())
            {
                if let (Some(key), Some(count)) = (key, count) {
                    self.add(key, count as u64);
                }
            }
        }
        Ok(())
    }
}

/// A list scalar of one row that holds the values.
fn single_list(values: ArrayRef) -> ScalarValue {
    ScalarValue::List(Arc::new(ListArray::new(
        Arc::new(Field::new_list_field(values.data_type().clone(), true)),
        OffsetBuffer::from_lengths([values.len()]),
        values,
        None,
    )))
}

/// The percentiles of ordered values with their counts, as Spark 4 computes them: the value at
/// the position `(n - 1) * percentile`, or between two values, `lower + fraction * (higher - lower)`.
fn spark_percentiles<K: Copy + Eq>(
    entries: &[(K, u64)],
    percentiles: &[f64],
    to_f64: impl Fn(K) -> f64,
) -> Vec<f64> {
    let mut cumulative = Vec::with_capacity(entries.len());
    let mut total = 0u64;
    for (_, count) in entries {
        total += count;
        cumulative.push(total);
    }
    // The value at a position counted from 0: the first whose cumulative count exceeds it.
    let key_at = |position: u64| {
        let index = cumulative.partition_point(|&count| count <= position);
        entries[index.min(entries.len() - 1)].0
    };
    percentiles
        .iter()
        .map(|&percentile| {
            let position = (total - 1) as f64 * percentile;
            let (lower, higher) = (position.floor(), position.ceil());
            let lower_key = key_at(lower as u64);
            if lower == higher {
                return to_f64(lower_key);
            }
            let higher_key = key_at(higher as u64);
            if lower_key == higher_key {
                return to_f64(lower_key);
            }
            let lower_value = to_f64(lower_key);
            lower_value + (position - lower) * (to_f64(higher_key) - lower_value)
        })
        .collect()
}

/// Extract an array of f64 percentile values from a PhysicalExpr
fn extract_percentiles_array(expr: &Arc<dyn PhysicalExpr>) -> Result<Vec<f64>, DataFusionError> {
    // Create empty batch to evaluate the physical expression
    let fields: Vec<Field> = vec![];
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new_with_options(
        schema,
        vec![],
        &RecordBatchOptions::default().with_row_count(Some(1)),
    )?;

    // Evaluate the expression to get a scalar value
    let col_val = expr.evaluate(&batch).map_err(|e| {
        DataFusionError::Execution(format!("Failed to evaluate percentile expression: {e}"))
    })?;

    let scalar = match col_val {
        ColumnarValue::Scalar(s) => s,
        ColumnarValue::Array(arr) => {
            if arr.is_empty() {
                return Err(DataFusionError::Execution(
                    "Cannot extract percentile from empty array".into(),
                ));
            }
            ScalarValue::try_from_array(arr.as_ref(), 0)?
        }
    };

    // Extract array of percentiles
    match scalar {
        ScalarValue::List(arr) => {
            if arr.is_empty() {
                return Err(DataFusionError::Execution(
                    "Percentiles array cannot be empty".into(),
                ));
            }

            // Get the values array from the ListArray
            let values = arr.values();

            // Use values.len() instead of arr.len() to get the number of elements in the list
            let mut percentiles = Vec::with_capacity(values.len());
            for i in 0..values.len() {
                // Check if this element is null in the values array
                if values.is_null(i) {
                    return Err(DataFusionError::Execution(format!(
                        "Percentiles array element at index {i} is NULL"
                    )));
                }

                // Extract the scalar value directly from the values array
                let val_scalar = ScalarValue::try_from_array(values.as_ref(), i).map_err(|e| {
                    DataFusionError::Execution(format!(
                        "Failed to extract array element at index {i}: {e}"
                    ))
                })?;

                let percentile = scalar_to_f64(&val_scalar).map_err(|e| {
                    DataFusionError::Execution(format!(
                        "Failed to convert array element at index {i} (value: {val_scalar:?}) to f64: {e}"
                    ))
                })?;
                percentiles.push(percentile);
            }
            Ok(percentiles)
        }
        other => Err(DataFusionError::Execution(format!(
            "Expected List type for percentiles array, got: {other:?}"
        ))),
    }
}

/// Convert a ScalarValue to f64 (helper for percentile extraction)
fn scalar_to_f64(scalar: &ScalarValue) -> Result<f64, DataFusionError> {
    let percentile: f64 = match scalar {
        ScalarValue::Float64(Some(v)) => *v,
        ScalarValue::Float32(Some(v)) => *v as f64,
        ScalarValue::Float16(Some(v)) => f64::from(*v),
        ScalarValue::Int8(_)
        | ScalarValue::Int16(_)
        | ScalarValue::Int32(_)
        | ScalarValue::Int64(_)
        | ScalarValue::UInt8(_)
        | ScalarValue::UInt16(_)
        | ScalarValue::UInt32(_)
        | ScalarValue::UInt64(_) => {
            let int_val = LiteralValue(scalar).try_to_i64().map_err(|e| {
                DataFusionError::Execution(format!(
                    "Cannot convert percentile literal {:?} to integer: {}",
                    scalar, e
                ))
            })?;
            int_val as f64
        }
        ScalarValue::Decimal128(Some(v), _precision, scale) => {
            (*v as f64) / 10f64.powi(*scale as i32)
        }
        _ => {
            return Err(DataFusionError::Execution(format!(
                "Cannot convert percentile literal {:?} to f64",
                scalar
            )));
        }
    };
    Ok(percentile)
}

/// Extract a literal f64 value from a PhysicalExpr (for percentile parameter)
fn extract_literal(expr: &Arc<dyn PhysicalExpr>) -> Result<f64, DataFusionError> {
    // Create empty batch to evaluate the physical expression
    let fields: Vec<Field> = vec![];
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new_with_options(
        schema,
        vec![],
        &RecordBatchOptions::default().with_row_count(Some(1)),
    )?;

    // Evaluate the expression to get a scalar value
    let col_val = expr.evaluate(&batch)?;
    let scalar = match col_val {
        ColumnarValue::Scalar(s) => s,
        ColumnarValue::Array(arr) => ScalarValue::try_from_array(arr.as_ref(), 0)?,
    };

    // Check if it's a List first - this should be handled by extract_percentiles_array
    if matches!(scalar, ScalarValue::List(_)) {
        return Err(DataFusionError::Execution(
            "Array of percentiles detected but not properly handled. Use array syntax: percentile(col, array(0.25, 0.5, 0.75))".into()
        ));
    }

    // Use helper function to convert to f64
    scalar_to_f64(&scalar)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accumulate<I: Input>(
        accumulator: &mut PercentileAccumulator<I>,
        values: ArrayRef,
        frequencies: Option<Vec<Option<i64>>>,
    ) -> Result<()> {
        let percentage: ArrayRef = Arc::new(Float64Array::from(vec![0.5; values.len()]));
        let mut batch = vec![values, percentage];
        if let Some(frequencies) = frequencies {
            batch.push(Arc::new(Int64Array::from(frequencies)));
        }
        accumulator.update_batch(&batch)
    }

    fn numbers(values: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    #[test]
    fn percentiles_count_rows_by_frequency() -> Result<()> {
        let values = numbers(vec![Some(1), Some(1), Some(1), Some(2), Some(10), None]);
        let mut plain = PercentileAccumulator::new(DoubleInput, vec![0.5], false, false);
        accumulate(&mut plain, Arc::clone(&values), None)?;
        assert_eq!(plain.evaluate()?, ScalarValue::Float64(Some(1.0)));

        // A NULL or zero frequency leaves the row out, as a NULL value does.
        let frequencies = vec![Some(3), Some(0), None, Some(2), Some(1), Some(5)];
        let mut weighted = PercentileAccumulator::new(DoubleInput, vec![0.5], false, false);
        accumulate(&mut weighted, Arc::clone(&values), Some(frequencies))?;
        assert_eq!(weighted.evaluate()?, ScalarValue::Float64(Some(1.5)));

        let mut negative = PercentileAccumulator::new(DoubleInput, vec![0.5], false, false);
        assert!(accumulate(&mut negative, values, Some(vec![Some(-1); 6])).is_err());

        // Counts are kept per value, so a large frequency takes no memory per row.
        let mut large = PercentileAccumulator::new(DoubleInput, vec![0.5, 1.0], true, false);
        let frequencies = vec![Some(3_000_000_000), Some(1), Some(3_000_000_000)];
        accumulate(
            &mut large,
            numbers(vec![Some(1), Some(2), Some(5)]),
            Some(frequencies),
        )?;
        assert_eq!(
            large.evaluate()?,
            ScalarValue::List(ScalarValue::new_list(
                &[
                    ScalarValue::Float64(Some(2.0)),
                    ScalarValue::Float64(Some(5.0))
                ],
                &DataType::Float64,
                false,
            ))
        );
        Ok(())
    }

    #[test]
    fn distinct_percentiles_count_each_pair_once() -> Result<()> {
        let mut first = PercentileAccumulator::new(DoubleInput, vec![0.5], false, true);
        accumulate(&mut first, numbers(vec![Some(1), Some(1), Some(1)]), None)?;
        let mut second = PercentileAccumulator::new(DoubleInput, vec![0.5], false, true);
        accumulate(&mut second, numbers(vec![Some(1), Some(2), Some(10)]), None)?;
        let state = first
            .state()?
            .into_iter()
            .map(|value| value.to_array())
            .collect::<Result<Vec<_>>>()?;
        second.merge_batch(&state)?;
        assert_eq!(second.evaluate()?, ScalarValue::Float64(Some(2.0)));

        let zeros: ArrayRef = Arc::new(Float64Array::from(vec![-0.0, 0.0, f64::NAN, 1.0]));
        let mut signed = PercentileAccumulator::new(DoubleInput, vec![0.0, 1.0], true, true);
        accumulate(&mut signed, zeros, None)?;
        let ScalarValue::List(result) = signed.evaluate()? else {
            return internal_err!("expected a list");
        };
        let result = result.value(0);
        let result = result.as_primitive::<Float64Type>();
        assert!(result.value(0) == 0.0 && result.value(0).is_sign_positive());
        assert!(result.value(1).is_nan());
        Ok(())
    }

    #[test]
    fn interval_percentiles_truncate_to_the_unit() -> Result<()> {
        let input = IntervalInput {
            data_type: DataType::Interval(IntervalUnit::YearMonth),
        };
        let mut accumulator = PercentileAccumulator::new(input, vec![0.5], false, false);
        let months: ArrayRef = Arc::new(arrow::array::IntervalYearMonthArray::from(vec![1, 2]));
        accumulate(&mut accumulator, months, None)?;
        assert_eq!(
            accumulator.evaluate()?,
            ScalarValue::IntervalYearMonth(Some(1))
        );
        Ok(())
    }

    #[test]
    fn sliding_percentiles_retract_weighted_rows() -> Result<()> {
        let mut accumulator = PercentileAccumulator::new(DoubleInput, vec![0.5], false, false);
        accumulate(
            &mut accumulator,
            numbers(vec![Some(1), Some(3)]),
            Some(vec![Some(2), Some(1)]),
        )?;
        assert_eq!(accumulator.evaluate()?, ScalarValue::Float64(Some(1.0)));
        let percentage: ArrayRef = Arc::new(Float64Array::from(vec![0.5]));
        let frequency: ArrayRef = Arc::new(Int64Array::from(vec![2]));
        accumulator.retract_batch(&[numbers(vec![Some(1)]), percentage, frequency])?;
        assert_eq!(accumulator.evaluate()?, ScalarValue::Float64(Some(3.0)));
        Ok(())
    }
}
