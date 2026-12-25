// SPDX-License-Identifier: Apache-2.0
// SPDX-FileComment: Credit: https://github.com/apache/datafusion/blob/70f2ed01b8392127fa0eb4f1fb5e57869c42ecfa/datafusion/functions-aggregate/src/approx_percentile_cont.rs

use std::collections::HashSet;
use std::fmt::Debug;
use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, Float64Array, ListArray,
    PrimitiveArray, RecordBatch, RecordBatchOptions, UInt64Array, new_empty_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::filter;
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, Decimal128Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Field, FieldRef,
    Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, IntervalUnit,
    IntervalYearMonthType, Schema, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::metadata::FieldMetadata;
use datafusion_common::{
    Result, ScalarValue, downcast_value, internal_datafusion_err, internal_err,
    plan_datafusion_err, plan_err,
};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::utils::{AggregateOrderSensitivity, format_state_name};
use datafusion_expr::{
    Accumulator, AggregateUDFImpl, ColumnarValue, EmitTo, GroupsAccumulator, Signature, Volatility,
};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};
use sail_common_datafusion::metadata::type_metadata;

use crate::aggregate::utils::quantile_summary::{QuantileSummary, Sample, SummaryValue};

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ApproxPercentileCont {
    signature: Signature,
}

impl Default for ApproxPercentileCont {
    fn default() -> Self {
        Self::new()
    }
}

impl ApproxPercentileCont {
    /// Create a new [`ApproxPercentileCont`] aggregate function.
    pub fn new() -> Self {
        let signature = Signature::user_defined(Volatility::Immutable);
        Self { signature }
    }

    fn parameters(&self, args: &AccumulatorArgs) -> Result<Parameters> {
        let percentage = get_parameter(&args.exprs[1])?;
        let percentiles = match percentage {
            ScalarValue::List(array) if !array.is_null(0) => {
                let values = array.value(0);
                let values = downcast_value!(values, Float64Array);
                if values.null_count() != 0 {
                    return plan_err!("percentile_approx percentages must not contain nulls");
                }
                values.values().to_vec()
            }
            ScalarValue::Float64(Some(value)) => vec![value],
            _ => return plan_err!("percentile_approx percentage must not be null"),
        };
        if percentiles.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return plan_err!("percentile_approx percentages must be between 0 and 1");
        }
        let accuracy = if args.exprs.len() == 3 {
            validate_input_max_size_expr(&args.exprs[2])?
        } else {
            10000
        };
        Ok(Parameters {
            accuracy,
            percentiles,
            return_type: args.return_field.data_type().clone(),
            value_type: args.expr_fields[0].data_type().clone(),
        })
    }
}

#[derive(Clone)]
struct Parameters {
    accuracy: usize,
    percentiles: Vec<f64>,
    return_type: DataType,
    value_type: DataType,
}

impl Parameters {
    fn any_accumulator(self) -> Box<dyn Accumulator> {
        match value_kind(&self.value_type) {
            ValueKind::Integer => self.accumulator::<i128>(),
            ValueKind::Float => self.accumulator::<f64>(),
            ValueKind::Scalar => self.accumulator::<ScalarValue>(),
        }
    }

    fn accumulator<T: NativeValue>(self) -> Box<dyn Accumulator> {
        Box::new(ApproxPercentileAccumulator::<T> {
            summary: QuantileSummary::new(self.accuracy),
            percentiles: self.percentiles,
            return_type: self.return_type,
            value_type: self.value_type,
        })
    }

    fn groups_accumulator<T: NativeValue>(self) -> Box<dyn GroupsAccumulator> {
        Box::new(ApproxPercentileGroupsAccumulator::<T> {
            summaries: vec![],
            summaries_size: 0,
            accuracy: self.accuracy,
            percentiles: self.percentiles,
            return_type: self.return_type,
            value_type: self.value_type,
        })
    }
}

fn get_parameter(expr: &Arc<dyn PhysicalExpr>) -> Result<ScalarValue> {
    if is_volatile(expr) {
        return plan_err!("percentile_approx percentage and accuracy must be constant expressions");
    }
    let batch = RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        vec![],
        &RecordBatchOptions::default().with_row_count(Some(1)),
    )?;
    match expr.evaluate(&batch).map_err(|_| {
        plan_datafusion_err!(
            "percentile_approx percentage and accuracy must be constant expressions"
        )
    })? {
        ColumnarValue::Scalar(value) => Ok(value),
        ColumnarValue::Array(array) => ScalarValue::try_from_array(&array, 0),
    }
}

fn validate_input_max_size_expr(expr: &Arc<dyn PhysicalExpr>) -> Result<usize> {
    let max_size = match get_parameter(expr)? {
        ScalarValue::UInt8(Some(q)) => u64::from(q),
        ScalarValue::UInt16(Some(q)) => u64::from(q),
        ScalarValue::UInt32(Some(q)) => u64::from(q),
        ScalarValue::UInt64(Some(q)) => q,
        ScalarValue::Int8(Some(q)) if q > 0 => q as u64,
        ScalarValue::Int16(Some(q)) if q > 0 => q as u64,
        ScalarValue::Int32(Some(q)) if q > 0 => q as u64,
        ScalarValue::Int64(Some(q)) if q > 0 => q as u64,
        _ => return plan_err!("percentile_approx accuracy must be a positive integer constant"),
    };
    if max_size == 0 || max_size > i32::MAX as u64 {
        return plan_err!("percentile_approx accuracy must be between 1 and 2147483647");
    }
    Ok(max_size as usize)
}

impl AggregateUDFImpl for ApproxPercentileCont {
    fn name(&self) -> &str {
        "percentile_approx"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("`return_type` should not be called; `return_field` is used instead")
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef> {
        let arg_types = arg_fields
            .iter()
            .map(|field| field.data_type().clone())
            .collect::<Vec<_>>();
        let types = self.coerce_types(&arg_types)?;
        let [value_type, percentage_type, ..] = types.as_slice() else {
            return internal_err!("percentile_approx coerce_types returned fewer than 2 types");
        };
        let Some(value_field) = arg_fields.first() else {
            return plan_err!("percentile_approx requires 2 or 3 arguments");
        };
        let value_metadata = if matches!(value_field.data_type(), DataType::Null) {
            FieldMetadata::new_empty()
        } else {
            type_metadata(&FieldMetadata::from(value_field.as_ref()))
        };
        let field = if matches!(percentage_type, DataType::List(_)) {
            let item_field =
                value_metadata.add_to_field(Field::new_list_field(value_type.clone(), false));
            Field::new_list(self.name(), item_field, true)
        } else {
            value_metadata.add_to_field(Field::new(self.name(), value_type.clone(), true))
        };
        Ok(Arc::new(field))
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let parameters = self.parameters(&acc_args)?;
        if acc_args.is_distinct {
            return Ok(Box::new(DistinctApproxPercentileAccumulator {
                values: HashSet::new(),
                parameters,
            }));
        }
        Ok(parameters.any_accumulator())
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let parameters = self.parameters(&args)?;
        Ok(match value_kind(&parameters.value_type) {
            ValueKind::Integer => parameters.groups_accumulator::<i128>(),
            ValueKind::Float => parameters.groups_accumulator::<f64>(),
            ValueKind::Scalar => parameters.groups_accumulator::<ScalarValue>(),
        })
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let value_type = args.input_fields[0].data_type();
        if args.is_distinct {
            return Ok(vec![Arc::new(Field::new_list(
                format_state_name(args.name, "distinct_values"),
                Field::new_list_field(value_type.clone(), true),
                true,
            ))]);
        }
        Ok(vec![
            Field::new_list(
                format_state_name(args.name, "values"),
                Field::new_list_field(value_type.clone(), false),
                false,
            ),
            Field::new_list(
                format_state_name(args.name, "gaps"),
                Field::new_list_field(DataType::UInt64, false),
                false,
            ),
            Field::new_list(
                format_state_name(args.name, "deltas"),
                Field::new_list_field(DataType::UInt64, false),
                false,
            ),
            Field::new(
                format_state_name(args.name, "count"),
                DataType::UInt64,
                false,
            ),
        ]
        .into_iter()
        .map(Arc::new)
        .collect())
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if !(2..=3).contains(&arg_types.len()) {
            return plan_err!("percentile_approx requires 2 or 3 arguments");
        }
        fn dictionary_value_type(mut data_type: &DataType) -> &DataType {
            while let DataType::Dictionary(_, value) = data_type {
                data_type = value;
            }
            data_type
        }
        let input = dictionary_value_type(&arg_types[0]);
        let input = match input {
            DataType::Null => DataType::Float64,
            dt if dt.is_numeric()
                || matches!(
                    dt,
                    DataType::Date32
                        | DataType::Date64
                        | DataType::Timestamp(_, _)
                        | DataType::Interval(IntervalUnit::YearMonth)
                        | DataType::Duration(_)
                ) =>
            {
                dt.clone()
            }
            // Spark casts a string value to DOUBLE.
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => DataType::Float64,
            dt => {
                return plan_err!(
                    "percentile_approx requires numeric input, a date, a timestamp or a supported interval, got {dt}"
                );
            }
        };
        let percentage = match dictionary_value_type(&arg_types[1]) {
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::FixedSizeList(field, _)
            | DataType::ListView(field)
            | DataType::LargeListView(field)
                if dictionary_value_type(field.data_type()).is_numeric()
                    || dictionary_value_type(field.data_type()) == &DataType::Null =>
            {
                DataType::List(Arc::new(Field::new_list_field(DataType::Float64, true)))
            }
            dt if dt.is_numeric() || dt == &DataType::Null => DataType::Float64,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => DataType::Float64,
            dt => {
                return plan_err!(
                    "percentile_approx percentage must be numeric or a numeric array, got {dt}"
                );
            }
        };
        let mut types = vec![input, percentage];
        if let Some(accuracy) = arg_types.get(2) {
            let accuracy = dictionary_value_type(accuracy);
            if !accuracy.is_integer() {
                return plan_err!("percentile_approx accuracy must be an integer");
            }
            types.push(accuracy.clone());
        }
        Ok(types)
    }
}

/// How a summary holds the values of its input type.
enum ValueKind {
    /// Integers, decimals, dates, timestamps and intervals, by their integer representation.
    Integer,
    Float,
    /// Any other type, as scalar values.
    Scalar,
}

fn value_kind(data_type: &DataType) -> ValueKind {
    match data_type {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Decimal128(_, _)
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(IntervalUnit::YearMonth) => ValueKind::Integer,
        DataType::Float16 | DataType::Float32 | DataType::Float64 => ValueKind::Float,
        _ => ValueKind::Scalar,
    }
}

/// A value of a summary, read from and written to arrays of the input type.
trait NativeValue: SummaryValue + Debug + Send + Sync + 'static {
    /// The values of the array, one per row. The value of a null row is unspecified.
    fn column(array: &ArrayRef) -> Result<Vec<Self>>;

    /// An array of the given type with the values, where `None` is a null.
    fn array(values: Vec<Option<Self>>, data_type: &DataType) -> Result<ArrayRef>;
}

fn integer_column<T: ArrowPrimitiveType>(array: &ArrayRef) -> Vec<i128>
where
    T::Native: Into<i128>,
{
    array
        .as_primitive::<T>()
        .values()
        .iter()
        .map(|v| (*v).into())
        .collect()
}

fn integer_array<T: ArrowPrimitiveType>(
    values: Vec<Option<i128>>,
    data_type: &DataType,
) -> Result<ArrayRef>
where
    T::Native: TryFrom<i128>,
{
    let array = values
        .into_iter()
        .map(|v| {
            v.map(|v| {
                T::Native::try_from(v).map_err(|_| {
                    internal_datafusion_err!("percentile_approx value {v} out of range")
                })
            })
            .transpose()
        })
        .collect::<Result<PrimitiveArray<T>>>()?;
    Ok(Arc::new(array.with_data_type(data_type.clone())))
}

macro_rules! integer_types {
    ($data_type:expr, $f:ident, $($arg:expr),*) => {
        match $data_type {
            DataType::Int8 => $f::<Int8Type>($($arg),*),
            DataType::Int16 => $f::<Int16Type>($($arg),*),
            DataType::Int32 => $f::<Int32Type>($($arg),*),
            DataType::Int64 => $f::<Int64Type>($($arg),*),
            DataType::UInt8 => $f::<UInt8Type>($($arg),*),
            DataType::UInt16 => $f::<UInt16Type>($($arg),*),
            DataType::UInt32 => $f::<UInt32Type>($($arg),*),
            DataType::UInt64 => $f::<UInt64Type>($($arg),*),
            DataType::Decimal128(_, _) => $f::<Decimal128Type>($($arg),*),
            DataType::Date32 => $f::<Date32Type>($($arg),*),
            DataType::Date64 => $f::<Date64Type>($($arg),*),
            DataType::Timestamp(TimeUnit::Second, _) => $f::<TimestampSecondType>($($arg),*),
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                $f::<TimestampMillisecondType>($($arg),*)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                $f::<TimestampMicrosecondType>($($arg),*)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                $f::<TimestampNanosecondType>($($arg),*)
            }
            DataType::Duration(TimeUnit::Second) => $f::<DurationSecondType>($($arg),*),
            DataType::Duration(TimeUnit::Millisecond) => $f::<DurationMillisecondType>($($arg),*),
            DataType::Duration(TimeUnit::Microsecond) => $f::<DurationMicrosecondType>($($arg),*),
            DataType::Duration(TimeUnit::Nanosecond) => $f::<DurationNanosecondType>($($arg),*),
            DataType::Interval(IntervalUnit::YearMonth) => $f::<IntervalYearMonthType>($($arg),*),
            other => return internal_err!("percentile_approx cannot hold {other} as an integer"),
        }
    };
}

impl NativeValue for i128 {
    fn column(array: &ArrayRef) -> Result<Vec<Self>> {
        Ok(integer_types!(array.data_type(), integer_column, array))
    }

    fn array(values: Vec<Option<Self>>, data_type: &DataType) -> Result<ArrayRef> {
        integer_types!(data_type, integer_array, values, data_type)
    }
}

impl NativeValue for f64 {
    fn column(array: &ArrayRef) -> Result<Vec<Self>> {
        Ok(match array.data_type() {
            DataType::Float16 => array
                .as_primitive::<Float16Type>()
                .values()
                .iter()
                .map(|v| v.to_f64())
                .collect(),
            DataType::Float32 => array
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .map(|v| f64::from(*v))
                .collect(),
            DataType::Float64 => array.as_primitive::<Float64Type>().values().to_vec(),
            other => return internal_err!("percentile_approx cannot hold {other} as a float"),
        })
    }

    fn array(values: Vec<Option<Self>>, data_type: &DataType) -> Result<ArrayRef> {
        let values = values.into_iter();
        Ok(match data_type {
            DataType::Float16 => Arc::new(
                values
                    .map(|v| v.map(<Float16Type as ArrowPrimitiveType>::Native::from_f64))
                    .collect::<PrimitiveArray<Float16Type>>(),
            ),
            DataType::Float32 => Arc::new(
                values
                    .map(|v| v.map(|v| v as f32))
                    .collect::<PrimitiveArray<Float32Type>>(),
            ),
            DataType::Float64 => Arc::new(values.collect::<PrimitiveArray<Float64Type>>()),
            other => return internal_err!("percentile_approx cannot hold {other} as a float"),
        })
    }
}

impl NativeValue for ScalarValue {
    fn column(array: &ArrayRef) -> Result<Vec<Self>> {
        (0..array.len())
            .map(|i| ScalarValue::try_from_array(array, i))
            .collect()
    }

    fn array(values: Vec<Option<Self>>, data_type: &DataType) -> Result<ArrayRef> {
        if values.is_empty() {
            return Ok(new_empty_array(data_type));
        }
        let null = ScalarValue::try_from(data_type)?;
        ScalarValue::iter_to_array(
            values
                .into_iter()
                .map(|v| v.unwrap_or_else(|| null.clone())),
        )
    }
}

/// Whether row `index` holds a value that the aggregate reads.
fn is_selected(nulls: Option<&NullBuffer>, filter: Option<&BooleanArray>, index: usize) -> bool {
    nulls.is_none_or(|nulls| nulls.is_valid(index))
        && filter.is_none_or(|filter| filter.is_valid(index) && filter.value(index))
}

/// The results of the summaries: one percentile, or a list of percentiles, per summary, and NULL
/// for an empty summary.
fn evaluate_summaries<'a, T: NativeValue>(
    summaries: impl Iterator<Item = &'a mut QuantileSummary<T>>,
    percentiles: &[f64],
    return_type: &DataType,
) -> Result<ArrayRef> {
    if let DataType::List(element) = return_type {
        let mut values = vec![];
        let mut lengths = vec![];
        let mut valid = vec![];
        for summary in summaries {
            summary.compress();
            if summary.count == 0 || percentiles.is_empty() {
                lengths.push(0);
                valid.push(false);
            } else {
                let quantiles = summary.quantiles(percentiles);
                lengths.push(quantiles.len());
                values.extend(quantiles.into_iter().map(Some));
                valid.push(true);
            }
        }
        let values = T::array(values, element.data_type())?;
        Ok(Arc::new(ListArray::try_new(
            Arc::clone(element),
            OffsetBuffer::from_lengths(lengths),
            values,
            Some(NullBuffer::from(valid)),
        )?))
    } else {
        let values = summaries
            .map(|summary| {
                summary.compress();
                match percentiles.first() {
                    Some(percentile) if summary.count > 0 => Some(summary.quantile(*percentile)),
                    _ => None,
                }
            })
            .collect();
        T::array(values, return_type)
    }
}

fn list_of(values: ArrayRef, data_type: &DataType, lengths: Vec<usize>) -> Result<ArrayRef> {
    Ok(Arc::new(ListArray::try_new(
        Arc::new(Field::new_list_field(data_type.clone(), false)),
        OffsetBuffer::from_lengths(lengths),
        values,
        None,
    )?))
}

/// The state of the summaries: their samples as lists of values, gaps and deltas, and the count
/// of values each has read.
fn summary_states<'a, T: NativeValue>(
    summaries: impl Iterator<Item = &'a mut QuantileSummary<T>>,
    value_type: &DataType,
) -> Result<Vec<ArrayRef>> {
    let mut values = vec![];
    let mut gaps = vec![];
    let mut deltas = vec![];
    let mut lengths = vec![];
    let mut counts = vec![];
    for summary in summaries {
        summary.compress();
        lengths.push(summary.sampled.len());
        counts.push(summary.count);
        for sample in &summary.sampled {
            values.push(Some(sample.value.clone()));
            gaps.push(sample.g);
            deltas.push(sample.delta);
        }
    }
    Ok(vec![
        list_of(T::array(values, value_type)?, value_type, lengths.clone())?,
        list_of(
            Arc::new(UInt64Array::from(gaps)),
            &DataType::UInt64,
            lengths.clone(),
        )?,
        list_of(
            Arc::new(UInt64Array::from(deltas)),
            &DataType::UInt64,
            lengths,
        )?,
        Arc::new(UInt64Array::from(counts)),
    ])
}

/// The samples and the count of each state row.
fn read_states<T: NativeValue>(states: &[ArrayRef]) -> Result<Vec<(Vec<Sample<T>>, u64)>> {
    let [values, gaps, deltas, counts] = states else {
        return internal_err!("percentile_approx expects 4 state columns");
    };
    let values = values.as_list::<i32>();
    let gaps = gaps.as_list::<i32>();
    let deltas = deltas.as_list::<i32>();
    let counts = counts.as_primitive::<UInt64Type>();
    let items = T::column(values.values())?;
    let gap_items = gaps.values().as_primitive::<UInt64Type>();
    let delta_items = deltas.values().as_primitive::<UInt64Type>();
    (0..values.len())
        .map(|row| {
            let range =
                values.value_offsets()[row] as usize..values.value_offsets()[row + 1] as usize;
            let gap_start = gaps.value_offsets()[row] as usize;
            let delta_start = deltas.value_offsets()[row] as usize;
            if gaps.value_length(row) as usize != range.len()
                || deltas.value_length(row) as usize != range.len()
            {
                return internal_err!("percentile_approx state lists differ in length");
            }
            let sampled = range
                .clone()
                .enumerate()
                .map(|(i, item)| Sample {
                    value: items[item].clone(),
                    g: gap_items.value(gap_start + i),
                    delta: delta_items.value(delta_start + i),
                })
                .collect();
            Ok((sampled, counts.value(row)))
        })
        .collect()
}

#[derive(Debug)]
struct ApproxPercentileAccumulator<T> {
    summary: QuantileSummary<T>,
    percentiles: Vec<f64>,
    return_type: DataType,
    value_type: DataType,
}

impl<T: NativeValue> Accumulator for ApproxPercentileAccumulator<T> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = &values[0];
        let nulls = values.logical_nulls();
        for (index, value) in T::column(values)?.into_iter().enumerate() {
            if is_selected(nulls.as_ref(), None, index) {
                self.summary.insert(value);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let array = evaluate_summaries(
            std::iter::once(&mut self.summary),
            &self.percentiles,
            &self.return_type,
        )?;
        ScalarValue::try_from_array(&array, 0)
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.summary.size() - size_of_val(&self.summary)
            + self.percentiles.capacity() * size_of_val(&0.0_f64)
            + self.return_type.size()
            - size_of_val(&self.return_type)
            + self.value_type.size()
            - size_of_val(&self.value_type)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        summary_states(std::iter::once(&mut self.summary), &self.value_type)?
            .iter()
            .map(|array| ScalarValue::try_from_array(array, 0))
            .collect()
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        for (sampled, count) in read_states::<T>(states)? {
            self.summary.merge(sampled, count);
        }
        Ok(())
    }
}

/// The distinct values of a DISTINCT call, from which a summary is built when the result is
/// read. As in Spark's grouping keys, -0.0 counts as 0.0 and every NaN as one value.
struct DistinctApproxPercentileAccumulator {
    values: HashSet<ScalarValue>,
    parameters: Parameters,
}

impl Debug for DistinctApproxPercentileAccumulator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistinctApproxPercentileAccumulator")
            .field("values", &self.values.len())
            .finish()
    }
}

impl DistinctApproxPercentileAccumulator {
    fn insert_all(&mut self, values: &ArrayRef) -> Result<()> {
        for index in 0..values.len() {
            if values.is_valid(index) {
                // A float pattern compares with `==`, so `0.0` also matches -0.0.
                let value = match ScalarValue::try_from_array(values, index)? {
                    ScalarValue::Float64(Some(0.0)) => ScalarValue::Float64(Some(0.0)),
                    ScalarValue::Float64(Some(v)) if v.is_nan() => {
                        ScalarValue::Float64(Some(f64::NAN))
                    }
                    ScalarValue::Float32(Some(0.0)) => ScalarValue::Float32(Some(0.0)),
                    ScalarValue::Float32(Some(v)) if v.is_nan() => {
                        ScalarValue::Float32(Some(f32::NAN))
                    }
                    value => value,
                };
                self.values.insert(value);
            }
        }
        Ok(())
    }
}

impl Accumulator for DistinctApproxPercentileAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.insert_all(&values[0])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let mut accumulator = self.parameters.clone().any_accumulator();
        if !self.values.is_empty() {
            // The values go in sorted, so that the summary does not depend on the set's order.
            let mut values = self.values.iter().cloned().collect::<Vec<_>>();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            accumulator.update_batch(&[ScalarValue::iter_to_array(values)?])?;
        }
        accumulator.evaluate()
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self.values.iter().map(|value| value.size()).sum::<usize>()
            + self.parameters.percentiles.capacity() * size_of_val(&0.0_f64)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let values = if self.values.is_empty() {
            new_empty_array(&self.parameters.value_type)
        } else {
            ScalarValue::iter_to_array(self.values.iter().cloned())?
        };
        Ok(vec![ScalarValue::List(Arc::new(ListArray::new(
            Arc::new(Field::new_list_field(values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([values.len()]),
            values,
            None,
        )))])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let lists = states[0].as_list::<i32>();
        for index in 0..lists.len() {
            if lists.is_valid(index) {
                self.insert_all(&lists.value(index))?;
            }
        }
        Ok(())
    }
}

/// One summary per group. The memory of the summaries is kept as they change, since it is read
/// after each batch.
#[derive(Debug)]
struct ApproxPercentileGroupsAccumulator<T> {
    summaries: Vec<QuantileSummary<T>>,
    summaries_size: usize,
    accuracy: usize,
    percentiles: Vec<f64>,
    return_type: DataType,
    value_type: DataType,
}

impl<T: NativeValue> ApproxPercentileGroupsAccumulator<T> {
    fn resize(&mut self, total_num_groups: usize) {
        while self.summaries.len() < total_num_groups {
            let summary = QuantileSummary::new(self.accuracy);
            self.summaries_size += summary.size();
            self.summaries.push(summary);
        }
    }

    fn take(&mut self, emit_to: EmitTo) -> Vec<QuantileSummary<T>> {
        let summaries = emit_to.take_needed(&mut self.summaries);
        self.summaries_size -= summaries.iter().map(|s| s.size()).sum::<usize>();
        summaries
    }
}

impl<T: NativeValue> GroupsAccumulator for ApproxPercentileGroupsAccumulator<T> {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.resize(total_num_groups);
        let values = &values[0];
        let nulls = values.logical_nulls();
        for (index, (value, group)) in T::column(values)?
            .into_iter()
            .zip(group_indices)
            .enumerate()
        {
            if is_selected(nulls.as_ref(), opt_filter, index) {
                let summary = &mut self.summaries[*group];
                let before = summary.size();
                summary.insert(value);
                self.summaries_size = self.summaries_size + summary.size() - before;
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let mut summaries = self.take(emit_to);
        evaluate_summaries(summaries.iter_mut(), &self.percentiles, &self.return_type)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let mut summaries = self.take(emit_to);
        summary_states(summaries.iter_mut(), &self.value_type)
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.resize(total_num_groups);
        for ((sampled, count), group) in read_states::<T>(values)?.into_iter().zip(group_indices) {
            let summary = &mut self.summaries[*group];
            let before = summary.size();
            summary.merge(sampled, count);
            self.summaries_size = self.summaries_size + summary.size() - before;
        }
        Ok(())
    }

    /// Each selected row becomes a summary of one value.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let values = &values[0];
        let nulls = values.logical_nulls();
        let selected = BooleanArray::from(
            (0..values.len())
                .map(|index| is_selected(nulls.as_ref(), opt_filter, index))
                .collect::<Vec<_>>(),
        );
        let items = filter(values, &selected)?;
        let lengths = selected
            .values()
            .iter()
            .map(usize::from)
            .collect::<Vec<_>>();
        let count = items.len();
        Ok(vec![
            list_of(items, &self.value_type, lengths.clone())?,
            list_of(
                Arc::new(UInt64Array::from(vec![1_u64; count])),
                &DataType::UInt64,
                lengths.clone(),
            )?,
            list_of(
                Arc::new(UInt64Array::from(vec![0_u64; count])),
                &DataType::UInt64,
                lengths.clone(),
            )?,
            Arc::new(UInt64Array::from_iter_values(
                lengths.iter().map(|n| *n as u64),
            )),
        ])
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self.summaries_size
            + (self.summaries.capacity() - self.summaries.len())
                * std::mem::size_of::<QuantileSummary<T>>()
            + self.percentiles.capacity() * size_of_val(&0.0_f64)
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Float32Array, Int64Array};

    use super::*;

    fn groups<T: NativeValue>(
        percentiles: Vec<f64>,
        value_type: DataType,
        return_type: DataType,
    ) -> ApproxPercentileGroupsAccumulator<T> {
        ApproxPercentileGroupsAccumulator {
            summaries: vec![],
            summaries_size: 0,
            accuracy: 10000,
            percentiles,
            return_type,
            value_type,
        }
    }

    #[test]
    fn grouped_states_merge_to_the_direct_result() -> Result<()> {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(5),
            None,
            Some(1),
            Some(9),
            Some(3),
            Some(7),
            Some(2),
        ]));
        let rows = [0, 0, 1, 0, 2, 1, 2];
        let filter = BooleanArray::from(vec![true, true, true, true, false, true, true]);
        let new = || groups::<i128>(vec![0.5], DataType::Int64, DataType::Int64);

        let mut direct = new();
        direct.update_batch(&[Arc::clone(&values)], &rows, Some(&filter), 4)?;
        let expected = direct.evaluate(EmitTo::All)?;
        let result: ArrayRef = Arc::new(Int64Array::from(vec![Some(5), Some(1), Some(2), None]));
        assert_eq!(expected.as_ref(), result.as_ref());

        let states = new().convert_to_state(&[Arc::clone(&values)], Some(&filter))?;
        let mut converted = new();
        converted.merge_batch(&states, &rows, 4)?;
        assert_eq!(converted.evaluate(EmitTo::All)?.as_ref(), expected.as_ref());

        let mut partial = new();
        partial.update_batch(&[Arc::clone(&values)], &rows, Some(&filter), 4)?;
        let first = partial.state(EmitTo::First(2))?;
        let rest = partial.state(EmitTo::All)?;
        assert_eq!(partial.summaries_size, 0);
        let mut merged = new();
        merged.merge_batch(&rest, &[2, 3], 4)?;
        merged.merge_batch(&first, &[0, 1], 4)?;
        assert_eq!(merged.evaluate(EmitTo::All)?.as_ref(), expected.as_ref());
        Ok(())
    }

    #[test]
    fn grouped_float_lists_keep_the_input_type() -> Result<()> {
        let values: ArrayRef = Arc::new(Float32Array::from(vec![f32::NAN, 1.0, -0.0, 0.0]));
        let element = Arc::new(Field::new_list_field(DataType::Float32, false));
        let return_type = DataType::List(Arc::clone(&element));
        let mut accumulator = groups::<f64>(vec![0.0, 1.0], DataType::Float32, return_type.clone());
        accumulator.update_batch(&[values], &[0, 0, 1, 1], None, 3)?;
        let result = accumulator.evaluate(EmitTo::All)?;
        assert_eq!(result.data_type(), &return_type);
        let lists = result.as_list::<i32>();
        assert!(lists.is_null(2));
        let first = lists.value(0);
        let first = first.as_primitive::<Float32Type>();
        assert_eq!(first.value(0), 1.0);
        assert!(first.value(1).is_nan());
        let second = lists.value(1);
        let second = second.as_primitive::<Float32Type>().values();
        assert_eq!(
            (second[0].to_bits(), second[1].to_bits()),
            ((-0.0_f32).to_bits(), 0.0_f32.to_bits())
        );
        Ok(())
    }
}
