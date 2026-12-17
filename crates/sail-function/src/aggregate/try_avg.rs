// SPDX-License-Identifier: Apache-2.0

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Decimal128Array, Float64Array, Int64Array,
    IntervalYearMonthArray, PrimitiveArray,
};
use datafusion::arrow::datatypes::{
    DataType, Decimal128Type, Field, FieldRef, Int64Type, IntervalUnit, IntervalYearMonthType, i256,
};
use datafusion_common::arrow::datatypes::Float64Type;
use datafusion_common::{DataFusionError, ScalarValue, downcast_value, internal_err, plan_err};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::utils::format_state_name;
use datafusion_expr::{AggregateUDFImpl, EmitTo, GroupsAccumulator};
use datafusion_expr_common::accumulator::Accumulator;
use datafusion_expr_common::signature::{Signature, Volatility};

#[derive(PartialEq, Eq, Hash)]
pub struct TryAvg {
    signature: Signature,
}

impl Default for TryAvg {
    fn default() -> Self {
        Self::new()
    }
}

impl TryAvg {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl Debug for TryAvg {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TryAvg")
            .field("signature", &self.signature)
            .finish()
    }
}

#[derive(Debug, Clone)]
struct TryAvgAccumulator {
    dtype: DataType,
    /// The type of the running sum: `DECIMAL(p + 10, s)` for a `DECIMAL(p, s)` input, as in
    /// Spark, and the result type otherwise.
    sum_type: DataType,
    sum_i64: Option<i64>,
    sum_f64: Option<f64>,
    sum_dec128: Option<i128>,
    sum_ym_i64: Option<i64>,
    count: i64,
    failed: bool,
}

impl TryAvgAccumulator {
    #[cfg(test)]
    fn new(dtype: DataType) -> Self {
        Self::with_sum_type(dtype.clone(), dtype)
    }

    fn with_sum_type(dtype: DataType, sum_type: DataType) -> Self {
        Self {
            dtype,
            sum_type,
            sum_i64: None,
            sum_f64: None,
            sum_dec128: None,
            sum_ym_i64: None,
            count: 0,
            failed: false,
        }
    }

    fn null_of_dtype(&self) -> ScalarValue {
        match self.dtype {
            DataType::Float64 => ScalarValue::Float64(None),
            DataType::Decimal128(p, s) => ScalarValue::Decimal128(None, p, s),
            DataType::Interval(IntervalUnit::YearMonth) => ScalarValue::IntervalYearMonth(None),
            _ => ScalarValue::Null,
        }
    }

    fn inc_count(&mut self) {
        if self.failed {
            return;
        }
        self.count = match self.count.checked_add(1) {
            Some(v) => v,
            None => {
                self.failed = true;
                0
            }
        }
    }

    fn update_i64(&mut self, arr: &PrimitiveArray<Int64Type>) {
        if self.failed {
            return;
        }
        for i in 0..arr.len() {
            if arr.is_null(i) {
                continue;
            }
            let v = arr.value(i);
            self.sum_f64 = Some(self.sum_f64.unwrap_or(0.0) + (v as f64));
            self.inc_count();
            if self.failed {
                return;
            }
        }
    }

    fn update_f64(&mut self, arr: &PrimitiveArray<Float64Type>) {
        if self.failed {
            return;
        }
        for i in 0..arr.len() {
            if arr.is_null(i) {
                continue;
            }
            let v = arr.value(i);
            self.sum_f64 = Some(self.sum_f64.unwrap_or(0.0) + v);
            self.inc_count();
            if self.failed {
                return;
            }
        }
    }

    fn update_dec128(&mut self, arr: &Decimal128Array, p: u8, _s: i8) {
        if self.failed {
            return;
        }
        for i in 0..arr.len() {
            if arr.is_null(i) {
                continue;
            }
            let v = arr.value(i);
            self.sum_dec128 = match self.sum_dec128 {
                None => Some(v),
                Some(acc) => match acc.checked_add(v) {
                    Some(sum) => Some(sum),
                    None => {
                        self.failed = true;
                        return;
                    }
                },
            };
            if let Some(sum) = self.sum_dec128
                && exceeds_decimal128_precision(sum, p)
            {
                self.failed = true;
                return;
            }
            self.inc_count();
            if self.failed {
                return;
            }
        }
    }

    fn update_yearmonth(&mut self, arr: &IntervalYearMonthArray) {
        if self.failed {
            return;
        }
        for v_i in arr.iter().flatten() {
            let v = v_i as i64;
            let next: i64 = match self.sum_ym_i64 {
                None => v,
                Some(acc) => match acc.checked_add(v) {
                    Some(s) => s,
                    None => {
                        self.failed = true;
                        return;
                    }
                },
            };
            if !fits_i32(next) {
                self.failed = true;
                return;
            }
            self.sum_ym_i64 = Some(next);
            self.inc_count();
            if self.failed {
                return;
            }
        }
    }

    fn avg_scalar(&self) -> ScalarValue {
        if self.failed || self.count == 0 {
            return self.null_of_dtype();
        }

        match &self.dtype {
            DataType::Float64 => {
                let total_f64 = if let Some(s) = self.sum_f64 {
                    s
                } else if let Some(s) = self.sum_i64 {
                    s as f64
                } else {
                    return ScalarValue::Float64(None);
                };

                let denom = self.count as f64;
                if denom == 0.0 {
                    ScalarValue::Float64(None)
                } else {
                    ScalarValue::Float64(Some(total_f64 / denom))
                }
            }
            DataType::Decimal128(p, s) => {
                let DataType::Decimal128(_, sum_scale) = self.sum_type else {
                    return ScalarValue::Decimal128(None, *p, *s);
                };
                let value = self
                    .sum_dec128
                    .and_then(|total| decimal_average(total, sum_scale, self.count, *s))
                    .filter(|q| !exceeds_decimal128_precision(*q, *p));
                ScalarValue::Decimal128(value, *p, *s)
            }
            DataType::Interval(IntervalUnit::YearMonth) => {
                if let Some(total) = self.sum_ym_i64 {
                    let denom = self.count;
                    if denom == 0 {
                        return ScalarValue::IntervalYearMonth(None);
                    }

                    let half = denom / 2;
                    let adjusted = if total >= 0 {
                        total.checked_add(half)
                    } else {
                        total.checked_sub(half)
                    };

                    if let Some(adj) = adjusted
                        && let Some(avg) = adj.checked_div(denom)
                        && fits_i32(avg)
                    {
                        return ScalarValue::IntervalYearMonth(Some(avg as i32));
                    }
                    ScalarValue::IntervalYearMonth(None)
                } else {
                    ScalarValue::IntervalYearMonth(None)
                }
            }
            _ => ScalarValue::Null,
        }
    }
}

fn fits_i32(v: i64) -> bool {
    v >= i32::MIN as i64 && v <= i32::MAX as i64
}

impl Accumulator for TryAvgAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> datafusion::common::Result<()> {
        if values.is_empty() || self.failed {
            return Ok(());
        }

        match self.dtype {
            DataType::Float64 => {
                if let Some(int_arr) = values[0].as_any().downcast_ref::<Int64Array>() {
                    self.update_i64(int_arr);
                } else if let Some(f_arr) = values[0].as_any().downcast_ref::<Float64Array>() {
                    self.update_f64(f_arr);
                } else {
                    return Err(DataFusionError::Execution(
                        "try_avg: unsupported array type for Float64 output".to_string(),
                    ));
                }
            }
            DataType::Decimal128(..) => {
                let DataType::Decimal128(p, s) = self.sum_type else {
                    return internal_err!("try_avg: expected a decimal sum type");
                };
                let array = values[0].as_primitive::<Decimal128Type>();
                self.update_dec128(array, p, s);
            }
            DataType::Interval(IntervalUnit::YearMonth) => {
                let array = values[0].as_primitive::<IntervalYearMonthType>();
                self.update_yearmonth(array);
            }

            ref dt => {
                return Err(DataFusionError::Execution(format!(
                    "try_avg: type not supported update_batch: {dt:?}"
                )));
            }
        }
        Ok(())
    }

    fn evaluate(&mut self) -> datafusion::common::Result<ScalarValue> {
        Ok(self.avg_scalar())
    }

    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>, DataFusionError> {
        let sum_scalar = match &self.dtype {
            DataType::Float64 => ScalarValue::Float64(self.sum_f64),
            DataType::Decimal128(..) => {
                let DataType::Decimal128(p, s) = self.sum_type else {
                    return internal_err!("try_avg: expected a decimal sum type");
                };
                ScalarValue::Decimal128(self.sum_dec128, p, s)
            }
            DataType::Interval(IntervalUnit::YearMonth) => match self.sum_ym_i64 {
                Some(v) => ScalarValue::IntervalYearMonth(Some(v as i32)),
                None => ScalarValue::IntervalYearMonth(None),
            },
            _ => ScalarValue::Null,
        };

        Ok(vec![
            if self.failed {
                ScalarValue::try_from(&self.sum_type)?
            } else {
                sum_scalar
            },
            if self.failed {
                ScalarValue::Int64(None)
            } else {
                ScalarValue::Int64(Some(self.count))
            },
            ScalarValue::Boolean(Some(self.failed)),
        ])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> datafusion::common::Result<()> {
        // states:
        // 0 -> sum parcial (dtype)
        // 1 -> count (Int64Array)
        // 2 -> failed (BooleanArray)

        // 1) merge failed
        {
            let failed_arr = downcast_value!(states[2], BooleanArray);
            for i in 0..failed_arr.len() {
                if failed_arr.is_valid(i) && failed_arr.value(i) {
                    self.failed = true;
                    return Ok(());
                }
            }
        }

        // 2) merge count
        {
            let count_arr = downcast_value!(states[1], Int64Array);
            for value in count_arr.iter().flatten() {
                self.count = match self.count.checked_add(value) {
                    Some(v) => v,
                    None => {
                        self.failed = true;
                        return Ok(());
                    }
                };
            }
        }

        // 3) merge sums
        match self.dtype {
            DataType::Decimal128(..) => {
                let DataType::Decimal128(p, _) = self.sum_type else {
                    return internal_err!("try_avg: expected a decimal sum type");
                };
                let array = downcast_value!(states[0], Decimal128Array);
                for value in array.iter().flatten() {
                    let next = match self.sum_dec128 {
                        None => value,
                        Some(acc) => match acc.checked_add(value) {
                            Some(sum) => sum,
                            None => {
                                self.failed = true;
                                return Ok(());
                            }
                        },
                    };

                    if exceeds_decimal128_precision(next, p) {
                        self.failed = true;
                        return Ok(());
                    }

                    self.sum_dec128 = Some(next);
                }
            }
            DataType::Float64 => {
                if let Some(int_arr) = states[0].as_any().downcast_ref::<Int64Array>() {
                    for value in int_arr.iter().flatten() {
                        self.sum_f64 = Some(self.sum_f64.unwrap_or(0.0) + (value as f64));
                    }
                } else if let Some(f_arr) = states[0].as_any().downcast_ref::<Float64Array>() {
                    for value in f_arr.iter().flatten() {
                        self.sum_f64 = Some(self.sum_f64.unwrap_or(0.0) + value);
                    }
                } else {
                    return Err(DataFusionError::Execution(
                        "try_avg: merge_batch unsupported partial sum type for Float64 output"
                            .to_string(),
                    ));
                }
            }
            DataType::Interval(IntervalUnit::YearMonth) => {
                let sum_arr = states[0].as_primitive::<IntervalYearMonthType>();
                for v_i in sum_arr.iter().flatten() {
                    let v = v_i as i64;
                    let next = match self.sum_ym_i64 {
                        None => v,
                        Some(acc) => match acc.checked_add(v) {
                            Some(s) => s,
                            None => {
                                self.failed = true;
                                return Ok(());
                            }
                        },
                    };
                    if !fits_i32(next) {
                        self.failed = true;
                        return Ok(());
                    }
                    self.sum_ym_i64 = Some(next);
                }
            }

            ref dt => {
                return Err(DataFusionError::Execution(format!(
                    "try_avg: type not supported in merge_batch: {dt:?}"
                )));
            }
        }

        Ok(())
    }
}

/// The average of a DECIMAL for each group, with the same state and results as
/// [`TryAvgAccumulator`].
#[derive(Debug)]
struct TryAvgDecimalGroupsAccumulator {
    precision: u8,
    scale: i8,
    sum_precision: u8,
    sum_scale: i8,
    sums: Vec<i128>,
    counts: Vec<i64>,
    failed: Vec<bool>,
}

impl TryAvgDecimalGroupsAccumulator {
    fn resize(&mut self, total_num_groups: usize) {
        self.sums.resize(total_num_groups, 0);
        self.counts.resize(total_num_groups, 0);
        self.failed.resize(total_num_groups, false);
    }

    /// Adds `count` values summing to `sum` to a group, which fails when either overflows.
    fn add(&mut self, group: usize, sum: i128, count: i64) {
        if self.failed[group] {
            return;
        }
        match (
            self.sums[group].checked_add(sum),
            self.counts[group].checked_add(count),
        ) {
            (Some(sum), Some(count)) if !exceeds_decimal128_precision(sum, self.sum_precision) => {
                self.sums[group] = sum;
                self.counts[group] = count;
            }
            _ => self.failed[group] = true,
        }
    }
}

fn is_selected(filter: Option<&BooleanArray>, row: usize) -> bool {
    filter.is_none_or(|filter| filter.is_valid(row) && filter.value(row))
}

impl GroupsAccumulator for TryAvgDecimalGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> datafusion::common::Result<()> {
        let [values] = values else {
            return internal_err!("try_avg: expected 1 argument, got {}", values.len());
        };
        let values = values.as_primitive::<Decimal128Type>();
        self.resize(total_num_groups);
        for (row, &group) in group_indices.iter().enumerate() {
            if values.is_valid(row) && is_selected(opt_filter, row) {
                self.add(group, values.value(row), 1);
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> datafusion::common::Result<()> {
        let [sums, counts, failed] = values else {
            return internal_err!("try_avg: expected 3 state fields, got {}", values.len());
        };
        let sums = sums.as_primitive::<Decimal128Type>();
        let counts = counts.as_primitive::<Int64Type>();
        let failed = downcast_value!(failed, BooleanArray);
        self.resize(total_num_groups);
        for (row, &group) in group_indices.iter().enumerate() {
            if failed.is_valid(row) && failed.value(row) {
                self.failed[group] = true;
            } else {
                let sum = if sums.is_valid(row) {
                    sums.value(row)
                } else {
                    0
                };
                let count = if counts.is_valid(row) {
                    counts.value(row)
                } else {
                    0
                };
                self.add(group, sum, count);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> datafusion::common::Result<ArrayRef> {
        let sums = emit_to.take_needed(&mut self.sums);
        let counts = emit_to.take_needed(&mut self.counts);
        let failed = emit_to.take_needed(&mut self.failed);
        let averages = sums
            .into_iter()
            .zip(counts)
            .zip(failed)
            .map(|((sum, count), failed)| {
                if failed || count == 0 {
                    None
                } else {
                    decimal_average(sum, self.sum_scale, count, self.scale)
                        .filter(|value| !exceeds_decimal128_precision(*value, self.precision))
                }
            })
            .collect::<Decimal128Array>()
            .with_precision_and_scale(self.precision, self.scale)?;
        Ok(Arc::new(averages))
    }

    fn state(&mut self, emit_to: EmitTo) -> datafusion::common::Result<Vec<ArrayRef>> {
        let sums = emit_to.take_needed(&mut self.sums);
        let counts = emit_to.take_needed(&mut self.counts);
        let failed = emit_to.take_needed(&mut self.failed);
        let sums = sums
            .into_iter()
            .zip(&counts)
            .zip(&failed)
            .map(|((sum, count), failed)| (!failed && *count > 0).then_some(sum))
            .collect::<Decimal128Array>()
            .with_precision_and_scale(self.sum_precision, self.sum_scale)?;
        let counts = counts
            .into_iter()
            .zip(&failed)
            .map(|(count, failed)| if *failed { 0 } else { count })
            .collect::<Int64Array>();
        Ok(vec![
            Arc::new(sums),
            Arc::new(counts),
            Arc::new(BooleanArray::from(failed)),
        ])
    }

    /// Each selected value becomes a state with that value as its sum and a count of one. The
    /// sum type is at least as wide as the input type, so a single value never fails.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> datafusion::common::Result<Vec<ArrayRef>> {
        let [values] = values else {
            return internal_err!("try_avg: expected 1 argument, got {}", values.len());
        };
        let values = values.as_primitive::<Decimal128Type>();
        let selected = |row: usize| values.is_valid(row) && is_selected(opt_filter, row);
        let sums = (0..values.len())
            .map(|row| selected(row).then(|| values.value(row)))
            .collect::<Decimal128Array>()
            .with_precision_and_scale(self.sum_precision, self.sum_scale)?;
        let counts = (0..values.len())
            .map(|row| i64::from(selected(row)))
            .collect::<Int64Array>();
        Ok(vec![
            Arc::new(sums),
            Arc::new(counts),
            Arc::new(BooleanArray::from(vec![false; values.len()])),
        ])
    }

    fn size(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.counts.capacity() * size_of::<i64>()
            + self.failed.capacity()
    }
}

/// Divides a decimal sum at `sum_scale` by `count`, giving the result at `scale` rounded half up,
/// as Spark's decimal division does.
fn decimal_average(total: i128, sum_scale: i8, count: i64, scale: i8) -> Option<i128> {
    if count <= 0 {
        return None;
    }
    let shift = u32::try_from(i32::from(scale) - i32::from(sum_scale)).ok()?;
    let numerator = i256::from_i128(total).checked_mul(i256::from_i128(10).checked_pow(shift)?)?;
    let count = i256::from_i128(i128::from(count));
    let quotient = numerator.checked_div(count)?;
    let remainder = numerator.checked_rem(count)?;
    let quotient = if remainder.wrapping_abs().wrapping_mul(i256::from_i128(2)) >= count {
        if numerator < i256::ZERO {
            quotient.checked_sub(i256::ONE)?
        } else {
            quotient.checked_add(i256::ONE)?
        }
    } else {
        quotient
    };
    quotient.to_i128()
}

fn pow10_i128(p: u8) -> Option<i128> {
    let mut v: i128 = 1;
    for _ in 0..p {
        v = v.checked_mul(10)?;
    }
    Some(v)
}

fn exceeds_decimal128_precision(sum: i128, p: u8) -> bool {
    if let Some(max_plus_one) = pow10_i128(p) {
        let max = max_plus_one - 1;
        sum > max || sum < -max
    } else {
        true
    }
}

/// The type of the running sum for an input field: `DECIMAL(p + 10, s)` for `DECIMAL(p, s)`,
/// bounded at 38, and the result type for other inputs.
fn sum_type(input_fields: &[FieldRef], result_type: &DataType) -> DataType {
    match input_fields.first().map(|f| f.data_type()) {
        Some(DataType::Decimal128(p, s)) => DataType::Decimal128((p + 10).min(38), *s),
        _ => result_type.clone(),
    }
}

impl AggregateUDFImpl for TryAvg {
    fn name(&self) -> &str {
        "try_avg"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType, DataFusionError> {
        internal_err!("`return_type` should not be called; `return_field` is used instead")
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef, DataFusionError> {
        use DataType::*;

        let [arg] = arg_fields else {
            return plan_err!(
                "try_avg: exactly 1 argument expected, got {}",
                arg_fields.len()
            );
        };
        let result_type = match arg.data_type() {
            Null => Float64,
            // Spark's average of `DECIMAL(p, s)` is `DECIMAL(p + 4, s + 4)`, bounded at 38.
            Decimal128(p, s) => Decimal128((p + 4).min(38), (s + 4).min(38)),
            Interval(IntervalUnit::YearMonth) => Interval(IntervalUnit::YearMonth),
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64 => Float64,
            Float16 | Float32 | Float64 => Float64,
            other => {
                return plan_err!("try_avg: unsupported type: {other:?}");
            }
        };

        Ok(Arc::new(Field::new(self.name(), result_type, true)))
    }

    fn accumulator(
        &self,
        acc_args: AccumulatorArgs,
    ) -> datafusion::common::Result<Box<dyn Accumulator>> {
        let dtype = acc_args.return_field.data_type().clone();
        let sum_type = sum_type(acc_args.expr_fields, &dtype);
        Ok(Box::new(TryAvgAccumulator::with_sum_type(dtype, sum_type)))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct && matches!(args.return_field.data_type(), DataType::Decimal128(..))
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> datafusion::common::Result<Box<dyn GroupsAccumulator>> {
        let dtype = args.return_field.data_type();
        let (
            DataType::Decimal128(precision, scale),
            DataType::Decimal128(sum_precision, sum_scale),
        ) = (dtype, sum_type(args.expr_fields, dtype))
        else {
            return internal_err!("try_avg: grouped average expects a DECIMAL, got {dtype}");
        };
        Ok(Box::new(TryAvgDecimalGroupsAccumulator {
            precision: *precision,
            scale: *scale,
            sum_precision,
            sum_scale,
            sums: vec![],
            counts: vec![],
            failed: vec![],
        }))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> datafusion::common::Result<Vec<FieldRef>> {
        let sum_dt = sum_type(args.input_fields, args.return_field.data_type());
        Ok(vec![
            Field::new(format_state_name(args.name, "sum"), sum_dt.clone(), true).into(),
            Field::new(
                format_state_name(args.name, "count"),
                DataType::Int64,
                false,
            )
            .into(),
            Field::new(
                format_state_name(args.name, "failed"),
                DataType::Boolean,
                false,
            )
            .into(),
        ])
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> datafusion::common::Result<Vec<DataType>> {
        use DataType::*;
        if arg_types.len() != 1 {
            return Err(DataFusionError::Plan(format!(
                "try_avg: exactly 1 argument expected, got {}",
                arg_types.len()
            )));
        }

        let dt = &arg_types[0];
        let coerced = match dt {
            Null => Float64,
            Decimal128(p, s) => Decimal128(*p, *s),
            Interval(IntervalUnit::YearMonth) => Interval(IntervalUnit::YearMonth),
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64 => Int64,
            Float16 | Float32 | Float64 => Float64,
            other => {
                return Err(DataFusionError::Plan(format!(
                    "try_avg: unsupported type: {other:?}"
                )));
            }
        };
        Ok(vec![coerced])
    }

    fn default_value(&self, _data_type: &DataType) -> datafusion::common::Result<ScalarValue> {
        Ok(ScalarValue::Null)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Int32Array, Int64Array};
    use datafusion::arrow::datatypes::IntervalUnit;
    use datafusion_common::ScalarValue;
    use datafusion_common::arrow::array::Float64Array;

    use super::*;

    // -------- Helpers --------

    fn int64(values: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(values)) as ArrayRef
    }

    fn f64(values: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(Float64Array::from(values)) as ArrayRef
    }

    fn dec128(p: u8, s: i8, vals: Vec<Option<i128>>) -> datafusion::common::Result<ArrayRef> {
        let base = Decimal128Array::from(vals);
        let arr = base.with_precision_and_scale(p, s).map_err(|e| {
            DataFusionError::Execution(format!("invalid precision/scale ({p},{s}): {e}"))
        })?;
        Ok(Arc::new(arr) as ArrayRef)
    }

    fn ym(values: Vec<Option<i32>>) -> datafusion::common::Result<ArrayRef> {
        let base = Int32Array::from(values);
        let data = base
            .to_data()
            .into_builder()
            .data_type(DataType::Interval(IntervalUnit::YearMonth))
            .build()?;
        Ok(Arc::new(IntervalYearMonthArray::from(data)) as ArrayRef)
    }

    // -------- update_batch + evaluate (avg semantics) --------

    #[test]
    fn try_avg_int_basic() -> datafusion::common::Result<()> {
        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[int64((0..10).map(Some).collect())])?;
        let out = acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = out {
            assert!((v - 4.5).abs() < 1e-12, "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(_))),
            "expected Float64(Some), got {out:?}"
        );
        Ok(())
    }

    #[test]
    fn try_avg_int_with_nulls() -> datafusion::common::Result<()> {
        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[int64(vec![None, Some(2), Some(3), None, Some(5)])])?;
        let out = acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = out {
            assert!((v - (10.0 / 3.0)).abs() < 1e-12, "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(_))),
            "expected Float64(Some), got {out:?}"
        );
        Ok(())
    }

    #[test]
    fn try_avg_float_basic() -> datafusion::common::Result<()> {
        // 1.5 + 2.5 + 3.0 = 7.0, count=3 => avg=7/3 ~= 2.3333...
        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[f64(vec![Some(1.5), Some(2.5), None, Some(3.0)])])?;
        let out = acc.evaluate()?;

        if let ScalarValue::Float64(Some(v)) = out {
            assert!((v - (7.0 / 3.0)).abs() < 1e-12, "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(_))),
            "expected Float64(Some), got {out:?}"
        );
        Ok(())
    }

    #[test]
    fn float_overflow_behaves_like_spark_sum_infinite() -> datafusion::common::Result<()> {
        // sum ≈ 1e308 + 1e308 = inf, count=2 => avg=inf/2 = inf
        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[f64(vec![Some(1e308), Some(1e308)])])?;

        let out = acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = out {
            assert!(v.is_infinite() && v.is_sign_positive(), "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(v)) if v.is_infinite() && v.is_sign_positive()),
            "expected +Infinity, got {out:?}"
        );
        Ok(())
    }

    #[test]
    fn try_avg_decimal_basic() -> datafusion::common::Result<()> {
        // p=10,s=2 ; vals [123,477] => sum=600,count=2 => avg=300
        let p = 20u8;
        let s = 2i8;
        // decimal widened DECIMAL(20,2)
        let mut acc = TryAvgAccumulator::new(DataType::Decimal128(p, s));
        // input DECIMAL(10,2) -> valores sin null
        acc.update_batch(&[dec128(10, s, vec![Some(123), Some(477)])?])?;
        let out = acc.evaluate()?;

        // 600/2 = 300
        assert_eq!(out, ScalarValue::Decimal128(Some(300), p, s));
        Ok(())
    }

    #[test]
    fn try_avg_decimal_with_nulls() -> datafusion::common::Result<()> {
        // vals [150,NULL,200] => sum=350,count=2 => avg=175
        let p = 20u8;
        let s = 2i8;
        let mut acc = TryAvgAccumulator::new(DataType::Decimal128(p, s));
        acc.update_batch(&[dec128(10, s, vec![Some(150), None, Some(200)])?])?;
        let out = acc.evaluate()?;
        assert_eq!(out, ScalarValue::Decimal128(Some(175), p, s));
        Ok(())
    }

    #[test]
    fn try_avg_decimal_overflow_sets_failed() -> datafusion::common::Result<()> {
        let p = 15u8;
        let s = 0i8;
        let mut acc = TryAvgAccumulator::new(DataType::Decimal128(p, s));
        acc.update_batch(&[dec128(5, s, vec![Some(90_000), Some(20_000)])?])?;
        let out = acc.evaluate()?;
        assert_eq!(out, ScalarValue::Decimal128(Some(55_000), p, s));
        Ok(())
    }

    // -------- state + merge_batch --------

    #[test]
    fn try_avg_state_and_merge_ok() -> datafusion::common::Result<()> {
        // acc1: [10,5] -> sum=15,count=2
        let mut acc1 = TryAvgAccumulator::new(DataType::Float64);
        acc1.update_batch(&[int64(vec![Some(10), Some(5)])])?;
        let state1 = acc1.state()?;
        assert_eq!(state1.len(), 3);

        let mut acc2 = TryAvgAccumulator::new(DataType::Float64);
        acc2.update_batch(&[int64(vec![Some(20), None])])?;
        let state2 = acc2.state()?;

        let state1_arrays: Vec<ArrayRef> = state1
            .into_iter()
            .map(|sv| sv.to_array())
            .collect::<datafusion::common::Result<_>>()?;

        let state2_arrays: Vec<ArrayRef> = state2
            .into_iter()
            .map(|sv| sv.to_array())
            .collect::<datafusion::common::Result<_>>()?;

        let mut final_acc = TryAvgAccumulator::new(DataType::Float64);

        final_acc.merge_batch(&state1_arrays)?;
        final_acc.merge_batch(&state2_arrays)?;

        assert!(!final_acc.failed);
        let out = final_acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = out {
            assert!((v - (35.0 / 3.0)).abs() < 1e-12, "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(_))),
            "expected Float64(Some), got {out:?}"
        );
        Ok(())
    }

    #[test]
    fn try_avg_merge_propagates_failure() -> datafusion::common::Result<()> {
        let failed_sum = Arc::new(Int64Array::from(vec![None])) as ArrayRef;
        let failed_count = Arc::new(Int64Array::from(vec![None])) as ArrayRef;
        let failed_flag = Arc::new(BooleanArray::from(vec![Some(true)])) as ArrayRef;

        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.merge_batch(&[failed_sum, failed_count, failed_flag])?;

        assert!(acc.failed);
        let out = acc.evaluate()?;
        assert_eq!(out, ScalarValue::Float64(None));
        Ok(())
    }

    #[test]
    fn try_avg_merge_empty_partition_is_not_failure() -> datafusion::common::Result<()> {
        let empty_sum = Arc::new(Int64Array::from(vec![None])) as ArrayRef;
        let zero_count = Arc::new(Int64Array::from(vec![Some(0)])) as ArrayRef;
        let ok_flag = Arc::new(BooleanArray::from(vec![Some(false)])) as ArrayRef;

        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[int64(vec![Some(7), Some(8)])])?; // sum=15,count=2 => avg=7.5
        acc.merge_batch(&[empty_sum, zero_count, ok_flag])?;

        assert!(!acc.failed);
        let out = acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = out {
            assert!((v - 7.5).abs() < 1e-12, "got {v}");
        }
        assert!(
            matches!(out, ScalarValue::Float64(Some(_))),
            "expected Float64(Some), got {out:?}"
        );
        Ok(())
    }

    // -------- signature / return_field --------

    fn arg_field(dt: DataType) -> FieldRef {
        Arc::new(Field::new("x", dt, true))
    }

    #[test]
    fn try_avg_return_type_matches_input() -> datafusion::common::Result<()> {
        let f = TryAvg::new();
        assert_eq!(
            f.return_field(&[arg_field(DataType::Int64)])?.data_type(),
            &DataType::Float64
        );
        assert_eq!(
            f.return_field(&[arg_field(DataType::Float64)])?.data_type(),
            &DataType::Float64
        );
        assert_eq!(
            f.return_field(&[arg_field(DataType::Decimal128(10, 2))])?
                .data_type(),
            &DataType::Decimal128(14, 6)
        );
        Ok(())
    }

    #[test]
    fn try_avg_state_and_evaluate_consistency_float() -> datafusion::common::Result<()> {
        let mut acc = TryAvgAccumulator::new(DataType::Float64);
        acc.update_batch(&[f64(vec![Some(1.0), Some(2.0)])])?;
        // sum=3.0,count=2 => avg=1.5
        let eval = acc.evaluate()?;
        if let ScalarValue::Float64(Some(v)) = eval {
            assert!((v - 1.5).abs() < 1e-12, "unexpected avg {v}");
        }
        assert!(
            matches!(eval, ScalarValue::Float64(Some(_))),
            "unexpected eval result {eval:?}"
        );

        let st = acc.state()?;
        assert_eq!(st.len(), 3);
        assert_eq!(st[2], ScalarValue::Boolean(Some(false)));
        Ok(())
    }

    #[test]
    fn try_avg_interval_yearmonth_return_type() -> datafusion::common::Result<()> {
        let f = TryAvg::new();
        assert_eq!(
            f.return_field(&[arg_field(DataType::Interval(IntervalUnit::YearMonth))])?
                .data_type(),
            &DataType::Interval(IntervalUnit::YearMonth)
        );
        Ok(())
    }

    // -------------------------
    // DECIMAL widening tests
    // -------------------------

    #[test]
    fn decimal_10_2_sum_and_schema_widened() -> datafusion::common::Result<()> {
        // input: DECIMAL(10,2) -> sum DECIMAL(20,2), return DECIMAL(14,6)
        let f = TryAvg::new();
        assert_eq!(
            f.return_field(&[arg_field(DataType::Decimal128(10, 2))])?
                .data_type(),
            &DataType::Decimal128(14, 6)
        );

        let mut acc = TryAvgAccumulator::with_sum_type(
            DataType::Decimal128(14, 6),
            DataType::Decimal128(20, 2),
        );
        acc.update_batch(&[dec128(10, 2, vec![Some(123), Some(477)])?])?;
        // sum=6.00,count=2 => avg=3.000000
        assert_eq!(
            acc.evaluate()?,
            ScalarValue::Decimal128(Some(3_000_000), 14, 6)
        );
        Ok(())
    }

    #[test]
    fn decimal_5_0_widened_avg() -> datafusion::common::Result<()> {
        // input: DECIMAL(5,0) -> sum DECIMAL(15,0), return DECIMAL(9,4)
        // vals [90000,20000] => sum=110000,count=2 => avg=55000.0000
        let f = TryAvg::new();
        assert_eq!(
            f.return_field(&[arg_field(DataType::Decimal128(5, 0))])?
                .data_type(),
            &DataType::Decimal128(9, 4)
        );

        let mut acc = TryAvgAccumulator::with_sum_type(
            DataType::Decimal128(9, 4),
            DataType::Decimal128(15, 0),
        );
        acc.update_batch(&[dec128(5, 0, vec![Some(90_000), Some(20_000)])?])?;
        assert_eq!(
            acc.evaluate()?,
            ScalarValue::Decimal128(Some(550_000_000), 9, 4)
        );
        Ok(())
    }

    #[test]
    fn decimal_average_rounds_half_up_at_the_result_scale() -> datafusion::common::Result<()> {
        let average = |values: Vec<Option<i128>>| -> datafusion::common::Result<ScalarValue> {
            let mut acc = TryAvgAccumulator::with_sum_type(
                DataType::Decimal128(14, 6),
                DataType::Decimal128(20, 2),
            );
            acc.update_batch(&[dec128(10, 2, values)?])?;
            acc.evaluate()
        };
        assert_eq!(
            average(vec![Some(200), Some(0), Some(0)])?,
            ScalarValue::Decimal128(Some(666_667), 14, 6)
        );
        assert_eq!(
            average(vec![Some(-200), Some(0), Some(0)])?,
            ScalarValue::Decimal128(Some(-666_667), 14, 6)
        );
        assert_eq!(
            average(vec![Some(125), Some(126)])?,
            ScalarValue::Decimal128(Some(1_255_000), 14, 6)
        );
        Ok(())
    }

    #[test]
    fn decimal_38_0_max_precision_overflows_to_null() -> datafusion::common::Result<()> {
        let f = TryAvg::new();
        assert_eq!(
            f.return_field(&[arg_field(DataType::Decimal128(38, 0))])?
                .data_type(),
            &DataType::Decimal128(38, 4)
        );
        let ten_pow_38_minus_1 = {
            let p10 = super::pow10_i128(38)
                .ok_or_else(|| DataFusionError::Internal("10^38 overflow".into()))?;
            p10 - 1
        };

        // sum > 10^38-1 => overflow => failed => avg NULL
        let mut acc = TryAvgAccumulator::new(DataType::Decimal128(38, 0));
        acc.update_batch(&[dec128(38, 0, vec![Some(ten_pow_38_minus_1), Some(1)])?])?;

        assert!(acc.failed, "need fail in overflow p=38");
        assert_eq!(acc.evaluate()?, ScalarValue::Decimal128(None, 38, 0));
        Ok(())
    }

    #[test]
    fn decimal_groups_match_the_row_accumulator() -> datafusion::common::Result<()> {
        // DECIMAL(30, 2) sums in DECIMAL(38, 2): group 2 overflows, group 3 has no values.
        let (p, s) = (30, 2);
        let big = super::pow10_i128(37)
            .ok_or_else(|| DataFusionError::Internal("10^37 overflow".into()))?;
        let rows: Vec<(usize, Option<i128>, bool)> = vec![
            (0, Some(150), true),
            (1, Some(-335), true),
            (0, Some(251), true),
            (2, Some(big * 5), true),
            (1, None, true),
            (0, Some(10_000), false),
            (2, Some(big * 6), true),
            (3, None, true),
            (1, Some(1), true),
            (0, Some(-7), true),
        ];
        let f = TryAvg::new();
        let input = arg_field(DataType::Decimal128(p, s));
        let return_field = f.return_field(std::slice::from_ref(&input))?;
        let expected = (0..4)
            .map(|group| {
                let values = rows
                    .iter()
                    .filter(|(g, _, selected)| *g == group && *selected)
                    .map(|(_, v, _)| *v)
                    .collect();
                let mut acc = TryAvgAccumulator::with_sum_type(
                    return_field.data_type().clone(),
                    DataType::Decimal128(38, s),
                );
                acc.update_batch(&[dec128(p, s, values)?])?;
                acc.evaluate()
            })
            .collect::<datafusion::common::Result<Vec<_>>>()?;

        let new_accumulator = || TryAvgDecimalGroupsAccumulator {
            precision: 34,
            scale: 6,
            sum_precision: 38,
            sum_scale: s,
            sums: vec![],
            counts: vec![],
            failed: vec![],
        };
        let mut partials = vec![];
        for chunk in rows.chunks(5) {
            let mut acc = new_accumulator();
            let groups = chunk.iter().map(|(g, _, _)| *g).collect::<Vec<_>>();
            let values = dec128(p, s, chunk.iter().map(|(_, v, _)| *v).collect())?;
            let filter = BooleanArray::from(chunk.iter().map(|(_, _, f)| *f).collect::<Vec<_>>());
            acc.update_batch(&[values], &groups, Some(&filter), 4)?;
            partials.push(acc.state(EmitTo::All)?);
        }
        let mut merged = new_accumulator();
        for state in &partials {
            merged.merge_batch(state, &[0, 1, 2, 3], 4)?;
        }
        let averages = merged.evaluate(EmitTo::All)?;
        let actual = (0..4)
            .map(|group| ScalarValue::try_from_array(&averages, group))
            .collect::<datafusion::common::Result<Vec<_>>>()?;
        assert_eq!(actual, expected);

        // The same rows passed through as one state each.
        let groups = rows.iter().map(|(g, _, _)| *g).collect::<Vec<_>>();
        let values = dec128(p, s, rows.iter().map(|(_, v, _)| *v).collect())?;
        let filter = BooleanArray::from(rows.iter().map(|(_, _, f)| *f).collect::<Vec<_>>());
        let state = new_accumulator().convert_to_state(&[values], Some(&filter))?;
        let mut merged = new_accumulator();
        merged.merge_batch(&state, &groups, 4)?;
        let averages = merged.evaluate(EmitTo::All)?;
        let actual = (0..4)
            .map(|group| ScalarValue::try_from_array(&averages, group))
            .collect::<datafusion::common::Result<Vec<_>>>()?;
        assert_eq!(actual, expected);
        assert_eq!(actual[2], ScalarValue::Decimal128(None, 34, 6));
        assert_eq!(actual[3], ScalarValue::Decimal128(None, 34, 6));
        Ok(())
    }

    #[test]
    fn try_avg_interval_yearmonth_basic() -> datafusion::common::Result<()> {
        // 10 months + 2 months, count=2 => avg = 6 months
        let mut acc = TryAvgAccumulator::new(DataType::Interval(IntervalUnit::YearMonth));
        acc.update_batch(&[ym(vec![Some(10), Some(2)])?])?;
        let out = acc.evaluate()?;

        assert_eq!(out, ScalarValue::IntervalYearMonth(Some(6)));
        Ok(())
    }

    #[test]
    fn try_avg_interval_yearmonth_with_nulls() -> datafusion::common::Result<()> {
        // 10 months + NULL + 5 months, count=2 => avg = 8 months
        let mut acc = TryAvgAccumulator::new(DataType::Interval(IntervalUnit::YearMonth));
        acc.update_batch(&[ym(vec![Some(10), None, Some(5)])?])?;
        let out = acc.evaluate()?;
        assert_eq!(out, ScalarValue::IntervalYearMonth(Some(8)));
        Ok(())
    }

    #[test]
    fn try_avg_interval_yearmonth_overflow_sets_failed() -> datafusion::common::Result<()> {
        // i32::MAX + 1 => overflow
        let mut acc = TryAvgAccumulator::new(DataType::Interval(IntervalUnit::YearMonth));
        acc.update_batch(&[ym(vec![Some(i32::MAX), Some(1)])?])?;
        assert_eq!(acc.evaluate()?, ScalarValue::IntervalYearMonth(None));
        Ok(())
    }
}
