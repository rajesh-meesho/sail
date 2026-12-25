// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, PrimitiveArray};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{
    DECIMAL256_MAX_PRECISION, DataType, Decimal128Type, Decimal256Type, Field, FieldRef, i256,
};
use datafusion::functions_aggregate::sum::sum_udaf;
use datafusion_common::{Result, ScalarValue, internal_err, plan_err};
use datafusion_expr::expr::AggregateFunctionParams;
use datafusion_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion_expr::utils::{AggregateOrderSensitivity, format_state_name};
use datafusion_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, GroupsAccumulator, ReversedUDAF,
    Signature, Volatility,
};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::accumulate::NullState;
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::nulls::filtered_null_mask;

/// The digits of precision that `sum` adds to a decimal.
const SUM_EXTRA_PRECISION: u8 = 10;

/// `sum` of a 128-bit decimal into a 256-bit decimal with 10 more digits of precision, which
/// holds the exact total. The result is the result of `sum` of the decimal cast to 256 bits,
/// without casting the values: each total is kept in 128 bits, and the part of a total that
/// does not fit is carried in 256 bits.
///
/// Other inputs, such as the 256-bit totals that a rewrite sums again, go to DataFusion's `sum`.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DecimalSum {
    inner: Arc<AggregateUDF>,
    signature: Signature,
}

impl Default for DecimalSum {
    fn default() -> Self {
        Self::new()
    }
}

impl DecimalSum {
    pub fn new() -> Self {
        Self {
            inner: sum_udaf(),
            signature: Signature::any(1, Volatility::Immutable),
        }
    }

    fn sum_type(data_type: &DataType) -> Result<DataType> {
        match data_type {
            DataType::Decimal128(precision, scale) => Ok(DataType::Decimal256(
                DECIMAL256_MAX_PRECISION.min(precision.saturating_add(SUM_EXTRA_PRECISION)),
                *scale,
            )),
            other => plan_err!("decimal sum expects a 128-bit decimal, got {other}"),
        }
    }

    fn sums_narrow_decimal(fields: &[FieldRef]) -> bool {
        matches!(fields, [field] if matches!(field.data_type(), DataType::Decimal128(..)))
    }
}

impl AggregateUDFImpl for DecimalSum {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn schema_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.schema_name(params)
    }

    fn human_display(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.human_display(params)
    }

    fn display_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.display_name(params)
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [data_type @ DataType::Decimal128(..)] => Self::sum_type(data_type),
            _ => self.inner.return_type(arg_types),
        }
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if !Self::sums_narrow_decimal(args.expr_fields) {
            return self.inner.accumulator(args);
        }
        if args.is_distinct {
            return internal_err!("decimal sum does not support DISTINCT");
        }
        Ok(Box::new(DecimalSumAccumulator::new(
            args.return_field.data_type().clone(),
        )))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        if !Self::sums_narrow_decimal(args.input_fields) {
            return self.inner.state_fields(args);
        }
        Ok(vec![Arc::new(Field::new(
            format_state_name(args.name, "sum"),
            args.return_field.data_type().clone(),
            true,
        ))])
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        if !Self::sums_narrow_decimal(args.expr_fields) {
            return self.inner.groups_accumulator_supported(args);
        }
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        if !Self::sums_narrow_decimal(args.expr_fields) {
            return self.inner.create_groups_accumulator(args);
        }
        Ok(Box::new(DecimalSumGroupsAccumulator::new(
            args.return_field.data_type().clone(),
        )))
    }

    fn create_sliding_accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if !Self::sums_narrow_decimal(args.expr_fields) {
            return self.inner.create_sliding_accumulator(args);
        }
        self.accumulator(args)
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }

    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        None
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
}

/// Adds `value` to a total kept as `sum + carry`.
#[inline]
fn add(sum: &mut i128, carry: &mut i256, value: i128) {
    match sum.checked_add(value) {
        Some(total) => *sum = total,
        None => *carry = carry.wrapping_add(i256::from_i128(value)),
    }
}

/// Subtracts `value` from a total kept as `sum + carry`.
#[inline]
fn subtract(sum: &mut i128, carry: &mut i256, value: i128) {
    match sum.checked_sub(value) {
        Some(total) => *sum = total,
        None => *carry = carry.wrapping_sub(i256::from_i128(value)),
    }
}

/// Adds a 256-bit `value` to a total kept as `sum + carry`.
#[inline]
fn add_wide(sum: &mut i128, carry: &mut i256, value: i256) {
    match value.to_i128().and_then(|value| sum.checked_add(value)) {
        Some(total) => *sum = total,
        None => *carry = carry.wrapping_add(value),
    }
}

/// The decimal sum of the rows, NULL while no value is counted. A window frame retracts the
/// rows that leave it exactly.
#[derive(Debug)]
struct DecimalSumAccumulator {
    data_type: DataType,
    sum: i128,
    carry: i256,
    /// The non-null values added, or the non-null states merged, less the values retracted.
    count: u64,
}

impl DecimalSumAccumulator {
    fn new(data_type: DataType) -> Self {
        Self {
            data_type,
            sum: 0,
            carry: i256::ZERO,
            count: 0,
        }
    }
}

impl Accumulator for DecimalSumAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let [values] = values else {
            return internal_err!("decimal sum expects one argument");
        };
        let values = values.as_primitive::<Decimal128Type>();
        self.count += (values.len() - values.null_count()) as u64;
        if values.null_count() == 0 {
            for &value in values.values() {
                add(&mut self.sum, &mut self.carry, value);
            }
        } else {
            for value in values.iter().flatten() {
                add(&mut self.sum, &mut self.carry, value);
            }
        }
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let [values] = values else {
            return internal_err!("decimal sum expects one argument");
        };
        let values = values.as_primitive::<Decimal128Type>();
        self.count -= (values.len() - values.null_count()) as u64;
        for value in values.iter().flatten() {
            subtract(&mut self.sum, &mut self.carry, value);
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let [sums] = states else {
            return internal_err!("decimal sum expects one state column");
        };
        let sums = sums.as_primitive::<Decimal256Type>();
        self.count += (sums.len() - sums.null_count()) as u64;
        for value in sums.iter().flatten() {
            add_wide(&mut self.sum, &mut self.carry, value);
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if self.count == 0 {
            return ScalarValue::try_from(&self.data_type);
        }
        let DataType::Decimal256(precision, scale) = self.data_type else {
            return internal_err!("decimal sum returns {}", self.data_type);
        };
        let total = self.carry.wrapping_add(i256::from_i128(self.sum));
        Ok(ScalarValue::Decimal256(Some(total), precision, scale))
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }
}

/// The decimal sums of the groups. A group's total is `sums + carries`, where `carries` is
/// empty until a total does not fit in 128 bits.
#[derive(Debug)]
struct DecimalSumGroupsAccumulator {
    data_type: DataType,
    sums: Vec<i128>,
    carries: Vec<i256>,
    null_state: NullState,
}

impl DecimalSumGroupsAccumulator {
    fn new(data_type: DataType) -> Self {
        Self {
            data_type,
            sums: vec![],
            carries: vec![],
            null_state: NullState::new(),
        }
    }

    fn resize(&mut self, total_num_groups: usize) {
        self.sums.resize(total_num_groups, 0);
        if !self.carries.is_empty() {
            self.carries.resize(total_num_groups, i256::ZERO);
        }
    }

    fn totals(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let sums = emit_to.take_needed(&mut self.sums);
        let totals: Vec<i256> = if self.carries.is_empty() {
            sums.into_iter().map(i256::from_i128).collect()
        } else {
            let carries = emit_to.take_needed(&mut self.carries);
            sums.into_iter()
                .zip(carries)
                .map(|(sum, carry)| carry.wrapping_add(i256::from_i128(sum)))
                .collect()
        };
        let nulls = self.null_state.build(emit_to);
        Ok(Arc::new(
            PrimitiveArray::<Decimal256Type>::new(totals.into(), nulls)
                .with_data_type(self.data_type.clone()),
        ))
    }
}

impl GroupsAccumulator for DecimalSumGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        let [values] = values else {
            return internal_err!("decimal sum expects one argument");
        };
        let values = values.as_primitive::<Decimal128Type>();
        self.resize(total_num_groups);
        let Self {
            sums,
            carries,
            null_state,
            ..
        } = self;
        null_state.accumulate(
            group_indices,
            values,
            opt_filter,
            total_num_groups,
            |group_index, value| match sums[group_index].checked_add(value) {
                Some(total) => sums[group_index] = total,
                None => {
                    if carries.is_empty() {
                        carries.resize(total_num_groups, i256::ZERO);
                    }
                    add(&mut sums[group_index], &mut carries[group_index], value);
                }
            },
        );
        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        let [values] = values else {
            return internal_err!("decimal sum expects one state column");
        };
        let values = values.as_primitive::<Decimal256Type>();
        self.resize(total_num_groups);
        let Self {
            sums,
            carries,
            null_state,
            ..
        } = self;
        null_state.accumulate(
            group_indices,
            values,
            None,
            total_num_groups,
            |group_index, value| {
                if carries.is_empty() {
                    match value
                        .to_i128()
                        .and_then(|value| sums[group_index].checked_add(value))
                    {
                        Some(total) => {
                            sums[group_index] = total;
                            return;
                        }
                        None => carries.resize(total_num_groups, i256::ZERO),
                    }
                }
                add_wide(&mut sums[group_index], &mut carries[group_index], value);
            },
        );
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.totals(emit_to)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        Ok(vec![self.totals(emit_to)?])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let [values] = values else {
            return internal_err!("decimal sum expects one argument");
        };
        let values = values.as_primitive::<Decimal128Type>();
        let sums: Vec<i256> = values
            .values()
            .iter()
            .map(|v| i256::from_i128(*v))
            .collect();
        let nulls: Option<NullBuffer> = filtered_null_mask(opt_filter, values);
        Ok(vec![Arc::new(
            PrimitiveArray::<Decimal256Type>::new(sums.into(), nulls)
                .with_data_type(self.data_type.clone()),
        )])
    }

    fn size(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.carries.capacity() * size_of::<i256>()
            + self.null_state.size()
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use arrow::array::Decimal128Array;

    use super::*;

    const MAX: i128 = 10i128.pow(38) - 1;

    fn sum_type() -> DataType {
        DataType::Decimal256(48, 2)
    }

    fn decimals(values: &[Option<i128>]) -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values.to_vec())
                .with_precision_and_scale(38, 2)
                .unwrap(),
        )
    }

    /// The exact total of the values of each group, NULL for a group without values.
    fn expected(
        values: &[Option<i128>],
        groups: &[usize],
        filter: Option<&[bool]>,
        total_num_groups: usize,
    ) -> Vec<Option<i256>> {
        let mut totals = vec![None; total_num_groups];
        for (index, (value, &group)) in values.iter().zip(groups).enumerate() {
            if let Some(value) = value
                && filter.is_none_or(|filter| filter[index])
            {
                let total: &mut Option<i256> = &mut totals[group];
                *total = Some(total.unwrap_or(i256::ZERO) + i256::from_i128(*value));
            }
        }
        totals
    }

    fn collect(array: &ArrayRef) -> Vec<Option<i256>> {
        array.as_primitive::<Decimal256Type>().iter().collect()
    }

    fn cases() -> Vec<(Vec<Option<i128>>, Vec<usize>)> {
        vec![
            // Totals beyond 128 bits in both directions, and back within them.
            (
                vec![
                    Some(MAX),
                    Some(MAX),
                    Some(-5),
                    None,
                    Some(MAX),
                    Some(-MAX),
                    Some(-MAX),
                ],
                vec![0, 0, 1, 1, 0, 2, 2],
            ),
            (
                vec![Some(MAX); 40]
                    .into_iter()
                    .chain(vec![Some(-MAX); 39])
                    .collect(),
                vec![0; 79],
            ),
            (vec![None, None, Some(7)], vec![0, 0, 1]),
        ]
    }

    #[tokio::test]
    async fn sums_again_after_a_single_distinct_rewrite() -> Result<()> {
        use arrow::array::{Int64Array, RecordBatch};
        use datafusion::functions_aggregate::expr_fn::count_distinct;
        use datafusion::prelude::{SessionContext, col};

        let values = [Some(MAX), Some(MAX), Some(5), None, Some(-7)];
        let batch = RecordBatch::try_from_iter(vec![
            (
                "k",
                Arc::new(Int64Array::from(vec![1, 1, 2, 2, 2])) as ArrayRef,
            ),
            (
                "c",
                Arc::new(Int64Array::from(vec![1, 1, 2, 3, 3])) as ArrayRef,
            ),
            ("d", decimals(&values)),
        ])?;
        let sum = Arc::new(AggregateUDF::from(DecimalSum::new()));
        let frame = SessionContext::new()
            .read_batch(batch)?
            .aggregate(
                vec![col("k")],
                vec![count_distinct(col("c")), sum.call(vec![col("d")])],
            )?
            .sort(vec![col("k").sort(true, false)])?;
        // The rewrite groups by the distinct argument first, then sums the sums.
        let plan = frame
            .clone()
            .into_optimized_plan()?
            .display_indent()
            .to_string();
        assert_eq!(plan.matches("Aggregate:").count(), 2, "{plan}");
        let batches = frame.collect().await?;
        let [batch] = batches.as_slice() else {
            return internal_err!("expected one batch");
        };
        let totals = batch.column(2);
        assert_eq!(totals.data_type(), &sum_type());
        assert_eq!(
            collect(totals),
            expected(&values, &[0, 0, 1, 1, 1], None, 2)
        );
        Ok(())
    }

    #[test]
    fn groups_total_exactly_beyond_128_bits() {
        for (values, groups) in cases() {
            let total_num_groups = groups.iter().max().unwrap() + 1;
            let filter = (0..values.len()).map(|i| i % 3 != 1).collect::<Vec<_>>();
            for filter in [None, Some(filter.as_slice())] {
                let mut accumulator = DecimalSumGroupsAccumulator::new(sum_type());
                let filter_array = filter.map(|filter| BooleanArray::from(filter.to_vec()));
                accumulator
                    .update_batch(
                        &[decimals(&values)],
                        &groups,
                        filter_array.as_ref(),
                        total_num_groups,
                    )
                    .unwrap();
                let totals = accumulator.evaluate(EmitTo::All).unwrap();
                assert_eq!(totals.data_type(), &sum_type());
                assert_eq!(
                    collect(&totals),
                    expected(&values, &groups, filter, total_num_groups)
                );
            }
        }
    }

    #[test]
    fn merged_states_total_as_one_accumulator() {
        for (values, groups) in cases() {
            let total_num_groups = groups.iter().max().unwrap() + 1;
            let middle = values.len() / 2;
            let mut merged = DecimalSumGroupsAccumulator::new(sum_type());
            for (values, groups) in [
                (&values[..middle], &groups[..middle]),
                (&values[middle..], &groups[middle..]),
            ] {
                let mut partial = DecimalSumGroupsAccumulator::new(sum_type());
                partial
                    .update_batch(&[decimals(values)], groups, None, total_num_groups)
                    .unwrap();
                let state = partial.state(EmitTo::All).unwrap();
                merged
                    .merge_batch(
                        &state,
                        &(0..total_num_groups).collect::<Vec<_>>(),
                        total_num_groups,
                    )
                    .unwrap();
                // States that skip partial aggregation merge the same way.
                let converted = partial.convert_to_state(&[decimals(values)], None).unwrap();
                let mut direct = DecimalSumGroupsAccumulator::new(sum_type());
                direct
                    .merge_batch(&converted, groups, total_num_groups)
                    .unwrap();
                assert_eq!(
                    collect(&direct.evaluate(EmitTo::All).unwrap()),
                    expected(values, groups, None, total_num_groups)
                );
            }
            assert_eq!(
                collect(&merged.evaluate(EmitTo::All).unwrap()),
                expected(&values, &groups, None, total_num_groups)
            );
        }
    }

    #[test]
    fn emitting_the_first_groups_keeps_the_rest() {
        let values = vec![Some(MAX), Some(MAX), Some(1), Some(2)];
        let groups = vec![0, 0, 1, 2];
        let mut accumulator = DecimalSumGroupsAccumulator::new(sum_type());
        accumulator
            .update_batch(&[decimals(&values)], &groups, None, 3)
            .unwrap();
        let expected = expected(&values, &groups, None, 3);
        assert_eq!(
            collect(&accumulator.evaluate(EmitTo::First(1)).unwrap()),
            expected[..1]
        );
        assert_eq!(
            collect(&accumulator.evaluate(EmitTo::All).unwrap()),
            expected[1..]
        );
    }

    #[test]
    fn a_frame_retracts_its_rows_exactly() {
        let values = [Some(MAX), Some(MAX), None, Some(MAX), Some(-MAX), Some(7)];
        let mut accumulator = DecimalSumAccumulator::new(sum_type());
        // A frame of the last three rows slides over the values and past their end.
        for end in 0..values.len() + 3 {
            if let Some(value) = values.get(end) {
                accumulator.update_batch(&[decimals(&[*value])]).unwrap();
            }
            if let Some(value) = end.checked_sub(3).and_then(|start| values.get(start)) {
                accumulator.retract_batch(&[decimals(&[*value])]).unwrap();
            }
            let frame = &values[end.saturating_sub(2).min(values.len())..values.len().min(end + 1)];
            let total = frame
                .iter()
                .flatten()
                .fold(None, |total: Option<i256>, &value| {
                    Some(
                        total
                            .unwrap_or(i256::ZERO)
                            .wrapping_add(i256::from_i128(value)),
                    )
                });
            assert_eq!(
                accumulator.evaluate().unwrap(),
                ScalarValue::Decimal256(total, 48, 2)
            );
        }
    }

    #[test]
    fn accumulator_totals_exactly_beyond_128_bits() {
        for (values, groups) in cases() {
            let mut accumulator = DecimalSumAccumulator::new(sum_type());
            accumulator.update_batch(&[decimals(&values)]).unwrap();
            let expected = expected(&values, &vec![0; groups.len()], None, 1)[0];
            assert_eq!(
                accumulator.evaluate().unwrap(),
                ScalarValue::Decimal256(expected, 48, 2)
            );

            let mut merged = DecimalSumAccumulator::new(sum_type());
            let state = accumulator.state().unwrap().remove(0);
            let states = ScalarValue::iter_to_array([state.clone(), state]).unwrap();
            merged.merge_batch(&[states]).unwrap();
            assert_eq!(
                merged.evaluate().unwrap(),
                ScalarValue::Decimal256(expected.map(|total| total + total), 48, 2)
            );
        }
    }
}
