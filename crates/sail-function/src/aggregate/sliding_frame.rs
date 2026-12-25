// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::concat;
use arrow::datatypes::{DataType, FieldRef, Float64Type, Schema};
use datafusion::functions_aggregate::sum::Sum;
use datafusion_common::{Result, ScalarValue, internal_err, not_impl_err};
use datafusion_expr::expr::{AggregateFunction, AggregateFunctionParams, WindowFunctionParams};
use datafusion_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion_expr::utils::AggregateOrderSensitivity;
use datafusion_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, DistinctHandling, Documentation, Expr,
    GroupsAccumulator, Operator, ReversedUDAF, SetMonotonicity, Signature, StatisticsArgs,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;

use crate::aggregate::average::Avg;
use crate::aggregate::frame_lanes::{LaneAccumulator, LaneAggregate, LaneFrame};
use crate::aggregate::regr::Regr;

/// An aggregate function of a window expression, evaluated over each frame as Spark does. It
/// behaves as the aggregate it wraps, except that:
/// - when the aggregate cannot retract the rows that leave a frame, or retracts them with
///   rounding errors, its sliding accumulator keeps the rows of the frame and evaluates the
///   aggregate over them;
/// - a sum or average of doubles adds the values in the order of the rows;
/// - with `lanes`, the window frame ends `FRAME_LANES` rows after the ROWS frame `lanes`, and the
///   accumulator evaluates the frames of `lanes` for neighbouring rows together;
/// - with `row_ordered`, the result depends on the order in which the rows of a frame are added,
///   so the window is not evaluated over the rows in reversed order.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SlidingFrameAggregate {
    inner: Arc<AggregateUDF>,
    lanes: Option<LaneFrame>,
    row_ordered: bool,
}

impl SlidingFrameAggregate {
    pub fn new(inner: Arc<AggregateUDF>) -> Self {
        Self {
            inner,
            lanes: None,
            row_ordered: false,
        }
    }

    pub fn with_lanes(inner: Arc<AggregateUDF>, lanes: LaneFrame) -> Self {
        Self {
            inner,
            lanes: Some(lanes),
            row_ordered: false,
        }
    }

    pub fn with_row_order(self, row_ordered: bool) -> Self {
        Self {
            row_ordered,
            ..self
        }
    }

    pub fn lanes(&self) -> Option<LaneFrame> {
        self.lanes
    }

    pub fn row_ordered(&self) -> bool {
        self.row_ordered
    }

    pub fn inner(&self) -> &Arc<AggregateUDF> {
        &self.inner
    }

    fn lane_accumulator(
        &self,
        args: &AccumulatorArgs,
        lanes: LaneFrame,
    ) -> Result<Box<dyn Accumulator>> {
        let arg_types = args
            .expr_fields
            .iter()
            .map(|field| field.data_type().clone())
            .collect::<Vec<_>>();
        let Some(aggregate) = LaneAggregate::try_new(&self.inner, &arg_types, args.is_distinct)
        else {
            return internal_err!("{} cannot evaluate window frames in lanes", self.name());
        };
        Ok(Box::new(LaneAccumulator::try_new(aggregate, lanes)?))
    }

    /// The sum or average of doubles that adds the values of a frame in the order of its rows, as
    /// Spark does: retracting rows, or summing a batch in lanes as the wrapped accumulators do,
    /// rounds differently.
    fn double_aggregate(&self, args: &AccumulatorArgs) -> Option<DoubleAggregate> {
        let [field] = args.expr_fields else {
            return None;
        };
        if args.is_distinct
            || field.data_type() != &DataType::Float64
            || args.return_field.data_type() != &DataType::Float64
        {
            return None;
        }
        let inner = self.inner.inner();
        if inner.is::<Sum>() {
            Some(DoubleAggregate::Sum)
        } else if inner.is::<Avg>() {
            Some(DoubleAggregate::Average)
        } else {
            None
        }
    }

    /// Whether the wrapped accumulator retracts rows without changing the result. The
    /// regression accumulators other than `regr_count` undo floating-point updates, which leaves
    /// rounding errors that evaluating each frame anew does not have.
    fn retracts_exactly(&self) -> bool {
        !(self.inner.inner().is::<Regr>() && self.inner.name() != "regr_count")
    }

    fn wrap(&self, inner: Arc<dyn AggregateUDFImpl>) -> Arc<dyn AggregateUDFImpl> {
        Arc::new(Self {
            inner: Arc::new(AggregateUDF::new_from_shared_impl(inner)),
            lanes: self.lanes,
            row_ordered: self.row_ordered,
        })
    }
}

impl AggregateUDFImpl for SlidingFrameAggregate {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn aliases(&self) -> &[String] {
        self.inner.aliases()
    }

    fn schema_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.schema_name(params)
    }

    fn human_display(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.human_display(params)
    }

    fn window_function_schema_name(&self, params: &WindowFunctionParams) -> Result<String> {
        self.inner.window_function_schema_name(params)
    }

    fn display_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.display_name(params)
    }

    fn window_function_display_name(&self, params: &WindowFunctionParams) -> Result<String> {
        self.inner.window_function_display_name(params)
    }

    fn signature(&self) -> &Signature {
        self.inner.signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.inner.return_type(arg_types)
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef> {
        self.inner.return_field(arg_fields)
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if let Some(lanes) = self.lanes {
            return self.lane_accumulator(&acc_args, lanes);
        }
        if let Some(aggregate) = self.double_aggregate(&acc_args) {
            return Ok(Box::new(DoubleAccumulator::new(aggregate, false)));
        }
        self.inner.accumulator(acc_args)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.inner.state_fields(args)
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.inner.groups_accumulator_supported(args)
    }

    fn groups_accumulator_supported_for_types(
        &self,
        arg_types: &[DataType],
        is_distinct: bool,
    ) -> Option<bool> {
        self.inner
            .groups_accumulator_supported_for_types(arg_types, is_distinct)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        self.inner.create_groups_accumulator(args)
    }

    fn create_sliding_accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if let Some(lanes) = self.lanes {
            return self.lane_accumulator(&args, lanes);
        }
        if let Some(aggregate) = self.double_aggregate(&args) {
            return Ok(Box::new(DoubleAccumulator::new(aggregate, true)));
        }
        let accumulator = self.inner.create_sliding_accumulator(args.clone())?;
        if accumulator.supports_retract_batch() && self.retracts_exactly() {
            return Ok(accumulator);
        }
        Ok(Box::new(FrameAccumulator {
            inner: Arc::clone(&self.inner),
            args: FrameArgs::new(&args),
            batches: VecDeque::new(),
            skip: 0,
            result: None,
        }))
    }

    fn with_beneficial_ordering(
        self: Arc<Self>,
        beneficial_ordering: bool,
    ) -> Result<Option<Arc<dyn AggregateUDFImpl>>> {
        Ok(Arc::clone(self.inner.inner())
            .with_beneficial_ordering(beneficial_ordering)?
            .map(|inner| self.wrap(inner)))
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        self.inner.order_sensitivity()
    }

    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        // A simplified expression would no longer be wrapped.
        None
    }

    fn simplify_expr_op_literal(
        &self,
        _agg_function: &AggregateFunction,
        _arg: &Expr,
        _op: Operator,
        _lit: &Expr,
        _arg_is_left: bool,
    ) -> Result<Option<Expr>> {
        Ok(None)
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        // With lanes, the frame as planned is not that of the reversed order.
        if self.lanes.is_some() || self.row_ordered {
            return ReversedUDAF::NotSupported;
        }
        match self.inner.reverse_udf() {
            ReversedUDAF::Reversed(udaf) => {
                ReversedUDAF::Reversed(Arc::new(AggregateUDF::from(Self::new(udaf))))
            }
            other => other,
        }
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner.coerce_types(arg_types)
    }

    fn is_descending(&self) -> Option<bool> {
        self.inner.is_descending()
    }

    fn value_from_stats(&self, statistics_args: &StatisticsArgs) -> Option<ScalarValue> {
        self.inner.value_from_stats(statistics_args)
    }

    fn default_value(&self, data_type: &DataType) -> Result<ScalarValue> {
        self.inner.default_value(data_type)
    }

    fn supports_null_handling_clause(&self) -> bool {
        self.inner.supports_null_handling_clause()
    }

    fn supports_within_group_clause(&self) -> bool {
        self.inner.supports_within_group_clause()
    }

    fn distinct_handling(&self) -> DistinctHandling {
        self.inner.distinct_handling()
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }

    fn set_monotonicity(&self, data_type: &DataType) -> SetMonotonicity {
        self.inner.inner().set_monotonicity(data_type)
    }
}

/// The arguments of an accumulator, kept to create accumulators later.
#[derive(Debug)]
struct FrameArgs {
    return_field: FieldRef,
    schema: Schema,
    ignore_nulls: bool,
    order_bys: Vec<PhysicalSortExpr>,
    is_reversed: bool,
    name: String,
    is_distinct: bool,
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    expr_fields: Vec<FieldRef>,
}

impl FrameArgs {
    fn new(args: &AccumulatorArgs) -> Self {
        Self {
            return_field: Arc::clone(&args.return_field),
            schema: args.schema.clone(),
            ignore_nulls: args.ignore_nulls,
            order_bys: args.order_bys.to_vec(),
            is_reversed: args.is_reversed,
            name: args.name.to_string(),
            is_distinct: args.is_distinct,
            exprs: args.exprs.to_vec(),
            expr_fields: args.expr_fields.to_vec(),
        }
    }

    fn args(&self) -> AccumulatorArgs<'_> {
        AccumulatorArgs {
            return_field: Arc::clone(&self.return_field),
            schema: &self.schema,
            ignore_nulls: self.ignore_nulls,
            order_bys: &self.order_bys,
            is_reversed: self.is_reversed,
            name: &self.name,
            is_distinct: self.is_distinct,
            exprs: &self.exprs,
            expr_fields: &self.expr_fields,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DoubleAggregate {
    Sum,
    Average,
}

/// A sum or average of doubles that adds the values in the order of the rows, starting from
/// zero, as Spark does. When rows can leave the frame, it keeps the values of the frame and adds
/// them anew once the frame has changed; otherwise it keeps a running sum.
#[derive(Debug)]
struct DoubleAccumulator {
    aggregate: DoubleAggregate,
    /// The values of the frame in the order of their rows, kept when rows can leave it. A NULL
    /// row holds 0.0: a sum that starts from zero is never -0.0, so adding 0.0 leaves it as it is.
    values: Option<VecDeque<f64>>,
    sum: f64,
    /// The number of rows with a value, in the frame or so far.
    count: u64,
    /// Whether `sum` is that of the kept values.
    current: bool,
}

impl DoubleAccumulator {
    fn new(aggregate: DoubleAggregate, sliding: bool) -> Self {
        Self {
            aggregate,
            values: sliding.then(VecDeque::new),
            sum: 0.0,
            count: 0,
            current: true,
        }
    }
}

impl Accumulator for DoubleAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(array) = values.first() else {
            return Ok(());
        };
        let array = array.as_primitive::<Float64Type>();
        match &mut self.values {
            Some(kept) => {
                if !array.is_empty() {
                    match array.nulls() {
                        None => kept.extend(array.values().iter().copied()),
                        Some(_) => kept.extend(array.iter().map(|value| value.unwrap_or(0.0))),
                    }
                    self.count += (array.len() - array.null_count()) as u64;
                    self.current = false;
                }
            }
            None => {
                for value in array.iter().flatten() {
                    self.sum += value;
                    self.count += 1;
                }
            }
        }
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(array) = values.first() else {
            return Ok(());
        };
        let Some(kept) = &mut self.values else {
            return internal_err!("retracting rows from a frame that only grows");
        };
        let rows = array.len();
        if rows > kept.len() {
            return internal_err!("retracting more rows than the window frame holds");
        }
        if rows > 0 {
            kept.drain(..rows);
            self.count -= (rows - array.null_count()) as u64;
            self.current = false;
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        self.values.is_some()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if let (false, Some(kept)) = (self.current, &self.values) {
            let (front, back) = kept.as_slices();
            let mut sum = 0.0;
            for value in front.iter().chain(back) {
                sum += value;
            }
            self.sum = sum;
            self.current = true;
        }
        let value = (self.count > 0).then(|| match self.aggregate {
            DoubleAggregate::Sum => self.sum,
            DoubleAggregate::Average => self.sum / self.count as f64,
        });
        Ok(ScalarValue::Float64(value))
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self
                .values
                .as_ref()
                .map_or(0, |kept| kept.capacity() * size_of::<f64>())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        not_impl_err!("the state of a window frame aggregate")
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        not_impl_err!("merging window frame aggregates")
    }
}

/// The most batches a frame keeps before they are concatenated into one.
const MAX_FRAME_BATCHES: usize = 32;

/// An accumulator that keeps the rows of a window frame in the order they entered it, and
/// evaluates a new accumulator of the aggregate over them when the frame has changed.
#[derive(Debug)]
struct FrameAccumulator {
    inner: Arc<AggregateUDF>,
    args: FrameArgs,
    /// The argument arrays of the rows in the frame, as added, with the memory of the arrays
    /// that the frame owns: a batch the window passed in is a slice of the window's input.
    batches: VecDeque<(Vec<ArrayRef>, usize)>,
    /// The number of rows of the first batch that have left the frame.
    skip: usize,
    /// The result for the rows in the frame, once evaluated.
    result: Option<ScalarValue>,
}

impl FrameAccumulator {
    /// Concatenates the rows of the frame into one batch, which the frame then owns.
    fn compact(&mut self) -> Result<()> {
        let columns = self.batches.front().map_or(0, |(batch, _)| batch.len());
        let mut merged = Vec::with_capacity(columns);
        for column in 0..columns {
            let arrays = self
                .batches
                .iter()
                .enumerate()
                .map(|(i, (batch, _))| {
                    let array = &batch[column];
                    if i == 0 {
                        array.slice(self.skip, array.len() - self.skip)
                    } else {
                        Arc::clone(array)
                    }
                })
                .collect::<Vec<_>>();
            merged.push(concat(
                &arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>(),
            )?);
        }
        let memory = merged.iter().map(|a| a.get_array_memory_size()).sum();
        self.batches.clear();
        self.batches.push_back((merged, memory));
        self.skip = 0;
        Ok(())
    }

    fn accumulate(&self) -> Result<Box<dyn Accumulator>> {
        let mut accumulator = self.inner.accumulator(self.args.args())?;
        for (i, (batch, _)) in self.batches.iter().enumerate() {
            if i == 0 && self.skip > 0 {
                let rest = batch
                    .iter()
                    .map(|array| array.slice(self.skip, array.len() - self.skip))
                    .collect::<Vec<_>>();
                accumulator.update_batch(&rest)?;
            } else {
                accumulator.update_batch(batch)?;
            }
        }
        Ok(accumulator)
    }
}

impl Accumulator for FrameAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.first().is_some_and(|array| !array.is_empty()) {
            self.batches.push_back((values.to_vec(), 0));
            self.result = None;
            if self.batches.len() > MAX_FRAME_BATCHES {
                self.compact()?;
            }
        }
        Ok(())
    }

    /// Removes the oldest rows, which are the ones that leave the frame.
    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let mut rows = values.first().map_or(0, |array| array.len());
        if rows > 0 {
            self.result = None;
        }
        while rows > 0 {
            let Some(available) = self
                .batches
                .front()
                .and_then(|(batch, _)| batch.first())
                .map(|array| array.len() - self.skip)
            else {
                return internal_err!("retracting more rows than the window frame holds");
            };
            if rows < available {
                self.skip += rows;
                rows = 0;
            } else {
                rows -= available;
                self.batches.pop_front();
                self.skip = 0;
            }
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if let Some(result) = &self.result {
            return Ok(result.clone());
        }
        let result = self.accumulate()?.evaluate()?;
        self.result = Some(result.clone());
        Ok(result)
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self.batches.capacity() * size_of_val(&(Vec::<ArrayRef>::new(), 0_usize))
            + self.batches.iter().map(|(_, memory)| memory).sum::<usize>()
            + self
                .result
                .as_ref()
                .map_or(0, |r| r.size() - size_of_val(r))
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.accumulate()?.state()
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        not_impl_err!(
            "{} over a sliding window frame does not merge states",
            self.inner.name()
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::{Result, ScalarValue};
    use datafusion_expr::function::AccumulatorArgs;
    use datafusion_expr::{AggregateUDF, AggregateUDFImpl};
    use datafusion_physical_expr::expressions::{Column, Literal};
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

    use super::SlidingFrameAggregate;
    use crate::aggregate::approx_percentile::ApproxPercentileCont;
    use crate::aggregate::average::avg_udaf;

    fn column(values: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(values.to_vec()))
    }

    #[test]
    fn frame_results_follow_the_rows_in_the_frame() -> Result<()> {
        let udaf =
            SlidingFrameAggregate::new(Arc::new(AggregateUDF::from(ApproxPercentileCont::new())));
        let schema = Schema::new(vec![Field::new("v", DataType::Int64, true)]);
        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("v", 0)),
            Arc::new(Literal::new(ScalarValue::Float64(Some(0.5)))),
        ];
        let expr_fields = vec![
            Arc::new(Field::new("v", DataType::Int64, true)),
            Arc::new(Field::new("p", DataType::Float64, false)),
        ];
        let mut accumulator = udaf.create_sliding_accumulator(AccumulatorArgs {
            return_field: Arc::new(Field::new("r", DataType::Int64, true)),
            schema: &schema,
            ignore_nulls: false,
            order_bys: &[],
            is_reversed: false,
            name: "r",
            is_distinct: false,
            exprs: &exprs,
            expr_fields: &expr_fields,
        })?;
        // A frame of 40 or 41 rows, entered one row at a time and left two at a time.
        let values = (0..200).map(|i| (i * 37) % 101).collect::<Vec<i64>>();
        let mut start = 0;
        for end in 1..=values.len() {
            accumulator.update_batch(&[column(&values[end - 1..end])])?;
            if end - start > 41 {
                accumulator.retract_batch(&[column(&values[start..start + 2])])?;
                start += 2;
            }
            let mut frame = values[start..end].to_vec();
            frame.sort_unstable();
            let expected = ScalarValue::Int64(Some(frame[frame.len().div_ceil(2) - 1]));
            assert_eq!(accumulator.evaluate()?, expected);
            assert_eq!(accumulator.evaluate()?, expected);
        }
        Ok(())
    }

    #[test]
    fn double_frames_add_values_in_row_order() -> Result<()> {
        let schema = Schema::new(vec![Field::new("v", DataType::Float64, true)]);
        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("v", 0))];
        let expr_fields = vec![Arc::new(Field::new("v", DataType::Float64, true))];
        let args = AccumulatorArgs {
            return_field: Arc::new(Field::new("r", DataType::Float64, true)),
            schema: &schema,
            ignore_nulls: false,
            order_bys: &[],
            is_reversed: false,
            name: "r",
            is_distinct: false,
            exprs: &exprs,
            expr_fields: &expr_fields,
        };
        let values =
            |values: &[Option<f64>]| -> ArrayRef { Arc::new(Float64Array::from(values.to_vec())) };
        let sum = SlidingFrameAggregate::new(datafusion::functions_aggregate::sum::sum_udaf());
        let mut sliding = sum.create_sliding_accumulator(args.clone())?;
        sliding.update_batch(&[values(&[Some(1e16), Some(0.1)])])?;
        assert_eq!(sliding.evaluate()?, ScalarValue::Float64(Some(1e16)));
        sliding.update_batch(&[values(&[Some(0.1)])])?;
        sliding.retract_batch(&[values(&[Some(1e16)])])?;
        assert_eq!(sliding.evaluate()?, ScalarValue::Float64(Some(0.2)));
        sliding.retract_batch(&[values(&[Some(0.1), Some(0.1)])])?;
        assert_eq!(sliding.evaluate()?, ScalarValue::Float64(None));

        // The values are added one by one from zero, which rounds as Spark does.
        let mut growing = sum.accumulator(args.clone())?;
        growing.update_batch(&[values(&[Some(0.1), Some(0.2), None, Some(0.3)])])?;
        assert_eq!(
            growing.evaluate()?,
            ScalarValue::Float64(Some(0.1 + 0.2 + 0.3))
        );

        let avg = SlidingFrameAggregate::new(avg_udaf());
        let mut average = avg.create_sliding_accumulator(args)?;
        average.update_batch(&[values(&[Some(1.0), None, Some(2.0)])])?;
        assert_eq!(average.evaluate()?, ScalarValue::Float64(Some(1.5)));
        average.retract_batch(&[values(&[Some(1.0), None])])?;
        assert_eq!(average.evaluate()?, ScalarValue::Float64(Some(2.0)));
        average.update_batch(&[values(&[None])])?;
        average.retract_batch(&[values(&[Some(2.0)])])?;
        assert_eq!(average.evaluate()?, ScalarValue::Float64(None));
        Ok(())
    }
}
