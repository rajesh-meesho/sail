// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::{DataType, FieldRef, Schema};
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

/// An aggregate function of a window expression whose frame does not grow, such as
/// `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW`. It behaves as the aggregate it wraps, except that
/// when the aggregate cannot retract the rows that leave the frame, its sliding accumulator keeps
/// the rows of the frame and evaluates the aggregate over them, as Spark does for such frames.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SlidingFrameAggregate {
    inner: Arc<AggregateUDF>,
}

impl SlidingFrameAggregate {
    pub fn new(inner: Arc<AggregateUDF>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &Arc<AggregateUDF> {
        &self.inner
    }

    fn wrap(inner: Arc<dyn AggregateUDFImpl>) -> Arc<dyn AggregateUDFImpl> {
        Arc::new(Self::new(Arc::new(AggregateUDF::new_from_shared_impl(
            inner,
        ))))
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
        let accumulator = self.inner.create_sliding_accumulator(args.clone())?;
        if accumulator.supports_retract_batch() {
            return Ok(accumulator);
        }
        Ok(Box::new(FrameAccumulator {
            inner: Arc::clone(&self.inner),
            args: FrameArgs::new(&args),
            batches: VecDeque::new(),
            skip: 0,
        }))
    }

    fn with_beneficial_ordering(
        self: Arc<Self>,
        beneficial_ordering: bool,
    ) -> Result<Option<Arc<dyn AggregateUDFImpl>>> {
        Ok(Arc::clone(self.inner.inner())
            .with_beneficial_ordering(beneficial_ordering)?
            .map(Self::wrap))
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

/// An accumulator that keeps the rows of a window frame in the order they entered it, and
/// evaluates a new accumulator of the aggregate over them.
#[derive(Debug)]
struct FrameAccumulator {
    inner: Arc<AggregateUDF>,
    args: FrameArgs,
    /// The argument arrays of the rows in the frame, as added.
    batches: VecDeque<Vec<ArrayRef>>,
    /// The number of rows of the first batch that have left the frame.
    skip: usize,
}

impl FrameAccumulator {
    fn accumulate(&self) -> Result<Box<dyn Accumulator>> {
        let mut accumulator = self.inner.accumulator(self.args.args())?;
        for (i, batch) in self.batches.iter().enumerate() {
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
            self.batches.push_back(values.to_vec());
        }
        Ok(())
    }

    /// Removes the oldest rows, which are the ones that leave the frame.
    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let mut rows = values.first().map_or(0, |array| array.len());
        while rows > 0 {
            let Some(available) = self
                .batches
                .front()
                .and_then(|batch| batch.first())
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
        self.accumulate()?.evaluate()
    }

    fn size(&self) -> usize {
        // The arrays are slices of the window's input, whose memory is counted there.
        size_of_val(self) + self.batches.capacity() * size_of_val(&Vec::<ArrayRef>::new())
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
