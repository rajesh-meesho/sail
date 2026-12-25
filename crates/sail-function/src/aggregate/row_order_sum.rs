// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::{DataType, FieldRef, Float64Type};
use datafusion::functions_aggregate::sum::sum_udaf;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::expr::{AggregateFunction, AggregateFunctionParams};
use datafusion_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion_expr::utils::AggregateOrderSensitivity;
use datafusion_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Documentation, Expr, GroupsAccumulator, Operator,
    ReversedUDAF, SetMonotonicity, Signature, StatisticsArgs,
};

/// DataFusion's `sum`, except that an accumulator of doubles adds the values one at a time in
/// the order of the rows, starting from 0.0, and adds partial sums in the order they arrive, as
/// Spark's `Sum` does. A sum over a batch otherwise adds the values in lanes, which rounds
/// differently. The grouped accumulator already adds each value to its group in order.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RowOrderSum {
    inner: Arc<AggregateUDF>,
}

impl Default for RowOrderSum {
    fn default() -> Self {
        Self::new()
    }
}

impl RowOrderSum {
    pub fn new() -> Self {
        Self { inner: sum_udaf() }
    }

    fn adds_in_row_order(args: &AccumulatorArgs) -> bool {
        !args.is_distinct
            && matches!(args.expr_fields, [field] if field.data_type() == &DataType::Float64)
            && args.return_field.data_type() == &DataType::Float64
    }
}

impl AggregateUDFImpl for RowOrderSum {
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

    fn display_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner.display_name(params)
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

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if Self::adds_in_row_order(&args) {
            return Ok(Box::new(RowOrderSumAccumulator::default()));
        }
        self.inner.accumulator(args)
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
        self.inner.create_sliding_accumulator(args)
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        self.inner.order_sensitivity()
    }

    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        // A simplified expression would no longer add in row order.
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
        ReversedUDAF::NotSupported
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner.coerce_types(arg_types)
    }

    fn value_from_stats(&self, _statistics_args: &StatisticsArgs) -> Option<ScalarValue> {
        None
    }

    fn default_value(&self, data_type: &DataType) -> Result<ScalarValue> {
        self.inner.default_value(data_type)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }

    fn set_monotonicity(&self, data_type: &DataType) -> SetMonotonicity {
        self.inner.inner().set_monotonicity(data_type)
    }
}

/// The sum of doubles, NULL until a value is added.
#[derive(Debug, Default)]
struct RowOrderSumAccumulator {
    sum: Option<f64>,
}

impl RowOrderSumAccumulator {
    fn add_all(&mut self, values: &ArrayRef) -> Result<()> {
        let Some(values) = values.as_primitive_opt::<Float64Type>() else {
            return internal_err!("sum expects doubles, got {}", values.data_type());
        };
        if values.null_count() == 0 {
            if let Some((&first, rest)) = values.values().split_first() {
                let mut sum = self.sum.unwrap_or(0.0) + first;
                for &value in rest {
                    sum += value;
                }
                self.sum = Some(sum);
            }
        } else {
            for value in values.iter().flatten() {
                self.sum = Some(self.sum.unwrap_or(0.0) + value);
            }
        }
        Ok(())
    }
}

impl Accumulator for RowOrderSumAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let [values] = values else {
            return internal_err!("sum expects one argument");
        };
        self.add_all(values)
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let [sums] = states else {
            return internal_err!("sum expects one state column");
        };
        self.add_all(sums)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Float64(self.sum)])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(self.sum))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::Float64Array;

    use super::*;

    #[test]
    fn sums_add_rows_and_partial_sums_in_order() -> Result<()> {
        let values: Vec<f64> = (0..1000)
            .map(|i| f64::from(i) * 0.37 / 7.0 - 300.0)
            .collect();
        let mut accumulator = RowOrderSumAccumulator::default();
        assert_eq!(accumulator.evaluate()?, ScalarValue::Float64(None));
        let array: ArrayRef = Arc::new(Float64Array::from(values.clone()));
        accumulator.update_batch(&[Arc::clone(&array)])?;
        let expected = values.iter().fold(0.0, |sum, value| sum + value);
        assert_eq!(
            accumulator.evaluate()?,
            ScalarValue::Float64(Some(expected))
        );

        let mut merged = RowOrderSumAccumulator::default();
        let partial: ArrayRef = Arc::new(Float64Array::from(vec![None, Some(-0.0), Some(1e16)]));
        merged.merge_batch(&[partial])?;
        assert_eq!(merged.evaluate()?, ScalarValue::Float64(Some(1e16)));

        let mut nulls = RowOrderSumAccumulator::default();
        let array: ArrayRef = Arc::new(Float64Array::from(vec![None, Some(-0.0), None]));
        nulls.update_batch(&[array])?;
        assert_eq!(nulls.evaluate()?, ScalarValue::Float64(Some(0.0)));
        Ok(())
    }
}
