// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::mem::size_of_val;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Float64Type};
use datafusion::common::{Result, ScalarValue, internal_err};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{
    Accumulator, AggregateUDFImpl, EmitTo, GroupsAccumulator, Signature, Volatility,
};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::accumulate::accumulate;

use crate::aggregate::moments::CentralMoments;

/// A statistic of the central moments of DOUBLE values, as Spark computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MomentStatistic {
    VarianceSample,
    VariancePopulation,
    StddevSample,
    StddevPopulation,
    Skewness,
    Kurtosis,
}

impl MomentStatistic {
    pub fn name(&self) -> &'static str {
        match self {
            Self::VarianceSample => "var_samp",
            Self::VariancePopulation => "var_pop",
            Self::StddevSample => "stddev_samp",
            Self::StddevPopulation => "stddev_pop",
            Self::Skewness => "skewness",
            Self::Kurtosis => "kurtosis",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::VarianceSample,
            Self::VariancePopulation,
            Self::StddevSample,
            Self::StddevPopulation,
            Self::Skewness,
            Self::Kurtosis,
        ]
        .into_iter()
        .find(|statistic| statistic.name() == name)
    }

    /// The highest moment the statistic reads.
    pub(crate) fn order(&self) -> u8 {
        match self {
            Self::Skewness => 3,
            Self::Kurtosis => 4,
            _ => 2,
        }
    }

    /// The statistic, or NULL where Spark's division by zero gives NULL with ANSI off.
    pub(crate) fn evaluate(&self, m: &CentralMoments) -> Option<f64> {
        let divide = |dividend: f64, divisor: f64| (divisor != 0.0).then(|| dividend / divisor);
        if m.n == 0.0 {
            return None;
        }
        match self {
            Self::VarianceSample => divide(m.m2, m.n - 1.0),
            Self::VariancePopulation => divide(m.m2, m.n),
            Self::StddevSample => divide(m.m2, m.n - 1.0).map(f64::sqrt),
            Self::StddevPopulation => divide(m.m2, m.n).map(f64::sqrt),
            Self::Skewness if m.m2 != 0.0 => divide(m.n.sqrt() * m.m3, (m.m2 * m.m2 * m.m2).sqrt()),
            Self::Kurtosis if m.m2 != 0.0 => divide(m.n * m.m4, m.m2 * m.m2).map(|k| k - 3.0),
            Self::Skewness | Self::Kurtosis => None,
        }
    }

    pub fn state_fields(&self, args: &StateFieldsArgs) -> Vec<FieldRef> {
        if args.is_distinct {
            let item = Arc::new(Field::new_list_field(DataType::Float64, true));
            return vec![Field::new("values", DataType::List(item), true).into()];
        }
        ["n", "avg", "m2", "m3", "m4"]
            .into_iter()
            .take(self.order() as usize + 1)
            .map(|name| Field::new(name, DataType::Float64, true).into())
            .collect()
    }

    pub fn accumulator(&self, args: &AccumulatorArgs) -> Box<dyn Accumulator> {
        Box::new(CentralMomentAccumulator::new(*self, args.is_distinct))
    }

    pub fn groups_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(CentralMomentGroupsAccumulator {
            statistic: *self,
            moments: vec![],
        })
    }

    fn state(&self, moments: &[CentralMoments]) -> Vec<ArrayRef> {
        let fields: [fn(&CentralMoments) -> f64; 5] =
            [|m| m.n, |m| m.avg, |m| m.m2, |m| m.m3, |m| m.m4];
        fields[..self.order() as usize + 1]
            .iter()
            .map(|f| Arc::new(Float64Array::from_iter_values(moments.iter().map(f))) as ArrayRef)
            .collect()
    }

    /// Calls `f` with the moments of each row of the state columns.
    fn for_each_state(&self, states: &[ArrayRef], mut f: impl FnMut(usize, CentralMoments)) {
        let column = |i: usize| {
            states
                .get(i)
                .filter(|_| i <= self.order() as usize)
                .map(|state| state.as_primitive::<Float64Type>().values().as_ref())
        };
        let (Some(n), Some(avg), Some(m2)) = (column(0), column(1), column(2)) else {
            return;
        };
        let (m3, m4) = (column(3), column(4));
        for row in 0..n.len() {
            f(
                row,
                CentralMoments {
                    n: n[row],
                    avg: avg[row],
                    m2: m2[row],
                    m3: m3.map_or(0.0, |m3| m3[row]),
                    m4: m4.map_or(0.0, |m4| m4[row]),
                },
            );
        }
    }
}

/// An aggregate of the central moments of DOUBLE values.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CentralMomentAggregate {
    signature: Signature,
    statistic: MomentStatistic,
}

impl CentralMomentAggregate {
    pub fn new(statistic: MomentStatistic) -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Float64], Volatility::Immutable),
            statistic,
        }
    }

    pub fn statistic(&self) -> MomentStatistic {
        self.statistic
    }
}

impl AggregateUDFImpl for CentralMomentAggregate {
    fn name(&self) -> &str {
        self.statistic.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(self.statistic.accumulator(&acc_args))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(self.statistic.state_fields(&args))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        _args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(self.statistic.groups_accumulator())
    }
}

/// The DOUBLE key of a value under DISTINCT, with -0.0 as 0.0 and every NaN alike.
fn distinct_key(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

#[derive(Debug)]
struct CentralMomentAccumulator {
    statistic: MomentStatistic,
    moments: CentralMoments,
    /// With DISTINCT, the distinct values in the order they came, and their keys.
    distinct: Option<(Vec<f64>, HashSet<u64>)>,
}

impl CentralMomentAccumulator {
    fn new(statistic: MomentStatistic, distinct: bool) -> Self {
        Self {
            statistic,
            moments: CentralMoments::default(),
            distinct: distinct.then(Default::default),
        }
    }

    fn add(&mut self, value: f64) {
        match &mut self.distinct {
            Some((values, keys)) => {
                let key = distinct_key(value);
                if keys.insert(key) {
                    values.push(f64::from_bits(key));
                }
            }
            None => self.moments.update(value, self.statistic.order()),
        }
    }
}

impl Accumulator for CentralMomentAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(array) = values.first() else {
            return internal_err!("{} expects one argument", self.statistic.name());
        };
        for value in array.as_primitive::<Float64Type>().iter().flatten() {
            self.add(value);
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let moments = match &self.distinct {
            Some((values, _)) => {
                let mut moments = CentralMoments::default();
                for &value in values {
                    moments.update(value, self.statistic.order());
                }
                moments
            }
            None => self.moments,
        };
        Ok(ScalarValue::Float64(self.statistic.evaluate(&moments)))
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self.distinct.as_ref().map_or(0, |(values, keys)| {
                values.capacity() * size_of::<f64>() + keys.capacity() * size_of::<u64>()
            })
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        match &self.distinct {
            Some((values, _)) => {
                let values = values.iter().map(|&v| ScalarValue::Float64(Some(v)));
                let list =
                    ScalarValue::new_list(&values.collect::<Vec<_>>(), &DataType::Float64, true);
                Ok(vec![ScalarValue::List(list)])
            }
            None => Ok(self
                .statistic
                .state(&[self.moments])
                .iter()
                .map(|array| ScalarValue::try_from_array(array, 0))
                .collect::<Result<_>>()?),
        }
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if self.distinct.is_some() {
            let Some(lists) = states.first() else {
                return internal_err!("{} expects a list of values", self.statistic.name());
            };
            let lists: &ListArray = lists.as_list::<i32>();
            for list in lists.iter().flatten() {
                for value in list.as_primitive::<Float64Type>().iter().flatten() {
                    self.add(value);
                }
            }
            return Ok(());
        }
        let order = self.statistic.order();
        let moments = &mut self.moments;
        self.statistic
            .for_each_state(states, |_, other| moments.add_partial(&other, order));
        Ok(())
    }
}

#[derive(Debug)]
struct CentralMomentGroupsAccumulator {
    statistic: MomentStatistic,
    moments: Vec<CentralMoments>,
}

impl GroupsAccumulator for CentralMomentGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        let Some(array) = values.first() else {
            return internal_err!("{} expects one argument", self.statistic.name());
        };
        self.moments
            .resize(total_num_groups, CentralMoments::default());
        let order = self.statistic.order();
        accumulate(
            group_indices,
            array.as_primitive::<Float64Type>(),
            opt_filter,
            |group, value| self.moments[group].update(value, order),
        );
        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.moments
            .resize(total_num_groups, CentralMoments::default());
        let order = self.statistic.order();
        let moments = &mut self.moments;
        self.statistic.for_each_state(values, |row, other| {
            moments[group_indices[row]].add_partial(&other, order)
        });
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let moments = emit_to.take_needed(&mut self.moments);
        Ok(Arc::new(Float64Array::from_iter(
            moments.iter().map(|m| self.statistic.evaluate(m)),
        )))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let moments = emit_to.take_needed(&mut self.moments);
        Ok(self.statistic.state(&moments))
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let Some(array) = values.first() else {
            return internal_err!("{} expects one argument", self.statistic.name());
        };
        let array = array.as_primitive::<Float64Type>();
        let order = self.statistic.order();
        let moments = (0..array.len())
            .map(|row| {
                let mut moments = CentralMoments::default();
                if array.is_valid(row)
                    && opt_filter.is_none_or(|filter| filter.is_valid(row) && filter.value(row))
                {
                    moments.update(array.value(row), order);
                }
                moments
            })
            .collect::<Vec<_>>();
        Ok(self.statistic.state(&moments))
    }

    fn size(&self) -> usize {
        self.moments.capacity() * size_of::<CentralMoments>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(values: &[Option<f64>]) -> ArrayRef {
        Arc::new(Float64Array::from(values.to_vec()))
    }

    #[test]
    fn grouped_and_single_accumulators_agree() -> Result<()> {
        let input = values(&[Some(0.1), None, Some(0.2), Some(0.7), Some(0.3)]);
        for statistic in [
            MomentStatistic::VarianceSample,
            MomentStatistic::StddevPopulation,
            MomentStatistic::Kurtosis,
        ] {
            let mut single = CentralMomentAccumulator::new(statistic, false);
            single.update_batch(&[Arc::clone(&input)])?;
            let mut grouped = statistic.groups_accumulator();
            grouped.update_batch(&[Arc::clone(&input)], &[0, 0, 0, 0, 0], None, 1)?;
            let expected = single.evaluate()?;
            let actual = ScalarValue::try_from_array(&grouped.evaluate(EmitTo::All)?, 0)?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn distinct_values_count_once() -> Result<()> {
        let mut distinct = CentralMomentAccumulator::new(MomentStatistic::VariancePopulation, true);
        distinct.update_batch(&[values(&[Some(1.0), Some(1.0), Some(-0.0), Some(0.0)])])?;
        let state = distinct.state()?;
        let mut merged = CentralMomentAccumulator::new(MomentStatistic::VariancePopulation, true);
        let state = state
            .iter()
            .map(|value| value.to_array())
            .collect::<Result<Vec<_>>>()?;
        merged.merge_batch(&state)?;
        merged.update_batch(&[values(&[Some(3.0), Some(1.0)])])?;
        let mut expected =
            CentralMomentAccumulator::new(MomentStatistic::VariancePopulation, false);
        expected.update_batch(&[values(&[Some(1.0), Some(0.0), Some(3.0)])])?;
        assert_eq!(merged.evaluate()?, expected.evaluate()?);
        Ok(())
    }

    #[test]
    fn a_single_value_has_no_sample_variance() -> Result<()> {
        let mut sample = CentralMomentAccumulator::new(MomentStatistic::StddevSample, false);
        sample.update_batch(&[values(&[Some(2.0)])])?;
        assert_eq!(sample.evaluate()?, ScalarValue::Float64(None));
        let mut population =
            CentralMomentAccumulator::new(MomentStatistic::StddevPopulation, false);
        population.update_batch(&[values(&[Some(2.0)])])?;
        assert_eq!(population.evaluate()?, ScalarValue::Float64(Some(0.0)));
        Ok(())
    }
}
