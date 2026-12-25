// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Float64Type};
use datafusion::common::{Result, ScalarValue, internal_err};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{
    Accumulator, AggregateUDFImpl, DistinctHandling, EmitTo, GroupsAccumulator, Signature,
    Volatility,
};

use crate::aggregate::moments::CoMoments;

/// A statistic of pairs of DOUBLE values, as Spark computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairStatistic {
    CovarianceSample,
    CovariancePopulation,
    Correlation,
}

impl PairStatistic {
    pub fn name(&self) -> &'static str {
        match self {
            Self::CovarianceSample => "covar_samp",
            Self::CovariancePopulation => "covar_pop",
            Self::Correlation => "corr",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::CovarianceSample,
            Self::CovariancePopulation,
            Self::Correlation,
        ]
        .into_iter()
        .find(|statistic| statistic.name() == name)
    }

    /// The number of buffer fields, which for a covariance leave out the second moments.
    fn state_len(&self) -> usize {
        match self {
            Self::Correlation => 6,
            _ => 4,
        }
    }

    /// The statistic, or NULL where Spark's division by zero gives NULL with ANSI off.
    pub(crate) fn evaluate(&self, m: &CoMoments) -> Option<f64> {
        if m.n == 0.0 {
            return None;
        }
        match self {
            Self::CovarianceSample => (m.n != 1.0).then(|| m.ck / (m.n - 1.0)),
            Self::CovariancePopulation => Some(m.ck / m.n),
            Self::Correlation => m.correlation(),
        }
    }

    fn state(&self, moments: &[CoMoments]) -> Vec<ArrayRef> {
        let fields: [fn(&CoMoments) -> f64; 6] = [
            |m| m.n,
            |m| m.x_avg,
            |m| m.y_avg,
            |m| m.ck,
            |m| m.x_mk,
            |m| m.y_mk,
        ];
        fields[..self.state_len()]
            .iter()
            .map(|f| Arc::new(Float64Array::from_iter_values(moments.iter().map(f))) as ArrayRef)
            .collect()
    }

    /// Calls `f` with the moments of each row of the state columns.
    fn for_each_state(&self, states: &[ArrayRef], mut f: impl FnMut(usize, CoMoments)) {
        let column = |i: usize| {
            states
                .get(i)
                .filter(|_| i < self.state_len())
                .map(|state| state.as_primitive::<Float64Type>().values().as_ref())
        };
        let (Some(n), Some(x_avg), Some(y_avg), Some(ck)) =
            (column(0), column(1), column(2), column(3))
        else {
            return;
        };
        let (x_mk, y_mk) = (column(4), column(5));
        for row in 0..n.len() {
            f(
                row,
                CoMoments {
                    n: n[row],
                    x_avg: x_avg[row],
                    y_avg: y_avg[row],
                    ck: ck[row],
                    x_mk: x_mk.map_or(0.0, |x_mk| x_mk[row]),
                    y_mk: y_mk.map_or(0.0, |y_mk| y_mk[row]),
                },
            );
        }
    }
}

/// `corr`, `covar_samp` and `covar_pop` of pairs of DOUBLE values. Spark's buffer treats the
/// first argument as `x` and the second as `y`, which sets the order of floating-point operations.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CoMomentAggregate {
    signature: Signature,
    statistic: PairStatistic,
}

impl CoMomentAggregate {
    pub fn new(statistic: PairStatistic) -> Self {
        Self {
            signature: Signature::exact(
                vec![DataType::Float64, DataType::Float64],
                Volatility::Immutable,
            ),
            statistic,
        }
    }

    pub fn statistic(&self) -> PairStatistic {
        self.statistic
    }
}

impl AggregateUDFImpl for CoMomentAggregate {
    fn name(&self) -> &str {
        self.statistic.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(CoMomentAccumulator {
            statistic: self.statistic,
            moments: CoMoments::default(),
        }))
    }

    fn state_fields(&self, _args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(["n", "x_avg", "y_avg", "ck", "x_mk", "y_mk"]
            .into_iter()
            .take(self.statistic.state_len())
            .map(|name| Field::new(name, DataType::Float64, true).into())
            .collect())
    }

    fn distinct_handling(&self) -> DistinctHandling {
        DistinctHandling::Unsupported
    }

    fn groups_accumulator_supported(&self, _args: AccumulatorArgs) -> bool {
        true
    }

    fn create_groups_accumulator(
        &self,
        _args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(Box::new(CoMomentGroupsAccumulator {
            statistic: self.statistic,
            moments: vec![],
        }))
    }
}

/// Calls `f` with the row, `x` and `y` of each pair with neither value NULL that the filter selects.
fn for_each_pair(
    values: &[ArrayRef],
    opt_filter: Option<&BooleanArray>,
    mut f: impl FnMut(usize, f64, f64),
) -> Result<()> {
    let [x, y] = values else {
        return internal_err!("expected two arguments, got {}", values.len());
    };
    let (x, y) = (
        x.as_primitive::<Float64Type>(),
        y.as_primitive::<Float64Type>(),
    );
    for row in 0..x.len() {
        if x.is_valid(row)
            && y.is_valid(row)
            && opt_filter.is_none_or(|filter| filter.is_valid(row) && filter.value(row))
        {
            f(row, x.value(row), y.value(row));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct CoMomentAccumulator {
    statistic: PairStatistic,
    moments: CoMoments,
}

impl Accumulator for CoMomentAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        for_each_pair(values, None, |_, x, y| self.moments.update(x, y))
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(self.statistic.evaluate(&self.moments)))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.statistic
            .state(&[self.moments])
            .iter()
            .map(|array| ScalarValue::try_from_array(array, 0))
            .collect()
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let moments = &mut self.moments;
        self.statistic
            .for_each_state(states, |_, other| moments.add_partial(&other));
        Ok(())
    }
}

#[derive(Debug)]
struct CoMomentGroupsAccumulator {
    statistic: PairStatistic,
    moments: Vec<CoMoments>,
}

impl GroupsAccumulator for CoMomentGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.moments.resize(total_num_groups, CoMoments::default());
        for_each_pair(values, opt_filter, |row, x, y| {
            self.moments[group_indices[row]].update(x, y)
        })
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.moments.resize(total_num_groups, CoMoments::default());
        let moments = &mut self.moments;
        self.statistic.for_each_state(values, |row, other| {
            moments[group_indices[row]].add_partial(&other)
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
        let rows = values.first().map_or(0, |array| array.len());
        let mut moments = vec![CoMoments::default(); rows];
        for_each_pair(values, opt_filter, |row, x, y| moments[row].update(x, y))?;
        Ok(self.statistic.state(&moments))
    }

    fn size(&self) -> usize {
        self.moments.capacity() * size_of::<CoMoments>()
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
        let x = values(&[Some(0.3), Some(0.1), None, Some(0.7), Some(0.2)]);
        let y = values(&[Some(1.0), None, Some(2.0), Some(4.5), Some(0.25)]);
        for statistic in [
            PairStatistic::CovarianceSample,
            PairStatistic::CovariancePopulation,
            PairStatistic::Correlation,
        ] {
            let udaf = CoMomentAggregate::new(statistic);
            let mut single = CoMomentAccumulator {
                statistic,
                moments: CoMoments::default(),
            };
            single.update_batch(&[Arc::clone(&x), Arc::clone(&y)])?;
            let mut grouped = CoMomentGroupsAccumulator {
                statistic: udaf.statistic(),
                moments: vec![],
            };
            grouped.update_batch(&[Arc::clone(&x), Arc::clone(&y)], &[0; 5], None, 1)?;
            let expected = single.evaluate()?;
            let actual = ScalarValue::try_from_array(&grouped.evaluate(EmitTo::All)?, 0)?;
            assert_eq!(actual, expected);
            assert!(matches!(expected, ScalarValue::Float64(Some(_))));
        }
        Ok(())
    }

    #[test]
    fn a_single_pair_has_no_sample_covariance() -> Result<()> {
        let mut sample = CoMomentAccumulator {
            statistic: PairStatistic::CovarianceSample,
            moments: CoMoments::default(),
        };
        sample.update_batch(&[values(&[Some(1.0)]), values(&[Some(2.0)])])?;
        assert_eq!(sample.evaluate()?, ScalarValue::Float64(None));
        Ok(())
    }
}
