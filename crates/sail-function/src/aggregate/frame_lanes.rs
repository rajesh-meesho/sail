// SPDX-License-Identifier: Apache-2.0

//! Neighbouring ROWS frames of a window, evaluated together. Spark evaluates each sliding frame
//! anew, updating the aggregate with the rows of the frame in order, and a floating-point result
//! depends on that order. The updates of one frame form a chain of dependent operations, but the
//! frames of neighbouring rows are independent, so they are updated side by side, one per lane,
//! each with the rows of its frame in order.

use std::collections::VecDeque;
use std::mem::size_of_val;

use datafusion::arrow::array::{Array, ArrayRef, AsArray};
use datafusion::arrow::datatypes::{DataType, Float64Type};
use datafusion::functions_aggregate::sum::Sum;
use datafusion_common::{Result, ScalarValue, internal_err, not_impl_err};
use datafusion_expr::{Accumulator, AggregateUDF};

use crate::aggregate::average::Avg;
use crate::aggregate::central_moment::{CentralMomentAggregate, MomentStatistic};
use crate::aggregate::co_moment::{CoMomentAggregate, PairStatistic};
use crate::aggregate::moments::{CentralMoments, CoMoments};

/// The number of frames evaluated together. A window expression evaluated in lanes is planned
/// with a frame that ends `FRAME_LANES` rows after the frame as written, so that the accumulator
/// has the rows of the next frames when it evaluates one.
pub const FRAME_LANES: usize = 32;

/// The ROWS frame `preceding PRECEDING AND following FOLLOWING`, as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaneFrame {
    pub preceding: u64,
    pub following: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum LaneAggregate {
    Sum,
    Average,
    Moment(MomentStatistic),
    Pair(PairStatistic),
}

impl LaneAggregate {
    /// The aggregate `udaf` of arguments of `arg_types`, if its frames can be evaluated in lanes.
    pub(crate) fn try_new(
        udaf: &AggregateUDF,
        arg_types: &[DataType],
        distinct: bool,
    ) -> Option<Self> {
        if distinct {
            return None;
        }
        let inner = udaf.inner();
        match arg_types {
            [DataType::Float64] if inner.is::<Sum>() => Some(Self::Sum),
            [DataType::Float64] if inner.is::<Avg>() => Some(Self::Average),
            [DataType::Float64] => inner
                .downcast_ref::<CentralMomentAggregate>()
                .map(|func| Self::Moment(func.statistic())),
            [DataType::Float64, DataType::Float64] => inner
                .downcast_ref::<CoMomentAggregate>()
                .map(|func| Self::Pair(func.statistic())),
            _ => None,
        }
    }

    fn is_pair(&self) -> bool {
        matches!(self, Self::Pair(_))
    }
}

/// Whether the frames of the window aggregate `udaf` over arguments of `arg_types` can be
/// evaluated in lanes.
pub fn evaluates_in_lanes(udaf: &AggregateUDF, arg_types: &[DataType], distinct: bool) -> bool {
    LaneAggregate::try_new(udaf, arg_types, distinct).is_some()
}

/// The aggregate of a frame that starts at the first row of the partition.
#[derive(Debug, Default, Clone, Copy)]
struct PrefixState {
    sum: f64,
    count: u64,
    moments: CentralMoments,
    pairs: CoMoments,
}

#[derive(Debug)]
pub(crate) struct LaneAccumulator {
    aggregate: LaneAggregate,
    preceding: usize,
    following: usize,
    /// The first argument of the rows from row `base` of the partition, with 0.0 for a row
    /// without a value: a sum that starts from 0.0 is never -0.0, so adding 0.0 leaves it as it is.
    x: Vec<f64>,
    /// The second argument, for an aggregate of pairs.
    y: Vec<f64>,
    /// 1 for a row whose arguments are all not NULL, 0 otherwise.
    valid: Vec<u8>,
    base: usize,
    /// The first row of the frame that the window has reached.
    start: usize,
    /// The row whose result the next evaluation returns.
    row: usize,
    /// The results of the rows from `row` computed ahead.
    results: VecDeque<ScalarValue>,
    prefix: PrefixState,
    /// The end of the rows that `prefix` holds.
    prefix_end: usize,
    /// The arguments of the lanes when they read past the last row of the partition.
    scratch: (Vec<f64>, Vec<f64>, Vec<u8>),
}

impl LaneAccumulator {
    pub(crate) fn try_new(aggregate: LaneAggregate, frame: LaneFrame) -> Result<Self> {
        let (Ok(preceding), Ok(following)) = (
            usize::try_from(frame.preceding),
            usize::try_from(frame.following),
        ) else {
            return internal_err!("window frame bounds out of range: {frame:?}");
        };
        Ok(Self {
            aggregate,
            preceding,
            following,
            x: vec![],
            y: vec![],
            valid: vec![],
            base: 0,
            start: 0,
            row: 0,
            results: VecDeque::with_capacity(FRAME_LANES),
            prefix: PrefixState::default(),
            prefix_end: 0,
            scratch: (vec![], vec![], vec![]),
        })
    }

    fn end(&self) -> usize {
        self.base + self.x.len()
    }

    fn result(
        &self,
        sum: f64,
        count: u64,
        moments: &CentralMoments,
        pairs: &CoMoments,
    ) -> Option<f64> {
        match self.aggregate {
            LaneAggregate::Sum => (count > 0).then_some(sum),
            LaneAggregate::Average => (count > 0).then(|| sum / count as f64),
            LaneAggregate::Moment(statistic) => statistic.evaluate(moments),
            LaneAggregate::Pair(statistic) => statistic.evaluate(pairs),
        }
    }

    /// Computes the result of the row `self.row`, and of the rows after it whose frames are
    /// in the lanes.
    fn compute(&mut self) -> Result<()> {
        let row = self.row;
        let end = self.end();
        if row >= end {
            return internal_err!("evaluating window row {row} before it was added");
        }
        if row <= self.preceding {
            // The frame starts at the first row, so it holds a prefix of the rows.
            let frame_end = row
                .saturating_add(self.following)
                .saturating_add(1)
                .min(end);
            while self.prefix_end < frame_end {
                let i = self.prefix_end - self.base;
                if self.valid[i] != 0 {
                    let value = self.x[i];
                    let prefix = &mut self.prefix;
                    match self.aggregate {
                        LaneAggregate::Sum | LaneAggregate::Average => {
                            prefix.sum += value;
                            prefix.count += 1;
                        }
                        LaneAggregate::Moment(statistic) => {
                            prefix.moments.update(value, statistic.order())
                        }
                        LaneAggregate::Pair(_) => prefix.pairs.update(value, self.y[i]),
                    }
                }
                self.prefix_end += 1;
            }
            let p = self.prefix;
            let value = self.result(p.sum, p.count, &p.moments, &p.pairs);
            self.results.push_back(ScalarValue::Float64(value));
            return Ok(());
        }
        // Lane `j` holds the frame of row `row + j`, which is `width` rows from `from + j`. Rows
        // past the last row added have no value, so the lanes stop there when the partition ends.
        let from = row - self.preceding;
        let width = self
            .preceding
            .saturating_add(self.following)
            .saturating_add(1)
            .min(end - from);
        let len = width + FRAME_LANES - 1;
        let rows = (end - row).min(FRAME_LANES);
        let i = from - self.base;
        let (x, y, valid) = if from + len <= end {
            let y = if self.aggregate.is_pair() {
                &self.y[i..i + len]
            } else {
                &[]
            };
            (&self.x[i..i + len], y, &self.valid[i..i + len])
        } else {
            // The partition ends within the lanes: the rows past its end have no value.
            let (x, y, valid) = &mut self.scratch;
            x.clear();
            x.extend_from_slice(&self.x[i..]);
            x.resize(len, 0.0);
            y.clear();
            if self.aggregate.is_pair() {
                y.extend_from_slice(&self.y[i..]);
                y.resize(len, 0.0);
            }
            valid.clear();
            valid.extend_from_slice(&self.valid[i..]);
            valid.resize(len, 0);
            (x.as_slice(), y.as_slice(), valid.as_slice())
        };
        let mut values = [None; FRAME_LANES];
        match self.aggregate {
            LaneAggregate::Sum | LaneAggregate::Average => {
                let sums = sum_lanes(x, width);
                let mut count = valid[..width].iter().map(|&v| u64::from(v)).sum::<u64>();
                for (j, value) in values.iter_mut().enumerate().take(rows) {
                    if j > 0 {
                        count = count + u64::from(valid[j - 1 + width]) - u64::from(valid[j - 1]);
                    }
                    *value = match self.aggregate {
                        LaneAggregate::Sum => (count > 0).then_some(sums[j]),
                        _ => (count > 0).then(|| sums[j] / count as f64),
                    };
                }
            }
            LaneAggregate::Moment(statistic) => {
                let lanes = moment_lanes(x, valid, width, statistic.order());
                for (value, moments) in values.iter_mut().zip(&lanes).take(rows) {
                    *value = statistic.evaluate(moments);
                }
            }
            LaneAggregate::Pair(statistic) => {
                let lanes = pair_lanes(x, y, valid, width);
                for (value, pairs) in values.iter_mut().zip(&lanes).take(rows) {
                    *value = statistic.evaluate(pairs);
                }
            }
        }
        self.results
            .extend(values[..rows].iter().map(|&v| ScalarValue::Float64(v)));
        Ok(())
    }
}

/// The sums of the lanes, each adding `width` values in order, starting from 0.0.
fn sum_lanes(x: &[f64], width: usize) -> [f64; FRAME_LANES] {
    let mut sums = [0.0; FRAME_LANES];
    for k in 0..width {
        let Some(values) = x[k..].first_chunk::<FRAME_LANES>() else {
            break;
        };
        for (sum, value) in sums.iter_mut().zip(values) {
            *sum += value;
        }
    }
    sums
}

fn moment_lanes(x: &[f64], valid: &[u8], width: usize, order: u8) -> [CentralMoments; FRAME_LANES] {
    match order {
        4 => moment_lanes_of::<4>(x, valid, width),
        3 => moment_lanes_of::<3>(x, valid, width),
        _ => moment_lanes_of::<2>(x, valid, width),
    }
}

/// The moments of the lanes up to `ORDER`. When every row has a value, the count is the same in
/// every lane, and each moment is kept in its own array, so the lanes update without branches.
fn moment_lanes_of<const ORDER: u8>(
    x: &[f64],
    valid: &[u8],
    width: usize,
) -> [CentralMoments; FRAME_LANES] {
    if valid[..width + FRAME_LANES - 1].contains(&0) {
        let mut lanes = [CentralMoments::default(); FRAME_LANES];
        for k in 0..width {
            let (Some(values), Some(valid)) = (
                x[k..].first_chunk::<FRAME_LANES>(),
                valid[k..].first_chunk::<FRAME_LANES>(),
            ) else {
                break;
            };
            for ((moments, &value), &valid) in lanes.iter_mut().zip(values).zip(valid) {
                if valid != 0 {
                    moments.update(value, ORDER);
                }
            }
        }
        return lanes;
    }
    let mut avg = [0.0; FRAME_LANES];
    let mut m2 = [0.0; FRAME_LANES];
    let mut m3 = [0.0; FRAME_LANES];
    let mut m4 = [0.0; FRAME_LANES];
    for k in 0..width {
        let Some(values) = x[k..].first_chunk::<FRAME_LANES>() else {
            break;
        };
        // The operations of `CentralMoments::update`, with the count of rows so far.
        let n = (k + 1) as f64;
        for j in 0..FRAME_LANES {
            let delta = values[j] - avg[j];
            let delta_n = delta / n;
            let m2_new = m2[j] + delta * (delta - delta_n);
            if ORDER >= 3 {
                let delta2 = delta * delta;
                let delta_n2 = delta_n * delta_n;
                let m3_new = m3[j] - 3.0 * delta_n * m2_new + delta * (delta2 - delta_n2);
                if ORDER >= 4 {
                    m4[j] = m4[j] - 4.0 * delta_n * m3_new - 6.0 * delta_n2 * m2_new
                        + delta * (delta * delta2 - delta_n * delta_n2);
                }
                m3[j] = m3_new;
            }
            avg[j] += delta_n;
            m2[j] = m2_new;
        }
    }
    let n = width as f64;
    std::array::from_fn(|j| CentralMoments {
        n,
        avg: avg[j],
        m2: m2[j],
        m3: m3[j],
        m4: m4[j],
    })
}

/// The moments of pairs of the lanes, with the branch-free form of [`moment_lanes_of`] when
/// every row has a value.
fn pair_lanes(x: &[f64], y: &[f64], valid: &[u8], width: usize) -> [CoMoments; FRAME_LANES] {
    if valid[..width + FRAME_LANES - 1].contains(&0) {
        let mut lanes = [CoMoments::default(); FRAME_LANES];
        for k in 0..width {
            let (Some(xs), Some(ys), Some(valid)) = (
                x[k..].first_chunk::<FRAME_LANES>(),
                y[k..].first_chunk::<FRAME_LANES>(),
                valid[k..].first_chunk::<FRAME_LANES>(),
            ) else {
                break;
            };
            for (((pairs, &x), &y), &valid) in lanes.iter_mut().zip(xs).zip(ys).zip(valid) {
                if valid != 0 {
                    pairs.update(x, y);
                }
            }
        }
        return lanes;
    }
    let mut x_avg = [0.0; FRAME_LANES];
    let mut y_avg = [0.0; FRAME_LANES];
    let mut ck = [0.0; FRAME_LANES];
    let mut x_mk = [0.0; FRAME_LANES];
    let mut y_mk = [0.0; FRAME_LANES];
    for k in 0..width {
        let (Some(xs), Some(ys)) = (
            x[k..].first_chunk::<FRAME_LANES>(),
            y[k..].first_chunk::<FRAME_LANES>(),
        ) else {
            break;
        };
        // The operations of `CoMoments::update`, with the count of rows so far.
        let n = (k + 1) as f64;
        for j in 0..FRAME_LANES {
            let dx = xs[j] - x_avg[j];
            let dy = ys[j] - y_avg[j];
            let x_avg_new = x_avg[j] + dx / n;
            let y_avg_new = y_avg[j] + dy / n;
            ck[j] += dx * (ys[j] - y_avg_new);
            x_mk[j] += dx * (xs[j] - x_avg_new);
            y_mk[j] += dy * (ys[j] - y_avg_new);
            x_avg[j] = x_avg_new;
            y_avg[j] = y_avg_new;
        }
    }
    let n = width as f64;
    std::array::from_fn(|j| CoMoments {
        n,
        x_avg: x_avg[j],
        y_avg: y_avg[j],
        ck: ck[j],
        x_mk: x_mk[j],
        y_mk: y_mk[j],
    })
}

impl Accumulator for LaneAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(x) = values.first() else {
            return internal_err!("a window aggregate without arguments");
        };
        let x = x.as_primitive::<Float64Type>();
        let y = if self.aggregate.is_pair() {
            let Some(y) = values.get(1) else {
                return internal_err!("a window aggregate of pairs with one argument");
            };
            Some(y.as_primitive::<Float64Type>())
        } else {
            None
        };
        if x.null_count() == 0 && y.is_none_or(|y| y.null_count() == 0) {
            self.x.extend_from_slice(x.values());
            if let Some(y) = y {
                self.y.extend_from_slice(y.values());
            }
            self.valid.resize(self.valid.len() + x.len(), 1);
            return Ok(());
        }
        for i in 0..x.len() {
            let valid = x.is_valid(i) && y.is_none_or(|y| y.is_valid(i));
            self.valid.push(u8::from(valid));
            self.x.push(if valid { x.value(i) } else { 0.0 });
            if let Some(y) = y {
                self.y.push(if valid { y.value(i) } else { 0.0 });
            }
        }
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let rows = values.first().map_or(0, |array| array.len());
        if self.start + rows > self.end() {
            return internal_err!("retracting more rows than the window frame holds");
        }
        self.start += rows;
        // Drop the rows before the frame once they are most of what is kept.
        let dropped = self.start - self.base;
        if dropped >= 4096 && dropped * 2 >= self.x.len() {
            self.x.drain(..dropped);
            if !self.y.is_empty() {
                self.y.drain(..dropped);
            }
            self.valid.drain(..dropped);
            self.base = self.start;
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if self.results.is_empty() {
            self.compute()?;
        }
        let Some(value) = self.results.pop_front() else {
            return internal_err!("no result for window row {}", self.row);
        };
        self.row += 1;
        Ok(value)
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + (self.x.capacity()
                + self.y.capacity()
                + self.scratch.0.capacity()
                + self.scratch.1.capacity())
                * size_of::<f64>()
            + self.valid.capacity()
            + self.scratch.2.capacity()
            + self.results.capacity() * size_of::<ScalarValue>()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        not_impl_err!("the state of a window frame aggregate")
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        not_impl_err!("merging window frame aggregates")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::Float64Array;

    use super::*;

    /// Evaluates the frames of every row as the window does, with the frame ending
    /// `FRAME_LANES` rows later than written.
    fn evaluate(
        aggregate: LaneAggregate,
        frame: LaneFrame,
        args: &[Vec<Option<f64>>],
    ) -> Result<Vec<Option<f64>>> {
        let rows = args[0].len();
        let arrays = args
            .iter()
            .map(|values| Arc::new(Float64Array::from(values.clone())) as ArrayRef)
            .collect::<Vec<_>>();
        let mut accumulator = LaneAccumulator::try_new(aggregate, frame)?;
        let (preceding, following) = (frame.preceding as usize, frame.following as usize);
        let (mut start, mut end) = (0, 0);
        let mut results = vec![];
        for row in 0..rows {
            let new_end = row
                .saturating_add(following)
                .saturating_add(FRAME_LANES + 1)
                .min(rows);
            let new_start = row.saturating_sub(preceding);
            let slice = |from: usize, to: usize| {
                arrays
                    .iter()
                    .map(|a| a.slice(from, to - from))
                    .collect::<Vec<_>>()
            };
            accumulator.update_batch(&slice(end, new_end))?;
            accumulator.retract_batch(&slice(start, new_start))?;
            (start, end) = (new_start, new_end);
            let ScalarValue::Float64(value) = accumulator.evaluate()? else {
                return internal_err!("expected a double");
            };
            results.push(value);
        }
        Ok(results)
    }

    /// Evaluates each frame anew, updating it with its rows in order, as Spark does.
    fn expected(
        aggregate: LaneAggregate,
        frame: LaneFrame,
        args: &[Vec<Option<f64>>],
    ) -> Vec<Option<f64>> {
        let rows = args[0].len();
        (0..rows)
            .map(|row| {
                let from = row.saturating_sub(frame.preceding as usize);
                let to = row
                    .saturating_add(frame.following as usize)
                    .saturating_add(1)
                    .min(rows);
                let mut p = PrefixState::default();
                for i in from..to {
                    let (Some(x), Some(y)) = (args[0][i], args.get(1).map_or(Some(0.0), |y| y[i]))
                    else {
                        continue;
                    };
                    match aggregate {
                        LaneAggregate::Sum | LaneAggregate::Average => {
                            p.sum += x;
                            p.count += 1;
                        }
                        LaneAggregate::Moment(statistic) => p.moments.update(x, statistic.order()),
                        LaneAggregate::Pair(_) => p.pairs.update(x, y),
                    }
                }
                match aggregate {
                    LaneAggregate::Sum => (p.count > 0).then_some(p.sum),
                    LaneAggregate::Average => (p.count > 0).then(|| p.sum / p.count as f64),
                    LaneAggregate::Moment(statistic) => statistic.evaluate(&p.moments),
                    LaneAggregate::Pair(statistic) => statistic.evaluate(&p.pairs),
                }
            })
            .collect()
    }

    #[derive(Debug, Clone, Copy)]
    enum Values {
        /// About one value in eleven is NULL.
        WithNulls,
        /// Every value is a number.
        Numbers,
        /// No NULLs, with infinities, NaN and negative zero among the numbers.
        Special,
    }

    fn values(rows: usize, seed: u64, kind: Values) -> Vec<Option<f64>> {
        let mut state = seed;
        (0..rows)
            .map(|row| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = state >> 33;
                let value = (bits % 100_000) as f64 / 7.0 - 3000.0;
                match kind {
                    Values::WithNulls => (!bits.is_multiple_of(11)).then_some(value),
                    Values::Numbers => Some(value),
                    Values::Special => Some(match row % 29 {
                        5 => f64::INFINITY,
                        11 => f64::NEG_INFINITY,
                        17 => f64::NAN,
                        23 => -0.0,
                        _ => value,
                    }),
                }
            })
            .collect()
    }

    #[test]
    fn lanes_match_frames_evaluated_anew() -> Result<()> {
        let aggregates = [
            LaneAggregate::Sum,
            LaneAggregate::Average,
            LaneAggregate::Moment(MomentStatistic::VarianceSample),
            LaneAggregate::Moment(MomentStatistic::Kurtosis),
            LaneAggregate::Pair(PairStatistic::Correlation),
        ];
        let frames = [
            (0, 0),
            (3, 0),
            (6, 2),
            (40, 0),
            (0, 5),
            (100, 100),
            (2, 1_000_000),
            (1, u64::MAX - FRAME_LANES as u64),
        ];
        let kinds = [Values::WithNulls, Values::Numbers, Values::Special];
        for (rows, kind, aggregate) in [1, 7, 33, 97, 300]
            .into_iter()
            .flat_map(|rows| kinds.map(|kind| (rows, kind)))
            .flat_map(|(rows, kind)| aggregates.map(|aggregate| (rows, kind, aggregate)))
        {
            let args = if aggregate.is_pair() {
                vec![values(rows, 1, kind), values(rows, 2, kind)]
            } else {
                vec![values(rows, 3, kind)]
            };
            for (preceding, following) in frames {
                let frame = LaneFrame {
                    preceding,
                    following,
                };
                let actual = evaluate(aggregate, frame, &args)?;
                let expected = expected(aggregate, frame, &args);
                let same = actual.iter().zip(&expected).all(|(a, e)| match (a, e) {
                    (Some(a), Some(e)) => a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
                    (None, None) => true,
                    _ => false,
                });
                assert!(same, "{aggregate:?} {frame:?} {rows} rows {kind:?}");
            }
        }
        Ok(())
    }
}
