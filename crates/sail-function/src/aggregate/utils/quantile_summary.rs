// SPDX-License-Identifier: Apache-2.0
// SPDX-FileComment: Credit: https://github.com/apache/spark/blob/32f7299601108917fb01920a54e084595b7b3bf8/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/util/QuantileSummaries.scala

use std::cmp::Ordering;
use std::mem::size_of_val;

use datafusion_common::ScalarValue;

// Greenwald-Khanna rank summary, following the buffered insertion and merge rules in
// Retain native numeric values to avoid Spark's lossy conversion through double.
const HEAD_SIZE: usize = 50000;

#[derive(Debug)]
pub(in crate::aggregate) struct Sample {
    pub value: ScalarValue,
    pub g: u64,
    pub delta: u64,
}

#[derive(Debug)]
pub(in crate::aggregate) struct QuantileSummary {
    pub sampled: Vec<Sample>,
    pub count: u64,
    head: Vec<ScalarValue>,
    relative_error: f64,
}

// A homogeneous numeric summary has a total order. Treat every NaN as greater
// than all finite values and infinities, consistently in insertion and merging.
fn compare(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    macro_rules! floats {
        ($a:expr, $b:expr) => {
            match ($a.is_nan(), $b.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => $a.partial_cmp($b).unwrap_or(Ordering::Equal),
            }
        };
    }
    match (a, b) {
        (ScalarValue::Float16(Some(a)), ScalarValue::Float16(Some(b))) => floats!(a, b),
        (ScalarValue::Float32(Some(a)), ScalarValue::Float32(Some(b))) => floats!(a, b),
        (ScalarValue::Float64(Some(a)), ScalarValue::Float64(Some(b))) => floats!(a, b),
        _ => a.partial_cmp(b).unwrap_or(Ordering::Equal),
    }
}

/// An integer key that orders numeric values as [`compare`] does: NaN after every other value,
/// and `-0.0` equal to `0.0`. Keys of different variants are never compared, since a summary
/// holds values of one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SortKey {
    Integer(i128),
    Float(u64),
}

fn float_key(value: f64) -> SortKey {
    if value.is_nan() {
        return SortKey::Float(u64::MAX);
    }
    // Adding 0.0 turns -0.0 into 0.0. Flipping the sign bit of a positive value, or every bit of
    // a negative one, orders the bits as the values.
    let bits = (value + 0.0).to_bits();
    let bits = if bits >> 63 == 0 {
        bits | (1 << 63)
    } else {
        !bits
    };
    SortKey::Float(bits)
}

fn sort_key(value: &ScalarValue) -> Option<SortKey> {
    let key = match value {
        ScalarValue::Int8(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::Int16(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::Int32(Some(v)) | ScalarValue::Date32(Some(v)) => {
            SortKey::Integer(i128::from(*v))
        }
        ScalarValue::Int64(Some(v))
        | ScalarValue::Date64(Some(v))
        | ScalarValue::TimestampSecond(Some(v), _)
        | ScalarValue::TimestampMillisecond(Some(v), _)
        | ScalarValue::TimestampMicrosecond(Some(v), _)
        | ScalarValue::TimestampNanosecond(Some(v), _) => SortKey::Integer(i128::from(*v)),
        ScalarValue::UInt8(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::UInt16(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::UInt32(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::UInt64(Some(v)) => SortKey::Integer(i128::from(*v)),
        ScalarValue::Decimal128(Some(v), _, _) => SortKey::Integer(*v),
        ScalarValue::Float16(Some(v)) => float_key(f64::from(*v)),
        ScalarValue::Float32(Some(v)) => float_key(f64::from(*v)),
        ScalarValue::Float64(Some(v)) => float_key(*v),
        _ => return None,
    };
    Some(key)
}

/// Sorts values of one type as `sort_by(compare)` does, comparing precomputed keys when every
/// value has one. Both sorts keep equal values in their input order.
fn sort_values(values: &mut [ScalarValue]) {
    let homogeneous = values
        .first()
        .is_some_and(|first| values.iter().all(|v| v.data_type() == first.data_type()));
    if homogeneous && values.iter().all(|v| sort_key(v).is_some()) {
        values.sort_by_cached_key(sort_key);
    } else {
        values.sort_by(compare);
    }
}

impl QuantileSummary {
    pub fn new(accuracy: usize) -> Self {
        Self {
            sampled: vec![],
            count: 0,
            head: vec![],
            relative_error: 1.0 / accuracy as f64,
        }
    }

    pub fn insert(&mut self, value: ScalarValue) {
        self.head.push(value);
        if self.head.len() == HEAD_SIZE {
            self.compress();
        }
    }

    pub fn compress(&mut self) {
        if !self.head.is_empty() {
            sort_values(&mut self.head);
            let mut samples = std::mem::take(&mut self.sampled).into_iter().peekable();
            let mut merged = Vec::with_capacity(samples.len() + self.head.len());
            let head_len = self.head.len();
            for (index, value) in self.head.drain(..).enumerate() {
                while samples
                    .peek()
                    .is_some_and(|s| compare(&s.value, &value) != Ordering::Greater)
                {
                    merged.extend(samples.next());
                }
                self.count += 1;
                let delta =
                    if merged.is_empty() || (samples.peek().is_none() && index + 1 == head_len) {
                        0
                    } else {
                        (2.0 * self.relative_error * self.count as f64).floor() as u64
                    };
                merged.push(Sample { value, g: 1, delta });
            }
            merged.extend(samples);
            self.sampled = merged;
        }
        self.compress_samples();
    }

    fn compress_samples(&mut self) {
        let threshold = 2.0 * self.relative_error * self.count as f64;
        let mut samples = std::mem::take(&mut self.sampled).into_iter();
        let Some(first) = samples.next() else {
            return;
        };
        let mut result = Vec::new();
        if let Some(mut head) = samples.next_back() {
            for sample in samples.rev() {
                if ((sample.g + head.g + head.delta) as f64) < threshold {
                    head.g += sample.g;
                } else {
                    result.push(head);
                    head = sample;
                }
            }
            result.push(head);
        }
        result.push(first);
        result.reverse();
        self.sampled = result;
    }

    pub fn merge(&mut self, sampled: Vec<Sample>, count: u64) {
        self.compress();
        if count == 0 {
            return;
        }
        if self.count == 0 {
            self.sampled = sampled;
            self.count = count;
            return;
        }
        let self_delta = (2.0 * self.relative_error * count as f64).floor() as u64;
        let other_delta = (2.0 * self.relative_error * self.count as f64).floor() as u64;
        let mut left = std::mem::take(&mut self.sampled).into_iter().peekable();
        let mut right = sampled.into_iter().peekable();
        let mut merged = Vec::with_capacity(left.len() + right.len());
        let mut left_seen = false;
        let mut right_seen = false;
        while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
            let (sample, delta) = if compare(&a.value, &b.value) == Ordering::Less {
                left_seen = true;
                (left.next(), if right_seen { self_delta } else { 0 })
            } else {
                right_seen = true;
                (right.next(), if left_seen { other_delta } else { 0 })
            };
            if let Some(mut sample) = sample {
                sample.delta += delta;
                merged.push(sample);
            }
        }
        merged.extend(left);
        merged.extend(right);
        self.count += count;
        self.sampled = merged;
        self.compress_samples();
    }

    // Called only on a nonempty compressed summary and a validated percentage.
    pub fn quantile(&self, percentile: f64) -> ScalarValue {
        let first = &self.sampled[0];
        let last = &self.sampled[self.sampled.len() - 1];
        if percentile <= self.relative_error {
            return first.value.clone();
        }
        if percentile >= 1.0 - self.relative_error {
            return last.value.clone();
        }
        let target_error = self
            .sampled
            .iter()
            .map(|s| s.g + s.delta)
            .max()
            .unwrap_or(0)
            / 2;
        let rank = (percentile * self.count as f64).ceil() as u64;
        let mut min_rank = 0;
        for sample in &self.sampled {
            min_rank += sample.g;
            if min_rank + sample.delta <= rank + target_error && rank <= min_rank + target_error {
                return sample.value.clone();
            }
        }
        last.value.clone()
    }

    // Called only on a nonempty compressed summary and validated percentages.
    pub fn quantiles(&self, percentiles: &[f64]) -> Vec<ScalarValue> {
        if let [percentile] = percentiles {
            return vec![self.quantile(*percentile)];
        }
        let first = &self.sampled[0];
        let last = &self.sampled[self.sampled.len() - 1];
        let mut target_error = None;
        let mut sample = first;
        let mut remaining = self.sampled[1..].iter();
        let mut min_rank = first.g;
        let mut query = |percentile: f64| {
            if percentile <= self.relative_error {
                return first.value.clone();
            }
            if percentile >= 1.0 - self.relative_error {
                return last.value.clone();
            }
            let error = *target_error.get_or_insert_with(|| {
                self.sampled
                    .iter()
                    .map(|s| s.g + s.delta)
                    .max()
                    .unwrap_or(0)
                    / 2
            });
            let rank = (percentile * self.count as f64).ceil() as u64;
            loop {
                if min_rank + sample.delta <= rank + error && rank <= min_rank + error {
                    break;
                }
                let Some(next) = remaining.next() else {
                    break;
                };
                sample = next;
                min_rank += sample.g;
            }
            // Keep the cursor on the match so repeated ranks reuse the observation.
            sample.value.clone()
        };
        if percentiles.windows(2).all(|pair| pair[0] <= pair[1])
            || percentiles
                .iter()
                .all(|p| *p <= self.relative_error || *p >= 1.0 - self.relative_error)
        {
            return percentiles.iter().map(|p| query(*p)).collect();
        }
        let mut positions = (0..percentiles.len()).collect::<Vec<_>>();
        positions.sort_unstable_by(|a, b| percentiles[*a].total_cmp(&percentiles[*b]));
        let mut values = vec![ScalarValue::Null; percentiles.len()];
        for position in positions {
            values[position] = query(percentiles[position]);
        }
        values
    }

    pub fn size(&self) -> usize {
        size_of_val(self)
            + self.head.capacity() * size_of_val(&ScalarValue::Null)
            + self.sampled.capacity() * std::mem::size_of::<Sample>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values as text that tells NaN payloads and signs apart.
    fn exact_text(values: &[ScalarValue]) -> Vec<String> {
        values
            .iter()
            .map(|v| match v {
                ScalarValue::Float64(Some(f)) => format!("f64 {:016x}", f.to_bits()),
                ScalarValue::Float32(Some(f)) => format!("f32 {:08x}", f.to_bits()),
                other => format!("{other:?}"),
            })
            .collect()
    }

    fn assert_same_order(values: Vec<ScalarValue>) {
        let mut expected = values.clone();
        expected.sort_by(compare);
        let mut actual = values;
        sort_values(&mut actual);
        assert_eq!(exact_text(&actual), exact_text(&expected));
    }

    #[test]
    fn sort_values_orders_as_compare() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let specials = [
            f64::NAN,
            -f64::NAN,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
        ];
        let doubles = (0..2_000)
            .map(|i| {
                let r = next();
                let value = if i % 5 == 0 {
                    specials[(r % specials.len() as u64) as usize]
                } else if i % 5 == 1 {
                    (r % 7) as f64 - 3.0
                } else {
                    f64::from_bits(r)
                };
                ScalarValue::Float64(Some(value))
            })
            .collect::<Vec<_>>();
        assert_same_order(doubles);
        let floats = (0..2_000)
            .map(|_| ScalarValue::Float32(Some(f32::from_bits(next() as u32))))
            .collect();
        assert_same_order(floats);
        let longs = (0..2_000)
            .map(|_| ScalarValue::Int64(Some((next() % 50) as i64 - 25)))
            .collect();
        assert_same_order(longs);
        let decimals = (0..2_000)
            .map(|_| ScalarValue::Decimal128(Some(i128::from(next() as i64)), 20, 2))
            .collect();
        assert_same_order(decimals);
        let unsigned = (0..2_000)
            .map(|_| ScalarValue::UInt64(Some(next())))
            .collect();
        assert_same_order(unsigned);
    }
}
