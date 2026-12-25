// SPDX-License-Identifier: Apache-2.0

//! The moments of Spark's `CentralMomentAgg` and `PearsonCorrelation` buffers, updated with
//! a row and merged with another buffer in the order of Spark's floating-point operations.
//! The formulas are algebraically equal to others, but a rearranged expression rounds
//! differently, so they are kept as Spark writes them.

/// The count, mean and central moments of the values, up to the order given to each call.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct CentralMoments {
    pub n: f64,
    pub avg: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
}

impl CentralMoments {
    /// Adds a value as Spark's `CentralMomentAgg.updateExpressions` do.
    pub fn update(&mut self, value: f64, order: u8) {
        let n = self.n + 1.0;
        let delta = value - self.avg;
        let delta_n = delta / n;
        let m2 = self.m2 + delta * (delta - delta_n);
        if order >= 3 {
            let delta2 = delta * delta;
            let delta_n2 = delta_n * delta_n;
            let m3 = self.m3 - 3.0 * delta_n * m2 + delta * (delta2 - delta_n2);
            if order >= 4 {
                self.m4 = self.m4 - 4.0 * delta_n * m3 - 6.0 * delta_n2 * m2
                    + delta * (delta * delta2 - delta_n * delta_n2);
            }
            self.m3 = m3;
        }
        self.n = n;
        self.avg += delta_n;
        self.m2 = m2;
    }

    /// Adds the moments of a partial aggregation. A buffer of one row, which is what a row
    /// becomes when its partial aggregation is skipped, is added as that row, so rows
    /// aggregated one at a time give the result of Spark's updates in order.
    pub fn add_partial(&mut self, other: &Self, order: u8) {
        if other.n == 1.0 {
            self.update(other.avg, order);
        } else {
            self.merge(other, order);
        }
    }

    /// Merges the moments of other values as Spark's `CentralMomentAgg.mergeExpressions` do.
    pub fn merge(&mut self, other: &Self, order: u8) {
        let (n1, n2) = (self.n, other.n);
        let n = n1 + n2;
        let delta = if n1 == 0.0 || n2 == 0.0 {
            0.0
        } else {
            other.avg - self.avg
        };
        let delta_n = if n == 0.0 { 0.0 } else { delta / n };
        let avg = if n1 == 0.0 {
            other.avg
        } else if n2 == 0.0 {
            self.avg
        } else {
            self.avg + delta_n * n2
        };
        let m2 = self.m2 + other.m2 + delta * delta_n * n1 * n2;
        if order >= 3 {
            let m3 = self.m3
                + other.m3
                + delta_n * delta_n * delta * n1 * n2 * (n1 - n2)
                + 3.0 * delta_n * (n1 * other.m2 - n2 * self.m2);
            if order >= 4 {
                self.m4 = self.m4
                    + other.m4
                    + delta_n * delta_n * delta_n * delta * n1 * n2 * (n1 * n1 - n1 * n2 + n2 * n2)
                    + 6.0 * delta_n * delta_n * (n1 * n1 * other.m2 + n2 * n2 * self.m2)
                    + 4.0 * delta_n * (n1 * other.m3 - n2 * self.m3);
            }
            self.m3 = m3;
        }
        self.n = n;
        self.avg = avg;
        self.m2 = m2;
    }
}

/// The count, means, co-moment and second moments of pairs of values.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct CoMoments {
    pub n: f64,
    pub x_avg: f64,
    pub y_avg: f64,
    pub ck: f64,
    pub x_mk: f64,
    pub y_mk: f64,
}

impl CoMoments {
    /// Adds a pair as Spark's `PearsonCorrelation.updateExpressions` do.
    pub fn update(&mut self, x: f64, y: f64) {
        let n = self.n + 1.0;
        let dx = x - self.x_avg;
        let dx_n = dx / n;
        let dy = y - self.y_avg;
        let dy_n = dy / n;
        let x_avg = self.x_avg + dx_n;
        let y_avg = self.y_avg + dy_n;
        self.ck += dx * (y - y_avg);
        self.x_mk += dx * (x - x_avg);
        self.y_mk += dy * (y - y_avg);
        self.n = n;
        self.x_avg = x_avg;
        self.y_avg = y_avg;
    }

    /// Adds the moments of a partial aggregation, a buffer of one pair as that pair, as
    /// [`CentralMoments::add_partial`] does.
    pub fn add_partial(&mut self, other: &Self) {
        if other.n == 1.0 {
            self.update(other.x_avg, other.y_avg);
        } else {
            self.merge(other);
        }
    }

    /// Merges the moments of other pairs as Spark's `PearsonCorrelation.mergeExpressions` do.
    pub fn merge(&mut self, other: &Self) {
        let (n1, n2) = (self.n, other.n);
        let n = n1 + n2;
        let empty = n1 == 0.0 || n2 == 0.0;
        let dx = if empty { 0.0 } else { other.x_avg - self.x_avg };
        let dy = if empty { 0.0 } else { other.y_avg - self.y_avg };
        let (dx_n, dy_n) = if n == 0.0 {
            (0.0, 0.0)
        } else {
            (dx / n, dy / n)
        };
        let (x_avg, y_avg) = if n1 == 0.0 {
            (other.x_avg, other.y_avg)
        } else if n2 == 0.0 {
            (self.x_avg, self.y_avg)
        } else {
            (self.x_avg + dx_n * n2, self.y_avg + dy_n * n2)
        };
        self.ck = self.ck + other.ck + dx * dy_n * n1 * n2;
        self.x_mk = self.x_mk + other.x_mk + dx * dx_n * n1 * n2;
        self.y_mk = self.y_mk + other.y_mk + dy * dy_n * n1 * n2;
        self.n = n;
        self.x_avg = x_avg;
        self.y_avg = y_avg;
    }

    /// Spark's `corr`: NULL for fewer than two pairs, or when the divisor is zero, which
    /// includes a constant variable and a product of second moments that underflows.
    pub fn correlation(&self) -> Option<f64> {
        if self.n < 2.0 || self.x_mk == 0.0 || self.y_mk == 0.0 {
            return None;
        }
        let divisor = (self.x_mk * self.y_mk).sqrt();
        (divisor != 0.0).then(|| self.ck / divisor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn central_moments_follow_spark_operations() {
        let mut sequential = CentralMoments::default();
        for value in [1.0, 1.0, 2.0] {
            sequential.update(value, 4);
        }
        // Spark's update and merge round differently: one row per buffer gives -1.5.
        let kurtosis = |m: &CentralMoments| m.n * m.m4 / (m.m2 * m.m2) - 3.0;
        assert_eq!(kurtosis(&sequential), -1.499999999999999);
        let mut merged = CentralMoments::default();
        for value in [1.0, 1.0, 2.0] {
            let mut single = CentralMoments::default();
            single.update(value, 4);
            merged.merge(&single, 4);
        }
        assert_eq!(kurtosis(&merged), -1.5);
        assert_eq!(sequential.m2 / (sequential.n - 1.0), 0.33333333333333337);
    }

    #[test]
    fn merging_an_empty_buffer_keeps_the_other() {
        let mut values = CentralMoments::default();
        for value in [0.1, 0.2, 0.7] {
            values.update(value, 4);
        }
        let mut merged = CentralMoments::default();
        merged.merge(&values, 4);
        assert_eq!(merged, values);
        merged.merge(&CentralMoments::default(), 4);
        assert_eq!(merged, values);
    }

    #[test]
    fn correlation_is_null_for_a_constant_variable() {
        let mut moments = CoMoments::default();
        for (x, y) in [(1.0, 2.0), (1.0, 3.0), (1.0, 5.0)] {
            moments.update(x, y);
        }
        assert_eq!(moments.correlation(), None);
        let mut moments = CoMoments::default();
        for (x, y) in [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)] {
            moments.update(x, y);
        }
        assert_eq!(moments.correlation(), Some(1.0));
        let mut moments = CoMoments::default();
        for (x, y) in [(1e-100, 1e-100), (2e-100, 3e-100)] {
            moments.update(x, y);
        }
        assert_eq!(moments.correlation(), None);
    }

    #[test]
    fn partial_buffers_of_one_row_add_as_rows() {
        let mut sequential = CentralMoments::default();
        let mut partial = CentralMoments::default();
        for value in [1.0, 1.0, 2.0, 0.1, 7.5] {
            sequential.update(value, 4);
            let mut single = CentralMoments::default();
            single.update(value, 4);
            partial.add_partial(&single, 4);
        }
        assert_eq!(partial, sequential);
        let mut sequential = CoMoments::default();
        let mut partial = CoMoments::default();
        for (x, y) in [(1.0, 2.0), (0.3, 0.1), (2.5, -4.0)] {
            sequential.update(x, y);
            let mut single = CoMoments::default();
            single.update(x, y);
            partial.add_partial(&single);
        }
        assert_eq!(partial, sequential);
    }
}
