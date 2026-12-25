// SPDX-License-Identifier: Apache-2.0

use datafusion::arrow::datatypes::DataType;
use datafusion::common::Result;
use datafusion::functions_aggregate::{count, sum};
use datafusion_expr::AggregateUDF;
use datafusion_spark::function::aggregate::try_sum::SparkTrySum;
use sail_common_datafusion::min_max::min_max_agg::{Max, Min};

use crate::aggregate::average::Avg;
use crate::aggregate::bit_and_or_xor::BitwiseOperation;
use crate::aggregate::bool_and_or::{BoolAnd, BoolOr};
use crate::aggregate::decimal_sum::DecimalSum;
use crate::aggregate::row_order_sum::RowOrderSum;
use crate::aggregate::try_avg::TryAvg;

/// Returns whether the result of the aggregate function does not depend on the order of its
/// input, following Spark's `EliminateSorts`. The result of a floating-point sum or average
/// depends on the order of its input, so the type of the first argument is computed for those.
pub fn is_order_irrelevant(
    udf: &AggregateUDF,
    first_argument_type: impl FnOnce() -> Result<Option<DataType>>,
) -> Result<bool> {
    if udf.inner().is::<Min>()
        || udf.inner().is::<Max>()
        || udf == count::count_udaf().as_ref()
        || udf.inner().is::<BitwiseOperation>()
        || udf.inner().is::<BoolAnd>()
        || udf.inner().is::<BoolOr>()
        || udf.inner().is::<DecimalSum>()
    {
        return Ok(true);
    }
    if udf == sum::sum_udaf().as_ref()
        || udf.inner().is::<RowOrderSum>()
        || udf.inner().is::<Avg>()
        || udf.inner().is::<SparkTrySum>()
        || udf.inner().is::<TryAvg>()
    {
        return Ok(first_argument_type()?.is_some_and(|data_type| !data_type.is_floating()));
    }
    Ok(false)
}

/// Returns whether the aggregate function gives NULL once one of its partial sums overflows,
/// which depends on the order in which its input is added.
pub fn stops_at_overflow(udf: &AggregateUDF) -> bool {
    udf.inner().is::<SparkTrySum>() || udf.inner().is::<TryAvg>()
}

#[cfg(test)]
mod tests {
    use datafusion::common::plan_err;

    use super::*;

    #[test]
    fn a_sum_is_order_irrelevant_unless_it_adds_floating_point_values() -> Result<()> {
        let sum = sum::sum_udaf();
        assert!(is_order_irrelevant(&sum, || Ok(Some(DataType::Int64)))?);
        assert!(!is_order_irrelevant(&sum, || Ok(Some(DataType::Float64)))?);
        // The type of the argument is computed only where it matters.
        let count = count::count_udaf();
        assert!(is_order_irrelevant(&count, || plan_err!("not needed"))?);
        Ok(())
    }

    #[test]
    fn try_sums_and_averages_stop_at_overflow() {
        assert!(stops_at_overflow(&AggregateUDF::from(SparkTrySum::new())));
        assert!(stops_at_overflow(&AggregateUDF::from(TryAvg::new())));
        assert!(!stops_at_overflow(&sum::sum_udaf()));
    }
}
