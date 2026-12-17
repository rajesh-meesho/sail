// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, BooleanArray, Scalar};
use datafusion::arrow::compute::cast;
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::datatypes::{DataType, FieldRef, Float64Type};
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
};
use datafusion_spark::function::math::modulus::{SparkPmod as DataFusionPmod, spark_pmod};

/// Spark `pmod(a, b)` (positive modulo) that honors `spark.sql.ansi.enabled`.
///
/// The ANSI flag is captured at planning time (via the constructor) and
/// serialized through the physical codec, so the value the client requested
/// reaches every worker — unlike reading DataFusion's session-level
/// `execution.enable_ansi_mode`, which only reflects the driver's context.
///
/// Under ANSI mode a zero divisor raises an error; otherwise it returns NULL.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Pmod {
    inner: DataFusionPmod,
    ansi_mode: bool,
}

impl Default for Pmod {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Pmod {
    pub fn new(ansi_mode: bool) -> Self {
        Self {
            inner: DataFusionPmod::new(),
            ansi_mode,
        }
    }

    pub fn ansi_mode(&self) -> bool {
        self.ansi_mode
    }
}

impl ScalarUDFImpl for Pmod {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn signature(&self) -> &Signature {
        self.inner.signature()
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    /// Spark: `Pmod.nullable = true`, unconditional (not narrowed by ANSI mode).
    /// <https://github.com/apache/spark/blob/v4.2.0/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/arithmetic.scala#L1061>
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let field = self.inner.return_field_from_args(args)?;
        Ok(Arc::new(field.as_ref().clone().with_nullable(true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let result = spark_pmod(&args.args, self.ansi_mode, args.return_type())?;
        match args.return_type() {
            DataType::Float32 | DataType::Float64 => keep_negative_zero(&args.args, result),
            _ => Ok(result),
        }
    }
}

/// Spark returns `a % n` itself when it is not negative, so a remainder of `-0.0` stays
/// `-0.0`. The native function treats a remainder of `-0.0` as negative and returns `n % n`.
fn keep_negative_zero(args: &[ColumnarValue], result: ColumnarValue) -> Result<ColumnarValue> {
    let ColumnarValue::Array(result) = result else {
        return Ok(result);
    };
    let [a, n] = ColumnarValue::values_to_arrays(args)?
        .try_into()
        .map_err(|_| datafusion_common::internal_datafusion_err!("pmod expects two arguments"))?;
    if a.len() != result.len() || n.len() != result.len() {
        return Ok(ColumnarValue::Array(result));
    }
    // `%` of the float inputs is exact in DOUBLE, so its sign and zeroness are the same.
    let a = cast(&a, &DataType::Float64)?;
    let n = cast(&n, &DataType::Float64)?;
    let (a, n) = (
        a.as_primitive::<Float64Type>(),
        n.as_primitive::<Float64Type>(),
    );
    let negative_zero: BooleanArray = (0..result.len())
        .map(|i| {
            let remainder = a.value(i) % n.value(i);
            Some(a.is_valid(i) && n.is_valid(i) && remainder == 0.0 && remainder.is_sign_negative())
        })
        .collect();
    if negative_zero.true_count() == 0 {
        return Ok(ColumnarValue::Array(result));
    }
    let zero = match result.data_type() {
        DataType::Float32 => ScalarValue::Float32(Some(-0.0)),
        _ => ScalarValue::Float64(Some(-0.0)),
    };
    let zero = Scalar::new(zero.to_array()?);
    Ok(ColumnarValue::Array(zip(&negative_zero, &zero, &result)?))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{ArrayRef, Float32Array, Float64Array};
    use datafusion::arrow::datatypes::Field;
    use datafusion_common::config::ConfigOptions;

    use super::*;

    fn pmod(a: ArrayRef, n: ArrayRef) -> Result<ArrayRef> {
        let data_type = a.data_type().clone();
        let args = ScalarFunctionArgs {
            number_rows: a.len(),
            arg_fields: vec![
                Arc::new(Field::new("a", data_type.clone(), true)),
                Arc::new(Field::new("n", data_type.clone(), true)),
            ],
            args: vec![ColumnarValue::Array(a), ColumnarValue::Array(n)],
            return_field: Arc::new(Field::new("r", data_type, true)),
            config_options: Arc::new(ConfigOptions::default()),
        };
        Pmod::new(false).invoke_with_args(args)?.into_array(0)
    }

    /// Spark: `r = a % n; if (r < 0) (r + n) % n else r`.
    fn expected(a: f64, n: f64) -> f64 {
        let r = a % n;
        if r < 0.0 { (r + n) % n } else { r }
    }

    #[test]
    fn test_pmod_keeps_the_sign_of_a_zero_remainder() -> Result<()> {
        let a = [-4.0, 4.0, -0.0, 0.0, -4.5, 4.5, -1e-300, -6.0, 7.0, -7.0];
        let n = [2.0, -2.0, 3.0, -3.0, 2.0, -2.0, 2.0, -3.0, 0.0, 2.5];
        let result = pmod(
            Arc::new(Float64Array::from(a.to_vec())),
            Arc::new(Float64Array::from(n.to_vec())),
        )?;
        let result = result.as_primitive::<Float64Type>();
        for (i, (a, n)) in a.iter().zip(&n).enumerate() {
            if *n == 0.0 {
                assert!(result.is_null(i));
            } else {
                assert_eq!(
                    result.value(i).to_bits(),
                    expected(*a, *n).to_bits(),
                    "{a} pmod {n}"
                );
            }
        }

        let result = pmod(
            Arc::new(Float32Array::from(vec![-4.0_f32, 4.5])),
            Arc::new(Float32Array::from(vec![2.0_f32, 2.0])),
        )?;
        let result = result.as_primitive::<datafusion::arrow::datatypes::Float32Type>();
        assert_eq!(result.value(0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(result.value(1), 0.5);
        Ok(())
    }
}
