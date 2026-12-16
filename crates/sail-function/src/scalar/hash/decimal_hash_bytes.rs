// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, BinaryBuilder};
use datafusion::arrow::datatypes::{DataType, Decimal128Type};
use datafusion_common::{Result, exec_err};
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility};
use datafusion_functions::utils::make_scalar_function;

use crate::error::invalid_arg_count_exec_err;
use crate::scalar::hash::utils::minimal_twos_complement_start;

/// The bytes Spark hashes for a decimal whose precision is above 18: Java's
/// `BigInteger.toByteArray` of the unscaled value. Hashing these bytes as binary gives the hash
/// Spark computes for the decimal.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDecimalHashBytes {
    signature: Signature,
}

impl Default for SparkDecimalHashBytes {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDecimalHashBytes {
    pub const NAME: &'static str = "spark_decimal_hash_bytes";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkDecimalHashBytes {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Binary)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types {
            [DataType::Decimal128(_, _)] => Ok(arg_types.to_vec()),
            [other] => exec_err!("{} expects a DECIMAL argument, got {other}", Self::NAME),
            _ => Err(invalid_arg_count_exec_err(
                Self::NAME,
                (1, 1),
                arg_types.len(),
            )),
        }
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(decimal_hash_bytes, vec![])(&args.args)
    }
}

fn decimal_hash_bytes(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [array] = args else {
        return Err(invalid_arg_count_exec_err(
            SparkDecimalHashBytes::NAME,
            (1, 1),
            args.len(),
        ));
    };
    let array = array.as_primitive::<Decimal128Type>();
    let mut builder = BinaryBuilder::with_capacity(array.len(), array.len() * 16);
    for value in array.iter() {
        match value {
            Some(value) => {
                let bytes = value.to_be_bytes();
                builder.append_value(&bytes[minimal_twos_complement_start(&bytes)..]);
            }
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(value: i128) -> Vec<u8> {
        let b = value.to_be_bytes();
        b[minimal_twos_complement_start(&b)..].to_vec()
    }

    #[test]
    fn test_matches_java_big_integer_to_byte_array() {
        assert_eq!(bytes(0), vec![0x00]);
        assert_eq!(bytes(1), vec![0x01]);
        assert_eq!(bytes(-1), vec![0xff]);
        assert_eq!(bytes(127), vec![0x7f]);
        assert_eq!(bytes(128), vec![0x00, 0x80]);
        assert_eq!(bytes(-128), vec![0x80]);
        assert_eq!(bytes(-129), vec![0xff, 0x7f]);
        assert_eq!(bytes(i128::MAX).len(), 16);
    }
}
