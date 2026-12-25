// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr,
    IsNullExpr, LikeExpr, Literal, NotExpr, TryCastExpr,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use sail_function::scalar::math::decimal_arithmetic::DecimalArithmetic;
use sail_physical_plan::guarded_boolean::{GuardedBooleanExpr, GuardedConjunctExpr};

/// Whether evaluating `expr` may raise an error. Only expressions known not to raise one are
/// treated as such.
pub(crate) fn may_fail(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    let is_floating =
        |expr: &Arc<dyn PhysicalExpr>| expr.data_type(schema).is_ok_and(|t| t.is_floating());
    // A guarded conjunct guards itself, and the conjunction around it stays native.
    if expr.is::<GuardedConjunctExpr>() {
        return false;
    }
    let node_may_fail = if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        match binary.op() {
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom
            | Operator::And
            | Operator::Or
            | Operator::LikeMatch
            | Operator::ILikeMatch
            | Operator::NotLikeMatch
            | Operator::NotILikeMatch
            | Operator::RegexMatch
            | Operator::RegexIMatch
            | Operator::RegexNotMatch
            | Operator::RegexNotIMatch => false,
            // Floating-point arithmetic gives infinity or NaN instead of an error; integer and
            // decimal arithmetic may raise on overflow.
            Operator::Plus | Operator::Minus | Operator::Multiply => {
                !is_floating(binary.left()) || !is_floating(binary.right())
            }
            _ => true,
        }
    } else if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        // Decimal arithmetic gives NULL on overflow and division by zero unless ANSI mode is on.
        function
            .fun()
            .inner()
            .downcast_ref::<DecimalArithmetic>()
            .is_none_or(DecimalArithmetic::fail_on_overflow)
    } else if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        !cast.cast_options().safe
            && !cast
                .expr()
                .data_type(schema)
                .is_ok_and(|from| cast.is_bigger_cast(&from))
    } else {
        // A dynamic filter compares its columns with the values that a join has seen.
        !(expr.is::<Column>()
            || expr.is::<Literal>()
            || expr.is::<DynamicFilterPhysicalExpr>()
            || expr.is::<GuardedBooleanExpr>()
            || expr.is::<CaseExpr>()
            || expr.is::<TryCastExpr>()
            || expr.is::<InListExpr>()
            || expr.is::<LikeExpr>()
            || expr.is::<NotExpr>()
            || expr.is::<IsNullExpr>()
            || expr.is::<IsNotNullExpr>())
    };
    node_may_fail
        || expr
            .children()
            .into_iter()
            .any(|child| may_fail(child, schema))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::config::ConfigOptions;
    use datafusion::logical_expr::ScalarUDF;
    use datafusion::physical_expr::expressions::{col, lit};
    use sail_function::scalar::math::decimal_arithmetic::DecimalOperator;

    use super::*;

    fn divide(
        fail_on_overflow: bool,
        divisor: Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> datafusion::common::Result<Arc<dyn PhysicalExpr>> {
        let function = Arc::new(ScalarUDF::from(DecimalArithmetic::new(
            DecimalOperator::Divide,
            23,
            13,
            fail_on_overflow,
        )));
        Ok(Arc::new(ScalarFunctionExpr::new(
            function.name(),
            Arc::clone(&function),
            vec![col("a", schema)?, divisor],
            Arc::new(Field::new("q", DataType::Decimal128(23, 13), true)),
            Arc::new(ConfigOptions::default()),
        )))
    }

    #[test]
    fn decimal_arithmetic_fails_only_with_ansi_mode() -> datafusion::common::Result<()> {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Decimal128(10, 2), true),
            Field::new("b", DataType::Decimal128(10, 2), true),
            Field::new("s", DataType::Utf8, true),
        ]);
        assert!(may_fail(
            &divide(true, col("b", &schema)?, &schema)?,
            &schema
        ));
        assert!(!may_fail(
            &divide(false, col("b", &schema)?, &schema)?,
            &schema
        ));
        // The arguments are still checked.
        let cast: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
            col("s", &schema)?,
            DataType::Decimal128(10, 2),
            None,
        ));
        assert!(may_fail(&divide(false, cast, &schema)?, &schema));
        assert!(!may_fail(&divide(false, lit(1), &schema)?, &schema));
        Ok(())
    }
}
