// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::Result;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_expr::utils::{conjunction, split_conjunction};
use datafusion_expr::{BinaryExpr, Expr, LogicalPlan, Operator};

/// Puts first in a filter a conjunct with no subexpression that may fail and appears again in the
/// predicate, when the first conjunct has one.
///
/// Common subexpression elimination computes such a subexpression of the first conjunct in a
/// projection below the filter, for every row. Spark evaluates `a AND b` only on the rows that
/// `a` does not rule out, so an error that the subexpression raises on a row that another
/// conjunct rules out is not raised in Spark. With every occurrence after the first conjunct,
/// common subexpression elimination leaves the subexpression in the filter.
#[derive(Debug, Default)]
pub struct UnsharedConjunctFirst;

impl OptimizerRule for UnsharedConjunctFirst {
    fn name(&self) -> &str {
        "unshared_conjunct_first"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Filter(mut filter) = plan else {
            return Ok(Transformed::no(plan));
        };
        let Some(conjuncts) = unshared_conjunct_first(&filter.predicate) else {
            return Ok(Transformed::no(LogicalPlan::Filter(filter)));
        };
        if let Some(predicate) = conjunction(conjuncts) {
            filter.predicate = predicate;
        }
        Ok(Transformed::yes(LogicalPlan::Filter(filter)))
    }
}

/// The conjuncts of `predicate` with the first unshared conjunct moved to the front, or `None`
/// when the first conjunct is unshared or no conjunct is.
fn unshared_conjunct_first(predicate: &Expr) -> Option<Vec<Expr>> {
    let conjuncts = split_conjunction(predicate);
    // Moving a conjunct changes how many times a volatile expression is evaluated.
    if conjuncts.len() < 2 || predicate.is_volatile() {
        return None;
    }
    let mut counts = HashMap::<&Expr, usize>::new();
    predicate
        .apply(|expr| {
            if may_fail(expr) {
                *counts.entry(expr).or_default() += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .ok()?;
    let is_shared = |conjunct: &Expr| {
        conjunct
            .exists(|expr| Ok(counts.get(expr).is_some_and(|count| *count > 1)))
            .unwrap_or(true)
    };
    if !is_shared(conjuncts[0]) {
        return None;
    }
    let position = conjuncts.iter().position(|conjunct| !is_shared(conjunct))?;
    let mut conjuncts = conjuncts.into_iter().cloned().collect::<Vec<_>>();
    let unshared = conjuncts.remove(position);
    conjuncts.insert(0, unshared);
    Some(conjuncts)
}

/// Whether evaluating the expression itself may raise an error, apart from its children.
fn may_fail(expr: &Expr) -> bool {
    match expr {
        Expr::Cast(_) | Expr::Negative(_) | Expr::ScalarFunction(_) => true,
        Expr::BinaryExpr(BinaryExpr { op, .. }) => matches!(
            op,
            Operator::Plus
                | Operator::Minus
                | Operator::Multiply
                | Operator::Divide
                | Operator::Modulo
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::optimizer::OptimizerContext;
    use datafusion::optimizer::common_subexpr_eliminate::CommonSubexprEliminate;
    use datafusion_common::plan_err;
    use datafusion_expr::logical_plan::builder::table_scan;
    use datafusion_expr::{cast, col, lit};

    use super::*;

    fn filter(predicate: Expr) -> Result<LogicalPlan> {
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        table_scan(Some("t"), &schema, None)?
            .filter(predicate)?
            .build()
    }

    fn optimize(plan: LogicalPlan) -> Result<LogicalPlan> {
        let config = OptimizerContext::new();
        let plan = UnsharedConjunctFirst.rewrite(plan, &config)?.data;
        Ok(CommonSubexprEliminate::new().rewrite(plan, &config)?.data)
    }

    #[test]
    fn a_guard_goes_before_a_repeated_cast() -> Result<()> {
        let value = || cast(col("s"), DataType::Int32);
        let guard = col("s").like(lit("1%"));
        let plan = filter(value().gt(lit(100)).and(value().lt(lit(900))).and(guard))?;
        let optimized = optimize(plan)?;
        let LogicalPlan::Filter(optimized) = &optimized else {
            return plan_err!("expected a filter at the top: {optimized}");
        };
        assert!(matches!(
            split_conjunction(&optimized.predicate)[0],
            Expr::Like(_)
        ));
        assert!(matches!(
            optimized.input.as_ref(),
            LogicalPlan::TableScan(_)
        ));
        Ok(())
    }

    #[test]
    fn a_cast_that_is_not_repeated_keeps_its_place() -> Result<()> {
        let value = cast(col("s"), DataType::Int32);
        let plan = filter(value.gt(lit(100)).and(col("s").like(lit("1%"))))?;
        assert!(
            !UnsharedConjunctFirst
                .rewrite(plan, &OptimizerContext::new())?
                .transformed
        );
        Ok(())
    }

    #[test]
    fn conjuncts_that_all_share_the_cast_keep_their_order() -> Result<()> {
        let value = || cast(col("s"), DataType::Int32);
        let plan = filter(value().gt(lit(100)).and(value().lt(lit(900))))?;
        assert!(
            !UnsharedConjunctFirst
                .rewrite(plan, &OptimizerContext::new())?
                .transformed
        );
        Ok(())
    }
}
