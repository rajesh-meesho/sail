// SPDX-License-Identifier: Apache-2.0

use std::mem;

use datafusion_common::Result;
use datafusion_common::tree_node::{Transformed, TreeNodeRewriter};
use datafusion_expr::{Expr, LogicalPlan, LogicalPlanBuilder, ident};

use crate::resolver::state::PlanResolverState;
use crate::resolver::tree::{PlanRewriter, empty_logical_plan};

/// Projects each correlated scalar subquery over the plan as a column, since DataFusion
/// decorrelates such subqueries only in projections and filters.
pub(crate) struct CorrelatedScalarSubqueryRewriter<'s> {
    plan: LogicalPlan,
    state: &'s mut PlanResolverState,
}

impl<'s> PlanRewriter<'s> for CorrelatedScalarSubqueryRewriter<'s> {
    fn new_from_plan(plan: LogicalPlan, state: &'s mut PlanResolverState) -> Self {
        Self { plan, state }
    }

    fn into_plan(self) -> Result<LogicalPlan> {
        Ok(self.plan)
    }
}

impl TreeNodeRewriter for CorrelatedScalarSubqueryRewriter<'_> {
    type Node = Expr;

    fn f_up(&mut self, expr: Expr) -> Result<Transformed<Expr>> {
        let Expr::ScalarSubquery(subquery) = &expr else {
            return Ok(Transformed::no(expr));
        };
        if subquery.outer_ref_columns.is_empty() {
            return Ok(Transformed::no(expr));
        }
        let field = self.state.register_field_name("");
        let mut expressions = self
            .plan
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect::<Vec<_>>();
        expressions.push(expr.alias(&field));
        let input = mem::replace(&mut self.plan, empty_logical_plan());
        self.plan = LogicalPlanBuilder::from(input)
            .project(expressions)?
            .build()?;
        Ok(Transformed::yes(ident(field)))
    }
}
