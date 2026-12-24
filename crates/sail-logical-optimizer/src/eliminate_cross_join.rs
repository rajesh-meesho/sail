// SPDX-License-Identifier: Apache-2.0
// SPDX-FileComment: Credit: https://github.com/apache/datafusion/blob/f00ee4121ea741acb06aef25c265da5e3382610c/datafusion/optimizer/src/eliminate_cross_join.rs

//! DataFusion's `EliminateCrossJoin` rule, which keeps each join predicate of the
//! flattened inner joins as a filter unless a rebuilt join enforces it with the same
//! NULL semantics.

use std::sync::Arc;

use datafusion::optimizer::{OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{NullEquality, Result};
use datafusion_expr::expr::{BinaryExpr, Expr};
use datafusion_expr::logical_plan::{
    Filter, Join, JoinConstraint, JoinType, LogicalPlan, Projection,
};
use datafusion_expr::utils::{can_hash, find_valid_equijoin_key_pair};
use datafusion_expr::{ExprSchemable, Operator, and, binary_expr, build_join_schema};
use indexmap::{Equivalent, IndexSet};

#[derive(Default, Debug)]
pub struct EliminateCrossJoin;

/// Eliminate cross joins by rewriting them to inner joins when possible.
///
/// # Example
/// The initial plan for this query:
/// ```sql
/// select ... from a, b where a.x = b.y and b.xx = 100;
/// ```
///
/// Looks like this:
/// ```text
/// Filter(a.x = b.y AND b.xx = 100)
///  Cross Join
///   TableScan a
///   TableScan b
/// ```
///
/// After the rule is applied, the plan will look like this:
/// ```text
/// Filter(b.xx = 100)
///   InnerJoin(a.x = b.y)
///     TableScan a
///     TableScan b
/// ```
///
/// # Other Examples
/// * 'select ... from a, b where a.x = b.y and b.xx = 100;'
/// * 'select ... from a, b where (a.x = b.y and b.xx = 100) or (a.x = b.y and b.xx = 200);'
/// * 'select ... from a, b, c where (a.x = b.y and b.xx = 100 and a.z = c.z)
/// * or (a.x = b.y and b.xx = 200 and a.z=c.z);'
/// * 'select ... from a, b where a.x > b.y'
///
/// For above queries, the join predicate is available in filters and they are moved to
/// join nodes appropriately
///
/// This fix helps to improve the performance of TPCH Q19. issue#78
impl OptimizerRule for EliminateCrossJoin {
    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // Fast path: nothing to do if the plan contains no `Join` nodes.
        // Without this guard the rule still falls through to
        // `rewrite_children`, which walks the entire plan, processes
        // uncorrelated subqueries, and rewrites every direct child via
        // `map_children` (clone-on-write) — paid by every query in the
        // logical optimizer pipeline. Same shape as the
        // `plan_has_subqueries` fast-path landed in #22298.
        if !plan_has_joins(&plan) {
            return Ok(Transformed::no(plan));
        }

        let plan_schema = Arc::clone(plan.schema());
        let mut possible_join_keys = JoinKeySet::new();
        let mut null_equal_join_keys = JoinKeySet::new();
        let mut all_inputs: Vec<LogicalPlan> = vec![];
        let mut all_filters: Vec<Expr> = vec![];

        let parent_predicate = if let LogicalPlan::Filter(filter) = plan {
            // if input isn't a join that can potentially be rewritten
            // avoid unwrapping the input
            let rewritable = matches!(
                filter.input.as_ref(),
                LogicalPlan::Join(Join {
                    join_type: JoinType::Inner,
                    ..
                })
            );

            if !rewritable {
                // recursively try to rewrite children
                return rewrite_children(self, LogicalPlan::Filter(filter), config);
            }

            let Filter {
                input, predicate, ..
            } = filter;

            flatten_join_inputs(
                Arc::unwrap_or_clone(input),
                &mut possible_join_keys,
                &mut null_equal_join_keys,
                &mut all_inputs,
                &mut all_filters,
            );

            extract_possible_join_keys(&predicate, &mut possible_join_keys);
            Some(predicate)
        } else {
            match plan {
                LogicalPlan::Join(Join {
                    join_type: JoinType::Inner,
                    ..
                }) => {
                    flatten_join_inputs(
                        plan,
                        &mut possible_join_keys,
                        &mut null_equal_join_keys,
                        &mut all_inputs,
                        &mut all_filters,
                    );
                    None
                }
                _ => {
                    // recursively try to rewrite children
                    return rewrite_children(self, plan, config);
                }
            }
        };

        // Rewrite each flattened input once, before reassembling the joins.
        // `rewrite` preserves its input's schema, which is all that
        // `find_inner_join` looks at, so this is equivalent to rewriting the
        // children of the reassembled join tree, but avoids flattening and
        // rebuilding the rest of the join chain again at every nesting level.
        let mut all_inputs = all_inputs
            .into_iter()
            .map(|input| self.rewrite(input, config).map(|t| t.data))
            .collect::<Result<Vec<_>>>()?;

        // Join keys are handled locally:
        let mut all_join_keys = JoinKeySet::new();
        let mut all_null_equal_join_keys = JoinKeySet::new();
        let mut left = all_inputs.remove(0);
        while !all_inputs.is_empty() {
            left = find_inner_join(
                left,
                &mut all_inputs,
                &possible_join_keys,
                &null_equal_join_keys,
                &mut all_join_keys,
                &mut all_null_equal_join_keys,
            )?
            // Join keys may contain uncorrelated subqueries to rewrite
            .map_uncorrelated_subqueries(|input| self.rewrite(input, config))?
            .data;
        }

        if &plan_schema != left.schema() {
            left = LogicalPlan::Projection(Projection::new_from_schema(
                Arc::new(left),
                Arc::clone(&plan_schema),
            ));
        }

        if let Some(predicate) = parent_predicate {
            all_filters.push(predicate);
        }

        // Only remove predicates enforced by rebuilt joins with the same NULL
        // semantics. Keys spanning several inputs may need to remain as filters.
        let predicate = all_filters
            .into_iter()
            .filter_map(|expr| {
                remove_join_expressions(expr, &all_join_keys, &all_null_equal_join_keys)
            })
            .reduce(and);
        if let Some(predicate) = predicate {
            left = LogicalPlan::Filter(Filter::try_new(predicate, Arc::new(left))?);
        }
        Ok(Transformed::yes(left))
    }

    fn name(&self) -> &str {
        "eliminate_cross_join"
    }
}

/// Returns `true` if `plan` contains at least one [`LogicalPlan::Join`]
/// node, either directly in its tree *or* inside an embedded subquery
/// plan reachable through `Expr::ScalarSubquery` / `Expr::InSubquery`
/// / `Expr::Exists` / `Expr::SetComparison`.
///
/// Used as a fast-path gate at the top of `EliminateCrossJoin::rewrite`
/// so that join-free plans skip the full recursive rewrite. Subquery
/// traversal matters because `rewrite_children` also dives into
/// uncorrelated subqueries via `map_uncorrelated_subqueries`; ignoring
/// them here would skip optimizing a `CROSS JOIN` that sits only inside
/// an `IN (SELECT ... FROM a, b)`-style predicate.
///
/// `LogicalPlan::apply_with_subqueries` already implements the
/// "walk this node + every child + every subquery plan" traversal we
/// need, so the helper is a thin wrapper around it.
fn plan_has_joins(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if matches!(node, LogicalPlan::Join(_)) {
            found = true;
            Ok(TreeNodeRecursion::Stop)
        } else {
            Ok(TreeNodeRecursion::Continue)
        }
    });
    found
}

fn rewrite_children(
    optimizer: &impl OptimizerRule,
    plan: LogicalPlan,
    config: &dyn OptimizerConfig,
) -> Result<Transformed<LogicalPlan>> {
    // Process uncorrelated subqueries in expressions, then direct children.
    let transformed_plan = plan
        .map_uncorrelated_subqueries(|input| optimizer.rewrite(input, config))?
        .transform_sibling(|plan| plan.map_children(|input| optimizer.rewrite(input, config)))?;

    // recompute schema if the plan was transformed
    if transformed_plan.transformed {
        transformed_plan.map_data(|plan| plan.recompute_schema())
    } else {
        Ok(transformed_plan)
    }
}

/// Recursively collect inputs, join keys, and filters from inner joins
/// (including cross joins). Other nodes are retained as inputs without
/// flattening them.
fn flatten_join_inputs(
    plan: LogicalPlan,
    possible_join_keys: &mut JoinKeySet,
    null_equal_join_keys: &mut JoinKeySet,
    all_inputs: &mut Vec<LogicalPlan>,
    all_filters: &mut Vec<Expr>,
) {
    match plan {
        LogicalPlan::Join(join) if join.join_type == JoinType::Inner => {
            if let Some(filter) = join.filter {
                all_filters.push(filter);
            }
            // Preserve the full predicate until a rebuilt join enforces it.
            let (join_keys, op) = match join.null_equality {
                NullEquality::NullEqualsNothing => (&mut *possible_join_keys, Operator::Eq),
                NullEquality::NullEqualsNull => {
                    (&mut *null_equal_join_keys, Operator::IsNotDistinctFrom)
                }
            };
            all_filters.extend(
                join.on
                    .iter()
                    .map(|(left, right)| binary_expr(left.clone(), op, right.clone())),
            );
            join_keys.insert_all_owned(join.on);
            flatten_join_inputs(
                Arc::unwrap_or_clone(join.left),
                possible_join_keys,
                null_equal_join_keys,
                all_inputs,
                all_filters,
            );
            flatten_join_inputs(
                Arc::unwrap_or_clone(join.right),
                possible_join_keys,
                null_equal_join_keys,
                all_inputs,
                all_filters,
            );
        }
        _ => {
            all_inputs.push(plan);
        }
    }
}

/// Finds the next to join with the left input plan,
///
/// Finds the next `right` from `rights` that can be joined with `left_input`
/// plan based on the join keys in `possible_join_keys`.
///
/// If such a matching `right` is found:
/// 1. Adds the matching join keys to `all_join_keys`.
/// 2. Returns `left_input JOIN right ON (all join keys)`.
///
/// If no matching `right` is found:
/// 1. Removes the first plan from `rights`
/// 2. Returns `left_input CROSS JOIN right`.
fn find_inner_join(
    left_input: LogicalPlan,
    rights: &mut Vec<LogicalPlan>,
    possible_join_keys: &JoinKeySet,
    null_equal_join_keys: &JoinKeySet,
    all_join_keys: &mut JoinKeySet,
    all_null_equal_join_keys: &mut JoinKeySet,
) -> Result<LogicalPlan> {
    for (i, right_input) in rights.iter().enumerate() {
        let mut join_keys = vec![];
        let mut null_equality = NullEquality::NullEqualsNothing;

        // A Join has one NULL equality setting for all of its keys. Any keys
        // with different semantics remain as residual predicates.
        for (possible_join_keys, all_join_keys, key_null_equality) in [
            (
                possible_join_keys,
                &mut *all_join_keys,
                NullEquality::NullEqualsNothing,
            ),
            (
                null_equal_join_keys,
                &mut *all_null_equal_join_keys,
                NullEquality::NullEqualsNull,
            ),
        ] {
            for (l, r) in possible_join_keys.iter() {
                let key_pair =
                    find_valid_equijoin_key_pair(l, r, left_input.schema(), right_input.schema())?;

                // Save join keys
                if let Some((valid_l, valid_r)) = key_pair
                    && can_hash(&valid_l.get_type(left_input.schema())?)
                {
                    join_keys.push((valid_l, valid_r));
                }
            }

            if !join_keys.is_empty() {
                all_join_keys.insert_all(join_keys.iter());
                null_equality = key_null_equality;
                break;
            }
        }

        // Found one or more matching join keys
        if !join_keys.is_empty() {
            let right_input = rights.remove(i);
            let join_schema = Arc::new(build_join_schema(
                left_input.schema(),
                right_input.schema(),
                &JoinType::Inner,
            )?);

            return Ok(LogicalPlan::Join(Join {
                left: Arc::new(left_input),
                right: Arc::new(right_input),
                join_type: JoinType::Inner,
                join_constraint: JoinConstraint::On,
                on: join_keys,
                filter: None,
                schema: join_schema,
                null_equality,
                null_aware: false,
                null_aware_value_keys: 0,
            }));
        }
    }

    // no matching right plan had any join keys, cross join with the first right
    // plan
    let right = rights.remove(0);
    let join_schema = Arc::new(build_join_schema(
        left_input.schema(),
        right.schema(),
        &JoinType::Inner,
    )?);

    Ok(LogicalPlan::Join(Join {
        left: Arc::new(left_input),
        right: Arc::new(right),
        schema: join_schema,
        on: vec![],
        filter: None,
        join_type: JoinType::Inner,
        join_constraint: JoinConstraint::On,
        null_equality: NullEquality::NullEqualsNothing,
        null_aware: false,
        null_aware_value_keys: 0,
    }))
}

/// Extract join keys from a WHERE clause
fn extract_possible_join_keys(expr: &Expr, join_keys: &mut JoinKeySet) {
    if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr {
        match op {
            Operator::Eq => {
                // insert handles ensuring  we don't add the same Join keys multiple times
                join_keys.insert(left, right);
            }
            Operator::And => {
                extract_possible_join_keys(left, join_keys);
                extract_possible_join_keys(right, join_keys)
            }
            // Fix for issue#78 join predicates from inside of OR expr also pulled up properly.
            Operator::Or => {
                let mut left_join_keys = JoinKeySet::new();
                let mut right_join_keys = JoinKeySet::new();

                extract_possible_join_keys(left, &mut left_join_keys);
                extract_possible_join_keys(right, &mut right_join_keys);

                join_keys.insert_intersection(&left_join_keys, &right_join_keys)
            }
            _ => (),
        }
    }
}

/// Remove join expressions from a filter expression
///
/// # Returns
/// * `Some()` when there are few remaining predicates in filter_expr
/// * `None` otherwise
fn remove_join_expressions(
    expr: Expr,
    join_keys: &JoinKeySet,
    null_equal_join_keys: &JoinKeySet,
) -> Option<Expr> {
    match expr {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        }) if join_keys.contains(&left, &right) => {
            // was a join key, so remove it
            None
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::IsNotDistinctFrom,
            right,
        }) if null_equal_join_keys.contains(&left, &right) => None,
        // Fix for issue#78 join predicates from inside of OR expr also pulled up properly.
        Expr::BinaryExpr(BinaryExpr { left, op, right }) if op == Operator::And => {
            let l = remove_join_expressions(*left, join_keys, null_equal_join_keys);
            let r = remove_join_expressions(*right, join_keys, null_equal_join_keys);
            match (l, r) {
                (Some(ll), Some(rr)) => Some(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(ll),
                    op,
                    Box::new(rr),
                ))),
                (Some(ll), _) => Some(ll),
                (_, Some(rr)) => Some(rr),
                _ => None,
            }
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) if op == Operator::Or => {
            let l = remove_join_expressions(*left, join_keys, null_equal_join_keys);
            let r = remove_join_expressions(*right, join_keys, null_equal_join_keys);
            match (l, r) {
                (Some(ll), Some(rr)) => Some(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(ll),
                    op,
                    Box::new(rr),
                ))),
                // When either `left` or `right` is empty, it means they are `true`
                // so OR'ing anything with them will also be true
                _ => None,
            }
        }
        _ => Some(expr),
    }
}

// SPDX-SnippetBegin
// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetComment: Credit: https://github.com/apache/datafusion/blob/f00ee4121ea741acb06aef25c265da5e3382610c/datafusion/optimizer/src/join_key_set.rs
/// Tracks a set of equality Join keys
///
/// A join key is an expression that is used to join two tables via an equality
/// predicate such as `a.x = b.y`
///
/// This struct models `a.x + 5 = b.y AND a.z = b.z` as two join keys
/// 1. `(a.x + 5,  b.y)`
/// 2. `(a.z,      b.z)`
///
/// # Important properties:
///
/// 1. Retains insert order
/// 2. Can quickly look up if a pair of expressions are in the set.
#[derive(Debug)]
struct JoinKeySet {
    inner: IndexSet<(Expr, Expr)>,
}

impl JoinKeySet {
    /// Create a new empty set
    fn new() -> Self {
        Self {
            inner: IndexSet::new(),
        }
    }

    /// Return true if the set contains a join pair
    /// where left = right or right = left
    fn contains(&self, left: &Expr, right: &Expr) -> bool {
        self.inner.contains(&ExprPair::new(left, right))
            || self.inner.contains(&ExprPair::new(right, left))
    }

    /// Insert the join key `(left = right)` into the set  if join pair `(right =
    /// left)` is not already in the set
    ///
    /// returns true if the pair was inserted
    fn insert(&mut self, left: &Expr, right: &Expr) -> bool {
        if self.contains(left, right) {
            false
        } else {
            self.inner.insert((left.clone(), right.clone()));
            true
        }
    }

    /// Same as [`Self::insert`] but avoids cloning expression if they
    /// are owned
    fn insert_owned(&mut self, left: Expr, right: Expr) -> bool {
        if self.contains(&left, &right) {
            false
        } else {
            self.inner.insert((left, right));
            true
        }
    }

    /// Inserts potentially many join keys into the set, copying only when necessary
    ///
    /// returns true if any of the pairs were inserted
    fn insert_all<'a>(&mut self, iter: impl IntoIterator<Item = &'a (Expr, Expr)>) -> bool {
        let mut inserted = false;
        for (left, right) in iter.into_iter() {
            inserted |= self.insert(left, right);
        }
        inserted
    }

    /// Same as [`Self::insert_all`] but avoids cloning expressions if they are
    /// already owned
    ///
    /// returns true if any of the pairs were inserted
    fn insert_all_owned(&mut self, iter: impl IntoIterator<Item = (Expr, Expr)>) -> bool {
        let mut inserted = false;
        for (left, right) in iter.into_iter() {
            inserted |= self.insert_owned(left, right);
        }
        inserted
    }

    /// Inserts any join keys that are common to both `s1` and `s2` into self
    fn insert_intersection(&mut self, s1: &JoinKeySet, s2: &JoinKeySet) {
        // note can't use inner.intersection as we need to consider both (l, r)
        // and (r, l) in equality
        for (left, right) in s1.inner.iter() {
            if s2.contains(left, right) {
                self.insert(left, right);
            }
        }
    }

    /// Return an iterator over the join keys in this set
    fn iter(&self) -> impl Iterator<Item = (&Expr, &Expr)> {
        self.inner.iter().map(|(l, r)| (l, r))
    }
}

/// Custom comparison operation to avoid copying owned values
///
/// This behaves like a `(Expr, Expr)` tuple for hashing and  comparison, but
/// avoids copying the values simply to comparing them.
#[derive(Debug, Eq, PartialEq, Hash)]
struct ExprPair<'a>(&'a Expr, &'a Expr);

impl<'a> ExprPair<'a> {
    fn new(left: &'a Expr, right: &'a Expr) -> Self {
        Self(left, right)
    }
}

impl Equivalent<(Expr, Expr)> for ExprPair<'_> {
    fn equivalent(&self, other: &(Expr, Expr)) -> bool {
        self.0 == &other.0 && self.1 == &other.1
    }
}
// SPDX-SnippetEnd
