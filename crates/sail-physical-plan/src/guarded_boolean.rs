// SPDX-License-Identifier: Apache-2.0

use std::fmt::{Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use datafusion::arrow::array::{Array, BooleanArray, Scalar};
use datafusion::arrow::compute::kernels::boolean::{and_kleene, or_kleene};
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::compute::{filter, filter_record_batch};
use datafusion::arrow::datatypes::{DataType, FieldRef, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::cast::as_boolean_array;
use datafusion::common::{DataFusionError, Result, internal_datafusion_err, internal_err};
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::logical_expr::sort_properties::ExprProperties;
use datafusion::logical_expr::{ColumnarValue, Operator};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::BinaryExpr;
use datafusion::physical_expr_common::utils::scatter;

/// The native evaluation of both sides on every row.
const NATIVE: u8 = 0;
/// The left side on every row, then the right side on the rows it leaves undecided.
const LEFT_FIRST: u8 = 1;
/// The right side on every row, then the left side on the rows it leaves undecided.
const RIGHT_FIRST: u8 = 2;

/// Whether an error may come from a row that another expression rules out. A lack of resources
/// does not.
fn may_be_ruled_out(error: &DataFusionError) -> bool {
    !matches!(error.find_root(), DataFusionError::ResourcesExhausted(_))
}

/// An AND or OR that evaluates each side only on the rows that the other side leaves
/// undecided when evaluating both sides on every row raises an error.
///
/// Spark evaluates the right side of `a AND b` only on the rows where `a` is not false, and
/// the right side of `a OR b` only on the rows where `a` is not true, so `b` may raise an
/// error, such as a division by zero or an ANSI cast error, on the rows that `a` rules out.
/// DataFusion may evaluate both sides on every row, and its optimizer may move `b` before
/// `a`. Once that raises, this expression evaluates one side on every row and the other on
/// the rows that the first leaves undecided, in either order, and raises an error only if
/// both orders raise. Later batches start with the order that last succeeded.
pub struct GuardedBooleanExpr {
    inner: BinaryExpr,
    order: AtomicU8,
}

impl GuardedBooleanExpr {
    pub fn try_new(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Result<Self> {
        if !matches!(op, Operator::And | Operator::Or) {
            return internal_err!("GuardedBooleanExpr requires AND or OR, got {op}");
        }
        Ok(Self {
            inner: BinaryExpr::new(left, op, right),
            order: AtomicU8::new(NATIVE),
        })
    }

    pub fn left(&self) -> &Arc<dyn PhysicalExpr> {
        self.inner.left()
    }

    pub fn op(&self) -> &Operator {
        self.inner.op()
    }

    pub fn right(&self) -> &Arc<dyn PhysicalExpr> {
        self.inner.right()
    }

    fn evaluate_guarded(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let right_first = self.order.load(Ordering::Relaxed) == RIGHT_FIRST;
        let (first, second) = if right_first {
            (self.right(), self.left())
        } else {
            (self.left(), self.right())
        };
        let error = match first.evaluate(batch) {
            Ok(value) => return self.evaluate_other(batch, value, second),
            Err(error) if may_be_ruled_out(&error) => error,
            Err(error) => return Err(error),
        };
        // `first` raises an error on a row that `second` may rule out.
        let Ok(value) = second.evaluate(batch) else {
            return Err(error);
        };
        let result = self.evaluate_other(batch, value, first)?;
        let order = if right_first { LEFT_FIRST } else { RIGHT_FIRST };
        self.order.store(order, Ordering::Relaxed);
        Ok(result)
    }

    /// Evaluates `other` on the rows that `first` leaves undecided, and combines the two.
    fn evaluate_other(
        &self,
        batch: &RecordBatch,
        first: ColumnarValue,
        other: &Arc<dyn PhysicalExpr>,
    ) -> Result<ColumnarValue> {
        let first = first.into_array(batch.num_rows())?;
        let first = as_boolean_array(&first)?;
        let is_and = matches!(self.op(), Operator::And);
        let undecided = undecided_rows(first, is_and);
        let count = undecided.true_count();
        if count == 0 {
            return Ok(ColumnarValue::Array(Arc::new(first.clone())));
        }
        let combine = |left: &BooleanArray, right: &BooleanArray| {
            if is_and {
                and_kleene(left, right)
            } else {
                or_kleene(left, right)
            }
        };
        if count == batch.num_rows() {
            let other = other.evaluate(batch)?.into_array(count)?;
            let combined = combine(first, as_boolean_array(&other)?)?;
            return Ok(ColumnarValue::Array(Arc::new(combined)));
        }
        let other = other
            .evaluate(&filter_record_batch(batch, &undecided)?)?
            .into_array(count)?;
        let first = filter(first, &undecided)?;
        let combined = combine(as_boolean_array(&first)?, as_boolean_array(&other)?)?;
        // The decided rows are false for AND and true for OR.
        let decided = Scalar::new(BooleanArray::from(vec![!is_and]));
        let result = zip(&undecided, &scatter(&undecided, &combined)?, &decided)?;
        Ok(ColumnarValue::Array(result))
    }
}

impl Debug for GuardedBooleanExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardedBooleanExpr")
            .field("inner", &self.inner)
            .finish()
    }
}

impl Clone for GuardedBooleanExpr {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            order: AtomicU8::new(self.order.load(Ordering::Relaxed)),
        }
    }
}

impl PartialEq for GuardedBooleanExpr {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl Eq for GuardedBooleanExpr {}

impl Hash for GuardedBooleanExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.hash(state);
    }
}

/// The rows of `value` that do not decide the result: those that are not false for AND, and
/// those that are not true for OR.
fn undecided_rows(value: &BooleanArray, is_and: bool) -> BooleanArray {
    let values = value.values();
    let buffer = match (value.nulls(), is_and) {
        (None, true) => values.clone(),
        (None, false) => !values,
        (Some(nulls), true) => values | &!nulls.inner(),
        (Some(nulls), false) => &!values | &!nulls.inner(),
    };
    BooleanArray::new(buffer, None)
}

/// Writes `expr` as a child of a binary expression with the given operator precedence, with
/// parentheses where `BinaryExpr` would put them.
fn write_child(f: &mut Formatter<'_>, expr: &dyn PhysicalExpr, precedence: u8) -> std::fmt::Result {
    let op = if let Some(child) = expr.downcast_ref::<BinaryExpr>() {
        Some(child.op())
    } else {
        expr.downcast_ref::<GuardedBooleanExpr>()
            .map(GuardedBooleanExpr::op)
    };
    match op.map(Operator::precedence) {
        Some(p) if p == 0 || p < precedence => write!(f, "({expr})"),
        _ => write!(f, "{expr}"),
    }
}

impl Display for GuardedBooleanExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let precedence = self.op().precedence();
        write_child(f, self.left().as_ref(), precedence)?;
        write!(f, " {} ", self.op())?;
        write_child(f, self.right().as_ref(), precedence)
    }
}

impl PhysicalExpr for GuardedBooleanExpr {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.inner.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.inner.nullable(input_schema)
    }

    fn return_field(&self, input_schema: &Schema) -> Result<FieldRef> {
        self.inner.return_field(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        if self.order.load(Ordering::Relaxed) == NATIVE {
            match self.inner.evaluate(batch) {
                Err(error) if may_be_ruled_out(&error) => {
                    let _ = self.order.compare_exchange(
                        NATIVE,
                        LEFT_FIRST,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                result => return result,
            }
        }
        self.evaluate_guarded(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![self.left(), self.right()]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [left, right] = <[_; 2]>::try_from(children).map_err(|children| {
            internal_datafusion_err!(
                "GuardedBooleanExpr requires 2 children, got {}",
                children.len()
            )
        })?;
        Ok(Arc::new(Self::try_new(left, *self.op(), right)?))
    }

    fn evaluate_bounds(&self, children: &[&Interval]) -> Result<Interval> {
        self.inner.evaluate_bounds(children)
    }

    fn propagate_constraints(
        &self,
        interval: &Interval,
        children: &[&Interval],
    ) -> Result<Option<Vec<Interval>>> {
        self.inner.propagate_constraints(interval, children)
    }

    fn get_properties(&self, children: &[ExprProperties]) -> Result<ExprProperties> {
        self.inner.get_properties(children)
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt_sql(f)
    }
}

/// A conjunct of a filter predicate that may raise an error, with the whole predicate whose
/// AND and OR expressions are [`GuardedBooleanExpr`]s.
///
/// It evaluates the conjunct. Once that raises an error, it evaluates the guarded predicate
/// instead, which the native conjunction around it then gives as well, since the other
/// conjuncts are part of it. So it may only stand for a conjunct of that predicate. The
/// conjunction stays native because a filter derives its statistics and equivalence
/// properties from its conjuncts.
pub struct GuardedConjunctExpr {
    conjunct: Arc<dyn PhysicalExpr>,
    predicate: Arc<dyn PhysicalExpr>,
    guarded: AtomicBool,
}

impl GuardedConjunctExpr {
    pub fn new(conjunct: Arc<dyn PhysicalExpr>, predicate: Arc<dyn PhysicalExpr>) -> Self {
        Self {
            conjunct,
            predicate,
            guarded: AtomicBool::new(false),
        }
    }

    pub fn conjunct(&self) -> &Arc<dyn PhysicalExpr> {
        &self.conjunct
    }

    pub fn predicate(&self) -> &Arc<dyn PhysicalExpr> {
        &self.predicate
    }
}

impl Debug for GuardedConjunctExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardedConjunctExpr")
            .field("conjunct", &self.conjunct)
            .field("predicate", &self.predicate)
            .finish()
    }
}

impl PartialEq for GuardedConjunctExpr {
    fn eq(&self, other: &Self) -> bool {
        self.conjunct.as_ref() == other.conjunct.as_ref()
            && self.predicate.as_ref() == other.predicate.as_ref()
    }
}

impl Eq for GuardedConjunctExpr {}

impl Hash for GuardedConjunctExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.conjunct.hash(state);
        self.predicate.hash(state);
    }
}

/// Shows the conjunct only, so that a predicate reads as its native form.
impl Display for GuardedConjunctExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write_child(f, self.conjunct.as_ref(), Operator::And.precedence())
    }
}

impl PhysicalExpr for GuardedConjunctExpr {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.conjunct.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        Ok(self.conjunct.nullable(input_schema)? || self.predicate.nullable(input_schema)?)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        if !self.guarded.load(Ordering::Relaxed) {
            match self.conjunct.evaluate(batch) {
                Err(error) if may_be_ruled_out(&error) => {
                    self.guarded.store(true, Ordering::Relaxed);
                }
                result => return result,
            }
        }
        self.predicate.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.conjunct, &self.predicate]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [conjunct, predicate] = <[_; 2]>::try_from(children).map_err(|children| {
            internal_datafusion_err!(
                "GuardedConjunctExpr requires 2 children, got {}",
                children.len()
            )
        })?;
        Ok(Arc::new(Self::new(conjunct, predicate)))
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.conjunct.fmt_sql(f)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use datafusion::arrow::array::{BooleanArray, Int32Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::ScalarValue;
    use datafusion::physical_expr::expressions::{NotExpr, col, lit};

    use super::*;

    /// Counts the evaluations of an expression.
    #[derive(Debug)]
    struct Counted {
        inner: Arc<dyn PhysicalExpr>,
        count: Arc<AtomicUsize>,
    }

    impl Counted {
        fn wrap(inner: Arc<dyn PhysicalExpr>) -> (Arc<dyn PhysicalExpr>, Arc<AtomicUsize>) {
            let count = Arc::new(AtomicUsize::new(0));
            let expr = Arc::new(Self {
                inner,
                count: Arc::clone(&count),
            });
            (expr, count)
        }
    }

    impl PartialEq for Counted {
        fn eq(&self, other: &Self) -> bool {
            self.inner.as_ref() == other.inner.as_ref()
        }
    }

    impl Eq for Counted {}

    impl Hash for Counted {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.inner.hash(state);
        }
    }

    impl Display for Counted {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}", self.inner)
        }
    }

    impl PhysicalExpr for Counted {
        fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
            self.inner.data_type(input_schema)
        }

        fn nullable(&self, input_schema: &Schema) -> Result<bool> {
            self.inner.nullable(input_schema)
        }

        fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
            self.count.fetch_add(1, Ordering::Relaxed);
            self.inner.evaluate(batch)
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![&self.inner]
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            Ok(Arc::new(Self {
                inner: children.remove(0),
                count: Arc::clone(&self.count),
            }))
        }

        fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            self.inner.fmt_sql(f)
        }
    }

    fn batch(b: Vec<Option<i32>>, g: Vec<Option<bool>>) -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int32, true),
            Field::new("g", DataType::Boolean, true),
        ]));
        Ok(RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(b)),
                Arc::new(BooleanArray::from(g)),
            ],
        )?)
    }

    /// `10 / b > 1`, which raises a division by zero where `b` is 0.
    fn division(schema: &Schema) -> Result<Arc<dyn PhysicalExpr>> {
        let quotient = Arc::new(BinaryExpr::new(
            lit(10i32),
            Operator::Divide,
            col("b", schema)?,
        ));
        Ok(Arc::new(BinaryExpr::new(quotient, Operator::Gt, lit(1i32))))
    }

    fn evaluate(expr: &dyn PhysicalExpr, batch: &RecordBatch) -> Result<Vec<Option<bool>>> {
        let value = expr.evaluate(batch)?.into_array(batch.num_rows())?;
        Ok(as_boolean_array(&value)?.iter().collect())
    }

    #[test]
    fn and_evaluates_the_division_only_where_the_guard_holds() -> Result<()> {
        // Eight of ten rows pass the guard, more than DataFusion filters out first.
        let b = vec![
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
            Some(0),
            Some(0),
        ];
        let batch = batch(b, vec![None; 10])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema)?,
            Operator::NotEq,
            lit(0i32),
        ));
        // Integer division: 10 / 6 is 1, which is not greater than 1.
        let expected = [
            true, true, true, true, true, false, false, false, false, false,
        ]
        .map(Some)
        .to_vec();
        let native = BinaryExpr::new(Arc::clone(&guard), Operator::And, division(&schema)?);
        assert!(native.evaluate(&batch).is_err());
        let guarded =
            GuardedBooleanExpr::try_new(Arc::clone(&guard), Operator::And, division(&schema)?)?;
        assert_eq!(evaluate(&guarded, &batch)?, expected);
        // The guard also applies when an optimizer moves it after the division.
        let reordered = GuardedBooleanExpr::try_new(division(&schema)?, Operator::And, guard)?;
        assert_eq!(evaluate(&reordered, &batch)?, expected);
        Ok(())
    }

    #[test]
    fn or_evaluates_the_division_only_where_the_guard_is_not_true() -> Result<()> {
        let b = vec![
            Some(0),
            Some(5),
            Some(20),
            Some(0),
            Some(2),
            Some(1),
            Some(3),
            Some(4),
            Some(6),
            Some(7),
        ];
        let batch = batch(b, vec![None; 10])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(col("b", &schema)?, Operator::Eq, lit(0i32)));
        let guarded = GuardedBooleanExpr::try_new(guard, Operator::Or, division(&schema)?)?;
        let expected = [
            true, true, false, true, true, true, true, true, false, false,
        ]
        .map(Some)
        .to_vec();
        assert_eq!(evaluate(&guarded, &batch)?, expected);
        Ok(())
    }

    #[test]
    fn null_guards_follow_three_valued_logic() -> Result<()> {
        // AND: NULL with false is false, NULL with true is NULL. OR: NULL with true is true,
        // NULL with false is NULL. The division raises on the last row, which `g` rules out.
        let b = vec![Some(20), Some(5), Some(20), Some(5), Some(0)];
        let g = vec![None, None, Some(true), Some(false), Some(false)];
        let batch = batch(b, g)?;
        let schema = batch.schema();
        let and =
            GuardedBooleanExpr::try_new(col("g", &schema)?, Operator::And, division(&schema)?)?;
        assert_eq!(
            evaluate(&and, &batch)?,
            vec![Some(false), None, Some(false), Some(false), Some(false)]
        );
        let not_g: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(col("g", &schema)?));
        let or = GuardedBooleanExpr::try_new(not_g, Operator::Or, division(&schema)?)?;
        assert_eq!(
            evaluate(&or, &batch)?,
            vec![None, Some(true), Some(false), Some(true), Some(true)]
        );
        Ok(())
    }

    #[test]
    fn an_error_on_a_row_that_no_side_rules_out_is_raised() -> Result<()> {
        let batch = batch(vec![Some(1), Some(0), Some(2)], vec![None; 3])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema)?,
            Operator::GtEq,
            lit(0i32),
        ));
        let guarded = GuardedBooleanExpr::try_new(guard, Operator::And, division(&schema)?)?;
        assert!(guarded.evaluate(&batch).is_err());
        Ok(())
    }

    #[test]
    fn scalar_sides_and_display_match_binary_expressions() -> Result<()> {
        let batch = batch(vec![Some(0), Some(1)], vec![None; 2])?;
        let schema = batch.schema();
        let guarded = GuardedBooleanExpr::try_new(
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                ScalarValue::Boolean(Some(false)),
            )),
            Operator::And,
            division(&schema)?,
        )?;
        assert_eq!(evaluate(&guarded, &batch)?, vec![Some(false), Some(false)]);
        let inner: Arc<dyn PhysicalExpr> = Arc::new(GuardedBooleanExpr::try_new(
            col("g", &schema)?,
            Operator::Or,
            division(&schema)?,
        )?);
        let outer =
            GuardedBooleanExpr::try_new(Arc::clone(&inner), Operator::And, col("g", &schema)?)?;
        let native_inner: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("g", &schema)?,
            Operator::Or,
            division(&schema)?,
        ));
        let native = BinaryExpr::new(native_inner, Operator::And, col("g", &schema)?);
        assert_eq!(outer.to_string(), native.to_string());
        Ok(())
    }

    #[test]
    fn a_guard_after_the_division_follows_three_valued_logic() -> Result<()> {
        let b = vec![Some(20), Some(5), Some(20), Some(5), Some(0), Some(0)];
        let g = vec![None, None, Some(true), Some(false), Some(false), None];
        let batch = batch(b, g)?;
        let schema = batch.schema();
        let and =
            GuardedBooleanExpr::try_new(division(&schema)?, Operator::And, col("g", &schema)?)?;
        // The last row is NULL with an error that no side rules out.
        assert!(and.evaluate(&batch).is_err());
        // `10 / 20 > 1` is false, so false AND NULL is false; true AND NULL is NULL.
        let batch = batch.slice(0, 5);
        assert_eq!(
            evaluate(&and, &batch)?,
            vec![Some(false), None, Some(false), Some(false), Some(false)]
        );
        Ok(())
    }

    #[test]
    fn later_batches_start_with_the_order_that_succeeded() -> Result<()> {
        let batch = batch(vec![Some(1), Some(0), Some(2), Some(0)], vec![None; 4])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema)?,
            Operator::NotEq,
            lit(0i32),
        ));
        let (guard, guard_count) = Counted::wrap(guard);
        let (quotient, division_count) = Counted::wrap(division(&schema)?);
        let expr = GuardedBooleanExpr::try_new(quotient, Operator::And, guard)?;
        let expected = vec![Some(true), Some(false), Some(true), Some(false)];
        // Native, then the division first, then the guard first.
        assert_eq!(evaluate(&expr, &batch)?, expected);
        assert_eq!(division_count.load(Ordering::Relaxed), 3);
        assert_eq!(guard_count.load(Ordering::Relaxed), 1);
        assert_eq!(evaluate(&expr, &batch)?, expected);
        assert_eq!(division_count.load(Ordering::Relaxed), 4);
        assert_eq!(guard_count.load(Ordering::Relaxed), 2);
        Ok(())
    }

    #[test]
    fn a_chain_evaluates_its_guard_once_per_batch_after_an_error() -> Result<()> {
        let batch = batch(vec![Some(1), Some(0), Some(2), Some(5)], vec![None; 4])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema)?,
            Operator::NotEq,
            lit(0i32),
        ));
        let (guard, guard_count) = Counted::wrap(guard);
        // `b <> 0 AND 10 / b > 1 AND 10 / b > 1 AND 10 / b > 1`, nested to the left.
        let mut chain = guard;
        for _ in 0..3 {
            chain = Arc::new(GuardedBooleanExpr::try_new(
                chain,
                Operator::And,
                division(&schema)?,
            )?);
        }
        let expected = vec![Some(true), Some(false), Some(true), Some(true)];
        assert_eq!(evaluate(chain.as_ref(), &batch)?, expected);
        let first = guard_count.load(Ordering::Relaxed);
        assert_eq!(evaluate(chain.as_ref(), &batch)?, expected);
        assert_eq!(guard_count.load(Ordering::Relaxed) - first, 1);
        Ok(())
    }

    #[test]
    fn an_empty_batch_gives_an_empty_result() -> Result<()> {
        let batch = batch(vec![], vec![])?;
        let schema = batch.schema();
        let guarded =
            GuardedBooleanExpr::try_new(col("g", &schema)?, Operator::And, division(&schema)?)?;
        assert_eq!(evaluate(&guarded, &batch)?, vec![]);
        assert_eq!(evaluate_guarded_only(&guarded, &batch)?, vec![]);
        Ok(())
    }

    fn evaluate_guarded_only(
        expr: &GuardedBooleanExpr,
        batch: &RecordBatch,
    ) -> Result<Vec<Option<bool>>> {
        let value = expr.evaluate_guarded(batch)?.into_array(batch.num_rows())?;
        Ok(as_boolean_array(&value)?.iter().collect())
    }

    #[test]
    fn a_guarded_conjunct_gives_the_guarded_predicate() -> Result<()> {
        let b = vec![
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
            Some(0),
            Some(0),
        ];
        let batch = batch(b, vec![None; 10])?;
        let schema = batch.schema();
        let guard: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema)?,
            Operator::NotEq,
            lit(0i32),
        ));
        let guarded: Arc<dyn PhysicalExpr> = Arc::new(GuardedBooleanExpr::try_new(
            Arc::clone(&guard),
            Operator::And,
            division(&schema)?,
        )?);
        let (conjunct, division_count) = Counted::wrap(division(&schema)?);
        let predicate = BinaryExpr::new(
            Arc::clone(&guard),
            Operator::And,
            Arc::new(GuardedConjunctExpr::new(conjunct, guarded)),
        );
        let expected = [
            true, true, true, true, true, false, false, false, false, false,
        ]
        .map(Some)
        .to_vec();
        assert_eq!(evaluate(&predicate, &batch)?, expected);
        assert_eq!(evaluate(&predicate, &batch)?, expected);
        // The conjunct raises once, and later batches evaluate the guarded predicate only.
        assert_eq!(division_count.load(Ordering::Relaxed), 1);
        let native = BinaryExpr::new(guard, Operator::And, division(&schema)?);
        assert_eq!(predicate.to_string(), native.to_string());
        Ok(())
    }

    #[test]
    fn a_guarded_conjunct_reads_as_its_native_form() -> Result<()> {
        let batch = batch(vec![Some(1)], vec![None])?;
        let schema = batch.schema();
        let or: Arc<dyn PhysicalExpr> = Arc::new(GuardedBooleanExpr::try_new(
            col("g", &schema)?,
            Operator::Or,
            division(&schema)?,
        )?);
        let predicate = BinaryExpr::new(
            col("g", &schema)?,
            Operator::And,
            Arc::new(GuardedConjunctExpr::new(Arc::clone(&or), Arc::clone(&or))),
        );
        let native_or: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("g", &schema)?,
            Operator::Or,
            division(&schema)?,
        ));
        let native = BinaryExpr::new(col("g", &schema)?, Operator::And, native_or);
        assert_eq!(predicate.to_string(), native.to_string());
        Ok(())
    }
}
