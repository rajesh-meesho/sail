// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion_common::alias::AliasGenerator;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{Column, DFSchema, Result, internal_err};
use datafusion_expr::expr::BinaryExpr;
use datafusion_expr::expr_rewriter::NamePreserver;
use datafusion_expr::logical_plan::{Filter, Projection, Sort};
use datafusion_expr::utils::{conjunction, split_conjunction_owned};
use datafusion_expr::{Expr, ExprSchemable, LogicalPlan, Operator, ScalarUDF};
use sail_function::scalar::normalize_float_keys::NormalizeFloatKeys;

use crate::cast_function::cast_function;

/// Computes the correlation keys of `IN` and `EXISTS` subqueries that Sail plans as cast
/// functions, where native decorrelation cannot pull them up, as projected columns.
#[derive(Debug)]
pub struct ProjectPredicateSubqueryCastKeys;

impl OptimizerRule for ProjectPredicateSubqueryCastKeys {
    fn name(&self) -> &str {
        "project_predicate_subquery_cast_keys"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if !matches!(plan, LogicalPlan::Filter(_)) {
            return Ok(Transformed::no(plan));
        }
        let names = NamePreserver::new(&plan);
        plan.map_expressions(|expression| {
            let name = names.save(&expression);
            expression
                .transform_up(|expression| match expression {
                    Expr::Exists(mut exists) => {
                        let result = project_cast_keys(
                            exists.subquery.subquery.as_ref(),
                            config.alias_generator(),
                        )?;
                        if result.transformed {
                            exists.subquery.subquery = Arc::new(result.data);
                        }
                        Ok(Transformed::new_transformed(
                            Expr::Exists(exists),
                            result.transformed,
                        ))
                    }
                    Expr::InSubquery(mut in_subquery) => {
                        let result = project_cast_keys(
                            in_subquery.subquery.subquery.as_ref(),
                            config.alias_generator(),
                        )?;
                        if result.transformed {
                            in_subquery.subquery.subquery = Arc::new(result.data);
                        }
                        Ok(Transformed::new_transformed(
                            Expr::InSubquery(in_subquery),
                            result.transformed,
                        ))
                    }
                    _ => Ok(Transformed::no(expression)),
                })
                .map(|result| result.update_data(|expression| name.restore(expression)))
        })
    }
}

/// Sail plans some casts as functions, such as FLOAT or DOUBLE to DECIMAL, which rounds like
/// Spark, and DOUBLE to STRING, which writes Java's text. Native decorrelation pulls a
/// correlated equality above an aggregate with aggregate functions only for a column or a
/// cast of one. Where such a key is left below that aggregate, a projection computes the
/// function as a column, after the filter's uncorrelated conditions, and the equality compares
/// that column, so that the subquery is still decorrelated and groups by the function's value.
/// A FLOAT or DOUBLE input merges NaNs and signed zeros first, as Spark's grouping does.
pub(crate) fn project_cast_keys(
    plan: &LogicalPlan,
    aliases: &AliasGenerator,
) -> Result<Transformed<LogicalPlan>> {
    project_below(plan.clone(), false, aliases)
}

fn project_below(
    plan: LogicalPlan,
    below_aggregate: bool,
    aliases: &AliasGenerator,
) -> Result<Transformed<LogicalPlan>> {
    // Native decorrelation pulls a key column above a limit, which then applies once for all
    // outer rows, so a key below a limit stays a function and the subquery is not decorrelated.
    if matches!(
        &plan,
        LogicalPlan::Limit(_) | LogicalPlan::Sort(Sort { fetch: Some(_), .. })
    ) {
        return Ok(Transformed::no(plan));
    }
    // An aggregate without aggregate functions acts as a distinct, and native
    // decorrelation pulls any correlated filter above it.
    let below = below_aggregate
        || matches!(&plan, LogicalPlan::Aggregate(aggregate) if !aggregate.aggr_expr.is_empty());
    plan.map_children(|child| project_below(child, below, aliases))?
        .transform_data(|plan| match plan {
            LogicalPlan::Filter(filter) if below_aggregate => project_keys(filter, aliases),
            _ => Ok(Transformed::no(plan)),
        })
}

/// Rewrites a filter with cast function keys into the uncorrelated conditions, a projection
/// that adds each key as a column, the correlated conditions on those columns, and a
/// projection of the filter's own columns.
fn project_keys(filter: Filter, aliases: &AliasGenerator) -> Result<Transformed<LogicalPlan>> {
    let (local, correlated): (Vec<_>, Vec<_>) = split_conjunction_owned(filter.predicate.clone())
        .into_iter()
        .partition(|conjunct| !conjunct.contains_outer());
    if !correlated
        .iter()
        .any(|conjunct| key_function(conjunct).is_some())
    {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    }
    let schema = Arc::clone(filter.input.schema());
    let mut input = Arc::clone(&filter.input);
    if let Some(local) = conjunction(local) {
        input = Arc::new(LogicalPlan::Filter(Filter::try_new(local, input)?));
    }
    let mut keys = vec![];
    let correlated = correlated
        .into_iter()
        .map(|conjunct| key_column(conjunct, &schema, aliases, &mut keys))
        .collect::<Result<Vec<_>>>()?;
    let Some(correlated) = conjunction(correlated) else {
        return internal_err!("a filter with a correlated key has no correlated condition");
    };
    let columns = schema
        .columns()
        .into_iter()
        .map(Expr::Column)
        .collect::<Vec<_>>();
    let projected = columns
        .iter()
        .cloned()
        .chain(
            keys.into_iter()
                .map(|(function, name)| function.alias(name)),
        )
        .collect::<Vec<_>>();
    let input = LogicalPlan::Projection(Projection::try_new(projected, input)?);
    let filtered = LogicalPlan::Filter(Filter::try_new(correlated, Arc::new(input))?);
    Ok(Transformed::yes(LogicalPlan::Projection(
        Projection::try_new(columns, Arc::new(filtered))?,
    )))
}

/// The cast function call and the outer expression of `function(column) = outer`.
fn key_function(conjunct: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = conjunct
    else {
        return None;
    };
    let outer = |expression: &Expr| expression.contains_outer() && !expression.any_column_refs();
    let function = |expression: &Expr| {
        cast_function(expression).is_some_and(|cast| matches!(cast.input, Expr::Column(_)))
    };
    if function(left) && outer(right) {
        Some((left, right))
    } else if function(right) && outer(left) {
        Some((right, left))
    } else {
        None
    }
}

/// Replaces the cast function of a key with the column that computes it, reusing the column
/// of an equal key. Key names come from the optimizer's alias generator, so they stay unique
/// when native decorrelation pulls keys from several filters into one plan.
fn key_column(
    conjunct: Expr,
    schema: &DFSchema,
    aliases: &AliasGenerator,
    keys: &mut Vec<(Expr, String)>,
) -> Result<Expr> {
    let Some((function, outer)) = key_function(&conjunct) else {
        return Ok(conjunct);
    };
    let Some(cast) = cast_function(function) else {
        return Ok(conjunct);
    };
    // Spark merges NaNs and signed zeros of a FLOAT or DOUBLE key, but keeps them apart inside
    // a struct or an array.
    let input = if matches!(
        cast.input.get_type(schema)?,
        DataType::Float32 | DataType::Float64
    ) {
        ScalarUDF::from(NormalizeFloatKeys::nan_and_zero()).call(vec![cast.input.clone()])
    } else {
        cast.input.clone()
    };
    let key = cast.function.call(vec![input]);
    let name = match keys.iter().find(|(existing, _)| existing == &key) {
        Some((_, name)) => name.clone(),
        None => {
            let name = loop {
                let name = aliases.next("__sail_cast_key");
                if !schema.has_column_with_unqualified_name(&name) {
                    break name;
                }
            };
            keys.push((key, name.clone()));
            name
        }
    };
    Ok(Expr::Column(Column::from_name(name)).eq(outer.clone()))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::empty::EmptyTable;
    use datafusion::datasource::provider_as_source;
    use datafusion::functions_aggregate::expr_fn::max;
    use datafusion_common::tree_node::TreeNodeRecursion;
    use datafusion_expr::{LogicalPlanBuilder, ScalarUDF, col, lit, out_ref_col};
    use sail_function::scalar::conversion::float_to_decimal::FloatToDecimal;
    use sail_function::scalar::conversion::to_string::ToUtf8;

    use super::*;

    fn scan() -> Result<LogicalPlanBuilder> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Float64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        LogicalPlanBuilder::scan(
            "i",
            provider_as_source(Arc::new(EmptyTable::new(schema))),
            None,
        )
    }

    fn key(null_on_overflow: bool) -> Expr {
        ScalarUDF::from(FloatToDecimal::new(10, 2, null_on_overflow))
            .call(vec![col("d")])
            .eq(out_ref_col(DataType::Decimal128(10, 2), "k"))
    }

    fn filters(plan: &LogicalPlan) -> Result<Vec<Expr>> {
        let mut predicates = vec![];
        plan.apply(|plan| {
            if let LogicalPlan::Filter(filter) = plan {
                predicates.push(filter.predicate.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(predicates)
    }

    fn projections(plan: &LogicalPlan) -> Result<Vec<Vec<Expr>>> {
        let mut expressions = vec![];
        plan.apply(|plan| {
            if let LogicalPlan::Projection(projection) = plan {
                expressions.push(projection.expr.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(expressions)
    }

    #[test]
    fn projects_a_key_below_an_aggregate() -> Result<()> {
        for null_on_overflow in [false, true] {
            let function =
                ScalarUDF::from(FloatToDecimal::new(10, 2, null_on_overflow)).call(vec![
                    ScalarUDF::from(NormalizeFloatKeys::nan_and_zero()).call(vec![col("i.d")]),
                ]);
            let plan = scan()?
                .filter(key(null_on_overflow))?
                .aggregate(Vec::<Expr>::new(), vec![max(col("v"))])?
                .build()?;
            let result = project_cast_keys(&plan, &AliasGenerator::new())?;
            assert!(result.transformed);
            assert_eq!(result.data.schema(), plan.schema());
            assert_eq!(
                filters(&result.data)?,
                vec![col("__sail_cast_key_1").eq(out_ref_col(DataType::Decimal128(10, 2), "k"))]
            );
            assert_eq!(
                projections(&result.data)?,
                vec![
                    vec![col("i.d"), col("i.v")],
                    vec![col("i.d"), col("i.v"), function.alias("__sail_cast_key_1")],
                ]
            );
        }
        Ok(())
    }

    #[test]
    fn projects_a_key_after_the_uncorrelated_conditions() -> Result<()> {
        let function = ScalarUDF::from(ToUtf8::new()).call(vec![col("d")]);
        let predicate = function
            .clone()
            .eq(out_ref_col(DataType::Utf8, "k"))
            .and(col("v").gt(lit(0_i64)))
            .and(col("v").lt(out_ref_col(DataType::Int64, "x")));
        let plan = scan()?
            .filter(predicate)?
            .aggregate(Vec::<Expr>::new(), vec![max(col("v"))])?
            .build()?;
        let result = project_cast_keys(&plan, &AliasGenerator::new())?;
        assert!(result.transformed);
        assert_eq!(result.data.schema(), plan.schema());
        assert_eq!(
            filters(&result.data)?,
            vec![
                col("__sail_cast_key_1")
                    .eq(out_ref_col(DataType::Utf8, "k"))
                    .and(col("i.v").lt(out_ref_col(DataType::Int64, "x"))),
                col("i.v").gt(lit(0_i64)),
            ]
        );
        Ok(())
    }

    #[test]
    fn keeps_the_function_below_a_limit() -> Result<()> {
        let limit = scan()?
            .filter(key(false))?
            .limit(0, Some(1))?
            .aggregate(Vec::<Expr>::new(), vec![max(col("v"))])?
            .build()?;
        let sort_with_fetch = scan()?
            .filter(key(false))?
            .sort_with_limit(vec![col("v").sort(true, false)], Some(1))?
            .aggregate(Vec::<Expr>::new(), vec![max(col("v"))])?
            .build()?;
        for plan in [limit, sort_with_fetch] {
            let result = project_cast_keys(&plan, &AliasGenerator::new())?;
            assert!(!result.transformed);
            assert_eq!(result.data, plan);
        }
        Ok(())
    }

    #[test]
    fn keeps_the_function_where_native_decorrelation_can_pull_it_up() -> Result<()> {
        let without_aggregate = scan()?.filter(key(false))?.build()?;
        let above_aggregate = scan()?
            .aggregate(vec![col("d")], vec![max(col("v"))])?
            .filter(key(false))?
            .build()?;
        let distinct = scan()?
            .filter(key(false))?
            .aggregate(vec![col("v")], Vec::<Expr>::new())?
            .build()?;
        for plan in [without_aggregate, above_aggregate, distinct] {
            let result = project_cast_keys(&plan, &AliasGenerator::new())?;
            assert!(!result.transformed);
            assert_eq!(result.data, plan);
        }
        Ok(())
    }
}
