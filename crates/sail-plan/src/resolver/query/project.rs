// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::mem;
use std::sync::Arc;

use datafusion::arrow::datatypes::FieldRef;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion, TreeNodeRewriter};
use datafusion_common::{Column, DFSchema, DFSchemaRef, TableReference};
use datafusion_expr::expr::{Alias, FieldMetadata, ScalarFunction};
use datafusion_expr::expr_rewriter::normalize_col;
use datafusion_expr::utils::{
    columnize_expr, conjunction, expand_qualified_wildcard, expand_wildcard,
    split_conjunction_owned,
};
use datafusion_expr::{
    EmptyRelation, Expr, ExprSchemable, Filter, LogicalPlan, LogicalPlanBuilder, Projection,
    ScalarUDF,
};
use sail_common::spec;
use sail_common_datafusion::input_file::is_input_file_metadata_function;
use sail_common_datafusion::utils::items::ItemTaker;
use sail_function::scalar::explode::Explode;
use sail_function::scalar::multi_expr::MultiExpr;

use crate::error::{PlanError, PlanResult};
use crate::resolver::PlanResolver;
use crate::resolver::expression::NamedExpr;
use crate::resolver::expression::attribute::qualifier_matches;
use crate::resolver::state::PlanResolverState;
use crate::resolver::tree::PlanRewriter;
use crate::resolver::tree::exists::ExistsRewriter;
use crate::resolver::tree::explode::ExplodeRewriter;
use crate::resolver::tree::monotonic_id::MonotonicIdRewriter;
use crate::resolver::tree::scalar_subquery::CorrelatedScalarSubqueryRewriter;
use crate::resolver::tree::seeded_random::{
    SeededRandomRewriter, SeededRandomScope, contains_generator, contains_seeded_random_call,
};
use crate::resolver::tree::spark_partition_id::SparkPartitionIdRewriter;
use crate::resolver::tree::window::WindowRewriter;

/// Resolved expressions and the stable fields used by later aliases in the list.
pub(super) struct LateralExpressions {
    pub expressions: Vec<Option<NamedExpr>>,
    pub deferred: Vec<(usize, spec::Expr)>,
    /// The staged columns of each expression: one per output name of a generator with
    /// several names, and one otherwise.
    pub columns: Vec<Vec<Column>>,
    pub schema: DFSchemaRef,
}

impl PlanResolver<'_> {
    pub(super) async fn resolve_query_project(
        &self,
        input: Option<spec::QueryPlan>,
        expr: Vec<spec::Expr>,
        project_metadata: bool,
        dataframe: bool,
        state: &mut PlanResolverState,
    ) -> PlanResult<LogicalPlan> {
        let input = match input {
            Some(x) => self.resolve_query_plan_with_hidden_fields(x, state).await?,
            None => self.resolve_query_empty(true)?,
        };
        let (input, expr) = self.resolve_projection_list(input, expr, state).await?;
        let (input, expr) = self.rewrite_wildcard(input, expr, state)?;
        // In an aggregate query, the partition-dependent functions outside the aggregate
        // functions are evaluated over the aggregate output, as in Spark, so only the
        // arguments of the aggregate functions are rewritten over the input here.
        let aggregate_arguments_only = Self::has_aggregate(&expr);
        let (input, expr) = if !aggregate_arguments_only
            && expr.iter().any(|e| contains_generator(&e.expr))
        {
            // Spark evaluates the expressions other than the generators over the output of
            // the generators (`ExtractGenerator`), so they are rewritten afterwards.
            // TODO: The seeded calls in the window functions of these expressions stay
            //   scalar functions, since the window functions are planned before the
            //   second pass.
            let (input, expr) =
                self.rewrite_generator_projection::<MonotonicIdRewriter>(input, expr, state)?;
            let (input, expr) =
                self.rewrite_generator_projection::<SparkPartitionIdRewriter>(input, expr, state)?;
            let (input, expr) =
                self.rewrite_generator_projection::<SeededRandomRewriter>(input, expr, state)?;
            let (input, expr) = self.rewrite_projection::<ExplodeRewriter>(input, expr, state)?;
            let (input, expr) =
                self.rewrite_projection::<MonotonicIdRewriter>(input, expr, state)?;
            self.rewrite_projection::<SparkPartitionIdRewriter>(input, expr, state)?
        } else {
            let (input, expr) = self.rewrite_projection_with::<MonotonicIdRewriter>(
                input,
                expr,
                aggregate_arguments_only,
                state,
            )?;
            let (input, expr) = self.rewrite_projection_with::<SparkPartitionIdRewriter>(
                input,
                expr,
                aggregate_arguments_only,
                state,
            )?;
            let (input, expr) = self.rewrite_projection_with::<SeededRandomRewriter>(
                input,
                expr,
                aggregate_arguments_only,
                state,
            )?;
            self.rewrite_projection::<ExplodeRewriter>(input, expr, state)?
        };
        let (input, expr) = self.rewrite_window_projection(input, expr, state)?;
        // The expressions around the window functions can be evaluated as a whole now.
        let (input, expr) = self.rewrite_projection_with::<SeededRandomRewriter>(
            input,
            expr,
            aggregate_arguments_only,
            state,
        )?;
        let expr = self.rewrite_multi_expr(expr)?;
        if Self::has_aggregate(&expr) {
            self.rewrite_aggregate(input, expr, vec![], None, false, state)
        } else {
            let (input, expr) = self.rewrite_projection::<ExistsRewriter>(input, expr, state)?;
            let mut expr = self.rewrite_named_expressions(expr, state)?;
            if project_metadata {
                for (qualifier, field) in input.schema().iter() {
                    // A rewritten window or generator may add expressions that
                    // have no registered field ID. Only carry scan bindings.
                    if state.get_field_info(field.name()).is_ok_and(|info| {
                        info.projects_metadata() || (dataframe && info.is_metadata())
                    }) {
                        expr.push(Expr::Column(Column::new(qualifier.cloned(), field.name())));
                    }
                }
            }
            Ok(LogicalPlan::Projection(Projection::try_new(
                expr,
                Arc::new(input),
            )?))
        }
    }

    /// Resolve aliases left to right, with input attributes taking precedence.
    /// Scalar aliases are materialized so nondeterministic expressions are evaluated once.
    pub(super) async fn resolve_projection_list(
        &self,
        mut input: LogicalPlan,
        expressions: Vec<spec::Expr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        let LateralExpressions {
            expressions,
            columns,
            ..
        } = self
            .resolve_lateral_expressions(expressions, &input, false, state)
            .await?;
        let mut expressions = expressions
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| PlanError::internal("unexpected deferred projection"))?;
        if columns.is_empty() {
            return Ok((input, expressions));
        }
        let aggregates = datafusion_expr::utils::find_aggregate_exprs(
            &expressions
                .iter()
                .map(|named| named.expr.clone())
                .collect::<Vec<_>>(),
        );
        // Resolve once: resolving a scalar subquery again gives its fields new
        // identities, so its enclosing aggregate would no longer match here.
        if !aggregates.is_empty() {
            input = self.rewrite_aggregate(
                input,
                aggregates
                    .iter()
                    .map(|expr| NamedExpr::new(vec![String::new()], expr.clone()))
                    .collect(),
                vec![],
                None,
                false,
                state,
            )?;
            let aggregate_columns = input.schema().columns();
            for named in &mut expressions {
                named.expr = named
                    .expr
                    .clone()
                    .transform_down(|expr| {
                        Ok(
                            match aggregates.iter().position(|aggregate| aggregate == &expr) {
                                Some(index) => {
                                    Transformed::yes(Expr::Column(aggregate_columns[index].clone()))
                                }
                                None => Transformed::no(expr),
                            },
                        )
                    })?
                    .data;
            }
        }
        self.materialize_lateral_expressions(input, expressions, columns, state)
    }

    /// Resolve dependencies using typed columns, retaining each expression for
    /// materialization instead of resolving subqueries twice or inlining aliases.
    #[expect(deprecated)]
    pub(super) async fn resolve_lateral_expressions(
        &self,
        expressions: Vec<spec::Expr>,
        input: &LogicalPlan,
        defer_unresolved: bool,
        state: &mut PlanResolverState,
    ) -> PlanResult<LateralExpressions> {
        let references = self.lateral_reference_names(&expressions);
        let mut schema = Arc::clone(input.schema());
        let mut aliases = vec![];
        let mut resolved = vec![];
        let mut columns = vec![];
        let mut lateral_columns = HashSet::new();
        let input_columns = input.schema().columns().into_iter().collect::<HashSet<_>>();
        let mut deferred = vec![];
        let mut has_dependencies = false;
        for expression in expressions {
            let named = {
                let mut scope =
                    state.enter_aggregate_scope(crate::resolver::state::AggregateState::Lateral {
                        projections: aliases.clone(),
                    });
                self.resolve_named_expression(expression.clone(), &schema, scope.state())
                    .await
            };
            let named = match named {
                Ok(named) => named,
                Err(_) if defer_unresolved => {
                    deferred.push((resolved.len(), expression));
                    resolved.push(None);
                    let column = Column::new_unqualified(state.register_lateral_field(None)?);
                    lateral_columns.insert(column.clone());
                    columns.push(vec![column]);
                    continue;
                }
                Err(error) => return Err(error),
            };
            let expanded = if matches!(named.expr, Expr::Wildcard { .. }) {
                self.rewrite_wildcard(input.clone(), vec![named], state)?.1
            } else {
                vec![named]
            };
            let expanded = self.rewrite_multi_expr(expanded)?;
            for named in expanded {
                has_dependencies |= named
                    .expr
                    .column_refs()
                    .iter()
                    .any(|c| lateral_columns.contains(*c));
                for aggregate in
                    datafusion_expr::utils::find_aggregate_exprs(std::slice::from_ref(&named.expr))
                {
                    if aggregate
                        .column_refs()
                        .iter()
                        .any(|column| lateral_columns.contains(*column))
                    {
                        return Err(PlanError::analysis(
                            "lateral column alias in aggregate function is not supported",
                        ));
                    }
                }
                // The outputs of a generator are known once it is planned. A generator
                // without an alias is named by its outputs, one column for each.
                let generator = self.generator_outputs(&named, &schema, state)?;
                let named = match &generator {
                    Some(outputs) => NamedExpr {
                        name: outputs.iter().map(|(name, _)| name.clone()).collect(),
                        ..named
                    },
                    None => named,
                };
                let expression_columns = match (named.name.as_slice(), &named.expr) {
                    ([_], Expr::Column(column)) => vec![Column::new(
                        column.relation.clone(),
                        state.register_lateral_field(Some(column.name()))?,
                    )],
                    ([_], _) => vec![Column::new_unqualified(state.register_lateral_field(None)?)],
                    (names, _) => names
                        .iter()
                        .map(|_| Ok(Column::new_unqualified(state.register_lateral_field(None)?)))
                        .collect::<PlanResult<Vec<_>>>()?,
                };
                lateral_columns.extend(expression_columns.iter().cloned());
                columns.push(expression_columns.clone());
                // Only referenced names need a typed staging field. Independent
                // projections must not repeatedly copy an ever-growing schema
                // and alias list merely to discard them after resolution.
                if let Some(references) = &references
                    && named
                        .name
                        .iter()
                        .all(|name| !references.contains(&self.merge_name_key(name)))
                {
                    resolved.push(Some(named));
                    continue;
                }
                // An unchanged visible input name already has precedence over
                // lateral aliases. In particular, a wide wildcard needs no copy
                // of the growing schema for each of its expanded columns.
                if let Expr::Column(source) = &named.expr
                    && input_columns.contains(source)
                    && let [name] = named.name.as_slice()
                    && let info = state.get_field_info(source.name())?
                    && !info.is_hidden()
                    && self.merge_name_key(name) == self.merge_name_key(info.name())
                {
                    resolved.push(Some(named));
                    continue;
                }
                // Generators and expressions awaiting type analysis need no staged
                // field unless a later expression actually references their alias.
                let staged = match (&generator, named.name.as_slice()) {
                    (Some(outputs), _) => Some(
                        outputs
                            .iter()
                            .map(|(_, field)| Arc::clone(field))
                            .collect::<Vec<_>>(),
                    ),
                    (None, [_]) => named
                        .expr
                        .to_field(&schema)
                        .ok()
                        .map(|(_, field)| vec![field]),
                    (None, _) => None,
                };
                let Some(staged) = staged else {
                    resolved.push(Some(named));
                    continue;
                };
                let mut fields = schema
                    .iter()
                    .map(|(q, f)| (q.cloned(), Arc::clone(f)))
                    .collect::<Vec<_>>();
                for (column, field) in expression_columns.iter().zip(staged) {
                    fields.push((
                        column.relation.clone(),
                        Arc::new(field.as_ref().clone().with_name(&column.name)),
                    ));
                }
                schema = Arc::new(DFSchema::new_with_metadata(
                    fields,
                    schema.metadata().clone(),
                )?);
                match expression_columns.as_slice() {
                    [column] => aliases.push(NamedExpr {
                        expr: Expr::Column(column.clone()),
                        ..named.clone()
                    }),
                    _ => aliases.extend(named.name.iter().zip(&expression_columns).map(
                        |(name, column)| {
                            NamedExpr::new(vec![name.clone()], Expr::Column(column.clone()))
                        },
                    )),
                }
                resolved.push(Some(named));
            }
        }
        if !has_dependencies {
            columns.clear();
            schema = Arc::clone(input.schema());
        }
        Ok(LateralExpressions {
            expressions: resolved,
            deferred,
            columns,
            schema,
        })
    }

    /// The name and field of each output column when `named` is a generator, or `None` for
    /// any other expression. The generator is planned over the staged schema as it is when
    /// materialized, so the fields match the materialized columns.
    ///
    /// A generator without an alias and with several outputs takes their default names. With
    /// one output it keeps the name of the expression, since a function planned as a generator
    /// can be named after the function, such as `window`, and not after its output.
    ///
    /// A generator that cannot be planned here gives `None`, so its outputs get no staged
    /// columns. A later expression that uses one of their names then fails on the missing
    /// column; otherwise planning the generator again when it is materialized reports the error.
    fn generator_outputs(
        &self,
        named: &NamedExpr,
        schema: &DFSchemaRef,
        state: &mut PlanResolverState,
    ) -> PlanResult<Option<Vec<(String, FieldRef)>>> {
        let (generator, aliased) = match &named.expr {
            Expr::Alias(alias) => (alias.expr.as_ref(), true),
            expr => (expr, named.name.len() > 1),
        };
        if !is_generator(generator) {
            return Ok(None);
        }
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::clone(schema),
        });
        let Ok((input, rewritten)) = self.rewrite_projection::<ExplodeRewriter>(
            input,
            vec![NamedExpr::new(named.name.clone(), generator.clone())],
            state,
        ) else {
            return Ok(None);
        };
        let outputs = match rewritten.one()?.expr {
            Expr::ScalarFunction(ScalarFunction { func, args })
                if func.inner().is::<MultiExpr>() =>
            {
                args
            }
            expr => vec![expr],
        };
        let names = if aliased || outputs.len() == 1 {
            if outputs.len() != named.name.len() {
                return Err(generator_alias_count_error(outputs.len(), named.name.len()));
            }
            named.name.clone()
        } else {
            outputs
                .iter()
                .map(|output| match output {
                    Expr::Alias(alias) => Ok(alias.name.clone()),
                    _ => Err(PlanError::internal("generator output without a name")),
                })
                .collect::<PlanResult<Vec<_>>>()?
        };
        let Ok(fields) = outputs
            .iter()
            .map(|output| Ok(output.to_field(input.schema())?.1))
            .collect::<PlanResult<Vec<_>>>()
        else {
            return Ok(None);
        };
        Ok(Some(names.into_iter().zip(fields).collect()))
    }

    /// Collect possible lateral roots without resolving expressions twice. For
    /// constructs not handled here, retain all aliases conservatively. A name
    /// may also refer to an input column; normal resolution keeps its precedence.
    fn lateral_reference_names(&self, expressions: &[spec::Expr]) -> Option<HashSet<String>> {
        let mut names = HashSet::new();
        let mut complete = true;
        for expression in expressions {
            super::metadata::visit_expression(expression, &mut |expr| match expr {
                spec::Expr::UnresolvedAttribute {
                    name,
                    plan_id: None,
                    ..
                } => {
                    if let Some(root) = name.parts().first() {
                        names.insert(self.merge_name_key(root.as_ref()));
                    }
                }
                spec::Expr::UnresolvedStar { .. }
                | spec::Expr::UnresolvedRegex { .. }
                | spec::Expr::IdentifierClause { .. }
                | spec::Expr::InSubquery { .. }
                | spec::Expr::ScalarSubquery { .. }
                | spec::Expr::Subquery { .. }
                | spec::Expr::Exists { .. }
                | spec::Expr::Window { .. } => complete = false,
                _ => {}
            });
        }
        complete.then_some(names)
    }

    /// Stage aliases after their input (including aggregation) has been computed.
    pub(super) fn materialize_lateral_expressions(
        &self,
        input: LogicalPlan,
        expressions: Vec<NamedExpr>,
        columns: Vec<Vec<Column>>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        // Siblings share the original input context even when lateral aliases
        // require staging their expressions across separate projections.
        let (mut input, expressions) =
            self.materialize_window_input_file_metadata(input, expressions, &columns, state)?;
        // Spark extracts the generators before resolving lateral aliases (`ExtractGenerator`),
        // so the nondeterministic expressions are evaluated over the output of the generators.
        let aliases = columns.iter().flatten().cloned().collect::<HashSet<_>>();
        let volatile = expressions.iter().any(|named| named.expr.is_volatile());
        let (generators, others): (Vec<_>, Vec<_>) = expressions
            .into_iter()
            .zip(columns)
            .enumerate()
            .partition(|(_, (named, _))| {
                volatile
                    && contains_generator(&named.expr)
                    && !named
                        .expr
                        .column_refs()
                        .into_iter()
                        .any(|c| aliases.contains(c))
            });
        let mut resolved = vec![];
        for (index, (named, columns)) in generators.into_iter().chain(others) {
            // A grouping key may already have materialized this alias below
            // the aggregate and carried it into the aggregate output.
            if let [column] = columns.as_slice()
                && input.schema().has_column(column)
                && named.expr.clone().unalias() == Expr::Column(column.clone())
            {
                resolved.push((index, named));
                continue;
            }
            let (next, named) =
                self.rewrite_projection::<MonotonicIdRewriter>(input, vec![named], state)?;
            let (next, named) =
                self.rewrite_projection::<SparkPartitionIdRewriter>(next, named, state)?;
            let (next, named) =
                self.rewrite_projection::<SeededRandomRewriter>(next, named, state)?;
            let (next, named) = self.rewrite_projection::<ExplodeRewriter>(next, named, state)?;
            let (next, named) = self.rewrite_window_subqueries(next, named, state)?;
            let (next, named) = self.rewrite_projection::<WindowRewriter>(next, named, state)?;
            let (next, named) =
                self.rewrite_projection::<SeededRandomRewriter>(next, named, state)?;
            let (next, named) = self.rewrite_projection::<ExistsRewriter>(next, named, state)?;
            input = next;
            let NamedExpr {
                name,
                expr,
                metadata,
            } = named.one()?;
            // A single alias of a generator with several outputs fails the count check below.
            let expr = match expr {
                Expr::Alias(alias) if is_multi_expr(&alias.expr) => *alias.expr,
                expr => expr,
            };
            // Each output column of a generator is staged under its own column.
            let (name, values) = if is_multi_expr(&expr) {
                let outputs = self.rewrite_multi_expr(vec![NamedExpr::new(name, expr)])?;
                let mut names = vec![];
                let mut values = vec![];
                for output in outputs {
                    names.push(output.name.one()?);
                    values.push(output.expr.unalias_nested().data);
                }
                (names, values)
            } else {
                (name, vec![expr])
            };
            if values.len() != columns.len() {
                return Err(generator_alias_count_error(values.len(), columns.len()));
            }
            let mut exprs = input
                .schema()
                .columns()
                .into_iter()
                .map(Expr::Column)
                .collect::<Vec<_>>();
            exprs.extend(values.into_iter().zip(&columns).map(|(value, column)| {
                value.alias_qualified(column.relation.clone(), &column.name)
            }));
            input = LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(input))?);
            let expr = match columns.as_slice() {
                [column] => Expr::Column(column.clone()),
                _ => ScalarUDF::from(MultiExpr::new())
                    .call(columns.into_iter().map(Expr::Column).collect()),
            };
            let named = NamedExpr {
                name,
                expr,
                metadata,
            };
            resolved.push((index, named));
        }
        resolved.sort_by_key(|(index, _)| *index);
        let resolved = resolved.into_iter().map(|(_, named)| named).collect();
        Ok((input, resolved))
    }

    pub(super) fn rewrite_wildcard(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        fn to_named_expr(
            expr: Expr,
            qualified: bool,
            state: &PlanResolverState,
        ) -> PlanResult<Option<NamedExpr>> {
            let Expr::Column(column) = expr else {
                return Err(PlanError::invalid(
                    "column expected for expanded wildcard expression",
                ));
            };
            let info = state.get_field_info(column.name())?;
            if info.is_metadata() || (info.is_hidden() && !qualified) {
                return Ok(None);
            }
            Ok(Some(NamedExpr::new(
                vec![info.name().to_string()],
                Expr::Column(column),
            )))
        }

        fn expand_outer_wildcard(
            qualifier_filter: Option<&TableReference>,
            input_schema: &DFSchemaRef,
            state: &PlanResolverState,
            projected: &mut Vec<NamedExpr>,
        ) -> PlanResult<()> {
            if qualifier_filter.is_none() && !input_schema.fields().is_empty() {
                return Ok(());
            }

            if let Some(expected) = qualifier_filter {
                let qualifier_in_input = input_schema
                    .iter()
                    .any(|(q, _)| q.is_some_and(|q| *q == *expected));
                if qualifier_in_input {
                    return Ok(());
                }
            }

            if let Some(outer_schema) = state.get_outer_query_schema() {
                for (qualifier, field) in outer_schema.iter() {
                    if let Some(expected) = qualifier_filter
                        && qualifier.is_none_or(|q| expected != q)
                    {
                        continue;
                    }
                    let info = state.get_field_info(field.name())?;
                    if info.is_hidden() {
                        continue;
                    }
                    let outer_col = Expr::OuterReferenceColumn(
                        field.clone(),
                        Column::new(qualifier.cloned(), field.name()),
                    );
                    projected.push(NamedExpr::new(vec![info.name().to_string()], outer_col));
                }
            }
            Ok(())
        }

        let schema = input.schema();
        let mut projected = vec![];
        for e in expr {
            let NamedExpr {
                name,
                expr,
                metadata,
            } = e;
            // FIXME: wildcard options do not take into account opaque field IDs
            match expr {
                #[expect(deprecated)]
                Expr::Wildcard {
                    qualifier: None,
                    options,
                } => {
                    for e in expand_wildcard(schema, &input, Some(&options))? {
                        projected.extend(to_named_expr(e, false, state)?)
                    }
                    expand_outer_wildcard(None, schema, state, &mut projected)?;
                }
                #[expect(deprecated)]
                Expr::Wildcard {
                    qualifier: Some(qualifier),
                    options,
                } => {
                    let parts = state
                        .relation_name(&qualifier)
                        .into_iter()
                        .map(str::to_string)
                        .collect();
                    let qualifiers = schema
                        .iter()
                        .filter_map(|(q, _)| q)
                        .filter(|q| {
                            qualifier_matches(
                                Some(&parts),
                                Some(q),
                                self.config.case_sensitive,
                                state,
                            )
                        })
                        .cloned()
                        .collect::<std::collections::HashSet<_>>();
                    if !qualifiers.is_empty() {
                        let expanded = qualifiers
                            .iter()
                            .map(|qualifier| {
                                expand_qualified_wildcard(qualifier, schema, Some(&options))
                            })
                            .collect::<datafusion_common::Result<Vec<_>>>()?
                            .into_iter()
                            .flatten()
                            .collect::<Vec<_>>();
                        // Walk the schema to preserve source column order.
                        for (q, field) in schema.iter() {
                            if expanded.contains(&Expr::Column(Column::from((q, field)))) {
                                projected.extend(to_named_expr(
                                    Expr::Column(Column::from((q, field))),
                                    true,
                                    state,
                                )?);
                            }
                        }
                    } else {
                        let before = projected.len();
                        expand_outer_wildcard(Some(&qualifier), schema, state, &mut projected)?;
                        if projected.len() == before {
                            return Err(PlanError::analysis(format!(
                                "cannot resolve wildcard: {qualifier}.*"
                            )));
                        }
                    }
                }
                _ => projected.push(NamedExpr {
                    name,
                    expr: columnize_expr(normalize_col(expr, &input)?, &input)?,
                    metadata,
                }),
            }
        }
        Ok((input, projected))
    }

    /// Materialize metadata from this SELECT layer before lowering its windows.
    pub(super) fn rewrite_window_projection(
        &self,
        input: LogicalPlan,
        expressions: Vec<NamedExpr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        let (input, expressions) =
            self.materialize_window_input_file_metadata(input, expressions, &[], state)?;
        let (input, expressions) = self.rewrite_window_subqueries(input, expressions, state)?;
        self.rewrite_projection::<WindowRewriter>(input, expressions, state)
    }

    fn materialize_window_input_file_metadata(
        &self,
        mut input: LogicalPlan,
        mut expressions: Vec<NamedExpr>,
        lateral_columns: &[Vec<Column>],
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        let mut has_window = false;
        for named in &expressions {
            if named
                .expr
                .exists(|expr| Ok(matches!(expr, Expr::WindowFunction(_))))?
            {
                has_window = true;
                break;
            }
        }
        if !has_window {
            return Ok((input, expressions));
        }

        let mut metadata: Vec<(Expr, String)> = Vec::new();
        let mut window_aliases = HashSet::new();
        for (index, named) in expressions.iter_mut().enumerate() {
            let mut extract_metadata = |expr: Expr| {
                let Expr::ScalarFunction(function) = &expr else {
                    return Ok(Transformed::no(expr));
                };
                if !is_input_file_metadata_function(&function.func) {
                    return Ok(Transformed::no(expr));
                }
                let id = match metadata.iter().find(|(candidate, _)| candidate == &expr) {
                    Some((_, id)) => id.clone(),
                    None => {
                        let id = state.next_field_id();
                        metadata.push((expr, id.clone()));
                        id
                    }
                };
                // Internal IDs are not registered user fields. An alias prevents
                // rewrite_named_expressions from treating them as identity fields.
                Ok(Transformed::yes(
                    Expr::Column(Column::new_unqualified(&id)).alias(id),
                ))
            };
            let expr = named.expr.clone();
            let depends_on_window = expr
                .exists(|expr| Ok(matches!(expr, Expr::WindowFunction(_))))?
                || expr
                    .column_refs()
                    .iter()
                    .any(|column| window_aliases.contains(*column));
            if depends_on_window && let Some(columns) = lateral_columns.get(index) {
                window_aliases.extend(columns.iter().cloned());
            }
            named.expr = if depends_on_window {
                // Metadata combined with a window result stays above that window.
                // This also applies through lateral alias chains. Only window
                // arguments and keys are evaluated in the input context.
                expr.transform_up(|expr| {
                    if matches!(expr, Expr::WindowFunction(_)) {
                        expr.transform_up(&mut extract_metadata)
                    } else {
                        Ok(Transformed::no(expr))
                    }
                })?
                .data
            } else {
                // Regular siblings include nested lambda bodies, but Expr traversal
                // never enters independent subquery plans.
                expr.transform_up(&mut extract_metadata)?.data
            };
        }
        if !metadata.is_empty() {
            let projection = input
                .schema()
                .columns()
                .into_iter()
                .map(Expr::Column)
                .chain(metadata.into_iter().map(|(expr, id)| expr.alias(id)))
                .collect();
            input = LogicalPlan::Projection(Projection::try_new(projection, Arc::new(input))?);
        }
        Ok((input, expressions))
    }

    fn has_aggregate(expr: &[NamedExpr]) -> bool {
        expr.iter().any(|e| {
            e.expr
                .exists(|e| match e {
                    Expr::AggregateFunction(_) => Ok(true),
                    _ => Ok(false),
                })
                .unwrap_or(false)
        })
    }

    pub(super) fn rewrite_projection<'s, T>(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        state: &'s mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)>
    where
        T: PlanRewriter<'s> + TreeNodeRewriter<Node = Expr>,
    {
        self.rewrite_projection_with::<T>(input, expr, false, state)
    }

    /// Rewrites the projection, or only the aggregate functions in it if
    /// `aggregate_functions_only` is true.
    pub(super) fn rewrite_projection_with<'s, T>(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        aggregate_functions_only: bool,
        state: &'s mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)>
    where
        T: PlanRewriter<'s> + TreeNodeRewriter<Node = Expr>,
    {
        let within: fn(&Expr) -> bool = if aggregate_functions_only {
            |expr| matches!(expr, Expr::AggregateFunction(_))
        } else {
            |_| true
        };
        self.rewrite_projection_within::<T>(input, expr, within, state)
    }

    /// Rewrites the outermost subexpressions of the projection for which `within` holds.
    fn rewrite_projection_within<'s, T>(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        within: fn(&Expr) -> bool,
        state: &'s mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)>
    where
        T: PlanRewriter<'s> + TreeNodeRewriter<Node = Expr>,
    {
        let mut rewriter = T::new_from_plan(input, state);
        let expr = expr
            .into_iter()
            .map(|e| {
                let NamedExpr {
                    name,
                    expr,
                    metadata,
                } = e;
                let expr = expr
                    .transform_down(|expr| {
                        if !within(&expr) {
                            return Ok(Transformed::no(expr));
                        }
                        let Transformed {
                            data, transformed, ..
                        } = expr.rewrite(&mut rewriter)?;
                        Ok(Transformed::new(data, transformed, TreeNodeRecursion::Jump))
                    })?
                    .data;
                Ok(NamedExpr {
                    name,
                    expr,
                    metadata,
                })
            })
            .collect::<PlanResult<Vec<_>>>()?;
        Ok((rewriter.into_plan()?, expr))
    }

    /// Rewrites the subqueries in the window functions to columns of the input. Spark evaluates
    /// the arguments of window functions in a projection below the window
    /// (`ExtractWindowExpressions`), where its subquery rewrites apply.
    fn rewrite_window_subqueries(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)> {
        let within: fn(&Expr) -> bool = |expr| matches!(expr, Expr::WindowFunction(_));
        let (input, expr) =
            self.rewrite_projection_within::<ExistsRewriter>(input, expr, within, state)?;
        self.rewrite_projection_within::<CorrelatedScalarSubqueryRewriter>(
            input, expr, within, state,
        )
    }

    /// Rewrites only the expressions that contain generators.
    pub(super) fn rewrite_generator_projection<'s, T>(
        &self,
        input: LogicalPlan,
        expr: Vec<NamedExpr>,
        state: &'s mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<NamedExpr>)>
    where
        T: PlanRewriter<'s> + TreeNodeRewriter<Node = Expr>,
    {
        let mut rewriter = T::new_from_plan(input, state);
        let expr = expr
            .into_iter()
            .map(|e| {
                if contains_generator(&e.expr) {
                    Ok(NamedExpr {
                        expr: e.expr.rewrite(&mut rewriter)?.data,
                        ..e
                    })
                } else {
                    Ok(e)
                }
            })
            .collect::<PlanResult<Vec<_>>>()?;
        Ok((rewriter.into_plan()?, expr))
    }

    /// Materialize partition-dependent functions before evaluating an operator's expressions.
    pub(super) fn rewrite_partition_expressions(
        &self,
        input: LogicalPlan,
        expressions: Vec<Expr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<Expr>)> {
        let mut rewriter = MonotonicIdRewriter::new_from_plan(input, state);
        let expressions = expressions
            .into_iter()
            .map(|expr| Ok(expr.rewrite(&mut rewriter)?.data))
            .collect::<PlanResult<Vec<_>>>()?;
        let input = rewriter.into_plan()?;
        let mut rewriter = SparkPartitionIdRewriter::new_from_plan(input, state);
        let expressions = expressions
            .into_iter()
            .map(|expr| Ok(expr.rewrite(&mut rewriter)?.data))
            .collect::<PlanResult<Vec<_>>>()?;
        Ok((rewriter.into_plan()?, expressions))
    }

    /// Materializes the calls of random functions with a seed before evaluating an operator's
    /// expressions, so that each call is seeded once per partition.
    pub(super) fn rewrite_seeded_random_expressions(
        &self,
        input: LogicalPlan,
        expressions: Vec<Expr>,
        scope: SeededRandomScope,
        state: &mut PlanResolverState,
    ) -> PlanResult<(LogicalPlan, Vec<Expr>)> {
        let mut rewriter = SeededRandomRewriter::new(input, state, scope);
        let expressions = expressions
            .into_iter()
            .map(|expr| Ok(expr.rewrite(&mut rewriter)?.data.unalias()))
            .collect::<PlanResult<Vec<_>>>()?;
        Ok((rewriter.into_plan()?, expressions))
    }

    /// Builds the filter of a predicate. Spark evaluates the conjuncts of a filter in order,
    /// each for the rows that satisfy the previous ones, so a conjunct with calls of random
    /// functions with a seed is evaluated after filtering by the previous conjuncts.
    ///
    /// Spark rewrites `IN` and correlated `EXISTS` subqueries to joins above the other
    /// conjuncts (`RewritePredicateSubquery`), so those conjuncts are applied last, in order.
    pub(super) fn rewrite_seeded_random_filter(
        &self,
        input: LogicalPlan,
        predicate: Expr,
        having: bool,
        state: &mut PlanResolverState,
    ) -> PlanResult<LogicalPlan> {
        let filter = |input: LogicalPlan, predicate: Expr| -> PlanResult<LogicalPlan> {
            Ok(if having {
                LogicalPlanBuilder::from(input).having(predicate)?.build()?
            } else {
                LogicalPlan::Filter(Filter::try_new(predicate, Arc::new(input))?)
            })
        };
        if !contains_seeded_random_call(&predicate) {
            return filter(input, predicate);
        }
        if predicate.contains_outer() {
            // Spark removes the correlated conjuncts from a subquery when it decorrelates it,
            // and evaluates those it cannot remove before the others, so they are applied
            // first. The optimizer moves them above the nodes when they can be removed.
            let (correlated, uncorrelated): (Vec<_>, Vec<_>) =
                split_conjunction_owned(predicate.clone())
                    .into_iter()
                    .partition(Expr::contains_outer);
            if having || correlated.iter().any(contains_seeded_random_call) {
                return filter(input, predicate);
            }
            let Some(correlated) = conjunction(correlated) else {
                return filter(input, predicate);
            };
            let plan = filter(input, correlated)?;
            return match conjunction(uncorrelated) {
                Some(predicate) => {
                    self.rewrite_seeded_random_filter(plan, predicate, having, state)
                }
                None => Ok(plan),
            };
        }
        let (joined, conjuncts): (Vec<_>, Vec<_>) = split_conjunction_owned(predicate)
            .into_iter()
            .partition(has_join_subquery);
        let mut plan = input;
        let mut pending = vec![];
        for conjunct in conjuncts {
            if !contains_seeded_random_call(&conjunct) {
                pending.push(conjunct);
                continue;
            }
            if let Some(predicate) = conjunction(mem::take(&mut pending)) {
                plan = filter(plan, predicate)?;
            }
            plan = self.rewrite_seeded_random_conjunct(plan, conjunct, &filter, state)?;
        }
        if !joined.iter().any(contains_seeded_random_call) {
            return match conjunction(pending.into_iter().chain(joined)) {
                Some(predicate) => filter(plan, predicate),
                None => Ok(plan),
            };
        }
        if let Some(predicate) = conjunction(pending) {
            plan = filter(plan, predicate)?;
        }
        for conjunct in joined {
            plan = if contains_seeded_random_call(&conjunct) {
                self.rewrite_seeded_random_conjunct(plan, conjunct, &filter, state)?
            } else {
                filter(plan, conjunct)?
            };
        }
        Ok(plan)
    }

    fn rewrite_seeded_random_conjunct(
        &self,
        input: LogicalPlan,
        conjunct: Expr,
        filter: &impl Fn(LogicalPlan, Expr) -> PlanResult<LogicalPlan>,
        state: &mut PlanResolverState,
    ) -> PlanResult<LogicalPlan> {
        let (input, conjunct) = self.rewrite_seeded_random_expressions(
            input,
            vec![conjunct],
            SeededRandomScope::Expression,
            state,
        )?;
        filter(input, conjunct.one()?)
    }

    pub(super) fn rewrite_multi_expr(&self, expr: Vec<NamedExpr>) -> PlanResult<Vec<NamedExpr>> {
        let mut out = vec![];
        for e in expr {
            let NamedExpr {
                name,
                expr,
                metadata,
            } = e;
            match expr {
                Expr::ScalarFunction(ScalarFunction { func, args }) => {
                    if func.inner().is::<MultiExpr>() {
                        // The metadata from the original expression are ignored.
                        if name.len() == args.len() {
                            for (name, arg) in name.into_iter().zip(args) {
                                out.push(NamedExpr::new(vec![name], arg));
                            }
                        } else {
                            for arg in args {
                                out.push(NamedExpr::try_from_alias_expr(arg)?);
                            }
                        }
                    } else {
                        out.push(NamedExpr {
                            name,
                            expr: func.call(args),
                            metadata,
                        });
                    }
                }
                _ => {
                    out.push(NamedExpr {
                        name,
                        expr,
                        metadata,
                    });
                }
            };
        }
        Ok(out)
    }

    /// Rewrite named expressions to DataFusion expressions.
    /// A field is registered for each name.
    /// If the expression is a column expression, all plan IDs for the column are registered for the field.
    /// This means the column must refer to a **registered field** of the input plan. Otherwise, the column must be wrapped with an alias.
    pub(super) fn rewrite_named_expressions(
        &self,
        expr: Vec<NamedExpr>,
        state: &mut PlanResolverState,
    ) -> PlanResult<Vec<Expr>> {
        expr.into_iter()
            .map(|e| {
                let NamedExpr {
                    name,
                    expr,
                    metadata,
                } = e;
                let name = if name.len() == 1 {
                    name.one()?
                } else {
                    let names = format!("({})", name.join(", "));
                    return Err(PlanError::invalid(format!(
                        "one name expected for expression, got: {names}"
                    )));
                };
                let field_id = if let Expr::Column(Column { name: field_id, .. }) = &expr {
                    state.register_identity_field(name, field_id)?
                } else {
                    state.register_field_name(name)
                };
                let qualifier = if let Expr::Column(column) = &expr {
                    column
                        .relation
                        .clone()
                        .filter(|relation| relation.table() != datafusion_expr::UNNAMED_TABLE)
                } else {
                    None
                };
                if !metadata.is_empty() {
                    let metadata_map: HashMap<String, String> = metadata.into_iter().collect();
                    let field_metadata = Some(FieldMetadata::from(metadata_map));
                    Ok(expr.alias_with_metadata(field_id, field_metadata))
                } else {
                    Ok(expr.alias_qualified(qualifier, field_id))
                }
            })
            .collect()
    }

    /// Builds a projection whose expressions are mostly aliased input columns.
    /// An aliased column keeps its input field, so reuse it instead of looking up
    /// every column in the input schema, which is quadratic in the width.
    pub(super) fn projection_reusing_input_fields(
        expr: Vec<Expr>,
        input: LogicalPlan,
    ) -> PlanResult<LogicalPlan> {
        let schema = input.schema();
        // Let DataFusion project the functional dependencies when there are any.
        if !schema.functional_dependencies().is_empty() {
            return Ok(LogicalPlan::Projection(Projection::try_new(
                expr,
                Arc::new(input),
            )?));
        }
        // Field IDs are unique, so a column almost always names a single field.
        // Leave duplicate names to DataFusion's lookup.
        let mut indices = HashMap::with_capacity(schema.fields().len());
        for (index, field) in schema.fields().iter().enumerate() {
            indices
                .entry(field.name().as_str())
                .and_modify(|x| *x = None)
                .or_insert(Some(index));
        }
        let fields = expr
            .iter()
            .map(|expr| {
                if let Expr::Alias(Alias {
                    expr: inner,
                    relation,
                    name,
                    metadata: None,
                }) = expr
                    && let Expr::Column(column) = inner.as_ref()
                    && let Some(Some(index)) = indices.get(column.name.as_str())
                    && let (qualifier, field) = schema.qualified_field(*index)
                    && qualifier == column.relation.as_ref()
                {
                    let field = field.as_ref().clone().with_name(name);
                    Ok((relation.clone(), Arc::new(field)))
                } else {
                    expr.to_field(schema)
                }
            })
            .collect::<datafusion_common::Result<Vec<_>>>()?;
        let schema = Arc::new(DFSchema::new_with_metadata(
            fields,
            schema.metadata().clone(),
        )?);
        Ok(LogicalPlan::Projection(Projection::try_new_with_schema(
            expr,
            Arc::new(input),
            schema,
        )?))
    }
}

/// Returns whether the expression has an `IN` or a correlated `EXISTS` subquery, which Spark
/// rewrites to a join.
fn has_join_subquery(expr: &Expr) -> bool {
    expr.exists(|e| {
        Ok(match e {
            Expr::InSubquery(_) | Expr::SetComparison(_) => true,
            Expr::Exists(exists) => !exists.subquery.outer_ref_columns.is_empty(),
            _ => false,
        })
    })
    .unwrap_or(true)
}

fn generator_alias_count_error(outputs: usize, aliases: usize) -> PlanError {
    PlanError::analysis(format!(
        "[UDTF_ALIAS_NUMBER_MISMATCH] The number of aliases supplied in the AS clause does not match the number of columns output by the UDTF. Expected {outputs} aliases, but got {aliases}."
    ))
}

fn is_generator(expr: &Expr) -> bool {
    matches!(expr, Expr::ScalarFunction(ScalarFunction { func, .. }) if func.inner().is::<Explode>())
}

fn is_multi_expr(expr: &Expr) -> bool {
    matches!(expr, Expr::ScalarFunction(ScalarFunction { func, .. }) if func.inner().is::<MultiExpr>())
}

#[cfg(test)]
mod tests {
    use datafusion::functions::expr_fn::input_file_name;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::functions_window::row_number::row_number_udwf;
    use datafusion::prelude::SessionContext;
    use datafusion_expr::expr::{Lambda, WindowFunction};
    use datafusion_expr::{LogicalPlanBuilder, ScalarUDF, col, lit, scalar_subquery};
    use sail_common_datafusion::input_file::{InputFileBlockLengthFunc, InputFileBlockStartFunc};
    use sail_function::scalar::conditional::coalesce::CoalesceFunc;

    use super::*;
    use crate::config::PlanConfig;

    fn input(state: &mut PlanResolverState) -> PlanResult<LogicalPlan> {
        let id = state.register_field_name("id");
        Ok(LogicalPlanBuilder::empty(false)
            .project(vec![lit(1_i64).alias(id)])?
            .build()?)
    }

    fn has_metadata(expr: &Expr) -> datafusion_common::Result<bool> {
        expr.exists(|expr| {
            Ok(matches!(expr, Expr::ScalarFunction(function)
            if is_input_file_metadata_function(&function.func)))
        })
    }

    #[test]
    fn materializes_window_siblings_arguments_and_keys_once() -> PlanResult<()> {
        let context = SessionContext::new();
        let resolver = PlanResolver::new(&context, Arc::new(PlanConfig::new()?));
        let mut state = PlanResolverState::new();
        let input = input(&mut state)?;
        let name = ScalarUDF::from(CoalesceFunc::new()).call(vec![input_file_name(), lit("")]);
        let start = ScalarUDF::from(InputFileBlockStartFunc::new()).call(vec![]);
        let length = ScalarUDF::from(InputFileBlockLengthFunc::new()).call(vec![]);
        let mut window = WindowFunction::new(sum_udaf(), vec![start.clone()]);
        window.params.partition_by = vec![name.clone()];
        window.params.order_by = vec![length.clone().sort(true, true)];
        let expressions = vec![
            NamedExpr::new(vec!["total".into()], Expr::WindowFunction(Box::new(window))),
            NamedExpr::new(vec!["name".into()], name.clone())
                .with_metadata(vec![("comment".into(), "file".into())]),
            NamedExpr::new(vec!["start".into()], start),
            NamedExpr::new(vec!["length".into()], length + lit(1_i64)),
            NamedExpr::new(vec!["again".into()], name),
        ];
        let original = expressions.clone();
        let (plan, expressions) =
            resolver.rewrite_window_projection(input.clone(), expressions, &mut state)?;
        for (actual, expected) in expressions.iter().zip(&original) {
            assert_eq!(actual.name, expected.name);
            assert_eq!(actual.metadata, expected.metadata);
            assert!(!has_metadata(&actual.expr)?);
        }
        let LogicalPlan::Window(window) = &plan else {
            return Err(PlanError::internal("expected window"));
        };
        assert!(!has_metadata(&window.window_expr[0])?);
        let LogicalPlan::Projection(projection) = window.input.as_ref() else {
            return Err(PlanError::internal("expected metadata projection"));
        };
        assert_eq!(projection.input.as_ref(), &input);
        assert_eq!(projection.expr.len(), input.schema().fields().len() + 3);
        let projected = resolver.rewrite_named_expressions(expressions, &mut state)?;
        let result = Projection::try_new(projected, Arc::new(plan))?;
        assert_eq!(result.schema.fields().len(), original.len());
        assert_eq!(
            result.schema.field(1).metadata().get("comment"),
            Some(&"file".to_string())
        );
        Ok(())
    }

    #[test]
    fn keeps_metadata_combined_with_window_results_above_window() -> PlanResult<()> {
        let context = SessionContext::new();
        let resolver = PlanResolver::new(&context, Arc::new(PlanConfig::new()?));
        for metadata in [
            input_file_name(),
            ScalarUDF::from(InputFileBlockStartFunc::new()).call(vec![]),
            ScalarUDF::from(InputFileBlockLengthFunc::new()).call(vec![]),
        ] {
            for metadata_in_keys in [false, true] {
                let mut state = PlanResolverState::new();
                let input = input(&mut state)?;
                let mut function = WindowFunction::new(row_number_udwf(), vec![]);
                if metadata_in_keys {
                    function.params.partition_by = vec![metadata.clone()];
                }
                let combined = metadata
                    .clone()
                    .is_not_null()
                    .and(Expr::WindowFunction(Box::new(function)).gt(lit(0_u64)));
                let (plan, expressions) = resolver.rewrite_window_projection(
                    input.clone(),
                    vec![NamedExpr::new(vec!["combined".into()], combined)],
                    &mut state,
                )?;
                assert!(has_metadata(&expressions[0].expr)?);
                let LogicalPlan::Window(window) = plan else {
                    return Err(PlanError::internal("expected window"));
                };
                assert!(!has_metadata(&window.window_expr[0])?);
                if metadata_in_keys {
                    let LogicalPlan::Projection(projection) = window.input.as_ref() else {
                        return Err(PlanError::internal("expected metadata projection"));
                    };
                    assert_eq!(projection.input.as_ref(), &input);
                    assert_eq!(projection.expr.len(), input.schema().fields().len() + 1);
                } else {
                    assert_eq!(window.input.as_ref(), &input);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn traverses_nested_lambdas_but_not_subquery_plans() -> PlanResult<()> {
        let context = SessionContext::new();
        let resolver = PlanResolver::new(&context, Arc::new(PlanConfig::new()?));
        let mut state = PlanResolverState::new();
        let input = input(&mut state)?;
        let nested = Expr::Lambda(Lambda::new(
            vec!["x".into()],
            Expr::Lambda(Lambda::new(vec!["y".into()], input_file_name())),
        ));
        let subquery = scalar_subquery(Arc::new(
            LogicalPlanBuilder::empty(false)
                .project(vec![
                    ScalarUDF::from(InputFileBlockLengthFunc::new()).call(vec![]),
                ])?
                .build()?,
        ));
        let expressions = vec![
            NamedExpr::new(
                vec!["rn".into()],
                Expr::WindowFunction(Box::new(WindowFunction::new(row_number_udwf(), vec![]))),
            ),
            NamedExpr::new(vec!["nested".into()], nested),
            NamedExpr::new(vec!["subquery".into()], subquery.clone()),
        ];
        let (plan, expressions) =
            resolver.rewrite_window_projection(input, expressions, &mut state)?;
        assert!(!has_metadata(&expressions[1].expr)?);
        assert_eq!(expressions[2].expr, subquery);
        let LogicalPlan::Window(window) = plan else {
            return Err(PlanError::internal("expected window"));
        };
        let LogicalPlan::Projection(projection) = window.input.as_ref() else {
            return Err(PlanError::internal("expected metadata projection"));
        };
        assert_eq!(projection.expr.len(), 2);
        Ok(())
    }

    #[test]
    fn projection_after_window_keeps_its_original_layer() -> PlanResult<()> {
        let context = SessionContext::new();
        let resolver = PlanResolver::new(&context, Arc::new(PlanConfig::new()?));
        let mut state = PlanResolverState::new();
        let input = input(&mut state)?;
        let (window, _) = resolver.rewrite_window_projection(
            input,
            vec![NamedExpr::new(
                vec!["rn".into()],
                Expr::WindowFunction(Box::new(WindowFunction::new(row_number_udwf(), vec![]))),
            )],
            &mut state,
        )?;
        let expressions = vec![NamedExpr::new(vec!["name".into()], input_file_name())];
        let (plan, actual) =
            resolver.rewrite_window_projection(window.clone(), expressions.clone(), &mut state)?;
        assert_eq!(plan, window);
        assert_eq!(actual, expressions);
        Ok(())
    }

    #[test]
    fn aggregate_window_projection_stays_above_aggregation() -> PlanResult<()> {
        let context = SessionContext::new();
        let resolver = PlanResolver::new(&context, Arc::new(PlanConfig::new()?));
        let mut state = PlanResolverState::new();
        let input = input(&mut state)?;
        let id = input.schema().field(0).name().clone();
        let aggregate = LogicalPlanBuilder::from(input)
            .aggregate(vec![col(id)], Vec::<Expr>::new())?
            .build()?;
        let expressions = vec![
            NamedExpr::new(
                vec!["rn".into()],
                Expr::WindowFunction(Box::new(WindowFunction::new(row_number_udwf(), vec![]))),
            ),
            NamedExpr::new(vec!["name".into()], input_file_name()),
        ];
        let (plan, _) =
            resolver.rewrite_window_projection(aggregate.clone(), expressions, &mut state)?;
        let LogicalPlan::Window(window) = plan else {
            return Err(PlanError::internal("expected window"));
        };
        let LogicalPlan::Projection(projection) = window.input.as_ref() else {
            return Err(PlanError::internal("expected metadata projection"));
        };
        assert_eq!(projection.input.as_ref(), &aggregate);
        Ok(())
    }
}
