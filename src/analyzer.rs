//! Analyzer rule expanding SQL aggregate functions.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, not_impl_err};
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::utils::find_aggregate_exprs;
use datafusion::logical_expr::{
    Aggregate, Expr, LogicalPlan, Projection, WindowFunctionDefinition,
};
use datafusion::optimizer::AnalyzerRule;

use crate::definition::{AggregateFunctionWrapper, as_sql_udaf, expand_sql_udafs};

/// Replaces calls to SQL aggregate functions with their definition.
///
/// A body such as `sum($1) / count($1)` can't stay inside an `Aggregate`
/// node, so the node is rewritten into an `Aggregate` computing the inner
/// aggregates, plus a `Projection` evaluating the body on top of it:
///
/// ```text
/// Aggregate: groupBy=[[t.g]], aggr=[[my_avg(t.x)]]
/// ```
///
/// becomes
///
/// ```text
/// Projection: t.g, sum(t.x) / count(t.x) AS my_avg(t.x)
///   Aggregate: groupBy=[[t.g]], aggr=[[sum(t.x), count(t.x)]]
/// ```
///
/// The projection keeps the original output schema, so nodes above it
/// (HAVING, ORDER BY, ...) are unaffected.
///
/// Must run after type coercion, which is the case when added with
/// `SessionContext::add_analyzer_rule`.
#[derive(Debug, Default)]
pub struct ExpandSqlUdafRule {}

impl AnalyzerRule for ExpandSqlUdafRule {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan
            .transform_up_with_subqueries(|plan| match plan {
                LogicalPlan::Aggregate(aggregate) => rewrite_aggregate(aggregate),
                other => {
                    reject_window_usage(&other)?;
                    Ok(Transformed::no(other))
                }
            })?
            .data)
    }

    fn name(&self) -> &str {
        "expand_sql_udaf"
    }
}

fn contains_sql_udaf(expr: &Expr) -> bool {
    expr.exists(|e| Ok(matches!(e, Expr::AggregateFunction(call) if as_sql_udaf(call).is_some())))
        .unwrap_or(false)
}

fn rewrite_aggregate(aggregate: Aggregate) -> Result<Transformed<LogicalPlan>> {
    if !aggregate.aggr_expr.iter().any(contains_sql_udaf) {
        return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
    }

    let Aggregate {
        input,
        group_expr,
        aggr_expr,
        schema,
        ..
    } = aggregate;

    // grouping columns (and `__grouping_id` for grouping sets) come first,
    // aggregate expressions last
    let group_fields = schema.fields().len() - aggr_expr.len();
    let mut projection: Vec<Expr> = schema
        .iter()
        .take(group_fields)
        .map(|(qualifier, field)| Expr::Column(Column::new(qualifier.cloned(), field.name())))
        .collect();

    let mut new_aggr_expr: Vec<Expr> = Vec::with_capacity(aggr_expr.len());
    let mut add_aggregate = |expr: Expr| {
        if !new_aggr_expr.contains(&expr) {
            new_aggr_expr.push(expr);
        }
    };

    for (expr, (qualifier, field)) in aggr_expr.into_iter().zip(schema.iter().skip(group_fields)) {
        let expanded = expand_sql_udafs(expr)?;
        if !expanded.transformed {
            add_aggregate(expanded.data);
            projection.push(Expr::Column(Column::new(qualifier.cloned(), field.name())));
            continue;
        }

        let body = match expanded.data {
            Expr::Alias(alias) => *alias.expr,
            body => body,
        };
        for inner in find_aggregate_exprs([&body]) {
            add_aggregate(inner);
        }
        // reference the inner aggregates by their output column
        let body = body
            .transform_down(|e| match e {
                Expr::AggregateFunction(_) => Ok(Transformed::new(
                    Expr::Column(Column::new_unqualified(e.schema_name().to_string())),
                    true,
                    TreeNodeRecursion::Jump,
                )),
                _ => Ok(Transformed::no(e)),
            })?
            .data;
        projection.push(body.alias_qualified(qualifier.cloned(), field.name()));
    }

    let aggregate = Aggregate::try_new(input, group_expr, new_aggr_expr)?;
    let projection = Projection::try_new(projection, Arc::new(LogicalPlan::Aggregate(aggregate)))?;
    Ok(Transformed::yes(LogicalPlan::Projection(projection)))
}

/// SQL aggregate functions used as window functions can't be expanded.
fn reject_window_usage(plan: &LogicalPlan) -> Result<()> {
    let mut name = None;
    plan.apply_expressions(|expr| {
        expr.apply(|e| {
            if let Expr::WindowFunction(window) = e
                && let WindowFunction {
                    fun: WindowFunctionDefinition::AggregateUDF(udaf),
                    ..
                } = window.as_ref()
                && udaf
                    .inner()
                    .downcast_ref::<AggregateFunctionWrapper>()
                    .is_some()
            {
                name = Some(udaf.name().to_string());
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    match name {
        Some(name) => {
            not_impl_err!("SQL aggregate function `{name}` can't be used as a window function")
        }
        None => Ok(()),
    }
}
