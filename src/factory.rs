//! [FunctionFactory] turning `CREATE FUNCTION ... LANGUAGE SQL` statements
//! into registered placeholder functions.

use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, exec_err, not_impl_err, plan_err};
use datafusion::execution::context::{FunctionFactory, RegisterFunction, SessionState};
use datafusion::logical_expr::{CreateFunction, Expr, ExprSchemable, cast};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;

use crate::definition::{
    FunctionBody, FunctionVolatilityVisitor, SqlUdfDefinition, SqlUdfKind, SqlUdfKindVisitor,
};

/// Handles `CREATE FUNCTION` statements with a SQL expression body.
///
/// ```sql
/// CREATE [OR REPLACE] [TEMPORARY] FUNCTION name([arg_name] type [DEFAULT expr], ...)
///   [RETURNS type]
///   [LANGUAGE SQL]
///   [IMMUTABLE | STABLE | VOLATILE]
///   RETURN expression
/// ```
#[derive(Debug, Default)]
pub struct SqlFunctionFactory {}

#[async_trait::async_trait]
impl FunctionFactory for SqlFunctionFactory {
    async fn create(
        &self,
        state: &SessionState,
        statement: CreateFunction,
    ) -> Result<RegisterFunction> {
        let name = statement.name.clone();
        if !statement.or_replace
            && (state.scalar_functions().contains_key(&name)
                || state.aggregate_functions().contains_key(&name)
                || state.window_functions().contains_key(&name))
        {
            return exec_err!(
                "Function `{name}` already exists, use CREATE OR REPLACE FUNCTION to replace it"
            );
        }

        let definition = Self::definition(statement)?;
        match definition.kind() {
            SqlUdfKind::Scalar => {
                log::debug!("registering SQL UDF: {}", definition.name);
                Ok(RegisterFunction::Scalar(Arc::new(definition.into_udf())))
            }
            SqlUdfKind::Aggregate => {
                log::debug!("registering SQL UDAF: {}", definition.name);
                Ok(RegisterFunction::Aggregate(Arc::new(
                    definition.into_udaf(),
                )))
            }
            SqlUdfKind::Window => {
                not_impl_err!("SQL window functions are not supported (function `{name}`)")
            }
        }
    }
}

impl SqlFunctionFactory {
    /// Validates the statement and builds the function definition.
    pub fn definition(statement: CreateFunction) -> Result<SqlUdfDefinition> {
        let name = statement.name;

        let language = statement
            .params
            .language
            .map(|i| i.value.to_ascii_lowercase())
            .unwrap_or_else(|| "sql".to_string());
        if language != "sql" {
            return exec_err!("Function language [{language}] is not supported, only SQL is!");
        }

        let Some(body) = statement.params.function_body else {
            return plan_err!("Function `{name}` has no body, expected `RETURN <expression>`");
        };
        reject_subqueries(&name, &body)?;

        let kind = SqlUdfKindVisitor::infer(&body)?;
        let volatility = match statement.params.behavior {
            Some(volatility) => volatility,
            None => FunctionVolatilityVisitor::infer(&body)?,
        };

        // Placeholders carry their types, so the body can be coerced and
        // typed without any input schema.
        let schema = DFSchema::empty();
        let body = coerce(body, &schema)?;
        let body_type = body.get_type(&schema)?;
        let return_type = statement.return_type.unwrap_or_else(|| body_type.clone());
        let body = cast_if_needed(body, &body_type, &return_type);

        let args = statement.args.unwrap_or_default();
        let arg_types = args.iter().map(|a| a.data_type.clone()).collect::<Vec<_>>();
        let defaults = args
            .into_iter()
            .map(|arg| {
                arg.default_expr
                    .map(|default| {
                        reject_subqueries(&name, &default)?;
                        let default = coerce(default, &schema)?;
                        let default_type = default.get_type(&schema)?;
                        Ok(cast_if_needed(default, &default_type, &arg.data_type))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(SqlUdfDefinition {
            name,
            body: FunctionBody {
                expr: body,
                defaults,
            },
            arg_types,
            return_type,
            volatility,
            kind,
        })
    }
}

fn coerce(expr: Expr, schema: &DFSchema) -> Result<Expr> {
    let mut rewriter = TypeCoercionRewriter::new(schema);
    Ok(expr.rewrite(&mut rewriter)?.data)
}

fn cast_if_needed(
    expr: Expr,
    from: &datafusion::arrow::datatypes::DataType,
    to: &datafusion::arrow::datatypes::DataType,
) -> Expr {
    if from == to {
        expr
    } else {
        cast(expr, to.clone())
    }
}

/// Substituting placeholders inside subquery plans is not supported.
fn reject_subqueries(name: &str, expr: &Expr) -> Result<()> {
    let mut found = false;
    expr.apply(|e| {
        if matches!(
            e,
            Expr::ScalarSubquery(_)
                | Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::SetComparison(_)
        ) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if found {
        not_impl_err!("Subqueries in the body of SQL function `{name}` are not supported")
    } else {
        Ok(())
    }
}
