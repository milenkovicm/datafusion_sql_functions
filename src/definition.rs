//! SQL UDF definitions and the placeholder UDF/UDAF implementations that
//! stand in for them during planning.
//!
//! A SQL function is never executed. The registered UDF/UDAF only exists so
//! that the SQL planner can resolve the function name and its types. Every
//! call is later replaced with the function body, where each `$n` placeholder
//! is swapped for the n-th call argument:
//!
//! * scalar functions are replaced through [ScalarUDFImpl::simplify], which
//!   runs as part of the `SimplifyExpressions` optimizer rule;
//! * aggregate functions are replaced by [crate::ExpandSqlUdafRule]. The body
//!   may be any expression over aggregates (e.g. `sum($1) / count($1)`), so
//!   the `Aggregate` plan node itself has to be rewritten.

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion, TreeNodeVisitor};
use datafusion::common::{DataFusionError, Result, exec_err, internal_err, not_impl_err, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, ScalarFunction};
use datafusion::logical_expr::function::{AccumulatorArgs, AggregateFunctionSimplification};
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, Expr, ScalarFunctionArgs,
    ScalarUDF, ScalarUDFImpl, Signature, TypeSignature, Volatility, and,
};

/// Maximum nesting of SQL UDAFs calling other SQL UDAFs, guards against
/// accidental recursion.
const MAX_EXPANSION_DEPTH: usize = 64;

/// Body of a SQL function together with everything needed to expand a call.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FunctionBody {
    /// Function body, type coerced, containing `$1..$n` placeholders.
    /// Already cast to the declared return type.
    pub(crate) expr: Expr,
    /// Default value expression for each argument (if any), already cast to
    /// the argument type. May reference earlier arguments as placeholders.
    pub(crate) defaults: Vec<Option<Expr>>,
}

impl FunctionBody {
    /// Replaces placeholders in the body with the call arguments, filling in
    /// default values for any trailing arguments that were not provided.
    pub(crate) fn expand(&self, mut args: Vec<Expr>) -> Result<Expr> {
        if args.len() > self.defaults.len() {
            return plan_err!(
                "Function expects at most {} argument(s), {} provided",
                self.defaults.len(),
                args.len()
            );
        }
        let provided = args.len();
        for (position, default) in self.defaults.iter().enumerate().skip(provided) {
            let Some(default) = default else {
                return plan_err!("Function argument ${} not provided", position + 1);
            };
            let value = replace_placeholders(default, &args)?;
            args.push(value);
        }
        replace_placeholders(&self.expr, &args)
    }
}

/// Replaces placeholders such as `$1` with the matching argument (`args[0]`).
fn replace_placeholders(expr: &Expr, args: &[Expr]) -> Result<Expr> {
    expr.clone()
        .transform(|e| match e {
            Expr::Placeholder(placeholder) => {
                let position = parse_placeholder_identifier(&placeholder.id)?;
                match args.get(position) {
                    Some(arg) => Ok(Transformed::yes(arg.clone())),
                    None => exec_err!(
                        "Function argument {} not provided, argument missing!",
                        placeholder.id
                    ),
                }
            }
            _ => Ok(Transformed::no(e)),
        })
        .map(|t| t.data)
}

/// Parses a `$X` placeholder (`X >= 1`) into a zero based argument position.
fn parse_placeholder_identifier(placeholder: &str) -> Result<usize> {
    let Some(value) = placeholder.strip_prefix('$') else {
        return exec_err!("Placeholder `{placeholder}` should start with `$`!");
    };
    match value.parse::<usize>() {
        Ok(position) if position >= 1 => Ok(position - 1),
        Ok(_) => exec_err!("Placeholder `{placeholder}` must be `$1` or greater"),
        Err(e) => Err(DataFusionError::Execution(format!(
            "Placeholder `{placeholder}` parsing error: {e}!"
        ))),
    }
}

/// Builds a signature which accepts every arity between the number of
/// required arguments and the total number of arguments.
fn signature(
    arg_types: &[DataType],
    defaults: &[Option<Expr>],
    volatility: Volatility,
) -> Signature {
    let required = defaults
        .iter()
        .position(Option::is_some)
        .unwrap_or(arg_types.len());

    if required == arg_types.len() {
        if arg_types.is_empty() {
            Signature::nullary(volatility)
        } else {
            Signature::exact(arg_types.to_vec(), volatility)
        }
    } else {
        let variants = (required..=arg_types.len())
            .map(|arity| {
                if arity == 0 {
                    TypeSignature::Nullary
                } else {
                    TypeSignature::Exact(arg_types[..arity].to_vec())
                }
            })
            .collect();
        Signature::one_of(variants, volatility)
    }
}

/// Kind of SQL function, derived from its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlUdfKind {
    /// Scalar function, body has no aggregates
    Scalar,
    /// Aggregate function, body contains at least one aggregate
    Aggregate,
    /// Window function, body contains a window function (not supported)
    Window,
}

/// SQL UDF definition, the result of a `CREATE FUNCTION` statement.
#[derive(Debug)]
pub struct SqlUdfDefinition {
    /// Name of the function
    pub name: String,
    pub(crate) body: FunctionBody,
    pub(crate) arg_types: Vec<DataType>,
    pub(crate) return_type: DataType,
    pub(crate) volatility: Volatility,
    pub(crate) kind: SqlUdfKind,
}

impl SqlUdfDefinition {
    /// Kind of the defined function
    pub fn kind(&self) -> SqlUdfKind {
        self.kind
    }

    /// Creates the placeholder scalar UDF for this definition
    pub(crate) fn into_udf(self) -> ScalarUDF {
        ScalarUDF::new_from_impl(ScalarFunctionWrapper {
            signature: signature(&self.arg_types, &self.body.defaults, self.volatility),
            name: self.name,
            body: self.body,
            return_type: self.return_type,
        })
    }

    /// Creates the placeholder aggregate UDF for this definition
    pub(crate) fn into_udaf(self) -> AggregateUDF {
        AggregateUDF::new_from_impl(AggregateFunctionWrapper {
            signature: signature(&self.arg_types, &self.body.defaults, self.volatility),
            name: self.name,
            body: self.body,
            return_type: self.return_type,
        })
    }
}

/// Scalar UDF standing in for a SQL scalar function. It is always simplified
/// to its body and never invoked.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScalarFunctionWrapper {
    name: String,
    body: FunctionBody,
    signature: Signature,
    return_type: DataType,
}

impl ScalarUDFImpl for ScalarFunctionWrapper {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.return_type.clone())
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!(
            "SQL function `{}` should have been replaced by its definition during planning",
            self.name
        )
    }

    fn simplify(&self, args: Vec<Expr>, _info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        Ok(ExprSimplifyResult::Simplified(self.body.expand(args)?))
    }
}

/// Aggregate UDF standing in for a SQL aggregate function. Calls are
/// expanded by [crate::ExpandSqlUdafRule] and it never creates an accumulator.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct AggregateFunctionWrapper {
    name: String,
    body: FunctionBody,
    signature: Signature,
    return_type: DataType,
}

impl AggregateFunctionWrapper {
    /// Expands a single call of this function into its body, pushing a
    /// `FILTER (WHERE ..)` of the call down to every aggregate in the body.
    pub(crate) fn expand_call(&self, call: AggregateFunction) -> Result<Expr> {
        let params = call.params;
        if params.distinct {
            return not_impl_err!("DISTINCT is not supported for SQL function `{}`", self.name);
        }
        if !params.order_by.is_empty() {
            return not_impl_err!(
                "ORDER BY within SQL function `{}` call is not supported",
                self.name
            );
        }
        let expanded = self.body.expand(params.args)?;

        match params.filter {
            None => Ok(expanded),
            Some(filter) => expanded
                .transform(|e| match e {
                    Expr::AggregateFunction(mut inner) => {
                        inner.params.filter = Some(Box::new(match inner.params.filter.take() {
                            Some(existing) => and(*existing, (*filter).clone()),
                            None => (*filter).clone(),
                        }));
                        // aggregates can't be nested, no need to look further
                        Ok(Transformed::new(
                            Expr::AggregateFunction(inner),
                            true,
                            TreeNodeRecursion::Jump,
                        ))
                    }
                    _ => Ok(Transformed::no(e)),
                })
                .map(|t| t.data),
        }
    }
}

impl AggregateUDFImpl for AggregateFunctionWrapper {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.return_type.clone())
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        internal_err!(
            "SQL function `{}` should have been replaced by its definition during planning. \
             Is `ExpandSqlUdafRule` registered?",
            self.name
        )
    }

    /// Fallback for contexts not handled by [crate::ExpandSqlUdafRule].
    /// Only valid when the body is a single aggregate call.
    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        if !matches!(self.body.expr, Expr::AggregateFunction(_)) {
            return None;
        }
        let wrapper = self.clone();
        Some(Box::new(move |call, _| wrapper.expand_call(call)))
    }
}

/// Returns the SQL UDAF implementation behind an aggregate call, if any.
pub(crate) fn as_sql_udaf(call: &AggregateFunction) -> Option<&AggregateFunctionWrapper> {
    call.func.inner().downcast_ref::<AggregateFunctionWrapper>()
}

/// Expands all SQL UDAF calls in `expr`, including SQL UDAFs used in the
/// body of other SQL UDAFs.
pub(crate) fn expand_sql_udafs(expr: Expr) -> Result<Transformed<Expr>> {
    let mut current = Transformed::no(expr);
    for _ in 0..MAX_EXPANSION_DEPTH {
        let step = current.data.clone().transform(|e| match e {
            Expr::AggregateFunction(call) => match as_sql_udaf(&call).is_some() {
                true => {
                    let udaf = Arc::clone(&call.func);
                    let wrapper = udaf
                        .inner()
                        .downcast_ref::<AggregateFunctionWrapper>()
                        .expect("checked above");
                    Ok(Transformed::yes(wrapper.expand_call(call)?))
                }
                false => Ok(Transformed::new(
                    Expr::AggregateFunction(call),
                    false,
                    TreeNodeRecursion::Jump,
                )),
            },
            _ => Ok(Transformed::no(e)),
        })?;
        if !step.transformed {
            return Ok(current);
        }
        current = Transformed::yes(step.data);
    }
    plan_err!(
        "SQL aggregate function expansion exceeded depth {MAX_EXPANSION_DEPTH}, recursive definition?"
    )
}

/// Infers [Volatility] of an expression: the most volatile function used.
pub(crate) struct FunctionVolatilityVisitor {
    volatility: Volatility,
}

impl FunctionVolatilityVisitor {
    pub(crate) fn infer(expr: &Expr) -> Result<Volatility> {
        let mut visitor = Self {
            volatility: Volatility::Immutable,
        };
        expr.visit(&mut visitor)?;
        Ok(visitor.volatility)
    }

    fn update(&mut self, volatility: Volatility) {
        let rank = |v: Volatility| match v {
            Volatility::Immutable => 0,
            Volatility::Stable => 1,
            Volatility::Volatile => 2,
        };
        if rank(volatility) > rank(self.volatility) {
            self.volatility = volatility;
        }
    }
}

impl<'n> TreeNodeVisitor<'n> for FunctionVolatilityVisitor {
    type Node = Expr;

    fn f_down(&mut self, node: &'n Expr) -> Result<TreeNodeRecursion> {
        match node {
            Expr::ScalarFunction(ScalarFunction { func, .. }) => {
                self.update(func.signature().volatility)
            }
            Expr::AggregateFunction(AggregateFunction { func, .. }) => {
                self.update(func.signature().volatility)
            }
            _ => (),
        }
        Ok(TreeNodeRecursion::Continue)
    }
}

/// Determines whether a function body defines a scalar, aggregate or window
/// function.
pub(crate) struct SqlUdfKindVisitor {
    kind: SqlUdfKind,
}

impl SqlUdfKindVisitor {
    pub(crate) fn infer(expr: &Expr) -> Result<SqlUdfKind> {
        let mut visitor = Self {
            kind: SqlUdfKind::Scalar,
        };
        expr.visit(&mut visitor)?;
        Ok(visitor.kind)
    }
}

impl<'n> TreeNodeVisitor<'n> for SqlUdfKindVisitor {
    type Node = Expr;

    fn f_down(&mut self, node: &'n Expr) -> Result<TreeNodeRecursion> {
        match node {
            Expr::WindowFunction(_) => {
                self.kind = SqlUdfKind::Window;
                Ok(TreeNodeRecursion::Stop)
            }
            Expr::AggregateFunction(_) => {
                self.kind = SqlUdfKind::Aggregate;
                // keep looking, a window function anywhere wins
                Ok(TreeNodeRecursion::Jump)
            }
            _ => Ok(TreeNodeRecursion::Continue),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_placeholders() {
        assert_eq!(parse_placeholder_identifier("$1").unwrap(), 0);
        assert_eq!(parse_placeholder_identifier("$12").unwrap(), 11);
        assert!(parse_placeholder_identifier("$0").is_err());
        assert!(parse_placeholder_identifier("$a").is_err());
        assert!(parse_placeholder_identifier("1").is_err());
    }

    #[test]
    fn signature_with_defaults() {
        let types = vec![DataType::Int64, DataType::Int64];
        let defaults = vec![None, Some(Expr::Literal(1i64.into(), None))];
        let sig = signature(&types, &defaults, Volatility::Immutable);
        match sig.type_signature {
            TypeSignature::OneOf(variants) => assert_eq!(
                variants,
                vec![
                    TypeSignature::Exact(vec![DataType::Int64]),
                    TypeSignature::Exact(vec![DataType::Int64, DataType::Int64]),
                ]
            ),
            other => panic!("unexpected signature {other:?}"),
        }
    }
}
