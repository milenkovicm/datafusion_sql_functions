//! Spark-style SQL user defined functions (`CREATE FUNCTION ... RETURN <expr>`)
//! for Apache DataFusion.
//!
//! ```rust
//! # use datafusion::prelude::SessionContext;
//! # use datafusion_sql_functions::SqlUdfExtension;
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> datafusion::common::Result<()> {
//! let ctx = SessionContext::new_with_sql_udf_support();
//!
//! ctx.sql("CREATE FUNCTION our_sub(a BIGINT, b BIGINT) RETURNS BIGINT RETURN $a - $b")
//!     .await?;
//! ctx.sql("CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1)")
//!     .await?;
//!
//! ctx.sql("SELECT our_sub(21, 12)").await?.show().await?;
//! # Ok(())
//! # }
//! ```
//!
//! Arguments are referenced positionally (`$1`, `$2`) or by name with a `$`
//! prefix (`$a`). Bare argument names are resolved as columns by the
//! DataFusion SQL planner and fail.
//!
//! Functions are macros: every call is replaced with the function body during
//! planning, so there is no runtime overhead. Scalar functions are expanded by
//! the regular expression simplifier, aggregate functions by
//! [ExpandSqlUdafRule].
//!
//! Output columns keep the name of the call (`udf_sub(t.a,t.b)`) unless the
//! query aliases them. Calls nested in other expressions or predicates show
//! up as their expanded body in plans, e.g. `Filter: t.a - t.b > Int64(0)`.

mod analyzer;
mod definition;
mod factory;

use std::sync::Arc;

use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionContext;

pub use analyzer::ExpandSqlUdafRule;
pub use definition::{SqlUdfDefinition, SqlUdfKind};
pub use factory::SqlFunctionFactory;

/// Configures a [SessionStateBuilder] with SQL UDF support: registers
/// [SqlFunctionFactory] and appends [ExpandSqlUdafRule] after the default
/// analyzer rules.
///
/// Useful when the session state is built by hand (Ballista, custom setups).
pub fn with_sql_udf_support(builder: SessionStateBuilder) -> SessionStateBuilder {
    builder
        .with_function_factory(Some(Arc::new(SqlFunctionFactory::default())))
        .with_analyzer_rule(Arc::new(ExpandSqlUdafRule::default()))
}

/// Adds SQL UDF support to a [SessionContext].
pub trait SqlUdfExtension {
    /// Creates a [SessionContext] with default features and SQL UDF support.
    fn new_with_sql_udf_support() -> SessionContext {
        let state =
            with_sql_udf_support(SessionStateBuilder::new().with_default_features()).build();
        SessionContext::new_with_state(state)
    }

    /// Enables SQL UDF support on an existing context.
    ///
    /// Call it only once per context, otherwise the analyzer rule is added
    /// more than once.
    fn enable_sql_udf(&self);
}

impl SqlUdfExtension for SessionContext {
    fn enable_sql_udf(&self) {
        self.state_ref()
            .write()
            .set_function_factory(Arc::new(SqlFunctionFactory::default()));
        self.add_analyzer_rule(Arc::new(ExpandSqlUdafRule::default()));
    }
}
