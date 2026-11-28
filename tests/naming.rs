//! Expanded SQL function calls keep the call's name as the output column name.

use datafusion::common::Result;
use datafusion::prelude::SessionContext;
use datafusion_sql_functions::SqlUdfExtension;

async fn context() -> Result<SessionContext> {
    let ctx = SessionContext::new_with_sql_udf_support();
    ctx.sql(
        "CREATE TABLE t (g BIGINT, a BIGINT, b BIGINT) AS VALUES (1, 1, 2), (1, 5, 3), (2, 10, 4)",
    )
    .await?
    .collect()
    .await?;
    ctx.sql("CREATE FUNCTION udf_sub(a BIGINT, b BIGINT) RETURNS BIGINT RETURN $a - $b")
        .await?;
    ctx.sql("CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1)")
        .await?;
    Ok(ctx)
}

async fn assert_column_name(ctx: &SessionContext, sql: &str, expected: &str) -> Result<()> {
    let df = ctx.sql(sql).await?;
    assert_eq!(df.schema().field(0).name(), expected, "logical schema");

    let optimized = df.clone().into_optimized_plan()?;
    assert_eq!(
        optimized.schema().field(0).name(),
        expected,
        "optimized schema"
    );

    let batches = df.collect().await?;
    assert_eq!(
        batches[0].schema().field(0).name(),
        expected,
        "batch schema"
    );
    Ok(())
}

#[tokio::test]
async fn scalar_call_keeps_name() -> Result<()> {
    let ctx = context().await?;
    assert_column_name(&ctx, "SELECT udf_sub(a, b) FROM t", "udf_sub(t.a,t.b)").await
}

#[tokio::test]
async fn aggregate_call_keeps_name() -> Result<()> {
    let ctx = context().await?;
    assert_column_name(&ctx, "SELECT my_avg(a) FROM t GROUP BY g", "my_avg(t.a)").await
}

#[tokio::test]
async fn user_alias_wins() -> Result<()> {
    let ctx = context().await?;
    assert_column_name(&ctx, "SELECT udf_sub(a, b) AS d FROM t", "d").await
}
