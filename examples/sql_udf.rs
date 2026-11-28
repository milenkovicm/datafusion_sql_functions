use datafusion::prelude::*;
use datafusion_sql_functions::SqlUdfExtension;

#[tokio::main]
async fn main() -> datafusion::common::Result<()> {
    let ctx = SessionContext::new_with_sql_udf_support();
    ctx.sql("CREATE TABLE t (a BIGINT, b BIGINT) AS VALUES (1, 2), (5, 3), (10, 4)")
        .await?
        .collect()
        .await?;
    ctx.sql("CREATE FUNCTION udf_sub(a BIGINT, b BIGINT DEFAULT 1) RETURNS BIGINT RETURN $a - $b")
        .await?;
    let df = ctx
        .sql("SELECT a, b, udf_sub(a, b) AS d, udf_sub(a) AS d1 FROM t WHERE udf_sub(a, b) > 0 ORDER BY d")
        .await?;
    println!("{}", df.clone().into_optimized_plan()?.display_indent());
    df.show().await?;
    Ok(())
}
