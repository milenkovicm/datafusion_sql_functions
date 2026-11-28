use datafusion::prelude::*;
use datafusion_sql_functions::SqlUdfExtension;

#[tokio::main]
async fn main() -> datafusion::common::Result<()> {
    let ctx = SessionContext::new_with_sql_udf_support();
    ctx.sql("CREATE TABLE t (g VARCHAR, x DOUBLE) AS VALUES ('a', 1.0), ('a', 3.0), ('b', 2.0)")
        .await?
        .collect()
        .await?;
    ctx.sql("CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1)")
        .await?;
    let df = ctx
        .sql("SELECT g, my_avg(x) AS a FROM t GROUP BY g HAVING my_avg(x) > 1 ORDER BY a")
        .await?;
    println!("{}", df.clone().into_optimized_plan()?.display_indent());
    df.show().await?;
    Ok(())
}
