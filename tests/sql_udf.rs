use std::sync::Arc;

use datafusion::arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::assert_batches_eq;
use datafusion::common::Result;
use datafusion::prelude::SessionContext;
use datafusion_sql_functions::SqlUdfExtension;

/// Context with SQL UDF support and a small table `t`:
///
/// | id (Int32) | g (Utf8) | x (Float64, nullable) | n (Int64) |
fn context() -> Result<SessionContext> {
    let _ = env_logger::builder().is_test(true).try_init();
    let ctx = SessionContext::new_with_sql_udf_support();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("g", DataType::Utf8, false),
        Field::new("x", DataType::Float64, true),
        Field::new("n", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
            Arc::new(StringArray::from(vec!["a", "a", "b", "b", "b", "c"])),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(3.0),
                Some(2.0),
                Some(4.0),
                None,
                Some(10.0),
            ])),
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, 60])),
        ],
    )?;
    ctx.register_batch("t", batch)?;
    Ok(ctx)
}

async fn run(ctx: &SessionContext, sql: &str) -> Result<Vec<RecordBatch>> {
    ctx.sql(sql).await?.collect().await
}

async fn optimized_plan(ctx: &SessionContext, sql: &str) -> Result<String> {
    let plan = ctx.sql(sql).await?.into_optimized_plan()?;
    Ok(plan.display_indent().to_string())
}

// ---------------------------------------------------------------------------
// scalar functions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn positional_arguments() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION our_sub(BIGINT, BIGINT) RETURNS BIGINT RETURN $1 - $2",
    )
    .await?;

    let result = run(&ctx, "SELECT our_sub(21, 12) AS result").await?;
    assert_batches_eq!(
        [
            "+--------+",
            "| result |",
            "+--------+",
            "| 9      |",
            "+--------+",
        ],
        &result
    );
    Ok(())
}

#[tokio::test]
async fn named_arguments() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION our_sub(a BIGINT, b BIGINT) RETURNS BIGINT RETURN $a - $b",
    )
    .await?;

    let result = run(
        &ctx,
        "SELECT our_sub(n, id) AS r FROM t ORDER BY id LIMIT 2",
    )
    .await?;
    assert_batches_eq!(
        ["+----+", "| r  |", "+----+", "| 9  |", "| 18 |", "+----+"],
        &result
    );
    Ok(())
}

#[tokio::test]
async fn bare_argument_names_are_not_resolved() -> Result<()> {
    // DataFusion only resolves named arguments as `$name` placeholders
    let ctx = context()?;
    let err = run(
        &ctx,
        "CREATE FUNCTION f(a BIGINT) RETURNS BIGINT RETURN a + 1",
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("No field named a"), "{err}");
    Ok(())
}

#[tokio::test]
async fn return_type_is_inferred() -> Result<()> {
    let ctx = context()?;
    run(&ctx, "CREATE FUNCTION half(x DOUBLE) RETURN $x / 2").await?;

    let df = ctx.sql("SELECT half(id) AS h FROM t WHERE id = 3").await?;
    assert_eq!(df.schema().field(0).data_type(), &DataType::Float64);
    assert_batches_eq!(
        ["+-----+", "| h   |", "+-----+", "| 1.5 |", "+-----+"],
        &df.collect().await?
    );
    Ok(())
}

#[tokio::test]
async fn result_is_cast_to_declared_type() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION as_text(x BIGINT) RETURNS VARCHAR RETURN $x * 2",
    )
    .await?;

    let df = ctx.sql("SELECT as_text(21) AS r").await?;
    assert_eq!(df.schema().field(0).data_type(), &DataType::Utf8View);
    assert_batches_eq!(
        ["+----+", "| r  |", "+----+", "| 42 |", "+----+"],
        &df.collect().await?
    );
    Ok(())
}

#[tokio::test]
async fn case_expression_in_projection_filter_and_sort() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        r#"CREATE FUNCTION assign_color(BIGINT, BIGINT)
           RETURNS VARCHAR
           RETURN CASE WHEN $1 < $2 THEN 'RED' ELSE 'BLUE' END"#,
    )
    .await?;

    let sql = "SELECT id, assign_color(id, 4) AS c FROM t \
               WHERE assign_color(id, 4) IN ('BLUE', 'RED') ORDER BY c, id";
    let result = run(&ctx, sql).await?;
    assert_batches_eq!(
        [
            "+----+------+",
            "| id | c    |",
            "+----+------+",
            "| 4  | BLUE |",
            "| 5  | BLUE |",
            "| 6  | BLUE |",
            "| 1  | RED  |",
            "| 2  | RED  |",
            "| 3  | RED  |",
            "+----+------+",
        ],
        &result
    );

    let plan = optimized_plan(&ctx, sql).await?;
    assert!(
        !plan.contains("assign_color(t.id"),
        "function not expanded:\n{plan}"
    );
    assert!(plan.contains("CASE WHEN"), "{plan}");
    Ok(())
}

#[tokio::test]
async fn function_calling_function() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION inc(x BIGINT) RETURNS BIGINT RETURN $x + 1",
    )
    .await?;
    run(
        &ctx,
        "CREATE FUNCTION inc2(x BIGINT) RETURNS BIGINT RETURN inc(inc($x))",
    )
    .await?;

    let result = run(&ctx, "SELECT inc2(40) AS r").await?;
    assert_batches_eq!(["+----+", "| r  |", "+----+", "| 42 |", "+----+"], &result);
    Ok(())
}

#[tokio::test]
async fn default_arguments() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION add_some(x BIGINT, y BIGINT DEFAULT 100) RETURNS BIGINT RETURN $x + $y",
    )
    .await?;

    let result = run(&ctx, "SELECT add_some(1) AS a, add_some(1, 2) AS b").await?;
    assert_batches_eq!(
        [
            "+-----+---+",
            "| a   | b |",
            "+-----+---+",
            "| 101 | 3 |",
            "+-----+---+",
        ],
        &result
    );
    Ok(())
}

#[tokio::test]
async fn no_arguments() -> Result<()> {
    let ctx = context()?;
    run(&ctx, "CREATE FUNCTION answer() RETURNS BIGINT RETURN 42").await?;

    let result = run(&ctx, "SELECT answer() AS r").await?;
    assert_batches_eq!(["+----+", "| r  |", "+----+", "| 42 |", "+----+"], &result);
    Ok(())
}

// ---------------------------------------------------------------------------
// aggregate functions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn single_aggregate_body() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION double_sum(BIGINT) RETURNS BIGINT RETURN sum($1 * 2)",
    )
    .await?;

    let result = run(&ctx, "SELECT double_sum(n) AS s FROM t").await?;
    assert_batches_eq!(
        ["+-----+", "| s   |", "+-----+", "| 420 |", "+-----+"],
        &result
    );
    Ok(())
}

#[tokio::test]
async fn composite_aggregate_with_group_by_having_order_by() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1)",
    )
    .await?;

    let sql = "SELECT g, my_avg(x) AS a, max(x) AS m FROM t \
               GROUP BY g HAVING my_avg(x) > 1.5 ORDER BY my_avg(x) DESC";
    let result = run(&ctx, sql).await?;
    assert_batches_eq!(
        [
            "+---+------+------+",
            "| g | a    | m    |",
            "+---+------+------+",
            "| c | 10.0 | 10.0 |",
            "| b | 3.0  | 4.0  |",
            "| a | 2.0  | 3.0  |",
            "+---+------+------+",
        ],
        &result
    );

    let plan = optimized_plan(&ctx, sql).await?;
    assert!(
        !plan.contains("my_avg(t.x)]"),
        "function not expanded:\n{plan}"
    );
    Ok(())
}

#[tokio::test]
async fn aggregate_with_filter_and_builtin_sharing_inner_aggregate() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION spread(BIGINT) RETURNS BIGINT RETURN max($1) - min($1)",
    )
    .await?;

    let result = run(
        &ctx,
        "SELECT spread(n) AS s, spread(n) FILTER (WHERE id > 2) AS f, max(n) AS m FROM t",
    )
    .await?;
    assert_batches_eq!(
        [
            "+----+----+----+",
            "| s  | f  | m  |",
            "+----+----+----+",
            "| 50 | 30 | 60 |",
            "+----+----+----+",
        ],
        &result
    );
    Ok(())
}

#[tokio::test]
async fn aggregate_calling_aggregate_and_scalar() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION inc(x DOUBLE) RETURNS DOUBLE RETURN $x + 1",
    )
    .await?;
    run(
        &ctx,
        "CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1)",
    )
    .await?;
    run(
        &ctx,
        "CREATE FUNCTION inc_avg(DOUBLE) RETURNS DOUBLE RETURN inc(my_avg($1))",
    )
    .await?;

    let result = run(
        &ctx,
        "SELECT g, inc_avg(x) AS a FROM t GROUP BY g ORDER BY g",
    )
    .await?;
    assert_batches_eq!(
        [
            "+---+------+",
            "| g | a    |",
            "+---+------+",
            "| a | 3.0  |",
            "| b | 4.0  |",
            "| c | 11.0 |",
            "+---+------+",
        ],
        &result
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// DDL and errors
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unsupported_language() -> Result<()> {
    let ctx = context()?;
    let err = run(
        &ctx,
        "CREATE FUNCTION f(BIGINT) RETURNS BIGINT LANGUAGE python RETURN $1",
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("not supported"), "{err}");
    Ok(())
}

#[tokio::test]
async fn create_or_replace_and_drop() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 1",
    )
    .await?;

    let err = run(
        &ctx,
        "CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 2",
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("already exists"), "{err}");

    run(
        &ctx,
        "CREATE OR REPLACE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 2",
    )
    .await?;
    let result = run(&ctx, "SELECT f(1) AS r").await?;
    assert_batches_eq!(["+---+", "| r |", "+---+", "| 3 |", "+---+"], &result);

    run(&ctx, "DROP FUNCTION f").await?;
    assert!(run(&ctx, "SELECT f(1)").await.is_err());
    Ok(())
}

#[tokio::test]
async fn window_function_body_is_rejected() -> Result<()> {
    let ctx = context()?;
    let err = run(
        &ctx,
        "CREATE FUNCTION rn() RETURNS BIGINT RETURN row_number() OVER ()",
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("window functions are not supported"),
        "{err}"
    );
    Ok(())
}

#[tokio::test]
async fn sql_udaf_as_window_function_is_rejected() -> Result<()> {
    let ctx = context()?;
    run(
        &ctx,
        "CREATE FUNCTION my_sum(BIGINT) RETURNS BIGINT RETURN sum($1) + 0",
    )
    .await?;
    let err = run(&ctx, "SELECT my_sum(n) OVER () FROM t")
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("can't be used as a window function"),
        "{err}"
    );
    Ok(())
}

#[tokio::test]
async fn subquery_body_is_rejected() -> Result<()> {
    let ctx = context()?;
    let err = run(
        &ctx,
        "CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN (SELECT max(n) FROM t) + $1",
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("Subqueries"), "{err}");
    Ok(())
}

#[tokio::test]
async fn placeholder_out_of_range_is_rejected() -> Result<()> {
    let ctx = context()?;
    assert!(
        run(
            &ctx,
            "CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + $2"
        )
        .await
        .is_err()
    );
    Ok(())
}
