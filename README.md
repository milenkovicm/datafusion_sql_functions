# datafusion_sql_functions [![Basic Flow](https://github.com/milenkovicm/datafusion_sql_functions/actions/workflows/basic.yml/badge.svg)](https://github.com/milenkovicm/datafusion_sql_functions/actions/workflows/basic.yml)

Spark-style SQL user-defined functions for [Apache DataFusion](https://datafusion.apache.org/).

> [!WARNING]
> This is a vibe-coded solution built as a proof of concept. It has not been fully reviewed, so use it with caution.

You define functions in SQL, with a SQL expression as the body:

```sql
CREATE FUNCTION assign_color(BIGINT, BIGINT)
  RETURNS VARCHAR
  RETURN CASE WHEN $1 < $2 THEN 'RED' ELSE 'BLUE' END;

SELECT id, assign_color(id, 4) AS color FROM t;
```

A SQL function works like a macro. During planning, every call is replaced by
the function body with the arguments substituted in. Nothing extra runs at
execution time, and the optimizer sees the expanded expression, so filter
pushdown, constant folding and the other rewrites still apply.

Scalar and aggregate functions are supported. An aggregate body can be any
expression over aggregates, such as `sum($1) / count($1)`.

## Getting started

```rust
use datafusion::prelude::SessionContext;
use datafusion_sql_functions::SqlUdfExtension;

#[tokio::main]
async fn main() -> datafusion::common::Result<()> {
    let ctx = SessionContext::new_with_sql_udf_support();

    ctx.sql("CREATE FUNCTION our_sub(a BIGINT, b BIGINT) RETURNS BIGINT RETURN $a - $b")
        .await?;

    ctx.sql("SELECT our_sub(21, 12) AS result").await?.show().await?;
    Ok(())
}
```

```text
+--------+
| result |
+--------+
| 9      |
+--------+
```

There are three ways to turn the feature on:

| API | Use when |
| --- | --- |
| `SessionContext::new_with_sql_udf_support()` | You want a new context with default features. |
| `ctx.enable_sql_udf()` | You already have a `SessionContext`. Call it once per context. |
| `with_sql_udf_support(builder)` | You build a `SessionStateBuilder` yourself, for example for Ballista. |

All three register two things: the `SqlFunctionFactory`, which handles
`CREATE FUNCTION`, and the `ExpandSqlUdafRule` analyzer rule, which expands
aggregate functions.

## Syntax

```sql
CREATE [OR REPLACE] [TEMPORARY] FUNCTION name ( [ [arg_name] type [DEFAULT expr] ] [, ...] )
  [RETURNS type]
  [LANGUAGE SQL]
  [IMMUTABLE | STABLE | VOLATILE]
  RETURN expression

DROP FUNCTION [IF EXISTS] name
```

- **Arguments** are referenced by position (`$1`, `$2`, ...) or by name with a
  `$` prefix (`$a`). A bare name such as `a` does not work: DataFusion's SQL
  planner treats it as a column and fails with `No field named a`. All
  arguments must be either named or unnamed, not a mix.
- **`RETURNS`** is optional. Without it, the return type is the type of the
  body. With it, the body is cast to the declared type.
- **`LANGUAGE`** may be omitted. If given, it must be `SQL`.
- **Volatility** is taken from the statement if given. Otherwise it is the most
  volatile function used in the body.
- **`OR REPLACE`** is required to redefine an existing function. Without it,
  `CREATE FUNCTION` fails with `already exists`.
- **`TEMPORARY`** is accepted but changes nothing. All functions live as long
  as the session.

## Examples

### Scalar functions

Default arguments let callers leave out trailing arguments:

```sql
CREATE FUNCTION add_some(x BIGINT, y BIGINT DEFAULT 100) RETURNS BIGINT RETURN $x + $y;

SELECT add_some(1) AS a, add_some(1, 2) AS b;
-- a = 101, b = 3
```

Without `RETURNS`, the return type comes from the body:

```sql
CREATE FUNCTION half(x DOUBLE) RETURN $x / 2;   -- returns DOUBLE
```

Functions can call other SQL functions:

```sql
CREATE FUNCTION inc(x BIGINT) RETURNS BIGINT RETURN $x + 1;
CREATE FUNCTION inc2(x BIGINT) RETURNS BIGINT RETURN inc(inc($x));

SELECT inc2(40);   -- 42
```

A function can be used anywhere an expression can, including projections,
filters and `ORDER BY`. Arguments are converted to the declared types, so an
`INT` column can be passed to a `BIGINT` argument.

### Aggregate functions

A function whose body contains an aggregate is an aggregate function:

```sql
CREATE FUNCTION my_avg(DOUBLE) RETURNS DOUBLE RETURN sum($1) / count($1);
CREATE FUNCTION spread(BIGINT) RETURNS BIGINT RETURN max($1) - min($1);

SELECT g, my_avg(x) AS a, max(x) AS m
FROM t
GROUP BY g
HAVING my_avg(x) > 1.5
ORDER BY my_avg(x) DESC;

-- FILTER is applied to every aggregate in the body
SELECT spread(n) AS s, spread(n) FILTER (WHERE id > 2) AS f FROM t;
```

Aggregate functions can call scalar SQL functions and other aggregate SQL
functions:

```sql
CREATE FUNCTION inc_avg(DOUBLE) RETURNS DOUBLE RETURN inc(my_avg($1));
```

### Replacing and dropping

```sql
CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 1;
CREATE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 2;            -- error: already exists
CREATE OR REPLACE FUNCTION f(BIGINT) RETURNS BIGINT RETURN $1 + 2; -- ok
DROP FUNCTION f;
```

## Design

### Overview

```text
 CREATE FUNCTION ...                         SELECT f(x) ...
        │                                          │
        ▼                                          ▼
 DataFusion SQL planner                     DataFusion SQL planner
 body → Expr with typed $1..$n              resolves f to the stand-in UDF/UDAF
        │                                          │
        ▼                                          ▼
 SqlFunctionFactory                         Analyzer
 - checks the statement                     - TypeCoercion: args cast to declared types
 - resolves the body's types                - ExpandSqlUdafRule: aggregate calls expanded
 - registers a stand-in UDF/UDAF                   │
                                                   ▼
                                            Optimizer
                                            - SimplifyExpressions: scalar calls expanded
                                                   │
                                                   ▼
                                            Physical plan (no SQL function calls left)
```

### Defining a function

DataFusion already parses and plans `CREATE FUNCTION`. It turns the body
into an `Expr` in which arguments are `Expr::Placeholder` values (`$1`, `$2`,
...) that carry their declared types. It also rewrites `$name` to the
matching position and checks that every placeholder refers to a declared
argument. The resulting `CreateFunction` statement is passed to the
`FunctionFactory` registered on the session.

`SqlFunctionFactory` ([src/factory.rs](src/factory.rs)) then:

1. Rejects languages other than SQL, a missing body, and subqueries in the
   body.
2. Decides the kind of function by walking the body. If it contains an
   aggregate, the function is an aggregate function. If it contains a window
   function, it is rejected.
3. Resolves the body's types. Because placeholders carry their types, this
   needs no input table. Defaults get the same treatment and are cast to their
   argument's type.
4. Determines the return type (declared or inferred), and casts the body if
   the two differ.
5. Checks `OR REPLACE`, then returns a stand-in `ScalarUDF` or `AggregateUDF`.
   DataFusion registers it in the session.

The stand-in ([src/definition.rs](src/definition.rs)) has the function's name,
argument types, return type and volatility, so the SQL planner can resolve
calls and type-check them. It carries the body but never runs: calling it at
execution time is an internal error. Arguments with defaults produce a
signature that accepts every count from the required arguments up to all of
them.

### Expanding scalar calls

`ScalarFunctionWrapper::simplify` returns the body with each placeholder
replaced by the matching call argument. Missing trailing arguments are filled
in from their defaults. DataFusion's `SimplifyExpressions` optimizer rule calls
`simplify` on every function call, and runs again until nothing changes, so
SQL functions that call other SQL functions are expanded all the way down.

Before and after, for the `assign_color` example:

```text
Projection: t.id, assign_color(t.id, Int64(4)) AS c
  Filter: assign_color(t.id, Int64(4)) = Utf8("RED")
    TableScan: t
```

```text
Projection: t.id, CAST(CASE WHEN t.id < Int64(4) THEN Utf8("RED") ELSE Utf8("BLUE") END AS Utf8View) AS c
  Filter: CASE WHEN t.id < Int64(4) THEN Boolean(true) ELSE Boolean(false) END
    TableScan: t projection=[id]
```

Once expanded, the simplifier also folded `CASE ... END = 'RED'` in the filter
into a boolean `CASE`.

### Expanding aggregate calls

Aggregates are harder. An `Aggregate` plan node may only hold aggregate calls,
so replacing `my_avg(x)` with `sum(x) / count(x)` in place would produce a plan
that can't be executed. `AggregateUDF::simplify` can only swap one aggregate
call for another, so it can't help either.

`ExpandSqlUdafRule` ([src/analyzer.rs](src/analyzer.rs)) rewrites the plan
instead. For each `Aggregate` node that calls a SQL aggregate function, it:

1. Expands each call into its body. A `FILTER (WHERE ...)` on the call is
   added to every aggregate inside the body. Calls to other SQL aggregate
   functions are expanded too, up to a depth of 64, which catches recursive
   definitions.
2. Builds a new `Aggregate` that computes the aggregates found in the
   expanded bodies, plus any other aggregates the query already had. Repeated
   aggregates are computed once.
3. Adds a `Projection` above it that computes each body from the new
   aggregate columns. The projection reproduces the original node's output
   column for column, with the same names, so the `HAVING`, `ORDER BY` and
   `SELECT` parts above it need no change.

```text
Aggregate: groupBy=[[t.g]], aggr=[[my_avg(t.x)]]
```

becomes

```text
Projection: t.g, sum(t.x) / CAST(count(t.x) AS Float64) AS my_avg(t.x)
  Aggregate: groupBy=[[t.g]], aggr=[[sum(t.x), count(t.x)]]
```

The full optimized plan for the `HAVING` / `ORDER BY` example in this README:

```text
Sort: a ASC NULLS LAST
  Projection: t.g, sum(t.x) / CAST(count(t.x) AS Float64) AS a
    Filter: sum(t.x) / CAST(count(t.x) AS Float64) > Float64(1)
      Aggregate: groupBy=[[t.g]], aggr=[[sum(t.x), count(t.x)]]
        TableScan: t projection=[g, x]
```

The rule is an analyzer rule rather than an optimizer rule because it changes
the plan's structure, and because it must run after `TypeCoercion`. Rules
added with `with_analyzer_rule` or `add_analyzer_rule` are placed after
DataFusion's default analyzer rules, which include `TypeCoercion`.

### Types

The body's types are resolved once, when the function is created. At call
time, DataFusion converts the arguments to the declared argument types. So
after substitution, every part of the body already has the types it was
checked with. The final cast to the return type means the expanded expression
has the same type as the function call it replaces, which keeps the plan
schema stable.

## Limitations

- Named arguments need a `$` prefix (`$a`). See [Syntax](#syntax).
- Not supported:
  - window functions in the body, and using a SQL aggregate function with `OVER (...)`;
  - subqueries in the body;
  - `DISTINCT` or `ORDER BY` inside a call to a SQL aggregate function;
  - table functions (`RETURNS TABLE`, `RETURN SELECT ...`). DataFusion's SQL
    planner rejects these before the factory sees them.
- `VARCHAR` maps to `Utf8View`, DataFusion default string type, so
  `RETURNS VARCHAR` returns `Utf8View`.
- Replacing a scalar function with an aggregate one of the same name (or the
  other way round) leaves both registered. The factory only has read access to
  the session state, so it can't remove the old one. Run `DROP FUNCTION` first.
- Functions are not persisted. They live in the session that created them.

## Development

```sh
cargo test                                  # unit, integration and doc tests
cargo clippy --all-targets -- -D warnings
cargo run --example plan                    # prints the expanded aggregate plan
```

The integration tests in [tests/sql_udf.rs](tests/sql_udf.rs) cover the
examples in this README and the error cases.
