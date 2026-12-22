"""Queries on the shared interval kernels: `mapInArrow` over the probe input.

The client builds the query; Sail runs it:

    spark.read.parquet(probe input).select(interval columns)   # Sail splits the files into P parts
        .mapInArrow(task function, result schema)               # one task per part

Every task pushes its batches through the native module (`sail_genomics.udf`), which runs the
kernels of genomics-interval-kernels over them with the index of the query built once in the
server process. There is no grouping or exchange by chromosome: a task computes its part of the
probe input against the whole index.

The probe input is the input that is not indexed: for overlap the larger one by the Parquet
footers (`overlap_side="smaller"`, the default) or df1 (`overlap_side="right"`, df2 indexed as
in polars-bio); for nearest, coverage and subtract df1 (df2 is indexed). The result columns are
those of the normalized schema (`sail_genomics.schema.OUTPUT_COLUMNS`); `_1` is always df1.

Result modes (`result`): `rows` - the result rows; `count` and `checksum` (result mode A) - one
row `{rows, checksum}` per task, the result stays in the tasks (`mode_a_totals` adds them up);
`stream` - every task sends its result batches over Arrow Flight to the client's receiver
(`stream=(url, token)`: `grpc://host:port` and the run's u64 token; the transport of
genomics-interval-kernels, as ballista-genomics) while it computes, and returns one row
`{rows, checksum = 0}` with the rows it sent. Mode stream bypasses Spark Connect for the result:
Sail 0.7.3 delivers a result through its driver at about 2 million rows per second and without
flow control (sail-genomics TECHNICAL.md); `parquet` - every task writes its result to its own
Parquet file in `parquet_dir` (the kernels' `ResultParquetExec`, as ballista-genomics) and
returns one row `{rows, checksum = 0}` with the rows it wrote.

Every query gets a fresh 128-bit identifier (`query_id`), the key of its index in the server
process."""

from __future__ import annotations

import os
import secrets

import pyarrow as pa

from sail_genomics.schema import DEFAULT_INPUT_COLUMNS, OUTPUT_COLUMNS, UNARY_OPS

#: Result modes of `build_query`.
RESULTS = ("rows", "count", "checksum", "stream", "parquet")
#: Indexed side of overlap.
OVERLAP_SIDES = ("smaller", "right")

#: Spark option of the string type in the batches of `mapInArrow`: `false` gives `string`
#: (Arrow `Utf8`), the type the module plans the kernels on.
LARGE_VAR_TYPES = "spark.sql.execution.arrow.useLargeVarTypes"

_MASK = (1 << 64) - 1
_DDL_TYPES = {pa.string(): "string", pa.int32(): "int", pa.int64(): "long"}


def ddl(schema: pa.Schema) -> str:
    """A Spark DDL schema for the Arrow schema of the task results."""
    try:
        return ", ".join(f"{field.name} {_DDL_TYPES[field.type]}" for field in schema)
    except KeyError as e:
        raise TypeError(f"no Spark type for the result column type {e.args[0]}") from None


def request(op: str, left, right=None, cols: tuple[str, str, str] = DEFAULT_INPUT_COLUMNS, *,
            result: str = "rows", overlap_side: str = "smaller", params: dict | None = None,
            stream: tuple[str, int] | None = None, parquet_dir: str | os.PathLike | None = None) -> dict:
    """The request of a query (native/src/request.rs), checked, with the probe input chosen
    (`probe`: for overlap by `overlap_side` and the Parquet footers, otherwise df1)."""
    if op not in OUTPUT_COLUMNS:
        raise ValueError(f"unknown operation {op!r}")
    if (op in UNARY_OPS) != (right is None):
        raise ValueError(f"{op} requires {'one table' if op in UNARY_OPS else 'two tables'}")
    if result not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}, got {result!r}")
    if overlap_side not in OVERLAP_SIDES:
        raise ValueError(f"overlap_side must be one of {OVERLAP_SIDES}, got {overlap_side!r}")
    if (result == "stream") != (stream is not None):
        raise ValueError("result='stream' requires stream=(url, token), and stream is given only with it")
    if (result == "parquet") != (parquet_dir is not None):
        raise ValueError("result='parquet' requires parquet_dir=<directory>, and parquet_dir is given only with it")
    if op == "merge" and (params or {}).get("min_dist", 0) < 0:
        raise ValueError(f"merge: min_dist must be >= 0, got {params['min_dist']}")
    req = {
        "op": op,
        "query_id": secrets.randbits(128),
        "left": {"name": "df1", "path": os.fspath(left)},
        "cols": list(cols),
        "params": dict(params or {}),
        "overlap_side": overlap_side,
        "result": result,
    }
    if stream is not None:
        url, token = stream
        req["stream"] = {"url": str(url), "token": int(token)}
    if parquet_dir is not None:
        # Absolute: the tasks run in the Sail server's working directory.
        req["parquet_dir"] = os.path.abspath(os.fspath(parquet_dir))
    if right is not None:
        req["right"] = {"name": "df2", "path": os.fspath(right)}
    req["probe"] = "df1"
    if op == "overlap":
        from sail_genomics import _native

        if _native.overlap_indexes_df1(req["left"]["path"], req["right"]["path"], overlap_side):
            req["probe"] = "df2"
    return req


def probe_path(req: dict) -> str:
    """The input the tasks read (the other one is indexed)."""
    return req["left" if req["probe"] == "df1" else "right"]["path"]


def build_query(spark, op: str, left, right=None, cols: tuple[str, str, str] = DEFAULT_INPUT_COLUMNS, *,
                result: str = "rows", overlap_side: str = "smaller", params: dict | None = None,
                stream: tuple[str, int] | None = None, parquet_dir: str | os.PathLike | None = None):
    """A query (a lazy DataFrame) of an operation on Parquet inputs (a file or a directory of
    files). Sets `spark.sql.execution.arrow.useLargeVarTypes=false` in the session.

    `params`: the operation's parameters (`strict`, nearest's `k`, `include_overlaps`,
    `compute_distance`, coverage's `coverage`, merge's `min_dist`); left out - the values of the
    benchmark scenarios (strict 0-based intervals, k = 1 with overlaps and distances).

    The query identifier is fixed here: executing the same DataFrame again, with no other query
    in between, uses the index the server built for its first execution (input files rewritten
    in between are not read again). Build a new query for every run."""
    from sail_genomics import _native

    if op == "merge":
        if right is not None:
            raise ValueError("merge requires one table")
        return merge_query(spark, left, cols, result=result, params=params, stream=stream, parquet_dir=parquet_dir)
    req = request(op, left, right, cols, result=result, overlap_side=overlap_side, params=params, stream=stream,
                  parquet_dir=parquet_dir)
    schema = ddl(_native.output_schema(req))
    spark.conf.set(LARGE_VAR_TYPES, "false")

    def task(batches):
        from sail_genomics.udf import probe_partition

        yield from probe_partition(batches, req)

    return spark.read.parquet(probe_path(req)).select(*cols).mapInArrow(task, schema)


def merge_query(spark, left, cols: tuple[str, str, str] = DEFAULT_INPUT_COLUMNS, *, result: str = "rows",
                params: dict | None = None, wrap=None, stream: tuple[str, int] | None = None,
                parquet_dir: str | os.PathLike | None = None):
    """Merge in two phases (`build_query(spark, "merge", ...)`):

        read.parquet(left).select(cols)
            .mapInArrow(partial)   # P tasks: each merges its part of the input
            .coalesce(1)           # the partial results to one task (phase 1 stays P tasks)
            .mapInArrow(final)     # sorts them, glues the intervals meeting at the seams

    The sort is in the final task (`MergePhase`), not a `sortWithinPartitions` before it: Sail
    drops a sort placed under `mapInArrow`. `wrap(phase, task)`, when given, replaces the task
    function of a phase (`"partial"` or `"final"`) - for diagnostics."""
    from sail_genomics import _native

    req = request("merge", left, None, cols, result=result, params=params, stream=stream, parquet_dir=parquet_dir)
    receiver = req.get("stream")
    min_dist = int(req["params"].get("min_dist", 0))
    strict = bool(req["params"].get("strict", True))
    c, s, e = cols
    partial_schema = f"{c} string, {s} long, {e} long, n_intervals long"
    final_schema = ddl(_native.output_schema(req))
    spark.conf.set(LARGE_VAR_TYPES, "false")

    def partial(batches):
        from sail_genomics.udf import merge_partition

        yield from merge_partition(batches, "partial", list(cols), min_dist, strict, "rows")

    def final(batches):
        from sail_genomics.udf import merge_partition

        yield from merge_partition(batches, "final", list(cols), min_dist, strict, result, receiver,
                                   req.get("parquet_dir"))

    if wrap is not None:
        partial, final = wrap("partial", partial), wrap("final", final)
    return (
        spark.read.parquet(probe_path(req)).select(*cols)
        .mapInArrow(partial, partial_schema)
        .coalesce(1)
        .mapInArrow(final, final_schema)
    )


def stream_tables(df):
    """The result of a query as Arrow tables, received while the tasks compute (Spark Connect's
    `to_table_as_iterator`, which `toLocalIterator` uses, without converting to rows). Use with
    `result="rows"`: the tables come in the order the tasks produce them."""
    client = df.sparkSession.client
    for item in client.to_table_as_iterator(df._plan.to_proto(client), df._plan.observations):
        if isinstance(item, pa.Table):
            yield item


def mode_a_totals(table: pa.Table) -> tuple[int, int]:
    """The rows and the checksum of a result mode A query: the tasks' rows added up, their
    checksums (u64 carried as i64) added modulo 2^64."""
    rows = sum(table.column("rows").to_pylist())
    checksum = 0
    for value in table.column("checksum").to_pylist():
        checksum = (checksum + (value & _MASK)) & _MASK
    return rows, checksum
