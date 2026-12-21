# sail-genomics

The five genomic interval operations (overlap, nearest, coverage, merge, subtract) on
[Sail](https://github.com/lakehq/sail) 0.7, driven from PySpark over Spark Connect. The
operations are computed by
[genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels), the
same Rust code [ballista-genomics](https://github.com/mkowalewski1282/ballista-genomics) runs
on Apache Ballista: the interval algorithms of the polars-bio library
([datafusion-bio-function-ranges](https://github.com/biodatageeks/datafusion-bio-functions)),
an index built once per query, the planning of an operation, and the row count and checksum of
a result. Sail and PySpark are used as released. The polars-bio library itself is only the
oracle of the tests.

## How it works

Sail has no API for native extensions, so the operations run where Sail runs user code: a
`mapInArrow` function. The function hands the task's Arrow batches, without a copy, to a native
module built on the kernels (`sail_genomics._native`, Rust with PyO3), which computes them with
the GIL released:

```
client (PySpark Connect)                      Sail server (one process, P task threads)
  chooses the indexed input (Parquet   ──►  spark.read.parquet(probe input) → mapInArrow(task)
  footers), gives the query an id           task: for batch in input: yield from Probe.feed(batch)
                                                ├─ index: per-process registry, built ONCE
                                                │   (the first task reads the indexed input
                                                │    from its files; the others wait)
                                                └─ IndexedProbeExec over the task's batches
                                                    → result batches / one row of result mode A
  receives: mode A - one row {rows, checksum} per task; rows - Arrow tables over Spark Connect;
  stream - the batches over Arrow Flight  ◄────── every task sends its result (do_put)
```

There is no grouping or exchange by chromosome: Sail splits the probe input (whole files) into P
parts, and every task computes its part against the whole index. Merge runs in two phases: P
tasks merge their parts, one task glues the partial results where they meet.

| Operation | Indexed input | Probe input (read by Sail) |
|---|---|---|
| overlap | the smaller one by the Parquet footers (`overlap_side="smaller"`), or df2 (`"right"`) | the other one |
| nearest, coverage, subtract | df2 | df1 |
| merge | - | df1 (two phases) |

The design, the copies on the data path and the limitations: [TECHNICAL.md](TECHNICAL.md).

Package layout (`src/sail_genomics/`):

| Module | Content |
|---|---|
| `query.py` | `build_query` (a lazy PySpark DataFrame), `merge_query`, `stream_tables`, `mode_a_totals` |
| `udf.py` | the task functions: `probe_partition`, `merge_partition` (run in the Sail server) |
| `_native` | the native module (`native/`): `Probe`, `MergePhase`, `output_schema`, `overlap_indexes_df1`, `index_builds`, `build_info` |
| `schema.py` | the operations and the columns of their results (`OUTPUT_COLUMNS`) |
| `session.py` | `local_session(parallelism)`: a local Sail server and a Spark Connect session |

The Sail server imports `sail_genomics` (the task functions are pickled by reference to
`sail_genomics.udf`), so it runs in the environment where the package is installed. Nothing on
that path loads the polars-bio library or polars.

## Usage

Linux x86_64, Python 3.12, [uv](https://docs.astral.sh/uv/) 0.12.x (CI uses 0.12.22) and Rust
(the version in `rust-toolchain.toml`, installed by rustup). Installing builds the native module
with maturin in release mode; the first build compiles DataFusion and takes about 30-40 minutes
on 4 cores (`CARGO_BUILD_JOBS=1` keeps a machine with little memory responsive):

```bash
uv sync --locked
```

A runnable example: two small Parquet tables, overlap and merge through a local Sail server with
two parallel tasks.

```python
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq
from sail_genomics import build_query, local_session, mode_a_totals

root = tempfile.mkdtemp()
pq.write_table(pa.table({"contig": ["chr1", "chr1", "chr1", "chr2"],
                         "pos_start": pa.array([100, 150, 400, 10], pa.int32()),
                         "pos_end": pa.array([200, 300, 500, 50], pa.int32())}), f"{root}/a.parquet")
pq.write_table(pa.table({"contig": ["chr1", "chr1", "chr2"],
                         "pos_start": pa.array([180, 450, 20], pa.int32()),
                         "pos_end": pa.array([260, 460, 30], pa.int32())}), f"{root}/b.parquet")

with local_session(parallelism=2) as spark:
    overlap = build_query(spark, "overlap", f"{root}/a.parquet", f"{root}/b.parquet")
    overlap.orderBy(*overlap.columns).show()
    merge = build_query(spark, "merge", f"{root}/a.parquet")
    merge.orderBy(*merge.columns).show()
    counted = build_query(spark, "overlap", f"{root}/a.parquet", f"{root}/b.parquet", result="checksum")
    print(mode_a_totals(counted.toArrow()))
```

Output (row order fixed by `orderBy`):

```
+-------+-------+-----+-------+-------+-----+
|chrom_1|start_1|end_1|chrom_2|start_2|end_2|
+-------+-------+-----+-------+-------+-----+
|   chr1|    100|  200|   chr1|    180|  260|
|   chr1|    150|  300|   chr1|    180|  260|
|   chr1|    400|  500|   chr1|    450|  460|
|   chr2|     10|   50|   chr2|     20|   30|
+-------+-------+-----+-------+-------+-----+

+-----+-----+---+-----------+
|chrom|start|end|n_intervals|
+-----+-----+---+-----------+
| chr1|  100|300|          2|
| chr1|  400|500|          1|
| chr2|   10| 50|          1|
+-----+-----+---+-----------+

(4, 1064339821378737677)
```

`build_query(spark, op, left, right=None, cols=("contig", "pos_start", "pos_end"), *,
result="rows", overlap_side="smaller", params=None, stream=None, parquet_dir=None)` returns a lazy DataFrame. `op` is one of
`overlap`, `nearest`, `coverage`, `merge`, `subtract` (`merge` takes one table, the others two);
the inputs are Parquet files or directories of them, 0-based half-open intervals.

- `result="rows"`: the result rows, columns of `schema.OUTPUT_COLUMNS` (`_1` is df1).
  `stream_tables(df)` receives them as Arrow tables while the tasks compute.
- `result="count"` or `"checksum"` (result mode A): the result stays in the tasks; every task
  returns one row `{rows, checksum}` and `mode_a_totals` adds them up (the checksum is
  row-order independent, the definition of genomics-interval-kernels; 0 in mode `count`).
- `result="stream"` with `stream=(url, token)` (`grpc://host:port` of an Arrow Flight receiver
  in the client and the run's u64 token): every task sends its result batches to the receiver
  while it computes, with the transport of genomics-interval-kernels (the one ballista-genomics
  uses: one `do_put` per task, HTTP/2 flow control, an end marker), and returns one row
  `{rows, checksum = 0}` with the rows it sent. The rows bypass Spark Connect, which in Sail 0.7.3
  delivers about 2 million rows per second without flow control (TECHNICAL.md).
- `result="parquet"` with `parquet_dir` (a directory every task can write to; made absolute on
  the client): every task writes its result to its own Parquet file
  `part-sail-genomics_<n>-0.parquet` there (the kernels' `ResultParquetExec`, the code
  ballista-genomics writes with: snappy, row groups of 1,048,576 rows, dictionary encoding) and
  returns one row `{rows, checksum = 0}`; merge writes one file, from its final task.
- `params`: `strict` (default true: 0-based half-open), nearest's `k` (1), `include_overlaps`
  (true), `compute_distance` (true), coverage's `coverage` (true), merge's `min_dist` (0, must
  not be negative).

`build_query` sets `spark.sql.execution.arrow.useLargeVarTypes=false` in the session (the module
plans on `string` chromosome columns).

To run against a separate Sail server with P parallel tasks, start it in this environment with
the variables of `session.sail_env(P)` and connect with
`SparkSession.builder.remote("sc://127.0.0.1:<port>")`:

```bash
SAIL_MODE=local-cluster SAIL_CLUSTER__WORKER_INITIAL_COUNT=2 SAIL_CLUSTER__WORKER_TASK_SLOTS=1 \
SAIL_CLUSTER__WORKER_MAX_IDLE_TIME_SECS=86400 SAIL_EXECUTION__DEFAULT_PARALLELISM=2 \
SAIL_EXECUTION__BATCH_SIZE=65536 \
uv run python -c "
from pysail.spark import SparkConnectServer
s = SparkConnectServer('127.0.0.1', 50051); s.start(background=True)
import time
while s.running: time.sleep(1)"
```

## Tests

```bash
uv sync --locked
uv run pytest
```

The tests start local Sail servers with 1, 2 and 4 parallel tasks and compare every operation in
every result mode with the polars-bio library called directly (the oracle, `tests/generic_oracle.py`):
on a small fixture Sail reads as one task, and on inputs it reads as four tasks
(`tests/test_split_oracle.py`, the seams of merge), including the edge cases (a chromosome on one side only, an empty side, touching intervals,
intervals meeting at the seams of merge). They also check the properties of the execution: one
index build per query, P tasks computing at the same time, no grouping by chromosome in the plan,
the errors that reach the client, and a data path without the polars-bio library or polars.

## License

Apache-2.0, see [LICENSE](LICENSE).
