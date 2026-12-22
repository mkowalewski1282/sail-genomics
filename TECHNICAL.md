# sail-genomics - technical description

How the operations of [genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels)
run inside Sail 0.7.3 (pysail 0.7.3, PySpark 4.2, DataFusion 55.2): the architecture, a task
step by step, where data is copied, the limitations, and the build. Names are those of this
repository (`src/sail_genomics/`, `native/src/`) and of the kernels at the commit pinned in
`native/Cargo.toml`.

## Architecture

```
client (PySpark Connect)                      Sail server (one process, P task threads)
  chooses the indexed input (Parquet   ──►  spark.read.parquet(probe input) → mapInArrow(task)
  footers), gives the query an id           task: for batch in input: yield from Probe.feed(batch)
                                                ├─ index: per-process registry, built ONCE
                                                │   (the first task reads the indexed input
                                                │    from its files; the others wait)
                                                └─ IndexedProbeExec over the task's batches
                                                    → result batches / one row of result mode A
  receives: mode A - P rows {rows, checksum}; rows - Arrow tables over Spark Connect;
  stream - the batches over Arrow Flight  ◄────── every task: ResultStreamExec → do_put
           (receiver in the client process), and P rows {rows, checksum = 0} over Spark Connect
```

The client (`query.build_query`) builds `spark.read.parquet(probe input).select(cols)
.mapInArrow(task, schema)`; the physical plan Sail runs is the Parquet scan with the task
function above it and nothing between:

```
ProjectionExec
  MapPartitionsExec
    DataSourceExec: file_groups={P groups}, file_type=parquet
```

Sail splits the probe input into P groups of whole files (by bytes) and runs one task per group;
in `local-cluster` mode the tasks are threads of the server process (P workers with one task slot
each, `session.sail_env`). The task function (`udf.probe_partition`) runs in the server's
embedded Python and passes the task's batches to the native module.

The native module (`native/`, a `cdylib` built with maturin, PyO3 0.29) depends on the kernels by
git `rev`. It plans the task with the kernels' `plan_operation` - the planning ballista-genomics
uses - and drives the plan itself (see "A task").

### Who does what

| Part | Where | What |
|---|---|---|
| choice of the indexed input | client, `query.request` → `_native.overlap_indexes_df1` | overlap: the input with fewer rows by the Parquet footers (`overlap_side="smaller"`), or always df2 (`"right"`); the other operations index df2 |
| query id | client, `query.request` | `secrets.randbits(128)`: the key of the query's index in the server's registry |
| split of the probe input | Sail | P groups of whole files, one task per group |
| plan of a task | module, `Task::plan` | the kernels' `plan_operation` over a `FeedExec` leaf; in mode A the kernels' `ResultSinkExec` on top |
| index | module → kernels, `IndexedProbeExec` | built by the first task of the query in the process, shared by the others (`index_registry.rs`) |
| result | Sail → client | rows: the result batches over Spark Connect; mode A: one row per task |

## A task

A task is a Python generator Sail drives: it takes the task's batches from an iterator and
yields result batches. A DataFusion plan pulls its input. The module joins the two with a leaf
that is pushed (`native/src/feed.rs`):

- `FeedExec` is a one-partition leaf whose stream reads from a channel of capacity 1; it signals
  (`Notify`) every time the kernel takes a batch.
- `Probe(request, probe_schema)` plans the task and executes the plan's one partition over that
  leaf (`Task::plan`, `Task::start`).
- `Probe.feed(batch)` puts the batch into the channel and polls the plan's output stream on the
  calling thread - the Sail task thread, with the GIL released (`py.detach`) - until the kernel
  has taken the batch; then it collects what the plan emits without waiting for the next batch,
  and returns it. A batch is never left in the channel between calls, so the next `feed` always
  finds room.
- `Probe.finish()` closes the channel and drains the plan to its end (in mode A this is where the
  task's row comes out).

The futures run with `RUNTIME.block_on` on the calling thread: the kernel computes on the Sail
task's thread, as a Ballista task computes in its executor's slot. Sail's task threads have no
tokio context of their own, so `block_on` is allowed there. The runtime's single worker thread
runs only what DataFusion spawns: the probe plans spawn nothing; the `SortExec` of merge's final
task may sort its runs there (it buffers them in spawned tasks; there is one final task). Its
blocking pool does the file reads of the index build. The P tasks compute at the same time (a
test times the `feed` calls of four tasks on four threads and finds them overlapping).

Sail's batches have 65,536 rows (`SAIL_EXECUTION__BATCH_SIZE`); `feed` pushes them through the
plan in slices of 8,192 rows (`KERNEL_BATCH_ROWS`, DataFusion's default batch size and the one
ballista-genomics runs the kernels with; a slice is a view of the batch, no copy). The kernels
produce the result of an input batch at once, so the slice bounds the memory of a task: with a
large result per probe row (overlap of ex-rna with ex-anno has about 31) a whole Sail batch gave
every task about 2 million result rows at a time, and in mode `checksum` the codes of all of them
(measured at P = 8, a server with 8 tasks: an overlap query added about 2 GB to the server's
memory in mode `checksum` and 0.65 GB in mode `count`; with the slices 0.35-0.5 GB and 0.1-0.2 GB,
in the same time). A `feed` returns the result batches of all slices of its Sail batch; in
mode A they are counted and dropped inside the plan.

### Planning a task on Sail's schema

The kernels plan an operation on tables registered in a bio session (`session.rs`). In a task
the indexed table is read from its files, and the probe table is registered as an empty
`MemTable` with exactly the schema of the batches Sail sends; the kernel templates and the result
schema are therefore planned on what the task receives. Sail's schema: the interval columns the
client selected, chromosome as `string` (`Utf8`, with
`spark.sql.execution.arrow.useLargeVarTypes=false`, which `build_query` sets; `large_string`
gives an error naming the option), coordinates in the files' type, all nullable. The indexed side
is read with view types off (`Utf8`), as Sail sends strings, so both inputs of a kernel have the
same types. A task that gets no batches plans on the probe table's interval columns read from its
files.

The kernels choose the indexed side of overlap again from the same footers; a task whose choice
differs from the client's (the files changed in between) fails instead of computing with the
roles swapped. Every batch is checked against the planned schema.

### The index

Index mode `local` of the kernels: the first task of a query in the process builds the index
from the indexed input (one partition, on that task's thread) and the other tasks wait for it
in the per-process registry (`index_registry.rs`, a `tokio::sync::OnceCell` per index); all tasks
then share it. All tasks of a local Sail server are threads of one process, so this is exactly
one build per query (`_native.index_builds()` counts them; a test checks one build per query and
two for two queries). The registry holds the indexes of the current query only: the next query
drops them, and the memory of the server does not grow from query to query.

If the build fails, the waiting tasks try the build in turn and fail the same way; none hangs.
Sail retries failed tasks (three attempts were observed); attempts still running when the query
has failed are stopped by Sail.

Executing the same DataFrame again, with no other query in between, uses the index of its first
execution (the query id is fixed when the query is built).

### Merge

Two phases (`query.merge_query`, `MergePhase`):

```
spark.read.parquet(df1).select(cols)
    .mapInArrow(partial)   # P tasks: PartialMergeExec over the task's batches
    .coalesce(1)           # the partial results to one task, without a shuffle
    .mapInArrow(final)     # SortExec → FinalMergeExec: glue at the seams, add up n_intervals
```

`FinalMergeExec` needs its input sorted by chromosome, start and end. Sail 0.7.3 drops a sort
placed under `mapInArrow` (`sortWithinPartitions`, `orderBy`, after `coalesce(1)` or
`repartition(1)` alike: its `MapPartitionsExec` neither requires nor keeps an order, and
DataFusion's optimizer removes the sort), so the final task sorts its input itself, with
DataFusion's `SortExec` - the operator Sail's sort would have been. `coalesce(1)` keeps the first
phase at P tasks. The batches reach the final task with nullable fields; they are relabelled with
the kernels' `merge_schema` (non-nullable, the same arrays; a null is an error).

### Result modes

| `result` | A task returns | The client |
|---|---|---|
| `rows` | the result batches, columns renamed to the normalized schema (`normalized_columns`) | `toArrow()`, or `stream_tables(df)`: Arrow tables while the tasks compute |
| `count`, `checksum` (mode A) | one row `{rows, checksum}` (the kernels' `ResultSinkExec`); merge: one row, from its final task | `mode_a_totals`: rows added up, checksums added modulo 2^64 |
| `parquet` (`parquet_dir=<directory>`) | writes its result to its own file `<directory>/part-sail-genomics_<n>-0.parquet` (the kernels' `ResultParquetExec`), closes it, then one row `{rows, checksum = 0}`; merge: from its final task | `mode_a_totals` gives the rows the tasks wrote; the files hold the result in the normalized schema |
| `stream` (`stream=(url, token)`) | sends its result batches over Arrow Flight to the client's receiver while it computes (the kernels' `ResultStreamExec`, feature `flight`), then one row `{rows, checksum = 0}` with the rows it sent; merge: from its final task | a Flight receiver (`do_put`) counts or checksums the batches; `mode_a_totals` gives the rows the tasks report, which must equal the rows received |

Spark has no unsigned type: the u64 checksum travels bit for bit as an `Int64` and is read back as
u64 by the client; in mode `count` it is 0. In mode `rows` the result batches are coalesced to
tables of 65,536 rows (`RESULT_BATCH_ROWS`, Sail's batch size; a batch of at least half of it
passes as it is): Sail does not coalesce the batches of a map function, and every table costs
Spark Connect a message. A test receives a result of more than 100,000 rows as tables with a
median of at least 8,192 rows.

**Mode `stream`.** The transport is the one ballista-genomics uses, from genomics-interval-kernels
(`flight_stream`, `result_stream`, feature `flight`): one `do_put` per task, Arrow IPC without
compression, a channel of 2 batches and HTTP/2 flow control, so a task waits when the receiver
does not keep up and the result is never held whole; a complete stream ends with the end marker
(`app_metadata`). The batches are those the plan emits (slices of `KERNEL_BATCH_ROWS`, columns
renamed to the normalized schema), not coalesced to 65,536 rows - as Ballista sends them, so both
engines put the same batches on the wire. The id of a stream is the task's `TaskContext` task id
`sail-genomics/<n>` (`n` counts the tasks of the server process) and the partition (always 0): a
task that Sail retried would send a second stream, and the received rows would exceed the rows the
tasks report - the client then fails the run instead of counting rows twice. The module's tokio
runtime has as many worker threads as the server has CPUs (`available_parallelism`, which follows
`taskset`): hyper polls the body of a `do_put` (the IPC encoder) and writes the HTTP/2 frames in
tasks it spawns on the runtime, so with one thread the P streams would be encoded one after
another. Sail itself carries only the P summary rows.

**Mode `parquet`.** The node is the one ballista-genomics puts at the top of its last stage, from
genomics-interval-kernels (`result_parquet`): the batches the plan emits are renamed to the
normalized schema (no copy) and encoded by the Parquet writer of arrow-rs on the task's thread,
the file is written through `tokio::fs` (off the threads that compute) and closed before the task
returns its summary row, so the end of the Spark Connect action is the moment every file is
complete. The file name carries the task id (`sail-genomics/<n>` -> `sail-genomics_<n>`); an
existing file is an error, never overwritten. Nothing of the result passes through Sail's driver.

The worker threads have a memory cost in every result mode, not only in mode `stream`: work that
DataFusion spawns on the runtime (the reads of the index build, the sort of merge's final task)
now runs on up to P threads, with an allocator arena each. The A/B gate of 2026-12-06 (P = 4,
the binaries before and after the change) measured the same times and a higher peak RSS of the
server and the runner for coverage 7-8 (1502 -> 1711 MiB, +14%; the other scenarios within
10%). The cost is
accepted: one runtime for both kinds of task keeps the module simple, and mode `stream` needs
the threads.

## Copy audit

Where the data of a query is copied, from the files to the client. "No copy" means the same
buffers are handed on. "Verified" marks what this repository checks; the steps inside Sail are
described from Sail's documented behaviour and were not measured here.

| Step | Copy | Why | Verified |
|---|---|---|---|
| Parquet files → Sail batches | decoding | reading the files | - |
| Sail batches → the task function (Python) | Sail converts view strings (`Utf8View`) to `string` - a copy of the chromosome column; the other columns are handed to Python through Arrow's C interface | Sail converts view types before map functions (pysail's own tests); this cannot be avoided without changing Sail | not measured here |
| task function → module (`PyArrowType<RecordBatch>`) | no copy | Arrow C Data Interface import | yes: the first buffer addresses are the same in pyarrow and in the module |
| module → kernel (`FeedExec`) | no copy | the batch moves through the channel in slices of 8,192 rows (views of the batch) | by construction |
| schema check, relabelling of merge's final input | no copy | fields compared; a new schema over the same arrays | by construction |
| index build | a copy of the indexed input into the index (COITrees and the indexed batch) | inherent: once per query, in the first task | - |
| inside the kernels | as in ballista-genomics (its TECHNICAL.md, copy audit, the `kernels/` rows): e.g. overlap evaluates the interval bounds and hashes the keys of every probe batch, nearest copies the probe starts and ends per batch, mode `checksum` computes per-row codes | the same kernels | - |
| kernel → result batches | new arrays for the columns of the result, except coverage, which returns the probe columns as they are with a new coverage column | the result columns are new data (rows taken from both inputs) | - |
| renaming to the normalized schema | no copy | a new schema over the same arrays (`RenamedColumns`) | by construction |
| mode `rows`: coalescing to 65,536-row tables | a copy of the result batches smaller than 32,768 rows; larger ones pass | fewer, larger tables to Spark Connect | - |
| merge: phase 1 | the kernel collects and sorts each chromosome of the task's part; its partial results are new data | inherent to the kernel | - |
| merge: `coalesce(1)` | the partial results move from the P tasks to the final task: a stage boundary of Sail, whose transfer mechanism is not examined here | inherent to the two phases | not measured here |
| merge: sort in the final task | a copy of the partial results | inherent to the algorithm (the seams are found in sorted order) | - |
| module → task function → Sail | no copy into Python; the result types are exactly the declared schema, so Sail has nothing to cast (it casts only a mismatching type) | Arrow C Data Interface export | the types: yes (tests compare the output schema with the DDL); Sail's import: not measured here |
| Sail tasks → driver → client | serialization | Sail moves the results to the driver, Spark Connect sends them as Arrow IPC over gRPC | - |
| mode `stream`: task → client | the Arrow IPC encoding of every batch and its HTTP/2 framing (the kernels' Flight transport, as in ballista-genomics; its copies: ballista-genomics TECHNICAL.md) | the result leaves the server process | - |
| mode `parquet`: task → file | the Parquet encoding of every value (dictionary indices, plain values, snappy) into the pages of the open row group - the format change Parquet needs; when a row group is complete (1,048,576 rows) its pages are copied into the writer's buffer (about twice one encoded row group for a moment), `tokio::fs::File` copies that buffer in chunks of up to 2 MiB to a blocking thread, and `write(2)` copies them into the page cache, until the kernel writes them to the disk (the kernels' `ResultParquetExec`, as in ballista-genomics) | the result goes to files, not to the client | - |
| mode A | one row per task | the result stays in the tasks | - |

## Limitations

- **No extension API in Sail 0.7.3.** Sail cannot run native operators of other crates
  (discussion lakehq/sail #2001): the operations run as Python functions that call the native
  module. The only Python on the data path is the task generator itself.
- **One process locally.** In `local-cluster` mode Sail is one process, so the index is built
  once per query. On Kubernetes (workers in separate pods) the index would have to be built in
  every pod, or written to a file and shared as in ballista-genomics (the lock code is in the
  kernels, but it is not connected or tested here) - this needs separate work.
- **Parts of the input.** Sail splits the probe input into groups of whole files by bytes: the
  parts are equal only when P divides the number of (equally sized) files; small files are read
  by fewer tasks than P. On the nine databio-8p datasets (8 equal files each) Sail made P equal
  parts at P = 1, 2, 4, 8, except the two smallest: fBrain-DS14718 (dataset 1, 1.7 MB) is read
  by 2 tasks at P = 4 and 8, exons (dataset 2, 3.8 MB) by 4 tasks at P = 8 (probe of
  2026-12-03, Sail 0.7.3).
- **Merge sorts in the final task** (Sail drops the sort before it): a full sort of the partial
  results instead of the k-way merge of sorted parts Ballista does.
- **Planning in every task.** Every task creates a bio session, lists the indexed input, reads its
  footers and plans the operation's template - a cost Ballista pays once, on the scheduler.
- **Sail's own delivery is Spark Connect.** A query contains a Python function built by the
  PySpark client, so there is no Rust client for it. Mode `stream` bypasses Spark Connect for the
  rows (the tasks send them over Arrow Flight, "A task" above); Sail itself still carries the
  query and the summary rows.
- **No backpressure in the stream.** Sail 0.7.3 takes the output of a map function as fast as
  the tasks produce it, whether or not the Spark Connect client has received it: the server holds
  every row produced and not yet delivered. Spark Connect delivered about 2.5 M rows/s to a
  Python client (P = 4), while the tasks produce tens of millions of rows per second, so in mode
  `rows` the server's memory grows with the size of the result - by 180-800 MB/s at P = 1-8 on
  overlap of ex-anno with ex-rna (307 M rows), also with a plain map function without this module
  (probe of 2026-12-03). Results of that size do not fit in a few GB; result mode A is not
  affected (one row per task). This is a limit of Sail 0.7.3, not of this module: Arrow is used
  along the whole path already; the knobs `SAIL_EXECUTION__BATCH_SIZE`,
  `spark.sql.execution.arrow.maxRecordsPerBatch`, `spark.connect.grpc.arrow.maxBatchSize` and
  larger result tables did not change the rate (profiling of 2026-12-03/05: the driver spends
  about 9 s of CPU pushing 9.9 M rows; the PySpark client is not the bottleneck). Without a
  fork of Sail the only way around it is not to send the rows through Sail: mode `stream`.
- `spark.sql.execution.arrow.useLargeVarTypes` must stay `false` (`build_query` sets it).

## Differences from ballista-genomics

Both engines run the same kernels from the same commit; what differs around them:

| | sail-genomics | ballista-genomics |
|---|---|---|
| batch size of the kernels | 8,192 rows (slices of Sail's 65,536-row batches; the module's session) | 8,192 rows (DataFusion's default) |
| result tables in mode `rows` / stream | coalesced to 65,536 rows | the kernels' batches as they come |
| chromosome strings | `Utf8` (Sail converts view types before map functions) | `Utf8View` (DataFusion's default) |
| parts of the probe input | Sail's split of whole files by bytes (see "Limitations") | P equal row ranges |
| P = 1 | one task | two partitions on one executor (the binaries need at least two) |
| index | built in memory by the first task of the query | built once into a file and mapped by every executor (index mode `shared`) |
| merge, phase 2 | a full sort of the partial results in the final task | a k-way merge of the sorted parts (`SortPreservingMergeExec`) |
| threads of the work DataFusion spawns | the module's runtime: one worker thread per CPU of the server (so the final task of merge may sort on up to P CPUs; the A/B gate of 2026-12-06 saw no change at P = 4) | the executor's own runtime, one CPU per executor |
| index build time | not reported (no log subscriber in the Sail process) | `index_build_ms` in the executor log |
| planning | in every task | once, on the scheduler |

## Build

- `pyproject.toml` builds the package with maturin (`[tool.maturin]`: `native/Cargo.toml`,
  module `sail_genomics._native`, profile `release` also for the editable install, feature
  `pyo3/extension-module`); `uv sync` builds it, and `tool.uv.cache-keys` rebuild it when the
  Rust sources, `Cargo.toml`, `Cargo.lock`, `build.rs`, `.cargo/config.toml` or
  `rust-toolchain.toml` change. The first build compiles DataFusion (about 30-40 minutes on 4
  cores); later builds compile only PyO3, arrow-pyarrow and the module (under a minute).
- The module depends on `arrow-pyarrow` directly, not on the `pyarrow` feature of `arrow`: with
  the feature `arrow` - and with it DataFusion - would depend on PyO3, whose build configuration
  changes with every isolated build (the Python path), and every build would compile DataFusion
  again.
- `rust-toolchain.toml` and `.cargo/config.toml` are the same as in ballista-genomics and the
  kernels: `target-cpu=skylake` on x86_64 selects the AVX variant of COITree, as in the polars-bio
  wheel, so all engines run the same variant.
- `_native.build_info()`: `version`, `release` (no debug assertions), `coitree_variant` (`avx`),
  `kernels_source`: `git:<rev>` for the commit pinned in `native/Cargo.lock`, `path:<dir>` for a
  local checkout. The benchmark harness rejects builds that are not release, not `avx` or not
  `git:`.
- A local checkout of the kernels, for development only: write the `[patch]` file of the kernels'
  README outside the repository and pass it to maturin, which passes it to cargo -
  `maturin develop --release --config /tmp/kernels-local.toml`. Cargo then records the path in
  `native/Cargo.lock`; restore the file and rebuild with `uv sync --reinstall-package
  sail-genomics` afterwards. `build_info()` reports `path:` in such a build.
- CI (`.github/workflows/tests.yml`): the Rust toolchain from `rust-toolchain.toml`,
  `Swatinem/rust-cache` for `native/target`, `uv sync --locked` (builds the module),
  `uv run --locked pytest`; timeout 60 minutes.
