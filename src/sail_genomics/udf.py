"""The function of a task: runs inside Sail's server process, called by `mapInArrow`.

It pushes the task's batches through the native module (`sail_genomics._native.Probe`) and
yields the batches the module returns. Only the native module is imported here: neither the
polars-bio library nor polars is on the data path."""

from __future__ import annotations

from collections.abc import Iterator

import pyarrow as pa


def probe_partition(batches: Iterator[pa.RecordBatch], request: dict) -> Iterator[pa.RecordBatch]:
    """One task of a query: every batch of the task through the module, then the end of the input.

    A task that receives no batches still returns its result (in result mode A the row
    `{rows: 0, checksum: 0}`); the module then takes the probe schema from the table's files."""
    from sail_genomics import _native

    probe = None
    for batch in batches:
        if probe is None:
            probe = _native.Probe(request, batch.schema)
        yield from probe.feed(batch)
    if probe is None:
        probe = _native.Probe(request, None)
    yield from probe.finish()


def merge_partition(batches: Iterator[pa.RecordBatch], phase: str, cols: list[str], min_dist: int,
                    strict: bool, result: str, stream: dict | None = None,
                    parquet_dir: str | None = None) -> Iterator[pa.RecordBatch]:
    """One task of a phase of merge (`partial` or `final`, `sail_genomics._native.MergePhase`);
    `stream`: the client's receiver in result mode stream; `parquet_dir`: the directory of the
    result files in result mode parquet (both for the final phase only)."""
    from sail_genomics import _native

    # `stream` only when given: a module without result mode stream (the old binaries of an A/B
    # gate run with this package) does not take the argument.
    receiver = {} if stream is None else {"stream": stream}
    if parquet_dir is not None:
        receiver["parquet_dir"] = parquet_dir
    task = None
    for batch in batches:
        if task is None:
            task = _native.MergePhase(phase, cols, min_dist, strict, result, batch.schema, **receiver)
        yield from task.feed(batch)
    if task is None:
        task = _native.MergePhase(phase, cols, min_dist, strict, result, None, **receiver)
    yield from task.finish()
