"""Overlap on the shared kernels in Sail: results equal to the polars-bio library, and the
properties of the execution - one index build per query, tasks = parts of the read running in
parallel, no grouping by chromosome, errors that reach the client, a data path without the
polars-bio library or polars."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sail_genomics import _native, build_query, mode_a_totals
from sail_genomics.query import LARGE_VAR_TYPES, probe_path, request
from sail_genomics.udf import probe_partition
from tests.checksum import checksum_rows
from tests.rows import row_multiset

SIDES = ("smaller", "right")


def _orders(parquet_dirs):
    a, b = parquet_dirs
    return {"a-b": (a, b), "b-a": (b, a)}


@pytest.mark.parametrize("order", ["a-b", "b-a"])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("parallelism", [1, 2, 4])
def test_overlap_mode_a_matches_polars_bio(parallelism, side, order, sail_at, parquet_dirs, overlap_expected):
    df1, df2 = _orders(parquet_dirs)[order]
    expected = overlap_expected[(df1, df2)]
    result = build_query(sail_at(parallelism), "overlap", df1, df2, result="checksum", overlap_side=side).toArrow()
    assert result.column_names == ["rows", "checksum"]
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows("overlap", expected.elements()))


@pytest.mark.parametrize("parallelism", [1, 2, 4])
def test_overlap_count_mode_reports_rows_and_zero_checksums(parallelism, sail_at, parquet_dirs, overlap_expected):
    a, b = parquet_dirs
    result = build_query(sail_at(parallelism), "overlap", a, b, result="count").toArrow()
    assert mode_a_totals(result) == (sum(overlap_expected[(a, b)].values()), 0)
    assert set(result.column("checksum").to_pylist()) == {0}


@pytest.mark.parametrize("order", ["a-b", "b-a"])
@pytest.mark.parametrize("parallelism", [1, 2, 4])
def test_overlap_full_mode_matches_polars_bio(parallelism, order, sail_at, parquet_dirs, overlap_expected):
    df1, df2 = _orders(parquet_dirs)[order]
    result = build_query(sail_at(parallelism), "overlap", df1, df2).toArrow()
    assert row_multiset("overlap", result) == overlap_expected[(df1, df2)]


def test_index_built_once_per_query(sail_at, large_dirs):
    probe, indexed = large_dirs
    spark = sail_at(4)
    before = _native.index_builds()
    build_query(spark, "overlap", probe, indexed, result="count").collect()
    assert _native.index_builds() - before == 1


def test_tasks_compute_in_parallel(sail_at, large_dirs, tmp_path):
    """P=4 and 8 files: exactly 4 tasks (the parts of the read) on 4 threads, and the module
    computes them at the same time: calls of `feed` from different threads overlap in time,
    which they cannot if the module held the GIL while computing. The first `feed` of a task is
    left out (it includes the wait for the index)."""
    probe, indexed = large_dirs
    spark = sail_at(4)
    req = request("overlap", probe, indexed, result="count")
    assert probe_path(req) == str(probe)
    log = str(tmp_path / "tasks.jsonl")

    def timed_task(batches):
        probe_ = None
        feeds = []
        for batch in batches:
            if probe_ is None:
                probe_ = _native.Probe(req, batch.schema)
            started = time.monotonic()
            out = probe_.feed(batch)
            feeds.append((started, time.monotonic()))
            yield from out
        if probe_ is None:
            probe_ = _native.Probe(req, None)
        yield from probe_.finish()
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"thread": threading.get_ident(), "feeds": feeds[1:]}) + "\n")

    spark.conf.set(LARGE_VAR_TYPES, "false")
    spark.read.parquet(str(probe)).select(*req["cols"]).mapInArrow(timed_task, "rows long, checksum long").collect()
    tasks = [json.loads(line) for line in Path(log).read_text().splitlines()]
    assert len(tasks) == 4
    assert len({t["thread"] for t in tasks}) == 4
    calls = [(start, end, t["thread"]) for t in tasks for start, end in t["feeds"]]
    assert len(calls) >= 8, calls
    assert any(
        a_thread != b_thread and a_start < b_end and b_start < a_end
        for a_start, a_end, a_thread in calls
        for b_start, b_end, b_thread in calls
    ), calls


def test_plan_has_no_chromosome_grouping(sail_at, parquet_dirs, capsys):
    a, b = parquet_dirs
    build_query(sail_at(2), "overlap", a, b, result="count").explain(extended=True)
    plan = capsys.readouterr().out
    # The physical plan is the scan of the probe input under the task function, nothing between.
    assert "MapPartitionsExec" in plan, plan
    for marker in ("Aggregate", "HashJoin", "Hash([", "RepartitionExec"):
        assert marker not in plan, plan


def test_large_var_types_rejected_with_clear_error(sail_at, parquet_dirs):
    a, b = parquet_dirs
    spark = sail_at(2)
    df = build_query(spark, "overlap", a, b, result="count")
    spark.conf.set(LARGE_VAR_TYPES, "true")
    try:
        with pytest.raises(Exception, match="useLargeVarTypes"):
            df.collect()
    finally:
        spark.conf.set(LARGE_VAR_TYPES, "false")


def test_empty_partition_reports_zero_rows(sail_at, parquet_dirs, tmp_path):
    """Four probe files, one of them empty, P=4: Sail gives every file its own task (files of
    100,000 rows; much smaller files are read by one task), and the task of the empty file gets
    no batches and returns {0, 0}."""
    import numpy as np

    from tests.generic_oracle import read_intervals, reference

    _, b = parquet_dirs
    probe = tmp_path / "probe"
    probe.mkdir()
    rng = np.random.default_rng(11)
    for i, rows in enumerate([100_000, 100_000, 100_000, 0]):
        # Mostly a chromosome B lacks (a small result), at random positions: Sail splits the
        # read by bytes, and positions that do not compress give files of real-data size.
        on_chr1 = rng.random(rows) < 0.01
        contig = np.where(on_chr1, "chr1", "chrZ")
        start = np.where(on_chr1, rng.integers(0, 1_000, rows), rng.integers(0, 10_000_000, rows)).astype(np.int32)
        pq.write_table(
            pa.table({
                "contig": pa.array(contig.tolist(), pa.string()),
                "pos_start": pa.array(start, pa.int32()),
                "pos_end": pa.array(start + 10, pa.int32()),
            }),
            probe / f"part-{i:05d}.parquet",
        )
    result = build_query(sail_at(4), "overlap", probe, b, result="checksum", overlap_side="right").toArrow()
    expected = row_multiset("overlap", reference("overlap", read_intervals(probe), read_intervals(b)))
    assert sum(expected.values()) > 0
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows("overlap", expected.elements()))
    assert result.num_rows == 4
    assert {"rows": 0, "checksum": 0} in result.to_pylist()


def _rss_bytes() -> int:
    import os

    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def test_consecutive_queries_do_not_share_index(sail_at, large_dirs, parquet_dirs, overlap_expected):
    a, b = parquet_dirs
    spark = sail_at(2)
    before = _native.index_builds()
    first = build_query(spark, "overlap", a, b).toArrow()
    second = build_query(spark, "overlap", b, a).toArrow()
    assert row_multiset("overlap", first) == overlap_expected[(a, b)]
    assert row_multiset("overlap", second) == overlap_expected[(b, a)]
    assert _native.index_builds() - before == 2


def test_memory_does_not_grow_from_query_to_query(sail_at, large_dirs, parquet_dirs):
    """The index of a query is dropped when the next query arrives: four queries indexing 1.2
    million intervals (an index of tens of MB) leave the server's memory where the first one
    left it, not three indexes higher."""
    a, _ = parquet_dirs
    large, _ = large_dirs
    spark = sail_at(2)

    def run():
        build_query(spark, "overlap", a, large, result="count", overlap_side="right").collect()

    run()
    after_first = _rss_bytes()
    for _ in range(3):
        run()
    assert _rss_bytes() - after_first < 100 * 2**20


def test_probe_files_with_extra_columns(sail_at, parquet_dirs, overlap_expected, tmp_path):
    """Probe files with another column before the interval columns: the tasks plan on the three
    columns Sail sends, not on the files' schema."""
    a, b = parquet_dirs
    probe = tmp_path / "probe"
    probe.mkdir()
    for path in sorted(Path(a).glob("*.parquet")):
        table = pq.read_table(path)
        names = pa.array([f"name{i}" for i in range(table.num_rows)], pa.string())
        pq.write_table(table.add_column(0, "name", names), probe / path.name)
    spark = sail_at(2)
    rows = build_query(spark, "overlap", probe, b, overlap_side="right").toArrow()
    assert row_multiset("overlap", rows) == overlap_expected[(a, b)]
    expected = overlap_expected[(a, b)]
    result = build_query(spark, "overlap", probe, b, result="checksum", overlap_side="right").toArrow()
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows("overlap", expected.elements()))


def test_missing_indexed_path_errors_and_server_survives(sail_at, parquet_dirs, overlap_expected, tmp_path):
    a, b = parquet_dirs
    spark = sail_at(2)
    gone = tmp_path / "indexed"
    shutil.copytree(b, gone)
    df = build_query(spark, "overlap", a, gone, result="count", overlap_side="right")
    shutil.rmtree(gone)
    with pytest.raises(Exception, match=str(gone)):
        df.collect()
    result = build_query(spark, "overlap", a, b, result="count").toArrow()
    assert mode_a_totals(result)[0] == sum(overlap_expected[(a, b)].values())


_NO_POLARS_SCRIPT = """
import json, sys
from sail_genomics import build_query, local_session

with local_session(2) as spark:
    build_query(spark, "overlap", sys.argv[1], sys.argv[2], result="count").collect()

    def modules(batches):
        import sys
        import pyarrow as pa
        for _ in batches:
            pass
        yield pa.RecordBatch.from_pydict(
            {"polars": ["polars" in sys.modules], "polars_bio": ["polars_bio" in sys.modules]}
        )

    row = spark.range(1).mapInArrow(modules, "polars boolean, polars_bio boolean").collect()[0]
    print(json.dumps({"polars": row["polars"], "polars_bio": row["polars_bio"]}))
"""


def test_data_path_imports_no_polars(parquet_dirs):
    """A Sail server in a fresh process (this one has polars-bio loaded by the oracles): after an
    overlap query neither polars-bio nor polars is loaded in it."""
    a, b = parquet_dirs
    out = subprocess.run(
        [sys.executable, "-c", _NO_POLARS_SCRIPT, str(a), str(b)],
        capture_output=True, text=True, timeout=300, check=True,
    ).stdout
    assert json.loads(out.strip().splitlines()[-1]) == {"polars": False, "polars_bio": False}
