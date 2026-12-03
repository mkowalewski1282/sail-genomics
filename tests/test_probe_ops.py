"""nearest, coverage and subtract on the shared kernels in Sail: df2 indexed, df1 probed; results
equal to the polars-bio library, the edge cases of the engines, and a failing index build that
fails every task without hanging."""

from __future__ import annotations

import json
import shutil
import threading
import time

import pytest

from sail_genomics import build_query, mode_a_totals
from sail_genomics.query import LARGE_VAR_TYPES, request
from tests.checksum import checksum_rows
from tests.generic_oracle import read_intervals, reference
from tests.parquet_fixture import write_parts
from tests.rows import row_multiset

OPS = ("nearest", "coverage", "subtract")


def _oracle(op, df1, df2):
    return row_multiset(op, reference(op, read_intervals(df1), read_intervals(df2)))


@pytest.mark.parametrize("parallelism", [1, 2, 4])
@pytest.mark.parametrize("op", OPS)
def test_mode_a_matches_polars_bio(op, parallelism, sail_at, parquet_dirs, parquet_expected):
    a, b = parquet_dirs
    expected = parquet_expected[op]
    result = build_query(sail_at(parallelism), op, a, b, result="checksum").toArrow()
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows(op, expected.elements()))


@pytest.mark.parametrize("parallelism", [1, 2, 4])
@pytest.mark.parametrize("op", OPS)
def test_full_mode_matches_polars_bio(op, parallelism, sail_at, parquet_dirs, parquet_expected):
    a, b = parquet_dirs
    result = build_query(sail_at(parallelism), op, a, b).toArrow()
    assert row_multiset(op, result) == parquet_expected[op]


@pytest.mark.parametrize("op", OPS)
def test_empty_indexed_side(op, sail_at, parquet_dirs, tmp_path):
    """An empty df2: an index without trees; every df1 row without a neighbour (nearest), with
    coverage 0 (coverage), or whole (subtract) - as polars-bio."""
    a, _ = parquet_dirs
    empty = write_parts([], tmp_path / "empty", n_files=1)
    result = build_query(sail_at(2), op, a, empty).toArrow()
    assert row_multiset(op, result) == _oracle(op, a, empty)


@pytest.mark.parametrize("op", OPS)
def test_contig_only_on_one_side(op, sail_at, tmp_path):
    """Chromosomes present on one side only, next to a shared one."""
    df1 = write_parts([("chr1", 100, 200), ("chrX", 10, 20), ("chr1", 500, 600), ("chrX", 30, 40)], tmp_path / "df1")
    df2 = write_parts([("chr1", 150, 300), ("chrY", 10, 20), ("chr1", 700, 800)], tmp_path / "df2")
    result = build_query(sail_at(2), op, df1, df2).toArrow()
    assert row_multiset(op, result) == _oracle(op, df1, df2)


def test_touching_intervals_strict_vs_weak(sail_at, tmp_path):
    """df2 [10, 20) touches df1 [20, 30): no overlap half-open (strict, 0-based); one shared base
    closed (weak, 1-based)."""
    df1 = write_parts([("chr1", 20, 30), ("chr1", 0, 10)], tmp_path / "df1")
    df2 = write_parts([("chr1", 10, 20)], tmp_path / "df2", n_files=1)
    spark = sail_at(2)

    def subtract(strict):
        rows = build_query(spark, "subtract", df1, df2, params={"strict": strict}).toArrow()
        return sorted(zip(*(rows.column(c).to_pylist() for c in ("chrom", "start", "end"))))

    assert subtract(True) == [("chr1", 0, 10), ("chr1", 20, 30)]
    assert subtract(False) == [("chr1", 0, 9), ("chr1", 21, 30)]


def _corrupt_data_pages(directory: Path) -> None:
    """Overwrites the start of every file's first data page (the footer stays readable, so the
    schema is found and the failure comes while the index is built)."""
    for path in directory.glob("*.parquet"):
        data = bytearray(path.read_bytes())
        data[4:4004] = bytes(range(256)) * 15 + bytes(160)
        path.write_bytes(bytes(data))


def test_builder_failure_fails_all_tasks(sail_at, large_dirs, tmp_path):
    """A df2 that cannot be read, P=4: the task building the index fails, the tasks waiting for it
    fail too (each tries the build in turn), none hangs - all within 30 s. Sail retries failed
    tasks, so every attempt of every task is recorded and every one must have failed: with the
    read error, or - a retry still running when the query failed - stopped by Sail (its input
    stream raises "stop signal received")."""
    probe, indexed = large_dirs
    broken = tmp_path / "broken"
    shutil.copytree(indexed, broken)
    _corrupt_data_pages(broken)
    spark = sail_at(4)
    req = request("nearest", probe, broken, result="count")
    log = tmp_path / "tasks.jsonl"

    def task(batches):
        from sail_genomics.udf import probe_partition

        outcome = "ok"
        try:
            yield from probe_partition(batches, req)
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
            raise
        finally:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"thread": threading.get_ident(), "outcome": outcome}) + "\n")

    spark.conf.set(LARGE_VAR_TYPES, "false")
    started = time.monotonic()
    with pytest.raises(Exception, match="Parquet"):
        spark.read.parquet(str(probe)).select(*req["cols"]).mapInArrow(task, "rows long, checksum long").collect()
    # Attempts still running when the query failed record their outcome afterwards: wait until
    # the log stops growing.
    count, stable_since = -1, time.monotonic()
    while time.monotonic() - started < 30:
        lines = log.read_text().splitlines() if log.exists() else []
        if len(lines) != count:
            count, stable_since = len(lines), time.monotonic()
        elif time.monotonic() - stable_since > 2:
            break
        time.sleep(0.1)
    assert time.monotonic() - started < 30
    attempts = [json.loads(line) for line in lines]
    read_errors = [a for a in attempts if "Parquet" in a["outcome"]]
    assert len(read_errors) >= 4 and len({a["thread"] for a in read_errors}) == 4, attempts
    assert all("Parquet" in a["outcome"] or "stop signal" in a["outcome"] for a in attempts), attempts


def test_server_survives_builder_failure(sail_at, parquet_dirs, parquet_expected):
    a, b = parquet_dirs
    result = build_query(sail_at(4), "nearest", a, b, result="count").toArrow()
    assert mode_a_totals(result)[0] == sum(parquet_expected["nearest"].values())
