"""Merge in two phases on the shared kernels in Sail: P tasks merge their parts of the input, one
task glues the partial results at the seams. Results equal to the polars-bio library."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sail_genomics import build_query, mode_a_totals
from sail_genomics.query import merge_query
from tests.checksum import checksum_rows
from tests.generic_oracle import read_intervals, reference
from tests.rows import row_multiset


def _oracle(path):
    return row_multiset("merge", reference("merge", read_intervals(path), None))


def _parts_with_seams(directory: Path, special: list[list[tuple[str, int, int]]], seed: int) -> Path:
    """One file per entry of `special`: its intervals plus 100,000 random ones on chrZ at
    positions that do not compress - files Sail reads as separate tasks (it splits the read by
    bytes), so the special intervals of different files meet only in the final phase."""
    rng = np.random.default_rng(seed)
    directory.mkdir()
    for i, rows in enumerate(special):
        start = rng.integers(0, 50_000_000, 100_000).astype(np.int32)
        contig = ["chrZ"] * len(start) + [r[0] for r in rows]
        starts = np.concatenate([start, np.array([r[1] for r in rows], np.int32)])
        ends = np.concatenate([start + 10, np.array([r[2] for r in rows], np.int32)])
        pq.write_table(
            pa.table({
                "contig": pa.array(contig, pa.string()),
                "pos_start": pa.array(starts, pa.int32()),
                "pos_end": pa.array(ends, pa.int32()),
            }),
            directory / f"part-{i:05d}.parquet",
        )
    return directory


def _logged_merge(spark, path, log: Path, result: str = "rows"):
    """merge with every task recording its phase: (result table, phases of the tasks)."""

    def logged(phase, inner):
        def task(batches):
            yield from inner(batches)
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"phase": phase, "thread": threading.get_ident()}) + "\n")

        return task

    table = merge_query(spark, path, result=result, wrap=logged).toArrow()
    phases = sorted(json.loads(line)["phase"] for line in log.read_text().splitlines())
    log.unlink()
    return table, phases


@pytest.mark.parametrize("parallelism", [1, 2, 4])
def test_merge_mode_a_matches_polars_bio(parallelism, sail_at, parquet_dirs, parquet_expected):
    a, _ = parquet_dirs
    expected = parquet_expected["merge"]
    result = build_query(sail_at(parallelism), "merge", a, result="checksum").toArrow()
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows("merge", expected.elements()))


@pytest.mark.parametrize("parallelism", [1, 2, 4])
def test_merge_full_mode_matches_polars_bio(parallelism, sail_at, parquet_dirs, parquet_expected):
    a, _ = parquet_dirs
    result = build_query(sail_at(parallelism), "merge", a).toArrow()
    assert result.column_names == ["chrom", "start", "end", "n_intervals"]
    assert row_multiset("merge", result) == parquet_expected["merge"]


def test_merge_glues_seams_and_sums_counts(sail_at, tmp_path):
    """Overlapping chr1 intervals spread over four parts: glued into one interval whose
    n_intervals is the sum over the parts; a gap keeps two intervals apart."""
    path = _parts_with_seams(
        tmp_path / "seams",
        [
            [("chr1", 100, 200), ("chr1", 1000, 1100)],
            [("chr1", 150, 300), ("chr1", 1100, 1200)],
            [("chr1", 290, 400)],
            [("chr1", 50, 120), ("chr1", 2000, 2100)],
        ],
        seed=3,
    )
    expected = _oracle(path)
    spark = sail_at(4)
    rows, phases = _logged_merge(spark, path, tmp_path / "tasks.jsonl")
    assert phases == ["final"] + ["partial"] * 4  # the special intervals are in different parts
    assert row_multiset("merge", rows) == expected
    chr1 = sorted(r for r in row_multiset("merge", rows).elements() if r[0] == "chr1")
    assert chr1[0] == ("chr1", 50, 400, 4)
    result = build_query(spark, "merge", path, result="checksum").toArrow()
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows("merge", expected.elements()))


def test_merge_same_start_at_seam(sail_at, tmp_path):
    """[10, 20) in one part and the empty [10, 10) in another: as polars-bio."""
    path = _parts_with_seams(tmp_path / "same_start", [[("chr1", 10, 20)], [("chr1", 10, 10)]], seed=5)
    rows, phases = _logged_merge(sail_at(2), path, tmp_path / "tasks.jsonl")
    assert phases == ["final", "partial", "partial"]
    assert row_multiset("merge", rows) == _oracle(path)


def test_negative_min_dist_rejected(parquet_dirs):
    a, _ = parquet_dirs
    with pytest.raises(ValueError, match="min_dist"):
        build_query(None, "merge", a, params={"min_dist": -1})


def test_phase_one_runs_as_p_tasks(sail_at, large_dirs, tmp_path):
    """P=4 and 8 files: four tasks merge their parts, then one task glues them."""
    probe, _ = large_dirs
    result, phases = _logged_merge(sail_at(4), probe, tmp_path / "tasks.jsonl", result="count")
    assert mode_a_totals(result)[0] > 0
    assert phases == ["final", "partial", "partial", "partial", "partial"]
