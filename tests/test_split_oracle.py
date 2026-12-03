"""The operations against the polars-bio library on an input Sail reads as several tasks.

The small fixture of the other tests (two files of a few rows) is read by one task: Sail splits
the read by bytes. Here the probe input is four files of 100,000 rows at positions that do not
compress, which Sail reads as four tasks at P = 4 (asserted: one mode-A row per task), so the
results of four tasks are added up and compared with the oracle - in result mode A and streamed
to the client."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sail_genomics import build_query, mode_a_totals, stream_tables
from tests.checksum import MASK, checksum_rows
from tests.generic_oracle import read_intervals, reference
from tests.rows import row_multiset

OPS = ("overlap", "nearest", "coverage", "subtract")


@pytest.fixture(scope="module")
def split_inputs(tmp_path_factory):
    """df1: 4 files x 100,000 intervals on chr1 and chr2 (positions up to 10 M, lengths 1-100);
    df2: one file of 20,000 intervals on chr1, chr2 and chrX."""
    rng = np.random.default_rng(17)
    root = tmp_path_factory.mktemp("split")

    def write(directory, files, rows, contigs):
        directory.mkdir()
        for i in range(files):
            start = rng.integers(0, 10_000_000, rows).astype(np.int32)
            pq.write_table(
                pa.table({
                    "contig": pa.array(rng.choice(contigs, rows).tolist(), pa.string()),
                    "pos_start": pa.array(start, pa.int32()),
                    "pos_end": pa.array(start + rng.integers(1, 100, rows).astype(np.int32), pa.int32()),
                }),
                directory / f"part-{i:05d}.parquet",
            )
        return directory

    return write(root / "df1", 4, 100_000, ["chr1", "chr2"]), write(root / "df2", 1, 20_000, ["chr1", "chr2", "chrX"])


@pytest.fixture(scope="module")
def split_expected(split_inputs):
    df1, df2 = (read_intervals(d) for d in split_inputs)
    return {op: row_multiset(op, reference(op, df1, df2)) for op in OPS}


@pytest.mark.parametrize("op", OPS)
def test_four_tasks_mode_a_matches_polars_bio(op, sail_at, split_inputs, split_expected):
    df1, df2 = split_inputs
    result = build_query(sail_at(4), op, df1, df2, result="checksum", overlap_side="right").toArrow()
    assert result.num_rows == 4  # one row per task
    expected = split_expected[op]
    assert mode_a_totals(result) == (sum(expected.values()), checksum_rows(op, expected.elements()))


@pytest.mark.parametrize("op", OPS)
def test_four_tasks_stream_matches_polars_bio(op, sail_at, split_inputs, split_expected):
    df1, df2 = split_inputs
    rows = checksum = 0
    for table in stream_tables(build_query(sail_at(4), op, df1, df2, overlap_side="right")):
        rows += table.num_rows
        checksum = (checksum + checksum_rows(op, row_multiset(op, table).elements())) & MASK
    expected = split_expected[op]
    assert (rows, checksum) == (sum(expected.values()), checksum_rows(op, expected.elements()))
