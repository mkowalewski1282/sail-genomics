"""The result streamed to the client: Arrow tables received while the tasks compute
(`stream_tables`), each table counted and checksummed on arrival; the tables are of the size of
the module's batches, not of a few rows; the package itself loads neither the polars-bio library
nor polars."""

from __future__ import annotations

import statistics
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sail_genomics import build_query, stream_tables
from sail_genomics.schema import OPS, UNARY_OPS
from tests.checksum import MASK, checksum_rows
from tests.rows import row_multiset


@pytest.mark.parametrize("parallelism", [1, 2, 4])
@pytest.mark.parametrize("op", OPS)
def test_stream_rows_and_checksum_match_polars_bio(op, parallelism, sail_at, parquet_dirs, parquet_expected):
    a, b = parquet_dirs
    df = build_query(sail_at(parallelism), op, a, None if op in UNARY_OPS else b)
    rows = checksum = 0
    for table in stream_tables(df):
        rows += table.num_rows
        checksum = (checksum + checksum_rows(op, row_multiset(op, table).elements())) & MASK
    expected = parquet_expected[op]
    assert (rows, checksum) == (sum(expected.values()), checksum_rows(op, expected.elements()))


def test_stream_tables_are_not_tiny(sail_at, tmp_path):
    """Overlap with more than 100,000 result rows: the client receives tables with a median of at
    least 8,192 rows (the chromosome-grouped path delivered ~163 rows per table)."""
    rng = np.random.default_rng(13)

    def write(directory, files, rows, length):
        directory.mkdir()
        for i in range(files):
            start = rng.integers(0, 10_000_000, rows).astype(np.int32)
            pq.write_table(
                pa.table({
                    "contig": pa.array(["chr1"] * rows, pa.string()),
                    "pos_start": pa.array(start, pa.int32()),
                    "pos_end": pa.array(start + length, pa.int32()),
                }),
                directory / f"part-{i:05d}.parquet",
            )
        return directory

    df1 = write(tmp_path / "df1", 4, 75_000, 100)
    df2 = write(tmp_path / "df2", 1, 20_000, 100)
    sizes = [table.num_rows for table in stream_tables(build_query(sail_at(2), "overlap", df1, df2))]
    assert sum(sizes) >= 100_000, sum(sizes)
    assert statistics.median(sizes) >= 8192, sizes


def test_package_imports_without_polars():
    code = "import sys, sail_genomics; print('polars' in sys.modules, 'polars_bio' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["False", "False"]
