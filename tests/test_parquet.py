"""Result mode parquet: every task writes its part of the result to its own Parquet file (the node
`ResultParquetExec` of genomics-interval-kernels, the same code as ballista-genomics) and returns
one summary row `{rows, checksum = null}` to Sail."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sail_genomics import build_query, mode_a_totals, stream_tables
from sail_genomics.query import request
from sail_genomics.schema import OPS, UNARY_OPS
from tests.checksum import checksum_rows
from tests.rows import row_multiset


def read_files(directory) -> tuple[list, pa.Table | None]:
    files = sorted(directory.glob("*.parquet"))
    tables = [pq.read_table(f) for f in files]
    return files, (pa.concat_tables(tables) if tables else None)


@pytest.mark.parametrize("parallelism", [1, 2])
@pytest.mark.parametrize("op", OPS)
def test_parquet_files_hold_the_result(op, parallelism, sail_at, parquet_dirs, parquet_expected, tmp_path):
    a, b = parquet_dirs
    out = tmp_path / "out"
    out.mkdir()
    df = build_query(sail_at(parallelism), op, a, None if op in UNARY_OPS else b, result="parquet", parquet_dir=out)
    summary = pa.concat_tables(list(stream_tables(df)))
    files, table = read_files(out)
    expected = parquet_expected[op]
    multiset = row_multiset(op, table)
    assert multiset == expected
    assert checksum_rows(op, multiset.elements()) == checksum_rows(op, expected.elements())
    assert summary.column_names == ["rows", "checksum"]
    assert mode_a_totals(summary) == (table.num_rows, 0)
    # One file per task, distinct names (`part-sail-genomics_<n>-0.parquet`).
    assert len({f.name for f in files}) == len(files) == summary.num_rows


def test_parquet_needs_a_directory(parquet_dirs):
    a, b = parquet_dirs
    with pytest.raises(ValueError, match="parquet_dir"):
        request("overlap", a, b, result="parquet")


def test_directory_only_with_parquet(parquet_dirs, tmp_path):
    a, b = parquet_dirs
    with pytest.raises(ValueError, match="parquet_dir"):
        request("overlap", a, b, result="count", parquet_dir=tmp_path)


def test_request_carries_an_absolute_directory(parquet_dirs, tmp_path, monkeypatch):
    """The tasks run in the Sail server's working directory: a relative directory is made absolute
    on the client."""
    a, b = parquet_dirs
    monkeypatch.chdir(tmp_path)
    req = request("overlap", a, b, result="parquet", parquet_dir="out")
    assert req["parquet_dir"] == str(tmp_path / "out")
