"""The native module itself: what the build is, and the request and result conventions of the
client side (no Sail server)."""

from __future__ import annotations

import pyarrow as pa
import pytest

from sail_genomics import _native, query


def test_build_info_is_release_avx_and_pinned():
    """The installed module is a release build with the AVX COITree, built from the rev of
    genomics-interval-kernels pinned in native/Cargo.toml."""
    import re
    from pathlib import Path

    manifest = (Path(__file__).resolve().parent.parent / "native" / "Cargo.toml").read_text()
    rev = re.search(r'genomics-interval-kernels = \{[^}]*rev = "([0-9a-f]{40})"', manifest).group(1)
    info = _native.build_info()
    assert info["release"] is True
    assert info["coitree_variant"] == "avx"
    assert info["kernels_source"] == f"git:{rev}", info["kernels_source"]


def test_output_schema_of_mode_a_is_two_longs(parquet_dirs):
    a, b = parquet_dirs
    schema = _native.output_schema(query.request("overlap", a, b, result="count"))
    assert query.ddl(schema) == "rows long, checksum long"


def test_output_schema_of_overlap_rows_is_normalized(parquet_dirs):
    a, b = parquet_dirs
    schema = _native.output_schema(query.request("overlap", a, b))
    assert schema.names == ["chrom_1", "start_1", "end_1", "chrom_2", "start_2", "end_2"]
    assert query.ddl(schema) == (
        "chrom_1 string, start_1 int, end_1 int, chrom_2 string, start_2 int, end_2 int"
    )


def test_overlap_side_follows_the_footers(parquet_dirs):
    a, b = parquet_dirs  # A has 12 rows, B 7
    assert _native.overlap_indexes_df1(str(a), str(b), "smaller") is False
    assert _native.overlap_indexes_df1(str(b), str(a), "smaller") is True
    assert _native.overlap_indexes_df1(str(b), str(a), "right") is False


def test_merge_is_not_a_probe(parquet_dirs):
    a, _ = parquet_dirs
    schema = pa.schema([("contig", pa.string()), ("pos_start", pa.int32()), ("pos_end", pa.int32())])
    with pytest.raises(ValueError, match="MergePhase"):
        _native.Probe(query.request("merge", a), schema)


def test_merge_phase_rejects_bad_arguments():
    with pytest.raises(ValueError, match="min_dist"):
        _native.MergePhase("partial", ["c", "s", "e"], -1, True, "rows")
    with pytest.raises(ValueError, match="phase"):
        _native.MergePhase("middle", ["c", "s", "e"], 0, True, "rows")


def test_final_merge_phase_rejects_nulls():
    final = _native.MergePhase("final", ["contig", "pos_start", "pos_end"], 0, True, "rows")
    batch = pa.record_batch(
        {"contig": ["chr1", None], "pos_start": [1, 2], "pos_end": [3, 4], "n_intervals": [1, 1]},
        schema=pa.schema([("contig", pa.string()), ("pos_start", pa.int64()), ("pos_end", pa.int64()), ("n_intervals", pa.int64())]),
    )
    with pytest.raises(RuntimeError, match="final merge phase"):
        final.feed(batch)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"op": "join"}, "unknown operation"),
        ({"op": "overlap", "right": None}, "overlap requires two tables"),
        ({"op": "overlap", "result": "all"}, "result must be one of"),
        ({"op": "overlap", "overlap_side": "left"}, "overlap_side must be one of"),
    ],
)
def test_request_rejects_bad_arguments(kwargs, message):
    args = {"left": "a", "right": "b", **kwargs}
    op = args.pop("op")
    with pytest.raises(ValueError, match=message):
        query.request(op, args.pop("left"), args.pop("right"), **args)


def test_request_ids_differ_between_queries():
    assert query.request("merge", "a")["query_id"] != query.request("merge", "a")["query_id"]


def test_mode_a_totals_read_the_checksum_back_as_u64():
    big = (1 << 64) - 5  # carried as -5
    table = pa.table({"rows": [3, 0, 4], "checksum": [big - (1 << 64), 0, 7]})
    assert query.mode_a_totals(table) == (7, (big + 7) % (1 << 64))


def test_task_without_batches_returns_zero_row(parquet_dirs):
    """A task Sail gives no batches still returns its row in result mode A (the module plans on
    the probe table's interval columns from its files)."""
    from sail_genomics.udf import probe_partition

    a, b = parquet_dirs
    out = list(probe_partition(iter(()), query.request("overlap", a, b, result="checksum")))
    assert [batch.to_pylist() for batch in out] == [[{"rows": 0, "checksum": 0}]]


SAIL_PROBE_SCHEMA = pa.schema([("contig", pa.string()), ("pos_start", pa.int32()), ("pos_end", pa.int32())])


def test_task_plans_on_view_types(parquet_dirs):
    """Sail sends Utf8 strings; the task plans the kernels on Utf8View (the result `take` then
    copies 16-byte views, not string bytes)."""
    a, b = parquet_dirs
    probe = _native.Probe(query.request("overlap", a, b, result="count"), SAIL_PROBE_SCHEMA)
    assert probe.probe_schema.field("contig").type == pa.string_view()
    assert probe.probe_schema.field("pos_start").type == pa.int32()


def test_stream_rows_are_utf8(parquet_dirs):
    """Rows handed back to Sail keep the declared Spark schema: strings as Utf8."""
    a, b = parquet_dirs
    probe = _native.Probe(query.request("overlap", a, b), SAIL_PROBE_SCHEMA)
    batch = pa.record_batch([pa.array(["chr1"], pa.string()), pa.array([0], pa.int32()), pa.array([10**9], pa.int32())],
                            schema=SAIL_PROBE_SCHEMA)
    out = [*probe.feed(batch), *probe.finish()]
    assert out, "the fixture overlaps chr1"
    for table in out:
        assert table.schema.field("chrom_1").type == pa.string()
        assert table.schema.field("chrom_2").type == pa.string()
    assert query.ddl(_native.output_schema(query.request("overlap", a, b))).startswith("chrom_1 string")


def test_large_utf8_still_rejected(parquet_dirs):
    a, b = parquet_dirs
    large = pa.schema([("contig", pa.large_string()), ("pos_start", pa.int32()), ("pos_end", pa.int32())])
    with pytest.raises(ValueError, match="useLargeVarTypes"):
        _native.Probe(query.request("overlap", a, b, result="count"), large)
