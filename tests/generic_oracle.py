"""The oracle of the tests: the polars-bio library called directly on Parquet files in the
databio-8p layout, the result in the normalized schema (src/sail_genomics/schema.py)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import polars_bio as pb

from sail_genomics.schema import DEFAULT_INPUT_COLUMNS as COLUMNS


def _reset_pb_context() -> None:
    """polars-bio keeps a global context with tables s1/s2, as in the other oracles."""
    from polars_bio.context import ctx as _pb_ctx

    for table in ["s1", "s2"]:
        try:
            _pb_ctx.deregister_table(table)
        except Exception:
            pass


def read_intervals(path: Path) -> pl.DataFrame:
    """Parquet file or directory of Parquet files -> DataFrame marked as 0-based."""
    path = Path(path)
    df = pl.read_parquet(str(path / "*.parquet") if path.is_dir() else str(path))
    df.config_meta.set(coordinate_system_zero_based=True)
    return df


def reference(
    op: str,
    left: pl.DataFrame,
    right: pl.DataFrame | None,
    cols: tuple[str, str, str] = COLUMNS,
) -> pl.DataFrame:
    """polars-bio result for an operation, in the normalized schema."""
    c = list(cols)
    _reset_pb_context()
    if op == "merge":
        result = pb.merge(left, cols=c)
    elif op in ("overlap", "nearest", "coverage", "subtract"):
        result = getattr(pb, op)(left, right, cols1=c, cols2=c)
    else:
        raise ValueError(f"unknown operation {op!r}")
    return rename_polars_bio(op, result.collect(), tuple(cols))


def _names(op: str, cols: tuple[str, str, str]) -> dict[str, str]:
    """Column names of a polars-bio result -> the normalized schema."""
    c, s, e = cols
    if op in ("overlap", "nearest"):
        names = {
            f"{c}_1": "chrom_1", f"{s}_1": "start_1", f"{e}_1": "end_1",
            f"{c}_2": "chrom_2", f"{s}_2": "start_2", f"{e}_2": "end_2",
        }
        if op == "nearest":
            names["distance"] = "distance"
        return names
    names = {c: "chrom", s: "start", e: "end"}
    if op == "coverage":
        names["coverage"] = "coverage"
    elif op == "merge":
        names["n_intervals"] = "n_intervals"
    return names


def rename_polars_bio(op: str, df: pl.DataFrame, pb_cols: tuple[str, str, str]) -> pl.DataFrame:
    """A polars-bio result -> the columns of the normalized schema, in OUTPUT_COLUMNS order."""
    names = _names(op, pb_cols)
    missing = [src for src in names if src not in df.columns]
    if missing:
        raise KeyError(f"{op}: polars-bio result lacks columns {missing}; has {df.columns}")
    return df.select([pl.col(src).alias(dst) for src, dst in names.items()])
