"""The operations of the package and the columns of their results.

The result columns are those of the normalized schema, the same as in the genomics-engines-bench
harness (its `bench/ops.py`); the module produces them from the kernels' columns
(`normalized_columns` of genomics-interval-kernels)."""

from __future__ import annotations

OPS = ("overlap", "nearest", "coverage", "merge", "subtract")
UNARY_OPS = frozenset({"merge"})

#: Default names of the interval columns in the input files.
DEFAULT_INPUT_COLUMNS = ("contig", "pos_start", "pos_end")

#: Result columns in the normalized schema, in this order.
OUTPUT_COLUMNS: dict[str, tuple[str, ...]] = {
    "overlap": ("chrom_1", "start_1", "end_1", "chrom_2", "start_2", "end_2"),
    "nearest": ("chrom_1", "start_1", "end_1", "chrom_2", "start_2", "end_2", "distance"),
    "coverage": ("chrom", "start", "end", "coverage"),
    "merge": ("chrom", "start", "end", "n_intervals"),
    "subtract": ("chrom", "start", "end"),
}
