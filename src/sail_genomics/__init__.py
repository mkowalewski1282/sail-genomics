"""Genomic interval operations on Sail: the shared interval kernels in mapInArrow tasks.

Nothing imported here loads the polars-bio library or polars: the package is imported on the
data path of the server (`sail_genomics.udf`)."""

from sail_genomics.query import build_query, mode_a_totals, stream_tables
from sail_genomics.schema import OPS, OUTPUT_COLUMNS, UNARY_OPS
from sail_genomics.session import local_session

__all__ = ["build_query", "mode_a_totals", "stream_tables", "local_session", "OPS", "UNARY_OPS", "OUTPUT_COLUMNS"]
