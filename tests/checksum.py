"""Row-order-independent checksum of an operation result: the reference definition (pure Python,
row by row) for the oracles of the tests.

The definition is the one of `src/checksum.rs` in genomics-interval-kernels (the kernels compute
it in result mode A), also used by ballista-genomics and genomics-engines-bench:

- columns: `KEY_COLUMNS[op]` (tests/rows.py) - the columns `row_multiset` compares;
- value code: a chromosome column - CRC-32 (IEEE, `zlib.crc32`) of the UTF-8 text; a numeric
  column - the integer modulo 2^64; a missing value - 2^64 - 1;
- row hash: `mix64(sum_j M_j * code_j mod 2^64)`, M_j the constants below, mix64 the splitmix64
  finalizer;
- checksum: the sum of the row hashes modulo 2^64."""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Sequence

from tests.rows import KEY_COLUMNS

MASK = (1 << 64) - 1
NULL_CODE = MASK
MULTIPLIERS = (
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
    0x27D4EB2F165667C5,
    0x9E3779B97F4A7C15,
)
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB


def mix64(z: int) -> int:
    z = ((z ^ (z >> 30)) * _MIX1) & MASK
    z = ((z ^ (z >> 27)) * _MIX2) & MASK
    return z ^ (z >> 31)


def value_code(column: str, value) -> int:
    if value is None:
        return NULL_CODE
    if column.startswith("chrom"):
        return zlib.crc32(str(value).encode("utf-8"))
    return int(value) & MASK


def row_hash(op: str, row: Sequence) -> int:
    acc = 0
    for j, (column, value) in enumerate(zip(KEY_COLUMNS[op], row, strict=True)):
        acc = (acc + MULTIPLIERS[j] * value_code(column, value)) & MASK
    return mix64(acc)


def checksum_rows(op: str, rows: Iterable[Sequence]) -> int:
    """Checksum of rows in `KEY_COLUMNS[op]` order (e.g. `row_multiset(...).elements()`)."""
    total = 0
    for row in rows:
        total = (total + row_hash(op, row)) & MASK
    return total
