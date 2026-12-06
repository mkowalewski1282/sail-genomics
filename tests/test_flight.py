"""Result mode `stream`: the tasks send their result over Arrow Flight (the transport of
genomics-interval-kernels, feature `flight`) to a receiver in the client process, while they
compute; Sail gets one summary row `{rows, checksum}` per task.

The receiver here follows the protocol of the transport (`flight_stream.rs` of the kernels): the
descriptor path is `[token as 16 hex digits, stream id]`, a complete stream ends with a message
that carries only the end marker as its `app_metadata`; a foreign token, a repeated stream id and
a stream without its end marker are refused."""

from __future__ import annotations

import re
import secrets
import socket
import threading
import time
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.flight as flight
import pyarrow.parquet as pq
import pytest

from sail_genomics import build_query, mode_a_totals, stream_tables
from sail_genomics.schema import OPS, UNARY_OPS
from tests.checksum import checksum_rows
from tests.rows import row_multiset

END_MARKER = b"ballista-genomics:end-of-stream"


class Receiver(flight.FlightServerBase):
    """Counts the rows of every stream of one run (token) and, with `keep_rows`, keeps their
    multiset; `delay_s` per batch makes it slower than the senders."""

    def __init__(self, op: str, token: int, delay_s: float = 0.0, keep_rows: bool = True):
        super().__init__("grpc://127.0.0.1:0")
        self.op, self.token, self.delay_s, self.keep_rows = op, token, delay_s, keep_rows
        self.rows = 0
        self.multiset: Counter = Counter()
        self.streams: dict[str, int] = {}
        self.errors: list[str] = []
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def _refuse(self, message: str) -> None:
        with self._lock:
            self.errors.append(message)
        raise flight.FlightServerError(message)

    def do_put(self, context, descriptor, reader, writer):
        token, stream = (part.decode() for part in descriptor.path)
        if int(token, 16) != self.token:
            self._refuse(f"foreign token {token}")
        with self._lock:
            duplicate = stream in self.streams
            self.streams.setdefault(stream, 0)
        if duplicate:
            self._refuse(f"duplicate stream {stream}")
        rows, ended, multiset = 0, False, Counter()
        for chunk in reader:
            if chunk.data is None:
                if chunk.app_metadata is not None and chunk.app_metadata.to_pybytes() == END_MARKER:
                    ended = True
                continue
            rows += chunk.data.num_rows
            if self.keep_rows:
                multiset.update(row_multiset(self.op, pa.Table.from_batches([chunk.data])))
            if self.delay_s:
                time.sleep(self.delay_s)
        if not ended:
            self._refuse(f"stream {stream} without its end marker")
        with self._lock:
            self.streams[stream] = rows
            self.rows += rows
            self.multiset.update(multiset)


def run_flight(spark, op, left, right=None, delay_s=0.0, keep_rows=True, **kwargs):
    """Runs `op` in result mode stream; returns (receiver, summary table)."""
    token = secrets.randbits(64)
    receiver = Receiver(op, token, delay_s, keep_rows)
    try:
        df = build_query(spark, op, left, right, result="stream", stream=(receiver.url, token), **kwargs)
        summary = pa.concat_tables(list(stream_tables(df)))
    finally:
        receiver.shutdown()
    return receiver, summary


@pytest.mark.parametrize("parallelism", [1, 2, 4])
@pytest.mark.parametrize("op", OPS)
def test_flight_rows_and_checksum_match_polars_bio(op, parallelism, sail_at, parquet_dirs, parquet_expected):
    a, b = parquet_dirs
    receiver, summary = run_flight(sail_at(parallelism), op, a, None if op in UNARY_OPS else b)
    assert receiver.errors == []
    expected = parquet_expected[op]
    assert receiver.multiset == expected
    assert checksum_rows(op, receiver.multiset.elements()) == checksum_rows(op, expected.elements())
    assert summary.column_names == ["rows", "checksum"]
    assert mode_a_totals(summary) == (receiver.rows, 0)
    assert summary.num_rows == (1 if op == "merge" else len(receiver.streams))


def test_flight_task_without_batches_sends_an_empty_complete_stream(sail_at, parquet_dirs, tmp_path):
    """Four probe files, one of them empty, P=4 (as test_overlap's empty partition): the task of
    the empty file gets no batches and sends an empty, complete stream."""
    from tests.generic_oracle import read_intervals, reference

    _, b = parquet_dirs
    probe = tmp_path / "probe"
    probe.mkdir()
    rng = np.random.default_rng(11)
    for i, rows in enumerate([100_000, 100_000, 100_000, 0]):
        on_chr1 = rng.random(rows) < 0.01
        contig = np.where(on_chr1, "chr1", "chrZ")
        start = np.where(on_chr1, rng.integers(0, 1_000, rows), rng.integers(0, 10_000_000, rows)).astype(np.int32)
        pq.write_table(
            pa.table({
                "contig": pa.array(contig.tolist(), pa.string()),
                "pos_start": pa.array(start, pa.int32()),
                "pos_end": pa.array(start + 10, pa.int32()),
            }),
            probe / f"part-{i:05d}.parquet",
        )
    receiver, summary = run_flight(sail_at(4), "overlap", probe, b, overlap_side="right")
    expected = row_multiset("overlap", reference("overlap", read_intervals(probe), read_intervals(b)))
    assert receiver.errors == []
    assert receiver.multiset == expected
    assert summary.num_rows == len(receiver.streams) == 4
    assert 0 in receiver.streams.values()


def test_flight_stream_ids_are_unique_per_task(sail_at, large_dirs):
    """Several tasks of one query in one server process (8 probe files, P=4) send streams with
    distinct ids `sail-genomics/<n>/0`; the receiver refuses a repeated id. Only counted (over a
    million rows)."""
    probe, indexed = large_dirs
    receiver, summary = run_flight(sail_at(4), "overlap", probe, indexed, keep_rows=False)
    assert receiver.errors == []
    assert len(receiver.streams) == summary.num_rows >= 2
    assert all(re.fullmatch(r"sail-genomics/\d+/0", stream) for stream in receiver.streams), receiver.streams
    assert mode_a_totals(summary)[0] == receiver.rows


def test_flight_unreachable_receiver_fails_the_query(sail_at, parquet_dirs):
    a, b = parquet_dirs
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    df = build_query(sail_at(2), "overlap", a, b, result="stream", stream=(f"grpc://127.0.0.1:{port}", 1))
    started = time.monotonic()
    with pytest.raises(Exception):
        list(stream_tables(df))
    assert time.monotonic() - started < 30


def test_flight_slow_receiver_backpressure(sail_at, large_dirs):
    """A receiver slower than the senders and a result larger than the HTTP/2 windows and the
    sender's channel: every row arrives, no task hangs. Only counted: the multiset of over a
    million rows would take about a gigabyte of the test process."""
    probe, indexed = large_dirs
    receiver, summary = run_flight(sail_at(2), "overlap", probe, indexed, delay_s=0.005, keep_rows=False)
    assert receiver.errors == []
    assert receiver.rows > 1_000_000
    assert mode_a_totals(summary)[0] == receiver.rows


def test_flight_merge_sends_from_the_final_phase_only(sail_at, parquet_dirs, parquet_expected):
    a, _ = parquet_dirs
    receiver, summary = run_flight(sail_at(4), "merge", a)
    assert receiver.errors == []
    assert len(receiver.streams) == 1
    assert summary.num_rows == 1
    assert receiver.multiset == parquet_expected["merge"]


def test_stream_result_requires_its_endpoint(sail_at, parquet_dirs):
    a, b = parquet_dirs
    with pytest.raises(ValueError):
        build_query(sail_at(1), "overlap", a, b, result="stream")
    with pytest.raises(ValueError):
        build_query(sail_at(1), "overlap", a, b, result="rows", stream=("grpc://127.0.0.1:1", 1))
