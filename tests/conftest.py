"""Shared fixtures: a local Sail session, the test dataset and the polars-bio reference result."""

import os

# Without this, every polars-bio import waits ~270 s for an X server from DISPLAY (matplotlib
# backend selection). Set before importing anything that loads polars-bio; the Sail server runs
# in this process and child processes inherit the variable.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest


@pytest.fixture(scope="session")
def spark():
    """A local Sail server with a Spark Connect session, shared by the tests of a session."""
    from sail_genomics import local_session

    with local_session() as session:
        yield session


@pytest.fixture(scope="session")
def parquet_dirs(tmp_path_factory):
    """Test dataset in the databio-8p layout (tests/parquet_fixture.py): directories A and B."""
    from tests.parquet_fixture import FIXTURE_A, FIXTURE_B, write_parts

    root = tmp_path_factory.mktemp("parquet_fixture")
    return write_parts(FIXTURE_A, root / "a"), write_parts(FIXTURE_B, root / "b")


@pytest.fixture(scope="session")
def parquet_expected(parquet_dirs):
    """polars-bio result on the test dataset (tests/generic_oracle.py, columns of the normalised
    schema from sail_genomics.schema): operation -> row multiset."""
    from sail_genomics.schema import OPS, UNARY_OPS
    from tests.generic_oracle import read_intervals, reference
    from tests.rows import row_multiset

    a, b = (read_intervals(d) for d in parquet_dirs)
    return {
        op: row_multiset(op, reference(op, a, None if op in UNARY_OPS else b)) for op in OPS
    }


class SailServers:
    """Local Sail servers with a given parallelism (`local_session(P)`), one alive at a time: a
    test asking for another P stops the current server first."""

    def __init__(self):
        self._p = None
        self._context = None
        self._spark = None

    def __call__(self, parallelism: int):
        from sail_genomics import local_session

        if self._p != parallelism:
            self.close()
            self._context = local_session(parallelism)
            self._spark = self._context.__enter__()
            self._p = parallelism
        return self._spark

    def close(self):
        if self._context is not None:
            self._context.__exit__(None, None, None)
        self._p = self._context = self._spark = None


@pytest.fixture(scope="session")
def sail_at():
    """`sail_at(P)` -> a Spark session of a local Sail server with P parallel tasks
    (local-cluster mode, as in the benchmark harness)."""
    servers = SailServers()
    yield servers
    servers.close()


@pytest.fixture(scope="session")
def overlap_expected(parquet_dirs):
    """polars-bio overlap of A with B and of B with A: (df1, df2) -> row multiset."""
    from tests.generic_oracle import read_intervals, reference
    from tests.rows import row_multiset

    a, b = parquet_dirs
    frames = {a: read_intervals(a), b: read_intervals(b)}
    return {
        (x, y): row_multiset("overlap", reference("overlap", frames[x], frames[y]))
        for x, y in ((a, b), (b, a))
    }


@pytest.fixture(scope="session")
def large_dirs(tmp_path_factory):
    """Random intervals in the databio-8p layout: 8 files of 150,000 rows (the probe input) and
    2 files of 50,000 rows (the indexed input), chromosomes chr1-chr5, seed 7."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(7)
    root = tmp_path_factory.mktemp("large")

    def write(directory, files, rows):
        directory.mkdir()
        for i in range(files):
            start = rng.integers(0, 50_000_000, rows, dtype=np.int32)
            table = pa.table({
                "contig": pa.array([f"chr{c}" for c in rng.integers(1, 6, rows)], pa.string()),
                "pos_start": pa.array(start, pa.int32()),
                "pos_end": pa.array(start + rng.integers(1, 5_000, rows, dtype=np.int32), pa.int32()),
            })
            pq.write_table(table, directory / f"part-{i:05d}.parquet")
        return directory

    return write(root / "probe", 8, 150_000), write(root / "indexed", 2, 50_000)
