"""A local Sail server and a Spark Connect session — for tests and one-off scripts."""

from __future__ import annotations

import os
from contextlib import contextmanager


def sail_env(parallelism: int) -> dict[str, str]:
    """SAIL_* variables of a server with parallelism P: local-cluster mode, P workers of one task
    slot each, execution parallelism P and batches of 65,536 rows - the settings of the
    genomics-engines-bench harness (bench/runners/sail_server.py)."""
    return {
        "SAIL_MODE": "local-cluster",
        "SAIL_CLUSTER__WORKER_INITIAL_COUNT": str(parallelism),
        "SAIL_CLUSTER__WORKER_TASK_SLOTS": "1",
        "SAIL_CLUSTER__WORKER_MAX_IDLE_TIME_SECS": "86400",
        "SAIL_EXECUTION__DEFAULT_PARALLELISM": str(parallelism),
        "SAIL_EXECUTION__BATCH_SIZE": "65536",
    }


@contextmanager
def local_session(parallelism: int | None = None):
    """A Sail server in this process and a Spark Connect session; both are stopped on exit.

    `parallelism`: P tasks at a time (`sail_env`); None - Sail's default local mode. The SAIL_*
    variables are set for the life of the server and restored afterwards.

    `.create()`, not `.getOrCreate()` — PySpark caches the session as a process-wide singleton
    and would return a dead session for the next server.
    """
    from pyspark.sql import SparkSession
    from pysail.spark import SparkConnectServer

    env = sail_env(parallelism) if parallelism is not None else {}
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        server = SparkConnectServer()
        server.start(background=True)
        ip, port = server.listening_address
        spark = SparkSession.builder.remote(f"sc://{ip}:{port}").create()
        try:
            yield spark
        finally:
            try:
                spark.stop()
            except Exception:
                pass
            server.stop()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
