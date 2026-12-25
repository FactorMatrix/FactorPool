"""Round 5 tests: Real production Worker.execute() wired to ResidentNativeRuntime
with cross-task dataset/CSE/LRU reuse and live C++20 POSIX RESP2 Redis read/write/invalidation.
"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from factorpool.native_io import NativeRedisFPCLCache
from services.worker_service.resident_runner import ResidentNativeRuntime
from services.worker_service.worker import Worker
from tests.test_round3_native_io_and_redis import _MiniResp2Server


class _FakeTaskClient:
    def __init__(self):
        self.timeout = 3.0
        self.completed = []
        self.failed = []
        self.logs_sent = []

    def heartbeat(self, task):
        return {"status": "RUNNING", "lease_seconds": 30}

    def logs(self, task, text):
        self.logs_sent.append((task["task_id"], text))

    def complete(self, task, result, receipt):
        self.completed.append((task["task_id"], result, receipt))
        return {"status": "SUCCEEDED"}

    def fail(self, task, status, error):
        self.failed.append((task["task_id"], status, error))


class _FakeDataClient:
    def upload_values(self, task_id, attempt, lease_token, path, count, cancelled=None):
        raw = Path(path).read_bytes()
        return {"count": count, "sha256": hashlib.sha256(raw).hexdigest()}

    def close(self):
        pass


class _ForbidSubprocessManager:
    """Fails the test if Worker falls back to cold subprocess execution for a native task."""

    def run(self, *args, **kwargs):
        raise AssertionError("ProcessManager.run should NOT be called for native_expr tasks")


def _write_parquet(path: Path, n_days: int = 20, n_syms: int = 6):
    d0 = date(2024, 1, 2)
    rows_d, rows_s, rows_c, rows_v = [], [], [], []
    for t in range(n_days):
        d = d0 + timedelta(days=t)
        for s in range(n_syms):
            rows_d.append(d)
            rows_s.append(f"00000{s}.SZ")
            rows_c.append(10.0 + 0.5 * s + 0.1 * t + ((t * 3 + s) % 5) * 0.2)
            rows_v.append(1000.0 + 100.0 * s + 10.0 * t)
    pq.write_table(
        pa.table(
            {
                "trading_date": pa.array(rows_d, type=pa.date32()),
                "instrument": pa.array(rows_s, type=pa.string()),
                "close": pa.array(rows_c, type=pa.float64()),
                "volume": pa.array(rows_v, type=pa.float64()),
            }
        ),
        str(path),
    )


def _make_task(task_id: str, parquet_path: Path, data_version: str, expr_ast: list):
    return {
        "task_id": task_id,
        "attempt": 1,
        "lease_token": f"tok-{task_id}",
        "lease_seconds": 30,
        "timeout_seconds": 30,
        "snapshot": {
            "execution_mode": "native_expr",
            "dataset_id": "fqdb_cn_daily",
            "data_version": data_version,
            "parquet_path": str(parquet_path),
            "fields": ["close", "volume"],
            "expr_ast": expr_ast,
            "sim_config": {
                "delay": 1,
                "decay": 2,
                "truncation": 0.1,
                "neutralization": "MARKET",
                "quantiles": 3,
                "horizons": [1],
            },
        },
    }


def test_production_worker_resident_reuse_and_live_redis(tmp_path):
    p = tmp_path / "cn_daily.parquet"
    _write_parquet(p)

    server = _MiniResp2Server()
    try:
        redis_cache = NativeRedisFPCLCache(host="127.0.0.1", port=server.port, timeout_ms=500)
        runtime = ResidentNativeRuntime(memory_budget_mb=128.0, redis_cache=redis_cache)
        client = _FakeTaskClient()
        worker = Worker(
            client=client,
            concurrency=1,
            root=tmp_path / "workroot",
            data_factory=_FakeDataClient,
            process_manager=_ForbidSubprocessManager(),
            resident_runtime=runtime,
        )

        expr_ast = ["cs_rank", ["ts_mean", ["field", "close"], 5]]

        # Task 1: cold dataset load + C++ compute + Redis write
        worker.execute(_make_task("task-1", p, "v20240120", expr_ast))
        assert not client.failed
        assert len(client.completed) == 1
        st1 = runtime.stats()
        assert st1["dataset_loads"] == 1
        assert st1["dataset_reuses"] == 0
        assert st1["redis_factor_writes"] == 1
        assert st1["engine"]["datasets_bytes"] > 0

        # Task 2: same dataset & version -> resident dataset reuse + Redis hit + LRU hit
        worker.execute(_make_task("task-2", p, "v20240120", expr_ast))
        assert not client.failed
        assert len(client.completed) == 2
        st2 = runtime.stats()
        assert st2["dataset_loads"] == 1
        assert st2["dataset_reuses"] == 1
        assert st2["redis_factor_hits"] == 1
        assert st2["engine"]["factor_cache_hits"] >= 1

        # Task 3: newer data_version -> auto-invalidate old version in C++ LRU & Redis
        worker.execute(_make_task("task-3", p, "v20240121", expr_ast))
        assert not client.failed
        assert len(client.completed) == 3
        st3 = runtime.stats()
        assert st3["dataset_loads"] == 2
        assert st3["redis_invalidations"] >= 1
        assert st3["redis_factor_writes"] == 2

        # Health endpoint exposes resident runtime telemetry
        health = worker.health()
        assert "resident_runtime" in health
        assert health["resident_runtime"]["tasks_executed"] == 3
    finally:
        server.close()


def test_production_worker_redis_down_graceful_fallback(tmp_path):
    p = tmp_path / "cn_daily_fallback.parquet"
    _write_parquet(p)

    dead_redis = NativeRedisFPCLCache(host="127.0.0.1", port=1, timeout_ms=30, failure_threshold=1)
    runtime = ResidentNativeRuntime(memory_budget_mb=64.0, redis_cache=dead_redis)
    client = _FakeTaskClient()
    worker = Worker(
        client=client,
        concurrency=1,
        root=tmp_path / "workroot_fb",
        data_factory=_FakeDataClient,
        process_manager=_ForbidSubprocessManager(),
        resident_runtime=runtime,
    )

    expr_ast = ["ts_mean", ["field", "close"], 3]
    worker.execute(_make_task("task-fb", p, "v1", expr_ast))
    assert not client.failed
    assert len(client.completed) == 1
    assert dead_redis.stats()["circuit_open"] is True
