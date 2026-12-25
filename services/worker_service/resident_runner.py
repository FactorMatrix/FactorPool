"""Persistent resident C++20 worker runtime for cross-task data & compute reuse.

Wired directly into production `Worker.execute()` for declarative native factor tasks:
1. Thread-safe registry of shared read-only C++20 `NativeDataset` instances keyed by
   `(dataset_id, data_version)` tracked against the global C++20 memory budget.
2. Persistent C++20 `NativeSession` with structural CSE DAG compilation and a
   memory-budgeted LRU `FactorResultCache`.
3. Live C++20 POSIX RESP2 Redis cache integration (`NativeRedisFPCLCache`) supporting
   read-through, write-through, version-scoped invalidation, and circuit-breaker fallback.
Zero NumPy/Pandas dependency.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import _factorpool_native as _native
from factorpool.native_io import NativeRedisFPCLCache, load_fqdb_parquet_native
from factorpool.native_sdk import Expr, NativeDataset, NativeSession


class ResidentNativeRuntime:
    """Thread-safe resident execution runtime shared across tasks in a worker process."""

    def __init__(
        self,
        *,
        memory_budget_mb: float | None = None,
        redis_cache: Any = None,
    ):
        if memory_budget_mb is None:
            memory_budget_mb = float(os.getenv("FACTORPOOL_MEMORY_BUDGET_MB", "1024"))
        self._lock = threading.RLock()
        self._datasets: dict[tuple[str, str], NativeDataset] = {}
        self._dataset_versions: dict[str, str] = {}
        self._redis_keys_by_version: dict[str, set[str]] = {}
        self._session = NativeSession(memory_budget_mb=memory_budget_mb)
        if redis_cache is not None:
            self._redis_cache = redis_cache
        else:
            rhost = os.getenv("FACTORPOOL_REDIS_HOST", "").strip()
            rport = int(os.getenv("FACTORPOOL_REDIS_PORT", "6379"))
            self._redis_cache = (
                NativeRedisFPCLCache(host=rhost, port=rport) if rhost else None
            )
        self._stats = {
            "dataset_loads": 0,
            "dataset_reuses": 0,
            "tasks_executed": 0,
            "sweeps_executed": 0,
            "redis_factor_hits": 0,
            "redis_factor_writes": 0,
            "redis_invalidations": 0,
        }

    def get_or_load_dataset(
        self,
        dataset_id: str,
        data_version: str,
        loader: Callable[[], NativeDataset],
    ) -> NativeDataset:
        """Return an existing shared C++20 NativeDataset or load & register it once."""
        key = (dataset_id, data_version)
        with self._lock:
            existing = self._datasets.get(key)
            if existing is not None:
                self._stats["dataset_reuses"] += 1
                return existing

            prev_ver = self._dataset_versions.get(dataset_id)
            if prev_ver is not None and prev_ver != data_version:
                self._evict_version_locked(dataset_id, prev_ver)

            ds = loader()
            self._datasets[key] = ds
            self._dataset_versions[dataset_id] = data_version
            _native.native_engine_track_dataset(self._session._capsule, ds._capsule, remove=False)
            self._stats["dataset_loads"] += 1
            return ds

    def _evict_version_locked(self, dataset_id: str, data_version: str) -> None:
        old_ds = self._datasets.pop((dataset_id, data_version), None)
        if old_ds is not None:
            _native.native_engine_track_dataset(self._session._capsule, old_ds._capsule, remove=True)
        self._session.clear_cache(data_version=data_version)
        if self._redis_cache is not None:
            keys = self._redis_keys_by_version.pop(data_version, set())
            for rkey in keys:
                deleted = self._redis_cache.delete_key(rkey)
                self._stats["redis_invalidations"] += int(deleted)

    def _eval_with_redis(
        self, ds: NativeDataset, exprs: Sequence[Expr | Any]
    ) -> list[bytes]:
        """Evaluate batch through C++20 LRU + live Redis cache read/write/fallback."""
        asts = [e.ast if isinstance(e, Expr) else e for e in exprs]
        compiled = _native.native_engine_compile_keys(ds._capsule, asts)
        results: list[bytes | None] = [None] * len(asts)
        miss_indices: list[int] = []
        miss_asts: list[Any] = []
        rkeys: list[str] = []

        for idx, info in enumerate(compiled):
            ckey = info["cache_key"]
            rkey = (
                self._redis_cache.make_key(ds.info()["data_version"], "factor", ckey)
                if self._redis_cache is not None
                else ""
            )
            rkeys.append(rkey)
            if self._redis_cache is not None:
                cached_bytes = self._redis_cache.get_bytes(rkey)
                if cached_bytes is not None:
                    results[idx] = cached_bytes
                    with self._lock:
                        self._stats["redis_factor_hits"] += 1
                    continue
            miss_indices.append(idx)
            miss_asts.append(asts[idx])

        if miss_asts:
            computed = _native.native_engine_eval_batch(
                self._session._capsule, ds._capsule, miss_asts
            )
            data_version = ds.info()["data_version"]
            for local_i, raw in enumerate(computed):
                orig_i = miss_indices[local_i]
                results[orig_i] = raw
                if self._redis_cache is not None:
                    if self._redis_cache.set_bytes(rkeys[orig_i], raw):
                        with self._lock:
                            self._stats["redis_factor_writes"] += 1
                            self._redis_keys_by_version.setdefault(data_version, set()).add(
                                rkeys[orig_i]
                            )

        return [r for r in results if r is not None]

    def run_task_batch(
        self,
        dataset_id: str,
        data_version: str,
        loader: Callable[[], NativeDataset],
        exprs: Sequence[Expr | Any],
        configs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a batch of factor tasks sharing base data, derived returns, CSE DAG, and cache."""
        ds = self.get_or_load_dataset(dataset_id, data_version, loader)
        if self._redis_cache is not None:
            # Warm/populate Redis cache for computed factor matrices
            self._eval_with_redis(ds, exprs)
        results = self._session.backtest_batch(ds, exprs, configs)
        with self._lock:
            self._stats["tasks_executed"] += len(exprs)
        return results

    def run_backtest_sweep(
        self,
        dataset_id: str,
        data_version: str,
        loader: Callable[[], NativeDataset],
        expr: Expr | Any,
        configs: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Evaluate a factor once (or hit cache) and sweep K backtest parameter configs in C++20."""
        ds = self.get_or_load_dataset(dataset_id, data_version, loader)
        if self._redis_cache is not None:
            self._eval_with_redis(ds, [expr])
        results = self._session.backtest_sweep(ds, expr, configs)
        with self._lock:
            self._stats["sweeps_executed"] += len(configs)
        return results

    @staticmethod
    def can_execute_snapshot(snapshot: Mapping[str, Any]) -> bool:
        """Return True if a worker task snapshot is a declarative C++20 native task."""
        if not isinstance(snapshot, Mapping):
            return False
        return (
            snapshot.get("execution_mode") == "native_expr"
            and "expr_ast" in snapshot
            and isinstance(snapshot.get("parquet_path"), str)
        )

    def execute_native_snapshot(
        self, snapshot: Mapping[str, Any], directory: Path
    ) -> dict[str, Any]:
        """Execute a declarative native task in-process and publish Worker artifacts atomically."""
        started = time.perf_counter()
        dataset_id = str(snapshot.get("dataset_id", "fqdb"))
        data_version = str(snapshot.get("data_version", "v1"))
        parquet_path = str(snapshot["parquet_path"])
        fields = snapshot.get("fields")
        is_intraday = bool(snapshot.get("is_intraday", False))

        def _loader() -> NativeDataset:
            cap = load_fqdb_parquet_native(
                parquet_path,
                fields=fields,
                is_intraday=is_intraday,
                dataset_id=dataset_id,
                data_version=data_version,
            )
            return NativeDataset(cap)

        ds = self.get_or_load_dataset(dataset_id, data_version, _loader)
        expr_ast = _tupleize_ast(snapshot["expr_ast"])
        sim_config = dict(snapshot.get("sim_config") or {})

        factor_bytes = self._eval_with_redis(ds, [expr_ast])[0]
        bt_result = self._session.backtest_batch(ds, [expr_ast], sim_config)[0]
        with self._lock:
            self._stats["tasks_executed"] += 1

        # Atomically write values.matrix + values-ready.json + result.json matching Worker contract
        values_path = directory / "values.matrix"
        values_path.write_bytes(factor_bytes)
        sha256 = hashlib.sha256(factor_bytes).hexdigest()
        value_count = len(factor_bytes) // 8

        marker = {
            "version": 1,
            "artifact": "values.matrix",
            "value_count": value_count,
            "sha256": sha256,
        }
        tmp_marker = directory / "values-ready.json.tmp"
        tmp_marker.write_text(json.dumps(marker, ensure_ascii=False))
        os.replace(tmp_marker, directory / "values-ready.json")

        elapsed = time.perf_counter() - started
        result_payload = {
            "metadata": {
                "execution_mode": "resident_native_cpp20",
                "dataset_id": dataset_id,
                "data_version": data_version,
                "context_fingerprint": ds.info()["context_fingerprint"],
                "value_count": value_count,
                "value_artifact": {"count": value_count, "sha256": sha256},
                "stage_seconds": {"native_compute_and_backtest": elapsed},
            },
            "summary": bt_result.get("summary", {}),
            "diagnostics": {
                "ic": bt_result.get("ic", {}),
                "quantiles": bt_result.get("quantiles", {}),
                "runtime_stats": self.stats(),
            },
        }
        (directory / "result.json").write_text(
            json.dumps(result_payload, ensure_ascii=False, default=_json_default)
        )
        return result_payload

    def invalidate_dataset(self, dataset_id: str, data_version: str | None = None) -> None:
        with self._lock:
            if data_version is not None:
                self._evict_version_locked(dataset_id, data_version)
            else:
                ver = self._dataset_versions.pop(dataset_id, None)
                if ver is not None:
                    self._evict_version_locked(dataset_id, ver)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["registered_datasets"] = len(self._datasets)
            out["engine"] = self._session.stats()
            if self._redis_cache is not None and hasattr(self._redis_cache, "stats"):
                out["redis"] = self._redis_cache.stats()
            return out


def _tupleize_ast(node: Any) -> Any:
    """Convert JSON-deserialized list AST nodes back into C++ tuple AST nodes."""
    if isinstance(node, list):
        return tuple(_tupleize_ast(x) for x in node)
    return node


def _json_default(val: Any) -> Any:
    return str(val)
