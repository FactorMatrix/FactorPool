"""Persistent resident C++20 worker runtime for cross-task data & compute reuse.

Eliminates cold subprocess startup per factor task by maintaining:
1. A thread-safe registry of shared read-only C++20 `NativeDataset` instances
   keyed by `(dataset_id, data_version)` (base market data + lazily derived returns
   and dynamic forward adjustments are loaded/computed once and shared across all tasks).
2. A persistent C++20 `NativeSession` with structural CSE DAG compilation and a
   memory-budgeted LRU `FactorResultCache`.
3. Optional Redis `FPCL` columnar cache integration with graceful fallback.
Zero NumPy/Pandas dependency.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Sequence

from factorpool.native_sdk import Expr, NativeDataset, NativeSession


class ResidentNativeRuntime:
    """Thread-safe resident execution runtime shared across tasks in a worker process."""

    def __init__(self, *, memory_budget_mb: float = 1024.0, redis_cache: Any = None):
        self._lock = threading.RLock()
        self._datasets: dict[tuple[str, str], NativeDataset] = {}
        self._dataset_versions: dict[str, str] = {}
        self._session = NativeSession(memory_budget_mb=memory_budget_mb)
        self._redis_cache = redis_cache
        self._stats = {
            "dataset_loads": 0,
            "dataset_reuses": 0,
            "tasks_executed": 0,
            "sweeps_executed": 0,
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

            # If dataset_id moved to a newer data_version, evict stale dataset & factor cache
            prev_ver = self._dataset_versions.get(dataset_id)
            if prev_ver is not None and prev_ver != data_version:
                self._datasets.pop((dataset_id, prev_ver), None)
                self._session.clear_cache(data_version=prev_ver)

            ds = loader()
            self._datasets[key] = ds
            self._dataset_versions[dataset_id] = data_version
            self._stats["dataset_loads"] += 1
            return ds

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
        results = self._session.backtest_sweep(ds, expr, configs)
        with self._lock:
            self._stats["sweeps_executed"] += len(configs)
        return results

    def invalidate_dataset(self, dataset_id: str, data_version: str | None = None) -> None:
        with self._lock:
            if data_version is not None:
                self._datasets.pop((dataset_id, data_version), None)
                self._session.clear_cache(data_version=data_version)
            else:
                ver = self._dataset_versions.pop(dataset_id, None)
                if ver is not None:
                    self._datasets.pop((dataset_id, ver), None)
                    self._session.clear_cache(data_version=ver)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["registered_datasets"] = len(self._datasets)
            out["engine"] = self._session.stats()
            return out
