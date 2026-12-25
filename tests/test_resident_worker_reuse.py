"""Tests for Stage 5: ResidentNativeRuntime cross-task data, CSE, and factor cache reuse."""
from __future__ import annotations

from factorpool.native_sdk import NativeDataset, field, ts
from services.worker_service.resident_runner import ResidentNativeRuntime


def test_resident_worker_reuses_dataset_and_factor_cache_across_tasks():
    rt = ResidentNativeRuntime(memory_budget_mb=64.0)
    load_calls = 0

    def loader():
        nonlocal load_calls
        load_calls += 1
        T, N = 50, 8
        return NativeDataset.from_dense(
            list(range(T)),
            [f"S{i:02d}" for i in range(N)],
            {
                "close": [10.0 + 0.05 * t + 0.2 * s for t in range(T) for s in range(N)],
                "prev_close": [10.0 + 0.05 * max(0, t - 1) + 0.2 * s for t in range(T) for s in range(N)],
            },
            dataset_id="cn_daily",
            data_version="v1",
        )

    c = field("close")
    f1 = (c - ts.mean(c, 10)) / (ts.mean(c, 10) + 1e-12)
    f2 = (c - ts.mean(c, 10)) * 2.0
    cfg = {"delay": 1, "decay": 0, "neutralization": "NONE", "truncation": 0.2, "groups": 4}

    # Task 1: loads dataset once, computes f1 & f2 with CSE (ts_mean executed once)
    r1 = rt.run_task_batch("cn_daily", "v1", loader, [f1, f2], cfg)
    assert len(r1) == 2
    assert load_calls == 1

    # Task 2: sweeps 10 backtest configs on f1 -> 0 dataset reloads, 0 factor recomputations!
    sweep_cfgs = [
        {"delay": 1 + (k % 2), "decay": k % 4, "neutralization": "NONE", "truncation": 0.2, "groups": 4}
        for k in range(10)
    ]
    r2 = rt.run_backtest_sweep("cn_daily", "v1", loader, f1, sweep_cfgs)
    assert len(r2) == 10
    assert load_calls == 1

    st = rt.stats()
    assert st["dataset_loads"] == 1
    assert st["dataset_reuses"] == 1
    assert st["engine"]["ts_node_execs"] == 1
    assert st["engine"]["factor_cache_hits"] >= 1
    assert st["engine"]["backtest_runs"] == 12

    # Version bump automatically evicts stale v1 dataset & cache
    def loader_v2():
        nonlocal load_calls
        load_calls += 1
        T, N = 50, 8
        return NativeDataset.from_dense(
            list(range(T)),
            [f"S{i:02d}" for i in range(N)],
            {
                "close": [20.0 + 0.05 * t + 0.2 * s for t in range(T) for s in range(N)],
                "prev_close": [20.0 + 0.05 * max(0, t - 1) + 0.2 * s for t in range(T) for s in range(N)],
            },
            dataset_id="cn_daily",
            data_version="v2",
        )

    _ = rt.run_task_batch("cn_daily", "v2", loader_v2, [f1], cfg)
    assert load_calls == 2
    assert rt.stats()["registered_datasets"] == 1
