"""Comprehensive tests for Stages 3 & 4: C++20 full-native data store, CSE DAG, reuse, and zero-NumPy execution."""
from __future__ import annotations

import array
import math
import subprocess
import sys

import pytest

from factorpool import Expr, NativeDataset, NativeSession, cs, field, ts
from services.data_service.redis_cache import DTYPE_F64, decode_columnar_block


def test_zero_numpy_pandas_end_to_end_subprocess():
    """Verify full C++20 data load, PIT, consolidation, CSE compute, and backtest run with NumPy/Pandas blocked."""
    code = r"""
import sys, math, array
for pkg in ("numpy", "pandas", "scipy", "polars"):
    sys.modules[pkg] = None
sys.path.insert(0, "src")
from factorpool import NativeDataset, NativeSession, field, ts, cs

# 1. Long-table ingestion (unsorted, with duplicates)
ts_col = [20250103, 20250102, 20250102, 20250103, 20250104, 20250104, 20250105, 20250105, 20250106, 20250106]
sym_col = ["B", "A", "B", "A", "A", "B", "A", "B", "A", "B"]
close_col = [21.0, 10.0, 20.0, 10.5, 11.0, 20.5, 10.8, 21.5, 11.2, 22.0]
prev_col = [20.0, 9.8, 19.5, 10.0, 10.5, 21.0, 11.0, 20.5, 10.8, 21.5]
vol_col = [100.0, 200.0, 150.0, 0.0, 220.0, 180.0, 210.0, 190.0, 230.0, 170.0]

ds = NativeDataset.from_long_table(
    ts_col, sym_col,
    {"close": close_col, "prev_close": prev_col, "volume": vol_col},
    dataset_id="cn_daily", data_version="v20250106",
)
info = ds.info()
assert info["n_times"] == 5 and info["n_symbols"] == 2

# 2. Returns check: daily close/prev_close - 1 and volume==0 -> 0.0 no-trade return
rets = ds.returns_array()
# Row 0 (20250102), sym A (idx 0): 10.0 / 9.8 - 1
assert math.isclose(rets[0], 10.0 / 9.8 - 1.0, rel_tol=1e-12)
# Row 1 (20250103), sym A (idx 2): volume==0 -> 0.0
assert rets[2] == 0.0
# Row 1 (20250103), sym B (idx 3): 21.0 / 20.0 - 1 = 0.05
assert math.isclose(rets[3], 0.05, rel_tol=1e-12)
assert ds.info()["returns_compute_count"] == 1

# 3. PIT financial as-of alignment (zero lookahead!)
ds.attach_pit(
    "eps",
    available_times=[20250103, 20250105, 20250102],
    symbols=["A", "A", "B"],
    values=[1.5, 2.0, 3.0],
)
eps = ds.field_array("eps")
# A at 20250102 (before 20250103 available_time): must be NaN (no lookahead!)
assert math.isnan(eps[0])
# A at 20250103, 20250104: 1.5; at 20250105, 20250106: 2.0
assert eps[2] == 1.5 and eps[4] == 1.5 and eps[6] == 2.0 and eps[8] == 2.0
# B at all dates >= 20250102: 3.0
assert all(eps[2*t + 1] == 3.0 for t in range(5))

# 4. Multi-frequency consolidation
ds_cons = ds.consolidate([0, 0, 1, 1, 2])
assert ds_cons.info()["n_times"] == 3 and ds_cons.info()["n_symbols"] == 2
cons_vol = ds_cons.field_array("volume")
# Bucket 0 (t=0,1) sym A: 200 + 0 = 200; sym B: 150 + 100 = 250
assert cons_vol[0] == 200.0 and cons_vol[1] == 250.0

# 5. CSE DAG compute + backtest sweep without NumPy/Pandas
sess = NativeSession(memory_budget_mb=64.0)
c = field("close")
m3 = ts.mean(c, 3)
exprs = [(c - m3) * (1.0 + 0.1 * k) for k in range(10)]
cfg = {"delay": 1, "decay": 0, "neutralization": "NONE", "truncation": 0.5, "groups": 2}
results = sess.backtest_batch(ds, exprs, cfg)
assert len(results) == 10
st = sess.stats()
assert st["ts_node_execs"] == 1, f"Expected 1 CSE ts_mean execution, got {st}"
assert st["cse_dedup_saved"] >= 9

# 6. Sweep 5 configs on same factor -> 0 recomputation (cache hit!)
sweep_cfgs = [{"delay": 1, "decay": d, "neutralization": "NONE", "truncation": 0.5, "groups": 2} for d in range(5)]
sweep_res = sess.backtest_sweep(ds, exprs[0], sweep_cfgs)
assert len(sweep_res) == 5
st2 = sess.stats()
assert st2["ts_node_execs"] == 1
assert st2["factor_cache_hits"] >= 1
print("ZERO_NUMPY_E2E_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Zero-NumPy E2E failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "ZERO_NUMPY_E2E_OK" in proc.stdout


def test_cse_dedup_100_shared_factors_and_cache_invalidation():
    T, N = 60, 10
    timestamps = list(range(T))
    symbols = [f"S{i:02d}" for i in range(N)]
    close = [10.0 + 0.1 * t + 0.5 * s for t in range(T) for s in range(N)]
    prev = [10.0 + 0.1 * max(0, t - 1) + 0.5 * s for t in range(T) for s in range(N)]

    ds_v1 = NativeDataset.from_dense(
        timestamps, symbols, {"close": close, "prev_close": prev},
        dataset_id="mkt", data_version="v1",
    )
    sess = NativeSession(memory_budget_mb=32.0)

    c = field("close")
    shared_m20 = ts.mean(c, 20)
    exprs = [cs.rank((c - shared_m20) * (1.0 + 0.01 * k)) for k in range(100)]

    vals = sess.eval_batch(ds_v1, exprs, as_arrays=True)
    assert len(vals) == 100
    st = sess.stats()
    assert st["ts_node_execs"] == 1, f"Shared ts_mean(close, 20) must execute strictly once, got {st['ts_node_execs']}"
    assert st["factor_cache_misses"] == 100
    assert st["factor_cache_entries"] == 100

    # Re-evaluating on same data_version hits cache 100% (0 new ts_node_execs)
    _ = sess.eval_batch(ds_v1, exprs, as_arrays=False)
    st2 = sess.stats()
    assert st2["ts_node_execs"] == 1
    assert st2["factor_cache_hits"] == 100

    # New data_version invalidates/misses cleanly (no stale values)
    ds_v2 = NativeDataset.from_dense(
        timestamps, symbols, {"close": [x * 2.0 for x in close], "prev_close": prev},
        dataset_id="mkt", data_version="v2",
    )
    _ = sess.eval_batch(ds_v2, [exprs[0]], as_arrays=False)
    st3 = sess.stats()
    assert st3["ts_node_execs"] == 2
    assert sess.clear_cache(data_version="v1") == 100
    assert sess.stats()["factor_cache_entries"] == 1


def test_lru_memory_budget_eviction_and_fpcl_roundtrip():
    T, N = 200, 50  # 10,000 doubles = 80,000 bytes (~0.076 MB) per factor
    timestamps = list(range(T))
    symbols = [f"S{i:03d}" for i in range(N)]
    close = [10.0 + 0.01 * t + 0.1 * s for t in range(T) for s in range(N)]
    ds = NativeDataset.from_dense(timestamps, symbols, {"close": close})

    # Export FPCL binary frame directly from C++20 and verify compatibility with Redis cache decoder
    frame = ds.export_fpcl("close")
    dtype, count, raw = decode_columnar_block(frame, verify_crc=True)
    assert dtype == DTYPE_F64 and count == T * N
    arr = array.array("d")
    arr.frombytes(raw)
    assert math.isclose(arr[0], close[0]) and math.isclose(arr[-1], close[-1])

    # Tiny memory budget (~0.2 MB -> holds at most 2 factors of 80 KB each)
    sess = NativeSession(memory_budget_mb=0.2)
    c = field("close")
    exprs = [ts.mean(c, 5 + k) for k in range(6)]
    _ = sess.eval_batch(ds, exprs, as_arrays=False)
    st = sess.stats()
    assert st["cache_evictions"] >= 3
    assert st["factor_cache_bytes"] <= st["memory_budget_bytes"]


def test_intraday_returns_first_minute_and_subsequent_minutes():
    # 2 days x 2 minutes/day, 1 symbol
    timestamps = [1001, 1002, 2001, 2002]
    day_ids = [1, 1, 2, 2]
    symbols = ["A"]
    close = [10.2, 10.5, 11.0, 10.8]
    # Daily prev_close provided on first minute of each day (day1: 10.0, day2: 10.5)
    prev_close = [10.0, float("nan"), 10.5, float("nan")]
    ds = NativeDataset.from_dense(
        timestamps, symbols, {"close": close, "prev_close": prev_close},
        trading_day_ids=day_ids, is_intraday=True,
    )
    rets = ds.returns_array()
    assert math.isclose(rets[0], 10.2 / 10.0 - 1.0, rel_tol=1e-12)
    assert math.isclose(rets[1], 10.5 / 10.2 - 1.0, rel_tol=1e-12)
    assert math.isclose(rets[2], 11.0 / 10.5 - 1.0, rel_tol=1e-12)
    assert math.isclose(rets[3], 10.8 / 11.0 - 1.0, rel_tol=1e-12)
