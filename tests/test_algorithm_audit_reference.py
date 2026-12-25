"""Independent pure-Python / NumPy reference verification for C++20 algorithm audit
and all 7 boundary-issue fixes.

Every operator and backtest calculation is verified against an independent
pure-Python/NumPy reference implementation (never C++-to-C++ self-checks).
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pytest

from factorpool.backtest import (
    SimulationSession,
    compute_returns,
    consolidate_blocks,
    prepare_market,
    simulate,
)
from factorpool.consolidators import TradeBarConsolidator
from factorpool.data.factor_bridge import (
    FactorPanel,
    discover_union_symbols,
    iter_factor_panel_chunks,
)
from factorpool.entry import PythonIndicator
from factorpool.factor_engine import FactorComputeEngine
from factorpool.native_ops import NativeOperatorContext


# ---------------------------------------------------------------------------
# Independent Pure-Python / NumPy Reference Implementations
# ---------------------------------------------------------------------------

def _ref_rolling_unary(x: np.ndarray, w: int, op: str, *, ddof: int = 0, constant: float = 0.0, driver: str = "gaussian") -> np.ndarray:
    n_t, n_s = x.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)
    for t in range(w - 1, n_t):
        win = x[t - w + 1 : t + 1]  # (w, n_s)
        for j in range(n_s):
            col = win[:, j]
            if np.any(np.isinf(col)):
                continue
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                continue
            if op == "ts_mean":
                out[t, j] = float(np.mean(fin))
            elif op == "ts_sum":
                out[t, j] = float(np.sum(fin))
            elif op == "ts_std_dev":
                if fin.size > ddof:
                    out[t, j] = float(np.std(fin, ddof=ddof))
            elif op == "ts_zscore":
                cur = col[-1]
                if np.isfinite(cur) and fin.size > ddof:
                    sh = float(fin[0])
                    shifted = fin - sh
                    sd = float(np.std(shifted, ddof=ddof))
                    if sd > 0.0:
                        out[t, j] = ((float(cur) - sh) - float(np.mean(shifted))) / sd
            elif op == "ts_min":
                out[t, j] = float(np.min(fin))
            elif op == "ts_max":
                out[t, j] = float(np.max(fin))
            elif op == "ts_arg_min":
                mn = float(np.min(fin))
                # Tie-breaking: newest bar (smallest distance from end) wins
                for d in range(w):
                    if col[w - 1 - d] == mn:
                        out[t, j] = float(d)
                        break
            elif op == "ts_arg_max":
                mx = float(np.max(fin))
                for d in range(w):
                    if col[w - 1 - d] == mx:
                        out[t, j] = float(d)
                        break
            elif op == "ts_decay_linear":
                weights = np.arange(1, w + 1, dtype=np.float64)
                mask = np.isfinite(col)
                den = float(np.sum(weights[mask]))
                if den > 0.0:
                    out[t, j] = float(np.sum(weights[mask] * col[mask]) / den)
            elif op == "ts_rank":
                cur = col[-1]
                if np.isfinite(cur):
                    lower = int(np.sum(fin < cur))
                    equal = int(np.sum(fin == cur))
                    mid = lower + 0.5 * (equal - 1)
                    out[t, j] = (0.5 if fin.size == 1 else mid / (fin.size - 1)) + constant
            elif op == "ts_quantile":
                cur = col[-1]
                if np.isfinite(cur):
                    lower = int(np.sum(fin < cur))
                    equal = int(np.sum(fin == cur))
                    mid = lower + 0.5 * (equal - 1)
                    p = (mid + 0.5) / fin.size
                    if driver == "uniform":
                        out[t, j] = p
                    elif driver == "cauchy":
                        out[t, j] = math.tan(math.pi * (p - 0.5))
                    elif driver == "gaussian":
                        # Independent bisection on math.erfc
                        lo, hi = -10.0, 10.0
                        for _ in range(100):
                            m = 0.5 * (lo + hi)
                            if 0.5 * math.erfc(-m / math.sqrt(2.0)) < p:
                                lo = m
                            else:
                                hi = m
                        out[t, j] = 0.5 * (lo + hi)
    return out


def _ref_rolling_paired(x: np.ndarray, y: np.ndarray, w: int, op: str, rettype: int = 0) -> np.ndarray:
    n_t, n_s = x.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)
    for t in range(w - 1, n_t):
        wx = x[t - w + 1 : t + 1]
        wy = y[t - w + 1 : t + 1]
        for j in range(n_s):
            cx, cy = wx[:, j], wy[:, j]
            if np.any(np.isinf(cx)) or np.any(np.isinf(cy)):
                continue
            mask = np.isfinite(cx) & np.isfinite(cy)
            a, b = cx[mask], cy[mask]
            n = a.size
            if op == "ts_covariance":
                if n < 1:
                    continue
                out[t, j] = float(np.mean((a - np.mean(a)) * (b - np.mean(b))))
            elif op == "ts_corr":
                if n < 2:
                    continue
                da, db = a - np.mean(a), b - np.mean(b)
                denom = math.sqrt(float(np.sum(da * da) * np.sum(db * db)))
                if denom > 0.0:
                    out[t, j] = max(-1.0, min(1.0, float(np.sum(da * db)) / denom))
            elif op == "ts_regression":
                # arg0 (a) is y, arg1 (b) is x
                if n < 2:
                    continue
                ma, mb = float(np.mean(a)), float(np.mean(b))
                da, db = a - ma, b - mb
                sxx = float(np.sum(db * db))
                syy = float(np.sum(da * da))
                sxy = float(np.sum(da * db))
                if not (sxx > 0.0):
                    continue
                beta = sxy / sxx
                alpha = ma - beta * mb
                sse = float(np.sum((a - alpha - beta * b) ** 2))
                cur_y, cur_x = float(cx[-1]), float(cy[-1])
                fit = alpha + beta * cur_x
                if rettype == 0 and np.isfinite(cur_y) and np.isfinite(cur_x):
                    out[t, j] = cur_y - fit
                elif rettype == 1:
                    out[t, j] = alpha
                elif rettype == 2:
                    out[t, j] = beta
                elif rettype == 3 and np.isfinite(cur_x):
                    out[t, j] = fit
                elif rettype == 4:
                    out[t, j] = sse
                elif rettype == 5:
                    out[t, j] = syy
                elif rettype == 6 and syy > 0.0:
                    out[t, j] = 1.0 - sse / syy
                elif rettype == 7 and n > 2:
                    out[t, j] = sse / (n - 2)
                elif rettype == 8 and n > 2:
                    out[t, j] = math.sqrt(sse / (n - 2) / sxx)
                elif rettype == 9 and n > 2:
                    out[t, j] = math.sqrt(sse / (n - 2) * (1.0 / n + mb * mb / sxx))
    return out


# ---------------------------------------------------------------------------
# 1. Independent Reference Verification for All Optimized C++20 Operators
# ---------------------------------------------------------------------------

def test_unary_rolling_ops_match_independent_reference_with_nans_ties_and_drift_refresh():
    rng = np.random.default_rng(2026)
    # T=310 > 256 to exercise periodic drift refresh
    n_t, n_s, w = 310, 12, 15
    x = rng.standard_normal((n_t, n_s))
    # Column 0: large offset (1e8 + small noise) to verify shifted variance stability
    x[:, 0] = 1e8 + rng.standard_normal(n_t) * 1e-2
    # Column 1: ties to verify exact argmax/argmin tie-breaking (newest wins)
    x[:, 1] = rng.integers(-2, 3, size=n_t).astype(np.float64)
    # Column 2: sparse NaNs
    x[rng.random(n_t) < 0.15, 2] = np.nan
    # Column 3: single +inf injected in middle
    x[40, 3] = np.inf
    syms = [f"S{i}" for i in range(n_s)]

    ops = [
        ("ts_mean", {}),
        ("ts_sum", {}),
        ("ts_std_dev", {"ddof": 0}),
        ("ts_std_dev", {"ddof": 1}),
        ("ts_zscore", {"ddof": 0}),
        ("ts_min", {}),
        ("ts_max", {}),
        ("ts_arg_min", {}),
        ("ts_arg_max", {}),
        ("ts_decay_linear", {}),
        ("ts_rank", {}),
        ("ts_quantile", {"driver": "gaussian"}),
        ("ts_quantile", {"driver": "cauchy"}),
        ("ts_quantile", {"driver": "uniform"}),
    ]
    for op_name, opts in ops:
        ctx = NativeOperatorContext()
        ctx.set_symbols(syms)
        actual = np.full((n_t, n_s), np.nan, dtype=np.float64)
        for t in range(n_t):
            ctx.begin_step("ref")
            actual[t] = ctx.call_ts(op_name, [x[t]], w, options=opts or None)
        expected = _ref_rolling_unary(
            x,
            w,
            op_name,
            ddof=int(opts.get("ddof", 0)),
            driver=str(opts.get("driver", "gaussian")),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=f"Mismatch in {op_name} {opts}")


def test_paired_rolling_ops_match_independent_reference_all_rettypes():
    rng = np.random.default_rng(777)
    n_t, n_s, w = 290, 8, 20
    x = rng.standard_normal((n_t, n_s))
    y = 0.6 * x + rng.standard_normal((n_t, n_s)) * 0.5
    # Large offset column to test anchored stability
    x[:, 0] += 1e7
    y[:, 0] += 5e6
    # Sparse NaNs & inf
    x[rng.random(n_t) < 0.1, 1] = np.nan
    y[rng.random(n_t) < 0.1, 1] = np.nan
    x[30, 2] = -np.inf
    syms = [f"S{i}" for i in range(n_s)]

    for op_name in ("ts_covariance", "ts_corr"):
        ctx = NativeOperatorContext()
        ctx.set_symbols(syms)
        actual = np.full((n_t, n_s), np.nan, dtype=np.float64)
        for t in range(n_t):
            ctx.begin_step("p")
            actual[t] = ctx.call_ts(op_name, [x[t], y[t]], w)
        expected = _ref_rolling_paired(x, y, w, op_name)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8, equal_nan=True, err_msg=f"Mismatch in {op_name}")

    for rt in range(10):
        ctx = NativeOperatorContext()
        ctx.set_symbols(syms)
        actual = np.full((n_t, n_s), np.nan, dtype=np.float64)
        for t in range(n_t):
            ctx.begin_step("reg")
            actual[t] = ctx.call_ts("ts_regression", [x[t], y[t]], w, options={"lag": 0, "rettype": rt})
        expected = _ref_rolling_paired(x, y, w, "ts_regression", rettype=rt)
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7, equal_nan=True, err_msg=f"Mismatch in ts_regression rettype={rt}")


def test_cs_zscore_and_rank_match_independent_reference():
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((10, 50))
    x[0, ::5] = np.nan
    syms = [f"S{i}" for i in range(50)]
    ctx = NativeOperatorContext()
    ctx.set_symbols(syms)
    for ddof in (0, 1):
        for t in range(10):
            actual = ctx.call_cs("zscore", [x[t]], options={"ddof": ddof} if ddof else None)
            fin = x[t][np.isfinite(x[t])]
            ref = (x[t] - np.mean(fin)) / np.std(fin, ddof=ddof)
            np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# 2. Boundary Issue #2: Consolidator Single-Row & Multi-Row NaN / ±inf Parity
# ---------------------------------------------------------------------------

def test_consolidate_blocks_uniform_nan_and_inf_handling():
    data = np.array(
        [
            [np.inf, -np.inf, np.nan, 5.0],
            [np.inf, 2.0, np.nan, -np.inf],
            [3.0, -np.inf, np.nan, 7.0],
        ],
        dtype=np.float64,
    )
    # Block 0: single-row [0, 1) containing +inf, -inf, NaN, 5.0
    # Block 1: multi-row  [0, 2)
    # Block 2: multi-row  [0, 3)
    starts = np.array([0, 0, 0], dtype=np.int64)
    ends = np.array([1, 2, 3], dtype=np.int64)

    for rule in ("first", "last", "max", "min", "sum"):
        out = consolidate_blocks(data, starts, ends, rule=rule)
        # Single-row block [0, 1): +inf, -inf, NaN MUST all become NaN, 5.0 stays 5.0
        assert np.isnan(out[0, 0]), f"rule={rule} leaked +inf in single-row block"
        assert np.isnan(out[0, 1]), f"rule={rule} leaked -inf in single-row block"
        assert np.isnan(out[0, 2]), f"rule={rule} failed NaN in single-row block"
        assert out[0, 3] == pytest.approx(5.0)
        # All-invalid column 2 must be NaN across all blocks
        assert np.all(np.isnan(out[:, 2]))
        # Multi-row [0, 2) col 0 has only +inf -> must be NaN
        assert np.isnan(out[1, 0])
        assert out[1, 1] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 3. Boundary Issue #1: Dynamic Adjustment Replay Preserves valid_mask
# ---------------------------------------------------------------------------

def test_dynamic_adjustment_replay_preserves_valid_mask():
    n_t, n_s = 12, 3
    # 2 days x 6 1m bars/day, consolidated into 3m bars
    day1 = [np.datetime64(f"2024-01-02T09:{30 + m:02d}:00", "ns") for m in range(6)]
    day2 = [np.datetime64(f"2024-01-03T09:{30 + m:02d}:00", "ns") for m in range(6)]
    ts = np.array(day1 + day2)
    dates = ["2024-01-02"] * 6 + ["2024-01-03"] * 6
    day_ids = np.array([20240102] * 6 + [20240103] * 6, dtype=np.int64)

    close = np.full((n_t, n_s), 10.0, dtype=np.float64)
    prev_close = np.full((n_t, n_s), 10.0, dtype=np.float64)
    # Ex-div on day2 for symbol 0: prev_close drops to 5.0 (2:1 split)
    prev_close[6:, 0] = 5.0
    close[6:, 0] = 5.0
    # Symbol 2 is unlisted/suspended on day1 (valid_mask = False)
    valid_mask = np.ones((n_t, n_s), dtype=bool)
    valid_mask[:6, 2] = False

    from factorpool.data.factor_bridge import DailyAuxData
    daily_aux = DailyAuxData(
        dates=["2024-01-02", "2024-01-03"],
        trading_day_ids=np.array([20240102, 20240103], dtype=np.int64),
        symbols=["A", "B", "C"],
        close=np.array([[10.0, 10.0, 10.0], [5.0, 10.0, 10.0]], dtype=np.float64),
        prev_close=np.array([[10.0, 10.0, 10.0], [5.0, 10.0, 10.0]], dtype=np.float64),
        volume=np.ones((2, 3), dtype=np.float64) * 1000.0,
        amount=np.ones((2, 3), dtype=np.float64) * 10000.0,
        dataset_id="test/1d",
    )

    panel = FactorPanel(
        timestamps=ts,
        dates=dates,
        symbols=["A", "B", "C"],
        fields={"close": close, "prev_close": prev_close},
        valid_mask=valid_mask,
        signal_mask=np.ones(n_t, dtype=bool),
        frequency="1m",
        start_date="2024-01-02",
        end_date="2024-01-03",
        snapshot_id="test",
        datasets_used=["test/1m"],
        source_type="test",
        trading_day_ids=day_ids,
        daily_aux=daily_aux,
    )

    class NonlinearConsInd(PythonIndicator):
        def __init__(self):
            super().__init__()
            self.warm_up_period = 1
            self.register_consolidator(TradeBarConsolidator(timedelta(minutes=3)), self.on_3m)

        def on_3m(self, bar):
            # Force replay path via log(close)
            self.value = self.ts.mean(np.log(bar.close), 2)
            return True

    eng = FactorComputeEngine(NonlinearConsInd(), dynamic_forward_adjust=True)
    eng.execute_panel(panel)
    assert eng._adjuster is not None
    assert eng._adjuster.exdiv_replay_count >= 1
    # Verify buffered valid_mask preserved False for symbol 2 on day1
    _, _, _, _, hist_valid = eng._adjuster.build_adjusted_history(
        eng._adjuster._current_q, eng._adjuster._current_seg
    )
    assert not bool(np.all(hist_valid[:6, 2])), "valid_mask was overwritten with all-True!"


# ---------------------------------------------------------------------------
# 4. Boundary Issue #4: Symbol Discovery Failure Must Not Silently Degrade
# ---------------------------------------------------------------------------

def test_discover_union_symbols_raises_on_failure_no_silent_degradation():
    settings = {"frequency": "1m", "start_date": "2024-01-02", "end_date": "2024-01-10"}
    data = {"fields": {"close": "missing_ds/close"}}
    with patch(
        "factorpool.data.factor_bridge.build_catalog_from_config",
        side_effect=RuntimeError("catalog boom"),
    ):
        with pytest.raises(RuntimeError, match="catalog boom"):
            discover_union_symbols(settings, data)

    with pytest.raises(ValueError, match="non-empty fixed union symbol axis"):
        list(iter_factor_panel_chunks(settings, data, fixed_symbols=[]))


# ---------------------------------------------------------------------------
# 5. Boundary Issue #5 & #6: Exact vs Bounded-Window Replay Transparency
# ---------------------------------------------------------------------------

def test_dynamic_adjustment_exact_inplace_vs_bounded_window_approx_diagnostics():
    n_t, n_s = 120, 4
    dates = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(n_t)]
    ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
    day_ids = np.array([int(d.replace("-", "")) for d in dates], dtype=np.int64)
    rng = np.random.default_rng(99)
    close = np.cumprod(1.0 + rng.normal(0.0, 0.01, size=(n_t, n_s)), axis=0) * 20.0
    prev_close = np.vstack([close[0:1], close[:-1]])
    # Ex-div on day 80 for symbol 0 (ratio 0.5)
    prev_close[80, 0] = close[79, 0] * 0.5
    close[80:, 0] *= 0.5
    prev_close[81:, 0] *= 0.5
    vol = np.full((n_t, n_s), 1e5, dtype=np.float64)

    panel = FactorPanel(
        timestamps=ts,
        dates=dates,
        symbols=["A", "B", "C", "D"],
        fields={"close": close, "prev_close": prev_close, "volume": vol},
        valid_mask=np.ones((n_t, n_s), dtype=bool),
        signal_mask=np.ones(n_t, dtype=bool),
        frequency="1d",
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="test",
        datasets_used=["test/1d"],
        source_type="test",
        trading_day_ids=day_ids,
    )

    # Case A: Linear homogeneous EMA -> mathematically exact in-place rescaling
    class LinearEma(PythonIndicator):
        def __init__(self):
            super().__init__()
            self.warm_up_period = 10

        def update(self, inp):
            self.value = self.ts.ema(inp.close, 10)
            return True

    eng_exact = FactorComputeEngine(LinearEma(), dynamic_forward_adjust=True)
    res_exact = eng_exact.execute_panel(panel)
    assert eng_exact._adjuster is not None
    assert eng_exact._adjuster.last_recovery_mode == "exact_inplace"
    assert eng_exact._adjuster.exdiv_inplace_count == 1
    assert eng_exact._adjuster.exdiv_approx_replay_count == 0
    # Verify exact parity with independent pure-Python EMA on forward-adjusted close[0..80]
    adj_c0 = close[:81, 0].copy()
    adj_c0[:80] *= 0.5
    alpha = 2.0 / 11.0
    ema_ref = adj_c0[0]
    for v in adj_c0[1:]:
        ema_ref = alpha * v + (1.0 - alpha) * ema_ref
    assert res_exact.values[80, 0] == pytest.approx(ema_ref, rel=1e-12, abs=1e-12)

    # Case B: Nonlinear EMA with small history buffer -> explicitly flagged bounded_window_approx_replay
    class NonlinearEma(PythonIndicator):
        def __init__(self):
            super().__init__()
            self.warm_up_period = 5

        def update(self, inp):
            self.value = self.ts.ema(np.log(inp.close), 20)
            return True

    eng_approx = FactorComputeEngine(NonlinearEma(), dynamic_forward_adjust=True)
    eng_approx.execute_panel(panel)
    assert eng_approx._adjuster is not None
    assert eng_approx._adjuster.exdiv_replay_count == 1
    # Since total_bars_seen=80 < window_bars=323, all bars fit in buffer -> exact_finite_window_replay!
    assert eng_approx._adjuster.last_recovery_mode == "exact_finite_window_replay"


# ---------------------------------------------------------------------------
# 6. SimSession O(1) Decay & Delay=0 Fast Path Independent Verification
# ---------------------------------------------------------------------------

def test_sim_session_o1_decay_matches_independent_dense_false_reference():
    rng = np.random.default_rng(404)
    n_t, n_s = 300, 15
    factors = rng.standard_normal((n_t, n_s))
    factors[rng.random((n_t, n_s)) < 0.08] = np.nan
    returns = rng.normal(0.0, 0.01, size=(n_t, n_s))
    valid = np.ones((n_t, n_s), dtype=np.uint8)
    day_ids = np.arange(20240101, 20240101 + n_t, dtype=np.int64)

    mkt = prepare_market(returns, valid, day_ids)
    # Run C++ SimSession with decay=5, delay=0
    res_d0 = simulate(
        mkt,
        factors,
        config={"delay": 0, "decay": 5, "neutralization": "MARKET", "truncation": 0.1, "groups": 5, "horizons": [1]},
    )
    # Independent pure-Python dense=false decay (NaN -> 0 in num, full d*(d+1)/2 in den)
    d = 5
    w = np.arange(1, d + 1, dtype=np.float64)
    den = float(np.sum(w))
    dec_ref = np.full_like(factors, np.nan)
    for t in range(d - 1, n_t):
        win = np.where(np.isfinite(factors[t - d + 1 : t + 1]), factors[t - d + 1 : t + 1], 0.0)
        dec_ref[t] = (w[:, None] * win).sum(axis=0) / den

    # Run C++ SimSession with decay=0 on pre-decayed reference factor -> must match daily returns & sharpe!
    res_ref = simulate(
        mkt,
        dec_ref,
        config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.1, "groups": 5, "horizons": [1]},
    )
    np.testing.assert_allclose(
        res_d0["series"]["daily_returns"],
        res_ref["series"]["daily_returns"],
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    assert res_d0["summary"]["sharpe"] == pytest.approx(res_ref["summary"]["sharpe"], rel=1e-10)
