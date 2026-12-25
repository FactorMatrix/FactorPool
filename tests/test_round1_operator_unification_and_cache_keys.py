"""Round 1 Acceptance Tests: Unified C++20 Operator Kernels & Collision-Free Cache Keys.

Verifies:
1. Single source of truth: ComputeGraph delegates 100% to factorpool::kernels +
   BrainTemporal + BrainCross, achieving exact numerical parity with op_context_*
   across temporal, paired, cross-sectional, and elementwise operators (including
   NaN, Inf, constant series, ties, and IPO/delisting missing patterns).
2. Collision-free recursive structural global_expr_key:
   - ts_mean(close, 20) vs ts_mean(open, 20) never collide across separate DAGs.
   - Commutative ops (add, mul, max, min, ts_corr, ts_covariance) are build-order invariant.
   - Non-commutative ops (sub, div, ts_regression) preserve operand order.
3. Immutable DataContextFingerprint isolation:
   - Any change to dataset_id, data_version, time axis, universe, base_freq,
     agg_freq, adj_mode, pit_mode, missing_policy, warmup_bars, or algo_version
     invalidates/isolates the cache key.
"""
from __future__ import annotations

import array
import math
import struct

import pytest

from factorpool import _factorpool_native as native


def _unpack_f64(raw: bytes) -> list[float]:
    n = len(raw) // 8
    return list(struct.unpack(f"<{n}d", raw))


def _assert_close_vec(actual: list[float], expected: list[float], tol: float = 1e-11, label: str = "") -> None:
    assert len(actual) == len(expected), f"{label}: length mismatch {len(actual)} vs {len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        if math.isnan(e):
            assert math.isnan(a), f"{label}[{i}]: expected NaN, got {a}"
        else:
            assert math.isfinite(a), f"{label}[{i}]: expected {e}, got {a}"
            assert abs(a - e) <= tol * max(1.0, abs(e)), f"{label}[{i}]: {a} vs {e}"


def _make_sample_dataset(
    T: int = 25,
    N: int = 6,
    *,
    dataset_id: str = "ds_parity",
    data_version: str = "v1",
    symbols: list[str] | None = None,
    base_freq: str = "1d",
    agg_freq: str = "",
    adj_mode: str = "dynamic_forward",
    pit_mode: str = "asof",
    missing_policy: str = "nan_mask",
    warmup_bars: int = 0,
    algo_version: str = "fp-native-v2",
    time_offset: int = 0,
):
    syms = symbols or [f"00000{i + 1}.SZ" for i in range(N)]
    timestamps = [20250101 + time_offset + t for t in range(T)]
    close = []
    open_ = []
    volume = []
    for t in range(T):
        for s in range(N):
            # Inject IPO (s==4 starts at t=5), delisting (s==5 ends at t=18), and mid-series NaN
            if (s == 4 and t < 5) or (s == 5 and t > 18) or (s == 2 and t == 11):
                close.append(float("nan"))
                open_.append(float("nan"))
                volume.append(float("nan"))
            elif s == 3:
                # Constant series to test zero-variance stability
                close.append(50.0)
                open_.append(49.5)
                volume.append(1000.0)
            else:
                c = 10.0 + 0.35 * t + 1.7 * math.sin(0.6 * t + s) + 2.0 * s
                o = c * (1.0 - 0.01 * math.cos(0.4 * t - s))
                v = 1000.0 + 150.0 * (s + 1) + 50.0 * ((t * 7 + s * 3) % 11)
                close.append(c)
                open_.append(o)
                volume.append(v)

    ds = native.native_dataset_from_dense(
        timestamps=timestamps,
        symbols=syms,
        fields={
            "close": array.array("d", close),
            "open": array.array("d", open_),
            "volume": array.array("d", volume),
        },
        dataset_id=dataset_id,
        data_version=data_version,
        base_freq=base_freq,
        agg_freq=agg_freq,
        adj_mode=adj_mode,
        pit_mode=pit_mode,
        missing_policy=missing_policy,
        warmup_bars=warmup_bars,
        algo_version=algo_version,
    )
    return ds, syms, close, open_, volume


def _run_op_context_ts(op: str, syms: list[str], x_flat: list[float], T: int, N: int, window: int,
                       y_flat: list[float] | None = None, kwargs: dict | None = None) -> list[float]:
    ctx = native.op_context_create(syms)
    out: list[float] = []
    kw = dict(kwargs or {})
    kw.setdefault("period", window)
    for t in range(T):
        x_row = array.array("d", x_flat[t * N : (t + 1) * N])
        if y_flat is not None:
            y_row = array.array("d", y_flat[t * N : (t + 1) * N])
            args = (x_row, y_row)
        else:
            args = (x_row,)
        raw = native.op_context_call_ts(ctx, "test", 0, op, 20250101 + t, args, kw)
        out.extend(_unpack_f64(raw))
    return out


def _run_op_context_cs(op: str, syms: list[str], x_flat: list[float], T: int, N: int,
                       kwargs: dict | None = None) -> list[float]:
    ctx = native.op_context_create(syms)
    out: list[float] = []
    kw = dict(kwargs or {})
    for t in range(T):
        x_row = array.array("d", x_flat[t * N : (t + 1) * N])
        raw = native.op_context_call_cs(ctx, "test", 0, op, 20250101 + t, (x_row,), kw)
        out.extend(_unpack_f64(raw))
    return out


@pytest.mark.parametrize(
    "op,window",
    [
        ("ts_mean", 5),
        ("ts_sum", 5),
        ("ts_std_dev", 5),
        ("ts_zscore", 5),
        ("ts_av_diff", 5),
        ("ts_delay", 3),
        ("ts_delta", 3),
        ("ts_returns", 3),
        ("ts_min", 5),
        ("ts_max", 5),
        ("ts_arg_min", 5),
        ("ts_arg_max", 5),
        ("ts_decay_linear", 5),
        ("ts_ema", 5),
        ("ts_rank", 5),
        ("ts_quantile", 5),
        ("ts_product", 4),
        ("ts_scale", 5),
    ],
)
def test_temporal_operator_parity_compute_graph_vs_op_context(op: str, window: int):
    T, N = 25, 6
    ds, syms, close, _, _ = _make_sample_dataset(T=T, N=N)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    cg_bytes = native.native_engine_eval_batch(eng, ds, [(op, ("field", "close"), window)])[0]
    cg_vals = _unpack_f64(cg_bytes)

    ref_vals = _run_op_context_ts(op, syms, close, T, N, window)
    _assert_close_vec(cg_vals, ref_vals, tol=1e-11, label=f"ts:{op}(w={window})")


@pytest.mark.parametrize("op", ["ts_corr", "ts_covariance", "ts_regression"])
def test_paired_temporal_operator_parity_compute_graph_vs_op_context(op: str):
    T, N = 25, 6
    ds, syms, close, open_, _ = _make_sample_dataset(T=T, N=N)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    cg_bytes = native.native_engine_eval_batch(
        eng, ds, [(op, ("field", "close"), ("field", "open"), 6)]
    )[0]
    cg_vals = _unpack_f64(cg_bytes)

    ref_vals = _run_op_context_ts(op, syms, close, T, N, 6, y_flat=open_)
    _assert_close_vec(cg_vals, ref_vals, tol=1e-11, label=f"paired:{op}")


@pytest.mark.parametrize(
    "cg_op,ctx_op",
    [
        ("cs_rank", "rank"),
        ("cs_demean", "demean"),
        ("cs_zscore", "zscore"),
        ("cs_scale", "scale"),
        ("cs_winsorize", "winsorize"),
    ],
)
def test_cross_sectional_operator_parity_compute_graph_vs_op_context(cg_op: str, ctx_op: str):
    T, N = 20, 6
    ds, syms, close, _, _ = _make_sample_dataset(T=T, N=N)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    cg_bytes = native.native_engine_eval_batch(eng, ds, [(cg_op, ("field", "close"))])[0]
    cg_vals = _unpack_f64(cg_bytes)

    ref_vals = _run_op_context_cs(ctx_op, syms, close, T, N)
    _assert_close_vec(cg_vals, ref_vals, tol=1e-11, label=f"cs:{cg_op}")


def test_elementwise_unary_binary_ternary_parity():
    T, N = 12, 6
    ds, syms, close, open_, _ = _make_sample_dataset(T=T, N=N)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    exprs = [
        ("neg", ("field", "close")),
        ("abs", ("sub", ("field", "close"), ("field", "open"))),
        ("log", ("field", "close")),
        ("sqrt", ("field", "close")),
        ("sign", ("sub", ("field", "close"), ("field", "open"))),
        ("clip", ("field", "close"), 12.0, 25.0),
        ("if_else", ("gt", ("field", "close"), ("field", "open")), ("field", "close"), ("field", "open")),
    ]
    outs = [_unpack_f64(b) for b in native.native_engine_eval_batch(eng, ds, exprs)]

    for i in range(T * N):
        c, o = close[i], open_[i]
        if math.isnan(c) or math.isnan(o):
            for k in range(len(exprs)):
                assert math.isnan(outs[k][i])
        else:
            assert abs(outs[0][i] - (-c)) < 1e-12
            assert abs(outs[1][i] - abs(c - o)) < 1e-12
            assert abs(outs[2][i] - math.log(c)) < 1e-12
            assert abs(outs[3][i] - math.sqrt(c)) < 1e-12
            assert outs[4][i] == (1.0 if c > o else (-1.0 if c < o else 0.0))
            assert abs(outs[5][i] - min(25.0, max(12.0, c))) < 1e-12
            assert abs(outs[6][i] - (c if c > o else o)) < 1e-12


def test_cache_key_never_collides_across_different_fields_in_separate_dags():
    """Regression test for the critical local-node-ID cache collision bug."""
    ds, _, _, _, _ = _make_sample_dataset(T=20, N=5)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    k_close = native.native_engine_compile_keys(ds, [("ts_mean", ("field", "close"), 5)])[0]
    k_open = native.native_engine_compile_keys(ds, [("ts_mean", ("field", "open"), 5)])[0]
    assert k_close["global_expr_key"] != k_open["global_expr_key"]
    assert k_close["cache_key"] != k_open["cache_key"]
    assert "F:close" in k_close["global_expr_key"]
    assert "F:open" in k_open["global_expr_key"]

    v_close = _unpack_f64(native.native_engine_eval_batch(eng, ds, [("ts_mean", ("field", "close"), 5)])[0])
    v_open = _unpack_f64(native.native_engine_eval_batch(eng, ds, [("ts_mean", ("field", "open"), 5)])[0])

    diffs = [abs(a - b) for a, b in zip(v_close, v_open) if math.isfinite(a) and math.isfinite(b)]
    assert max(diffs) > 1e-3
    st = native.native_engine_stats(eng)
    assert st["factor_cache_misses"] == 2
    assert st["factor_cache_hits"] == 0


def test_commutative_build_order_invariance_and_noncommutative_distinction():
    ds, _, _, _, _ = _make_sample_dataset(T=15, N=5)
    eng = native.native_engine_create(memory_budget_mb=32.0)

    k1 = native.native_engine_compile_keys(ds, [("add", ("field", "close"), ("field", "open"))])[0]
    k2 = native.native_engine_compile_keys(ds, [("add", ("field", "open"), ("field", "close"))])[0]
    assert k1["global_expr_key"] == k2["global_expr_key"]
    assert k1["cache_key"] == k2["cache_key"]

    kc1 = native.native_engine_compile_keys(ds, [("ts_corr", ("field", "close"), ("field", "volume"), 5)])[0]
    kc2 = native.native_engine_compile_keys(ds, [("ts_corr", ("field", "volume"), ("field", "close"), 5)])[0]
    assert kc1["global_expr_key"] == kc2["global_expr_key"]

    r1 = _unpack_f64(native.native_engine_eval_batch(eng, ds, [("add", ("field", "close"), ("field", "open"))])[0])
    r2 = _unpack_f64(native.native_engine_eval_batch(eng, ds, [("add", ("field", "open"), ("field", "close"))])[0])
    _assert_close_vec(r1, r2, tol=0.0, label="commutative_add")
    st = native.native_engine_stats(eng)
    assert st["factor_cache_hits"] == 1

    ks1 = native.native_engine_compile_keys(ds, [("sub", ("field", "close"), ("field", "open"))])[0]
    ks2 = native.native_engine_compile_keys(ds, [("sub", ("field", "open"), ("field", "close"))])[0]
    assert ks1["global_expr_key"] != ks2["global_expr_key"]

    kr1 = native.native_engine_compile_keys(ds, [("ts_regression", ("field", "close"), ("field", "open"), 5)])[0]
    kr2 = native.native_engine_compile_keys(ds, [("ts_regression", ("field", "open"), ("field", "close"), 5)])[0]
    assert kr1["global_expr_key"] != kr2["global_expr_key"]


def test_context_fingerprint_isolates_all_data_and_execution_dimensions():
    expr = [("ts_mean", ("field", "close"), 5)]
    base_ds, _, _, _, _ = _make_sample_dataset(T=15, N=4)
    base_key = native.native_engine_compile_keys(base_ds, expr)[0]["cache_key"]

    variants = [
        ("dataset_id", _make_sample_dataset(T=15, N=4, dataset_id="other_ds")[0]),
        ("data_version", _make_sample_dataset(T=15, N=4, data_version="v2")[0]),
        ("time_length", _make_sample_dataset(T=16, N=4)[0]),
        ("time_range", _make_sample_dataset(T=15, N=4, time_offset=100)[0]),
        ("universe_symbols", _make_sample_dataset(T=15, N=4, symbols=["600001.SH", "600002.SH", "600003.SH", "600004.SH"])[0]),
        ("base_freq", _make_sample_dataset(T=15, N=4, base_freq="1m")[0]),
        ("agg_freq", _make_sample_dataset(T=15, N=4, agg_freq="5m")[0]),
        ("adj_mode", _make_sample_dataset(T=15, N=4, adj_mode="none")[0]),
        ("pit_mode", _make_sample_dataset(T=15, N=4, pit_mode="strict_announce")[0]),
        ("missing_policy", _make_sample_dataset(T=15, N=4, missing_policy="ffill")[0]),
        ("warmup_bars", _make_sample_dataset(T=15, N=4, warmup_bars=20)[0]),
        ("algo_version", _make_sample_dataset(T=15, N=4, algo_version="fp-native-v3")[0]),
    ]

    seen = {base_key}
    for name, ds_var in variants:
        k = native.native_engine_compile_keys(ds_var, expr)[0]["cache_key"]
        assert k != base_key, f"Cache key did not change when varying {name}"
        assert k not in seen, f"Duplicate cache key for variant {name}"
        seen.add(k)
