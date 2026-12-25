#!/usr/bin/env python3
"""Reproducible Algorithm Audit & Performance Benchmark Suite (Before/After).

Clearly separates:
  1. Single-operator C++ throughput (N x W x threads)
  2. Pure C++ SimSession / simulate_batch kernel vs Python overhead
  3. Full pipeline benchmarks (Synthetic Parquet / In-Memory; clearly tagged)
  4. Python cProfile hotspot profiling
"""
from __future__ import annotations

import argparse
import cProfile
import gc
import json
import os
import pstats
import resource
import sys
import tempfile
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "factorpool"))
sys.path.insert(0, str(ROOT / "shared"))

import _factorpool_native as native
from factorpool.backtest import (
    SimulationSession,
    compute_returns,
    consolidate_blocks,
    prepare_market,
    simulate,
    simulate_batch,
)
from factorpool.native_ops import NativeOperatorContext


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return peak_rss_mb()


def bench_single_operators(threads_list=(1, 2)) -> list[dict[str, Any]]:
    """Measure C++ OpContext single-operator throughput across N, W, threads."""
    rng = np.random.default_rng(42)
    configs = [
        (500, 400, 20),
        (500, 400, 60),
        (500, 400, 250),
        (5000, 200, 20),
        (5000, 200, 60),
        (5000, 200, 250),
    ]
    unary_ops = [
        ("ts_mean", {}),
        ("ts_std_dev", {}),
        ("ts_ema", {}),
        ("ts_min", {}),
        ("ts_max", {}),
        ("ts_arg_max", {}),
        ("ts_decay_linear", {}),
        ("ts_rank", {}),
        ("ts_quantile", {"driver": "gaussian"}),
    ]
    binary_ops = [
        ("ts_corr", {}),
        ("ts_covariance", {}),
        ("ts_regression", {"lag": 0, "rettype": 0}),
    ]
    cs_ops = [
        ("rank", {}),
        ("zscore", {}),
    ]

    results: list[dict[str, Any]] = []
    for n_threads in threads_list:
        os.environ["FACTORPOOL_THREADS"] = str(n_threads)
        for n_sym, n_t, w in configs:
            x = rng.standard_normal((n_t, n_sym)).astype(np.float64)
            y = rng.standard_normal((n_t, n_sym)).astype(np.float64)
            x[rng.random(x.shape) < 0.03] = np.nan
            y[rng.random(y.shape) < 0.03] = np.nan
            syms = [f"S{i}" for i in range(n_sym)]

            for op_name, kwargs in unary_ops:
                ctx = NativeOperatorContext()
                ctx.set_symbols(syms)
                ctx.begin_step("bench")
                ctx.call_ts(op_name, [x[0]], w, options=kwargs or None)
                t0 = time.perf_counter()
                for t in range(n_t):
                    ctx.begin_step("bench")
                    _ = ctx.call_ts(op_name, [x[t]], w, options=kwargs or None)
                dt = time.perf_counter() - t0
                results.append({
                    "op": op_name,
                    "n_sym": n_sym,
                    "n_t": n_t,
                    "window": w,
                    "threads": n_threads,
                    "elapsed_ms": round(dt * 1000.0, 2),
                    "mcells_per_sec": round((n_t * n_sym) / max(dt, 1e-9) / 1e6, 3),
                })

            for op_name, kwargs in binary_ops:
                ctx = NativeOperatorContext()
                ctx.set_symbols(syms)
                ctx.begin_step("bench")
                ctx.call_ts(op_name, [x[0], y[0]], w, options=kwargs or None)
                t0 = time.perf_counter()
                for t in range(n_t):
                    ctx.begin_step("bench")
                    _ = ctx.call_ts(op_name, [x[t], y[t]], w, options=kwargs or None)
                dt = time.perf_counter() - t0
                results.append({
                    "op": op_name,
                    "n_sym": n_sym,
                    "n_t": n_t,
                    "window": w,
                    "threads": n_threads,
                    "elapsed_ms": round(dt * 1000.0, 2),
                    "mcells_per_sec": round((n_t * n_sym) / max(dt, 1e-9) / 1e6, 3),
                })

            if w == 20:
                for op_name, kwargs in cs_ops:
                    ctx = NativeOperatorContext()
                    ctx.set_symbols(syms)
                    t0 = time.perf_counter()
                    for t in range(n_t):
                        _ = ctx.call_cs(op_name, [x[t]], options=kwargs or None)
                    dt = time.perf_counter() - t0
                    results.append({
                        "op": f"cs.{op_name}",
                        "n_sym": n_sym,
                        "n_t": n_t,
                        "window": 0,
                        "threads": n_threads,
                        "elapsed_ms": round(dt * 1000.0, 2),
                        "mcells_per_sec": round((n_t * n_sym) / max(dt, 1e-9) / 1e6, 3),
                    })
    return results


def bench_daily_5000x10y(n_sym: int = 5000, n_days: int = 2420) -> dict[str, Any]:
    """Synthetic Daily 5000 x 10y full stage breakdown."""
    os.environ["FACTORPOOL_THREADS"] = "2"
    rng = np.random.default_rng(1001)
    rss_start = current_rss_mb()

    # 1. Parquet I/O (1y measured, 10y linear scale)
    with tempfile.TemporaryDirectory() as td:
        pq_path = Path(td) / "daily_synth.parquet"
        t_io_days = min(242, n_days)
        sym_ids = np.tile(np.arange(n_sym, dtype=np.int32), t_io_days)
        day_ids_1y = np.repeat(np.arange(t_io_days, dtype=np.int32), n_sym)
        close_1y = (10.0 + rng.standard_normal(t_io_days * n_sym) * 0.5).astype(np.float64)
        vol_1y = (1e5 + np.abs(rng.standard_normal(t_io_days * n_sym)) * 1e4).astype(np.float64)
        tbl = pa.table({"day": day_ids_1y, "sym": sym_ids, "close": close_1y, "volume": vol_1y})
        pq.write_table(tbl, pq_path, compression="snappy")

        t0 = time.perf_counter()
        _ = pq.read_table(pq_path, columns=["day", "sym", "close", "volume"])
        t_read_1y = time.perf_counter() - t0
        t_read_10y_est = t_read_1y * (n_days / t_io_days)

    close = np.empty((n_days, n_sym), dtype=np.float64)
    prev_close = np.empty((n_days, n_sym), dtype=np.float64)
    volume = np.empty((n_days, n_sym), dtype=np.float64)
    rets_gen = rng.normal(0.0002, 0.02, size=(n_days, n_sym))
    close[0] = 20.0 + rng.uniform(0, 30, size=n_sym)
    prev_close[0] = close[0]
    for t in range(1, n_days):
        prev_close[t] = close[t - 1]
        close[t] = np.maximum(0.5, close[t - 1] * (1.0 + rets_gen[t]))
    volume[:] = 1e5 + np.abs(rng.normal(0, 2e4, size=(n_days, n_sym)))
    for ex_day in range(120, n_days, 240):
        ex_cols = np.arange(0, n_sym, 20)
        prev_close[ex_day, ex_cols] = close[ex_day - 1, ex_cols] * 0.95
    valid = np.ones((n_days, n_sym), dtype=np.uint8)
    valid[rng.random((n_days, n_sym)) < 0.02] = 0
    day_ids = np.arange(20160101, 20160101 + n_days, dtype=np.int64)

    # 2. Returns (C++20)
    t0 = time.perf_counter()
    ret_out = compute_returns(
        close,
        prev_close=prev_close,
        volume=volume,
        member=valid.astype(np.float64),
        trading_day_id=day_ids,
        mode="daily",
    )
    returns = ret_out["returns"]
    t_returns = time.perf_counter() - t0

    # 3. Dynamic forward adjustment (C++20 compute_adjustment + adjust_window)
    from factorpool.backtest import compute_adjustment, adjust_window
    t0 = time.perf_counter()
    adj_meta = compute_adjustment(day_ids, close, prev_close=prev_close, volume=volume, member=valid.astype(np.float64))
    q_mat = adj_meta["q"]
    seg_mat = adj_meta["segment"]
    adj_close = adjust_window(close, q_mat, q_mat[-1], seg_mat, seg_mat[-1], inverse=False)
    adj_vol = adjust_window(volume, q_mat, q_mat[-1], seg_mat, seg_mat[-1], inverse=True)
    ex_count = int(np.sum(np.any(np.isfinite(adj_meta["factor"]) & (np.abs(adj_meta["factor"] - 1.0) > 1e-6), axis=1)))
    t_adj = time.perf_counter() - t0

    # 4. Factor compute: composite C++ OpContext
    t0 = time.perf_counter()
    ctx = NativeOperatorContext()
    ctx.set_symbols([f"S{i}" for i in range(n_sym)])
    factor = np.empty((n_days, n_sym), dtype=np.float64)
    for t in range(n_days):
        ctx.begin_step("f")
        m = ctx.call_ts("ts_mean", [adj_close[t]], 20)
        sd = ctx.call_ts("ts_std_dev", [adj_close[t]], 20)
        z = (adj_close[t] - m) / np.where(sd > 1e-12, sd, np.nan)
        dec = ctx.call_ts("ts_decay_linear", [z], 10)
        factor[t] = ctx.call_cs("rank", [dec])
    t_compute = time.perf_counter() - t0

    # 5. Portfolio Simulation + Full IC/RankIC/Groups/Metrics (C++20)
    t0 = time.perf_counter()
    mkt = prepare_market(returns, valid, day_ids)
    res = simulate(
        mkt,
        factor,
        config={
            "delay": 1,
            "decay": 5,
            "neutralization": "MARKET",
            "truncation": 0.05,
            "groups": 5,
            "horizons": [1, 5, 10],
            "annual_days": 242,
        },
    )
    t_sim_metrics = time.perf_counter() - t0

    # 6. Export Parquet (1y slice)
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "factor_out.parquet"
        t0 = time.perf_counter()
        pq.write_table(
            pa.table({"val": factor[-min(242, n_days):].ravel()}),
            out_path,
            compression="snappy",
        )
        t_export_1y = time.perf_counter() - t0

    perf = res.get("performance", {})
    ic_summary = res.get("analysis", {}).get("ic", {})
    del close, prev_close, volume, adj_close, adj_vol, returns, factor, valid, mkt
    gc.collect()

    return {
        "scenario": "daily_5000x10y_synthetic",
        "n_sym": n_sym,
        "n_days": n_days,
        "ex_div_days": ex_count,
        "t_parquet_read_1y_s": round(t_read_1y, 3),
        "t_parquet_read_10y_est_s": round(t_read_10y_est, 3),
        "t_returns_s": round(t_returns, 3),
        "t_dynamic_adj_s": round(t_adj, 3),
        "t_factor_compute_s": round(t_compute, 3),
        "t_sim_and_metrics_s": round(t_sim_metrics, 3),
        "t_export_1y_s": round(t_export_1y, 3),
        "t_total_core_s": round(t_returns + t_adj + t_compute + t_sim_metrics, 3),
        "rss_before_mb": round(rss_start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "sharpe": perf.get("sharpe"),
        "ic_mean": ic_summary.get("mean"),
    }


def bench_minute_streaming(n_sym: int = 5000, n_days: int = 21, bars_per_day: int = 240, chunk_days: int = 5) -> dict[str, Any]:
    """Synthetic 1m streaming chunked benchmark (1mo = 21d = 5040 bars x 5000 syms)."""
    os.environ["FACTORPOOL_THREADS"] = "2"
    rng = np.random.default_rng(2002)
    rss_start = current_rss_mb()

    ctx = NativeOperatorContext()
    ctx.set_symbols([f"S{i}" for i in range(n_sym)])
    sess = SimulationSession(
        n_sym,
        config={
            "delay": 0,
            "decay": 5,
            "neutralization": "MARKET",
            "truncation": 0.05,
            "groups": 5,
            "horizons": [1],
            "annual_days": 242,
        },
    )

    t_ret_total = 0.0
    t_comp_total = 0.0
    t_sim_total = 0.0
    t_cons_total = 0.0
    max_rss = rss_start
    total_bars = 0
    carry_close = None
    carry_day = None
    carry_miss = None

    for d0 in range(0, n_days, chunk_days):
        cd = min(chunk_days, n_days - d0)
        cbars = cd * bars_per_day
        total_bars += cbars
        close = (20.0 + rng.standard_normal((cbars, n_sym)) * 0.2).astype(np.float64)
        prev_close = np.roll(close, 1, axis=0)
        prev_close[0] = close[0]
        vol = (1e4 + np.abs(rng.standard_normal((cbars, n_sym))) * 1e3).astype(np.float64)
        valid = np.ones((cbars, n_sym), dtype=np.uint8)
        day_ids = np.repeat(np.arange(20250101 + d0, 20250101 + d0 + cd, dtype=np.int64), bars_per_day)

        t0 = time.perf_counter()
        ret_out = compute_returns(
            close,
            prev_close=prev_close,
            volume=vol,
            member=valid.astype(np.float64),
            trading_day_id=day_ids,
            mode="intraday",
            carry_last_close=carry_close,
            carry_last_day_id=carry_day,
            carry_prev_missing=carry_miss,
        )
        rets = ret_out["returns"]
        carry_close = ret_out["carry_last_close"]
        carry_day = ret_out["carry_last_day_id"]
        carry_miss = ret_out["carry_prev_missing"]
        t_ret_total += time.perf_counter() - t0

        block_starts = np.arange(0, cbars, 5, dtype=np.int64)
        block_ends = np.minimum(block_starts + 5, cbars).astype(np.int64)
        t0 = time.perf_counter()
        _ = consolidate_blocks(close, block_starts, block_ends, rule="last")
        t_cons_total += time.perf_counter() - t0

        t0 = time.perf_counter()
        fac = np.empty((cbars, n_sym), dtype=np.float64)
        for t in range(cbars):
            ctx.begin_step("m")
            m = ctx.call_ts("ts_mean", [close[t]], 20)
            fac[t] = close[t] - m
        t_comp_total += time.perf_counter() - t0

        t0 = time.perf_counter()
        cmkt = prepare_market(rets, valid, day_ids)
        sess.step(cmkt, fac)
        t_sim_total += time.perf_counter() - t0
        max_rss = max(max_rss, current_rss_mb())
        del close, prev_close, vol, valid, rets, fac, cmkt

    t0 = time.perf_counter()
    res = sess.finalize()
    t_sim_total += time.perf_counter() - t0
    gc.collect()

    return {
        "scenario": f"minute_1m_{n_sym}x{n_days}d_chunk{chunk_days}d_synthetic",
        "n_sym": n_sym,
        "n_days": n_days,
        "total_bars": total_bars,
        "t_returns_s": round(t_ret_total, 3),
        "t_consolidate_1m_to_5m_s": round(t_cons_total, 3),
        "t_factor_compute_s": round(t_comp_total, 3),
        "t_sim_and_metrics_s": round(t_sim_total, 3),
        "t_total_core_s": round(t_ret_total + t_comp_total + t_sim_total, 3),
        "rss_before_mb": round(rss_start, 1),
        "max_chunk_rss_mb": round(max_rss, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "ic_mean": res.get("analysis", {}).get("ic", {}).get("mean"),
    }


def bench_batch_100_factors_and_sweep(n_sym: int = 5000, n_days: int = 2420, n_factors: int = 100) -> dict[str, Any]:
    """Batch 100 independent factors + 12-combo parameter sweep sharing one PreparedMarket."""
    os.environ["FACTORPOOL_THREADS"] = "2"
    rng = np.random.default_rng(3003)
    returns = rng.normal(0.0002, 0.02, size=(n_days, n_sym)).astype(np.float64)
    valid = np.ones((n_days, n_sym), dtype=np.uint8)
    day_ids = np.arange(20160101, 20160101 + n_days, dtype=np.int64)
    mkt = prepare_market(returns, valid, day_ids)

    # Generate 10 chunks of 10 factors (100 independent factors total) so RAM stays bounded (~1.2 GB)
    bases = [rng.standard_normal((n_days, n_sym)).astype(np.float64) for _ in range(4)]
    cfg = {
        "delay": 1,
        "decay": 0,
        "neutralization": "MARKET",
        "truncation": 0.05,
        "groups": 5,
        "horizons": [1],
        "annual_days": 242,
    }
    t0 = time.perf_counter()
    batch_sz = 10
    for b0 in range(0, n_factors, batch_sz):
        batch_facs = []
        for k in range(b0, min(n_factors, b0 + batch_sz)):
            w0 = (k % 7 + 1) * 0.1
            w1 = ((k // 7) % 5 + 1) * 0.1
            batch_facs.append(bases[k % 4] * w0 + bases[(k + 1) % 4] * w1)
        _ = simulate_batch(mkt, batch_facs, configs=cfg)
        del batch_facs
    t_batch_100 = time.perf_counter() - t0

    # Parameter sweep: 12 combos on single shared factor & PreparedMarket
    shared_fac = bases[0]
    sweep_cfgs = [
        {
            "delay": d,
            "decay": dec,
            "neutralization": "MARKET",
            "truncation": cap,
            "groups": 5,
            "horizons": [1],
            "annual_days": 242,
        }
        for d in (0, 1)
        for dec in (0, 5, 10)
        for cap in (0.0, 0.05)
    ]
    t0 = time.perf_counter()
    _ = simulate_batch(mkt, [shared_fac] * len(sweep_cfgs), configs=sweep_cfgs)
    t_sweep_12 = time.perf_counter() - t0

    del bases, returns, valid, mkt
    gc.collect()

    return {
        "scenario": "batch_100_and_sweep_12_5000x10y_synthetic",
        "n_sym": n_sym,
        "n_days": n_days,
        "n_factors": n_factors,
        "t_batch_100_s": round(t_batch_100, 3),
        "t_per_factor_ms": round(t_batch_100 * 1000.0 / n_factors, 2),
        "t_sweep_12_s": round(t_sweep_12, 3),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


def run_profile_hotspots() -> str:
    """Run cProfile on a representative daily factor + sim workload."""
    pr = cProfile.Profile()
    pr.enable()
    bench_daily_5000x10y(n_sym=2000, n_days=500)
    pr.disable()
    s = StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    ps.print_stats(20)
    return s.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "All benchmarks use synthetic data; sandbox has no real FQDB production Parquet.",
    }
    print("[1/4] Benchmarking single operators...", flush=True)
    out["single_operators"] = bench_single_operators(threads_list=(1, 2))
    print("[2/4] Benchmarking Daily 5000x10y...", flush=True)
    out["daily_5000x10y"] = bench_daily_5000x10y()
    print("[3/4] Benchmarking Minute 1m 5000x1mo streaming...", flush=True)
    out["minute_1m_5000x1mo"] = bench_minute_streaming(n_sym=5000, n_days=21, bars_per_day=240, chunk_days=5)
    print("[4/4] Benchmarking Batch 100 factors & 12-combo sweep (5000x10y)...", flush=True)
    out["batch_100_and_sweep"] = bench_batch_100_factors_and_sweep()
    if not args.skip_profile:
        print("[Profile] Running cProfile hotspot check...", flush=True)
        out["profile_top20"] = run_profile_hotspots()

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
