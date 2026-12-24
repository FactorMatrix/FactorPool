#!/usr/bin/env python3
"""Isolated-process performance benchmark suite for the unified C++20 backtest kernel.

Each scenario runs in a fresh Python subprocess so Peak RSS (ru_maxrss) is strictly
isolated. All benchmarks use deterministic [SYNTHETIC DATA] when real FQDB Parquet
files are absent from the host environment.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _run_scenario(name: str) -> dict[str, Any]:
    from factorpool import _factorpool_native as _native
    from factorpool.backtest import (
        SimulationSession,
        prepare_market,
        simulate,
        simulate_batch,
    )

    rng = np.random.default_rng(20261224)

    if name == "1_daily_5000x10y_vs_legacy":
        n_t, n_s = 2420, 5000
        returns = np.ascontiguousarray(rng.normal(0.0002, 0.02, size=(n_t, n_s)), dtype=np.float64)
        factors = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(n_t, dtype=np.int64)
        pub = np.ones(n_t, dtype=np.uint8)
        sig = np.ones(n_t, dtype=np.uint8)

        # New C++20 unified backtest kernel
        t0 = time.perf_counter()
        mkt = prepare_market(returns, valid, day_ids)
        t_prep = time.perf_counter() - t0

        # 1a) New C++20 alpha-only (no groups, no IC)
        t1a = time.perf_counter()
        simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False},
        )
        t_new_alpha = time.perf_counter() - t1a

        # 1b) New C++20 alpha + 5 groups (apples-to-apples with legacy portfolio_report)
        t1b = time.perf_counter()
        res_new = simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 5, "compute_ic": False},
        )
        t_new_g5 = time.perf_counter() - t1b

        # 1c) New C++20 alpha + 5 groups + IC/RankIC
        t1c = time.perf_counter()
        simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 5, "compute_ic": True},
        )
        t_new_full = time.perf_counter() - t1c

        # Legacy C++ daily path: alpha_targets + prepare_research + portfolio_report (+ analyze for IC)
        t2 = time.perf_counter()
        members_bool = valid.astype(bool)
        at_res = _native.alpha_targets(factors, members_bool, "MARKET", 0.05, [], False, None)
        weights = at_res["targets"]
        terminal_rows = np.full(n_s, -1, dtype=np.int64)
        prepared = _native.prepare_research(factors, returns, members_bool, weights, terminal_rows)
        res_legacy = _native.portfolio_report(prepared, 5, 1, 252)
        t_legacy_g5 = time.perf_counter() - t2
        _native.analyze(prepared, 5, 3, 1, 1, 1)
        t_legacy_full = time.perf_counter() - t2

        cells = n_t * n_s
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "shape": f"{n_t}x{n_s}",
            "prep_sec": round(t_prep, 4),
            "new_alpha_only_sec": round(t_new_alpha, 4),
            "new_g5_sec": round(t_new_g5, 4),
            "legacy_g5_sec": round(t_legacy_g5, 4),
            "speedup_g5_vs_legacy": round(t_legacy_g5 / max(t_new_g5, 1e-9), 2),
            "new_full_with_ic_sec": round(t_new_full, 4),
            "legacy_full_with_ic_sec": round(t_legacy_full, 4),
            "alpha_throughput_mcells_per_sec": round((cells / 1e6) / max(t_new_alpha, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "sharpe": round(float(res_new["summary"]["sharpe"]), 4),
            "legacy_days": int(len(res_legacy["daily_indices"])) if isinstance(res_legacy, dict) else 0,
        }

    if name == "2_minute_5000x1mo":
        n_days, bars_per_day, n_s = 21, 240, 5000
        n_t = n_days * bars_per_day  # 5,040
        chunk_days = 7
        chunk_bars = chunk_days * bars_per_day  # 1,680
        ret_chunk = np.ascontiguousarray(rng.normal(0.0, 0.001, size=(chunk_bars, n_s)), dtype=np.float64)
        fac_chunk = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(chunk_bars, n_s)), dtype=np.float64)
        valid_chunk = np.ones((chunk_bars, n_s), dtype=np.uint8)
        pub_chunk = (np.arange(chunk_bars) % 5 == 0).astype(np.uint8)  # 5m rebalance cadence
        sig_chunk = np.ones(chunk_bars, dtype=np.uint8)

        cfg = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}
        t0 = time.perf_counter()
        sess = SimulationSession(n_s, cfg)
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            cm = prepare_market(ret_chunk, valid_chunk, d_ids)
            sess.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
        res = sess.finalize()
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (reused 7d chunk buffers)",
            "shape": f"{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res["summary"]["trading_days"]),
            "rebalance_count": int(res["diagnostics"]["rebalance_count"]),
        }

    if name == "3_minute_5000x1y":
        n_days, bars_per_day, n_s = 242, 240, 5000
        n_t = n_days * bars_per_day  # 58,080
        chunk_days = 11
        chunk_bars = chunk_days * bars_per_day  # 2,640
        ret_chunk = np.ascontiguousarray(rng.normal(0.0, 0.001, size=(chunk_bars, n_s)), dtype=np.float64)
        fac_chunk = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(chunk_bars, n_s)), dtype=np.float64)
        valid_chunk = np.ones((chunk_bars, n_s), dtype=np.uint8)
        pub_chunk = (np.arange(chunk_bars) % 5 == 0).astype(np.uint8)
        sig_chunk = np.ones(chunk_bars, dtype=np.uint8)

        cfg = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}
        t0 = time.perf_counter()
        sess = SimulationSession(n_s, cfg)
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            cm = prepare_market(ret_chunk, valid_chunk, d_ids)
            sess.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
        res = sess.finalize()
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (reused 11d chunk buffers)",
            "shape": f"{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res["summary"]["trading_days"]),
            "rebalance_count": int(res["diagnostics"]["rebalance_count"]),
        }

    if name == "4_minute_5000x10y_streaming":
        n_days, bars_per_day, n_s = 2420, 240, 5000
        n_t = n_days * bars_per_day  # 580,800 (~2.904B stock-bars)
        chunk_days = 20
        chunk_bars = chunk_days * bars_per_day  # 4,800
        ret_chunk = np.ascontiguousarray(rng.normal(0.0, 0.001, size=(chunk_bars, n_s)), dtype=np.float64)
        fac_chunk = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(chunk_bars, n_s)), dtype=np.float64)
        valid_chunk = np.ones((chunk_bars, n_s), dtype=np.uint8)
        pub_chunk = (np.arange(chunk_bars) % 30 == 0).astype(np.uint8)  # 30m rebalance cadence
        sig_chunk = np.ones(chunk_bars, dtype=np.uint8)

        cfg = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}
        t0 = time.perf_counter()
        sess = SimulationSession(n_s, cfg)
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            cm = prepare_market(ret_chunk, valid_chunk, d_ids)
            sess.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
        res = sess.finalize()
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (reused 20d chunk buffers, 121 chunks)",
            "shape": f"{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res["summary"]["trading_days"]),
            "rebalance_count": int(res["diagnostics"]["rebalance_count"]),
        }

    if name == "5_agg5m_5000x10y":
        n_days, bars_per_day, n_s = 2420, 48, 5000
        n_t = n_days * bars_per_day  # 116,160
        chunk_days = 110
        chunk_bars = chunk_days * bars_per_day  # 5,280
        ret_chunk = np.ascontiguousarray(rng.normal(0.0, 0.002, size=(chunk_bars, n_s)), dtype=np.float64)
        fac_chunk = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(chunk_bars, n_s)), dtype=np.float64)
        valid_chunk = np.ones((chunk_bars, n_s), dtype=np.uint8)
        pub_chunk = np.ones(chunk_bars, dtype=np.uint8)
        sig_chunk = np.ones(chunk_bars, dtype=np.uint8)

        cfg = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}
        t0 = time.perf_counter()
        sess = SimulationSession(n_s, cfg)
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            cm = prepare_market(ret_chunk, valid_chunk, d_ids)
            sess.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
        res = sess.finalize()
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (reused 110d chunk buffers, 22 chunks)",
            "shape": f"{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res["summary"]["trading_days"]),
            "rebalance_count": int(res["diagnostics"]["rebalance_count"]),
        }

    if name == "6_batch_100factors_5000x10y":
        n_t, n_s = 2420, 5000
        returns = np.ascontiguousarray(rng.normal(0.0002, 0.02, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(n_t, dtype=np.int64)
        mkt = prepare_market(returns, valid, day_ids)

        # Keep memory bounded on 7.8 GiB host: allocate 20 distinct factor matrices (~1.93 GB)
        # and execute 5 parallel batch calls of 20 = 100 full 5000x2420 factor backtests sharing mkt.
        batch_size = 20
        n_waves = 5
        factors_wave = [
            np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
            for _ in range(batch_size)
        ]
        cfg = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": True}
        t0 = time.perf_counter()
        total_done = 0
        for _ in range(n_waves):
            res_list = simulate_batch(mkt, factors_wave, configs=cfg)
            total_done += len(res_list)
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (100 factors in 5x20 parallel waves sharing 1 PreparedMarket)",
            "shape": f"100x{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "sec_per_factor": round(elapsed / total_done, 4),
            "throughput_mcells_per_sec": round((total_done * n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "factors_completed": total_done,
        }

    if name == "7_param_sweep_24configs_reuse":
        n_t, n_s = 2420, 5000
        returns = np.ascontiguousarray(rng.normal(0.0002, 0.02, size=(n_t, n_s)), dtype=np.float64)
        factors = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(n_t, dtype=np.int64)
        mkt = prepare_market(returns, valid, day_ids)

        configs = [
            {"delay": d, "decay": k, "neutralization": "MARKET", "truncation": tr, "groups": 0, "compute_ic": False}
            for d in (0, 1, 2)
            for k in (0, 3, 5, 10)
            for tr in (0.0, 0.05)
        ]
        t0 = time.perf_counter()
        results = simulate_batch(mkt, [factors] * len(configs), configs=configs)
        elapsed = time.perf_counter() - t0
        return {
            "scenario": name,
            "data_source": "SYNTHETIC (24 configs reusing 1 factor & 1 PreparedMarket)",
            "shape": f"24x{n_t}x{n_s}",
            "elapsed_sec": round(elapsed, 4),
            "sec_per_config": round(elapsed / len(configs), 4),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "configs_completed": len(results),
        }

    if name == "8_streaming_chunk_size_comparison":
        n_t, n_s = 2420, 5000
        returns = np.ascontiguousarray(rng.normal(0.0002, 0.02, size=(n_t, n_s)), dtype=np.float64)
        factors = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(n_t, dtype=np.int64)
        cfg = {"delay": 1, "decay": 5, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}

        timings = {}
        sharpes = {}
        for chunk in (242, 605, 1210, 2420):
            t0 = time.perf_counter()
            sess = SimulationSession(n_s, cfg)
            for start in range(0, n_t, chunk):
                end = min(n_t, start + chunk)
                cm = prepare_market(returns[start:end], valid[start:end], day_ids[start:end])
                sess.step(cm, factors[start:end])
            r = sess.finalize()
            timings[str(chunk)] = round(time.perf_counter() - t0, 4)
            sharpes[str(chunk)] = round(float(r["summary"]["sharpe"]), 10)
        max_diff = max(sharpes.values()) - min(sharpes.values())
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "shape": f"{n_t}x{n_s}",
            "chunk_timings_sec": timings,
            "max_sharpe_diff": max_diff,
            "peak_rss_mb": round(_peak_rss_mb(), 1),
        }

    raise ValueError(f"Unknown scenario: {name}")


ALL_SCENARIOS = [
    "1_daily_5000x10y_vs_legacy",
    "2_minute_5000x1mo",
    "3_minute_5000x1y",
    "4_minute_5000x10y_streaming",
    "5_agg5m_5000x10y",
    "6_batch_100factors_5000x10y",
    "7_param_sweep_24configs_reuse",
    "8_streaming_chunk_size_comparison",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default=None)
    args = parser.parse_args()

    if args.scenario:
        print(json.dumps(_run_scenario(args.scenario), ensure_ascii=False))
        return

    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'src' / 'factorpool'}:{repo_root}"

    results = []
    for sc in ALL_SCENARIOS:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--scenario", sc],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
