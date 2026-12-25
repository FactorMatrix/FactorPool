#!/usr/bin/env python3
"""Isolated-process performance benchmark suite for the unified C++20 backtest kernel.

Each scenario runs in a fresh Python subprocess so Peak RSS (ru_maxrss) is strictly
isolated. Strictly separates:
  - [SYNTHETIC DATA] vs [REAL FQDB DATA] (marks real FQDB as NOT_EXECUTED if absent)
  - Pure backtest vs end-to-end (including adjustment, returns, Consolidator & factor compute)
  - Lightweight mode (compute_ic=False, groups=0) vs Full analytics (IC/RankIC/groups/horizons)
  - 100 genuinely independent factors (freshly generated per wave, never re-running 20x5)
  - Real 1m -> 5m Consolidator pipeline (not synthetic direct 5m bars)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _detect_real_fqdb(fqdb_root: str | None) -> tuple[bool, str]:
    root_str = fqdb_root or os.environ.get("FQDB_ROOT", "")
    if not root_str:
        return False, "NOT_EXECUTED (未配置 FQDB_ROOT 且当前环境无真实 FQDB Parquet 数据)"
    root = Path(root_str)
    if not root.exists():
        return False, f"NOT_EXECUTED (路径不存在: {root})"
    has_1d = any(root.glob("**/1d/**/*.parquet")) or (root / "cn/stock/base/1d").exists()
    if not has_1d:
        return False, f"NOT_EXECUTED (目录下未发现真实 FQDB Parquet 分区: {root})"
    return True, str(root)


def _run_scenario(name: str) -> dict[str, Any]:
    from factorpool import (
        FactorComputeEngine,
        PythonIndicator,
        SimulationSession,
        TimePeriodConsolidator,
        _factorpool_native as _native,
        compute_adjustment,
        compute_returns,
        prepare_market,
        simulate,
        simulate_batch,
    )
    from factorpool.data.factor_bridge import FactorPanel

    rng = np.random.default_rng(20261224)
    cpu_cores = os.cpu_count() or 1

    if name == "1_daily_5000x10y_vs_legacy":
        n_t, n_s = 2420, 5000
        t_gen0 = time.perf_counter()
        raw_ret = rng.normal(0.0002, 0.02, size=(n_t, n_s))
        prev_close = np.full((n_t, n_s), 10.0, dtype=np.float64)
        close = np.ascontiguousarray(prev_close * (1.0 + raw_ret), dtype=np.float64)
        volume = np.ascontiguousarray(rng.uniform(1e5, 5e5, size=(n_t, n_s)), dtype=np.float64)
        factors = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(20150101, 20150101 + n_t, dtype=np.int64)
        pub = np.ones(n_t, dtype=np.uint8)
        sig = np.ones(n_t, dtype=np.uint8)
        t_gen = time.perf_counter() - t_gen0

        t_adj0 = time.perf_counter()
        _ = compute_adjustment(day_ids, close, prev_close, volume=volume)
        t_adj = time.perf_counter() - t_adj0

        t_ret0 = time.perf_counter()
        ret_out = compute_returns(close, prev_close=prev_close, volume=volume, trading_day_id=day_ids, mode="daily")
        returns = np.asarray(ret_out["returns"], dtype=np.float64)
        t_ret = time.perf_counter() - t_ret0

        t_prep0 = time.perf_counter()
        mkt = prepare_market(returns, valid, day_ids)
        t_prep = time.perf_counter() - t_prep0

        # 1a) Pure backtest: lightweight (no groups, no IC)
        t1a = time.perf_counter()
        simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False},
        )
        t_new_light = time.perf_counter() - t1a

        # 1b) Pure backtest: alpha + 5 groups (apples-to-apples with legacy portfolio_report)
        t1b = time.perf_counter()
        res_new = simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 5, "compute_ic": False},
        )
        t_new_g5 = time.perf_counter() - t1b

        # 1c) Pure backtest: full analytics (alpha + 5 groups + IC/RankIC + multi-horizon [1, 5])
        t1c = time.perf_counter()
        simulate(
            mkt,
            factors,
            published_mask=pub,
            signal_mask=sig,
            config={
                "delay": 0,
                "decay": 0,
                "neutralization": "MARKET",
                "truncation": 0.05,
                "groups": 5,
                "compute_ic": True,
                "horizons": [1, 5],
            },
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
            "mode": "pure_backtest + stage_breakdown",
            "shape": f"{n_t}x{n_s}",
            "cpu_cores": cpu_cores,
            "stages_sec": {
                "gen": round(t_gen, 4),
                "cpp_adj": round(t_adj, 4),
                "cpp_returns": round(t_ret, 4),
                "prepare_market_zerocopy": round(t_prep, 4),
            },
            "new_light_sec": round(t_new_light, 4),
            "new_g5_sec": round(t_new_g5, 4),
            "new_full_ic_g5_h15_sec": round(t_new_full, 4),
            "legacy_g5_sec": round(t_legacy_g5, 4),
            "legacy_full_ic_g5_sec": round(t_legacy_full, 4),
            "speedup_g5_vs_legacy": round(t_legacy_g5 / max(t_new_g5, 1e-9), 2),
            "speedup_full_vs_legacy": round(t_legacy_full / max(t_new_full, 1e-9), 2),
            "light_throughput_mcells_per_sec": round((cells / 1e6) / max(t_new_light, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "sharpe": round(float(res_new["summary"]["sharpe"]), 4),
            "legacy_days": int(len(res_legacy["daily_indices"])) if isinstance(res_legacy, dict) else 0,
        }

    if name == "2_minute_5000x1mo_streaming":
        n_days, bars_per_day, n_s = 21, 240, 5000
        n_t = n_days * bars_per_day  # 5,040
        chunk_days = 7
        chunk_bars = chunk_days * bars_per_day  # 1,680
        close_chunk = np.ascontiguousarray(10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=(chunk_bars, n_s)), axis=0)), dtype=np.float64)
        prev_chunk = np.full((chunk_bars, n_s), 10.0, dtype=np.float64)
        fac_chunk = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(chunk_bars, n_s)), dtype=np.float64)
        valid_chunk = np.ones((chunk_bars, n_s), dtype=np.uint8)
        pub_chunk = (np.arange(chunk_bars) % 5 == 0).astype(np.uint8)
        sig_chunk = np.ones(chunk_bars, dtype=np.uint8)

        # Lightweight streaming
        t_ret_s = 0.0
        t_bt_s = 0.0
        sess_light = SimulationSession(
            n_s,
            {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False},
        )
        c_last, c_day, c_miss = None, None, None
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            tr0 = time.perf_counter()
            rout = compute_returns(
                close_chunk, prev_close=prev_chunk, trading_day_id=d_ids, mode="intraday",
                carry_last_close=c_last, carry_last_day_id=c_day, carry_prev_missing=c_miss,
            )
            c_last, c_day, c_miss = rout["carry_last_close"], rout["carry_last_day_id"], rout["carry_prev_missing"]
            t_ret_s += time.perf_counter() - tr0

            tb0 = time.perf_counter()
            cm = prepare_market(rout["returns"], valid_chunk, d_ids)
            sess_light.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
            t_bt_s += time.perf_counter() - tb0
        res_light = sess_light.finalize()

        # Full analytics streaming (IC + RankIC + 5 groups)
        t_full0 = time.perf_counter()
        sess_full = SimulationSession(
            n_s,
            {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 5, "compute_ic": True},
        )
        c_last, c_day, c_miss = None, None, None
        for c in range(n_days // chunk_days):
            d_ids = np.repeat(np.arange(c * chunk_days, (c + 1) * chunk_days, dtype=np.int64), bars_per_day)
            rout = compute_returns(
                close_chunk, prev_close=prev_chunk, trading_day_id=d_ids, mode="intraday",
                carry_last_close=c_last, carry_last_day_id=c_day, carry_prev_missing=c_miss,
            )
            c_last, c_day, c_miss = rout["carry_last_close"], rout["carry_last_day_id"], rout["carry_prev_missing"]
            cm = prepare_market(rout["returns"], valid_chunk, d_ids)
            sess_full.step(cm, fac_chunk, published_mask=pub_chunk, signal_mask=sig_chunk)
        _ = sess_full.finalize()
        t_full_total = time.perf_counter() - t_full0

        return {
            "scenario": name,
            "data_source": "SYNTHETIC (streaming 7d chunks)",
            "shape": f"{n_t}x{n_s}",
            "cpu_cores": cpu_cores,
            "cpp_returns_sec": round(t_ret_s, 4),
            "pure_backtest_light_sec": round(t_bt_s, 4),
            "e2e_full_ic_g5_sec": round(t_full_total, 4),
            "light_throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(t_bt_s, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res_light["summary"]["trading_days"]),
            "rebalance_count": int(res_light["diagnostics"]["rebalance_count"]),
        }

    if name == "3_minute_5000x1y_streaming":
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
            "data_source": "SYNTHETIC (streaming 11d chunks, 22 chunks)",
            "mode": "pure_backtest_light",
            "shape": f"{n_t}x{n_s}",
            "cpu_cores": cpu_cores,
            "elapsed_sec": round(elapsed, 4),
            "throughput_mcells_per_sec": round((n_t * n_s / 1e6) / max(elapsed, 1e-9), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "trading_days": int(res["summary"]["trading_days"]),
            "rebalance_count": int(res["diagnostics"]["rebalance_count"]),
        }

    if name == "4_consolidator_1m_to_5m_e2e":
        # Real 1m input -> TimePeriodConsolidator(5m) -> PythonIndicator (C++20 native ops) -> SimulationSession
        n_days, bars_per_day, n_s = 10, 240, 2000
        n_t = n_days * bars_per_day  # 2,400 1m bars -> 480 5m bars across 2,000 stocks
        syms = [f"S{i:04d}" for i in range(n_s)]
        ts_list = []
        date_list = []
        day_ids_list = []
        base_day = datetime(2024, 1, 2)
        for d in range(n_days):
            dt_day = base_day + timedelta(days=d)
            d_str = dt_day.strftime("%Y-%m-%d")
            d_id = int(dt_day.strftime("%Y%m%d"))
            am = datetime(dt_day.year, dt_day.month, dt_day.day, 9, 30)
            pm = datetime(dt_day.year, dt_day.month, dt_day.day, 13, 0)
            for m in range(1, 121):
                ts_list.append(np.datetime64(am + timedelta(minutes=m), "ns"))
                date_list.append(d_str)
                day_ids_list.append(d_id)
            for m in range(1, 121):
                ts_list.append(np.datetime64(pm + timedelta(minutes=m), "ns"))
                date_list.append(d_str)
                day_ids_list.append(d_id)

        close = np.ascontiguousarray(10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=(n_t, n_s)), axis=0)), dtype=np.float64)
        prev_close = np.full((n_t, n_s), 10.0, dtype=np.float64)
        volume = np.ascontiguousarray(rng.uniform(1e3, 1e4, size=(n_t, n_s)), dtype=np.float64)
        panel = FactorPanel(
            timestamps=np.asarray(ts_list, dtype="datetime64[ns]"),
            dates=date_list,
            symbols=syms,
            fields={"open": close, "high": close, "low": close, "close": close, "prev_close": prev_close, "volume": volume},
            valid_mask=np.ones((n_t, n_s), dtype=bool),
            signal_mask=np.ones(n_t, dtype=bool),
            frequency="1m",
            start_date=date_list[0],
            end_date=date_list[-1],
            snapshot_id="bench_1m_5m",
            datasets_used=["synthetic_1m"],
            trading_day_ids=np.asarray(day_ids_list, dtype=np.int64),
        )

        class FiveMinMomentum(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 5
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

            def update(self, bar):
                m = self.ts.delta(bar.close, self.period)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank(m)
                return True

        t_e2e0 = time.perf_counter()
        engine = FactorComputeEngine(FiveMinMomentum(), dynamic_forward_adjust=True)
        fres = engine.execute_panel(panel)

        t_ret0 = time.perf_counter()
        ret_out = compute_returns(
            close, prev_close=prev_close, volume=volume, trading_day_id=panel.trading_day_ids, mode="intraday"
        )
        t_ret = time.perf_counter() - t_ret0

        mkt = prepare_market(ret_out["returns"], panel.valid_mask, panel.trading_day_ids)

        t_bt_l0 = time.perf_counter()
        res_l = simulate(
            mkt, fres.values, published_mask=fres.published_mask, signal_mask=panel.signal_mask,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False},
        )
        t_bt_l = time.perf_counter() - t_bt_l0

        t_bt_f0 = time.perf_counter()
        _ = simulate(
            mkt, fres.values, published_mask=fres.published_mask, signal_mask=panel.signal_mask,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 5, "compute_ic": True},
        )
        t_bt_f = time.perf_counter() - t_bt_f0
        t_e2e_light = time.perf_counter() - t_e2e0 - t_bt_f

        return {
            "scenario": name,
            "data_source": "SYNTHETIC (real 1m -> 5m Consolidator pipeline)",
            "shape": f"{n_t}x{n_s} (1m -> {int(fres.publication_count)} 5m pubs)",
            "cpu_cores": cpu_cores,
            "stages_sec": {
                "consolidate_1m_to_5m": round(float(fres.timings.get("consolidate_s", 0.0)), 4),
                "factor_compute": round(float(fres.timings.get("compute_s", 0.0)), 4),
                "cpp_returns": round(t_ret, 4),
                "backtest_light": round(t_bt_l, 4),
                "backtest_full_ic_g5": round(t_bt_f, 4),
            },
            "e2e_light_sec": round(t_e2e_light, 4),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "rebalance_count": int(res_l["diagnostics"]["rebalance_count"]),
        }

    if name == "5_batch_100_independent_factors_5000x10y":
        n_t, n_s = 2420, 5000
        returns = np.ascontiguousarray(rng.normal(0.0002, 0.02, size=(n_t, n_s)), dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        day_ids = np.arange(n_t, dtype=np.int64)
        mkt = prepare_market(returns, valid, day_ids)

        # 100 GENUINELY INDEPENDENT factors executed in 5 waves of 20 (bounded RAM on 7.8 GiB host)
        batch_size = 20
        n_waves = 5
        cfg_light = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": False}
        cfg_ic = {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.05, "groups": 0, "compute_ic": True}

        t_gen_total = 0.0
        t_bt_light_total = 0.0
        t_bt_ic_total = 0.0
        total_done = 0
        for wave in range(n_waves):
            tg0 = time.perf_counter()
            # Freshly generated independent factors every wave!
            wave_rng = np.random.default_rng(100000 + wave)
            factors_wave = [
                np.ascontiguousarray(wave_rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
                for _ in range(batch_size)
            ]
            t_gen_total += time.perf_counter() - tg0

            tl0 = time.perf_counter()
            res_l = simulate_batch(mkt, factors_wave, configs=cfg_light)
            t_bt_light_total += time.perf_counter() - tl0

            ti0 = time.perf_counter()
            res_i = simulate_batch(mkt, factors_wave, configs=cfg_ic)
            t_bt_ic_total += time.perf_counter() - ti0
            total_done += len(res_i)
            del factors_wave, res_l, res_i

        # Measure single-factor sequential time for scaling reference
        sample_f = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_t, n_s)), dtype=np.float64)
        ts0 = time.perf_counter()
        simulate(mkt, sample_f, config=cfg_light)
        t_single_light = time.perf_counter() - ts0
        speedup_vs_seq = round((t_single_light * total_done) / max(t_bt_light_total, 1e-9), 2)

        return {
            "scenario": name,
            "data_source": "SYNTHETIC (100 genuinely independent factors, 5 waves x 20)",
            "shape": f"100 x ({n_t}x{n_s})",
            "cpu_cores": cpu_cores,
            "factors_completed": total_done,
            "gen_sec_excluded": round(t_gen_total, 4),
            "pure_backtest_light_sec": round(t_bt_light_total, 4),
            "ms_per_factor_light": round((t_bt_light_total / total_done) * 1000.0, 2),
            "pure_backtest_with_ic_sec": round(t_bt_ic_total, 4),
            "ms_per_factor_with_ic": round((t_bt_ic_total / total_done) * 1000.0, 2),
            "parallel_speedup_light": speedup_vs_seq,
            "peak_rss_mb": round(_peak_rss_mb(), 1),
        }

    raise ValueError(f"Unknown scenario: {name}")


ALL_SCENARIOS = [
    "1_daily_5000x10y_vs_legacy",
    "2_minute_5000x1mo_streaming",
    "3_minute_5000x1y_streaming",
    "4_consolidator_1m_to_5m_e2e",
    "5_batch_100_independent_factors_5000x10y",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FactorPool C++20 Backtest Engine Benchmark Suite")
    parser.add_argument("--scenario", type=str, default=None, help="Run one specific scenario in-process")
    parser.add_argument("--fqdb-root", type=str, default=None, help="Optional real FQDB Parquet root directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    if args.scenario:
        out = _run_scenario(args.scenario)
        print(json.dumps(out, ensure_ascii=False))
        return

    has_fqdb, fqdb_msg = _detect_real_fqdb(args.fqdb_root)
    results: list[dict[str, Any]] = []
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{repo_root / 'src'}:{repo_root / 'src' / 'factorpool'}"

    for sc in ALL_SCENARIOS:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--scenario", sc],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[-1]
        results.append(json.loads(line))

    report = {
        "cpu_cores": os.cpu_count() or 1,
        "synthetic_results": results,
        "real_fqdb_status": fqdb_msg if not has_fqdb else f"AVAILABLE ({fqdb_msg})",
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print("=== [SYNTHETIC DATA] FactorPool C++20 Unified Backtest Benchmarks ===")
    print(f"Host CPU cores: {report['cpu_cores']}")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    print(f"=== [REAL FQDB DATA] {report['real_fqdb_status']} ===")


if __name__ == "__main__":
    main()
