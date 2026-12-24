#!/usr/bin/env python3
"""Full-market 5,000-stock performance, CPU utilization, and isolated peak-memory benchmark.

Key methodological guarantees (Section 9):
1. Isolated process per scenario: the orchestrator invokes each scenario in its own
   subprocess (`--scenario <name>`) so `ru_maxrss` (Peak Process RSS covering Python,
   C++20 native buffers, and Arrow/Parquet) is never polluted by earlier scenarios.
2. Same-operator / same-math comparisons (apples-to-apples):
   - Pair A (FastRollingNode): `ts_zscore(close, 20)` + `ts_mean(volume, 20)` + `divide` + `multiply` + `cs.rank`
     compared between Direct C++20 OpContext and Unified FactorComputeEngine.
   - Pair B (BrainTemporal pre-refactor rolling path): `ts_decay_linear(close, 20)` +
     `ts_decay_linear(volume, 20)` + `divide` + `multiply` + `cs.rank`
     compared between Direct C++20 BrainTemporal and Unified FactorComputeEngine.
3. Full E2E pipeline scenario (`e2e_parquet`): measures Parquet read + alignment + PIT
   broadcast + consolidation + native compute + streaming Parquet write + output size.
4. Strict separation of `[SYNTHETIC DATA]` vs `[REAL FQDB DATA]`.

Run with:
    PYTHONPATH=src python3 tools/benchmark_factor_engine.py
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd

from factorpool import (
    PythonIndicator,
    TimePeriodConsolidator,
    compute_factor_on_panel,
    compute_factor_streaming,
)
from factorpool import _factorpool_native as native
from factorpool.data import DataCatalog
from factorpool.data.factor_bridge import FactorPanel, iter_factor_panel_chunks


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_usage_pct(cpu_s: float, wall_s: float) -> tuple[float, float]:
    if wall_s <= 1e-9:
        return 0.0, 0.0
    ncpu = max(1, os.cpu_count() or 1)
    single_pct = (cpu_s / wall_s) * 100.0
    return single_pct, single_pct / ncpu


def _make_daily_panel(n_days: int, n_symbols: int, seed: int = 7) -> FactorPanel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    ts = dates.to_numpy(dtype="datetime64[ns]")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    syms = tuple(f"S{i:04d}" for i in range(n_symbols))
    close = np.ascontiguousarray(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n_days, n_symbols)), axis=0)),
        dtype=np.float64,
    )
    vol = np.ascontiguousarray(rng.uniform(1e4, 1e6, size=(n_days, n_symbols)), dtype=np.float64)
    return FactorPanel(
        timestamps=ts,
        dates=date_strs,
        symbols=syms,
        fields={"close": close, "volume": vol},
        valid_mask=np.ones((n_days, n_symbols), dtype=bool),
        signal_mask=np.ones(n_days, dtype=bool),
        frequency="1d",
        start_date=date_strs[0],
        end_date=date_strs[-1],
        snapshot_id="bench-daily-synthetic",
        datasets_used=["synthetic/daily"],
        source_type="synthetic",
    )


def _build_minute_template(n_days: int, n_symbols: int, seed: int = 11) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    n_t = n_days * 240
    syms = tuple(f"S{i:04d}" for i in range(n_symbols))
    close = np.ascontiguousarray(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=(n_t, n_symbols)), axis=0)),
        dtype=np.float64,
    )
    vol = np.ascontiguousarray(rng.uniform(1e3, 5e4, size=(n_t, n_symbols)), dtype=np.float64)
    return close, vol, syms


def _make_minute_timestamps(day_offset: int, n_days: int) -> tuple[np.ndarray, list[str]]:
    base = pd.Timestamp("2016-01-04") + pd.Timedelta(days=day_offset)
    day_starts = np.array(
        [np.datetime64(base + pd.Timedelta(days=d), "ns") for d in range(n_days)],
        dtype="datetime64[ns]",
    )
    m_off = np.arange(120, dtype="timedelta64[m]") + np.timedelta64(9 * 60 + 31, "m")
    a_off = np.arange(120, dtype="timedelta64[m]") + np.timedelta64(13 * 60 + 1, "m")
    day_offsets = np.concatenate([m_off, a_off]).astype("timedelta64[ns]")
    ts = (day_starts[:, None] + day_offsets[None, :]).reshape(-1)
    dates = []
    for d in range(n_days):
        ds = (base + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        dates.extend([ds] * 240)
    return ts, dates


def _iter_minute_chunks(total_days: int, chunk_days: int, n_symbols: int):
    close_tpl, vol_tpl, syms = _build_minute_template(chunk_days, n_symbols)
    valid_tpl = np.ones((chunk_days * 240, n_symbols), dtype=bool)
    sig_tpl = np.ones(chunk_days * 240, dtype=bool)
    for d in range(0, total_days, chunk_days):
        nd = min(chunk_days, total_days - d)
        n_t = nd * 240
        ts, dates = _make_minute_timestamps(d, nd)
        yield FactorPanel(
            timestamps=ts,
            dates=dates,
            symbols=syms,
            fields={"close": close_tpl[:n_t], "volume": vol_tpl[:n_t]},
            valid_mask=valid_tpl[:n_t],
            signal_mask=sig_tpl[:n_t],
            frequency="1m",
            start_date=dates[0],
            end_date=dates[-1],
            snapshot_id="bench-1m-synthetic",
            datasets_used=["synthetic/1m"],
            source_type="synthetic",
        )


# --- Pair A: FastRollingNode (ts_zscore + ts_mean + divide + multiply + cs.rank) ---

def _direct_cpp_fast_rolling(panel: FactorPanel, window: int = 20) -> tuple[float, float, dict[str, int], np.ndarray]:
    ctx = native.op_context_create(list(panel.symbols))
    close = panel.fields["close"]
    vol = panel.fields["volume"]
    ts_ns = panel.timestamps.astype("int64")
    opts_w = {"period": int(window)}
    opts_r = {"rate": 2.0, "ascending": 1.0}
    last_out = np.empty(panel.n_symbols, dtype=np.float64)
    t0 = time.perf_counter()
    c0 = time.process_time()
    for t in range(panel.n_times):
        tns = int(ts_ns[t])
        z = np.frombuffer(native.op_context_call_ts(ctx, "u", 0, "ts_zscore", tns, (close[t],), opts_w), dtype=np.float64)
        vm = np.frombuffer(native.op_context_call_ts(ctx, "u", 1, "ts_mean", tns, (vol[t],), opts_w), dtype=np.float64)
        vr = np.frombuffer(native.op_context_call_elem(ctx, "divide", (vol[t], vm)), dtype=np.float64)
        if t + 1 >= window:
            prod = np.frombuffer(native.op_context_call_elem(ctx, "multiply", (z, vr)), dtype=np.float64)
            r = np.frombuffer(native.op_context_call_cs(ctx, "u", 2, "rank", tns, (prod,), opts_r), dtype=np.float64)
            if t == panel.n_times - 1:
                last_out = r.copy()
    cpu_s = time.process_time() - c0
    wall_s = time.perf_counter() - t0
    return wall_s, cpu_s, dict(native.op_context_stats(ctx)), last_out


class DailyFastRollingFactor(PythonIndicator):
    def __init__(self, period: int = 20) -> None:
        super().__init__()
        self.period = period
        self.warm_up_period = period

    def update(self, bar) -> bool:
        z = self.ts.zscore(bar.close, self.period)
        vm = self.ts.mean(bar.volume, self.period)
        vr = self.divide(bar.volume, vm)
        if not self.is_ready:
            return False
        self.value = self.cs.rank_unit(self.multiply(z, vr))
        return True


# --- Pair B: BrainTemporal (ts_decay_linear + ts_decay_linear + divide + multiply + cs.rank) ---

def _direct_cpp_brain_temporal(panel: FactorPanel, window: int = 20) -> tuple[float, float, dict[str, int], np.ndarray]:
    ctx = native.op_context_create(list(panel.symbols))
    close = panel.fields["close"]
    vol = panel.fields["volume"]
    ts_ns = panel.timestamps.astype("int64")
    opts_w = {"period": int(window)}
    opts_r = {"rate": 2.0, "ascending": 1.0}
    last_out = np.empty(panel.n_symbols, dtype=np.float64)
    t0 = time.perf_counter()
    c0 = time.process_time()
    for t in range(panel.n_times):
        tns = int(ts_ns[t])
        c_dec = np.frombuffer(native.op_context_call_ts(ctx, "u", 0, "ts_decay_linear", tns, (close[t],), opts_w), dtype=np.float64)
        v_dec = np.frombuffer(native.op_context_call_ts(ctx, "u", 1, "ts_decay_linear", tns, (vol[t],), opts_w), dtype=np.float64)
        vr = np.frombuffer(native.op_context_call_elem(ctx, "divide", (vol[t], v_dec)), dtype=np.float64)
        if t + 1 >= window:
            prod = np.frombuffer(native.op_context_call_elem(ctx, "multiply", (c_dec, vr)), dtype=np.float64)
            r = np.frombuffer(native.op_context_call_cs(ctx, "u", 2, "rank", tns, (prod,), opts_r), dtype=np.float64)
            if t == panel.n_times - 1:
                last_out = r.copy()
    cpu_s = time.process_time() - c0
    wall_s = time.perf_counter() - t0
    return wall_s, cpu_s, dict(native.op_context_stats(ctx)), last_out


class DailyBrainTemporalFactor(PythonIndicator):
    def __init__(self, period: int = 20) -> None:
        super().__init__()
        self.period = period
        self.warm_up_period = period

    def update(self, bar) -> bool:
        c_dec = self.ts.decay_linear(bar.close, self.period)
        v_dec = self.ts.decay_linear(bar.volume, self.period)
        vr = self.divide(bar.volume, v_dec)
        if not self.is_ready:
            return False
        self.value = self.cs.rank_unit(self.multiply(c_dec, vr))
        return True


class Minute5mNativeFactor(PythonIndicator):
    def __init__(self, period: int = 20) -> None:
        super().__init__()
        self.period = period
        self.warm_up_period = period
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

    def update(self, bar) -> bool:
        z = self.ts.zscore(bar.close, self.period)
        vm = self.ts.mean(bar.volume, self.period)
        vr = self.divide(bar.volume, vm)
        if not self.is_ready:
            return False
        self.value = self.cs.rank_unit(self.multiply(z, vr))
        return True


class E2EPitFactor(PythonIndicator):
    def __init__(self, period: int = 5) -> None:
        super().__init__()
        self.period = period
        self.warm_up_period = period

    def update(self, bar) -> bool:
        z = self.ts.zscore(bar.close, self.period)
        ratio = self.divide(bar.net_profit, bar.close)
        if not self.is_ready:
            return False
        self.value = self.cs.rank_unit(self.multiply(z, ratio))
        return True


def _run_scenario(name: str, n_syms: int) -> dict[str, Any]:
    """Execute one benchmark scenario in an isolated process and return a JSON-serializable report."""
    tracemalloc.start()

    if name == "daily_10y_fast_direct":
        panel = _make_daily_panel(2500, n_syms)
        wall_s, cpu_s, stats, _ = _direct_cpp_fast_rolling(panel, 20)
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        cells = 2500 * n_syms
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Direct C++20 OpContext (FastRollingNode)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(stats["total_native_calls"]),
        }

    if name == "daily_10y_fast_engine":
        panel = _make_daily_panel(2500, n_syms)
        _, _, _, direct_last = _direct_cpp_fast_rolling(panel, 20)
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = compute_factor_on_panel(DailyFastRollingFactor(20), panel)
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        cells = 2500 * n_syms
        max_diff = float(np.nanmax(np.abs(res.values[-1] - direct_last)))
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Unified FactorComputeEngine (FastRollingNode)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "parity_max_abs_diff": max_diff,
        }

    if name == "daily_10y_bt_direct":
        panel = _make_daily_panel(2500, n_syms)
        wall_s, cpu_s, stats, _ = _direct_cpp_brain_temporal(panel, 20)
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        cells = 2500 * n_syms
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "rank(ts_decay_linear(close,20) * (volume / ts_decay_linear(volume,20)))",
            "path": "Direct C++20 OpContext (BrainTemporal)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(stats["total_native_calls"]),
        }

    if name == "daily_10y_bt_engine":
        panel = _make_daily_panel(2500, n_syms)
        _, _, _, direct_last = _direct_cpp_brain_temporal(panel, 20)
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = compute_factor_on_panel(DailyBrainTemporalFactor(20), panel)
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        cells = 2500 * n_syms
        max_diff = float(np.nanmax(np.abs(res.values[-1] - direct_last)))
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "rank(ts_decay_linear(close,20) * (volume / ts_decay_linear(volume,20)))",
            "path": "Unified FactorComputeEngine (BrainTemporal)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "parity_max_abs_diff": max_diff,
        }

    if name == "minute_1mo_5m_parquet":
        total_days, chunk_days = 22, 5
        cells = total_days * 240 * n_syms
        with tempfile.TemporaryDirectory() as td:
            out_pq = Path(td) / "factor_1m_1mo.parquet"
            t0 = time.perf_counter()
            c0 = time.process_time()
            res = compute_factor_streaming(
                Minute5mNativeFactor(20),
                _iter_minute_chunks(total_days, chunk_days, n_syms),
                output_parquet_path=out_pq,
                collect_in_memory=False,
            )
            cpu_s = time.process_time() - c0
            wall_s = time.perf_counter() - t0
            pq_mib = out_pq.stat().st_size / (1024 * 1024)
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "5m Consolidator + rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Streaming 5d chunks -> Parquet (collect_in_memory=False)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "written_rows": int(res.written_rows),
            "parquet_mib": round(pq_mib, 2),
            "timings": {k: round(v, 4) for k, v in res.timings.items()},
        }

    if name == "minute_1mo_1m_direct":
        total_days, chunk_days = 22, 5
        cells = total_days * 240 * n_syms
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = compute_factor_streaming(
            DailyFastRollingFactor(20),
            _iter_minute_chunks(total_days, chunk_days, n_syms),
            collect_in_memory=False,
        )
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "1m Direct + rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Streaming 5d chunks (no-disk, collect_in_memory=False)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
        }

    if name == "minute_1y_5m":
        total_days, chunk_days = 240, 10
        cells = total_days * 240 * n_syms
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = compute_factor_streaming(
            Minute5mNativeFactor(20),
            _iter_minute_chunks(total_days, chunk_days, n_syms),
            collect_in_memory=False,
        )
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "5m Consolidator + rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Streaming 10d chunks (collect_in_memory=False)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "timings": {k: round(v, 4) for k, v in res.timings.items()},
        }

    if name == "minute_10y_5m":
        total_days, chunk_days = 2400, 10
        cells = total_days * 240 * n_syms
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = compute_factor_streaming(
            Minute5mNativeFactor(20),
            _iter_minute_chunks(total_days, chunk_days, n_syms),
            collect_in_memory=False,
        )
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "5m Consolidator + rank(ts_zscore(close,20) * (volume / ts_mean(volume,20)))",
            "path": "Streaming 10d chunks (collect_in_memory=False)",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "timings": {k: round(v, 4) for k, v in res.timings.items()},
        }

    if name == "e2e_parquet_pit":
        # Full E2E: Parquet read -> align -> PIT broadcast -> compute -> streaming Parquet write
        # Scaled to 1000 stocks x 120 trading days (= 120K rows) for crisp I/O + PIT breakdown
        e2e_syms = min(n_syms, 1000)
        e2e_days = 120
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2024-01-02", periods=e2e_days)
        date_strs = [d.strftime("%Y-%m-%d") for d in dates]
        syms = [f"S{i:04d}" for i in range(e2e_syms)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mkt_pq = root / "mkt_1d.parquet"
            fin_pq = root / "fin_pit.parquet"
            out_pq = root / "e2e_out.parquet"

            # Materialize synthetic Parquet datasets
            mkt_df = pd.DataFrame({
                "instrument": np.tile(syms, e2e_days),
                "trading_date": np.repeat(dates.to_numpy(dtype="datetime64[ns]"), e2e_syms),
                "close": (10.0 + rng.uniform(0, 50, size=e2e_days * e2e_syms)).astype(np.float64),
            })
            mkt_df.to_parquet(mkt_pq, index=False)

            fin_rows = []
            for q_idx, (rp, disc) in enumerate([("2023-12-31", "2024-01-15"), ("2024-03-31", "2024-04-20")]):
                fin_rows.append(pd.DataFrame({
                    "instrument": syms,
                    "report_period_end": [rp] * e2e_syms,
                    "disclosed_on": [disc] * e2e_syms,
                    "net_profit": rng.uniform(1e6, 1e8, size=e2e_syms),
                }))
            pd.concat(fin_rows, ignore_index=True).to_parquet(fin_pq, index=False)

            cat = DataCatalog()
            cat.register_parquet("bench/mkt/1d", mkt_pq, frequency="1d", instrument_column="instrument", time_column="trading_date")
            cat.register_parquet(
                "bench/fin/stmt",
                fin_pq,
                is_financial=True,
                frequency="quarterly",
                instrument_column="instrument",
                disclosed_column="disclosed_on",
                report_period_column="report_period_end",
            )

            settings = {"frequency": "1d", "start_date": date_strs[10], "end_date": date_strs[-1], "universe": "ALL_A"}
            data_cfg = {
                "fields": {"close": "bench/mkt/1d/close", "net_profit": "bench/fin/stmt/net_profit"},
                "pit_enabled": True,
            }

            t_start = time.perf_counter()
            c_start = time.process_time()
            read_align_s = 0.0

            def _timed_chunks():
                nonlocal read_align_s
                it = iter_factor_panel_chunks(settings, data_cfg, chunk_days=30, warmup_bars=5, catalog=cat)
                while True:
                    t_r0 = time.perf_counter()
                    try:
                        chunk = next(it)
                    except StopIteration:
                        break
                    read_align_s += time.perf_counter() - t_r0
                    yield chunk

            res = compute_factor_streaming(
                E2EPitFactor(5),
                _timed_chunks(),
                start_date=date_strs[10],
                end_date=date_strs[-1],
                keep_warmup_rows=False,
                output_parquet_path=out_pq,
                collect_in_memory=False,
            )
            cpu_s = time.process_time() - c_start
            wall_s = time.perf_counter() - t_start
            pq_mib = out_pq.stat().st_size / (1024 * 1024)
        _, py_peak = tracemalloc.get_traced_memory()
        c_single, c_norm = _cpu_usage_pct(cpu_s, wall_s)
        cells = e2e_days * e2e_syms
        return {
            "scenario": name,
            "data_source": "SYNTHETIC",
            "formula": "E2E Parquet + PIT: rank(ts_zscore(close,5) * (net_profit / close))",
            "path": "Parquet read -> align -> PIT -> FactorComputeEngine -> Parquet write",
            "cells": cells,
            "wall_s": round(wall_s, 4),
            "read_align_pit_s": round(read_align_s, 4),
            "compute_s": round(res.timings.get("compute_s", 0.0), 4),
            "output_s": round(res.timings.get("output_s", 0.0), 4),
            "throughput_m_cells_s": round((cells / 1e6) / max(wall_s, 1e-9), 2),
            "cpu_single_pct": round(c_single, 1),
            "cpu_norm_pct": round(c_norm, 1),
            "peak_rss_mib": round(_rss_mib(), 1),
            "peak_py_heap_mib": round(py_peak / (1024 * 1024), 1),
            "native_calls": int(res.native_stats["total_native_calls"]),
            "written_rows": int(res.written_rows),
            "parquet_mib": round(pq_mib, 2),
        }

    raise ValueError(f"Unknown scenario: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=5000)
    parser.add_argument("--scenario", type=str, default=None, help="Run a single isolated scenario and print JSON")
    parser.add_argument("--skip-10y-1m", action="store_true")
    parser.add_argument("--real-fqdb-catalog", type=str, default=None)
    parser.add_argument("--real-fqdb-data", type=str, default=None)
    args = parser.parse_args()

    if args.scenario:
        result = _run_scenario(args.scenario, args.symbols)
        print(json.dumps(result, ensure_ascii=False))
        return

    if args.real_fqdb_catalog or args.real_fqdb_data:
        data_root = Path(args.real_fqdb_data or "")
        pq_files = list(data_root.rglob("*.parquet")) if data_root.is_dir() else []
        if not pq_files:
            print(f"[REAL FQDB DATA] No .parquet files found under {data_root}; real-data benchmark NOT executed.")
            sys.exit(2)

    scenarios = [
        "daily_10y_fast_direct",
        "daily_10y_fast_engine",
        "daily_10y_bt_direct",
        "daily_10y_bt_engine",
        "minute_1mo_5m_parquet",
        "minute_1mo_1m_direct",
        "minute_1y_5m",
        "e2e_parquet_pit",
    ]
    if not args.skip_10y_1m:
        scenarios.append("minute_10y_5m")

    ncpu = os.cpu_count() or 1
    print(f"=== FactorPool Isolated-Process Benchmark ({args.symbols} Stocks, {ncpu} CPU cores, [SYNTHETIC DATA]) ===\n")
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--symbols", str(args.symbols), "--scenario", sc],
            capture_output=True,
            text=True,
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(row)
        extra = ""
        if "parity_max_abs_diff" in row:
            extra += f" | max_abs_diff={row['parity_max_abs_diff']:.2e}"
        if "parquet_mib" in row:
            extra += f" | pq={row['parquet_mib']}MiB ({row['written_rows']:,} rows)"
        if "read_align_pit_s" in row:
            extra += f" | read+align+pit={row['read_align_pit_s']}s comp={row['compute_s']}s out={row['output_s']}s"
        print(
            f"[{row['data_source']}] {sc:24s} | wall={row['wall_s']:7.3f}s | "
            f"{row['throughput_m_cells_s']:6.2f}M/s | RSS={row['peak_rss_mib']:6.1f}MiB | "
            f"PyHeap={row['peak_py_heap_mib']:5.1f}MiB | CPU={row['cpu_single_pct']:5.1f}% "
            f"(norm {row['cpu_norm_pct']:4.1f}%) | native={row['native_calls']:,}{extra}"
        )

    # Print same-operator overhead ratios
    by_name = {r["scenario"]: r for r in results}
    if "daily_10y_fast_direct" in by_name and "daily_10y_fast_engine" in by_name:
        r_d, r_e = by_name["daily_10y_fast_direct"], by_name["daily_10y_fast_engine"]
        print(
            f"\nSame-operator Pair A (FastRollingNode): Engine / Direct = {r_e['wall_s'] / r_d['wall_s']:.2f}x "
            f"(+{r_e['wall_s'] - r_d['wall_s']:.3f}s wrapper overhead, max_abs_diff={r_e['parity_max_abs_diff']:.2e})"
        )
    if "daily_10y_bt_direct" in by_name and "daily_10y_bt_engine" in by_name:
        r_d, r_e = by_name["daily_10y_bt_direct"], by_name["daily_10y_bt_engine"]
        print(
            f"Same-operator Pair B (BrainTemporal):   Engine / Direct = {r_e['wall_s'] / r_d['wall_s']:.2f}x "
            f"(+{r_e['wall_s'] - r_d['wall_s']:.3f}s wrapper overhead, max_abs_diff={r_e['parity_max_abs_diff']:.2e})"
        )


if __name__ == "__main__":
    main()
