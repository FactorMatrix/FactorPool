#!/usr/bin/env python3
"""Full-market 5,000-stock performance, CPU utilization, and peak-memory benchmark for FactorPool.

Benchmarks (synthetic 5,000-stock market panels):
1. Daily 10-year x 5,000 stocks (2,500d x 5,000 = 12.50M cells):
   - Pre-refactor C++20 BrainTemporal + BrainCross path baseline (via OpContext general rolling kernel)
   - Direct C++20 native OpContext FastRollingNode baseline (zero engine wrapper overhead)
   - Unified FactorComputeEngine (PythonIndicator + C++20 _factorpool_native)
2. 1-minute 1-month x 5,000 stocks (22d x 240m x 5,000 = 26.40M cells):
   - Streaming chunked execution (5d chunks) with 5m Consolidator + Parquet output
   - Direct 1m streaming chunked execution (5d chunks, no-disk)
3. 1-minute 1-year x 5,000 stocks (240d x 240m x 5,000 = 288.00M cells):
   - Streaming chunked execution (10d chunks, collect_in_memory=False) with 5m Consolidator
4. 1-minute 10-year x 5,000 stocks (2,400d x 240m x 5,000 = 2.88B cells):
   - Full 2,400-day streaming execution (10d chunks, collect_in_memory=False) with 5m Consolidator
   - Proves O(1) bounded peak memory over 2.88 billion bar-symbol cells.

Run with:
    PYTHONPATH=src python3 tools/benchmark_factor_engine.py
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import os
from pathlib import Path
import resource
import tempfile
import time
import tracemalloc

import numpy as np
import pandas as pd

from factorpool import (
    PythonIndicator,
    TimePeriodConsolidator,
    compute_factor_on_panel,
    compute_factor_streaming,
)
from factorpool import _factorpool_native as native
from factorpool.data.factor_bridge import FactorPanel


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_usage_pct(cpu_s: float, wall_s: float) -> tuple[float, float]:
    """Return (single_core_pct, normalized_all_cores_pct)."""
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
        snapshot_id="bench-daily",
        datasets_used=["bench/daily"],
        source_type="benchmark",
    )


def _build_minute_template(n_days: int, n_symbols: int, seed: int = 11) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Pre-allocate one chunk's float64 matrices so generator overhead doesn't distort compute timings."""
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
            snapshot_id="bench-1m",
            datasets_used=["bench/1m"],
            source_type="benchmark",
        )


def _direct_cpp_daily_baseline(panel: FactorPanel, window: int = 20) -> tuple[float, float, dict[str, int]]:
    """Direct C++20 _factorpool_native OpContext baseline (zero FactorComputeEngine overhead)."""
    ctx = native.op_context_create(list(panel.symbols))
    close = panel.fields["close"]
    vol = panel.fields["volume"]
    ts_ns = panel.timestamps.astype("int64")
    opts_w = {"period": int(window)}
    opts_r = {"rate": 2.0, "ascending": 1.0}
    t0 = time.perf_counter()
    c0 = time.process_time()
    for t in range(panel.n_times):
        tns = int(ts_ns[t])
        z = np.frombuffer(native.op_context_call_ts(ctx, "u", 0, "ts_zscore", tns, (close[t],), opts_w), dtype=np.float64)
        vm = np.frombuffer(native.op_context_call_ts(ctx, "u", 1, "ts_mean", tns, (vol[t],), opts_w), dtype=np.float64)
        vr = np.frombuffer(native.op_context_call_elem(ctx, "divide", (vol[t], vm)), dtype=np.float64)
        if t + 1 >= window:
            prod = np.frombuffer(native.op_context_call_elem(ctx, "multiply", (z, vr)), dtype=np.float64)
            _ = native.op_context_call_cs(ctx, "u", 2, "rank", tns, (prod,), opts_r)
    cpu_s = time.process_time() - c0
    wall_s = time.perf_counter() - t0
    return wall_s, cpu_s, dict(native.op_context_stats(ctx))


def _prerefactor_brain_temporal_baseline(panel: FactorPanel, window: int = 20) -> tuple[float, float, dict[str, int]]:
    """Pre-refactor C++20 BrainTemporal + BrainCross path baseline.

    Uses BrainTemporal directly (via ts_decay_linear / ts_rank which dispatch to BrainTemporal
    rather than FastRollingNode) to measure the pre-refactor C++ rolling path overhead vs.
    the unified FastRollingNode + FactorComputeEngine path.
    """
    ctx = native.op_context_create(list(panel.symbols))
    close = panel.fields["close"]
    vol = panel.fields["volume"]
    ts_ns = panel.timestamps.astype("int64")
    opts_w = {"period": int(window)}
    opts_r = {"rate": 2.0, "ascending": 1.0}
    t0 = time.perf_counter()
    c0 = time.process_time()
    for t in range(panel.n_times):
        tns = int(ts_ns[t])
        # ts_decay_linear + ts_min_max_diff route through BrainTemporal (pre-refactor C++ rolling class)
        c_dec = np.frombuffer(native.op_context_call_ts(ctx, "u", 0, "ts_decay_linear", tns, (close[t],), opts_w), dtype=np.float64)
        v_dec = np.frombuffer(native.op_context_call_ts(ctx, "u", 1, "ts_decay_linear", tns, (vol[t],), opts_w), dtype=np.float64)
        vr = np.frombuffer(native.op_context_call_elem(ctx, "divide", (vol[t], v_dec)), dtype=np.float64)
        if t + 1 >= window:
            prod = np.frombuffer(native.op_context_call_elem(ctx, "multiply", (c_dec, vr)), dtype=np.float64)
            _ = native.op_context_call_cs(ctx, "u", 2, "rank", tns, (prod,), opts_r)
    cpu_s = time.process_time() - c0
    wall_s = time.perf_counter() - t0
    return wall_s, cpu_s, dict(native.op_context_stats(ctx))


class DailyNativeFactor(PythonIndicator):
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


class MinuteDirectNativeFactor(PythonIndicator):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=5000)
    parser.add_argument("--skip-10y-1m", action="store_true")
    args = parser.parse_args()
    n_syms = args.symbols
    ncpu = os.cpu_count() or 1

    print(f"=== FactorPool Full-Market Benchmark ({n_syms} Stocks, {ncpu} CPU cores, C++20 Native Kernel) ===\n")

    # 1. Daily 10-year (2,500 days x 5,000 stocks = 12.50M cells)
    daily_panel = _make_daily_panel(2500, n_syms)
    gc.collect()
    bt_wall, bt_cpu, bt_stats = _prerefactor_brain_temporal_baseline(daily_panel, window=20)
    bt_1c, bt_all = _cpu_usage_pct(bt_cpu, bt_wall)

    gc.collect()
    cpp_direct_s, cpp_direct_cpu, cpp_direct_stats = _direct_cpp_daily_baseline(daily_panel, window=20)
    dir_1c, dir_all = _cpu_usage_pct(cpp_direct_cpu, cpp_direct_s)

    gc.collect()
    tracemalloc.start()
    c0 = time.process_time()
    res_daily = compute_factor_on_panel(DailyNativeFactor(20), daily_panel)
    eng_cpu = time.process_time() - c0
    _, peak_daily = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    eng_1c, eng_all = _cpu_usage_pct(eng_cpu, res_daily.timings["total_s"])
    daily_cells = 2500 * n_syms
    overhead_pct = (res_daily.timings["compute_s"] / max(1e-9, cpp_direct_s) - 1.0) * 100.0
    print(f"[1] Daily 10-Year (2,500d x {n_syms} syms = {daily_cells / 1e6:.2f}M cells):")
    print(f"    Pre-refactor C++ BrainTemporal  : {bt_wall:.3f}s ({daily_cells / bt_wall / 1e6:.2f} M cells/s, CPU={bt_1c:.0f}% / {bt_all:.0f}% of {ncpu}c)")
    print(f"    Direct C++20 FastRolling base   : {cpp_direct_s:.3f}s ({daily_cells / cpp_direct_s / 1e6:.2f} M cells/s, CPU={dir_1c:.0f}% / {dir_all:.0f}% of {ncpu}c)")
    print(f"    Unified FactorComputeEngine     : compute={res_daily.timings['compute_s']:.3f}s, total={res_daily.timings['total_s']:.3f}s (engine overhead vs Direct: {overhead_pct:+.1f}%)")
    print(f"    Throughput & CPU                : {daily_cells / res_daily.timings['total_s'] / 1e6:.2f} M cells/s ({2500 / res_daily.timings['total_s']:.1f} bars/s), CPU={eng_1c:.0f}% ({eng_all:.0f}% of {ncpu}c)")
    print(f"    Peak Python heap / Process RSS  : {peak_daily / (1024**2):.1f} MiB / {_rss_mib():.1f} MiB")
    print(f"    Native C++ calls (Engine/Direct/BT): {res_daily.native_stats} / {cpp_direct_stats} / {bt_stats}\n")
    del daily_panel, res_daily
    gc.collect()

    # 2. 1-Minute 1-Month (22 days x 240m x 5,000 stocks = 26.40M cells)
    with tempfile.TemporaryDirectory() as tmp:
        pq_1m_5m = Path(tmp) / "m1_5m.parquet"
        tracemalloc.start()
        c0 = time.process_time()
        res_1m_1mo_5m = compute_factor_streaming(
            Minute5mNativeFactor(20),
            _iter_minute_chunks(22, 5, n_syms),
            keep_warmup_rows=True,
            output_parquet_path=pq_1m_5m,
            collect_in_memory=False,
        )
        cpu_1mo_5m = time.process_time() - c0
        _, peak_1mo_5m = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        u1, ua = _cpu_usage_pct(cpu_1mo_5m, res_1m_1mo_5m.timings["total_s"])
        mo_cells = 22 * 240 * n_syms
        print(f"[2a] 1-Min -> 5m Consolidator, 1-Month (22d x 240m x {n_syms} syms = {mo_cells / 1e6:.2f}M cells, Parquet):")
        print(f"    Timings                         : consolidate={res_1m_1mo_5m.timings['consolidate_s']:.3f}s, compute={res_1m_1mo_5m.timings['compute_s']:.3f}s, output={res_1m_1mo_5m.timings['output_s']:.3f}s, total={res_1m_1mo_5m.timings['total_s']:.3f}s")
        print(f"    Throughput & CPU                : {mo_cells / res_1m_1mo_5m.timings['total_s'] / 1e6:.2f} M cells/s (chunks={res_1m_1mo_5m.chunk_count}, pubs={res_1m_1mo_5m.publication_count}), CPU={u1:.0f}% ({ua:.0f}% of {ncpu}c)")
        print(f"    Parquet output                  : {res_1m_1mo_5m.written_rows:,} rows, {pq_1m_5m.stat().st_size / (1024**2):.1f} MiB")
        print(f"    Peak Python heap / Process RSS  : {peak_1mo_5m / (1024**2):.1f} MiB / {_rss_mib():.1f} MiB")
        print(f"    Native C++ calls                : {res_1m_1mo_5m.native_stats}\n")

        gc.collect()
        tracemalloc.start()
        c0 = time.process_time()
        res_1m_1mo_direct = compute_factor_streaming(
            MinuteDirectNativeFactor(20),
            _iter_minute_chunks(22, 5, n_syms),
            keep_warmup_rows=True,
            collect_in_memory=False,
        )
        cpu_1mo_dir = time.process_time() - c0
        _, peak_1mo_dir = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        u1, ua = _cpu_usage_pct(cpu_1mo_dir, res_1m_1mo_direct.timings["total_s"])
        print(f"[2b] 1-Min Direct Streaming, 1-Month (22d x 240m x {n_syms} syms = {mo_cells / 1e6:.2f}M cells, no-disk):")
        print(f"    Timings                         : compute={res_1m_1mo_direct.timings['compute_s']:.3f}s, total={res_1m_1mo_direct.timings['total_s']:.3f}s")
        print(f"    Throughput & CPU                : {mo_cells / res_1m_1mo_direct.timings['total_s'] / 1e6:.2f} M cells/s (pubs={res_1m_1mo_direct.publication_count}), CPU={u1:.0f}% ({ua:.0f}% of {ncpu}c)")
        print(f"    Peak Python heap / Process RSS  : {peak_1mo_dir / (1024**2):.1f} MiB / {_rss_mib():.1f} MiB")
        print(f"    Native C++ calls                : {res_1m_1mo_direct.native_stats}\n")

    # 3. 1-Minute 1-Year (240 days x 240m x 5,000 stocks = 288.00M cells)
    gc.collect()
    tracemalloc.start()
    c0 = time.process_time()
    res_1y = compute_factor_streaming(
        Minute5mNativeFactor(20),
        _iter_minute_chunks(240, 10, n_syms),
        keep_warmup_rows=True,
        collect_in_memory=False,
    )
    cpu_1y = time.process_time() - c0
    _, peak_1y = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    u1, ua = _cpu_usage_pct(cpu_1y, res_1y.timings["total_s"])
    yr_cells = 240 * 240 * n_syms
    print(f"[3] 1-Min -> 5m Streaming, 1-Year (240d x 240m x {n_syms} syms = {yr_cells / 1e6:.2f}M cells, 24 chunks):")
    print(f"    Timings                         : consolidate={res_1y.timings['consolidate_s']:.3f}s, compute={res_1y.timings['compute_s']:.3f}s, total={res_1y.timings['total_s']:.3f}s")
    print(f"    Throughput & CPU                : {yr_cells / res_1y.timings['total_s'] / 1e6:.2f} M cells/s (pubs={res_1y.publication_count}), CPU={u1:.0f}% ({ua:.0f}% of {ncpu}c)")
    print(f"    Peak Python heap / Process RSS  : {peak_1y / (1024**2):.1f} MiB / {_rss_mib():.1f} MiB")
    print(f"    Native C++ calls                : {res_1y.native_stats}\n")

    # 4. 1-Minute 10-Year (2,400 days x 240m x 5,000 stocks = 2,880.00M = 2.88B cells)
    if not args.skip_10y_1m:
        gc.collect()
        tracemalloc.start()
        c0 = time.process_time()
        res_10y = compute_factor_streaming(
            Minute5mNativeFactor(20),
            _iter_minute_chunks(2400, 10, n_syms),
            keep_warmup_rows=True,
            collect_in_memory=False,
        )
        cpu_10y = time.process_time() - c0
        _, peak_10y = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        u1, ua = _cpu_usage_pct(cpu_10y, res_10y.timings["total_s"])
        ten_yr_cells = 2400 * 240 * n_syms
        print(f"[4] 1-Min -> 5m Streaming, 10-Year (2,400d x 240m x {n_syms} syms = {ten_yr_cells / 1e9:.2f}B cells, 240 chunks):")
        print(f"    Timings                         : consolidate={res_10y.timings['consolidate_s']:.3f}s, compute={res_10y.timings['compute_s']:.3f}s, total={res_10y.timings['total_s']:.3f}s")
        print(f"    Throughput & CPU                : {ten_yr_cells / res_10y.timings['total_s'] / 1e6:.2f} M cells/s (pubs={res_10y.publication_count}), CPU={u1:.0f}% ({ua:.0f}% of {ncpu}c)")
        print(f"    Peak Python heap / Process RSS  : {peak_10y / (1024**2):.1f} MiB / {_rss_mib():.1f} MiB")
        print(f"    Native C++ calls                : {res_10y.native_stats}")


if __name__ == "__main__":
    main()
