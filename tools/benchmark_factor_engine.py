#!/usr/bin/env python3
"""Real performance and peak-memory benchmark for FactorPool's unified C++20 engine.

Compares:
- Legacy pure-Python/NumPy deque+stack rolling + pandas rank baseline
- New unified C++20 native kernel (_factorpool_native) + streaming chunked execution

Reports stage timings (consolidate, compute, output, total), peak memory (MiB),
native C++ call counts, and bar-symbol throughput.
"""
from __future__ import annotations

from collections import deque
from datetime import timedelta
import gc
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
from factorpool.data.factor_bridge import FactorPanel


def _make_daily_panel(n_days: int, n_symbols: int, seed: int = 7) -> FactorPanel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    ts = dates.to_numpy(dtype="datetime64[ns]")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    syms = tuple(f"S{i:04d}" for i in range(n_symbols))
    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n_days, n_symbols)), axis=0))
    vol = rng.uniform(1e4, 1e6, size=(n_days, n_symbols))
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
        snapshot_id="bench",
        datasets_used=["bench/daily"],
        source_type="benchmark",
    )


def _make_minute_chunk(day_offset: int, n_days: int, n_symbols: int, seed: int = 11) -> FactorPanel:
    rng = np.random.default_rng(seed + day_offset)
    base = pd.Timestamp("2024-01-02") + pd.Timedelta(days=day_offset)
    ts_list: list[pd.Timestamp] = []
    dates: list[str] = []
    for d in range(n_days):
        day = base + pd.Timedelta(days=d)
        ds = day.strftime("%Y-%m-%d")
        m_start = day + pd.Timedelta(hours=9, minutes=31)
        a_start = day + pd.Timedelta(hours=13, minutes=1)
        for k in range(120):
            ts_list.append(m_start + pd.Timedelta(minutes=k))
            dates.append(ds)
        for k in range(120):
            ts_list.append(a_start + pd.Timedelta(minutes=k))
            dates.append(ds)
    n_t = len(ts_list)
    syms = tuple(f"S{i:04d}" for i in range(n_symbols))
    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=(n_t, n_symbols)), axis=0))
    vol = rng.uniform(1e3, 5e4, size=(n_t, n_symbols))
    return FactorPanel(
        timestamps=np.array(ts_list, dtype="datetime64[ns]"),
        dates=dates,
        symbols=syms,
        fields={"close": close, "volume": vol},
        valid_mask=np.ones((n_t, n_symbols), dtype=bool),
        signal_mask=np.ones(n_t, dtype=bool),
        frequency="1m",
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="bench",
        datasets_used=["bench/1m"],
        source_type="benchmark",
    )


def _legacy_python_baseline_daily(panel: FactorPanel, window: int = 20) -> float:
    """Reproduces the old Python/NumPy operators_runtime deque+stack+pandas rank path."""
    q_c = deque(maxlen=window)
    q_v = deque(maxlen=window)
    close = panel.fields["close"]
    vol = panel.fields["volume"]
    t0 = time.perf_counter()
    for t in range(panel.n_times):
        q_c.append(close[t])
        q_v.append(vol[t])
        if len(q_c) >= window:
            sc = np.stack(tuple(q_c), axis=0)
            sv = np.stack(tuple(q_v), axis=0)
            mu = np.nanmean(sc, axis=0)
            sd = np.nanstd(sc, axis=0)
            z = (close[t] - mu) / np.where(sd > 0, sd, np.nan)
            vr = vol[t] / np.nanmean(sv, axis=0)
            _ = pd.Series(z * vr).rank(pct=True).to_numpy(dtype=np.float64)
    return time.perf_counter() - t0


class DailyNativeFactor(PythonIndicator):
    def __init__(self, period: int = 20) -> None:
        super().__init__()
        self.period = period

    def update(self, bar) -> bool:
        z = self.ts.zscore(bar.close, self.period)
        vr = bar.volume / self.ts.mean(bar.volume, self.period)
        if not self.is_ready:
            return False
        self.value = self.cs.rank(z * vr)
        return True


class Minute5mNativeFactor(PythonIndicator):
    def __init__(self, period: int = 20) -> None:
        super().__init__()
        self.period = period
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

    def update(self, bar) -> bool:
        z = self.ts.zscore(bar.close, self.period)
        vr = bar.volume / self.ts.mean(bar.volume, self.period)
        if not self.is_ready:
            return False
        self.value = self.cs.rank(z * vr)
        return True


class MultiConsNativeFactor(PythonIndicator):
    def __init__(self) -> None:
        super().__init__()
        self.period = 12
        self._m15 = None
        self._m60 = None
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=60)), self.on_60m)
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=15)), self.on_15m)
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

    def on_60m(self, bar) -> bool:
        self._m60 = self.ts.mean(bar.close, 4)
        return False

    def on_15m(self, bar) -> bool:
        self._m15 = self.ts.mean(bar.close, 8)
        return False

    def on_5m(self, bar) -> bool:
        fast = self.ts.mean(bar.close, self.period)
        if not self.is_ready or self._m15 is None or self._m60 is None:
            return False
        self.value = self.cs.rank((fast - self._m15) + 0.5 * (self._m15 - self._m60))
        return True


def main() -> None:
    print("=== FactorPool Unified C++20 Native Engine Benchmark ===\n")

    # 1. Daily 10-year (2500 days x 500 symbols = 1.25M points)
    daily_panel = _make_daily_panel(2500, 500)
    gc.collect()
    legacy_s = _legacy_python_baseline_daily(daily_panel, window=20)

    gc.collect()
    tracemalloc.start()
    res_daily = compute_factor_on_panel(DailyNativeFactor(20), daily_panel)
    _, peak_daily = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    speedup = legacy_s / max(1e-9, res_daily.timings["compute_s"])
    print(f"[1] Daily 10y (2500d x 500 syms = 1.25M pts):")
    print(f"    Legacy Python/NumPy baseline : {legacy_s:.4f}s")
    print(f"    Unified C++20 native compute : {res_daily.timings['compute_s']:.4f}s (total {res_daily.timings['total_s']:.4f}s)")
    print(f"    Speedup                      : {speedup:.2f}x")
    print(f"    Peak Python memory           : {peak_daily / (1024**2):.2f} MiB")
    print(f"    Native C++ calls             : {res_daily.native_stats}")
    print(f"    Throughput                   : {(2500 * 500) / res_daily.timings['total_s'] / 1e6:.2f} M pts/s\n")

    # 2. 1-minute -> 5m (1 month: 22 days x 240 bars = 5280 bars x 500 symbols = 2.64M pts)
    m_panel = _make_minute_chunk(0, 22, 500)
    gc.collect()
    tracemalloc.start()
    res_1m_single = compute_factor_on_panel(Minute5mNativeFactor(20), m_panel)
    _, peak_1m_single = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    del m_panel
    gc.collect()
    tracemalloc.start()
    chunks_1m = (_make_minute_chunk(d, min(5, 22 - d), 500) for d in range(0, 22, 5))
    res_1m_stream = compute_factor_streaming(Minute5mNativeFactor(20), chunks_1m, keep_warmup_rows=True)
    _, peak_1m_stream = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"[2] 1m -> 5m Consolidator (1 month: 22d x 240m x 500 syms = 2.64M pts):")
    print(f"    Single-pass timings          : {res_1m_single.timings}")
    print(f"    Single-pass peak memory      : {peak_1m_single / (1024**2):.2f} MiB")
    print(f"    Streaming (5d chunks) timings: {res_1m_stream.timings} (chunks={res_1m_stream.chunk_count})")
    print(f"    Streaming peak memory        : {peak_1m_stream / (1024**2):.2f} MiB")
    print(f"    Native C++ calls             : {res_1m_stream.native_stats}\n")

    # 3. Multi-consolidator (5m + 15m + 60m, 1 month, 200 syms)
    mc_panel = _make_minute_chunk(0, 22, 200)
    gc.collect()
    tracemalloc.start()
    res_mc = compute_factor_on_panel(MultiConsNativeFactor(), mc_panel)
    _, peak_mc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"[3] Multi-Consolidator 5m+15m+60m (22d x 240m x 200 syms = 1.06M pts):")
    print(f"    Timings                      : {res_mc.timings}")
    print(f"    Publications                 : {res_mc.publication_count}")
    print(f"    Peak memory                  : {peak_mc / (1024**2):.2f} MiB")
    print(f"    Native C++ calls             : {res_mc.native_stats}\n")

    # 4. 1-year 1-minute streaming (240 days x 240m x 200 syms = 11.52M pts, 20-day chunks)
    del mc_panel
    gc.collect()
    tracemalloc.start()
    chunks_1y = (_make_minute_chunk(d, min(20, 240 - d), 200) for d in range(0, 240, 20))
    res_1y = compute_factor_streaming(Minute5mNativeFactor(20), chunks_1y, keep_warmup_rows=True)
    _, peak_1y = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"[4] 1-Year 1m Streaming (240d x 240m x 200 syms = 11.52M pts, 12 chunks):")
    print(f"    Timings                      : {res_1y.timings} (chunks={res_1y.chunk_count})")
    print(f"    Publications                 : {res_1y.publication_count}")
    print(f"    Peak Python memory           : {peak_1y / (1024**2):.2f} MiB")
    print(f"    Native C++ calls             : {res_1y.native_stats}")
    print(f"    Throughput                   : {(240 * 240 * 200) / res_1y.timings['total_s'] / 1e6:.2f} M pts/s")


if __name__ == "__main__":
    main()
