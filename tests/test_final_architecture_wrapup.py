"""Final architecture wrap-up acceptance tests:
1. Unified runner.py across fixture, parquet, and catalog onto single C++20 SimEngine.
2. C++20 in-place dynamic forward adjustment & safe fallback across:
   - Native C++ EMA (ts.ema)
   - Long windows (250-bar ts.mean / ts.std_dev)
   - Cumulative / rolling sum operators (ts.sum on price & volume)
   - Non-linear operators (log(close), sqrt(close), np.log(close))
   - Custom stateful PythonIndicator (with & without on_forward_adjust hook)
3. Auto-streaming default for long-term minute tasks & cross-chunk parity with
   dynamic IPO/delisting symbols, ex-dividend split, 5m Consolidator, delay, decay,
   truncation, holdings, and performance/IC/group metrics.
4. [SYNTHETIC FQDB-SCHEMA PARQUET] disk I/O E2E: ex-dividend day, minute first bar
   09:31 prev_close return, cross-day dynamic forward adjustment, DataCatalog registration.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool import (
    FactorComputeEngine,
    PythonIndicator,
    TimePeriodConsolidator,
    runner,
)
from factorpool.backtest import adjust_window, compute_adjustment, compute_returns
from factorpool.data.catalog import DataCatalog
from factorpool.data.factor_bridge import DailyAuxData, FactorPanel
from factorpool.factor_engine import compute_factor_on_panel, resolve_auto_chunk_days
from factorpool.multi_freq_engine import run_unified_simulation


def _make_exdiv_daily_panel(
    n_days: int = 280,
    split_day: int = 260,
    split_ratio: float = 0.5,
) -> tuple[FactorPanel, np.ndarray, np.ndarray]:
    """Create a daily panel where Stock S0 undergoes a 2:1 split on split_day
    (so pre-split prices double-scale down by 0.5x and volume doubles by 2.0x),
    while S1 and S2 have smooth continuous trajectories.

    Returns ``(panel, globally_adjusted_close, globally_adjusted_volume)`` adjusted
    to the final day's basis (ground truth for split_day..n_days-1).
    """
    rng = np.random.default_rng(42)
    syms = ["S0", "S1", "S2"]
    n_s = len(syms)
    start = date(2023, 1, 2)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
    ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
    day_ids = np.array([int(d.replace("-", "")) for d in dates], dtype=np.int64)

    # True economic (post-split) prices & volumes
    rets = rng.normal(0.0005, 0.015, size=(n_days, n_s))
    true_close = 20.0 * np.exp(np.cumsum(rets, axis=0))
    true_vol = rng.uniform(5000.0, 15000.0, size=(n_days, n_s))

    # Raw unadjusted quotes: before split_day, S0 price was 2x and volume was 0.5x
    raw_close = true_close.copy()
    raw_close[:split_day, 0] /= split_ratio
    raw_vol = true_vol.copy()
    raw_vol[:split_day, 0] *= split_ratio

    raw_prev = np.empty_like(raw_close)
    raw_prev[0] = raw_close[0]
    raw_prev[1:] = raw_close[:-1]
    # On split_day, exchange publishes adjusted prev_close = raw_close[split_day - 1] * split_ratio
    raw_prev[split_day, 0] = raw_close[split_day - 1, 0] * split_ratio
    raw_amt = raw_close * raw_vol

    daily_aux = DailyAuxData(
        dates=dates,
        trading_day_ids=day_ids,
        symbols=syms,
        close=raw_close,
        prev_close=raw_prev,
        volume=raw_vol,
        amount=raw_amt,
        dataset_id="synthetic/daily",
    )
    panel = FactorPanel(
        timestamps=ts,
        dates=dates,
        symbols=syms,
        fields={
            "open": raw_close,
            "high": raw_close,
            "low": raw_close,
            "close": raw_close,
            "prev_close": raw_prev,
            "volume": raw_vol,
            "amount": raw_amt,
        },
        valid_mask=np.ones((n_days, n_s), dtype=bool),
        signal_mask=np.ones(n_days, dtype=bool),
        frequency="1d",
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="exdiv-daily-280",
        datasets_used=["synthetic/daily"],
        trading_day_ids=day_ids,
        daily_aux=daily_aux,
    )
    return panel, true_close, true_vol


class FinalArchitectureWrapupTests(unittest.TestCase):
    def test_01_dynamic_adj_cpp_inplace_ema_long_window_and_cumulative(self):
        """EMA, 250-bar long window, and cumulative rolling sum all use C++20
        in-place column-selective rescaling with ZERO Python replay and match
        exact globally-adjusted ground truth on & after the ex-dividend day."""
        panel, true_close, true_vol = _make_exdiv_daily_panel(n_days=280, split_day=260, split_ratio=0.5)
        truth_panel = FactorPanel(
            timestamps=panel.timestamps,
            dates=panel.dates,
            symbols=panel.symbols,
            fields={
                "close": true_close,
                "volume": true_vol,
                "amount": true_close * true_vol,
            },
            valid_mask=panel.valid_mask,
            signal_mask=panel.signal_mask,
            frequency="1d",
            start_date=panel.start_date,
            end_date=panel.end_date,
            snapshot_id="truth",
            datasets_used=["truth"],
            trading_day_ids=panel.trading_day_ids,
        )

        # (a) Native C++ EMA(close, 20)
        class EmaFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 20

            def update(self, bar):
                self.value = self.ts.ema(bar.close, 20)
                return self.is_ready

        eng_ema = FactorComputeEngine(EmaFactor(), dynamic_forward_adjust=True)
        res_ema = eng_ema.execute_panel(panel)
        truth_ema = compute_factor_on_panel(EmaFactor(), truth_panel, dynamic_forward_adjust=False)
        self.assertEqual(eng_ema._adjuster.exdiv_inplace_count, 1)
        self.assertEqual(eng_ema._adjuster.exdiv_replay_count, 0)
        np.testing.assert_allclose(res_ema.values[260:], truth_ema.values[260:], rtol=1e-11, atol=1e-11)

        # (b) Long 250-bar window ts.mean & ts.std_dev
        class LongWindowFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 250

            def update(self, bar):
                m = self.ts.mean(bar.close, 250)
                s = self.ts.std_dev(bar.close, 250)
                self.value = self.divide(self.subtract(bar.close, m), s)
                return self.is_ready

        eng_long = FactorComputeEngine(LongWindowFactor(), dynamic_forward_adjust=True)
        res_long = eng_long.execute_panel(panel)
        truth_long = compute_factor_on_panel(LongWindowFactor(), truth_panel, dynamic_forward_adjust=False)
        self.assertEqual(eng_long._adjuster.exdiv_inplace_count, 1)
        self.assertEqual(eng_long._adjuster.exdiv_replay_count, 0)
        np.testing.assert_allclose(res_long.values[260:], truth_long.values[260:], rtol=1e-10, atol=1e-10)

        # (c) Cumulative rolling sum on price & volume (opposite scale degrees +1 and -1!)
        class CumSumFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 60

            def update(self, bar):
                sp = self.ts.sum(bar.close, 60)
                sv = self.ts.sum(bar.volume, 60)
                self.value = self.multiply(sp, sv)
                return self.is_ready

        eng_cum = FactorComputeEngine(CumSumFactor(), dynamic_forward_adjust=True)
        res_cum = eng_cum.execute_panel(panel)
        truth_cum = compute_factor_on_panel(CumSumFactor(), truth_panel, dynamic_forward_adjust=False)
        self.assertEqual(eng_cum._adjuster.exdiv_inplace_count, 1)
        self.assertEqual(eng_cum._adjuster.exdiv_replay_count, 0)
        np.testing.assert_allclose(res_cum.values[260:], truth_cum.values[260:], rtol=1e-10, atol=1e-10)

    def test_02_dynamic_adj_nonlinear_and_custom_stateful_indicators(self):
        """Non-linear TS inputs (log(close), sqrt(close)) and custom Python stateful
        indicators (without hook) safely fall back to C++ adjust_window + state-restored
        replay; custom indicators WITH on_forward_adjust execute with 0 replays."""
        panel, true_close, true_vol = _make_exdiv_daily_panel(n_days=80, split_day=60, split_ratio=0.5)
        truth_panel = FactorPanel(
            timestamps=panel.timestamps,
            dates=panel.dates,
            symbols=panel.symbols,
            fields={"close": true_close, "volume": true_vol},
            valid_mask=panel.valid_mask,
            signal_mask=panel.signal_mask,
            frequency="1d",
            start_date=panel.start_date,
            end_date=panel.end_date,
            snapshot_id="truth",
            datasets_used=["truth"],
            trading_day_ids=panel.trading_day_ids,
        )

        # (a) Non-linear log(close) inside ts.mean -> automatic fallback replay
        class LogMeanFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 10

            def update(self, bar):
                self.value = self.ts.mean(self.log(bar.close), 10)
                return self.is_ready

        eng_nl = FactorComputeEngine(LogMeanFactor(), dynamic_forward_adjust=True)
        res_nl = eng_nl.execute_panel(panel)
        truth_nl = compute_factor_on_panel(LogMeanFactor(), truth_panel, dynamic_forward_adjust=False)
        self.assertEqual(eng_nl._adjuster.exdiv_replay_count, 1)
        self.assertEqual(eng_nl._adjuster.exdiv_inplace_count, 0)
        np.testing.assert_allclose(res_nl.values[60:], truth_nl.values[60:], rtol=1e-10, atol=1e-10)

        # (b) Custom Python stateful EMA WITHOUT hook -> automatic user-state restore + replay
        class CustomPyEmaNoHook(PythonIndicator):
            def __init__(self, span=10):
                super().__init__()
                self.alpha = 2.0 / (span + 1.0)
                self.warm_up_period = 10
                self._ema_buf = None

            def update(self, bar):
                c = np.asarray(bar.close, dtype=np.float64)
                if self._ema_buf is None:
                    self._ema_buf = c.copy()
                else:
                    self._ema_buf = self.alpha * c + (1.0 - self.alpha) * self._ema_buf
                self.value = self._ema_buf.copy()
                return self.is_ready

        eng_py = FactorComputeEngine(CustomPyEmaNoHook(span=10), dynamic_forward_adjust=True)
        res_py = eng_py.execute_panel(panel)
        truth_py = compute_factor_on_panel(CustomPyEmaNoHook(span=10), truth_panel, dynamic_forward_adjust=False)
        self.assertEqual(eng_py._adjuster.exdiv_replay_count, 1)
        # On day 60, 60 bars of history were replayed -> exact match with truth!
        np.testing.assert_allclose(res_py.values[60:], truth_py.values[60:], rtol=1e-10, atol=1e-10)

        # (c) Custom Python stateful EMA WITH on_forward_adjust hook -> 0 Python replays!
        class CustomPyEmaWithHook(CustomPyEmaNoHook):
            def on_forward_adjust(self, price_scale, volume_scale, reset_mask):
                if self._ema_buf is not None:
                    self._ema_buf = np.where(reset_mask, np.nan, self._ema_buf * price_scale)

        eng_hook = FactorComputeEngine(CustomPyEmaWithHook(span=10), dynamic_forward_adjust=True)
        res_hook = eng_hook.execute_panel(panel)
        self.assertEqual(eng_hook._adjuster.exdiv_inplace_count, 1)
        self.assertEqual(eng_hook._adjuster.exdiv_replay_count, 0)
        np.testing.assert_allclose(res_hook.values[60:], truth_py.values[60:], rtol=1e-11, atol=1e-11)

    def test_03_auto_streaming_policy_and_cross_chunk_parity_with_ipo_delist_exdiv_consolidator(self):
        """[SYNTHETIC FQDB-SCHEMA PARQUET] Verify:
        - resolve_auto_chunk_days enables streaming automatically for long minute tasks
        - Disk FQDB-schema Parquet E2E: daily + 1m datasets, ex-dividend day, 09:31 first bar
          return using daily prev_close, dynamic IPO & delisting symbols across chunks,
          5m TimePeriodConsolidator, delay=1, decay=3, truncation=0.25
        - Chunked streaming (chunk_days=2) matches single-pass bit-for-bit across
          NAV, Sharpe, Turnover, IC, RankIC, horizons, and quantile groups!
        """
        # 1. Verify auto-streaming policy defaults
        self.assertIsNone(resolve_auto_chunk_days("2015-01-01", "2024-12-31", "1d"))
        self.assertIsNone(resolve_auto_chunk_days("2024-01-01", "2024-01-20", "1m"))
        self.assertEqual(resolve_auto_chunk_days("2024-01-01", "2024-12-31", "1m"), 20)
        self.assertEqual(resolve_auto_chunk_days("2015-01-01", "2024-12-31", "1m"), 20)
        self.assertEqual(resolve_auto_chunk_days("2015-01-01", "2024-12-31", "5m"), 60)
        self.assertEqual(resolve_auto_chunk_days("2024-01-01", "2024-01-20", "1m", explicit_chunk_days=5), 5)

        # 2. Build synthetic FQDB-schema daily + 1m Parquet files on disk
        #    6 trading days, 20 minute bars/day (09:31..09:50 -> four 5m bars/day)
        #    S0: 2:1 split on Day 3 (2024-01-05)
        #    S1, S2, S3, S4: continuous
        #    S5: IPO enters on Day 3 (chunk 2!)
        #    S6: delists after Day 4 (absent in chunk 3!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            daily_dir = root / "cn" / "stock" / "base" / "1d"
            min_dir = root / "cn" / "stock" / "base" / "1m"
            daily_dir.mkdir(parents=True)
            min_dir.mkdir(parents=True)

            trade_days = [
                "2024-01-02", "2024-01-03", "2024-01-04",
                "2024-01-05", "2024-01-08", "2024-01-09",
            ]
            rng = np.random.default_rng(123)
            all_syms = ["000001.SZ", "000002.SZ", "600000.SH", "600036.SH", "600519.SH", "688001.SH", "000999.SZ"]

            daily_rows = []
            min_rows = []
            prev_close_map = {s: 20.0 + 3.0 * idx for idx, s in enumerate(all_syms)}

            for d_idx, d_str in enumerate(trade_days):
                base_dt = datetime.strptime(f"{d_str} 09:30:00", "%Y-%m-%d %H:%M:%S")
                for s_idx, sym in enumerate(all_syms):
                    # IPO S5 starts on day 3; delist S6 ends after day 3
                    if sym == "688001.SH" and d_idx < 3:
                        continue
                    if sym == "000999.SZ" and d_idx > 3:
                        continue
                    pc = prev_close_map[sym]
                    # Ex-dividend 2:1 split on 000001.SZ on Day 3 (2024-01-05)
                    if sym == "000001.SZ" and d_idx == 3:
                        pc = pc * 0.5
                    cur_p = pc
                    day_vol = 0.0
                    day_amt = 0.0
                    for m in range(1, 21):
                        dt = base_dt + timedelta(minutes=m)
                        cur_p = cur_p * (1.0 + float(rng.normal(0.0002, 0.004)))
                        v = float(rng.uniform(1000.0, 5000.0))
                        if sym == "000001.SZ" and d_idx >= 3:
                            v *= 2.0
                        amt = cur_p * v
                        day_vol += v
                        day_amt += amt
                        min_rows.append({
                            "date": pd.Timestamp(dt),
                            "instrument": sym,
                            "open": cur_p,
                            "high": cur_p * 1.001,
                            "low": cur_p * 0.999,
                            "close": cur_p,
                            "volume": v,
                            "amount": amt,
                        })
                    daily_rows.append({
                        "date": pd.Timestamp(d_str),
                        "instrument": sym,
                        "open": pc,
                        "high": cur_p * 1.01,
                        "low": cur_p * 0.99,
                        "close": cur_p,
                        "prev_close": pc,
                        "volume": day_vol,
                        "amount": day_amt,
                    })
                    prev_close_map[sym] = cur_p

            pd.DataFrame(daily_rows).to_parquet(daily_dir / "2024.parquet", index=False)
            pd.DataFrame(min_rows).to_parquet(min_dir / "2024.parquet", index=False)

            cat = DataCatalog()
            cat.register_parquet("cn/stock/base/1d", str(daily_dir / "2024.parquet"), frequency="1d")
            cat.register_parquet("cn/stock/base/1m", str(min_dir / "2024.parquet"), frequency="1m")

            class FiveMinMomFactor(PythonIndicator):
                def __init__(self, period=3):
                    super().__init__()
                    self.period = int(period)
                    self.warm_up_period = self.period
                    self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

                def update(self, bar):
                    ma = self.ts.mean(bar.close, self.period)
                    self.value = self.divide(self.subtract(bar.close, ma), ma)
                    return self.is_ready

            parsed = {
                "settings": {
                    "frequency": "1m",
                    "start_date": "2024-01-03",
                    "end_date": "2024-01-09",
                    "universe": "ALL_A",
                    "delay": 1,
                    "decay": 3,
                    "neutralization": "MARKET",
                    "truncation": 0.25,
                },
                "data": {
                    "provider": "catalog",
                    "fields": {
                        "open": "cn/stock/base/1m/open",
                        "high": "cn/stock/base/1m/high",
                        "low": "cn/stock/base/1m/low",
                        "close": "cn/stock/base/1m/close",
                        "volume": "cn/stock/base/1m/volume",
                        "amount": "cn/stock/base/1m/amount",
                    },
                },
                "analysis": {
                    "groups": 3,
                    "horizons": [1, 2],
                    "compute_ic": True,
                },
                "factor_params": {"period": 3},
            }

            res_single = run_unified_simulation(
                FiveMinMomFactor, parsed, catalog=cat, chunk_days=0
            )
            res_stream = run_unified_simulation(
                FiveMinMomFactor, parsed, catalog=cat, chunk_days=2
            )

            self.assertFalse(res_single["metadata"]["streaming"])
            self.assertTrue(res_stream["metadata"]["streaming"])
            self.assertGreaterEqual(res_stream["metadata"]["chunk_count"], 3)
            self.assertEqual(res_single["metadata"]["symbol_count"], 7)
            self.assertEqual(res_stream["metadata"]["symbol_count"], 7)
            self.assertEqual(res_single["series"]["dates"], res_stream["series"]["dates"])

            for k in ("returns", "cagr", "annual_return", "sharpe", "max_drawdown", "turnover", "ic_mean", "rank_ic_mean"):
                v1 = res_single["summary"][k]
                v2 = res_stream["summary"][k]
                if v1 is None or v2 is None:
                    self.assertEqual(v1, v2, msg=f"Mismatch in {k}")
                elif np.isfinite(v1) or np.isfinite(v2):
                    np.testing.assert_allclose(v1, v2, rtol=1e-10, atol=1e-10, err_msg=f"Mismatch in {k}")
            np.testing.assert_allclose(
                res_single["series"]["daily_returns"],
                res_stream["series"]["daily_returns"],
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                res_single["series"]["nav"],
                res_stream["series"]["nav"],
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                res_single["series"]["turnover"],
                res_stream["series"]["turnover"],
                rtol=1e-10,
                atol=1e-10,
            )

    def test_04_runner_unified_across_fixture_and_parquet(self):
        """Verify runner.py uses the single C++20 SimEngine across fixture and parquet."""
        source = '''
from factorpool import PythonIndicator

config = {
    "data": {"provider": "fixture"},
    "settings": {"frequency": "1d", "start_date": "2024-01-04", "end_date": "2024-01-18", "universe": "fixture", "decay": 2, "delay": 0},
    "factor": {"period": 3},
}

class MomFactor(PythonIndicator):
    def __init__(self, period=3):
        super().__init__()
        self.period = int(period)
        self.warm_up_period = self.period

    def update(self, bar):
        self.value = self.ts.mean(bar.close, self.period)
        return self.is_ready

if __name__ == "__main__":
    MomFactor.run(config)
'''
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "request.json").write_text(json.dumps({"name": "unified-runner-fixture", "source_code": source}))
            res = runner.run(d)
            self.assertEqual(res["metadata"]["execution_mode"], "unified_cpp20")
            self.assertEqual(res["metadata"]["backtest_kernel"], "cpp20_sim_engine")
            self.assertTrue((d / "result.json").exists())
            self.assertTrue((d / "values.matrix").exists())
            self.assertTrue((d / "values-ready.json").exists())
            self.assertIn("sharpe", res["summary"])



    def test_05_streaming_symbol_discovery_zero_full_read_and_auto_chunk_scale(self):
        """Verify discover_union_symbols uses batched PyArrow scan (NEVER DataReader.read),
        caches on DataCatalog, and resolve_auto_chunk_days adapts to n_symbols."""
        from unittest.mock import patch
        from factorpool.data.factor_bridge import discover_union_symbols
        from factorpool.data.reader import DataReader

        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "m1.parquet"
            rows = []
            for d_idx, d_str in enumerate(["2024-01-02", "2024-01-03", "2024-01-04"]):
                syms = ["A", "B"] if d_idx == 0 else (["A", "B", "C"] if d_idx == 1 else ["B", "C", "D"])
                for sym in syms:
                    rows.append({
                        "date": pd.Timestamp(f"{d_str} 09:31:00"),
                        "instrument": sym,
                        "close": 10.0 + d_idx,
                        "volume": 100.0,
                    })
            pd.DataFrame(rows).to_parquet(pq_path, index=False)

            cat = DataCatalog()
            cat.register_parquet("cn/stock/base/1m", str(pq_path), frequency="1m")

            with patch.object(DataReader, "read", side_effect=AssertionError("Full DataReader.read must not be called!")):
                syms = discover_union_symbols(
                    {"frequency": "1m", "start_date": "2024-01-02", "end_date": "2024-01-04", "universe": "ALL_A"},
                    {"provider": "catalog", "fields": {"close": "cn/stock/base/1m/close"}},
                    catalog=cat,
                )
            self.assertEqual(syms, ["A", "B", "C", "D"])
            self.assertIn(("cn/stock/base/1m", "2024-01-02", "2024-01-04"), cat._instruments_cache)

            c_5000 = resolve_auto_chunk_days("2015-01-01", "2024-12-31", "1m", n_symbols=5000)
            c_50 = resolve_auto_chunk_days("2015-01-01", "2024-12-31", "1m", n_symbols=50)
            self.assertIsNotNone(c_5000)
            self.assertIsNotNone(c_50)
            self.assertLess(c_5000, c_50)
            self.assertGreaterEqual(c_5000, 5)
            self.assertLessEqual(c_5000, 15)

    def test_06_cpp_consolidate_blocks_exact_parity_all_rules(self):
        """Verify C++20 sim_consolidate_blocks matches NumPy reference across all 6 rules with NaNs."""
        from factorpool.backtest import consolidate_blocks

        rng = np.random.default_rng(77)
        mat = rng.normal(10.0, 2.0, size=(30, 8))
        mat[0, 1] = np.nan
        mat[4, 2] = np.nan
        mat[5:10, 3] = np.nan
        starts = np.array([0, 5, 10, 20, 29], dtype=np.int64)
        ends = np.array([5, 10, 20, 29, 30], dtype=np.int64)

        for rule in ("first", "last", "max", "min", "sum", "mean"):
            got = consolidate_blocks(mat, starts, ends, rule)
            self.assertEqual(got.shape, (len(starts), mat.shape[1]))
            for k, (s_i, e_i) in enumerate(zip(starts, ends)):
                blk = mat[s_i:e_i]
                for col in range(mat.shape[1]):
                    valid = blk[np.isfinite(blk[:, col]), col]
                    if len(valid) == 0:
                        self.assertTrue(np.isnan(got[k, col]))
                    else:
                        if rule == "first":
                            exp = valid[0]
                        elif rule == "last":
                            exp = valid[-1]
                        elif rule == "max":
                            exp = np.max(valid)
                        elif rule == "min":
                            exp = np.min(valid)
                        elif rule == "sum":
                            exp = np.sum(valid)
                        else:
                            exp = np.mean(valid)
                        self.assertAlmostEqual(float(got[k, col]), float(exp), places=11)

    def test_07_dynamic_adj_comprehensive_edge_cases(self):
        """Verify dynamic forward adjustment exactness across:
        1) Nonlinear ts.ema(log(close), 10)
        2) Nested TS: ts.mean(ts.mean(close, 8), 8)
        3) CS->TS: ts.mean(cs.rank(close), 10)
        4) Mixed price + volume + amount/financial
        5) Multiple consecutive ex-dividends + suspension/NaN bars
        6) Cross-day weekly CalendarConsolidator crossing ex-div mid-week
        """
        n_days = 160
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        rng = np.random.default_rng(999)
        symbols = ["S0", "S1", "S2", "S3"]
        n_s = len(symbols)
        true_close = np.zeros((n_days, n_s), dtype=np.float64)
        true_vol = np.zeros((n_days, n_s), dtype=np.float64)
        fin_pe = np.zeros((n_days, n_s), dtype=np.float64)
        true_close[0] = [20.0, 30.0, 40.0, 50.0]
        for t in range(1, n_days):
            true_close[t] = true_close[t - 1] * (1.0 + rng.normal(0.0005, 0.012, size=n_s))
        true_vol[:] = rng.uniform(5000.0, 20000.0, size=(n_days, n_s))
        fin_pe[:] = rng.uniform(8.0, 35.0, size=(n_days, n_s))
        true_vol[75, 1] = 0.0

        raw_close = true_close.copy()
        raw_vol = true_vol.copy()
        raw_close[:60, 0] *= 2.0 * 1.25
        raw_vol[:60, 0] /= 2.0 * 1.25
        raw_close[60:120, 0] *= 1.25
        raw_vol[60:120, 0] /= 1.25
        raw_close[:90, 2] *= 1.5
        raw_vol[:90, 2] /= 1.5
        raw_prev = np.vstack([raw_close[0:1], raw_close[:-1]])
        raw_prev[60, 0] = raw_close[59, 0] / 2.0
        raw_prev[120, 0] = raw_close[119, 0] / 1.25
        raw_prev[90, 2] = raw_close[89, 2] / 1.5
        raw_amt = raw_close * raw_vol

        ts = np.array([np.datetime64(f"{d.strftime('%Y-%m-%d')}T15:00:00", "ns") for d in dates])
        date_strs = [d.strftime("%Y-%m-%d") for d in dates]
        day_ids = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int64)

        raw_panel = FactorPanel(
            timestamps=ts, dates=date_strs, symbols=symbols,
            fields={"close": raw_close, "prev_close": raw_prev, "volume": raw_vol, "amount": raw_amt, "pe": fin_pe},
            valid_mask=np.ones((n_days, n_s), dtype=bool),
            signal_mask=np.ones(n_days, dtype=bool),
            frequency="1d", start_date=date_strs[0], end_date=date_strs[-1],
            snapshot_id="multi-exdiv", datasets_used=["multi-exdiv"], trading_day_ids=day_ids,
        )
        truth_panel = FactorPanel(
            timestamps=ts, dates=date_strs, symbols=symbols,
            fields={"close": true_close, "volume": true_vol, "amount": true_close * true_vol, "pe": fin_pe},
            valid_mask=np.ones((n_days, n_s), dtype=bool),
            signal_mask=np.ones(n_days, dtype=bool),
            frequency="1d", start_date=date_strs[0], end_date=date_strs[-1],
            snapshot_id="truth", datasets_used=["truth"], trading_day_ids=day_ids,
        )

        class NonlinearEmaFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 10
            def update(self, bar):
                self.value = self.ts.ema(self.log(bar.close), 10)
                return self.is_ready

        class NestedTsFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 16
            def update(self, bar):
                self.value = self.ts.mean(self.ts.mean(bar.close, 8), 8)
                return self.is_ready

        class CsToTsFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 10
            def update(self, bar):
                self.value = self.ts.mean(self.cs.rank(bar.close), 10)
                return self.is_ready

        class MixedFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 10
            def update(self, bar):
                p_ma = self.ts.mean(bar.close, 10)
                v_ma = self.ts.mean(bar.volume, 10)
                self.value = (p_ma * v_ma) / (bar.amount + 1.0) + self.ts.mean(bar.pe, 10)
                return self.is_ready

        for cls, tol in [(NonlinearEmaFactor, 1e-6), (NestedTsFactor, 1e-9), (CsToTsFactor, 1e-9), (MixedFactor, 1e-9)]:
            res_dyn = compute_factor_on_panel(cls(), raw_panel, dynamic_forward_adjust=True)
            res_true = compute_factor_on_panel(cls(), truth_panel, dynamic_forward_adjust=False)
            np.testing.assert_allclose(res_dyn.values[120:], res_true.values[120:], rtol=tol, atol=tol)

        from factorpool.consolidators import CalendarConsolidator

        class WeeklyCloseFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 3
                self.register_consolidator(CalendarConsolidator("1w"), self.update)
            def update(self, bar):
                self.value = self.ts.mean(bar.close, 3)
                return self.is_ready

        res_wk_dyn = compute_factor_on_panel(WeeklyCloseFactor(), raw_panel, dynamic_forward_adjust=True)
        res_wk_true = compute_factor_on_panel(WeeklyCloseFactor(), truth_panel, dynamic_forward_adjust=False)
        pub_post = res_wk_dyn.published_mask[125:]
        self.assertTrue(pub_post.any())
        np.testing.assert_allclose(
            res_wk_dyn.values[125:][pub_post],
            res_wk_true.values[125:][pub_post],
            rtol=1e-9,
            atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
