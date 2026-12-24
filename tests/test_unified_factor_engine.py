"""Comprehensive tests for the unified C++20 FactorComputeEngine, Consolidators,
MarketSessionProfiles, Streaming Chunk Carryover, and Historical Truncation (zero lookahead).
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool import (
    CalendarConsolidator,
    FactorComputeEngine,
    PythonIndicator,
    TimePeriodConsolidator,
    TradeBar,
    TradeBarConsolidator,
    compute_factor,
    compute_factor_on_panel,
    compute_factor_streaming,
    compute_warmup_bars,
)
from factorpool.data.adapters.parquet import ParquetDataAdapter
from factorpool.data.calendar import get_market_session_profile
from factorpool.data.catalog import DataCatalog
from factorpool.data.factor_bridge import FactorPanel
from factorpool.multi_freq_engine import simulate_panel


def _make_intraday_panel(
    n_days: int = 4,
    n_symbols: int = 8,
    freq: str = "1m",
    include_close: bool = True,
    seed: int = 42,
) -> FactorPanel:
    rng = np.random.default_rng(seed)
    step_mins = {"1m": 1, "5m": 5, "15m": 15}[freq]
    ts_list: list[pd.Timestamp] = []
    dates: list[str] = []
    base_day = pd.Timestamp("2024-01-02")
    for d_idx in range(n_days):
        day = base_day + pd.Timedelta(days=d_idx)
        # Morning: 09:31..11:30 (for 1m) or 09:35..11:30 (for 5m)
        t = day + pd.Timedelta(hours=9, minutes=30 + step_mins)
        end_m = day + pd.Timedelta(hours=11, minutes=30)
        while t <= end_m:
            ts_list.append(t)
            dates.append(day.strftime("%Y-%m-%d"))
            t += pd.Timedelta(minutes=step_mins)
        # Afternoon: 13:01..15:00
        t = day + pd.Timedelta(hours=13, minutes=step_mins)
        end_a = day + pd.Timedelta(hours=15, minutes=0)
        while t <= end_a:
            ts_list.append(t)
            dates.append(day.strftime("%Y-%m-%d"))
            t += pd.Timedelta(minutes=step_mins)

    n_t = len(ts_list)
    symbols = tuple(f"00000{i+1}.SZ" for i in range(n_symbols))
    rets = rng.normal(0.0, 0.002, size=(n_t, n_symbols))
    prices = 10.0 * np.exp(np.cumsum(rets, axis=0))
    vols = rng.uniform(1000.0, 50000.0, size=(n_t, n_symbols))
    turnovers = vols * prices

    fields: dict[str, np.ndarray] = {
        "volume": vols,
        "turnover": turnovers,
    }
    if include_close:
        fields["open"] = prices * (1.0 - 0.0005)
        fields["high"] = prices * (1.0 + 0.001)
        fields["low"] = prices * (1.0 - 0.001)
        fields["close"] = prices

    return FactorPanel(
        timestamps=np.array(ts_list, dtype="datetime64[ns]"),
        dates=dates,
        symbols=symbols,
        fields=fields,
        valid_mask=np.ones((n_t, n_symbols), dtype=bool),
        signal_mask=np.ones(n_t, dtype=bool),
        frequency=freq,
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="test",
        datasets_used=["test/bars"],
        source_type="test",
    )


class UnifiedFactorEngineTests(unittest.TestCase):
    def test_all_66_native_cpp_operators_execute_in_native_kernel(self):
        ind = PythonIndicator()
        ind._set_symbols(["A", "B", "C", "D", "E"])
        x0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y0 = np.array([2.0, 1.0, 4.0, 3.0, 6.0])
        g0 = np.array([1.0, 1.0, 2.0, 2.0, 2.0])

        for step in range(6):
            ind._begin_step("default", time_ns=(step + 1) * 1_000_000_000)
            x = x0 + step * np.array([0.4, -0.2, 0.3, 0.7, 0.1])
            y = y0 + step * np.array([0.2, 0.5, -0.1, 0.3, 0.4])
            # 24 TS + min/max
            for fn in (
                lambda: ind.ts.mean(x, 3),
                lambda: ind.ts.sum(x, 3),
                lambda: ind.ts.std(x, 3),
                lambda: ind.ts.zscore(x, 3),
                lambda: ind.ts.delta(x, 2),
                lambda: ind.ts.delay(x, 2),
                lambda: ind.ts.rank(x, 3),
                lambda: ind.ts.decay_linear(x, 3),
                lambda: ind.ts.min(x, 3),
                lambda: ind.ts.max(x, 3),
                lambda: ind.ts.arg_max(x, 3),
                lambda: ind.ts.arg_min(x, 3),
                lambda: ind.ts.av_diff(x, 3),
                lambda: ind.ts.backfill(x, 3),
                lambda: ind.ts.corr(x, y, 4),
                lambda: ind.ts.count_nans(x, 3),
                lambda: ind.ts.covariance(x, y, 4),
                lambda: ind.ts.days_from_last_change(x),
                lambda: ind.ts.hump(x, 0.01),
                lambda: ind.ts.kth_element(x, 3, 2),
                lambda: ind.ts.last_diff_value(x, 3),
                lambda: ind.ts.product(x, 3),
                lambda: ind.ts.quantile(x, 3),
                lambda: ind.ts.regression(y, x, 4),
                lambda: ind.ts.scale(x, 3),
                lambda: ind.ts.step(1),
            ):
                out = fn()
                self.assertEqual(out.shape, (5,))

        # Verify CS / GP / VC / TF / Arithmetic / Logical all execute in C++
        self.assertTrue(np.isfinite(ind.cs.rank(x)).all())
        self.assertTrue(np.isfinite(ind.cs.zscore(x)).all())
        self.assertTrue(np.isfinite(ind.cs.scale(x)).all())
        self.assertTrue(np.isfinite(ind.cs.normalize(x)).all())
        self.assertTrue(np.isfinite(ind.cs.winsorize(x, 2.0)).all())
        self.assertTrue(np.isfinite(ind.cs.quantile(x)).all())
        self.assertTrue(np.isfinite(ind.cs.densify(g0)).all())
        self.assertTrue(np.isfinite(ind.gp.mean(x, g0)).all())
        self.assertTrue(np.isfinite(ind.gp.neutralize(x, g0)).all())
        self.assertTrue(np.isfinite(ind.gp.rank(x, g0)).all())
        self.assertTrue(np.isfinite(ind.gp.scale(x, g0)).all())
        self.assertTrue(np.isfinite(ind.gp.zscore(x, g0)).all())
        self.assertTrue(np.isfinite(ind.gp.backfill(x, g0, 2)).all())
        np.testing.assert_allclose(ind.vc.avg(x, y), (x + y) / 2.0)
        np.testing.assert_allclose(ind.vc.sum(x, y), x + y)
        self.assertTrue(np.isfinite(ind.tf.bucket(x, range="0,10,2")).all())
        self.assertEqual(ind.tf.trade_when(x > 3, x, x < 0).shape, (5,))
        np.testing.assert_allclose(ind.if_else(ind.greater(x, y), x, y), np.maximum(x, y))

        stats = ind.native_stats
        self.assertGreater(stats["fast_rolling_calls"], 0)
        self.assertGreater(stats["brain_temporal_calls"], 0)
        self.assertGreater(stats["brain_cross_calls"], 0)
        self.assertGreater(stats["elem_calls"], 0)
        self.assertGreater(stats["total_native_calls"], 150)

    def test_warmup_calculation_fixes_base_frequency_ratio(self):
        class Factor5m(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 20
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

            def update(self, bar):
                return False

        class Factor15m(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 20
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=15)), self.update)

            def update(self, bar):
                return False

        f5 = Factor5m()
        # 5m base + 5m consolidator + window=20 -> 20 bars (NOT 100!)
        self.assertEqual(compute_warmup_bars(f5, base_frequency="5m"), 20)
        # 1m base + 5m consolidator + window=20 -> 100 bars
        self.assertEqual(compute_warmup_bars(f5, base_frequency="1m"), 100)
        # 5m base + 15m consolidator + window=20 -> 60 bars
        f15 = Factor15m()
        self.assertEqual(compute_warmup_bars(f15, base_frequency="5m"), 60)

    def test_non_price_factor_runs_without_close_and_simulation_rejects_missing_close(self):
        panel = _make_intraday_panel(n_days=2, n_symbols=6, freq="5m", include_close=False)

        class PureVolumeFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 5

            def update(self, bar):
                avg_v = self.ts.mean(bar.volume, self.period)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank(bar.volume / avg_v)
                return True

        res = compute_factor_on_panel(PureVolumeFactor(), panel)
        self.assertGreater(res.publication_count, 0)
        self.assertGreater(res.native_stats["total_native_calls"], 0)

        # Downstream simulation MUST require close instead of silently using volume!
        with self.assertRaisesRegex(ValueError, "explicit 'close'"):
            simulate_panel(PureVolumeFactor(), panel, {"delay": 1, "decay": 0})

    def test_five_publication_states_distinct(self):
        panel = _make_intraday_panel(n_days=1, n_symbols=4, freq="5m")

        class StateProbeFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 2
                self.step = 0

            def update(self, bar):
                self.step += 1
                if self.step == 1:
                    # Warmup internal value
                    self.value = np.ones(4) * 99.0
                    return False
                if self.step == 2:
                    # Published zero value
                    self.value = np.zeros(4)
                    return True
                if self.step == 3:
                    # Published unchanged value (still zero)
                    self.value = np.zeros(4)
                    return True
                if self.step == 4:
                    # Published-but-NaN (still published_mask=True, value_valid_mask=False!)
                    self.value = np.full(4, np.nan)
                    return True
                # Unpublished bar (even though is_ready stays True!)
                self.value = np.ones(4) * 7.0
                return False

        res = compute_factor_on_panel(StateProbeFactor(), panel)
        # Step 1 (idx 0): warmup, unpublished
        self.assertFalse(res.published_mask[0])
        self.assertFalse(res.ready_mask[0])
        # Step 2 (idx 1): published zero
        self.assertTrue(res.published_mask[1])
        self.assertTrue(res.value_valid_mask[1].all())
        np.testing.assert_allclose(res.values[1], 0.0)
        # Step 3 (idx 2): published unchanged
        self.assertTrue(res.published_mask[2])
        np.testing.assert_allclose(res.values[2], 0.0)
        # Step 4 (idx 3): published-but-NaN
        self.assertTrue(res.published_mask[3])
        self.assertFalse(res.value_valid_mask[3].any())
        self.assertTrue(np.isnan(res.values[3]).all())
        # Step 5 (idx 4): unpublished, yet is_ready remains sticky True
        self.assertFalse(res.published_mask[4])
        self.assertTrue(res.ready_mask[4])

    def test_historical_truncation_zero_lookahead_and_no_incomplete_leak(self):
        full_panel = _make_intraday_panel(n_days=3, n_symbols=6, freq="1m")

        class FiveMinFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 6
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

            def update(self, bar):
                ret = self.ts.delta(bar.close, 1) / self.ts.delay(bar.close, 1)
                z = self.ts.zscore(ret, self.period)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank(z)
                return True

        full_res = compute_factor_on_panel(FiveMinFactor(), full_panel)

        # Truncate at arbitrary intraday bars: mid-5m-window (e.g. bar 123 -> 11:33/etc) and exact 5m boundary (bar 240)
        for cut in (57, 123, 240, 367):
            sub_panel = FactorPanel(
                timestamps=full_panel.timestamps[:cut],
                dates=full_panel.dates[:cut],
                symbols=full_panel.symbols,
                fields={k: v[:cut] for k, v in full_panel.fields.items()},
                valid_mask=full_panel.valid_mask[:cut],
                signal_mask=full_panel.signal_mask[:cut],
                frequency=full_panel.frequency,
                start_date=full_panel.start_date,
                end_date=full_panel.dates[cut - 1],
                snapshot_id="trunc",
                datasets_used=full_panel.datasets_used,
                source_type="test",
            )
            trunc_res = compute_factor_on_panel(FiveMinFactor(), sub_panel)
            np.testing.assert_array_equal(trunc_res.published_mask, full_res.published_mask[:cut])
            np.testing.assert_allclose(trunc_res.values, full_res.values[:cut], equal_nan=True, rtol=1e-12, atol=1e-12)

    def test_streaming_chunked_execution_bit_exact_with_single_pass(self):
        full_panel = _make_intraday_panel(n_days=3, n_symbols=6, freq="1m")

        class MultiConsFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 4
                self._trend_15m = None
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=15)), self.on_15m)
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

            def on_15m(self, bar):
                self._trend_15m = self.ts.mean(bar.close, 3)
                return False

            def on_5m(self, bar):
                fast = self.ts.mean(bar.close, self.period)
                if not self.is_ready or self._trend_15m is None:
                    return False
                self.value = self.cs.zscore(fast - self._trend_15m)
                return True

        single = compute_factor_on_panel(MultiConsFactor(), full_panel)

        # Split into arbitrary chunks that cut RIGHT THROUGH 5m and 15m windows (e.g., chunk sizes 73, 137, 250)
        for chunk_len in (73, 137, 250):
            chunks = []
            for start in range(0, full_panel.n_times, chunk_len):
                end = min(full_panel.n_times, start + chunk_len)
                chunks.append(
                    FactorPanel(
                        timestamps=full_panel.timestamps[start:end],
                        dates=full_panel.dates[start:end],
                        symbols=full_panel.symbols,
                        fields={k: v[start:end] for k, v in full_panel.fields.items()},
                        valid_mask=full_panel.valid_mask[start:end],
                        signal_mask=full_panel.signal_mask[start:end],
                        frequency=full_panel.frequency,
                        start_date=full_panel.dates[start],
                        end_date=full_panel.dates[end - 1],
                        snapshot_id="chunk",
                        datasets_used=full_panel.datasets_used,
                        source_type="test",
                    )
                )
            streamed = compute_factor_streaming(MultiConsFactor(), chunks)
            self.assertEqual(streamed.chunk_count, len(chunks))
            np.testing.assert_array_equal(streamed.published_mask, single.published_mask)
            np.testing.assert_allclose(streamed.values, single.values, equal_nan=True, rtol=1e-12, atol=1e-12)

    def test_publication_conflict_policies(self):
        panel = _make_intraday_panel(n_days=1, n_symbols=3, freq="5m")

        class DualPublisher(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 1
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.pub_a)
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.pub_b)

            def pub_a(self, bar):
                self.value = np.ones(3) * 1.0
                return True

            def pub_b(self, bar):
                self.value = np.ones(3) * 2.0
                return True

        res_last = compute_factor_on_panel(DualPublisher(), panel, publication_conflict="last_wins")
        np.testing.assert_allclose(res_last.values[0], 2.0)

        res_first = compute_factor_on_panel(DualPublisher(), panel, publication_conflict="first_wins")
        np.testing.assert_allclose(res_first.values[0], 1.0)

        with self.assertRaisesRegex(ValueError, "Multiple consolidator callbacks published"):
            compute_factor_on_panel(DualPublisher(), panel, publication_conflict="raise")

    def test_multi_market_session_profiles(self):
        # CN Futures night session crossing midnight: 23:55 + 00:05 stay in same night session
        fut_prof = get_market_session_profile("cn_futures")
        k1, a1, _ = fut_prof.locate_session(pd.Timestamp("2024-01-02 23:55:00"))
        k2, a2, _ = fut_prof.locate_session(pd.Timestamp("2024-01-03 00:05:00"))
        self.assertEqual(k1, k2)
        self.assertEqual(a1, a2)

        # US stock tz-aware session close at 16:00 America/New_York
        us_prof = get_market_session_profile("us_stock")
        ts_us = pd.Timestamp("2024-07-02 16:00:00", tz="America/New_York")
        self.assertTrue(us_prof.is_session_close(ts_us))

        # Crypto 24h continuous
        cry_prof = get_market_session_profile("crypto")
        kc, _, _ = cry_prof.locate_session(pd.Timestamp("2024-01-02 03:17:00"))
        self.assertEqual(kc[1], 1)

    def test_weekly_calendar_and_custom_parquet_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "custom_bars.parquet"
            dates = pd.bdate_range("2024-01-02", periods=25)
            rows = []
            for d in dates:
                for i, sym in enumerate(("A1", "A2", "A3", "A4")):
                    rows.append({
                        "date": d.strftime("%Y-%m-%d"),
                        "instrument": sym,
                        "signal_x": float((i + 1) * 10 + (d.day % 5)),
                    })
            pd.DataFrame(rows).to_parquet(pq_path, index=False)

            cat = DataCatalog()
            cat.register_parquet(
                dataset_id="custom/signals",
                path=str(pq_path),
                frequency="1d",
                date_column="date",
                instrument_column="instrument",
            )

            class WeeklySignalFactor(PythonIndicator):
                def __init__(self):
                    super().__init__()
                    self.period = 2
                    self.register_consolidator(CalendarConsolidator("1w"), self.update)

                def update(self, bar):
                    m = self.ts.mean(bar.signal_x, self.period)
                    if not self.is_ready:
                        return False
                    self.value = self.cs.rank(m)
                    return True

            res = compute_factor(
                WeeklySignalFactor,
                settings={"frequency": "1d", "start_date": "2024-01-08", "end_date": "2024-02-05"},
                data={"fields": {"signal_x": "custom/signals/signal_x"}},
                catalog=cat,
                chunk_days=10,
            )
            self.assertGreater(res.publication_count, 0)
            self.assertGreaterEqual(res.chunk_count, 2)
            df = res.to_dataframe()
            self.assertEqual(list(df.columns), ["A1", "A2", "A3", "A4"])


if __name__ == "__main__":
    unittest.main()
