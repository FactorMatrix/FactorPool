"""Comprehensive tests for LEAN-style Consolidators, PythonIndicator readiness/publication, and unified time semantics."""
from datetime import datetime, time, timedelta
import unittest

import numpy as np
import pandas as pd

from factorpool import (
    BaseConsolidator,
    PythonIndicator,
    TradeBar,
    TradeBarConsolidator,
)
from factorpool.data.factor_bridge import FactorPanel
from factorpool.multi_freq_engine import execute_indicator_on_panel, simulate_panel


def _make_minute_panel(
    dates=("2024-01-02", "2024-01-03"),
    symbols=("000001.XSHE", "000002.XSHE", "600000.XSHG"),
    morning_mins=120,   # 09:31 .. 11:30
    afternoon_mins=120, # 13:01 .. 15:00
    include_partial_tail=False,
):
    timestamps = []
    date_strs = []
    for d_str in dates:
        d = pd.Timestamp(d_str)
        for m in range(1, morning_mins + 1):
            ts = d + pd.Timedelta(hours=9, minutes=30 + m)
            timestamps.append(ts)
            date_strs.append(d_str)
        for m in range(1, afternoon_mins + 1):
            ts = d + pd.Timedelta(hours=13, minutes=m)
            timestamps.append(ts)
            date_strs.append(d_str)
    if include_partial_tail:
        # Add 2 bars into an incomplete 5m window (e.g. next day 09:31, 09:32)
        d_next = pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)
        for m in (1, 2):
            timestamps.append(d_next + pd.Timedelta(hours=9, minutes=30 + m))
            date_strs.append(d_next.strftime("%Y-%m-%d"))

    n_t = len(timestamps)
    n_s = len(symbols)
    t_idx = np.arange(n_t, dtype=np.float64)[:, None]
    s_idx = np.arange(n_s, dtype=np.float64)[None, :]

    # Deterministic distinct trajectories per symbol so rank/IC/returns are non-trivial
    close = 10.0 + 0.01 * t_idx * (1.0 + 0.5 * s_idx) + 0.2 * np.sin(t_idx / 7.0 + s_idx)
    open_ = close - 0.02
    high = close + 0.05
    low = close - 0.05
    volume = 100.0 + (t_idx % 10) * 10.0 + s_idx * 5.0
    amount = close * volume

    return FactorPanel(
        timestamps=np.array(timestamps, dtype="datetime64[ns]"),
        dates=date_strs,
        symbols=list(symbols),
        fields={
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": amount,
        },
        valid_mask=np.ones((n_t, n_s), dtype=bool),
        signal_mask=np.ones(n_t, dtype=bool),
        frequency="1m",
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="test-min",
        datasets_used=["cn/stock/base/1m"],
    )


class ConsolidatorTests(unittest.TestCase):
    def test_ohlcv_aggregation_lunch_break_and_incomplete_tail(self):
        panel = _make_minute_panel(dates=("2024-01-02",), morning_mins=120, afternoon_mins=120, include_partial_tail=True)
        cons = TradeBarConsolidator(timedelta(minutes=5))
        c_panel, end_indices = cons.consolidate_panel(panel, drop_incomplete_tail=True)

        # 240 mins / 5 mins = 48 complete 5m bars; 2-bar incomplete tail must be dropped
        self.assertEqual(c_panel.n_times, 48)
        self.assertEqual(len(end_indices), 48)

        # First 5m bar: 09:31..09:35 -> ends at 09:35
        self.assertEqual(pd.Timestamp(c_panel.timestamps[0]).time(), time(9, 35))
        # Bar 23 (index 23) is 11:26..11:30 -> ends at 11:30; bar 24 is 13:01..13:05 -> ends at 13:05
        self.assertEqual(pd.Timestamp(c_panel.timestamps[23]).time(), time(11, 30))
        self.assertEqual(pd.Timestamp(c_panel.timestamps[24]).time(), time(13, 5))

        # Exact OHLCV verification on first 5m window (indices 0..4, symbol 0)
        self.assertAlmostEqual(c_panel.fields["open"][0, 0], panel.fields["open"][0, 0])
        self.assertAlmostEqual(c_panel.fields["high"][0, 0], np.max(panel.fields["high"][0:5, 0]))
        self.assertAlmostEqual(c_panel.fields["low"][0, 0], np.min(panel.fields["low"][0:5, 0]))
        self.assertAlmostEqual(c_panel.fields["close"][0, 0], panel.fields["close"][4, 0])
        self.assertAlmostEqual(c_panel.fields["volume"][0, 0], np.sum(panel.fields["volume"][0:5, 0]))
        self.assertAlmostEqual(c_panel.fields["amount"][0, 0], np.sum(panel.fields["amount"][0:5, 0]))

    def test_calendar_weekly_and_monthly_consolidation(self):
        dates = pd.bdate_range("2024-01-02", "2024-02-15")
        n_t = len(dates)
        panel = FactorPanel(
            timestamps=dates.to_numpy(dtype="datetime64[ns]"),
            dates=[d.strftime("%Y-%m-%d") for d in dates],
            symbols=["A", "B"],
            fields={"close": np.arange(n_t * 2, dtype=np.float64).reshape(n_t, 2)},
            valid_mask=np.ones((n_t, 2), dtype=bool),
            signal_mask=np.ones(n_t, dtype=bool),
            frequency="1d",
            start_date="2024-01-02",
            end_date="2024-02-15",
            snapshot_id="test-cal",
            datasets_used=["cn/stock/base/1d"],
        )
        weekly_panel, _ = TradeBarConsolidator("1w").consolidate_panel(panel)
        monthly_panel, _ = TradeBarConsolidator("1mo").consolidate_panel(panel)
        self.assertEqual(weekly_panel.n_times, 7)
        self.assertEqual(monthly_panel.n_times, 2)
        self.assertEqual(monthly_panel.dates[0], "2024-01-31")
        self.assertEqual(monthly_panel.dates[1], "2024-02-15")

    def test_missing_bars_and_cross_sectional_synchronization(self):
        panel = _make_minute_panel(dates=("2024-01-02",), morning_mins=15, afternoon_mins=0)
        # Wipe out symbol 1 in the second 5m window (indices 5..9)
        panel.fields["close"][5:10, 1] = np.nan
        panel.fields["volume"][5:10, 1] = np.nan
        panel.valid_mask[5:10, 1] = False

        cons = TradeBarConsolidator(timedelta(minutes=5))
        c_panel, _ = cons.consolidate_panel(panel)
        self.assertEqual(c_panel.n_times, 3)
        # Window 1: symbol 1 is NaN, symbols 0 & 2 are valid and synchronized at 09:40
        self.assertTrue(np.isnan(c_panel.fields["close"][1, 1]))
        self.assertTrue(np.isfinite(c_panel.fields["close"][1, 0]))
        self.assertTrue(np.isfinite(c_panel.fields["close"][1, 2]))

    def test_streaming_night_session_and_custom_consolidator(self):
        emitted = []
        cons = TradeBarConsolidator(timedelta(minutes=5), field_rules={"custom_metric": "mean"})
        cons.register_handler(emitted.append)
        # Night session bars across midnight (23:56..00:00) stay in same night session
        for m, dt in enumerate([
            datetime(2024, 1, 2, 23, 56),
            datetime(2024, 1, 2, 23, 57),
            datetime(2024, 1, 2, 23, 58),
            datetime(2024, 1, 2, 23, 59),
            datetime(2024, 1, 3, 0, 0),
        ]):
            cons.update(TradeBar(time=dt, symbol="AU2406", open=10 + m, high=11 + m, low=9 + m,
                                 close=10.5 + m, volume=10, extras={"custom_metric": float(m)}))
        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(emitted[0].open, 10.0)
        self.assertAlmostEqual(emitted[0].close, 14.5)
        self.assertAlmostEqual(emitted[0].volume, 50.0)
        self.assertAlmostEqual(emitted[0].custom_metric, 2.0)

        # Custom consolidator subclassing BaseConsolidator
        class DoubleCloseConsolidator(BaseConsolidator):
            pass

        dc = DoubleCloseConsolidator(timedelta(minutes=10))
        self.assertIsInstance(dc, BaseConsolidator)

    def test_multi_consolidator_registration(self):
        panel = _make_minute_panel(dates=("2024-01-02",), morning_mins=30, afternoon_mins=0)

        class MultiPeriodFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.count_5m = 0
                self.count_15m = 0
                self.last_15m_close = None
                self.c5 = TradeBarConsolidator(timedelta(minutes=5))
                self.c15 = TradeBarConsolidator(timedelta(minutes=15))
                self.register_consolidator(self.c15, self.on_15m)
                self.register_consolidator(self.c5, self.on_5m)

            def on_15m(self, input):
                self.count_15m += 1
                self.last_15m_close = input.close
                return False

            def on_5m(self, input):
                self.count_5m += 1
                if self.last_15m_close is None:
                    return False
                self.value = self.cs.rank(input.close - self.last_15m_close)
                return True

        ind = MultiPeriodFactor()
        factors, pub_mask, _ = execute_indicator_on_panel(ind, panel)
        self.assertEqual(ind.count_5m, 6)
        self.assertEqual(ind.count_15m, 2)
        # Published only after first 15m bar arrives (at 09:45, 09:50, 09:55, 10:00 -> 4 pubs)
        self.assertEqual(int(pub_mask.sum()), 4)
        self.assertTrue(np.isfinite(factors[pub_mask]).all())


class UnifiedTimeSemanticsTests(unittest.TestCase):
    def test_readiness_vs_publication_returning_false_never_resets_is_ready(self):
        panel = _make_minute_panel(dates=("2024-01-02",), morning_mins=120, afternoon_mins=120)

        class TimedFactor(PythonIndicator):
            def __init__(self, period=3):
                super().__init__()
                self.period = period
                self.ready_history = []
                self.c5 = TradeBarConsolidator(timedelta(minutes=5))
                self.register_consolidator(self.c5, self.update)

            def update(self, input):
                ma = self.ts.mean(input.close, self.period)
                self.value = -self.cs.rank(input.close - ma)
                self.ready_history.append(self.is_ready)
                if not self.is_ready:
                    return False
                # Only publish <= 10:30
                return input.time.time() <= time(10, 30)

        ind = TimedFactor(period=3)
        _, pub_mask, _ = execute_indicator_on_panel(ind, panel)
        # 09:35(1), 09:40(2), 09:45(3->ready!) ... 10:30(12) => bars 3..12 = 10 publications
        self.assertEqual(int(pub_mask.sum()), 10)
        # Once is_ready became True at bar index 2 (3rd bar), it MUST stay True for all remaining 45 bars!
        self.assertEqual(ind.ready_history[:2], [False, False])
        self.assertTrue(all(ind.ready_history[2:]))

    def test_delay_zero_never_captures_pre_signal_returns_and_lunch_delay_uses_calendar(self):
        # Construct 6 bars around lunch: 11:28, 11:29, 11:30, 13:01, 13:02, 13:03
        ts = pd.to_datetime([
            "2024-01-02 11:28:00",
            "2024-01-02 11:29:00",
            "2024-01-02 11:30:00",
            "2024-01-02 13:01:00",
            "2024-01-02 13:02:00",
            "2024-01-02 13:03:00",
        ])
        # Huge jump from 11:29 -> 11:30 (pre-signal!), flat from 11:30 -> 13:01,
        # positive jump from 13:01 -> 13:02 for symbol A, negative for symbol B.
        close = np.array([
            [10.0, 10.0],  # 11:28
            [10.0, 10.0],  # 11:29
            [20.0, 5.0],   # 11:30 (signal fires here! Pre-signal jump must NOT be earned by delay=0!)
            [20.0, 5.0],   # 13:01 (delay=1 enters here!)
            [22.0, 4.5],   # 13:02 (+10% on A, -10% on B)
            [22.0, 4.5],   # 13:03
        ], dtype=np.float64)
        panel = FactorPanel(
            timestamps=ts.to_numpy(dtype="datetime64[ns]"),
            dates=["2024-01-02"] * 6,
            symbols=["A", "B"],
            fields={"close": close},
            valid_mask=np.ones((6, 2), dtype=bool),
            signal_mask=np.ones(6, dtype=bool),
            frequency="1m",
            start_date="2024-01-02",
            end_date="2024-01-02",
            snapshot_id="test-delay",
            datasets_used=["cn/stock/base/1m"],
        )

        class FireAt1130(PythonIndicator):
            def update(self, input):
                if input.time.time() == time(11, 30):
                    self.value = np.array([1.0, -1.0])
                    return True
                return False

        # delay=0: enters at 11:30 close -> earns 11:30->13:01 (0%) and 13:01->13:02 (+10% long A / +10% short B -> +10% total)
        # It MUST NOT earn the 11:29->11:30 (+100% / +50%) pre-signal jump!
        res_d0 = simulate_panel(FireAt1130(), panel, {"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0, "pasteurization": "ON"})
        # delay=1: 11:30 + 1 base bar (calendar) = 13:01 -> enters at 13:01 close -> earns 13:01->13:02 (+10%)
        res_d1 = simulate_panel(FireAt1130(), panel, {"delay": 1, "decay": 0, "neutralization": "MARKET", "truncation": 0, "pasteurization": "ON"})
        # delay=2: enters at 13:02 close -> misses 13:01->13:02 -> earns 0%
        res_d2 = simulate_panel(FireAt1130(), panel, {"delay": 2, "decay": 0, "neutralization": "MARKET", "truncation": 0, "pasteurization": "ON"})

        self.assertAlmostEqual(res_d0["series"]["daily_returns"][0], 0.10, places=6)
        self.assertAlmostEqual(res_d1["series"]["daily_returns"][0], 0.10, places=6)
        self.assertAlmostEqual(res_d2["series"]["daily_returns"][0], 0.0, places=6)

    def test_decay_counts_valid_publications_only(self):
        # 6 bars: publish at bar 0 (+1, -1), skip bars 1..3, publish at bar 4 (-1, +1)
        ts = pd.to_datetime([f"2024-01-02 09:{31+i:02d}:00" for i in range(6)])
        close = np.array([
            [10.0, 10.0],
            [10.0, 10.0],
            [10.0, 10.0],
            [10.0, 10.0],
            [10.0, 10.0],
            [11.0, 9.0],  # +10% on A, -10% on B at bar 4->5
        ], dtype=np.float64)
        panel = FactorPanel(
            timestamps=ts.to_numpy(dtype="datetime64[ns]"),
            dates=["2024-01-02"] * 6,
            symbols=["A", "B"],
            fields={"close": close},
            valid_mask=np.ones((6, 2), dtype=bool),
            signal_mask=np.ones(6, dtype=bool),
            frequency="1m",
            start_date="2024-01-02",
            end_date="2024-01-02",
            snapshot_id="test-decay",
            datasets_used=["cn/stock/base/1m"],
        )

        class SparseFactor(PythonIndicator):
            def update(self, input):
                if input.time.minute == 31:
                    self.value = np.array([1.0, -1.0])
                    return True
                if input.time.minute == 35:
                    self.value = np.array([-1.0, 1.0])
                    return True
                return False

        # With decay=1 (2-publication linear weights [1, 2]):
        # Publication #1 = [+1, -1], Publication #2 (at 09:35, after 3 skipped bars) = [-1, +1].
        # Because skipped bars do NOT advance decay, pub #2 blends with pub #1:
        # (1*[+1,-1] + 2*[-1,+1]) / 3 = [-1/3, +1/3] -> L1 normalized [-0.5, +0.5] -> bar 4->5 ret = -10%
        res = simulate_panel(SparseFactor(), panel, {"delay": 0, "decay": 1, "neutralization": "MARKET", "truncation": 0, "pasteurization": "ON"})
        self.assertEqual(res["metadata"]["publication_count"], 2)
        self.assertAlmostEqual(res["series"]["daily_returns"][0], -0.10, places=6)


if __name__ == "__main__":
    unittest.main()
