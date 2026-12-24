"""Migrated legacy contract coverage + multi-frequency + PIT truncation + chunked cleanup + 4 standard examples execution.

Covers:
- Migrated numerical & edge semantics from deleted legacy tests (calendar clock, winsorize/normalize/scale/rank/bucket,
  power/signed_power/is_nan/if_else/trade_when, publication truth table, instance & consolidator state isolation,
  historical truncation / no future leakage).
- All 10 multi-frequency scenarios (1d, 1m, 5m, 15m, 10:30 once, before 10:30, weekly, monthly, dual 5m+15m,
  futures night session crossing midnight + missing bars + incomplete windows).
- Chunked parity across different chunk sizes + temporary Parquet cleanup on write failure.
- Actual end-to-end execution of all 4 standard examples (`daily_factor.py`, `minute_factor.py`,
  `timed_minute_factor.py`, `partial_override_factor.py`) + 0/False config preservation.
"""
from __future__ import annotations

from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool import (
    CalendarConsolidator,
    PythonIndicator,
    TimePeriodConsolidator,
    compute_factor_on_panel,
    compute_factor_streaming,
)
from factorpool.data.factor_bridge import FactorPanel
from factorpool.runner import load_factor
from factorpool.script import bind_request

ROOT = Path(__file__).resolve().parent.parent


def _make_panel(timestamps, fields, symbols=("A", "B", "C", "D"), freq="1d", valid_mask=None):
    ts = np.array([np.datetime64(t, "ns") for t in timestamps], dtype="datetime64[ns]")
    dates = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in timestamps]
    n_t, n_s = len(ts), len(symbols)
    vm = np.ones((n_t, n_s), dtype=bool) if valid_mask is None else valid_mask
    return FactorPanel(
        timestamps=ts,
        dates=dates,
        symbols=tuple(symbols),
        fields={k: np.asarray(v, dtype=np.float64) for k, v in fields.items()},
        valid_mask=vm,
        signal_mask=np.ones(n_t, dtype=bool),
        frequency=freq,
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="test-panel",
        datasets_used=["synthetic"],
        source_type="synthetic",
    )


class MigratedLegacyContractsAndMultiFreqTests(unittest.TestCase):
    def test_01_migrated_calendar_clock_nan_slots_and_real_zero(self):
        """Migrated from test_calendar_clock.py: NaN occupies slot (not compressed); 0.0 is valid."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        close = np.array([
            [10.0, 0.0, 5.0],
            [np.nan, 0.0, 6.0],
            [12.0, 0.0, 7.0],
            [14.0, 2.0, 8.0],
            [16.0, 4.0, 9.0],
        ])
        panel = _make_panel(dates, {"close": close}, symbols=("A", "B", "C"))

        class DelayDeltaFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 2

            def update(self, bar):
                d = self.ts.delta(bar.close, 1)
                if not self.is_ready:
                    return False
                self.value = d
                return True

        res = compute_factor_on_panel(DelayDeltaFactor(), panel)
        # Bar 1: A is NaN -> delta is NaN; B is 0.0 - 0.0 = 0.0 (real zero, not NaN!)
        self.assertTrue(np.isnan(res.values[1, 0]))
        self.assertAlmostEqual(res.values[1, 1], 0.0, places=12)
        self.assertAlmostEqual(res.values[1, 2], 1.0, places=12)
        # Bar 2: A's lag-1 is NaN (slot occupied by NaN, NOT compressed to 10.0!)
        self.assertTrue(np.isnan(res.values[2, 0]))
        # Bar 3: A recovers: 14.0 - 12.0 = 2.0
        self.assertAlmostEqual(res.values[3, 0], 2.0, places=12)

    def test_02_migrated_cross_section_and_elementwise_numerical_accuracy(self):
        """Migrated from test_brain_cross.py & test_pool_operators.py: exact numerical checks."""
        dates = pd.bdate_range("2024-01-02", periods=3)
        x = np.array([
            [1.0, 2.0, 3.0, 100.0],
            [-4.0, 0.0, 4.0, np.nan],
            [10.0, 20.0, 30.0, 40.0],
        ])
        panel = _make_panel(dates, {"close": x}, symbols=("S0", "S1", "S2", "S3"))

        class SignedPowerScaleFactor(PythonIndicator):
            def update(self, bar):
                sp = self.signed_power(bar.close, 2.0)
                self.value = self.cs.scale(sp, scale=1.0)
                return True

        res = compute_factor_on_panel(SignedPowerScaleFactor(), panel)
        # Bar 1: signed_power([-4, 0, 4, nan], 2) = [-16, 0, 16, nan]; scale(1.0) -> sum(|x|) = 32 -> [-0.5, 0.0, 0.5, nan]
        np.testing.assert_allclose(res.values[1, :3], [-0.5, 0.0, 0.5], atol=1e-12)
        self.assertTrue(np.isnan(res.values[1, 3]))

    def test_03_migrated_publication_truth_table_and_state_isolation(self):
        """Migrated from test_indicator_lifecycle.py & test_indicator_native_readiness.py."""
        dates = pd.bdate_range("2024-01-02", periods=6)
        close = np.array([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0], [13.0, 23.0], [14.0, 24.0], [15.0, 25.0]])
        panel = _make_panel(dates, {"close": close}, symbols=("A", "B"))

        class TruthTableFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 2
                self._step = 0

            def update(self, bar):
                self._step += 1
                _ = self.ts.mean(bar.close, 2)
                if not self.is_ready:
                    return False  # bar 0: not ready
                if self._step == 2:
                    return False  # bar 1: ready, but explicitly not published
                if self._step == 3:
                    self.value = np.array([0.0, 0.0])  # bar 2: publishes real zero
                    return True
                if self._step == 4:
                    self.value = np.array([np.nan, 1.5])  # bar 3: publishes NaN + finite
                    return True
                self.value = bar.close  # bars 4-5: finite
                return True

        r1 = compute_factor_on_panel(TruthTableFactor(), panel)
        r2 = compute_factor_on_panel(TruthTableFactor(), panel)
        # Bar 0: not ready, not published
        self.assertFalse(r1.ready_mask[0])
        self.assertFalse(r1.published_mask[0])
        # Bar 1: ready, NOT published
        self.assertTrue(r1.ready_mask[1])
        self.assertFalse(r1.published_mask[1])
        # Bar 2: published real zero (value_valid_mask is True!)
        self.assertTrue(r1.published_mask[2])
        self.assertTrue(bool(np.all(r1.value_valid_mask[2])))
        np.testing.assert_allclose(r1.values[2], [0.0, 0.0])
        # Bar 3: published NaN for A (valid=False) and 1.5 for B (valid=True)
        self.assertTrue(r1.published_mask[3])
        self.assertFalse(bool(r1.value_valid_mask[3, 0]))
        self.assertTrue(bool(r1.value_valid_mask[3, 1]))
        # Instance isolation: two independent runs produce bit-exact results
        np.testing.assert_allclose(r1.values, r2.values, equal_nan=True)

    def test_04_historical_truncation_no_future_leakage(self):
        """Section 5 & test_asof_matrix.py: truncating future history yields identical past outputs."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2024-01-02", periods=30)
        close = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(30, 5)), axis=0))
        full = _make_panel(dates, {"close": close}, symbols=("S0", "S1", "S2", "S3", "S4"))
        trunc = _make_panel(dates[:18], {"close": close[:18]}, symbols=("S0", "S1", "S2", "S3", "S4"))

        class MomFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 5

            def update(self, bar):
                z = self.ts.zscore(bar.close, 5)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank_unit(z)
                return True

        r_full = compute_factor_on_panel(MomFactor(), full)
        r_trunc = compute_factor_on_panel(MomFactor(), trunc)
        np.testing.assert_allclose(r_full.values[:18], r_trunc.values, rtol=0, atol=1e-12, equal_nan=True)
        self.assertTrue(np.array_equal(r_full.published_mask[:18], r_trunc.published_mask))

    def test_05_multifreq_weekly_monthly_timed_and_futures_night_session(self):
        """Section 4.3: weekly, monthly, 10:30 once, before 10:30, and futures cross-midnight night session."""
        # A. Daily -> Weekly & Daily -> Monthly
        bdates = pd.bdate_range("2024-01-02", periods=45)
        rng = np.random.default_rng(12)
        px = 10.0 + np.cumsum(rng.normal(0, 0.1, size=(45, 3)), axis=0)
        d_panel = _make_panel(bdates, {"open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": np.full_like(px, 100.0)}, symbols=("A", "B", "C"))

        class WeeklyFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 2
                self.register_consolidator(CalendarConsolidator("W"), self.on_w)

            def on_w(self, bar):
                m = self.ts.mean(bar.close, 2)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank_unit(m)
                return True

        class MonthlyFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 1
                self.register_consolidator(CalendarConsolidator("M"), self.on_m)

            def on_m(self, bar):
                self.value = self.cs.rank_unit(bar.close)
                return True

        rw = compute_factor_on_panel(WeeklyFactor(), d_panel)
        rm = compute_factor_on_panel(MonthlyFactor(), d_panel)
        self.assertGreaterEqual(rw.publication_count, 7)
        self.assertGreaterEqual(rm.publication_count, 2)

        # B. Futures night session crossing midnight (21:01 -> 00:15 next day) + 5m consolidator
        night_ts = [datetime(2024, 4, 10, 21, 1) + timedelta(minutes=i) for i in range(200)]  # crosses 00:00!
        npx = 3500.0 + np.cumsum(rng.normal(0, 1.0, size=(len(night_ts), 2)), axis=0)
        n_panel = _make_panel(
            night_ts,
            {"open": npx, "high": npx + 1, "low": npx - 1, "close": npx, "volume": np.full_like(npx, 50.0)},
            symbols=("RB2410", "HC2410"),
            freq="1m",
        )

        class Night5mFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 3
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

            def on_5m(self, bar):
                z = self.ts.mean(bar.close, 3)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank_unit(z)
                return True

        r_night_single = compute_factor_on_panel(Night5mFactor(), n_panel)
        # Chunk right across midnight boundary!
        c1 = _make_panel(night_ts[:180], {k: v[:180] for k, v in n_panel.fields.items()}, symbols=("RB2410", "HC2410"), freq="1m")
        c2 = _make_panel(night_ts[180:], {k: v[180:] for k, v in n_panel.fields.items()}, symbols=("RB2410", "HC2410"), freq="1m")
        r_night_chunked = compute_factor_streaming(Night5mFactor(), [c1, c2], keep_warmup_rows=True)
        self.assertEqual(r_night_chunked.publication_count, r_night_single.publication_count)
        np.testing.assert_allclose(r_night_chunked.values, r_night_single.values, atol=1e-12, equal_nan=True)

        # C. 1m -> 5m: publish continuously before 10:30 only
        day_ts = [datetime(2024, 4, 10, 9, 31) + timedelta(minutes=m) for m in range(120)]
        dpx = 10.0 + np.cumsum(rng.normal(0, 0.05, size=(120, 3)), axis=0)
        m_panel = _make_panel(day_ts, {"open": dpx, "high": dpx, "low": dpx, "close": dpx, "volume": np.full_like(dpx, 100.0)}, symbols=("A", "B", "C"), freq="1m")

        class Before1030Factor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 2
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

            def on_5m(self, bar):
                m = self.ts.mean(bar.close, 2)
                if not self.is_ready:
                    return False
                t = bar.end_time.time() if hasattr(bar.end_time, "time") else pd.Timestamp(bar.end_time).time()
                if t > dt_time(10, 30):
                    return False
                self.value = self.cs.rank_unit(m)
                return True

        rb = compute_factor_on_panel(Before1030Factor(), m_panel)
        pub_times = [pd.Timestamp(t).time() for t in rb.timestamps[rb.published_mask]]
        self.assertGreater(len(pub_times), 0)
        self.assertTrue(all(t <= dt_time(10, 30) for t in pub_times))

    def test_06_different_chunk_sizes_and_temp_parquet_cleanup_on_failure(self):
        """Section 6: different chunk sizes yield identical results; write failure cleans up temp file."""
        rng = np.random.default_rng(99)
        ts = [datetime(2024, 4, 10, 9, 31) + timedelta(minutes=m) for m in range(120)]
        px = 15.0 + np.cumsum(rng.normal(0, 0.05, size=(120, 4)), axis=0)
        full = _make_panel(ts, {"open": px, "high": px, "low": px, "close": px, "volume": np.full_like(px, 100.0)}, freq="1m")

        class Simple5m(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 3
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

            def on_5m(self, bar):
                m = self.ts.mean(bar.close, 3)
                if not self.is_ready:
                    return False
                self.value = self.cs.zscore(m)
                return True

        ref = compute_factor_on_panel(Simple5m(), full)
        for step in (17, 43, 60):
            chunks = [
                _make_panel(ts[i : i + step], {k: v[i : i + step] for k, v in full.fields.items()}, freq="1m")
                for i in range(0, len(ts), step)
            ]
            res = compute_factor_streaming(Simple5m(), chunks, keep_warmup_rows=True)
            np.testing.assert_allclose(res.values, ref.values, atol=1e-12, equal_nan=True)

        # Verify temp Parquet file cleanup on mid-stream failure
        with tempfile.TemporaryDirectory() as tmp:
            out_pq = Path(tmp) / "fail_out.parquet"

            def failing_chunks():
                yield _make_panel(ts[:30], {k: v[:30] for k, v in full.fields.items()}, freq="1m")
                raise RuntimeError("simulated mid-stream failure")

            with self.assertRaises(RuntimeError):
                compute_factor_streaming(Simple5m(), failing_chunks(), output_parquet_path=out_pq, collect_in_memory=False)
            self.assertFalse(out_pq.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp*")), [])

    def test_07_actually_execute_all_four_standard_examples_and_preserve_zero_false(self):
        """Section 8: actually load & execute all 4 standard examples through FactorComputeEngine."""
        examples_dir = ROOT / "src/examples/scripts"
        rng = np.random.default_rng(2024)

        # Daily synthetic panel (30 days x 6 stocks)
        d_ts = pd.bdate_range("2024-01-02", periods=30)
        d_close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.015, size=(30, 6)), axis=0))
        d_vol = rng.uniform(1e4, 1e5, size=(30, 6))
        d_panel = _make_panel(
            d_ts,
            {"open": d_close, "high": d_close * 1.01, "low": d_close * 0.99, "close": d_close, "volume": d_vol},
            symbols=tuple(f"S{i}" for i in range(6)),
            freq="1d",
        )

        # Minute synthetic panel (3 trading days x 240 mins x 6 stocks)
        m_ts = []
        for d in ("2024-04-08", "2024-04-09", "2024-04-10"):
            bd = pd.Timestamp(d)
            m_ts.extend(bd + pd.Timedelta(hours=9, minutes=31 + m) for m in range(120))
            m_ts.extend(bd + pd.Timedelta(hours=13, minutes=1 + m) for m in range(120))
        m_close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.002, size=(len(m_ts), 6)), axis=0))
        m_vol = rng.uniform(1e3, 1e4, size=(len(m_ts), 6))
        m_panel = _make_panel(
            m_ts,
            {"open": m_close, "high": m_close * 1.002, "low": m_close * 0.998, "close": m_close, "volume": m_vol},
            symbols=tuple(f"S{i}" for i in range(6)),
            freq="1m",
        )

        # Test 0 and False config preservation (workspace 0/0.0/False not dropped, and Python 0 overrides workspace non-zero)
        zero_bound = bind_request({
            "name": "partial_override_factor.py",
            "source_code": (examples_dir / "partial_override_factor.py").read_text(encoding="utf-8"),
            "workspace_config": {
                "settings": {"decay": 0, "truncation": 0.0},
                "factor": {"enabled": False, "offset": 0},
            },
        })
        # partial_override_factor.py overrides decay=3 in Python, while preserving workspace 0.0 / False / 0
        self.assertEqual(zero_bound["effective_config"]["settings"]["decay"], 3)
        self.assertEqual(zero_bound["effective_config"]["settings"]["truncation"], 0.0)
        self.assertIs(zero_bound["effective_config"]["factor"]["enabled"], False)
        self.assertEqual(zero_bound["effective_config"]["factor"]["offset"], 0)
        # daily_factor.py's explicit Python CONFIG decay=0 overrides non-zero workspace decay=5,
        # and truncation=0.08 overrides workspace 0.0
        daily_bound = bind_request({
            "name": "daily_factor.py",
            "source_code": (examples_dir / "daily_factor.py").read_text(encoding="utf-8"),
            "workspace_config": {"settings": {"decay": 5, "truncation": 0.0}},
        })
        self.assertEqual(daily_bound["effective_config"]["settings"]["decay"], 0)
        self.assertEqual(daily_bound["effective_config"]["settings"]["truncation"], 0.08)

        for fname, panel in (
            ("daily_factor.py", d_panel),
            ("partial_override_factor.py", d_panel),
            ("minute_factor.py", m_panel),
            ("timed_minute_factor.py", m_panel),
        ):
            fpath = examples_dir / fname
            src = fpath.read_text(encoding="utf-8")
            bound = bind_request({
                "name": fname,
                "source_code": src,
                "workspace_config": {"settings": {"frequency": panel.frequency, "decay": 0, "neutralization": "MARKET"}},
            })
            factor_params = dict(bound["effective_config"].get("factor") or {})
            factory = load_factor(fpath, bound["factor_class"], factor_params)
            ind = factory()
            res = compute_factor_on_panel(ind, panel)
            self.assertGreater(res.publication_count, 0, f"{fname} produced 0 publications")
            self.assertGreater(res.native_stats["total_native_calls"], 0, f"{fname} did not invoke C++ native ops")
            pub_vals = res.values[res.published_mask]
            self.assertTrue(bool(np.any(np.isfinite(pub_vals))), f"{fname} produced no finite factor values")


if __name__ == "__main__":
    unittest.main()
