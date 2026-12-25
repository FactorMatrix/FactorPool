"""Comprehensive tests for the unified FQDB C++20 backtest & dynamic forward adjustment kernel."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool import (
    FactorComputeEngine,
    PythonIndicator,
    TimePeriodConsolidator,
    adjust_window,
    build_trading_day_ids,
    compute_adjustment,
    compute_factor_on_panel,
    compute_returns,
    prepare_market,
    run_streaming_simulation,
    run_unified_simulation,
    simulate,
    simulate_chunks,
    simulate_panel,
)
from factorpool.data.catalog import DataCatalog
from factorpool.data.factor_bridge import (
    DailyAuxData,
    FactorPanel,
    iter_factor_panel_chunks,
    load_factor_panel,
)


def _naive_dynamic_forward_oracle(
    dates_int: np.ndarray,
    close: np.ndarray,
    prev_close: np.ndarray,
    volume: np.ndarray,
    amount: np.ndarray,
    indicator_cls: type,
    *,
    extra_fields: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Naive bar-by-bar oracle: at each bar t, forward-adjusts entire [0..t] history to day t."""
    n_t, n_s = close.shape
    adj = compute_adjustment(dates_int, close, prev_close, volume=volume, turnover=amount)
    q = np.asarray(adj["q"], dtype=np.float64)
    seg = np.asarray(adj["segment"], dtype=np.int64)
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)

    ts = np.array(
        [np.datetime64(f"{d // 10000:04d}-{(d // 100) % 100:02d}-{d % 100:02d}T15:00:00", "ns") for d in dates_int]
    )
    date_strs = [f"{d // 10000:04d}-{(d // 100) % 100:02d}-{d % 100:02d}" for d in dates_int]
    syms = [f"S{i}" for i in range(n_s)]

    for t in range(n_t):
        c_adj = adjust_window(close[: t + 1], q[: t + 1], q[t], seg[: t + 1], seg[t], inverse=False)
        p_adj = adjust_window(prev_close[: t + 1], q[: t + 1], q[t], seg[: t + 1], seg[t], inverse=False)
        v_adj = adjust_window(volume[: t + 1], q[: t + 1], q[t], seg[: t + 1], seg[t], inverse=True)
        fields = {
            "close": c_adj,
            "prev_close": p_adj,
            "volume": v_adj,
            "amount": amount[: t + 1].copy(),
        }
        if extra_fields:
            for k, arr in extra_fields.items():
                fields[k] = arr[: t + 1].copy()
        panel = FactorPanel(
            timestamps=ts[: t + 1],
            dates=date_strs[: t + 1],
            symbols=syms,
            fields=fields,
            valid_mask=np.ones((t + 1, n_s), dtype=bool),
            signal_mask=np.ones(t + 1, dtype=bool),
            frequency="1d",
            start_date=date_strs[0],
            end_date=date_strs[t],
            snapshot_id="oracle",
            datasets_used=["oracle"],
        )
        res = compute_factor_on_panel(indicator_cls(), panel, dynamic_forward_adjust=False)
        if res.published_mask[t]:
            out[t] = res.values[t]
    return out


class FQDBStandardKernelTests(unittest.TestCase):
    # 1. Auto daily reference join (FQDB 1m without prev_close -> 1d) & generic Parquet reference_dataset_id
    def test_01_auto_daily_aux_and_generic_parquet_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
            syms = ["000001.XSHE", "600000.XSHG"]

            # Daily dataset WITH prev_close; 2024-01-03 has 2:1 split on 000001.XSHE
            daily_rows = [
                # Day 0: close=20, prev_close=20; 600000 close=10, prev_close=10
                {"instrument": "000001.XSHE", "trading_date": "2024-01-02", "open": 20.0, "high": 20.5, "low": 19.5, "close": 20.0, "prev_close": 20.0, "volume": 1000.0, "amount": 20000.0},
                {"instrument": "600000.XSHG", "trading_date": "2024-01-02", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 2000.0, "amount": 20000.0},
                # Day 1 (ex-div 2:1 on 000001): prev_close=10.0, close=11.0 (+10%)
                {"instrument": "000001.XSHE", "trading_date": "2024-01-03", "open": 10.5, "high": 11.2, "low": 10.2, "close": 11.0, "prev_close": 10.0, "volume": 2000.0, "amount": 22000.0},
                {"instrument": "600000.XSHG", "trading_date": "2024-01-03", "open": 10.1, "high": 10.5, "low": 10.0, "close": 10.2, "prev_close": 10.0, "volume": 2100.0, "amount": 21420.0},
                # Day 2: normal
                {"instrument": "000001.XSHE", "trading_date": "2024-01-04", "open": 11.0, "high": 11.5, "low": 10.8, "close": 11.55, "prev_close": 11.0, "volume": 1800.0, "amount": 20790.0},
                {"instrument": "600000.XSHG", "trading_date": "2024-01-04", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.404, "prev_close": 10.2, "volume": 1900.0, "amount": 19767.6},
            ]
            # Minute dataset strictly WITHOUT prev_close (4 bars/day: 09:31, 09:32, 13:01, 13:02)
            minute_rows = []
            minute_closes = {
                ("2024-01-02", "000001.XSHE"): [19.8, 20.0, 20.2, 20.0],
                ("2024-01-02", "600000.XSHG"): [9.9, 10.0, 10.1, 10.0],
                ("2024-01-03", "000001.XSHE"): [10.5, 10.6, 10.8, 11.0],
                ("2024-01-03", "600000.XSHG"): [10.05, 10.1, 10.15, 10.2],
                ("2024-01-04", "000001.XSHE"): [11.1, 11.2, 11.4, 11.55],
                ("2024-01-04", "600000.XSHG"): [10.25, 10.3, 10.35, 10.404],
            }
            bar_times = ["09:31:00", "09:32:00", "13:01:00", "13:02:00"]
            for d in dates:
                for sym in syms:
                    for t_str, px in zip(bar_times, minute_closes[(d, sym)]):
                        minute_rows.append({
                            "instrument": sym,
                            "timestamp": f"{d} {t_str}",
                            "open": px,
                            "high": px,
                            "low": px,
                            "close": px,
                            "volume": 500.0,
                            "amount": px * 500.0,
                        })

            daily_pq = root / "daily.parquet"
            minute_pq = root / "minute.parquet"
            pd.DataFrame(daily_rows).to_parquet(daily_pq, index=False)
            pd.DataFrame(minute_rows).to_parquet(minute_pq, index=False)

            # Test A: FQDB naming auto-discovery (cn/stock/base/1m -> cn/stock/base/1d)
            cat_fqdb = DataCatalog(adapter_mode="parquet")
            cat_fqdb.register_parquet("cn/stock/base/1d", daily_pq, frequency="1d")
            cat_fqdb.register_parquet("cn/stock/base/1m", minute_pq, frequency="1m")
            panel = load_factor_panel(
                {"frequency": "1m", "start_date": "2024-01-02", "end_date": "2024-01-04", "universe": syms},
                {"fields": {"close": "cn/stock/base/1m/close", "volume": "cn/stock/base/1m/volume"}},
                catalog=cat_fqdb,
            )
            # Pre-open prev_close injected; daily OHLCV NOT leaked into panel.fields
            self.assertIn("prev_close", panel.fields)
            self.assertNotIn("open", panel.fields)
            self.assertIsNotNone(panel.daily_aux)
            self.assertEqual(panel.daily_aux.dataset_id, "cn/stock/base/1d")
            # Verify ex-dividend day product identity: prod(1 + R_min_k) - 1 == close_day / prev_close_day - 1
            ret_out = compute_returns(
                panel.fields["close"],
                prev_close=panel.fields["prev_close"],
                volume=panel.fields["volume"],
                trading_day_id=panel.trading_day_ids,
                mode="intraday",
            )
            rets = np.asarray(ret_out["returns"], dtype=np.float64)
            # Day 1 bars are indices 4..7; 000001.XSHE daily return = 11.0 / 10.0 - 1 = +10%
            day1_prod = float(np.prod(1.0 + rets[4:8, 0]) - 1.0)
            self.assertAlmostEqual(day1_prod, 0.10, places=12)
            # Lunch break (index 6, 13:01) uses morning last close (index 5, 10.6 -> 10.8)
            self.assertAlmostEqual(rets[6, 0], 10.8 / 10.6 - 1.0, places=12)

            # Test B: Generic custom Parquet via explicit reference_dataset_id metadata
            cat_custom = DataCatalog(adapter_mode="parquet")
            cat_custom.register_parquet("my_vendor/daily_ref", daily_pq, frequency="1d")
            cat_custom.register_parquet(
                "my_vendor/intraday_bars",
                minute_pq,
                frequency="1m",
                reference_dataset_id="my_vendor/daily_ref",
            )
            panel2 = load_factor_panel(
                {"frequency": "1m", "start_date": "2024-01-02", "end_date": "2024-01-04", "universe": syms},
                {"fields": {"close": "my_vendor/intraday_bars/close"}},
                catalog=cat_custom,
            )
            self.assertIsNotNone(panel2.daily_aux)
            self.assertEqual(panel2.daily_aux.dataset_id, "my_vendor/daily_ref")
            np.testing.assert_allclose(panel2.fields["prev_close"], panel.fields["prev_close"])

    # 2. Multi-ex-dividend daily dynamic forward adjustment: exact parity for linear & nonlinear operators
    def test_02_daily_multi_exdiv_nonlinear_exact_parity(self):
        rng = np.random.default_rng(2024)
        n_t, n_s = 30, 6
        dates_dt = pd.bdate_range("2024-01-02", periods=n_t)
        dates_int = (dates_dt.year * 10000 + dates_dt.month * 100 + dates_dt.day).to_numpy(dtype=np.int64)
        date_strs = [d.strftime("%Y-%m-%d") for d in dates_dt]
        ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in date_strs])

        # Build true unadjusted prices with 2 corporate actions:
        # Day 10: stock 0 has 2:1 split (q = 0.5), stock 2 has 10% cash dividend (q = 0.9)
        # Day 20: stock 0 has 5% cash dividend (q = 0.95), stock 4 has 4:1 split (q = 0.25)
        true_ret = rng.normal(0.002, 0.02, size=(n_t, n_s))
        close = np.zeros((n_t, n_s), dtype=np.float64)
        prev_close = np.zeros((n_t, n_s), dtype=np.float64)
        volume = rng.uniform(1e5, 5e5, size=(n_t, n_s))
        close[0] = np.linspace(10.0, 60.0, n_s)
        prev_close[0] = close[0]
        for t in range(1, n_t):
            factor = np.ones(n_s, dtype=np.float64)
            if t == 10:
                factor[0] = 0.5
                factor[2] = 0.9
            elif t == 20:
                factor[0] = 0.95
                factor[4] = 0.25
            prev_close[t] = close[t - 1] * factor
            close[t] = prev_close[t] * (1.0 + true_ret[t])
        amount = close * volume

        class NonlinearExDivFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 5

            def update(self, bar):
                # Mix of linear (mean) + nonlinear (std_dev, rank, corr, log) + volume + raw amount
                m = self.ts.mean(bar.close, 5)
                s = self.ts.std_dev(bar.close, 5)
                r = self.ts.rank(bar.close, 5)
                c = self.ts.corr(self.log(bar.close), bar.volume, 5)
                # Amount must stay raw
                amt_ratio = bar.amount / (bar.close * bar.volume)
                if not self.is_ready:
                    return False
                self.value = (m / (s + 1e-6)) + r + np.nan_to_num(c, nan=0.0) + amt_ratio
                return True

        panel = FactorPanel(
            timestamps=ts,
            dates=date_strs,
            symbols=[f"S{i}" for i in range(n_s)],
            fields={"close": close, "prev_close": prev_close, "volume": volume, "amount": amount},
            valid_mask=np.ones((n_t, n_s), dtype=bool),
            signal_mask=np.ones(n_t, dtype=bool),
            frequency="1d",
            start_date=date_strs[0],
            end_date=date_strs[-1],
            snapshot_id="test",
            datasets_used=["test"],
            trading_day_ids=dates_int,
        )

        engine = FactorComputeEngine(NonlinearExDivFactor(), dynamic_forward_adjust=True)
        res = engine.execute_panel(panel)
        oracle = _naive_dynamic_forward_oracle(dates_int, close, prev_close, volume, amount, NonlinearExDivFactor)

        # Must match naive dynamic forward adjustment oracle to machine precision!
        np.testing.assert_allclose(res.values, oracle, rtol=1e-11, atol=1e-11, equal_nan=True)
        # Only 2 ex-dividend days -> exactly 2 replays (zero replay on all 27 normal days!)
        self.assertEqual(engine._adjuster.exdiv_replay_count, 2)

    # 3. Intraday 1m -> 5m Consolidator across ex-dividend day (zero per-minute recomputation)
    def test_03_intraday_consolidator_exdiv_dynamic_forward_adjust(self):
        # 3 trading days, 10 bars/day (09:31..09:40 -> two 5m bars per day)
        # Day 2 has 2:1 split on stock 0 -> prev_close = 0.5 * day1_close
        dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
        day_ids_daily = np.array([20240102, 20240103, 20240104], dtype=np.int64)
        syms = ["S0", "S1"]

        ts_list = []
        date_list = []
        bar_day_ids = []
        close_rows = []
        vol_rows = []
        amt_rows = []
        # Stock 0: day 0 = 20.0, day 1 = 20.0, day 2 (2:1 split) = 10.0
        # Under exact dynamic forward adjustment, on day 2 all historical closes of S0 become 10.0,
        # so 5m ts_std_dev(close, 3) on S0 is identically 0.0 (no fake split jump)!
        # Without dynamic forward adjustment, 20.0 -> 10.0 would produce a huge fake std_dev > 4.0!
        for d_idx, d_str in enumerate(dates):
            did = int(day_ids_daily[d_idx])
            base_dt = datetime.strptime(f"{d_str} 09:30:00", "%Y-%m-%d %H:%M:%S")
            for m in range(1, 11):
                ts_list.append(np.datetime64(base_dt + timedelta(minutes=m), "ns"))
                date_list.append(d_str)
                bar_day_ids.append(did)
                p0 = 20.0 if d_idx < 2 else 10.0
                p1 = 15.0 + 0.1 * d_idx
                close_rows.append([p0, p1])
                vol_rows.append([100.0 if d_idx < 2 else 200.0, 100.0])
                amt_rows.append([p0 * (100.0 if d_idx < 2 else 200.0), p1 * 100.0])

        close_m = np.asarray(close_rows, dtype=np.float64)
        vol_m = np.asarray(vol_rows, dtype=np.float64)
        amt_m = np.asarray(amt_rows, dtype=np.float64)
        daily_aux = DailyAuxData(
            dates=dates,
            trading_day_ids=day_ids_daily,
            symbols=syms,
            close=np.array([[20.0, 15.0], [20.0, 15.1], [10.0, 15.2]], dtype=np.float64),
            prev_close=np.array([[20.0, 15.0], [20.0, 15.0], [10.0, 15.1]], dtype=np.float64),
            volume=np.array([[1000.0, 1000.0], [1000.0, 1000.0], [2000.0, 1000.0]], dtype=np.float64),
            amount=np.array([[20000.0, 15000.0], [20000.0, 15100.0], [20000.0, 15200.0]], dtype=np.float64),
            dataset_id="cn/stock/base/1d",
        )
        panel = FactorPanel(
            timestamps=np.asarray(ts_list, dtype="datetime64[ns]"),
            dates=date_list,
            symbols=syms,
            fields={"open": close_m, "high": close_m, "low": close_m, "close": close_m, "volume": vol_m, "amount": amt_m},
            valid_mask=np.ones((len(ts_list), 2), dtype=bool),
            signal_mask=np.ones(len(ts_list), dtype=bool),
            frequency="1m",
            start_date=dates[0],
            end_date=dates[-1],
            snapshot_id="test",
            datasets_used=["cn/stock/base/1m"],
            trading_day_ids=np.asarray(bar_day_ids, dtype=np.int64),
            daily_aux=daily_aux,
        )

        class FiveMinStdFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 3
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.update)

            def update(self, bar):
                s = self.ts.std_dev(bar.close, self.period)
                if not self.is_ready:
                    return False
                self.value = s
                return True

        engine = FactorComputeEngine(FiveMinStdFactor(), dynamic_forward_adjust=True)
        res = engine.execute_panel(panel)
        # Handled via C++20 in-place column-selective rescaling with ZERO Python replay!
        self.assertEqual(engine._adjuster.exdiv_inplace_count, 1)
        self.assertEqual(engine._adjuster.exdiv_replay_count, 0)
        # On day 2 (indices 20..29), published 5m std_dev on S0 MUST be 0.0 (no fake split jump)
        day2_pubs = np.flatnonzero(res.published_mask[20:]) + 20
        self.assertGreater(len(day2_pubs), 0)
        for idx in day2_pubs:
            self.assertAlmostEqual(float(res.values[idx, 0]), 0.0, places=12)

    # 4. Missing-minute gap stays NaN (never disguised as single-minute return), across chunks too
    def test_04_intraday_missing_minute_gap_and_chunk_carry(self):
        close = np.array([
            [10.0, 20.0],  # bar 0 (day 1)
            [np.nan, 20.2],  # bar 1 (day 1): stock 0 missing!
            [10.5, 20.4],  # bar 2 (day 1): stock 0 resumes -> MUST be NaN, NOT 10.5/10.0 - 1!
            [11.0, 20.6],  # bar 3 (day 1): stock 0 contiguous -> 11.0/10.5 - 1
        ], dtype=np.float64)
        prev_close = np.full((4, 2), [10.0, 20.0], dtype=np.float64)
        day_ids = np.array([20240102, 20240102, 20240102, 20240102], dtype=np.int64)

        full = compute_returns(close, prev_close=prev_close, trading_day_id=day_ids, mode="intraday")
        r_full = full["returns"]
        self.assertAlmostEqual(r_full[0, 0], 0.0, places=12)
        self.assertTrue(np.isnan(r_full[1, 0]))
        self.assertTrue(np.isnan(r_full[2, 0]))  # Missing gap -> MUST NOT disguise as single-minute return!
        self.assertAlmostEqual(r_full[3, 0], 11.0 / 10.5 - 1.0, places=12)

        # Split right between bar 1 (missing) and bar 2 (resuming) -> carry_prev_missing preserves NaN!
        c1 = compute_returns(close[:2], prev_close=prev_close[:2], trading_day_id=day_ids[:2], mode="intraday")
        c2 = compute_returns(
            close[2:],
            prev_close=prev_close[2:],
            trading_day_id=day_ids[2:],
            mode="intraday",
            carry_last_close=c1["carry_last_close"],
            carry_last_day_id=c1["carry_last_day_id"],
            carry_prev_missing=c1["carry_prev_missing"],
        )
        r_chunked = np.vstack([c1["returns"], c2["returns"]])
        np.testing.assert_allclose(r_chunked, r_full, rtol=1e-14, atol=1e-14, equal_nan=True)

    # 5. Long-short drifted weights, turnover & non-renormalizing truncation unallocated_gross
    def test_05_long_short_drifted_turnover_and_unallocated_gross(self):
        # 4 stocks, MARKET neutral, truncation = 0.2 -> each side capped at 0.4 -> max gross = 0.8, unallocated = 0.2
        returns = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.10, 0.0, -0.05, 0.0],
            [0.02, 0.01, -0.01, -0.02],
        ], dtype=np.float64)
        factors = np.array([
            [2.0, 1.0, -1.0, -2.0],
            [2.0, 1.0, -1.0, -2.0],
            [2.0, 1.0, -1.0, -2.0],
        ], dtype=np.float64)
        mkt = prepare_market(returns, np.ones((3, 4), dtype=np.uint8), np.array([1, 2, 3], dtype=np.int64))
        res = simulate(
            mkt,
            factors,
            config={
                "delay": 0,
                "decay": 0,
                "neutralization": "MARKET",
                "truncation": 0.2,
                "save_bar_details": True,
            },
        )
        # Raw MARKET weights for [2, 1, -1, -2] are [1/3, 1/6, -1/6, -1/3].
        # Truncated at 0.2 without renormalizing -> [0.2, 1/6, -1/6, -0.2], gross = 0.733333..., unallocated = 0.266666...
        w0 = np.array([0.2, 1.0 / 6.0, -1.0 / 6.0, -0.2])
        bar_r1 = float(np.sum(w0 * returns[1]))
        prev_wealth1 = 1.0 + bar_r1
        w_drift1 = (w0 * (1.0 + returns[1])) / prev_wealth1
        expected_to1 = float(np.sum(np.abs(w0 - w_drift1)))

        bar_r2 = float(np.sum(w0 * returns[2]))
        prev_wealth2 = 1.0 + bar_r2
        w_drift2 = (w0 * (1.0 + returns[2])) / prev_wealth2
        expected_unalloc = 0.5 * (
            max(0.0, 1.0 - float(np.sum(np.abs(w_drift1))))
            + max(0.0, 1.0 - float(np.sum(np.abs(w_drift2))))
        )

        self.assertAlmostEqual(res["series"]["bar_returns"][0], bar_r1, places=12)
        self.assertAlmostEqual(res["series"]["bar_turnovers"][1], expected_to1, places=12)
        self.assertAlmostEqual(res["summary"]["unallocated_gross"], expected_unalloc, places=10)
        self.assertAlmostEqual(res["summary"]["unused_cash_ratio"], expected_unalloc, places=10)

    # 6. Streaming chunk-size invariance WITH full IC, RankIC, multi-horizon IC, quantile groups & delay/decay
    def test_06_streaming_chunk_invariance_full_analytics(self):
        rng = np.random.default_rng(42)
        n_t, n_s = 40, 12
        dates_dt = pd.bdate_range("2024-01-02", periods=n_t)
        date_strs = [d.strftime("%Y-%m-%d") for d in dates_dt]
        day_ids = (dates_dt.year * 10000 + dates_dt.month * 100 + dates_dt.day).to_numpy(dtype=np.int64)
        ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in date_strs])
        syms = [f"S{i:02d}" for i in range(n_s)]

        rets = rng.normal(0.001, 0.02, size=(n_t, n_s))
        close = np.zeros((n_t, n_s), dtype=np.float64)
        prev_close = np.zeros((n_t, n_s), dtype=np.float64)
        close[0] = np.linspace(10.0, 22.0, n_s)
        prev_close[0] = close[0]
        for t in range(1, n_t):
            prev_close[t] = close[t - 1]
            close[t] = prev_close[t] * (1.0 + rets[t])
        vol = rng.uniform(1e4, 5e4, size=(n_t, n_s))
        sig_mask = np.arange(n_t) >= 5

        full_panel = FactorPanel(
            timestamps=ts,
            dates=date_strs,
            symbols=syms,
            fields={"close": close, "prev_close": prev_close, "volume": vol},
            valid_mask=np.ones((n_t, n_s), dtype=bool),
            signal_mask=sig_mask,
            frequency="1d",
            start_date=date_strs[5],
            end_date=date_strs[-1],
            snapshot_id="stream_test",
            datasets_used=["stream_test"],
            trading_day_ids=day_ids,
        )

        class MomentumFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.period = 4

            def update(self, bar):
                delta = self.ts.delta(bar.close, self.period)
                if not self.is_ready:
                    return False
                self.value = self.cs.rank(delta)
                return True

        settings = {"delay": 1, "decay": 3, "neutralization": "MARKET", "truncation": 0.25}
        analysis = {"groups": 3, "horizons": [1, 3, 5], "compute_ic": True, "min_ic_pairs": 3}

        ref = simulate_panel(MomentumFactor(), full_panel, settings, analysis)

        for chunk_sz in (5, 11):
            chunks = []
            for start in range(0, n_t, chunk_sz):
                end = min(n_t, start + chunk_sz)
                chunks.append(
                    FactorPanel(
                        timestamps=ts[start:end],
                        dates=date_strs[start:end],
                        symbols=syms,
                        fields={k: v[start:end] for k, v in full_panel.fields.items()},
                        valid_mask=full_panel.valid_mask[start:end],
                        signal_mask=sig_mask[start:end],
                        frequency="1d",
                        start_date=date_strs[5],
                        end_date=date_strs[-1],
                        snapshot_id="stream_test",
                        datasets_used=["stream_test"],
                        trading_day_ids=day_ids[start:end],
                    )
                )
            streamed = simulate_chunks(MomentumFactor(), chunks, settings, analysis)
            for key in ("sharpe", "annual_return", "turnover", "ic_mean", "rank_ic_mean", "unallocated_gross"):
                self.assertAlmostEqual(
                    streamed["summary"][key], ref["summary"][key], places=10,
                    msg=f"chunk_sz={chunk_sz} mismatch on summary[{key}]",
                )
            np.testing.assert_allclose(streamed["series"]["nav"], ref["series"]["nav"], rtol=1e-11, atol=1e-11)
            self.assertEqual(set(streamed["horizons"].keys()), set(ref["horizons"].keys()))
            for h_key in ref["horizons"]:
                self.assertAlmostEqual(
                    streamed["horizons"][h_key]["ic_mean"],
                    ref["horizons"][h_key]["ic_mean"],
                    places=10,
                )
                self.assertAlmostEqual(
                    streamed["horizons"][h_key]["rank_ic_mean"],
                    ref["horizons"][h_key]["rank_ic_mean"],
                    places=10,
                )
            self.assertEqual(set(streamed["groups"].keys()), set(ref["groups"].keys()))
            for g_key, g_ref in ref["groups"].items():
                g_str = streamed["groups"][g_key]
                for m_key, m_val in g_ref.items():
                    if isinstance(m_val, (int, float)):
                        np.testing.assert_allclose(g_str[m_key], m_val, rtol=1e-11, atol=1e-11, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
