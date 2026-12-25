"""Comprehensive 20-scenario correctness test suite for the unified C++20 backtest kernel."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from factorpool import _factorpool_native as _native
from factorpool.backtest import (
    PreparedMarket,
    SimulationSession,
    aggregate_returns,
    build_trading_day_ids,
    compute_returns,
    prepare_market,
    simulate,
    simulate_batch,
)


class NativeBacktestEngineTests(unittest.TestCase):
    # 1. Daily close / prev_close - 1 exact binary64 match
    def test_01_daily_return_close_over_prev_close(self):
        close = np.array([[10.5, 20.4], [11.0, 19.8], [10.8, 21.0]], dtype=np.float64)
        prev_close = np.array([[10.0, 20.0], [10.5, 20.4], [11.0, 19.8]], dtype=np.float64)
        vol = np.full_like(close, 1000.0)
        res = compute_returns(close, prev_close=prev_close, volume=vol, mode="daily")
        expected = close / prev_close - 1.0
        np.testing.assert_array_equal(res["returns"], expected)

    # 2. Dividend / split continuity via prev_close (never close[t]/close[t-1]-1)
    def test_02_dividend_and_split_continuity(self):
        # Day 0: close=100, prev_close=100 -> 0.0
        # Day 1: 2-for-1 split + dividend: exchange prev_close=49.0, close=51.45 -> +5.0%
        # Naive close[1]/close[0]-1 would be -48.55% (wrong!)
        close = np.array([[100.0], [51.45]], dtype=np.float64)
        prev_close = np.array([[100.0], [49.0]], dtype=np.float64)
        vol = np.array([[5000.0], [8000.0]], dtype=np.float64)
        res = compute_returns(close, prev_close=prev_close, volume=vol, mode="daily")
        self.assertAlmostEqual(res["returns"][0, 0], 0.0, places=15)
        self.assertAlmostEqual(res["returns"][1, 0], 51.45 / 49.0 - 1.0, places=15)

    # 3 & 4 & 5. Intraday cross-day prev_close, same-day close[t,k]/close[t,k-1]-1, and product identity
    def test_03_04_05_intraday_returns_and_daily_product_identity(self):
        # 2 trading days, 4 minute bars per day, 2 stocks (stock 0 has ex-dividend on day 2)
        day_ids = np.array([20240102] * 4 + [20240103] * 4, dtype=np.int64)
        close = np.array(
            [
                [10.2, 20.1],
                [10.5, 20.0],
                [10.4, 20.4],
                [10.8, 20.6],
                # Day 2: stock 0 ex-div prev_close = 9.0 (not 10.8!), stock 1 prev_close = 20.6
                [9.18, 20.8],
                [9.27, 21.0],
                [9.09, 20.7],
                [9.45, 21.2],
            ],
            dtype=np.float64,
        )
        prev_close = np.array(
            [
                [10.0, 20.0],
                [10.0, 20.0],
                [10.0, 20.0],
                [10.0, 20.0],
                [9.0, 20.6],
                [9.0, 20.6],
                [9.0, 20.6],
                [9.0, 20.6],
            ],
            dtype=np.float64,
        )
        vol = np.full_like(close, 500.0)
        res = compute_returns(
            close, prev_close=prev_close, volume=vol, trading_day_id=day_ids, mode="intraday"
        )
        r = res["returns"]
        # First bar of each day uses daily prev_close
        self.assertAlmostEqual(r[0, 0], 10.2 / 10.0 - 1.0, places=15)
        self.assertAlmostEqual(r[4, 0], 9.18 / 9.0 - 1.0, places=15)
        # Subsequent bars in same trading day use previous bar close
        self.assertAlmostEqual(r[1, 0], 10.5 / 10.2 - 1.0, places=15)
        self.assertAlmostEqual(r[5, 0], 9.27 / 9.18 - 1.0, places=15)
        # Daily product identity: prod(1 + R_min) - 1 == daily_close / daily_prev_close - 1
        for day_slice, d_close, d_prev in (
            (slice(0, 4), close[3], prev_close[0]),
            (slice(4, 8), close[7], prev_close[4]),
        ):
            compounded = np.prod(1.0 + r[day_slice], axis=0) - 1.0
            daily_exact = d_close / d_prev - 1.0
            np.testing.assert_allclose(compounded, daily_exact, rtol=1e-13, atol=1e-13)

    # 6. Lunch break continuity (11:30 -> 13:00 stays within same trading day)
    def test_06_lunch_break_same_trading_day(self):
        timestamps = pd.to_datetime(
            ["2024-01-02 11:29:00", "2024-01-02 11:30:00", "2024-01-02 13:01:00", "2024-01-02 13:02:00"]
        )
        day_ids, _ = build_trading_day_ids(timestamps=timestamps)
        self.assertEqual(len(set(day_ids.tolist())), 1)
        close = np.array([[10.0], [10.2], [10.5], [10.4]], dtype=np.float64)
        prev_close = np.full_like(close, 9.8)
        vol = np.full_like(close, 100.0)
        r = compute_returns(close, prev_close=prev_close, volume=vol, trading_day_id=day_ids, mode="intraday")[
            "returns"
        ]
        self.assertAlmostEqual(r[0, 0], 10.0 / 9.8 - 1.0, places=15)
        self.assertAlmostEqual(r[2, 0], 10.5 / 10.2 - 1.0, places=15)

    # 7. Futures night session crossing midnight & Friday night -> Monday
    def test_07_futures_night_session_trading_day_roll(self):
        # Friday 21:00, Friday 23:00, Saturday 01:00 -> all belong to Monday 2024-01-08 trading day!
        # Wait: Saturday 01:00 is < 20:00 on Saturday, so explicit exchange trading_day_id is canonical;
        # and Friday 21:00 via night_session_start_hour=20 rolls directly to Monday 2024-01-08.
        ts_fri_night = pd.to_datetime(["2024-01-05 21:00:00", "2024-01-05 22:30:00", "2024-01-08 09:01:00"])
        day_ids, labels = build_trading_day_ids(timestamps=ts_fri_night, night_session_start_hour=20)
        self.assertEqual(day_ids.tolist(), [20240108, 20240108, 20240108])
        self.assertEqual(labels, ("2024-01-08", "2024-01-08", "2024-01-08"))

        # Explicit exchange trading_day_id across midnight (Fri 21:00 -> Sat 01:00 -> Mon 09:01 -> Mon 15:00)
        explicit_ids = np.array([20240108, 20240108, 20240108, 20240108], dtype=np.int64)
        close = np.array([[4000.0], [4020.0], [4010.0], [4040.0]], dtype=np.float64)
        prev_close = np.full_like(close, 3980.0)
        vol = np.full_like(close, 1000.0)
        r = compute_returns(close, prev_close=prev_close, volume=vol, trading_day_id=explicit_ids, mode="intraday")[
            "returns"
        ]
        compounded = float(np.prod(1.0 + r[:, 0]) - 1.0)
        self.assertAlmostEqual(compounded, 4040.0 / 3980.0 - 1.0, places=14)

    # 8. Missing prev_close strictly rejected in daily mode; yields NaN at day start in intraday mode
    def test_08_missing_prev_close_strict_contract(self):
        close = np.array([[10.0, 20.0], [10.5, 20.5]], dtype=np.float64)
        with self.assertRaises(ValueError):
            compute_returns(close, mode="daily")

        # Intraday with missing prev_close at day start -> NaN (never silently uses prior day close)
        day_ids = np.array([20240102, 20240102, 20240103, 20240103], dtype=np.int64)
        c_intra = np.array([[10.0], [10.2], [10.5], [10.8]], dtype=np.float64)
        p_intra = np.array([[9.9], [9.9], [np.nan], [np.nan]], dtype=np.float64)
        r = compute_returns(c_intra, prev_close=p_intra, trading_day_id=day_ids, mode="intraday")["returns"]
        self.assertTrue(np.isfinite(r[0, 0]))
        self.assertTrue(np.isnan(r[2, 0]))
        self.assertAlmostEqual(r[3, 0], 10.8 / 10.5 - 1.0, places=15)

    # 9. volume-zero-v1 suspension / no-trade rule
    def test_09_volume_zero_v1_suspension_rule(self):
        # Stock 0: normal -> suspended (vol=0, turnover=0, inside lifetime) -> resumes
        # Stock 1: vol=NaN, close=NaN -> unknown, must stay NaN (not 0.0!)
        close = np.array([[10.0, 20.0], [np.nan, np.nan], [10.5, 21.0]], dtype=np.float64)
        prev_close = np.array([[10.0, 20.0], [10.0, 20.0], [10.0, 20.0]], dtype=np.float64)
        volume = np.array([[1000.0, 1000.0], [0.0, np.nan], [1500.0, 1200.0]], dtype=np.float64)
        turnover = np.array([[10000.0, 20000.0], [0.0, np.nan], [15750.0, 25200.0]], dtype=np.float64)
        member = np.ones_like(close)
        r = compute_returns(
            close, prev_close=prev_close, volume=volume, turnover=turnover, member=member, mode="daily"
        )["returns"]
        self.assertEqual(r[1, 0], 0.0)  # confirmed zero-volume suspension inside lifetime
        self.assertTrue(np.isnan(r[1, 1]))  # unknown/missing stays NaN

    # 10. Delay 0, 1, 5 exact bar-based alignment
    def test_10_delay_0_1_5_exact_alignment(self):
        # 12 bars, 2 stocks. Signal published ONLY at bar t=2: [+1, -1].
        # Stock 0 has unique return at each bar, Stock 1 has 0 return.
        # Under MARKET neutralization: weights = [+0.5, -0.5], so portfolio return at bar k is 0.5 * R[k, 0]
        # when active on bar k.
        n_t, n_s = 12, 2
        returns = np.zeros((n_t, n_s), dtype=np.float64)
        for t in range(n_t):
            returns[t, 0] = 0.01 * (t + 1)
        factors = np.full((n_t, n_s), np.nan, dtype=np.float64)
        factors[2] = [1.0, -1.0]
        pub = np.zeros(n_t, dtype=np.uint8)
        pub[2] = 1
        sig = np.ones(n_t, dtype=np.uint8)
        day_ids = np.arange(20240101, 20240101 + n_t, dtype=np.int64)
        mkt = prepare_market(returns, np.ones((n_t, n_s), dtype=np.uint8), day_ids)

        for delay in (0, 1, 5):
            res = simulate(
                mkt,
                factors,
                published_mask=pub,
                signal_mask=sig,
                config={"delay": delay, "decay": 0, "neutralization": "MARKET", "truncation": 0.0, "save_bar_details": True},
            )
            bar_ret = np.asarray(res["series"]["bar_returns"], dtype=np.float64)
            first_earning_bar = 2 + delay + 1
            # Active book begins earning strictly at first_earning_bar = t_pub + delay + 1
            self.assertEqual(len(bar_ret), n_t - first_earning_bar)
            self.assertEqual(int(res["series"]["day_ids"][0]), int(day_ids[first_earning_bar]))
            self.assertAlmostEqual(bar_ret[0], 0.5 * returns[first_earning_bar, 0], places=14)

    # 11. Legacy C++ Decay semantics: 0/1 = no decay, d>=2 = BrainTemporal on published sequence only
    def test_11_decay_legacy_semantics_and_validation(self):
        rng = np.random.default_rng(123)
        n_t, n_s = 25, 6
        returns = rng.normal(0.0, 0.01, size=(n_t, n_s))
        factors = rng.normal(0.0, 1.0, size=(n_t, n_s))
        # Publish only on bars 0, 3, 6, 9, ... (sparse publication!)
        pub = np.zeros(n_t, dtype=np.uint8)
        pub[::3] = 1
        # Put garbage on unpublished bars to prove unpublished bars NEVER enter or advance decay
        factors_corrupted = factors.copy()
        factors_corrupted[pub == 0] = 9999.0
        sig = np.ones(n_t, dtype=np.uint8)
        mkt = prepare_market(returns, np.ones((n_t, n_s), dtype=np.uint8), np.arange(n_t, dtype=np.int64))

        # decay=0 and decay=1 must be identical (no decay)
        r0 = simulate(mkt, factors, published_mask=pub, signal_mask=sig, config={"decay": 0, "delay": 0})
        r1 = simulate(mkt, factors, published_mask=pub, signal_mask=sig, config={"decay": 1, "delay": 0})
        self.assertEqual(r0["summary"]["sharpe"], r1["summary"]["sharpe"])
        np.testing.assert_array_equal(r0["series"]["daily_returns"], r1["series"]["daily_returns"])

        # decay=4 on corrupted unpublished bars must equal decay=4 on clean bars
        rd_clean = simulate(mkt, factors, published_mask=pub, signal_mask=sig, config={"decay": 4, "delay": 0})
        rd_corrupt = simulate(
            mkt, factors_corrupted, published_mask=pub, signal_mask=sig, config={"decay": 4, "delay": 0}
        )
        np.testing.assert_array_equal(rd_clean["series"]["daily_returns"], rd_corrupt["series"]["daily_returns"])

        # Verify decay=4 matches exact closed-form weights [1, 2, 3, 4] / 10 on published rows only
        pub_indices = np.flatnonzero(pub)
        pub_factors = factors[pub_indices]
        weights = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64) / 10.0
        decayed_pub = np.full_like(pub_factors, np.nan)
        for step_i in range(3, len(pub_indices)):
            decayed_pub[step_i] = weights @ pub_factors[step_i - 3 : step_i + 1]
        pre_decayed = np.full_like(factors, np.nan)
        pre_decayed[pub_indices] = decayed_pub
        rd_ref = simulate(mkt, pre_decayed, published_mask=pub, signal_mask=sig, config={"decay": 0, "delay": 0})
        np.testing.assert_allclose(
            rd_clean["series"]["daily_returns"], rd_ref["series"]["daily_returns"], rtol=1e-13, atol=1e-13
        )

        # Reject negative, float, bool decay
        for bad in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                simulate(mkt, factors, config={"decay": bad})

    # 12. Non-renormalizing truncation + gross_exposure & net_exposure
    def test_12_truncation_without_renormalization(self):
        # 4 stocks, factors = [10, -1, -1, -8] -> mean=0, abs_sum=20 -> raw normalized = [+0.5, -0.05, -0.05, -0.4]
        # With truncation=0.2 (NO renormalizing!): clipped = [+0.2, -0.05, -0.05, -0.2]
        # -> gross_exposure = 0.50, net_exposure = -0.10
        returns = np.zeros((3, 4), dtype=np.float64)
        factors = np.tile(np.array([[10.0, -1.0, -1.0, -8.0]]), (3, 1))
        mkt = prepare_market(returns, np.ones((3, 4), dtype=np.uint8), np.array([1, 2, 3], dtype=np.int64))
        res = simulate(
            mkt,
            factors,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "truncation": 0.2},
        )
        # Bar 0 publishes -> effective end of bar 0 -> held during bar 1 & bar 2
        self.assertAlmostEqual(res["series"]["gross_exposure"][1], 0.50, places=12)
        self.assertAlmostEqual(res["series"]["net_exposure"][1], -0.10, places=12)

    # 13. No-publication no-rebalance
    def test_13_no_publication_no_rebalance(self):
        n_t, n_s = 10, 4
        returns = np.zeros((n_t, n_s), dtype=np.float64)
        factors = np.tile(np.array([[2.0, 1.0, -1.0, -2.0]]), (n_t, 1))
        pub = np.zeros(n_t, dtype=np.uint8)
        pub[0] = 1
        pub[5] = 1
        mkt = prepare_market(returns, np.ones((n_t, n_s), dtype=np.uint8), np.arange(n_t, dtype=np.int64))
        res = simulate(
            mkt,
            factors,
            published_mask=pub,
            config={"delay": 0, "decay": 0, "neutralization": "MARKET", "save_bar_details": True},
        )
        self.assertEqual(res["diagnostics"]["publication_count"], 2)
        self.assertEqual(res["diagnostics"]["rebalance_count"], 2)
        bar_to = np.asarray(res["series"]["bar_turnovers"], dtype=np.float64)
        # Rebalance at bar 0 (entry turnover=1.0); bars 1..4 unpublished -> turnover=0; bar 5 same weights -> turnover=0
        self.assertAlmostEqual(bar_to[0], 1.0, places=14)
        np.testing.assert_allclose(bar_to[1:], 0.0, atol=1e-15)

    # 14. Holding drift & drifted turnover exact math
    def test_14_holding_drift_and_drifted_turnover(self):
        # 2 stocks, long-only (neutralization="NONE"):
        # Bar 0 publish: [1, 1] -> target weights = [0.5, 0.5] at end of bar 0.
        # Bar 1 returns: [+0.10, 0.00]. Portfolio return = 0.5*0.10 + 0.5*0 = +0.05 (gross growth = 1.05).
        # Drifted weights at end of bar 1 (normalized by 1 + r_p = 1.05):
        #   w_drift = [0.5 * 1.10 / 1.05, 0.5 * 1.00 / 1.05] = [55/105, 50/105]
        # Bar 1 publishes again [1, 1] -> target weights = [0.5, 0.5] = [52.5/105, 52.5/105].
        # Drifted turnover = |0.5 - 55/105| + |0.5 - 50/105| = 2.5/105 + 2.5/105 = 5/105!
        # Bar 2 returns: [+0.20, 0.00] -> since we rebalanced back to [0.5, 0.5], bar 2 return = 0.10.
        returns = np.array([[0.0, 0.0], [0.10, 0.0], [0.20, 0.0]], dtype=np.float64)
        factors = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        pub = np.array([1, 1, 0], dtype=np.uint8)
        mkt = prepare_market(returns, np.ones((3, 2), dtype=np.uint8), np.array([1, 2, 3], dtype=np.int64))
        res = simulate(
            mkt,
            factors,
            published_mask=pub,
            config={"delay": 0, "decay": 0, "neutralization": "NONE", "save_bar_details": True},
        )
        bar_ret = np.asarray(res["series"]["bar_returns"], dtype=np.float64)
        bar_to = np.asarray(res["series"]["bar_turnovers"], dtype=np.float64)
        # bar_ret[0] = bar 1 return (0.5*0.10 = 0.05); bar_ret[1] = bar 2 return (0.5*0.20 = 0.10)
        self.assertAlmostEqual(bar_ret[0], 0.05, places=14)
        self.assertAlmostEqual(bar_ret[1], 0.10, places=14)
        # NAV-normalized drifted weights at bar 1 close: [55/105, 50/105]; target [0.5, 0.5] -> turnover = 5/105
        expected_nav_drifted_to = abs(0.5 - (0.5 * 1.10) / 1.05) + abs(0.5 - (0.5 * 1.00) / 1.05)
        self.assertAlmostEqual(bar_to[0], 1.0, places=14)
        self.assertAlmostEqual(bar_to[1], expected_nav_drifted_to, places=14)

    # 15. Dynamic universe (listings & delistings via valid_mask)
    def test_15_dynamic_universe_listing_and_delisting(self):
        n_t, n_s = 8, 4
        returns = np.full((n_t, n_s), 0.01, dtype=np.float64)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        # Stock 0 not listed until bar 3; Stock 3 delisted after bar 4
        valid[:3, 0] = 0
        returns[:3, 0] = np.nan
        valid[5:, 3] = 0
        returns[5:, 3] = np.nan
        factors = np.tile(np.array([[2.0, 1.0, -1.0, -2.0]]), (n_t, 1))
        mkt = prepare_market(returns, valid, np.arange(n_t, dtype=np.int64))
        res = simulate(mkt, factors, config={"delay": 0, "decay": 0, "neutralization": "MARKET"})
        daily_ret = np.asarray(res["series"]["daily_returns"], dtype=np.float64)
        # Formal missing-return rule: stock 3 is held at bar 4 and delisted with NaN return at bar 5
        # -> bar 5 MUST NOT silently zero-fill the missing return; other bars remain finite.
        self.assertTrue(np.isnan(daily_ret[4]))
        self.assertTrue(np.all(np.isfinite(np.delete(daily_ret, 4))))
        self.assertEqual(res["series"]["long_count"][1] + res["series"]["short_count"][1], 3)
        self.assertEqual(res["series"]["long_count"][4] + res["series"]["short_count"][4], 4)
        self.assertEqual(res["series"]["long_count"][6] + res["series"]["short_count"][6], 3)

    # 16. Long-short Compound NAV basis & intraday-to-daily compounding
    def test_16_compound_nav_and_intraday_daily_aggregation(self):
        # 2 trading days, 2 bars per day; constant bar returns r_p = +0.10 on every earning bar
        # Day 1: bar 0 earns 0, bar 1 earns +0.10 -> day 1 return = 0.10
        # Day 2: bar 2 earns +0.10, bar 3 earns +0.10 -> day 2 return = (1.10)*(1.10)-1 = 0.21
        # Total compound NAV = (1.10) * (1.21) = 1.331
        day_ids = np.array([20240102, 20240102, 20240103, 20240103], dtype=np.int64)
        returns = np.array([[0.0, 0.0], [0.20, 0.0], [0.20, 0.0], [0.20, 0.0]], dtype=np.float64)
        factors = np.tile(np.array([[1.0, -1.0]]), (4, 1))
        mkt = prepare_market(returns, np.ones((4, 2), dtype=np.uint8), day_ids)
        res = simulate(mkt, factors, config={"delay": 0, "decay": 0, "neutralization": "MARKET"})
        self.assertEqual(res["diagnostics"]["basis"], "compound_nav")
        daily_ret = np.asarray(res["series"]["daily_returns"], dtype=np.float64)
        nav = np.asarray(res["series"]["nav"], dtype=np.float64)
        np.testing.assert_allclose(daily_ret, [0.10, 0.21], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(nav, [1.10, 1.331], rtol=1e-13, atol=1e-13)

    # 17. Streaming chunked SimulationSession == one-shot across chunk sizes (3, 7, 15)
    def test_17_streaming_chunked_matches_oneshot_all_chunk_sizes(self):
        rng = np.random.default_rng(777)
        n_t, n_s = 60, 12
        day_ids = np.repeat(np.arange(20240101, 20240101 + 15, dtype=np.int64), 4)
        # Generate intraday close/prev_close and test carry_last_close/carry_last_day_id too
        base_close = 10.0 + np.cumsum(rng.normal(0.0, 0.05, size=(n_t, n_s)), axis=0)
        prev_close = np.zeros_like(base_close)
        for d in range(15):
            pc = np.full(n_s, 10.0) if d == 0 else base_close[d * 4 - 1]
            prev_close[d * 4 : (d + 1) * 4] = pc
        vol = np.full_like(base_close, 1000.0)
        full_ret = compute_returns(
            base_close, prev_close=prev_close, volume=vol, trading_day_id=day_ids, mode="intraday"
        )["returns"]

        factors = rng.normal(0.0, 1.0, size=(n_t, n_s))
        pub = (np.arange(n_t) % 2 == 0).astype(np.uint8)
        sig = (np.arange(n_t) >= 8).astype(np.uint8)
        valid = np.ones((n_t, n_s), dtype=np.uint8)
        cfg = {"delay": 2, "decay": 4, "neutralization": "MARKET", "truncation": 0.15, "groups": 4}

        oneshot = simulate(
            prepare_market(full_ret, valid, day_ids),
            factors,
            published_mask=pub,
            signal_mask=sig,
            config=cfg,
        )

        for chunk_size in (3, 7, 15):
            with self.subTest(chunk_size=chunk_size):
                sess = SimulationSession(n_s, cfg)
                carry_c = None
                carry_d = None
                for start in range(0, n_t, chunk_size):
                    end = min(n_t, start + chunk_size)
                    r_chunk = compute_returns(
                        base_close[start:end],
                        prev_close=prev_close[start:end],
                        volume=vol[start:end],
                        trading_day_id=day_ids[start:end],
                        mode="intraday",
                        carry_last_close=carry_c,
                        carry_last_day_id=carry_d,
                    )
                    carry_c = r_chunk["carry_last_close"]
                    carry_d = r_chunk["carry_last_day_id"]
                    np.testing.assert_allclose(r_chunk["returns"], full_ret[start:end], rtol=1e-14, atol=1e-14)
                    cm = prepare_market(r_chunk["returns"], valid[start:end], day_ids[start:end])
                    sess.step(cm, factors[start:end], published_mask=pub[start:end], signal_mask=sig[start:end])
                streamed = sess.finalize()
                np.testing.assert_allclose(
                    streamed["series"]["daily_returns"],
                    oneshot["series"]["daily_returns"],
                    rtol=1e-13,
                    atol=1e-13,
                )
                for key in ("sharpe", "fitness", "annual_return", "turnover", "max_drawdown", "ic_mean", "rank_ic_mean"):
                    self.assertAlmostEqual(streamed["summary"][key], oneshot["summary"][key], places=12)

    # 18. Parallel simulate_batch == sequential simulate
    def test_18_batch_parallel_matches_sequential(self):
        rng = np.random.default_rng(2026)
        n_t, n_s = 50, 20
        returns = rng.normal(0.0002, 0.015, size=(n_t, n_s))
        day_ids = np.arange(20240101, 20240101 + n_t, dtype=np.int64)
        mkt = prepare_market(returns, np.ones((n_t, n_s), dtype=np.uint8), day_ids)

        factors_list = [rng.normal(0.0, 1.0, size=(n_t, n_s)) for _ in range(8)]
        configs = [
            {"delay": i % 3, "decay": 0 if i % 2 == 0 else 4, "neutralization": "MARKET" if i < 4 else "NONE", "truncation": 0.1 * (i % 3)}
            for i in range(8)
        ]
        batch_res = simulate_batch(mkt, factors_list, configs=configs)
        self.assertEqual(len(batch_res), 8)
        for i in range(8):
            seq_res = simulate(mkt, factors_list[i], config=configs[i])
            np.testing.assert_allclose(
                batch_res[i]["series"]["daily_returns"], seq_res["series"]["daily_returns"], rtol=1e-14, atol=1e-14
            )
            self.assertAlmostEqual(batch_res[i]["summary"]["sharpe"], seq_res["summary"]["sharpe"], places=13)
            self.assertAlmostEqual(batch_res[i]["summary"]["rank_ic_mean"], seq_res["summary"]["rank_ic_mean"], places=13)

    # 19. Repeated parameter sweep reusing PreparedMarket without recomputing factor
    def test_19_repeated_parameter_sweep_reuses_market(self):
        rng = np.random.default_rng(99)
        n_t, n_s = 40, 15
        returns = rng.normal(0.0, 0.01, size=(n_t, n_s))
        factors = rng.normal(0.0, 1.0, size=(n_t, n_s))
        mkt = prepare_market(returns, np.ones((n_t, n_s), dtype=np.uint8), np.arange(n_t, dtype=np.int64))
        self.assertIsInstance(mkt, PreparedMarket)
        sweep_configs = [
            {"delay": d, "decay": k, "truncation": t}
            for d in (0, 1)
            for k in (0, 3)
            for t in (0.0, 0.1)
        ]
        results = [simulate(mkt, factors, config=c) for c in sweep_configs]
        self.assertEqual(len(results), 8)
        # Different decay/delay/truncation produce distinct results while sharing identical market handle
        sharpes = [r["summary"]["sharpe"] for r in results]
        self.assertGreater(len(set(round(s, 8) for s in sharpes)), 3)

    # 20. Custom interval return compounding & legacy C++ daily return matrix parity
    def test_20_aggregate_returns_and_legacy_return_matrix_parity(self):
        rng = np.random.default_rng(555)
        n_t, n_s = 20, 8
        base_ret = rng.normal(0.0005, 0.005, size=(n_t, n_s))
        starts = np.array([0, 5, 10, 15], dtype=np.int64)
        ends = np.array([5, 10, 15, 20], dtype=np.int64)
        agg = aggregate_returns(base_ret, starts, ends)
        expected = np.vstack([np.prod(1.0 + base_ret[s:e], axis=0) - 1.0 for s, e in zip(starts, ends)])
        np.testing.assert_allclose(agg, expected, rtol=1e-14, atol=1e-14)

        # Legacy C++ return_matrix parity on daily close/prev_close
        close = 10.0 + np.abs(rng.normal(0.0, 1.0, size=(n_t, n_s)))
        prev_close = 10.0 + np.abs(rng.normal(0.0, 1.0, size=(n_t, n_s)))
        vol = np.full((n_t, n_s), 5000.0)
        to = vol * close
        member = np.ones((n_t, n_s), dtype=bool)
        legacy_ret = np.asarray(_native.price_returns(close, prev_close), dtype=np.float64)
        new_ret = compute_returns(close, prev_close=prev_close, volume=vol, turnover=to, member=member, mode="daily")[
            "returns"
        ]
        np.testing.assert_array_equal(new_ret, legacy_ret)


if __name__ == "__main__":
    unittest.main()
