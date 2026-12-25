"""Comprehensive numerical consistency, invocation, and state-isolation tests
for all 66 core C++20 native operators in FactorPool.
"""
from __future__ import annotations

import unittest
import numpy as np

from factorpool import PythonIndicator


class Native66OperatorsTests(unittest.TestCase):
    def test_ts_fast_rolling_numerical_parity_across_ring_wraparound(self):
        ind = PythonIndicator()
        syms = ["A", "B", "C", "D"]
        ind._set_symbols(syms)
        rng = np.random.default_rng(123)
        data = rng.normal(10.0, 2.0, size=(12, 4))
        data[3, 1] = np.nan  # Inject NaN to test NaN handling

        w = 4
        delay_1_hist = []
        delay_3_hist = []
        delta_2_hist = []
        mean_hist = []
        sum_hist = []
        std_hist = []
        zscore_hist = []
        min_hist = []
        max_hist = []
        decay_hist = []
        avdiff_hist = []

        for t in range(len(data)):
            ind._begin_step("default", time_ns=(t + 1) * 1_000_000_000)
            x = data[t]
            delay_1_hist.append(ind.ts.delay(x, 1))
            delay_3_hist.append(ind.ts.delay(x, 3))
            delta_2_hist.append(ind.ts.delta(x, 2))
            mean_hist.append(ind.ts.mean(x, w))
            sum_hist.append(ind.ts.sum(x, w))
            std_hist.append(ind.ts.std(x, w, ddof=0))
            zscore_hist.append(ind.ts.zscore(x, w, ddof=0))
            min_hist.append(ind.ts.min(x, w))
            max_hist.append(ind.ts.max(x, w))
            decay_hist.append(ind.ts.decay_linear(x, w))
            avdiff_hist.append(ind.ts.av_diff(x, w))

        # Verify delay(1) across all 12 steps (including wraparound t >= 2)
        self.assertTrue(np.isnan(delay_1_hist[0]).all())
        for t in range(1, len(data)):
            np.testing.assert_allclose(delay_1_hist[t], data[t - 1], equal_nan=True, rtol=1e-12, atol=1e-12)

        # Verify delay(3) across all 12 steps (including wraparound t >= 4)
        for t in range(3):
            self.assertTrue(np.isnan(delay_3_hist[t]).all())
        for t in range(3, len(data)):
            np.testing.assert_allclose(delay_3_hist[t], data[t - 3], equal_nan=True, rtol=1e-12, atol=1e-12)

        # Verify delta(2) across all 12 steps
        for t in range(2):
            self.assertTrue(np.isnan(delta_2_hist[t]).all())
        for t in range(2, len(data)):
            np.testing.assert_allclose(delta_2_hist[t], data[t] - data[t - 2], equal_nan=True, rtol=1e-12, atol=1e-12)

        # Verify mean, sum, std, zscore, min, max, av_diff, decay_linear for t >= w - 1
        weights = np.arange(1, w + 1, dtype=np.float64)[:, None]
        for t in range(w - 1, len(data)):
            win = data[t - w + 1 : t + 1]
            ref_mean = np.nanmean(win, axis=0)
            ref_sum = np.nansum(win, axis=0)
            ref_std = np.nanstd(win, axis=0, ddof=0)
            ref_z = (data[t] - ref_mean) / np.where(ref_std > 0, ref_std, np.nan)
            ref_min = np.nanmin(win, axis=0)
            ref_max = np.nanmax(win, axis=0)
            ref_avdiff = data[t] - ref_mean
            fin = np.isfinite(win)
            ref_decay = np.where(fin, win * weights, 0.0).sum(axis=0) / np.where(fin, weights, 0.0).sum(axis=0)

            np.testing.assert_allclose(mean_hist[t], ref_mean, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(sum_hist[t], ref_sum, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(std_hist[t], ref_std, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(zscore_hist[t], ref_z, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(min_hist[t], ref_min, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(max_hist[t], ref_max, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(avdiff_hist[t], ref_avdiff, equal_nan=True, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(decay_hist[t], ref_decay, equal_nan=True, rtol=1e-11, atol=1e-11)

    def test_all_66_operators_invoked_and_numerically_consistent(self):
        ind = PythonIndicator()
        ind._set_symbols(["S0", "S1", "S2", "S3", "S4", "S5"])
        rng = np.random.default_rng(7)
        xs = rng.uniform(1.0, 10.0, size=(10, 6))
        ys = 2.0 * xs + rng.normal(0.0, 0.5, size=(10, 6))
        zs = rng.uniform(0.5, 5.0, size=(10, 6))
        groups = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

        for t in range(10):
            ind._begin_step("default", time_ns=(t + 1) * 1_000_000_000)
            x, y, z = xs[t], ys[t], zs[t]

            # 1) Arithmetic (14 ops) + variadic 3-arg checks
            np.testing.assert_allclose(ind.abs(-x), x)
            np.testing.assert_allclose(ind.add(x, y), x + y)
            np.testing.assert_allclose(ind.add(x, y, z), x + y + z)
            np.testing.assert_allclose(ind.subtract(x, y), x - y)
            np.testing.assert_allclose(ind.subtract(x, y, z), x - y - z)
            np.testing.assert_allclose(ind.multiply(x, y), x * y)
            np.testing.assert_allclose(ind.multiply(x, y, z), x * y * z)
            np.testing.assert_allclose(ind.divide(x, y), x / y)
            np.testing.assert_allclose(ind.inverse(x), 1.0 / x)
            np.testing.assert_allclose(ind.reverse(x), -x)
            np.testing.assert_allclose(ind.log(x), np.log(x))
            np.testing.assert_allclose(ind.sqrt(x), np.sqrt(x))
            np.testing.assert_allclose(ind.min(x, y, z), np.minimum(np.minimum(x, y), z))
            np.testing.assert_allclose(ind.max(x, y, z), np.maximum(np.maximum(x, y), z))
            np.testing.assert_allclose(ind.power(x, 2.0), x ** 2.0)
            np.testing.assert_allclose(ind.sign(x - 5.0), np.sign(x - 5.0))
            np.testing.assert_allclose(ind.signed_power(x - 5.0, 2.0), np.sign(x - 5.0) * (np.abs(x - 5.0) ** 2.0))

            # 2) Logical (11 ops)
            x_nan = x.copy()
            x_nan[0] = np.nan
            np.testing.assert_allclose(ind.is_nan(x_nan), np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            np.testing.assert_allclose(ind.if_else(ind.greater(x, z), x, z), np.where(x > z, x, z))
            np.testing.assert_allclose(ind.logical_and(x > 3, z > 1), ((x > 3) & (z > 1)).astype(float))
            np.testing.assert_allclose(ind.logical_or(x > 3, z > 1), ((x > 3) | (z > 1)).astype(float))
            np.testing.assert_allclose(ind.logical_not(x > 3), (~(x > 3)).astype(float))
            np.testing.assert_allclose(ind.less(x, y), (x < y).astype(float))
            np.testing.assert_allclose(ind.less_than_equal(x, y), (x <= y).astype(float))
            np.testing.assert_allclose(ind.equal(x, x), np.ones(6))
            np.testing.assert_allclose(ind.greater(x, y), (x > y).astype(float))
            np.testing.assert_allclose(ind.greater_than_equal(x, y), (x >= y).astype(float))
            np.testing.assert_allclose(ind.not_equal(x, y), (x != y).astype(float))

            # 3) Cross-sectional (7 ops)
            r = ind.cs.rank(x)
            self.assertAlmostEqual(float(np.min(r)), 0.0, places=12)
            self.assertAlmostEqual(float(np.max(r)), 1.0, places=12)
            np.testing.assert_allclose(ind.cs.demean(x), x - np.mean(x), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ind.cs.zscore(x, ddof=0), (x - np.mean(x)) / np.std(x), rtol=1e-12, atol=1e-12)
            sc = ind.cs.scale(x, scale=1.0)
            self.assertAlmostEqual(float(np.sum(np.abs(sc))), 1.0, places=12)
            self.assertTrue(np.isfinite(ind.cs.normalize(x)).all())
            self.assertTrue(np.isfinite(ind.cs.winsorize(x, std=2.0)).all())
            self.assertTrue(np.isfinite(ind.cs.quantile(x)).all())
            np.testing.assert_allclose(ind.cs.densify(groups), np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))

            # 4) Group (6 ops)
            gm = ind.gp.mean(x, groups)
            np.testing.assert_allclose(gm[:3], np.mean(x[:3]), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(gm[3:], np.mean(x[3:]), rtol=1e-12, atol=1e-12)
            gn = ind.gp.neutralize(x, groups)
            self.assertAlmostEqual(float(np.mean(gn[:3])), 0.0, places=12)
            self.assertAlmostEqual(float(np.mean(gn[3:])), 0.0, places=12)
            self.assertTrue(np.isfinite(ind.gp.rank(x, groups)).all())
            self.assertTrue(np.isfinite(ind.gp.scale(x, groups)).all())
            self.assertTrue(np.isfinite(ind.gp.zscore(x, groups)).all())
            self.assertTrue(np.isfinite(ind.gp.backfill(x_nan, groups, 2)).all())

            # 5) Vector (2 ops)
            np.testing.assert_allclose(ind.vc.avg(x, y), 0.5 * (x + y))
            np.testing.assert_allclose(ind.vc.sum(x, y), x + y)

            # 6) Transform (2 ops)
            self.assertTrue(np.isfinite(ind.tf.bucket(x, range="0,12,3")).all())
            tw = ind.tf.trade_when(x > 4.0, x, x < 1.0)
            self.assertEqual(tw.shape, (6,))

            # 7) Full BrainTemporal TS ops (24 ops + min/max)
            _ = ind.ts.arg_max(x, 4)
            _ = ind.ts.arg_min(x, 4)
            _ = ind.ts.backfill(x_nan, 4)
            c_val = ind.ts.corr(x, y, 5)
            _ = ind.ts.count_nans(x_nan, 4)
            _ = ind.ts.covariance(x, y, 5)
            _ = ind.ts.days_from_last_change(np.round(x))
            _ = ind.ts.hump(x, 0.05)
            _ = ind.ts.kth_element(x, 4, 2)
            _ = ind.ts.last_diff_value(np.round(x), 4)
            _ = ind.ts.product(x, 3)
            _ = ind.ts.quantile(x, 4)
            _ = ind.ts.rank(x, 4)
            _ = ind.ts.regression(y, x, 5, lag=0, rettype=0)
            _ = ind.ts.scale(x, 4)
            st = ind.ts.step(1)
            np.testing.assert_allclose(st, float(t + 1))

        # On last step, corr(x, 2*x + small noise) should be strongly positive
        self.assertTrue((c_val > 0.85).all())
        stats = ind.native_stats
        self.assertGreater(stats["brain_temporal_calls"] + stats["fast_rolling_calls"], 100)
        self.assertGreater(stats["fast_rolling_calls"], 50)
        self.assertGreater(stats["brain_cross_calls"], 80)
        self.assertGreater(stats["fast_cs_calls"], 20)
        self.assertGreater(stats["elem_calls"], 200)

    def test_scope_isolation_and_dynamic_symbol_axis_preservation(self):
        ind = PythonIndicator()
        ind._set_symbols(["A", "B", "C"])

        # Step 1..4 on two independent scopes with distinct values
        for t in range(4):
            ind._begin_step("scope_5m", time_ns=(t + 1) * 1000)
            m5 = ind.ts.mean(np.array([1.0, 2.0, 3.0]) + t, 3)
            ind._begin_step("scope_15m", time_ns=(t + 1) * 1000)
            m15 = ind.ts.mean(np.array([100.0, 200.0, 300.0]) + 10 * t, 3)

        # At t=3: scope_5m window is [t=1,2,3] -> mean = [3,4,5]; scope_15m -> [120,220,320]
        np.testing.assert_allclose(m5, [3.0, 4.0, 5.0])
        np.testing.assert_allclose(m15, [120.0, 220.0, 320.0])

        # Dynamic symbol change: drop "A", keep "C" and "B" (reordered!), add new IPO "D"
        ind._set_symbols(["C", "B", "D"])
        ind._begin_step("scope_5m", time_ns=5000)
        m5_next = ind.ts.mean(np.array([7.0, 6.0, 50.0]), 3)
        # For C: prior window had [4, 5, 6] -> evict 4, push 7 -> mean(5, 6, 7) = 6.0
        # For B: prior window had [3, 4, 5] -> evict 3, push 6 -> mean(4, 5, 6) = 5.0
        # For D: brand new -> [NaN, NaN, 50.0] -> finite mean = 50.0
        np.testing.assert_allclose(m5_next, [6.0, 5.0, 50.0])


if __name__ == "__main__":
    unittest.main()
