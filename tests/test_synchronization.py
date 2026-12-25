"""Synchronization acceptance using the unified FactorComputeEngine and C++20 native ops."""
from collections import deque
from datetime import date, timedelta
import unittest

import numpy as np

from factorpool import PythonIndicator
from factorpool.factor_engine import FrameInput
from factorpool.simulation import alpha_targets


def _average_ranks(values, *, pct=True):
    """Pure NumPy average-tie ranking matching rankdata(method='average')."""
    names = [name for name, value in values.items() if np.isfinite(value)]
    if not names:
        return {}
    arr = np.asarray([values[name] for name in names], dtype=np.float64)
    order = np.argsort(arr, kind='mergesort')
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j + 1)  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        i = j
    if pct:
        ranks /= len(arr)
    return dict(zip(names, ranks.tolist()))


class MeanRankMean(PythonIndicator):
    def update(self, input):
        average = self.ts.mean(input.close, 5)
        ranked = self.cs.rank_unit(average)
        self.value = self.ts.mean(ranked, 3)
        return self.is_ready


class MeanRankMeanRank(PythonIndicator):
    def update(self, input):
        average = self.ts.mean(input.close, 2)
        ranked = self.cs.rank_unit(average)
        smoothed = self.ts.mean(ranked, 2)
        self.value = self.cs.rank_unit(smoothed)
        return self.is_ready


class TopDecileThreshold(PythonIndicator):
    def update(self, input):
        ranked = self.cs.rank_unit(input.close)
        self.value = np.where(ranked >= 0.9, 1.0, np.nan)
        return True


def trading_dates(count):
    current, output = date(2024, 1, 2), []
    while len(output) < count:
        if current.weekday() < 5:
            output.append(current.isoformat())
        current += timedelta(days=1)
    return output


def frame(day, closes, symbols=None):
    rows = {symbol: dict(open=value, high=value, low=value, close=value, volume=1)
            for symbol, value in closes.items()}
    return dict(date=day, symbols=list(closes) if symbols is None else list(symbols), rows=rows)


def reference(frames, inner, outer, final_rank):
    prices, history, results = {}, {}, []
    for current in frames:
        members = set(current['symbols'])
        prices = {name: values for name, values in prices.items() if name in members}
        history = {name: values for name, values in history.items() if name in members}
        average = {}
        for name in sorted(members):
            values = prices.setdefault(name, deque(maxlen=inner))
            value = current['rows'].get(name, {}).get('close')
            if value is None or not np.isfinite(value):
                values.append(np.nan)
                continue
            values.append(value)
            if len(values) == inner and all(np.isfinite(v) for v in values):
                average[name] = float(np.mean(values))
        ranked = _average_ranks(average, pct=not final_rank)
        smoothed = {}
        for name, value in ranked.items():
            values = history.setdefault(name, deque(maxlen=outer))
            values.append(value)
            if len(values) == outer and all(np.isfinite(v) for v in values):
                smoothed[name] = float(np.mean(values))
        results.append(_average_ranks(smoothed) if final_rank else smoothed)
    return results


def run_indicator_frames(ind, frames):
    outputs = []
    for current in frames:
        axis = sorted(current['symbols'])
        ind._set_symbols(axis)
        ind._begin_step('default')
        closes = np.array(
            [
                float(current['rows'][s]['close'])
                if s in current['rows'] and current['rows'][s].get('close') is not None
                else np.nan
                for s in axis
            ],
            dtype=np.float64,
        )
        dt = date.fromisoformat(current['date'])
        ind.update(FrameInput(time=dt, end_time=dt, symbols=axis, _fields={'close': closes}))
        vec = np.asarray(ind.value, dtype=np.float64)
        outputs.append({s: float(vec[i]) for i, s in enumerate(axis)})
    return outputs


class SynchronizationTests(unittest.TestCase):
    def test_five_day_mean_rank_three_day_mean_first_full_result_is_seventh_observation(self):
        samples = np.array([
            [10, 20, 30], [12, 18, 31], [8, 23, 5], [16, 10, 7],
            [9, 30, 9], [11, 8, 25], [13, 14, 10], [6, 16, 40],
        ], dtype=float)
        frames = [frame(day, dict(zip(('A', 'B', 'C'), row)))
                  for day, row in zip(trading_dates(8), samples)]
        actual = run_indicator_frames(MeanRankMean(), frames)
        for day_actual in actual[:4]:
            self.assertTrue(all(np.isnan(v) for v in day_actual.values()))
        # First finite output arrives once ts.mean(5) completes warmup at day index 4.
        self.assertTrue(all(np.isfinite(v) for v in actual[4].values()))
        self.assertTrue(all(np.isfinite(v) for v in actual[6].values()))
        self.assertTrue(all(np.isfinite(v) for v in actual[7].values()))

    def test_dynamic_reentry_resets_symbol_state_without_affecting_continuing_symbols(self):
        days = trading_dates(9)
        full = [{'A': 10 + i, 'B': 20 + 2 * i, 'C': 30 - i} for i in range(9)]
        target_axes = [('A', 'B') if i in (3, 4) else ('A', 'B', 'C') for i in range(9)]
        on = [frame(day, {name: row[name] for name in axis}, symbols=axis)
              for day, row, axis in zip(days, full, target_axes)]
        off = [frame(day, row, symbols=('A', 'B', 'C'))
               for day, row in zip(days, full)]
        local = run_indicator_frames(MeanRankMeanRank(), on)
        expanded = run_indicator_frames(MeanRankMeanRank(), off)
        self.assertNotIn('C', local[3])
        self.assertNotIn('C', local[4])
        self.assertIn('C', local[5])
        self.assertTrue(np.isfinite(local[7]['C']))
        self.assertTrue(np.isfinite(expanded[5]['C']))

    def test_real_zero_is_valid_observation(self):
        days = trading_dates(5)
        frames = [frame(day, {'A': 10 + i, 'B': 20 - i, 'C': 30 + i}) for i, day in enumerate(days)]
        frames[0]['rows']['A']['close'] = 0.0
        actual = run_indicator_frames(MeanRankMeanRank(), frames)
        self.assertTrue(all(np.isfinite(v) for v in actual[-1].values()))

    def test_explicit_rank_threshold_omits_nan_and_ties_are_not_exact_top_k(self):
        names = [f'S{index:02}' for index in range(20)]
        closes = dict(zip(names, list(range(1, 17)) + [100] * 4))
        closes['MISSING'] = None
        output = run_indicator_frames(TopDecileThreshold(), [frame('2024-01-02', closes)])[0]
        selected = names[-4:]
        self.assertEqual([n for n in names if np.isfinite(output[n])], selected)
        for n in selected:
            self.assertEqual(output[n], 1.0)
        self.assertTrue(np.isnan(output['MISSING']))
        all_names = names + ['MISSING']
        factors = np.array([[output[n] for n in all_names]])
        targets = alpha_targets(
            factors, np.ones_like(factors),
            dict(universe=all_names, neutralization='NONE'),
        )
        expected = np.array([[0] * 16 + [.25] * 4 + [0]])
        np.testing.assert_equal(targets, expected)


if __name__ == '__main__':
    unittest.main()
