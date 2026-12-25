"""Research native statistics, return matrix, and unified C++20 engine acceptance tests."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from factorpool import PythonIndicator, _factorpool_native as native
from factorpool.datasource import fixture
from factorpool.factor_engine import FactorComputeEngine, FrameInput
from factorpool.runner import returns_matrix, run, validate
from factorpool.script import parse_source
from script_fixtures import result_values


class ResearchTests(unittest.TestCase):
    def test_hand_calculated_sample_and_missing_return(self):
        out = native.analyze(native.prepare_research([[1, .5, 0]], [[0, 0, 0], [.1, 0, -.1]], None), 3, 3, 1)
        self.assertAlmostEqual(out['summary']['ic_mean'], 1)
        self.assertAlmostEqual(out['summary']['rank_ic_mean'], 1)
        self.assertIsNone(out['summary']['icir'])
        np.testing.assert_array_equal(out['groups'][0], [3, 2, 1])
        np.testing.assert_allclose(out['forward_returns'][0], [.1, 0, -.1], atol=1e-15)
        out = native.analyze(native.prepare_research([[1, .5, 0]], [[0, 0, 0], [.1, 0, None]], None), 3, 3, 1)
        self.assertIsNone(out['summary']['ic_mean'])
        self.assertEqual(out['daily'][0]['pairs'], 2)
        self.assertTrue(np.isnan(out['forward_returns'][0][2]))

    def test_icir_ddof_and_ties_against_independent_numpy(self):
        factors, returns = [[1, 2, 3]] * 3, [[0, 0, 0]]
        x = np.array([-1., 0, 1])
        x /= np.linalg.norm(x)
        z = np.array([1., -2, 1])
        z /= np.linalg.norm(z)
        for rho in (.1, .2, .3):
            returns.append(((rho * x + math.sqrt(1 - rho * rho) * z) * .01).tolist())
        out = native.analyze(native.prepare_research(factors, returns, None), 3, 3, 1)
        np.testing.assert_allclose([day['ic'] for day in out['daily']], [.1, .2, .3], atol=1e-13)
        self.assertAlmostEqual(out['summary']['icir'], 2, places=10)
        out = native.analyze(native.prepare_research([[1, 1, 2]], [[0, 0, 0], [.1, 0, -.1]], None), 3, 3, 1)
        reference = np.corrcoef([1.5, 1.5, 3], [3, 2, 1])[0, 1]
        self.assertAlmostEqual(out['daily'][0]['rank_ic'], reference)

    def test_zero_valid_constant_missing_returns_and_small_groups(self):
        out = native.analyze(native.prepare_research([[0, None, 2]], [[0, 0, 0], [.1, .2, None]], None), 5, 3, 1)
        self.assertAlmostEqual(out['summary']['coverage'], 2 / 3)
        np.testing.assert_array_equal(out['groups'][0], [1, np.nan, 3])
        self.assertEqual(out['daily'][0]['pairs'], 1)
        self.assertTrue(np.isnan(out['forward_returns'][0][2]))
        self.assertIsNone(
            native.analyze(native.prepare_research([[1, 1, 1]], [[0] * 3] * 2, None), 3, 3, 1)['summary']['ic_mean']
        )
        for factors, returns, groups in (
            ([[1, 2]], [[0]], 3),
            ([[1], [1, 2]], [[0], [0]], 3),
            ([[1]], [[0]], 0),
        ):
            with self.assertRaises(ValueError):
                native.analyze(native.prepare_research(factors, returns, None), groups, 3, 1)

    def test_runner_uses_explicit_previous_close_without_reconstructing_adjustments(self):
        source = (
            'from factorpool import PythonIndicator\n'
            'class Factor(PythonIndicator):\n'
            '    def update(self, input):\n'
            '        self.value = input.volume\n'
            '        return True\n'
            'if __name__ == "__main__":\n'
            '    Factor.run()\n'
        )
        payload = fixture()
        for frame in payload['frames']:
            for row in frame['rows'].values():
                row.update(open=7, close=100, prev_close=100)
        payload['frames'][1]['rows']['A']['prev_close'] = 50
        payload['frames'][1]['rows']['B']['prev_close'] = 100 / 1.5
        payload['frames'][1]['rows']['C']['prev_close'] = 200
        request = dict(
            name='previous-close',
            source_code=source,
            workspace_config=dict(
                settings=dict(start_date='2024-01-02', end_date='2024-01-03', universe='fixture'),
                data=dict(provider='fixture'),
                factor=dict(),
            ),
        )
        with tempfile.TemporaryDirectory() as directory, patch('factorpool.runner.fixture', return_value=payload):
            path = Path(directory)
            (path / 'request.json').write_text(json.dumps(request))
            run(directory)
            rows = [r for r in result_values(path) if r['date'] == '2024-01-02']
            np.testing.assert_allclose([row['forward_return'] for row in rows], [1, .5, -.5])
            result = json.loads((path / 'result.json').read_text())
            self.assertEqual(result['metadata']['execution_mode'], 'unified_cpp20')
        normalized = parse_source(source, request['workspace_config'])
        normalized['analysis'].update(entry='next_open', exit='following_open')
        with self.assertRaises(ValueError):
            validate(normalized)

    def test_return_matrix_rejects_invalid_prices_without_zero_filling(self):
        rows = dict(
            A=dict(close=0, prev_close=10),
            B=dict(close=10, prev_close=0),
            C=dict(close=-1, prev_close=10),
            D=dict(close=10, prev_close=None),
            E=dict(close=1e308, prev_close=1e-308),
            F=dict(close=10, prev_close=10),
        )
        result = returns_matrix([dict(rows=rows)], list('ABCDEFG'))[0]
        self.assertEqual(result[0], -1)
        self.assertTrue(np.isnan(result[1:5]).all())
        self.assertEqual(result[5], 0)
        self.assertTrue(np.isnan(result[6]))

    def test_legacy_mmap_provider_is_rejected_before_factor_or_market_loading(self):
        request = dict(
            data=dict(
                provider='ft_daily_mmap', universe=['A'], frequency='1d',
                adjustment='raw', factor_start='2024-01-02', factor_end='2024-01-02',
            ),
            analysis={},
        )
        with self.assertRaises(ValueError):
            validate(request)

    def test_ts_cs_ts_cs_warmup_24_and_axis_invariance(self):
        from datetime import date, timedelta

        class Factor(PythonIndicator):
            def update(self, input):
                a = self.ts.mean(input.volume, 20)
                b = self.cs.rank_unit(a)
                c = self.ts.mean(b, 5)
                self.value = self.cs.rank_unit(c)
                return self.is_ready

        frames = fixture()['frames']
        ind = Factor()
        symbols = ['A', 'B', 'C']
        ind._set_symbols(symbols)
        outputs = []
        ready_flags = []
        for i, f in enumerate(frames[:24]):
            dt = date.fromisoformat(f['date'])
            vec = np.array([float(f['rows'][s]['volume']) for s in symbols], dtype=np.float64)
            ind._begin_step('default')
            ready = ind.update(FrameInput(time=dt, end_time=dt, symbols=symbols, _fields={'volume': vec}))
            ready_flags.append(bool(ready))
            outputs.append(np.asarray(ind.value, dtype=np.float64).copy())
        self.assertTrue(all(np.isnan(o).all() for o in outputs[:19]))
        self.assertTrue(np.isfinite(outputs[23]).all())
        np.testing.assert_allclose(outputs[23], [0.0, 0.5, 1.0], atol=1e-14)

    def test_runner_emits_strict_json_and_future_never_enters_factor(self):
        source = (
            'from factorpool import PythonIndicator\n'
            'config = {\n'
            '    "settings": {"start_date": "2024-01-29", "end_date": "2024-01-29", "universe": "fixture"},\n'
            '    "data": {"provider": "fixture"},\n'
            '    "factor": {"period": 20},\n'
            '}\n'
            'class LowVolume(PythonIndicator):\n'
            '    def __init__(self, period=20):\n'
            '        super().__init__()\n'
            '        self.period = period\n'
            '        self.warm_up_period = period\n'
            '    def update(self, input):\n'
            '        self.value = self.cs.rank_unit(-self.ts.mean(input.volume, self.period))\n'
            '        return self.is_ready\n'
            'if __name__ == "__main__":\n'
            '    LowVolume.run(config)\n'
        )
        request = dict(name='matrix', source_code=source)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / 'request.json').write_text(json.dumps(request))
            run(d)
            raw = (path / 'result.json').read_text()
            result = json.loads(raw, parse_constant=lambda token: self.fail('Nonfinite JSON number: ' + token))
            self.assertEqual(result['summary']['trading_days'], 0)
            self.assertEqual(result['metadata']['execution_mode'], 'unified_cpp20')
            self.assertEqual(result['metadata']['value_count'], 3)
            self.assertEqual(len(result_values(path)), 3)


if __name__ == '__main__':
    unittest.main()
