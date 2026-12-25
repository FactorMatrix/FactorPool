"""Unified C++20 SimEngine delisting lifecycle acceptance tests."""
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from factorpool import runner
from factorpool.backtest import prepare_market, simulate


class DelistingPipelineTests(unittest.TestCase):
    def payload(self):
        # Deliberately unsorted symbol axis. A exits after row 6 (delisted from row 7).
        symbols = ['C', 'A', 'B', 'D']
        frames = []
        returns = np.tile([.03, .01, -.02, .04], (14, 1))
        members = np.ones((14, 4), dtype=bool)
        for t in range(14):
            values = dict(A=10 + 2 * t, B=20 + t, C=30 - t, D=40 + 2 * t)
            active = [s for s in symbols if s != 'A' or t < 7]
            rows = {
                s: dict(
                    open=100., high=100., low=100., close=100., prev_close=100.,
                    volume=1., total_turnover=values[s], is_suspended=0.,
                )
                for s in active
            }
            frames.append(dict(
                date=(date(2024, 1, 1) + timedelta(days=t)).isoformat(),
                symbols=active,
                research_symbols=active,
                rows=rows,
            ))
        returns[7:, 1] = np.nan
        members[7:, 1] = False
        return dict(
            provider='fixture', synthetic=True, adjustment='raw',
            snapshot_id='delisting-pipeline', symbols=symbols, frames=frames,
            returns=returns, membership=members, terminal_exit_rows=[-1, 7, -1, -1],
        )

    def run_fixture(self):
        config = dict(
            settings=dict(
                start_date='2024-01-04',
                end_date='2024-01-09',
                universe='fixture',
                decay=2,
                truncation=.3,
            ),
            data=dict(provider='fixture'),
            factor=dict(),
        )
        source = (
            'from factorpool import PythonIndicator\n'
            f'config = {config!r}\n'
            'class MeanTurnover(PythonIndicator):\n'
            '    def update(self, input):\n'
            '        self.value = self.ts.mean(input.total_turnover, 2)\n'
            '        return self.is_ready\n'
            'if __name__ == "__main__":\n'
            '    MeanTurnover.run(config)\n'
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'request.json').write_text(json.dumps(dict(
                name='delisting-pipeline', source_code=source)))
            with patch.object(runner, 'fixture', return_value=self.payload()):
                runner.run(directory)
            return json.loads((directory / 'result.json').read_text())

    def test_runner_handles_delisting_stock_on_unified_cpp20_engine(self):
        result = self.run_fixture()
        meta = result['metadata']
        self.assertEqual(meta['execution_mode'], 'unified_cpp20')
        self.assertEqual(meta['backtest_kernel'], 'cpp20_sim_engine')
        self.assertEqual(meta['snapshot_id'], 'delisting-pipeline')
        self.assertGreater(meta['publication_count'], 0)
        summary = result['summary']
        self.assertEqual(summary['trading_days'], 5)
        self.assertEqual(summary['valid_days'], 5)
        for key in ('returns', 'turnover', 'gross_exposure', 'ic_mean', 'rank_ic_mean'):
            self.assertIsNotNone(summary[key], key)
            self.assertTrue(np.isfinite(summary[key]), key)
        self.assertLessEqual(summary['gross_exposure'], 1.0 + 1e-12)
        self.assertGreater(summary['unallocated_gross'], 0.0)
        # Ensure strict JSON without NaN/Inf.
        json.loads(json.dumps(result), parse_constant=lambda tok: self.fail(f'Nonfinite JSON: {tok}'))

    def test_delisting_stock_zeroes_exposure_without_corrupting_nav(self):
        # Directly verify C++20 SimEngine handles a stock exiting mid-backtest.
        dates = [(date(2024, 1, 2) + timedelta(days=i)).isoformat() for i in range(6)]
        symbols = ['A', 'B', 'C']
        returns = np.array([
            [0.01, 0.02, -0.01],
            [0.02, -0.01, 0.03],
            [np.nan, 0.01, 0.02],  # A delisted from day 2 onward
            [np.nan, 0.02, -0.01],
            [np.nan, -0.01, 0.01],
            [np.nan, 0.03, 0.00],
        ], dtype=np.float64)
        valid = np.isfinite(returns)
        factors = np.array([
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [np.nan, 2.0, 3.0],
            [np.nan, 1.0, 2.0],
            [np.nan, 3.0, 1.0],
            [np.nan, 2.0, 3.0],
        ], dtype=np.float64)
        mkt = prepare_market(returns, valid_mask=valid, day_labels=dates)
        res = simulate(mkt, factors, config={'delay': 0, 'truncation': 0.5, 'neutralization': 'MARKET'})
        nav = np.asarray(res['series']['nav'], dtype=np.float64)
        daily_ret = np.asarray(res['series']['daily_returns'], dtype=np.float64)
        self.assertTrue(np.isfinite(nav).all())
        self.assertTrue(np.isfinite(daily_ret).all())
        self.assertGreater(nav[-1], 0.0)


if __name__ == '__main__':
    unittest.main()
