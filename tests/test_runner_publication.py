"""A complete value artifact precedes simulation completion and final report publication."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from factorpool import runner
from factorpool.result_matrix import iter_result_chunks


LOW_VOLUME_SOURCE = '''
from factorpool import PythonIndicator

config = {
    "data": {"provider": "fixture"},
    "settings": {"frequency": "1d", "universe": "fixture"},
    "factor": {"period": 3},
}

class LowVolume(PythonIndicator):
    def __init__(self, period=3):
        super().__init__()
        self.period = int(period)
        self.warm_up_period = self.period

    def update(self, input):
        self.value = self.cs.rank_unit(self.ts.mean(input.volume, self.period))
        return self.is_ready

if __name__ == '__main__':
    LowVolume.run(config)
'''


class RunnerPublicationTests(unittest.TestCase):
    def request(self):
        return dict(
            name='early-artifact',
            source_code=LOW_VOLUME_SOURCE,
            workspace_config=dict(
                settings=dict(frequency='1d', start_date='2024-01-04', end_date='2024-01-18', universe='fixture'),
                data=dict(provider='fixture'),
                factor={'period': 3},
            ),
        )

    def prepare(self, directory):
        (directory / 'request.json').write_text(json.dumps(self.request()))

    def check_artifact(self, directory):
        marker = json.loads((directory / 'values-ready.json').read_text())
        self.assertEqual(marker['version'], 1)
        self.assertEqual(marker['artifact'], 'values.matrix')
        digest, count = hashlib.sha256(), 0
        for _, rows, _, checksum in iter_result_chunks(directory / 'values.matrix'):
            digest.update(bytes.fromhex(checksum))
            count += rows
        self.assertEqual(count, marker['value_count'])
        self.assertEqual(digest.hexdigest(), marker['sha256'])
        self.assertFalse((directory / 'values.matrix.tmp').exists())
        self.assertFalse((directory / 'values-ready.tmp').exists())
        return marker

    def test_closed_artifact_precedes_simulation_and_uses_unified_cpp20_kernel(self):
        orig_sim = runner.simulate_panel
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.prepare(directory)

            def inspect(*args, **kwargs):
                marker = self.check_artifact(directory)
                self.assertFalse((directory / 'result.json').exists())
                self.assertEqual(marker['value_count'], 33)
                return orig_sim(*args, **kwargs)

            with patch.object(runner, 'simulate_panel', side_effect=inspect):
                runner.run(directory)
            report = json.loads((directory / 'result.json').read_text())
            self.assertEqual(report['metadata']['value_count'], 33)
            self.assertEqual(report['metadata']['execution_mode'], 'unified_cpp20')
            self.assertEqual(report['metadata']['backtest_kernel'], 'cpp20_sim_engine')
            self.assertEqual(
                report['metadata']['value_artifact']['sha256'],
                self.check_artifact(directory)['sha256'],
            )
            self.assertIn('sharpe', report['summary'])
            self.assertEqual(len(report['series']['dates']), 10)

    def test_simulation_failure_leaves_no_success_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.prepare(directory)
            with patch.object(runner, 'simulate_panel', side_effect=RuntimeError('simulation failed')):
                with self.assertRaisesRegex(RuntimeError, 'simulation failed'):
                    runner.run(directory)
            self.check_artifact(directory)
            self.assertFalse((directory / 'result.json').exists())

    def test_failed_matrix_write_clears_a_stale_marker_without_publishing_another(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.prepare(directory)
            (directory / 'values-ready.json').write_text('{"version":1}')
            with patch('factorpool.result_matrix.write_result_matrix', side_effect=OSError('matrix write failed')):
                with self.assertRaisesRegex(OSError, 'matrix write failed'):
                    runner.run(directory)
            self.assertFalse((directory / 'values-ready.json').exists())
            self.assertFalse((directory / 'result.json').exists())
