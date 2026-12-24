"""Tests for the public PythonIndicator operator frontend validation and runtime contract."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from factorpool import PythonIndicator, compute_factor_on_panel
from factorpool.data.factor_bridge import FactorPanel
from factorpool.operator_frontend import DOMAINS, FRONTEND_VERSION, validate_source_frontend
from factorpool.runner import load_factor


class OperatorFrontendTests(unittest.TestCase):
    def test_frontend_version_and_domains_present(self):
        self.assertTrue(FRONTEND_VERSION)
        self.assertIn("ts", DOMAINS)
        self.assertIn("cs", DOMAINS)

    def test_valid_indicator_source_passes_frontend_validation_and_runs_native(self):
        source = '''
from factorpool import PythonIndicator

class ValidFactor(PythonIndicator):
    def __init__(self, period=3):
        super().__init__()
        self.period = int(period)
        self.warm_up_period = self.period

    def update(self, input):
        mean_v = self.ts.mean(input.close, self.period)
        self.value = self.cs.rank_unit(self.subtract(input.close, mean_v))
        return self.is_ready
'''
        validate_source_frontend(source)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "valid_factor.py"
            p.write_text(source, encoding="utf-8")
            factory = load_factor(p, "ValidFactor", {"period": 3})
            ind = factory()
            dates = [f"2024-01-0{i}" for i in range(2, 8)]
            ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
            close = np.array(
                [[10.0, 20.0, 30.0],
                 [11.0, 19.0, 31.0],
                 [12.0, 18.0, 32.0],
                 [13.0, 17.0, 33.0],
                 [14.0, 16.0, 34.0],
                 [15.0, 15.0, 35.0]],
                dtype=np.float64,
            )
            panel = FactorPanel(
                timestamps=ts,
                dates=dates,
                symbols=["A", "B", "C"],
                fields={"close": close},
                valid_mask=np.ones_like(close, dtype=bool),
                signal_mask=np.ones(len(dates), dtype=bool),
                frequency="1d",
                start_date=dates[0],
                end_date=dates[-1],
                snapshot_id="frontend-test",
                datasets_used=["synthetic"],
                source_type="synthetic",
            )
            res = compute_factor_on_panel(ind, panel)
            self.assertEqual(res.publication_count, 4)
            self.assertGreater(res.native_stats["total_native_calls"], 0)
            self.assertTrue(np.all(np.isfinite(res.values[2:])))

    def test_private_operator_access_rejected(self):
        bad_source = '''
from factorpool import PythonIndicator

class BadFactor(PythonIndicator):
    def update(self, input):
        self.value = self.ts._internal_secret(input.close, 3)
        return self.is_ready
'''
        with self.assertRaises(ValueError):
            validate_source_frontend(bad_source)


if __name__ == "__main__":
    unittest.main()
