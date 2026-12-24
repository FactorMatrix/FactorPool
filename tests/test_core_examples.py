"""End-to-end verification of the 3 core standard examples + partial override script."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool.data.catalog import DataCatalog
from factorpool.script import parse_source

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "src" / "examples" / "scripts"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CoreExamplesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cat = DataCatalog(adapter_mode="parquet")

        symbols = [f"00000{i}.XSHE" for i in range(1, 7)]
        rng = np.random.default_rng(42)

        # Build daily Parquet dataset (60 trading days x 6 symbols)
        dates = pd.bdate_range("2023-11-01", periods=60)
        d_rows = []
        last_close = {sym: 10.0 + s_idx for s_idx, sym in enumerate(symbols)}
        for t, dt in enumerate(dates):
            for s_idx, sym in enumerate(symbols):
                close = 10.0 + 0.05 * t + s_idx + float(rng.normal(0, 0.2))
                prev_close = last_close[sym]
                last_close[sym] = close
                d_rows.append({
                    "instrument": sym,
                    "trading_date": dt.strftime("%Y-%m-%d"),
                    "open": close - 0.05,
                    "high": close + 0.1,
                    "low": close - 0.1,
                    "close": close,
                    "prev_close": prev_close,
                    "volume": 10000.0 + float(rng.uniform(0, 2000)),
                })
        d_path = self.root / "cn_1d.parquet"
        pd.DataFrame(d_rows).to_parquet(d_path, index=False)
        self.cat.register_parquet("cn/stock/base/1d", d_path, frequency="1d")

        # Build minute Parquet dataset (3 trading days x 240 mins x 6 symbols)
        m_rows = []
        for d_str in ("2024-01-02", "2024-01-03", "2024-01-04"):
            base_day = pd.Timestamp(d_str)
            day_times = (
                [base_day + pd.Timedelta(hours=9, minutes=30 + m) for m in range(1, 121)]
                + [base_day + pd.Timedelta(hours=13, minutes=m) for m in range(1, 121)]
            )
            for idx, ts in enumerate(day_times):
                for s_idx, sym in enumerate(symbols):
                    close = 15.0 + 0.002 * idx + s_idx + float(rng.normal(0, 0.05))
                    m_rows.append({
                        "instrument": sym,
                        "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "open": close - 0.01,
                        "high": close + 0.02,
                        "low": close - 0.02,
                        "close": close,
                        "volume": 500.0 + float(rng.uniform(0, 100)),
                    })
        m_path = self.root / "cn_1m.parquet"
        pd.DataFrame(m_rows).to_parquet(m_path, index=False)
        self.cat.register_parquet("cn/stock/base/1m", m_path, frequency="1m", date_column="datetime")

    def test_all_example_scripts_parse_cleanly_via_ast(self):
        scripts = sorted(EXAMPLES_DIR.glob("*.py"))
        self.assertEqual(
            [p.name for p in scripts],
            ["daily_factor.py", "minute_factor.py", "partial_override_factor.py", "timed_minute_factor.py"],
        )
        for p in scripts:
            with self.subTest(script=p.name):
                parsed = parse_source(p.read_text(encoding="utf-8"))
                self.assertEqual(set(parsed["effective_config"].keys()), {"settings", "data", "factor"})

    def test_example_1_daily_factor_runs_end_to_end(self):
        mod = _load_module(EXAMPLES_DIR / "daily_factor.py")
        cfg = {
            **mod.config,
            "settings": {**mod.config["settings"], "start_date": "2024-01-02", "end_date": "2024-01-23"},
        }
        res = mod.DailyReversalVolumeFactor.run(cfg, catalog=self.cat)
        self.assertEqual(res["metadata"]["frequency"], "1d")
        self.assertGreater(res["metadata"]["publication_count"], 10)
        self.assertIn("sharpe", res["summary"])
        self.assertIn("fitness", res["summary"])

    def test_example_2_minute_factor_runs_end_to_end(self):
        mod = _load_module(EXAMPLES_DIR / "minute_factor.py")
        cfg = {
            **mod.config,
            "settings": {**mod.config["settings"], "start_date": "2024-01-02", "end_date": "2024-01-04"},
        }
        res = mod.MinuteFiveMinReversalFactor.run(cfg, catalog=self.cat)
        self.assertEqual(res["metadata"]["frequency"], "1m")
        self.assertEqual(res["metadata"]["consolidator_count"], 1)
        # 3 days x 48 5m bars = 144 5m bars; period=12 -> 133 publications
        self.assertEqual(res["metadata"]["publication_count"], 133)

    def test_example_3_timed_minute_factor_runs_end_to_end(self):
        mod = _load_module(EXAMPLES_DIR / "timed_minute_factor.py")
        cfg = {
            **mod.config,
            "settings": {**mod.config["settings"], "start_date": "2024-01-02", "end_date": "2024-01-04"},
        }
        res = mod.MorningSessionMinuteFactor.run(cfg, catalog=self.cat)
        self.assertEqual(res["metadata"]["frequency"], "1m")
        self.assertEqual(res["metadata"]["consolidator_count"], 1)
        # Day 1: bars 6..12 (7 pubs); Day 2: bars 1..12 (12 pubs); Day 3: bars 1..12 (12 pubs) => 31 pubs!
        self.assertEqual(res["metadata"]["publication_count"], 31)

    def test_partial_override_merges_with_workspace_settings(self):
        mod = _load_module(EXAMPLES_DIR / "partial_override_factor.py")
        workspace = {
            "settings": {
                "start_date": "2024-01-02",
                "end_date": "2024-01-23",
                "delay": 2,
                "decay": 0,
            }
        }
        res = mod.PartialOverrideMomentumFactor.run(mod.config, workspace_config=workspace, catalog=self.cat)
        eff = res["metadata"]["effective_config"]
        self.assertEqual(eff["settings"]["delay"], 2)  # from workspace
        self.assertEqual(eff["settings"]["decay"], 3)  # overridden by python config
        self.assertEqual(eff["factor"]["period"], 10)
        self.assertEqual(res["metadata"]["config_sources"]["settings"]["delay"], "workspace")
        self.assertEqual(res["metadata"]["config_sources"]["settings"]["decay"], "python")


if __name__ == "__main__":
    unittest.main()
