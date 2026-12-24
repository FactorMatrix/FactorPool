"""Tests for upgraded universal data/factor_bridge.py (multi-dataset, multi-freq, PIT, warmup, chunking)."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from factorpool.data.catalog import DataCatalog
from factorpool.data.factor_bridge import iter_factor_panel_chunks, load_factor_panel


class FactorBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cat = DataCatalog(adapter_mode="parquet")

        # 1. Daily OHLCV dataset (10 trading days, 2 symbols)
        dates = pd.bdate_range("2024-01-02", periods=10)
        daily_rows = []
        for i, dt in enumerate(dates):
            for s_idx, sym in enumerate(("000001.XSHE", "600000.XSHG")):
                base = 10.0 + i + s_idx * 5.0
                daily_rows.append({
                    "instrument": sym,
                    "trading_date": dt.strftime("%Y-%m-%d"),
                    "open": base,
                    "high": base + 0.5,
                    "low": base - 0.5,
                    "close": base + 0.2,
                    "volume": 1000.0 * (i + 1),
                    "amount": (base + 0.2) * 1000.0 * (i + 1),
                })
        daily_path = self.root / "daily.parquet"
        pd.DataFrame(daily_rows).to_parquet(daily_path, index=False)
        self.cat.register_parquet("cn/stock/base/1d", daily_path, frequency="1d")

        # 2. Minute OHLCV dataset (3 days x 10 bars/day, 2 symbols)
        min_rows = []
        for day_str in ("2024-01-08", "2024-01-09", "2024-01-10"):
            for m in range(10):
                ts = f"{day_str} 09:{31 + m:02d}:00"
                for s_idx, sym in enumerate(("000001.XSHE", "600000.XSHG")):
                    px = 20.0 + m * 0.1 + s_idx * 3.0
                    min_rows.append({
                        "instrument": sym,
                        "datetime": ts,
                        "open": px,
                        "high": px + 0.05,
                        "low": px - 0.05,
                        "close": px + 0.02,
                        "volume": 100.0 + m,
                    })
        min_path = self.root / "minute.parquet"
        pd.DataFrame(min_rows).to_parquet(min_path, index=False)
        self.cat.register_parquet("cn/stock/base/1m", min_path, frequency="1m", date_column="datetime")

        # 3. PIT financial dataset (disclosed on 2024-01-08 -> NOT visible on 2024-01-05!)
        fin_rows = [
            {
                "instrument": "000001.XSHE",
                "report_period_end": "2023-09-30",
                "disclosed_on": "2023-10-25",
                "net_profit": 100.0,
            },
            {
                "instrument": "000001.XSHE",
                "report_period_end": "2023-12-31",
                "disclosed_on": "2024-01-08",
                "net_profit": 180.0,
            },
            {
                "instrument": "600000.XSHG",
                "report_period_end": "2023-09-30",
                "disclosed_on": "2023-10-28",
                "net_profit": 250.0,
            },
        ]
        fin_path = self.root / "financial_pit.parquet"
        pd.DataFrame(fin_rows).to_parquet(fin_path, index=False)
        self.cat.register_parquet(
            "cn/stock/financial/pit",
            fin_path,
            frequency="1d",
            date_column="disclosed_on",
            disclosed_column="disclosed_on",
            report_period_column="report_period_end",
        )

        # 4. Macro dataset (no instrument column)
        macro_rows = [
            {"trading_date": "2024-01-02", "shibor": 2.1},
            {"trading_date": "2024-01-08", "shibor": 2.4},
        ]
        macro_path = self.root / "macro.parquet"
        pd.DataFrame(macro_rows).to_parquet(macro_path, index=False)
        self.cat.register_parquet("cn/macro/rates", macro_path, frequency="1d", instrument_column=None)

    def test_daily_multi_dataset_pit_macro_and_auto_warmup(self):
        settings = {
            "frequency": "1d",
            "start_date": "2024-01-05",
            "end_date": "2024-01-10",
            "universe": "ALL_A",
        }
        data = {
            "fields": {
                "close": "cn/stock/base/1d/close",
                "vol": "cn/stock/base/1d/volume",
                "profit": "cn/stock/financial/pit/net_profit",
                "rate": "cn/macro/rates/shibor",
            }
        }
        panel = load_factor_panel(settings, data, warmup_bars=3, catalog=self.cat)
        self.assertEqual(panel.symbols, ["000001.XSHE", "600000.XSHG"])
        # Warmup automatically pulled dates before 2024-01-05
        self.assertLess(panel.dates[0], "2024-01-05")
        self.assertEqual(panel.dates[-1], "2024-01-10")
        self.assertTrue(panel.signal_mask.sum() >= 4)

        idx_05 = panel.dates.index("2024-01-05")
        idx_08 = panel.dates.index("2024-01-08")
        # Strict PIT: on 2024-01-05, 000001.XSHE sees 100.0 (not 180.0 disclosed 2024-01-08!)
        self.assertAlmostEqual(panel.fields["profit"][idx_05, 0], 100.0)
        self.assertAlmostEqual(panel.fields["profit"][idx_08, 0], 180.0)
        # Macro broadcasts across both symbols
        self.assertAlmostEqual(panel.fields["rate"][idx_05, 0], 2.1)
        self.assertAlmostEqual(panel.fields["rate"][idx_05, 1], 2.1)
        self.assertAlmostEqual(panel.fields["rate"][idx_08, 1], 2.4)

    def test_minute_dataset_with_cross_frequency_daily_no_lookahead(self):
        settings = {
            "frequency": "1m",
            "start_date": "2024-01-09",
            "end_date": "2024-01-10",
            "universe": ["000001.XSHE", "600000.XSHG"],
        }
        data = {
            "fields": {
                "close": "cn/stock/base/1m/close",
                "volume": "cn/stock/base/1m/volume",
                "daily_close": "cn/stock/base/1d/close",
            }
        }
        panel = load_factor_panel(settings, data, warmup_bars=5, catalog=self.cat)
        self.assertEqual(panel.frequency, "1m")
        self.assertGreaterEqual(panel.n_times, 20)
        # Morning 09:31 bar on 2024-01-09 must see 2024-01-08 daily_close (14.2), NOT 2024-01-09 (15.2)!
        idx_09 = next(i for i, d in enumerate(panel.dates) if d == "2024-01-09")
        self.assertAlmostEqual(panel.fields["daily_close"][idx_09, 0], 14.2)

    def test_chunked_loading_and_invalid_field_error(self):
        settings = {
            "frequency": "1m",
            "start_date": "2024-01-08",
            "end_date": "2024-01-10",
            "universe": "ALL_A",
        }
        data = {"fields": {"close": "cn/stock/base/1m/close"}}
        chunks = list(iter_factor_panel_chunks(settings, data, chunk_days=1, catalog=self.cat))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(sum(int(c.signal_mask.sum()) for c in chunks), 30)

        with self.assertRaisesRegex(ValueError, "nonexistent"):
            load_factor_panel(
                settings,
                {"fields": {"close": "cn/stock/base/1m/nonexistent"}},
                catalog=self.cat,
            )


if __name__ == "__main__":
    unittest.main()
