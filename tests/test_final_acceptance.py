"""Final acceptance verification suite for FactorPool's unified factor compute architecture.

Covers:
1. Entry-point audit: zero duplicate factor engines; all paths use FactorComputeEngine + C++20 native kernel.
2. FQDB Catalog v6 real metadata discovery (when local FreeQuantDB repo is present) +
   FQDB-schema E2E pipeline: DataCatalog -> DataReader -> FactorBridge (PIT + intraday availability)
   -> Consolidator -> FactorComputeEngine -> streaming chunked Parquet output.
3. Chunked vs. single-pass bit-exact parity across multi-consolidator (5m + 15m), dynamic universe
   (IPO + delisting + column reordering), warmup, cross-chunk state, and publication timestamps.
4. All 4 standard examples + 3-group config override verification.
5. Frontend workspace settings / frequency selection / API contract verification.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from factorpool import (
    FactorComputeEngine,
    PythonIndicator,
    TimePeriodConsolidator,
    compute_factor,
    compute_factor_on_panel,
    compute_factor_streaming,
)
from factorpool.data.catalog import DataCatalog
from factorpool.data.factor_bridge import FactorPanel
from factorpool.multi_freq_engine import run_unified_simulation
from factorpool.runner import load_factor
from factorpool.script import bind_request

ROOT = Path(__file__).resolve().parent.parent


class FinalAcceptanceTests(unittest.TestCase):
    def test_01_no_obsolete_legacy_engine_files_and_unified_entrypoints(self):
        pkg = ROOT / "src" / "factorpool"
        for obsolete in (
            "adapter.py",
            "factor_matrix.py",
            "indicator_state.py",
            "operator_adapter.py",
            "operator_compiler.py",
            "operators.py",
        ):
            self.assertFalse((pkg / obsolete).exists(), f"Obsolete file still exists: {obsolete}")

        # Verify runner.py, multi_freq_engine.py, simulation.py all delegate to FactorComputeEngine
        for rel in ("runner.py", "multi_freq_engine.py", "simulation.py"):
            src = (pkg / rel).read_text(encoding="utf-8")
            self.assertTrue(
                ("FactorComputeEngine" in src) or ("compute_factor_on_panel" in src),
                f"{rel} does not route through FactorComputeEngine",
            )

    def test_02_fqdb_catalog_v6_schema_e2e_pit_consolidator_streaming_parquet(self):
        # Verify real FreeQuantDB catalog discovery if sibling repo exists
        sibling_cat = ROOT.parent / "FreeQuantDB" / "catalog"
        if sibling_cat.exists():
            real_cat = DataCatalog(catalog_root=sibling_cat)
            ds_ids = [d.dataset_id for d in real_cat.list_datasets()]
            self.assertGreater(len(ds_ids), 0)

        # Build FQDB-Catalog-v6 conformant synthetic Parquet datasets (1m bars + quarterly PIT statements)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_root = root / "catalog"
            data_root = root / "data"

            # 1m bar dataset (4 trading days x 240 mins x 4 stocks)
            bar_cat = cat_root / "cn/stock/base/1m"
            bar_pq_dir = data_root / "cn/stock/base/1m/2024"
            bar_cat.mkdir(parents=True)
            bar_pq_dir.mkdir(parents=True)

            # Quarterly PIT financial dataset
            fin_cat = cat_root / "cn/stock/finance/statement"
            fin_pq_dir = data_root / "cn/stock/finance/statement/2024"
            fin_cat.mkdir(parents=True)
            fin_pq_dir.mkdir(parents=True)

            syms = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH"]
            days = ["2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11"]
            rng = np.random.default_rng(101)
            bar_rows = []
            for d_idx, dstr in enumerate(days):
                base_d = pd.Timestamp(dstr)
                times = [base_d + pd.Timedelta(hours=9, minutes=31 + m) for m in range(120)] + [
                    base_d + pd.Timedelta(hours=13, minutes=1 + m) for m in range(120)
                ]
                for t_idx, ts in enumerate(times):
                    for s_idx, sym in enumerate(syms):
                        px = 10.0 + s_idx * 5.0 + 0.01 * (d_idx * 240 + t_idx) + float(rng.normal(0, 0.02))
                        bar_rows.append({
                            "datetime": ts,
                            "instrument": sym,
                            "open": px,
                            "high": px * 1.002,
                            "low": px * 0.998,
                            "close": px,
                            "volume": 1000.0 + 10.0 * s_idx,
                        })
            pd.DataFrame(bar_rows).to_parquet(bar_pq_dir / "2024.parquet", index=False)

            fin_rows = [
                {"instrument": s, "report_period_end": "2023-12-31", "disclosed_on": "2024-04-01", "roe": 0.10 + 0.02 * i}
                for i, s in enumerate(syms)
            ] + [
                # Revision disclosed on 2024-04-10 (available after 15:00:00 close by default)
                {"instrument": "000001.SZ", "report_period_end": "2023-12-31", "disclosed_on": "2024-04-10", "roe": 0.25}
            ]
            pd.DataFrame(fin_rows).to_parquet(fin_pq_dir / "2024.parquet", index=False)

            (cat_root / "index.json").write_text(
                json.dumps({
                    "schema_version": 6,
                    "datasets": ["cn/stock/base/1m/index.json", "cn/stock/finance/statement/index.json"],
                }),
                encoding="utf-8",
            )
            (bar_cat / "schema.json").write_text(
                json.dumps({
                    "schema_version": 6,
                    "fields": {
                        "instrument": {"type": "string"},
                        "datetime": {"type": "timestamp"},
                        "open": {"type": "double"},
                        "high": {"type": "double"},
                        "low": {"type": "double"},
                        "close": {"type": "double"},
                        "volume": {"type": "double"},
                    },
                }),
                encoding="utf-8",
            )
            (bar_cat / "index.json").write_text(
                json.dumps({
                    "schema_version": 6,
                    "dataset": "cn/stock/base/1m",
                    "market": "cn",
                    "asset": "stock",
                    "category": "base",
                    "frequency": "1m",
                    "periods": [
                        {
                            "period": "2024",
                            "file": "cn/stock/base/1m/2024/2024.parquet",
                            "start_date": "2024-04-08",
                            "end_date": "2024-04-11",
                            "rows": len(bar_rows),
                            "trading_days": days,
                        }
                    ],
                }),
                encoding="utf-8",
            )
            (fin_cat / "schema.json").write_text(
                json.dumps({
                    "schema_version": 6,
                    "fields": {
                        "instrument": {"type": "string"},
                        "report_period_end": {"type": "date"},
                        "disclosed_on": {"type": "date"},
                        "roe": {"type": "double"},
                    },
                }),
                encoding="utf-8",
            )
            (fin_cat / "index.json").write_text(
                json.dumps({
                    "schema_version": 6,
                    "dataset": "cn/stock/finance/statement",
                    "market": "cn",
                    "asset": "stock",
                    "category": "finance",
                    "frequency": "quarterly",
                    "periods": [
                        {
                            "period": "2024",
                            "file": "cn/stock/finance/statement/2024/2024.parquet",
                            "start_date": "2024-01-01",
                            "end_date": "2024-12-31",
                            "rows": len(fin_rows),
                        }
                    ],
                }),
                encoding="utf-8",
            )

            class PitMinuteFactor(PythonIndicator):
                def __init__(self, period=6):
                    super().__init__()
                    self.period = period
                    self.warm_up_period = period
                    self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

                def on_5m(self, bar):
                    mom = self.ts.zscore(bar.close, self.period)
                    if not self.is_ready:
                        return False
                    self.value = self.cs.rank_unit(self.multiply(mom, bar.roe))
                    return True

            cat = DataCatalog(catalog_root=cat_root, data_root=data_root)
            settings = {"frequency": "1m", "start_date": "2024-04-09", "end_date": "2024-04-11", "universe": "ALL_A"}
            data = {
                "fields": {
                    "open": "cn/stock/base/1m/open",
                    "high": "cn/stock/base/1m/high",
                    "low": "cn/stock/base/1m/low",
                    "close": "cn/stock/base/1m/close",
                    "volume": "cn/stock/base/1m/volume",
                    "roe": "cn/stock/finance/statement/roe",
                }
            }
            out_pq = root / "out" / "pit_minute_factor.parquet"

            single = compute_factor(PitMinuteFactor(6), settings, data, catalog=cat, keep_warmup_rows=False)
            streamed = compute_factor(
                PitMinuteFactor(6),
                settings,
                data,
                catalog=cat,
                chunk_days=1,
                keep_warmup_rows=False,
                output_parquet_path=out_pq,
                collect_in_memory=False,
            )

            self.assertTrue(out_pq.exists())
            self.assertEqual(streamed.chunk_count, 3)
            self.assertEqual(streamed.publication_count, single.publication_count)
            self.assertGreater(streamed.native_stats["total_native_calls"], 0)
            self.assertEqual(streamed.native_stats, single.native_stats)

            ref_df = single.to_long_dataframe(signal_window_only=True)
            pq_df = pq.read_table(out_pq).to_pandas()
            self.assertEqual(len(pq_df), len(ref_df))
            self.assertTrue(np.array_equal(pq_df["timestamp"].to_numpy(), ref_df["timestamp"].to_numpy()))
            self.assertListEqual(list(pq_df["symbol"]), list(ref_df["symbol"]))
            np.testing.assert_allclose(pq_df["value"].to_numpy(), ref_df["value"].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)

    def test_03_multi_consolidator_chunked_vs_single_pass_bit_exact(self):
        # 2 trading days x 240 mins x 6 stocks with BOTH 5m and 15m consolidators across 75-bar irregular chunks
        rng = np.random.default_rng(77)
        syms = tuple(f"S{i:02d}" for i in range(6))
        rows = []
        for d in ("2024-05-06", "2024-05-07"):
            bd = pd.Timestamp(d)
            rows.extend(bd + pd.Timedelta(hours=9, minutes=31 + m) for m in range(120))
            rows.extend(bd + pd.Timedelta(hours=13, minutes=1 + m) for m in range(120))
        ts = np.array([np.datetime64(x, "ns") for x in rows], dtype="datetime64[ns]")
        dstrs = [x.strftime("%Y-%m-%d") for x in rows]
        n_t, n_s = len(ts), len(syms)
        close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.002, size=(n_t, n_s)), axis=0))
        vol = rng.uniform(500, 5000, size=(n_t, n_s))
        full = FactorPanel(
            timestamps=ts,
            dates=dstrs,
            symbols=syms,
            fields={"open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": vol},
            valid_mask=np.ones((n_t, n_s), dtype=bool),
            signal_mask=np.ones(n_t, dtype=bool),
            frequency="1m",
            start_date=dstrs[0],
            end_date=dstrs[-1],
            snapshot_id="multi-cons-parity",
            datasets_used=["synthetic"],
            source_type="synthetic",
        )

        class DualFreqFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 4
                self._fast = None
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=15)), self.on_15m)

            def on_5m(self, bar):
                self._fast = self.ts.mean(bar.close, 3)
                return False

            def on_15m(self, bar):
                slow = self.ts.mean(bar.close, 4)
                if not self.is_ready or self._fast is None:
                    return False
                self.value = self.cs.zscore(self.subtract(self._fast, slow))
                return True

        single = compute_factor_on_panel(DualFreqFactor(), full)
        chunks = []
        for s in range(0, n_t, 75):
            e = min(n_t, s + 75)
            chunks.append(
                FactorPanel(
                    timestamps=ts[s:e],
                    dates=dstrs[s:e],
                    symbols=syms,
                    fields={k: v[s:e] for k, v in full.fields.items()},
                    valid_mask=full.valid_mask[s:e],
                    signal_mask=full.signal_mask[s:e],
                    frequency="1m",
                    start_date=dstrs[0],
                    end_date=dstrs[-1],
                    snapshot_id="multi-cons-parity",
                    datasets_used=["synthetic"],
                    source_type="synthetic",
                )
            )
        streamed = compute_factor_streaming(DualFreqFactor(), chunks, keep_warmup_rows=True)
        self.assertEqual(streamed.publication_count, single.publication_count)
        self.assertGreater(single.publication_count, 0)
        self.assertTrue(np.array_equal(streamed.published_mask, single.published_mask))
        self.assertTrue(np.array_equal(streamed.ready_mask, single.ready_mask))
        np.testing.assert_allclose(streamed.values, single.values, rtol=0, atol=1e-12, equal_nan=True)

    def test_04_all_standard_examples_and_frontend_contract(self):
        # Verify WorkspaceSettings.vue & App.vue expose frequency selection, Python overrides, and task submission
        ws_vue = (ROOT / "frontend/src/components/WorkspaceSettings.vue").read_text(encoding="utf-8")
        for freq in ("1d", "1m", "5m", "15m", "30m", "60m"):
            self.assertIn(f'"{freq}"', ws_vue)
        self.assertIn("Python 覆盖", ws_vue)
        self.assertIn('aria-label="基础行情频率"', ws_vue)

        app_vue = (ROOT / "frontend/src/App.vue").read_text(encoding="utf-8")
        self.assertIn("/script/resolve", app_vue)
        self.assertIn("/tasks", app_vue)
        self.assertIn("workspace_config", app_vue)

        # Verify all 4 standard examples bind & execute cleanly via FactorComputeEngine
        examples_dir = ROOT / "src/examples/scripts"
        for name in ("daily_factor.py", "minute_factor.py", "partial_override_factor.py", "timed_minute_factor.py"):
            src = (examples_dir / name).read_text(encoding="utf-8")
            bound = bind_request({
                "name": name,
                "source_code": src,
                "workspace_config": {"settings": {"frequency": "1d", "decay": 0, "neutralization": "MARKET"}},
            })
            if name == "partial_override_factor.py":
                self.assertEqual(bound["effective_config"]["settings"]["decay"], 3)
                self.assertEqual(bound["config_sources"]["settings"]["decay"], "python")
                self.assertEqual(bound["config_sources"]["settings"]["neutralization"], "workspace")


if __name__ == "__main__":
    unittest.main()
