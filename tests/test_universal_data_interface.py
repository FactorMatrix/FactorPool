"""Comprehensive tests for FactorPool's vendor-agnostic universal data interface.

Covers:
1. FQDB Catalog + Parquet without fqdb SDK installed
2. Standalone single-file Parquet without any Catalog
3. Multi-file Parquet list and Hive-partitioned Parquet directory
4. Custom fields, financial PIT data (explicit semantics required), event, macro, static data
5. Cross-source compute consistency (FQDB Catalog vs. standalone Parquet vs. Hive Parquet)
6. Batched streaming reads (read_batches), DataServiceHandler register/unregister, and factor bridge
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from factorpool.compute import (
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
    GrowthType,
)
from factorpool.data import (
    DataCatalog,
    DataReader,
    ErrorCode,
    FactorPoolComputeError,
    FieldSemantics,
    FqdbLocalCatalogAdapter,
    ParquetDataAdapter,
    ParquetDatasetConfig,
    load_factor_market,
    sdk_is_available,
)
from services.data_service.data_handler import DataServiceHandler
from services.data_service.importers.dataset import iter_dataset_blocks, scan_daily_dataset


class UniversalDataInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        # Shared canonical daily stock bars
        self.bars_df = pd.DataFrame({
            "instrument": ["000001.XSHE"] * 5 + ["600519.XSHG"] * 5,
            "trading_date": [
                "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08",
                "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08",
            ],
            "open": [10.0, 10.5, 11.0, 11.5, 12.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [10.8, 11.2, 11.8, 12.2, 12.8, 102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [9.8, 10.2, 10.8, 11.2, 11.8, 99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [10.5, 11.0, 11.5, 12.0, 12.5, 101.0, 102.0, 103.0, 104.0, 105.0],
            "prev_close": [10.0, 10.5, 11.0, 11.5, 12.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            "volume": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 500.0, 520.0, 540.0, 560.0, 580.0],
            "amount": [10500.0, 12100.0, 13800.0, 15600.0, 17500.0, 50500.0, 53040.0, 55620.0, 58240.0, 60900.0],
        })

        # Shared financial statements (cumulative revenue + point-stock total_assets)
        self.fin_df = pd.DataFrame({
            "instrument": ["000001.XSHE"] * 5,
            "report_period_end": ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"],
            "disclosed_on": ["2023-04-20", "2023-08-20", "2023-10-25", "2024-03-20", "2024-04-20"],
            "revenue": [100.0, 220.0, 360.0, 520.0, 130.0],
            "total_assets": [1000.0, 1050.0, 1100.0, 1200.0, 1250.0],
            "is_comparative": [False, False, False, False, False],
        })

        # 1. Build FQDB Catalog v6 fixture
        self.cat_root = self.root / "fqdb_catalog"
        self.data_root = self.root / "fqdb_data"
        (self.cat_root / "cn/stock/base/1d").mkdir(parents=True)
        (self.cat_root / "cn/stock/finance/1Q").mkdir(parents=True)
        (self.data_root / "cn/stock/base/1d").mkdir(parents=True)
        (self.data_root / "cn/stock/finance/1Q").mkdir(parents=True)

        (self.cat_root / "index.json").write_text(
            json.dumps({"schema_version": 6, "datasets": ["cn/stock/base/1d", "cn/stock/finance/1Q"]}),
            encoding="utf-8",
        )
        self.bars_df.to_parquet(self.data_root / "cn/stock/base/1d/2024-01.parquet", index=False)
        (self.cat_root / "cn/stock/base/1d/schema.json").write_text(
            json.dumps({
                "fields": {
                    col: {"type": "string" if col in ("instrument", "trading_date") else "float64"}
                    for col in self.bars_df.columns
                }
            }),
            encoding="utf-8",
        )
        (self.cat_root / "cn/stock/base/1d/index.json").write_text(
            json.dumps({
                "frequency": "1d",
                "periods": [{
                    "period": "2024-01",
                    "file": "cn/stock/base/1d/2024-01.parquet",
                    "start_date": "2024-01-02",
                    "end_date": "2024-01-08",
                    "rows": len(self.bars_df),
                    "trading_days": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
                }],
            }),
            encoding="utf-8",
        )

        self.fin_df.to_parquet(self.data_root / "cn/stock/finance/1Q/all.parquet", index=False)
        (self.cat_root / "cn/stock/finance/1Q/schema.json").write_text(
            json.dumps({
                "fields": {
                    "instrument": {"type": "string", "group": "basic"},
                    "report_period_end": {"type": "string", "group": "basic"},
                    "disclosed_on": {"type": "string", "group": "basic"},
                    "revenue": {"type": "float64", "group": "income"},
                    "total_assets": {"type": "float64", "group": "balance"},
                    "is_comparative": {"type": "bool", "group": "basic"},
                }
            }),
            encoding="utf-8",
        )
        (self.cat_root / "cn/stock/finance/1Q/index.json").write_text(
            json.dumps({
                "frequency": "1Q",
                "periods": [{
                    "period": "all",
                    "file": "cn/stock/finance/1Q/all.parquet",
                    "start_date": "2023-03-31",
                    "end_date": "2024-04-20",
                    "rows": len(self.fin_df),
                }],
            }),
            encoding="utf-8",
        )

        # 2. Build standalone single-file Parquet
        self.standalone_bars = self.root / "standalone_bars.parquet"
        self.bars_df.to_parquet(self.standalone_bars, index=False)

        self.standalone_fin = self.root / "standalone_fin.parquet"
        self.fin_df.to_parquet(self.standalone_fin, index=False)

        # 3. Build multi-file Parquet list
        self.multi_dir = self.root / "multi_files"
        self.multi_dir.mkdir()
        self.bars_part1 = self.multi_dir / "part1.parquet"
        self.bars_part2 = self.multi_dir / "part2.parquet"
        self.bars_df[self.bars_df["trading_date"] <= "2024-01-04"].to_parquet(self.bars_part1, index=False)
        self.bars_df[self.bars_df["trading_date"] > "2024-01-04"].to_parquet(self.bars_part2, index=False)

        # 4. Build Hive-partitioned Parquet directory
        self.hive_dir = self.root / "hive_bars"
        for d_val, grp in self.bars_df.groupby("trading_date"):
            part_dir = self.hive_dir / f"trading_date={d_val}"
            part_dir.mkdir(parents=True)
            grp.drop(columns=["trading_date"]).to_parquet(part_dir / "data.parquet", index=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_works_without_fqdb_sdk_installed(self) -> None:
        """Reading local FQDB Catalog + Parquet succeeds without fqdb SDK."""
        with mock.patch("factorpool.data.adapters.fqdb.sdk_is_available", return_value=False):
            catalog = DataCatalog(catalog_root=self.cat_root, data_root=self.data_root)
            meta = catalog.get_dataset("cn/stock/base/1d")
            self.assertEqual(meta.source_type, "fqdb_catalog")
            self.assertTrue(meta.available)
            df, _ = DataReader(catalog).read("cn/stock/base/1d", fields=["close"], instruments=["000001.XSHE"])
            self.assertEqual(len(df), 5)

    def test_standalone_parquet_without_any_catalog(self) -> None:
        """Single standalone Parquet file works with zero FQDB catalog configured."""
        catalog = DataCatalog(adapter_mode="parquet")
        meta = catalog.register_parquet(
            "custom/bars/1d",
            self.standalone_bars,
            market="cn",
            asset="stock",
            frequency="1d",
        )
        self.assertEqual(meta.source_type, "parquet")
        self.assertTrue(meta.available)
        self.assertEqual(meta.instrument_column, "instrument")
        self.assertEqual(meta.date_column, "trading_date")
        self.assertEqual(meta.start_date, "2024-01-02")
        self.assertEqual(meta.end_date, "2024-01-08")

        reader = DataReader(catalog)
        df, _ = reader.read(
            "custom/bars/1d",
            fields=["close"],
            instruments=["000001.XSHE"],
            start_date="2024-01-03",
            end_date="2024-01-05",
        )
        self.assertEqual(list(df.columns), ["instrument", "trading_date", "close"])
        self.assertEqual(len(df), 3)

    def test_multi_file_and_hive_partitioned_parquet_with_batches(self) -> None:
        """Multi-file list and Hive-partitioned directory support pruning and batched reads."""
        catalog = DataCatalog(adapter_mode="parquet")
        catalog.register_parquet("multi/bars/1d", [self.bars_part1, self.bars_part2], frequency="1d")
        hive_meta = catalog.register_parquet("hive/bars/1d", self.hive_dir, frequency="1d", partitioning="hive")
        self.assertEqual(hive_meta.date_column, "trading_date")
        self.assertEqual(hive_meta.total_periods, 5)

        reader = DataReader(catalog)
        df_multi, _ = reader.read("multi/bars/1d", fields=["close"], start_date="2024-01-04", end_date="2024-01-08")
        df_hive, _ = reader.read("hive/bars/1d", fields=["close"], start_date="2024-01-04", end_date="2024-01-08")

        df_multi_s = df_multi.sort_values(["instrument", "trading_date"]).reset_index(drop=True)
        df_hive_s = df_hive.sort_values(["instrument", "trading_date"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_multi_s, df_hive_s)

        # Verify read_batches yields exact same total rows in chunks
        chunks = list(reader.read_batches("hive/bars/1d", fields=["close"], batch_size=3))
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(sum(len(c) for c in chunks), 10)

    def test_macro_static_event_and_explicit_financial_semantics(self) -> None:
        """Supports nullable instrument/time columns, events, and explicit financial semantics."""
        catalog = DataCatalog(adapter_mode="parquet")

        # 1. Macro dataset: instrument_column=None, date_column="date"
        macro_path = self.root / "macro_cpi.parquet"
        pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
            "cpi_yoy": [1.5, 1.5, 1.6, 1.6, 1.7],
        }).to_parquet(macro_path, index=False)
        macro_meta = catalog.register_parquet(
            "macro/cpi/1d",
            macro_path,
            market="cn",
            asset="macro",
            frequency="1d",
            instrument_column=None,
            date_column="date",
        )
        self.assertIsNone(macro_meta.instrument_column)
        self.assertFalse(macro_meta.has_instrument)
        self.assertTrue(macro_meta.has_time_axis)

        # 2. Pure static table: instrument_column=None AND time_column=None
        static_ref_path = self.root / "static_sector_map.parquet"
        pd.DataFrame({
            "sector_id": ["FIN", "CONS"],
            "weight_cap": [0.30, 0.25],
        }).to_parquet(static_ref_path, index=False)
        static_meta = catalog.register_parquet(
            "ref/sectors",
            static_ref_path,
            frequency="static",
            instrument_column=None,
            time_column=None,
        )
        self.assertIsNone(static_meta.instrument_column)
        self.assertIsNone(static_meta.time_column)
        self.assertFalse(static_meta.has_instrument)
        self.assertFalse(static_meta.has_time_axis)

        static_res = ComputeEngine(catalog).execute(
            ComputeRequest(fields=(ComputeFieldSpec(dataset="ref/sectors", field="weight_cap"),))
        )
        self.assertEqual(len(static_res.data), 2)

        # 3. Event dataset
        event_path = self.root / "div_events.parquet"
        pd.DataFrame({
            "instrument": ["000001.XSHE"],
            "event_date": ["2024-01-04"],
            "cash_div": [0.5],
        }).to_parquet(event_path, index=False)
        event_meta = catalog.register_parquet("custom/event/div", event_path, frequency="event", is_event=True)
        self.assertTrue(event_meta.is_event)
        ev_df, _ = DataReader(catalog).read("custom/event/div", fields=["cash_div"])
        self.assertEqual(len(ev_df), 1)

        # 4. Cross-align stock bars (trading_date) with macro (date) seamlessly
        catalog.register_parquet("custom/bars/1d", self.standalone_bars, frequency="1d")
        aligned = ComputeEngine(catalog).execute(
            ComputeRequest(
                fields=(
                    ComputeFieldSpec(dataset="custom/bars/1d", field="close"),
                    ComputeFieldSpec(dataset="macro/cpi/1d", field="cpi_yoy"),
                ),
                expressions=(ExpressionSpec(expression="close / cpi_yoy", alias="real_price"),),
                instruments=["000001.XSHE"],
                start_date="2024-01-03",
                end_date="2024-01-05",
            )
        )
        self.assertEqual(len(aligned.data), 3)
        self.assertAlmostEqual(float(aligned.data.iloc[0]["real_price"]), 11.0 / 1.5, places=6)

        # 5. Financial Parquet WITHOUT explicit semantics must NOT guess and must reject TTM
        catalog.register_parquet("custom/fin_unguessed", self.standalone_fin, frequency="1Q", is_financial=True)
        self.assertEqual(
            catalog.get_field("custom/fin_unguessed", "revenue").semantics,
            FieldSemantics.UNKNOWN,
        )
        with self.assertRaises(FactorPoolComputeError) as ctx:
            ComputeEngine(catalog).execute(
                ComputeRequest(
                    fields=(ComputeFieldSpec(dataset="custom/fin_unguessed", field="revenue", basis=FinancialBasis.TTM),),
                    instruments=["000001.XSHE"],
                    as_of_date="2024-04-25",
                )
            )
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_FIELD_SEMANTICS)

        # 6. Financial Parquet WITH explicit semantics computes exact PIT TTM & MRQ
        catalog.register_parquet(
            "custom/fin_explicit",
            self.standalone_fin,
            frequency="1Q",
            is_financial=True,
            field_semantics={
                "revenue": FieldSemantics.CUMULATIVE_FLOW,
                "total_assets": FieldSemantics.POINT_STOCK,
            },
        )
        fin_res = ComputeEngine(catalog).execute(
            ComputeRequest(
                fields=(
                    ComputeFieldSpec(dataset="custom/fin_explicit", field="revenue", basis=FinancialBasis.TTM),
                    ComputeFieldSpec(dataset="custom/fin_explicit", field="total_assets", basis=FinancialBasis.LF),
                ),
                instruments=["000001.XSHE"],
                as_of_date="2024-04-25",
            )
        )
        # TTM = 2024Q1(130) + 2023FY(520) - 2023Q1(100) = 550
        self.assertAlmostEqual(float(fin_res.data.iloc[0]["revenue_ttm_0"]), 550.0, places=6)
        self.assertAlmostEqual(float(fin_res.data.iloc[0]["total_assets_lf_0"]), 1250.0, places=6)

    def test_cross_source_compute_consistency(self) -> None:
        """Identical data from FQDB Catalog, standalone Parquet, and Hive Parquet yields identical compute results."""
        fqdb_catalog = DataCatalog(catalog_root=self.cat_root, data_root=self.data_root)

        parquet_catalog = DataCatalog(adapter_mode="parquet")
        parquet_catalog.register_parquet("cn/stock/base/1d", self.standalone_bars, frequency="1d")
        parquet_catalog.register_parquet(
            "cn/stock/finance/1Q",
            self.standalone_fin,
            frequency="1Q",
            is_financial=True,
            field_semantics={
                "revenue": FieldSemantics.CUMULATIVE_FLOW,
                "total_assets": FieldSemantics.POINT_STOCK,
            },
        )

        hive_catalog = DataCatalog(adapter_mode="parquet")
        hive_catalog.register_parquet("cn/stock/base/1d", self.hive_dir, frequency="1d", partitioning="hive")
        hive_catalog.register_parquet(
            "cn/stock/finance/1Q",
            self.standalone_fin,
            frequency="1Q",
            is_financial=True,
            field_semantics={
                "revenue": FieldSemantics.CUMULATIVE_FLOW,
                "total_assets": FieldSemantics.POINT_STOCK,
            },
        )

        req = ComputeRequest(
            fields=(
                ComputeFieldSpec(dataset="cn/stock/base/1d", field="close"),
                ComputeFieldSpec(dataset="cn/stock/base/1d", field="close", offset=1),
                ComputeFieldSpec(dataset="cn/stock/finance/1Q", field="revenue", basis=FinancialBasis.TTM),
                ComputeFieldSpec(dataset="cn/stock/finance/1Q", field="total_assets", basis=FinancialBasis.LF),
            ),
            expressions=(
                ExpressionSpec(expression="(close - close_1) / close_1", alias="ret_1d"),
                ExpressionSpec(expression="revenue_ttm_0 / total_assets_lf_0", alias="asset_turnover"),
            ),
            instruments=["000001.XSHE"],
            start_date="2024-01-03",
            end_date="2024-01-08",
        )

        res_fqdb = ComputeEngine(fqdb_catalog).execute(req).data.sort_values(["instrument", "trading_date"]).reset_index(drop=True)
        res_pq = ComputeEngine(parquet_catalog).execute(req).data.sort_values(["instrument", "trading_date"]).reset_index(drop=True)
        res_hive = ComputeEngine(hive_catalog).execute(req).data.sort_values(["instrument", "trading_date"]).reset_index(drop=True)

        pd.testing.assert_frame_equal(res_fqdb, res_pq, check_exact=False, rtol=1e-12)
        pd.testing.assert_frame_equal(res_fqdb, res_hive, check_exact=False, rtol=1e-12)

    def test_factor_bridge_and_service_handler_with_custom_parquet(self) -> None:
        """Factor bridge, matrix importer, and DataServiceHandler work uniformly on custom Parquet."""
        payload = load_factor_market(
            {
                "provider": "parquet",
                "dataset": "custom/bars/1d",
                "parquet_path": str(self.standalone_bars),
                "factor_start": "2024-01-04",
                "factor_end": "2024-01-05",
                "universe": ["000001.XSHE"],
            },
            warmup=2,
            future=1,
        )
        self.assertEqual(payload["source_type"], "parquet")
        self.assertEqual(payload["symbols"], ["000001.XSHE"])
        self.assertGreaterEqual(len(payload["frames"]), 4)

        plan = scan_daily_dataset(parquet_path=self.standalone_bars, dataset_id="custom/bars/1d", block_days=2)
        self.assertEqual(plan.source_type, "parquet")
        self.assertEqual(sum(rows for _, rows, _ in iter_dataset_blocks(plan)), 5)

        # DataServiceHandler mixed FQDB + dynamic custom Parquet registration
        handler = DataServiceHandler(catalog_root=self.cat_root, data_root=self.data_root)
        reg = handler.register_dataset({
            "dataset_id": "custom/bars/1d",
            "path": str(self.standalone_bars),
            "frequency": "1d",
            "market": "cn",
            "asset": "stock",
        })
        self.assertTrue(reg["registered"])
        self.assertEqual(reg["dataset"]["source_type"], "parquet")

        summary = handler.get_catalog()
        self.assertEqual(summary["dataset_count"], 3)
        self.assertIn("fqdb_catalog", summary["sources"])
        self.assertIn("parquet", summary["sources"])

        unreg = handler.unregister_dataset({"dataset_id": "custom/bars/1d"})
        self.assertTrue(unreg["removed"])
        self.assertEqual(handler.get_catalog()["dataset_count"], 2)


if __name__ == "__main__":
    unittest.main()
