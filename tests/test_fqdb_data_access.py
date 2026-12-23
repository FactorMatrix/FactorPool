"""Stage 1 tests: FQDB Catalog v6 discovery, availability, Parquet projection, PIT & alignment."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from factorpool.fqdb import (
    ErrorCode,
    FQDBCatalog,
    FQDBDataAccess,
    FactorPoolComputeError,
    FieldSemantics,
)


def _create_synthetic_fqdb(root: Path) -> None:
    cat = root / "catalog"
    data = root / "data"

    # 1. cn/stock/base/1d (daily price + missing package + declared empty period)
    (cat / "cn/stock/base/1d/2024").mkdir(parents=True)
    (cat / "cn/stock/base/1d/2025").mkdir(parents=True)
    (data / "cn/stock/base/1d/2024").mkdir(parents=True)
    # Deliberately do NOT create 2025.parquet to test DATA_NOT_AVAILABLE

    # 2. cn/stock/info/event (duplicate keys on same instrument+date)
    (cat / "cn/stock/info/event/2024").mkdir(parents=True)
    (data / "cn/stock/info/event/2024").mkdir(parents=True)

    # 3. macro/cn/cpi/1M (instrument-less monthly time series)
    (cat / "macro/cn/cpi/1M/2024").mkdir(parents=True)
    (data / "macro/cn/cpi/1M/2024").mkdir(parents=True)

    # 4. ref/cn/industry/static (timeless static snapshot)
    (cat / "ref/cn/industry/static").mkdir(parents=True)
    (data / "ref/cn/industry/static").mkdir(parents=True)

    (cat / "labels.json").write_text(
        json.dumps({"market": {"cn": "中国"}, "asset": {"stock": "股票"}, "data_type": {"base": "行情"}}),
        encoding="utf-8",
    )
    (cat / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "datasets": [
                "cn/stock/base/1d/index.json",
                "cn/stock/info/event/index.json",
                "macro/cn/cpi/1M/index.json",
                "ref/cn/industry/static/index.json",
            ],
            "packages": [
                "cn/stock/base/1d/2024/2024.parquet.json",
                "cn/stock/base/1d/2025/2025.parquet.json",
                "cn/stock/info/event/2024/2024.parquet.json",
                "macro/cn/cpi/1M/2024/2024.parquet.json",
                "ref/cn/industry/static/snapshot.parquet.json",
            ],
        }),
        encoding="utf-8",
    )

    # Stock 1d metadata & 2024 parquet
    (cat / "cn/stock/base/1d/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "cn/stock/base",
            "fields": ["instrument", "trading_date", "close", "volume"],
            "instrument_column": "instrument",
            "time_column": "trading_date",
            "provided_range": {"start_date": "2024-01-01", "end_date": "2025-12-31"},
            "period_states": {"20240101": 0},
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/base/1d/schema.json").write_text(
        json.dumps({
            "schema_version": 1,
            "fields": {
                "instrument": {"type": "string", "description": "标的代码"},
                "trading_date": {"type": "date32", "description": "交易日期"},
                "close": {"type": "float64", "description": "收盘价", "unit": "元"},
                "volume": {"type": "float64", "description": "成交量", "unit": "股"},
            },
        }),
        encoding="utf-8",
    )
    df_1d = pd.DataFrame([
        {"instrument": "000001.SZ", "trading_date": date(2024, 1, 2), "close": 10.0, "volume": 1000.0},
        {"instrument": "000001.SZ", "trading_date": date(2024, 1, 3), "close": 11.0, "volume": 1200.0},
        {"instrument": "000002.SZ", "trading_date": date(2024, 1, 2), "close": 20.0, "volume": 2000.0},
    ])
    df_1d.to_parquet(data / "cn/stock/base/1d/2024/2024.parquet", index=False)
    (cat / "cn/stock/base/1d/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(df_1d)}),
        encoding="utf-8",
    )
    (cat / "cn/stock/base/1d/2025/2025.parquet.json").write_text(
        json.dumps({"start_date": "2025-01-01", "end_date": "2025-12-31", "rows": 500}),
        encoding="utf-8",
    )

    # Event table with duplicate keys
    (cat / "cn/stock/info/event/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "证券信息",
            "fields": ["instrument", "date", "events"],
            "instrument_column": "instrument",
            "time_column": "date",
            "kind": "event",
            "provided_range": {"start_date": "2024-01-01", "end_date": "2024-12-31"},
            "period_states": {},
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/info/event/schema.json").write_text(
        json.dumps({
            "schema_version": 1,
            "fields": {
                "instrument": {"type": "string"},
                "date": {"type": "date32"},
                "events": {"type": "string", "logical_type": "json"},
            },
        }),
        encoding="utf-8",
    )
    df_ev = pd.DataFrame([
        {"instrument": "000001.SZ", "date": date(2024, 1, 2), "events": '{"is_st": true}'},
        {"instrument": "000001.SZ", "date": date(2024, 1, 2), "events": '{"is_suspended": false}'},
    ])
    df_ev.to_parquet(data / "cn/stock/info/event/2024/2024.parquet", index=False)
    (cat / "cn/stock/info/event/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(df_ev)}),
        encoding="utf-8",
    )

    # Instrument-less monthly macro series
    (cat / "macro/cn/cpi/1M/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "中国 CPI 月度",
            "fields": ["month", "cpi"],
            "instrument_column": None,
            "time_column": "month",
            "provided_range": {"start_date": "2024-01-01", "end_date": "2024-12-31"},
            "period_states": {},
        }),
        encoding="utf-8",
    )
    (cat / "macro/cn/cpi/1M/schema.json").write_text(
        json.dumps({
            "schema_version": 1,
            "fields": {
                "month": {"type": "date32"},
                "cpi": {"type": "float64"},
            },
        }),
        encoding="utf-8",
    )
    df_cpi = pd.DataFrame([
        {"month": date(2024, 1, 31), "cpi": 100.0},
        {"month": date(2024, 2, 29), "cpi": 102.0},
        {"month": date(2024, 3, 31), "cpi": 105.0},
    ])
    df_cpi.to_parquet(data / "macro/cn/cpi/1M/2024/2024.parquet", index=False)
    (cat / "macro/cn/cpi/1M/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(df_cpi)}),
        encoding="utf-8",
    )

    # Timeless static snapshot without schema.json (tests optional schema fallback)
    (cat / "ref/cn/industry/static/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "行业静态快照",
            "fields": ["instrument", "industry"],
            "instrument_column": "instrument",
            "time_column": None,
            "period_states": {},
        }),
        encoding="utf-8",
    )
    df_static = pd.DataFrame([
        {"instrument": "000001.SZ", "industry": "银行"},
        {"instrument": "000002.SZ", "industry": "地产"},
    ])
    df_static.to_parquet(data / "ref/cn/industry/static/snapshot.parquet", index=False)
    (cat / "ref/cn/industry/static/snapshot.parquet.json").write_text(
        json.dumps({"rows": len(df_static)}),
        encoding="utf-8",
    )


class TestFQDBDataAccess(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _create_synthetic_fqdb(self.root)
        self.catalog = FQDBCatalog(self.root)
        self.access = FQDBDataAccess(self.catalog)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auto_discovers_all_datasets_including_macro_and_static(self) -> None:
        ds_ids = [d["dataset_id"] for d in self.access.list_datasets()]
        self.assertEqual(
            ds_ids,
            [
                "cn/stock/base/1d",
                "cn/stock/info/event",
                "macro/cn/cpi/1M",
                "ref/cn/industry/static",
            ],
        )

    def test_projection_and_filtering_on_daily_data(self) -> None:
        df, cov = self.access.query_raw(
            "cn/stock/base/1d",
            fields=["close"],
            instruments=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        self.assertEqual(list(df.columns), ["instrument", "trading_date", "close"])
        self.assertEqual(len(df), 2)
        self.assertEqual(cov.row_count, 2)

    def test_distinguishes_declared_empty_period_vs_missing_local_package(self) -> None:
        # 20240101 is declared empty in period_states, 2024.parquet exists locally -> complete
        rep_2024 = self.access.check_availability("cn/stock/base/1d", "2024-01-01", "2024-12-31")
        self.assertTrue(rep_2024.is_complete)
        self.assertIn("20240101", rep_2024.declared_empty_periods)

        # 2025.parquet is declared non-empty in Catalog but missing locally -> DATA_NOT_AVAILABLE
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.access.query_raw("cn/stock/base/1d", start_date="2025-01-01", end_date="2025-12-31")
        self.assertEqual(ctx.exception.code, ErrorCode.DATA_NOT_AVAILABLE)
        self.assertIn("cn/stock/base/1d/2025/2025.parquet", ctx.exception.details["missing_packages"])

    def test_corrupted_parquet_raises_data_read_error(self) -> None:
        bad_file = self.root / "data/cn/stock/base/1d/2024/2024.parquet"
        bad_file.write_bytes(b"not-a-valid-parquet")
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.access.query_raw("cn/stock/base/1d", start_date="2024-01-01", end_date="2024-12-31")
        self.assertEqual(ctx.exception.code, ErrorCode.DATA_READ_ERROR)

    def test_instrumentless_macro_and_timeless_static_datasets(self) -> None:
        df_macro, _ = self.access.query_raw("macro/cn/cpi/1M", fields=["cpi"])
        self.assertEqual(list(df_macro.columns), ["month", "cpi"])
        self.assertEqual(len(df_macro), 3)

        # Filtering instruments on an instrument-less dataset must raise INVALID_QUERY
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.access.query_raw("macro/cn/cpi/1M", instruments=["000001.SZ"])
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_QUERY)

        # Static snapshot without schema.json still supports raw query, semantics stay UNKNOWN
        df_static, _ = self.access.query_raw("ref/cn/industry/static", fields=["industry"])
        self.assertEqual(len(df_static), 2)
        ds_static = self.access.get_dataset("ref/cn/industry/static")
        self.assertEqual(ds_static.fields["industry"].semantics, FieldSemantics.UNKNOWN)

    def test_alignment_rejects_duplicate_event_keys_and_ambiguous_columns(self) -> None:
        df_1d, _ = self.access.query_raw("cn/stock/base/1d", start_date="2024-01-01", end_date="2024-12-31")
        df_ev, _ = self.access.query_raw("cn/stock/info/event")
        df_ev = df_ev.rename(columns={"date": "trading_date"})
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.access.align_datasets(
                df_1d,
                df_ev,
                join_keys=["instrument", "trading_date"],
                primary_dataset="cn/stock/base/1d",
                secondary_dataset="cn/stock/info/event",
            )
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ALIGNMENT)

        # Ambiguous overlapping column name
        df_dup = df_1d[["instrument", "trading_date", "close"]].copy()
        with self.assertRaises(FactorPoolComputeError) as ctx2:
            self.access.align_datasets(
                df_1d,
                df_dup,
                join_keys=["instrument", "trading_date"],
                primary_dataset="cn/stock/base/1d",
                secondary_dataset="other/1d",
            )
        self.assertEqual(ctx2.exception.code, ErrorCode.AMBIGUOUS_FIELD)

    def test_real_freequantdb_catalog_discovery_if_present(self) -> None:
        real_catalog = Path(__file__).resolve().parents[2] / "FreeQuantDB" / "catalog"
        if not (real_catalog / "index.json").is_file():
            self.skipTest("Real FreeQuantDB catalog not present next to FactorPool repo")
        cat = FQDBCatalog(catalog_dir=real_catalog, data_dir=real_catalog.parent / "data")
        datasets = cat.list_datasets()
        self.assertGreaterEqual(len(datasets), 15)
        fin = cat.get_dataset("cn/stock/finance/statement")
        self.assertTrue(fin.is_financial_statement)
        self.assertTrue(fin.has_pit_metadata)
        self.assertEqual(fin.fields["operating_revenue"].semantics, FieldSemantics.CUMULATIVE_FLOW)
        self.assertEqual(fin.fields["cash_and_bank_balances"].semantics, FieldSemantics.POINT_STOCK)
        self.assertEqual(fin.fields["closing_cash_and_cash_equivalents"].semantics, FieldSemantics.POINT_STOCK)


if __name__ == "__main__":
    unittest.main()
