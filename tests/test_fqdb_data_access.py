"""Unified FQDB data access tests: Catalog v6 discovery, predicate pushdown, availability, and alignment."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from factorpool.data import DataCatalog, DataReader, ErrorCode, FactorPoolComputeError, align_datasets


def _make_sample_fqdb(root: Path) -> tuple[Path, Path]:
    cat = root / "catalog"
    data = root / "data"
    datasets = [
        "cn/stock/base/1d",
        "cn/stock/info/event",
        "macro/cn/cpi/1M",
        "ref/cn/industry/static",
    ]
    cat.mkdir(parents=True, exist_ok=True)
    (cat / "index.json").write_text(json.dumps({"schema_version": 6, "datasets": datasets}), encoding="utf-8")

    # 1. cn/stock/base/1d (2024 available, 2024-empty declared empty, 2025 missing locally)
    d1 = cat / "cn/stock/base/1d"
    d1.mkdir(parents=True, exist_ok=True)
    (d1 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "1d",
            "periods": [
                {
                    "period": "2024-empty",
                    "file": "cn/stock/base/1d/2024/empty.parquet",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-01",
                    "rows": 0,
                },
                {
                    "period": "2024",
                    "file": "cn/stock/base/1d/2024/2024.parquet",
                    "start_date": "2024-01-02",
                    "end_date": "2024-01-05",
                    "rows": 6,
                    "trading_days": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                },
                {
                    "period": "2025",
                    "file": "cn/stock/base/1d/2025/2025.parquet",
                    "start_date": "2025-01-02",
                    "end_date": "2025-01-10",
                    "rows": 10,
                },
            ],
        }),
        encoding="utf-8",
    )
    (d1 / "schema.json").write_text(
        json.dumps({
            "fields": {
                "instrument": {"type": "string"},
                "trading_date": {"type": "string"},
                "open": {"type": "float64"},
                "close": {"type": "float64"},
                "volume": {"type": "float64"},
            }
        }),
        encoding="utf-8",
    )
    pq1 = data / "cn/stock/base/1d/2024/2024.parquet"
    pq1.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"instrument": "000001.XSHE", "trading_date": "2024-01-02", "open": 10.0, "close": 10.5, "volume": 100.0},
        {"instrument": "000001.XSHE", "trading_date": "2024-01-03", "open": 10.5, "close": 11.0, "volume": 120.0},
        {"instrument": "000001.XSHE", "trading_date": "2024-01-04", "open": 11.0, "close": 12.0, "volume": 130.0},
        {"instrument": "000001.XSHE", "trading_date": "2024-01-05", "open": 12.0, "close": 12.5, "volume": 140.0},
        {"instrument": "600519.XSHG", "trading_date": "2024-01-02", "open": 100.0, "close": 102.0, "volume": 50.0},
        {"instrument": "600519.XSHG", "trading_date": "2024-01-04", "open": 102.0, "close": 106.0, "volume": 60.0},
    ]).to_parquet(pq1, index=False)

    # 2. cn/stock/info/event (duplicate event keys on same date)
    d2 = cat / "cn/stock/info/event"
    d2.mkdir(parents=True, exist_ok=True)
    (d2 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "event",
            "periods": [{"period": "2024", "file": "cn/stock/info/event/2024/2024.parquet", "start_date": "2024-01-01", "end_date": "2024-12-31", "rows": 2}],
        }),
        encoding="utf-8",
    )
    (d2 / "schema.json").write_text(
        json.dumps({"fields": {"instrument": {"type": "string"}, "trading_date": {"type": "string"}, "event_type": {"type": "string"}}}),
        encoding="utf-8",
    )
    pq2 = data / "cn/stock/info/event/2024/2024.parquet"
    pq2.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"instrument": "000001.XSHE", "trading_date": "2024-01-02", "event_type": "dividend"},
        {"instrument": "000001.XSHE", "trading_date": "2024-01-02", "event_type": "split"},
    ]).to_parquet(pq2, index=False)

    # 3. macro/cn/cpi/1M (instrument-less dataset)
    d3 = cat / "macro/cn/cpi/1M"
    d3.mkdir(parents=True, exist_ok=True)
    (d3 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "1M",
            "periods": [{"period": "2024", "file": "macro/cn/cpi/1M/2024/2024.parquet", "start_date": "2024-01-01", "end_date": "2024-12-31", "rows": 2}],
        }),
        encoding="utf-8",
    )
    (d3 / "schema.json").write_text(
        json.dumps({"fields": {"trading_date": {"type": "string"}, "cpi_index": {"type": "float64"}}}),
        encoding="utf-8",
    )
    pq3 = data / "macro/cn/cpi/1M/2024/2024.parquet"
    pq3.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"trading_date": "2024-01-31", "cpi_index": 100.0},
        {"trading_date": "2024-02-29", "cpi_index": 102.0},
    ]).to_parquet(pq3, index=False)

    # 4. ref/cn/industry/static (timeless static dataset)
    d4 = cat / "ref/cn/industry/static"
    d4.mkdir(parents=True, exist_ok=True)
    (d4 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "static",
            "periods": [{"period": "snapshot", "file": "ref/cn/industry/static/snapshot.parquet", "rows": 1}],
        }),
        encoding="utf-8",
    )
    (d4 / "schema.json").write_text(
        json.dumps({"fields": {"instrument": {"type": "string"}, "industry": {"type": "string"}}}),
        encoding="utf-8",
    )
    pq4 = data / "ref/cn/industry/static/snapshot.parquet"
    pq4.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"instrument": "000001.XSHE", "industry": "Bank"}]).to_parquet(pq4, index=False)

    return cat, data


class TestFqdbDataAccess(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cat_root, self.data_root = _make_sample_fqdb(self.root)
        self.catalog = DataCatalog(catalog_root=self.cat_root, data_root=self.data_root)
        self.reader = DataReader(self.catalog)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_discovery_supports_instrumentless_and_static_datasets(self) -> None:
        ids = self.catalog.list_dataset_ids()
        self.assertEqual(len(ids), 4)
        cpi = self.catalog.get_dataset("macro/cn/cpi/1M")
        self.assertFalse(cpi.has_instrument)
        self.assertTrue(cpi.has_time_axis)
        static = self.catalog.get_dataset("ref/cn/industry/static")
        self.assertTrue(static.has_instrument)
        self.assertFalse(static.has_time_axis)

    def test_projection_and_predicate_pushdown(self) -> None:
        df, _ = self.reader.read(
            "cn/stock/base/1d",
            fields=["close"],
            instruments=["000001.XSHE"],
            start_date="2024-01-03",
            end_date="2024-01-04",
        )
        self.assertEqual(list(df.columns), ["instrument", "trading_date", "close"])
        self.assertEqual(len(df), 2)
        self.assertEqual(df["trading_date"].tolist(), ["2024-01-03", "2024-01-04"])

    def test_declared_empty_vs_missing_package_vs_corrupt_parquet(self) -> None:
        # Declared empty period succeeds with 0 rows
        df_empty, _ = self.reader.read("cn/stock/base/1d", start_date="2024-01-01", end_date="2024-01-01")
        self.assertTrue(df_empty.empty)

        # Missing local 2025.parquet raises DATA_NOT_AVAILABLE (no auto-download)
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.reader.read("cn/stock/base/1d", start_date="2025-01-02", end_date="2025-01-05")
        self.assertEqual(ctx.exception.code, ErrorCode.DATA_NOT_AVAILABLE)

        # Corrupt 2024.parquet raises DATA_READ_ERROR
        (self.data_root / "cn/stock/base/1d/2024/2024.parquet").write_bytes(b"corrupt")
        with self.assertRaises(FactorPoolComputeError) as ctx2:
            self.reader.read("cn/stock/base/1d", start_date="2024-01-02", end_date="2024-01-04")
        self.assertEqual(ctx2.exception.code, ErrorCode.DATA_READ_ERROR)

    def test_event_table_duplicate_keys_blocked_on_alignment(self) -> None:
        bars, _ = self.reader.read("cn/stock/base/1d", fields=["close"], start_date="2024-01-02", end_date="2024-01-02")
        events, _ = self.reader.read("cn/stock/info/event", fields=["event_type"], start_date="2024-01-02", end_date="2024-01-02")
        with self.assertRaises(FactorPoolComputeError) as ctx:
            align_datasets(bars, events, join_keys=["instrument", "trading_date"], right_dataset="cn/stock/info/event")
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ALIGNMENT)

    def test_real_freequantdb_catalog_discovery_when_present(self) -> None:
        real_cat = Path("/working_dir/c_7c8fb0b0f06294a5/FreeQuantDB/catalog")
        if not real_cat.is_dir():
            self.skipTest("Local FreeQuantDB catalog fixture not present")
        cat = DataCatalog(catalog_root=real_cat)
        ids = cat.list_dataset_ids()
        self.assertGreaterEqual(len(ids), 15)
        fin = cat.get_dataset("cn/stock/finance/statement")
        self.assertTrue(fin.is_financial)
        self.assertGreater(len(fin.fields), 250)


if __name__ == "__main__":
    unittest.main()
