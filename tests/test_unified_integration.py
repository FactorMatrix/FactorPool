"""Integration & boundary tests: auto lag lookback, canonical calendar, intraday bars, gRPC DataService, and factor bridge."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from factorpool.compute import ComputeEngine, ComputeFieldSpec, ComputeRequest
from factorpool.data import DataCatalog, load_factor_market
from factorpool.data_client.generated import data_pb2 as pb
from services.data_service.data_handler import DataServiceHandler
from services.data_service.importers.dataset import iter_dataset_blocks, scan_daily_dataset


def _make_boundary_fqdb(root: Path) -> tuple[Path, Path]:
    cat = root / "catalog"
    data = root / "data"
    cat.mkdir(parents=True, exist_ok=True)
    (cat / "index.json").write_text(
        json.dumps({"schema_version": 6, "datasets": ["cn/stock/base/1d", "cn/stock/base/1m"]}),
        encoding="utf-8",
    )

    # 1. Daily bars with canonical trading calendar; stock B is suspended on 2024-01-03
    d1 = cat / "cn/stock/base/1d"
    d1.mkdir(parents=True, exist_ok=True)
    (d1 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "1d",
            "periods": [{
                "period": "2024",
                "file": "cn/stock/base/1d/2024/2024.parquet",
                "start_date": "2024-01-02",
                "end_date": "2024-01-08",
                "rows": 9,
                "trading_days": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
            }],
        }),
        encoding="utf-8",
    )
    (d1 / "schema.json").write_text(
        json.dumps({
            "fields": {
                "instrument": {"type": "string"},
                "trading_date": {"type": "string"},
                "open": {"type": "float64"},
                "high": {"type": "float64"},
                "low": {"type": "float64"},
                "close": {"type": "float64"},
                "prev_close": {"type": "float64"},
                "volume": {"type": "float64"},
                "amount": {"type": "float64"},
            }
        }),
        encoding="utf-8",
    )
    pq1 = data / "cn/stock/base/1d/2024/2024.parquet"
    pq1.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"instrument": "A", "trading_date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "prev_close": 9.5, "volume": 100.0, "amount": 1000.0},
        {"instrument": "A", "trading_date": "2024-01-03", "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0, "prev_close": 10.0, "volume": 100.0, "amount": 1100.0},
        {"instrument": "A", "trading_date": "2024-01-04", "open": 12.0, "high": 12.0, "low": 12.0, "close": 12.0, "prev_close": 11.0, "volume": 100.0, "amount": 1200.0},
        {"instrument": "A", "trading_date": "2024-01-05", "open": 13.0, "high": 13.0, "low": 13.0, "close": 13.0, "prev_close": 12.0, "volume": 100.0, "amount": 1300.0},
        {"instrument": "A", "trading_date": "2024-01-08", "open": 14.0, "high": 14.0, "low": 14.0, "close": 14.0, "prev_close": 13.0, "volume": 100.0, "amount": 1400.0},
        # Stock B suspended on 2024-01-03!
        {"instrument": "B", "trading_date": "2024-01-02", "open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0, "prev_close": 19.0, "volume": 200.0, "amount": 4000.0},
        {"instrument": "B", "trading_date": "2024-01-04", "open": 22.0, "high": 22.0, "low": 22.0, "close": 22.0, "prev_close": 20.0, "volume": 200.0, "amount": 4400.0},
        {"instrument": "B", "trading_date": "2024-01-05", "open": 23.0, "high": 23.0, "low": 23.0, "close": 23.0, "prev_close": 22.0, "volume": 200.0, "amount": 4600.0},
        {"instrument": "B", "trading_date": "2024-01-08", "open": 24.0, "high": 24.0, "low": 24.0, "close": 24.0, "prev_close": 23.0, "volume": 200.0, "amount": 4800.0},
    ]).to_parquet(pq1, index=False)

    # 2. Minute bars (1m) preserving exact intraday timestamps
    d2 = cat / "cn/stock/base/1m"
    d2.mkdir(parents=True, exist_ok=True)
    (d2 / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "1m",
            "periods": [{
                "period": "20240102",
                "file": "cn/stock/base/1m/2024/20240102.parquet",
                "start_date": "2024-01-02",
                "end_date": "2024-01-02",
                "rows": 3,
            }],
        }),
        encoding="utf-8",
    )
    (d2 / "schema.json").write_text(
        json.dumps({
            "fields": {
                "instrument": {"type": "string"},
                "timestamp": {"type": "string"},
                "trading_date": {"type": "string"},
                "close": {"type": "float64"},
            }
        }),
        encoding="utf-8",
    )
    pq2 = data / "cn/stock/base/1m/2024/20240102.parquet"
    pq2.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"instrument": "A", "timestamp": "2024-01-02T09:31:00", "trading_date": "2024-01-02", "close": 10.1},
        {"instrument": "A", "timestamp": "2024-01-02T09:32:00", "trading_date": "2024-01-02", "close": 10.2},
        {"instrument": "A", "timestamp": "2024-01-02T09:33:00", "trading_date": "2024-01-02", "close": 10.5},
    ]).to_parquet(pq2, index=False)

    return cat, data


class TestUnifiedIntegrationAndBoundaries(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cat_root, self.data_root = _make_boundary_fqdb(Path(self._tmp.name))
        self.catalog = DataCatalog(catalog_root=self.cat_root, data_root=self.data_root)
        self.engine = ComputeEngine(self.catalog)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auto_backward_lookback_for_non_financial_lag(self) -> None:
        # Query starts on 2024-01-04, requesting close_2 -> must auto-read 2024-01-02!
        req = ComputeRequest(
            fields=(
                ComputeFieldSpec("cn/stock/base/1d", "close"),
                ComputeFieldSpec("cn/stock/base/1d", "close", offset=2),
            ),
            instruments=["A"],
            start_date="2024-01-04",
            end_date="2024-01-05",
        )
        res = self.engine.execute(req)
        self.assertEqual(res.data["trading_date"].tolist(), ["2024-01-04", "2024-01-05"])
        self.assertAlmostEqual(res.data.iloc[0]["close_2"], 10.0)
        self.assertAlmostEqual(res.data.iloc[1]["close_2"], 11.0)

    def test_canonical_calendar_lag_does_not_skip_suspended_day(self) -> None:
        # Stock B was suspended on 2024-01-03. On 2024-01-04, close_1 MUST be NULL (not 2024-01-02)!
        req = ComputeRequest(
            fields=(
                ComputeFieldSpec("cn/stock/base/1d", "close"),
                ComputeFieldSpec("cn/stock/base/1d", "close", offset=1),
            ),
            instruments=["B"],
            start_date="2024-01-04",
            end_date="2024-01-05",
        )
        res = self.engine.execute(req)
        self.assertTrue(pd.isna(res.data.iloc[0]["close_1"]))
        self.assertAlmostEqual(res.data.iloc[1]["close_1"], 22.0)

    def test_intraday_minute_lag_preserves_timestamps_without_collapsing_to_day(self) -> None:
        req = ComputeRequest(
            fields=(
                ComputeFieldSpec("cn/stock/base/1m", "close"),
                ComputeFieldSpec("cn/stock/base/1m", "close", offset=1),
            ),
            instruments=["A"],
            start_date="2024-01-02",
            end_date="2024-01-02",
        )
        res = self.engine.execute(req)
        self.assertEqual(len(res.data), 3)
        self.assertTrue(pd.isna(res.data.iloc[0]["close_1"]))
        self.assertAlmostEqual(res.data.iloc[1]["close_1"], 10.1)
        self.assertAlmostEqual(res.data.iloc[2]["close_1"], 10.2)

    def test_factor_bridge_and_fqdb_matrix_importer(self) -> None:
        payload = load_factor_market(
            {"factor_start": "2024-01-04", "factor_end": "2024-01-05", "universe": ["A"]},
            warmup=2,
            future=1,
            catalog=self.catalog,
        )
        self.assertEqual(payload["source_type"], "fqdb_catalog")
        self.assertEqual(payload["symbols"], ["A"])
        self.assertGreaterEqual(len(payload["frames"]), 4)

        plan = scan_daily_dataset(catalog_root=self.cat_root, data_root=self.data_root, block_days=2)
        self.assertEqual(plan.symbols, ["A", "B"])
        blocks = list(iter_dataset_blocks(plan))
        self.assertEqual(sum(rows for _, rows, _ in blocks), 5)

    def test_data_service_fqdb_handler_and_grpc_contract_messages(self) -> None:
        handler = DataServiceHandler(catalog=self.catalog)
        cat_summary = handler.get_catalog()
        self.assertEqual(cat_summary["dataset_count"], 2)

        prev = handler.preview({"dataset": "cn/stock/base/1d", "instruments": ["A"], "limit": 2})
        self.assertEqual(prev["preview_count"], 2)

        comp = handler.compute({
            "fields": [{"dataset": "cn/stock/base/1d", "field": "close", "offset": 1}],
            "instruments": ["A"],
            "start_date": "2024-01-04",
            "end_date": "2024-01-05",
        })
        self.assertEqual(comp["row_count"], 2)
        self.assertAlmostEqual(comp["rows"][0]["close_1"], 11.0)

        raw, ctype, fname = handler.export({
            "format": "csv",
            "fields": [{"dataset": "cn/stock/base/1d", "field": "close"}],
            "instruments": ["A"],
            "start_date": "2024-01-04",
            "end_date": "2024-01-05",
        })
        reply = pb.BinaryReply(payload=raw, content_type=ctype, filename=fname)
        self.assertEqual(reply.filename, "factorpool_export.csv")
        self.assertIn(b"close", reply.payload)


if __name__ == "__main__":
    unittest.main()
