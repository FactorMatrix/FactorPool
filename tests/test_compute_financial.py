"""PIT financial basis, MRQ cross-year restoration, TTM, long-horizon LYR, and revision isolation tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from factorpool.compute import (
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    FinancialBasis,
    GrowthType,
    required_financial_lookback_days,
)
from factorpool.data import DataCatalog, ErrorCode, FactorPoolComputeError


def _make_financial_fqdb(root: Path) -> tuple[Path, Path]:
    cat = root / "catalog"
    data = root / "data"
    ds_dir = cat / "cn/stock/finance/statement"
    pq_dir = data / "cn/stock/finance/statement/all"
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    (cat / "index.json").write_text(json.dumps({"schema_version": 6, "datasets": ["cn/stock/finance/statement"]}), encoding="utf-8")
    (ds_dir / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "statement",
            "periods": [{
                "period": "all",
                "file": "cn/stock/finance/statement/all/statements.parquet",
                "start_date": "2019-01-01",
                "end_date": "2025-12-31",
                "rows": 12,
            }],
        }),
        encoding="utf-8",
    )
    (ds_dir / "schema.json").write_text(
        json.dumps({
            "groups": {"basic": "基础", "income": "利润表", "balance": "资产负债表"},
            "fields": {
                "instrument": {"type": "string", "group": "basic"},
                "disclosed_on": {"type": "string", "group": "basic"},
                "report_period_end": {"type": "string", "group": "basic"},
                "is_comparative": {"type": "bool", "group": "basic"},
                "version_id": {"type": "int64", "group": "basic"},
                "operating_revenue": {"type": "float64", "group": "income"},
                "total_assets": {"type": "float64", "group": "balance"},
            },
        }),
        encoding="utf-8",
    )

    rows = pd.DataFrame([
        # Multi-year annuals for long-horizon LYR testing (2020..2023)
        {"instrument": "000001.XSHE", "disclosed_on": "2021-03-20", "report_period_end": "2020-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 200.0, "total_assets": 800.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2022-03-20", "report_period_end": "2021-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 250.0, "total_assets": 850.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2023-03-20", "report_period_end": "2022-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 300.0, "total_assets": 900.0},
        # 2023 Q3 & Q4 (with comparative row that must be ignored + later restatement v2)
        {"instrument": "000001.XSHE", "disclosed_on": "2023-10-25", "report_period_end": "2023-09-30", "is_comparative": False, "version_id": 1, "operating_revenue": 300.0, "total_assets": 950.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-03-20", "report_period_end": "2023-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 400.0, "total_assets": 1000.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-04-25", "report_period_end": "2023-12-31", "is_comparative": True, "version_id": 99, "operating_revenue": 9999.0, "total_assets": 9999.0},
        # 2024 Q1..Q4
        {"instrument": "000001.XSHE", "disclosed_on": "2024-04-25", "report_period_end": "2024-03-31", "is_comparative": False, "version_id": 1, "operating_revenue": 100.0, "total_assets": 1050.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-08-25", "report_period_end": "2024-06-30", "is_comparative": False, "version_id": 1, "operating_revenue": 230.0, "total_assets": 1100.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-10-25", "report_period_end": "2024-09-30", "is_comparative": False, "version_id": 1, "operating_revenue": 390.0, "total_assets": 1150.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2025-03-20", "report_period_end": "2024-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 600.0, "total_assets": 1300.0},
        # PIT restatement of 2024-09-30 disclosed AFTER 2024-11-01
        {"instrument": "000001.XSHE", "disclosed_on": "2025-04-10", "report_period_end": "2024-09-30", "is_comparative": False, "version_id": 2, "operating_revenue": 420.0, "total_assets": 1180.0},
    ])
    rows.to_parquet(pq_dir / "statements.parquet", index=False)
    return cat, data


class TestComputeFinancial(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cat_root, self.data_root = _make_financial_fqdb(Path(self._tmp.name))
        self.catalog = DataCatalog(catalog_root=self.cat_root, data_root=self.data_root)
        self.engine = ComputeEngine(self.catalog)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mrq_ttm_flow_stock_and_zero_based_naming(self) -> None:
        req = ComputeRequest(
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.MRQ, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.MRQ, offset=3),
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.TTM, offset=0),
            ),
            instruments=["000001.XSHE"],
            as_of_date="2025-04-01",
        )
        res = self.engine.execute(req)
        row = res.data.iloc[0]
        # 2024 Q4 MRQ = 600 - 390 = 210
        self.assertAlmostEqual(row["operating_revenue_mrq_0"], 210.0)
        # 2024 Q1 MRQ = 100 (cross-year Q1 does NOT subtract 2023 Q4!)
        self.assertAlmostEqual(row["operating_revenue_mrq_3"], 100.0)
        # 2024 TTM flow = 100 + 130 + 160 + 210 = 600
        self.assertAlmostEqual(row["operating_revenue_ttm_0"], 600.0)
        # 2024 TTM stock = mean(1050, 1100, 1150, 1300) = 1150
        self.assertAlmostEqual(row["total_assets_ttm_0"], 1150.0)

    def test_pit_revision_isolation(self) -> None:
        spec = ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.LF, offset=0)
        before = self.engine.execute(ComputeRequest(fields=(spec,), instruments=["000001.XSHE"], as_of_date="2024-11-01"))
        self.assertAlmostEqual(before.data.iloc[0]["operating_revenue_lf_0"], 390.0)

        # On 2025-04-15, restatement of 2024-09-30 (v2=420) is visible for offset=1
        spec_1 = ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.LF, offset=1)
        after = self.engine.execute(ComputeRequest(fields=(spec_1,), instruments=["000001.XSHE"], as_of_date="2025-04-15"))
        self.assertAlmostEqual(after.data.iloc[0]["operating_revenue_lf_1"], 420.0)

    def test_long_horizon_lyr_lookback_not_truncated(self) -> None:
        # LYR offset=3 with YoY needs 2020 annual report from 2025 -> requires > 1800 days lookback
        spec_lyr3 = ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.LYR, offset=3)
        spec_lyr3_yoy = ComputeFieldSpec(
            "cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.LYR, offset=3, growth=GrowthType.YOY
        )
        self.assertGreaterEqual(required_financial_lookback_days([spec_lyr3_yoy]), 2000)

        res = self.engine.execute(
            ComputeRequest(fields=(spec_lyr3, spec_lyr3_yoy), instruments=["000001.XSHE"], as_of_date="2025-04-01")
        )
        row = res.data.iloc[0]
        # 2024 LYR is offset=0 -> 2021 LYR (250) is offset=3, 2020 LYR (200) is offset=4 -> YoY = (250-200)/200 = 0.25
        self.assertAlmostEqual(row["operating_revenue_lyr_3"], 250.0)
        self.assertAlmostEqual(row["operating_revenue_lyr_3_yoy"], 0.25)

    def test_qoq_blocked_on_cumulative_lf(self) -> None:
        bad = ComputeFieldSpec(
            "cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.LF, offset=0, growth=GrowthType.QOQ
        )
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.engine.execute(ComputeRequest(fields=(bad,), instruments=["000001.XSHE"], as_of_date="2025-04-01"))
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_FIELD_SEMANTICS)


if __name__ == "__main__":
    unittest.main()
