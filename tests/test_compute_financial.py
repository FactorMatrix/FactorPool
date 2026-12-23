"""Stage 2 & 3 tests: Financial PIT, MRQ/TTM/LF/LYR/YTD, 0-based offsets, YOY/QOQ/MOM, and error rules."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from factorpool.compute import (
    AvailabilityRule,
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    FinancialBasis,
    GrowthType,
)
from factorpool.fqdb import ErrorCode, FQDBCatalog, FQDBDataAccess, FactorPoolComputeError


def _create_financial_fqdb(root: Path) -> None:
    cat = root / "catalog"
    data = root / "data"
    (cat / "cn/stock/finance/statement/2023").mkdir(parents=True)
    (cat / "cn/stock/finance/statement/2024").mkdir(parents=True)
    (cat / "cn/stock/finance/statement/2025").mkdir(parents=True)
    (data / "cn/stock/finance/statement/2023").mkdir(parents=True)
    (data / "cn/stock/finance/statement/2024").mkdir(parents=True)
    (data / "cn/stock/finance/statement/2025").mkdir(parents=True)

    (cat / "macro/cn/cpi/1M/2024").mkdir(parents=True)
    (data / "macro/cn/cpi/1M/2024").mkdir(parents=True)

    (cat / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "datasets": [
                "cn/stock/finance/statement/index.json",
                "macro/cn/cpi/1M/index.json",
            ],
            "packages": [
                "cn/stock/finance/statement/2023/2023.parquet.json",
                "cn/stock/finance/statement/2024/2024.parquet.json",
                "cn/stock/finance/statement/2025/2025.parquet.json",
                "macro/cn/cpi/1M/2024/2024.parquet.json",
            ],
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/finance/statement/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "A 股财务报表",
            "fields": [
                "instrument", "report_period_end", "disclosed_on", "is_comparative", "version_id",
                "revenue", "net_profit", "total_assets", "zero_rev",
            ],
            "instrument_column": "instrument",
            "time_column": "disclosed_on",
            "kind": "event",
            "provided_range": {"start_date": "2023-01-01", "end_date": "2025-12-31"},
            "period_states": {},
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/finance/statement/schema.json").write_text(
        json.dumps({
            "schema_version": 1,
            "groups": {"basic": {"label": "基础"}, "balance": {"label": "资产负债表"}, "income": {"label": "利润表"}},
            "fields": {
                "instrument": {"type": "string", "group": "basic"},
                "report_period_end": {"type": "date32", "group": "basic"},
                "disclosed_on": {"type": "date32", "group": "basic"},
                "is_comparative": {"type": "boolean", "group": "basic"},
                "version_id": {"type": "string", "group": "basic"},
                "revenue": {"type": "float64", "group": "income", "unit": "元"},
                "net_profit": {"type": "float64", "group": "income", "unit": "元"},
                "total_assets": {"type": "float64", "group": "balance", "unit": "元"},
                "zero_rev": {"type": "float64", "group": "income", "unit": "元"},
            },
        }),
        encoding="utf-8",
    )

    # 2023 statements for 000001.SZ (baseline for YOY) + 000002.SZ (missing Q3 -> TTM=NULL)
    rows_2023 = pd.DataFrame([
        # 000001.SZ: Q1=100, Q2=200 (MRQ=100), Q3=300 (MRQ=100), Q4=400 (MRQ=100) -> TTM=400
        # net_profit: Q1=-100 (for negative denominator growth test), Q4=-100
        {"instrument": "000001.SZ", "report_period_end": date(2023, 3, 31), "disclosed_on": date(2023, 4, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 100.0, "net_profit": -100.0, "total_assets": 800.0, "zero_rev": 0.0},
        {"instrument": "000001.SZ", "report_period_end": date(2023, 6, 30), "disclosed_on": date(2023, 8, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 200.0, "net_profit": -100.0, "total_assets": 850.0, "zero_rev": 0.0},
        {"instrument": "000001.SZ", "report_period_end": date(2023, 9, 30), "disclosed_on": date(2023, 10, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 300.0, "net_profit": -100.0, "total_assets": 900.0, "zero_rev": 0.0},
        {"instrument": "000001.SZ", "report_period_end": date(2023, 12, 31), "disclosed_on": date(2023, 12, 30),
         "is_comparative": False, "version_id": "v1", "revenue": 400.0, "net_profit": -100.0, "total_assets": 950.0, "zero_rev": 0.0},
    ])
    rows_2023.to_parquet(data / "cn/stock/finance/statement/2023/2023.parquet", index=False)
    (cat / "cn/stock/finance/statement/2023/2023.parquet.json").write_text(
        json.dumps({"start_date": "2023-01-01", "end_date": "2023-12-31", "rows": len(rows_2023)}),
        encoding="utf-8",
    )

    # 2024 statements: exact acceptance numbers from spec Section 8
    # Cumulative revenue: 100, 230, 390, 600 -> MRQ: 100, 130, 160, 210; TTM: 600
    # Stock total_assets: 1000, 1100, 1200, 1300 -> TTM: 1150
    rows_2024 = pd.DataFrame([
        {"instrument": "000001.SZ", "report_period_end": date(2024, 3, 31), "disclosed_on": date(2024, 4, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 100.0, "net_profit": -50.0, "total_assets": 1000.0, "zero_rev": 10.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 6, 30), "disclosed_on": date(2024, 8, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 230.0, "net_profit": -50.0, "total_assets": 1100.0, "zero_rev": 20.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 9, 30), "disclosed_on": date(2024, 10, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 390.0, "net_profit": -50.0, "total_assets": 1200.0, "zero_rev": 30.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 12, 31), "disclosed_on": date(2024, 12, 30),
         "is_comparative": False, "version_id": "v1", "revenue": 600.0, "net_profit": -50.0, "total_assets": 1300.0, "zero_rev": 40.0},
        # 000002.SZ misses 2024 Q3 -> TTM at 2024 Q4 must be NULL
        {"instrument": "000002.SZ", "report_period_end": date(2024, 3, 31), "disclosed_on": date(2024, 4, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 100.0, "net_profit": 10.0, "total_assets": 500.0, "zero_rev": 1.0},
        {"instrument": "000002.SZ", "report_period_end": date(2024, 6, 30), "disclosed_on": date(2024, 8, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 200.0, "net_profit": 20.0, "total_assets": 600.0, "zero_rev": 2.0},
        {"instrument": "000002.SZ", "report_period_end": date(2024, 12, 31), "disclosed_on": date(2024, 12, 30),
         "is_comparative": False, "version_id": "v1", "revenue": 400.0, "net_profit": 40.0, "total_assets": 800.0, "zero_rev": 4.0},
    ])
    rows_2024.to_parquet(data / "cn/stock/finance/statement/2024/2024.parquet", index=False)
    (cat / "cn/stock/finance/statement/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(rows_2024)}),
        encoding="utf-8",
    )

    # 2025: Restatement of 2024 Q4 disclosed on 2025-04-01 (must NOT affect query on 2025-01-15)
    # Also 2025 Q1 = 150 (cross-year Q1 MRQ must be 150, NOT 150 - 600)
    rows_2025 = pd.DataFrame([
        {"instrument": "000001.SZ", "report_period_end": date(2024, 12, 31), "disclosed_on": date(2025, 4, 1),
         "is_comparative": False, "version_id": "v2", "revenue": 700.0, "net_profit": -50.0, "total_assets": 1350.0, "zero_rev": 50.0},
        {"instrument": "000001.SZ", "report_period_end": date(2025, 3, 31), "disclosed_on": date(2025, 4, 20),
         "is_comparative": False, "version_id": "v1", "revenue": 150.0, "net_profit": 30.0, "total_assets": 1400.0, "zero_rev": 15.0},
    ])
    rows_2025.to_parquet(data / "cn/stock/finance/statement/2025/2025.parquet", index=False)
    (cat / "cn/stock/finance/statement/2025/2025.parquet.json").write_text(
        json.dumps({"start_date": "2025-01-01", "end_date": "2025-12-31", "rows": len(rows_2025)}),
        encoding="utf-8",
    )

    # Monthly CPI dataset for MOM & lag tests
    (cat / "macro/cn/cpi/1M/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "CPI",
            "fields": ["month", "cpi"],
            "instrument_column": None,
            "time_column": "month",
            "provided_range": {"start_date": "2024-01-01", "end_date": "2024-12-31"},
            "period_states": {},
        }),
        encoding="utf-8",
    )
    (cat / "macro/cn/cpi/1M/schema.json").write_text(
        json.dumps({"schema_version": 1, "fields": {"month": {"type": "date32"}, "cpi": {"type": "float64"}}}),
        encoding="utf-8",
    )
    # Deliberately skip 2024-02 to verify period-based lag returns NULL instead of skipping missing month
    df_cpi = pd.DataFrame([
        {"month": date(2024, 1, 31), "cpi": 100.0},
        {"month": date(2024, 3, 31), "cpi": 150.0},
        {"month": date(2024, 4, 30), "cpi": 180.0},
    ])
    df_cpi.to_parquet(data / "macro/cn/cpi/1M/2024/2024.parquet", index=False)
    (cat / "macro/cn/cpi/1M/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(df_cpi)}),
        encoding="utf-8",
    )


class TestFinancialCompute(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _create_financial_fqdb(self.root)
        self.engine = ComputeEngine(FQDBDataAccess(FQDBCatalog(self.root)))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mrq_ttm_flow_and_stock_and_offsets_and_naming(self) -> None:
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            availability_rule=AvailabilityRule.NEXT_TRADING_DAY,
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=1),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=2),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=3),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=4),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=4),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0, growth=GrowthType.YOY),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LYR, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LYR, offset=1),
                ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.TTM, offset=0),
                # Out-of-coverage offset -> NULL, never skip periods
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=20),
            ),
        )
        res = self.engine.execute(req)
        row = res.data.iloc[0]

        # Canonical naming MUST keep _0
        self.assertIn("revenue_ttm_0", res.data.columns)
        self.assertNotIn("revenue_ttm", res.data.columns)

        # Cumulative 100, 230, 390, 600 -> MRQ 100, 130, 160, 210
        self.assertAlmostEqual(row["revenue_mrq_0"], 210.0)
        self.assertAlmostEqual(row["revenue_mrq_1"], 160.0)
        self.assertAlmostEqual(row["revenue_mrq_2"], 130.0)
        self.assertAlmostEqual(row["revenue_mrq_3"], 100.0)
        self.assertAlmostEqual(row["revenue_mrq_4"], 100.0)  # 2023 Q4

        # Flow TTM = 600, prior year TTM = 400 -> YOY = (600 - 400) / 400 = 0.5
        self.assertAlmostEqual(row["revenue_ttm_0"], 600.0)
        self.assertAlmostEqual(row["revenue_ttm_4"], 400.0)
        self.assertAlmostEqual(row["revenue_ttm_0_yoy"], 0.5)

        # LYR 0 = 600, LYR 1 = 400
        self.assertAlmostEqual(row["revenue_lyr_0"], 600.0)
        self.assertAlmostEqual(row["revenue_lyr_1"], 400.0)

        # Stock TTM = mean(1000, 1100, 1200, 1300) = 1150
        self.assertAlmostEqual(row["total_assets_ttm_0"], 1150.0)

        # Out-of-coverage index -> NULL
        self.assertTrue(pd.isna(row["revenue_mrq_20"]))

    def test_signed_denominator_growth_and_zero_denominator_null(self) -> None:
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                # net_profit LYR 2024=-50, 2023=-100 -> (-50 - (-100)) / (-100) = -0.5
                ComputeFieldSpec("cn/stock/finance/statement", "net_profit", basis=FinancialBasis.LYR, offset=0, growth=GrowthType.YOY),
                # zero_rev LYR 2024=40, 2023=0 -> div by 0 -> NULL
                ComputeFieldSpec("cn/stock/finance/statement", "zero_rev", basis=FinancialBasis.LYR, offset=0, growth=GrowthType.YOY),
            ),
        )
        res = self.engine.execute(req)
        row = res.data.iloc[0]
        self.assertAlmostEqual(row["net_profit_lyr_0_yoy"], -0.5)
        self.assertTrue(pd.isna(row["zero_rev_lyr_0_yoy"]))

    def test_missing_quarter_makes_ttm_null(self) -> None:
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000002.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LF, offset=0),
            ),
        )
        res = self.engine.execute(req)
        row = res.data.iloc[0]
        self.assertTrue(pd.isna(row["revenue_ttm_0"]))
        self.assertAlmostEqual(row["revenue_lf_0"], 400.0)

    def test_pit_revision_isolation_and_cross_year_q1_mrq(self) -> None:
        # On 2025-01-15: 2024 Q4 restatement (disclosed 2025-04-01) must NOT leak
        # On 2025-04-02: restatement IS visible -> revenue_lyr_0 becomes 700
        # On 2025-04-21: 2025 Q1 (150) is visible -> MRQ must be 150 (never 150 - 700)
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2025, 1, 15), date(2025, 4, 2), date(2025, 4, 21)),
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LYR, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=0, growth=GrowthType.YOY),
            ),
        )
        res = self.engine.execute(req)
        by_date = {r["as_of_date"]: r for _, r in res.data.iterrows()}
        self.assertAlmostEqual(by_date[date(2025, 1, 15)]["revenue_lyr_0"], 600.0)
        self.assertAlmostEqual(by_date[date(2025, 4, 2)]["revenue_lyr_0"], 700.0)
        self.assertAlmostEqual(by_date[date(2025, 4, 21)]["revenue_mrq_0"], 150.0)
        # 2025 Q1 (150) vs 2024 Q1 (100) -> +0.5
        self.assertAlmostEqual(by_date[date(2025, 4, 21)]["revenue_mrq_0_yoy"], 0.5)

    def test_monthly_period_lag_and_mom_do_not_skip_missing_month(self) -> None:
        req = ComputeRequest(
            primary_dataset="macro/cn/cpi/1M",
            fields=(
                ComputeFieldSpec("macro/cn/cpi/1M", "cpi"),
                ComputeFieldSpec("macro/cn/cpi/1M", "cpi", offset=1),
                ComputeFieldSpec("macro/cn/cpi/1M", "cpi", offset=0, growth=GrowthType.MOM),
            ),
        )
        res = self.engine.execute(req)
        # Rows are Jan (100), Mar (150), Apr (180); Feb is missing
        # Mar lag 1 -> Feb missing -> NULL; Apr lag 1 -> Mar (150), MOM = (180-150)/150 = 0.2
        mar = res.data[res.data["month"] == date(2024, 3, 31)].iloc[0]
        apr = res.data[res.data["month"] == date(2024, 4, 30)].iloc[0]
        self.assertTrue(pd.isna(mar["cpi_1"]))
        self.assertTrue(pd.isna(mar["cpi_0_mom"]))
        self.assertAlmostEqual(apr["cpi_1"], 150.0)
        self.assertAlmostEqual(apr["cpi_0_mom"], 0.2)

    def test_invalid_specs_and_semantics_raise_structured_errors(self) -> None:
        # Unknown suffix
        with self.assertRaises(FactorPoolComputeError) as ctx:
            ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis="sma")
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_COMPUTE_SPEC)

        # Negative or float offset
        for bad_offset in (-1, 1.5, True):
            with self.assertRaises(FactorPoolComputeError) as ctx:
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis="mrq", offset=bad_offset)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_COMPUTE_SPEC)

        # Stock field cannot use YTD
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.engine.validate_request(ComputeRequest(
                primary_dataset="cn/stock/finance/statement",
                fields=(ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.YTD, offset=0),),
            ))
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_FIELD_SEMANTICS)

        # Cumulative flow LF cannot use QOQ directly
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.engine.validate_request(ComputeRequest(
                primary_dataset="cn/stock/finance/statement",
                fields=(ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LF, offset=0, growth=GrowthType.QOQ),),
            ))
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_FIELD_SEMANTICS)

        # Non-monthly cannot use MOM
        with self.assertRaises(FactorPoolComputeError) as ctx:
            self.engine.validate_request(ComputeRequest(
                primary_dataset="cn/stock/finance/statement",
                fields=(ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.MRQ, offset=0, growth=GrowthType.MOM),),
            ))
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_COMPUTE_SPEC)


if __name__ == "__main__":
    unittest.main()
