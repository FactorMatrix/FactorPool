"""Stage 3 & 4 tests: Safe arithmetic expressions, exporters (CSV/Parquet/Excel/Stata), and HTTP API."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import pandas as pd

from factorpool.compute import (
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
)
from factorpool.compute.http_api import create_app
from factorpool.exporters import export_result
from factorpool.fqdb import ErrorCode, FQDBCatalog, FQDBDataAccess, FactorPoolComputeError

from tests.test_compute_financial import _create_financial_fqdb


class TestExpressionAndExport(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _create_financial_fqdb(self.root)
        self.engine = ComputeEngine(FQDBDataAccess(FQDBCatalog(self.root)))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_arithmetic_expression_preserves_other_columns_on_missing_operand(self) -> None:
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ", "000002.SZ"),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LF, offset=0),
            ),
            expressions=(
                ExpressionSpec("revenue_ttm_0 / total_assets_ttm_0", "asset_turnover"),
                ExpressionSpec("-revenue_ttm_0 / 0", "div_zero_col"),
            ),
        )
        res = self.engine.execute(req)
        by_inst = {r["instrument"]: r for _, r in res.data.iterrows()}

        # 000001.SZ: 600 / 1150
        self.assertAlmostEqual(by_inst["000001.SZ"]["asset_turnover"], 600.0 / 1150.0)
        # div by 0 -> NULL, not 0
        self.assertTrue(pd.isna(by_inst["000001.SZ"]["div_zero_col"]))
        # 000002.SZ has missing TTM -> asset_turnover is NULL, but revenue_lf_0 (400) is preserved
        self.assertTrue(pd.isna(by_inst["000002.SZ"]["asset_turnover"]))
        self.assertAlmostEqual(by_inst["000002.SZ"]["revenue_lf_0"], 400.0)

    def test_unsafe_expressions_and_invalid_aliases_rejected(self) -> None:
        # Function calls / eval / conditionals must fail with INVALID_EXPRESSION
        for bad_expr in ("eval('1+1')", "sma(revenue_ttm_0, 5)", "revenue_ttm_0 if revenue_ttm_0 > 0 else 0"):
            with self.assertRaises(FactorPoolComputeError) as ctx:
                self.engine.validate_request(ComputeRequest(
                    primary_dataset="cn/stock/finance/statement",
                    fields=(ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),),
                    expressions=(ExpressionSpec(bad_expr, "bad_col"),),
                ))
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_EXPRESSION)

        # Invalid alias
        for bad_alias in ("BadCase", "has space", "1starts_num", "a+b"):
            with self.assertRaises(FactorPoolComputeError) as ctx:
                ExpressionSpec("revenue_ttm_0 + 1", bad_alias)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ALIAS)

        # Duplicate output name
        with self.assertRaises(FactorPoolComputeError) as ctx:
            ComputeRequest(
                primary_dataset="cn/stock/finance/statement",
                fields=(ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),),
                expressions=(ExpressionSpec("revenue_ttm_0 + 1", "revenue_ttm_0"),),
            )
        self.assertEqual(ctx.exception.code, ErrorCode.DUPLICATE_FIELD)

    def test_exporters_preserve_nulls_and_validate_stata_names(self) -> None:
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ", "000002.SZ"),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "revenue", basis=FinancialBasis.LF, offset=0),
            ),
        )
        res = self.engine.execute(req)

        # CSV preserves NULL as empty string (not 0)
        csv_bytes = export_result(res, "csv")
        df_csv = pd.read_csv(BytesIO(csv_bytes))
        self.assertTrue(pd.isna(df_csv.loc[df_csv["instrument"] == "000002.SZ", "revenue_ttm_0"].iloc[0]))

        # Parquet preserves schema and NULL
        pq_bytes = export_result(res, "parquet")
        df_pq = pd.read_parquet(BytesIO(pq_bytes))
        self.assertEqual(list(df_pq.columns), list(res.data.columns))
        self.assertTrue(pd.isna(df_pq.loc[df_pq["instrument"] == "000002.SZ", "revenue_ttm_0"].iloc[0]))

        # Excel (.xlsx)
        xlsx_bytes = export_result(res, "xlsx")
        df_xlsx = pd.read_excel(BytesIO(xlsx_bytes))
        self.assertEqual(len(df_xlsx), 2)

        # Stata (.dta) succeeds on valid names
        dta_bytes = export_result(res, "dta")
        df_dta = pd.read_stata(BytesIO(dta_bytes))
        self.assertEqual(len(df_dta), 2)
        self.assertTrue(pd.isna(df_dta.loc[df_dta["instrument"] == "000002.SZ", "revenue_ttm_0"].iloc[0]))

        # Stata rejects >32 char field names and reserved words without truncating
        long_req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                ComputeFieldSpec(
                    "cn/stock/finance/statement",
                    "revenue",
                    basis=FinancialBasis.TTM,
                    offset=0,
                    alias="a" * 33,
                ),
            ),
        )
        long_res = self.engine.execute(long_req)
        with self.assertRaises(FactorPoolComputeError) as ctx:
            export_result(long_res, "dta")
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ALIAS)

        reserved_req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            fields=(
                ComputeFieldSpec(
                    "cn/stock/finance/statement",
                    "revenue",
                    basis=FinancialBasis.TTM,
                    offset=0,
                    alias="if",
                ),
            ),
        )
        reserved_res = self.engine.execute(reserved_req)
        with self.assertRaises(FactorPoolComputeError) as ctx2:
            export_result(reserved_res, "dta")
        self.assertEqual(ctx2.exception.code, ErrorCode.INVALID_ALIAS)

    def test_http_api_discovery_validate_execute_and_export(self) -> None:
        app = create_app(root=str(self.root))
        client = TestClient(app)

        r_ds = client.get("/api/fqdb/datasets")
        self.assertEqual(r_ds.status_code, 200)
        self.assertGreaterEqual(len(r_ds.json()["datasets"]), 2)

        payload = {
            "primary_dataset": "cn/stock/finance/statement",
            "instruments": ["000001.SZ"],
            "as_of_dates": ["2024-12-31"],
            "fields": [
                {"dataset": "cn/stock/finance/statement", "field": "revenue", "basis": "ttm", "offset": 0},
                {"dataset": "cn/stock/finance/statement", "field": "total_assets", "basis": "ttm", "offset": 0},
            ],
            "expressions": [
                {"expression": "revenue_ttm_0 / total_assets_ttm_0", "alias": "asset_turnover"},
            ],
        }
        r_val = client.post("/api/fqdb/compute/validate", json=payload)
        self.assertEqual(r_val.status_code, 200)
        self.assertTrue(r_val.json()["valid"])

        r_exec = client.post("/api/fqdb/compute/execute", json=payload)
        self.assertEqual(r_exec.status_code, 200)
        body = r_exec.json()
        self.assertEqual(body["row_count"], 1)
        self.assertAlmostEqual(body["preview"][0]["revenue_ttm_0"], 600.0)
        self.assertAlmostEqual(body["preview"][0]["asset_turnover"], 600.0 / 1150.0)

        r_exp = client.post("/api/fqdb/compute/export", json={**payload, "format": "csv"})
        self.assertEqual(r_exp.status_code, 200)
        self.assertIn("asset_turnover", r_exp.text)


if __name__ == "__main__":
    unittest.main()
