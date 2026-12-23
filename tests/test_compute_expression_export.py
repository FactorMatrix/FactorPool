"""Growth rate, safe AST expression, and multi-format export (CSV/Parquet/Excel/Stata) tests."""

from __future__ import annotations

import io
import unittest

import pandas as pd

from factorpool.compute import compute_growth_scalar, evaluate_expression, parse_and_validate_expression
from factorpool.data import ErrorCode, FactorPoolComputeError
from factorpool.exporters import export_dataframe


class TestGrowthExpressionExport(unittest.TestCase):
    def test_growth_signed_denominator_and_zero_null(self) -> None:
        self.assertAlmostEqual(compute_growth_scalar(120.0, 100.0), 0.2)
        self.assertAlmostEqual(compute_growth_scalar(-50.0, -100.0), -0.5)
        self.assertIsNone(compute_growth_scalar(100.0, 0.0))

    def test_safe_ast_expression_blocks_calls_and_conditionals(self) -> None:
        df = pd.DataFrame({"a": [10.0, 20.0], "b": [2.0, 0.0]})
        tree, refs = parse_and_validate_expression("(a + 4) / b", {"a", "b"})
        out = evaluate_expression(tree, df, refs)
        self.assertAlmostEqual(out.iloc[0], 7.0)
        self.assertTrue(pd.isna(out.iloc[1]))

        with self.assertRaises(FactorPoolComputeError) as ctx:
            parse_and_validate_expression("abs(a)", {"a"})
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_EXPRESSION)

        with self.assertRaises(FactorPoolComputeError) as ctx2:
            parse_and_validate_expression("a if a > 0 else b", {"a", "b"})
        self.assertEqual(ctx2.exception.code, ErrorCode.INVALID_EXPRESSION)

    def test_exporters_csv_parquet_xlsx_and_stata_strict_validation(self) -> None:
        df = pd.DataFrame({"instrument": ["000001.XSHE"], "net_margin": [0.2], "null_col": [None]})
        self.assertIn(b"net_margin", export_dataframe(df, "csv"))
        pq_df = pd.read_parquet(io.BytesIO(export_dataframe(df, "parquet")))
        self.assertEqual(len(pq_df), 1)
        self.assertGreater(len(export_dataframe(df, "xlsx")), 100)
        self.assertGreater(len(export_dataframe(df, "dta")), 100)

        # Stata >32 char variable name must fail explicitly (no silent truncation)
        too_long = pd.DataFrame({"a" * 33: [1.0]})
        with self.assertRaises(FactorPoolComputeError) as ctx:
            export_dataframe(too_long, "dta")
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ALIAS)

        # Stata reserved word must fail explicitly
        reserved = pd.DataFrame({"double": [1.0]})
        with self.assertRaises(FactorPoolComputeError) as ctx2:
            export_dataframe(reserved, "dta")
        self.assertEqual(ctx2.exception.code, ErrorCode.INVALID_ALIAS)


if __name__ == "__main__":
    unittest.main()
