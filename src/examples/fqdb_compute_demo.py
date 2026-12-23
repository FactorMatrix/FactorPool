"""Minimal runnable example demonstrating FQDB integration and basic compute V1.0."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile

import pandas as pd

from factorpool.compute import (
    AvailabilityRule,
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
    GrowthType,
)
from factorpool.exporters import export_result
from factorpool.fqdb import FQDBCatalog, FQDBDataAccess


def build_demo_fqdb(root: Path) -> None:
    """Create a minimal FQDB Catalog v6 fixture with financial statements and daily prices."""
    cat = root / "catalog"
    data = root / "data"
    (cat / "cn/stock/finance/statement/2024").mkdir(parents=True)
    (data / "cn/stock/finance/statement/2024").mkdir(parents=True)

    (cat / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "datasets": ["cn/stock/finance/statement/index.json"],
            "packages": ["cn/stock/finance/statement/2024/2024.parquet.json"],
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/finance/statement/index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "name": "A 股财务报表",
            "fields": ["instrument", "report_period_end", "disclosed_on", "is_comparative", "version_id",
                       "operating_revenue", "net_profit", "total_assets"],
            "instrument_column": "instrument",
            "time_column": "disclosed_on",
            "kind": "event",
            "provided_range": {"start_date": "2024-01-01", "end_date": "2024-12-31"},
            "period_states": {},
        }),
        encoding="utf-8",
    )
    (cat / "cn/stock/finance/statement/schema.json").write_text(
        json.dumps({
            "schema_version": 1,
            "groups": {"basic": {"label": "基础信息"}, "balance": {"label": "资产负债表"}, "income": {"label": "利润表"}},
            "fields": {
                "instrument": {"type": "string", "group": "basic"},
                "report_period_end": {"type": "date32", "group": "basic"},
                "disclosed_on": {"type": "date32", "group": "basic"},
                "is_comparative": {"type": "boolean", "group": "basic"},
                "version_id": {"type": "string", "group": "basic"},
                "operating_revenue": {"type": "float64", "group": "income", "unit": "元"},
                "net_profit": {"type": "float64", "group": "income", "unit": "元"},
                "total_assets": {"type": "float64", "group": "balance", "unit": "元"},
            },
        }),
        encoding="utf-8",
    )
    rows = pd.DataFrame([
        {"instrument": "000001.SZ", "report_period_end": date(2024, 3, 31), "disclosed_on": date(2024, 4, 20),
         "is_comparative": False, "version_id": "v1", "operating_revenue": 100.0, "net_profit": 20.0, "total_assets": 1000.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 6, 30), "disclosed_on": date(2024, 8, 20),
         "is_comparative": False, "version_id": "v1", "operating_revenue": 230.0, "net_profit": 46.0, "total_assets": 1100.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 9, 30), "disclosed_on": date(2024, 10, 20),
         "is_comparative": False, "version_id": "v1", "operating_revenue": 390.0, "net_profit": 78.0, "total_assets": 1200.0},
        {"instrument": "000001.SZ", "report_period_end": date(2024, 12, 31), "disclosed_on": date(2024, 12, 30),
         "is_comparative": False, "version_id": "v1", "operating_revenue": 600.0, "net_profit": 120.0, "total_assets": 1300.0},
    ])
    pq_path = data / "cn/stock/finance/statement/2024/2024.parquet"
    rows.to_parquet(pq_path, index=False)
    (cat / "cn/stock/finance/statement/2024/2024.parquet.json").write_text(
        json.dumps({"start_date": "2024-01-01", "end_date": "2024-12-31", "rows": len(rows)}),
        encoding="utf-8",
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_demo_fqdb(root)
        engine = ComputeEngine(FQDBDataAccess(FQDBCatalog(root)))
        req = ComputeRequest(
            primary_dataset="cn/stock/finance/statement",
            instruments=("000001.SZ",),
            as_of_dates=(date(2024, 12, 31),),
            availability_rule=AvailabilityRule.NEXT_TRADING_DAY,
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.MRQ, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "net_profit", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.TTM, offset=0),
            ),
            expressions=(
                ExpressionSpec("net_profit_ttm_0 / operating_revenue_ttm_0", "net_margin"),
            ),
        )
        result = engine.execute(req)
        print(result.data.to_string(index=False))
        csv_bytes = export_result(result, "csv")
        print("\nCSV export:\n" + csv_bytes.decode("utf-8"))


if __name__ == "__main__":
    main()
