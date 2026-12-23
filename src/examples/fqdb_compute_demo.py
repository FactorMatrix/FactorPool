"""Minimal runnable example: unified FQDB data access, PIT compute, and CSV export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pandas as pd

from factorpool.compute import (
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
)
from factorpool.data import DataCatalog
from factorpool.exporters import export_dataframe


def build_demo_fqdb(root: Path) -> tuple[Path, Path]:
    cat = root / "catalog"
    data = root / "data"
    ds_dir = cat / "cn/stock/finance/statement"
    pq_dir = data / "cn/stock/finance/statement/2024"
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    (cat / "index.json").write_text(
        json.dumps({"schema_version": 6, "datasets": ["cn/stock/finance/statement"]}),
        encoding="utf-8",
    )
    (ds_dir / "index.json").write_text(
        json.dumps({
            "schema_version": 6,
            "frequency": "statement",
            "periods": [
                {
                    "period": "2024",
                    "file": "cn/stock/finance/statement/2024/2024.parquet",
                    "start_date": "2023-03-31",
                    "end_date": "2024-12-31",
                    "rows": 5,
                }
            ],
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
                "net_profit": {"type": "float64", "group": "income"},
                "total_assets": {"type": "float64", "group": "balance"},
            },
        }),
        encoding="utf-8",
    )
    rows = pd.DataFrame([
        {"instrument": "000001.XSHE", "disclosed_on": "2024-03-20", "report_period_end": "2023-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 400.0, "net_profit": 80.0, "total_assets": 1000.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-04-25", "report_period_end": "2024-03-31", "is_comparative": False, "version_id": 1, "operating_revenue": 100.0, "net_profit": 20.0, "total_assets": 1050.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-08-25", "report_period_end": "2024-06-30", "is_comparative": False, "version_id": 1, "operating_revenue": 230.0, "net_profit": 46.0, "total_assets": 1100.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2024-10-25", "report_period_end": "2024-09-30", "is_comparative": False, "version_id": 1, "operating_revenue": 390.0, "net_profit": 78.0, "total_assets": 1150.0},
        {"instrument": "000001.XSHE", "disclosed_on": "2025-03-20", "report_period_end": "2024-12-31", "is_comparative": False, "version_id": 1, "operating_revenue": 600.0, "net_profit": 120.0, "total_assets": 1300.0},
    ])
    rows.to_parquet(pq_dir / "2024.parquet", index=False)
    return cat, data


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cat_root, data_root = build_demo_fqdb(Path(tmp))
        catalog = DataCatalog(catalog_root=cat_root, data_root=data_root)
        engine = ComputeEngine(catalog)

        req = ComputeRequest(
            fields=(
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.MRQ, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "operating_revenue", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "net_profit", basis=FinancialBasis.TTM, offset=0),
                ComputeFieldSpec("cn/stock/finance/statement", "total_assets", basis=FinancialBasis.TTM, offset=0),
            ),
            expressions=(
                ExpressionSpec("net_profit_ttm_0 / operating_revenue_ttm_0", alias="net_margin"),
            ),
            instruments=["000001.XSHE"],
            as_of_date="2025-04-01",
        )
        result = engine.execute(req)
        csv_bytes = export_dataframe(result.data, "csv")
        print(csv_bytes.decode("utf-8").strip())


if __name__ == "__main__":
    main()
