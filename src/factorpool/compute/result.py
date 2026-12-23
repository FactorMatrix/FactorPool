"""Typed compute result models and serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ColumnMeta:
    """Metadata describing an output column in a ComputeResult."""

    name: str
    source_dataset: str | None
    source_field: str | None
    kind: str  # "key" | "raw" | "financial" | "lag" | "growth" | "expression"
    basis: str | None = None
    offset: int | None = None
    growth: str | None = None
    expression: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_dataset": self.source_dataset,
            "source_field": self.source_field,
            "kind": self.kind,
            "basis": self.basis,
            "offset": self.offset,
            "growth": self.growth,
            "expression": self.expression,
        }


@dataclass
class ComputeResult:
    """Structured result of a FactorPool compute execution."""

    data: pd.DataFrame
    columns: list[ColumnMeta] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_preview_dict(self, *, limit: int = 200) -> dict[str, Any]:
        preview_df = self.data.head(limit)
        records = preview_df.where(pd.notna(preview_df), None).to_dict(orient="records")
        # Convert non-JSON-native timestamps/dates cleanly
        clean_records: list[dict[str, Any]] = []
        for row in records:
            clean_row: dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, pd.Timestamp):
                    clean_row[k] = v.isoformat()
                elif hasattr(v, "isoformat") and callable(v.isoformat):
                    clean_row[k] = v.isoformat()
                else:
                    clean_row[k] = v
            clean_records.append(clean_row)
        return {
            "columns": [c.to_dict() for c in self.columns],
            "row_count": int(len(self.data)),
            "preview_count": int(len(clean_records)),
            "summary": self.summary,
            "rows": clean_records,
        }
