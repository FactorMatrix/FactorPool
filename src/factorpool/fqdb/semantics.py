"""Field semantics classification grounded in FQDB Catalog schemas."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class FieldSemantics(str, Enum):
    """Supported field calculation semantics."""

    CUMULATIVE_FLOW = "cumulative_flow"
    SINGLE_PERIOD_FLOW = "single_period_flow"
    POINT_STOCK = "point_stock"
    RATIO_OR_PER_SHARE = "ratio_or_per_share"
    NUMERIC_SERIES = "numeric_series"
    NON_NUMERIC_OR_EVENT = "non_numeric_or_event"
    UNKNOWN = "unknown"


NUMERIC_ARROW_TYPES = frozenset({
    "float", "float16", "float32", "float64", "double",
    "int", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "decimal", "decimal128", "number",
})

# Point-in-time stock items located inside cashflow statement in FQDB schema.
CASHFLOW_STOCK_FIELDS = frozenset({
    "opening_cash_and_cash_equivalents",
    "closing_cash_and_cash_equivalents",
})

# Explicit per-share / ratio hints when a dataset declares them.
RATIO_UNITS = frozenset({"元/股", "%", "倍", "ratio"})


@dataclass(frozen=True)
class FieldMetadata:
    """Normalized metadata for a dataset field."""

    name: str
    data_type: str
    description: str = ""
    nullable: bool = True
    unit: str | None = None
    group: str | None = None
    group_label: str | None = None
    logical_type: str | None = None
    semantics: FieldSemantics = FieldSemantics.UNKNOWN

    @property
    def is_numeric(self) -> bool:
        return self.data_type.lower().split("(")[0] in NUMERIC_ARROW_TYPES and self.logical_type != "json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.data_type,
            "description": self.description,
            "nullable": self.nullable,
            "unit": self.unit,
            "group": self.group,
            "group_label": self.group_label,
            "logical_type": self.logical_type,
            "semantics": self.semantics.value,
            "is_numeric": self.is_numeric,
        }


def classify_field_semantics(
    dataset_id: str,
    field_name: str,
    raw_meta: dict[str, Any] | None,
    *,
    is_financial_dataset: bool = False,
    overrides: dict[str, FieldSemantics] | None = None,
) -> FieldSemantics:
    """Classify field semantics without guessing when metadata is insufficient."""
    if overrides:
        scoped_key = f"{dataset_id}.{field_name}"
        if scoped_key in overrides:
            return overrides[scoped_key]
        if field_name in overrides:
            return overrides[field_name]

    if not raw_meta:
        return FieldSemantics.UNKNOWN

    declared = raw_meta.get("semantics")
    if isinstance(declared, str):
        try:
            return FieldSemantics(declared)
        except ValueError:
            pass

    data_type = str(raw_meta.get("type", "")).lower().split("(")[0]
    logical_type = raw_meta.get("logical_type")
    if logical_type == "json" or data_type not in NUMERIC_ARROW_TYPES:
        return FieldSemantics.NON_NUMERIC_OR_EVENT

    group = raw_meta.get("group")
    unit = str(raw_meta.get("unit") or "").strip()

    if is_financial_dataset:
        if group == "basic":
            return FieldSemantics.NON_NUMERIC_OR_EVENT
        if unit in RATIO_UNITS or field_name.endswith(("_eps", "_roe", "_roa", "_ratio")):
            return FieldSemantics.RATIO_OR_PER_SHARE
        if field_name in CASHFLOW_STOCK_FIELDS:
            return FieldSemantics.POINT_STOCK
        if group == "balance" or field_name.startswith("balance_sheet_"):
            return FieldSemantics.POINT_STOCK
        if group in ("income", "cashflow") or field_name.startswith("income_statement_"):
            return FieldSemantics.CUMULATIVE_FLOW
        return FieldSemantics.UNKNOWN

    return FieldSemantics.NUMERIC_SERIES
