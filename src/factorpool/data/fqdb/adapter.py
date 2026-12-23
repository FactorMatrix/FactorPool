"""FQDB adapter protocol, metadata models, and adapter factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import os

import pandas as pd

from ..semantics import FieldMetadata, FieldSemantics


@dataclass(frozen=True)
class PeriodPackage:
    """A published period package entry for a dataset."""

    dataset_id: str
    period: str
    period_kind: str
    start_date: str | None
    end_date: str | None
    relative_file: str | None
    rows: int | None
    complete: bool
    trading_days: tuple[str, ...] = ()
    local_path: Path | None = None
    is_available: bool = False
    is_declared_empty: bool = False


@dataclass(frozen=True)
class DatasetMetadata:
    """Normalized metadata for any FQDB dataset (market, financial, event, macro, static)."""

    dataset_id: str
    market: str
    asset: str
    category: str
    frequency: str
    title: str
    schema_version: int
    fields: tuple[FieldMetadata, ...]
    instrument_column: str | None
    time_column: str | None
    date_column: str | None
    disclosed_column: str | None
    report_period_column: str | None
    is_financial: bool
    is_event: bool
    is_intraday: bool
    has_instrument: bool
    has_time_axis: bool
    period_kind: str | None
    start_date: str | None
    end_date: str | None
    total_periods: int
    available_periods: int
    empty_periods: int
    missing_periods: int
    groups: dict[str, str] = field(default_factory=dict)

    @property
    def field_map(self) -> dict[str, FieldMetadata]:
        return {item.name: item for item in self.fields}

    def get_field(self, name: str) -> FieldMetadata | None:
        return self.field_map.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "market": self.market,
            "asset": self.asset,
            "category": self.category,
            "frequency": self.frequency,
            "title": self.title,
            "schema_version": self.schema_version,
            "instrument_column": self.instrument_column,
            "time_column": self.time_column,
            "date_column": self.date_column,
            "disclosed_column": self.disclosed_column,
            "report_period_column": self.report_period_column,
            "is_financial": self.is_financial,
            "is_event": self.is_event,
            "is_intraday": self.is_intraday,
            "has_instrument": self.has_instrument,
            "has_time_axis": self.has_time_axis,
            "period_kind": self.period_kind,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "coverage": {
                "total_periods": self.total_periods,
                "available_periods": self.available_periods,
                "empty_periods": self.empty_periods,
                "missing_periods": self.missing_periods,
            },
            "groups": self.groups,
            "fields": [f.to_dict() for f in self.fields],
        }


class FqdbAdapter(Protocol):
    """Protocol decoupling FactorPool from FQDB's internal storage/catalog format."""

    adapter_name: str

    def list_dataset_ids(self) -> list[str]: ...

    def get_dataset(self, dataset_id: str) -> DatasetMetadata: ...

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]: ...

    def trading_days(self, dataset_id: str) -> list[str]: ...

    def read_range(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame: ...


def infer_dataset_axes(
    dataset_id: str,
    field_names: list[str],
    frequency: str,
) -> dict[str, Any]:
    """Infer instrument/time/financial/intraday axes from schema fields and frequency."""
    field_set = set(field_names)
    instrument_col = next((c for c in ("instrument", "symbol", "ts_code", "code") if c in field_set), None)
    disclosed_col = next((c for c in ("disclosed_on", "ann_date", "announce_date", "publish_date") if c in field_set), None)
    report_period_col = next((c for c in ("report_period_end", "end_date", "fiscal_period_end") if c in field_set), None)
    intraday_col = next((c for c in ("timestamp", "datetime", "bar_time", "trade_time") if c in field_set), None)
    date_col = next((c for c in ("trading_date", "date", "event_date", "effective_date", "period_date") if c in field_set), None)

    is_financial = (
        "finance" in dataset_id.split("/")
        or (disclosed_col is not None and report_period_col is not None)
    )
    is_event = "event" in dataset_id.split("/") or "event_date" in field_set
    freq_lower = (frequency or "").lower()
    is_intraday = (
        freq_lower in ("1m", "5m", "15m", "30m", "60m", "1h", "tick")
        or (intraday_col is not None and not is_financial and not is_event)
    )
    time_col = intraday_col if is_intraday and intraday_col else (date_col or report_period_col or disclosed_col)
    return {
        "instrument_column": instrument_col,
        "time_column": time_col,
        "date_column": date_col or report_period_col or disclosed_col,
        "disclosed_column": disclosed_col,
        "report_period_column": report_period_col,
        "is_financial": is_financial,
        "is_event": is_event,
        "is_intraday": is_intraday,
        "has_instrument": instrument_col is not None,
        "has_time_axis": time_col is not None,
    }


def create_adapter(
    catalog_root: str | Path | None = None,
    data_root: str | Path | None = None,
    *,
    mode: str = "auto",
    semantics_overrides: dict[str, FieldSemantics] | None = None,
) -> FqdbAdapter:
    """Create an FQDB adapter: prefer official fqdb SDK when configured, else LocalCatalogV6."""
    from .local_v6 import LocalCatalogV6Adapter
    from .sdk_adapter import FqdbSdkAdapter, sdk_is_available

    resolved_mode = (mode or os.environ.get("FACTORPOOL_FQDB_ADAPTER", "auto")).lower()
    if resolved_mode == "sdk":
        return FqdbSdkAdapter(data_dir=data_root, semantics_overrides=semantics_overrides)
    if resolved_mode == "local":
        return LocalCatalogV6Adapter(
            catalog_root=catalog_root,
            data_root=data_root,
            semantics_overrides=semantics_overrides,
        )
    # Auto mode: explicit catalog_root uses local Catalog v6 directly; otherwise prefer SDK if usable.
    if catalog_root is None and sdk_is_available():
        return FqdbSdkAdapter(data_dir=data_root, semantics_overrides=semantics_overrides)
    return LocalCatalogV6Adapter(
        catalog_root=catalog_root,
        data_root=data_root,
        semantics_overrides=semantics_overrides,
    )
