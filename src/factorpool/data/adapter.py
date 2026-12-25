"""Universal data adapter protocol, normalized dataset metadata models, and adapter composition."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

import pandas as pd

from .errors import ErrorCode, FactorPoolComputeError
from .semantics import FieldMetadata, FieldSemantics

AUTO_AXIS = "__AUTO__"


@dataclass(frozen=True)
class PeriodPackage:
    """A period or partition package entry for a dataset."""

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
class ParquetDatasetConfig:
    """Configuration for registering a standalone Parquet dataset (file, files, or directory)."""

    dataset_id: str
    path: str | Path | Sequence[str | Path]
    title: str | None = None
    market: str = "custom"
    asset: str = "generic"
    category: str = "custom"
    frequency: str = "static"
    instrument_column: str | None = AUTO_AXIS
    time_column: str | None = AUTO_AXIS
    date_column: str | None = AUTO_AXIS
    disclosed_column: str | None = AUTO_AXIS
    report_period_column: str | None = AUTO_AXIS
    is_financial: bool | None = None
    is_event: bool | None = None
    is_intraday: bool | None = None
    partitioning: str | None = "hive"
    date_encoding: str | None = None
    reference_dataset_id: str | None = None
    field_semantics: dict[str, FieldSemantics | str] = field(default_factory=dict)
    field_descriptions: dict[str, str] = field(default_factory=dict)
    field_units: dict[str, str] = field(default_factory=dict)
    field_groups: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetMetadata:
    """Vendor-agnostic metadata for any dataset (market, financial, event, macro, static)."""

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
    source_type: str = "parquet"
    available: bool = True
    source_uri: str | None = None
    groups: dict[str, str] = field(default_factory=dict)
    date_encoding: str | None = None
    reference_dataset_id: str | None = None

    @property
    def field_map(self) -> dict[str, FieldMetadata]:
        return {item.name: item for item in self.fields}

    def get_field(self, name: str) -> FieldMetadata | None:
        return self.field_map.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_type": self.source_type,
            "available": self.available,
            "source_uri": self.source_uri,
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


class DataAdapter(Protocol):
    """Universal read-only data adapter protocol decoupling FactorPool from any storage vendor."""

    adapter_name: str
    source_type: str

    def list_dataset_ids(self) -> list[str]: ...

    def has_dataset(self, dataset_id: str) -> bool: ...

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

    def read_batches(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        batch_size: int = 65536,
    ) -> Iterator[pd.DataFrame]: ...


def infer_dataset_axes(
    dataset_id: str,
    field_names: Sequence[str],
    frequency: str,
    *,
    instrument_column: str | None = AUTO_AXIS,
    time_column: str | None = AUTO_AXIS,
    date_column: str | None = AUTO_AXIS,
    disclosed_column: str | None = AUTO_AXIS,
    report_period_column: str | None = AUTO_AXIS,
    is_financial: bool | None = None,
    is_event: bool | None = None,
    is_intraday: bool | None = None,
) -> dict[str, Any]:
    """Infer or apply explicit instrument/time/financial/intraday axes.

    Allows both instrument_column and time_column to be None to support macro,
    static, and non-security datasets without forcing synthetic keys.
    """
    field_set = set(field_names)

    def _resolve(explicit: str | None, candidates: tuple[str, ...]) -> str | None:
        if explicit == AUTO_AXIS:
            return next((c for c in candidates if c in field_set), None)
        if explicit is None or explicit == "":
            return None
        if explicit not in field_set:
            raise FactorPoolComputeError(
                ErrorCode.FIELD_NOT_FOUND,
                f"数据集 {dataset_id} 中不存在指定的轴列: {explicit}",
                dataset=dataset_id,
                field_name=explicit,
            )
        return explicit

    inst_col = _resolve(instrument_column, ("instrument", "symbol", "ts_code", "code"))
    disc_col = _resolve(disclosed_column, ("disclosed_on", "ann_date", "announce_date", "publish_date"))
    rep_col = _resolve(report_period_column, ("report_period_end", "end_date", "fiscal_period_end"))
    intra_col = _resolve(
        AUTO_AXIS if time_column == AUTO_AXIS else None,
        ("timestamp", "datetime", "bar_time", "trade_time"),
    )
    dt_col = _resolve(date_column, ("trading_date", "date", "event_date", "effective_date", "period_date"))

    id_parts = set(dataset_id.split("/"))
    resolved_financial = (
        is_financial
        if is_financial is not None
        else ("finance" in id_parts or (disc_col is not None and rep_col is not None))
    )
    resolved_event = (
        is_event
        if is_event is not None
        else ("event" in id_parts or "event_date" in field_set)
    )
    freq_lower = (frequency or "").lower()
    resolved_intraday = (
        is_intraday
        if is_intraday is not None
        else (
            freq_lower in ("1m", "5m", "15m", "30m", "60m", "1h", "tick")
            or (intra_col is not None and not resolved_financial and not resolved_event)
        )
    )

    if time_column == AUTO_AXIS:
        resolved_time_col = (
            intra_col
            if (resolved_intraday and intra_col)
            else (dt_col or rep_col or disc_col)
        )
    elif time_column is None or time_column == "":
        resolved_time_col = None
    else:
        if time_column not in field_set:
            raise FactorPoolComputeError(
                ErrorCode.FIELD_NOT_FOUND,
                f"数据集 {dataset_id} 中不存在指定的时间列: {time_column}",
                dataset=dataset_id,
                field_name=time_column,
            )
        resolved_time_col = time_column

    resolved_date_col = dt_col if date_column != AUTO_AXIS else (dt_col or rep_col or disc_col)
    if resolved_time_col is None and date_column == AUTO_AXIS:
        resolved_date_col = None

    return {
        "instrument_column": inst_col,
        "time_column": resolved_time_col,
        "date_column": resolved_date_col,
        "disclosed_column": disc_col,
        "report_period_column": rep_col,
        "is_financial": resolved_financial,
        "is_event": resolved_event,
        "is_intraday": resolved_intraday,
        "has_instrument": inst_col is not None,
        "has_time_axis": resolved_time_col is not None,
    }


class CompositeDataAdapter:
    """Combines multiple DataAdapters under one unified DataAdapter interface.

    Earlier adapters take precedence when resolving a dataset_id, allowing custom
    registered Parquet datasets to coexist seamlessly with default FQDB datasets.
    """

    adapter_name = "composite"
    source_type = "composite"

    def __init__(self, adapters: Sequence[DataAdapter]) -> None:
        self.adapters: list[DataAdapter] = list(adapters)

    def _resolve_adapter(self, dataset_id: str) -> DataAdapter:
        ds_id = dataset_id.strip("/")
        for adapter in self.adapters:
            if adapter.has_dataset(ds_id):
                return adapter
        raise FactorPoolComputeError(
            ErrorCode.DATASET_NOT_FOUND,
            f"数据集不存在: {dataset_id}",
            dataset=dataset_id,
            hint="请通过 catalog 接口查看当前已注册或已发现的数据集列表。",
        )

    def list_dataset_ids(self) -> list[str]:
        ids: set[str] = set()
        for adapter in self.adapters:
            ids.update(adapter.list_dataset_ids())
        return sorted(ids)

    def has_dataset(self, dataset_id: str) -> bool:
        ds_id = dataset_id.strip("/")
        return any(adapter.has_dataset(ds_id) for adapter in self.adapters)

    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        return self._resolve_adapter(dataset_id).get_dataset(dataset_id.strip("/"))

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]:
        return self._resolve_adapter(dataset_id).list_periods(dataset_id.strip("/"))

    def trading_days(self, dataset_id: str) -> list[str]:
        return self._resolve_adapter(dataset_id).trading_days(dataset_id.strip("/"))

    def discover_instruments(
        self,
        dataset_id: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[str]:
        adapter = self._resolve_adapter(dataset_id)
        fn = getattr(adapter, "discover_instruments", None)
        if callable(fn):
            return list(fn(dataset_id.strip("/"), start_date=start_date, end_date=end_date))
        return []

    def read_range(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        return self._resolve_adapter(dataset.dataset_id).read_range(
            dataset,
            columns=columns,
            instruments=instruments,
            start_date=start_date,
            end_date=end_date,
        )

    def read_batches(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        batch_size: int = 65536,
    ) -> Iterator[pd.DataFrame]:
        return self._resolve_adapter(dataset.dataset_id).read_batches(
            dataset,
            columns=columns,
            instruments=instruments,
            start_date=start_date,
            end_date=end_date,
            batch_size=batch_size,
        )
