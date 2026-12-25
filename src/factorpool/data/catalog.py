"""Universal dataset and field catalog supporting FQDB and custom Parquet sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .adapter import (
    AUTO_AXIS,
    CompositeDataAdapter,
    DataAdapter,
    DatasetMetadata,
    ParquetDatasetConfig,
    PeriodPackage,
)
from .adapters.fqdb import create_fqdb_adapter
from .adapters.parquet import ParquetDataAdapter
from .errors import ErrorCode, FactorPoolComputeError
from .semantics import FieldMetadata, FieldSemantics


class DataCatalog:
    """Unified vendor-agnostic catalog managing FQDB and standalone Parquet datasets.

    FreeQuantDB is supported as the default catalog source when available, while
    any compliant local Parquet file, multi-file list, directory, or Hive-partitioned
    dataset can be registered directly without requiring an FQDB Catalog or SDK.
    """

    def __init__(
        self,
        catalog_root: str | Path | None = None,
        data_root: str | Path | None = None,
        *,
        adapter: DataAdapter | None = None,
        adapters: Sequence[DataAdapter] | None = None,
        parquet_datasets: Sequence[ParquetDatasetConfig] | None = None,
        adapter_mode: str = "auto",
        semantics_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        self._parquet_adapter = ParquetDataAdapter(
            parquet_datasets,
            semantics_overrides=semantics_overrides,
        )
        if adapters is not None:
            all_adapters: list[DataAdapter] = [self._parquet_adapter, *adapters]
            self.adapter: DataAdapter = CompositeDataAdapter(all_adapters)
        elif adapter is not None:
            if isinstance(adapter, ParquetDataAdapter):
                self._parquet_adapter = adapter
                self.adapter = adapter
            else:
                self.adapter = CompositeDataAdapter([self._parquet_adapter, adapter])
        elif adapter_mode.lower() == "parquet":
            self.adapter = self._parquet_adapter
        else:
            fqdb_adapter = create_fqdb_adapter(
                catalog_root=catalog_root,
                data_root=data_root,
                mode=adapter_mode,
                semantics_overrides=semantics_overrides,
            )
            self.adapter = CompositeDataAdapter([self._parquet_adapter, fqdb_adapter])
        self._instruments_cache: dict[tuple[str, str | None, str | None], list[str]] = {}

    def register_parquet(
        self,
        dataset_id: str,
        path: str | Path | Sequence[str | Path],
        *,
        title: str | None = None,
        market: str = "custom",
        asset: str = "generic",
        category: str = "custom",
        frequency: str = "static",
        instrument_column: str | None = AUTO_AXIS,
        time_column: str | None = AUTO_AXIS,
        date_column: str | None = AUTO_AXIS,
        disclosed_column: str | None = AUTO_AXIS,
        report_period_column: str | None = AUTO_AXIS,
        is_financial: bool | None = None,
        is_event: bool | None = None,
        is_intraday: bool | None = None,
        partitioning: str | None = "hive",
        date_encoding: str | None = None,
        field_semantics: dict[str, FieldSemantics | str] | None = None,
        field_descriptions: dict[str, str] | None = None,
        field_units: dict[str, str] | None = None,
        field_groups: dict[str, str] | None = None,
        reference_dataset_id: str | None = None,
    ) -> DatasetMetadata:
        """Register a local Parquet dataset (single file, file list, directory, or Hive partitions)."""
        config = ParquetDatasetConfig(
            dataset_id=dataset_id,
            path=path,
            title=title,
            market=market,
            asset=asset,
            category=category,
            frequency=frequency,
            instrument_column=instrument_column,
            time_column=time_column,
            date_column=date_column,
            disclosed_column=disclosed_column,
            report_period_column=report_period_column,
            is_financial=is_financial,
            is_event=is_event,
            is_intraday=is_intraday,
            partitioning=partitioning,
            date_encoding=date_encoding,
            field_semantics=dict(field_semantics or {}),
            field_descriptions=dict(field_descriptions or {}),
            field_units=dict(field_units or {}),
            field_groups=dict(field_groups or {}),
            reference_dataset_id=reference_dataset_id,
        )
        return self._parquet_adapter.register_dataset(config)

    def register_parquet_config(self, config: ParquetDatasetConfig) -> DatasetMetadata:
        return self._parquet_adapter.register_dataset(config)

    def unregister_dataset(self, dataset_id: str) -> bool:
        return self._parquet_adapter.unregister_dataset(dataset_id)

    def list_dataset_ids(self) -> list[str]:
        return self.adapter.list_dataset_ids()

    def has_dataset(self, dataset_id: str) -> bool:
        return self.adapter.has_dataset(dataset_id)

    def list_datasets(self) -> list[DatasetMetadata]:
        return [self.adapter.get_dataset(ds_id) for ds_id in self.list_dataset_ids()]

    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        return self.adapter.get_dataset(dataset_id)

    def get_field(self, dataset_id: str, field_name: str) -> FieldMetadata:
        dataset = self.get_dataset(dataset_id)
        field = dataset.get_field(field_name)
        if field is None:
            raise FactorPoolComputeError(
                ErrorCode.FIELD_NOT_FOUND,
                f"数据集 {dataset_id} 中不存在字段 {field_name}",
                dataset=dataset_id,
                field_name=field_name,
                hint="请通过 catalog 接口查看该数据集的字段列表。",
            )
        return field

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]:
        return self.adapter.list_periods(dataset_id)

    def trading_days(self, dataset_id: str) -> list[str]:
        return self.adapter.trading_days(dataset_id)

    def discover_instruments(
        self,
        dataset_id: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[str]:
        ds_id = dataset_id.strip("/")
        key = (ds_id, start_date, end_date)
        if key in self._instruments_cache:
            return list(self._instruments_cache[key])
        fn = getattr(self.adapter, "discover_instruments", None)
        if callable(fn):
            syms = list(fn(ds_id, start_date=start_date, end_date=end_date))
        else:
            meta = self.get_dataset(ds_id)
            inst_col = meta.instrument_column
            if not inst_col:
                syms = []
            else:
                seen: set[str] = set()
                for batch_df in self.adapter.read_batches(
                    meta,
                    columns=[inst_col],
                    start_date=start_date,
                    end_date=end_date,
                    batch_size=262144,
                ):
                    if inst_col in batch_df.columns and not batch_df.empty:
                        for v in batch_df[inst_col].dropna().unique().tolist():
                            seen.add(str(v))
                syms = sorted(seen)
        self._instruments_cache[key] = syms
        return list(syms)

    def summary(self) -> dict[str, Any]:
        datasets = self.list_datasets()
        sources = sorted({ds.source_type for ds in datasets})
        return {
            "adapter": self.adapter.adapter_name,
            "sources": sources,
            "dataset_count": len(datasets),
            "datasets": [ds.to_dict() for ds in datasets],
        }
