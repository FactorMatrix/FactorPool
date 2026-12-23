"""Unified dataset and field discovery built on top of the FQDB adapter protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ErrorCode, FactorPoolComputeError
from .fqdb import DatasetMetadata, FqdbAdapter, PeriodPackage, create_adapter
from .semantics import FieldMetadata, FieldSemantics


class DataCatalog:
    """High-level catalog discovery API decoupled from underlying FQDB storage formats."""

    def __init__(
        self,
        catalog_root: str | Path | None = None,
        data_root: str | Path | None = None,
        *,
        adapter: FqdbAdapter | None = None,
        adapter_mode: str = "auto",
        semantics_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        self.adapter: FqdbAdapter = adapter or create_adapter(
            catalog_root=catalog_root,
            data_root=data_root,
            mode=adapter_mode,
            semantics_overrides=semantics_overrides,
        )

    def list_dataset_ids(self) -> list[str]:
        return self.adapter.list_dataset_ids()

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

    def summary(self) -> dict[str, Any]:
        datasets = self.list_datasets()
        return {
            "adapter": self.adapter.adapter_name,
            "dataset_count": len(datasets),
            "datasets": [ds.to_dict() for ds in datasets],
        }
