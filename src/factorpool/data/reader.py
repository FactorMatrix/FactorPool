"""Unified read-only data reader with column projection, predicate pushdown, and batch streaming."""

from __future__ import annotations

from typing import Iterator, Sequence

import pandas as pd

from .adapter import DatasetMetadata
from .catalog import DataCatalog
from .errors import ErrorCode, FactorPoolComputeError


class DataReader:
    """Read-only dataset reader enforcing schema validation and column projection across all adapters."""

    def __init__(self, catalog: DataCatalog) -> None:
        self.catalog = catalog

    def _resolve_projection(
        self,
        dataset: DatasetMetadata,
        fields: Sequence[str] | None,
    ) -> list[str] | None:
        if fields is None:
            return None
        for name in fields:
            if dataset.get_field(name) is None:
                raise FactorPoolComputeError(
                    ErrorCode.FIELD_NOT_FOUND,
                    f"数据集 {dataset.dataset_id} 中不存在字段 {name}",
                    dataset=dataset.dataset_id,
                    field_name=name,
                )
        keys: list[str] = []
        for key_col in (
            dataset.instrument_column,
            dataset.time_column,
            dataset.date_column,
            dataset.disclosed_column,
            dataset.report_period_column,
        ):
            if key_col and key_col not in keys:
                keys.append(key_col)
        for meta_col in ("is_comparative", "version_id", "report_type"):
            if dataset.get_field(meta_col) is not None and meta_col not in keys:
                keys.append(meta_col)
        return list(dict.fromkeys([*keys, *fields]))

    def read(
        self,
        dataset_id: str,
        *,
        fields: Sequence[str] | None = None,
        instruments: Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[pd.DataFrame, DatasetMetadata]:
        dataset = self.catalog.get_dataset(dataset_id)
        if start_date and end_date and end_date < start_date:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"结束日期 {end_date} 早于开始日期 {start_date}",
                dataset=dataset_id,
            )

        requested_cols = self._resolve_projection(dataset, fields)
        inst_list = list(instruments) if instruments else None
        df = self.catalog.adapter.read_range(
            dataset,
            columns=requested_cols,
            instruments=inst_list,
            start_date=start_date,
            end_date=end_date,
        )
        return df, dataset

    def read_batches(
        self,
        dataset_id: str,
        *,
        fields: Sequence[str] | None = None,
        instruments: Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        batch_size: int = 65536,
    ) -> Iterator[pd.DataFrame]:
        dataset = self.catalog.get_dataset(dataset_id)
        if start_date and end_date and end_date < start_date:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"结束日期 {end_date} 早于开始日期 {start_date}",
                dataset=dataset_id,
            )

        requested_cols = self._resolve_projection(dataset, fields)
        inst_list = list(instruments) if instruments else None
        yield from self.catalog.adapter.read_batches(
            dataset,
            columns=requested_cols,
            instruments=inst_list,
            start_date=start_date,
            end_date=end_date,
            batch_size=batch_size,
        )
