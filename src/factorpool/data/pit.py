"""Point-in-Time (PIT) financial statement loader and version resolver."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from .errors import ErrorCode, FactorPoolComputeError
from .adapter import DatasetMetadata
from .reader import DataReader


class PitStatementLoader:
    """Loads financial statements strictly enforcing PIT disclosure and revision isolation."""

    def __init__(self, reader: DataReader) -> None:
        self.reader = reader

    def load_statements(
        self,
        dataset_id: str,
        *,
        fields: Sequence[str],
        instruments: Sequence[str] | None = None,
        history_start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[pd.DataFrame, DatasetMetadata]:
        df, dataset = self.reader.read(
            dataset_id,
            fields=fields,
            instruments=instruments,
            start_date=history_start_date,
            end_date=end_date,
        )
        if not dataset.disclosed_column or not dataset.report_period_column:
            raise FactorPoolComputeError(
                ErrorCode.PIT_UNAVAILABLE,
                f"数据集 {dataset_id} 缺少 PIT 所需的公告日或报告期字段",
                dataset=dataset_id,
                hint="财务 PIT 计算要求数据集具备 disclosed_on 与 report_period_end 字段。",
            )
        if df.empty:
            return df, dataset

        work = df.copy()
        if "is_comparative" in work.columns:
            work = work[work["is_comparative"].fillna(False) == False]  # noqa: E712

        work["_disclosed_dt"] = pd.to_datetime(work[dataset.disclosed_column], errors="coerce")
        work["_report_dt"] = pd.to_datetime(work[dataset.report_period_column], errors="coerce")
        work = work.dropna(subset=["_disclosed_dt", "_report_dt"])

        if end_date:
            work = work[work["_disclosed_dt"] <= pd.Timestamp(end_date)]
        if history_start_date:
            work = work[work["_report_dt"] >= pd.Timestamp(history_start_date)]

        sort_cols = []
        if dataset.instrument_column and dataset.instrument_column in work.columns:
            sort_cols.append(dataset.instrument_column)
        sort_cols.extend(["_report_dt", "_disclosed_dt"])
        if "version_id" in work.columns:
            sort_cols.append("version_id")
        work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        return work, dataset

    @staticmethod
    def latest_visible_by_period(
        statements: pd.DataFrame,
        *,
        as_of_date: pd.Timestamp,
        field_name: str,
    ) -> dict[pd.Timestamp, float | None]:
        """Return latest disclosed value per report_period_end strictly <= as_of_date."""
        visible = statements[statements["_disclosed_dt"] <= as_of_date]
        if visible.empty:
            return {}
        # Statements are already sorted by (_report_dt, _disclosed_dt, version_id)
        deduped = visible.drop_duplicates(subset=["_report_dt"], keep="last")
        result: dict[pd.Timestamp, float | None] = {}
        for rdt, val in zip(deduped["_report_dt"].tolist(), deduped[field_name].tolist()):
            result[pd.Timestamp(rdt)] = None if pd.isna(val) else float(val)
        return result
