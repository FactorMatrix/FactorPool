"""Unified FQDB data access layer: raw query, PIT financial query, and explicit multi-dataset alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Sequence

import pandas as pd

from .catalog import AvailabilityReport, DatasetDescriptor, FQDBCatalog, _parse_iso_date
from .errors import ErrorCode, FactorPoolComputeError


@dataclass(frozen=True)
class QueryCoverage:
    """Metadata describing actual data sources, coverage, and missingness."""

    datasets: tuple[str, ...]
    requested_start: str | None
    requested_end: str | None
    actual_start: str | None
    actual_end: str | None
    row_count: int
    availability: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "datasets": list(self.datasets),
            "requested_range": {"start_date": self.requested_start, "end_date": self.requested_end},
            "actual_range": {"start_date": self.actual_start, "end_date": self.actual_end},
            "row_count": self.row_count,
            "availability": self.availability,
            "warnings": list(self.warnings),
        }


class FQDBDataAccess:
    """Unified read-only data access layer built on top of FQDBCatalog."""

    def __init__(self, catalog: FQDBCatalog) -> None:
        self.catalog = catalog

    def list_datasets(self) -> list[dict[str, Any]]:
        return [ds.to_summary_dict() for ds in self.catalog.list_datasets()]

    def get_dataset(self, dataset_id: str) -> DatasetDescriptor:
        return self.catalog.get_dataset(dataset_id)

    def list_fields(self, dataset_id: str) -> list[dict[str, Any]]:
        ds = self.catalog.get_dataset(dataset_id)
        return [meta.to_dict() for meta in ds.fields.values()]

    def check_availability(
        self,
        dataset_id: str,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> AvailabilityReport:
        return self.catalog.check_availability(dataset_id, start_date, end_date)

    def query_raw(
        self,
        dataset_id: str,
        *,
        fields: Sequence[str] | None = None,
        instruments: Sequence[str] | None = None,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[pd.DataFrame, QueryCoverage]:
        """Query raw records with column projection and optional pagination."""
        ds = self.catalog.get_dataset(dataset_id)
        if offset < 0 or (limit is not None and limit < 0):
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"无效的分页参数: offset={offset}, limit={limit}",
                dataset=dataset_id,
            )
        if instruments and not ds.instrument_column:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"数据集 {dataset_id} 为无标的数据集，不支持按标的过滤",
                dataset=dataset_id,
            )

        columns: list[str] | None = None
        if fields is not None:
            columns = []
            if ds.instrument_column and ds.instrument_column not in fields:
                columns.append(ds.instrument_column)
            if ds.time_column and ds.time_column not in fields:
                columns.append(ds.time_column)
            columns.extend(fields)
            columns = list(dict.fromkeys(columns))

        df, avail = self.catalog.read_parquet_packages(
            dataset_id,
            columns=columns,
            instruments=list(instruments) if instruments else None,
            start_date=start_date,
            end_date=end_date,
        )

        sort_cols = [c for c in (ds.instrument_column, ds.time_column) if c and c in df.columns]
        if sort_cols and not df.empty:
            df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        if offset or limit is not None:
            end_idx = None if limit is None else offset + limit
            df = df.iloc[offset:end_idx].reset_index(drop=True)

        actual_start, actual_end = _extract_date_bounds(df, ds.time_column)
        coverage = QueryCoverage(
            datasets=(dataset_id,),
            requested_start=_fmt_date(start_date),
            requested_end=_fmt_date(end_date),
            actual_start=actual_start,
            actual_end=actual_end,
            row_count=len(df),
            availability={dataset_id: avail.to_dict()},
        )
        return df, coverage

    def query_pit_statements(
        self,
        dataset_id: str,
        *,
        fields: Sequence[str],
        instruments: Sequence[str] | None = None,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
        lookback_days: int = 365 * 6,
        strict_pit: bool = True,
    ) -> tuple[pd.DataFrame, AvailabilityReport]:
        """Read financial statements with automatic lookback for PIT evaluation.

        Keeps `report_period_end`, `disclosed_on`, `is_comparative`, and `version_id`
        so downstream PIT resolvers never confuse disclosure date with report period.
        """
        ds = self.catalog.get_dataset(dataset_id)
        if not ds.has_pit_metadata:
            if strict_pit:
                raise FactorPoolComputeError(
                    ErrorCode.PIT_UNAVAILABLE,
                    f"数据集 {dataset_id} 缺少 PIT 必需元数据（report_period_end / disclosed_on）",
                    dataset=dataset_id,
                    hint="请使用包含公告日期和报告期的财务报表数据集，或关闭严格 PIT 模式仅作原始查询",
                )

        required_meta = [
            c
            for c in (
                ds.instrument_column,
                "report_period_end",
                "disclosed_on",
                "is_comparative",
                "version_id",
            )
            if c and c in ds.fields
        ]
        cols = list(dict.fromkeys([*required_meta, *fields]))

        req_start = _parse_iso_date(start_date)
        req_end = _parse_iso_date(end_date)
        fetch_start = (req_start - timedelta(days=lookback_days)) if req_start else None
        if fetch_start and ds.provided_start and fetch_start < ds.provided_start:
            fetch_start = ds.provided_start

        df, avail = self.catalog.read_parquet_packages(
            dataset_id,
            columns=cols,
            instruments=list(instruments) if instruments else None,
            start_date=fetch_start,
            end_date=req_end,
        )
        return df, avail

    def align_datasets(
        self,
        primary_df: pd.DataFrame,
        secondary_df: pd.DataFrame,
        *,
        join_keys: Sequence[str],
        how: str = "left",
        primary_dataset: str,
        secondary_dataset: str,
        allow_many_to_many: bool = False,
    ) -> pd.DataFrame:
        """Explicitly align two datasets with duplicate-key and ambiguous-column checks."""
        if not join_keys:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIGNMENT,
                "多数据集关联必须显式指定关联键",
                dataset=secondary_dataset,
            )
        for key in join_keys:
            if key not in primary_df.columns or key not in secondary_df.columns:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_ALIGNMENT,
                    f"关联键 {key} 在主数据集 ({primary_dataset}) 或副数据集 ({secondary_dataset}) 中缺失",
                    dataset=secondary_dataset,
                    field_name=key,
                )

        overlap = [c for c in secondary_df.columns if c in primary_df.columns and c not in join_keys]
        if overlap:
            raise FactorPoolComputeError(
                ErrorCode.AMBIGUOUS_FIELD,
                f"多数据集关联存在同名冲突字段: {', '.join(overlap)}",
                dataset=secondary_dataset,
                field_name=overlap[0],
                hint="请通过数据集限定或显式别名消除同名字段歧义",
            )

        if not allow_many_to_many and not secondary_df.empty:
            if secondary_df.duplicated(subset=list(join_keys)).any():
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_ALIGNMENT,
                    f"副数据集 {secondary_dataset} 在关联键 {list(join_keys)} 上存在同键多记录，禁止无条件 join",
                    dataset=secondary_dataset,
                    hint="事件/公告/修订表需先按 PIT 或明确聚合规则归约后再关联",
                )

        return primary_df.merge(secondary_df, on=list(join_keys), how=how, sort=False)


def _fmt_date(value: str | date | None) -> str | None:
    parsed = _parse_iso_date(value)
    return parsed.isoformat() if parsed else None


def _extract_date_bounds(df: pd.DataFrame, time_col: str | None) -> tuple[str | None, str | None]:
    if df.empty or not time_col or time_col not in df.columns:
        return None, None
    valid = pd.to_datetime(df[time_col], errors="coerce").dropna()
    if valid.empty:
        return None, None
    return valid.min().date().isoformat(), valid.max().date().isoformat()
