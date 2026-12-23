"""Official FreeQuantDB Python SDK adapter (reuses fqdb.query / fqdb.api)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from ..errors import ErrorCode, FactorPoolComputeError
from ..semantics import FieldMetadata, FieldSemantics, classify_field_semantics
from .adapter import DatasetMetadata, PeriodPackage, infer_dataset_axes


def sdk_is_available() -> bool:
    """Return True only when the official `fqdb` Python SDK is importable."""
    try:
        import fqdb.query  # noqa: F401
        return True
    except Exception:
        return False


class FqdbSdkAdapter:
    """Adapter that delegates catalog discovery and local reads to the official `fqdb` SDK."""

    adapter_name = "fqdb_sdk"

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        semantics_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        self.data_dir = str(Path(data_dir).expanduser().resolve()) if data_dir else None
        self.semantics_overrides = semantics_overrides or {}

    def _import_fqdb(self):
        try:
            from fqdb import query as fqdb_query
            return fqdb_query
        except ImportError as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                "未安装官方 fqdb Python SDK",
                hint="请安装 fqdb 包，或显式配置 FQDB_CATALOG_ROOT / FQDB_DATA_ROOT 使用本地 Catalog v6 适配器。",
            ) from exc

    def list_dataset_ids(self) -> list[str]:
        fqdb_query = self._import_fqdb()
        try:
            items = fqdb_query.list_datasets(data_dir=self.data_dir)
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"通过 FQDB SDK 获取数据集列表失败: {exc}",
            ) from exc
        ids: list[str] = []
        for item in items or []:
            if isinstance(item, str):
                ids.append(item)
            elif isinstance(item, dict):
                ds = item.get("dataset_id") or item.get("dataset") or item.get("scope")
                freq = item.get("frequency")
                if ds:
                    ids.append(f"{ds}/{freq}" if freq and len(ds.split("/")) == 3 else ds)
        return sorted(set(ids))

    @lru_cache(maxsize=128)
    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        fqdb_query = self._import_fqdb()
        try:
            schema = fqdb_query.dataset_schema(dataset_id, data_dir=self.data_dir)
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATASET_NOT_FOUND,
                f"无法通过 FQDB SDK 读取数据集元数据: {dataset_id}",
                dataset=dataset_id,
                hint=str(exc),
            ) from exc
        parts = dataset_id.split("/")
        market = parts[0] if len(parts) > 0 else "unknown"
        asset = parts[1] if len(parts) > 1 else "unknown"
        category = parts[2] if len(parts) > 2 else "unknown"
        frequency = parts[3] if len(parts) > 3 else str(schema.get("frequency") or "static")
        raw_fields = schema.get("fields") or {}
        if isinstance(raw_fields, list):
            raw_fields = {f["name"]: f for f in raw_fields if isinstance(f, dict) and "name" in f}
        field_names = list(raw_fields.keys())
        axes = infer_dataset_axes(dataset_id, field_names, frequency)
        groups = {
            k: (v.get("label", k) if isinstance(v, dict) else str(v))
            for k, v in (schema.get("groups") or {}).items()
        }
        fields: list[FieldMetadata] = []
        for name, meta in raw_fields.items():
            meta_dict = meta if isinstance(meta, dict) else {"type": str(meta)}
            sem = classify_field_semantics(
                dataset_id,
                name,
                meta_dict,
                is_financial_dataset=axes["is_financial"],
                overrides=self.semantics_overrides,
            )
            group_key = meta_dict.get("group")
            fields.append(
                FieldMetadata(
                    name=name,
                    data_type=str(meta_dict.get("type") or "unknown"),
                    description=str(meta_dict.get("description") or ""),
                    nullable=bool(meta_dict.get("nullable", True)),
                    unit=meta_dict.get("unit"),
                    group=group_key,
                    group_label=groups.get(group_key) if group_key else None,
                    logical_type=meta_dict.get("logical_type"),
                    semantics=sem,
                )
            )
        return DatasetMetadata(
            dataset_id=dataset_id,
            market=market,
            asset=asset,
            category=category,
            frequency=frequency,
            title=str(schema.get("title") or dataset_id),
            schema_version=int(schema.get("schema_version") or 6),
            fields=tuple(fields),
            instrument_column=axes["instrument_column"],
            time_column=axes["time_column"],
            date_column=axes["date_column"],
            disclosed_column=axes["disclosed_column"],
            report_period_column=axes["report_period_column"],
            is_financial=axes["is_financial"],
            is_event=axes["is_event"],
            is_intraday=axes["is_intraday"],
            has_instrument=axes["has_instrument"],
            has_time_axis=axes["has_time_axis"],
            period_kind=schema.get("period_kind"),
            start_date=schema.get("start_date"),
            end_date=schema.get("end_date"),
            total_periods=int(schema.get("total_periods") or 0),
            available_periods=int(schema.get("available_periods") or 0),
            empty_periods=int(schema.get("empty_periods") or 0),
            missing_periods=int(schema.get("missing_periods") or 0),
            groups=groups,
        )

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]:
        return []

    def trading_days(self, dataset_id: str) -> list[str]:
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
        fqdb_query = self._import_fqdb()
        try:
            frame = fqdb_query.load(
                dataset.dataset_id,
                start=start_date,
                end=end_date,
                instruments=instruments,
                fields=columns,
                data_dir=self.data_dir,
                auto_download=False,
            )
        except Exception as exc:
            msg = str(exc)
            if "missing" in msg.lower() or "not found" in msg.lower() or "not downloaded" in msg.lower():
                raise FactorPoolComputeError(
                    ErrorCode.DATA_NOT_AVAILABLE,
                    f"本地缺少所需 FQDB 数据包（已禁止自动下载）: {msg}",
                    dataset=dataset.dataset_id,
                    hint="请先通过 FreeQuantDB 下载对应周期数据包后重试。",
                ) from exc
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"通过 FQDB SDK 读取数据失败: {msg}",
                dataset=dataset.dataset_id,
            ) from exc
        if columns:
            keep = [c for c in columns if c in frame.columns]
            frame = frame[keep]
        return frame.reset_index(drop=True)
