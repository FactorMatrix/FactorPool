"""Local FreeQuantDB Catalog v6 adapter with PyArrow predicate pushdown and caching."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import ErrorCode, FactorPoolComputeError
from ..semantics import FieldMetadata, FieldSemantics, classify_field_semantics
from .adapter import DatasetMetadata, PeriodPackage, infer_dataset_axes


@lru_cache(maxsize=2048)
def _read_json_cached(path_str: str, mtime_ns: int) -> Any:
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception as exc:
        raise FactorPoolComputeError(
            ErrorCode.DATA_READ_ERROR,
            f"无法解析 Catalog JSON 文件: {Path(path_str).name}",
            hint=str(exc),
        ) from exc


def _load_json(path: Path) -> Any:
    stat = path.stat()
    return _read_json_cached(str(path), stat.st_mtime_ns)


class LocalCatalogV6Adapter:
    """Read-only adapter for local FreeQuantDB Catalog v6 + Parquet data directories."""

    adapter_name = "local_catalog_v6"

    def __init__(
        self,
        catalog_root: str | Path | None = None,
        data_root: str | Path | None = None,
        *,
        semantics_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        cat_env = os.environ.get("FQDB_CATALOG_ROOT")
        data_env = os.environ.get("FQDB_DATA_ROOT")
        resolved_cat = Path(catalog_root or cat_env or "catalog").expanduser().resolve()
        if data_root or data_env:
            resolved_data = Path(data_root or data_env).expanduser().resolve()
        else:
            resolved_data = resolved_cat.parent / "data"
        self.catalog_root = resolved_cat
        self.data_root = resolved_data
        self.semantics_overrides = semantics_overrides or {}
        self._dataset_cache: dict[str, DatasetMetadata] = {}
        self._period_cache: dict[str, list[PeriodPackage]] = {}

    def _labels(self) -> dict[str, Any]:
        labels_path = self.catalog_root / "labels.json"
        return _load_json(labels_path) if labels_path.is_file() else {}

    def list_dataset_ids(self) -> list[str]:
        index_path = self.catalog_root / "index.json"
        if not index_path.is_file():
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                f"未找到 FQDB Catalog 根索引: {index_path}",
                hint="请检查 FQDB_CATALOG_ROOT 是否指向有效的 FreeQuantDB catalog 目录。",
            )
        root_index = _load_json(index_path)
        datasets: list[str] = []
        raw_datasets = root_index.get("datasets")
        if isinstance(raw_datasets, list):
            for entry in raw_datasets:
                if isinstance(entry, str):
                    datasets.append(entry.strip("/"))
                elif isinstance(entry, dict):
                    ds_id = entry.get("dataset") or entry.get("dataset_id") or entry.get("path")
                    if ds_id:
                        datasets.append(str(ds_id).strip("/"))
        elif isinstance(raw_datasets, dict):
            datasets.extend(str(k).strip("/") for k in raw_datasets.keys())
        if not datasets:
            for sub_index in self.catalog_root.rglob("index.json"):
                if sub_index == index_path:
                    continue
                rel = sub_index.parent.relative_to(self.catalog_root).as_posix()
                datasets.append(rel)
        return sorted(set(datasets))

    def _dataset_dir(self, dataset_id: str) -> Path:
        ds_dir = (self.catalog_root / dataset_id.strip("/")).resolve()
        if not ds_dir.is_dir() or not (ds_dir / "index.json").is_file():
            raise FactorPoolComputeError(
                ErrorCode.DATASET_NOT_FOUND,
                f"数据集不存在: {dataset_id}",
                dataset=dataset_id,
                hint="请通过 catalog 接口查看当前已发现的数据集列表。",
            )
        return ds_dir

    def _resolve_local_parquet(self, dataset_id: str, rel_file: str | None) -> Path | None:
        if not rel_file:
            return None
        candidates = [
            self.data_root / rel_file,
            self.data_root / dataset_id / rel_file,
            self.catalog_root.parent / rel_file,
            self.catalog_root / dataset_id / rel_file,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return self.data_root / rel_file

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]:
        if dataset_id in self._period_cache:
            return self._period_cache[dataset_id]
        ds_dir = self._dataset_dir(dataset_id)
        ds_index = _load_json(ds_dir / "index.json")
        raw_periods = ds_index.get("periods") or ds_index.get("packages") or ds_index.get("entries") or []
        packages: list[PeriodPackage] = []
        for entry in raw_periods:
            if isinstance(entry, str):
                manifest_path = ds_dir / entry
                manifest = _load_json(manifest_path) if manifest_path.is_file() else {"file": entry}
                period_id = Path(entry).stem.replace(".parquet", "")
            elif isinstance(entry, dict):
                manifest_rel = entry.get("manifest")
                manifest = dict(entry)
                if manifest_rel and (ds_dir / manifest_rel).is_file():
                    manifest = {**_load_json(ds_dir / manifest_rel), **manifest}
                period_id = str(entry.get("period") or entry.get("id") or manifest.get("period") or "")
            else:
                continue

            rel_file = manifest.get("file") or manifest.get("parquet") or manifest.get("path")
            rows = manifest.get("rows")
            trading_days = tuple(str(d) for d in (manifest.get("trading_days") or []))
            is_declared_empty = (rows == 0) or (manifest.get("empty") is True)
            local_path = self._resolve_local_parquet(dataset_id, rel_file)
            is_available = bool(local_path and local_path.is_file())
            start_d = manifest.get("start_date") or (trading_days[0] if trading_days else None)
            end_d = manifest.get("end_date") or (trading_days[-1] if trading_days else None)
            packages.append(
                PeriodPackage(
                    dataset_id=dataset_id,
                    period=period_id,
                    period_kind=str(manifest.get("period_kind") or ds_index.get("period_kind") or "period"),
                    start_date=str(start_d) if start_d else None,
                    end_date=str(end_d) if end_d else None,
                    relative_file=str(rel_file) if rel_file else None,
                    rows=int(rows) if rows is not None else None,
                    complete=bool(manifest.get("complete", True)),
                    trading_days=trading_days,
                    local_path=local_path,
                    is_available=is_available,
                    is_declared_empty=is_declared_empty,
                )
            )
        if not packages:
            for meta_file in sorted(ds_dir.glob("*.parquet.json")):
                manifest = _load_json(meta_file)
                rel_file = manifest.get("file") or meta_file.name[:-5]
                rows = manifest.get("rows")
                trading_days = tuple(str(d) for d in (manifest.get("trading_days") or []))
                local_path = self._resolve_local_parquet(dataset_id, rel_file)
                packages.append(
                    PeriodPackage(
                        dataset_id=dataset_id,
                        period=str(manifest.get("period") or meta_file.name.replace(".parquet.json", "")),
                        period_kind=str(manifest.get("period_kind") or ds_index.get("period_kind") or "period"),
                        start_date=manifest.get("start_date") or (trading_days[0] if trading_days else None),
                        end_date=manifest.get("end_date") or (trading_days[-1] if trading_days else None),
                        relative_file=str(rel_file),
                        rows=int(rows) if rows is not None else None,
                        complete=bool(manifest.get("complete", True)),
                        trading_days=trading_days,
                        local_path=local_path,
                        is_available=bool(local_path and local_path.is_file()),
                        is_declared_empty=(rows == 0) or (manifest.get("empty") is True),
                    )
                )
        self._period_cache[dataset_id] = packages
        return packages

    def trading_days(self, dataset_id: str) -> list[str]:
        days: set[str] = set()
        for pkg in self.list_periods(dataset_id):
            days.update(pkg.trading_days)
        return sorted(days)

    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        dataset_id = dataset_id.strip("/")
        if dataset_id in self._dataset_cache:
            return self._dataset_cache[dataset_id]
        ds_dir = self._dataset_dir(dataset_id)
        ds_index = _load_json(ds_dir / "index.json")
        schema_path = ds_dir / "schema.json"
        schema_doc = _load_json(schema_path) if schema_path.is_file() else {}
        root_index = _load_json(self.catalog_root / "index.json")
        schema_version = int(root_index.get("schema_version") or ds_index.get("schema_version") or 6)

        parts = dataset_id.split("/")
        market = parts[0] if len(parts) > 0 else "unknown"
        asset = parts[1] if len(parts) > 1 else "unknown"
        category = parts[2] if len(parts) > 2 else "unknown"
        frequency = parts[3] if len(parts) > 3 else str(ds_index.get("frequency") or "static")

        raw_fields = schema_doc.get("fields")
        if isinstance(raw_fields, list):
            raw_fields = {item["name"]: item for item in raw_fields if isinstance(item, dict) and "name" in item}
        elif not isinstance(raw_fields, dict):
            raw_fields = {name: {"type": "unknown"} for name in (ds_index.get("fields") or [])}

        groups = {
            k: (v.get("label", k) if isinstance(v, dict) else str(v))
            for k, v in (schema_doc.get("groups") or {}).items()
        }
        axes = infer_dataset_axes(dataset_id, list(raw_fields.keys()), frequency)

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

        periods = self.list_periods(dataset_id)
        avail = sum(1 for p in periods if p.is_available)
        empty = sum(1 for p in periods if p.is_declared_empty)
        missing = sum(1 for p in periods if not p.is_available and not p.is_declared_empty)
        starts = [p.start_date for p in periods if p.start_date]
        ends = [p.end_date for p in periods if p.end_date]

        labels = self._labels()
        title = str(
            ds_index.get("title")
            or schema_doc.get("title")
            or labels.get(dataset_id)
            or dataset_id
        )

        meta_obj = DatasetMetadata(
            dataset_id=dataset_id,
            market=market,
            asset=asset,
            category=category,
            frequency=frequency,
            title=title,
            schema_version=schema_version,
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
            period_kind=ds_index.get("period_kind"),
            start_date=min(starts) if starts else None,
            end_date=max(ends) if ends else None,
            total_periods=len(periods),
            available_periods=avail,
            empty_periods=empty,
            missing_periods=missing,
            groups=groups,
        )
        self._dataset_cache[dataset_id] = meta_obj
        return meta_obj

    @staticmethod
    def _build_parquet_filters(
        schema: pa.Schema,
        *,
        instrument_col: str | None,
        instruments: list[str] | None,
        date_col: str | None,
        start_date: str | None,
        end_date: str | None,
    ) -> list[tuple[str, str, Any]] | None:
        """Build PyArrow Parquet predicate-pushdown filters matching physical Arrow types."""
        filters: list[tuple[str, str, Any]] = []
        if instrument_col and instruments and instrument_col in schema.names:
            filters.append((instrument_col, "in", list(instruments)))
        if date_col and date_col in schema.names and (start_date or end_date):
            arrow_type = schema.field(date_col).type
            if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
                if start_date:
                    filters.append((date_col, ">=", start_date))
                if end_date:
                    filters.append((date_col, "<=", end_date))
            elif pa.types.is_date(arrow_type):
                if start_date:
                    filters.append((date_col, ">=", pd.Timestamp(start_date).date()))
                if end_date:
                    filters.append((date_col, "<=", pd.Timestamp(end_date).date()))
            elif pa.types.is_timestamp(arrow_type):
                if start_date:
                    filters.append((date_col, ">=", pd.Timestamp(start_date)))
                if end_date:
                    filters.append((date_col, "<=", pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)))
        return filters or None

    def read_range(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        periods = self.list_periods(dataset.dataset_id)
        selected: list[PeriodPackage] = []
        for pkg in periods:
            if start_date and pkg.end_date and pkg.end_date < start_date:
                continue
            if end_date and pkg.start_date and pkg.start_date > end_date:
                continue
            selected.append(pkg)

        if not selected and not periods:
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                f"数据集 {dataset.dataset_id} 未声明任何可用周期包",
                dataset=dataset.dataset_id,
            )

        missing = [p for p in selected if not p.is_available and not p.is_declared_empty]
        if missing:
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                f"本地缺少 {len(missing)} 个周期的数据包（已禁止自动下载）: {', '.join(p.period for p in missing[:5])}",
                dataset=dataset.dataset_id,
                hint="请先使用 FreeQuantDB 同步缺失周期数据包后再执行计算。",
                details={"missing_periods": [p.period for p in missing]},
            )

        frames: list[pd.DataFrame] = []
        date_filter_col = dataset.date_column if (dataset.has_time_axis and not dataset.is_financial) else None
        for pkg in selected:
            if pkg.is_declared_empty or not pkg.is_available or pkg.local_path is None:
                continue
            try:
                pf_schema = pq.read_schema(pkg.local_path)
                proj_cols = [c for c in columns if c in pf_schema.names] if columns else None
                pa_filters = self._build_parquet_filters(
                    pf_schema,
                    instrument_col=dataset.instrument_column,
                    instruments=instruments,
                    date_col=date_filter_col,
                    start_date=start_date,
                    end_date=end_date,
                )
                table = pq.read_table(pkg.local_path, columns=proj_cols, filters=pa_filters)
                frames.append(table.to_pandas())
            except FactorPoolComputeError:
                raise
            except Exception as exc:
                raise FactorPoolComputeError(
                    ErrorCode.DATA_READ_ERROR,
                    f"Parquet 数据包损坏或读取失败: {pkg.local_path.name}",
                    dataset=dataset.dataset_id,
                    hint=f"请校验或重新下载该周期文件。底层错误: {exc}",
                ) from exc

        if not frames:
            empty_cols = list(columns) if columns else [f.name for f in dataset.fields]
            return pd.DataFrame(columns=empty_cols)

        df = pd.concat(frames, ignore_index=True)
        # Final safety guard for string/date formatting edge cases after pushdown
        if dataset.instrument_column and instruments and dataset.instrument_column in df.columns:
            df = df[df[dataset.instrument_column].astype(str).isin(set(instruments))]
        if date_filter_col and date_filter_col in df.columns and (start_date or end_date):
            date_strs = pd.to_datetime(df[date_filter_col]).dt.strftime("%Y-%m-%d")
            if start_date:
                df = df[date_strs >= start_date]
            if end_date:
                df = df[date_strs <= end_date]
        return df.reset_index(drop=True)
