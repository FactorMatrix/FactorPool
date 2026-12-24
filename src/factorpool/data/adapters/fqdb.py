"""FreeQuantDB adapters (local Catalog v6 + Parquet without SDK, and optional fqdb SDK).

Automatically converts FQDB Catalog v6 metadata into FactorPool's universal
DatasetMetadata so upper compute layers never couple to FQDB internals.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..adapter import DataAdapter, DatasetMetadata, PeriodPackage, infer_dataset_axes
from ..errors import ErrorCode, FactorPoolComputeError
from ..semantics import FieldMetadata, FieldSemantics, classify_field_semantics
from .parquet import build_arrow_filter_expression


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


def sdk_is_available() -> bool:
    """Return True only when the optional `fqdb` Python SDK is importable."""
    try:
        import fqdb.query  # noqa: F401
        return True
    except Exception:
        return False


class FqdbLocalCatalogAdapter:
    """Read-only adapter for local FreeQuantDB Catalog v6 + Parquet (no SDK required)."""

    adapter_name = "fqdb_local_catalog"
    source_type = "fqdb_catalog"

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

    @property
    def is_configured(self) -> bool:
        return (self.catalog_root / "index.json").is_file()

    def _labels(self) -> dict[str, Any]:
        labels_path = self.catalog_root / "labels.json"
        return _load_json(labels_path) if labels_path.is_file() else {}

    def list_dataset_ids(self) -> list[str]:
        index_path = self.catalog_root / "index.json"
        if not index_path.is_file():
            return []
        root_index = _load_json(index_path)
        datasets: list[str] = []
        raw_datasets = root_index.get("datasets")
        def _norm_ds(raw: str) -> str:
            s = raw.strip("/")
            if s.endswith("/index.json"):
                s = s[: -len("/index.json")]
            return s.strip("/")

        if isinstance(raw_datasets, list):
            for entry in raw_datasets:
                if isinstance(entry, str):
                    cleaned = _norm_ds(entry)
                    if cleaned:
                        datasets.append(cleaned)
                elif isinstance(entry, dict):
                    ds_id = entry.get("dataset") or entry.get("dataset_id") or entry.get("path")
                    if ds_id:
                        cleaned = _norm_ds(str(ds_id))
                        if cleaned:
                            datasets.append(cleaned)
        elif isinstance(raw_datasets, dict):
            datasets.extend(_norm_ds(str(k)) for k in raw_datasets.keys() if _norm_ds(str(k)))
        if not datasets:
            for sub_index in self.catalog_root.rglob("index.json"):
                if sub_index == index_path:
                    continue
                rel = sub_index.parent.relative_to(self.catalog_root).as_posix()
                datasets.append(rel)
        return sorted(set(datasets))

    def has_dataset(self, dataset_id: str) -> bool:
        ds_dir = (self.catalog_root / dataset_id.strip("/")).resolve()
        return ds_dir.is_dir() and (ds_dir / "index.json").is_file()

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
        dataset_id = dataset_id.strip("/")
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
            source_type=self.source_type,
            available=(avail > 0) or (len(periods) > 0 and empty == len(periods)),
            source_uri=str(self.catalog_root),
            groups=groups,
        )
        self._dataset_cache[dataset_id] = meta_obj
        return meta_obj

    def _select_period_files(
        self,
        dataset: DatasetMetadata,
        *,
        start_date: str | None,
        end_date: str | None,
    ) -> list[Path]:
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
                hint="请先准备好缺失周期的本地 Parquet 文件后再执行计算。",
                details={"missing_periods": [p.period for p in missing]},
            )

        return [
            pkg.local_path
            for pkg in selected
            if not pkg.is_declared_empty and pkg.is_available and pkg.local_path is not None
        ]

    @staticmethod
    def _post_filter(
        df: pd.DataFrame,
        dataset: DatasetMetadata,
        *,
        instruments: list[str] | None,
        date_filter_col: str | None,
        start_date: str | None,
        end_date: str | None,
    ) -> pd.DataFrame:
        if df.empty:
            return df
        if dataset.instrument_column and instruments and dataset.instrument_column in df.columns:
            inst_set = {str(x) for x in instruments}
            mask = df[dataset.instrument_column].astype(str).isin(inst_set)
            if not bool(mask.all()):
                df = df.loc[mask]
        if date_filter_col and date_filter_col in df.columns and (start_date or end_date):
            date_strs = pd.to_datetime(df[date_filter_col]).dt.strftime("%Y-%m-%d")
            mask = pd.Series(True, index=df.index)
            if start_date:
                mask &= date_strs >= start_date
            if end_date:
                mask &= date_strs <= end_date
            if not bool(mask.all()):
                df = df.loc[mask]
        return df.reset_index(drop=True)

    def read_range(
        self,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        files = self._select_period_files(dataset, start_date=start_date, end_date=end_date)
        if not files:
            empty_cols = list(columns) if columns else [f.name for f in dataset.fields]
            return pd.DataFrame(columns=empty_cols)

        date_filter_col = (dataset.date_column or dataset.time_column) if (dataset.has_time_axis and not dataset.is_financial) else None
        try:
            arrow_ds = ds.dataset([str(p) for p in files], format="parquet")
            schema = arrow_ds.schema
            proj_cols = [c for c in columns if c in schema.names] if columns else None
            filter_expr = build_arrow_filter_expression(
                schema,
                instrument_col=dataset.instrument_column,
                instruments=instruments,
                date_col=date_filter_col,
                start_date=start_date,
                end_date=end_date,
            )
            table = arrow_ds.to_table(columns=proj_cols, filter=filter_expr)
        except FactorPoolComputeError:
            raise
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"Parquet 数据包损坏或读取失败: {dataset.dataset_id}",
                dataset=dataset.dataset_id,
                hint=f"请校验本地 Parquet 文件完整性。底层错误: {exc}",
            ) from exc

        if table.num_rows == 0:
            empty_cols = proj_cols or [f.name for f in dataset.fields]
            return pd.DataFrame(columns=empty_cols)

        df = table.to_pandas()
        return self._post_filter(
            df,
            dataset,
            instruments=instruments,
            date_filter_col=date_filter_col,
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
        files = self._select_period_files(dataset, start_date=start_date, end_date=end_date)
        if not files:
            return
        date_filter_col = (dataset.date_column or dataset.time_column) if (dataset.has_time_axis and not dataset.is_financial) else None
        try:
            arrow_ds = ds.dataset([str(p) for p in files], format="parquet")
            schema = arrow_ds.schema
            proj_cols = [c for c in columns if c in schema.names] if columns else None
            filter_expr = build_arrow_filter_expression(
                schema,
                instrument_col=dataset.instrument_column,
                instruments=instruments,
                date_col=date_filter_col,
                start_date=start_date,
                end_date=end_date,
            )
            scanner = arrow_ds.scanner(
                columns=proj_cols,
                filter=filter_expr,
                batch_size=max(1, batch_size),
            )
            for batch in scanner.to_batches():
                if batch.num_rows == 0:
                    continue
                df = self._post_filter(
                    batch.to_pandas(),
                    dataset,
                    instruments=instruments,
                    date_filter_col=date_filter_col,
                    start_date=start_date,
                    end_date=end_date,
                )
                if not df.empty:
                    yield df
        except FactorPoolComputeError:
            raise
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"Parquet 批量读取失败: {dataset.dataset_id}",
                dataset=dataset.dataset_id,
                hint=str(exc),
            ) from exc


class FqdbSdkAdapter:
    """Optional adapter delegating catalog discovery and reads to the `fqdb` Python SDK."""

    adapter_name = "fqdb_sdk"
    source_type = "fqdb_sdk"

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
                "未安装可选的 fqdb Python SDK",
                hint="FactorPool 不强制依赖 fqdb SDK，可直接配置本地 Catalog/Parquet 目录或注册自定义 Parquet 文件。",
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
                ds_name = item.get("dataset_id") or item.get("dataset") or item.get("scope")
                freq = item.get("frequency")
                if ds_name:
                    ids.append(f"{ds_name}/{freq}" if freq and len(ds_name.split("/")) == 3 else ds_name)
        return sorted(set(ids))

    def has_dataset(self, dataset_id: str) -> bool:
        return dataset_id.strip("/") in set(self.list_dataset_ids())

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
        axes = infer_dataset_axes(dataset_id, list(raw_fields.keys()), frequency)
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
            source_type=self.source_type,
            available=True,
            source_uri=self.data_dir,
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
                    f"本地缺少所需数据包（已禁止自动下载）: {msg}",
                    dataset=dataset.dataset_id,
                    hint="请先准备好本地周期数据包后再重试。",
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
        df = self.read_range(
            dataset,
            columns=columns,
            instruments=instruments,
            start_date=start_date,
            end_date=end_date,
        )
        step = max(1, batch_size)
        for start in range(0, len(df), step):
            chunk = df.iloc[start : start + step].reset_index(drop=True)
            if not chunk.empty:
                yield chunk


def create_fqdb_adapter(
    catalog_root: str | Path | None = None,
    data_root: str | Path | None = None,
    *,
    mode: str = "auto",
    semantics_overrides: dict[str, FieldSemantics] | None = None,
) -> DataAdapter:
    """Create an FQDB adapter: local Catalog v6 by default (no SDK required), or optional SDK."""
    resolved_mode = (mode or os.environ.get("FACTORPOOL_DATA_ADAPTER", "auto")).lower()
    if resolved_mode == "sdk":
        return FqdbSdkAdapter(data_dir=data_root, semantics_overrides=semantics_overrides)
    if resolved_mode == "local":
        return FqdbLocalCatalogAdapter(
            catalog_root=catalog_root,
            data_root=data_root,
            semantics_overrides=semantics_overrides,
        )
    if catalog_root is None and sdk_is_available():
        return FqdbSdkAdapter(data_dir=data_root, semantics_overrides=semantics_overrides)
    return FqdbLocalCatalogAdapter(
        catalog_root=catalog_root,
        data_root=data_root,
        semantics_overrides=semantics_overrides,
    )
