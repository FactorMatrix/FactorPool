"""Direct FreeQuantDB Catalog v6 reader and local Parquet package resolver."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from .errors import ErrorCode, FactorPoolComputeError
from .semantics import FieldMetadata, FieldSemantics, classify_field_semantics


def _parse_iso_date(value: str | date | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text[:10])


@dataclass(frozen=True)
class PackageDescriptor:
    """Single Parquet package declared in FQDB Catalog v6."""

    dataset_id: str
    rel_meta_path: str
    rel_parquet_path: str
    start_date: date | None
    end_date: date | None
    rows: int | None
    instruments: int | None
    data_days: int | None
    size_bytes: int | None
    sha256: str | None
    daily_rows: dict[str, int] = field(default_factory=dict)

    @property
    def is_declared_empty(self) -> bool:
        return self.rows == 0

    def overlaps(self, start: date | None, end: date | None) -> bool:
        if self.start_date is None and self.end_date is None:
            return True
        if start is not None and self.end_date is not None and self.end_date < start:
            return False
        if end is not None and self.start_date is not None and self.start_date > end:
            return False
        return True

    def has_nonzero_rows_in_range(self, start: date | None, end: date | None) -> bool:
        if self.rows == 0:
            return False
        if not self.daily_rows or (start is None and end is None):
            return True
        for day_str, count in self.daily_rows.items():
            d = _parse_iso_date(day_str)
            if d is None:
                continue
            if start is not None and d < start:
                continue
            if end is not None and d > end:
                continue
            if count > 0:
                return True
        return False


@dataclass(frozen=True)
class DatasetDescriptor:
    """Metadata for a single FQDB dataset."""

    dataset_id: str
    name: str
    market: str | None
    asset: str | None
    data_type: str | None
    frequency: str | None
    kind: str | None
    instrument_column: str | None
    time_column: str | None
    provided_start: date | None
    provided_end: date | None
    period_states: dict[str, int]
    groups: dict[str, str]
    fields: dict[str, FieldMetadata]
    packages: tuple[PackageDescriptor, ...]
    has_schema: bool
    labels: dict[str, str] = field(default_factory=dict)

    @property
    def is_financial_statement(self) -> bool:
        return (
            self.data_type == "finance"
            or self.frequency == "statement"
            or "report_period_end" in self.fields
        )

    @property
    def has_pit_metadata(self) -> bool:
        return "report_period_end" in self.fields and (
            "disclosed_on" in self.fields or self.time_column == "disclosed_on"
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "market": self.market,
            "asset": self.asset,
            "data_type": self.data_type,
            "frequency": self.frequency,
            "kind": self.kind,
            "instrument_column": self.instrument_column,
            "time_column": self.time_column,
            "provided_range": {
                "start_date": self.provided_start.isoformat() if self.provided_start else None,
                "end_date": self.provided_end.isoformat() if self.provided_end else None,
            },
            "is_financial_statement": self.is_financial_statement,
            "has_pit_metadata": self.has_pit_metadata,
            "has_schema": self.has_schema,
            "field_count": len(self.fields),
            "package_count": len(self.packages),
            "groups": self.groups,
            "labels": self.labels,
        }


@dataclass(frozen=True)
class AvailabilityReport:
    """Local Parquet availability report distinguishing empty vs missing packages."""

    dataset_id: str
    requested_start: str | None
    requested_end: str | None
    provided_start: str | None
    provided_end: str | None
    available_packages: tuple[str, ...]
    missing_packages: tuple[str, ...]
    missing_ranges: tuple[dict[str, str | None], ...]
    declared_empty_periods: tuple[str, ...]
    is_complete: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "requested_range": {"start_date": self.requested_start, "end_date": self.requested_end},
            "provided_range": {"start_date": self.provided_start, "end_date": self.provided_end},
            "available_packages": list(self.available_packages),
            "missing_packages": list(self.missing_packages),
            "missing_ranges": list(self.missing_ranges),
            "declared_empty_periods": list(self.declared_empty_periods),
            "is_complete": self.is_complete,
        }


class FQDBCatalog:
    """Read-only FreeQuantDB Catalog v6 discovery & local Parquet reader.

    Supports both canonical FQDB data roots (`<root>/catalog` + `<root>/data`)
    and separate `catalog_dir` / `data_dir` paths without modifying any source files.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        catalog_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        semantic_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        env_root = os.environ.get("FQDB_DATA_DIR") or os.environ.get("FACTORPOOL_FQDB_ROOT")
        resolved_root = Path(root) if root is not None else (Path(env_root) if env_root else None)
        if catalog_dir is not None:
            self.catalog_dir = Path(catalog_dir)
        elif resolved_root is not None:
            self.catalog_dir = resolved_root / "catalog"
        else:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                "未配置 FreeQuantDB 目录",
                hint="请传入 root/catalog_dir 或设置环境变量 FQDB_DATA_DIR",
            )

        if data_dir is not None:
            self.data_dir = Path(data_dir)
        elif resolved_root is not None:
            self.data_dir = resolved_root / "data"
        else:
            self.data_dir = self.catalog_dir.parent / "data"

        self.semantic_overrides = dict(semantic_overrides or {})
        self._labels: dict[str, dict[str, str]] = {}
        self._datasets: dict[str, DatasetDescriptor] = {}
        self._loaded = False

    def refresh(self) -> None:
        """Load or reload Catalog v6 metadata from disk."""
        index_path = self.catalog_dir / "index.json"
        if not index_path.is_file():
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"FQDB Catalog 索引文件不存在: {index_path}",
                hint="请检查 FreeQuantDB catalog 目录路径是否正确",
            )

        try:
            root_index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"无法解析 FQDB Catalog 索引: {exc}",
            ) from exc

        labels_path = self.catalog_dir / "labels.json"
        if labels_path.is_file():
            try:
                self._labels = json.loads(labels_path.read_text(encoding="utf-8"))
            except Exception:
                self._labels = {}

        package_map: dict[str, list[str]] = {}
        for pkg_rel in root_index.get("packages", []):
            ds_id = self._dataset_id_from_package_rel(pkg_rel, root_index.get("datasets", []))
            if ds_id:
                package_map.setdefault(ds_id, []).append(pkg_rel)

        datasets: dict[str, DatasetDescriptor] = {}
        for ds_rel in root_index.get("datasets", []):
            ds_id = ds_rel[:-len("/index.json")] if ds_rel.endswith("/index.json") else str(Path(ds_rel).parent)
            ds_dir = self.catalog_dir / ds_id
            ds_index_path = ds_dir / "index.json"
            if not ds_index_path.is_file():
                continue
            ds_index = json.loads(ds_index_path.read_text(encoding="utf-8"))
            schema_path = ds_dir / "schema.json"
            schema_json = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.is_file() else None
            packages = self._load_packages(ds_id, package_map.get(ds_id, []), ds_dir)
            datasets[ds_id] = self._build_dataset_descriptor(ds_id, ds_index, schema_json, packages)

        self._datasets = datasets
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.refresh()

    @staticmethod
    def _dataset_id_from_package_rel(pkg_rel: str, dataset_rels: list[str]) -> str | None:
        best: str | None = None
        for ds_rel in dataset_rels:
            prefix = ds_rel[:-len("/index.json")] if ds_rel.endswith("/index.json") else str(Path(ds_rel).parent)
            if pkg_rel.startswith(prefix + "/"):
                if best is None or len(prefix) > len(best):
                    best = prefix
        return best

    def _load_packages(
        self,
        dataset_id: str,
        declared_pkg_rels: list[str],
        ds_dir: Path,
    ) -> tuple[PackageDescriptor, ...]:
        pkg_rels = list(declared_pkg_rels)
        if not pkg_rels:
            for meta_file in sorted(ds_dir.rglob("*.parquet.json")):
                pkg_rels.append(meta_file.relative_to(self.catalog_dir).as_posix())

        descriptors: list[PackageDescriptor] = []
        for rel in sorted(pkg_rels):
            meta_path = self.catalog_dir / rel
            if not meta_path.is_file():
                continue
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise FactorPoolComputeError(
                    ErrorCode.DATA_READ_ERROR,
                    f"数据包元数据损坏: {rel} ({exc})",
                    dataset=dataset_id,
                ) from exc
            parquet_rel = rel[:-len(".json")] if rel.endswith(".json") else rel
            descriptors.append(
                PackageDescriptor(
                    dataset_id=dataset_id,
                    rel_meta_path=rel,
                    rel_parquet_path=parquet_rel,
                    start_date=_parse_iso_date(raw.get("start_date")),
                    end_date=_parse_iso_date(raw.get("end_date")),
                    rows=raw.get("rows"),
                    instruments=raw.get("instruments"),
                    data_days=raw.get("data_days"),
                    size_bytes=raw.get("size_bytes"),
                    sha256=raw.get("sha256"),
                    daily_rows=dict(raw.get("daily_rows") or {}),
                )
            )
        return tuple(descriptors)

    def _build_dataset_descriptor(
        self,
        dataset_id: str,
        ds_index: dict[str, Any],
        schema_json: dict[str, Any] | None,
        packages: tuple[PackageDescriptor, ...],
    ) -> DatasetDescriptor:
        parts = dataset_id.split("/")
        market = parts[0] if len(parts) >= 1 else None
        asset = parts[1] if len(parts) >= 2 else None
        data_type = parts[2] if len(parts) >= 3 else None
        frequency = parts[3] if len(parts) >= 4 else None

        labels: dict[str, str] = {}
        for key, val in (("market", market), ("asset", asset), ("data_type", data_type), ("frequency", frequency)):
            if val and key in self._labels and val in self._labels[key]:
                labels[key] = self._labels[key][val]

        groups_raw = (schema_json or {}).get("groups") or {}
        groups = {
            g_id: (g_meta.get("label", g_id) if isinstance(g_meta, dict) else str(g_meta))
            for g_id, g_meta in groups_raw.items()
        }

        schema_fields = (schema_json or {}).get("fields") or {}
        index_fields = list(ds_index.get("fields") or [])
        all_field_names = list(dict.fromkeys([*index_fields, *schema_fields.keys()]))
        is_fin = data_type == "finance" or frequency == "statement" or "report_period_end" in all_field_names

        fields: dict[str, FieldMetadata] = {}
        for fname in all_field_names:
            raw_meta = schema_fields.get(fname)
            group_id = raw_meta.get("group") if isinstance(raw_meta, dict) else None
            semantics = classify_field_semantics(
                dataset_id,
                fname,
                raw_meta if isinstance(raw_meta, dict) else None,
                is_financial_dataset=is_fin,
                overrides=self.semantic_overrides,
            )
            fields[fname] = FieldMetadata(
                name=fname,
                data_type=str(raw_meta.get("type", "unknown")) if isinstance(raw_meta, dict) else "unknown",
                description=str(raw_meta.get("description", "")) if isinstance(raw_meta, dict) else "",
                nullable=bool(raw_meta.get("nullable", True)) if isinstance(raw_meta, dict) else True,
                unit=raw_meta.get("unit") if isinstance(raw_meta, dict) else None,
                group=group_id,
                group_label=groups.get(group_id) if group_id else None,
                logical_type=raw_meta.get("logical_type") if isinstance(raw_meta, dict) else None,
                semantics=semantics,
            )

        provided = ds_index.get("provided_range") or {}
        return DatasetDescriptor(
            dataset_id=dataset_id,
            name=str(ds_index.get("name") or dataset_id),
            market=market,
            asset=asset,
            data_type=data_type,
            frequency=frequency,
            kind=ds_index.get("kind"),
            instrument_column=ds_index.get("instrument_column"),
            time_column=ds_index.get("time_column"),
            provided_start=_parse_iso_date(provided.get("start_date")),
            provided_end=_parse_iso_date(provided.get("end_date")),
            period_states=dict(ds_index.get("period_states") or {}),
            groups=groups,
            fields=fields,
            packages=packages,
            has_schema=schema_json is not None,
            labels=labels,
        )

    def list_datasets(self) -> list[DatasetDescriptor]:
        self._ensure_loaded()
        return [self._datasets[k] for k in sorted(self._datasets)]

    def get_dataset(self, dataset_id: str) -> DatasetDescriptor:
        self._ensure_loaded()
        if dataset_id not in self._datasets:
            raise FactorPoolComputeError(
                ErrorCode.DATASET_NOT_FOUND,
                f"数据集不存在: {dataset_id}",
                dataset=dataset_id,
                hint="请先通过数据集发现接口核对当前 FQDB Catalog 中已注册的数据集",
            )
        return self._datasets[dataset_id]

    def resolve_local_parquet(self, pkg: PackageDescriptor) -> Path:
        return self.data_dir / pkg.rel_parquet_path

    def check_availability(
        self,
        dataset_id: str,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> AvailabilityReport:
        ds = self.get_dataset(dataset_id)
        start = _parse_iso_date(start_date)
        end = _parse_iso_date(end_date)
        if start and end and start > end:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"开始日期 {start.isoformat()} 晚于结束日期 {end.isoformat()}",
                dataset=dataset_id,
            )

        available: list[str] = []
        missing: list[str] = []
        missing_ranges: list[dict[str, str | None]] = []
        empty_periods: list[str] = []

        for period_key, state in sorted(ds.period_states.items()):
            if state == 0:
                p_date = _parse_iso_date(period_key)
                if p_date is None or ((start is None or p_date >= start) and (end is None or p_date <= end)):
                    empty_periods.append(period_key)

        for pkg in ds.packages:
            if not pkg.overlaps(start, end):
                continue
            if pkg.is_declared_empty or not pkg.has_nonzero_rows_in_range(start, end):
                empty_periods.append(pkg.rel_parquet_path)
                continue
            local_path = self.resolve_local_parquet(pkg)
            if local_path.is_file():
                available.append(pkg.rel_parquet_path)
            else:
                missing.append(pkg.rel_parquet_path)
                missing_ranges.append({
                    "package": pkg.rel_parquet_path,
                    "start_date": pkg.start_date.isoformat() if pkg.start_date else None,
                    "end_date": pkg.end_date.isoformat() if pkg.end_date else None,
                })

        return AvailabilityReport(
            dataset_id=dataset_id,
            requested_start=start.isoformat() if start else None,
            requested_end=end.isoformat() if end else None,
            provided_start=ds.provided_start.isoformat() if ds.provided_start else None,
            provided_end=ds.provided_end.isoformat() if ds.provided_end else None,
            available_packages=tuple(available),
            missing_packages=tuple(missing),
            missing_ranges=tuple(missing_ranges),
            declared_empty_periods=tuple(sorted(set(empty_periods))),
            is_complete=len(missing) == 0,
        )

    def read_parquet_packages(
        self,
        dataset_id: str,
        *,
        columns: list[str] | None = None,
        instruments: list[str] | None = None,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> tuple[pd.DataFrame, AvailabilityReport]:
        """Read matching local Parquet packages with column projection and row filtering."""
        ds = self.get_dataset(dataset_id)
        start = _parse_iso_date(start_date)
        end = _parse_iso_date(end_date)
        report = self.check_availability(dataset_id, start, end)

        if not report.is_complete:
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                f"数据集 {dataset_id} 在请求区间存在未下载的本地数据包（共 {len(report.missing_packages)} 个）",
                dataset=dataset_id,
                hint="请使用 FreeQuantDB 现有同步工作流下载缺失数据包后再重试，系统不会自动下载",
                details={"missing_packages": list(report.missing_packages), "missing_ranges": list(report.missing_ranges)},
            )

        selected_cols: list[str] | None = None
        if columns is not None:
            for col in columns:
                if ds.fields and col not in ds.fields:
                    raise FactorPoolComputeError(
                        ErrorCode.FIELD_NOT_FOUND,
                        f"字段 {col} 不存在于数据集 {dataset_id}",
                        dataset=dataset_id,
                        field_name=col,
                    )
            selected_cols = list(dict.fromkeys(columns))

        frames: list[pd.DataFrame] = []
        inst_set = set(instruments) if instruments else None

        for rel_path in report.available_packages:
            local_path = self.data_dir / rel_path
            try:
                parquet_schema = pq.read_schema(local_path)
                file_cols = set(parquet_schema.names)
                read_cols = selected_cols
                if read_cols is not None:
                    missing_in_file = [c for c in read_cols if c not in file_cols]
                    if missing_in_file:
                        raise FactorPoolComputeError(
                            ErrorCode.DATA_READ_ERROR,
                            f"数据包 {rel_path} 缺少声明字段: {', '.join(missing_in_file)}",
                            dataset=dataset_id,
                            field_name=missing_in_file[0],
                        )
                table = pq.read_table(local_path, columns=read_cols)
                df = table.to_pandas()
            except FactorPoolComputeError:
                raise
            except Exception as exc:
                raise FactorPoolComputeError(
                    ErrorCode.DATA_READ_ERROR,
                    f"读取本地 Parquet 文件失败 ({rel_path}): {exc}",
                    dataset=dataset_id,
                    hint="请检查数据包是否损坏或校验和是否一致",
                ) from exc

            if not df.empty:
                if ds.instrument_column and inst_set is not None and ds.instrument_column in df.columns:
                    df = df[df[ds.instrument_column].isin(inst_set)]
                if ds.time_column and (start is not None or end is not None) and ds.time_column in df.columns:
                    series_dates = pd.to_datetime(df[ds.time_column]).dt.date
                    mask = pd.Series(True, index=df.index)
                    if start is not None:
                        mask &= series_dates >= start
                    if end is not None:
                        mask &= series_dates <= end
                    df = df[mask]
                if not df.empty:
                    frames.append(df)

        if not frames:
            empty_cols = selected_cols if selected_cols is not None else list(ds.fields.keys())
            return pd.DataFrame(columns=empty_cols), report

        result = pd.concat(frames, ignore_index=True)
        return result, report
