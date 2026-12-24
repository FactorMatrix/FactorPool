"""Universal Parquet data adapter powered by PyArrow Dataset.

Supports single Parquet files, explicit multi-file lists, flat directories, and
Hive-partitioned directories with column projection, predicate pushdown,
partition pruning, and batched reading — requiring no vendor catalog or SDK.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..adapter import (
    DatasetMetadata,
    ParquetDatasetConfig,
    PeriodPackage,
    infer_dataset_axes,
)
from ..errors import ErrorCode, FactorPoolComputeError
from ..semantics import FieldMetadata, FieldSemantics, classify_field_semantics


def build_arrow_filter_expression(
    schema: pa.Schema,
    *,
    instrument_col: str | None,
    instruments: Sequence[str] | None,
    date_col: str | None,
    start_date: str | None,
    end_date: str | None,
) -> ds.Expression | None:
    """Build a PyArrow Dataset filter expression matching physical Arrow column types."""
    exprs: list[ds.Expression] = []

    if instrument_col and instruments and instrument_col in schema.names:
        inst_type = schema.field(instrument_col).type
        if pa.types.is_string(inst_type) or pa.types.is_large_string(inst_type):
            exprs.append(ds.field(instrument_col).isin([str(x) for x in instruments]))
        elif pa.types.is_integer(inst_type):
            try:
                exprs.append(ds.field(instrument_col).isin([int(x) for x in instruments]))
            except ValueError:
                pass

    if date_col and date_col in schema.names and (start_date or end_date):
        arrow_type = schema.field(date_col).type
        if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
            if start_date:
                exprs.append(ds.field(date_col) >= str(start_date))
            if end_date:
                exprs.append(ds.field(date_col) <= str(end_date))
        elif pa.types.is_date(arrow_type):
            if start_date:
                exprs.append(ds.field(date_col) >= date.fromisoformat(start_date))
            if end_date:
                exprs.append(ds.field(date_col) <= date.fromisoformat(end_date))
        elif pa.types.is_timestamp(arrow_type):
            tz = arrow_type.tz
            if start_date:
                lo = pd.Timestamp(start_date, tz=tz) if tz else pd.Timestamp(start_date)
                exprs.append(ds.field(date_col) >= lo)
            if end_date:
                hi = pd.Timestamp(end_date, tz=tz) if tz else pd.Timestamp(end_date)
                hi = hi + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
                exprs.append(ds.field(date_col) <= hi)

    if not exprs:
        return None
    combined = exprs[0]
    for item in exprs[1:]:
        combined = combined & item
    return combined


def _normalize_date_str(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, date):
        return val.isoformat()
    text = str(val).strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    try:
        return pd.Timestamp(text).strftime("%Y-%m-%d")
    except Exception:
        return None


def _arrow_type_name(arrow_type: pa.DataType) -> str:
    if pa.types.is_float64(arrow_type):
        return "float64"
    if pa.types.is_float32(arrow_type):
        return "float32"
    if pa.types.is_float16(arrow_type):
        return "float16"
    if pa.types.is_int64(arrow_type):
        return "int64"
    if pa.types.is_int32(arrow_type):
        return "int32"
    if pa.types.is_int16(arrow_type):
        return "int16"
    if pa.types.is_int8(arrow_type):
        return "int8"
    if pa.types.is_uint64(arrow_type):
        return "uint64"
    if pa.types.is_uint32(arrow_type):
        return "uint32"
    if pa.types.is_decimal(arrow_type):
        return "decimal"
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "string"
    if pa.types.is_boolean(arrow_type):
        return "bool"
    if pa.types.is_date(arrow_type):
        return "date"
    if pa.types.is_timestamp(arrow_type):
        return "timestamp"
    return str(arrow_type)


@dataclass
class _RegisteredParquetEntry:
    config: ParquetDatasetConfig
    resolved_paths: list[Path]
    source_uri: str
    arrow_dataset: ds.Dataset
    metadata: DatasetMetadata
    periods: list[PeriodPackage]


class ParquetDataAdapter:
    """Generic Parquet data adapter supporting files, file lists, directories, and Hive partitions."""

    adapter_name = "parquet"
    source_type = "parquet"

    def __init__(
        self,
        datasets: Sequence[ParquetDatasetConfig] | None = None,
        *,
        semantics_overrides: dict[str, FieldSemantics] | None = None,
    ) -> None:
        self.semantics_overrides: dict[str, FieldSemantics] = dict(semantics_overrides or {})
        self._entries: dict[str, _RegisteredParquetEntry] = {}
        self._trading_days_cache: dict[str, list[str]] = {}
        for cfg in datasets or ():
            self.register_dataset(cfg)

    @staticmethod
    def _resolve_paths(raw_path: str | Path | Sequence[str | Path]) -> tuple[list[Path], str, str | list[str]]:
        if isinstance(raw_path, (str, Path)):
            p = Path(raw_path).expanduser().resolve()
            if not p.exists():
                raise FactorPoolComputeError(
                    ErrorCode.DATA_NOT_AVAILABLE,
                    f"Parquet 路径不存在: {p}",
                    hint="请检查文件或目录路径是否正确。",
                )
            if p.is_file():
                return [p], str(p), str(p)
            files = sorted(f for f in p.rglob("*.parquet") if f.is_file())
            if not files:
                raise FactorPoolComputeError(
                    ErrorCode.DATA_NOT_AVAILABLE,
                    f"目录下未发现 Parquet 文件: {p}",
                    hint="请确认目录中包含至少一个 .parquet 文件。",
                )
            return files, str(p), str(p)

        paths = [Path(item).expanduser().resolve() for item in raw_path]
        if not paths:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                "Parquet 数据集路径列表不能为空",
            )
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FactorPoolComputeError(
                ErrorCode.DATA_NOT_AVAILABLE,
                f"部分 Parquet 文件不存在: {', '.join(missing[:5])}",
            )
        return paths, f"{len(paths)} files ({paths[0].parent})", [str(p) for p in paths]

    @staticmethod
    def _parse_semantics_map(
        dataset_id: str,
        raw_map: dict[str, FieldSemantics | str],
    ) -> dict[str, FieldSemantics]:
        parsed: dict[str, FieldSemantics] = {}
        for k, v in raw_map.items():
            if isinstance(v, FieldSemantics):
                parsed[k] = v
            else:
                try:
                    parsed[k] = FieldSemantics(str(v))
                except ValueError as exc:
                    raise FactorPoolComputeError(
                        ErrorCode.INVALID_COMPUTE_SPEC,
                        f"无效的字段语义配置 {k}={v}",
                        dataset=dataset_id,
                        field_name=k,
                        hint=f"支持的语义值: {', '.join(s.value for s in FieldSemantics)}",
                    ) from exc
        return parsed

    @staticmethod
    def _inspect_file_stats(
        files: list[Path],
        dataset_id: str,
        date_col: str | None,
    ) -> tuple[list[PeriodPackage], str | None, str | None]:
        """Inspect Parquet footer metadata without reading row payloads."""
        packages: list[PeriodPackage] = []
        all_starts: list[str] = []
        all_ends: list[str] = []

        for idx, file_path in enumerate(files):
            try:
                pf = pq.ParquetFile(file_path)
                meta = pf.metadata
                rows = int(meta.num_rows) if meta is not None else None
                min_d: str | None = None
                max_d: str | None = None

                if date_col and meta is not None:
                    schema_names = pf.schema_arrow.names
                    if date_col in schema_names:
                        col_idx = schema_names.index(date_col)
                        for rg_idx in range(meta.num_row_groups):
                            col_meta = meta.row_group(rg_idx).column(col_idx)
                            stats = col_meta.statistics
                            if stats is not None and stats.has_min_max:
                                lo = _normalize_date_str(stats.min)
                                hi = _normalize_date_str(stats.max)
                                if lo and (min_d is None or lo < min_d):
                                    min_d = lo
                                if hi and (max_d is None or hi > max_d):
                                    max_d = hi

                if min_d:
                    all_starts.append(min_d)
                if max_d:
                    all_ends.append(max_d)

                packages.append(
                    PeriodPackage(
                        dataset_id=dataset_id,
                        period=file_path.stem if len(files) > 1 else "parquet",
                        period_kind="partition" if len(files) > 1 else "file",
                        start_date=min_d,
                        end_date=max_d,
                        relative_file=file_path.name,
                        rows=rows,
                        complete=True,
                        local_path=file_path,
                        is_available=True,
                        is_declared_empty=(rows == 0),
                    )
                )
            except Exception as exc:
                raise FactorPoolComputeError(
                    ErrorCode.DATA_READ_ERROR,
                    f"无法读取 Parquet 文件元数据: {file_path.name}",
                    dataset=dataset_id,
                    hint=str(exc),
                ) from exc

        return (
            packages,
            min(all_starts) if all_starts else None,
            max(all_ends) if all_ends else None,
        )

    def register_dataset(self, config: ParquetDatasetConfig) -> DatasetMetadata:
        dataset_id = config.dataset_id.strip("/")
        if not dataset_id:
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, "注册 Parquet 数据集必须提供非空 dataset_id")

        files, source_uri, ds_source = self._resolve_paths(config.path)
        partitioning = config.partitioning if isinstance(ds_source, str) and Path(ds_source).is_dir() else None
        try:
            arrow_ds = ds.dataset(ds_source, format="parquet", partitioning=partitioning)
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"构建 PyArrow Parquet Dataset 失败: {dataset_id}",
                dataset=dataset_id,
                hint=str(exc),
            ) from exc

        schema = arrow_ds.schema
        axes = infer_dataset_axes(
            dataset_id,
            schema.names,
            config.frequency,
            instrument_column=config.instrument_column,
            time_column=config.time_column,
            date_column=config.date_column,
            disclosed_column=config.disclosed_column,
            report_period_column=config.report_period_column,
            is_financial=config.is_financial,
            is_event=config.is_event,
            is_intraday=config.is_intraday,
        )

        explicit_semantics = {
            **self.semantics_overrides,
            **self._parse_semantics_map(dataset_id, config.field_semantics),
        }

        fields: list[FieldMetadata] = []
        for pa_field in schema:
            dtype_str = _arrow_type_name(pa_field.type)
            raw_meta: dict[str, Any] = {
                "type": dtype_str,
                "nullable": pa_field.nullable,
                "unit": config.field_units.get(pa_field.name),
                "group": config.field_groups.get(pa_field.name),
            }
            sem = classify_field_semantics(
                dataset_id,
                pa_field.name,
                raw_meta,
                is_financial_dataset=axes["is_financial"],
                overrides=explicit_semantics,
            )
            fields.append(
                FieldMetadata(
                    name=pa_field.name,
                    data_type=dtype_str,
                    description=config.field_descriptions.get(pa_field.name, ""),
                    nullable=bool(pa_field.nullable),
                    unit=config.field_units.get(pa_field.name),
                    group=config.field_groups.get(pa_field.name),
                    semantics=sem,
                )
            )

        periods, start_date, end_date = self._inspect_file_stats(
            files,
            dataset_id,
            axes["date_column"] or axes["time_column"],
        )
        avail = sum(1 for p in periods if p.is_available)
        empty = sum(1 for p in periods if p.is_declared_empty)
        missing = sum(1 for p in periods if not p.is_available and not p.is_declared_empty)

        metadata = DatasetMetadata(
            dataset_id=dataset_id,
            market=config.market,
            asset=config.asset,
            category=config.category,
            frequency=config.frequency,
            title=config.title or dataset_id,
            schema_version=1,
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
            period_kind="partition" if len(files) > 1 else "file",
            start_date=start_date,
            end_date=end_date,
            total_periods=len(periods),
            available_periods=avail,
            empty_periods=empty,
            missing_periods=missing,
            source_type=self.source_type,
            available=avail > 0,
            source_uri=source_uri,
        )

        self._entries[dataset_id] = _RegisteredParquetEntry(
            config=config,
            resolved_paths=files,
            source_uri=source_uri,
            arrow_dataset=arrow_ds,
            metadata=metadata,
            periods=periods,
        )
        self._trading_days_cache.pop(dataset_id, None)
        return metadata

    def unregister_dataset(self, dataset_id: str) -> bool:
        ds_id = dataset_id.strip("/")
        self._trading_days_cache.pop(ds_id, None)
        return self._entries.pop(ds_id, None) is not None

    def list_dataset_ids(self) -> list[str]:
        return sorted(self._entries.keys())

    def has_dataset(self, dataset_id: str) -> bool:
        return dataset_id.strip("/") in self._entries

    def _entry(self, dataset_id: str) -> _RegisteredParquetEntry:
        ds_id = dataset_id.strip("/")
        entry = self._entries.get(ds_id)
        if entry is None:
            raise FactorPoolComputeError(
                ErrorCode.DATASET_NOT_FOUND,
                f"Parquet 数据集未注册: {dataset_id}",
                dataset=dataset_id,
            )
        return entry

    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        return self._entry(dataset_id).metadata

    def list_periods(self, dataset_id: str) -> list[PeriodPackage]:
        return list(self._entry(dataset_id).periods)

    def trading_days(self, dataset_id: str) -> list[str]:
        ds_id = dataset_id.strip("/")
        if ds_id in self._trading_days_cache:
            return self._trading_days_cache[ds_id]
        entry = self._entry(ds_id)
        meta = entry.metadata
        if not meta.has_time_axis or meta.is_financial or meta.is_intraday:
            return []
        date_col = meta.date_column or meta.time_column
        if not date_col or date_col not in entry.arrow_dataset.schema.names:
            return []
        try:
            table = entry.arrow_dataset.to_table(columns=[date_col])
            series = table.column(0).to_pandas()
            days = sorted(pd.to_datetime(series, errors="coerce").dropna().dt.strftime("%Y-%m-%d").unique().tolist())
        except Exception:
            days = []
        self._trading_days_cache[ds_id] = days
        return days

    def _build_scanner(
        self,
        entry: _RegisteredParquetEntry,
        dataset: DatasetMetadata,
        *,
        columns: list[str] | None,
        instruments: list[str] | None,
        start_date: str | None,
        end_date: str | None,
        batch_size: int | None = None,
    ) -> tuple[ds.Scanner, list[str] | None, str | None]:
        schema = entry.arrow_dataset.schema
        proj_cols = [c for c in columns if c in schema.names] if columns else None
        date_filter_col = (dataset.date_column or dataset.time_column) if (dataset.has_time_axis and not dataset.is_financial) else None
        filter_expr = build_arrow_filter_expression(
            schema,
            instrument_col=dataset.instrument_column,
            instruments=instruments,
            date_col=date_filter_col,
            start_date=start_date,
            end_date=end_date,
        )
        kwargs: dict[str, Any] = {"columns": proj_cols, "filter": filter_expr}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        return entry.arrow_dataset.scanner(**kwargs), proj_cols, date_filter_col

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
        entry = self._entry(dataset.dataset_id)
        try:
            scanner, proj_cols, date_filter_col = self._build_scanner(
                entry,
                dataset,
                columns=columns,
                instruments=instruments,
                start_date=start_date,
                end_date=end_date,
            )
            table = scanner.to_table()
        except Exception as exc:
            raise FactorPoolComputeError(
                ErrorCode.DATA_READ_ERROR,
                f"Parquet 数据集读取失败: {dataset.dataset_id}",
                dataset=dataset.dataset_id,
                hint=str(exc),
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
        entry = self._entry(dataset.dataset_id)
        try:
            scanner, _, date_filter_col = self._build_scanner(
                entry,
                dataset,
                columns=columns,
                instruments=instruments,
                start_date=start_date,
                end_date=end_date,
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
