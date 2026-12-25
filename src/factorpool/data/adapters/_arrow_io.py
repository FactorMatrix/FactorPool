"""Shared PyArrow Dataset filtering, projection, post-filtering, and batched IO helpers.

Used by both `ParquetDataAdapter` and `FqdbLocalCatalogAdapter` so that:
- Date filtering strictly uses left-closed right-open intervals:
  `[start_date 00:00:00, (end_date + 1 day) 00:00:00)` across date32, date64,
  timestamp[s|ms|us|ns] (naive and tz-aware), ISO date/datetime strings, and
  explicitly declared integer-encoded dates (`date_encoding="yyyymmdd"`).
- Unpushable physical column types skip Arrow pushdown and fall back safely to
  type-aware post-filtering (never silently converting all dates to strings).
- Requesting data columns without time/instrument columns temporarily projects
  filter columns internally, applies post-filtering, and removes temporary
  columns before returning.
- `read_arrow_dataset_range()` and `iter_arrow_dataset_batches()` produce
  identical rows, columns, and dtypes under identical queries.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Iterator, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from ..adapter import DatasetMetadata
from ..errors import ErrorCode, FactorPoolComputeError


def resolve_date_filter_column(dataset: DatasetMetadata) -> str | None:
    """Return the physical time/date column used for non-financial range filtering."""
    if not dataset.has_time_axis or dataset.is_financial:
        return None
    return dataset.date_column or dataset.time_column


def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(str(date_str).strip()[:10])


def _date_to_yyyymmdd(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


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


def build_arrow_filter_expression(
    schema: pa.Schema,
    *,
    instrument_col: str | None,
    instruments: Sequence[str] | None,
    date_col: str | None,
    start_date: str | None,
    end_date: str | None,
    date_encoding: str | None = None,
) -> ds.Expression | None:
    """Build a PyArrow Dataset filter expression using left-closed right-open [start, next_day).

    Types that cannot be safely pushed down (e.g. non-ISO strings or undeclared integer dates)
    are intentionally omitted from the Arrow predicate and handled by `post_filter_dataframe`.
    """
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
        enc = (date_encoding or "").strip().lower()
        start_d = _parse_iso_date(start_date) if start_date else None
        next_end_d = (_parse_iso_date(end_date) + timedelta(days=1)) if end_date else None

        if pa.types.is_date32(arrow_type) or pa.types.is_date64(arrow_type):
            if start_d is not None:
                exprs.append(ds.field(date_col) >= pa.scalar(start_d, type=arrow_type))
            if next_end_d is not None:
                exprs.append(ds.field(date_col) < pa.scalar(next_end_d, type=arrow_type))
        elif pa.types.is_timestamp(arrow_type):
            tz = arrow_type.tz
            if start_d is not None:
                lo = pd.Timestamp(start_d.isoformat(), tz=tz) if tz else pd.Timestamp(start_d.isoformat())
                exprs.append(ds.field(date_col) >= pa.scalar(lo.to_pydatetime(), type=arrow_type))
            if next_end_d is not None:
                hi = pd.Timestamp(next_end_d.isoformat(), tz=tz) if tz else pd.Timestamp(next_end_d.isoformat())
                exprs.append(ds.field(date_col) < pa.scalar(hi.to_pydatetime(), type=arrow_type))
        elif pa.types.is_integer(arrow_type) and enc == "yyyymmdd":
            if start_d is not None:
                exprs.append(ds.field(date_col) >= pa.scalar(_date_to_yyyymmdd(start_d), type=arrow_type))
            if next_end_d is not None:
                exprs.append(ds.field(date_col) < pa.scalar(_date_to_yyyymmdd(next_end_d), type=arrow_type))
        elif (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)) and enc in ("", "iso"):
            # Safe for ISO-8601 date ("YYYY-MM-DD") and ISO datetime ("YYYY-MM-DD[T ]HH:MM:SS...") strings:
            # any timestamp on end_date starts with "YYYY-MM-DD" < "next_day".
            # Non-ISO strings must declare date_encoding="non_iso" (or will be safely post-filtered if skipped).
            if enc == "iso":
                if start_d is not None:
                    exprs.append(ds.field(date_col) >= start_d.isoformat())
                if next_end_d is not None:
                    exprs.append(ds.field(date_col) < next_end_d.isoformat())
            else:
                # Default string columns: only push down if ISO-safe; post-filter always verifies.
                # Note: pushing down >= "YYYY-MM-DD" on non-ISO strings like "2024/04/11" would be wrong
                # because '/' (47) > '-' (45), so we skip pushdown for undeclared string columns and
                # let post_filter_dataframe parse accurately.
                pass

    if not exprs:
        return None
    combined = exprs[0]
    for item in exprs[1:]:
        combined = combined & item
    return combined


def plan_arrow_projection(
    schema: pa.Schema,
    *,
    requested_columns: list[str] | None,
    instrument_col: str | None,
    instruments: Sequence[str] | None,
    date_filter_col: str | None,
    start_date: str | None,
    end_date: str | None,
) -> tuple[list[str] | None, list[str] | None]:
    """Return `(read_cols, output_cols)` ensuring filter columns are temporarily read when needed."""
    if requested_columns is None:
        return None, None
    schema_set = set(schema.names)
    output_cols = [c for c in requested_columns if c in schema_set]
    read_cols = list(output_cols)
    if instrument_col and instruments and instrument_col in schema_set and instrument_col not in read_cols:
        read_cols.append(instrument_col)
    if date_filter_col and (start_date or end_date) and date_filter_col in schema_set and date_filter_col not in read_cols:
        read_cols.append(date_filter_col)
    return read_cols, output_cols


def _date_mask_left_closed_right_open(
    series: pd.Series,
    *,
    start_date: str | None,
    end_date: str | None,
    date_encoding: str | None = None,
) -> pd.Series:
    """Compute a boolean mask for `[start_date 00:00:00, (end_date + 1 day) 00:00:00)` without blind string casts."""
    enc = (date_encoding or "").strip().lower()
    start_d = _parse_iso_date(start_date) if start_date else None
    next_end_d = (_parse_iso_date(end_date) + timedelta(days=1)) if end_date else None
    mask = pd.Series(True, index=series.index)

    # 1. Explicitly declared YYYYMMDD integer-encoded dates
    if enc == "yyyymmdd" and pd.api.types.is_integer_dtype(series.dtype):
        if start_d is not None:
            mask &= series >= _date_to_yyyymmdd(start_d)
        if next_end_d is not None:
            mask &= series < _date_to_yyyymmdd(next_end_d)
        return mask

    # 2. Native pandas datetime64 (naive or timezone-aware)
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        tz = series.dtype.tz
        if start_d is not None:
            mask &= series >= pd.Timestamp(start_d.isoformat(), tz=tz)
        if next_end_d is not None:
            mask &= series < pd.Timestamp(next_end_d.isoformat(), tz=tz)
        return mask

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if start_d is not None:
            mask &= series >= pd.Timestamp(start_d.isoformat())
        if next_end_d is not None:
            mask &= series < pd.Timestamp(next_end_d.isoformat())
        return mask

    # 3. Native Python date objects (e.g. Arrow date32/date64 materialized to object column)
    non_null = series.dropna()
    if not non_null.empty and isinstance(non_null.iloc[0], date) and not isinstance(non_null.iloc[0], datetime):
        if start_d is not None:
            mask &= series.map(lambda v: v >= start_d if isinstance(v, date) else False)
        if next_end_d is not None:
            mask &= series.map(lambda v: v < next_end_d if isinstance(v, date) else False)
        return mask

    # 4. Strings / mixed objects -> parse to Timestamp (preserving timezone if uniform) and compare [start, next_day)
    try:
        parsed = pd.to_datetime(series, format="mixed", errors="coerce")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        tz = parsed.dtype.tz
        if start_d is not None:
            mask &= parsed >= pd.Timestamp(start_d.isoformat(), tz=tz)
        if next_end_d is not None:
            mask &= parsed < pd.Timestamp(next_end_d.isoformat(), tz=tz)
    else:
        if start_d is not None:
            mask &= parsed >= pd.Timestamp(start_d.isoformat())
        if next_end_d is not None:
            mask &= parsed < pd.Timestamp(next_end_d.isoformat())
    return mask


def post_filter_dataframe(
    df: pd.DataFrame,
    dataset: DatasetMetadata,
    *,
    instruments: Sequence[str] | None,
    date_filter_col: str | None,
    start_date: str | None,
    end_date: str | None,
    output_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Apply exact instrument + left-closed right-open date post-filtering and strip temporary columns."""
    if not df.empty:
        if dataset.instrument_column and instruments and dataset.instrument_column in df.columns:
            inst_set = {str(x) for x in instruments}
            mask = df[dataset.instrument_column].astype(str).isin(inst_set)
            if not bool(mask.all()):
                df = df.loc[mask]

        if date_filter_col and date_filter_col in df.columns and (start_date or end_date) and not df.empty:
            dmask = _date_mask_left_closed_right_open(
                df[date_filter_col],
                start_date=start_date,
                end_date=end_date,
                date_encoding=dataset.date_encoding,
            )
            if not bool(dmask.all()):
                df = df.loc[dmask]

    if output_cols is not None:
        keep = [c for c in output_cols if c in df.columns]
        df = df[keep]

    return df.reset_index(drop=True)


def read_arrow_dataset_range(
    arrow_ds: ds.Dataset,
    dataset: DatasetMetadata,
    *,
    columns: list[str] | None = None,
    instruments: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Unified range read shared by ParquetDataAdapter and FqdbLocalCatalogAdapter."""
    schema = arrow_ds.schema
    date_filter_col = resolve_date_filter_column(dataset)
    read_cols, output_cols = plan_arrow_projection(
        schema,
        requested_columns=columns,
        instrument_col=dataset.instrument_column,
        instruments=instruments,
        date_filter_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
    )
    filter_expr = build_arrow_filter_expression(
        schema,
        instrument_col=dataset.instrument_column,
        instruments=instruments,
        date_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
        date_encoding=dataset.date_encoding,
    )
    try:
        table = arrow_ds.to_table(columns=read_cols, filter=filter_expr)
    except FactorPoolComputeError:
        raise
    except Exception as exc:
        raise FactorPoolComputeError(
            ErrorCode.DATA_READ_ERROR,
            f"Parquet 数据集读取失败: {dataset.dataset_id}",
            dataset=dataset.dataset_id,
            hint=str(exc),
        ) from exc

    if table.num_rows == 0:
        empty_cols = output_cols if output_cols is not None else [f.name for f in dataset.fields]
        return pd.DataFrame(columns=empty_cols)

    return post_filter_dataframe(
        table.to_pandas(),
        dataset,
        instruments=instruments,
        date_filter_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
        output_cols=output_cols,
    )


def iter_arrow_dataset_batches(
    arrow_ds: ds.Dataset,
    dataset: DatasetMetadata,
    *,
    columns: list[str] | None = None,
    instruments: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    batch_size: int = 65536,
) -> Iterator[pd.DataFrame]:
    """Unified batched streaming read matching `read_arrow_dataset_range` row-for-row."""
    schema = arrow_ds.schema
    date_filter_col = resolve_date_filter_column(dataset)
    read_cols, output_cols = plan_arrow_projection(
        schema,
        requested_columns=columns,
        instrument_col=dataset.instrument_column,
        instruments=instruments,
        date_filter_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
    )
    filter_expr = build_arrow_filter_expression(
        schema,
        instrument_col=dataset.instrument_column,
        instruments=instruments,
        date_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
        date_encoding=dataset.date_encoding,
    )
    try:
        scanner = arrow_ds.scanner(
            columns=read_cols,
            filter=filter_expr,
            batch_size=max(1, batch_size),
        )
        for batch in scanner.to_batches():
            if batch.num_rows == 0:
                continue
            df = post_filter_dataframe(
                batch.to_pandas(),
                dataset,
                instruments=instruments,
                date_filter_col=date_filter_col,
                start_date=start_date,
                end_date=end_date,
                output_cols=output_cols,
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


def discover_arrow_dataset_instruments(
    arrow_ds: ds.Dataset,
    dataset: DatasetMetadata,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    batch_size: int = 262144,
) -> list[str]:
    """Discover unique sorted instrument IDs via batched PyArrow scanning with O(batch + N_sym) RAM.

    Never materializes a full-history DataFrame or full Arrow table.
    """
    import pyarrow.compute as pc

    inst_col = dataset.instrument_column
    schema = arrow_ds.schema
    if not inst_col or inst_col not in schema.names:
        return []
    date_filter_col = resolve_date_filter_column(dataset)
    filter_expr = build_arrow_filter_expression(
        schema,
        instrument_col=None,
        instruments=None,
        date_col=date_filter_col,
        start_date=start_date,
        end_date=end_date,
        date_encoding=dataset.date_encoding,
    )
    need_post_date = bool(
        date_filter_col
        and date_filter_col in schema.names
        and (start_date or end_date)
        and filter_expr is None
    )
    scan_cols = [inst_col] + ([date_filter_col] if need_post_date and date_filter_col != inst_col else [])
    seen: set[str] = set()
    try:
        scanner = arrow_ds.scanner(
            columns=scan_cols,
            filter=filter_expr,
            batch_size=max(1024, int(batch_size)),
        )
        for batch in scanner.to_batches():
            if batch.num_rows == 0:
                continue
            if need_post_date:
                df = post_filter_dataframe(
                    batch.to_pandas(),
                    dataset,
                    instruments=None,
                    date_filter_col=date_filter_col,
                    start_date=start_date,
                    end_date=end_date,
                    output_cols=[inst_col],
                )
                if not df.empty:
                    for val in df[inst_col].dropna().unique().tolist():
                        seen.add(str(val))
            else:
                col = batch.column(inst_col)
                uniq = pc.unique(col)
                for val in uniq.to_pylist():
                    if val is not None:
                        seen.add(str(val))
    except FactorPoolComputeError:
        raise
    except Exception as exc:
        raise FactorPoolComputeError(
            ErrorCode.DATA_READ_ERROR,
            f"Parquet 标的发现失败: {dataset.dataset_id}",
            dataset=dataset.dataset_id,
            hint=str(exc),
        ) from exc
    return sorted(seen)


def discover_arrow_dataset_trading_days(
    arrow_ds: ds.Dataset,
    dataset: DatasetMetadata,
    *,
    batch_size: int = 262144,
) -> list[str]:
    """Discover unique sorted ISO trading days via batched PyArrow scanning without full table load."""
    import pyarrow.compute as pc

    date_col = dataset.date_column or dataset.time_column
    schema = arrow_ds.schema
    if not date_col or date_col not in schema.names:
        return []
    enc = (dataset.date_encoding or "").strip().lower()
    days: set[str] = set()
    scanner = arrow_ds.scanner(columns=[date_col], batch_size=max(1024, int(batch_size)))
    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        uniq = pc.unique(batch.column(0))
        if len(uniq) == 0:
            continue
        series = uniq.to_pandas()
        if enc == "yyyymmdd" and pd.api.types.is_integer_dtype(series.dtype):
            for v in series.dropna().tolist():
                s_val = f"{int(v):08d}"
                if len(s_val) == 8:
                    days.add(f"{s_val[:4]}-{s_val[4:6]}-{s_val[6:8]}")
        else:
            parsed = pd.to_datetime(series, errors="coerce").dropna().dt.strftime("%Y-%m-%d").unique().tolist()
            days.update(parsed)
    return sorted(days)
