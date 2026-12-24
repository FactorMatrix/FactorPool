"""Concise compute orchestrator wiring data access, PIT financials, lags, growth, and expressions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from ..data.alignment import align_datasets
from ..data.calendar import build_trading_calendar
from ..data.catalog import DataCatalog
from ..data.errors import ErrorCode, FactorPoolComputeError
from ..data.adapter import DatasetMetadata
from ..data.pit import PitStatementLoader
from ..data.reader import DataReader
from .expression import evaluate_expression, parse_and_validate_expression
from .financial import compute_financial_series, financial_history_start_date
from .growth import compute_growth_series, growth_comparison_offset_delta
from .lag import compute_non_financial_lag, required_non_financial_lag_periods
from .result import ColumnMeta, ComputeResult
from .spec import ComputeFieldSpec, ComputeRequest


class ComputeEngine:
    """Orchestrates validated multi-dataset retrieval, PIT/lag/growth computation, and expressions."""

    def __init__(self, catalog: DataCatalog) -> None:
        self.catalog = catalog
        self.reader = DataReader(catalog)
        self.pit_loader = PitStatementLoader(self.reader)

    def execute(self, request: ComputeRequest) -> ComputeResult:
        self._validate_request(request)

        # Group field specs by dataset for batched, projected reads
        specs_by_ds: dict[str, list[ComputeFieldSpec]] = defaultdict(list)
        for spec in request.fields:
            specs_by_ds[spec.dataset].append(spec)

        dataset_metas = {ds_id: self.catalog.get_dataset(ds_id) for ds_id in specs_by_ds}
        for ds_id, specs in specs_by_ds.items():
            meta = dataset_metas[ds_id]
            for spec in specs:
                fmeta = self.catalog.get_field(ds_id, spec.field)
                spec.validate_against_metadata(
                    fmeta,
                    dataset_frequency=meta.frequency,
                    is_financial_dataset=meta.is_financial,
                )

        # Determine primary axis (non-financial time-series preferred; fallback to first dataset)
        primary_ds_id = self._pick_primary_dataset(specs_by_ds, dataset_metas)
        primary_meta = dataset_metas[primary_ds_id]

        dataset_frames: dict[str, pd.DataFrame] = {}
        column_metas: list[ColumnMeta] = []

        # 1. Execute non-financial datasets first (with auto backward lookback for lags/growth)
        for ds_id, specs in specs_by_ds.items():
            meta = dataset_metas[ds_id]
            if meta.is_financial:
                continue
            df, metas = self._compute_non_financial_dataset(ds_id, meta, specs, request)
            dataset_frames[ds_id] = df
            column_metas.extend(metas)

        # 2. Execute financial PIT datasets (aligned to primary dates or explicit request dates)
        eval_dates, eval_instruments = self._resolve_pit_eval_grid(
            primary_ds_id, primary_meta, dataset_frames, request
        )
        for ds_id, specs in specs_by_ds.items():
            meta = dataset_metas[ds_id]
            if not meta.is_financial:
                continue
            df, metas = self._compute_financial_dataset(
                ds_id, meta, specs, request, eval_dates=eval_dates, eval_instruments=eval_instruments
            )
            dataset_frames[ds_id] = df
            column_metas.extend(metas)

        # 3. Align all dataset frames cleanly
        merged, key_cols = self._align_all(primary_ds_id, dataset_frames, dataset_metas, request)

        # 4. Evaluate safe AST arithmetic expressions
        available_names = {c.name for c in column_metas}
        for expr_spec in request.expressions:
            if expr_spec.alias in available_names or expr_spec.alias in merged.columns:
                raise FactorPoolComputeError(
                    ErrorCode.DUPLICATE_FIELD,
                    f"表达式别名与已有字段冲突: {expr_spec.alias}",
                    expression=expr_spec.expression,
                )
            tree, refs = parse_and_validate_expression(expr_spec.expression, available_names)
            merged[expr_spec.alias] = evaluate_expression(tree, merged, refs)
            available_names.add(expr_spec.alias)
            column_metas.append(
                ColumnMeta(
                    name=expr_spec.alias,
                    source_dataset=None,
                    source_field=None,
                    kind="expression",
                    expression=expr_spec.expression,
                )
            )

        key_metas = [
            ColumnMeta(name=k, source_dataset=primary_ds_id, source_field=k, kind="key")
            for k in key_cols
            if k in merged.columns
        ]
        ordered_cols = [m.name for m in [*key_metas, *column_metas] if m.name in merged.columns]
        final_df = merged[ordered_cols].reset_index(drop=True)

        summary: dict[str, Any] = {
            "primary_dataset": primary_ds_id,
            "datasets": list(specs_by_ds.keys()),
            "row_count": int(len(final_df)),
            "column_count": int(len(final_df.columns)),
            "null_counts": {col: int(final_df[col].isna().sum()) for col in final_df.columns},
        }
        return ComputeResult(data=final_df, columns=[*key_metas, *column_metas], summary=summary)

    @staticmethod
    def _validate_request(request: ComputeRequest) -> None:
        if request.start_date and request.end_date and request.end_date < request.start_date:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"结束日期 {request.end_date} 早于开始日期 {request.start_date}",
            )
        seen_names: set[str] = set()
        for spec in request.fields:
            out = spec.output_name
            if out in seen_names:
                raise FactorPoolComputeError(
                    ErrorCode.DUPLICATE_FIELD,
                    f"输出字段名重复: {out}",
                    dataset=spec.dataset,
                    field_name=spec.field,
                )
            seen_names.add(out)

    @staticmethod
    def _pick_primary_dataset(
        specs_by_ds: dict[str, list[ComputeFieldSpec]],
        metas: dict[str, DatasetMetadata],
    ) -> str:
        for ds_id in specs_by_ds:
            if not metas[ds_id].is_financial and metas[ds_id].has_time_axis:
                return ds_id
        return next(iter(specs_by_ds))

    def _compute_non_financial_dataset(
        self,
        ds_id: str,
        meta: DatasetMetadata,
        specs: list[ComputeFieldSpec],
        request: ComputeRequest,
    ) -> tuple[pd.DataFrame, list[ColumnMeta]]:
        calendar = build_trading_calendar(self.catalog.trading_days(ds_id))
        max_lag = required_non_financial_lag_periods(specs, frequency=meta.frequency)
        read_start = (
            calendar.expand_start_date(request.start_date, max_lag, frequency=meta.frequency)
            if (request.start_date and max_lag > 0 and meta.has_time_axis)
            else request.start_date
        )

        raw_fields = list(dict.fromkeys(s.field for s in specs))
        df, _ = self.reader.read(
            ds_id,
            fields=raw_fields,
            instruments=request.instruments if meta.has_instrument else None,
            start_date=read_start,
            end_date=request.end_date,
        )
        # Enrich calendar with observed dates from the extended read
        if not df.empty and meta.date_column and meta.date_column in df.columns and not meta.is_intraday:
            obs_dates = pd.to_datetime(df[meta.date_column]).dt.strftime("%Y-%m-%d").unique().tolist()
            calendar = build_trading_calendar(calendar.days, obs_dates)

        key_cols = self._dataset_key_columns(meta, df)
        out = df[key_cols].copy()
        col_metas: list[ColumnMeta] = []

        for spec in specs:
            out_name = spec.output_name
            if spec.is_raw:
                out[out_name] = df[spec.field]
                kind = "raw"
            elif spec.growth is not None:
                base_offset = spec.offset or 0
                delta = growth_comparison_offset_delta(spec.growth, basis=None, frequency=meta.frequency)
                cur = compute_non_financial_lag(df, meta, field_name=spec.field, lag_n=base_offset, calendar=calendar)
                prev = compute_non_financial_lag(
                    df, meta, field_name=spec.field, lag_n=base_offset + delta, calendar=calendar
                )
                out[out_name] = compute_growth_series(cur, prev)
                kind = "growth"
            else:
                out[out_name] = compute_non_financial_lag(
                    df, meta, field_name=spec.field, lag_n=spec.offset or 0, calendar=calendar
                )
                kind = "lag"

            col_metas.append(
                ColumnMeta(
                    name=out_name,
                    source_dataset=ds_id,
                    source_field=spec.field,
                    kind=kind,
                    offset=spec.offset,
                    growth=spec.growth.value if spec.growth else None,
                )
            )

        # Slice back to the user's exact [start_date, end_date] after computing lags
        if not out.empty and meta.has_time_axis and (request.start_date or request.end_date):
            filter_col = meta.date_column if (meta.date_column in out.columns) else meta.time_column
            if filter_col and filter_col in out.columns:
                date_strs = pd.to_datetime(out[filter_col]).dt.strftime("%Y-%m-%d")
                mask = pd.Series(True, index=out.index)
                if request.start_date:
                    mask &= date_strs >= request.start_date
                if request.end_date:
                    mask &= date_strs <= request.end_date
                out = out.loc[mask].reset_index(drop=True)

        return out, col_metas

    def _resolve_pit_eval_grid(
        self,
        primary_ds_id: str,
        primary_meta: DatasetMetadata,
        dataset_frames: dict[str, pd.DataFrame],
        request: ComputeRequest,
    ) -> tuple[list[str], list[str] | None]:
        if primary_ds_id in dataset_frames and not dataset_frames[primary_ds_id].empty:
            base = dataset_frames[primary_ds_id]
            dcol = primary_meta.date_column or primary_meta.time_column
            dates = sorted(pd.to_datetime(base[dcol]).dt.strftime("%Y-%m-%d").unique().tolist()) if dcol else []
            insts = (
                sorted(base[primary_meta.instrument_column].astype(str).unique().tolist())
                if primary_meta.instrument_column and primary_meta.instrument_column in base.columns
                else request.instruments
            )
            return dates, insts
        if request.as_of_date:
            return [request.as_of_date], request.instruments
        if request.end_date:
            return [request.end_date], request.instruments
        return [], request.instruments

    def _compute_financial_dataset(
        self,
        ds_id: str,
        meta: DatasetMetadata,
        specs: list[ComputeFieldSpec],
        request: ComputeRequest,
        *,
        eval_dates: list[str],
        eval_instruments: list[str] | None,
    ) -> tuple[pd.DataFrame, list[ColumnMeta]]:
        raw_fields = list(dict.fromkeys(s.field for s in specs))
        history_start = financial_history_start_date(
            min(eval_dates) if eval_dates else request.start_date, specs
        )
        max_end = max(eval_dates) if eval_dates else (request.end_date or request.as_of_date)

        statements, _ = self.pit_loader.load_statements(
            ds_id,
            fields=raw_fields,
            instruments=eval_instruments,
            history_start_date=history_start,
            end_date=max_end,
        )

        inst_col = meta.instrument_column
        key_cols = ([inst_col] if inst_col else []) + ["trading_date"]
        merged: pd.DataFrame | None = None
        col_metas: list[ColumnMeta] = []

        for spec in specs:
            fmeta = self.catalog.get_field(ds_id, spec.field)
            out_name = spec.output_name
            if spec.basis is None:
                # Raw financial query without PIT basis
                raw_out = statements[[c for c in [*key_cols, meta.disclosed_column, meta.report_period_column, spec.field] if c and c in statements.columns]].copy()
                raw_out = raw_out.rename(columns={spec.field: out_name})
                return raw_out, [ColumnMeta(name=out_name, source_dataset=ds_id, source_field=spec.field, kind="raw")]

            base_offset = spec.offset or 0
            cur_df = compute_financial_series(
                statements,
                instrument_col=inst_col,
                field_name=spec.field,
                basis=spec.basis,
                offset=base_offset,
                semantics=fmeta.semantics,
                eval_dates=eval_dates,
                eval_instruments=eval_instruments,
            )
            if spec.growth is not None:
                delta = growth_comparison_offset_delta(spec.growth, basis=spec.basis, frequency=meta.frequency)
                prev_df = compute_financial_series(
                    statements,
                    instrument_col=inst_col,
                    field_name=spec.field,
                    basis=spec.basis,
                    offset=base_offset + delta,
                    semantics=fmeta.semantics,
                    eval_dates=eval_dates,
                    eval_instruments=eval_instruments,
                )
                cur_df[out_name] = compute_growth_series(cur_df["value"], prev_df["value"])
                kind = "growth"
            else:
                cur_df[out_name] = cur_df["value"]
                kind = "financial"

            piece = cur_df[[*key_cols, out_name]]
            merged = piece if merged is None else pd.merge(merged, piece, on=key_cols, how="outer", sort=False)
            col_metas.append(
                ColumnMeta(
                    name=out_name,
                    source_dataset=ds_id,
                    source_field=spec.field,
                    kind=kind,
                    basis=spec.basis.value,
                    offset=spec.offset,
                    growth=spec.growth.value if spec.growth else None,
                )
            )

        return (merged if merged is not None else pd.DataFrame(columns=key_cols)), col_metas

    @staticmethod
    def _dataset_key_columns(meta: DatasetMetadata, df: pd.DataFrame) -> list[str]:
        cols: list[str] = []
        for c in (meta.instrument_column, meta.time_column, meta.date_column):
            if c and c in df.columns and c not in cols:
                cols.append(c)
        return cols

    def _align_all(
        self,
        primary_ds_id: str,
        frames: dict[str, pd.DataFrame],
        metas: dict[str, DatasetMetadata],
        request: ComputeRequest,
    ) -> tuple[pd.DataFrame, list[str]]:
        base = frames[primary_ds_id].copy()
        base_meta = metas[primary_ds_id]
        base_keys = self._dataset_key_columns(base_meta, base)
        if base_meta.is_financial and "trading_date" in base.columns and "trading_date" not in base_keys:
            base_keys.append("trading_date")

        for ds_id, other in frames.items():
            if ds_id == primary_ds_id:
                continue
            other_meta = metas[ds_id]
            right_df = other
            if not request.align_on:
                rename_map: dict[str, str] = {}
                if (
                    base_meta.instrument_column
                    and other_meta.instrument_column
                    and base_meta.instrument_column != other_meta.instrument_column
                    and other_meta.instrument_column in right_df.columns
                    and base_meta.instrument_column not in right_df.columns
                ):
                    rename_map[other_meta.instrument_column] = base_meta.instrument_column
                base_dt = base_meta.date_column or base_meta.time_column
                other_dt = other_meta.date_column or other_meta.time_column
                if (
                    base_dt
                    and other_dt
                    and base_dt != other_dt
                    and other_dt in right_df.columns
                    and base_dt not in right_df.columns
                ):
                    rename_map[other_dt] = base_dt
                if rename_map:
                    right_df = right_df.rename(columns=rename_map)
            join_keys = list(request.align_on) if request.align_on else [
                k for k in base_keys if k in right_df.columns
            ]
            base = align_datasets(base, right_df, join_keys=join_keys, right_dataset=ds_id)
        return base, base_keys
