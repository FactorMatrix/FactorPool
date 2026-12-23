"""End-to-end FQDB data access and basic compute orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from factorpool.fqdb.catalog import DatasetDescriptor, FQDBCatalog, _parse_iso_date
from factorpool.fqdb.errors import ErrorCode, FactorPoolComputeError
from factorpool.fqdb.query import FQDBDataAccess, QueryCoverage
from factorpool.fqdb.semantics import FieldMetadata

from .expression import evaluate_expression, parse_and_validate_expression
from .financial import (
    build_pit_period_map,
    compute_series_lag,
    evaluate_financial_basis_value,
    prepare_statement_frame,
)
from .growth import (
    compute_growth_scalar,
    compute_growth_series,
    growth_comparison_offset_delta,
)
from .spec import (
    AvailabilityRule,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
)


@dataclass(frozen=True)
class ComputeResult:
    """Computed table along with schema, coverage, and NULL statistics."""

    data: pd.DataFrame
    schema: tuple[dict[str, Any], ...]
    coverage: QueryCoverage
    null_stats: dict[str, dict[str, Any]]
    units: dict[str, str | None] = field(default_factory=dict)

    def preview_records(self, limit: int = 100) -> list[dict[str, Any]]:
        head = self.data.head(limit)
        records: list[dict[str, Any]] = []
        for row in head.to_dict(orient="records"):
            cleaned: dict[str, Any] = {}
            for k, v in row.items():
                if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
                    cleaned[k] = None
                elif isinstance(v, pd.Timestamp):
                    cleaned[k] = v.date().isoformat()
                elif isinstance(v, date):
                    cleaned[k] = v.isoformat()
                else:
                    cleaned[k] = v
            records.append(cleaned)
        return records

    def to_response_dict(self, preview_limit: int = 100) -> dict[str, Any]:
        return {
            "row_count": len(self.data),
            "columns": list(self.data.columns),
            "schema": list(self.schema),
            "units": self.units,
            "null_stats": self.null_stats,
            "coverage": self.coverage.to_dict(),
            "preview": self.preview_records(limit=preview_limit),
        }


class ComputeEngine:
    """Executes validated FQDB queries, financial bases, growth rates, lags, and arithmetic."""

    def __init__(self, data_access: FQDBDataAccess | FQDBCatalog) -> None:
        if isinstance(data_access, FQDBCatalog):
            self.data_access = FQDBDataAccess(data_access)
        else:
            self.data_access = data_access

    def validate_request(self, request: ComputeRequest) -> dict[str, Any]:
        """Validate all datasets, fields, semantics, suffixes, and expressions without reading data."""
        primary_ds = self.data_access.get_dataset(request.primary_dataset)
        start = _parse_iso_date(request.start_date)
        end = _parse_iso_date(request.end_date)
        if start and end and start > end:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"开始日期 {start.isoformat()} 晚于结束日期 {end.isoformat()}",
                dataset=request.primary_dataset,
            )

        numeric_outputs: set[str] = set()
        resolved_fields: list[dict[str, Any]] = []

        for spec in request.fields:
            ds = self.data_access.get_dataset(spec.dataset)
            if spec.field not in ds.fields:
                raise FactorPoolComputeError(
                    ErrorCode.FIELD_NOT_FOUND,
                    f"字段 {spec.field} 不存在于数据集 {spec.dataset}",
                    dataset=spec.dataset,
                    field_name=spec.field,
                )
            meta = ds.fields[spec.field]
            spec.validate_against_metadata(
                meta,
                dataset_frequency=ds.frequency,
                is_financial_dataset=ds.is_financial_statement,
            )
            if spec.basis is not None and request.strict_pit and not ds.has_pit_metadata:
                raise FactorPoolComputeError(
                    ErrorCode.PIT_UNAVAILABLE,
                    f"数据集 {spec.dataset} 缺少 PIT 元数据，无法在严格 PIT 模式下计算 _{spec.basis.value}",
                    dataset=spec.dataset,
                    field_name=spec.field,
                )

            if meta.is_numeric or spec.basis is not None or spec.growth is not None or spec.offset is not None:
                numeric_outputs.add(spec.output_name)

            resolved_fields.append({
                "dataset": spec.dataset,
                "field": spec.field,
                "basis": spec.basis.value if spec.basis else None,
                "offset": spec.offset,
                "growth": spec.growth.value if spec.growth else None,
                "output_name": spec.output_name,
                "semantics": meta.semantics.value,
                "unit": meta.unit,
            })

        resolved_expressions: list[dict[str, Any]] = []
        available_for_expr = set(numeric_outputs)
        for expr in request.expressions:
            _, refs = parse_and_validate_expression(expr.expression, available_for_expr)
            available_for_expr.add(expr.alias)
            resolved_expressions.append({
                "expression": expr.expression,
                "alias": expr.alias,
                "references": refs,
            })

        return {
            "valid": True,
            "primary_dataset": primary_ds.dataset_id,
            "fields": resolved_fields,
            "expressions": resolved_expressions,
        }

    def execute(self, request: ComputeRequest) -> ComputeResult:
        """Validate and execute a ComputeRequest end-to-end."""
        self.validate_request(request)

        primary_ds = self.data_access.get_dataset(request.primary_dataset)
        req_start = _parse_iso_date(request.start_date)
        req_end = _parse_iso_date(request.end_date)

        primary_specs = [s for s in request.fields if s.dataset == request.primary_dataset]
        fin_specs = [s for s in request.fields if s.basis is not None]
        non_primary_non_fin = [
            s for s in request.fields if s.dataset != request.primary_dataset and s.basis is None
        ]

        availability_map: dict[str, dict[str, Any]] = {}
        warnings: list[str] = []
        used_datasets: list[str] = [request.primary_dataset]
        units: dict[str, str | None] = {}
        schema_entries: list[dict[str, Any]] = []

        # 1. Build base grid from primary dataset or explicit as_of_dates.
        if primary_ds.is_financial_statement and fin_specs:
            base_df, key_cols, fin_avail = self._build_financial_primary_grid(
                primary_ds, request, req_start, req_end
            )
            availability_map[primary_ds.dataset_id] = fin_avail
        else:
            raw_primary_fields = list(dict.fromkeys(s.field for s in primary_specs))
            base_df, primary_cov = self.data_access.query_raw(
                primary_ds.dataset_id,
                fields=raw_primary_fields if raw_primary_fields else None,
                instruments=request.instruments,
                start_date=req_start,
                end_date=req_end,
            )
            availability_map.update(primary_cov.availability)
            key_cols = [
                c for c in (primary_ds.instrument_column, primary_ds.time_column) if c and c in base_df.columns
            ]

        if len(base_df) > request.max_rows:
            raise FactorPoolComputeError(
                ErrorCode.RESOURCE_LIMIT,
                f"查询结果行数 ({len(base_df)}) 超过限额 ({request.max_rows})",
                dataset=request.primary_dataset,
                hint="请缩小日期区间或标的集合后重试",
            )

        out_df = base_df[key_cols].copy() if key_cols else pd.DataFrame(index=base_df.index)
        for kc in key_cols:
            meta = primary_ds.fields.get(kc)
            schema_entries.append({
                "name": kc,
                "type": meta.data_type if meta else "string",
                "role": "key",
                "unit": meta.unit if meta else None,
            })

        # 2. Compute non-financial specs on primary dataset (raw, lag, growth).
        for spec in primary_specs:
            if spec.basis is not None:
                continue
            meta = primary_ds.fields[spec.field]
            col_series = self._compute_non_financial_spec(base_df, primary_ds, spec)
            out_df[spec.output_name] = col_series
            units[spec.output_name] = None if spec.growth is not None else meta.unit
            schema_entries.append({
                "name": spec.output_name,
                "type": "float64" if (spec.offset is not None or spec.growth is not None or meta.is_numeric) else meta.data_type,
                "role": "computed" if not spec.is_raw else "raw",
                "source_dataset": spec.dataset,
                "source_field": spec.field,
                "unit": units[spec.output_name],
            })

        # 3. Align non-primary non-financial datasets explicitly on shared key columns.
        if non_primary_non_fin:
            by_ds: dict[str, list[ComputeFieldSpec]] = {}
            for s in non_primary_non_fin:
                by_ds.setdefault(s.dataset, []).append(s)
            for ds_id, specs in by_ds.items():
                if ds_id not in used_datasets:
                    used_datasets.append(ds_id)
                sec_ds = self.data_access.get_dataset(ds_id)
                sec_raw_fields = list(dict.fromkeys(s.field for s in specs))
                sec_df, sec_cov = self.data_access.query_raw(
                    ds_id,
                    fields=sec_raw_fields,
                    instruments=request.instruments if sec_ds.instrument_column else None,
                    start_date=req_start,
                    end_date=req_end,
                )
                availability_map.update(sec_cov.availability)
                join_keys = self._resolve_join_keys(primary_ds, sec_ds, key_cols)
                sec_projected = sec_df[join_keys].copy()
                for spec in specs:
                    sec_projected[spec.output_name] = self._compute_non_financial_spec(sec_df, sec_ds, spec)
                    meta = sec_ds.fields[spec.field]
                    units[spec.output_name] = None if spec.growth is not None else meta.unit
                    schema_entries.append({
                        "name": spec.output_name,
                        "type": "float64" if (spec.offset is not None or spec.growth is not None or meta.is_numeric) else meta.data_type,
                        "role": "computed" if not spec.is_raw else "raw",
                        "source_dataset": ds_id,
                        "source_field": spec.field,
                        "unit": units[spec.output_name],
                    })
                out_df = self.data_access.align_datasets(
                    out_df,
                    sec_projected,
                    join_keys=join_keys,
                    how="left",
                    primary_dataset=primary_ds.dataset_id,
                    secondary_dataset=ds_id,
                )

        # 4. Evaluate PIT financial specs on the output grid.
        if fin_specs:
            fin_by_ds: dict[str, list[ComputeFieldSpec]] = {}
            for s in fin_specs:
                fin_by_ds.setdefault(s.dataset, []).append(s)

            inst_col = primary_ds.instrument_column or "instrument"
            time_col = "as_of_date" if "as_of_date" in out_df.columns else primary_ds.time_column
            if not time_col or time_col not in out_df.columns or inst_col not in out_df.columns:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_ALIGNMENT,
                    "财务 PIT 计算要求输出网格包含标的和日期列",
                    dataset=primary_ds.dataset_id,
                )

            for fin_ds_id, specs in fin_by_ds.items():
                if fin_ds_id not in used_datasets:
                    used_datasets.append(fin_ds_id)
                fin_ds = self.data_access.get_dataset(fin_ds_id)
                fin_fields = list(dict.fromkeys(s.field for s in specs))
                max_offset = max(
                    (s.offset or 0) + (growth_comparison_offset_delta(s.growth, basis=s.basis) if s.growth else 0)
                    for s in specs
                )
                lookback_days = max(365 * 6, (max_offset + 8) * 100)
                grid_instruments = (
                    list(request.instruments)
                    if request.instruments
                    else sorted(out_df[inst_col].dropna().unique().tolist())
                )
                stmt_df, fin_avail = self.data_access.query_pit_statements(
                    fin_ds_id,
                    fields=fin_fields,
                    instruments=grid_instruments if grid_instruments else None,
                    start_date=req_start,
                    end_date=req_end,
                    lookback_days=lookback_days,
                    strict_pit=request.strict_pit,
                )
                availability_map[fin_ds_id] = fin_avail.to_dict()
                prepared_stmts = prepare_statement_frame(stmt_df) if not stmt_df.empty else pd.DataFrame()
                fin_inst_col = fin_ds.instrument_column or "instrument"
                stmts_by_inst: dict[str, pd.DataFrame] = {}
                if not prepared_stmts.empty:
                    for inst_val, grp in prepared_stmts.groupby(fin_inst_col, sort=False):
                        stmts_by_inst[str(inst_val)] = grp

                pit_cache: dict[tuple[str, str, date, int], dict[tuple[int, int], float]] = {}
                grid_insts = out_df[inst_col].astype(str).tolist()
                grid_dates = [_parse_iso_date(v) for v in out_df[time_col].tolist()]

                for spec in specs:
                    assert spec.basis is not None and spec.offset is not None
                    meta = fin_ds.fields[spec.field]
                    values: list[float] = []
                    for inst_val, dt_val in zip(grid_insts, grid_dates):
                        if dt_val is None or inst_val not in stmts_by_inst:
                            values.append(np.nan)
                            continue
                        cache_key = (inst_val, spec.field, dt_val, spec.fiscal_year_end_month)
                        period_map = pit_cache.get(cache_key)
                        if period_map is None:
                            period_map = build_pit_period_map(
                                stmts_by_inst[inst_val],
                                spec.field,
                                dt_val,
                                availability_rule=request.availability_rule,
                                fiscal_year_end_month=spec.fiscal_year_end_month,
                            )
                            pit_cache[cache_key] = period_map

                        cur_val = evaluate_financial_basis_value(
                            period_map, spec.basis, spec.offset, meta.semantics
                        )
                        if spec.growth is not None:
                            delta = growth_comparison_offset_delta(spec.growth, basis=spec.basis)
                            prev_val = evaluate_financial_basis_value(
                                period_map, spec.basis, spec.offset + delta, meta.semantics
                            )
                            final_val = compute_growth_scalar(cur_val, prev_val)
                        else:
                            final_val = cur_val
                        values.append(np.nan if final_val is None else float(final_val))

                    out_df[spec.output_name] = pd.Series(values, index=out_df.index, dtype="float64")
                    units[spec.output_name] = None if spec.growth is not None else meta.unit
                    schema_entries.append({
                        "name": spec.output_name,
                        "type": "float64",
                        "role": "computed",
                        "source_dataset": fin_ds_id,
                        "source_field": spec.field,
                        "basis": spec.basis.value,
                        "offset": spec.offset,
                        "growth": spec.growth.value if spec.growth else None,
                        "unit": units[spec.output_name],
                    })

        # 5. Evaluate safe four-operation arithmetic expressions.
        if request.expressions:
            numeric_cols: dict[str, pd.Series] = {}
            for col in out_df.columns:
                if col not in key_cols and pd.api.types.is_numeric_dtype(out_df[col]):
                    numeric_cols[col] = out_df[col]
            for expr in request.expressions:
                evaluated = evaluate_expression(expr.expression, numeric_cols, out_df.index)
                out_df[expr.alias] = evaluated
                numeric_cols[expr.alias] = evaluated
                units[expr.alias] = None
                schema_entries.append({
                    "name": expr.alias,
                    "type": "float64",
                    "role": "expression",
                    "expression": expr.expression,
                    "unit": None,
                })

        # 6. Compute coverage and NULL statistics.
        time_col_out = "as_of_date" if "as_of_date" in out_df.columns else primary_ds.time_column
        actual_start, actual_end = _date_bounds(out_df, time_col_out)
        if out_df.empty:
            warnings.append("请求区间在当前数据覆盖范围内无匹配数据行，已返回带 Schema 的空结果")

        null_stats: dict[str, dict[str, Any]] = {}
        total_rows = len(out_df)
        for col in out_df.columns:
            null_cnt = int(out_df[col].isna().sum())
            null_stats[col] = {
                "null_count": null_cnt,
                "non_null_count": total_rows - null_cnt,
                "null_ratio": (null_cnt / total_rows) if total_rows > 0 else 0.0,
            }

        coverage = QueryCoverage(
            datasets=tuple(used_datasets),
            requested_start=req_start.isoformat() if req_start else None,
            requested_end=req_end.isoformat() if req_end else None,
            actual_start=actual_start,
            actual_end=actual_end,
            row_count=total_rows,
            availability=availability_map,
            warnings=tuple(warnings),
        )
        return ComputeResult(
            data=out_df,
            schema=tuple(schema_entries),
            coverage=coverage,
            null_stats=null_stats,
            units=units,
        )

    def _build_financial_primary_grid(
        self,
        fin_ds: DatasetDescriptor,
        request: ComputeRequest,
        req_start: date | None,
        req_end: date | None,
    ) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
        inst_col = fin_ds.instrument_column or "instrument"
        if request.as_of_dates:
            dates = sorted({_parse_iso_date(d) for d in request.as_of_dates if _parse_iso_date(d) is not None})
            avail = self.data_access.check_availability(fin_ds.dataset_id, req_start, req_end)
            if request.instruments:
                insts = list(request.instruments)
            else:
                raw_inst, _ = self.data_access.query_raw(
                    fin_ds.dataset_id,
                    fields=[inst_col],
                    start_date=fin_ds.provided_start,
                    end_date=req_end or (dates[-1] if dates else None),
                )
                insts = sorted(raw_inst[inst_col].dropna().astype(str).unique().tolist())
            rows = [{inst_col: inst, "as_of_date": d} for inst in insts for d in dates]
            grid = pd.DataFrame(rows, columns=[inst_col, "as_of_date"])
            return grid, [inst_col, "as_of_date"], avail.to_dict()

        raw_df, cov = self.data_access.query_raw(
            fin_ds.dataset_id,
            fields=[inst_col, "disclosed_on"],
            instruments=request.instruments,
            start_date=req_start,
            end_date=req_end,
        )
        if raw_df.empty:
            grid = pd.DataFrame(columns=[inst_col, "as_of_date"])
        else:
            grid = (
                raw_df[[inst_col, "disclosed_on"]]
                .rename(columns={"disclosed_on": "as_of_date"})
                .drop_duplicates()
                .sort_values([inst_col, "as_of_date"], kind="mergesort")
                .reset_index(drop=True)
            )
        return grid, [inst_col, "as_of_date"], cov.availability.get(fin_ds.dataset_id, {})

    @staticmethod
    def _compute_non_financial_spec(
        df: pd.DataFrame,
        ds: DatasetDescriptor,
        spec: ComputeFieldSpec,
    ) -> pd.Series:
        if spec.is_raw:
            return df[spec.field]
        assert spec.offset is not None
        base_series = compute_series_lag(
            df,
            field_name=spec.field,
            offset=spec.offset,
            time_column=ds.time_column,
            instrument_column=ds.instrument_column,
            frequency=ds.frequency,
        )
        if spec.growth is None:
            return base_series
        delta = growth_comparison_offset_delta(spec.growth, basis=None, frequency=ds.frequency)
        prev_series = compute_series_lag(
            df,
            field_name=spec.field,
            offset=spec.offset + delta,
            time_column=ds.time_column,
            instrument_column=ds.instrument_column,
            frequency=ds.frequency,
        )
        return compute_growth_series(base_series, prev_series)

    @staticmethod
    def _resolve_join_keys(
        primary_ds: DatasetDescriptor,
        secondary_ds: DatasetDescriptor,
        primary_key_cols: list[str],
    ) -> list[str]:
        keys: list[str] = []
        if primary_ds.instrument_column and secondary_ds.instrument_column == primary_ds.instrument_column:
            if primary_ds.instrument_column in primary_key_cols:
                keys.append(primary_ds.instrument_column)
        if primary_ds.time_column and secondary_ds.time_column == primary_ds.time_column:
            if primary_ds.time_column in primary_key_cols:
                keys.append(primary_ds.time_column)
        if not keys:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIGNMENT,
                f"数据集 {primary_ds.dataset_id} 与 {secondary_ds.dataset_id} 缺少一致的显式关联键",
                dataset=secondary_ds.dataset_id,
                hint="跨数据集计算要求具有一致的标的和/或时间对齐键",
            )
        return keys


def _date_bounds(df: pd.DataFrame, time_col: str | None) -> tuple[str | None, str | None]:
    if df.empty or not time_col or time_col not in df.columns:
        return None, None
    valid = pd.to_datetime(df[time_col], errors="coerce").dropna()
    if valid.empty:
        return None, None
    return valid.min().date().isoformat(), valid.max().date().isoformat()
