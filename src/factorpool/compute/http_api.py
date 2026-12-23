"""FastAPI HTTP router for the FactorPool FQDB Data & Compute Workbench."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from factorpool.exporters import export_result
from factorpool.fqdb import FQDBCatalog, FQDBDataAccess, FactorPoolComputeError

from .engine import ComputeEngine
from .spec import AvailabilityRule, ComputeFieldSpec, ComputeRequest, ExpressionSpec


class FieldSpecPayload(BaseModel):
    dataset: str
    field: str
    basis: str | None = None
    offset: int | None = None
    growth: str | None = None
    alias: str | None = None
    fiscal_year_end_month: int = 12


class ExpressionPayload(BaseModel):
    expression: str
    alias: str


class ComputeRequestPayload(BaseModel):
    primary_dataset: str
    fields: list[FieldSpecPayload] = Field(default_factory=list)
    expressions: list[ExpressionPayload] = Field(default_factory=list)
    instruments: list[str] | None = None
    start_date: str | None = None
    end_date: str | None = None
    output_frequency: str | None = None
    availability_rule: str = AvailabilityRule.NEXT_TRADING_DAY.value
    strict_pit: bool = True
    as_of_dates: list[str] | None = None
    preview_limit: int = 100


class ExportRequestPayload(ComputeRequestPayload):
    format: str = "csv"


def _to_compute_request(payload: ComputeRequestPayload) -> ComputeRequest:
    try:
        rule = AvailabilityRule(payload.availability_rule)
    except ValueError as exc:
        raise FactorPoolComputeError(
            "INVALID_QUERY",
            f"不支持的公告生效规则: {payload.availability_rule}",
            hint="仅支持 next_trading_day 或 same_day",
        ) from exc

    return ComputeRequest(
        primary_dataset=payload.primary_dataset,
        fields=tuple(
            ComputeFieldSpec(
                dataset=f.dataset,
                field=f.field,
                basis=f.basis,
                offset=f.offset,
                growth=f.growth,
                alias=f.alias,
                fiscal_year_end_month=f.fiscal_year_end_month,
            )
            for f in payload.fields
        ),
        expressions=tuple(
            ExpressionSpec(expression=e.expression, alias=e.alias)
            for e in payload.expressions
        ),
        instruments=tuple(payload.instruments) if payload.instruments else None,
        start_date=payload.start_date,
        end_date=payload.end_date,
        output_frequency=payload.output_frequency,
        availability_rule=rule,
        strict_pit=payload.strict_pit,
        as_of_dates=tuple(payload.as_of_dates) if payload.as_of_dates else None,
    )


def create_fqdb_router(engine: ComputeEngine) -> APIRouter:
    """Create FastAPI router exposing FQDB discovery, validation, compute, and export."""
    router = APIRouter(prefix="/api/fqdb", tags=["fqdb-compute"])

    def _error_response(exc: FactorPoolComputeError) -> JSONResponse:
        status_map = {
            "DATASET_NOT_FOUND": 404,
            "FIELD_NOT_FOUND": 400,
            "AMBIGUOUS_FIELD": 400,
            "INVALID_FIELD_SEMANTICS": 400,
            "INVALID_COMPUTE_SPEC": 400,
            "INVALID_EXPRESSION": 400,
            "INVALID_ALIAS": 400,
            "DUPLICATE_FIELD": 400,
            "INVALID_QUERY": 400,
            "INVALID_ALIGNMENT": 400,
            "DATA_NOT_AVAILABLE": 409,
            "DATA_READ_ERROR": 500,
            "PIT_UNAVAILABLE": 400,
            "RESOURCE_LIMIT": 413,
            "TASK_CANCELLED": 499,
        }
        return JSONResponse(
            status_code=status_map.get(exc.code.value, 400),
            content={"error": exc.format_message(), "detail": exc.to_dict()},
        )

    @router.get("/datasets")
    def list_datasets() -> Any:
        try:
            return {"datasets": engine.data_access.list_datasets()}
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    @router.get("/datasets/{dataset_id:path}/fields")
    def list_fields(dataset_id: str) -> Any:
        try:
            ds = engine.data_access.get_dataset(dataset_id)
            return {
                "dataset": ds.to_summary_dict(),
                "fields": engine.data_access.list_fields(dataset_id),
            }
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    @router.get("/availability")
    def check_availability(dataset: str, start_date: str | None = None, end_date: str | None = None) -> Any:
        try:
            report = engine.data_access.check_availability(dataset, start_date, end_date)
            return report.to_dict()
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    @router.post("/compute/validate")
    def validate_compute(payload: ComputeRequestPayload) -> Any:
        try:
            req = _to_compute_request(payload)
            return engine.validate_request(req)
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    @router.post("/compute/execute")
    def execute_compute(payload: ComputeRequestPayload) -> Any:
        try:
            req = _to_compute_request(payload)
            result = engine.execute(req)
            return result.to_response_dict(preview_limit=payload.preview_limit)
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    @router.post("/compute/export")
    def export_compute(payload: ExportRequestPayload) -> Any:
        try:
            req = _to_compute_request(payload)
            result = engine.execute(req)
            data = export_result(result, payload.format)
            fmt = payload.format.strip().lower().lstrip(".")
            media_types = {
                "csv": "text/csv; charset=utf-8",
                "parquet": "application/octet-stream",
                "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "dta": "application/octet-stream",
            }
            return Response(
                content=data,
                media_type=media_types.get(fmt, "application/octet-stream"),
                headers={"Content-Disposition": f'attachment; filename="factorpool_compute.{fmt}"'},
            )
        except FactorPoolComputeError as exc:
            return _error_response(exc)

    return router


def create_app(root: str | None = None) -> FastAPI:
    """Create standalone FastAPI app for local workbench integration or reverse proxying."""
    catalog = FQDBCatalog(root=root)
    engine = ComputeEngine(FQDBDataAccess(catalog))
    app = FastAPI(title="FactorPool FQDB Data & Compute API", version="1.0.0")
    app.include_router(create_fqdb_router(engine))
    return app
