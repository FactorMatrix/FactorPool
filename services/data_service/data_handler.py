"""Universal data catalog, Parquet registration, preview, compute, and export handler for gRPC DataService."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from factorpool.compute import (
    ComputeEngine,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
    GrowthType,
)
from factorpool.data import AUTO_AXIS, DataCatalog, DataReader, ErrorCode, FactorPoolComputeError
from factorpool.exporters import export_dataframe

_CONTENT_TYPES = {
    "csv": "text/csv; charset=utf-8",
    "parquet": "application/octet-stream",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "dta": "application/octet-stream",
}


class DataServiceHandler:
    """Lazy universal data handler shared by DataService RPCs (FQDB + custom Parquet)."""

    def __init__(
        self,
        catalog_root: str | Path | None = None,
        data_root: str | Path | None = None,
        *,
        catalog: DataCatalog | None = None,
    ) -> None:
        self._catalog_root = catalog_root
        self._data_root = data_root
        self._catalog = catalog

    @property
    def catalog(self) -> DataCatalog:
        if self._catalog is None:
            self._catalog = DataCatalog(
                catalog_root=self._catalog_root,
                data_root=self._data_root,
            )
        return self._catalog

    def get_catalog(self) -> dict[str, Any]:
        return self.catalog.summary()

    def register_dataset(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(payload.get("dataset_id") or "").strip()
        raw_path = payload.get("path")
        if not dataset_id or not raw_path:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                "注册 Parquet 数据集必须提供 dataset_id 与 path",
            )

        def _axis_arg(key: str) -> str | None:
            if key not in payload:
                return AUTO_AXIS
            val = payload[key]
            if val is None or str(val).strip() == "":
                return None
            return str(val).strip()

        meta = self.catalog.register_parquet(
            dataset_id,
            raw_path,
            title=payload.get("title") or None,
            market=str(payload.get("market") or "custom"),
            asset=str(payload.get("asset") or "generic"),
            category=str(payload.get("category") or "custom"),
            frequency=str(payload.get("frequency") or "static"),
            instrument_column=_axis_arg("instrument_column"),
            time_column=_axis_arg("time_column"),
            date_column=_axis_arg("date_column"),
            disclosed_column=_axis_arg("disclosed_column"),
            report_period_column=_axis_arg("report_period_column"),
            is_financial=payload.get("is_financial"),
            is_event=payload.get("is_event"),
            is_intraday=payload.get("is_intraday"),
            partitioning=payload.get("partitioning", "hive"),
            date_encoding=payload.get("date_encoding") or None,
            field_semantics=payload.get("field_semantics") or {},
            field_descriptions=payload.get("field_descriptions") or {},
            field_units=payload.get("field_units") or {},
            field_groups=payload.get("field_groups") or {},
        )
        return {"registered": True, "dataset": meta.to_dict()}

    def unregister_dataset(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(payload.get("dataset_id") or "").strip()
        if not dataset_id:
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, "取消注册必须提供 dataset_id")
        removed = self.catalog.unregister_dataset(dataset_id)
        return {"dataset_id": dataset_id, "removed": removed}

    def preview(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(payload.get("dataset") or "").strip()
        if not dataset_id:
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, "preview 请求必须指定 dataset")
        fields = payload.get("fields")
        instruments = payload.get("instruments")
        start_date = payload.get("start_date")
        end_date = payload.get("end_date")
        limit = max(1, min(int(payload.get("limit") or 100), 1000))

        reader = DataReader(self.catalog)
        df, meta = reader.read(
            dataset_id,
            fields=fields,
            instruments=instruments,
            start_date=start_date,
            end_date=end_date,
        )
        head = df.head(limit)
        records = head.where(head.notna(), None).to_dict(orient="records")
        clean_rows = [
            {k: (v.isoformat() if hasattr(v, "isoformat") and callable(v.isoformat) else v) for k, v in row.items()}
            for row in records
        ]
        return {
            "dataset": meta.dataset_id,
            "source_type": meta.source_type,
            "columns": list(df.columns),
            "row_count": int(len(df)),
            "preview_count": int(len(clean_rows)),
            "rows": clean_rows,
        }

    def _parse_compute_request(self, payload: dict[str, Any]) -> ComputeRequest:
        raw_fields = payload.get("fields") or []
        if not isinstance(raw_fields, list) or not raw_fields:
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, "compute 请求必须至少包含一个字段配置")

        field_specs: list[ComputeFieldSpec] = []
        for item in raw_fields:
            if not isinstance(item, dict):
                raise FactorPoolComputeError(ErrorCode.INVALID_COMPUTE_SPEC, "字段配置必须为对象")
            basis_val = item.get("basis")
            growth_val = item.get("growth")
            field_specs.append(
                ComputeFieldSpec(
                    dataset=str(item.get("dataset") or ""),
                    field=str(item.get("field") or ""),
                    basis=FinancialBasis(basis_val) if basis_val else None,
                    offset=item.get("offset"),
                    growth=GrowthType(growth_val) if growth_val else None,
                    alias=item.get("alias") or None,
                )
            )

        expr_specs: list[ExpressionSpec] = []
        for item in payload.get("expressions") or []:
            if not isinstance(item, dict):
                raise FactorPoolComputeError(ErrorCode.INVALID_EXPRESSION, "表达式配置必须为对象")
            expr_specs.append(
                ExpressionSpec(
                    expression=str(item.get("expression") or ""),
                    alias=str(item.get("alias") or ""),
                )
            )

        return ComputeRequest(
            fields=tuple(field_specs),
            expressions=tuple(expr_specs),
            instruments=payload.get("instruments") or None,
            start_date=payload.get("start_date") or None,
            end_date=payload.get("end_date") or None,
            as_of_date=payload.get("as_of_date") or None,
            align_on=tuple(payload.get("align_on") or ()),
        )

    def compute(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = self._parse_compute_request(payload)
        limit = max(1, min(int(payload.get("limit") or 200), 2000))
        engine = ComputeEngine(self.catalog)
        result = engine.execute(req)
        return result.to_preview_dict(limit=limit)

    def export(self, payload: dict[str, Any]) -> tuple[bytes, str, str]:
        fmt = str(payload.get("format") or "csv").lower().lstrip(".")
        if fmt not in _CONTENT_TYPES:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                f"不支持的导出格式: {fmt}",
                hint="支持 csv、parquet、xlsx、dta",
            )
        req = self._parse_compute_request(payload)
        engine = ComputeEngine(self.catalog)
        result = engine.execute(req)
        raw_bytes = export_dataframe(result.data, fmt)
        filename = f"factorpool_export.{fmt}"
        return raw_bytes, _CONTENT_TYPES[fmt], filename

    @staticmethod
    def parse_json_bytes(raw: bytes) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, f"无效的 JSON 请求体: {exc}") from exc
        if not isinstance(obj, dict):
            raise FactorPoolComputeError(ErrorCode.INVALID_QUERY, "请求体必须为 JSON 对象")
        return obj
