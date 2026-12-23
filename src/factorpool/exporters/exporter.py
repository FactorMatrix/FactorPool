"""Result exporters (CSV, Parquet, Excel, Stata) with strict naming and NULL preservation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import pandas as pd

from factorpool.compute.engine import ComputeResult
from factorpool.data.errors import ErrorCode, FactorPoolComputeError

STATA_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
STATA_RESERVED_WORDS = frozenset({
    "_all", "_b", "_coef", "_cons", "_n", "_N", "_pi", "_pred", "_rc", "_skip",
    "aggregate", "array", "boolean", "break", "byte", "case", "catch", "class",
    "colvector", "complex", "const", "continue", "default", "delegate", "delete",
    "do", "double", "else", "eltypedef", "end", "enum", "explicit", "export",
    "external", "float", "for", "friend", "function", "global", "goto", "if",
    "inline", "int", "local", "long", "NULL", "pragma", "protected", "quad",
    "rowvector", "short", "signed", "static", "string", "struct", "switch",
    "template", "this", "throw", "transmorphic", "try", "typedef", "typename",
    "union", "unsigned", "using", "version", "virtual", "void", "volatile",
    "while", "with", "in", "of",
})

SUPPORTED_FORMATS = frozenset({"csv", "parquet", "xlsx", "dta"})


def validate_stata_columns(columns: list[str]) -> None:
    """Validate Stata variable name rules without silent truncation or random suffixes."""
    seen_lower: set[str] = set()
    for col in columns:
        if len(col) > 32:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIAS,
                f"Stata 导出字段名超过 32 字符限制: {col}（长度 {len(col)}）",
                field_name=col,
                hint="请为该字段指定不超过 32 字符的显式别名，系统不自动截断或加随机编号",
            )
        if not STATA_NAME_PATTERN.match(col):
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIAS,
                f"Stata 导出字段名包含非法字符: {col}",
                field_name=col,
                hint="Stata 变量名须以字母或下划线开头，仅含 ASCII 字母、数字和下划线",
            )
        if col in STATA_RESERVED_WORDS:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIAS,
                f"Stata 导出字段名命中保留字: {col}",
                field_name=col,
                hint="请为该字段指定非保留字别名",
            )
        lowered = col.lower()
        if lowered in seen_lower:
            raise FactorPoolComputeError(
                ErrorCode.DUPLICATE_FIELD,
                f"Stata 导出字段名存在重复冲突: {col}",
                field_name=col,
            )
        seen_lower.add(lowered)


def export_dataframe(
    df: pd.DataFrame,
    fmt: str,
    target: str | Path | None = None,
) -> bytes:
    """Export ComputeResult to CSV, Parquet, Excel (.xlsx), or Stata (.dta).

    Preserves source units, standard/aliased column names, and NULL values
    (never converting NULL/NaN into 0).
    """
    norm_fmt = fmt.strip().lower().lstrip(".")
    if norm_fmt not in SUPPORTED_FORMATS:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_QUERY,
            f"不支持的导出格式: {fmt}",
            hint=f"支持格式: {', '.join(sorted(SUPPORTED_FORMATS))}",
        )

    df = df.copy()
    buf = BytesIO()

    if norm_fmt == "csv":
        text = df.to_csv(index=False, na_rep="")
        payload = text.encode("utf-8")
    elif norm_fmt == "parquet":
        df.to_parquet(buf, index=False, engine="pyarrow")
        payload = buf.getvalue()
    elif norm_fmt == "xlsx":
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="compute_result")
        payload = buf.getvalue()
    elif norm_fmt == "dta":
        validate_stata_columns(list(df.columns))
        stata_df = df.copy()
        for col in stata_df.columns:
            if pd.api.types.is_object_dtype(stata_df[col]):
                sample = stata_df[col].dropna()
                if sample.empty:
                    stata_df[col] = pd.Series(float("nan"), index=stata_df.index, dtype="float64")
                elif hasattr(sample.iloc[0], "isoformat"):
                    stata_df[col] = pd.to_datetime(stata_df[col])
        stata_df.to_stata(buf, write_index=False, version=118)
        payload = buf.getvalue()
    else:
        raise AssertionError("unreachable")

    if target is not None:
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(payload)

    return payload


def export_result(
    result: ComputeResult,
    fmt: str,
    target: str | Path | None = None,
) -> bytes:
    """Export ComputeResult via export_dataframe."""
    return export_dataframe(result.data, fmt, target=target)
