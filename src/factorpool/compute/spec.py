"""Structured compute specifications, suffix rules, and canonical naming."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
import re
from typing import Any

from factorpool.data.errors import ErrorCode, FactorPoolComputeError
from factorpool.data.semantics import FieldMetadata, FieldSemantics


class FinancialBasis(str, Enum):
    """Supported financial reporting bases."""

    LF = "lf"
    MRQ = "mrq"
    TTM = "ttm"
    LYR = "lyr"
    YTD = "ytd"


class GrowthType(str, Enum):
    """Supported growth rate suffixes."""

    YOY = "yoy"
    QOQ = "qoq"
    MOM = "mom"


class AvailabilityRule(str, Enum):
    """PIT disclosure availability rule."""

    NEXT_TRADING_DAY = "next_trading_day"
    SAME_DAY = "same_day"


ALIAS_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
FINANCIAL_BASES = frozenset(b.value for b in FinancialBasis)
GROWTH_TYPES = frozenset(g.value for g in GrowthType)


def validate_alias(alias: str, *, expression: str | None = None) -> str:
    """Validate lowercase snake_case alias without spaces, brackets, or operators."""
    if not isinstance(alias, str) or not alias or not ALIAS_PATTERN.match(alias):
        raise FactorPoolComputeError(
            ErrorCode.INVALID_ALIAS,
            f"非法字段别名: {alias!r}",
            field_name=str(alias),
            expression=expression,
            hint="别名必须采用小写 snake_case（以小写字母开头，仅含小写字母、数字和下划线）",
        )
    return alias


def validate_offset(offset: Any, *, field_name: str, dataset: str | None = None) -> int:
    """Validate 0-based non-negative integer historical period index."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_COMPUTE_SPEC,
            f"历史偏移索引必须为非负整数（从 0 开始），收到: {offset!r}",
            dataset=dataset,
            field_name=field_name,
            hint="0 表示基准期，1 表示前一期，禁止负数或小数",
        )
    return offset


@dataclass(frozen=True)
class ComputeFieldSpec:
    """Structured specification for one raw or derived field."""

    dataset: str
    field: str
    basis: FinancialBasis | str | None = None
    offset: int | None = None
    growth: GrowthType | str | None = None
    alias: str | None = None
    fiscal_year_end_month: int = 12

    def __post_init__(self) -> None:
        if not self.dataset or not self.field:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_COMPUTE_SPEC,
                "字段配置必须同时提供 dataset 和 field",
                dataset=self.dataset or None,
                field_name=self.field or None,
            )

        basis_val = self.basis
        if isinstance(basis_val, str):
            norm = basis_val.strip().lower()
            if norm not in FINANCIAL_BASES:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_COMPUTE_SPEC,
                    f"未注册的财务口径后缀: {basis_val!r}",
                    dataset=self.dataset,
                    field_name=self.field,
                    hint=f"仅支持: {', '.join(sorted(FINANCIAL_BASES))}",
                )
            basis_val = FinancialBasis(norm)
        object.__setattr__(self, "basis", basis_val)

        growth_val = self.growth
        if isinstance(growth_val, str):
            norm = growth_val.strip().lower()
            if norm not in GROWTH_TYPES:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_COMPUTE_SPEC,
                    f"未注册的增长率后缀: {growth_val!r}",
                    dataset=self.dataset,
                    field_name=self.field,
                    hint=f"仅支持: {', '.join(sorted(GROWTH_TYPES))}",
                )
            growth_val = GrowthType(norm)
        object.__setattr__(self, "growth", growth_val)

        offset_val = self.offset
        if basis_val is not None or growth_val is not None:
            if offset_val is None:
                offset_val = 0
            offset_val = validate_offset(offset_val, field_name=self.field, dataset=self.dataset)
        elif offset_val is not None:
            offset_val = validate_offset(offset_val, field_name=self.field, dataset=self.dataset)
        object.__setattr__(self, "offset", offset_val)

        if self.alias is not None:
            validate_alias(self.alias)

        if not (1 <= self.fiscal_year_end_month <= 12):
            raise FactorPoolComputeError(
                ErrorCode.INVALID_COMPUTE_SPEC,
                f"无效的财政年度截止月份: {self.fiscal_year_end_month}",
                dataset=self.dataset,
                field_name=self.field,
            )

    @property
    def is_raw(self) -> bool:
        return self.basis is None and self.offset is None and self.growth is None

    @property
    def canonical_name(self) -> str:
        """Return canonical name: `<field>[_<basis>]_<n>[_<growth>]`, preserving `_0` for financial bases."""
        if self.is_raw:
            return self.field
        parts = [self.field]
        if self.basis is not None:
            parts.append(self.basis.value)
        assert self.offset is not None
        parts.append(str(self.offset))
        if self.growth is not None:
            parts.append(self.growth.value)
        return "_".join(parts)

    @property
    def output_name(self) -> str:
        return self.alias if self.alias is not None else self.canonical_name

    def validate_against_metadata(
        self,
        meta: FieldMetadata,
        *,
        dataset_frequency: str | None = None,
        is_financial_dataset: bool = False,
    ) -> None:
        """Validate basis/offset/growth legality against field semantics and frequency."""
        if self.is_raw:
            return

        sem = meta.semantics
        if sem == FieldSemantics.NON_NUMERIC_OR_EVENT:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_FIELD_SEMANTICS,
                f"非数值或事件字段 {self.field} 不支持数值口径、偏移或增长率计算",
                dataset=self.dataset,
                field_name=self.field,
            )
        if sem == FieldSemantics.UNKNOWN:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_FIELD_SEMANTICS,
                f"字段 {self.field} 语义未知，禁止猜测金融计算口径",
                dataset=self.dataset,
                field_name=self.field,
                hint="原始查询正常可用；如需金融口径计算，请在字段语义配置中明确其流量/存量类型",
            )

        if self.basis is not None:
            if not is_financial_dataset:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_COMPUTE_SPEC,
                    f"非财务报表数据集 {self.dataset} 不支持财务口径 _{self.basis.value}",
                    dataset=self.dataset,
                    field_name=self.field,
                )
            if sem == FieldSemantics.RATIO_OR_PER_SHARE:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_FIELD_SEMANTICS,
                    f"比率/每股字段 {self.field} 不能默认按普通流量或存量应用 _{self.basis.value}，须使用底层分子分母或显式口径",
                    dataset=self.dataset,
                    field_name=self.field,
                )
            if self.basis == FinancialBasis.YTD and sem == FieldSemantics.POINT_STOCK:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_FIELD_SEMANTICS,
                    f"存量字段 {self.field} 不适用 _ytd 累计口径",
                    dataset=self.dataset,
                    field_name=self.field,
                    hint="资产负债表期末存量请使用 _lf、_mrq、_ttm 或 _lyr",
                )

        if self.growth is not None:
            if self.growth == GrowthType.QOQ:
                if self.basis in (FinancialBasis.LF, FinancialBasis.YTD) and sem == FieldSemantics.CUMULATIVE_FLOW:
                    raise FactorPoolComputeError(
                        ErrorCode.INVALID_FIELD_SEMANTICS,
                        f"累计流量字段 {self.field} 的 _{self.basis.value} 口径不可直接计算 _qoq",
                        dataset=self.dataset,
                        field_name=self.field,
                        hint="请先还原为单季度口径 (_mrq) 后再计算 _qoq",
                    )
                if self.basis == FinancialBasis.LYR:
                    raise FactorPoolComputeError(
                        ErrorCode.INVALID_COMPUTE_SPEC,
                        "年度口径 _lyr 不支持季度环比 _qoq",
                        dataset=self.dataset,
                        field_name=self.field,
                        hint="年度口径请使用同比 _yoy",
                    )
                if self.basis is None and dataset_frequency not in ("1q", "quarterly", "quarter", "statement"):
                    raise FactorPoolComputeError(
                        ErrorCode.INVALID_COMPUTE_SPEC,
                        f"频率为 {dataset_frequency or 'unknown'} 的非季频序列不支持直接使用 _qoq",
                        dataset=self.dataset,
                        field_name=self.field,
                    )

            if self.growth == GrowthType.MOM:
                if self.basis is not None or dataset_frequency not in ("1M", "1mo", "monthly", "month"):
                    raise FactorPoolComputeError(
                        ErrorCode.INVALID_COMPUTE_SPEC,
                        f"非月频数据不支持 _mom（当前频率: {dataset_frequency or 'unknown'}）",
                        dataset=self.dataset,
                        field_name=self.field,
                    )


@dataclass(frozen=True)
class ExpressionSpec:
    """Safe four-operation arithmetic expression with mandatory explicit alias."""

    expression: str
    alias: str

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise FactorPoolComputeError(
                ErrorCode.INVALID_EXPRESSION,
                "自定义算术表达式不能为空",
            )
        validate_alias(self.alias, expression=self.expression)


@dataclass(frozen=True)
class ComputeRequest:
    """Top-level structured compute request."""

    fields: tuple[ComputeFieldSpec, ...] = ()
    expressions: tuple[ExpressionSpec, ...] = ()
    primary_dataset: str | None = None
    instruments: tuple[str, ...] | list[str] | None = None
    start_date: str | date | None = None
    end_date: str | date | None = None
    as_of_date: str | date | None = None
    align_on: tuple[str, ...] = ()
    output_frequency: str | None = None
    availability_rule: AvailabilityRule = AvailabilityRule.NEXT_TRADING_DAY
    strict_pit: bool = True
    as_of_dates: tuple[str | date, ...] | None = None
    max_rows: int = 1_000_000

    def __post_init__(self) -> None:
        if not self.primary_dataset and self.fields:
            object.__setattr__(self, "primary_dataset", self.fields[0].dataset)
        if not self.primary_dataset:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                "必须指定主数据集 primary_dataset 或至少一个字段",
            )
        if not self.fields and not self.expressions:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_QUERY,
                "至少需要选择一个字段或表达式",
                dataset=self.primary_dataset,
            )
        seen: set[str] = set()
        for spec in self.fields:
            out_name = spec.output_name
            if out_name in seen:
                raise FactorPoolComputeError(
                    ErrorCode.DUPLICATE_FIELD,
                    f"输出字段名重复: {out_name}",
                    dataset=spec.dataset,
                    field_name=out_name,
                    hint="请为冲突字段指定唯一的自定义别名",
                )
            seen.add(out_name)
        for expr in self.expressions:
            if expr.alias in seen:
                raise FactorPoolComputeError(
                    ErrorCode.DUPLICATE_FIELD,
                    f"表达式别名与已有输出字段冲突: {expr.alias}",
                    field_name=expr.alias,
                    expression=expr.expression,
                    hint="请修改表达式别名以消除命名冲突",
                )
            seen.add(expr.alias)
