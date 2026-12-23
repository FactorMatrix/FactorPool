"""Safe AST-based four-operation arithmetic evaluator (no eval, no arbitrary code)."""

from __future__ import annotations

import ast
from typing import Mapping, Set

import numpy as np
import pandas as pd

from factorpool.fqdb.errors import ErrorCode, FactorPoolComputeError


_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def parse_and_validate_expression(
    expression: str,
    allowed_fields: Set[str],
) -> tuple[ast.Expression, list[str]]:
    """Parse an arithmetic expression and verify only safe nodes and registered fields are used."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_EXPRESSION,
            f"表达式语法错误: {exc.msg}",
            expression=expression,
            hint="仅允许已注册数值字段、数值常量、+ - * /、括号及一元正负号",
        ) from exc

    referenced: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _visit(node.body)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_EXPRESSION,
                    f"不允许的运算符: {type(node.op).__name__}",
                    expression=expression,
                    hint="基础计算仅支持 +、-、*、/",
                )
            _visit(node.left)
            _visit(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_EXPRESSION,
                    f"不允许的一元运算符: {type(node.op).__name__}",
                    expression=expression,
                )
            _visit(node.operand)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_EXPRESSION,
                    f"表达式中只允许数值常量，收到: {node.value!r}",
                    expression=expression,
                )
        elif isinstance(node, ast.Name):
            if node.id not in allowed_fields:
                raise FactorPoolComputeError(
                    ErrorCode.INVALID_EXPRESSION,
                    f"表达式引用了未注册或非数值字段: {node.id}",
                    field_name=node.id,
                    expression=expression,
                    hint="请先在字段列表中选择该字段（或使用其标准输出字段名）",
                )
            if node.id not in referenced:
                referenced.append(node.id)
        else:
            raise FactorPoolComputeError(
                ErrorCode.INVALID_EXPRESSION,
                f"表达式包含禁止的语法节点: {type(node).__name__}",
                expression=expression,
                hint="禁止函数调用、条件语句、属性访问或任意代码执行；复杂算子请交由 Indicator 模块",
            )

    _visit(tree)
    return tree, referenced


def evaluate_expression(
    expression: str,
    columns: Mapping[str, pd.Series],
    index: pd.Index,
) -> pd.Series:
    """Evaluate a validated arithmetic expression cleanly, normalizing div0/NaN/Inf to NaN."""
    tree, _ = parse_and_validate_expression(expression, set(columns.keys()))

    def _eval(node: ast.AST) -> pd.Series | float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return pd.to_numeric(columns[node.id], errors="coerce").astype("float64")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if isinstance(right, pd.Series):
                        safe_right = right.mask(right == 0.0, np.nan)
                        return left / safe_right
                    if right == 0.0:
                        return pd.Series(np.nan, index=index, dtype="float64")
                    return left / right
        raise FactorPoolComputeError(
            ErrorCode.INVALID_EXPRESSION,
            f"无法求值的表达式节点: {type(node).__name__}",
            expression=expression,
        )

    raw = _eval(tree)
    if isinstance(raw, pd.Series):
        series = raw.astype("float64")
    else:
        series = pd.Series(float(raw), index=index, dtype="float64")
    return series.mask(~np.isfinite(series), np.nan)
