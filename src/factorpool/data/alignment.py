"""Explicit multi-dataset alignment with duplicate-key protection for event tables."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from .errors import ErrorCode, FactorPoolComputeError


def align_datasets(
    base_df: pd.DataFrame,
    other_df: pd.DataFrame,
    *,
    join_keys: Sequence[str],
    how: str = "left",
    right_dataset: str | None = None,
    allow_many_to_one: bool = False,
) -> pd.DataFrame:
    """Align two DataFrames explicitly on join_keys, blocking silent row explosion."""
    keys = list(join_keys)
    if not keys:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_ALIGNMENT,
            "多数据集对齐必须显式指定对齐键（如 instrument / trading_date）",
            dataset=right_dataset,
        )
    missing_left = [k for k in keys if k not in base_df.columns]
    missing_right = [k for k in keys if k not in other_df.columns]
    if missing_left or missing_right:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_ALIGNMENT,
            f"对齐键缺失: 左表缺少 {missing_left}，右表缺少 {missing_right}",
            dataset=right_dataset,
        )

    if not allow_many_to_one and not other_df.empty:
        dup_mask = other_df.duplicated(subset=keys, keep=False)
        if bool(dup_mask.any()):
            dup_count = int(dup_mask.sum())
            raise FactorPoolComputeError(
                ErrorCode.INVALID_ALIGNMENT,
                f"右表在对齐键 {keys} 上存在 {dup_count} 条重复记录，禁止静默笛卡尔膨胀",
                dataset=right_dataset,
                hint="请先对事件表或重复键数据集进行聚合/去重后再对齐。",
                details={"duplicate_rows": dup_count, "join_keys": keys},
            )

    overlap = [c for c in other_df.columns if c in base_df.columns and c not in keys]
    if overlap:
        raise FactorPoolComputeError(
            ErrorCode.DUPLICATE_FIELD,
            f"多数据集对齐存在同名冲突字段: {', '.join(overlap)}",
            dataset=right_dataset,
            field_name=overlap[0],
        )

    return pd.merge(base_df, other_df, on=keys, how=how, sort=False)
