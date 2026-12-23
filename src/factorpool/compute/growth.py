"""Growth rate calculations (YOY, QOQ, MOM) with signed denominator policy."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .spec import FinancialBasis, GrowthType


def compute_growth_scalar(current: float | None, previous: float | None) -> float | None:
    """Compute `(current - previous) / previous` with signed denominator.

    - Output is decimal (e.g. 0.5 for +50%, -0.5 for -50 / -100).
    - Denominator == 0 or any missing/non-finite operand -> None (NULL).
    - Does not silently take abs(previous).
    """
    if current is None or previous is None:
        return None
    if not math.isfinite(current) or not math.isfinite(previous):
        return None
    if previous == 0.0:
        return None
    value = (current - previous) / previous
    return value if math.isfinite(value) else None


def compute_growth_series(current: pd.Series, previous: pd.Series) -> pd.Series:
    """Vectorized `(current - previous) / previous` normalizing div-by-zero/NaN/Inf to NaN."""
    cur = pd.to_numeric(current, errors="coerce").astype("float64")
    prev = pd.to_numeric(previous, errors="coerce").astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (cur - prev) / prev
    out = out.mask((prev == 0.0) | (~np.isfinite(out)), np.nan)
    return out


def growth_comparison_offset_delta(
    growth: GrowthType,
    *,
    basis: FinancialBasis | None = None,
    frequency: str | None = None,
) -> int:
    """Return the number of native periods between `current` and `previous`."""
    if basis is not None:
        if growth == GrowthType.YOY:
            return 1 if basis == FinancialBasis.LYR else 4
        if growth == GrowthType.QOQ:
            return 1
        raise ValueError(f"Unsupported financial growth type: {growth}")

    freq = (frequency or "").lower()
    if growth == GrowthType.MOM:
        return 1
    if growth == GrowthType.QOQ:
        return 1
    if growth == GrowthType.YOY:
        if freq in ("1m", "1mo", "monthly", "month"):
            return 12
        if freq in ("1q", "quarterly", "quarter"):
            return 4
        if freq in ("1y", "annual", "year", "yearly"):
            return 1
        return 252
    raise ValueError(f"Unsupported growth type: {growth}")
