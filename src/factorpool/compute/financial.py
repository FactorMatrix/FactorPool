"""Point-in-time financial basis calculations (LF, MRQ, TTM, LYR, YTD) and period-based lag."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from factorpool.fqdb.errors import ErrorCode, FactorPoolComputeError
from factorpool.fqdb.semantics import FieldSemantics

from .spec import AvailabilityRule, FinancialBasis


def fiscal_quarter_of(period_end: date, fiscal_year_end_month: int = 12) -> tuple[int, int]:
    """Map a report_period_end date to (fiscal_year, fiscal_quarter in 1..4)."""
    m = period_end.month
    y = period_end.year
    if fiscal_year_end_month == 12:
        q = (m - 1) // 3 + 1
        return y, q
    offset_months = (m - fiscal_year_end_month - 1) % 12
    q = offset_months // 3 + 1
    fy = y if m <= fiscal_year_end_month else y + 1
    return fy, q


def shift_fiscal_quarter(fy: int, fq: int, delta_quarters: int) -> tuple[int, int]:
    """Shift (fiscal_year, fiscal_quarter) by delta_quarters (negative goes backward)."""
    total = fy * 4 + (fq - 1) + delta_quarters
    new_fy, rem = divmod(total, 4)
    return new_fy, rem + 1


def _is_missing(val: Any) -> bool:
    if val is None or pd.isna(val):
        return True
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        return True
    return False


def _to_date(val: Any) -> date | None:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, date):
        return val
    return pd.Timestamp(val).date()


def build_pit_period_map(
    inst_df: pd.DataFrame,
    field_name: str,
    as_of_date: date,
    *,
    availability_rule: AvailabilityRule = AvailabilityRule.NEXT_TRADING_DAY,
    fiscal_year_end_month: int = 12,
) -> dict[tuple[int, int], float]:
    """Resolve PIT-visible values per (fiscal_year, fiscal_quarter) as of `as_of_date`.

    - Disclosure date (`disclosed_on`) controls visibility; never mixes with `report_period_end`.
    - Under `NEXT_TRADING_DAY`, a filing disclosed on day D is usable on dates strictly > D.
    - Under `SAME_DAY`, a filing disclosed on day D is usable on dates >= D.
    - When multiple versions exist for the same `report_period_end` up to `as_of_date`,
      picks the latest available disclosure (preferring non-comparative on ties, then version_id).
    """
    if inst_df.empty:
        return {}

    if availability_rule == AvailabilityRule.NEXT_TRADING_DAY:
        visible = inst_df[inst_df["_disclosed_date"] < as_of_date]
    else:
        visible = inst_df[inst_df["_disclosed_date"] <= as_of_date]

    if visible.empty:
        return {}

    # Sort chronologically so later disclosures / revisions supersede earlier ones.
    sort_cols = ["_disclosed_date"]
    ascending = [True]
    if "is_comparative" in visible.columns:
        # Non-comparative (False) should win over comparative (True) on the exact same disclosed_on.
        sort_cols.append("is_comparative")
        ascending.append(False)
    if "version_id" in visible.columns:
        sort_cols.append("version_id")
        ascending.append(True)

    ordered = visible.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    period_values: dict[tuple[int, int], float] = {}
    for rp, val in zip(ordered["_report_date"].tolist(), ordered[field_name].tolist()):
        if rp is None or _is_missing(val):
            continue
        fq_key = fiscal_quarter_of(rp, fiscal_year_end_month)
        period_values[fq_key] = float(val)
    return period_values


def compute_mrq_at_quarter(
    period_values: dict[tuple[int, int], float],
    target: tuple[int, int],
    semantics: FieldSemantics,
) -> float | None:
    """Compute single-quarter (MRQ) value at a specific (fiscal_year, fiscal_quarter)."""
    if target not in period_values:
        return None
    val = period_values[target]
    if semantics in (FieldSemantics.SINGLE_PERIOD_FLOW, FieldSemantics.POINT_STOCK):
        return val
    if semantics == FieldSemantics.CUMULATIVE_FLOW:
        fy, fq = target
        if fq == 1:
            # Cross-year Q1 never subtracts prior fiscal year's Q4.
            return val
        prev_key = (fy, fq - 1)
        if prev_key not in period_values:
            return None
        return val - period_values[prev_key]
    return None


def compute_ttm_at_quarter(
    period_values: dict[tuple[int, int], float],
    cutoff: tuple[int, int],
    semantics: FieldSemantics,
) -> float | None:
    """Compute TTM ending at `cutoff`: 4 consecutive MRQ sum for flow, 4-quarter mean for stock."""
    quarters = [shift_fiscal_quarter(cutoff[0], cutoff[1], -i) for i in range(4)]
    if semantics == FieldSemantics.POINT_STOCK:
        vals = [period_values.get(q) for q in quarters]
        if any(v is None for v in vals):
            return None
        return sum(vals) / 4.0  # type: ignore[arg-type]

    if semantics in (FieldSemantics.CUMULATIVE_FLOW, FieldSemantics.SINGLE_PERIOD_FLOW):
        mrqs = [compute_mrq_at_quarter(period_values, q, semantics) for q in quarters]
        if any(v is None for v in mrqs):
            return None
        return sum(mrqs)  # type: ignore[arg-type]

    return None


def compute_ytd_at_quarter(
    period_values: dict[tuple[int, int], float],
    target: tuple[int, int],
    semantics: FieldSemantics,
) -> float | None:
    """Compute fiscal year-to-date cumulative flow."""
    if semantics == FieldSemantics.CUMULATIVE_FLOW:
        return period_values.get(target)
    if semantics == FieldSemantics.SINGLE_PERIOD_FLOW:
        fy, fq = target
        vals = [period_values.get((fy, q)) for q in range(1, fq + 1)]
        if any(v is None for v in vals):
            return None
        return sum(vals)  # type: ignore[arg-type]
    return None


def evaluate_financial_basis_value(
    period_values: dict[tuple[int, int], float],
    basis: FinancialBasis,
    offset: int,
    semantics: FieldSemantics,
) -> float | None:
    """Evaluate a financial basis at 0-based `offset` given PIT-resolved period values."""
    if not period_values:
        return None

    if basis == FinancialBasis.LYR:
        annual_keys = sorted(k for k in period_values if k[1] == 4)
        if not annual_keys:
            return None
        latest_fy = annual_keys[-1][0]
        target_fy = latest_fy - offset
        return period_values.get((target_fy, 4))

    latest_q = max(period_values.keys())
    target_q = shift_fiscal_quarter(latest_q[0], latest_q[1], -offset)

    if basis == FinancialBasis.LF:
        return period_values.get(target_q)
    if basis == FinancialBasis.MRQ:
        return compute_mrq_at_quarter(period_values, target_q, semantics)
    if basis == FinancialBasis.TTM:
        return compute_ttm_at_quarter(period_values, target_q, semantics)
    if basis == FinancialBasis.YTD:
        return compute_ytd_at_quarter(period_values, target_q, semantics)
    return None


def prepare_statement_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize date columns on a raw FQDB financial statement DataFrame."""
    out = df.copy()
    out["_report_date"] = out["report_period_end"].map(_to_date)
    out["_disclosed_date"] = out["disclosed_on"].map(_to_date)
    return out


def compute_series_lag(
    df: pd.DataFrame,
    *,
    field_name: str,
    offset: int,
    time_column: str | None,
    instrument_column: str | None,
    frequency: str | None,
) -> pd.Series:
    """Compute period-based lag (`_n`) for non-financial numeric time series.

    Never lags by raw row count or skips missing periods.
    """
    if offset == 0:
        return pd.to_numeric(df[field_name], errors="coerce").astype("float64")

    if not time_column or time_column not in df.columns:
        raise FactorPoolComputeError(
            ErrorCode.INVALID_QUERY,
            f"无时间字段的数据集不支持历史偏移 _{offset}",
            field_name=field_name,
        )

    dates = pd.to_datetime(df[time_column])
    freq = (frequency or "").lower()

    if freq in ("1m", "1mo", "monthly", "month"):
        period_keys = dates.dt.to_period("M")
        target_keys = period_keys - offset
    elif freq in ("1q", "quarterly", "quarter"):
        period_keys = dates.dt.to_period("Q")
        target_keys = period_keys - offset
    elif freq in ("1y", "annual", "year", "yearly"):
        period_keys = dates.dt.to_period("Y")
        target_keys = period_keys - offset
    else:
        # Daily / trading calendar: build sorted unique calendar from available dates in query.
        unique_days = sorted(dates.dropna().dt.normalize().unique())
        day_to_pos = {d: idx for idx, d in enumerate(unique_days)}
        pos = dates.dt.normalize().map(day_to_pos)
        target_pos = pos - offset
        period_keys = pos
        target_keys = target_pos

    work = pd.DataFrame({
        "_pk": period_keys,
        "_tk": target_keys,
        "_val": pd.to_numeric(df[field_name], errors="coerce").astype("float64"),
    }, index=df.index)

    if instrument_column and instrument_column in df.columns:
        work["_inst"] = df[instrument_column]
        lookup = work.dropna(subset=["_pk"]).drop_duplicates(subset=["_inst", "_pk"], keep="last")
        lookup_map = lookup.set_index(["_inst", "_pk"])["_val"]
        multi_idx = pd.MultiIndex.from_arrays([work["_inst"], work["_tk"]])
        result = lookup_map.reindex(multi_idx).to_numpy(dtype="float64", copy=True)
    else:
        lookup = work.dropna(subset=["_pk"]).drop_duplicates(subset=["_pk"], keep="last")
        lookup_map = lookup.set_index("_pk")["_val"]
        result = lookup_map.reindex(work["_tk"]).to_numpy(dtype="float64", copy=True)

    series = pd.Series(result, index=df.index, dtype="float64")
    return series.mask(~np.isfinite(series), np.nan)
