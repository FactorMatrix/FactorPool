"""Point-in-Time (PIT) financial statement calculations (_lf, _mrq, _ttm, _lyr, _ytd)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.pit import PitStatementLoader
from ..data.semantics import FieldSemantics
from .growth import growth_comparison_offset_delta
from .spec import ComputeFieldSpec, FinancialBasis


def quarter_end(year: int, quarter: int) -> pd.Timestamp:
    month_day = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}[quarter]
    return pd.Timestamp(date(year, month_day[0], month_day[1]))


def to_quarter_key(ts: pd.Timestamp) -> tuple[int, int]:
    quarter = (ts.month - 1) // 3 + 1
    return ts.year, quarter


def prev_quarter(year: int, quarter: int, steps: int = 1) -> tuple[int, int]:
    total = year * 4 + (quarter - 1) - steps
    out_year, out_q0 = divmod(total, 4)
    return out_year, out_q0 + 1


def required_financial_lookback_days(specs: Sequence[ComputeFieldSpec]) -> int:
    """Compute exact historical lookback in days for financial specs (handles long LYR/TTM/YoY)."""
    max_days = 400
    for spec in specs:
        if spec.basis is None:
            continue
        offset = spec.offset or 0
        extra = 0
        if spec.growth is not None:
            extra = growth_comparison_offset_delta(spec.growth, basis=spec.basis, frequency="statement")
        total_periods = offset + extra

        if spec.basis == FinancialBasis.LYR:
            # Each LYR period is a full fiscal year (+ 1 year for current disclosure lag + buffer)
            years_needed = total_periods + 2
            days = years_needed * 366 + 210
        elif spec.basis == FinancialBasis.TTM:
            # TTM needs 4 consecutive quarters + offset + 1 prior-year quarter for MRQ restoration
            quarters_needed = total_periods + 5
            days = ((quarters_needed // 4) + 2) * 366 + 180
        else:
            # _lf, _mrq, _ytd: offset quarters + 1 prior quarter for MRQ restoration + disclosure buffer
            quarters_needed = total_periods + 2
            days = ((quarters_needed // 4) + 2) * 366 + 180
        max_days = max(max_days, days)
    return max_days


def financial_history_start_date(start_date: str | None, specs: Sequence[ComputeFieldSpec]) -> str | None:
    if not start_date:
        return None
    lookback_days = required_financial_lookback_days(specs)
    return (date.fromisoformat(start_date[:10]) - timedelta(days=lookback_days)).isoformat()


def compute_mrq_at_quarter(
    period_values: dict[tuple[int, int], float | None],
    target_q: tuple[int, int],
    semantics: FieldSemantics,
) -> float | None:
    """Compute single-quarter value; cross-year Q1 never subtracts prior year Q4."""
    cur = period_values.get(target_q)
    if cur is None:
        return None
    if semantics in (FieldSemantics.POINT_STOCK, FieldSemantics.SINGLE_PERIOD_FLOW):
        return cur
    year, quarter = target_q
    if quarter == 1:
        return cur
    prev_val = period_values.get((year, quarter - 1))
    if prev_val is None:
        return None
    return cur - prev_val


def compute_ttm_at_quarter(
    period_values: dict[tuple[int, int], float | None],
    latest_q: tuple[int, int],
    semantics: FieldSemantics,
) -> float | None:
    """Compute TTM across 4 consecutive quarters; NULL if any quarter is missing."""
    quarters = [prev_quarter(latest_q[0], latest_q[1], step) for step in range(4)]
    if semantics == FieldSemantics.POINT_STOCK:
        vals = [period_values.get(q) for q in quarters]
        if any(v is None for v in vals):
            return None
        return float(sum(vals)) / 4.0  # type: ignore[arg-type]
    mrqs = [compute_mrq_at_quarter(period_values, q, semantics) for q in quarters]
    if any(v is None for v in mrqs):
        return None
    return float(sum(mrqs))  # type: ignore[arg-type]


def evaluate_financial_at_asof(
    visible_by_period: dict[pd.Timestamp, float | None],
    *,
    basis: FinancialBasis,
    offset: int,
    semantics: FieldSemantics,
) -> float | None:
    """Evaluate a financial metric on a single instrument at a single PIT as-of date."""
    if not visible_by_period:
        return None
    q_values: dict[tuple[int, int], float | None] = {
        to_quarter_key(ts): val for ts, val in visible_by_period.items()
    }
    sorted_quarters = sorted(q_values.keys())
    if not sorted_quarters:
        return None
    latest_q = sorted_quarters[-1]

    if basis == FinancialBasis.LYR:
        annual_quarters = [q for q in sorted_quarters if q[1] == 4]
        if not annual_quarters:
            return None
        latest_annual_year = annual_quarters[-1][0]
        target = (latest_annual_year - offset, 4)
        return q_values.get(target)

    target_q = prev_quarter(latest_q[0], latest_q[1], offset)

    if basis == FinancialBasis.LF:
        return q_values.get(target_q)

    if basis == FinancialBasis.YTD:
        return q_values.get(target_q)

    if basis == FinancialBasis.MRQ:
        return compute_mrq_at_quarter(q_values, target_q, semantics)

    if basis == FinancialBasis.TTM:
        return compute_ttm_at_quarter(q_values, target_q, semantics)

    return None


def compute_financial_series(
    statements: pd.DataFrame,
    *,
    instrument_col: str | None,
    field_name: str,
    basis: FinancialBasis,
    offset: int,
    semantics: FieldSemantics,
    eval_dates: Sequence[str],
    eval_instruments: Sequence[str] | None,
) -> pd.DataFrame:
    """Evaluate PIT financial series over (eval_instruments x eval_dates)."""
    if statements.empty:
        cols = ([instrument_col] if instrument_col else []) + ["trading_date", "value"]
        return pd.DataFrame(columns=cols)

    inst_list = list(eval_instruments) if eval_instruments else (
        sorted(statements[instrument_col].astype(str).unique().tolist()) if instrument_col else [None]
    )
    grouped = {
        str(k): grp for k, grp in statements.groupby(instrument_col, sort=False)
    } if instrument_col else {None: statements}

    rows: list[dict[str, object]] = []
    for inst in inst_list:
        sub = grouped.get(inst)
        for d_str in eval_dates:
            as_of = pd.Timestamp(d_str)
            if sub is None or sub.empty:
                val = np.nan
            else:
                visible = PitStatementLoader.latest_visible_by_period(
                    sub, as_of_date=as_of, field_name=field_name
                )
                computed = evaluate_financial_at_asof(
                    visible, basis=basis, offset=offset, semantics=semantics
                )
                val = np.nan if computed is None else float(computed)
            rec: dict[str, object] = {"trading_date": d_str, "value": val}
            if instrument_col:
                rec[instrument_col] = inst
            rows.append(rec)

    return pd.DataFrame(rows)
