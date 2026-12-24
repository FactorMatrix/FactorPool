"""Non-financial historical lag (_n) engine honoring canonical calendars and intraday bars."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..data.calendar import TradingCalendar, build_intraday_bar_timeline, shift_month_key
from ..data.adapter import DatasetMetadata
from .growth import growth_comparison_offset_delta
from .spec import ComputeFieldSpec


def required_non_financial_lag_periods(
    specs: Sequence[ComputeFieldSpec],
    *,
    frequency: str,
) -> int:
    """Compute the maximum backward period lag required across all specs for a dataset."""
    max_lag = 0
    for spec in specs:
        base_lag = spec.offset or 0
        extra = 0
        if spec.growth is not None:
            extra = growth_comparison_offset_delta(spec.growth, basis=spec.basis, frequency=frequency)
        max_lag = max(max_lag, base_lag + extra)
    return max_lag


def compute_non_financial_lag(
    df: pd.DataFrame,
    dataset: DatasetMetadata,
    *,
    field_name: str,
    lag_n: int,
    calendar: TradingCalendar | None = None,
) -> pd.Series:
    """Compute exact period-based lag `_n` without skipping missing dates or collapsing intraday bars."""
    if df.empty or lag_n == 0:
        return pd.to_numeric(df[field_name], errors="coerce") if field_name in df.columns else pd.Series(dtype=float)

    inst_col = dataset.instrument_column if (dataset.has_instrument and dataset.instrument_column in df.columns) else None
    freq_lower = (dataset.frequency or "").lower()

    # 1. Intraday / minute bars: preserve full bar timestamp, NEVER collapse to daily
    if dataset.is_intraday and dataset.time_column and dataset.time_column in df.columns:
        return _lag_intraday(df, inst_col=inst_col, time_col=dataset.time_column, field_name=field_name, lag_n=lag_n)

    # 2. Monthly datasets (e.g., 1M macro CPI): exact YYYY-MM calendar shift
    if dataset.frequency == "1M" or freq_lower in ("1mo", "month", "monthly"):
        time_col = dataset.date_column or dataset.time_column
        return _lag_monthly(df, inst_col=inst_col, time_col=time_col, field_name=field_name, lag_n=lag_n)

    # 3. Daily datasets: shift strictly along canonical market TradingCalendar (never skipping suspended days)
    time_col = dataset.date_column or dataset.time_column
    return _lag_daily(
        df,
        inst_col=inst_col,
        time_col=time_col,
        field_name=field_name,
        lag_n=lag_n,
        calendar=calendar,
    )


def _lag_daily(
    df: pd.DataFrame,
    *,
    inst_col: str | None,
    time_col: str | None,
    field_name: str,
    lag_n: int,
    calendar: TradingCalendar | None,
) -> pd.Series:
    if not time_col or time_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)

    dates = pd.to_datetime(df[time_col]).dt.strftime("%Y-%m-%d")
    cal = calendar if (calendar is not None and len(calendar) > 0) else TradingCalendar(dates.unique().tolist())
    vals = pd.to_numeric(df[field_name], errors="coerce")

    if inst_col is None:
        lookup = dict(zip(dates.tolist(), vals.tolist()))
        out = [lookup.get(cal.shift_date(d, lag_n), np.nan) for d in dates.tolist()]
        return pd.Series(out, index=df.index, dtype=float)

    insts = df[inst_col].astype(str)
    lookup = dict(zip(zip(insts.tolist(), dates.tolist()), vals.tolist()))
    out = []
    for inst, d in zip(insts.tolist(), dates.tolist()):
        target_d = cal.shift_date(d, lag_n)
        out.append(lookup.get((inst, target_d), np.nan) if target_d is not None else np.nan)
    return pd.Series(out, index=df.index, dtype=float)


def _lag_intraday(
    df: pd.DataFrame,
    *,
    inst_col: str | None,
    time_col: str,
    field_name: str,
    lag_n: int,
) -> pd.Series:
    ts_series = pd.to_datetime(df[time_col])
    timeline = build_intraday_bar_timeline(ts_series.tolist())
    ts_to_idx = {ts: idx for idx, ts in enumerate(timeline)}
    vals = pd.to_numeric(df[field_name], errors="coerce")

    def shifted_ts(ts: pd.Timestamp) -> pd.Timestamp | None:
        idx = ts_to_idx.get(ts)
        if idx is None or idx - lag_n < 0:
            return None
        return timeline[idx - lag_n]

    if inst_col is None:
        lookup = dict(zip(ts_series.tolist(), vals.tolist()))
        out = [lookup.get(shifted_ts(pd.Timestamp(ts)), np.nan) for ts in ts_series.tolist()]
        return pd.Series(out, index=df.index, dtype=float)

    insts = df[inst_col].astype(str)
    lookup = dict(zip(zip(insts.tolist(), ts_series.tolist()), vals.tolist()))
    out = []
    for inst, ts in zip(insts.tolist(), ts_series.tolist()):
        target = shifted_ts(pd.Timestamp(ts))
        out.append(lookup.get((inst, target), np.nan) if target is not None else np.nan)
    return pd.Series(out, index=df.index, dtype=float)


def _lag_monthly(
    df: pd.DataFrame,
    *,
    inst_col: str | None,
    time_col: str | None,
    field_name: str,
    lag_n: int,
) -> pd.Series:
    if not time_col or time_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)

    months = pd.to_datetime(df[time_col]).dt.strftime("%Y-%m")
    vals = pd.to_numeric(df[field_name], errors="coerce")

    if inst_col is None:
        lookup = dict(zip(months.tolist(), vals.tolist()))
        out = [lookup.get(shift_month_key(m, lag_n), np.nan) for m in months.tolist()]
        return pd.Series(out, index=df.index, dtype=float)

    insts = df[inst_col].astype(str)
    lookup = dict(zip(zip(insts.tolist(), months.tolist()), vals.tolist()))
    out = [lookup.get((inst, shift_month_key(m, lag_n)), np.nan) for inst, m in zip(insts.tolist(), months.tolist())]
    return pd.Series(out, index=df.index, dtype=float)
