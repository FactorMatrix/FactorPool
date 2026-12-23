"""Canonical trading calendar and period boundary utilities."""

from __future__ import annotations

from bisect import bisect_left
from datetime import date, timedelta
from typing import Iterable

import pandas as pd


class TradingCalendar:
    """Canonical market trading calendar supporting exact daily, intraday, and monthly shifts.

    Unlike per-instrument row shifting, shifting on a canonical trading calendar never
    silently skips suspended or missing trading days.
    """

    def __init__(self, trading_days: Iterable[str]) -> None:
        normalized = sorted({str(d)[:10] for d in trading_days if d})
        self._days: tuple[str, ...] = tuple(normalized)
        self._index: dict[str, int] = {d: i for i, d in enumerate(self._days)}

    @property
    def days(self) -> tuple[str, ...]:
        return self._days

    def __len__(self) -> int:
        return len(self._days)

    def shift_date(self, current_date: str, offset_periods: int) -> str | None:
        """Shift a trading date backward by `offset_periods` (>=0) canonical trading days."""
        if offset_periods < 0:
            raise ValueError("offset_periods must be >= 0")
        key = str(current_date)[:10]
        if offset_periods == 0:
            return key if key in self._index else None
        idx = self._index.get(key)
        if idx is None:
            pos = bisect_left(self._days, key)
            target = pos - offset_periods
        else:
            target = idx - offset_periods
        if target < 0 or target >= len(self._days):
            return None
        return self._days[target]

    def expand_start_date(self, start_date: str, lag_periods: int, *, frequency: str = "1d") -> str:
        """Compute an expanded backward start_date guaranteed to cover `lag_periods`."""
        if lag_periods <= 0:
            return start_date
        freq = (frequency or "1d").lower()
        base = date.fromisoformat(start_date[:10])
        if freq in ("1m", "5m", "15m", "30m", "60m", "1h", "tick"):
            bars_per_day = {"1m": 240, "5m": 48, "15m": 16, "30m": 8, "60m": 4, "1h": 4}.get(freq, 240)
            trading_days_needed = max(2, (lag_periods // bars_per_day) + 3)
            return self.expand_start_date(start_date, trading_days_needed, frequency="1d")
        if freq in ("1mth", "1mo", "month", "monthly") or frequency == "1M":
            year = base.year
            month = base.month - lag_periods - 1
            while month <= 0:
                year -= 1
                month += 12
            return date(year, month, 1).isoformat()
        if freq in ("1q", "quarter", "quarterly"):
            months = lag_periods * 3 + 3
            return self.expand_start_date(start_date, months, frequency="1M")
        if freq in ("1y", "year", "yearly"):
            return date(base.year - lag_periods - 1, base.month, 1).isoformat()
        # Daily trading calendar: use canonical trading_days if available, else conservative calendar buffer
        if self._days:
            pos = bisect_left(self._days, start_date[:10])
            target_idx = max(0, pos - lag_periods - 5)
            if target_idx < len(self._days):
                return self._days[target_idx]
        # Conservative calendar-day buffer (~2.2x trading days + holiday buffer)
        return (base - timedelta(days=int(lag_periods * 2.2) + 30)).isoformat()


def build_trading_calendar(
    catalog_days: Iterable[str],
    observed_dates: Iterable[str] | None = None,
) -> TradingCalendar:
    """Build a TradingCalendar prioritizing catalog-declared trading days, unioned with observed dates."""
    merged = set(str(d)[:10] for d in catalog_days if d)
    if observed_dates is not None:
        merged.update(str(d)[:10] for d in observed_dates if d)
    return TradingCalendar(merged)


def shift_month_key(month_key: str, offset_months: int) -> str:
    """Shift a YYYY-MM month key backward by `offset_months`."""
    year, month = int(month_key[:4]), int(month_key[5:7])
    total = year * 12 + (month - 1) - offset_months
    out_year, out_month0 = divmod(total, 12)
    return f"{out_year:04d}-{out_month0 + 1:02d}"


def build_intraday_bar_timeline(timestamps: Iterable[pd.Timestamp]) -> tuple[pd.Timestamp, ...]:
    """Build a sorted canonical bar timeline preserving exact intraday timestamps."""
    parsed = pd.to_datetime(list(timestamps)).dropna().unique()
    return tuple(sorted(pd.Timestamp(ts) for ts in parsed))
