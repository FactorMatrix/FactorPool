"""Calendar-period consolidators ('1d', '1w', '1mo', or custom boundary callables)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Mapping

import pandas as pd

from ..data.calendar import MarketSessionProfile
from .base import BaseConsolidator


def compute_calendar_window_key_and_end(
    ts: pd.Timestamp,
    period: str | Callable[[datetime], tuple[datetime, datetime]],
    session_profile: MarketSessionProfile,
) -> tuple[Any, pd.Timestamp]:
    """Map a timestamp to a calendar window key and expected window end using `session_profile`."""
    if callable(period):
        start_dt, end_dt = period(ts.to_pydatetime())
        end_ts = pd.Timestamp(end_dt)
        return (pd.Timestamp(start_dt), end_ts), end_ts

    if isinstance(period, str):
        token = period.strip().lower()
        close_t = session_profile.daily_close_time
        close_delta = pd.Timedelta(hours=close_t.hour, minutes=close_t.minute, seconds=close_t.second)
        if token in ("1d", "d", "daily", "day"):
            d = ts.date()
            return ("1d", d), ts.normalize() + close_delta
        if token in ("1w", "w", "weekly", "week"):
            iso = ts.isocalendar()
            key = ("1w", int(iso[0]), int(iso[1]))
            week_end = ts.normalize() + pd.Timedelta(days=(4 - ts.weekday())) + close_delta
            return key, week_end
        if token in ("1m_cal", "1mo", "m", "monthly", "month"):
            key = ("1M", ts.year, ts.month)
            month_end = (ts.normalize() + pd.offsets.MonthEnd(0)) + close_delta
            return key, month_end
        raise ValueError(f"Unsupported calendar period string: {period!r}")

    raise TypeError(f"Unsupported calendar period specification: {period!r}")


class CalendarConsolidator(BaseConsolidator):
    """Calendar-period consolidator supporting daily, weekly, monthly, and custom callables."""

    def __init__(
        self,
        period: str | Callable[[datetime], tuple[datetime, datetime]],
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
        session_profile: MarketSessionProfile | str | None = None,
    ) -> None:
        if not isinstance(period, str) and not callable(period):
            raise TypeError("CalendarConsolidator requires a calendar string ('1d','1w','1mo') or callable")
        super().__init__(
            period,
            field_rules=field_rules,
            emit_incomplete_on_session_end=emit_incomplete_on_session_end,
            session_profile=session_profile,
        )

    def window_key_and_end(self, ts: pd.Timestamp) -> tuple[Any, pd.Timestamp]:
        return compute_calendar_window_key_and_end(ts, self.period, self.session_profile)  # type: ignore[arg-type]
