"""Time-period consolidators driven by MarketSessionProfile."""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Mapping

import pandas as pd

from ..data.calendar import MarketSessionProfile
from .base import BaseConsolidator


def compute_time_window_key_and_end(
    ts: pd.Timestamp,
    period: timedelta,
    session_profile: MarketSessionProfile,
) -> tuple[Any, pd.Timestamp]:
    """Map a bar end timestamp to its ``(window_key, expected_window_end)``.

    Uses ``session_profile.locate_session(ts)`` so windows never cross lunch
    breaks, session boundaries, or trading days, and night sessions crossing
    midnight stay anchored cleanly to the night-session open.
    """
    total_secs = int(period.total_seconds())
    if total_secs <= 0:
        raise ValueError("Consolidator period must be positive")

    if total_secs >= 86400:
        days = max(1, total_secs // 86400)
        epoch = pd.Timestamp("1970-01-01", tz=ts.tz)
        epoch_day = (ts.normalize() - epoch).days
        bucket = epoch_day // days
        end_ts = epoch + pd.Timedelta(days=(bucket + 1) * days - 1)
        return ("day_n", bucket), end_ts

    sess_key, anchor, session_end = session_profile.locate_session(ts)
    # Bar timestamp represents bar close (e.g. 09:31..09:35 belong to 09:35 window).
    # Subtract 1 microsecond so exact boundary (09:35:00) stays in [09:30, 09:35].
    elapsed = (ts - anchor).total_seconds()
    if elapsed <= 0:
        idx = 0
    else:
        idx = int((elapsed - 1e-6) // total_secs)
    win_end = anchor + pd.Timedelta(seconds=(idx + 1) * total_secs)
    if win_end > session_end:
        win_end = session_end
    return (sess_key, idx), win_end


class TimePeriodConsolidator(BaseConsolidator):
    """Fixed time-interval consolidator (e.g., 5m, 15m, 30m, 1h, N-day)."""

    def __init__(
        self,
        period: timedelta,
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
        drop_incomplete_head: bool = False,
        session_profile: MarketSessionProfile | str | None = None,
    ) -> None:
        if not isinstance(period, timedelta) or period.total_seconds() <= 0:
            raise ValueError("TimePeriodConsolidator requires a positive timedelta period")
        super().__init__(
            period,
            field_rules=field_rules,
            emit_incomplete_on_session_end=emit_incomplete_on_session_end,
            drop_incomplete_head=drop_incomplete_head,
            session_profile=session_profile,
        )

    def window_key_and_end(self, ts: pd.Timestamp) -> tuple[Any, pd.Timestamp]:
        return compute_time_window_key_and_end(ts, self.period, self.session_profile)  # type: ignore[arg-type]
