"""LEAN-style standalone Consolidators package for FactorPool.

Exports:
- ``BaseData``, ``IndicatorDataPoint``, ``TradeBar``
- ``BaseConsolidator``, ``PanelCarryState``
- ``TimePeriodConsolidator`` (fixed timedelta intervals, session-profile aware)
- ``CalendarConsolidator`` ('1d', '1w', '1mo', or custom boundary callable)
- ``TradeBarConsolidator`` (unified facade accepting timedelta, calendar string, or callable)
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Mapping

from ..data.calendar import MarketSessionProfile
from .base import (
    DEFAULT_FIELD_RULES,
    SUPPORTED_AGG_RULES,
    BaseConsolidator,
    BaseData,
    IndicatorDataPoint,
    PanelCarryState,
    TradeBar,
)
from .calendar import CalendarConsolidator
from .time import TimePeriodConsolidator


class TradeBarConsolidator(BaseConsolidator):
    """Standard LEAN-style TradeBar consolidator for time-delta, calendar, and custom periods."""

    def __init__(
        self,
        period: timedelta | str | Callable[[datetime], tuple[datetime, datetime]],
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
        drop_incomplete_head: bool = False,
        session_profile: MarketSessionProfile | str | None = None,
    ) -> None:
        super().__init__(
            period,
            field_rules=field_rules,
            emit_incomplete_on_session_end=emit_incomplete_on_session_end,
            drop_incomplete_head=drop_incomplete_head,
            session_profile=session_profile,
        )


__all__ = [
    "BaseConsolidator",
    "BaseData",
    "CalendarConsolidator",
    "DEFAULT_FIELD_RULES",
    "IndicatorDataPoint",
    "PanelCarryState",
    "SUPPORTED_AGG_RULES",
    "TimePeriodConsolidator",
    "TradeBar",
    "TradeBarConsolidator",
]
