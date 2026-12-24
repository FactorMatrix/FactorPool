"""Canonical trading calendar, market session profiles, and period boundary utilities."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, time, timedelta
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import pandas as pd


@dataclass(frozen=True)
class TradingSession:
    """Single continuous intraday trading session (e.g., morning, afternoon, or night)."""

    start: time
    end: time
    crosses_midnight: bool = False
    name: str = ""


@dataclass(frozen=True)
class MarketSessionProfile:
    """Declarative trading-session profile for a market (A-share, futures, HK, US, crypto, custom).

    Drives consolidator window anchoring, lunch-break isolation, night-session
    cross-day grouping, session-close detection, timezone/DST handling, and
    daily/PIT data availability timestamps without hardcoding market hours in
    consolidators or data bridges.
    """

    market_id: str
    timezone: str
    sessions: tuple[TradingSession, ...]
    daily_close_time: time
    bars_per_day_1m: int = 240

    def _to_local(self, ts: pd.Timestamp) -> tuple[pd.Timestamp, Any]:
        orig_tz = ts.tz
        if orig_tz is not None and self.timezone:
            return ts.tz_convert(ZoneInfo(self.timezone)), orig_tz
        return ts, orig_tz

    def _from_local(self, ts_local: pd.Timestamp, orig_tz: Any) -> pd.Timestamp:
        if orig_tz is not None and self.timezone:
            return ts_local.tz_convert(orig_tz)
        return ts_local

    def locate_session(self, ts: pd.Timestamp) -> tuple[tuple[date, int], pd.Timestamp, pd.Timestamp]:
        """Locate the trading session containing `ts`.

        Returns ``(session_key, anchor_ts, session_end_ts)`` in `ts`'s timezone.
        Timestamps in a cross-midnight night session (e.g. 00:30 for a 21:00..02:30
        session) are anchored to the previous calendar day's session open so the
        night session stays contiguous across midnight.
        """
        local_ts, orig_tz = self._to_local(ts)
        t = local_ts.time()
        d = local_ts.date()
        base_day = local_ts.normalize()

        for idx, sess in enumerate(self.sessions, start=1):
            if not sess.crosses_midnight:
                # Allow 1-second tolerance on session end (e.g. 11:30:00 or 11:30:59)
                if sess.start <= t <= sess.end:
                    anchor = base_day + pd.Timedelta(
                        hours=sess.start.hour, minutes=sess.start.minute, seconds=sess.start.second
                    )
                    end_ts = base_day + pd.Timedelta(
                        hours=sess.end.hour, minutes=sess.end.minute, seconds=sess.end.second
                    )
                    return (d, idx), self._from_local(anchor, orig_tz), self._from_local(end_ts, orig_tz)
            else:
                # Cross-midnight session: [start .. 23:59:59] on day d, or [00:00:00 .. end] on day d (belongs to d-1)
                if t >= sess.start:
                    anchor = base_day + pd.Timedelta(
                        hours=sess.start.hour, minutes=sess.start.minute, seconds=sess.start.second
                    )
                    end_ts = (base_day + pd.Timedelta(days=1)) + pd.Timedelta(
                        hours=sess.end.hour, minutes=sess.end.minute, seconds=sess.end.second
                    )
                    return (d, idx), self._from_local(anchor, orig_tz), self._from_local(end_ts, orig_tz)
                if t <= sess.end:
                    prev_day = base_day - pd.Timedelta(days=1)
                    anchor = prev_day + pd.Timedelta(
                        hours=sess.start.hour, minutes=sess.start.minute, seconds=sess.start.second
                    )
                    end_ts = base_day + pd.Timedelta(
                        hours=sess.end.hour, minutes=sess.end.minute, seconds=sess.end.second
                    )
                    return (d - timedelta(days=1), idx), self._from_local(anchor, orig_tz), self._from_local(end_ts, orig_tz)

        # Fallback: out-of-session bar belongs to calendar day continuous bucket 0
        end_ts = base_day + pd.Timedelta(hours=23, minutes=59, seconds=59)
        return (d, 0), self._from_local(base_day, orig_tz), self._from_local(end_ts, orig_tz)

    def is_session_close(self, ts: pd.Timestamp) -> bool:
        """Return True if `ts` falls exactly on any configured session close time."""
        local_ts, _ = self._to_local(ts)
        t = local_ts.time().replace(microsecond=0)
        for sess in self.sessions:
            if t == sess.end.replace(microsecond=0):
                return True
        return False

    def daily_availability_timestamp(
        self,
        trading_date: date | str | pd.Timestamp,
        *,
        availability_time: time | str | None = None,
        tz: Any = None,
    ) -> pd.Timestamp:
        """Timestamp when a daily bar or end-of-day record becomes available without lookahead."""
        base = pd.Timestamp(str(trading_date)[:10])
        if tz is not None:
            base = base.tz_localize(tz) if base.tz is None else base.tz_convert(tz)
        if availability_time is None:
            t = self.daily_close_time
        elif isinstance(availability_time, str):
            parts = [int(p) for p in availability_time.strip().split(":")]
            t = time(parts[0], parts[1] if len(parts) > 1 else 0, parts[2] if len(parts) > 2 else 0)
        else:
            t = availability_time
        return base + pd.Timedelta(hours=t.hour, minutes=t.minute, seconds=t.second)


# Built-in market session profiles
CN_STOCK_PROFILE = MarketSessionProfile(
    market_id="CN_STOCK",
    timezone="Asia/Shanghai",
    sessions=(
        TradingSession(time(9, 30), time(11, 30), False, "morning"),
        TradingSession(time(13, 0), time(15, 0), False, "afternoon"),
    ),
    daily_close_time=time(15, 0),
    bars_per_day_1m=240,
)

CN_FUTURES_PROFILE = MarketSessionProfile(
    market_id="CN_FUTURES",
    timezone="Asia/Shanghai",
    sessions=(
        TradingSession(time(21, 0), time(2, 30), True, "night"),
        TradingSession(time(9, 0), time(11, 30), False, "morning"),
        TradingSession(time(13, 30), time(15, 0), False, "afternoon"),
    ),
    daily_close_time=time(15, 0),
    bars_per_day_1m=570,
)

HK_STOCK_PROFILE = MarketSessionProfile(
    market_id="HK_STOCK",
    timezone="Asia/Hong_Kong",
    sessions=(
        TradingSession(time(9, 30), time(12, 0), False, "morning"),
        TradingSession(time(13, 0), time(16, 0), False, "afternoon"),
    ),
    daily_close_time=time(16, 0),
    bars_per_day_1m=330,
)

US_STOCK_PROFILE = MarketSessionProfile(
    market_id="US_STOCK",
    timezone="America/New_York",
    sessions=(
        TradingSession(time(9, 30), time(16, 0), False, "regular"),
    ),
    daily_close_time=time(16, 0),
    bars_per_day_1m=390,
)

CRYPTO_24H_PROFILE = MarketSessionProfile(
    market_id="CRYPTO",
    timezone="UTC",
    sessions=(
        TradingSession(time(0, 0), time(23, 59, 59), False, "continuous"),
    ),
    daily_close_time=time(23, 59, 59),
    bars_per_day_1m=1440,
)

# Default CN hybrid profile: supports A-share day sessions + optional night session (21:00..02:30)
CN_DEFAULT_PROFILE = MarketSessionProfile(
    market_id="CN",
    timezone="Asia/Shanghai",
    sessions=(
        TradingSession(time(9, 30), time(11, 30), False, "morning"),
        TradingSession(time(13, 0), time(15, 0), False, "afternoon"),
        TradingSession(time(21, 0), time(2, 30), True, "night"),
    ),
    daily_close_time=time(15, 0),
    bars_per_day_1m=240,
)

MARKET_SESSION_PROFILES: dict[str, MarketSessionProfile] = {
    "cn": CN_DEFAULT_PROFILE,
    "chn": CN_DEFAULT_PROFILE,
    "hkg": HK_STOCK_PROFILE,
    "usa": US_STOCK_PROFILE,
    "global": CRYPTO_24H_PROFILE,
    "cn_stock": CN_STOCK_PROFILE,
    "a_share": CN_STOCK_PROFILE,
    "cn_futures": CN_FUTURES_PROFILE,
    "futures": CN_FUTURES_PROFILE,
    "hk": HK_STOCK_PROFILE,
    "hk_stock": HK_STOCK_PROFILE,
    "us": US_STOCK_PROFILE,
    "us_stock": US_STOCK_PROFILE,
    "crypto": CRYPTO_24H_PROFILE,
    "24h": CRYPTO_24H_PROFILE,
}


def get_market_session_profile(
    market: str | MarketSessionProfile | None = None,
) -> MarketSessionProfile:
    """Resolve a market identifier or profile object into a MarketSessionProfile."""
    if isinstance(market, MarketSessionProfile):
        return market
    if not market:
        return CN_DEFAULT_PROFILE
    key = str(market).strip().lower()
    if key in MARKET_SESSION_PROFILES:
        return MARKET_SESSION_PROFILES[key]
    raise ValueError(
        f"Unknown market session profile {market!r}; supported: {sorted(MARKET_SESSION_PROFILES)}"
    )


class TradingCalendar:
    """Canonical market trading calendar supporting exact daily, intraday, weekly, and monthly shifts.

    Unlike per-instrument row shifting, shifting on a canonical trading calendar never
    silently skips suspended or missing trading days.
    """

    def __init__(
        self,
        trading_days: Iterable[str],
        *,
        session_profile: MarketSessionProfile | str | None = None,
    ) -> None:
        normalized = sorted({str(d)[:10] for d in trading_days if d})
        self._days: tuple[str, ...] = tuple(normalized)
        self._index: dict[str, int] = {d: i for i, d in enumerate(self._days)}
        self.session_profile: MarketSessionProfile = get_market_session_profile(session_profile)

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

    def expand_start_date(
        self,
        start_date: str,
        lag_periods: int,
        *,
        frequency: str = "1d",
        session_profile: MarketSessionProfile | str | None = None,
    ) -> str:
        """Compute an expanded backward start_date guaranteed to cover `lag_periods`."""
        if lag_periods <= 0:
            return start_date
        profile = (
            get_market_session_profile(session_profile)
            if session_profile is not None
            else self.session_profile
        )
        freq = (frequency or "1d").lower()
        base = date.fromisoformat(start_date[:10])
        if freq in ("1m", "5m", "15m", "30m", "60m", "1h", "tick"):
            mins_map = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60, "1h": 60, "tick": 1}
            bars_per_day = max(1, profile.bars_per_day_1m // mins_map.get(freq, 1))
            trading_days_needed = max(2, (lag_periods // bars_per_day) + 3)
            return self.expand_start_date(start_date, trading_days_needed, frequency="1d")
        if freq in ("1w", "week", "weekly"):
            return self.expand_start_date(start_date, lag_periods * 5 + 5, frequency="1d")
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
        if self._days:
            pos = bisect_left(self._days, start_date[:10])
            target_idx = max(0, pos - lag_periods - 5)
            if target_idx < len(self._days):
                return self._days[target_idx]
        return (base - timedelta(days=int(lag_periods * 2.2) + 30)).isoformat()


def build_trading_calendar(
    catalog_days: Iterable[str],
    observed_dates: Iterable[str] | None = None,
    *,
    session_profile: MarketSessionProfile | str | None = None,
) -> TradingCalendar:
    """Build a TradingCalendar prioritizing catalog-declared trading days, unioned with observed dates."""
    merged = set(str(d)[:10] for d in catalog_days if d)
    if observed_dates is not None:
        merged.update(str(d)[:10] for d in observed_dates if d)
    return TradingCalendar(merged, session_profile=session_profile)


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
