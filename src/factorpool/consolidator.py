"""LEAN-style standalone Consolidators for FactorPool.

Supports:
- Time-period consolidation (e.g. timedelta(minutes=5), timedelta(minutes=15), timedelta(hours=1))
- Calendar-period consolidation ('1d'/'daily', '1w'/'weekly', '1M'/'monthly', or custom callable)
- Multi-consolidator registration & custom consolidator extension via BaseConsolidator
- Trading-calendar / lunch-break / night-session / cross-day / timezone boundary handling
- Exact OHLCV aggregation (open=first, high=max, low=min, close=last, volume=sum, amount=sum)
  plus explicit aggregation rules for custom fields
- Vectorized cross-sectional panel consolidation synchronizing all symbols at completed windows
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .data.factor_bridge import FactorPanel

DEFAULT_FIELD_RULES: dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "prev_close": "first",
    "volume": "sum",
    "amount": "sum",
    "turnover": "sum",
}

SUPPORTED_AGG_RULES = frozenset(("first", "last", "max", "min", "sum", "mean"))


@dataclass
class BaseData:
    """Base market data point compatible with LEAN-style Indicator inputs."""

    time: datetime
    symbol: str = ""
    value: float = float("nan")
    end_time: datetime | None = None
    period: timedelta = timedelta(0)
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.end_time is None:
            self.end_time = self.time

    def __getattr__(self, name: str) -> Any:
        extras = self.__dict__.get("extras")
        if extras is not None and name in extras:
            return extras[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


@dataclass
class IndicatorDataPoint(BaseData):
    """Scalar indicator publication point."""

    def __init__(self, time: datetime, value: float, symbol: str = "") -> None:
        super().__init__(time=time, symbol=symbol, value=float(value), end_time=time)


@dataclass
class TradeBar(BaseData):
    """OHLCV + custom fields bar object."""

    open: float = float("nan")
    high: float = float("nan")
    low: float = float("nan")
    close: float = float("nan")
    volume: float = 0.0
    amount: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.isnan(self.value) and not np.isnan(self.close):
            self.value = self.close


def _session_bucket_id(ts: pd.Timestamp) -> tuple[Any, int]:
    """Identify trading session so windows never cross lunch breaks or trading days.

    A-share equity sessions:
    - Morning:   09:30 .. 11:30  (session 1)
    - Afternoon: 13:00 .. 15:00  (session 2)
    - Night:     20:00 .. 23:59  (session 3, same calendar day)
                 00:00 .. 03:00  (session 3, previous calendar day's night session)
    - Other/24h: session 0 on same calendar day
    """
    t = ts.time()
    d = ts.date()
    if time(9, 0) <= t <= time(11, 30, 59):
        return (d, 1)
    if time(13, 0) <= t <= time(15, 30, 59):
        return (d, 2)
    if t >= time(20, 0):
        return (d, 3)
    if t <= time(3, 0):
        return (d - timedelta(days=1), 3)
    return (d, 0)


def _session_anchor(ts: pd.Timestamp) -> pd.Timestamp:
    """Anchor timestamp for intra-session window alignment (e.g., 09:30, 13:00, 21:00)."""
    t = ts.time()
    base = ts.normalize()
    if time(9, 0) <= t <= time(11, 30, 59):
        return base + pd.Timedelta(hours=9, minutes=30)
    if time(13, 0) <= t <= time(15, 30, 59):
        return base + pd.Timedelta(hours=13, minutes=0)
    if t >= time(20, 0):
        return base + pd.Timedelta(hours=21, minutes=0)
    if t <= time(3, 0):
        return (base - pd.Timedelta(days=1)) + pd.Timedelta(hours=21, minutes=0)
    return base


def _compute_window_key_and_end(
    ts: pd.Timestamp,
    period: timedelta | str | Callable[[datetime], tuple[datetime, datetime]],
) -> tuple[Any, pd.Timestamp]:
    """Map a bar end timestamp to its (window_key, window_end_timestamp)."""
    if callable(period):
        start_dt, end_dt = period(ts.to_pydatetime())
        end_ts = pd.Timestamp(end_dt)
        return (pd.Timestamp(start_dt), end_ts), end_ts

    if isinstance(period, str):
        token = period.strip().lower()
        if token in ("1d", "daily", "day"):
            d = ts.date()
            return ("1d", d), ts.normalize() + pd.Timedelta(hours=15)
        if token in ("1w", "weekly", "week"):
            iso = ts.isocalendar()
            key = ("1w", int(iso[0]), int(iso[1]))
            # Friday 15:00 of ISO week (panel consolidation uses actual last trading bar in window)
            week_end = ts.normalize() + pd.Timedelta(days=(4 - ts.weekday()), hours=15)
            return key, week_end
        if token in ("1m_cal", "1mo", "monthly", "month"):
            key = ("1M", ts.year, ts.month)
            month_end = (ts.normalize() + pd.offsets.MonthEnd(0)) + pd.Timedelta(hours=15)
            return key, month_end
        raise ValueError(f"Unsupported calendar period string: {period!r}")

    if isinstance(period, timedelta):
        total_secs = int(period.total_seconds())
        if total_secs <= 0:
            raise ValueError("Consolidator period must be positive")
        if total_secs >= 86400:
            days = max(1, total_secs // 86400)
            epoch_day = (ts.normalize() - pd.Timestamp("1970-01-01", tz=ts.tz)).days
            bucket = epoch_day // days
            end_ts = pd.Timestamp("1970-01-01", tz=ts.tz) + pd.Timedelta(days=(bucket + 1) * days - 1)
            return ("day_n", bucket), end_ts

        sess_id = _session_bucket_id(ts)
        anchor = _session_anchor(ts)
        # Bar timestamp represents bar close (e.g. 09:31..09:35 belong to 09:35 window).
        # Subtract 1 microsecond so exact boundary (09:35:00) stays in [09:30, 09:35] rather than next window.
        elapsed = (ts - anchor).total_seconds()
        if elapsed <= 0:
            idx = 0
        else:
            idx = int((elapsed - 1e-6) // total_secs)
        win_end = anchor + pd.Timedelta(seconds=(idx + 1) * total_secs)
        return (sess_id, idx), win_end

    raise TypeError(f"Unsupported period specification: {period!r}")


class BaseConsolidator:
    """Extensible LEAN-style consolidator base class."""

    def __init__(
        self,
        period: timedelta | str | Callable[[datetime], tuple[datetime, datetime]],
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
    ) -> None:
        self.period = period
        self.emit_incomplete_on_session_end = bool(emit_incomplete_on_session_end)
        rules = dict(DEFAULT_FIELD_RULES)
        if field_rules:
            for k, v in field_rules.items():
                if v not in SUPPORTED_AGG_RULES:
                    raise ValueError(f"Unsupported aggregation rule '{v}' for field '{k}'")
                rules[k] = v
        self.field_rules: dict[str, str] = rules
        self._handlers: list[Callable[[Any], Any]] = []
        self._working: dict[str, dict[str, Any]] = {}
        self._working_key: dict[str, Any] = {}
        self._working_end: dict[str, pd.Timestamp] = {}
        self.consolidated: Any = None

    def register_handler(self, handler: Callable[[Any], Any]) -> None:
        if handler not in self._handlers:
            self._handlers.append(handler)

    def reset(self) -> None:
        self._working.clear()
        self._working_key.clear()
        self._working_end.clear()
        self.consolidated = None

    def _rule_for(self, field_name: str) -> str:
        return self.field_rules.get(field_name, "last")

    def _emit_bar(self, bar: TradeBar) -> None:
        self.consolidated = bar
        for handler in self._handlers:
            handler(bar)

    def _finalize_symbol(self, symbol: str) -> TradeBar | None:
        state = self._working.pop(symbol, None)
        self._working_key.pop(symbol, None)
        self._working_end.pop(symbol, None)
        if not state:
            return None
        agg: dict[str, float] = {}
        for fname, values in state["fields"].items():
            rule = self._rule_for(fname)
            arr = np.asarray(values, dtype=np.float64)
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                agg[fname] = float("nan")
            elif rule == "first":
                agg[fname] = float(valid[0])
            elif rule == "last":
                agg[fname] = float(valid[-1])
            elif rule == "max":
                agg[fname] = float(np.max(valid))
            elif rule == "min":
                agg[fname] = float(np.min(valid))
            elif rule == "sum":
                agg[fname] = float(np.sum(valid))
            elif rule == "mean":
                agg[fname] = float(np.mean(valid))
        extras = {
            k: v for k, v in agg.items()
            if k not in ("open", "high", "low", "close", "volume", "amount")
        }
        end_dt = state["end_time"].to_pydatetime()
        bar = TradeBar(
            time=end_dt,
            end_time=end_dt,
            symbol=symbol,
            period=self.period if isinstance(self.period, timedelta) else timedelta(0),
            open=agg.get("open", float("nan")),
            high=agg.get("high", float("nan")),
            low=agg.get("low", float("nan")),
            close=agg.get("close", float("nan")),
            volume=agg.get("volume", 0.0),
            amount=agg.get("amount", 0.0),
            value=agg.get("close", float("nan")),
            extras=extras,
        )
        self._emit_bar(bar)
        return bar

    def update(self, bar: BaseData) -> TradeBar | None:
        """Streaming per-symbol bar update; emits completed window without lookahead."""
        symbol = str(getattr(bar, "symbol", "") or "")
        ts = pd.Timestamp(getattr(bar, "end_time", None) or getattr(bar, "time"))
        win_key, win_end = _compute_window_key_and_end(ts, self.period)

        emitted: TradeBar | None = None
        prev_key = self._working_key.get(symbol)
        if prev_key is not None and prev_key != win_key:
            emitted = self._finalize_symbol(symbol)

        state = self._working.get(symbol)
        if state is None:
            state = {"end_time": ts, "fields": {}}
            self._working[symbol] = state
            self._working_key[symbol] = win_key
            self._working_end[symbol] = win_end
        else:
            state["end_time"] = ts

        # Extract standard OHLCV + extras
        fields_dict = state["fields"]
        for fname in ("open", "high", "low", "close", "volume", "amount"):
            if hasattr(bar, fname):
                val = getattr(bar, fname)
                if val is not None:
                    fields_dict.setdefault(fname, []).append(float(val))
        for fname, val in getattr(bar, "extras", {}).items():
            if val is not None:
                fields_dict.setdefault(fname, []).append(float(val))

        # If this bar hits the exact window end boundary, finalize immediately
        if ts >= win_end:
            emitted = self._finalize_symbol(symbol)
        return emitted

    def flush(self, symbol: str | None = None) -> list[TradeBar]:
        """Flush pending incomplete windows (only if explicitly requested)."""
        targets = [symbol] if symbol is not None else list(self._working.keys())
        out: list[TradeBar] = []
        for sym in targets:
            bar = self._finalize_symbol(sym)
            if bar is not None:
                out.append(bar)
        return out

    def consolidate_panel(
        self,
        panel: FactorPanel,
        *,
        drop_incomplete_tail: bool = True,
    ) -> tuple[FactorPanel, np.ndarray]:
        """Vectorized cross-sectional consolidation across all symbols simultaneously.

        Returns (consolidated_panel, source_end_indices) where source_end_indices[c]
        is the exact base-panel timestamp index at which consolidated bar `c` completes.
        Guarantees every symbol is synchronized at the exact same window boundary.
        """
        n_t = panel.n_times
        n_s = panel.n_symbols
        if n_t == 0:
            return panel, np.array([], dtype=np.int64)

        pd_ts = pd.to_datetime(panel.timestamps)
        win_keys: list[Any] = []
        win_ends: list[pd.Timestamp] = []
        for ts in pd_ts:
            k, w_end = _compute_window_key_and_end(ts, self.period)
            win_keys.append(k)
            win_ends.append(w_end)

        # Group consecutive indices with identical window key (timestamps are sorted)
        groups: list[tuple[int, int, pd.Timestamp]] = []  # (start_idx, end_idx_incl, expected_end)
        g_start = 0
        for i in range(1, n_t):
            if win_keys[i] != win_keys[g_start]:
                groups.append((g_start, i - 1, win_ends[g_start]))
                g_start = i
        groups.append((g_start, n_t - 1, win_ends[g_start]))

        # Check whether the very last window is incomplete (only for fixed timedelta intraday)
        if drop_incomplete_tail and groups and isinstance(self.period, timedelta) and self.period < timedelta(days=1):
            last_start, last_end, expected_end = groups[-1]
            actual_end = pd_ts[last_end]
            # If the last bar did not reach expected_end and is not a session close (11:30 / 15:00), drop incomplete tail
            is_session_close = actual_end.time() in (time(11, 30), time(15, 0))
            if actual_end < expected_end and not (self.emit_incomplete_on_session_end and is_session_close):
                groups.pop()

        n_c = len(groups)
        out_ts = np.empty(n_c, dtype="datetime64[ns]")
        out_dates: list[str] = []
        out_signal = np.zeros(n_c, dtype=bool)
        out_valid = np.zeros((n_c, n_s), dtype=bool)
        source_end_indices = np.empty(n_c, dtype=np.int64)
        out_fields: dict[str, np.ndarray] = {
            alias: np.full((n_c, n_s), np.nan, dtype=np.float64)
            for alias in panel.fields
        }

        for c_idx, (s_i, e_i, _) in enumerate(groups):
            out_ts[c_idx] = panel.timestamps[e_i]
            out_dates.append(panel.dates[e_i])
            out_signal[c_idx] = bool(panel.signal_mask[e_i])
            source_end_indices[c_idx] = e_i
            sl = slice(s_i, e_i + 1)
            out_valid[c_idx] = np.any(panel.valid_mask[sl], axis=0)

            for alias, arr in panel.fields.items():
                block = arr[sl]  # shape (L, N)
                rule = self._rule_for(alias)
                if block.shape[0] == 1:
                    out_fields[alias][c_idx] = block[0]
                    continue
                if rule == "last":
                    # Last finite value per column
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        rev_idx = np.argmax(finite[::-1, has_any], axis=0)
                        row_idx = (block.shape[0] - 1) - rev_idx
                        out_fields[alias][c_idx, has_any] = block[row_idx, np.flatnonzero(has_any)]
                elif rule == "first":
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        row_idx = np.argmax(finite[:, has_any], axis=0)
                        out_fields[alias][c_idx, has_any] = block[row_idx, np.flatnonzero(has_any)]
                elif rule == "max":
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        out_fields[alias][c_idx, has_any] = np.nanmax(block[:, has_any], axis=0)
                elif rule == "min":
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        out_fields[alias][c_idx, has_any] = np.nanmin(block[:, has_any], axis=0)
                elif rule == "sum":
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        out_fields[alias][c_idx, has_any] = np.nansum(block[:, has_any], axis=0)
                elif rule == "mean":
                    finite = np.isfinite(block)
                    has_any = finite.any(axis=0)
                    if has_any.any():
                        out_fields[alias][c_idx, has_any] = np.nanmean(block[:, has_any], axis=0)

        consolidated_panel = FactorPanel(
            timestamps=out_ts,
            dates=out_dates,
            symbols=panel.symbols,
            fields=out_fields,
            valid_mask=out_valid,
            signal_mask=out_signal,
            frequency=self._frequency_label(),
            start_date=panel.start_date,
            end_date=panel.end_date,
            snapshot_id=panel.snapshot_id,
            datasets_used=panel.datasets_used,
            source_type=panel.source_type,
        )
        return consolidated_panel, source_end_indices

    def _frequency_label(self) -> str:
        if isinstance(self.period, str):
            return self.period
        if isinstance(self.period, timedelta):
            mins = int(self.period.total_seconds() // 60)
            if mins >= 1440:
                return f"{mins // 1440}d"
            return f"{mins}m"
        return "custom"


class TradeBarConsolidator(BaseConsolidator):
    """Standard LEAN-style TradeBar consolidator for time-delta and calendar periods."""

    def __init__(
        self,
        period: timedelta | str | Callable[[datetime], tuple[datetime, datetime]],
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
    ) -> None:
        super().__init__(
            period,
            field_rules=field_rules,
            emit_incomplete_on_session_end=emit_incomplete_on_session_end,
        )
