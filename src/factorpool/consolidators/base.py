"""Base consolidator protocol, data structures, and streaming cross-chunk panel consolidation.

Session boundaries are driven entirely by ``MarketSessionProfile`` from
``factorpool.data.calendar`` — no market hours are hardcoded here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from ..data.calendar import MarketSessionProfile, get_market_session_profile
from ..data.factor_bridge import FactorPanel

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


@dataclass
class PanelCarryState:
    """Incomplete trailing window carried across streaming chunks without lookahead."""

    window_key: Any
    expected_end: pd.Timestamp
    timestamps: np.ndarray
    dates: list[str]
    symbols: tuple[str, ...]
    fields: dict[str, np.ndarray]
    valid_mask: np.ndarray
    signal_mask: np.ndarray


def _aggregate_block(block: np.ndarray, rule: str) -> np.ndarray:
    """Aggregate a (L, N) float64 block along axis 0 according to `rule`."""
    n_s = block.shape[1]
    if block.shape[0] == 1:
        return block[0].copy()
    out = np.full(n_s, np.nan, dtype=np.float64)
    finite = np.isfinite(block)
    has_any = finite.any(axis=0)
    if not has_any.any():
        return out
    cols = np.flatnonzero(has_any)
    if rule == "last":
        rev_idx = np.argmax(finite[::-1, has_any], axis=0)
        row_idx = (block.shape[0] - 1) - rev_idx
        out[cols] = block[row_idx, cols]
    elif rule == "first":
        row_idx = np.argmax(finite[:, has_any], axis=0)
        out[cols] = block[row_idx, cols]
    elif rule == "max":
        out[cols] = np.nanmax(block[:, has_any], axis=0)
    elif rule == "min":
        out[cols] = np.nanmin(block[:, has_any], axis=0)
    elif rule == "sum":
        out[cols] = np.nansum(block[:, has_any], axis=0)
    elif rule == "mean":
        out[cols] = np.nanmean(block[:, has_any], axis=0)
    return out


class BaseConsolidator:
    """Extensible LEAN-style consolidator base class.

    Supports both per-bar streaming ``update(bar)`` and vectorized cross-sectional
    streaming ``consolidate_panel_chunk(panel, is_final_chunk=...)`` with exact
    cross-chunk incomplete-window carryover.
    """

    def __init__(
        self,
        period: timedelta | str | Callable[[datetime], tuple[datetime, datetime]],
        *,
        field_rules: Mapping[str, str] | None = None,
        emit_incomplete_on_session_end: bool = True,
        drop_incomplete_head: bool = False,
        session_profile: MarketSessionProfile | str | None = None,
    ) -> None:
        self.period = period
        self.emit_incomplete_on_session_end = bool(emit_incomplete_on_session_end)
        self.drop_incomplete_head = bool(drop_incomplete_head)
        self.session_profile: MarketSessionProfile = get_market_session_profile(session_profile)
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
        self._panel_carry: PanelCarryState | None = None
        self.consolidated: Any = None

    def register_handler(self, handler: Callable[[Any], Any]) -> None:
        if handler not in self._handlers:
            self._handlers.append(handler)

    def reset(self) -> None:
        self._working.clear()
        self._working_key.clear()
        self._working_end.clear()
        self._panel_carry = None
        self.consolidated = None

    def _rule_for(self, field_name: str) -> str:
        return self.field_rules.get(field_name, "last")

    def window_key_and_end(self, ts: pd.Timestamp) -> tuple[Any, pd.Timestamp]:
        """Map a bar end timestamp to ``(window_key, expected_window_end)``.

        Subclasses (``TimePeriodConsolidator``, ``CalendarConsolidator``, or
        custom user consolidators) override this method.
        """
        from .time import compute_time_window_key_and_end
        from .calendar import compute_calendar_window_key_and_end

        if isinstance(self.period, timedelta):
            return compute_time_window_key_and_end(ts, self.period, self.session_profile)
        return compute_calendar_window_key_and_end(ts, self.period, self.session_profile)

    def _is_window_complete(self, actual_end: pd.Timestamp, expected_end: pd.Timestamp) -> bool:
        """Return True if a window ending at `actual_end` is complete without waiting for more bars."""
        if actual_end >= expected_end:
            return True
        if self.emit_incomplete_on_session_end and self.session_profile.is_session_close(actual_end):
            return True
        return False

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
        win_key, win_end = self.window_key_and_end(ts)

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

        fields_dict = state["fields"]
        for fname in ("open", "high", "low", "close", "volume", "amount"):
            if hasattr(bar, fname):
                val = getattr(bar, fname)
                if val is not None:
                    fields_dict.setdefault(fname, []).append(float(val))
        for fname, val in getattr(bar, "extras", {}).items():
            if val is not None:
                fields_dict.setdefault(fname, []).append(float(val))

        if self._is_window_complete(ts, win_end):
            emitted = self._finalize_symbol(symbol)
        return emitted

    def flush(self, symbol: str | None = None) -> list[TradeBar]:
        """Flush pending incomplete windows (only when explicitly requested)."""
        targets = [symbol] if symbol is not None else list(self._working.keys())
        out: list[TradeBar] = []
        for sym in targets:
            bar = self._finalize_symbol(sym)
            if bar is not None:
                out.append(bar)
        return out

    def _align_carry_to_symbols(self, carry: PanelCarryState, target_symbols: tuple[str, ...]) -> PanelCarryState:
        if carry.symbols == target_symbols:
            return carry
        old_pos = {s: i for i, s in enumerate(carry.symbols)}
        n_t = len(carry.timestamps)
        n_s = len(target_symbols)
        new_fields: dict[str, np.ndarray] = {}
        for alias, arr in carry.fields.items():
            aligned = np.full((n_t, n_s), np.nan, dtype=np.float64)
            for j, sym in enumerate(target_symbols):
                oi = old_pos.get(sym)
                if oi is not None:
                    aligned[:, j] = arr[:, oi]
            new_fields[alias] = aligned
        new_valid = np.zeros((n_t, n_s), dtype=bool)
        for j, sym in enumerate(target_symbols):
            oi = old_pos.get(sym)
            if oi is not None:
                new_valid[:, j] = carry.valid_mask[:, oi]
        return PanelCarryState(
            window_key=carry.window_key,
            expected_end=carry.expected_end,
            timestamps=carry.timestamps,
            dates=carry.dates,
            symbols=target_symbols,
            fields=new_fields,
            valid_mask=new_valid,
            signal_mask=carry.signal_mask,
        )

    def consolidate_panel_chunk(
        self,
        panel: FactorPanel,
        *,
        is_final_chunk: bool = True,
        drop_incomplete_tail: bool = True,
    ) -> tuple[FactorPanel, np.ndarray]:
        """Vectorized cross-sectional consolidation supporting streaming chunk carryover.

        When ``is_final_chunk=False``, an incomplete trailing window is stored in
        ``self._panel_carry`` and prepended to the next chunk seamlessly so chunked
        execution produces bit-for-bit identical consolidated bars to single-pass
        execution.
        """
        carry = self._panel_carry
        self._panel_carry = None
        carry_len = 0

        if carry is not None and panel.n_times > 0:
            carry = self._align_carry_to_symbols(carry, panel.symbols)
            carry_len = len(carry.timestamps)
            timestamps = np.concatenate([carry.timestamps, panel.timestamps])
            dates = list(carry.dates) + list(panel.dates)
            valid_mask = np.concatenate([carry.valid_mask, panel.valid_mask], axis=0)
            signal_mask = np.concatenate([carry.signal_mask, panel.signal_mask], axis=0)
            all_aliases = set(carry.fields) | set(panel.fields)
            fields: dict[str, np.ndarray] = {}
            for alias in all_aliases:
                left = carry.fields.get(alias, np.full((carry_len, panel.n_symbols), np.nan, dtype=np.float64))
                right = panel.fields.get(alias, np.full((panel.n_times, panel.n_symbols), np.nan, dtype=np.float64))
                fields[alias] = np.concatenate([left, right], axis=0)
        elif carry is not None and panel.n_times == 0:
            timestamps = carry.timestamps
            dates = list(carry.dates)
            valid_mask = carry.valid_mask
            signal_mask = carry.signal_mask
            fields = dict(carry.fields)
            carry_len = len(carry.timestamps)
        else:
            timestamps = panel.timestamps
            dates = list(panel.dates)
            valid_mask = panel.valid_mask
            signal_mask = panel.signal_mask
            fields = panel.fields

        n_t = len(timestamps)
        n_s = panel.n_symbols if panel.n_symbols > 0 else (len(carry.symbols) if carry is not None else 0)
        symbols = panel.symbols if panel.n_symbols > 0 else (carry.symbols if carry is not None else ())
        if n_t == 0:
            empty = FactorPanel(
                timestamps=np.array([], dtype="datetime64[ns]"),
                dates=[],
                symbols=symbols,
                fields={alias: np.empty((0, n_s), dtype=np.float64) for alias in fields},
                valid_mask=np.zeros((0, n_s), dtype=bool),
                signal_mask=np.zeros(0, dtype=bool),
                frequency=self._frequency_label(),
                start_date=panel.start_date,
                end_date=panel.end_date,
                snapshot_id=panel.snapshot_id,
                datasets_used=panel.datasets_used,
                source_type=panel.source_type,
            )
            return empty, np.array([], dtype=np.int64)

        pd_ts = pd.to_datetime(timestamps)
        win_keys: list[Any] = []
        win_ends: list[pd.Timestamp] = []
        for ts in pd_ts:
            k, w_end = self.window_key_and_end(ts)
            win_keys.append(k)
            win_ends.append(w_end)

        groups: list[tuple[int, int, Any, pd.Timestamp]] = []
        g_start = 0
        for i in range(1, n_t):
            if win_keys[i] != win_keys[g_start]:
                groups.append((g_start, i - 1, win_keys[g_start], win_ends[g_start]))
                g_start = i
        groups.append((g_start, n_t - 1, win_keys[g_start], win_ends[g_start]))

        # Handle trailing window:
        # - For non-final chunks: if trailing window is not guaranteed complete (or for calendar
        #   periods that can still receive more bars in the next chunk), carry it forward.
        # - For final chunk: drop incomplete tail when drop_incomplete_tail=True.
        if groups:
            last_s, last_e, last_key, expected_end = groups[-1]
            actual_end = pd_ts[last_e]
            is_complete = self._is_window_complete(actual_end, expected_end)
            if not is_final_chunk:
                if not is_complete:
                    groups.pop()
                    sl = slice(last_s, last_e + 1)
                    self._panel_carry = PanelCarryState(
                        window_key=last_key,
                        expected_end=expected_end,
                        timestamps=timestamps[sl].copy(),
                        dates=dates[last_s : last_e + 1],
                        symbols=symbols,
                        fields={k: v[sl].copy() for k, v in fields.items()},
                        valid_mask=valid_mask[sl].copy(),
                        signal_mask=signal_mask[sl].copy(),
                    )
            else:
                if drop_incomplete_tail and isinstance(self.period, timedelta) and self.period < timedelta(days=1):
                    if not is_complete:
                        groups.pop()

        # Optional incomplete head drop (only on first chunk when carry_len == 0)
        if self.drop_incomplete_head and carry_len == 0 and groups and isinstance(self.period, timedelta) and self.period < timedelta(days=1):
            first_s, first_e, _, first_expected_end = groups[0]
            first_start_ts = pd_ts[first_s]
            expected_start = first_expected_end - pd.Timedelta(seconds=int(self.period.total_seconds()))
            # If the first bar starts well after expected_start + 1 base step, head is incomplete
            if first_e == first_s and first_start_ts > expected_start + pd.Timedelta(minutes=1):
                groups.pop(0)

        n_c = len(groups)
        out_ts = np.empty(n_c, dtype="datetime64[ns]")
        out_dates: list[str] = []
        out_signal = np.zeros(n_c, dtype=bool)
        out_valid = np.zeros((n_c, n_s), dtype=bool)
        source_end_indices = np.empty(n_c, dtype=np.int64)
        out_fields: dict[str, np.ndarray] = {
            alias: np.full((n_c, n_s), np.nan, dtype=np.float64)
            for alias in fields
        }

        for c_idx, (s_i, e_i, _, _) in enumerate(groups):
            out_ts[c_idx] = timestamps[e_i]
            out_dates.append(dates[e_i])
            out_signal[c_idx] = bool(signal_mask[e_i])
            # Index relative to current panel (may be -1 if finalized solely from carry before first bar of new chunk)
            source_end_indices[c_idx] = e_i - carry_len
            sl = slice(s_i, e_i + 1)
            out_valid[c_idx] = np.any(valid_mask[sl], axis=0)
            for alias, arr in fields.items():
                out_fields[alias][c_idx] = _aggregate_block(arr[sl], self._rule_for(alias))

        consolidated_panel = FactorPanel(
            timestamps=out_ts,
            dates=out_dates,
            symbols=symbols,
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

    def consolidate_panel(
        self,
        panel: FactorPanel,
        *,
        drop_incomplete_tail: bool = True,
    ) -> tuple[FactorPanel, np.ndarray]:
        """Single-pass vectorized cross-sectional consolidation over an entire panel."""
        self._panel_carry = None
        return self.consolidate_panel_chunk(
            panel,
            is_final_chunk=True,
            drop_incomplete_tail=drop_incomplete_tail,
        )

    def _frequency_label(self) -> str:
        if isinstance(self.period, str):
            return self.period
        if isinstance(self.period, timedelta):
            mins = int(self.period.total_seconds() // 60)
            if mins >= 1440:
                return f"{mins // 1440}d"
            return f"{mins}m"
        return "custom"
