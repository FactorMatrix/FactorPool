"""Standalone, decoupled high-performance Factor Computation Engine for FactorPool.

Pipeline:
    Universal Data (FQDB / Parquet / Custom)
      -> Optional Consolidators (Time / Calendar / Custom, streaming-capable)
      -> PythonIndicator (stateful, per-callback isolated scopes)
      -> Unified C++20 Native Operator Kernel (_factorpool_native)
      -> FactorResult (values + explicit published_mask / value_valid_mask / ready_mask)

Completely decoupled from downstream portfolio simulation, forward returns,
neutralization, Sharpe/Fitness, and IC/IR evaluation. Factors that do NOT
reference ``close`` or price fields execute cleanly without any price dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Iterator, Literal, Sequence

import numpy as np
import pandas as pd

from .backtest import adjust_window, build_trading_day_ids, compute_adjustment
from .consolidators import BaseConsolidator
from .data.calendar import MarketSessionProfile, get_market_session_profile
from .data.catalog import DataCatalog
from .data.factor_bridge import FactorPanel, build_catalog_from_config, discover_union_symbols, iter_factor_panel_chunks, load_factor_panel

_PRICE_ADJ_FIELDS = frozenset(("open", "high", "low", "close", "value", "prev_close"))
_VOLUME_ADJ_FIELDS = frozenset(("volume",))

PublicationConflictPolicy = Literal["last_wins", "first_wins", "raise"]


@dataclass
class FrameInput:
    """Cross-sectional bar input passed to PythonIndicator callbacks."""

    time: datetime
    end_time: datetime
    symbols: list[str]
    _fields: dict[str, np.ndarray]

    def __getattr__(self, name: str) -> Any:
        fields = self.__dict__.get("_fields")
        if fields is not None and name in fields:
            return fields[name]
        raise AttributeError(f"FrameInput has no field '{name}' (available: {sorted(fields or {})})")


@dataclass
class FactorResult:
    """Decoupled factor computation output with explicit publication & validity semantics.

    Distinguishes five states cleanly without conflating NaN with non-publication:
    1. Unpublished bar:        ``published_mask[t] == False``
    2. Published-but-NaN:      ``published_mask[t] == True`` and ``value_valid_mask[t, j] == False``
    3. Published zero value:   ``published_mask[t] == True``, ``value_valid_mask[t, j] == True``, ``values[t, j] == 0.0``
    4. Published unchanged:    ``published_mask[t] == True`` even if ``values[t] == values[t-1]``
    5. Warmup internal bar:    ``signal_mask[t] == False`` (or ``ready_mask[t] == False``)
    """

    timestamps: np.ndarray
    dates: list[str]
    symbols: tuple[str, ...]
    values: np.ndarray
    published_mask: np.ndarray
    value_valid_mask: np.ndarray
    ready_mask: np.ndarray
    signal_mask: np.ndarray
    warmup_completed_bar: int
    publication_count: int
    frequency: str
    start_date: str
    end_date: str
    consolidator_count: int = 0
    chunk_count: int = 1
    publication_conflict_policy: str = "last_wins"
    native_stats: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    output_parquet_path: str | None = None
    written_rows: int = 0

    @property
    def n_times(self) -> int:
        return int(len(self.timestamps))

    @property
    def n_symbols(self) -> int:
        return int(len(self.symbols))

    def published_only(self, *, signal_window_only: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(timestamps, values, value_valid_mask)`` filtered strictly to published bars."""
        mask = self.published_mask & self.signal_mask if signal_window_only else self.published_mask
        return self.timestamps[mask], self.values[mask], self.value_valid_mask[mask]

    def to_dataframe(self, *, published_only: bool = True, signal_window_only: bool = True) -> pd.DataFrame:
        """Return wide DataFrame (index=timestamp, columns=symbols)."""
        if published_only:
            ts, vals, _ = self.published_only(signal_window_only=signal_window_only)
        else:
            mask = self.signal_mask if signal_window_only else np.ones(self.n_times, dtype=bool)
            ts, vals = self.timestamps[mask], self.values[mask]
        return pd.DataFrame(vals, index=pd.DatetimeIndex(ts, name="timestamp"), columns=list(self.symbols))

    def to_long_dataframe(self, *, signal_window_only: bool = True, drop_nan: bool = False) -> pd.DataFrame:
        """Return long-form ``(timestamp, symbol, value, is_valid)`` DataFrame for published bars."""
        ts, vals, vmask = self.published_only(signal_window_only=signal_window_only)
        n_t, n_s = vals.shape
        if n_t == 0 or n_s == 0:
            return pd.DataFrame(columns=["timestamp", "symbol", "value", "is_valid"])
        ts_rep = np.repeat(ts, n_s)
        sym_rep = np.tile(np.asarray(self.symbols, dtype=object), n_t)
        val_flat = vals.reshape(-1)
        valid_flat = vmask.reshape(-1)
        df = pd.DataFrame({
            "timestamp": pd.DatetimeIndex(ts_rep),
            "symbol": sym_rep,
            "value": val_flat,
            "is_valid": valid_flat,
        })
        if drop_nan:
            df = df[df["is_valid"]].reset_index(drop=True)
        return df


def _frequency_to_minutes(freq: str, profile: MarketSessionProfile) -> float:
    tok = (freq or "1d").strip().lower()
    if tok in ("1d", "daily", "day"):
        return float(profile.bars_per_day_1m)
    if tok in ("1w", "weekly", "week"):
        return float(profile.bars_per_day_1m * 5)
    if tok in ("1m_cal", "1mo", "monthly", "month") or freq == "1M":
        return float(profile.bars_per_day_1m * 22)
    if tok.endswith("m") and tok[:-1].isdigit():
        return float(max(1, int(tok[:-1])))
    if tok.endswith("h") and tok[:-1].isdigit():
        return float(max(1, int(tok[:-1])) * 60)
    if tok.endswith("d") and tok[:-1].isdigit():
        return float(max(1, int(tok[:-1])) * profile.bars_per_day_1m)
    return 1.0


def compute_warmup_bars(
    indicator: Any,
    consolidators: Sequence[tuple[BaseConsolidator, Callable]] | None = None,
    *,
    base_frequency: str = "1d",
    session_profile: MarketSessionProfile | str | None = None,
) -> int:
    """Compute required warmup bars in BASE frequency units.

    Formula:
        ``base_bars = window * ceil(consolidator_period / base_frequency)``
    Examples:
        - ``5m`` base + ``5m`` consolidator + ``window=20`` -> ``20`` base bars (NOT 100)
        - ``1m`` base + ``5m`` consolidator + ``window=20`` -> ``100`` base bars
        - ``5m`` base + ``15m`` consolidator + ``window=20`` -> ``60`` base bars
        - ``1d`` base + ``1w`` consolidator + ``window=10`` -> ``50`` base bars
    """
    raw_period = getattr(indicator, "warm_up_period", None)
    if raw_period is None or int(raw_period) <= 0:
        raw_period = getattr(indicator, "period", 1)
    try:
        base_warmup = max(1, int(raw_period))
    except (TypeError, ValueError):
        base_warmup = 1

    cons_list = list(consolidators) if consolidators is not None else list(
        getattr(indicator, "_registered_consolidators", [])
    )
    if not cons_list:
        return base_warmup

    profile = get_market_session_profile(session_profile)
    base_mins = _frequency_to_minutes(base_frequency, profile)

    max_ratio = 1
    for cons, _ in cons_list:
        p = cons.period
        if isinstance(p, str):
            cons_mins = _frequency_to_minutes(p, profile)
        elif isinstance(p, timedelta):
            secs = max(60.0, float(p.total_seconds()))
            cons_mins = secs / 60.0
            if secs >= 86400.0:
                days = secs / 86400.0
                cons_mins = days * float(profile.bars_per_day_1m)
        else:
            # Custom callable period: conservative 1-day ratio unless already daily
            cons_mins = max(base_mins, float(profile.bars_per_day_1m))
        ratio = max(1, int(math.ceil(cons_mins / max(1e-9, base_mins))))
        if ratio > max_ratio:
            max_ratio = ratio

    return base_warmup * max_ratio


def _extract_indicator_vector(value: Any, n_symbols: int) -> np.ndarray:
    if value is None:
        return np.full(n_symbols, np.nan, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_symbols, float(arr), dtype=np.float64)
    if arr.shape == (n_symbols,):
        return arr.copy()
    raise ValueError(f"Indicator.value must be scalar or shape ({n_symbols},), got {arr.shape}")


class _DynamicForwardAdjuster:
    """Unified C++20 dynamic forward adjustment state for daily & intraday panels.

    Key invariants:
    - Uses shared C++20 ``compute_adjustment`` & ``adjust_window`` kernels.
    - Current trading day prices/volumes are NEVER modified (Q = 1.0 on day t).
    - Zero per-minute recomputation within the same trading day.
    - Zero replay on normal trading days when (q, segment) is unchanged.
    - On ex-dividend days, adjusts only the compact W-bar raw history buffer in
      C++20 and replays it so linear & nonlinear operators and Consolidators
      match naive bar-by-bar dynamic forward adjustment identically.
    - ``amount`` / ``turnover`` and non-OHLCV fields remain untouched.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        window_bars: int = 64,
        precomputed_adjustment: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.window_bars = max(2, int(window_bars))
        self._adj_state: Any = None
        self._last_daily_day_id: int = -1
        self._day_to_q: dict[int, np.ndarray] = {}
        self._day_to_seg: dict[int, np.ndarray] = {}
        self._day_has_exdiv: dict[int, bool] = {}

        self._current_day_id: int | None = None
        self._current_q: np.ndarray | None = None
        self._current_seg: np.ndarray | None = None

        # Compact raw history ring buffer: list of (ts_dt64, ts_ns, day_id, fields_row_dict, q_row, seg_row)
        self._symbols: tuple[str, ...] = ()
        self._hist_ts: list[np.datetime64] = []
        self._hist_dates: list[str] = []
        self._hist_ns: list[int] = []
        self._hist_fields: dict[str, list[np.ndarray]] = {}
        self._hist_q: list[np.ndarray] = []
        self._hist_seg: list[np.ndarray] = []
        self._hist_valid: list[np.ndarray] = []
        self.exdiv_replay_count: int = 0
        self.exdiv_inplace_count: int = 0
        self.exdiv_approx_replay_count: int = 0
        self.last_recovery_mode: str = "none"
        self.max_truncation_error_bound: float = 0.0
        self.total_bars_seen: int = 0
        self._last_transition: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        if precomputed_adjustment is not None:
            self._ingest_precomputed(precomputed_adjustment)

    def _ingest_precomputed(self, pre: dict[str, Any]) -> None:
        d_ids = np.asarray(pre["dates"], dtype=np.int64)
        q_mat = np.asarray(pre["q"], dtype=np.float64)
        seg_mat = np.asarray(pre["segment"], dtype=np.int64)
        af_mat = pre.get("factor") if pre.get("factor") is not None else pre.get("adjustment_factor")
        af_arr = np.asarray(af_mat, dtype=np.float64) if af_mat is not None else None
        for i in range(len(d_ids)):
            did = int(d_ids[i])
            self._day_to_q[did] = q_mat[i]
            self._day_to_seg[did] = seg_mat[i]
            if af_arr is not None:
                self._day_has_exdiv[did] = bool(
                    np.any(np.isfinite(af_arr[i]) & (np.abs(af_arr[i] - 1.0) > 1e-12))
                )
            if did > self._last_daily_day_id:
                self._last_daily_day_id = did

    def prepare_chunk(
        self,
        panel: FactorPanel,
        *,
        required_window: int,
    ) -> tuple[np.ndarray, bool, bool]:
        """Update daily adjustment state for ``panel``.

        Returns ``(bar_day_ids, active, chunk_has_exdiv)``.
        """
        if required_window > self.window_bars:
            self.window_bars = int(required_window)

        if panel.trading_day_ids is not None and len(panel.trading_day_ids) == panel.n_times:
            bar_day_ids = np.asarray(panel.trading_day_ids, dtype=np.int64)
        else:
            bar_day_ids, _ = build_trading_day_ids(timestamps=panel.timestamps, dates=panel.dates)

        if not self.enabled or panel.n_times == 0 or panel.n_symbols == 0:
            return bar_day_ids, False, False

        has_adj_field = any(
            (k in _PRICE_ADJ_FIELDS or k in _VOLUME_ADJ_FIELDS) for k in panel.fields
        )
        if not has_adj_field:
            return bar_day_ids, False, False

        # Symbol axis change across chunks: clear history buffer & daily state if incompatible
        syms = tuple(panel.symbols)
        if self._symbols and self._symbols != syms:
            self._clear_history()
            self._day_to_q.clear()
            self._day_to_seg.clear()
            self._day_has_exdiv.clear()
            self._adj_state = None
            self._last_daily_day_id = -1
            self._current_day_id = None
            self._current_q = None
            self._current_seg = None
        self._symbols = syms

        # Feed new daily rows into C++20 compute_adjustment
        aux = panel.daily_aux
        d_ids: np.ndarray | None = None
        d_close: np.ndarray | None = None
        d_prev: np.ndarray | None = None
        d_vol: np.ndarray | None = None
        d_amt: np.ndarray | None = None

        if aux is not None and len(aux.trading_day_ids) > 0:
            d_ids = np.asarray(aux.trading_day_ids, dtype=np.int64)
            d_close = np.asarray(aux.close, dtype=np.float64)
            d_prev = np.asarray(aux.prev_close, dtype=np.float64)
            d_vol = np.asarray(aux.volume, dtype=np.float64) if aux.volume is not None else None
            d_amt = np.asarray(aux.amount, dtype=np.float64) if aux.amount is not None else None
        elif panel.frequency == "1d" and "close" in panel.fields and "prev_close" in panel.fields:
            d_ids = bar_day_ids
            d_close = np.asarray(panel.fields["close"], dtype=np.float64)
            d_prev = np.asarray(panel.fields["prev_close"], dtype=np.float64)
            d_vol = panel.fields.get("volume")
            d_amt = panel.fields.get("amount")
            if d_amt is None:
                d_amt = panel.fields.get("turnover")

        if d_ids is not None and d_close is not None and d_prev is not None:
            mask = d_ids > self._last_daily_day_id
            if np.any(mask):
                new_ids = np.ascontiguousarray(d_ids[mask], dtype=np.int64)
                new_close = np.ascontiguousarray(d_close[mask], dtype=np.float64)
                new_prev = np.ascontiguousarray(d_prev[mask], dtype=np.float64)
                new_vol = np.ascontiguousarray(d_vol[mask], dtype=np.float64) if d_vol is not None else None
                new_amt = np.ascontiguousarray(d_amt[mask], dtype=np.float64) if d_amt is not None else None
                adj = compute_adjustment(
                    new_ids,
                    new_close,
                    new_prev,
                    volume=new_vol,
                    turnover=new_amt,
                    state=self._adj_state,
                )
                self._adj_state = adj["state"]
                q_mat = np.asarray(adj["q"], dtype=np.float64)
                seg_mat = np.asarray(adj["segment"], dtype=np.int64)
                af_mat = np.asarray(adj.get("factor", adj.get("adjustment_factor")), dtype=np.float64)
                for i in range(len(new_ids)):
                    did = int(new_ids[i])
                    self._day_to_q[did] = q_mat[i]
                    self._day_to_seg[did] = seg_mat[i]
                    self._day_has_exdiv[did] = bool(
                        np.any(np.isfinite(af_mat[i]) & (np.abs(af_mat[i] - 1.0) > 1e-12))
                    )
                self._last_daily_day_id = int(new_ids[-1])

        if not self._day_to_q:
            return bar_day_ids, False, False

        # Determine if any day transition in this chunk triggers an ex-dividend change
        unique_days = np.unique(bar_day_ids)
        chunk_has_exdiv = False
        prev_q = self._current_q
        prev_seg = self._current_seg
        for did_raw in unique_days.tolist():
            did = int(did_raw)
            q_row = self._day_to_q.get(did)
            seg_row = self._day_to_seg.get(did)
            if q_row is None or seg_row is None:
                continue
            if prev_q is not None and prev_seg is not None:
                if self._has_basis_changed(prev_q, prev_seg, q_row, seg_row):
                    chunk_has_exdiv = True
                    break
            prev_q = q_row
            prev_seg = seg_row

        return bar_day_ids, True, chunk_has_exdiv

    @staticmethod
    def _has_basis_changed(
        old_q: np.ndarray,
        old_seg: np.ndarray,
        new_q: np.ndarray,
        new_seg: np.ndarray,
    ) -> bool:
        if np.any(old_seg != new_seg):
            return True
        both_fin = np.isfinite(old_q) & np.isfinite(new_q)
        if not np.any(both_fin):
            return False
        diff = np.abs(new_q[both_fin] - old_q[both_fin])
        scale = np.maximum(1.0, np.abs(old_q[both_fin]))
        return bool(np.any(diff > 1e-12 * scale))

    def check_day_transition(
        self, day_id: int, *, has_prior_bars: bool = False
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        """O(1) within-day skip; on new day returns ``(needs_replay, basis_q, basis_seg)``."""
        if day_id == self._current_day_id:
            return False, None, None
        new_q = self._day_to_q.get(day_id)
        new_seg = self._day_to_seg.get(day_id)
        if new_q is None or new_seg is None:
            self._current_day_id = day_id
            return False, None, None
        old_q = self._current_q
        old_seg = self._current_seg
        needs_replay = (
            old_q is not None
            and old_seg is not None
            and (len(self._hist_ts) > 0 or has_prior_bars)
            and self._has_basis_changed(old_q, old_seg, new_q, new_seg)
        )
        if needs_replay and old_q is not None and old_seg is not None:
            reset_full = (
                (old_seg != new_seg)
                | (old_seg < 0)
                | (new_seg < 0)
                | (~np.isfinite(old_q))
                | (~np.isfinite(new_q))
                | (old_q <= 0.0)
                | (new_q <= 0.0)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(reset_full, 1.0, new_q / old_q)
            scaled_mask = (~reset_full) & (np.abs(ratio - 1.0) > 1e-12)
            changed_cols = np.flatnonzero(reset_full | scaled_mask)
            p_scales = np.where(reset_full[changed_cols], 1.0, ratio[changed_cols]).astype(np.float64, copy=False)
            with np.errstate(divide="ignore", invalid="ignore"):
                v_scales = np.where(reset_full[changed_cols], 1.0, 1.0 / ratio[changed_cols]).astype(np.float64, copy=False)
            reset_sub = reset_full[changed_cols]
            self._last_transition = (changed_cols, p_scales, v_scales, reset_sub, reset_full, old_q, new_q)
        else:
            self._last_transition = None
        self._current_day_id = day_id
        self._current_q = new_q
        self._current_seg = new_seg
        return needs_replay, new_q, new_seg

    def record_bar(
        self,
        ts: np.datetime64,
        date_str: str,
        ts_ns: int,
        day_id: int,
        row_fields: dict[str, np.ndarray],
        valid_row: np.ndarray | None = None,
    ) -> None:
        q_row = self._day_to_q.get(day_id)
        seg_row = self._day_to_seg.get(day_id)
        if q_row is None or seg_row is None:
            return
        if not self._hist_fields:
            self._hist_fields = {k: [] for k in row_fields}
        self._hist_ts.append(ts)
        self._hist_dates.append(date_str)
        self._hist_ns.append(ts_ns)
        self._hist_q.append(q_row)
        self._hist_seg.append(seg_row)
        if valid_row is not None:
            self._hist_valid.append(np.asarray(valid_row, dtype=bool))
        else:
            self._hist_valid.append(np.ones(len(q_row), dtype=bool))
        self.total_bars_seen += 1
        for k, arr in row_fields.items():
            if k not in self._hist_fields:
                # Backfill with NaN if a new field appeared mid-stream
                self._hist_fields[k] = [
                    np.full_like(arr, np.nan) for _ in range(len(self._hist_ts) - 1)
                ]
            self._hist_fields[k].append(arr)
        # Trim ring buffer to window_bars
        overflow = len(self._hist_ts) - self.window_bars
        if overflow > 0:
            del self._hist_ts[:overflow]
            del self._hist_dates[:overflow]
            del self._hist_ns[:overflow]
            del self._hist_q[:overflow]
            del self._hist_seg[:overflow]
            del self._hist_valid[:overflow]
            for lst in self._hist_fields.values():
                del lst[:overflow]
            # Prune expired day adjustment vectors so long-term streaming memory stays O(window_bars * N)
            if self._hist_dates and len(self._day_to_q) > 256:
                oldest_str = self._hist_dates[0].replace("-", "")[:8]
                if oldest_str.isdigit():
                    min_keep_day = int(oldest_str)
                    cur_day = self._current_day_id
                    stale = [d for d in self._day_to_q if d < min_keep_day and d != cur_day]
                    for d in stale:
                        self._day_to_q.pop(d, None)
                        self._day_to_seg.pop(d, None)
                        self._day_has_exdiv.pop(d, None)

    def build_adjusted_history(
        self,
        basis_q: np.ndarray,
        basis_seg: np.ndarray,
    ) -> tuple[np.ndarray, list[str], np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Adjust the compact (W, N) raw history buffer to ``(basis_q, basis_seg)`` in C++20."""
        self.exdiv_replay_count += 1
        hist_q = np.ascontiguousarray(np.vstack(self._hist_q), dtype=np.float64)
        hist_seg = np.ascontiguousarray(np.vstack(self._hist_seg), dtype=np.int64)
        adj_fields: dict[str, np.ndarray] = {}
        for k, rows in self._hist_fields.items():
            mat = np.ascontiguousarray(np.vstack(rows), dtype=np.float64)
            if k in _PRICE_ADJ_FIELDS:
                adj_fields[k] = adjust_window(mat, hist_q, basis_q, hist_seg, basis_seg, inverse=False)
            elif k in _VOLUME_ADJ_FIELDS:
                adj_fields[k] = adjust_window(mat, hist_q, basis_q, hist_seg, basis_seg, inverse=True)
            else:
                adj_fields[k] = mat
        ts_arr = np.asarray(self._hist_ts, dtype="datetime64[ns]")
        ns_arr = np.asarray(self._hist_ns, dtype=np.int64)
        valid_mat = np.ascontiguousarray(np.vstack(self._hist_valid), dtype=bool)
        return ts_arr, list(self._hist_dates), ns_arr, adj_fields, valid_mat

    def _clear_history(self) -> None:
        self._hist_ts.clear()
        self._hist_dates.clear()
        self._hist_ns.clear()
        self._hist_fields.clear()
        self._hist_q.clear()
        self._hist_seg.clear()
        self._hist_valid.clear()

class FactorComputeEngine:
    """Unified streaming & single-pass factor computation engine.

    Preserves across streaming chunks:
    - Each consolidator's incomplete trailing window (``PanelCarryState``)
    - C++20 ``NativeOperatorContext`` ring buffers / ``BrainTemporal`` / ``BrainCross`` state
    - Dynamic symbol axis mapping via ``indicator._set_symbols(chunk.symbols)``
    - Per-callback ``(scope, call_idx)`` state isolation & independent sample counts
    - Indicator custom attributes, ``is_ready``, ``value``, ``current``, ``previous``
    """

    def __init__(
        self,
        indicator: Any,
        *,
        publication_conflict: PublicationConflictPolicy = "last_wins",
        dynamic_forward_adjust: bool = True,
        precomputed_adjustment: dict[str, Any] | None = None,
    ) -> None:
        if publication_conflict not in ("last_wins", "first_wins", "raise"):
            raise ValueError(
                f"Invalid publication_conflict={publication_conflict!r}; expected 'last_wins', 'first_wins', or 'raise'"
            )
        self.indicator = indicator
        self.publication_conflict: PublicationConflictPolicy = publication_conflict
        self.dynamic_forward_adjust: bool = bool(dynamic_forward_adjust)
        self._precomputed_adjustment: dict[str, Any] | None = precomputed_adjustment
        self._adjuster: _DynamicForwardAdjuster | None = None

    def _required_warmup(self) -> int:
        req = getattr(self.indicator, "_declared_warmup", None)
        if req is not None:
            return max(1, int(req))
        raw_p = getattr(self.indicator, "warm_up_period", None) or getattr(self.indicator, "period", 1)
        try:
            return max(1, int(raw_p))
        except (TypeError, ValueError):
            return 1

    def _invoke_handler(
        self,
        handler: Callable,
        frame_input: FrameInput,
        scope_id: str,
        time_ns: int,
        global_bar_idx: int,
        n_s: int,
        is_primary_scope: bool,
        *,
        track_degrees: bool = False,
    ) -> tuple[bool, np.ndarray | None, bool, bool]:
        """Invoke a single handler with scope-isolated C++20 operator state.

        Returns ``(should_publish, vector_or_none, became_ready_now, is_ready_now)``.
        """
        ind = self.indicator
        if hasattr(ind, "_begin_step"):
            ind._begin_step(scope_id, time_ns=time_ns)
        if track_degrees and hasattr(ind, "_native_ctx"):
            deg_map: dict[int, int] = {}
            refs = []
            for alias, arr in frame_input._fields.items():
                if isinstance(arr, np.ndarray):
                    if alias in _PRICE_ADJ_FIELDS:
                        deg_map[id(arr)] = 1
                    elif alias in _VOLUME_ADJ_FIELDS:
                        deg_map[id(arr)] = -1
                    else:
                        deg_map[id(arr)] = 0
                    refs.append(arr)
            if deg_map:
                ind._native_ctx.register_step_fields(deg_map, refs)
        if hasattr(ind, "_record_scope_sample"):
            scope_samples = ind._record_scope_sample(scope_id)
        else:
            ind._samples = getattr(ind, "_samples", 0) + 1
            scope_samples = ind._samples

        if is_primary_scope:
            ind._samples = scope_samples

        was_ready = bool(getattr(ind, "_ready", False))
        req_warmup = self._required_warmup()
        if is_primary_scope and scope_samples >= req_warmup and not was_ready:
            ind._ready = True

        result = handler(frame_input)
        if result is not None and type(result) is not bool:
            raise TypeError("PythonIndicator handler must return bool or None")

        # Publication semantics:
        # - True  -> indicator is ready AND publishes current value (even if 0, unchanged, or NaN)
        # - False -> skip publication; NEVER reset an already True _ready
        # - None  -> publish iff indicator.is_ready is True AND this is the primary scope (or no consolidators)
        if result is True:
            if not getattr(ind, "_ready", False):
                ind._ready = True
            should_publish = True
        elif result is False:
            should_publish = False
        else:
            should_publish = bool(getattr(ind, "_ready", False)) and is_primary_scope

        is_ready_now = bool(getattr(ind, "_ready", False))
        became_ready_now = (not was_ready) and is_ready_now
        if self._adjuster is not None:
            native_ctx = getattr(ind, "_native_ctx", None)
            if native_ctx is not None:
                req_w = int(getattr(native_ctx, "replay_window_required", 1) or 1)
                if req_w + 8 > self._adjuster.window_bars:
                    self._adjuster.window_bars = min(req_w + 8, 4096)
        if should_publish:
            vec = _extract_indicator_vector(getattr(ind, "value", None), n_s)
            return True, vec, became_ready_now, is_ready_now
        return False, None, became_ready_now, is_ready_now

    def _apply_exdiv_adjustment(
        self,
        consolidators: list[tuple[BaseConsolidator, Callable]],
        primary_indices: set[int],
        panel_meta: FactorPanel,
        basis_q: np.ndarray,
        basis_seg: np.ndarray,
    ) -> None:
        """Apply C++20 in-place column-selective state rescaling when mathematically exact,
        falling back to C++ adjust_window + full state-restored replay for non-linear or
        arbitrary custom Python stateful indicators."""
        assert self._adjuster is not None
        ind = self.indicator
        trans = self._adjuster._last_transition
        native_ctx = getattr(ind, "_native_ctx", None)
        ctx_ok = (native_ctx is not None) and bool(getattr(native_ctx, "can_inplace_rescale", False))
        has_custom = hasattr(ind, "_has_custom_python_state") and ind._has_custom_python_state()
        hook = getattr(ind, "on_forward_adjust", None)
        has_hook = callable(hook)
        cons_ok = True
        if consolidators:
            for cons, _ in consolidators:
                if getattr(cons, "_panel_carry", None) is not None or getattr(cons, "_carry", None) is not None:
                    cons_ok = False
                    break

        if trans is not None and ctx_ok and (not has_custom or has_hook) and cons_ok:
            changed_cols, p_scales, v_scales, reset_sub, reset_full, old_q, new_q = trans
            if len(changed_cols) > 0:
                native_ctx.rescale_columns(changed_cols, p_scales, v_scales, reset_sub)
                if has_hook:
                    n_s = panel_meta.n_symbols
                    p_full = np.ones(n_s, dtype=np.float64)
                    v_full = np.ones(n_s, dtype=np.float64)
                    p_full[changed_cols] = p_scales
                    v_full[changed_cols] = v_scales
                    hook(p_full, v_full, reset_full)
                self._adjuster.exdiv_inplace_count += 1
                self._adjuster.last_recovery_mode = "exact_inplace"
            return

        req_w = int(getattr(native_ctx, "replay_window_required", 1) or 1) if native_ctx is not None else 1
        has_inf = bool(getattr(native_ctx, "has_infinite_history_nonlinear", False)) if native_ctx is not None else False
        ema_p = int(getattr(native_ctx, "max_nonlinear_ema_period", 0) or 0) if native_ctx is not None else 0
        buffered = len(self._adjuster._hist_ts)
        truncated = self._adjuster.total_bars_seen > buffered
        if has_custom or (has_inf and truncated) or (req_w > buffered and truncated):
            self._adjuster.exdiv_approx_replay_count += 1
            self._adjuster.last_recovery_mode = "bounded_window_approx_replay"
            if ema_p > 0:
                alpha = 2.0 / (ema_p + 1.0)
                bound = (1.0 - alpha) ** buffered
                if bound > self._adjuster.max_truncation_error_bound:
                    self._adjuster.max_truncation_error_bound = float(bound)
            else:
                self._adjuster.max_truncation_error_bound = float("nan")
        else:
            self._adjuster.last_recovery_mode = "exact_finite_window_replay"
        self._replay_adjusted_history(consolidators, primary_indices, panel_meta, basis_q, basis_seg)

    def _replay_adjusted_history(
        self,
        consolidators: list[tuple[BaseConsolidator, Callable]],
        primary_indices: set[int],
        panel_meta: FactorPanel,
        basis_q: np.ndarray,
        basis_seg: np.ndarray,
    ) -> None:
        """Silently replay the C++20-adjusted compact history window on an ex-dividend day."""
        assert self._adjuster is not None
        ind = self.indicator
        n_s = panel_meta.n_symbols
        sym_list = list(panel_meta.symbols)
        ts_arr, hist_dates, ns_arr, adj_fields, hist_valid_mask = self._adjuster.build_adjusted_history(basis_q, basis_seg)
        n_h = len(ts_arr)
        if n_h == 0:
            return

        if hasattr(ind, "_reset_runtime"):
            ind._reset_runtime()
        if hasattr(ind, "_set_symbols"):
            ind._set_symbols(panel_meta.symbols)

        if not consolidators:
            pd_ts = pd.to_datetime(ts_arr)
            for h_idx in range(n_h):
                dt = pd_ts[h_idx].to_pydatetime()
                row_fields = {alias: arr[h_idx] for alias, arr in adj_fields.items()}
                frame = FrameInput(time=dt, end_time=dt, symbols=sym_list, _fields=row_fields)
                self._invoke_handler(
                    ind.update, frame, "default", int(ns_arr[h_idx]), h_idx, n_s, True
                )
            return

        hist_panel = FactorPanel(
            timestamps=ts_arr,
            dates=hist_dates,
            symbols=sym_list,
            fields=adj_fields,
            valid_mask=hist_valid_mask,
            signal_mask=np.zeros(n_h, dtype=bool),
            frequency=panel_meta.frequency,
            start_date=hist_dates[0] if hist_dates else panel_meta.start_date,
            end_date=hist_dates[-1] if hist_dates else panel_meta.end_date,
            snapshot_id=panel_meta.snapshot_id,
            datasets_used=panel_meta.datasets_used,
            source_type=panel_meta.source_type,
        )
        events_by_base_idx: dict[int, list[tuple[int, Callable, FrameInput, int]]] = {}
        for cons_idx, (cons, handler) in enumerate(consolidators):
            if hasattr(cons, "reset"):
                cons.reset()
            cons_panel, end_indices = cons.consolidate_panel_chunk(
                hist_panel, is_final_chunk=False, drop_incomplete_tail=True
            )
            if cons_panel.n_times == 0:
                continue
            cons_ts = pd.to_datetime(cons_panel.timestamps)
            cons_ns = cons_panel.timestamps.astype("int64")
            for c_idx, base_t_idx in enumerate(end_indices.tolist()):
                dt = cons_ts[c_idx].to_pydatetime()
                row_fields = {alias: arr[c_idx] for alias, arr in cons_panel.fields.items()}
                frame = FrameInput(time=dt, end_time=dt, symbols=sym_list, _fields=row_fields)
                slot = max(0, int(base_t_idx))
                events_by_base_idx.setdefault(slot, []).append(
                    (cons_idx, handler, frame, int(cons_ns[c_idx]))
                )
        for base_t_idx in sorted(events_by_base_idx.keys()):
            ev_list = sorted(events_by_base_idx[base_t_idx], key=lambda item: item[0])
            for cons_idx, handler, frame, ev_ns in ev_list:
                self._invoke_handler(
                    handler,
                    frame,
                    f"cons:{cons_idx}",
                    ev_ns,
                    base_t_idx,
                    n_s,
                    cons_idx in primary_indices,
                )

    def _run_consolidator_slice(
        self,
        sub_panel: FactorPanel,
        consolidators: list[tuple[BaseConsolidator, Callable]],
        primary_indices: set[int],
        *,
        is_final_chunk: bool,
        slice_offset: int,
        global_offset: int,
        warmup_completed_bar: int,
        values: np.ndarray,
        published_mask: np.ndarray,
        value_valid_mask: np.ndarray,
        ready_mask: np.ndarray,
    ) -> tuple[int, float, float]:
        n_s = sub_panel.n_symbols
        t0 = time.perf_counter()
        events_by_base_idx: dict[int, list[tuple[int, Callable, FrameInput, int]]] = {}
        for cons_idx, (cons, handler) in enumerate(consolidators):
            cons_panel, end_indices = cons.consolidate_panel_chunk(
                sub_panel,
                is_final_chunk=is_final_chunk,
                drop_incomplete_tail=True,
            )
            if cons_panel.n_times == 0:
                continue
            cons_ts = pd.to_datetime(cons_panel.timestamps)
            cons_ns = cons_panel.timestamps.astype("int64")
            sym_list = list(cons_panel.symbols)
            for c_idx, base_t_idx in enumerate(end_indices.tolist()):
                dt = cons_ts[c_idx].to_pydatetime()
                row_fields = {alias: arr[c_idx] for alias, arr in cons_panel.fields.items()}
                frame = FrameInput(time=dt, end_time=dt, symbols=sym_list, _fields=row_fields)
                slot = max(0, int(base_t_idx))
                events_by_base_idx.setdefault(slot, []).append(
                    (cons_idx, handler, frame, int(cons_ns[c_idx]))
                )
        t_cons_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        for local_t_idx in sorted(events_by_base_idx.keys()):
            base_t_idx = slice_offset + local_t_idx
            ev_list = sorted(events_by_base_idx[local_t_idx], key=lambda item: item[0])
            already_published_here = False
            for cons_idx, handler, frame, ev_ns in ev_list:
                pub, vec, became_ready, is_ready = self._invoke_handler(
                    handler,
                    frame,
                    f"cons:{cons_idx}",
                    ev_ns,
                    global_offset + base_t_idx,
                    n_s,
                    cons_idx in primary_indices,
                    track_degrees=bool(self._adjuster is not None and self._adjuster.enabled),
                )
                if became_ready and warmup_completed_bar < 0:
                    warmup_completed_bar = global_offset + base_t_idx
                ready_mask[base_t_idx] = ready_mask[base_t_idx] or is_ready
                if pub and vec is not None:
                    if already_published_here:
                        if self.publication_conflict == "raise":
                            raise ValueError(
                                f"Multiple consolidator callbacks published at timestamp {frame.time.isoformat()}"
                            )
                        if self.publication_conflict == "first_wins":
                            continue
                    values[base_t_idx] = vec
                    published_mask[base_t_idx] = True
                    value_valid_mask[base_t_idx] = np.isfinite(vec)
                    already_published_here = True
        t_comp_s = time.perf_counter() - t1
        return warmup_completed_bar, t_cons_s, t_comp_s

    def _run_chunk(
        self,
        panel: FactorPanel,
        *,
        is_final_chunk: bool,
        global_offset: int,
        warmup_completed_bar: int,
        is_single_pass: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, float]:
        """Process one FactorPanel chunk without resetting indicator or consolidator state."""
        ind = self.indicator
        n_t = panel.n_times
        n_s = panel.n_symbols
        values = np.full((n_t, n_s), np.nan, dtype=np.float64)
        published_mask = np.zeros(n_t, dtype=bool)
        value_valid_mask = np.zeros((n_t, n_s), dtype=bool)
        ready_mask = np.zeros(n_t, dtype=bool)

        if n_t == 0:
            return values, published_mask, value_valid_mask, ready_mask, warmup_completed_bar, 0.0, 0.0

        # Dynamically align C++20 native operator symbol axis (preserves history across chunks!)
        if hasattr(ind, "_set_symbols"):
            ind._set_symbols(panel.symbols)

        consolidators: list[tuple[BaseConsolidator, Callable]] = list(
            getattr(ind, "_registered_consolidators", [])
        )

        # Prepare C++20 dynamic forward adjustment (zero overhead when inactive or no ex-div)
        req_window = max(
            compute_warmup_bars(ind, consolidators, base_frequency=panel.frequency),
            64 if panel.frequency == "1d" else 256,
        )
        if self._adjuster is None:
            self._adjuster = _DynamicForwardAdjuster(
                enabled=self.dynamic_forward_adjust,
                window_bars=req_window,
                precomputed_adjustment=self._precomputed_adjustment,
            )
        bar_day_ids, adj_active, chunk_has_exdiv = self._adjuster.prepare_chunk(
            panel, required_window=req_window
        )
        # In single-pass mode with zero ex-dividend events in the entire panel, skip ring buffering
        track_history = adj_active and (chunk_has_exdiv or not is_single_pass)

        t_cons_s = 0.0
        t_comp_s = 0.0

        if not consolidators:
            t0 = time.perf_counter()
            pd_ts = pd.to_datetime(panel.timestamps)
            ts_ns = panel.timestamps.astype("int64")
            sym_list = list(panel.symbols)
            native_ctx = getattr(ind, "_native_ctx", None)
            cached_mw = int(native_ctx.max_window) if native_ctx is not None else 1
            for t_idx in range(n_t):
                day_id = int(bar_day_ids[t_idx])
                if adj_active:
                    if native_ctx is not None:
                        cur_mw = int(native_ctx.max_window)
                        if cur_mw > cached_mw:
                            cached_mw = cur_mw
                            if cur_mw > self._adjuster.window_bars:
                                self._adjuster.window_bars = cur_mw
                    needs_replay, basis_q, basis_seg = self._adjuster.check_day_transition(
                        day_id, has_prior_bars=(t_idx > 0 or global_offset > 0)
                    )
                    if needs_replay and basis_q is not None and basis_seg is not None:
                        self._apply_exdiv_adjustment(
                            consolidators, set(), panel, basis_q, basis_seg
                        )

                dt = pd_ts[t_idx].to_pydatetime()
                row_fields = {alias: arr[t_idx] for alias, arr in panel.fields.items()}
                frame = FrameInput(time=dt, end_time=dt, symbols=sym_list, _fields=row_fields)
                pub, vec, became_ready, is_ready = self._invoke_handler(
                    ind.update,
                    frame,
                    "default",
                    int(ts_ns[t_idx]),
                    global_offset + t_idx,
                    n_s,
                    True,
                    track_degrees=adj_active,
                )
                if became_ready and warmup_completed_bar < 0:
                    warmup_completed_bar = global_offset + t_idx
                ready_mask[t_idx] = is_ready
                if pub and vec is not None:
                    values[t_idx] = vec
                    published_mask[t_idx] = True
                    value_valid_mask[t_idx] = np.isfinite(vec)
                if track_history:
                    self._adjuster.record_bar(
                        panel.timestamps[t_idx],
                        panel.dates[t_idx],
                        int(ts_ns[t_idx]),
                        day_id,
                        row_fields,
                        valid_row=panel.valid_mask[t_idx],
                    )
            t_comp_s = time.perf_counter() - t0
            return values, published_mask, value_valid_mask, ready_mask, warmup_completed_bar, t_cons_s, t_comp_s

        # Determine which consolidators are primary (single consolidator or handler == ind.update)
        primary_indices = {
            idx for idx, (_, h) in enumerate(consolidators)
            if len(consolidators) == 1 or h == ind.update
        }
        if not primary_indices:
            primary_indices = {len(consolidators) - 1}

        if not (adj_active and chunk_has_exdiv):
            # Fast path: no ex-dividend day in this chunk -> single-shot consolidation
            warmup_completed_bar, t_cons_s, t_comp_s = self._run_consolidator_slice(
                panel,
                consolidators,
                primary_indices,
                is_final_chunk=is_final_chunk,
                slice_offset=0,
                global_offset=global_offset,
                warmup_completed_bar=warmup_completed_bar,
                values=values,
                published_mask=published_mask,
                value_valid_mask=value_valid_mask,
                ready_mask=ready_mask,
            )
            if track_history:
                ts_ns = panel.timestamps.astype("int64")
                start_rec = max(0, n_t - self._adjuster.window_bars)
                for t_idx in range(start_rec, n_t):
                    day_id = int(bar_day_ids[t_idx])
                    self._adjuster.check_day_transition(day_id)
                    row_fields = {alias: arr[t_idx] for alias, arr in panel.fields.items()}
                    self._adjuster.record_bar(
                        panel.timestamps[t_idx],
                        panel.dates[t_idx],
                        int(ts_ns[t_idx]),
                        day_id,
                        row_fields,
                        valid_row=panel.valid_mask[t_idx],
                    )
        else:
            # Segment chunk at ex-dividend trading-day boundaries; zero per-minute checks
            ts_ns = panel.timestamps.astype("int64")
            seg_starts = [0]
            # Find indices where trading_day_id changes
            day_change_idxs = np.flatnonzero(bar_day_ids[1:] != bar_day_ids[:-1]) + 1
            for idx in day_change_idxs.tolist():
                seg_starts.append(int(idx))
            seg_starts.append(n_t)

            # Group contiguous non-exdiv days into larger segments
            run_start = 0
            for s_pos in range(len(seg_starts) - 1):
                day_bar_start = seg_starts[s_pos]
                day_bar_end = seg_starts[s_pos + 1]
                day_id = int(bar_day_ids[day_bar_start])
                needs_replay, basis_q, basis_seg = self._adjuster.check_day_transition(day_id, has_prior_bars=(day_bar_start > run_start))
                if needs_replay and basis_q is not None and basis_seg is not None:
                    # Flush preceding non-exdiv segment [run_start, day_bar_start)
                    if day_bar_start > run_start:
                        sub_p = FactorPanel(
                            timestamps=panel.timestamps[run_start:day_bar_start],
                            dates=panel.dates[run_start:day_bar_start],
                            symbols=panel.symbols,
                            fields={k: v[run_start:day_bar_start] for k, v in panel.fields.items()},
                            valid_mask=panel.valid_mask[run_start:day_bar_start],
                            signal_mask=panel.signal_mask[run_start:day_bar_start],
                            frequency=panel.frequency,
                            start_date=panel.start_date,
                            end_date=panel.end_date,
                            snapshot_id=panel.snapshot_id,
                            datasets_used=panel.datasets_used,
                            source_type=panel.source_type,
                        )
                        warmup_completed_bar, c_s, k_s = self._run_consolidator_slice(
                            sub_p,
                            consolidators,
                            primary_indices,
                            is_final_chunk=False,
                            slice_offset=run_start,
                            global_offset=global_offset,
                            warmup_completed_bar=warmup_completed_bar,
                            values=values,
                            published_mask=published_mask,
                            value_valid_mask=value_valid_mask,
                            ready_mask=ready_mask,
                        )
                        t_cons_s += c_s
                        t_comp_s += k_s
                        for t_idx in range(run_start, day_bar_start):
                            row_fields = {alias: arr[t_idx] for alias, arr in panel.fields.items()}
                            self._adjuster.record_bar(
                                panel.timestamps[t_idx],
                                panel.dates[t_idx],
                                int(ts_ns[t_idx]),
                                int(bar_day_ids[t_idx]),
                                row_fields,
                                valid_row=panel.valid_mask[t_idx],
                            )
                    # Apply C++20 in-place rescaling (or fallback replay) before the ex-dividend day
                    self._apply_exdiv_adjustment(
                        consolidators, primary_indices, panel, basis_q, basis_seg
                    )
                    run_start = day_bar_start

                # Always record bars of the last day if next day might be ex-div
                if s_pos == len(seg_starts) - 2:
                    sub_p = FactorPanel(
                        timestamps=panel.timestamps[run_start:n_t],
                        dates=panel.dates[run_start:n_t],
                        symbols=panel.symbols,
                        fields={k: v[run_start:n_t] for k, v in panel.fields.items()},
                        valid_mask=panel.valid_mask[run_start:n_t],
                        signal_mask=panel.signal_mask[run_start:n_t],
                        frequency=panel.frequency,
                        start_date=panel.start_date,
                        end_date=panel.end_date,
                        snapshot_id=panel.snapshot_id,
                        datasets_used=panel.datasets_used,
                        source_type=panel.source_type,
                    )
                    warmup_completed_bar, c_s, k_s = self._run_consolidator_slice(
                        sub_p,
                        consolidators,
                        primary_indices,
                        is_final_chunk=is_final_chunk,
                        slice_offset=run_start,
                        global_offset=global_offset,
                        warmup_completed_bar=warmup_completed_bar,
                        values=values,
                        published_mask=published_mask,
                        value_valid_mask=value_valid_mask,
                        ready_mask=ready_mask,
                    )
                    t_cons_s += c_s
                    t_comp_s += k_s
                    if track_history:
                        start_rec = max(run_start, n_t - self._adjuster.window_bars)
                        for t_idx in range(start_rec, n_t):
                            row_fields = {alias: arr[t_idx] for alias, arr in panel.fields.items()}
                            self._adjuster.record_bar(
                                panel.timestamps[t_idx],
                                panel.dates[t_idx],
                                int(ts_ns[t_idx]),
                                int(bar_day_ids[t_idx]),
                                row_fields,
                                valid_row=panel.valid_mask[t_idx],
                            )

        # Propagate sticky ready_mask across non-event bars once ready
        if warmup_completed_bar >= 0:
            local_ready_start = max(0, warmup_completed_bar - global_offset)
            if local_ready_start < n_t:
                ready_mask[local_ready_start:] = True

        return values, published_mask, value_valid_mask, ready_mask, warmup_completed_bar, t_cons_s, t_comp_s

    def execute_panel(self, panel: FactorPanel, *, keep_warmup_rows: bool = True) -> FactorResult:
        """Execute indicator on a single in-memory FactorPanel."""
        return self.execute_chunks(
            [panel],
            start_date=panel.start_date,
            end_date=panel.end_date,
            keep_warmup_rows=keep_warmup_rows,
        )

    def execute_chunks(
        self,
        chunks: Iterable[FactorPanel],
        *,
        start_date: str = "",
        end_date: str = "",
        keep_warmup_rows: bool = True,
        output_parquet_path: str | Path | None = None,
        collect_in_memory: bool = True,
        parquet_compression: str = "snappy",
        parquet_published_only: bool = True,
        on_chunk_output: Callable[[FactorPanel, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
    ) -> FactorResult:
        """Execute streaming chunked factor computation with full cross-chunk carryover.

        When ``output_parquet_path`` is provided, each chunk's output rows are
        streamed directly to disk via ``pyarrow.parquet.ParquetWriter``.
        Setting ``collect_in_memory=False`` avoids accumulating historical
        matrices and masks in RAM, keeping peak memory O(chunk_size * N_symbols).
        """
        t_total_start = time.perf_counter()
        ind = self.indicator
        if hasattr(ind, "_snapshot_user_state"):
            ind._snapshot_user_state()
        if hasattr(ind, "_reset_runtime"):
            ind._reset_runtime()
        self._adjuster = None

        parquet_schema = None
        writer = None
        final_parquet_path: Path | None = None
        tmp_parquet_path: Path | None = None
        written_rows = 0

        if output_parquet_path is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            final_parquet_path = Path(output_parquet_path)
            final_parquet_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_parquet_path = final_parquet_path.with_suffix(final_parquet_path.suffix + ".tmp")
            parquet_schema = pa.schema([
                ("timestamp", pa.timestamp("ns")),
                ("symbol", pa.string()),
                ("value", pa.float64()),
                ("is_valid", pa.bool_()),
                ("is_published", pa.bool_()),
                ("is_ready", pa.bool_()),
                ("in_signal_window", pa.bool_()),
            ])
            writer = pq.ParquetWriter(
                str(tmp_parquet_path),
                parquet_schema,
                compression=parquet_compression,
            )

        def _write_chunk_parquet(
            chunk_panel: FactorPanel,
            keep_mask: np.ndarray,
            vals: np.ndarray,
            pub_m: np.ndarray,
            valid_m: np.ndarray,
            ready_m: np.ndarray,
        ) -> int:
            if writer is None:
                return 0
            import pyarrow as pa

            row_mask = (keep_mask & pub_m) if parquet_published_only else keep_mask
            if not row_mask.any():
                return 0
            sel_ts = chunk_panel.timestamps[row_mask].astype("datetime64[ns]", copy=False)
            sel_vals = vals[row_mask]
            sel_valid = valid_m[row_mask]
            sel_pub = pub_m[row_mask]
            sel_ready = ready_m[row_mask]
            sel_sig = chunk_panel.signal_mask[row_mask]
            n_t_sel, n_s_sel = sel_vals.shape
            if n_t_sel == 0 or n_s_sel == 0:
                return 0
            ts_rep = np.repeat(sel_ts, n_s_sel)
            sym_arr = np.asarray(chunk_panel.symbols, dtype=object)
            sym_rep = np.tile(sym_arr, n_t_sel)
            table = pa.table(
                {
                    "timestamp": pa.array(ts_rep, type=pa.timestamp("ns")),
                    "symbol": pa.array(sym_rep, type=pa.string()),
                    "value": pa.array(sel_vals.reshape(-1), type=pa.float64()),
                    "is_valid": pa.array(sel_valid.reshape(-1), type=pa.bool_()),
                    "is_published": pa.array(np.repeat(sel_pub, n_s_sel), type=pa.bool_()),
                    "is_ready": pa.array(np.repeat(sel_ready, n_s_sel), type=pa.bool_()),
                    "in_signal_window": pa.array(np.repeat(sel_sig, n_s_sel), type=pa.bool_()),
                },
                schema=parquet_schema,
            )
            writer.write_table(table)
            return int(n_t_sel * n_s_sel)

        def _close_writer(success: bool) -> None:
            nonlocal writer
            if writer is not None:
                try:
                    writer.close()
                finally:
                    writer = None
            if tmp_parquet_path is not None and final_parquet_path is not None:
                if success and tmp_parquet_path.exists():
                    tmp_parquet_path.replace(final_parquet_path)
                elif not success and tmp_parquet_path.exists():
                    tmp_parquet_path.unlink(missing_ok=True)

        # Peek one chunk ahead so we know `is_final_chunk` without materializing all chunks
        it = iter(chunks)
        try:
            current = next(it)
        except StopIteration:
            _close_writer(success=True)
            return FactorResult(
                timestamps=np.array([], dtype="datetime64[ns]"),
                dates=[],
                symbols=(),
                values=np.empty((0, 0), dtype=np.float64),
                published_mask=np.zeros(0, dtype=bool),
                value_valid_mask=np.zeros((0, 0), dtype=bool),
                ready_mask=np.zeros(0, dtype=bool),
                signal_mask=np.zeros(0, dtype=bool),
                warmup_completed_bar=-1,
                publication_count=0,
                frequency="1d",
                start_date=start_date,
                end_date=end_date,
                consolidator_count=len(getattr(ind, "_registered_consolidators", [])),
                chunk_count=0,
                publication_conflict_policy=self.publication_conflict,
                native_stats=dict(getattr(ind, "native_stats", {})),
                timings={"consolidate_s": 0.0, "compute_s": 0.0, "output_s": 0.0, "total_s": 0.0},
                output_parquet_path=str(final_parquet_path) if final_parquet_path is not None else None,
                written_rows=0,
            )

        out_ts_parts: list[np.ndarray] = []
        out_dates: list[str] = []
        out_vals_parts: list[np.ndarray] = []
        out_pub_parts: list[np.ndarray] = []
        out_valid_parts: list[np.ndarray] = []
        out_ready_parts: list[np.ndarray] = []
        out_sig_parts: list[np.ndarray] = []
        chunk_symbol_lists: list[tuple[str, ...]] = []
        union_symbols_list: list[str] = []
        union_symbols_set: set[str] = set()

        global_offset = 0
        warmup_completed_bar = -1
        total_cons_s = 0.0
        total_comp_s = 0.0
        total_out_s = 0.0
        chunk_count = 0
        pub_in_signal_count = 0
        frequency = current.frequency
        first_start = start_date or current.start_date
        last_end = end_date or current.end_date

        try:
            while True:
                try:
                    nxt = next(it)
                    is_final = False
                except StopIteration:
                    nxt = None
                    is_final = True

                chunk_count += 1
                last_end = end_date or current.end_date
                for sym in current.symbols:
                    if sym not in union_symbols_set:
                        union_symbols_set.add(sym)
                        union_symbols_list.append(sym)

                vals, pub_m, valid_m, ready_m, warmup_completed_bar, c_s, k_s = self._run_chunk(
                    current,
                    is_final_chunk=is_final,
                    global_offset=global_offset,
                    warmup_completed_bar=warmup_completed_bar,
                    is_single_pass=(chunk_count == 1 and is_final),
                )
                total_cons_s += c_s
                total_comp_s += k_s

                if keep_warmup_rows:
                    keep_mask = np.ones(current.n_times, dtype=bool)
                else:
                    keep_mask = current.signal_mask

                pub_in_signal_count += int((pub_m & current.signal_mask).sum())

                t_chunk_out = time.perf_counter()
                if on_chunk_output is not None and keep_mask.any():
                    on_chunk_output(current, vals[keep_mask], pub_m[keep_mask], valid_m[keep_mask], ready_m[keep_mask])
                if writer is not None and keep_mask.any():
                    written_rows += _write_chunk_parquet(current, keep_mask, vals, pub_m, valid_m, ready_m)
                total_out_s += time.perf_counter() - t_chunk_out

                if collect_in_memory and keep_mask.any():
                    out_ts_parts.append(current.timestamps[keep_mask])
                    out_dates.extend(d for d, km in zip(current.dates, keep_mask) if km)
                    out_vals_parts.append(vals[keep_mask])
                    out_pub_parts.append(pub_m[keep_mask])
                    out_valid_parts.append(valid_m[keep_mask])
                    out_ready_parts.append(ready_m[keep_mask])
                    out_sig_parts.append(current.signal_mask[keep_mask])
                    chunk_symbol_lists.append(current.symbols)

                global_offset += current.n_times
                # Release chunk buffers immediately so streaming memory stays bounded
                del vals, pub_m, valid_m, ready_m
                if nxt is None:
                    break
                current = nxt
        except Exception:
            _close_writer(success=False)
            raise

        t_out_start = time.perf_counter()
        _close_writer(success=True)
        final_symbols = tuple(union_symbols_list)
        n_s_total = len(final_symbols)

        if (not collect_in_memory) or (not out_ts_parts):
            all_ts = np.array([], dtype="datetime64[ns]")
            all_vals = np.empty((0, n_s_total), dtype=np.float64)
            all_pub = np.zeros(0, dtype=bool)
            all_valid = np.zeros((0, n_s_total), dtype=bool)
            all_ready = np.zeros(0, dtype=bool)
            all_sig = np.zeros(0, dtype=bool)
        else:
            all_ts = np.concatenate(out_ts_parts)
            all_pub = np.concatenate(out_pub_parts)
            all_ready = np.concatenate(out_ready_parts)
            all_sig = np.concatenate(out_sig_parts)

            same_axis = all(syms == final_symbols for syms in chunk_symbol_lists)
            if same_axis:
                all_vals = np.concatenate(out_vals_parts, axis=0)
                all_valid = np.concatenate(out_valid_parts, axis=0)
            else:
                sym_to_col = {s: i for i, s in enumerate(final_symbols)}
                n_t_total = len(all_ts)
                all_vals = np.full((n_t_total, n_s_total), np.nan, dtype=np.float64)
                all_valid = np.zeros((n_t_total, n_s_total), dtype=bool)
                row_cursor = 0
                for vals_p, valid_p, syms_p in zip(out_vals_parts, out_valid_parts, chunk_symbol_lists):
                    rows = vals_p.shape[0]
                    col_idx = [sym_to_col[s] for s in syms_p]
                    all_vals[row_cursor : row_cursor + rows, col_idx] = vals_p
                    all_valid[row_cursor : row_cursor + rows, col_idx] = valid_p
                    row_cursor += rows

        total_out_s += time.perf_counter() - t_out_start
        t_total_s = time.perf_counter() - t_total_start

        return FactorResult(
            timestamps=all_ts,
            dates=out_dates,
            symbols=final_symbols,
            values=all_vals,
            published_mask=all_pub,
            value_valid_mask=all_valid,
            ready_mask=all_ready,
            signal_mask=all_sig,
            warmup_completed_bar=warmup_completed_bar,
            publication_count=pub_in_signal_count,
            frequency=frequency,
            start_date=first_start,
            end_date=last_end,
            consolidator_count=len(getattr(ind, "_registered_consolidators", [])),
            chunk_count=chunk_count,
            publication_conflict_policy=self.publication_conflict,
            native_stats=dict(getattr(ind, "native_stats", {})),
            timings={
                "consolidate_s": total_cons_s,
                "compute_s": total_comp_s,
                "output_s": total_out_s,
                "total_s": t_total_s,
            },
            output_parquet_path=str(final_parquet_path) if final_parquet_path is not None else None,
            written_rows=written_rows,
        )


def compute_factor_on_panel(
    indicator: Any,
    panel: FactorPanel,
    *,
    keep_warmup_rows: bool = True,
    publication_conflict: PublicationConflictPolicy = "last_wins",
    dynamic_forward_adjust: bool = True,
    precomputed_adjustment: dict[str, Any] | None = None,
) -> FactorResult:
    """Compute factor values over a single FactorPanel without any simulation coupling."""
    engine = FactorComputeEngine(
        indicator,
        publication_conflict=publication_conflict,
        dynamic_forward_adjust=dynamic_forward_adjust,
        precomputed_adjustment=precomputed_adjustment,
    )
    return engine.execute_panel(panel, keep_warmup_rows=keep_warmup_rows)


def compute_factor_streaming(
    indicator: Any,
    chunks: Iterable[FactorPanel],
    *,
    start_date: str = "",
    end_date: str = "",
    keep_warmup_rows: bool = True,
    publication_conflict: PublicationConflictPolicy = "last_wins",
    dynamic_forward_adjust: bool = True,
    precomputed_adjustment: dict[str, Any] | None = None,
    output_parquet_path: str | Path | None = None,
    collect_in_memory: bool = True,
    parquet_compression: str = "snappy",
    parquet_published_only: bool = True,
    on_chunk_output: Callable[[FactorPanel, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
) -> FactorResult:
    """Compute factor values over a stream of FactorPanel chunks with full state carryover."""
    engine = FactorComputeEngine(
        indicator,
        publication_conflict=publication_conflict,
        dynamic_forward_adjust=dynamic_forward_adjust,
        precomputed_adjustment=precomputed_adjustment,
    )
    return engine.execute_chunks(
        chunks,
        start_date=start_date,
        end_date=end_date,
        keep_warmup_rows=keep_warmup_rows,
        output_parquet_path=output_parquet_path,
        collect_in_memory=collect_in_memory,
        parquet_compression=parquet_compression,
        parquet_published_only=parquet_published_only,
        on_chunk_output=on_chunk_output,
    )


def resolve_auto_chunk_days(
    start_date: str | None,
    end_date: str | None,
    frequency: str,
    explicit_chunk_days: int | None = None,
    *,
    n_symbols: int | None = None,
    target_chunk_mb: float = 160.0,
) -> int | None:
    """Automatically select a safe streaming chunk size based on frequency, horizon, and universe scale.

    - Respects explicit ``chunk_days > 0`` when provided.
    - Leaves daily/weekly/monthly tasks in single-pass mode unless explicitly chunked.
    - For intraday tasks, estimates per-day panel memory from ``n_symbols`` and bars/day so
      long-term minute tasks stay bounded by ``target_chunk_mb`` regardless of total years.
    """
    if explicit_chunk_days is not None:
        val = int(explicit_chunk_days)
        return val if val > 0 else None
    freq = str(frequency or "1d").strip().lower()
    if freq in ("1d", "d", "daily", "day", "1w", "w", "weekly", "1m_cal", "monthly"):
        return None
    if not start_date or not end_date:
        return None
    try:
        span_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1
    except Exception:
        return None
    if span_days <= 0:
        return None

    bars_per_day_map = {
        "1m": 240, "1min": 240, "minute": 240, "min": 240,
        "2m": 120, "3m": 80,
        "5m": 48, "5min": 48,
        "10m": 24, "15m": 16, "15min": 16,
        "30m": 8, "30min": 8,
        "60m": 4, "1h": 4,
    }
    bars_per_day = bars_per_day_map.get(freq, 60)

    if n_symbols is not None and n_symbols > 0:
        # Estimate ~8 float64 fields per bar * 8 bytes/float64
        bytes_per_trading_day = float(bars_per_day) * float(n_symbols) * 64.0
        est_trading_days = max(1.0, span_days * (242.0 / 365.0))
        total_mb = (bytes_per_trading_day * est_trading_days) / (1024.0 * 1024.0)
        if total_mb <= target_chunk_mb * 1.25:
            return None
        target_bytes = max(32.0, float(target_chunk_mb)) * 1024.0 * 1024.0
        trading_days_per_chunk = max(3.0, target_bytes / max(1.0, bytes_per_trading_day))
        cal_days = int(round(trading_days_per_chunk * (365.0 / 242.0)))
        return max(5, min(90, cal_days))

    if freq in ("1m", "1min", "minute", "min"):
        return 20 if span_days > 35 else None
    if freq in ("2m", "3m", "5m", "5min", "10m", "15m", "15min", "30m", "30min", "60m", "1h"):
        return 60 if span_days > 120 else None
    return 30 if span_days > 60 else None


def compute_factor(
    indicator_or_cls: Any,
    settings: dict[str, Any],
    data: dict[str, Any],
    *,
    factor_params: dict[str, Any] | None = None,
    catalog: DataCatalog | None = None,
    panel: FactorPanel | None = None,
    chunk_days: int | None = None,
    keep_warmup_rows: bool = True,
    publication_conflict: PublicationConflictPolicy = "last_wins",
    output_parquet_path: str | Path | None = None,
    collect_in_memory: bool = True,
    parquet_compression: str = "snappy",
    parquet_published_only: bool = True,
) -> FactorResult:
    """High-level decoupled entry point to compute a factor from DataCatalog/Parquet/Panel.

    Automatically computes exact warmup bars using ``compute_warmup_bars`` and
    switches to streaming chunked execution when ``chunk_days`` is provided.
    """
    indicator = (
        indicator_or_cls(**dict(factor_params or {}))
        if isinstance(indicator_or_cls, type)
        else indicator_or_cls
    )
    if panel is not None:
        if output_parquet_path is not None or not collect_in_memory:
            return compute_factor_streaming(
                indicator,
                [panel],
                start_date=panel.start_date,
                end_date=panel.end_date,
                keep_warmup_rows=keep_warmup_rows,
                publication_conflict=publication_conflict,
                output_parquet_path=output_parquet_path,
                collect_in_memory=collect_in_memory,
                parquet_compression=parquet_compression,
                parquet_published_only=parquet_published_only,
            )
        return compute_factor_on_panel(indicator, panel, keep_warmup_rows=keep_warmup_rows, publication_conflict=publication_conflict)

    base_freq = str(settings.get("frequency") or data.get("frequency") or "1d")
    market = data.get("market") or settings.get("market") or settings.get("region")
    warmup_bars = compute_warmup_bars(
        indicator,
        base_frequency=base_freq,
        session_profile=market,
    )
    cat = build_catalog_from_config(data, catalog=catalog) if catalog is None else catalog
    union_syms = (
        discover_union_symbols(settings, data, warmup_bars=warmup_bars, future_bars=0, catalog=cat)
        if base_freq.lower() not in ("1d", "d", "daily", "day", "1w", "w", "weekly", "1m_cal", "monthly")
        else None
    )
    eff_chunk_days = resolve_auto_chunk_days(
        str(settings.get("start_date") or data.get("factor_start") or ""),
        str(settings.get("end_date") or data.get("factor_end") or ""),
        base_freq,
        chunk_days,
        n_symbols=len(union_syms) if union_syms else None,
    )
    if eff_chunk_days is not None and eff_chunk_days > 0:
        chunks = iter_factor_panel_chunks(
            settings,
            data,
            chunk_days=int(eff_chunk_days),
            warmup_bars=warmup_bars,
            future_bars=0,
            catalog=cat,
            fixed_symbols=union_syms,
        )
        return compute_factor_streaming(
            indicator,
            chunks,
            start_date=str(settings.get("start_date") or data.get("factor_start") or ""),
            end_date=str(settings.get("end_date") or data.get("factor_end") or ""),
            keep_warmup_rows=keep_warmup_rows,
            publication_conflict=publication_conflict,
            output_parquet_path=output_parquet_path,
            collect_in_memory=collect_in_memory,
            parquet_compression=parquet_compression,
            parquet_published_only=parquet_published_only,
        )

    loaded = load_factor_panel(
        settings,
        data,
        warmup_bars=warmup_bars,
        future_bars=0,
        catalog=catalog,
    )
    if output_parquet_path is not None or not collect_in_memory:
        return compute_factor_streaming(
            indicator,
            [loaded],
            start_date=loaded.start_date,
            end_date=loaded.end_date,
            keep_warmup_rows=keep_warmup_rows,
            publication_conflict=publication_conflict,
            output_parquet_path=output_parquet_path,
            collect_in_memory=collect_in_memory,
            parquet_compression=parquet_compression,
            parquet_published_only=parquet_published_only,
        )
    return compute_factor_on_panel(indicator, loaded, keep_warmup_rows=keep_warmup_rows, publication_conflict=publication_conflict)


__all__ = [
    "FactorComputeEngine",
    "FactorResult",
    "FrameInput",
    "PublicationConflictPolicy",
    "compute_factor",
    "compute_factor_on_panel",
    "compute_factor_streaming",
    "compute_warmup_bars",
    "resolve_auto_chunk_days",
]
