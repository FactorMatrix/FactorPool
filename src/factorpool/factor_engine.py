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

from .consolidators import BaseConsolidator
from .data.calendar import MarketSessionProfile, get_market_session_profile
from .data.catalog import DataCatalog
from .data.factor_bridge import FactorPanel, iter_factor_panel_chunks, load_factor_panel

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
    ) -> None:
        if publication_conflict not in ("last_wins", "first_wins", "raise"):
            raise ValueError(
                f"Invalid publication_conflict={publication_conflict!r}; expected 'last_wins', 'first_wins', or 'raise'"
            )
        self.indicator = indicator
        self.publication_conflict: PublicationConflictPolicy = publication_conflict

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
    ) -> tuple[bool, np.ndarray | None, bool, bool]:
        """Invoke a single handler with scope-isolated C++20 operator state.

        Returns ``(should_publish, vector_or_none, became_ready_now, is_ready_now)``.
        """
        ind = self.indicator
        if hasattr(ind, "_begin_step"):
            ind._begin_step(scope_id, time_ns=time_ns)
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
        if should_publish:
            vec = _extract_indicator_vector(getattr(ind, "value", None), n_s)
            return True, vec, became_ready_now, is_ready_now
        return False, None, became_ready_now, is_ready_now

    def _run_chunk(
        self,
        panel: FactorPanel,
        *,
        is_final_chunk: bool,
        global_offset: int,
        warmup_completed_bar: int,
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

        t_cons_s = 0.0
        t_comp_s = 0.0

        if not consolidators:
            t0 = time.perf_counter()
            pd_ts = pd.to_datetime(panel.timestamps)
            ts_ns = panel.timestamps.astype("int64")
            sym_list = list(panel.symbols)
            for t_idx in range(n_t):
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
                )
                if became_ready and warmup_completed_bar < 0:
                    warmup_completed_bar = global_offset + t_idx
                ready_mask[t_idx] = is_ready
                if pub and vec is not None:
                    values[t_idx] = vec
                    published_mask[t_idx] = True
                    value_valid_mask[t_idx] = np.isfinite(vec)
            t_comp_s = time.perf_counter() - t0
            return values, published_mask, value_valid_mask, ready_mask, warmup_completed_bar, t_cons_s, t_comp_s

        # Multi-consolidator (including single consolidator) streaming schedule
        t0 = time.perf_counter()
        events_by_base_idx: dict[int, list[tuple[int, Callable, FrameInput, int]]] = {}
        for cons_idx, (cons, handler) in enumerate(consolidators):
            cons_panel, end_indices = cons.consolidate_panel_chunk(
                panel,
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
                # Clamp negative index (window finalized purely from carry before chunk bar 0) to 0
                slot = max(0, int(base_t_idx))
                events_by_base_idx.setdefault(slot, []).append(
                    (cons_idx, handler, frame, int(cons_ns[c_idx]))
                )
        t_cons_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        # Determine which consolidators are primary (single consolidator or handler == ind.update)
        primary_indices = {
            idx for idx, (_, h) in enumerate(consolidators)
            if len(consolidators) == 1 or h == ind.update
        }
        if not primary_indices:
            primary_indices = {len(consolidators) - 1}

        for base_t_idx in sorted(events_by_base_idx.keys()):
            # Deterministic order: registration order (cons_idx)
            ev_list = sorted(events_by_base_idx[base_t_idx], key=lambda item: item[0])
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
        if hasattr(ind, "_reset_runtime"):
            ind._reset_runtime()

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
) -> FactorResult:
    """Compute factor values over a single FactorPanel without any simulation coupling."""
    engine = FactorComputeEngine(indicator, publication_conflict=publication_conflict)
    return engine.execute_panel(panel, keep_warmup_rows=keep_warmup_rows)


def compute_factor_streaming(
    indicator: Any,
    chunks: Iterable[FactorPanel],
    *,
    start_date: str = "",
    end_date: str = "",
    keep_warmup_rows: bool = True,
    publication_conflict: PublicationConflictPolicy = "last_wins",
    output_parquet_path: str | Path | None = None,
    collect_in_memory: bool = True,
    parquet_compression: str = "snappy",
    parquet_published_only: bool = True,
    on_chunk_output: Callable[[FactorPanel, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
) -> FactorResult:
    """Compute factor values over a stream of FactorPanel chunks with full state carryover."""
    engine = FactorComputeEngine(indicator, publication_conflict=publication_conflict)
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
    if chunk_days is not None and int(chunk_days) > 0:
        chunks = iter_factor_panel_chunks(
            settings,
            data,
            chunk_days=int(chunk_days),
            warmup_bars=warmup_bars,
            future_bars=0,
            catalog=catalog,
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
]
