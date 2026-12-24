"""Unified multi-frequency Indicator execution and simulation engine for FactorPool.

Implements:
- Direct base-frequency execution (1d, 1m, 5m, ...)
- Single-consolidator, multi-consolidator, and custom consolidator execution
  registered via indicator.register_consolidator(consolidator, handler)
- Strict separation between indicator readiness (is_ready) and publication event
  (update() returning False skips publication without resetting is_ready)
- Unified time semantics:
  * delay in base `frequency` bar units along the trading calendar (0, 1, N;
    delay=0 never captures pre-signal returns; 11:30 + delay=1 -> 13:01)
  * decay counted strictly by valid factor publication events
  * unlimited intraday publications; hold prior portfolio when no new signal
- BRAIN portfolio construction (pasteurization, neutralization, L1 scale, truncation)
- Existing FactorPool evaluation metrics (Sharpe, Fitness, IC, ICIR, Turnover, Drawdown)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from .consolidator import BaseConsolidator
from .data.catalog import DataCatalog
from .data.factor_bridge import FactorPanel, load_factor_panel


@dataclass
class FrameInput:
    """Cross-sectional bar input passed to PythonIndicator.update(input)."""

    time: datetime
    end_time: datetime
    symbols: list[str]
    _fields: dict[str, np.ndarray]

    def __getattr__(self, name: str) -> Any:
        fields = self.__dict__.get("_fields")
        if fields is not None and name in fields:
            return fields[name]
        raise AttributeError(f"FrameInput has no field '{name}' (available: {sorted(fields or {})})")


def _build_portfolio_weights(
    raw_alpha: np.ndarray,
    valid_mask: np.ndarray,
    *,
    pasteurization: str,
    neutralization: str,
    truncation: float,
) -> np.ndarray:
    """Transform a cross-sectional factor vector into L1-normalized portfolio weights."""
    w = np.asarray(raw_alpha, dtype=np.float64).copy()
    if pasteurization == "ON":
        w = np.where(valid_mask, w, np.nan)
    finite = np.isfinite(w)
    if not finite.any():
        return np.zeros_like(w, dtype=np.float64)

    if neutralization == "MARKET":
        mean_val = float(np.mean(w[finite]))
        w[finite] = w[finite] - mean_val

    w = np.where(finite, w, 0.0)
    l1 = float(np.sum(np.abs(w)))
    if l1 <= 0.0:
        return np.zeros_like(w, dtype=np.float64)
    w = w / l1

    cap = float(truncation)
    if cap > 0.0:
        for _ in range(20):
            over = np.abs(w) > cap + 1e-12
            if not over.any():
                break
            w = np.clip(w, -cap, cap)
            if neutralization == "MARKET":
                active = finite & (np.abs(w) > 0)
                if active.any():
                    w[active] -= float(np.mean(w[active]))
            l1_now = float(np.sum(np.abs(w)))
            if l1_now <= 0.0:
                break
            w = w / l1_now
        w = np.clip(w, -cap, cap)
    return w


def _spearman_ic(x: np.ndarray, y: np.ndarray, min_pairs: int = 3) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < min_pairs:
        return float("nan")
    xv = x[mask]
    yv = y[mask]
    rx = pd.Series(xv).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(yv).rank(method="average").to_numpy(dtype=np.float64)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(dx, dy) / denom)


def _infer_warmup_bars(indicator: Any, consolidators: list[tuple[BaseConsolidator, Callable]]) -> int:
    raw_period = getattr(indicator, "warm_up_period", None)
    if raw_period is None or int(raw_period) <= 0:
        raw_period = getattr(indicator, "period", 1)
    try:
        base_warmup = max(1, int(raw_period))
    except (TypeError, ValueError):
        base_warmup = 1

    if not consolidators:
        return base_warmup

    # Scale warmup by largest consolidator multiplier so consolidated bars have enough history
    max_mult = 1
    for cons, _ in consolidators:
        p = cons.period
        if isinstance(p, str):
            tok = p.lower()
            if tok in ("1d", "daily", "day"):
                max_mult = max(max_mult, 240)
            elif tok in ("1w", "weekly", "week"):
                max_mult = max(max_mult, 5)
            elif tok in ("1m_cal", "1mo", "monthly", "month"):
                max_mult = max(max_mult, 22)
        elif hasattr(p, "total_seconds"):
            mins = max(1, int(p.total_seconds() // 60))
            max_mult = max(max_mult, mins)
    return base_warmup * max_mult


def _extract_indicator_vector(value: Any, n_symbols: int) -> np.ndarray:
    if value is None:
        return np.full(n_symbols, np.nan, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_symbols, float(arr), dtype=np.float64)
    if arr.shape == (n_symbols,):
        return arr.copy()
    raise ValueError(f"Indicator.value must be scalar or shape ({n_symbols},), got {arr.shape}")


def execute_indicator_on_panel(
    indicator: Any,
    panel: FactorPanel,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run PythonIndicator (with or without registered Consolidators) over a FactorPanel.

    Returns:
      published_factors: float64 array (T, N) with NaN on bars where no factor was published
      published_mask:    bool array (T,) True on base bars where indicator published a factor
      warmup_completed_bar: first base bar index where indicator became ready (-1 if never)
    """
    n_t = panel.n_times
    n_s = panel.n_symbols
    published_factors = np.full((n_t, n_s), np.nan, dtype=np.float64)
    published_mask = np.zeros(n_t, dtype=bool)
    warmup_completed_bar = -1

    # Reset operator runtime and readiness state
    if hasattr(indicator, "_reset_runtime"):
        indicator._reset_runtime()

    consolidators: list[tuple[BaseConsolidator, Callable]] = list(
        getattr(indicator, "_registered_consolidators", [])
    )

    def _invoke_handler(handler: Callable, frame_input: FrameInput, base_t_idx: int) -> None:
        nonlocal warmup_completed_bar
        if hasattr(indicator, "_begin_step"):
            indicator._begin_step()
        indicator._samples = getattr(indicator, "_samples", 0) + 1

        # Determine sticky readiness based on declared warm_up_period / period
        req_warmup = getattr(indicator, "_declared_warmup", None)
        if req_warmup is None:
            raw_p = getattr(indicator, "warm_up_period", None) or getattr(indicator, "period", 1)
            try:
                req_warmup = max(1, int(raw_p))
            except (TypeError, ValueError):
                req_warmup = 1
        if indicator._samples >= req_warmup and not getattr(indicator, "_ready", False):
            indicator._ready = True
            if warmup_completed_bar < 0:
                warmup_completed_bar = base_t_idx

        result = handler(frame_input)
        if result is not None and type(result) is not bool:
            raise TypeError("PythonIndicator handler must return bool or None")

        # CRITICAL semantics (Section 5.5):
        # - If handler returns True: indicator is ready AND publishes current value.
        # - If handler returns False: do NOT publish, and NEVER reset an already True _ready!
        # - If handler returns None: publish iff indicator.is_ready is True.
        if result is True:
            if not getattr(indicator, "_ready", False):
                indicator._ready = True
                if warmup_completed_bar < 0:
                    warmup_completed_bar = base_t_idx
            should_publish = True
        elif result is False:
            should_publish = False
        else:
            should_publish = bool(getattr(indicator, "_ready", False))

        if should_publish:
            vec = _extract_indicator_vector(getattr(indicator, "value", None), n_s)
            if np.isfinite(vec).any():
                published_factors[base_t_idx] = vec
                published_mask[base_t_idx] = True

    if not consolidators:
        # Direct execution on base frequency bars
        pd_ts = pd.to_datetime(panel.timestamps)
        for t_idx in range(n_t):
            dt = pd_ts[t_idx].to_pydatetime()
            row_fields = {alias: arr[t_idx] for alias, arr in panel.fields.items()}
            frame = FrameInput(time=dt, end_time=dt, symbols=panel.symbols, _fields=row_fields)
            _invoke_handler(indicator.update, frame, t_idx)
        return published_factors, published_mask, warmup_completed_bar

    # Multi-consolidator (including single consolidator) synchronized schedule:
    # Pre-consolidate each registered consolidator over the panel in vectorized batch form,
    # then dispatch events in strict chronological order of base bar index (no lookahead).
    events_by_base_idx: dict[int, list[tuple[Callable, FrameInput]]] = {}
    for cons, handler in consolidators:
        cons_panel, end_indices = cons.consolidate_panel(panel)
        cons_ts = pd.to_datetime(cons_panel.timestamps)
        for c_idx, base_t_idx in enumerate(end_indices.tolist()):
            dt = cons_ts[c_idx].to_pydatetime()
            row_fields = {alias: arr[c_idx] for alias, arr in cons_panel.fields.items()}
            frame = FrameInput(time=dt, end_time=dt, symbols=cons_panel.symbols, _fields=row_fields)
            events_by_base_idx.setdefault(int(base_t_idx), []).append((handler, frame))

    for base_t_idx in sorted(events_by_base_idx.keys()):
        for handler, frame in events_by_base_idx[base_t_idx]:
            _invoke_handler(handler, frame, base_t_idx)

    return published_factors, published_mask, warmup_completed_bar


def simulate_panel(
    indicator: Any,
    panel: FactorPanel,
    settings: dict[str, Any],
    analysis: dict[str, Any] | None = None,
    *,
    effective_cfg: dict[str, Any] | None = None,
    config_sources: dict[str, Any] | None = None,
    overridden_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Execute indicator on panel and simulate portfolio with unified delay/decay semantics."""
    analysis = analysis or {}
    delay = int(settings.get("delay", 1))
    decay = int(settings.get("decay", 0))
    neutralization = str(settings.get("neutralization", "MARKET"))
    truncation = float(settings.get("truncation", 0.0))
    pasteurization = str(settings.get("pasteurization", "ON"))
    annual_days = int(analysis.get("annual_days", 252))
    min_ic_pairs = int(analysis.get("min_ic_pairs", 3))

    published_factors, published_mask, warmup_bar = execute_indicator_on_panel(indicator, panel)

    n_t = panel.n_times
    n_s = panel.n_symbols
    close = panel.fields.get("close")
    if close is None:
        # Fall back to first available field for valuation if close wasn't explicitly mapped
        close = next(iter(panel.fields.values()))

    # Bar-to-bar forward returns: fwd_ret[t] = close[t+1] / close[t] - 1
    fwd_ret = np.full((n_t, n_s), np.nan, dtype=np.float64)
    if n_t > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd_ret[:-1] = close[1:] / close[:-1] - 1.0
        fwd_ret[~np.isfinite(fwd_ret)] = np.nan

    # Unified delay & decay scheduling:
    # 1. Decay advances ONLY on valid factor publication events.
    # 2. Signal published at t_sig becomes effective at t_eff = t_sig + delay (base frequency bars).
    # 3. On bars with no newly effective signal, prior portfolio weights are held continuously.
    # 4. Position effective at t_eff earns fwd_ret[t_eff] = close[t_eff+1]/close[t_eff] - 1.
    #    For delay=0: signal published at t_sig close enters at t_sig close -> earns (t_sig -> t_sig+1),
    #    NEVER capturing (t_sig-1 -> t_sig)!
    decay_window = deque(maxlen=decay + 1)
    scheduled_weights: dict[int, np.ndarray] = {}
    publication_count = 0

    for t_sig in range(n_t):
        if not published_mask[t_sig]:
            continue
        if not panel.signal_mask[t_sig]:
            # Still feed warmup publications into decay buffer? Only valid in-window or post-warmup
            # Feeding post-warmup publications keeps rolling decay continuous at start_date
            decay_window.append(published_factors[t_sig])
            continue

        publication_count += 1
        decay_window.append(published_factors[t_sig])
        if decay == 0 or len(decay_window) == 1:
            decayed = decay_window[-1]
        else:
            k = len(decay_window)
            weights_lin = np.arange(1, k + 1, dtype=np.float64)[:, None]
            stack = np.stack(tuple(decay_window), axis=0)
            finite = np.isfinite(stack)
            num = np.where(finite, stack * weights_lin, 0.0).sum(axis=0)
            den = np.where(finite, weights_lin, 0.0).sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                decayed = np.where(den > 0, num / den, np.nan)

        t_eff = t_sig + delay
        if t_eff < n_t:
            w = _build_portfolio_weights(
                decayed,
                panel.valid_mask[t_eff],
                pasteurization=pasteurization,
                neutralization=neutralization,
                truncation=truncation,
            )
            scheduled_weights[t_eff] = w

    # Run mark-to-market bar-by-bar portfolio valuation over the signal window
    current_w = np.zeros(n_s, dtype=np.float64)
    bar_returns: list[float] = []
    bar_turnovers: list[float] = []
    bar_dates: list[str] = []
    bar_timestamps: list[str] = []
    ic_values: list[float] = []
    rebalance_count = 0

    pd_ts = pd.to_datetime(panel.timestamps)
    for t in range(n_t - 1):
        if not panel.signal_mask[t]:
            continue
        if t in scheduled_weights:
            new_w = scheduled_weights[t]
            turnover = float(np.sum(np.abs(new_w - current_w)))
            current_w = new_w
            rebalance_count += 1
        else:
            turnover = 0.0

        r_vec = fwd_ret[t]
        valid_r = np.isfinite(r_vec)
        bar_ret = float(np.dot(np.where(valid_r, current_w, 0.0), np.where(valid_r, r_vec, 0.0)))
        bar_returns.append(bar_ret)
        bar_turnovers.append(turnover)
        bar_dates.append(panel.dates[t])
        bar_timestamps.append(pd_ts[t].isoformat())

        if published_mask[t]:
            ic_target_idx = min(t + delay, n_t - 2)
            ic = _spearman_ic(published_factors[t], fwd_ret[ic_target_idx], min_pairs=min_ic_pairs)
            if np.isfinite(ic):
                ic_values.append(ic)

    # Aggregate intraday bar returns to daily returns for standard annualization
    ret_df = pd.DataFrame({
        "date": bar_dates,
        "ret": bar_returns,
        "turnover": bar_turnovers,
    })
    if not ret_df.empty:
        daily_agg = ret_df.groupby("date", sort=True).agg(
            ret=("ret", lambda s: float(np.prod(1.0 + s.to_numpy(dtype=np.float64)) - 1.0)),
            turnover=("turnover", "sum"),
        )
        daily_rets = daily_agg["ret"].to_numpy(dtype=np.float64)
        daily_turns = daily_agg["turnover"].to_numpy(dtype=np.float64)
        daily_dates = daily_agg.index.tolist()
    else:
        daily_rets = np.array([], dtype=np.float64)
        daily_turns = np.array([], dtype=np.float64)
        daily_dates = []

    n_days = len(daily_rets)
    cum_pnl = np.cumsum(daily_rets) if n_days else np.array([], dtype=np.float64)
    ann_return = float(np.mean(daily_rets) * annual_days) if n_days else 0.0
    daily_std = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float((np.mean(daily_rets) / daily_std) * math.sqrt(annual_days)) if daily_std > 0 else 0.0
    avg_turnover = float(np.mean(daily_turns)) if n_days else 0.0
    if n_days:
        running_max = np.maximum.accumulate(cum_pnl)
        max_drawdown = float(np.max(running_max - cum_pnl))
    else:
        max_drawdown = 0.0
    fitness = float(sharpe * math.sqrt(abs(ann_return) / max(avg_turnover, 0.125))) if n_days else 0.0
    margin = float(ann_return / avg_turnover) if avg_turnover > 0 else 0.0
    mean_ic = float(np.mean(ic_values)) if ic_values else 0.0
    ic_std = float(np.std(ic_values, ddof=1)) if len(ic_values) > 1 else 0.0
    icir = float(mean_ic / ic_std) if ic_std > 0 else 0.0

    return {
        "metadata": {
            "frequency": panel.frequency,
            "start_date": panel.start_date,
            "end_date": panel.end_date,
            "snapshot_id": panel.snapshot_id,
            "datasets_used": panel.datasets_used,
            "symbol_count": n_s,
            "bar_count": int(panel.signal_mask.sum()),
            "publication_count": publication_count,
            "rebalance_count": rebalance_count,
            "warmup_completed_bar": warmup_bar,
            "consolidator_count": len(getattr(indicator, "_registered_consolidators", [])),
            "effective_config": effective_cfg,
            "config_sources": config_sources,
            "overridden_fields": overridden_fields or [],
        },
        "summary": {
            "sharpe": sharpe,
            "fitness": fitness,
            "returns": ann_return,
            "turnover": avg_turnover,
            "drawdown": max_drawdown,
            "margin": margin,
            "ic_mean": mean_ic,
            "icir": icir,
            "trading_days": n_days,
        },
        "series": {
            "dates": daily_dates,
            "daily_returns": daily_rets.tolist(),
            "cum_pnl": cum_pnl.tolist(),
            "turnover": daily_turns.tolist(),
        },
        "diagnostics": {
            "ic_count": len(ic_values),
            "ic_mean": mean_ic,
            "icir": icir,
            "publication_count": publication_count,
            "rebalance_count": rebalance_count,
        },
    }


def run_unified_simulation(
    indicator_cls: type,
    parsed: dict[str, Any],
    *,
    catalog: DataCatalog | None = None,
    panel: FactorPanel | None = None,
) -> dict[str, Any]:
    """Instantiate indicator, load required FactorPanel with auto-warmup, and simulate."""
    indicator = indicator_cls(**dict(parsed.get("factor_params") or {}))
    consolidators = list(getattr(indicator, "_registered_consolidators", []))
    settings = parsed["settings"]
    data = parsed["data"]
    delay = int(settings.get("delay", 1))

    if panel is None:
        warmup_bars = _infer_warmup_bars(indicator, consolidators)
        panel = load_factor_panel(
            settings,
            data,
            warmup_bars=warmup_bars,
            future_bars=max(2, delay + 2),
            catalog=catalog,
        )

    return simulate_panel(
        indicator,
        panel,
        settings,
        parsed.get("analysis"),
        effective_cfg=parsed.get("effective_config"),
        config_sources=parsed.get("config_sources"),
        overridden_fields=parsed.get("overridden_fields"),
    )
