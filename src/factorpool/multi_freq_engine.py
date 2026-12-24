"""Downstream portfolio simulation consuming decoupled FactorResult from factor_engine.

Factor computation (Data -> Consolidator -> PythonIndicator -> C++20 Native Ops)
lives cleanly in ``factorpool.factor_engine``. This module only performs optional
downstream portfolio construction (pasteurization, neutralization, L1 scale,
truncation, delay/decay scheduling) and standard FactorPool evaluation metrics.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from .consolidators import BaseConsolidator
from .data.catalog import DataCatalog
from .data.factor_bridge import FactorPanel, load_factor_panel
from .factor_engine import (
    FactorResult,
    FrameInput,
    compute_factor_on_panel,
    compute_warmup_bars,
)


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


def _infer_warmup_bars(
    indicator: Any,
    consolidators: list[tuple[BaseConsolidator, Callable]],
    *,
    base_frequency: str = "1d",
) -> int:
    return compute_warmup_bars(indicator, consolidators, base_frequency=base_frequency)


def execute_indicator_on_panel(
    indicator: Any,
    panel: FactorPanel,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Delegate indicator execution to the decoupled C++20 FactorComputeEngine."""
    result = compute_factor_on_panel(indicator, panel)
    return result.values, result.published_mask, result.warmup_completed_bar


def simulate_panel(
    indicator: Any,
    panel: FactorPanel,
    settings: dict[str, Any],
    analysis: dict[str, Any] | None = None,
    *,
    effective_cfg: dict[str, Any] | None = None,
    config_sources: dict[str, Any] | None = None,
    overridden_fields: list[str] | None = None,
    factor_result: FactorResult | None = None,
) -> dict[str, Any]:
    """Consume FactorResult from factor_engine and simulate portfolio with unified delay/decay."""
    analysis = analysis or {}
    delay = int(settings.get("delay", 1))
    decay = int(settings.get("decay", 0))
    neutralization = str(settings.get("neutralization", "MARKET"))
    truncation = float(settings.get("truncation", 0.0))
    pasteurization = str(settings.get("pasteurization", "ON"))
    annual_days = int(analysis.get("annual_days", 252))
    min_ic_pairs = int(analysis.get("min_ic_pairs", 3))

    fres = factor_result if factor_result is not None else compute_factor_on_panel(indicator, panel)
    published_factors = fres.values
    published_mask = fres.published_mask
    warmup_bar = fres.warmup_completed_bar

    n_t = panel.n_times
    n_s = panel.n_symbols
    close = panel.fields.get("close")
    if close is None:
        raise ValueError(
            "Portfolio simulation requires an explicit 'close' price field in FactorPanel. "
            "For pure factor computation without price/returns, call factorpool.compute_factor()."
        )

    # Bar-to-bar forward returns: fwd_ret[t] = close[t+1] / close[t] - 1
    fwd_ret = np.full((n_t, n_s), np.nan, dtype=np.float64)
    if n_t > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd_ret[:-1] = close[1:] / close[:-1] - 1.0
        fwd_ret[~np.isfinite(fwd_ret)] = np.nan

    decay_window = deque(maxlen=decay + 1)
    scheduled_weights: dict[int, np.ndarray] = {}
    publication_count = 0

    for t_sig in range(n_t):
        if not published_mask[t_sig]:
            continue
        if not panel.signal_mask[t_sig]:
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
            "consolidator_count": fres.consolidator_count,
            "native_stats": fres.native_stats,
            "timings": fres.timings,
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
    """Instantiate indicator, compute warmup accurately for base frequency, and simulate."""
    indicator = indicator_cls(**dict(parsed.get("factor_params") or {}))
    settings = parsed["settings"]
    data = parsed["data"]
    delay = int(settings.get("delay", 1))
    base_freq = str(settings.get("frequency") or data.get("frequency") or "1d")
    market = data.get("market") or settings.get("market") or settings.get("region")

    if panel is None:
        warmup_bars = compute_warmup_bars(
            indicator,
            base_frequency=base_freq,
            session_profile=market,
        )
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


__all__ = [
    "FrameInput",
    "execute_indicator_on_panel",
    "run_unified_simulation",
    "simulate_panel",
]
