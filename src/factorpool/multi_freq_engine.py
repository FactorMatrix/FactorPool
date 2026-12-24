"""Downstream portfolio simulation delegating 100% of numerical math to C++20.

Factor computation (Data -> Consolidator -> PythonIndicator -> C++20 Native Ops)
lives in ``factorpool.factor_engine``. All portfolio simulation math (unified
``close / prev_close - 1`` returns, cross-day intraday returns, delay scheduling,
BrainTemporal linear decay on actual publication sequence, neutralization,
pasteurization, non-renormalizing truncation, holding drift, drifted turnover,
IC/Rank IC, quantile groups, and compound NAV metrics) executes inside
``factorpool._factorpool_native`` via ``factorpool.backtest``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .backtest import (
    PreparedMarket,
    build_trading_day_ids,
    compute_returns,
    prepare_market,
    simulate,
)
from .consolidators import BaseConsolidator
from .data.catalog import DataCatalog
from .data.factor_bridge import FactorPanel, load_factor_panel
from .factor_engine import (
    FactorResult,
    FrameInput,
    compute_factor_on_panel,
    compute_warmup_bars,
)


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


def _prepare_panel_market(panel: FactorPanel) -> tuple[PreparedMarket, dict[str, Any]]:
    """Build a read-only C++ SimMarket from FactorPanel using strict close/prev_close - 1."""
    close = panel.fields.get("close")
    if close is None:
        raise ValueError(
            "Portfolio simulation requires an explicit 'close' price field in FactorPanel. "
            "For pure factor computation without price/returns, call factorpool.compute_factor()."
        )

    day_ids, day_labels = build_trading_day_ids(
        timestamps=panel.timestamps,
        dates=panel.dates,
    )
    mode = "daily" if panel.frequency == "1d" else "intraday"
    prev_close = panel.fields.get("prev_close")
    volume = panel.fields.get("volume")
    turnover = panel.fields.get("turnover")
    if turnover is None:
        turnover = panel.fields.get("amount")

    ret_out = compute_returns(
        close,
        prev_close=prev_close,
        volume=volume,
        turnover=turnover,
        trading_day_id=day_ids,
        mode=mode,
    )
    returns = np.asarray(ret_out["returns"], dtype=np.float64)
    market = prepare_market(
        returns,
        valid_mask=panel.valid_mask,
        trading_day_id=day_ids,
        day_labels=day_labels,
    )
    return market, dict(ret_out.get("diagnostics") or {})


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
    prepared_market: PreparedMarket | None = None,
) -> dict[str, Any]:
    """Consume FactorResult from factor_engine and simulate portfolio in C++20."""
    analysis = analysis or {}
    delay = int(settings.get("delay", 0))
    decay = int(settings.get("decay", 0))
    neutralization = str(settings.get("neutralization", "MARKET"))
    truncation = float(settings.get("truncation", 0.0))
    pasteurization = str(settings.get("pasteurization", "ON"))
    annual_days = int(analysis.get("annual_days", 252))
    min_ic_pairs = int(analysis.get("min_ic_pairs", 3))
    groups = int(analysis.get("groups", 0))

    fres = factor_result if factor_result is not None else compute_factor_on_panel(indicator, panel)

    return_diagnostics: dict[str, Any] = {}
    if prepared_market is None:
        market, return_diagnostics = _prepare_panel_market(panel)
    else:
        market = prepared_market

    sim_cfg = {
        "delay": delay,
        "decay": decay,
        "market_neutral": neutralization == "MARKET",
        "truncation": truncation,
        "pasteurize": pasteurization == "ON",
        "annual_days": annual_days,
        "min_ic_pairs": min_ic_pairs,
        "groups": groups,
        "compute_ic": True,
        "save_bar_details": False,
    }
    native_res = simulate(
        market,
        fres.values,
        published_mask=fres.published_mask,
        signal_mask=panel.signal_mask,
        config=sim_cfg,
    )

    summary = dict(native_res["summary"])
    series = dict(native_res["series"])
    diagnostics = dict(native_res["diagnostics"])
    if return_diagnostics:
        diagnostics["return_diagnostics"] = return_diagnostics

    nav_arr = np.asarray(series.get("nav", ()), dtype=np.float64)
    daily_ret_arr = np.asarray(series.get("daily_returns", ()), dtype=np.float64)
    daily_turn_arr = np.asarray(series.get("turnover", ()), dtype=np.float64)

    return {
        "metadata": {
            "frequency": panel.frequency,
            "start_date": panel.start_date,
            "end_date": panel.end_date,
            "snapshot_id": panel.snapshot_id,
            "datasets_used": panel.datasets_used,
            "symbol_count": panel.n_symbols,
            "bar_count": int(panel.signal_mask.sum()),
            "publication_count": int(diagnostics.get("publication_count", 0)),
            "rebalance_count": int(diagnostics.get("rebalance_count", 0)),
            "warmup_completed_bar": fres.warmup_completed_bar,
            "consolidator_count": fres.consolidator_count,
            "native_stats": fres.native_stats,
            "timings": fres.timings,
            "effective_config": effective_cfg,
            "config_sources": config_sources,
            "overridden_fields": overridden_fields or [],
        },
        "summary": summary,
        "series": {
            "dates": list(series.get("dates", ())),
            "daily_returns": daily_ret_arr.tolist(),
            "nav": nav_arr.tolist(),
            "cum_pnl": (nav_arr - 1.0).tolist(),
            "drawdown": np.asarray(series.get("drawdown", ()), dtype=np.float64).tolist(),
            "turnover": daily_turn_arr.tolist(),
            "gross_exposure": np.asarray(series.get("gross_exposure", ()), dtype=np.float64).tolist(),
            "net_exposure": np.asarray(series.get("net_exposure", ()), dtype=np.float64).tolist(),
        },
        "groups": native_res.get("groups", {}),
        "diagnostics": diagnostics,
    }


def run_unified_simulation(
    indicator_cls: type,
    parsed: dict[str, Any],
    *,
    catalog: DataCatalog | None = None,
    panel: FactorPanel | None = None,
    prepared_market: PreparedMarket | None = None,
) -> dict[str, Any]:
    """Instantiate indicator, compute warmup accurately for base frequency, and simulate in C++20."""
    indicator = indicator_cls(**dict(parsed.get("factor_params") or {}))
    settings = parsed["settings"]
    data = parsed["data"]
    delay = int(settings.get("delay", 0))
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
        prepared_market=prepared_market,
    )


__all__ = [
    "FrameInput",
    "execute_indicator_on_panel",
    "run_unified_simulation",
    "simulate_panel",
]
