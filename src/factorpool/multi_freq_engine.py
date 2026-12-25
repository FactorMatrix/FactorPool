"""Downstream portfolio simulation delegating 100% of numerical math to C++20.

Factor computation (Data -> Consolidator -> PythonIndicator -> C++20 Native Ops +
C++20 Dynamic Forward Adjustment) lives in ``factorpool.factor_engine``.
All portfolio simulation math (unified ``close / prev_close - 1`` returns,
cross-day intraday returns with missing-minute gap handling, bar-based delay
scheduling, BrainTemporal linear decay on actual publication sequence,
neutralization, pasteurization, non-renormalizing truncation, NAV-normalized
holding drift & drifted turnover, IC/Rank IC, multi-horizon IC, quantile groups,
and compound NAV metrics) executes inside ``factorpool._factorpool_native`` via
``factorpool.backtest``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .backtest import (
    PreparedMarket,
    SimulationSession,
    build_trading_day_ids,
    compute_returns,
    prepare_market,
    simulate,
)
from .consolidators import BaseConsolidator
from .data.catalog import DataCatalog
from .data.factor_bridge import (
    build_catalog_from_config,
    discover_union_symbols,
    FactorPanel,
    iter_factor_panel_chunks,
    load_factor_panel,
)
from .factor_engine import (
    FactorComputeEngine,
    FactorResult,
    FrameInput,
    compute_factor_on_panel,
    compute_warmup_bars,
    resolve_auto_chunk_days,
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
    *,
    dynamic_forward_adjust: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Delegate indicator execution to the decoupled C++20 FactorComputeEngine."""
    result = compute_factor_on_panel(
        indicator,
        panel,
        dynamic_forward_adjust=dynamic_forward_adjust,
    )
    return result.values, result.published_mask, result.warmup_completed_bar


def _build_sim_config(
    settings: dict[str, Any],
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis = analysis or {}
    delay = int(settings.get("delay", 0))
    decay = int(settings.get("decay", 0))
    neutralization = str(settings.get("neutralization", "MARKET")).upper()
    truncation = float(settings.get("truncation", 0.0))
    pasteurization = str(settings.get("pasteurization", "ON")).upper()
    annual_days = int(analysis.get("annual_days", 252))
    min_ic_pairs = int(analysis.get("min_ic_pairs", 3))
    groups = int(analysis.get("groups", 0))
    compute_ic = bool(analysis.get("compute_ic", True))
    horizons = analysis.get("horizons")

    sim_cfg: dict[str, Any] = {
        "delay": delay,
        "decay": decay,
        "neutralization": neutralization,
        "truncation": truncation,
        "pasteurization": pasteurization,
        "annual_days": annual_days,
        "min_ic_pairs": min_ic_pairs,
        "groups": groups,
        "compute_ic": compute_ic,
        "save_bar_details": bool(analysis.get("save_bar_details", False)),
    }
    if horizons is not None:
        sim_cfg["horizons"] = [int(h) for h in horizons]
    return sim_cfg


def _prepare_panel_market(
    panel: FactorPanel,
    *,
    carry_last_close: np.ndarray | None = None,
    carry_last_day_id: np.ndarray | None = None,
    carry_prev_missing: np.ndarray | None = None,
) -> tuple[PreparedMarket, dict[str, Any], dict[str, Any]]:
    """Build a zero-copy read-only C++ SimMarket from FactorPanel using strict close/prev_close - 1.

    Returns ``(market, return_diagnostics, carry_state)``.
    """
    close = panel.fields.get("close")
    if close is None:
        raise ValueError(
            "Portfolio simulation requires an explicit 'close' price field in FactorPanel. "
            "For pure factor computation without price/returns, call factorpool.compute_factor()."
        )

    day_ids, day_labels = build_trading_day_ids(
        timestamps=panel.timestamps,
        dates=panel.dates,
        trading_day_id=panel.trading_day_ids,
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
        carry_last_close=carry_last_close,
        carry_last_day_id=carry_last_day_id,
        carry_prev_missing=carry_prev_missing,
    )
    returns = np.asarray(ret_out["returns"], dtype=np.float64)
    market = prepare_market(
        returns,
        valid_mask=panel.valid_mask,
        trading_day_id=day_ids,
        day_labels=day_labels,
    )
    carry_state = {
        "carry_last_close": ret_out.get("carry_last_close"),
        "carry_last_day_id": ret_out.get("carry_last_day_id"),
        "carry_prev_missing": ret_out.get("carry_prev_missing"),
    }
    return market, dict(ret_out.get("diagnostics") or {}), carry_state


def _format_simulation_output(
    native_res: dict[str, Any],
    *,
    frequency: str,
    start_date: str,
    end_date: str,
    snapshot_id: str,
    datasets_used: list[str],
    symbol_count: int,
    bar_count: int,
    fres: FactorResult,
    return_diagnostics: dict[str, Any],
    effective_cfg: dict[str, Any] | None = None,
    config_sources: dict[str, Any] | None = None,
    overridden_fields: list[str] | None = None,
    streaming: bool = False,
) -> dict[str, Any]:
    summary = dict(native_res["summary"])
    series = dict(native_res["series"])
    diagnostics = dict(native_res["diagnostics"])
    if return_diagnostics:
        diagnostics["return_diagnostics"] = return_diagnostics

    nav_arr = np.asarray(series.get("nav", ()), dtype=np.float64)
    daily_ret_arr = np.asarray(series.get("daily_returns", ()), dtype=np.float64)
    daily_turn_arr = np.asarray(series.get("turnover", ()), dtype=np.float64)

    out_series: dict[str, Any] = {
        "dates": list(series.get("dates", ())),
        "daily_returns": daily_ret_arr.tolist(),
        "nav": nav_arr.tolist(),
        "cum_pnl": (nav_arr - 1.0).tolist(),
        "drawdown": np.asarray(series.get("drawdown", ()), dtype=np.float64).tolist(),
        "turnover": daily_turn_arr.tolist(),
        "gross_exposure": np.asarray(series.get("gross_exposure", ()), dtype=np.float64).tolist(),
        "net_exposure": np.asarray(series.get("net_exposure", ()), dtype=np.float64).tolist(),
    }
    if "unallocated_gross" in series:
        out_series["unallocated_gross"] = np.asarray(
            series["unallocated_gross"], dtype=np.float64
        ).tolist()

    return {
        "metadata": {
            "frequency": frequency,
            "start_date": start_date,
            "end_date": end_date,
            "snapshot_id": snapshot_id,
            "datasets_used": datasets_used,
            "symbol_count": symbol_count,
            "bar_count": bar_count,
            "chunk_count": fres.chunk_count,
            "streaming": streaming,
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
        "series": out_series,
        "groups": native_res.get("groups", {}),
        "horizons": native_res.get("horizons", {}),
        "diagnostics": diagnostics,
    }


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
    dynamic_forward_adjust: bool = True,
) -> dict[str, Any]:
    """Consume FactorResult from factor_engine and simulate portfolio in C++20."""
    fres = (
        factor_result
        if factor_result is not None
        else compute_factor_on_panel(
            indicator,
            panel,
            dynamic_forward_adjust=dynamic_forward_adjust,
        )
    )

    return_diagnostics: dict[str, Any] = {}
    if prepared_market is None:
        market, return_diagnostics, _ = _prepare_panel_market(panel)
    else:
        market = prepared_market

    sim_cfg = _build_sim_config(settings, analysis)
    native_res = simulate(
        market,
        fres.values,
        published_mask=fres.published_mask,
        signal_mask=panel.signal_mask,
        config=sim_cfg,
    )

    return _format_simulation_output(
        native_res,
        frequency=panel.frequency,
        start_date=panel.start_date,
        end_date=panel.end_date,
        snapshot_id=panel.snapshot_id,
        datasets_used=panel.datasets_used,
        symbol_count=panel.n_symbols,
        bar_count=int(panel.signal_mask.sum()),
        fres=fres,
        return_diagnostics=return_diagnostics,
        effective_cfg=effective_cfg,
        config_sources=config_sources,
        overridden_fields=overridden_fields,
        streaming=False,
    )


def simulate_chunks(
    indicator: Any,
    chunks: Iterable[FactorPanel],
    settings: dict[str, Any],
    analysis: dict[str, Any] | None = None,
    *,
    effective_cfg: dict[str, Any] | None = None,
    config_sources: dict[str, Any] | None = None,
    overridden_fields: list[str] | None = None,
    dynamic_forward_adjust: bool = True,
) -> dict[str, Any]:
    """True streaming chunked factor computation + C++20 SimulationSession backtest.

    Memory stays bounded to O(chunk_size * N_symbols) by streaming each chunk:
        FactorPanel chunk -> C++20 dynamic adj + FactorComputeEngine
                          -> C++20 compute_returns (with cross-chunk carry)
                          -> C++20 SimulationSession.step()
                          -> release chunk -> finalize().
    Produces identical results (NAV, Sharpe, Turnover, IC, RankIC, multi-horizon IC,
    quantile groups) regardless of chunk size.
    """
    sim_cfg = _build_sim_config(settings, analysis)
    session: SimulationSession | None = None
    carry_last_close: np.ndarray | None = None
    carry_last_day_id: np.ndarray | None = None
    carry_prev_missing: np.ndarray | None = None

    meta_frequency = str(settings.get("frequency", "1d"))
    meta_start_date = str(settings.get("start_date", ""))
    meta_end_date = str(settings.get("end_date", ""))
    meta_snapshot_id = ""
    meta_datasets: list[str] = []
    meta_n_symbols = 0
    total_signal_bars = 0
    agg_ret_diag: dict[str, Any] = {}

    def _on_chunk(
        chunk_panel: FactorPanel,
        vals: np.ndarray,
        pub_m: np.ndarray,
        _valid_m: np.ndarray,
        _ready_m: np.ndarray,
    ) -> None:
        nonlocal session, carry_last_close, carry_last_day_id, carry_prev_missing
        nonlocal meta_frequency, meta_start_date, meta_end_date, meta_snapshot_id
        nonlocal meta_datasets, meta_n_symbols, total_signal_bars

        if chunk_panel.n_times == 0:
            return
        if session is None:
            session = SimulationSession(chunk_panel.n_symbols, sim_cfg)
            meta_frequency = chunk_panel.frequency
            meta_start_date = chunk_panel.start_date or meta_start_date
            meta_snapshot_id = chunk_panel.snapshot_id
            meta_datasets = list(chunk_panel.datasets_used)
            meta_n_symbols = chunk_panel.n_symbols
        meta_end_date = chunk_panel.end_date or meta_end_date
        total_signal_bars += int(chunk_panel.signal_mask.sum())

        chunk_market, ret_diag, carry = _prepare_panel_market(
            chunk_panel,
            carry_last_close=carry_last_close,
            carry_last_day_id=carry_last_day_id,
            carry_prev_missing=carry_prev_missing,
        )
        carry_last_close = carry["carry_last_close"]
        carry_last_day_id = carry["carry_last_day_id"]
        carry_prev_missing = carry["carry_prev_missing"]
        for k, v in ret_diag.items():
            if isinstance(v, (int, float)):
                agg_ret_diag[k] = agg_ret_diag.get(k, 0) + v
            else:
                agg_ret_diag[k] = v

        session.step(
            chunk_market,
            vals,
            published_mask=pub_m,
            signal_mask=chunk_panel.signal_mask,
        )

    engine = FactorComputeEngine(
        indicator,
        dynamic_forward_adjust=dynamic_forward_adjust,
    )
    fres = engine.execute_chunks(
        chunks,
        start_date=meta_start_date,
        end_date=meta_end_date,
        keep_warmup_rows=True,
        collect_in_memory=False,
        on_chunk_output=_on_chunk,
    )

    if session is None:
        session = SimulationSession(0, sim_cfg)
    native_res = session.finalize()

    return _format_simulation_output(
        native_res,
        frequency=meta_frequency,
        start_date=meta_start_date or fres.start_date,
        end_date=meta_end_date or fres.end_date,
        snapshot_id=meta_snapshot_id,
        datasets_used=meta_datasets,
        symbol_count=meta_n_symbols,
        bar_count=total_signal_bars,
        fres=fres,
        return_diagnostics=agg_ret_diag,
        effective_cfg=effective_cfg,
        config_sources=config_sources,
        overridden_fields=overridden_fields,
        streaming=True,
    )


def run_streaming_simulation(
    indicator_cls: type,
    parsed: dict[str, Any],
    *,
    chunk_days: int = 30,
    catalog: DataCatalog | None = None,
    dynamic_forward_adjust: bool = True,
    fixed_symbols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Formal streaming entry point: iter_factor_panel_chunks -> FactorComputeEngine -> SimulationSession."""
    indicator = indicator_cls(**dict(parsed.get("factor_params") or {}))
    settings = parsed["settings"]
    data = parsed["data"]
    delay = int(settings.get("delay", 0))
    base_freq = str(settings.get("frequency") or data.get("frequency") or "1d")
    market = data.get("market") or settings.get("market") or settings.get("region")
    warmup_bars = compute_warmup_bars(
        indicator,
        base_frequency=base_freq,
        session_profile=market,
    )
    chunks = iter_factor_panel_chunks(
        settings,
        data,
        chunk_days=int(chunk_days),
        warmup_bars=warmup_bars,
        future_bars=max(2, delay + 2),
        catalog=catalog,
        fixed_symbols=fixed_symbols,
    )
    return simulate_chunks(
        indicator,
        chunks,
        settings,
        parsed.get("analysis"),
        effective_cfg=parsed.get("effective_config"),
        config_sources=parsed.get("config_sources"),
        overridden_fields=parsed.get("overridden_fields"),
        dynamic_forward_adjust=dynamic_forward_adjust,
    )


def run_unified_simulation(
    indicator_cls: type,
    parsed: dict[str, Any],
    *,
    catalog: DataCatalog | None = None,
    panel: FactorPanel | None = None,
    prepared_market: PreparedMarket | None = None,
    chunk_days: int | None = None,
    dynamic_forward_adjust: bool = True,
) -> dict[str, Any]:
    """Instantiate indicator, compute warmup accurately for base frequency, and simulate in C++20.

    When ``chunk_days`` is provided (either directly or in ``settings``/``data``)
    and ``panel`` is None, automatically executes through the bounded-memory
    streaming pipeline (``run_streaming_simulation``).
    """
    settings = parsed["settings"]
    data = parsed["data"]
    explicit_chunk = (
        chunk_days
        if chunk_days is not None
        else settings.get("chunk_days") or data.get("chunk_days")
    )
    base_freq_check = str(settings.get("frequency") or data.get("frequency") or "1d")
    cat_resolved = catalog
    union_syms: list[str] | None = None
    if (
        panel is None
        and prepared_market is None
        and base_freq_check.lower() not in ("1d", "d", "daily", "day", "1w", "w", "weekly", "1m_cal", "monthly")
    ):
        cat_resolved = build_catalog_from_config(data, catalog=catalog)
        _probe_ind = indicator_cls(**dict(parsed.get("factor_params") or {}))
        _probe_delay = int(settings.get("delay", 0))
        _probe_market = data.get("market") or settings.get("market") or settings.get("region")
        _probe_warmup = compute_warmup_bars(
            _probe_ind,
            base_frequency=base_freq_check,
            session_profile=_probe_market,
        )
        _probe_future = max(2, _probe_delay + 2)
        union_syms = discover_union_symbols(
            settings,
            data,
            warmup_bars=_probe_warmup,
            future_bars=_probe_future,
            catalog=cat_resolved,
        )
    eff_chunk_days = resolve_auto_chunk_days(
        str(settings.get("start_date") or data.get("factor_start") or ""),
        str(settings.get("end_date") or data.get("factor_end") or ""),
        base_freq_check,
        int(explicit_chunk) if explicit_chunk is not None else None,
        n_symbols=len(union_syms) if union_syms else None,
    )
    if panel is None and prepared_market is None and eff_chunk_days is not None and int(eff_chunk_days) > 0:
        return run_streaming_simulation(
            indicator_cls,
            parsed,
            chunk_days=int(eff_chunk_days),
            catalog=cat_resolved,
            dynamic_forward_adjust=dynamic_forward_adjust,
            fixed_symbols=union_syms,
        )

    indicator = indicator_cls(**dict(parsed.get("factor_params") or {}))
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
        dynamic_forward_adjust=dynamic_forward_adjust,
    )


__all__ = [
    "FrameInput",
    "execute_indicator_on_panel",
    "run_streaming_simulation",
    "run_unified_simulation",
    "simulate_chunks",
    "simulate_panel",
]
