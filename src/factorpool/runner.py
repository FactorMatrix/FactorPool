"""One task per process; unified C++20 FactorComputeEngine and C++20 SimEngine backtest kernel.

All data sources (``fixture``, ``market_matrix``, ``catalog``, ``fqdb``, ``parquet``)
and all frequencies (daily, minute, custom) execute through the single unified C++20
factor compute + backtest pipeline (``FactorComputeEngine`` + ``factorpool.backtest``).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .backtest import build_trading_day_ids, compute_returns, prepare_market
from .data.factor_bridge import FactorPanel
from .datasource import fixture
from .factor_engine import FactorComputeEngine, compute_factor_on_panel
from .multi_freq_engine import run_unified_simulation, simulate_panel

PRICE_FIELDS = frozenset(("open", "high", "low", "close", "value", "prev_close"))



def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def log(stage: str, **values: Any) -> None:
    print(json.dumps(_json_safe(dict(stage=stage, **values)), ensure_ascii=False, allow_nan=False), flush=True)


def load_factor(path: str | Path, class_name: str, params: dict[str, Any]):
    from .entry import PythonIndicator
    from .operator_frontend import validate_source_frontend

    validate_source_frontend(Path(path).read_text())
    spec = importlib.util.spec_from_file_location("factorpool_user_factor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, class_name)
    if not isinstance(cls, type) or not issubclass(cls, PythonIndicator):
        raise TypeError(
            "Use from factorpool import PythonIndicator; the shared Trader research base is not a Pool frontend"
        )
    return lambda: cls(**params)


def validate(request: dict[str, Any]) -> None:
    data, analysis = request["data"], request.get("analysis") or {}
    if data.get("provider") not in ("fixture", "market_matrix", "catalog", "fqdb", "parquet"):
        raise ValueError("Supported providers: catalog, fqdb, parquet, market_matrix, or fixture")
    if data.get("adjustment", "raw") != "raw":
        raise ValueError("Raw source quotes are required; dynamic forward adjustment is handled by C++20 engine")
    if data.get("factor_price", "quote_adjusted") != "quote_adjusted":
        raise ValueError("Factor prices only support forward adjustment (quote_adjusted)")
    if analysis.get("entry", "signal_close") != "signal_close" or analysis.get("exit", "next_close") != "next_close":
        raise ValueError("Supported return interval: signal_close to next_close, using close / prev_close - 1")
    if data.get("factor_start") and data.get("factor_end") and data["factor_start"] > data["factor_end"]:
        raise ValueError("End precedes start")


def returns_matrix(frames: list[dict[str, Any]], symbols: list[str]) -> np.ndarray:
    """Build daily returns via C++20 unified return kernel using strict close / prev_close - 1."""
    closes = np.asarray(
        [[frame["rows"].get(symbol, {}).get("close", np.nan) for symbol in symbols] for frame in frames],
        dtype=np.float64,
    ).reshape(len(frames), len(symbols))
    previous = np.asarray(
        [[frame["rows"].get(symbol, {}).get("prev_close", np.nan) for symbol in symbols] for frame in frames],
        dtype=np.float64,
    ).reshape(len(frames), len(symbols))
    out = compute_returns(closes, prev_close=previous, mode="daily")
    return np.asarray(out["returns"], dtype=np.float64)


def return_contract(payload: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    """Describe the stored return derivation without altering any return values."""
    if "return_policy" not in payload:
        if not payload.get("synthetic"):
            raise ValueError("Market input requires the current return_policy")
        policy = dict(version="synthetic-price-ratio-v1", formula="close/prev_close-1")
    else:
        policy = payload["return_policy"]
    if not isinstance(policy, dict):
        raise ValueError("Input return_policy must be an object")
    policy = deepcopy(policy)
    version = policy.get("version")
    if version == "volume-zero-v1":
        description = (
            "Derived at import: finite volume=0 and finite total_turnover=0 with finite member>0 give R=0, even if a quote is missing; "
            "finite volume>0 with finite close>=0 and finite prev_close>0 uses close / prev_close - 1; "
            "missing, nonfinite or negative volume, invalid required prices, and zero volume with nonzero or unknown turnover remain null. "
            "Raw OHLCV/status are unchanged; no additional corporate-action adjustment"
        )
        price = "volume-aware derived return; positive-volume close / prev_close - 1"
    elif version == "synthetic-price-ratio-v1" and payload.get("synthetic"):
        description = "close / prev_close - 1; no volume-based zeroing or additional corporate-action adjustment"
        price = "close / prev_close - 1"
    else:
        raise ValueError("Unsupported return policy; use volume-zero-v1 market data or the synthetic fixture")
    return policy, description, price


def panel_from_payload(
    payload: dict[str, Any],
    symbols: list[str],
    end_date: str,
    *,
    start_date: str | None = None,
) -> tuple[list[dict[str, Any]], FactorPanel]:
    """Convert a fixture or market_matrix payload into a unified FactorPanel."""
    historical = [frame for frame in payload["frames"] if frame["date"] <= end_date]
    n_t = len(historical)
    n_s = len(symbols)
    dates = [frame["date"] for frame in historical]
    timestamps = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
    quotes = payload.get("quotes")
    field_arrays: dict[str, np.ndarray] = {}

    if quotes is not None:
        q_symbols = list(quotes["symbols"])
        q_values = np.asarray(quotes["values"], dtype=np.float64)[:, :n_t]
        q_fields = tuple(quotes.get("fields", ()))
        sym_lookup = {s: idx for idx, s in enumerate(q_symbols)}
        col_indices = [sym_lookup.get(s, -1) for s in symbols]
        for f_idx, fname in enumerate(q_fields):
            if q_symbols == list(symbols):
                mat = np.ascontiguousarray(q_values[f_idx], dtype=np.float64)
            else:
                mat = np.full((n_t, n_s), np.nan, dtype=np.float64)
                for dst, src in enumerate(col_indices):
                    if src >= 0:
                        mat[:, dst] = q_values[f_idx, :, src]
            field_arrays[fname] = np.ascontiguousarray(mat, dtype=np.float64)
    else:
        field_names: list[str] = []
        seen_fields: set[str] = set()
        for frame in historical:
            for row in frame.get("rows", {}).values():
                for k in row.keys():
                    if k not in seen_fields:
                        seen_fields.add(k)
                        field_names.append(k)
        for fname in field_names:
            mat = np.full((n_t, n_s), np.nan, dtype=np.float64)
            for t, frame in enumerate(historical):
                rows = frame.get("rows", {})
                for j, sym in enumerate(symbols):
                    val = rows.get(sym, {}).get(fname)
                    if val is not None:
                        try:
                            mat[t, j] = float(val)
                        except (TypeError, ValueError):
                            mat[t, j] = np.nan
            field_arrays[fname] = mat

    if "value" not in field_arrays and "close" in field_arrays:
        field_arrays["value"] = field_arrays["close"]

    # Membership / valid_mask
    source_symbols = list(payload["symbols"])
    stored_members = payload.get("membership")
    if stored_members is not None:
        stored_members = np.asarray(stored_members, dtype=bool)
        if stored_members.shape != (len(payload["frames"]), len(source_symbols)):
            raise ValueError("Stored membership does not match date/symbol axes")
        if source_symbols == list(symbols):
            valid_mask = np.ascontiguousarray(stored_members[:n_t], dtype=bool)
        else:
            src_lookup = {s: idx for idx, s in enumerate(source_symbols)}
            valid_mask = np.ascontiguousarray(stored_members[:n_t, [src_lookup[s] for s in symbols]], dtype=bool)
    else:
        valid_mask = np.zeros((n_t, n_s), dtype=bool)
        sym_lookup = {s: idx for idx, s in enumerate(symbols)}
        for t, frame in enumerate(historical):
            for sym in frame.get("research_symbols", frame.get("symbols", symbols)):
                j = sym_lookup.get(sym)
                if j is not None:
                    valid_mask[t, j] = True
        if not valid_mask.any() and n_t > 0 and n_s > 0:
            valid_mask[:, :] = True

    eff_start = start_date or (dates[0] if dates else "")
    signal_mask = np.array([(eff_start <= d <= end_date) for d in dates], dtype=bool)
    day_ids, _ = build_trading_day_ids(timestamps=timestamps, dates=dates)
    return historical, FactorPanel(
        timestamps=timestamps,
        dates=dates,
        symbols=list(symbols),
        fields=field_arrays,
        valid_mask=valid_mask,
        signal_mask=signal_mask,
        frequency="1d",
        start_date=eff_start,
        end_date=end_date,
        snapshot_id=str(payload.get("snapshot_id", "")),
        datasets_used=[str(payload.get("provider", "fixture"))],
        source_type=str(payload.get("provider", "fixture")),
        trading_day_ids=day_ids,
    )


def _load_build_info() -> dict[str, Any]:
    path = Path(os.environ.get("FACTORPOOL_BUILD_INFO", "/opt/factorpool/build-info.json"))
    if path.exists():
        return json.loads(path.read_text())
    return {"version": "unified-cpp20", "source": "local"}


def _write_values_artifact(
    directory: Path,
    panel: FactorPanel,
    fres: Any,
    returns_mat: np.ndarray,
) -> dict[str, Any]:
    """Export signal-window factor values to values.matrix and values-ready.json atomically."""
    from .result_matrix import write_result_matrix

    sig_idx = np.flatnonzero(panel.signal_mask)
    if len(sig_idx) == 0:
        sig_idx = np.arange(panel.n_times, dtype=np.int64)
    n_sig = len(sig_idx)
    n_s = panel.n_symbols
    sig_dates = [panel.dates[i] for i in sig_idx.tolist()]
    factors = np.ascontiguousarray(fres.values[sig_idx], dtype=np.float64)
    members = np.ascontiguousarray(panel.valid_mask[sig_idx], dtype=bool)
    factors = np.where(members, factors, np.nan)
    pub_m = np.asarray(fres.published_mask[sig_idx], dtype=bool)
    ready_m = np.asarray(fres.ready_mask[sig_idx], dtype=bool)
    val_ok = np.isfinite(factors) & pub_m[:, None] & members
    ready_mat = members & ready_m[:, None]

    reasons = np.full((n_sig, n_s), 6, dtype=np.uint8)
    reasons[members & ~ready_mat] = 1
    reasons[members & ready_mat & ~val_ok] = 5
    reasons[val_ok] = 0

    fwd_ret = np.full((n_sig, n_s), np.nan, dtype=np.float64)
    for out_r, t_i in enumerate(sig_idx.tolist()):
        if t_i + 1 < returns_mat.shape[0]:
            fwd_ret[out_r] = returns_mat[t_i + 1]
    groups = np.full((n_sig, n_s), np.nan, dtype=np.float64)

    artifact = write_result_matrix(
        directory / "values.matrix",
        sig_dates,
        panel.symbols,
        factors,
        val_ok,
        ready_mat,
        reasons,
        fwd_ret,
        groups,
        signal_indices=range(n_sig),
    )
    values_ready = directory / "values-ready.json"
    tmp = values_ready.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                version=1,
                artifact="values.matrix",
                value_count=artifact["count"],
                sha256=artifact["sha256"],
            ),
            allow_nan=False,
        )
    )
    tmp.replace(values_ready)
    return artifact


def _load_payload_for_provider(
    provider: str,
    data: dict[str, Any],
    settings: dict[str, Any],
    warmup: int,
) -> dict[str, Any]:
    if provider == "fixture":
        payload = fixture()
        if data.get("universe") not in (None, "fixture"):
            raise ValueError("Fixture universe is A/B/C")
        return payload
    if provider == "market_matrix":
        from .market_loader import load

        decay = int(settings.get("decay", 0))
        sim_warmup = max(0, decay - 1) if decay >= 2 else 0
        extra = {"pasteurization": "OFF"} if str(settings.get("pasteurization", "ON")).upper() == "OFF" else {}
        return load(data, max(1, warmup + sim_warmup), 5, **extra)
    raise ValueError(f"Unsupported payload provider: {provider}")


def run(directory: str | Path, *, factory=None) -> dict[str, Any]:
    """Execute one factor task via the single unified C++20 compute & backtest pipeline."""
    directory = Path(directory)
    values_ready = directory / "values-ready.json"
    values_ready.unlink(missing_ok=True)
    started = time.perf_counter()
    timings: dict[str, float] = {}

    request = json.loads((directory / "request.json").read_text())
    from .script import bind_request

    request = bind_request(request)
    validate(request)

    data = request.get("data", {})
    settings = request.get("settings", {})
    analysis = request.get("analysis", {})
    provider = str(data.get("provider", "catalog"))
    frequency = str(settings.get("frequency", data.get("frequency", "1d")))

    (directory / "factor.py").write_text(request["source_code"])
    if factory is None:
        factory = load_factor(
            directory / "factor.py",
            request["factor_class"],
            request.get("factor_params", {}),
        )
    indicator = factory()
    indicator_cls = type(indicator)
    warmup = max(1, int(getattr(indicator, "warm_up_period", 1) or 1))
    timings["prepare"] = time.perf_counter() - started
    log("prepared", mode="unified_cpp20", provider=provider, frequency=frequency, warmup=warmup)

    if provider in ("fixture", "market_matrix") and frequency == "1d":
        t_read = time.perf_counter()
        payload = _load_payload_for_provider(provider, data, settings, warmup)
        timings["read"] = time.perf_counter() - t_read
        return_policy, daily_return, return_price = return_contract(payload)
        log("loaded", provider=provider, frames=len(payload["frames"]), snapshot_id=payload["snapshot_id"])

        frames = payload["frames"]
        if any(a["date"] >= b["date"] for a, b in zip(frames, frames[1:])):
            raise ValueError("Input dates must be unique and strictly increasing")
        source_symbols = list(payload["symbols"])
        if len(source_symbols) != len(set(source_symbols)):
            raise ValueError("Input symbols must be unique")
        symbols = sorted(source_symbols)

        factor_start = str(settings.get("start_date") or data["factor_start"])
        factor_end = str(settings.get("end_date") or data["factor_end"])
        historical, panel = panel_from_payload(payload, symbols, factor_end, start_date=factor_start)
        if not bool(panel.signal_mask.any()):
            raise ValueError("No factor observations in requested date range")

        # Build unified C++20 PreparedMarket (reusing stored returns if present, else C++20 compute_returns)
        if "returns" in payload:
            stored = np.asarray(payload["returns"], dtype=np.float64)
            if stored.shape != (len(frames), len(source_symbols)):
                raise ValueError("Stored return matrix does not match its date and symbol axes")
            n_h = len(historical)
            if source_symbols == symbols:
                returns_mat = np.ascontiguousarray(stored[:n_h], dtype=np.float64)
            else:
                src_cols = {s: i for i, s in enumerate(source_symbols)}
                returns_mat = np.ascontiguousarray(stored[:n_h, [src_cols[s] for s in symbols]], dtype=np.float64)
        else:
            returns_mat = returns_matrix(historical, symbols)

        # Apply terminal delisting mask if provided by payload
        terminal_rows = payload.get("terminal_exit_rows")
        if terminal_rows is not None:
            src_cols = {s: i for i, s in enumerate(source_symbols)}
            aligned_term = [terminal_rows[src_cols[s]] for s in symbols]
            valid_adj = panel.valid_mask.copy()
            for j, term_r in enumerate(aligned_term):
                if term_r >= 0:
                    valid_adj[max(0, term_r - 1) :, j] = False
            panel = FactorPanel(
                timestamps=panel.timestamps,
                dates=panel.dates,
                symbols=panel.symbols,
                fields=panel.fields,
                valid_mask=valid_adj,
                signal_mask=panel.signal_mask,
                frequency=panel.frequency,
                start_date=panel.start_date,
                end_date=panel.end_date,
                snapshot_id=panel.snapshot_id,
                datasets_used=panel.datasets_used,
                source_type=panel.source_type,
                trading_day_ids=panel.trading_day_ids,
                daily_aux=panel.daily_aux,
            )

        market = prepare_market(
            returns_mat,
            valid_mask=panel.valid_mask,
            trading_day_id=panel.trading_day_ids,
            day_labels=panel.dates,
        )
        precomputed_adj: dict[str, Any] | None = None
        if (
            isinstance(payload.get("quotes"), dict)
            and isinstance(payload["quotes"].get("adjustment"), dict)
            and "q" in payload["quotes"]["adjustment"]
        ):
            stored_adj = payload["quotes"]["adjustment"]
            q_symbols = list(payload["quotes"]["symbols"])
            n_h = panel.n_times
            raw_q = np.asarray(stored_adj["q"], dtype=np.float64)[:n_h]
            raw_seg = (
                np.asarray(stored_adj["segment"], dtype=np.int64)[:n_h]
                if "segment" in stored_adj
                else np.zeros_like(raw_q, dtype=np.int64)
            )
            if q_symbols == symbols:
                aligned_q = np.ascontiguousarray(raw_q, dtype=np.float64)
                aligned_seg = np.ascontiguousarray(raw_seg, dtype=np.int64)
            else:
                q_lookup = {s: idx for idx, s in enumerate(q_symbols)}
                aligned_q = np.ones((n_h, len(symbols)), dtype=np.float64)
                aligned_seg = np.zeros((n_h, len(symbols)), dtype=np.int64)
                for dst, sym in enumerate(symbols):
                    src = q_lookup.get(sym, -1)
                    if src >= 0:
                        aligned_q[:, dst] = raw_q[:, src]
                        aligned_seg[:, dst] = raw_seg[:, src]
            precomputed_adj = {
                "dates": panel.trading_day_ids,
                "q": aligned_q,
                "segment": aligned_seg,
            }

        t_calc = time.perf_counter()
        fres = compute_factor_on_panel(
            indicator,
            panel,
            dynamic_forward_adjust=True,
            precomputed_adjustment=precomputed_adj,
        )
        timings["calculate"] = time.perf_counter() - t_calc
        log("calculate", progress=1)

        t_exp = time.perf_counter()
        value_artifact = _write_values_artifact(directory, panel, fres, returns_mat)
        timings["export"] = time.perf_counter() - t_exp

        t_sim = time.perf_counter()
        result = simulate_panel(
            indicator,
            panel,
            settings,
            analysis,
            effective_cfg=request.get("effective_config"),
            config_sources=request.get("config_sources"),
            overridden_fields=request.get("overridden_fields"),
            factor_result=fres,
            prepared_market=market,
            dynamic_forward_adjust=True,
        )
        timings["simulate"] = time.perf_counter() - t_sim

        result["metadata"].update(
            build=_load_build_info(),
            execution_mode="unified_cpp20",
            backtest_kernel="cpp20_sim_engine",
            indicator_backend="unified_cpp20",
            provider=provider,
            synthetic=bool(payload.get("synthetic", False)),
            return_policy=deepcopy(return_policy),
            daily_return=daily_return,
            return_price=return_price,
            source_sha256=hashlib.sha256(request["source_code"].encode()).hexdigest(),
            value_count=value_artifact["count"],
            value_artifact=value_artifact,
            stage_seconds=timings,
        )
    else:
        t_sim = time.perf_counter()
        result = run_unified_simulation(indicator_cls, request)
        timings["total"] = time.perf_counter() - t_sim
        result["metadata"].update(
            build=_load_build_info(),
            execution_mode="unified_cpp20",
            backtest_kernel="cpp20_sim_engine",
            indicator_backend="unified_cpp20",
            provider=provider,
            source_sha256=hashlib.sha256(request["source_code"].encode()).hexdigest(),
            stage_seconds=timings,
        )
        tmp_ready = values_ready.with_suffix(".tmp")
        tmp_ready.write_text(json.dumps({"ready": True, "version": 1}, allow_nan=False))
        tmp_ready.replace(values_ready)

    tmp_result = directory / "result.tmp.json"
    tmp_result.write_text(json.dumps(_json_safe(result), ensure_ascii=False, allow_nan=False))
    tmp_result.rename(directory / "result.json")
    log("complete", elapsed=time.perf_counter() - started, summary=result["summary"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    try:
        run(args.directory)
    except Exception as error:
        log("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
