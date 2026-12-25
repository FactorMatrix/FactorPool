"""Thin Python orchestration facade over the unified C++20 backtest kernel.

All numerical backtest calculations (returns, custom interval return compounding,
dynamic forward adjustment, signal delay scheduling, BrainTemporal linear decay on
actual publication sequence, neutralization, pasteurization, non-renormalizing
truncation, NAV-normalized holding drift & drifted turnover, Pearson/Spearman IC,
multi-horizon IC, quantile groups, and compound NAV metrics) execute inside
``factorpool._factorpool_native`` (C++20).

Python in this module is strictly limited to input validation, contiguous array
preparation, formal trading-day ID extraction, and delegating to the native kernel.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import _factorpool_native as _native


@dataclass(frozen=True)
class PreparedMarket:
    """Zero-copy read-only shared C++ market handle reusable across factors and sweeps."""

    capsule: Any
    n_times: int
    n_symbols: int
    trading_day_ids: np.ndarray
    day_labels: tuple[str, ...] | None = None


def _as_f64_2d(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (T, N)")
    return out


def _as_u8_2d(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (T, N)")
    return out


def _as_u8_1d(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array (T,)")
    return out


def _as_i64_1d(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array (T,)")
    return out


def _as_i64_2d(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (T, N)")
    return out


def build_trading_day_ids(
    timestamps: Sequence[Any] | np.ndarray | None = None,
    dates: Sequence[str] | None = None,
    *,
    trading_day_id: np.ndarray | Sequence[int] | None = None,
    night_session_start_hour: int | None = None,
    night_session_end_hour: int | None = None,
    trading_calendar: Sequence[str] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Map bar timestamps/dates to contiguous integer trading-day IDs (YYYYMMDD).

    Precedence:
    1. Explicit ``trading_day_id`` (canonical exchange trading day, e.g. futures night session).
    2. Explicit ISO ``dates`` when no night-session roll is requested.
    3. ``timestamps`` with optional formal ``trading_calendar`` + night-session roll:
       - If ``trading_calendar`` (sorted YYYY-MM-DD exchange trading days) is provided,
         night-session bars (>= ``night_session_start_hour``) roll to the next actual
         trading day in ``trading_calendar`` (correctly handling holidays & weekends),
         and post-midnight bars (<= ``night_session_end_hour``, e.g. 00:00..02:30) roll
         to the first trading day >= that calendar date.
       - Without ``trading_calendar``, falls back to weekday roll when
         ``night_session_start_hour`` is explicitly specified.
    """
    if trading_day_id is not None:
        ids = _as_i64_1d(trading_day_id, "trading_day_id")
        if dates is not None and len(dates) == len(ids):
            labels = tuple(str(d) for d in dates)
        else:
            labels = tuple(
                f"{int(v) // 10000:04d}-{(int(v) // 100) % 100:02d}-{int(v) % 100:02d}"
                if int(v) >= 19000101
                else str(int(v))
                for v in ids
            )
        return ids, labels

    if dates is not None and night_session_start_hour is None and trading_calendar is None:
        dt = pd.to_datetime(list(dates))
        ids = (dt.year * 10000 + dt.month * 100 + dt.day).to_numpy(dtype=np.int64)
        labels = tuple(dt.strftime("%Y-%m-%d").tolist())
        return np.ascontiguousarray(ids, dtype=np.int64), labels

    if timestamps is None:
        raise ValueError("Provide trading_day_id, dates, or timestamps")

    ts = pd.to_datetime(timestamps)
    if night_session_start_hour is not None:
        hours = ts.hour.to_numpy()
        cal_strs = ts.strftime("%Y-%m-%d").tolist()
        is_evening = hours >= int(night_session_start_hour)
        is_post_midnight = (
            hours < int(night_session_end_hour)
            if night_session_end_hour is not None
            else np.zeros(len(hours), dtype=bool)
        )
        if trading_calendar:
            cal_sorted = sorted({str(d)[:10] for d in trading_calendar})
            mapped_labels: list[str] = []
            for d_str, ev, pm in zip(cal_strs, is_evening, is_post_midnight):
                if ev:
                    idx = bisect_right(cal_sorted, d_str)
                    mapped_labels.append(cal_sorted[idx] if idx < len(cal_sorted) else d_str)
                elif pm:
                    idx = bisect_right(cal_sorted, d_str)
                    if idx > 0 and cal_sorted[idx - 1] == d_str:
                        mapped_labels.append(d_str)
                    else:
                        mapped_labels.append(cal_sorted[idx] if idx < len(cal_sorted) else d_str)
                else:
                    mapped_labels.append(d_str)
            dt = pd.to_datetime(mapped_labels)
        else:
            rolled_dates = ts.normalize()
            if np.any(is_evening):
                dow = rolled_dates.dayofweek
                add_days = np.where(is_evening, np.where(dow == 4, 3, np.where(dow == 5, 2, 1)), 0)
                rolled_dates = rolled_dates + pd.to_timedelta(add_days, unit="D")
            if np.any(is_post_midnight):
                dow = rolled_dates.dayofweek
                add_days = np.where(is_post_midnight, np.where(dow == 5, 2, np.where(dow == 6, 1, 0)), 0)
                rolled_dates = rolled_dates + pd.to_timedelta(add_days, unit="D")
            dt = rolled_dates
    else:
        dt = ts

    ids = (dt.year * 10000 + dt.month * 100 + dt.day).to_numpy(dtype=np.int64)
    labels = tuple(dt.strftime("%Y-%m-%d").tolist())
    return np.ascontiguousarray(ids, dtype=np.int64), labels


def _validate_sim_config(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(config or {})
    delay = cfg.get("delay", 0)
    if type(delay) is not int or delay < 0:
        raise ValueError("delay must be a non-negative integer")
    decay = cfg.get("decay", 0)
    if type(decay) is not int or decay < 0:
        raise ValueError("decay must be a non-negative integer (0/1 = no decay, >=2 = linear decay window)")
    truncation = float(cfg.get("truncation", 0.0))
    if not np.isfinite(truncation) or truncation < 0.0 or truncation > 1.0:
        raise ValueError("truncation must be finite in [0, 1]")
    cfg["delay"] = delay
    cfg["decay"] = decay
    cfg["truncation"] = truncation
    return cfg


def compute_returns(
    close: np.ndarray,
    *,
    prev_close: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    turnover: np.ndarray | None = None,
    member: np.ndarray | None = None,
    trading_day_id: np.ndarray | None = None,
    mode: str = "daily",
    carry_last_close: np.ndarray | None = None,
    carry_last_day_id: np.ndarray | None = None,
    carry_prev_missing: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute unified daily or intraday returns in C++20.

    - Daily mode: strictly enforces ``close[t] / prev_close[t] - 1`` with
      ``volume-zero-v1`` no-trade rule (missing/unknown stays NaN).
    - Intraday mode: first valid bar of each trading day uses daily
      ``prev_close[t]``; subsequent contiguous bars in the same trading day use
      ``close[t, k] / close[t, k-1] - 1``; missing minute gaps stay NaN (never
      disguised as single-minute returns); carries state cleanly across chunks.
    """
    c = _as_f64_2d(close, "close")
    kwargs: dict[str, Any] = {"mode": str(mode)}
    if prev_close is not None:
        kwargs["prev_close"] = _as_f64_2d(prev_close, "prev_close")
    if volume is not None:
        kwargs["volume"] = _as_f64_2d(volume, "volume")
    if turnover is not None:
        kwargs["turnover"] = _as_f64_2d(turnover, "turnover")
    if member is not None:
        kwargs["member"] = _as_u8_2d(member, "member")
    if trading_day_id is not None:
        kwargs["trading_day_id"] = _as_i64_1d(trading_day_id, "trading_day_id")
    if carry_last_close is not None:
        kwargs["carry_last_close"] = np.ascontiguousarray(carry_last_close, dtype=np.float64)
    if carry_last_day_id is not None:
        kwargs["carry_last_day_id"] = _as_i64_1d(carry_last_day_id, "carry_last_day_id")
    if carry_prev_missing is not None:
        kwargs["carry_prev_missing"] = _as_u8_1d(carry_prev_missing, "carry_prev_missing")
    return _native.sim_compute_returns(c, **kwargs)


def aggregate_returns(
    base_returns: np.ndarray,
    interval_starts: np.ndarray | Sequence[int],
    interval_ends: np.ndarray | Sequence[int],
) -> np.ndarray:
    """Compound base-frequency returns into custom intervals: prod(1 + R_base) - 1."""
    r = _as_f64_2d(base_returns, "base_returns")
    starts = _as_i64_1d(interval_starts, "interval_starts")
    ends = _as_i64_1d(interval_ends, "interval_ends")
    return np.asarray(_native.sim_aggregate_returns(r, starts, ends), dtype=np.float64)


def consolidate_blocks(
    data: np.ndarray,
    interval_starts: np.ndarray | Sequence[int],
    interval_ends: np.ndarray | Sequence[int],
    rule: str = "last",
) -> np.ndarray:
    """Consolidate 2D (T, N) panel field blocks into (K, N) bars in parallel C++20."""
    mat = _as_f64_2d(data, "data")
    starts = _as_i64_1d(interval_starts, "interval_starts")
    ends = _as_i64_1d(interval_ends, "interval_ends")
    return np.asarray(_native.sim_consolidate_blocks(mat, starts, ends, str(rule)), dtype=np.float64)


def compute_adjustment(
    dates: np.ndarray | Sequence[int],
    close: np.ndarray,
    prev_close: np.ndarray,
    *,
    volume: np.ndarray | None = None,
    turnover: np.ndarray | None = None,
    member: np.ndarray | None = None,
    suspended: np.ndarray | None = None,
    state: Any = None,
) -> dict[str, Any]:
    """Compute unified C++20 dynamic forward adjustment factors, cumulative Q & segments."""
    d = _as_i64_1d(dates, "dates")
    c = _as_f64_2d(close, "close")
    p = _as_f64_2d(prev_close, "prev_close")
    kwargs: dict[str, Any] = {}
    if volume is not None:
        kwargs["volume"] = _as_f64_2d(volume, "volume")
    if turnover is not None:
        kwargs["turnover"] = _as_f64_2d(turnover, "turnover")
    if member is not None:
        kwargs["member"] = _as_f64_2d(member, "member")
    if suspended is not None:
        kwargs["suspended"] = _as_f64_2d(suspended, "suspended")
    if state is not None:
        kwargs["state"] = state
    return _native.sim_compute_adjustment(d, c, p, **kwargs)


def adjust_window(
    values: np.ndarray,
    hist_q: np.ndarray,
    basis_q: np.ndarray,
    hist_segment: np.ndarray,
    basis_segment: np.ndarray,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Adjust a historical (W, N) price (inverse=False) or volume (inverse=True) window in C++20."""
    return np.asarray(
        _native.sim_adjust_window(
            _as_f64_2d(values, "values"),
            _as_f64_2d(hist_q, "hist_q"),
            np.ascontiguousarray(basis_q, dtype=np.float64),
            _as_i64_2d(hist_segment, "hist_segment"),
            _as_i64_1d(basis_segment, "basis_segment"),
            inverse=bool(inverse),
        ),
        dtype=np.float64,
    )


def prepare_market(
    returns: np.ndarray,
    valid_mask: np.ndarray | None = None,
    trading_day_id: np.ndarray | Sequence[int] | None = None,
    *,
    day_labels: Sequence[str] | None = None,
) -> PreparedMarket:
    """Create a zero-copy read-only shared C++ SimMarket capsule reusable across factors & sweeps."""
    r = _as_f64_2d(returns, "returns")
    n_t, n_s = r.shape
    mask = _as_u8_2d(np.isfinite(r) if valid_mask is None else valid_mask, "valid_mask")
    if trading_day_id is None:
        days = np.arange(n_t, dtype=np.int64)
    else:
        days = _as_i64_1d(trading_day_id, "trading_day_id")
    cap = _native.sim_prepare_market(r, mask, days)
    labels = tuple(str(d) for d in day_labels) if day_labels is not None else None
    return PreparedMarket(
        capsule=cap,
        n_times=n_t,
        n_symbols=n_s,
        trading_day_ids=days,
        day_labels=labels,
    )


def _attach_day_dates(result: dict[str, Any], market: PreparedMarket | None = None) -> dict[str, Any]:
    if market is not None and market.day_labels is not None:
        id_to_label: dict[int, str] = {}
        for day_id, lbl in zip(market.trading_day_ids.tolist(), market.day_labels):
            if day_id not in id_to_label:
                id_to_label[day_id] = lbl
        series = result.get("series")
        if isinstance(series, dict) and "day_ids" in series:
            day_ids = np.asarray(series["day_ids"], dtype=np.int64).tolist()
            series["dates"] = [id_to_label.get(d, str(d)) for d in day_ids]
    return result


def simulate(
    market: PreparedMarket,
    factors: np.ndarray,
    *,
    published_mask: np.ndarray | None = None,
    signal_mask: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a single-factor backtest in C++20 against a shared PreparedMarket."""
    fac = _as_f64_2d(factors, "factors")
    pub = _as_u8_1d(
        np.ones(fac.shape[0], dtype=np.uint8) if published_mask is None else published_mask,
        "published_mask",
    )
    sig = _as_u8_1d(
        np.ones(fac.shape[0], dtype=np.uint8) if signal_mask is None else signal_mask,
        "signal_mask",
    )
    cfg = _validate_sim_config(config)
    res = _native.sim_run(market.capsule, fac, pub, sig, cfg)
    return _attach_day_dates(res, market)


def simulate_batch(
    market: PreparedMarket,
    factors_list: Sequence[np.ndarray],
    *,
    published_masks: Sequence[np.ndarray | None] | None = None,
    signal_masks: Sequence[np.ndarray | None] | None = None,
    configs: Sequence[dict[str, Any] | None] | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run parallel multi-factor C++20 backtests sharing one PreparedMarket."""
    default_ones = np.ones(market.n_times, dtype=np.uint8)
    items = []
    for i, raw_fac in enumerate(factors_list):
        fac = _as_f64_2d(raw_fac, f"factors[{i}]")
        pub_raw = published_masks[i] if published_masks is not None else None
        sig_raw = signal_masks[i] if signal_masks is not None else None
        pub = default_ones if pub_raw is None else _as_u8_1d(pub_raw, f"published_mask[{i}]")
        sig = default_ones if sig_raw is None else _as_u8_1d(sig_raw, f"signal_mask[{i}]")
        if isinstance(configs, dict) or configs is None:
            cfg = _validate_sim_config(configs)
        else:
            cfg = _validate_sim_config(configs[i])
        items.append((fac, pub, sig, cfg))
    results = _native.sim_run_batch(market.capsule, items)
    return [_attach_day_dates(res, market) for res in results]


class SimulationSession:
    """Streaming chunked C++20 backtest session with bounded memory."""

    def __init__(self, n_symbols: int, config: dict[str, Any] | None = None) -> None:
        self.n_symbols = int(n_symbols)
        self.config = _validate_sim_config(config)
        self._capsule = _native.sim_session_create(self.n_symbols, self.config)
        self._day_id_to_label: dict[int, str] = {}

    def step(
        self,
        chunk_market: PreparedMarket,
        factors: np.ndarray,
        *,
        published_mask: np.ndarray | None = None,
        signal_mask: np.ndarray | None = None,
    ) -> None:
        fac = _as_f64_2d(factors, "factors")
        pub = _as_u8_1d(
            np.ones(fac.shape[0], dtype=np.uint8) if published_mask is None else published_mask,
            "published_mask",
        )
        sig = _as_u8_1d(
            np.ones(fac.shape[0], dtype=np.uint8) if signal_mask is None else signal_mask,
            "signal_mask",
        )
        if chunk_market.day_labels is not None:
            for d_id, lbl in zip(chunk_market.trading_day_ids.tolist(), chunk_market.day_labels):
                if d_id not in self._day_id_to_label:
                    self._day_id_to_label[d_id] = lbl
        _native.sim_session_step(self._capsule, chunk_market.capsule, fac, pub, sig)

    def finalize(self) -> dict[str, Any]:
        res = _native.sim_session_finalize(self._capsule)
        if self._day_id_to_label and isinstance(res.get("series"), dict) and "day_ids" in res["series"]:
            day_ids = np.asarray(res["series"]["day_ids"], dtype=np.int64).tolist()
            res["series"]["dates"] = [self._day_id_to_label.get(d, str(d)) for d in day_ids]
        return res


__all__ = [
    "PreparedMarket",
    "SimulationSession",
    "adjust_window",
    "aggregate_returns",
    "build_trading_day_ids",
    "compute_adjustment",
    "compute_returns",
    "consolidate_blocks",
    "prepare_market",
    "simulate",
    "simulate_batch",
]
