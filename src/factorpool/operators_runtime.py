"""Vectorized pure-NumPy/SciPy-free runtime for FactorPool's ts / cs / vc / gp / tf operators.

Provides identical call semantics to the native C++ operator namespaces so PythonIndicator
scripts run identically both with and without the compiled native extension.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def _as_array(x: Any, n_symbols: int | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0 and n_symbols is not None:
        return np.full(n_symbols, float(arr), dtype=np.float64)
    return arr


class _TimeSeriesNamespace:
    """Stateful rolling time-series operators keyed by per-step call order."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[int, str, int], deque[np.ndarray]] = {}
        self._call_counter: int = 0
        self.max_window: int = 1

    def begin_step(self) -> None:
        self._call_counter = 0

    def reset(self) -> None:
        self._buffers.clear()
        self._call_counter = 0
        self.max_window = 1

    def _push(self, op: str, x: Any, window: int) -> tuple[np.ndarray, bool]:
        w = int(window)
        if w < 1:
            raise ValueError(f"ts.{op} window must be >= 1")
        if w > self.max_window:
            self.max_window = w
        idx = self._call_counter
        self._call_counter += 1
        key = (idx, op, w)
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=w)
            self._buffers[key] = buf
        arr = _as_array(x)
        buf.append(arr.copy())
        if len(buf) < w:
            return np.full_like(arr, np.nan, dtype=np.float64), False
        return np.stack(tuple(buf), axis=0), True

    def mean(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("mean", x, window)
        if not ready:
            return mat
        with np.errstate(invalid="ignore"):
            return np.nanmean(mat, axis=0)

    def sum(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("sum", x, window)
        if not ready:
            return mat
        valid = np.isfinite(mat).any(axis=0)
        out = np.full(mat.shape[1:], np.nan, dtype=np.float64)
        if np.any(valid):
            out[valid] = np.nansum(mat[:, valid], axis=0)
        return out

    def std_dev(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("std_dev", x, window)
        if not ready:
            return mat
        with np.errstate(invalid="ignore"):
            return np.nanstd(mat, axis=0, ddof=1 if mat.shape[0] > 1 else 0)

    def std(self, x: Any, window: int) -> np.ndarray:
        return self.std_dev(x, window)

    def min(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("min", x, window)
        if not ready:
            return mat
        with np.errstate(invalid="ignore"):
            return np.nanmin(mat, axis=0)

    def max(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("max", x, window)
        if not ready:
            return mat
        with np.errstate(invalid="ignore"):
            return np.nanmax(mat, axis=0)

    def delay(self, x: Any, d: int) -> np.ndarray:
        w = int(d) + 1
        mat, ready = self._push("delay", x, w)
        if not ready:
            return mat
        return mat[0]

    def delta(self, x: Any, d: int) -> np.ndarray:
        w = int(d) + 1
        mat, ready = self._push("delta", x, w)
        if not ready:
            return mat
        return mat[-1] - mat[0]

    def returns(self, x: Any, d: int = 1) -> np.ndarray:
        w = int(d) + 1
        mat, ready = self._push("returns", x, w)
        if not ready:
            return mat
        with np.errstate(divide="ignore", invalid="ignore"):
            return mat[-1] / mat[0] - 1.0

    def zscore(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("zscore", x, window)
        if not ready:
            return mat
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.nanmean(mat, axis=0)
            sd = np.nanstd(mat, axis=0, ddof=1 if mat.shape[0] > 1 else 0)
            out = (mat[-1] - mu) / sd
            out = np.where(sd > 0, out, np.nan)
            return out

    def rank(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("rank", x, window)
        if not ready:
            return mat
        last = mat[-1]
        finite = np.isfinite(mat)
        count = finite.sum(axis=0)
        less = ((mat < last) & finite).sum(axis=0)
        equal = ((mat == last) & finite).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(count > 1, (less + 0.5 * (equal - 1.0)) / (count - 1.0), np.nan)
            out = np.where(np.isfinite(last), out, np.nan)
        return out

    def decay_linear(self, x: Any, window: int) -> np.ndarray:
        mat, ready = self._push("decay_linear", x, window)
        if not ready:
            return mat
        w = np.arange(1, mat.shape[0] + 1, dtype=np.float64)[:, None]
        finite = np.isfinite(mat)
        weighted = np.where(finite, mat * w, 0.0)
        denom = np.where(finite, w, 0.0).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, weighted.sum(axis=0) / denom, np.nan)

    def corr(self, x: Any, y: Any, window: int) -> np.ndarray:
        mat_x, ready_x = self._push("corr_x", x, window)
        mat_y, ready_y = self._push("corr_y", y, window)
        if not (ready_x and ready_y):
            return mat_x
        mask = np.isfinite(mat_x) & np.isfinite(mat_y)
        cnt = mask.sum(axis=0)
        xm = np.where(mask, mat_x, 0.0)
        ym = np.where(mask, mat_y, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = xm.sum(axis=0) / cnt
            my = ym.sum(axis=0) / cnt
            dx = np.where(mask, mat_x - mx, 0.0)
            dy = np.where(mask, mat_y - my, 0.0)
            cov = (dx * dy).sum(axis=0)
            denom = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
            out = np.where((cnt >= 2) & (denom > 0), cov / denom, np.nan)
        return out


class _CrossSectionalNamespace:
    """Vectorized cross-sectional operators over 1D (N,) arrays."""

    def rank(self, x: Any) -> np.ndarray:
        arr = _as_array(x)
        if arr.ndim == 0:
            return np.array(0.5 if np.isfinite(arr) else np.nan, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        mask = np.isfinite(arr)
        n = int(mask.sum())
        if n == 0:
            return out
        if n == 1:
            out[mask] = 0.5
            return out
        vals = arr[mask]
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]
        # Average tie ranks
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_rank / (n - 1.0)
            i = j
        out[mask] = ranks
        return out

    def rank_unit(self, x: Any) -> np.ndarray:
        return self.rank(x)

    def normalize(self, x: Any, use_std: bool = False) -> np.ndarray:
        return self.zscore(x) if use_std else self.demean(x)

    def quantile(self, x: Any) -> np.ndarray:
        return self.rank(x)

    def densify(self, x: Any) -> np.ndarray:
        return self.rank(x)

    def zscore(self, x: Any) -> np.ndarray:
        arr = _as_array(x)
        mask = np.isfinite(arr)
        if mask.sum() < 2:
            return np.full_like(arr, np.nan, dtype=np.float64)
        mu = float(np.mean(arr[mask]))
        sd = float(np.std(arr[mask], ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            return np.full_like(arr, np.nan, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        out[mask] = (arr[mask] - mu) / sd
        return out

    def demean(self, x: Any) -> np.ndarray:
        arr = _as_array(x)
        mask = np.isfinite(arr)
        if not mask.any():
            return np.full_like(arr, np.nan, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        out[mask] = arr[mask] - float(np.mean(arr[mask]))
        return out

    def scale(self, x: Any, scale: float = 1.0) -> np.ndarray:
        arr = _as_array(x)
        mask = np.isfinite(arr)
        if not mask.any():
            return np.full_like(arr, np.nan, dtype=np.float64)
        denom = float(np.sum(np.abs(arr[mask])))
        if denom <= 0:
            return np.full_like(arr, np.nan, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        out[mask] = arr[mask] * (float(scale) / denom)
        return out

    def winsorize(self, x: Any, std: float = 4.0) -> np.ndarray:
        arr = _as_array(x)
        mask = np.isfinite(arr)
        if mask.sum() < 2:
            return arr.copy()
        mu = float(np.mean(arr[mask]))
        sd = float(np.std(arr[mask], ddof=1))
        lo, hi = mu - std * sd, mu + std * sd
        out = arr.copy()
        out[mask] = np.clip(arr[mask], lo, hi)
        return out


class _TransformNamespace:
    def log(self, x: Any) -> np.ndarray:
        arr = _as_array(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(arr > 0, np.log(arr), np.nan)

    def sign(self, x: Any) -> np.ndarray:
        return np.sign(_as_array(x))

    def signed_power(self, x: Any, e: Any) -> np.ndarray:
        arr = _as_array(x)
        with np.errstate(invalid="ignore"):
            return np.sign(arr) * (np.abs(arr) ** e)

    def clip(self, x: Any, lo: float, hi: float) -> np.ndarray:
        return np.clip(_as_array(x), lo, hi)


class _VectorNamespace:
    def sum(self, x: Any) -> np.ndarray:
        return _as_array(x)


class _GroupNamespace:
    def demean(self, x: Any, group: Any = None) -> np.ndarray:
        return _CrossSectionalNamespace().demean(x)

    def rank(self, x: Any, group: Any = None) -> np.ndarray:
        return _CrossSectionalNamespace().rank(x)


def create_operator_runtime() -> dict[str, Any]:
    return {
        "ts": _TimeSeriesNamespace(),
        "cs": _CrossSectionalNamespace(),
        "tf": _TransformNamespace(),
        "vc": _VectorNamespace(),
        "gp": _GroupNamespace(),
    }
