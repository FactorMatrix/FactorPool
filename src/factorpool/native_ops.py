"""Unified C++20 native operator frontend for FactorPool.

ALL 66 core operators across all 7 categories (ts, cs, arithmetic, logical,
vector, transform, group) execute directly inside the compiled C++20
``_factorpool_native`` extension, reusing ``BrainTemporal``, ``BrainCross``,
and O(1) incremental ring-buffer kernels over contiguous ``float64`` buffers.

There is NO duplicate pure-Python operator runtime. Daily, minute, and custom
frequencies across FQDB, Parquet, and custom sources all share this single
native compute kernel with per-callback ``(scope_id, call_idx)`` state isolation
and cross-chunk streaming state carryover.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

try:
    from . import _factorpool_native as _native
except ImportError as exc:
    try:
        import _factorpool_native as _native  # type: ignore[no-redef]
    except ImportError:
        raise RuntimeError(
            "FactorPool native C++20 kernel (_factorpool_native) is not built. "
            "Run `python3 tools/build_native.py` to compile it."
        ) from exc


def _prep_arg(x: Any) -> tuple[Any, bool]:
    """Prepare scalar or contiguous float64 buffer for C++ DoubleView."""
    if x is None:
        return float("nan"), True
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return float(x.item()), True
        arr = np.ascontiguousarray(x, dtype=np.float64)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        return arr, False
    if np.isscalar(x):
        return float(x), True
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
    return arr, False


def _infer_len(*inputs: Any, default_n: int = 0) -> int:
    for item in inputs:
        if isinstance(item, np.ndarray) and item.ndim >= 1:
            return int(item.size)
        if isinstance(item, (list, tuple)):
            return len(item)
    return max(0, int(default_n))


class NativeOperatorContext:
    """Owns a C++20 ``OperatorContext`` capsule with scope-isolated call indices.

    Each consolidator callback (or default update loop) runs inside its own
    ``scope`` string so stateful TS operators (e.g., ``self.ts.mean(x, 20)`` in
    a 5m callback vs. ``self.ts.mean(x, 20)`` in a 15m callback) maintain
    completely independent C++ ring buffers.
    """

    def __init__(self, symbols: Sequence[str] | None = None) -> None:
        sym_list = [str(s) for s in symbols] if symbols is not None else []
        self._capsule = _native.op_context_create(sym_list)
        self._symbol_count: int = len(sym_list)
        self._scope: str = "default"
        self._call_idx: int = 0
        self._time_ns: int = 0
        self._max_window: int = 1
        self._scope_max_window: dict[str, int] = {}

    @property
    def symbol_count(self) -> int:
        return self._symbol_count

    @property
    def max_window(self) -> int:
        return self._max_window

    def scope_max_window(self, scope: str = "default") -> int:
        return self._scope_max_window.get(str(scope), 1)

    def set_symbols(self, symbols: Sequence[str]) -> None:
        sym_list = [str(s) for s in symbols]
        _native.op_context_set_symbols(self._capsule, sym_list)
        self._symbol_count = len(sym_list)

    def begin_step(self, scope: str | int = "default", time_ns: int | None = None) -> None:
        self._scope = str(scope)
        self._call_idx = 0
        if time_ns is not None:
            self._time_ns = int(time_ns)
        else:
            self._time_ns += 1

    def next_call_idx(self) -> int:
        idx = self._call_idx
        self._call_idx += 1
        return idx

    def record_window(self, period: int) -> None:
        p = max(1, int(period))
        if p > self._max_window:
            self._max_window = p
        prev = self._scope_max_window.get(self._scope, 1)
        if p > prev:
            self._scope_max_window[self._scope] = p

    def reset(self) -> None:
        _native.op_context_reset(self._capsule)
        self._call_idx = 0
        self._scope = "default"
        self._time_ns = 0
        self._max_window = 1
        self._scope_max_window.clear()

    def stats(self) -> dict[str, int]:
        return dict(_native.op_context_stats(self._capsule))

    def _ensure_symbols(self, n: int) -> None:
        if n <= 0:
            if self._symbol_count == 0:
                self.set_symbols(["S0"])
            return
        if self._symbol_count != n:
            self.set_symbols([f"S{i}" for i in range(n)])

    def call_ts(
        self,
        op_name: str,
        inputs: Sequence[Any],
        period: int = 1,
        *,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray | float:
        prepped = []
        all_scalar = True
        for item in inputs:
            val, is_sc = _prep_arg(item)
            prepped.append(val)
            all_scalar = all_scalar and is_sc

        n = _infer_len(*prepped, default_n=self._symbol_count)
        self._ensure_symbols(n if n > 0 else 1)
        self.record_window(period)
        call_idx = self.next_call_idx()

        opts = {"period": int(period)}
        if options:
            opts.update(options)

        raw = _native.op_context_call_ts(
            self._capsule,
            self._scope,
            call_idx,
            op_name,
            self._time_ns,
            tuple(prepped),
            opts,
        )
        out = np.frombuffer(raw, dtype=np.float64).copy()
        if all_scalar and len(inputs) > 0 and self._symbol_count == 1:
            return float(out[0])
        return out

    def call_cs(
        self,
        op_name: str,
        inputs: Sequence[Any],
        *,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray | float:
        prepped = []
        all_scalar = True
        for item in inputs:
            val, is_sc = _prep_arg(item)
            prepped.append(val)
            all_scalar = all_scalar and is_sc

        n = _infer_len(*prepped, default_n=self._symbol_count)
        self._ensure_symbols(n if n > 0 else 1)
        call_idx = self.next_call_idx()

        raw = _native.op_context_call_cs(
            self._capsule,
            self._scope,
            call_idx,
            op_name,
            self._time_ns,
            tuple(prepped),
            options or {},
        )
        out = np.frombuffer(raw, dtype=np.float64).copy()
        if all_scalar and self._symbol_count == 1:
            return float(out[0])
        return out

    def call_elem(self, op_name: str, *inputs: Any) -> np.ndarray | float:
        prepped = []
        all_scalar = True
        for item in inputs:
            val, is_sc = _prep_arg(item)
            prepped.append(val)
            all_scalar = all_scalar and is_sc

        raw = _native.op_context_call_elem(
            self._capsule,
            op_name,
            tuple(prepped),
        )
        out = np.frombuffer(raw, dtype=np.float64).copy()
        if all_scalar:
            return float(out[0])
        return out


class NativeTSNamespace:
    """All 24 temporal (ts) operators (+ min/max) backed by C++20 ring buffers & BrainTemporal."""

    def __init__(self, ctx: NativeOperatorContext) -> None:
        self._ctx = ctx

    @property
    def max_window(self) -> int:
        return self._ctx.max_window

    def begin_step(self, scope: str | int = "default", time_ns: int | None = None) -> None:
        self._ctx.begin_step(scope, time_ns=time_ns)

    def reset(self) -> None:
        self._ctx.reset()

    def mean(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_mean", (x,), d)

    def sum(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_sum", (x,), d)

    def std(self, x: Any, d: int, ddof: int = 0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_std_dev", (x,), d, options={"ddof": int(ddof)})

    def std_dev(self, x: Any, d: int, ddof: int = 0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_std_dev", (x,), d, options={"ddof": int(ddof)})

    def zscore(self, x: Any, d: int, ddof: int = 0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_zscore", (x,), d, options={"ddof": int(ddof)})

    def delta(self, x: Any, d: int = 1, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_delta", (x,), d)

    def delay(self, x: Any, d: int = 1, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_delay", (x,), d)

    def rank(self, x: Any, d: int, constant: float = 0.0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_rank", (x,), d, options={"constant": float(constant)})

    def decay_linear(self, x: Any, d: int, dense: bool = False, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_decay_linear", (x,), d, options={"dense": 1.0 if dense else 0.0})

    def min(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_min", (x,), d)

    def max(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_max", (x,), d)

    def arg_max(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_arg_max", (x,), d)

    def arg_min(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_arg_min", (x,), d)

    def av_diff(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_av_diff", (x,), d)

    def backfill(self, x: Any, lookback: int, k: int = 1, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_backfill", (x,), lookback, options={"k": int(k)})

    def corr(self, x: Any, y: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_corr", (x, y), d)

    def count_nans(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_count_nans", (x,), d)

    def covariance(self, x: Any, y: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_covariance", (x, y), d)

    def days_from_last_change(self, x: Any, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("days_from_last_change", (x,), 1)

    def hump(self, x: Any, hump: float = 0.01, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("hump", (x,), 1, options={"hump": float(hump)})

    def kth_element(self, x: Any, d: int, k: int = 1, ignore: str = "NaN", **_kwargs: Any) -> Any:
        return self._ctx.call_ts("kth_element", (x,), d, options={"k": int(k), "ignore": str(ignore)})

    def last_diff_value(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("last_diff_value", (x,), d)

    def product(self, x: Any, d: int, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_product", (x,), d)

    def quantile(self, x: Any, d: int, driver: str = "gaussian", **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_quantile", (x,), d, options={"driver": str(driver)})

    def regression(self, y: Any, x: Any, d: int, lag: int = 0, rettype: int = 0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_regression", (y, x), d, options={"lag": int(lag), "rettype": int(rettype)})

    def scale(self, x: Any, d: int, constant: float = 0.0, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_scale", (x,), d, options={"constant": float(constant)})

    def step(self, d: int = 1, **_kwargs: Any) -> Any:
        return self._ctx.call_ts("ts_step", (), d)


class NativeCSNamespace:
    """All cross-sectional (cs) operators backed by C++20 BrainCross."""

    def __init__(self, ctx: NativeOperatorContext) -> None:
        self._ctx = ctx

    def rank(self, x: Any, rate: float = 2.0, ascending: bool = True) -> Any:
        return self._ctx.call_cs("rank", (x,), options={"rate": float(rate), "ascending": 1.0 if ascending else 0.0})

    def rank_unit(self, x: Any, rate: float = 2.0, ascending: bool = True) -> Any:
        return self._ctx.call_cs("rank", (x,), options={"rate": float(rate), "ascending": 1.0 if ascending else 0.0})

    def zscore(self, x: Any, ddof: int | None = None) -> Any:
        opts = {} if ddof is None else {"ddof": int(ddof)}
        return self._ctx.call_cs("zscore", (x,), options=opts)

    def demean(self, x: Any) -> Any:
        return self._ctx.call_cs("demean", (x,))

    def scale(
        self,
        x: Any,
        scale: float = 1.0,
        longscale: float | None = None,
        shortscale: float | None = None,
    ) -> Any:
        opts: dict[str, Any] = {"scale": float(scale)}
        if longscale is not None:
            opts["longscale"] = float(longscale)
        if shortscale is not None:
            opts["shortscale"] = float(shortscale)
        return self._ctx.call_cs("scale", (x,), options=opts)

    def normalize(self, x: Any, useStd: bool = False, limit: float = 0.0) -> Any:
        return self._ctx.call_cs(
            "normalize",
            (x,),
            options={"useStd": 1.0 if useStd else 0.0, "limit": float(limit)},
        )

    def winsorize(self, x: Any, std: float = 4.0) -> Any:
        return self._ctx.call_cs("winsorize", (x,), options={"std": float(std)})

    def quantile(self, x: Any, driver: str = "gaussian", sigma: float = 1.0) -> Any:
        return self._ctx.call_cs(
            "quantile",
            (x,),
            options={"driver": str(driver), "sigma": float(sigma)},
        )

    def densify(self, x: Any) -> Any:
        return self._ctx.call_cs("densify", (x,))


class NativeTFNamespace:
    """Transform (tf) operators backed by C++20 BrainCross & elementwise kernels."""

    def __init__(self, ctx: NativeOperatorContext) -> None:
        self._ctx = ctx

    def bucket(
        self,
        x: Any,
        *,
        range: str = "",
        buckets: str = "",
        skipBegin: bool = False,
        skipEnd: bool = False,
        skipBoth: bool = False,
        NaNGroup: bool = False,
    ) -> Any:
        opts: dict[str, Any] = {
            "skipBegin": 1.0 if skipBegin else 0.0,
            "skipEnd": 1.0 if skipEnd else 0.0,
            "skipBoth": 1.0 if skipBoth else 0.0,
            "NaNGroup": 1.0 if NaNGroup else 0.0,
        }
        if range:
            opts["range"] = str(range)
        if buckets:
            opts["buckets"] = str(buckets)
        return self._ctx.call_cs("bucket", (x,), options=opts)

    def trade_when(self, trigger: Any, alpha: Any, exit_cond: Any) -> Any:
        return self._ctx.call_cs("trade_when", (trigger, alpha, exit_cond))

    def log(self, x: Any) -> Any:
        return self._ctx.call_elem("log", x)

    def sign(self, x: Any) -> Any:
        return self._ctx.call_elem("sign", x)

    def signed_power(self, x: Any, e: Any) -> Any:
        return self._ctx.call_elem("signed_power", x, e)

    def sqrt(self, x: Any) -> Any:
        return self._ctx.call_elem("sqrt", x)

    def abs(self, x: Any) -> Any:
        return self._ctx.call_elem("abs", x)

    def power(self, x: Any, e: Any) -> Any:
        return self._ctx.call_elem("power", x, e)


class NativeVCNamespace:
    """Vector (vc) reduction operators backed by C++20 BrainCross."""

    def __init__(self, ctx: NativeOperatorContext) -> None:
        self._ctx = ctx

    def avg(self, *xs: Any) -> Any:
        items = xs[0] if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else xs
        return self._ctx.call_cs("vec_avg", tuple(items))

    def sum(self, *xs: Any) -> Any:
        items = xs[0] if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else xs
        return self._ctx.call_cs("vec_sum", tuple(items))


class NativeGPNamespace:
    """Group (gp) operators backed by C++20 BrainCross."""

    def __init__(self, ctx: NativeOperatorContext) -> None:
        self._ctx = ctx

    def mean(self, x: Any, g: Any, *, weight: Any = 1.0) -> Any:
        return self._ctx.call_cs("group_mean", (x, weight, g))

    def neutralize(self, x: Any, g: Any) -> Any:
        return self._ctx.call_cs("group_neutralize", (x, g))

    def rank(self, x: Any, g: Any) -> Any:
        return self._ctx.call_cs("group_rank", (x, g))

    def scale(self, x: Any, g: Any) -> Any:
        return self._ctx.call_cs("group_scale", (x, g))

    def zscore(self, x: Any, g: Any) -> Any:
        return self._ctx.call_cs("group_zscore", (x, g))

    def backfill(self, x: Any, g: Any, d: int = 1, std: float = 4.0) -> Any:
        return self._ctx.call_cs(
            "group_backfill",
            (x, g),
            options={"period": int(d), "std": float(std)},
        )


def create_native_operator_runtime(symbols: Sequence[str] | None = None) -> dict[str, Any]:
    """Create the unified C++20 native operator runtime attached to a PythonIndicator."""
    ctx = NativeOperatorContext(symbols=symbols)
    return {
        "ctx": ctx,
        "ts": NativeTSNamespace(ctx),
        "cs": NativeCSNamespace(ctx),
        "tf": NativeTFNamespace(ctx),
        "vc": NativeVCNamespace(ctx),
        "gp": NativeGPNamespace(ctx),
    }


__all__ = [
    "NativeCSNamespace",
    "NativeGPNamespace",
    "NativeOperatorContext",
    "NativeTFNamespace",
    "NativeTSNamespace",
    "NativeVCNamespace",
    "create_native_operator_runtime",
]
