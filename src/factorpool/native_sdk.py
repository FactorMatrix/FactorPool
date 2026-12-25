"""Pure-Python zero-NumPy/Pandas SDK for FactorPool's C++20 full-native engine.

All numerical computation, long-table sorting/alignment, PIT as-of joins,
multi-frequency consolidation, returns, dynamic forward adjustment, CSE DAG
execution, LRU factor caching, and portfolio backtesting execute strictly in
C++20 (`_factorpool_native`) with zero NumPy/Pandas/SciPy/Polars dependency.
"""
from __future__ import annotations

import array
from typing import Any, Mapping, Sequence

from factorpool import _factorpool_native as _native


# ---------------------------------------------------------------------------
# Pure-Python Declarative Expression AST (compiles directly to C++20 CSE DAG)
# ---------------------------------------------------------------------------

def _as_ast(val: Any) -> Any:
    if isinstance(val, Expr):
        return val.ast
    if isinstance(val, (int, float)):
        return ("const", float(val))
    if isinstance(val, str):
        return ("field", val)
    if isinstance(val, tuple):
        return val
    raise TypeError(f"Unsupported expression operand: {type(val).__name__}")


class Expr:
    """Immutable declarative factor expression tree (zero computation in Python)."""

    __slots__ = ("ast",)

    def __init__(self, ast: Any):
        self.ast = ast

    def __repr__(self) -> str:
        return f"Expr({self.ast!r})"

    def __add__(self, other: Any) -> Expr:
        return Expr(("add", self.ast, _as_ast(other)))

    def __radd__(self, other: Any) -> Expr:
        return Expr(("add", _as_ast(other), self.ast))

    def __sub__(self, other: Any) -> Expr:
        return Expr(("sub", self.ast, _as_ast(other)))

    def __rsub__(self, other: Any) -> Expr:
        return Expr(("sub", _as_ast(other), self.ast))

    def __mul__(self, other: Any) -> Expr:
        return Expr(("mul", self.ast, _as_ast(other)))

    def __rmul__(self, other: Any) -> Expr:
        return Expr(("mul", _as_ast(other), self.ast))

    def __truediv__(self, other: Any) -> Expr:
        return Expr(("div", self.ast, _as_ast(other)))

    def __rtruediv__(self, other: Any) -> Expr:
        return Expr(("div", _as_ast(other), self.ast))

    def __pow__(self, other: Any) -> Expr:
        return Expr(("pow", self.ast, _as_ast(other)))

    def __neg__(self) -> Expr:
        return Expr(("neg", self.ast))

    def __abs__(self) -> Expr:
        return Expr(("abs", self.ast))

    def log(self) -> Expr:
        return Expr(("log", self.ast))

    def sqrt(self) -> Expr:
        return Expr(("sqrt", self.ast))

    def sign(self) -> Expr:
        return Expr(("sign", self.ast))

    def clip(self, lo: float, hi: float) -> Expr:
        return Expr(("clip", self.ast, float(lo), float(hi)))


def field(name: str) -> Expr:
    return Expr(("field", str(name)))


def const(value: float) -> Expr:
    return Expr(("const", float(value)))


class _TSNamespace:
    @staticmethod
    def mean(x: Any, window: int) -> Expr:
        return Expr(("ts_mean", _as_ast(x), int(window)))

    @staticmethod
    def sum(x: Any, window: int) -> Expr:
        return Expr(("ts_sum", _as_ast(x), int(window)))

    @staticmethod
    def std_dev(x: Any, window: int) -> Expr:
        return Expr(("ts_std_dev", _as_ast(x), int(window)))

    @staticmethod
    def variance(x: Any, window: int) -> Expr:
        return Expr(("ts_variance", _as_ast(x), int(window)))

    @staticmethod
    def zscore(x: Any, window: int) -> Expr:
        return Expr(("ts_zscore", _as_ast(x), int(window)))

    @staticmethod
    def min(x: Any, window: int) -> Expr:
        return Expr(("ts_min", _as_ast(x), int(window)))

    @staticmethod
    def max(x: Any, window: int) -> Expr:
        return Expr(("ts_max", _as_ast(x), int(window)))

    @staticmethod
    def delay(x: Any, window: int) -> Expr:
        return Expr(("ts_delay", _as_ast(x), int(window)))

    @staticmethod
    def delta(x: Any, window: int) -> Expr:
        return Expr(("ts_delta", _as_ast(x), int(window)))

    @staticmethod
    def returns(x: Any, window: int = 1) -> Expr:
        return Expr(("ts_returns", _as_ast(x), int(window)))

    @staticmethod
    def ema(x: Any, window: int) -> Expr:
        return Expr(("ts_ema", _as_ast(x), int(window)))

    @staticmethod
    def decay_linear(x: Any, window: int) -> Expr:
        return Expr(("ts_decay_linear", _as_ast(x), int(window)))

    @staticmethod
    def rank(x: Any, window: int) -> Expr:
        return Expr(("ts_rank", _as_ast(x), int(window)))

    @staticmethod
    def corr(x: Any, y: Any, window: int) -> Expr:
        return Expr(("ts_corr", _as_ast(x), _as_ast(y), int(window)))

    @staticmethod
    def cov(x: Any, y: Any, window: int) -> Expr:
        return Expr(("ts_cov", _as_ast(x), _as_ast(y), int(window)))


class _CSNamespace:
    @staticmethod
    def rank(x: Any) -> Expr:
        return Expr(("cs_rank", _as_ast(x)))

    @staticmethod
    def zscore(x: Any) -> Expr:
        return Expr(("cs_zscore", _as_ast(x)))

    @staticmethod
    def demean(x: Any) -> Expr:
        return Expr(("cs_demean", _as_ast(x)))

    @staticmethod
    def scale(x: Any) -> Expr:
        return Expr(("cs_scale", _as_ast(x)))

    @staticmethod
    def winsorize(x: Any, limit: float = 3.0) -> Expr:
        return Expr(("cs_winsorize", _as_ast(x), float(limit)))


ts = _TSNamespace()
cs = _CSNamespace()


# ---------------------------------------------------------------------------
# Pure-Python Wrappers for C++20 NativeDataset & NativeEngine
# ---------------------------------------------------------------------------

class NativeDataset:
    """Ref-counted immutable C++20 market dataset shared across factors & tasks."""

    def __init__(self, capsule: Any):
        self._capsule = capsule

    @classmethod
    def from_long_table(
        cls,
        timestamps: Sequence[int] | Any,
        symbols: Sequence[str],
        fields: Mapping[str, Sequence[float] | Any],
        *,
        trading_day_ids: Sequence[int] | Any | None = None,
        is_intraday: bool = False,
        dataset_id: str = "default",
        data_version: str = "v1",
    ) -> NativeDataset:
        cap = _native.native_dataset_from_long_table(
            timestamps,
            symbols,
            dict(fields),
            trading_day_ids,
            bool(is_intraday),
            str(dataset_id),
            str(data_version),
        )
        return cls(cap)

    @classmethod
    def from_dense(
        cls,
        timestamps: Sequence[int] | Any,
        symbols: Sequence[str],
        fields: Mapping[str, Sequence[float] | Any],
        *,
        trading_day_ids: Sequence[int] | Any | None = None,
        is_intraday: bool = False,
        dataset_id: str = "default",
        data_version: str = "v1",
    ) -> NativeDataset:
        cap = _native.native_dataset_from_dense(
            timestamps,
            symbols,
            dict(fields),
            trading_day_ids,
            bool(is_intraday),
            str(dataset_id),
            str(data_version),
        )
        return cls(cap)

    def attach_pit(
        self,
        field_name: str,
        available_times: Sequence[int] | Any,
        symbols: Sequence[str],
        values: Sequence[float] | Any,
    ) -> NativeDataset:
        _native.native_dataset_attach_pit(
            self._capsule, str(field_name), available_times, symbols, values
        )
        return self

    def consolidate(self, bucket_ids: Sequence[int] | Any, *, new_dataset_id: str | None = None) -> NativeDataset:
        cap = _native.native_dataset_consolidate(self._capsule, bucket_ids, new_dataset_id)
        return NativeDataset(cap)

    def returns_array(self) -> array.array:
        raw = _native.native_dataset_get_returns(self._capsule)
        arr = array.array("d")
        arr.frombytes(raw)
        return arr

    def field_array(self, field_name: str) -> array.array:
        raw = _native.native_dataset_get_field(self._capsule, str(field_name))
        arr = array.array("d")
        arr.frombytes(raw)
        return arr

    def export_fpcl(self, field_name: str) -> bytes:
        return _native.native_dataset_export_fpcl(self._capsule, str(field_name))

    def info(self) -> dict[str, Any]:
        return dict(_native.native_dataset_info(self._capsule))


class NativeSession:
    """Persistent C++20 compute & backtest session with CSE DAG and LRU factor cache."""

    def __init__(self, *, memory_budget_mb: float = 1024.0):
        self._capsule = _native.native_engine_create(float(memory_budget_mb))

    def eval_batch(
        self,
        dataset: NativeDataset,
        exprs: Sequence[Expr | Any],
        *,
        as_arrays: bool = True,
    ) -> list[array.array] | list[str]:
        asts = [_as_ast(e) for e in exprs]
        raw_list = _native.native_engine_eval_batch(
            self._capsule, dataset._capsule, asts, bool(as_arrays)
        )
        if not as_arrays:
            return list(raw_list)
        out: list[array.array] = []
        for raw in raw_list:
            arr = array.array("d")
            arr.frombytes(raw)
            out.append(arr)
        return out

    def backtest_batch(
        self,
        dataset: NativeDataset,
        exprs: Sequence[Expr | Any],
        configs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        asts = [_as_ast(e) for e in exprs]
        return list(
            _native.native_engine_eval_and_backtest(
                self._capsule, dataset._capsule, asts, configs
            )
        )

    def backtest_sweep(
        self,
        dataset: NativeDataset,
        expr: Expr | Any,
        configs: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        return list(
            _native.native_engine_backtest_sweep(
                self._capsule, dataset._capsule, _as_ast(expr), list(configs)
            )
        )

    def stats(self) -> dict[str, Any]:
        return dict(_native.native_engine_stats(self._capsule))

    def clear_cache(self, *, data_version: str | None = None) -> int | None:
        return _native.native_engine_clear_cache(self._capsule, data_version)
