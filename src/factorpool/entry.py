"""LEAN-style PythonIndicator facade backed by the unified C++20 native operator kernel.

All 66 core operators (ts, cs, arithmetic, logical, vector, transform, group)
execute inside the compiled C++20 ``_factorpool_native`` extension, with
per-consolidator callback scope isolation and streaming cross-chunk state.
"""
from __future__ import annotations

from copy import deepcopy
import inspect
from pathlib import Path
from typing import Any, Callable, Sequence

from .consolidators import BaseConsolidator, IndicatorDataPoint
from .native_ops import NativeOperatorContext, create_native_operator_runtime


class PythonIndicator:
    """Base class for FactorPool factors with LEAN-style lifecycle and Consolidator support."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._value: Any = float("nan")
        self._ready: bool = False
        self._samples: int = 0
        self._scope_samples: dict[str, int] = {}
        self._scope_ready: dict[str, bool] = {}
        self._active_scope: str = 'default'
        self._registered_consolidators: list[tuple[BaseConsolidator, Callable]] = []
        self._op_runtime: dict[str, Any] = create_native_operator_runtime()
        self._current: IndicatorDataPoint | None = None
        self._previous: IndicatorDataPoint | None = None
        self._warm_up_period: int | None = None
        self._initial_user_state: dict[str, Any] | None = None

    # --- Unified C++20 Operator namespaces ---
    @property
    def _native_ctx(self) -> NativeOperatorContext:
        return self._op_runtime["ctx"]

    @property
    def ts(self) -> Any:
        return self._op_runtime["ts"]

    @property
    def cs(self) -> Any:
        return self._op_runtime["cs"]

    @property
    def tf(self) -> Any:
        return self._op_runtime["tf"]

    @property
    def vc(self) -> Any:
        return self._op_runtime["vc"]

    @property
    def gp(self) -> Any:
        return self._op_runtime["gp"]

    # --- Direct C++20 arithmetic & logical operators ---
    def abs(self, x: Any) -> Any:
        return self._native_ctx.call_elem("abs", x)

    def add(self, x: Any, y: Any, *more: Any) -> Any:
        return self._native_ctx.call_elem("add", x, y, *more)

    def subtract(self, x: Any, y: Any, *more: Any) -> Any:
        return self._native_ctx.call_elem("subtract", x, y, *more)

    def multiply(self, x: Any, y: Any, *more: Any) -> Any:
        return self._native_ctx.call_elem("multiply", x, y, *more)

    def divide(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("divide", x, y)

    def inverse(self, x: Any) -> Any:
        return self._native_ctx.call_elem("inverse", x)

    def reverse(self, x: Any) -> Any:
        return self._native_ctx.call_elem("reverse", x)

    def log(self, x: Any) -> Any:
        return self._native_ctx.call_elem("log", x)

    def sqrt(self, x: Any) -> Any:
        return self._native_ctx.call_elem("sqrt", x)

    def min(self, x: Any, y: Any, *more: Any) -> Any:
        return self._native_ctx.call_elem("min", x, y, *more)

    def max(self, x: Any, y: Any, *more: Any) -> Any:
        return self._native_ctx.call_elem("max", x, y, *more)

    def power(self, x: Any, e: Any) -> Any:
        return self._native_ctx.call_elem("power", x, e)

    def sign(self, x: Any) -> Any:
        return self._native_ctx.call_elem("sign", x)

    def signed_power(self, x: Any, e: Any) -> Any:
        return self._native_ctx.call_elem("signed_power", x, e)

    def is_nan(self, x: Any) -> Any:
        return self._native_ctx.call_elem("is_nan", x)

    def if_else(self, cond: Any, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("if_else", cond, x, y)

    def densify(self, x: Any) -> Any:
        return self.cs.densify(x)

    def logical_and(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("and", x, y)

    def logical_or(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("or", x, y)

    def logical_not(self, x: Any) -> Any:
        return self._native_ctx.call_elem("not", x)

    def less(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("less", x, y)

    def less_than_equal(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("less_than_equal", x, y)

    def equal(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("equal", x, y)

    def greater(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("greater", x, y)

    def greater_than_equal(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("greater_than_equal", x, y)

    def not_equal(self, x: Any, y: Any) -> Any:
        return self._native_ctx.call_elem("not_equal", x, y)

    # --- Indicator state properties ---
    @property
    def value(self) -> Any:
        return self._value

    @value.setter
    def value(self, val: Any) -> None:
        self._value = val

    @property
    def is_ready(self) -> bool:
        return bool(self._ready)

    @property
    def warm_up_period(self) -> int:
        if self._warm_up_period is not None:
            return int(self._warm_up_period)
        raw_p = getattr(self, "period", 1)
        try:
            p_val = max(1, int(raw_p))
        except (TypeError, ValueError):
            p_val = 1
        return max(p_val, int(self._native_ctx.max_window))

    @warm_up_period.setter
    def warm_up_period(self, value: int) -> None:
        self._warm_up_period = max(1, int(value))

    @property
    def samples(self) -> int:
        return int(self._samples)

    def scope_samples(self, scope_id: str | int = 'default') -> int:
        return int(self._scope_samples.get(str(scope_id), 0))

    @property
    def current(self) -> IndicatorDataPoint | None:
        return self._current

    @property
    def previous(self) -> IndicatorDataPoint | None:
        return self._previous

    @property
    def native_stats(self) -> dict[str, int]:
        return self._native_ctx.stats()

    # --- LEAN-style Consolidator registration ---
    def register_consolidator(
        self,
        consolidator: BaseConsolidator,
        handler: Callable[[Any], Any] | None = None,
    ) -> BaseConsolidator:
        """Register an independent Consolidator and its callback (defaults to self.update)."""
        if not isinstance(consolidator, BaseConsolidator):
            raise TypeError("consolidator must inherit from factorpool.BaseConsolidator")
        cb = self.update if handler is None else handler
        if not callable(cb):
            raise TypeError("Consolidator handler must be callable")
        consolidator.register_handler(cb)
        self._registered_consolidators.append((consolidator, cb))
        return consolidator

    def _set_symbols(self, symbols: Sequence[str]) -> None:
        self._native_ctx.set_symbols(symbols)

    def _begin_step(self, scope_id: str | int = 'default', time_ns: int | None = None) -> None:
        self._active_scope = str(scope_id)
        self._native_ctx.begin_step(self._active_scope, time_ns=time_ns)

    def _record_scope_sample(self, scope_id: str | int = 'default') -> int:
        sid = str(scope_id)
        cnt = self._scope_samples.get(sid, 0) + 1
        self._scope_samples[sid] = cnt
        if sid in ('default', '0'):
            self._samples = cnt
        return cnt

    _INTERNAL_ATTRS = frozenset({
        "_value", "_ready", "_samples", "_scope_samples", "_scope_ready",
        "_active_scope", "_registered_consolidators", "_op_runtime",
        "_current", "_previous", "_warm_up_period", "_initial_user_state",
        "_declared_warmup",
    })

    def _snapshot_user_state(self) -> None:
        """Snapshot user-defined attributes right after __init__ for clean ex-div replay."""
        if self._initial_user_state is not None:
            return
        snap: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if k in self._INTERNAL_ATTRS:
                continue
            try:
                snap[k] = deepcopy(v)
            except Exception:
                snap[k] = v
        self._initial_user_state = snap

    def _has_custom_python_state(self) -> bool:
        """Return True if user code added or mutated custom attributes after __init__."""
        if self._initial_user_state is None:
            return False
        cur_keys = {k for k in self.__dict__ if k not in self._INTERNAL_ATTRS}
        if cur_keys != set(self._initial_user_state.keys()):
            return True
        for k, init_v in self._initial_user_state.items():
            cur_v = self.__dict__.get(k)
            if cur_v is init_v:
                continue
            if isinstance(cur_v, (int, float, str, bool, type(None))) and isinstance(init_v, (int, float, str, bool, type(None))):
                if cur_v != init_v:
                    return True
            else:
                return True
        return False

    def _reset_runtime(self) -> None:
        self._value = float("nan")
        self._ready = False
        self._samples = 0
        self._scope_samples.clear()
        self._scope_ready.clear()
        self._active_scope = 'default'
        self._current = None
        self._previous = None
        self._native_ctx.reset()
        for cons, _ in self._registered_consolidators:
            cons.reset()
        if self._initial_user_state is not None:
            for k in list(self.__dict__.keys()):
                if k not in self._INTERNAL_ATTRS and k not in self._initial_user_state:
                    del self.__dict__[k]
            for k, v in self._initial_user_state.items():
                try:
                    self.__dict__[k] = deepcopy(v)
                except Exception:
                    self.__dict__[k] = v

    def reset(self) -> None:
        self._reset_runtime()

    def update(self, input: Any) -> bool:
        """Override in subclasses. Returning False skips publication without resetting is_ready."""
        raise NotImplementedError("Subclasses must implement update(self, input)")

    @classmethod
    def run(
        cls,
        config: dict[str, Any] | None = None,
        *,
        workspace_config: dict[str, Any] | None = None,
        catalog: Any = None,
        panel: Any = None,
    ) -> dict[str, Any]:
        """Run this Indicator locally or via script entry with unified 3-group config."""
        from .config import effective_config, merge_config_with_sources, normalize_config
        from .multi_freq_engine import run_unified_simulation
        from .script import parse_source

        supplied = {} if config is None else deepcopy(config)
        workspace = {} if workspace_config is None else deepcopy(workspace_config)

        try:
            filename = inspect.getsourcefile(cls)
        except TypeError:
            filename = None
        parsed: dict[str, Any] | None = None
        if filename is not None and Path(filename).is_file() and catalog is None and panel is None:
            try:
                source = Path(filename).read_text(encoding="utf-8")
                candidate = parse_source(source, workspace_config=workspace)
                if candidate["factor_class"] == cls.__name__ and candidate["source_config"] == supplied:
                    parsed = candidate
            except Exception:
                parsed = None

        if parsed is None:
            merged, config_sources, overridden_fields = merge_config_with_sources(workspace, supplied)
            normalized = normalize_config(merged)
            normalized["source_config"] = deepcopy(supplied)
            parsed = dict(
                factor_class=cls.__name__,
                workspace_config=deepcopy(workspace),
                config_sources=config_sources,
                overridden_fields=overridden_fields,
                **normalized,
            )
            parsed["effective_config"] = effective_config(parsed)

        return run_unified_simulation(cls, parsed, catalog=catalog, panel=panel)
