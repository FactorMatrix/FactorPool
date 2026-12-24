"""LEAN-style PythonIndicator facade with independent Consolidators and unified execution.

Works seamlessly both in standalone pure-Python/NumPy mode (over universal DataCatalog/Parquet)
and when paired with the compiled native C++ extension / factortrader runtime.
"""
from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path
from typing import Any, Callable

from .consolidator import BaseConsolidator, IndicatorDataPoint
from .operators_runtime import create_operator_runtime

try:
    from factortrader import PythonIndicator as _SharedPythonIndicator
    _HAS_FACTORTRADER = True
except ImportError:
    _SharedPythonIndicator = None
    _HAS_FACTORTRADER = False


class PythonIndicator:
    """Base class for FactorPool factors with LEAN-style lifecycle and Consolidator support."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._value: Any = float("nan")
        self._ready: bool = False
        self._samples: int = 0
        self._registered_consolidators: list[tuple[BaseConsolidator, Callable]] = []
        self._op_runtime: dict[str, Any] = create_operator_runtime()
        self._current: IndicatorDataPoint | None = None
        self._previous: IndicatorDataPoint | None = None
        self._warm_up_period: int | None = None

    # --- Operator namespaces (identical interface to native C++ operator frontend) ---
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

    # --- Direct math helpers ---
    def abs(self, x: Any) -> Any:
        import numpy as np
        return np.abs(x)

    def add(self, x: Any, y: Any) -> Any:
        import numpy as np
        return np.add(x, y)

    def subtract(self, x: Any, y: Any) -> Any:
        import numpy as np
        return np.subtract(x, y)

    def multiply(self, x: Any, y: Any) -> Any:
        import numpy as np
        return np.multiply(x, y)

    def log(self, x: Any) -> Any:
        return self.tf.log(x)

    def sqrt(self, x: Any) -> Any:
        import numpy as np
        return np.sqrt(x)

    def min(self, x: Any, y: Any) -> Any:
        import numpy as np
        return np.minimum(x, y)

    def max(self, x: Any, y: Any) -> Any:
        import numpy as np
        return np.maximum(x, y)

    def sign(self, x: Any) -> Any:
        return self.tf.sign(x)

    def signed_power(self, x: Any, e: Any) -> Any:
        return self.tf.signed_power(x, e)

    def is_nan(self, x: Any) -> Any:
        import numpy as np
        return np.isnan(x)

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
        return max(p_val, int(self._op_runtime["ts"].max_window))

    @warm_up_period.setter
    def warm_up_period(self, value: int) -> None:
        self._warm_up_period = max(1, int(value))

    @property
    def samples(self) -> int:
        return int(self._samples)

    @property
    def current(self) -> IndicatorDataPoint | None:
        return self._current

    @property
    def previous(self) -> IndicatorDataPoint | None:
        return self._previous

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

    def _begin_step(self) -> None:
        self._op_runtime["ts"].begin_step()

    def _reset_runtime(self) -> None:
        self._value = float("nan")
        self._ready = False
        self._samples = 0
        self._current = None
        self._previous = None
        self._op_runtime["ts"].reset()
        for cons, _ in self._registered_consolidators:
            cons.reset()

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

        # If called from a real Python script file that contains literal config + guarded run,
        # validate through AST parser when workspace_config/catalog/panel aren't overriding.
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
