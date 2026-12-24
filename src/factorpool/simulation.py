"""Research Alpha targets; all temporal calculations use the unified C++20 FactorComputeEngine."""
from datetime import date, timedelta

import numpy as np

from .settings import normalize_settings


ALPHA_POLICY = (
    "Shared FT linear decay over valid factor observations, then finite in-pool "
    "NONE/MARKET arithmetic neutralization and L1 normalization; truncation clips "
    "absolute single-name weights without renormalizing, leaving unused gross "
    "unallocated. Finite eligible MARKET constants and zero L1 norm produce "
    "known zero exposure; unavailable cross sections remain invalid. Local research "
    "semantics; official BRAIN numerical parity is unverified."
)
SETTINGS_SCOPE = (
    "Decay, neutralization and truncation transform only Alpha portfolio targets; "
    "raw Indicator IC and factor groups stay unchanged. Settings defaults are "
    "FactorPool research choices, not official BRAIN defaults."
)


def _decayed(factors, members, period):
    """Apply C++20 native ts.decay_linear over valid in-member factor observations."""
    from .data.factor_bridge import FactorPanel
    from .entry import PythonIndicator
    from .factor_engine import FactorComputeEngine

    class LinearDecay(PythonIndicator):
        def __init__(self, period_val):
            super().__init__()
            self.period = int(period_val)
            self.warm_up_period = 1

        def update(self, input):
            self.value = self.ts.decay_linear(input.value, self.period)
            return self.is_ready

    n_t, n_s = factors.shape
    if n_t == 0 or n_s == 0:
        return np.full(factors.shape, np.nan, dtype=np.float64)
    width = len(str(max(0, n_s - 1)))
    symbols = [f"factor-{n:0{width}d}" for n in range(n_s)]
    epoch = date(2000, 1, 1)
    dates = [(epoch + timedelta(days=t)).isoformat() for t in range(n_t)]
    timestamps = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
    masked = np.where(members & np.isfinite(factors), factors, np.nan).astype(np.float64, copy=False)
    panel = FactorPanel(
        timestamps=timestamps,
        dates=dates,
        symbols=symbols,
        fields={"value": masked},
        valid_mask=np.ascontiguousarray(members, dtype=bool),
        signal_mask=np.ones(n_t, dtype=bool),
        frequency="1d",
        start_date=dates[0],
        end_date=dates[-1],
        snapshot_id="",
        datasets_used=["simulation/alpha_decay"],
        source_type="internal",
    )
    engine = FactorComputeEngine(LinearDecay(period))
    res = engine.execute_panel(panel)
    return np.ascontiguousarray(res.values, dtype=np.float64)


def alpha_targets(full_factors, full_membership, settings, *, details=None, trace_indices=(),
                  selection_membership=None, transformed=None):
    """Return contiguous target weights, or None for the existing native Alpha."""
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    settings = normalize_settings(settings, {"universe": settings.get("universe", "fixture")})
    factors = np.asarray(full_factors, dtype=np.float64)
    membership = np.asarray(full_membership, dtype=np.float64)
    if factors.ndim != 2 or membership.shape != factors.shape:
        raise ValueError("Alpha factors and membership must have the same date x symbol shape")
    period, neutralization, cap = settings["decay"], settings["neutralization"], settings["truncation"]
    if period <= 1 and neutralization == "MARKET" and cap == 0:
        return None
    members = np.isfinite(membership) & (membership > 0)
    if transformed is None:
        transformed = _decayed(factors, members, period) if period > 1 else factors
    else:
        transformed = np.asarray(transformed, dtype=np.float64)
        if transformed.shape != factors.shape:
            raise ValueError("Transformed Alpha factors have different axes")
    if selection_membership is not None:
        selection = np.asarray(selection_membership, dtype=bool)
        if selection.shape != factors.shape:
            raise ValueError("Alpha selection membership has different axes")
        membership = np.ascontiguousarray(members & selection)
    try:
        from . import _factorpool_native
    except ImportError:
        import _factorpool_native
    requested = list(dict.fromkeys(int(index) for index in trace_indices)) if details is not None else []
    result = _factorpool_native.alpha_targets(
        np.ascontiguousarray(transformed), np.ascontiguousarray(membership),
        neutralization, cap, requested, details is not None,
        np.ascontiguousarray(members) if selection_membership is not None else None)
    if details is not None:
        details.update(
            trace={index: dict(decayed=transformed[index].copy(), neutralized=values)
                   for index, values in result['neutralized'].items()},
            constraints=result['constraints'])
    return result['targets']
