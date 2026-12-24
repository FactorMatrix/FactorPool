"""FactorPool research Indicator, Consolidator, and decoupled factor computation facade."""

__all__ = [
    "PythonIndicator",
    "IndicatorDataPoint",
    "BaseData",
    "TradeBar",
    "BaseConsolidator",
    "TimePeriodConsolidator",
    "CalendarConsolidator",
    "TradeBarConsolidator",
    "FactorComputeEngine",
    "FactorResult",
    "FrameInput",
    "compute_factor",
    "compute_factor_on_panel",
    "compute_factor_streaming",
    "compute_warmup_bars",
]


def __getattr__(name):
    # Keep the AST-only configuration CLI independent of scientific/native imports.
    if name == "PythonIndicator":
        from .entry import PythonIndicator
        return PythonIndicator
    if name in (
        "BaseConsolidator",
        "TimePeriodConsolidator",
        "CalendarConsolidator",
        "TradeBarConsolidator",
        "TradeBar",
        "BaseData",
        "IndicatorDataPoint",
    ):
        from . import consolidators
        return getattr(consolidators, name)
    if name in (
        "FactorComputeEngine",
        "FactorResult",
        "FrameInput",
        "compute_factor",
        "compute_factor_on_panel",
        "compute_factor_streaming",
        "compute_warmup_bars",
    ):
        from . import factor_engine
        return getattr(factor_engine, name)
    raise AttributeError(name)
