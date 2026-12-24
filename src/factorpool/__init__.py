"""FactorPool research Indicator, Consolidator, and unified execution facade."""

__all__ = [
    "PythonIndicator",
    "IndicatorDataPoint",
    "BaseData",
    "TradeBar",
    "BaseConsolidator",
    "TradeBarConsolidator",
]


def __getattr__(name):
    # Keep the AST-only configuration CLI independent of scientific/native imports.
    if name == "PythonIndicator":
        from .entry import PythonIndicator
        return PythonIndicator
    if name in ("BaseConsolidator", "TradeBarConsolidator", "TradeBar", "BaseData", "IndicatorDataPoint"):
        from . import consolidator
        return getattr(consolidator, name)
    raise AttributeError(name)
