"""FactorPool research Indicator, Consolidator, decoupled factor computation, and C++20 backtest facade."""

__all__ = [
    "NativeDataset",
    "NativeSession",
    "Expr",
    "field",
    "const",
    "ts",
    "cs",
    "load_fqdb_parquet_native",
    "attach_fqdb_parquet_field",
    "load_postgres_long_table_native",
    "NativeRedisFPCLCache",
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
    "PreparedMarket",
    "SimulationSession",
    "adjust_window",
    "aggregate_returns",
    "build_trading_day_ids",
    "compute_adjustment",
    "compute_returns",
    "prepare_market",
    "simulate",
    "simulate_batch",
    "run_streaming_simulation",
    "run_unified_simulation",
    "simulate_chunks",
    "simulate_panel",
]


def __getattr__(name):
    if name in ("NativeDataset", "NativeSession", "Expr", "field", "const", "ts", "cs"):
        from . import native_sdk
        return getattr(native_sdk, name)
    if name in ("load_fqdb_parquet_native", "attach_fqdb_parquet_field", "load_postgres_long_table_native", "NativeRedisFPCLCache"):
        from . import native_io
        return getattr(native_io, name)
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
    if name in (
        "PreparedMarket",
        "SimulationSession",
        "adjust_window",
        "aggregate_returns",
        "build_trading_day_ids",
        "compute_adjustment",
        "compute_returns",
        "prepare_market",
        "simulate",
        "simulate_batch",
    ):
        from . import backtest
        return getattr(backtest, name)
    if name in (
        "run_streaming_simulation",
        "run_unified_simulation",
        "simulate_chunks",
        "simulate_panel",
    ):
        from . import multi_freq_engine
        return getattr(multi_freq_engine, name)
    raise AttributeError(name)
