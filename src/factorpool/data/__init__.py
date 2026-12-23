"""Unified FQDB-backed data access layer for FactorPool."""

from .alignment import align_datasets
from .calendar import TradingCalendar, build_intraday_bar_timeline, build_trading_calendar, shift_month_key
from .catalog import DataCatalog
from .errors import ErrorCode, FactorPoolComputeError
from .factor_bridge import load_factor_market
from .fqdb import DatasetMetadata, FqdbAdapter, FqdbSdkAdapter, LocalCatalogV6Adapter, PeriodPackage, create_adapter
from .pit import PitStatementLoader
from .reader import DataReader
from .semantics import FieldMetadata, FieldSemantics, classify_field_semantics

__all__ = [
    "DataCatalog",
    "DataReader",
    "DatasetMetadata",
    "ErrorCode",
    "FactorPoolComputeError",
    "FieldMetadata",
    "FieldSemantics",
    "FqdbAdapter",
    "FqdbSdkAdapter",
    "LocalCatalogV6Adapter",
    "PeriodPackage",
    "PitStatementLoader",
    "TradingCalendar",
    "align_datasets",
    "build_intraday_bar_timeline",
    "build_trading_calendar",
    "classify_field_semantics",
    "create_adapter",
    "load_factor_market",
    "shift_month_key",
]
