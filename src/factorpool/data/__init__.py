"""Unified vendor-agnostic data access layer for FactorPool."""

from .adapter import (
    AUTO_AXIS,
    CompositeDataAdapter,
    DataAdapter,
    DatasetMetadata,
    ParquetDatasetConfig,
    PeriodPackage,
    infer_dataset_axes,
)
from .adapters import (
    FqdbLocalCatalogAdapter,
    FqdbSdkAdapter,
    ParquetDataAdapter,
    create_fqdb_adapter,
    sdk_is_available,
)
from .alignment import align_datasets
from .calendar import TradingCalendar, build_intraday_bar_timeline, build_trading_calendar, shift_month_key
from .catalog import DataCatalog
from .errors import ErrorCode, FactorPoolComputeError
from .factor_bridge import load_factor_market
from .pit import PitStatementLoader
from .reader import DataReader
from .semantics import FieldMetadata, FieldSemantics, classify_field_semantics

__all__ = [
    "AUTO_AXIS",
    "CompositeDataAdapter",
    "DataAdapter",
    "DataCatalog",
    "DataReader",
    "DatasetMetadata",
    "ErrorCode",
    "FactorPoolComputeError",
    "FieldMetadata",
    "FieldSemantics",
    "FqdbLocalCatalogAdapter",
    "FqdbSdkAdapter",
    "ParquetDataAdapter",
    "ParquetDatasetConfig",
    "PeriodPackage",
    "PitStatementLoader",
    "TradingCalendar",
    "align_datasets",
    "build_intraday_bar_timeline",
    "build_trading_calendar",
    "classify_field_semantics",
    "create_fqdb_adapter",
    "infer_dataset_axes",
    "load_factor_market",
    "sdk_is_available",
    "shift_month_key",
]
