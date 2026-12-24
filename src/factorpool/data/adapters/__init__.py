"""Pluggable data adapters for FactorPool (universal Parquet and optional FreeQuantDB)."""

from .fqdb import FqdbLocalCatalogAdapter, FqdbSdkAdapter, create_fqdb_adapter, sdk_is_available
from .parquet import ParquetDataAdapter

__all__ = [
    "FqdbLocalCatalogAdapter",
    "FqdbSdkAdapter",
    "ParquetDataAdapter",
    "create_fqdb_adapter",
    "sdk_is_available",
]
