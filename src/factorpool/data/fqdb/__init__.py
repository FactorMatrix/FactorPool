"""FQDB adapter layer (SDK-first with Local Catalog v6 fallback)."""

from .adapter import DatasetMetadata, FqdbAdapter, PeriodPackage, create_adapter, infer_dataset_axes
from .local_v6 import LocalCatalogV6Adapter
from .sdk_adapter import FqdbSdkAdapter, sdk_is_available

__all__ = [
    "DatasetMetadata",
    "FqdbAdapter",
    "FqdbSdkAdapter",
    "LocalCatalogV6Adapter",
    "PeriodPackage",
    "create_adapter",
    "infer_dataset_axes",
    "sdk_is_available",
]
