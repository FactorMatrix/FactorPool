"""Bridge from unified factorpool.data (FQDB or standalone Parquet) to FactorPool's factor & backtest engine."""

from __future__ import annotations

from datetime import date
import hashlib
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .calendar import build_trading_calendar
from .catalog import DataCatalog
from .reader import DataReader

DEFAULT_BAR_DATASET = "cn/stock/base/1d"
_OHLCV_FIELDS = ("open", "high", "low", "close", "prev_close", "volume", "amount")


def load_factor_market(
    data: dict[str, Any],
    warmup: int,
    future: int,
    *,
    catalog: DataCatalog | None = None,
    fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load daily bars from any DataCatalog source (FQDB or standalone Parquet) for FactorMatrix/runner."""
    dataset_id = str(data.get("dataset") or DEFAULT_BAR_DATASET)
    first = date.fromisoformat(str(data["factor_start"])).isoformat()
    last = date.fromisoformat(str(data["factor_end"])).isoformat()
    if last < first:
        raise ValueError("End precedes start")

    if catalog is not None:
        cat = catalog
    elif data.get("parquet_path") is not None:
        cat = DataCatalog(adapter_mode="parquet")
        cat.register_parquet(
            dataset_id,
            data["parquet_path"],
            frequency=str(data.get("frequency") or "1d"),
            market=str(data.get("market") or "custom"),
            asset=str(data.get("asset") or "stock"),
            category=str(data.get("category") or "base"),
        )
    else:
        cat = DataCatalog(
            catalog_root=data.get("catalog_root"),
            data_root=data.get("data_root"),
        )

    reader = DataReader(cat)
    calendar = build_trading_calendar(cat.trading_days(dataset_id))
    expanded_start = calendar.expand_start_date(first, max(1, warmup), frequency="1d")
    expanded_end = last
    if future > 0:
        end_dt = date.fromisoformat(last)
        expanded_end = (pd.Timestamp(end_dt) + pd.Timedelta(days=int(future * 2.2) + 15)).strftime("%Y-%m-%d")

    dataset_meta = cat.get_dataset(dataset_id)
    available_names = {f.name for f in dataset_meta.fields}
    requested = list(fields) if fields is not None else [f for f in _OHLCV_FIELDS if f in available_names]
    needed_fields = [f for f in dict.fromkeys([*requested, "close", "prev_close", "volume"]) if f in available_names]

    universe = data.get("universe")
    instruments = None if universe in (None, "all_a_dynamic") else list(universe)

    df, meta = reader.read(
        dataset_id,
        fields=needed_fields,
        instruments=instruments,
        start_date=expanded_start,
        end_date=expanded_end,
    )
    if df.empty:
        raise ValueError(f"No market observations in requested range [{first}, {last}] for dataset {dataset_id}")

    inst_col = meta.instrument_column or "instrument"
    date_col = meta.date_column or "trading_date"
    df = df.copy()
    df["_date_str"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    df["_inst_str"] = df[inst_col].astype(str)
    df = df.sort_values(["_date_str", "_inst_str"], kind="mergesort")

    all_dates = sorted(df["_date_str"].unique().tolist())
    all_symbols = sorted(df["_inst_str"].unique().tolist())
    if not any(first <= d <= last for d in all_dates):
        raise ValueError("No market dates in requested range")

    frames: list[dict[str, Any]] = []
    grouped = df.groupby("_date_str", sort=True)
    for session_idx, d_str in enumerate(all_dates):
        sub = grouped.get_group(d_str)
        rows: dict[str, dict[str, float]] = {}
        day_symbols: list[str] = []
        for rec in sub.to_dict(orient="records"):
            sym = rec["_inst_str"]
            day_symbols.append(sym)
            row_dict: dict[str, float] = {}
            for col in needed_fields:
                val = rec.get(col)
                row_dict[col] = float(val) if val is not None and not pd.isna(val) else float(np.nan)
            if "close" in row_dict and "value" not in row_dict:
                row_dict["value"] = row_dict["close"]
            rows[sym] = row_dict
        frames.append(
            {
                "date": d_str,
                "session_index": session_idx,
                "symbols": day_symbols,
                "rows": rows,
            }
        )

    digest = hashlib.sha256(
        f"{dataset_id}|{all_dates[0]}|{all_dates[-1]}|{len(all_symbols)}|{len(all_dates)}".encode()
    ).hexdigest()[:16]
    source_tag = meta.source_type or "parquet"
    return {
        "provider": str(data.get("provider") or source_tag),
        "source_type": source_tag,
        "dataset": dataset_id,
        "adjustment": str(data.get("adjustment") or "raw"),
        "symbols": all_symbols,
        "frames": frames,
        "snapshot_id": f"{source_tag}-{dataset_id.replace('/', '-')}-{digest}",
        "synthetic": False,
    }
