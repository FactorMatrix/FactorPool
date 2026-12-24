"""Optional atomic import of daily bars from any DataCatalog source (FQDB or Parquet) into PostgreSQL field-block matrices."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from factorpool.data import DataCatalog, DataReader
from factorpool.data_client.contract import FIELDS, FORMAT, json_bytes

DEFAULT_BAR_DATASET = "cn/stock/base/1d"


@dataclass(frozen=True)
class DatasetImportPlan:
    dataset_id: str
    source_type: str
    snapshot_id: str
    manifest: dict
    symbols: list[str]
    dates: list[str]
    block_days: int
    frame: pd.DataFrame


def scan_daily_dataset(
    catalog_root: str | Path | None = None,
    data_root: str | Path | None = None,
    *,
    parquet_path: str | Path | Sequence[str | Path] | None = None,
    catalog: DataCatalog | None = None,
    dataset_id: str = DEFAULT_BAR_DATASET,
    start_date: str | None = None,
    end_date: str | None = None,
    block_days: int = 64,
) -> DatasetImportPlan:
    """Read daily bars via unified factorpool.data and build a deterministic matrix import plan."""
    if block_days < 1:
        raise ValueError("block_days must be >= 1")
    if catalog is not None:
        cat = catalog
    elif parquet_path is not None:
        cat = DataCatalog(adapter_mode="parquet")
        cat.register_parquet(dataset_id, parquet_path, frequency="1d")
    else:
        cat = DataCatalog(catalog_root=catalog_root, data_root=data_root)

    reader = DataReader(cat)
    meta = cat.get_dataset(dataset_id)
    available = {f.name for f in meta.fields}
    needed = [f for f in ("open", "high", "low", "close", "prev_close", "volume", "amount") if f in available]
    df, _ = reader.read(dataset_id, fields=needed, start_date=start_date, end_date=end_date)
    if df.empty:
        raise ValueError(f"Dataset {dataset_id} contains no daily rows in requested range")

    inst_col = meta.instrument_column or "instrument"
    date_col = meta.date_column or "trading_date"
    work = df.copy()
    work["_date"] = pd.to_datetime(work[date_col]).dt.strftime("%Y-%m-%d")
    work["_symbol"] = work[inst_col].astype(str)
    work = work.drop_duplicates(subset=["_date", "_symbol"], keep="last")
    work = work.sort_values(["_date", "_symbol"], kind="mergesort").reset_index(drop=True)

    dates = sorted(work["_date"].unique().tolist())
    symbols = sorted(work["_symbol"].unique().tolist())

    digest = hashlib.sha256()
    digest.update(json_bytes({"dataset": dataset_id, "dates": dates, "symbols": symbols, "rows": len(work)}))
    source_tag = meta.source_type or "parquet"
    snapshot_id = f"{source_tag}-{digest.hexdigest()[:24]}"
    manifest = {
        "format": FORMAT,
        "source": source_tag,
        "dataset_id": dataset_id,
        "fields": list(FIELDS),
        "block_days": block_days,
        "row_count": int(len(work)),
        "start_date": dates[0],
        "end_date": dates[-1],
    }
    return DatasetImportPlan(
        dataset_id=dataset_id,
        source_type=source_tag,
        snapshot_id=snapshot_id,
        manifest=manifest,
        symbols=symbols,
        dates=dates,
        block_days=block_days,
        frame=work,
    )


def iter_dataset_blocks(plan: DatasetImportPlan) -> Iterator[tuple[int, int, dict[str, np.ndarray]]]:
    """Yield dense (start_index, row_count, field_arrays) blocks from a DatasetImportPlan."""
    sym_idx = {s: i for i, s in enumerate(plan.symbols)}
    n_syms = len(plan.symbols)
    date_groups = {d: grp for d, grp in plan.frame.groupby("_date", sort=False)}

    for start in range(0, len(plan.dates), plan.block_days):
        chunk_dates = plan.dates[start : start + plan.block_days]
        rows = len(chunk_dates)
        arrays: dict[str, np.ndarray] = {
            f: np.full((rows, n_syms), np.nan, dtype="<f8")
            for f in ("open", "high", "low", "close", "prev_close", "volume", "amount")
        }
        present = np.zeros((rows, n_syms), dtype="|u1")
        for r_i, d_str in enumerate(chunk_dates):
            grp = date_groups.get(d_str)
            if grp is None or grp.empty:
                continue
            cols = np.fromiter((sym_idx[s] for s in grp["_symbol"].tolist()), dtype=np.intp, count=len(grp))
            present[r_i, cols] = 1
            for f in arrays:
                if f in grp.columns:
                    arrays[f][r_i, cols] = pd.to_numeric(grp[f], errors="coerce").to_numpy(dtype="<f8")
        arrays["present"] = present
        arrays["member"] = present.copy()
        yield start, rows, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Optionally import daily bars from FQDB or Parquet into PostgreSQL matrices")
    parser.add_argument("--catalog-root", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--parquet-path", default=None)
    parser.add_argument("--dataset", default=DEFAULT_BAR_DATASET)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--block-days", type=int, default=64)
    args = parser.parse_args()
    plan = scan_daily_dataset(
        catalog_root=args.catalog_root,
        data_root=args.data_root,
        parquet_path=args.parquet_path,
        dataset_id=args.dataset,
        start_date=args.start_date,
        end_date=args.end_date,
        block_days=args.block_days,
    )
    print(
        json.dumps(
            {
                "stage": "dataset_scanned",
                "source_type": plan.source_type,
                "snapshot_id": plan.snapshot_id,
                "dataset": plan.dataset_id,
                "dates": len(plan.dates),
                "symbols": len(plan.symbols),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
