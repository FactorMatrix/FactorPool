"""Bridge from unified factorpool.data (FQDB or standalone Parquet) to FactorPool's Indicator & Simulation engine.

Supports:
- Arbitrary registered datasets & fields via config.data.fields ("alias": "dataset_id/field")
- Both FQDB Catalog datasets and custom local Parquet datasets
- Daily (1d) and intraday (1m, 5m, 15m, 30m, 60m) frequencies
- Multi-dataset alignment (same-frequency, lower-frequency backward as-of, macro, static)
- Point-in-Time (PIT) financial/event datasets with zero lookahead
- Automatic warmup lookback across daily and minute frequencies
- Optional date-chunked streaming for large intraday histories
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import math
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from .adapter import AUTO_AXIS, DatasetMetadata
from .alignment import align_datasets
from .calendar import (
    MarketSessionProfile,
    build_trading_calendar,
    get_market_session_profile,
)
from .catalog import DataCatalog
from .pit import PitStatementLoader
from .reader import DataReader

DEFAULT_BAR_DATASET = "cn/stock/base/1d"
_OHLCV_FIELDS = ("open", "high", "low", "close", "prev_close", "volume", "amount")

_BARS_PER_DAY: dict[str, int] = {
    "1d": 1,
    "60m": 4,
    "30m": 8,
    "15m": 16,
    "5m": 48,
    "1m": 240,
}


@dataclass(frozen=True)
class FieldBinding:
    alias: str
    dataset_id: str
    field_name: str


@dataclass
class DailyAuxData:
    """Daily auxiliary market data (prev_close + historical close) aligned to panel symbols.

    Used strictly by the C++20 returns and dynamic forward adjustment kernels;
    today's daily OHLCV is NEVER exposed into intraday factor fields.
    """

    dates: list[str]  # YYYY-MM-DD, len D
    trading_day_ids: np.ndarray  # int64 (YYYYMMDD), shape (D,)
    symbols: list[str]  # len N (matches FactorPanel.symbols)
    close: np.ndarray  # float64, shape (D, N)
    prev_close: np.ndarray  # float64, shape (D, N)
    volume: np.ndarray | None = None  # float64, shape (D, N)
    amount: np.ndarray | None = None  # float64, shape (D, N)
    dataset_id: str = ""


@dataclass
class FactorPanel:
    """Vectorized (T, N) aligned multi-field panel ready for Indicator & Simulation execution."""

    timestamps: np.ndarray  # datetime64[ns], shape (T,)
    dates: list[str]  # YYYY-MM-DD per timestamp (trading day), len T
    symbols: list[str]  # sorted unique symbols, len N
    fields: dict[str, np.ndarray]  # alias -> float64 array (T, N)
    valid_mask: np.ndarray  # bool array (T, N), True where primary bar exists
    signal_mask: np.ndarray  # bool array (T,), True where start_date <= date <= end_date
    frequency: str
    start_date: str
    end_date: str
    snapshot_id: str
    datasets_used: list[str]
    source_type: str = "catalog"
    trading_day_ids: np.ndarray | None = None  # int64 (YYYYMMDD), shape (T,)
    daily_aux: DailyAuxData | None = None

    @property
    def n_times(self) -> int:
        return int(len(self.timestamps))

    @property
    def n_symbols(self) -> int:
        return int(len(self.symbols))


def parse_field_bindings(fields_map: dict[str, str]) -> list[FieldBinding]:
    """Parse config.data.fields mapping {'alias': 'dataset_id/field_name'}."""
    bindings: list[FieldBinding] = []
    for alias, ref in fields_map.items():
        if not isinstance(ref, str) or "/" not in ref:
            raise ValueError(f"Invalid field reference for '{alias}': {ref!r}")
        dataset_id, field_name = ref.rsplit("/", 1)
        dataset_id, field_name = dataset_id.strip(), field_name.strip()
        if not dataset_id or not field_name:
            raise ValueError(f"Invalid field reference for '{alias}': {ref!r}")
        bindings.append(FieldBinding(alias=alias, dataset_id=dataset_id, field_name=field_name))
    return bindings


def _axis_arg(spec: dict[str, Any], key: str) -> str | None:
    return spec[key] if key in spec else AUTO_AXIS


def build_catalog_from_config(
    data: dict[str, Any],
    *,
    catalog: DataCatalog | None = None,
) -> DataCatalog:
    """Create or reuse a DataCatalog, registering any inline custom Parquet datasets."""
    if catalog is not None:
        cat = catalog
    elif data.get("parquet_path") is not None:
        cat = DataCatalog(adapter_mode="parquet")
        dataset_id = str(data.get("dataset") or DEFAULT_BAR_DATASET)
        cat.register_parquet(
            dataset_id,
            data["parquet_path"],
            frequency=str(data.get("frequency") or "1d"),
            market=str(data.get("market") or "custom"),
            asset=str(data.get("asset") or "stock"),
            category=str(data.get("category") or "base"),
            instrument_column=_axis_arg(data, "instrument_column"),
            time_column=_axis_arg(data, "time_column"),
            date_column=_axis_arg(data, "date_column"),
            disclosed_column=_axis_arg(data, "disclosed_column"),
            report_period_column=_axis_arg(data, "report_period_column"),
            is_financial=data.get("is_financial"),
            is_event=data.get("is_event"),
            is_intraday=data.get("is_intraday"),
            partitioning=data.get("partitioning", "hive"),
            date_encoding=data.get("date_encoding"),
            field_semantics=data.get("field_semantics"),
            reference_dataset_id=data.get("reference_dataset_id") or data.get("daily_reference_dataset"),
        )
    else:
        cat = DataCatalog(
            catalog_root=data.get("catalog_root"),
            data_root=data.get("data_root"),
        )

    for ds_spec in data.get("datasets") or ():
        if isinstance(ds_spec, dict) and ds_spec.get("dataset_id") and ds_spec.get("path"):
            ds_id = str(ds_spec["dataset_id"])
            if not cat.has_dataset(ds_id):
                cat.register_parquet(
                    ds_id,
                    ds_spec["path"],
                    frequency=str(ds_spec.get("frequency") or "1d"),
                    market=str(ds_spec.get("market") or "custom"),
                    asset=str(ds_spec.get("asset") or "stock"),
                    category=str(ds_spec.get("category") or "custom"),
                    instrument_column=_axis_arg(ds_spec, "instrument_column"),
                    time_column=_axis_arg(ds_spec, "time_column"),
                    date_column=_axis_arg(ds_spec, "date_column"),
                    disclosed_column=_axis_arg(ds_spec, "disclosed_column"),
                    report_period_column=_axis_arg(ds_spec, "report_period_column"),
                    is_financial=ds_spec.get("is_financial"),
                    is_event=ds_spec.get("is_event"),
                    is_intraday=ds_spec.get("is_intraday"),
                    partitioning=ds_spec.get("partitioning", "hive"),
                    date_encoding=ds_spec.get("date_encoding"),
                    field_semantics=ds_spec.get("field_semantics"),
                    reference_dataset_id=ds_spec.get("reference_dataset_id") or ds_spec.get("daily_reference_dataset"),
                )
    return cat


def _bars_to_trading_days(bars: int, frequency: str) -> int:
    if bars <= 0:
        return 0
    per_day = _BARS_PER_DAY.get(frequency, 1)
    return max(1, int(math.ceil(bars / per_day)))


def _expand_window(
    cat: DataCatalog,
    primary_dataset: str,
    first: str,
    last: str,
    frequency: str,
    warmup_bars: int,
    future_bars: int,
) -> tuple[str, str]:
    warmup_days = _bars_to_trading_days(warmup_bars, frequency)
    future_days = _bars_to_trading_days(future_bars, frequency)

    try:
        tdays = cat.trading_days(primary_dataset)
    except Exception:
        tdays = []

    if tdays:
        cal = build_trading_calendar(tdays)
        expanded_start = cal.expand_start_date(first, max(0, warmup_days), frequency="1d") if warmup_days > 0 else first
    else:
        if warmup_days > 0:
            expanded_start = (date.fromisoformat(first) - timedelta(days=int(warmup_days * 1.8) + 10)).isoformat()
        else:
            expanded_start = first

    if future_days > 0:
        expanded_end = (date.fromisoformat(last) + timedelta(days=int(future_days * 2.2) + 15)).isoformat()
    else:
        expanded_end = last
    return expanded_start, expanded_end


def _extract_timestamp_series(df: pd.DataFrame, meta: DatasetMetadata, frequency: str) -> pd.Series:
    """Normalize the dataset's time column into pandas Timestamp."""
    for candidate in (meta.date_column, "datetime", "timestamp", "bar_time", "trading_date", "date"):
        if candidate and candidate in df.columns:
            ts = pd.to_datetime(df[candidate])
            # For daily datasets stored as pure dates, keep midnight timestamps (clean date equality)
            if frequency == "1d":
                return ts.dt.normalize()
            return ts
    raise ValueError(f"Dataset '{meta.dataset_id}' has no recognizable time/date column")


def _choose_primary_dataset(
    bindings: list[FieldBinding],
    cat: DataCatalog,
    frequency: str,
) -> str:
    """Select the primary bar dataset matching target frequency (preferring one with 'close')."""
    if not bindings:
        candidate = f"cn/stock/base/{frequency}"
        if cat.has_dataset(candidate):
            return candidate
        return DEFAULT_BAR_DATASET

    # Prefer dataset matching target frequency and providing 'close'
    freq_matches = []
    for b in bindings:
        meta = cat.get_dataset(b.dataset_id)
        if meta.frequency == frequency:
            if b.alias == "close" or b.field_name == "close":
                return b.dataset_id
            freq_matches.append(b.dataset_id)
    if freq_matches:
        return freq_matches[0]
    for b in bindings:
        if b.alias == "close" or b.field_name == "close":
            return b.dataset_id
    return bindings[0].dataset_id


def _merge_secondary_dataset(
    base_df: pd.DataFrame,
    sec_df: pd.DataFrame,
    sec_meta: DatasetMetadata,
    sec_bindings: list[FieldBinding],
    primary_freq: str,
    *,
    session_profile: MarketSessionProfile | None = None,
    availability_time: str | None = None,
) -> pd.DataFrame:
    """Align a secondary dataset onto base_df (_ts, _date_str, _inst_str) without lookahead."""
    rename_map = {b.field_name: b.alias for b in sec_bindings}
    keep_cols = list(dict.fromkeys(b.field_name for b in sec_bindings))

    if sec_df.empty:
        out = base_df.copy()
        for alias in rename_map.values():
            out[alias] = np.nan
        return out

    has_inst = bool(sec_meta.instrument_column and sec_meta.instrument_column in sec_df.columns)
    has_pit = bool(
        sec_meta.disclosed_column
        and sec_meta.report_period_column
        and sec_meta.disclosed_column in sec_df.columns
        and sec_meta.report_period_column in sec_df.columns
    )
    has_time = bool(sec_meta.date_column and sec_meta.date_column in sec_df.columns)

    # Case 1: PIT financial/event dataset (strictly disclosed_dt <= bar_time)
    if has_pit:
        work = sec_df.copy()
        if "is_comparative" in work.columns:
            work = work[work["is_comparative"].fillna(False) == False]  # noqa: E712
        work["_disclosed_ts"] = pd.to_datetime(work[sec_meta.disclosed_column], errors="coerce")
        work["_report_ts"] = pd.to_datetime(work[sec_meta.report_period_column], errors="coerce")
        work = work.dropna(subset=["_disclosed_ts", "_report_ts"])
        if primary_freq != "1d" and not work.empty:
            prof = session_profile or get_market_session_profile(None)
            avail_t = availability_time or prof.daily_close_time
            if isinstance(avail_t, str):
                parts = [int(x) for x in avail_t.strip().split(":")]
                delta = pd.Timedelta(
                    hours=parts[0],
                    minutes=parts[1] if len(parts) > 1 else 0,
                    seconds=parts[2] if len(parts) > 2 else 0,
                )
            else:
                delta = pd.Timedelta(hours=avail_t.hour, minutes=avail_t.minute, seconds=avail_t.second)
            date_only = work["_disclosed_ts"] == work["_disclosed_ts"].dt.normalize()
            if date_only.any():
                work.loc[date_only, "_disclosed_ts"] = work.loc[date_only, "_disclosed_ts"] + delta
        if has_inst:
            work["_inst_str"] = work[sec_meta.instrument_column].astype(str)
            sort_cols = ["_inst_str", "_disclosed_ts", "_report_ts"]
        else:
            sort_cols = ["_disclosed_ts", "_report_ts"]
        if "version_id" in work.columns:
            sort_cols.append("version_id")
        work = work.sort_values(sort_cols, kind="mergesort")
        dedup_keys = ["_inst_str", "_disclosed_ts"] if has_inst else ["_disclosed_ts"]
        work = work.drop_duplicates(subset=dedup_keys, keep="last")
        cols = (["_inst_str"] if has_inst else []) + ["_disclosed_ts"] + keep_cols
        work = work[cols].rename(columns=rename_map)

        # merge_asof requires global sort by on-key
        left = base_df.sort_values("_ts", kind="mergesort")
        right = work.sort_values("_disclosed_ts", kind="mergesort")
        if has_inst:
            merged = pd.merge_asof(
                left,
                right,
                left_on="_ts",
                right_on="_disclosed_ts",
                by="_inst_str",
                direction="backward",
            )
        else:
            merged = pd.merge_asof(
                left,
                right,
                left_on="_ts",
                right_on="_disclosed_ts",
                direction="backward",
            )
        merged = merged.drop(columns=["_disclosed_ts"], errors="ignore")
        return merged.sort_values(["_ts", "_inst_str"], kind="mergesort").reset_index(drop=True)

    # Case 2: Static dataset (no time column, instrument only)
    if not has_time and has_inst:
        work = sec_df[[sec_meta.instrument_column] + keep_cols].copy()
        work["_inst_str"] = work[sec_meta.instrument_column].astype(str)
        work = work.drop(columns=[sec_meta.instrument_column]).rename(columns=rename_map)
        return align_datasets(
            base_df,
            work,
            join_keys=["_inst_str"],
            how="left",
            right_dataset=sec_meta.dataset_id,
        )

    # Case 3: Macro / market-wide time series (no instrument column, has time column)
    if has_time and not has_inst:
        work = sec_df[[sec_meta.date_column] + keep_cols].copy()
        work["_sec_ts"] = pd.to_datetime(work[sec_meta.date_column])
        if sec_meta.frequency == "1d" and primary_freq != "1d":
            prof = session_profile or get_market_session_profile(None)
            avail_t = availability_time or prof.daily_close_time
            if isinstance(avail_t, str):
                parts = [int(x) for x in avail_t.strip().split(":")]
                delta = pd.Timedelta(hours=parts[0], minutes=parts[1] if len(parts) > 1 else 0, seconds=parts[2] if len(parts) > 2 else 0)
            else:
                delta = pd.Timedelta(hours=avail_t.hour, minutes=avail_t.minute, seconds=avail_t.second)
            work["_sec_ts"] = work["_sec_ts"].dt.normalize() + delta
        elif primary_freq == "1d":
            work["_sec_ts"] = work["_sec_ts"].dt.normalize()
        work = work.drop(columns=[sec_meta.date_column]).rename(columns=rename_map)
        work = work.sort_values("_sec_ts", kind="mergesort").drop_duplicates(subset=["_sec_ts"], keep="last")
        left = base_df.sort_values("_ts", kind="mergesort")
        merged = pd.merge_asof(
            left, work, left_on="_ts", right_on="_sec_ts", direction="backward"
        )
        merged = merged.drop(columns=["_sec_ts"], errors="ignore")
        return merged.sort_values(["_ts", "_inst_str"], kind="mergesort").reset_index(drop=True)

    # Case 4: Same-frequency panel dataset (exact timestamp + instrument join)
    work = sec_df[[sec_meta.instrument_column, sec_meta.date_column] + keep_cols].copy()
    work["_inst_str"] = work[sec_meta.instrument_column].astype(str)
    work["_sec_ts"] = pd.to_datetime(work[sec_meta.date_column])
    work = work.drop(columns=[sec_meta.instrument_column, sec_meta.date_column]).rename(columns=rename_map)

    if sec_meta.frequency == primary_freq:
        if primary_freq == "1d":
            work["_ts"] = work["_sec_ts"].dt.normalize()
        else:
            work["_ts"] = work["_sec_ts"]
        work = work.drop(columns=["_sec_ts"])
        return align_datasets(
            base_df,
            work,
            join_keys=["_ts", "_inst_str"],
            how="left",
            right_dataset=sec_meta.dataset_id,
        )

    # Case 5: Cross-frequency panel dataset (e.g., daily indicator joined onto 1m bars -> backward as-of)
    if sec_meta.frequency == "1d" and primary_freq != "1d":
        prof = session_profile or get_market_session_profile(None)
        avail_t = availability_time or prof.daily_close_time
        if isinstance(avail_t, str):
            parts = [int(x) for x in avail_t.strip().split(":")]
            delta = pd.Timedelta(hours=parts[0], minutes=parts[1] if len(parts) > 1 else 0, seconds=parts[2] if len(parts) > 2 else 0)
        else:
            delta = pd.Timedelta(hours=avail_t.hour, minutes=avail_t.minute, seconds=avail_t.second)
        work["_sec_ts"] = work["_sec_ts"].dt.normalize() + delta
    work = work.sort_values(["_sec_ts", "_inst_str"], kind="mergesort")
    work = work.drop_duplicates(subset=["_inst_str", "_sec_ts"], keep="last")
    left = base_df.sort_values("_ts", kind="mergesort")
    right = work.sort_values("_sec_ts", kind="mergesort")
    merged = pd.merge_asof(
        left,
        right,
        left_on="_ts",
        right_on="_sec_ts",
        by="_inst_str",
        direction="backward",
    )
    merged = merged.drop(columns=["_sec_ts"], errors="ignore")
    return merged.sort_values(["_ts", "_inst_str"], kind="mergesort").reset_index(drop=True)



def _locate_daily_reference_dataset(
    cat: DataCatalog,
    primary_ds: str,
    primary_meta: DatasetMetadata,
    data: dict[str, Any],
    frequency: str,
) -> str | None:
    """Auto-locate the corresponding daily reference dataset for intraday prev_close & adjustment."""
    explicit = (
        data.get("daily_reference_dataset")
        or data.get("reference_dataset")
        or getattr(primary_meta, "reference_dataset_id", None)
    )
    if explicit and cat.has_dataset(str(explicit)):
        return str(explicit)

    candidates: list[str] = []
    suffix = f"/{frequency}"
    if primary_ds.endswith(suffix):
        candidates.append(primary_ds[: -len(suffix)] + "/1d")
    if primary_meta.market and primary_meta.asset:
        candidates.append(f"{primary_meta.market}/{primary_meta.asset}/base/1d")
        if primary_meta.category:
            candidates.append(f"{primary_meta.market}/{primary_meta.asset}/{primary_meta.category}/1d")
    for cand in candidates:
        if cand != primary_ds and cat.has_dataset(cand):
            return cand
    return None


def _build_daily_aux_from_df(
    daily_df: pd.DataFrame,
    daily_meta: DatasetMetadata,
    unique_syms: list[str],
) -> DailyAuxData | None:
    if daily_df.empty:
        return None
    d_inst_col = daily_meta.instrument_column or "instrument"
    d_ts = _extract_timestamp_series(daily_df, daily_meta, "1d")
    d_dates_series = d_ts.dt.strftime("%Y-%m-%d")
    d_work = pd.DataFrame({
        "_d_str": d_dates_series,
        "_inst_str": daily_df[d_inst_col].astype(str),
    })
    for col in ("close", "prev_close", "volume", "amount"):
        if col in daily_df.columns:
            d_work[col] = pd.to_numeric(daily_df[col], errors="coerce")
    if "close" not in d_work.columns and "prev_close" not in d_work.columns:
        return None
    d_work = d_work.sort_values(["_d_str", "_inst_str"], kind="mergesort").drop_duplicates(
        subset=["_d_str", "_inst_str"], keep="last"
    )
    sym_to_idx = {s: i for i, s in enumerate(unique_syms)}
    d_work["_s_idx"] = d_work["_inst_str"].map(sym_to_idx)
    d_work = d_work.dropna(subset=["_s_idx"])
    if d_work.empty:
        return None
    d_cat = pd.Categorical(d_work["_d_str"])
    d_dates = [str(x) for x in d_cat.categories.tolist()]
    d_codes = d_cat.codes
    s_codes = d_work["_s_idx"].to_numpy(dtype=np.int64)
    n_d, n_s = len(d_dates), len(unique_syms)
    d_ids = np.array([int(d.replace("-", "")) for d in d_dates], dtype=np.int64)

    def _fill(col_name: str) -> np.ndarray:
        arr = np.full((n_d, n_s), np.nan, dtype=np.float64)
        if col_name in d_work.columns:
            arr[d_codes, s_codes] = d_work[col_name].to_numpy(dtype=np.float64)
        return arr

    return DailyAuxData(
        dates=d_dates,
        trading_day_ids=d_ids,
        symbols=list(unique_syms),
        close=_fill("close"),
        prev_close=_fill("prev_close"),
        volume=_fill("volume") if "volume" in d_work.columns else None,
        amount=_fill("amount") if "amount" in d_work.columns else None,
        dataset_id=daily_meta.dataset_id,
    )


def load_factor_panel(
    settings: dict[str, Any],
    data: dict[str, Any],
    warmup_bars: int = 0,
    future_bars: int = 0,
    *,
    catalog: DataCatalog | None = None,
    fixed_symbols: Sequence[str] | None = None,
) -> FactorPanel:
    """Load an aligned multi-dataset, multi-frequency FactorPanel for Indicator & Simulation."""
    frequency = str(settings.get("frequency") or data.get("frequency") or "1d")
    first = date.fromisoformat(str(settings.get("start_date") or data["factor_start"])).isoformat()
    last = date.fromisoformat(str(settings.get("end_date") or data["factor_end"])).isoformat()
    if last < first:
        raise ValueError("End precedes start")

    cat = build_catalog_from_config(data, catalog=catalog)
    reader = DataReader(cat)

    raw_fields = dict(data.get("fields") or {})
    bindings = parse_field_bindings(raw_fields)
    primary_ds = _choose_primary_dataset(bindings, cat, frequency)

    # Validate every referenced dataset & field upfront
    primary_meta = cat.get_dataset(primary_ds)
    primary_available = {f.name for f in primary_meta.fields}
    if not bindings:
        default_cols = [f for f in _OHLCV_FIELDS if f in primary_available]
        bindings = [FieldBinding(alias=c, dataset_id=primary_ds, field_name=c) for c in default_cols]
    else:
        for b in bindings:
            ds_meta = cat.get_dataset(b.dataset_id)
            ds_fields = {f.name for f in ds_meta.fields}
            if b.field_name not in ds_fields:
                raise ValueError(
                    f"Field '{b.field_name}' not found in dataset '{b.dataset_id}' "
                    f"(available: {', '.join(sorted(ds_fields))})"
                )

    expanded_start, expanded_end = _expand_window(
        cat, primary_ds, first, last, frequency, warmup_bars, future_bars
    )

    universe = settings.get("universe", data.get("universe"))
    instruments = None if universe in (None, "ALL_A", "all_a_dynamic", "fixture") else list(universe)

    # Group bindings by dataset
    by_dataset: dict[str, list[FieldBinding]] = {}
    for b in bindings:
        by_dataset.setdefault(b.dataset_id, []).append(b)

    primary_bindings = by_dataset.get(primary_ds, [])
    primary_field_names = list(dict.fromkeys(b.field_name for b in primary_bindings))
    # Always include valuation/return fields from primary dataset if available
    eval_auto_fields = [
        f for f in ("close", "prev_close", "volume", "amount")
        if f in primary_available and f not in primary_field_names
    ]
    read_primary_fields = primary_field_names + eval_auto_fields

    read_end = f"{expanded_end} 23:59:59" if frequency != "1d" else expanded_end
    primary_df, primary_meta = reader.read(
        primary_ds,
        fields=read_primary_fields,
        instruments=instruments,
        start_date=expanded_start,
        end_date=read_end,
    )
    if primary_df.empty:
        raise ValueError(
            f"No market observations in requested range [{first}, {last}] for dataset '{primary_ds}'"
        )

    inst_col = primary_meta.instrument_column or "instrument"
    work = primary_df.copy()
    work["_ts"] = _extract_timestamp_series(work, primary_meta, frequency)
    work["_date_str"] = work["_ts"].dt.strftime("%Y-%m-%d")
    work["_inst_str"] = work[inst_col].astype(str)

    # Map primary fields to aliases (handle alias != field_name or multiple aliases to same field)
    base_cols = ["_ts", "_date_str", "_inst_str"]
    aligned = work[base_cols].copy()
    for b in primary_bindings:
        aligned[b.alias] = pd.to_numeric(work[b.field_name], errors="coerce")
    for auto_col in ("close", "prev_close", "volume", "amount"):
        if auto_col not in aligned.columns and auto_col in work.columns:
            aligned[auto_col] = pd.to_numeric(work[auto_col], errors="coerce")
    aligned = aligned.sort_values(["_ts", "_inst_str"], kind="mergesort").drop_duplicates(
        subset=["_ts", "_inst_str"], keep="last"
    ).reset_index(drop=True)

    # Merge secondary datasets
    pit_loader = PitStatementLoader(reader)
    datasets_used = [primary_ds]
    for sec_ds, sec_bindings in by_dataset.items():
        if sec_ds == primary_ds:
            continue
        datasets_used.append(sec_ds)
        sec_meta = cat.get_dataset(sec_ds)
        sec_fields = list(dict.fromkeys(b.field_name for b in sec_bindings))
        if sec_meta.disclosed_column and sec_meta.report_period_column:
            # Load PIT statements with generous history lookback (2 years prior)
            pit_start = (date.fromisoformat(expanded_start) - timedelta(days=730)).isoformat()
            sec_df, sec_meta = pit_loader.load_statements(
                sec_ds,
                fields=sec_fields,
                instruments=instruments,
                history_start_date=pit_start,
                end_date=expanded_end,
            )
        else:
            sec_start = (date.fromisoformat(expanded_start) - timedelta(days=15)).isoformat()
            sec_df, sec_meta = reader.read(
                sec_ds,
                fields=sec_fields,
                instruments=instruments,
                start_date=sec_start,
                end_date=expanded_end,
            )
        market_profile = get_market_session_profile(data.get("market") or settings.get("market") or settings.get("region"))
        avail_override = data.get("daily_availability_time") or settings.get("daily_availability_time")
        aligned = _merge_secondary_dataset(
            aligned,
            sec_df,
            sec_meta,
            sec_bindings,
            frequency,
            session_profile=market_profile,
            availability_time=avail_override,
        )

    # Build vectorized (T, N) matrices via categorical index mapping (fast, no pivot overhead)
    if fixed_symbols is not None:
        fixed_list = [str(s) for s in fixed_symbols]
        sym_cat_raw = pd.Categorical(aligned["_inst_str"], categories=fixed_list)
        keep_sym = sym_cat_raw.codes >= 0
        if not bool(keep_sym.all()):
            aligned = aligned.loc[keep_sym].reset_index(drop=True)
        ts_cat = pd.Categorical(aligned["_ts"])
        sym_cat = pd.Categorical(aligned["_inst_str"], categories=fixed_list)
        unique_syms = fixed_list
    else:
        ts_cat = pd.Categorical(aligned["_ts"])
        sym_cat = pd.Categorical(aligned["_inst_str"])
        unique_syms = sym_cat.categories.astype(str).tolist()
    unique_ts = ts_cat.categories.to_numpy(dtype="datetime64[ns]")

    # Formal trading-day mapping (supports explicit trading_day column & futures night sessions)
    from ..backtest import build_trading_day_ids

    raw_market = data.get("market") or settings.get("market") or settings.get("region")
    if not raw_market and primary_meta.market and str(primary_meta.market).lower() != "custom":
        raw_market = primary_meta.market
    try:
        market_profile = get_market_session_profile(raw_market)
    except ValueError:
        market_profile = get_market_session_profile(None)
    daily_ref_ds = (
        _locate_daily_reference_dataset(cat, primary_ds, primary_meta, data, frequency)
        if frequency != "1d"
        else None
    )
    night_sess = next((s for s in market_profile.sessions if s.crosses_midnight), None)
    if frequency != "1d" and night_sess is not None:
        cal_days: list[str] = []
        for cal_ds in (daily_ref_ds, primary_ds):
            if cal_ds:
                try:
                    cal_days = cat.trading_days(cal_ds)
                    if cal_days:
                        break
                except Exception:
                    pass
        trading_day_ids, day_labels = build_trading_day_ids(
            timestamps=unique_ts,
            night_session_start_hour=night_sess.start.hour,
            night_session_end_hour=night_sess.end.hour + 1,
            trading_calendar=cal_days or None,
        )
        dates_list = list(day_labels)
    else:
        dates_list = [str(pd.Timestamp(t).strftime("%Y-%m-%d")) for t in unique_ts]
        trading_day_ids = np.array([int(d.replace("-", "")) for d in dates_list], dtype=np.int64)

    signal_mask = np.array([(first <= d <= last) for d in dates_list], dtype=bool)
    if not bool(signal_mask.any()):
        raise ValueError(f"No market timestamps in requested range [{first}, {last}]")

    t_codes = ts_cat.codes
    s_codes = sym_cat.codes
    n_t, n_s = len(unique_ts), len(unique_syms)

    valid_mask = np.zeros((n_t, n_s), dtype=bool)
    valid_mask[t_codes, s_codes] = True

    auto_present = [c for c in ("close", "prev_close", "volume", "amount") if c in aligned.columns]
    field_aliases = list(dict.fromkeys([b.alias for b in bindings] + auto_present))
    field_arrays: dict[str, np.ndarray] = {}
    for alias in field_aliases:
        arr = np.full((n_t, n_s), np.nan, dtype=np.float64)
        vals = pd.to_numeric(aligned[alias], errors="coerce").to_numpy(dtype=np.float64)
        arr[t_codes, s_codes] = vals
        field_arrays[alias] = arr

    # Auto-associate daily auxiliary market data (prev_close known pre-open + historical daily close for adj)
    daily_aux: DailyAuxData | None = None
    if frequency != "1d" and daily_ref_ds is not None:
        daily_meta = cat.get_dataset(daily_ref_ds)
        daily_avail = {f.name for f in daily_meta.fields}
        aux_cols = [c for c in ("close", "prev_close", "volume", "amount") if c in daily_avail]
        if aux_cols:
            # Expand start window slightly so close[t-1] is available for the first warmup day
            aux_start = (date.fromisoformat(expanded_start) - timedelta(days=15)).isoformat()
            aux_df, daily_meta = reader.read(
                daily_ref_ds,
                fields=aux_cols,
                instruments=instruments,
                start_date=aux_start,
                end_date=expanded_end,
            )
            daily_aux = _build_daily_aux_from_df(aux_df, daily_meta, unique_syms)
            if daily_aux is not None and "prev_close" not in field_arrays:
                # Broadcast daily prev_close onto intraday bars by exact trading_day_id (pre-open known!)
                day_lookup = {int(did): idx for idx, did in enumerate(daily_aux.trading_day_ids.tolist())}
                pc_mat = np.full((n_t, n_s), np.nan, dtype=np.float64)
                for t_idx, did in enumerate(trading_day_ids.tolist()):
                    d_pos = day_lookup.get(did)
                    if d_pos is not None:
                        pc_mat[t_idx] = daily_aux.prev_close[d_pos]
                field_arrays["prev_close"] = pc_mat
    elif frequency == "1d" and "close" in field_arrays and "prev_close" in field_arrays:
        daily_aux = DailyAuxData(
            dates=list(dates_list),
            trading_day_ids=trading_day_ids.copy(),
            symbols=list(unique_syms),
            close=field_arrays["close"],
            prev_close=field_arrays["prev_close"],
            volume=field_arrays.get("volume"),
            amount=field_arrays.get("amount"),
            dataset_id=primary_ds,
        )

    digest = hashlib.sha256(
        f"{'|'.join(datasets_used)}|{frequency}|{dates_list[0]}|{dates_list[-1]}|{n_s}|{n_t}".encode()
    ).hexdigest()[:16]
    source_tag = primary_meta.source_type or "parquet"
    return FactorPanel(
        timestamps=unique_ts,
        dates=dates_list,
        symbols=unique_syms,
        fields=field_arrays,
        valid_mask=valid_mask,
        signal_mask=signal_mask,
        frequency=frequency,
        start_date=first,
        end_date=last,
        snapshot_id=f"{source_tag}-{primary_ds.replace('/', '-')}-{digest}",
        datasets_used=datasets_used,
        source_type=source_tag,
        trading_day_ids=trading_day_ids,
        daily_aux=daily_aux,
    )


def discover_union_symbols(
    settings: dict[str, Any],
    data: dict[str, Any],
    *,
    warmup_bars: int = 0,
    future_bars: int = 0,
    catalog: DataCatalog | None = None,
) -> list[str] | None:
    """Discover the sorted union symbol axis across the full streaming range with O(batch + N_sym) RAM.

    Priority:
    1. Explicit user universe list.
    2. Catalog / Adapter metadata or batched PyArrow scanner + ``pc.unique()`` incremental dedup
       (cached on ``DataCatalog`` so it runs once and is reused across chunks & batch factors).
    Never materializes a full-history DataFrame.
    """
    universe = settings.get("universe", data.get("universe"))
    if universe not in (None, "ALL_A", "all_a_dynamic", "fixture"):
        return sorted({str(s) for s in universe})
    frequency = str(settings.get("frequency") or data.get("frequency") or "1d")
    first = date.fromisoformat(str(settings.get("start_date") or data["factor_start"])).isoformat()
    last = date.fromisoformat(str(settings.get("end_date") or data["factor_end"])).isoformat()
    cat = build_catalog_from_config(data, catalog=catalog)
    bindings = parse_field_bindings(dict(data.get("fields") or {}))
    primary_ds = _choose_primary_dataset(bindings, cat, frequency)
    expanded_start, expanded_end = _expand_window(
        cat, primary_ds, first, last, frequency, warmup_bars, future_bars
    )
    try:
        syms = cat.discover_instruments(
            primary_ds,
            start_date=expanded_start,
            end_date=expanded_end,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Union symbol discovery failed for dataset '{primary_ds}' over "
            f"[{expanded_start}, {expanded_end}] (warmup_bars={warmup_bars}, future_bars={future_bars}): {exc}. "
            "Refusing to silently degrade to an unstable cross-chunk symbol axis."
        ) from exc
    if not syms:
        raise ValueError(
            f"Union symbol discovery returned no instruments for dataset '{primary_ds}' over "
            f"[{expanded_start}, {expanded_end}]. Refusing to proceed with an empty or unstable symbol axis."
        )
    return list(syms)


_discover_union_symbols = discover_union_symbols


def iter_factor_panel_chunks(
    settings: dict[str, Any],
    data: dict[str, Any],
    *,
    chunk_days: int = 30,
    warmup_bars: int = 0,
    future_bars: int = 0,
    catalog: DataCatalog | None = None,
    fixed_symbols: Sequence[str] | None = None,
) -> Iterator[FactorPanel]:
    """Stream FactorPanels in date chunks to bound memory on multi-year intraday datasets.

    Pre-discovers the union sorted symbol axis so IPOs, delistings, dynamic forward
    adjustment, Consolidators, and C++20 SimulationSession remain bit-exact across chunks.
    """
    start = date.fromisoformat(str(settings.get("start_date") or data["factor_start"]))
    end = date.fromisoformat(str(settings.get("end_date") or data["factor_end"]))
    if end < start:
        raise ValueError("End precedes start")
    cat = build_catalog_from_config(data, catalog=catalog)
    union_syms = (
        sorted({str(s) for s in fixed_symbols})
        if fixed_symbols is not None
        else discover_union_symbols(
            settings,
            data,
            warmup_bars=warmup_bars,
            future_bars=future_bars,
            catalog=cat,
        )
    )
    if not union_syms:
        raise ValueError(
            "Streaming chunk iteration requires a non-empty fixed union symbol axis; "
            "refusing to run with an unstable cross-chunk symbol axis."
        )
    step = max(1, int(chunk_days))
    cursor = start
    is_first = True
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=step - 1))
        is_last = chunk_end >= end
        chunk_settings = dict(settings, start_date=cursor.isoformat(), end_date=chunk_end.isoformat())
        try:
            yield load_factor_panel(
                chunk_settings,
                data,
                warmup_bars=warmup_bars if is_first else 0,
                future_bars=future_bars if is_last else 0,
                catalog=cat,
                fixed_symbols=union_syms,
            )
            is_first = False
        except ValueError as exc:
            if "No market" not in str(exc):
                raise
        cursor = chunk_end + timedelta(days=1)


def load_factor_market(
    data: dict[str, Any],
    warmup: int,
    future: int,
    *,
    catalog: DataCatalog | None = None,
    fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Legacy frame-dict adapter preserved for compatibility with existing market loaders."""
    dataset_id = str(data.get("dataset") or DEFAULT_BAR_DATASET)
    frequency = str(data.get("frequency") or "1d")
    cat = build_catalog_from_config(data, catalog=catalog)
    dataset_meta = cat.get_dataset(dataset_id)
    available_names = {f.name for f in dataset_meta.fields}
    requested = list(fields) if fields is not None else [f for f in _OHLCV_FIELDS if f in available_names]
    needed_fields = [f for f in dict.fromkeys([*requested, "close", "prev_close", "volume"]) if f in available_names]

    fields_map = dict(data.get("fields") or {})
    if not fields_map:
        fields_map = {col: f"{dataset_id}/{col}" for col in needed_fields}

    settings = {
        "frequency": frequency,
        "start_date": str(data["factor_start"]),
        "end_date": str(data["factor_end"]),
        "universe": data.get("universe", "ALL_A"),
    }
    panel = load_factor_panel(
        settings,
        dict(data, fields=fields_map),
        warmup_bars=warmup,
        future_bars=future,
        catalog=cat,
    )

    frames: list[dict[str, Any]] = []
    for t_idx in range(panel.n_times):
        valid_cols = np.flatnonzero(panel.valid_mask[t_idx])
        day_symbols = [panel.symbols[j] for j in valid_cols]
        rows: dict[str, dict[str, float]] = {}
        for j in valid_cols:
            sym = panel.symbols[j]
            row_dict = {alias: float(arr[t_idx, j]) for alias, arr in panel.fields.items()}
            if "close" in row_dict and "value" not in row_dict:
                row_dict["value"] = row_dict["close"]
            rows[sym] = row_dict
        frames.append(
            {
                "date": panel.dates[t_idx],
                "timestamp": str(pd.Timestamp(panel.timestamps[t_idx]).isoformat()),
                "session_index": t_idx,
                "symbols": day_symbols,
                "rows": rows,
            }
        )

    return {
        "provider": str(data.get("provider") or panel.source_type),
        "source_type": panel.source_type,
        "dataset": dataset_id,
        "frequency": frequency,
        "adjustment": str(data.get("adjustment") or "raw"),
        "symbols": panel.symbols,
        "frames": frames,
        "snapshot_id": panel.snapshot_id,
        "synthetic": False,
    }
