"""Zero-NumPy/Pandas Native I/O Bridges for FactorPool C++20 Engine.

Provides three high-performance ingestion/caching paths directly into C++20 NativeDataset:
1. FQDB Parquet -> PyArrow column projection -> Arrow C Data Interface (zero-copy pointers)
   -> C++20 `native_dataset_from_arrow` & lazy `native_dataset_attach_arrow_field`.
2. PostgreSQL long-table batch cursor -> Python stdlib `array.array` columnar buffers
   -> C++20 `native_dataset_from_long_table`.
3. C++20 POSIX RESP2 Redis client (`native_redis_get_bytes`/`set_bytes`/`del_key`)
   with CRC32-checked FPCL columnar frames and circuit-breaker fallback.
"""
from __future__ import annotations

import array
import ctypes
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import _factorpool_native as _native


# ---------------------------------------------------------------------------
# Arrow C Data Interface ABI structs (standard Apache Arrow C spec, 64-bit)
# ---------------------------------------------------------------------------
class _ArrowSchema(ctypes.Structure):
    pass


_RELEASE_SCHEMA_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))

_ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))),
    ("dictionary", ctypes.POINTER(_ArrowSchema)),
    ("release", _RELEASE_SCHEMA_FN),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArray(ctypes.Structure):
    pass


_RELEASE_ARRAY_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))

_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", ctypes.POINTER(_ArrowArray)),
    ("release", _RELEASE_ARRAY_FN),
    ("private_data", ctypes.c_void_p),
]


class _ExportedArrowColumn:
    """RAII wrapper for an Arrow C Data Interface exported array+schema pair."""

    def __init__(self, pa_array: Any) -> None:
        self._c_array = _ArrowArray()
        self._c_schema = _ArrowSchema()
        self._arr_ptr = ctypes.addressof(self._c_array)
        self._sch_ptr = ctypes.addressof(self._c_schema)
        pa_array._export_to_c(self._arr_ptr, self._sch_ptr)

    @property
    def pair(self) -> tuple[int, int]:
        return (self._arr_ptr, self._sch_ptr)

    def release(self) -> None:
        if bool(self._c_array.release):
            self._c_array.release(ctypes.byref(self._c_array))
            self._c_array.release = _RELEASE_ARRAY_FN(0)
        if bool(self._c_schema.release):
            self._c_schema.release(ctypes.byref(self._c_schema))
            self._c_schema.release = _RELEASE_SCHEMA_FN(0)

    def __enter__(self) -> "_ExportedArrowColumn":
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


_TIME_COL_CANDIDATES = ("trading_time", "trading_date", "timestamp", "datetime", "date", "time")
_SYM_COL_CANDIDATES = ("instrument", "symbol", "order_book_id", "code", "ts_code")
_DAY_COL_CANDIDATES = ("trading_date", "trading_day", "date")
_DEFAULT_NUMERIC_FIELDS = ("open", "high", "low", "close", "volume", "amount", "vwap", "adj_factor", "factor", "prev_close")


def _detect_col(schema_names: Sequence[str], explicit: str | None, candidates: Sequence[str], role: str) -> str:
    if explicit is not None:
        if explicit not in schema_names:
            raise KeyError(f"{role} column '{explicit}' not found in Parquet schema: {list(schema_names)}")
        return explicit
    for c in candidates:
        if c in schema_names:
            return c
    raise KeyError(f"Could not detect {role} column from Parquet schema: {list(schema_names)}")


def _to_contiguous_arrow_array(col: Any) -> Any:
    """Combine ChunkedArray to a single contiguous Arrow Array without NumPy/Pandas."""
    if hasattr(col, "combine_chunks"):
        return col.combine_chunks()
    return col


def load_fqdb_parquet_native(
    path: str | Path,
    *,
    fields: Sequence[str] | None = None,
    time_col: str | None = None,
    symbol_col: str | None = None,
    trading_day_col: str | None = None,
    is_intraday: bool = False,
    dataset_id: str = "fqdb",
    data_version: str = "v1",
    base_freq: str | None = None,
    agg_freq: str = "",
    adj_mode: str = "dynamic_forward",
    pit_mode: str = "asof",
    missing_policy: str = "nan_mask",
    warmup_bars: int = 0,
    algo_version: str = "fp-native-v2",
) -> Any:
    """Read an FQDB Parquet file directly into a C++20 NativeDataset via Arrow C Data Interface.

    Uses Parquet column projection to load ONLY requested fields (on-demand loading),
    and passes raw Arrow memory buffers straight into C++20 without Pandas, NumPy, or
    Python row-level iteration.
    """
    import pyarrow.parquet as pq

    parquet_path = str(path)
    pf = pq.ParquetFile(parquet_path)
    schema_names = list(pf.schema_arrow.names)

    t_col = _detect_col(schema_names, time_col, _TIME_COL_CANDIDATES, "time")
    s_col = _detect_col(schema_names, symbol_col, _SYM_COL_CANDIDATES, "symbol")

    d_col: str | None = None
    if trading_day_col is not None:
        d_col = _detect_col(schema_names, trading_day_col, _DAY_COL_CANDIDATES, "trading_day")
    elif is_intraday:
        for cand in _DAY_COL_CANDIDATES:
            if cand in schema_names and cand != t_col:
                d_col = cand
                break

    if fields is None:
        selected_fields = [c for c in _DEFAULT_NUMERIC_FIELDS if c in schema_names and c not in (t_col, s_col, d_col)]
        if not selected_fields:
            selected_fields = [c for c in schema_names if c not in (t_col, s_col, d_col)]
    else:
        missing = [c for c in fields if c not in schema_names]
        if missing:
            raise KeyError(f"Requested fields {missing} not in Parquet schema: {schema_names}")
        selected_fields = list(fields)

    cols_to_read: list[str] = []
    for c in [t_col, s_col, *([d_col] if d_col else []), *selected_fields]:
        if c not in cols_to_read:
            cols_to_read.append(c)

    table = pq.read_table(parquet_path, columns=cols_to_read)
    with ExitStack() as stack:
        ts_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(t_col))))
        sym_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(s_col))))
        day_pair = None
        if d_col is not None:
            day_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(d_col))))
            day_pair = day_exp.pair

        field_pairs: dict[str, tuple[int, int]] = {}
        for fname in selected_fields:
            f_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(fname))))
            field_pairs[fname] = f_exp.pair

        return _native.native_dataset_from_arrow(
            timestamps_pair=ts_exp.pair,
            symbols_pair=sym_exp.pair,
            fields_pairs=field_pairs,
            trading_day_pair=day_pair,
            is_intraday=is_intraday,
            dataset_id=dataset_id,
            data_version=data_version,
            base_freq=base_freq,
            agg_freq=agg_freq,
            adj_mode=adj_mode,
            pit_mode=pit_mode,
            missing_policy=missing_policy,
            warmup_bars=warmup_bars,
            algo_version=algo_version,
        )


def attach_fqdb_parquet_field(
    dataset_capsule: Any,
    path: str | Path,
    field_name: str,
    *,
    parquet_column: str | None = None,
    time_col: str | None = None,
    symbol_col: str | None = None,
) -> None:
    """Lazily load a single additional column from FQDB Parquet into an existing NativeDataset."""
    import pyarrow.parquet as pq

    parquet_path = str(path)
    pf = pq.ParquetFile(parquet_path)
    schema_names = list(pf.schema_arrow.names)

    t_col = _detect_col(schema_names, time_col, _TIME_COL_CANDIDATES, "time")
    s_col = _detect_col(schema_names, symbol_col, _SYM_COL_CANDIDATES, "symbol")
    val_col = parquet_column or field_name
    if val_col not in schema_names:
        raise KeyError(f"Field '{val_col}' not found in Parquet schema: {schema_names}")

    table = pq.read_table(parquet_path, columns=[t_col, s_col, val_col])
    with ExitStack() as stack:
        ts_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(t_col))))
        sym_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(s_col))))
        val_exp = stack.enter_context(_ExportedArrowColumn(_to_contiguous_arrow_array(table.column(val_col))))
        _native.native_dataset_attach_arrow_field(
            dataset=dataset_capsule,
            field_name=field_name,
            timestamps_pair=ts_exp.pair,
            symbols_pair=sym_exp.pair,
            values_pair=val_exp.pair,
        )


def load_postgres_long_table_native(
    rows: Iterable[Mapping[str, Any] | Sequence[Any]],
    *,
    fields: Sequence[str],
    time_col: str = "trading_time",
    symbol_col: str = "instrument",
    trading_day_col: str | None = None,
    column_order: Sequence[str] | None = None,
    is_intraday: bool = False,
    dataset_id: str = "postgres",
    data_version: str = "v1",
    base_freq: str | None = None,
    agg_freq: str = "",
    adj_mode: str = "dynamic_forward",
    pit_mode: str = "asof",
    missing_policy: str = "nan_mask",
    warmup_bars: int = 0,
    algo_version: str = "fp-native-v2",
) -> Any:
    """Batch-ingest PostgreSQL long-table query rows into C++20 NativeDataset via stdlib array buffers.

    Zero NumPy/Pandas dependency. Accepts either dict-like rows or tuple rows with `column_order`.
    """
    ts_buf = array.array("q")
    day_buf = array.array("q") if trading_day_col else None
    sym_list: list[str] = []
    field_bufs: dict[str, array.array] = {f: array.array("d") for f in fields}
    nan = float("nan")

    col_idx: dict[str, int] | None = None
    if column_order is not None:
        col_idx = {name: i for i, name in enumerate(column_order)}

    for row in rows:
        if col_idx is not None:
            t_val = row[col_idx[time_col]]
            s_val = row[col_idx[symbol_col]]
            ts_buf.append(int(t_val))
            sym_list.append(str(s_val))
            if day_buf is not None and trading_day_col is not None:
                day_buf.append(int(row[col_idx[trading_day_col]]))
            for f in fields:
                v = row[col_idx[f]]
                field_bufs[f].append(nan if v is None else float(v))
        else:
            m = row  # type: ignore[assignment]
            ts_buf.append(int(m[time_col]))
            sym_list.append(str(m[symbol_col]))
            if day_buf is not None and trading_day_col is not None:
                day_buf.append(int(m[trading_day_col]))
            for f in fields:
                v = m.get(f)
                field_bufs[f].append(nan if v is None else float(v))

    return _native.native_dataset_from_long_table(
        timestamps=ts_buf,
        symbols=sym_list,
        fields=field_bufs,
        trading_day_ids=day_buf,
        is_intraday=is_intraday,
        dataset_id=dataset_id,
        data_version=data_version,
        base_freq=base_freq,
        agg_freq=agg_freq,
        adj_mode=adj_mode,
        pit_mode=pit_mode,
        missing_policy=missing_policy,
        warmup_bars=warmup_bars,
        algo_version=algo_version,
    )


class NativeRedisFPCLCache:
    """C++20 POSIX RESP2 Redis cache client for FPCL columnar frames with circuit-breaker fallback."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6379,
        *,
        timeout_ms: int = 200,
        default_ttl: int = 3600,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        key_prefix: str = "fp:v2",
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_ms = int(timeout_ms)
        self.default_ttl = int(default_ttl)
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = float(cooldown_seconds)
        self.key_prefix = key_prefix
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.fallbacks = 0

    def _is_circuit_open(self) -> bool:
        if self._consecutive_failures < self.failure_threshold:
            return False
        if time.monotonic() >= self._circuit_open_until:
            self._consecutive_failures = 0
            return False
        return True

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        self.fallbacks += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._circuit_open_until = time.monotonic() + self.cooldown_seconds

    def _record_success(self) -> None:
        self._consecutive_failures = 0

    def make_key(self, data_version: str, scope: str, name: str) -> str:
        return f"{self.key_prefix}:{data_version}:{scope}:{name}"

    def get_bytes(self, key: str) -> bytes | None:
        if self._is_circuit_open():
            self.fallbacks += 1
            return None
        res = _native.native_redis_get_bytes(
            host=self.host, port=self.port, key=key, timeout_ms=self.timeout_ms
        )
        if res is None:
            self.misses += 1
            return None
        self._record_success()
        self.hits += 1
        return res

    def set_bytes(self, key: str, payload: bytes, ttl_seconds: int | None = None) -> bool:
        if self._is_circuit_open():
            self.fallbacks += 1
            return False
        ttl = self.default_ttl if ttl_seconds is None else int(ttl_seconds)
        ok = bool(
            _native.native_redis_set_bytes(
                host=self.host,
                port=self.port,
                key=key,
                payload=payload,
                ttl_seconds=ttl,
                timeout_ms=self.timeout_ms,
            )
        )
        if ok:
            self._record_success()
            self.writes += 1
        else:
            self._record_failure()
        return ok

    def delete_key(self, key: str) -> int:
        if self._is_circuit_open():
            self.fallbacks += 1
            return 0
        return int(
            _native.native_redis_del_key(
                host=self.host, port=self.port, key=key, timeout_ms=self.timeout_ms
            )
        )

    def put_dataset_field(
        self, dataset_capsule: Any, field_name: str, key: str, ttl_seconds: int | None = None
    ) -> bool:
        frame = _native.native_dataset_export_fpcl(dataset_capsule, field_name)
        return self.set_bytes(key, frame, ttl_seconds=ttl_seconds)

    def load_dataset_field(self, dataset_capsule: Any, field_name: str, key: str) -> bool:
        frame = self.get_bytes(key)
        if frame is None:
            return False
        try:
            _native.native_dataset_import_fpcl(
                dataset=dataset_capsule, field_name=field_name, frame=frame
            )
            return True
        except ValueError:
            self.fallbacks += 1
            return False

    def stats(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "fallbacks": self.fallbacks,
            "circuit_open": self._is_circuit_open(),
        }
