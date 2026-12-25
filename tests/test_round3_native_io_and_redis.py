"""Round 3 tests: C++20 Arrow/Parquet zero-copy ingestion, lazy field loading,
PostgreSQL long-table batch load, and C++20 POSIX RESP2 Redis FPCL cache + fallback.
"""
from __future__ import annotations

import math
import socket
import struct
import threading
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import _factorpool_native as native
from factorpool.native_io import (
    NativeRedisFPCLCache,
    attach_fqdb_parquet_field,
    load_fqdb_parquet_native,
    load_postgres_long_table_native,
)


def _unpack_f64(raw: bytes) -> list[float]:
    n = len(raw) // 8
    return list(struct.unpack(f"<{n}d", raw))


class _MiniResp2Server:
    """Minimal loopback TCP RESP2 server supporting GET, SET [EX], DEL for testing C++ NativeRedisClient."""

    def __init__(self) -> None:
        self.store: dict[bytes, bytes] = {}
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(16)
        self.sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _read_line(self, conn: socket.socket, buf: bytearray) -> bytes | None:
        while True:
            idx = buf.find(b"\r\n")
            if idx != -1:
                line = bytes(buf[:idx])
                del buf[: idx + 2]
                return line
            chunk = conn.recv(65536)
            if not chunk:
                return None
            buf.extend(chunk)

    def _read_exact(self, conn: socket.socket, buf: bytearray, n: int) -> bytes | None:
        while len(buf) < n:
            chunk = conn.recv(65536)
            if not chunk:
                return None
            buf.extend(chunk)
        out = bytes(buf[:n])
        del buf[:n]
        return out

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            buf = bytearray()
            header = self._read_line(conn, buf)
            if not header or not header.startswith(b"*"):
                return
            argc = int(header[1:])
            args: list[bytes] = []
            for _ in range(argc):
                len_line = self._read_line(conn, buf)
                if not len_line or not len_line.startswith(b"$"):
                    return
                blen = int(len_line[1:])
                data = self._read_exact(conn, buf, blen)
                crlf = self._read_exact(conn, buf, 2)
                if data is None or crlf is None:
                    return
                args.append(data)
            cmd = args[0].upper()
            if cmd == b"GET" and len(args) >= 2:
                val = self.store.get(args[1])
                if val is None:
                    conn.sendall(b"$-1\r\n")
                else:
                    conn.sendall(f"${len(val)}\r\n".encode("ascii") + val + b"\r\n")
            elif cmd == b"SET" and len(args) >= 3:
                self.store[args[1]] = args[2]
                conn.sendall(b"+OK\r\n")
            elif cmd == b"DEL" and len(args) >= 2:
                deleted = 1 if self.store.pop(args[1], None) is not None else 0
                conn.sendall(f":{deleted}\r\n".encode("ascii"))
            else:
                conn.sendall(b"-ERR unknown\r\n")

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle(conn)

    def close(self) -> None:
        self._stop.set()
        self.sock.close()
        self._thread.join(timeout=2.0)


def _write_fqdb_sample_parquet(path, *, dictionary_symbols: bool = False) -> None:
    dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    syms = ["000001.SZ", "600000.SH", "600519.SH"]
    rows_d, rows_s, rows_c, rows_v, rows_o = [], [], [], [], []
    for t, d in enumerate(dates):
        for s_idx, sym in enumerate(syms):
            rows_d.append(d)
            rows_s.append(sym)
            # Introduce a missing value on (t=1, s=2)
            rows_c.append(None if (t == 1 and s_idx == 2) else float(10.0 + t * 1.5 + s_idx * 5.0))
            rows_v.append(float(1000.0 + t * 100.0 + s_idx * 50.0))
            rows_o.append(float(9.8 + t * 1.5 + s_idx * 5.0))

    sym_arr = pa.array(rows_s, type=pa.string())
    if dictionary_symbols:
        sym_arr = sym_arr.dictionary_encode()

    table = pa.table(
        {
            "trading_date": pa.array(rows_d, type=pa.date32()),
            "instrument": sym_arr,
            "open": pa.array(rows_o, type=pa.float32()),
            "close": pa.array(rows_c, type=pa.float64()),
            "volume": pa.array(rows_v, type=pa.float64()),
        }
    )
    pq.write_table(table, str(path))


@pytest.mark.parametrize("dict_syms", [False, True])
def test_fqdb_parquet_arrow_zero_copy_and_lazy_field(tmp_path, dict_syms):
    p = tmp_path / f"fqdb_daily_{dict_syms}.parquet"
    _write_fqdb_sample_parquet(p, dictionary_symbols=dict_syms)

    # 1. Load ONLY close initially (on-demand column projection)
    ds = load_fqdb_parquet_native(
        p,
        fields=["close"],
        dataset_id="fqdb_cn_daily",
        data_version="20240105",
    )
    info = native.native_dataset_info(ds)
    assert info["n_times"] == 4
    assert info["n_symbols"] == 3
    assert set(info["fields"]) == {"close"}
    assert "volume" not in info["fields"]

    close_vals = _unpack_f64(native.native_dataset_get_field(ds, "close"))
    assert len(close_vals) == 12
    assert math.isclose(close_vals[0], 10.0)
    assert math.isnan(close_vals[1 * 3 + 2])  # null -> NaN
    assert math.isclose(close_vals[3 * 3 + 2], 10.0 + 3 * 1.5 + 2 * 5.0)

    # 2. Lazily attach `volume` without reloading base dataset
    attach_fqdb_parquet_field(ds, p, "volume")
    info2 = native.native_dataset_info(ds)
    assert set(info2["fields"]) == {"close", "volume"}

    # 3. Evaluate expression in C++20 NativeEngine directly on the Arrow-ingested dataset
    eng = native.native_engine_create()
    ast = ("ts_mean", ("mul", ("field", "close"), ("field", "volume")), 2)
    res = native.native_engine_eval_batch(eng, ds, [ast])
    vals = _unpack_f64(res[0])
    assert len(vals) == 12
    # t=1, s=0: mean(10*1000, 11.5*1100) = (10000 + 12650) / 2 = 11325.0
    assert math.isclose(vals[1 * 3 + 0], 11325.0, rel_tol=1e-12)


def test_postgres_long_table_native_ingestion_parity():
    rows_tuples = [
        (20240102, "000001.SZ", 10.0, 1000.0),
        (20240102, "600000.SH", 15.0, 1050.0),
        (20240103, "000001.SZ", 11.5, 1100.0),
        (20240103, "600000.SH", None, 1150.0),
    ]
    ds_tuple = load_postgres_long_table_native(
        rows_tuples,
        fields=["close", "volume"],
        column_order=["trading_time", "instrument", "close", "volume"],
        dataset_id="pg_daily",
        data_version="v1",
    )
    rows_dicts = [
        {"trading_time": t, "instrument": s, "close": c, "volume": v}
        for t, s, c, v in rows_tuples
    ]
    ds_dict = load_postgres_long_table_native(
        rows_dicts,
        fields=["close", "volume"],
        dataset_id="pg_daily",
        data_version="v1",
    )
    assert native.native_dataset_get_field(ds_tuple, "close") == native.native_dataset_get_field(ds_dict, "close")
    assert native.native_dataset_info(ds_tuple)["context_fingerprint"] == native.native_dataset_info(ds_dict)["context_fingerprint"]
    vals = _unpack_f64(native.native_dataset_get_field(ds_tuple, "close"))
    assert math.isnan(vals[3])


def test_native_redis_resp2_fpcl_roundtrip_and_fallback(tmp_path):
    p = tmp_path / "redis_test.parquet"
    _write_fqdb_sample_parquet(p)
    ds_src = load_fqdb_parquet_native(p, fields=["close", "volume"], data_version="v_redis")
    ds_dst = load_fqdb_parquet_native(p, fields=["close"], data_version="v_redis")

    server = _MiniResp2Server()
    try:
        cache = NativeRedisFPCLCache(host="127.0.0.1", port=server.port, timeout_ms=500)
        key = cache.make_key("v_redis", "field", "volume")

        assert cache.get_bytes(key) is None
        assert cache.misses == 1

        assert cache.put_dataset_field(ds_src, "volume", key, ttl_seconds=120) is True
        assert cache.writes == 1

        # Load FPCL frame from Redis into ds_dst and verify bit-for-bit equality
        assert cache.load_dataset_field(ds_dst, "volume", key) is True
        assert cache.hits == 1
        assert native.native_dataset_get_field(ds_dst, "volume") == native.native_dataset_get_field(ds_src, "volume")

        # Corrupt frame CRC32 rejection
        bad_key = cache.make_key("v_redis", "field", "corrupt")
        frame = bytearray(native.native_dataset_export_fpcl(ds_src, "volume"))
        frame[-1] ^= 0xFF
        assert cache.set_bytes(bad_key, bytes(frame)) is True
        assert cache.load_dataset_field(ds_dst, "corrupt_vol", bad_key) is False
        assert cache.fallbacks >= 1

        # Delete key
        assert cache.delete_key(key) == 1
        assert cache.get_bytes(key) is None
    finally:
        server.close()

    # Unreachable port -> graceful fallback + circuit breaker without raising
    dead_cache = NativeRedisFPCLCache(
        host="127.0.0.1", port=1, timeout_ms=50, failure_threshold=2, cooldown_seconds=60.0
    )
    assert dead_cache.set_bytes("k1", b"abc") is False
    assert dead_cache.set_bytes("k2", b"abc") is False
    assert dead_cache.stats()["circuit_open"] is True
    assert dead_cache.get_bytes("k1") is None
