"""Disposable bounded Redis cache with C++-friendly binary columnar framing.

Redis is strictly a disposable performance cache (never primary storage):
- C++-friendly binary columnar frames (`FPCL` header + raw little-endian bytes, zero pickle/NumPy)
- Version-isolated keys (`fp:v2:{data_version}:{scope}:{key}`)
- Batch `mget` / pipelined `store`, TTL, entry & batch memory limits, explicit invalidation
- Short failure circuit breaker and graceful fallback when Redis is unavailable
"""
from __future__ import annotations

import array
import os
import struct
import time
import zlib
from typing import Any, Iterable, Sequence

FPCL_MAGIC = b"FPCL"
FPCL_VERSION = 1
_HEADER_FMT = "<4sBBHIQ"  # magic(4), ver(1), dtype(1), flags(2), crc32(4), count(8) -> 20 bytes
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)

DTYPE_F64 = 1
DTYPE_I64 = 2
DTYPE_U8 = 3
DTYPE_BYTES = 4

_ARRAY_CODE = {
    DTYPE_F64: "d",
    DTYPE_I64: "q",
    DTYPE_U8: "B",
}


def encode_columnar_block(
    values: Any,
    *,
    dtype: int = DTYPE_F64,
    compress: bool = False,
) -> bytes:
    """Encode a 1D numeric sequence or raw bytes into a C++-friendly binary `FPCL` frame."""
    if dtype == DTYPE_BYTES:
        raw = bytes(values)
        count = len(raw)
    else:
        code = _ARRAY_CODE.get(dtype)
        if code is None:
            raise ValueError(f"Unsupported FPCL dtype code: {dtype}")
        if isinstance(values, array.array) and values.typecode == code:
            arr = values
        else:
            arr = array.array(code, values)
        raw = arr.tobytes()
        count = len(arr)

    flags = 1 if compress else 0
    payload = zlib.compress(raw, level=1) if compress else raw
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(_HEADER_FMT, FPCL_MAGIC, FPCL_VERSION, dtype, flags, crc, count)
    return header + payload


def decode_columnar_block(frame: bytes | memoryview, *, verify_crc: bool = True) -> tuple[int, int, bytes]:
    """Decode an `FPCL` binary frame into `(dtype, count, raw_little_endian_bytes)`."""
    mv = memoryview(frame)
    if len(mv) < _HEADER_SIZE:
        raise ValueError("Truncated FPCL columnar frame")
    magic, version, dtype, flags, crc, count = struct.unpack(_HEADER_FMT, mv[:_HEADER_SIZE])
    if magic != FPCL_MAGIC or version != FPCL_VERSION:
        raise ValueError("Invalid FPCL columnar frame magic or version")
    payload = mv[_HEADER_SIZE:].tobytes()
    if verify_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("FPCL columnar frame CRC32 mismatch")
    raw = zlib.decompress(payload) if (flags & 1) else payload
    return dtype, count, raw


def make_cache_key(data_version: str, scope: str, name: str) -> str:
    return f"fp:v2:{data_version}:{scope}:{name}"


class Cache:
    def __init__(self, client=None):
        self.enabled = os.environ.get("FACTORPOOL_CACHE_ENABLED", "true").lower() == "true"
        self.ttl = int(os.environ.get("FACTORPOOL_CACHE_TTL_SECONDS", "86400"))
        self.batch_bytes = int(os.environ.get("FACTORPOOL_CACHE_BATCH_MAX_BYTES", "33554432"))
        self.max_entry_bytes = int(os.environ.get("FACTORPOOL_CACHE_ENTRY_MAX_BYTES", "16777216"))
        if self.ttl < 1 or not 8192 <= self.batch_bytes <= 128 * 1024 * 1024:
            raise ValueError("Invalid Redis TTL or batch bounds")
        self.failed_until = 0.0
        self.errors = 0
        self.stats = {"hits": 0, "misses": 0, "writes": 0, "invalidations": 0, "fallbacks": 0}
        if client is None and self.enabled:
            try:
                import redis

                client = redis.Redis.from_url(
                    os.environ.get("FACTORPOOL_REDIS_URL", "redis://redis:6379/0"),
                    socket_connect_timeout=float(os.environ.get("FACTORPOOL_REDIS_CONNECT_TIMEOUT_SECONDS", ".2")),
                    socket_timeout=float(os.environ.get("FACTORPOOL_REDIS_TIMEOUT_SECONDS", ".5")),
                    max_connections=int(os.environ.get("FACTORPOOL_REDIS_POOL_SIZE", "16")),
                    retry_on_timeout=False,
                    retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0),
                    decode_responses=False,
                )
            except Exception:
                # Graceful fallback when redis package or server is unavailable
                self.stats["fallbacks"] += 1
                client = None
        self.client = client

    def _is_available(self) -> bool:
        return self.enabled and self.client is not None and time.monotonic() >= self.failed_until

    def call(self, method: str, *args, **kwargs):
        if not self._is_available():
            self.stats["fallbacks"] += 1
            return None
        try:
            return getattr(self.client, method)(*args, **kwargs)
        except Exception:
            self.errors += 1
            self.stats["fallbacks"] += 1
            self.failed_until = time.monotonic() + 2.0
            return None

    def get_batch(self, keys: Sequence[str]) -> dict[str, bytes]:
        """Batch-fetch keys using Redis MGET with hit/miss accounting."""
        if not keys:
            return {}
        if not self._is_available():
            self.stats["misses"] += len(keys)
            self.stats["fallbacks"] += 1
            return {}
        raw = self.call("mget", list(keys))
        if raw is None:
            self.stats["misses"] += len(keys)
            return {}
        out: dict[str, bytes] = {}
        for k, v in zip(keys, raw):
            if v is not None:
                out[k] = bytes(v)
                self.stats["hits"] += 1
            else:
                self.stats["misses"] += 1
        return out

    def store(self, entries: Iterable[tuple[str, bytes]], *, ttl: int | None = None) -> int:
        """Pipeline-write entries respecting entry and batch memory budgets."""
        if not self._is_available():
            return 0
        eff_ttl = self.ttl if ttl is None else int(ttl)
        batch: list[tuple[str, bytes]] = []
        size = 0
        written = 0

        def flush():
            nonlocal written
            if not self._is_available() or not batch:
                return
            try:
                with self.client.pipeline(transaction=False) as pipe:
                    for key, value in batch:
                        pipe.set(key, value, ex=eff_ttl)
                    pipe.execute()
                written += len(batch)
                self.stats["writes"] += len(batch)
            except Exception:
                self.errors += 1
                self.stats["fallbacks"] += 1
                self.failed_until = time.monotonic() + 2.0

        for key, value in entries:
            val_bytes = bytes(value)
            if len(val_bytes) > self.max_entry_bytes:
                continue
            if batch and size + len(val_bytes) > self.batch_bytes:
                flush()
                batch, size = [], 0
            batch.append((key, val_bytes))
            size += len(val_bytes)
        if batch:
            flush()
        return written

    def invalidate_version(self, data_version: str, scope: str = "*") -> int:
        """Invalidate all cached blocks belonging to a data/formula version."""
        if not self._is_available():
            return 0
        pattern = f"fp:v2:{data_version}:{scope}:*"
        deleted = 0
        try:
            keys = list(self.client.scan_iter(match=pattern))
            if keys:
                deleted = int(self.client.delete(*keys) or 0)
                self.stats["invalidations"] += deleted
        except Exception:
            self.errors += 1
            self.stats["fallbacks"] += 1
            self.failed_until = time.monotonic() + 2.0
        return deleted
