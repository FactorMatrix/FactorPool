"""Unit tests for Stage 2: PostgreSQL relational long-table storage & Redis FPCL columnar cache."""
from __future__ import annotations

import array
import json
import math
import pathlib
import types
import uuid

import pytest

from services.data_service.postgres.market import LONG_TABLE_STORAGE_FORMAT, PostgresMarketSource
from services.data_service.postgres.values import LONG_TABLE_FORMAT, ValueStore
from services.data_service.redis_cache import (
    DTYPE_F64,
    DTYPE_I64,
    Cache,
    decode_columnar_block,
    encode_columnar_block,
    make_cache_key,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class _FakeCopyWriter:
    def __init__(self, target_list: list[str]):
        self._target = target_list

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def write(self, data: str):
        self._target.append(data)


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def copy(self, sql: str):
        lines: list[str] = []
        self._conn.copy_ops.append((sql, lines))
        return _FakeCopyWriter(lines)


class _FakeResult:
    def __init__(self, rows):
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _FakePGConn:
    """In-memory mock connection simulating psycopg3 transaction/execute/copy."""

    def __init__(self):
        self.snapshots: dict[str, tuple] = {}
        self.daily_bars: list[tuple] = []
        self.factor_values: list[tuple] = []
        self.upload_chunks: dict[tuple[str, int, int], tuple[int, str]] = {}
        self.publications: dict[str, tuple] = {}
        self.tasks: dict[str, tuple] = {}
        self.copy_ops: list[tuple[str, list[str]]] = []

    def transaction(self):
        conn = self

        class _Tx:
            def __enter__(self):
                return conn

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None:
                    conn._flush_copy_ops()
                return False

        return _Tx()

    def _flush_copy_ops(self):
        while self.copy_ops:
            sql, lines = self.copy_ops.pop(0)
            for line in lines:
                parts = line.rstrip("\n").split("\t")
                vals = [None if p == r"\N" else p for p in parts]
                if "cn_stock_daily_bar" in sql:
                    self.daily_bars.append((
                        vals[0], vals[1], vals[2],
                        *(float(x) if x is not None else None for x in vals[3:11]),
                        vals[11] == "t",
                    ))
                elif "cn_stock_factor_values" in sql:
                    self.factor_values.append((
                        vals[0], int(vals[1]), vals[2], vals[3],
                        float(vals[4]) if vals[4] is not None else None,
                        vals[5] == "t",
                    ))

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql: str, params=()):
        s = " ".join(sql.split())
        if s.startswith("SET TRANSACTION"):
            return _FakeResult([])
        if s.startswith("INSERT INTO market_snapshots"):
            sid, mkt, ac, freq, manifest, syms, dates, fields = params
            self.snapshots[sid] = (
                sid, mkt, ac, freq,
                json.loads(manifest), json.loads(syms), json.loads(dates), json.loads(fields),
                "2026-01-01T00:00:00Z",
            )
            return _FakeResult([])
        if "FROM market_snapshots WHERE id=%s" in s:
            row = self.snapshots.get(params[0])
            return _FakeResult([row] if row else [])
        if "FROM cn_stock_daily_bar WHERE" in s:
            self._flush_copy_ops()
            sid = params[0]
            rows = [r for r in self.daily_bars if r[0] == sid]
            rows.sort(key=lambda r: (r[1], r[2]))
            # Map requested columns: trade_date, symbol, open, high, low, close, prev_close, volume, amount
            col_map = {
                "trade_date": 1, "symbol": 2, "open": 3, "high": 4, "low": 5,
                "close": 6, "prev_close": 7, "volume": 8, "amount": 9, "adj_factor": 10, "is_suspended": 11,
            }
            select_part = s.split("SELECT ", 1)[1].split(" FROM ", 1)[0]
            cols = [c.strip() for c in select_part.split(",")]
            out = [tuple(r[col_map[c]] for c in cols) for r in rows]
            return _FakeResult(out)
        if "FROM research_tasks WHERE id=%s FOR UPDATE" in s:
            row = self.tasks.get(params[0])
            return _FakeResult([row] if row else [])
        if "SELECT status,result_attempt FROM research_tasks" in s:
            row = self.tasks.get(params[0])
            return _FakeResult([(row[0], row[4])] if row else [])
        if "SELECT row_count,sha256 FROM factor_value_upload_chunks" in s:
            val = self.upload_chunks.get((params[0], params[1], params[2]))
            return _FakeResult([val] if val else [])
        if "INSERT INTO factor_value_upload_chunks" in s:
            self.upload_chunks[(params[0], params[1], params[2])] = (params[3], params[4])
            return _FakeResult([])
        if "SELECT ordinal,row_count,sha256 FROM factor_value_upload_chunks" in s:
            rows = sorted(
                (ord_, rc, sha)
                for (tid, att, ord_), (rc, sha) in self.upload_chunks.items()
                if tid == params[0] and att == params[1]
            )
            return _FakeResult(rows)
        if "SELECT count(*) FROM cn_stock_factor_values" in s:
            self._flush_copy_ops()
            cnt = sum(1 for r in self.factor_values if r[0] == params[0] and r[1] == params[1])
            return _FakeResult([(cnt,)])
        if "SELECT attempt,row_count,sha256,receipt,storage_format FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([pub] if pub else [])
        if "SELECT attempt,storage_format FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([(pub[0], pub[4])] if pub else [])
        if "INSERT INTO factor_value_publications" in s:
            self.publications[params[0]] = (params[1], params[2], params[3], params[4], params[5])
            return _FakeResult([])
        if "DELETE FROM cn_stock_factor_values" in s:
            self.factor_values = [r for r in self.factor_values if not (r[0] == params[0] and r[1] != params[1])]
            return _FakeResult([])
        if "SELECT trade_time,symbol,value,is_valid FROM cn_stock_factor_values" in s:
            self._flush_copy_ops()
            tid, att, offset, limit = params
            rows = sorted(
                (r[2], r[3], r[4], r[5])
                for r in self.factor_values
                if r[0] == tid and r[1] == att
            )
            return _FakeResult(rows[offset : offset + limit])
        raise AssertionError(f"Unhandled SQL in mock: {s}")


class _FakeRedis:
    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.fail = False

    def mget(self, keys):
        if self.fail:
            raise RuntimeError("redis down")
        return [self.data.get(k) for k in keys]

    def pipeline(self, transaction=False):
        r = self

        class _Pipe:
            def __init__(self):
                self._ops = []

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def set(self, k, v, ex=None):
                self._ops.append((k, v))

            def execute(self):
                if r.fail:
                    raise RuntimeError("redis down")
                for k, v in self._ops:
                    r.data[k] = bytes(v)
                return [True] * len(self._ops)

        return _Pipe()

    def scan_iter(self, match="*"):
        prefix = match.rstrip("*")
        for k in list(self.data.keys()):
            if k.startswith(prefix):
                yield k

    def delete(self, *keys):
        cnt = 0
        for k in keys:
            if k in self.data:
                del self.data[k]
                cnt += 1
        return cnt


def test_schema_replaces_bytea_matrices_with_long_tables():
    schema = (REPO_ROOT / "backend/src/main/resources/schema.sql").read_text(encoding="utf-8")
    for legacy in (
        "market_matrix_blocks",
        "cn_stock_daily_return",
        "cn_stock_daily_adj_factor",
        "cn_stock_factor_input",
        "factor_value_matrix_axes",
        "factor_value_matrix_chunks",
        "payload bytea",
    ):
        assert legacy not in schema, f"Legacy bytea artifact still present in schema.sql: {legacy}"
    assert "cn_stock_daily_bar" in schema
    assert "cn_stock_factor_values" in schema
    assert "market_bar_long" in schema
    assert "long-table-v2" in schema

    migration = (REPO_ROOT / "backend/src/main/resources/migrations/v2_long_table_migration.sql").read_text(encoding="utf-8")
    assert "legacy_v1_backup" in migration
    assert "cn_stock_factor_values" in migration


def test_postgres_market_long_table_copy_roundtrip():
    conn = _FakePGConn()
    src = PostgresMarketSource(connection=conn)
    rows = [
        ("2025-01-02", "000001.SZ", 10.0, 10.5, 9.8, 10.2, 10.0, 1000.0, 10200.0, 1.0, False),
        ("2025-01-02", "000002.SZ", 20.0, 21.0, 19.5, 20.5, 20.0, 2000.0, 41000.0, 1.0, False),
        ("2025-01-03", "000001.SZ", 10.2, 10.8, 10.1, 10.6, 10.2, 1200.0, 12720.0, 1.0, False),
    ]
    written = src.write_daily_bars_copy("snap-v2-001", rows)
    assert written == 3

    snap = src.snapshot("snap-v2-001")
    assert snap["storage_format"] == LONG_TABLE_STORAGE_FORMAT
    assert snap["symbols"] == ["000001.SZ", "000002.SZ"]

    cols = src.read_long_table_columns("snap-v2-001", fields=("close", "prev_close", "volume"))
    assert cols["trade_date"] == ["2025-01-02", "2025-01-02", "2025-01-03"]
    assert cols["symbol"] == ["000001.SZ", "000002.SZ", "000001.SZ"]
    assert cols["close"] == [10.2, 20.5, 10.6]
    assert cols["prev_close"] == [10.0, 20.0, 10.2]


def test_postgres_factor_values_long_table_lifecycle():
    conn = _FakePGConn()
    tid = str(uuid.uuid4())
    tok = str(uuid.uuid4())
    conn.tasks[tid] = ("RUNNING", 1, tok, True, None)

    store = ValueStore(connection=conn)
    r1 = store.stage_long_rows(
        tid, 1, tok,
        [("2025-01-02T15:00:00Z", "000001.SZ", 1.25, True), ("2025-01-02T15:00:00Z", "000002.SZ", -0.5, True)],
        ordinal=0,
    )
    assert r1["valid"] and r1["count"] == 2

    req = types.SimpleNamespace(task_id=tid, attempt=1, lease_token=tok, expected_count=2, sha256="")
    fin = store.finalize(req)
    assert fin.valid and fin.count == 2 and fin.receipt

    conn.tasks[tid] = ("SUCCEEDED", 1, tok, True, 1)
    assert store.visible_version(tid) == 1

    ver_req = types.SimpleNamespace(
        task_id=tid, attempt=1, lease_token=tok, expected_count=2, sha256=fin.sha256, receipt=fin.receipt
    )
    assert store.verify(ver_req).valid is True

    page = store.page(tid, 0, 10)
    assert len(page) == 2
    assert page[0]["symbol"] == "000001.SZ" and math.isclose(page[0]["value"], 1.25)
    assert page[1]["symbol"] == "000002.SZ" and math.isclose(page[1]["value"], -0.5)


def test_redis_fpcl_columnar_cache_and_fallback():
    vals = [1.5, 2.5, float("nan"), -3.25]
    raw_frame = encode_columnar_block(vals, dtype=DTYPE_F64, compress=False)
    cmp_frame = encode_columnar_block(vals, dtype=DTYPE_F64, compress=True)
    for frame in (raw_frame, cmp_frame):
        dtype, count, raw = decode_columnar_block(frame)
        assert dtype == DTYPE_F64 and count == 4
        arr = array.array("d")
        arr.frombytes(raw)
        assert arr[0] == 1.5 and arr[1] == 2.5 and math.isnan(arr[2]) and arr[3] == -3.25

    fake = _FakeRedis()
    cache = Cache(client=fake)
    k1 = make_cache_key("v20260101", "market", "close")
    k2 = make_cache_key("v20260101", "market", "volume")
    assert cache.store([(k1, raw_frame), (k2, encode_columnar_block([10, 20, 30], dtype=DTYPE_I64))]) == 2

    got = cache.get_batch([k1, k2, make_cache_key("v20260101", "market", "missing")])
    assert set(got.keys()) == {k1, k2}
    assert cache.stats["hits"] == 2 and cache.stats["misses"] == 1

    # Version invalidation
    assert cache.invalidate_version("v20260101", "market") == 2
    assert cache.get_batch([k1]) == {}

    # Graceful fallback on Redis failure
    fake.fail = True
    assert cache.get_batch([k1]) == {}
    assert cache.errors >= 1
    assert cache.stats["fallbacks"] >= 1
