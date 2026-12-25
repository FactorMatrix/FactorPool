"""Unit tests for Round 2: PostgreSQL FQDB-aligned long tables, factor-artifact decoupling,
legacy bytea migration + verification + idempotency, and Redis FPCL columnar cache."""
from __future__ import annotations

import array
import json
import math
import pathlib
import struct
import types
import uuid
import zlib

import pytest

from services.data_service.postgres.market import LONG_TABLE_STORAGE_FORMAT, PostgresMarketSource
from services.data_service.postgres.migration import LegacyByteaMigrator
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
    """In-memory mock connection simulating psycopg3 transaction/execute/copy + legacy tables."""

    def __init__(self):
        self.snapshots: dict[str, tuple] = {}
        self.daily_bars: dict[tuple[str, str, str], tuple] = {}
        self.factor_artifacts: dict[str, dict] = {}
        self.factor_values: dict[tuple[str, str, str], tuple] = {}
        self.upload_chunks: dict[tuple[str, int, int], tuple[int, str]] = {}
        self.publications: dict[str, tuple] = {}
        self.tasks: dict[str, tuple] = {}
        self.copy_ops: list[tuple[str, list[str]]] = []
        # Optional legacy bytea tables for migration tests
        self.legacy_tables: set[str] = set()
        self.legacy_market_blocks: dict[str, list[tuple[str, bytes]]] = {}
        self.legacy_factor_axes: dict[str, tuple[int, list[str], list[str]]] = {}
        self.legacy_factor_chunks: dict[tuple[str, int], list[tuple[int, int, int, bytes]]] = {}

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
                    key = (vals[0], vals[1], vals[2])
                    self.daily_bars[key] = (
                        vals[0], vals[1], vals[2],
                        *(float(x) if x is not None else None for x in vals[3:11]),
                        vals[11] == "t",
                    )
                elif "cn_stock_factor_values" in sql:
                    key = (vals[0], vals[1], vals[2])
                    self.factor_values[key] = (
                        vals[0], vals[1], vals[2],
                        float(vals[3]) if vals[3] is not None else None,
                        vals[4] == "t",
                    )

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql: str, params=()):
        s = " ".join(sql.split())
        if s.startswith("SET TRANSACTION"):
            return _FakeResult([])
        if s.startswith("SELECT to_regclass("):
            tbl = params[0].split(".")[-1] if params else s.split("'")[1].split(".")[-1]
            return _FakeResult([(tbl if tbl in self.legacy_tables or tbl == "market_snapshots" else None,)])
        if s.startswith("INSERT INTO market_snapshots"):
            sid, mkt, ac, freq, manifest, syms, dates, fields = params
            self.snapshots[sid] = (
                sid, mkt, ac, freq,
                json.loads(manifest), json.loads(syms), json.loads(dates), json.loads(fields),
                "2026-01-01T00:00:00Z",
            )
            return _FakeResult([])
        if s.startswith("UPDATE market_snapshots SET manifest=%s WHERE id=%s"):
            row = self.snapshots[params[1]]
            self.snapshots[params[1]] = (*row[:4], json.loads(params[0]), *row[5:])
            return _FakeResult([])
        if "SELECT market,asset_class,freq,manifest,symbols,dates FROM market_snapshots WHERE id=%s" in s:
            row = self.snapshots.get(params[0])
            return _FakeResult([(row[1], row[2], row[3], row[4], row[5], row[6])] if row else [])
        if "FROM market_snapshots WHERE id=%s" in s:
            row = self.snapshots.get(params[0])
            return _FakeResult([row] if row else [])
        if "FROM market_matrix_blocks WHERE snapshot_id=%s" in s:
            return _FakeResult(self.legacy_market_blocks.get(params[0], []))
        if "INSERT INTO cn_stock_daily_bar(" in s:
            key = (params[0], params[1], params[2])
            self.daily_bars[key] = tuple(params)
            return _FakeResult([])
        if "FROM cn_stock_daily_bar WHERE" in s:
            self._flush_copy_ops()
            sid = params[0]
            rows = [r for r in self.daily_bars.values() if r[0] == sid]
            rows.sort(key=lambda r: (r[1], r[2]))
            col_map = {
                "trading_date": 1, "instrument": 2, "open": 3, "high": 4, "low": 5,
                "close": 6, "prev_close": 7, "volume": 8, "amount": 9, "adj_factor": 10, "is_suspended": 11,
            }
            select_part = s.split("SELECT ", 1)[1].split(" FROM ", 1)[0]
            cols = [c.strip() for c in select_part.split(",")]
            return _FakeResult([tuple(r[col_map[c]] for c in cols) for r in rows])
        if "FROM research_tasks WHERE id=%s FOR UPDATE" in s:
            row = self.tasks.get(params[0])
            return _FakeResult([row] if row else [])
        if "SELECT status,result_attempt FROM research_tasks" in s:
            row = self.tasks.get(params[0])
            return _FakeResult([(row[0], row[4])] if row else [])
        if "SELECT artifact_id,is_finalized FROM factor_artifacts WHERE factor_key=%s AND context_fingerprint=%s" in s:
            for art in self.factor_artifacts.values():
                if art["factor_key"] == params[0] and art["context_fingerprint"] == params[1]:
                    return _FakeResult([(art["artifact_id"], art["is_finalized"])])
            return _FakeResult([])
        if "SELECT artifact_id FROM factor_artifacts WHERE factor_key=%s AND context_fingerprint=%s" in s:
            for art in self.factor_artifacts.values():
                if art["factor_key"] == params[0] and art["context_fingerprint"] == params[1]:
                    return _FakeResult([(art["artifact_id"],)])
            return _FakeResult([])
        if "SELECT row_count,sha256,storage_format,is_finalized FROM factor_artifacts WHERE artifact_id=%s" in s:
            art = self.factor_artifacts.get(params[0])
            return _FakeResult([(art["row_count"], art["sha256"], art["storage_format"], art["is_finalized"])] if art else [])
        if s.startswith("INSERT INTO factor_artifacts("):
            if "VALUES(%s,%s,%s,%s,0,'',%s,false)" in s:
                aid, fk, fp, dv, fmt = params
                rc, sha, fin = 0, "", False
            else:
                aid, fk, fp, dv, rc, sha, fmt = params
                fin = True
            for existing in self.factor_artifacts.values():
                if existing["factor_key"] == fk and existing["context_fingerprint"] == fp:
                    return _FakeResult([])
            self.factor_artifacts[aid] = {
                "artifact_id": aid, "factor_key": fk, "context_fingerprint": fp,
                "data_version": dv, "row_count": rc, "sha256": sha,
                "storage_format": fmt, "is_finalized": fin,
            }
            return _FakeResult([])
        if s.startswith("UPDATE factor_artifacts SET row_count=%s,sha256=%s,is_finalized=true WHERE artifact_id=%s"):
            art = self.factor_artifacts[params[2]]
            art["row_count"] = params[0]
            art["sha256"] = params[1]
            art["is_finalized"] = True
            return _FakeResult([])
        if "INSERT INTO cn_stock_factor_values(" in s:
            key = (params[0], params[1], params[2])
            self.factor_values[key] = tuple(params)
            return _FakeResult([])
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
        if "SELECT count(*) FROM cn_stock_factor_values WHERE artifact_id=%s" in s:
            self._flush_copy_ops()
            cnt = sum(1 for r in self.factor_values.values() if r[0] == params[0])
            return _FakeResult([(cnt,)])
        if "SELECT attempt,row_count,sha256,receipt,storage_format,artifact_id FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([(pub[1], pub[2], pub[3], pub[4], pub[5], pub[0])] if pub else [])
        if "SELECT artifact_id,row_count,sha256,storage_format FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([(pub[0], pub[2], pub[3], pub[5])] if pub else [])
        if "SELECT artifact_id,storage_format FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([(pub[0], pub[5])] if pub else [])
        if "SELECT attempt,storage_format FROM factor_value_publications" in s:
            pub = self.publications.get(params[0])
            return _FakeResult([(pub[1], pub[5])] if pub else [])
        if "INSERT INTO factor_value_publications(" in s:
            # task_id, artifact_id, attempt, row_count, sha256, receipt, storage_format
            self.publications[params[0]] = (params[1], params[2], params[3], params[4], params[5], params[6])
            return _FakeResult([])
        if "SELECT trading_time,instrument,value,is_valid FROM cn_stock_factor_values WHERE artifact_id=%s ORDER BY trading_time,instrument OFFSET %s LIMIT %s" in s:
            self._flush_copy_ops()
            art_id, offset, limit = params
            rows = sorted((r[1], r[2], r[3], r[4]) for r in self.factor_values.values() if r[0] == art_id)
            return _FakeResult(rows[offset : offset + limit])
        if "SELECT trading_time,instrument,value,is_valid FROM cn_stock_factor_values WHERE artifact_id=%s ORDER BY trading_time,instrument" in s:
            self._flush_copy_ops()
            art_id = params[0]
            rows = sorted((r[1], r[2], r[3], r[4]) for r in self.factor_values.values() if r[0] == art_id)
            return _FakeResult(rows)
        if "FROM factor_value_matrix_axes WHERE task_id=%s" in s:
            row = self.legacy_factor_axes.get(params[0])
            return _FakeResult([row] if row else [])
        if "FROM factor_value_matrix_chunks WHERE task_id=%s AND attempt=%s" in s:
            return _FakeResult(self.legacy_factor_chunks.get((params[0], params[1]), []))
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


def test_schema_fqdb_naming_and_artifact_decoupling():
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
        assert legacy not in schema
    assert "cn_stock_daily_bar" in schema
    assert "trading_date date NOT NULL" in schema
    assert "instrument text NOT NULL" in schema
    assert "factor_artifacts" in schema
    assert "CHECK (NOT (market = 'CN' AND asset_class = 'EQUITY' AND freq = '1d'))" in schema


def test_postgres_market_long_table_copy_and_overlap_guard():
    conn = _FakePGConn()
    src = PostgresMarketSource(conn)
    rows = [
        ("2025-01-02", "000001.SZ", 10.0, 10.5, 9.8, 10.2, 10.0, 1000.0, 10200.0, 1.0, False),
        ("2025-01-02", "000002.SZ", 20.0, 20.6, 19.9, 20.4, 20.0, 2000.0, 40800.0, 1.0, False),
        ("2025-01-03", "000001.SZ", 10.2, 10.8, 10.1, 10.6, 10.2, 1500.0, 15900.0, 1.0, False),
    ]
    written = src.write_daily_bars_copy("snap_fqdb_v2", rows)
    assert written == 3

    cols = src.read_long_table_columns("snap_fqdb_v2", fields=("close", "volume"))
    assert cols["trading_date"] == ["2025-01-02", "2025-01-02", "2025-01-03"]
    assert cols["instrument"] == ["000001.SZ", "000002.SZ", "000001.SZ"]
    assert cols["close"] == [10.2, 20.4, 10.6]

    # Guard prevents writing CN EQUITY 1d into market_bar_long
    with pytest.raises(ValueError, match="cn_stock_daily_bar"):
        src.write_multi_market_bars_copy("snap_fqdb_v2", "CN", "EQUITY", "1d", [])


def test_factor_artifact_decoupling_and_cross_task_reuse():
    conn = _FakePGConn()
    store = ValueStore(conn)

    task1 = str(uuid.uuid4())
    token1 = str(uuid.uuid4())
    task2 = str(uuid.uuid4())
    token2 = str(uuid.uuid4())
    conn.tasks[task1] = ("RUNNING", 1, token1, True, None)
    conn.tasks[task2] = ("RUNNING", 1, token2, True, None)

    factor_key = "CS:cs_rank(TS:ts_mean(F:close;w=20))"
    ctx_fp = "ctx:snap_v2|v=v1|T=2|N=2"

    art_id, already_done = store.find_or_create_artifact(factor_key, ctx_fp, data_version="v1")
    assert already_done is False

    rows = [
        ("2025-01-02T15:00:00Z", "000001.SZ", 0.25, True),
        ("2025-01-02T15:00:00Z", "000002.SZ", 0.75, True),
        ("2025-01-03T15:00:00Z", "000001.SZ", 0.80, True),
        ("2025-01-03T15:00:00Z", "000002.SZ", None, False),
    ]
    staged = store.stage_long_rows(task1, 1, token1, rows, ordinal=0, artifact_id=art_id)
    assert staged["count"] == 4

    fin = store.finalize(types.SimpleNamespace(
        task_id=task1, attempt=1, lease_token=token1, expected_count=4, sha256="", artifact_id=art_id
    ))
    assert (fin.valid if hasattr(fin, "valid") else fin["valid"]) is True

    # Task 2 sweeps different delay/decay on the SAME factor -> reuses artifact with ZERO copy!
    art_id2, already_done2 = store.find_or_create_artifact(factor_key, ctx_fp, data_version="v1")
    assert art_id2 == art_id
    assert already_done2 is True

    bound = store.bind_task_to_artifact(task2, 1, token2, art_id2)
    assert (bound.valid if hasattr(bound, "valid") else bound["valid"]) is True
    assert (bound.count if hasattr(bound, "count") else bound["count"]) == 4
    assert len(conn.factor_values) == 4  # No duplicate rows written!

    page_t1 = store.page(task1, 0, 10)
    page_t2 = store.page(task2, 0, 10)
    assert page_t1 == page_t2
    assert page_t2[0]["instrument"] == "000001.SZ"


def test_legacy_bytea_migration_verification_and_idempotency():
    conn = _FakePGConn()
    conn.legacy_tables = {"market_matrix_blocks", "factor_value_matrix_axes", "factor_value_matrix_chunks"}

    # Seed legacy market_matrix_blocks (one raw, one zlib-compressed)
    sid = "snap_legacy_001"
    dates = ["2024-01-02", "2024-01-03"]
    syms = ["000001.SZ", "000002.SZ"]
    conn.snapshots[sid] = (sid, "CN", "EQUITY", "1d", {"storage_format": "bytea-v1"}, syms, dates, ["close", "volume"], "2024-01-03")
    close_blob = struct.pack("<4d", 10.5, 20.5, 11.0, float("nan"))
    vol_blob = zlib.compress(struct.pack("<4d", 1000.0, 2000.0, 1500.0, float("nan")))
    conn.legacy_market_blocks[sid] = [("close", close_blob), ("volume", vol_blob)]

    migrator = LegacyByteaMigrator(conn)
    dry = migrator.migrate_market_snapshot(sid, dry_run=True)
    assert dry.ok and dry.rows_migrated == 3 and len(conn.daily_bars) == 0

    rep1 = migrator.migrate_market_snapshot(sid, dry_run=False)
    assert rep1.ok and rep1.rows_migrated == 3 and rep1.rows_verified == 3
    assert rep1.non_null_values_verified == 6

    # Re-run migration -> idempotent (still 3 rows, 0 mismatches)
    rep2 = migrator.migrate_market_snapshot(sid, dry_run=False)
    assert rep2.ok and rep2.rows_verified == 3 and len(conn.daily_bars) == 3

    # Seed legacy factor_value_matrix_axes + chunks
    tid = str(uuid.uuid4())
    conn.legacy_factor_axes[tid] = (1, ["2024-01-02T15:00:00Z", "2024-01-03T15:00:00Z"], syms)
    chunk_blob = zlib.compress(struct.pack("<4d", 0.123, -0.456, 0.789, float("nan")))
    conn.legacy_factor_chunks[(tid, 1)] = [(0, 0, 2, chunk_blob)]

    frep1 = migrator.migrate_factor_task(tid, dry_run=False)
    assert frep1.ok and frep1.rows_migrated == 4 and frep1.rows_verified == 4
    assert frep1.non_null_values_verified == 3

    # Idempotent re-run
    frep2 = migrator.migrate_factor_task(tid, dry_run=False)
    assert frep2.ok and frep2.rows_verified == 4 and len(conn.factor_values) == 4


def test_redis_fpcl_columnar_codec_and_fallback():
    vals = array.array("d", [1.25, -3.5, float("nan"), 42.0])
    frame = encode_columnar_block(vals, dtype=DTYPE_F64)
    dtype, count, payload = decode_columnar_block(frame)
    assert dtype == DTYPE_F64 and count == 4
    decoded = array.array("d")
    decoded.frombytes(payload)
    assert decoded[0] == 1.25 and math.isnan(decoded[2]) and decoded[3] == 42.0

    # Corrupt byte triggers CRC32 rejection
    corrupt = bytearray(frame)
    corrupt[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        decode_columnar_block(bytes(corrupt))

    fake = _FakeRedis()
    cache = Cache(client=fake)
    key = make_cache_key("v1", "market", "snap1:close")
    assert cache.store([(key, frame)]) == 1
    got = cache.get_batch([key])
    assert key in got
    _, _, raw_got = decode_columnar_block(got[key])
    arr = array.array("d")
    arr.frombytes(raw_got)
    assert arr[3] == 42.0

    # Automatic fallback when Redis fails
    fake.fail = True
    got_down = cache.get_batch([key])
    assert got_down == {}
    assert cache.errors >= 1
