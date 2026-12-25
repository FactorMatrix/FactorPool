"""Authoritative PostgreSQL relational long-table market reads & COPY bulk writes.

Replaces legacy bytea matrix block storage (`market_matrix_blocks`, `cn_stock_daily_bar` bytea,
`cn_stock_daily_return`, `cn_stock_daily_adj_factor`). Derived series (returns, dynamic forward
adjustments) are computed on-the-fly in C++20 rather than persisted in PostgreSQL.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Iterable, Sequence

from . import transaction

LONG_TABLE_STORAGE_FORMAT = "long-table-v2"

DAILY_BAR_COLUMNS = (
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "adj_factor",
    "is_suspended",
)

NUMERIC_BAR_FIELDS = ("open", "high", "low", "close", "prev_close", "volume", "amount", "adj_factor")


class MarketSnapshotNotFound(LookupError):
    pass


def _copy_escape(value: Any) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return r"\N"
        return repr(value)
    text = str(value)
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


class PostgresMarketSource:
    """Reads and bulk-writes relational long-table market bars without NumPy/Pandas."""

    def __init__(self, connection=None, *, verify_reads: bool = True):
        self.connection = connection
        self.verify_reads = verify_reads
        self.stats = dict(pg_queries=0, pg_rows=0, pg_snapshots=0)

    def validate(self, check_prepared=None) -> dict[str, int]:
        """Verify published long-table market snapshots are readable."""
        with transaction(self.connection, readonly=True) as conn:
            if conn.execute("SELECT to_regclass('public.market_snapshots')").fetchone()[0] is None:
                return dict(snapshots=0, rows=0)
            identities = conn.execute(
                "SELECT id FROM market_snapshots WHERE manifest->>'storage_format'=%s ORDER BY id",
                (LONG_TABLE_STORAGE_FORMAT,),
            ).fetchall()
        counts = dict(snapshots=0, rows=0)
        for (identity,) in identities:
            snap = self.snapshot(identity)
            with transaction(self.connection, readonly=True) as conn:
                row_count = conn.execute(
                    "SELECT count(*) FROM cn_stock_daily_bar WHERE snapshot_id=%s",
                    (identity,),
                ).fetchone()[0]
            counts["snapshots"] += 1
            counts["rows"] += int(row_count)
            if check_prepared is not None:
                check_prepared(snap)
        return counts

    def snapshot(self, snapshot_id: str | None = None) -> dict[str, Any]:
        with transaction(self.connection, readonly=True) as conn:
            if snapshot_id:
                row = conn.execute(
                    "SELECT id,market,asset_class,freq,manifest,symbols,dates,fields,created_at "
                    "FROM market_snapshots WHERE id=%s",
                    (snapshot_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id,market,asset_class,freq,manifest,symbols,dates,fields,created_at "
                    "FROM market_snapshots WHERE manifest->>'storage_format'=%s "
                    "ORDER BY created_at DESC,id DESC LIMIT 1",
                    (LONG_TABLE_STORAGE_FORMAT,),
                ).fetchone()
            if row is None:
                raise MarketSnapshotNotFound("Market snapshot is unavailable; import it explicitly first")
            identity, market, asset_class, freq, manifest, symbols, dates, fields, created = row
        self.stats["pg_snapshots"] += 1
        return {
            "snapshot_id": identity,
            "market": market,
            "asset_class": asset_class,
            "freq": freq,
            "manifest": manifest,
            "symbols": list(symbols),
            "dates": list(dates),
            "fields": list(fields),
            "created_at": created.isoformat() if hasattr(created, "isoformat") else str(created),
            "storage_format": manifest.get("storage_format", LONG_TABLE_STORAGE_FORMAT),
            "cache": {
                "version": os.environ.get("FACTORPOOL_CACHE_VERSION", "v2"),
                "codec": os.environ.get("FACTORPOOL_CACHE_CODEC", "fpcl-raw"),
                "chunk_max_bytes": int(os.environ.get("FACTORPOOL_CACHE_CHUNK_MAX_BYTES", "4194304")),
            },
        }

    def write_daily_bars_copy(
        self,
        snapshot_id: str,
        rows: Iterable[Sequence[Any]],
        *,
        market: str = "CN",
        asset_class: str = "EQUITY",
        freq: str = "1d",
        manifest: dict[str, Any] | None = None,
        symbols: Sequence[str] | None = None,
        dates: Sequence[str] | None = None,
    ) -> int:
        """Bulk-write long-table daily bars using PostgreSQL COPY (with INSERT fallback)."""
        row_list = list(rows)
        sym_set = sorted({str(r[1]) for r in row_list}) if symbols is None else list(symbols)
        date_set = sorted({str(r[0]) for r in row_list}) if dates is None else list(dates)
        snap_manifest = dict(manifest or {})
        snap_manifest["storage_format"] = LONG_TABLE_STORAGE_FORMAT
        snap_manifest["row_count"] = len(row_list)

        with transaction(self.connection) as conn:
            conn.execute(
                "INSERT INTO market_snapshots(id,market,asset_class,freq,manifest,symbols,dates,fields) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO UPDATE SET manifest=excluded.manifest,symbols=excluded.symbols,"
                "dates=excluded.dates,fields=excluded.fields",
                (
                    snapshot_id,
                    market,
                    asset_class,
                    freq,
                    json.dumps(snap_manifest),
                    json.dumps(sym_set),
                    json.dumps(date_set),
                    json.dumps(list(NUMERIC_BAR_FIELDS)),
                ),
            )
            if not row_list:
                return 0
            copy_sql = (
                "COPY cn_stock_daily_bar("
                "snapshot_id,trade_date,symbol,open,high,low,close,prev_close,volume,amount,adj_factor,is_suspended"
                ") FROM STDIN"
            )
            if hasattr(conn, "cursor"):
                cur = conn.cursor()
                if hasattr(cur, "copy"):
                    with cur.copy(copy_sql) as copy:
                        for r in row_list:
                            line = "\t".join([_copy_escape(snapshot_id)] + [_copy_escape(v) for v in r]) + "\n"
                            copy.write(line)
                    self.stats["pg_rows"] += len(row_list)
                    return len(row_list)
            # Fallback for drivers/mocks without psycopg3 cursor.copy()
            insert_sql = (
                "INSERT INTO cn_stock_daily_bar("
                "snapshot_id,trade_date,symbol,open,high,low,close,prev_close,volume,amount,adj_factor,is_suspended"
                ") VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(snapshot_id,trade_date,symbol) DO UPDATE SET "
                "open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,"
                "prev_close=excluded.prev_close,volume=excluded.volume,amount=excluded.amount,"
                "adj_factor=excluded.adj_factor,is_suspended=excluded.is_suspended"
            )
            for r in row_list:
                conn.execute(insert_sql, (snapshot_id, *r))
            self.stats["pg_rows"] += len(row_list)
            return len(row_list)

    def read_long_table_columns(
        self,
        snapshot_id: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        symbols: Sequence[str] | None = None,
        fields: Sequence[str] | None = None,
    ) -> dict[str, list[Any]]:
        """Query relational long-table bars and return pure-Python columnar buffers for C++20 ingestion."""
        req_fields = tuple(fields) if fields else ("open", "high", "low", "close", "prev_close", "volume", "amount")
        for f in req_fields:
            if f not in NUMERIC_BAR_FIELDS and f != "is_suspended":
                raise ValueError(f"Unsupported daily bar column: {f}")

        cols = ("trade_date", "symbol") + req_fields
        clauses = ["snapshot_id=%s"]
        params: list[Any] = [snapshot_id]
        if start_date is not None:
            clauses.append("trade_date >= %s")
            params.append(start_date)
        if end_date is not None:
            clauses.append("trade_date <= %s")
            params.append(end_date)
        if symbols:
            clauses.append("symbol = ANY(%s)")
            params.append(list(symbols))

        sql = (
            f"SELECT {', '.join(cols)} FROM cn_stock_daily_bar "
            f"WHERE {' AND '.join(clauses)} ORDER BY trade_date, symbol"
        )
        with transaction(self.connection, readonly=True) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        self.stats["pg_queries"] += 1
        self.stats["pg_rows"] += len(rows)

        out: dict[str, list[Any]] = {c: [] for c in cols}
        nan = float("nan")
        for row in rows:
            out["trade_date"].append(row[0].isoformat() if hasattr(row[0], "isoformat") else str(row[0]))
            out["symbol"].append(str(row[1]))
            for idx, field in enumerate(req_fields, start=2):
                val = row[idx]
                if field == "is_suspended":
                    out[field].append(bool(val) if val is not None else False)
                else:
                    out[field].append(float(val) if val is not None else nan)
        return out
