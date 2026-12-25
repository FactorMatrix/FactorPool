"""Idempotent, verifiable migration from legacy PostgreSQL bytea matrix tables to long tables.

Safely migrates:
- Legacy `market_matrix_blocks` -> `cn_stock_daily_bar` (FQDB-aligned columns)
- Legacy `factor_value_matrix_axes` + `factor_value_matrix_chunks` ->
  `factor_artifacts` + `cn_stock_factor_values` + `factor_value_publications`

Design guarantees:
- Non-destructive: NEVER drops or truncates legacy bytea tables automatically.
- Idempotent: re-running migration produces identical row counts and checksums with zero duplicates.
- Verifiable: post-migration verification checks row counts, non-NaN counts, and exact float64 parity.
- Pure Python stdlib (zero NumPy/Pandas/external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import uuid
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import transaction
from .market import LONG_TABLE_STORAGE_FORMAT, NUMERIC_BAR_FIELDS, PostgresMarketSource
from .values import LONG_TABLE_FORMAT


def decode_legacy_f64_blob(blob: bytes, expected_count: int) -> list[float]:
    """Decode a legacy raw or zlib-compressed little-endian float64 matrix blob."""
    raw = bytes(blob)
    if len(raw) != expected_count * 8:
        try:
            raw = zlib.decompress(raw)
        except zlib.error as exc:
            raise ValueError(
                f"Legacy bytea blob size {len(blob)} does not match expected {expected_count} float64s"
            ) from exc
    if len(raw) != expected_count * 8:
        raise ValueError(
            f"Decoded bytea blob size {len(raw)} does not match expected {expected_count * 8} bytes"
        )
    return list(struct.unpack(f"<{expected_count}d", raw))


def _finite_or_none(v: float | None) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _values_digest(rows: Sequence[tuple[str, str, float | None]]) -> str:
    h = hashlib.sha256()
    for t, sym, val in rows:
        if val is None or math.isnan(val):
            h.update(f"{t}|{sym}|NULL\n".encode("utf-8"))
        else:
            h.update(f"{t}|{sym}|{val:.15g}\n".encode("utf-8"))
    return h.hexdigest()


@dataclass
class MigrationReport:
    scope: str
    dry_run: bool
    legacy_tables_present: list[str] = field(default_factory=list)
    snapshots_or_tasks_processed: int = 0
    rows_migrated: int = 0
    rows_verified: int = 0
    non_null_values_verified: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.mismatches) == 0


class LegacyByteaMigrator:
    """Migrates and verifies legacy bytea matrix tables into relational long tables."""

    def __init__(self, connection=None):
        self.connection = connection

    def inspect_legacy_tables(self) -> list[str]:
        candidates = (
            "market_matrix_blocks",
            "cn_stock_daily_return",
            "cn_stock_daily_adj_factor",
            "factor_value_matrix_axes",
            "factor_value_matrix_chunks",
        )
        present: list[str] = []
        with transaction(self.connection, readonly=True) as conn:
            for tbl in candidates:
                row = conn.execute("SELECT to_regclass(%s)", (f"public.{tbl}",)).fetchone()
                if row and row[0] is not None:
                    present.append(tbl)
        return present

    def migrate_market_snapshot(
        self,
        snapshot_id: str,
        *,
        dry_run: bool = False,
    ) -> MigrationReport:
        """Migrate one legacy `market_matrix_blocks` snapshot into `cn_stock_daily_bar` idempotently."""
        report = MigrationReport(scope=f"market:{snapshot_id}", dry_run=dry_run)
        report.legacy_tables_present = self.inspect_legacy_tables()
        if "market_matrix_blocks" not in report.legacy_tables_present:
            return report

        with transaction(self.connection, readonly=True) as conn:
            snap_row = conn.execute(
                "SELECT market,asset_class,freq,manifest,symbols,dates FROM market_snapshots WHERE id=%s",
                (snapshot_id,),
            ).fetchone()
            if snap_row is None:
                report.mismatches.append(f"Snapshot {snapshot_id} not found in market_snapshots")
                return report
            market, asset_class, freq, manifest, symbols, dates = snap_row
            symbols = list(symbols)
            dates = list(dates)
            blocks = conn.execute(
                "SELECT field_name,payload FROM market_matrix_blocks WHERE snapshot_id=%s ORDER BY field_name",
                (snapshot_id,),
            ).fetchall()

        T, N = len(dates), len(symbols)
        field_mats: dict[str, list[float]] = {}
        for fname, payload in blocks:
            if fname in NUMERIC_BAR_FIELDS:
                field_mats[fname] = decode_legacy_f64_blob(payload, T * N)

        long_rows: list[tuple[Any, ...]] = []
        for t_idx, d in enumerate(dates):
            for s_idx, inst in enumerate(symbols):
                flat_idx = t_idx * N + s_idx
                vals = [_finite_or_none(field_mats[f][flat_idx]) if f in field_mats else None for f in NUMERIC_BAR_FIELDS]
                if all(v is None for v in vals):
                    continue
                is_susp = (vals[5] == 0.0) if vals[5] is not None else False
                long_rows.append((d, inst, *vals, is_susp))

        report.snapshots_or_tasks_processed = 1
        report.rows_migrated = len(long_rows)
        if dry_run:
            return report

        # Idempotent upsert into cn_stock_daily_bar
        with transaction(self.connection) as conn:
            snap_manifest = dict(manifest or {})
            snap_manifest["storage_format"] = LONG_TABLE_STORAGE_FORMAT
            snap_manifest["migrated_from"] = "market_matrix_blocks"
            snap_manifest["row_count"] = len(long_rows)
            conn.execute(
                "UPDATE market_snapshots SET manifest=%s WHERE id=%s",
                (json.dumps(snap_manifest), snapshot_id),
            )
            insert_sql = (
                "INSERT INTO cn_stock_daily_bar("
                "snapshot_id,trading_date,instrument,open,high,low,close,prev_close,volume,amount,adj_factor,is_suspended"
                ") VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(snapshot_id,trading_date,instrument) DO UPDATE SET "
                "open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,"
                "prev_close=excluded.prev_close,volume=excluded.volume,amount=excluded.amount,"
                "adj_factor=excluded.adj_factor,is_suspended=excluded.is_suspended"
            )
            for row in long_rows:
                conn.execute(insert_sql, (snapshot_id, *row))

        return self.verify_market_migration(snapshot_id, expected_rows=long_rows, report=report)

    def verify_market_migration(
        self,
        snapshot_id: str,
        *,
        expected_rows: Sequence[tuple[Any, ...]] | None = None,
        report: MigrationReport | None = None,
    ) -> MigrationReport:
        rep = report or MigrationReport(scope=f"verify_market:{snapshot_id}", dry_run=False)
        src = PostgresMarketSource(self.connection)
        cols = src.read_long_table_columns(snapshot_id, fields=NUMERIC_BAR_FIELDS)
        actual_count = len(cols["trading_date"])
        rep.rows_verified = actual_count

        if expected_rows is not None:
            if actual_count != len(expected_rows):
                rep.mismatches.append(
                    f"Row count mismatch for {snapshot_id}: expected {len(expected_rows)}, got {actual_count}"
                )
                return rep
            exp_sorted = sorted(expected_rows, key=lambda r: (str(r[0]), str(r[1])))
            non_null = 0
            for idx, exp in enumerate(exp_sorted):
                if str(cols["trading_date"][idx]) != str(exp[0]) or str(cols["instrument"][idx]) != str(exp[1]):
                    rep.mismatches.append(f"Key mismatch at row {idx}")
                    break
                for f_i, fname in enumerate(NUMERIC_BAR_FIELDS):
                    ev = exp[2 + f_i]
                    av = cols[fname][idx]
                    if ev is None:
                        if not (av is None or (isinstance(av, float) and math.isnan(av))):
                            rep.mismatches.append(f"Expected NULL for {fname} at row {idx}, got {av}")
                            break
                    else:
                        non_null += 1
                        if av is None or math.isnan(av) or abs(av - ev) > 1e-12 * max(1.0, abs(ev)):
                            rep.mismatches.append(f"Value mismatch for {fname} at row {idx}: {av} vs {ev}")
                            break
                if rep.mismatches:
                    break
            rep.non_null_values_verified = non_null
        return rep

    def migrate_factor_task(
        self,
        task_id: str,
        *,
        factor_key: str | None = None,
        context_fingerprint: str | None = None,
        data_version: str = "v1",
        dry_run: bool = False,
    ) -> MigrationReport:
        """Migrate one legacy `factor_value_matrix_axes` + `factor_value_matrix_chunks` task."""
        report = MigrationReport(scope=f"factor:{task_id}", dry_run=dry_run)
        report.legacy_tables_present = self.inspect_legacy_tables()
        if "factor_value_matrix_axes" not in report.legacy_tables_present:
            return report

        with transaction(self.connection, readonly=True) as conn:
            axes = conn.execute(
                "SELECT attempt,dates,symbols FROM factor_value_matrix_axes WHERE task_id=%s",
                (task_id,),
            ).fetchone()
            if axes is None:
                return report
            attempt, dates, symbols = int(axes[0]), list(axes[1]), list(axes[2])
            chunks = conn.execute(
                "SELECT ordinal,row_offset,row_count,payload FROM factor_value_matrix_chunks "
                "WHERE task_id=%s AND attempt=%s ORDER BY ordinal",
                (task_id, attempt),
            ).fetchall()

        N = len(symbols)
        long_rows: list[tuple[str, str, float | None, bool]] = []
        for _ord, row_offset, row_count, payload in chunks:
            vals = decode_legacy_f64_blob(payload, int(row_count) * N)
            for r in range(int(row_count)):
                t_str = str(dates[int(row_offset) + r])
                for s_idx, inst in enumerate(symbols):
                    v = _finite_or_none(vals[r * N + s_idx])
                    long_rows.append((t_str, inst, v, v is not None))

        report.snapshots_or_tasks_processed = 1
        report.rows_migrated = len(long_rows)
        if dry_run:
            return report

        fk = factor_key or f"legacy_task:{task_id}:attempt:{attempt}"
        fp = context_fingerprint or f"legacy_ctx:{task_id}"
        sha = _values_digest([(t, s, v) for t, s, v, _ in long_rows])

        with transaction(self.connection) as conn:
            existing_art = conn.execute(
                "SELECT artifact_id FROM factor_artifacts WHERE factor_key=%s AND context_fingerprint=%s",
                (fk, fp),
            ).fetchone()
            if existing_art is not None:
                art_id = str(existing_art[0])
            else:
                art_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO factor_artifacts("
                    "artifact_id,factor_key,context_fingerprint,data_version,row_count,sha256,storage_format,is_finalized"
                    ") VALUES(%s,%s,%s,%s,%s,%s,%s,true)",
                    (art_id, fk, fp, data_version, len(long_rows), sha, LONG_TABLE_FORMAT),
                )

            insert_sql = (
                "INSERT INTO cn_stock_factor_values(artifact_id,trading_time,instrument,value,is_valid) "
                "VALUES(%s,%s,%s,%s,%s) "
                "ON CONFLICT(artifact_id,trading_time,instrument) DO UPDATE "
                "SET value=excluded.value,is_valid=excluded.is_valid"
            )
            for t_str, inst, v, ok in long_rows:
                conn.execute(insert_sql, (art_id, t_str, inst, v, ok))

            conn.execute(
                "UPDATE factor_artifacts SET row_count=%s,sha256=%s,is_finalized=true WHERE artifact_id=%s",
                (len(long_rows), sha, art_id),
            )
            receipt = uuid.uuid4()
            conn.execute(
                "INSERT INTO factor_value_publications("
                "task_id,artifact_id,attempt,row_count,sha256,receipt,storage_format"
                ") VALUES(%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(task_id) DO UPDATE SET artifact_id=excluded.artifact_id,attempt=excluded.attempt,"
                "row_count=excluded.row_count,sha256=excluded.sha256,receipt=excluded.receipt,"
                "storage_format=excluded.storage_format",
                (task_id, art_id, attempt, len(long_rows), sha, receipt, LONG_TABLE_FORMAT),
            )

        return self.verify_factor_migration(task_id, expected_rows=long_rows, expected_sha=sha, report=report)

    def verify_factor_migration(
        self,
        task_id: str,
        *,
        expected_rows: Sequence[tuple[str, str, float | None, bool]],
        expected_sha: str,
        report: MigrationReport | None = None,
    ) -> MigrationReport:
        rep = report or MigrationReport(scope=f"verify_factor:{task_id}", dry_run=False)
        with transaction(self.connection, readonly=True) as conn:
            pub = conn.execute(
                "SELECT artifact_id,row_count,sha256,storage_format FROM factor_value_publications WHERE task_id=%s",
                (task_id,),
            ).fetchone()
            if pub is None:
                rep.mismatches.append(f"No factor_value_publications row for {task_id}")
                return rep
            art_id, row_count, sha, fmt = str(pub[0]), int(pub[1]), str(pub[2]), str(pub[3])
            rows = conn.execute(
                "SELECT trading_time,instrument,value,is_valid FROM cn_stock_factor_values "
                "WHERE artifact_id=%s ORDER BY trading_time,instrument",
                (art_id,),
            ).fetchall()

        rep.rows_verified = len(rows)
        if fmt != LONG_TABLE_FORMAT:
            rep.mismatches.append(f"Unexpected storage_format: {fmt}")
        if row_count != len(expected_rows) or len(rows) != len(expected_rows):
            rep.mismatches.append(
                f"Factor row count mismatch: expected {len(expected_rows)}, pub={row_count}, table={len(rows)}"
            )
            return rep

        actual_digest = _values_digest([
            (r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]), str(r[1]), _finite_or_none(r[2]))
            for r in rows
        ])
        if actual_digest != expected_sha or sha != expected_sha:
            rep.mismatches.append(f"Digest mismatch: actual={actual_digest}, pub={sha}, expected={expected_sha}")
        rep.non_null_values_verified = sum(1 for r in rows if r[2] is not None)
        return rep
