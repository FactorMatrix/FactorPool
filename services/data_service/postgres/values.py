"""Fenced factor-value staging and atomic publication into content-addressed relational long tables.

Decouples physical factor artifacts (`factor_artifacts` + `cn_stock_factor_values`) from
individual backtest tasks (`factor_value_publications`), so multiple backtest tasks sweeping
delay/decay/neutralization/truncation on the same (factor_key, context_fingerprint) reuse
one materialized long-table artifact with zero duplication.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from typing import Any, Iterable

from . import transaction

LONG_TABLE_FORMAT = "long-table-v2"


def _lease(conn, task, attempt, token, *, completed=False):
    row = conn.execute(
        "WITH locked AS MATERIALIZED (SELECT status,execution_attempt,lease_token,lease_expires_at,result_attempt "
        "FROM research_tasks WHERE id=%s FOR UPDATE) SELECT status,execution_attempt,lease_token,"
        "lease_expires_at > clock_timestamp(),result_attempt FROM locked",
        (task,),
    ).fetchone()
    if (
        row is None
        or row[1] != attempt
        or str(row[2]) != str(token)
        or not (row[0] == "RUNNING" and row[3] or completed and row[0] == "SUCCEEDED" and row[4] == attempt)
    ):
        raise ValueError("Execution lease is stale, cancelled, expired or unavailable")
    return row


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


def _receipt_reply(*, valid: bool, count: int, sha256: str, receipt: str = "", artifact_id: str = ""):
    try:
        from factorpool.data_client.generated import data_pb2 as pb

        return pb.ReceiptReply(valid=valid, count=count, sha256=sha256, receipt=receipt)
    except Exception:
        return {
            "valid": valid,
            "count": count,
            "sha256": sha256,
            "receipt": receipt,
            "artifact_id": artifact_id,
        }


class ValueStore:
    """Stages, publishes, reuses, verifies, and paginates factor values in `cn_stock_factor_values`."""

    def __init__(self, connection=None):
        self.connection = connection

    def find_or_create_artifact(
        self,
        factor_key: str,
        context_fingerprint: str,
        data_version: str = "v1",
    ) -> tuple[str, bool]:
        """Return (artifact_id, already_finalized) for content-addressed factor reuse."""
        if not factor_key or not context_fingerprint:
            raise ValueError("factor_key and context_fingerprint are required")
        with transaction(self.connection) as conn:
            existing = conn.execute(
                "SELECT artifact_id,is_finalized FROM factor_artifacts "
                "WHERE factor_key=%s AND context_fingerprint=%s",
                (factor_key, context_fingerprint),
            ).fetchone()
            if existing is not None:
                return str(existing[0]), bool(existing[1])
            artifact_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO factor_artifacts("
                "artifact_id,factor_key,context_fingerprint,data_version,row_count,sha256,storage_format,is_finalized"
                ") VALUES(%s,%s,%s,%s,0,'',%s,false) "
                "ON CONFLICT(factor_key,context_fingerprint) DO NOTHING",
                (artifact_id, factor_key, context_fingerprint, data_version, LONG_TABLE_FORMAT),
            )
            row = conn.execute(
                "SELECT artifact_id,is_finalized FROM factor_artifacts "
                "WHERE factor_key=%s AND context_fingerprint=%s",
                (factor_key, context_fingerprint),
            ).fetchone()
            return str(row[0]), bool(row[1])

    def bind_task_to_artifact(
        self,
        task_id: str,
        attempt: int,
        lease_token: str,
        artifact_id: str,
    ):
        """Bind a backtest task to an already-finalized factor artifact with zero data copy."""
        task = str(uuid.UUID(task_id))
        token = str(uuid.UUID(lease_token))
        art = str(uuid.UUID(artifact_id))
        with transaction(self.connection) as conn:
            _lease(conn, task, attempt, token, completed=True)
            row = conn.execute(
                "SELECT row_count,sha256,storage_format,is_finalized FROM factor_artifacts WHERE artifact_id=%s",
                (art,),
            ).fetchone()
            if row is None or not row[3] or row[2] != LONG_TABLE_FORMAT:
                raise ValueError("Target factor artifact is not finalized or unavailable")
            row_count, sha256 = int(row[0]), str(row[1])
            receipt = uuid.uuid4()
            conn.execute(
                "INSERT INTO factor_value_publications("
                "task_id,artifact_id,attempt,row_count,sha256,receipt,storage_format"
                ") VALUES(%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(task_id) DO UPDATE SET artifact_id=excluded.artifact_id,attempt=excluded.attempt,"
                "row_count=excluded.row_count,sha256=excluded.sha256,receipt=excluded.receipt,"
                "storage_format=excluded.storage_format,created_at=now()",
                (task, art, attempt, row_count, sha256, receipt, LONG_TABLE_FORMAT),
            )
        return _receipt_reply(valid=True, count=row_count, sha256=sha256, receipt=str(receipt), artifact_id=art)

    def stage_long_rows(
        self,
        task_id: str,
        attempt: int,
        lease_token: str,
        rows: Iterable[tuple[str, str, float | None, bool]],
        *,
        ordinal: int = 0,
        artifact_id: str | None = None,
        factor_key: str | None = None,
        context_fingerprint: str | None = None,
        data_version: str = "v1",
    ) -> dict[str, Any]:
        """Stage a chunk of (trading_time, instrument, value, is_valid) long rows via COPY."""
        task = str(uuid.UUID(task_id))
        token = str(uuid.UUID(lease_token))
        if attempt < 1 or ordinal < 0:
            raise ValueError("Invalid factor-value staging attempt or ordinal")
        batch = list(rows)
        payload_bytes = json.dumps(
            [
                (str(t), str(s), None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v), bool(ok))
                for t, s, v, ok in batch
            ],
            separators=(",", ":"),
        ).encode("utf-8")
        sha = hashlib.sha256(payload_bytes).hexdigest()

        if artifact_id is None:
            fk = factor_key or f"task:{task}:attempt:{attempt}"
            fp = context_fingerprint or f"task_ctx:{task}"
            artifact_id, _ = self.find_or_create_artifact(fk, fp, data_version=data_version)
        else:
            artifact_id = str(uuid.UUID(artifact_id))

        with transaction(self.connection) as conn:
            _lease(conn, task, attempt, token)
            existing = conn.execute(
                "SELECT row_count,sha256 FROM factor_value_upload_chunks "
                "WHERE task_id=%s AND attempt=%s AND ordinal=%s",
                (task, attempt, ordinal),
            ).fetchone()
            if existing is not None:
                if existing != (len(batch), sha):
                    raise ValueError("Conflicting retry of factor-value chunk")
                return {"valid": True, "count": len(batch), "sha256": sha, "artifact_id": artifact_id}

            if batch:
                copy_sql = (
                    "COPY cn_stock_factor_values(artifact_id,trading_time,instrument,value,is_valid) FROM STDIN"
                )
                used_copy = False
                if hasattr(conn, "cursor"):
                    cur = conn.cursor()
                    if hasattr(cur, "copy"):
                        with cur.copy(copy_sql) as copy:
                            for trading_time, instrument, val, is_valid in batch:
                                line = "\t".join((
                                    _copy_escape(artifact_id),
                                    _copy_escape(trading_time),
                                    _copy_escape(instrument),
                                    _copy_escape(val),
                                    _copy_escape(bool(is_valid)),
                                )) + "\n"
                                copy.write(line)
                        used_copy = True
                if not used_copy:
                    insert_sql = (
                        "INSERT INTO cn_stock_factor_values(artifact_id,trading_time,instrument,value,is_valid) "
                        "VALUES(%s,%s,%s,%s,%s) "
                        "ON CONFLICT(artifact_id,trading_time,instrument) DO UPDATE "
                        "SET value=excluded.value,is_valid=excluded.is_valid"
                    )
                    for trading_time, instrument, val, is_valid in batch:
                        clean_val = None if (val is None or (isinstance(val, float) and math.isnan(val))) else float(val)
                        conn.execute(insert_sql, (artifact_id, trading_time, instrument, clean_val, bool(is_valid)))

            conn.execute(
                "INSERT INTO factor_value_upload_chunks(task_id,attempt,ordinal,row_count,sha256) "
                "VALUES(%s,%s,%s,%s,%s)",
                (task, attempt, ordinal, len(batch), sha),
            )
        return {"valid": True, "count": len(batch), "sha256": sha, "artifact_id": artifact_id}

    def finalize(self, request, *, artifact_id: str | None = None):
        task = str(uuid.UUID(request.task_id))
        token = str(uuid.UUID(request.lease_token))
        if request.attempt < 1 or request.expected_count < 0:
            raise ValueError("Invalid publication attempt/count")
        req_art = artifact_id or getattr(request, "artifact_id", None)
        with transaction(self.connection) as conn:
            _lease(conn, task, request.attempt, token, completed=True)
            existing = conn.execute(
                "SELECT attempt,row_count,sha256,receipt,storage_format,artifact_id "
                "FROM factor_value_publications WHERE task_id=%s",
                (task,),
            ).fetchone()
            if existing and existing[0] == request.attempt:
                if existing[4] != LONG_TABLE_FORMAT:
                    raise ValueError("Unsupported result publication format")
                if existing[1:3] != (request.expected_count, request.sha256):
                    raise ValueError("Conflicting publication retry")
                return _receipt_reply(
                    valid=True,
                    count=existing[1],
                    sha256=existing[2],
                    receipt=str(existing[3]),
                    artifact_id=str(existing[5]),
                )

            if req_art is None:
                row = conn.execute(
                    "SELECT artifact_id FROM factor_artifacts WHERE factor_key=%s AND context_fingerprint=%s",
                    (f"task:{task}:attempt:{request.attempt}", f"task_ctx:{task}"),
                ).fetchone()
                if row is None:
                    raise ValueError("Factor artifact not found for task finalization")
                req_art = str(row[0])
            else:
                req_art = str(uuid.UUID(req_art))

            chunks = conn.execute(
                "SELECT ordinal,row_count,sha256 FROM factor_value_upload_chunks "
                "WHERE task_id=%s AND attempt=%s ORDER BY ordinal",
                (task, request.attempt),
            ).fetchall()
            total, digest = 0, hashlib.sha256()
            for ordinal, count, sha in chunks:
                if ordinal != total:
                    raise ValueError("Incomplete factor-value upload chunks")
                total += count
                digest.update(bytes.fromhex(sha))

            actual = int(
                conn.execute(
                    "SELECT count(*) FROM cn_stock_factor_values WHERE artifact_id=%s",
                    (req_art,),
                ).fetchone()[0]
            )
            if (
                (not chunks and request.expected_count != 0)
                or total != request.expected_count
                or actual != total
                or (request.sha256 and digest.hexdigest() != request.sha256)
            ):
                raise ValueError("Incomplete factor-value publication")

            receipt = uuid.uuid4()
            final_sha = request.sha256 or digest.hexdigest()
            conn.execute(
                "UPDATE factor_artifacts SET row_count=%s,sha256=%s,is_finalized=true WHERE artifact_id=%s",
                (total, final_sha, req_art),
            )
            conn.execute(
                "INSERT INTO factor_value_publications("
                "task_id,artifact_id,attempt,row_count,sha256,receipt,storage_format"
                ") VALUES(%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(task_id) DO UPDATE SET artifact_id=excluded.artifact_id,attempt=excluded.attempt,"
                "row_count=excluded.row_count,sha256=excluded.sha256,receipt=excluded.receipt,"
                "storage_format=excluded.storage_format,created_at=now()",
                (task, req_art, request.attempt, total, final_sha, receipt, LONG_TABLE_FORMAT),
            )
        return _receipt_reply(valid=True, count=total, sha256=final_sha, receipt=str(receipt), artifact_id=req_art)

    def verify(self, request):
        with transaction(self.connection) as conn:
            _lease(conn, request.task_id, request.attempt, request.lease_token, completed=True)
            row = conn.execute(
                "SELECT attempt,row_count,sha256,receipt,storage_format,artifact_id "
                "FROM factor_value_publications WHERE task_id=%s",
                (request.task_id,),
            ).fetchone()
            valid = (
                row is not None
                and row[4] == LONG_TABLE_FORMAT
                and row[0] == request.attempt
                and row[1] == request.expected_count
                and str(row[3]) == request.receipt
                and row[2] == request.sha256
            )
            return _receipt_reply(
                valid=valid,
                count=row[1] if row else 0,
                sha256=row[2] if row else "",
                receipt=str(row[3]) if row else "",
                artifact_id=str(row[5]) if row else "",
            )

    def visible_version(self, task: str) -> int:
        with transaction(self.connection, readonly=True) as conn:
            row = conn.execute(
                "SELECT status,result_attempt FROM research_tasks WHERE id=%s", (task,)
            ).fetchone()
            if row is None or row[0] != "SUCCEEDED":
                raise ValueError("Task has no complete factor values")
            receipt = conn.execute(
                "SELECT attempt,storage_format FROM factor_value_publications WHERE task_id=%s", (task,)
            ).fetchone()
            if row[1] is None or receipt is None or receipt != (row[1], LONG_TABLE_FORMAT):
                raise ValueError("Task has no current long-table factor publication")
            return int(row[1])

    def page(self, task: str, offset: int, limit: int) -> list[dict[str, Any]]:
        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")
        with transaction(self.connection, readonly=True) as conn:
            publication = conn.execute(
                "SELECT artifact_id,storage_format FROM factor_value_publications WHERE task_id=%s", (task,)
            ).fetchone()
            if publication is None or publication[1] != LONG_TABLE_FORMAT:
                raise ValueError("Task has no current long-table factor publication")
            artifact_id = str(publication[0])
            rows = conn.execute(
                "SELECT trading_time,instrument,value,is_valid FROM cn_stock_factor_values "
                "WHERE artifact_id=%s ORDER BY trading_time,instrument OFFSET %s LIMIT %s",
                (artifact_id, offset, limit),
            ).fetchall()
        return [
            {
                "trading_time": r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]),
                "instrument": str(r[1]),
                "value": None if r[2] is None else float(r[2]),
                "is_valid": bool(r[3]),
            }
            for r in rows
        ]
