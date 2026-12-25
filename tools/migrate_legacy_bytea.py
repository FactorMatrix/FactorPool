#!/usr/bin/env python3
"""Safe, idempotent CLI to migrate legacy PostgreSQL bytea matrices into long tables.

Default mode is --dry-run (read-only inspection). Never drops legacy tables.
"""
from __future__ import annotations

import argparse
import json
import sys

from services.data_service.postgres.migration import LegacyByteaMigrator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy FactorPool bytea matrices to long tables.")
    parser.add_argument("--snapshot-id", help="Market snapshot ID to migrate from market_matrix_blocks.")
    parser.add_argument("--task-id", help="Research task UUID to migrate from factor_value_matrix_chunks.")
    parser.add_argument("--execute", action="store_true", help="Apply migration (default is dry-run).")
    args = parser.parse_args(argv)

    dry_run = not args.execute
    migrator = LegacyByteaMigrator()

    if not args.snapshot_id and not args.task_id:
        tables = migrator.inspect_legacy_tables()
        print(json.dumps({"dry_run": dry_run, "legacy_tables_present": tables}, indent=2))
        return 0

    reports = []
    if args.snapshot_id:
        rep = migrator.migrate_market_snapshot(args.snapshot_id, dry_run=dry_run)
        reports.append(rep)
    if args.task_id:
        rep = migrator.migrate_factor_task(args.task_id, dry_run=dry_run)
        reports.append(rep)

    payload = [
        {
            "scope": r.scope,
            "dry_run": r.dry_run,
            "ok": r.ok,
            "rows_migrated": r.rows_migrated,
            "rows_verified": r.rows_verified,
            "non_null_values_verified": r.non_null_values_verified,
            "mismatches": r.mismatches,
        }
        for r in reports
    ]
    print(json.dumps(payload, indent=2))
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
