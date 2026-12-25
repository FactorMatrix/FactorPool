-- FactorPool v2 Migration: Legacy bytea matrix storage -> Standard relational long tables
-- Safe, idempotent migration script with non-destructive backup renames.
-- Run inside a maintenance window; verify data integrity before executing the optional cleanup block.

BEGIN;

-- 1. Extend market_snapshots metadata columns for multi-market/asset/frequency support.
ALTER TABLE market_snapshots
  ADD COLUMN IF NOT EXISTS market text NOT NULL DEFAULT 'CN',
  ADD COLUMN IF NOT EXISTS asset_class text NOT NULL DEFAULT 'EQUITY',
  ADD COLUMN IF NOT EXISTS freq text NOT NULL DEFAULT '1d';

-- 2. Safely archive legacy bytea matrix tables (rename instead of immediate drop).
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_schema = 'public' AND table_name = 'cn_stock_daily_bar' AND column_name = 'payload'
  ) THEN
    ALTER TABLE cn_stock_daily_bar RENAME TO cn_stock_daily_bar_legacy_v1_backup;
  END IF;

  IF to_regclass('public.market_matrix_blocks') IS NOT NULL
     AND to_regclass('public.market_matrix_blocks_legacy_v1_backup') IS NULL THEN
    ALTER TABLE market_matrix_blocks RENAME TO market_matrix_blocks_legacy_v1_backup;
  END IF;

  IF to_regclass('public.cn_stock_daily_return') IS NOT NULL
     AND to_regclass('public.cn_stock_daily_return_legacy_v1_backup') IS NULL THEN
    ALTER TABLE cn_stock_daily_return RENAME TO cn_stock_daily_return_legacy_v1_backup;
  END IF;

  IF to_regclass('public.cn_stock_daily_adj_factor') IS NOT NULL
     AND to_regclass('public.cn_stock_daily_adj_factor_legacy_v1_backup') IS NULL THEN
    ALTER TABLE cn_stock_daily_adj_factor RENAME TO cn_stock_daily_adj_factor_legacy_v1_backup;
  END IF;

  IF to_regclass('public.cn_stock_factor_input') IS NOT NULL
     AND to_regclass('public.cn_stock_factor_input_legacy_v1_backup') IS NULL THEN
    ALTER TABLE cn_stock_factor_input RENAME TO cn_stock_factor_input_legacy_v1_backup;
  END IF;

  IF to_regclass('public.factor_value_matrix_axes') IS NOT NULL
     AND to_regclass('public.factor_value_matrix_axes_legacy_v1_backup') IS NULL THEN
    ALTER TABLE factor_value_matrix_axes RENAME TO factor_value_matrix_axes_legacy_v1_backup;
  END IF;

  IF to_regclass('public.factor_value_matrix_chunks') IS NOT NULL
     AND to_regclass('public.factor_value_matrix_chunks_legacy_v1_backup') IS NULL THEN
    ALTER TABLE factor_value_matrix_chunks RENAME TO factor_value_matrix_chunks_legacy_v1_backup;
  END IF;
END $$;

-- 3. Create new standard relational long tables.
CREATE TABLE IF NOT EXISTS cn_stock_daily_bar (
  snapshot_id text NOT NULL REFERENCES market_snapshots(id) ON DELETE CASCADE,
  trade_date date NOT NULL,
  symbol text NOT NULL,
  open double precision,
  high double precision,
  low double precision,
  close double precision,
  prev_close double precision,
  volume double precision,
  amount double precision,
  adj_factor double precision,
  is_suspended boolean NOT NULL DEFAULT false,
  PRIMARY KEY (snapshot_id, trade_date, symbol)
);
CREATE INDEX IF NOT EXISTS cn_stock_daily_bar_sym_date_idx
  ON cn_stock_daily_bar (snapshot_id, symbol, trade_date);

CREATE TABLE IF NOT EXISTS market_bar_long (
  snapshot_id text NOT NULL REFERENCES market_snapshots(id) ON DELETE CASCADE,
  market text NOT NULL,
  asset_class text NOT NULL,
  freq text NOT NULL,
  trade_time timestamptz NOT NULL,
  symbol text NOT NULL,
  open double precision,
  high double precision,
  low double precision,
  close double precision,
  prev_close double precision,
  volume double precision,
  amount double precision,
  extra jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY (snapshot_id, market, asset_class, freq, trade_time, symbol)
);
CREATE INDEX IF NOT EXISTS market_bar_long_sym_time_idx
  ON market_bar_long (snapshot_id, symbol, trade_time);

CREATE TABLE IF NOT EXISTS cn_stock_factor_values (
  task_id uuid NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
  attempt bigint NOT NULL,
  trade_time timestamptz NOT NULL,
  symbol text NOT NULL,
  value double precision,
  is_valid boolean NOT NULL DEFAULT true,
  PRIMARY KEY (task_id, attempt, trade_time, symbol)
);
CREATE INDEX IF NOT EXISTS cn_stock_factor_values_sym_time_idx
  ON cn_stock_factor_values (task_id, attempt, symbol, trade_time);

ALTER TABLE factor_value_publications
  ALTER COLUMN storage_format SET DEFAULT 'long-table-v2';

COMMIT;

-- ============================================================================
-- OPTIONAL POST-VERIFICATION CLEANUP (uncomment ONLY after verifying v2 data):
-- DROP TABLE IF EXISTS cn_stock_daily_bar_legacy_v1_backup;
-- DROP TABLE IF EXISTS market_matrix_blocks_legacy_v1_backup;
-- DROP TABLE IF EXISTS cn_stock_daily_return_legacy_v1_backup;
-- DROP TABLE IF EXISTS cn_stock_daily_adj_factor_legacy_v1_backup;
-- DROP TABLE IF EXISTS cn_stock_factor_input_legacy_v1_backup;
-- DROP TABLE IF EXISTS factor_value_matrix_axes_legacy_v1_backup;
-- DROP TABLE IF EXISTS factor_value_matrix_chunks_legacy_v1_backup;
-- ============================================================================
