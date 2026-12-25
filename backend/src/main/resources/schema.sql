CREATE TABLE IF NOT EXISTS factors (
  id uuid PRIMARY KEY,
  name text NOT NULL,
  description text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS factor_versions (
  id uuid PRIMARY KEY,
  factor_id uuid NOT NULL REFERENCES factors(id),
  version integer NOT NULL,
  snapshot jsonb NOT NULL,
  source_hash text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(factor_id, version)
);

CREATE TABLE IF NOT EXISTS research_batches (
  id uuid PRIMARY KEY,
  config jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS research_tasks (
  id uuid PRIMARY KEY,
  batch_id uuid REFERENCES research_batches(id),
  name text NOT NULL,
  snapshot jsonb NOT NULL,
  status text NOT NULL CHECK (status IN ('QUEUED','RUNNING','CANCELLING','SUCCEEDED','FAILED','CANCELLED','INTERRUPTED')),
  error text,
  created_at timestamptz NOT NULL DEFAULT now(),
  started_at timestamptz,
  finished_at timestamptz,
  execution_attempt integer NOT NULL DEFAULT 0,
  worker_id text,
  lease_token uuid,
  lease_expires_at timestamptz,
  heartbeat_at timestamptz,
  result_attempt integer,
  runner_log text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS research_results (
  task_id uuid PRIMARY KEY REFERENCES research_tasks(id),
  result jsonb NOT NULL
);
ALTER TABLE research_results ALTER COLUMN result SET COMPRESSION lz4;

CREATE INDEX IF NOT EXISTS research_tasks_status_idx ON research_tasks(status, created_at);
CREATE INDEX IF NOT EXISTS research_tasks_lease_idx ON research_tasks(lease_expires_at) WHERE status IN ('RUNNING','CANCELLING');

-- Immutable market snapshot catalog metadata (external data uses FQDB-aligned long-table storage;
-- derived returns and dynamic forward adjustments are computed on-the-fly in C++20).
CREATE TABLE IF NOT EXISTS market_snapshots (
  id text PRIMARY KEY,
  market text NOT NULL DEFAULT 'CN',
  asset_class text NOT NULL DEFAULT 'EQUITY',
  freq text NOT NULL DEFAULT '1d',
  manifest jsonb NOT NULL CHECK (jsonb_typeof(manifest) = 'object'),
  symbols jsonb NOT NULL CHECK (jsonb_typeof(symbols) = 'array'),
  dates jsonb NOT NULL CHECK (jsonb_typeof(dates) = 'array'),
  fields jsonb NOT NULL CHECK (jsonb_typeof(fields) = 'array'),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS market_snapshots_created_idx ON market_snapshots(created_at DESC, id);

-- Authoritative relational long table for CN A-share daily bars (replaces legacy bytea matrices).
-- Column naming aligns with FreeQuantDB (`trading_date`, `instrument`).
CREATE TABLE IF NOT EXISTS cn_stock_daily_bar (
  snapshot_id text NOT NULL REFERENCES market_snapshots(id) ON DELETE CASCADE,
  trading_date date NOT NULL,
  instrument text NOT NULL,
  open double precision,
  high double precision,
  low double precision,
  close double precision,
  prev_close double precision,
  volume double precision,
  amount double precision,
  adj_factor double precision,
  is_suspended boolean NOT NULL DEFAULT false,
  PRIMARY KEY (snapshot_id, trading_date, instrument)
);
CREATE INDEX IF NOT EXISTS cn_stock_daily_bar_inst_date_idx
  ON cn_stock_daily_bar (snapshot_id, instrument, trading_date);

-- Non-overlapping multi-market / multi-asset / intraday bar long table.
-- CN EQUITY 1d bars live exclusively in `cn_stock_daily_bar`.
CREATE TABLE IF NOT EXISTS market_bar_long (
  snapshot_id text NOT NULL REFERENCES market_snapshots(id) ON DELETE CASCADE,
  market text NOT NULL,
  asset_class text NOT NULL,
  freq text NOT NULL,
  trading_time timestamptz NOT NULL,
  instrument text NOT NULL,
  open double precision,
  high double precision,
  low double precision,
  close double precision,
  prev_close double precision,
  volume double precision,
  amount double precision,
  extra jsonb NOT NULL DEFAULT '{}'::jsonb,
  CHECK (NOT (market = 'CN' AND asset_class = 'EQUITY' AND freq = '1d')),
  PRIMARY KEY (snapshot_id, market, asset_class, freq, trading_time, instrument)
);
CREATE INDEX IF NOT EXISTS market_bar_long_inst_time_idx
  ON market_bar_long (snapshot_id, instrument, trading_time);

-- Content-addressed factor artifacts decoupled from individual backtest tasks.
-- Multiple backtest tasks (sweeping delay/decay/neutralization/truncation) share
-- a single materialized factor artifact identified by (factor_key, context_fingerprint).
CREATE TABLE IF NOT EXISTS factor_artifacts (
  artifact_id uuid PRIMARY KEY,
  factor_key text NOT NULL,
  context_fingerprint text NOT NULL,
  data_version text NOT NULL,
  row_count bigint NOT NULL DEFAULT 0,
  sha256 text NOT NULL DEFAULT '',
  storage_format text NOT NULL DEFAULT 'long-table-v2',
  is_finalized boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (factor_key, context_fingerprint)
);
CREATE INDEX IF NOT EXISTS factor_artifacts_version_idx
  ON factor_artifacts (data_version, created_at DESC);

-- Standard relational long table for materialized factor values, keyed by artifact_id
-- rather than task_id so identical factor outputs are generated and stored once.
CREATE TABLE IF NOT EXISTS cn_stock_factor_values (
  artifact_id uuid NOT NULL REFERENCES factor_artifacts(artifact_id) ON DELETE CASCADE,
  trading_time timestamptz NOT NULL,
  instrument text NOT NULL,
  value double precision,
  is_valid boolean NOT NULL DEFAULT true,
  PRIMARY KEY (artifact_id, trading_time, instrument)
);
CREATE INDEX IF NOT EXISTS cn_stock_factor_values_inst_time_idx
  ON cn_stock_factor_values (artifact_id, instrument, trading_time);

-- Task-to-artifact publication receipts (transactional fencing per backtest task).
CREATE TABLE IF NOT EXISTS factor_value_publications (
  task_id uuid PRIMARY KEY REFERENCES research_tasks(id) ON DELETE CASCADE,
  artifact_id uuid NOT NULL REFERENCES factor_artifacts(artifact_id),
  attempt bigint NOT NULL,
  row_count bigint NOT NULL,
  sha256 text NOT NULL,
  receipt uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  storage_format text NOT NULL DEFAULT 'long-table-v2'
);
CREATE INDEX IF NOT EXISTS factor_value_publications_artifact_idx
  ON factor_value_publications (artifact_id);

CREATE TABLE IF NOT EXISTS factor_value_upload_chunks (
  task_id uuid NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
  attempt bigint NOT NULL,
  ordinal bigint NOT NULL,
  row_count bigint NOT NULL,
  sha256 text NOT NULL,
  PRIMARY KEY (task_id, attempt, ordinal)
);
