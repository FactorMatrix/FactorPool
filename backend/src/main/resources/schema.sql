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

-- Immutable market snapshot catalog metadata (external data uses long-table storage;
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

-- Standard relational long table for CN daily bars (replaces legacy bytea matrix blocks).
-- Supports PostgreSQL COPY bulk writes and range/symbol queries without matrix blobs.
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

-- Generalized multi-market / multi-asset / multi-frequency bar long table for
-- future intraday, futures, crypto, or cross-market extensions.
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

-- Factor value publication receipts and upload chunk tracking (transactional fencing).
CREATE TABLE IF NOT EXISTS factor_value_publications (
  task_id uuid PRIMARY KEY REFERENCES research_tasks(id),
  attempt bigint NOT NULL,
  row_count bigint NOT NULL,
  sha256 text NOT NULL,
  receipt uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  storage_format text NOT NULL DEFAULT 'long-table-v2'
);

CREATE TABLE IF NOT EXISTS factor_value_upload_chunks (
  task_id uuid NOT NULL REFERENCES research_tasks(id),
  attempt bigint NOT NULL,
  ordinal bigint NOT NULL,
  row_count bigint NOT NULL,
  sha256 text NOT NULL,
  PRIMARY KEY (task_id, attempt, ordinal)
);

-- Standard relational long table for published factor values (replaces bytea matrix chunks).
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
