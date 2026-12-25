"""Round 6 verification: Full end-to-end native pipeline executing in an isolated Python
subprocess where numpy, pandas, scipy, and polars are strictly blocked via sys.meta_path.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


_SUBPROCESS_SCRIPT = r"""
import array
import math
import struct
import sys

FORBIDDEN = {"numpy", "pandas", "scipy", "polars"}

class _BlockScientificPackages:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in FORBIDDEN:
            raise ImportError(f"Blocked forbidden scientific package: {fullname}")
        return None

sys.meta_path.insert(0, _BlockScientificPackages())

# Verify imports succeed with zero NumPy/Pandas/SciPy/Polars
import _factorpool_native as native
import factorpool
from factorpool import (
    NativeDataset,
    NativeSession,
    cs,
    field,
    ts,
    load_postgres_long_table_native,
    NativeRedisFPCLCache,
)
from services.worker_service.resident_runner import ResidentNativeRuntime
from services.worker_service.worker import Worker

# 1. PostgreSQL long-table batch ingestion (stdlib array.array -> C++20 NativeDataset)
rows = []
for t in range(1, 31):
    for s_idx, sym in enumerate(["000001.SZ", "600000.SH", "600519.SH", "000858.SZ"]):
        rows.append((
            20240100 + t,
            sym,
            10.0 + s_idx * 3.0 + math.sin(t * 0.3 + s_idx) * 1.2 + 0.05 * t,
            1000.0 + s_idx * 200.0 + t * 15.0,
        ))

ds_cap = load_postgres_long_table_native(
    rows,
    fields=["close", "volume"],
    column_order=["trading_time", "instrument", "close", "volume"],
    dataset_id="zero_np_test",
    data_version="v1",
)
ds = NativeDataset(ds_cap)
assert ds.info()["n_times"] == 30
assert ds.info()["n_symbols"] == 4

# 2. C++20 CSE DAG evaluation + LRU cache + parallel SimSession backtest
exprs = [
    cs.rank(ts.mean(field("close"), 5) - field("close")),
    cs.zscore(ts.ema(field("close"), 8) * field("volume")),
    ts.decay_linear(ts.mean(field("close"), 5), 4),
]
sim_cfg = {
    "delay": 1,
    "decay": 3,
    "truncation": 0.2,
    "neutralization": "MARKET",
    "quantiles": 2,
    "horizons": [1],
}

runtime = ResidentNativeRuntime(memory_budget_mb=64.0)
bt_results = runtime.run_task_batch("zero_np_test", "v1", lambda: ds, exprs, sim_cfg)
assert len(bt_results) == 3
for r in bt_results:
    assert "summary" in r and "sharpe" in r["summary"]

# 3. Chunked StreamingComputeSession without full T*N matrix
eng = native.native_engine_create(memory_budget_mb=32.0)
sess = native.native_stream_session_create(eng, ["000001.SZ", "600000.SH", "600519.SH", "000858.SZ"], [e.ast for e in exprs])
chunk_out = native.native_stream_session_step(sess, ds_cap)
assert len(chunk_out) == 3
assert len(chunk_out[0]) == 30 * 4 * 8

# 4. FPCL export/import roundtrip
frame = native.native_dataset_export_fpcl(ds_cap, "close")
native.native_dataset_import_fpcl(dataset=ds_cap, field_name="close_copy", frame=frame)
assert native.native_dataset_get_field(ds_cap, "close") == native.native_dataset_get_field(ds_cap, "close_copy")

# Final strict check: NONE of the forbidden packages entered sys.modules
loaded_forbidden = [m for m in sys.modules if m.split(".", 1)[0] in FORBIDDEN]
assert not loaded_forbidden, f"Forbidden modules were loaded: {loaded_forbidden}"
print("ZERO_NUMPY_PANDAS_E2E_OK")
"""


def test_full_native_pipeline_without_numpy_pandas_scipy_polars():
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}:{ROOT / 'src' / 'factorpool'}"
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_SCRIPT],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_NUMPY_PANDAS_E2E_OK" in proc.stdout
