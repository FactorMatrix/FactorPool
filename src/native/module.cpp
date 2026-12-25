#include "analysis.hpp"
#include "research_input.hpp"
#include "parallel.hpp"
#include "alpha_targets.hpp"
#include "series_transforms.hpp"
#include "unified_ops.hpp"
#include "sim_engine.hpp"
#include "data/native_store.hpp"
#include "data/parquet_reader.hpp"
#include "data/redis_cache.hpp"
#include "compute/compute_graph.hpp"

static PyObject* compute_threads(PyObject*, PyObject*) {
  try { return PyLong_FromSize_t(fp::compute_threads()); }
  catch (const std::exception& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
    return nullptr;
  }
}

static PyCFunction kw_fn(PyCFunctionWithKeywords fn) {
  return reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(fn));
}

static PyMethodDef methods[] = {
    {"prefix_ic_sum", prefix_ic_sum, METH_VARARGS,
     "Native running finite IC sum; missing observations keep their publication gaps."},
    {"price_returns", price_returns, METH_VARARGS,
     "Native close/previous-close return matrix for fixture and legacy explicit price inputs."},
    {"alpha_targets", alpha_targets, METH_VARARGS,
     "Native Alpha normalization and clipping; optional seventh original-membership matrix distinguishes deliberate full exclusions from unknown samples."},
    {"compute_threads", compute_threads, METH_NOARGS,
     "Effective numeric thread limit bounded by configured threads, CPU affinity and cgroup quota."},
    {"prepare_research", prepare_research, METH_VARARGS,
     "Own factor, return and membership matrices, optional Alpha weights and fifth terminal-exit integer vector; share sorted factors and compounded horizons."},
    {"ic_series", ic_series, METH_VARARGS,
     "Requested IC/Rank IC series without materializing unused value/group arrays."},
    {"analyze", analyze, METH_VARARGS,
     "Batch IC, Rank IC, ICIR and groups against compounded future daily returns."},
    {"series_stats", series_stats, METH_VARARGS,
     "Moments, ICIR and IID/HAC mean inference."},
    {"portfolio_report", portfolio_report, METH_VARARGS,
     "Prepared-input matrix portfolios; optional trace_signal_indices and horizon-specific Alpha weight matrix."},
    {"performance_stats", performance_stats, METH_VARARGS,
     "Daily return and fixed-book performance using the same portfolio statistics."},
    {"brain_summary", brain_summary, METH_VARARGS,
     "The six fixed-book summary metrics without calculating or publishing chart timelines."},
    {"series_mean", series_mean, METH_VARARGS,
     "Report-only finite mean, using the same reduction order as series_stats."},
    {"report_rolling_mean", report_rolling_mean, METH_VARARGS,
     "Report-only means for complete finite windows, preserving missing dates."},
    {"compound_return", compound_return, METH_VARARGS,
     "Compound complete non-overlapping interval returns."},
    {"ic_decay", ic_decay, METH_VARARGS,
     "Fixed-signal forward prediction decay."},
    {"op_context_create", op_context_create, METH_VARARGS,
     "Create a unified C++20 native operator context (reusing BrainTemporal, BrainCross, and O(1) ring-buffer kernels)."},
    {"op_context_set_symbols", op_context_set_symbols, METH_VARARGS,
     "Configure or dynamically remap the active symbol axis on an operator context without losing history."},
    {"op_context_reset", op_context_reset, METH_VARARGS,
     "Reset all stateful operator history and counters on an operator context."},
    {"op_context_rescale_columns", op_context_rescale_columns, METH_VARARGS,
     "Rescale or reset specific symbol columns in-place across C++ temporal operator state on ex-dividend transitions."},
    {"op_context_call_ts", op_context_call_ts, METH_VARARGS,
     "Execute a temporal (ts) operator in C++20 with per-(scope, call_idx) isolated ring-buffer state."},
    {"op_context_call_cs", op_context_call_cs, METH_VARARGS,
     "Execute a cross-sectional / group / vector / transform operator in C++20 over contiguous float64 buffers."},
    {"op_context_call_elem", op_context_call_elem, METH_VARARGS,
     "Execute an elementwise arithmetic or logical operator in C++20 over contiguous float64 buffers."},
    {"op_context_stats", op_context_stats, METH_VARARGS,
     "Return native C++ operator execution counters (ts_calls, cs_calls, elem_calls, total_calls, symbol_count)."},
    {"sim_compute_returns", kw_fn(sim_compute_returns), METH_VARARGS | METH_KEYWORDS,
     "Compute unified daily/intraday returns in C++20 enforcing close/prev_close - 1 and volume-zero-v1 no-trade semantics."},
    {"sim_aggregate_returns", sim_aggregate_returns, METH_VARARGS,
     "Compound base-frequency returns into custom aggregated intervals via prod(1 + R_base) - 1 in C++20."},
    {"sim_consolidate_blocks", sim_consolidate_blocks, METH_VARARGS,
     "Consolidate 2D (T, N) panel field blocks into (K, N) aggregated bars in parallel C++20."},
    {"sim_compute_adjustment", kw_fn(sim_compute_adjustment), METH_VARARGS | METH_KEYWORDS,
     "Compute unified daily dynamic forward adjustment factors, cumulative Q, comparable segments, and streaming state in C++20."},
    {"sim_adjust_window", kw_fn(sim_adjust_window), METH_VARARGS | METH_KEYWORDS,
     "Adjust a historical price or volume window (W, N) to a target basis (q, segment) in parallel C++20."},
    {"sim_prepare_market", kw_fn(sim_prepare_market), METH_VARARGS | METH_KEYWORDS,
     "Build a zero-copy read-only shared C++ SimMarket capsule reusable across factors and sweeps."},
    {"sim_run", kw_fn(sim_run), METH_VARARGS | METH_KEYWORDS,
     "Run a complete unified C++20 backtest (delay, decay via BrainTemporal, neutralization, truncation, drifted weights/turnover, IC/RankIC, quantiles, compound NAV metrics)."},
    {"sim_run_batch", kw_fn(sim_run_batch), METH_VARARGS | METH_KEYWORDS,
     "Run parallel multi-factor C++20 backtests sharing a single read-only SimMarket capsule with GIL released."},
    {"sim_session_create", kw_fn(sim_session_create), METH_VARARGS | METH_KEYWORDS,
     "Create a streaming chunked C++20 backtest session with bounded memory and cross-chunk state."},
    {"sim_session_step", sim_session_step, METH_VARARGS,
     "Feed a contiguous time chunk into an active streaming C++20 backtest session."},
    {"sim_session_finalize", sim_session_finalize, METH_VARARGS,
     "Finalize a streaming C++20 backtest session and return full performance, multi-horizon IC, and quantile metrics."},
    // --- Full-Native C++20 Data Store, Arrow/Parquet I/O, Redis & Reuse Engine ---
    {"native_dataset_from_long_table", kw_fn(factorpool::native_data::native_dataset_from_long_table), METH_VARARGS | METH_KEYWORDS,
     "Ingest relational long-table columnar data directly into a shared read-only C++20 NativeDataset (zero NumPy/Pandas)."},
    {"native_dataset_from_dense", kw_fn(factorpool::native_data::native_dataset_from_dense), METH_VARARGS | METH_KEYWORDS,
     "Ingest dense columnar buffers directly into a shared read-only C++20 NativeDataset (zero NumPy/Pandas)."},
    {"native_dataset_from_arrow", kw_fn(factorpool::native_data::native_dataset_from_arrow), METH_VARARGS | METH_KEYWORDS,
     "Zero-copy Arrow C Data Interface columnar ingestion directly into C++20 NativeDataset."},
    {"native_dataset_attach_arrow_field", kw_fn(factorpool::native_data::native_dataset_attach_arrow_field), METH_VARARGS | METH_KEYWORDS,
     "Lazily attach an additional Arrow column onto an existing NativeDataset for on-demand field loading."},
    {"native_dataset_attach_pit", kw_fn(factorpool::native_data::native_dataset_attach_pit), METH_VARARGS | METH_KEYWORDS,
     "Perform O(T+M) C++20 Point-in-Time financial as-of alignment (zero lookahead) directly onto a NativeDataset."},
    {"native_dataset_consolidate", kw_fn(factorpool::native_data::native_dataset_consolidate), METH_VARARGS | METH_KEYWORDS,
     "Perform C++20 multi-frequency OHLCV consolidation into a new NativeDataset without Python/NumPy."},
    {"native_dataset_get_returns", factorpool::native_data::native_dataset_get_returns, METH_VARARGS,
     "Lazily compute (once) and return raw float64 bytes of unified returns from a NativeDataset."},
    {"native_dataset_get_field", factorpool::native_data::native_dataset_get_field, METH_VARARGS,
     "Return raw float64 bytes of a field from a NativeDataset."},
    {"native_dataset_export_fpcl", factorpool::native_data::native_dataset_export_fpcl, METH_VARARGS,
     "Export a NativeDataset field as a CRC32-checked FPCL binary columnar frame for Redis caching."},
    {"native_dataset_import_fpcl", kw_fn(factorpool::native_data::native_dataset_import_fpcl), METH_VARARGS | METH_KEYWORDS,
     "Import a CRC32-verified FPCL binary columnar frame directly into a NativeDataset field."},
    {"native_dataset_info", factorpool::native_data::native_dataset_info, METH_VARARGS,
     "Inspect NativeDataset dimensions, context fingerprint, memory footprint, and lazy derived cache state."},
    {"native_redis_get_bytes", kw_fn(factorpool::native_data::native_redis_get_bytes), METH_VARARGS | METH_KEYWORDS,
     "Read raw bytes from Redis via zero-dependency C++20 POSIX RESP2 client with bounded timeout fallback."},
    {"native_redis_set_bytes", kw_fn(factorpool::native_data::native_redis_set_bytes), METH_VARARGS | METH_KEYWORDS,
     "Write raw bytes to Redis with TTL via zero-dependency C++20 POSIX RESP2 client with bounded timeout fallback."},
    {"native_redis_del_key", kw_fn(factorpool::native_data::native_redis_del_key), METH_VARARGS | METH_KEYWORDS,
     "Delete a key in Redis via zero-dependency C++20 POSIX RESP2 client."},
    {"native_engine_create", kw_fn(factorpool::compute::native_engine_create), METH_VARARGS | METH_KEYWORDS,
     "Create a C++20 NativeEngine with structural CSE DAG compiler and memory-budgeted LRU FactorResultCache."},
    {"native_engine_compile_keys", kw_fn(factorpool::compute::native_engine_compile_keys), METH_VARARGS | METH_KEYWORDS,
     "Compile factor expressions and return their order-independent global_expr_key and full context-bound cache_key."},
    {"native_engine_eval_batch", kw_fn(factorpool::compute::native_engine_eval_batch), METH_VARARGS | METH_KEYWORDS,
     "Compile and evaluate a batch of factor expressions in C++20 with structural CSE and LRU caching (zero NumPy/Pandas)."},
    {"native_engine_eval_and_backtest", kw_fn(factorpool::compute::native_engine_eval_and_backtest), METH_VARARGS | METH_KEYWORDS,
     "Evaluate a batch of factor expressions with CSE + caching and run parallel C++20 SimSession backtests."},
    {"native_engine_backtest_sweep", kw_fn(factorpool::compute::native_engine_backtest_sweep), METH_VARARGS | METH_KEYWORDS,
     "Evaluate a single factor once (or hit cache) and sweep multiple backtest configs in parallel C++20."},
    {"native_engine_stats", factorpool::compute::native_engine_stats, METH_VARARGS,
     "Return NativeEngine telemetry (CSE dedup savings, op execution counts, cache hits/misses/evictions, memory usage)."},
    {"native_engine_clear_cache", kw_fn(factorpool::compute::native_engine_clear_cache), METH_VARARGS | METH_KEYWORDS,
     "Clear all cached factors or invalidate entries for a specific data_version."},
    {"native_engine_track_dataset", kw_fn(factorpool::compute::native_engine_track_dataset), METH_VARARGS | METH_KEYWORDS,
     "Register or unregister a NativeDataset memory footprint against the global NativeEngine memory budget."},
    {"native_stream_session_create", kw_fn(factorpool::compute::native_stream_session_create), METH_VARARGS | METH_KEYWORDS,
     "Create a bounded-memory chunked StreamingComputeSession compiling a shared CSE DAG with persistent cross-chunk rolling states."},
    {"native_stream_session_step", kw_fn(factorpool::compute::native_stream_session_step), METH_VARARGS | METH_KEYWORDS,
     "Evaluate a contiguous chunk_dataset through a StreamingComputeSession without materializing a full T*N matrix."},
    {"native_stream_session_rescale", kw_fn(factorpool::compute::native_stream_session_rescale), METH_VARARGS | METH_KEYWORDS,
     "Propagate dynamic forward adjustment rescaling/reset across persistent streaming rolling states."},
    {"native_stream_session_info", factorpool::compute::native_stream_session_info, METH_VARARGS,
     "Inspect StreamingComputeSession telemetry (chunks, bars, CSE nodes, rolling state memory)."},
    {nullptr, nullptr, 0, nullptr}};

static PyModuleDef module = {PyModuleDef_HEAD_INIT,
                             "_factorpool_native",
                             nullptr,
                             -1,
                             methods,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr};

PyMODINIT_FUNC PyInit__factorpool_native() { return PyModule_Create(&module); }
