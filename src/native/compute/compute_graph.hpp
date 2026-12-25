#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "../data/native_store.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace factorpool::compute {

constexpr const char* kEngineCapsuleName = "factorpool.NativeEngine";
constexpr const char* kStreamSessionCapsuleName = "factorpool.StreamingComputeSession";

struct CachedFactor {
  std::string key;
  std::string global_expr_key;
  std::string context_fingerprint;
  std::string dataset_id;
  std::string data_version;
  std::size_t n_times = 0;
  std::size_t n_symbols = 0;
  std::vector<double> values;  // T * N
  std::size_t bytes() const { return values.size() * sizeof(double); }
};

struct EngineStats {
  std::uint64_t nodes_requested = 0;
  std::uint64_t nodes_after_cse = 0;
  std::uint64_t cse_dedup_saved = 0;
  std::uint64_t ts_node_execs = 0;
  std::uint64_t cs_node_execs = 0;
  std::uint64_t elem_node_execs = 0;
  std::uint64_t factor_cache_hits = 0;
  std::uint64_t factor_cache_misses = 0;
  std::uint64_t cache_evictions = 0;
  std::uint64_t backtest_runs = 0;
  std::uint64_t stream_chunks_processed = 0;
  std::uint64_t stream_bars_processed = 0;
};

struct MemoryBreakdown {
  std::size_t datasets_bytes = 0;
  std::size_t rolling_state_bytes = 0;
  std::size_t factor_cache_bytes = 0;
  std::size_t active_task_bytes = 0;
  std::size_t total_tracked_bytes = 0;
  std::size_t memory_budget_bytes = 0;
};

class NativeEngine {
public:
  explicit NativeEngine(std::size_t memory_budget_bytes = 1024ULL * 1024ULL * 1024ULL)
      : memory_budget_bytes_(memory_budget_bytes) {}

  std::shared_ptr<const CachedFactor> get_cached_factor(const std::string& key);
  void put_cached_factor(std::shared_ptr<CachedFactor> entry);
  std::size_t invalidate_version(const std::string& data_version);
  void clear_cache();

  // Global memory budget accounting across datasets, rolling states, factor cache, and active tasks
  void track_dataset(const std::string& key, std::size_t bytes);
  void untrack_dataset(const std::string& key);
  void adjust_rolling_state_bytes(std::ptrdiff_t delta);
  void adjust_active_task_bytes(std::ptrdiff_t delta);
  MemoryBreakdown memory_breakdown() const;

  std::size_t memory_budget_bytes() const { return memory_budget_bytes_; }
  std::size_t cache_bytes() const;
  std::size_t cache_entries() const;
  EngineStats stats_snapshot() const;
  void record_dag_stats(std::uint64_t requested, std::uint64_t after_cse,
                        std::uint64_t ts_execs, std::uint64_t cs_execs,
                        std::uint64_t elem_execs);
  void record_backtest_runs(std::uint64_t count);
  void record_stream_chunk(std::uint64_t bars);

private:
  void enforce_global_budget_locked(std::size_t incoming_factor_bytes = 0);

  mutable std::mutex mtx_;
  std::size_t memory_budget_bytes_;
  std::size_t current_cache_bytes_ = 0;
  std::size_t datasets_bytes_ = 0;
  std::size_t rolling_state_bytes_ = 0;
  std::size_t active_task_bytes_ = 0;
  std::unordered_map<std::string, std::size_t> tracked_datasets_;
  std::list<std::string> lru_;
  struct Slot {
    std::shared_ptr<CachedFactor> entry;
    std::list<std::string>::iterator lru_it;
  };
  std::unordered_map<std::string, Slot> cache_;
  EngineStats stats_;
};

// Python C API entry points
PyObject* native_engine_create(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_compile_keys(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_eval_batch(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_eval_and_backtest(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_backtest_sweep(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_stats(PyObject* self, PyObject* args);
PyObject* native_engine_clear_cache(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_track_dataset(PyObject* self, PyObject* args, PyObject* kwargs);

// Chunked Streaming CSE Compute Session (no full T*N matrix required)
PyObject* native_stream_session_create(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_stream_session_step(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_stream_session_rescale(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_stream_session_info(PyObject* self, PyObject* args);

}  // namespace factorpool::compute
