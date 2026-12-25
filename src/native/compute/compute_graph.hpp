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

struct CachedFactor {
  std::string key;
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
};

class NativeEngine {
public:
  explicit NativeEngine(std::size_t memory_budget_bytes = 1024ULL * 1024ULL * 1024ULL)
      : memory_budget_bytes_(memory_budget_bytes) {}

  std::shared_ptr<const CachedFactor> get_cached_factor(const std::string& key);
  void put_cached_factor(std::shared_ptr<CachedFactor> entry);
  std::size_t invalidate_version(const std::string& data_version);
  void clear_cache();

  std::size_t memory_budget_bytes() const { return memory_budget_bytes_; }
  std::size_t cache_bytes() const;
  std::size_t cache_entries() const;
  EngineStats stats_snapshot() const;
  void record_dag_stats(std::uint64_t requested, std::uint64_t after_cse,
                        std::uint64_t ts_execs, std::uint64_t cs_execs,
                        std::uint64_t elem_execs);
  void record_backtest_runs(std::uint64_t count);

private:
  mutable std::mutex mtx_;
  std::size_t memory_budget_bytes_;
  std::size_t current_cache_bytes_ = 0;
  // LRU list: front = most recently used, back = least recently used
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
PyObject* native_engine_eval_batch(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_eval_and_backtest(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_backtest_sweep(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_engine_stats(PyObject* self, PyObject* args);
PyObject* native_engine_clear_cache(PyObject* self, PyObject* args, PyObject* kwargs);

}  // namespace factorpool::compute
