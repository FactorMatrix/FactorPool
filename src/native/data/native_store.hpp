#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace factorpool::native_data {

constexpr const char* kDatasetCapsuleName = "factorpool.NativeDataset";

struct NativeDataset {
  std::string dataset_id;
  std::string data_version;
  bool is_intraday = false;

  // Immutable execution/context metadata included in cache fingerprint
  std::string base_freq = "1d";
  std::string agg_freq;
  std::string adj_mode = "dynamic_forward";
  std::string pit_mode = "asof";
  std::string missing_policy = "nan_mask";
  std::uint64_t warmup_bars = 0;
  std::string algo_version = "fp-native-v2";

  std::size_t n_times = 0;
  std::size_t n_symbols = 0;

  // Time & symbol axes
  std::vector<std::int64_t> timestamps;       // length T (monotonic sorted, epoch ns/s or YYYYMMDD int)
  std::vector<std::int64_t> trading_day_ids;  // length T
  std::vector<std::string> symbols;           // length N (sorted unique)
  std::unordered_map<std::string, std::size_t> symbol_to_idx;

  // Precomputed 64-bit FNV-1a fingerprints of the time & symbol axes
  std::uint64_t universe_hash = 0;
  std::uint64_t time_axis_hash = 0;

  // Valid mask (T * N): 1 = valid observation, 0 = missing/delisted
  std::vector<std::uint8_t> valid_mask;

  // Base columnar fields (each T * N contiguous row-major double, NaN where missing)
  // Only requested fields are materialized; shared read-only across all factors/tasks.
  std::unordered_map<std::string, std::vector<double>> fields;

  // Lazily derived & cached series (computed once in C++20, shared across all factors)
  mutable std::mutex derived_mtx;
  mutable bool returns_ready = false;
  mutable std::vector<double> returns_buf;       // T * N
  mutable std::uint64_t returns_compute_count = 0;

  mutable bool adj_ready = false;
  mutable std::vector<double> adj_q_buf;         // T * N (cumulative adjustment factor)
  mutable std::vector<std::int64_t> adj_seg_buf; // T * N (comparable segment id)
  mutable std::uint64_t adj_compute_count = 0;

  void finalize_fingerprints();
  std::string context_fingerprint() const;
  void ensure_returns() const;
  void ensure_dynamic_adj() const;
  std::size_t memory_bytes() const;
};

// Unwrap a shared_ptr<NativeDataset> from a Python Capsule.
std::shared_ptr<NativeDataset> unwrap_dataset(PyObject* obj);
PyObject* wrap_dataset(std::shared_ptr<NativeDataset> ds);

// Read a 1D sequence of doubles from Python (supports buffer protocol, array.array, memoryview, list, tuple)
// with ZERO NumPy dependency.
std::vector<double> py_to_f64_vec(PyObject* obj, const char* name);
std::vector<std::int64_t> py_to_i64_vec(PyObject* obj, const char* name);
std::vector<std::string> py_to_str_vec(PyObject* obj, const char* name);

// Python C API entry points
PyObject* native_dataset_from_long_table(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_dataset_from_dense(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_dataset_attach_pit(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_dataset_consolidate(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_dataset_get_returns(PyObject* self, PyObject* args);
PyObject* native_dataset_get_field(PyObject* self, PyObject* args);
PyObject* native_dataset_export_fpcl(PyObject* self, PyObject* args);
PyObject* native_dataset_info(PyObject* self, PyObject* args);

}  // namespace factorpool::native_data
