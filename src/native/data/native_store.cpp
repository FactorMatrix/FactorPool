#include "native_store.hpp"
#include "../parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace factorpool::native_data {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void dataset_capsule_destructor(PyObject* cap) {
  auto* ptr = static_cast<std::shared_ptr<NativeDataset>*>(
      PyCapsule_GetPointer(cap, kDatasetCapsuleName));
  delete ptr;
}

// Fast 64-bit FNV-1a hash for deterministic universe and time-axis fingerprints.
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

inline std::uint64_t fnv1a_bytes(std::uint64_t h, const void* data, std::size_t len) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < len; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= kFnvPrime;
  }
  return h;
}

std::string hex64(std::uint64_t v) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

// Fast CRC32 (IEEE 802.3) matching Python zlib.crc32 for FPCL cache frames.
std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) {
  static const auto table = []() {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

}  // namespace

void NativeDataset::finalize_fingerprints() {
  std::uint64_t uh = kFnvOffset;
  const std::uint8_t sep = 0;
  for (const auto& s : symbols) {
    uh = fnv1a_bytes(uh, s.data(), s.size());
    uh = fnv1a_bytes(uh, &sep, 1);
  }
  universe_hash = uh;

  std::uint64_t th = kFnvOffset;
  if (!timestamps.empty()) {
    th = fnv1a_bytes(th, timestamps.data(), timestamps.size() * sizeof(std::int64_t));
  }
  if (!trading_day_ids.empty()) {
    th = fnv1a_bytes(th, trading_day_ids.data(), trading_day_ids.size() * sizeof(std::int64_t));
  }
  time_axis_hash = th;
}

std::string NativeDataset::context_fingerprint() const {
  const std::int64_t ts0 = timestamps.empty() ? 0 : timestamps.front();
  const std::int64_t ts1 = timestamps.empty() ? 0 : timestamps.back();
  std::ostringstream oss;
  oss << "ctx:" << dataset_id
      << "|v=" << data_version
      << "|T=" << n_times
      << "|N=" << n_symbols
      << "|ts=" << ts0 << ".." << ts1
      << "|th=" << hex64(time_axis_hash)
      << "|uh=" << hex64(universe_hash)
      << "|bf=" << base_freq
      << "|af=" << agg_freq
      << "|adj=" << adj_mode
      << "|pit=" << pit_mode
      << "|mp=" << missing_policy
      << "|wu=" << warmup_bars
      << "|av=" << algo_version;
  return oss.str();
}

std::shared_ptr<NativeDataset> unwrap_dataset(PyObject* obj) {
  auto* ptr = static_cast<std::shared_ptr<NativeDataset>*>(
      PyCapsule_GetPointer(obj, kDatasetCapsuleName));
  if (!ptr || !(*ptr)) {
    throw std::invalid_argument("Expected a valid factorpool.NativeDataset capsule");
  }
  return *ptr;
}

PyObject* wrap_dataset(std::shared_ptr<NativeDataset> ds) {
  auto* holder = new std::shared_ptr<NativeDataset>(std::move(ds));
  PyObject* cap = PyCapsule_New(holder, kDatasetCapsuleName, dataset_capsule_destructor);
  if (!cap) {
    delete holder;
    return nullptr;
  }
  return cap;
}

std::vector<double> py_to_f64_vec(PyObject* obj, const char* name) {
  // Fast path 1: contiguous buffer protocol (array.array('d'), memoryview, bytes-like, numpy)
  Py_buffer view{};
  if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) == 0) {
    std::vector<double> out;
    const std::string_view fmt = view.format ? view.format : "";
    const bool is_f64 = (view.itemsize == sizeof(double)) &&
                        (fmt == "d" || fmt == "=d" || fmt == "@d" || fmt == "<d");
    if (is_f64 && PyBuffer_IsContiguous(&view, 'C')) {
      const std::size_t n = static_cast<std::size_t>(view.len) / sizeof(double);
      out.resize(n);
      if (n > 0) std::memcpy(out.data(), view.buf, n * sizeof(double));
      PyBuffer_Release(&view);
      return out;
    }
    PyBuffer_Release(&view);
  } else {
    PyErr_Clear();
  }

  // Fast path 2: Python sequence (list / tuple of float / int / None)
  PyObject* seq = PySequence_Fast(obj, name);
  if (!seq) throw std::invalid_argument(std::string(name) + ": expected numeric sequence or buffer");
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  std::vector<double> out(static_cast<std::size_t>(n), kNaN);
  PyObject** items = PySequence_Fast_ITEMS(seq);
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* it = items[i];
    if (it == Py_None) {
      out[static_cast<std::size_t>(i)] = kNaN;
    } else if (PyFloat_CheckExact(it)) {
      out[static_cast<std::size_t>(i)] = PyFloat_AS_DOUBLE(it);
    } else if (PyLong_Check(it)) {
      out[static_cast<std::size_t>(i)] = PyLong_AsDouble(it);
      if (PyErr_Occurred()) {
        Py_DECREF(seq);
        throw std::invalid_argument(std::string(name) + ": integer overflow converting to float64");
      }
    } else {
      const double v = PyFloat_AsDouble(it);
      if (v == -1.0 && PyErr_Occurred()) {
        Py_DECREF(seq);
        throw std::invalid_argument(std::string(name) + ": non-numeric element");
      }
      out[static_cast<std::size_t>(i)] = v;
    }
  }
  Py_DECREF(seq);
  return out;
}

std::vector<std::int64_t> py_to_i64_vec(PyObject* obj, const char* name) {
  Py_buffer view{};
  if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) == 0) {
    const std::string_view fmt = view.format ? view.format : "";
    const bool is_i64 = (view.itemsize == sizeof(std::int64_t)) &&
                        (fmt == "q" || fmt == "=q" || fmt == "@q" || fmt == "<q" ||
                         fmt == "l" || fmt == "=l" || fmt == "@l");
    if (is_i64 && PyBuffer_IsContiguous(&view, 'C')) {
      const std::size_t n = static_cast<std::size_t>(view.len) / sizeof(std::int64_t);
      std::vector<std::int64_t> out(n);
      if (n > 0) std::memcpy(out.data(), view.buf, n * sizeof(std::int64_t));
      PyBuffer_Release(&view);
      return out;
    }
    PyBuffer_Release(&view);
  } else {
    PyErr_Clear();
  }

  PyObject* seq = PySequence_Fast(obj, name);
  if (!seq) throw std::invalid_argument(std::string(name) + ": expected int64 sequence or buffer");
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  std::vector<std::int64_t> out(static_cast<std::size_t>(n), 0);
  PyObject** items = PySequence_Fast_ITEMS(seq);
  for (Py_ssize_t i = 0; i < n; ++i) {
    const long long v = PyLong_AsLongLong(items[i]);
    if (v == -1 && PyErr_Occurred()) {
      Py_DECREF(seq);
      throw std::invalid_argument(std::string(name) + ": non-integer element");
    }
    out[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(v);
  }
  Py_DECREF(seq);
  return out;
}

std::vector<std::string> py_to_str_vec(PyObject* obj, const char* name) {
  PyObject* seq = PySequence_Fast(obj, name);
  if (!seq) throw std::invalid_argument(std::string(name) + ": expected string sequence");
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  std::vector<std::string> out;
  out.reserve(static_cast<std::size_t>(n));
  PyObject** items = PySequence_Fast_ITEMS(seq);
  for (Py_ssize_t i = 0; i < n; ++i) {
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(items[i], &len);
    if (!s) {
      Py_DECREF(seq);
      throw std::invalid_argument(std::string(name) + ": expected str elements");
    }
    out.emplace_back(s, static_cast<std::size_t>(len));
  }
  Py_DECREF(seq);
  return out;
}

void NativeDataset::ensure_returns() const {
  std::lock_guard<std::mutex> lk(derived_mtx);
  if (returns_ready) return;

  const std::size_t T = n_times;
  const std::size_t N = n_symbols;
  returns_buf.assign(T * N, kNaN);

  auto it_close = fields.find("close");
  if (it_close == fields.end() || it_close->second.size() != T * N) {
    returns_ready = true;
    ++returns_compute_count;
    return;
  }
  const double* close = it_close->second.data();
  const auto it_prev = fields.find("prev_close");
  const double* prev_close =
      (it_prev != fields.end() && it_prev->second.size() == T * N) ? it_prev->second.data() : nullptr;
  const auto it_vol = fields.find("volume");
  const double* volume =
      (it_vol != fields.end() && it_vol->second.size() == T * N) ? it_vol->second.data() : nullptr;

  fp::parallel_for(N, T * N, [&](std::size_t s) {
    double last_valid_close = kNaN;
    std::int64_t last_day = std::numeric_limits<std::int64_t>::min();
    for (std::size_t t = 0; t < T; ++t) {
      const std::size_t idx = t * N + s;
      const double c = close[idx];
      const std::int64_t day = (t < trading_day_ids.size()) ? trading_day_ids[t] : static_cast<std::int64_t>(t);
      const bool is_new_day = (t == 0 || day != last_day);

      // Confirmed no-trade bar (volume == 0 with finite close) -> 0.0 return
      if (volume && std::isfinite(volume[idx]) && volume[idx] == 0.0 && std::isfinite(c)) {
        returns_buf[idx] = 0.0;
        last_valid_close = c;
        last_day = day;
        continue;
      }

      if (!std::isfinite(c) || c <= 0.0) {
        returns_buf[idx] = kNaN;
        last_day = day;
        continue;
      }

      double ref = kNaN;
      if (!is_intraday) {
        if (prev_close && std::isfinite(prev_close[idx]) && prev_close[idx] > 0.0) {
          ref = prev_close[idx];
        } else if (std::isfinite(last_valid_close) && last_valid_close > 0.0) {
          ref = last_valid_close;
        }
      } else {
        if (is_new_day) {
          if (prev_close && std::isfinite(prev_close[idx]) && prev_close[idx] > 0.0) {
            ref = prev_close[idx];
          } else if (std::isfinite(last_valid_close) && last_valid_close > 0.0) {
            ref = last_valid_close;
          }
        } else {
          if (std::isfinite(last_valid_close) && last_valid_close > 0.0) {
            ref = last_valid_close;
          }
        }
      }

      if (std::isfinite(ref) && ref > 0.0) {
        returns_buf[idx] = c / ref - 1.0;
      } else {
        returns_buf[idx] = kNaN;
      }
      last_valid_close = c;
      last_day = day;
    }
  });

  returns_ready = true;
  ++returns_compute_count;
}

void NativeDataset::ensure_dynamic_adj() const {
  std::lock_guard<std::mutex> lk(derived_mtx);
  if (adj_ready) return;

  const std::size_t T = n_times;
  const std::size_t N = n_symbols;
  adj_q_buf.assign(T * N, 1.0);
  adj_seg_buf.assign(T * N, 0);

  const auto it_close = fields.find("close");
  const auto it_prev = fields.find("prev_close");
  const auto it_adj = fields.find("adj_factor");

  if (it_adj != fields.end() && it_adj->second.size() == T * N) {
    const double* adj = it_adj->second.data();
    fp::parallel_for(N, T * N, [&](std::size_t s) {
      double last_q = 1.0;
      std::int64_t seg = 0;
      for (std::size_t t = 0; t < T; ++t) {
        const std::size_t idx = t * N + s;
        const double a = adj[idx];
        if (std::isfinite(a) && a > 0.0) {
          last_q = a;
        } else {
          ++seg;
        }
        adj_q_buf[idx] = last_q;
        adj_seg_buf[idx] = seg;
      }
    });
  } else if (it_close != fields.end() && it_prev != fields.end() &&
             it_close->second.size() == T * N && it_prev->second.size() == T * N) {
    const double* close = it_close->second.data();
    const double* prev = it_prev->second.data();
    fp::parallel_for(N, T * N, [&](std::size_t s) {
      double q = 1.0;
      double prev_day_close = kNaN;
      std::int64_t last_day = std::numeric_limits<std::int64_t>::min();
      std::int64_t seg = 0;
      for (std::size_t t = 0; t < T; ++t) {
        const std::size_t idx = t * N + s;
        const std::int64_t day = (t < trading_day_ids.size()) ? trading_day_ids[t] : static_cast<std::int64_t>(t);
        if (t > 0 && day != last_day && std::isfinite(prev_day_close) && prev_day_close > 0.0 &&
            std::isfinite(prev[idx]) && prev[idx] > 0.0) {
          const double ratio = prev[idx] / prev_day_close;
          if (std::abs(ratio - 1.0) > 1e-6) {
            q *= ratio;
          }
        }
        adj_q_buf[idx] = q;
        adj_seg_buf[idx] = seg;
        if (std::isfinite(close[idx]) && close[idx] > 0.0) {
          prev_day_close = close[idx];
        }
        last_day = day;
      }
    });
  }

  adj_ready = true;
  ++adj_compute_count;
}

std::size_t NativeDataset::memory_bytes() const {
  std::size_t total = timestamps.size() * sizeof(std::int64_t) +
                      trading_day_ids.size() * sizeof(std::int64_t) +
                      valid_mask.size() * sizeof(std::uint8_t);
  for (const auto& kv : fields) {
    total += kv.second.size() * sizeof(double);
  }
  total += returns_buf.size() * sizeof(double);
  total += adj_q_buf.size() * sizeof(double) + adj_seg_buf.size() * sizeof(std::int64_t);
  return total;
}

// ---------------------------------------------------------------------------
// Python C API: Long-table ingestion (zero NumPy/Pandas)
// ---------------------------------------------------------------------------

PyObject* native_dataset_from_long_table(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "timestamps", "symbols", "fields", "trading_day_ids",
        "is_intraday", "dataset_id", "data_version",
        "base_freq", "agg_freq", "adj_mode", "pit_mode",
        "missing_policy", "warmup_bars", "algo_version", nullptr};
    PyObject *ts_obj = nullptr, *sym_obj = nullptr, *fields_obj = nullptr;
    PyObject* day_obj = Py_None;
    int is_intraday = 0;
    const char* dataset_id = "default";
    const char* data_version = "v1";
    const char* base_freq = nullptr;
    const char* agg_freq = "";
    const char* adj_mode = "dynamic_forward";
    const char* pit_mode = "asof";
    const char* missing_policy = "nan_mask";
    unsigned long long warmup_bars = 0;
    const char* algo_version = "fp-native-v2";
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OpsszssssKs:native_dataset_from_long_table",
            const_cast<char**>(kwlist),
            &ts_obj, &sym_obj, &fields_obj, &day_obj, &is_intraday, &dataset_id, &data_version,
            &base_freq, &agg_freq, &adj_mode, &pit_mode, &missing_policy, &warmup_bars, &algo_version)) {
      return nullptr;
    }
    if (!PyDict_Check(fields_obj)) {
      throw std::invalid_argument("fields must be a dict[str, sequence]");
    }

    auto raw_ts = py_to_i64_vec(ts_obj, "timestamps");
    auto raw_syms = py_to_str_vec(sym_obj, "symbols");
    const std::size_t M = raw_ts.size();
    if (raw_syms.size() != M) {
      throw std::invalid_argument("timestamps and symbols must have equal length");
    }
    std::vector<std::int64_t> raw_days;
    if (day_obj != Py_None) {
      raw_days = py_to_i64_vec(day_obj, "trading_day_ids");
      if (raw_days.size() != M) {
        throw std::invalid_argument("trading_day_ids must match timestamps length");
      }
    }

    std::vector<std::pair<std::string, std::vector<double>>> raw_fields;
    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(fields_obj, &pos, &k, &v)) {
      const char* fname = PyUnicode_AsUTF8(k);
      if (!fname) throw std::invalid_argument("field keys must be str");
      auto vec = py_to_f64_vec(v, fname);
      if (vec.size() != M) {
        throw std::invalid_argument(std::string("field '") + fname + "' length must match timestamps");
      }
      raw_fields.emplace_back(fname, std::move(vec));
    }

    auto ds = std::make_shared<NativeDataset>();
    ds->dataset_id = dataset_id;
    ds->data_version = data_version;
    ds->is_intraday = (is_intraday != 0);
    ds->base_freq = base_freq ? std::string(base_freq) : (ds->is_intraday ? "1m" : "1d");
    ds->agg_freq = agg_freq ? agg_freq : "";
    ds->adj_mode = adj_mode ? adj_mode : "dynamic_forward";
    ds->pit_mode = pit_mode ? pit_mode : "asof";
    ds->missing_policy = missing_policy ? missing_policy : "nan_mask";
    ds->warmup_bars = static_cast<std::uint64_t>(warmup_bars);
    ds->algo_version = algo_version ? algo_version : "fp-native-v2";

    PyThreadState* thread = PyEval_SaveThread();
    try {
      std::vector<std::int64_t> uniq_ts = raw_ts;
      std::sort(uniq_ts.begin(), uniq_ts.end());
      uniq_ts.erase(std::unique(uniq_ts.begin(), uniq_ts.end()), uniq_ts.end());

      std::vector<std::string> uniq_syms = raw_syms;
      std::sort(uniq_syms.begin(), uniq_syms.end());
      uniq_syms.erase(std::unique(uniq_syms.begin(), uniq_syms.end()), uniq_syms.end());

      const std::size_t T = uniq_ts.size();
      const std::size_t N = uniq_syms.size();
      ds->n_times = T;
      ds->n_symbols = N;
      ds->timestamps = std::move(uniq_ts);
      ds->symbols = std::move(uniq_syms);
      ds->trading_day_ids.assign(T, 0);
      if (raw_days.empty()) {
        for (std::size_t t = 0; t < T; ++t) ds->trading_day_ids[t] = static_cast<std::int64_t>(t);
      }

      std::unordered_map<std::int64_t, std::size_t> ts_map;
      ts_map.reserve(T * 2 + 1);
      for (std::size_t t = 0; t < T; ++t) ts_map.emplace(ds->timestamps[t], t);

      ds->symbol_to_idx.reserve(N * 2 + 1);
      for (std::size_t s = 0; s < N; ++s) ds->symbol_to_idx.emplace(ds->symbols[s], s);

      ds->valid_mask.assign(T * N, 0);
      for (const auto& kv : raw_fields) {
        ds->fields[kv.first].assign(T * N, kNaN);
      }

      for (std::size_t r = 0; r < M; ++r) {
        const std::size_t ti = ts_map[raw_ts[r]];
        const std::size_t si = ds->symbol_to_idx[raw_syms[r]];
        const std::size_t idx = ti * N + si;
        ds->valid_mask[idx] = 1;
        if (!raw_days.empty()) ds->trading_day_ids[ti] = raw_days[r];
        for (const auto& kv : raw_fields) {
          ds->fields[kv.first][idx] = kv.second[r];
        }
      }
      ds->finalize_fingerprints();
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    return wrap_dataset(std::move(ds));
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_dataset_from_dense(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "timestamps", "symbols", "fields", "trading_day_ids",
        "is_intraday", "dataset_id", "data_version",
        "base_freq", "agg_freq", "adj_mode", "pit_mode",
        "missing_policy", "warmup_bars", "algo_version", nullptr};
    PyObject *ts_obj = nullptr, *sym_obj = nullptr, *fields_obj = nullptr;
    PyObject* day_obj = Py_None;
    int is_intraday = 0;
    const char* dataset_id = "default";
    const char* data_version = "v1";
    const char* base_freq = nullptr;
    const char* agg_freq = "";
    const char* adj_mode = "dynamic_forward";
    const char* pit_mode = "asof";
    const char* missing_policy = "nan_mask";
    unsigned long long warmup_bars = 0;
    const char* algo_version = "fp-native-v2";
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OpsszssssKs:native_dataset_from_dense",
            const_cast<char**>(kwlist),
            &ts_obj, &sym_obj, &fields_obj, &day_obj, &is_intraday, &dataset_id, &data_version,
            &base_freq, &agg_freq, &adj_mode, &pit_mode, &missing_policy, &warmup_bars, &algo_version)) {
      return nullptr;
    }
    if (!PyDict_Check(fields_obj)) {
      throw std::invalid_argument("fields must be a dict[str, buffer/sequence]");
    }

    auto ds = std::make_shared<NativeDataset>();
    ds->dataset_id = dataset_id;
    ds->data_version = data_version;
    ds->is_intraday = (is_intraday != 0);
    ds->base_freq = base_freq ? std::string(base_freq) : (ds->is_intraday ? "1m" : "1d");
    ds->agg_freq = agg_freq ? agg_freq : "";
    ds->adj_mode = adj_mode ? adj_mode : "dynamic_forward";
    ds->pit_mode = pit_mode ? pit_mode : "asof";
    ds->missing_policy = missing_policy ? missing_policy : "nan_mask";
    ds->warmup_bars = static_cast<std::uint64_t>(warmup_bars);
    ds->algo_version = algo_version ? algo_version : "fp-native-v2";

    ds->timestamps = py_to_i64_vec(ts_obj, "timestamps");
    ds->symbols = py_to_str_vec(sym_obj, "symbols");
    const std::size_t T = ds->timestamps.size();
    const std::size_t N = ds->symbols.size();
    ds->n_times = T;
    ds->n_symbols = N;

    if (day_obj != Py_None) {
      ds->trading_day_ids = py_to_i64_vec(day_obj, "trading_day_ids");
      if (ds->trading_day_ids.size() != T) {
        throw std::invalid_argument("trading_day_ids length must match T");
      }
    } else {
      ds->trading_day_ids.resize(T);
      std::iota(ds->trading_day_ids.begin(), ds->trading_day_ids.end(), 0);
    }

    ds->symbol_to_idx.reserve(N * 2 + 1);
    for (std::size_t s = 0; s < N; ++s) ds->symbol_to_idx.emplace(ds->symbols[s], s);

    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(fields_obj, &pos, &k, &v)) {
      const char* fname = PyUnicode_AsUTF8(k);
      if (!fname) throw std::invalid_argument("field keys must be str");
      auto vec = py_to_f64_vec(v, fname);
      if (vec.size() != T * N) {
        throw std::invalid_argument(std::string("dense field '") + fname + "' size must equal T * N");
      }
      ds->fields.emplace(fname, std::move(vec));
    }

    ds->valid_mask.assign(T * N, 1);
    auto it_ref = ds->fields.find("close");
    if (it_ref == ds->fields.end() && !ds->fields.empty()) it_ref = ds->fields.begin();
    if (it_ref != ds->fields.end()) {
      const double* ptr = it_ref->second.data();
      for (std::size_t i = 0; i < T * N; ++i) {
        ds->valid_mask[i] = std::isfinite(ptr[i]) ? 1 : 0;
      }
    }
    ds->finalize_fingerprints();

    return wrap_dataset(std::move(ds));
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Python C API: Pure C++20 PIT Financial As-Of Alignment (zero lookahead)
// ---------------------------------------------------------------------------

PyObject* native_dataset_attach_pit(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "dataset", "field_name", "available_times", "symbols", "values", nullptr};
    PyObject *ds_obj = nullptr, *avail_obj = nullptr, *sym_obj = nullptr, *val_obj = nullptr;
    const char* field_name = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OsOOO:native_dataset_attach_pit",
            const_cast<char**>(kwlist),
            &ds_obj, &field_name, &avail_obj, &sym_obj, &val_obj)) {
      return nullptr;
    }

    auto ds = unwrap_dataset(ds_obj);
    auto avail_ts = py_to_i64_vec(avail_obj, "available_times");
    auto syms = py_to_str_vec(sym_obj, "symbols");
    auto vals = py_to_f64_vec(val_obj, "values");
    const std::size_t M = avail_ts.size();
    if (syms.size() != M || vals.size() != M) {
      throw std::invalid_argument("PIT available_times, symbols, values must have equal length");
    }

    const std::size_t T = ds->n_times;
    const std::size_t N = ds->n_symbols;
    std::vector<double> aligned(T * N, kNaN);

    PyThreadState* thread = PyEval_SaveThread();
    try {
      std::vector<std::vector<std::pair<std::int64_t, double>>> per_sym(N);
      for (std::size_t r = 0; r < M; ++r) {
        auto it = ds->symbol_to_idx.find(syms[r]);
        if (it == ds->symbol_to_idx.end()) continue;
        per_sym[it->second].emplace_back(avail_ts[r], vals[r]);
      }

      fp::parallel_for(N, T * N, [&](std::size_t s) {
        auto& recs = per_sym[s];
        if (recs.empty()) return;
        std::stable_sort(recs.begin(), recs.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::size_t ptr = 0;
        double current_val = kNaN;
        for (std::size_t t = 0; t < T; ++t) {
          const std::int64_t bar_ts = ds->timestamps[t];
          while (ptr < recs.size() && recs[ptr].first <= bar_ts) {
            current_val = recs[ptr].second;
            ++ptr;
          }
          aligned[t * N + s] = current_val;
        }
      });

      ds->fields[field_name] = std::move(aligned);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    Py_RETURN_NONE;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Python C API: Pure C++20 Multi-Frequency Consolidation
// ---------------------------------------------------------------------------

PyObject* native_dataset_consolidate(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"dataset", "bucket_ids", "new_dataset_id", "agg_freq", nullptr};
    PyObject *ds_obj = nullptr, *bucket_obj = nullptr;
    const char* new_id = nullptr;
    const char* agg_freq = "consolidated";
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO|zs:native_dataset_consolidate",
            const_cast<char**>(kwlist), &ds_obj, &bucket_obj, &new_id, &agg_freq)) {
      return nullptr;
    }

    auto src = unwrap_dataset(ds_obj);
    auto buckets = py_to_i64_vec(bucket_obj, "bucket_ids");
    if (buckets.size() != src->n_times) {
      throw std::invalid_argument("bucket_ids length must match dataset T");
    }

    auto dst = std::make_shared<NativeDataset>();
    dst->dataset_id = new_id ? std::string(new_id) : (src->dataset_id + ":consolidated");
    dst->data_version = src->data_version;
    dst->is_intraday = src->is_intraday;
    dst->base_freq = src->base_freq;
    dst->agg_freq = agg_freq ? agg_freq : "consolidated";
    dst->adj_mode = src->adj_mode;
    dst->pit_mode = src->pit_mode;
    dst->missing_policy = src->missing_policy;
    dst->warmup_bars = src->warmup_bars;
    dst->algo_version = src->algo_version;
    dst->symbols = src->symbols;
    dst->symbol_to_idx = src->symbol_to_idx;
    dst->n_symbols = src->n_symbols;

    PyThreadState* thread = PyEval_SaveThread();
    try {
      struct Span { std::size_t start; std::size_t end; };
      std::vector<Span> spans;
      for (std::size_t t = 0; t < src->n_times; ) {
        std::size_t e = t + 1;
        while (e < src->n_times && buckets[e] == buckets[t]) ++e;
        spans.push_back({t, e});
        t = e;
      }

      const std::size_t K = spans.size();
      const std::size_t N = src->n_symbols;
      dst->n_times = K;
      dst->timestamps.resize(K);
      dst->trading_day_ids.resize(K);
      dst->valid_mask.assign(K * N, 0);

      for (std::size_t k = 0; k < K; ++k) {
        dst->timestamps[k] = src->timestamps[spans[k].end - 1];
        dst->trading_day_ids[k] = src->trading_day_ids[spans[k].end - 1];
      }

      for (const auto& kv : src->fields) {
        const std::string& fname = kv.first;
        const double* in = kv.second.data();
        std::vector<double> out(K * N, kNaN);

        enum class Rule { FIRST, MAX, MIN, LAST, SUM };
        Rule rule = Rule::LAST;
        if (fname == "open" || fname == "prev_close") rule = Rule::FIRST;
        else if (fname == "high") rule = Rule::MAX;
        else if (fname == "low") rule = Rule::MIN;
        else if (fname == "volume" || fname == "amount" || fname == "turnover") rule = Rule::SUM;

        fp::parallel_for(K, K * N, [&](std::size_t k) {
          const std::size_t t0 = spans[k].start;
          const std::size_t t1 = spans[k].end;
          for (std::size_t s = 0; s < N; ++s) {
            double acc = kNaN;
            bool has = false;
            for (std::size_t t = t0; t < t1; ++t) {
              const double v = in[t * N + s];
              if (!std::isfinite(v)) continue;
              if (!has) {
                acc = v;
                has = true;
              } else {
                switch (rule) {
                  case Rule::FIRST: break;
                  case Rule::LAST: acc = v; break;
                  case Rule::MAX: if (v > acc) acc = v; break;
                  case Rule::MIN: if (v < acc) acc = v; break;
                  case Rule::SUM: acc += v; break;
                }
              }
            }
            if (has) {
              out[k * N + s] = acc;
              if (fname == "close") dst->valid_mask[k * N + s] = 1;
            }
          }
        });
        dst->fields.emplace(fname, std::move(out));
      }
      dst->finalize_fingerprints();
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    return wrap_dataset(std::move(dst));
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_dataset_get_returns(PyObject*, PyObject* args) {
  try {
    PyObject* ds_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O:native_dataset_get_returns", &ds_obj)) return nullptr;
    auto ds = unwrap_dataset(ds_obj);
    PyThreadState* thread = PyEval_SaveThread();
    ds->ensure_returns();
    PyEval_RestoreThread(thread);
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(ds->returns_buf.data()),
        static_cast<Py_ssize_t>(ds->returns_buf.size() * sizeof(double)));
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_dataset_get_field(PyObject*, PyObject* args) {
  try {
    PyObject* ds_obj = nullptr;
    const char* fname = nullptr;
    if (!PyArg_ParseTuple(args, "Os:native_dataset_get_field", &ds_obj, &fname)) return nullptr;
    auto ds = unwrap_dataset(ds_obj);
    auto it = ds->fields.find(fname);
    if (it == ds->fields.end()) {
      throw std::invalid_argument(std::string("Field not found in dataset: ") + fname);
    }
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(it->second.data()),
        static_cast<Py_ssize_t>(it->second.size() * sizeof(double)));
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_dataset_export_fpcl(PyObject*, PyObject* args) {
  try {
    PyObject* ds_obj = nullptr;
    const char* fname = nullptr;
    if (!PyArg_ParseTuple(args, "Os:native_dataset_export_fpcl", &ds_obj, &fname)) return nullptr;
    auto ds = unwrap_dataset(ds_obj);
    const std::vector<double>* vec_ptr = nullptr;
    if (std::string_view(fname) == "returns") {
      ds->ensure_returns();
      vec_ptr = &ds->returns_buf;
    } else {
      auto it = ds->fields.find(fname);
      if (it == ds->fields.end()) {
        throw std::invalid_argument(std::string("Field not found: ") + fname);
      }
      vec_ptr = &it->second;
    }

    const std::uint64_t count = vec_ptr->size();
    const std::size_t payload_bytes = static_cast<std::size_t>(count) * sizeof(double);
    const std::uint32_t crc = crc32_ieee(
        reinterpret_cast<const std::uint8_t*>(vec_ptr->data()), payload_bytes);

    std::string frame;
    frame.resize(20 + payload_bytes);
    char* p = frame.data();
    std::memcpy(p, "FPCL", 4);
    p[4] = 1;  // version
    p[5] = 1;  // DTYPE_F64
    std::uint16_t flags = 0;
    std::memcpy(p + 6, &flags, 2);
    std::memcpy(p + 8, &crc, 4);
    std::memcpy(p + 12, &count, 8);
    if (payload_bytes > 0) {
      std::memcpy(p + 20, vec_ptr->data(), payload_bytes);
    }
    return PyBytes_FromStringAndSize(frame.data(), static_cast<Py_ssize_t>(frame.size()));
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_dataset_info(PyObject*, PyObject* args) {
  try {
    PyObject* ds_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O:native_dataset_info", &ds_obj)) return nullptr;
    auto ds = unwrap_dataset(ds_obj);
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set = [&](const char* k, PyObject* v) {
      if (v) { PyDict_SetItemString(d, k, v); Py_DECREF(v); }
    };
    const std::string fp = ds->context_fingerprint();
    set("dataset_id", PyUnicode_FromString(ds->dataset_id.c_str()));
    set("data_version", PyUnicode_FromString(ds->data_version.c_str()));
    set("n_times", PyLong_FromSize_t(ds->n_times));
    set("n_symbols", PyLong_FromSize_t(ds->n_symbols));
    set("is_intraday", PyBool_FromLong(ds->is_intraday ? 1 : 0));
    set("base_freq", PyUnicode_FromString(ds->base_freq.c_str()));
    set("agg_freq", PyUnicode_FromString(ds->agg_freq.c_str()));
    set("adj_mode", PyUnicode_FromString(ds->adj_mode.c_str()));
    set("pit_mode", PyUnicode_FromString(ds->pit_mode.c_str()));
    set("missing_policy", PyUnicode_FromString(ds->missing_policy.c_str()));
    set("warmup_bars", PyLong_FromUnsignedLongLong(ds->warmup_bars));
    set("algo_version", PyUnicode_FromString(ds->algo_version.c_str()));
    set("start_ts", PyLong_FromLongLong(ds->timestamps.empty() ? 0 : ds->timestamps.front()));
    set("end_ts", PyLong_FromLongLong(ds->timestamps.empty() ? 0 : ds->timestamps.back()));
    set("universe_hash", PyUnicode_FromString(hex64(ds->universe_hash).c_str()));
    set("time_axis_hash", PyUnicode_FromString(hex64(ds->time_axis_hash).c_str()));
    set("context_fingerprint", PyUnicode_FromString(fp.c_str()));
    set("memory_bytes", PyLong_FromSize_t(ds->memory_bytes()));
    set("returns_cached", PyBool_FromLong(ds->returns_ready ? 1 : 0));
    set("returns_compute_count", PyLong_FromUnsignedLongLong(ds->returns_compute_count));
    set("adj_cached", PyBool_FromLong(ds->adj_ready ? 1 : 0));
    set("adj_compute_count", PyLong_FromUnsignedLongLong(ds->adj_compute_count));
    PyObject* field_list = PyList_New(static_cast<Py_ssize_t>(ds->fields.size()));
    Py_ssize_t idx = 0;
    for (const auto& kv : ds->fields) {
      PyList_SET_ITEM(field_list, idx++, PyUnicode_FromString(kv.first.c_str()));
    }
    set("fields", field_list);
    return d;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

}  // namespace factorpool::native_data
