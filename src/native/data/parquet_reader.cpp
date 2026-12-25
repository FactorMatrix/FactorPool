#include "parquet_reader.hpp"
#include "native_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace factorpool::native_data {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Standard Apache Arrow C Data Interface ABI structs (zero external header dependency).
struct ArrowSchema {
  const char* format;
  const char* name;
  const char* metadata;
  std::int64_t flags;
  std::int64_t n_children;
  ArrowSchema** children;
  ArrowSchema* dictionary;
  void (*release)(ArrowSchema*);
  void* private_data;
};

struct ArrowArray {
  std::int64_t length;
  std::int64_t null_count;
  std::int64_t offset;
  std::int64_t n_buffers;
  std::int64_t n_children;
  const void** buffers;
  ArrowArray** children;
  ArrowArray* dictionary;
  void (*release)(ArrowArray*);
  void* private_data;
};

inline bool arrow_is_valid(const std::uint8_t* validity, std::int64_t idx) noexcept {
  if (!validity) return true;
  return ((validity[idx >> 3] >> (idx & 7)) & 1u) != 0;
}

std::vector<std::int64_t> read_arrow_i64(const ArrowArray* arr, const ArrowSchema* sch, const char* name) {
  if (!arr || !sch || !sch->format) {
    throw std::invalid_argument(std::string(name) + ": null ArrowArray/ArrowSchema");
  }
  const std::string_view fmt(sch->format);
  const std::size_t n = static_cast<std::size_t>(arr->length);
  const std::int64_t off = arr->offset;
  const auto* validity = (arr->n_buffers > 0) ? static_cast<const std::uint8_t*>(arr->buffers[0]) : nullptr;
  std::vector<std::int64_t> out(n, 0);

  if (fmt == "l" || fmt == "L" || fmt == "tdm" || fmt.rfind("ts", 0) == 0) {
    const auto* data = static_cast<const std::int64_t*>(arr->buffers[1]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      out[i] = arrow_is_valid(validity, idx) ? data[idx] : 0;
    }
  } else if (fmt == "i" || fmt == "I" || fmt == "tdD") {
    const auto* data = static_cast<const std::int32_t*>(arr->buffers[1]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      out[i] = arrow_is_valid(validity, idx) ? static_cast<std::int64_t>(data[idx]) : 0;
    }
  } else {
    throw std::invalid_argument(std::string(name) + ": unsupported Arrow integer/timestamp format '" + std::string(fmt) + "'");
  }
  return out;
}

std::vector<double> read_arrow_f64(const ArrowArray* arr, const ArrowSchema* sch, const char* name) {
  if (!arr || !sch || !sch->format) {
    throw std::invalid_argument(std::string(name) + ": null ArrowArray/ArrowSchema");
  }
  const std::string_view fmt(sch->format);
  const std::size_t n = static_cast<std::size_t>(arr->length);
  const std::int64_t off = arr->offset;
  const auto* validity = (arr->n_buffers > 0) ? static_cast<const std::uint8_t*>(arr->buffers[0]) : nullptr;
  std::vector<double> out(n, kNaN);

  if (fmt == "g") {  // float64
    const auto* data = static_cast<const double*>(arr->buffers[1]);
    if (!validity && off == 0 && n > 0) {
      std::memcpy(out.data(), data, n * sizeof(double));
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t idx = off + static_cast<std::int64_t>(i);
        out[i] = arrow_is_valid(validity, idx) ? data[idx] : kNaN;
      }
    }
  } else if (fmt == "f") {  // float32
    const auto* data = static_cast<const float*>(arr->buffers[1]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      out[i] = arrow_is_valid(validity, idx) ? static_cast<double>(data[idx]) : kNaN;
    }
  } else if (fmt == "l") {  // int64 -> double
    const auto* data = static_cast<const std::int64_t*>(arr->buffers[1]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      out[i] = arrow_is_valid(validity, idx) ? static_cast<double>(data[idx]) : kNaN;
    }
  } else if (fmt == "i") {  // int32 -> double
    const auto* data = static_cast<const std::int32_t*>(arr->buffers[1]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      out[i] = arrow_is_valid(validity, idx) ? static_cast<double>(data[idx]) : kNaN;
    }
  } else {
    throw std::invalid_argument(std::string(name) + ": unsupported Arrow numeric format '" + std::string(fmt) + "'");
  }
  return out;
}

std::vector<std::string> read_arrow_utf8(const ArrowArray* arr, const ArrowSchema* sch, const char* name) {
  if (!arr || !sch || !sch->format) {
    throw std::invalid_argument(std::string(name) + ": null ArrowArray/ArrowSchema");
  }
  const std::string_view fmt(sch->format);
  const std::size_t n = static_cast<std::size_t>(arr->length);
  const std::int64_t off = arr->offset;
  const auto* validity = (arr->n_buffers > 0) ? static_cast<const std::uint8_t*>(arr->buffers[0]) : nullptr;

  // Dictionary-encoded strings (common in Parquet instrument columns!)
  if (arr->dictionary && sch->dictionary) {
    auto dict_vals = read_arrow_utf8(arr->dictionary, sch->dictionary, "dictionary");
    auto indices = read_arrow_i64(arr, sch, name);
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      if (!arrow_is_valid(validity, idx)) {
        out.emplace_back();
      } else {
        const std::int64_t di = indices[i];
        if (di < 0 || static_cast<std::size_t>(di) >= dict_vals.size()) {
          throw std::invalid_argument(std::string(name) + ": dictionary index out of range");
        }
        out.push_back(dict_vals[static_cast<std::size_t>(di)]);
      }
    }
    return out;
  }

  std::vector<std::string> out;
  out.reserve(n);
  if (fmt == "u") {  // utf8 (32-bit offsets)
    const auto* offsets = static_cast<const std::int32_t*>(arr->buffers[1]);
    const auto* chars = static_cast<const char*>(arr->buffers[2]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      if (!arrow_is_valid(validity, idx)) {
        out.emplace_back();
      } else {
        const std::int32_t s0 = offsets[idx];
        const std::int32_t s1 = offsets[idx + 1];
        out.emplace_back(chars + s0, static_cast<std::size_t>(s1 - s0));
      }
    }
  } else if (fmt == "U") {  // large_utf8 (64-bit offsets)
    const auto* offsets = static_cast<const std::int64_t*>(arr->buffers[1]);
    const auto* chars = static_cast<const char*>(arr->buffers[2]);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t idx = off + static_cast<std::int64_t>(i);
      if (!arrow_is_valid(validity, idx)) {
        out.emplace_back();
      } else {
        const std::int64_t s0 = offsets[idx];
        const std::int64_t s1 = offsets[idx + 1];
        out.emplace_back(chars + s0, static_cast<std::size_t>(s1 - s0));
      }
    }
  } else {
    throw std::invalid_argument(std::string(name) + ": unsupported Arrow string format '" + std::string(fmt) + "'");
  }
  return out;
}

void parse_arrow_pair(PyObject* pair_obj, const ArrowArray*& arr, const ArrowSchema*& sch, const char* name) {
  if (!PyTuple_Check(pair_obj) || PyTuple_GET_SIZE(pair_obj) != 2) {
    throw std::invalid_argument(std::string(name) + ": expected (array_ptr, schema_ptr) 2-tuple");
  }
  const unsigned long long ap = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair_obj, 0));
  const unsigned long long sp = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair_obj, 1));
  if (PyErr_Occurred() || ap == 0 || sp == 0) {
    throw std::invalid_argument(std::string(name) + ": invalid Arrow C pointer address");
  }
  arr = reinterpret_cast<const ArrowArray*>(static_cast<std::uintptr_t>(ap));
  sch = reinterpret_cast<const ArrowSchema*>(static_cast<std::uintptr_t>(sp));
}

std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) {
  static const auto table = []() {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

}  // namespace

PyObject* native_dataset_from_arrow(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "timestamps_pair", "symbols_pair", "fields_pairs", "trading_day_pair",
        "is_intraday", "dataset_id", "data_version",
        "base_freq", "agg_freq", "adj_mode", "pit_mode",
        "missing_policy", "warmup_bars", "algo_version", nullptr};
    PyObject *ts_pair = nullptr, *sym_pair = nullptr, *fields_dict = nullptr;
    PyObject* day_pair = Py_None;
    int is_intraday = 0;
    const char* dataset_id = "fqdb";
    const char* data_version = "v1";
    const char* base_freq = nullptr;
    const char* agg_freq = "";
    const char* adj_mode = "dynamic_forward";
    const char* pit_mode = "asof";
    const char* missing_policy = "nan_mask";
    unsigned long long warmup_bars = 0;
    const char* algo_version = "fp-native-v2";

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OpsszssssKs:native_dataset_from_arrow",
            const_cast<char**>(kwlist),
            &ts_pair, &sym_pair, &fields_dict, &day_pair, &is_intraday, &dataset_id, &data_version,
            &base_freq, &agg_freq, &adj_mode, &pit_mode, &missing_policy, &warmup_bars, &algo_version)) {
      return nullptr;
    }
    if (!PyDict_Check(fields_dict)) {
      throw std::invalid_argument("fields_pairs must be dict[str, (array_ptr, schema_ptr)]");
    }

    const ArrowArray *ts_arr = nullptr, *sym_arr = nullptr, *day_arr = nullptr;
    const ArrowSchema *ts_sch = nullptr, *sym_sch = nullptr, *day_sch = nullptr;
    parse_arrow_pair(ts_pair, ts_arr, ts_sch, "timestamps_pair");
    parse_arrow_pair(sym_pair, sym_arr, sym_sch, "symbols_pair");
    if (day_pair != Py_None) {
      parse_arrow_pair(day_pair, day_arr, day_sch, "trading_day_pair");
    }

    struct FieldPtr {
      std::string name;
      const ArrowArray* arr;
      const ArrowSchema* sch;
    };
    std::vector<FieldPtr> fptrs;
    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(fields_dict, &pos, &k, &v)) {
      const char* fname = PyUnicode_AsUTF8(k);
      if (!fname) throw std::invalid_argument("field keys must be str");
      const ArrowArray* fa = nullptr;
      const ArrowSchema* fs = nullptr;
      parse_arrow_pair(v, fa, fs, fname);
      fptrs.push_back({fname, fa, fs});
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
      auto raw_ts = read_arrow_i64(ts_arr, ts_sch, "timestamps");
      auto raw_syms = read_arrow_utf8(sym_arr, sym_sch, "symbols");
      const std::size_t M = raw_ts.size();
      if (raw_syms.size() != M) {
        throw std::invalid_argument("Arrow timestamps and symbols must have equal length");
      }
      std::vector<std::int64_t> raw_days;
      if (day_arr) {
        raw_days = read_arrow_i64(day_arr, day_sch, "trading_day_ids");
        if (raw_days.size() != M) {
          throw std::invalid_argument("Arrow trading_day_ids length mismatch");
        }
      }

      std::vector<std::pair<std::string, std::vector<double>>> raw_fields;
      raw_fields.reserve(fptrs.size());
      for (const auto& fp : fptrs) {
        auto vec = read_arrow_f64(fp.arr, fp.sch, fp.name.c_str());
        if (vec.size() != M) {
          throw std::invalid_argument("Arrow field '" + fp.name + "' length mismatch");
        }
        raw_fields.emplace_back(fp.name, std::move(vec));
      }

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
        for (std::size_t t = 0; t < T; ++t) ds->trading_day_ids[t] = ds->timestamps[t];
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

PyObject* native_dataset_attach_arrow_field(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "dataset", "field_name", "timestamps_pair", "symbols_pair", "values_pair", nullptr};
    PyObject *ds_obj = nullptr, *ts_pair = nullptr, *sym_pair = nullptr, *val_pair = nullptr;
    const char* field_name = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OsOOO:native_dataset_attach_arrow_field",
            const_cast<char**>(kwlist),
            &ds_obj, &field_name, &ts_pair, &sym_pair, &val_pair)) {
      return nullptr;
    }

    auto ds = unwrap_dataset(ds_obj);
    const ArrowArray *ts_arr = nullptr, *sym_arr = nullptr, *val_arr = nullptr;
    const ArrowSchema *ts_sch = nullptr, *sym_sch = nullptr, *val_sch = nullptr;
    parse_arrow_pair(ts_pair, ts_arr, ts_sch, "timestamps_pair");
    parse_arrow_pair(sym_pair, sym_arr, sym_sch, "symbols_pair");
    parse_arrow_pair(val_pair, val_arr, val_sch, "values_pair");

    const std::size_t T = ds->n_times;
    const std::size_t N = ds->n_symbols;

    PyThreadState* thread = PyEval_SaveThread();
    try {
      auto raw_ts = read_arrow_i64(ts_arr, ts_sch, "timestamps");
      auto raw_syms = read_arrow_utf8(sym_arr, sym_sch, "symbols");
      auto raw_vals = read_arrow_f64(val_arr, val_sch, field_name);
      const std::size_t M = raw_ts.size();
      if (raw_syms.size() != M || raw_vals.size() != M) {
        throw std::invalid_argument("Arrow lazy field attachment length mismatch");
      }

      std::unordered_map<std::int64_t, std::size_t> ts_map;
      ts_map.reserve(T * 2 + 1);
      for (std::size_t t = 0; t < T; ++t) ts_map.emplace(ds->timestamps[t], t);

      std::vector<double> col(T * N, kNaN);
      for (std::size_t r = 0; r < M; ++r) {
        auto it_t = ts_map.find(raw_ts[r]);
        if (it_t == ts_map.end()) continue;
        auto it_s = ds->symbol_to_idx.find(raw_syms[r]);
        if (it_s == ds->symbol_to_idx.end()) continue;
        col[it_t->second * N + it_s->second] = raw_vals[r];
      }
      ds->fields[field_name] = std::move(col);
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

PyObject* native_dataset_import_fpcl(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"dataset", "field_name", "frame", nullptr};
    PyObject *ds_obj = nullptr, *frame_obj = nullptr;
    const char* field_name = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OsO:native_dataset_import_fpcl",
            const_cast<char**>(kwlist), &ds_obj, &field_name, &frame_obj)) {
      return nullptr;
    }
    auto ds = unwrap_dataset(ds_obj);

    Py_buffer view{};
    if (PyObject_GetBuffer(frame_obj, &view, PyBUF_SIMPLE) != 0) {
      return nullptr;
    }
    struct BufGuard {
      Py_buffer* v;
      ~BufGuard() { PyBuffer_Release(v); }
    } bg{&view};

    if (view.len < 20) {
      throw std::invalid_argument("Truncated FPCL frame");
    }
    const auto* p = static_cast<const std::uint8_t*>(view.buf);
    if (std::memcmp(p, "FPCL", 4) != 0 || p[4] != 1 || p[5] != 1) {
      throw std::invalid_argument("Unsupported FPCL header/version/dtype (expected FPCL v1 f64)");
    }
    std::uint16_t flags = 0;
    std::uint32_t expected_crc = 0;
    std::uint64_t count = 0;
    std::memcpy(&flags, p + 6, 2);
    std::memcpy(&expected_crc, p + 8, 4);
    std::memcpy(&count, p + 12, 8);
    if (flags != 0) {
      throw std::invalid_argument("Compressed FPCL frames must be decompressed before raw C++ import");
    }
    const std::size_t payload_bytes = static_cast<std::size_t>(view.len - 20);
    if (payload_bytes != count * sizeof(double)) {
      throw std::invalid_argument("FPCL payload length mismatch");
    }
    if (count != ds->n_times * ds->n_symbols) {
      throw std::invalid_argument("FPCL element count does not match dataset T * N");
    }
    const std::uint32_t actual_crc = crc32_ieee(p + 20, payload_bytes);
    if (actual_crc != expected_crc) {
      throw std::invalid_argument("FPCL CRC32 checksum mismatch");
    }

    std::vector<double> vec(static_cast<std::size_t>(count));
    if (payload_bytes > 0) {
      std::memcpy(vec.data(), p + 20, payload_bytes);
    }
    ds->fields[field_name] = std::move(vec);
    Py_RETURN_TRUE;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

}  // namespace factorpool::native_data
