#include "sim_engine.hpp"
#include "alpha_targets.hpp"
#include "brain_temporal.hpp"
#include "market/market.hpp"
#include "parallel.hpp"
#include "python_values.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace fp;
namespace ops = factorpool::operators;
namespace mkt = factorpool::market;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr const char* kMarketCapsuleName = "factorpool.SimMarket";
constexpr const char* kSessionCapsuleName = "factorpool.SimSession";
constexpr const char* kAdjStateCapsuleName = "factorpool.SimAdjState";

// ---------------------------------------------------------------------------
// Zero-copy C-contiguous buffer views (float64, uint8/bool, int64)
// ---------------------------------------------------------------------------

struct Float2DView {
  Py_buffer view{};
  bool acquired = false;
  const double* data = nullptr;
  std::size_t rows = 0;
  std::size_t cols = 0;

  Float2DView() = default;
  explicit Float2DView(PyObject* obj, const char* name) { bind(obj, name); }
  Float2DView(const Float2DView&) = delete;
  Float2DView& operator=(const Float2DView&) = delete;
  Float2DView(Float2DView&& other) noexcept
      : view(other.view), acquired(other.acquired), data(other.data), rows(other.rows), cols(other.cols) {
    other.acquired = false;
    other.data = nullptr;
  }
  ~Float2DView() {
    if (acquired) PyBuffer_Release(&view);
  }

  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 2 || !view.shape || view.shape[0] < 0 || view.shape[1] < 0 ||
        view.itemsize != sizeof(double) || (fmt != "d" && fmt != "=d" && fmt != "@d") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 2D float64 array");
    }
    rows = static_cast<std::size_t>(view.shape[0]);
    cols = static_cast<std::size_t>(view.shape[1]);
    data = static_cast<const double*>(view.buf);
  }
  const double* row(std::size_t t) const { return data + t * cols; }
};

struct Float1DView {
  Py_buffer view{};
  bool acquired = false;
  const double* data = nullptr;
  std::size_t size = 0;

  Float1DView() = default;
  explicit Float1DView(PyObject* obj, const char* name) { bind(obj, name); }
  ~Float1DView() {
    if (acquired) PyBuffer_Release(&view);
  }
  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 1 || !view.shape || view.shape[0] < 0 ||
        view.itemsize != sizeof(double) || (fmt != "d" && fmt != "=d" && fmt != "@d") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 1D float64 array");
    }
    size = static_cast<std::size_t>(view.shape[0]);
    data = static_cast<const double*>(view.buf);
  }
};

struct Mask2DView {
  Py_buffer view{};
  bool acquired = false;
  const std::uint8_t* data = nullptr;
  std::size_t rows = 0;
  std::size_t cols = 0;

  Mask2DView() = default;
  explicit Mask2DView(PyObject* obj, const char* name) { bind(obj, name); }
  Mask2DView(const Mask2DView&) = delete;
  Mask2DView& operator=(const Mask2DView&) = delete;
  Mask2DView(Mask2DView&& other) noexcept
      : view(other.view), acquired(other.acquired), data(other.data), rows(other.rows), cols(other.cols) {
    other.acquired = false;
    other.data = nullptr;
  }
  ~Mask2DView() {
    if (acquired) PyBuffer_Release(&view);
  }
  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 2 || !view.shape || view.shape[0] < 0 || view.shape[1] < 0 ||
        view.itemsize != 1 || (fmt != "?" && fmt != "B" && fmt != "b") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 2D bool/uint8 array");
    }
    rows = static_cast<std::size_t>(view.shape[0]);
    cols = static_cast<std::size_t>(view.shape[1]);
    data = static_cast<const std::uint8_t*>(view.buf);
  }
  const std::uint8_t* row(std::size_t t) const { return data + t * cols; }
};

struct Mask1DView {
  Py_buffer view{};
  bool acquired = false;
  const std::uint8_t* data = nullptr;
  std::size_t size = 0;

  Mask1DView() = default;
  explicit Mask1DView(PyObject* obj, const char* name) { bind(obj, name); }
  Mask1DView(const Mask1DView&) = delete;
  Mask1DView& operator=(const Mask1DView&) = delete;
  Mask1DView(Mask1DView&& other) noexcept
      : view(other.view), acquired(other.acquired), data(other.data), size(other.size) {
    other.acquired = false;
    other.data = nullptr;
  }
  ~Mask1DView() {
    if (acquired) PyBuffer_Release(&view);
  }
  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 1 || !view.shape || view.shape[0] < 0 ||
        view.itemsize != 1 || (fmt != "?" && fmt != "B" && fmt != "b") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 1D bool/uint8 array");
    }
    size = static_cast<std::size_t>(view.shape[0]);
    data = static_cast<const std::uint8_t*>(view.buf);
  }
};

struct Int64_1DView {
  Py_buffer view{};
  bool acquired = false;
  const std::int64_t* data = nullptr;
  std::size_t size = 0;

  Int64_1DView() = default;
  explicit Int64_1DView(PyObject* obj, const char* name) { bind(obj, name); }
  Int64_1DView(const Int64_1DView&) = delete;
  Int64_1DView& operator=(const Int64_1DView&) = delete;
  Int64_1DView(Int64_1DView&& other) noexcept
      : view(other.view), acquired(other.acquired), data(other.data), size(other.size) {
    other.acquired = false;
    other.data = nullptr;
  }
  ~Int64_1DView() {
    if (acquired) PyBuffer_Release(&view);
  }
  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 1 || !view.shape || view.shape[0] < 0 ||
        view.itemsize != sizeof(std::int64_t) ||
        (fmt != "q" && fmt != "l" && fmt != "=q" && fmt != "@q" && fmt != "=l" && fmt != "@l") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 1D int64 array");
    }
    size = static_cast<std::size_t>(view.shape[0]);
    data = static_cast<const std::int64_t*>(view.buf);
  }
};

struct Int64_2DView {
  Py_buffer view{};
  bool acquired = false;
  const std::int64_t* data = nullptr;
  std::size_t rows = 0;
  std::size_t cols = 0;

  Int64_2DView() = default;
  explicit Int64_2DView(PyObject* obj, const char* name) { bind(obj, name); }
  ~Int64_2DView() {
    if (acquired) PyBuffer_Release(&view);
  }
  void bind(PyObject* obj, const char* name) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_FULL_RO) < 0)
      throw std::invalid_argument(std::string(name) + ": expected buffer");
    acquired = true;
    const std::string_view fmt = view.format ? view.format : "";
    if (view.ndim != 2 || !view.shape || view.shape[0] < 0 || view.shape[1] < 0 ||
        view.itemsize != sizeof(std::int64_t) ||
        (fmt != "q" && fmt != "l" && fmt != "=q" && fmt != "@q" && fmt != "=l" && fmt != "@l") ||
        !PyBuffer_IsContiguous(&view, 'C')) {
      throw std::invalid_argument(std::string(name) + ": expected C-contiguous 2D int64 array");
    }
    rows = static_cast<std::size_t>(view.shape[0]);
    cols = static_cast<std::size_t>(view.shape[1]);
    data = static_cast<const std::int64_t*>(view.buf);
  }
};

PyObject* make_1d_array_fallback(PyObject* bytes_obj, const char* np_dtype, const char* py_typecode) {
  Owned numpy{PyImport_ImportModule("numpy")};
  if (numpy.p) {
    Owned arr{PyObject_CallMethod(numpy.p, "frombuffer", "Os", bytes_obj, np_dtype)};
    if (!arr.p) throw std::runtime_error("Unable to construct 1D numpy array");
    return PyObject_CallMethod(arr.p, "copy", nullptr);
  }
  PyErr_Clear();
  Owned array_mod{PyImport_ImportModule("array")};
  if (!array_mod.p) throw std::runtime_error("Unable to import stdlib array");
  return PyObject_CallMethod(array_mod.p, "array", "sO", py_typecode, bytes_obj);
}

PyObject* make_numpy_1d_float64(const std::vector<double>& vec) {
  Owned bytes{PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(vec.data()),
      static_cast<Py_ssize_t>(vec.size() * sizeof(double)))};
  if (!bytes.p) throw std::bad_alloc();
  return make_1d_array_fallback(bytes.p, "float64", "d");
}

PyObject* make_numpy_1d_int64(const std::vector<std::int64_t>& vec) {
  Owned bytes{PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(vec.data()),
      static_cast<Py_ssize_t>(vec.size() * sizeof(std::int64_t)))};
  if (!bytes.p) throw std::bad_alloc();
  return make_1d_array_fallback(bytes.p, "int64", "q");
}

PyObject* make_numpy_1d_uint8(const std::vector<std::uint8_t>& vec) {
  Owned bytes{PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(vec.data()),
      static_cast<Py_ssize_t>(vec.size()))};
  if (!bytes.p) throw std::bad_alloc();
  return make_1d_array_fallback(bytes.p, "uint8", "B");
}

PyObject* make_numpy_2d_typed(PyObject* bytes_obj, std::size_t rows, std::size_t cols, const char* dtype) {
  Owned numpy{PyImport_ImportModule("numpy")};
  if (!numpy.p) throw std::runtime_error("NumPy is required");
  Owned flat{PyObject_CallMethod(numpy.p, "frombuffer", "Os", bytes_obj, dtype)};
  if (!flat.p) throw std::runtime_error("Unable to construct 2D array");
  Owned reshaped{PyObject_CallMethod(flat.p, "reshape", "nn",
                                     static_cast<Py_ssize_t>(rows),
                                     static_cast<Py_ssize_t>(cols))};
  if (!reshaped.p) throw std::runtime_error("Unable to reshape 2D array");
  return PyObject_CallMethod(reshaped.p, "copy", nullptr);
}

// ---------------------------------------------------------------------------
// Shared Prepared Market (ZERO-COPY read-only buffer views!)
// ---------------------------------------------------------------------------

struct SimMarket {
  std::size_t n_times = 0;
  std::size_t n_symbols = 0;
  Float2DView returns_view;
  Mask2DView valid_mask_view;
  Int64_1DView day_ids_view;

  const double* returns_data() const { return returns_view.data; }
  const std::uint8_t* valid_mask_data() const { return valid_mask_view.data; }
  const std::int64_t* day_ids_data() const { return day_ids_view.data; }
};

void destroy_market_capsule(PyObject* cap) {
  delete static_cast<SimMarket*>(PyCapsule_GetPointer(cap, kMarketCapsuleName));
}

const SimMarket& unwrap_market(PyObject* obj) {
  auto* ptr = static_cast<SimMarket*>(PyCapsule_GetPointer(obj, kMarketCapsuleName));
  if (!ptr) throw std::invalid_argument("Expected a prepared SimMarket handle from sim_prepare_market");
  return *ptr;
}

void destroy_adj_state_capsule(PyObject* cap) {
  delete static_cast<mkt::AdjustmentState*>(PyCapsule_GetPointer(cap, kAdjStateCapsuleName));
}

// ---------------------------------------------------------------------------
// Simulation Config & Pure C++ Helpers
// ---------------------------------------------------------------------------

struct SimConfig {
  int delay = 0;
  int decay = 0;
  bool market_neutral = true;
  double truncation = 0.0;
  bool pasteurize = true;
  int annual_days = 252;
  int min_ic_pairs = 3;
  int groups = 0;
  bool compute_ic = true;
  bool save_bar_details = false;
  std::vector<int> horizons{1};
};

SimConfig parse_config(PyObject* cfg_obj) {
  SimConfig cfg;
  if (!cfg_obj || cfg_obj == Py_None) return cfg;
  if (!PyDict_Check(cfg_obj)) throw std::invalid_argument("config must be a dict");

  auto get_int = [&](const char* key, int def) -> int {
    PyObject* v = PyDict_GetItemString(cfg_obj, key);
    if (!v || v == Py_None) return def;
    if (PyBool_Check(v) || !PyLong_Check(v))
      throw std::invalid_argument(std::string(key) + " must be an integer");
    long val = PyLong_AsLong(v);
    if (PyErr_Occurred()) throw std::invalid_argument(std::string(key) + " out of range");
    return static_cast<int>(val);
  };
  auto get_double = [&](const char* key, double def) -> double {
    PyObject* v = PyDict_GetItemString(cfg_obj, key);
    if (!v || v == Py_None) return def;
    double val = PyFloat_AsDouble(v);
    if (PyErr_Occurred()) throw std::invalid_argument(std::string(key) + " must be numeric");
    return val;
  };
  auto get_bool = [&](const char* key, bool def) -> bool {
    PyObject* v = PyDict_GetItemString(cfg_obj, key);
    if (!v || v == Py_None) return def;
    int truth = PyObject_IsTrue(v);
    if (truth < 0) throw std::invalid_argument(std::string(key) + " must be boolean");
    return truth != 0;
  };
  auto get_str = [&](const char* key, const char* def) -> std::string {
    PyObject* v = PyDict_GetItemString(cfg_obj, key);
    if (!v || v == Py_None) return def;
    const char* s = PyUnicode_AsUTF8(v);
    if (!s) throw std::invalid_argument(std::string(key) + " must be a string");
    return std::string(s);
  };

  cfg.delay = get_int("delay", 0);
  if (cfg.delay < 0 || cfg.delay > 512)
    throw std::invalid_argument("delay must be an integer in 0..512");

  cfg.decay = get_int("decay", 0);
  if (cfg.decay < 0 || cfg.decay > 512)
    throw std::invalid_argument("decay must be a non-negative integer in 0..512");

  if (PyDict_GetItemString(cfg_obj, "neutralization")) {
    std::string neut = get_str("neutralization", "MARKET");
    if (neut == "MARKET") cfg.market_neutral = true;
    else if (neut == "NONE") cfg.market_neutral = false;
    else throw std::invalid_argument("Unsupported neutralization: " + neut);
  } else if (PyDict_GetItemString(cfg_obj, "market_neutral")) {
    cfg.market_neutral = get_bool("market_neutral", true);
  }

  cfg.truncation = get_double("truncation", 0.0);
  if (!std::isfinite(cfg.truncation) || cfg.truncation < 0.0 || cfg.truncation > 1.0)
    throw std::invalid_argument("truncation must be in [0, 1]");

  if (PyDict_GetItemString(cfg_obj, "pasteurization")) {
    std::string past = get_str("pasteurization", "ON");
    if (past == "ON") cfg.pasteurize = true;
    else if (past == "OFF") cfg.pasteurize = false;
    else throw std::invalid_argument("Unsupported pasteurization: " + past);
  } else if (PyDict_GetItemString(cfg_obj, "pasteurize")) {
    cfg.pasteurize = get_bool("pasteurize", true);
  }

  cfg.annual_days = get_int("annual_days", 252);
  if (cfg.annual_days < 1 || cfg.annual_days > 366)
    throw std::invalid_argument("annual_days must be in 1..366");

  cfg.min_ic_pairs = get_int("min_ic_pairs", 3);
  if (cfg.min_ic_pairs < 2)
    throw std::invalid_argument("min_ic_pairs must be >= 2");

  cfg.groups = get_int("groups", 0);
  if (cfg.groups != 0 && (cfg.groups < 2 || cfg.groups > 20))
    throw std::invalid_argument("groups must be 0 or in 2..20");

  cfg.compute_ic = get_bool("compute_ic", true);
  cfg.save_bar_details = get_bool("save_bar_details", false);

  PyObject* h_obj = PyDict_GetItemString(cfg_obj, "horizons");
  if (h_obj && h_obj != Py_None) {
    Owned seq{PySequence_Fast(h_obj, "horizons must be a sequence of positive integers")};
    if (!seq.p) throw std::invalid_argument("horizons must be a sequence of positive integers");
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    std::vector<int> hs;
    hs.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* item = PySequence_Fast_GET_ITEM(seq.p, i);
      if (PyBool_Check(item) || !PyLong_Check(item))
        throw std::invalid_argument("horizon must be a positive integer");
      long hv = PyLong_AsLong(item);
      if (PyErr_Occurred() || hv < 1 || hv > 512)
        throw std::invalid_argument("horizon must be in 1..512");
      hs.push_back(static_cast<int>(hv));
    }
    if (!hs.empty()) {
      std::sort(hs.begin(), hs.end());
      hs.erase(std::unique(hs.begin(), hs.end()), hs.end());
      cfg.horizons = std::move(hs);
    }
  }
  return cfg;
}

// Cache-friendly Pearson and Spearman Rank IC (tie-averaged ranks) in pure C++
struct IcPair {
  double pearson = kNaN;
  double spearman = kNaN;
};

using ValIdx = std::pair<double, std::uint32_t>;

void compute_ranks_fast(const std::vector<double>& vals, std::vector<ValIdx>& pairs, std::vector<double>& ranks) {
  const std::size_t n = vals.size();
  pairs.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    pairs[i] = {vals[i], static_cast<std::uint32_t>(i)};
  }
  std::sort(pairs.begin(), pairs.end(), [](const ValIdx& a, const ValIdx& b) { return a.first < b.first; });
  ranks.resize(n);
  std::size_t i = 0;
  while (i < n) {
    std::size_t j = i + 1;
    const double v = pairs[i].first;
    while (j < n && pairs[j].first == v) ++j;
    const double avg_rank = 0.5 * static_cast<double>(i + j - 1);
    for (std::size_t k = i; k < j; ++k) ranks[pairs[k].second] = avg_rank;
    i = j;
  }
}

double pearson_corr(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = a.size();
  if (n < 2) return kNaN;
  const double* __restrict__ pa = a.data();
  const double* __restrict__ pb = b.data();
  double sx = 0.0, sy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sx += pa[i];
    sy += pb[i];
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  const double mx = sx * inv_n;
  const double my = sy * inv_n;
  double xx = 0.0, yy = 0.0, xy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = pa[i] - mx;
    const double dy = pb[i] - my;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  if (xx <= 0.0 || yy <= 0.0) return kNaN;
  return std::clamp(xy / std::sqrt(xx * yy), -1.0, 1.0);
}

IcPair compute_ic_pair(const double* f, const double* r, std::size_t n_symbols, int min_pairs,
                       std::vector<double>& xv, std::vector<double>& yv,
                       std::vector<ValIdx>& pairs, std::vector<double>& rx, std::vector<double>& ry) {
  xv.clear();
  yv.clear();
  for (std::size_t n = 0; n < n_symbols; ++n) {
    if (std::isfinite(f[n]) && std::isfinite(r[n])) {
      xv.push_back(f[n]);
      yv.push_back(r[n]);
    }
  }
  IcPair out;
  if (static_cast<int>(xv.size()) < min_pairs) return out;
  out.pearson = pearson_corr(xv, yv);
  compute_ranks_fast(xv, pairs, rx);
  compute_ranks_fast(yv, pairs, ry);
  out.spearman = pearson_corr(rx, ry);
  return out;
}

// ---------------------------------------------------------------------------
// Portfolio Book State (NAV-normalized drifted weights & formal missing-return)
// ---------------------------------------------------------------------------

struct BookState {
  std::vector<double> target_w;
  std::vector<double> growth;
  std::vector<std::size_t> active_indices;
  bool has_book = false;
  bool book_valid = true;
  double prev_wealth = 1.0;
  std::size_t long_count = 0;
  std::size_t short_count = 0;
  double gross = 0.0;
  double net = 0.0;
  double unallocated_gross = 1.0;

  // Daily aggregator (supports streaming across mid-day chunk splits)
  bool has_current_day = false;
  std::int64_t current_day_id = 0;
  long double day_factor = 1.0L;
  bool day_valid = true;
  bool day_has_obs = false;
  long double day_turnover = 0.0L;
  double day_long_sum = 0.0;
  double day_short_sum = 0.0;
  double day_gross_sum = 0.0;
  double day_net_sum = 0.0;
  double day_unalloc_sum = 0.0;
  std::size_t day_bars = 0;

  // Compact O(D) daily outputs
  std::vector<std::int64_t> daily_day_ids;
  std::vector<double> daily_returns;
  std::vector<double> daily_turnovers;
  std::vector<double> daily_long_counts;
  std::vector<double> daily_short_counts;
  std::vector<double> daily_gross_exposures;
  std::vector<double> daily_net_exposures;
  std::vector<double> daily_unallocated_gross;

  // Optional bar-level outputs
  std::vector<double> bar_returns;
  std::vector<double> bar_turnovers;

  explicit BookState(std::size_t n_symbols = 0)
      : target_w(n_symbols, 0.0), growth(n_symbols, 1.0) {}

  void flush_day() {
    if (!has_current_day || !day_has_obs) return;
    daily_day_ids.push_back(current_day_id);
    daily_returns.push_back(day_valid ? static_cast<double>(day_factor - 1.0L) : kNaN);
    daily_turnovers.push_back(static_cast<double>(day_turnover));
    const double denom = day_bars > 0 ? static_cast<double>(day_bars) : 1.0;
    daily_long_counts.push_back(day_long_sum / denom);
    daily_short_counts.push_back(day_short_sum / denom);
    daily_gross_exposures.push_back(day_gross_sum / denom);
    daily_net_exposures.push_back(day_net_sum / denom);
    daily_unallocated_gross.push_back(day_unalloc_sum / denom);
    day_factor = 1.0L;
    day_valid = true;
    day_has_obs = false;
    day_turnover = 0.0L;
    day_long_sum = day_short_sum = day_gross_sum = day_net_sum = day_unalloc_sum = 0.0;
    day_bars = 0;
  }

  void ensure_day(std::int64_t day_id) {
    if (!has_current_day) {
      has_current_day = true;
      current_day_id = day_id;
    } else if (day_id != current_day_id) {
      flush_day();
      current_day_id = day_id;
    }
  }

  // Phase 1: mark-to-market existing book on R[t]
  // Formal missing-return rule: confirmed suspensions/no-trade have finite r==0.0 from
  // volume-zero-v1; non-finite r on an active nonzero holding invalidates the bar (never
  // silently filled with 0.0).
  // Updates drifted exposures normalized by current NAV (wealth).
  double valuate_bar(const double* r_row, std::int64_t day_id, bool record_bar) {
    ensure_day(day_id);
    double bar_ret = 0.0;
    if (!has_book) {
      bar_ret = 0.0;
    } else if (!book_valid) {
      bar_ret = kNaN;
    } else if (active_indices.empty()) {
      bar_ret = 0.0;
    } else {
      long double delta = 0.0L;
      bool valid = true;
      for (std::size_t n : active_indices) {
        const double r = r_row[n];
        if (!std::isfinite(growth[n]) || !std::isfinite(r) || r < -1.0) {
          valid = false;
          growth[n] = kNaN;
        } else {
          growth[n] *= (1.0 + r);
          delta += static_cast<long double>(target_w[n]) * (static_cast<long double>(growth[n]) - 1.0L);
        }
      }
      const double wealth = valid ? static_cast<double>(1.0L + delta) : kNaN;
      if (!valid || !std::isfinite(wealth) || prev_wealth <= 0.0 || wealth < 0.0) {
        book_valid = false;
        bar_ret = kNaN;
      } else {
        bar_ret = wealth / prev_wealth - 1.0;
        prev_wealth = wealth;
        // Update actual NAV-normalized drifted gross/net exposures
        if (wealth > 0.0) {
          long double d_gross = 0.0L;
          long double d_net = 0.0L;
          const long double inv_w = 1.0L / static_cast<long double>(wealth);
          for (std::size_t n : active_indices) {
            const long double actual_w = static_cast<long double>(target_w[n]) * static_cast<long double>(growth[n]) * inv_w;
            d_gross += std::abs(actual_w);
            d_net += actual_w;
          }
          gross = static_cast<double>(d_gross);
          net = static_cast<double>(d_net);
          unallocated_gross = std::max(0.0, 1.0 - gross);
        }
      }
    }

    day_has_obs = true;
    if (!std::isfinite(bar_ret) || 1.0 + bar_ret < 0.0) {
      day_valid = false;
    } else if (day_valid) {
      day_factor *= (1.0L + static_cast<long double>(bar_ret));
    }
    day_long_sum += static_cast<double>(long_count);
    day_short_sum += static_cast<double>(short_count);
    day_gross_sum += std::isfinite(gross) ? gross : 0.0;
    day_net_sum += std::isfinite(net) ? net : 0.0;
    day_unalloc_sum += std::isfinite(unallocated_gross) ? unallocated_gross : 0.0;
    ++day_bars;

    if (record_bar) bar_returns.push_back(bar_ret);
    return bar_ret;
  }

  // Phase 2: rebalance at bar t close using NAV-normalized actual drifted weights:
  // actual_w[n] = (target_w[n] * growth[n]) / prev_wealth
  double rebalance(const std::vector<double>& new_w, bool usable,
                   std::size_t new_long, std::size_t new_short,
                   double new_gross, double new_net, double new_unalloc,
                   std::int64_t day_id, bool record_bar) {
    ensure_day(day_id);
    double turnover = 0.0;
    if (!usable) {
      book_valid = false;
      has_book = true;
      turnover = kNaN;
    } else {
      long double traded = 0.0L;
      const std::size_t n_symbols = target_w.size();
      if (has_book && book_valid && prev_wealth > 0.0) {
        const long double inv_w = 1.0L / static_cast<long double>(prev_wealth);
        for (std::size_t n = 0; n < n_symbols; ++n) {
          const long double drifted = (target_w[n] != 0.0)
              ? (static_cast<long double>(target_w[n]) * static_cast<long double>(growth[n]) * inv_w)
              : 0.0L;
          traded += std::abs(static_cast<long double>(new_w[n]) - drifted);
        }
      } else {
        for (std::size_t n = 0; n < n_symbols; ++n) {
          traded += std::abs(static_cast<long double>(new_w[n]));
        }
      }
      turnover = static_cast<double>(traded);
      target_w = new_w;
      std::fill(growth.begin(), growth.end(), 1.0);
      active_indices.clear();
      for (std::size_t n = 0; n < n_symbols; ++n) {
        if (target_w[n] != 0.0) active_indices.push_back(n);
      }
      has_book = true;
      book_valid = true;
      prev_wealth = 1.0;
      long_count = new_long;
      short_count = new_short;
      gross = new_gross;
      net = new_net;
      unallocated_gross = new_unalloc;
    }
    if (std::isfinite(turnover)) day_turnover += static_cast<long double>(turnover);
    if (record_bar) bar_turnovers.push_back(turnover);
    return turnover;
  }

  void record_no_trade_bar(bool record_bar) {
    if (record_bar) bar_turnovers.push_back(0.0);
  }
};

// Compound NAV summary stats in pure C++
struct NavMetrics {
  std::size_t trading_days = 0;
  std::size_t valid_days = 0;
  double annual_return = kNaN;
  double cagr = kNaN;
  double annual_volatility = kNaN;
  double sharpe = kNaN;
  double max_drawdown = kNaN;
  double avg_turnover = kNaN;
  double fitness = kNaN;
  double margin = kNaN;
  double win_rate = kNaN;
  double payoff_ratio = kNaN;
  double avg_long_count = kNaN;
  double avg_short_count = kNaN;
  double avg_gross_exposure = kNaN;
  double avg_net_exposure = kNaN;
  double avg_unallocated_gross = kNaN;
  std::vector<double> nav;
  std::vector<double> drawdown;
};

NavMetrics compute_nav_metrics(const BookState& book, int annual_days) {
  NavMetrics m;
  const std::size_t d_count = book.daily_returns.size();
  m.trading_days = d_count;
  m.nav.resize(d_count, kNaN);
  m.drawdown.resize(d_count, kNaN);
  if (d_count == 0) return m;

  long double mean = 0.0L, total_ret = 0.0L, total_turn = 0.0L;
  std::size_t n_valid = 0, n_turn = 0, nw = 0, nl = 0;
  long double wins = 0.0L, losses = 0.0L;
  for (std::size_t i = 0; i < d_count; ++i) {
    const double r = book.daily_returns[i];
    if (std::isfinite(r)) {
      ++n_valid;
      mean += (static_cast<long double>(r) - mean) / static_cast<long double>(n_valid);
      total_ret += static_cast<long double>(r);
      if (r > 0.0) { wins += r; ++nw; }
      else if (r < 0.0) { losses -= r; ++nl; }
    }
    if (std::isfinite(book.daily_turnovers[i])) {
      total_turn += static_cast<long double>(book.daily_turnovers[i]);
      ++n_turn;
    }
  }
  m.valid_days = n_valid;

  long double m2 = 0.0L;
  for (double r : book.daily_returns) {
    if (std::isfinite(r)) {
      const long double diff = static_cast<long double>(r) - mean;
      m2 += diff * diff;
    }
  }

  long double wealth = 1.0L, peak = 1.0L;
  bool broken = false;
  double max_dd_mag = 0.0;
  for (std::size_t i = 0; i < d_count; ++i) {
    const double r = book.daily_returns[i];
    if (!std::isfinite(r) || 1.0 + r < 0.0) broken = true;
    if (!broken) {
      wealth *= (1.0L + static_cast<long double>(r));
      peak = std::max(peak, wealth);
      const double dd = static_cast<double>(wealth / peak - 1.0L);
      max_dd_mag = std::max(max_dd_mag, -dd);
      m.nav[i] = static_cast<double>(wealth);
      m.drawdown[i] = dd;
    }
  }

  const double ann = static_cast<double>(annual_days);
  const double sd = (n_valid > 1) ? std::sqrt(static_cast<double>(m2 / static_cast<long double>(n_valid - 1))) : kNaN;
  if (n_valid > 0) {
    m.annual_return = static_cast<double>(mean) * ann;
    m.win_rate = static_cast<double>(nw) / static_cast<double>(n_valid);
  }
  if (std::isfinite(sd)) {
    m.annual_volatility = sd * std::sqrt(ann);
    if (m.annual_volatility > 0.0) m.sharpe = m.annual_return / m.annual_volatility;
  }
  if (!broken && n_valid > 0 && wealth > 0.0L) {
    m.cagr = std::expm1(static_cast<double>(std::log(wealth) * static_cast<long double>(ann) / static_cast<long double>(n_valid)));
    m.max_drawdown = max_dd_mag;
  }
  if (n_turn > 0) {
    m.avg_turnover = static_cast<double>(total_turn / static_cast<long double>(n_turn));
  }
  if (std::isfinite(m.sharpe) && std::isfinite(m.annual_return) && std::isfinite(m.avg_turnover)) {
    m.fitness = m.sharpe * std::sqrt(std::abs(m.annual_return) / std::max(m.avg_turnover, 0.125));
  }
  if (total_turn > 0.0L && n_valid > 0) {
    m.margin = static_cast<double>(total_ret / total_turn);
  }
  if (nw > 0 && nl > 0 && losses > 0.0L) {
    m.payoff_ratio = static_cast<double>((wins / static_cast<long double>(nw)) / (losses / static_cast<long double>(nl)));
  }

  auto avg_vec = [](const std::vector<double>& v) -> double {
    if (v.empty()) return kNaN;
    long double s = 0.0L;
    for (double x : v) s += x;
    return static_cast<double>(s / static_cast<long double>(v.size()));
  };
  m.avg_long_count = avg_vec(book.daily_long_counts);
  m.avg_short_count = avg_vec(book.daily_short_counts);
  m.avg_gross_exposure = avg_vec(book.daily_gross_exposures);
  m.avg_net_exposure = avg_vec(book.daily_net_exposures);
  m.avg_unallocated_gross = avg_vec(book.daily_unallocated_gross);
  return m;
}

struct SeriesSummary {
  std::size_t n = 0;
  double mean = kNaN;
  double sd = kNaN;
  double ir = kNaN;
};

SeriesSummary summarize_series(const std::vector<double>& vals) {
  SeriesSummary s;
  long double mean = 0.0L;
  for (double x : vals) {
    if (std::isfinite(x)) {
      ++s.n;
      mean += (static_cast<long double>(x) - mean) / static_cast<long double>(s.n);
    }
  }
  if (s.n == 0) return s;
  s.mean = static_cast<double>(mean);
  if (s.n > 1) {
    long double m2 = 0.0L;
    for (double x : vals) {
      if (std::isfinite(x)) {
        const long double d = static_cast<long double>(x) - mean;
        m2 += d * d;
      }
    }
    s.sd = std::sqrt(static_cast<double>(m2 / static_cast<long double>(s.n - 1)));
    if (s.sd > 0.0) s.ir = s.mean / s.sd;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Unified Streaming & One-Shot Backtest Session (SimSession)
// ---------------------------------------------------------------------------

struct PendingSignal {
  std::size_t target_bar = 0;
  std::vector<double> decayed_factor;
  std::vector<double> raw_factor; // only populated when groups > 0
};

// Streaming multi-horizon forward IC tracker: O(max_horizon * N) bounded memory
struct PendingMultiIc {
  std::size_t start_return_bar = 0; // first bar whose return is compounded (t_pub + delay + 1)
  std::size_t next_h_idx = 0;       // index into cfg.horizons
  std::size_t steps_done = 0;
  std::vector<double> raw_factor;
  std::vector<double> cum_growth;   // initialized to 1.0; NaN if any bar missing
};

struct SimSession {
  SimConfig cfg;
  std::size_t n_symbols = 0;
  std::size_t global_bar = 0;
  std::size_t publication_count = 0;
  std::size_t rebalance_count = 0;
  std::int64_t decay_step_time = 0;

  // O(1) incremental linear decay matching BrainTemporal("ts_decay_linear", d, dense=false)
  struct FastSimDecay {
    std::size_t period = 0;
    std::size_t n_syms = 0;
    std::size_t head = 0;
    std::size_t filled = 0;
    std::uint64_t step = 0;
    std::vector<double> ring;
    std::vector<double> sum;
    std::vector<double> w_sum;
    std::vector<std::size_t> inf_cnt;

    void init(std::size_t d, std::size_t n) {
      period = d;
      n_syms = n;
      head = 0;
      filled = 0;
      step = 0;
      ring.assign(d * n, kNaN);
      sum.assign(n, 0.0);
      w_sum.assign(n, 0.0);
      inf_cnt.assign(n, 0U);
    }

    void update(const double* f_row, const std::uint8_t* v_row, bool pasteurize, double* out) {
      const bool evicting = (filled == period);
      double* __restrict__ wrow = ring.data() + head * n_syms;
      double* __restrict__ s_arr = sum.data();
      double* __restrict__ ws_arr = w_sum.data();
      std::size_t* __restrict__ inf_arr = inf_cnt.data();
      const double w_cap = static_cast<double>(period);
      const double inv_den = 2.0 / (w_cap * (w_cap + 1.0));
      const bool refresh = (step > 0 && (step % 256ULL) == 0 && evicting);

      for (std::size_t n = 0; n < n_syms; ++n) {
        double old_v = kNaN;
        if (evicting) {
          old_v = wrow[n];
          if (std::isinf(old_v)) --inf_arr[n];
        }
        const double raw = (!pasteurize || v_row[n] != 0) ? f_row[n] : kNaN;
        wrow[n] = raw;
        if (std::isinf(raw)) ++inf_arr[n];

        const double prev_s = s_arr[n];
        const double eff_old = (evicting && std::isfinite(old_v)) ? old_v : 0.0;
        const double eff_new = std::isfinite(raw) ? raw : 0.0;
        if (!evicting) {
          ws_arr[n] += static_cast<double>(filled + 1) * eff_new;
          s_arr[n] = prev_s + eff_new;
        } else {
          ws_arr[n] = ws_arr[n] - prev_s + w_cap * eff_new;
          s_arr[n] = prev_s - eff_old + eff_new;
        }
      }
      head = (head + 1 == period) ? 0 : (head + 1);
      if (filled < period) ++filled;
      ++step;

      if (refresh) {
        for (std::size_t n = 0; n < n_syms; ++n) {
          double s = 0.0, ws = 0.0;
          std::size_t infc = 0;
          for (std::size_t age = 0; age < period; ++age) {
            const std::size_t slot = (head + age) % period;
            const double v = ring[slot * n_syms + n];
            if (std::isfinite(v)) {
              s += v;
              ws += static_cast<double>(age + 1) * v;
            } else if (std::isinf(v)) {
              ++infc;
            }
          }
          s_arr[n] = s;
          ws_arr[n] = ws;
          inf_arr[n] = infc;
        }
      }
      if (filled < period) {
        for (std::size_t n = 0; n < n_syms; ++n) out[n] = kNaN;
        return;
      }
      for (std::size_t n = 0; n < n_syms; ++n) {
        out[n] = (inf_arr[n] == 0) ? (ws_arr[n] * inv_den) : kNaN;
      }
    }
  };
  bool use_decay = false;
  FastSimDecay fast_decay;
  std::vector<double> scratch_decayed;
  std::vector<std::uint8_t> ones_mask;

  std::deque<PendingSignal> signal_queue;
  std::deque<PendingMultiIc> ic_queue;

  BookState alpha_book;
  std::vector<std::string> group_names;
  std::vector<BookState> group_books;

  // Per-horizon IC / RankIC series (index matches cfg.horizons)
  std::vector<std::vector<double>> horizon_ic_series;
  std::vector<std::vector<double>> horizon_rank_ic_series;

  // Scratch buffers to avoid per-bar allocations
  std::vector<double> scratch_weights;
  std::vector<std::size_t> scratch_sel;
  std::vector<long double> scratch_vals;
  std::vector<double> scratch_xv, scratch_yv, scratch_rx, scratch_ry;
  std::vector<double> scratch_fwd_ret;
  std::vector<ValIdx> scratch_pairs;
  std::vector<std::vector<double>> scratch_bt_args;
  std::vector<std::vector<std::uint8_t>> scratch_bt_ready;

  SimSession(std::size_t n_syms, SimConfig config)
      : cfg(std::move(config)),
        n_symbols(n_syms),
        ones_mask(n_syms, 1),
        alpha_book(n_syms),
        horizon_ic_series(cfg.horizons.size()),
        horizon_rank_ic_series(cfg.horizons.size()),
        scratch_weights(n_syms, 0.0),
        scratch_fwd_ret(n_syms, kNaN),
        scratch_bt_args(1, std::vector<double>(n_syms, kNaN)),
        scratch_bt_ready(1, std::vector<std::uint8_t>(n_syms, 1)) {
    if (cfg.decay >= 2) {
      use_decay = true;
      fast_decay.init(static_cast<std::size_t>(cfg.decay), n_symbols);
      scratch_decayed.assign(n_symbols, kNaN);
    }
    if (cfg.groups >= 2) {
      for (int g = 0; g < cfg.groups; ++g) {
        group_names.push_back("long_G" + std::to_string(g + 1));
        group_books.emplace_back(n_symbols);
      }
      group_names.push_back("high_low");
      group_books.emplace_back(n_symbols);
    }
  }

  void step_chunk(const double* returns, const std::uint8_t* valid_mask, const std::int64_t* day_ids,
                  const double* factors, const std::uint8_t* pub_mask, const std::uint8_t* sig_mask,
                  std::size_t n_times) {
    const std::size_t n_horizons = cfg.horizons.size();
    const bool single_h1 = (n_horizons == 1 && cfg.horizons[0] == 1);

    for (std::size_t t = 0; t < n_times; ++t) {
      const double* r_row = returns + t * n_symbols;
      const std::uint8_t* v_row = valid_mask + t * n_symbols;
      const double* f_row = factors + t * n_symbols;
      const std::int64_t day_id = day_ids[t];
      const bool in_signal_range = (sig_mask[t] != 0);

      // Phase 1: Valuate existing holdings on R[t] (earned from t-1 close to t close)
      if (in_signal_range && alpha_book.has_book) {
        alpha_book.valuate_bar(r_row, day_id, cfg.save_bar_details);
        for (auto& gb : group_books) {
          gb.valuate_bar(r_row, day_id, false);
        }
      }

      // Advance & evaluate pending single- or multi-horizon forward ICs
      if (cfg.compute_ic && !ic_queue.empty()) {
        for (auto& pic : ic_queue) {
          if (global_bar < pic.start_return_bar) continue;
          ++pic.steps_done;
          if (single_h1) {
            if (pic.steps_done == 1) {
              auto pair = compute_ic_pair(
                  pic.raw_factor.data(), r_row, n_symbols, cfg.min_ic_pairs,
                  scratch_xv, scratch_yv, scratch_pairs, scratch_rx, scratch_ry);
              if (std::isfinite(pair.pearson)) horizon_ic_series[0].push_back(pair.pearson);
              if (std::isfinite(pair.spearman)) horizon_rank_ic_series[0].push_back(pair.spearman);
              pic.next_h_idx = n_horizons;
            }
          } else {
            // Compound r_row into pic.cum_growth
            for (std::size_t n = 0; n < n_symbols; ++n) {
              const double r = r_row[n];
              if (std::isfinite(pic.cum_growth[n]) && std::isfinite(r) && r >= -1.0) {
                pic.cum_growth[n] *= (1.0 + r);
              } else {
                pic.cum_growth[n] = kNaN;
              }
            }
            while (pic.next_h_idx < n_horizons &&
                   static_cast<int>(pic.steps_done) == cfg.horizons[pic.next_h_idx]) {
              for (std::size_t n = 0; n < n_symbols; ++n) {
                scratch_fwd_ret[n] = std::isfinite(pic.cum_growth[n]) ? (pic.cum_growth[n] - 1.0) : kNaN;
              }
              auto pair = compute_ic_pair(
                  pic.raw_factor.data(), scratch_fwd_ret.data(), n_symbols, cfg.min_ic_pairs,
                  scratch_xv, scratch_yv, scratch_pairs, scratch_rx, scratch_ry);
              if (std::isfinite(pair.pearson)) horizon_ic_series[pic.next_h_idx].push_back(pair.pearson);
              if (std::isfinite(pair.spearman)) horizon_rank_ic_series[pic.next_h_idx].push_back(pair.spearman);
              ++pic.next_h_idx;
            }
          }
        }
        while (!ic_queue.empty() && ic_queue.front().next_h_idx >= n_horizons) {
          ic_queue.pop_front();
        }
      }

      // Phase 2: Publish factor & apply scheduled rebalance at bar t close (earns R[t+1] first)
      const double* direct_decayed_ptr = nullptr;
      const double* direct_raw_ptr = nullptr;
      bool direct_rebalance = false;

      if (pub_mask[t] != 0) {
        const double* dec_src = f_row;
        if (use_decay) {
          fast_decay.update(f_row, v_row, cfg.pasteurize, scratch_decayed.data());
          dec_src = scratch_decayed.data();
        }

        if (in_signal_range) {
          ++publication_count;
          if (cfg.delay == 0 && signal_queue.empty()) {
            // Zero-allocation fast path when delay == 0
            direct_decayed_ptr = dec_src;
            direct_raw_ptr = f_row;
            direct_rebalance = true;
          } else {
            PendingSignal sig;
            sig.target_bar = global_bar + static_cast<std::size_t>(cfg.delay);
            sig.decayed_factor.assign(dec_src, dec_src + n_symbols);
            if (cfg.groups >= 2) {
              sig.raw_factor.assign(f_row, f_row + n_symbols);
            }
            signal_queue.push_back(std::move(sig));
          }

          if (cfg.compute_ic) {
            PendingMultiIc pic;
            pic.start_return_bar = global_bar + static_cast<std::size_t>(cfg.delay) + 1;
            pic.raw_factor.assign(f_row, f_row + n_symbols);
            if (!single_h1) {
              pic.cum_growth.assign(n_symbols, 1.0);
            }
            ic_queue.push_back(std::move(pic));
          }
        }
      }

      // Drop stale signals if any
      while (!signal_queue.empty() && signal_queue.front().target_bar < global_bar) {
        signal_queue.pop_front();
      }

      // Apply effective signal at bar t close (if multiple map to same bar, take latest)
      bool rebalanced = direct_rebalance;
      PendingSignal active_sig;
      const double* active_decayed_ptr = direct_decayed_ptr;
      const double* active_raw_ptr = direct_raw_ptr;
      while (!signal_queue.empty() && signal_queue.front().target_bar == global_bar) {
        active_sig = std::move(signal_queue.front());
        signal_queue.pop_front();
        rebalanced = true;
        active_decayed_ptr = active_sig.decayed_factor.data();
        active_raw_ptr = active_sig.raw_factor.empty() ? nullptr : active_sig.raw_factor.data();
      }

      if (rebalanced && in_signal_range) {
        // Unified weight builder shared with alpha_targets.cpp
        auto wres = fp::build_alpha_weights_row(
            active_decayed_ptr, v_row, n_symbols,
            cfg.pasteurize, cfg.market_neutral, cfg.truncation,
            scratch_weights, scratch_sel, scratch_vals);
        alpha_book.rebalance(
            scratch_weights, wres.usable, wres.long_count, wres.short_count,
            wres.gross, wres.net, wres.unallocated_gross, day_id, cfg.save_bar_details);
        ++rebalance_count;

        // Quantile group portfolios if requested (zero-alloc stable-equivalent sort via index tie-break)
        if (cfg.groups >= 2 && active_raw_ptr != nullptr) {
          scratch_pairs.clear();
          for (std::size_t n = 0; n < n_symbols; ++n) {
            if ((!cfg.pasteurize || v_row[n] != 0) && std::isfinite(active_raw_ptr[n])) {
              scratch_pairs.push_back({active_raw_ptr[n], static_cast<std::uint32_t>(n)});
            }
          }
          std::sort(scratch_pairs.begin(), scratch_pairs.end(),
                    [](const ValIdx& a, const ValIdx& b) {
                      return (a.first < b.first) || (a.first == b.first && a.second < b.second);
                    });
          const std::size_t sz = scratch_pairs.size();
          const std::size_t G = static_cast<std::size_t>(cfg.groups);
          for (std::size_t g = 0; g < G; ++g) {
            const std::size_t lo = (g * sz + G - 1) / G;
            const std::size_t hi = ((g + 1) * sz + G - 1) / G;
            scratch_weights.assign(n_symbols, 0.0);
            if (hi > lo) {
              const double w = 1.0 / static_cast<double>(hi - lo);
              for (std::size_t k = lo; k < hi; ++k) scratch_weights[scratch_pairs[k].second] = w;
              group_books[g].rebalance(scratch_weights, true, hi - lo, 0, 1.0, 1.0, 0.0, day_id, false);
            } else {
              group_books[g].rebalance(scratch_weights, false, 0, 0, kNaN, kNaN, kNaN, day_id, false);
            }
          }
          // high_low: +0.5 top group, -0.5 bottom group
          const std::size_t lo0 = 0;
          const std::size_t hi0 = (sz + G - 1) / G;
          const std::size_t lo_last = ((G - 1) * sz + G - 1) / G;
          const std::size_t hi_last = sz;
          scratch_weights.assign(n_symbols, 0.0);
          if (hi0 > lo0 && hi_last > lo_last) {
            const double ws = -0.5 / static_cast<double>(hi0 - lo0);
            const double wl = 0.5 / static_cast<double>(hi_last - lo_last);
            for (std::size_t k = lo0; k < hi0; ++k) scratch_weights[scratch_pairs[k].second] = ws;
            for (std::size_t k = lo_last; k < hi_last; ++k) scratch_weights[scratch_pairs[k].second] = wl;
            group_books[G].rebalance(scratch_weights, true, hi_last - lo_last, hi0 - lo0, 1.0, 0.0, 0.0, day_id, false);
          } else {
            group_books[G].rebalance(scratch_weights, false, 0, 0, kNaN, kNaN, kNaN, day_id, false);
          }
        }
      } else if (in_signal_range && alpha_book.has_book) {
        alpha_book.record_no_trade_bar(cfg.save_bar_details);
      }

      ++global_bar;
    }
  }

  PyObject* finalize_to_python() {
    alpha_book.flush_day();
    for (auto& gb : group_books) gb.flush_day();

    const NavMetrics nm = compute_nav_metrics(alpha_book, cfg.annual_days);
    const SeriesSummary ic_s = summarize_series(horizon_ic_series[0]);
    const SeriesSummary ric_s = summarize_series(horizon_rank_ic_series[0]);

    Owned out{PyDict_New()};
    Owned summary{PyDict_New()};
    Owned series{PyDict_New()};
    Owned diag{PyDict_New()};
    if (!out.p || !summary.p || !series.p || !diag.p) throw std::bad_alloc();

    put(summary.p, "sharpe", number(nm.sharpe));
    put(summary.p, "fitness", number(nm.fitness));
    put(summary.p, "returns", number(nm.annual_return));
    put(summary.p, "annual_return", number(nm.annual_return));
    put(summary.p, "cagr", number(nm.cagr));
    put(summary.p, "annual_volatility", number(nm.annual_volatility));
    put(summary.p, "turnover", number(nm.avg_turnover));
    put(summary.p, "drawdown", number(nm.max_drawdown));
    put(summary.p, "max_drawdown", number(nm.max_drawdown));
    put(summary.p, "margin", number(nm.margin));
    put(summary.p, "win_rate", number(nm.win_rate));
    put(summary.p, "payoff_ratio", number(nm.payoff_ratio));
    put(summary.p, "long_count", number(nm.avg_long_count));
    put(summary.p, "short_count", number(nm.avg_short_count));
    put(summary.p, "gross_exposure", number(nm.avg_gross_exposure));
    put(summary.p, "net_exposure", number(nm.avg_net_exposure));
    put(summary.p, "unallocated_gross", number(nm.avg_unallocated_gross));
    put(summary.p, "unused_cash_ratio", number(nm.avg_unallocated_gross));
    put(summary.p, "ic_mean", number(ic_s.mean));
    put(summary.p, "ic_std", number(ic_s.sd));
    put(summary.p, "icir", number(ic_s.ir));
    put(summary.p, "rank_ic_mean", number(ric_s.mean));
    put(summary.p, "rank_ic_std", number(ric_s.sd));
    put(summary.p, "rank_icir", number(ric_s.ir));
    put(summary.p, "trading_days", PyLong_FromSize_t(nm.trading_days));
    put(summary.p, "valid_days", PyLong_FromSize_t(nm.valid_days));

    put(series.p, "day_ids", make_numpy_1d_int64(alpha_book.daily_day_ids));
    put(series.p, "daily_returns", make_numpy_1d_float64(alpha_book.daily_returns));
    put(series.p, "nav", make_numpy_1d_float64(nm.nav));
    put(series.p, "drawdown", make_numpy_1d_float64(nm.drawdown));
    put(series.p, "turnover", make_numpy_1d_float64(alpha_book.daily_turnovers));
    put(series.p, "gross_exposure", make_numpy_1d_float64(alpha_book.daily_gross_exposures));
    put(series.p, "net_exposure", make_numpy_1d_float64(alpha_book.daily_net_exposures));
    put(series.p, "unallocated_gross", make_numpy_1d_float64(alpha_book.daily_unallocated_gross));
    put(series.p, "long_count", make_numpy_1d_float64(alpha_book.daily_long_counts));
    put(series.p, "short_count", make_numpy_1d_float64(alpha_book.daily_short_counts));
    if (cfg.save_bar_details) {
      put(series.p, "bar_returns", make_numpy_1d_float64(alpha_book.bar_returns));
      put(series.p, "bar_turnovers", make_numpy_1d_float64(alpha_book.bar_turnovers));
    }

    put(diag.p, "ic_count", PyLong_FromSize_t(ic_s.n));
    put(diag.p, "rank_ic_count", PyLong_FromSize_t(ric_s.n));
    put(diag.p, "ic_mean", number(ic_s.mean));
    put(diag.p, "icir", number(ic_s.ir));
    put(diag.p, "rank_ic_mean", number(ric_s.mean));
    put(diag.p, "rank_icir", number(ric_s.ir));
    put(diag.p, "publication_count", PyLong_FromSize_t(publication_count));
    put(diag.p, "rebalance_count", PyLong_FromSize_t(rebalance_count));
    put(diag.p, "basis", PyUnicode_FromString("compound_nav"));

    if (cfg.horizons.size() > 1) {
      Owned h_dict{PyDict_New()};
      if (!h_dict.p) throw std::bad_alloc();
      for (std::size_t idx = 0; idx < cfg.horizons.size(); ++idx) {
        const SeriesSummary hs = summarize_series(horizon_ic_series[idx]);
        const SeriesSummary hrs = summarize_series(horizon_rank_ic_series[idx]);
        Owned item{PyDict_New()};
        if (!item.p) throw std::bad_alloc();
        put(item.p, "ic_count", PyLong_FromSize_t(hs.n));
        put(item.p, "ic_mean", number(hs.mean));
        put(item.p, "ic_std", number(hs.sd));
        put(item.p, "icir", number(hs.ir));
        put(item.p, "rank_ic_count", PyLong_FromSize_t(hrs.n));
        put(item.p, "rank_ic_mean", number(hrs.mean));
        put(item.p, "rank_ic_std", number(hrs.sd));
        put(item.p, "rank_icir", number(hrs.ir));
        const std::string key = std::to_string(cfg.horizons[idx]);
        put(h_dict.p, key.c_str(), Py_NewRef(item.p));
      }
      put(diag.p, "horizons", Py_NewRef(h_dict.p));
    }

    if (!group_books.empty()) {
      Owned groups_dict{PyDict_New()};
      if (!groups_dict.p) throw std::bad_alloc();
      for (std::size_t i = 0; i < group_books.size(); ++i) {
        const NavMetrics gm = compute_nav_metrics(group_books[i], cfg.annual_days);
        Owned gdict{PyDict_New()};
        if (!gdict.p) throw std::bad_alloc();
        put(gdict.p, "annual_return", number(gm.annual_return));
        put(gdict.p, "cagr", number(gm.cagr));
        put(gdict.p, "sharpe", number(gm.sharpe));
        put(gdict.p, "max_drawdown", number(gm.max_drawdown));
        put(gdict.p, "turnover", number(gm.avg_turnover));
        put(gdict.p, "nav", make_numpy_1d_float64(gm.nav));
        put(groups_dict.p, group_names[i].c_str(), Py_NewRef(gdict.p));
      }
      put(out.p, "groups", Py_NewRef(groups_dict.p));
    }

    put(out.p, "summary", Py_NewRef(summary.p));
    put(out.p, "series", Py_NewRef(series.p));
    put(out.p, "diagnostics", Py_NewRef(diag.p));
    return Py_NewRef(out.p);
  }
};

void destroy_session_capsule(PyObject* cap) {
  delete static_cast<SimSession*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
}

SimSession& unwrap_session(PyObject* obj) {
  auto* ptr = static_cast<SimSession*>(PyCapsule_GetPointer(obj, kSessionCapsuleName));
  if (!ptr) throw std::invalid_argument("Expected a SimSession handle from sim_session_create");
  return *ptr;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Unified Returns Engine (Daily close/prev_close-1 & Intraday cross-day)
// ---------------------------------------------------------------------------

PyObject* sim_compute_returns(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "close", "prev_close", "mode", "trading_day_id", "volume", "turnover",
        "member", "carry_last_close", "carry_last_day_id", "carry_prev_missing", nullptr};
    PyObject* close_obj = nullptr;
    PyObject* prev_obj = Py_None;
    const char* mode_c = "daily";
    PyObject* day_id_obj = Py_None;
    PyObject* vol_obj = Py_None;
    PyObject* turn_obj = Py_None;
    PyObject* mem_obj = Py_None;
    PyObject* carry_close_obj = Py_None;
    PyObject* carry_day_obj = Py_None;
    PyObject* carry_miss_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|OsOOOOOOO:sim_compute_returns", const_cast<char**>(kwlist),
            &close_obj, &prev_obj, &mode_c, &day_id_obj, &vol_obj, &turn_obj, &mem_obj,
            &carry_close_obj, &carry_day_obj, &carry_miss_obj)) {
      return nullptr;
    }

    const Float2DView closes(close_obj, "close");
    const std::size_t T = closes.rows;
    const std::size_t N = closes.cols;
    const std::string_view mode(mode_c);

    if (mode != "daily" && mode != "intraday") {
      throw std::invalid_argument("mode must be 'daily' or 'intraday'");
    }

    const bool has_prev = (prev_obj != Py_None);
    Float2DView prevs;
    if (has_prev) {
      prevs.bind(prev_obj, "prev_close");
      if (prevs.rows != T || prevs.cols != N)
        throw std::invalid_argument("prev_close shape must match close (T, N)");
    } else if (mode == "daily") {
      throw std::invalid_argument("Daily returns strictly require prev_close (close / prev_close - 1)");
    }

    const bool has_vol_policy = (vol_obj != Py_None && turn_obj != Py_None && mem_obj != Py_None);
    Float2DView vols, turns;
    Mask2DView mems;
    if (has_vol_policy) {
      vols.bind(vol_obj, "volume");
      turns.bind(turn_obj, "turnover");
      mems.bind(mem_obj, "member");
      if (vols.rows != T || vols.cols != N || turns.rows != T || turns.cols != N ||
          mems.rows != T || mems.cols != N) {
        throw std::invalid_argument("volume/turnover/member shapes must match close (T, N)");
      }
    }

    Int64_1DView day_ids;
    if (mode == "intraday") {
      if (day_id_obj == Py_None)
        throw std::invalid_argument("Intraday returns require trading_day_id (int64, len T)");
      day_ids.bind(day_id_obj, "trading_day_id");
      if (day_ids.size != T)
        throw std::invalid_argument("trading_day_id length must match T");
    }

    std::vector<double> last_close(N, kNaN);
    std::vector<std::int64_t> last_day(N, std::numeric_limits<std::int64_t>::min());
    std::vector<std::uint8_t> last_missing(N, 0);
    if (carry_close_obj != Py_None) {
      Float1DView cc(carry_close_obj, "carry_last_close");
      if (cc.size != N) throw std::invalid_argument("carry_last_close length must match N");
      std::memcpy(last_close.data(), cc.data, N * sizeof(double));
    }
    if (carry_day_obj != Py_None) {
      Int64_1DView cd(carry_day_obj, "carry_last_day_id");
      if (cd.size != N) throw std::invalid_argument("carry_last_day_id length must match N");
      std::memcpy(last_day.data(), cd.data, N * sizeof(std::int64_t));
    }
    if (carry_miss_obj != Py_None) {
      Mask1DView cm(carry_miss_obj, "carry_prev_missing");
      if (cm.size != N) throw std::invalid_argument("carry_prev_missing length must match N");
      std::memcpy(last_missing.data(), cm.data, N);
    }

    // Allocate output bytes buffer ONCE to avoid intermediate std::vector copy
    const std::size_t cells = T * N;
    Owned bytes{PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(cells * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();
    double* out_ret = reinterpret_cast<double*>(PyBytes_AS_STRING(bytes.p));

    std::size_t missing_prev_count = 0;
    std::size_t invalid_price_count = 0;
    std::size_t missing_minute_gap_count = 0;

    PyThreadState* thread = PyEval_SaveThread();
    try {
      if (mode == "daily") {
        std::atomic<std::size_t> mp{0}, ip{0};
        parallel_for(T, N, [&](std::size_t t) {
          const double* c_row = closes.row(t);
          const double* p_row = prevs.row(t);
          double* r_row = out_ret + t * N;
          const double* v_row = has_vol_policy ? vols.row(t) : nullptr;
          const double* a_row = has_vol_policy ? turns.row(t) : nullptr;
          const std::uint8_t* m_row = has_vol_policy ? mems.row(t) : nullptr;
          std::size_t local_mp = 0, local_ip = 0;

          for (std::size_t n = 0; n < N; ++n) {
            r_row[n] = kNaN;
            const double c = c_row[n];
            const double p = p_row[n];
            if (has_vol_policy) {
              const double v = v_row[n];
              const double a = a_row[n];
              const bool mem = m_row[n] != 0;
              if (std::isfinite(v) && v == 0.0 && std::isfinite(a) && a == 0.0 && mem) {
                r_row[n] = 0.0;
                continue;
              }
              if (!(std::isfinite(v) && v > 0.0)) continue;
            }
            if (!std::isfinite(p) || p <= 0.0) {
              if (std::isfinite(c)) ++local_mp;
              continue;
            }
            if (!std::isfinite(c) || c < 0.0) {
              ++local_ip;
              continue;
            }
            double val = c / p;
            val -= 1.0;
            if (std::isfinite(val)) r_row[n] = val;
          }
          mp.fetch_add(local_mp, std::memory_order_relaxed);
          ip.fetch_add(local_ip, std::memory_order_relaxed);
        });
        missing_prev_count = mp.load();
        invalid_price_count = ip.load();
      } else {
        // Intraday: parallelize across symbols
        std::atomic<std::size_t> mp{0}, ip{0}, mg{0};
        parallel_for(N, T, [&](std::size_t n) {
          double prev_valid_c = last_close[n];
          std::int64_t prev_d = last_day[n];
          bool prev_was_missing = (last_missing[n] != 0);
          std::size_t local_mp = 0, local_ip = 0, local_mg = 0;

          for (std::size_t t = 0; t < T; ++t) {
            const std::size_t idx = t * N + n;
            out_ret[idx] = kNaN;
            const std::int64_t d = day_ids.data[t];
            const double c = closes.data[idx];

            if (has_vol_policy) {
              const double v = vols.data[idx];
              const double a = turns.data[idx];
              const bool mem = mems.data[idx] != 0;
              if (std::isfinite(v) && v == 0.0 && std::isfinite(a) && a == 0.0 && mem) {
                // Confirmed no-trade / suspension inside lifetime -> 0.0 return (not missing)
                out_ret[idx] = 0.0;
                if (std::isfinite(c) && c > 0.0) {
                  prev_valid_c = c;
                  prev_d = d;
                }
                prev_was_missing = false;
                continue;
              }
              if (!(std::isfinite(v) && v > 0.0)) {
                prev_was_missing = true;
                continue;
              }
            }

            if (!std::isfinite(c) || c < 0.0) {
              if (std::isfinite(c)) ++local_ip;
              prev_was_missing = true;
              continue;
            }

            const bool is_new_day = (d != prev_d);
            if (is_new_day) {
              // First valid bar of a new trading day MUST use daily prev_close[t, n]
              const double p = has_prev ? prevs.data[idx] : kNaN;
              if (std::isfinite(p) && p > 0.0) {
                double val = c / p;
                val -= 1.0;
                if (std::isfinite(val)) out_ret[idx] = val;
              } else {
                ++local_mp;
              }
            } else if (prev_was_missing) {
              // Prior minute(s) were missing: do NOT disguise multi-minute gap as a single-minute return
              ++local_mg;
            } else if (std::isfinite(prev_valid_c) && prev_valid_c > 0.0) {
              double val = c / prev_valid_c;
              val -= 1.0;
              if (std::isfinite(val)) out_ret[idx] = val;
            }

            if (c > 0.0) {
              prev_valid_c = c;
              prev_d = d;
              prev_was_missing = false;
            } else {
              prev_was_missing = true;
            }
          }
          last_close[n] = prev_valid_c;
          last_day[n] = prev_d;
          last_missing[n] = prev_was_missing ? 1 : 0;
          mp.fetch_add(local_mp, std::memory_order_relaxed);
          ip.fetch_add(local_ip, std::memory_order_relaxed);
          mg.fetch_add(local_mg, std::memory_order_relaxed);
        });
        missing_prev_count = mp.load();
        invalid_price_count = ip.load();
        missing_minute_gap_count = mg.load();
      }
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    Owned res{PyDict_New()};
    Owned diag{PyDict_New()};
    if (!res.p || !diag.p) throw std::bad_alloc();
    put(res.p, "returns", matrix_array(bytes.p, T, N));
    put(res.p, "carry_last_close", make_numpy_1d_float64(last_close));
    put(res.p, "carry_last_day_id", make_numpy_1d_int64(last_day));
    put(res.p, "carry_prev_missing", make_numpy_1d_uint8(last_missing));
    put(diag.p, "missing_prev_close", PyLong_FromSize_t(missing_prev_count));
    put(diag.p, "invalid_price", PyLong_FromSize_t(invalid_price_count));
    put(diag.p, "missing_minute_gaps", PyLong_FromSize_t(missing_minute_gap_count));
    put(res.p, "diagnostics", Py_NewRef(diag.p));
    return Py_NewRef(res.p);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 2. Custom Interval Return Aggregation: R_interval = prod(1 + R_base) - 1
// ---------------------------------------------------------------------------

PyObject* sim_aggregate_returns(PyObject*, PyObject* args) {
  try {
    PyObject *ret_obj = nullptr, *starts_obj = nullptr, *ends_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOO:sim_aggregate_returns", &ret_obj, &starts_obj, &ends_obj))
      return nullptr;
    const Float2DView rets(ret_obj, "base_returns");
    const Int64_1DView starts(starts_obj, "interval_starts");
    const Int64_1DView ends(ends_obj, "interval_ends");
    if (starts.size != ends.size)
      throw std::invalid_argument("interval_starts and interval_ends must have same length");

    const std::size_t K = starts.size;
    const std::size_t N = rets.cols;
    Owned bytes{PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(K * N * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();
    double* out = reinterpret_cast<double*>(PyBytes_AS_STRING(bytes.p));

    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(K, N, [&](std::size_t k) {
        double* dst = out + k * N;
        for (std::size_t n = 0; n < N; ++n) dst[n] = kNaN;
        const std::int64_t s = starts.data[k];
        const std::int64_t e = ends.data[k];
        if (s < 0 || e <= s || static_cast<std::size_t>(e) > rets.rows) return;
        for (std::size_t n = 0; n < N; ++n) {
          long double prod = 1.0L;
          bool valid = true;
          for (std::int64_t t = s; t < e; ++t) {
            const double r = rets.data[static_cast<std::size_t>(t) * N + n];
            if (!std::isfinite(r) || r < -1.0) {
              valid = false;
              break;
            }
            prod *= (1.0L + static_cast<long double>(r));
          }
          if (valid && std::isfinite(prod)) dst[n] = static_cast<double>(prod - 1.0L);
        }
      });
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);
    return matrix_array(bytes.p, K, N);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}


// ---------------------------------------------------------------------------
// 2a. C++20 Parallel Panel Block Consolidation (OHLCV / Custom Rules)
// ---------------------------------------------------------------------------

PyObject* sim_consolidate_blocks(PyObject*, PyObject* args) {
  try {
    PyObject *data_obj = nullptr, *starts_obj = nullptr, *ends_obj = nullptr;
    const char* rule_cstr = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOs:sim_consolidate_blocks",
            &data_obj, &starts_obj, &ends_obj, &rule_cstr)) {
      return nullptr;
    }
    const Float2DView mat(data_obj, "data");
    const Int64_1DView starts(starts_obj, "starts");
    const Int64_1DView ends(ends_obj, "ends");
    if (starts.size != ends.size) {
      throw std::invalid_argument("starts and ends must have same length");
    }

    enum class Rule { First, Last, Max, Min, Sum, Mean };
    const std::string rule_str(rule_cstr ? rule_cstr : "");
    Rule rule = Rule::Last;
    if (rule_str == "first") rule = Rule::First;
    else if (rule_str == "last") rule = Rule::Last;
    else if (rule_str == "max") rule = Rule::Max;
    else if (rule_str == "min") rule = Rule::Min;
    else if (rule_str == "sum") rule = Rule::Sum;
    else if (rule_str == "mean") rule = Rule::Mean;
    else {
      throw std::invalid_argument("Unsupported consolidation rule: " + rule_str);
    }

    const std::size_t K = starts.size;
    const std::size_t N = mat.cols;
    Owned bytes{PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(K * N * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();
    double* out = reinterpret_cast<double*>(PyBytes_AS_STRING(bytes.p));

    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(K, N, [&](std::size_t k) {
        double* dst = out + k * N;
        for (std::size_t n = 0; n < N; ++n) dst[n] = kNaN;
        const std::int64_t s = starts.data[k];
        const std::int64_t e = ends.data[k];
        if (s < 0 || e <= s || static_cast<std::size_t>(e) > mat.rows) return;
        const std::size_t s_u = static_cast<std::size_t>(s);
        const std::size_t e_u = static_cast<std::size_t>(e);
        if (e_u - s_u == 1) {
          const double* src = mat.data + s_u * N;
          for (std::size_t n = 0; n < N; ++n) dst[n] = std::isfinite(src[n]) ? src[n] : kNaN;
          return;
        }
        switch (rule) {
          case Rule::First: {
            for (std::size_t t = s_u; t < e_u; ++t) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                if (std::isnan(dst[n]) && std::isfinite(row[n])) dst[n] = row[n];
              }
            }
            break;
          }
          case Rule::Last: {
            for (std::size_t t = e_u; t-- > s_u;) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                if (std::isnan(dst[n]) && std::isfinite(row[n])) dst[n] = row[n];
              }
            }
            break;
          }
          case Rule::Max: {
            for (std::size_t t = s_u; t < e_u; ++t) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                const double v = row[n];
                if (std::isfinite(v) && (std::isnan(dst[n]) || v > dst[n])) dst[n] = v;
              }
            }
            break;
          }
          case Rule::Min: {
            for (std::size_t t = s_u; t < e_u; ++t) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                const double v = row[n];
                if (std::isfinite(v) && (std::isnan(dst[n]) || v < dst[n])) dst[n] = v;
              }
            }
            break;
          }
          case Rule::Sum: {
            for (std::size_t t = s_u; t < e_u; ++t) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                const double v = row[n];
                if (std::isfinite(v)) {
                  dst[n] = std::isnan(dst[n]) ? v : (dst[n] + v);
                }
              }
            }
            break;
          }
          case Rule::Mean: {
            std::vector<std::size_t> cnt(N, 0);
            for (std::size_t t = s_u; t < e_u; ++t) {
              const double* row = mat.data + t * N;
              for (std::size_t n = 0; n < N; ++n) {
                const double v = row[n];
                if (std::isfinite(v)) {
                  dst[n] = std::isnan(dst[n]) ? v : (dst[n] + v);
                  ++cnt[n];
                }
              }
            }
            for (std::size_t n = 0; n < N; ++n) {
              if (cnt[n] > 0) dst[n] /= static_cast<double>(cnt[n]);
            }
            break;
          }
        }
      });
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);
    return matrix_array(bytes.p, K, N);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 2b. Unified C++20 Dynamic Forward Adjustment (reuses factorpool::market)
// ---------------------------------------------------------------------------

PyObject* sim_compute_adjustment(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "dates", "close", "prev_close", "volume", "turnover", "member", "suspended", "state", nullptr};
    PyObject *dates_obj = nullptr, *close_obj = nullptr, *prev_obj = nullptr;
    PyObject *vol_obj = Py_None, *turn_obj = Py_None, *mem_obj = Py_None,
             *susp_obj = Py_None, *state_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OOOOO:sim_compute_adjustment", const_cast<char**>(kwlist),
            &dates_obj, &close_obj, &prev_obj, &vol_obj, &turn_obj, &mem_obj, &susp_obj, &state_obj)) {
      return nullptr;
    }
    const Int64_1DView dates(dates_obj, "dates");
    const Float2DView closes(close_obj, "close");
    const Float2DView prevs(prev_obj, "prev_close");
    const std::size_t D = closes.rows;
    const std::size_t N = closes.cols;
    if (dates.size != D) throw std::invalid_argument("dates length must match close rows");
    if (prevs.rows != D || prevs.cols != N) throw std::invalid_argument("prev_close shape must match close");

    std::vector<double> def_vol, def_turn, def_mem, def_susp;
    Float2DView vols, turns, mems, susps;
    auto bind_or_default = [&](PyObject* obj, const char* name, Float2DView& view,
                               std::vector<double>& fallback, double fill_val) -> mkt::MatrixView {
      if (obj != Py_None) {
        view.bind(obj, name);
        if (view.rows != D || view.cols != N)
          throw std::invalid_argument(std::string(name) + " shape must match close");
        return {std::span<const double>(view.data, D * N), D, N};
      }
      fallback.assign(D * N, fill_val);
      return {std::span<const double>(fallback.data(), D * N), D, N};
    };

    mkt::Inputs in;
    in.close = {std::span<const double>(closes.data, D * N), D, N};
    in.previous = {std::span<const double>(prevs.data, D * N), D, N};
    in.volume = bind_or_default(vol_obj, "volume", vols, def_vol, 1.0);
    in.turnover = bind_or_default(turn_obj, "turnover", turns, def_turn, kNaN);
    in.member = bind_or_default(mem_obj, "member", mems, def_mem, 1.0);
    in.suspended = bind_or_default(susp_obj, "suspended", susps, def_susp, 0.0);

    const mkt::AdjustmentState* prev_state = nullptr;
    if (state_obj != Py_None) {
      prev_state = static_cast<const mkt::AdjustmentState*>(
          PyCapsule_GetPointer(state_obj, kAdjStateCapsuleName));
      if (!prev_state) throw std::invalid_argument("Invalid adjustment state capsule");
    }

    mkt::AdjustmentResult adj;
    PyThreadState* thread = PyEval_SaveThread();
    try {
      adj = mkt::derive_adjustment(std::span<const std::int64_t>(dates.data, D), in, prev_state);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    const std::size_t cells = D * N;
    Owned f_bytes{PyBytes_FromStringAndSize(reinterpret_cast<const char*>(adj.factor.data()),
                                            static_cast<Py_ssize_t>(cells * sizeof(double)))};
    Owned q_bytes{PyBytes_FromStringAndSize(reinterpret_cast<const char*>(adj.q.data()),
                                            static_cast<Py_ssize_t>(cells * sizeof(double)))};
    Owned s_bytes{PyBytes_FromStringAndSize(reinterpret_cast<const char*>(adj.segment.data()),
                                            static_cast<Py_ssize_t>(cells * sizeof(std::int64_t)))};
    Owned k_bytes{PyBytes_FromStringAndSize(reinterpret_cast<const char*>(adj.known.data()),
                                            static_cast<Py_ssize_t>(cells))};
    if (!f_bytes.p || !q_bytes.p || !s_bytes.p || !k_bytes.p) throw std::bad_alloc();

    auto next_state = std::make_unique<mkt::AdjustmentState>(std::move(adj.state));
    Owned state_cap{PyCapsule_New(next_state.get(), kAdjStateCapsuleName, destroy_adj_state_capsule)};
    if (!state_cap.p) throw std::bad_alloc();
    next_state.release();

    Owned out{PyDict_New()};
    if (!out.p) throw std::bad_alloc();
    put(out.p, "factor", matrix_array(f_bytes.p, D, N));
    put(out.p, "q", matrix_array(q_bytes.p, D, N));
    put(out.p, "segment", make_numpy_2d_typed(s_bytes.p, D, N, "int64"));
    put(out.p, "known", make_numpy_2d_typed(k_bytes.p, D, N, "bool"));
    put(out.p, "state", Py_NewRef(state_cap.p));
    return Py_NewRef(out.p);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* sim_adjust_window(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {
        "values", "hist_q", "basis_q", "hist_segment", "basis_segment", "inverse", nullptr};
    PyObject *val_obj = nullptr, *hq_obj = nullptr, *bq_obj = nullptr,
             *hs_obj = nullptr, *bs_obj = nullptr;
    int inverse = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOOO|p:sim_adjust_window", const_cast<char**>(kwlist),
            &val_obj, &hq_obj, &bq_obj, &hs_obj, &bs_obj, &inverse)) {
      return nullptr;
    }
    const Float2DView vals(val_obj, "values");
    const Float2DView hq(hq_obj, "hist_q");
    const Float1DView bq(bq_obj, "basis_q");
    const Int64_2DView hs(hs_obj, "hist_segment");
    const Int64_1DView bs(bs_obj, "basis_segment");
    const std::size_t W = vals.rows;
    const std::size_t N = vals.cols;
    if (hq.rows != W || hq.cols != N || hs.rows != W || hs.cols != N)
      throw std::invalid_argument("hist_q and hist_segment shapes must match values (W, N)");
    if (bq.size != N || bs.size != N)
      throw std::invalid_argument("basis_q and basis_segment lengths must match N");

    Owned bytes{PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(W * N * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();
    double* out = reinterpret_cast<double*>(PyBytes_AS_STRING(bytes.p));
    const bool inv = (inverse != 0);

    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(W, N, [&](std::size_t r) {
        mkt::adjust_values_into(
            std::span<double>(out + r * N, N),
            std::span<const double>(vals.data + r * N, N),
            std::span<const double>(hq.data + r * N, N),
            std::span<const double>(bq.data, N),
            std::span<const std::int64_t>(hs.data + r * N, N),
            std::span<const std::int64_t>(bs.data, N),
            inv);
      });
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);
    return matrix_array(bytes.p, W, N);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 3. Shared Prepared Market Capsule (ZERO-COPY)
// ---------------------------------------------------------------------------

PyObject* sim_prepare_market(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"returns", "valid_mask", "trading_day_id", nullptr};
    PyObject *ret_obj = nullptr, *mask_obj = nullptr, *day_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO:sim_prepare_market", const_cast<char**>(kwlist),
            &ret_obj, &mask_obj, &day_obj)) {
      return nullptr;
    }

    auto market = std::make_unique<SimMarket>();
    market->returns_view.bind(ret_obj, "returns");
    market->valid_mask_view.bind(mask_obj, "valid_mask");
    market->day_ids_view.bind(day_obj, "trading_day_id");

    if (market->valid_mask_view.rows != market->returns_view.rows ||
        market->valid_mask_view.cols != market->returns_view.cols)
      throw std::invalid_argument("valid_mask shape must match returns");
    if (market->day_ids_view.size != market->returns_view.rows)
      throw std::invalid_argument("trading_day_id length must match returns rows");

    market->n_times = market->returns_view.rows;
    market->n_symbols = market->returns_view.cols;

    PyObject* cap = PyCapsule_New(market.get(), kMarketCapsuleName, destroy_market_capsule);
    if (!cap) throw std::bad_alloc();
    market.release();
    return cap;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 4. Streaming Session API (create / step / finalize)
// ---------------------------------------------------------------------------

PyObject* sim_session_create(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"n_symbols", "config", nullptr};
    Py_ssize_t n_syms = 0;
    PyObject* cfg_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "n|O:sim_session_create", const_cast<char**>(kwlist),
            &n_syms, &cfg_obj)) {
      return nullptr;
    }
    if (n_syms < 0) throw std::invalid_argument("n_symbols must be non-negative");
    SimConfig cfg = parse_config(cfg_obj);
    auto session = std::make_unique<SimSession>(static_cast<std::size_t>(n_syms), std::move(cfg));
    PyObject* cap = PyCapsule_New(session.get(), kSessionCapsuleName, destroy_session_capsule);
    if (!cap) throw std::bad_alloc();
    session.release();
    return cap;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* sim_session_step(PyObject*, PyObject* args) {
  try {
    PyObject *sess_obj = nullptr, *mkt_obj = nullptr, *fac_obj = nullptr,
             *pub_obj = nullptr, *sig_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOOO:sim_session_step",
                          &sess_obj, &mkt_obj, &fac_obj, &pub_obj, &sig_obj)) {
      return nullptr;
    }
    SimSession& session = unwrap_session(sess_obj);
    const SimMarket& market = unwrap_market(mkt_obj);
    const Float2DView fac(fac_obj, "factors");
    const Mask1DView pub(pub_obj, "published_mask");
    const Mask1DView sig(sig_obj, "signal_mask");

    if (market.n_symbols != session.n_symbols)
      throw std::invalid_argument("Chunk market n_symbols differs from session");
    if (fac.rows != market.n_times || fac.cols != market.n_symbols)
      throw std::invalid_argument("Chunk factors shape must match chunk market");
    if (pub.size != market.n_times || sig.size != market.n_times)
      throw std::invalid_argument("Chunk published_mask/signal_mask length must match T");

    PyThreadState* thread = PyEval_SaveThread();
    try {
      session.step_chunk(
          market.returns_data(), market.valid_mask_data(), market.day_ids_data(),
          fac.data, pub.data, sig.data, market.n_times);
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

PyObject* sim_session_finalize(PyObject*, PyObject* args) {
  try {
    PyObject* sess_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O:sim_session_finalize", &sess_obj)) return nullptr;
    SimSession& session = unwrap_session(sess_obj);
    return session.finalize_to_python();
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 5. One-Shot Single-Factor Backtest
// ---------------------------------------------------------------------------

PyObject* sim_run(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"market", "factors", "published_mask", "signal_mask", "config", nullptr};
    PyObject *mkt_obj = nullptr, *fac_obj = nullptr, *pub_obj = nullptr,
             *sig_obj = nullptr, *cfg_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOO|O:sim_run", const_cast<char**>(kwlist),
            &mkt_obj, &fac_obj, &pub_obj, &sig_obj, &cfg_obj)) {
      return nullptr;
    }
    const SimMarket& market = unwrap_market(mkt_obj);
    const Float2DView fac(fac_obj, "factors");
    const Mask1DView pub(pub_obj, "published_mask");
    const Mask1DView sig(sig_obj, "signal_mask");
    if (fac.rows != market.n_times || fac.cols != market.n_symbols)
      throw std::invalid_argument("factors shape must match market (T, N)");
    if (pub.size != market.n_times || sig.size != market.n_times)
      throw std::invalid_argument("published_mask/signal_mask length must match T");

    SimConfig cfg = parse_config(cfg_obj);
    SimSession session(market.n_symbols, std::move(cfg));

    PyThreadState* thread = PyEval_SaveThread();
    try {
      session.step_chunk(
          market.returns_data(), market.valid_mask_data(), market.day_ids_data(),
          fac.data, pub.data, sig.data, market.n_times);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    return session.finalize_to_python();
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 6. Parallel Multi-Factor Batch Backtest (shared read-only SimMarket)
// ---------------------------------------------------------------------------

PyObject* sim_run_batch(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"market", "items", nullptr};
    PyObject *mkt_obj = nullptr, *items_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO:sim_run_batch", const_cast<char**>(kwlist),
            &mkt_obj, &items_obj)) {
      return nullptr;
    }
    const SimMarket& market = unwrap_market(mkt_obj);
    Owned seq{PySequence_Fast(items_obj, "items must be a sequence of (factors, published_mask, signal_mask, config)")};
    if (!seq.p) throw std::invalid_argument("items must be a sequence");

    const std::size_t count = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq.p));
    struct BatchItem {
      Float2DView fac;
      Mask1DView pub;
      Mask1DView sig;
      SimConfig cfg;
    };
    std::vector<BatchItem> items;
    items.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
      PyObject* elem = PySequence_Fast_GET_ITEM(seq.p, static_cast<Py_ssize_t>(i));
      Owned tup{PySequence_Fast(elem, "Each batch item must be a 4-tuple")};
      if (!tup.p || PySequence_Fast_GET_SIZE(tup.p) != 4)
        throw std::invalid_argument("Each batch item must be (factors, published_mask, signal_mask, config)");
      BatchItem bi;
      bi.fac.bind(PySequence_Fast_GET_ITEM(tup.p, 0), "factors");
      bi.pub.bind(PySequence_Fast_GET_ITEM(tup.p, 1), "published_mask");
      bi.sig.bind(PySequence_Fast_GET_ITEM(tup.p, 2), "signal_mask");
      bi.cfg = parse_config(PySequence_Fast_GET_ITEM(tup.p, 3));
      if (bi.fac.rows != market.n_times || bi.fac.cols != market.n_symbols)
        throw std::invalid_argument("Batch item factors shape must match market");
      if (bi.pub.size != market.n_times || bi.sig.size != market.n_times)
        throw std::invalid_argument("Batch item mask length must match T");
      items.push_back(std::move(bi));
    }

    std::vector<std::unique_ptr<SimSession>> sessions(count);
    for (std::size_t i = 0; i < count; ++i) {
      sessions[i] = std::make_unique<SimSession>(market.n_symbols, items[i].cfg);
    }

    // Factor-level parallelism across compute_threads() with GIL released
    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(count, market.n_times * market.n_symbols, [&](std::size_t i) {
        sessions[i]->step_chunk(
            market.returns_data(), market.valid_mask_data(), market.day_ids_data(),
            items[i].fac.data, items[i].pub.data, items[i].sig.data, market.n_times);
      }, /*dynamic=*/true);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    Owned out_list{PyList_New(static_cast<Py_ssize_t>(count))};
    if (!out_list.p) throw std::bad_alloc();
    for (std::size_t i = 0; i < count; ++i) {
      PyList_SET_ITEM(out_list.p, static_cast<Py_ssize_t>(i), sessions[i]->finalize_to_python());
    }
    return Py_NewRef(out_list.p);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 7. Direct C++20 Buffer Entry Points (zero NumPy/Python buffer overhead)
// ---------------------------------------------------------------------------

PyObject* fp_sim_run_buffers(
    const double* returns_data,
    const std::uint8_t* valid_mask_data,
    const std::int64_t* day_ids_data,
    std::size_t n_times,
    std::size_t n_symbols,
    const double* factor_data,
    const std::uint8_t* published_mask_data,
    const std::uint8_t* signal_mask_data,
    PyObject* cfg_obj) {
  try {
    SimConfig cfg = parse_config(cfg_obj);
    SimSession session(n_symbols, std::move(cfg));
    std::vector<std::uint8_t> default_pub;
    if (!published_mask_data) {
      default_pub.assign(n_times, 1);
      published_mask_data = default_pub.data();
    }
    if (!signal_mask_data) {
      if (default_pub.empty()) default_pub.assign(n_times, 1);
      signal_mask_data = default_pub.data();
    }
    PyThreadState* thread = PyEval_SaveThread();
    try {
      session.step_chunk(
          returns_data, valid_mask_data, day_ids_data,
          factor_data, published_mask_data, signal_mask_data, n_times);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);
    return session.finalize_to_python();
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* fp_sim_run_buffers_batch(
    const double* returns_data,
    const std::uint8_t* valid_mask_data,
    const std::int64_t* day_ids_data,
    std::size_t n_times,
    std::size_t n_symbols,
    const std::vector<std::pair<const double*, PyObject*>>& items,
    const std::uint8_t* published_mask_data,
    const std::uint8_t* signal_mask_data) {
  try {
    const std::size_t count = items.size();
    std::vector<std::unique_ptr<SimSession>> sessions(count);
    for (std::size_t i = 0; i < count; ++i) {
      sessions[i] = std::make_unique<SimSession>(n_symbols, parse_config(items[i].second));
    }
    std::vector<std::uint8_t> default_pub;
    if (!published_mask_data) {
      default_pub.assign(n_times, 1);
      published_mask_data = default_pub.data();
    }
    if (!signal_mask_data) {
      if (default_pub.empty()) default_pub.assign(n_times, 1);
      signal_mask_data = default_pub.data();
    }
    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(count, n_times * n_symbols, [&](std::size_t i) {
        sessions[i]->step_chunk(
            returns_data, valid_mask_data, day_ids_data,
            items[i].first, published_mask_data, signal_mask_data, n_times);
      }, /*dynamic=*/true);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    Owned out_list{PyList_New(static_cast<Py_ssize_t>(count))};
    if (!out_list.p) throw std::bad_alloc();
    for (std::size_t i = 0; i < count; ++i) {
      PyList_SET_ITEM(out_list.p, static_cast<Py_ssize_t>(i), sessions[i]->finalize_to_python());
    }
    return Py_NewRef(out_list.p);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}
