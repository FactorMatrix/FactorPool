#include "sim_engine.hpp"
#include "brain_temporal.hpp"
#include "parallel.hpp"
#include "python_values.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace fp;
namespace ops = factorpool::operators;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr const char* kMarketCapsuleName = "factorpool.SimMarket";
constexpr const char* kSessionCapsuleName = "factorpool.SimSession";

// ---------------------------------------------------------------------------
// Zero-copy C-contiguous buffer views (float64, uint8/bool, int64/int32)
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

PyObject* make_numpy_1d_float64(const std::vector<double>& vec) {
  Owned bytes{PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(vec.data()),
      static_cast<Py_ssize_t>(vec.size() * sizeof(double)))};
  if (!bytes.p) throw std::bad_alloc();
  Owned numpy{PyImport_ImportModule("numpy")};
  if (!numpy.p) throw std::runtime_error("NumPy is required");
  Owned arr{PyObject_CallMethod(numpy.p, "frombuffer", "Os", bytes.p, "float64")};
  if (!arr.p) throw std::runtime_error("Unable to construct 1D float64 array");
  return PyObject_CallMethod(arr.p, "copy", nullptr);
}

PyObject* make_numpy_1d_int64(const std::vector<std::int64_t>& vec) {
  Owned bytes{PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(vec.data()),
      static_cast<Py_ssize_t>(vec.size() * sizeof(std::int64_t)))};
  if (!bytes.p) throw std::bad_alloc();
  Owned numpy{PyImport_ImportModule("numpy")};
  if (!numpy.p) throw std::runtime_error("NumPy is required");
  Owned arr{PyObject_CallMethod(numpy.p, "frombuffer", "Os", bytes.p, "int64")};
  if (!arr.p) throw std::runtime_error("Unable to construct 1D int64 array");
  return PyObject_CallMethod(arr.p, "copy", nullptr);
}

// ---------------------------------------------------------------------------
// Shared Prepared Market (zero-copy owned contiguous buffers)
// ---------------------------------------------------------------------------

struct SimMarket {
  std::size_t n_times = 0;
  std::size_t n_symbols = 0;
  std::vector<double> returns;          // (T, N)
  std::vector<std::uint8_t> valid_mask; // (T, N)
  std::vector<std::int64_t> day_ids;    // (T,)
};

void destroy_market_capsule(PyObject* cap) {
  delete static_cast<SimMarket*>(PyCapsule_GetPointer(cap, kMarketCapsuleName));
}

const SimMarket& unwrap_market(PyObject* obj) {
  auto* ptr = static_cast<SimMarket*>(PyCapsule_GetPointer(obj, kMarketCapsuleName));
  if (!ptr) throw std::invalid_argument("Expected a prepared SimMarket handle from sim_prepare_market");
  return *ptr;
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

  std::string neut = get_str("neutralization", "MARKET");
  if (neut == "MARKET") cfg.market_neutral = true;
  else if (neut == "NONE") cfg.market_neutral = false;
  else throw std::invalid_argument("Unsupported neutralization: " + neut);

  cfg.truncation = get_double("truncation", 0.0);
  if (!std::isfinite(cfg.truncation) || cfg.truncation < 0.0 || cfg.truncation > 1.0)
    throw std::invalid_argument("truncation must be in [0, 1]");

  std::string past = get_str("pasteurization", "ON");
  if (past == "ON") cfg.pasteurize = true;
  else if (past == "OFF") cfg.pasteurize = false;
  else throw std::invalid_argument("Unsupported pasteurization: " + past);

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
  return cfg;
}

// Pearson and Spearman Rank IC (tie-averaged ranks) in pure C++
struct IcPair {
  double pearson = kNaN;
  double spearman = kNaN;
};

void compute_ranks(const std::vector<double>& vals, std::vector<std::size_t>& idx, std::vector<double>& ranks) {
  const std::size_t n = vals.size();
  idx.resize(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return vals[a] < vals[b]; });
  ranks.resize(n);
  std::size_t i = 0;
  while (i < n) {
    std::size_t j = i + 1;
    while (j < n && vals[idx[j]] == vals[idx[i]]) ++j;
    const double avg_rank = 0.5 * static_cast<double>(i + j - 1);
    for (std::size_t k = i; k < j; ++k) ranks[idx[k]] = avg_rank;
    i = j;
  }
}

double pearson_corr(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = a.size();
  if (n < 2) return kNaN;
  long double mx = 0.0L, my = 0.0L, xx = 0.0L, yy = 0.0L, xy = 0.0L;
  for (std::size_t i = 0; i < n; ++i) {
    const long double dx = static_cast<long double>(a[i]) - mx;
    const long double dy = static_cast<long double>(b[i]) - my;
    mx += dx / static_cast<long double>(i + 1);
    my += dy / static_cast<long double>(i + 1);
    xx += dx * (static_cast<long double>(a[i]) - mx);
    yy += dy * (static_cast<long double>(b[i]) - my);
    xy += dx * (static_cast<long double>(b[i]) - my);
  }
  if (xx <= 0.0L || yy <= 0.0L) return kNaN;
  return std::clamp(static_cast<double>(xy / std::sqrt(xx * yy)), -1.0, 1.0);
}

IcPair compute_ic_pair(const double* f, const double* r, std::size_t n_symbols, int min_pairs,
                       std::vector<double>& xv, std::vector<double>& yv,
                       std::vector<std::size_t>& idx, std::vector<double>& rx, std::vector<double>& ry) {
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
  compute_ranks(xv, idx, rx);
  compute_ranks(yv, idx, ry);
  out.spearman = pearson_corr(rx, ry);
  return out;
}

// Target weight builder: matches alpha_targets.cpp semantics
// (pasteurization -> MARKET/NONE neutralization -> L1 normalize -> truncation clip WITHOUT renormalizing)
struct WeightBuildResult {
  bool usable = false;
  std::size_t long_count = 0;
  std::size_t short_count = 0;
  double gross = 0.0;
  double net = 0.0;
  double unallocated_gross = 1.0;
};

WeightBuildResult build_weights_cpp(
    const double* raw, const std::uint8_t* valid_mask, std::size_t n_symbols,
    bool pasteurize, bool market_neutral, double cap,
    std::vector<double>& out_weights,
    std::vector<std::size_t>& selected, std::vector<long double>& vals) {
  out_weights.assign(n_symbols, 0.0);
  selected.clear();
  vals.clear();
  for (std::size_t n = 0; n < n_symbols; ++n) {
    if ((!pasteurize || valid_mask[n] != 0) && std::isfinite(raw[n])) {
      selected.push_back(n);
      vals.push_back(static_cast<long double>(raw[n]));
    }
  }
  WeightBuildResult res;
  if (vals.empty()) {
    res.usable = false;
    res.gross = kNaN;
    res.net = kNaN;
    res.unallocated_gross = kNaN;
    return res;
  }

  const bool constant = market_neutral &&
      std::all_of(vals.begin(), vals.end(), [&](long double v) { return v == vals.front(); });
  if (constant) {
    res.usable = true;
    res.gross = 0.0;
    res.net = 0.0;
    res.unallocated_gross = 1.0;
    return res;
  }

  if (market_neutral) {
    long double mean = 0.0L;
    for (std::size_t i = 0; i < vals.size(); ++i)
      mean += (vals[i] - mean) / static_cast<long double>(i + 1);
    for (auto& v : vals) v -= mean;
  }

  long double norm = 0.0L;
  for (auto v : vals) norm += std::abs(v);
  if (!std::isfinite(norm)) {
    res.usable = false;
    res.gross = kNaN;
    res.net = kNaN;
    res.unallocated_gross = kNaN;
    return res;
  }
  if (norm == 0.0L) {
    res.usable = true;
    res.gross = 0.0;
    res.net = 0.0;
    res.unallocated_gross = 1.0;
    return res;
  }

  long double gross = 0.0L;
  long double net = 0.0L;
  for (std::size_t i = 0; i < vals.size(); ++i) {
    double w = static_cast<double>(vals[i] / norm);
    if (cap > 0.0) w = std::clamp(w, -cap, cap);
    out_weights[selected[i]] = w;
    gross += std::abs(static_cast<long double>(w));
    net += static_cast<long double>(w);
    if (w > 0.0) ++res.long_count;
    else if (w < 0.0) ++res.short_count;
  }
  res.usable = true;
  res.gross = static_cast<double>(gross);
  res.net = static_cast<double>(net);
  res.unallocated_gross = std::max(0.0, 1.0 - res.gross);
  return res;
}

// ---------------------------------------------------------------------------
// Portfolio Book State (reusable for Alpha and Quantile Group books)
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
  std::size_t day_bars = 0;

  // Compact O(D) daily outputs
  std::vector<std::int64_t> daily_day_ids;
  std::vector<double> daily_returns;
  std::vector<double> daily_turnovers;
  std::vector<double> daily_long_counts;
  std::vector<double> daily_short_counts;
  std::vector<double> daily_gross_exposures;
  std::vector<double> daily_net_exposures;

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
    day_factor = 1.0L;
    day_valid = true;
    day_has_obs = false;
    day_turnover = 0.0L;
    day_long_sum = day_short_sum = day_gross_sum = day_net_sum = 0.0;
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
        if (!std::isfinite(growth[n])) {
          valid = false;
        } else if (!std::isfinite(r)) {
          // Missing/delisted bar for an active holding: hold prior growth (0% bar return)
          delta += static_cast<long double>(target_w[n]) * (static_cast<long double>(growth[n]) - 1.0L);
        } else if (r < -1.0) {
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
    ++day_bars;

    if (record_bar) bar_returns.push_back(bar_ret);
    return bar_ret;
  }

  // Phase 2: rebalance at bar t close using drifted weights
  double rebalance(const std::vector<double>& new_w, bool usable,
                   std::size_t new_long, std::size_t new_short,
                   double new_gross, double new_net,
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
      if (has_book && book_valid) {
        for (std::size_t n = 0; n < n_symbols; ++n) {
          const double drifted = (target_w[n] != 0.0) ? (target_w[n] * growth[n]) : 0.0;
          traded += std::abs(static_cast<long double>(new_w[n]) - static_cast<long double>(drifted));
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
    }
    if (std::isfinite(turnover)) day_turnover += static_cast<long double>(turnover);
    if (record_bar) bar_turnovers.push_back(turnover);
    return turnover;
  }

  void record_no_trade_bar(bool record_bar) {
    if (record_bar) bar_turnovers.push_back(0.0);
  }
};

// Compound NAV summary stats in pure C++ (no legacy 2x book_pnl)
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

struct PendingIc {
  std::size_t target_bar = 0;
  std::vector<double> raw_factor;
};

struct SimSession {
  SimConfig cfg;
  std::size_t n_symbols = 0;
  std::size_t global_bar = 0;
  std::size_t publication_count = 0;
  std::size_t rebalance_count = 0;
  std::int64_t decay_step_time = 0;

  // Directly reuse existing C++ BrainTemporal("ts_decay_linear", period=d, dense=false)
  std::unique_ptr<ops::BrainTemporal> decay_node;
  std::vector<std::uint8_t> ones_mask;

  std::deque<PendingSignal> signal_queue;
  std::deque<PendingIc> ic_queue;

  BookState alpha_book;
  std::vector<std::string> group_names;
  std::vector<BookState> group_books;

  std::vector<double> ic_series;
  std::vector<double> rank_ic_series;

  // Scratch buffers to avoid per-bar allocations
  std::vector<double> scratch_weights;
  std::vector<std::size_t> scratch_sel;
  std::vector<long double> scratch_vals;
  std::vector<double> scratch_xv, scratch_yv, scratch_rx, scratch_ry;
  std::vector<std::size_t> scratch_idx;
  std::vector<std::vector<double>> scratch_bt_args;
  std::vector<std::vector<std::uint8_t>> scratch_bt_ready;

  SimSession(std::size_t n_syms, SimConfig config)
      : cfg(std::move(config)),
        n_symbols(n_syms),
        ones_mask(n_syms, 1),
        alpha_book(n_syms),
        scratch_weights(n_syms, 0.0),
        scratch_bt_args(1, std::vector<double>(n_syms, kNaN)),
        scratch_bt_ready(1, std::vector<std::uint8_t>(n_syms, 1)) {
    if (cfg.decay >= 2) {
      ops::BrainTemporalSpec spec;
      spec.op = "ts_decay_linear";
      spec.period = static_cast<std::size_t>(cfg.decay);
      spec.dense = false;
      spec.valid_observations = false;
      decay_node = std::make_unique<ops::BrainTemporal>(std::move(spec));
      std::vector<std::string> sym_axis(n_symbols);
      for (std::size_t i = 0; i < n_symbols; ++i) sym_axis[i] = std::to_string(i);
      decay_node->set_axis(sym_axis);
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

      // Evaluate any pending IC whose target return bar is global_bar
      while (!ic_queue.empty() && ic_queue.front().target_bar < global_bar) {
        ic_queue.pop_front();
      }
      while (!ic_queue.empty() && ic_queue.front().target_bar == global_bar) {
        auto pair = compute_ic_pair(
            ic_queue.front().raw_factor.data(), r_row, n_symbols, cfg.min_ic_pairs,
            scratch_xv, scratch_yv, scratch_idx, scratch_rx, scratch_ry);
        if (std::isfinite(pair.pearson)) ic_series.push_back(pair.pearson);
        if (std::isfinite(pair.spearman)) rank_ic_series.push_back(pair.spearman);
        ic_queue.pop_front();
      }

      // Phase 2: Publish factor & apply scheduled rebalance at bar t close (earns R[t+1] first)
      if (pub_mask[t] != 0) {
        std::vector<double> decayed_vec(n_symbols, kNaN);
        if (decay_node) {
          // Reuse C++ BrainTemporal("ts_decay_linear", d, dense=false) ONLY on published bars
          std::vector<std::uint8_t> present(n_symbols, 1);
          for (std::size_t n = 0; n < n_symbols; ++n) {
            scratch_bt_args[0][n] = (!cfg.pasteurize || v_row[n] != 0) ? f_row[n] : kNaN;
          }
          ++decay_step_time;
          auto bt_res = decay_node->update(decay_step_time, scratch_bt_args, scratch_bt_ready, present);
          decayed_vec = std::move(bt_res.values);
        } else {
          std::memcpy(decayed_vec.data(), f_row, n_symbols * sizeof(double));
        }

        if (in_signal_range) {
          ++publication_count;
          PendingSignal sig;
          sig.target_bar = global_bar + static_cast<std::size_t>(cfg.delay);
          sig.decayed_factor = std::move(decayed_vec);
          if (cfg.groups >= 2) {
            sig.raw_factor.assign(f_row, f_row + n_symbols);
          }
          signal_queue.push_back(std::move(sig));

          if (cfg.compute_ic) {
            PendingIc pic;
            pic.target_bar = global_bar + static_cast<std::size_t>(cfg.delay) + 1;
            pic.raw_factor.assign(f_row, f_row + n_symbols);
            ic_queue.push_back(std::move(pic));
          }
        }
      }

      // Drop stale signals if any
      while (!signal_queue.empty() && signal_queue.front().target_bar < global_bar) {
        signal_queue.pop_front();
      }

      // Apply effective signal at bar t close (if multiple map to same bar, take latest)
      bool rebalanced = false;
      PendingSignal active_sig;
      while (!signal_queue.empty() && signal_queue.front().target_bar == global_bar) {
        active_sig = std::move(signal_queue.front());
        signal_queue.pop_front();
        rebalanced = true;
      }

      if (rebalanced && in_signal_range) {
        auto wres = build_weights_cpp(
            active_sig.decayed_factor.data(), v_row, n_symbols,
            cfg.pasteurize, cfg.market_neutral, cfg.truncation,
            scratch_weights, scratch_sel, scratch_vals);
        alpha_book.rebalance(
            scratch_weights, wres.usable, wres.long_count, wres.short_count,
            wres.gross, wres.net, day_id, cfg.save_bar_details);
        ++rebalance_count;

        // Quantile group portfolios if requested
        if (cfg.groups >= 2) {
          scratch_idx.clear();
          for (std::size_t n = 0; n < n_symbols; ++n) {
            if ((!cfg.pasteurize || v_row[n] != 0) && std::isfinite(active_sig.raw_factor[n])) {
              scratch_idx.push_back(n);
            }
          }
          std::stable_sort(scratch_idx.begin(), scratch_idx.end(), [&](std::size_t a, std::size_t b) {
            return active_sig.raw_factor[a] < active_sig.raw_factor[b];
          });
          const std::size_t sz = scratch_idx.size();
          const std::size_t G = static_cast<std::size_t>(cfg.groups);
          for (std::size_t g = 0; g < G; ++g) {
            const std::size_t lo = (g * sz + G - 1) / G;
            const std::size_t hi = ((g + 1) * sz + G - 1) / G;
            scratch_weights.assign(n_symbols, 0.0);
            if (hi > lo) {
              const double w = 1.0 / static_cast<double>(hi - lo);
              for (std::size_t k = lo; k < hi; ++k) scratch_weights[scratch_idx[k]] = w;
              group_books[g].rebalance(scratch_weights, true, hi - lo, 0, 1.0, 1.0, day_id, false);
            } else {
              group_books[g].rebalance(scratch_weights, false, 0, 0, kNaN, kNaN, day_id, false);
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
            for (std::size_t k = lo0; k < hi0; ++k) scratch_weights[scratch_idx[k]] = ws;
            for (std::size_t k = lo_last; k < hi_last; ++k) scratch_weights[scratch_idx[k]] = wl;
            group_books[G].rebalance(scratch_weights, true, hi_last - lo_last, hi0 - lo0, 1.0, 0.0, day_id, false);
          } else {
            group_books[G].rebalance(scratch_weights, false, 0, 0, kNaN, kNaN, day_id, false);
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
    const SeriesSummary ic_s = summarize_series(ic_series);
    const SeriesSummary ric_s = summarize_series(rank_ic_series);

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
        "member", "carry_last_close", "carry_last_day_id", nullptr};
    PyObject* close_obj = nullptr;
    PyObject* prev_obj = Py_None;
    const char* mode_c = "daily";
    PyObject* day_id_obj = Py_None;
    PyObject* vol_obj = Py_None;
    PyObject* turn_obj = Py_None;
    PyObject* mem_obj = Py_None;
    PyObject* carry_close_obj = Py_None;
    PyObject* carry_day_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|OsOOOOOO:sim_compute_returns", const_cast<char**>(kwlist),
            &close_obj, &prev_obj, &mode_c, &day_id_obj, &vol_obj, &turn_obj, &mem_obj,
            &carry_close_obj, &carry_day_obj)) {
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

    std::vector<double> out_ret(T * N, kNaN);
    std::size_t missing_prev_count = 0;
    std::size_t invalid_price_count = 0;

    PyThreadState* thread = PyEval_SaveThread();
    try {
      if (mode == "daily") {
        std::atomic<std::size_t> mp{0}, ip{0};
        parallel_for(T, N, [&](std::size_t t) {
          const double* c_row = closes.row(t);
          const double* p_row = prevs.row(t);
          double* r_row = out_ret.data() + t * N;
          const double* v_row = has_vol_policy ? vols.row(t) : nullptr;
          const double* a_row = has_vol_policy ? turns.row(t) : nullptr;
          const std::uint8_t* m_row = has_vol_policy ? mems.row(t) : nullptr;
          std::size_t local_mp = 0, local_ip = 0;

          for (std::size_t n = 0; n < N; ++n) {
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
            // Preserve exact two-operation binary64 order (close / prev_close) - 1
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
        // Intraday: parallelize across symbols (each symbol has sequential intraday state)
        std::atomic<std::size_t> mp{0}, ip{0};
        parallel_for(N, T, [&](std::size_t n) {
          double prev_valid_c = last_close[n];
          std::int64_t prev_d = last_day[n];
          std::size_t local_mp = 0, local_ip = 0;

          for (std::size_t t = 0; t < T; ++t) {
            const std::size_t idx = t * N + n;
            const std::int64_t d = day_ids.data[t];
            const double c = closes.data[idx];

            if (has_vol_policy) {
              const double v = vols.data[idx];
              const double a = turns.data[idx];
              const bool mem = mems.data[idx] != 0;
              if (std::isfinite(v) && v == 0.0 && std::isfinite(a) && a == 0.0 && mem) {
                out_ret[idx] = 0.0;
                if (std::isfinite(c) && c > 0.0) {
                  prev_valid_c = c;
                  prev_d = d;
                }
                continue;
              }
              if (!(std::isfinite(v) && v > 0.0)) continue;
            }

            if (!std::isfinite(c) || c < 0.0) {
              if (std::isfinite(c)) ++local_ip;
              continue;
            }

            const bool is_new_day = (d != prev_d);
            if (is_new_day) {
              // First valid minute of a new trading day MUST use daily prev_close[t, n]
              const double p = has_prev ? prevs.data[idx] : kNaN;
              if (std::isfinite(p) && p > 0.0) {
                double val = c / p;
                val -= 1.0;
                if (std::isfinite(val)) out_ret[idx] = val;
              } else {
                ++local_mp;
              }
            } else if (std::isfinite(prev_valid_c) && prev_valid_c > 0.0) {
              double val = c / prev_valid_c;
              val -= 1.0;
              if (std::isfinite(val)) out_ret[idx] = val;
            }
            if (c > 0.0) {
              prev_valid_c = c;
              prev_d = d;
            }
          }
          last_close[n] = prev_valid_c;
          last_day[n] = prev_d;
          mp.fetch_add(local_mp, std::memory_order_relaxed);
          ip.fetch_add(local_ip, std::memory_order_relaxed);
        });
        missing_prev_count = mp.load();
        invalid_price_count = ip.load();
      }
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    const std::size_t cells = T * N;
    Owned bytes{PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(out_ret.data()),
        static_cast<Py_ssize_t>(cells * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();

    Owned res{PyDict_New()};
    Owned diag{PyDict_New()};
    if (!res.p || !diag.p) throw std::bad_alloc();
    put(res.p, "returns", matrix_array(bytes.p, T, N));
    put(res.p, "carry_last_close", make_numpy_1d_float64(last_close));
    put(res.p, "carry_last_day_id", make_numpy_1d_int64(last_day));
    put(diag.p, "missing_prev_close", PyLong_FromSize_t(missing_prev_count));
    put(diag.p, "invalid_price", PyLong_FromSize_t(invalid_price_count));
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
    std::vector<double> out(K * N, kNaN);

    PyThreadState* thread = PyEval_SaveThread();
    try {
      parallel_for(K, N, [&](std::size_t k) {
        const std::int64_t s = starts.data[k];
        const std::int64_t e = ends.data[k];
        if (s < 0 || e <= s || static_cast<std::size_t>(e) > rets.rows) return;
        double* dst = out.data() + k * N;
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

    Owned bytes{PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(out.data()),
        static_cast<Py_ssize_t>(out.size() * sizeof(double)))};
    if (!bytes.p) throw std::bad_alloc();
    return matrix_array(bytes.p, K, N);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// 3. Shared Prepared Market Capsule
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
    const Float2DView rets(ret_obj, "returns");
    const Mask2DView mask(mask_obj, "valid_mask");
    const Int64_1DView days(day_obj, "trading_day_id");
    if (mask.rows != rets.rows || mask.cols != rets.cols)
      throw std::invalid_argument("valid_mask shape must match returns");
    if (days.size != rets.rows)
      throw std::invalid_argument("trading_day_id length must match returns rows");

    auto market = std::make_unique<SimMarket>();
    market->n_times = rets.rows;
    market->n_symbols = rets.cols;
    market->returns.assign(rets.data, rets.data + rets.rows * rets.cols);
    market->valid_mask.assign(mask.data, mask.data + mask.rows * mask.cols);
    market->day_ids.assign(days.data, days.data + days.size);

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
          market.returns.data(), market.valid_mask.data(), market.day_ids.data(),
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
          market.returns.data(), market.valid_mask.data(), market.day_ids.data(),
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
            market.returns.data(), market.valid_mask.data(), market.day_ids.data(),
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
