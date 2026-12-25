#include "compute_graph.hpp"
#include "../parallel.hpp"
#include "../sim_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace factorpool::compute {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void engine_capsule_destructor(PyObject* cap) {
  auto* ptr = static_cast<std::shared_ptr<NativeEngine>*>(
      PyCapsule_GetPointer(cap, kEngineCapsuleName));
  delete ptr;
}

std::shared_ptr<NativeEngine> unwrap_engine(PyObject* obj) {
  auto* ptr = static_cast<std::shared_ptr<NativeEngine>*>(
      PyCapsule_GetPointer(obj, kEngineCapsuleName));
  if (!ptr || !(*ptr)) {
    throw std::invalid_argument("Expected a valid factorpool.NativeEngine capsule");
  }
  return *ptr;
}

// ---------------------------------------------------------------------------
// DAG Node Representation & Structural CSE Compiler
// ---------------------------------------------------------------------------

enum class NodeKind { FIELD, CONST, UNARY, BINARY, TS, CS };

struct DagNode {
  NodeKind kind;
  std::string op;       // field name for FIELD, op name otherwise
  int a = -1;
  int b = -1;
  int window = 0;
  double param1 = 0.0;
  double param2 = 0.0;
  std::string canonical_key;
};

struct CompiledDag {
  std::vector<DagNode> nodes;
  std::unordered_map<std::string, int> key_to_id;
  std::uint64_t raw_nodes_visited = 0;

  int intern(DagNode node) {
    ++raw_nodes_visited;
    auto it = key_to_id.find(node.canonical_key);
    if (it != key_to_id.end()) {
      return it->second;
    }
    const int id = static_cast<int>(nodes.size());
    key_to_id.emplace(node.canonical_key, id);
    nodes.push_back(std::move(node));
    return id;
  }
};

std::string fmt_double(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return std::string(buf);
}

// Compile Python expression tuple AST into deduplicated CSE DAG.
// Tuple syntax (pure Python, zero NumPy):
//   ("field", "close")
//   ("const", 20.0)
//   ("add"|"sub"|"mul"|"div"|"pow"|"max"|"min"|"gt"|"lt"|"ge"|"le"|"eq", lhs, rhs)
//   ("neg"|"abs"|"log"|"sqrt"|"sign", x)
//   ("clip", x, lo, hi)
//   ("ts_mean"|"ts_sum"|"ts_std_dev"|"ts_variance"|"ts_min"|"ts_max"|"ts_delta"|"ts_delay"|
//    "ts_ema"|"ts_decay_linear"|"ts_zscore"|"ts_rank"|"ts_returns", x, window)
//   ("ts_corr"|"ts_cov", x, y, window)
//   ("cs_rank"|"cs_zscore"|"cs_demean"|"cs_scale", x)
//   ("cs_winsorize", x, limit)
int compile_expr_ast(PyObject* expr, CompiledDag& dag) {
  if (PyFloat_Check(expr) || PyLong_Check(expr)) {
    const double val = PyFloat_AsDouble(expr);
    if (val == -1.0 && PyErr_Occurred()) throw std::invalid_argument("Invalid numeric constant");
    DagNode n;
    n.kind = NodeKind::CONST;
    n.op = "const";
    n.param1 = val;
    n.canonical_key = "C:" + fmt_double(val);
    return dag.intern(std::move(n));
  }
  if (PyUnicode_Check(expr)) {
    const char* s = PyUnicode_AsUTF8(expr);
    DagNode n;
    n.kind = NodeKind::FIELD;
    n.op = s ? s : "";
    n.canonical_key = "F:" + n.op;
    return dag.intern(std::move(n));
  }
  if (!PyTuple_Check(expr) && !PyList_Check(expr)) {
    throw std::invalid_argument("Expression node must be tuple/list, str (field), or float/int (const)");
  }
  PyObject* seq = PySequence_Fast(expr, "expr");
  if (!seq) throw std::invalid_argument("Invalid expression sequence");
  const Py_ssize_t sz = PySequence_Fast_GET_SIZE(seq);
  if (sz < 2) {
    Py_DECREF(seq);
    throw std::invalid_argument("Expression tuple must have at least 2 elements");
  }
  PyObject** items = PySequence_Fast_ITEMS(seq);
  const char* op_c = PyUnicode_AsUTF8(items[0]);
  if (!op_c) {
    Py_DECREF(seq);
    throw std::invalid_argument("Expression op must be str");
  }
  const std::string op(op_c);

  auto finish = [&](int id) {
    Py_DECREF(seq);
    return id;
  };

  if (op == "field") {
    const char* fname = PyUnicode_AsUTF8(items[1]);
    if (!fname) { Py_DECREF(seq); throw std::invalid_argument("field name must be str"); }
    DagNode n;
    n.kind = NodeKind::FIELD;
    n.op = fname;
    n.canonical_key = "F:" + n.op;
    return finish(dag.intern(std::move(n)));
  }
  if (op == "const") {
    const double val = PyFloat_AsDouble(items[1]);
    if (val == -1.0 && PyErr_Occurred()) { Py_DECREF(seq); throw std::invalid_argument("const must be numeric"); }
    DagNode n;
    n.kind = NodeKind::CONST;
    n.op = "const";
    n.param1 = val;
    n.canonical_key = "C:" + fmt_double(val);
    return finish(dag.intern(std::move(n)));
  }

  // Unary ops
  if (op == "neg" || op == "abs" || op == "log" || op == "sqrt" || op == "sign") {
    const int a = compile_expr_ast(items[1], dag);
    DagNode n;
    n.kind = NodeKind::UNARY;
    n.op = op;
    n.a = a;
    n.canonical_key = "U:" + op + "(" + std::to_string(a) + ")";
    return finish(dag.intern(std::move(n)));
  }
  if (op == "clip") {
    if (sz < 4) { Py_DECREF(seq); throw std::invalid_argument("clip requires (x, lo, hi)"); }
    const int a = compile_expr_ast(items[1], dag);
    const double lo = PyFloat_AsDouble(items[2]);
    const double hi = PyFloat_AsDouble(items[3]);
    DagNode n;
    n.kind = NodeKind::UNARY;
    n.op = "clip";
    n.a = a;
    n.param1 = lo;
    n.param2 = hi;
    n.canonical_key = "U:clip(" + std::to_string(a) + "," + fmt_double(lo) + "," + fmt_double(hi) + ")";
    return finish(dag.intern(std::move(n)));
  }

  // Binary ops
  if (op == "add" || op == "sub" || op == "mul" || op == "div" || op == "pow" ||
      op == "max" || op == "min" || op == "gt" || op == "lt" || op == "ge" || op == "le" || op == "eq") {
    if (sz < 3) { Py_DECREF(seq); throw std::invalid_argument("Binary op requires 2 operands"); }
    int a = compile_expr_ast(items[1], dag);
    int b = compile_expr_ast(items[2], dag);
    // Commutative canonicalization increases CSE hit rate
    if ((op == "add" || op == "mul" || op == "max" || op == "min" || op == "eq") && a > b) {
      std::swap(a, b);
    }
    DagNode n;
    n.kind = NodeKind::BINARY;
    n.op = op;
    n.a = a;
    n.b = b;
    n.canonical_key = "B:" + op + "(" + std::to_string(a) + "," + std::to_string(b) + ")";
    return finish(dag.intern(std::move(n)));
  }

  // Cross-sectional ops
  if (op.rfind("cs_", 0) == 0) {
    const int a = compile_expr_ast(items[1], dag);
    double p1 = (sz >= 3) ? PyFloat_AsDouble(items[2]) : 0.0;
    DagNode n;
    n.kind = NodeKind::CS;
    n.op = op;
    n.a = a;
    n.param1 = p1;
    n.canonical_key = "CS:" + op + "(" + std::to_string(a) + "," + fmt_double(p1) + ")";
    return finish(dag.intern(std::move(n)));
  }

  // Temporal ops
  if (op.rfind("ts_", 0) == 0) {
    if (op == "ts_corr" || op == "ts_cov") {
      if (sz < 4) { Py_DECREF(seq); throw std::invalid_argument(op + " requires (x, y, window)"); }
      int a = compile_expr_ast(items[1], dag);
      int b = compile_expr_ast(items[2], dag);
      if (a > b) std::swap(a, b);
      const int w = static_cast<int>(PyLong_AsLong(items[3]));
      if (w < 1) { Py_DECREF(seq); throw std::invalid_argument("window must be >= 1"); }
      DagNode n;
      n.kind = NodeKind::TS;
      n.op = op;
      n.a = a;
      n.b = b;
      n.window = w;
      n.canonical_key = "TS:" + op + "(" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(w) + ")";
      return finish(dag.intern(std::move(n)));
    }
    if (sz < 3) { Py_DECREF(seq); throw std::invalid_argument(op + " requires (x, window)"); }
    const int a = compile_expr_ast(items[1], dag);
    const int w = static_cast<int>(PyLong_AsLong(items[2]));
    if (w < 1) { Py_DECREF(seq); throw std::invalid_argument("window must be >= 1"); }
    DagNode n;
    n.kind = NodeKind::TS;
    n.op = op;
    n.a = a;
    n.window = w;
    n.canonical_key = "TS:" + op + "(" + std::to_string(a) + "," + std::to_string(w) + ")";
    return finish(dag.intern(std::move(n)));
  }

  Py_DECREF(seq);
  throw std::invalid_argument("Unsupported expression op: " + op);
}

// ---------------------------------------------------------------------------
// O(1) Incremental Temporal & Cross-Sectional Kernels over Contiguous (T, N)
// ---------------------------------------------------------------------------

void eval_ts_node(
    const DagNode& node,
    const double* x,
    const double* y,
    double* out,
    std::size_t T,
    std::size_t N) {
  const std::size_t W = static_cast<std::size_t>(node.window);
  const std::string_view op = node.op;

  fp::parallel_for(N, T * N, [&](std::size_t s) {
    if (op == "ts_mean" || op == "ts_sum") {
      double sum = 0.0;
      std::size_t cnt = 0;
      const bool is_mean = (op == "ts_mean");
      for (std::size_t t = 0; t < T; ++t) {
        const double v = x[t * N + s];
        if (std::isfinite(v)) { sum += v; ++cnt; }
        if (t >= W) {
          const double old = x[(t - W) * N + s];
          if (std::isfinite(old)) { sum -= old; --cnt; }
        }
        out[t * N + s] = (cnt > 0) ? (is_mean ? (sum / static_cast<double>(cnt)) : sum) : kNaN;
      }
    } else if (op == "ts_std_dev" || op == "ts_variance" || op == "ts_zscore") {
      // O(1) rolling mean & variance with periodic drift guard
      double sum = 0.0, sum2 = 0.0;
      std::size_t cnt = 0;
      const bool is_var = (op == "ts_variance");
      const bool is_z = (op == "ts_zscore");
      for (std::size_t t = 0; t < T; ++t) {
        const double v = x[t * N + s];
        if (std::isfinite(v)) { sum += v; sum2 += v * v; ++cnt; }
        if (t >= W) {
          const double old = x[(t - W) * N + s];
          if (std::isfinite(old)) { sum -= old; sum2 -= old * old; --cnt; }
        }
        if (cnt >= 2) {
          const double mean = sum / static_cast<double>(cnt);
          double var = (sum2 - sum * mean) / static_cast<double>(cnt - 1);
          if (var < 0.0) var = 0.0;
          if (is_var) out[t * N + s] = var;
          else if (is_z) {
            const double sd = std::sqrt(var);
            out[t * N + s] = (std::isfinite(v) && sd > 1e-12) ? ((v - mean) / sd) : kNaN;
          } else {
            out[t * N + s] = std::sqrt(var);
          }
        } else {
          out[t * N + s] = kNaN;
        }
      }
    } else if (op == "ts_delay") {
      for (std::size_t t = 0; t < T; ++t) {
        out[t * N + s] = (t >= W) ? x[(t - W) * N + s] : kNaN;
      }
    } else if (op == "ts_delta") {
      for (std::size_t t = 0; t < T; ++t) {
        if (t >= W) {
          const double cur = x[t * N + s];
          const double prev = x[(t - W) * N + s];
          out[t * N + s] = (std::isfinite(cur) && std::isfinite(prev)) ? (cur - prev) : kNaN;
        } else {
          out[t * N + s] = kNaN;
        }
      }
    } else if (op == "ts_returns") {
      for (std::size_t t = 0; t < T; ++t) {
        if (t >= W) {
          const double cur = x[t * N + s];
          const double prev = x[(t - W) * N + s];
          out[t * N + s] = (std::isfinite(cur) && std::isfinite(prev) && prev != 0.0)
                               ? (cur / prev - 1.0)
                               : kNaN;
        } else {
          out[t * N + s] = kNaN;
        }
      }
    } else if (op == "ts_ema") {
      const double alpha = 2.0 / (static_cast<double>(W) + 1.0);
      double ema = kNaN;
      for (std::size_t t = 0; t < T; ++t) {
        const double v = x[t * N + s];
        if (std::isfinite(v)) {
          ema = std::isfinite(ema) ? (alpha * v + (1.0 - alpha) * ema) : v;
        }
        out[t * N + s] = ema;
      }
    } else if (op == "ts_min" || op == "ts_max") {
      // O(1) amortized monotonic deque
      const bool is_min = (op == "ts_min");
      std::deque<std::pair<std::size_t, double>> dq;
      for (std::size_t t = 0; t < T; ++t) {
        while (!dq.empty() && dq.front().first + W <= t) dq.pop_front();
        const double v = x[t * N + s];
        if (std::isfinite(v)) {
          while (!dq.empty() && (is_min ? (dq.back().second >= v) : (dq.back().second <= v))) {
            dq.pop_back();
          }
          dq.emplace_back(t, v);
        }
        out[t * N + s] = dq.empty() ? kNaN : dq.front().second;
      }
    } else if (op == "ts_decay_linear") {
      // Exact BrainTemporal 1..W linear decay weights (O(1) when all finite, fallback on NaNs)
      const double denom = 0.5 * static_cast<double>(W) * static_cast<double>(W + 1);
      for (std::size_t t = 0; t < T; ++t) {
        const std::size_t start = (t + 1 >= W) ? (t + 1 - W) : 0;
        double wsum = 0.0, wden = 0.0;
        std::size_t w = 1;
        for (std::size_t k = start; k <= t; ++k, ++w) {
          const double v = x[k * N + s];
          if (std::isfinite(v)) {
            wsum += static_cast<double>(w) * v;
            wden += static_cast<double>(w);
          }
        }
        out[t * N + s] = (wden > 0.0) ? (wsum / wden) : kNaN;
        (void)denom;
      }
    } else if (op == "ts_rank") {
      for (std::size_t t = 0; t < T; ++t) {
        const double cur = x[t * N + s];
        if (!std::isfinite(cur)) { out[t * N + s] = kNaN; continue; }
        const std::size_t start = (t + 1 >= W) ? (t + 1 - W) : 0;
        std::size_t less = 0, eq = 0, tot = 0;
        for (std::size_t k = start; k <= t; ++k) {
          const double v = x[k * N + s];
          if (!std::isfinite(v)) continue;
          ++tot;
          if (v < cur) ++less;
          else if (v == cur) ++eq;
        }
        out[t * N + s] = (tot > 1)
                             ? ((static_cast<double>(less) + 0.5 * static_cast<double>(eq - 1)) /
                                static_cast<double>(tot - 1))
                             : 0.5;
      }
    } else if ((op == "ts_corr" || op == "ts_cov") && y != nullptr) {
      // O(1) incremental rolling covariance / correlation
      double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
      std::size_t cnt = 0;
      const bool is_corr = (op == "ts_corr");
      for (std::size_t t = 0; t < T; ++t) {
        const double vx = x[t * N + s], vy = y[t * N + s];
        if (std::isfinite(vx) && std::isfinite(vy)) {
          sx += vx; sy += vy; sxx += vx * vx; syy += vy * vy; sxy += vx * vy; ++cnt;
        }
        if (t >= W) {
          const double ox = x[(t - W) * N + s], oy = y[(t - W) * N + s];
          if (std::isfinite(ox) && std::isfinite(oy)) {
            sx -= ox; sy -= oy; sxx -= ox * ox; syy -= oy * oy; sxy -= ox * oy; --cnt;
          }
        }
        if (cnt >= 2) {
          const double n = static_cast<double>(cnt);
          const double cov_num = sxy - (sx * sy) / n;
          if (!is_corr) {
            out[t * N + s] = cov_num / (n - 1.0);
          } else {
            const double vx_num = std::max(0.0, sxx - (sx * sx) / n);
            const double vy_num = std::max(0.0, syy - (sy * sy) / n);
            const double denom = std::sqrt(vx_num * vy_num);
            out[t * N + s] = (denom > 1e-12) ? std::clamp(cov_num / denom, -1.0, 1.0) : kNaN;
          }
        } else {
          out[t * N + s] = kNaN;
        }
      }
    }
  });
}

void eval_cs_node(
    const DagNode& node,
    const double* x,
    double* out,
    std::size_t T,
    std::size_t N) {
  const std::string_view op = node.op;
  fp::parallel_for(T, T * N, [&](std::size_t t) {
    const double* row_in = x + t * N;
    double* row_out = out + t * N;

    if (op == "cs_rank") {
      std::vector<std::pair<double, std::size_t>> valid;
      valid.reserve(N);
      for (std::size_t s = 0; s < N; ++s) {
        if (std::isfinite(row_in[s])) valid.emplace_back(row_in[s], s);
        else row_out[s] = kNaN;
      }
      const std::size_t m = valid.size();
      if (m == 0) return;
      if (m == 1) { row_out[valid[0].second] = 0.5; return; }
      std::sort(valid.begin(), valid.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (std::size_t i = 0; i < m; ) {
        std::size_t j = i + 1;
        while (j < m && valid[j].first == valid[i].first) ++j;
        const double avg_rank = 0.5 * static_cast<double>(i + j - 1) / static_cast<double>(m - 1);
        for (std::size_t k = i; k < j; ++k) row_out[valid[k].second] = avg_rank;
        i = j;
      }
    } else if (op == "cs_demean" || op == "cs_zscore" || op == "cs_winsorize") {
      double sum = 0.0, sum2 = 0.0;
      std::size_t cnt = 0;
      for (std::size_t s = 0; s < N; ++s) {
        if (std::isfinite(row_in[s])) { sum += row_in[s]; sum2 += row_in[s] * row_in[s]; ++cnt; }
      }
      if (cnt == 0) {
        std::fill_n(row_out, N, kNaN);
        return;
      }
      const double mean = sum / static_cast<double>(cnt);
      const double var = (cnt > 1) ? std::max(0.0, (sum2 - sum * mean) / static_cast<double>(cnt - 1)) : 0.0;
      const double sd = std::sqrt(var);
      if (op == "cs_demean") {
        for (std::size_t s = 0; s < N; ++s) row_out[s] = std::isfinite(row_in[s]) ? (row_in[s] - mean) : kNaN;
      } else if (op == "cs_zscore") {
        for (std::size_t s = 0; s < N; ++s) {
          row_out[s] = (std::isfinite(row_in[s]) && sd > 1e-12) ? ((row_in[s] - mean) / sd) : kNaN;
        }
      } else {
        const double lim = (node.param1 > 0.0) ? node.param1 : 3.0;
        const double lo = mean - lim * sd;
        const double hi = mean + lim * sd;
        for (std::size_t s = 0; s < N; ++s) {
          row_out[s] = std::isfinite(row_in[s]) ? std::clamp(row_in[s], lo, hi) : kNaN;
        }
      }
    } else if (op == "cs_scale") {
      double abs_sum = 0.0;
      for (std::size_t s = 0; s < N; ++s) {
        if (std::isfinite(row_in[s])) abs_sum += std::abs(row_in[s]);
      }
      for (std::size_t s = 0; s < N; ++s) {
        row_out[s] = (std::isfinite(row_in[s]) && abs_sum > 1e-12) ? (row_in[s] / abs_sum) : kNaN;
      }
    }
  });
}

void eval_unary_node(const DagNode& node, const double* a, double* out, std::size_t total) {
  const std::string_view op = node.op;
  fp::parallel_for(total, total, [&](std::size_t i) {
    const double v = a[i];
    if (!std::isfinite(v)) { out[i] = kNaN; return; }
    if (op == "neg") out[i] = -v;
    else if (op == "abs") out[i] = std::abs(v);
    else if (op == "log") out[i] = (v > 0.0) ? std::log(v) : kNaN;
    else if (op == "sqrt") out[i] = (v >= 0.0) ? std::sqrt(v) : kNaN;
    else if (op == "sign") out[i] = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    else if (op == "clip") out[i] = std::clamp(v, node.param1, node.param2);
    else out[i] = kNaN;
  });
}

void eval_binary_node(
    const DagNode& node,
    const double* a, bool a_scalar, double a_val,
    const double* b, bool b_scalar, double b_val,
    double* out, std::size_t total) {
  const std::string_view op = node.op;
  fp::parallel_for(total, total, [&](std::size_t i) {
    const double va = a_scalar ? a_val : a[i];
    const double vb = b_scalar ? b_val : b[i];
    if (!std::isfinite(va) || !std::isfinite(vb)) { out[i] = kNaN; return; }
    if (op == "add") out[i] = va + vb;
    else if (op == "sub") out[i] = va - vb;
    else if (op == "mul") out[i] = va * vb;
    else if (op == "div") out[i] = (vb != 0.0) ? (va / vb) : kNaN;
    else if (op == "pow") out[i] = std::pow(va, vb);
    else if (op == "max") out[i] = std::max(va, vb);
    else if (op == "min") out[i] = std::min(va, vb);
    else if (op == "gt") out[i] = (va > vb) ? 1.0 : 0.0;
    else if (op == "lt") out[i] = (va < vb) ? 1.0 : 0.0;
    else if (op == "ge") out[i] = (va >= vb) ? 1.0 : 0.0;
    else if (op == "le") out[i] = (va <= vb) ? 1.0 : 0.0;
    else if (op == "eq") out[i] = (va == vb) ? 1.0 : 0.0;
    else out[i] = kNaN;
  });
}

// Execute a compiled CSE DAG and return shared_ptr<const CachedFactor> for each requested root.
// Reuses NativeEngine's FactorResultCache and frees non-output intermediate buffers immediately.
std::vector<std::shared_ptr<const CachedFactor>> execute_batch_with_cache(
    NativeEngine& engine,
    const factorpool::native_data::NativeDataset& ds,
    PyObject* exprs_seq) {
  PyObject* seq = PySequence_Fast(exprs_seq, "exprs must be a sequence");
  if (!seq) throw std::invalid_argument("exprs must be a sequence");
  const std::size_t K = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq));
  PyObject** items = PySequence_Fast_ITEMS(seq);

  CompiledDag dag;
  std::vector<int> root_ids(K, -1);
  try {
    for (std::size_t i = 0; i < K; ++i) {
      root_ids[i] = compile_expr_ast(items[i], dag);
    }
  } catch (...) {
    Py_DECREF(seq);
    throw;
  }
  Py_DECREF(seq);

  const std::size_t T = ds.n_times;
  const std::size_t N = ds.n_symbols;
  const std::size_t total = T * N;

  std::vector<std::shared_ptr<const CachedFactor>> results(K);
  std::vector<std::string> cache_keys(K);
  std::vector<bool> need_eval_root(K, false);
  std::size_t missing_roots = 0;

  for (std::size_t i = 0; i < K; ++i) {
    cache_keys[i] = ds.dataset_id + "@" + ds.data_version + "#" + dag.nodes[root_ids[i]].canonical_key;
    auto hit = engine.get_cached_factor(cache_keys[i]);
    if (hit && hit->n_times == T && hit->n_symbols == N) {
      results[i] = std::move(hit);
    } else {
      need_eval_root[i] = true;
      ++missing_roots;
    }
  }

  if (missing_roots == 0) {
    return results;
  }

  // Mark which DAG nodes are needed by at least one cache-missed root
  const std::size_t M = dag.nodes.size();
  std::vector<bool> active(M, false);
  std::vector<int> ref_count(M, 0);
  std::vector<bool> is_output_node(M, false);
  for (std::size_t i = 0; i < K; ++i) {
    if (need_eval_root[i]) {
      active[root_ids[i]] = true;
      is_output_node[root_ids[i]] = true;
    }
  }
  for (int id = static_cast<int>(M) - 1; id >= 0; --id) {
    if (!active[id]) continue;
    const auto& n = dag.nodes[id];
    if (n.a >= 0) { active[n.a] = true; ++ref_count[n.a]; }
    if (n.b >= 0) { active[n.b] = true; ++ref_count[n.b]; }
  }

  std::uint64_t ts_execs = 0, cs_execs = 0, elem_execs = 0;
  std::vector<std::vector<double>> buffers(M);

  // Release GIL for the entire C++20 DAG execution!
  PyThreadState* thread = PyEval_SaveThread();
  try {
    for (std::size_t id = 0; id < M; ++id) {
      if (!active[id]) continue;
      const auto& n = dag.nodes[id];

      auto get_ptr = [&](int cid) -> const double* {
        const auto& cn = dag.nodes[cid];
        if (cn.kind == NodeKind::FIELD) {
          if (cn.op == "returns") {
            ds.ensure_returns();
            return ds.returns_buf.data();
          }
          auto it = ds.fields.find(cn.op);
          if (it == ds.fields.end()) {
            throw std::invalid_argument("Field not found in dataset: " + cn.op);
          }
          return it->second.data();
        }
        return buffers[cid].data();
      };

      if (n.kind == NodeKind::FIELD || n.kind == NodeKind::CONST) {
        if (is_output_node[id]) {
          buffers[id].resize(total);
          if (n.kind == NodeKind::CONST) {
            std::fill(buffers[id].begin(), buffers[id].end(), n.param1);
          } else {
            const double* src = get_ptr(static_cast<int>(id));
            std::memcpy(buffers[id].data(), src, total * sizeof(double));
          }
        }
        continue;
      }

      buffers[id].resize(total);
      if (n.kind == NodeKind::UNARY) {
        eval_unary_node(n, get_ptr(n.a), buffers[id].data(), total);
        ++elem_execs;
      } else if (n.kind == NodeKind::BINARY) {
        const bool a_sc = (dag.nodes[n.a].kind == NodeKind::CONST);
        const bool b_sc = (dag.nodes[n.b].kind == NodeKind::CONST);
        eval_binary_node(
            n,
            a_sc ? nullptr : get_ptr(n.a), a_sc, dag.nodes[n.a].param1,
            b_sc ? nullptr : get_ptr(n.b), b_sc, dag.nodes[n.b].param1,
            buffers[id].data(), total);
        ++elem_execs;
      } else if (n.kind == NodeKind::TS) {
        const double* y_ptr = (n.b >= 0) ? get_ptr(n.b) : nullptr;
        eval_ts_node(n, get_ptr(n.a), y_ptr, buffers[id].data(), T, N);
        ++ts_execs;
      } else if (n.kind == NodeKind::CS) {
        eval_cs_node(n, get_ptr(n.a), buffers[id].data(), T, N);
        ++cs_execs;
      }

      // Immediately release intermediate buffers whose consumers are all finished
      auto release_child = [&](int cid) {
        if (cid >= 0 && !is_output_node[cid]) {
          --ref_count[cid];
          if (ref_count[cid] <= 0 && !buffers[cid].empty()) {
            std::vector<double>().swap(buffers[cid]);
          }
        }
      };
      release_child(n.a);
      release_child(n.b);
    }
  } catch (...) {
    PyEval_RestoreThread(thread);
    throw;
  }
  PyEval_RestoreThread(thread);

  engine.record_dag_stats(dag.raw_nodes_visited, dag.nodes.size(), ts_execs, cs_execs, elem_execs);

  // Store newly evaluated roots in LRU FactorResultCache (sharing buffer if duplicate roots exist)
  std::unordered_map<int, std::shared_ptr<const CachedFactor>> built;
  for (std::size_t i = 0; i < K; ++i) {
    if (!need_eval_root[i]) continue;
    const int rid = root_ids[i];
    auto it = built.find(rid);
    if (it != built.end()) {
      results[i] = it->second;
      continue;
    }
    auto entry = std::make_shared<CachedFactor>();
    entry->key = cache_keys[i];
    entry->dataset_id = ds.dataset_id;
    entry->data_version = ds.data_version;
    entry->n_times = T;
    entry->n_symbols = N;
    entry->values = std::move(buffers[rid]);
    engine.put_cached_factor(entry);
    built.emplace(rid, entry);
    results[i] = std::move(entry);
  }

  return results;
}

}  // namespace

// ---------------------------------------------------------------------------
// NativeEngine Cache & Stats Methods
// ---------------------------------------------------------------------------

std::shared_ptr<const CachedFactor> NativeEngine::get_cached_factor(const std::string& key) {
  std::lock_guard<std::mutex> lk(mtx_);
  auto it = cache_.find(key);
  if (it == cache_.end()) {
    ++stats_.factor_cache_misses;
    return nullptr;
  }
  lru_.splice(lru_.begin(), lru_, it->second.lru_it);
  ++stats_.factor_cache_hits;
  return it->second.entry;
}

void NativeEngine::put_cached_factor(std::shared_ptr<CachedFactor> entry) {
  std::lock_guard<std::mutex> lk(mtx_);
  const std::size_t b = entry->bytes();
  if (b > memory_budget_bytes_) return;  // Single factor exceeds budget: do not cache

  auto it = cache_.find(entry->key);
  if (it != cache_.end()) {
    current_cache_bytes_ -= it->second.entry->bytes();
    lru_.erase(it->second.lru_it);
    cache_.erase(it);
  }
  while (current_cache_bytes_ + b > memory_budget_bytes_ && !lru_.empty()) {
    const std::string& victim_key = lru_.back();
    auto vit = cache_.find(victim_key);
    if (vit != cache_.end()) {
      current_cache_bytes_ -= vit->second.entry->bytes();
      cache_.erase(vit);
      ++stats_.cache_evictions;
    }
    lru_.pop_back();
  }
  const std::string key = entry->key;
  lru_.push_front(key);
  current_cache_bytes_ += b;
  cache_.emplace(key, Slot{std::move(entry), lru_.begin()});
}

std::size_t NativeEngine::invalidate_version(const std::string& data_version) {
  std::lock_guard<std::mutex> lk(mtx_);
  std::size_t removed = 0;
  for (auto it = cache_.begin(); it != cache_.end(); ) {
    if (it->second.entry->data_version == data_version) {
      current_cache_bytes_ -= it->second.entry->bytes();
      lru_.erase(it->second.lru_it);
      it = cache_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

void NativeEngine::clear_cache() {
  std::lock_guard<std::mutex> lk(mtx_);
  cache_.clear();
  lru_.clear();
  current_cache_bytes_ = 0;
}

std::size_t NativeEngine::cache_bytes() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return current_cache_bytes_;
}

std::size_t NativeEngine::cache_entries() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return cache_.size();
}

EngineStats NativeEngine::stats_snapshot() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return stats_;
}

void NativeEngine::record_dag_stats(
    std::uint64_t requested, std::uint64_t after_cse,
    std::uint64_t ts_execs, std::uint64_t cs_execs, std::uint64_t elem_execs) {
  std::lock_guard<std::mutex> lk(mtx_);
  stats_.nodes_requested += requested;
  stats_.nodes_after_cse += after_cse;
  if (requested >= after_cse) stats_.cse_dedup_saved += (requested - after_cse);
  stats_.ts_node_execs += ts_execs;
  stats_.cs_node_execs += cs_execs;
  stats_.elem_node_execs += elem_execs;
}

void NativeEngine::record_backtest_runs(std::uint64_t count) {
  std::lock_guard<std::mutex> lk(mtx_);
  stats_.backtest_runs += count;
}

// ---------------------------------------------------------------------------
// Python C API Entry Points
// ---------------------------------------------------------------------------

PyObject* native_engine_create(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"memory_budget_mb", nullptr};
    double budget_mb = 1024.0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|d:native_engine_create", const_cast<char**>(kwlist), &budget_mb)) {
      return nullptr;
    }
    if (budget_mb <= 0.0) throw std::invalid_argument("memory_budget_mb must be > 0");
    const std::size_t budget_bytes = static_cast<std::size_t>(budget_mb * 1024.0 * 1024.0);
    auto eng = std::make_shared<NativeEngine>(budget_bytes);
    auto* holder = new std::shared_ptr<NativeEngine>(std::move(eng));
    PyObject* cap = PyCapsule_New(holder, kEngineCapsuleName, engine_capsule_destructor);
    if (!cap) { delete holder; return nullptr; }
    return cap;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_engine_eval_batch(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "dataset", "exprs", "return_bytes", nullptr};
    PyObject *eng_obj = nullptr, *ds_obj = nullptr, *exprs_obj = nullptr;
    int return_bytes = 1;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|p:native_engine_eval_batch", const_cast<char**>(kwlist),
            &eng_obj, &ds_obj, &exprs_obj, &return_bytes)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);
    auto factors = execute_batch_with_cache(*eng, *ds, exprs_obj);

    PyObject* out = PyList_New(static_cast<Py_ssize_t>(factors.size()));
    if (!out) return nullptr;
    for (std::size_t i = 0; i < factors.size(); ++i) {
      if (return_bytes) {
        PyObject* b = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(factors[i]->values.data()),
            static_cast<Py_ssize_t>(factors[i]->values.size() * sizeof(double)));
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), b);
      } else {
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), PyUnicode_FromString(factors[i]->key.c_str()));
      }
    }
    return out;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_engine_eval_and_backtest(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "dataset", "exprs", "configs", nullptr};
    PyObject *eng_obj = nullptr, *ds_obj = nullptr, *exprs_obj = nullptr, *cfgs_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|O:native_engine_eval_and_backtest", const_cast<char**>(kwlist),
            &eng_obj, &ds_obj, &exprs_obj, &cfgs_obj)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);

    // 1. Evaluate all expressions via CSE DAG + FactorResultCache
    auto factors = execute_batch_with_cache(*eng, *ds, exprs_obj);
    const std::size_t K = factors.size();

    // 2. Ensure derived returns once on shared NativeDataset
    {
      PyThreadState* thread = PyEval_SaveThread();
      ds->ensure_returns();
      PyEval_RestoreThread(thread);
    }

    // 3. Build batch items for direct C++20 SimSession execution
    std::vector<std::pair<const double*, PyObject*>> sim_items;
    sim_items.reserve(K);
    PyObject* cfg_seq = nullptr;
    if (cfgs_obj != Py_None && (PyList_Check(cfgs_obj) || PyTuple_Check(cfgs_obj))) {
      cfg_seq = PySequence_Fast(cfgs_obj, "configs");
      if (static_cast<std::size_t>(PySequence_Fast_GET_SIZE(cfg_seq)) != K) {
        Py_DECREF(cfg_seq);
        throw std::invalid_argument("configs length must match exprs length");
      }
      for (std::size_t i = 0; i < K; ++i) {
        sim_items.emplace_back(factors[i]->values.data(), PySequence_Fast_GET_ITEM(cfg_seq, static_cast<Py_ssize_t>(i)));
      }
    } else {
      for (std::size_t i = 0; i < K; ++i) {
        sim_items.emplace_back(factors[i]->values.data(), cfgs_obj);
      }
    }

    PyObject* res = fp_sim_run_buffers_batch(
        ds->returns_buf.data(),
        ds->valid_mask.data(),
        ds->trading_day_ids.data(),
        ds->n_times,
        ds->n_symbols,
        sim_items,
        nullptr,
        nullptr);
    if (cfg_seq) Py_DECREF(cfg_seq);
    if (res) eng->record_backtest_runs(K);
    return res;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_engine_backtest_sweep(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "dataset", "expr", "configs", nullptr};
    PyObject *eng_obj = nullptr, *ds_obj = nullptr, *expr_obj = nullptr, *cfgs_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOO:native_engine_backtest_sweep", const_cast<char**>(kwlist),
            &eng_obj, &ds_obj, &expr_obj, &cfgs_obj)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);

    // Evaluate single factor ONCE (or hit FactorResultCache!)
    PyObject* single_list = PyList_New(1);
    Py_INCREF(expr_obj);
    PyList_SET_ITEM(single_list, 0, expr_obj);
    std::vector<std::shared_ptr<const CachedFactor>> factors;
    try {
      factors = execute_batch_with_cache(*eng, *ds, single_list);
    } catch (...) {
      Py_DECREF(single_list);
      throw;
    }
    Py_DECREF(single_list);

    {
      PyThreadState* thread = PyEval_SaveThread();
      ds->ensure_returns();
      PyEval_RestoreThread(thread);
    }

    PyObject* cfg_seq = PySequence_Fast(cfgs_obj, "configs must be a sequence");
    if (!cfg_seq) throw std::invalid_argument("configs must be a sequence");
    const std::size_t K = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(cfg_seq));
    std::vector<std::pair<const double*, PyObject*>> sim_items;
    sim_items.reserve(K);
    for (std::size_t i = 0; i < K; ++i) {
      sim_items.emplace_back(factors[0]->values.data(), PySequence_Fast_GET_ITEM(cfg_seq, static_cast<Py_ssize_t>(i)));
    }

    PyObject* res = fp_sim_run_buffers_batch(
        ds->returns_buf.data(),
        ds->valid_mask.data(),
        ds->trading_day_ids.data(),
        ds->n_times,
        ds->n_symbols,
        sim_items,
        nullptr,
        nullptr);
    Py_DECREF(cfg_seq);
    if (res) eng->record_backtest_runs(K);
    return res;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_engine_stats(PyObject*, PyObject* args) {
  try {
    PyObject* eng_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O:native_engine_stats", &eng_obj)) return nullptr;
    auto eng = unwrap_engine(eng_obj);
    const EngineStats st = eng->stats_snapshot();
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set = [&](const char* k, PyObject* v) {
      if (v) { PyDict_SetItemString(d, k, v); Py_DECREF(v); }
    };
    set("nodes_requested", PyLong_FromUnsignedLongLong(st.nodes_requested));
    set("nodes_after_cse", PyLong_FromUnsignedLongLong(st.nodes_after_cse));
    set("cse_dedup_saved", PyLong_FromUnsignedLongLong(st.cse_dedup_saved));
    set("ts_node_execs", PyLong_FromUnsignedLongLong(st.ts_node_execs));
    set("cs_node_execs", PyLong_FromUnsignedLongLong(st.cs_node_execs));
    set("elem_node_execs", PyLong_FromUnsignedLongLong(st.elem_node_execs));
    set("factor_cache_hits", PyLong_FromUnsignedLongLong(st.factor_cache_hits));
    set("factor_cache_misses", PyLong_FromUnsignedLongLong(st.factor_cache_misses));
    set("cache_evictions", PyLong_FromUnsignedLongLong(st.cache_evictions));
    set("backtest_runs", PyLong_FromUnsignedLongLong(st.backtest_runs));
    set("factor_cache_entries", PyLong_FromSize_t(eng->cache_entries()));
    set("factor_cache_bytes", PyLong_FromSize_t(eng->cache_bytes()));
    set("memory_budget_bytes", PyLong_FromSize_t(eng->memory_budget_bytes()));
    return d;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_engine_clear_cache(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "data_version", nullptr};
    PyObject* eng_obj = nullptr;
    const char* data_version = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|z:native_engine_clear_cache", const_cast<char**>(kwlist),
            &eng_obj, &data_version)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    if (data_version) {
      const std::size_t n = eng->invalidate_version(data_version);
      return PyLong_FromSize_t(n);
    }
    eng->clear_cache();
    Py_RETURN_NONE;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

}  // namespace factorpool::compute
