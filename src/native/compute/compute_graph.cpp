#include "compute_graph.hpp"
#include "../brain_cross.hpp"
#include "../brain_temporal.hpp"
#include "../parallel.hpp"
#include "../sim_engine.hpp"
#include "../unified_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace factorpool::compute {

namespace {

namespace kern = factorpool::kernels;
namespace ops = factorpool::operators;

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
// DAG Node Representation & Structural Global CSE Compiler
//
// Design invariant:
// - local_id (int index in CompiledDag::nodes) is strictly DAG-local.
// - global_expr_key is recursively built from child global_expr_key strings
//   (NEVER from local_id) with commutative children ordered lexicographically
//   by global_expr_key. Thus identical expressions compiled in any order or
//   across separate DAGs produce the exact same global_expr_key, and distinct
//   expressions (e.g. ts_mean(close,20) vs ts_mean(open,20)) NEVER collide.
// ---------------------------------------------------------------------------

enum class NodeKind { FIELD, CONST, UNARY, BINARY, TERNARY, TS, CS };

struct DagNode {
  NodeKind kind = NodeKind::FIELD;
  std::string op;           // Canonical op name (or field name for FIELD)
  int a = -1;
  int b = -1;
  int c = -1;
  int window = 0;
  int ddof = 0;
  int rettype = 0;
  int lag = 0;
  double param1 = 0.0;      // const value, lo, constant, std_limit, scale_target, ascending flag
  double param2 = 0.0;      // hi, hump
  std::string str_param;    // driver ("gaussian", "uniform", "cauchy"), etc.
  std::string global_expr_key;
};

struct CompiledDag {
  std::vector<DagNode> nodes;
  std::unordered_map<std::string, int> key_to_id;
  std::uint64_t raw_nodes_visited = 0;

  int intern(DagNode node) {
    ++raw_nodes_visited;
    auto it = key_to_id.find(node.global_expr_key);
    if (it != key_to_id.end()) {
      return it->second;
    }
    const int id = static_cast<int>(nodes.size());
    key_to_id.emplace(node.global_expr_key, id);
    nodes.push_back(std::move(node));
    return id;
  }
};

std::string fmt_double(double v) {
  if (std::isnan(v)) return "nan";
  if (v == 0.0) return "0";  // normalize -0.0 to 0
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return std::string(buf);
}

std::string canonical_op_name(const std::string& op) {
  if (op == "reverse" || op == "neg") return "neg";
  if (op == "subtract" || op == "sub") return "sub";
  if (op == "multiply" || op == "mul") return "mul";
  if (op == "divide" || op == "div") return "div";
  if (op == "power" || op == "pow") return "pow";
  if (op == "less" || op == "lt") return "lt";
  if (op == "less_than_equal" || op == "le") return "le";
  if (op == "equal" || op == "eq") return "eq";
  if (op == "greater" || op == "gt") return "gt";
  if (op == "greater_than_equal" || op == "ge") return "ge";
  if (op == "not_equal" || op == "ne") return "ne";
  if (op == "where" || op == "if_else") return "if_else";
  if (op == "ts_std" || op == "ts_std_dev") return "ts_std_dev";
  if (op == "ts_var" || op == "ts_variance") return "ts_variance";
  if (op == "ts_cov" || op == "ts_covariance" || op == "covariance" || op == "cov") return "ts_covariance";
  if (op == "corr" || op == "ts_corr") return "ts_corr";
  if (op == "regression" || op == "ts_regression") return "ts_regression";
  if (op == "rank" || op == "cs_rank") return "cs_rank";
  if (op == "demean" || op == "cs_demean") return "cs_demean";
  if (op == "zscore" || op == "cs_zscore") return "cs_zscore";
  if (op == "scale" || op == "cs_scale") return "cs_scale";
  if (op == "winsorize" || op == "cs_winsorize") return "cs_winsorize";
  return op;
}

bool is_unary_op(const std::string& cop) {
  return cop == "neg" || cop == "abs" || cop == "log" || cop == "sqrt" ||
         cop == "sign" || cop == "inverse" || cop == "not" || cop == "is_nan";
}

bool is_binary_op(const std::string& cop) {
  return cop == "add" || cop == "sub" || cop == "mul" || cop == "div" ||
         cop == "pow" || cop == "signed_power" || cop == "max" || cop == "min" ||
         cop == "gt" || cop == "lt" || cop == "ge" || cop == "le" ||
         cop == "eq" || cop == "ne" || cop == "and" || cop == "or";
}

bool is_commutative_binary(const std::string& cop) {
  return cop == "add" || cop == "mul" || cop == "max" || cop == "min" ||
         cop == "eq" || cop == "ne" || cop == "and" || cop == "or";
}

bool is_fast_cs_op(const std::string& cop) {
  return cop == "cs_rank" || cop == "cs_demean" || cop == "cs_zscore" ||
         cop == "cs_scale" || cop == "cs_winsorize";
}

double parse_py_double(PyObject* obj, const char* label) {
  const double v = PyFloat_AsDouble(obj);
  if (v == -1.0 && PyErr_Occurred()) {
    throw std::invalid_argument(std::string("Invalid numeric parameter: ") + label);
  }
  return v;
}

int parse_py_int(PyObject* obj, const char* label) {
  const long v = PyLong_AsLong(obj);
  if (v == -1 && PyErr_Occurred()) {
    throw std::invalid_argument(std::string("Invalid integer parameter: ") + label);
  }
  return static_cast<int>(v);
}

int compile_expr_ast(PyObject* expr, CompiledDag& dag) {
  if (PyFloat_Check(expr) || PyLong_Check(expr)) {
    const double val = parse_py_double(expr, "const");
    DagNode n;
    n.kind = NodeKind::CONST;
    n.op = "const";
    n.param1 = val;
    n.global_expr_key = "C:" + fmt_double(val);
    return dag.intern(std::move(n));
  }
  if (PyUnicode_Check(expr)) {
    const char* s = PyUnicode_AsUTF8(expr);
    DagNode n;
    n.kind = NodeKind::FIELD;
    n.op = s ? s : "";
    n.global_expr_key = "F:" + n.op;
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
  const std::string raw_op(op_c);
  const std::string cop = canonical_op_name(raw_op);

  struct SeqGuard {
    PyObject* p;
    ~SeqGuard() { Py_DECREF(p); }
  } guard{seq};

  if (cop == "field") {
    const char* fname = PyUnicode_AsUTF8(items[1]);
    if (!fname) throw std::invalid_argument("field name must be str");
    DagNode n;
    n.kind = NodeKind::FIELD;
    n.op = fname;
    n.global_expr_key = "F:" + n.op;
    return dag.intern(std::move(n));
  }
  if (cop == "const") {
    const double val = parse_py_double(items[1], "const");
    DagNode n;
    n.kind = NodeKind::CONST;
    n.op = "const";
    n.param1 = val;
    n.global_expr_key = "C:" + fmt_double(val);
    return dag.intern(std::move(n));
  }

  // Unary elementwise ops
  if (is_unary_op(cop)) {
    const int a = compile_expr_ast(items[1], dag);
    DagNode n;
    n.kind = NodeKind::UNARY;
    n.op = cop;
    n.a = a;
    n.global_expr_key = "U:" + cop + "(" + dag.nodes[a].global_expr_key + ")";
    return dag.intern(std::move(n));
  }

  // Ternary elementwise ops: clip(x, lo, hi) and if_else/where(cond, a, b)
  if (cop == "clip" || cop == "if_else") {
    if (sz < 4) throw std::invalid_argument(cop + " requires 3 operands");
    const int a = compile_expr_ast(items[1], dag);
    const int b = compile_expr_ast(items[2], dag);
    const int c = compile_expr_ast(items[3], dag);
    DagNode n;
    n.kind = NodeKind::TERNARY;
    n.op = cop;
    n.a = a;
    n.b = b;
    n.c = c;
    n.global_expr_key = "T:" + cop + "(" + dag.nodes[a].global_expr_key + "," +
                        dag.nodes[b].global_expr_key + "," + dag.nodes[c].global_expr_key + ")";
    return dag.intern(std::move(n));
  }

  // Binary elementwise ops
  if (is_binary_op(cop)) {
    if (sz < 3) throw std::invalid_argument("Binary op " + cop + " requires 2 operands");
    int a = compile_expr_ast(items[1], dag);
    int b = compile_expr_ast(items[2], dag);
    if (is_commutative_binary(cop) &&
        dag.nodes[a].global_expr_key > dag.nodes[b].global_expr_key) {
      std::swap(a, b);
    }
    DagNode n;
    n.kind = NodeKind::BINARY;
    n.op = cop;
    n.a = a;
    n.b = b;
    n.global_expr_key = "B:" + cop + "(" + dag.nodes[a].global_expr_key + "," +
                        dag.nodes[b].global_expr_key + ")";
    return dag.intern(std::move(n));
  }

  // Fast cross-sectional ops (single source of truth: factorpool::kernels::cs_*)
  if (is_fast_cs_op(cop)) {
    const int a = compile_expr_ast(items[1], dag);
    DagNode n;
    n.kind = NodeKind::CS;
    n.op = cop;
    n.a = a;
    if (cop == "cs_rank") {
      // optional ascending flag (default 1.0 = true)
      n.param1 = (sz >= 3) ? (PyObject_IsTrue(items[2]) ? 1.0 : 0.0) : 1.0;
      n.global_expr_key = "CS:cs_rank(" + dag.nodes[a].global_expr_key + ";asc=" +
                          (n.param1 != 0.0 ? "1" : "0") + ")";
    } else if (cop == "cs_zscore") {
      n.ddof = (sz >= 3) ? parse_py_int(items[2], "ddof") : 0;
      n.global_expr_key = "CS:cs_zscore(" + dag.nodes[a].global_expr_key + ";ddof=" +
                          std::to_string(n.ddof) + ")";
    } else if (cop == "cs_scale") {
      n.param1 = (sz >= 3) ? parse_py_double(items[2], "scale_target") : 1.0;
      n.global_expr_key = "CS:cs_scale(" + dag.nodes[a].global_expr_key + ";s=" +
                          fmt_double(n.param1) + ")";
    } else if (cop == "cs_winsorize") {
      n.param1 = (sz >= 3) ? parse_py_double(items[2], "std_limit") : 4.0;
      n.global_expr_key = "CS:cs_winsorize(" + dag.nodes[a].global_expr_key + ";lim=" +
                          fmt_double(n.param1) + ")";
    } else {
      n.global_expr_key = "CS:" + cop + "(" + dag.nodes[a].global_expr_key + ")";
    }
    return dag.intern(std::move(n));
  }

  // Fast paired temporal ops (single source of truth: FastPairedRollingNode)
  kern::FastPairedOp paired_op;
  if (kern::parse_fast_paired_op(cop, paired_op)) {
    if (sz < 4) throw std::invalid_argument(cop + " requires (x, y, window[, rettype[, lag]])");
    int a = compile_expr_ast(items[1], dag);
    int b = compile_expr_ast(items[2], dag);
    const int w = parse_py_int(items[3], "window");
    if (w < 1) throw std::invalid_argument("window must be >= 1");
    int rettype = (sz >= 5) ? parse_py_int(items[4], "rettype") : 0;
    int lag = (sz >= 6) ? parse_py_int(items[5], "lag") : 0;
    // ts_corr and ts_covariance are symmetric in (x, y)
    if ((cop == "ts_corr" || cop == "ts_covariance") &&
        dag.nodes[a].global_expr_key > dag.nodes[b].global_expr_key) {
      std::swap(a, b);
    }
    DagNode n;
    n.kind = NodeKind::TS;
    n.op = cop;
    n.a = a;
    n.b = b;
    n.window = w;
    n.rettype = rettype;
    n.lag = lag;
    n.global_expr_key = "TS:" + cop + "(" + dag.nodes[a].global_expr_key + "," +
                        dag.nodes[b].global_expr_key + ";w=" + std::to_string(w) +
                        ";rt=" + std::to_string(rettype) + ";lag=" + std::to_string(lag) + ")";
    return dag.intern(std::move(n));
  }

  // Fast single-input temporal ops (single source of truth: FastRollingNode)
  kern::FastRollOp roll_op;
  if (kern::parse_fast_roll_op(cop, roll_op)) {
    if (sz < 3) throw std::invalid_argument(cop + " requires (x, window)");
    const int a = compile_expr_ast(items[1], dag);
    const int w = parse_py_int(items[2], "window");
    if (w < 1) throw std::invalid_argument("window must be >= 1");
    DagNode n;
    n.kind = NodeKind::TS;
    n.op = cop;
    n.a = a;
    n.window = w;
    n.ddof = 0;
    n.param1 = 0.0;
    n.str_param = "gaussian";
    if (cop == "ts_std_dev" || cop == "ts_variance" || cop == "ts_zscore") {
      if (sz >= 4) n.ddof = parse_py_int(items[3], "ddof");
      n.global_expr_key = "TS:" + cop + "(" + dag.nodes[a].global_expr_key +
                          ";w=" + std::to_string(w) + ";ddof=" + std::to_string(n.ddof) + ")";
    } else if (cop == "ts_rank") {
      if (sz >= 4) n.param1 = parse_py_double(items[3], "constant");
      n.global_expr_key = "TS:ts_rank(" + dag.nodes[a].global_expr_key +
                          ";w=" + std::to_string(w) + ";c=" + fmt_double(n.param1) + ")";
    } else if (cop == "ts_quantile") {
      if (sz >= 4 && PyUnicode_Check(items[3])) {
        n.str_param = PyUnicode_AsUTF8(items[3]);
      }
      n.global_expr_key = "TS:ts_quantile(" + dag.nodes[a].global_expr_key +
                          ";w=" + std::to_string(w) + ";drv=" + n.str_param + ")";
    } else {
      n.global_expr_key = "TS:" + cop + "(" + dag.nodes[a].global_expr_key +
                          ";w=" + std::to_string(w) + ")";
    }
    return dag.intern(std::move(n));
  }

  // Remaining BrainTemporal operators (ts_product, ts_scale, ts_kurtosis, ts_skewness, etc.)
  if (ops::is_brain_temporal(cop)) {
    const int a = compile_expr_ast(items[1], dag);
    const int w = (sz >= 3) ? parse_py_int(items[2], "window") : 1;
    if (w < 1) throw std::invalid_argument("window must be >= 1");
    DagNode n;
    n.kind = NodeKind::TS;
    n.op = cop;
    n.a = a;
    n.window = w;
    n.param1 = (sz >= 4 && (PyFloat_Check(items[3]) || PyLong_Check(items[3])))
                   ? parse_py_double(items[3], "param1")
                   : 0.0;
    n.global_expr_key = "BT:" + cop + "(" + dag.nodes[a].global_expr_key +
                        ";w=" + std::to_string(w) + ";p1=" + fmt_double(n.param1) + ")";
    return dag.intern(std::move(n));
  }

  // Remaining BrainCross operators (group_*, normalize, quantile, bucket, vec_*)
  if (ops::BrainCross::supports(cop)) {
    const int a = compile_expr_ast(items[1], dag);
    int b = -1;
    if (sz >= 3 && (cop.rfind("group_", 0) == 0)) {
      b = compile_expr_ast(items[2], dag);
    }
    DagNode n;
    n.kind = NodeKind::CS;
    n.op = cop;
    n.a = a;
    n.b = b;
    n.global_expr_key = "BC:" + cop + "(" + dag.nodes[a].global_expr_key +
                        (b >= 0 ? ("," + dag.nodes[b].global_expr_key) : "") + ")";
    return dag.intern(std::move(n));
  }

  throw std::invalid_argument("Unsupported expression op: " + raw_op);
}

// ---------------------------------------------------------------------------
// Unified Single-Source-of-Truth Node Dispatch
// (100% delegates to factorpool::kernels, BrainTemporal, and BrainCross)
// ---------------------------------------------------------------------------

void dispatch_ts_node(
    const DagNode& node,
    const factorpool::native_data::NativeDataset& ds,
    const double* x, bool x_scalar, double x_val,
    const double* y, bool y_scalar, double y_val,
    double* out) {
  const std::size_t T = ds.n_times;
  const std::size_t N = ds.n_symbols;

  kern::FastPairedOp paired_op;
  if (kern::parse_fast_paired_op(node.op, paired_op) && node.lag == 0) {
    kern::FastPairedRollingNode kernel(
        paired_op, static_cast<std::size_t>(node.window), node.rettype, N);
    for (std::size_t t = 0; t < T; ++t) {
      const kern::DoubleSpan sx = x_scalar ? kern::DoubleSpan(x_val) : kern::DoubleSpan(x + t * N, N);
      const kern::DoubleSpan sy = y_scalar ? kern::DoubleSpan(y_val) : kern::DoubleSpan(y + t * N, N);
      kernel.update_into(sx, sy, out + t * N);
    }
    return;
  }

  kern::FastRollOp roll_op;
  if (kern::parse_fast_roll_op(node.op, roll_op)) {
    kern::FastRollingNode kernel(
        roll_op, static_cast<std::size_t>(node.window), node.ddof, N,
        node.param1, node.str_param);
    for (std::size_t t = 0; t < T; ++t) {
      const kern::DoubleSpan sx = x_scalar ? kern::DoubleSpan(x_val) : kern::DoubleSpan(x + t * N, N);
      kernel.update_into(sx, out + t * N);
    }
    return;
  }

  if (ops::is_brain_temporal(node.op)) {
    ops::BrainTemporalSpec spec;
    spec.op = node.op;
    spec.period = static_cast<std::size_t>(std::max(1, node.window));
    spec.k = static_cast<std::size_t>(std::max(1, node.window));
    spec.lag = static_cast<std::size_t>(std::max(0, node.lag));
    spec.rettype = node.rettype;
    spec.ddof = node.ddof;
    spec.constant = node.param1;
    if (node.op == "hump" && node.param1 > 0.0) spec.hump = node.param1;
    if (!node.str_param.empty()) spec.driver = node.str_param;
    ops::BrainTemporal bt(spec);
    bt.set_axis(ds.symbols);

    const std::size_t nargs = (node.b >= 0) ? 2 : 1;
    std::vector<std::vector<double>> args(nargs, std::vector<double>(N, kNaN));
    std::vector<std::vector<std::uint8_t>> ready(nargs, std::vector<std::uint8_t>(N, 1));
    std::vector<std::uint8_t> present(N, 1);

    for (std::size_t t = 0; t < T; ++t) {
      const std::int64_t ts = (t < ds.timestamps.size()) ? ds.timestamps[t] : static_cast<std::int64_t>(t);
      for (std::size_t s = 0; s < N; ++s) {
        args[0][s] = x_scalar ? x_val : x[t * N + s];
        if (nargs == 2) {
          args[1][s] = y_scalar ? y_val : y[t * N + s];
        }
      }
      auto res = bt.update(ts, args, ready, present);
      for (std::size_t s = 0; s < N; ++s) {
        out[t * N + s] = (s < res.values.size()) ? res.values[s] : kNaN;
      }
    }
    return;
  }

  throw std::invalid_argument("Unsupported temporal op in ComputeGraph: " + node.op);
}

void dispatch_cs_node(
    const DagNode& node,
    const factorpool::native_data::NativeDataset& ds,
    const double* x, bool x_scalar, double x_val,
    const double* g, bool g_scalar, double g_val,
    double* out) {
  const std::size_t T = ds.n_times;
  const std::size_t N = ds.n_symbols;

  if (is_fast_cs_op(node.op)) {
    fp::parallel_for(T, T * N, [&](std::size_t t) {
      const kern::DoubleSpan sx = x_scalar ? kern::DoubleSpan(x_val) : kern::DoubleSpan(x + t * N, N);
      double* row_out = out + t * N;
      if (node.op == "cs_rank") {
        std::vector<std::size_t> scratch;
        kern::cs_rank(sx, N, node.param1 != 0.0, scratch, row_out);
      } else if (node.op == "cs_demean") {
        kern::cs_demean(sx, N, row_out);
      } else if (node.op == "cs_zscore") {
        kern::cs_zscore(sx, N, node.ddof, row_out);
      } else if (node.op == "cs_scale") {
        kern::cs_scale(sx, N, node.param1, row_out);
      } else if (node.op == "cs_winsorize") {
        kern::cs_winsorize(sx, N, node.param1, row_out);
      }
    });
    return;
  }

  if (ops::BrainCross::supports(node.op)) {
    ops::BrainCrossSpec spec;
    spec.op = node.op;
    ops::BrainCross bc(spec);
    bc.set_axis(ds.symbols);

    const std::size_t nargs = (node.b >= 0) ? 2 : 1;
    std::vector<std::vector<double>> args(nargs, std::vector<double>(N, kNaN));
    std::vector<std::vector<std::uint8_t>> ready(nargs, std::vector<std::uint8_t>(N, 1));
    std::vector<std::uint8_t> present(N, 1);

    for (std::size_t t = 0; t < T; ++t) {
      const std::int64_t ts = (t < ds.timestamps.size()) ? ds.timestamps[t] : static_cast<std::int64_t>(t);
      for (std::size_t s = 0; s < N; ++s) {
        args[0][s] = x_scalar ? x_val : x[t * N + s];
        if (nargs == 2) {
          args[1][s] = g_scalar ? g_val : g[t * N + s];
        }
      }
      auto res = bc.update(ts, args, ready, present);
      for (std::size_t s = 0; s < N; ++s) {
        out[t * N + s] = (s < res.values.size()) ? res.values[s] : kNaN;
      }
    }
    return;
  }

  throw std::invalid_argument("Unsupported cross-sectional op in ComputeGraph: " + node.op);
}

// Execute a compiled CSE DAG and return shared_ptr<const CachedFactor> for each requested root.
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
  const std::string ctx_fp = ds.context_fingerprint();

  std::vector<std::shared_ptr<const CachedFactor>> results(K);
  std::vector<std::string> cache_keys(K);
  std::vector<bool> need_eval_root(K, false);
  std::size_t missing_roots = 0;

  for (std::size_t i = 0; i < K; ++i) {
    cache_keys[i] = ctx_fp + "::" + dag.nodes[root_ids[i]].global_expr_key;
    auto hit = engine.get_cached_factor(cache_keys[i]);
    if (hit && hit->n_times == T && hit->n_symbols == N && hit->context_fingerprint == ctx_fp) {
      results[i] = std::move(hit);
    } else {
      need_eval_root[i] = true;
      ++missing_roots;
    }
  }

  if (missing_roots == 0) {
    return results;
  }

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
    if (n.c >= 0) { active[n.c] = true; ++ref_count[n.c]; }
  }

  std::uint64_t ts_execs = 0, cs_execs = 0, elem_execs = 0;
  std::vector<std::vector<double>> buffers(M);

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

      auto get_span = [&](int cid) -> kern::DoubleSpan {
        const auto& cn = dag.nodes[cid];
        if (cn.kind == NodeKind::CONST) return kern::DoubleSpan(cn.param1);
        return kern::DoubleSpan(get_ptr(cid), total);
      };

      if (n.kind == NodeKind::FIELD || n.kind == NodeKind::CONST) {
        if (is_output_node[id]) {
          buffers[id].resize(total);
          if (n.kind == NodeKind::CONST) {
            std::fill(buffers[id].begin(), buffers[id].end(), n.param1);
          } else {
            const double* src = get_ptr(static_cast<int>(id));
            if (total > 0) std::memcpy(buffers[id].data(), src, total * sizeof(double));
          }
        }
        continue;
      }

      buffers[id].resize(total);
      if (n.kind == NodeKind::UNARY) {
        const kern::DoubleSpan sa = get_span(n.a);
        fp::parallel_for(T, total, [&](std::size_t t) {
          const kern::DoubleSpan row_a = sa.is_scalar
                                             ? sa
                                             : kern::DoubleSpan(sa.data + t * N, N);
          kern::elem_unary(n.op, row_a, N, buffers[id].data() + t * N);
        });
        ++elem_execs;
      } else if (n.kind == NodeKind::BINARY) {
        const kern::DoubleSpan sa = get_span(n.a);
        const kern::DoubleSpan sb = get_span(n.b);
        fp::parallel_for(T, total, [&](std::size_t t) {
          const kern::DoubleSpan row_a = sa.is_scalar ? sa : kern::DoubleSpan(sa.data + t * N, N);
          const kern::DoubleSpan row_b = sb.is_scalar ? sb : kern::DoubleSpan(sb.data + t * N, N);
          kern::elem_binary(n.op, row_a, row_b, N, buffers[id].data() + t * N);
        });
        ++elem_execs;
      } else if (n.kind == NodeKind::TERNARY) {
        const kern::DoubleSpan sa = get_span(n.a);
        const kern::DoubleSpan sb = get_span(n.b);
        const kern::DoubleSpan sc = get_span(n.c);
        fp::parallel_for(T, total, [&](std::size_t t) {
          const kern::DoubleSpan row_a = sa.is_scalar ? sa : kern::DoubleSpan(sa.data + t * N, N);
          const kern::DoubleSpan row_b = sb.is_scalar ? sb : kern::DoubleSpan(sb.data + t * N, N);
          const kern::DoubleSpan row_c = sc.is_scalar ? sc : kern::DoubleSpan(sc.data + t * N, N);
          kern::elem_ternary(n.op, row_a, row_b, row_c, N, buffers[id].data() + t * N);
        });
        ++elem_execs;
      } else if (n.kind == NodeKind::TS) {
        const bool a_sc = (dag.nodes[n.a].kind == NodeKind::CONST);
        const bool b_sc = (n.b >= 0) && (dag.nodes[n.b].kind == NodeKind::CONST);
        dispatch_ts_node(
            n, ds,
            a_sc ? nullptr : get_ptr(n.a), a_sc, dag.nodes[n.a].param1,
            (n.b >= 0 && !b_sc) ? get_ptr(n.b) : nullptr, b_sc, (n.b >= 0) ? dag.nodes[n.b].param1 : 0.0,
            buffers[id].data());
        ++ts_execs;
      } else if (n.kind == NodeKind::CS) {
        const bool a_sc = (dag.nodes[n.a].kind == NodeKind::CONST);
        const bool b_sc = (n.b >= 0) && (dag.nodes[n.b].kind == NodeKind::CONST);
        dispatch_cs_node(
            n, ds,
            a_sc ? nullptr : get_ptr(n.a), a_sc, dag.nodes[n.a].param1,
            (n.b >= 0 && !b_sc) ? get_ptr(n.b) : nullptr, b_sc, (n.b >= 0) ? dag.nodes[n.b].param1 : 0.0,
            buffers[id].data());
        ++cs_execs;
      }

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
      release_child(n.c);
    }
  } catch (...) {
    PyEval_RestoreThread(thread);
    throw;
  }
  PyEval_RestoreThread(thread);

  engine.record_dag_stats(dag.raw_nodes_visited, dag.nodes.size(), ts_execs, cs_execs, elem_execs);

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
    entry->global_expr_key = dag.nodes[rid].global_expr_key;
    entry->context_fingerprint = ctx_fp;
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

void NativeEngine::enforce_global_budget_locked(std::size_t incoming_factor_bytes) {
  while (!lru_.empty()) {
    const std::size_t total =
        datasets_bytes_ + rolling_state_bytes_ + active_task_bytes_ + current_cache_bytes_ + incoming_factor_bytes;
    if (total <= memory_budget_bytes_) break;
    const std::string& victim_key = lru_.back();
    auto vit = cache_.find(victim_key);
    if (vit != cache_.end()) {
      current_cache_bytes_ -= vit->second.entry->bytes();
      cache_.erase(vit);
      ++stats_.cache_evictions;
    }
    lru_.pop_back();
  }
}

void NativeEngine::put_cached_factor(std::shared_ptr<CachedFactor> entry) {
  std::lock_guard<std::mutex> lk(mtx_);
  const std::size_t b = entry->bytes();
  if (b > memory_budget_bytes_) return;

  auto it = cache_.find(entry->key);
  if (it != cache_.end()) {
    current_cache_bytes_ -= it->second.entry->bytes();
    lru_.erase(it->second.lru_it);
    cache_.erase(it);
  }
  enforce_global_budget_locked(b);
  const std::size_t total_after =
      datasets_bytes_ + rolling_state_bytes_ + active_task_bytes_ + current_cache_bytes_ + b;
  if (total_after > memory_budget_bytes_) {
    // Non-evictable tracked memory already occupies budget; do not exceed global budget.
    return;
  }
  const std::string key = entry->key;
  lru_.push_front(key);
  current_cache_bytes_ += b;
  cache_.emplace(key, Slot{std::move(entry), lru_.begin()});
}

void NativeEngine::track_dataset(const std::string& key, std::size_t bytes) {
  std::lock_guard<std::mutex> lk(mtx_);
  auto it = tracked_datasets_.find(key);
  if (it != tracked_datasets_.end()) {
    datasets_bytes_ -= it->second;
    it->second = bytes;
  } else {
    tracked_datasets_.emplace(key, bytes);
  }
  datasets_bytes_ += bytes;
  enforce_global_budget_locked(0);
}

void NativeEngine::untrack_dataset(const std::string& key) {
  std::lock_guard<std::mutex> lk(mtx_);
  auto it = tracked_datasets_.find(key);
  if (it != tracked_datasets_.end()) {
    datasets_bytes_ -= it->second;
    tracked_datasets_.erase(it);
  }
}

void NativeEngine::adjust_rolling_state_bytes(std::ptrdiff_t delta) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (delta >= 0) {
    rolling_state_bytes_ += static_cast<std::size_t>(delta);
    enforce_global_budget_locked(0);
  } else {
    const std::size_t sub = static_cast<std::size_t>(-delta);
    rolling_state_bytes_ = (sub >= rolling_state_bytes_) ? 0 : (rolling_state_bytes_ - sub);
  }
}

void NativeEngine::adjust_active_task_bytes(std::ptrdiff_t delta) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (delta >= 0) {
    active_task_bytes_ += static_cast<std::size_t>(delta);
    enforce_global_budget_locked(0);
  } else {
    const std::size_t sub = static_cast<std::size_t>(-delta);
    active_task_bytes_ = (sub >= active_task_bytes_) ? 0 : (active_task_bytes_ - sub);
  }
}

MemoryBreakdown NativeEngine::memory_breakdown() const {
  std::lock_guard<std::mutex> lk(mtx_);
  MemoryBreakdown m;
  m.datasets_bytes = datasets_bytes_;
  m.rolling_state_bytes = rolling_state_bytes_;
  m.factor_cache_bytes = current_cache_bytes_;
  m.active_task_bytes = active_task_bytes_;
  m.total_tracked_bytes = datasets_bytes_ + rolling_state_bytes_ + current_cache_bytes_ + active_task_bytes_;
  m.memory_budget_bytes = memory_budget_bytes_;
  return m;
}

void NativeEngine::record_stream_chunk(std::uint64_t bars) {
  std::lock_guard<std::mutex> lk(mtx_);
  ++stats_.stream_chunks_processed;
  stats_.stream_bars_processed += bars;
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

PyObject* native_engine_compile_keys(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"dataset", "exprs", nullptr};
    PyObject *ds_obj = nullptr, *exprs_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO:native_engine_compile_keys", const_cast<char**>(kwlist),
            &ds_obj, &exprs_obj)) {
      return nullptr;
    }
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);
    PyObject* seq = PySequence_Fast(exprs_obj, "exprs must be a sequence");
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

    const std::string ctx_fp = ds->context_fingerprint();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(K));
    if (!out) return nullptr;
    for (std::size_t i = 0; i < K; ++i) {
      PyObject* item = PyDict_New();
      const auto& node = dag.nodes[root_ids[i]];
      const std::string full_key = ctx_fp + "::" + node.global_expr_key;
      PyObject* gk = PyUnicode_FromString(node.global_expr_key.c_str());
      PyObject* fk = PyUnicode_FromString(full_key.c_str());
      PyObject* cf = PyUnicode_FromString(ctx_fp.c_str());
      PyObject* lid = PyLong_FromLong(root_ids[i]);
      PyDict_SetItemString(item, "global_expr_key", gk);
      PyDict_SetItemString(item, "cache_key", fk);
      PyDict_SetItemString(item, "context_fingerprint", cf);
      PyDict_SetItemString(item, "local_id", lid);
      Py_DECREF(gk); Py_DECREF(fk); Py_DECREF(cf); Py_DECREF(lid);
      PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), item);
    }
    return out;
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

    auto factors = execute_batch_with_cache(*eng, *ds, exprs_obj);
    const std::size_t K = factors.size();

    {
      PyThreadState* thread = PyEval_SaveThread();
      ds->ensure_returns();
      PyEval_RestoreThread(thread);
    }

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
    const MemoryBreakdown mb = eng->memory_breakdown();
    set("stream_chunks_processed", PyLong_FromUnsignedLongLong(st.stream_chunks_processed));
    set("stream_bars_processed", PyLong_FromUnsignedLongLong(st.stream_bars_processed));
    set("factor_cache_entries", PyLong_FromSize_t(eng->cache_entries()));
    set("factor_cache_bytes", PyLong_FromSize_t(mb.factor_cache_bytes));
    set("datasets_bytes", PyLong_FromSize_t(mb.datasets_bytes));
    set("rolling_state_bytes", PyLong_FromSize_t(mb.rolling_state_bytes));
    set("active_task_bytes", PyLong_FromSize_t(mb.active_task_bytes));
    set("total_tracked_bytes", PyLong_FromSize_t(mb.total_tracked_bytes));
    set("memory_budget_bytes", PyLong_FromSize_t(mb.memory_budget_bytes));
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


PyObject* native_engine_track_dataset(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "dataset", "remove", nullptr};
    PyObject *eng_obj = nullptr, *ds_obj = nullptr;
    int remove = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO|p:native_engine_track_dataset", const_cast<char**>(kwlist),
            &eng_obj, &ds_obj, &remove)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);
    const std::string key = ds->context_fingerprint();
    if (remove) {
      eng->untrack_dataset(key);
    } else {
      eng->track_dataset(key, ds->memory_bytes());
    }
    const MemoryBreakdown mb = eng->memory_breakdown();
    return PyLong_FromSize_t(mb.total_tracked_bytes);
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Chunked Streaming CSE Compute Session (O(chunk_T * N) bounded memory)
// ---------------------------------------------------------------------------

namespace {

struct StreamingComputeSession {
  std::shared_ptr<NativeEngine> engine;
  CompiledDag dag;
  std::vector<int> root_ids;
  std::vector<std::string> symbols;
  std::vector<bool> active;
  std::vector<int> base_ref_count;
  std::vector<bool> is_output_node;

  // Persistent per-node rolling states across chunks (never requires full T*N matrix)
  std::vector<std::unique_ptr<kern::FastRollingNode>> fast_ts;
  std::vector<std::unique_ptr<kern::FastPairedRollingNode>> paired_ts;
  std::vector<std::unique_ptr<ops::BrainTemporal>> brain_ts;
  std::vector<std::unique_ptr<ops::BrainCross>> brain_cs;

  std::size_t rolling_state_bytes = 0;
  std::uint64_t chunks_processed = 0;
  std::uint64_t total_bars = 0;

  ~StreamingComputeSession() {
    if (engine && rolling_state_bytes > 0) {
      engine->adjust_rolling_state_bytes(-static_cast<std::ptrdiff_t>(rolling_state_bytes));
    }
  }

  void init_states() {
    const std::size_t M = dag.nodes.size();
    const std::size_t N = symbols.size();
    fast_ts.resize(M);
    paired_ts.resize(M);
    brain_ts.resize(M);
    brain_cs.resize(M);

    std::size_t bytes = 0;
    for (std::size_t id = 0; id < M; ++id) {
      if (!active[id]) continue;
      const auto& node = dag.nodes[id];
      if (node.kind == NodeKind::TS) {
        kern::FastRollOp fop;
        kern::FastPairedOp pop;
        if (kern::parse_fast_roll_op(node.op, fop)) {
          const std::size_t win = static_cast<std::size_t>(std::max(1, node.window));
          fast_ts[id] = std::make_unique<kern::FastRollingNode>(
              fop, win, node.ddof, N, node.param1, node.str_param);
          bytes += fast_ts[id]->memory_bytes();
        } else if (kern::parse_fast_paired_op(node.op, pop) && node.lag == 0) {
          const std::size_t win = static_cast<std::size_t>(std::max(1, node.window));
          paired_ts[id] = std::make_unique<kern::FastPairedRollingNode>(
              pop, win, node.rettype, N);
          bytes += paired_ts[id]->memory_bytes();
        } else if (ops::is_brain_temporal(node.op)) {
          ops::BrainTemporalSpec spec;
          spec.op = node.op;
          spec.period = static_cast<std::size_t>(std::max(1, node.window));
          spec.k = static_cast<std::size_t>(std::max(1, node.window));
          spec.lag = static_cast<std::size_t>(std::max(0, node.lag));
          spec.rettype = node.rettype;
          spec.ddof = node.ddof;
          spec.constant = node.param1;
          if (node.op == "hump" && node.param1 > 0.0) spec.hump = node.param1;
          if (!node.str_param.empty()) spec.driver = node.str_param;
          brain_ts[id] = std::make_unique<ops::BrainTemporal>(spec);
          brain_ts[id]->set_axis(symbols);
          bytes += static_cast<std::size_t>(std::max(1, node.window)) * N * sizeof(double);
        } else {
          throw std::invalid_argument("Unsupported streaming temporal op: " + node.op);
        }
      } else if (node.kind == NodeKind::CS && !is_fast_cs_op(node.op)) {
        if (ops::BrainCross::supports(node.op)) {
          ops::BrainCrossSpec spec;
          spec.op = node.op;
          brain_cs[id] = std::make_unique<ops::BrainCross>(spec);
          brain_cs[id]->set_axis(symbols);
        } else {
          throw std::invalid_argument("Unsupported streaming cross-sectional op: " + node.op);
        }
      }
    }
    rolling_state_bytes = bytes;
    if (engine && bytes > 0) {
      engine->adjust_rolling_state_bytes(static_cast<std::ptrdiff_t>(bytes));
    }
  }
};

void stream_session_destructor(PyObject* cap) {
  auto* ptr = static_cast<std::shared_ptr<StreamingComputeSession>*>(
      PyCapsule_GetPointer(cap, kStreamSessionCapsuleName));
  delete ptr;
}

std::shared_ptr<StreamingComputeSession> unwrap_stream_session(PyObject* obj) {
  auto* ptr = static_cast<std::shared_ptr<StreamingComputeSession>*>(
      PyCapsule_GetPointer(obj, kStreamSessionCapsuleName));
  if (!ptr || !(*ptr)) {
    throw std::invalid_argument("Expected a valid factorpool.StreamingComputeSession capsule");
  }
  return *ptr;
}

}  // namespace

PyObject* native_stream_session_create(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"engine", "symbols", "exprs", nullptr};
    PyObject *eng_obj = nullptr, *syms_obj = nullptr, *exprs_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO:native_stream_session_create", const_cast<char**>(kwlist),
            &eng_obj, &syms_obj, &exprs_obj)) {
      return nullptr;
    }
    auto eng = unwrap_engine(eng_obj);
    auto sess = std::make_shared<StreamingComputeSession>();
    sess->engine = eng;

    // Parse symbol list
    PyObject* sym_seq = PySequence_Fast(syms_obj, "symbols must be a sequence of str");
    if (!sym_seq) return nullptr;
    const Py_ssize_t N = PySequence_Fast_GET_SIZE(sym_seq);
    sess->symbols.reserve(static_cast<std::size_t>(N));
    for (Py_ssize_t i = 0; i < N; ++i) {
      const char* s = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(sym_seq, i));
      if (!s) {
        Py_DECREF(sym_seq);
        return nullptr;
      }
      sess->symbols.emplace_back(s);
    }
    Py_DECREF(sym_seq);

    // Compile expressions into shared CSE DAG
    PyObject* expr_seq = PySequence_Fast(exprs_obj, "exprs must be a sequence");
    if (!expr_seq) return nullptr;
    const std::size_t K = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(expr_seq));
    PyObject** items = PySequence_Fast_ITEMS(expr_seq);
    sess->root_ids.resize(K, -1);
    try {
      for (std::size_t i = 0; i < K; ++i) {
        sess->root_ids[i] = compile_expr_ast(items[i], sess->dag);
      }
    } catch (...) {
      Py_DECREF(expr_seq);
      throw;
    }
    Py_DECREF(expr_seq);

    const std::size_t M = sess->dag.nodes.size();
    sess->active.assign(M, false);
    sess->base_ref_count.assign(M, 0);
    sess->is_output_node.assign(M, false);
    for (std::size_t i = 0; i < K; ++i) {
      sess->active[sess->root_ids[i]] = true;
      sess->is_output_node[sess->root_ids[i]] = true;
    }
    for (int id = static_cast<int>(M) - 1; id >= 0; --id) {
      if (!sess->active[id]) continue;
      const auto& n = sess->dag.nodes[id];
      if (n.a >= 0) { sess->active[n.a] = true; ++sess->base_ref_count[n.a]; }
      if (n.b >= 0) { sess->active[n.b] = true; ++sess->base_ref_count[n.b]; }
      if (n.c >= 0) { sess->active[n.c] = true; ++sess->base_ref_count[n.c]; }
    }

    sess->init_states();
    eng->record_dag_stats(sess->dag.raw_nodes_visited, static_cast<std::uint64_t>(M), 0, 0, 0);

    auto* heap_ptr = new std::shared_ptr<StreamingComputeSession>(std::move(sess));
    PyObject* cap = PyCapsule_New(heap_ptr, kStreamSessionCapsuleName, stream_session_destructor);
    if (!cap) {
      delete heap_ptr;
      return nullptr;
    }
    return cap;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_stream_session_step(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"session", "chunk_dataset", nullptr};
    PyObject *sess_obj = nullptr, *ds_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO:native_stream_session_step", const_cast<char**>(kwlist),
            &sess_obj, &ds_obj)) {
      return nullptr;
    }
    auto sess = unwrap_stream_session(sess_obj);
    auto ds = factorpool::native_data::unwrap_dataset(ds_obj);

    const std::size_t T = ds->n_times;
    const std::size_t N = ds->n_symbols;
    const std::size_t total = T * N;
    const std::size_t M = sess->dag.nodes.size();
    const std::size_t K = sess->root_ids.size();

    if (ds->symbols != sess->symbols) {
      // Dynamic symbol axis remap preserving existing history
      for (std::size_t id = 0; id < M; ++id) {
        if (sess->fast_ts[id]) sess->fast_ts[id]->set_axis(sess->symbols, ds->symbols);
        if (sess->paired_ts[id]) sess->paired_ts[id]->set_axis(sess->symbols, ds->symbols);
        if (sess->brain_ts[id]) sess->brain_ts[id]->set_axis(ds->symbols);
        if (sess->brain_cs[id]) sess->brain_cs[id]->set_axis(ds->symbols);
      }
      sess->symbols = ds->symbols;
    }

    std::vector<std::vector<double>> buffers(M);
    std::vector<int> ref_count = sess->base_ref_count;
    std::uint64_t ts_execs = 0, cs_execs = 0, elem_execs = 0;

    // Account for chunk scratch in global budget (released automatically on exit)
    const std::size_t est_scratch = total * sizeof(double) * std::min<std::size_t>(M, 4);
    sess->engine->adjust_active_task_bytes(static_cast<std::ptrdiff_t>(est_scratch));
    struct TaskMemGuard {
      std::shared_ptr<NativeEngine> eng;
      std::size_t b;
      ~TaskMemGuard() { if (eng && b > 0) eng->adjust_active_task_bytes(-static_cast<std::ptrdiff_t>(b)); }
    } mem_guard{sess->engine, est_scratch};

    PyThreadState* thread = PyEval_SaveThread();
    try {
      for (std::size_t id = 0; id < M; ++id) {
        if (!sess->active[id]) continue;
        const auto& n = sess->dag.nodes[id];

        auto get_ptr = [&](int cid) -> const double* {
          const auto& cn = sess->dag.nodes[cid];
          if (cn.kind == NodeKind::FIELD) {
            if (cn.op == "returns") {
              ds->ensure_returns();
              return ds->returns_buf.data();
            }
            auto it = ds->fields.find(cn.op);
            if (it == ds->fields.end()) {
              throw std::invalid_argument("Field not found in chunk dataset: " + cn.op);
            }
            return it->second.data();
          }
          return buffers[cid].data();
        };

        auto get_span = [&](int cid) -> kern::DoubleSpan {
          const auto& cn = sess->dag.nodes[cid];
          if (cn.kind == NodeKind::CONST) return kern::DoubleSpan(cn.param1);
          return kern::DoubleSpan(get_ptr(cid), total);
        };

        if (n.kind == NodeKind::FIELD || n.kind == NodeKind::CONST) {
          if (sess->is_output_node[id]) {
            buffers[id].resize(total);
            if (n.kind == NodeKind::CONST) {
              std::fill(buffers[id].begin(), buffers[id].end(), n.param1);
            } else {
              const double* src = get_ptr(static_cast<int>(id));
              if (total > 0) std::memcpy(buffers[id].data(), src, total * sizeof(double));
            }
          }
          continue;
        }

        buffers[id].resize(total);
        if (n.kind == NodeKind::UNARY) {
          const kern::DoubleSpan sa = get_span(n.a);
          fp::parallel_for(T, total, [&](std::size_t t) {
            const kern::DoubleSpan ra = sa.is_scalar ? sa : kern::DoubleSpan(sa.data + t * N, N);
            kern::elem_unary(n.op, ra, N, buffers[id].data() + t * N);
          });
          ++elem_execs;
        } else if (n.kind == NodeKind::BINARY) {
          const kern::DoubleSpan sa = get_span(n.a);
          const kern::DoubleSpan sb = get_span(n.b);
          fp::parallel_for(T, total, [&](std::size_t t) {
            const kern::DoubleSpan ra = sa.is_scalar ? sa : kern::DoubleSpan(sa.data + t * N, N);
            const kern::DoubleSpan rb = sb.is_scalar ? sb : kern::DoubleSpan(sb.data + t * N, N);
            kern::elem_binary(n.op, ra, rb, N, buffers[id].data() + t * N);
          });
          ++elem_execs;
        } else if (n.kind == NodeKind::TERNARY) {
          const kern::DoubleSpan sa = get_span(n.a);
          const kern::DoubleSpan sb = (n.b >= 0) ? get_span(n.b) : kern::DoubleSpan(n.param1);
          const kern::DoubleSpan sc = (n.c >= 0) ? get_span(n.c) : kern::DoubleSpan(n.param2);
          fp::parallel_for(T, total, [&](std::size_t t) {
            const kern::DoubleSpan ra = sa.is_scalar ? sa : kern::DoubleSpan(sa.data + t * N, N);
            const kern::DoubleSpan rb = sb.is_scalar ? sb : kern::DoubleSpan(sb.data + t * N, N);
            const kern::DoubleSpan rc = sc.is_scalar ? sc : kern::DoubleSpan(sc.data + t * N, N);
            kern::elem_ternary(n.op, ra, rb, rc, N, buffers[id].data() + t * N);
          });
          ++elem_execs;
        } else if (n.kind == NodeKind::TS) {
          const bool a_sc = (sess->dag.nodes[n.a].kind == NodeKind::CONST);
          const double a_val = a_sc ? sess->dag.nodes[n.a].param1 : kNaN;
          const double* a_ptr = a_sc ? nullptr : get_ptr(n.a);

          const bool has_b = (n.b >= 0);
          const bool b_sc = has_b && (sess->dag.nodes[n.b].kind == NodeKind::CONST);
          const double b_val = b_sc ? sess->dag.nodes[n.b].param1 : kNaN;
          const double* b_ptr = (has_b && !b_sc) ? get_ptr(n.b) : nullptr;

          if (sess->fast_ts[id]) {
            for (std::size_t t = 0; t < T; ++t) {
              const kern::DoubleSpan sx = a_sc ? kern::DoubleSpan(a_val) : kern::DoubleSpan(a_ptr + t * N, N);
              sess->fast_ts[id]->update_into(sx, buffers[id].data() + t * N);
            }
          } else if (sess->paired_ts[id]) {
            for (std::size_t t = 0; t < T; ++t) {
              const kern::DoubleSpan sx = a_sc ? kern::DoubleSpan(a_val) : kern::DoubleSpan(a_ptr + t * N, N);
              const kern::DoubleSpan sy = b_sc ? kern::DoubleSpan(b_val) : kern::DoubleSpan(b_ptr + t * N, N);
              sess->paired_ts[id]->update_into(sx, sy, buffers[id].data() + t * N);
            }
          } else if (sess->brain_ts[id]) {
            const std::size_t nargs = has_b ? 2 : 1;
            std::vector<std::vector<double>> bargs(nargs, std::vector<double>(N, kNaN));
            std::vector<std::vector<std::uint8_t>> ready(nargs, std::vector<std::uint8_t>(N, 1));
            std::vector<std::uint8_t> present(N, 1);
            for (std::size_t t = 0; t < T; ++t) {
              const std::int64_t ts = (t < ds->timestamps.size()) ? ds->timestamps[t] : static_cast<std::int64_t>(sess->total_bars + t);
              for (std::size_t s = 0; s < N; ++s) {
                bargs[0][s] = a_sc ? a_val : a_ptr[t * N + s];
                if (nargs == 2) bargs[1][s] = b_sc ? b_val : b_ptr[t * N + s];
              }
              auto res = sess->brain_ts[id]->update(ts, bargs, ready, present);
              for (std::size_t s = 0; s < N; ++s) {
                buffers[id][t * N + s] = (s < res.values.size()) ? res.values[s] : kNaN;
              }
            }
          }
          ++ts_execs;
        } else if (n.kind == NodeKind::CS) {
          const bool a_sc = (sess->dag.nodes[n.a].kind == NodeKind::CONST);
          const double a_val = a_sc ? sess->dag.nodes[n.a].param1 : kNaN;
          const double* a_ptr = a_sc ? nullptr : get_ptr(n.a);
          if (is_fast_cs_op(n.op)) {
            fp::parallel_for(T, total, [&](std::size_t t) {
              const kern::DoubleSpan sx = a_sc ? kern::DoubleSpan(a_val) : kern::DoubleSpan(a_ptr + t * N, N);
              double* row_out = buffers[id].data() + t * N;
              if (n.op == "cs_rank") {
                std::vector<std::size_t> scratch;
                kern::cs_rank(sx, N, n.param1 != 0.0, scratch, row_out);
              } else if (n.op == "cs_demean") {
                kern::cs_demean(sx, N, row_out);
              } else if (n.op == "cs_zscore") {
                kern::cs_zscore(sx, N, n.ddof, row_out);
              } else if (n.op == "cs_scale") {
                kern::cs_scale(sx, N, n.param1, row_out);
              } else if (n.op == "cs_winsorize") {
                kern::cs_winsorize(sx, N, n.param1, row_out);
              }
            });
          } else if (sess->brain_cs[id]) {
            const bool has_b = (n.b >= 0);
            const bool b_sc = has_b && (sess->dag.nodes[n.b].kind == NodeKind::CONST);
            const double b_val = b_sc ? sess->dag.nodes[n.b].param1 : kNaN;
            const double* b_ptr = (has_b && !b_sc) ? get_ptr(n.b) : nullptr;
            const std::size_t nargs = has_b ? 2 : 1;
            std::vector<std::vector<double>> bargs(nargs, std::vector<double>(N, kNaN));
            std::vector<std::vector<std::uint8_t>> ready(nargs, std::vector<std::uint8_t>(N, 1));
            std::vector<std::uint8_t> present(N, 1);
            for (std::size_t t = 0; t < T; ++t) {
              const std::int64_t ts = (t < ds->timestamps.size()) ? ds->timestamps[t] : static_cast<std::int64_t>(sess->total_bars + t);
              for (std::size_t s = 0; s < N; ++s) {
                bargs[0][s] = a_sc ? a_val : a_ptr[t * N + s];
                if (nargs == 2) bargs[1][s] = b_sc ? b_val : b_ptr[t * N + s];
              }
              auto res = sess->brain_cs[id]->update(ts, bargs, ready, present);
              for (std::size_t s = 0; s < N; ++s) {
                buffers[id][t * N + s] = (s < res.values.size()) ? res.values[s] : kNaN;
              }
            }
          }
          ++cs_execs;
        }

        // Release intermediate node buffers immediately once all consumers are done
        auto dec_ref = [&](int cid) {
          if (cid >= 0 && !sess->is_output_node[cid]) {
            if (--ref_count[cid] <= 0) {
              std::vector<double>().swap(buffers[cid]);
            }
          }
        };
        dec_ref(n.a);
        dec_ref(n.b);
        dec_ref(n.c);
      }

      ++sess->chunks_processed;
      sess->total_bars += T;
      sess->engine->record_dag_stats(0, 0, ts_execs, cs_execs, elem_execs);
      sess->engine->record_stream_chunk(T);
    } catch (...) {
      PyEval_RestoreThread(thread);
      throw;
    }
    PyEval_RestoreThread(thread);

    PyObject* out_list = PyList_New(static_cast<Py_ssize_t>(K));
    if (!out_list) return nullptr;
    for (std::size_t i = 0; i < K; ++i) {
      const auto& vec = buffers[sess->root_ids[i]];
      PyObject* b = PyBytes_FromStringAndSize(
          reinterpret_cast<const char*>(vec.data()),
          static_cast<Py_ssize_t>(vec.size() * sizeof(double)));
      if (!b) {
        Py_DECREF(out_list);
        return nullptr;
      }
      PyList_SET_ITEM(out_list, static_cast<Py_ssize_t>(i), b);
    }
    return out_list;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_stream_session_rescale(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"session", "cols", "scales", "reset_mask", nullptr};
    PyObject *sess_obj = nullptr, *cols_obj = nullptr, *scales_obj = nullptr, *reset_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOO:native_stream_session_rescale", const_cast<char**>(kwlist),
            &sess_obj, &cols_obj, &scales_obj, &reset_obj)) {
      return nullptr;
    }
    auto sess = unwrap_stream_session(sess_obj);
    PyObject* cseq = PySequence_Fast(cols_obj, "cols");
    PyObject* sseq = PySequence_Fast(scales_obj, "scales");
    PyObject* rseq = PySequence_Fast(reset_obj, "reset_mask");
    if (!cseq || !sseq || !rseq) {
      Py_XDECREF(cseq); Py_XDECREF(sseq); Py_XDECREF(rseq);
      return nullptr;
    }
    const Py_ssize_t L = PySequence_Fast_GET_SIZE(cseq);
    std::vector<std::size_t> cols(static_cast<std::size_t>(L));
    std::vector<double> scales(static_cast<std::size_t>(L));
    std::vector<std::uint8_t> rmask(static_cast<std::size_t>(L));
    for (Py_ssize_t i = 0; i < L; ++i) {
      cols[i] = static_cast<std::size_t>(PyLong_AsSize_t(PySequence_Fast_GET_ITEM(cseq, i)));
      scales[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(sseq, i));
      rmask[i] = PyObject_IsTrue(PySequence_Fast_GET_ITEM(rseq, i)) ? 1 : 0;
    }
    Py_DECREF(cseq); Py_DECREF(sseq); Py_DECREF(rseq);

    for (std::size_t id = 0; id < sess->dag.nodes.size(); ++id) {
      if (sess->fast_ts[id]) sess->fast_ts[id]->rescale_columns(cols, scales, rmask);
      if (sess->paired_ts[id]) sess->paired_ts[id]->rescale_columns(cols, scales, scales, rmask, true, true);
    }
    Py_RETURN_NONE;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_stream_session_info(PyObject*, PyObject* args) {
  try {
    PyObject* sess_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O:native_stream_session_info", &sess_obj)) return nullptr;
    auto sess = unwrap_stream_session(sess_obj);
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set = [&](const char* k, PyObject* v) {
      if (v) { PyDict_SetItemString(d, k, v); Py_DECREF(v); }
    };
    set("n_symbols", PyLong_FromSize_t(sess->symbols.size()));
    set("n_factors", PyLong_FromSize_t(sess->root_ids.size()));
    set("nodes_requested", PyLong_FromUnsignedLongLong(sess->dag.raw_nodes_visited));
    set("nodes_after_cse", PyLong_FromSize_t(sess->dag.nodes.size()));
    set("chunks_processed", PyLong_FromUnsignedLongLong(sess->chunks_processed));
    set("total_bars", PyLong_FromUnsignedLongLong(sess->total_bars));
    set("rolling_state_bytes", PyLong_FromSize_t(sess->rolling_state_bytes));
    return d;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

}  // namespace factorpool::compute
