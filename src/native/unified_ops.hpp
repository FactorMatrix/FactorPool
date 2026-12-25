#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace factorpool::kernels {

inline constexpr double kKernelNaN = std::numeric_limits<double>::quiet_NaN();

// Pure C++20 zero-overhead view over a contiguous float64 vector or scalar.
struct DoubleSpan {
  const double* data = nullptr;
  std::size_t size = 0;
  bool is_scalar = false;
  double scalar_val = kKernelNaN;

  DoubleSpan() = default;
  DoubleSpan(const double* ptr, std::size_t n) : data(ptr), size(n), is_scalar(false), scalar_val(kKernelNaN) {}
  explicit DoubleSpan(double scalar) : data(nullptr), size(1), is_scalar(true), scalar_val(scalar) {}

  double at(std::size_t idx) const noexcept {
    return is_scalar ? scalar_val : data[idx];
  }
};

// ============================================================================
// Single Source of Truth: Incremental O(1) / O(1)-Amortized Rolling Kernels
// ============================================================================
enum class FastRollOp {
  Mean,
  Sum,
  StdDev,
  Variance,
  ZScore,
  AvDiff,
  Delay,
  Delta,
  Returns,
  Min,
  Max,
  ArgMin,
  ArgMax,
  DecayLinear,
  Ema,
  Rank,
  Quantile,
};

bool parse_fast_roll_op(const std::string& op, FastRollOp& out);

class FastRollingNode {
public:
  FastRollingNode(FastRollOp op, std::size_t window, int ddof, std::size_t n_symbols,
                  double constant = 0.0, std::string driver = "gaussian");

  void reset();
  void set_axis(const std::vector<std::string>& old_syms, const std::vector<std::string>& new_syms);
  void rescale_columns(const std::vector<std::size_t>& cols,
                       const std::vector<double>& scales,
                       const std::vector<std::uint8_t>& reset_mask);

  // Zero-allocation row update writing directly into caller-owned out[0..n_symbols).
  void update_into(const DoubleSpan& x, double* out);
  void update(const DoubleSpan& x, std::vector<double>& out);

  std::size_t memory_bytes() const noexcept;
  std::size_t n_symbols() const noexcept { return n_symbols_; }

private:
  bool is_moment_op() const noexcept;
  bool is_deque_op() const noexcept;
  void recompute_moments_col(std::size_t col, bool need_sq);
  void recompute_decay_col(std::size_t col);
  void rebuild_deque_col(std::size_t col);
  void alloc(std::size_t n);
  void advance_head();

  FastRollOp op_;
  std::size_t window_;
  int ddof_;
  std::size_t n_symbols_;
  std::size_t cap_;
  double constant_ = 0.0;
  std::string driver_;
  std::vector<double> ring_;
  std::vector<double> sum_;
  std::vector<double> sum_sq_;
  std::vector<double> shift_;
  std::vector<std::uint8_t> has_shift_;
  std::vector<double> w_sum_;
  std::vector<std::size_t> finite_cnt_;
  std::vector<std::size_t> inf_cnt_;
  std::vector<double> ema_state_;
  std::vector<std::uint64_t> deq_idx_;
  std::vector<double> deq_val_;
  std::vector<std::size_t> deq_head_;
  std::vector<std::size_t> deq_len_;
  std::size_t head_ = 0;
  std::size_t filled_ = 0;
  std::uint64_t step_ = 0;
};

// ============================================================================
// Single Source of Truth: Incremental O(1) Paired Rolling Kernel
// (ts_covariance, ts_corr, ts_regression with lag=0)
// ============================================================================
enum class FastPairedOp {
  Covariance,
  Corr,
  Regression,
};

bool parse_fast_paired_op(const std::string& op, FastPairedOp& out);

class FastPairedRollingNode {
public:
  FastPairedRollingNode(FastPairedOp op, std::size_t window, int rettype, std::size_t n_symbols);

  void reset();
  void set_axis(const std::vector<std::string>& old_syms, const std::vector<std::string>& new_syms);
  void rescale_columns(const std::vector<std::size_t>& cols,
                       const std::vector<double>& scale_x,
                       const std::vector<double>& scale_y,
                       const std::vector<std::uint8_t>& reset_mask,
                       bool affect_x,
                       bool affect_y);

  void update_into(const DoubleSpan& x, const DoubleSpan& y, double* out);
  void update(const DoubleSpan& x, const DoubleSpan& y, std::vector<double>& out);

  std::size_t memory_bytes() const noexcept;
  std::size_t n_symbols() const noexcept { return n_symbols_; }

private:
  void recompute_col(std::size_t col);
  void alloc(std::size_t n);
  void advance_head();

  FastPairedOp op_;
  std::size_t window_;
  int rettype_;
  std::size_t n_symbols_;
  std::size_t cap_;
  std::vector<double> ring_x_, ring_y_;
  std::vector<double> sx_, sy_, sxx_, syy_, sxy_;
  std::vector<double> ax_, ay_;
  std::vector<std::uint8_t> has_anchor_;
  std::vector<std::size_t> valid_cnt_, inf_cnt_;
  std::size_t head_ = 0;
  std::size_t filled_ = 0;
  std::uint64_t step_ = 0;
};

// ============================================================================
// Single Source of Truth: Cross-Sectional & Elementwise Pure C++20 Kernels
// ============================================================================
void cs_rank(const DoubleSpan& x, std::size_t n, bool ascending,
             std::vector<std::size_t>& valid_idx, double* out);
void cs_demean(const DoubleSpan& x, std::size_t n, double* out);
void cs_zscore(const DoubleSpan& x, std::size_t n, int ddof, double* out);
void cs_scale(const DoubleSpan& x, std::size_t n, double scale_target, double* out);
void cs_winsorize(const DoubleSpan& x, std::size_t n, double std_limit, double* out);

void elem_unary(const std::string& op, const DoubleSpan& a, std::size_t n, double* out);
void elem_binary(const std::string& op, const DoubleSpan& a, const DoubleSpan& b, std::size_t n, double* out);
void elem_ternary(const std::string& op, const DoubleSpan& a, const DoubleSpan& b, const DoubleSpan& c,
                  std::size_t n, double* out);

}  // namespace factorpool::kernels

// Unified C++20 native operator context Python C API (thin wrapper over factorpool::kernels).
PyObject* op_context_create(PyObject* self, PyObject* args);
PyObject* op_context_set_symbols(PyObject* self, PyObject* args);
PyObject* op_context_reset(PyObject* self, PyObject* args);
PyObject* op_context_rescale_columns(PyObject* self, PyObject* args);
PyObject* op_context_call_ts(PyObject* self, PyObject* args);
PyObject* op_context_call_cs(PyObject* self, PyObject* args);
PyObject* op_context_call_elem(PyObject* self, PyObject* args);
PyObject* op_context_stats(PyObject* self, PyObject* args);
