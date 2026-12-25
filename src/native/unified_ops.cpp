#include "unified_ops.hpp"
#include "brain_cross.hpp"
#include "brain_temporal.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

namespace ops = factorpool::operators;
constexpr const char* kCtxTag = "factorpool.unified_op_context.v1";
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr std::uint64_t kRefreshInterval = 256ULL;

struct OwnedPy {
    PyObject* obj = nullptr;
    explicit OwnedPy(PyObject* p) : obj(p) {}
    ~OwnedPy() { Py_XDECREF(obj); }
    OwnedPy(const OwnedPy&) = delete;
    PyObject* release() {
        PyObject* r = obj;
        obj = nullptr;
        return r;
    }
};

struct DoubleView {
    Py_buffer view{};
    bool acquired = false;
    const double* data = nullptr;
    std::size_t size = 0;
    bool is_scalar = false;
    double scalar_val = kNaN;
    std::vector<double> owned;

    explicit DoubleView(PyObject* obj) {
        if (PyFloat_Check(obj) || PyLong_Check(obj)) {
            is_scalar = true;
            scalar_val = PyFloat_AsDouble(obj);
            if (PyErr_Occurred()) throw std::invalid_argument("Expected finite/numeric scalar");
            data = &scalar_val;
            size = 1;
            return;
        }
        if (PyObject_CheckBuffer(obj)) {
            if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE | PyBUF_FORMAT) == 0) {
                acquired = true;
                const std::string fmt = view.format ? view.format : "";
                if (view.itemsize == sizeof(double) &&
                    (fmt == "d" || fmt == "=d" || fmt == "@d") &&
                    PyBuffer_IsContiguous(&view, 'C')) {
                    data = static_cast<const double*>(view.buf);
                    size = static_cast<std::size_t>(view.len) / sizeof(double);
                    if (size == 1 && view.ndim == 0) {
                        is_scalar = true;
                        scalar_val = data[0];
                    }
                    return;
                }
                PyBuffer_Release(&view);
                acquired = false;
            } else {
                PyErr_Clear();
            }
        }
        OwnedPy seq(PySequence_Fast(obj, "Expected numeric buffer or sequence"));
        if (!seq.obj) throw std::invalid_argument("Expected numeric buffer or sequence");
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        owned.resize(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            owned[static_cast<std::size_t>(i)] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq.obj, i));
            if (PyErr_Occurred()) throw std::invalid_argument("Sequence element is not numeric");
        }
        data = owned.data();
        size = owned.size();
    }

    ~DoubleView() {
        if (acquired) PyBuffer_Release(&view);
    }

    double at(std::size_t idx) const noexcept {
        return is_scalar ? scalar_val : data[idx];
    }
};

std::string py_to_str(PyObject* obj) {
    if (!PyUnicode_Check(obj)) throw std::invalid_argument("Expected string");
    Py_ssize_t len = 0;
    const char* ptr = PyUnicode_AsUTF8AndSize(obj, &len);
    if (!ptr) throw std::invalid_argument("Invalid UTF-8 string");
    return std::string(ptr, static_cast<std::size_t>(len));
}

std::vector<std::string> py_to_str_vec(PyObject* obj) {
    OwnedPy seq(PySequence_Fast(obj, "Expected sequence of symbol strings"));
    if (!seq.obj) throw std::invalid_argument("Expected sequence of symbol strings");
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        out.push_back(py_to_str(PySequence_Fast_GET_ITEM(seq.obj, i)));
    }
    return out;
}

// Writable bytearray allows zero-copy np.frombuffer(raw, dtype=np.float64) in Python!
PyObject* make_double_bytes(const double* src, std::size_t n) {
    return PyByteArray_FromStringAndSize(
        reinterpret_cast<const char*>(src),
        static_cast<Py_ssize_t>(n * sizeof(double)));
}

// ============================================================================
// Incremental O(1) / O(1)-Amortized Contiguous Rolling Kernels
// ============================================================================
enum class FastRollOp {
    Mean,
    Sum,
    StdDev,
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

bool parse_fast_roll_op(const std::string& op, FastRollOp& out) {
    if (op == "ts_mean" || op == "mean") { out = FastRollOp::Mean; return true; }
    if (op == "ts_sum" || op == "sum") { out = FastRollOp::Sum; return true; }
    if (op == "ts_std_dev" || op == "std_dev" || op == "std") { out = FastRollOp::StdDev; return true; }
    if (op == "ts_zscore" || op == "zscore") { out = FastRollOp::ZScore; return true; }
    if (op == "ts_av_diff" || op == "av_diff") { out = FastRollOp::AvDiff; return true; }
    if (op == "ts_delay" || op == "delay") { out = FastRollOp::Delay; return true; }
    if (op == "ts_delta" || op == "delta") { out = FastRollOp::Delta; return true; }
    if (op == "ts_returns" || op == "returns") { out = FastRollOp::Returns; return true; }
    if (op == "ts_min" || op == "min") { out = FastRollOp::Min; return true; }
    if (op == "ts_max" || op == "max") { out = FastRollOp::Max; return true; }
    if (op == "ts_arg_min" || op == "arg_min") { out = FastRollOp::ArgMin; return true; }
    if (op == "ts_arg_max" || op == "arg_max") { out = FastRollOp::ArgMax; return true; }
    if (op == "ts_decay_linear" || op == "decay_linear") { out = FastRollOp::DecayLinear; return true; }
    if (op == "ts_ema" || op == "ema" || op == "ts_ewm" || op == "ewm") { out = FastRollOp::Ema; return true; }
    if (op == "ts_rank" || op == "rank") { out = FastRollOp::Rank; return true; }
    if (op == "ts_quantile" || op == "quantile") { out = FastRollOp::Quantile; return true; }
    return false;
}

class FastRollingNode {
public:
    FastRollingNode(FastRollOp op, std::size_t window, int ddof, std::size_t n_symbols,
                    double constant = 0.0, std::string driver = "gaussian")
        : op_(op),
          window_(std::max<std::size_t>(1, window)),
          ddof_(ddof),
          n_symbols_(n_symbols),
          cap_(window_),
          constant_(constant),
          driver_(std::move(driver)) {
        alloc(n_symbols_);
    }

    void reset() {
        std::fill(ring_.begin(), ring_.end(), kNaN);
        std::fill(sum_.begin(), sum_.end(), 0.0);
        std::fill(sum_sq_.begin(), sum_sq_.end(), 0.0);
        std::fill(shift_.begin(), shift_.end(), 0.0);
        std::fill(has_shift_.begin(), has_shift_.end(), 0U);
        std::fill(w_sum_.begin(), w_sum_.end(), 0.0);
        std::fill(finite_cnt_.begin(), finite_cnt_.end(), 0U);
        std::fill(inf_cnt_.begin(), inf_cnt_.end(), 0U);
        std::fill(ema_state_.begin(), ema_state_.end(), kNaN);
        std::fill(deq_head_.begin(), deq_head_.end(), 0U);
        std::fill(deq_len_.begin(), deq_len_.end(), 0U);
        head_ = 0;
        filled_ = 0;
        step_ = 0;
    }

    void set_axis(const std::vector<std::string>& old_syms, const std::vector<std::string>& new_syms) {
        if (old_syms == new_syms) return;
        std::unordered_map<std::string, std::size_t> old_map;
        old_map.reserve(old_syms.size());
        for (std::size_t i = 0; i < old_syms.size(); ++i) old_map[old_syms[i]] = i;

        const std::size_t new_n = new_syms.size();
        const bool uses_ring = (op_ != FastRollOp::Ema);
        const bool uses_deq = is_deque_op();
        const bool uses_moments = is_moment_op();
        const bool uses_decay = (op_ == FastRollOp::DecayLinear);

        std::vector<double> new_ring(uses_ring ? cap_ * new_n : 0U, kNaN);
        std::vector<double> new_sum(uses_moments || uses_decay ? new_n : 0U, 0.0);
        std::vector<double> new_sum_sq(uses_moments ? new_n : 0U, 0.0);
        std::vector<double> new_shift(uses_moments ? new_n : 0U, 0.0);
        std::vector<std::uint8_t> new_has_shift(uses_moments ? new_n : 0U, 0U);
        std::vector<double> new_w_sum(uses_decay ? new_n : 0U, 0.0);
        std::vector<std::size_t> new_cnt(uses_ring ? new_n : 0U, 0U);
        std::vector<std::size_t> new_inf(uses_ring ? new_n : 0U, 0U);
        std::vector<double> new_ema(op_ == FastRollOp::Ema ? new_n : 0U, kNaN);
        std::vector<std::uint64_t> new_deq_idx(uses_deq ? new_n * cap_ : 0U, 0ULL);
        std::vector<double> new_deq_val(uses_deq ? new_n * cap_ : 0U, kNaN);
        std::vector<std::size_t> new_deq_head(uses_deq ? new_n : 0U, 0U);
        std::vector<std::size_t> new_deq_len(uses_deq ? new_n : 0U, 0U);

        for (std::size_t j = 0; j < new_n; ++j) {
            auto it = old_map.find(new_syms[j]);
            if (it == old_map.end()) continue;
            const std::size_t oi = it->second;
            if (uses_ring) {
                for (std::size_t r = 0; r < cap_; ++r) {
                    new_ring[r * new_n + j] = ring_[r * n_symbols_ + oi];
                }
                new_cnt[j] = finite_cnt_[oi];
                new_inf[j] = inf_cnt_[oi];
            }
            if (uses_moments || uses_decay) new_sum[j] = sum_[oi];
            if (uses_moments) {
                new_sum_sq[j] = sum_sq_[oi];
                new_shift[j] = shift_[oi];
                new_has_shift[j] = has_shift_[oi];
            }
            if (uses_decay) new_w_sum[j] = w_sum_[oi];
            if (op_ == FastRollOp::Ema) new_ema[j] = ema_state_[oi];
            if (uses_deq) {
                std::memcpy(new_deq_idx.data() + j * cap_, deq_idx_.data() + oi * cap_, cap_ * sizeof(std::uint64_t));
                std::memcpy(new_deq_val.data() + j * cap_, deq_val_.data() + oi * cap_, cap_ * sizeof(double));
                new_deq_head[j] = deq_head_[oi];
                new_deq_len[j] = deq_len_[oi];
            }
        }
        ring_ = std::move(new_ring);
        sum_ = std::move(new_sum);
        sum_sq_ = std::move(new_sum_sq);
        shift_ = std::move(new_shift);
        has_shift_ = std::move(new_has_shift);
        w_sum_ = std::move(new_w_sum);
        finite_cnt_ = std::move(new_cnt);
        inf_cnt_ = std::move(new_inf);
        ema_state_ = std::move(new_ema);
        deq_idx_ = std::move(new_deq_idx);
        deq_val_ = std::move(new_deq_val);
        deq_head_ = std::move(new_deq_head);
        deq_len_ = std::move(new_deq_len);
        n_symbols_ = new_n;
    }

    void rescale_columns(const std::vector<std::size_t>& cols,
                         const std::vector<double>& scales,
                         const std::vector<std::uint8_t>& reset_mask) {
        const std::size_t m = cols.size();
        const bool track_moments = is_moment_op();
        const bool need_sq = (op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore);
        const bool is_decay = (op_ == FastRollOp::DecayLinear);
        const bool uses_deq = is_deque_op();
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t col = cols[k];
            if (col >= n_symbols_) continue;
            const bool do_reset = k < reset_mask.size() && reset_mask[k] != 0;
            const double s = k < scales.size() ? scales[k] : 1.0;
            if (op_ == FastRollOp::Ema) {
                if (do_reset) {
                    ema_state_[col] = kNaN;
                } else if (s != 1.0 && std::isfinite(ema_state_[col])) {
                    const double nv = ema_state_[col] * s;
                    ema_state_[col] = std::isfinite(nv) ? nv : kNaN;
                }
                continue;
            }
            if (do_reset) {
                for (std::size_t r = 0; r < cap_; ++r) ring_[r * n_symbols_ + col] = kNaN;
                finite_cnt_[col] = 0U;
                inf_cnt_[col] = 0U;
                if (track_moments) {
                    sum_[col] = 0.0;
                    sum_sq_[col] = 0.0;
                    shift_[col] = 0.0;
                    has_shift_[col] = 0U;
                }
                if (is_decay) {
                    sum_[col] = 0.0;
                    w_sum_[col] = 0.0;
                }
                if (uses_deq) {
                    deq_head_[col] = 0U;
                    deq_len_[col] = 0U;
                }
                continue;
            }
            if (s == 1.0) continue;
            for (std::size_t r = 0; r < cap_; ++r) {
                double& cell = ring_[r * n_symbols_ + col];
                if (std::isfinite(cell)) {
                    const double nv = cell * s;
                    cell = std::isfinite(nv) ? nv : kNaN;
                }
            }
            if (track_moments) {
                recompute_moments_col(col, need_sq);
            } else if (is_decay) {
                recompute_decay_col(col);
            } else if (uses_deq) {
                rebuild_deque_col(col);
            }
        }
    }

    void update(const DoubleView& x, std::vector<double>& out) {
        out.assign(n_symbols_, kNaN);
        if (n_symbols_ == 0) return;

        if (op_ == FastRollOp::Ema) {
            const double alpha = 2.0 / static_cast<double>(window_ + 1U);
            const double one_m_a = 1.0 - alpha;
            double* __restrict__ ema = ema_state_.data();
            double* __restrict__ dst = out.data();
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                const double v = x.at(i);
                if (!std::isfinite(v)) {
                    dst[i] = ema[i];
                    continue;
                }
                if (!std::isfinite(ema[i])) {
                    ema[i] = v;
                } else {
                    ema[i] = alpha * v + one_m_a * ema[i];
                }
                dst[i] = ema[i];
            }
            if (filled_ < cap_) ++filled_;
            ++step_;
            return;
        }

        const bool evicting = (filled_ == cap_);
        const std::size_t write_slot = head_;
        double* write_row = ring_.data() + write_slot * n_symbols_;

        if (op_ == FastRollOp::Delay || op_ == FastRollOp::Delta || op_ == FastRollOp::Returns) {
            double* __restrict__ dst = out.data();
            if (evicting) {
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    const double old_v = write_row[i];
                    const double new_v = x.at(i);
                    write_row[i] = new_v;
                    if (op_ == FastRollOp::Delay) {
                        dst[i] = old_v;
                    } else if (op_ == FastRollOp::Delta) {
                        dst[i] = (std::isfinite(new_v) && std::isfinite(old_v)) ? (new_v - old_v) : kNaN;
                    } else {
                        dst[i] = (std::isfinite(new_v) && std::isfinite(old_v) && old_v != 0.0)
                                     ? (new_v / old_v - 1.0)
                                     : kNaN;
                    }
                }
            } else {
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    write_row[i] = x.at(i);
                }
            }
            advance_head();
            return;
        }

        if (is_moment_op()) {
            const bool need_sq = (op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore);
            const bool periodic_refresh = (step_ > 0 && (step_ % kRefreshInterval) == 0 && filled_ == cap_);
            double* __restrict__ s_arr = sum_.data();
            double* __restrict__ sq_arr = sum_sq_.data();
            double* __restrict__ sh_arr = shift_.data();
            std::uint8_t* __restrict__ hsh_arr = has_shift_.data();
            std::size_t* __restrict__ cnt_arr = finite_cnt_.data();
            std::size_t* __restrict__ inf_arr = inf_cnt_.data();

            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (evicting) {
                    const double old_v = write_row[i];
                    if (std::isfinite(old_v)) {
                        const double d = old_v - sh_arr[i];
                        s_arr[i] -= d;
                        if (need_sq) sq_arr[i] -= d * d;
                        --cnt_arr[i];
                    } else if (std::isinf(old_v)) {
                        --inf_arr[i];
                    }
                }
                const double new_v = x.at(i);
                write_row[i] = new_v;
                if (std::isfinite(new_v)) {
                    if (!hsh_arr[i]) {
                        sh_arr[i] = new_v;
                        hsh_arr[i] = 1U;
                    }
                    const double d = new_v - sh_arr[i];
                    s_arr[i] += d;
                    if (need_sq) sq_arr[i] += d * d;
                    ++cnt_arr[i];
                } else if (std::isinf(new_v)) {
                    ++inf_arr[i];
                }
            }
            advance_head();
            if (periodic_refresh) {
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    recompute_moments_col(i, need_sq);
                }
            }
            if (filled_ < cap_) return;

            double* __restrict__ dst = out.data();
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (inf_arr[i] > 0) continue;
                const std::size_t cnt = cnt_arr[i];
                if (cnt == 0) continue;
                const double sh = sh_arr[i];
                const double d_mean = s_arr[i] / static_cast<double>(cnt);
                if (op_ == FastRollOp::Sum) {
                    dst[i] = s_arr[i] + static_cast<double>(cnt) * sh;
                } else if (op_ == FastRollOp::Mean) {
                    dst[i] = sh + d_mean;
                } else if (op_ == FastRollOp::AvDiff) {
                    const double cur = write_row[i];
                    if (std::isfinite(cur)) {
                        dst[i] = (cur - sh) - d_mean;
                    }
                } else {
                    if (cnt <= static_cast<std::size_t>(ddof_)) continue;
                    double var_num = sq_arr[i] - static_cast<double>(cnt) * d_mean * d_mean;
                    if (var_num < 0.0) var_num = 0.0;
                    const double sd = std::sqrt(var_num / static_cast<double>(cnt - static_cast<std::size_t>(ddof_)));
                    if (op_ == FastRollOp::StdDev) {
                        dst[i] = sd;
                    } else {
                        const double cur = write_row[i];
                        if (std::isfinite(cur) && sd > 0.0) {
                            dst[i] = ((cur - sh) - d_mean) / sd;
                        }
                    }
                }
            }
            return;
        }

        if (is_deque_op()) {
            // O(1) amortized monotonic deque per symbol!
            // Tie-breaking: newest bar wins (matches BrainTemporal rbegin() bit-for-bit).
            const bool is_min = (op_ == FastRollOp::Min || op_ == FastRollOp::ArgMin);
            const bool is_arg = (op_ == FastRollOp::ArgMin || op_ == FastRollOp::ArgMax);
            const std::uint64_t cur_step = step_;
            const std::uint64_t expire_cutoff = (cur_step >= cap_) ? (cur_step - cap_) : std::numeric_limits<std::uint64_t>::max();
            const bool ready = (filled_ + 1 >= cap_);

            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (evicting) {
                    const double old_v = write_row[i];
                    if (std::isinf(old_v)) --inf_cnt_[i];
                }
                const double v = x.at(i);
                write_row[i] = v;
                if (std::isinf(v)) ++inf_cnt_[i];

                std::uint64_t* idx_q = deq_idx_.data() + i * cap_;
                double* val_q = deq_val_.data() + i * cap_;
                std::size_t d_head = deq_head_[i];
                std::size_t d_len = deq_len_[i];

                // Expire front elements outside [cur_step - cap_ + 1, cur_step]
                if (expire_cutoff != std::numeric_limits<std::uint64_t>::max()) {
                    while (d_len > 0 && idx_q[d_head] <= expire_cutoff) {
                        d_head = (d_head + 1 == cap_) ? 0 : (d_head + 1);
                        --d_len;
                    }
                }
                if (std::isfinite(v)) {
                    if (is_min) {
                        while (d_len > 0) {
                            const std::size_t back_pos = (d_head + d_len - 1) % cap_;
                            if (val_q[back_pos] >= v) {
                                --d_len;
                            } else {
                                break;
                            }
                        }
                    } else {
                        while (d_len > 0) {
                            const std::size_t back_pos = (d_head + d_len - 1) % cap_;
                            if (val_q[back_pos] <= v) {
                                --d_len;
                            } else {
                                break;
                            }
                        }
                    }
                    const std::size_t push_pos = (d_head + d_len) % cap_;
                    idx_q[push_pos] = cur_step;
                    val_q[push_pos] = v;
                    ++d_len;
                }
                deq_head_[i] = d_head;
                deq_len_[i] = d_len;

                if (ready && d_len > 0 && inf_cnt_[i] == 0) {
                    out[i] = is_arg ? static_cast<double>(cur_step - idx_q[d_head]) : val_q[d_head];
                }
            }
            advance_head();
            return;
        }

        if (op_ == FastRollOp::DecayLinear) {
            // O(1) incremental recurrence for all-finite windows + periodic drift refresh;
            // exact weighted-denominator fallback only for columns containing NaNs.
            const bool periodic_refresh = (step_ > 0 && (step_ % kRefreshInterval) == 0 && filled_ == cap_);
            const double w_cap = static_cast<double>(cap_);
            const double inv_full_den = 2.0 / (w_cap * (w_cap + 1.0));
            double* __restrict__ s_arr = sum_.data();
            double* __restrict__ ws_arr = w_sum_.data();
            std::size_t* __restrict__ cnt_arr = finite_cnt_.data();
            std::size_t* __restrict__ inf_arr = inf_cnt_.data();

            for (std::size_t i = 0; i < n_symbols_; ++i) {
                double old_v = kNaN;
                if (evicting) {
                    old_v = write_row[i];
                    if (std::isfinite(old_v)) --cnt_arr[i];
                    else if (std::isinf(old_v)) --inf_arr[i];
                }
                const double new_v = x.at(i);
                write_row[i] = new_v;
                const bool new_fin = std::isfinite(new_v);
                if (new_fin) ++cnt_arr[i];
                else if (std::isinf(new_v)) ++inf_arr[i];

                const double prev_sum = s_arr[i];
                const double eff_old = (evicting && std::isfinite(old_v)) ? old_v : 0.0;
                const double eff_new = new_fin ? new_v : 0.0;
                if (!evicting) {
                    // During warmup (filled_ < cap_), new item enters at current length (filled_ + 1)
                    // Wait: exact recurrence when pushing into growing prefix [1..k]:
                    // Every existing item's weight stays the same during warmup? No!
                    // In chronological order, oldest has weight 1, newest has weight k.
                    // When we shift from length k to k+1, existing items keep weights 1..k,
                    // and the new item gets weight k+1!
                    ws_arr[i] += static_cast<double>(filled_ + 1) * eff_new;
                    s_arr[i] = prev_sum + eff_new;
                } else {
                    // Full window eviction: weights of all surviving elements decrease by 1 (total -prev_sum),
                    // oldest had weight 1 so it drops to 0 automatically via -prev_sum!
                    // New element enters with weight cap_.
                    ws_arr[i] = ws_arr[i] - prev_sum + w_cap * eff_new;
                    s_arr[i] = prev_sum - eff_old + eff_new;
                }
            }
            advance_head();
            if (periodic_refresh) {
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    if (cnt_arr[i] == cap_) recompute_decay_col(i);
                }
            }
            if (filled_ < cap_) return;

            double* __restrict__ dst = out.data();
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (inf_arr[i] > 0 || cnt_arr[i] == 0) continue;
                if (cnt_arr[i] == cap_) {
                    dst[i] = ws_arr[i] * inv_full_den;
                } else {
                    // Sparse NaN fallback: exact weighted average over finite entries only
                    double num = 0.0, den = 0.0;
                    for (std::size_t age = 0; age < cap_; ++age) {
                        const std::size_t slot = (head_ + age) % cap_;
                        const double v = ring_[slot * n_symbols_ + i];
                        if (std::isfinite(v)) {
                            const double w = static_cast<double>(age + 1);
                            num += w * v;
                            den += w;
                        }
                    }
                    if (den > 0.0) dst[i] = num / den;
                }
            }
            return;
        }

        if (op_ == FastRollOp::Rank || op_ == FastRollOp::Quantile) {
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (evicting) {
                    const double old_v = write_row[i];
                    if (std::isfinite(old_v)) --finite_cnt_[i];
                    else if (std::isinf(old_v)) --inf_cnt_[i];
                }
                const double new_v = x.at(i);
                write_row[i] = new_v;
                if (std::isfinite(new_v)) ++finite_cnt_[i];
                else if (std::isinf(new_v)) ++inf_cnt_[i];
            }
            advance_head();
            if (filled_ < cap_) return;

            const double* ring_ptr = ring_.data();
            const std::size_t n = n_symbols_;
            const std::size_t w = cap_;
            const bool is_rank = (op_ == FastRollOp::Rank);
            const double c_off = constant_;
            const std::string& drv = driver_;

            fp::parallel_for(n, w * 2, [&](std::size_t i) {
                if (inf_cnt_[i] > 0) return;
                const std::size_t cnt = finite_cnt_[i];
                if (cnt == 0) return;
                const double cur = write_row[i];
                if (!std::isfinite(cur)) return;
                std::size_t lower = 0, equal = 0;
                for (std::size_t r = 0; r < w; ++r) {
                    const double v = ring_ptr[r * n + i];
                    if (std::isfinite(v)) {
                        lower += static_cast<std::size_t>(v < cur);
                        equal += static_cast<std::size_t>(v == cur);
                    }
                }
                const double midpoint = static_cast<double>(lower) + 0.5 * static_cast<double>(equal - 1);
                if (is_rank) {
                    out[i] = (cnt == 1 ? 0.5 : (midpoint / static_cast<double>(cnt - 1))) + c_off;
                } else {
                    const double p = (midpoint + 0.5) / static_cast<double>(cnt);
                    out[i] = ops::brain_distribution_quantile(p, drv);
                }
            });
        }
    }

private:
    bool is_moment_op() const noexcept {
        return op_ == FastRollOp::Mean || op_ == FastRollOp::Sum ||
               op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore ||
               op_ == FastRollOp::AvDiff;
    }

    bool is_deque_op() const noexcept {
        return op_ == FastRollOp::Min || op_ == FastRollOp::Max ||
               op_ == FastRollOp::ArgMin || op_ == FastRollOp::ArgMax;
    }

    void recompute_moments_col(std::size_t col, bool need_sq) {
        std::size_t cnt = 0, infc = 0;
        double sh = 0.0;
        bool found_sh = false;
        const std::size_t active = std::min(filled_, cap_);
        for (std::size_t age = 0; age < active; ++age) {
            const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
            const double v = ring_[slot * n_symbols_ + col];
            if (std::isfinite(v)) {
                if (!found_sh) { sh = v; found_sh = true; }
            } else if (std::isinf(v)) {
                ++infc;
            }
        }
        double s = 0.0, sq = 0.0;
        if (found_sh) {
            for (std::size_t age = 0; age < active; ++age) {
                const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
                const double v = ring_[slot * n_symbols_ + col];
                if (std::isfinite(v)) {
                    const double d = v - sh;
                    s += d;
                    if (need_sq) sq += d * d;
                    ++cnt;
                }
            }
        }
        shift_[col] = sh;
        has_shift_[col] = found_sh ? 1U : 0U;
        sum_[col] = s;
        if (need_sq) sum_sq_[col] = sq;
        finite_cnt_[col] = cnt;
        inf_cnt_[col] = infc;
    }

    void recompute_decay_col(std::size_t col) {
        double s = 0.0, ws = 0.0;
        std::size_t cnt = 0, infc = 0;
        const std::size_t active = std::min(filled_, cap_);
        for (std::size_t age = 0; age < active; ++age) {
            const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
            const double v = ring_[slot * n_symbols_ + col];
            if (std::isfinite(v)) {
                s += v;
                ws += static_cast<double>(age + 1) * v;
                ++cnt;
            } else if (std::isinf(v)) {
                ++infc;
            }
        }
        sum_[col] = s;
        w_sum_[col] = ws;
        finite_cnt_[col] = cnt;
        inf_cnt_[col] = infc;
    }

    void rebuild_deque_col(std::size_t col) {
        const bool is_min = (op_ == FastRollOp::Min || op_ == FastRollOp::ArgMin);
        std::uint64_t* idx_q = deq_idx_.data() + col * cap_;
        double* val_q = deq_val_.data() + col * cap_;
        std::size_t d_head = 0, d_len = 0;
        std::size_t infc = 0;
        const std::size_t active = std::min(filled_, cap_);
        const std::uint64_t start_step = (step_ >= active) ? (step_ - active) : 0ULL;
        for (std::size_t age = 0; age < active; ++age) {
            const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
            const double v = ring_[slot * n_symbols_ + col];
            if (std::isinf(v)) { ++infc; continue; }
            if (!std::isfinite(v)) continue;
            if (is_min) {
                while (d_len > 0 && val_q[(d_head + d_len - 1) % cap_] >= v) --d_len;
            } else {
                while (d_len > 0 && val_q[(d_head + d_len - 1) % cap_] <= v) --d_len;
            }
            const std::size_t pos = (d_head + d_len) % cap_;
            idx_q[pos] = start_step + age;
            val_q[pos] = v;
            ++d_len;
        }
        deq_head_[col] = d_head;
        deq_len_[col] = d_len;
        inf_cnt_[col] = infc;
    }

    void alloc(std::size_t n) {
        const bool uses_ring = (op_ != FastRollOp::Ema);
        const bool uses_deq = is_deque_op();
        const bool uses_moments = is_moment_op();
        const bool uses_decay = (op_ == FastRollOp::DecayLinear);

        if (uses_ring) {
            ring_.assign(cap_ * n, kNaN);
            finite_cnt_.assign(n, 0U);
            inf_cnt_.assign(n, 0U);
        }
        if (uses_moments || uses_decay) sum_.assign(n, 0.0);
        if (uses_moments) {
            sum_sq_.assign(n, 0.0);
            shift_.assign(n, 0.0);
            has_shift_.assign(n, 0U);
        }
        if (uses_decay) w_sum_.assign(n, 0.0);
        if (op_ == FastRollOp::Ema) ema_state_.assign(n, kNaN);
        if (uses_deq) {
            deq_idx_.assign(n * cap_, 0ULL);
            deq_val_.assign(n * cap_, kNaN);
            deq_head_.assign(n, 0U);
            deq_len_.assign(n, 0U);
        }
        head_ = 0;
        filled_ = 0;
        step_ = 0;
    }

    void advance_head() {
        head_ = (head_ + 1 == cap_) ? 0 : (head_ + 1);
        if (filled_ < cap_) ++filled_;
        ++step_;
    }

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
// Incremental O(1) Paired Rolling Kernel: ts_covariance, ts_corr, ts_regression(lag=0)
// ============================================================================
enum class FastPairedOp {
    Covariance,
    Corr,
    Regression,
};

bool parse_fast_paired_op(const std::string& op, FastPairedOp& out) {
    if (op == "ts_covariance" || op == "covariance") { out = FastPairedOp::Covariance; return true; }
    if (op == "ts_corr" || op == "corr") { out = FastPairedOp::Corr; return true; }
    if (op == "ts_regression" || op == "regression") { out = FastPairedOp::Regression; return true; }
    return false;
}

class FastPairedRollingNode {
public:
    FastPairedRollingNode(FastPairedOp op, std::size_t window, int rettype, std::size_t n_symbols)
        : op_(op),
          window_(std::max<std::size_t>(1, window)),
          rettype_(rettype),
          n_symbols_(n_symbols),
          cap_(window_) {
        alloc(n_symbols_);
    }

    void set_axis(const std::vector<std::string>& old_syms, const std::vector<std::string>& new_syms) {
        if (old_syms == new_syms) return;
        std::unordered_map<std::string, std::size_t> old_map;
        old_map.reserve(old_syms.size());
        for (std::size_t i = 0; i < old_syms.size(); ++i) old_map[old_syms[i]] = i;

        const std::size_t new_n = new_syms.size();
        std::vector<double> n_rx(cap_ * new_n, kNaN), n_ry(cap_ * new_n, kNaN);
        std::vector<double> n_sx(new_n, 0.0), n_sy(new_n, 0.0);
        std::vector<double> n_sxx(new_n, 0.0), n_syy(new_n, 0.0), n_sxy(new_n, 0.0);
        std::vector<double> n_ax(new_n, 0.0), n_ay(new_n, 0.0);
        std::vector<std::uint8_t> n_ha(new_n, 0U);
        std::vector<std::size_t> n_cnt(new_n, 0U), n_inf(new_n, 0U);

        for (std::size_t j = 0; j < new_n; ++j) {
            auto it = old_map.find(new_syms[j]);
            if (it == old_map.end()) continue;
            const std::size_t oi = it->second;
            for (std::size_t r = 0; r < cap_; ++r) {
                n_rx[r * new_n + j] = ring_x_[r * n_symbols_ + oi];
                n_ry[r * new_n + j] = ring_y_[r * n_symbols_ + oi];
            }
            n_sx[j] = sx_[oi]; n_sy[j] = sy_[oi];
            n_sxx[j] = sxx_[oi]; n_syy[j] = syy_[oi]; n_sxy[j] = sxy_[oi];
            n_ax[j] = ax_[oi]; n_ay[j] = ay_[oi]; n_ha[j] = has_anchor_[oi];
            n_cnt[j] = valid_cnt_[oi]; n_inf[j] = inf_cnt_[oi];
        }
        ring_x_ = std::move(n_rx); ring_y_ = std::move(n_ry);
        sx_ = std::move(n_sx); sy_ = std::move(n_sy);
        sxx_ = std::move(n_sxx); syy_ = std::move(n_syy); sxy_ = std::move(n_sxy);
        ax_ = std::move(n_ax); ay_ = std::move(n_ay); has_anchor_ = std::move(n_ha);
        valid_cnt_ = std::move(n_cnt); inf_cnt_ = std::move(n_inf);
        n_symbols_ = new_n;
    }

    void rescale_columns(const std::vector<std::size_t>& cols,
                         const std::vector<double>& scale_x,
                         const std::vector<double>& scale_y,
                         const std::vector<std::uint8_t>& reset_mask,
                         bool affect_x,
                         bool affect_y) {
        const std::size_t m = cols.size();
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t col = cols[k];
            if (col >= n_symbols_) continue;
            const bool do_reset = k < reset_mask.size() && reset_mask[k] != 0;
            const double rx = k < scale_x.size() ? scale_x[k] : 1.0;
            const double ry = k < scale_y.size() ? scale_y[k] : 1.0;
            if (do_reset) {
                for (std::size_t r = 0; r < cap_; ++r) {
                    if (affect_x) ring_x_[r * n_symbols_ + col] = kNaN;
                    if (affect_y) ring_y_[r * n_symbols_ + col] = kNaN;
                }
                recompute_col(col);
                continue;
            }
            if ((affect_x && rx != 1.0) || (affect_y && ry != 1.0)) {
                for (std::size_t r = 0; r < cap_; ++r) {
                    if (affect_x && rx != 1.0) {
                        double& cx = ring_x_[r * n_symbols_ + col];
                        if (std::isfinite(cx)) {
                            const double nv = cx * rx;
                            cx = std::isfinite(nv) ? nv : kNaN;
                        }
                    }
                    if (affect_y && ry != 1.0) {
                        double& cy = ring_y_[r * n_symbols_ + col];
                        if (std::isfinite(cy)) {
                            const double nv = cy * ry;
                            cy = std::isfinite(nv) ? nv : kNaN;
                        }
                    }
                }
                recompute_col(col);
            }
        }
    }

    void update(const DoubleView& x, const DoubleView& y, std::vector<double>& out) {
        out.assign(n_symbols_, kNaN);
        if (n_symbols_ == 0) return;

        const bool evicting = (filled_ == cap_);
        const std::size_t write_slot = head_;
        double* __restrict__ wx = ring_x_.data() + write_slot * n_symbols_;
        double* __restrict__ wy = ring_y_.data() + write_slot * n_symbols_;
        const bool periodic_refresh = (step_ > 0 && (step_ % kRefreshInterval) == 0 && filled_ == cap_);

        for (std::size_t i = 0; i < n_symbols_; ++i) {
            if (evicting) {
                const double ox = wx[i], oy = wy[i];
                if (std::isinf(ox) || std::isinf(oy)) {
                    --inf_cnt_[i];
                } else if (std::isfinite(ox) && std::isfinite(oy)) {
                    const double dx = ox - ax_[i];
                    const double dy = oy - ay_[i];
                    sx_[i] -= dx;
                    sy_[i] -= dy;
                    sxx_[i] -= dx * dx;
                    syy_[i] -= dy * dy;
                    sxy_[i] -= dx * dy;
                    --valid_cnt_[i];
                }
            }
            const double nx = x.at(i), ny = y.at(i);
            wx[i] = nx;
            wy[i] = ny;
            if (std::isinf(nx) || std::isinf(ny)) {
                ++inf_cnt_[i];
            } else if (std::isfinite(nx) && std::isfinite(ny)) {
                if (!has_anchor_[i]) {
                    ax_[i] = nx;
                    ay_[i] = ny;
                    has_anchor_[i] = 1U;
                }
                const double dx = nx - ax_[i];
                const double dy = ny - ay_[i];
                sx_[i] += dx;
                sy_[i] += dy;
                sxx_[i] += dx * dx;
                syy_[i] += dy * dy;
                sxy_[i] += dx * dy;
                ++valid_cnt_[i];
            }
        }
        advance_head();
        if (periodic_refresh) {
            for (std::size_t i = 0; i < n_symbols_; ++i) recompute_col(i);
        }
        if (filled_ < cap_) return;

        const std::size_t min_cnt = (op_ == FastPairedOp::Covariance) ? 1U : 2U;
        double* __restrict__ dst = out.data();
        for (std::size_t i = 0; i < n_symbols_; ++i) {
            if (inf_cnt_[i] > 0) continue;
            const std::size_t cnt = valid_cnt_[i];
            if (cnt < min_cnt) continue;
            const double inv_n = 1.0 / static_cast<double>(cnt);
            const double mx = sx_[i] * inv_n;
            const double my = sy_[i] * inv_n;
            const double cxx = std::max(0.0, sxx_[i] - sx_[i] * mx);
            const double cyy = std::max(0.0, syy_[i] - sy_[i] * my);
            const double cxy = sxy_[i] - sx_[i] * my;

            if (op_ == FastPairedOp::Covariance) {
                dst[i] = cxy * inv_n;
            } else if (op_ == FastPairedOp::Corr) {
                if (cxx > 0.0 && cyy > 0.0) {
                    dst[i] = std::clamp(cxy / std::sqrt(cxx * cyy), -1.0, 1.0);
                }
            } else {
                // ts_regression: arg0 (x/ring_x_) is dependent y, arg1 (y/ring_y_) is independent x
                if (!(cyy > 0.0)) continue;
                const double mean_y = ax_[i] + mx;
                const double mean_x = ay_[i] + my;
                const double beta = cxy / cyy;
                const double alpha = mean_y - beta * mean_x;
                const double sse = std::max(0.0, cxx - beta * cxy);
                const double cur_y = wx[i];
                const double cur_x = wy[i];
                const double fit = alpha + beta * cur_x;
                switch (rettype_) {
                case 0: if (std::isfinite(cur_y) && std::isfinite(cur_x)) dst[i] = cur_y - fit; break;
                case 1: dst[i] = alpha; break;
                case 2: dst[i] = beta; break;
                case 3: if (std::isfinite(cur_x)) dst[i] = fit; break;
                case 4: dst[i] = sse; break;
                case 5: dst[i] = cxx; break;
                case 6: if (cxx > 0.0) dst[i] = 1.0 - sse / cxx; break;
                case 7: if (cnt > 2) dst[i] = sse / static_cast<double>(cnt - 2); break;
                case 8: if (cnt > 2) dst[i] = std::sqrt(sse / static_cast<double>(cnt - 2) / cyy); break;
                case 9: if (cnt > 2) dst[i] = std::sqrt(sse / static_cast<double>(cnt - 2) * (inv_n + mean_x * mean_x / cyy)); break;
                }
            }
        }
    }

private:
    void recompute_col(std::size_t col) {
        std::size_t cnt = 0, infc = 0;
        double ax = 0.0, ay = 0.0;
        bool has_a = false;
        const std::size_t active = std::min(filled_, cap_);
        for (std::size_t age = 0; age < active; ++age) {
            const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
            const double vx = ring_x_[slot * n_symbols_ + col];
            const double vy = ring_y_[slot * n_symbols_ + col];
            if (std::isinf(vx) || std::isinf(vy)) {
                ++infc;
            } else if (std::isfinite(vx) && std::isfinite(vy)) {
                if (!has_a) { ax = vx; ay = vy; has_a = true; }
            }
        }
        double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
        if (has_a) {
            for (std::size_t age = 0; age < active; ++age) {
                const std::size_t slot = (filled_ == cap_) ? ((head_ + age) % cap_) : age;
                const double vx = ring_x_[slot * n_symbols_ + col];
                const double vy = ring_y_[slot * n_symbols_ + col];
                if (std::isfinite(vx) && std::isfinite(vy)) {
                    const double dx = vx - ax;
                    const double dy = vy - ay;
                    sx += dx; sy += dy;
                    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
                    ++cnt;
                }
            }
        }
        ax_[col] = ax; ay_[col] = ay; has_anchor_[col] = has_a ? 1U : 0U;
        sx_[col] = sx; sy_[col] = sy;
        sxx_[col] = sxx; syy_[col] = syy; sxy_[col] = sxy;
        valid_cnt_[col] = cnt; inf_cnt_[col] = infc;
    }

    void alloc(std::size_t n) {
        ring_x_.assign(cap_ * n, kNaN);
        ring_y_.assign(cap_ * n, kNaN);
        sx_.assign(n, 0.0); sy_.assign(n, 0.0);
        sxx_.assign(n, 0.0); syy_.assign(n, 0.0); sxy_.assign(n, 0.0);
        ax_.assign(n, 0.0); ay_.assign(n, 0.0);
        has_anchor_.assign(n, 0U);
        valid_cnt_.assign(n, 0U);
        inf_cnt_.assign(n, 0U);
        head_ = 0; filled_ = 0; step_ = 0;
    }

    void advance_head() {
        head_ = (head_ + 1 == cap_) ? 0 : (head_ + 1);
        if (filled_ < cap_) ++filled_;
        ++step_;
    }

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
// Unified OperatorContext (scoped per callback, reusable across chunks)
// ============================================================================
struct OpKey {
    std::string scope;
    std::size_t call_idx;
    std::string op;
    std::size_t period;

    bool operator==(const OpKey& o) const = default;
};

struct OpKeyHash {
    std::size_t operator()(const OpKey& k) const noexcept {
        std::size_t h1 = std::hash<std::string>{}(k.scope);
        std::size_t h2 = std::hash<std::size_t>{}(k.call_idx);
        std::size_t h3 = std::hash<std::string>{}(k.op);
        std::size_t h4 = std::hash<std::size_t>{}(k.period);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL) ^ (h3 << 1) ^ (h4 << 7);
    }
};

struct OperatorContext {
    std::vector<std::string> symbols;
    std::unordered_map<OpKey, std::unique_ptr<FastRollingNode>, OpKeyHash> fast_ts;
    std::unordered_map<OpKey, std::unique_ptr<FastPairedRollingNode>, OpKeyHash> fast_paired_ts;
    std::unordered_map<OpKey, std::unique_ptr<ops::BrainTemporal>, OpKeyHash> brain_ts;
    std::unordered_map<OpKey, std::unique_ptr<ops::BrainCross>, OpKeyHash> brain_cs;
    std::vector<double> scratch;
    std::vector<std::size_t> cs_idx_scratch;
    std::vector<std::uint8_t> ones_mask;

    std::uint64_t fast_rolling_calls = 0;
    std::uint64_t brain_temporal_calls = 0;
    std::uint64_t brain_cross_calls = 0;
    std::uint64_t fast_cs_calls = 0;
    std::uint64_t elem_calls = 0;

    explicit OperatorContext(std::vector<std::string> syms) : symbols(std::move(syms)) {
        ones_mask.assign(symbols.size(), 1U);
    }

    void set_symbols(std::vector<std::string> new_syms) {
        if (new_syms == symbols) return;
        for (auto& [k, node] : fast_ts) node->set_axis(symbols, new_syms);
        for (auto& [k, node] : fast_paired_ts) node->set_axis(symbols, new_syms);
        for (auto& [k, node] : brain_ts) node->set_axis(new_syms);
        for (auto& [k, node] : brain_cs) node->set_axis(new_syms);
        symbols = std::move(new_syms);
        ones_mask.assign(symbols.size(), 1U);
    }

    void reset() {
        fast_ts.clear();
        fast_paired_ts.clear();
        brain_ts.clear();
        brain_cs.clear();
        fast_rolling_calls = 0;
        brain_temporal_calls = 0;
        brain_cross_calls = 0;
        fast_cs_calls = 0;
        elem_calls = 0;
    }
};

OperatorContext& get_ctx(PyObject* capsule) {
    auto* ctx = static_cast<OperatorContext*>(PyCapsule_GetPointer(capsule, kCtxTag));
    if (!ctx) throw std::invalid_argument("Invalid unified operator context handle");
    return *ctx;
}

void drop_ctx(PyObject* capsule) {
    delete static_cast<OperatorContext*>(PyCapsule_GetPointer(capsule, kCtxTag));
}

// Fast C++ cross-sectional rank (average ties, [0, 1] unit normalized, ascending/descending)
void fast_cs_rank(const DoubleView& x, std::size_t n, bool ascending,
                  std::vector<std::size_t>& valid_idx, std::vector<double>& out) {
    out.assign(n, kNaN);
    valid_idx.clear();
    if (valid_idx.capacity() < n) valid_idx.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(x.at(i))) valid_idx.push_back(i);
    }
    const std::size_t m = valid_idx.size();
    if (m == 0) return;
    if (m == 1) {
        out[valid_idx[0]] = 0.5;
        return;
    }
    if (x.is_scalar) {
        for (std::size_t i = 0; i < m; ++i) out[valid_idx[i]] = 0.5;
        return;
    }
    const double* __restrict__ ptr = x.data;
    if (ascending) {
        std::sort(valid_idx.begin(), valid_idx.end(), [ptr](std::size_t a, std::size_t b) {
            return ptr[a] < ptr[b];
        });
    } else {
        std::sort(valid_idx.begin(), valid_idx.end(), [ptr](std::size_t a, std::size_t b) {
            return ptr[a] > ptr[b];
        });
    }
    const double inv_denom = 1.0 / static_cast<double>(m - 1);
    std::size_t i = 0;
    while (i < m) {
        std::size_t j = i + 1;
        const double vi = ptr[valid_idx[i]];
        while (j < m && ptr[valid_idx[j]] == vi) ++j;
        const double avg_rank = 0.5 * static_cast<double>(i + j - 1) * inv_denom;
        for (std::size_t k = i; k < j; ++k) {
            out[valid_idx[k]] = avg_rank;
        }
        i = j;
    }
}

void fast_cs_demean(const DoubleView& x, std::size_t n, std::vector<double>& out) {
    out.assign(n, kNaN);
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            sum += v;
            ++cnt;
        }
    }
    if (cnt == 0) return;
    const double mean = sum / static_cast<double>(cnt);
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) out[i] = v - mean;
    }
}

void fast_cs_zscore(const DoubleView& x, std::size_t n, int ddof, std::vector<double>& out) {
    out.assign(n, kNaN);
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            sum += v;
            ++cnt;
        }
    }
    if (cnt <= static_cast<std::size_t>(ddof) || cnt < 2) return;
    const double mean = sum / static_cast<double>(cnt);
    double sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            const double d = v - mean;
            sq += d * d;
        }
    }
    const double sd = std::sqrt(sq / static_cast<double>(cnt - static_cast<std::size_t>(ddof)));
    if (!(sd > 0.0)) return;
    const double inv_sd = 1.0 / sd;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) out[i] = (v - mean) * inv_sd;
    }
}

void parse_options(PyObject* opt_dict, std::map<std::string, double>& nums, std::map<std::string, std::string>& strs) {
    if (!opt_dict || opt_dict == Py_None) return;
    if (!PyDict_Check(opt_dict)) throw std::invalid_argument("options must be a dict or None");
    Py_ssize_t pos = 0;
    PyObject *k = nullptr, *v = nullptr;
    while (PyDict_Next(opt_dict, &pos, &k, &v)) {
        const std::string key = py_to_str(k);
        if (PyUnicode_Check(v)) {
            strs[key] = py_to_str(v);
        } else if (PyBool_Check(v)) {
            nums[key] = (v == Py_True) ? 1.0 : 0.0;
        } else {
            const double val = PyFloat_AsDouble(v);
            if (PyErr_Occurred()) throw std::invalid_argument("Invalid numeric option: " + key);
            nums[key] = val;
        }
    }
}

}  // namespace

PyObject* op_context_create(PyObject*, PyObject* args) {
    try {
        PyObject* syms_obj = nullptr;
        if (!PyArg_ParseTuple(args, "O:op_context_create", &syms_obj)) return nullptr;
        auto ctx = std::make_unique<OperatorContext>(py_to_str_vec(syms_obj));
        PyObject* cap = PyCapsule_New(ctx.get(), kCtxTag, drop_ctx);
        if (cap) ctx.release();
        return cap;
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_set_symbols(PyObject*, PyObject* args) {
    try {
        PyObject *cap = nullptr, *syms_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OO:op_context_set_symbols", &cap, &syms_obj)) return nullptr;
        get_ctx(cap).set_symbols(py_to_str_vec(syms_obj));
        Py_RETURN_NONE;
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_rescale_columns(PyObject*, PyObject* args) {
    try {
        PyObject *cap = nullptr, *node_specs = nullptr, *cols_obj = nullptr;
        PyObject *p_scales_obj = nullptr, *v_scales_obj = nullptr, *reset_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OOOOOO:op_context_rescale_columns",
                              &cap, &node_specs, &cols_obj, &p_scales_obj, &v_scales_obj, &reset_obj)) {
            return nullptr;
        }
        auto& ctx = get_ctx(cap);
        OwnedPy cols_seq(PySequence_Fast(cols_obj, "changed_cols must be a sequence"));
        if (!cols_seq.obj) return nullptr;
        const std::size_t m = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(cols_seq.obj));
        if (m == 0) Py_RETURN_NONE;

        std::vector<std::size_t> cols(m);
        for (std::size_t i = 0; i < m; ++i) {
            const long long c = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(cols_seq.obj, static_cast<Py_ssize_t>(i)));
            if (PyErr_Occurred() || c < 0) throw std::invalid_argument("changed_cols must contain non-negative integers");
            cols[i] = static_cast<std::size_t>(c);
        }

        DoubleView p_view(p_scales_obj);
        DoubleView v_view(v_scales_obj);
        OwnedPy reset_seq(PySequence_Fast(reset_obj, "reset_mask must be a sequence"));
        if (!reset_seq.obj) return nullptr;
        if (static_cast<std::size_t>(PySequence_Fast_GET_SIZE(reset_seq.obj)) != m) {
            throw std::invalid_argument("reset_mask length must match changed_cols");
        }
        std::vector<double> p_scales(m, 1.0), v_scales(m, 1.0), ones(m, 1.0);
        std::vector<std::uint8_t> reset_mask(m, 0U);
        for (std::size_t i = 0; i < m; ++i) {
            p_scales[i] = p_view.at(i);
            v_scales[i] = v_view.at(i);
            reset_mask[i] = PyObject_IsTrue(PySequence_Fast_GET_ITEM(reset_seq.obj, static_cast<Py_ssize_t>(i))) ? 1U : 0U;
        }

        OwnedPy specs_seq(PySequence_Fast(node_specs, "node_specs must be a sequence"));
        if (!specs_seq.obj) return nullptr;
        const Py_ssize_t n_specs = PySequence_Fast_GET_SIZE(specs_seq.obj);
        for (Py_ssize_t s = 0; s < n_specs; ++s) {
            PyObject* item = PySequence_Fast_GET_ITEM(specs_seq.obj, s);
            const char* scope_c = nullptr;
            unsigned long long call_idx = 0;
            const char* op_c = nullptr;
            unsigned long long period = 1;
            int deg_x = 0;
            int deg_y = 0;
            if (!PyArg_ParseTuple(item, "sKsKii", &scope_c, &call_idx, &op_c, &period, &deg_x, &deg_y)) {
                return nullptr;
            }
            if (deg_x == 0 && deg_y == 0) continue;
            OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), std::string(op_c), static_cast<std::size_t>(period)};
            const auto& sx = (deg_x > 0) ? p_scales : ((deg_x < 0) ? v_scales : ones);
            const auto& sy = (deg_y > 0) ? p_scales : ((deg_y < 0) ? v_scales : ones);
            if (auto it = ctx.fast_ts.find(key); it != ctx.fast_ts.end()) {
                it->second->rescale_columns(cols, sx, reset_mask);
            } else if (auto it_p = ctx.fast_paired_ts.find(key); it_p != ctx.fast_paired_ts.end()) {
                it_p->second->rescale_columns(cols, sx, sy, reset_mask, deg_x != 0, deg_y != 0);
            } else if (auto it2 = ctx.brain_ts.find(key); it2 != ctx.brain_ts.end()) {
                it2->second->rescale_columns(cols, sx, sy, reset_mask, deg_x != 0, deg_y != 0);
            }
        }
        Py_RETURN_NONE;
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_reset(PyObject*, PyObject* args) {
    try {
        PyObject* cap = nullptr;
        if (!PyArg_ParseTuple(args, "O:op_context_reset", &cap)) return nullptr;
        get_ctx(cap).reset();
        Py_RETURN_NONE;
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_call_ts(PyObject*, PyObject* args) {
    try {
        PyObject *cap = nullptr, *args_seq = nullptr, *opts_obj = nullptr;
        const char* scope_c = nullptr;
        const char* op_c = nullptr;
        unsigned long long call_idx = 0;
        long long time_ns = 0;
        if (!PyArg_ParseTuple(args, "OsKsLOO:op_context_call_ts",
                              &cap, &scope_c, &call_idx, &op_c, &time_ns, &args_seq, &opts_obj)) {
            return nullptr;
        }
        auto& ctx = get_ctx(cap);
        const std::string op(op_c);
        std::map<std::string, double> nums;
        std::map<std::string, std::string> strs;
        parse_options(opts_obj, nums, strs);
        const std::size_t period = nums.contains("period") ? static_cast<std::size_t>(std::max(1.0, nums["period"])) : 1;
        const int ddof = nums.contains("ddof") ? static_cast<int>(nums["ddof"]) : 0;

        OwnedPy seq(PySequence_Fast(args_seq, "args must be a sequence"));
        if (!seq.obj) return nullptr;
        const std::size_t n_args = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq.obj));
        const std::size_t n_syms = ctx.symbols.size();

        // 1. Fast incremental O(1) / O(1)-amortized ring-buffer path for 1-arg hot rolling ops
        FastRollOp fast_op;
        const bool dense = nums.contains("dense") && nums["dense"] != 0.0;
        const bool valid_obs = nums.contains("valid_observations") && nums["valid_observations"] != 0.0;
        if (n_args == 1 && !dense && !valid_obs && parse_fast_roll_op(op, fast_op)) {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            if (!x.is_scalar && x.size != n_syms) {
                throw std::invalid_argument("TS input vector length does not match symbol axis");
            }
            OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), op, period};
            auto it = ctx.fast_ts.find(key);
            if (it == ctx.fast_ts.end()) {
                const double constant = nums.contains("constant") ? nums["constant"] : 0.0;
                const std::string driver = strs.contains("driver") ? strs["driver"] : "gaussian";
                it = ctx.fast_ts.emplace(
                    std::move(key),
                    std::make_unique<FastRollingNode>(fast_op, period, ddof, n_syms, constant, driver)).first;
            }
            it->second->update(x, ctx.scratch);
            ++ctx.fast_rolling_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }

        // 2. Fast O(1) incremental paired rolling path for ts_corr, ts_covariance, ts_regression(lag=0)
        FastPairedOp paired_op;
        const std::size_t lag = nums.contains("lag") ? static_cast<std::size_t>(std::max(0.0, nums["lag"])) : 0U;
        if (n_args == 2 && !dense && !valid_obs && lag == 0U && parse_fast_paired_op(op, paired_op)) {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            DoubleView y(PySequence_Fast_GET_ITEM(seq.obj, 1));
            if ((!x.is_scalar && x.size != n_syms) || (!y.is_scalar && y.size != n_syms)) {
                throw std::invalid_argument("TS paired input vector length does not match symbol axis");
            }
            const int rettype = nums.contains("rettype") ? static_cast<int>(nums["rettype"]) : 0;
            if (rettype < 0 || rettype > 9) throw std::invalid_argument("regression rettype must be 0..9");
            OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), op, period};
            auto it = ctx.fast_paired_ts.find(key);
            if (it == ctx.fast_paired_ts.end()) {
                it = ctx.fast_paired_ts.emplace(
                    std::move(key),
                    std::make_unique<FastPairedRollingNode>(paired_op, period, rettype, n_syms)).first;
            }
            it->second->update(x, y, ctx.scratch);
            ++ctx.fast_rolling_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }

        // 3. Full BrainTemporal path for remaining BRAIN TS operators (lag>0 regression, hump, kth_element, etc.)
        OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), op, period};
        auto it = ctx.brain_ts.find(key);
        if (it == ctx.brain_ts.end()) {
            ops::BrainTemporalSpec spec;
            spec.op = op;
            spec.period = period;
            if (nums.contains("k")) spec.k = static_cast<std::size_t>(std::max(1.0, nums["k"]));
            if (nums.contains("lag")) spec.lag = static_cast<std::size_t>(std::max(0.0, nums["lag"]));
            if (nums.contains("rettype")) spec.rettype = static_cast<int>(nums["rettype"]);
            spec.ddof = ddof;
            if (nums.contains("constant")) spec.constant = nums["constant"];
            if (nums.contains("hump")) spec.hump = nums["hump"];
            if (nums.contains("dense")) spec.dense = (nums["dense"] != 0.0);
            if (strs.contains("driver")) spec.driver = strs["driver"];
            if (strs.contains("ignore")) spec.ignore = strs["ignore"];
            auto node = std::make_unique<ops::BrainTemporal>(std::move(spec));
            node->set_axis(ctx.symbols);
            it = ctx.brain_ts.emplace(std::move(key), std::move(node)).first;
        }

        std::vector<std::vector<double>> arg_vecs(n_args, std::vector<double>(n_syms, kNaN));
        std::vector<std::vector<std::uint8_t>> arg_ready(n_args, ctx.ones_mask);
        for (std::size_t a = 0; a < n_args; ++a) {
            DoubleView v(PySequence_Fast_GET_ITEM(seq.obj, static_cast<Py_ssize_t>(a)));
            if (!v.is_scalar && v.size != n_syms) {
                throw std::invalid_argument("TS input vector length does not match symbol axis");
            }
            for (std::size_t i = 0; i < n_syms; ++i) arg_vecs[a][i] = v.at(i);
        }
        auto res = it->second->update(time_ns, arg_vecs, arg_ready, ctx.ones_mask);
        ++ctx.brain_temporal_calls;
        return make_double_bytes(res.values.data(), res.values.size());
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_call_cs(PyObject*, PyObject* args) {
    try {
        PyObject *cap = nullptr, *args_seq = nullptr, *opts_obj = nullptr;
        const char* scope_c = nullptr;
        const char* op_c = nullptr;
        unsigned long long call_idx = 0;
        long long time_ns = 0;
        if (!PyArg_ParseTuple(args, "OsKsLOO:op_context_call_cs",
                              &cap, &scope_c, &call_idx, &op_c, &time_ns, &args_seq, &opts_obj)) {
            return nullptr;
        }
        auto& ctx = get_ctx(cap);
        const std::string op(op_c);
        std::map<std::string, double> nums;
        std::map<std::string, std::string> strs;
        parse_options(opts_obj, nums, strs);

        OwnedPy seq(PySequence_Fast(args_seq, "args must be a sequence"));
        if (!seq.obj) return nullptr;
        const std::size_t n_args = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq.obj));
        const std::size_t n_syms = ctx.symbols.size();

        // Fast zero-allocation C++ paths for high-frequency stateless CS ops
        if (n_args == 1 && (op == "rank" || op == "rank_unit")) {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            const bool asc = !nums.contains("ascending") || (nums["ascending"] != 0.0);
            fast_cs_rank(x, n_syms, asc, ctx.cs_idx_scratch, ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }
        if (n_args == 1 && op == "demean") {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            fast_cs_demean(x, n_syms, ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }
        if (n_args == 1 && op == "zscore") {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            const int ddof = nums.contains("ddof") ? static_cast<int>(nums["ddof"]) : 0;
            fast_cs_zscore(x, n_syms, ddof, ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }

        // Full BrainCross path
        OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), op, 0};
        auto it = ctx.brain_cs.find(key);
        if (it == ctx.brain_cs.end()) {
            ops::BrainCrossSpec spec{op, nums, strs};
            auto node = std::make_unique<ops::BrainCross>(std::move(spec));
            node->set_axis(ctx.symbols);
            it = ctx.brain_cs.emplace(std::move(key), std::move(node)).first;
        }
        std::vector<std::vector<double>> arg_vecs(n_args, std::vector<double>(n_syms, kNaN));
        std::vector<std::vector<std::uint8_t>> arg_ready(n_args, ctx.ones_mask);
        for (std::size_t a = 0; a < n_args; ++a) {
            DoubleView v(PySequence_Fast_GET_ITEM(seq.obj, static_cast<Py_ssize_t>(a)));
            if (!v.is_scalar && v.size != n_syms) {
                throw std::invalid_argument("CS input vector length does not match symbol axis");
            }
            for (std::size_t i = 0; i < n_syms; ++i) arg_vecs[a][i] = v.at(i);
        }
        auto res = it->second->update(time_ns, arg_vecs, arg_ready, ctx.ones_mask);
        ++ctx.brain_cross_calls;
        return make_double_bytes(res.values.data(), res.values.size());
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_call_elem(PyObject*, PyObject* args) {
    try {
        PyObject *cap = nullptr, *args_seq = nullptr;
        const char* op_c = nullptr;
        if (!PyArg_ParseTuple(args, "OsO:op_context_call_elem", &cap, &op_c, &args_seq)) return nullptr;
        auto& ctx = get_ctx(cap);
        const std::string op(op_c);
        OwnedPy seq(PySequence_Fast(args_seq, "args must be a sequence"));
        if (!seq.obj) return nullptr;
        const std::size_t n_args = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq.obj));
        if (n_args == 0) throw std::invalid_argument("Elementwise op requires at least 1 argument");

        std::vector<std::unique_ptr<DoubleView>> views;
        views.reserve(n_args);
        std::size_t n = 1;
        bool any_vector = false;
        for (std::size_t a = 0; a < n_args; ++a) {
            views.push_back(std::make_unique<DoubleView>(PySequence_Fast_GET_ITEM(seq.obj, static_cast<Py_ssize_t>(a))));
            if (!views.back()->is_scalar) {
                if (!any_vector) {
                    n = views.back()->size;
                    any_vector = true;
                } else if (views.back()->size != n) {
                    throw std::invalid_argument("Elementwise argument shapes do not match");
                }
            }
        }
        ctx.scratch.assign(n, kNaN);
        auto& out = ctx.scratch;

        if (n_args == 1) {
            const auto& a = *views[0];
            for (std::size_t i = 0; i < n; ++i) {
                const double v = a.at(i);
                if (op == "is_nan") {
                    out[i] = std::isnan(v) ? 1.0 : (std::isfinite(v) ? 0.0 : kNaN);
                } else if (!std::isfinite(v)) {
                    out[i] = kNaN;
                } else if (op == "abs") {
                    out[i] = std::abs(v);
                } else if (op == "reverse") {
                    out[i] = -v;
                } else if (op == "inverse") {
                    out[i] = (v != 0.0) ? (1.0 / v) : kNaN;
                } else if (op == "log") {
                    out[i] = (v > 0.0) ? std::log(v) : kNaN;
                } else if (op == "sqrt") {
                    out[i] = (v >= 0.0) ? std::sqrt(v) : kNaN;
                } else if (op == "sign") {
                    out[i] = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
                } else if (op == "not") {
                    out[i] = (v == 0.0) ? 1.0 : 0.0;
                } else {
                    throw std::invalid_argument("Unknown unary elementwise op: " + op);
                }
            }
        } else if (n_args == 2) {
            const auto& a = *views[0];
            const auto& b = *views[1];
            for (std::size_t i = 0; i < n; ++i) {
                const double x = a.at(i), y = b.at(i);
                if (!std::isfinite(x) || !std::isfinite(y)) {
                    out[i] = kNaN;
                    continue;
                }
                if (op == "add") out[i] = x + y;
                else if (op == "subtract") out[i] = x - y;
                else if (op == "multiply") out[i] = x * y;
                else if (op == "divide") out[i] = (y != 0.0) ? (x / y) : kNaN;
                else if (op == "min") out[i] = std::min(x, y);
                else if (op == "max") out[i] = std::max(x, y);
                else if (op == "power") {
                    const double r = std::pow(x, y);
                    out[i] = std::isfinite(r) ? r : kNaN;
                } else if (op == "signed_power") {
                    const double s = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
                    const double r = (x == 0.0 && y >= 0.0) ? 0.0 : (s * std::pow(std::abs(x), y));
                    out[i] = std::isfinite(r) ? r : kNaN;
                } else if (op == "less") out[i] = (x < y) ? 1.0 : 0.0;
                else if (op == "less_than_equal") out[i] = (x <= y) ? 1.0 : 0.0;
                else if (op == "equal") out[i] = (x == y) ? 1.0 : 0.0;
                else if (op == "greater") out[i] = (x > y) ? 1.0 : 0.0;
                else if (op == "greater_than_equal") out[i] = (x >= y) ? 1.0 : 0.0;
                else if (op == "not_equal") out[i] = (x != y) ? 1.0 : 0.0;
                else if (op == "and") out[i] = (x != 0.0 && y != 0.0) ? 1.0 : 0.0;
                else if (op == "or") out[i] = (x != 0.0 || y != 0.0) ? 1.0 : 0.0;
                else throw std::invalid_argument("Unknown binary elementwise op: " + op);
            }
        } else if (n_args == 3 && (op == "if_else" || op == "clip")) {
            const auto& a = *views[0];
            const auto& b = *views[1];
            const auto& c = *views[2];
            if (op == "if_else") {
                for (std::size_t i = 0; i < n; ++i) {
                    const double cond = a.at(i);
                    if (!std::isfinite(cond)) {
                        out[i] = kNaN;
                    } else {
                        const double chosen = (cond != 0.0) ? b.at(i) : c.at(i);
                        out[i] = std::isfinite(chosen) ? chosen : kNaN;
                    }
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    const double v = a.at(i), lo = b.at(i), hi = c.at(i);
                    if (std::isfinite(v) && std::isfinite(lo) && std::isfinite(hi)) {
                        out[i] = std::clamp(v, lo, hi);
                    }
                }
            }
        } else if (n_args >= 3 && (op == "add" || op == "subtract" || op == "multiply" || op == "min" || op == "max")) {
            for (std::size_t i = 0; i < n; ++i) {
                double acc = views[0]->at(i);
                if (!std::isfinite(acc)) {
                    out[i] = kNaN;
                    continue;
                }
                bool ok = true;
                for (std::size_t a = 1; a < n_args; ++a) {
                    const double v = views[a]->at(i);
                    if (!std::isfinite(v)) {
                        ok = false;
                        break;
                    }
                    if (op == "add") acc += v;
                    else if (op == "subtract") acc -= v;
                    else if (op == "multiply") acc *= v;
                    else if (op == "min") acc = std::min(acc, v);
                    else if (op == "max") acc = std::max(acc, v);
                }
                out[i] = (ok && std::isfinite(acc)) ? acc : kNaN;
            }
        } else {
            throw std::invalid_argument("Unsupported arity for elementwise op: " + op);
        }

        ++ctx.elem_calls;
        return make_double_bytes(out.data(), out.size());
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* op_context_stats(PyObject*, PyObject* args) {
    try {
        PyObject* cap = nullptr;
        if (!PyArg_ParseTuple(args, "O:op_context_stats", &cap)) return nullptr;
        const auto& ctx = get_ctx(cap);
        OwnedPy d(PyDict_New());
        if (!d.obj) return nullptr;
        auto set_u64 = [&](const char* k, std::uint64_t v) {
            OwnedPy val(PyLong_FromUnsignedLongLong(v));
            PyDict_SetItemString(d.obj, k, val.obj);
        };
        set_u64("fast_rolling_calls", ctx.fast_rolling_calls);
        set_u64("brain_temporal_calls", ctx.brain_temporal_calls);
        set_u64("brain_cross_calls", ctx.brain_cross_calls);
        set_u64("fast_cs_calls", ctx.fast_cs_calls);
        set_u64("elem_calls", ctx.elem_calls);
        set_u64("total_native_calls",
                ctx.fast_rolling_calls + ctx.brain_temporal_calls + ctx.brain_cross_calls +
                    ctx.fast_cs_calls + ctx.elem_calls);
        return d.release();
    } catch (const std::exception& err) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}
