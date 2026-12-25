#include "unified_ops.hpp"
#include "brain_cross.hpp"
#include "brain_temporal.hpp"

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
        // Fallback: sequence of numbers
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

PyObject* make_double_bytes(const double* src, std::size_t n) {
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(src),
        static_cast<Py_ssize_t>(n * sizeof(double)));
}

// ============================================================================
// Incremental O(1) Contiguous Ring-Buffer Rolling Kernels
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
    DecayLinear,
    Ema,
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
    if (op == "ts_decay_linear" || op == "decay_linear") { out = FastRollOp::DecayLinear; return true; }
    if (op == "ts_ema" || op == "ema" || op == "ts_ewm" || op == "ewm") { out = FastRollOp::Ema; return true; }
    return false;
}

class FastRollingNode {
public:
    FastRollingNode(FastRollOp op, std::size_t window, int ddof, std::size_t n_symbols)
        : op_(op),
          window_(std::max<std::size_t>(1, window)),
          ddof_(ddof),
          n_symbols_(n_symbols),
          cap_(window_) {
        alloc(n_symbols_);
    }

    void reset() {
        std::fill(ring_.begin(), ring_.end(), kNaN);
        std::fill(sum_.begin(), sum_.end(), 0.0);
        std::fill(sum_sq_.begin(), sum_sq_.end(), 0.0);
        std::fill(w_sum_.begin(), w_sum_.end(), 0.0);
        std::fill(w_den_.begin(), w_den_.end(), 0.0);
        std::fill(finite_cnt_.begin(), finite_cnt_.end(), 0U);
        std::fill(ema_state_.begin(), ema_state_.end(), kNaN);
        head_ = 0;
        filled_ = 0;
    }

    void set_axis(const std::vector<std::string>& old_syms, const std::vector<std::string>& new_syms) {
        if (old_syms == new_syms) return;
        std::unordered_map<std::string, std::size_t> old_map;
        old_map.reserve(old_syms.size());
        for (std::size_t i = 0; i < old_syms.size(); ++i) old_map[old_syms[i]] = i;

        const std::size_t new_n = new_syms.size();
        std::vector<double> new_ring(cap_ * new_n, kNaN);
        std::vector<long double> new_sum(new_n, 0.0L);
        std::vector<long double> new_sum_sq(new_n, 0.0L);
        std::vector<long double> new_w_sum(new_n, 0.0L);
        std::vector<long double> new_w_den(new_n, 0.0L);
        std::vector<std::size_t> new_cnt(new_n, 0U);
        std::vector<double> new_ema(new_n, kNaN);

        for (std::size_t j = 0; j < new_n; ++j) {
            auto it = old_map.find(new_syms[j]);
            if (it == old_map.end()) continue;
            const std::size_t oi = it->second;
            for (std::size_t r = 0; r < cap_; ++r) {
                new_ring[r * new_n + j] = ring_[r * n_symbols_ + oi];
            }
            new_sum[j] = sum_[oi];
            new_sum_sq[j] = sum_sq_[oi];
            new_w_sum[j] = w_sum_[oi];
            new_w_den[j] = w_den_[oi];
            new_cnt[j] = finite_cnt_[oi];
            new_ema[j] = ema_state_[oi];
        }
        ring_ = std::move(new_ring);
        sum_ = std::move(new_sum);
        sum_sq_ = std::move(new_sum_sq);
        w_sum_ = std::move(new_w_sum);
        w_den_ = std::move(new_w_den);
        finite_cnt_ = std::move(new_cnt);
        ema_state_ = std::move(new_ema);
        n_symbols_ = new_n;
    }

    void rescale_columns(const std::vector<std::size_t>& cols,
                         const std::vector<double>& scales,
                         const std::vector<std::uint8_t>& reset_mask) {
        const std::size_t m = cols.size();
        const std::size_t active_rows = std::min(filled_, cap_);
        const bool track_moments = (op_ == FastRollOp::Mean || op_ == FastRollOp::Sum ||
                                    op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore ||
                                    op_ == FastRollOp::AvDiff);
        const bool need_sq = (op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore);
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
                for (std::size_t r = 0; r < cap_; ++r) {
                    ring_[r * n_symbols_ + col] = kNaN;
                }
                if (track_moments) {
                    sum_[col] = 0.0L;
                    sum_sq_[col] = 0.0L;
                    finite_cnt_[col] = 0U;
                }
                continue;
            }
            if (s == 1.0) continue;
            long double new_sum = 0.0L;
            long double new_sq = 0.0L;
            std::size_t new_cnt = 0U;
            for (std::size_t r = 0; r < cap_; ++r) {
                double& cell = ring_[r * n_symbols_ + col];
                if (std::isfinite(cell)) {
                    const double nv = cell * s;
                    cell = std::isfinite(nv) ? nv : kNaN;
                    if (track_moments && std::isfinite(cell)) {
                        new_sum += static_cast<long double>(cell);
                        if (need_sq) new_sq += static_cast<long double>(cell) * static_cast<long double>(cell);
                        ++new_cnt;
                    }
                }
            }
            if (track_moments) {
                sum_[col] = new_sum;
                sum_sq_[col] = new_sq;
                finite_cnt_[col] = new_cnt;
            }
            (void)active_rows;
        }
    }

    void update(const DoubleView& x, std::vector<double>& out) {
        out.assign(n_symbols_, kNaN);
        if (n_symbols_ == 0) return;

        if (op_ == FastRollOp::Ema) {
            const double alpha = 2.0 / static_cast<double>(window_ + 1U);
            const double one_m_a = 1.0 - alpha;
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                const double v = x.at(i);
                if (!std::isfinite(v)) {
                    out[i] = ema_state_[i];
                    continue;
                }
                if (!std::isfinite(ema_state_[i])) {
                    ema_state_[i] = v;
                } else {
                    ema_state_[i] = alpha * v + one_m_a * ema_state_[i];
                }
                out[i] = ema_state_[i];
            }
            if (filled_ < cap_) ++filled_;
            return;
        }

        const bool evicting = (filled_ == cap_);
        const std::size_t write_slot = head_;

        if (op_ == FastRollOp::Delay || op_ == FastRollOp::Delta || op_ == FastRollOp::Returns) {
            // With cap_ == window_, when evicting==true, write_row[i] holds the exact value from window_ steps ago.
            double* write_row = ring_.data() + write_slot * n_symbols_;
            if (evicting) {
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    const double old_v = write_row[i];
                    const double new_v = x.at(i);
                    write_row[i] = new_v;
                    if (op_ == FastRollOp::Delay) {
                        out[i] = old_v;
                    } else if (op_ == FastRollOp::Delta) {
                        out[i] = (std::isfinite(new_v) && std::isfinite(old_v)) ? (new_v - old_v) : kNaN;
                    } else {
                        out[i] = (std::isfinite(new_v) && std::isfinite(old_v) && old_v != 0.0)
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

        double* write_row = ring_.data() + write_slot * n_symbols_;
        if (op_ == FastRollOp::Mean || op_ == FastRollOp::Sum || op_ == FastRollOp::StdDev ||
            op_ == FastRollOp::ZScore || op_ == FastRollOp::AvDiff) {
            const bool need_sq = (op_ == FastRollOp::StdDev || op_ == FastRollOp::ZScore);
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (evicting) {
                    const double old_v = write_row[i];
                    if (std::isfinite(old_v)) {
                        sum_[i] -= static_cast<long double>(old_v);
                        if (need_sq) sum_sq_[i] -= static_cast<long double>(old_v) * static_cast<long double>(old_v);
                        --finite_cnt_[i];
                    }
                }
                const double new_v = x.at(i);
                write_row[i] = new_v;
                if (std::isfinite(new_v)) {
                    sum_[i] += static_cast<long double>(new_v);
                    if (need_sq) sum_sq_[i] += static_cast<long double>(new_v) * static_cast<long double>(new_v);
                    ++finite_cnt_[i];
                }
            }
            advance_head();
            if (filled_ < cap_) return;

            for (std::size_t i = 0; i < n_symbols_; ++i) {
                const std::size_t cnt = finite_cnt_[i];
                if (cnt == 0) continue;
                if (op_ == FastRollOp::Sum) {
                    out[i] = static_cast<double>(sum_[i]);
                } else if (op_ == FastRollOp::Mean) {
                    out[i] = static_cast<double>(sum_[i] / static_cast<long double>(cnt));
                } else if (op_ == FastRollOp::AvDiff) {
                    const double cur = write_row[i];
                    if (std::isfinite(cur)) {
                        out[i] = static_cast<double>(static_cast<long double>(cur) - sum_[i] / static_cast<long double>(cnt));
                    }
                } else {
                    if (cnt <= static_cast<std::size_t>(ddof_)) continue;
                    const long double mean = sum_[i] / static_cast<long double>(cnt);
                    long double var_num = sum_sq_[i] - static_cast<long double>(cnt) * mean * mean;
                    if (var_num < 0.0L) var_num = 0.0L;
                    const long double sd = std::sqrt(var_num / static_cast<long double>(cnt - static_cast<std::size_t>(ddof_)));
                    if (op_ == FastRollOp::StdDev) {
                        out[i] = static_cast<double>(sd);
                    } else {
                        const double cur = write_row[i];
                        if (std::isfinite(cur) && sd > 0.0L) {
                            out[i] = static_cast<double>((static_cast<long double>(cur) - mean) / sd);
                        }
                    }
                }
            }
            return;
        }

        if (op_ == FastRollOp::Min || op_ == FastRollOp::Max) {
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                write_row[i] = x.at(i);
            }
            advance_head();
            if (filled_ < cap_) return;
            for (std::size_t r = 0; r < cap_; ++r) {
                const double* row = ring_.data() + r * n_symbols_;
                for (std::size_t i = 0; i < n_symbols_; ++i) {
                    const double v = row[i];
                    if (!std::isfinite(v)) continue;
                    if (!std::isfinite(out[i])) {
                        out[i] = v;
                    } else if (op_ == FastRollOp::Min) {
                        if (v < out[i]) out[i] = v;
                    } else {
                        if (v > out[i]) out[i] = v;
                    }
                }
            }
            return;
        }

        if (op_ == FastRollOp::DecayLinear) {
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                write_row[i] = x.at(i);
            }
            advance_head();
            if (filled_ < cap_) return;
            // Chronological order in ring: oldest is at head_, newest is at (head_ - 1) mod cap_
            for (std::size_t age = 0; age < cap_; ++age) {
                const std::size_t slot = (head_ + age) % cap_;
                const double* row = ring_.data() + slot * n_symbols_;
                const long double w = static_cast<long double>(age + 1);
                if (age == 0) {
                    for (std::size_t i = 0; i < n_symbols_; ++i) {
                        if (std::isfinite(row[i])) {
                            w_sum_[i] = w * static_cast<long double>(row[i]);
                            w_den_[i] = w;
                        } else {
                            w_sum_[i] = 0.0L;
                            w_den_[i] = 0.0L;
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < n_symbols_; ++i) {
                        if (std::isfinite(row[i])) {
                            w_sum_[i] += w * static_cast<long double>(row[i]);
                            w_den_[i] += w;
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < n_symbols_; ++i) {
                if (w_den_[i] > 0.0L) {
                    out[i] = static_cast<double>(w_sum_[i] / w_den_[i]);
                }
            }
        }
    }

private:
    void alloc(std::size_t n) {
        ring_.assign(cap_ * n, kNaN);
        sum_.assign(n, 0.0L);
        sum_sq_.assign(n, 0.0L);
        w_sum_.assign(n, 0.0L);
        w_den_.assign(n, 0.0L);
        finite_cnt_.assign(n, 0U);
        ema_state_.assign(n, kNaN);
        head_ = 0;
        filled_ = 0;
    }

    void advance_head() {
        head_ = (head_ + 1) % cap_;
        if (filled_ < cap_) ++filled_;
    }

    FastRollOp op_;
    std::size_t window_;
    int ddof_;
    std::size_t n_symbols_;
    std::size_t cap_;
    std::vector<double> ring_;
    std::vector<long double> sum_;
    std::vector<long double> sum_sq_;
    std::vector<long double> w_sum_;
    std::vector<long double> w_den_;
    std::vector<std::size_t> finite_cnt_;
    std::vector<double> ema_state_;
    std::size_t head_ = 0;
    std::size_t filled_ = 0;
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
    std::unordered_map<OpKey, std::unique_ptr<ops::BrainTemporal>, OpKeyHash> brain_ts;
    std::unordered_map<OpKey, std::unique_ptr<ops::BrainCross>, OpKeyHash> brain_cs;
    std::vector<double> scratch;
    std::vector<std::uint8_t> ones_mask;

    // Execution metrics to prove native C++ utilization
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
        for (auto& [k, node] : brain_ts) node->set_axis(new_syms);
        for (auto& [k, node] : brain_cs) node->set_axis(new_syms);
        symbols = std::move(new_syms);
        ones_mask.assign(symbols.size(), 1U);
    }

    void reset() {
        fast_ts.clear();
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
void fast_cs_rank(const DoubleView& x, std::size_t n, bool ascending, std::vector<double>& out) {
    out.assign(n, kNaN);
    std::vector<std::size_t> valid_idx;
    valid_idx.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(x.at(i))) valid_idx.push_back(i);
    }
    const std::size_t m = valid_idx.size();
    if (m == 0) return;
    if (m == 1) {
        out[valid_idx[0]] = 0.5;
        return;
    }
    std::sort(valid_idx.begin(), valid_idx.end(), [&](std::size_t a, std::size_t b) {
        const double va = x.at(a);
        const double vb = x.at(b);
        return ascending ? (va < vb) : (va > vb);
    });
    const double denom = static_cast<double>(m - 1);
    std::size_t i = 0;
    while (i < m) {
        std::size_t j = i + 1;
        const double vi = x.at(valid_idx[i]);
        while (j < m && x.at(valid_idx[j]) == vi) ++j;
        const double avg_rank = 0.5 * static_cast<double>(i + j - 1) / denom;
        for (std::size_t k = i; k < j; ++k) {
            out[valid_idx[k]] = avg_rank;
        }
        i = j;
    }
}

void fast_cs_demean(const DoubleView& x, std::size_t n, std::vector<double>& out) {
    out.assign(n, kNaN);
    long double sum = 0.0L;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            sum += static_cast<long double>(v);
            ++cnt;
        }
    }
    if (cnt == 0) return;
    const long double mean = sum / static_cast<long double>(cnt);
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) out[i] = static_cast<double>(static_cast<long double>(v) - mean);
    }
}

void fast_cs_zscore(const DoubleView& x, std::size_t n, int ddof, std::vector<double>& out) {
    out.assign(n, kNaN);
    long double sum = 0.0L;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            sum += static_cast<long double>(v);
            ++cnt;
        }
    }
    if (cnt <= static_cast<std::size_t>(ddof) || cnt < 2) return;
    const long double mean = sum / static_cast<long double>(cnt);
    long double sq = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) {
            const long double d = static_cast<long double>(v) - mean;
            sq += d * d;
        }
    }
    const long double sd = std::sqrt(sq / static_cast<long double>(cnt - static_cast<std::size_t>(ddof)));
    if (!(sd > 0.0L)) return;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x.at(i);
        if (std::isfinite(v)) out[i] = static_cast<double>((static_cast<long double>(v) - mean) / sd);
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

        // Fast incremental ring-buffer path for 1-arg hot rolling ops
        FastRollOp fast_op;
        const bool dense = nums.contains("dense") && nums["dense"] != 0.0;
        if (n_args == 1 && !dense && parse_fast_roll_op(op, fast_op)) {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            if (!x.is_scalar && x.size != n_syms) {
                throw std::invalid_argument("TS input vector length does not match symbol axis");
            }
            OpKey key{std::string(scope_c), static_cast<std::size_t>(call_idx), op, period};
            auto it = ctx.fast_ts.find(key);
            if (it == ctx.fast_ts.end()) {
                it = ctx.fast_ts.emplace(
                    std::move(key),
                    std::make_unique<FastRollingNode>(fast_op, period, ddof, n_syms)).first;
            }
            it->second->update(x, ctx.scratch);
            ++ctx.fast_rolling_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }

        // Full BrainTemporal path for all 24 BRAIN TS operators (ts_corr, ts_regression, ts_rank, hump, etc.)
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
            fast_cs_rank(x, n_syms, asc, ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }
        if (n_args == 1 && op == "demean") {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            fast_cs_demean(x, n_syms, ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }
        if (n_args == 1 && op == "zscore" && nums.contains("ddof")) {
            DoubleView x(PySequence_Fast_GET_ITEM(seq.obj, 0));
            fast_cs_zscore(x, n_syms, static_cast<int>(nums["ddof"]), ctx.scratch);
            ++ctx.fast_cs_calls;
            return make_double_bytes(ctx.scratch.data(), ctx.scratch.size());
        }

        // Full BrainCross path (normalize, quantile, winsorize, zscore, scale, densify,
        // vec_avg, vec_sum, bucket, trade_when, group_mean, group_neutralize, group_rank,
        // group_scale, group_zscore, group_backfill)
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
