#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace fp {

namespace detail {
inline std::size_t detect_hardware_threads() {
  std::size_t available = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
  cpu_set_t affinity;
  CPU_ZERO(&affinity);
  if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0)
    available = std::min(available, std::max(1, CPU_COUNT(&affinity)) * std::size_t{1});
#endif
  std::ifstream control("/sys/fs/cgroup/cpu.max");
  std::string quota;
  unsigned long long period = 0;
  if (control >> quota >> period && quota != "max" && period) {
    const auto count = std::stoull(quota) / period;
    available = std::min(available, static_cast<std::size_t>(std::max(1ULL, count)));
  } else if (!control) {
    std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
                  p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    long long limit = -1, span = 0;
    if (q >> limit && p >> span && limit > 0 && span > 0)
      available = std::min(available, static_cast<std::size_t>(std::max(1LL, limit / span)));
  }
  return std::min<std::size_t>(64, available);
}

inline thread_local bool in_pool_worker = false;

class PersistentPool {
public:
  static PersistentPool& instance() {
    static PersistentPool pool;
    return pool;
  }

  // Execute `fn(worker_id)` across `workers` threads (worker 0 runs on caller thread).
  void dispatch(std::size_t workers, const std::function<void(std::size_t)>& fn) {
    if (workers <= 1 || in_pool_worker) {
      fn(0);
      return;
    }
    const std::size_t helper_count = workers - 1;
    std::unique_lock<std::mutex> dispatch_lock(dispatch_mtx_);
    ensure_workers_locked(helper_count);
    {
      std::lock_guard<std::mutex> state_lock(state_mtx_);
      active_fn_ = &fn;
      active_helpers_ = helper_count;
      remaining_.store(helper_count, std::memory_order_release);
      ++generation_;
    }
    cv_start_.notify_all();

    // Caller executes worker 0 immediately.
    fn(0);

    // Wait for helper workers to finish this generation.
    if (remaining_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> state_lock(state_mtx_);
      cv_done_.wait(state_lock, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    }
    active_fn_ = nullptr;
  }

private:
  PersistentPool() = default;

  ~PersistentPool() {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      stop_ = true;
      ++generation_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void ensure_workers_locked(std::size_t needed) {
    while (workers_.size() < needed) {
      const std::size_t worker_id = workers_.size() + 1;
      workers_.emplace_back([this, worker_id] {
        in_pool_worker = true;
        std::uint64_t seen_gen = 0;
        while (true) {
          const std::function<void(std::size_t)>* fn = nullptr;
          bool participate = false;
          {
            std::unique_lock<std::mutex> lk(state_mtx_);
            cv_start_.wait(lk, [&] { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            if (worker_id <= active_helpers_ && active_fn_ != nullptr) {
              fn = active_fn_;
              participate = true;
            }
          }
          if (participate) {
            (*fn)(worker_id);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
              std::lock_guard<std::mutex> lk(state_mtx_);
              cv_done_.notify_one();
            }
          }
        }
      });
    }
  }

  std::mutex dispatch_mtx_;
  std::mutex state_mtx_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  const std::function<void(std::size_t)>* active_fn_ = nullptr;
  std::size_t active_helpers_ = 0;
  std::uint64_t generation_ = 0;
  std::atomic<std::size_t> remaining_{0};
  bool stop_ = false;
};
} // namespace detail

inline std::size_t compute_threads() {
  static const std::size_t hw_available = detail::detect_hardware_threads();
  std::size_t available = hw_available;
  const auto* requested = std::getenv("FACTORPOOL_COMPUTE_THREADS");
  if (requested == nullptr) {
    requested = std::getenv("FACTORPOOL_THREADS");
  }
  if (requested != nullptr && std::string(requested) != "auto") {
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtol(requested, &end, 10);
    if (errno || end == requested || *end || value < 1 || value > 64)
      throw std::invalid_argument("FACTORPOOL_COMPUTE_THREADS must be auto or an integer in 1..64");
    available = std::min(available, static_cast<std::size_t>(value));
  }
  return std::min<std::size_t>(64, available);
}

// Numeric rows/columns are independent. Each worker retains the original
// per-row iteration order; Python publication and ordered reductions stay on
// the caller thread. Small matrices avoid thread wakeup altogether.
template<class Function>
void parallel_for(std::size_t count, std::size_t work_per_item, Function&& function,
                  bool dynamic = false) {
  if (!count) return;
  if (detail::in_pool_worker) {
    for (std::size_t index = 0; index < count; ++index) function(index);
    return;
  }
  const auto limit = compute_threads();
  const auto minimum = 1 + (32768 - 1) / std::max<std::size_t>(1, work_per_item);
  const auto workers = std::min(count, limit);
  if (workers < 2 || count < minimum) {
    for (std::size_t index = 0; index < count; ++index) function(index);
    return;
  }
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex mutex;
  const std::function<void(std::size_t)> run = [&](std::size_t worker) {
    try {
      if (dynamic) {
        while (!failed.load(std::memory_order_relaxed)) {
          const auto index = next.fetch_add(1, std::memory_order_relaxed);
          if (index >= count) break;
          function(index);
        }
      } else {
        const auto begin = worker * count / workers,
                   end = (worker + 1) * count / workers;
        for (auto index = begin; index < end && !failed.load(std::memory_order_relaxed); ++index)
          function(index);
      }
    } catch (...) {
      std::lock_guard guard(mutex);
      if (!error) error = std::current_exception();
      failed.store(true, std::memory_order_relaxed);
    }
  };
  detail::PersistentPool::instance().dispatch(workers, run);
  if (error) std::rethrow_exception(error);
}
} // namespace fp
