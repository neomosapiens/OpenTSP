// One worker limit for every parallel section of the native tools.
#ifndef TSPC_SCHED_PARALLEL_H
#define TSPC_SCHED_PARALLEL_H

#include "tspc/Sched/Sched.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <vector>

namespace tspc::sched {

/// The number of threads this process may use: the CPUs it can run on, or fewer when a caller
/// that runs several tools at once sets TSPC_THREADS.
inline size_t availableThreads() {
  static const size_t available = [] {
    size_t count = std::max<size_t>(1, std::thread::hardware_concurrency());
    if (const char *text = std::getenv("TSPC_THREADS")) {
      char *end = nullptr;
      long limit = std::strtol(text, &end, 10);
      if (end != text && !*end && limit > 0)
        count = std::min<size_t>(count, size_t(limit));
    }
    return count;
  }();
  return available;
}

inline size_t workerCount(size_t items, size_t limit) {
  return std::max<size_t>(1, std::min({items, limit, availableThreads()}));
}

/// Run fn(i) for every i in [0, count) under the caller's target. Each result belongs in its own
/// slot, so the outcome does not depend on the number of workers.
template <typename Fn> void parallelFor(size_t count, size_t limit, Fn &&fn) {
  size_t workerTotal = workerCount(count, limit);
  if (workerTotal <= 1) {
    for (size_t i = 0; i < count; ++i)
      fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> workers;
  workers.reserve(workerTotal);
  for (size_t w = 0; w < workerTotal; ++w)
    workers.emplace_back([&, target = currentTarget()] {
      TargetScope scope(target);
      for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;)
        fn(i);
    });
  for (auto &worker : workers)
    worker.join();
}

} // namespace tspc::sched

#endif
