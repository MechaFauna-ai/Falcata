/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_DEADLINE_CLOCK_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_DEADLINE_CLOCK_H_

#include <atomic>
#include <chrono>

namespace Falcata {

using DeadlineClockFn = std::chrono::steady_clock::time_point (*)();

namespace detail {

inline std::atomic<DeadlineClockFn>& DeadlineClockOverrideStorage() noexcept {
  static std::atomic<DeadlineClockFn> fn{nullptr};
  return fn;
}

}  // namespace detail

/*!
 * \brief Current monotonic timestamp for wall-clock deadline checks.
 *
 * Defaults to ``std::chrono::steady_clock::now()`` with a single relaxed atomic load;
 * C++ unit tests can install a deterministic override via ``Falcata::testing::ScopedDeadlineClock``.
 */
inline std::chrono::steady_clock::time_point DeadlineNow() noexcept {
  const DeadlineClockFn fn = detail::DeadlineClockOverrideStorage().load(std::memory_order_relaxed);
  return (fn != nullptr) ? fn() : std::chrono::steady_clock::now();
}

namespace testing {

/*! \brief Install or clear (nullptr) a deadline clock override for C++ tests. */
inline DeadlineClockFn SetDeadlineClockForTest(DeadlineClockFn fn) noexcept {
  return detail::DeadlineClockOverrideStorage().exchange(fn, std::memory_order_acq_rel);
}

/*! \brief RAII guard installing a deadline clock override and restoring the previous one on exit. */
class ScopedDeadlineClock {
 public:
  explicit ScopedDeadlineClock(DeadlineClockFn fn) noexcept : prev_(SetDeadlineClockForTest(fn)) {}
  ~ScopedDeadlineClock() { SetDeadlineClockForTest(prev_); }
  ScopedDeadlineClock(const ScopedDeadlineClock&) = delete;
  ScopedDeadlineClock& operator=(const ScopedDeadlineClock&) = delete;

 private:
  DeadlineClockFn prev_;
};

}  // namespace testing

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_DEADLINE_CLOCK_H_
