/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/openmp_wrapper.h>

#include <atomic>

namespace {

// Process-wide upper cap set by FLC_SetMaxThreads(). Values <= 0 mean uncapped.
std::atomic<int> g_max_num_threads{-1};

#ifdef _OPENMP
// Calling-thread override set by OMP_SET_NUM_THREADS(). Values <= 0 mean unset.
thread_local int tl_default_num_threads = -1;
// Calling-thread pinned effective count snapshotted by ScopedOmpNumThreads /
// ScopedOmpPinCurrent (already clamped to g_max_num_threads on scope entry).
// Values <= 0 mean unpinned.
thread_local int tl_pinned_num_threads = -1;
#endif  // _OPENMP

}  // namespace

int OMP_GET_MAX_NUM_THREADS() {
  return g_max_num_threads.load(std::memory_order_relaxed);
}

void OMP_SET_MAX_NUM_THREADS(int num_threads) {
  g_max_num_threads.store(num_threads <= 0 ? -1 : num_threads, std::memory_order_relaxed);
}

#ifdef _OPENMP

#include <omp.h>

namespace {

int ResolveEffectiveNumThreads(int requested_default) {
  int effective = 1;
  if (requested_default > 0) {
    // if a Falcata-specific default has been set on this thread, use it
    effective = requested_default;
  } else if (omp_in_parallel()) {
    // on an OpenMP worker thread with no thread-local override, match the
    // enclosing team size rather than jumping to omp_get_max_threads()
    effective = omp_get_num_threads();
  } else {
    // otherwise, default to OpenMP-global config
    effective = omp_get_max_threads();
  }

  // ensure that if FLC_SetMaxThreads() was ever called, Falcata doesn't
  // use more than that many threads
  const int max_num_threads = g_max_num_threads.load(std::memory_order_relaxed);
  if (max_num_threads > 0 && effective > max_num_threads) {
    effective = max_num_threads;
  }
  return effective > 0 ? effective : 1;
}

}  // namespace

int OMP_NUM_THREADS() {
  if (tl_pinned_num_threads > 0) {
    return tl_pinned_num_threads;
  }
  return ResolveEffectiveNumThreads(tl_default_num_threads);
}

void OMP_SET_NUM_THREADS(int num_threads) {
  tl_pinned_num_threads = -1;
  if (num_threads <= 0) {
    tl_default_num_threads = -1;
  } else {
    tl_default_num_threads = num_threads;
  }
}

int OMP_GET_DEFAULT_NUM_THREADS() {
  return tl_default_num_threads;
}

void OMP_PUSH_SCOPED_NUM_THREADS(int num_threads, int* prev_default, int* prev_pinned) {
  if (prev_default != nullptr) {
    *prev_default = tl_default_num_threads;
  }
  if (prev_pinned != nullptr) {
    *prev_pinned = tl_pinned_num_threads;
  }
  const int normalized = (num_threads <= 0) ? -1 : num_threads;
  tl_default_num_threads = normalized;
  tl_pinned_num_threads = ResolveEffectiveNumThreads(normalized);
}

void OMP_PUSH_SCOPED_PIN_CURRENT(int* prev_default, int* prev_pinned) {
  if (prev_default != nullptr) {
    *prev_default = tl_default_num_threads;
  }
  if (prev_pinned != nullptr) {
    *prev_pinned = tl_pinned_num_threads;
  }
  if (tl_pinned_num_threads <= 0) {
    tl_pinned_num_threads = ResolveEffectiveNumThreads(tl_default_num_threads);
  }
}

void OMP_POP_SCOPED_NUM_THREADS(int prev_default, int prev_pinned) {
  tl_default_num_threads = prev_default;
  tl_pinned_num_threads = prev_pinned;
}

#endif  // _OPENMP
