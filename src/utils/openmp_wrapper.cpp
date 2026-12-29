/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/openmp_wrapper.h>

#include <atomic>

#ifdef _OPENMP
#include <omp.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#include <pthread.h>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#endif
#endif
#endif  // _OPENMP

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

#if !defined(_WIN32)
// GNU libgomp's internal worker thread pool does not survive POSIX fork():
// child processes inherit the parent's pool metadata while only the calling
// thread exists, causing subsequent multi-threaded OpenMP parallel regions
// to hang forever on the team barrier. Falling back to 1 thread bypasses the
// worker barrier cleanly on libgomp while preserving full parallelism for
// processes that fork before initializing OpenMP (or use multiprocessing's
// "spawn" start method) and for LLVM/Intel libomp runtimes that reinitialize
// cleanly after fork().
std::atomic<bool> g_omp_multi_thread_used{false};
std::atomic<bool> g_fork_parent_has_pool{false};
std::atomic<bool> g_omp_forked_after_init{false};
std::atomic<bool> g_omp_fork_warned{false};

#if defined(__linux__)
// Returns > 0 OS thread count from /proc/self/stat (field 20), or -1 on error.
// Uses only stack storage and raw POSIX syscalls (no heap allocation).
int ReadCurrentProcessOSThreads() {
  const int fd = open("/proc/self/stat", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return -1;
  }
  char buf[512];
  const ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) {
    return -1;
  }
  buf[n] = '\0';
  // Field 2 (comm) is enclosed in parentheses and may contain spaces; find the last ')'.
  const char* rparen = std::strrchr(buf, ')');
  if (rparen == nullptr) {
    return -1;
  }
  const char* p = rparen + 1;
  // After ')', field 3 (state) is first; advance past 17 whitespace-delimited fields to reach field 20 (num_threads).
  for (int field = 3; field < 20; ++field) {
    while (*p == ' ') {
      ++p;
    }
    if (*p == '\0') {
      return -1;
    }
    while (*p != '\0' && *p != ' ') {
      ++p;
    }
  }
  while (*p == ' ') {
    ++p;
  }
  if (*p == '\0') {
    return -1;
  }
  char* endp = nullptr;
  const auto val = std::strtol(p, &endp, 10);
  if (endp == p || val <= 0) {
    return -1;
  }
  return static_cast<int>(val);
}
#endif  // defined(__linux__)

void OnForkPrepare() {
  if (!g_omp_multi_thread_used.load(std::memory_order_relaxed)) {
    g_fork_parent_has_pool.store(false, std::memory_order_relaxed);
    return;
  }
#if defined(__linux__)
  const int os_threads = ReadCurrentProcessOSThreads();
  // If the parent still has only 1 OS thread, libgomp has not actually spawned
  // worker threads (e.g. a 1-row prediction that queried thread count but ran serially).
  g_fork_parent_has_pool.store(os_threads < 0 || os_threads > 1, std::memory_order_relaxed);
#else
  g_fork_parent_has_pool.store(true, std::memory_order_relaxed);
#endif
}

void OnForkChild() {
  if (g_fork_parent_has_pool.load(std::memory_order_relaxed) ||
      g_omp_forked_after_init.load(std::memory_order_relaxed)) {
    g_omp_forked_after_init.store(true, std::memory_order_relaxed);
    g_omp_fork_warned.store(false, std::memory_order_relaxed);
    g_max_num_threads.store(1, std::memory_order_relaxed);
  }
}

struct OpenMPAtForkRegistrar {
  OpenMPAtForkRegistrar() {
    // LLVM/Intel libomp exports __kmpc_fork_call and resets its pool across fork();
    // only GNU libgomp requires the post-fork single-thread fallback.
    const bool is_llvm_or_intel_omp = (dlsym(RTLD_DEFAULT, "__kmpc_fork_call") != nullptr);
    if (!is_llvm_or_intel_omp) {
      (void)pthread_atfork(OnForkPrepare, nullptr, OnForkChild);
    }
  }
};

const OpenMPAtForkRegistrar g_openmp_atfork_registrar;

void WarnForkFallbackOnce() {
  if (Falcata::Log::CurrentLevel() >= Falcata::LogLevel::Warning &&
      !g_omp_fork_warned.exchange(true, std::memory_order_relaxed)) {
    Falcata::Log::Warning(
        "Detected fork() after OpenMP thread pool initialization in parent process; "
        "falling back to 1 thread in child process to avoid OpenMP deadlock. "
        "Use multiprocessing start method 'spawn' for multi-threaded child processes.");
  }
}
#endif  // !defined(_WIN32)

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
  return OMP_CLAMP_THREADS(effective);
}
#endif  // _OPENMP

}  // namespace

int OMP_GET_MAX_NUM_THREADS() {
  return g_max_num_threads.load(std::memory_order_relaxed);
}

void OMP_SET_MAX_NUM_THREADS(int num_threads) {
#if defined(_OPENMP) && !defined(_WIN32)
  if (g_omp_forked_after_init.load(std::memory_order_relaxed)) {
    if (num_threads != 1) {
      WarnForkFallbackOnce();
    }
    g_max_num_threads.store(1, std::memory_order_relaxed);
    return;
  }
#endif
  g_max_num_threads.store(num_threads <= 0 ? -1 : num_threads, std::memory_order_relaxed);
}

#ifdef _OPENMP

int OMP_CLAMP_THREADS(int num_threads) {
#if !defined(_WIN32)
  if (g_omp_forked_after_init.load(std::memory_order_relaxed)) {
    if (num_threads > 1) {
      WarnForkFallbackOnce();
    }
    return 1;
  }
#endif
  int n = num_threads;
  const int max_num_threads = g_max_num_threads.load(std::memory_order_relaxed);
  if (max_num_threads > 0 && n > max_num_threads) {
    n = max_num_threads;
  }
  if (n < 1) {
    n = 1;
  }
#if !defined(_WIN32)
  if (n > 1) {
    g_omp_multi_thread_used.store(true, std::memory_order_relaxed);
  }
#endif
  return n;
}

int OMP_NUM_THREADS() {
#if !defined(_WIN32)
  if (g_omp_forked_after_init.load(std::memory_order_relaxed)) {
    WarnForkFallbackOnce();
    return 1;
  }
#endif
  if (tl_pinned_num_threads > 0) {
    return tl_pinned_num_threads;
  }
  return ResolveEffectiveNumThreads(tl_default_num_threads);
}

int OMP_RESOLVE_THREADS(int requested_threads) {
  if (requested_threads > 0) {
    return OMP_CLAMP_THREADS(requested_threads);
  }
  return OMP_NUM_THREADS();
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
