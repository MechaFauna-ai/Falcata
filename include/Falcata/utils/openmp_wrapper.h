/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_OPENMP_WRAPPER_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_OPENMP_WRAPPER_H_

#include <Falcata/export.h>

/*
    Get/set the process-wide upper cap configured by FLC_SetMaxThreads().
    Values <= 0 mean no cap is imposed by Falcata.
*/
FALCATA_EXTERN_C int OMP_GET_MAX_NUM_THREADS();
FALCATA_EXTERN_C void OMP_SET_MAX_NUM_THREADS(int num_threads);

#ifdef _OPENMP

#include <Falcata/utils/log.h>

#include <omp.h>

#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

/*
    Get number of threads to use in OpenMP parallel regions for the calling thread.

    Uses the calling thread's override set by OMP_SET_NUM_THREADS() if > 0;
    otherwise, inside an active OpenMP parallel region returns the enclosing
    team size (omp_get_num_threads()), and outside returns omp_get_max_threads().
    In all cases the result is capped by FLC_SetMaxThreads() when set.

    ref:
      - https://www.openmp.org/spec-html/5.0/openmpsu112.html
      - https://gcc.gnu.org/onlinedocs/libgomp/omp_005fget_005fmax_005fthreads.html
*/
FALCATA_EXTERN_C int OMP_NUM_THREADS();

/*
    Update the calling thread's default number of threads used in OpenMP
    parallel regions for Falcata routines where the thread count is not
    directly supplied. Values <= 0 clear the calling thread's override.
*/
FALCATA_EXTERN_C void OMP_SET_NUM_THREADS(int num_threads);

/*
    Return the calling thread's raw override set by OMP_SET_NUM_THREADS()
    (-1 if no override is active on the calling thread).
*/
FALCATA_EXTERN_C int OMP_GET_DEFAULT_NUM_THREADS();

/*
    Push/pop a scoped thread-count override on the calling thread.
    OMP_PUSH_SCOPED_NUM_THREADS resolves and pins the effective thread count
    (including FLC_SetMaxThreads() and any post-fork 1-thread cap) once on entry
    so concurrent cap updates cannot change buffer-sizing vs parallel-region
    counts mid-call.
    OMP_PUSH_SCOPED_PIN_CURRENT pins the current effective count only if no
    pinned scope is already active on the calling thread.
*/
FALCATA_EXTERN_C void OMP_PUSH_SCOPED_NUM_THREADS(int num_threads, int* prev_default, int* prev_pinned);
FALCATA_EXTERN_C void OMP_PUSH_SCOPED_PIN_CURRENT(int* prev_default, int* prev_pinned);
FALCATA_EXTERN_C void OMP_POP_SCOPED_NUM_THREADS(int prev_default, int prev_pinned);

/*
    Clamp a positive thread count by FLC_SetMaxThreads() and enforce the
    post-fork 1-thread cap on GNU libgomp. Also marks multi-threaded OpenMP
    usage when the clamped count exceeds 1.
*/
FALCATA_EXTERN_C int OMP_CLAMP_THREADS(int num_threads);

/*
    Resolve a requested thread count (<= 0 falls back to OMP_NUM_THREADS()),
    clamping by FLC_SetMaxThreads() and enforcing the post-fork 1-thread cap.
*/
FALCATA_EXTERN_C int OMP_RESOLVE_THREADS(int requested_threads);

class ThreadExceptionHelper {
 public:
  ThreadExceptionHelper() {
    ex_ptr_ = nullptr;
  }

  ~ThreadExceptionHelper() {
    ReThrow();
  }
  void ReThrow() {
    auto ex_ptr = ex_ptr_;
    ex_ptr_ = nullptr;
    if (ex_ptr != nullptr) {
      std::rethrow_exception(ex_ptr);
    }
  }
  void CaptureException() {
    // only catch first exception.
    std::unique_lock<std::mutex> guard(lock_);
    if (ex_ptr_ != nullptr) {
      return;
    }
    ex_ptr_ = std::current_exception();
  }

 private:
  std::exception_ptr ex_ptr_;
  std::mutex lock_;
};

#define OMP_INIT_EX() ThreadExceptionHelper omp_except_helper
#define OMP_LOOP_EX_BEGIN() try {
#define OMP_LOOP_EX_END()                 \
  }                                       \
  catch (std::exception & ex) {           \
    Log::Warning("%s", ex.what());        \
    omp_except_helper.CaptureException(); \
  }                                       \
  catch (...) {                           \
    omp_except_helper.CaptureException(); \
  }
#define OMP_THROW_EX() omp_except_helper.ReThrow()

#else

/*
 * To be compatible with OpenMP, define a nothrow macro which is used by gcc
 * openmp, but not by clang.
 * See also https://github.com/dmlc/dmlc-core/blob/3106c1cbdcc9fc9ef3a2c1d2196a7a6f6616c13d/include/dmlc/omp.h#L14
 */
#if defined(__clang__)
#undef __GOMP_NOTHROW
#define __GOMP_NOTHROW
#elif defined(__cplusplus)
#undef __GOMP_NOTHROW
#define __GOMP_NOTHROW throw()
#else
#undef __GOMP_NOTHROW
#define __GOMP_NOTHROW __attribute__((__nothrow__))
#endif

#ifdef _MSC_VER
  #pragma warning(disable : 4068)  // disable unknown pragma warning
#endif

#ifdef __cplusplus
  extern "C" {
#endif
  /** Fall here if no OPENMP support, so just
      simulate a single thread running.
      All #pragma omp should be ignored by the compiler **/
  inline void OMP_SET_NUM_THREADS(int) __GOMP_NOTHROW {}
  inline int OMP_GET_DEFAULT_NUM_THREADS() __GOMP_NOTHROW { return -1; }
  inline void OMP_PUSH_SCOPED_NUM_THREADS(int, int* prev_default, int* prev_pinned) __GOMP_NOTHROW {
    if (prev_default != nullptr) *prev_default = -1;
    if (prev_pinned != nullptr) *prev_pinned = -1;
  }
  inline void OMP_PUSH_SCOPED_PIN_CURRENT(int* prev_default, int* prev_pinned) __GOMP_NOTHROW {
    if (prev_default != nullptr) *prev_default = -1;
    if (prev_pinned != nullptr) *prev_pinned = -1;
  }
  inline void OMP_POP_SCOPED_NUM_THREADS(int, int) __GOMP_NOTHROW {}
  inline int omp_get_thread_num() __GOMP_NOTHROW {return 0;}
  inline int OMP_NUM_THREADS() __GOMP_NOTHROW { return 1; }
  inline int OMP_CLAMP_THREADS(int) __GOMP_NOTHROW { return 1; }
  inline int OMP_RESOLVE_THREADS(int) __GOMP_NOTHROW { return 1; }
#ifdef __cplusplus
}  // extern "C"
#endif

#define OMP_INIT_EX()
#define OMP_LOOP_EX_BEGIN()
#define OMP_LOOP_EX_END()
#define OMP_THROW_EX()

#endif

#ifdef __cplusplus
namespace Falcata {

/*!
 * \brief RAII guard that sets and pins the calling thread's effective OpenMP
 *        thread count for the current scope (snapshotting FLC_SetMaxThreads()
 *        once on entry) and restores the previous thread-local state on exit.
 */
class ScopedOmpNumThreads {
 public:
  explicit ScopedOmpNumThreads(int num_threads) {
    OMP_PUSH_SCOPED_NUM_THREADS(num_threads, &prev_default_, &prev_pinned_);
  }
  ~ScopedOmpNumThreads() {
    OMP_POP_SCOPED_NUM_THREADS(prev_default_, prev_pinned_);
  }
  ScopedOmpNumThreads(const ScopedOmpNumThreads&) = delete;
  ScopedOmpNumThreads& operator=(const ScopedOmpNumThreads&) = delete;

 private:
  int prev_default_ = -1;
  int prev_pinned_ = -1;
};

/*!
 * \brief RAII guard that pins the calling thread's current effective OpenMP
 *        thread count if not already pinned by an enclosing scope, preventing
 *        concurrent FLC_SetMaxThreads() changes from desynchronizing buffer
 *        allocations and parallel regions within an internal routine.
 */
class ScopedOmpPinCurrent {
 public:
  ScopedOmpPinCurrent() {
    OMP_PUSH_SCOPED_PIN_CURRENT(&prev_default_, &prev_pinned_);
  }
  ~ScopedOmpPinCurrent() {
    OMP_POP_SCOPED_NUM_THREADS(prev_default_, prev_pinned_);
  }
  ScopedOmpPinCurrent(const ScopedOmpPinCurrent&) = delete;
  ScopedOmpPinCurrent& operator=(const ScopedOmpPinCurrent&) = delete;

 private:
  int prev_default_ = -1;
  int prev_pinned_ = -1;
};

}  // namespace Falcata
#endif  // __cplusplus

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_OPENMP_WRAPPER_H_
