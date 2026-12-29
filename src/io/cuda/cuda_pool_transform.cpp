/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_pool_transform.hpp"

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "cuda_cat_ctr_device.hpp"
#include "cuda_feature_pool_device.hpp"

namespace Falcata {

namespace {

// output rows of one chunk, on the device and in page-locked host memory
constexpr int64_t kChunkBytes = int64_t{4} << 20;
// A worker costs several milliseconds to set up, as much as it needs for a few chunks, and more than four gain nothing.
constexpr int64_t kMaxWorkers = 4;
constexpr int64_t kChunksPerWorker = 4;

struct HostMatrix {
  const void* data;
  int data_type;
  int64_t row_stride;
  int64_t col_stride;
};

struct HostOutput {
  void* data;
  int data_type;
  int64_t width;
  int32_t num_raw;  // raw columns written before the generated ones
};

// Selects a device and, on destruction, the one that was selected before.
class DeviceGuard {
 public:
  DeviceGuard(const char* api_name, int device_id) {
    int count = 0;
    CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&count));
    if (device_id < 0 || device_id >= count) {
      Log::Fatal("%s: gpu_device_id (%d) must be in [0, %d)", api_name, device_id, count);
    }
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous_));
    switched_ = (previous_ != device_id);
    try {
      SetCUDADevice(device_id, __FILE__, __LINE__);
    } catch (...) {
      Restore();
      throw;
    }
  }
  ~DeviceGuard() { Restore(); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  void Restore() noexcept {
    if (switched_) CUDA_CLEANUP_NOTHROW(cudaSetDevice(previous_));
  }

  int previous_ = 0;
  bool switched_ = false;
};

// Plain page-locked memory on every device: uploads from registered memory slow down later kernels on Jetson AGX Thor
// (CUDAHardware::ats_bandwidth_cliff).
template <typename T>
T* AllocateStaging(size_t count) {
  void* ptr = nullptr;
  const cudaError_t err =
      AllocatePinnedHost(&ptr, count * sizeof(T), cudaHostAllocDefault, /*unified_memory=*/false);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    CUDASUCCESS_OR_FATAL(err);
  }
  return static_cast<T*>(ptr);
}

// Buffers and stream of one host thread, which packs, transforms and unpacks whole chunks on its own.
template <typename T>
class Worker {
 public:
  Worker(size_t in_size, size_t aug_size) {
    try {
      stream = CUDACreateStreamWithFlagsOrFatal(cudaStreamNonBlocking, __FILE__, __LINE__);
      h_in = AllocateStaging<T>(in_size);
      h_out = AllocateStaging<T>(aug_size);
      d_in.Resize(in_size);
      d_out.Resize(aug_size);
    } catch (...) {
      Release();
      throw;
    }
  }
  ~Worker() { Release(); }
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;

  cudaStream_t stream = nullptr;
  T* h_in = nullptr;
  T* h_out = nullptr;  // [raw | generated] rows, as in d_out
  CUDAVector<T> d_in;
  CUDAVector<T> d_out;

 private:
  void Release() noexcept {
    if (stream == nullptr) return;
    // After an error, copies may still use the host buffers. If waiting for them fails too, leak the buffers.
    const cudaError_t err = cudaStreamSynchronize(stream);
    CUDA_CLEANUP_NOTHROW(err);
    if (err == cudaSuccess) {
      if (h_in != nullptr) CUDA_CLEANUP_NOTHROW(FreePinnedHost(h_in));
      if (h_out != nullptr) CUDA_CLEANUP_NOTHROW(FreePinnedHost(h_out));
    }
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(stream));
  }
};

template <typename InT, typename T>
void PackRows(const HostMatrix& in, int64_t first_row, int64_t rows, int32_t num_in, T* dst) {
  const InT* src = static_cast<const InT*>(in.data) + first_row * in.row_stride;
  for (int64_t r = 0; r < rows; ++r) {
    const InT* row = src + r * in.row_stride;
    T* dst_row = dst + r * num_in;
    for (int32_t c = 0; c < num_in; ++c) {
      dst_row[c] = static_cast<T>(row[c * in.col_stride]);
    }
  }
}

// The raw columns come from the input, not from the device, so that they are the caller's exact values.
template <typename InT, typename T, typename OutT>
void UnpackRows(const HostMatrix& in, int64_t first_row, int64_t rows, int32_t num_in, int32_t num_gen, const T* aug,
                const HostOutput& out) {
  const InT* src = static_cast<const InT*>(in.data) + first_row * in.row_stride;
  OutT* dst = static_cast<OutT*>(out.data) + first_row * out.width;
  for (int64_t r = 0; r < rows; ++r) {
    const InT* row = src + r * in.row_stride;
    OutT* dst_row = dst + r * out.width;
    for (int32_t c = 0; c < out.num_raw; ++c) {
      dst_row[c] = static_cast<OutT>(row[c * in.col_stride]);
    }
    const T* gen_row = aug + r * (static_cast<int64_t>(num_in) + num_gen) + num_in;
    for (int32_t j = 0; j < num_gen; ++j) {
      dst_row[out.num_raw + j] = static_cast<OutT>(gen_row[j]);
    }
  }
}

// launch(d_in, rows, d_out, stream) starts the kernels that write [raw | generated] rows of type T.
template <typename InT, typename T, typename OutT, typename LaunchFn>
void TransformChunks(const char* api_name, int device_id, const HostMatrix& in, int64_t nrow, int32_t num_in,
                     int32_t num_gen, const HostOutput& out, int num_threads, const LaunchFn& launch) {
  const size_t aug_width = static_cast<size_t>(num_in) + static_cast<size_t>(num_gen);
  const int64_t aug_row_bytes = std::max<int64_t>(1, static_cast<int64_t>(aug_width * sizeof(T)));
  const int64_t chunk_rows = std::min(nrow, std::max<int64_t>(1, kChunkBytes / aug_row_bytes));
  const int64_t num_chunks = (nrow - 1) / chunk_rows + 1;
  const int num_workers = static_cast<int>(
      std::min({(num_chunks - 1) / kChunksPerWorker + 1, kMaxWorkers, static_cast<int64_t>(num_threads)}));

  std::vector<std::unique_ptr<Worker<T>>> workers;
  for (int i = 0; i < num_workers; ++i) {
    workers.push_back(std::make_unique<Worker<T>>(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_in),
                                                  static_cast<size_t>(chunk_rows) * aug_width));
  }

  // One parallel region for all chunks. A region per chunk, with the rows split over all threads, waits for the
  // slowest thread every time, which took most of the run time on a busy machine.
  std::atomic<bool> failed{false};
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_workers)
  for (int64_t chunk = 0; chunk < num_chunks; ++chunk) {
    // after an error, copies of the failed worker may still use its buffers, so no worker starts another chunk
    if (failed.load()) continue;
    OMP_LOOP_EX_BEGIN();
    try {
      const DeviceGuard device_guard(api_name, device_id);  // the device is a setting of each host thread
      Worker<T>& worker = *workers[static_cast<size_t>(omp_get_thread_num())];
      const int64_t first_row = chunk * chunk_rows;
      const int64_t rows = std::min(chunk_rows, nrow - first_row);
      PackRows<InT, T>(in, first_row, rows, num_in, worker.h_in);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(worker.d_in.RawData(), worker.h_in,
                                           static_cast<size_t>(rows) * static_cast<size_t>(num_in) * sizeof(T),
                                           cudaMemcpyHostToDevice, worker.stream));
      launch(worker.d_in.RawData(), rows, worker.d_out.RawData(), worker.stream);
      // Whole rows, although the raw columns are not needed: a 2D copy of only the generated ones is 7 times slower.
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(worker.h_out, worker.d_out.RawData(),
                                           static_cast<size_t>(rows) * aug_width * sizeof(T), cudaMemcpyDeviceToHost,
                                           worker.stream));
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(worker.stream));
      UnpackRows<InT, T, OutT>(in, first_row, rows, num_in, num_gen, worker.h_out, out);
    } catch (...) {
      failed.store(true);
      (void)cudaGetLastError();  // or the next call on this thread reports this error again
      throw;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

template <typename LaunchFn>
void DispatchTypes(const char* api_name, int device_id, const HostMatrix& in, int64_t nrow, int32_t num_in,
                   int32_t num_gen, const HostOutput& out, int num_threads, const LaunchFn& launch) {
  const bool in_f32 = (in.data_type == C_API_DTYPE_FLOAT32);
  const bool out_f32 = (out.data_type == C_API_DTYPE_FLOAT32);
  if (in_f32 && out_f32) {
    TransformChunks<float, float, float>(api_name, device_id, in, nrow, num_in, num_gen, out, num_threads, launch);
  } else if (in_f32) {
    TransformChunks<float, double, double>(api_name, device_id, in, nrow, num_in, num_gen, out, num_threads, launch);
  } else if (out_f32) {
    TransformChunks<double, double, float>(api_name, device_id, in, nrow, num_in, num_gen, out, num_threads, launch);
  } else {
    TransformChunks<double, double, double>(api_name, device_id, in, nrow, num_in, num_gen, out, num_threads, launch);
  }
}

// The size of nrow x ncol float64 values must fit in int64_t, so that no element offset can overflow.
void CheckMatrixSize(const char* api_name, int64_t nrow, int64_t ncol) {
  if (ncol > 0 && nrow > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(double)) / ncol) {
    Log::Fatal("%s: a matrix of %" PRId64 " rows and %" PRId64 " columns is too large", api_name, nrow, ncol);
  }
}

template <typename DevicePool, typename HostPool, typename LaunchPoolFn>
void TransformPoolCUDA(const char* api_name, const HostPool& pool, int32_t num_in, int32_t num_gen, const void* data,
                       int data_type, int64_t nrow, int32_t ncol, int is_row_major, int copy_orig, int out_dtype,
                       void* out, int num_threads, int gpu_device_id, const LaunchPoolFn& launch_pool) {
  if (nrow <= 0) return;
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out);
  if (ncol < num_in) {
    Log::Fatal("%s: ncol (%d) < number of input features of the pool (%d)", api_name, ncol, num_in);
  }
  const HostMatrix in{data, data_type, is_row_major != 0 ? ncol : int64_t{1}, is_row_major != 0 ? int64_t{1} : nrow};
  const int32_t num_raw = (copy_orig != 0) ? num_in : 0;
  CheckMatrixSize(api_name, nrow, ncol);
  CheckMatrixSize(api_name, nrow, static_cast<int64_t>(num_in) + num_gen);
  const HostOutput output{out, out_dtype, static_cast<int64_t>(num_raw) + num_gen, num_raw};
  const int max_threads = std::max(1, OMP_NUM_THREADS());
  const int threads = (num_threads > 0) ? std::min(num_threads, max_threads) : max_threads;

  try {
    const DeviceGuard device_guard(api_name, gpu_device_id);
    const DevicePool device_pool(pool, gpu_device_id);
    // The pool was copied on stream 0 from pageable memory, which can return before the copy is done.
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
    DispatchTypes(api_name, gpu_device_id, in, nrow, num_in, num_gen, output, threads,
                  [&](const auto* d_in, int64_t rows, auto* d_out, cudaStream_t stream) {
                    const int type = sizeof(*d_in) == sizeof(float) ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
                    launch_pool(device_pool, d_in, type, rows, num_in, 1, d_out, stream);
                  });
  } catch (...) {
    (void)cudaGetLastError();  // or the next call on this thread reports this error again
    throw;
  }
}

}  // namespace

void TransformCatCTRPoolCUDA(const EmbeddedCatCTRPool& pool,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int num_threads,
                             int gpu_device_id) {
  TransformPoolCUDA<CUDADeviceCatCTRPool>("FLC_CatCTRTransformEx", pool, pool.num_raw_features, pool.num_ctr_features,
                                          data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                          num_threads, gpu_device_id, LaunchEmbeddedCatCTRTransformCUDA);
}

void TransformFeaturePoolCUDA(const EmbeddedFeaturePool& pool,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              int copy_orig,
                              int out_dtype,
                              void* out,
                              int64_t out_len,
                              int num_threads,
                              int gpu_device_id) {
  const int64_t width =
      static_cast<int64_t>(copy_orig != 0 ? pool.num_input_features : 0) + pool.num_generated_features;
  if (nrow > 0 && width > 0 && nrow > std::max<int64_t>(out_len, 0) / width) {
    Log::Fatal("FLC_FeaturePoolTransformEx: out_len (%" PRId64 ") < required (%" PRId64 " rows x %" PRId64 " columns)",
               out_len, nrow, width);
  }
  TransformPoolCUDA<CUDADeviceFeaturePool>("FLC_FeaturePoolTransformEx", pool, pool.num_input_features,
                                           pool.num_generated_features, data, data_type, nrow, ncol, is_row_major,
                                           copy_orig, out_dtype, out, num_threads, gpu_device_id,
                                           LaunchEmbeddedFeaturePoolTransformCUDA);
}

}  // namespace Falcata

#endif  // USE_CUDA
