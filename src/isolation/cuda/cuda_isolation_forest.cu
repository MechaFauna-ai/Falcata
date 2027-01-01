/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/isolation_forest.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../../boosting/predict_device_router.hpp"

namespace Falcata {

namespace {

constexpr uint32_t kIFDomainSplit = 0x49534F46u;
constexpr uint32_t kIFDomainNormal = 0x49534F4Eu;
constexpr int32_t kIFMaxAxisRandomTries = 64;
constexpr double kIFInfClamp = 1e30;

constexpr int kIFFitBlock = 128;
constexpr int kIFNumWarps = kIFFitBlock / 32;
constexpr int kIFScoreBlock = 256;
constexpr int kIFMaxStackDepth = 36;
constexpr int64_t kIFScoreStreamChunkRows = 65536;
constexpr int64_t kIFScoreMinChunkRows = 1024;
constexpr size_t kIFScoreMaxChunkBytes = 16ULL << 20;  // 16 MiB per slot (<= 32 MiB VRAM + 32 MiB pinned host)
constexpr size_t kIFMaxGlobalWorkspaceBytes = 128ULL << 20;  // 128 MiB cap for global-workspace tree batches

static_assert(kIFMaxStackDepth >= kIsolationMaxDepth + 1,
              "CUDA IsolationForest DFS stack must hold max_depth + 1 frames.");
static_assert(kIFFitBlock == 128, "CUDA IsolationForest fit kernel requires 128 threads (4 warps).");

class ScopedCUDADevice {
 public:
  explicit ScopedCUDADevice(int target_device, bool strict = true) noexcept(false)
      : prev_device_(-1), switched_(false) {
    int cur = -1;
    const cudaError_t get_err = cudaGetDevice(&cur);
    if (get_err == cudaSuccess) {
      prev_device_ = cur;
    }
    if (cur != target_device) {
      if (strict) {
        SetCUDADevice(target_device, __FILE__, __LINE__);
        switched_ = true;
      } else {
        if (cudaSetDevice(target_device) == cudaSuccess) {
          switched_ = true;
        }
      }
    }
    if (strict) {
      CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(target_device);
    }
  }

  ~ScopedCUDADevice() noexcept {
    if (switched_ && prev_device_ >= 0) {
      (void)cudaSetDevice(prev_device_);
    }
  }

  ScopedCUDADevice(const ScopedCUDADevice&) = delete;
  ScopedCUDADevice& operator=(const ScopedCUDADevice&) = delete;

 private:
  int prev_device_;
  bool switched_;
};

template <typename T>
T* AllocDeviceBuffer(size_t count) {
  if (count == 0) {
    return nullptr;
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    Log::Fatal("IsolationForest CUDA allocation byte-count overflow.");
  }
  T* ptr = nullptr;
  CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
  return ptr;
}

template <typename T>
void FreeDeviceBufferNoThrow(T*& ptr) noexcept {
  if (ptr != nullptr) {
    const cudaError_t err = cudaFree(ptr);
    (void)err;
    ptr = nullptr;
  }
}

template <typename T>
struct NoThrowDeviceBuffer {
  T* ptr = nullptr;
  int device_id = 0;

  NoThrowDeviceBuffer() = default;
  NoThrowDeviceBuffer(size_t count, int dev) : ptr(AllocDeviceBuffer<T>(count)), device_id(dev) {}
  ~NoThrowDeviceBuffer() noexcept {
    if (ptr != nullptr) {
      ScopedCUDADevice guard(device_id, /*strict=*/false);
      FreeDeviceBufferNoThrow(ptr);
    }
  }
  NoThrowDeviceBuffer(const NoThrowDeviceBuffer&) = delete;
  NoThrowDeviceBuffer& operator=(const NoThrowDeviceBuffer&) = delete;
};

struct NoThrowCUDAStream {
  cudaStream_t stream = nullptr;
  int device_id = 0;

  NoThrowCUDAStream() = default;
  explicit NoThrowCUDAStream(int dev) : device_id(dev) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~NoThrowCUDAStream() noexcept {
    if (stream != nullptr) {
      ScopedCUDADevice guard(device_id, /*strict=*/false);
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
  NoThrowCUDAStream(const NoThrowCUDAStream&) = delete;
  NoThrowCUDAStream& operator=(const NoThrowCUDAStream&) = delete;
};

struct NoThrowCUDAEvent {
  cudaEvent_t event = nullptr;
  int device_id = 0;

  NoThrowCUDAEvent() = default;
  explicit NoThrowCUDAEvent(int dev) : device_id(dev) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  ~NoThrowCUDAEvent() noexcept {
    if (event != nullptr) {
      ScopedCUDADevice guard(device_id, /*strict=*/false);
      (void)cudaEventDestroy(event);
      event = nullptr;
    }
  }
  NoThrowCUDAEvent(const NoThrowCUDAEvent&) = delete;
  NoThrowCUDAEvent& operator=(const NoThrowCUDAEvent&) = delete;
};

template <typename T>
struct NoThrowPinnedHostBuffer {
  T* ptr = nullptr;
  size_t capacity = 0;

  NoThrowPinnedHostBuffer() = default;
  bool TryAlloc(size_t count, unsigned int flags = cudaHostAllocDefault) noexcept {
    if (count == 0 || count > std::numeric_limits<size_t>::max() / sizeof(T)) {
      return false;
    }
    if (ptr != nullptr && capacity >= count) {
      return true;
    }
    Reset();
    const cudaError_t err = AllocatePinnedHost(
        reinterpret_cast<void**>(&ptr), count * sizeof(T), flags);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = count;
    return true;
  }
  void Reset() noexcept {
    if (ptr != nullptr) {
      (void)FreePinnedHost(ptr);
      ptr = nullptr;
      capacity = 0;
    }
  }
  ~NoThrowPinnedHostBuffer() noexcept {
    Reset();
  }
  NoThrowPinnedHostBuffer(const NoThrowPinnedHostBuffer&) = delete;
  NoThrowPinnedHostBuffer& operator=(const NoThrowPinnedHostBuffer&) = delete;
};

// 32-byte sector-aligned AoS node: one node never straddles two 32-byte L2 cache sectors.
struct alignas(32) DeviceIFNode {
  double value;        // threshold if left >= 0, leaf_depth if left < 0
  int32_t left;
  int32_t right;
  int32_t feat;
  uint8_t miss_left;
  uint8_t pad[11];
};
static_assert(sizeof(DeviceIFNode) == 32, "DeviceIFNode must be 32 bytes.");

struct IFScorePipeline {
  int device_id = 0;
  int64_t chunk_cap = 0;
  size_t x_cap_elems = 0;
  bool initialized = false;
  bool use_pinned = false;
  bool pinned_skipped_for_uma = false;
  std::unique_ptr<NoThrowCUDAStream> h2d_stream;
  std::unique_ptr<NoThrowCUDAStream> compute_stream;
  std::unique_ptr<NoThrowCUDAStream> d2h_stream;
  std::unique_ptr<NoThrowCUDAEvent> h2d_done[2];
  std::unique_ptr<NoThrowCUDAEvent> kernel_done[2];
  std::unique_ptr<NoThrowCUDAEvent> d2h_done[2];
  NoThrowDeviceBuffer<float> d_x[2];
  NoThrowDeviceBuffer<double> d_out[2];
  NoThrowPinnedHostBuffer<float> h_x[2];
  NoThrowPinnedHostBuffer<double> h_out[2];

  void SyncAllNoThrow() noexcept {
    if (initialized) {
      ScopedCUDADevice guard(device_id, /*strict=*/false);
      if (h2d_stream && h2d_stream->stream) (void)cudaStreamSynchronize(h2d_stream->stream);
      if (compute_stream && compute_stream->stream) (void)cudaStreamSynchronize(compute_stream->stream);
      if (d2h_stream && d2h_stream->stream) (void)cudaStreamSynchronize(d2h_stream->stream);
    }
  }

  ~IFScorePipeline() noexcept {
    SyncAllNoThrow();
  }

  void EnsureCapacity(int dev, int64_t req_rows, int32_t ncol) {
    const size_t req_x = static_cast<size_t>(req_rows) * static_cast<size_t>(ncol);
    if (!initialized) {
      device_id = dev;
      h2d_stream.reset(new NoThrowCUDAStream(dev));
      compute_stream.reset(new NoThrowCUDAStream(dev));
      d2h_stream.reset(new NoThrowCUDAStream(dev));
      for (int s = 0; s < 2; ++s) {
        h2d_done[s].reset(new NoThrowCUDAEvent(dev));
        kernel_done[s].reset(new NoThrowCUDAEvent(dev));
        d2h_done[s].reset(new NoThrowCUDAEvent(dev));
      }
      initialized = true;
    }
    const bool shares_host_memory = CUDADeviceSharesHostMemory(dev);
    const bool need_device_grow = (req_rows > chunk_cap || req_x > x_cap_elems);
    if (need_device_grow) {
      // Transactional device reallocation: allocate replacements before freeing old buffers
      // so an OOM failure leaves existing capacity metadata and device pointers consistent.
      NoThrowDeviceBuffer<float> new_dx[2] = {
          NoThrowDeviceBuffer<float>(req_x, dev),
          NoThrowDeviceBuffer<float>(req_x, dev),
      };
      NoThrowDeviceBuffer<double> new_out[2] = {
          NoThrowDeviceBuffer<double>(static_cast<size_t>(req_rows), dev),
          NoThrowDeviceBuffer<double>(static_cast<size_t>(req_rows), dev),
      };
      for (int s = 0; s < 2; ++s) {
        std::swap(d_x[s].ptr, new_dx[s].ptr);
        d_x[s].device_id = dev;
        std::swap(d_out[s].ptr, new_out[s].ptr);
        d_out[s].device_id = dev;
      }
      chunk_cap = req_rows;
      x_cap_elems = req_x;
    }
    // On coherent UMA GPUs (e.g. Jetson Thor), skip pinned host staging (h_x/h_out): copying
    // caller host memory directly into device chunk buffers avoids both 32+ MiB pinned staging
    // allocation and an extra host-to-host memcpy across the same physical LPDDR5X DRAM while
    // keeping device-allocated huge-page d_x/d_out for fast random tree gathers.
    if (shares_host_memory) {
      if (use_pinned) {
        h_x[0].Reset();
        h_x[1].Reset();
        h_out[0].Reset();
        h_out[1].Reset();
        use_pinned = false;
      }
      pinned_skipped_for_uma = true;
    } else if (need_device_grow || pinned_skipped_for_uma) {
      pinned_skipped_for_uma = false;
      use_pinned =
          h_x[0].TryAlloc(x_cap_elems, cudaHostAllocWriteCombined) &&
          h_x[1].TryAlloc(x_cap_elems, cudaHostAllocWriteCombined) &&
          h_out[0].TryAlloc(static_cast<size_t>(chunk_cap), cudaHostAllocDefault) &&
          h_out[1].TryAlloc(static_cast<size_t>(chunk_cap), cudaHostAllocDefault);
      if (!use_pinned) {
        // Release any partially allocated pinned buffers on fallback to avoid holding unused locked RAM.
        h_x[0].Reset();
        h_x[1].Reset();
        h_out[0].Reset();
        h_out[1].Reset();
      }
    }
  }
};

__device__ __forceinline__ int32_t WarpReduceSumI32(int32_t v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float WarpReduceMinF32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (other < v) v = other;
  }
  return v;
}

__device__ __forceinline__ float WarpReduceMaxF32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ double WarpReduceMinF64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (other < v) v = other;
  }
  return v;
}

__device__ __forceinline__ double WarpReduceMaxF64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint4 IFPhiloxRound(const uint4 ctr, const uint2 key) {
  const uint32_t hi0 = __umulhi(0xD2511F53u, ctr.x);
  const uint32_t lo0 = 0xD2511F53u * ctr.x;
  const uint32_t hi1 = __umulhi(0xCD9E8D57u, ctr.z);
  const uint32_t lo1 = 0xCD9E8D57u * ctr.z;
  return make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

__device__ __forceinline__ uint4 IFPhilox10(uint4 ctr, uint2 key) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    ctr = IFPhiloxRound(ctr, key);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return ctr;
}

__device__ __forceinline__ uint32_t IFPhiloxU32Dev(uint32_t key_lo,
                                                   uint32_t key_hi,
                                                   uint32_t tree_id,
                                                   uint32_t step,
                                                   uint32_t sub,
                                                   uint32_t domain) {
  return IFPhilox10(make_uint4(tree_id, step, sub, domain), make_uint2(key_lo, key_hi)).x;
}

__device__ __forceinline__ uint32_t IFPhiloxBoundedDev(uint32_t key_lo,
                                                       uint32_t key_hi,
                                                       uint32_t tree_id,
                                                       uint32_t* step,
                                                       uint32_t sub,
                                                       uint32_t domain,
                                                       uint32_t range) {
  if (range <= 1u) {
    return 0u;
  }
  const uint32_t threshold = (0u - range) % range;
  while (true) {
    const uint32_t r = IFPhiloxU32Dev(key_lo, key_hi, tree_id, (*step)++, sub, domain);
    const uint64_t m = static_cast<uint64_t>(r) * static_cast<uint64_t>(range);
    if (static_cast<uint32_t>(m) >= threshold) {
      return static_cast<uint32_t>(m >> 32);
    }
  }
}

__device__ __forceinline__ double IFPhiloxUniformDev(uint32_t key_lo,
                                                     uint32_t key_hi,
                                                     uint32_t tree_id,
                                                     uint32_t step,
                                                     uint32_t sub) {
  return static_cast<double>(IFPhiloxU32Dev(key_lo, key_hi, tree_id, step, sub, kIFDomainSplit) >> 8) *
         5.9604644775390625e-08;
}

__device__ __forceinline__ double IFPhiloxNormalDev(uint32_t key_lo,
                                                    uint32_t key_hi,
                                                    uint32_t tree_id,
                                                    uint32_t step,
                                                    uint32_t sub) {
  const uint4 r = IFPhilox10(make_uint4(tree_id, step, sub, kIFDomainNormal), make_uint2(key_lo, key_hi));
  const double u1 = (static_cast<double>(r.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(r.y >> 8) * 5.9604644775390625e-08;
  return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

__device__ __forceinline__ double IFAvgPathLenDev(int32_t n) {
  if (n <= 1) {
    return 0.0;
  }
  if (n == 2) {
    return 1.0;
  }
  const double dn = static_cast<double>(n);
  return 2.0 * (log(dn - 1.0) + 0.5772156649015328606) - 2.0 * (dn - 1.0) / dn;
}

__device__ __forceinline__ int32_t SparseFYGetDev(
    const int32_t* sw_pos, const int32_t* sw_val, int32_t num_swaps, int32_t idx) {
  int32_t cur = idx;
  for (int32_t s = num_swaps - 1; s >= 0; --s) {
    if (cur == sw_pos[s]) {
      cur = sw_val[s];
    } else if (cur == sw_val[s]) {
      cur = sw_pos[s];
    }
  }
  return cur;
}

__device__ __forceinline__ double ObliqueCenteredDeltaDev(float v, double imp) {
  if (isnan(v)) {
    return 0.0;
  }
  if (isinf(v)) {
    return (v > 0.0f) ? kIFInfClamp : -kIFInfClamp;
  }
  return __dsub_rn(static_cast<double>(v), imp);
}

struct IFDevFrame {
  int32_t node_id;
  int32_t start;
  int32_t count;
  int32_t depth;
};

struct IFCoopShared {
  float warp_fmin[kIFNumWarps];
  float warp_fmax[kIFNumWarps];
  double warp_dmin[kIFNumWarps];
  double warp_dmax[kIFNumWarps];
  int32_t warp_i0[kIFNumWarps];
  int32_t warp_i1[kIFNumWarps];
  int32_t warp_i2[kIFNumWarps];
  int32_t warp_i3[kIFNumWarps];
  int32_t cand_feat;
  int32_t can_split;
  int32_t has_finite_range;
  int32_t has_fin_inf_split;
  int32_t pos_inf_cnt;
  int32_t nan_cnt;
  int32_t max_thresh_tries;
  int32_t try_ok;
  int32_t lpos;
  float fin_min;
  float fin_max;
  double try_thresh;
  uint8_t try_miss_left;
  double min_z;
  double max_z;
  double feat_var[kIsolationMaxObliqueFeatures];
  int32_t feat_valid[kIsolationMaxObliqueFeatures];
};

// Cooperative 128-thread axis feature evaluation; all 128 threads MUST enter and exit together.
// Preserves exact score parity with TryAxisFeatureCPU.
__device__ bool TryAxisFeatureCoop(const float* __restrict__ data,
                                   int32_t ncol,
                                   const int32_t* s_rows,
                                   int32_t start,
                                   int32_t count,
                                   int32_t min_leaf,
                                   int32_t f,
                                   uint32_t key_lo,
                                   uint32_t key_hi,
                                   uint32_t u_tree,
                                   uint32_t* s_split_step,
                                   IFCoopShared* sh) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;

  float fin_min = CUDART_INF_F;
  float fin_max = -CUDART_INF_F;
  int32_t fin_cnt = 0;
  int32_t neg_inf_cnt = 0;
  int32_t pos_inf_cnt = 0;
  int32_t nan_cnt = 0;

  for (int64_t i = tid; i < static_cast<int64_t>(count); i += kIFFitBlock) {
    const int32_t row = s_rows[start + static_cast<int32_t>(i)];
    const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
    if (isnan(v)) {
      ++nan_cnt;
    } else if (isinf(v)) {
      if (v < 0.0f) {
        ++neg_inf_cnt;
      } else {
        ++pos_inf_cnt;
      }
    } else {
      if (v < fin_min) fin_min = v;
      if (v > fin_max) fin_max = v;
      ++fin_cnt;
    }
  }

  fin_min = WarpReduceMinF32(fin_min);
  fin_max = WarpReduceMaxF32(fin_max);
  fin_cnt = WarpReduceSumI32(fin_cnt);
  neg_inf_cnt = WarpReduceSumI32(neg_inf_cnt);
  pos_inf_cnt = WarpReduceSumI32(pos_inf_cnt);
  nan_cnt = WarpReduceSumI32(nan_cnt);

  if (lane_id == 0) {
    sh->warp_fmin[warp_id] = fin_min;
    sh->warp_fmax[warp_id] = fin_max;
    sh->warp_i0[warp_id] = fin_cnt;
    sh->warp_i1[warp_id] = neg_inf_cnt;
    sh->warp_i2[warp_id] = pos_inf_cnt;
    sh->warp_i3[warp_id] = nan_cnt;
  }
  __syncthreads();

  if (tid == 0) {
    float gmin = CUDART_INF_F;
    float gmax = -CUDART_INF_F;
    int32_t gfin = 0;
    int32_t gninf = 0;
    int32_t gpinf = 0;
    int32_t gnan = 0;
#pragma unroll
    for (int32_t w = 0; w < kIFNumWarps; ++w) {
      if (sh->warp_fmin[w] < gmin) gmin = sh->warp_fmin[w];
      if (sh->warp_fmax[w] > gmax) gmax = sh->warp_fmax[w];
      gfin += sh->warp_i0[w];
      gninf += sh->warp_i1[w];
      gpinf += sh->warp_i2[w];
      gnan += sh->warp_i3[w];
    }
    const bool has_finite_range = (gfin >= 2 && gmax > gmin);
    const bool has_fin_inf_split = (gfin >= 1 && (gninf > 0 || gpinf > 0));
    const bool has_inf_split = (gninf > 0 && gpinf > 0);
    sh->can_split = (has_finite_range || has_fin_inf_split || has_inf_split) ? 1 : 0;
    sh->has_finite_range = has_finite_range ? 1 : 0;
    sh->has_fin_inf_split = has_fin_inf_split ? 1 : 0;
    sh->pos_inf_cnt = gpinf;
    sh->nan_cnt = gnan;
    sh->fin_min = gmin;
    sh->fin_max = gmax;
    sh->max_thresh_tries = (has_finite_range && min_leaf > 1) ? 8 : 1;
    sh->try_ok = 0;
  }
  __syncthreads();

  if (sh->can_split == 0) {
    return false;
  }

  const int32_t max_tt = sh->max_thresh_tries;
  for (int32_t tt = 0; tt < max_tt; ++tt) {
    if (tid == 0) {
      double thresh = 0.0;
      if (sh->has_finite_range != 0) {
        const double u = IFPhiloxUniformDev(key_lo, key_hi, u_tree, (*s_split_step)++, static_cast<uint32_t>(tt));
        const double lo = static_cast<double>(sh->fin_min);
        const double hi = static_cast<double>(sh->fin_max);
        thresh = __dadd_rn(lo, __dmul_rn(u, __dsub_rn(hi, lo)));
        if (!(thresh < hi)) {
          thresh = nextafter(hi, lo);
        }
      } else if (sh->has_fin_inf_split != 0) {
        const double c = static_cast<double>(sh->fin_min);
        thresh = (sh->pos_inf_cnt > 0) ? c : nextafter(c, -CUDART_INF);
      } else {
        thresh = 0.0;
      }
      sh->try_thresh = thresh;
    }
    __syncthreads();

    const double thresh = sh->try_thresh;
    int32_t l_non_miss = 0;
    int32_t r_non_miss = 0;
    for (int64_t i = tid; i < static_cast<int64_t>(count); i += kIFFitBlock) {
      const int32_t row = s_rows[start + static_cast<int32_t>(i)];
      const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
      if (!isnan(v)) {
        if (static_cast<double>(v) <= thresh) {
          ++l_non_miss;
        } else {
          ++r_non_miss;
        }
      }
    }
    l_non_miss = WarpReduceSumI32(l_non_miss);
    r_non_miss = WarpReduceSumI32(r_non_miss);
    if (lane_id == 0) {
      sh->warp_i0[warp_id] = l_non_miss;
      sh->warp_i1[warp_id] = r_non_miss;
    }
    __syncthreads();

    if (tid == 0) {
      int32_t gl = 0;
      int32_t gr = 0;
#pragma unroll
      for (int32_t w = 0; w < kIFNumWarps; ++w) {
        gl += sh->warp_i0[w];
        gr += sh->warp_i1[w];
      }
      const int32_t gnan = sh->nan_cnt;
      uint8_t miss_left = (gl <= gr) ? 1u : 0u;
      int32_t l_tot = gl + (miss_left ? gnan : 0);
      int32_t r_tot = count - l_tot;
      if ((l_tot < min_leaf || r_tot < min_leaf) && gnan > 0) {
        const uint8_t alt_miss = 1u - miss_left;
        const int32_t alt_l = gl + (alt_miss ? gnan : 0);
        const int32_t alt_r = count - alt_l;
        if (alt_l >= min_leaf && alt_r >= min_leaf) {
          miss_left = alt_miss;
          l_tot = alt_l;
          r_tot = alt_r;
        }
      }
      if (l_tot >= min_leaf && r_tot >= min_leaf) {
        sh->try_miss_left = miss_left;
        sh->try_ok = 1;
      }
    }
    __syncthreads();
    if (sh->try_ok != 0) {
      return true;
    }
  }
  return false;
}

template <bool UseSharedSamples>
__global__ void IsolationForestFitKernel(const float* __restrict__ data,
                                         const int32_t* __restrict__ sample_rows,
                                         const int32_t* __restrict__ tree_features,
                                         const int32_t eff_max_features,
                                         const int32_t ncol,
                                         const int32_t psi,
                                         const int32_t max_depth,
                                         const int32_t min_leaf,
                                         const int32_t stride_nodes,
                                         const int32_t split_axis,
                                         const int32_t k_obl,
                                         const uint32_t key_lo,
                                         const uint32_t key_hi,
                                         const int32_t tree_offset,
                                         int32_t* __restrict__ ws_rows,
                                         int32_t* __restrict__ ws_rows_tmp,
                                         double* __restrict__ ws_vals,
                                         int32_t* __restrict__ left_child,
                                         int32_t* __restrict__ right_child,
                                         int32_t* __restrict__ split_feature,
                                         double* __restrict__ threshold,
                                         double* __restrict__ leaf_depth,
                                         uint8_t* __restrict__ missing_go_left,
                                         int32_t* __restrict__ proj_cols,
                                         double* __restrict__ proj_weights,
                                         double* __restrict__ proj_impute) {
  const int32_t local_tree = static_cast<int32_t>(blockIdx.x);
  const int32_t tree_id = tree_offset + local_tree;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane_id) - 1u;
  const uint32_t u_tree = static_cast<uint32_t>(tree_id);
  const size_t base_node = static_cast<size_t>(tree_id) * static_cast<size_t>(stride_nodes);
  const int32_t n_cand = (tree_features != nullptr) ? eff_max_features : ncol;
  const int32_t* tree_feat_row =
      (tree_features != nullptr) ? (tree_features + static_cast<size_t>(tree_id) * static_cast<size_t>(eff_max_features))
                                 : nullptr;
  auto map_feat = [&](int32_t slot) -> int32_t {
    return (tree_feat_row != nullptr) ? tree_feat_row[slot] : slot;
  };

  // Initialize ALL node metadata and projection buffers in parallel (eliminates uninitialized memory).
  for (int64_t i = tid; i < static_cast<int64_t>(stride_nodes); i += kIFFitBlock) {
    const size_t gn = base_node + static_cast<size_t>(i);
    left_child[gn] = -1;
    right_child[gn] = -1;
    split_feature[gn] = 0;
    threshold[gn] = 0.0;
    leaf_depth[gn] = 0.0;
    missing_go_left[gn] = 1u;
    if (split_axis == kIsolationSplitSparseOblique) {
      const size_t pbase = gn * static_cast<size_t>(k_obl);
      for (int32_t j = 0; j < k_obl; ++j) {
        proj_cols[pbase + static_cast<size_t>(j)] = 0;
        proj_weights[pbase + static_cast<size_t>(j)] = 0.0;
        proj_impute[pbase + static_cast<size_t>(j)] = 0.0;
      }
    }
  }

  __shared__ int32_t s_rows_arr[UseSharedSamples ? kIsolationMaxSharedSamples : 1];
  __shared__ int32_t s_rows_tmp_arr[UseSharedSamples ? kIsolationMaxSharedSamples : 1];
  __shared__ double s_vals_arr[UseSharedSamples ? kIsolationMaxSharedSamples : 1];
  const size_t ws_off = static_cast<size_t>(local_tree) * static_cast<size_t>(psi);
  int32_t* const s_rows = UseSharedSamples ? s_rows_arr : (ws_rows + ws_off);
  int32_t* const s_rows_tmp = UseSharedSamples ? s_rows_tmp_arr : (ws_rows_tmp + ws_off);
  double* const s_vals = UseSharedSamples ? s_vals_arr : ((ws_vals != nullptr) ? (ws_vals + ws_off) : nullptr);
  __shared__ IFDevFrame s_stack[kIFMaxStackDepth];
  __shared__ int32_t s_sp;
  __shared__ int32_t s_next_node;
  __shared__ uint32_t s_split_step;
  __shared__ IFDevFrame s_cur;
  __shared__ int32_t s_cols[kIsolationMaxObliqueFeatures];
  __shared__ double s_w[kIsolationMaxObliqueFeatures];
  __shared__ double s_imp[kIsolationMaxObliqueFeatures];
  __shared__ int32_t s_active_feats;
  __shared__ int32_t s_split_ok;
  __shared__ int32_t s_picked[kIFMaxAxisRandomTries];
  __shared__ int32_t s_sw_a[kIFMaxAxisRandomTries];
  __shared__ int32_t s_sw_b[kIFMaxAxisRandomTries];
  __shared__ IFCoopShared s_coop;

  // Load pre-sampled exact without-replacement rows in parallel.
  const size_t sample_base = static_cast<size_t>(tree_id) * static_cast<size_t>(psi);
  for (int64_t i = tid; i < static_cast<int64_t>(psi); i += kIFFitBlock) {
    s_rows[i] = (sample_rows != nullptr)
                    ? sample_rows[sample_base + static_cast<size_t>(i)]
                    : static_cast<int32_t>(sample_base + static_cast<size_t>(i));
  }

  if (tid == 0) {
    s_stack[0] = IFDevFrame{0, 0, psi, 0};
    s_sp = 1;
    s_next_node = 1;
    s_split_step = 0u;
  }
  __syncthreads();

  while (true) {
    if (tid == 0) {
      if (s_sp > 0) {
        s_cur = s_stack[--s_sp];
      } else {
        s_cur.node_id = -1;
      }
    }
    __syncthreads();
    if (s_cur.node_id < 0) {
      break;
    }

    const int32_t node_id = s_cur.node_id;
    const int32_t start = s_cur.start;
    const int32_t cnt = s_cur.count;
    const int32_t depth = s_cur.depth;
    const size_t gn = base_node + static_cast<size_t>(node_id);

    if (cnt / 2 < min_leaf || depth >= max_depth || stride_nodes - s_next_node < 2) {
      if (tid == 0) {
        left_child[gn] = -1;
        right_child[gn] = -1;
        leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
      }
      __syncthreads();
      continue;
    }

    if (split_axis == kIsolationSplitAxisAligned) {
      if (tid == 0) {
        s_split_ok = 0;
      }
      __syncthreads();

      const int32_t n_rand = (n_cand < kIFMaxAxisRandomTries) ? n_cand : kIFMaxAxisRandomTries;
      // Sparse Fisher-Yates state maintained by thread 0 in shared memory (zero per-thread local spill).
      int32_t n_swaps = 0;
      for (int32_t k = 0; k < n_rand; ++k) {
        if (tid == 0) {
          const int32_t r = k + static_cast<int32_t>(IFPhiloxBoundedDev(
              key_lo, key_hi, u_tree, &s_split_step, static_cast<uint32_t>(k), kIFDomainSplit,
              static_cast<uint32_t>(n_cand - k)));
          const int32_t slot = SparseFYGetDev(s_sw_a, s_sw_b, n_swaps, r);
          s_sw_a[n_swaps] = k;
          s_sw_b[n_swaps] = r;
          ++n_swaps;
          s_picked[k] = slot;
          s_coop.cand_feat = map_feat(slot);
        }
        __syncthreads();
        const int32_t cand = s_coop.cand_feat;
        if (TryAxisFeatureCoop(data, ncol, s_rows, start, cnt, min_leaf, cand,
                               key_lo, key_hi, u_tree, &s_split_step, &s_coop)) {
          if (tid == 0) {
            s_split_ok = 1;
          }
          __syncthreads();
          break;
        }
      }

      if (s_split_ok == 0 && n_rand < n_cand) {
        int32_t start_f = 0;
        if (tid == 0) {
          start_f = static_cast<int32_t>(
              IFPhiloxBoundedDev(key_lo, key_hi, u_tree, &s_split_step, 0u, kIFDomainSplit,
                                 static_cast<uint32_t>(n_cand)));
        }
        int32_t step_cursor = 0;
        while (true) {
          if (tid == 0) {
            int32_t next_cand = -1;
            while (step_cursor < n_cand) {
              const int32_t slot = (start_f + step_cursor) % n_cand;
              ++step_cursor;
              bool tried = false;
              for (int32_t j = 0; j < n_rand; ++j) {
                if (s_picked[j] == slot) {
                  tried = true;
                  break;
                }
              }
              if (!tried) {
                next_cand = map_feat(slot);
                break;
              }
            }
            s_coop.cand_feat = next_cand;
          }
          __syncthreads();
          const int32_t cand = s_coop.cand_feat;
          if (cand < 0) {
            break;
          }
          if (TryAxisFeatureCoop(data, ncol, s_rows, start, cnt, min_leaf, cand,
                                 key_lo, key_hi, u_tree, &s_split_step, &s_coop)) {
            if (tid == 0) {
              s_split_ok = 1;
            }
            __syncthreads();
            break;
          }
        }
      }

      if (s_split_ok != 0) {
        const int32_t chosen_feat = s_coop.cand_feat;
        const double chosen_thresh = s_coop.try_thresh;
        const uint8_t chosen_miss_left = s_coop.try_miss_left;

        // Cooperative exact-order 128-thread ballot partition (left ascending, right descending).
        int32_t l_base = 0;
        int32_t r_base = 0;
        for (int64_t chunk = 0; chunk < static_cast<int64_t>(cnt); chunk += kIFFitBlock) {
          const int64_t idx = chunk + tid;
          const bool valid = (idx < static_cast<int64_t>(cnt));
          int32_t row = 0;
          bool go_left = false;
          bool go_right = false;
          if (valid) {
            row = s_rows[start + static_cast<int32_t>(idx)];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(chosen_feat)];
            go_left = isnan(v) ? (chosen_miss_left != 0u) : (static_cast<double>(v) <= chosen_thresh);
            go_right = !go_left;
          }
          const uint32_t l_mask = __ballot_sync(0xFFFFFFFFu, go_left);
          const uint32_t r_mask = __ballot_sync(0xFFFFFFFFu, go_right);
          const int32_t l_in_warp = __popc(l_mask & lane_lt_mask);
          const int32_t r_in_warp = __popc(r_mask & lane_lt_mask);
          if (lane_id == 0) {
            s_coop.warp_i0[warp_id] = __popc(l_mask);
            s_coop.warp_i1[warp_id] = __popc(r_mask);
          }
          __syncthreads();
          int32_t l_woff = 0;
          int32_t r_woff = 0;
          for (int32_t w = 0; w < warp_id; ++w) {
            l_woff += s_coop.warp_i0[w];
            r_woff += s_coop.warp_i1[w];
          }
          if (go_left) {
            s_rows_tmp[l_base + l_woff + l_in_warp] = row;
          } else if (go_right) {
            s_rows_tmp[cnt - 1 - (r_base + r_woff + r_in_warp)] = row;
          }
#pragma unroll
          for (int32_t w = 0; w < kIFNumWarps; ++w) {
            l_base += s_coop.warp_i0[w];
            r_base += s_coop.warp_i1[w];
          }
          __syncthreads();
        }
        for (int64_t i = tid; i < static_cast<int64_t>(cnt); i += kIFFitBlock) {
          s_rows[start + static_cast<int32_t>(i)] = s_rows_tmp[i];
        }
        if (tid == 0) {
          const int32_t lc = s_next_node++;
          const int32_t rc = s_next_node++;
          left_child[gn] = lc;
          right_child[gn] = rc;
          split_feature[gn] = chosen_feat;
          threshold[gn] = chosen_thresh;
          missing_go_left[gn] = chosen_miss_left;
          s_stack[s_sp++] = IFDevFrame{rc, start + l_base, cnt - l_base, depth + 1};
          s_stack[s_sp++] = IFDevFrame{lc, start, l_base, depth + 1};
        }
      } else {
        if (tid == 0) {
          left_child[gn] = -1;
          right_child[gn] = -1;
          leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
        }
      }
      __syncthreads();
    } else {
      // Sparse-oblique split: feature-parallel deterministic two-pass variance +
      // 128-thread cooperative projection, min/max reduction, and exact-order ballot partition.
      if (tid == 0) {
        s_split_ok = 0;
      }
      __syncthreads();

      const int32_t max_tries = 16;
      for (int32_t attempt = 0; attempt < max_tries; ++attempt) {
        if (tid == 0) {
          int32_t sw_a[kIsolationMaxObliqueFeatures];
          int32_t sw_b[kIsolationMaxObliqueFeatures];
          for (int32_t j = 0; j < k_obl; ++j) {
            const int32_t r = j + static_cast<int32_t>(IFPhiloxBoundedDev(
                key_lo, key_hi, u_tree, &s_split_step, static_cast<uint32_t>(j), kIFDomainSplit,
                static_cast<uint32_t>(n_cand - j)));
            const int32_t slot = SparseFYGetDev(sw_a, sw_b, j, r);
            s_cols[j] = map_feat(slot);
            sw_a[j] = j;
            sw_b[j] = r;
          }
        }
        __syncthreads();

        // Compute per-feature exact two-pass mean and variance in parallel across tid < k_obl
        // (preserving exact sequential index summation order 0..cnt-1 for bit-identical CPU/CUDA parity).
        if (tid < k_obl) {
          const int32_t f = s_cols[tid];
          double sum = 0.0;
          float fmin = CUDART_INF_F;
          float fmax = -CUDART_INF_F;
          int32_t fcnt = 0;
          for (int32_t i = 0; i < cnt; ++i) {
            const int32_t row = s_rows[start + i];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
            if (isfinite(v)) {
              sum = __dadd_rn(sum, static_cast<double>(v));
              if (v < fmin) fmin = v;
              if (v > fmax) fmax = v;
              ++fcnt;
            }
          }
          const double mean = (fcnt > 0) ? __ddiv_rn(sum, static_cast<double>(fcnt)) : 0.0;
          s_imp[tid] = mean;
          double var = 0.0;
          int32_t valid = 0;
          if (fcnt >= 2 && fmax > fmin) {
            double sse = 0.0;
            for (int32_t i = 0; i < cnt; ++i) {
              const int32_t row = s_rows[start + i];
              const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
              if (isfinite(v)) {
                const double d = __dsub_rn(static_cast<double>(v), mean);
                sse = __dadd_rn(sse, __dmul_rn(d, d));
              }
            }
            var = __ddiv_rn(sse, static_cast<double>(fcnt));
            if (var > 0.0 && isfinite(var)) {
              valid = 1;
            }
          }
          s_coop.feat_var[tid] = var;
          s_coop.feat_valid[tid] = valid;
        }
        __syncthreads();

        if (tid == 0) {
          int32_t active_feats = 0;
          double max_abs_w = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const double n_draw = IFPhiloxNormalDev(key_lo, key_hi, u_tree, s_split_step++, static_cast<uint32_t>(j));
            if (s_coop.feat_valid[j] != 0) {
              const double std_v = sqrt(s_coop.feat_var[j]);
              const double w = __ddiv_rn(n_draw, std_v);
              if (isfinite(w) && fabs(w) > 0.0) {
                s_w[j] = w;
                if (fabs(w) > max_abs_w) {
                  max_abs_w = fabs(w);
                }
                ++active_feats;
              } else {
                s_w[j] = 0.0;
              }
            } else {
              s_w[j] = 0.0;
            }
          }
          if (active_feats > 0 && max_abs_w > 0.0 && isfinite(max_abs_w)) {
            const double inv_scale = __ddiv_rn(1.0, max_abs_w);
            for (int32_t j = 0; j < k_obl; ++j) {
              s_w[j] = __dmul_rn(s_w[j], inv_scale);
            }
            s_active_feats = active_feats;
          } else {
            s_active_feats = 0;
          }
        }
        __syncthreads();

        if (s_active_feats == 0) {
          continue;
        }

        // Compute centered projections and local min/max in parallel across all 128 threads.
        double local_min_z = CUDART_INF;
        double local_max_z = -CUDART_INF;
        for (int64_t i = tid; i < static_cast<int64_t>(cnt); i += kIFFitBlock) {
          const int32_t row = s_rows[start + static_cast<int32_t>(i)];
          const float* row_ptr = data + static_cast<size_t>(row) * static_cast<size_t>(ncol);
          double z = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const double w = s_w[j];
            if (w != 0.0) {
              const double dx = ObliqueCenteredDeltaDev(row_ptr[s_cols[j]], s_imp[j]);
              z = __dadd_rn(z, __dmul_rn(w, dx));
            }
          }
          s_vals[i] = z;
          if (z < local_min_z) local_min_z = z;
          if (z > local_max_z) local_max_z = z;
        }
        local_min_z = WarpReduceMinF64(local_min_z);
        local_max_z = WarpReduceMaxF64(local_max_z);
        if (lane_id == 0) {
          s_coop.warp_dmin[warp_id] = local_min_z;
          s_coop.warp_dmax[warp_id] = local_max_z;
        }
        __syncthreads();

        if (tid == 0) {
          double min_z = CUDART_INF;
          double max_z = -CUDART_INF;
#pragma unroll
          for (int32_t w = 0; w < kIFNumWarps; ++w) {
            if (s_coop.warp_dmin[w] < min_z) min_z = s_coop.warp_dmin[w];
            if (s_coop.warp_dmax[w] > max_z) max_z = s_coop.warp_dmax[w];
          }
          s_coop.min_z = min_z;
          s_coop.max_z = max_z;
          s_coop.can_split = (isfinite(min_z) && isfinite(max_z) && max_z > min_z) ? 1 : 0;
          s_coop.try_ok = 0;
        }
        __syncthreads();

        if (s_coop.can_split != 0) {
          const int32_t max_thresh_tries = (min_leaf > 1) ? 8 : 1;
          for (int32_t tt = 0; tt < max_thresh_tries; ++tt) {
            if (tid == 0) {
              const double u = IFPhiloxUniformDev(key_lo, key_hi, u_tree, s_split_step++, static_cast<uint32_t>(tt));
              double thresh = __dadd_rn(s_coop.min_z, __dmul_rn(u, __dsub_rn(s_coop.max_z, s_coop.min_z)));
              if (!(thresh < s_coop.max_z)) {
                thresh = nextafter(s_coop.max_z, s_coop.min_z);
              }
              s_coop.try_thresh = thresh;
            }
            __syncthreads();

            const double thresh = s_coop.try_thresh;
            int32_t local_l = 0;
            for (int64_t i = tid; i < static_cast<int64_t>(cnt); i += kIFFitBlock) {
              if (s_vals[i] <= thresh) {
                ++local_l;
              }
            }
            local_l = WarpReduceSumI32(local_l);
            if (lane_id == 0) {
              s_coop.warp_i0[warp_id] = local_l;
            }
            __syncthreads();

            if (tid == 0) {
              int32_t lpos = 0;
#pragma unroll
              for (int32_t w = 0; w < kIFNumWarps; ++w) {
                lpos += s_coop.warp_i0[w];
              }
              if (lpos >= min_leaf && cnt - lpos >= min_leaf) {
                s_coop.lpos = lpos;
                s_coop.try_ok = 1;
              }
            }
            __syncthreads();

            if (s_coop.try_ok != 0) {
              // Cooperative exact-order 128-thread ballot partition on s_vals[idx] <= thresh.
              int32_t l_base = 0;
              int32_t r_base = 0;
              for (int64_t chunk = 0; chunk < static_cast<int64_t>(cnt); chunk += kIFFitBlock) {
                const int64_t idx = chunk + tid;
                const bool valid = (idx < static_cast<int64_t>(cnt));
                int32_t row = 0;
                bool go_left = false;
                bool go_right = false;
                if (valid) {
                  row = s_rows[start + static_cast<int32_t>(idx)];
                  go_left = (s_vals[idx] <= thresh);
                  go_right = !go_left;
                }
                const uint32_t l_mask = __ballot_sync(0xFFFFFFFFu, go_left);
                const uint32_t r_mask = __ballot_sync(0xFFFFFFFFu, go_right);
                const int32_t l_in_warp = __popc(l_mask & lane_lt_mask);
                const int32_t r_in_warp = __popc(r_mask & lane_lt_mask);
                if (lane_id == 0) {
                  s_coop.warp_i0[warp_id] = __popc(l_mask);
                  s_coop.warp_i1[warp_id] = __popc(r_mask);
                }
                __syncthreads();
                int32_t l_woff = 0;
                int32_t r_woff = 0;
                for (int32_t w = 0; w < warp_id; ++w) {
                  l_woff += s_coop.warp_i0[w];
                  r_woff += s_coop.warp_i1[w];
                }
                if (go_left) {
                  s_rows_tmp[l_base + l_woff + l_in_warp] = row;
                } else if (go_right) {
                  s_rows_tmp[cnt - 1 - (r_base + r_woff + r_in_warp)] = row;
                }
#pragma unroll
                for (int32_t w = 0; w < kIFNumWarps; ++w) {
                  l_base += s_coop.warp_i0[w];
                  r_base += s_coop.warp_i1[w];
                }
                __syncthreads();
              }
              for (int64_t i = tid; i < static_cast<int64_t>(cnt); i += kIFFitBlock) {
                s_rows[start + static_cast<int32_t>(i)] = s_rows_tmp[i];
              }
              if (tid == 0) {
                const int32_t lc = s_next_node++;
                const int32_t rc = s_next_node++;
                left_child[gn] = lc;
                right_child[gn] = rc;
                split_feature[gn] = 0;
                threshold[gn] = thresh;
                missing_go_left[gn] = 1u;
                const size_t pbase = gn * static_cast<size_t>(k_obl);
                for (int32_t j = 0; j < k_obl; ++j) {
                  proj_cols[pbase + static_cast<size_t>(j)] = s_cols[j];
                  proj_weights[pbase + static_cast<size_t>(j)] = s_w[j];
                  proj_impute[pbase + static_cast<size_t>(j)] = s_imp[j];
                }
                s_stack[s_sp++] = IFDevFrame{rc, start + l_base, cnt - l_base, depth + 1};
                s_stack[s_sp++] = IFDevFrame{lc, start, l_base, depth + 1};
                s_split_ok = 1;
              }
              __syncthreads();
              break;
            }
          }
        }
        if (s_split_ok != 0) {
          break;
        }
      }

      if (s_split_ok == 0) {
        if (tid == 0) {
          left_child[gn] = -1;
          right_child[gn] = -1;
          leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
        }
        __syncthreads();
      }
    }
  }
}

__global__ void PackIFNodesKernel(const size_t total_nodes,
                                  const int32_t* __restrict__ left_child,
                                  const int32_t* __restrict__ right_child,
                                  const int32_t* __restrict__ split_feature,
                                  const double* __restrict__ threshold,
                                  const double* __restrict__ leaf_depth,
                                  const uint8_t* __restrict__ missing_go_left,
                                  DeviceIFNode* __restrict__ out_nodes) {
  const size_t start = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
  const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = start; idx < total_nodes; idx += step) {
    DeviceIFNode n{};
    const int32_t lc = left_child[idx];
    n.left = lc;
    n.right = right_child[idx];
    n.feat = split_feature[idx];
    n.miss_left = missing_go_left[idx];
    n.value = (lc < 0) ? leaf_depth[idx] : threshold[idx];
    out_nodes[idx] = n;
  }
}

__global__ void IsolationForestScoreKernel(const float* __restrict__ data,
                                           const int64_t nrow,
                                           const int32_t ncol,
                                           const int32_t num_trees,
                                           const int32_t stride_nodes,
                                           const int32_t split_axis,
                                           const int32_t k_obl,
                                           const double inv_num_trees,
                                           const double c_psi,
                                           const DeviceIFNode* __restrict__ nodes,
                                           const int32_t* __restrict__ proj_cols,
                                           const double* __restrict__ proj_weights,
                                           const double* __restrict__ proj_impute,
                                           double* __restrict__ out_scores) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) {
    return;
  }
  const float* row = data + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  double sum_depth = 0.0;
  if (split_axis == kIsolationSplitAxisAligned) {
    for (int32_t t = 0; t < num_trees; ++t) {
      const DeviceIFNode* tree_nodes = nodes + static_cast<size_t>(t) * static_cast<size_t>(stride_nodes);
      int32_t node = 0;
      while (true) {
        const DeviceIFNode cur = tree_nodes[node];
        if (cur.left < 0) {
          sum_depth = __dadd_rn(sum_depth, cur.value);
          break;
        }
        const float v = __ldg(row + cur.feat);
        const bool go_left = isnan(v) ? (cur.miss_left != 0u) : (static_cast<double>(v) <= cur.value);
        node = go_left ? cur.left : cur.right;
      }
    }
  } else {
    for (int32_t t = 0; t < num_trees; ++t) {
      const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride_nodes);
      const DeviceIFNode* tree_nodes = nodes + base;
      int32_t node = 0;
      while (true) {
        const DeviceIFNode cur = tree_nodes[node];
        if (cur.left < 0) {
          sum_depth = __dadd_rn(sum_depth, cur.value);
          break;
        }
        const size_t pbase = (base + static_cast<size_t>(node)) * static_cast<size_t>(k_obl);
        double z = 0.0;
        for (int32_t j = 0; j < k_obl; ++j) {
          const double w = __ldg(proj_weights + pbase + static_cast<size_t>(j));
          if (w != 0.0) {
            const float v = __ldg(row + __ldg(proj_cols + pbase + static_cast<size_t>(j)));
            const double dx = ObliqueCenteredDeltaDev(v, __ldg(proj_impute + pbase + static_cast<size_t>(j)));
            z = __dadd_rn(z, __dmul_rn(w, dx));
          }
        }
        node = (z <= cur.value) ? cur.left : cur.right;
      }
    }
  }
  const double mean_depth = __dmul_rn(sum_depth, inv_num_trees);
  out_scores[r] = exp2(-__ddiv_rn(mean_depth, c_psi));
}

}  // namespace

struct CUDADeviceIsolationForest {
  int device_id = 0;
  int32_t* left_child = nullptr;
  int32_t* right_child = nullptr;
  int32_t* split_feature = nullptr;
  double* threshold = nullptr;
  double* leaf_depth = nullptr;
  uint8_t* missing_go_left = nullptr;
  int32_t* proj_cols = nullptr;
  double* proj_weights = nullptr;
  double* proj_impute = nullptr;
  // Packed 32-byte AoS nodes for cache-friendly scoring (1 cache sector per node).
  DeviceIFNode* packed_nodes = nullptr;
  // Reusable pinned-staging + 3-stream scoring pipeline (try-locked for zero-contention reuse).
  mutable std::mutex score_pipeline_mutex;
  mutable std::unique_ptr<IFScorePipeline> cached_pipeline;
};

void CUDADeviceIsolationForestDeleter::operator()(CUDADeviceIsolationForest* ptr) const noexcept {
  if (ptr == nullptr) {
    return;
  }
  ScopedCUDADevice guard(ptr->device_id, /*strict=*/false);
  ptr->cached_pipeline.reset();
  FreeDeviceBufferNoThrow(ptr->packed_nodes);
  FreeDeviceBufferNoThrow(ptr->left_child);
  FreeDeviceBufferNoThrow(ptr->right_child);
  FreeDeviceBufferNoThrow(ptr->split_feature);
  FreeDeviceBufferNoThrow(ptr->threshold);
  FreeDeviceBufferNoThrow(ptr->leaf_depth);
  FreeDeviceBufferNoThrow(ptr->missing_go_left);
  FreeDeviceBufferNoThrow(ptr->proj_cols);
  FreeDeviceBufferNoThrow(ptr->proj_weights);
  FreeDeviceBufferNoThrow(ptr->proj_impute);
  delete ptr;
}

namespace {

void BuildPackedDeviceNodes(CUDADeviceIsolationForest* df, size_t total_nodes) {
  df->packed_nodes = AllocDeviceBuffer<DeviceIFNode>(total_nodes);
  const unsigned int nblocks = static_cast<unsigned int>(
      std::min<size_t>((total_nodes + 255u) / 256u, 65535u));
  if (nblocks > 0u) {
    PackIFNodesKernel<<<nblocks, 256>>>(
        total_nodes, df->left_child, df->right_child, df->split_feature,
        df->threshold, df->leaf_depth, df->missing_go_left, df->packed_nodes);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
}

void EnsureDeviceForestLocked(const IsolationForestModel& model) {
  if (model.device_forest != nullptr) {
    return;
  }
  ScopedCUDADevice guard(model.device_id);
  std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter> df(new CUDADeviceIsolationForest());
  df->device_id = model.device_id;
  const size_t total_nodes = static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
  df->left_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->right_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->split_feature = AllocDeviceBuffer<int32_t>(total_nodes);
  df->threshold = AllocDeviceBuffer<double>(total_nodes);
  df->leaf_depth = AllocDeviceBuffer<double>(total_nodes);
  df->missing_go_left = AllocDeviceBuffer<uint8_t>(total_nodes);

  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->left_child, model.left_child.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->right_child, model.right_child.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->split_feature, model.split_feature.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->threshold, model.threshold.data(), total_nodes * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->leaf_depth, model.leaf_depth.data(), total_nodes * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->missing_go_left, model.missing_go_left.data(), total_nodes * sizeof(uint8_t), cudaMemcpyHostToDevice));

  size_t total_proj = 0;
  const bool is_oblique = (model.split_axis == kIsolationSplitSparseOblique);
  if (is_oblique) {
    total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
    df->proj_cols = AllocDeviceBuffer<int32_t>(total_proj);
    df->proj_weights = AllocDeviceBuffer<double>(total_proj);
    df->proj_impute = AllocDeviceBuffer<double>(total_proj);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_cols, model.proj_cols.data(), total_proj * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_weights, model.proj_weights.data(), total_proj * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_impute, model.proj_impute.data(), total_proj * sizeof(double), cudaMemcpyHostToDevice));
  }
  BuildPackedDeviceNodes(df.get(), total_nodes);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  model.device_forest = std::move(df);
}

}  // namespace

void FitIsolationForestCUDA(const float* data_row_major,
                            int64_t nrow,
                            const int32_t* sample_rows,
                            const int32_t* tree_features,
                            int32_t eff_max_features,
                            IsolationForestModel* model) {
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(sample_rows);
  CHECK_NOTNULL(model);
  CHECK_GE(model->num_trees, 1);
  CHECK_GE(model->effective_samples, 2);
  CHECK_LE(model->max_depth, kIsolationMaxDepth);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    CHECK_GE(model->oblique_num_features, 1);
    CHECK_LE(model->oblique_num_features, kIsolationMaxObliqueFeatures);
  }

  ScopedCUDADevice guard(model->device_id);
  const size_t total_nodes = static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->stride_nodes);
  const size_t total_samples = static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->effective_samples);
  const int32_t ncol = model->num_features;

  std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter> df(new CUDADeviceIsolationForest());
  df->device_id = model->device_id;
  df->left_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->right_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->split_feature = AllocDeviceBuffer<int32_t>(total_nodes);
  df->threshold = AllocDeviceBuffer<double>(total_nodes);
  df->leaf_depth = AllocDeviceBuffer<double>(total_nodes);
  df->missing_go_left = AllocDeviceBuffer<uint8_t>(total_nodes);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
    df->proj_cols = AllocDeviceBuffer<int32_t>(total_proj);
    df->proj_weights = AllocDeviceBuffer<double>(total_proj);
    df->proj_impute = AllocDeviceBuffer<double>(total_proj);
  }

  // Upload only the gathered sampled rows when nrow > num_trees * psi (avoids OOM on 100M-row tables).
  // On coherent UMA GPUs (CUDADeviceSharesHostMemory), the fit kernel reads populated host buffers
  // directly (avoiding redundant device allocations and synchronous H2D copies); compact stays alive
  // on the stack until SynchronizeCUDADevice() finishes below.
  const bool shares_host_memory = CUDADeviceSharesHostMemory(model->device_id);
  std::vector<float> compact;
  NoThrowDeviceBuffer<float> d_data;
  NoThrowDeviceBuffer<int32_t> d_sample_rows;
  const float* kernel_data_ptr = nullptr;
  const int32_t* kernel_sample_rows_ptr = nullptr;
  const bool use_compact =
      (static_cast<uint64_t>(nrow) > static_cast<uint64_t>(total_samples)) &&
      (total_samples <= static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  if (use_compact) {
    compact.resize(total_samples * static_cast<size_t>(ncol));
    const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
    for (size_t i = 0; i < total_samples; ++i) {
      const int32_t r = sample_rows[i];
      std::memcpy(compact.data() + i * static_cast<size_t>(ncol),
                  data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol),
                  row_bytes);
    }
    if (shares_host_memory) {
      kernel_data_ptr = compact.data();
    } else {
      d_data.device_id = model->device_id;
      d_data.ptr = AllocDeviceBuffer<float>(compact.size());
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_data.ptr, compact.data(), compact.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<float>().swap(compact);  // release host staging immediately after synchronous H2D upload
      kernel_data_ptr = d_data.ptr;
    }
  } else if (shares_host_memory) {
    kernel_data_ptr = data_row_major;
    kernel_sample_rows_ptr = sample_rows;
  } else {
    const size_t total_elems = static_cast<size_t>(nrow) * static_cast<size_t>(ncol);
    d_data.device_id = model->device_id;
    d_data.ptr = AllocDeviceBuffer<float>(total_elems);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_data.ptr, data_row_major, total_elems * sizeof(float), cudaMemcpyHostToDevice));
    kernel_data_ptr = d_data.ptr;

    d_sample_rows.device_id = model->device_id;
    d_sample_rows.ptr = AllocDeviceBuffer<int32_t>(total_samples);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_sample_rows.ptr, sample_rows, total_samples * sizeof(int32_t), cudaMemcpyHostToDevice));
    kernel_sample_rows_ptr = d_sample_rows.ptr;
  }

  NoThrowDeviceBuffer<int32_t> d_tree_features;
  const int32_t* kernel_tree_features_ptr = nullptr;
  if (tree_features != nullptr) {
    if (shares_host_memory) {
      kernel_tree_features_ptr = tree_features;
    } else {
      const size_t total_tf =
          static_cast<size_t>(model->num_trees) * static_cast<size_t>(eff_max_features);
      d_tree_features.device_id = model->device_id;
      d_tree_features.ptr = AllocDeviceBuffer<int32_t>(total_tf);
      CUDASUCCESS_OR_FATAL(
          cudaMemcpy(d_tree_features.ptr, tree_features, total_tf * sizeof(int32_t), cudaMemcpyHostToDevice));
      kernel_tree_features_ptr = d_tree_features.ptr;
    }
  }

  const uint32_t key_lo = static_cast<uint32_t>(model->seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(model->seed >> 32);
  NoThrowDeviceBuffer<int32_t> d_ws_rows;
  NoThrowDeviceBuffer<int32_t> d_ws_rows_tmp;
  NoThrowDeviceBuffer<double> d_ws_vals;
  struct DeviceDrainOnError {
    bool synced = false;
    ~DeviceDrainOnError() noexcept {
      if (!synced) {
        (void)Falcata::SynchronizeCUDADeviceNoThrow();
      }
    }
  } fit_drain;
  if (model->effective_samples <= kIsolationMaxSharedSamples) {
    IsolationForestFitKernel<true><<<model->num_trees, kIFFitBlock>>>(
        kernel_data_ptr,
        kernel_sample_rows_ptr,
        kernel_tree_features_ptr,
        eff_max_features,
        ncol,
        model->effective_samples,
        model->max_depth,
        model->min_samples_leaf,
        model->stride_nodes,
        model->split_axis,
        model->oblique_num_features,
        key_lo,
        key_hi,
        /*tree_offset=*/0,
        nullptr,
        nullptr,
        nullptr,
        df->left_child,
        df->right_child,
        df->split_feature,
        df->threshold,
        df->leaf_depth,
        df->missing_go_left,
        df->proj_cols,
        df->proj_weights,
        df->proj_impute);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    const size_t psi_u = static_cast<size_t>(model->effective_samples);
    const bool is_oblique = (model->split_axis == kIsolationSplitSparseOblique);
    const size_t per_tree_ws_bytes =
        psi_u * (2u * sizeof(int32_t) + (is_oblique ? sizeof(double) : 0u));
    const int32_t trees_per_batch = static_cast<int32_t>(
        std::max<size_t>(1u, std::min<size_t>(
                                 static_cast<size_t>(model->num_trees),
                                 kIFMaxGlobalWorkspaceBytes / std::max<size_t>(per_tree_ws_bytes, 1u))));
    const size_t ws_elems = static_cast<size_t>(trees_per_batch) * psi_u;
    d_ws_rows.device_id = model->device_id;
    d_ws_rows.ptr = AllocDeviceBuffer<int32_t>(ws_elems);
    d_ws_rows_tmp.device_id = model->device_id;
    d_ws_rows_tmp.ptr = AllocDeviceBuffer<int32_t>(ws_elems);
    if (is_oblique) {
      d_ws_vals.device_id = model->device_id;
      d_ws_vals.ptr = AllocDeviceBuffer<double>(ws_elems);
    }
    for (int32_t t0 = 0; t0 < model->num_trees; t0 += trees_per_batch) {
      const int32_t cur_trees = std::min<int32_t>(trees_per_batch, model->num_trees - t0);
      IsolationForestFitKernel<false><<<cur_trees, kIFFitBlock>>>(
          kernel_data_ptr,
          kernel_sample_rows_ptr,
          kernel_tree_features_ptr,
          eff_max_features,
          ncol,
          model->effective_samples,
          model->max_depth,
          model->min_samples_leaf,
          model->stride_nodes,
          model->split_axis,
          model->oblique_num_features,
          key_lo,
          key_hi,
          t0,
          d_ws_rows.ptr,
          d_ws_rows_tmp.ptr,
          d_ws_vals.ptr,
          df->left_child,
          df->right_child,
          df->split_feature,
          df->threshold,
          df->leaf_depth,
          df->missing_go_left,
          df->proj_cols,
          df->proj_weights,
          df->proj_impute);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  }
  BuildPackedDeviceNodes(df.get(), total_nodes);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  fit_drain.synced = true;

  model->device_forest = std::move(df);
  model->host_synced = false;
}

void SyncIsolationForestToHostCUDA(const IsolationForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.host_synced) {
    return;
  }
  CHECK_NOTNULL(model.device_forest.get());
  ScopedCUDADevice guard(model.device_forest->device_id);
  const size_t total_nodes = static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);

  std::vector<int32_t> left_child(total_nodes);
  std::vector<int32_t> right_child(total_nodes);
  std::vector<int32_t> split_feature(total_nodes);
  std::vector<double> threshold(total_nodes);
  std::vector<double> leaf_depth(total_nodes);
  std::vector<uint8_t> missing_go_left(total_nodes);

  CUDASUCCESS_OR_FATAL(cudaMemcpy(left_child.data(), model.device_forest->left_child, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(right_child.data(), model.device_forest->right_child, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(split_feature.data(), model.device_forest->split_feature, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(threshold.data(), model.device_forest->threshold, total_nodes * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(leaf_depth.data(), model.device_forest->leaf_depth, total_nodes * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(missing_go_left.data(), model.device_forest->missing_go_left, total_nodes * sizeof(uint8_t), cudaMemcpyDeviceToHost));

  if (model.split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
    std::vector<int32_t> proj_cols(total_proj);
    std::vector<double> proj_weights(total_proj);
    std::vector<double> proj_impute(total_proj);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_cols.data(), model.device_forest->proj_cols, total_proj * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_weights.data(), model.device_forest->proj_weights, total_proj * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_impute.data(), model.device_forest->proj_impute, total_proj * sizeof(double), cudaMemcpyDeviceToHost));
    model.proj_cols = std::move(proj_cols);
    model.proj_weights = std::move(proj_weights);
    model.proj_impute = std::move(proj_impute);
  }

  model.left_child = std::move(left_child);
  model.right_child = std::move(right_child);
  model.split_feature = std::move(split_feature);
  model.threshold = std::move(threshold);
  model.leaf_depth = std::move(leaf_depth);
  model.missing_go_left = std::move(missing_go_left);
  model.host_synced = true;
}

void ScoreIsolationForestCUDA(const IsolationForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              double* out_scores) {
  if (nrow <= 0) {
    return;
  }
  const CUDADeviceIsolationForest* df = nullptr;
  {
    std::lock_guard<std::mutex> lock(model.sync_mutex);
    EnsureDeviceForestLocked(model);
    df = model.device_forest.get();
  }
  ScopedCUDADevice guard(df->device_id);
  const int32_t ncol = model.num_features;
  const double inv_num_trees = 1.0 / static_cast<double>(model.num_trees);
  const double c_psi = model.avg_path_length_psi;

  // Byte-cap each chunk buffer to <= 16 MiB (<= 32 MiB VRAM + 32 MiB pinned RAM per model even on wide tables).
  const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
  const int64_t row_cap_by_bytes = std::max<int64_t>(
      kIFScoreMinChunkRows, static_cast<int64_t>(kIFScoreMaxChunkBytes / std::max<size_t>(row_bytes, 1u)));
  const int64_t chunk_cap = std::min<int64_t>(nrow, std::min<int64_t>(kIFScoreStreamChunkRows, row_cap_by_bytes));

  // Helper for single-stream chunked scoring (used for single-chunk batches where pipelining
  // cannot overlap, and for concurrent threads that lose the try-lock without triggering cudaFreeHost stalls).
  auto run_single_stream_chunked = [&]() {
    NoThrowCUDAStream s(df->device_id);
    NoThrowDeviceBuffer<float> d_x(static_cast<size_t>(chunk_cap) * static_cast<size_t>(ncol), df->device_id);
    NoThrowDeviceBuffer<double> d_out(static_cast<size_t>(chunk_cap), df->device_id);
    struct StreamDrainGuard {
      cudaStream_t st;
      bool committed = false;
      ~StreamDrainGuard() noexcept {
        if (!committed && st != nullptr) {
          (void)cudaStreamSynchronize(st);
        }
      }
    } guard_s{s.stream, false};
    int64_t off = 0;
    while (off < nrow) {
      const int64_t cur_rows = std::min<int64_t>(chunk_cap, nrow - off);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          d_x.ptr,
          data_row_major + static_cast<size_t>(off) * static_cast<size_t>(ncol),
          static_cast<size_t>(cur_rows) * static_cast<size_t>(ncol) * sizeof(float),
          cudaMemcpyHostToDevice, s.stream));
      const int num_blocks = static_cast<int>((cur_rows + kIFScoreBlock - 1) / kIFScoreBlock);
      IsolationForestScoreKernel<<<num_blocks, kIFScoreBlock, 0, s.stream>>>(
          d_x.ptr, cur_rows, ncol, model.num_trees, model.stride_nodes, model.split_axis,
          model.oblique_num_features, inv_num_trees, c_psi,
          df->packed_nodes, df->proj_cols, df->proj_weights, df->proj_impute, d_out.ptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          out_scores + off, d_out.ptr, static_cast<size_t>(cur_rows) * sizeof(double),
          cudaMemcpyDeviceToHost, s.stream));
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(s.stream));
      off += cur_rows;
    }
    guard_s.committed = true;
  };

  // Use the cached 3-stream pinned double-buffered pipeline only when >= 2 chunks can actually overlap
  // and the cached pipeline mutex is uncontended.
  if (nrow <= chunk_cap) {
    run_single_stream_chunked();
    return;
  }

  std::unique_lock<std::mutex> pipe_lock(df->score_pipeline_mutex, std::try_to_lock);
  if (!pipe_lock.owns_lock()) {
    run_single_stream_chunked();
    return;
  }
  if (!df->cached_pipeline) {
    df->cached_pipeline.reset(new IFScorePipeline());
  }
  IFScorePipeline* pipe = df->cached_pipeline.get();
  pipe->EnsureCapacity(df->device_id, chunk_cap, ncol);
  const bool use_pinned = pipe->use_pinned;

  // Exception safety: if any CUDA call fails mid-pipeline while work is in flight,
  // drain all 3 streams and discard the cached pipeline before releasing pipe_lock.
  struct CachedPipelineRollback {
    const CUDADeviceIsolationForest* owner;
    IFScorePipeline* pipeline;
    bool committed = false;
    ~CachedPipelineRollback() noexcept {
      if (!committed && pipeline != nullptr) {
        pipeline->SyncAllNoThrow();
        owner->cached_pipeline.reset();
      }
    }
  } rollback{df, pipe, false};

  int64_t slot_offset[2] = {0, 0};
  int64_t slot_rows[2] = {0, 0};
  int64_t offset = 0;
  int chunk_idx = 0;
  while (offset < nrow) {
    const int s = chunk_idx & 1;
    if (slot_rows[s] > 0) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(pipe->d2h_done[s]->event));
      if (use_pinned) {
        std::memcpy(out_scores + slot_offset[s], pipe->h_out[s].ptr,
                    static_cast<size_t>(slot_rows[s]) * sizeof(double));
      }
      slot_rows[s] = 0;
    }

    const int64_t cur_rows = std::min<int64_t>(chunk_cap, nrow - offset);
    const size_t x_bytes = static_cast<size_t>(cur_rows) * static_cast<size_t>(ncol) * sizeof(float);
    const float* src_x = data_row_major + static_cast<size_t>(offset) * static_cast<size_t>(ncol);
    if (use_pinned) {
      std::memcpy(pipe->h_x[s].ptr, src_x, x_bytes);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          pipe->d_x[s].ptr, pipe->h_x[s].ptr, x_bytes, cudaMemcpyHostToDevice, pipe->h2d_stream->stream));
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          pipe->d_x[s].ptr, src_x, x_bytes, cudaMemcpyHostToDevice, pipe->h2d_stream->stream));
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(pipe->h2d_done[s]->event, pipe->h2d_stream->stream));

    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(pipe->compute_stream->stream, pipe->h2d_done[s]->event, 0));
    const int num_blocks = static_cast<int>((cur_rows + kIFScoreBlock - 1) / kIFScoreBlock);
    IsolationForestScoreKernel<<<num_blocks, kIFScoreBlock, 0, pipe->compute_stream->stream>>>(
        pipe->d_x[s].ptr,
        cur_rows,
        ncol,
        model.num_trees,
        model.stride_nodes,
        model.split_axis,
        model.oblique_num_features,
        inv_num_trees,
        c_psi,
        df->packed_nodes,
        df->proj_cols,
        df->proj_weights,
        df->proj_impute,
        pipe->d_out[s].ptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaEventRecord(pipe->kernel_done[s]->event, pipe->compute_stream->stream));

    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(pipe->d2h_stream->stream, pipe->kernel_done[s]->event, 0));
    if (use_pinned) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          pipe->h_out[s].ptr, pipe->d_out[s].ptr,
          static_cast<size_t>(cur_rows) * sizeof(double),
          cudaMemcpyDeviceToHost, pipe->d2h_stream->stream));
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          out_scores + offset, pipe->d_out[s].ptr,
          static_cast<size_t>(cur_rows) * sizeof(double),
          cudaMemcpyDeviceToHost, pipe->d2h_stream->stream));
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(pipe->d2h_done[s]->event, pipe->d2h_stream->stream));

    slot_offset[s] = offset;
    slot_rows[s] = cur_rows;
    offset += cur_rows;
    ++chunk_idx;
  }

  for (int s = 0; s < 2; ++s) {
    if (slot_rows[s] > 0) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(pipe->d2h_done[s]->event));
      if (use_pinned) {
        std::memcpy(out_scores + slot_offset[s], pipe->h_out[s].ptr,
                    static_cast<size_t>(slot_rows[s]) * sizeof(double));
      }
    }
  }
  rollback.committed = true;
}

}  // namespace Falcata

#endif  // USE_CUDA
