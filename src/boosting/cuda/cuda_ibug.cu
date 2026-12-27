/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../ibug.hpp"
#include "../predict_device_router.hpp"

namespace Falcata {

namespace {

// Non-throwing RAII wrapper for raw CUDA device arrays (safe inside noexcept destructors).
template <typename T>
class NoThrowDeviceArray {
 public:
  NoThrowDeviceArray() = default;
  ~NoThrowDeviceArray() noexcept { ClearNoThrow(); }

  NoThrowDeviceArray(const NoThrowDeviceArray&) = delete;
  NoThrowDeviceArray& operator=(const NoThrowDeviceArray&) = delete;

  void Allocate(size_t count) {
    ClearNoThrow();
    if (count == 0) return;
    T* p = nullptr;
    CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    ptr_ = p;
    size_ = count;
  }

  void InitFromHost(const std::vector<T>& host) {
    Allocate(host.size());
    if (!host.empty()) {
      CUDASUCCESS_OR_FATAL(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  void ClearNoThrow() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
      ptr_ = nullptr;
      size_ = 0;
    }
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t size() const { return size_; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
};

constexpr int kIBUGThreads = 256;

__device__ __forceinline__ int64_t DeviceLookupLeaf(const int64_t* __restrict__ tree_leaf_offset,
                                                    const int32_t* __restrict__ tree_leaf_ids,
                                                    const uint8_t* __restrict__ tree_is_dense,
                                                    int32_t t,
                                                    int32_t leaf) {
  if (leaf < 0) {
    return -1;
  }
  const int64_t off = tree_leaf_offset[t];
  const int64_t end_off = tree_leaf_offset[t + 1];
  const int64_t n_leaves = end_off - off;
  if (tree_is_dense[t] != 0u) {
    return (static_cast<int64_t>(leaf) < n_leaves) ? (off + static_cast<int64_t>(leaf)) : -1;
  }
  // Binary search on sorted occupied leaf IDs for sparse trees.
  int64_t lo = 0;
  int64_t hi = n_leaves;
  while (lo < hi) {
    const int64_t mid = lo + ((hi - lo) >> 1);
    if (tree_leaf_ids[off + mid] < leaf) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < n_leaves && tree_leaf_ids[off + lo] == leaf) {
    return off + lo;
  }
  return -1;
}

// Zero-atomic, exact tree-order affinity scatter + exact 8-bit radix-select top-k extraction kernel.
// One CTA handles one query row q in [0, batch_size).
// Keeps score_workspace strictly as uint32_t* (using __uint_as_float/__float_as_uint in normalized
// mode to avoid type-punning) and uses int64_t strided loop counters to prevent INT32_MAX overflow.
template <bool kNormalized>
__global__ void IBUGAffinityAndTopKKernel(const int32_t* __restrict__ query_leaves,
                                          const int64_t* __restrict__ tree_leaf_offset,
                                          const int32_t* __restrict__ tree_leaf_ids,
                                          const uint8_t* __restrict__ tree_is_dense,
                                          const int64_t* __restrict__ leaf_ptr,
                                          const int32_t* __restrict__ leaf_rows,
                                          const float* __restrict__ leaf_inv_size,
                                          uint32_t* __restrict__ score_workspace,
                                          int32_t batch_size,
                                          int32_t num_train,
                                          int32_t num_trees,
                                          int32_t k,
                                          int32_t* __restrict__ out_rows,
                                          uint32_t* __restrict__ out_keys) {
  const int32_t q = static_cast<int32_t>(blockIdx.x);
  if (q >= batch_size) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t n_tr64 = static_cast<int64_t>(num_train);
  uint32_t* scores_u32 = score_workspace + static_cast<size_t>(q) * static_cast<size_t>(num_train);

  // Step 1: zero this query row's affinity workspace.
  for (int64_t i = tid; i < n_tr64; i += kIBUGThreads) {
    scores_u32[i] = 0u;
  }
  __syncthreads();

  // Step 2: accumulate leaf co-occurrence in exact tree order t = 0 .. num_trees - 1 (zero atomics).
  const int32_t* q_row = query_leaves + static_cast<int64_t>(q) * static_cast<int64_t>(num_trees);
  for (int32_t t = 0; t < num_trees; ++t) {
    const int64_t gid = DeviceLookupLeaf(tree_leaf_offset, tree_leaf_ids, tree_is_dense, t, q_row[t]);
    if (gid >= 0) {
      const int64_t start = leaf_ptr[gid];
      const int64_t end = leaf_ptr[gid + 1];
      if constexpr (kNormalized) {
        const float w = leaf_inv_size[gid];
        for (int64_t p = start + tid; p < end; p += kIBUGThreads) {
          const int32_t r = leaf_rows[p];
          const float updated = __uint_as_float(scores_u32[r]) + w;
          scores_u32[r] = __float_as_uint(updated);
        }
      } else {
        for (int64_t p = start + tid; p < end; p += kIBUGThreads) {
          scores_u32[leaf_rows[p]] += 1u;
        }
      }
    }
    __syncthreads();
  }

  // Step 3: Exact top-down 8-bit radix-select over uint32_t order-preserving keys.
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ int32_t s_remaining;
  __shared__ int32_t s_gt_count;
  __shared__ int32_t s_eq_count;
  __shared__ int32_t s_scan_gt[kIBUGThreads];
  __shared__ int32_t s_scan_eq[kIBUGThreads];

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = k;
  }
  __syncthreads();

  const int start_shift = kNormalized ? 24 : (num_trees < 256 ? 0 : (num_trees < 65536 ? 8 : 24));
  for (int shift = start_shift; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    const uint32_t pref = s_prefix;
    const uint32_t msk = s_mask;
    for (int64_t i = tid; i < n_tr64; i += kIBUGThreads) {
      const uint32_t key = scores_u32[i];
      if ((key & msk) == pref) {
        atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      int32_t acc = 0;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const int32_t cnt = static_cast<int32_t>(s_hist[b]);
        if (acc + cnt >= s_remaining) {
          chosen = static_cast<uint32_t>(b);
          s_remaining -= acc;
          break;
        }
        acc += cnt;
      }
      s_prefix = pref | (chosen << shift);
      s_mask = msk | (255u << shift);
    }
    __syncthreads();
  }

  const uint32_t tau_key = s_prefix;
  const int32_t need_eq = s_remaining;

  // Step 4: Deterministic collection in ascending row order using exact block prefix sums.
  if (tid == 0) {
    s_gt_count = 0;
    s_eq_count = 0;
  }
  __syncthreads();

  int32_t* dst_r = out_rows + static_cast<int64_t>(q) * static_cast<int64_t>(k);
  uint32_t* dst_k = out_keys + static_cast<int64_t>(q) * static_cast<int64_t>(k);

  for (int64_t base = 0; base < n_tr64; base += kIBUGThreads) {
    const int64_t row64 = base + tid;
    int32_t is_gt = 0;
    int32_t is_eq = 0;
    uint32_t key = 0u;
    if (row64 < n_tr64) {
      key = scores_u32[row64];
      if (key > tau_key) {
        is_gt = 1;
      } else if (key == tau_key) {
        is_eq = 1;
      }
    }
    s_scan_gt[tid] = is_gt;
    s_scan_eq[tid] = is_eq;
    __syncthreads();

    for (int offset = 1; offset < kIBUGThreads; offset <<= 1) {
      const int32_t v_gt = (tid >= offset) ? s_scan_gt[tid - offset] : 0;
      const int32_t v_eq = (tid >= offset) ? s_scan_eq[tid - offset] : 0;
      __syncthreads();
      s_scan_gt[tid] += v_gt;
      s_scan_eq[tid] += v_eq;
      __syncthreads();
    }
    const int32_t gt_before = s_gt_count + s_scan_gt[tid] - is_gt;
    const int32_t eq_before = s_eq_count + s_scan_eq[tid] - is_eq;
    const int32_t eq_start_slot = k - need_eq;
    if (is_gt && gt_before < eq_start_slot) {
      dst_r[gt_before] = static_cast<int32_t>(row64);
      dst_k[gt_before] = key;
    } else if (is_eq && eq_before < need_eq) {
      const int32_t slot = eq_start_slot + eq_before;
      dst_r[slot] = static_cast<int32_t>(row64);
      dst_k[slot] = key;
    }
    __syncthreads();
    if (tid == kIBUGThreads - 1) {
      s_gt_count += s_scan_gt[tid];
      s_eq_count += s_scan_eq[tid];
    }
    __syncthreads();
  }
}

}  // namespace

class CUDABufferIBUG {
 public:
  CUDABufferIBUG(int32_t device_id,
                 const std::vector<int64_t>& tree_leaf_offset,
                 const std::vector<int32_t>& tree_leaf_ids,
                 const std::vector<uint8_t>& tree_is_dense,
                 const std::vector<int64_t>& leaf_ptr,
                 const std::vector<int32_t>& leaf_rows,
                 const std::vector<float>& leaf_inv_size)
      : device_id_(device_id) {
    CUDASUCCESS_OR_FATAL(cudaSetDevice(device_id_));
    d_tree_leaf_offset_.InitFromHost(tree_leaf_offset);
    d_tree_leaf_ids_.InitFromHost(tree_leaf_ids);
    d_tree_is_dense_.InitFromHost(tree_is_dense);
    d_leaf_ptr_.InitFromHost(leaf_ptr);
    d_leaf_rows_.InitFromHost(leaf_rows);
    d_leaf_inv_size_.InitFromHost(leaf_inv_size);
  }

  ~CUDABufferIBUG() noexcept {
    int prev = 0;
    const bool got = (cudaGetDevice(&prev) == cudaSuccess);
    if (cudaSetDevice(device_id_) == cudaSuccess) {
      d_leaf_inv_size_.ClearNoThrow();
      d_leaf_rows_.ClearNoThrow();
      d_leaf_ptr_.ClearNoThrow();
      d_tree_is_dense_.ClearNoThrow();
      d_tree_leaf_ids_.ClearNoThrow();
      d_tree_leaf_offset_.ClearNoThrow();
    }
    if (got) {
      (void)cudaSetDevice(prev);
    }
  }

  int32_t device_id() const { return device_id_; }
  const int64_t* tree_leaf_offset() const { return d_tree_leaf_offset_.data(); }
  const int32_t* tree_leaf_ids() const { return d_tree_leaf_ids_.data(); }
  const uint8_t* tree_is_dense() const { return d_tree_is_dense_.data(); }
  const int64_t* leaf_ptr() const { return d_leaf_ptr_.data(); }
  const int32_t* leaf_rows() const { return d_leaf_rows_.data(); }
  const float* leaf_inv_size() const { return d_leaf_inv_size_.data(); }

 private:
  int32_t device_id_ = 0;
  NoThrowDeviceArray<int64_t> d_tree_leaf_offset_;
  NoThrowDeviceArray<int32_t> d_tree_leaf_ids_;
  NoThrowDeviceArray<uint8_t> d_tree_is_dense_;
  NoThrowDeviceArray<int64_t> d_leaf_ptr_;
  NoThrowDeviceArray<int32_t> d_leaf_rows_;
  NoThrowDeviceArray<float> d_leaf_inv_size_;
};

void IBUGIndex::ComputeTopKCUDA(const int32_t* query_leaves,
                                int32_t num_query,
                                int32_t k,
                                IBUGAffinityMode affinity_mode,
                                int32_t gpu_device_id,
                                int32_t* out_rows,
                                uint32_t* out_keys) const {
  int prev_dev = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&prev_dev));
  int device_count = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&device_count));
  if (gpu_device_id < 0 || gpu_device_id >= device_count) {
    Log::Fatal("IBUGIndex: invalid gpu_device_id=%d (available devices: %d).", gpu_device_id, device_count);
  }
  struct DeviceRestorer {
    int prev;
    ~DeviceRestorer() noexcept { (void)cudaSetDevice(prev); }
  } restorer{prev_dev};

  CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_device_id));
  CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(gpu_device_id);

  // Acquire ref-counted immutable cache snapshot under mutex, then release immediately
  // so concurrent queries on the same IBUGIndex do not serialize on kernel execution or host sort.
  std::shared_ptr<const CUDABufferIBUG> cache_ref;
  {
    std::lock_guard<std::mutex> lock(cuda_cache_mutex_);
    if (cuda_cache_ == nullptr || cuda_cache_->device_id() != gpu_device_id) {
      // Release old device buffer BEFORE allocating the new one to avoid doubling peak VRAM.
      cuda_cache_.reset();
      cuda_cache_ = std::make_shared<CUDABufferIBUG>(
          gpu_device_id, tree_leaf_offset_, tree_leaf_ids_, tree_is_dense_,
          leaf_ptr_, leaf_rows_, leaf_inv_size_);
    }
    cache_ref = cuda_cache_;
  }

  // Size workspace dynamically from free VRAM (up to min(128 MiB, 25% free VRAM)), capped at 512 blocks.
  size_t free_mem = 0;
  size_t total_mem = 0;
  size_t target_bytes = 64ULL * 1024ULL * 1024ULL;
  if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem > 0) {
    target_bytes = std::min<size_t>(128ULL * 1024ULL * 1024ULL, free_mem / 4);
    target_bytes = std::max<size_t>(target_bytes, 16ULL * 1024ULL * 1024ULL);
  }
  const size_t row_bytes = static_cast<size_t>(num_train_) * sizeof(uint32_t);
  int32_t chunk_rows =
      static_cast<int32_t>(std::max<size_t>(1, target_bytes / std::max<size_t>(1, row_bytes)));
  chunk_rows = std::min<int32_t>(chunk_rows, 512);
  chunk_rows = std::min<int32_t>(chunk_rows, num_query);

  NoThrowDeviceArray<uint32_t> d_workspace;
  NoThrowDeviceArray<int32_t> d_query_leaves;
  NoThrowDeviceArray<int32_t> d_out_rows;
  NoThrowDeviceArray<uint32_t> d_out_keys;
  d_workspace.Allocate(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_train_));
  d_query_leaves.Allocate(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees_));
  d_out_rows.Allocate(static_cast<size_t>(chunk_rows) * static_cast<size_t>(k));
  d_out_keys.Allocate(static_cast<size_t>(chunk_rows) * static_cast<size_t>(k));

  for (int64_t q0 = 0; q0 < static_cast<int64_t>(num_query); q0 += chunk_rows) {
    const int32_t b = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(num_query) - q0));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(
        d_query_leaves.data(),
        query_leaves + q0 * static_cast<int64_t>(num_trees_),
        static_cast<size_t>(b) * static_cast<size_t>(num_trees_) * sizeof(int32_t),
        cudaMemcpyHostToDevice));

    if (affinity_mode == IBUGAffinityMode::kNormalized) {
      IBUGAffinityAndTopKKernel<true><<<b, kIBUGThreads>>>(
          d_query_leaves.data(),
          cache_ref->tree_leaf_offset(),
          cache_ref->tree_leaf_ids(),
          cache_ref->tree_is_dense(),
          cache_ref->leaf_ptr(),
          cache_ref->leaf_rows(),
          cache_ref->leaf_inv_size(),
          d_workspace.data(),
          b, num_train_, num_trees_, k,
          d_out_rows.data(), d_out_keys.data());
    } else {
      IBUGAffinityAndTopKKernel<false><<<b, kIBUGThreads>>>(
          d_query_leaves.data(),
          cache_ref->tree_leaf_offset(),
          cache_ref->tree_leaf_ids(),
          cache_ref->tree_is_dense(),
          cache_ref->leaf_ptr(),
          cache_ref->leaf_rows(),
          cache_ref->leaf_inv_size(),
          d_workspace.data(),
          b, num_train_, num_trees_, k,
          d_out_rows.data(), d_out_keys.data());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());

    CUDASUCCESS_OR_FATAL(cudaMemcpy(
        out_rows + q0 * static_cast<int64_t>(k),
        d_out_rows.data(),
        static_cast<size_t>(b) * static_cast<size_t>(k) * sizeof(int32_t),
        cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(
        out_keys + q0 * static_cast<int64_t>(k),
        d_out_keys.data(),
        static_cast<size_t>(b) * static_cast<size_t>(k) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
  }

  // Sort each query row's exact k extracted neighbors by (key DESC, row_idx ASC) using
  // per-thread reusable scratch and exception-safe OpenMP guards.
  const int n_threads = std::min(OMP_NUM_THREADS(), std::max(1, num_query));
  (void)n_threads;
  OMP_INIT_EX();
  #pragma omp parallel num_threads(n_threads) if (num_query >= 32)
  {
    OMP_LOOP_EX_BEGIN();
    std::vector<std::pair<uint32_t, int32_t>> buf(static_cast<size_t>(k));
    #pragma omp for schedule(static)
    for (int32_t q = 0; q < num_query; ++q) {
      int32_t* dst_r = out_rows + static_cast<int64_t>(q) * static_cast<int64_t>(k);
      uint32_t* dst_k = out_keys + static_cast<int64_t>(q) * static_cast<int64_t>(k);
      for (int32_t j = 0; j < k; ++j) {
        buf[static_cast<size_t>(j)] = {dst_k[j], dst_r[j]};
      }
      std::sort(buf.begin(), buf.end(),
                [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
                });
      for (int32_t j = 0; j < k; ++j) {
        dst_k[j] = buf[static_cast<size_t>(j)].first;
        dst_r[j] = buf[static_cast<size_t>(j)].second;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace Falcata

#endif  // USE_CUDA
