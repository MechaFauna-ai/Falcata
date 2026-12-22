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

namespace Falcata {

class CUDABufferIBUG {
 public:
  CUDABufferIBUG(int32_t device_id,
                 const std::vector<int32_t>& tree_num_leaves,
                 const std::vector<int64_t>& tree_leaf_offset,
                 const std::vector<int64_t>& leaf_ptr,
                 const std::vector<int32_t>& leaf_rows,
                 const std::vector<float>& leaf_inv_size)
      : device_id_(device_id) {
    CUDASUCCESS_OR_FATAL(cudaSetDevice(device_id_));
    d_tree_num_leaves_.InitFromHostVector(tree_num_leaves);
    d_tree_leaf_offset_.InitFromHostVector(tree_leaf_offset);
    d_leaf_ptr_.InitFromHostVector(leaf_ptr);
    d_leaf_rows_.InitFromHostVector(leaf_rows);
    d_leaf_inv_size_.InitFromHostVector(leaf_inv_size);
  }

  ~CUDABufferIBUG() {
    int prev = 0;
    const bool got = (cudaGetDevice(&prev) == cudaSuccess);
    (void)cudaSetDevice(device_id_);
    d_leaf_inv_size_.Clear();
    d_leaf_rows_.Clear();
    d_leaf_ptr_.Clear();
    d_tree_leaf_offset_.Clear();
    d_tree_num_leaves_.Clear();
    if (got) {
      (void)cudaSetDevice(prev);
    }
  }

  int32_t device_id() const { return device_id_; }
  const int32_t* tree_num_leaves() const { return d_tree_num_leaves_.RawData(); }
  const int64_t* tree_leaf_offset() const { return d_tree_leaf_offset_.RawData(); }
  const int64_t* leaf_ptr() const { return d_leaf_ptr_.RawData(); }
  const int32_t* leaf_rows() const { return d_leaf_rows_.RawData(); }
  const float* leaf_inv_size() const { return d_leaf_inv_size_.RawData(); }

 private:
  int32_t device_id_ = 0;
  CUDAVector<int32_t> d_tree_num_leaves_;
  CUDAVector<int64_t> d_tree_leaf_offset_;
  CUDAVector<int64_t> d_leaf_ptr_;
  CUDAVector<int32_t> d_leaf_rows_;
  CUDAVector<float> d_leaf_inv_size_;
};

void CUDABufferIBUGDeleter::operator()(CUDABufferIBUG* ptr) const {
  delete ptr;
}

IBUGIndex::~IBUGIndex() = default;

namespace {

constexpr int kIBUGThreads = 256;

// Zero-atomic, exact tree-order affinity scatter + exact radix-select top-k extraction kernel.
// One CTA handles one query row q in [0, batch_size).
// Because each training row appears in at most one leaf per tree, cooperating across all 256
// threads on one tree at a time requires ZERO atomics and produces bit-identical sums to CPU
// for both count (uint32_t) and normalized (float) affinity modes!
template <bool kNormalized>
__global__ void IBUGAffinityAndTopKKernel(const int32_t* __restrict__ query_leaves,
                                          const int32_t* __restrict__ tree_num_leaves,
                                          const int64_t* __restrict__ tree_leaf_offset,
                                          const int64_t* __restrict__ leaf_ptr,
                                          const int32_t* __restrict__ leaf_rows,
                                          const float* __restrict__ leaf_inv_size,
                                          uint32_t* __restrict__ score_workspace,
                                          int32_t batch_size,
                                          int32_t num_train,
                                          int32_t num_trees,
                                          int32_t k,
                                          int32_t* __restrict__ out_rows,
                                          float* __restrict__ out_affs) {
  const int32_t q = static_cast<int32_t>(blockIdx.x);
  if (q >= batch_size) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t* scores_u32 = score_workspace + static_cast<size_t>(q) * static_cast<size_t>(num_train);
  float* scores_f32 = reinterpret_cast<float*>(scores_u32);

  // Step 1: zero this query row's affinity workspace.
  for (int32_t i = tid; i < num_train; i += kIBUGThreads) {
    scores_u32[i] = 0u;
  }
  __syncthreads();

  // Step 2: accumulate leaf co-occurrence in exact tree order t = 0 .. num_trees - 1 (zero atomics).
  const int32_t* q_row = query_leaves + static_cast<int64_t>(q) * static_cast<int64_t>(num_trees);
  for (int32_t t = 0; t < num_trees; ++t) {
    const int32_t leaf = q_row[t];
    if (leaf >= 0 && leaf < tree_num_leaves[t]) {
      const int64_t gid = tree_leaf_offset[t] + static_cast<int64_t>(leaf);
      const int64_t start = leaf_ptr[gid];
      const int64_t end = leaf_ptr[gid + 1];
      if constexpr (kNormalized) {
        const float w = leaf_inv_size[gid];
        for (int64_t p = start + tid; p < end; p += kIBUGThreads) {
          scores_f32[leaf_rows[p]] += w;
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
  // For kNormalized, all scores are finite and >= +0.0f so IEEE-754 uint32 bits preserve order!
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
    for (int32_t i = tid; i < num_train; i += kIBUGThreads) {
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

  // Step 4: Deterministic collection in ascending row order using exact block prefix sums
  // so every row with key > tau_key and the first need_eq lowest-index rows with key == tau_key
  // are emitted into out_rows[q*k .. (q+1)*k - 1] with zero tie ambiguity.
  if (tid == 0) {
    s_gt_count = 0;
    s_eq_count = 0;
  }
  __syncthreads();

  int32_t* dst_r = out_rows + static_cast<int64_t>(q) * static_cast<int64_t>(k);
  float* dst_a = out_affs + static_cast<int64_t>(q) * static_cast<int64_t>(k);

  for (int32_t base = 0; base < num_train; base += kIBUGThreads) {
    const int32_t row = base + tid;
    int32_t is_gt = 0;
    int32_t is_eq = 0;
    uint32_t key = 0u;
    if (row < num_train) {
      key = scores_u32[row];
      if (key > tau_key) {
        is_gt = 1;
      } else if (key == tau_key) {
        is_eq = 1;
      }
    }
    s_scan_gt[tid] = is_gt;
    s_scan_eq[tid] = is_eq;
    __syncthreads();

    // Exclusive scan over 256 threads in shared memory (Blelloch / Hillis-Steele).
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
      dst_r[gt_before] = row;
      dst_a[gt_before] = kNormalized ? __uint_as_float(key) : static_cast<float>(key);
    } else if (is_eq && eq_before < need_eq) {
      const int32_t slot = eq_start_slot + eq_before;
      dst_r[slot] = row;
      dst_a[slot] = kNormalized ? __uint_as_float(key) : static_cast<float>(key);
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

void IBUGIndex::ComputeTopKCUDA(const int32_t* query_leaves,
                                int32_t num_query,
                                int32_t k,
                                IBUGAffinityMode affinity_mode,
                                int32_t gpu_device_id,
                                int32_t* out_rows,
                                float* out_affs) const {
  int prev_dev = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&prev_dev));
  int device_count = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&device_count));
  if (gpu_device_id < 0 || gpu_device_id >= device_count) {
    Log::Fatal("IBUGIndex: invalid gpu_device_id=%d (available devices: %d).", gpu_device_id, device_count);
  }
  struct DeviceRestorer {
    int prev;
    ~DeviceRestorer() { (void)cudaSetDevice(prev); }
  } restorer{prev_dev};

  CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_device_id));
  const CUDABufferIBUG* cache_ptr = nullptr;
  std::unique_lock<std::mutex> cache_lock(cuda_cache_mutex_);
  if (cuda_cache_ == nullptr || cuda_cache_->device_id() != gpu_device_id) {
    cuda_cache_.reset(new CUDABufferIBUG(gpu_device_id, tree_num_leaves_, tree_leaf_offset_,
                                         leaf_ptr_, leaf_rows_, leaf_inv_size_));
  }
  cache_ptr = cuda_cache_.get();

  // Cap per-chunk workspace at ~64 MiB (always >= 1 row, <= 256 rows) so large N_tr stays in L2/VRAM.
  constexpr size_t kTargetWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
  const size_t row_bytes = static_cast<size_t>(num_train_) * sizeof(uint32_t);
  int32_t chunk_rows = static_cast<int32_t>(std::max<size_t>(1, kTargetWorkspaceBytes / std::max<size_t>(1, row_bytes)));
  chunk_rows = std::min<int32_t>(chunk_rows, 256);
  chunk_rows = std::min<int32_t>(chunk_rows, num_query);

  CUDAVector<uint32_t> d_workspace(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_train_));
  CUDAVector<int32_t> d_query_leaves(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees_));
  CUDAVector<int32_t> d_out_rows(static_cast<size_t>(chunk_rows) * static_cast<size_t>(k));
  CUDAVector<float> d_out_affs(static_cast<size_t>(chunk_rows) * static_cast<size_t>(k));

  for (int32_t q0 = 0; q0 < num_query; q0 += chunk_rows) {
    const int32_t b = std::min<int32_t>(chunk_rows, num_query - q0);
    CopyFromHostToCUDADevice<int32_t>(
        d_query_leaves.RawData(),
        query_leaves + static_cast<int64_t>(q0) * static_cast<int64_t>(num_trees_),
        static_cast<size_t>(b) * static_cast<size_t>(num_trees_), __FILE__, __LINE__);

    if (affinity_mode == IBUGAffinityMode::kNormalized) {
      IBUGAffinityAndTopKKernel<true><<<b, kIBUGThreads>>>(
          d_query_leaves.RawData(),
          cache_ptr->tree_num_leaves(),
          cache_ptr->tree_leaf_offset(),
          cache_ptr->leaf_ptr(),
          cache_ptr->leaf_rows(),
          cache_ptr->leaf_inv_size(),
          d_workspace.RawData(),
          b, num_train_, num_trees_, k,
          d_out_rows.RawData(), d_out_affs.RawData());
    } else {
      IBUGAffinityAndTopKKernel<false><<<b, kIBUGThreads>>>(
          d_query_leaves.RawData(),
          cache_ptr->tree_num_leaves(),
          cache_ptr->tree_leaf_offset(),
          cache_ptr->leaf_ptr(),
          cache_ptr->leaf_rows(),
          cache_ptr->leaf_inv_size(),
          d_workspace.RawData(),
          b, num_train_, num_trees_, k,
          d_out_rows.RawData(), d_out_affs.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    SynchronizeCUDADevice(__FILE__, __LINE__);

    CopyFromCUDADeviceToHost<int32_t>(
        out_rows + static_cast<int64_t>(q0) * static_cast<int64_t>(k),
        d_out_rows.RawData(),
        static_cast<size_t>(b) * static_cast<size_t>(k), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(
        out_affs + static_cast<int64_t>(q0) * static_cast<int64_t>(k),
        d_out_affs.RawData(),
        static_cast<size_t>(b) * static_cast<size_t>(k), __FILE__, __LINE__);
  }

  // Sort each query row's exact k extracted neighbors by (affinity DESC, row_idx ASC) so
  // prefixes [0..kc) match exact top-kc for calibration and match CPU ordering identically.
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_query >= 32)
  for (int32_t q = 0; q < num_query; ++q) {
    int32_t* dst_r = out_rows + static_cast<int64_t>(q) * static_cast<int64_t>(k);
    float* dst_a = out_affs + static_cast<int64_t>(q) * static_cast<int64_t>(k);
    std::vector<std::pair<float, int32_t>> buf(static_cast<size_t>(k));
    for (int32_t j = 0; j < k; ++j) {
      buf[static_cast<size_t>(j)] = {dst_a[j], dst_r[j]};
    }
    std::sort(buf.begin(), buf.end(),
              [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
              });
    for (int32_t j = 0; j < k; ++j) {
      dst_a[j] = buf[static_cast<size_t>(j)].first;
      dst_r[j] = buf[static_cast<size_t>(j)].second;
    }
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
