/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/catset_forest.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "../catset_internal.hpp"

namespace Falcata {

namespace {

using namespace CatSetInternal;  // NOLINT(build/namespaces)
using CudaU64 = unsigned long long;  // NOLINT(runtime/int)

constexpr int kCsBlockSize = 256;
constexpr int kCsNumHistStride = 257;  // up to 256 bins + 1 NaN sentinel bin
constexpr int kCsSharedRankMaxK = 256;

__device__ __forceinline__ void CsAtomicAddI64(int64_t* addr, int64_t val) {
  atomicAdd(reinterpret_cast<CudaU64*>(addr), static_cast<CudaU64>(val));
}

// Batched numerical 256-bin + NaN-bin histogram across all active numerical columns.
// Uses a grid-stride feature loop so datasets with > 65535 numerical columns work cleanly.
__global__ void CatSetNumHistKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int64_t nrow,
    const int32_t n_act_num,
    const uint8_t* __restrict__ num_bins_col_major,
    const int32_t* __restrict__ active_num,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_qg,
    int64_t* __restrict__ out_qh,
    int64_t* __restrict__ out_cnt) {
  __shared__ int64_t s_qg[kCsNumHistStride];
  __shared__ int64_t s_qh[kCsNumHistStride];
  __shared__ int64_t s_cnt[kCsNumHistStride];

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int f_slot = static_cast<int>(blockIdx.y); f_slot < n_act_num; f_slot += static_cast<int>(gridDim.y)) {
    const int32_t f = active_num[f_slot];
    const uint8_t* col_bins = num_bins_col_major + static_cast<size_t>(f) * static_cast<size_t>(nrow);

    for (int b = static_cast<int>(threadIdx.x); b < kCsNumHistStride; b += kCsBlockSize) {
      s_qg[b] = 0;
      s_qh[b] = 0;
      s_cnt[b] = 0;
    }
    __syncthreads();

    for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
         i < count;
         i += stride) {
      const int32_t r = __ldg(node_rows + i);
      const uint8_t b = __ldg(col_bins + r);
      CsAtomicAddI64(&s_qg[b], __ldg(qg + r));
      CsAtomicAddI64(&s_qh[b], __ldg(qh + r));
      CsAtomicAddI64(&s_cnt[b], static_cast<int64_t>(__ldg(row_mult + r)));
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(f_slot) * static_cast<size_t>(kCsNumHistStride);
    for (int b = static_cast<int>(threadIdx.x); b < kCsNumHistStride; b += kCsBlockSize) {
      if (s_cnt[b] != 0) {
        CsAtomicAddI64(out_qg + base + b, s_qg[b]);
        CsAtomicAddI64(out_qh + base + b, s_qh[b]);
        CsAtomicAddI64(out_cnt + base + b, s_cnt[b]);
      }
    }
    __syncthreads();
  }
}

// Accumulate per-token (qg, qh, cnt) statistics for one categorical-set feature over node rows.
// When vocab_size <= 256, accumulates in shared memory first to eliminate global atomic contention.
template <bool USE_SHARED>
__global__ void CatSetTokenStatsKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int32_t vocab_size,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_tok) {
  __shared__ int64_t s_tok[USE_SHARED ? (3 * kCsSharedRankMaxK) : 1];
  if (USE_SHARED) {
    const int tot = 3 * vocab_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      s_tok[idx] = 0;
    }
    __syncthreads();
  }

  int64_t* tok_qg = USE_SHARED ? s_tok : out_tok;
  int64_t* tok_qh = tok_qg + vocab_size;
  int64_t* tok_cnt = tok_qh + vocab_size;

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
       i < count;
       i += stride) {
    const int32_t r = __ldg(node_rows + i);
    const int64_t beg = __ldg(offsets + r);
    const int64_t end = __ldg(offsets + r + 1);
    if (beg >= end) continue;
    const int64_t g_r = __ldg(qg + r);
    const int64_t h_r = __ldg(qh + r);
    const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
    for (int64_t p = beg; p < end; ++p) {
      const int32_t v = __ldg(tokens + p);
      CsAtomicAddI64(tok_qg + v, g_r);
      CsAtomicAddI64(tok_qh + v, h_r);
      CsAtomicAddI64(tok_cnt + v, c_r);
    }
  }

  if (USE_SHARED) {
    __syncthreads();
    const int tot = 3 * vocab_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      if (s_tok[idx] != 0) {
        CsAtomicAddI64(out_tok + idx, s_tok[idx]);
      }
    }
  }
}

// Single-pass min-rank (desc) & max-rank (asc) 1D histogram reduction for arXiv:2009.09991.
// Layout of out_hist (length 6 * K):
//   [0..K-1]=desc_qg, [K..2K-1]=desc_qh, [2K..3K-1]=desc_cnt,
//   [3K..4K-1]=asc_qg, [4K..5K-1]=asc_qh, [5K..6K-1]=asc_cnt.
template <bool USE_SHARED>
__global__ void CatSetMinMaxRankHistKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ rank_desc,
    const int32_t K,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_hist) {
  __shared__ int64_t s_hist[USE_SHARED ? (6 * kCsSharedRankMaxK) : 1];
  if (USE_SHARED) {
    const int tot = 6 * K;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      s_hist[idx] = 0;
    }
    __syncthreads();
  }

  int64_t* h_dqg = USE_SHARED ? s_hist : out_hist;
  int64_t* h_dqh = h_dqg + K;
  int64_t* h_dcnt = h_dqh + K;
  int64_t* h_aqg = h_dcnt + K;
  int64_t* h_aqh = h_aqg + K;
  int64_t* h_acnt = h_aqh + K;

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
       i < count;
       i += stride) {
    const int32_t r = __ldg(node_rows + i);
    const int64_t beg = __ldg(offsets + r);
    const int64_t end = __ldg(offsets + r + 1);
    if (beg >= end) continue;
    int32_t r_min = K;
    int32_t r_max = -1;
    for (int64_t p = beg; p < end; ++p) {
      const int32_t rk = __ldg(rank_desc + __ldg(tokens + p));
      if (rk < K) {
        if (rk < r_min) r_min = rk;
        if (rk > r_max) r_max = rk;
      }
    }
    if (r_min < K) {
      const int64_t g_r = __ldg(qg + r);
      const int64_t h_r = __ldg(qh + r);
      const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
      CsAtomicAddI64(h_dqg + r_min, g_r);
      CsAtomicAddI64(h_dqh + r_min, h_r);
      CsAtomicAddI64(h_dcnt + r_min, c_r);
      const int32_t r_asc = (K - 1) - r_max;
      CsAtomicAddI64(h_aqg + r_asc, g_r);
      CsAtomicAddI64(h_aqh + r_asc, h_r);
      CsAtomicAddI64(h_acnt + r_asc, c_r);
    }
  }

  if (USE_SHARED) {
    __syncthreads();
    const int tot = 6 * K;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      if (s_hist[idx] != 0) {
        CsAtomicAddI64(out_hist + idx, s_hist[idx]);
      }
    }
  }
}

// Evaluate winning split mask on node rows and compute deterministic child stats + block counts.
template <bool IS_CATSET>
__global__ void CatSetPartitionEvalKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const uint8_t* __restrict__ num_col_bins,
    const int32_t num_nbins,
    const int32_t num_bin_thr,
    const uint8_t default_left,
    const int64_t* __restrict__ set_offsets,
    const int32_t* __restrict__ set_tokens,
    const uint64_t* __restrict__ mask_words,
    const int32_t mask_word_count,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    uint8_t* __restrict__ go_left,
    int32_t* __restrict__ block_lcnt,
    int32_t* __restrict__ block_rcnt,
    int64_t* __restrict__ child_stats) {
  __shared__ int32_t s_lu[kCsBlockSize];
  __shared__ int32_t s_ru[kCsBlockSize];
  __shared__ int64_t s_lqg[kCsBlockSize];
  __shared__ int64_t s_lqh[kCsBlockSize];
  __shared__ int64_t s_lcnt[kCsBlockSize];
  __shared__ int64_t s_rqg[kCsBlockSize];
  __shared__ int64_t s_rqh[kCsBlockSize];
  __shared__ int64_t s_rcnt[kCsBlockSize];

  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
  int32_t lu = 0, ru = 0;
  int64_t lqg = 0, lqh = 0, lc = 0, rqg = 0, rqh = 0, rc = 0;
  if (i < count) {
    const int32_t r = __ldg(node_rows + i);
    bool is_left = true;
    if (IS_CATSET) {
      const int64_t beg = __ldg(set_offsets + r);
      const int64_t end = __ldg(set_offsets + r + 1);
      const int64_t max_tok = static_cast<int64_t>(mask_word_count) * 64LL;
      bool intersects = false;
      for (int64_t p = beg; p < end; ++p) {
        const int32_t tok = __ldg(set_tokens + p);
        if (tok >= 0 && static_cast<int64_t>(tok) < max_tok) {
          if (((__ldg(mask_words + (tok >> 6)) >> (tok & 63)) & 1ULL) != 0ULL) {
            intersects = true;
            break;
          }
        }
      }
      is_left = !intersects;
    } else {
      const uint8_t b = __ldg(num_col_bins + r);
      is_left = (b == static_cast<uint8_t>(num_nbins))
                    ? (default_left != 0u)
                    : (static_cast<int32_t>(b) <= num_bin_thr);
    }
    go_left[i] = is_left ? 1u : 0u;
    const int64_t g_r = __ldg(qg + r);
    const int64_t h_r = __ldg(qh + r);
    const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
    if (is_left) {
      lu = 1;
      lqg = g_r;
      lqh = h_r;
      lc = c_r;
    } else {
      ru = 1;
      rqg = g_r;
      rqh = h_r;
      rc = c_r;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_lu[tid] = lu;
  s_ru[tid] = ru;
  s_lqg[tid] = lqg;
  s_lqh[tid] = lqh;
  s_lcnt[tid] = lc;
  s_rqg[tid] = rqg;
  s_rqh[tid] = rqh;
  s_rcnt[tid] = rc;
  __syncthreads();

  for (int off = kCsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_lu[tid] += s_lu[tid + off];
      s_ru[tid] += s_ru[tid + off];
      s_lqg[tid] += s_lqg[tid + off];
      s_lqh[tid] += s_lqh[tid + off];
      s_lcnt[tid] += s_lcnt[tid + off];
      s_rqg[tid] += s_rqg[tid + off];
      s_rqh[tid] += s_rqh[tid + off];
      s_rcnt[tid] += s_rcnt[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_lcnt[blockIdx.x] = s_lu[0];
    block_rcnt[blockIdx.x] = s_ru[0];
    CsAtomicAddI64(child_stats + 0, s_lqg[0]);
    CsAtomicAddI64(child_stats + 1, s_lqh[0]);
    CsAtomicAddI64(child_stats + 2, s_lcnt[0]);
    CsAtomicAddI64(child_stats + 3, s_rqg[0]);
    CsAtomicAddI64(child_stats + 4, s_rqh[0]);
    CsAtomicAddI64(child_stats + 5, s_rcnt[0]);
  }
}

__global__ void CatSetScatterKernel(
    const int32_t* __restrict__ in_rows,
    const int32_t count,
    const uint8_t* __restrict__ go_left,
    const int32_t* __restrict__ block_loff,
    const int32_t* __restrict__ block_roff,
    const int32_t total_left,
    int32_t* __restrict__ out_rows) {
  __shared__ int32_t s_ls[kCsBlockSize];
  __shared__ int32_t s_rs[kCsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + tid;
  const bool valid = (i < count);
  const bool is_left = valid && (go_left[i] != 0u);
  s_ls[tid] = is_left ? 1 : 0;
  s_rs[tid] = (valid && !is_left) ? 1 : 0;
  __syncthreads();
  for (int off = 1; off < kCsBlockSize; off <<= 1) {
    const int32_t lv = (tid >= off) ? s_ls[tid - off] : 0;
    const int32_t rv = (tid >= off) ? s_rs[tid - off] : 0;
    __syncthreads();
    s_ls[tid] += lv;
    s_rs[tid] += rv;
    __syncthreads();
  }
  if (valid) {
    const int32_t r = in_rows[i];
    if (is_left) {
      out_rows[block_loff[blockIdx.x] + s_ls[tid] - 1] = r;
    } else {
      out_rows[total_left + block_roff[blockIdx.x] + s_rs[tid] - 1] = r;
    }
  }
}

__global__ void CatSetCopySliceKernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    const int32_t count) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
  if (i < count) dst[i] = src[i];
}

// Device mirror of CatSetNode for flat GPU inference across an entire forest.
struct DeviceCatSetNode {
  int32_t left_child;
  int32_t right_child;
  int32_t feature_idx;
  int32_t mask_word_offset;
  int32_t mask_word_count;
  uint8_t split_type;
  uint8_t default_left;
  uint16_t pad;
  double threshold;
  double value;
};

struct DeviceSetColPtr {
  const int64_t* offsets;
  const int32_t* tokens;
};

__device__ __forceinline__ double DeviceTraverseTree(
    const DeviceCatSetNode* __restrict__ nodes,
    const int32_t num_nodes,
    const uint64_t* __restrict__ mask_words,
    const float* __restrict__ num_row,
    const int32_t num_num,
    const DeviceSetColPtr* __restrict__ set_cols,
    const int64_t row_idx) {
  int32_t cur = 0;
  while (cur >= 0 && cur < num_nodes) {
    const DeviceCatSetNode node = nodes[cur];
    if (node.split_type == 0u || node.left_child < 0) {
      return node.value;
    }
    bool go_left = true;
    if (node.split_type == 1u) {
      const float v = (node.feature_idx >= 0 && node.feature_idx < num_num)
                          ? __ldg(num_row + node.feature_idx)
                          : nanf("");
      if (isnan(v)) {
        go_left = (node.default_left != 0u);
      } else {
        go_left = (static_cast<double>(v) <= node.threshold);
      }
    } else {
      const DeviceSetColPtr col = set_cols[node.feature_idx];
      const int64_t beg = __ldg(col.offsets + row_idx);
      const int64_t end = __ldg(col.offsets + row_idx + 1);
      const uint64_t* words = mask_words + node.mask_word_offset;
      const int64_t max_tok = static_cast<int64_t>(node.mask_word_count) * 64LL;
      bool intersects = false;
      for (int64_t p = beg; p < end; ++p) {
        const int32_t tok = __ldg(col.tokens + p);
        if (tok >= 0 && static_cast<int64_t>(tok) < max_tok) {
          if (((__ldg(words + (tok >> 6)) >> (tok & 63)) & 1ULL) != 0ULL) {
            intersects = true;
            break;
          }
        }
      }
      go_left = !intersects;
    }
    cur = go_left ? node.left_child : node.right_child;
  }
  return 0.0;
}

__global__ void CatSetPredictForestKernel(
    const int64_t nrow,
    const int32_t num_num,
    const int32_t n_out,
    const int32_t num_trees,
    const float* __restrict__ num_data,
    const DeviceSetColPtr* __restrict__ set_cols,
    const double* __restrict__ base_scores,
    const DeviceCatSetNode* __restrict__ all_nodes,
    const uint64_t* __restrict__ all_masks,
    const int32_t* __restrict__ tree_node_off,
    const int32_t* __restrict__ tree_node_cnt,
    const int32_t* __restrict__ tree_mask_off,
    const int32_t* __restrict__ tree_class_idx,
    double* __restrict__ out_preds) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kCsBlockSize + static_cast<int64_t>(threadIdx.x);
  if (row >= nrow) return;
  double* dst = out_preds + static_cast<size_t>(row) * static_cast<size_t>(n_out);
  for (int32_t k = 0; k < n_out; ++k) dst[k] = base_scores[k];
  const float* num_row = (num_num > 0)
                             ? (num_data + static_cast<size_t>(row) * static_cast<size_t>(num_num))
                             : nullptr;
  for (int32_t t = 0; t < num_trees; ++t) {
    const double val = DeviceTraverseTree(
        all_nodes + tree_node_off[t], tree_node_cnt[t], all_masks + tree_mask_off[t],
        num_row, num_num, set_cols, row);
    dst[tree_class_idx[t]] += val;
  }
}

__global__ void CatSetAddSingleTreePredKernel(
    const int64_t nrow,
    const int32_t num_num,
    const int32_t n_out,
    const int32_t cls,
    const float* __restrict__ num_data,
    const DeviceSetColPtr* __restrict__ set_cols,
    const DeviceCatSetNode* __restrict__ tree_nodes,
    const int32_t num_nodes,
    const uint64_t* __restrict__ tree_masks,
    double* __restrict__ raw_preds) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kCsBlockSize + static_cast<int64_t>(threadIdx.x);
  if (row >= nrow) return;
  const float* num_row = (num_num > 0)
                             ? (num_data + static_cast<size_t>(row) * static_cast<size_t>(num_num))
                             : nullptr;
  const double delta = DeviceTraverseTree(tree_nodes, num_nodes, tree_masks, num_row, num_num, set_cols, row);
  raw_preds[static_cast<size_t>(row) * static_cast<size_t>(n_out) + static_cast<size_t>(cls)] += delta;
}

inline DeviceCatSetNode ToDeviceNode(const CatSetNode& node) {
  DeviceCatSetNode dn{};
  dn.left_child = node.left_child;
  dn.right_child = node.right_child;
  dn.feature_idx = node.feature_idx;
  dn.mask_word_offset = node.mask_word_offset;
  dn.mask_word_count = node.mask_word_count;
  dn.split_type = node.split_type;
  dn.default_left = node.default_left;
  dn.pad = 0;
  dn.threshold = node.threshold;
  dn.value = node.value;
  return dn;
}

}  // namespace

void FitCatSetForestCUDA(const float* num_data_row_major,
                         int64_t nrow,
                         int32_t num_num,
                         const std::vector<std::vector<int64_t>>& dedup_offsets,
                         const std::vector<std::vector<int32_t>>& dedup_tokens,
                         const std::vector<int32_t>& vocab_sizes,
                         const std::vector<std::vector<double>>& num_bin_edges,
                         const std::vector<uint8_t>& num_binned_col_major,
                         const std::vector<int32_t>& num_bins_per_col,
                         const double* label,
                         const std::vector<double>& weights,
                         const CatSetConfig& cfg,
                         CatSetForestModel* model) {
  SetCUDADevice(cfg.gpu_device_id, __FILE__, __LINE__);
  cudaStream_t stream = nullptr;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&stream));
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() {
      if (s != nullptr) cudaStreamDestroy(s);
    }
  } stream_guard{stream};

  const int32_t num_set = static_cast<int32_t>(vocab_sizes.size());
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  int32_t max_vocab = 1;
  size_t sum_vocab = 0;
  for (int32_t v : vocab_sizes) {
    if (v > max_vocab) max_vocab = v;
    sum_vocab += static_cast<size_t>(v);
  }
  const size_t safe_sum_vocab = std::max<size_t>(1, sum_vocab);

  // Upload numerical raw + binned columns once.
  CUDAVector<uint8_t> d_num_bins;
  CUDAVector<float> d_num_raw;
  if (num_num > 0) {
    d_num_bins.Resize(num_binned_col_major.size());
    CopyFromHostToCUDADeviceAsync<uint8_t>(
        d_num_bins.RawData(), num_binned_col_major.data(), num_binned_col_major.size(), stream, __FILE__, __LINE__);
    const size_t raw_sz = static_cast<size_t>(nrow) * static_cast<size_t>(num_num);
    d_num_raw.Resize(raw_sz);
    CopyFromHostToCUDADeviceAsync<float>(
        d_num_raw.RawData(), num_data_row_major, raw_sz, stream, __FILE__, __LINE__);
  }

  // Upload deduplicated CSR categorical-set columns once.
  std::vector<CUDAVector<int64_t>> d_set_offsets(static_cast<size_t>(num_set));
  std::vector<CUDAVector<int32_t>> d_set_tokens(static_cast<size_t>(num_set));
  std::vector<DeviceSetColPtr> h_set_ptrs(static_cast<size_t>(num_set));
  for (int32_t sf = 0; sf < num_set; ++sf) {
    const auto& offs = dedup_offsets[static_cast<size_t>(sf)];
    const auto& toks = dedup_tokens[static_cast<size_t>(sf)];
    d_set_offsets[static_cast<size_t>(sf)].Resize(offs.size());
    CopyFromHostToCUDADeviceAsync<int64_t>(
        d_set_offsets[static_cast<size_t>(sf)].RawData(), offs.data(), offs.size(), stream, __FILE__, __LINE__);
    if (!toks.empty()) {
      d_set_tokens[static_cast<size_t>(sf)].Resize(toks.size());
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_set_tokens[static_cast<size_t>(sf)].RawData(), toks.data(), toks.size(), stream, __FILE__, __LINE__);
    }
    h_set_ptrs[static_cast<size_t>(sf)] = DeviceSetColPtr{
        d_set_offsets[static_cast<size_t>(sf)].RawDataReadOnly(),
        toks.empty() ? nullptr : d_set_tokens[static_cast<size_t>(sf)].RawDataReadOnly()};
  }
  CUDAVector<DeviceSetColPtr> d_set_ptrs;
  if (num_set > 0) {
    d_set_ptrs.Resize(h_set_ptrs.size());
    CopyFromHostToCUDADeviceAsync<DeviceSetColPtr>(
        d_set_ptrs.RawData(), h_set_ptrs.data(), h_set_ptrs.size(), stream, __FILE__, __LINE__);
  }

  // Working device buffers.
  const size_t n_u = static_cast<size_t>(nrow);
  const int32_t max_blocks = std::max<int32_t>(1, static_cast<int32_t>((nrow + kCsBlockSize - 1) / kCsBlockSize));
  CUDAVector<int32_t> d_row_indices(n_u);
  CUDAVector<int32_t> d_row_indices_tmp(n_u);
  CUDAVector<uint8_t> d_go_left(n_u);
  CUDAVector<int32_t> d_block_lcnt(static_cast<size_t>(max_blocks));
  CUDAVector<int32_t> d_block_rcnt(static_cast<size_t>(max_blocks));
  CUDAVector<int64_t> d_child_stats(6);
  CUDAVector<int64_t> d_qg(n_u);
  CUDAVector<int64_t> d_qh(n_u);
  CUDAVector<int32_t> d_row_mult(n_u);

  // Batched 2-child scratch buffers (allows evaluating left & right children + all features
  // in just 2 stream synchronizations total per split).
  constexpr size_t kMaxBatchNodes = 2;
  CUDAVector<int32_t> d_active_num(static_cast<size_t>(std::max<int32_t>(1, num_num)));
  const size_t num_hist_per_node =
      static_cast<size_t>(std::max<int32_t>(1, num_num)) * static_cast<size_t>(kCsNumHistStride);
  CUDAVector<int64_t> d_num_hist_qg(kMaxBatchNodes * num_hist_per_node);
  CUDAVector<int64_t> d_num_hist_qh(kMaxBatchNodes * num_hist_per_node);
  CUDAVector<int64_t> d_num_hist_cnt(kMaxBatchNodes * num_hist_per_node);

  CUDAVector<int64_t> d_tok_batch(kMaxBatchNodes * 3 * safe_sum_vocab);
  CUDAVector<int32_t> d_rank_desc_batch(kMaxBatchNodes * safe_sum_vocab);
  CUDAVector<int64_t> d_rank_hist_batch(kMaxBatchNodes * 6 * safe_sum_vocab);
  CUDAVector<uint64_t> d_split_mask(static_cast<size_t>((max_vocab + 63) / 64));

  std::vector<double> raw_preds;
  ComputeBaseScoresAndInitPreds(label, weights, nrow, cfg, &model->base_scores, &raw_preds);
  CUDAVector<double> d_raw_preds;
  CUDAVector<DeviceCatSetNode> d_tree_nodes;
  CUDAVector<uint64_t> d_tree_masks;
  if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
    d_raw_preds.Resize(raw_preds.size());
    CopyFromHostToCUDADeviceAsync<double>(
        d_raw_preds.RawData(), raw_preds.data(), raw_preds.size(), stream, __FILE__, __LINE__);
  }

  // Host scratch buffers.
  std::vector<double> eff_grad(n_u);
  std::vector<double> eff_hess(n_u);
  GradHessQuant qgh;
  std::vector<int32_t> active_rows;
  std::vector<int32_t> row_mult;
  std::vector<int32_t> active_num;
  std::vector<int32_t> active_set;
  std::vector<int64_t> h_num_qg(kMaxBatchNodes * num_hist_per_node);
  std::vector<int64_t> h_num_qh(kMaxBatchNodes * num_hist_per_node);
  std::vector<int64_t> h_num_cnt(kMaxBatchNodes * num_hist_per_node);
  std::vector<int64_t> h_tok_batch(kMaxBatchNodes * 3 * safe_sum_vocab);
  std::vector<int32_t> h_rank_desc_batch(kMaxBatchNodes * safe_sum_vocab);
  std::vector<int64_t> h_rank_hist_batch(kMaxBatchNodes * 6 * safe_sum_vocab);
  std::vector<int32_t> h_bl(static_cast<size_t>(max_blocks));
  std::vector<int32_t> h_br(static_cast<size_t>(max_blocks));

  model->trees.clear();
  model->trees.reserve(static_cast<size_t>(cfg.num_trees) * static_cast<size_t>(n_out));
  model->feature_importances.assign(static_cast<size_t>(num_num + num_set), 0.0);
  model->num_leaves_total = 0;

  const double leaf_scale =
      (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF))
          ? (1.0 / static_cast<double>(cfg.num_trees))
          : cfg.learning_rate;

  struct NodeState {
    int32_t node_id = 0;
    int32_t begin = 0;
    int32_t count = 0;
    int64_t eff_count = 0;
    int32_t depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double gain = 0.0;
    SplitCandidate best_split;
  };

  for (int32_t round = 0; round < cfg.num_trees; ++round) {
    if (round > 0 && cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
      CopyFromCUDADeviceToHostAsync<double>(
          raw_preds.data(), d_raw_preds.RawDataReadOnly(), raw_preds.size(), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    }

    std::vector<std::vector<double>> round_grads;
    std::vector<std::vector<double>> round_hess;
    ComputeRoundGradHess(label, weights, model->base_scores, raw_preds, nrow, cfg,
                         &round_grads, &round_hess);

    for (int32_t cls = 0; cls < n_out; ++cls) {
      const uint64_t tree_seed = cfg.seed ^ (static_cast<uint64_t>(round) * 0x9e3779b97f4a7c15ULL) ^
                                 (static_cast<uint64_t>(cls) * 0xbf58476d1ce4e5b9ULL);
      SampleTreeRows(nrow, cfg.boosting_type, cfg.subsample_fraction, tree_seed ^ 11ULL,
                     &active_rows, &row_mult);
      SampleTreeFeatures(num_num, num_set, cfg.colsample_fraction, tree_seed ^ 29ULL,
                         &active_num, &active_set);

      const auto& g_src = round_grads[static_cast<size_t>(cls)];
      const auto& h_src = round_hess[static_cast<size_t>(cls)];
      for (int64_t i = 0; i < nrow; ++i) {
        const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
        eff_grad[static_cast<size_t>(i)] = g_src[static_cast<size_t>(i)] * m;
        eff_hess[static_cast<size_t>(i)] = h_src[static_cast<size_t>(i)] * m;
      }
      QuantizeGradHess(eff_grad, eff_hess, nrow, &qgh);

      CopyFromHostToCUDADeviceAsync<int64_t>(d_qg.RawData(), qgh.qg.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int64_t>(d_qh.RawData(), qgh.qh.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(d_row_mult.RawData(), row_mult.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_row_indices.RawData(), active_rows.data(), active_rows.size(), stream, __FILE__, __LINE__);
      if (!active_num.empty()) {
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_active_num.RawData(), active_num.data(), active_num.size(), stream, __FILE__, __LINE__);
      }

      int64_t root_qg = 0, root_qh = 0, root_cnt = 0;
      for (int32_t r : active_rows) {
        root_qg += qgh.qg[static_cast<size_t>(r)];
        root_qh += qgh.qh[static_cast<size_t>(r)];
        root_cnt += row_mult[static_cast<size_t>(r)];
      }
      const double root_g = static_cast<double>(root_qg) * qgh.inv_scale_g;
      const double root_h = static_cast<double>(root_qh) * qgh.inv_scale_h;

      CatSetTree tree;
      tree.class_idx = cls;
      CatSetNode root_node;
      root_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
      root_node.value = leaf_scale * LeafOutput(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
      tree.nodes.push_back(root_node);

      std::vector<NodeState> open_leaves;
      NodeState root_st;
      root_st.node_id = 0;
      root_st.begin = 0;
      root_st.count = static_cast<int32_t>(active_rows.size());
      root_st.eff_count = root_cnt;
      root_st.depth = 0;
      root_st.sum_g = root_g;
      root_st.sum_h = root_h;
      root_st.gain = LeafGain(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
      open_leaves.push_back(std::move(root_st));

      // Batched multi-node evaluation: evaluates 1 or 2 nodes across ALL active numerical and
      // categorical-set features in at most 2 GPU stream synchronizations total!
      auto eval_nodes_gpu = [&](std::vector<NodeState*> batch) {
        std::vector<NodeState*> elig;
        elig.reserve(batch.size());
        for (NodeState* ns : batch) {
          ns->best_split = SplitCandidate{};
          if (ns->depth < cfg.max_depth &&
              ns->eff_count >= 2 * static_cast<int64_t>(cfg.min_samples_leaf) &&
              ns->count > 1) {
            elig.push_back(ns);
          }
        }
        if (elig.empty()) return;

        const size_t B = elig.size();
        const size_t n_act_num = active_num.size();
        const size_t num_stride_node = n_act_num * static_cast<size_t>(kCsNumHistStride);
        const size_t total_num_bins = B * num_stride_node;

        // Compute per-(node, set_col) offsets inside the contiguous token-stats buffer.
        struct SetJob {
          size_t b_idx;
          int32_t sf;
          int32_t V;
          size_t tok_off;
          size_t rank_off;
          size_t hist_off;
          int32_t K;
          std::vector<int32_t> ordered_desc;
        };
        std::vector<SetJob> set_jobs;
        set_jobs.reserve(B * active_set.size());
        size_t cur_tok_off = 0;
        size_t cur_rank_off = 0;
        for (size_t b = 0; b < B; ++b) {
          for (int32_t sf : active_set) {
            const auto& col_ptr = h_set_ptrs[static_cast<size_t>(sf)];
            if (col_ptr.tokens == nullptr) continue;
            const int32_t V = vocab_sizes[static_cast<size_t>(sf)];
            set_jobs.push_back(SetJob{b, sf, V, cur_tok_off, cur_rank_off, 0, 0, {}});
            cur_tok_off += static_cast<size_t>(3) * static_cast<size_t>(V);
            cur_rank_off += static_cast<size_t>(V);
          }
        }

        // Wave 1: launch ALL numerical histograms + ALL token-stats kernels together, then 1 sync.
        if (total_num_bins > 0) {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_qg.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_qh.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_cnt.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          for (size_t b = 0; b < B; ++b) {
            NodeState* ns = elig[b];
            const int32_t n_blk = std::min<int32_t>(
                64, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
            const unsigned grid_y = static_cast<unsigned>(std::min<size_t>(n_act_num, 65535));
            const dim3 grid(static_cast<unsigned>(n_blk), grid_y);
            const size_t off = b * num_stride_node;
            CatSetNumHistKernel<<<grid, kCsBlockSize, 0, stream>>>(
                d_row_indices.RawDataReadOnly() + ns->begin, ns->count, nrow,
                static_cast<int32_t>(n_act_num),
                d_num_bins.RawDataReadOnly(), d_active_num.RawDataReadOnly(),
                d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                d_num_hist_qg.RawData() + off, d_num_hist_qh.RawData() + off, d_num_hist_cnt.RawData() + off);
          }
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          CopyFromCUDADeviceToHostAsync<int64_t>(
              h_num_qg.data(), d_num_hist_qg.RawDataReadOnly(), total_num_bins, stream, __FILE__, __LINE__);
          CopyFromCUDADeviceToHostAsync<int64_t>(
              h_num_qh.data(), d_num_hist_qh.RawDataReadOnly(), total_num_bins, stream, __FILE__, __LINE__);
          CopyFromCUDADeviceToHostAsync<int64_t>(
              h_num_cnt.data(), d_num_hist_cnt.RawDataReadOnly(), total_num_bins, stream, __FILE__, __LINE__);
        }

        if (cur_tok_off > 0) {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_tok_batch.RawData(), 0, cur_tok_off * sizeof(int64_t), stream));
          for (const auto& jb : set_jobs) {
            NodeState* ns = elig[jb.b_idx];
            const auto& col_ptr = h_set_ptrs[static_cast<size_t>(jb.sf)];
            const int32_t n_blk = std::min<int32_t>(
                128, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
            if (jb.V <= kCsSharedRankMaxK) {
              CatSetTokenStatsKernel<true><<<n_blk, kCsBlockSize, 0, stream>>>(
                  d_row_indices.RawDataReadOnly() + ns->begin, ns->count, jb.V,
                  col_ptr.offsets, col_ptr.tokens,
                  d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                  d_tok_batch.RawData() + jb.tok_off);
            } else {
              CatSetTokenStatsKernel<false><<<n_blk, kCsBlockSize, 0, stream>>>(
                  d_row_indices.RawDataReadOnly() + ns->begin, ns->count, jb.V,
                  col_ptr.offsets, col_ptr.tokens,
                  d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                  d_tok_batch.RawData() + jb.tok_off);
            }
          }
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          CopyFromCUDADeviceToHostAsync<int64_t>(
              h_tok_batch.data(), d_tok_batch.RawDataReadOnly(), cur_tok_off, stream, __FILE__, __LINE__);
        }
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);

        // Score numerical splits on host.
        if (total_num_bins > 0) {
          for (size_t b = 0; b < B; ++b) {
            NodeState* ns = elig[b];
            for (size_t s = 0; s < n_act_num; ++s) {
              const int32_t f = active_num[s];
              const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
              if (nb < 1) continue;
              const size_t base = b * num_stride_node + s * static_cast<size_t>(kCsNumHistStride);
              EvaluateNumHistogramBestSplit(f, nb, num_bin_edges[static_cast<size_t>(f)],
                                            h_num_qg.data() + base, h_num_qh.data() + base, h_num_cnt.data() + base,
                                            qgh.inv_scale_g, qgh.inv_scale_h,
                                            ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                            cfg, &ns->best_split);
            }
          }
        }

        // Rank candidate tokens for all set jobs and pack rank_desc contiguously.
        size_t total_hist_elems = 0;
        std::vector<int32_t> tmp_rank;
        for (auto& jb : set_jobs) {
          NodeState* ns = elig[jb.b_idx];
          const int64_t* t_qg = h_tok_batch.data() + jb.tok_off;
          const int64_t* t_qh = t_qg + jb.V;
          const int64_t* t_cnt = t_qh + jb.V;
          const uint64_t tok_seed = tree_seed ^ (static_cast<uint64_t>(ns->node_id) << 20) ^
                                    static_cast<uint64_t>(jb.sf * 1315423911U);
          jb.K = RankCandidateTokens(jb.V, t_qg, t_qh, t_cnt,
                                     qgh.inv_scale_g, qgh.inv_scale_h, ns->eff_count,
                                     cfg, tok_seed, &jb.ordered_desc, &tmp_rank);
          if (jb.K > 0) {
            std::copy(tmp_rank.begin(), tmp_rank.end(), h_rank_desc_batch.begin() + jb.rank_off);
            jb.hist_off = total_hist_elems;
            total_hist_elems += static_cast<size_t>(6) * static_cast<size_t>(jb.K);
          }
        }
        if (total_hist_elems == 0) return;

        // Wave 2: 1 H2D copy + launch ALL min/max-rank 1D histograms + 1 D2H copy + 1 sync.
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_rank_desc_batch.RawData(), h_rank_desc_batch.data(), cur_rank_off, stream, __FILE__, __LINE__);
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
            d_rank_hist_batch.RawData(), 0, total_hist_elems * sizeof(int64_t), stream));
        for (const auto& jb : set_jobs) {
          if (jb.K <= 0) continue;
          NodeState* ns = elig[jb.b_idx];
          const auto& col_ptr = h_set_ptrs[static_cast<size_t>(jb.sf)];
          const int32_t n_blk = std::min<int32_t>(
              128, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
          if (jb.K <= kCsSharedRankMaxK) {
            CatSetMinMaxRankHistKernel<true><<<n_blk, kCsBlockSize, 0, stream>>>(
                d_row_indices.RawDataReadOnly() + ns->begin, ns->count,
                col_ptr.offsets, col_ptr.tokens,
                d_rank_desc_batch.RawDataReadOnly() + jb.rank_off, jb.K,
                d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                d_rank_hist_batch.RawData() + jb.hist_off);
          } else {
            CatSetMinMaxRankHistKernel<false><<<n_blk, kCsBlockSize, 0, stream>>>(
                d_row_indices.RawDataReadOnly() + ns->begin, ns->count,
                col_ptr.offsets, col_ptr.tokens,
                d_rank_desc_batch.RawDataReadOnly() + jb.rank_off, jb.K,
                d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                d_rank_hist_batch.RawData() + jb.hist_off);
          }
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        CopyFromCUDADeviceToHostAsync<int64_t>(
            h_rank_hist_batch.data(), d_rank_hist_batch.RawDataReadOnly(), total_hist_elems,
            stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);

        for (const auto& jb : set_jobs) {
          if (jb.K <= 0) continue;
          NodeState* ns = elig[jb.b_idx];
          const int64_t* base = h_rank_hist_batch.data() + jb.hist_off;
          const int32_t K = jb.K;
          EvaluateCatSetRankHistograms(
              jb.sf, K, jb.ordered_desc,
              base + 0 * K, base + 1 * K, base + 2 * K,
              base + 3 * K, base + 4 * K, base + 5 * K,
              qgh.inv_scale_g, qgh.inv_scale_h,
              ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
              cfg, &ns->best_split);
        }
      };

      eval_nodes_gpu({&open_leaves[0]});
      int32_t num_leaves = 1;

      while (num_leaves < cfg.max_leaves) {
        int best_idx = -1;
        SplitCandidate global_best;
        for (size_t i = 0; i < open_leaves.size(); ++i) {
          if (open_leaves[i].best_split.valid) {
            if (best_idx < 0 || IsBetterSplit(open_leaves[i].best_split, global_best)) {
              best_idx = static_cast<int>(i);
              global_best = open_leaves[i].best_split;
            }
          }
        }
        if (best_idx < 0) break;

        NodeState cur = std::move(open_leaves[static_cast<size_t>(best_idx)]);
        open_leaves.erase(open_leaves.begin() + best_idx);

        int32_t mask_off = 0, mask_wc = 0;
        const int32_t n_part_blocks = std::max<int32_t>(1, (cur.count + kCsBlockSize - 1) / kCsBlockSize);
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats.RawData(), 0, 6 * sizeof(int64_t), stream));

        if (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kCatSet)) {
          AppendBitsetMask(cur.best_split.selected_tokens,
                           vocab_sizes[static_cast<size_t>(cur.best_split.feature_idx)],
                           &tree.mask_words, &mask_off, &mask_wc);
          if (mask_wc > 0) {
            if (d_split_mask.Size() < static_cast<size_t>(mask_wc)) {
              d_split_mask.Resize(static_cast<size_t>(mask_wc));
            }
            CopyFromHostToCUDADeviceAsync<uint64_t>(
                d_split_mask.RawData(), tree.mask_words.data() + mask_off,
                static_cast<size_t>(mask_wc), stream, __FILE__, __LINE__);
          }
          const auto& col_ptr = h_set_ptrs[static_cast<size_t>(cur.best_split.feature_idx)];
          CatSetPartitionEvalKernel<true><<<n_part_blocks, kCsBlockSize, 0, stream>>>(
              d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
              nullptr, 0, 0, 1u,
              col_ptr.offsets, col_ptr.tokens,
              d_split_mask.RawDataReadOnly(), mask_wc,
              d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
              d_go_left.RawData(), d_block_lcnt.RawData(), d_block_rcnt.RawData(),
              d_child_stats.RawData());
        } else {
          const int32_t f = cur.best_split.feature_idx;
          const uint8_t* col_bins = d_num_bins.RawDataReadOnly() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
          CatSetPartitionEvalKernel<false><<<n_part_blocks, kCsBlockSize, 0, stream>>>(
              d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
              col_bins, num_bins_per_col[static_cast<size_t>(f)], cur.best_split.num_bin_threshold,
              cur.best_split.default_left,
              nullptr, nullptr, nullptr, 0,
              d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
              d_go_left.RawData(), d_block_lcnt.RawData(), d_block_rcnt.RawData(),
              d_child_stats.RawData());
        }

        int64_t c_stats[6] = {};
        CopyFromCUDADeviceToHostAsync<int64_t>(c_stats, d_child_stats.RawDataReadOnly(), 6, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(
            h_bl.data(), d_block_lcnt.RawDataReadOnly(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(
            h_br.data(), d_block_rcnt.RawDataReadOnly(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);

        int32_t l_off = 0, r_off = 0;
        for (int32_t b = 0; b < n_part_blocks; ++b) {
          const int32_t cl = h_bl[static_cast<size_t>(b)];
          const int32_t cr = h_br[static_cast<size_t>(b)];
          h_bl[static_cast<size_t>(b)] = l_off;
          h_br[static_cast<size_t>(b)] = r_off;
          l_off += cl;
          r_off += cr;
        }
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_block_lcnt.RawData(), h_bl.data(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_block_rcnt.RawData(), h_br.data(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CatSetScatterKernel<<<n_part_blocks, kCsBlockSize, 0, stream>>>(
            d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
            d_go_left.RawDataReadOnly(),
            d_block_lcnt.RawDataReadOnly(), d_block_rcnt.RawDataReadOnly(),
            l_off, d_row_indices_tmp.RawData());
        CatSetCopySliceKernel<<<n_part_blocks, kCsBlockSize, 0, stream>>>(
            d_row_indices_tmp.RawDataReadOnly(), d_row_indices.RawData() + cur.begin, cur.count);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        const int32_t left_id = static_cast<int32_t>(tree.nodes.size());
        const int32_t right_id = left_id + 1;
        const double lg = static_cast<double>(c_stats[0]) * qgh.inv_scale_g;
        const double lh = static_cast<double>(c_stats[1]) * qgh.inv_scale_h;
        const int64_t l_cnt = c_stats[2];
        const double rg = static_cast<double>(c_stats[3]) * qgh.inv_scale_g;
        const double rh = static_cast<double>(c_stats[4]) * qgh.inv_scale_h;
        const int64_t r_cnt = c_stats[5];

        CatSetNode& parent_node = tree.nodes[static_cast<size_t>(cur.node_id)];
        parent_node.left_child = left_id;
        parent_node.right_child = right_id;
        parent_node.split_type = cur.best_split.split_type;
        parent_node.default_left = cur.best_split.default_left;
        parent_node.feature_idx = cur.best_split.feature_idx;
        parent_node.threshold = cur.best_split.threshold;
        parent_node.mask_word_offset = mask_off;
        parent_node.mask_word_count = mask_wc;
        parent_node.value = cur.best_split.gain;

        const int32_t imp_idx =
            (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical))
                ? cur.best_split.feature_idx
                : (num_num + cur.best_split.feature_idx);
        model->feature_importances[static_cast<size_t>(imp_idx)] += cur.best_split.gain;

        CatSetNode l_node;
        l_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        l_node.value = leaf_scale * LeafOutput(lg, lh, cfg.lambda_l1, cfg.lambda_l2);
        CatSetNode r_node;
        r_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        r_node.value = leaf_scale * LeafOutput(rg, rh, cfg.lambda_l1, cfg.lambda_l2);
        tree.nodes.push_back(l_node);
        tree.nodes.push_back(r_node);
        ++num_leaves;

        NodeState l_st;
        l_st.node_id = left_id;
        l_st.begin = cur.begin;
        l_st.count = l_off;
        l_st.eff_count = l_cnt;
        l_st.depth = cur.depth + 1;
        l_st.sum_g = lg;
        l_st.sum_h = lh;
        l_st.gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2);

        NodeState r_st;
        r_st.node_id = right_id;
        r_st.begin = cur.begin + l_off;
        r_st.count = r_off;
        r_st.eff_count = r_cnt;
        r_st.depth = cur.depth + 1;
        r_st.sum_g = rg;
        r_st.sum_h = rh;
        r_st.gain = LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2);

        if (num_leaves < cfg.max_leaves) {
          eval_nodes_gpu({&l_st, &r_st});
        }
        open_leaves.push_back(std::move(l_st));
        open_leaves.push_back(std::move(r_st));
      }

      // Update GBDT running raw predictions directly on GPU.
      if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
        std::vector<DeviceCatSetNode> h_dn(tree.nodes.size());
        for (size_t ni = 0; ni < tree.nodes.size(); ++ni) h_dn[ni] = ToDeviceNode(tree.nodes[ni]);
        if (d_tree_nodes.Size() < h_dn.size()) d_tree_nodes.Resize(h_dn.size());
        CopyFromHostToCUDADeviceAsync<DeviceCatSetNode>(
            d_tree_nodes.RawData(), h_dn.data(), h_dn.size(), stream, __FILE__, __LINE__);
        if (!tree.mask_words.empty()) {
          if (d_tree_masks.Size() < tree.mask_words.size()) d_tree_masks.Resize(tree.mask_words.size());
          CopyFromHostToCUDADeviceAsync<uint64_t>(
              d_tree_masks.RawData(), tree.mask_words.data(), tree.mask_words.size(), stream, __FILE__, __LINE__);
        }
        const uint32_t pred_blocks = CUDABlockCount(nrow, kCsBlockSize);
        CatSetAddSingleTreePredKernel<<<pred_blocks, kCsBlockSize, 0, stream>>>(
            nrow, num_num, n_out, cls,
            num_num > 0 ? d_num_raw.RawDataReadOnly() : nullptr,
            num_set > 0 ? d_set_ptrs.RawDataReadOnly() : nullptr,
            d_tree_nodes.RawDataReadOnly(), static_cast<int32_t>(h_dn.size()),
            tree.mask_words.empty() ? nullptr : d_tree_masks.RawDataReadOnly(),
            d_raw_preds.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

      model->num_leaves_total += num_leaves;
      model->trees.push_back(std::move(tree));
    }
  }

  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }
}

void PredictCatSetForestCUDA(const CatSetForestModel& model,
                             const float* num_data_row_major,
                             int64_t nrow,
                             const CatSetColumnView* set_columns,
                             int32_t raw_score,
                             double* out_preds) {
  SetCUDADevice(model.config.gpu_device_id, __FILE__, __LINE__);
  cudaStream_t stream = nullptr;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&stream));
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() {
      if (s != nullptr) cudaStreamDestroy(s);
    }
  } stream_guard{stream};

  const int32_t num_num = model.num_num_features;
  const int32_t num_set = model.num_set_features;
  const int32_t n_out = (model.config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;
  const int32_t n_trees = static_cast<int32_t>(model.trees.size());

  // Flatten all forest trees and masks into contiguous device arrays for one-launch inference.
  std::vector<DeviceCatSetNode> all_nodes;
  std::vector<uint64_t> all_masks;
  std::vector<int32_t> tree_node_off(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_node_cnt(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_mask_off(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_class_idx(static_cast<size_t>(n_trees));
  for (int32_t t = 0; t < n_trees; ++t) {
    const auto& tr = model.trees[static_cast<size_t>(t)];
    tree_node_off[static_cast<size_t>(t)] = static_cast<int32_t>(all_nodes.size());
    tree_node_cnt[static_cast<size_t>(t)] = static_cast<int32_t>(tr.nodes.size());
    tree_mask_off[static_cast<size_t>(t)] = static_cast<int32_t>(all_masks.size());
    tree_class_idx[static_cast<size_t>(t)] = tr.class_idx;
    for (const auto& node : tr.nodes) all_nodes.push_back(ToDeviceNode(node));
    all_masks.insert(all_masks.end(), tr.mask_words.begin(), tr.mask_words.end());
  }

  CUDAVector<float> d_num;
  if (num_num > 0) {
    const size_t sz = static_cast<size_t>(nrow) * static_cast<size_t>(num_num);
    d_num.Resize(sz);
    CopyFromHostToCUDADeviceAsync<float>(d_num.RawData(), num_data_row_major, sz, stream, __FILE__, __LINE__);
  }
  std::vector<CUDAVector<int64_t>> d_offs(static_cast<size_t>(num_set));
  std::vector<CUDAVector<int32_t>> d_toks(static_cast<size_t>(num_set));
  std::vector<DeviceSetColPtr> h_ptrs(static_cast<size_t>(num_set));
  for (int32_t sf = 0; sf < num_set; ++sf) {
    const CatSetColumnView& col = set_columns[sf];
    d_offs[static_cast<size_t>(sf)].Resize(static_cast<size_t>(nrow + 1));
    CopyFromHostToCUDADeviceAsync<int64_t>(
        d_offs[static_cast<size_t>(sf)].RawData(), col.offsets, static_cast<size_t>(nrow + 1),
        stream, __FILE__, __LINE__);
    const int64_t nnz = col.offsets[nrow];
    if (nnz > 0) {
      d_toks[static_cast<size_t>(sf)].Resize(static_cast<size_t>(nnz));
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_toks[static_cast<size_t>(sf)].RawData(), col.tokens, static_cast<size_t>(nnz),
          stream, __FILE__, __LINE__);
    }
    h_ptrs[static_cast<size_t>(sf)] = DeviceSetColPtr{
        d_offs[static_cast<size_t>(sf)].RawDataReadOnly(),
        nnz > 0 ? d_toks[static_cast<size_t>(sf)].RawDataReadOnly() : nullptr};
  }
  CUDAVector<DeviceSetColPtr> d_set_ptrs;
  if (num_set > 0) {
    d_set_ptrs.Resize(h_ptrs.size());
    CopyFromHostToCUDADeviceAsync<DeviceSetColPtr>(
        d_set_ptrs.RawData(), h_ptrs.data(), h_ptrs.size(), stream, __FILE__, __LINE__);
  }

  std::vector<double> h_base(static_cast<size_t>(n_out), 0.0);
  for (int32_t k = 0; k < n_out && k < static_cast<int32_t>(model.base_scores.size()); ++k) {
    h_base[static_cast<size_t>(k)] = model.base_scores[static_cast<size_t>(k)];
  }
  CUDAVector<double> d_base(h_base.size());
  CopyFromHostToCUDADeviceAsync<double>(d_base.RawData(), h_base.data(), h_base.size(), stream, __FILE__, __LINE__);

  CUDAVector<DeviceCatSetNode> d_nodes(std::max<size_t>(1, all_nodes.size()));
  if (!all_nodes.empty()) {
    CopyFromHostToCUDADeviceAsync<DeviceCatSetNode>(
        d_nodes.RawData(), all_nodes.data(), all_nodes.size(), stream, __FILE__, __LINE__);
  }
  CUDAVector<uint64_t> d_masks(std::max<size_t>(1, all_masks.size()));
  if (!all_masks.empty()) {
    CopyFromHostToCUDADeviceAsync<uint64_t>(
        d_masks.RawData(), all_masks.data(), all_masks.size(), stream, __FILE__, __LINE__);
  }
  CUDAVector<int32_t> d_noff(std::max<size_t>(1, tree_node_off.size()));
  CUDAVector<int32_t> d_ncnt(std::max<size_t>(1, tree_node_cnt.size()));
  CUDAVector<int32_t> d_moff(std::max<size_t>(1, tree_mask_off.size()));
  CUDAVector<int32_t> d_cls(std::max<size_t>(1, tree_class_idx.size()));
  if (n_trees > 0) {
    CopyFromHostToCUDADeviceAsync<int32_t>(d_noff.RawData(), tree_node_off.data(), tree_node_off.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_ncnt.RawData(), tree_node_cnt.data(), tree_node_cnt.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_moff.RawData(), tree_mask_off.data(), tree_mask_off.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_cls.RawData(), tree_class_idx.data(), tree_class_idx.size(), stream, __FILE__, __LINE__);
  }

  const size_t out_sz = static_cast<size_t>(nrow) * static_cast<size_t>(n_out);
  CUDAVector<double> d_out(out_sz);
  const uint32_t grid = CUDABlockCount(nrow, kCsBlockSize);
  CatSetPredictForestKernel<<<grid, kCsBlockSize, 0, stream>>>(
      nrow, num_num, n_out, n_trees,
      num_num > 0 ? d_num.RawDataReadOnly() : nullptr,
      num_set > 0 ? d_set_ptrs.RawDataReadOnly() : nullptr,
      d_base.RawDataReadOnly(),
      d_nodes.RawDataReadOnly(),
      all_masks.empty() ? nullptr : d_masks.RawDataReadOnly(),
      d_noff.RawDataReadOnly(), d_ncnt.RawDataReadOnly(),
      d_moff.RawDataReadOnly(), d_cls.RawDataReadOnly(),
      d_out.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CopyFromCUDADeviceToHostAsync<double>(out_preds, d_out.RawDataReadOnly(), out_sz, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
}

}  // namespace Falcata

#endif  // USE_CUDA
