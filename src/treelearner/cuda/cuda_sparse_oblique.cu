/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_sparse_oblique.hpp"

#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kObBlockSize = 256;
constexpr int kObHistBins = 128;

__host__ __device__ inline uint64_t ObliqueMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double ObliqueRandUniform(uint64_t* state) {
  *state = ObliqueMix64(*state);
  return static_cast<double>((*state >> 11) & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
}

__host__ __device__ inline double ObThresholdL1(double sum_g, double l1) {
  if (l1 <= 0.0) return sum_g;
  const double a = fabs(sum_g);
  if (a > l1) return (sum_g > 0.0) ? (sum_g - l1) : (sum_g + l1);
  return 0.0;
}

__host__ __device__ inline double ObLeafOutput(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps) {
  if (cnt <= 0) return parent_out;
  double out = 0.0;
  if (ps > kEpsilon) {
    const double reg_g = ObThresholdL1(sum_g - ps * parent_out, l1);
    const double denom = sum_h + l2 + ps;
    out = (denom > kEpsilon) ? (-reg_g / denom) : 0.0;
  } else {
    const double reg_g = ObThresholdL1(sum_g, l1);
    const double denom = sum_h + l2;
    out = (denom > kEpsilon) ? (-reg_g / denom) : 0.0;
  }
  if (max_delta > 0.0) {
    if (out > max_delta) out = max_delta;
    if (out < -max_delta) out = -max_delta;
  }
  return out;
}

__host__ __device__ inline double ObLeafGain(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps) {
  if (cnt <= 0) return 0.0;
  if (max_delta <= 0.0 && ps <= kEpsilon) {
    const double reg_g = ObThresholdL1(sum_g, l1);
    const double denom = sum_h + l2;
    return (denom > kEpsilon) ? ((reg_g * reg_g) / denom) : 0.0;
  }
  const double out = ObLeafOutput(sum_g, sum_h, cnt, parent_out, l1, l2, max_delta, ps);
  double eff_g = sum_g;
  double eff_h = sum_h + l2;
  if (ps > kEpsilon) {
    eff_g -= ps * parent_out;
    eff_h += ps;
  }
  const double reg_g = ObThresholdL1(eff_g, l1);
  return -2.0 * reg_g * out - eff_h * out * out;
}

__device__ __forceinline__ double ObLoadNormVal(
    const ObliqueColDesc& d, const double* __restrict__ norm_lut, const data_size_t row) {
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.col_ptr_addr));
  uint32_t bin = 0;
  if (d.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(ptr + row));
  } else if (d.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 1));
    bin = static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xfu);
  } else if (d.bit_type == 4u) {
    bin = static_cast<uint32_t>((__ldg(ptr + static_cast<size_t>(row) * d.col_stride) >> d.col_shift) & 0xfu);
  } else if (d.bit_type == kStrided8ColumnBitType) {
    bin = static_cast<uint32_t>(__ldg(ptr + static_cast<size_t>(row) * d.col_stride));
  } else if (d.bit_type == 16u) {
    bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr) + row));
  } else {
    bin = __ldg(reinterpret_cast<const uint32_t*>(ptr) + row);
  }
  bin = (bin >= d.min_bin && bin <= d.max_bin) ? (bin + d.delta) : d.most_freq_bin;
  if (bin >= static_cast<uint32_t>(d.num_bin)) {
    bin = d.most_freq_bin < static_cast<uint32_t>(d.num_bin) ? d.most_freq_bin : 0u;
  }
  return __ldg(norm_lut + d.lut_offset + bin);
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObInitIndicesAndRootKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    data_size_t* __restrict__ out_indices,
    double* __restrict__ root_stats,
    int32_t* __restrict__ root_cnt) {
  __shared__ double sg[kObBlockSize];
  __shared__ double sh[kObBlockSize];
  __shared__ int32_t sc[kObBlockSize];
  double lg = 0.0, lh = 0.0;
  int32_t lc = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    lg += static_cast<double>(__ldg(gradients + row));
    lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    ++lc;
  }
  sg[threadIdx.x] = lg;
  sh[threadIdx.x] = lh;
  sc[threadIdx.x] = lc;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      sg[threadIdx.x] += sg[threadIdx.x + off];
      sh[threadIdx.x] += sh[threadIdx.x + off];
      sc[threadIdx.x] += sc[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(&root_stats[0], sg[0]);
    atomicAdd(&root_stats[1], sh[0]);
    atomicAdd(&root_cnt[0], sc[0]);
  }
}

__device__ __forceinline__ uint64_t ObDoubleToOrderedU64(double val) {
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(val));
  return (bits & 0x8000000000000000ULL) ? ~bits : (bits | 0x8000000000000000ULL);
}

__device__ __forceinline__ double ObOrderedU64ToDouble(uint64_t u) {
  const uint64_t bits = (u & 0x8000000000000000ULL) ? (u & ~0x8000000000000000ULL) : ~u;
  return __longlong_as_double(static_cast<int64_t>(bits));
}

// Fused 1-block-per-projection kernel: computes z_min/z_max, builds 128-bin shared-memory
// histogram over the leaf's rows, and scans for the best threshold split.
template <bool CONST_HESS>
__global__ void ObFindBestProjKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double parent_g,
    const double parent_h,
    const double parent_out,
    const double parent_gain,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const double* __restrict__ norm_lut,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = blockIdx.x;
  const ObliqueProjSpec spec = projs[p_idx];
  const int t0 = spec.term_begin;
  const int t1 = spec.term_end;

  __shared__ double s_min[kObBlockSize];
  __shared__ double s_max[kObBlockSize];
  __shared__ double s_g[kObHistBins];
  __shared__ double s_h[kObHistBins];
  __shared__ int32_t s_c[kObHistBins];

  // Pass 1: find z_min and z_max across leaf rows.
  double local_min = 1e300;
  double local_max = -1e300;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = t0; t < t1; ++t) {
      const int c_slot = __ldg(term_col + t);
      const double w = __ldg(term_weight + t);
      z += w * ObLoadNormVal(cols[c_slot], norm_lut, row);
    }
    if (z < local_min) local_min = z;
    if (z > local_max) local_max = z;
  }
  s_min[threadIdx.x] = local_min;
  s_max[threadIdx.x] = local_max;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      if (s_min[threadIdx.x + off] < s_min[threadIdx.x]) s_min[threadIdx.x] = s_min[threadIdx.x + off];
      if (s_max[threadIdx.x + off] > s_max[threadIdx.x]) s_max[threadIdx.x] = s_max[threadIdx.x + off];
    }
    __syncthreads();
  }
  const double z_min = s_min[0];
  const double z_max = s_max[0];
  const double span = z_max - z_min;
  if (!(span > 1e-12)) {
    if (threadIdx.x == 0) {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
    return;
  }
  const double inv_span = static_cast<double>(kObHistBins - 1) / span;

  // Pass 2: build 128-bin shared-memory histogram plus exact per-bin min/max z.
  using CudaU64 = unsigned long long;  // NOLINT(runtime/int)
  __shared__ CudaU64 s_bin_max_u64[kObHistBins];
  __shared__ CudaU64 s_bin_min_u64[kObHistBins];
  if (threadIdx.x < kObHistBins) {
    s_g[threadIdx.x] = 0.0;
    s_h[threadIdx.x] = 0.0;
    s_c[threadIdx.x] = 0;
    s_bin_max_u64[threadIdx.x] = 0ULL;
    s_bin_min_u64[threadIdx.x] = 0xffffffffffffffffULL;
  }
  __syncthreads();

  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = t0; t < t1; ++t) {
      const int c_slot = __ldg(term_col + t);
      const double w = __ldg(term_weight + t);
      z += w * ObLoadNormVal(cols[c_slot], norm_lut, row);
    }
    int b = static_cast<int>((z - z_min) * inv_span);
    if (b < 0) b = 0;
    if (b >= kObHistBins) b = kObHistBins - 1;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    atomicAdd(&s_g[b], g);
    atomicAdd(&s_h[b], h);
    atomicAdd(&s_c[b], 1);
    const CudaU64 zu = static_cast<CudaU64>(ObDoubleToOrderedU64(z));
    atomicMax(&s_bin_max_u64[b], zu);
    atomicMin(&s_bin_min_u64[b], zu);
  }
  __syncthreads();

  // Pass 3: scan 128 bins on thread 0.
  if (threadIdx.x == 0) {
    double lg = 0.0, lh = 0.0;
    int32_t lc = 0;
    double best_gain = kMinScore;
    int best_b = -1;
    double best_lg = 0.0, best_lh = 0.0;
    int32_t best_lc = 0;
    for (int b = 0; b < kObHistBins - 1; ++b) {
      lg += s_g[b];
      lh += s_h[b];
      lc += s_c[b];
      const int32_t rc = leaf_cnt - lc;
      const double rh = parent_h - lh;
      if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
          lh < min_sum_hess || rh < min_sum_hess) {
        continue;
      }
      const double rg = parent_g - lg;
      const double delta =
          ObLeafGain(lg, lh, lc, parent_out, lambda_l1, lambda_l2, max_delta, path_smooth) +
          ObLeafGain(rg, rh, rc, parent_out, lambda_l1, lambda_l2, max_delta, path_smooth) -
          parent_gain;
      if (delta > min_gain_to_split && delta > best_gain) {
        best_gain = delta;
        best_b = b;
        best_lg = lg;
        best_lh = lh;
        best_lc = lc;
      }
    }
    if (best_b >= 0) {
      uint64_t left_max_u = 0ULL;
      for (int b = 0; b <= best_b; ++b) {
        if (s_c[b] > 0 && static_cast<uint64_t>(s_bin_max_u64[b]) > left_max_u) {
          left_max_u = static_cast<uint64_t>(s_bin_max_u64[b]);
        }
      }
      uint64_t right_min_u = 0xffffffffffffffffULL;
      for (int b = best_b + 1; b < kObHistBins; ++b) {
        if (s_c[b] > 0 && static_cast<uint64_t>(s_bin_min_u64[b]) < right_min_u) {
          right_min_u = static_cast<uint64_t>(s_bin_min_u64[b]);
        }
      }
      const double left_max = ObOrderedU64ToDouble(left_max_u);
      const double right_min = ObOrderedU64ToDouble(right_min_u);
      double thr_norm = 0.5 * (left_max + right_min);
      if (!(thr_norm < right_min)) {
        thr_norm = left_max;
      }
      out_best[p_idx] = ObliqueProjBest{best_gain, thr_norm, best_lg, best_lh, best_lc, 1};
    } else {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
  }
}

// Partition a leaf's indices [0, leaf_cnt) into left and right contiguous slices using the winning oblique split.
template <bool CONST_HESS>
__global__ void ObEvalSplitMaskKernel(
    const data_size_t* __restrict__ in_indices,
    const data_size_t leaf_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const double* __restrict__ norm_lut,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const int num_terms,
    const double threshold_norm,
    uint8_t* __restrict__ go_left,
    int32_t* __restrict__ block_left_cnt,
    int32_t* __restrict__ block_right_cnt,
    double* __restrict__ child_stats,
    int32_t* __restrict__ child_counts) {
  __shared__ int32_t s_lc[kObBlockSize];
  __shared__ int32_t s_rc[kObBlockSize];
  __shared__ double s_lg[kObBlockSize];
  __shared__ double s_lh[kObBlockSize];
  __shared__ double s_rg[kObBlockSize];
  __shared__ double s_rh[kObBlockSize];

  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int32_t lc = 0, rc = 0;
  double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
  if (i < leaf_cnt) {
    const data_size_t row = __ldg(in_indices + i);
    double z = 0.0;
    for (int t = 0; t < num_terms; ++t) {
      z += term_weight[t] * ObLoadNormVal(cols[term_col[t]], norm_lut, row);
    }
    const bool is_left = (z <= threshold_norm);
    go_left[i] = is_left ? 1u : 0u;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (is_left) {
      lc = 1;
      lg = g;
      lh = h;
    } else {
      rc = 1;
      rg = g;
      rh = h;
    }
  }
  s_lc[threadIdx.x] = lc;
  s_rc[threadIdx.x] = rc;
  s_lg[threadIdx.x] = lg;
  s_lh[threadIdx.x] = lh;
  s_rg[threadIdx.x] = rg;
  s_rh[threadIdx.x] = rh;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_lc[threadIdx.x] += s_lc[threadIdx.x + off];
      s_rc[threadIdx.x] += s_rc[threadIdx.x + off];
      s_lg[threadIdx.x] += s_lg[threadIdx.x + off];
      s_lh[threadIdx.x] += s_lh[threadIdx.x + off];
      s_rg[threadIdx.x] += s_rg[threadIdx.x + off];
      s_rh[threadIdx.x] += s_rh[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_left_cnt[blockIdx.x] = s_lc[0];
    block_right_cnt[blockIdx.x] = s_rc[0];
    atomicAdd(&child_stats[0], s_lg[0]);
    atomicAdd(&child_stats[1], s_lh[0]);
    atomicAdd(&child_stats[2], s_rg[0]);
    atomicAdd(&child_stats[3], s_rh[0]);
    atomicAdd(&child_counts[0], s_lc[0]);
    atomicAdd(&child_counts[1], s_rc[0]);
  }
}

__global__ void ObScatterPartitionKernel(
    const data_size_t* __restrict__ in_indices,
    const data_size_t leaf_cnt,
    const uint8_t* __restrict__ go_left,
    const int32_t* __restrict__ block_left_off,
    const int32_t* __restrict__ block_right_off,
    const int32_t total_left,
    data_size_t* __restrict__ out_indices) {
  __shared__ int32_t s_lscan[kObBlockSize];
  __shared__ int32_t s_rscan[kObBlockSize];

  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool valid = (i < leaf_cnt);
  const bool is_left = valid && (go_left[i] != 0u);
  s_lscan[threadIdx.x] = is_left ? 1 : 0;
  s_rscan[threadIdx.x] = (valid && !is_left) ? 1 : 0;
  __syncthreads();

  // Inclusive block scan (Hillis-Steele) on 256 threads.
  for (int off = 1; off < kObBlockSize; off <<= 1) {
    int32_t lv = (threadIdx.x >= off) ? s_lscan[threadIdx.x - off] : 0;
    int32_t rv = (threadIdx.x >= off) ? s_rscan[threadIdx.x - off] : 0;
    __syncthreads();
    s_lscan[threadIdx.x] += lv;
    s_rscan[threadIdx.x] += rv;
    __syncthreads();
  }

  if (valid) {
    const data_size_t row = in_indices[i];
    if (is_left) {
      const int32_t pos = block_left_off[blockIdx.x] + s_lscan[threadIdx.x] - 1;
      out_indices[pos] = row;
    } else {
      const int32_t pos = total_left + block_right_off[blockIdx.x] + s_rscan[threadIdx.x] - 1;
      out_indices[pos] = row;
    }
  }
}

__global__ void ObCopySliceKernel(
    const data_size_t* __restrict__ src,
    data_size_t* __restrict__ dst,
    const data_size_t count) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

__global__ void ObWriteLeafMapRangeKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t count,
    const int leaf_id,
    int* __restrict__ leaf_map) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    leaf_map[leaf_indices[i]] = leaf_id;
  }
}

}  // namespace

void CUDASparseObliqueTrainer::Train(
    const Dataset* train_data,
    const CUDAColumnData* column_data,
    const Config* config,
    ColSampler* col_sampler,
    const score_t* gradients,
    const score_t* hessians,
    const bool is_constant_hessian,
    const data_size_t* used_indices,
    const data_size_t num_used_data,
    const uint64_t tree_counter,
    CUDATree* tree,
    int* cuda_data_index_to_leaf_index,
    data_size_t* out_cuda_data_indices,
    data_size_t* out_cuda_leaf_data_start,
    data_size_t* out_cuda_leaf_data_end,
    data_size_t* out_cuda_leaf_num_data,
    std::vector<data_size_t>* out_host_leaf_data_start,
    std::vector<data_size_t>* out_host_leaf_num_data,
    cudaStream_t stream) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);

  const int num_features = train_data->num_features();
  const int max_leaves = std::max(2, config->num_leaves);
  const int max_depth = config->max_depth > 0 ? config->max_depth : 64;

  if (num_features <= 0 || num_used_data <= 0) {
    return;
  }

  // Allocate reusable device row buffers.
  if (d_indices_.Size() < static_cast<size_t>(num_used_data)) {
    d_indices_.Resize(static_cast<size_t>(num_used_data));
    d_indices_tmp_.Resize(static_cast<size_t>(num_used_data));
    d_go_left_.Resize(static_cast<size_t>(num_used_data));
  }
  const int max_part_blocks = std::max<int>(1, (num_used_data + kObBlockSize - 1) / kObBlockSize);
  if (d_block_left_cnt_.Size() < static_cast<size_t>(max_part_blocks)) {
    d_block_left_cnt_.Resize(static_cast<size_t>(max_part_blocks));
    d_block_right_cnt_.Resize(static_cast<size_t>(max_part_blocks));
  }
  if (d_child_stats_.Size() < 4) {
    d_child_stats_.Resize(4);
    d_child_counts_.Resize(2);
  }

  // Initialize d_indices_ and reduce root (sum_g, sum_h, cnt).
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 2 * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, sizeof(int32_t), stream));
  const int init_blocks = std::min<int>(1024, max_part_blocks);
  if (used_indices != nullptr) {
    if (is_constant_hessian) {
      ObInitIndicesAndRootKernel<true, true><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians, d_indices_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    } else {
      ObInitIndicesAndRootKernel<true, false><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians, d_indices_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    }
  } else {
    if (is_constant_hessian) {
      ObInitIndicesAndRootKernel<false, true><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians, d_indices_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    } else {
      ObInitIndicesAndRootKernel<false, false><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians, d_indices_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  double root_gh[2] = {0.0, 0.0};
  int32_t root_c = 0;
  CopyFromCUDADeviceToHostAsync<double>(root_gh, d_child_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<int32_t>(&root_c, d_child_counts_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  // Pre-resolve active numerical columns and build normalized bin-value LUTs.
  const std::vector<int8_t>& used_bytree = col_sampler->is_feature_used_bytree();
  const bool use_packed_view = !column_data->original_column_view_active() && column_data->packed_column_view_active();
  std::vector<ObliqueColDesc> h_cols;
  std::vector<double> h_norm_lut;
  h_cols.reserve(static_cast<size_t>(num_features));

  for (int f = 0; f < num_features; ++f) {
    if (!used_bytree[static_cast<size_t>(f)]) continue;
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) continue;
    const int col = column_data->feature_to_column(f);
    const uint8_t* ptr = use_packed_view ? column_data->packed_column_data(col)
                                         : column_data->GetColumnData(col);
    uint8_t bt = use_packed_view ? column_data->packed_column_bit_type(col)
                                 : column_data->column_bit_type(col);
    uint32_t stride = use_packed_view ? static_cast<uint32_t>(std::max(0, column_data->packed_column_stride(col))) : 0u;
    uint8_t shift = use_packed_view ? column_data->packed_column_shift(col) : 0u;
    if (ptr == nullptr) {
      ptr = column_data->OriginalColumnPointer(col);
      bt = column_data->original_column_bit_type(col);
      stride = 0;
      shift = 0;
    }
    if (ptr == nullptr) continue;

    const int nb = bm->num_bin();
    const bool has_nan = (bm->missing_type() == MissingType::NaN);
    const int valid_nb = has_nan ? (nb - 1) : nb;
    if (valid_nb <= 1) continue;

    std::vector<double> raw_vals(static_cast<size_t>(valid_nb));
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    double sum = 0.0, sum2 = 0.0;
    for (int b = 0; b < valid_nb; ++b) {
      const double v = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
      raw_vals[static_cast<size_t>(b)] = v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
      sum += v;
      sum2 += v * v;
    }
    double center = 0.0;
    double scale = 1.0;
    if (config->sparse_oblique_normalization == "min_max") {
      center = vmin;
      scale = std::max(vmax - vmin, 1e-12);
    } else if (config->sparse_oblique_normalization == "standard_deviation") {
      const double mean = sum / static_cast<double>(valid_nb);
      const double var = std::max(0.0, sum2 / static_cast<double>(valid_nb) - mean * mean);
      center = mean;
      scale = std::max(std::sqrt(var), 1e-12);
    }

    ObliqueColDesc cd{};
    cd.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    cd.col_stride = stride;
    cd.bit_type = bt;
    cd.col_shift = shift;
    cd.has_nan_bin = has_nan ? 1u : 0u;
    cd.min_bin = column_data->feature_min_bin(f);
    cd.max_bin = column_data->feature_max_bin(f);
    cd.delta = column_data->feature_offset(f) - cd.min_bin;
    cd.most_freq_bin = column_data->feature_most_freq_bin(f);
    cd.num_bin = nb;
    cd.inner_feature = f;
    cd.real_feature = train_data->RealFeatureIndex(f);
    cd.lut_offset = static_cast<uint32_t>(h_norm_lut.size());
    cd.center = center;
    cd.scale = scale;
    for (int b = 0; b < valid_nb; ++b) {
      h_norm_lut.push_back((raw_vals[static_cast<size_t>(b)] - center) / scale);
    }
    if (has_nan) {
      h_norm_lut.push_back(0.0);  // NaN imputed to center -> normalized 0.0
    }
    h_cols.push_back(cd);
  }

  const int num_num_cols = static_cast<int>(h_cols.size());
  struct LeafState {
    data_size_t begin = 0;
    data_size_t count = 0;
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double output = 0.0;
    double gain = 0.0;
    // Cached best candidate split for this leaf:
    bool evaluated = false;
    bool has_split = false;
    double split_gain = kMinScore;
    double threshold_norm = 0.0;
    std::vector<int32_t> split_col_slots;
    std::vector<double> split_weights_norm;
  };

  std::vector<LeafState> leaves(1);
  leaves[0].begin = 0;
  leaves[0].count = root_c;
  leaves[0].depth = 0;
  leaves[0].sum_g = root_gh[0];
  leaves[0].sum_h = root_gh[1];
  leaves[0].output = ObLeafOutput(root_gh[0], root_gh[1], root_c, 0.0, l1, l2, max_delta, ps);
  leaves[0].gain = ObLeafGain(root_gh[0], root_gh[1], root_c, 0.0, l1, l2, max_delta, ps);
  tree->SetLeafOutput(0, leaves[0].output);

  std::vector<CUDATreeHostSplit> host_splits;
  if (num_num_cols == 0 || root_c < 2 * config->min_data_in_leaf) {
    tree->RebuildFromHostSplits(host_splits, stream);
    ObWriteLeafMapRangeKernel<<<init_blocks, kObBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly(), root_c, 0, cuda_data_index_to_leaf_index);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }

  if (d_cols_.Size() < h_cols.size()) d_cols_.Resize(h_cols.size());
  if (d_norm_lut_.Size() < h_norm_lut.size()) d_norm_lut_.Resize(h_norm_lut.size());
  CopyFromHostToCUDADeviceAsync<ObliqueColDesc>(
      d_cols_.RawData(), h_cols.data(), h_cols.size(), stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<double>(
      d_norm_lut_.RawData(), h_norm_lut.data(), h_norm_lut.size(), stream, __FILE__, __LINE__);

  const bool binary_weights = (config->sparse_oblique_weights == "binary");
  const double density = std::max(1.0, config->sparse_oblique_projection_density_factor);
  std::vector<int8_t> bynode_scratch;

  auto eval_leaf = [&](int leaf_id) {
    LeafState& ls = leaves[static_cast<size_t>(leaf_id)];
    ls.evaluated = true;
    ls.has_split = false;
    ls.split_gain = kMinScore;
    if (ls.depth >= max_depth || ls.count < 2 * config->min_data_in_leaf) {
      return;
    }

    // Active numerical column slots for this node (honoring feature_fraction_bynode).
    std::vector<int32_t> active_slots;
    if (config->feature_fraction_bynode < 1.0 - kEpsilon) {
      const std::vector<int8_t>& mask = col_sampler->GetByNode(tree, leaf_id, &bynode_scratch);
      active_slots.reserve(static_cast<size_t>(num_num_cols));
      for (int s = 0; s < num_num_cols; ++s) {
        if (mask[static_cast<size_t>(h_cols[static_cast<size_t>(s)].inner_feature)]) {
          active_slots.push_back(s);
        }
      }
    } else {
      active_slots.resize(static_cast<size_t>(num_num_cols));
      for (int s = 0; s < num_num_cols; ++s) active_slots[static_cast<size_t>(s)] = s;
    }
    const int P = static_cast<int>(active_slots.size());
    if (P == 0) return;

    const int n_ob_proj = std::min<int>(
        config->sparse_oblique_max_num_projections,
        std::max<int>(1, static_cast<int>(std::ceil(std::pow(static_cast<double>(P),
                                                             config->sparse_oblique_num_projections_exponent)))));
    // Also evaluate axis-aligned single-feature projections (up to 64 sampled if P > 64)
    // so sparse oblique splits strictly compete against orthogonal splits at every node.
    const int n_axis_proj = std::min<int>(P, 64);

    std::vector<ObliqueProjSpec> h_projs;
    std::vector<int32_t> h_term_col;
    std::vector<double> h_term_w;
    h_projs.reserve(static_cast<size_t>(n_ob_proj + n_axis_proj));

    uint64_t rng = ObliqueMix64(
        (static_cast<uint64_t>(config->sparse_oblique_seed) << 32) ^
        (tree_counter * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(leaf_id) << 16) ^
        static_cast<uint64_t>(ls.depth));

    // 1. Axis-aligned 1-term projections.
    for (int a = 0; a < n_axis_proj; ++a) {
      const int idx = (n_axis_proj == P) ? a : static_cast<int>(ObliqueMix64(++rng) % static_cast<uint64_t>(P));
      const int32_t b0 = static_cast<int32_t>(h_term_col.size());
      h_term_col.push_back(active_slots[static_cast<size_t>(idx)]);
      h_term_w.push_back(1.0);
      h_projs.push_back(ObliqueProjSpec{b0, b0 + 1});
    }

    // 2. Fresh per-node sparse oblique projections (k >= 2 distinct features when P >= 2).
    std::vector<int32_t> perm = active_slots;
    const int max_k = std::min<int>(P, std::max<int>(2, static_cast<int>(std::ceil(density * 2.0))));
    const int min_k = std::min<int>(P, 2);
    for (int m = 0; m < n_ob_proj; ++m) {
      // Sample degree k around density in [min_k, max_k].
      int k = min_k;
      if (max_k > min_k) {
        const double u = ObliqueRandUniform(&rng);
        k = min_k + static_cast<int>(u * static_cast<double>(max_k - min_k + 1));
        if (k > max_k) k = max_k;
      }
      const int32_t b0 = static_cast<int32_t>(h_term_col.size());
      for (int j = 0; j < k; ++j) {
        const int swap_i = j + static_cast<int>(ObliqueMix64(++rng) % static_cast<uint64_t>(P - j));
        std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(swap_i)]);
        h_term_col.push_back(perm[static_cast<size_t>(j)]);
        double w = 1.0;
        if (binary_weights) {
          w = ((ObliqueMix64(++rng) & 1ULL) != 0ULL) ? 1.0 : -1.0;
        } else {
          const double mag = 0.05 + 0.95 * ObliqueRandUniform(&rng);
          w = ((ObliqueMix64(++rng) & 1ULL) != 0ULL) ? mag : -mag;
        }
        h_term_w.push_back(w);
      }
      h_projs.push_back(ObliqueProjSpec{b0, b0 + k});
    }

    const int n_total_proj = static_cast<int>(h_projs.size());
    if (d_projs_.Size() < h_projs.size()) {
      d_projs_.Resize(h_projs.size());
      d_proj_best_.Resize(h_projs.size());
    }
    if (d_term_col_.Size() < h_term_col.size()) {
      d_term_col_.Resize(h_term_col.size());
      d_term_weight_.Resize(h_term_w.size());
    }
    CopyFromHostToCUDADeviceAsync<ObliqueProjSpec>(
        d_projs_.RawData(), h_projs.data(), h_projs.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(
        d_term_col_.RawData(), h_term_col.data(), h_term_col.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(
        d_term_weight_.RawData(), h_term_w.data(), h_term_w.size(), stream, __FILE__, __LINE__);

    if (is_constant_hessian) {
      ObFindBestProjKernel<true><<<n_total_proj, kObBlockSize, 0, stream>>>(
          d_indices_.RawDataReadOnly() + ls.begin, ls.count,
          ls.sum_g, ls.sum_h, ls.output, ls.gain,
          gradients, hessians,
          d_cols_.RawDataReadOnly(), d_norm_lut_.RawDataReadOnly(),
          d_projs_.RawDataReadOnly(), d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
          config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
          l1, l2, max_delta, ps, config->min_gain_to_split,
          d_proj_best_.RawData());
    } else {
      ObFindBestProjKernel<false><<<n_total_proj, kObBlockSize, 0, stream>>>(
          d_indices_.RawDataReadOnly() + ls.begin, ls.count,
          ls.sum_g, ls.sum_h, ls.output, ls.gain,
          gradients, hessians,
          d_cols_.RawDataReadOnly(), d_norm_lut_.RawDataReadOnly(),
          d_projs_.RawDataReadOnly(), d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
          config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
          l1, l2, max_delta, ps, config->min_gain_to_split,
          d_proj_best_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<ObliqueProjBest> h_best(static_cast<size_t>(n_total_proj));
    CopyFromCUDADeviceToHostAsync<ObliqueProjBest>(
        h_best.data(), d_proj_best_.RawDataReadOnly(), static_cast<size_t>(n_total_proj), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);

    int best_p = -1;
    double best_g = kMinScore;
    for (int p = 0; p < n_total_proj; ++p) {
      if (h_best[static_cast<size_t>(p)].valid != 0 && h_best[static_cast<size_t>(p)].gain > best_g) {
        best_g = h_best[static_cast<size_t>(p)].gain;
        best_p = p;
      }
    }
    if (best_p >= 0 && best_g > config->min_gain_to_split) {
      ls.has_split = true;
      ls.split_gain = best_g;
      ls.threshold_norm = h_best[static_cast<size_t>(best_p)].threshold_norm;
      const ObliqueProjSpec sp = h_projs[static_cast<size_t>(best_p)];
      ls.split_col_slots.assign(h_term_col.begin() + sp.term_begin, h_term_col.begin() + sp.term_end);
      ls.split_weights_norm.assign(h_term_w.begin() + sp.term_begin, h_term_w.begin() + sp.term_end);
    }
  };

  eval_leaf(0);

  // Leaf-wise best-first loop up to max_leaves - 1 splits.
  for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
    int best_leaf = -1;
    double best_gain = kMinScore;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      const LeafState& ls = leaves[static_cast<size_t>(l)];
      if (ls.has_split && ls.split_gain > best_gain) {
        best_gain = ls.split_gain;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !(best_gain > config->min_gain_to_split)) {
      break;
    }

    LeafState cur = leaves[static_cast<size_t>(best_leaf)];
    const int n_terms = static_cast<int>(cur.split_col_slots.size());
    CopyFromHostToCUDADeviceAsync<int32_t>(
        d_term_col_.RawData(), cur.split_col_slots.data(), static_cast<size_t>(n_terms), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(
        d_term_weight_.RawData(), cur.split_weights_norm.data(), static_cast<size_t>(n_terms), stream, __FILE__, __LINE__);

    const int n_blocks = std::max<int>(1, (cur.count + kObBlockSize - 1) / kObBlockSize);
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 4 * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, 2 * sizeof(int32_t), stream));

    if (is_constant_hessian) {
      ObEvalSplitMaskKernel<true><<<n_blocks, kObBlockSize, 0, stream>>>(
          d_indices_.RawDataReadOnly() + cur.begin, cur.count,
          gradients, hessians,
          d_cols_.RawDataReadOnly(), d_norm_lut_.RawDataReadOnly(),
          d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
          n_terms, cur.threshold_norm,
          d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    } else {
      ObEvalSplitMaskKernel<false><<<n_blocks, kObBlockSize, 0, stream>>>(
          d_indices_.RawDataReadOnly() + cur.begin, cur.count,
          gradients, hessians,
          d_cols_.RawDataReadOnly(), d_norm_lut_.RawDataReadOnly(),
          d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
          n_terms, cur.threshold_norm,
          d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
          d_child_stats_.RawData(), d_child_counts_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    double c_stats[4] = {0, 0, 0, 0};
    int32_t c_cnts[2] = {0, 0};
    std::vector<int32_t> h_bl(static_cast<size_t>(n_blocks)), h_br(static_cast<size_t>(n_blocks));
    CopyFromCUDADeviceToHostAsync<double>(c_stats, d_child_stats_.RawDataReadOnly(), 4, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(c_cnts, d_child_counts_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_bl.data(), d_block_left_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_br.data(), d_block_right_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);

    const int32_t lc = c_cnts[0];
    const int32_t rc = c_cnts[1];
    if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
        c_stats[1] < config->min_sum_hessian_in_leaf || c_stats[3] < config->min_sum_hessian_in_leaf) {
      leaves[static_cast<size_t>(best_leaf)].has_split = false;
      continue;
    }

    // Exclusive prefix sum of per-block left/right counts, then scatter partition on GPU.
    int32_t l_off = 0, r_off = 0;
    for (int b = 0; b < n_blocks; ++b) {
      const int32_t cl = h_bl[static_cast<size_t>(b)];
      const int32_t cr = h_br[static_cast<size_t>(b)];
      h_bl[static_cast<size_t>(b)] = l_off;
      h_br[static_cast<size_t>(b)] = r_off;
      l_off += cl;
      r_off += cr;
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(d_block_left_cnt_.RawData(), h_bl.data(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_block_right_cnt_.RawData(), h_br.data(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    ObScatterPartitionKernel<<<n_blocks, kObBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly() + cur.begin, cur.count,
        d_go_left_.RawDataReadOnly(),
        d_block_left_cnt_.RawDataReadOnly(), d_block_right_cnt_.RawDataReadOnly(),
        lc, d_indices_tmp_.RawData());
    ObCopySliceKernel<<<n_blocks, kObBlockSize, 0, stream>>>(
        d_indices_tmp_.RawDataReadOnly(), d_indices_.RawData() + cur.begin, cur.count);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    // Convert normalized projection (w_norm, threshold_norm) to raw feature space (eff_w, eff_impute, eff_thr).
    std::vector<int> ob_real_feats(static_cast<size_t>(n_terms));
    std::vector<double> ob_eff_weights(static_cast<size_t>(n_terms));
    std::vector<double> ob_imputes(static_cast<size_t>(n_terms));
    double eff_thr = cur.threshold_norm;
    int primary_slot = cur.split_col_slots[0];
    double max_abs_w = -1.0;
    for (int t = 0; t < n_terms; ++t) {
      const ObliqueColDesc& cd = h_cols[static_cast<size_t>(cur.split_col_slots[static_cast<size_t>(t)])];
      const double w_norm = cur.split_weights_norm[static_cast<size_t>(t)];
      const double w_eff = w_norm / cd.scale;
      ob_real_feats[static_cast<size_t>(t)] = cd.real_feature;
      ob_eff_weights[static_cast<size_t>(t)] = w_eff;
      ob_imputes[static_cast<size_t>(t)] = cd.center;
      eff_thr += w_eff * cd.center;
      if (std::fabs(w_norm) > max_abs_w) {
        max_abs_w = std::fabs(w_norm);
        primary_slot = cur.split_col_slots[static_cast<size_t>(t)];
      }
    }

    const double lout = ObLeafOutput(c_stats[0], c_stats[1], lc, cur.output, l1, l2, max_delta, ps);
    const double rout = ObLeafOutput(c_stats[2], c_stats[3], rc, cur.output, l1, l2, max_delta, ps);
    const double lgain = ObLeafGain(c_stats[0], c_stats[1], lc, cur.output, l1, l2, max_delta, ps);
    const double rgain = ObLeafGain(c_stats[2], c_stats[3], rc, cur.output, l1, l2, max_delta, ps);

    CUDATreeHostSplit s;
    s.leaf_index = best_leaf;
    s.real_feature_index = h_cols[static_cast<size_t>(primary_slot)].real_feature;
    s.inner_feature_index = h_cols[static_cast<size_t>(primary_slot)].inner_feature;
    s.real_threshold = eff_thr;
    s.missing_type = static_cast<int>(MissingType::None);
    s.threshold_in_bin = 0;
    s.gain = std::max(0.0, lgain + rgain - cur.gain);
    s.default_left = 1;
    s.left_sum_hessians = c_stats[1];
    s.right_sum_hessians = c_stats[3];
    s.left_count = lc;
    s.right_count = rc;
    s.left_value = lout;
    s.right_value = rout;
    s.oblique_features = std::move(ob_real_feats);
    s.oblique_weights = std::move(ob_eff_weights);
    s.oblique_imputes = std::move(ob_imputes);
    host_splits.push_back(std::move(s));

    // Update left leaf in-place and append right leaf.
    const int right_leaf = static_cast<int>(leaves.size());
    leaves[static_cast<size_t>(best_leaf)] = LeafState{
        cur.begin, lc, cur.depth + 1, c_stats[0], c_stats[1], lout, lgain, false, false, kMinScore, 0.0, {}, {}};
    leaves.push_back(LeafState{
        cur.begin + lc, rc, cur.depth + 1, c_stats[2], c_stats[3], rout, rgain, false, false, kMinScore, 0.0, {}, {}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }

  tree->RebuildFromHostSplits(host_splits, stream);

  // Write final per-row leaf map into cuda_data_index_to_leaf_index for GPU UpdateTrainScore.
  const int final_num_leaves = static_cast<int>(leaves.size());
  std::vector<data_size_t> h_starts(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_ends(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_counts(static_cast<size_t>(final_num_leaves), 0);
  for (int l = 0; l < final_num_leaves; ++l) {
    const data_size_t beg = leaves[static_cast<size_t>(l)].begin;
    const data_size_t cnt = leaves[static_cast<size_t>(l)].count;
    h_starts[static_cast<size_t>(l)] = beg;
    h_ends[static_cast<size_t>(l)] = beg + cnt;
    h_counts[static_cast<size_t>(l)] = cnt;
    if (cnt <= 0) continue;
    const int nb = std::max<int>(1, (cnt + kObBlockSize - 1) / kObBlockSize);
    ObWriteLeafMapRangeKernel<<<nb, kObBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly() + beg,
        cnt, l, cuda_data_index_to_leaf_index);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  // Publish partitioned indices and leaf windows into CUDADataPartition (and host cache)
  // so RenewTreeOutput() (e.g., regression_l1 / quantile) sees each leaf's true rows.
  if (out_cuda_data_indices != nullptr && num_used_data > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_data_indices, d_indices_.RawDataReadOnly(),
        sizeof(data_size_t) * static_cast<size_t>(num_used_data),
        cudaMemcpyDeviceToDevice, stream));
  }
  if (out_cuda_leaf_data_start != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_data_start, h_starts.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_data_end != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_data_end, h_ends.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_num_data != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_num_data, h_counts.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_data_start != nullptr || out_cuda_leaf_data_end != nullptr ||
      out_cuda_leaf_num_data != nullptr) {
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
  if (out_host_leaf_data_start != nullptr) {
    *out_host_leaf_data_start = std::move(h_starts);
  }
  if (out_host_leaf_num_data != nullptr) {
    *out_host_leaf_num_data = std::move(h_counts);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
