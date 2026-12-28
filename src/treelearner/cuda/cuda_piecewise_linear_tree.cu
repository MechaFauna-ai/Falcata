/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_piecewise_linear_tree.hpp"

#include <Falcata/bin.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_algorithms.hpp>

namespace Falcata {

namespace {

__device__ __forceinline__ uint32_t PLLoadBin(const PLFeatureDesc& d, const data_size_t data_idx) {
  const uint8_t* col_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.col_ptr_addr));
  uint32_t bin = 0;
  if (d.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(col_ptr + data_idx));
  } else if (d.bit_type == kBit1ColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 3));
    bin = static_cast<uint32_t>((packed >> (data_idx & 7)) & 0x1u);
  } else if (d.bit_type == kBit2ColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 2));
    bin = static_cast<uint32_t>((packed >> ((data_idx & 3) << 1)) & 0x3u);
  } else if (d.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 1));
    bin = static_cast<uint32_t>((packed >> ((data_idx & 1) << 2)) & 0xfu);
  } else if (d.bit_type == kSparse8ColumnBitType ||
             d.bit_type == kSparse16ColumnBitType ||
             d.bit_type == kSparse32ColumnBitType) {
    bin = ReadCUDASparseColumnBinByType(col_ptr, static_cast<uint8_t>(d.bit_type), data_idx);
  } else if (d.bit_type == 4u) {
    const size_t byte_idx = static_cast<size_t>(data_idx) * static_cast<size_t>(d.col_stride);
    bin = static_cast<uint32_t>((__ldg(col_ptr + byte_idx) >> d.col_shift) & 0xfu);
  } else if (d.bit_type == kStrided8ColumnBitType) {
    const size_t byte_idx = static_cast<size_t>(data_idx) * static_cast<size_t>(d.col_stride);
    bin = static_cast<uint32_t>(__ldg(col_ptr + byte_idx));
  } else if (d.bit_type == 16u) {
    bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + data_idx));
  } else {
    bin = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + data_idx);
  }
  bin = (bin >= d.min_bin && bin <= d.max_bin) ? (bin + d.delta) : d.most_freq_bin;
  if (bin >= static_cast<uint32_t>(d.num_bin)) {
    bin = d.most_freq_bin < static_cast<uint32_t>(d.num_bin) ? d.most_freq_bin : 0u;
  }
  return bin;
}

__device__ __forceinline__ bool PLBinGoesLeftNum(const uint32_t bin,
                                                 const PLFeatureDesc& d,
                                                 const uint32_t threshold_bin,
                                                 const uint8_t default_left) {
  if (d.missing_type != 0u && bin == d.missing_bin) {
    return default_left != 0u;
  }
  return bin <= threshold_bin;
}

__device__ __forceinline__ bool PLBinGoesLeftCat(const uint32_t bin,
                                                 const uint32_t* __restrict__ bitset_inner,
                                                 const int bitset_words) {
  const int word = static_cast<int>(bin >> 5);
  if (word < 0 || word >= bitset_words) return false;
  return ((bitset_inner[word] >> (bin & 31u)) & 1u) != 0u;
}

__global__ void PLInitRootIndicesKernel(const data_size_t* __restrict__ used_indices,
                                        const data_size_t num_used,
                                        data_size_t* __restrict__ out_indices) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  if (idx < static_cast<int64_t>(num_used)) {
    out_indices[idx] = (used_indices != nullptr) ? __ldg(used_indices + idx)
                                                 : static_cast<data_size_t>(idx);
  }
}

// Compute parent leaf's normal-equation statistics in deterministic chunk partials (no FP64 atomics).
__global__ void PLParentStatsChunkKernel(
    const data_size_t* __restrict__ indices,
    const data_size_t leaf_begin,
    const data_size_t leaf_count,
    const int chunk_rows,
    const int num_ancestor,
    const int* __restrict__ ancestor_num_cols,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const double* __restrict__ num_mean,
    const double* __restrict__ num_inv_std,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const bool is_constant_hessian,
    double* __restrict__ chunk_partials) {
  const int dim = num_ancestor + 1;
  const int stride = PLStrideForDim(dim);
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t beg = static_cast<int64_t>(chunk) * static_cast<int64_t>(chunk_rows);
  const int64_t end = min(beg + static_cast<int64_t>(chunk_rows), static_cast<int64_t>(leaf_count));

  // Thread 0 accumulates deterministically over its chunk (<= 512 rows, parallelized across chunks).
  // For large leaves this launches dozens of blocks, zero atomics, zero stack spill.
  if (threadIdx.x != 0) return;
  double* out = chunk_partials + static_cast<size_t>(chunk) * static_cast<size_t>(stride);
  for (int k = 0; k < stride; ++k) out[k] = 0.0;
  const int tri = PLTriSize(dim);
  double* xthx = out + 4;
  double* xtg = xthx + tri;

  double z[kPLMaxDim];
  for (int64_t pos = beg; pos < end; ++pos) {
    const data_size_t row = indices[static_cast<int64_t>(leaf_begin) + pos];
    const double g = static_cast<double>(gradients[row]);
    const double h = is_constant_hessian ? 1.0 : static_cast<double>(hessians[row]);
    out[0] += 1.0;
    out[1] += g;
    out[2] += h;
    bool fin = true;
    for (int r = 0; r < num_ancestor; ++r) {
      const int col = ancestor_num_cols[r];
      const double v = static_cast<double>(raw_data[static_cast<size_t>(col) * static_cast<size_t>(num_data_stride) +
                                                    static_cast<size_t>(row)]);
      if (!isfinite(v)) {
        fin = false;
        break;
      }
      z[r] = (v - num_mean[col]) * num_inv_std[col];
    }
    if (!fin) continue;
    z[num_ancestor] = 1.0;
    out[3] += 1.0;
    int idx = 0;
    for (int r = 0; r < dim; ++r) {
      const double zr = z[r];
      xtg[r] += zr * g;
      const double zrh = zr * h;
      for (int c = r; c < dim; ++c) {
        xthx[idx++] += zrh * z[c];
      }
    }
  }
}

__global__ void PLReduceParentStatsKernel(const int num_chunks,
                                          const int stride,
                                          const double* __restrict__ chunk_partials,
                                          double* __restrict__ out_stats) {
  const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (k >= stride) return;
  double acc = 0.0;
  for (int c = 0; c < num_chunks; ++c) {
    acc += chunk_partials[static_cast<size_t>(c) * static_cast<size_t>(stride) + static_cast<size_t>(k)];
  }
  out_stats[k] = acc;
}

// Stage 1: Atomic-free, bit-deterministic per-feature, per-chunk bin histogram accumulation.
// Grid: (num_eval_feats, num_chunks), Block: 256 threads.
// Each block loads <= 512 rows into shared memory (7 KB total); thread b exclusively owns
// bins b, b+256, ... and accumulates exact FP64 normal equations into its exclusive global slice.
__global__ void PLBuildBinHistChunkKernel(
    const data_size_t* __restrict__ indices,
    const data_size_t leaf_begin,
    const data_size_t leaf_count,
    const int num_chunks,
    const int chunk_rows,
    const int max_bins,
    const int num_eval_feats,
    const int* __restrict__ eval_feat_slots,
    const PLFeatureDesc* __restrict__ feat_descs,
    const int num_ancestor,
    const int max_basis,
    const int* __restrict__ ancestor_num_cols,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const double* __restrict__ num_mean,
    const double* __restrict__ num_inv_std,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const bool is_constant_hessian,
    const int max_stride,
    double* __restrict__ chunk_hist) {
  __shared__ uint32_t s_bin[CUDAPiecewiseLinearTreeTrainer::kChunkRows];
  __shared__ data_size_t s_row[CUDAPiecewiseLinearTreeTrainer::kChunkRows];
  __shared__ float s_g[CUDAPiecewiseLinearTreeTrainer::kChunkRows];
  __shared__ float s_h[CUDAPiecewiseLinearTreeTrainer::kChunkRows];
  __shared__ uint16_t s_cnt[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ uint16_t s_off[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ uint16_t s_sorted_k[CUDAPiecewiseLinearTreeTrainer::kChunkRows];

  const int f_idx = static_cast<int>(blockIdx.x);
  const int chunk = static_cast<int>(blockIdx.y);
  if (f_idx >= num_eval_feats || chunk >= num_chunks) return;

  const PLFeatureDesc desc = feat_descs[eval_feat_slots[f_idx]];
  const int64_t beg = static_cast<int64_t>(chunk) * static_cast<int64_t>(chunk_rows);
  const int64_t end = min(beg + static_cast<int64_t>(chunk_rows), static_cast<int64_t>(leaf_count));
  const int chunk_n = (end > beg) ? static_cast<int>(end - beg) : 0;

  // Build basis numeric column indices for this candidate feature.
  int basis_cols[kPLMaxBasisFeatures];
  int basis_len = 0;
  if (desc.is_categorical == 0u && desc.numeric_col >= 0) {
    bool already_in = false;
    for (int i = 0; i < num_ancestor; ++i) {
      if (ancestor_num_cols[i] == desc.numeric_col) {
        already_in = true;
        break;
      }
    }
    if (already_in) {
      const int start = (num_ancestor > max_basis) ? (num_ancestor - max_basis) : 0;
      for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
    } else {
      const int keep_ancestor = (max_basis > 1) ? (max_basis - 1) : 0;
      const int start = (num_ancestor > keep_ancestor) ? (num_ancestor - keep_ancestor) : 0;
      for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
      basis_cols[basis_len++] = desc.numeric_col;
    }
  } else {
    const int start = (num_ancestor > max_basis) ? (num_ancestor - max_basis) : 0;
    for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
  }
  const int dim = basis_len + 1;
  const int tri = PLTriSize(dim);
  const int stride = PLStrideForDim(dim);

  // Cooperative load of chunk rows into shared memory.
  const int tid = static_cast<int>(threadIdx.x);
  for (int k = tid; k < chunk_n; k += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
    const data_size_t row = indices[static_cast<int64_t>(leaf_begin) + beg + k];
    s_row[k] = row;
    s_bin[k] = PLLoadBin(desc, row);
    s_g[k] = gradients[row];
    s_h[k] = is_constant_hessian ? 1.0f : hessians[row];
  }
  const bool use_bucket = (desc.num_bin <= CUDAPiecewiseLinearTreeTrainer::kBlockSize);
  if (use_bucket) {
    s_cnt[tid] = 0u;
  }
  __syncthreads();

  if (use_bucket) {
    // Deterministic in-order bucketing in shared memory (<= 512 ops in L1 shared mem),
    // eliminating the O(num_bin * chunk_n) empty scan across bins.
    if (tid == 0) {
      for (int k = 0; k < chunk_n; ++k) {
        const uint32_t b = s_bin[k];
        if (b < static_cast<uint32_t>(desc.num_bin)) {
          s_cnt[b] = static_cast<uint16_t>(s_cnt[b] + 1u);
        }
      }
      uint16_t acc = 0u;
      for (int b = 0; b < desc.num_bin; ++b) {
        s_off[b] = acc;
        acc = static_cast<uint16_t>(acc + s_cnt[b]);
        s_cnt[b] = 0u;
      }
      for (int k = 0; k < chunk_n; ++k) {
        const uint32_t b = s_bin[k];
        if (b < static_cast<uint32_t>(desc.num_bin)) {
          const uint16_t pos = static_cast<uint16_t>(s_off[b] + s_cnt[b]);
          s_sorted_k[pos] = static_cast<uint16_t>(k);
          s_cnt[b] = static_cast<uint16_t>(s_cnt[b] + 1u);
        }
      }
    }
    __syncthreads();
  }

  double b_mean[kPLMaxBasisFeatures];
  double b_inv_std[kPLMaxBasisFeatures];
  for (int r = 0; r < basis_len; ++r) {
    const int col = basis_cols[r];
    b_mean[r] = num_mean[col];
    b_inv_std[r] = num_inv_std[col];
  }

  const size_t base_slot = (static_cast<size_t>(f_idx) * static_cast<size_t>(num_chunks) +
                            static_cast<size_t>(chunk)) *
                           static_cast<size_t>(max_bins);

  double z[kPLMaxDim];
  for (int b = tid; b < desc.num_bin; b += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
    double* out = chunk_hist + (base_slot + static_cast<size_t>(b)) * static_cast<size_t>(max_stride);
    // Zero full max_stride so multi-wave PLAccumulateWaveKernel never reads uninitialized padding.
    for (int s = 0; s < max_stride; ++s) out[s] = 0.0;
    if (use_bucket && s_cnt[b] == 0u) continue;
    double* xthx = out + 4;
    double* xtg = xthx + tri;

    const int p_beg = use_bucket ? static_cast<int>(s_off[b]) : 0;
    const int p_end = use_bucket ? static_cast<int>(s_off[b] + s_cnt[b]) : chunk_n;
    for (int p = p_beg; p < p_end; ++p) {
      const int k = use_bucket ? static_cast<int>(s_sorted_k[p]) : p;
      if (!use_bucket && s_bin[k] != static_cast<uint32_t>(b)) continue;
      const data_size_t row = s_row[k];
      const double g = static_cast<double>(s_g[k]);
      const double h = static_cast<double>(s_h[k]);
      out[0] += 1.0;
      out[1] += g;
      out[2] += h;
      bool fin = true;
      for (int r = 0; r < basis_len; ++r) {
        const int col = basis_cols[r];
        const double v = static_cast<double>(
            raw_data[static_cast<size_t>(col) * static_cast<size_t>(num_data_stride) + static_cast<size_t>(row)]);
        if (!isfinite(v)) {
          fin = false;
          break;
        }
        z[r] = (v - b_mean[r]) * b_inv_std[r];
      }
      if (!fin) continue;
      z[basis_len] = 1.0;
      out[3] += 1.0;
      int idx = 0;
      for (int r = 0; r < dim; ++r) {
        const double zr = z[r];
        xtg[r] += zr * g;
        const double zrh = zr * h;
        for (int c = r; c < dim; ++c) {
          xthx[idx++] += zrh * z[c];
        }
      }
    }
  }
}

// Accumulate a wave's chunk histograms into feat_hist deterministically (for large leaves).
__global__ void PLAccumulateWaveKernel(
    const int num_eval_feats,
    const int wave_chunks,
    const int max_bins,
    const int max_stride,
    const int* __restrict__ eval_feat_slots,
    const PLFeatureDesc* __restrict__ feat_descs,
    const double* __restrict__ chunk_hist,
    double* __restrict__ feat_hist) {
  const int f_idx = static_cast<int>(blockIdx.x);
  if (f_idx >= num_eval_feats) return;
  const PLFeatureDesc desc = feat_descs[eval_feat_slots[f_idx]];
  double* my_hist = feat_hist + static_cast<size_t>(f_idx) * static_cast<size_t>(max_bins) *
                                    static_cast<size_t>(max_stride);
  for (int b = static_cast<int>(threadIdx.x); b < desc.num_bin; b += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
    double* dst = my_hist + static_cast<size_t>(b) * static_cast<size_t>(max_stride);
    for (int c = 0; c < wave_chunks; ++c) {
      const size_t src_slot = (static_cast<size_t>(f_idx) * static_cast<size_t>(wave_chunks) +
                               static_cast<size_t>(c)) *
                              static_cast<size_t>(max_bins);
      const double* src = chunk_hist + (src_slot + static_cast<size_t>(b)) * static_cast<size_t>(max_stride);
      for (int s = 0; s < max_stride; ++s) dst[s] += src[s];
    }
  }
}

// Stage 2: Deterministic chunk reduction + parallel prefix scan + 256-thread parallel Cholesky split scan.
// Grid: num_eval_feats blocks, Block: 256 threads.
// Reuses block f_idx's exclusive slice of chunk_hist as prefix_buf after chunk reduction completes.
__global__ void PLReduceAndScanFeatureKernel(
    const int num_eval_feats,
    const int num_chunks,
    const bool already_reduced,
    const int max_bins,
    const int leaf_stride,
    const int* __restrict__ eval_feat_slots,
    const PLFeatureDesc* __restrict__ feat_descs,
    const int num_ancestor,
    const int max_basis,
    const int* __restrict__ ancestor_num_cols,
    const double* __restrict__ num_inv_std,
    const double parent_score,
    const int32_t min_data,
    const double min_hess,
    const double linear_lambda,
    const double lambda_l2,
    const double max_delta_step,
    const double min_gain,
    const double cat_smooth,
    const int max_cat_threshold,
    double* __restrict__ chunk_hist,
    double* __restrict__ feat_hist,
    PLSplitCandidate* __restrict__ out_cands,
    uint32_t* __restrict__ out_cat_sorted_bins) {
  __shared__ double s_inv_std[kPLMaxBasisFeatures];
  __shared__ double s_total[kPLMaxStats];
  __shared__ double s_best_gain[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ double s_best_lscore[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ double s_best_rscore[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ int s_best_idx[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ uint8_t s_best_dir[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  __shared__ int s_n_nonempty;
  __shared__ double s_eff_parent_score;

  const int f_idx = static_cast<int>(blockIdx.x);
  if (f_idx >= num_eval_feats) return;
  const int tid = static_cast<int>(threadIdx.x);

  const PLFeatureDesc desc = feat_descs[eval_feat_slots[f_idx]];
  int basis_cols[kPLMaxBasisFeatures];
  int basis_len = 0;
  bool evicted_ancestor = false;
  if (desc.is_categorical == 0u && desc.numeric_col >= 0) {
    bool already_in = false;
    for (int i = 0; i < num_ancestor; ++i) {
      if (ancestor_num_cols[i] == desc.numeric_col) {
        already_in = true;
        break;
      }
    }
    if (already_in) {
      const int start = (num_ancestor > max_basis) ? (num_ancestor - max_basis) : 0;
      for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
    } else {
      evicted_ancestor = (num_ancestor >= max_basis);
      const int keep_ancestor = (max_basis > 1) ? (max_basis - 1) : 0;
      const int start = (num_ancestor > keep_ancestor) ? (num_ancestor - keep_ancestor) : 0;
      for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
      basis_cols[basis_len++] = desc.numeric_col;
    }
  } else {
    const int start = (num_ancestor > max_basis) ? (num_ancestor - max_basis) : 0;
    for (int i = start; i < num_ancestor; ++i) basis_cols[basis_len++] = ancestor_num_cols[i];
  }
  const int dim = basis_len + 1;
  const int stride = PLStrideForDim(dim);

  if (tid < basis_len) {
    s_inv_std[tid] = num_inv_std[basis_cols[tid]];
  }

  // Parallel deterministic chunk sum per bin b (skipped when multi-wave already reduced into feat_hist).
  double* my_hist = feat_hist + static_cast<size_t>(f_idx) * static_cast<size_t>(max_bins) *
                                    static_cast<size_t>(leaf_stride);
  const int eff_chunks = (num_chunks > 0) ? num_chunks : 1;
  double* prefix_buf = chunk_hist + static_cast<size_t>(f_idx) * static_cast<size_t>(eff_chunks) *
                                        static_cast<size_t>(max_bins) * static_cast<size_t>(leaf_stride);
  if (!already_reduced) {
    for (int b = tid; b < desc.num_bin; b += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
      double* dst = my_hist + static_cast<size_t>(b) * static_cast<size_t>(leaf_stride);
      for (int s = 0; s < stride; ++s) dst[s] = 0.0;
      for (int c = 0; c < num_chunks; ++c) {
        const size_t src_slot = (static_cast<size_t>(f_idx) * static_cast<size_t>(num_chunks) +
                                 static_cast<size_t>(c)) *
                                static_cast<size_t>(max_bins);
        const double* src = chunk_hist + (src_slot + static_cast<size_t>(b)) * static_cast<size_t>(leaf_stride);
        for (int s = 0; s < stride; ++s) dst[s] += src[s];
      }
    }
  }
  __syncthreads();

  // Compute total_stats[0..stride-1] in parallel across stat entries.
  for (int s = tid; s < stride; s += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
    double tot = 0.0;
    for (int b = 0; b < desc.num_bin; ++b) {
      tot += my_hist[static_cast<size_t>(b) * static_cast<size_t>(leaf_stride) + static_cast<size_t>(s)];
    }
    s_total[s] = tot;
  }
  __syncthreads();

  if (tid == 0) {
    s_eff_parent_score =
        evicted_ancestor
            ? PLComputeSubBasisParentScore(dim, s_total, s_inv_std, linear_lambda, lambda_l2)
            : parent_score;
  }
  __syncthreads();
  const double eff_parent_score = s_eff_parent_score;

  double t_best_gain = -1e30;
  double t_best_lscore = 0.0;
  double t_best_rscore = 0.0;
  int t_best_idx = -1;
  uint8_t t_best_dir = 2u;  // numerical: 0=default_left=1, 1=default_left=0; cat: 0=from_left, 1=from_right

  if (desc.is_categorical == 0u) {
    const int missing_bin = (desc.missing_type != 0u) ? static_cast<int>(desc.missing_bin) : -1;
    // Include b = num_bin - 2 for MissingType::NaN so "all finite left, NaN right" is evaluated.
    const int max_thresh = desc.num_bin - 1;
    const bool has_missing =
        (missing_bin >= 0 && missing_bin < desc.num_bin &&
         my_hist[static_cast<size_t>(missing_bin) * static_cast<size_t>(leaf_stride)] > 0.5);
    const int num_dirs = has_missing ? 2 : 1;

    for (int dir = 0; dir < num_dirs; ++dir) {
      const uint8_t default_left = (dir == 0) ? 1u : 0u;
      // Parallel prefix sum across stat components s = 0 .. stride-1.
      for (int s = tid; s < stride; s += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
        double acc = (has_missing && default_left == 1u)
                         ? my_hist[static_cast<size_t>(missing_bin) * static_cast<size_t>(leaf_stride) +
                                   static_cast<size_t>(s)]
                         : 0.0;
        for (int b = 0; b < max_thresh; ++b) {
          if (b != missing_bin) {
            acc += my_hist[static_cast<size_t>(b) * static_cast<size_t>(leaf_stride) + static_cast<size_t>(s)];
          }
          prefix_buf[static_cast<size_t>(b) * static_cast<size_t>(leaf_stride) + static_cast<size_t>(s)] = acc;
        }
      }
      __syncthreads();

      // All 256 threads evaluate Cholesky split gains across bins b in parallel!
      for (int b = tid; b < max_thresh; b += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
        const double* left_ptr = prefix_buf + static_cast<size_t>(b) * static_cast<size_t>(leaf_stride);
        const int32_t lc = static_cast<int32_t>(left_ptr[0] + 0.5);
        const int32_t rc = static_cast<int32_t>(s_total[0] + 0.5) - lc;
        if (lc < min_data || rc < min_data) continue;
        const double lh = left_ptr[2];
        const double rh = s_total[2] - lh;
        if (lh < min_hess || rh < min_hess) continue;
        const double sc_l = PLComputeLeafScore(dim, left_ptr, s_inv_std, linear_lambda, lambda_l2);
        const double sc_r = PLComputeLeafScoreDiff(dim, s_total, left_ptr, s_inv_std, linear_lambda, lambda_l2);
        const double gain = sc_l + sc_r - eff_parent_score;
        if (gain > min_gain && (t_best_idx < 0 || gain > t_best_gain)) {
          t_best_gain = gain;
          t_best_lscore = sc_l;
          t_best_rscore = sc_r;
          t_best_idx = b;
          t_best_dir = static_cast<uint8_t>(dir);
        }
      }
      __syncthreads();
    }
  } else {
    // Categorical split: exclude bin 0 (reserved for NaN/negative/unseen/OOV, BinToValue(0) == -1)
    // so bin 0 always routes right in both training and raw prediction, matching LightGBM semantics.
    uint32_t* sorted_bins = out_cat_sorted_bins + static_cast<size_t>(f_idx) * static_cast<size_t>(max_bins);
    if (tid == 0) {
      int n_valid = 0;
      for (int b = 1; b < desc.num_bin; ++b) {
        const double* bs = my_hist + static_cast<size_t>(b) * static_cast<size_t>(leaf_stride);
        if (bs[0] > 0.5) {
          const double key = bs[1] / (bs[2] + cat_smooth);
          int ins = n_valid;
          while (ins > 0) {
            const uint32_t prev_b = sorted_bins[ins - 1];
            const double* ps = my_hist + static_cast<size_t>(prev_b) * static_cast<size_t>(leaf_stride);
            const double prev_key = ps[1] / (ps[2] + cat_smooth);
            if (prev_key > key) {
              sorted_bins[ins] = prev_b;
              --ins;
            } else {
              break;
            }
          }
          sorted_bins[ins] = static_cast<uint32_t>(b);
          ++n_valid;
        }
      }
      s_n_nonempty = n_valid;
    }
    __syncthreads();

    const int n_valid = s_n_nonempty;
    const bool has_bin0 = (my_hist[0] > 0.5);
    const int raw_max_k = has_bin0 ? n_valid : ((n_valid > 0) ? (n_valid - 1) : 0);
    const int max_k = (raw_max_k < max_cat_threshold) ? raw_max_k : max_cat_threshold;
    if (max_k >= 1) {
      for (int dir = 0; dir < 2; ++dir) {
        // Parallel prefix sum along sorted_bins from left (dir=0) or right (dir=1).
        for (int s = tid; s < stride; s += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
          double acc = 0.0;
          for (int k = 0; k < max_k; ++k) {
            const uint32_t b = (dir == 0) ? sorted_bins[k] : sorted_bins[n_valid - 1 - k];
            acc += my_hist[static_cast<size_t>(b) * static_cast<size_t>(leaf_stride) + static_cast<size_t>(s)];
            prefix_buf[static_cast<size_t>(k) * static_cast<size_t>(leaf_stride) + static_cast<size_t>(s)] = acc;
          }
        }
        __syncthreads();

        for (int k = tid; k < max_k; k += CUDAPiecewiseLinearTreeTrainer::kBlockSize) {
          const double* left_ptr = prefix_buf + static_cast<size_t>(k) * static_cast<size_t>(leaf_stride);
          const int32_t lc = static_cast<int32_t>(left_ptr[0] + 0.5);
          const int32_t rc = static_cast<int32_t>(s_total[0] + 0.5) - lc;
          if (lc < min_data || rc < min_data) continue;
          const double lh = left_ptr[2];
          const double rh = s_total[2] - lh;
          if (lh < min_hess || rh < min_hess) continue;
          const double sc_l = PLComputeLeafScore(dim, left_ptr, s_inv_std, linear_lambda, lambda_l2);
          const double sc_r = PLComputeLeafScoreDiff(dim, s_total, left_ptr, s_inv_std, linear_lambda, lambda_l2);
          const double gain = sc_l + sc_r - eff_parent_score;
          if (gain > min_gain && (t_best_idx < 0 || gain > t_best_gain)) {
            t_best_gain = gain;
            t_best_lscore = sc_l;
            t_best_rscore = sc_r;
            t_best_idx = k;
            t_best_dir = static_cast<uint8_t>(dir);
          }
        }
        __syncthreads();
      }
    }
  }

  s_best_gain[tid] = t_best_gain;
  s_best_lscore[tid] = t_best_lscore;
  s_best_rscore[tid] = t_best_rscore;
  s_best_idx[tid] = t_best_idx;
  s_best_dir[tid] = t_best_dir;
  __syncthreads();

  if (tid != 0) return;

  // Exact deterministic tie-breaking matching sequential (dir, idx) scan on CPU.
  int win_idx = -1;
  int win_t = -1;
  uint8_t win_dir = 2u;
  double win_gain = -1e30;
  for (int t = 0; t < CUDAPiecewiseLinearTreeTrainer::kBlockSize; ++t) {
    const int idx = s_best_idx[t];
    if (idx < 0) continue;
    const double g = s_best_gain[t];
    const uint8_t d = s_best_dir[t];
    if (win_idx < 0 || g > win_gain ||
        (g == win_gain && (d < win_dir || (d == win_dir && idx < win_idx)))) {
      win_gain = g;
      win_idx = idx;
      win_dir = d;
      win_t = t;
    }
  }

  PLSplitCandidate best;
  best.inner_feature = desc.inner_feature;
  best.is_categorical = desc.is_categorical;
  if (win_idx >= 0) {
    // Recompute exact left/right g, h, cnt for the winning split directly from my_hist.
    double lg = 0.0, lh = 0.0, lcnt = 0.0;
    if (desc.is_categorical == 0u) {
      const int missing_bin = (desc.missing_type != 0u) ? static_cast<int>(desc.missing_bin) : -1;
      const bool has_missing =
          (missing_bin >= 0 && missing_bin < desc.num_bin &&
           my_hist[static_cast<size_t>(missing_bin) * static_cast<size_t>(leaf_stride)] > 0.5);
      const uint8_t default_left = (win_dir == 0u) ? 1u : 0u;
      if (has_missing && default_left == 1u) {
        const double* ms = my_hist + static_cast<size_t>(missing_bin) * static_cast<size_t>(leaf_stride);
        lcnt += ms[0];
        lg += ms[1];
        lh += ms[2];
      }
      for (int b = 0; b <= win_idx; ++b) {
        if (b == missing_bin) continue;
        const double* bs = my_hist + static_cast<size_t>(b) * static_cast<size_t>(leaf_stride);
        lcnt += bs[0];
        lg += bs[1];
        lh += bs[2];
      }
      best.threshold_bin = static_cast<uint32_t>(win_idx);
      best.default_left = default_left;
    } else {
      uint32_t* sorted_bins = out_cat_sorted_bins + static_cast<size_t>(f_idx) * static_cast<size_t>(max_bins);
      const int n_valid = s_n_nonempty;
      if (win_dir == 1u) {
        // Reverse sorted_bins[0..n_valid-1] in place so [0..win_idx] holds the exact left subset.
        for (int i = 0; i < n_valid / 2; ++i) {
          const uint32_t tmp = sorted_bins[i];
          sorted_bins[i] = sorted_bins[n_valid - 1 - i];
          sorted_bins[n_valid - 1 - i] = tmp;
        }
      }
      for (int k = 0; k <= win_idx; ++k) {
        const double* bs = my_hist + static_cast<size_t>(sorted_bins[k]) * static_cast<size_t>(leaf_stride);
        lcnt += bs[0];
        lg += bs[1];
        lh += bs[2];
      }
      best.cat_num_left = win_idx + 1;
      best.cat_from_right = win_dir;
      best.default_left = 0u;
    }
    const int32_t lc = static_cast<int32_t>(lcnt + 0.5);
    const int32_t rc = static_cast<int32_t>(s_total[0] + 0.5) - lc;
    const double rg = s_total[1] - lg;
    const double rh = s_total[2] - lh;
    best.gain = win_gain;
    best.left_g = lg;
    best.left_h = lh;
    best.right_g = rg;
    best.right_h = rh;
    best.left_out = PLConstantLeafOutput(lg, lh, lambda_l2, max_delta_step);
    best.right_out = PLConstantLeafOutput(rg, rh, lambda_l2, max_delta_step);
    best.left_score = s_best_lscore[win_t];
    best.right_score = s_best_rscore[win_t];
    best.left_cnt = lc;
    best.right_cnt = rc;
    best.valid = 1u;
  }

  out_cands[f_idx] = best;
}

template <bool IS_CAT>
__global__ void PLPartitionCountKernel(const data_size_t* __restrict__ indices,
                                       const data_size_t begin,
                                       const data_size_t count,
                                       const PLFeatureDesc desc,
                                       const uint32_t threshold_bin,
                                       const uint8_t default_left,
                                       const uint32_t* __restrict__ cat_bitset_inner,
                                       const int bitset_words,
                                       uint32_t* __restrict__ block_left_counts) {
  __shared__ uint32_t s_cnt[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t pos = static_cast<int64_t>(blockIdx.x) * CUDAPiecewiseLinearTreeTrainer::kBlockSize + tid;
  uint32_t is_left = 0u;
  if (pos < static_cast<int64_t>(count)) {
    const data_size_t row = indices[static_cast<int64_t>(begin) + pos];
    const uint32_t bin = PLLoadBin(desc, row);
    is_left = IS_CAT ? (PLBinGoesLeftCat(bin, cat_bitset_inner, bitset_words) ? 1u : 0u)
                     : (PLBinGoesLeftNum(bin, desc, threshold_bin, default_left) ? 1u : 0u);
  }
  s_cnt[tid] = is_left;
  __syncthreads();
  for (int off = CUDAPiecewiseLinearTreeTrainer::kBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_cnt[tid] += s_cnt[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    block_left_counts[blockIdx.x] = s_cnt[0];
  }
}

__global__ void PLPrefixSumBlocksKernel(const uint32_t* __restrict__ block_left_counts,
                                        const int num_blocks,
                                        uint32_t* __restrict__ block_left_offsets,
                                        uint32_t* __restrict__ total_left) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t acc = 0u;
    for (int b = 0; b < num_blocks; ++b) {
      block_left_offsets[b] = acc;
      acc += block_left_counts[b];
    }
    *total_left = acc;
  }
}

template <bool IS_CAT>
__global__ void PLPartitionScatterKernel(const data_size_t* __restrict__ indices,
                                         const data_size_t begin,
                                         const data_size_t count,
                                         const PLFeatureDesc desc,
                                         const uint32_t threshold_bin,
                                         const uint8_t default_left,
                                         const uint32_t* __restrict__ cat_bitset_inner,
                                         const int bitset_words,
                                         const uint32_t* __restrict__ block_left_offsets,
                                         const uint32_t* __restrict__ total_left_ptr,
                                         data_size_t* __restrict__ out_tmp) {
  __shared__ uint32_t s_scan[CUDAPiecewiseLinearTreeTrainer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t block_base = static_cast<int64_t>(blockIdx.x) * CUDAPiecewiseLinearTreeTrainer::kBlockSize;
  const int64_t pos = block_base + tid;
  data_size_t row = 0;
  uint32_t is_left = 0u;
  const bool valid = (pos < static_cast<int64_t>(count));
  if (valid) {
    row = indices[static_cast<int64_t>(begin) + pos];
    const uint32_t bin = PLLoadBin(desc, row);
    is_left = IS_CAT ? (PLBinGoesLeftCat(bin, cat_bitset_inner, bitset_words) ? 1u : 0u)
                     : (PLBinGoesLeftNum(bin, desc, threshold_bin, default_left) ? 1u : 0u);
  }
  s_scan[tid] = is_left;
  __syncthreads();
  for (int off = 1; off < CUDAPiecewiseLinearTreeTrainer::kBlockSize; off <<= 1) {
    const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
    __syncthreads();
    s_scan[tid] += add;
    __syncthreads();
  }
  if (valid) {
    const uint32_t local_left_rank = s_scan[tid] - is_left;
    const uint32_t base_left = block_left_offsets[blockIdx.x];
    if (is_left) {
      out_tmp[base_left + local_left_rank] = row;
    } else {
      const uint32_t total_left = *total_left_ptr;
      const uint32_t local_right_rank = static_cast<uint32_t>(tid) - local_left_rank;
      const uint32_t base_right = static_cast<uint32_t>(block_base) - base_left;
      out_tmp[total_left + base_right + local_right_rank] = row;
    }
  }
}

__global__ void PLCopySliceKernel(const data_size_t* __restrict__ src,
                                  data_size_t* __restrict__ dst,
                                  const data_size_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  if (idx < static_cast<int64_t>(count)) {
    dst[idx] = src[idx];
  }
}

__global__ void PLWriteLeafMapRangeKernel(const data_size_t* __restrict__ indices,
                                          const data_size_t count,
                                          const int leaf_id,
                                          int* __restrict__ data_index_to_leaf_index) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  if (idx < static_cast<int64_t>(count)) {
    data_index_to_leaf_index[indices[idx]] = leaf_id;
  }
}

}  // namespace

void CUDAPiecewiseLinearTreeTrainer::EnsureFeatureStats(
    const Dataset* train_data,
    const std::vector<int>& inner_to_numeric_col,
    cudaStream_t stream
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
    ) {
  const int num_numeric = train_data->num_numeric_features();
  const int n_feats = train_data->num_features();
  const data_size_t n_rows = train_data->num_data();
#ifdef USE_NCCL
  const bool nccl_active = (nccl_comm != nullptr);
#else
  const bool nccl_active = false;
#endif
  const bool local_cache_hit =
      (cached_ds_ == train_data && cached_version_ == train_data->field_version() &&
       cached_num_data_ == n_rows && cached_num_features_ == n_feats &&
       cached_num_numeric_ == num_numeric && cached_nccl_active_ == nccl_active &&
       static_cast<int>(host_num_mean_.size()) == std::max(1, num_numeric));
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    double refresh_flag = local_cache_hit ? 0.0 : 1.0;
    if (d_nccl_stats_buf_.Size() < 1) {
      d_nccl_stats_buf_.ResizeDiscard(1);
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData(), &refresh_flag,
                                         sizeof(double), cudaMemcpyHostToDevice, stream));
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly(), d_nccl_stats_buf_.RawData(),
                          1, ncclFloat64, ncclMax, nccl_comm, stream);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&refresh_flag, d_nccl_stats_buf_.RawDataReadOnly(),
                                         sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    if (refresh_flag == 0.0) {
      return;
    }
  }
  if (nccl_comm == nullptr && local_cache_hit) {
    return;
  }
#else
  if (local_cache_hit) {
    return;
  }
#endif
  host_num_mean_.assign(static_cast<size_t>(std::max(1, num_numeric)), 0.0);
  host_num_inv_std_.assign(static_cast<size_t>(std::max(1, num_numeric)), 1.0);

  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;
  bool nccl_stats_done = false;
#ifdef USE_NCCL
  if (nccl_comm != nullptr && num_numeric > 0) {
    nccl_stats_done = true;
    std::vector<double> h_min(static_cast<size_t>(num_numeric), std::numeric_limits<double>::infinity());
    std::vector<double> h_max(static_cast<size_t>(num_numeric), -std::numeric_limits<double>::infinity());
    std::vector<double> h_cnt(static_cast<size_t>(num_numeric), 0.0);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int f = 0; f < n_feats; ++f) {
      const int num_col = inner_to_numeric_col[static_cast<size_t>(f)];
      if (num_col < 0) continue;
      const float* raw = train_data->raw_index(f);
      double v_min = std::numeric_limits<double>::infinity();
      double v_max = -std::numeric_limits<double>::infinity();
      int64_t cnt = 0;
      for (data_size_t i = 0; i < n_rows; ++i) {
        const double v = static_cast<double>(raw[i]);
        if (!std::isfinite(v)) continue;
        if (v < v_min) v_min = v;
        if (v > v_max) v_max = v;
        ++cnt;
      }
      h_min[static_cast<size_t>(num_col)] = v_min;
      h_max[static_cast<size_t>(num_col)] = v_max;
      h_cnt[static_cast<size_t>(num_col)] = static_cast<double>(cnt);
    }
    const size_t n_num = static_cast<size_t>(num_numeric);
    if (d_nccl_stats_buf_.Size() < 3 * n_num) {
      d_nccl_stats_buf_.ResizeDiscard(3 * n_num);
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData(), h_min.data(),
                                         n_num * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData() + n_num, h_max.data(),
                                         n_num * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData() + 2 * n_num, h_cnt.data(),
                                         n_num * sizeof(double), cudaMemcpyHostToDevice, stream));
    NCCLGroupStart();
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly(), d_nccl_stats_buf_.RawData(),
                          n_num, ncclFloat64, ncclMin, nccl_comm, stream);
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly() + n_num, d_nccl_stats_buf_.RawData() + n_num,
                          n_num, ncclFloat64, ncclMax, nccl_comm, stream);
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly() + 2 * n_num, d_nccl_stats_buf_.RawData() + 2 * n_num,
                          n_num, ncclFloat64, ncclSum, nccl_comm, stream);
    NCCLGroupEnd();
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_min.data(), d_nccl_stats_buf_.RawDataReadOnly(),
                                         n_num * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_max.data(), d_nccl_stats_buf_.RawDataReadOnly() + n_num,
                                         n_num * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_cnt.data(), d_nccl_stats_buf_.RawDataReadOnly() + 2 * n_num,
                                         n_num * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

    std::vector<double> h_ref(n_num, 0.0);
    std::vector<double> h_sum_d(n_num, 0.0);
    for (size_t c = 0; c < n_num; ++c) {
      if (h_cnt[c] >= 2.0 && std::isfinite(h_min[c]) && std::isfinite(h_max[c])) {
        h_ref[c] = 0.5 * h_min[c] + 0.5 * h_max[c];
      }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int f = 0; f < n_feats; ++f) {
      const int num_col = inner_to_numeric_col[static_cast<size_t>(f)];
      if (num_col < 0 || h_cnt[static_cast<size_t>(num_col)] < 2.0) continue;
      const float* raw = train_data->raw_index(f);
      const double v_ref = h_ref[static_cast<size_t>(num_col)];
      double sum_d = 0.0;
      for (data_size_t i = 0; i < n_rows; ++i) {
        const double v = static_cast<double>(raw[i]);
        if (std::isfinite(v)) sum_d += (v - v_ref);
      }
      h_sum_d[static_cast<size_t>(num_col)] = sum_d;
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData(), h_sum_d.data(),
                                         n_num * sizeof(double), cudaMemcpyHostToDevice, stream));
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly(), d_nccl_stats_buf_.RawData(),
                          n_num, ncclFloat64, ncclSum, nccl_comm, stream);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_sum_d.data(), d_nccl_stats_buf_.RawDataReadOnly(),
                                         n_num * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

    for (size_t c = 0; c < n_num; ++c) {
      if (h_cnt[c] >= 2.0) {
        host_num_mean_[c] = h_ref[c] + h_sum_d[c] / h_cnt[c];
      }
    }
    std::vector<double> h_var(n_num, 0.0);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int f = 0; f < n_feats; ++f) {
      const int num_col = inner_to_numeric_col[static_cast<size_t>(f)];
      if (num_col < 0 || h_cnt[static_cast<size_t>(num_col)] < 2.0) continue;
      const float* raw = train_data->raw_index(f);
      const double mean = host_num_mean_[static_cast<size_t>(num_col)];
      double var_acc = 0.0;
      for (data_size_t i = 0; i < n_rows; ++i) {
        const double v = static_cast<double>(raw[i]);
        if (std::isfinite(v)) {
          const double d = v - mean;
          var_acc += d * d;
        }
      }
      h_var[static_cast<size_t>(num_col)] = var_acc;
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_nccl_stats_buf_.RawData(), h_var.data(),
                                         n_num * sizeof(double), cudaMemcpyHostToDevice, stream));
    NCCLAllReduce<double>(d_nccl_stats_buf_.RawDataReadOnly(), d_nccl_stats_buf_.RawData(),
                          n_num, ncclFloat64, ncclSum, nccl_comm, stream);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_var.data(), d_nccl_stats_buf_.RawDataReadOnly(),
                                         n_num * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    for (size_t c = 0; c < n_num; ++c) {
      if (h_cnt[c] >= 2.0) {
        const double std_v = std::sqrt(std::max<double>(0.0, h_var[c] / h_cnt[c]));
        const double scale = std::max<double>(1.0, std::max<double>(std::fabs(h_min[c]), std::fabs(h_max[c])));
        host_num_inv_std_[c] =
            (std_v > 1e-12 * scale && std::isfinite(std_v)) ? (1.0 / std_v) : 1.0;
      }
    }
  }
#endif  // USE_NCCL
  if (!nccl_stats_done) {
    (void)stream;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int f = 0; f < n_feats; ++f) {
      const int num_col = inner_to_numeric_col[static_cast<size_t>(f)];
      if (num_col < 0) continue;
      const float* raw = train_data->raw_index(f);
      double v_min = std::numeric_limits<double>::infinity();
      double v_max = -std::numeric_limits<double>::infinity();
      double v_ref = 0.0;
      int64_t cnt = 0;
      for (data_size_t i = 0; i < n_rows; ++i) {
        const double v = static_cast<double>(raw[i]);
        if (!std::isfinite(v)) continue;
        if (cnt == 0) v_ref = v;
        if (v < v_min) v_min = v;
        if (v > v_max) v_max = v;
        ++cnt;
      }
      if (cnt >= 2) {
        double sum_d = 0.0;
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          if (std::isfinite(v)) sum_d += (v - v_ref);
        }
        const double mean = v_ref + sum_d / static_cast<double>(cnt);
        double var_acc = 0.0;
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          if (std::isfinite(v)) {
            const double d = v - mean;
            var_acc += d * d;
          }
        }
        const double std_v = std::sqrt(std::max<double>(0.0, var_acc / static_cast<double>(cnt)));
        const double scale = std::max<double>(1.0, std::max<double>(std::fabs(v_min), std::fabs(v_max)));
        host_num_mean_[static_cast<size_t>(num_col)] = mean;
        host_num_inv_std_[static_cast<size_t>(num_col)] =
            (std_v > 1e-12 * scale && std::isfinite(std_v)) ? (1.0 / std_v) : 1.0;
      }
    }
  }

  d_num_mean_.InitFromHostVector(host_num_mean_);
  d_num_inv_std_.InitFromHostVector(host_num_inv_std_);
  cached_ds_ = train_data;
  cached_version_ = train_data->field_version();
  cached_num_data_ = n_rows;
  cached_num_features_ = n_feats;
  cached_num_numeric_ = num_numeric;
  cached_nccl_active_ = nccl_active;
}

void CUDAPiecewiseLinearTreeTrainer::Train(
    const Dataset* train_data,
    const CUDAColumnData* column_data,
    const float* cuda_raw_data,
    const std::vector<int>& inner_to_numeric_col,
    const Config* config,
    ColSampler* col_sampler,
    const score_t* gradients,
    const score_t* hessians,
    bool is_constant_hessian,
    const data_size_t* used_indices,
    data_size_t num_used_data,
    CUDATree* tree,
    int* cuda_data_index_to_leaf_index,
    data_size_t* out_cuda_data_indices,
    data_size_t* out_cuda_leaf_starts,
    data_size_t* out_cuda_leaf_ends,
    data_size_t* out_cuda_leaf_counts,
    std::vector<data_size_t>* out_leaf_starts,
    std::vector<data_size_t>* out_leaf_counts,
    cudaStream_t stream,
    FeatureParallelMergeState* fp_merge_state,
    const int fp_rank,
    const int fp_num_ranks
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
    ) {
  if (!train_data->has_raw()) {
    Log::Fatal("linear_split_gain=true requires a Dataset constructed with linear_tree=true.");
  }
  CHECK_NOTNULL(column_data);
#ifdef USE_NCCL
  EnsureFeatureStats(train_data, inner_to_numeric_col, stream, nccl_comm);
#else
  EnsureFeatureStats(train_data, inner_to_numeric_col, stream);
#endif

  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  const int max_leaves = config->num_leaves;
  const int max_depth = config->max_depth;
  const int max_basis = std::max(1, std::min(kPLMaxBasisFeatures, config->linear_pl_max_features));
  const int32_t min_data = static_cast<int32_t>(std::max(1, config->min_data_in_leaf));
  const double min_hess = config->min_sum_hessian_in_leaf;
  const double linear_lambda = config->linear_lambda;
  const double lambda_l2 = config->lambda_l2;
  const double max_delta_step = config->max_delta_step;
  const double min_gain = config->min_gain_to_split;
  const double cat_smooth = config->cat_smooth;
  const int max_cat_threshold = std::max(1, config->max_cat_threshold);

  // Build PLFeatureDesc list for all active by-tree features.
  const auto& bytree_mask = col_sampler->is_feature_used_bytree();
  std::vector<PLFeatureDesc> feat_descs;
  std::vector<int> inner_to_slot(static_cast<size_t>(num_features), -1);
  int max_bins = 2;
  for (int f = 0; f < num_features; ++f) {
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) continue;
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->num_bin() < 2) continue;
    const int col = column_data->feature_to_column(f);
    const uint8_t* col_ptr = nullptr;
    uint8_t bit_type = 8u;
    int stride = 0;
    uint8_t shift = 0u;
    if (column_data->packed_column_view_active() && !column_data->column_is_sparse(col) &&
        column_data->packed_column_data(col) != nullptr) {
      col_ptr = column_data->packed_column_data(col);
      bit_type = column_data->packed_column_bit_type(col);
      stride = column_data->packed_column_stride(col);
      shift = column_data->packed_column_shift(col);
    } else {
      col_ptr = column_data->GetColumnData(col);
      bit_type = column_data->column_bit_type(col);
    }
    if (col_ptr == nullptr) {
      col_ptr = column_data->OriginalColumnPointer(col);
      bit_type = column_data->original_column_bit_type(col);
      stride = 0;
      shift = 0u;
    }
    if (col_ptr == nullptr) {
      Log::Fatal("linear_split_gain on CUDA: missing device column buffer for feature %d (col %d).", f, col);
    }

    PLFeatureDesc d;
    d.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_ptr));
    d.bit_type = bit_type;
    d.col_stride = stride;
    d.col_shift = shift;
    d.min_bin = column_data->feature_min_bin(f);
    d.max_bin = column_data->feature_max_bin(f);
    d.delta = column_data->feature_offset(f) - d.min_bin;
    d.most_freq_bin = column_data->feature_most_freq_bin(f);
    d.num_bin = bm->num_bin();
    d.inner_feature = f;
    d.real_feature = train_data->RealFeatureIndex(f);
    d.is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
    d.numeric_col = inner_to_numeric_col[static_cast<size_t>(f)];
    const MissingType mtype = bm->missing_type();
    if (mtype == MissingType::NaN) {
      d.missing_type = 2u;
      d.missing_bin = static_cast<uint32_t>(d.num_bin - 1);
    } else if (mtype == MissingType::Zero) {
      d.missing_type = 1u;
      d.missing_bin = bm->GetDefaultBin();
    } else {
      d.missing_type = 0u;
      d.missing_bin = 0u;
    }
    max_bins = std::max(max_bins, d.num_bin);
    inner_to_slot[static_cast<size_t>(f)] = static_cast<int>(feat_descs.size());
    feat_descs.push_back(d);
  }

  // Initialize root row indices on GPU.
  if (d_indices_.Size() < static_cast<size_t>(std::max<data_size_t>(1, num_used_data))) {
    d_indices_.ResizeDiscard(static_cast<size_t>(std::max<data_size_t>(1, num_used_data)));
    d_indices_tmp_.ResizeDiscard(static_cast<size_t>(std::max<data_size_t>(1, num_used_data)));
  }
  const int init_blocks = CUDABlockCount(num_used_data, kBlockSize);
  if (num_used_data > 0) {
    PLInitRootIndicesKernel<<<init_blocks, kBlockSize, 0, stream>>>(
        used_indices, num_used_data, d_indices_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  // Compute root sum_g, sum_h via parent-stats kernel (0 ancestors -> dim=1).
  const int root_chunks = std::max(1, static_cast<int>((static_cast<int64_t>(num_used_data) + kChunkRows - 1) / kChunkRows));
  const int max_dim = max_basis + 1;
  const int max_stride = PLStrideForDim(max_dim);
  if (d_parent_partials_.Size() < static_cast<size_t>(root_chunks) * static_cast<size_t>(max_stride)) {
    d_parent_partials_.ResizeDiscard(static_cast<size_t>(root_chunks) * static_cast<size_t>(max_stride));
  }
  if (d_parent_stats_.Size() < static_cast<size_t>(max_stride)) {
    d_parent_stats_.ResizeDiscard(static_cast<size_t>(max_stride));
  }
  if (d_ancestor_num_cols_.Size() < static_cast<size_t>(max_basis)) {
    d_ancestor_num_cols_.ResizeDiscard(static_cast<size_t>(max_basis));
  }

  double root_stats_h[4] = {0.0, 0.0, 0.0, 0.0};
  if (num_used_data > 0) {
    const int s1 = PLStrideForDim(1);
    PLParentStatsChunkKernel<<<root_chunks, 1, 0, stream>>>(
        d_indices_.RawDataReadOnly(), 0, num_used_data, kChunkRows, 0,
        d_ancestor_num_cols_.RawDataReadOnly(), cuda_raw_data, num_data,
        d_num_mean_.RawDataReadOnly(), d_num_inv_std_.RawDataReadOnly(),
        gradients, hessians, is_constant_hessian, d_parent_partials_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    PLReduceParentStatsKernel<<<1, s1, 0, stream>>>(
        root_chunks, s1, d_parent_partials_.RawDataReadOnly(), d_parent_stats_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_parent_stats_.RawData(), 0, 4 * sizeof(double), stream));
  }
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<double>(d_parent_stats_.RawDataReadOnly(), d_parent_stats_.RawData(),
                          4, ncclFloat64, ncclSum, nccl_comm, stream);
  }
#endif
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(root_stats_h, d_parent_stats_.RawDataReadOnly(),
                                       4 * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

  const data_size_t global_root_cnt = static_cast<data_size_t>(root_stats_h[0] + 0.5);
  const double root_g = root_stats_h[1];
  const double root_h = root_stats_h[2];
  const double root_out = PLConstantLeafOutput(root_g, root_h, lambda_l2, max_delta_step);
  static_cast<Tree*>(tree)->AsConstantTree(root_out, global_root_cnt);
  tree->SetIsLinear(true);

  struct GPULeafState {
    data_size_t begin = 0;
    data_size_t count = 0;
    data_size_t global_count = 0;
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double parent_score = 0.0;
    std::vector<int> ancestor_num_cols;
    PLSplitCandidate best;
    std::vector<uint32_t> best_cat_bins;
  };

  std::vector<GPULeafState> leaves(1);
  leaves[0].begin = 0;
  leaves[0].count = num_used_data;
  leaves[0].global_count = global_root_cnt;
  leaves[0].depth = 0;
  leaves[0].sum_g = root_g;
  leaves[0].sum_h = root_h;
  leaves[0].parent_score = PLConstantLeafScore(root_g, root_h, lambda_l2);

  std::vector<CUDATreeHostSplit> host_splits;

  if (!feat_descs.empty() && static_cast<int64_t>(global_root_cnt) >= 2LL * static_cast<int64_t>(min_data) && max_leaves > 1) {
    const int num_all_slots = static_cast<int>(feat_descs.size());
    if (d_feat_descs_.Size() < static_cast<size_t>(num_all_slots)) {
      d_feat_descs_.ResizeDiscard(static_cast<size_t>(num_all_slots));
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        d_feat_descs_.RawData(), feat_descs.data(),
        static_cast<size_t>(num_all_slots) * sizeof(PLFeatureDesc),
        cudaMemcpyHostToDevice, stream));
    std::vector<int> all_slots(static_cast<size_t>(num_all_slots));
    for (int i = 0; i < num_all_slots; ++i) all_slots[static_cast<size_t>(i)] = i;

    // Strictly cap combined d_feat_hist_ + d_chunk_hist_ VRAM <= 512 MiB by batching
    // features on wide/high-bin datasets and batching row chunks in multi-wave passes.
    constexpr size_t kMaxHistBytes = static_cast<size_t>(512) * 1024 * 1024;
    const size_t bytes_per_feat_1slot =
        static_cast<size_t>(max_bins) * static_cast<size_t>(max_stride) * sizeof(double);
    const size_t min_bytes_per_feat = std::max<size_t>(1, 2 * bytes_per_feat_1slot);
    const int max_feats_per_batch = std::max(
        1, std::min(num_all_slots, static_cast<int>(kMaxHistBytes / min_bytes_per_feat)));
    const int max_chunks = std::max(1, std::min(64, static_cast<int>((static_cast<int64_t>(num_used_data) + kChunkRows - 1) / kChunkRows)));
    const size_t feat_hist_bytes = static_cast<size_t>(max_feats_per_batch) * bytes_per_feat_1slot;
    const size_t remaining_chunk_bytes =
        (kMaxHistBytes > feat_hist_bytes) ? (kMaxHistBytes - feat_hist_bytes) : feat_hist_bytes;
    const int vram_max_chunks = std::max(
        1, static_cast<int>(remaining_chunk_bytes / std::max<size_t>(1, feat_hist_bytes)));
    const int eff_max_chunks = std::min(max_chunks, vram_max_chunks);

    const size_t feat_hist_elems = static_cast<size_t>(max_feats_per_batch) * static_cast<size_t>(max_bins) *
                                   static_cast<size_t>(max_stride);
    const size_t chunk_hist_elems = static_cast<size_t>(max_feats_per_batch) * static_cast<size_t>(eff_max_chunks) *
                                    static_cast<size_t>(max_bins) * static_cast<size_t>(max_stride);
    if (d_feat_hist_.Size() < feat_hist_elems) {
      d_feat_hist_.ResizeDiscard(feat_hist_elems);
    }
    if (d_chunk_hist_.Size() < chunk_hist_elems) {
      d_chunk_hist_.ResizeDiscard(chunk_hist_elems);
    }
    if (d_cand_splits_.Size() < static_cast<size_t>(max_feats_per_batch)) {
      d_cand_splits_.ResizeDiscard(static_cast<size_t>(max_feats_per_batch));
    }
    if (d_cat_sorted_bins_.Size() < static_cast<size_t>(max_feats_per_batch) * static_cast<size_t>(max_bins)) {
      d_cat_sorted_bins_.ResizeDiscard(static_cast<size_t>(max_feats_per_batch) * static_cast<size_t>(max_bins));
    }
    if (d_eval_feat_slots_.Size() < static_cast<size_t>(max_feats_per_batch)) {
      d_eval_feat_slots_.ResizeDiscard(static_cast<size_t>(max_feats_per_batch));
    }

    const int max_part_blocks = CUDABlockCount(num_used_data, kBlockSize);
    if (d_block_left_counts_.Size() < static_cast<size_t>(max_part_blocks)) {
      d_block_left_counts_.ResizeDiscard(static_cast<size_t>(max_part_blocks));
      d_block_left_offsets_.ResizeDiscard(static_cast<size_t>(max_part_blocks));
    }
    if (d_total_left_.Size() < 1) d_total_left_.ResizeDiscard(1);

    auto evaluate_leaf = [&](int leaf_id) {
      auto& st = leaves[static_cast<size_t>(leaf_id)];
      st.best = PLSplitCandidate{};
      st.best_cat_bins.clear();
      if (static_cast<int64_t>(st.global_count) < 2LL * static_cast<int64_t>(min_data)) return;
      if (max_depth > 0 && st.depth >= max_depth) return;
      if (st.sum_h < 2.0 * min_hess) return;

      // 1. Upload capped recent ancestor numeric columns (st.parent_score is already exact
      // from root or parent's winning split sc_l/sc_r).
      const int p_ancestor = static_cast<int>(st.ancestor_num_cols.size());
      if (p_ancestor > 0) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            d_ancestor_num_cols_.RawData(), st.ancestor_num_cols.data(),
            static_cast<size_t>(p_ancestor) * sizeof(int), cudaMemcpyHostToDevice, stream));
      }

      // 2. Determine per-node candidate feature slots (every rank draws the identical by-node sample;
      // feature-parallel ranks keep only their inner_feature % fp_num_ranks == fp_rank stripe).
      std::vector<int> eval_slots;
      if (col_sampler->node_sampling()) {
        const auto node_mask = col_sampler->GetByNode(tree, leaf_id);
        eval_slots.reserve(all_slots.size());
        for (int s_idx = 0; s_idx < num_all_slots; ++s_idx) {
          const int f = feat_descs[static_cast<size_t>(s_idx)].inner_feature;
          if (f < static_cast<int>(node_mask.size()) && node_mask[static_cast<size_t>(f)]) {
            if (fp_merge_state == nullptr || (f % fp_num_ranks) == fp_rank) {
              eval_slots.push_back(s_idx);
            }
          }
        }
      } else if (fp_merge_state != nullptr) {
        eval_slots.reserve(all_slots.size());
        for (int s_idx = 0; s_idx < num_all_slots; ++s_idx) {
          if ((feat_descs[static_cast<size_t>(s_idx)].inner_feature % fp_num_ranks) == fp_rank) {
            eval_slots.push_back(s_idx);
          }
        }
      } else {
        eval_slots = all_slots;
      }
      if (eval_slots.empty()) {
        if (fp_merge_state != nullptr) {
          fp_merge_state->MergePLSplit(fp_rank, leaf_id, &st.best, &st.best_cat_bins);
        }
        return;
      }

      const int num_eval_total = static_cast<int>(eval_slots.size());
      const int leaf_max_dim = std::min(p_ancestor + 1, max_basis) + 1;
      const int leaf_stride = PLStrideForDim(leaf_max_dim);
      const int total_512_chunks = std::max(1, static_cast<int>((static_cast<int64_t>(st.count) + kChunkRows - 1) / kChunkRows));
      const int n_chunks = std::min(total_512_chunks, eff_max_chunks);
      std::vector<PLSplitCandidate> h_cands;
#ifdef USE_NCCL
      const bool use_nccl = (nccl_comm != nullptr);
#else
      const bool use_nccl = false;
#endif

      // Process candidate features in VRAM-bounded batches (single batch for standard widths).
      for (int f_off = 0; f_off < num_eval_total; f_off += max_feats_per_batch) {
        const int batch_eval = std::min(max_feats_per_batch, num_eval_total - f_off);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            d_eval_feat_slots_.RawData(), eval_slots.data() + f_off,
            static_cast<size_t>(batch_eval) * sizeof(int), cudaMemcpyHostToDevice, stream));

        if (!use_nccl && total_512_chunks <= eff_max_chunks) {
          dim3 grid(static_cast<uint32_t>(batch_eval), static_cast<uint32_t>(n_chunks), 1u);
          PLBuildBinHistChunkKernel<<<grid, kBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), st.begin, st.count, n_chunks, kChunkRows, max_bins,
              batch_eval, d_eval_feat_slots_.RawDataReadOnly(), d_feat_descs_.RawDataReadOnly(),
              p_ancestor, max_basis, d_ancestor_num_cols_.RawDataReadOnly(), cuda_raw_data, num_data,
              d_num_mean_.RawDataReadOnly(), d_num_inv_std_.RawDataReadOnly(),
              gradients, hessians, is_constant_hessian, leaf_stride, d_chunk_hist_.RawData());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());

          PLReduceAndScanFeatureKernel<<<batch_eval, kBlockSize, 0, stream>>>(
              batch_eval, n_chunks, /*already_reduced=*/false, max_bins, leaf_stride,
              d_eval_feat_slots_.RawDataReadOnly(), d_feat_descs_.RawDataReadOnly(),
              p_ancestor, max_basis, d_ancestor_num_cols_.RawDataReadOnly(), d_num_inv_std_.RawDataReadOnly(),
              st.parent_score, min_data, min_hess, linear_lambda, lambda_l2, max_delta_step,
              min_gain, cat_smooth, max_cat_threshold,
              d_chunk_hist_.RawData(), d_feat_hist_.RawData(),
              d_cand_splits_.RawData(), d_cat_sorted_bins_.RawData());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
        } else {
          // Multi-wave (or NCCL data-parallel) deterministic accumulation into d_feat_hist_.
          const size_t active_feat_hist_elems =
              static_cast<size_t>(batch_eval) * static_cast<size_t>(max_bins) * static_cast<size_t>(leaf_stride);
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
              d_feat_hist_.RawData(), 0, active_feat_hist_elems * sizeof(double), stream));
          if (st.count > 0) {
            const int64_t wave_rows = static_cast<int64_t>(eff_max_chunks) * static_cast<int64_t>(kChunkRows);
            for (int64_t off = 0; off < static_cast<int64_t>(st.count); off += wave_rows) {
              const data_size_t w_cnt = static_cast<data_size_t>(
                  std::min<int64_t>(wave_rows, static_cast<int64_t>(st.count) - off));
              const int w_chunks = std::max(1, static_cast<int>((static_cast<int64_t>(w_cnt) + kChunkRows - 1) / kChunkRows));
              dim3 grid(static_cast<uint32_t>(batch_eval), static_cast<uint32_t>(w_chunks), 1u);
              PLBuildBinHistChunkKernel<<<grid, kBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly(), st.begin + static_cast<data_size_t>(off), w_cnt,
                  w_chunks, kChunkRows, max_bins,
                  batch_eval, d_eval_feat_slots_.RawDataReadOnly(), d_feat_descs_.RawDataReadOnly(),
                  p_ancestor, max_basis, d_ancestor_num_cols_.RawDataReadOnly(), cuda_raw_data, num_data,
                  d_num_mean_.RawDataReadOnly(), d_num_inv_std_.RawDataReadOnly(),
                  gradients, hessians, is_constant_hessian, leaf_stride, d_chunk_hist_.RawData());
              CUDASUCCESS_OR_FATAL(cudaGetLastError());
              PLAccumulateWaveKernel<<<batch_eval, kBlockSize, 0, stream>>>(
                  batch_eval, w_chunks, max_bins, leaf_stride,
                  d_eval_feat_slots_.RawDataReadOnly(), d_feat_descs_.RawDataReadOnly(),
                  d_chunk_hist_.RawDataReadOnly(), d_feat_hist_.RawData());
              CUDASUCCESS_OR_FATAL(cudaGetLastError());
            }
          }
#ifdef USE_NCCL
          if (nccl_comm != nullptr) {
            NCCLAllReduce<double>(d_feat_hist_.RawDataReadOnly(), d_feat_hist_.RawData(),
                                  active_feat_hist_elems, ncclFloat64, ncclSum, nccl_comm, stream);
          }
#endif
          PLReduceAndScanFeatureKernel<<<batch_eval, kBlockSize, 0, stream>>>(
              batch_eval, 1, /*already_reduced=*/true, max_bins, leaf_stride,
              d_eval_feat_slots_.RawDataReadOnly(), d_feat_descs_.RawDataReadOnly(),
              p_ancestor, max_basis, d_ancestor_num_cols_.RawDataReadOnly(), d_num_inv_std_.RawDataReadOnly(),
              st.parent_score, min_data, min_hess, linear_lambda, lambda_l2, max_delta_step,
              min_gain, cat_smooth, max_cat_threshold,
              d_chunk_hist_.RawData(), d_feat_hist_.RawData(),
              d_cand_splits_.RawData(), d_cat_sorted_bins_.RawData());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
        }

        h_cands.resize(static_cast<size_t>(batch_eval));
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            h_cands.data(), d_cand_splits_.RawDataReadOnly(),
            static_cast<size_t>(batch_eval) * sizeof(PLSplitCandidate), cudaMemcpyDeviceToHost, stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

        int batch_best_fi = -1;
        for (int fi = 0; fi < batch_eval; ++fi) {
          const auto& c = h_cands[static_cast<size_t>(fi)];
          if (!c.valid) continue;
          if (!st.best.valid || c.gain > st.best.gain ||
              (c.gain == st.best.gain && c.inner_feature < st.best.inner_feature)) {
            st.best = c;
            batch_best_fi = fi;
          }
        }
        if (batch_best_fi >= 0) {
          if (st.best.is_categorical && st.best.cat_num_left > 0) {
            st.best_cat_bins.resize(static_cast<size_t>(st.best.cat_num_left));
            CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
                st.best_cat_bins.data(),
                d_cat_sorted_bins_.RawDataReadOnly() + static_cast<size_t>(batch_best_fi) * static_cast<size_t>(max_bins),
                static_cast<size_t>(st.best.cat_num_left) * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream));
            CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
          } else {
            st.best_cat_bins.clear();
          }
        }
      }
      if (fp_merge_state != nullptr) {
        fp_merge_state->MergePLSplit(fp_rank, leaf_id, &st.best, &st.best_cat_bins);
      }
    };

    evaluate_leaf(0);

    for (int split = 0; split < max_leaves - 1; ++split) {
      int best_leaf = -1;
      double best_gain = -1e30;
      for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
        const auto& c = leaves[static_cast<size_t>(l)].best;
        if (c.valid && c.gain > best_gain) {
          best_gain = c.gain;
          best_leaf = l;
        }
      }
      if (best_leaf < 0 || !(best_gain > min_gain)) {
        break;
      }

      const GPULeafState cur = leaves[static_cast<size_t>(best_leaf)];
      const PLSplitCandidate win = cur.best;
      const int slot = inner_to_slot[static_cast<size_t>(win.inner_feature)];
      const PLFeatureDesc win_desc = feat_descs[static_cast<size_t>(slot)];

      const data_size_t global_lc = static_cast<data_size_t>(win.left_cnt);
      const data_size_t global_rc = cur.global_count - global_lc;
      if (global_lc <= 0 || global_rc <= 0) {
        leaves[static_cast<size_t>(best_leaf)].best.valid = 0u;
        continue;
      }

      std::vector<uint32_t> cat_bitset;
      std::vector<uint32_t> cat_bitset_inner;
      if (win.is_categorical) {
        std::vector<uint32_t> cat_bins = cur.best_cat_bins;
        std::sort(cat_bins.begin(), cat_bins.end());
        const BinMapper* bm = train_data->FeatureBinMapper(win_desc.inner_feature);
        std::vector<int> real_cats;
        real_cats.reserve(cat_bins.size());
        for (uint32_t b : cat_bins) real_cats.push_back(static_cast<int>(bm->BinToValue(b)));
        std::sort(real_cats.begin(), real_cats.end());
        const int max_real = real_cats.empty() ? 0 : real_cats.back();
        const int max_bin_c = cat_bins.empty() ? 0 : static_cast<int>(cat_bins.back());
        cat_bitset.assign(static_cast<size_t>(max_real / 32 + 1), 0u);
        for (int v : real_cats) {
          if (v >= 0) Common::InsertBitset(&cat_bitset, v);
        }
        cat_bitset_inner.assign(static_cast<size_t>(max_bin_c / 32 + 1), 0u);
        for (uint32_t b : cat_bins) Common::InsertBitset(&cat_bitset_inner, static_cast<int>(b));
      }

      data_size_t local_lc = 0;
      if (cur.count > 0) {
        const int n_blocks = CUDABlockCount(cur.count, kBlockSize);
        if (win.is_categorical) {
          if (d_cat_bitset_inner_.Size() < cat_bitset_inner.size()) {
            d_cat_bitset_inner_.Resize(cat_bitset_inner.size());
          }
          CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
              d_cat_bitset_inner_.RawData(), cat_bitset_inner.data(),
              cat_bitset_inner.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

          PLPartitionCountKernel<true><<<n_blocks, kBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), cur.begin, cur.count,
              win_desc, 0u, 0u, d_cat_bitset_inner_.RawDataReadOnly(),
              static_cast<int>(cat_bitset_inner.size()), d_block_left_counts_.RawData());
          PLPrefixSumBlocksKernel<<<1, 1, 0, stream>>>(
              d_block_left_counts_.RawDataReadOnly(), n_blocks,
              d_block_left_offsets_.RawData(), d_total_left_.RawData());
          PLPartitionScatterKernel<true><<<n_blocks, kBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), cur.begin, cur.count,
              win_desc, 0u, 0u, d_cat_bitset_inner_.RawDataReadOnly(),
              static_cast<int>(cat_bitset_inner.size()),
              d_block_left_offsets_.RawDataReadOnly(), d_total_left_.RawDataReadOnly(),
              d_indices_tmp_.RawData());
        } else {
          PLPartitionCountKernel<false><<<n_blocks, kBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), cur.begin, cur.count,
              win_desc, win.threshold_bin, win.default_left, nullptr, 0,
              d_block_left_counts_.RawData());
          PLPrefixSumBlocksKernel<<<1, 1, 0, stream>>>(
              d_block_left_counts_.RawDataReadOnly(), n_blocks,
              d_block_left_offsets_.RawData(), d_total_left_.RawData());
          PLPartitionScatterKernel<false><<<n_blocks, kBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), cur.begin, cur.count,
              win_desc, win.threshold_bin, win.default_left, nullptr, 0,
              d_block_left_offsets_.RawDataReadOnly(), d_total_left_.RawDataReadOnly(),
              d_indices_tmp_.RawData());
        }
        PLCopySliceKernel<<<n_blocks, kBlockSize, 0, stream>>>(
            d_indices_tmp_.RawDataReadOnly(), d_indices_.RawData() + cur.begin, cur.count);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
#ifdef USE_NCCL
        if (nccl_comm != nullptr) {
          uint32_t h_local_left = 0u;
          CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_local_left, d_total_left_.RawDataReadOnly(),
                                               sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
          CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
          local_lc = static_cast<data_size_t>(h_local_left);
        } else {
          local_lc = global_lc;
        }
#else
        local_lc = global_lc;
#endif
      }
      const data_size_t local_rc = cur.count - local_lc;

      CUDATreeHostSplit s;
      s.leaf_index = best_leaf;
      s.real_feature_index = win_desc.real_feature;
      s.inner_feature_index = win_desc.inner_feature;
      s.missing_type = static_cast<int>(train_data->FeatureBinMapper(win_desc.inner_feature)->missing_type());
      s.gain = win.gain;
      s.default_left = win.default_left;
      s.left_sum_hessians = win.left_h;
      s.right_sum_hessians = win.right_h;
      s.left_count = global_lc;
      s.right_count = global_rc;
      s.left_value = win.left_out;
      s.right_value = win.right_out;
      if (win.is_categorical) {
        s.real_threshold = 0.0;
        s.threshold_in_bin = 0u;
        s.num_cat_threshold = static_cast<int>(cat_bitset_inner.size());
        s.cat_bitset = std::move(cat_bitset);
        s.cat_bitset_inner = std::move(cat_bitset_inner);
      } else {
        s.real_threshold = train_data->RealThreshold(win_desc.inner_feature, win.threshold_bin);
        s.threshold_in_bin = win.threshold_bin;
      }
      host_splits.push_back(std::move(s));

      std::vector<int> child_ancestor;
      if (!win.is_categorical && win_desc.numeric_col >= 0) {
        const bool already_in =
            (std::find(cur.ancestor_num_cols.begin(), cur.ancestor_num_cols.end(), win_desc.numeric_col) !=
             cur.ancestor_num_cols.end());
        if (already_in) {
          child_ancestor = cur.ancestor_num_cols;
        } else {
          const int keep = std::max(0, max_basis - 1);
          const size_t start = (static_cast<int>(cur.ancestor_num_cols.size()) > keep)
                                   ? (cur.ancestor_num_cols.size() - static_cast<size_t>(keep))
                                   : 0;
          child_ancestor.assign(cur.ancestor_num_cols.begin() + start, cur.ancestor_num_cols.end());
          child_ancestor.push_back(win_desc.numeric_col);
        }
      } else {
        child_ancestor = cur.ancestor_num_cols;
      }

      const int right_leaf = static_cast<int>(leaves.size());
      col_sampler->SplitNode(best_leaf, right_leaf);
      leaves[static_cast<size_t>(best_leaf)] = GPULeafState{
          cur.begin, local_lc, global_lc, cur.depth + 1, win.left_g, win.left_h, win.left_score, child_ancestor, PLSplitCandidate{}, {}};
      leaves.push_back(GPULeafState{
          cur.begin + local_lc, local_rc, global_rc, cur.depth + 1, win.right_g, win.right_h, win.right_score, child_ancestor, PLSplitCandidate{}, {}});

      if (static_cast<int>(leaves.size()) < max_leaves) {
        evaluate_leaf(best_leaf);
        evaluate_leaf(right_leaf);
      }
    }
  }

  tree->RebuildFromHostSplits(host_splits, stream);
  tree->SetIsLinear(true);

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
    const int nb = CUDABlockCount(cnt, kBlockSize);
    PLWriteLeafMapRangeKernel<<<nb, kBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly() + beg, cnt, l, cuda_data_index_to_leaf_index);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (out_cuda_data_indices != nullptr && num_used_data > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_data_indices, d_indices_.RawDataReadOnly(),
        static_cast<size_t>(num_used_data) * sizeof(data_size_t),
        cudaMemcpyDeviceToDevice, stream));
  }
  if (out_cuda_leaf_starts != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_starts, h_starts.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_ends != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_ends, h_ends.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_counts != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_counts, h_counts.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_starts != nullptr || out_cuda_leaf_ends != nullptr || out_cuda_leaf_counts != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  }
  if (out_leaf_starts != nullptr) *out_leaf_starts = std::move(h_starts);
  if (out_leaf_counts != nullptr) *out_leaf_counts = std::move(h_counts);
}

}  // namespace Falcata

#endif  // USE_CUDA
