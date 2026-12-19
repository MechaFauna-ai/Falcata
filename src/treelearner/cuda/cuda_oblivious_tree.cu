/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_oblivious_tree.hpp"

#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kObliviousBlockSize = 256;
constexpr int kMaxSmemBins = 512;
constexpr int kMaxSmemHistSlots = 512;  // 512 * (8 + 8 + 4) = 10 KB shared memory
constexpr size_t kMaxHistChunkBytes = static_cast<size_t>(128) * 1024 * 1024;  // 128 MiB cap

__host__ __device__ inline uint64_t ObliviousSplitMix64CUDA(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__host__ __device__ inline double ObliviousLeafOutputDevice(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return parent_out;
  }
  const data_size_t num_data = static_cast<data_size_t>(cnt);
  if (!(sum_h + l2 > kEpsilon)) {
    return (path_smooth > kEpsilon)
               ? SplitGainMath::ApplyPathSmoothing(0.0, path_smooth, num_data, parent_out)
               : 0.0;
  }
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
}

__host__ __device__ inline double ObliviousLeafGainDevice(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return 0.0;
  }
  if (!(sum_h + l2 > kEpsilon)) {
    return 0.0;
  }
  const data_size_t num_data = static_cast<data_size_t>(cnt);
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::LeafGain<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
    }
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::LeafGain<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, num_data, parent_out);
}

__device__ __forceinline__ uint32_t ObliviousLoadBin(const ObliviousFeatureDesc& d,
                                                     const data_size_t data_idx) {
  const uint8_t* col_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.col_ptr_addr));
  uint32_t bin = 0;
  if (d.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(col_ptr + data_idx));
  } else if (d.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 1));
    bin = static_cast<uint32_t>((packed >> ((data_idx & 1) << 2)) & 0xfu);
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

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousInitRootKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    uint16_t* __restrict__ leaf_ids,
    double* __restrict__ root_g,
    double* __restrict__ root_h,
    int32_t* __restrict__ root_c) {
  __shared__ double s_g[kObliviousBlockSize];
  __shared__ double s_h[kObliviousBlockSize];
  __shared__ int32_t s_c[kObliviousBlockSize];

  double lg = 0.0;
  double lh = 0.0;
  int32_t lc = 0;

  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    leaf_ids[i] = 0u;
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    lg += static_cast<double>(__ldg(gradients + row));
    lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    ++lc;
  }
  s_g[threadIdx.x] = lg;
  s_h[threadIdx.x] = lh;
  s_c[threadIdx.x] = lc;
  __syncthreads();

  for (int offset = kObliviousBlockSize >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_g[threadIdx.x] += s_g[threadIdx.x + offset];
      s_h[threadIdx.x] += s_h[threadIdx.x + offset];
      s_c[threadIdx.x] += s_c[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(root_g, s_g[0]);
    atomicAdd(root_h, s_h[0]);
    atomicAdd(root_c, s_c[0]);
  }
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousBuildHistChunkKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const uint16_t* __restrict__ leaf_ids,
    const ObliviousFeatureDesc* __restrict__ descs,
    const int num_level_leaves,
    double* __restrict__ hist_g,
    double* __restrict__ hist_h,
    int32_t* __restrict__ hist_c) {
  const int f_idx = blockIdx.x;
  const ObliviousFeatureDesc d = descs[f_idx];
  const int num_bin = d.num_bin;
  const int total_slots = num_level_leaves * num_bin;
  const uint64_t base_slot = d.hist_bin_offset * static_cast<uint64_t>(num_level_leaves);

  const bool use_smem = (total_slots <= kMaxSmemHistSlots);
  __shared__ double s_g[kMaxSmemHistSlots];
  __shared__ double s_h[kMaxSmemHistSlots];
  __shared__ int32_t s_c[kMaxSmemHistSlots];

  if (use_smem) {
    for (int s = threadIdx.x; s < total_slots; s += blockDim.x) {
      s_g[s] = 0.0;
      s_h[s] = 0.0;
      s_c[s] = 0;
    }
    __syncthreads();
  }

  const size_t tile_stride = static_cast<size_t>(gridDim.y) * static_cast<size_t>(blockDim.x);
  const size_t start = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(blockDim.x) + threadIdx.x;
  for (size_t i = start; i < static_cast<size_t>(num_used_data); i += tile_stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    const uint32_t bin = ObliviousLoadBin(d, row);
    const uint32_t leaf = static_cast<uint32_t>(__ldg(leaf_ids + i));
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    const int local_slot = static_cast<int>(leaf) * num_bin + static_cast<int>(bin);
    if (use_smem) {
      atomicAdd(&s_g[local_slot], g);
      atomicAdd(&s_h[local_slot], h);
      atomicAdd(&s_c[local_slot], 1);
    } else {
      const uint64_t gslot = base_slot + static_cast<uint64_t>(local_slot);
      atomicAdd(&hist_g[gslot], g);
      atomicAdd(&hist_h[gslot], h);
      atomicAdd(&hist_c[gslot], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < total_slots; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        const uint64_t gslot = base_slot + static_cast<uint64_t>(s);
        atomicAdd(&hist_g[gslot], s_g[s]);
        atomicAdd(&hist_h[gslot], s_h[s]);
        atomicAdd(&hist_c[gslot], c);
      }
    }
  }
}

__global__ void ObliviousFindBestNumericalChunkKernel(
    const ObliviousFeatureDesc* __restrict__ descs,
    const int num_level_leaves,
    const double* __restrict__ hist_g,
    const double* __restrict__ hist_h,
    const int32_t* __restrict__ hist_c,
    const double* __restrict__ leaf_g,
    const double* __restrict__ leaf_h,
    const int32_t* __restrict__ leaf_c,
    const double* __restrict__ leaf_out,
    const double* __restrict__ leaf_gain,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta_step,
    const double path_smooth,
    const double min_gain_to_split,
    const bool extra_trees,
    const int extra_seed,
    const uint64_t tree_counter,
    const int depth,
    ObliviousFeatureBest* __restrict__ out_best) {
  const int f_idx = blockIdx.x;
  const ObliviousFeatureDesc d = descs[f_idx];
  const int num_bin = d.num_bin;

  if (d.is_categorical != 0u || num_bin <= 1 || num_bin > kMaxSmemBins) {
    if (threadIdx.x == 0) {
      ObliviousFeatureBest empty;
      empty.total_gain = kMinScore;
      empty.threshold = 0;
      empty.inner_feature = d.inner_feature;
      empty.real_feature = d.real_feature;
      empty.default_left = 1;
      empty.valid = 0;
      empty.pad = 0;
      out_best[f_idx] = empty;
    }
    return;
  }

  __shared__ double s_gain[kMaxSmemBins];
  __shared__ int32_t s_valid[kMaxSmemBins];

  const bool is_zero_missing = (d.missing_type == 1u);
  const bool is_nan_missing = (d.missing_type == 2u);
  const int max_thr_def_right = num_bin - 2;
  const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
  const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

  int forced_thr = -1;
  if (extra_trees && max_thr_def_right >= 0) {
    const uint64_t h = ObliviousSplitMix64CUDA(
        (static_cast<uint64_t>(extra_seed) << 32) ^
        (tree_counter * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(depth) << 20) ^
        static_cast<uint64_t>(d.real_feature));
    forced_thr = static_cast<int>(h % static_cast<uint64_t>(max_thr_def_right + 1));
  }

  const uint64_t feat_base = d.hist_bin_offset * static_cast<uint64_t>(num_level_leaves);

  double best_gain = kMinScore;
  uint32_t best_thr = 0;
  uint8_t best_def_left = 1;
  uint8_t best_valid = 0;

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (max_thr < 0) {
      continue;
    }
    for (int b = threadIdx.x; b <= max_thr; b += blockDim.x) {
      s_gain[b] = 0.0;
      s_valid[b] = 0;
    }
    __syncthreads();

    for (int u = threadIdx.x; u < num_level_leaves; u += blockDim.x) {
      const int32_t pcnt = leaf_c[u];
      if (pcnt <= 0) {
        continue;
      }
      const double pg = leaf_g[u];
      const double ph = leaf_h[u];
      const double pout = leaf_out[u];
      const double pgain = leaf_gain[u];
      const uint64_t u_base = feat_base + static_cast<uint64_t>(u) * static_cast<uint64_t>(num_bin);

      double lg = 0.0;
      double lh = 0.0;
      int32_t lc = 0;
      if (is_nan_missing && def_left) {
        const uint64_t ms = u_base + static_cast<uint64_t>(num_bin - 1);
        lg += hist_g[ms];
        lh += hist_h[ms];
        lc += hist_c[ms];
      } else if (is_zero_missing && def_left && static_cast<int>(d.default_bin) < num_bin) {
        const uint64_t ms = u_base + static_cast<uint64_t>(d.default_bin);
        lg += hist_g[ms];
        lh += hist_h[ms];
        lc += hist_c[ms];
      }

      for (int thr = 0; thr <= max_thr; ++thr) {
        if (!(is_zero_missing && static_cast<uint32_t>(thr) == d.default_bin)) {
          const uint64_t bs = u_base + static_cast<uint64_t>(thr);
          lg += hist_g[bs];
          lh += hist_h[bs];
          lc += hist_c[bs];
        }
        if (forced_thr >= 0 && thr != forced_thr) {
          continue;
        }
        if (is_zero_missing && static_cast<uint32_t>(thr) == d.default_bin &&
            !(def_left && d.default_bin == 0u)) {
          continue;
        }
        const int32_t rc = pcnt - lc;
        if (lc == 0 || rc == 0) {
          continue;
        }
        const double rh = ph - lh;
        if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
            lh < min_sum_hess || rh < min_sum_hess) {
          atomicOr(&s_valid[thr], 2);
          continue;
        }
        const double rg = pg - lg;
        const double delta =
            ObliviousLeafGainDevice(lg, lh, lc, pout, lambda_l1, lambda_l2, max_delta_step, path_smooth) +
            ObliviousLeafGainDevice(rg, rh, rc, pout, lambda_l1, lambda_l2, max_delta_step, path_smooth) -
            pgain;
        atomicAdd(&s_gain[thr], delta);
        atomicOr(&s_valid[thr], 1);
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      for (int thr = 0; thr <= max_thr; ++thr) {
        if (s_valid[thr] == 1) {
          const double g = s_gain[thr];
          if (g > min_gain_to_split && (!best_valid || g > best_gain)) {
            best_gain = g;
            best_thr = static_cast<uint32_t>(thr);
            best_def_left = def_left ? 1u : 0u;
            best_valid = 1u;
          }
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    ObliviousFeatureBest res;
    res.total_gain = best_gain;
    res.threshold = best_thr;
    res.inner_feature = d.inner_feature;
    res.real_feature = d.real_feature;
    res.default_left = best_def_left;
    res.valid = best_valid;
    res.pad = 0;
    out_best[f_idx] = res;
  }
}

template <bool USE_INDICES, bool CONST_HESS, bool IS_CAT>
__global__ void ObliviousUpdateLeafIdAndSumsKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliviousFeatureDesc desc,
    const uint32_t threshold,
    const bool default_left,
    const uint32_t* __restrict__ cat_bitset,
    const int cat_bitset_len,
    const int next_num_leaves,
    uint16_t* __restrict__ leaf_ids,
    double* __restrict__ next_leaf_g,
    double* __restrict__ next_leaf_h,
    int32_t* __restrict__ next_leaf_c) {
  const bool use_smem = (next_num_leaves <= kMaxSmemHistSlots);
  __shared__ double s_g[kMaxSmemHistSlots];
  __shared__ double s_h[kMaxSmemHistSlots];
  __shared__ int32_t s_c[kMaxSmemHistSlots];

  if (use_smem) {
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      s_g[s] = 0.0;
      s_h[s] = 0.0;
      s_c[s] = 0;
    }
    __syncthreads();
  }

  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    const uint32_t bin = ObliviousLoadBin(desc, row);
    bool go_left = false;
    if constexpr (IS_CAT) {
      const uint32_t w_idx = bin >> 5;
      go_left = (static_cast<int>(w_idx) < cat_bitset_len) &&
                (((__ldg(cat_bitset + w_idx) >> (bin & 31u)) & 1u) != 0u);
    } else {
      if (desc.missing_type == 1u && bin == desc.default_bin) {
        go_left = default_left;
      } else if (desc.missing_type == 2u && bin == static_cast<uint32_t>(desc.num_bin - 1)) {
        go_left = default_left;
      } else {
        go_left = (bin <= threshold);
      }
    }
    const uint16_t new_leaf = static_cast<uint16_t>((leaf_ids[i] << 1) | (go_left ? 0u : 1u));
    leaf_ids[i] = new_leaf;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (use_smem) {
      atomicAdd(&s_g[new_leaf], g);
      atomicAdd(&s_h[new_leaf], h);
      atomicAdd(&s_c[new_leaf], 1);
    } else {
      atomicAdd(&next_leaf_g[new_leaf], g);
      atomicAdd(&next_leaf_h[new_leaf], h);
      atomicAdd(&next_leaf_c[new_leaf], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        atomicAdd(&next_leaf_g[s], s_g[s]);
        atomicAdd(&next_leaf_h[s], s_h[s]);
        atomicAdd(&next_leaf_c[s], c);
      }
    }
  }
}

template <bool USE_INDICES>
__global__ void ObliviousWriteLeafMapKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint16_t* __restrict__ leaf_ids,
    const int32_t* __restrict__ bit_to_tree_leaf,
    int* __restrict__ data_index_to_leaf_index) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    data_index_to_leaf_index[row] = __ldg(bit_to_tree_leaf + leaf_ids[i]);
  }
}

// Host helper for wide (>kMaxSmemBins) numerical or categorical features using the GPU-built histograms.
void ScoreHostFeatureFromHist(
    const ObliviousFeatureDesc& d,
    const int num_level_leaves,
    const double* hist_g,
    const double* hist_h,
    const int32_t* hist_c,
    const std::vector<double>& leaf_g,
    const std::vector<double>& leaf_h,
    const std::vector<int32_t>& leaf_c,
    const std::vector<double>& leaf_out,
    const std::vector<double>& leaf_gain,
    const Config* config,
    const uint64_t tree_counter,
    const int depth,
    double* best_gain,
    int* best_inner_f,
    int* best_real_f,
    bool* best_is_cat,
    bool* best_use_cat_l2,
    uint32_t* best_thr,
    bool* best_def_left,
    std::vector<uint32_t>* best_cat_bins) {
  const int num_bin = d.num_bin;
  const int32_t min_data = config->min_data_in_leaf;
  const double min_hess = config->min_sum_hessian_in_leaf;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  auto is_better = [&](double g) -> bool {
    if (!(g > config->min_gain_to_split)) return false;
    if (*best_inner_f < 0) return true;
    if (g != *best_gain) return g > *best_gain;
    return d.real_feature < *best_real_f;
  };

  if (d.is_categorical == 0u) {
    const bool is_zero_missing = (d.missing_type == 1u);
    const bool is_nan_missing = (d.missing_type == 2u);
    const int max_thr_def_right = num_bin - 2;
    const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
    const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;
    int forced_thr = -1;
    if (config->extra_trees && max_thr_def_right >= 0) {
      const uint64_t h = ObliviousSplitMix64CUDA(
          (static_cast<uint64_t>(config->extra_seed) << 32) ^
          (tree_counter * 0x9e3779b97f4a7c15ULL) ^
          (static_cast<uint64_t>(depth) << 20) ^
          static_cast<uint64_t>(d.real_feature));
      forced_thr = static_cast<int>(h % static_cast<uint64_t>(max_thr_def_right + 1));
    }
    std::vector<double> gain_sum(static_cast<size_t>(num_bin), 0.0);
    std::vector<uint8_t> has_valid(static_cast<size_t>(num_bin), 0);
    for (int dir = 0; dir < num_dirs; ++dir) {
      const bool def_left = (num_dirs == 1) ? true : (dir == 0);
      const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
      if (max_thr < 0) continue;
      std::fill(gain_sum.begin(), gain_sum.begin() + max_thr + 1, 0.0);
      std::fill(has_valid.begin(), has_valid.begin() + max_thr + 1, 0);
      for (int u = 0; u < num_level_leaves; ++u) {
        const int32_t pcnt = leaf_c[static_cast<size_t>(u)];
        if (pcnt <= 0) continue;
        const size_t u_base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);
        double lg = 0.0, lh = 0.0;
        int32_t lc = 0;
        if (is_nan_missing && def_left) {
          lg += hist_g[u_base + static_cast<size_t>(num_bin - 1)];
          lh += hist_h[u_base + static_cast<size_t>(num_bin - 1)];
          lc += hist_c[u_base + static_cast<size_t>(num_bin - 1)];
        } else if (is_zero_missing && def_left && static_cast<int>(d.default_bin) < num_bin) {
          lg += hist_g[u_base + static_cast<size_t>(d.default_bin)];
          lh += hist_h[u_base + static_cast<size_t>(d.default_bin)];
          lc += hist_c[u_base + static_cast<size_t>(d.default_bin)];
        }
        for (int thr = 0; thr <= max_thr; ++thr) {
          if (!(is_zero_missing && static_cast<uint32_t>(thr) == d.default_bin)) {
            lg += hist_g[u_base + static_cast<size_t>(thr)];
            lh += hist_h[u_base + static_cast<size_t>(thr)];
            lc += hist_c[u_base + static_cast<size_t>(thr)];
          }
          if (forced_thr >= 0 && thr != forced_thr) continue;
          if (is_zero_missing && static_cast<uint32_t>(thr) == d.default_bin &&
              !(def_left && d.default_bin == 0u)) {
            continue;
          }
          const int32_t rc = pcnt - lc;
          if (lc == 0 || rc == 0) continue;
          const double rh = leaf_h[static_cast<size_t>(u)] - lh;
          if (lc < min_data || rc < min_data || lh < min_hess || rh < min_hess) {
            has_valid[static_cast<size_t>(thr)] |= 2u;
            continue;
          }
          const double rg = leaf_g[static_cast<size_t>(u)] - lg;
          const double pout = leaf_out[static_cast<size_t>(u)];
          const double delta =
              ObliviousLeafGainDevice(lg, lh, lc, pout, l1, l2, max_delta, ps) +
              ObliviousLeafGainDevice(rg, rh, rc, pout, l1, l2, max_delta, ps) -
              leaf_gain[static_cast<size_t>(u)];
          gain_sum[static_cast<size_t>(thr)] += delta;
          has_valid[static_cast<size_t>(thr)] |= 1u;
        }
      }
      for (int thr = 0; thr <= max_thr; ++thr) {
        if (has_valid[static_cast<size_t>(thr)] == 1u && is_better(gain_sum[static_cast<size_t>(thr)])) {
          *best_gain = gain_sum[static_cast<size_t>(thr)];
          *best_inner_f = d.inner_feature;
          *best_real_f = d.real_feature;
          *best_is_cat = false;
          *best_use_cat_l2 = false;
          *best_thr = static_cast<uint32_t>(thr);
          *best_def_left = def_left;
          best_cat_bins->clear();
        }
      }
    }
  } else {
    // Bin 0 is always the unknown/missing categorical bin regardless of missing_type.
    const int cat_start = 1;
    bool has_missing_cat = false;
    {
      int32_t miss_c = 0;
      for (int u = 0; u < num_level_leaves; ++u) {
        miss_c += hist_c[static_cast<size_t>(u) * static_cast<size_t>(num_bin)];
      }
      has_missing_cat = (miss_c > 0);
    }
    std::vector<int> active_cats;
    std::vector<double> glob_g(static_cast<size_t>(num_bin), 0.0);
    std::vector<double> glob_h(static_cast<size_t>(num_bin), 0.0);
    std::vector<int32_t> glob_c(static_cast<size_t>(num_bin), 0);
    for (int b = cat_start; b < num_bin; ++b) {
      for (int u = 0; u < num_level_leaves; ++u) {
        const size_t idx = static_cast<size_t>(u) * static_cast<size_t>(num_bin) + static_cast<size_t>(b);
        glob_g[static_cast<size_t>(b)] += hist_g[idx];
        glob_h[static_cast<size_t>(b)] += hist_h[idx];
        glob_c[static_cast<size_t>(b)] += hist_c[idx];
      }
      if (glob_c[static_cast<size_t>(b)] > 0) {
        active_cats.push_back(b);
      }
    }
    if (active_cats.empty() || (!has_missing_cat && active_cats.size() < 2)) return;

    const bool use_onehot = (static_cast<int>(active_cats.size()) <= config->max_cat_to_onehot);
    const double cat_l2_eff = l2 + (use_onehot ? 0.0 : config->cat_l2);
    const int32_t min_cat_child =
        use_onehot ? min_data : std::max<int32_t>(min_data, config->min_data_per_group);

    auto eval_subset = [&](const std::vector<uint32_t>& sub) {
      if (sub.empty() || (!has_missing_cat && sub.size() >= active_cats.size())) return;
      double total_g = 0.0;
      bool any_v = false;
      for (int u = 0; u < num_level_leaves; ++u) {
        const int32_t pcnt = leaf_c[static_cast<size_t>(u)];
        if (pcnt <= 0) continue;
        const size_t u_base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);
        double lg = 0.0, lh = 0.0;
        int32_t lc = 0;
        for (uint32_t b : sub) {
          lg += hist_g[u_base + static_cast<size_t>(b)];
          lh += hist_h[u_base + static_cast<size_t>(b)];
          lc += hist_c[u_base + static_cast<size_t>(b)];
        }
        const int32_t rc = pcnt - lc;
        if (lc == 0 || rc == 0) continue;
        const double rh = leaf_h[static_cast<size_t>(u)] - lh;
        if (lc < min_cat_child || rc < min_cat_child || lh < min_hess || rh < min_hess) return;
        const double rg = leaf_g[static_cast<size_t>(u)] - lg;
        const double pout = leaf_out[static_cast<size_t>(u)];
        const double delta =
            ObliviousLeafGainDevice(lg, lh, lc, pout, l1, cat_l2_eff, max_delta, ps) +
            ObliviousLeafGainDevice(rg, rh, rc, pout, l1, cat_l2_eff, max_delta, ps) -
            leaf_gain[static_cast<size_t>(u)];
        total_g += delta;
        any_v = true;
      }
      if (any_v && is_better(total_g)) {
        *best_gain = total_g;
        *best_inner_f = d.inner_feature;
        *best_real_f = d.real_feature;
        *best_is_cat = true;
        *best_use_cat_l2 = !use_onehot;
        *best_thr = 0;
        *best_def_left = false;
        *best_cat_bins = sub;
      }
    };

    if (use_onehot) {
      for (int b : active_cats) {
        eval_subset({static_cast<uint32_t>(b)});
      }
    } else if (config->cat_random_search > 0) {
      const int n_cand = static_cast<int>(active_cats.size());
      const int max_sub = std::min<int>(config->max_cat_threshold, (n_cand + 1) / 2);
      std::vector<int> pool(active_cats.begin(), active_cats.end());
      uint64_t rng = ObliviousSplitMix64CUDA(
          (static_cast<uint64_t>(config->extra_seed) << 32) ^
          (tree_counter * 0x9e3779b97f4a7c15ULL) ^
          (static_cast<uint64_t>(depth) << 24) ^
          static_cast<uint64_t>(d.real_feature));
      for (int tr = 0; tr < config->cat_random_search && max_sub > 0; ++tr) {
        const int sub_sz = 1 + static_cast<int>(ObliviousSplitMix64CUDA(++rng) % static_cast<uint64_t>(max_sub));
        for (int j = 0; j < sub_sz; ++j) {
          const int swap_i = j + static_cast<int>(ObliviousSplitMix64CUDA(++rng) % static_cast<uint64_t>(n_cand - j));
          std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(swap_i)]);
        }
        std::vector<uint32_t> sub(static_cast<size_t>(sub_sz));
        for (int j = 0; j < sub_sz; ++j) {
          sub[static_cast<size_t>(j)] = static_cast<uint32_t>(pool[static_cast<size_t>(j)]);
        }
        std::sort(sub.begin(), sub.end());
        eval_subset(sub);
      }
    } else {
      std::sort(active_cats.begin(), active_cats.end(), [&](int a, int b) {
        const double va = glob_g[static_cast<size_t>(a)] / (glob_h[static_cast<size_t>(a)] + config->cat_smooth);
        const double vb = glob_g[static_cast<size_t>(b)] / (glob_h[static_cast<size_t>(b)] + config->cat_smooth);
        if (va != vb) return va < vb;
        return a < b;
      });
      const int n_active = static_cast<int>(active_cats.size());
      const int max_scan = std::min<int>(has_missing_cat ? n_active : (n_active - 1), config->max_cat_threshold);
      std::vector<uint32_t> subset;
      subset.reserve(static_cast<size_t>(max_scan));
      int32_t cur_group_cnt = 0;
      for (int k = 0; k < max_scan; ++k) {
        const int cat_bin = active_cats[static_cast<size_t>(k)];
        subset.push_back(static_cast<uint32_t>(cat_bin));
        cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
        if (cur_group_cnt >= config->min_data_per_group) {
          cur_group_cnt = 0;
          eval_subset(subset);
        }
      }
      subset.clear();
      cur_group_cnt = 0;
      for (int k = 0; k < max_scan; ++k) {
        const int cat_bin = active_cats[static_cast<size_t>(n_active - 1 - k)];
        subset.push_back(static_cast<uint32_t>(cat_bin));
        cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
        if (cur_group_cnt >= config->min_data_per_group) {
          cur_group_cnt = 0;
          eval_subset(subset);
        }
      }
    }
  }
}

}  // namespace

void CUDAObliviousTreeTrainer::Train(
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
    cudaStream_t stream) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);

  const int num_features = train_data->num_features();
  const int target_depth = std::max(1, std::min(config->max_depth, 12));
  const int max_leaves = 1 << target_depth;

  if (num_features <= 0 || num_used_data <= 0) {
    return;
  }

  // Ensure per-row and per-leaf buffers.
  if (d_leaf_ids_.Size() < static_cast<size_t>(num_used_data)) {
    d_leaf_ids_.Resize(static_cast<size_t>(num_used_data));
  }
  if (d_leaf_g_.Size() < static_cast<size_t>(max_leaves)) {
    d_leaf_g_.Resize(static_cast<size_t>(max_leaves));
    d_leaf_h_.Resize(static_cast<size_t>(max_leaves));
    d_leaf_c_.Resize(static_cast<size_t>(max_leaves));
    d_leaf_out_.Resize(static_cast<size_t>(max_leaves));
    d_leaf_gain_.Resize(static_cast<size_t>(max_leaves));
    d_bit_to_tree_leaf_.Resize(static_cast<size_t>(max_leaves));
  }

  // Initialize leaf_ids = 0 and reduce exact root (sum_g, sum_h, cnt).
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, sizeof(int32_t), stream));
  const int init_blocks = std::min<int>(
      1024, std::max<int>(1, (num_used_data + kObliviousBlockSize - 1) / kObliviousBlockSize));
  const bool use_idx = (used_indices != nullptr);
  if (use_idx) {
    if (is_constant_hessian) {
      ObliviousInitRootKernel<true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawData(),
          d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
    } else {
      ObliviousInitRootKernel<true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawData(),
          d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
    }
  } else {
    if (is_constant_hessian) {
      ObliviousInitRootKernel<false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawData(),
          d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
    } else {
      ObliviousInitRootKernel<false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawData(),
          d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_leaf_g(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> h_leaf_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<int32_t> h_leaf_c(static_cast<size_t>(max_leaves), 0);
  std::vector<double> h_leaf_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> h_leaf_gain(static_cast<size_t>(max_leaves), 0.0);

  CopyFromCUDADeviceToHostAsync<double>(h_leaf_g.data(), d_leaf_g_.RawData(), 1, stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<double>(h_leaf_h.data(), d_leaf_h_.RawData(), 1, stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<int32_t>(h_leaf_c.data(), d_leaf_c_.RawData(), 1, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  // Root node is never path-smoothed (matches standard leaf-wise learner).
  h_leaf_out[0] = ObliviousLeafOutputDevice(h_leaf_g[0], h_leaf_h[0], h_leaf_c[0], 0.0, l1, l2, max_delta, 0.0);
  h_leaf_gain[0] = ObliviousLeafGainDevice(h_leaf_g[0], h_leaf_h[0], h_leaf_c[0], 0.0, l1, l2, max_delta, 0.0);
  tree->SetLeafOutput(0, h_leaf_out[0]);

  if (h_leaf_c[0] < 2 * config->min_data_in_leaf) {
    // Stump: write leaf 0 map and materialize retained leaf values cleanly.
    std::vector<CUDATreeHostSplit> empty_splits;
    tree->RebuildFromHostSplits(empty_splits, stream);
    int32_t zero_map = 0;
    CopyFromHostToCUDADeviceAsync<int32_t>(d_bit_to_tree_leaf_.RawData(), &zero_map, 1, stream, __FILE__, __LINE__);
    if (use_idx) {
      ObliviousWriteLeafMapKernel<true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, used_indices, d_leaf_ids_.RawDataReadOnly(),
          d_bit_to_tree_leaf_.RawDataReadOnly(), cuda_data_index_to_leaf_index);
    } else {
      ObliviousWriteLeafMapKernel<false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, nullptr, d_leaf_ids_.RawDataReadOnly(),
          d_bit_to_tree_leaf_.RawDataReadOnly(), cuda_data_index_to_leaf_index);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }

  // Pre-resolve column descriptors for all tree-sampled features once per tree.
  const std::vector<int8_t>& used_bytree = col_sampler->is_feature_used_bytree();
  const bool use_packed_view = !column_data->original_column_view_active() && column_data->packed_column_view_active();
  std::vector<ObliviousFeatureDesc> all_descs;
  all_descs.reserve(static_cast<size_t>(num_features));
  for (int f = 0; f < num_features; ++f) {
    if (!used_bytree[static_cast<size_t>(f)]) {
      continue;
    }
    const int num_bin = train_data->FeatureNumBin(f);
    if (num_bin <= 1) {
      continue;
    }
    const int col = column_data->feature_to_column(f);
    const uint8_t* col_ptr = nullptr;
    uint8_t bit_type = 0;
    uint32_t stride = 0;
    uint8_t shift = 0;
    if (use_packed_view) {
      col_ptr = column_data->packed_column_data(col);
      bit_type = column_data->packed_column_bit_type(col);
      const int raw_stride = column_data->packed_column_stride(col);
      stride = raw_stride > 0 ? static_cast<uint32_t>(raw_stride) : 0u;
      shift = column_data->packed_column_shift(col);
    } else {
      col_ptr = column_data->GetColumnData(col);
      bit_type = column_data->column_bit_type(col);
    }
    if (col_ptr == nullptr) {
      col_ptr = column_data->OriginalColumnPointer(col);
      bit_type = column_data->original_column_bit_type(col);
      stride = 0;
      shift = 0;
    }
    if (col_ptr == nullptr) {
      continue;
    }
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    ObliviousFeatureDesc desc;
    desc.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_ptr));
    desc.col_stride = stride;
    desc.bit_type = bit_type;
    desc.col_shift = shift;
    const MissingType mt = bm->missing_type();
    desc.missing_type = (mt == MissingType::Zero) ? 1u : ((mt == MissingType::NaN) ? 2u : 0u);
    desc.is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
    desc.min_bin = column_data->feature_min_bin(f);
    desc.max_bin = column_data->feature_max_bin(f);
    desc.delta = column_data->feature_offset(f) - desc.min_bin;
    desc.most_freq_bin = column_data->feature_most_freq_bin(f);
    desc.default_bin = bm->GetDefaultBin();
    desc.num_bin = num_bin;
    desc.inner_feature = f;
    desc.real_feature = train_data->RealFeatureIndex(f);
    desc.hist_bin_offset = 0;
    all_descs.push_back(desc);
  }

  std::vector<CUDATreeHostSplit> host_splits;
  host_splits.reserve(static_cast<size_t>(max_leaves - 1));
  // Mapping from current level's bit-order leaf b in [0, 2^d) to Tree leaf ID.
  std::vector<int32_t> bit_to_tree_leaf = {0};
  int next_tree_leaf_id = 1;
  std::vector<int8_t> bynode_scratch;

  for (int d = 0; d < target_depth; ++d) {
    const int num_level_leaves = 1 << d;
    bool any_splittable = false;
    for (int u = 0; u < num_level_leaves; ++u) {
      if (h_leaf_c[static_cast<size_t>(u)] >= 2 * config->min_data_in_leaf) {
        any_splittable = true;
        break;
      }
    }
    if (!any_splittable) {
      break;
    }

    // Upload current level leaf_out and leaf_gain for the GPU split finder.
    CopyFromHostToCUDADeviceAsync<double>(
        d_leaf_out_.RawData(), h_leaf_out.data(), static_cast<size_t>(num_level_leaves), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(
        d_leaf_gain_.RawData(), h_leaf_gain.data(), static_cast<size_t>(num_level_leaves), stream, __FILE__, __LINE__);

    // Filter bynode features for this level if feature_fraction_bynode < 1.0.
    std::vector<ObliviousFeatureDesc> level_descs;
    if (config->feature_fraction_bynode < 1.0 - kEpsilon) {
      const std::vector<int8_t>& mask = col_sampler->GetByNode(tree, bit_to_tree_leaf[0], &bynode_scratch);
      level_descs.reserve(all_descs.size());
      for (const auto& desc : all_descs) {
        if (mask[static_cast<size_t>(desc.inner_feature)]) {
          level_descs.push_back(desc);
        }
      }
    } else {
      level_descs = all_descs;
    }
    if (level_descs.empty()) {
      break;
    }

    double best_gain = kMinScore;
    int best_inner_f = -1;
    int best_real_f = -1;
    bool best_is_cat = false;
    bool best_use_cat_l2 = false;
    uint32_t best_thr = 0;
    bool best_def_left = true;
    std::vector<uint32_t> best_cat_bins;
    ObliviousFeatureDesc best_desc{};

    // Process features in bounded-VRAM chunks.
    const size_t bytes_per_bin_per_leaf = sizeof(double) + sizeof(double) + sizeof(int32_t);
    const uint64_t max_chunk_bins = std::max<uint64_t>(
        1ULL,
        kMaxHistChunkBytes / (static_cast<uint64_t>(num_level_leaves) * bytes_per_bin_per_leaf));

    size_t cursor = 0;
    while (cursor < level_descs.size()) {
      size_t chunk_end = cursor;
      uint64_t chunk_bins = 0;
      while (chunk_end < level_descs.size()) {
        const uint64_t fb = static_cast<uint64_t>(level_descs[chunk_end].num_bin);
        if (chunk_end > cursor && chunk_bins + fb > max_chunk_bins) {
          break;
        }
        level_descs[chunk_end].hist_bin_offset = chunk_bins;
        chunk_bins += fb;
        ++chunk_end;
      }
      const int chunk_n = static_cast<int>(chunk_end - cursor);
      const size_t total_slots = static_cast<size_t>(chunk_bins) * static_cast<size_t>(num_level_leaves);

      if (d_chunk_descs_.Size() < static_cast<size_t>(chunk_n)) {
        d_chunk_descs_.Resize(static_cast<size_t>(chunk_n));
        d_chunk_best_.Resize(static_cast<size_t>(chunk_n));
      }
      if (d_hist_g_.Size() < total_slots) {
        d_hist_g_.Resize(total_slots);
        d_hist_h_.Resize(total_slots);
        d_hist_c_.Resize(total_slots);
      }

      CopyFromHostToCUDADeviceAsync<ObliviousFeatureDesc>(
          d_chunk_descs_.RawData(), level_descs.data() + cursor,
          static_cast<size_t>(chunk_n), stream, __FILE__, __LINE__);
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_g_.RawData(), 0, total_slots * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_h_.RawData(), 0, total_slots * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_c_.RawData(), 0, total_slots * sizeof(int32_t), stream));

      // Choose row-tile parallelism so SMs stay saturated regardless of feature count.
      const int target_blocks = std::max<int>(1, 512 / std::max(1, chunk_n));
      const int max_row_tiles = std::max<int>(1, (num_used_data + kObliviousBlockSize * 4 - 1) / (kObliviousBlockSize * 4));
      const int row_tiles = std::min<int>(std::max<int>(1, target_blocks), std::min<int>(64, max_row_tiles));
      const dim3 hist_grid(static_cast<unsigned int>(chunk_n), static_cast<unsigned int>(row_tiles), 1u);

      if (use_idx) {
        if (is_constant_hessian) {
          ObliviousBuildHistChunkKernel<true, true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        } else {
          ObliviousBuildHistChunkKernel<true, false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        }
      } else {
        if (is_constant_hessian) {
          ObliviousBuildHistChunkKernel<false, true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        } else {
          ObliviousBuildHistChunkKernel<false, false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      ObliviousFindBestNumericalChunkKernel<<<chunk_n, kObliviousBlockSize, 0, stream>>>(
          d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
          d_hist_g_.RawDataReadOnly(), d_hist_h_.RawDataReadOnly(), d_hist_c_.RawDataReadOnly(),
          d_leaf_g_.RawDataReadOnly(), d_leaf_h_.RawDataReadOnly(), d_leaf_c_.RawDataReadOnly(),
          d_leaf_out_.RawDataReadOnly(), d_leaf_gain_.RawDataReadOnly(),
          config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
          l1, l2, max_delta, ps, config->min_gain_to_split,
          config->extra_trees, config->extra_seed, tree_counter, d,
          d_chunk_best_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<ObliviousFeatureBest> h_chunk_best(static_cast<size_t>(chunk_n));
      CopyFromCUDADeviceToHostAsync<ObliviousFeatureBest>(
          h_chunk_best.data(), d_chunk_best_.RawDataReadOnly(),
          static_cast<size_t>(chunk_n), stream, __FILE__, __LINE__);

      // Batch ALL categorical and >512-bin host-scored histograms in this chunk BEFORE the single
      // SynchronizeCUDAStream so a 9-categorical or 34-categorical dataset pays 1 D2H sync per
      // level instead of (1 + num_cat_features) blocking round-trips!
      struct HostHistSlice {
        int chunk_idx;
        size_t host_offset;
        size_t slots;
      };
      std::vector<HostHistSlice> host_slices;
      size_t total_host_slots = 0;
      for (int i = 0; i < chunk_n; ++i) {
        const ObliviousFeatureDesc& fd = level_descs[cursor + static_cast<size_t>(i)];
        if (fd.is_categorical != 0u || fd.num_bin > kMaxSmemBins) {
          const size_t f_slots = static_cast<size_t>(num_level_leaves) * static_cast<size_t>(fd.num_bin);
          host_slices.push_back({i, total_host_slots, f_slots});
          total_host_slots += f_slots;
        }
      }
      std::vector<double> batch_fg(total_host_slots), batch_fh(total_host_slots);
      std::vector<int32_t> batch_fc(total_host_slots);
      for (const auto& sl : host_slices) {
        const ObliviousFeatureDesc& fd = level_descs[cursor + static_cast<size_t>(sl.chunk_idx)];
        const size_t f_off = static_cast<size_t>(fd.hist_bin_offset) * static_cast<size_t>(num_level_leaves);
        CopyFromCUDADeviceToHostAsync<double>(
            batch_fg.data() + sl.host_offset, d_hist_g_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(
            batch_fh.data() + sl.host_offset, d_hist_h_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(
            batch_fc.data() + sl.host_offset, d_hist_c_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
      }
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      size_t host_slice_pos = 0;
      for (int i = 0; i < chunk_n; ++i) {
        const ObliviousFeatureDesc& fd = level_descs[cursor + static_cast<size_t>(i)];
        if (fd.is_categorical != 0u || fd.num_bin > kMaxSmemBins) {
          const auto& sl = host_slices[host_slice_pos++];
          const int prev_f = best_inner_f;
          ScoreHostFeatureFromHist(
              fd, num_level_leaves,
              batch_fg.data() + sl.host_offset, batch_fh.data() + sl.host_offset, batch_fc.data() + sl.host_offset,
              h_leaf_g, h_leaf_h, h_leaf_c, h_leaf_out, h_leaf_gain,
              config, tree_counter, d,
              &best_gain, &best_inner_f, &best_real_f, &best_is_cat, &best_use_cat_l2,
              &best_thr, &best_def_left, &best_cat_bins);
          if (best_inner_f == fd.inner_feature && (prev_f != fd.inner_feature || best_is_cat || fd.num_bin > kMaxSmemBins)) {
            best_desc = fd;
          }
        } else if (h_chunk_best[static_cast<size_t>(i)].valid != 0u) {
          const auto& c = h_chunk_best[static_cast<size_t>(i)];
          const bool better = (best_inner_f < 0) ||
                              (c.total_gain > best_gain) ||
                              (c.total_gain == best_gain && c.real_feature < best_real_f);
          if (better) {
            best_gain = c.total_gain;
            best_inner_f = c.inner_feature;
            best_real_f = c.real_feature;
            best_is_cat = false;
            best_use_cat_l2 = false;
            best_thr = c.threshold;
            best_def_left = (c.default_left != 0u);
            best_cat_bins.clear();
            best_desc = fd;
          }
        }
      }
      cursor = chunk_end;
    }

    if (best_inner_f < 0 || !(best_gain > config->min_gain_to_split)) {
      break;
    }

    // Prepare bitsets if categorical.
    std::vector<uint32_t> cat_bitset_inner;
    std::vector<uint32_t> cat_bitset_real;
    double threshold_double = 0.0;
    if (!best_is_cat) {
      threshold_double = train_data->RealThreshold(best_inner_f, best_thr);
    } else {
      cat_bitset_inner = Common::ConstructBitset(best_cat_bins.data(), static_cast<int>(best_cat_bins.size()));
      std::vector<int> real_cats(best_cat_bins.size());
      for (size_t i = 0; i < best_cat_bins.size(); ++i) {
        real_cats[i] = static_cast<int>(train_data->RealThreshold(best_inner_f, best_cat_bins[i]));
      }
      cat_bitset_real = Common::ConstructBitset(real_cats.data(), static_cast<int>(real_cats.size()));
      if (d_cat_bitset_.Size() < cat_bitset_inner.size()) {
        d_cat_bitset_.Resize(cat_bitset_inner.size());
      }
      CopyFromHostToCUDADeviceAsync<uint32_t>(
          d_cat_bitset_.RawData(), cat_bitset_inner.data(), cat_bitset_inner.size(), stream, __FILE__, __LINE__);
    }

    // Update leaf_ids in-place and reduce exact child (sum_g, sum_h, cnt) for all 2^(d+1) leaves.
    const int next_num_leaves = num_level_leaves * 2;
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(int32_t), stream));

    if (use_idx) {
      if (is_constant_hessian) {
        if (best_is_cat) {
          ObliviousUpdateLeafIdAndSumsKernel<true, true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, best_desc, best_thr, best_def_left,
              d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
              next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsKernel<true, true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, best_desc, best_thr, best_def_left,
              nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      } else {
        if (best_is_cat) {
          ObliviousUpdateLeafIdAndSumsKernel<true, false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, best_desc, best_thr, best_def_left,
              d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
              next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsKernel<true, false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, best_desc, best_thr, best_def_left,
              nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      }
    } else {
      if (is_constant_hessian) {
        if (best_is_cat) {
          ObliviousUpdateLeafIdAndSumsKernel<false, true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, best_desc, best_thr, best_def_left,
              d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
              next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsKernel<false, true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, best_desc, best_thr, best_def_left,
              nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      } else {
        if (best_is_cat) {
          ObliviousUpdateLeafIdAndSumsKernel<false, false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, best_desc, best_thr, best_def_left,
              d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
              next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsKernel<false, false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, best_desc, best_thr, best_def_left,
              nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
              d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> next_g(static_cast<size_t>(next_num_leaves));
    std::vector<double> next_h(static_cast<size_t>(next_num_leaves));
    std::vector<int32_t> next_c(static_cast<size_t>(next_num_leaves));
    CopyFromCUDADeviceToHostAsync<double>(next_g.data(), d_leaf_g_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(next_h.data(), d_leaf_h_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(next_c.data(), d_leaf_c_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);

    const MissingType best_mt = train_data->FeatureBinMapper(best_inner_f)->missing_type();
    std::vector<int32_t> next_bit_to_tree_leaf(static_cast<size_t>(next_num_leaves), 0);
    std::vector<double> next_out(static_cast<size_t>(next_num_leaves), 0.0);
    std::vector<double> next_gain(static_cast<size_t>(next_num_leaves), 0.0);

    for (int u = 0; u < num_level_leaves; ++u) {
      const int left_b = 2 * u;
      const int right_b = 2 * u + 1;
      const double lg = next_g[static_cast<size_t>(left_b)];
      const double lh = next_h[static_cast<size_t>(left_b)];
      const int32_t lc = next_c[static_cast<size_t>(left_b)];
      const double rg = next_g[static_cast<size_t>(right_b)];
      const double rh = next_h[static_cast<size_t>(right_b)];
      const int32_t rc = next_c[static_cast<size_t>(right_b)];

      const double pout = h_leaf_out[static_cast<size_t>(u)];
      const double pgain = h_leaf_gain[static_cast<size_t>(u)];
      const double split_l2 = (best_is_cat && best_use_cat_l2) ? (l2 + config->cat_l2) : l2;
      const double lout = ObliviousLeafOutputDevice(lg, lh, lc, pout, l1, split_l2, max_delta, ps);
      const double rout = ObliviousLeafOutputDevice(rg, rh, rc, pout, l1, split_l2, max_delta, ps);
      const double lgain_split = ObliviousLeafGainDevice(lg, lh, lc, pout, l1, split_l2, max_delta, ps);
      const double rgain_split = ObliviousLeafGainDevice(rg, rh, rc, pout, l1, split_l2, max_delta, ps);
      const double lgain_val = ObliviousLeafGainDevice(lg, lh, lc, pout, l1, l2, max_delta, ps);
      const double rgain_val = ObliviousLeafGainDevice(rg, rh, rc, pout, l1, l2, max_delta, ps);
      const double node_gain = (lc > 0 && rc > 0) ? std::max(0.0, lgain_split + rgain_split - pgain) : 0.0;

      const int32_t tree_leaf_l = bit_to_tree_leaf[static_cast<size_t>(u)];
      const int32_t tree_leaf_r = next_tree_leaf_id++;
      next_bit_to_tree_leaf[static_cast<size_t>(left_b)] = tree_leaf_l;
      next_bit_to_tree_leaf[static_cast<size_t>(right_b)] = tree_leaf_r;
      next_out[static_cast<size_t>(left_b)] = lout;
      next_out[static_cast<size_t>(right_b)] = rout;
      next_gain[static_cast<size_t>(left_b)] = lgain_val;
      next_gain[static_cast<size_t>(right_b)] = rgain_val;

      CUDATreeHostSplit s;
      s.leaf_index = tree_leaf_l;
      s.real_feature_index = best_real_f;
      s.real_threshold = threshold_double;
      s.missing_type = static_cast<int>(best_mt);
      s.inner_feature_index = best_inner_f;
      s.threshold_in_bin = best_thr;
      s.gain = node_gain;
      s.default_left = best_def_left ? 1u : 0u;
      s.left_sum_hessians = lh;
      s.right_sum_hessians = rh;
      s.left_count = lc;
      s.right_count = rc;
      s.left_value = lout;
      s.right_value = rout;
      if (best_is_cat) {
        s.num_cat_threshold = static_cast<int>(best_cat_bins.size());
        s.cat_bitset = cat_bitset_real;
        s.cat_bitset_inner = cat_bitset_inner;
      }
      host_splits.push_back(std::move(s));
    }

    for (int i = 0; i < next_num_leaves; ++i) {
      h_leaf_g[static_cast<size_t>(i)] = next_g[static_cast<size_t>(i)];
      h_leaf_h[static_cast<size_t>(i)] = next_h[static_cast<size_t>(i)];
      h_leaf_c[static_cast<size_t>(i)] = next_c[static_cast<size_t>(i)];
      h_leaf_out[static_cast<size_t>(i)] = next_out[static_cast<size_t>(i)];
      h_leaf_gain[static_cast<size_t>(i)] = next_gain[static_cast<size_t>(i)];
    }
    bit_to_tree_leaf.swap(next_bit_to_tree_leaf);
  }

  // Materialize the complete CUDATree (host arrays + retained GPU leaf values on stream).
  tree->RebuildFromHostSplits(host_splits, stream);

  // Write per-row tree leaf IDs into cuda_data_index_to_leaf_index for GPU UpdateTrainScore.
  CopyFromHostToCUDADeviceAsync<int32_t>(
      d_bit_to_tree_leaf_.RawData(), bit_to_tree_leaf.data(), bit_to_tree_leaf.size(), stream, __FILE__, __LINE__);
  if (use_idx) {
    ObliviousWriteLeafMapKernel<true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
        num_used_data, used_indices, d_leaf_ids_.RawDataReadOnly(),
        d_bit_to_tree_leaf_.RawDataReadOnly(), cuda_data_index_to_leaf_index);
  } else {
    ObliviousWriteLeafMapKernel<false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
        num_used_data, nullptr, d_leaf_ids_.RawDataReadOnly(),
        d_bit_to_tree_leaf_.RawDataReadOnly(), cuda_data_index_to_leaf_index);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
