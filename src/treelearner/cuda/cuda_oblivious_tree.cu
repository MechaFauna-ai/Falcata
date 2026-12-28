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
constexpr int kMaxSmemBins = 1024;
constexpr int kMaxSmemHistSlots = 512;        // 512 * (8 + 8 + 4) = 10 KB shared memory
constexpr int kMaxSmemQuantI32Slots = 2048;   // 2048 * (4 + 4 + 4) = 24 KB shared memory (fits depth 0..3 @ 256 bins)
constexpr int kMaxSmemQuantI64Slots = 1024;   // 1024 * (8 + 8 + 4) = 20 KB shared memory
constexpr size_t kMaxHistChunkBytes = static_cast<size_t>(128) * 1024 * 1024;  // 128 MiB cap

__device__ __forceinline__ void ObliviousUnpackGH(const uint32_t packed, int32_t* qg, int32_t* qh) {
  *qh = static_cast<int32_t>(static_cast<int16_t>(packed & 0xffffu));
  *qg = static_cast<int32_t>(static_cast<int16_t>(packed >> 16));
}

__device__ __forceinline__ void ObliviousAtomicAddInt64(int64_t* addr, const int64_t val) {
  atomicAdd(reinterpret_cast<unsigned long long*>(addr),  // NOLINT(runtime/int)
            static_cast<unsigned long long>(val));        // NOLINT(runtime/int)
}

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
    int32_t* __restrict__ hist_c,
    const ObliviousWholeMeta* __restrict__ whole_meta = nullptr) {
  if (whole_meta != nullptr && whole_meta->stopped != 0) {
    return;
  }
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
    ObliviousFeatureBest* __restrict__ out_best,
    const ObliviousWholeMeta* __restrict__ whole_meta = nullptr) {
  if (whole_meta != nullptr && whole_meta->stopped != 0) {
    return;
  }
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

template <bool USE_INDICES>
__global__ void ObliviousInitRootQuantKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint32_t* __restrict__ packed_gh,
    uint16_t* __restrict__ leaf_ids,
    int64_t* __restrict__ root_qg,
    int64_t* __restrict__ root_qh,
    int32_t* __restrict__ root_c) {
  __shared__ int64_t s_qg[kObliviousBlockSize];
  __shared__ int64_t s_qh[kObliviousBlockSize];
  __shared__ int32_t s_c[kObliviousBlockSize];

  int64_t lqg = 0;
  int64_t lqh = 0;
  int32_t lc = 0;

  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    leaf_ids[i] = 0u;
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    int32_t qg = 0;
    int32_t qh = 0;
    ObliviousUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    lqg += static_cast<int64_t>(qg);
    lqh += static_cast<int64_t>(qh);
    ++lc;
  }
  s_qg[threadIdx.x] = lqg;
  s_qh[threadIdx.x] = lqh;
  s_c[threadIdx.x] = lc;
  __syncthreads();

  for (int offset = kObliviousBlockSize >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_qg[threadIdx.x] += s_qg[threadIdx.x + offset];
      s_qh[threadIdx.x] += s_qh[threadIdx.x + offset];
      s_c[threadIdx.x] += s_c[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    ObliviousAtomicAddInt64(root_qg, s_qg[0]);
    ObliviousAtomicAddInt64(root_qh, s_qh[0]);
    atomicAdd(root_c, s_c[0]);
  }
}

template <bool USE_INDICES>
__global__ void ObliviousBuildHistChunkQuantI32Kernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint32_t* __restrict__ packed_gh,
    const uint16_t* __restrict__ leaf_ids,
    const ObliviousFeatureDesc* __restrict__ descs,
    const int num_level_leaves,
    int64_t* __restrict__ hist_qg,
    int64_t* __restrict__ hist_qh,
    int32_t* __restrict__ hist_c,
    const ObliviousWholeMeta* __restrict__ whole_meta = nullptr) {
  if (whole_meta != nullptr && whole_meta->stopped != 0) {
    return;
  }
  const int f_idx = blockIdx.x;
  const ObliviousFeatureDesc d = descs[f_idx];
  const int num_bin = d.num_bin;
  const uint64_t total_slots = static_cast<uint64_t>(num_level_leaves) * static_cast<uint64_t>(num_bin);
  const uint64_t base_slot = d.hist_bin_offset * static_cast<uint64_t>(num_level_leaves);

  const bool use_smem = (total_slots <= static_cast<uint64_t>(kMaxSmemQuantI32Slots));
  __shared__ int32_t s_qg[kMaxSmemQuantI32Slots];
  __shared__ int32_t s_qh[kMaxSmemQuantI32Slots];
  __shared__ int32_t s_c[kMaxSmemQuantI32Slots];

  if (use_smem) {
    for (int s = threadIdx.x; s < static_cast<int>(total_slots); s += blockDim.x) {
      s_qg[s] = 0;
      s_qh[s] = 0;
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
    int32_t qg = 0;
    int32_t qh = 0;
    ObliviousUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    const uint64_t local_slot = static_cast<uint64_t>(leaf) * static_cast<uint64_t>(num_bin) + static_cast<uint64_t>(bin);
    if (use_smem) {
      atomicAdd(&s_qg[local_slot], qg);
      atomicAdd(&s_qh[local_slot], qh);
      atomicAdd(&s_c[local_slot], 1);
    } else {
      const uint64_t gslot = base_slot + local_slot;
      ObliviousAtomicAddInt64(&hist_qg[gslot], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&hist_qh[gslot], static_cast<int64_t>(qh));
      atomicAdd(&hist_c[gslot], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < static_cast<int>(total_slots); s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        const uint64_t gslot = base_slot + static_cast<uint64_t>(s);
        ObliviousAtomicAddInt64(&hist_qg[gslot], static_cast<int64_t>(s_qg[s]));
        ObliviousAtomicAddInt64(&hist_qh[gslot], static_cast<int64_t>(s_qh[s]));
        atomicAdd(&hist_c[gslot], c);
      }
    }
  }
}

template <bool USE_INDICES>
__global__ void ObliviousBuildHistChunkQuantI64Kernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint32_t* __restrict__ packed_gh,
    const uint16_t* __restrict__ leaf_ids,
    const ObliviousFeatureDesc* __restrict__ descs,
    const int num_level_leaves,
    int64_t* __restrict__ hist_qg,
    int64_t* __restrict__ hist_qh,
    int32_t* __restrict__ hist_c,
    const ObliviousWholeMeta* __restrict__ whole_meta = nullptr) {
  if (whole_meta != nullptr && whole_meta->stopped != 0) {
    return;
  }
  const int f_idx = blockIdx.x;
  const ObliviousFeatureDesc d = descs[f_idx];
  const int num_bin = d.num_bin;
  const uint64_t total_slots = static_cast<uint64_t>(num_level_leaves) * static_cast<uint64_t>(num_bin);
  const uint64_t base_slot = d.hist_bin_offset * static_cast<uint64_t>(num_level_leaves);

  const bool use_smem = (total_slots <= static_cast<uint64_t>(kMaxSmemQuantI64Slots));
  __shared__ int64_t s_qg[kMaxSmemQuantI64Slots];
  __shared__ int64_t s_qh[kMaxSmemQuantI64Slots];
  __shared__ int32_t s_c[kMaxSmemQuantI64Slots];

  if (use_smem) {
    for (int s = threadIdx.x; s < static_cast<int>(total_slots); s += blockDim.x) {
      s_qg[s] = 0;
      s_qh[s] = 0;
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
    int32_t qg = 0;
    int32_t qh = 0;
    ObliviousUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    const uint64_t local_slot = static_cast<uint64_t>(leaf) * static_cast<uint64_t>(num_bin) + static_cast<uint64_t>(bin);
    if (use_smem) {
      ObliviousAtomicAddInt64(&s_qg[local_slot], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&s_qh[local_slot], static_cast<int64_t>(qh));
      atomicAdd(&s_c[local_slot], 1);
    } else {
      const uint64_t gslot = base_slot + local_slot;
      ObliviousAtomicAddInt64(&hist_qg[gslot], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&hist_qh[gslot], static_cast<int64_t>(qh));
      atomicAdd(&hist_c[gslot], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < static_cast<int>(total_slots); s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        const uint64_t gslot = base_slot + static_cast<uint64_t>(s);
        ObliviousAtomicAddInt64(&hist_qg[gslot], s_qg[s]);
        ObliviousAtomicAddInt64(&hist_qh[gslot], s_qh[s]);
        atomicAdd(&hist_c[gslot], c);
      }
    }
  }
}

// Deterministic, zero-FP-atomic quantized numerical split finder.
// Mutates hist_qg/hist_qh/hist_c in-place into per-leaf inclusive prefix sums ONLY for
// numerical features with num_bin <= kMaxSmemBins (categorical and >kMaxSmemBins features
// remain untouched for host scoring).
__global__ void ObliviousFindBestNumericalChunkQuantKernel(
    const ObliviousFeatureDesc* __restrict__ descs,
    const int num_level_leaves,
    int64_t* __restrict__ hist_qg,
    int64_t* __restrict__ hist_qh,
    int32_t* __restrict__ hist_c,
    const int64_t* __restrict__ leaf_qg,
    const int64_t* __restrict__ leaf_qh,
    const int32_t* __restrict__ leaf_c,
    const double* __restrict__ leaf_out,
    const double* __restrict__ leaf_gain,
    const double grad_scale_in,
    const double hess_scale_in,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double l2_eff_in,
    const double max_delta_step,
    const double path_smooth,
    const double min_gain_to_split,
    const bool extra_trees,
    const int extra_seed,
    const uint64_t tree_counter,
    const int depth,
    ObliviousFeatureBest* __restrict__ out_best,
    const ObliviousWholeMeta* __restrict__ whole_meta = nullptr) {
  if (whole_meta != nullptr && whole_meta->stopped != 0) {
    return;
  }
  const double grad_scale = (whole_meta != nullptr) ? whole_meta->grad_scale : grad_scale_in;
  const double hess_scale = (whole_meta != nullptr) ? whole_meta->hess_scale : hess_scale_in;
  const double l2_eff = (whole_meta != nullptr) ? whole_meta->l2_eff : l2_eff_in;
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

  const uint64_t feat_base = d.hist_bin_offset * static_cast<uint64_t>(num_level_leaves);

  // Phase 1: Exact integer inclusive prefix scan per leaf (in-place).
  for (int u = threadIdx.x; u < num_level_leaves; u += blockDim.x) {
    const uint64_t u_base = feat_base + static_cast<uint64_t>(u) * static_cast<uint64_t>(num_bin);
    int64_t acc_g = 0;
    int64_t acc_h = 0;
    int32_t acc_c = 0;
    for (int b = 0; b < num_bin; ++b) {
      const uint64_t idx = u_base + static_cast<uint64_t>(b);
      acc_g += hist_qg[idx];
      acc_h += hist_qh[idx];
      acc_c += hist_c[idx];
      hist_qg[idx] = acc_g;
      hist_qh[idx] = acc_h;
      hist_c[idx] = acc_c;
    }
  }
  __syncthreads();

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

  // Phase 2: Embarrassingly parallel threshold evaluation in exact deterministic leaf order.
  double t_best_gain = kMinScore;
  uint32_t t_best_thr = 0;
  uint8_t t_best_dir = 2;
  uint8_t t_best_valid = 0;

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (max_thr < 0) {
      continue;
    }
    for (int thr = threadIdx.x; thr <= max_thr; thr += blockDim.x) {
      if (forced_thr >= 0 && thr != forced_thr) {
        continue;
      }
      if (is_zero_missing && static_cast<uint32_t>(thr) == d.default_bin &&
          !(def_left && d.default_bin == 0u)) {
        continue;
      }
      double total_gain = 0.0;
      uint8_t valid_flags = 0u;
      for (int u = 0; u < num_level_leaves; ++u) {
        const int32_t pcnt = leaf_c[u];
        if (pcnt <= 0) {
          continue;
        }
        const uint64_t u_base = feat_base + static_cast<uint64_t>(u) * static_cast<uint64_t>(num_bin);
        int64_t lq_g = hist_qg[u_base + static_cast<uint64_t>(thr)];
        int64_t lq_h = hist_qh[u_base + static_cast<uint64_t>(thr)];
        int32_t lc = hist_c[u_base + static_cast<uint64_t>(thr)];
        if (is_nan_missing && def_left) {
          const int m = num_bin - 1;
          const uint64_t m_idx = u_base + static_cast<uint64_t>(m);
          lq_g += hist_qg[m_idx] - hist_qg[m_idx - 1];
          lq_h += hist_qh[m_idx] - hist_qh[m_idx - 1];
          lc += hist_c[m_idx] - hist_c[m_idx - 1];
        } else if (is_zero_missing && static_cast<int>(d.default_bin) < num_bin) {
          const int m = static_cast<int>(d.default_bin);
          const uint64_t m_idx = u_base + static_cast<uint64_t>(m);
          if (def_left && thr < m) {
            lq_g += hist_qg[m_idx] - (m > 0 ? hist_qg[m_idx - 1] : 0LL);
            lq_h += hist_qh[m_idx] - (m > 0 ? hist_qh[m_idx - 1] : 0LL);
            lc += hist_c[m_idx] - (m > 0 ? hist_c[m_idx - 1] : 0);
          } else if (!def_left && thr >= m) {
            lq_g -= hist_qg[m_idx] - (m > 0 ? hist_qg[m_idx - 1] : 0LL);
            lq_h -= hist_qh[m_idx] - (m > 0 ? hist_qh[m_idx - 1] : 0LL);
            lc -= hist_c[m_idx] - (m > 0 ? hist_c[m_idx - 1] : 0);
          }
        }
        const int32_t rc = pcnt - lc;
        if (lc == 0 || rc == 0) {
          continue;
        }
        const double lh = static_cast<double>(lq_h) * hess_scale;
        const double rh = static_cast<double>(leaf_qh[u] - lq_h) * hess_scale;
        if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
            lh < min_sum_hess || rh < min_sum_hess) {
          valid_flags |= 2u;
          break;
        }
        const double lg = static_cast<double>(lq_g) * grad_scale;
        const double rg = static_cast<double>(leaf_qg[u] - lq_g) * grad_scale;
        const double pout = leaf_out[u];
        const double pgain = leaf_gain[u];
        const double delta =
            ObliviousLeafGainDevice(lg, lh, lc, pout, lambda_l1, l2_eff, max_delta_step, path_smooth) +
            ObliviousLeafGainDevice(rg, rh, rc, pout, lambda_l1, l2_eff, max_delta_step, path_smooth) -
            pgain;
        total_gain += delta;
        valid_flags |= 1u;
      }
      if (valid_flags == 1u && total_gain > min_gain_to_split) {
        const uint8_t cur_dir = static_cast<uint8_t>(dir);
        const bool better = (!t_best_valid) ||
                            (total_gain > t_best_gain) ||
                            (total_gain == t_best_gain &&
                             (cur_dir < t_best_dir ||
                              (cur_dir == t_best_dir && static_cast<uint32_t>(thr) < t_best_thr)));
        if (better) {
          t_best_gain = total_gain;
          t_best_thr = static_cast<uint32_t>(thr);
          t_best_dir = cur_dir;
          t_best_valid = 1u;
        }
      }
    }
  }

  // Phase 3: Deterministic block reduction with exact (gain, dir, thr) tie-breaking.
  __shared__ double s_red_gain[kObliviousBlockSize];
  __shared__ uint32_t s_red_thr[kObliviousBlockSize];
  __shared__ uint8_t s_red_dir[kObliviousBlockSize];
  __shared__ uint8_t s_red_valid[kObliviousBlockSize];

  s_red_gain[threadIdx.x] = t_best_gain;
  s_red_thr[threadIdx.x] = t_best_thr;
  s_red_dir[threadIdx.x] = t_best_dir;
  s_red_valid[threadIdx.x] = t_best_valid;
  __syncthreads();

  for (int offset = kObliviousBlockSize >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const int o = threadIdx.x + offset;
      if (s_red_valid[o] != 0u) {
        const bool take =
            (s_red_valid[threadIdx.x] == 0u) ||
            (s_red_gain[o] > s_red_gain[threadIdx.x]) ||
            (s_red_gain[o] == s_red_gain[threadIdx.x] &&
             (s_red_dir[o] < s_red_dir[threadIdx.x] ||
              (s_red_dir[o] == s_red_dir[threadIdx.x] && s_red_thr[o] < s_red_thr[threadIdx.x])));
        if (take) {
          s_red_gain[threadIdx.x] = s_red_gain[o];
          s_red_thr[threadIdx.x] = s_red_thr[o];
          s_red_dir[threadIdx.x] = s_red_dir[o];
          s_red_valid[threadIdx.x] = 1u;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    ObliviousFeatureBest res;
    res.total_gain = s_red_valid[0] ? s_red_gain[0] : kMinScore;
    res.threshold = s_red_valid[0] ? s_red_thr[0] : 0u;
    res.inner_feature = d.inner_feature;
    res.real_feature = d.real_feature;
    res.default_left = (num_dirs == 1) ? 1u : (s_red_dir[0] == 0u ? 1u : 0u);
    res.valid = s_red_valid[0];
    res.pad = 0;
    out_best[f_idx] = res;
  }
}

template <bool USE_INDICES, bool IS_CAT>
__global__ void ObliviousUpdateLeafIdAndSumsQuantKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint32_t* __restrict__ packed_gh,
    const ObliviousFeatureDesc desc,
    const uint32_t threshold,
    const bool default_left,
    const uint32_t* __restrict__ cat_bitset,
    const int cat_bitset_len,
    const int next_num_leaves,
    uint16_t* __restrict__ leaf_ids,
    int64_t* __restrict__ next_leaf_qg,
    int64_t* __restrict__ next_leaf_qh,
    int32_t* __restrict__ next_leaf_c) {
  const bool use_smem = (next_num_leaves <= kMaxSmemQuantI64Slots);
  __shared__ int64_t s_qg[kMaxSmemQuantI64Slots];
  __shared__ int64_t s_qh[kMaxSmemQuantI64Slots];
  __shared__ int32_t s_c[kMaxSmemQuantI64Slots];

  if (use_smem) {
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      s_qg[s] = 0;
      s_qh[s] = 0;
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
    int32_t qg = 0;
    int32_t qh = 0;
    ObliviousUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    if (use_smem) {
      ObliviousAtomicAddInt64(&s_qg[new_leaf], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&s_qh[new_leaf], static_cast<int64_t>(qh));
      atomicAdd(&s_c[new_leaf], 1);
    } else {
      ObliviousAtomicAddInt64(&next_leaf_qg[new_leaf], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&next_leaf_qh[new_leaf], static_cast<int64_t>(qh));
      atomicAdd(&next_leaf_c[new_leaf], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        ObliviousAtomicAddInt64(&next_leaf_qg[s], s_qg[s]);
        ObliviousAtomicAddInt64(&next_leaf_qh[s], s_qh[s]);
        atomicAdd(&next_leaf_c[s], c);
      }
    }
  }
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousRenewLeafExactSumsKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const uint16_t* __restrict__ leaf_ids,
    const int num_final_leaves,
    double* __restrict__ exact_g,
    double* __restrict__ exact_h,
    int32_t* __restrict__ exact_c) {
  const bool use_smem = (num_final_leaves <= kMaxSmemHistSlots);
  __shared__ double s_g[kMaxSmemHistSlots];
  __shared__ double s_h[kMaxSmemHistSlots];
  __shared__ int32_t s_c[kMaxSmemHistSlots];

  if (use_smem) {
    for (int s = threadIdx.x; s < num_final_leaves; s += blockDim.x) {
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
    const uint16_t leaf = __ldg(leaf_ids + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (use_smem) {
      atomicAdd(&s_g[leaf], g);
      atomicAdd(&s_h[leaf], h);
      atomicAdd(&s_c[leaf], 1);
    } else {
      atomicAdd(&exact_g[leaf], g);
      atomicAdd(&exact_h[leaf], h);
      atomicAdd(&exact_c[leaf], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < num_final_leaves; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        atomicAdd(&exact_g[s], s_g[s]);
        atomicAdd(&exact_h[s], s_h[s]);
        atomicAdd(&exact_c[s], c);
      }
    }
  }
}

// Deterministic, zero-FP-atomic exact leaf renewal reduction (1 block per final leaf).
// Each thread accumulates in strictly increasing row index order, followed by a fixed
// binary-tree block reduction, making deterministic=true + quant_train_renew_leaf=true
// bit-identical across runs.
template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousRenewLeafExactSumsDetKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const uint16_t* __restrict__ leaf_ids,
    double* __restrict__ exact_g,
    double* __restrict__ exact_h,
    int32_t* __restrict__ exact_c) {
  const uint16_t target_leaf = static_cast<uint16_t>(blockIdx.x);
  __shared__ double s_g[kObliviousBlockSize];
  __shared__ double s_h[kObliviousBlockSize];
  __shared__ int32_t s_c[kObliviousBlockSize];

  double lg = 0.0;
  double lh = 0.0;
  int32_t lc = 0;
  for (size_t i = static_cast<size_t>(threadIdx.x);
       i < static_cast<size_t>(num_used_data);
       i += static_cast<size_t>(blockDim.x)) {
    if (__ldg(leaf_ids + i) == target_leaf) {
      const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
      lg += static_cast<double>(__ldg(gradients + row));
      lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      ++lc;
    }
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
    exact_g[target_leaf] = s_g[0];
    exact_h[target_leaf] = s_h[0];
    exact_c[target_leaf] = s_c[0];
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
    std::vector<uint32_t>* best_cat_bins,
    const double extra_l2 = 0.0,
    const double feature_penalty = 0.0) {
  const int num_bin = d.num_bin;
  const int32_t min_data = config->min_data_in_leaf;
  const double min_hess = config->min_sum_hessian_in_leaf;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2 + extra_l2;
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
        const double adj_g = gain_sum[static_cast<size_t>(thr)] - feature_penalty;
        if (has_valid[static_cast<size_t>(thr)] == 1u && is_better(adj_g)) {
          *best_gain = adj_g;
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
      const double adj_g = total_g - feature_penalty;
      if (any_v && is_better(adj_g)) {
        *best_gain = adj_g;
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
        const double da = glob_h[static_cast<size_t>(a)] + config->cat_smooth;
        const double db = glob_h[static_cast<size_t>(b)] + config->cat_smooth;
        const double va = (da > kEpsilon) ? (glob_g[static_cast<size_t>(a)] / da) : 0.0;
        const double vb = (db > kEpsilon) ? (glob_g[static_cast<size_t>(b)] / db) : 0.0;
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

// Device-only non-FMA leaf output & gain helpers that match host -ffp-contract=off
// bit-for-bit on every IEEE-754 double (including max_delta_step > 0 and path_smooth > 0).
__device__ inline double ObliviousLeafOutputHostExact(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return parent_out;
  }
  const double denom = __dadd_rn(sum_h, l2);
  if (!(denom > kEpsilon)) {
    return parent_out;
  }
  const double reg_s = fmax(0.0, __dsub_rn(fabs(sum_g), l1));
  const double g = (sum_g >= 0.0) ? reg_s : -reg_s;
  double ret = __ddiv_rn(-g, denom);
  if (max_delta_step > 0.0 && fabs(ret) > max_delta_step) {
    ret = (ret >= 0.0) ? max_delta_step : -max_delta_step;
  }
  if (path_smooth > kEpsilon) {
    const double n_over_ps = __ddiv_rn(static_cast<double>(cnt), path_smooth);
    const double ps_denom = __dadd_rn(n_over_ps, 1.0);
    const double term1 = __ddiv_rn(__dmul_rn(ret, n_over_ps), ps_denom);
    const double term2 = __ddiv_rn(parent_out, ps_denom);
    ret = __dadd_rn(term1, term2);
  }
  return ret;
}

__device__ inline double ObliviousLeafGainHostExact(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return 0.0;
  }
  const double denom = __dadd_rn(sum_h, l2);
  if (!(denom > kEpsilon)) {
    return 0.0;
  }
  const double reg_s = fmax(0.0, __dsub_rn(fabs(sum_g), l1));
  const double g = (sum_g >= 0.0) ? reg_s : -reg_s;
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > kEpsilon);
  if (!use_max && !use_smooth) {
    return __ddiv_rn(__dmul_rn(g, g), denom);
  }
  const double out = ObliviousLeafOutputHostExact(
      sum_g, sum_h, cnt, parent_out, l1, l2, max_delta_step, path_smooth);
  const double t1 = __dmul_rn(__dmul_rn(2.0, g), out);
  const double t2 = __dmul_rn(denom, out);
  const double t3 = __dmul_rn(t2, out);
  return -__dadd_rn(t1, t3);
}

// ------------------------------------------------------------------ Whole-device zero-sync oblivious kernels

template <bool USE_QUANT>
__global__ void ObliviousInitRootMetaKernel(
    const int64_t* __restrict__ leaf_qg,
    const int64_t* __restrict__ leaf_qh,
    const double* __restrict__ leaf_g,
    const double* __restrict__ leaf_h,
    const int32_t* __restrict__ leaf_c,
    const score_t* __restrict__ grad_scale_ptr,
    const score_t* __restrict__ hess_scale_ptr,
    const double hessian_ridge_quanta,
    const double l1,
    const double l2,
    const double max_delta,
    const int32_t min_data_in_leaf,
    double* __restrict__ leaf_out,
    double* __restrict__ leaf_gain,
    int32_t* __restrict__ bit_to_tree_leaf,
    ObliviousWholeMeta* __restrict__ meta) {
  if (threadIdx.x != 0) return;
  double grad_scale = 1.0;
  double hess_scale = 1.0;
  double extra_l2 = 0.0;
  double g0 = 0.0;
  double h0 = 0.0;
  const int32_t c0 = leaf_c[0];
  if constexpr (USE_QUANT) {
    grad_scale = static_cast<double>(*grad_scale_ptr);
    hess_scale = static_cast<double>(*hess_scale_ptr);
    extra_l2 = __dmul_rn(hessian_ridge_quanta, hess_scale);
    g0 = __dmul_rn(static_cast<double>(leaf_qg[0]), grad_scale);
    h0 = __dmul_rn(static_cast<double>(leaf_qh[0]), hess_scale);
  } else {
    g0 = leaf_g[0];
    h0 = leaf_h[0];
  }
  const double l2_eff = __dadd_rn(l2, extra_l2);
  const double out0 = ObliviousLeafOutputHostExact(g0, h0, c0, 0.0, l1, l2, max_delta, 0.0);
  const double gain0 = ObliviousLeafGainHostExact(g0, h0, c0, 0.0, l1, l2_eff, max_delta, 0.0);
  leaf_out[0] = out0;
  leaf_gain[0] = gain0;
  bit_to_tree_leaf[0] = 0;

  meta->actual_depth = 0;
  meta->stopped = (c0 >= 2 * min_data_in_leaf) ? 0 : 1;
  meta->root_c = c0;
  meta->pad = 0;
  meta->root_g = g0;
  meta->root_h = h0;
  meta->root_out = out0;
  meta->root_gain = gain0;
  meta->grad_scale = grad_scale;
  meta->hess_scale = hess_scale;
  meta->l2_eff = l2_eff;
}

__global__ void ObliviousZeroHistIfActiveQuantKernel(
    const ObliviousWholeMeta* __restrict__ meta,
    const size_t total_slots,
    int64_t* __restrict__ hist_qg,
    int64_t* __restrict__ hist_qh,
    int32_t* __restrict__ hist_c) {
  if (meta->stopped != 0) return;
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_slots; i += stride) {
    hist_qg[i] = 0;
    hist_qh[i] = 0;
    hist_c[i] = 0;
  }
}

__global__ void ObliviousZeroHistIfActiveKernel(
    const ObliviousWholeMeta* __restrict__ meta,
    const size_t total_slots,
    double* __restrict__ hist_g,
    double* __restrict__ hist_h,
    int32_t* __restrict__ hist_c) {
  if (meta->stopped != 0) return;
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_slots; i += stride) {
    hist_g[i] = 0.0;
    hist_h[i] = 0.0;
    hist_c[i] = 0;
  }
}

template <bool USE_QUANT>
__global__ void ObliviousSelectBestSplitKernel(
    const ObliviousFeatureBest* __restrict__ chunk_best,
    const int num_features,
    const int depth,
    const double min_gain_to_split,
    ObliviousWholeMeta* __restrict__ meta,
    ObliviousDeviceSplit* __restrict__ level_splits,
    int64_t* __restrict__ leaf_qg,
    int64_t* __restrict__ leaf_qh,
    double* __restrict__ leaf_g,
    double* __restrict__ leaf_h,
    int32_t* __restrict__ leaf_c) {
  if (meta->stopped != 0) return;

  __shared__ double s_gain[kObliviousBlockSize];
  __shared__ uint32_t s_thr[kObliviousBlockSize];
  __shared__ int32_t s_inner[kObliviousBlockSize];
  __shared__ int32_t s_real[kObliviousBlockSize];
  __shared__ int32_t s_idx[kObliviousBlockSize];
  __shared__ uint8_t s_def_left[kObliviousBlockSize];
  __shared__ uint8_t s_valid[kObliviousBlockSize];

  double b_gain = kMinScore;
  uint32_t b_thr = 0u;
  int32_t b_inner = -1;
  int32_t b_real = 0;
  int32_t b_idx = -1;
  uint8_t b_def_left = 1u;
  uint8_t b_valid = 0u;

  for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
    const ObliviousFeatureBest c = chunk_best[i];
    if (c.valid != 0u) {
      const bool better = (b_valid == 0u) ||
                          (c.total_gain > b_gain) ||
                          (c.total_gain == b_gain && c.real_feature < b_real);
      if (better) {
        b_gain = c.total_gain;
        b_thr = c.threshold;
        b_inner = c.inner_feature;
        b_real = c.real_feature;
        b_idx = i;
        b_def_left = c.default_left;
        b_valid = 1u;
      }
    }
  }

  s_gain[threadIdx.x] = b_gain;
  s_thr[threadIdx.x] = b_thr;
  s_inner[threadIdx.x] = b_inner;
  s_real[threadIdx.x] = b_real;
  s_idx[threadIdx.x] = b_idx;
  s_def_left[threadIdx.x] = b_def_left;
  s_valid[threadIdx.x] = b_valid;
  __syncthreads();

  for (int offset = kObliviousBlockSize >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const int o = threadIdx.x + offset;
      if (s_valid[o] != 0u) {
        const bool take = (s_valid[threadIdx.x] == 0u) ||
                          (s_gain[o] > s_gain[threadIdx.x]) ||
                          (s_gain[o] == s_gain[threadIdx.x] && s_real[o] < s_real[threadIdx.x]);
        if (take) {
          s_gain[threadIdx.x] = s_gain[o];
          s_thr[threadIdx.x] = s_thr[o];
          s_inner[threadIdx.x] = s_inner[o];
          s_real[threadIdx.x] = s_real[o];
          s_idx[threadIdx.x] = s_idx[o];
          s_def_left[threadIdx.x] = s_def_left[o];
          s_valid[threadIdx.x] = 1u;
        }
      }
    }
    __syncthreads();
  }

  const bool split_ok = (s_valid[0] != 0u && s_inner[0] >= 0 && (s_gain[0] > min_gain_to_split));
  if (threadIdx.x == 0) {
    if (!split_ok) {
      meta->stopped = 1;
    } else {
      ObliviousDeviceSplit sp;
      sp.total_gain = s_gain[0];
      sp.threshold = s_thr[0];
      sp.inner_feature = s_inner[0];
      sp.real_feature = s_real[0];
      sp.desc_idx = s_idx[0];
      sp.default_left = s_def_left[0];
      sp.valid = 1u;
      sp.pad = 0u;
      level_splits[depth] = sp;
      meta->actual_depth = depth + 1;
    }
  }
  if (split_ok) {
    const int next_num_leaves = 1 << (depth + 1);
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      if constexpr (USE_QUANT) {
        leaf_qg[s] = 0;
        leaf_qh[s] = 0;
      } else {
        leaf_g[s] = 0.0;
        leaf_h[s] = 0.0;
      }
      leaf_c[s] = 0;
    }
  }
}

template <bool USE_INDICES>
__global__ void ObliviousUpdateLeafIdAndSumsFromSplitQuantKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const uint32_t* __restrict__ packed_gh,
    const ObliviousFeatureDesc* __restrict__ level_descs,
    const ObliviousDeviceSplit* __restrict__ level_splits,
    const ObliviousWholeMeta* __restrict__ meta,
    const int depth,
    uint16_t* __restrict__ leaf_ids,
    int64_t* __restrict__ next_leaf_qg,
    int64_t* __restrict__ next_leaf_qh,
    int32_t* __restrict__ next_leaf_c) {
  if (meta->stopped != 0 || meta->actual_depth <= depth) return;
  const ObliviousDeviceSplit sp = level_splits[depth];
  const ObliviousFeatureDesc desc = level_descs[sp.desc_idx];
  const uint32_t threshold = sp.threshold;
  const bool default_left = (sp.default_left != 0u);
  const int next_num_leaves = 1 << (depth + 1);

  const bool use_smem = (next_num_leaves <= kMaxSmemQuantI64Slots);
  __shared__ int64_t s_qg[kMaxSmemQuantI64Slots];
  __shared__ int64_t s_qh[kMaxSmemQuantI64Slots];
  __shared__ int32_t s_c[kMaxSmemQuantI64Slots];

  if (use_smem) {
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      s_qg[s] = 0;
      s_qh[s] = 0;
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
    if (desc.missing_type == 1u && bin == desc.default_bin) {
      go_left = default_left;
    } else if (desc.missing_type == 2u && bin == static_cast<uint32_t>(desc.num_bin - 1)) {
      go_left = default_left;
    } else {
      go_left = (bin <= threshold);
    }
    const uint16_t new_leaf = static_cast<uint16_t>((leaf_ids[i] << 1) | (go_left ? 0u : 1u));
    leaf_ids[i] = new_leaf;
    int32_t qg = 0;
    int32_t qh = 0;
    ObliviousUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    if (use_smem) {
      ObliviousAtomicAddInt64(&s_qg[new_leaf], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&s_qh[new_leaf], static_cast<int64_t>(qh));
      atomicAdd(&s_c[new_leaf], 1);
    } else {
      ObliviousAtomicAddInt64(&next_leaf_qg[new_leaf], static_cast<int64_t>(qg));
      ObliviousAtomicAddInt64(&next_leaf_qh[new_leaf], static_cast<int64_t>(qh));
      atomicAdd(&next_leaf_c[new_leaf], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < next_num_leaves; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        ObliviousAtomicAddInt64(&next_leaf_qg[s], s_qg[s]);
        ObliviousAtomicAddInt64(&next_leaf_qh[s], s_qh[s]);
        atomicAdd(&next_leaf_c[s], c);
      }
    }
  }
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousUpdateLeafIdAndSumsFromSplitKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliviousFeatureDesc* __restrict__ level_descs,
    const ObliviousDeviceSplit* __restrict__ level_splits,
    const ObliviousWholeMeta* __restrict__ meta,
    const int depth,
    uint16_t* __restrict__ leaf_ids,
    double* __restrict__ next_leaf_g,
    double* __restrict__ next_leaf_h,
    int32_t* __restrict__ next_leaf_c) {
  if (meta->stopped != 0 || meta->actual_depth <= depth) return;
  const ObliviousDeviceSplit sp = level_splits[depth];
  const ObliviousFeatureDesc desc = level_descs[sp.desc_idx];
  const uint32_t threshold = sp.threshold;
  const bool default_left = (sp.default_left != 0u);
  const int next_num_leaves = 1 << (depth + 1);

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
    if (desc.missing_type == 1u && bin == desc.default_bin) {
      go_left = default_left;
    } else if (desc.missing_type == 2u && bin == static_cast<uint32_t>(desc.num_bin - 1)) {
      go_left = default_left;
    } else {
      go_left = (bin <= threshold);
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

// 1-block kernel: snapshots level child sums into all_level_{g,h,c}, computes next level's
// leaf_out / leaf_gain / bit_to_tree_leaf in-place (via SMEM staging), and sets meta->stopped=1
// when no child leaf has >= 2 * min_data_in_leaf rows.
template <bool USE_QUANT>
__global__ void ObliviousAdvanceLevelLeavesKernel(
    const int depth,
    const int32_t min_data_in_leaf,
    const double l1,
    const double max_delta,
    const double ps,
    const int64_t* __restrict__ leaf_qg,
    const int64_t* __restrict__ leaf_qh,
    const double* __restrict__ leaf_g,
    const double* __restrict__ leaf_h,
    const int32_t* __restrict__ leaf_c,
    double* __restrict__ leaf_out,
    double* __restrict__ leaf_gain,
    int32_t* __restrict__ bit_to_tree_leaf,
    double* __restrict__ all_level_g,
    double* __restrict__ all_level_h,
    int32_t* __restrict__ all_level_c,
    ObliviousWholeMeta* __restrict__ meta) {
  if (meta->stopped != 0 || meta->actual_depth <= depth) return;

  const int num_level_leaves = 1 << depth;
  const int level_off = (1 << (depth + 1)) - 2;
  const double grad_scale = meta->grad_scale;
  const double hess_scale = meta->hess_scale;
  const double l2_eff = meta->l2_eff;

  // Max depth <= 12 -> num_level_leaves <= 2048 -> ~24 KiB static SMEM (< 48 KiB default limit).
  __shared__ double s_pout[2048];
  __shared__ int32_t s_cur_map[2048];
  __shared__ int32_t s_any_splittable;

  if (threadIdx.x == 0) {
    s_any_splittable = 0;
  }
  for (int u = threadIdx.x; u < num_level_leaves; u += blockDim.x) {
    s_pout[u] = leaf_out[u];
    s_cur_map[u] = bit_to_tree_leaf[u];
  }
  __syncthreads();

  int local_splittable = 0;
  for (int u = threadIdx.x; u < num_level_leaves; u += blockDim.x) {
    const int left_b = 2 * u;
    const int right_b = 2 * u + 1;
    const double lg = USE_QUANT ? __dmul_rn(static_cast<double>(leaf_qg[left_b]), grad_scale) : leaf_g[left_b];
    const double lh = USE_QUANT ? __dmul_rn(static_cast<double>(leaf_qh[left_b]), hess_scale) : leaf_h[left_b];
    const int32_t lc = leaf_c[left_b];
    const double rg = USE_QUANT ? __dmul_rn(static_cast<double>(leaf_qg[right_b]), grad_scale) : leaf_g[right_b];
    const double rh = USE_QUANT ? __dmul_rn(static_cast<double>(leaf_qh[right_b]), hess_scale) : leaf_h[right_b];
    const int32_t rc = leaf_c[right_b];

    all_level_g[level_off + left_b] = lg;
    all_level_h[level_off + left_b] = lh;
    all_level_c[level_off + left_b] = lc;
    all_level_g[level_off + right_b] = rg;
    all_level_h[level_off + right_b] = rh;
    all_level_c[level_off + right_b] = rc;

    const double pout = s_pout[u];
    leaf_out[left_b] = ObliviousLeafOutputHostExact(lg, lh, lc, pout, l1, l2_eff, max_delta, ps);
    leaf_out[right_b] = ObliviousLeafOutputHostExact(rg, rh, rc, pout, l1, l2_eff, max_delta, ps);
    leaf_gain[left_b] = ObliviousLeafGainHostExact(lg, lh, lc, pout, l1, l2_eff, max_delta, ps);
    leaf_gain[right_b] = ObliviousLeafGainHostExact(rg, rh, rc, pout, l1, l2_eff, max_delta, ps);

    bit_to_tree_leaf[left_b] = s_cur_map[u];
    bit_to_tree_leaf[right_b] = num_level_leaves + u;

    if (lc >= 2 * min_data_in_leaf || rc >= 2 * min_data_in_leaf) {
      local_splittable = 1;
    }
  }
  if (local_splittable != 0) {
    atomicOr(&s_any_splittable, 1);
  }
  __syncthreads();

  if (threadIdx.x == 0 && s_any_splittable == 0) {
    meta->stopped = 1;
  }
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousRenewLeafExactSumsWholeKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const uint16_t* __restrict__ leaf_ids,
    const ObliviousWholeMeta* __restrict__ meta,
    double* __restrict__ exact_g,
    double* __restrict__ exact_h,
    int32_t* __restrict__ exact_c) {
  const int num_final_leaves = 1 << meta->actual_depth;
  const bool use_smem = (num_final_leaves <= kMaxSmemHistSlots);
  __shared__ double s_g[kMaxSmemHistSlots];
  __shared__ double s_h[kMaxSmemHistSlots];
  __shared__ int32_t s_c[kMaxSmemHistSlots];

  if (use_smem) {
    for (int s = threadIdx.x; s < num_final_leaves; s += blockDim.x) {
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
    const uint16_t leaf = __ldg(leaf_ids + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (use_smem) {
      atomicAdd(&s_g[leaf], g);
      atomicAdd(&s_h[leaf], h);
      atomicAdd(&s_c[leaf], 1);
    } else {
      atomicAdd(&exact_g[leaf], g);
      atomicAdd(&exact_h[leaf], h);
      atomicAdd(&exact_c[leaf], 1);
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < num_final_leaves; s += blockDim.x) {
      const int32_t c = s_c[s];
      if (c != 0) {
        atomicAdd(&exact_g[s], s_g[s]);
        atomicAdd(&exact_h[s], s_h[s]);
        atomicAdd(&exact_c[s], c);
      }
    }
  }
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObliviousRenewLeafExactSumsWholeDetKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const uint16_t* __restrict__ leaf_ids,
    const ObliviousWholeMeta* __restrict__ meta,
    double* __restrict__ exact_g,
    double* __restrict__ exact_h,
    int32_t* __restrict__ exact_c) {
  const int num_final_leaves = 1 << meta->actual_depth;
  if (static_cast<int>(blockIdx.x) >= num_final_leaves) return;
  const uint16_t target_leaf = static_cast<uint16_t>(blockIdx.x);
  __shared__ double s_g[kObliviousBlockSize];
  __shared__ double s_h[kObliviousBlockSize];
  __shared__ int32_t s_c[kObliviousBlockSize];

  double lg = 0.0;
  double lh = 0.0;
  int32_t lc = 0;
  for (size_t i = static_cast<size_t>(threadIdx.x);
       i < static_cast<size_t>(num_used_data);
       i += static_cast<size_t>(blockDim.x)) {
    if (__ldg(leaf_ids + i) == target_leaf) {
      const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
      lg += static_cast<double>(__ldg(gradients + row));
      lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      ++lc;
    }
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
    exact_g[target_leaf] = s_g[0];
    exact_h[target_leaf] = s_h[0];
    exact_c[target_leaf] = s_c[0];
  }
}

}  // namespace

CUDAObliviousTreeTrainer::~CUDAObliviousTreeTrainer() {
  FreePinnedHostBuffers();
}

void CUDAObliviousTreeTrainer::FreePinnedHostBuffers() noexcept {
  auto safe_free = [](auto*& ptr) {
    if (ptr != nullptr) {
      const cudaError_t err = FreePinnedHost(ptr);
      if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
        (void)cudaGetLastError();
      }
      ptr = nullptr;
    }
  };
  safe_free(h_pinned_descs_);
  h_pinned_descs_cap_ = 0;
  safe_free(h_pinned_meta_);
  safe_free(h_pinned_splits_);
  h_pinned_splits_cap_ = 0;
  safe_free(h_pinned_all_g_);
  safe_free(h_pinned_all_h_);
  safe_free(h_pinned_all_c_);
  h_pinned_all_cap_ = 0;
  safe_free(h_pinned_renew_g_);
  safe_free(h_pinned_renew_h_);
  safe_free(h_pinned_renew_c_);
  h_pinned_renew_cap_ = 0;
}

void CUDAObliviousTreeTrainer::EnsureWholeHostBuffers(
    const size_t need_descs, const int max_depth, const int max_leaves, const bool need_renew) {
  if (h_pinned_meta_ == nullptr) {
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_meta_, sizeof(ObliviousWholeMeta)));
  }
  if (need_descs > h_pinned_descs_cap_) {
    if (h_pinned_descs_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_descs_));
      h_pinned_descs_ = nullptr;
      h_pinned_descs_cap_ = 0;
    }
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_descs_, need_descs * sizeof(ObliviousFeatureDesc)));
    h_pinned_descs_cap_ = need_descs;
  }
  if (max_depth > h_pinned_splits_cap_) {
    if (h_pinned_splits_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_splits_));
      h_pinned_splits_ = nullptr;
      h_pinned_splits_cap_ = 0;
    }
    CUDASUCCESS_OR_FATAL(
        AllocatePinnedHost(&h_pinned_splits_, static_cast<size_t>(max_depth) * sizeof(ObliviousDeviceSplit)));
    h_pinned_splits_cap_ = max_depth;
  }
  const size_t need_all = static_cast<size_t>(2 * max_leaves);
  if (need_all > h_pinned_all_cap_) {
    if (h_pinned_all_g_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_all_g_));
      h_pinned_all_g_ = nullptr;
    }
    if (h_pinned_all_h_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_all_h_));
      h_pinned_all_h_ = nullptr;
    }
    if (h_pinned_all_c_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_all_c_));
      h_pinned_all_c_ = nullptr;
    }
    h_pinned_all_cap_ = 0;
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_all_g_, need_all * sizeof(double)));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_all_h_, need_all * sizeof(double)));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_all_c_, need_all * sizeof(int32_t)));
    h_pinned_all_cap_ = need_all;
  }
  if (need_renew && static_cast<size_t>(max_leaves) > h_pinned_renew_cap_) {
    if (h_pinned_renew_g_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_renew_g_));
      h_pinned_renew_g_ = nullptr;
    }
    if (h_pinned_renew_h_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_renew_h_));
      h_pinned_renew_h_ = nullptr;
    }
    if (h_pinned_renew_c_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned_renew_c_));
      h_pinned_renew_c_ = nullptr;
    }
    h_pinned_renew_cap_ = 0;
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_renew_g_, static_cast<size_t>(max_leaves) * sizeof(double)));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_renew_h_, static_cast<size_t>(max_leaves) * sizeof(double)));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&h_pinned_renew_c_, static_cast<size_t>(max_leaves) * sizeof(int32_t)));
    h_pinned_renew_cap_ = static_cast<size_t>(max_leaves);
  }
}

bool CUDAObliviousTreeTrainer::LaunchWholeDeviceAsync(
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
    int* cuda_data_index_to_leaf_index,
    cudaStream_t stream,
    const ObliviousQuantizedGradInput* quant,
    ObliviousWholeState* out_state) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(out_state);

  const int num_features = train_data->num_features();
  const int target_depth = std::max(1, std::min(config->max_depth, 12));
  const int max_leaves = 1 << target_depth;
  if (num_features <= 0 || num_used_data <= 0) {
    return false;
  }
  if (cegb_.IsActive() || ObliviousCEGBState::IsEnabled(config)) {
    return false;
  }

  // Test hook: allow direct differential parity tests against the host-assisted reference path.
  if (const char* force_host = std::getenv("FALCATA_TEST_OBLIVIOUS_FORCE_HOST")) {
    if (force_host[0] == '1') {
      return false;
    }
  }

  const bool use_quant = (quant != nullptr && quant->packed_gh != nullptr);
  const bool by_level = col_sampler->level_sampling();
  const bool has_bynode = by_level || (config->feature_fraction_bynode < 1.0 - kEpsilon);
  // Non-quantized bynode uses stateful tree-dependent ColSampler::GetByNode; keep on host path. The draws of
  // feature_fraction_bylevel < 1 are keyed on either path.
  if (has_bynode && !use_quant && !by_level) {
    return false;
  }
  if (use_quant) {
    CHECK_NOTNULL(quant->grad_scale_ptr);
    CHECK_NOTNULL(quant->hess_scale_ptr);
  }

  // Build candidate descriptors and verify all are GPU-scorable numerical features (num_bin <= kMaxSmemBins).
  const std::vector<int8_t>& used_bytree = col_sampler->is_feature_used_bytree();
  const bool use_packed_view = !column_data->original_column_view_active() && column_data->packed_column_view_active();
  std::vector<ObliviousFeatureDesc> all_descs;
  all_descs.reserve(static_cast<size_t>(num_features));
  uint64_t total_all_bins = 0;
  for (int f = 0; f < num_features; ++f) {
    if (!used_bytree[static_cast<size_t>(f)]) {
      continue;
    }
    const int num_bin = train_data->FeatureNumBin(f);
    if (num_bin <= 1) {
      continue;
    }
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm->bin_type() == BinType::CategoricalBin || num_bin > kMaxSmemBins) {
      return false;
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
    ObliviousFeatureDesc desc;
    desc.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_ptr));
    desc.col_stride = stride;
    desc.bit_type = bit_type;
    desc.col_shift = shift;
    const MissingType mt = bm->missing_type();
    desc.missing_type = (mt == MissingType::Zero) ? 1u : ((mt == MissingType::NaN) ? 2u : 0u);
    desc.is_categorical = 0u;
    desc.min_bin = column_data->feature_min_bin(f);
    desc.max_bin = column_data->feature_max_bin(f);
    desc.delta = column_data->feature_offset(f) - desc.min_bin;
    desc.most_freq_bin = column_data->feature_most_freq_bin(f);
    desc.default_bin = bm->GetDefaultBin();
    desc.num_bin = num_bin;
    desc.inner_feature = f;
    desc.real_feature = train_data->RealFeatureIndex(f);
    desc.hist_bin_offset = total_all_bins;
    total_all_bins += static_cast<uint64_t>(num_bin);
    all_descs.push_back(desc);
  }
  if (all_descs.empty()) {
    return false;
  }

  // Pre-plan per-level descriptor slices and chunk boundaries (pure host integer math).
  size_t max_hist_chunk_bytes = kMaxHistChunkBytes;
  if (const char* chunk_env = std::getenv("FALCATA_TEST_OBLIVIOUS_MAX_CHUNK_BYTES")) {
    const int64_t parsed = static_cast<int64_t>(std::atoll(chunk_env));
    if (parsed > 0) {
      max_hist_chunk_bytes = static_cast<size_t>(parsed);
    }
  }
  const size_t bytes_per_bin_per_leaf =
      (use_quant ? (sizeof(int64_t) * 2) : (sizeof(double) * 2)) + sizeof(int32_t);
  const int max_level_leaves = 1 << (target_depth - 1);
  const uint64_t deepest_max_chunk_bins = std::max<uint64_t>(
      1ULL, max_hist_chunk_bytes / (static_cast<uint64_t>(max_level_leaves) * bytes_per_bin_per_leaf));
  const bool share_single_desc_slice = (!has_bynode && total_all_bins <= deepest_max_chunk_bins);

  struct ChunkSpan {
    size_t start;
    int count;
    size_t total_slots;
  };
  std::vector<ObliviousFeatureDesc> packed_descs;
  std::vector<size_t> level_desc_offset(static_cast<size_t>(target_depth), 0);
  std::vector<int> level_desc_count(static_cast<size_t>(target_depth), 0);
  std::vector<std::vector<ChunkSpan>> level_chunks(static_cast<size_t>(target_depth));
  size_t max_hist_slots = 0;
  size_t max_level_feat_count = 0;

  if (share_single_desc_slice) {
    packed_descs = all_descs;
    const int n_f = static_cast<int>(all_descs.size());
    max_level_feat_count = all_descs.size();
    for (int d = 0; d < target_depth; ++d) {
      const size_t n_leaves = static_cast<size_t>(1 << d);
      const size_t slots = static_cast<size_t>(total_all_bins) * n_leaves;
      level_desc_offset[static_cast<size_t>(d)] = 0;
      level_desc_count[static_cast<size_t>(d)] = n_f;
      level_chunks[static_cast<size_t>(d)].push_back({0, n_f, slots});
      max_hist_slots = std::max(max_hist_slots, slots);
    }
  } else {
    std::vector<int8_t> bynode_scratch;
    if (has_bynode) {
      bynode_scratch.resize(static_cast<size_t>(num_features));
    }
    packed_descs.reserve(all_descs.size() * static_cast<size_t>(target_depth));
    for (int d = 0; d < target_depth; ++d) {
      const int num_level_leaves = 1 << d;
      const uint64_t max_chunk_bins = std::max<uint64_t>(
          1ULL, max_hist_chunk_bytes / (static_cast<uint64_t>(num_level_leaves) * bytes_per_bin_per_leaf));
      const size_t l_off = packed_descs.size();
      if (has_bynode) {
        if (by_level) {
          col_sampler->GetByObliviousLevel(d, &bynode_scratch);
        } else {
          const uint64_t node_key = ColSampler::MixKey((tree_counter << 8) ^ static_cast<uint64_t>(d));
          col_sampler->GetByNodeKeyed(node_key, bynode_scratch.data());
        }
        for (const auto& fd : all_descs) {
          if (bynode_scratch[static_cast<size_t>(fd.inner_feature)]) {
            packed_descs.push_back(fd);
          }
        }
      } else {
        packed_descs.insert(packed_descs.end(), all_descs.begin(), all_descs.end());
      }
      const int l_cnt = static_cast<int>(packed_descs.size() - l_off);
      if (l_cnt == 0) {
        return false;
      }
      level_desc_offset[static_cast<size_t>(d)] = l_off;
      level_desc_count[static_cast<size_t>(d)] = l_cnt;
      max_level_feat_count = std::max(max_level_feat_count, static_cast<size_t>(l_cnt));
      size_t cursor = 0;
      while (cursor < static_cast<size_t>(l_cnt)) {
        size_t chunk_end = cursor;
        uint64_t chunk_bins = 0;
        while (chunk_end < static_cast<size_t>(l_cnt)) {
          const uint64_t fb = static_cast<uint64_t>(packed_descs[l_off + chunk_end].num_bin);
          if (chunk_end > cursor && chunk_bins + fb > max_chunk_bins) {
            break;
          }
          packed_descs[l_off + chunk_end].hist_bin_offset = chunk_bins;
          chunk_bins += fb;
          ++chunk_end;
        }
        const size_t slots = static_cast<size_t>(chunk_bins) * static_cast<size_t>(num_level_leaves);
        level_chunks[static_cast<size_t>(d)].push_back({cursor, static_cast<int>(chunk_end - cursor), slots});
        max_hist_slots = std::max(max_hist_slots, slots);
        cursor = chunk_end;
      }
    }
  }

  // Ensure device & pinned host buffers once before enqueuing any kernel.
  const bool need_renew = (use_quant && quant->renew_leaf);
  const size_t n_used_sz = static_cast<size_t>(num_used_data);
  const size_t max_leaves_sz = static_cast<size_t>(max_leaves);
  const size_t all_level_sz = static_cast<size_t>(2 * max_leaves);
  if (d_leaf_ids_.Size() < n_used_sz) d_leaf_ids_.ResizeDiscard(n_used_sz);
  if (d_chunk_descs_.Size() < packed_descs.size()) d_chunk_descs_.ResizeDiscard(packed_descs.size());
  if (d_chunk_best_.Size() < max_level_feat_count) d_chunk_best_.ResizeDiscard(max_level_feat_count);
  if (d_leaf_g_.Size() < max_leaves_sz) d_leaf_g_.ResizeDiscard(max_leaves_sz);
  if (d_leaf_h_.Size() < max_leaves_sz) d_leaf_h_.ResizeDiscard(max_leaves_sz);
  if (d_leaf_c_.Size() < max_leaves_sz) d_leaf_c_.ResizeDiscard(max_leaves_sz);
  if (d_leaf_out_.Size() < max_leaves_sz) d_leaf_out_.ResizeDiscard(max_leaves_sz);
  if (d_leaf_gain_.Size() < max_leaves_sz) d_leaf_gain_.ResizeDiscard(max_leaves_sz);
  if (d_bit_to_tree_leaf_.Size() < max_leaves_sz) d_bit_to_tree_leaf_.ResizeDiscard(max_leaves_sz);
  if (d_whole_meta_.Size() < 1) d_whole_meta_.ResizeDiscard(1);
  if (d_level_splits_.Size() < static_cast<size_t>(target_depth)) d_level_splits_.ResizeDiscard(static_cast<size_t>(target_depth));
  if (d_all_level_g_.Size() < all_level_sz) d_all_level_g_.ResizeDiscard(all_level_sz);
  if (d_all_level_h_.Size() < all_level_sz) d_all_level_h_.ResizeDiscard(all_level_sz);
  if (d_all_level_c_.Size() < all_level_sz) d_all_level_c_.ResizeDiscard(all_level_sz);
  if (use_quant) {
    if (d_leaf_qg_.Size() < max_leaves_sz) d_leaf_qg_.ResizeDiscard(max_leaves_sz);
    if (d_leaf_qh_.Size() < max_leaves_sz) d_leaf_qh_.ResizeDiscard(max_leaves_sz);
    if (d_hist_qg_.Size() < max_hist_slots) d_hist_qg_.ResizeDiscard(max_hist_slots);
    if (d_hist_qh_.Size() < max_hist_slots) d_hist_qh_.ResizeDiscard(max_hist_slots);
    if (d_hist_c_.Size() < max_hist_slots) d_hist_c_.ResizeDiscard(max_hist_slots);
    if (need_renew) {
      if (d_renew_g_.Size() < max_leaves_sz) d_renew_g_.ResizeDiscard(max_leaves_sz);
      if (d_renew_h_.Size() < max_leaves_sz) d_renew_h_.ResizeDiscard(max_leaves_sz);
      if (d_renew_c_.Size() < max_leaves_sz) d_renew_c_.ResizeDiscard(max_leaves_sz);
    }
  } else {
    if (d_hist_g_.Size() < max_hist_slots) d_hist_g_.ResizeDiscard(max_hist_slots);
    if (d_hist_h_.Size() < max_hist_slots) d_hist_h_.ResizeDiscard(max_hist_slots);
    if (d_hist_c_.Size() < max_hist_slots) d_hist_c_.ResizeDiscard(max_hist_slots);
  }
  EnsureWholeHostBuffers(packed_descs.size(), target_depth, max_leaves, need_renew);

  // Single non-blocking pinned H2D upload of all feature descriptors for this tree.
  std::memcpy(h_pinned_descs_, packed_descs.data(), packed_descs.size() * sizeof(ObliviousFeatureDesc));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      d_chunk_descs_.RawData(), h_pinned_descs_,
      packed_descs.size() * sizeof(ObliviousFeatureDesc), cudaMemcpyHostToDevice, stream));

  const int init_blocks = std::min<int>(
      1024, std::max<int>(1, (num_used_data + kObliviousBlockSize - 1) / kObliviousBlockSize));
  const bool use_idx = (used_indices != nullptr);
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  // 1. Root init + metadata kernel (ZERO host sync).
  if (use_quant) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qg_.RawData(), 0, sizeof(int64_t), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qh_.RawData(), 0, sizeof(int64_t), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, sizeof(int32_t), stream));
    if (use_idx) {
      ObliviousInitRootQuantKernel<true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawData(),
          d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
    } else {
      ObliviousInitRootQuantKernel<false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
          num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawData(),
          d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
    }
    ObliviousInitRootMetaKernel<true><<<1, 1, 0, stream>>>(
        d_leaf_qg_.RawDataReadOnly(), d_leaf_qh_.RawDataReadOnly(), nullptr, nullptr,
        d_leaf_c_.RawDataReadOnly(), quant->grad_scale_ptr, quant->hess_scale_ptr,
        quant->hessian_ridge_quanta, l1, l2, max_delta, config->min_data_in_leaf,
        d_leaf_out_.RawData(), d_leaf_gain_.RawData(), d_bit_to_tree_leaf_.RawData(),
        d_whole_meta_.RawData());
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, sizeof(int32_t), stream));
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
    ObliviousInitRootMetaKernel<false><<<1, 1, 0, stream>>>(
        nullptr, nullptr, d_leaf_g_.RawDataReadOnly(), d_leaf_h_.RawDataReadOnly(),
        d_leaf_c_.RawDataReadOnly(), nullptr, nullptr, 0.0,
        l1, l2, max_delta, config->min_data_in_leaf,
        d_leaf_out_.RawData(), d_leaf_gain_.RawData(), d_bit_to_tree_leaf_.RawData(),
        d_whole_meta_.RawData());
  }

  // 2. Enqueue all target_depth levels back-to-back on stream (ZERO host syncs).
  for (int d = 0; d < target_depth; ++d) {
    const int num_level_leaves = 1 << d;
    const size_t l_off = level_desc_offset[static_cast<size_t>(d)];
    const int l_cnt = level_desc_count[static_cast<size_t>(d)];
    const ObliviousFeatureDesc* d_level_ptr = d_chunk_descs_.RawDataReadOnly() + l_off;

    for (const auto& ch : level_chunks[static_cast<size_t>(d)]) {
      const int chunk_n = ch.count;
      const ObliviousFeatureDesc* d_ch_ptr = d_level_ptr + ch.start;
      ObliviousFeatureBest* d_best_ptr = d_chunk_best_.RawData() + ch.start;
      const int zero_blocks = std::min<int>(
          1024, std::max<int>(1, static_cast<int>((ch.total_slots + kObliviousBlockSize - 1) / kObliviousBlockSize)));
      const int target_blocks = std::max<int>(1, 512 / std::max(1, chunk_n));
      const int max_row_tiles = std::max<int>(
          1, (num_used_data + kObliviousBlockSize * 4 - 1) / (kObliviousBlockSize * 4));
      const int row_tiles = std::min<int>(std::max<int>(1, target_blocks), std::min<int>(64, max_row_tiles));
      const dim3 hist_grid(static_cast<unsigned int>(chunk_n), static_cast<unsigned int>(row_tiles), 1u);

      if (use_quant) {
        ObliviousZeroHistIfActiveQuantKernel<<<zero_blocks, kObliviousBlockSize, 0, stream>>>(
            d_whole_meta_.RawDataReadOnly(), ch.total_slots,
            d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData());
        const uint64_t tile_stride_rows = static_cast<uint64_t>(row_tiles) * static_cast<uint64_t>(kObliviousBlockSize);
        const uint64_t max_rows_in_tile =
            ((static_cast<uint64_t>(num_used_data) / tile_stride_rows) + 1ULL) *
            static_cast<uint64_t>(kObliviousBlockSize);
        const uint64_t max_q_mag =
            (quant->num_grad_quant_bins > 0)
                ? std::min<uint64_t>(32768ULL, static_cast<uint64_t>(quant->num_grad_quant_bins) * 2ULL + 16ULL)
                : 32768ULL;
        const bool can_use_smem_i32 = (max_rows_in_tile <= 2000000000ULL / max_q_mag);
        if (can_use_smem_i32) {
          if (use_idx) {
            ObliviousBuildHistChunkQuantI32Kernel<true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          } else {
            ObliviousBuildHistChunkQuantI32Kernel<false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          }
        } else {
          if (use_idx) {
            ObliviousBuildHistChunkQuantI64Kernel<true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          } else {
            ObliviousBuildHistChunkQuantI64Kernel<false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          }
        }
        ObliviousFindBestNumericalChunkQuantKernel<<<chunk_n, kObliviousBlockSize, 0, stream>>>(
            d_ch_ptr, num_level_leaves,
            d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
            d_leaf_qg_.RawDataReadOnly(), d_leaf_qh_.RawDataReadOnly(), d_leaf_c_.RawDataReadOnly(),
            d_leaf_out_.RawDataReadOnly(), d_leaf_gain_.RawDataReadOnly(),
            1.0, 1.0,
            config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
            l1, l2, max_delta, ps, config->min_gain_to_split,
            config->extra_trees, config->extra_seed, tree_counter, d,
            d_best_ptr, d_whole_meta_.RawDataReadOnly());
      } else {
        ObliviousZeroHistIfActiveKernel<<<zero_blocks, kObliviousBlockSize, 0, stream>>>(
            d_whole_meta_.RawDataReadOnly(), ch.total_slots,
            d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        if (use_idx) {
          if (is_constant_hessian) {
            ObliviousBuildHistChunkKernel<true, true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          } else {
            ObliviousBuildHistChunkKernel<true, false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          }
        } else {
          if (is_constant_hessian) {
            ObliviousBuildHistChunkKernel<false, true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          } else {
            ObliviousBuildHistChunkKernel<false, false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_ch_ptr, num_level_leaves, d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData(),
                d_whole_meta_.RawDataReadOnly());
          }
        }
        ObliviousFindBestNumericalChunkKernel<<<chunk_n, kObliviousBlockSize, 0, stream>>>(
            d_ch_ptr, num_level_leaves,
            d_hist_g_.RawDataReadOnly(), d_hist_h_.RawDataReadOnly(), d_hist_c_.RawDataReadOnly(),
            d_leaf_g_.RawDataReadOnly(), d_leaf_h_.RawDataReadOnly(), d_leaf_c_.RawDataReadOnly(),
            d_leaf_out_.RawDataReadOnly(), d_leaf_gain_.RawDataReadOnly(),
            config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
            l1, l2, max_delta, ps, config->min_gain_to_split,
            config->extra_trees, config->extra_seed, tree_counter, d,
            d_best_ptr, d_whole_meta_.RawDataReadOnly());
      }
    }

    if (use_quant) {
      ObliviousSelectBestSplitKernel<true><<<1, kObliviousBlockSize, 0, stream>>>(
          d_chunk_best_.RawDataReadOnly(), l_cnt, d, config->min_gain_to_split,
          d_whole_meta_.RawData(), d_level_splits_.RawData(),
          d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), nullptr, nullptr, d_leaf_c_.RawData());
      if (use_idx) {
        ObliviousUpdateLeafIdAndSumsFromSplitQuantKernel<true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
            num_used_data, used_indices, quant->packed_gh, d_level_ptr,
            d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
            d_leaf_ids_.RawData(), d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
      } else {
        ObliviousUpdateLeafIdAndSumsFromSplitQuantKernel<false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
            num_used_data, nullptr, quant->packed_gh, d_level_ptr,
            d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
            d_leaf_ids_.RawData(), d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
      }
      ObliviousAdvanceLevelLeavesKernel<true><<<1, kObliviousBlockSize, 0, stream>>>(
          d, config->min_data_in_leaf, l1, max_delta, ps,
          d_leaf_qg_.RawDataReadOnly(), d_leaf_qh_.RawDataReadOnly(), nullptr, nullptr,
          d_leaf_c_.RawDataReadOnly(), d_leaf_out_.RawData(), d_leaf_gain_.RawData(),
          d_bit_to_tree_leaf_.RawData(),
          d_all_level_g_.RawData(), d_all_level_h_.RawData(), d_all_level_c_.RawData(),
          d_whole_meta_.RawData());
    } else {
      ObliviousSelectBestSplitKernel<false><<<1, kObliviousBlockSize, 0, stream>>>(
          d_chunk_best_.RawDataReadOnly(), l_cnt, d, config->min_gain_to_split,
          d_whole_meta_.RawData(), d_level_splits_.RawData(),
          nullptr, nullptr, d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
      if (use_idx) {
        if (is_constant_hessian) {
          ObliviousUpdateLeafIdAndSumsFromSplitKernel<true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_level_ptr,
              d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
              d_leaf_ids_.RawData(), d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsFromSplitKernel<true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_level_ptr,
              d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
              d_leaf_ids_.RawData(), d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      } else {
        if (is_constant_hessian) {
          ObliviousUpdateLeafIdAndSumsFromSplitKernel<false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_level_ptr,
              d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
              d_leaf_ids_.RawData(), d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        } else {
          ObliviousUpdateLeafIdAndSumsFromSplitKernel<false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_level_ptr,
              d_level_splits_.RawDataReadOnly(), d_whole_meta_.RawDataReadOnly(), d,
              d_leaf_ids_.RawData(), d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
        }
      }
      ObliviousAdvanceLevelLeavesKernel<false><<<1, kObliviousBlockSize, 0, stream>>>(
          d, config->min_data_in_leaf, l1, max_delta, ps,
          nullptr, nullptr, d_leaf_g_.RawDataReadOnly(), d_leaf_h_.RawDataReadOnly(),
          d_leaf_c_.RawDataReadOnly(), d_leaf_out_.RawData(), d_leaf_gain_.RawData(),
          d_bit_to_tree_leaf_.RawData(),
          d_all_level_g_.RawData(), d_all_level_h_.RawData(), d_all_level_c_.RawData(),
          d_whole_meta_.RawData());
    }
  }

  // 3. Optional exact leaf renewal directly on stream (ZERO host sync).
  if (need_renew) {
    if (config->deterministic) {
      if (use_idx) {
        if (is_constant_hessian) {
          ObliviousRenewLeafExactSumsWholeDetKernel<true, true><<<max_leaves, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        } else {
          ObliviousRenewLeafExactSumsWholeDetKernel<true, false><<<max_leaves, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        }
      } else {
        if (is_constant_hessian) {
          ObliviousRenewLeafExactSumsWholeDetKernel<false, true><<<max_leaves, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        } else {
          ObliviousRenewLeafExactSumsWholeDetKernel<false, false><<<max_leaves, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        }
      }
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_renew_g_.RawData(), 0, max_leaves_sz * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_renew_h_.RawData(), 0, max_leaves_sz * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_renew_c_.RawData(), 0, max_leaves_sz * sizeof(int32_t), stream));
      if (use_idx) {
        if (is_constant_hessian) {
          ObliviousRenewLeafExactSumsWholeKernel<true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        } else {
          ObliviousRenewLeafExactSumsWholeKernel<true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        }
      } else {
        if (is_constant_hessian) {
          ObliviousRenewLeafExactSumsWholeKernel<false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        } else {
          ObliviousRenewLeafExactSumsWholeKernel<false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
              num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
              d_whole_meta_.RawDataReadOnly(), d_renew_g_.RawData(), d_renew_h_.RawData(), d_renew_c_.RawData());
        }
      }
    }
  }

  // 4. Write per-row tree leaf IDs into cuda_data_index_to_leaf_index directly on stream.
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

  // 5. Enqueue ONE pinned async D2H readout for host tree materialization in FinalizeWholeDevice.
  const size_t total_level_nodes = static_cast<size_t>((1 << (target_depth + 1)) - 2);
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      h_pinned_meta_, d_whole_meta_.RawDataReadOnly(), sizeof(ObliviousWholeMeta), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      h_pinned_splits_, d_level_splits_.RawDataReadOnly(),
      static_cast<size_t>(target_depth) * sizeof(ObliviousDeviceSplit), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      h_pinned_all_g_, d_all_level_g_.RawDataReadOnly(), total_level_nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      h_pinned_all_h_, d_all_level_h_.RawDataReadOnly(), total_level_nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      h_pinned_all_c_, d_all_level_c_.RawDataReadOnly(), total_level_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  if (need_renew) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        h_pinned_renew_g_, d_renew_g_.RawDataReadOnly(), max_leaves_sz * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        h_pinned_renew_h_, d_renew_h_.RawDataReadOnly(), max_leaves_sz * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        h_pinned_renew_c_, d_renew_c_.RawDataReadOnly(), max_leaves_sz * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  }

  out_state->train_data = train_data;
  out_state->config = config;
  out_state->target_depth = target_depth;
  out_state->use_quant = use_quant;
  out_state->renew_leaf = need_renew;
  out_state->l1 = l1;
  out_state->l2 = l2;
  out_state->max_delta = max_delta;
  out_state->ps = ps;
  return true;
}

void CUDAObliviousTreeTrainer::FinalizeWholeDevice(
    const ObliviousWholeState& state,
    CUDATree* tree,
    cudaStream_t stream) {
  CHECK_NOTNULL(tree);
  const ObliviousWholeMeta& meta = *h_pinned_meta_;
  const int actual_depth = meta.actual_depth;
  const int final_num_leaves = 1 << actual_depth;
  const double l1 = state.l1;
  const double l2 = state.l2;
  const double l2_eff = meta.l2_eff;
  const double max_delta = state.max_delta;
  const double ps = state.ps;

  tree->SetLeafOutput(0, meta.root_out);

  std::vector<CUDATreeHostSplit> host_splits;
  host_splits.reserve(static_cast<size_t>(std::max(0, final_num_leaves - 1)));
  std::vector<int32_t> bit_to_tree_leaf = {0};
  std::vector<double> cur_out = {meta.root_out};
  std::vector<double> cur_gain = {meta.root_gain};
  int next_tree_leaf_id = 1;

  for (int d = 0; d < actual_depth; ++d) {
    const ObliviousDeviceSplit& sp = h_pinned_splits_[d];
    const int num_level_leaves = 1 << d;
    const int next_num_leaves = num_level_leaves * 2;
    const int level_off = (1 << (d + 1)) - 2;
    const double threshold_double = state.train_data->RealThreshold(sp.inner_feature, sp.threshold);
    const MissingType best_mt = state.train_data->FeatureBinMapper(sp.inner_feature)->missing_type();

    std::vector<int32_t> next_bit_to_tree_leaf(static_cast<size_t>(next_num_leaves), 0);
    std::vector<double> next_out(static_cast<size_t>(next_num_leaves), 0.0);
    std::vector<double> next_gain(static_cast<size_t>(next_num_leaves), 0.0);

    for (int u = 0; u < num_level_leaves; ++u) {
      const int left_b = 2 * u;
      const int right_b = 2 * u + 1;
      const double lg = h_pinned_all_g_[level_off + left_b];
      const double lh = h_pinned_all_h_[level_off + left_b];
      const int32_t lc = h_pinned_all_c_[level_off + left_b];
      const double rg = h_pinned_all_g_[level_off + right_b];
      const double rh = h_pinned_all_h_[level_off + right_b];
      const int32_t rc = h_pinned_all_c_[level_off + right_b];

      const double pout = cur_out[static_cast<size_t>(u)];
      const double pgain = cur_gain[static_cast<size_t>(u)];
      const double lout = ObliviousLeafOutputDevice(lg, lh, lc, pout, l1, l2_eff, max_delta, ps);
      const double rout = ObliviousLeafOutputDevice(rg, rh, rc, pout, l1, l2_eff, max_delta, ps);
      const double lgain_val = ObliviousLeafGainDevice(lg, lh, lc, pout, l1, l2_eff, max_delta, ps);
      const double rgain_val = ObliviousLeafGainDevice(rg, rh, rc, pout, l1, l2_eff, max_delta, ps);
      const double node_gain = (lc > 0 && rc > 0) ? std::max(0.0, lgain_val + rgain_val - pgain) : 0.0;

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
      s.real_feature_index = sp.real_feature;
      s.real_threshold = threshold_double;
      s.missing_type = static_cast<int>(best_mt);
      s.inner_feature_index = sp.inner_feature;
      s.threshold_in_bin = sp.threshold;
      s.gain = node_gain;
      s.default_left = sp.default_left ? 1u : 0u;
      s.left_sum_hessians = lh;
      s.right_sum_hessians = rh;
      s.left_count = lc;
      s.right_count = rc;
      s.left_value = lout;
      s.right_value = rout;
      host_splits.push_back(std::move(s));
    }

    bit_to_tree_leaf.swap(next_bit_to_tree_leaf);
    cur_out.swap(next_out);
    cur_gain.swap(next_gain);
  }

  if (state.renew_leaf) {
    if (host_splits.empty()) {
      if (h_pinned_renew_c_[0] > 0) {
        tree->SetLeafOutput(0, ObliviousLeafOutputDevice(
            h_pinned_renew_g_[0], h_pinned_renew_h_[0], h_pinned_renew_c_[0], 0.0, l1, l2, max_delta, 0.0));
      }
    } else {
      const int num_parents = final_num_leaves / 2;
      const size_t last_level_offset = host_splits.size() - static_cast<size_t>(num_parents);
      for (int u = 0; u < num_parents; ++u) {
        CUDATreeHostSplit& s = host_splits[last_level_offset + static_cast<size_t>(u)];
        const int left_b = 2 * u;
        const int right_b = 2 * u + 1;
        if (h_pinned_renew_c_[left_b] > 0) {
          s.left_value = ObliviousLeafOutputDevice(
              h_pinned_renew_g_[left_b], h_pinned_renew_h_[left_b],
              h_pinned_renew_c_[left_b], 0.0, l1, l2, max_delta, 0.0);
        }
        if (h_pinned_renew_c_[right_b] > 0) {
          s.right_value = ObliviousLeafOutputDevice(
              h_pinned_renew_g_[right_b], h_pinned_renew_h_[right_b],
              h_pinned_renew_c_[right_b], 0.0, l1, l2, max_delta, 0.0);
        }
      }
    }
  }

  tree->RebuildFromHostSplits(host_splits, stream);
}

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
    cudaStream_t stream,
    const ObliviousQuantizedGradInput* quant,
    const bool allow_whole_device,
    FeatureParallelMergeState* fp_merge_state,
    const int fp_rank,
    const int fp_num_ranks
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);

#ifdef USE_NCCL
  const bool use_nccl = (nccl_comm != nullptr);
#else
  const bool use_nccl = false;
#endif  // USE_NCCL
  const bool use_fp = (fp_merge_state != nullptr && fp_num_ranks > 1);

  // Fast path: whole-device zero-sync oblivious growth (pinned async D2H readout behind 1 sync).
  if (allow_whole_device && !use_nccl && !use_fp) {
    ObliviousWholeState whole_state;
    if (LaunchWholeDeviceAsync(
            train_data, column_data, config, col_sampler, gradients, hessians,
            is_constant_hessian, used_indices, num_used_data, tree_counter,
            cuda_data_index_to_leaf_index, stream, quant, &whole_state)) {
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      FinalizeWholeDevice(whole_state, tree, stream);
      return;
    }
  }

  const int num_features = train_data->num_features();
  const int target_depth = std::max(1, std::min(config->max_depth, 12));
  const int max_leaves = 1 << target_depth;

  if (num_features <= 0 || (!use_nccl && num_used_data <= 0)) {
    return;
  }

  // Ensure oblivious CEGB state is synchronized when penalties are active (handles direct unit-test calls too).
  if (ObliviousCEGBState::HasPenaltyConfig(config) || cegb_.TrackLazyHistory()) {
    if (!cegb_.IsConfiguredFor(train_data, config)) {
      cegb_.Configure(config, train_data, /*preserve_history=*/true);
    }
  } else if (cegb_.IsActive()) {
    cegb_.Reset();
  }
  static constexpr data_size_t kEmptyUsedIdx = 0;
  const data_size_t* h_cegb_used_ptr = nullptr;
  if (cegb_.IsActive() || cegb_.TrackLazyHistory()) {
    if (cegb_.TrackLazyHistory() && used_indices != nullptr) {
      if (num_used_data > 0) {
        h_cegb_used_indices_.resize(static_cast<size_t>(num_used_data));
        CopyFromCUDADeviceToHostAsync<data_size_t>(
            h_cegb_used_indices_.data(), used_indices, static_cast<size_t>(num_used_data),
            stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        h_cegb_used_ptr = h_cegb_used_indices_.data();
      } else {
        h_cegb_used_ptr = &kEmptyUsedIdx;
      }
    }
    cegb_.BeginTree(h_cegb_used_ptr, num_used_data);
  }

  const bool use_quant = (quant != nullptr && quant->packed_gh != nullptr);
  if (use_quant) {
    CHECK_NOTNULL(quant->grad_scale_ptr);
    CHECK_NOTNULL(quant->hess_scale_ptr);
  }

  // Ensure per-row and per-leaf scratch buffers independently so a partial OOM on retry never leaves
  // any companion buffer undersized, and use ResizeDiscard since scratch buffers are always overwritten.
  const size_t n_used_sz = static_cast<size_t>(num_used_data);
  const size_t max_leaves_sz = static_cast<size_t>(max_leaves);
  if (d_leaf_ids_.Size() < n_used_sz) {
    d_leaf_ids_.ResizeDiscard(n_used_sz);
  }
  if (d_leaf_g_.Size() < max_leaves_sz) {
    d_leaf_g_.ResizeDiscard(max_leaves_sz);
  }
  if (d_leaf_h_.Size() < max_leaves_sz) {
    d_leaf_h_.ResizeDiscard(max_leaves_sz);
  }
  if (d_leaf_c_.Size() < max_leaves_sz) {
    d_leaf_c_.ResizeDiscard(max_leaves_sz);
  }
  if (d_leaf_out_.Size() < max_leaves_sz) {
    d_leaf_out_.ResizeDiscard(max_leaves_sz);
  }
  if (d_leaf_gain_.Size() < max_leaves_sz) {
    d_leaf_gain_.ResizeDiscard(max_leaves_sz);
  }
  if (d_bit_to_tree_leaf_.Size() < max_leaves_sz) {
    d_bit_to_tree_leaf_.ResizeDiscard(max_leaves_sz);
  }
  if (use_quant) {
    if (d_leaf_qg_.Size() < max_leaves_sz) {
      d_leaf_qg_.ResizeDiscard(max_leaves_sz);
    }
    if (d_leaf_qh_.Size() < max_leaves_sz) {
      d_leaf_qh_.ResizeDiscard(max_leaves_sz);
    }
  }

  const int init_blocks = std::min<int>(
      1024, std::max<int>(1, (num_used_data + kObliviousBlockSize - 1) / kObliviousBlockSize));
  const bool use_idx = (used_indices != nullptr);

  std::vector<double> h_leaf_g(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> h_leaf_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<int32_t> h_leaf_c(static_cast<size_t>(max_leaves), 0);
  std::vector<double> h_leaf_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> h_leaf_gain(static_cast<size_t>(max_leaves), 0.0);

  double grad_scale = 1.0;
  double hess_scale = 1.0;
  double extra_l2 = 0.0;

  // Initialize leaf_ids = 0 and reduce exact root (sum_g, sum_h, cnt).
  if (use_quant) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qg_.RawData(), 0, sizeof(int64_t), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qh_.RawData(), 0, sizeof(int64_t), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, sizeof(int32_t), stream));
    if (num_used_data > 0) {
      if (use_idx) {
        ObliviousInitRootQuantKernel<true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
            num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawData(),
            d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
      } else {
        ObliviousInitRootQuantKernel<false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
            num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawData(),
            d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<int64_t>(d_leaf_qg_.RawDataReadOnly(), d_leaf_qg_.RawData(), 1, ncclInt64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<int64_t>(d_leaf_qh_.RawDataReadOnly(), d_leaf_qh_.RawData(), 1, ncclInt64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<int32_t>(d_leaf_c_.RawDataReadOnly(), d_leaf_c_.RawData(), 1, ncclInt32, ncclSum, nccl_comm, stream);
    }
#endif  // USE_NCCL

    int64_t root_qg = 0;
    int64_t root_qh = 0;
    score_t h_grad_scale_raw = 0;
    score_t h_hess_scale_raw = 0;
    CopyFromCUDADeviceToHostAsync<int64_t>(&root_qg, d_leaf_qg_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int64_t>(&root_qh, d_leaf_qh_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_leaf_c.data(), d_leaf_c_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<score_t>(&h_grad_scale_raw, quant->grad_scale_ptr, 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<score_t>(&h_hess_scale_raw, quant->hess_scale_ptr, 1, stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);

    grad_scale = static_cast<double>(h_grad_scale_raw);
    hess_scale = static_cast<double>(h_hess_scale_raw);
    extra_l2 = quant->hessian_ridge_quanta * hess_scale;
    h_leaf_g[0] = static_cast<double>(root_qg) * grad_scale;
    h_leaf_h[0] = static_cast<double>(root_qh) * hess_scale;
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, sizeof(int32_t), stream));
    if (num_used_data > 0) {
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
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<double>(d_leaf_g_.RawDataReadOnly(), d_leaf_g_.RawData(), 1, ncclFloat64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<double>(d_leaf_h_.RawDataReadOnly(), d_leaf_h_.RawData(), 1, ncclFloat64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<int32_t>(d_leaf_c_.RawDataReadOnly(), d_leaf_c_.RawData(), 1, ncclInt32, ncclSum, nccl_comm, stream);
    }
#endif  // USE_NCCL

    CopyFromCUDADeviceToHostAsync<double>(h_leaf_g.data(), d_leaf_g_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(h_leaf_h.data(), d_leaf_h_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_leaf_c.data(), d_leaf_c_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }

#ifdef USE_NCCL
  if (nccl_comm != nullptr && cegb_.IsActive()) {
    const auto& local_unused = cegb_.cur_tree_unused();
    if (!local_unused.empty()) {
      std::vector<data_size_t> global_unused = local_unused;
      CUDAVector<data_size_t> d_cegb_unused;
      d_cegb_unused.Resize(local_unused.size());
      CopyFromHostToCUDADeviceAsync<data_size_t>(
          d_cegb_unused.RawData(), local_unused.data(), local_unused.size(), stream, __FILE__, __LINE__);
      const ncclDataType_t ds_type = (sizeof(data_size_t) == 4) ? ncclInt32 : ncclInt64;
      NCCLAllReduce<data_size_t>(
          d_cegb_unused.RawDataReadOnly(), d_cegb_unused.RawData(), local_unused.size(),
          ds_type, ncclSum, nccl_comm, stream);
      CopyFromCUDADeviceToHostAsync<data_size_t>(
          global_unused.data(), d_cegb_unused.RawDataReadOnly(), local_unused.size(), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      cegb_.SyncGlobalCounts(static_cast<data_size_t>(h_leaf_c[0]), global_unused.data());
    } else {
      cegb_.SyncGlobalCounts(static_cast<data_size_t>(h_leaf_c[0]), nullptr);
    }
  }
#endif  // USE_NCCL

  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double l2_eff = l2 + extra_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  // Root node is never path-smoothed and uses plain l2 for its leaf output (matching leaf-wise stumps),
  // while its baseline split gain uses l2_eff to match the child gain formula.
  h_leaf_out[0] = ObliviousLeafOutputDevice(h_leaf_g[0], h_leaf_h[0], h_leaf_c[0], 0.0, l1, l2, max_delta, 0.0);
  h_leaf_gain[0] = ObliviousLeafGainDevice(h_leaf_g[0], h_leaf_h[0], h_leaf_c[0], 0.0, l1, l2_eff, max_delta, 0.0);
  tree->SetLeafOutput(0, h_leaf_out[0]);

  std::vector<CUDATreeHostSplit> host_splits;
  host_splits.reserve(static_cast<size_t>(max_leaves - 1));
  // Mapping from current level's bit-order leaf b in [0, 2^d) to Tree leaf ID.
  std::vector<int32_t> bit_to_tree_leaf = {0};
  int next_tree_leaf_id = 1;
  std::vector<int8_t> bynode_scratch;

  if (h_leaf_c[0] >= 2 * config->min_data_in_leaf) {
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

    // Filter bynode features for this level if feature_fraction_bynode or feature_fraction_bylevel < 1.0.
    // On the quantized path, use ColSampler::GetByNodeKeyed keyed by (tree_counter, depth)
    // so feature sampling is independent of slot history / forest_group scheduling.
    std::vector<ObliviousFeatureDesc> level_descs;
    if (col_sampler->level_sampling() || config->feature_fraction_bynode < 1.0 - kEpsilon) {
      const int8_t* mask_ptr = nullptr;
      if (col_sampler->level_sampling()) {
        col_sampler->GetByObliviousLevel(d, &bynode_scratch);
        mask_ptr = bynode_scratch.data();
      } else if (use_quant) {
        bynode_scratch.resize(static_cast<size_t>(num_features));
        const uint64_t node_key = ColSampler::MixKey((tree_counter << 8) ^ static_cast<uint64_t>(d));
        col_sampler->GetByNodeKeyed(node_key, bynode_scratch.data());
        mask_ptr = bynode_scratch.data();
      } else {
        mask_ptr = col_sampler->GetByNode(tree, bit_to_tree_leaf[0], &bynode_scratch).data();
      }
      level_descs.reserve(all_descs.size());
      for (const auto& desc : all_descs) {
        if (mask_ptr[static_cast<size_t>(desc.inner_feature)] &&
            (!use_fp || (desc.inner_feature % fp_num_ranks == fp_rank))) {
          level_descs.push_back(desc);
        }
      }
    } else if (use_fp) {
      level_descs.reserve(all_descs.size());
      for (const auto& desc : all_descs) {
        if (desc.inner_feature % fp_num_ranks == fp_rank) {
          level_descs.push_back(desc);
        }
      }
    } else {
      level_descs = all_descs;
    }
    if (!use_fp && level_descs.empty()) {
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
    const size_t bytes_per_bin_per_leaf =
        (use_quant ? (sizeof(int64_t) * 2) : (sizeof(double) * 2)) + sizeof(int32_t);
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
        d_chunk_descs_.ResizeDiscard(static_cast<size_t>(chunk_n));
      }
      if (d_chunk_best_.Size() < static_cast<size_t>(chunk_n)) {
        d_chunk_best_.ResizeDiscard(static_cast<size_t>(chunk_n));
      }
      if (use_quant) {
        if (d_hist_qg_.Size() < total_slots) {
          d_hist_qg_.ResizeDiscard(total_slots);
        }
        if (d_hist_qh_.Size() < total_slots) {
          d_hist_qh_.ResizeDiscard(total_slots);
        }
        if (d_hist_c_.Size() < total_slots) {
          d_hist_c_.ResizeDiscard(total_slots);
        }
      } else {
        if (d_hist_g_.Size() < total_slots) {
          d_hist_g_.ResizeDiscard(total_slots);
        }
        if (d_hist_h_.Size() < total_slots) {
          d_hist_h_.ResizeDiscard(total_slots);
        }
        if (d_hist_c_.Size() < total_slots) {
          d_hist_c_.ResizeDiscard(total_slots);
        }
      }

      CopyFromHostToCUDADeviceAsync<ObliviousFeatureDesc>(
          d_chunk_descs_.RawData(), level_descs.data() + cursor,
          static_cast<size_t>(chunk_n), stream, __FILE__, __LINE__);
      if (use_quant) {
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_qg_.RawData(), 0, total_slots * sizeof(int64_t), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_qh_.RawData(), 0, total_slots * sizeof(int64_t), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_c_.RawData(), 0, total_slots * sizeof(int32_t), stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_g_.RawData(), 0, total_slots * sizeof(double), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_h_.RawData(), 0, total_slots * sizeof(double), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_c_.RawData(), 0, total_slots * sizeof(int32_t), stream));
      }

      // Choose row-tile parallelism so SMs stay saturated regardless of feature count.
      const int target_blocks = std::max<int>(1, 512 / std::max(1, chunk_n));
      const int max_row_tiles = std::max<int>(1, (num_used_data + kObliviousBlockSize * 4 - 1) / (kObliviousBlockSize * 4));
      const int row_tiles = std::min<int>(std::max<int>(1, target_blocks), std::min<int>(64, max_row_tiles));
      const dim3 hist_grid(static_cast<unsigned int>(chunk_n), static_cast<unsigned int>(row_tiles), 1u);

      if (use_quant) {
        if (num_used_data > 0) {
          // Exact worst-case rows visited by blockIdx.y == 0 under grid-stride of (row_tiles * blockDim.x).
          const uint64_t tile_stride_rows = static_cast<uint64_t>(row_tiles) * static_cast<uint64_t>(kObliviousBlockSize);
          const uint64_t max_rows_in_tile =
              ((static_cast<uint64_t>(num_used_data) / tile_stride_rows) + 1ULL) *
              static_cast<uint64_t>(kObliviousBlockSize);
          const uint64_t max_q_mag =
              (quant->num_grad_quant_bins > 0)
                  ? std::min<uint64_t>(32768ULL, static_cast<uint64_t>(quant->num_grad_quant_bins) * 2ULL + 16ULL)
                  : 32768ULL;
          const bool can_use_smem_i32 = (max_rows_in_tile <= 2000000000ULL / max_q_mag);
          if (can_use_smem_i32) {
            if (use_idx) {
              ObliviousBuildHistChunkQuantI32Kernel<true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                  num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                  d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
                  d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData());
            } else {
              ObliviousBuildHistChunkQuantI32Kernel<false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                  num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                  d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
                  d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData());
            }
          } else {
            if (use_idx) {
              ObliviousBuildHistChunkQuantI64Kernel<true><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                  num_used_data, used_indices, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                  d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
                  d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData());
            } else {
              ObliviousBuildHistChunkQuantI64Kernel<false><<<hist_grid, kObliviousBlockSize, 0, stream>>>(
                  num_used_data, nullptr, quant->packed_gh, d_leaf_ids_.RawDataReadOnly(),
                  d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
                  d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData());
            }
          }
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
        }
#ifdef USE_NCCL
        if (nccl_comm != nullptr) {
          NCCLAllReduce<int64_t>(d_hist_qg_.RawDataReadOnly(), d_hist_qg_.RawData(), total_slots, ncclInt64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<int64_t>(d_hist_qh_.RawDataReadOnly(), d_hist_qh_.RawData(), total_slots, ncclInt64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<int32_t>(d_hist_c_.RawDataReadOnly(), d_hist_c_.RawData(), total_slots, ncclInt32, ncclSum, nccl_comm, stream);
        }
#endif  // USE_NCCL

        ObliviousFindBestNumericalChunkQuantKernel<<<chunk_n, kObliviousBlockSize, 0, stream>>>(
            d_chunk_descs_.RawDataReadOnly(), num_level_leaves,
            d_hist_qg_.RawData(), d_hist_qh_.RawData(), d_hist_c_.RawData(),
            d_leaf_qg_.RawDataReadOnly(), d_leaf_qh_.RawDataReadOnly(), d_leaf_c_.RawDataReadOnly(),
            d_leaf_out_.RawDataReadOnly(), d_leaf_gain_.RawDataReadOnly(),
            grad_scale, hess_scale,
            config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
            l1, l2_eff, max_delta, ps, config->min_gain_to_split,
            config->extra_trees, config->extra_seed, tree_counter, d,
            d_chunk_best_.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      } else {
        if (num_used_data > 0) {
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
        }
#ifdef USE_NCCL
        if (nccl_comm != nullptr) {
          NCCLAllReduce<double>(d_hist_g_.RawDataReadOnly(), d_hist_g_.RawData(), total_slots, ncclFloat64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<double>(d_hist_h_.RawDataReadOnly(), d_hist_h_.RawData(), total_slots, ncclFloat64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<int32_t>(d_hist_c_.RawDataReadOnly(), d_hist_c_.RawData(), total_slots, ncclInt32, ncclSum, nccl_comm, stream);
        }
#endif  // USE_NCCL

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
      }

      std::vector<ObliviousFeatureBest> h_chunk_best(static_cast<size_t>(chunk_n));
      CopyFromCUDADeviceToHostAsync<ObliviousFeatureBest>(
          h_chunk_best.data(), d_chunk_best_.RawDataReadOnly(),
          static_cast<size_t>(chunk_n), stream, __FILE__, __LINE__);

      // Batch ALL categorical and >kMaxSmemBins host-scored histograms in this chunk BEFORE the single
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
      std::vector<int64_t> batch_fqg, batch_fqh;
      std::vector<int32_t> batch_fc(total_host_slots);
      if (use_quant && total_host_slots > 0) {
        batch_fqg.resize(total_host_slots);
        batch_fqh.resize(total_host_slots);
      }
      for (const auto& sl : host_slices) {
        const ObliviousFeatureDesc& fd = level_descs[cursor + static_cast<size_t>(sl.chunk_idx)];
        const size_t f_off = static_cast<size_t>(fd.hist_bin_offset) * static_cast<size_t>(num_level_leaves);
        if (use_quant) {
          CopyFromCUDADeviceToHostAsync<int64_t>(
              batch_fqg.data() + sl.host_offset, d_hist_qg_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
          CopyFromCUDADeviceToHostAsync<int64_t>(
              batch_fqh.data() + sl.host_offset, d_hist_qh_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
        } else {
          CopyFromCUDADeviceToHostAsync<double>(
              batch_fg.data() + sl.host_offset, d_hist_g_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
          CopyFromCUDADeviceToHostAsync<double>(
              batch_fh.data() + sl.host_offset, d_hist_h_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
        }
        CopyFromCUDADeviceToHostAsync<int32_t>(
            batch_fc.data() + sl.host_offset, d_hist_c_.RawDataReadOnly() + f_off, sl.slots, stream, __FILE__, __LINE__);
      }
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      if (use_quant && total_host_slots > 0) {
        for (size_t s = 0; s < total_host_slots; ++s) {
          batch_fg[s] = static_cast<double>(batch_fqg[s]) * grad_scale;
          batch_fh[s] = static_cast<double>(batch_fqh[s]) * hess_scale;
        }
      }

      size_t host_slice_pos = 0;
      for (int i = 0; i < chunk_n; ++i) {
        const ObliviousFeatureDesc& fd = level_descs[cursor + static_cast<size_t>(i)];
        const double feat_pen = cegb_.PenaltyForFeature(fd.real_feature);
        if (fd.is_categorical != 0u || fd.num_bin > kMaxSmemBins) {
          const auto& sl = host_slices[host_slice_pos++];
          const int prev_f = best_inner_f;
          ScoreHostFeatureFromHist(
              fd, num_level_leaves,
              batch_fg.data() + sl.host_offset, batch_fh.data() + sl.host_offset, batch_fc.data() + sl.host_offset,
              h_leaf_g, h_leaf_h, h_leaf_c, h_leaf_out, h_leaf_gain,
              config, tree_counter, d,
              &best_gain, &best_inner_f, &best_real_f, &best_is_cat, &best_use_cat_l2,
              &best_thr, &best_def_left, &best_cat_bins, extra_l2, feat_pen);
          if (best_inner_f == fd.inner_feature && (prev_f != fd.inner_feature || best_is_cat || fd.num_bin > kMaxSmemBins)) {
            best_desc = fd;
          }
        } else if (h_chunk_best[static_cast<size_t>(i)].valid != 0u) {
          const auto& c = h_chunk_best[static_cast<size_t>(i)];
          const double adj_gain = c.total_gain - feat_pen;
          if (adj_gain > config->min_gain_to_split) {
            const bool better = (best_inner_f < 0) ||
                                (adj_gain > best_gain) ||
                                (adj_gain == best_gain && c.real_feature < best_real_f);
            if (better) {
              best_gain = adj_gain;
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
      }
      cursor = chunk_end;
    }

    if (use_fp) {
      FeatureParallelMergeState::ObliviousCandidate cand;
      cand.gain = best_gain;
      cand.inner_feature = best_inner_f;
      cand.real_feature = best_real_f;
      cand.threshold = best_thr;
      cand.is_cat = best_is_cat;
      cand.use_cat_l2 = best_use_cat_l2;
      cand.default_left = best_def_left;
      cand.cat_bins = best_cat_bins;
      fp_merge_state->MergeObliviousSplit(fp_rank, d, &cand);
      best_gain = cand.gain;
      best_inner_f = cand.inner_feature;
      best_real_f = cand.real_feature;
      best_thr = cand.threshold;
      best_is_cat = cand.is_cat;
      best_use_cat_l2 = cand.use_cat_l2;
      best_def_left = cand.default_left;
      best_cat_bins = std::move(cand.cat_bins);
      if (best_inner_f >= 0) {
        for (const auto& fd : all_descs) {
          if (fd.inner_feature == best_inner_f) {
            best_desc = fd;
            break;
          }
        }
      }
    }

    if (best_inner_f < 0 || !(best_gain > config->min_gain_to_split)) {
      break;
    }
    const double level_pen = cegb_.PenaltyForFeature(best_real_f);
    cegb_.OnSplitSelected(best_real_f, h_cegb_used_ptr, num_used_data);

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
        d_cat_bitset_.ResizeDiscard(cat_bitset_inner.size());
      }
      CopyFromHostToCUDADeviceAsync<uint32_t>(
          d_cat_bitset_.RawData(), cat_bitset_inner.data(), cat_bitset_inner.size(), stream, __FILE__, __LINE__);
    }

    // Update leaf_ids in-place and reduce exact child (sum_g, sum_h, cnt) for all 2^(d+1) leaves.
    const int next_num_leaves = num_level_leaves * 2;
    std::vector<double> next_g(static_cast<size_t>(next_num_leaves));
    std::vector<double> next_h(static_cast<size_t>(next_num_leaves));
    std::vector<int32_t> next_c(static_cast<size_t>(next_num_leaves));

    if (use_quant) {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qg_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(int64_t), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_qh_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(int64_t), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(int32_t), stream));
      if (num_used_data > 0) {
        if (use_idx) {
          if (best_is_cat) {
            ObliviousUpdateLeafIdAndSumsQuantKernel<true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, quant->packed_gh, best_desc, best_thr, best_def_left,
                d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
                next_num_leaves, d_leaf_ids_.RawData(),
                d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousUpdateLeafIdAndSumsQuantKernel<true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, quant->packed_gh, best_desc, best_thr, best_def_left,
                nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
                d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
          }
        } else {
          if (best_is_cat) {
            ObliviousUpdateLeafIdAndSumsQuantKernel<false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, quant->packed_gh, best_desc, best_thr, best_def_left,
                d_cat_bitset_.RawDataReadOnly(), static_cast<int>(cat_bitset_inner.size()),
                next_num_leaves, d_leaf_ids_.RawData(),
                d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousUpdateLeafIdAndSumsQuantKernel<false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, quant->packed_gh, best_desc, best_thr, best_def_left,
                nullptr, 0, next_num_leaves, d_leaf_ids_.RawData(),
                d_leaf_qg_.RawData(), d_leaf_qh_.RawData(), d_leaf_c_.RawData());
          }
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        NCCLAllReduce<int64_t>(d_leaf_qg_.RawDataReadOnly(), d_leaf_qg_.RawData(), static_cast<size_t>(next_num_leaves), ncclInt64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<int64_t>(d_leaf_qh_.RawDataReadOnly(), d_leaf_qh_.RawData(), static_cast<size_t>(next_num_leaves), ncclInt64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<int32_t>(d_leaf_c_.RawDataReadOnly(), d_leaf_c_.RawData(), static_cast<size_t>(next_num_leaves), ncclInt32, ncclSum, nccl_comm, stream);
      }
#endif  // USE_NCCL

      std::vector<int64_t> next_qg(static_cast<size_t>(next_num_leaves));
      std::vector<int64_t> next_qh(static_cast<size_t>(next_num_leaves));
      CopyFromCUDADeviceToHostAsync<int64_t>(next_qg.data(), d_leaf_qg_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int64_t>(next_qh.data(), d_leaf_qh_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(next_c.data(), d_leaf_c_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      for (int i = 0; i < next_num_leaves; ++i) {
        next_g[static_cast<size_t>(i)] = static_cast<double>(next_qg[static_cast<size_t>(i)]) * grad_scale;
        next_h[static_cast<size_t>(i)] = static_cast<double>(next_qh[static_cast<size_t>(i)]) * hess_scale;
      }
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, static_cast<size_t>(next_num_leaves) * sizeof(int32_t), stream));
      if (num_used_data > 0) {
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
      }
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        NCCLAllReduce<double>(d_leaf_g_.RawDataReadOnly(), d_leaf_g_.RawData(), static_cast<size_t>(next_num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<double>(d_leaf_h_.RawDataReadOnly(), d_leaf_h_.RawData(), static_cast<size_t>(next_num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<int32_t>(d_leaf_c_.RawDataReadOnly(), d_leaf_c_.RawData(), static_cast<size_t>(next_num_leaves), ncclInt32, ncclSum, nccl_comm, stream);
      }
#endif  // USE_NCCL

      CopyFromCUDADeviceToHostAsync<double>(next_g.data(), d_leaf_g_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<double>(next_h.data(), d_leaf_h_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(next_c.data(), d_leaf_c_.RawDataReadOnly(), static_cast<size_t>(next_num_leaves), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    }

    const MissingType best_mt = train_data->FeatureBinMapper(best_inner_f)->missing_type();
    std::vector<int32_t> next_bit_to_tree_leaf(static_cast<size_t>(next_num_leaves), 0);
    std::vector<double> next_out(static_cast<size_t>(next_num_leaves), 0.0);
    std::vector<double> next_gain(static_cast<size_t>(next_num_leaves), 0.0);

    const size_t level_split_start = host_splits.size();
    double sum_raw_level_gain = 0.0;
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
      const double split_l2 = (best_is_cat && best_use_cat_l2) ? (l2_eff + config->cat_l2) : l2_eff;
      const double lout = ObliviousLeafOutputDevice(lg, lh, lc, pout, l1, split_l2, max_delta, ps);
      const double rout = ObliviousLeafOutputDevice(rg, rh, rc, pout, l1, split_l2, max_delta, ps);
      const double lgain_split = ObliviousLeafGainDevice(lg, lh, lc, pout, l1, split_l2, max_delta, ps);
      const double rgain_split = ObliviousLeafGainDevice(rg, rh, rc, pout, l1, split_l2, max_delta, ps);
      const double lgain_val = ObliviousLeafGainDevice(lg, lh, lc, pout, l1, l2_eff, max_delta, ps);
      const double rgain_val = ObliviousLeafGainDevice(rg, rh, rc, pout, l1, l2_eff, max_delta, ps);
      const double node_gain = (lc > 0 && rc > 0) ? std::max(0.0, lgain_split + rgain_split - pgain) : 0.0;
      sum_raw_level_gain += node_gain;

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
    if (level_pen > 0.0 && sum_raw_level_gain > 0.0) {
      const double gain_scale = std::max(0.0, 1.0 - level_pen / sum_raw_level_gain);
      for (size_t idx = level_split_start; idx < host_splits.size(); ++idx) {
        host_splits[idx].gain *= gain_scale;
      }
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
  }  // h_leaf_c[0] >= 2 * min_data_in_leaf

  // Optional exact leaf renewal (quant_train_renew_leaf=true): recompute non-empty final leaves
  // from full-precision gradients/hessians using plain lambda_l2 and no path_smooth (matching
  // leaf-wise RenewLeafOutputKernel and CPU RenewIntGradTreeOutput), while preserving inherited
  // outputs on empty symmetric leaves. Under deterministic=true, use the zero-FP-atomic
  // 1-block-per-leaf reduction for bit-exact repeatability.
  if (use_quant && quant->renew_leaf) {
    const int final_num_leaves = static_cast<int>(bit_to_tree_leaf.size());
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_g_.RawData(), 0, static_cast<size_t>(final_num_leaves) * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_h_.RawData(), 0, static_cast<size_t>(final_num_leaves) * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_c_.RawData(), 0, static_cast<size_t>(final_num_leaves) * sizeof(int32_t), stream));
    if (num_used_data > 0) {
      if (config->deterministic) {
        if (use_idx) {
          if (is_constant_hessian) {
            ObliviousRenewLeafExactSumsDetKernel<true, true><<<final_num_leaves, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousRenewLeafExactSumsDetKernel<true, false><<<final_num_leaves, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          }
        } else {
          if (is_constant_hessian) {
            ObliviousRenewLeafExactSumsDetKernel<false, true><<<final_num_leaves, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousRenewLeafExactSumsDetKernel<false, false><<<final_num_leaves, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          }
        }
      } else {
        if (use_idx) {
          if (is_constant_hessian) {
            ObliviousRenewLeafExactSumsKernel<true, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                final_num_leaves, d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousRenewLeafExactSumsKernel<true, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, used_indices, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                final_num_leaves, d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          }
        } else {
          if (is_constant_hessian) {
            ObliviousRenewLeafExactSumsKernel<false, true><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                final_num_leaves, d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          } else {
            ObliviousRenewLeafExactSumsKernel<false, false><<<init_blocks, kObliviousBlockSize, 0, stream>>>(
                num_used_data, nullptr, gradients, hessians, d_leaf_ids_.RawDataReadOnly(),
                final_num_leaves, d_leaf_g_.RawData(), d_leaf_h_.RawData(), d_leaf_c_.RawData());
          }
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<double>(d_leaf_g_.RawDataReadOnly(), d_leaf_g_.RawData(), static_cast<size_t>(final_num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<double>(d_leaf_h_.RawDataReadOnly(), d_leaf_h_.RawData(), static_cast<size_t>(final_num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<int32_t>(d_leaf_c_.RawDataReadOnly(), d_leaf_c_.RawData(), static_cast<size_t>(final_num_leaves), ncclInt32, ncclSum, nccl_comm, stream);
    }
#endif  // USE_NCCL

    std::vector<double> exact_g(static_cast<size_t>(final_num_leaves), 0.0);
    std::vector<double> exact_h(static_cast<size_t>(final_num_leaves), 0.0);
    std::vector<int32_t> exact_c(static_cast<size_t>(final_num_leaves), 0);
    CopyFromCUDADeviceToHostAsync<double>(exact_g.data(), d_leaf_g_.RawDataReadOnly(), static_cast<size_t>(final_num_leaves), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(exact_h.data(), d_leaf_h_.RawDataReadOnly(), static_cast<size_t>(final_num_leaves), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(exact_c.data(), d_leaf_c_.RawDataReadOnly(), static_cast<size_t>(final_num_leaves), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);

    if (host_splits.empty()) {
      if (exact_c[0] > 0) {
        tree->SetLeafOutput(0, ObliviousLeafOutputDevice(exact_g[0], exact_h[0], exact_c[0], 0.0, l1, l2, max_delta, 0.0));
      }
    } else {
      const int num_parents = final_num_leaves / 2;
      const size_t last_level_offset = host_splits.size() - static_cast<size_t>(num_parents);
      for (int u = 0; u < num_parents; ++u) {
        CUDATreeHostSplit& s = host_splits[last_level_offset + static_cast<size_t>(u)];
        const int left_b = 2 * u;
        const int right_b = 2 * u + 1;
        if (exact_c[static_cast<size_t>(left_b)] > 0) {
          s.left_value = ObliviousLeafOutputDevice(
              exact_g[static_cast<size_t>(left_b)], exact_h[static_cast<size_t>(left_b)],
              exact_c[static_cast<size_t>(left_b)], 0.0, l1, l2, max_delta, 0.0);
        }
        if (exact_c[static_cast<size_t>(right_b)] > 0) {
          s.right_value = ObliviousLeafOutputDevice(
              exact_g[static_cast<size_t>(right_b)], exact_h[static_cast<size_t>(right_b)],
              exact_c[static_cast<size_t>(right_b)], 0.0, l1, l2, max_delta, 0.0);
        }
      }
    }
  }

  // Materialize the complete CUDATree (host arrays + retained GPU leaf values on stream).
  tree->RebuildFromHostSplits(host_splits, stream);

  // Write per-row tree leaf IDs into cuda_data_index_to_leaf_index for GPU UpdateTrainScore.
  if (num_used_data > 0) {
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
}

}  // namespace Falcata

#endif  // USE_CUDA
