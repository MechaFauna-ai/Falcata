/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_oblivious_vector_tree.hpp"

#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

#include "../vector_leaf_cat_sort.hpp"
#include "../vector_leaf_oblivious.hpp"
#include "cuda_oblivious_bin.hu"

namespace Falcata {

namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxPlanes = 16;
constexpr int kSharedSums = 3072;  // 24 KB of int64
constexpr size_t kMaxChunkBytes = static_cast<size_t>(256) * 1024 * 1024;

__device__ __forceinline__ void AddFixed(int64_t* sum, const int64_t value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(sum), static_cast<unsigned long long>(value));  // NOLINT(runtime/int)
}

__device__ __forceinline__ int64_t ToFixed(const score_t value, const double scale) {
  return static_cast<int64_t>(llrint(static_cast<double>(value) * scale));
}

__global__ void DequantizePlaneKernel(const data_size_t num_data, const uint32_t* __restrict__ packed, const bool hessian,
                                      const score_t* __restrict__ scale, score_t* __restrict__ out) {
  const double factor = static_cast<double>(*scale);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_data);
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int16_t value = static_cast<int16_t>(hessian ? (packed[i] & 0xffffu) : (packed[i] >> 16));
    out[i] = static_cast<score_t>(static_cast<double>(value) * factor);
  }
}

/*! \brief The bits of the largest |value| of each plane; NaN counts as larger than infinity */
__global__ void PlaneMaxKernel(const data_size_t num_used, const data_size_t* __restrict__ used_indices,
                               const score_t* __restrict__ hessians, const score_t* __restrict__ gradients,
                               const data_size_t stride, const int num_planes, uint32_t* __restrict__ out) {
  uint32_t largest[kMaxPlanes + 1] = {0};
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_used);
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = used_indices != nullptr ? used_indices[i] : static_cast<data_size_t>(i);
    for (int p = 0; p <= num_planes; ++p) {
      const score_t value = p == 0 ? hessians[row] : gradients[static_cast<size_t>(p - 1) * stride + row];
      const uint32_t bits = __float_as_uint(fabsf(static_cast<float>(value)));
      largest[p] = bits > largest[p] ? bits : largest[p];
    }
  }
  for (int p = 0; p <= num_planes; ++p) {
    if (largest[p] != 0u) {
      atomicMax(out + p, largest[p]);
    }
  }
}

/*! \brief Sums and row counts of every node of a level */
__global__ void NodeSumsKernel(const data_size_t num_used, const data_size_t* __restrict__ used_indices,
                               const score_t* __restrict__ hessians, const score_t* __restrict__ gradients,
                               const data_size_t stride, const int num_planes, const double* __restrict__ scales,
                               const uint16_t* __restrict__ node_ids, const int num_nodes, int64_t* __restrict__ sums,
                               int32_t* __restrict__ counts) {
  __shared__ int64_t shared_sums[kSharedSums];
  __shared__ int32_t shared_counts[kSharedSums / 3];
  const int width = num_planes + 1;
  const int slots = num_nodes * width;
  const bool use_shared = slots <= kSharedSums && num_nodes <= kSharedSums / 3;
  int64_t* local_sums = use_shared ? shared_sums : sums;
  int32_t* local_counts = use_shared ? shared_counts : counts;
  if (use_shared) {
    for (int s = threadIdx.x; s < slots; s += blockDim.x) {
      shared_sums[s] = 0;
    }
    for (int s = threadIdx.x; s < num_nodes; s += blockDim.x) {
      shared_counts[s] = 0;
    }
    __syncthreads();
  }
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_used);
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = used_indices != nullptr ? used_indices[i] : static_cast<data_size_t>(i);
    const int node = node_ids[i];
    for (int p = 0; p < width; ++p) {
      const score_t value = p == 0 ? hessians[row] : gradients[static_cast<size_t>(p - 1) * stride + row];
      AddFixed(local_sums + node * width + p, ToFixed(value, scales[p]));
    }
    atomicAdd(local_counts + node, 1);
  }
  if (use_shared) {
    __syncthreads();
    for (int s = threadIdx.x; s < slots; s += blockDim.x) {
      if (shared_sums[s] != 0) {
        AddFixed(sums + s, shared_sums[s]);
      }
    }
    for (int s = threadIdx.x; s < num_nodes; s += blockDim.x) {
      if (shared_counts[s] != 0) {
        atomicAdd(counts + s, shared_counts[s]);
      }
    }
  }
}

/*! \brief Histograms of a chunk of features: one block per feature and tile of rows.
 *  Each bin stores [hessian, grad_0, ..., grad_{K-1}, exact row count] (width = num_planes + 2). */
__global__ void HistogramKernel(const data_size_t num_used, const data_size_t* __restrict__ used_indices,
                                const score_t* __restrict__ hessians, const score_t* __restrict__ gradients,
                                const data_size_t stride, const int num_planes, const double* __restrict__ scales,
                                const uint16_t* __restrict__ node_ids, const int num_nodes,
                                const ObliviousFeatureDesc* __restrict__ descs, int64_t* __restrict__ hists) {
  __shared__ int64_t shared_hist[kSharedSums];
  const ObliviousFeatureDesc desc = descs[blockIdx.x];
  const int sum_width = num_planes + 1;
  const int width = num_planes + 2;
  const size_t slots = static_cast<size_t>(num_nodes) * static_cast<size_t>(desc.num_bin) * static_cast<size_t>(width);
  const bool use_shared = slots <= static_cast<size_t>(kSharedSums);
  int64_t* feature_hist = hists + desc.hist_bin_offset * static_cast<size_t>(num_nodes) * static_cast<size_t>(width);
  int64_t* hist = use_shared ? shared_hist : feature_hist;
  if (use_shared) {
    for (size_t s = threadIdx.x; s < slots; s += blockDim.x) {
      shared_hist[s] = 0;
    }
    __syncthreads();
  }
  for (size_t i = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_used);
       i += static_cast<size_t>(gridDim.y) * blockDim.x) {
    const data_size_t row = used_indices != nullptr ? used_indices[i] : static_cast<data_size_t>(i);
    const size_t slot = (static_cast<size_t>(node_ids[i]) * static_cast<size_t>(desc.num_bin) + ObliviousLoadBin(desc, row)) *
                        static_cast<size_t>(width);
    for (int p = 0; p < sum_width; ++p) {
      const score_t value = p == 0 ? hessians[row] : gradients[static_cast<size_t>(p - 1) * stride + row];
      AddFixed(hist + slot + p, ToFixed(value, scales[p]));
    }
    AddFixed(hist + slot + sum_width, 1);
  }
  if (use_shared) {
    __syncthreads();
    for (size_t s = threadIdx.x; s < slots; s += blockDim.x) {
      if (shared_hist[s] != 0) {
        AddFixed(feature_hist + s, shared_hist[s]);
      }
    }
  }
}

/*! \brief The arguments of the split search, by value */
struct SearchArgs {
  const ObliviousFeatureDesc* descs;
  const int64_t* hists;
  const double* inverse_scales;
  const data_size_t* node_count;
  const double* node_hess;
  const double* node_gain;
  const double* node_grad;
  const double* node_output;
  double* candidate_gains;
  uint8_t* candidate_states;
  int* bin_order;
  double* bin_totals;
  int2* cat_meta;
  ObliviousVectorFeatureBest* best;
  ObliviousPlaneRegs regs;
  double lambda_l2;
  double cat_l2;
  double cat_smooth;
  double min_sum_hessian_in_leaf;
  double min_gain_to_split;
  uint64_t tree_index;
  int num_nodes;
  int num_planes;
  int depth;
  int extra_seed;
  bool extra_trees;
  data_size_t min_data_in_leaf;
  data_size_t min_data_per_group;
  int max_cat_to_onehot;
  int max_cat_threshold;
};

/*!
 * \brief The sort keys of a level's categories, as ComputeVectorCatSortKeysCPU computes them; the whole block calls it.
 * \param rows_of_bin a bin b >= 1 is a category of the level if it has rows
 * \param ratios [plane][bin] gradient per hessian; centered here for finite categories
 * \param keys [bin] output sort keys (NaN for categories with any non-finite ratio); also used as scratch finite mask
 */
__device__ void ComputeCategoryKeys(const int num_bin, const int K, const double* rows_of_bin,
                                    double* ratios, double* keys) {
  __shared__ double cov[kMaxPlanes * kMaxPlanes];
  __shared__ double direction[kMaxPlanes];
  __shared__ double plane_max[kMaxPlanes];
  __shared__ double max_abs;
  __shared__ int finite_cnt;
  const int thread = static_cast<int>(threadIdx.x);
  const int block = static_cast<int>(blockDim.x);
  if (K <= 1) {
    for (int b = thread; b < num_bin; b += block) {
      keys[b] = ratios[b];
    }
    __syncthreads();
    return;
  }
  const auto plane = [ratios, num_bin](const int k) {
    return ratios + static_cast<size_t>(k) * static_cast<size_t>(num_bin);
  };
  if (thread == 0) {
    finite_cnt = 0;
  }
  __syncthreads();
  int local_finite = 0;
  for (int b = thread; b < num_bin; b += block) {
    bool ok = (b >= 1 && rows_of_bin[b] > 0.0);
    if (ok) {
      for (int k = 0; k < K; ++k) {
        if (!isfinite(plane(k)[b])) {
          ok = false;
          break;
        }
      }
    }
    keys[b] = ok ? 1.0 : 0.0;
    if (ok) {
      ++local_finite;
    }
  }
  if (local_finite > 0) {
    atomicAdd(&finite_cnt, local_finite);
  }
  __syncthreads();
  const double nan_val = nan("");
  if (finite_cnt <= 1) {
    for (int b = thread; b < num_bin; b += block) {
      keys[b] = (keys[b] != 0.0) ? 0.0 : nan_val;
    }
    __syncthreads();
    return;
  }
  if (thread < K) {
    double* row = plane(thread);
    double sum = 0.0;
    for (int b = 1; b < num_bin; ++b) {
      if (keys[b] != 0.0) {
        sum += row[b];
      }
    }
    const double mean = sum / static_cast<double>(finite_cnt);
    double largest = 0.0;
    if (!isfinite(mean)) {
      largest = INFINITY;
    } else {
      for (int b = 1; b < num_bin; ++b) {
        if (keys[b] != 0.0) {
          const double d = row[b] - mean;
          row[b] = d;
          if (!isfinite(d)) {
            largest = INFINITY;
          } else {
            const double a = fabs(d);
            if (a > largest) {
              largest = a;
            }
          }
        }
      }
    }
    plane_max[thread] = largest;
  }
  __syncthreads();
  if (thread == 0) {
    double largest = 0.0;
    for (int k = 0; k < K; ++k) {
      if (!isfinite(plane_max[k])) {
        largest = INFINITY;
        break;
      }
      if (plane_max[k] > largest) {
        largest = plane_max[k];
      }
    }
    max_abs = largest;
  }
  __syncthreads();
  const bool degenerate = !(max_abs > 0.0) || !isfinite(max_abs);
  if (!degenerate && thread < K * K && thread / K <= thread % K) {
    const double inv_max = 1.0 / max_abs;
    const double* row_a = plane(thread / K);
    const double* row_b = plane(thread % K);
    double sum = 0.0;
    for (int b = 1; b < num_bin; ++b) {
      if (keys[b] != 0.0) {
        sum += VecCatMul(VecCatMul(row_a[b], inv_max), VecCatMul(row_b[b], inv_max));
      }
    }
    cov[thread] = sum;
    cov[(thread % K) * K + thread / K] = sum;
  }
  __syncthreads();
  if (!degenerate && thread == 0) {
    ComputeVectorCatSortDirection(cov, K, direction);
  }
  __syncthreads();
  for (int b = thread; b < num_bin; b += block) {
    const bool is_finite = keys[b] != 0.0;
    double key = nan_val;
    if (is_finite) {
      key = 0.0;
      if (!degenerate) {
        for (int k = 0; k < K; ++k) {
          key += VecCatMul(plane(k)[b], direction[k]);
        }
      }
    }
    keys[b] = key;
  }
  __syncthreads();
}

/*! \brief Prepare per-bin totals, PCA sort keys, and sorted bin order for categorical features only.
 *  Kept separate from FindBestSplitKernel so numerical split search pays zero register/stack/smem overhead. */
__global__ void PrepareCategoricalOrderKernel(const SearchArgs a) {
  __shared__ int shared_flags[2];  // whether bin 0 has rows, and the number of categories
  const ObliviousFeatureDesc desc = a.descs[blockIdx.x];
  const int num_bin = desc.num_bin;
  const int K = a.num_planes;
  const int width = K + 2;
  const size_t chunk_offset = desc.hist_bin_offset;
  const int64_t* hist = a.hists + chunk_offset * static_cast<size_t>(a.num_nodes) * static_cast<size_t>(width);
  int* order = a.bin_order + chunk_offset;
  double* keys = a.bin_totals + static_cast<size_t>(width) * chunk_offset;
  double* rows_of_bin = keys + num_bin;
  double* ratios = rows_of_bin + num_bin;  // [plane][bin]
  const auto bin_row = [hist, num_bin, width](const int node, const int bin) {
    return hist + (static_cast<size_t>(node) * static_cast<size_t>(num_bin) + static_cast<size_t>(bin)) *
                  static_cast<size_t>(width);
  };
  const double hess_factor = a.inverse_scales[0];

  if (threadIdx.x == 0) {
    shared_flags[0] = 0;
    shared_flags[1] = 0;
  }
  __syncthreads();
  for (int b = threadIdx.x; b < num_bin; b += blockDim.x) {
    double grad[kMaxPlanes];
    for (int k = 0; k < K; ++k) {
      grad[k] = 0.0;
    }
    double hess = 0.0;
    int64_t count = 0;
    for (int u = 0; u < a.num_nodes; ++u) {
      if (a.node_count[u] <= 0) {
        continue;
      }
      const int64_t* row = bin_row(u, b);
      hess += static_cast<double>(row[0]) * hess_factor;
      count += row[K + 1];
      for (int k = 0; k < K; ++k) {
        grad[k] += VecCatMul(static_cast<double>(row[1 + k]), a.inverse_scales[1 + k]);
      }
    }
    const double denom = hess + a.cat_smooth;
    for (int k = 0; k < K; ++k) {
      ratios[static_cast<size_t>(k) * static_cast<size_t>(num_bin) + b] = denom > 0.0 ? grad[k] / denom : 0.0;
    }
    rows_of_bin[b] = static_cast<double>(count);
    if (count > 0) {
      atomicAdd(&shared_flags[b == 0 ? 0 : 1], 1);
    }
  }
  __syncthreads();
  const int has_other = shared_flags[0] > 0 ? 1 : 0;
  const int num_cats = shared_flags[1];
  if (threadIdx.x == 0) {
    a.cat_meta[blockIdx.x] = make_int2(has_other, num_cats);
  }
  const bool by_bin = num_cats <= a.max_cat_to_onehot;
  if (!by_bin) {
    ComputeCategoryKeys(num_bin, K, rows_of_bin, ratios, keys);
  }
  for (int b = threadIdx.x; b < num_bin; b += blockDim.x) {
    if (b == 0 || !(rows_of_bin[b] > 0.0)) {
      continue;
    }
    const bool b_nan = !by_bin && isnan(keys[b]);
    int rank = 0;
    for (int other = 1; other < num_bin; ++other) {
      if (rows_of_bin[other] > 0.0) {
        bool first = false;
        if (by_bin) {
          first = other < b;
        } else {
          const bool o_nan = isnan(keys[other]);
          if (o_nan != b_nan) {
            first = !o_nan;
          } else if (o_nan || keys[other] == keys[b]) {
            first = other < b;
          } else {
            first = keys[other] < keys[b];
          }
        }
        rank += first ? 1 : 0;
      }
    }
    order[rank] = b;
  }
}

/*! \brief One feature's best split of the level, one block per feature: the device twin of
 *  vector_leaf_cpu::FindBestObliviousVectorSplit. Each thread scans whole nodes and leaves its gain changes in global
 *  memory; the changes of a candidate are then added in the order of the nodes, as on the CPU.
 *  Templated on CATEGORICAL so numerical split search avoids all categorical state and keeps full SM occupancy. */
template <bool CATEGORICAL>
__global__ void FindBestSplitKernel(const SearchArgs a) {
  __shared__ double shared_gain[kBlockSize];
  __shared__ int shared_candidate[kBlockSize];
  __shared__ int shared_direction[kBlockSize];
  const ObliviousFeatureDesc desc = a.descs[blockIdx.x];
  const int num_bin = desc.num_bin;
  const int K = a.num_planes;
  const int width = K + 2;
  const size_t chunk_offset = desc.hist_bin_offset;
  const int64_t* hist = a.hists + chunk_offset * static_cast<size_t>(a.num_nodes) * static_cast<size_t>(width);
  double* gains = a.candidate_gains + chunk_offset * static_cast<size_t>(a.num_nodes);
  uint8_t* states = a.candidate_states + chunk_offset * static_cast<size_t>(a.num_nodes);
  const auto bin_row = [hist, num_bin, width](const int node, const int bin) {
    return hist + (static_cast<size_t>(node) * static_cast<size_t>(num_bin) + static_cast<size_t>(bin)) *
                  static_cast<size_t>(width);
  };
  const double hess_factor = a.inverse_scales[0];

  int num_cats = 0;
  bool has_other = false;
  const int* order = nullptr;
  const double* rows_of_bin = nullptr;
  if constexpr (CATEGORICAL) {
    const int2 meta = a.cat_meta[blockIdx.x];
    has_other = meta.x != 0;
    num_cats = meta.y;
    order = a.bin_order + chunk_offset;
    rows_of_bin = a.bin_totals + static_cast<size_t>(width) * chunk_offset + num_bin;
  }

  const bool one_hot = CATEGORICAL && num_cats <= a.max_cat_to_onehot;
  const ObliviousNumericalScan scan(num_bin, desc.missing_type == 1u, desc.missing_type == 2u, desc.default_bin);
  const int num_directions = CATEGORICAL ? (one_hot ? 1 : 2) : scan.num_directions;
  const double l2 = a.lambda_l2 + (CATEGORICAL && !one_hot ? a.cat_l2 : 0.0);
  const data_size_t min_side = CATEGORICAL && !one_hot && a.min_data_per_group > a.min_data_in_leaf ?
      a.min_data_per_group : a.min_data_in_leaf;
  const int drawn = !CATEGORICAL && a.extra_trees ?
      ObliviousExtraThreshold(a.extra_seed, a.tree_index, a.depth, desc.real_feature, num_bin) : -1;
  const bool searchable = !CATEGORICAL || (num_cats > 0 && (has_other || num_cats >= 2));

  double best_gain = kMinScore;
  int best_candidate = -1;
  int best_direction = 0;
  for (int direction = 0; searchable && direction < num_directions; ++direction) {
    const bool default_left = ObliviousNumericalScan::DefaultLeft(direction);
    int num_candidates = 0;
    if constexpr (CATEGORICAL) {
      num_candidates = one_hot || has_other ? num_cats : num_cats - 1;
      if (!one_hot && num_candidates > a.max_cat_threshold) {
        num_candidates = a.max_cat_threshold;
      }
    } else {
      num_candidates = scan.LastThreshold(default_left) + 1;
    }
    for (int u = threadIdx.x; u < a.num_nodes; u += blockDim.x) {
      const size_t node_offset = static_cast<size_t>(u) * static_cast<size_t>(num_bin);
      const data_size_t count = a.node_count[u];
      const double node_hess = a.node_hess[u];
      double left_grad[kMaxPlanes];
      double left_hess = 0.0;
      data_size_t left_count = 0;
      double group = 0.0;
      const auto clear = [&]() {
        for (int k = 0; k < K; ++k) {
          left_grad[k] = 0.0;
        }
        left_hess = 0.0;
        left_count = 0;
      };
      const auto add = [&](const int bin) {
        const int64_t* row = bin_row(u, bin);
        left_hess += static_cast<double>(row[0]) * hess_factor;
        left_count += static_cast<data_size_t>(row[K + 1]);
        for (int k = 0; k < K; ++k) {
          left_grad[k] += static_cast<double>(row[1 + k]) * a.inverse_scales[1 + k];
        }
      };
      clear();
      if constexpr (!CATEGORICAL) {
        if (count > 0 && scan.MissingBin(default_left) >= 0) {
          add(scan.MissingBin(default_left));
        }
      }
      for (int c = 0; c < num_candidates; ++c) {
        states[node_offset + c] = 0;
        if (count <= 0) {
          continue;
        }
        if constexpr (CATEGORICAL) {
          if (one_hot) {
            clear();
          }
          const int bin = order[direction == 0 ? c : num_cats - 1 - c];
          add(bin);
          if (!one_hot) {
            group += rows_of_bin[bin];
            if (group < static_cast<double>(a.min_data_per_group)) {
              continue;
            }
            group = 0.0;
          }
        } else {
          if (!scan.IsZeroBin(c)) {
            add(c);
          }
          if ((drawn >= 0 && c != drawn) || !scan.IsThreshold(c, default_left)) {
            continue;
          }
        }
        const data_size_t right_count = count - left_count;
        if (left_count <= 0 || right_count <= 0) {
          continue;  // the node stays whole
        }
        const double right_hess = node_hess - left_hess;
        if (left_count < min_side || right_count < min_side || left_hess < a.min_sum_hessian_in_leaf ||
            right_hess < a.min_sum_hessian_in_leaf) {
          states[node_offset + c] = static_cast<uint8_t>(kObliviousInvalid);
          continue;
        }
        bool moves = false;
        gains[node_offset + c] = ObliviousNodeGain(
            a.regs, K, left_grad, a.node_grad + static_cast<size_t>(u) * K, a.node_output + static_cast<size_t>(u) * K,
            left_hess, right_hess, l2, left_count, right_count, a.node_gain[u], &moves);
        states[node_offset + c] = static_cast<uint8_t>(moves ? (kObliviousValid | kObliviousMoves) : kObliviousValid);
      }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < num_candidates; c += blockDim.x) {
      double gain = 0.0;
      int state = 0;
      for (int u = 0; u < a.num_nodes; ++u) {
        const size_t slot = static_cast<size_t>(u) * static_cast<size_t>(num_bin) + static_cast<size_t>(c);
        state |= states[slot];
        if ((states[slot] & kObliviousValid) != 0) {
          gain += gains[slot];
        }
      }
      if (state == (kObliviousValid | kObliviousMoves) && gain > a.min_gain_to_split && gain > best_gain) {
        best_gain = gain;
        best_candidate = c;
        best_direction = direction;
      }
    }
    __syncthreads();
  }
  shared_gain[threadIdx.x] = best_gain;
  shared_candidate[threadIdx.x] = best_candidate;
  shared_direction[threadIdx.x] = best_direction;
  __syncthreads();
  if (threadIdx.x == 0) {
    // the first of equal gains, by direction and then candidate, as the CPU's loops visit them
    ObliviousVectorFeatureBest best{kMinScore, -1, 0, num_cats, one_hot ? 1 : 0};
    for (int t = 0; t < kBlockSize; ++t) {
      const int candidate = shared_candidate[t];
      if (candidate < 0) {
        continue;
      }
      const int direction = shared_direction[t];
      const bool earlier = direction != best.direction ? direction < best.direction : candidate < best.candidate;
      if (best.candidate < 0 || shared_gain[t] > best.gain || (shared_gain[t] == best.gain && earlier)) {
        best.gain = shared_gain[t];
        best.candidate = candidate;
        best.direction = direction;
      }
    }
    a.best[blockIdx.x] = best;
  }
}

/*! \brief Every row moves to a child of its node: 2 * node (left) or 2 * node + 1 */
__global__ void SplitRowsKernel(const data_size_t num_used, const data_size_t* __restrict__ used_indices,
                                const ObliviousFeatureDesc desc, const uint32_t threshold, const bool default_left,
                                const uint32_t* __restrict__ bits, const int num_words, uint16_t* __restrict__ node_ids) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_used);
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = used_indices != nullptr ? used_indices[i] : static_cast<data_size_t>(i);
    const uint32_t bin = ObliviousLoadBin(desc, row);
    bool left = bin <= threshold;
    if (desc.is_categorical != 0u) {
      left = static_cast<int>(bin >> 5) < num_words && ((bits[bin >> 5] >> (bin & 31u)) & 1u) != 0u;
    } else if ((desc.missing_type == 1u && bin == desc.default_bin) ||
               (desc.missing_type == 2u && bin == static_cast<uint32_t>(desc.num_bin - 1))) {
      left = default_left;
    }
    node_ids[i] = static_cast<uint16_t>((node_ids[i] << 1) | (left ? 0u : 1u));
  }
}

__global__ void WriteLeavesKernel(const data_size_t num_used, const data_size_t* __restrict__ used_indices,
                                  const uint16_t* __restrict__ node_ids, const int* __restrict__ node_to_leaf,
                                  int* __restrict__ row_to_leaf) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(num_used);
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    row_to_leaf[used_indices != nullptr ? used_indices[i] : static_cast<data_size_t>(i)] = node_to_leaf[node_ids[i]];
  }
}

int NumBlocks(const data_size_t rows) { return std::min(std::max((rows + kBlockSize - 1) / kBlockSize, 1), 1024); }

template <typename T>
T* Reserve(CUDAVector<T>* buffer, const size_t size) {
  if (buffer->Size() < size) {
    buffer->ResizeDiscard(size);
  }
  return buffer->RawData();
}

template <typename T>
T* Upload(CUDAVector<T>* buffer, const T* values, const size_t size) {
  T* device = Reserve(buffer, size);
  if (size > 0) {
    CopyFromHostToCUDADevice<T>(device, values, size, __FILE__, __LINE__);
  }
  return device;
}

}  // namespace

void CUDAObliviousVectorTrainer::PreparePlanes(const CUDAObliviousVectorInput& input, const data_size_t num_data) {
  const int K = input.num_planes;
  gradients_ = input.gradients;
  hessians_ = input.hessians;
  stride_ = num_data;
  if (!input.quantized_planes.empty()) {
    CHECK_EQ(static_cast<int>(input.quantized_planes.size()), K);
    score_t* values = Reserve(&cuda_dequantized_, static_cast<size_t>(num_data) * static_cast<size_t>(K + 1));
    for (int p = 0; p <= K; ++p) {
      DequantizePlaneKernel<<<NumBlocks(num_data), kBlockSize>>>(
          num_data, input.quantized_planes[static_cast<size_t>(std::max(p - 1, 0))], p == 0,
          p == 0 ? input.hessian_scale : input.gradient_scales + (p - 1),
          values + static_cast<size_t>(p) * static_cast<size_t>(num_data));
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    hessians_ = values;
    gradients_ = values + num_data;
  }
  uint32_t* plane_max = Reserve(&cuda_plane_max_, static_cast<size_t>(K + 1));
  SetCUDAMemory<uint32_t>(plane_max, 0, static_cast<size_t>(K + 1), __FILE__, __LINE__);
  PlaneMaxKernel<<<NumBlocks(input.num_used), kBlockSize>>>(input.num_used, input.used_indices, hessians_, gradients_,
                                                           stride_, K, plane_max);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  std::vector<uint32_t> bits(static_cast<size_t>(K + 1));
  CopyFromCUDADeviceToHost<uint32_t>(bits.data(), plane_max, bits.size(), __FILE__, __LINE__);
  int row_bits = 0;
  while ((static_cast<int64_t>(1) << row_bits) <= static_cast<int64_t>(input.num_used)) {
    ++row_bits;
  }
  scales_.assign(static_cast<size_t>(K + 1), 1.0);
  for (int p = 0; p <= K; ++p) {
    float largest = 0.0f;
    std::memcpy(&largest, &bits[static_cast<size_t>(p)], sizeof(largest));
    if (!std::isfinite(largest)) {
      Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf: the gradients or hessians contain NaN or infinity.");
    }
    if (largest > 0.0f) {
      int exponent = 0;
      std::frexp(largest, &exponent);  // largest <= 2^exponent, so that the sum of all rows stays below 2^62
      scales_[static_cast<size_t>(p)] = std::ldexp(1.0, 62 - row_bits - exponent);
    }
  }
}

void CUDAObliviousVectorTrainer::SumNodes(const CUDAObliviousVectorInput& input, const int num_nodes,
                                          std::vector<double>* sum_hess, std::vector<double>* sum_grad,
                                          std::vector<data_size_t>* count) {
  const size_t width = static_cast<size_t>(input.num_planes + 1);
  const size_t nodes = static_cast<size_t>(num_nodes);
  int64_t* sums = Reserve(&cuda_node_sums_, nodes * width);
  int32_t* counts = Reserve(&cuda_node_counts_, nodes);
  SetCUDAMemory<int64_t>(sums, 0, nodes * width, __FILE__, __LINE__);
  SetCUDAMemory<int32_t>(counts, 0, nodes, __FILE__, __LINE__);
  NodeSumsKernel<<<NumBlocks(input.num_used), kBlockSize>>>(
      input.num_used, input.used_indices, hessians_, gradients_, stride_, input.num_planes, cuda_scales_.RawDataReadOnly(),
      cuda_node_ids_.RawDataReadOnly(), num_nodes, sums, counts);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  std::vector<int64_t> host_sums(nodes * width);
  CopyFromCUDADeviceToHost<int64_t>(host_sums.data(), sums, host_sums.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<data_size_t>(count->data(), counts, nodes, __FILE__, __LINE__);
  for (size_t u = 0; u < nodes; ++u) {
    (*sum_hess)[u] = static_cast<double>(host_sums[u * width]) / scales_[0];
    for (size_t k = 0; k + 1 < width; ++k) {
      (*sum_grad)[u * (width - 1) + k] = static_cast<double>(host_sums[u * width + 1 + k]) / scales_[1 + k];
    }
  }
}

void CUDAObliviousVectorTrainer::Train(const Dataset* train_data, const CUDAColumnData* column_data, const Config* config,
                                       ColSampler* col_sampler, const CUDAObliviousVectorInput& input, CUDATree* tree,
                                       int* row_to_leaf) {
  using vector_leaf_cpu::ObliviousVectorLevel;
  using vector_leaf_cpu::ObliviousVectorSplit;
  const int K = input.num_planes;
  const size_t width = static_cast<size_t>(K + 1);
  CHECK_GE(K, 2);
  CHECK_LE(K, kMaxPlanes);
  CHECK_NOTNULL(input.hessians);
  CHECK_LE(config->max_depth, 16);  // node ids are 16-bit
  const int num_blocks = NumBlocks(input.num_used);

  PreparePlanes(input, train_data->num_data());
  std::vector<double> scales_and_inverses(scales_);
  for (const double scale : scales_) {
    scales_and_inverses.push_back(1.0 / scale);
  }
  const double* scales = Upload(&cuda_scales_, scales_and_inverses.data(), 2 * width);
  uint16_t* node_ids = Reserve(&cuda_node_ids_, static_cast<size_t>(std::max(input.num_used, 1)));
  SetCUDAMemory<uint16_t>(node_ids, 0, static_cast<size_t>(std::max(input.num_used, 1)), __FILE__, __LINE__);

  double lambda_l2 = config->lambda_l2;
  if (input.hessian_ridge_quanta > 0.0) {
    score_t hessian_scale = 0;
    CopyFromCUDADeviceToHost<score_t>(&hessian_scale, input.hessian_scale, 1, __FILE__, __LINE__);
    lambda_l2 += input.hessian_ridge_quanta * static_cast<double>(hessian_scale);
  }
  const ObliviousPlaneRegs regs(VectorLeafReg{config->lambda_l1, VectorSearchMaxDeltaStep(config), config->path_smooth},
                                input.plane_scales, K);
  ObliviousVectorLevel level;
  level.Resize(1, K);
  SumNodes(input, 1, &level.sum_hess, &level.sum_grad, &level.count);
  vector_leaf_cpu::SetObliviousNodeValues(regs.Unsmoothed(), config->lambda_l2, lambda_l2,
                                          std::vector<double>(static_cast<size_t>(K), 0.0), &level);
  if (input.set_outputs) {
    // the leaf of a tree without a split, as the CPU learner sets it
    for (int k = 0; k < K; ++k) {
      tree->SetLeafOutput(0, k, regs.Plane(k).Output(level.grad(0)[k], level.sum_hess[0] + 2.0 * static_cast<double>(kEpsilon), lambda_l2,
                                              level.count[0], level.out(0)[k]));
    }
    tree->SyncLeafOutputFromHostToCUDA();
  }

  const std::vector<ObliviousFeatureDesc> tree_descs =
      MakeObliviousFeatureDescs(train_data, column_data, col_sampler->is_feature_used_bytree());
  std::vector<int> leaves = {0};
  std::vector<CUDATreeHostSplit> tree_splits;
  std::vector<int8_t> mask;
  uint64_t level_key = input.root_key;
  for (int depth = 0; depth < config->max_depth; ++depth) {
    if (std::none_of(level.count.begin(), level.count.end(), [config](data_size_t count) {
          return static_cast<int64_t>(count) >= 2 * static_cast<int64_t>(config->min_data_in_leaf);
        })) {
      break;
    }
    vector_leaf_cpu::SampleObliviousLevelFeatures(config, col_sampler, tree, leaves[0], level_key,
                                                  train_data->num_features(), &mask);
    level_key = vector_leaf_key::Left(level_key);
    std::vector<ObliviousFeatureDesc> num_descs;
    std::vector<ObliviousFeatureDesc> cat_descs;
    for (const ObliviousFeatureDesc& desc : tree_descs) {
      if (mask[static_cast<size_t>(desc.inner_feature)] == 0) {
        continue;
      }
      if (desc.is_categorical != 0u) {
        cat_descs.push_back(desc);
      } else {
        num_descs.push_back(desc);
      }
    }

    const size_t nodes = static_cast<size_t>(level.num_nodes);
    std::vector<double> level_values(level.sum_hess);
    level_values.insert(level_values.end(), level.gain.begin(), level.gain.end());
    level_values.insert(level_values.end(), level.sum_grad.begin(), level.sum_grad.end());
    level_values.insert(level_values.end(), level.output.begin(), level.output.end());
    SearchArgs args{};
    args.node_hess = Upload(&cuda_level_values_, level_values.data(), level_values.size());
    args.node_gain = args.node_hess + nodes;
    args.node_grad = args.node_gain + nodes;
    args.node_output = args.node_grad + nodes * static_cast<size_t>(K);
    args.node_count = Upload(&cuda_level_counts_, level.count.data(), nodes);
    args.inverse_scales = scales + width;
    args.regs = regs;
    args.lambda_l2 = lambda_l2;
    args.cat_l2 = config->cat_l2;
    args.cat_smooth = config->cat_smooth;
    args.min_sum_hessian_in_leaf = config->min_sum_hessian_in_leaf;
    args.min_gain_to_split = config->min_gain_to_split;
    args.tree_index = input.tree_index;
    args.num_nodes = level.num_nodes;
    args.num_planes = K;
    args.depth = depth;
    args.extra_seed = config->extra_seed;
    args.extra_trees = config->extra_trees;
    args.min_data_in_leaf = config->min_data_in_leaf;
    args.min_data_per_group = config->min_data_per_group;
    args.max_cat_to_onehot = config->max_cat_to_onehot;
    args.max_cat_threshold = config->max_cat_threshold;

    ObliviousVectorSplit best;
    ObliviousFeatureDesc best_desc{};
    const size_t hist_width = static_cast<size_t>(K + 2);
    const int tiles = std::min(std::max((input.num_used + 16383) / 16384, 1), 64);
    const auto search_group = [&](std::vector<ObliviousFeatureDesc>& group, const bool is_categorical) {
      if (group.empty()) {
        return;
      }
      const size_t base_bytes_per_bin = nodes * (hist_width * sizeof(int64_t) + sizeof(double) + sizeof(uint8_t));
      const size_t cat_bytes_per_bin = is_categorical ? (sizeof(int) + hist_width * sizeof(double)) : 0;
      const size_t max_chunk_bins = std::max<size_t>(kMaxChunkBytes / (base_bytes_per_bin + cat_bytes_per_bin), 1);
      for (size_t begin = 0; begin < group.size();) {
        // as many features as the chunk memory budget allows, at least one
        size_t end = begin;
        size_t bins = 0;
        while (end < group.size() && (end == begin || bins + static_cast<size_t>(group[end].num_bin) <= max_chunk_bins)) {
          group[end].hist_bin_offset = bins;
          bins += static_cast<size_t>(group[end].num_bin);
          ++end;
        }
        const int num_features = static_cast<int>(end - begin);
        args.descs = Upload(&cuda_descs_, group.data() + begin, end - begin);
        int64_t* hists = Reserve(&cuda_hists_, bins * nodes * hist_width);
        args.hists = hists;
        args.candidate_gains = Reserve(&cuda_threshold_gains_, bins * nodes);
        args.candidate_states = Reserve(&cuda_threshold_states_, bins * nodes);
        if (is_categorical) {
          args.bin_order = Reserve(&cuda_bin_order_, bins);
          args.bin_totals = Reserve(&cuda_bin_totals_, hist_width * bins);
          args.cat_meta = Reserve(&cuda_cat_meta_, end - begin);
        } else {
          args.bin_order = nullptr;
          args.bin_totals = nullptr;
          args.cat_meta = nullptr;
        }
        args.best = Reserve(&cuda_best_, end - begin);
        SetCUDAMemory<int64_t>(hists, 0, bins * nodes * hist_width, __FILE__, __LINE__);
        HistogramKernel<<<dim3(num_features, tiles), kBlockSize>>>(
            input.num_used, input.used_indices, hessians_, gradients_, stride_, K, scales, node_ids, level.num_nodes,
            args.descs, hists);
        if (is_categorical) {
          PrepareCategoricalOrderKernel<<<num_features, kBlockSize>>>(args);
          FindBestSplitKernel<true><<<num_features, kBlockSize>>>(args);
        } else {
          FindBestSplitKernel<false><<<num_features, kBlockSize>>>(args);
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        std::vector<ObliviousVectorFeatureBest> feature_best(end - begin);
        CopyFromCUDADeviceToHost<ObliviousVectorFeatureBest>(feature_best.data(), args.best, feature_best.size(), __FILE__,
                                                             __LINE__);
        int winner = -1;
        for (int f = 0; f < num_features; ++f) {
          const ObliviousVectorFeatureBest& found = feature_best[static_cast<size_t>(f)];
          const ObliviousFeatureDesc& desc = group[begin + static_cast<size_t>(f)];
          if (found.candidate < 0) {
            continue;
          }
          ObliviousVectorSplit split;
          split.inner_feature = desc.inner_feature;
          split.real_feature = desc.real_feature;
          split.is_categorical = is_categorical;
          split.use_cat_l2 = is_categorical && found.one_hot == 0;
          split.default_left = !is_categorical && ObliviousNumericalScan::DefaultLeft(found.direction);
          split.threshold = static_cast<uint32_t>(found.candidate);
          split.gain = found.gain * col_sampler->feature_group_gain_weight(desc.inner_feature);
          if (split.IsBetterThan(best)) {
            best = split;
            best_desc = desc;
            winner = f;
          }
        }
        if (winner >= 0 && is_categorical) {
          // the categories of the winning side, from the feature's bin order
          const ObliviousVectorFeatureBest& found = feature_best[static_cast<size_t>(winner)];
          std::vector<int> order(static_cast<size_t>(found.num_categories));
          CopyFromCUDADeviceToHost<int>(order.data(), args.bin_order + best_desc.hist_bin_offset, order.size(), __FILE__,
                                        __LINE__);
          for (int c = found.one_hot != 0 ? found.candidate : 0; c <= found.candidate; ++c) {
            best.cat_bins.push_back(static_cast<uint32_t>(
                order[static_cast<size_t>(found.direction == 0 ? c : found.num_categories - 1 - c)]));
          }
        }
        begin = end;
      }
    };
    search_group(num_descs, false);
    search_group(cat_descs, true);
    if (best.inner_feature < 0) {
      break;
    }

    std::vector<uint32_t> bits;
    if (best.is_categorical) {
      bits = Common::ConstructBitset(best.cat_bins.data(), static_cast<int>(best.cat_bins.size()));
    }
    const uint32_t* device_bits = Upload(&cuda_split_bits_, bits.data(), bits.size());
    SplitRowsKernel<<<num_blocks, kBlockSize>>>(input.num_used, input.used_indices, best_desc, best.threshold,
                                                best.default_left, device_bits, static_cast<int>(bits.size()), node_ids);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    ObliviousVectorLevel children;
    children.Resize(level.num_nodes * 2, K);
    SumNodes(input, children.num_nodes, &children.sum_hess, &children.sum_grad, &children.count);
    const double split_l2 = lambda_l2 + (best.use_cat_l2 ? config->cat_l2 : 0.0);
    vector_leaf_cpu::SetObliviousNodeValues(regs, split_l2, lambda_l2, vector_leaf_cpu::ObliviousParentOutputs(level),
                                            &children);

    const vector_leaf_cpu::ObliviousSplitPayload payload(train_data, best);
    const int num_leaves = static_cast<int>(leaves.size());
    std::vector<int> next_leaves;
    for (int u = 0; u < level.num_nodes; ++u) {
      const size_t l = static_cast<size_t>(2 * u);
      const size_t r = l + 1;
      CUDATreeHostSplit split;
      split.leaf_index = leaves[static_cast<size_t>(u)];
      split.real_feature_index = best.real_feature;
      split.real_threshold = payload.threshold;
      split.missing_type = static_cast<int>(payload.missing_type);
      split.inner_feature_index = best.inner_feature;
      split.threshold_in_bin = best.threshold;
      split.gain = vector_leaf_cpu::ObliviousAppliedGain(regs, split_l2, level, children, u);
      split.default_left = best.default_left ? 1 : 0;
      split.left_sum_hessians = children.sum_hess[l];
      split.right_sum_hessians = children.sum_hess[r];
      split.left_count = children.count[l];
      split.right_count = children.count[r];
      split.left_value = children.out(2 * u)[0];
      split.right_value = children.out(2 * u + 1)[0];
      if (input.set_outputs) {
        split.vec_left_values.assign(children.out(2 * u), children.out(2 * u) + K);
        split.vec_right_values.assign(children.out(2 * u + 1), children.out(2 * u + 1) + K);
      }
      if (best.is_categorical) {
        split.num_cat_threshold = static_cast<int>(best.cat_bins.size());
        split.cat_bitset = payload.real_bits;
        split.cat_bitset_inner = payload.inner_bits;
      }
      tree_splits.push_back(std::move(split));
      next_leaves.push_back(leaves[static_cast<size_t>(u)]);
      next_leaves.push_back(num_leaves + u);
    }
    leaves.swap(next_leaves);
    level = std::move(children);
  }

  const int* node_to_leaf = Upload(&cuda_node_to_leaf_, leaves.data(), leaves.size());
  WriteLeavesKernel<<<num_blocks, kBlockSize>>>(input.num_used, input.used_indices, node_ids, node_to_leaf, row_to_leaf);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  tree->RebuildFromHostSplits(tree_splits, nullptr);
}

}  // namespace Falcata

#endif  // USE_CUDA
