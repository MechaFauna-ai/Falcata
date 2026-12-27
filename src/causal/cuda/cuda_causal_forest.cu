/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/causal_forest.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "../causal_split_math.hpp"
#include "../../boosting/predict_device_router.hpp"

namespace Falcata {

struct CUDADeviceCausalForest {
  int32_t device_id = 0;
  CUDAVector<int32_t> tree_node_offsets;
  CUDAVector<int32_t> node_feature;
  CUDAVector<int32_t> node_left;
  CUDAVector<int32_t> node_right;
  CUDAVector<float> node_threshold;
  CUDAVector<uint8_t> node_default_left;
  CUDAVector<double> node_leaf_tau;
  CUDAVector<double> node_leaf_mean_w;
  CUDAVector<double> node_leaf_mean_y;
  CUDAVector<double> node_leaf_mean_ww;
  CUDAVector<double> node_leaf_mean_wy;
  CUDAVector<double> node_leaf_weight;
};

void CUDADeviceCausalForestDeleter::operator()(CUDADeviceCausalForest* ptr) const noexcept {
  if (ptr == nullptr) return;
  int prev_dev = -1;
  bool switched = false;
  if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ptr->device_id) {
    if (cudaSetDevice(ptr->device_id) == cudaSuccess) {
      switched = true;
    }
  }
  delete ptr;
  if (switched && prev_dev >= 0) {
    (void)cudaSetDevice(prev_dev);
  }
}

namespace {

constexpr int kCFBlock = 256;
constexpr int64_t kMaxPairBlocksPerLaunch = 262144;
constexpr uint32_t kDomainHalfSample = 0x43464853u;
constexpr uint32_t kDomainSubsample = 0x43465353u;
constexpr uint32_t kDomainHonest = 0x4346484Eu;
constexpr uint32_t kDomainColSample = 0x43464353u;

struct ScopedCFDeviceGuard {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedCFDeviceGuard(int target_dev) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      prev_dev = cur;
    }
    if (cur != target_dev) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
      switched = true;
    }
    CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(target_dev);
  }
  ~ScopedCFDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

// Batched subsample + honest split kernel for B trees simultaneously.
// Grid: (blocks_n, B), Block: 256 threads.
__global__ void SubsampleAndHonestSplitBatchedKernel(
    int32_t nrow,
    const double* __restrict__ y,
    const double* __restrict__ treatment,
    const double* __restrict__ sw,
    const uint8_t* __restrict__ arm,
    uint32_t key_lo,
    uint32_t key_hi,
    int32_t tree_base,
    int32_t ci_group_size,
    bool use_half_sample,
    uint64_t sub_thresh,
    bool honest,
    uint64_t est_thresh,
    int32_t* __restrict__ out_struct_rows,  // [B * nrow]
    int32_t* __restrict__ out_est_rows,     // [B * nrow] when honest
    int32_t* __restrict__ out_counts,       // [B * 2]: [2*b] = n_struct, [2*b+1] = n_est
    CausalMath::BinStats* __restrict__ out_root_stats) {  // [B]
  __shared__ int32_t s_struct_cnt;
  __shared__ int32_t s_est_cnt;
  __shared__ int32_t s_struct_base;
  __shared__ int32_t s_est_base;
  __shared__ double s_s1[kCFBlock];
  __shared__ double s_sw[kCFBlock];
  __shared__ double s_sy[kCFBlock];
  __shared__ double s_sww[kCFBlock];
  __shared__ double s_swy[kCFBlock];
  __shared__ double s_st[kCFBlock];

  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tree_id = tree_base + b_idx;
  const uint32_t group_id = use_half_sample ? static_cast<uint32_t>(tree_id / ci_group_size) : 0u;

  if (threadIdx.x == 0) {
    s_struct_cnt = 0;
    s_est_cnt = 0;
  }
  __syncthreads();

  const int64_t r64 = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kCFBlock) +
                      static_cast<int64_t>(threadIdx.x);
  int role = 0;  // 0 = excluded, 1 = struct, 2 = est
  double wi = 0.0, W = 0.0, Y = 0.0, A = 0.0;
  int32_t r = 0;
  if (r64 < static_cast<int64_t>(nrow)) {
    r = static_cast<int32_t>(r64);
    wi = (sw != nullptr) ? sw[r] : 1.0;
    if (wi > 0.0) {
      bool keep = true;
      if (use_half_sample) {
        const uint32_t hh = CausalMath::CFPhiloxU32(key_lo, key_hi, group_id,
                                                    static_cast<uint32_t>(r), 0u, kDomainHalfSample);
        if ((hh & 1u) != 0u) keep = false;
      }
      if (keep && sub_thresh < (1ULL << 32)) {
        const uint32_t hs = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                                    static_cast<uint32_t>(r), 0u, kDomainSubsample);
        if (static_cast<uint64_t>(hs) >= sub_thresh) keep = false;
      }
      if (keep) {
        if (honest) {
          const uint32_t he = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                                      static_cast<uint32_t>(r), 0u, kDomainHonest);
          role = (static_cast<uint64_t>(he) < est_thresh) ? 2 : 1;
        } else {
          role = 1;
        }
      }
    }
  }

  int32_t local_slot = 0;
  if (role == 1) {
    local_slot = atomicAdd(&s_struct_cnt, 1);
    W = treatment[r];
    Y = y[r];
    A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
  } else if (role == 2) {
    local_slot = atomicAdd(&s_est_cnt, 1);
  }
  s_s1[threadIdx.x] = (role == 1) ? wi : 0.0;
  s_sw[threadIdx.x] = (role == 1) ? (wi * W) : 0.0;
  s_sy[threadIdx.x] = (role == 1) ? (wi * Y) : 0.0;
  s_sww[threadIdx.x] = (role == 1) ? (wi * W * W) : 0.0;
  s_swy[threadIdx.x] = (role == 1) ? (wi * W * Y) : 0.0;
  s_st[threadIdx.x] = (role == 1) ? (wi * A) : 0.0;
  __syncthreads();

  if (threadIdx.x == 0) {
    if (s_struct_cnt > 0) s_struct_base = atomicAdd(&out_counts[2 * b_idx], s_struct_cnt);
    if (s_est_cnt > 0) s_est_base = atomicAdd(&out_counts[2 * b_idx + 1], s_est_cnt);
  }
  __syncthreads();

  const size_t row_off = static_cast<size_t>(b_idx) * static_cast<size_t>(nrow);
  if (role == 1) {
    out_struct_rows[row_off + static_cast<size_t>(s_struct_base + local_slot)] = r;
  } else if (role == 2) {
    out_est_rows[row_off + static_cast<size_t>(s_est_base + local_slot)] = r;
  }

  for (int off = kCFBlock >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_s1[threadIdx.x] += s_s1[threadIdx.x + off];
      s_sw[threadIdx.x] += s_sw[threadIdx.x + off];
      s_sy[threadIdx.x] += s_sy[threadIdx.x + off];
      s_sww[threadIdx.x] += s_sww[threadIdx.x + off];
      s_swy[threadIdx.x] += s_swy[threadIdx.x + off];
      s_st[threadIdx.x] += s_st[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && s_s1[0] > 0.0) {
    atomicAdd(&out_root_stats[b_idx].s1, s_s1[0]);
    atomicAdd(&out_root_stats[b_idx].sw, s_sw[0]);
    atomicAdd(&out_root_stats[b_idx].sy, s_sy[0]);
    atomicAdd(&out_root_stats[b_idx].sww, s_sww[0]);
    atomicAdd(&out_root_stats[b_idx].swy, s_swy[0]);
    atomicAdd(&out_root_stats[b_idx].st, s_st[0]);
  }
}

struct DeviceSplitCandidate {
  double gain;
  int32_t feat;
  int32_t bin;
  uint8_t def_left;
  CausalMath::BinStats left_stats;
  CausalMath::BinStats right_stats;
};

// Fused Histogram Build + Exact 6-Lane Serial Prefix Scan + Parallel 256-Thread Split Scoring
// kernel across all active nodes in the B-tree batch. Uses a tiled 1-D grid over 64-bit candidate
// indices so wide feature matrices (mtry > 65535) never hit CUDA's 65535 Y-dimension grid limit.
__global__ void BuildHistAndScoreSplitKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const double* __restrict__ y,
    const double* __restrict__ treatment,
    const double* __restrict__ sw,
    const uint8_t* __restrict__ arm,
    const int32_t* __restrict__ feat_bin_counts,
    const int32_t* __restrict__ struct_rows,
    const int64_t* __restrict__ level_node_starts,
    const int64_t* __restrict__ level_node_ends,
    const CausalMath::BinStats* __restrict__ level_parent_stats,
    const int32_t* __restrict__ sampled_feats,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    int32_t criterion,
    bool has_binary_arm,
    double var_w_tol,
    double min_samples_leaf,
    double min_treatment_leaf,
    double alpha_imbalance,
    bool stabilize_splits,
    bool normalization_penalty,
    DeviceSplitCandidate* __restrict__ out_cands) {
  __shared__ double s_s1[256];
  __shared__ double s_sw[256];
  __shared__ double s_sy[256];
  __shared__ double s_sww[256];
  __shared__ double s_swy[256];
  __shared__ double s_st[256];
  __shared__ double s_best_gain[256];
  __shared__ int32_t s_best_bin[256];
  __shared__ uint8_t s_best_dl[256];

  const int64_t cand_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (cand_idx >= total_pairs) return;
  const int32_t node_slot = static_cast<int32_t>(cand_idx / static_cast<int64_t>(mtry));
  const int32_t f = sampled_feats[cand_idx];
  const int32_t n_bins = feat_bin_counts[f];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const CausalMath::ParentSplitInfo pinfo = CausalMath::PrepareParent(
      level_parent_stats[node_slot], criterion, has_binary_arm, var_w_tol,
      min_samples_leaf, min_treatment_leaf);

  if (!pinfo.splittable) {
    if (tid == 0) {
      out_cands[cand_idx].gain = -1.0;
      out_cands[cand_idx].feat = -1;
      out_cands[cand_idx].bin = -1;
      out_cands[cand_idx].def_left = 1u;
    }
    return;
  }

  s_s1[tid] = 0.0;
  s_sw[tid] = 0.0;
  s_sy[tid] = 0.0;
  s_sww[tid] = 0.0;
  s_swy[tid] = 0.0;
  s_st[tid] = 0.0;
  __syncthreads();

  const int64_t r_begin = level_node_starts[node_slot];
  const int64_t r_end = level_node_ends[node_slot];
  const uint8_t* col_bins = binned_cols + static_cast<size_t>(f) * static_cast<size_t>(nrow);

  for (int64_t idx = r_begin + static_cast<int64_t>(tid); idx < r_end; idx += kCFBlock) {
    const int32_t r = struct_rows[idx];
    const uint8_t b = col_bins[r];
    const double wi = (sw != nullptr) ? sw[r] : 1.0;
    const double W = treatment[r];
    const double Y = y[r];
    const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
    atomicAdd(&s_s1[b], wi);
    atomicAdd(&s_sw[b], wi * W);
    atomicAdd(&s_sy[b], wi * Y);
    atomicAdd(&s_sww[b], wi * W * W);
    atomicAdd(&s_swy[b], wi * W * Y);
    atomicAdd(&s_st[b], wi * A);
  }
  __syncthreads();

  // Save missing-bin stats and non-empty bin mask before scanning s_* in place.
  CausalMath::BinStats miss_st;
  miss_st.s1 = s_s1[kCausalMissingBin];
  miss_st.sw = s_sw[kCausalMissingBin];
  miss_st.sy = s_sy[kCausalMissingBin];
  miss_st.sww = s_sww[kCausalMissingBin];
  miss_st.swy = s_swy[kCausalMissingBin];
  miss_st.st = s_st[kCausalMissingBin];
  const int32_t n_splits = n_bins - 1;
  const bool finite_bin = (tid < n_splits);
  const bool bin_non_empty = finite_bin && (s_s1[tid] > 0.0);
  __syncthreads();

  // Exact left-to-right serial prefix sums across the 6 histograms in parallel (6 lanes of warp 0),
  // matching CPU serial bin-prefix accumulation order (preserving eligibility boundaries and empty-bin ties).
  if (tid < 6) {
    double* arr = (tid == 0) ? s_s1
                : (tid == 1) ? s_sw
                : (tid == 2) ? s_sy
                : (tid == 3) ? s_sww
                : (tid == 4) ? s_swy
                             : s_st;
    double acc = 0.0;
    for (int32_t b = 0; b < n_splits; ++b) {
      acc += arr[b];
      arr[b] = acc;
    }
  }
  __syncthreads();

  double my_gain = -1.0;
  int32_t my_bin = -1;
  uint8_t my_dl = 1u;

  if (finite_bin && (tid == 0 || bin_non_empty)) {
    CausalMath::BinStats prefix;
    prefix.s1 = s_s1[tid];
    prefix.sw = s_sw[tid];
    prefix.sy = s_sy[tid];
    prefix.sww = s_sww[tid];
    prefix.swy = s_swy[tid];
    prefix.st = s_st[tid];

    const double g0 = CausalMath::ScoreSplit(
        pinfo, prefix, criterion, has_binary_arm, var_w_tol,
        min_samples_leaf, min_treatment_leaf, alpha_imbalance,
        stabilize_splits, normalization_penalty);
    if (g0 > my_gain) {
      my_gain = g0;
      my_bin = tid;
      my_dl = 0u;
    }
    if (miss_st.s1 > 0.0) {
      CausalMath::BinStats l_miss = prefix;
      l_miss.Add(miss_st);
      const double g1 = CausalMath::ScoreSplit(
          pinfo, l_miss, criterion, has_binary_arm, var_w_tol,
          min_samples_leaf, min_treatment_leaf, alpha_imbalance,
          stabilize_splits, normalization_penalty);
      if (g1 > my_gain) {
        my_gain = g1;
        my_bin = tid;
        my_dl = 1u;
      }
    }
  } else if (tid == n_bins - 1 && miss_st.s1 > 0.0) {
    // Missing-vs-present split (all finite bins left, NaN right).
    const CausalMath::BinStats finite_all = pinfo.total.Sub(miss_st);
    const double gm = CausalMath::ScoreSplit(
        pinfo, finite_all, criterion, has_binary_arm, var_w_tol,
        min_samples_leaf, min_treatment_leaf, alpha_imbalance,
        stabilize_splits, normalization_penalty);
    if (gm > my_gain) {
      my_gain = gm;
      my_bin = n_bins - 1;
      my_dl = 0u;
    }
  }

  s_best_gain[tid] = my_gain;
  s_best_bin[tid] = my_bin;
  s_best_dl[tid] = my_dl;
  __syncthreads();

  // Exact tie-breaking tree reduction: higher gain wins; on tie, smaller bin wins (matching serial loop).
  for (int off = kCFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double og = s_best_gain[tid + off];
      const int32_t ob = s_best_bin[tid + off];
      const uint8_t odl = s_best_dl[tid + off];
      const double cg = s_best_gain[tid];
      const int32_t cb = s_best_bin[tid];
      const uint8_t cdl = s_best_dl[tid];
      if (og > cg || (og == cg && ob >= 0 && (cb < 0 || ob < cb || (ob == cb && odl < cdl)))) {
        s_best_gain[tid] = og;
        s_best_bin[tid] = ob;
        s_best_dl[tid] = odl;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const double best_gain = s_best_gain[0];
    const int32_t best_bin = s_best_bin[0];
    const uint8_t best_def_left = s_best_dl[0];
    CausalMath::BinStats best_left;
    CausalMath::BinStats best_right;
    if (best_gain > 0.0 && best_bin >= 0) {
      if (best_bin == n_bins - 1) {
        best_left = pinfo.total.Sub(miss_st);
        best_right = miss_st;
      } else {
        best_left.s1 = s_s1[best_bin];
        best_left.sw = s_sw[best_bin];
        best_left.sy = s_sy[best_bin];
        best_left.sww = s_sww[best_bin];
        best_left.swy = s_swy[best_bin];
        best_left.st = s_st[best_bin];
        if (best_def_left != 0u && miss_st.s1 > 0.0) {
          best_left.Add(miss_st);
        }
        best_right = pinfo.total.Sub(best_left);
      }
    }

    DeviceSplitCandidate out;
    out.gain = best_gain;
    out.feat = (best_gain > 0.0) ? f : -1;
    out.bin = best_bin;
    out.def_left = best_def_left;
    out.left_stats = best_left;
    out.right_stats = best_right;
    out_cands[cand_idx] = out;
  }
}

__global__ void SelectBestFeaturePerNodeKernel(
    const DeviceSplitCandidate* __restrict__ cands,
    int32_t num_nodes,
    int32_t mtry,
    DeviceSplitCandidate* __restrict__ out_best) {
  const int64_t ns64 = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                       static_cast<int64_t>(threadIdx.x);
  if (ns64 >= static_cast<int64_t>(num_nodes)) return;
  const int32_t node_slot = static_cast<int32_t>(ns64);
  DeviceSplitCandidate best;
  best.gain = -1.0;
  best.feat = -1;
  best.bin = -1;
  best.def_left = 1u;
  const int64_t base = ns64 * static_cast<int64_t>(mtry);
  for (int32_t fi = 0; fi < mtry; ++fi) {
    const DeviceSplitCandidate& c = cands[base + static_cast<int64_t>(fi)];
    if (c.feat >= 0 &&
        (c.gain > best.gain || (c.gain == best.gain && c.feat < best.feat))) {
      best = c;
    }
  }
  out_best[node_slot] = best;
}

__global__ void PartitionNodeRowsKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const int32_t* __restrict__ struct_rows_in,
    int32_t* __restrict__ struct_rows_out,
    const int64_t* __restrict__ split_starts,
    const int64_t* __restrict__ split_ends,
    const int32_t* __restrict__ split_feats,
    const int32_t* __restrict__ split_bins,
    const uint8_t* __restrict__ split_def_lefts,
    int64_t* __restrict__ out_split_mids) {
  __shared__ int64_t s_left_off;
  __shared__ int64_t s_right_off;
  __shared__ int32_t s_tile_l;
  __shared__ int32_t s_tile_r;
  __shared__ int64_t s_base_l;
  __shared__ int64_t s_base_r;

  const int32_t s_idx = static_cast<int32_t>(blockIdx.x);
  const int64_t r_begin = split_starts[s_idx];
  const int64_t r_end = split_ends[s_idx];
  const int32_t feat = split_feats[s_idx];
  const int32_t sbin = split_bins[s_idx];
  const uint8_t def_l = split_def_lefts[s_idx];
  const uint8_t* col_bins = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);

  if (threadIdx.x == 0) {
    s_left_off = 0;
    s_right_off = 0;
  }
  __syncthreads();

  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  for (int64_t base = r_begin; base < r_end; base += kCFBlock) {
    if (threadIdx.x == 0) {
      s_tile_l = 0;
      s_tile_r = 0;
    }
    __syncthreads();

    const int64_t idx = base + static_cast<int64_t>(threadIdx.x);
    const bool valid = (idx < r_end);
    int32_t row = -1;
    bool go_left = false;
    if (valid) {
      row = struct_rows_in[idx];
      const uint8_t b = col_bins[row];
      go_left = (b == kCausalMissingBin) ? (def_l != 0u) : (static_cast<int32_t>(b) <= sbin);
    }
    // Warp-aggregated ballot reduces SMEM atomics by 16x vs per-thread atomicAdd.
    const uint32_t l_mask = __ballot_sync(0xFFFFFFFFu, valid && go_left);
    const uint32_t r_mask = __ballot_sync(0xFFFFFFFFu, valid && !go_left);
    int32_t warp_base_l = 0;
    int32_t warp_base_r = 0;
    if (lane == 0) {
      const int32_t nl = __popc(l_mask);
      const int32_t nr = __popc(r_mask);
      if (nl > 0) warp_base_l = atomicAdd(&s_tile_l, nl);
      if (nr > 0) warp_base_r = atomicAdd(&s_tile_r, nr);
    }
    warp_base_l = __shfl_sync(0xFFFFFFFFu, warp_base_l, 0);
    warp_base_r = __shfl_sync(0xFFFFFFFFu, warp_base_r, 0);
    const int32_t slot = go_left
                             ? (warp_base_l + __popc(l_mask & lane_mask))
                             : (warp_base_r + __popc(r_mask & lane_mask));
    __syncthreads();

    if (threadIdx.x == 0) {
      s_base_l = s_left_off;
      s_base_r = s_right_off;
      s_left_off += static_cast<int64_t>(s_tile_l);
      s_right_off += static_cast<int64_t>(s_tile_r);
    }
    __syncthreads();

    if (valid) {
      if (go_left) {
        struct_rows_out[r_begin + s_base_l + static_cast<int64_t>(slot)] = row;
      } else {
        struct_rows_out[r_end - 1 - (s_base_r + static_cast<int64_t>(slot))] = row;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    out_split_mids[s_idx] = r_begin + s_left_off;
  }
}

// Batched honest leaf accumulation across all B trees simultaneously.
// Grid: (max_blocks_est, B), Block: 256 threads.
__global__ void AccumulateHonestLeavesBatchedKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const double* __restrict__ y,
    const double* __restrict__ treatment,
    const double* __restrict__ sw,
    const uint8_t* __restrict__ arm,
    const int32_t* __restrict__ est_rows,
    const int32_t* __restrict__ counts,              // [2*b + 1] = n_est
    const int32_t* __restrict__ batch_node_offsets,  // [B + 1]
    const int32_t* __restrict__ node_feature,
    const int32_t* __restrict__ node_left,
    const int32_t* __restrict__ node_right,
    const int32_t* __restrict__ node_split_bin,
    const uint8_t* __restrict__ node_default_left,
    CausalMath::BinStats* __restrict__ out_leaf_stats) {
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t n_est = counts[2 * b_idx + 1];
  const int64_t i64 = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kCFBlock) +
                      static_cast<int64_t>(threadIdx.x);
  if (i64 >= static_cast<int64_t>(n_est)) return;

  const int32_t r = est_rows[static_cast<size_t>(b_idx) * static_cast<size_t>(nrow) + static_cast<size_t>(i64)];
  const int32_t off = batch_node_offsets[b_idx];
  int32_t u = 0;
  while (true) {
    const int32_t f = node_feature[off + u];
    if (f < 0) break;
    const uint8_t bin = binned_cols[static_cast<size_t>(f) * static_cast<size_t>(nrow) + static_cast<size_t>(r)];
    const bool go_left = (bin == kCausalMissingBin)
                             ? (node_default_left[off + u] != 0u)
                             : (static_cast<int32_t>(bin) <= node_split_bin[off + u]);
    u = go_left ? node_left[off + u] : node_right[off + u];
  }
  const double wi = (sw != nullptr) ? sw[r] : 1.0;
  const double W = treatment[r];
  const double Y = y[r];
  const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
  CausalMath::BinStats* dst = &out_leaf_stats[off + u];
  atomicAdd(&dst->s1, wi);
  atomicAdd(&dst->sw, wi * W);
  atomicAdd(&dst->sy, wi * Y);
  atomicAdd(&dst->sww, wi * W * W);
  atomicAdd(&dst->swy, wi * W * Y);
  atomicAdd(&dst->st, wi * A);
}

// GPU prediction kernel: exact O(T*D) GRF forest-weighted CATE (or tree-mean) + exact single-pass
// GRF influence-function Bayes-debiased BLB standard error.
__global__ void PredictCausalForestKernel(
    const float* __restrict__ X,
    int64_t nrow,
    int32_t ncol,
    int32_t num_trees,
    int32_t ci_group_size,
    int32_t aggregation_mode,
    double var_w_tol,
    const int32_t* __restrict__ tree_node_offsets,
    const int32_t* __restrict__ node_feature,
    const int32_t* __restrict__ node_left,
    const int32_t* __restrict__ node_right,
    const float* __restrict__ node_threshold,
    const uint8_t* __restrict__ node_default_left,
    const double* __restrict__ node_leaf_tau,
    const double* __restrict__ node_leaf_mean_w,
    const double* __restrict__ node_leaf_mean_y,
    const double* __restrict__ node_leaf_mean_ww,
    const double* __restrict__ node_leaf_mean_wy,
    const double* __restrict__ node_leaf_weight,
    double* __restrict__ out_cate,
    double* __restrict__ out_std) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;

  const float* row = X + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  const bool want_std = (out_std != nullptr);
  const bool use_blb =
      (want_std && ci_group_size >= 2 &&
       static_cast<int64_t>(num_trees) >= 2LL * static_cast<int64_t>(ci_group_size));
  const int32_t G = use_blb ? (num_trees / ci_group_size) : 0;
  const double inv_k = (ci_group_size > 0) ? (1.0 / static_cast<double>(ci_group_size)) : 0.0;
  const double inv_km1 = (ci_group_size > 1) ? (1.0 / static_cast<double>(ci_group_size - 1)) : 0.0;

  double sum_tau = 0.0;
  double sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
  int32_t valid_trees = 0;

  bool has_ref = false;
  double v_ref[4] = {0.0, 0.0, 0.0, 0.0};
  double tau_ref = 0.0;

  int32_t valid_groups = 0;
  double sum_gu[4] = {0.0, 0.0, 0.0, 0.0};
  CausalMath::Sym4x4 sum_guu;
  CausalMath::Sym4x4 sum_W;
  sum_guu.Reset();
  sum_W.Reset();

  double g_u[4] = {0.0, 0.0, 0.0, 0.0};
  CausalMath::Sym4x4 g_uu;
  g_uu.Reset();

  double sum_gtau = 0.0, sum_gtau2 = 0.0, sum_wtau = 0.0;
  double g_tau_s = 0.0, g_tau2_s = 0.0;
  int32_t g_cnt = 0;

  for (int32_t t = 0; t < num_trees; ++t) {
    const int32_t off = tree_node_offsets[t];
    int32_t u = 0;
    while (true) {
      const int32_t f = node_feature[off + u];
      if (f < 0) break;
      const float xv = row[f];
      const bool go_left = isnan(xv)
                               ? (node_default_left[off + u] != 0u)
                               : (xv <= node_threshold[off + u]);
      u = go_left ? node_left[off + u] : node_right[off + u];
    }
    const int32_t idx = off + u;
    const double tau = node_leaf_tau[idx];
    const double mw = node_leaf_mean_w[idx];
    const double my = node_leaf_mean_y[idx];
    const double mww = node_leaf_mean_ww[idx];
    const double mwy = node_leaf_mean_wy[idx];
    const double wt = node_leaf_weight[idx];

    if (wt > CausalMath::kEps) {
      sum_tau += tau;
      sum_mw += mw;
      sum_my += my;
      sum_mww += mww;
      sum_mwy += mwy;
      ++valid_trees;

      if (use_blb && t < G * ci_group_size) {
        if (!has_ref) {
          v_ref[0] = mw;
          v_ref[1] = my;
          v_ref[2] = mww;
          v_ref[3] = mwy;
          tau_ref = tau;
          has_ref = true;
        }
        if (aggregation_mode == kCausalAggGRF) {
          const double du[4] = {mw - v_ref[0], my - v_ref[1], mww - v_ref[2], mwy - v_ref[3]};
          for (int j = 0; j < 4; ++j) g_u[j] += du[j];
          g_uu.AddOuter(du, 1.0);
        } else {
          const double dt = tau - tau_ref;
          g_tau_s += dt;
          g_tau2_s += dt * dt;
        }
        ++g_cnt;
      }
    }

    if (use_blb && t < G * ci_group_size && ((t + 1) % ci_group_size == 0)) {
      if (g_cnt == ci_group_size) {
        if (aggregation_mode == kCausalAggGRF) {
          const double g_mean[4] = {g_u[0] * inv_k, g_u[1] * inv_k, g_u[2] * inv_k, g_u[3] * inv_k};
          sum_W.AddScaled(g_uu, inv_km1);
          sum_W.AddOuter(g_mean, -static_cast<double>(ci_group_size) * inv_km1);
          for (int j = 0; j < 4; ++j) sum_gu[j] += g_mean[j];
          sum_guu.AddOuter(g_mean, 1.0);
        } else {
          const double g_m = g_tau_s * inv_k;
          const double w_num = g_tau2_s - static_cast<double>(ci_group_size) * g_m * g_m;
          sum_wtau += (w_num > 0.0 ? w_num : 0.0) * inv_km1;
          sum_gtau += g_m;
          sum_gtau2 += g_m * g_m;
        }
        ++valid_groups;
      }
      g_u[0] = g_u[1] = g_u[2] = g_u[3] = 0.0;
      g_uu.Reset();
      g_tau_s = g_tau2_s = 0.0;
      g_cnt = 0;
    }
  }

  double pred = CausalMath::CFNaN();
  double se = CausalMath::CFNaN();
  if (valid_trees > 0) {
    const double inv_t = 1.0 / static_cast<double>(valid_trees);
    if (aggregation_mode == kCausalAggGRF) {
      const double avg_w = sum_mw * inv_t;
      const double avg_y = sum_my * inv_t;
      const double var_w = sum_mww * inv_t - avg_w * avg_w;
      if (var_w > var_w_tol) {
        pred = (sum_mwy * inv_t - avg_w * avg_y) / var_w;
        if (want_std && use_blb && valid_groups >= 2) {
          const double inv_g = 1.0 / static_cast<double>(valid_groups);
          const double inv_gm1 = 1.0 / static_cast<double>(valid_groups - 1);
          const double mean_gu[4] = {sum_gu[0] * inv_g, sum_gu[1] * inv_g,
                                     sum_gu[2] * inv_g, sum_gu[3] * inv_g};
          CausalMath::Sym4x4 B;
          B.Reset();
          B.AddScaled(sum_guu, inv_gm1);
          B.AddOuter(mean_gu, -static_cast<double>(valid_groups) * inv_gm1);

          const double inv_vw = 1.0 / var_w;
          const double a[4] = {(2.0 * pred * avg_w - avg_y) * inv_vw,
                               -avg_w * inv_vw,
                               -pred * inv_vw,
                               inv_vw};
          const double v_total = B.QuadForm(a);
          const double v_within = sum_W.QuadForm(a) * inv_g;
          const double var_est = CausalMath::BayesDebiasVariance(
              v_total, v_within * inv_k, valid_groups, ci_group_size);
          se = sqrt(var_est);
        }
      }
    } else {
      pred = sum_tau * inv_t;
      if (want_std && use_blb && valid_groups >= 2) {
        const double inv_g = 1.0 / static_cast<double>(valid_groups);
        const double mean_g = sum_gtau * inv_g;
        const double b_num = sum_gtau2 - static_cast<double>(valid_groups) * mean_g * mean_g;
        const double v_total = (b_num > 0.0 ? b_num : 0.0) / static_cast<double>(valid_groups - 1);
        const double v_within = sum_wtau * inv_g;
        const double var_est = CausalMath::BayesDebiasVariance(
            v_total, v_within * inv_k, valid_groups, ci_group_size);
        se = sqrt(var_est);
      }
    }
  }
  out_cate[r] = pred;
  if (want_std) {
    out_std[r] = se;
  }
}

// GPU kernel to accumulate per-tree joint ATE influence sums across evaluation rows.
__global__ void AccumulateATEInfluenceKernel(
    const float* __restrict__ X,
    int64_t nrow,
    int32_t ncol,
    int32_t num_trees,
    int32_t aggregation_mode,
    double var_w_tol,
    const int32_t* __restrict__ tree_node_offsets,
    const int32_t* __restrict__ node_feature,
    const int32_t* __restrict__ node_left,
    const int32_t* __restrict__ node_right,
    const float* __restrict__ node_threshold,
    const uint8_t* __restrict__ node_default_left,
    const double* __restrict__ node_leaf_tau,
    const double* __restrict__ node_leaf_mean_w,
    const double* __restrict__ node_leaf_mean_y,
    const double* __restrict__ node_leaf_mean_ww,
    const double* __restrict__ node_leaf_mean_wy,
    const double* __restrict__ node_leaf_weight,
    double* __restrict__ out_cate_sum,
    atomic_add_long_t* __restrict__ out_valid_rows,
    double* __restrict__ out_tree_psi_sum,
    atomic_add_long_t* __restrict__ out_tree_valid_rows) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;

  const float* row = X + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
  int32_t valid_trees = 0;

  for (int32_t t = 0; t < num_trees; ++t) {
    const int32_t off = tree_node_offsets[t];
    int32_t u = 0;
    while (true) {
      const int32_t f = node_feature[off + u];
      if (f < 0) break;
      const float xv = row[f];
      const bool go_left = isnan(xv)
                               ? (node_default_left[off + u] != 0u)
                               : (xv <= node_threshold[off + u]);
      u = go_left ? node_left[off + u] : node_right[off + u];
    }
    const int32_t idx = off + u;
    if (node_leaf_weight[idx] > CausalMath::kEps) {
      sum_tau += node_leaf_tau[idx];
      sum_mw += node_leaf_mean_w[idx];
      sum_my += node_leaf_mean_y[idx];
      sum_mww += node_leaf_mean_ww[idx];
      sum_mwy += node_leaf_mean_wy[idx];
      ++valid_trees;
    }
  }
  if (valid_trees == 0) return;

  const double inv_vt = 1.0 / static_cast<double>(valid_trees);
  double pred = 0.0, avg_w = 0.0, avg_y = 0.0, var_w = 0.0;
  if (aggregation_mode == kCausalAggGRF) {
    avg_w = sum_mw * inv_vt;
    avg_y = sum_my * inv_vt;
    var_w = sum_mww * inv_vt - avg_w * avg_w;
    if (!(var_w > var_w_tol)) return;
    pred = (sum_mwy * inv_vt - avg_w * avg_y) / var_w;
  } else {
    pred = sum_tau * inv_vt;
  }

  atomicAdd(out_cate_sum, pred);
  atomicAdd(out_valid_rows, 1ULL);

  const double scale_t = static_cast<double>(num_trees) * inv_vt;
  for (int32_t t = 0; t < num_trees; ++t) {
    const int32_t off = tree_node_offsets[t];
    int32_t u = 0;
    while (true) {
      const int32_t f = node_feature[off + u];
      if (f < 0) break;
      const float xv = row[f];
      const bool go_left = isnan(xv)
                               ? (node_default_left[off + u] != 0u)
                               : (xv <= node_threshold[off + u]);
      u = go_left ? node_left[off + u] : node_right[off + u];
    }
    const int32_t idx = off + u;
    if (!(node_leaf_weight[idx] > CausalMath::kEps)) continue;
    double psi = 0.0;
    if (aggregation_mode == kCausalAggGRF) {
      const double mw = node_leaf_mean_w[idx];
      const double my = node_leaf_mean_y[idx];
      const double mww = node_leaf_mean_ww[idx];
      const double mwy = node_leaf_mean_wy[idx];
      const double num = (mwy - mw * avg_y - avg_w * my + avg_w * avg_y) -
                         pred * (mww - 2.0 * avg_w * mw + avg_w * avg_w);
      psi = scale_t * (num / var_w);
    } else {
      psi = scale_t * (node_leaf_tau[idx] - pred);
    }
    atomicAdd(&out_tree_psi_sum[t], psi);
    atomicAdd(&out_tree_valid_rows[t], 1ULL);
  }
}

void UploadModelToDeviceLocked(const CausalForestModel& model) {
  if (model.device_forest != nullptr) return;
  auto df = std::unique_ptr<CUDADeviceCausalForest, CUDADeviceCausalForestDeleter>(new CUDADeviceCausalForest());
  df->device_id = model.device_id;
  df->tree_node_offsets.InitFromHostVector(model.tree_node_offsets);
  df->node_feature.InitFromHostVector(model.node_feature);
  df->node_left.InitFromHostVector(model.node_left);
  df->node_right.InitFromHostVector(model.node_right);
  df->node_threshold.InitFromHostVector(model.node_threshold);
  df->node_default_left.InitFromHostVector(model.node_default_left);
  df->node_leaf_tau.InitFromHostVector(model.node_leaf_tau);
  df->node_leaf_mean_w.InitFromHostVector(model.node_leaf_mean_w);
  df->node_leaf_mean_y.InitFromHostVector(model.node_leaf_mean_y);
  df->node_leaf_mean_ww.InitFromHostVector(model.node_leaf_mean_ww);
  df->node_leaf_mean_wy.InitFromHostVector(model.node_leaf_mean_wy);
  df->node_leaf_weight.InitFromHostVector(model.node_leaf_weight);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
  model.device_forest = std::move(df);
}

struct BatchTreeState {
  std::vector<int32_t> feat;
  std::vector<int32_t> left;
  std::vector<int32_t> right;
  std::vector<int32_t> parent;
  std::vector<int32_t> sbin;
  std::vector<float> thr;
  std::vector<uint8_t> def_l;
  std::vector<CausalMath::BinStats> struct_stats;
  std::vector<int64_t> node_start;
  std::vector<int64_t> node_end;
  std::vector<int32_t> active_nodes;
  std::vector<int32_t> feat_pool;
  uint32_t col_step = 0u;
  int32_t num_leaves = 1;
  int32_t n_est = 0;
  CausalMath::BinStats root_stats;
};

}  // namespace

void FitCausalForestCUDA(const CausalBinnedData& binned,
                         const double* y_centered,
                         const double* w_centered,
                         const double* sample_weight,
                         const uint8_t* treatment_arm,
                         const CausalForestConfig& cfg,
                         bool is_binary_raw,
                         bool has_binary_arm,
                         double var_w_tol,
                         CausalForestModel* model) {
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t dev = (cfg.gpu_device_id >= 0) ? cfg.gpu_device_id : 0;
  ScopedCFDeviceGuard dev_guard(dev);

  // Upload column-major binned matrix and target/treatment/weight/arm vectors ONCE.
  CUDAVector<uint8_t> d_binned_cols;
  d_binned_cols.InitFromHostVector(binned.binned_cols);
  CUDAVector<int32_t> d_feat_bin_counts;
  d_feat_bin_counts.InitFromHostVector(binned.feat_bin_counts);
  CUDAVector<double> d_y(static_cast<size_t>(nrow));
  CopyFromHostToCUDADevice<double>(d_y.RawData(), y_centered, static_cast<size_t>(nrow), __FILE__, __LINE__);
  CUDAVector<double> d_treat(static_cast<size_t>(nrow));
  CopyFromHostToCUDADevice<double>(d_treat.RawData(), w_centered, static_cast<size_t>(nrow), __FILE__, __LINE__);
  CUDAVector<double> d_sw;
  if (sample_weight != nullptr) {
    d_sw.Resize(static_cast<size_t>(nrow));
    CopyFromHostToCUDADevice<double>(d_sw.RawData(), sample_weight, static_cast<size_t>(nrow), __FILE__, __LINE__);
  }
  CUDAVector<uint8_t> d_arm;
  if (treatment_arm != nullptr) {
    d_arm.Resize(static_cast<size_t>(nrow));
    CopyFromHostToCUDADevice<uint8_t>(d_arm.RawData(), treatment_arm, static_cast<size_t>(nrow), __FILE__, __LINE__);
  }

  // Lockstep multi-tree batch size B: account for ALL allocated per-tree buffers and scale
  // multi-tree batches with free VRAM (target min(1 GiB, free_vram / 4), capped at free_vram / 2
  // for multi-tree batches, minimum 1 tree, <= 128 trees).
  const int32_t mtry = std::max<int32_t>(
      1, std::min<int32_t>(ncol, static_cast<int32_t>(std::lround(cfg.colsample_fraction * ncol))));
  const int64_t max_leaves_reachable = std::max<int64_t>(
      1LL, std::min<int64_t>(static_cast<int64_t>(cfg.max_leaves), static_cast<int64_t>(nrow)));
  const int64_t depth_cap_i64 =
      (cfg.max_depth >= 30) ? max_leaves_reachable
                            : (1LL << std::max<int32_t>(0, cfg.max_depth - 1));
  const int32_t max_active_per_tree = static_cast<int32_t>(
      std::max<int64_t>(1LL, std::min<int64_t>(max_leaves_reachable, depth_cap_i64)));
  const int64_t max_nodes_per_tree_i64 = 2LL * max_leaves_reachable + 1LL;
  const size_t bytes_per_tree_rows =
      static_cast<size_t>(nrow) * sizeof(int32_t) * (cfg.honest != 0 ? 3u : 2u);
  const size_t bytes_per_tree_cands =
      static_cast<size_t>(max_active_per_tree) * static_cast<size_t>(mtry) *
      (sizeof(DeviceSplitCandidate) + sizeof(int32_t));
  const size_t bytes_per_tree_level =
      static_cast<size_t>(max_active_per_tree) *
      (5u * sizeof(int64_t) + 2u * sizeof(int32_t) + sizeof(uint8_t) +
       sizeof(CausalMath::BinStats) + sizeof(DeviceSplitCandidate));
  const size_t bytes_per_tree_nodes =
      (cfg.honest != 0)
          ? (static_cast<size_t>(max_nodes_per_tree_i64) *
             (4u * sizeof(int32_t) + sizeof(uint8_t) + sizeof(CausalMath::BinStats)))
          : 0u;
  const size_t bytes_per_tree_misc =
      3u * sizeof(int32_t) + sizeof(CausalMath::BinStats);
  const size_t bytes_per_tree = std::max<size_t>(
      1u, bytes_per_tree_rows + bytes_per_tree_cands + bytes_per_tree_level +
              bytes_per_tree_nodes + bytes_per_tree_misc);
  size_t free_vram = 0, total_vram = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_vram, &total_vram));
  const size_t safe_vram_cap = free_vram / 2;
  const size_t target_budget = std::min<size_t>(size_t(1) << 30, free_vram / 4);
  const size_t batch_mem_budget = std::min<size_t>(
      safe_vram_cap, std::max<size_t>(target_budget, std::min<size_t>(size_t(192) << 20, safe_vram_cap)));
  const int32_t max_batch_by_mem =
      std::max<int32_t>(1, static_cast<int32_t>(batch_mem_budget / bytes_per_tree));
  const int32_t B_cap = std::min<int32_t>(cfg.num_trees, std::min<int32_t>(128, max_batch_by_mem));
  const size_t max_level_nodes_total =
      static_cast<size_t>(B_cap) * static_cast<size_t>(max_active_per_tree);

  CUDAVector<int32_t> d_struct_a(static_cast<size_t>(B_cap) * static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_struct_b(static_cast<size_t>(B_cap) * static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_est_rows(cfg.honest != 0 ? (static_cast<size_t>(B_cap) * static_cast<size_t>(nrow)) : 1u);
  CUDAVector<int32_t> d_counts(static_cast<size_t>(B_cap) * 2u);
  CUDAVector<CausalMath::BinStats> d_root_stats(static_cast<size_t>(B_cap));

  CUDAVector<int64_t> d_level_starts(max_level_nodes_total);
  CUDAVector<int64_t> d_level_ends(max_level_nodes_total);
  CUDAVector<CausalMath::BinStats> d_level_pstats(max_level_nodes_total);
  CUDAVector<int32_t> d_sampled_feats(max_level_nodes_total * static_cast<size_t>(mtry));
  CUDAVector<DeviceSplitCandidate> d_cands(max_level_nodes_total * static_cast<size_t>(mtry));
  CUDAVector<DeviceSplitCandidate> d_best(max_level_nodes_total);

  CUDAVector<int64_t> d_split_starts(max_level_nodes_total);
  CUDAVector<int64_t> d_split_ends(max_level_nodes_total);
  CUDAVector<int32_t> d_split_feats(max_level_nodes_total);
  CUDAVector<int32_t> d_split_bins(max_level_nodes_total);
  CUDAVector<uint8_t> d_split_def_lefts(max_level_nodes_total);
  CUDAVector<int64_t> d_split_mids(max_level_nodes_total);

  const size_t max_batch_nodes =
      (cfg.honest != 0)
          ? (static_cast<size_t>(B_cap) * static_cast<size_t>(max_nodes_per_tree_i64))
          : 1u;
  CUDAVector<int32_t> d_batch_node_offsets((cfg.honest != 0) ? (static_cast<size_t>(B_cap) + 1u) : 1u);
  CUDAVector<int32_t> d_batch_feat(max_batch_nodes);
  CUDAVector<int32_t> d_batch_left(max_batch_nodes);
  CUDAVector<int32_t> d_batch_right(max_batch_nodes);
  CUDAVector<int32_t> d_batch_sbin(max_batch_nodes);
  CUDAVector<uint8_t> d_batch_def_l(max_batch_nodes);
  CUDAVector<CausalMath::BinStats> d_batch_est_stats(max_batch_nodes);

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const bool use_half_sample =
      (cfg.ci_group_size >= 2 && static_cast<int64_t>(cfg.num_trees) >= 2LL * static_cast<int64_t>(cfg.ci_group_size));
  const double eff_sub_prob = use_half_sample
                                  ? std::min(1.0, 2.0 * cfg.subsample_fraction)
                                  : cfg.subsample_fraction;
  const uint64_t sub_thresh = (eff_sub_prob >= 1.0)
                                  ? (1ULL << 32)
                                  : static_cast<uint64_t>(eff_sub_prob * 4294967296.0);
  const uint64_t est_thresh = static_cast<uint64_t>(cfg.honest_fraction * 4294967296.0);

  model->tree_node_offsets.clear();
  model->tree_node_offsets.reserve(static_cast<size_t>(cfg.num_trees) + 1u);
  model->node_feature.clear();
  model->node_left.clear();
  model->node_right.clear();
  model->node_threshold.clear();
  model->node_default_left.clear();
  model->node_leaf_tau.clear();
  model->node_leaf_mean_w.clear();
  model->node_leaf_mean_y.clear();
  model->node_leaf_mean_ww.clear();
  model->node_leaf_mean_wy.clear();
  model->node_leaf_weight.clear();
  model->feature_importances.assign(static_cast<size_t>(ncol), 0.0);

  std::vector<int32_t> h_counts(static_cast<size_t>(B_cap) * 2u);
  std::vector<CausalMath::BinStats> h_root_stats(static_cast<size_t>(B_cap));
  std::vector<int64_t> h_level_starts, h_level_ends;
  std::vector<CausalMath::BinStats> h_level_pstats;
  std::vector<int32_t> h_sampled_feats;
  std::vector<DeviceSplitCandidate> h_best;
  std::vector<int64_t> h_split_starts, h_split_ends, h_split_mids;
  std::vector<int32_t> h_split_feats, h_split_bins;
  std::vector<uint8_t> h_split_def_lefts;

  const int blocks_n = CUDABlockCount(static_cast<int64_t>(nrow), kCFBlock);

  for (int64_t t_beg64 = 0; t_beg64 < static_cast<int64_t>(cfg.num_trees); t_beg64 += B_cap) {
    const int32_t t_beg = static_cast<int32_t>(t_beg64);
    const int32_t B = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(B_cap), static_cast<int64_t>(cfg.num_trees) - t_beg64));

    // 1. Batched subsample + honest split for all B trees in one kernel launch.
    CUDASUCCESS_OR_FATAL(cudaMemset(d_counts.RawData(), 0, static_cast<size_t>(B) * 2u * sizeof(int32_t)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_root_stats.RawData(), 0, static_cast<size_t>(B) * sizeof(CausalMath::BinStats)));
    dim3 sub_grid(static_cast<uint32_t>(blocks_n), static_cast<uint32_t>(B));
    SubsampleAndHonestSplitBatchedKernel<<<sub_grid, kCFBlock>>>(
        nrow, d_y.RawDataReadOnly(), d_treat.RawDataReadOnly(),
        (sample_weight != nullptr) ? d_sw.RawDataReadOnly() : nullptr,
        (treatment_arm != nullptr) ? d_arm.RawDataReadOnly() : nullptr,
        key_lo, key_hi, t_beg, cfg.ci_group_size, use_half_sample,
        sub_thresh, cfg.honest != 0, est_thresh,
        d_struct_a.RawData(), d_est_rows.RawData(),
        d_counts.RawData(), d_root_stats.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    CopyFromCUDADeviceToHost<int32_t>(h_counts.data(), d_counts.RawDataReadOnly(),
                                      static_cast<size_t>(B) * 2u, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<CausalMath::BinStats>(h_root_stats.data(), d_root_stats.RawDataReadOnly(),
                                                   static_cast<size_t>(B), __FILE__, __LINE__);

    std::vector<BatchTreeState> states(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      auto& st = states[static_cast<size_t>(b)];
      const int64_t row_off = static_cast<int64_t>(b) * static_cast<int64_t>(nrow);
      const int32_t n_struct = h_counts[static_cast<size_t>(2 * b)];
      st.n_est = h_counts[static_cast<size_t>(2 * b + 1)];
      st.root_stats = h_root_stats[static_cast<size_t>(b)];
      st.feat = {-1};
      st.left = {-1};
      st.right = {-1};
      st.parent = {-1};
      st.sbin = {-1};
      st.thr = {0.0f};
      st.def_l = {1u};
      st.struct_stats = {st.root_stats};
      st.node_start = {row_off};
      st.node_end = {row_off + static_cast<int64_t>(n_struct)};
      st.active_nodes = {0};
      st.feat_pool.resize(static_cast<size_t>(ncol));
      std::iota(st.feat_pool.begin(), st.feat_pool.end(), 0);
      st.col_step = 0u;
      st.num_leaves = 1;
    }

    int32_t* cur_rows = d_struct_a.RawData();
    int32_t* nxt_rows = d_struct_b.RawData();

    // 2. Lockstep level-wise growth across all B trees simultaneously.
    for (int32_t depth = 0; depth < cfg.max_depth; ++depth) {
      struct ActiveRef {
        int32_t b;
        int32_t node_id;
      };
      std::vector<ActiveRef> refs;
      h_level_starts.clear();
      h_level_ends.clear();
      h_level_pstats.clear();
      h_sampled_feats.clear();

      for (int32_t b = 0; b < B; ++b) {
        auto& st = states[static_cast<size_t>(b)];
        if (st.active_nodes.empty() || st.num_leaves >= cfg.max_leaves) {
          st.active_nodes.clear();
          continue;
        }
        const int32_t tree_id = t_beg + b;
        for (int32_t node_id : st.active_nodes) {
          const CausalMath::ParentSplitInfo pinfo = CausalMath::PrepareParent(
              st.struct_stats[static_cast<size_t>(node_id)], cfg.criterion, has_binary_arm, var_w_tol,
              static_cast<double>(cfg.min_samples_leaf), static_cast<double>(cfg.min_treatment_leaf));
          if (!pinfo.splittable) continue;
          refs.push_back({b, node_id});
          h_level_starts.push_back(st.node_start[static_cast<size_t>(node_id)]);
          h_level_ends.push_back(st.node_end[static_cast<size_t>(node_id)]);
          h_level_pstats.push_back(st.struct_stats[static_cast<size_t>(node_id)]);
          for (int32_t k = 0; k < mtry; ++k) {
            const uint32_t j = k + CausalMath::CFPhiloxBounded(
                                       key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                       &st.col_step, kDomainColSample, static_cast<uint32_t>(ncol - k));
            std::swap(st.feat_pool[static_cast<size_t>(k)], st.feat_pool[static_cast<size_t>(j)]);
            h_sampled_feats.push_back(st.feat_pool[static_cast<size_t>(k)]);
          }
        }
      }

      const int32_t K_total = static_cast<int32_t>(refs.size());
      if (K_total == 0) break;

      const int64_t total_pairs = static_cast<int64_t>(K_total) * static_cast<int64_t>(mtry);
      CopyFromHostToCUDADevice<int64_t>(d_level_starts.RawData(), h_level_starts.data(),
                                        static_cast<size_t>(K_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int64_t>(d_level_ends.RawData(), h_level_ends.data(),
                                        static_cast<size_t>(K_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<CausalMath::BinStats>(d_level_pstats.RawData(), h_level_pstats.data(),
                                                     static_cast<size_t>(K_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int32_t>(d_sampled_feats.RawData(), h_sampled_feats.data(),
                                        static_cast<size_t>(total_pairs), __FILE__, __LINE__);

      // Tiled 1-D launch over all (node, feature) candidate pairs: no 65535 gridDim.y limit!
      for (int64_t pair_off = 0; pair_off < total_pairs; pair_off += kMaxPairBlocksPerLaunch) {
        const uint32_t cur_blocks = static_cast<uint32_t>(
            std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - pair_off));
        BuildHistAndScoreSplitKernel<<<cur_blocks, kCFBlock>>>(
            d_binned_cols.RawDataReadOnly(), nrow, d_y.RawDataReadOnly(), d_treat.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_sw.RawDataReadOnly() : nullptr,
            (treatment_arm != nullptr) ? d_arm.RawDataReadOnly() : nullptr,
            d_feat_bin_counts.RawDataReadOnly(), cur_rows,
            d_level_starts.RawDataReadOnly(), d_level_ends.RawDataReadOnly(),
            d_level_pstats.RawDataReadOnly(), d_sampled_feats.RawDataReadOnly(),
            mtry, pair_off, total_pairs, cfg.criterion, has_binary_arm, var_w_tol,
            static_cast<double>(cfg.min_samples_leaf), static_cast<double>(cfg.min_treatment_leaf),
            cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0,
            d_cands.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

      const int sel_blocks = CUDABlockCount(static_cast<int64_t>(K_total), 128);
      SelectBestFeaturePerNodeKernel<<<sel_blocks, 128>>>(d_cands.RawDataReadOnly(), K_total, mtry, d_best.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      h_best.resize(static_cast<size_t>(K_total));
      CopyFromCUDADeviceToHost<DeviceSplitCandidate>(h_best.data(), d_best.RawDataReadOnly(),
                                                     static_cast<size_t>(K_total), __FILE__, __LINE__);

      std::vector<std::vector<int32_t>> per_tree_slots(static_cast<size_t>(B));
      for (int32_t sl = 0; sl < K_total; ++sl) {
        if (h_best[static_cast<size_t>(sl)].feat >= 0 && h_best[static_cast<size_t>(sl)].gain > 0.0) {
          per_tree_slots[static_cast<size_t>(refs[static_cast<size_t>(sl)].b)].push_back(sl);
        }
      }

      std::vector<int32_t> chosen_slots;
      chosen_slots.reserve(static_cast<size_t>(K_total));
      for (int32_t b = 0; b < B; ++b) {
        auto& slots = per_tree_slots[static_cast<size_t>(b)];
        if (slots.empty()) {
          states[static_cast<size_t>(b)].active_nodes.clear();
          continue;
        }
        const int32_t budget = cfg.max_leaves - states[static_cast<size_t>(b)].num_leaves;
        if (static_cast<int32_t>(slots.size()) > budget) {
          std::stable_sort(slots.begin(), slots.end(), [&](int32_t a, int32_t c) {
            const double ga = h_best[static_cast<size_t>(a)].gain;
            const double gc = h_best[static_cast<size_t>(c)].gain;
            if (ga != gc) return ga > gc;
            return refs[static_cast<size_t>(a)].node_id < refs[static_cast<size_t>(c)].node_id;
          });
          slots.resize(static_cast<size_t>(budget));
        }
        for (int32_t sl : slots) chosen_slots.push_back(sl);
      }

      const int32_t n_split_total = static_cast<int32_t>(chosen_slots.size());
      if (n_split_total == 0) break;

      h_split_starts.resize(static_cast<size_t>(n_split_total));
      h_split_ends.resize(static_cast<size_t>(n_split_total));
      h_split_feats.resize(static_cast<size_t>(n_split_total));
      h_split_bins.resize(static_cast<size_t>(n_split_total));
      h_split_def_lefts.resize(static_cast<size_t>(n_split_total));

      for (int32_t i = 0; i < n_split_total; ++i) {
        const int32_t sl = chosen_slots[static_cast<size_t>(i)];
        const auto& ref = refs[static_cast<size_t>(sl)];
        const auto& st = states[static_cast<size_t>(ref.b)];
        const auto& best = h_best[static_cast<size_t>(sl)];
        h_split_starts[static_cast<size_t>(i)] = st.node_start[static_cast<size_t>(ref.node_id)];
        h_split_ends[static_cast<size_t>(i)] = st.node_end[static_cast<size_t>(ref.node_id)];
        h_split_feats[static_cast<size_t>(i)] = best.feat;
        h_split_bins[static_cast<size_t>(i)] = best.bin;
        h_split_def_lefts[static_cast<size_t>(i)] = best.def_left;
      }

      CopyFromHostToCUDADevice<int64_t>(d_split_starts.RawData(), h_split_starts.data(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int64_t>(d_split_ends.RawData(), h_split_ends.data(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int32_t>(d_split_feats.RawData(), h_split_feats.data(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int32_t>(d_split_bins.RawData(), h_split_bins.data(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<uint8_t>(d_split_def_lefts.RawData(), h_split_def_lefts.data(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);

      PartitionNodeRowsKernel<<<static_cast<uint32_t>(n_split_total), kCFBlock>>>(
          d_binned_cols.RawDataReadOnly(), nrow, cur_rows, nxt_rows,
          d_split_starts.RawDataReadOnly(), d_split_ends.RawDataReadOnly(),
          d_split_feats.RawDataReadOnly(), d_split_bins.RawDataReadOnly(),
          d_split_def_lefts.RawDataReadOnly(), d_split_mids.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      h_split_mids.resize(static_cast<size_t>(n_split_total));
      CopyFromCUDADeviceToHost<int64_t>(h_split_mids.data(), d_split_mids.RawDataReadOnly(),
                                        static_cast<size_t>(n_split_total), __FILE__, __LINE__);
      std::swap(cur_rows, nxt_rows);

      for (int32_t b = 0; b < B; ++b) {
        states[static_cast<size_t>(b)].active_nodes.clear();
      }
      for (int32_t i = 0; i < n_split_total; ++i) {
        const int32_t sl = chosen_slots[static_cast<size_t>(i)];
        const auto& ref = refs[static_cast<size_t>(sl)];
        auto& st = states[static_cast<size_t>(ref.b)];
        const auto& best = h_best[static_cast<size_t>(sl)];
        const int32_t u = ref.node_id;
        const int32_t n_bins = binned.feat_bin_counts[static_cast<size_t>(best.feat)];
        const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(best.feat)];
        const float thr = (best.bin < n_bins - 1) ? binned.feat_bin_edges[static_cast<size_t>(edge_off + best.bin)]
                                                  : std::numeric_limits<float>::max();

        const int32_t lc = static_cast<int32_t>(st.feat.size());
        st.feat.push_back(-1);
        st.left.push_back(-1);
        st.right.push_back(-1);
        st.parent.push_back(u);
        st.sbin.push_back(-1);
        st.thr.push_back(0.0f);
        st.def_l.push_back(1u);

        const int32_t rc = static_cast<int32_t>(st.feat.size());
        st.feat.push_back(-1);
        st.left.push_back(-1);
        st.right.push_back(-1);
        st.parent.push_back(u);
        st.sbin.push_back(-1);
        st.thr.push_back(0.0f);
        st.def_l.push_back(1u);

        st.feat[static_cast<size_t>(u)] = best.feat;
        st.left[static_cast<size_t>(u)] = lc;
        st.right[static_cast<size_t>(u)] = rc;
        st.sbin[static_cast<size_t>(u)] = best.bin;
        st.thr[static_cast<size_t>(u)] = thr;
        st.def_l[static_cast<size_t>(u)] = best.def_left;
        model->feature_importances[static_cast<size_t>(best.feat)] += best.gain;

        st.struct_stats.push_back(best.left_stats);
        st.struct_stats.push_back(best.right_stats);
        st.node_start.push_back(h_split_starts[static_cast<size_t>(i)]);
        st.node_end.push_back(h_split_mids[static_cast<size_t>(i)]);
        st.node_start.push_back(h_split_mids[static_cast<size_t>(i)]);
        st.node_end.push_back(h_split_ends[static_cast<size_t>(i)]);

        st.active_nodes.push_back(lc);
        st.active_nodes.push_back(rc);
        ++st.num_leaves;
      }
    }

    // 3. Batched honest leaf estimation on GPU (1 kernel launch for all B trees!).
    std::vector<int32_t> h_b_offsets(static_cast<size_t>(B) + 1u, 0);
    std::vector<CausalMath::BinStats> h_batch_est_stats;
    if (cfg.honest != 0) {
      int32_t max_est = 0;
      std::vector<int32_t> h_b_feat, h_b_left, h_b_right, h_b_sbin;
      std::vector<uint8_t> h_b_def_l;
      for (int32_t b = 0; b < B; ++b) {
        const auto& st = states[static_cast<size_t>(b)];
        h_b_offsets[static_cast<size_t>(b)] = static_cast<int32_t>(h_b_feat.size());
        h_b_feat.insert(h_b_feat.end(), st.feat.begin(), st.feat.end());
        h_b_left.insert(h_b_left.end(), st.left.begin(), st.left.end());
        h_b_right.insert(h_b_right.end(), st.right.begin(), st.right.end());
        h_b_sbin.insert(h_b_sbin.end(), st.sbin.begin(), st.sbin.end());
        h_b_def_l.insert(h_b_def_l.end(), st.def_l.begin(), st.def_l.end());
        if (st.n_est > max_est) max_est = st.n_est;
      }
      const size_t total_b_nodes = h_b_feat.size();
      h_b_offsets[static_cast<size_t>(B)] = static_cast<int32_t>(total_b_nodes);
      h_batch_est_stats.resize(total_b_nodes);

      if (max_est > 0) {
        CopyFromHostToCUDADevice<int32_t>(d_batch_node_offsets.RawData(), h_b_offsets.data(),
                                          static_cast<size_t>(B) + 1u, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int32_t>(d_batch_feat.RawData(), h_b_feat.data(), total_b_nodes, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int32_t>(d_batch_left.RawData(), h_b_left.data(), total_b_nodes, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int32_t>(d_batch_right.RawData(), h_b_right.data(), total_b_nodes, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int32_t>(d_batch_sbin.RawData(), h_b_sbin.data(), total_b_nodes, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<uint8_t>(d_batch_def_l.RawData(), h_b_def_l.data(), total_b_nodes, __FILE__, __LINE__);
        CUDASUCCESS_OR_FATAL(cudaMemset(d_batch_est_stats.RawData(), 0,
                                        total_b_nodes * sizeof(CausalMath::BinStats)));

        const int blocks_est = CUDABlockCount(static_cast<int64_t>(max_est), kCFBlock);
        dim3 est_grid(static_cast<uint32_t>(blocks_est), static_cast<uint32_t>(B));
        AccumulateHonestLeavesBatchedKernel<<<est_grid, kCFBlock>>>(
            d_binned_cols.RawDataReadOnly(), nrow, d_y.RawDataReadOnly(), d_treat.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_sw.RawDataReadOnly() : nullptr,
            (treatment_arm != nullptr) ? d_arm.RawDataReadOnly() : nullptr,
            d_est_rows.RawDataReadOnly(), d_counts.RawDataReadOnly(),
            d_batch_node_offsets.RawDataReadOnly(), d_batch_feat.RawDataReadOnly(),
            d_batch_left.RawDataReadOnly(), d_batch_right.RawDataReadOnly(),
            d_batch_sbin.RawDataReadOnly(), d_batch_def_l.RawDataReadOnly(),
            d_batch_est_stats.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        CopyFromCUDADeviceToHost<CausalMath::BinStats>(h_batch_est_stats.data(),
                                                       d_batch_est_stats.RawDataReadOnly(),
                                                       total_b_nodes, __FILE__, __LINE__);
      }
    }

    // 4. Finalize leaf statistics (strict honesty, shared helper) and append all B trees to CSR model.
    std::vector<double> l_tau, l_mw, l_my, l_mww, l_mwy, l_wt;
    for (int32_t b = 0; b < B; ++b) {
      const auto& st = states[static_cast<size_t>(b)];
      if (model->node_feature.size() + st.feat.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("CausalForest CUDA: total node count exceeds INT32_MAX.");
      }
      model->tree_node_offsets.push_back(static_cast<int32_t>(model->node_feature.size()));
      if (cfg.honest != 0) {
        const CausalMath::BinStats* stats_ptr =
            (st.n_est > 0) ? (h_batch_est_stats.data() + h_b_offsets[static_cast<size_t>(b)]) : nullptr;
        CausalMath::FinalizeCausalTreeLeaves(
            stats_ptr, is_binary_raw, has_binary_arm, var_w_tol,
            st.feat, st.left, st.right, st.parent,
            &l_tau, &l_mw, &l_my, &l_mww, &l_mwy, &l_wt);
      } else {
        CausalMath::FinalizeCausalTreeLeaves(
            st.struct_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
            st.feat, st.left, st.right, st.parent,
            &l_tau, &l_mw, &l_my, &l_mww, &l_mwy, &l_wt);
      }
      model->node_feature.insert(model->node_feature.end(), st.feat.begin(), st.feat.end());
      model->node_left.insert(model->node_left.end(), st.left.begin(), st.left.end());
      model->node_right.insert(model->node_right.end(), st.right.begin(), st.right.end());
      model->node_threshold.insert(model->node_threshold.end(), st.thr.begin(), st.thr.end());
      model->node_default_left.insert(model->node_default_left.end(), st.def_l.begin(), st.def_l.end());
      model->node_leaf_tau.insert(model->node_leaf_tau.end(), l_tau.begin(), l_tau.end());
      model->node_leaf_mean_w.insert(model->node_leaf_mean_w.end(), l_mw.begin(), l_mw.end());
      model->node_leaf_mean_y.insert(model->node_leaf_mean_y.end(), l_my.begin(), l_my.end());
      model->node_leaf_mean_ww.insert(model->node_leaf_mean_ww.end(), l_mww.begin(), l_mww.end());
      model->node_leaf_mean_wy.insert(model->node_leaf_mean_wy.end(), l_mwy.begin(), l_mwy.end());
      model->node_leaf_weight.insert(model->node_leaf_weight.end(), l_wt.begin(), l_wt.end());
    }
  }

  model->tree_node_offsets.push_back(static_cast<int32_t>(model->node_feature.size()));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void PredictCausalForestCUDA(const CausalForestModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t aggregation_mode,
                             double* out_cate,
                             double* out_std) {
  ScopedCFDeviceGuard dev_guard(model.device_id);
  {
    std::lock_guard<std::mutex> lock(model.sync_mutex);
    UploadModelToDeviceLocked(model);
  }
  const CUDADeviceCausalForest& df = *model.device_forest;

  const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
  const int64_t max_chunk =
      std::max<int64_t>(1, static_cast<int64_t>((size_t(64) << 20) / std::max<size_t>(row_bytes, 4u)));
  const int64_t chunk_cap = std::min<int64_t>(nrow, max_chunk);

  CUDAVector<float> d_X(static_cast<size_t>(chunk_cap) * static_cast<size_t>(ncol));
  CUDAVector<double> d_cate(static_cast<size_t>(chunk_cap));
  CUDAVector<double> d_std(out_std != nullptr ? static_cast<size_t>(chunk_cap) : 1u);

  for (int64_t start = 0; start < nrow; start += chunk_cap) {
    const int64_t cur_n = std::min<int64_t>(chunk_cap, nrow - start);
    CopyFromHostToCUDADevice<float>(
        d_X.RawData(), data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol),
        static_cast<size_t>(cur_n) * static_cast<size_t>(ncol), __FILE__, __LINE__);
    const int blocks = CUDABlockCount(cur_n, kCFBlock);
    PredictCausalForestKernel<<<blocks, kCFBlock>>>(
        d_X.RawDataReadOnly(), cur_n, ncol, model.num_trees, model.ci_group_size, aggregation_mode,
        model.var_w_tol,
        df.tree_node_offsets.RawDataReadOnly(), df.node_feature.RawDataReadOnly(),
        df.node_left.RawDataReadOnly(), df.node_right.RawDataReadOnly(),
        df.node_threshold.RawDataReadOnly(), df.node_default_left.RawDataReadOnly(),
        df.node_leaf_tau.RawDataReadOnly(), df.node_leaf_mean_w.RawDataReadOnly(),
        df.node_leaf_mean_y.RawDataReadOnly(), df.node_leaf_mean_ww.RawDataReadOnly(),
        df.node_leaf_mean_wy.RawDataReadOnly(), df.node_leaf_weight.RawDataReadOnly(),
        d_cate.RawData(), (out_std != nullptr) ? d_std.RawData() : nullptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(out_cate + start, d_cate.RawDataReadOnly(),
                                     static_cast<size_t>(cur_n), __FILE__, __LINE__);
    if (out_std != nullptr) {
      CopyFromCUDADeviceToHost<double>(out_std + start, d_std.RawDataReadOnly(),
                                       static_cast<size_t>(cur_n), __FILE__, __LINE__);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void AccumulateATEInfluenceCUDA(const CausalForestModel& model,
                                const float* data_row_major,
                                int64_t nrow,
                                int32_t ncol,
                                int32_t aggregation_mode,
                                double* out_cate_sum,
                                int64_t* out_valid_rows,
                                std::vector<double>* out_tree_psi_sum,
                                std::vector<int64_t>* out_tree_valid_rows) {
  ScopedCFDeviceGuard dev_guard(model.device_id);
  {
    std::lock_guard<std::mutex> lock(model.sync_mutex);
    UploadModelToDeviceLocked(model);
  }
  const CUDADeviceCausalForest& df = *model.device_forest;
  const size_t T = static_cast<size_t>(model.num_trees);

  CUDAVector<double> d_cate_sum(1);
  CUDAVector<atomic_add_long_t> d_valid_rows(1);
  CUDAVector<double> d_tree_psi_sum(T);
  CUDAVector<atomic_add_long_t> d_tree_valid_rows(T);
  CUDASUCCESS_OR_FATAL(cudaMemset(d_cate_sum.RawData(), 0, sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_valid_rows.RawData(), 0, sizeof(atomic_add_long_t)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_tree_psi_sum.RawData(), 0, T * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_tree_valid_rows.RawData(), 0, T * sizeof(atomic_add_long_t)));

  const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
  const int64_t max_chunk =
      std::max<int64_t>(1, static_cast<int64_t>((size_t(64) << 20) / std::max<size_t>(row_bytes, 4u)));
  const int64_t chunk_cap = std::min<int64_t>(nrow, max_chunk);
  CUDAVector<float> d_X(static_cast<size_t>(chunk_cap) * static_cast<size_t>(ncol));

  for (int64_t start = 0; start < nrow; start += chunk_cap) {
    const int64_t cur_n = std::min<int64_t>(chunk_cap, nrow - start);
    CopyFromHostToCUDADevice<float>(
        d_X.RawData(), data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol),
        static_cast<size_t>(cur_n) * static_cast<size_t>(ncol), __FILE__, __LINE__);
    const int blocks = CUDABlockCount(cur_n, kCFBlock);
    AccumulateATEInfluenceKernel<<<blocks, kCFBlock>>>(
        d_X.RawDataReadOnly(), cur_n, ncol, model.num_trees, aggregation_mode, model.var_w_tol,
        df.tree_node_offsets.RawDataReadOnly(), df.node_feature.RawDataReadOnly(),
        df.node_left.RawDataReadOnly(), df.node_right.RawDataReadOnly(),
        df.node_threshold.RawDataReadOnly(), df.node_default_left.RawDataReadOnly(),
        df.node_leaf_tau.RawDataReadOnly(), df.node_leaf_mean_w.RawDataReadOnly(),
        df.node_leaf_mean_y.RawDataReadOnly(), df.node_leaf_mean_ww.RawDataReadOnly(),
        df.node_leaf_mean_wy.RawDataReadOnly(), df.node_leaf_weight.RawDataReadOnly(),
        d_cate_sum.RawData(), d_valid_rows.RawData(),
        d_tree_psi_sum.RawData(), d_tree_valid_rows.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  atomic_add_long_t h_valid_rows = 0ULL;
  std::vector<atomic_add_long_t> h_tree_valid_rows(T, 0ULL);
  out_tree_psi_sum->assign(T, 0.0);
  CopyFromCUDADeviceToHost<double>(out_cate_sum, d_cate_sum.RawDataReadOnly(), 1, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<atomic_add_long_t>(&h_valid_rows, d_valid_rows.RawDataReadOnly(), 1, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_tree_psi_sum->data(), d_tree_psi_sum.RawDataReadOnly(), T, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<atomic_add_long_t>(
      h_tree_valid_rows.data(), d_tree_valid_rows.RawDataReadOnly(), T, __FILE__, __LINE__);

  *out_valid_rows = static_cast<int64_t>(h_valid_rows);
  out_tree_valid_rows->resize(T);
  for (size_t t = 0; t < T; ++t) {
    (*out_tree_valid_rows)[t] = static_cast<int64_t>(h_tree_valid_rows[t]);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
