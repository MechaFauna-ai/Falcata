/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_ranking_binary_metric.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/meta.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kBinRankBlock = 256;

// Maps IEEE-754 double to uint64_t key that sorts in DESCENDING order under ascending unsigned sort,
// normalizing -0.0 to +0.0 so signed zeros merge into the same tie group.
__device__ __forceinline__ uint64_t DoubleToDescendingKey(double val) {
  if (val == 0.0) val = 0.0;  // normalize -0.0 -> +0.0
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(val));
  const uint64_t asc = (bits >> 63) ? ~bits : (bits ^ (1ULL << 63));
  return ~asc;
}

// Maps IEEE-754 double to uint64_t key that sorts in ASCENDING order under ascending unsigned sort.
__device__ __forceinline__ uint64_t DoubleToAscendingKey(double val) {
  if (val == 0.0) val = 0.0;
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(val));
  return (bits >> 63) ? ~bits : (bits ^ (1ULL << 63));
}

struct Double2SumOp {
  __device__ __forceinline__ double2 operator()(const double2& a, const double2& b) const {
    return make_double2(a.x + b.x, a.y + b.y);
  }
};

__global__ void BuildKeysAndIdxKernel(const double* __restrict__ scores,
                                      const data_size_t* __restrict__ indices,
                                      const bool scores_indexed,
                                      const bool ascending,
                                      const bool reject_nonfinite,
                                      const data_size_t n,
                                      uint64_t* __restrict__ keys_out,
                                      uint32_t* __restrict__ idx_out,
                                      int* __restrict__ nonfinite_flag) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = gid; k < static_cast<int64_t>(n); k += stride) {
    const double raw = (scores_indexed && indices != nullptr)
                           ? scores[indices[k]]
                           : scores[k];
    const bool bad = reject_nonfinite ? (!isfinite(raw)) : isnan(raw);
    if (bad) {
      atomicExch(nonfinite_flag, 1);
    }
    keys_out[k] = ascending ? DoubleToAscendingKey(raw) : DoubleToDescendingKey(raw);
    idx_out[k] = static_cast<uint32_t>(k);
  }
}

__global__ void GatherSortedPairsKernel(const uint32_t* __restrict__ sorted_idx,
                                        const label_t* __restrict__ labels,
                                        const label_t* __restrict__ weights,
                                        const data_size_t* __restrict__ indices,
                                        const data_size_t n,
                                        double2* __restrict__ pairs_out) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = gid; k < static_cast<int64_t>(n); k += stride) {
    const uint32_t orig_pos = sorted_idx[k];
    const data_size_t row = (indices != nullptr) ? indices[orig_pos] : static_cast<data_size_t>(orig_pos);
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    const bool is_pos = (labels[row] > static_cast<label_t>(0.0f));
    pairs_out[k] = is_pos ? make_double2(w, 0.0) : make_double2(0.0, w);
  }
}

__global__ void GatherSortedAucMuKernel(const uint32_t* __restrict__ sorted_idx,
                                        const double* __restrict__ dists,
                                        const label_t* __restrict__ is_i_labels,
                                        const label_t* __restrict__ weights,
                                        const data_size_t n,
                                        double* __restrict__ dists_sorted_out,
                                        double2* __restrict__ pairs_sorted_out) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = gid; k < static_cast<int64_t>(n); k += stride) {
    const uint32_t pos = sorted_idx[k];
    dists_sorted_out[k] = dists[pos];
    const double w = (weights != nullptr) ? static_cast<double>(weights[pos]) : 1.0;
    const bool is_i = (is_i_labels[pos] > static_cast<label_t>(0.0f));
    // .x = class i weight, .y = class j weight
    pairs_sorted_out[k] = is_i ? make_double2(w, 0.0) : make_double2(0.0, w);
  }
}

__global__ void MarkAucMuEpsilonClusterHeadsKernel(const double* __restrict__ dists_sorted,
                                                   const data_size_t n,
                                                   uint32_t* __restrict__ head_flags) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = gid; k < static_cast<int64_t>(n); k += stride) {
    if (k == 0) {
      head_flags[0] = 1u;
    } else {
      const double diff = fabs(dists_sorted[k] - dists_sorted[k - 1]);
      head_flags[k] = (diff < static_cast<double>(kEpsilon)) ? 0u : 1u;
    }
  }
}

// Block reduction over tie groups for ROC-AUC or Average Precision.
// Outputs 4 doubles per block: [accum, sum_pos, sum_neg, imperfect_flag (>0 if any pos group had fp>0)].
__global__ void BinRankAggregateGroupsKernel(const double2* __restrict__ group_sums,
                                             const double2* __restrict__ group_prefix,
                                             const int* __restrict__ num_groups_ptr,
                                             const bool compute_ap,
                                             double* __restrict__ block_out) {
  const int64_t num_groups = static_cast<int64_t>(*num_groups_ptr);
  double local_accum = 0.0;
  double local_pos = 0.0;
  double local_neg = 0.0;
  double local_imperfect = 0.0;

  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t g = gid; g < num_groups; g += stride) {
    const double2 cur = group_sums[g];
    const double2 prev = group_prefix[g];
    const double g_pos = cur.x;
    const double g_neg = cur.y;
    const double prev_pos = prev.x;
    const double prev_neg = prev.y;
    const double cur_pos = prev_pos + g_pos;
    const double cur_neg = prev_neg + g_neg;
    local_pos += g_pos;
    local_neg += g_neg;

    if (compute_ap) {
      const double denom = cur_pos + cur_neg;
      if (g_pos > 0.0 && denom > 0.0) {
        if (cur_neg > 0.0) {
          local_imperfect = 1.0;
        }
        local_accum += g_pos * (cur_pos / denom);
      }
    } else {
      // Exact trapezoid ROC-AUC area: g_neg * (prev_pos + 0.5 * g_pos)
      local_accum += g_neg * (prev_pos + 0.5 * g_pos);
    }
  }

  __shared__ double s_buf[32];
  const double b_accum = ShuffleReduceSum<double>(local_accum, s_buf, blockDim.x);
  __syncthreads();
  const double b_pos = ShuffleReduceSum<double>(local_pos, s_buf, blockDim.x);
  __syncthreads();
  const double b_neg = ShuffleReduceSum<double>(local_neg, s_buf, blockDim.x);
  __syncthreads();
  const double b_imp = ShuffleReduceSum<double>(local_imperfect, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    block_out[4 * blockIdx.x + 0] = b_accum;
    block_out[4 * blockIdx.x + 1] = b_pos;
    block_out[4 * blockIdx.x + 2] = b_neg;
    block_out[4 * blockIdx.x + 3] = b_imp;
  }
}

// Block reduction over ascending kEpsilon clusters for AUC-mu pair (i, j).
// Outputs 4 doubles per block: [S_ij, total_w_i, total_w_j, 0].
__global__ void AucMuAggregateClustersKernel(const double2* __restrict__ group_sums,
                                             const double2* __restrict__ group_prefix,
                                             const int* __restrict__ num_groups_ptr,
                                             double* __restrict__ block_out) {
  const int64_t num_groups = static_cast<int64_t>(*num_groups_ptr);
  double local_s = 0.0;
  double local_wi = 0.0;
  double local_wj = 0.0;

  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t g = gid; g < num_groups; g += stride) {
    const double2 cur = group_sums[g];    // .x = w_i, .y = w_j
    const double2 prev = group_prefix[g];  // .x = prev_w_i, .y = prev_w_j
    local_wi += cur.x;
    local_wj += cur.y;
    // Ascending order: class i beats all strictly lower class j (prev.y),
    // and ties with same-cluster class j (0.5 * cur.y).
    local_s += cur.x * (prev.y + 0.5 * cur.y);
  }

  __shared__ double s_buf[32];
  const double b_s = ShuffleReduceSum<double>(local_s, s_buf, blockDim.x);
  __syncthreads();
  const double b_wi = ShuffleReduceSum<double>(local_wi, s_buf, blockDim.x);
  __syncthreads();
  const double b_wj = ShuffleReduceSum<double>(local_wj, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    block_out[4 * blockIdx.x + 0] = b_s;
    block_out[4 * blockIdx.x + 1] = b_wi;
    block_out[4 * blockIdx.x + 2] = b_wj;
    block_out[4 * blockIdx.x + 3] = 0.0;
  }
}

__global__ void BinRankFinalReduceKernel(const double* __restrict__ block_out,
                                         const int num_blocks,
                                         double* __restrict__ final_out) {
  double local_0 = 0.0;
  double local_1 = 0.0;
  double local_2 = 0.0;
  double local_3 = 0.0;
  for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
    local_0 += block_out[4 * b + 0];
    local_1 += block_out[4 * b + 1];
    local_2 += block_out[4 * b + 2];
    local_3 += block_out[4 * b + 3];
  }
  __shared__ double s_buf[32];
  const double f0 = ShuffleReduceSum<double>(local_0, s_buf, blockDim.x);
  __syncthreads();
  const double f1 = ShuffleReduceSum<double>(local_1, s_buf, blockDim.x);
  __syncthreads();
  const double f2 = ShuffleReduceSum<double>(local_2, s_buf, blockDim.x);
  __syncthreads();
  const double f3 = ShuffleReduceSum<double>(local_3, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    final_out[0] = f0;
    final_out[1] = f1;
    final_out[2] = f2;
    final_out[3] = f3;
  }
}

__global__ void ComputeAucMuPairScoresKernel(const double* __restrict__ score,
                                             const label_t* __restrict__ weights,
                                             const data_size_t* __restrict__ sorted_idx,
                                             const double* __restrict__ curr_v,
                                             const double t1,
                                             const data_size_t num_data,
                                             const int num_class,
                                             const data_size_t i_start,
                                             const data_size_t i_size,
                                             const data_size_t j_start,
                                             const data_size_t j_size,
                                             double* __restrict__ out_scores,
                                             label_t* __restrict__ out_labels,
                                             label_t* __restrict__ out_weights) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t total = static_cast<int64_t>(i_size) + static_cast<int64_t>(j_size);
  for (int64_t k = gid; k < total; k += stride) {
    const bool is_i = (k < static_cast<int64_t>(i_size));
    const data_size_t row = is_i ? sorted_idx[i_start + k] : sorted_idx[j_start + (k - i_size)];
    double v_a = 0.0;
    for (int m = 0; m < num_class; ++m) {
      // Disable FMA contraction to match host -ffp-contract=off arithmetic bit-for-bit.
      const double prod = __dmul_rn(
          curr_v[m], score[static_cast<size_t>(num_data) * static_cast<size_t>(m) + static_cast<size_t>(row)]);
      v_a = __dadd_rn(v_a, prod);
    }
    out_scores[k] = __dmul_rn(t1, v_a);
    out_labels[k] = is_i ? static_cast<label_t>(1.0f) : static_cast<label_t>(0.0f);
    if (out_weights != nullptr && weights != nullptr) {
      out_weights[k] = weights[row];
    }
  }
}

}  // namespace

size_t CUDABinaryRankingWorkspace::EstimateWorkspaceBytes(data_size_t n) {
  if (n <= 0) return 0ULL;
  const size_t sn = static_cast<size_t>(n);
  // 3 * uint64_t (24B) + 2 * uint32_t (8B) + 3 * double2 (48B) = 80B/row,
  // plus ~32B/row conservative headroom for CUB radix sort / ReduceByKey / ExclusiveScan temp storage.
  return sn * 112ULL + (256ULL << 10);
}

void CUDABinaryRankingWorkspace::Reserve(data_size_t n, cudaStream_t stream) {
  if (n > 0) {
    EnsureCapacity(n, stream, /*need_auc_mu_extras=*/false);
  }
}

void CUDABinaryRankingWorkspace::EnsureCapacity(data_size_t n, cudaStream_t stream, bool need_auc_mu_extras) {
  const size_t needed = static_cast<size_t>(n);
  if (needed > capacity_) {
    keys_in_.ResizeDiscard(needed);
    keys_sorted_.ResizeDiscard(needed);
    unique_keys_.ResizeDiscard(needed);
    idx_in_.ResizeDiscard(needed);
    idx_sorted_.ResizeDiscard(needed);
    pairs_sorted_.ResizeDiscard(needed);
    group_sums_.ResizeDiscard(needed);
    group_prefix_.ResizeDiscard(needed);
    if (num_groups_dev_.Size() < 1) num_groups_dev_.ResizeDiscard(1);
    if (nonfinite_flag_dev_.Size() < 1) nonfinite_flag_dev_.ResizeDiscard(1);
    if (final_out_dev_.Size() < 4) final_out_dev_.ResizeDiscard(4);
    const int max_blocks = std::min(1024, CUDABlockCount(n, kBinRankBlock));
    if (reduce_buf_.Size() < static_cast<size_t>(max_blocks) * 4) {
      reduce_buf_.ResizeDiscard(static_cast<size_t>(max_blocks) * 4);
    }
    capacity_ = needed;
  }
  if (need_auc_mu_extras && needed > auc_mu_capacity_) {
    dists_sorted_.ResizeDiscard(needed);
    cluster_flags_.ResizeDiscard(needed);
    cluster_ids_.ResizeDiscard(needed);
    unique_cluster_ids_.ResizeDiscard(needed);
    auc_mu_capacity_ = needed;
  }

  size_t sort_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      nullptr, sort_bytes,
      keys_in_.RawDataReadOnly(), keys_sorted_.RawData(),
      idx_in_.RawDataReadOnly(), idx_sorted_.RawData(),
      static_cast<int64_t>(n), 0, 64, stream));

  size_t rbk_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
      nullptr, rbk_bytes,
      keys_sorted_.RawDataReadOnly(), unique_keys_.RawData(),
      pairs_sorted_.RawDataReadOnly(), group_sums_.RawData(),
      num_groups_dev_.RawData(), Double2SumOp(), static_cast<int64_t>(n), stream));

  size_t scan_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveScan(
      nullptr, scan_bytes,
      group_sums_.RawDataReadOnly(), group_prefix_.RawData(),
      Double2SumOp(), make_double2(0.0, 0.0), static_cast<int64_t>(n), stream));

  size_t req_temp = std::max(sort_bytes, std::max(rbk_bytes, scan_bytes));
  if (need_auc_mu_extras) {
    size_t cid_scan_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        nullptr, cid_scan_bytes,
        cluster_flags_.RawDataReadOnly(), cluster_ids_.RawData(),
        static_cast<int64_t>(n), stream));
    size_t cid_rbk_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
        nullptr, cid_rbk_bytes,
        cluster_ids_.RawDataReadOnly(), unique_cluster_ids_.RawData(),
        pairs_sorted_.RawDataReadOnly(), group_sums_.RawData(),
        num_groups_dev_.RawData(), Double2SumOp(), static_cast<int64_t>(n), stream));
    req_temp = std::max(req_temp, std::max(cid_scan_bytes, cid_rbk_bytes));
  }
  if (req_temp > cub_temp_.Size()) {
    cub_temp_.ResizeDiscard(std::max<size_t>(req_temp, 1ULL));
  }
}

double CUDABinaryRankingWorkspace::EvalBinary(const double* scores,
                                              const label_t* labels,
                                              const label_t* weights,
                                              const data_size_t* indices,
                                              const bool scores_indexed,
                                              const data_size_t n,
                                              const double /*sum_weights*/,
                                              const bool compute_ap,
                                              cudaStream_t stream,
                                              bool* out_had_nonfinite,
                                              const bool zero_pos_is_zero,
                                              const bool reject_nonfinite,
                                              const bool clamp_perfect_ap) {
  if (out_had_nonfinite != nullptr) {
    *out_had_nonfinite = false;
  }
  if (n <= 0) {
    return zero_pos_is_zero ? 0.0 : 1.0;
  }
  EnsureCapacity(n, stream, /*need_auc_mu_extras=*/false);

  const int blocks = std::min(1024, CUDABlockCount(n, kBinRankBlock));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(nonfinite_flag_dev_.RawData(), 0, sizeof(int), stream));

  BuildKeysAndIdxKernel<<<blocks, kBinRankBlock, 0, stream>>>(
      scores, indices, scores_indexed, /*ascending=*/false, reject_nonfinite, n,
      keys_in_.RawData(), idx_in_.RawData(), nonfinite_flag_dev_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  size_t temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      cub_temp_.RawData(), temp_bytes,
      keys_in_.RawDataReadOnly(), keys_sorted_.RawData(),
      idx_in_.RawDataReadOnly(), idx_sorted_.RawData(),
      static_cast<int64_t>(n), 0, 64, stream));

  GatherSortedPairsKernel<<<blocks, kBinRankBlock, 0, stream>>>(
      idx_sorted_.RawDataReadOnly(), labels, weights, indices, n, pairs_sorted_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
      cub_temp_.RawData(), temp_bytes,
      keys_sorted_.RawDataReadOnly(), unique_keys_.RawData(),
      pairs_sorted_.RawDataReadOnly(), group_sums_.RawData(),
      num_groups_dev_.RawData(), Double2SumOp(), static_cast<int64_t>(n), stream));

  int num_groups_host = 0;
  int nonfinite_host = 0;
  CopyFromCUDADeviceToHostAsync<int>(&num_groups_host, num_groups_dev_.RawDataReadOnly(), 1, stream,
                                     __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<int>(&nonfinite_host, nonfinite_flag_dev_.RawDataReadOnly(), 1, stream,
                                     __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  if (nonfinite_host != 0) {
    if (out_had_nonfinite != nullptr) {
      *out_had_nonfinite = true;
    }
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (num_groups_host <= 0) {
    return zero_pos_is_zero ? 0.0 : 1.0;
  }

  temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveScan(
      cub_temp_.RawData(), temp_bytes,
      group_sums_.RawDataReadOnly(), group_prefix_.RawData(),
      Double2SumOp(), make_double2(0.0, 0.0), static_cast<int64_t>(num_groups_host), stream));

  const int agg_blocks = std::min(1024, CUDABlockCount(num_groups_host, kBinRankBlock));
  BinRankAggregateGroupsKernel<<<agg_blocks, kBinRankBlock, 0, stream>>>(
      group_sums_.RawDataReadOnly(), group_prefix_.RawDataReadOnly(),
      num_groups_dev_.RawDataReadOnly(), compute_ap, reduce_buf_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  BinRankFinalReduceKernel<<<1, kBinRankBlock, 0, stream>>>(
      reduce_buf_.RawDataReadOnly(), agg_blocks, final_out_dev_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  double host_out[4] = {0.0, 0.0, 0.0, 0.0};
  CopyFromCUDADeviceToHostAsync<double>(host_out, final_out_dev_.RawDataReadOnly(), 4, stream,
                                        __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  const double accum = host_out[0];
  const double total_pos = host_out[1];
  const double total_neg = host_out[2];
  const bool imperfect = (host_out[3] > 0.0);

  if (compute_ap) {
    if (total_pos <= 0.0) {
      return zero_pos_is_zero ? 0.0 : 1.0;
    }
    if (clamp_perfect_ap && !imperfect) {
      return 1.0;
    }
    const double ap = accum / total_pos;
    return clamp_perfect_ap ? std::min(1.0, std::max(0.0, ap)) : ap;
  } else {
    // Independent positive and negative weight reductions prevent catastrophic cancellation
    // on huge dynamic-range sample weights.
    if (total_pos <= 0.0 || total_neg <= 0.0) {
      return 1.0;
    }
    return accum / (total_pos * total_neg);
  }
}

double CUDABinaryRankingWorkspace::EvalAucMuPair(const double* pair_dists,
                                                 const label_t* pair_is_i,
                                                 const label_t* pair_weights,
                                                 const data_size_t n,
                                                 cudaStream_t stream,
                                                 bool* out_had_nonfinite) {
  if (out_had_nonfinite != nullptr) {
    *out_had_nonfinite = false;
  }
  if (n <= 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  EnsureCapacity(n, stream, /*need_auc_mu_extras=*/true);

  const int blocks = std::min(1024, CUDABlockCount(n, kBinRankBlock));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(nonfinite_flag_dev_.RawData(), 0, sizeof(int), stream));

  // Sort ASCENDING; reject any nonfinite (+/-Inf or NaN) so CPU handles exact Inf comparator order.
  BuildKeysAndIdxKernel<<<blocks, kBinRankBlock, 0, stream>>>(
      pair_dists, nullptr, /*scores_indexed=*/false, /*ascending=*/true, /*reject_nonfinite=*/true,
      n, keys_in_.RawData(), idx_in_.RawData(), nonfinite_flag_dev_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int nonfinite_host = 0;
  CopyFromCUDADeviceToHostAsync<int>(&nonfinite_host, nonfinite_flag_dev_.RawDataReadOnly(), 1, stream,
                                     __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  if (nonfinite_host != 0) {
    if (out_had_nonfinite != nullptr) {
      *out_had_nonfinite = true;
    }
    return std::numeric_limits<double>::quiet_NaN();
  }

  size_t temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      cub_temp_.RawData(), temp_bytes,
      keys_in_.RawDataReadOnly(), keys_sorted_.RawData(),
      idx_in_.RawDataReadOnly(), idx_sorted_.RawData(),
      static_cast<int64_t>(n), 0, 64, stream));

  GatherSortedAucMuKernel<<<blocks, kBinRankBlock, 0, stream>>>(
      idx_sorted_.RawDataReadOnly(), pair_dists, pair_is_i, pair_weights, n,
      dists_sorted_.RawData(), pairs_sorted_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  // Group adjacent projected distances within kEpsilon (1e-15), matching CPU AucMuMetric.
  MarkAucMuEpsilonClusterHeadsKernel<<<blocks, kBinRankBlock, 0, stream>>>(
      dists_sorted_.RawDataReadOnly(), n, cluster_flags_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      cub_temp_.RawData(), temp_bytes,
      cluster_flags_.RawDataReadOnly(), cluster_ids_.RawData(),
      static_cast<int64_t>(n), stream));

  temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
      cub_temp_.RawData(), temp_bytes,
      cluster_ids_.RawDataReadOnly(), unique_cluster_ids_.RawData(),
      pairs_sorted_.RawDataReadOnly(), group_sums_.RawData(),
      num_groups_dev_.RawData(), Double2SumOp(), static_cast<int64_t>(n), stream));

  int num_groups_host = 0;
  CopyFromCUDADeviceToHostAsync<int>(&num_groups_host, num_groups_dev_.RawDataReadOnly(), 1, stream,
                                     __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  if (num_groups_host <= 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  temp_bytes = cub_temp_.Size();
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveScan(
      cub_temp_.RawData(), temp_bytes,
      group_sums_.RawDataReadOnly(), group_prefix_.RawData(),
      Double2SumOp(), make_double2(0.0, 0.0), static_cast<int64_t>(num_groups_host), stream));

  const int agg_blocks = std::min(1024, CUDABlockCount(num_groups_host, kBinRankBlock));
  AucMuAggregateClustersKernel<<<agg_blocks, kBinRankBlock, 0, stream>>>(
      group_sums_.RawDataReadOnly(), group_prefix_.RawDataReadOnly(),
      num_groups_dev_.RawDataReadOnly(), reduce_buf_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  BinRankFinalReduceKernel<<<1, kBinRankBlock, 0, stream>>>(
      reduce_buf_.RawDataReadOnly(), agg_blocks, final_out_dev_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  double host_out[4] = {0.0, 0.0, 0.0, 0.0};
  CopyFromCUDADeviceToHostAsync<double>(host_out, final_out_dev_.RawDataReadOnly(), 4, stream,
                                        __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  const double s_ij = host_out[0];
  const double tot_i = host_out[1];
  const double tot_j = host_out[2];
  return (s_ij / tot_i) / tot_j;
}

CUDAAUCMetric::CUDAAUCMetric(const Config& config) : CUDAMetricInterface<AUCMetric>(config) {}

void CUDAAUCMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<AUCMetric>::Init(metadata, num_data);
}

std::vector<double> CUDAAUCMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  bool had_nan = false;
  const double val = workspace_.EvalBinary(
      score, this->cuda_labels_, this->cuda_weights_, nullptr, false,
      this->num_data_, this->sum_weights_, /*compute_ap=*/false, nullptr, &had_nan,
      /*zero_pos_is_zero=*/false, /*reject_nonfinite=*/false, /*clamp_perfect_ap=*/false);
  if (had_nan) {
    std::vector<double> host_score(static_cast<size_t>(this->num_data_));
    CopyFromCUDADeviceToHost<double>(host_score.data(), score, host_score.size(), __FILE__, __LINE__);
    return AUCMetric::Eval(host_score.data(), objective);
  }
  return std::vector<double>(1, val);
}

CUDAAveragePrecisionMetric::CUDAAveragePrecisionMetric(const Config& config)
    : CUDAMetricInterface<AveragePrecisionMetric>(config) {}

void CUDAAveragePrecisionMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<AveragePrecisionMetric>::Init(metadata, num_data);
}

std::vector<double> CUDAAveragePrecisionMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  bool had_nan = false;
  const double val = workspace_.EvalBinary(
      score, this->cuda_labels_, this->cuda_weights_, nullptr, false,
      this->num_data_, this->sum_weights_, /*compute_ap=*/true, nullptr, &had_nan,
      /*zero_pos_is_zero=*/false, /*reject_nonfinite=*/false, /*clamp_perfect_ap=*/false);
  if (had_nan) {
    std::vector<double> host_score(static_cast<size_t>(this->num_data_));
    CopyFromCUDADeviceToHost<double>(host_score.data(), score, host_score.size(), __FILE__, __LINE__);
    return AveragePrecisionMetric::Eval(host_score.data(), objective);
  }
  return std::vector<double>(1, val);
}

CUDAAucMuMetric::CUDAAucMuMetric(const Config& config) : CUDAMetricInterface<AucMuMetric>(config) {}

void CUDAAucMuMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<AucMuMetric>::Init(metadata, num_data);
  if (num_data > 0) {
    cuda_sorted_data_idx_.ResizeDiscard(static_cast<size_t>(num_data));
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_sorted_data_idx_.RawData(), this->sorted_data_idx_.data(),
        static_cast<size_t>(num_data), __FILE__, __LINE__);
  }
  if (this->num_class_ > 0) {
    cuda_curr_v_.ResizeDiscard(static_cast<size_t>(this->num_class_));
  }
}

std::vector<double> CUDAAucMuMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  if (this->num_class_ < 2) {
    return std::vector<double>(1, 0.0);
  }
  std::vector<double> curr_v(static_cast<size_t>(this->num_class_), 0.0);
  double ans = 0.0;
  data_size_t i_start = 0;
  for (int i = 0; i < this->num_class_; ++i) {
    data_size_t j_start = i_start + this->class_sizes_[i];
    for (int j = i + 1; j < this->num_class_; ++j) {
      const data_size_t n_i = this->class_sizes_[i];
      const data_size_t n_j = this->class_sizes_[j];
      const data_size_t total = n_i + n_j;
      const bool zero_w_class = (this->weights_ != nullptr) &&
                                (this->class_data_weights_[i] <= 0.0 || this->class_data_weights_[j] <= 0.0);
      if (n_i == 0 || n_j == 0 || zero_w_class) {
        // Match CPU AucMuMetric division behavior (0/0 -> NaN) if a class is empty or zero-weight.
        ans += std::numeric_limits<double>::quiet_NaN();
        j_start += n_j;
        continue;
      }
      for (int k = 0; k < this->num_class_; ++k) {
        curr_v[static_cast<size_t>(k)] = this->class_weights_[i][k] - this->class_weights_[j][k];
      }
      const double t1 = curr_v[static_cast<size_t>(i)] - curr_v[static_cast<size_t>(j)];
      CopyFromHostToCUDADevice<double>(cuda_curr_v_.RawData(), curr_v.data(),
                                       static_cast<size_t>(this->num_class_), __FILE__, __LINE__);
      if (cuda_pair_scores_.Size() < static_cast<size_t>(total)) {
        cuda_pair_scores_.ResizeDiscard(static_cast<size_t>(total));
        cuda_pair_labels_.ResizeDiscard(static_cast<size_t>(total));
      }
      // Resize pair_weights independently so unweighted -> weighted reinitialization always allocates it.
      if (this->cuda_weights_ != nullptr && cuda_pair_weights_.Size() < static_cast<size_t>(total)) {
        cuda_pair_weights_.ResizeDiscard(static_cast<size_t>(total));
      }
      const int blocks = std::min(1024, CUDABlockCount(total, kBinRankBlock));
      ComputeAucMuPairScoresKernel<<<blocks, kBinRankBlock>>>(
          score, this->cuda_weights_, cuda_sorted_data_idx_.RawDataReadOnly(), cuda_curr_v_.RawDataReadOnly(),
          t1, this->num_data_, this->num_class_,
          i_start, n_i, j_start, n_j,
          cuda_pair_scores_.RawData(), cuda_pair_labels_.RawData(),
          this->cuda_weights_ != nullptr ? cuda_pair_weights_.RawData() : nullptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      bool had_nonfinite = false;
      const double pair_auc = workspace_.EvalAucMuPair(
          cuda_pair_scores_.RawDataReadOnly(), cuda_pair_labels_.RawDataReadOnly(),
          this->cuda_weights_ != nullptr ? cuda_pair_weights_.RawDataReadOnly() : nullptr,
          total, nullptr, &had_nonfinite);
      if (had_nonfinite) {
        std::vector<double> host_score(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
        CopyFromCUDADeviceToHost<double>(host_score.data(), score, host_score.size(), __FILE__, __LINE__);
        return AucMuMetric::Eval(host_score.data(), objective);
      }
      ans += pair_auc;
      j_start += n_j;
    }
    i_start += this->class_sizes_[i];
  }
  ans = (2.0 * ans / this->num_class_) / (this->num_class_ - 1);
  return std::vector<double>(1, ans);
}

}  // namespace Falcata

#endif  // USE_CUDA
