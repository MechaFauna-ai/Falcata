/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_rank_metric.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/utils/common.h>

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kRankSmallQueryMax = 1024;
constexpr int kRankBlock = 256;

__device__ __forceinline__ uint64_t RankScoreToDescKey(double val) {
  if (val == 0.0) val = 0.0;
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(val));
  const uint64_t asc = (bits >> 63) ? ~bits : (bits ^ (1ULL << 63));
  return ~asc;
}

// 1-block-per-query shared-memory bitonic sort for queries with <= 1024 documents.
// Breaks exact score ties by ascending local index (matching stable descending sort on CPU).
// Writes per-query weighted NDCG[k] deterministically (zero floating-point atomicAdd).
__global__ void NDCGSmallQueriesKernel(const double* __restrict__ scores,
                                       const label_t* __restrict__ labels,
                                       const data_size_t* __restrict__ query_boundaries,
                                       const label_t* __restrict__ query_weights,
                                       const data_size_t* __restrict__ small_queries,
                                       const data_size_t num_small,
                                       const data_size_t* __restrict__ eval_at,
                                       const int num_eval_at,
                                       const double* __restrict__ label_gain,
                                       const int label_gain_size,
                                       const double* __restrict__ discounts,
                                       const int discounts_size,
                                       const double* __restrict__ inv_max_dcgs,
                                       double* __restrict__ out_per_query,
                                       int* __restrict__ nan_flag) {
  const data_size_t sq = static_cast<data_size_t>(blockIdx.x);
  if (sq >= num_small) return;
  const data_size_t q = small_queries[sq];
  const data_size_t q_begin = query_boundaries[q];
  const data_size_t q_end = query_boundaries[q + 1];
  const int cnt = static_cast<int>(q_end - q_begin);
  const double qw = (query_weights != nullptr) ? static_cast<double>(query_weights[q]) : 1.0;

  if (cnt <= 0) {
    if (threadIdx.x == 0) {
      for (int k = 0; k < num_eval_at; ++k) {
        out_per_query[static_cast<size_t>(q) * static_cast<size_t>(num_eval_at) + static_cast<size_t>(k)] = 0.0;
      }
    }
    return;
  }

  int pow2 = 1;
  while (pow2 < cnt) pow2 <<= 1;

  __shared__ double s_score[kRankSmallQueryMax];
  __shared__ int s_idx[kRankSmallQueryMax];

  for (int i = threadIdx.x; i < pow2; i += blockDim.x) {
    if (i < cnt) {
      const double sc = scores[q_begin + i];
      if (isnan(sc)) atomicExch(nan_flag, 1);
      s_score[i] = sc;
      s_idx[i] = i;
    } else {
      s_score[i] = -INFINITY;
      s_idx[i] = kRankSmallQueryMax + i;
    }
  }
  __syncthreads();

  for (int k = 2; k <= pow2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < pow2; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const bool ascending_dir = ((i & k) == 0);
          const double si = s_score[i];
          const double sj = s_score[ixj];
          const int ii = s_idx[i];
          const int ij = s_idx[ixj];
          // Desired final order for ascending_dir: higher score first; tie -> smaller idx first.
          const bool i_after_j = (si < sj) || (si == sj && ii > ij);
          const bool swap_needed = ascending_dir ? i_after_j : !i_after_j;
          if (swap_needed) {
            s_score[i] = sj;
            s_score[ixj] = si;
            s_idx[i] = ij;
            s_idx[ixj] = ii;
          }
        }
      }
      __syncthreads();
    }
  }

  if (threadIdx.x == 0) {
    double cur_dcg = 0.0;
    int eval_ptr = 0;
    const size_t base_q = static_cast<size_t>(q) * static_cast<size_t>(num_eval_at);
    const data_size_t max_k = eval_at[num_eval_at - 1];
    const int limit = (static_cast<int>(max_k) < cnt) ? static_cast<int>(max_k) : cnt;
    for (int pos = 0; pos < limit; ++pos) {
      const int orig = s_idx[pos];
      const int lbl = static_cast<int>(labels[q_begin + orig]);
      if (lbl > 0 && lbl < label_gain_size && pos < discounts_size) {
        cur_dcg += label_gain[lbl] * discounts[pos];
      }
      while (eval_ptr < num_eval_at && static_cast<int>(eval_at[eval_ptr]) == pos + 1) {
        const double inv_max = inv_max_dcgs[base_q + static_cast<size_t>(eval_ptr)];
        const double ndcg = (inv_max <= 0.0) ? 1.0 : (cur_dcg * inv_max);
        out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ndcg;
        ++eval_ptr;
      }
    }
    while (eval_ptr < num_eval_at) {
      const double inv_max = inv_max_dcgs[base_q + static_cast<size_t>(eval_ptr)];
      const double ndcg = (inv_max <= 0.0) ? 1.0 : (cur_dcg * inv_max);
      out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ndcg;
      ++eval_ptr;
    }
  }
}

__global__ void BuildLargeQueryKeysKernel(const double* __restrict__ scores,
                                          const data_size_t q_begin,
                                          const data_size_t cnt,
                                          uint64_t* __restrict__ keys_out,
                                          uint32_t* __restrict__ idx_out,
                                          int* __restrict__ nan_flag) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = gid; i < static_cast<int64_t>(cnt); i += stride) {
    const double sc = scores[q_begin + i];
    if (isnan(sc)) atomicExch(nan_flag, 1);
    keys_out[i] = RankScoreToDescKey(sc);
    idx_out[i] = static_cast<uint32_t>(i);
  }
}

__global__ void NDCGLargeQueryAccumKernel(const uint32_t* __restrict__ sorted_idx,
                                          const label_t* __restrict__ labels,
                                          const data_size_t q_begin,
                                          const data_size_t cnt,
                                          const data_size_t q,
                                          const double qw,
                                          const data_size_t* __restrict__ eval_at,
                                          const int num_eval_at,
                                          const double* __restrict__ label_gain,
                                          const int label_gain_size,
                                          const double* __restrict__ discounts,
                                          const int discounts_size,
                                          const double* __restrict__ inv_max_dcgs,
                                          double* __restrict__ out_per_query) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  double cur_dcg = 0.0;
  int eval_ptr = 0;
  const size_t base_q = static_cast<size_t>(q) * static_cast<size_t>(num_eval_at);
  const data_size_t max_k = eval_at[num_eval_at - 1];
  const data_size_t limit = (max_k < cnt) ? max_k : cnt;
  for (data_size_t pos = 0; pos < limit; ++pos) {
    const uint32_t orig = sorted_idx[pos];
    const int lbl = static_cast<int>(labels[q_begin + orig]);
    if (lbl > 0 && lbl < label_gain_size && pos < discounts_size) {
      cur_dcg += label_gain[lbl] * discounts[pos];
    }
    while (eval_ptr < num_eval_at && eval_at[eval_ptr] == pos + 1) {
      const double inv_max = inv_max_dcgs[base_q + static_cast<size_t>(eval_ptr)];
      const double ndcg = (inv_max <= 0.0) ? 1.0 : (cur_dcg * inv_max);
      out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ndcg;
      ++eval_ptr;
    }
  }
  while (eval_ptr < num_eval_at) {
    const double inv_max = inv_max_dcgs[base_q + static_cast<size_t>(eval_ptr)];
    const double ndcg = (inv_max <= 0.0) ? 1.0 : (cur_dcg * inv_max);
    out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ndcg;
    ++eval_ptr;
  }
}

__global__ void MapSmallQueriesKernel(const double* __restrict__ scores,
                                      const label_t* __restrict__ labels,
                                      const data_size_t* __restrict__ query_boundaries,
                                      const label_t* __restrict__ query_weights,
                                      const data_size_t* __restrict__ query_num_pos,
                                      const data_size_t* __restrict__ small_queries,
                                      const data_size_t num_small,
                                      const data_size_t* __restrict__ eval_at,
                                      const int num_eval_at,
                                      double* __restrict__ out_per_query,
                                      int* __restrict__ nan_flag) {
  const data_size_t sq = static_cast<data_size_t>(blockIdx.x);
  if (sq >= num_small) return;
  const data_size_t q = small_queries[sq];
  const data_size_t q_begin = query_boundaries[q];
  const data_size_t q_end = query_boundaries[q + 1];
  const int cnt = static_cast<int>(q_end - q_begin);
  const double qw = (query_weights != nullptr) ? static_cast<double>(query_weights[q]) : 1.0;
  const data_size_t npos = query_num_pos[q];
  const size_t base_q = static_cast<size_t>(q) * static_cast<size_t>(num_eval_at);

  if (cnt <= 0) {
    if (threadIdx.x == 0) {
      for (int k = 0; k < num_eval_at; ++k) {
        out_per_query[base_q + static_cast<size_t>(k)] = 0.0;
      }
    }
    return;
  }

  int pow2 = 1;
  while (pow2 < cnt) pow2 <<= 1;

  __shared__ double s_score[kRankSmallQueryMax];
  __shared__ int s_idx[kRankSmallQueryMax];

  for (int i = threadIdx.x; i < pow2; i += blockDim.x) {
    if (i < cnt) {
      const double sc = scores[q_begin + i];
      if (isnan(sc)) atomicExch(nan_flag, 1);
      s_score[i] = sc;
      s_idx[i] = i;
    } else {
      s_score[i] = -INFINITY;
      s_idx[i] = kRankSmallQueryMax + i;
    }
  }
  __syncthreads();

  for (int k = 2; k <= pow2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < pow2; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const bool ascending_dir = ((i & k) == 0);
          const double si = s_score[i];
          const double sj = s_score[ixj];
          const int ii = s_idx[i];
          const int ij = s_idx[ixj];
          const bool i_after_j = (si < sj) || (si == sj && ii > ij);
          const bool swap_needed = ascending_dir ? i_after_j : !i_after_j;
          if (swap_needed) {
            s_score[i] = sj;
            s_score[ixj] = si;
            s_idx[i] = ij;
            s_idx[ixj] = ii;
          }
        }
      }
      __syncthreads();
    }
  }

  if (threadIdx.x == 0) {
    if (npos <= 0) {
      for (int k = 0; k < num_eval_at; ++k) {
        out_per_query[base_q + static_cast<size_t>(k)] = qw * 1.0;
      }
      return;
    }
    data_size_t hits = 0;
    double sum_prec = 0.0;
    int eval_ptr = 0;
    const data_size_t max_k = eval_at[num_eval_at - 1];
    const int limit = (static_cast<int>(max_k) < cnt) ? static_cast<int>(max_k) : cnt;
    for (int pos = 0; pos < limit; ++pos) {
      const int orig = s_idx[pos];
      if (labels[q_begin + orig] >= static_cast<label_t>(0.5f)) {
        ++hits;
        sum_prec += static_cast<double>(hits) / static_cast<double>(pos + 1);
      }
      while (eval_ptr < num_eval_at && static_cast<int>(eval_at[eval_ptr]) == pos + 1) {
        const data_size_t denom = (eval_at[eval_ptr] < npos) ? eval_at[eval_ptr] : npos;
        const double ap = (denom > 0) ? (sum_prec / static_cast<double>(denom)) : 1.0;
        out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ap;
        ++eval_ptr;
      }
    }
    while (eval_ptr < num_eval_at) {
      const data_size_t denom = (eval_at[eval_ptr] < npos) ? eval_at[eval_ptr] : npos;
      const double ap = (denom > 0) ? (sum_prec / static_cast<double>(denom)) : 1.0;
      out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ap;
      ++eval_ptr;
    }
  }
}

__global__ void MapLargeQueryAccumKernel(const uint32_t* __restrict__ sorted_idx,
                                         const label_t* __restrict__ labels,
                                         const data_size_t q_begin,
                                         const data_size_t cnt,
                                         const data_size_t q,
                                         const double qw,
                                         const data_size_t npos,
                                         const data_size_t* __restrict__ eval_at,
                                         const int num_eval_at,
                                         double* __restrict__ out_per_query) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const size_t base_q = static_cast<size_t>(q) * static_cast<size_t>(num_eval_at);
  if (npos <= 0) {
    for (int k = 0; k < num_eval_at; ++k) {
      out_per_query[base_q + static_cast<size_t>(k)] = qw * 1.0;
    }
    return;
  }
  data_size_t hits = 0;
  double sum_prec = 0.0;
  int eval_ptr = 0;
  const data_size_t max_k = eval_at[num_eval_at - 1];
  const data_size_t limit = (max_k < cnt) ? max_k : cnt;
  for (data_size_t pos = 0; pos < limit; ++pos) {
    const uint32_t orig = sorted_idx[pos];
    if (labels[q_begin + orig] >= static_cast<label_t>(0.5f)) {
      ++hits;
      sum_prec += static_cast<double>(hits) / static_cast<double>(pos + 1);
    }
    while (eval_ptr < num_eval_at && eval_at[eval_ptr] == pos + 1) {
      const data_size_t denom = (eval_at[eval_ptr] < npos) ? eval_at[eval_ptr] : npos;
      const double ap = (denom > 0) ? (sum_prec / static_cast<double>(denom)) : 1.0;
      out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ap;
      ++eval_ptr;
    }
  }
  while (eval_ptr < num_eval_at) {
    const data_size_t denom = (eval_at[eval_ptr] < npos) ? eval_at[eval_ptr] : npos;
    const double ap = (denom > 0) ? (sum_prec / static_cast<double>(denom)) : 1.0;
    out_per_query[base_q + static_cast<size_t>(eval_ptr)] = qw * ap;
    ++eval_ptr;
  }
}

// Fixed-order deterministic reduction across queries (1 block per eval_at cutoff).
// Guarantees bit-identical outputs across repeated evaluations of identical scores.
__global__ void DeterministicQuerySumKernel(const double* __restrict__ per_query,
                                            const data_size_t num_queries,
                                            const int num_eval_at,
                                            double* __restrict__ out_sums) {
  const int k = static_cast<int>(blockIdx.x);
  if (k >= num_eval_at) return;
  double local_sum = 0.0;
  for (int64_t q = threadIdx.x; q < static_cast<int64_t>(num_queries); q += blockDim.x) {
    local_sum += per_query[static_cast<size_t>(q) * static_cast<size_t>(num_eval_at) + static_cast<size_t>(k)];
  }
  __shared__ double s_buf[32];
  const double total = ShuffleReduceSum<double>(local_sum, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    out_sums[k] = total;
  }
}

}  // namespace

// ---- CUDANDCGMetric ----

CUDANDCGMetric::CUDANDCGMetric(const Config& config) : CUDAMetricInterface<NDCGMetric>(config) {}

void CUDANDCGMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<NDCGMetric>::Init(metadata, num_data);
  num_eval_at_ = static_cast<int>(this->eval_at_.size());
  max_eval_at_ = num_eval_at_ > 0 ? static_cast<int>(this->eval_at_.back()) : 0;

  if (this->num_queries_ > 0) {
    cuda_query_boundaries_.ResizeDiscard(static_cast<size_t>(this->num_queries_ + 1));
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_query_boundaries_.RawData(), this->query_boundaries_,
        static_cast<size_t>(this->num_queries_ + 1), __FILE__, __LINE__);
    if (this->query_weights_ != nullptr) {
      cuda_query_weights_.ResizeDiscard(static_cast<size_t>(this->num_queries_));
      CopyFromHostToCUDADevice<label_t>(
          cuda_query_weights_.RawData(), this->query_weights_,
          static_cast<size_t>(this->num_queries_), __FILE__, __LINE__);
    }
    inv_sum_query_weights_ = (this->query_weights_ != nullptr)
                                 ? (1.0 / this->sum_query_weights_)
                                 : (1.0 / static_cast<double>(this->num_queries_));
  } else {
    inv_sum_query_weights_ = 0.0;
  }

  if (num_eval_at_ > 0) {
    cuda_eval_at_.ResizeDiscard(static_cast<size_t>(num_eval_at_));
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_eval_at_.RawData(), this->eval_at_.data(), static_cast<size_t>(num_eval_at_), __FILE__, __LINE__);
    cuda_sum_out_.ResizeDiscard(static_cast<size_t>(num_eval_at_));
  }
  if (this->num_queries_ > 0 && num_eval_at_ > 0) {
    cuda_per_query_metric_.ResizeDiscard(static_cast<size_t>(this->num_queries_) * static_cast<size_t>(num_eval_at_));
  }

  // Query the exact active label_gain table from DCGCalculator (works for both default and custom label_gain).
  int max_label = 0;
  for (data_size_t i = 0; i < num_data; ++i) {
    const int l = static_cast<int>(this->label_[i]);
    if (l > max_label) max_label = l;
  }
  const int lg_size = std::max(max_label + 1, 32);
  std::vector<double> host_lg(static_cast<size_t>(lg_size), 0.0);
  const std::vector<data_size_t> k_one = {1};
  std::vector<double> tmp_dcg(1, 0.0);
  for (int l = 0; l < lg_size; ++l) {
    const label_t lbl = static_cast<label_t>(l);
    DCGCalculator::CalMaxDCG(k_one, &lbl, 1, &tmp_dcg);
    host_lg[static_cast<size_t>(l)] = tmp_dcg[0];
  }
  cuda_label_gain_.ResizeDiscard(host_lg.size());
  CopyFromHostToCUDADevice<double>(cuda_label_gain_.RawData(), host_lg.data(), host_lg.size(), __FILE__, __LINE__);

  data_size_t max_q_len = 0;
  std::vector<data_size_t> small_q;
  large_queries_.clear();
  for (data_size_t q = 0; q < this->num_queries_; ++q) {
    const data_size_t cnt = this->query_boundaries_[q + 1] - this->query_boundaries_[q];
    if (cnt > max_q_len) max_q_len = cnt;
    if (cnt <= kRankSmallQueryMax) {
      small_q.push_back(q);
    } else {
      large_queries_.push_back(q);
    }
  }
  const int disc_size = std::max(1, std::min<int>(max_eval_at_, static_cast<int>(max_q_len)));
  std::vector<double> host_disc(static_cast<size_t>(disc_size), 0.0);
  for (int pos = 0; pos < disc_size; ++pos) {
    host_disc[static_cast<size_t>(pos)] = DCGCalculator::GetDiscount(pos);
  }
  cuda_discounts_.ResizeDiscard(host_disc.size());
  CopyFromHostToCUDADevice<double>(cuda_discounts_.RawData(), host_disc.data(), host_disc.size(), __FILE__, __LINE__);

  if (this->num_queries_ > 0 && num_eval_at_ > 0) {
    cuda_inv_max_dcgs_.ResizeDiscard(this->inverse_max_dcgs_.size());
    CopyFromHostToCUDADevice<double>(cuda_inv_max_dcgs_.RawData(), this->inverse_max_dcgs_.data(),
                                     this->inverse_max_dcgs_.size(), __FILE__, __LINE__);
  }

  if (!small_q.empty()) {
    cuda_small_queries_.ResizeDiscard(small_q.size());
    CopyFromHostToCUDADevice<data_size_t>(cuda_small_queries_.RawData(), small_q.data(), small_q.size(),
                                          __FILE__, __LINE__);
  } else {
    cuda_small_queries_.Clear();
  }
  cuda_nan_flag_.ResizeDiscard(1);
}

std::vector<double> CUDANDCGMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  if (this->num_queries_ <= 0 || num_eval_at_ <= 0) {
    return std::vector<double>(static_cast<size_t>(num_eval_at_), 0.0);
  }
  SetCUDAMemory<int>(cuda_nan_flag_.RawData(), 0, 1, __FILE__, __LINE__);

  const data_size_t num_small = static_cast<data_size_t>(cuda_small_queries_.Size());
  if (num_small > 0) {
    NDCGSmallQueriesKernel<<<static_cast<int>(num_small), kRankBlock>>>(
        score, this->cuda_labels_, cuda_query_boundaries_.RawDataReadOnly(),
        this->query_weights_ != nullptr ? cuda_query_weights_.RawDataReadOnly() : nullptr,
        cuda_small_queries_.RawDataReadOnly(), num_small,
        cuda_eval_at_.RawDataReadOnly(), num_eval_at_,
        cuda_label_gain_.RawDataReadOnly(), static_cast<int>(cuda_label_gain_.Size()),
        cuda_discounts_.RawDataReadOnly(), static_cast<int>(cuda_discounts_.Size()),
        cuda_inv_max_dcgs_.RawDataReadOnly(),
        cuda_per_query_metric_.RawData(), cuda_nan_flag_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  for (const data_size_t q : large_queries_) {
    const data_size_t q_begin = this->query_boundaries_[q];
    const data_size_t cnt = this->query_boundaries_[q + 1] - q_begin;
    const double qw = (this->query_weights_ != nullptr) ? static_cast<double>(this->query_weights_[q]) : 1.0;
    if (large_keys_in_.Size() < static_cast<size_t>(cnt)) {
      large_keys_in_.ResizeDiscard(static_cast<size_t>(cnt));
      large_keys_out_.ResizeDiscard(static_cast<size_t>(cnt));
      large_idx_in_.ResizeDiscard(static_cast<size_t>(cnt));
      large_idx_out_.ResizeDiscard(static_cast<size_t>(cnt));
    }
    size_t req_temp = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, req_temp,
        large_keys_in_.RawDataReadOnly(), large_keys_out_.RawData(),
        large_idx_in_.RawDataReadOnly(), large_idx_out_.RawData(),
        static_cast<int64_t>(cnt), 0, 64));
    if (req_temp > large_cub_temp_.Size()) {
      large_cub_temp_.ResizeDiscard(std::max<size_t>(req_temp, 1ULL));
    }
    const int blocks = std::min(1024, CUDABlockCount(cnt, kRankBlock));
    BuildLargeQueryKeysKernel<<<blocks, kRankBlock>>>(
        score, q_begin, cnt, large_keys_in_.RawData(), large_idx_in_.RawData(), cuda_nan_flag_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    size_t temp_bytes = large_cub_temp_.Size();
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        large_cub_temp_.RawData(), temp_bytes,
        large_keys_in_.RawDataReadOnly(), large_keys_out_.RawData(),
        large_idx_in_.RawDataReadOnly(), large_idx_out_.RawData(),
        static_cast<int64_t>(cnt), 0, 64));

    NDCGLargeQueryAccumKernel<<<1, 1>>>(
        large_idx_out_.RawDataReadOnly(), this->cuda_labels_, q_begin, cnt, q, qw,
        cuda_eval_at_.RawDataReadOnly(), num_eval_at_,
        cuda_label_gain_.RawDataReadOnly(), static_cast<int>(cuda_label_gain_.Size()),
        cuda_discounts_.RawDataReadOnly(), static_cast<int>(cuda_discounts_.Size()),
        cuda_inv_max_dcgs_.RawDataReadOnly(), cuda_per_query_metric_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  DeterministicQuerySumKernel<<<num_eval_at_, kRankBlock>>>(
      cuda_per_query_metric_.RawDataReadOnly(), this->num_queries_, num_eval_at_, cuda_sum_out_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int nan_host = 0;
  CopyFromCUDADeviceToHost<int>(&nan_host, cuda_nan_flag_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if (nan_host != 0) {
    std::vector<double> host_score(static_cast<size_t>(this->num_data_));
    CopyFromCUDADeviceToHost<double>(host_score.data(), score, host_score.size(), __FILE__, __LINE__);
    return NDCGMetric::Eval(host_score.data(), objective);
  }

  std::vector<double> res(static_cast<size_t>(num_eval_at_), 0.0);
  CopyFromCUDADeviceToHost<double>(res.data(), cuda_sum_out_.RawDataReadOnly(), res.size(), __FILE__, __LINE__);
  for (int k = 0; k < num_eval_at_; ++k) {
    res[static_cast<size_t>(k)] *= inv_sum_query_weights_;
  }
  return res;
}

// ---- CUDAMapMetric ----

CUDAMapMetric::CUDAMapMetric(const Config& config) : CUDAMetricInterface<MapMetric>(config) {}

void CUDAMapMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<MapMetric>::Init(metadata, num_data);
  num_eval_at_ = static_cast<int>(this->eval_at_.size());

  if (this->num_queries_ > 0) {
    cuda_query_boundaries_.ResizeDiscard(static_cast<size_t>(this->num_queries_ + 1));
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_query_boundaries_.RawData(), this->query_boundaries_,
        static_cast<size_t>(this->num_queries_ + 1), __FILE__, __LINE__);
    if (this->query_weights_ != nullptr) {
      cuda_query_weights_.ResizeDiscard(static_cast<size_t>(this->num_queries_));
      CopyFromHostToCUDADevice<label_t>(
          cuda_query_weights_.RawData(), this->query_weights_,
          static_cast<size_t>(this->num_queries_), __FILE__, __LINE__);
    }
    inv_sum_query_weights_ = (this->query_weights_ != nullptr)
                                 ? (1.0 / this->sum_query_weights_)
                                 : (1.0 / static_cast<double>(this->num_queries_));
  } else {
    inv_sum_query_weights_ = 0.0;
  }

  if (num_eval_at_ > 0) {
    cuda_eval_at_.ResizeDiscard(static_cast<size_t>(num_eval_at_));
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_eval_at_.RawData(), this->eval_at_.data(), static_cast<size_t>(num_eval_at_), __FILE__, __LINE__);
    cuda_sum_out_.ResizeDiscard(static_cast<size_t>(num_eval_at_));
  }
  if (this->num_queries_ > 0 && num_eval_at_ > 0) {
    cuda_per_query_metric_.ResizeDiscard(static_cast<size_t>(this->num_queries_) * static_cast<size_t>(num_eval_at_));
  }

  std::vector<data_size_t> host_npos(static_cast<size_t>(this->num_queries_), 0);
  std::vector<data_size_t> small_q;
  large_queries_.clear();
  for (data_size_t q = 0; q < this->num_queries_; ++q) {
    const data_size_t q_begin = this->query_boundaries_[q];
    const data_size_t q_end = this->query_boundaries_[q + 1];
    data_size_t npos = 0;
    for (data_size_t i = q_begin; i < q_end; ++i) {
      if (this->label_[i] >= static_cast<label_t>(0.5f)) {
        ++npos;
      }
    }
    host_npos[static_cast<size_t>(q)] = npos;
    if (q_end - q_begin <= kRankSmallQueryMax) {
      small_q.push_back(q);
    } else {
      large_queries_.push_back(q);
    }
  }
  if (this->num_queries_ > 0) {
    cuda_query_num_pos_.ResizeDiscard(host_npos.size());
    CopyFromHostToCUDADevice<data_size_t>(cuda_query_num_pos_.RawData(), host_npos.data(), host_npos.size(),
                                          __FILE__, __LINE__);
  }
  if (!small_q.empty()) {
    cuda_small_queries_.ResizeDiscard(small_q.size());
    CopyFromHostToCUDADevice<data_size_t>(cuda_small_queries_.RawData(), small_q.data(), small_q.size(),
                                          __FILE__, __LINE__);
  } else {
    cuda_small_queries_.Clear();
  }
  cuda_nan_flag_.ResizeDiscard(1);
}

std::vector<double> CUDAMapMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  if (this->num_queries_ <= 0 || num_eval_at_ <= 0) {
    return std::vector<double>(static_cast<size_t>(num_eval_at_), 0.0);
  }
  SetCUDAMemory<int>(cuda_nan_flag_.RawData(), 0, 1, __FILE__, __LINE__);

  const data_size_t num_small = static_cast<data_size_t>(cuda_small_queries_.Size());
  if (num_small > 0) {
    MapSmallQueriesKernel<<<static_cast<int>(num_small), kRankBlock>>>(
        score, this->cuda_labels_, cuda_query_boundaries_.RawDataReadOnly(),
        this->query_weights_ != nullptr ? cuda_query_weights_.RawDataReadOnly() : nullptr,
        cuda_query_num_pos_.RawDataReadOnly(),
        cuda_small_queries_.RawDataReadOnly(), num_small,
        cuda_eval_at_.RawDataReadOnly(), num_eval_at_,
        cuda_per_query_metric_.RawData(), cuda_nan_flag_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  for (const data_size_t q : large_queries_) {
    const data_size_t q_begin = this->query_boundaries_[q];
    const data_size_t cnt = this->query_boundaries_[q + 1] - q_begin;
    const double qw = (this->query_weights_ != nullptr) ? static_cast<double>(this->query_weights_[q]) : 1.0;
    data_size_t npos = 0;
    for (data_size_t i = q_begin; i < q_begin + cnt; ++i) {
      if (this->label_[i] >= static_cast<label_t>(0.5f)) ++npos;
    }
    if (large_keys_in_.Size() < static_cast<size_t>(cnt)) {
      large_keys_in_.ResizeDiscard(static_cast<size_t>(cnt));
      large_keys_out_.ResizeDiscard(static_cast<size_t>(cnt));
      large_idx_in_.ResizeDiscard(static_cast<size_t>(cnt));
      large_idx_out_.ResizeDiscard(static_cast<size_t>(cnt));
    }
    size_t req_temp = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, req_temp,
        large_keys_in_.RawDataReadOnly(), large_keys_out_.RawData(),
        large_idx_in_.RawDataReadOnly(), large_idx_out_.RawData(),
        static_cast<int64_t>(cnt), 0, 64));
    if (req_temp > large_cub_temp_.Size()) {
      large_cub_temp_.ResizeDiscard(std::max<size_t>(req_temp, 1ULL));
    }
    const int blocks = std::min(1024, CUDABlockCount(cnt, kRankBlock));
    BuildLargeQueryKeysKernel<<<blocks, kRankBlock>>>(
        score, q_begin, cnt, large_keys_in_.RawData(), large_idx_in_.RawData(), cuda_nan_flag_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    size_t temp_bytes = large_cub_temp_.Size();
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        large_cub_temp_.RawData(), temp_bytes,
        large_keys_in_.RawDataReadOnly(), large_keys_out_.RawData(),
        large_idx_in_.RawDataReadOnly(), large_idx_out_.RawData(),
        static_cast<int64_t>(cnt), 0, 64));

    MapLargeQueryAccumKernel<<<1, 1>>>(
        large_idx_out_.RawDataReadOnly(), this->cuda_labels_, q_begin, cnt, q, qw, npos,
        cuda_eval_at_.RawDataReadOnly(), num_eval_at_, cuda_per_query_metric_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  DeterministicQuerySumKernel<<<num_eval_at_, kRankBlock>>>(
      cuda_per_query_metric_.RawDataReadOnly(), this->num_queries_, num_eval_at_, cuda_sum_out_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int nan_host = 0;
  CopyFromCUDADeviceToHost<int>(&nan_host, cuda_nan_flag_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if (nan_host != 0) {
    std::vector<double> host_score(static_cast<size_t>(this->num_data_));
    CopyFromCUDADeviceToHost<double>(host_score.data(), score, host_score.size(), __FILE__, __LINE__);
    return MapMetric::Eval(host_score.data(), objective);
  }

  std::vector<double> res(static_cast<size_t>(num_eval_at_), 0.0);
  CopyFromCUDADeviceToHost<double>(res.data(), cuda_sum_out_.RawDataReadOnly(), res.size(), __FILE__, __LINE__);
  for (int k = 0; k < num_eval_at_; ++k) {
    res[static_cast<size_t>(k)] *= inv_sum_query_weights_;
  }
  return res;
}

}  // namespace Falcata

#endif  // USE_CUDA
