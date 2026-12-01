/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_rank_objective.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_random.hpp>
#include <random>
#include <algorithm>

namespace Falcata {

// Block dimension used by the deterministic LambdaRank gradient kernels.
// Always 1024 so that the per-slot work in Phase B scales with query size,
// and so Phase A's chunks of pair terms have a fixed compile-time size.
constexpr int DET_LAMBDARANK_BLOCK_DIM = 1024;

// The CPU objective's p_lambda for a pair: LambdarankNDCG::GetSigmoid, a lookup in the table ConstructSigmoidTable
// builds (copied to the device once per Init), with the same bounds, the same index computation and the same
// clamping, so every kernel takes the CPU's value rather than an exact exp().
__device__ __forceinline__ double LambdarankSigmoid(const LambdarankLambdaTables& tables, const double score) {
  if (score <= tables.min_sigmoid_input) {
    return tables.sigmoid_table[0];
  } else if (score >= tables.max_sigmoid_input) {
    return tables.sigmoid_table[tables.sigmoid_bins - 1];
  } else {
    return tables.sigmoid_table[static_cast<size_t>((score - tables.min_sigmoid_input) * tables.sigmoid_table_idx_factor)];
  }
}

// Exact pair-index decoding for LambdaRank: row r >= 0 starts at T(r) = (2 * s + r - 1) * r / 2, so with m = r + s >= 1
// and n = 2 * pair_index + s * (s - 1), m is the unique integer with m * (m - 1) <= n < m * (m + 1).
// For in-shared-memory queries (query_item_count <= 2048), n < 2^22 is exact in both int32 and float, and
// sqrtf(float(n)) + 0.5f lands within +/-1 of m, so one branchless integer adjustment is exact with zero FP64 ops.
__device__ __forceinline__ data_size_t DecodeLambdarankPairRow32(const data_size_t pair_index, const data_size_t s) {
  const int32_t n = 2 * static_cast<int32_t>(pair_index) + static_cast<int32_t>(s) * (static_cast<int32_t>(s) - 1);
  int32_t m = static_cast<int32_t>(sqrtf(static_cast<float>(n)) + 0.5f);
  m -= (m * (m - 1) > n);
  m += (m * (m + 1) <= n);
  return static_cast<data_size_t>(m - static_cast<int32_t>(s));
}

// General pair-index decoding for queries exceeding 2048 items: uses int64_t so s * (s - 1) never overflows, with FP32
// sqrtf initial guess and exact integer refinement (0-1 steps for queries up to ~4M items).
__device__ __forceinline__ data_size_t DecodeLambdarankPairRow64(const data_size_t pair_index, const data_size_t s) {
  const int64_t s64 = static_cast<int64_t>(s);
  const int64_t n = 2 * static_cast<int64_t>(pair_index) + s64 * (s64 - 1);
  int64_t m = static_cast<int64_t>(sqrtf(static_cast<float>(n)) + 0.5f);
  while (m * (m - 1) > n) {
    --m;
  }
  while (m * (m + 1) <= n) {
    ++m;
  }
  return static_cast<data_size_t>(m - s64);
}

template <bool MAX_ITEM_GREATER_THAN_1024>
__global__ void GetGradientsKernel_LambdarankNDCG(const double* cuda_scores, const label_t* cuda_labels, const data_size_t num_data,
  const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
  const bool norm, const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
  const LambdarankLambdaTables tables,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  __shared__ double shared_scores[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  __shared__ uint16_t shared_indices[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  __shared__ score_t shared_lambdas[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  __shared__ score_t shared_hessians[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  extern __shared__ double shared_label_gain[];
  static_assert(
      sizeof(score_t) > 4 ||
      sizeof(shared_scores) + sizeof(shared_indices) + sizeof(shared_lambdas) +
          sizeof(shared_hessians) + sizeof(double) + 1024 * sizeof(double) <= 49152,
      "LambdaRank kernel static + max dynamic shared_label_gain must fit 48 KB");
  const double* label_gain_ptr = nullptr;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += blockDim.x) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    __syncthreads();
    label_gain_ptr = shared_label_gain;
  } else {
    label_gain_ptr = cuda_label_gain;
  }
  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
    const data_size_t query_start = cuda_query_boundaries[query_index];
    const data_size_t query_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = query_end - query_start;
    // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
    // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
    if (query_item_count <= 0) {
      continue;
    }
    const double* cuda_scores_pointer = cuda_scores + query_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + query_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + query_start;
    const label_t* cuda_label_pointer = cuda_labels + query_start;
    if (threadIdx.x < query_item_count) {
      shared_scores[threadIdx.x] = cuda_scores_pointer[threadIdx.x];
      shared_indices[threadIdx.x] = static_cast<uint16_t>(threadIdx.x);
      shared_lambdas[threadIdx.x] = 0.0f;
      shared_hessians[threadIdx.x] = 0.0f;
    } else {
      shared_scores[threadIdx.x] = kMinScore;
      shared_indices[threadIdx.x] = static_cast<uint16_t>(threadIdx.x);
    }
    if (MAX_ITEM_GREATER_THAN_1024) {
      if (query_item_count > 1024) {
        const unsigned int threadIdx_x_plus_1024 = threadIdx.x + 1024;
        if (threadIdx_x_plus_1024 < query_item_count) {
          shared_scores[threadIdx_x_plus_1024] = cuda_scores_pointer[threadIdx_x_plus_1024];
          shared_indices[threadIdx_x_plus_1024] = static_cast<uint16_t>(threadIdx_x_plus_1024);
          shared_lambdas[threadIdx_x_plus_1024] = 0.0f;
          shared_hessians[threadIdx_x_plus_1024] = 0.0f;
        } else {
          shared_scores[threadIdx_x_plus_1024] = kMinScore;
          shared_indices[threadIdx_x_plus_1024] = static_cast<uint16_t>(threadIdx_x_plus_1024);
        }
      }
    }
    __syncthreads();
    if (MAX_ITEM_GREATER_THAN_1024) {
      if (query_item_count > 1024) {
        BitonicArgSort_2048<double, uint16_t, false, true>(shared_scores, shared_indices);
      } else {
        BitonicArgSort_1024<double, uint16_t, false, true>(shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
      }
    } else {
      BitonicArgSort_1024<double, uint16_t, false, true>(shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
    }
    __syncthreads();
    // get best and worst score
    const double best_score = shared_scores[shared_indices[0]];
    data_size_t worst_idx = query_item_count - 1;
    if (worst_idx > 0 && shared_scores[shared_indices[worst_idx]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = shared_scores[shared_indices[worst_idx]];
    __shared__ double sum_lambdas;
    if (threadIdx.x == 0) {
      sum_lambdas = 0.0f;
    }
    __syncthreads();
    // start accumulate lambdas by pairs that contain at least one document above truncation level
    const data_size_t num_items_i = min(query_item_count - 1, truncation_level);
    const data_size_t num_j_per_i = query_item_count - 1;
    const data_size_t s = num_j_per_i - num_items_i + 1;
    const data_size_t num_pairs = (num_j_per_i + s) * num_items_i / 2;
    double thread_sum_lambdas = 0.0f;
    for (data_size_t pair_index = static_cast<data_size_t>(threadIdx.x); pair_index < num_pairs; pair_index += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row_index = DecodeLambdarankPairRow32(pair_index, s);
      const data_size_t i = num_items_i - 1 - row_index;
      const data_size_t j = num_j_per_i - (pair_index - (2 * s + row_index - 1) * row_index / 2);
      if (cuda_label_pointer[shared_indices[i]] != cuda_label_pointer[shared_indices[j]] && shared_scores[shared_indices[j]] != kMinScore) {
        data_size_t high_rank, low_rank;
        if (cuda_label_pointer[shared_indices[i]] > cuda_label_pointer[shared_indices[j]]) {
          high_rank = i;
          low_rank = j;
        } else {
          high_rank = j;
          low_rank = i;
        }
        const data_size_t high = shared_indices[high_rank];
        const int high_label = static_cast<int>(cuda_label_pointer[high]);
        const double high_score = shared_scores[high];
        const double high_label_gain = label_gain_ptr[high_label];
        // pair discounts from the CPU's table (DCGCalculator::GetDiscount, also behind inverse_max_dcg): 1 / log2(2 + rank)
        const double high_discount = tables.discount[high_rank];
        const data_size_t low = shared_indices[low_rank];
        const int low_label = static_cast<int>(cuda_label_pointer[low]);
        const double low_score = shared_scores[low];
        const double low_label_gain = label_gain_ptr[low_label];
        const double low_discount = tables.discount[low_rank];

        const double delta_score = high_score - low_score;

        // get dcg gap
        const double dcg_gap = high_label_gain - low_label_gain;
        // get discount of this pair
        const double paired_discount = fabs(high_discount - low_discount);
        // get delta NDCG
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        // regular the delta_pair_NDCG by score distance
        if (norm && best_score != worst_score) {
          delta_pair_NDCG /= (0.01f + fabs(delta_score));
        }
        // calculate lambda for this pair
        double p_lambda = LambdarankSigmoid(tables, delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);
        // update
        p_lambda *= -sigmoid * delta_pair_NDCG;
        p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
        atomicAdd_block(shared_lambdas + low, -static_cast<score_t>(p_lambda));
        atomicAdd_block(shared_hessians + low, static_cast<score_t>(p_hessian));
        atomicAdd_block(shared_lambdas + high, static_cast<score_t>(p_lambda));
        atomicAdd_block(shared_hessians + high, static_cast<score_t>(p_hessian));
        // lambda is negative, so use minus to accumulate
        thread_sum_lambdas -= 2 * p_lambda;
      }
    }
    atomicAdd_block(&sum_lambdas, thread_sum_lambdas);
    __syncthreads();
    if (norm && sum_lambdas > 0) {
      const double norm_factor = log2(1 + sum_lambdas) / sum_lambdas;
      if (threadIdx.x < static_cast<unsigned int>(query_item_count)) {
        cuda_out_gradients_pointer[threadIdx.x] = static_cast<score_t>(shared_lambdas[threadIdx.x] * norm_factor);
        cuda_out_hessians_pointer[threadIdx.x] = static_cast<score_t>(shared_hessians[threadIdx.x] * norm_factor);
      }
      if (MAX_ITEM_GREATER_THAN_1024) {
        if (query_item_count > 1024) {
          const unsigned int threadIdx_x_plus_1024 = threadIdx.x + 1024;
          if (threadIdx_x_plus_1024 < static_cast<unsigned int>(query_item_count)) {
            cuda_out_gradients_pointer[threadIdx_x_plus_1024] = static_cast<score_t>(shared_lambdas[threadIdx_x_plus_1024] * norm_factor);
            cuda_out_hessians_pointer[threadIdx_x_plus_1024] = static_cast<score_t>(shared_hessians[threadIdx_x_plus_1024] * norm_factor);
          }
        }
      }
    } else {
      if (threadIdx.x < static_cast<unsigned int>(query_item_count)) {
        cuda_out_gradients_pointer[threadIdx.x] = static_cast<score_t>(shared_lambdas[threadIdx.x]);
        cuda_out_hessians_pointer[threadIdx.x] = static_cast<score_t>(shared_hessians[threadIdx.x]);
      }
      if (MAX_ITEM_GREATER_THAN_1024) {
        if (query_item_count > 1024) {
          const unsigned int threadIdx_x_plus_1024 = threadIdx.x + 1024;
          if (threadIdx_x_plus_1024 < static_cast<unsigned int>(query_item_count)) {
            cuda_out_gradients_pointer[threadIdx_x_plus_1024] = static_cast<score_t>(shared_lambdas[threadIdx_x_plus_1024]);
            cuda_out_hessians_pointer[threadIdx_x_plus_1024] = static_cast<score_t>(shared_hessians[threadIdx_x_plus_1024]);
          }
        }
      }
    }
    __syncthreads();
  }
}

__global__ void GetGradientsKernel_LambdarankNDCG_Sorted(
  const double* cuda_scores, const int* cuda_item_indices_buffer, const label_t* cuda_labels, const data_size_t num_data,
  const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
  const bool norm, const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
  const LambdarankLambdaTables tables,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  extern __shared__ double shared_label_gain[];
  const double* label_gain_ptr = nullptr;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += blockDim.x) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    __syncthreads();
    label_gain_ptr = shared_label_gain;
  } else {
    label_gain_ptr = cuda_label_gain;
  }
  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
    const data_size_t query_start = cuda_query_boundaries[query_index];
    const data_size_t query_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = query_end - query_start;
    // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
    // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
    if (query_item_count <= 0) {
      continue;
    }
    const double* cuda_scores_pointer = cuda_scores + query_start;
    const int* cuda_item_indices_buffer_pointer = cuda_item_indices_buffer + query_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + query_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + query_start;
    const label_t* cuda_label_pointer = cuda_labels + query_start;
    // get best and worst score
    const double best_score = cuda_scores_pointer[cuda_item_indices_buffer_pointer[0]];
    data_size_t worst_idx = query_item_count - 1;
    if (worst_idx > 0 && cuda_scores_pointer[cuda_item_indices_buffer_pointer[worst_idx]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = cuda_scores_pointer[cuda_item_indices_buffer_pointer[worst_idx]];
    __shared__ double sum_lambdas;
    if (threadIdx.x == 0) {
      sum_lambdas = 0.0f;
    }
    for (int item_index = static_cast<int>(threadIdx.x); item_index < query_item_count; item_index += static_cast<int>(blockDim.x)) {
      cuda_out_gradients_pointer[item_index] = 0.0f;
      cuda_out_hessians_pointer[item_index] = 0.0f;
    }
    __syncthreads();
    // start accumulate lambdas by pairs that contain at least one document above truncation level
    const data_size_t num_items_i = min(query_item_count - 1, truncation_level);
    const data_size_t num_j_per_i = query_item_count - 1;
    const data_size_t s = num_j_per_i - num_items_i + 1;
    const data_size_t num_pairs = (num_j_per_i + s) * num_items_i / 2;
    double thread_sum_lambdas = 0.0f;
    for (data_size_t pair_index = static_cast<data_size_t>(threadIdx.x); pair_index < num_pairs; pair_index += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row_index = DecodeLambdarankPairRow64(pair_index, s);
      const data_size_t i = num_items_i - 1 - row_index;
      const data_size_t j = num_j_per_i - (pair_index - (2 * s + row_index - 1) * row_index / 2);
      if (j > i) {
        // skip pairs with the same labels
        if (cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] != cuda_label_pointer[cuda_item_indices_buffer_pointer[j]] && cuda_scores_pointer[cuda_item_indices_buffer_pointer[j]] != kMinScore) {
          data_size_t high_rank, low_rank;
          if (cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] > cuda_label_pointer[cuda_item_indices_buffer_pointer[j]]) {
            high_rank = i;
            low_rank = j;
          } else {
            high_rank = j;
            low_rank = i;
          }
          const data_size_t high = cuda_item_indices_buffer_pointer[high_rank];
          const int high_label = static_cast<int>(cuda_label_pointer[high]);
          const double high_score = cuda_scores_pointer[high];
          const double high_label_gain = label_gain_ptr[high_label];
          const double high_discount = tables.discount[high_rank];
          const data_size_t low = cuda_item_indices_buffer_pointer[low_rank];
          const int low_label = static_cast<int>(cuda_label_pointer[low]);
          const double low_score = cuda_scores_pointer[low];
          const double low_label_gain = label_gain_ptr[low_label];
          const double low_discount = tables.discount[low_rank];

          const double delta_score = high_score - low_score;

          // get dcg gap
          const double dcg_gap = high_label_gain - low_label_gain;
          // get discount of this pair
          const double paired_discount = fabs(high_discount - low_discount);
          // get delta NDCG
          double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
          // regular the delta_pair_NDCG by score distance
          if (norm && best_score != worst_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
          // calculate lambda for this pair
          double p_lambda = LambdarankSigmoid(tables, delta_score);
          double p_hessian = p_lambda * (1.0f - p_lambda);
          // update
          p_lambda *= -sigmoid * delta_pair_NDCG;
          p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
          atomicAdd_block(cuda_out_gradients_pointer + low, -static_cast<score_t>(p_lambda));
          atomicAdd_block(cuda_out_hessians_pointer + low, static_cast<score_t>(p_hessian));
          atomicAdd_block(cuda_out_gradients_pointer + high, static_cast<score_t>(p_lambda));
          atomicAdd_block(cuda_out_hessians_pointer + high, static_cast<score_t>(p_hessian));
          // lambda is negative, so use minus to accumulate
          thread_sum_lambdas -= 2 * p_lambda;
        }
      }
    }
    atomicAdd_block(&sum_lambdas, thread_sum_lambdas);
    __syncthreads();
    if (norm && sum_lambdas > 0) {
      const double norm_factor = log2(1 + sum_lambdas) / sum_lambdas;
      for (int item_index = static_cast<int>(threadIdx.x); item_index < query_item_count; item_index += static_cast<int>(blockDim.x)) {
        cuda_out_gradients_pointer[item_index] *= norm_factor;
        cuda_out_hessians_pointer[item_index] *= norm_factor;
      }
    }
    __syncthreads();
  }
}

// Deterministic counterpart of GetGradientsKernel_LambdarankNDCG.
//
// The non-deterministic kernel scatters per-pair gradient/hessian
// contributions into shared_lambdas/shared_hessians via atomicAdd_block.
// Different runs interleave those atomics in different orders, and because
// floating-point addition is non-associative the final per-slot sums (and
// therefore the boosted tree) are not bit-identical run to run.
//
// This variant produces bit-identical output by:
//   1. Computing sum_lambdas in the CPU's sequential pair order (Phase A), so
//      the norm factor is the CPU's to the bit.
//   2. Parallelizing over output slots: each thread is responsible for one
//      slot's gradient/hessian. For slot s with rank r in the descending sort,
//      the only pairs touching s are (i, r) for i < r and (r, j) for j > r;
//      the thread iterates these in (i, r)-then-(r, j) order, which mirrors
//      CPU's flat (i, j) iteration order for slot s's contributions.
//      Accumulation uses a score_t (float) variable, matching CPU's per-slot
//      precision. No atomics; the accumulation order is fixed by the loop.
template <bool MAX_ITEM_GREATER_THAN_1024>
__global__ void GetGradientsKernel_LambdarankNDCG_Deterministic(
    const double* cuda_scores, const label_t* cuda_labels, const data_size_t /*num_data*/,
    const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
    const bool norm, const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
    const LambdarankLambdaTables tables,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  __shared__ double shared_pair_terms[DET_LAMBDARANK_BLOCK_DIM];
  __shared__ double shared_scores[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  __shared__ uint16_t shared_indices[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  // Inverse permutation: shared_inverse_indices[shared_indices[r]] == r.
  // Lets each thread look up its slot's rank in O(1) so Phase B can
  // restrict its work to the pairs that actually touch the slot.
  __shared__ uint16_t shared_inverse_indices[MAX_ITEM_GREATER_THAN_1024 ? 2048 : 1024];
  extern __shared__ double shared_label_gain[];
  __shared__ double shared_sum_lambdas;

  const double* label_gain_ptr = nullptr;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += blockDim.x) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    __syncthreads();
    label_gain_ptr = shared_label_gain;
  } else {
    label_gain_ptr = cuda_label_gain;
  }

  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
    const data_size_t query_start = cuda_query_boundaries[query_index];
    const data_size_t query_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = query_end - query_start;
    // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
    // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
    if (query_item_count <= 0) {
      continue;
    }
    const double* cuda_scores_pointer = cuda_scores + query_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + query_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + query_start;
    const label_t* cuda_label_pointer = cuda_labels + query_start;

    // Load scores into shared memory and pad with kMinScore.
    if (threadIdx.x < query_item_count) {
      shared_scores[threadIdx.x] = cuda_scores_pointer[threadIdx.x];
    } else if (threadIdx.x < (MAX_ITEM_GREATER_THAN_1024 ? 2048u : 1024u)) {
      shared_scores[threadIdx.x] = kMinScore;
    }
    if (threadIdx.x < (MAX_ITEM_GREATER_THAN_1024 ? 2048u : 1024u)) {
      shared_indices[threadIdx.x] = static_cast<uint16_t>(threadIdx.x);
    }
    if (MAX_ITEM_GREATER_THAN_1024) {
      const unsigned int t1024 = threadIdx.x + 1024;
      if (t1024 < query_item_count) {
        shared_scores[t1024] = cuda_scores_pointer[t1024];
      } else if (t1024 < 2048u) {
        shared_scores[t1024] = kMinScore;
      }
      if (t1024 < 2048u) {
        shared_indices[t1024] = static_cast<uint16_t>(t1024);
      }
    }
    __syncthreads();

    if (MAX_ITEM_GREATER_THAN_1024) {
      if (query_item_count > 1024) {
        BitonicArgSort_2048<double, uint16_t, false, true>(shared_scores, shared_indices);
      } else {
        BitonicArgSort_1024<double, uint16_t, false, true>(shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
      }
    } else {
      BitonicArgSort_1024<double, uint16_t, false, true>(shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
    }
    __syncthreads();

    // Build inverse permutation so each slot can look up its rank in O(1).
    if (threadIdx.x < query_item_count) {
      shared_inverse_indices[shared_indices[threadIdx.x]] = static_cast<uint16_t>(threadIdx.x);
    }
    if (MAX_ITEM_GREATER_THAN_1024) {
      const unsigned int t1024 = threadIdx.x + 1024;
      if (t1024 < query_item_count) {
        shared_inverse_indices[shared_indices[t1024]] = static_cast<uint16_t>(t1024);
      }
    }
    __syncthreads();

    const double best_score = shared_scores[shared_indices[0]];
    data_size_t worst_idx = query_item_count - 1;
    if (worst_idx > 0 && shared_scores[shared_indices[worst_idx]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = shared_scores[shared_indices[worst_idx]];

    const data_size_t num_items_i = min(query_item_count - 1, truncation_level);

    // Phase A: sum_lambdas, the norm factor's denominator, added in the CPU's order -- pairs (i, j) with i ascending,
    // then j ascending, skipped pairs contributing nothing. Each 1024-wide chunk of a row's pairs is computed in parallel
    // into shared memory and thread 0 adds it in order, so the sum is the CPU's sequential sum to the bit (a tree
    // reduction differs from it by an ulp now and then, which is enough to flip a split a few rounds later).
    double sequential_sum_lambdas = 0.0;  // thread 0's running sum
    for (data_size_t i = 0; i < num_items_i; ++i) {
      if (shared_scores[shared_indices[i]] == kMinScore) {
        continue;  // the same for every thread
      }
      for (data_size_t base = i + 1; base < query_item_count; base += DET_LAMBDARANK_BLOCK_DIM) {
        const data_size_t j = base + static_cast<data_size_t>(threadIdx.x);
        double term = 0.0;
        if (j < query_item_count && shared_scores[shared_indices[j]] != kMinScore &&
            cuda_label_pointer[shared_indices[i]] != cuda_label_pointer[shared_indices[j]]) {
          const bool i_is_high = cuda_label_pointer[shared_indices[i]] > cuda_label_pointer[shared_indices[j]];
          const data_size_t high_rank = i_is_high ? i : j;
          const data_size_t low_rank = i_is_high ? j : i;
          const data_size_t high = shared_indices[high_rank];
          const data_size_t low = shared_indices[low_rank];
          const double delta_score = static_cast<double>(shared_scores[high]) - static_cast<double>(shared_scores[low]);
          const double dcg_gap = label_gain_ptr[static_cast<int>(cuda_label_pointer[high])] -
                                 label_gain_ptr[static_cast<int>(cuda_label_pointer[low])];
          const double paired_discount = fabs(tables.discount[high_rank] - tables.discount[low_rank]);
          double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
          if (norm && best_score != worst_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
          double p_lambda = LambdarankSigmoid(tables, delta_score);
          p_lambda *= -sigmoid * delta_pair_NDCG;
          term = 2 * p_lambda;
        }
        shared_pair_terms[threadIdx.x] = term;
        __syncthreads();
        if (threadIdx.x == 0) {
          const data_size_t chunk = min(static_cast<data_size_t>(DET_LAMBDARANK_BLOCK_DIM), query_item_count - base);
          for (data_size_t k = 0; k < chunk; ++k) {
            sequential_sum_lambdas -= shared_pair_terms[k];
          }
        }
        __syncthreads();
      }
    }
    if (threadIdx.x == 0) {
      shared_sum_lambdas = sequential_sum_lambdas;
    }
    __syncthreads();
    const double sum_lambdas = shared_sum_lambdas;
    const double norm_factor = (norm && sum_lambdas > 0) ? (log2(1.0 + sum_lambdas) / sum_lambdas) : 1.0;

    // Phase B: parallelize over output slots. For slot s with rank r in the
    // sorted order, the only pairs that touch s are (i, r) for i in [0, r)
    // and (r, j) for j in (r, cnt). Iterating these in (i, r) then (r, j)
    // order matches CPU's flat (i, j) iteration order for slot s's
    // contributions, so the score_t (float) accumulator hits the same
    // sequence of additions as CPU.
    for (data_size_t slot = static_cast<data_size_t>(threadIdx.x);
         slot < query_item_count; slot += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t r = static_cast<data_size_t>(shared_inverse_indices[slot]);
      const double slot_score_t = shared_scores[slot];
      const label_t slot_label = cuda_label_pointer[slot];
      score_t sum_lambda = 0.0f;
      score_t sum_hessian = 0.0f;
      // (i, r) for i < min(r, num_items_i): slot is the "j" of CPU's loop.
      const data_size_t i_end_for_r_as_j = (r < num_items_i ? r : num_items_i);
      for (data_size_t i = 0; i < i_end_for_r_as_j; ++i) {
        const data_size_t i_orig = shared_indices[i];
        if (shared_scores[i_orig] == kMinScore) continue;
        if (slot_score_t == kMinScore) continue;
        const label_t i_label = cuda_label_pointer[i_orig];
        if (i_label == slot_label) continue;
        const bool slot_is_high = (slot_label > i_label);
        const data_size_t high_rank = slot_is_high ? r : i;
        const data_size_t low_rank  = slot_is_high ? i : r;
        const double high_label_gain = label_gain_ptr[static_cast<int>(slot_is_high ? slot_label : i_label)];
        const double low_label_gain  = label_gain_ptr[static_cast<int>(slot_is_high ? i_label : slot_label)];
        const double high_score = slot_is_high ? static_cast<double>(slot_score_t) : static_cast<double>(shared_scores[i_orig]);
        const double low_score  = slot_is_high ? static_cast<double>(shared_scores[i_orig]) : static_cast<double>(slot_score_t);
        const double high_discount = tables.discount[high_rank];
        const double low_discount  = tables.discount[low_rank];
        const double delta_score = high_score - low_score;
        const double dcg_gap = high_label_gain - low_label_gain;
        const double paired_discount = fabs(high_discount - low_discount);
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        if (norm && best_score != worst_score) {
          delta_pair_NDCG /= (0.01f + fabs(delta_score));
        }
        double p_lambda = LambdarankSigmoid(tables, delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);
        p_lambda *= -sigmoid * delta_pair_NDCG;
        p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
        if (slot_is_high) {
          sum_lambda += static_cast<score_t>(p_lambda);
        } else {
          sum_lambda -= static_cast<score_t>(p_lambda);
        }
        sum_hessian += static_cast<score_t>(p_hessian);
      }
      // (r, j) for j > r: slot is the "i" of CPU's loop. Only when r is
      // a valid outer index (r < num_items_i) AND its score is not kMinScore.
      if (r < num_items_i && slot_score_t != kMinScore) {
        for (data_size_t j = r + 1; j < query_item_count; ++j) {
          const data_size_t j_orig = shared_indices[j];
          if (shared_scores[j_orig] == kMinScore) continue;
          const label_t j_label = cuda_label_pointer[j_orig];
          if (slot_label == j_label) continue;
          const bool slot_is_high = (slot_label > j_label);
          const data_size_t high_rank = slot_is_high ? r : j;
          const data_size_t low_rank  = slot_is_high ? j : r;
          const double high_label_gain = label_gain_ptr[static_cast<int>(slot_is_high ? slot_label : j_label)];
          const double low_label_gain  = label_gain_ptr[static_cast<int>(slot_is_high ? j_label : slot_label)];
          const double high_score = slot_is_high ? static_cast<double>(slot_score_t) : static_cast<double>(shared_scores[j_orig]);
          const double low_score  = slot_is_high ? static_cast<double>(shared_scores[j_orig]) : static_cast<double>(slot_score_t);
          const double high_discount = tables.discount[high_rank];
          const double low_discount  = tables.discount[low_rank];
          const double delta_score = high_score - low_score;
          const double dcg_gap = high_label_gain - low_label_gain;
          const double paired_discount = fabs(high_discount - low_discount);
          double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
          if (norm && best_score != worst_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
          double p_lambda = LambdarankSigmoid(tables, delta_score);
          double p_hessian = p_lambda * (1.0f - p_lambda);
          p_lambda *= -sigmoid * delta_pair_NDCG;
          p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
          if (slot_is_high) {
            sum_lambda += static_cast<score_t>(p_lambda);
          } else {
            sum_lambda -= static_cast<score_t>(p_lambda);
          }
          sum_hessian += static_cast<score_t>(p_hessian);
        }
      }
      cuda_out_gradients_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_lambda) * norm_factor);
      cuda_out_hessians_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_hessian) * norm_factor);
    }
    __syncthreads();
  }
}


// Deterministic counterpart of GetGradientsKernel_LambdarankNDCG_Sorted (for
// queries whose item count exceeds the in-shared-memory sort capacity).
__global__ void GetGradientsKernel_LambdarankNDCG_Sorted_Deterministic(
    const double* cuda_scores, const int* cuda_item_indices_buffer, const label_t* cuda_labels, const data_size_t /*num_data*/,
    const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
    const bool norm, const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
    const LambdarankLambdaTables tables,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  __shared__ double shared_pair_terms[DET_LAMBDARANK_BLOCK_DIM];
  extern __shared__ double shared_label_gain[];
  __shared__ double shared_sum_lambdas;

  const double* label_gain_ptr = nullptr;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += blockDim.x) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    __syncthreads();
    label_gain_ptr = shared_label_gain;
  } else {
    label_gain_ptr = cuda_label_gain;
  }
  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
    const data_size_t query_start = cuda_query_boundaries[query_index];
    const data_size_t query_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = query_end - query_start;
    // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
    // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
    if (query_item_count <= 0) {
      continue;
    }
    const double* cuda_scores_pointer = cuda_scores + query_start;
    const int* cuda_item_indices_buffer_pointer = cuda_item_indices_buffer + query_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + query_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + query_start;
    const label_t* cuda_label_pointer = cuda_labels + query_start;

    const double best_score = cuda_scores_pointer[cuda_item_indices_buffer_pointer[0]];
    data_size_t worst_idx = query_item_count - 1;
    if (worst_idx > 0 && cuda_scores_pointer[cuda_item_indices_buffer_pointer[worst_idx]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = cuda_scores_pointer[cuda_item_indices_buffer_pointer[worst_idx]];

    const data_size_t num_items_i = min(query_item_count - 1, truncation_level);

    // Phase A: sum_lambdas, the norm factor's denominator, added in the CPU's order -- pairs (i, j) with i ascending,
    // then j ascending, skipped pairs contributing nothing. Each 1024-wide chunk of a row's pairs is computed in parallel
    // into shared memory and thread 0 adds it in order, so the sum is the CPU's sequential sum to the bit (a tree
    // reduction differs from it by an ulp now and then, which is enough to flip a split a few rounds later).
    double sequential_sum_lambdas = 0.0;  // thread 0's running sum
    for (data_size_t i = 0; i < num_items_i; ++i) {
      if (cuda_scores_pointer[cuda_item_indices_buffer_pointer[i]] == kMinScore) {
        continue;  // the same for every thread
      }
      for (data_size_t base = i + 1; base < query_item_count; base += DET_LAMBDARANK_BLOCK_DIM) {
        const data_size_t j = base + static_cast<data_size_t>(threadIdx.x);
        double term = 0.0;
        if (j < query_item_count && cuda_scores_pointer[cuda_item_indices_buffer_pointer[j]] != kMinScore &&
            cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] != cuda_label_pointer[cuda_item_indices_buffer_pointer[j]]) {
          const bool i_is_high = cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] > cuda_label_pointer[cuda_item_indices_buffer_pointer[j]];
          const data_size_t high_rank = i_is_high ? i : j;
          const data_size_t low_rank = i_is_high ? j : i;
          const data_size_t high = cuda_item_indices_buffer_pointer[high_rank];
          const data_size_t low = cuda_item_indices_buffer_pointer[low_rank];
          const double delta_score = static_cast<double>(cuda_scores_pointer[high]) - static_cast<double>(cuda_scores_pointer[low]);
          const double dcg_gap = label_gain_ptr[static_cast<int>(cuda_label_pointer[high])] -
                                 label_gain_ptr[static_cast<int>(cuda_label_pointer[low])];
          const double paired_discount = fabs(tables.discount[high_rank] - tables.discount[low_rank]);
          double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
          if (norm && best_score != worst_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
          double p_lambda = LambdarankSigmoid(tables, delta_score);
          p_lambda *= -sigmoid * delta_pair_NDCG;
          term = 2 * p_lambda;
        }
        shared_pair_terms[threadIdx.x] = term;
        __syncthreads();
        if (threadIdx.x == 0) {
          const data_size_t chunk = min(static_cast<data_size_t>(DET_LAMBDARANK_BLOCK_DIM), query_item_count - base);
          for (data_size_t k = 0; k < chunk; ++k) {
            sequential_sum_lambdas -= shared_pair_terms[k];
          }
        }
        __syncthreads();
      }
    }
    if (threadIdx.x == 0) {
      shared_sum_lambdas = sequential_sum_lambdas;
    }
    __syncthreads();
    const double sum_lambdas = shared_sum_lambdas;
    const double norm_factor = (norm && sum_lambdas > 0) ? (log2(1.0 + sum_lambdas) / sum_lambdas) : 1.0;

    // Phase B: one output slot per thread, the slot's pairs accumulated in CPU order. The slot at sorted rank r
    // takes part in the pairs (i, r) for i < min(r, num_items_i) and, when r < num_items_i, (r, j) for j > r; the CPU
    // loop (i ascending, then j ascending) reaches them in exactly that order, so visiting only those O(T + n) pairs
    // gives the same sums as scanning all O(T * n) pairs of the query for each slot.
    const auto pair_contribution = [&](const data_size_t i, const data_size_t j, const data_size_t slot,
                                       score_t* sum_lambda, score_t* sum_hessian) {
      if (cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] == cuda_label_pointer[cuda_item_indices_buffer_pointer[j]]) {
        return;
      }
      data_size_t high_rank, low_rank;
      if (cuda_label_pointer[cuda_item_indices_buffer_pointer[i]] > cuda_label_pointer[cuda_item_indices_buffer_pointer[j]]) {
        high_rank = i;
        low_rank = j;
      } else {
        high_rank = j;
        low_rank = i;
      }
      const data_size_t high = cuda_item_indices_buffer_pointer[high_rank];
      const data_size_t low = cuda_item_indices_buffer_pointer[low_rank];
      const double high_score = cuda_scores_pointer[high];
      const double high_label_gain = label_gain_ptr[static_cast<int>(cuda_label_pointer[high])];
      const double high_discount = tables.discount[high_rank];
      const double low_score = cuda_scores_pointer[low];
      const double low_label_gain = label_gain_ptr[static_cast<int>(cuda_label_pointer[low])];
      const double low_discount = tables.discount[low_rank];
      const double delta_score = high_score - low_score;
      const double dcg_gap = high_label_gain - low_label_gain;
      const double paired_discount = fabs(high_discount - low_discount);
      double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
      if (norm && best_score != worst_score) {
        delta_pair_NDCG /= (0.01f + fabs(delta_score));
      }
      double p_lambda = LambdarankSigmoid(tables, delta_score);
      double p_hessian = p_lambda * (1.0f - p_lambda);
      p_lambda *= -sigmoid * delta_pair_NDCG;
      p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
      if (slot == low) {
        *sum_lambda -= static_cast<score_t>(p_lambda);
        *sum_hessian += static_cast<score_t>(p_hessian);
      } else {
        *sum_lambda += static_cast<score_t>(p_lambda);
        *sum_hessian += static_cast<score_t>(p_hessian);
      }
    };
    for (data_size_t r = static_cast<data_size_t>(threadIdx.x);
         r < query_item_count; r += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t slot = cuda_item_indices_buffer_pointer[r];
      score_t sum_lambda = 0.0f;
      score_t sum_hessian = 0.0f;
      if (cuda_scores_pointer[slot] != kMinScore) {
        // (i, r): the slot as the pair's second item
        const data_size_t i_end = min(r, num_items_i);
        for (data_size_t i = 0; i < i_end; ++i) {
          if (cuda_scores_pointer[cuda_item_indices_buffer_pointer[i]] == kMinScore) {
            continue;
          }
          pair_contribution(i, r, slot, &sum_lambda, &sum_hessian);
        }
        // (r, j): the slot as the pair's first item
        if (r < num_items_i) {
          for (data_size_t j = r + 1; j < query_item_count; ++j) {
            if (cuda_scores_pointer[cuda_item_indices_buffer_pointer[j]] == kMinScore) {
              continue;
            }
            pair_contribution(r, j, slot, &sum_lambda, &sum_hessian);
          }
        }
      }
      cuda_out_gradients_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_lambda) * norm_factor);
      cuda_out_hessians_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_hessian) * norm_factor);
    }
    __syncthreads();
  }
}


// RankingObjective::GetGradientsWithSampledQueries: the lambdas and hessians scaled by the item weights
__global__ void LambdarankApplyWeightsKernel(const label_t* weights, const data_size_t num_data,
                                             score_t* gradients, score_t* hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    gradients[i] = static_cast<score_t>(gradients[i] * weights[i]);
    hessians[i] = static_cast<score_t>(hessians[i] * weights[i]);
  }
}

void CUDALambdarankNDCG::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  // no position bias here: Metadata::SetPosition refuses positions in a CUDA build
  const int num_blocks = (num_queries_ + NUM_QUERY_PER_BLOCK - 1) / NUM_QUERY_PER_BLOCK;
  const data_size_t num_rank_label = static_cast<int>(label_gain_.size());

  #define GetGradientsKernel_LambdarankNDCG_ARGS \
    score, cuda_labels_, num_data_, \
    num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(), \
    norm_, sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label, \
    lambda_tables_, \
    gradients, hessians

  #define GetGradientsKernel_LambdarankNDCG_Sorted_ARGS \
    score, cuda_item_indices_buffer_.RawData(), cuda_labels_, num_data_, \
    num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(), \
    norm_, sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label, \
    lambda_tables_, \
    gradients, hessians

  // Cache label_gain in dynamic shared memory when it fits (<= 1024 entries, up to 8 KB);
  // larger label-gain tables are read directly from global memory.
  const size_t shared_label_gain_bytes =
      (num_rank_label > 0 && num_rank_label <= 1024) ? static_cast<size_t>(num_rank_label) * sizeof(double) : 0;

  // The deterministic kernels always launch with DET_LAMBDARANK_BLOCK_DIM
  // (1024) threads, regardless of max_items_in_query_aligned_, so that
  // Phase B can spread the per-slot work over up to 1024 threads.
  if (max_items_in_query_aligned_ <= 1024) {
    if (deterministic_) {
      GetGradientsKernel_LambdarankNDCG_Deterministic<false>
          <<<num_blocks, DET_LAMBDARANK_BLOCK_DIM, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    } else {
      GetGradientsKernel_LambdarankNDCG<false>
          <<<num_blocks, max_items_in_query_aligned_, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    }
  } else if (max_items_in_query_aligned_ <= 2048) {
    if (deterministic_) {
      GetGradientsKernel_LambdarankNDCG_Deterministic<true>
          <<<num_blocks, DET_LAMBDARANK_BLOCK_DIM, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    } else {
      GetGradientsKernel_LambdarankNDCG<true>
          <<<num_blocks, 1024, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    }
  } else {
    BitonicArgSortItemsGlobal(score, num_queries_, cuda_query_boundaries_, cuda_item_indices_buffer_.RawData());
    if (deterministic_) {
      GetGradientsKernel_LambdarankNDCG_Sorted_Deterministic
          <<<num_blocks, DET_LAMBDARANK_BLOCK_DIM, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_Sorted_ARGS);
    } else {
      GetGradientsKernel_LambdarankNDCG_Sorted
          <<<num_blocks, 1024, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_Sorted_ARGS);
    }
  }
  if (cuda_weights_ != nullptr) {
    LambdarankApplyWeightsKernel<<<(num_data_ + 255) / 256, 256>>>(cuda_weights_, num_data_, gradients, hessians);
  }

  #undef GetGradientsKernel_LambdarankNDCG_ARGS
  #undef GetGradientsKernel_LambdarankNDCG_Sorted_ARGS
}


constexpr int kRankXENDCGMaxBlockDim = 1024;

struct RankXENDCGLcgAffine {
  uint32_t mul;
  uint32_t add;
};

__host__ __device__ constexpr RankXENDCGLcgAffine ComputeRankXENDCGLcgStep(uint32_t k) {
  uint32_t mul = 214013u;
  uint32_t add = 2531011u;
  uint32_t cur_mul = 1u;
  uint32_t cur_add = 0u;
  while (k != 0u) {
    if (k & 1u) {
      cur_mul = mul * cur_mul;
      cur_add = mul * cur_add + add;
    }
    add = mul * add + add;
    mul *= mul;
    k >>= 1;
  }
  return RankXENDCGLcgAffine{cur_mul, cur_add};
}

constexpr uint32_t kRankXENDCGLcgMulStep = ComputeRankXENDCGLcgStep(static_cast<uint32_t>(kRankXENDCGMaxBlockDim)).mul;
constexpr uint32_t kRankXENDCGLcgAddStep = ComputeRankXENDCGLcgStep(static_cast<uint32_t>(kRankXENDCGMaxBlockDim)).add;

// Exact integer fast path for 2^l - g: CUDA libdevice pow(2.0, double(k)) is bit-exact for
// integer k in [0, 10] (covering standard LTR relevance grades 0..5) and can be off by 1 ULP
// at k in {11, 21, 29}; capping the fast path at 10 preserves 100% bit-identity with pow()
// for every possible label value.
__device__ __forceinline__ double CUDAPhi(const label_t l, double g) {
  if (l >= static_cast<label_t>(0) && l <= static_cast<label_t>(10)) {
    const unsigned int k = static_cast<unsigned int>(l);
    if (static_cast<label_t>(k) == l) {
      return static_cast<double>(1u << k) - g;
    }
  }
  return pow(2.0, static_cast<double>(l)) - g;
}

// Register-resident RankXENDCG gradient kernel (one block per query) for queries up to
// ITEMS_PER_THREAD * kRankXENDCGMaxBlockDim items (1 -> <= 1024, 2 -> <= 2048).
// Each thread owns ITEMS_PER_THREAD disjoint item indices with zero cross-thread array accesses,
// keeping rho, param, and lambda in registers and reducing per-block shared memory to 264 bytes
// (only the warp-shuffle reduction scratch), while fusing per-item LCG uniform generation.
template <int ITEMS_PER_THREAD>
__global__ void GetGradientsKernel_RankXENDCG_Register(
  const double* cuda_scores,
  const label_t* cuda_labels,
  uint32_t* cuda_query_rand_states,
  const data_size_t num_queries,
  const data_size_t* cuda_query_boundaries,
  score_t* cuda_out_gradients,
  score_t* cuda_out_hessians) {
  const data_size_t query_index = static_cast<data_size_t>(blockIdx.x);
  if (query_index >= num_queries) {
    return;
  }
  const data_size_t item_index_start = cuda_query_boundaries[query_index];
  const data_size_t item_index_end = cuda_query_boundaries[query_index + 1];
  const data_size_t query_item_count = item_index_end - item_index_start;
  score_t* cuda_out_gradients_pointer = cuda_out_gradients + item_index_start;
  score_t* cuda_out_hessians_pointer = cuda_out_hessians + item_index_start;
  if (query_item_count <= 1) {
    if (threadIdx.x == 0 && query_item_count == 1) {
      cuda_out_gradients_pointer[0] = 0.0f;
      cuda_out_hessians_pointer[0] = 0.0f;
      cuda_query_rand_states[query_index] =
          CUDARandom::AdvanceState(cuda_query_rand_states[query_index], 1u);
    }
    return;
  }

  const label_t* cuda_labels_pointer = cuda_labels + item_index_start;
  const double* cuda_scores_pointer = cuda_scores + item_index_start;
  const uint32_t rand_state = cuda_query_rand_states[query_index];
  const data_size_t block_reduce_size = query_item_count >= kRankXENDCGMaxBlockDim ? kRankXENDCGMaxBlockDim : query_item_count;
  // assert that warpSize == 32 (or WARPSIZE on ROCm)
  __shared__ double shared_buffer[kRankXENDCGMaxBlockDim / WARPSIZE];
  __shared__ double reduce_result;

  double rho[ITEMS_PER_THREAD];
  double param[ITEMS_PER_THREAD];
  score_t lambda[ITEMS_PER_THREAD];

  // compute softmax: max score
  double thread_reduce_result = kMinScore;
  #pragma unroll
  for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
    const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
    if (i < query_item_count) {
      const double r = cuda_scores_pointer[i];
      rho[u] = r;
      if (r > thread_reduce_result) {
        thread_reduce_result = r;
      }
    }
  }
  thread_reduce_result = ShuffleReduceMax<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double max_score = reduce_result;

  // compute softmax: exp and sum
  thread_reduce_result = 0.0f;
  #pragma unroll
  for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
    const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
    if (i < query_item_count) {
      const double exp_value = exp(rho[u] - max_score);
      rho[u] = exp_value;
      thread_reduce_result += exp_value;
    }
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_exp = reduce_result;

  // normalize probabilities and compute fused RNG + Phi params
  thread_reduce_result = 0.0f;
  if (static_cast<data_size_t>(threadIdx.x) < query_item_count) {
    uint32_t rand_x = CUDARandom::AdvanceState(rand_state, static_cast<uint32_t>(threadIdx.x) + 1u);
    #pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
      const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
      if (u == 0 || i < query_item_count) {
        if (u > 0) {
          rand_x = kRankXENDCGLcgMulStep * rand_x + kRankXENDCGLcgAddStep;
        }
        rho[u] /= sum_exp;
        const double item_rand = static_cast<double>(CUDARandom::FloatFromState(rand_x));
        const double param_value = CUDAPhi(cuda_labels_pointer[i], item_rand);
        param[u] = param_value;
        thread_reduce_result += param_value;
      }
    }
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = 1.0f / max(kEpsilon, thread_reduce_result);
    // All threads loaded rand_state before multiple __syncthreads() barriers above, so advancing in place is race-free.
    cuda_query_rand_states[query_index] =
        CUDARandom::AdvanceState(rand_state, static_cast<uint32_t>(query_item_count));
  }
  __syncthreads();
  const double inv_denominator = reduce_result;

  // first-order terms
  thread_reduce_result = 0.0f;
  #pragma unroll
  for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
    const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
    if (i < query_item_count) {
      const double term = -param[u] * inv_denominator + rho[u];
      lambda[u] = static_cast<score_t>(term);
      param[u] = term / (1.0f - rho[u]);
      thread_reduce_result += param[u];
    }
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_l1 = reduce_result;

  // second-order terms
  thread_reduce_result = 0.0f;
  #pragma unroll
  for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
    const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
    if (i < query_item_count) {
      const double term = rho[u] * (sum_l1 - param[u]);
      lambda[u] += static_cast<score_t>(term);
      param[u] = term / (1.0f - rho[u]);
      thread_reduce_result += param[u];
    }
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_l2 = reduce_result;

  // third-order terms and output writes
  #pragma unroll
  for (int u = 0; u < ITEMS_PER_THREAD; ++u) {
    const data_size_t i = static_cast<data_size_t>(threadIdx.x) + u * kRankXENDCGMaxBlockDim;
    if (i < query_item_count) {
      lambda[u] += static_cast<score_t>(rho[u] * (sum_l2 - param[u]));
      cuda_out_gradients_pointer[i] = lambda[u];
      cuda_out_hessians_pointer[i] = static_cast<score_t>(rho[u] * (1.0f - rho[u]));
    }
  }
}

__global__ void GetGradientsKernel_RankXENDCG_GlobalMemory(
  const double* cuda_scores,
  const label_t* cuda_labels,
  uint32_t* cuda_query_rand_states,
  const data_size_t num_queries,
  const data_size_t* cuda_query_boundaries,
  double* cuda_params_buffer,
  score_t* cuda_out_gradients,
  score_t* cuda_out_hessians) {
  const data_size_t query_index = static_cast<data_size_t>(blockIdx.x);
  if (query_index >= num_queries) {
    return;
  }
  const data_size_t item_index_start = cuda_query_boundaries[query_index];
  const data_size_t item_index_end = cuda_query_boundaries[query_index + 1];
  const data_size_t query_item_count = item_index_end - item_index_start;
  score_t* cuda_out_gradients_pointer = cuda_out_gradients + item_index_start;
  score_t* cuda_out_hessians_pointer = cuda_out_hessians + item_index_start;
  if (query_item_count <= 1) {
    if (threadIdx.x == 0 && query_item_count == 1) {
      cuda_out_gradients_pointer[0] = 0.0f;
      cuda_out_hessians_pointer[0] = 0.0f;
      cuda_query_rand_states[query_index] =
          CUDARandom::AdvanceState(cuda_query_rand_states[query_index], 1u);
    }
    return;
  }

  const label_t* cuda_labels_pointer = cuda_labels + item_index_start;
  const double* cuda_scores_pointer = cuda_scores + item_index_start;
  const uint32_t rand_state = cuda_query_rand_states[query_index];
  double* cuda_params_buffer_pointer = cuda_params_buffer + item_index_start;
  const data_size_t block_reduce_size = query_item_count > kRankXENDCGMaxBlockDim ? kRankXENDCGMaxBlockDim : query_item_count;
  // assert that warpSize == 32 (or WARPSIZE on ROCm), so buffer size is 1024 / WARPSIZE
  __shared__ double shared_buffer[kRankXENDCGMaxBlockDim / WARPSIZE];
  __shared__ double reduce_result;

  // compute softmax
  double thread_reduce_result = kMinScore;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
    const double rho = cuda_scores_pointer[i];
    if (rho > thread_reduce_result) {
      thread_reduce_result = rho;
    }
  }
  thread_reduce_result = ShuffleReduceMax<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double max_score = reduce_result;

  thread_reduce_result = 0.0f;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
    const double exp_value = exp(cuda_scores_pointer[i] - max_score);
    cuda_out_hessians_pointer[i] = exp_value;
    thread_reduce_result += exp_value;
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_exp = reduce_result;

  // store probability into hessians and compute fused RNG + Phi params
  thread_reduce_result = 0.0f;
  if (static_cast<data_size_t>(threadIdx.x) < query_item_count) {
    uint32_t rand_x = CUDARandom::AdvanceState(rand_state, static_cast<uint32_t>(threadIdx.x) + 1u);
    for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
      cuda_out_hessians_pointer[i] /= sum_exp;
      const double item_rand = static_cast<double>(CUDARandom::FloatFromState(rand_x));
      const double param_value = CUDAPhi(cuda_labels_pointer[i], item_rand);
      cuda_params_buffer_pointer[i] = param_value;
      thread_reduce_result += param_value;
      rand_x = kRankXENDCGLcgMulStep * rand_x + kRankXENDCGLcgAddStep;
    }
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = 1.0f / max(kEpsilon, thread_reduce_result);
    cuda_query_rand_states[query_index] =
        CUDARandom::AdvanceState(rand_state, static_cast<uint32_t>(query_item_count));
  }
  __syncthreads();
  const double inv_denominator = reduce_result;

  thread_reduce_result = 0.0f;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
    const score_t prob = cuda_out_hessians_pointer[i];
    const double term = -cuda_params_buffer_pointer[i] * inv_denominator + prob;
    cuda_out_gradients_pointer[i] = static_cast<score_t>(term);
    const double param = term / (1.0f - prob);
    cuda_params_buffer_pointer[i] = param;
    thread_reduce_result += param;
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_l1 = reduce_result;

  thread_reduce_result = 0.0f;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
    const score_t prob = cuda_out_hessians_pointer[i];
    const double term = prob * (sum_l1 - cuda_params_buffer_pointer[i]);
    cuda_out_gradients_pointer[i] += static_cast<score_t>(term);
    const double param = term / (1.0f - prob);
    cuda_params_buffer_pointer[i] = param;
    thread_reduce_result += param;
  }
  thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
  if (threadIdx.x == 0) {
    reduce_result = thread_reduce_result;
  }
  __syncthreads();
  const double sum_l2 = reduce_result;

  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += kRankXENDCGMaxBlockDim) {
    const double prob = cuda_out_hessians_pointer[i];
    cuda_out_gradients_pointer[i] += static_cast<score_t>(prob * (sum_l2 - cuda_params_buffer_pointer[i]));
    cuda_out_hessians_pointer[i] = static_cast<score_t>(prob * (1.0f - prob));
  }
}

void CUDARankXENDCG::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_queries_ <= 0) {
    return;
  }
  if (max_items_in_query_aligned_ <= kRankXENDCGMaxBlockDim) {
    const int block_dim = std::max(static_cast<int>(WARPSIZE), max_items_in_query_aligned_);
    GetGradientsKernel_RankXENDCG_Register<1><<<num_queries_, block_dim>>>(
      score,
      cuda_labels_,
      cuda_query_rand_states_.RawData(),
      num_queries_,
      cuda_query_boundaries_,
      gradients,
      hessians);
  } else if (max_items_in_query_aligned_ <= 2 * kRankXENDCGMaxBlockDim) {
    GetGradientsKernel_RankXENDCG_Register<2><<<num_queries_, kRankXENDCGMaxBlockDim>>>(
      score,
      cuda_labels_,
      cuda_query_rand_states_.RawData(),
      num_queries_,
      cuda_query_boundaries_,
      gradients,
      hessians);
  } else {
    GetGradientsKernel_RankXENDCG_GlobalMemory<<<num_queries_, kRankXENDCGMaxBlockDim>>>(
      score,
      cuda_labels_,
      cuda_query_rand_states_.RawData(),
      num_queries_,
      cuda_query_boundaries_,
      cuda_params_buffer_.RawData(),
      gradients,
      hessians);
  }
}


}  // namespace Falcata

#endif  // USE_CUDA
