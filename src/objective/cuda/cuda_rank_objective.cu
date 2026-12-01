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

// Block dimension used by the sorted (> 2048 items) deterministic LambdaRank kernel.
constexpr int DET_LAMBDARANK_SORTED_BLOCK_DIM = 1024;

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
//   1. When NORM is true, computing sum_lambdas in the CPU's sequential pair
//      order (Phase A) with double-buffered shared pair terms so thread 0's
//      ascending-j summation overlaps with the next chunk and uses half the
//      barriers, matching CPU's sequential sum to the bit. When NORM is false,
//      Phase A is eliminated at compile time.
//   2. Parallelizing Phase B over sorted ranks r: rank r's slot takes part in
//      pairs (i, r) for i < min(r, num_items_i) and, when r < num_items_i,
//      (r, j) for j > r; iterating (i, r) then (r, j) matches CPU's flat
//      (i, j) order for that slot's contributions to the bit.
//   3. Staging rank-ordered scores, labels, and discounts in shared memory and
//      sizing BLOCK_DIM/MAX_ITEMS to the query tier (64..1024, or 2048) with
//      1 query per block for high SM occupancy and minimal warp divergence.
template <int BLOCK_DIM, int MAX_ITEMS, bool NORM>
__global__ void GetGradientsKernel_LambdarankNDCG_Deterministic(
    const double* cuda_scores, const label_t* cuda_labels, const data_size_t /*num_data*/,
    const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
    const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
    const LambdarankLambdaTables tables,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  static_assert(MAX_ITEMS == BLOCK_DIM || (BLOCK_DIM == 1024 && MAX_ITEMS == 2048),
                "MAX_ITEMS must equal BLOCK_DIM, or 2048 with BLOCK_DIM == 1024");
  constexpr bool kMaxItemGT1024 = (MAX_ITEMS > 1024);
  constexpr bool kStageLabels = (MAX_ITEMS <= 1024) || (sizeof(label_t) <= 4);
  constexpr bool kStageDiscounts = (MAX_ITEMS <= 1024) && (sizeof(label_t) <= 4 || MAX_ITEMS <= 512);
  constexpr bool kDoubleBufferPhaseA = NORM && (MAX_ITEMS <= 1024);
  constexpr int kPairTermBufs = NORM ? (kDoubleBufferPhaseA ? 2 : 1) : 1;
  constexpr int kPairTermCols = NORM ? BLOCK_DIM : 1;

  __shared__ double shared_scores[MAX_ITEMS];
  __shared__ uint16_t shared_indices[MAX_ITEMS];
  [[maybe_unused]] __shared__ label_t shared_labels[kStageLabels ? MAX_ITEMS : 1];
  [[maybe_unused]] __shared__ double shared_discounts[kStageDiscounts ? MAX_ITEMS : 1];
  extern __shared__ double shared_label_gain[];

  constexpr size_t kPhaseASmemBytes =
      NORM ? (static_cast<size_t>(kPairTermBufs) * static_cast<size_t>(kPairTermCols) * sizeof(double) + sizeof(double))
           : 0;
  // Leave 1024 bytes of headroom under the 48 KB default per-block SMEM limit.
  static_assert(
      sizeof(shared_scores) + sizeof(shared_indices) + sizeof(shared_labels) +
          sizeof(shared_discounts) + kPhaseASmemBytes + 1024 * sizeof(double) + 1024 <= 49152,
      "Deterministic LambdaRank kernel static + max dynamic shared_label_gain must fit 48 KB");

  const data_size_t query_index = static_cast<data_size_t>(blockIdx.x);
  if (query_index >= num_queries) {
    return;
  }
  const data_size_t query_start = cuda_query_boundaries[query_index];
  const data_size_t query_end = cuda_query_boundaries[query_index + 1];
  const data_size_t query_item_count = query_end - query_start;
  // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
  // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
  if (query_item_count <= 0) {
    return;
  }

  const double* label_gain_ptr = cuda_label_gain;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += BLOCK_DIM) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    label_gain_ptr = shared_label_gain;
  }

  const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
  const double* cuda_scores_pointer = cuda_scores + query_start;
  score_t* cuda_out_gradients_pointer = cuda_out_gradients + query_start;
  score_t* cuda_out_hessians_pointer = cuda_out_hessians + query_start;
  const label_t* cuda_label_pointer = cuda_labels + query_start;

  // Load scores (padded with kMinScore), indices, and (when staged) discounts into shared memory.
  if (threadIdx.x < static_cast<unsigned int>(query_item_count)) {
    shared_scores[threadIdx.x] = cuda_scores_pointer[threadIdx.x];
    if constexpr (kStageDiscounts) {
      shared_discounts[threadIdx.x] = tables.discount[threadIdx.x];
    }
  } else {
    shared_scores[threadIdx.x] = kMinScore;
  }
  shared_indices[threadIdx.x] = static_cast<uint16_t>(threadIdx.x);

  if constexpr (kMaxItemGT1024) {
    const unsigned int t1024 = threadIdx.x + 1024u;
    if (t1024 < static_cast<unsigned int>(query_item_count)) {
      shared_scores[t1024] = cuda_scores_pointer[t1024];
    } else {
      shared_scores[t1024] = kMinScore;
    }
    shared_indices[t1024] = static_cast<uint16_t>(t1024);
  }
  __syncthreads();

  if constexpr (kMaxItemGT1024) {
    if (query_item_count > 1024) {
      BitonicArgSort_2048<double, uint16_t, false, true>(shared_scores, shared_indices);
    } else {
      BitonicArgSort_1024<double, uint16_t, false, true>(
          shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
    }
  } else {
    BitonicArgSort_1024<double, uint16_t, false, true>(
        shared_scores, shared_indices, static_cast<uint16_t>(query_item_count));
  }
  __syncthreads();

  // Reorder scores into rank order and stage rank-ordered labels in shared memory so
  // inner loops index directly by rank without indirection or global label reads.
  // Guard orig < query_item_count so NaN scores (which break strict weak ordering in
  // bitonic sort and can move padding indices into real ranks) never read out of bounds.
  double my_sorted_score_0 = 0.0;
  label_t my_sorted_label_0 = static_cast<label_t>(0);
  if (threadIdx.x < static_cast<unsigned int>(query_item_count)) {
    const uint16_t orig0 = shared_indices[threadIdx.x];
    my_sorted_score_0 = shared_scores[orig0];
    if constexpr (kStageLabels) {
      if (orig0 < static_cast<unsigned int>(query_item_count)) {
        my_sorted_label_0 = cuda_label_pointer[orig0];
      }
    }
  }
  double my_sorted_score_1 = 0.0;
  label_t my_sorted_label_1 = static_cast<label_t>(0);
  if constexpr (kMaxItemGT1024) {
    const unsigned int t1024 = threadIdx.x + 1024u;
    if (t1024 < static_cast<unsigned int>(query_item_count)) {
      const uint16_t orig1 = shared_indices[t1024];
      my_sorted_score_1 = shared_scores[orig1];
      if constexpr (kStageLabels) {
        if (orig1 < static_cast<unsigned int>(query_item_count)) {
          my_sorted_label_1 = cuda_label_pointer[orig1];
        }
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < static_cast<unsigned int>(query_item_count)) {
    shared_scores[threadIdx.x] = my_sorted_score_0;
    if constexpr (kStageLabels) {
      shared_labels[threadIdx.x] = my_sorted_label_0;
    }
  }
  if constexpr (kMaxItemGT1024) {
    const unsigned int t1024 = threadIdx.x + 1024u;
    if (t1024 < static_cast<unsigned int>(query_item_count)) {
      shared_scores[t1024] = my_sorted_score_1;
      if constexpr (kStageLabels) {
        shared_labels[t1024] = my_sorted_label_1;
      }
    }
  }
  __syncthreads();

  auto get_label = [&](const data_size_t rank) -> label_t {
    if constexpr (kStageLabels) {
      return shared_labels[rank];
    } else {
      const uint16_t orig = shared_indices[rank];
      return (orig < static_cast<unsigned int>(query_item_count)) ? cuda_label_pointer[orig] : static_cast<label_t>(0);
    }
  };
  auto get_discount = [&](const data_size_t rank) -> double {
    if constexpr (kStageDiscounts) {
      return shared_discounts[rank];
    } else {
      return tables.discount[rank];
    }
  };

  const double best_score = shared_scores[0];
  data_size_t worst_idx = query_item_count - 1;
  if (worst_idx > 0 && shared_scores[worst_idx] == kMinScore) {
    worst_idx -= 1;
  }
  const double worst_score = shared_scores[worst_idx];
  const bool scale_by_delta_score = NORM && (best_score != worst_score);
  const double neg_sigmoid = -sigmoid;
  const double sigmoid_sq = sigmoid * sigmoid;

  const data_size_t num_items_i = min(query_item_count - 1, truncation_level);

  // Phase A (only when NORM is true): sum_lambdas, the norm factor's denominator, added in the CPU's order --
  // pairs (i, j) with i ascending, then j ascending, skipped pairs contributing nothing. Each BLOCK_DIM-wide
  // chunk of a row's pairs is computed in parallel into shared memory and thread 0 adds it in ascending order,
  // matching the CPU's sequential sum to the bit. When kDoubleBufferPhaseA is true, two alternating buffers let
  // thread 0 reduce chunk c-1 while all threads compute chunk c with only one __syncthreads() per chunk.
  double norm_factor = 1.0;
  if constexpr (NORM) {
    __shared__ double shared_pair_terms[kPairTermBufs][kPairTermCols];
    __shared__ double shared_sum_lambdas;
    double sequential_sum_lambdas = 0.0;  // thread 0's running sum
    int cur_buf = 0;
    data_size_t prev_chunk = 0;
    for (data_size_t i = 0; i < num_items_i; ++i) {
      const double i_score = shared_scores[i];
      if (i_score == kMinScore) {
        continue;  // uniform across the block
      }
      const label_t i_label = get_label(i);
      const double i_label_gain = label_gain_ptr[static_cast<int>(i_label)];
      const double i_discount = get_discount(i);
      for (data_size_t base = i + 1; base < query_item_count; base += BLOCK_DIM) {
        const data_size_t j = base + static_cast<data_size_t>(threadIdx.x);
        double term = 0.0;
        if (j < query_item_count) {
          const double j_score = shared_scores[j];
          if (j_score != kMinScore) {
            const label_t j_label = get_label(j);
            if (i_label != j_label) {
              const bool i_is_high = (i_label > j_label);
              const double j_label_gain = label_gain_ptr[static_cast<int>(j_label)];
              const double j_discount = get_discount(j);
              const double high_score = i_is_high ? i_score : j_score;
              const double low_score = i_is_high ? j_score : i_score;
              const double high_label_gain = i_is_high ? i_label_gain : j_label_gain;
              const double low_label_gain = i_is_high ? j_label_gain : i_label_gain;
              const double high_discount = i_is_high ? i_discount : j_discount;
              const double low_discount = i_is_high ? j_discount : i_discount;
              const double delta_score = high_score - low_score;
              const double dcg_gap = high_label_gain - low_label_gain;
              const double paired_discount = fabs(high_discount - low_discount);
              double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
              if (scale_by_delta_score) {
                delta_pair_NDCG /= (0.01f + fabs(delta_score));
              }
              double p_lambda = LambdarankSigmoid(tables, delta_score);
              p_lambda *= neg_sigmoid * delta_pair_NDCG;
              term = 2 * p_lambda;
            }
          }
        }
        if constexpr (kDoubleBufferPhaseA) {
          shared_pair_terms[cur_buf][threadIdx.x] = term;
          if (threadIdx.x == 0 && prev_chunk > 0) {
            const int prev_buf = cur_buf ^ 1;
            for (data_size_t k = 0; k < prev_chunk; ++k) {
              sequential_sum_lambdas -= shared_pair_terms[prev_buf][k];
            }
          }
          prev_chunk = min(static_cast<data_size_t>(BLOCK_DIM), query_item_count - base);
          cur_buf ^= 1;
          __syncthreads();
        } else {
          shared_pair_terms[0][threadIdx.x] = term;
          __syncthreads();
          if (threadIdx.x == 0) {
            const data_size_t chunk = min(static_cast<data_size_t>(BLOCK_DIM), query_item_count - base);
            for (data_size_t k = 0; k < chunk; ++k) {
              sequential_sum_lambdas -= shared_pair_terms[0][k];
            }
          }
          __syncthreads();
        }
      }
    }
    if (threadIdx.x == 0) {
      if constexpr (kDoubleBufferPhaseA) {
        if (prev_chunk > 0) {
          const int prev_buf = cur_buf ^ 1;
          for (data_size_t k = 0; k < prev_chunk; ++k) {
            sequential_sum_lambdas -= shared_pair_terms[prev_buf][k];
          }
        }
      }
      shared_sum_lambdas = sequential_sum_lambdas;
    }
    __syncthreads();
    const double sum_lambdas = shared_sum_lambdas;
    if (sum_lambdas > 0) {
      norm_factor = log2(1.0 + sum_lambdas) / sum_lambdas;
    }
  }

  // Phase B: parallelize over sorted ranks r. For rank r with original index
  // slot = shared_indices[r], the only pairs touching it are (i, r) for
  // i in [0, min(r, num_items_i)) and (when r < num_items_i) (r, j) for
  // j in (r, query_item_count). Iterating (i, r) then (r, j) matches CPU's
  // flat (i, j) iteration order for slot's contributions to the bit.
  for (data_size_t r = static_cast<data_size_t>(threadIdx.x);
       r < query_item_count; r += BLOCK_DIM) {
    const data_size_t slot = static_cast<data_size_t>(shared_indices[r]);
    // Guard against padding indices displaced into [0, query_item_count) if input contains NaN scores.
    if (slot >= query_item_count) {
      continue;
    }
    const double r_score = shared_scores[r];
    score_t sum_lambda = 0.0f;
    score_t sum_hessian = 0.0f;
    if (r_score != kMinScore) {
      const label_t r_label = get_label(r);
      const double r_label_gain = label_gain_ptr[static_cast<int>(r_label)];
      const double r_discount = get_discount(r);

      // (i, r) for i < min(r, num_items_i): rank r is the "j" of CPU's loop.
      const data_size_t i_end_for_r_as_j = min(r, num_items_i);
      for (data_size_t i = 0; i < i_end_for_r_as_j; ++i) {
        const double i_score = shared_scores[i];
        if (i_score == kMinScore) continue;
        const label_t i_label = get_label(i);
        if (i_label == r_label) continue;
        const bool slot_is_high = (r_label > i_label);
        const double i_label_gain = label_gain_ptr[static_cast<int>(i_label)];
        const double i_discount = get_discount(i);
        const double high_label_gain = slot_is_high ? r_label_gain : i_label_gain;
        const double low_label_gain = slot_is_high ? i_label_gain : r_label_gain;
        const double high_score = slot_is_high ? r_score : i_score;
        const double low_score = slot_is_high ? i_score : r_score;
        const double high_discount = slot_is_high ? r_discount : i_discount;
        const double low_discount = slot_is_high ? i_discount : r_discount;
        const double delta_score = high_score - low_score;
        const double dcg_gap = high_label_gain - low_label_gain;
        const double paired_discount = fabs(high_discount - low_discount);
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        if constexpr (NORM) {
          if (scale_by_delta_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
        }
        double p_lambda = LambdarankSigmoid(tables, delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);
        p_lambda *= neg_sigmoid * delta_pair_NDCG;
        p_hessian *= sigmoid_sq * delta_pair_NDCG;
        if (slot_is_high) {
          sum_lambda += static_cast<score_t>(p_lambda);
        } else {
          sum_lambda -= static_cast<score_t>(p_lambda);
        }
        sum_hessian += static_cast<score_t>(p_hessian);
      }

      // (r, j) for j > r: rank r is the "i" of CPU's loop.
      if (r < num_items_i) {
        for (data_size_t j = r + 1; j < query_item_count; ++j) {
          const double j_score = shared_scores[j];
          if (j_score == kMinScore) continue;
          const label_t j_label = get_label(j);
          if (r_label == j_label) continue;
          const bool slot_is_high = (r_label > j_label);
          const double j_label_gain = label_gain_ptr[static_cast<int>(j_label)];
          const double j_discount = get_discount(j);
          const double high_label_gain = slot_is_high ? r_label_gain : j_label_gain;
          const double low_label_gain = slot_is_high ? j_label_gain : r_label_gain;
          const double high_score = slot_is_high ? r_score : j_score;
          const double low_score = slot_is_high ? j_score : r_score;
          const double high_discount = slot_is_high ? r_discount : j_discount;
          const double low_discount = slot_is_high ? j_discount : r_discount;
          const double delta_score = high_score - low_score;
          const double dcg_gap = high_label_gain - low_label_gain;
          const double paired_discount = fabs(high_discount - low_discount);
          double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
          if constexpr (NORM) {
            if (scale_by_delta_score) {
              delta_pair_NDCG /= (0.01f + fabs(delta_score));
            }
          }
          double p_lambda = LambdarankSigmoid(tables, delta_score);
          double p_hessian = p_lambda * (1.0f - p_lambda);
          p_lambda *= neg_sigmoid * delta_pair_NDCG;
          p_hessian *= sigmoid_sq * delta_pair_NDCG;
          if (slot_is_high) {
            sum_lambda += static_cast<score_t>(p_lambda);
          } else {
            sum_lambda -= static_cast<score_t>(p_lambda);
          }
          sum_hessian += static_cast<score_t>(p_hessian);
        }
      }
    }
    if constexpr (NORM) {
      cuda_out_gradients_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_lambda) * norm_factor);
      cuda_out_hessians_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_hessian) * norm_factor);
    } else {
      cuda_out_gradients_pointer[slot] = sum_lambda;
      cuda_out_hessians_pointer[slot] = sum_hessian;
    }
  }
}


// Deterministic counterpart of GetGradientsKernel_LambdarankNDCG_Sorted (for
// queries whose item count exceeds the in-shared-memory sort capacity).
template <bool NORM>
__global__ void GetGradientsKernel_LambdarankNDCG_Sorted_Deterministic(
    const double* cuda_scores, const int* cuda_item_indices_buffer, const label_t* cuda_labels, const data_size_t /*num_data*/,
    const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
    const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
    const LambdarankLambdaTables tables,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  extern __shared__ double shared_label_gain[];
  constexpr size_t kPhaseASmemBytes =
      NORM ? (2 * static_cast<size_t>(DET_LAMBDARANK_SORTED_BLOCK_DIM) * sizeof(double) + sizeof(double)) : 0;
  // Leave 1024 bytes of headroom under the 48 KB default per-block SMEM limit.
  static_assert(
      kPhaseASmemBytes + 1024 * sizeof(double) + 1024 <= 49152,
      "Sorted deterministic LambdaRank kernel static + max dynamic shared_label_gain must fit 48 KB");

  const data_size_t query_index = static_cast<data_size_t>(blockIdx.x);
  if (query_index >= num_queries) {
    return;
  }
  const data_size_t query_start = cuda_query_boundaries[query_index];
  const data_size_t query_end = cuda_query_boundaries[query_index + 1];
  const data_size_t query_item_count = query_end - query_start;
  // an empty query (a 0 in group= or in a .query file) has no documents: the code below reads its best and its
  // worst document (index -1); the CPU objective returns early the same way (50241dbc). Uniform across the block.
  if (query_item_count <= 0) {
    return;
  }

  const double* label_gain_ptr = cuda_label_gain;
  if (num_rank_label > 0 && num_rank_label <= 1024) {
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_rank_label); i += DET_LAMBDARANK_SORTED_BLOCK_DIM) {
      shared_label_gain[i] = cuda_label_gain[i];
    }
    __syncthreads();
    label_gain_ptr = shared_label_gain;
  }

  const double inverse_max_dcg = cuda_inverse_max_dcgs[query_index];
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
  const bool scale_by_delta_score = NORM && (best_score != worst_score);
  const double neg_sigmoid = -sigmoid;
  const double sigmoid_sq = sigmoid * sigmoid;

  const data_size_t num_items_i = min(query_item_count - 1, truncation_level);

  // Phase A (only when NORM is true): double-buffered sequential sum matching CPU order to the bit.
  double norm_factor = 1.0;
  if constexpr (NORM) {
    __shared__ double shared_pair_terms[2][DET_LAMBDARANK_SORTED_BLOCK_DIM];
    __shared__ double shared_sum_lambdas;
    double sequential_sum_lambdas = 0.0;  // thread 0's running sum
    int cur_buf = 0;
    data_size_t prev_chunk = 0;
    for (data_size_t i = 0; i < num_items_i; ++i) {
      const data_size_t i_orig = cuda_item_indices_buffer_pointer[i];
      const double i_score = cuda_scores_pointer[i_orig];
      if (i_score == kMinScore) {
        continue;  // uniform across the block
      }
      const label_t i_label = cuda_label_pointer[i_orig];
      const double i_label_gain = label_gain_ptr[static_cast<int>(i_label)];
      const double i_discount = tables.discount[i];
      for (data_size_t base = i + 1; base < query_item_count; base += DET_LAMBDARANK_SORTED_BLOCK_DIM) {
        const data_size_t j = base + static_cast<data_size_t>(threadIdx.x);
        double term = 0.0;
        if (j < query_item_count) {
          const data_size_t j_orig = cuda_item_indices_buffer_pointer[j];
          const double j_score = cuda_scores_pointer[j_orig];
          if (j_score != kMinScore) {
            const label_t j_label = cuda_label_pointer[j_orig];
            if (i_label != j_label) {
              const bool i_is_high = (i_label > j_label);
              const double j_label_gain = label_gain_ptr[static_cast<int>(j_label)];
              const double j_discount = tables.discount[j];
              const double high_score = i_is_high ? i_score : j_score;
              const double low_score = i_is_high ? j_score : i_score;
              const double high_label_gain = i_is_high ? i_label_gain : j_label_gain;
              const double low_label_gain = i_is_high ? j_label_gain : i_label_gain;
              const double high_discount = i_is_high ? i_discount : j_discount;
              const double low_discount = i_is_high ? j_discount : i_discount;
              const double delta_score = high_score - low_score;
              const double dcg_gap = high_label_gain - low_label_gain;
              const double paired_discount = fabs(high_discount - low_discount);
              double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
              if (scale_by_delta_score) {
                delta_pair_NDCG /= (0.01f + fabs(delta_score));
              }
              double p_lambda = LambdarankSigmoid(tables, delta_score);
              p_lambda *= neg_sigmoid * delta_pair_NDCG;
              term = 2 * p_lambda;
            }
          }
        }
        shared_pair_terms[cur_buf][threadIdx.x] = term;
        if (threadIdx.x == 0 && prev_chunk > 0) {
          const int prev_buf = cur_buf ^ 1;
          for (data_size_t k = 0; k < prev_chunk; ++k) {
            sequential_sum_lambdas -= shared_pair_terms[prev_buf][k];
          }
        }
        prev_chunk = min(static_cast<data_size_t>(DET_LAMBDARANK_SORTED_BLOCK_DIM), query_item_count - base);
        cur_buf ^= 1;
        __syncthreads();
      }
    }
    if (threadIdx.x == 0) {
      if (prev_chunk > 0) {
        const int prev_buf = cur_buf ^ 1;
        for (data_size_t k = 0; k < prev_chunk; ++k) {
          sequential_sum_lambdas -= shared_pair_terms[prev_buf][k];
        }
      }
      shared_sum_lambdas = sequential_sum_lambdas;
    }
    __syncthreads();
    const double sum_lambdas = shared_sum_lambdas;
    if (sum_lambdas > 0) {
      norm_factor = log2(1.0 + sum_lambdas) / sum_lambdas;
    }
  }

  // Phase B: one output slot per thread, the slot's pairs accumulated in CPU order.
  for (data_size_t r = static_cast<data_size_t>(threadIdx.x);
       r < query_item_count; r += DET_LAMBDARANK_SORTED_BLOCK_DIM) {
    const data_size_t slot = cuda_item_indices_buffer_pointer[r];
    const double r_score = cuda_scores_pointer[slot];
    score_t sum_lambda = 0.0f;
    score_t sum_hessian = 0.0f;
    if (r_score != kMinScore) {
      const label_t r_label = cuda_label_pointer[slot];
      const double r_label_gain = label_gain_ptr[static_cast<int>(r_label)];
      const double r_discount = tables.discount[r];

      auto accumulate_other = [&](const data_size_t other_rank) {
        const data_size_t other_orig = cuda_item_indices_buffer_pointer[other_rank];
        const double other_score = cuda_scores_pointer[other_orig];
        if (other_score == kMinScore) {
          return;
        }
        const label_t other_label = cuda_label_pointer[other_orig];
        if (other_label == r_label) {
          return;
        }
        const bool slot_is_high = (r_label > other_label);
        const double other_label_gain = label_gain_ptr[static_cast<int>(other_label)];
        const double other_discount = tables.discount[other_rank];
        const double high_score = slot_is_high ? r_score : other_score;
        const double low_score = slot_is_high ? other_score : r_score;
        const double high_label_gain = slot_is_high ? r_label_gain : other_label_gain;
        const double low_label_gain = slot_is_high ? other_label_gain : r_label_gain;
        const double high_discount = slot_is_high ? r_discount : other_discount;
        const double low_discount = slot_is_high ? other_discount : r_discount;
        const double delta_score = high_score - low_score;
        const double dcg_gap = high_label_gain - low_label_gain;
        const double paired_discount = fabs(high_discount - low_discount);
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        if constexpr (NORM) {
          if (scale_by_delta_score) {
            delta_pair_NDCG /= (0.01f + fabs(delta_score));
          }
        }
        double p_lambda = LambdarankSigmoid(tables, delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);
        p_lambda *= neg_sigmoid * delta_pair_NDCG;
        p_hessian *= sigmoid_sq * delta_pair_NDCG;
        if (slot_is_high) {
          sum_lambda += static_cast<score_t>(p_lambda);
        } else {
          sum_lambda -= static_cast<score_t>(p_lambda);
        }
        sum_hessian += static_cast<score_t>(p_hessian);
      };

      // (i, r): the slot as the pair's second item
      const data_size_t i_end = min(r, num_items_i);
      for (data_size_t i = 0; i < i_end; ++i) {
        accumulate_other(i);
      }
      // (r, j): the slot as the pair's first item
      if (r < num_items_i) {
        for (data_size_t j = r + 1; j < query_item_count; ++j) {
          accumulate_other(j);
        }
      }
    }
    if constexpr (NORM) {
      cuda_out_gradients_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_lambda) * norm_factor);
      cuda_out_hessians_pointer[slot] = static_cast<score_t>(static_cast<double>(sum_hessian) * norm_factor);
    } else {
      cuda_out_gradients_pointer[slot] = sum_lambda;
      cuda_out_hessians_pointer[slot] = sum_hessian;
    }
  }
}


namespace {

template <int BLOCK_DIM, int MAX_ITEMS>
void LaunchDeterministicLambdarankKernel(
    const bool norm, const size_t shared_label_gain_bytes,
    const double* score, const label_t* cuda_labels, const data_size_t num_data,
    const data_size_t num_queries, const data_size_t* cuda_query_boundaries, const double* cuda_inverse_max_dcgs,
    const double sigmoid, const int truncation_level, const double* cuda_label_gain, const data_size_t num_rank_label,
    const LambdarankLambdaTables& tables,
    score_t* gradients, score_t* hessians) {
  if (norm) {
    GetGradientsKernel_LambdarankNDCG_Deterministic<BLOCK_DIM, MAX_ITEMS, true>
        <<<num_queries, BLOCK_DIM, shared_label_gain_bytes>>>(
            score, cuda_labels, num_data,
            num_queries, cuda_query_boundaries, cuda_inverse_max_dcgs,
            sigmoid, truncation_level, cuda_label_gain, num_rank_label,
            tables, gradients, hessians);
  } else {
    GetGradientsKernel_LambdarankNDCG_Deterministic<BLOCK_DIM, MAX_ITEMS, false>
        <<<num_queries, BLOCK_DIM, shared_label_gain_bytes>>>(
            score, cuda_labels, num_data,
            num_queries, cuda_query_boundaries, cuda_inverse_max_dcgs,
            sigmoid, truncation_level, cuda_label_gain, num_rank_label,
            tables, gradients, hessians);
  }
}

}  // namespace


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
  if (num_queries_ <= 0) {
    return;
  }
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

  if (deterministic_) {
    if (max_items_in_query_aligned_ <= 64) {
      LaunchDeterministicLambdarankKernel<64, 64>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else if (max_items_in_query_aligned_ <= 128) {
      LaunchDeterministicLambdarankKernel<128, 128>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else if (max_items_in_query_aligned_ <= 256) {
      LaunchDeterministicLambdarankKernel<256, 256>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else if (max_items_in_query_aligned_ <= 512) {
      LaunchDeterministicLambdarankKernel<512, 512>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else if (max_items_in_query_aligned_ <= 1024) {
      LaunchDeterministicLambdarankKernel<1024, 1024>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else if (max_items_in_query_aligned_ <= 2048) {
      LaunchDeterministicLambdarankKernel<1024, 2048>(
          norm_, shared_label_gain_bytes,
          score, cuda_labels_, num_data_,
          num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
          sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
          lambda_tables_, gradients, hessians);
    } else {
      BitonicArgSortItemsGlobal(score, num_queries_, cuda_query_boundaries_, cuda_item_indices_buffer_.RawData());
      if (norm_) {
        GetGradientsKernel_LambdarankNDCG_Sorted_Deterministic<true>
            <<<num_queries_, DET_LAMBDARANK_SORTED_BLOCK_DIM, shared_label_gain_bytes>>>(
                score, cuda_item_indices_buffer_.RawData(), cuda_labels_, num_data_,
                num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
                sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
                lambda_tables_, gradients, hessians);
      } else {
        GetGradientsKernel_LambdarankNDCG_Sorted_Deterministic<false>
            <<<num_queries_, DET_LAMBDARANK_SORTED_BLOCK_DIM, shared_label_gain_bytes>>>(
                score, cuda_item_indices_buffer_.RawData(), cuda_labels_, num_data_,
                num_queries_, cuda_query_boundaries_, cuda_inverse_max_dcgs_.RawData(),
                sigmoid_, truncation_level_, cuda_label_gain_.RawData(), num_rank_label,
                lambda_tables_, gradients, hessians);
      }
    }
  } else {
    if (max_items_in_query_aligned_ <= 1024) {
      GetGradientsKernel_LambdarankNDCG<false>
          <<<num_blocks, max_items_in_query_aligned_, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    } else if (max_items_in_query_aligned_ <= 2048) {
      GetGradientsKernel_LambdarankNDCG<true>
          <<<num_blocks, 1024, shared_label_gain_bytes>>>(GetGradientsKernel_LambdarankNDCG_ARGS);
    } else {
      BitonicArgSortItemsGlobal(score, num_queries_, cuda_query_boundaries_, cuda_item_indices_buffer_.RawData());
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


__device__ __forceinline__ double CUDAPhi(const label_t l, double g) {
  return pow(2.0f, static_cast<double>(l)) - g;
}

template <size_t SHARED_MEMORY_SIZE>
__global__ void GetGradientsKernel_RankXENDCG_SharedMemory(
  const double* cuda_scores,
  const label_t* cuda_labels,
  const double* cuda_item_rands,
  const data_size_t num_data,
  const data_size_t num_queries,
  const data_size_t* cuda_query_boundaries,
  score_t* cuda_out_gradients,
  score_t* cuda_out_hessians) {
  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const data_size_t item_index_start = cuda_query_boundaries[query_index];
    const data_size_t item_index_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = item_index_end - item_index_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + item_index_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + item_index_start;
    const label_t* cuda_labels_pointer = cuda_labels + item_index_start;
    const double* cuda_scores_pointer = cuda_scores + item_index_start;
    const double* cuda_item_rands_pointer = cuda_item_rands + item_index_start;
    const data_size_t block_reduce_size = query_item_count >= 1024 ? 1024 : query_item_count;
    __shared__ double shared_rho[SHARED_MEMORY_SIZE];
    // assert that warpSize == 32
    __shared__ double shared_buffer[1024 / WARPSIZE];
    __shared__ double shared_params[SHARED_MEMORY_SIZE];
    __shared__ score_t shared_lambdas[SHARED_MEMORY_SIZE];
    __shared__ double reduce_result;
    if (query_item_count <= 1) {
      for (data_size_t i = 0; i < query_item_count; ++i) {
        cuda_out_gradients_pointer[i] = 0.0f;
        cuda_out_hessians_pointer[i] = 0.0f;
      }
      __syncthreads();
    } else {
      // compute softmax
      double thread_reduce_result = kMinScore;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double rho = cuda_scores_pointer[i];
        shared_rho[i] = rho;
        if (rho > thread_reduce_result) {
          thread_reduce_result = rho;
        }
      }
      __syncthreads();
      thread_reduce_result = ShuffleReduceMax<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double exp_value = exp(shared_rho[i] - reduce_result);
        shared_rho[i] = exp_value;
        thread_reduce_result += exp_value;
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        shared_rho[i] /= reduce_result;
      }
      __syncthreads();

      // compute params
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double param_value = CUDAPhi(cuda_labels_pointer[i], cuda_item_rands_pointer[i]);
        shared_params[i] = param_value;
        thread_reduce_result += param_value;
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
        reduce_result = 1.0f / max(kEpsilon, reduce_result);
      }
      __syncthreads();
      const double inv_denominator = reduce_result;
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double term = -shared_params[i] * inv_denominator + shared_rho[i];
        shared_lambdas[i] = static_cast<score_t>(term);
        shared_params[i] = term / (1.0f - shared_rho[i]);
        thread_reduce_result += shared_params[i];
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      const double sum_l1 = reduce_result;
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double term = shared_rho[i] * (sum_l1 - shared_params[i]);
        shared_lambdas[i] += static_cast<score_t>(term);
        shared_params[i] = term / (1.0f - shared_rho[i]);
        thread_reduce_result += shared_params[i];
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      const double sum_l2 = reduce_result;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        shared_lambdas[i] += static_cast<score_t>(shared_rho[i] * (sum_l2 - shared_params[i]));
        cuda_out_hessians_pointer[i] = static_cast<score_t>(shared_rho[i] * (1.0f - shared_rho[i]));
      }
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        cuda_out_gradients_pointer[i] = shared_lambdas[i];
      }
      __syncthreads();
    }
  }
}

__global__ void GetGradientsKernel_RankXENDCG_GlobalMemory(
  const double* cuda_scores,
  const label_t* cuda_labels,
  const double* cuda_item_rands,
  const data_size_t num_data,
  const data_size_t num_queries,
  const data_size_t* cuda_query_boundaries,
  double* cuda_params_buffer,
  score_t* cuda_out_gradients,
  score_t* cuda_out_hessians) {
  const data_size_t query_index_start = static_cast<data_size_t>(blockIdx.x) * NUM_QUERY_PER_BLOCK;
  const data_size_t query_index_end = min(query_index_start + NUM_QUERY_PER_BLOCK, num_queries);
  for (data_size_t query_index = query_index_start; query_index < query_index_end; ++query_index) {
    const data_size_t item_index_start = cuda_query_boundaries[query_index];
    const data_size_t item_index_end = cuda_query_boundaries[query_index + 1];
    const data_size_t query_item_count = item_index_end - item_index_start;
    score_t* cuda_out_gradients_pointer = cuda_out_gradients + item_index_start;
    score_t* cuda_out_hessians_pointer = cuda_out_hessians + item_index_start;
    const label_t* cuda_labels_pointer = cuda_labels + item_index_start;
    const double* cuda_scores_pointer = cuda_scores + item_index_start;
    const double* cuda_item_rands_pointer = cuda_item_rands + item_index_start;
    double* cuda_params_buffer_pointer = cuda_params_buffer + item_index_start;
    const data_size_t block_reduce_size = query_item_count > 1024 ? 1024 : query_item_count;
    // assert that warpSize == 32, so we use buffer size 1024 / 32 = 32
    __shared__ double shared_buffer[1024 / WARPSIZE];
    __shared__ double reduce_result;
    if (query_item_count <= 1) {
      for (data_size_t i = 0; i < query_item_count; ++i) {
        cuda_out_gradients_pointer[i] = 0.0f;
        cuda_out_hessians_pointer[i] = 0.0f;
      }
      __syncthreads();
    } else {
      // compute softmax
      double thread_reduce_result = kMinScore;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double rho = cuda_scores_pointer[i];
        if (rho > thread_reduce_result) {
          thread_reduce_result = rho;
        }
      }
      __syncthreads();
      thread_reduce_result = ShuffleReduceMax<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double exp_value = exp(cuda_scores_pointer[i] - reduce_result);
        cuda_out_hessians_pointer[i] = exp_value;
        thread_reduce_result += exp_value;
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      // store probability into hessians
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        cuda_out_hessians_pointer[i] /= reduce_result;
      }
      __syncthreads();

      // compute params
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double param_value = CUDAPhi(cuda_labels_pointer[i], cuda_item_rands_pointer[i]);
        cuda_params_buffer_pointer[i] = param_value;
        thread_reduce_result += param_value;
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
        reduce_result = 1.0f / max(kEpsilon, reduce_result);
      }
      __syncthreads();
      const double inv_denominator = reduce_result;
      thread_reduce_result = 0.0f;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double term = -cuda_params_buffer_pointer[i] * inv_denominator + cuda_out_hessians_pointer[i];
        cuda_out_gradients_pointer[i] = static_cast<score_t>(term);
        const double param = term / (1.0f - cuda_out_hessians_pointer[i]);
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
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double term = cuda_out_hessians_pointer[i] * (sum_l1 - cuda_params_buffer_pointer[i]);
        cuda_out_gradients_pointer[i] += static_cast<score_t>(term);
        const double param = term / (1.0f - cuda_out_hessians_pointer[i]);
        cuda_params_buffer_pointer[i] = param;
        thread_reduce_result += param;
      }
      thread_reduce_result = ShuffleReduceSum<double>(thread_reduce_result, shared_buffer, block_reduce_size);
      if (threadIdx.x == 0) {
        reduce_result = thread_reduce_result;
      }
      __syncthreads();
      const double sum_l2 = reduce_result;
      for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < query_item_count; i += static_cast<data_size_t>(blockDim.x)) {
        const double prob = cuda_out_hessians_pointer[i];
        cuda_out_gradients_pointer[i] += static_cast<score_t>(prob * (sum_l2 - cuda_params_buffer_pointer[i]));
        cuda_out_hessians_pointer[i] = static_cast<score_t>(prob * (1.0f - prob));
      }
      __syncthreads();
    }
  }
}

// one block per query: item t gets Random::NextFloat's value after t + 1 steps of the query's generator (RandInt16
// takes bits 16-30 of the new state); thread 0 then moves the state past the query's items, as the CPU loop does
__global__ void GenerateItemRandsKernel_RankXENDCG(const data_size_t* cuda_query_boundaries, uint32_t* query_rand_states,
                                                   double* item_rands) {
  const data_size_t query_index = static_cast<data_size_t>(blockIdx.x);
  const data_size_t item_start = cuda_query_boundaries[query_index];
  const data_size_t item_count = cuda_query_boundaries[query_index + 1] - item_start;
  const uint32_t state = query_rand_states[query_index];
  // every thread holds the state before thread 0 advances it below
  __syncthreads();
  for (data_size_t t = static_cast<data_size_t>(threadIdx.x); t < item_count; t += static_cast<data_size_t>(blockDim.x)) {
    const uint32_t x = CUDARandom::AdvanceState(state, static_cast<uint32_t>(t) + 1u);
    item_rands[item_start + t] = static_cast<double>(CUDARandom::FloatFromState(x));
  }
  if (threadIdx.x == 0) {
    query_rand_states[query_index] = CUDARandom::AdvanceState(state, static_cast<uint32_t>(item_count));
  }
}

void CUDARankXENDCG::LaunchGenerateItemRandsKernel() const {
  if (num_queries_ <= 0) {
    return;
  }
  GenerateItemRandsKernel_RankXENDCG<<<num_queries_, 256>>>(cuda_query_boundaries_, cuda_query_rand_states_.RawData(),
                                                            cuda_item_rands_.RawData());
}

void CUDARankXENDCG::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  LaunchGenerateItemRandsKernel();

  const int num_blocks = (num_queries_ + NUM_QUERY_PER_BLOCK - 1) / NUM_QUERY_PER_BLOCK;
  if (max_items_in_query_aligned_ <= 1024) {
    GetGradientsKernel_RankXENDCG_SharedMemory<1024><<<num_blocks, max_items_in_query_aligned_>>>(
      score,
      cuda_labels_,
      cuda_item_rands_.RawData(),
      num_data_,
      num_queries_,
      cuda_query_boundaries_,
      gradients,
      hessians);
  } else if (max_items_in_query_aligned_ <= 2 * 1024) {
    GetGradientsKernel_RankXENDCG_SharedMemory<2 * 1024><<<num_blocks, 1024>>>(
      score,
      cuda_labels_,
      cuda_item_rands_.RawData(),
      num_data_,
      num_queries_,
      cuda_query_boundaries_,
      gradients,
      hessians);
  } else {
    GetGradientsKernel_RankXENDCG_GlobalMemory<<<num_blocks, 1024>>>(
      score,
      cuda_labels_,
      cuda_item_rands_.RawData(),
      num_data_,
      num_queries_,
      cuda_query_boundaries_,
      cuda_params_buffer_.RawData(),
      gradients,
      hessians);
  }
}


}  // namespace Falcata

#endif  // USE_CUDA
