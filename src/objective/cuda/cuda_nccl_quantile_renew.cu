/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#if defined(USE_CUDA) && defined(USE_NCCL)

#include "cuda_nccl_quantile_renew.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_exact_sum.hu>

#include <cmath>
#include <cstdint>

namespace Falcata {
namespace {

constexpr int kRadixBins = 256;
constexpr int kQuantileBlockThreads = 256;

struct UnweightedLeafState {
  uint64_t total_count;
  uint64_t prefix_lo;
  uint64_t prefix_hi;
  uint64_t rem_lo;
  double bias;
  uint8_t need_two;
  uint8_t split;
  uint8_t active;
};

struct WeightedLeafState {
  uint64_t total_count;
  uint64_t raw_count;
  double total_weight;
  double threshold;
  double w_lt;
  double w_eq;
  uint64_t cnt_lt;
  uint64_t cnt_eq;
  uint64_t prefix_pos;
  uint64_t prefix_prev;
  uint8_t has_prev;
  uint8_t active;
};

__device__ __forceinline__ uint64_t EncodeDoubleKey(const double v) {
  return detail::RadixKeyTraits<double>::Encode(v == 0.0 ? 0.0 : v);
}

__device__ __forceinline__ double DecodeDoubleKey(const uint64_t k) {
  return detail::RadixKeyTraits<double>::Decode(k);
}

// ---------- Unweighted multi-leaf 8-pass radix select ----------

__global__ void UnweightedInitCountsKernel(
    const double* __restrict__ score,
    const label_t* __restrict__ label,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    uint64_t* __restrict__ out_counts) {
  const int leaf = static_cast<int>(blockIdx.x);
  const data_size_t start = data_start_in_leaf[leaf];
  const data_size_t n = num_data_in_leaf[leaf];
  uint64_t local_cnt = 0;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n;
       i += static_cast<data_size_t>(blockDim.x)) {
    const data_size_t row = data_indices_in_leaf[start + i];
    const double r = static_cast<double>(label[row]) - score[row];
    if (!isnan(r)) {
      ++local_cnt;
    }
  }
  __shared__ uint64_t s_buf[WARPSIZE];
  const uint64_t total = ShuffleReduceSum<uint64_t>(local_cnt, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    out_counts[leaf] = total;
  }
}

__global__ void UnweightedInitStateKernel(
    const uint64_t* __restrict__ global_counts,
    const int num_leaves,
    const double alpha,
    UnweightedLeafState* __restrict__ states) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const uint64_t len = global_counts[leaf];
  UnweightedLeafState st;
  st.total_count = len;
  st.prefix_lo = 0ULL;
  st.prefix_hi = 0ULL;
  st.rem_lo = 0ULL;
  st.bias = 0.0;
  st.need_two = 0u;
  st.split = 0u;
  st.active = (len > 0ULL) ? 1u : 0u;
  if (len > 1ULL) {
    // Matches PercentileDevice<double, ..., ASCENDING=false, USE_WEIGHT=false>
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1ULL);
    if (!isfinite(float_pos) || float_pos < 0.0) {
      st.rem_lo = len - 1ULL;
    } else {
      const uint64_t pos = static_cast<uint64_t>(float_pos) + 1ULL;
      if (pos < 1ULL) {
        st.rem_lo = len - 1ULL;
      } else if (pos >= len) {
        st.rem_lo = 0ULL;
      } else {
        st.need_two = 1u;
        st.rem_lo = len - 1ULL - pos;
        st.bias = float_pos - static_cast<double>(pos - 1ULL);
      }
    }
  }
  states[leaf] = st;
}

__global__ void UnweightedRadixHistKernel(
    const double* __restrict__ score,
    const label_t* __restrict__ label,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    const UnweightedLeafState* __restrict__ states,
    const int shift,
    const uint64_t prefix_mask,
    uint64_t* __restrict__ out_hist) {
  const int leaf = static_cast<int>(blockIdx.x);
  const UnweightedLeafState st = states[leaf];
  __shared__ unsigned long long s_hist_lo[kRadixBins];  // NOLINT(runtime/int)
  __shared__ unsigned long long s_hist_hi[kRadixBins];  // NOLINT(runtime/int)
  s_hist_lo[threadIdx.x] = 0ULL;
  s_hist_hi[threadIdx.x] = 0ULL;
  __syncthreads();

  if (st.active != 0u) {
    const data_size_t start = data_start_in_leaf[leaf];
    const data_size_t n = num_data_in_leaf[leaf];
    for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n;
         i += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = data_indices_in_leaf[start + i];
      const double r = static_cast<double>(label[row]) - score[row];
      if (isnan(r)) {
        continue;
      }
      const uint64_t k = EncodeDoubleKey(r);
      const uint64_t masked = k & prefix_mask;
      if (masked == st.prefix_lo) {
        const unsigned int bucket = static_cast<unsigned int>((k >> shift) & 0xFFULL);
        atomicAdd(&s_hist_lo[bucket], 1ULL);
      }
      if (st.split != 0u && masked == st.prefix_hi) {
        const unsigned int bucket = static_cast<unsigned int>((k >> shift) & 0xFFULL);
        atomicAdd(&s_hist_hi[bucket], 1ULL);
      }
    }
  }
  __syncthreads();
  uint64_t* dst = out_hist + static_cast<size_t>(leaf) * (2 * kRadixBins);
  dst[threadIdx.x] = static_cast<uint64_t>(s_hist_lo[threadIdx.x]);
  dst[kRadixBins + threadIdx.x] = static_cast<uint64_t>(s_hist_hi[threadIdx.x]);
}

__global__ void UnweightedRadixAdvanceKernel(
    const uint64_t* __restrict__ global_hist,
    const int num_leaves,
    const int shift,
    UnweightedLeafState* __restrict__ states) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  UnweightedLeafState st = states[leaf];
  if (st.active == 0u) {
    return;
  }
  const uint64_t* h_lo = global_hist + static_cast<size_t>(leaf) * (2 * kRadixBins);
  const uint64_t* h_hi = h_lo + kRadixBins;
  const uint64_t old_prefix_lo = st.prefix_lo;

  uint64_t cum = 0ULL;
  int b_lo = 0;
  for (int b = 0; b < kRadixBins; ++b) {
    const uint64_t c = h_lo[b];
    if (cum + c > st.rem_lo) {
      b_lo = b;
      break;
    }
    cum += c;
    b_lo = b;
  }
  const uint64_t c_lo = h_lo[b_lo];
  st.rem_lo -= cum;
  st.prefix_lo = old_prefix_lo | (static_cast<uint64_t>(b_lo) << shift);

  if (st.need_two != 0u) {
    if (st.split == 0u) {
      if (st.rem_lo + 1ULL < c_lo) {
        st.prefix_hi = st.prefix_lo;
      } else {
        st.split = 1u;
        int b_hi = b_lo;
        for (int b = b_lo + 1; b < kRadixBins; ++b) {
          if (h_lo[b] > 0ULL) {
            b_hi = b;
            break;
          }
        }
        st.prefix_hi = old_prefix_lo | (static_cast<uint64_t>(b_hi) << shift);
      }
    } else {
      int b_hi = 0;
      for (int b = 0; b < kRadixBins; ++b) {
        if (h_hi[b] > 0ULL) {
          b_hi = b;
          break;
        }
      }
      st.prefix_hi |= (static_cast<uint64_t>(b_hi) << shift);
    }
  }
  states[leaf] = st;
}

__global__ void UnweightedFinalizeKernel(
    const UnweightedLeafState* __restrict__ states,
    const int num_leaves,
    const bool zero_if_empty,
    double* __restrict__ leaf_out,
    const int leaf_stride,
    const int leaf_offset,
    double* __restrict__ leaf_scalar_out) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const UnweightedLeafState st = states[leaf];
  if (st.active == 0u) {
    if (zero_if_empty) {
      leaf_out[static_cast<size_t>(leaf) * static_cast<size_t>(leaf_stride) +
               static_cast<size_t>(leaf_offset)] = 0.0;
      if (leaf_scalar_out != nullptr) {
        leaf_scalar_out[leaf] = 0.0;
      }
    }
    return;
  }
  const double val_lo = DecodeDoubleKey(st.prefix_lo);
  double val = val_lo;
  if (st.need_two != 0u) {
    const double val_hi = DecodeDoubleKey(st.prefix_hi);
    // ASCENDING=false: v1 = val_hi, v2 = val_lo
    val = val_hi - (val_hi - val_lo) * st.bias;
  }
  leaf_out[static_cast<size_t>(leaf) * static_cast<size_t>(leaf_stride) +
           static_cast<size_t>(leaf_offset)] = val;
  if (leaf_scalar_out != nullptr) {
    leaf_scalar_out[leaf] = val;
  }
}

// ---------- Weighted multi-leaf 8-pass radix select ----------

template <bool DETERMINISTIC>
__global__ void WeightedInitTotalsKernel(
    const double* __restrict__ score,
    const label_t* __restrict__ label,
    const label_t* __restrict__ weight,
    const bool skip_nonpositive_weights,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    const int num_leaves,
    uint64_t* __restrict__ out_counts,
    double* __restrict__ out_weights) {
  constexpr int kExactDigits = ExactSumTraits<label_t>::kDigits;
  const int leaf = static_cast<int>(blockIdx.x);
  const data_size_t start = data_start_in_leaf[leaf];
  const data_size_t n = num_data_in_leaf[leaf];
  __shared__ ExactSumDigit s_w_exact[DETERMINISTIC ? kExactDigits : 1];
  __shared__ unsigned int s_w_nonfin;
  if constexpr (DETERMINISTIC) {
    if (threadIdx.x < static_cast<unsigned int>(kExactDigits)) {
      s_w_exact[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
      s_w_nonfin = 0u;
    }
    __syncthreads();
  }
  uint64_t local_cnt = 0ULL;
  double local_w = 0.0;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n;
       i += static_cast<data_size_t>(blockDim.x)) {
    const data_size_t row = data_indices_in_leaf[start + i];
    const double w = static_cast<double>(weight[row]);
    if (skip_nonpositive_weights && !(w > 0.0)) {
      continue;
    }
    const double r = static_cast<double>(label[row]) - score[row];
    if (isnan(r)) {
      continue;
    }
    ++local_cnt;
    if constexpr (DETERMINISTIC) {
      AtomicAddExactOrNonFinite<label_t, true>(s_w_exact, &s_w_nonfin, w);
    } else {
      local_w += w;
    }
  }
  __shared__ uint64_t s_cnt[WARPSIZE];
  __shared__ double s_w[DETERMINISTIC ? 1 : WARPSIZE];
  const uint64_t total_cnt = ShuffleReduceSum<uint64_t>(local_cnt, s_cnt, blockDim.x);
  __syncthreads();
  if constexpr (DETERMINISTIC) {
    if (threadIdx.x == 0) {
      out_counts[leaf] = total_cnt;
      out_counts[num_leaves + leaf] = static_cast<uint64_t>(n);
      out_weights[leaf] = ExactSumValueOrNonFinite<label_t>(s_w_exact, s_w_nonfin);
    }
  } else {
    const double total_w = ShuffleReduceSum<double>(local_w, s_w, blockDim.x);
    if (threadIdx.x == 0) {
      out_counts[leaf] = total_cnt;
      out_counts[num_leaves + leaf] = static_cast<uint64_t>(n);
      out_weights[leaf] = total_w;
    }
  }
}

__global__ void WeightedInitStateKernel(
    const uint64_t* __restrict__ global_counts,
    const double* __restrict__ global_weights,
    const int num_leaves,
    const double alpha,
    WeightedLeafState* __restrict__ states) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  WeightedLeafState st;
  st.total_count = global_counts[leaf];
  st.raw_count = global_counts[num_leaves + leaf];
  st.total_weight = global_weights[leaf];
  st.threshold = st.total_weight * alpha;
  st.w_lt = 0.0;
  st.w_eq = 0.0;
  st.cnt_lt = 0ULL;
  st.cnt_eq = 0ULL;
  st.prefix_pos = 0ULL;
  st.prefix_prev = 0ULL;
  st.has_prev = 0u;
  st.active = (st.total_count > 0ULL) ? 1u : 0u;
  states[leaf] = st;
}

template <bool DETERMINISTIC>
__global__ void WeightedRadixHistKernel(
    const double* __restrict__ score,
    const label_t* __restrict__ label,
    const label_t* __restrict__ weight,
    const bool skip_nonpositive_weights,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    const WeightedLeafState* __restrict__ states,
    const int shift,
    const uint64_t prefix_mask,
    ExactSumDigit* __restrict__ global_w_exact,
    unsigned int* __restrict__ global_w_nonfin,
    double* __restrict__ out_w_hist,
    uint64_t* __restrict__ out_cnt_hist) {
  const int leaf = static_cast<int>(blockIdx.x);
  const WeightedLeafState st = states[leaf];
  constexpr int kExactDigits = ExactSumTraits<label_t>::kDigits;
  constexpr bool kUseSmemExact = (sizeof(label_t) == sizeof(float));
  __shared__ unsigned long long s_cnt_pos[kRadixBins];   // NOLINT(runtime/int)
  __shared__ unsigned long long s_cnt_prev[kRadixBins];  // NOLINT(runtime/int)
  __shared__ double s_w_pos[DETERMINISTIC ? 1 : kRadixBins];
  __shared__ ExactSumDigit s_w_exact[(DETERMINISTIC && kUseSmemExact) ? (kRadixBins * kExactDigits) : 1];
  __shared__ unsigned int s_w_nonfin[(DETERMINISTIC && kUseSmemExact) ? kRadixBins : 1];
  if constexpr (!DETERMINISTIC) {
    s_w_pos[threadIdx.x] = 0.0;
  } else if constexpr (kUseSmemExact) {
    #pragma unroll
    for (int d = 0; d < kExactDigits; ++d) {
      s_w_exact[static_cast<int>(threadIdx.x) * kExactDigits + d] = 0;
    }
    s_w_nonfin[threadIdx.x] = 0u;
  }
  s_cnt_pos[threadIdx.x] = 0ULL;
  s_cnt_prev[threadIdx.x] = 0ULL;
  __syncthreads();

  ExactSumDigit* leaf_w_exact = (DETERMINISTIC && !kUseSmemExact)
      ? (global_w_exact + static_cast<size_t>(leaf) * kRadixBins * kExactDigits)
      : nullptr;
  unsigned int* leaf_w_nonfin = (DETERMINISTIC && !kUseSmemExact)
      ? (global_w_nonfin + static_cast<size_t>(leaf) * kRadixBins)
      : nullptr;

  if (st.active != 0u) {
    const data_size_t start = data_start_in_leaf[leaf];
    const data_size_t n = num_data_in_leaf[leaf];
    for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n;
         i += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = data_indices_in_leaf[start + i];
      const double w = static_cast<double>(weight[row]);
      if (skip_nonpositive_weights && !(w > 0.0)) {
        continue;
      }
      const double r = static_cast<double>(label[row]) - score[row];
      if (isnan(r)) {
        continue;
      }
      const uint64_t k = EncodeDoubleKey(r);
      const uint64_t masked = k & prefix_mask;
      if (masked == st.prefix_pos) {
        const unsigned int bucket = static_cast<unsigned int>((k >> shift) & 0xFFULL);
        if constexpr (!DETERMINISTIC) {
          atomicAdd(&s_w_pos[bucket], w);
        } else if constexpr (kUseSmemExact) {
          AtomicAddExactOrNonFinite<label_t, true>(
              s_w_exact + static_cast<size_t>(bucket) * kExactDigits, s_w_nonfin + bucket, w);
        } else {
          AtomicAddExactOrNonFinite<label_t, false>(
              leaf_w_exact + static_cast<size_t>(bucket) * kExactDigits, leaf_w_nonfin + bucket, w);
        }
        atomicAdd(&s_cnt_pos[bucket], 1ULL);
      }
      if (st.has_prev != 0u && masked == st.prefix_prev) {
        const unsigned int bucket = static_cast<unsigned int>((k >> shift) & 0xFFULL);
        atomicAdd(&s_cnt_prev[bucket], 1ULL);
      }
    }
  }
  __syncthreads();
  double* w_dst = out_w_hist + static_cast<size_t>(leaf) * kRadixBins;
  uint64_t* c_dst = out_cnt_hist + static_cast<size_t>(leaf) * (2 * kRadixBins);
  if constexpr (!DETERMINISTIC) {
    w_dst[threadIdx.x] = s_w_pos[threadIdx.x];
  } else if constexpr (kUseSmemExact) {
    w_dst[threadIdx.x] = ExactSumValueOrNonFinite<label_t>(
        s_w_exact + static_cast<size_t>(threadIdx.x) * kExactDigits, s_w_nonfin[threadIdx.x]);
  } else {
    w_dst[threadIdx.x] = ExactSumValueOrNonFinite<label_t>(
        leaf_w_exact + static_cast<size_t>(threadIdx.x) * kExactDigits, leaf_w_nonfin[threadIdx.x]);
  }
  c_dst[threadIdx.x] = static_cast<uint64_t>(s_cnt_pos[threadIdx.x]);
  c_dst[kRadixBins + threadIdx.x] = static_cast<uint64_t>(s_cnt_prev[threadIdx.x]);
}

__global__ void WeightedRadixAdvanceKernel(
    const double* __restrict__ global_w_hist,
    const uint64_t* __restrict__ global_cnt_hist,
    const int num_leaves,
    const int shift,
    WeightedLeafState* __restrict__ states) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  WeightedLeafState st = states[leaf];
  if (st.active == 0u) {
    return;
  }
  const double* w_pos = global_w_hist + static_cast<size_t>(leaf) * kRadixBins;
  const uint64_t* c_pos = global_cnt_hist + static_cast<size_t>(leaf) * (2 * kRadixBins);
  const uint64_t* c_prev = c_pos + kRadixBins;
  const uint64_t old_prefix_pos = st.prefix_pos;

  double cum_w = st.w_lt;
  uint64_t cum_c = st.cnt_lt;
  int b_pos = -1;
  int last_nonempty = -1;
  double last_w_before = st.w_lt;
  uint64_t last_c_before = st.cnt_lt;

  for (int b = 0; b < kRadixBins; ++b) {
    const uint64_t c = c_pos[b];
    if (c == 0ULL) {
      continue;
    }
    const double next_w = cum_w + w_pos[b];
    if (next_w > st.threshold) {
      b_pos = b;
      break;
    }
    last_nonempty = b;
    last_w_before = cum_w;
    last_c_before = cum_c;
    cum_w = next_w;
    cum_c += c;
  }

  if (b_pos < 0) {
    // Crossing did not occur strictly above threshold (e.g. alpha >= 1 or FP rounding at tail):
    // fall back to the last non-empty bucket matching PercentileDevice's min(found_pos, len - 1).
    b_pos = (last_nonempty >= 0) ? last_nonempty : 0;
    cum_w = last_w_before;
    cum_c = last_c_before;
  }

  // Check if any non-empty bucket strictly precedes b_pos at this byte position.
  int b_prev = -1;
  for (int b = b_pos - 1; b >= 0; --b) {
    if (c_pos[b] > 0ULL) {
      b_prev = b;
      break;
    }
  }

  if (b_prev >= 0) {
    st.has_prev = 1u;
    st.prefix_prev = old_prefix_pos | (static_cast<uint64_t>(b_prev) << shift);
  } else if (st.has_prev != 0u) {
    int max_b = 0;
    for (int b = kRadixBins - 1; b >= 0; --b) {
      if (c_prev[b] > 0ULL) {
        max_b = b;
        break;
      }
    }
    st.prefix_prev |= (static_cast<uint64_t>(max_b) << shift);
  }

  st.w_lt = cum_w;
  st.cnt_lt = cum_c;
  st.w_eq = w_pos[b_pos];
  st.cnt_eq = c_pos[b_pos];
  st.prefix_pos = old_prefix_pos | (static_cast<uint64_t>(b_pos) << shift);
  states[leaf] = st;
}

__global__ void WeightedFirstEqKeyKernel(
    const double* __restrict__ score,
    const label_t* __restrict__ label,
    const label_t* __restrict__ weight,
    const bool skip_nonpositive_weights,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    const WeightedLeafState* __restrict__ states,
    const uint64_t rank_hi,
    uint64_t* __restrict__ out_min_key) {
  const int leaf = static_cast<int>(blockIdx.x);
  const WeightedLeafState st = states[leaf];
  if (st.active == 0u || st.total_count <= 1ULL || st.has_prev == 0u || st.cnt_eq <= 1ULL) {
    if (threadIdx.x == 0) {
      out_min_key[leaf] = UINT64_MAX;
    }
    return;
  }
  const data_size_t start = data_start_in_leaf[leaf];
  const data_size_t n = num_data_in_leaf[leaf];
  uint64_t local_min = UINT64_MAX;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n;
       i += static_cast<data_size_t>(blockDim.x)) {
    const data_size_t row = data_indices_in_leaf[start + i];
    const double w = static_cast<double>(weight[row]);
    if (skip_nonpositive_weights && !(w > 0.0)) {
      continue;
    }
    const double r = static_cast<double>(label[row]) - score[row];
    if (isnan(r)) {
      continue;
    }
    if (EncodeDoubleKey(r) == st.prefix_pos) {
      const uint64_t cand = rank_hi | static_cast<uint64_t>(static_cast<uint32_t>(i));
      if (cand < local_min) {
        local_min = cand;
      }
    }
  }
  __shared__ uint64_t s_min[WARPSIZE];
  const uint64_t block_min = ShuffleReduceMin<uint64_t>(local_min, s_min, blockDim.x);
  if (threadIdx.x == 0) {
    out_min_key[leaf] = block_min;
  }
}

__global__ void WeightedFirstEqWeightKernel(
    const uint64_t* __restrict__ global_min_key,
    const label_t* __restrict__ weight,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    const int num_leaves,
    const uint64_t rank_hi,
    double* __restrict__ out_first_weight) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const uint64_t key = global_min_key[leaf];
  if (key != UINT64_MAX && (key & 0xFFFFFFFF00000000ULL) == rank_hi) {
    const data_size_t local_pos = static_cast<data_size_t>(key & 0xFFFFFFFFULL);
    const data_size_t row = data_indices_in_leaf[data_start_in_leaf[leaf] + local_pos];
    out_first_weight[leaf] = static_cast<double>(weight[row]);
  } else {
    out_first_weight[leaf] = 0.0;
  }
}

__global__ void WeightedFinalizeKernel(
    const WeightedLeafState* __restrict__ states,
    const double* __restrict__ first_eq_weight,
    const int num_leaves,
    const bool zero_if_empty,
    const bool preserve_zero_row_leaves,
    double* __restrict__ leaf_out,
    const int leaf_stride,
    const int leaf_offset,
    double* __restrict__ leaf_scalar_out) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const WeightedLeafState st = states[leaf];
  if (st.active == 0u) {
    if (zero_if_empty && (!preserve_zero_row_leaves || st.raw_count > 0ULL)) {
      leaf_out[static_cast<size_t>(leaf) * static_cast<size_t>(leaf_stride) +
               static_cast<size_t>(leaf_offset)] = 0.0;
      if (leaf_scalar_out != nullptr) {
        leaf_scalar_out[leaf] = 0.0;
      }
    }
    return;
  }
  const double v2 = DecodeDoubleKey(st.prefix_pos);
  double val = v2;
  if (st.total_count > 1ULL && st.has_prev != 0u) {
    const double v1 = DecodeDoubleKey(st.prefix_prev);
    if (st.cnt_eq <= 1ULL) {
      // Single row at v2: exact PercentileDevice check (pos == len - 1 returns v2).
      if (st.cnt_lt + 1ULL < st.total_count) {
        const double cdf_gap = st.w_eq;
        val = (cdf_gap >= 1.0) ? ((st.threshold - st.w_lt) / cdf_gap * (v2 - v1) + v1) : v1;
      }
    } else {
      // Multiple tied rows at v2: crossing only interpolates with v1 if it falls on the first
      // row at v2 in stable global (rank, row) order; any later crossing falls between (v2, v2).
      const double w_first = first_eq_weight[leaf];
      if (w_first > 0.0 && st.w_lt + w_first > st.threshold) {
        val = (w_first >= 1.0) ? ((st.threshold - st.w_lt) / w_first * (v2 - v1) + v1) : v1;
      }
    }
  }
  leaf_out[static_cast<size_t>(leaf) * static_cast<size_t>(leaf_stride) +
           static_cast<size_t>(leaf_offset)] = val;
  if (leaf_scalar_out != nullptr) {
    leaf_scalar_out[leaf] = val;
  }
}

}  // namespace

void NCCLRenewTreeOutputQuantileCUDA(
    ncclComm_t nccl_comm,
    const double* score,
    const label_t* label,
    const label_t* weight,
    const bool skip_nonpositive_weights,
    const bool zero_if_empty,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    const int num_leaves,
    const double alpha,
    double* leaf_out,
    const int leaf_stride,
    const int leaf_offset,
    double* leaf_scalar_out,
    const bool deterministic,
    const bool preserve_zero_row_leaves,
    const int nccl_rank) {
  if (num_leaves <= 0) {
    return;
  }
  const int state_blocks = CUDABlockCount(num_leaves, 256);

  if (weight == nullptr) {
    CUDAVector<uint64_t> counts(static_cast<size_t>(num_leaves));
    CUDAVector<UnweightedLeafState> states(static_cast<size_t>(num_leaves));
    CUDAVector<uint64_t> hist(static_cast<size_t>(num_leaves) * (2 * kRadixBins));

    UnweightedInitCountsKernel<<<num_leaves, kQuantileBlockThreads>>>(
        score, label, data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf, counts.RawData());
    NCCLAllReduce<uint64_t>(counts.RawDataReadOnly(), counts.RawData(),
                            static_cast<size_t>(num_leaves), ncclUint64, ncclSum, nccl_comm, nullptr);
    UnweightedInitStateKernel<<<state_blocks, 256>>>(
        counts.RawDataReadOnly(), num_leaves, alpha, states.RawData());

    for (int pass = 0; pass < 8; ++pass) {
      const int shift = 56 - 8 * pass;
      const uint64_t prefix_mask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
      UnweightedRadixHistKernel<<<num_leaves, kQuantileBlockThreads>>>(
          score, label, data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
          states.RawDataReadOnly(), shift, prefix_mask, hist.RawData());
      NCCLAllReduce<uint64_t>(hist.RawDataReadOnly(), hist.RawData(),
                              static_cast<size_t>(num_leaves) * (2 * kRadixBins),
                              ncclUint64, ncclSum, nccl_comm, nullptr);
      UnweightedRadixAdvanceKernel<<<state_blocks, 256>>>(
          hist.RawDataReadOnly(), num_leaves, shift, states.RawData());
    }

    UnweightedFinalizeKernel<<<state_blocks, 256>>>(
        states.RawDataReadOnly(), num_leaves, zero_if_empty,
        leaf_out, leaf_stride, leaf_offset, leaf_scalar_out);
  } else {
    CUDAVector<uint64_t> counts(static_cast<size_t>(num_leaves) * 2u);
    CUDAVector<double> weights(static_cast<size_t>(num_leaves));
    CUDAVector<WeightedLeafState> states(static_cast<size_t>(num_leaves));
    CUDAVector<double> w_hist(static_cast<size_t>(num_leaves) * kRadixBins);
    CUDAVector<uint64_t> cnt_hist(static_cast<size_t>(num_leaves) * (2 * kRadixBins));
    CUDAVector<ExactSumDigit> w_exact_global;
    CUDAVector<unsigned int> w_nonfin_global;
    constexpr int kExactDigits = ExactSumTraits<label_t>::kDigits;
    const bool use_global_exact = deterministic && (sizeof(label_t) != sizeof(float));
    if (use_global_exact) {
      w_exact_global.Resize(static_cast<size_t>(num_leaves) * kRadixBins * kExactDigits);
      w_nonfin_global.Resize(static_cast<size_t>(num_leaves) * kRadixBins);
    }

    if (deterministic) {
      WeightedInitTotalsKernel<true><<<num_leaves, kQuantileBlockThreads>>>(
          score, label, weight, skip_nonpositive_weights,
          data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf, num_leaves,
          counts.RawData(), weights.RawData());
    } else {
      WeightedInitTotalsKernel<false><<<num_leaves, kQuantileBlockThreads>>>(
          score, label, weight, skip_nonpositive_weights,
          data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf, num_leaves,
          counts.RawData(), weights.RawData());
    }
    NCCLGroupStart();
    NCCLAllReduce<uint64_t>(counts.RawDataReadOnly(), counts.RawData(),
                            static_cast<size_t>(num_leaves) * 2u, ncclUint64, ncclSum, nccl_comm, nullptr);
    NCCLAllReduce<double>(weights.RawDataReadOnly(), weights.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_comm, nullptr);
    NCCLGroupEnd();
    WeightedInitStateKernel<<<state_blocks, 256>>>(
        counts.RawDataReadOnly(), weights.RawDataReadOnly(), num_leaves, alpha, states.RawData());

    for (int pass = 0; pass < 8; ++pass) {
      const int shift = 56 - 8 * pass;
      const uint64_t prefix_mask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
      if (deterministic) {
        if (use_global_exact) {
          SetCUDAMemoryAsync<ExactSumDigit>(w_exact_global.RawData(), 0, w_exact_global.Size(), nullptr, __FILE__, __LINE__);
          SetCUDAMemoryAsync<unsigned int>(w_nonfin_global.RawData(), 0, w_nonfin_global.Size(), nullptr, __FILE__, __LINE__);
        }
        WeightedRadixHistKernel<true><<<num_leaves, kQuantileBlockThreads>>>(
            score, label, weight, skip_nonpositive_weights,
            data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
            states.RawDataReadOnly(), shift, prefix_mask,
            w_exact_global.RawData(), w_nonfin_global.RawData(),
            w_hist.RawData(), cnt_hist.RawData());
      } else {
        WeightedRadixHistKernel<false><<<num_leaves, kQuantileBlockThreads>>>(
            score, label, weight, skip_nonpositive_weights,
            data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
            states.RawDataReadOnly(), shift, prefix_mask,
            nullptr, nullptr,
            w_hist.RawData(), cnt_hist.RawData());
      }
      NCCLGroupStart();
      NCCLAllReduce<double>(w_hist.RawDataReadOnly(), w_hist.RawData(),
                            static_cast<size_t>(num_leaves) * kRadixBins,
                            ncclFloat64, ncclSum, nccl_comm, nullptr);
      NCCLAllReduce<uint64_t>(cnt_hist.RawDataReadOnly(), cnt_hist.RawData(),
                              static_cast<size_t>(num_leaves) * (2 * kRadixBins),
                              ncclUint64, ncclSum, nccl_comm, nullptr);
      NCCLGroupEnd();
      WeightedRadixAdvanceKernel<<<state_blocks, 256>>>(
          w_hist.RawDataReadOnly(), cnt_hist.RawDataReadOnly(), num_leaves, shift, states.RawData());
    }

    // Resolve the exact weight of the earliest row at v2 in stable leaf window order
    // (rank, local_pos) for leaves with tied residuals (cnt_eq > 1), matching CPU std::stable_sort and single-GPU.
    const uint64_t rank_hi = static_cast<uint64_t>(static_cast<uint32_t>(nccl_rank >= 0 ? nccl_rank : 0)) << 32;
    CUDAVector<uint64_t> first_eq_key(static_cast<size_t>(num_leaves));
    CUDAVector<double> first_eq_weight(static_cast<size_t>(num_leaves));
    WeightedFirstEqKeyKernel<<<num_leaves, kQuantileBlockThreads>>>(
        score, label, weight, skip_nonpositive_weights,
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        states.RawDataReadOnly(), rank_hi, first_eq_key.RawData());
    NCCLAllReduce<uint64_t>(first_eq_key.RawDataReadOnly(), first_eq_key.RawData(),
                            static_cast<size_t>(num_leaves), ncclUint64, ncclMin, nccl_comm, nullptr);
    WeightedFirstEqWeightKernel<<<state_blocks, 256>>>(
        first_eq_key.RawDataReadOnly(), weight, data_indices_in_leaf, data_start_in_leaf,
        num_leaves, rank_hi, first_eq_weight.RawData());
    NCCLAllReduce<double>(first_eq_weight.RawDataReadOnly(), first_eq_weight.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_comm, nullptr);

    WeightedFinalizeKernel<<<state_blocks, 256>>>(
        states.RawDataReadOnly(), first_eq_weight.RawDataReadOnly(),
        num_leaves, zero_if_empty, preserve_zero_row_leaves,
        leaf_out, leaf_stride, leaf_offset, leaf_scalar_out);
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA && USE_NCCL
