/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Warp-level quantized split finder kernels and templated launchers, shared by
// cuda_best_split_finder_warp_fp64.cu (GAIN_T=double) and
// cuda_best_split_finder_warp_fp32.cu (GAIN_T=float). Each TU instantiates only
// its own precision so the two warp modules compile in parallel and stay
// independently linked/loaded.
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_WARP_CUH_
#define FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_WARP_CUH_

#ifdef USE_CUDA

#include "cuda_best_split_finder_common.cuh"
#include "cuda_device_levels.hpp"
#include "cuda_pdl_launch.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <type_traits>

namespace Falcata {

// Warp-per-task quantized level finder (cuda_plan key warp_find; fp32 under cuda_precision=fp32 with warp_find_fp32).
// CUDA only: it assumes 32-lane warps.
template <typename GAIN_T = double>
struct WarpFindCandidate {
  GAIN_T sl_g, sl_h, sr_g, sr_h, gain;
  data_size_t lc, rc;
  int64_t slgh, srgh;
};

// Shared helpers used by both WarpFindBest and WarpFindWidePruneCoalesced so bin loading,
// 16/32-bit packed unpacking, bin-0 synthesis, and FP32 gain-bound math stay single-sourced.
template <bool B16, typename ACC_T>
__device__ __forceinline__ int64_t WarpUnpackPacked(const ACC_T acc) {
  if constexpr (B16) {
    return (static_cast<int64_t>(static_cast<int16_t>(acc >> 16)) << 32) |
           static_cast<int64_t>(acc & 0x0000ffff);
  }
  return static_cast<int64_t>(acc);
}

template <bool B16, typename ACC_T>
__device__ __forceinline__ std::make_unsigned_t<ACC_T> WarpLoadBin(
    const ACC_T* hist, const ACC_T* sub_same, const int64_t* parent64,
    const int32_t* smaller32, const int sub_mode, const uint32_t idx) {
  using UT = std::make_unsigned_t<ACC_T>;
  if (sub_mode == 0) {
    return static_cast<UT>(hist[idx]);
  }
  if (sub_mode == 1) {
    return static_cast<UT>(hist[idx]) - static_cast<UT>(sub_same[idx]);
  }
  const int64_t p = parent64[idx];
  const int32_t s32 = smaller32[idx];
  const int64_t s64 = static_cast<int64_t>(
      (static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(s32 >> 16))) << 32) |
      static_cast<uint64_t>(s32 & 0x0000ffff));
  const int64_t diff = p - s64;
  if constexpr (B16) {
    return static_cast<UT>(
        (static_cast<uint32_t>(static_cast<uint16_t>(diff >> 32)) << 16) |
        static_cast<uint32_t>(static_cast<uint16_t>(diff)));
  }
  return static_cast<UT>(diff);
}

template <bool B16, typename ACC_T>
__device__ __forceinline__ std::make_unsigned_t<ACC_T> WarpSynthBin0(
    const std::make_unsigned_t<ACC_T> total, const int64_t sum_gradients_hessians) {
  using UT = std::make_unsigned_t<ACC_T>;
  const int64_t non_default_packed = WarpUnpackPacked<B16, ACC_T>(static_cast<ACC_T>(total));
  const int64_t default_bin_packed = sum_gradients_hessians - non_default_packed;
  const ACC_T bin0 = B16 ?
    static_cast<ACC_T>(static_cast<int32_t>(
      (static_cast<uint32_t>(static_cast<int32_t>(default_bin_packed >> 32)) << 16) |
      (static_cast<uint32_t>(default_bin_packed) & 0x0000ffffu))) :
    static_cast<ACC_T>(default_bin_packed);
  return static_cast<UT>(bin0);
}

__device__ __forceinline__ float WarpLeafGainF32(
    const float g, const float d, const bool has_cap, const float m_f, const float gs_f, bool* ok) {
  if (has_cap) {
    const float ag = fabsf(g);
    if (ag < 0x1p-40f || ag > 0x1p40f || d < 0x1p-40f || d > 0x1p40f) {
      *ok = false;
      return 0.0f;
    }
    const float md = __fmul_rn(m_f, d);
    if (ag > md) {
      return __fsub_rn(__fmul_rn(2.0f, __fmul_rn(m_f, ag)), __fmul_rn(m_f, md));
    }
    return __fdiv_rn(__fmul_rn(g, g), d);
  }
  // With gs_f >= FLT_MIN, a nonzero int32 * gs_f cannot round to 0.0f, so g == 0.0f implies the exact
  // integer gradient sum (and thus FP64 leaf gain) is 0.0.
  if (g == 0.0f && gs_f >= FLT_MIN) {
    return 0.0f;
  }
  const float g2 = g * g;
  if (g2 < FLT_MIN) {
    *ok = false;
    return 0.0f;
  }
  return g2 / d;
}

// One group of G lanes scans one (task, leaf), PPL positions per lane, in two tiers chosen per task by its scan width
// (positions 0 .. num_bin - mfb_offset + shift - 1; the level launch sorts the tasks into them):
//  - few-position tier (G = 4, PPL = 2): a task of at most 8 positions, eight per warp. Lane l's slot i holds
//    position i * 4 + l (strided), so the (at most 4) candidates of a 5-bin task all sit in slot 0 and a warp whose
//    items all fit skips slot 1's work. Each slot's positions are scanned across the group and offset by the
//    earlier slots' totals.
//  - wide tier (G = 32, PPL = 2, 4 or 8: warp_find_mid_ppl's power-of-two slots, else 8): one warp per task, lane l's
//    slots hold positions l * PPL .. l * PPL + PPL - 1 (blocked): a per-lane register scan plus a warp shuffle scan
//    of the lane totals.
// Both are the block kernel's wrapping packed-integer prefixes; the per-threshold unpack, gates and gain are the
// block kernel's expressions. In fp64 (GAIN_T = double), the reference result is the 8-positions-per-lane scan: a
// strict ascending scan per 8-position lane followed by a shuffle reduction through OtherIsBetterWithTieBreak, and
// fp32 bounds prune positions that can neither win nor tie. In fp32 (GAIN_T = float, cuda_precision=fp32 with
// warp_find_fp32), every valid position is evaluated directly in fp32 with zero fp64 survivor rounds, zero shared-
// memory survivor compaction, 32-bit reduction, and fp32 child outputs/gains (avoiding 1/64-rate fp64 divisions).
// SPLIT (cuda_plan key find_split_small, G = 32 only): the task's positions are spread over the four warps of the
// block, this warp's range starting at pos0 (lane l's slots hold positions pos0 + l * PPL ..); the sum of the
// positions before pos0 is the warp's carry-in and the four partial winners are merged through s_merge_bits /
// s_merge_t (4 entries each) after a block barrier, which every warp of the block must reach (the block's warps
// share the task and the leaf, so every earlier return is block-uniform).
template <bool B16, typename ACC_T, int PPL, int G, bool SPLIT = false, int S = 4, typename GAIN_T = double, bool EXTRA_TREES = false>
__device__ __forceinline__ void WarpFindBest(
    const ACC_T* hist, const SplitFindTask* task,
    const GAIN_T lambda_l2, const GAIN_T max_delta_step, const data_size_t min_data_in_leaf,
    const GAIN_T min_sum_hessian_in_leaf, const GAIN_T min_gain_shift,
    const int64_t sum_gradients_hessians, const data_size_t num_data,
    const GAIN_T parent_output, const GAIN_T grad_scale, const GAIN_T hess_scale,
    const bool prune_fp32, const bool select_int, const bool compact, const bool prune_sure, unsigned char* s_compact,
    CUDASplitInfo* out, const uint32_t pos0 = 0,
    std::conditional_t<std::is_same<GAIN_T, float>::value, uint32_t, uint64_t>* s_merge_bits = nullptr,
    uint32_t* s_merge_t = nullptr, float* s_merge_thr = nullptr,
    const hist_t* parent_hist_base = nullptr, const hist_t* smaller_hist_base = nullptr, const int sub_mode = 0,
    const uint32_t rand_target_t = 0xffffffffu) {
  if constexpr (!EXTRA_TREES) {
    (void)rand_target_t;
  }
  constexpr bool kFP32 = std::is_same<GAIN_T, float>::value;
  using UT = std::make_unsigned_t<ACC_T>;
  constexpr uint32_t kNoThreshold = 0xffffffffu;
  static_assert((G == 32 && PPL >= 2) || (G == 4 && PPL == 2),
                "a warp owns at least 2 positions per lane, a 4-lane group 2");
  static_assert(!SPLIT || (G == 32 && S == 4 && PPL * 32 * S == 256), "a split task runs on the block's 4 warps");
  // the 4-lane groups' positions are strided over the lanes (see above), a warp's are blocked
  constexpr bool STRIDED = G == 4;
  const uint32_t lane = threadIdx.x & static_cast<uint32_t>(G - 1);
  const unsigned int mask = G == 32 ? 0xffffffffu : (((1u << G) - 1u) << ((threadIdx.x & 31u) & ~(G - 1u)));
  // the warp level kernel only runs without L1 and path smoothing (UpdateWarpFindEligibility)
  const GAIN_T lambda_l1 = static_cast<GAIN_T>(0);
  const GAIN_T path_smooth = static_cast<GAIN_T>(0);
  // keep the division in GAIN_T so the fp32 kernel issues zero 1/64-rate fp64 divides; non-divide leaf setup
  // (lambda_l2 + ridge, parent_gain + min_gain_to_split) was computed in double before casting to GAIN_T
  const GAIN_T sum_hessians = static_cast<GAIN_T>(static_cast<uint32_t>(sum_gradients_hessians)) * hess_scale;
  const GAIN_T cnt_factor = static_cast<GAIN_T>(num_data) / sum_hessians;
  // prep counts a side's rows in the unit the block kernel uses (CUDABestSplitFinder::SetTaskCountUnits). cnt_factor
  // stays scaled for the fp32 screens of the fp64 kernels, which hold for either unit at any leaf size: with
  // X = p_int * num_data / sum_int, prep's x is within 4 * 2^-53 * X of X in both units, and a screen's x within
  // 4 * 2^-24 * X here (7 * 2^-24 * X in WarpFindWidePruneCoalesced), far inside their margins of 2^-20 (2^-19) to
  // accept and 1e-5 to reject
  const bool in_quanta = task->count_in_quanta;
  // in quanta, divide in fp64 and round once, as the block kernel does: a total above 2^24 is not exact in fp32
  const GAIN_T prep_cnt_factor = !in_quanta ? cnt_factor :
    static_cast<GAIN_T>(num_data / static_cast<double>(static_cast<uint32_t>(sum_gradients_hessians)));

  const uint32_t fnb = task->num_bin - task->mfb_offset;
  const uint32_t na = static_cast<uint32_t>(task->na_as_missing);
  const uint32_t base = (SPLIT ? pos0 : 0u) + lane * static_cast<uint32_t>(PPL);
  // scan position of the lane's slot i
  auto position = [&](const int i) -> uint32_t {
    return STRIDED ? static_cast<uint32_t>(i) * static_cast<uint32_t>(G) + lane : base + static_cast<uint32_t>(i);
  };
  const bool reverse = task->reverse;
  // Forward scan with a NaN bin AND an unstored most-frequent bin 0 (the block kernel's na_as_missing &&
  // mfb_offset == 1 case): position t holds bin t, read from hist[t - 1] for t >= 1, and bin 0 is synthesised
  // from the leaf total below.
  const uint32_t shift = (!reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
  // Zero-as-missing (skip_default_bin): position of the default bin to exclude from both the prefix sum and
  // candidate evaluation, matching FindBestSplitsDiscretizedForLeafKernelInner bit-for-bit.
  const uint32_t skip_t = !task->skip_default_bin ? kNoThreshold :
    reverse ? (task->default_bin < task->num_bin ? task->num_bin - 1u - task->default_bin : kNoThreshold) :
              (task->default_bin >= task->mfb_offset ? task->default_bin - task->mfb_offset : kNoThreshold);
  const uint32_t load_lo = reverse ? na : shift;
  const uint32_t load_hi = fnb + shift;
  const uint32_t cand_lo = reverse ? na : 0u;
  const uint32_t cand_lim = reverse ? task->num_bin : (fnb + shift);

  // cuda_plan key final_level_sub_in_find: when subtract_on_fly is active on the larger child, read parent_hist and
  // smaller_hist and compute parent - smaller directly in registers (matching SubtractHistogramDiscretizedInner
  // bit-for-bit across all 4 bit-width combinations). sub_mode is warp-uniform (kept runtime rather than templated
  // to avoid doubling the ~1.5 MB warp kernel cubin and paying ~20 ms extra CUDA module load time): 0 = direct read,
  // 1 = same-width parent - smaller, 2 = 64-bit parent minus unpacked 16-bit smaller (packed to 16-bit if B16).
  const ACC_T* sub_same = nullptr;
  const int64_t* parent64 = nullptr;
  const int32_t* smaller32 = nullptr;
  if (sub_mode == 1) {
    sub_same = reinterpret_cast<const ACC_T*>(smaller_hist_base) + task->hist_offset;
  } else if (sub_mode == 2) {
    parent64 = reinterpret_cast<const int64_t*>(parent_hist_base) + task->hist_offset;
    smaller32 = reinterpret_cast<const int32_t*>(smaller_hist_base) + task->hist_offset;
  }
  auto load_bin = [&](const uint32_t idx) -> UT {
    return WarpLoadBin<B16, ACC_T>(hist, sub_same, parent64, smaller32, sub_mode, idx);
  };

  UT v[PPL];
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = position(i);
    UT x = 0;
    if (t != skip_t && t >= load_lo && t < load_hi) {
      x = load_bin(reverse ? (fnb - 1u - t) : (t - shift));
    }
    v[i] = x;
  }
  UT excl = 0;
  UT total = 0;  // sum of every position of the group
  if constexpr (SPLIT) {
    // the sum of the positions before this warp's range (its carry-in) and of every position of the task (bin 0 of
    // the shifted forward scan): wrapping integer sums, the same whatever the order
    UT carry = 0;
    UT all = 0;
    for (uint32_t t = lane; t < fnb + shift; t += 32u) {
      UT x = 0;
      if (t != skip_t && t >= load_lo && t < load_hi) {
        x = load_bin(reverse ? (fnb - 1u - t) : (t - shift));
      }
      if (t < pos0) carry += x;
      all += x;
    }
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      carry += __shfl_xor_sync(mask, carry, off);
      all += __shfl_xor_sync(mask, all, off);
    }
    excl = carry;
    total = all;
  }
  if constexpr (STRIDED) {
    // slot i: inclusive scan of positions i * G .. i * G + G - 1 across the group, plus every earlier slot's total
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      UT incl_i = v[i];
#pragma unroll
      for (uint32_t d = 1; d < static_cast<uint32_t>(G); d <<= 1) {
        const UT y = __shfl_up_sync(mask, incl_i, d, G);
        if (lane >= d) incl_i += y;
      }
      v[i] = total + incl_i;
      total += __shfl_sync(mask, incl_i, G - 1, G);
    }
  } else {
    UT run = 0;
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      run += v[i];
      v[i] = run;
    }
    UT incl = run;
#pragma unroll
    for (uint32_t d = 1; d < static_cast<uint32_t>(G); d <<= 1) {
      const UT y = __shfl_up_sync(mask, incl, d, G);
      if (lane >= d) incl += y;
    }
    excl += incl - run;
    if constexpr (!SPLIT) {
      if (shift != 0) total = __shfl_sync(mask, incl, G - 1, G);
    }
  }
  if (shift != 0) {
    // bin 0 = leaf total - sum of the stored bins, through the block kernel's packed conversions; it sits at
    // position 0, so it adds to every prefix
    excl += WarpSynthBin0<B16, ACC_T>(total, sum_gradients_hessians);
  }

  // the block kernel's unpack and validity gates for one threshold
  auto prep = [&](UT accu, WarpFindCandidate<GAIN_T>& o) -> bool {
    const int64_t packed = WarpUnpackPacked<B16, ACC_T>(static_cast<ACC_T>(accu));
    const int64_t other = sum_gradients_hessians - packed;
    const GAIN_T p_g = static_cast<GAIN_T>(static_cast<int32_t>((packed & 0xffffffff00000000) >> 32)) * grad_scale;
    const GAIN_T p_h_int = static_cast<GAIN_T>(static_cast<int32_t>(packed & 0x00000000ffffffff));
    const GAIN_T p_h = p_h_int * hess_scale;
    const data_size_t p_c = static_cast<data_size_t>(CUDARoundInt((in_quanta ? p_h_int : p_h) * prep_cnt_factor));
    const GAIN_T o_g = static_cast<GAIN_T>(static_cast<int32_t>((other & 0xffffffff00000000) >> 32)) * grad_scale;
    const GAIN_T o_h = static_cast<GAIN_T>(static_cast<int32_t>(other & 0x00000000ffffffff)) * hess_scale;
    const data_size_t o_c = num_data - p_c;
    o.slgh = reverse ? other : packed;
    o.sl_g = reverse ? o_g : p_g;
    o.sl_h = reverse ? o_h : p_h;
    o.lc = reverse ? o_c : p_c;
    o.srgh = reverse ? packed : other;
    o.sr_g = reverse ? p_g : o_g;
    o.sr_h = reverse ? p_h : o_h;
    o.rc = reverse ? p_c : o_c;
    return o.sl_h >= min_sum_hessian_in_leaf && o.lc >= min_data_in_leaf &&
           o.sr_h >= min_sum_hessian_in_leaf && o.rc >= min_data_in_leaf;
  };

  GAIN_T best_gain = static_cast<GAIN_T>(kMinScore);
  uint32_t best_t = kNoThreshold;
  WarpFindCandidate<GAIN_T> best{};
  // the gain of one valid candidate at position t; a lane's candidates arrive in ascending position order, so
  // the strict > keeps the lowest position among equal gains
  auto consider = [&](const WarpFindCandidate<GAIN_T>& o, const uint32_t t) {
    const GAIN_T current_gain = CUDALeafSplits::GetSplitGains<false, false, GAIN_T>(
        o.sl_g, o.sl_h + kEpsilon, o.sr_g, o.sr_h + kEpsilon, lambda_l1,
        lambda_l2, path_smooth, max_delta_step, o.lc, o.rc, parent_output);
    if (current_gain > min_gain_shift && (best_t == kNoThreshold || current_gain - min_gain_shift > best_gain)) {
      best_gain = current_gain - min_gain_shift;
      best_t = t;
      best = o;
    }
  };

  uint32_t local_best_t = kNoThreshold;
  bool compacted = false;

  if constexpr (kFP32) {
    // Direct all-FP32 split gain evaluation: zero FP64 survivor rounds, zero shared-memory survivor compaction,
    // and zero prune barrier in SPLIT.
    uint32_t vmask = 0;
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      const uint32_t t = position(i);
      // (t != skip_t: zero_as_missing's default-bin position is no threshold, as in the fp64 mask below)
      bool candidate = (t != skip_t) && (t >= cand_lo) && (t + 2u <= cand_lim);
      if constexpr (EXTRA_TREES) {
        candidate = candidate && (t == rand_target_t);
      }
      if (candidate) vmask |= (1u << i);
    }
    if constexpr (!STRIDED && !EXTRA_TREES) {
      // Exact dominance within a lane: an empty bin repeats the previous position's prefix and loses the tie.
      const uint32_t cand_mask = vmask;
#pragma unroll
      for (int i = 1; i < PPL; ++i) {
        if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
      }
    }
    if (max_delta_step <= 0.0f) {
      // Closed-form fast path (hoists max_delta_step check once outside the unrolled bin loop)
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          WarpFindCandidate<float> o;
          if (prep(v[i] + excl, o)) {
            const float current_gain =
              SplitGainMath::LeafGain<false, false, false, float>(
                  o.sl_g, o.sl_h + kEpsilon, 0.0f, lambda_l2, 0.0f, 0.0f, o.lc, 0.0f) +
              SplitGainMath::LeafGain<false, false, false, float>(
                  o.sr_g, o.sr_h + kEpsilon, 0.0f, lambda_l2, 0.0f, 0.0f, o.rc, 0.0f);
            if (current_gain > min_gain_shift &&
                (best_t == kNoThreshold || current_gain - min_gain_shift > best_gain)) {
              best_gain = current_gain - min_gain_shift;
              best_t = position(i);
              best = o;
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          WarpFindCandidate<float> o;
          if (prep(v[i] + excl, o)) consider(o, position(i));
        }
      }
    }
    local_best_t = best_t;
    // Direct 32-bit uint32 warp reduction: every valid best_gain = current_gain - min_gain_shift with
    // current_gain > min_gain_shift is non-negative and non-NaN, so its IEEE-754 uint32 bit pattern orders
    // identically to float. Exact (gain desc, lowest position asc) is a strict total order across tiers and SPLIT.
    uint32_t best_bits = __float_as_uint(best_gain);
#pragma unroll
    for (uint32_t off = G / 2; off > 0; off >>= 1) {
      const uint32_t other_t = __shfl_xor_sync(mask, best_t, off);
      const uint32_t other_bits = __shfl_xor_sync(mask, best_bits, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || (other_bits > best_bits || (other_bits == best_bits && other_t < best_t)))) {
        best_bits = other_bits;
        best_t = other_t;
      }
    }
    best_gain = __uint_as_float(best_bits);
    if constexpr (SPLIT) {
      const uint32_t sub = (threadIdx.x >> 5) & 3u;
      if (lane == 0) {
        s_merge_bits[sub] = best_bits;
        s_merge_t[sub] = best_t;
      }
      __syncthreads();
      uint32_t m_t = kNoThreshold;
      uint32_t m_bits = 0;
      uint32_t m_sub = 0;
      const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);
#pragma unroll
      for (uint32_t w = group; w < group + static_cast<uint32_t>(S); ++w) {
        const uint32_t o_t = s_merge_t[w];
        const uint32_t o_bits = s_merge_bits[w];
        const bool better = o_t != kNoThreshold &&
          (m_t == kNoThreshold || (o_bits > m_bits || (o_bits == m_bits && o_t < m_t)));
        if (better) {
          m_t = o_t;
          m_bits = o_bits;
          m_sub = w;
        }
      }
      if (m_t == kNoThreshold) {
        if (sub == group && lane == 0) out->is_valid = false;
        return;
      }
      if (sub != m_sub) return;
    } else if (best_t == kNoThreshold) {
      if (lane == 0) out->is_valid = false;
      return;
    }
  } else {
#if defined(FALCATA_WARP_NATIVE_FP64) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900))
    // Full-rate (1/2) FP64 datacenter architectures (sm_80 A100, sm_90 H100): direct FP64 gain evaluation eliminates
    // the FP32 pruning loop and 9 KB s_compact survivor SMEM buffer while producing bit-identical FP64 splits.
    (void)prune_fp32;
    (void)compact;
    (void)prune_sure;
    (void)s_compact;
    (void)s_merge_thr;
    uint32_t vmask = 0;
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      const uint32_t t = position(i);
      bool candidate = (t != skip_t) && (t >= cand_lo) && (t + 2u <= cand_lim);
      if constexpr (EXTRA_TREES) {
        candidate = candidate && (t == rand_target_t);
      }
      if (candidate) vmask |= (1u << i);
    }
    if constexpr (!STRIDED && !EXTRA_TREES) {
      // Exact dominance within a lane: an empty bin repeats the previous position's prefix and loses the tie.
      const uint32_t cand_mask = vmask;
#pragma unroll
      for (int i = 1; i < PPL; ++i) {
        if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
      }
    }
    auto eval_one = [&](const UT val, const uint32_t t) {
      WarpFindCandidate<double> o;
      if (!prep(val, o)) return;
      if (max_delta_step <= 0.0) {
        const double current_gain =
          SplitGainMath::LeafGain<false, false, false, double>(
              o.sl_g, o.sl_h + kEpsilon, 0.0, lambda_l2, 0.0, 0.0, o.lc, 0.0) +
          SplitGainMath::LeafGain<false, false, false, double>(
              o.sr_g, o.sr_h + kEpsilon, 0.0, lambda_l2, 0.0, 0.0, o.rc, 0.0);
        if (current_gain > min_gain_shift &&
            (best_t == kNoThreshold || current_gain - min_gain_shift > best_gain)) {
          best_gain = current_gain - min_gain_shift;
          best_t = t;
          best = o;
        }
      } else {
        consider(o, t);
      }
    };
    if constexpr (PPL >= 4) {
      // Select v[i] via unrolled predicates so v[PPL] stays in registers instead of spilling to local memory.
      auto value_at = [&](const int i) -> UT {
        UT val = v[0];
#pragma unroll
        for (int j = 1; j < PPL; ++j) {
          if (i == j) val = v[j];
        }
        return val;
      };
      uint32_t rem = vmask;
      while (rem != 0u) {
        const int i = __ffs(rem) - 1;
        rem &= rem - 1u;
        eval_one(value_at(i) + excl, position(i));
      }
    } else {
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          eval_one(v[i] + excl, position(i));
        }
      }
    }
    local_best_t = best_t;
#else
  // Pruning (both uncapped g^2/(h+eps+l2) and max_delta_step-capped
  // 2*M*|g| - M^2*(h+eps+l2) when |g| > M*(h+eps+l2)): an fp32 estimate widened
  // by 2e-4 relative plus 1e-30 absolute bounds each candidate. The piecewise
  // gain is C^1-continuous at |g| = M*d and satisfies 2*M*|g| - M^2*d >= M*|g|
  // whenever |g| > M*d, so cancellation in the subtraction is bounded by 2x
  // and rounding error stays well under 1e-6 relative (<< kRel = 2e-4).
  // A candidate is skipped only when its upper bound is below another valid
  // candidate's lower bound or below the min-gain cutoff, so it can neither
  // win nor tie. Candidates whose intermediates risk fp32 underflow/overflow
  // are never pruned and set no lower bound.
  const bool has_cap = max_delta_step > 0.0;
  const float m_f = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
  const bool prune = !EXTRA_TREES && lambda_l2 >= 0.0 &&
                     (!has_cap || (m_f >= 0x1p-40f && m_f <= 0x1p40f));
  const float gs_f_check = static_cast<float>(grad_scale);
  auto warp_leaf_gain_f32 = [has_cap, m_f, gs_f_check](const float g, const float d, bool* ok) -> float {
    return WarpLeafGainF32(g, d, has_cap, m_f, gs_f_check, ok);
  };
  // For uncapped g^2/(h+l2e), all sums are non-negative with zero cancellation; worst-case fp32
  // relative error is < 6e-7, so 1e-5f keeps >15x safety margin while cutting false survivors 20x.
  const float kRel = has_cap ? 2.0e-4f : 1.0e-5f;
  constexpr float kAbs = 1.0e-30f;
  float up[PPL];
  // STRIDED: the prune's unpack of each slot, reused by the gain loop (prep is a pure function of the prefix)
  WarpFindCandidate<GAIN_T> pre[STRIDED ? PPL : 1];  // NOLINT(runtime/arrays): a compile-time size
  uint32_t vmask = 0;
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = position(i);
    bool candidate = (t != skip_t) && (t >= cand_lo) && (t + 2u <= cand_lim);
    if constexpr (EXTRA_TREES) {
      candidate = candidate && (t == rand_target_t);
    }
    if (candidate) vmask |= (1u << i);
    up[i] = INFINITY;
  }
  if constexpr (EXTRA_TREES) {
    (void)warp_leaf_gain_f32;
    (void)kRel;
    (void)kAbs;
    (void)up;
    (void)prune_fp32;
    (void)compact;
    (void)prune_sure;
    (void)s_compact;
    (void)s_merge_thr;
  }
  if constexpr (!EXTRA_TREES) {
    if (prune) {
    const float l2e = static_cast<float>(lambda_l2 + kEpsilon);
    const float mg = static_cast<float>(min_gain_shift);
    float threshold = mg - fabsf(mg) * kRel - kAbs;
    // (float)hess_scale normal and |int32| * it finite in fp32, so every fp32 hessian below is within a few 1e-7
    // relative of prep's (a too-small or too-large scale keeps the exact per-position prune below)
    bool used_prune_fp32 = false;
    if constexpr (G == 32) {
      const float hs_f32 = static_cast<float>(hess_scale);
      if (prune_fp32 && min_sum_hessian_in_leaf > 0.0 && hs_f32 >= FLT_MIN &&
          hs_f32 <= FLT_MAX / 4.3e9f) {
        used_prune_fp32 = true;
      // cuda_plan key find_prune_fp32: the bounds from the int32 halves in fp32 (the int->float converts and the
      // product round three times instead of once: a few 1e-7 relative, far inside kRel; a valid side's hessian
      // is >= min_sum_hessian_in_leaf > 0, so both denominators are positive and the terms do not cancel). A
      // position failing the exact gates keeps its bound here and is rejected by the gain loop's exact prep; the
      // lower bound must come from a valid position, so each lane offers one: the largest lower bound among its
      // positions passing approximate gates (a choice only), verified with the exact prep.
      const float gs_f = static_cast<float>(grad_scale);
      const float hs_f = hs_f32;
      const float cf_f = static_cast<float>(cnt_factor);
      const float msh_f = static_cast<float>(min_sum_hessian_in_leaf);
      const float md_f = static_cast<float>(min_data_in_leaf) - 0.5f;
      // Exact-safe screen: a position whose fp32 sums miss a gate by more than 1e-5 relative (the fp32 values are
      // within ~3e-7 relative of prep's fp64 ones when every factor is a positive normal float) fails prep's gate
      // too, and leaves vmask here instead of costing the gain loop an exact prep. The gates are
      // sl_h, sr_h >= min_sum_hessian_in_leaf and, with x = (rounded side's hessian) * cnt_factor and that side's
      // count (int)(x + 0.5): x >= min_data - 0.5 and x < num_data - min_data + 0.5 (the other side's count is
      // num_data minus it); both count bounds are positive where the screen is on, so the margins point inward.
      const bool screen = msh_f >= 1.0e-30f;  // hess_scale > 0: (float) of it >= FLT_MIN above
      const float scr_h = msh_f * (1.0f - 1.0e-5f);
      const bool screen_cnt = screen && min_data_in_leaf >= 1 && num_data - min_data_in_leaf >= min_data_in_leaf &&
                              cf_f >= FLT_MIN && cf_f <= FLT_MAX;
      const float scr_lo = md_f * (1.0f - 1.0e-5f);
      const float scr_hi = (static_cast<float>(num_data - min_data_in_leaf) + 0.5f) * (1.0f + 1.0e-5f);
      // cuda_plan key find_prune_sure: every position whose fp32 sums pass prep's gates with a margin sets a lower
      // bound, so the prune issues no fp64 at all (instead of one verifying prep per lane). The fp32 hessians and
      // the rounded side's x are within 2^-22 relative of prep's doubles (one rounding per convert and product,
      // the scales score_t-exact in float, every factor a positive normal float or x's error absolute and tiny),
      // so 2^-20 relative (plus 2^-8 absolute on the counts, covering the float constants' own rounding) on each
      // compare makes the decision sure: x >= m - 0.5 + d gives (int)(x + 0.5) >= m, x < K + 0.5 - d gives
      // (int)(x + 0.5) <= K with K = num_data - min_data_in_leaf (the other side's count >= m), and the hessians
      // clear min_sum_hessian_in_leaf; m and K + 1 are exact doubles and fl is monotone. A position that is not
      // sure keeps its upper bound and sets none; the gain loop's exact prep decides it.
      constexpr float kGateRel = 9.5367431640625e-7f;  // 2^-20
      constexpr float kGateAbs = 0.00390625f;           // 2^-8
      const int64_t k64 = static_cast<int64_t>(num_data) - static_cast<int64_t>(min_data_in_leaf);
      // msh_f must be a normal float too: below FLT_MIN it is subnormal or 0 and sure_h no longer bounds
      // min_sum_hessian_in_leaf with the margin (config.cpp's min_data_in_leaf >= 1 rule for a tiny
      // min_sum_hessian_in_leaf made that case safe through the count gate; this keeps the proof local).
      const bool sure = prune_sure && k64 >= 0 && cf_f >= FLT_MIN && cf_f <= FLT_MAX && msh_f >= FLT_MIN;
      const float sure_h = msh_f + msh_f * kGateRel;
      const float sure_c_lo = md_f + fabsf(md_f) * kGateRel + kGateAbs;
      const float k_half = static_cast<float>(k64) + 0.5f;
      const float sure_c_hi = k_half - fabsf(k_half) * kGateRel - kGateAbs;
      // Exact dominance: a position whose prefix equals the previous position's (an empty bin) has the same sums,
      // gates and gain, and loses the exact (gain, then lower position) order to it whenever that position is a
      // candidate too (a pruned one implies this one's identical bound is pruned as well).
      const uint32_t cand_mask = vmask;
#pragma unroll
      for (int i = 1; i < PPL; ++i) {
        if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
      }
      float lane_lo = -INFINITY;
      UT lane_v = 0;
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          // prep's packed sums, left = prefix (forward) or leaf total - prefix (reverse)
          const ACC_T acc = static_cast<ACC_T>(v[i] + excl);
          const int64_t packed = B16 ?
            ((static_cast<int64_t>(static_cast<int16_t>(acc >> 16)) << 32) | static_cast<int64_t>(acc & 0x0000ffff)) :
            static_cast<int64_t>(acc);
          const int64_t other = sum_gradients_hessians - packed;
          const int64_t left = reverse ? other : packed;
          const int64_t right = reverse ? packed : other;
          const float gl = static_cast<float>(static_cast<int32_t>(left >> 32)) * gs_f;
          const float hl = static_cast<float>(static_cast<int32_t>(left & 0x00000000ffffffff)) * hs_f;
          const float gr = static_cast<float>(static_cast<int32_t>(right >> 32)) * gs_f;
          const float hr = static_cast<float>(static_cast<int32_t>(right & 0x00000000ffffffff)) * hs_f;
          const float xc = (reverse ? hr : hl) * cf_f;
          if ((screen && (hl < scr_h || hr < scr_h)) || (screen_cnt && (xc < scr_lo || xc > scr_hi))) {
            vmask &= ~(1u << i);
            continue;
          }
          bool ok_l = true, ok_r = true;
          const float al = warp_leaf_gain_f32(gl, hl + l2e, &ok_l);
          const float ar = warp_leaf_gain_f32(gr, hr + l2e, &ok_r);
          if (!ok_l || !ok_r) continue;  // underflow/range guard: keep, set no lower bound
          const float a = al + ar;
          up[i] = a * (1.0f + kRel) + kAbs;
          const float lo = a * (1.0f - kRel) - kAbs;
          if (sure) {
            const float x_m = fabsf(xc) * kGateRel;
            if (lo < 1.0e30f && hl - fabsf(hl) * kGateRel >= sure_h && hr - fabsf(hr) * kGateRel >= sure_h &&
                xc - x_m >= sure_c_lo && xc + x_m < sure_c_hi) {
              threshold = fmaxf(threshold, lo);
            }
          } else if (lo < 1.0e30f && lo > lane_lo && hl >= msh_f && hr >= msh_f && hl * cf_f >= md_f &&
                     hr * cf_f >= md_f) {
            lane_lo = lo;
            lane_v = v[i];
          }
        }
      }
      if (lane_lo > threshold) {
        WarpFindCandidate<GAIN_T> o;
        if (prep(lane_v + excl, o)) threshold = lane_lo;
      }
      }
    }
    if (!used_prune_fp32) {
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if ((vmask >> i) & 1u) {
        WarpFindCandidate<GAIN_T> o_local;
        WarpFindCandidate<GAIN_T>& o = STRIDED ? pre[STRIDED ? i : 0] : o_local;
        if (!prep(v[i] + excl, o)) {
          vmask &= ~(1u << i);
          continue;
        }
        const float gl = static_cast<float>(o.sl_g);
        const float gr = static_cast<float>(o.sr_g);
        bool ok_l = true, ok_r = true;
        const float al = warp_leaf_gain_f32(gl, static_cast<float>(o.sl_h) + l2e, &ok_l);
        const float ar = warp_leaf_gain_f32(gr, static_cast<float>(o.sr_h) + l2e, &ok_r);
        if (!ok_l || !ok_r) continue;  // underflow/range guard: keep, set no lower bound
        const float a = al + ar;
        up[i] = a * (1.0f + kRel) + kAbs;
        const float lo = a * (1.0f - kRel) - kAbs;
        if (lo < 1.0e30f) threshold = fmaxf(threshold, lo);
      }
    }
    }
#pragma unroll
    for (uint32_t off = G / 2; off > 0; off >>= 1) {
      threshold = fmaxf(threshold, __shfl_xor_sync(mask, threshold, off));
    }
    if constexpr (SPLIT) {
      // the task's prune bound is the largest valid lower bound over ALL its positions, as on one warp: a warp
      // pruning against its own range alone keeps every position near its local best, up to S times the
      // survivors' fp64 rounds (a block barrier: every warp of the block runs this branch, prune is task-uniform)
      const uint32_t sub = (threadIdx.x >> 5) & 3u;
      if (lane == 0) s_merge_thr[sub] = threshold;
      __syncthreads();
      const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);
#pragma unroll
      for (uint32_t w = 0; w < static_cast<uint32_t>(S); ++w) {
        threshold = fmaxf(threshold, s_merge_thr[group + w]);
      }
    }
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if (up[i] < threshold) vmask &= ~(1u << i);
    }
    }
  }

  if constexpr (G == 32) {
    // slot i's prefix for a runtime i (the survivor walks below): a select over the unrolled slots
    auto value_at = [&](const int i) -> UT {
      UT val = v[0];
#pragma unroll
      for (int j = 1; j < PPL; ++j) {
        if (i == j) val = v[j];
      }
      return val;
    };
    // find_compact_survivors: the lane that processed best_t is found by ballot (any lane may hold any position)
    compacted = !EXTRA_TREES && prune_fp32 && compact;
    if constexpr (EXTRA_TREES) {
      uint32_t rem = vmask;
      while (rem != 0u) {
        const int i = __ffs(rem) - 1;
        rem &= rem - 1u;
        WarpFindCandidate<GAIN_T> o;
        if (prep(value_at(i) + excl, o)) consider(o, base + static_cast<uint32_t>(i));
      }
    } else if (compacted) {
      // cuda_plan key find_compact_survivors: the warp's survivors in one list, in ascending position order (lane
      // by lane, each lane's slots ascending), and round r hands survivor r * 32 + lane to each lane: a lane's
      // positions still arrive in ascending order, so the strict > below keeps the lowest position among equal
      // gains within a lane, and the cross-lane reduction's exact (gain, then lowest position) first maximum does
      // not depend on which lane computed which position (for finite gradients every gain is finite: |g| <= 2^31 *
      // grad_scale with a finite float scale, and the denominator is at least kEpsilon, so no +inf reaches the
      // reduction's inf rule; see the reduction below)
      UT* s_val = reinterpret_cast<UT*>(s_compact);
      uint8_t* s_pos = reinterpret_cast<uint8_t*>(s_val + 32 * PPL);
      const int cnt = __popc(vmask);
      int incl = cnt;
#pragma unroll
      for (uint32_t d = 1; d < 32u; d <<= 1) {
        const int y = __shfl_up_sync(mask, incl, d);
        if (lane >= d) incl += y;
      }
      const int total = __shfl_sync(mask, incl, 31);
      int w = incl - cnt;
      uint32_t rem = vmask;
      while (rem != 0u) {
        const int i = __ffs(rem) - 1;
        rem &= rem - 1u;
        s_val[w] = value_at(i) + excl;  // the owner lane's prefix: the consuming lane adds nothing
        s_pos[w] = static_cast<uint8_t>(base + static_cast<uint32_t>(i));  // positions < 256
        ++w;
      }
      __syncwarp(mask);
      for (int r = 0; r < total; r += 32) {
        const int idx = r + static_cast<int>(lane);
        if (idx < total) {
          const UT val = s_val[idx];
          const uint32_t t = s_pos[idx];
          WarpFindCandidate<GAIN_T> o;
          if (prep(val, o)) consider(o, t);
        }
      }
    } else if (prune_fp32) {
      // find_prune_fp32: the lane's surviving positions in ascending order as a work list, so the warp runs as many
      // exact prep + gain rounds as its busiest lane has survivors instead of one per slot any lane holds
      uint32_t rem = vmask;
      while (rem != 0u) {
        const int i = __ffs(rem) - 1;
        rem &= rem - 1u;
        WarpFindCandidate<GAIN_T> o;
        if (prep(value_at(i) + excl, o)) consider(o, base + static_cast<uint32_t>(i));
      }
    } else {
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          WarpFindCandidate<GAIN_T> o;
          if (prep(v[i] + excl, o)) consider(o, position(i));
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if ((vmask >> i) & 1u) {
        WarpFindCandidate<GAIN_T> o;
        if (prune) {
          o = pre[i];  // passed prep in the prune (a failing slot left vmask there)
        } else if (!prep(v[i] + excl, o)) {
          continue;
        }
        consider(o, position(i));
      }
    }
  }
  local_best_t = best_t;
#endif
  // Cross-lane selection over the group's lanes (offsets G/2 .. 1). A 4-lane group's positions are one 8-position
  // lane of the reference scan: the exact first maximum of (gain, then lower position). A warp's lanes are the
  // reference's 8-position lanes, compared through OtherIsBetterWithTieBreak in the same pairing order. In integer
  // compares (the 4-lane groups always, the warp with cuda_plan key find_select_int): a lane holding a threshold has
  // best_gain = current_gain - min_gain_shift with current_gain > min_gain_shift, so best_gain > 0 and not NaN
  // (x > y gives x - y > 0 with gradual underflow; +inf only from overflow), and positive doubles order and compare
  // equal exactly as their bit patterns do as unsigned integers; lanes without one are excluded by kNoThreshold.
  // OtherIsBetterWithTieBreak's tolerance is fmax(|a|, |b|) * 0, NaN when either gain is +inf, which makes it
  // return false: kept as the kInfBits test on the warp.
  // For finite gradients no gain that reaches this reduction is +inf (or NaN), so that rule never decides, and the
  // result is the same whatever the lane grouping (PPL, 4-lane groups or a warp): every gradient sum is an int32 times
  // grad_scale, a finite float (the discretizer derives it from the max |gradient|; an objective that returns an inf
  // gradient makes it inf, and the gains inf or NaN, a garbage model on every build), so |g| <= 2^31 * FLT_MAX, about
  // 7.3e47, and g^2 about 5.3e95; consider() only sees positions that
  // passed prep, whose hessian sums are >= min_sum_hessian_in_leaf >= 0 (config: check >= 0, as lambda_l2 >= 0), so
  // each denominator (h + kEpsilon + lambda_l2) is >= kEpsilon = 1e-15 and each side's term is at most about 5.3e110
  // (with max_delta_step the output is clamped only where |g| / (h + l2) exceeds it, which keeps the term below the
  // same bound), far below DBL_MAX. A +inf gain would need a negative hessian floor, which the config rejects.
  constexpr uint64_t kInfBits = 0x7ff0000000000000ull;
  uint64_t best_bits = static_cast<uint64_t>(__double_as_longlong(best_gain));
#pragma unroll
  for (uint32_t off = G / 2; off > 0; off >>= 1) {
    const uint32_t other_t = __shfl_xor_sync(mask, best_t, off);
    if constexpr (STRIDED) {
      const uint64_t other_bits = __shfl_xor_sync(mask, best_bits, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold ||
           (other_bits > best_bits || (other_bits == best_bits && other_t < best_t)))) {
        best_bits = other_bits;
        best_t = other_t;
      }
    } else if (select_int) {
      const uint64_t other_bits = __shfl_xor_sync(mask, best_bits, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || ((other_bits != kInfBits && best_bits != kInfBits) &&
                                      (other_bits > best_bits || (other_bits == best_bits && other_t < best_t))))) {
        best_bits = other_bits;
        best_t = other_t;
      }
    } else {
      const double other_gain = __shfl_xor_sync(mask, best_gain, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || OtherIsBetterWithTieBreak<double>(other_gain, best_gain, other_t, best_t))) {
        best_gain = other_gain;
        best_t = other_t;
      }
    }
  }
  if constexpr (STRIDED) {
    best_gain = __longlong_as_double(static_cast<long long>(best_bits));  // NOLINT(runtime/int)
  } else if (select_int) {
    best_gain = __longlong_as_double(static_cast<long long>(best_bits));  // NOLINT(runtime/int)
  }
  if constexpr (SPLIT) {
    // cuda_plan key find_split_small: the block's four partial winners, merged in warp order with the reduction's
    // predicate (a strict total order on (gain, then lowest position) for finite gains, so the unique maximum
    // whatever the grouping); the warp holding it writes the record below, the others are done
    const uint32_t sub = (threadIdx.x >> 5) & 3u;
    if (lane == 0) {
      s_merge_bits[sub] = static_cast<uint64_t>(__double_as_longlong(best_gain));
      s_merge_t[sub] = best_t;
    }
    __syncthreads();
    uint32_t m_t = kNoThreshold;
    uint64_t m_bits = 0;
    uint32_t m_sub = 0;
    const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);  // the task's S warps
#pragma unroll
    for (uint32_t w = group; w < group + static_cast<uint32_t>(S); ++w) {
      const uint32_t o_t = s_merge_t[w];
      const uint64_t o_bits = s_merge_bits[w];
      bool better;
      if (select_int) {
        better = o_t != kNoThreshold &&
          (m_t == kNoThreshold || ((o_bits != kInfBits && m_bits != kInfBits) &&
                                   (o_bits > m_bits || (o_bits == m_bits && o_t < m_t))));
      } else {
        better = o_t != kNoThreshold &&
          (m_t == kNoThreshold ||
           OtherIsBetterWithTieBreak<double>(__longlong_as_double(static_cast<long long>(o_bits)),  // NOLINT(runtime/int)
                                             __longlong_as_double(static_cast<long long>(m_bits)),  // NOLINT(runtime/int)
                                             o_t, m_t));
      }
      if (better) {
        m_t = o_t;
        m_bits = o_bits;
        m_sub = w;
      }
    }
    if (m_t == kNoThreshold) {
      if (sub == group && lane == 0) out->is_valid = false;
      return;
    }
    if (sub != m_sub) return;
  } else if (best_t == kNoThreshold) {
    if (lane == 0) out->is_valid = false;
    return;
  }
  }  // if constexpr (kFP32) ... else
  // The output record: the winner lane (the one holding best_t's slot: position % G strided, position / PPL
  // blocked, or the compaction's ballot) computes the left child's output and leaf gain and its partner lane
  // winner ^ 1 (G even, so in the group) the right child's from the winner's candidate values: the same expressions
  // on the same inputs, issued once for both children instead of one after the other in one lane.
  uint32_t winner;
  if constexpr (STRIDED) {
    (void)local_best_t;
    (void)compacted;
    winner = best_t % static_cast<uint32_t>(G);
  } else if constexpr (!kFP32) {
    winner = compacted ? static_cast<uint32_t>(__ffs(__ballot_sync(mask, local_best_t == best_t)) - 1) :
                         (best_t - (SPLIT ? pos0 : 0u)) / static_cast<uint32_t>(PPL);
  } else {
    (void)local_best_t;
    (void)compacted;
    winner = (best_t - (SPLIT ? pos0 : 0u)) / static_cast<uint32_t>(PPL);
  }
  const GAIN_T right_g = __shfl_sync(mask, best.sr_g, winner, G);
  const GAIN_T right_h = __shfl_sync(mask, best.sr_h, winner, G);
  const data_size_t right_c = __shfl_sync(mask, best.rc, winner, G);
  const bool is_winner = lane == winner;
  if (is_winner || lane == (winner ^ 1u)) {
    // compute child output/gain in GAIN_T so the fp32 kernel avoids 1/64-rate fp64 divisions
    const GAIN_T child_g = is_winner ? best.sl_g : right_g;
    const GAIN_T child_h = is_winner ? best.sl_h : right_h;
    const data_size_t child_c = is_winner ? best.lc : right_c;
    const GAIN_T child_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false, GAIN_T>(child_g,
      child_h, lambda_l1, lambda_l2, path_smooth, max_delta_step, child_c, parent_output);
    const GAIN_T child_gain = CUDALeafSplits::GetLeafGainGivenOutput<false, GAIN_T>(child_g, child_h, lambda_l1,
                                                                                   lambda_l2, child_output);
    if (is_winner) {
      out->is_valid = true;
      out->threshold = reverse ? static_cast<uint32_t>(task->num_bin - 2 - best_t) :
                                 static_cast<uint32_t>(best_t + task->mfb_offset - shift);
      out->gain = static_cast<double>(best_gain) * task->penalty;
      out->default_left = task->assume_out_default_left;
      out->left_sum_gradients = static_cast<double>(best.sl_g);
      out->left_sum_hessians = static_cast<double>(best.sl_h);
      out->left_sum_of_gradients_hessians = best.slgh;
      out->left_count = best.lc;
      out->right_sum_gradients = static_cast<double>(best.sr_g);
      out->right_sum_hessians = static_cast<double>(best.sr_h);
      out->right_sum_of_gradients_hessians = best.srgh;
      out->right_count = best.rc;
      out->left_value = static_cast<double>(child_output);
      out->left_gain = static_cast<double>(child_gain);
    } else {
      out->right_value = static_cast<double>(child_output);
      out->right_gain = static_cast<double>(child_gain);
    }
  }
}

// Per-warp metadata for block-coalesced FP64 survivor evaluation & epilogue on 1/64-rate FP64 GPUs.
struct WarpCoalesceMeta {
  int64_t sum_gradients_hessians;
  double cnt_factor;
  double min_gain_shift;
  double parent_output;
  const SplitFindTask* task;
  CUDASplitInfo* out;
  data_size_t num_data;
  uint8_t reverse;
  uint8_t shift;
  uint8_t active;
  uint8_t count_in_quanta;  // the task's: the unit of cnt_factor and of the hessians the counts are rounded from
};

struct WarpCoalesceSmem {
  int64_t val[4][256];
  uint8_t pos[4][256];
  WarpCoalesceMeta meta[4];
  uint64_t red_bits[4][4];
  uint32_t red_t[4][4];
  uint8_t red_li[4][4];
  int cnt[4];
};

// Pure-FP32/integer scan + FP32 gain-bound pruning for one wide task (G = 32, SPLIT = false).
// Issues ZERO FP64 instructions; writes the warp's surviving (unpacked int64_t prefix, uint8_t pos)
// into s_val_warp[0..cnt-1] / s_pos_warp[0..cnt-1] and returns cnt (<= 256) in all lanes.
// When allow_fp32_prune is false (extreme hess_scale outside [FLT_MIN, FLT_MAX / 4.3e9f]),
// skips the FP32 prune loop so every valid non-empty candidate survives into exact FP64 Phase 2.
template <bool B16, typename ACC_T, int PPL>
__device__ __forceinline__ int WarpFindWidePruneCoalesced(
    const ACC_T* hist, const SplitFindTask* task,
    const double lambda_l2, const double max_delta_step, const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf, const double min_gain_shift,
    const int64_t sum_gradients_hessians, const data_size_t num_data,
    const double grad_scale, const double hess_scale,
    int64_t* s_val_warp, uint8_t* s_pos_warp,
    const hist_t* parent_hist_base, const hist_t* smaller_hist_base, const int sub_mode,
    const bool allow_fp32_prune = true) {
  using UT = std::make_unsigned_t<ACC_T>;
  constexpr uint32_t kNoThreshold = 0xffffffffu;
  constexpr unsigned int mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t fnb = task->num_bin - task->mfb_offset;
  const uint32_t na = static_cast<uint32_t>(task->na_as_missing);
  const uint32_t base = lane * static_cast<uint32_t>(PPL);
  const bool reverse = task->reverse;
  const uint32_t shift = (!reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
  const uint32_t skip_t = !task->skip_default_bin ? kNoThreshold :
    reverse ? (task->default_bin < task->num_bin ? task->num_bin - 1u - task->default_bin : kNoThreshold) :
              (task->default_bin >= task->mfb_offset ? task->default_bin - task->mfb_offset : kNoThreshold);
  const uint32_t load_lo = reverse ? na : shift;
  const uint32_t load_hi = fnb + shift;
  const uint32_t cand_lo = reverse ? na : 0u;
  const uint32_t cand_lim = reverse ? task->num_bin : (fnb + shift);

  const ACC_T* sub_same = nullptr;
  const int64_t* parent64 = nullptr;
  const int32_t* smaller32 = nullptr;
  if (sub_mode == 1) {
    sub_same = reinterpret_cast<const ACC_T*>(smaller_hist_base) + task->hist_offset;
  } else if (sub_mode == 2) {
    parent64 = reinterpret_cast<const int64_t*>(parent_hist_base) + task->hist_offset;
    smaller32 = reinterpret_cast<const int32_t*>(smaller_hist_base) + task->hist_offset;
  }
  UT v[PPL];
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = base + static_cast<uint32_t>(i);
    UT x = 0;
    if (t != skip_t && t >= load_lo && t < load_hi) {
      x = WarpLoadBin<B16, ACC_T>(hist, sub_same, parent64, smaller32, sub_mode,
                                  reverse ? (fnb - 1u - t) : (t - shift));
    }
    v[i] = x;
  }
  UT run = 0;
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    run += v[i];
    v[i] = run;
  }
  UT incl = run;
#pragma unroll
  for (uint32_t d = 1; d < 32u; d <<= 1) {
    const UT y = __shfl_up_sync(mask, incl, d);
    if (lane >= d) incl += y;
  }
  UT excl = incl - run;
  if (shift != 0) {
    const UT total = __shfl_sync(mask, incl, 31);
    excl += WarpSynthBin0<B16, ACC_T>(total, sum_gradients_hessians);
  }

  uint32_t vmask = 0;
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = base + static_cast<uint32_t>(i);
    if (t != skip_t && t >= cand_lo && t + 2u <= cand_lim) vmask |= (1u << i);
  }
  const uint32_t cand_mask = vmask;
#pragma unroll
  for (int i = 1; i < PPL; ++i) {
    if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
  }
  const int64_t k64 = static_cast<int64_t>(num_data) - static_cast<int64_t>(min_data_in_leaf);
  if (k64 < min_data_in_leaf) {
    return 0;
  }

  if (allow_fp32_prune) {
    const bool has_cap = max_delta_step > 0.0;
    const float m_f = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
    const float gs_f = static_cast<float>(grad_scale);
    const float hs_f = static_cast<float>(hess_scale);
    const float sum_h_f = static_cast<float>(static_cast<uint32_t>(sum_gradients_hessians)) * hs_f;
    const float cf_f = static_cast<float>(num_data) / sum_h_f;
    const float msh_f = static_cast<float>(min_sum_hessian_in_leaf);
    const float md_f = static_cast<float>(min_data_in_leaf) - 0.5f;
    const float l2e = static_cast<float>(lambda_l2 + kEpsilon);
    const float mg = static_cast<float>(min_gain_shift);
    const float kRel = has_cap ? 2.0e-4f : 1.0e-5f;
    constexpr float kAbs = 1.0e-30f;

    float up[PPL];
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      up[i] = INFINITY;
    }

    float threshold = mg - fabsf(mg) * kRel - kAbs;
    const bool screen = msh_f >= 1.0e-30f;
    const float scr_h = msh_f * (1.0f - 1.0e-5f);
    const bool screen_cnt = screen && min_data_in_leaf >= 1 && num_data - min_data_in_leaf >= min_data_in_leaf &&
                            cf_f >= FLT_MIN && cf_f <= FLT_MAX;
    const float scr_lo = md_f * (1.0f - 1.0e-5f);
    const float scr_hi = (static_cast<float>(num_data - min_data_in_leaf) + 0.5f) * (1.0f + 1.0e-5f);
    // With cf_f computed in FP32 (up to ~7u ~= 4.2e-7 relative error on xc = h_f * cf_f),
    // 2^-19 (~1.9e-6) keeps a ~4.5x safety margin over worst-case FP32 rounding.
    constexpr float kGateRel = 1.9073486328125e-6f;  // 2^-19
    constexpr float kGateAbs = 0.00390625f;           // 2^-8
    const bool sure = k64 >= 0 && cf_f >= FLT_MIN && cf_f <= FLT_MAX && msh_f >= FLT_MIN;
    const float sure_h = msh_f + msh_f * kGateRel;
    const float sure_c_lo = md_f + fabsf(md_f) * kGateRel + kGateAbs;
    const float k_half = static_cast<float>(k64) + 0.5f;
    const float sure_c_hi = k_half - fabsf(k_half) * kGateRel - kGateAbs;

#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if ((vmask >> i) & 1u) {
        const int64_t packed = WarpUnpackPacked<B16, ACC_T>(static_cast<ACC_T>(v[i] + excl));
        const int64_t other = sum_gradients_hessians - packed;
        const int64_t left = reverse ? other : packed;
        const int64_t right = reverse ? packed : other;
        const float gl = static_cast<float>(static_cast<int32_t>(left >> 32)) * gs_f;
        const float hl = static_cast<float>(static_cast<int32_t>(left & 0x00000000ffffffff)) * hs_f;
        const float gr = static_cast<float>(static_cast<int32_t>(right >> 32)) * gs_f;
        const float hr = static_cast<float>(static_cast<int32_t>(right & 0x00000000ffffffff)) * hs_f;
        const float xc = (reverse ? hr : hl) * cf_f;
        if ((screen && (hl < scr_h || hr < scr_h)) || (screen_cnt && (xc < scr_lo || xc > scr_hi))) {
          vmask &= ~(1u << i);
          continue;
        }
        bool ok_l = true, ok_r = true;
        const float al = WarpLeafGainF32(gl, hl + l2e, has_cap, m_f, gs_f, &ok_l);
        const float ar = WarpLeafGainF32(gr, hr + l2e, has_cap, m_f, gs_f, &ok_r);
        if (!ok_l || !ok_r) continue;
        const float a = al + ar;
        up[i] = a * (1.0f + kRel) + kAbs;
        const float lo = a * (1.0f - kRel) - kAbs;
        if (sure) {
          const float x_m = fabsf(xc) * kGateRel;
          if (lo < 1.0e30f && hl - fabsf(hl) * kGateRel >= sure_h && hr - fabsf(hr) * kGateRel >= sure_h &&
              xc - x_m >= sure_c_lo && xc + x_m < sure_c_hi) {
            threshold = fmaxf(threshold, lo);
          }
        }
      }
    }
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      threshold = fmaxf(threshold, __shfl_xor_sync(mask, threshold, off));
    }
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if (up[i] < threshold) vmask &= ~(1u << i);
    }
  }

  const int cnt = __popc(vmask);
  int incl_c = cnt;
#pragma unroll
  for (uint32_t d = 1; d < 32u; d <<= 1) {
    const int y = __shfl_up_sync(mask, incl_c, d);
    if (lane >= d) incl_c += y;
  }
  const int total_surv = __shfl_sync(mask, incl_c, 31);
  if (total_surv == 0) return 0;

  auto value_at = [&](const int i) -> UT {
    UT val = v[0];
#pragma unroll
    for (int j = 1; j < PPL; ++j) {
      if (i == j) val = v[j];
    }
    return val;
  };
  int w = incl_c - cnt;
  uint32_t rem = vmask;
  while (rem != 0u) {
    const int i = __ffs(rem) - 1;
    rem &= rem - 1u;
    s_val_warp[w] = WarpUnpackPacked<B16, ACC_T>(static_cast<ACC_T>(value_at(i) + excl));
    s_pos_warp[w] = static_cast<uint8_t>(base + static_cast<uint32_t>(i));
    ++w;
  }
  return total_surv;
}

// Block-coalesced FP64 Phases 2-4 (shared by FindBestSplitsDiscretizedForLevelWarpCoalescedWideKernel and
// FindBestSplitsDiscretizedForLevelWarpKernel): coalesces FP64 cnt_factor divides, surviving FP64 gain evaluations,
// pure-integer warp/block reduction, and FP64 child epilogues across the block's 4 warps with 100% bit-identical math.
__device__ __forceinline__ void WarpCoalesceEvalAndWrite(
    WarpCoalesceSmem* sm_ptr,
    const unsigned int w,
    const unsigned int lane,
    const bool is_active_wide,
    const int my_cnt,
    const double gscale_d,
    const double hscale_d,
    const double lambda_l2_d,
    const double max_delta_d,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf) {
  constexpr uint32_t kNoThreshold = 0xffffffffu;
  constexpr uint64_t kInfBits = 0x7ff0000000000000ull;
  WarpCoalesceSmem& sm = *sm_ptr;
  if (lane == 0u) {
    if (!is_active_wide) sm.meta[w].active = 0u;
    sm.cnt[w] = my_cnt;
  }
  if (lane < 4u) {
    sm.red_t[w][lane] = kNoThreshold;
    sm.red_bits[w][lane] = 0ull;
    sm.red_li[w][lane] = 0u;
  }
  __syncthreads();
  const int c0 = sm.cnt[0];
  const int c1 = sm.cnt[1];
  const int c2 = sm.cnt[2];
  const int c3 = sm.cnt[3];
  const int off1 = c0;
  const int off2 = off1 + c1;
  const int off3 = off2 + c2;
  const int total_blk = off3 + c3;
  if (total_blk == 0) {
    return;
  }
  // Coalesced FP64 cnt_factor: 1 single warp-divide in Warp 0 lanes 0..3.
  if (threadIdx.x < 4u && sm.cnt[threadIdx.x] > 0) {
    const double sum_h = static_cast<double>(static_cast<uint32_t>(sm.meta[threadIdx.x].sum_gradients_hessians)) *
                         (sm.meta[threadIdx.x].count_in_quanta != 0u ? 1.0 : hscale_d);
    sm.meta[threadIdx.x].cnt_factor = static_cast<double>(sm.meta[threadIdx.x].num_data) / sum_h;
  }
  const bool warp0_only = total_blk <= 32;
  if (warp0_only) {
    if (w != 0u) return;
    __syncwarp(0xffffffffu);
  } else {
    __syncthreads();
  }
  // Single shared FP64 survivor evaluation + inline pure-integer warp reduction (zero 8 KB bits buffer,
  // zero CTA barriers inside the chunk loop, zero stack spill).
  const int n_chunks = warp0_only ? 1 : ((total_blk + 127) >> 7);
  for (int chunk = 0; chunk < n_chunks; ++chunk) {
    const int idx = (chunk << 7) + static_cast<int>(threadIdx.x);
    int ow = -1;
    uint8_t li = 0u;
    uint64_t gbits = 0ull;
    uint32_t gt = kNoThreshold;
    if (idx < total_blk) {
      ow = (idx >= off2) ? ((idx >= off3) ? 3 : 2) : ((idx >= off1) ? 1 : 0);
      li = static_cast<uint8_t>(idx - (ow == 0 ? 0 : ow == 1 ? off1 : ow == 2 ? off2 : off3));
      const WarpCoalesceMeta& m = sm.meta[ow];
      const int64_t packed = sm.val[ow][li];
      const int64_t other = m.sum_gradients_hessians - packed;
      const double p_g = static_cast<double>(static_cast<int32_t>((packed & 0xffffffff00000000) >> 32)) * gscale_d;
      const double p_h_int = static_cast<double>(static_cast<int32_t>(packed & 0x00000000ffffffff));
      const double p_h = p_h_int * hscale_d;
      const data_size_t p_c = static_cast<data_size_t>(CUDARoundInt(
          (m.count_in_quanta != 0u ? p_h_int : p_h) * m.cnt_factor));
      const double o_g = static_cast<double>(static_cast<int32_t>((other & 0xffffffff00000000) >> 32)) * gscale_d;
      const double o_h = static_cast<double>(static_cast<int32_t>(other & 0x00000000ffffffff)) * hscale_d;
      const data_size_t o_c = m.num_data - p_c;
      const bool rev = m.reverse != 0u;
      const double sl_g = rev ? o_g : p_g;
      const double sl_h = rev ? o_h : p_h;
      const data_size_t lc = rev ? o_c : p_c;
      const double sr_g = rev ? p_g : o_g;
      const double sr_h = rev ? p_h : o_h;
      const data_size_t rc = rev ? p_c : o_c;
      if (sl_h >= min_sum_hessian_in_leaf && lc >= min_data_in_leaf &&
          sr_h >= min_sum_hessian_in_leaf && rc >= min_data_in_leaf) {
        const double current_gain = CUDALeafSplits::GetSplitGains<false, false, double>(
            sl_g, sl_h + kEpsilon, sr_g, sr_h + kEpsilon, 0.0,
            lambda_l2_d, 0.0, max_delta_d, lc, rc, m.parent_output);
        if (current_gain > m.min_gain_shift) {
          gbits = static_cast<uint64_t>(__double_as_longlong(current_gain - m.min_gain_shift));
          gt = static_cast<uint32_t>(sm.pos[ow][li]);
        }
      }
    }
#pragma unroll
    for (int tw = 0; tw < 4; ++tw) {
      const unsigned int active_m = __ballot_sync(0xffffffffu, ow == tw && gt != kNoThreshold);
      if (active_m == 0u) continue;
      uint32_t bt = (ow == tw) ? gt : kNoThreshold;
      uint64_t bb = (ow == tw) ? gbits : 0ull;
      uint32_t bli = (ow == tw) ? static_cast<uint32_t>(li) : 0u;
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        const uint32_t other_t = __shfl_xor_sync(0xffffffffu, bt, off);
        const uint64_t other_b = __shfl_xor_sync(0xffffffffu, bb, off);
        const uint32_t other_li = __shfl_xor_sync(0xffffffffu, bli, off);
        if (other_t != kNoThreshold &&
            (bt == kNoThreshold ||
             ((other_b != kInfBits && bb != kInfBits) &&
              (other_b > bb || (other_b == bb && other_t < bt))))) {
          bt = other_t;
          bb = other_b;
          bli = other_li;
        }
      }
      if (lane == 0u) {
        const uint32_t cur_t = sm.red_t[w][tw];
        const uint64_t cur_b = sm.red_bits[w][tw];
        if (cur_t == kNoThreshold ||
            ((bb != kInfBits && cur_b != kInfBits) &&
             (bb > cur_b || (bb == cur_b && bt < cur_t)))) {
          sm.red_t[w][tw] = bt;
          sm.red_bits[w][tw] = bb;
          sm.red_li[w][tw] = static_cast<uint8_t>(bli);
        }
      }
    }
  }
  // Phase 3: merge the 4 per-warp partial winners (only needed when !warp0_only) and mark empty winners invalid.
  if (!warp0_only) {
    __syncthreads();
    if (w != 0u) return;
    if (lane < 4u && sm.cnt[lane] > 0) {
      uint32_t bt = sm.red_t[0][lane];
      uint64_t bb = sm.red_bits[0][lane];
      uint8_t bli = sm.red_li[0][lane];
#pragma unroll
      for (int rw = 1; rw < 4; ++rw) {
        const uint32_t other_t = sm.red_t[rw][lane];
        const uint64_t other_b = sm.red_bits[rw][lane];
        const uint8_t other_li = sm.red_li[rw][lane];
        if (other_t != kNoThreshold &&
            (bt == kNoThreshold ||
             ((other_b != kInfBits && bb != kInfBits) &&
              (other_b > bb || (other_b == bb && other_t < bt))))) {
          bt = other_t;
          bb = other_b;
          bli = other_li;
        }
      }
      sm.red_t[0][lane] = bt;
      sm.red_bits[0][lane] = bb;
      sm.red_li[0][lane] = bli;
      if (bt == kNoThreshold) {
        sm.meta[lane].out->is_valid = false;
      }
    }
    __syncwarp(0xffffffffu);
  } else {
    __syncwarp(0xffffffffu);
    if (lane < 4u && sm.cnt[lane] > 0 && sm.red_t[0][lane] == kNoThreshold) {
      sm.meta[lane].out->is_valid = false;
    }
  }
  // Phase 4: block-coalesced FP64 epilogue (ONLY Warp 0 lanes 0..7 = 4 tasks x 2 children).
  if (threadIdx.x < 8u) {
    const unsigned int ow = threadIdx.x >> 1;
    const bool is_right = (threadIdx.x & 1u) != 0u;
    const uint32_t bt = sm.red_t[0][ow];
    if (sm.meta[ow].active && bt != kNoThreshold) {
      const WarpCoalesceMeta& m = sm.meta[ow];
      const int64_t packed = sm.val[ow][sm.red_li[0][ow]];
      const int64_t other = m.sum_gradients_hessians - packed;
      const double p_g = static_cast<double>(static_cast<int32_t>((packed & 0xffffffff00000000) >> 32)) * gscale_d;
      const double p_h_int = static_cast<double>(static_cast<int32_t>(packed & 0x00000000ffffffff));
      const double p_h = p_h_int * hscale_d;
      const data_size_t p_c = static_cast<data_size_t>(CUDARoundInt(
          (m.count_in_quanta != 0u ? p_h_int : p_h) * m.cnt_factor));
      const double o_g = static_cast<double>(static_cast<int32_t>((other & 0xffffffff00000000) >> 32)) * gscale_d;
      const double o_h = static_cast<double>(static_cast<int32_t>(other & 0x00000000ffffffff)) * hscale_d;
      const data_size_t o_c = m.num_data - p_c;
      const bool rev = m.reverse != 0u;
      const double sl_g = rev ? o_g : p_g;
      const double sl_h = rev ? o_h : p_h;
      const data_size_t lc = rev ? o_c : p_c;
      const double sr_g = rev ? p_g : o_g;
      const double sr_h = rev ? p_h : o_h;
      const data_size_t rc = rev ? p_c : o_c;
      const double child_g = is_right ? sr_g : sl_g;
      const double child_h = is_right ? sr_h : sl_h;
      const data_size_t child_c = is_right ? rc : lc;
      const double child_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false, double>(
          child_g, child_h, 0.0, lambda_l2_d, 0.0, max_delta_d, child_c, m.parent_output);
      const double child_gain = CUDALeafSplits::GetLeafGainGivenOutput<false, double>(
          child_g, child_h, 0.0, lambda_l2_d, child_output);
      CUDASplitInfo* out = m.out;
      if (!is_right) {
        const SplitFindTask* task = m.task;
        const double best_gain = __longlong_as_double(static_cast<long long>(sm.red_bits[0][ow]));  // NOLINT(runtime/int)
        out->is_valid = true;
        out->threshold = rev ? static_cast<uint32_t>(task->num_bin - 2 - bt) :
                               static_cast<uint32_t>(bt + task->mfb_offset - m.shift);
        out->gain = best_gain * task->penalty;
        out->default_left = task->assume_out_default_left;
        out->left_sum_gradients = sl_g;
        out->left_sum_hessians = sl_h;
        out->left_sum_of_gradients_hessians = rev ? other : packed;
        out->left_count = lc;
        out->right_sum_gradients = sr_g;
        out->right_sum_hessians = sr_h;
        out->right_sum_of_gradients_hessians = rev ? packed : other;
        out->right_count = rc;
        out->left_value = child_output;
        out->left_gain = child_gain;
      } else {
        out->right_value = child_output;
        out->right_gain = child_gain;
      }
    }
  }
}

// Dedicated wide-only block-coalesced FP64 warp kernel for 1/64-rate FP64 GPUs (sm_75/86/89/120).
// Splitting out the wide-only coalesced path eliminates the monolithic kernel's narrow/split/fallback
// live-range register pressure, enabling 7 blocks/SM (REG:72, STACK:0) on sm_80+ and 6 blocks/SM
// (REG:<=80, STACK:0) on sm_75. Templated so cuda_best_split_finder_warp_fp32.cu never instantiates it.
template <int = 0>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, 7) FindBestSplitsDiscretizedForLevelWarpCoalescedWideKernel(
#else
__global__ void __launch_bounds__(128, 6) FindBestSplitsDiscretizedForLevelWarpCoalescedWideKernel(
#endif
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int num_tasks,
  const int num_wide,
  const SplitFindTask* tasks,
  const int* task_order,
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2_in,
  const double max_delta_step,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  const bool mid_ppl,
  const bool subtract_on_fly,
  CUDASplitInfo* cuda_best_split_info,
  const CUDADeviceLevelState* dls,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
  PdlLaunchDependents();
  __shared__ __align__(16) WarpCoalesceSmem sm;
  const int active_wide = graph_params != nullptr ? graph_params->warp_num_wide : num_wide;
  const double active_ridge = graph_params != nullptr ? graph_params->hessian_ridge_quanta : hessian_ridge_quanta;
  const unsigned int nu = static_cast<unsigned int>(active_wide);

  const double gscale_d = static_cast<double>(*grad_scale);
  const double hscale_d = static_cast<double>(*hess_scale);
  const double lambda_l2_d = active_ridge > 0.0 ? lambda_l2_in + active_ridge * hscale_d : lambda_l2_in;
  const double max_delta_d = max_delta_step > 0.0 ? max_delta_step : 0.0;
  const float hs_f32_b = static_cast<float>(hscale_d);
  // Skip FP32 pruning when hess_scale is subnormal or astronomical so Phase 2 evaluates all candidates in exact FP64.
  const bool allow_fp32_prune = (hs_f32_b >= FLT_MIN && hs_f32_b <= FLT_MAX / 4.3e9f);

  const unsigned int w = threadIdx.x >> 5;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = blockIdx.x * 4u + w;
  bool is_active_wide = false;
  int my_cnt = 0;
  if (warp < nu * static_cast<unsigned int>(num_pairs) * 2u) {
    const unsigned int unit = warp % nu;
    const unsigned int rest = warp / nu;
    const unsigned int pair_index = rest >> 1;
    if (!DeviceLevelBeyondLivePairs(dls, pair_index)) {
      const bool is_larger = (rest & 1u) != 0;
      const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
      if (is_larger ? desc->larger_valid : desc->smaller_valid) {
        const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
        const data_size_t num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
        const int ordered = task_order == nullptr ? static_cast<int>(unit) : task_order[unit];
        if (ordered >= 0) {
          const unsigned int task_index = static_cast<unsigned int>(ordered);
          const SplitFindTask* task = tasks + task_index;
          const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
            (is_larger ? task_index + num_tasks : task_index);
          CUDASplitInfo* out = cuda_best_split_info + output_offset;
          const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree :
            (leaf_splits->leaf_index < 0 ? nullptr : node_masks[leaf_splits->leaf_index]);
          if (is_feature_used == nullptr || !is_feature_used[task->inner_feature_index]) {
            if (lane == 0u) out->is_valid = false;
          } else {
            const double min_gain_shift = leaf_splits->gain + min_gain_to_split;
            const int64_t sum_gh = leaf_splits->sum_of_gradients_hessians;
            const double parent_output = leaf_splits->leaf_value;
            const uint8_t leaf_num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
            const hist_t* hist_in_leaf = leaf_splits->hist_in_leaf;
            int sub_mode = 0;
            const hist_t* sub_hist_base = nullptr;
            if (subtract_on_fly && is_larger) {
              sub_hist_base = desc->smaller_struct->hist_in_leaf;
              if (leaf_num_bits <= 16) {
                sub_mode = desc->parent_num_bits <= 16 ? 1 : 2;
              } else {
                sub_mode = desc->smaller_num_bits > 16 ? 1 : 2;
              }
            }
            is_active_wide = true;
            const uint32_t num_positions = static_cast<uint32_t>(task->num_bin - task->mfb_offset) +
              ((!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u);
            const uint32_t mid_ppl_slots_c = !mid_ppl ? 8u :
              num_positions <= 64u ? 2u : num_positions <= 128u ? 4u : 8u;
            if (lane == 0u) {
              sm.meta[w].sum_gradients_hessians = sum_gh;
              sm.meta[w].min_gain_shift = min_gain_shift;
              sm.meta[w].parent_output = parent_output;
              sm.meta[w].task = task;
              sm.meta[w].out = out;
              sm.meta[w].num_data = num_data;
              sm.meta[w].reverse = task->reverse ? 1u : 0u;
              sm.meta[w].shift = (!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
              sm.meta[w].active = 1u;
              sm.meta[w].count_in_quanta = task->count_in_quanta ? 1u : 0u;
            }
            if (leaf_num_bits <= 16) {
              if (mid_ppl_slots_c == 2u) {
                my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 2>(
                  reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              } else if (mid_ppl_slots_c == 4u) {
                my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 4>(
                  reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              } else {
                my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 8>(
                  reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              }
            } else {
              if (mid_ppl_slots_c == 2u) {
                my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 2>(
                  reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              } else if (mid_ppl_slots_c == 4u) {
                my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 4>(
                  reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              } else {
                my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 8>(
                  reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                  task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                  sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                  hist_in_leaf, sub_hist_base, sub_mode, allow_fp32_prune);
              }
            }
            if (my_cnt == 0 && lane == 0u) {
              out->is_valid = false;
            }
          }
        }
      }
    }
  }
  WarpCoalesceEvalAndWrite(&sm, w, lane, is_active_wide, my_cnt,
                           gscale_d, hscale_d, lambda_l2_d, max_delta_d,
                           min_data_in_leaf, min_sum_hessian_in_leaf);
}

// Host-side check matching the compile-time kNativeFP64 architectures (sm_80 A100, sm_90 H100) so multi-arch
// binaries always keep 1/2-rate FP64 datacenter GPUs on FindBestSplitsDiscretizedForLevelWarpKernel's native path.
static inline bool WarpDeviceHasNativeFP64() {
#if defined(FALCATA_WARP_NATIVE_FP64)
  return true;
#else
  constexpr int kMaxDevices = 64;
  static std::atomic<int> native_fp64[kMaxDevices] = {};  // 0 unknown, 1 yes, 2 no
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
    return false;
  }
  if (device < kMaxDevices) {
    int state = native_fp64[device].load(std::memory_order_relaxed);
    if (state != 0) {
      return state == 1;
    }
  }
  int major = 0;
  int minor = 0;
  const bool is_native =
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
      ((major == 8 && minor == 0) || (major == 9 && minor == 0));
  if (device < kMaxDevices) {
    native_fp64[device].store(is_native ? 1 : 2, std::memory_order_relaxed);
  }
  return is_native;
#endif
}

// The level launch: one warp per (unit, leaf). The tree's used tasks run in launch order (task_order, or the task
// indices 0.. themselves): first the num_narrow tasks of at most 8 scan positions, eight per unit as 4-lane groups
// (G = 4, positions strided over the lanes), then the num_wide wider ones, one per unit on the whole warp (G = 32).
// WIDE: the launch has wide units (instantiated without them for datasets whose tasks all fit 8 positions, so that
// tier carries neither the G = 32 code's registers nor its shared memory).
// GAIN_T: double (default) or float (cuda_precision=fp32 with warp_find_fp32: zero survivor compaction shared memory,
// zero fp64 survivor rounds, zero fp64 divisions, direct fp32 gains/reduction/child outputs).
template <bool WIDE, typename GAIN_T = double, bool EXTRA_TREES = false>
#if defined(FALCATA_WARP_NATIVE_FP64) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900))
__global__ void __launch_bounds__(128, (WIDE && std::is_same<GAIN_T, double>::value) ? 7 : 1)
FindBestSplitsDiscretizedForLevelWarpKernel(
#else
__global__ void __launch_bounds__(128) FindBestSplitsDiscretizedForLevelWarpKernel(
#endif
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int num_tasks,
  const int num_narrow,
  const int num_wide,
  const int split,
  const SplitFindTask* tasks,
  const int* task_order,
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2_in,
  const double max_delta_step,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  const bool mid_ppl,
  const bool prune_fp32,
  const bool select_int,
  const bool compact_survivors,
  const bool prune_sure,
  const bool subtract_on_fly,
  CUDASplitInfo* cuda_best_split_info,
  const CUDADeviceLevelState* dls,
  const CUDADeviceTreeGraphParams* graph_params = nullptr,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  constexpr bool kFP32 = std::is_same<GAIN_T, float>::value;
  using BitsT = std::conditional_t<kFP32, uint32_t, uint64_t>;
  // find_compact_survivors (fp64 wide units only): each warp's survivor list, at most 256 prefix values (8 bytes each at
  // most) and their positions (one byte each). Unused in fp32 mode, extra_trees mode, and on 1/2-rate FP64 datacenter SMs.
#if defined(FALCATA_WARP_NATIVE_FP64) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900))
  constexpr bool kNativeFP64 = true;
#else
  constexpr bool kNativeFP64 = false;
#endif
  constexpr bool kUseCompactSmem = WIDE && !kFP32 && !kNativeFP64 && !EXTRA_TREES;
  constexpr int kCompactBytesPerWarp = 256 * 8 + 256;
  union SharedWarpBuf {
    unsigned char compact[kUseCompactSmem ? (128 / 32) * kCompactBytesPerWarp : 16];
    WarpCoalesceSmem c;
  };
  __shared__ __align__(16) unsigned char s_raw[kUseCompactSmem ? sizeof(SharedWarpBuf) : 16];
  // find_split_small (wide units only): the block's four partial winners
  __shared__ BitsT s_merge_bits[WIDE ? 4 : 1];
  __shared__ uint32_t s_merge_t[WIDE ? 4 : 1];
  __shared__ float s_merge_thr[WIDE ? 4 : 1];
  unsigned char* s_compact_warp = s_raw + (kUseCompactSmem ? (threadIdx.x / 32u) * kCompactBytesPerWarp : 0u);
  const int active_narrow = graph_params != nullptr ? graph_params->warp_num_narrow : num_narrow;
  const int active_wide = graph_params != nullptr ? graph_params->warp_num_wide : num_wide;
  const double active_ridge = graph_params != nullptr ? graph_params->hessian_ridge_quanta : hessian_ridge_quanta;
  const unsigned int narrow_units = (static_cast<unsigned int>(active_narrow) + 7u) / 8u;
  // cuda_plan key find_split_small (split, wide launches): per (pair, side) the narrow units padded to whole
  // blocks, then four warps (one block) per wide task, so a task's four warps share a block; otherwise the narrow
  // units then one warp per wide task
  // split: the warps per wide task (4 = the block's warps, 1 = one warp per task)
  int active_split = split;
  if constexpr (WIDE) {
    if (graph_params != nullptr) {
      const uint64_t warps_plain = (static_cast<uint64_t>(narrow_units) + static_cast<uint64_t>(active_wide)) *
                                   (static_cast<uint64_t>(num_pairs) * 2u);
      const uint64_t blocks_plain = (warps_plain + 3u) >> 2;
      active_split = (active_wide > 0 && blocks_plain <= graph_params->warp_split_max_blocks) ? 4 : 1;
    }
  }
  const bool split_wide = WIDE && active_split > 1;
  const unsigned int split_u = split_wide ? 4u : 1u;
  const unsigned int narrow_pad = split_wide ? (narrow_units + 3u) & ~3u : narrow_units;
  const unsigned int nu = narrow_pad + (WIDE ? static_cast<unsigned int>(active_wide) * split_u : 0u);

  // Block-coalesced FP64 path on 1/64-rate FP64 GPUs (sm_75/89/120): all 4 warps run pure-FP32 scan + prune in
  // parallel (zero pre-Phase-1 barrier!), then coalesce FP64 cnt_factor divides, surviving FP64 candidates, and
  // FP64 child epilogues into dense warp passes (up to 4x fewer FP64 warp-issues) with 100% bit-identical FP64 math.
  // When total_blk <= 32 (>95% of blocks), warps 1..3 exit after 1 single CTA barrier while Warp 0 completes FP64.
  if constexpr (kUseCompactSmem) {
    const double gscale_d = static_cast<double>(*grad_scale);
    const double hscale_d = static_cast<double>(*hess_scale);
    const double lambda_l2_d = active_ridge > 0.0 ? lambda_l2_in + active_ridge * hscale_d : lambda_l2_in;
    const double max_delta_d = max_delta_step > 0.0 ? max_delta_step : 0.0;
    const bool has_cap_b = max_delta_d > 0.0;
    const float m_f_b = has_cap_b ? __double2float_rn(max_delta_d) : 0.0f;
    const float hs_f32_b = static_cast<float>(hscale_d);
    const bool block_coalesce = !split_wide && prune_fp32 && compact_survivors && select_int && prune_sure &&
        lambda_l2_d >= 0.0 && (!has_cap_b || (m_f_b >= 0x1p-40f && m_f_b <= 0x1p40f)) &&
        min_sum_hessian_in_leaf > 0.0 && hs_f32_b >= FLT_MIN && hs_f32_b <= FLT_MAX / 4.3e9f;
    if (block_coalesce) {
      WarpCoalesceSmem& sm = reinterpret_cast<SharedWarpBuf*>(s_raw)->c;
      const unsigned int w = threadIdx.x >> 5;
      const unsigned int lane = threadIdx.x & 31u;
      const unsigned int warp = blockIdx.x * 4u + w;
      bool is_active_wide = false;
      int my_cnt = 0;
      if (warp < nu * static_cast<unsigned int>(num_pairs) * 2u) {
        const unsigned int unit = warp % nu;
        const unsigned int rest = warp / nu;
        const unsigned int pair_index = rest >> 1;
        if (!DeviceLevelBeyondLivePairs(dls, pair_index)) {
          const bool is_larger = (rest & 1u) != 0;
          const bool narrow = unit < narrow_pad;
          if (!narrow || unit < narrow_units) {
            const unsigned int wide_unit = narrow ? 0u : unit - narrow_pad;
            const unsigned int slot = narrow ? unit * 8u + ((threadIdx.x & 31u) >> 2) :
                                               static_cast<unsigned int>(active_narrow) + wide_unit;
            if (!narrow || slot < static_cast<unsigned int>(active_narrow)) {
              const unsigned int gl = narrow ? 4u : 32u;
              const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
              if (is_larger ? desc->larger_valid : desc->smaller_valid) {
                const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
                const data_size_t num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
                const int ordered = task_order == nullptr ? static_cast<int>(slot) : task_order[slot];
                if (ordered >= 0) {
                  const unsigned int task_index = static_cast<unsigned int>(ordered);
                  const SplitFindTask* task = tasks + task_index;
                  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
                    (is_larger ? task_index + num_tasks : task_index);
                  CUDASplitInfo* out = cuda_best_split_info + output_offset;
                  const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree :
                    (leaf_splits->leaf_index < 0 ? nullptr : node_masks[leaf_splits->leaf_index]);
                  if (is_feature_used == nullptr || !is_feature_used[task->inner_feature_index]) {
                    if ((threadIdx.x & (gl - 1u)) == 0) out->is_valid = false;
                  } else {
                    const double min_gain_shift = leaf_splits->gain + min_gain_to_split;
                    const int64_t sum_gh = leaf_splits->sum_of_gradients_hessians;
                    const double parent_output = leaf_splits->leaf_value;
                    const uint8_t leaf_num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
                    const hist_t* hist_in_leaf = leaf_splits->hist_in_leaf;
                    int sub_mode = 0;
                    const hist_t* sub_hist_base = nullptr;
                    if (subtract_on_fly && is_larger) {
                      sub_hist_base = desc->smaller_struct->hist_in_leaf;
                      if (leaf_num_bits <= 16) {
                        sub_mode = desc->parent_num_bits <= 16 ? 1 : 2;
                      } else {
                        sub_mode = desc->smaller_num_bits > 16 ? 1 : 2;
                      }
                    }
                    if (narrow) {
                      if (leaf_num_bits <= 16) {
                        WarpFindBest<true, int32_t, 2, 4, false, 4, double>(
                          reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                          task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                          sum_gh, num_data, parent_output, gscale_d, hscale_d, prune_fp32, select_int,
                          compact_survivors, prune_sure, nullptr, out, 0u, nullptr, nullptr, nullptr,
                          hist_in_leaf, sub_hist_base, sub_mode);
                      } else {
                        WarpFindBest<false, int64_t, 2, 4, false, 4, double>(
                          reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                          task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                          sum_gh, num_data, parent_output, gscale_d, hscale_d, prune_fp32, select_int,
                          compact_survivors, prune_sure, nullptr, out, 0u, nullptr, nullptr, nullptr,
                          hist_in_leaf, sub_hist_base, sub_mode);
                      }
                    } else {
                      is_active_wide = true;
                      const uint32_t num_positions = static_cast<uint32_t>(task->num_bin - task->mfb_offset) +
                        ((!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u);
                      const uint32_t mid_ppl_slots_c = !mid_ppl ? 8u :
                        num_positions <= 64u ? 2u : num_positions <= 128u ? 4u : 8u;
                      if (lane == 0) {
                        sm.meta[w].sum_gradients_hessians = sum_gh;
                        sm.meta[w].min_gain_shift = min_gain_shift;
                        sm.meta[w].parent_output = parent_output;
                        sm.meta[w].task = task;
                        sm.meta[w].out = out;
                        sm.meta[w].num_data = num_data;
                        sm.meta[w].reverse = task->reverse ? 1u : 0u;
                        sm.meta[w].shift = (!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
                        sm.meta[w].active = 1u;
                        sm.meta[w].count_in_quanta = task->count_in_quanta ? 1u : 0u;
                      }
                      if (leaf_num_bits <= 16) {
                        if (mid_ppl_slots_c == 2u) {
                          my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 2>(
                            reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        } else if (mid_ppl_slots_c == 4u) {
                          my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 4>(
                            reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        } else {
                          my_cnt = WarpFindWidePruneCoalesced<true, int32_t, 8>(
                            reinterpret_cast<const int32_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        }
                      } else {
                        if (mid_ppl_slots_c == 2u) {
                          my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 2>(
                            reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        } else if (mid_ppl_slots_c == 4u) {
                          my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 4>(
                            reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        } else {
                          my_cnt = WarpFindWidePruneCoalesced<false, int64_t, 8>(
                            reinterpret_cast<const int64_t*>(hist_in_leaf) + task->hist_offset,
                            task, lambda_l2_d, max_delta_d, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_shift,
                            sum_gh, num_data, gscale_d, hscale_d, sm.val[w], sm.pos[w],
                            hist_in_leaf, sub_hist_base, sub_mode);
                        }
                      }
                      if (my_cnt == 0 && lane == 0) {
                        out->is_valid = false;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      WarpCoalesceEvalAndWrite(&sm, w, lane, is_active_wide, my_cnt,
                               gscale_d, hscale_d, lambda_l2_d, max_delta_d,
                               min_data_in_leaf, min_sum_hessian_in_leaf);
      return;
    }
  }
  const unsigned int warp = blockIdx.x * 4u + threadIdx.x / 32u;
  if (warp >= nu * static_cast<unsigned int>(num_pairs) * 2u) return;
  const unsigned int unit = warp % nu;
  const unsigned int rest = warp / nu;
  const unsigned int pair_index = rest >> 1;
  if (DeviceLevelBeyondLivePairs(dls, pair_index)) {
    return;  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  }
  const bool is_larger = (rest & 1u) != 0;
  const bool narrow = !WIDE || unit < narrow_pad;
  if (narrow && unit >= narrow_units) return;  // a padding warp of the split layout
  const unsigned int wide_unit = narrow ? 0u : unit - narrow_pad;
  // the wide task's index and, split, this warp's quarter of its positions
  const unsigned int wide_idx = wide_unit / split_u;
  const unsigned int sub = wide_unit % split_u;
  const unsigned int slot = narrow ? unit * 8u + ((threadIdx.x & 31u) >> 2) :
                                     static_cast<unsigned int>(active_narrow) + wide_idx;
  if (narrow && slot >= static_cast<unsigned int>(active_narrow)) return;  // an empty group of the last narrow unit
  // lanes of this item's group
  const unsigned int gl = narrow ? 4u : 32u;
  const GAIN_T lambda_l2 = static_cast<GAIN_T>(active_ridge > 0.0 ?
    lambda_l2_in + active_ridge * static_cast<double>(*hess_scale) : lambda_l2_in);
  const GAIN_T min_sum_hessian_acc = static_cast<GAIN_T>(min_sum_hessian_in_leaf);
  // hoist the double->GAIN_T check once per kernel so nvcc does not emit per-slot DSETP in the fp32 loop
  const GAIN_T max_delta_step_acc = max_delta_step > 0.0 ? static_cast<GAIN_T>(max_delta_step) : static_cast<GAIN_T>(0);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits;
  data_size_t num_data;
  unsigned int task_index;
  const SplitFindTask* task;
  CUDASplitInfo* out;
  GAIN_T min_gain_shift;
  int64_t sum_gradients_hessians;
  GAIN_T parent_output;
  uint8_t leaf_num_bits;
  GAIN_T gscale;
  GAIN_T hscale;
  const hist_t* hist_in_leaf;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
  {
    const int ordered = task_order == nullptr ? static_cast<int>(slot) : task_order[slot];
    if (ordered < 0) return;  // find_group_direction: a padding slot of the narrow order
    task_index = static_cast<unsigned int>(ordered);
  }
  task = tasks + task_index;
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  out = cuda_best_split_info + output_offset;
  {
    // cuda_plan key level_bynode_masks: the leaf's own per-node mask row (a subset of the tree's); null otherwise
    const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree :
      (leaf_splits->leaf_index < 0 ? nullptr : node_masks[leaf_splits->leaf_index]);
    if (is_feature_used == nullptr || !is_feature_used[task->inner_feature_index]) {
      if ((threadIdx.x & (gl - 1u)) == 0 && sub == 0u) out->is_valid = false;
      return;
    }
  }
  min_gain_shift = static_cast<GAIN_T>(leaf_splits->gain + min_gain_to_split);
  sum_gradients_hessians = leaf_splits->sum_of_gradients_hessians;
  parent_output = static_cast<GAIN_T>(leaf_splits->leaf_value);
  leaf_num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
  gscale = static_cast<GAIN_T>(*grad_scale);
  hscale = static_cast<GAIN_T>(*hess_scale);
  hist_in_leaf = leaf_splits->hist_in_leaf;
  int sub_mode = 0;
  const hist_t* sub_hist_base = nullptr;
  if (subtract_on_fly && is_larger) {
    sub_hist_base = desc->smaller_struct->hist_in_leaf;
    if (leaf_num_bits <= 16) {
      sub_mode = desc->parent_num_bits <= 16 ? 1 : 2;
    } else {
      sub_mode = desc->smaller_num_bits > 16 ? 1 : 2;
    }
  }
  uint32_t mid_ppl_slots = 8u;
  if constexpr (WIDE) {
    // scan positions 0 .. fnb + shift - 1 (see WarpFindBest)
    const uint32_t num_positions = static_cast<uint32_t>(task->num_bin - task->mfb_offset) +
      ((!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u);
    // warp_find_mid_ppl (wide units only): a task does not need the full 8-slot unrolled loop PPL=8 reaches for every
    // width up to 256: 2 slots up to 64 positions, 4 up to 128, else 8 (num_bin <= 256). Powers of two rather than one
    // tier per 32 positions: a launch mixing widths runs fewer distinct WarpFindBest bodies at once.
    mid_ppl_slots = !mid_ppl ? 8u : num_positions <= 64u ? 2u : num_positions <= 128u ? 4u : 8u;
  } else {
    (void)mid_ppl_slots;
    (void)s_merge_bits;
    (void)s_merge_t;
    (void)s_merge_thr;
  }
  uint32_t rand_target_t = 0xffffffffu;
  if constexpr (EXTRA_TREES) {
    const uint32_t active_tree_id = (graph_params != nullptr) ? graph_params->extra_tree_counter : extra_tree_counter;
    const int node_leaf = is_larger ? desc->larger_leaf_index : desc->smaller_leaf_index;
    const int pair_split_id = max(desc->smaller_leaf_index, desc->larger_leaf_index);
    rand_target_t = ExtraTreesWarpTargetT(extra_seed, active_tree_id, node_leaf, pair_split_id, task_index, task);
  } else {
    (void)extra_seed;
    (void)extra_tree_counter;
  }
#define FALCATA_WARP_FIND_PPL(B16, ACC_T, PPL, G) \
  WarpFindBest<B16, ACC_T, PPL, G, false, 4, GAIN_T, EXTRA_TREES>( \
    reinterpret_cast<const ACC_T*>(hist_in_leaf) + task->hist_offset, \
    task, lambda_l2, max_delta_step_acc, min_data_in_leaf, min_sum_hessian_acc, min_gain_shift, \
    sum_gradients_hessians, num_data, parent_output, gscale, hscale, prune_fp32, select_int, compact_survivors, \
    prune_sure, s_compact_warp, out, 0u, nullptr, nullptr, nullptr, hist_in_leaf, sub_hist_base, sub_mode, rand_target_t)
#define FALCATA_WARP_FIND(B16, ACC_T) \
  if constexpr (!WIDE) { \
    FALCATA_WARP_FIND_PPL(B16, ACC_T, 2, 4); \
  } else { \
    if (narrow) { \
      FALCATA_WARP_FIND_PPL(B16, ACC_T, 2, 4); \
    } else if (split_wide) { \
      /* find_split_small: this warp's 64 positions of the task (2 per lane), merged over the block's 4 warps */ \
      WarpFindBest<B16, ACC_T, 2, 32, true, 4, GAIN_T, EXTRA_TREES>( \
        reinterpret_cast<const ACC_T*>(hist_in_leaf) + task->hist_offset, \
        task, lambda_l2, max_delta_step_acc, min_data_in_leaf, min_sum_hessian_acc, min_gain_shift, \
        sum_gradients_hessians, num_data, parent_output, gscale, hscale, prune_fp32, select_int, compact_survivors, \
        prune_sure, s_compact_warp, out, sub * 64u, s_merge_bits, s_merge_t, s_merge_thr, \
        hist_in_leaf, sub_hist_base, sub_mode, rand_target_t); \
    } else if (mid_ppl_slots == 2u) { \
      FALCATA_WARP_FIND_PPL(B16, ACC_T, 2, 32); \
    } else if (mid_ppl_slots == 4u) { \
      FALCATA_WARP_FIND_PPL(B16, ACC_T, 4, 32); \
    } else { \
      FALCATA_WARP_FIND_PPL(B16, ACC_T, 8, 32); \
    } \
  }
  if (leaf_num_bits <= 16) {
    FALCATA_WARP_FIND(true, int32_t);
  } else {
    FALCATA_WARP_FIND(false, int64_t);
  }
#undef FALCATA_WARP_FIND
#undef FALCATA_WARP_FIND_PPL
}

template <typename GAIN_T>
int CUDABestSplitFinder::WarpFindWideBlocksPerSM() const {
  int blocks_per_sm = 0;
  CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocks_per_sm, FindBestSplitsDiscretizedForLevelWarpKernel<true, GAIN_T>, 128, 0));
  return blocks_per_sm;
}

template <typename GAIN_T>
void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner(
  const unsigned int blocks,
  const bool wide,
  const int num_narrow,
  const int num_wide,
  const int split,
  const int* task_order,
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const bool subtract_on_fly,
  const bool indirect) {
  const bool mid_ppl = FalcataPlan::Get().warp_find_mid_ppl;
  const bool prune_fp32 = FalcataPlan::Get().find_prune_fp32;
  const bool select_int = FalcataPlan::Get().find_select_int;
  const bool compact_survivors = FalcataPlan::Get().find_compact_survivors;
  const bool prune_sure = FalcataPlan::Get().find_prune_sure;
  #define FindBestSplitsDiscretizedForLevelWarpKernel_ARGS \
    cuda_is_feature_used_bytree_.RawData(), LevelNodeMaskTable(), num_tasks_, \
    indirect ? 0 : num_narrow, indirect ? 0 : num_wide, indirect ? 1 : split, cuda_split_find_tasks_.RawData(), \
    task_order, pair_descs, num_pairs, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, \
    max_delta_step_, grad_scale, hess_scale, indirect ? 0.0 : hessian_ridge_quanta_, mid_ppl, prune_fp32, select_int, \
    compact_survivors, prune_sure, subtract_on_fly, cuda_best_split_info_.RawData(), device_level_state_, \
    indirect ? device_tree_graph_params_ : nullptr, static_cast<uint32_t>(extra_seed_), \
    indirect ? 0u : active_extra_tree_counter_
  if (!wide) {
    if (extra_trees_) {
      FindBestSplitsDiscretizedForLevelWarpKernel<false, GAIN_T, true><<<blocks, 128, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
    } else {
      FindBestSplitsDiscretizedForLevelWarpKernel<false, GAIN_T, false><<<blocks, 128, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
    }
  } else {
    if constexpr (std::is_same<GAIN_T, double>::value) {
      const bool has_cap_h = max_delta_step_ > 0.0;
      const float m_f_h = has_cap_h ? static_cast<float>(max_delta_step_) : 0.0f;
      // In indirect CUDA-graph mode, a captured graph replays across trees whose colsample_bytree-sampled
      // warp_num_narrow can vary; require zero narrow tasks in the entire dataset so warp_num_narrow is always 0.
      const bool wide_only_ok = indirect ? (warp_find_num_narrow_ == 0) : (num_narrow == 0);
      const bool use_coalesced_kernel = !extra_trees_ && !WarpDeviceHasNativeFP64() && (split <= 1) && wide_only_ok &&
          prune_fp32 && compact_survivors && select_int && prune_sure && lambda_l2_ >= 0.0 &&
          (!has_cap_h || (m_f_h >= 0x1p-40f && m_f_h <= 0x1p40f)) && min_sum_hessian_in_leaf_ > 0.0;
      if (use_coalesced_kernel) {
        FindBestSplitsDiscretizedForLevelWarpCoalescedWideKernel<><<<blocks, 128, 0, cuda_streams_[0]>>>(
          cuda_is_feature_used_bytree_.RawData(), LevelNodeMaskTable(), num_tasks_,
          indirect ? 0 : num_wide, cuda_split_find_tasks_.RawData(),
          task_order, pair_descs, num_pairs, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_,
          lambda_l2_, max_delta_step_, grad_scale, hess_scale, indirect ? 0.0 : hessian_ridge_quanta_, mid_ppl,
          subtract_on_fly, cuda_best_split_info_.RawData(), device_level_state_,
          indirect ? device_tree_graph_params_ : nullptr);
        return;
      }
    }
    if (extra_trees_) {
      FindBestSplitsDiscretizedForLevelWarpKernel<true, GAIN_T, true><<<blocks, 128, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
    } else {
      FindBestSplitsDiscretizedForLevelWarpKernel<true, GAIN_T, false><<<blocks, 128, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
    }
  }
  #undef FindBestSplitsDiscretizedForLevelWarpKernel_ARGS
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_WARP_CUH_
