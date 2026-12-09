/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_LEAN_CUH_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_LEAN_CUH_

#include "cuda_multiclass_objective_common.cuh"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

namespace cuda_multiclass_detail {

// cuda_plan key softmax_fp64_lean: cancellation-free reduced-FP64 multiclass softmax for num_class <= 32 when
// score_t is float.
//
// Why cancellation-free: the naive lean softmax loses precision in (1 - p[kmax]) and (p[kmax] - 1) as p[kmax] -> 1.
// Instead we find kmax = argmax_k s[k] (e[kmax] = 1.0 exact), compute e[k] = exp(s[k] - wmax) for k != kmax, sum
// S_other = sum_{k != kmax} e[k] >= 0, form wsum = 1.0 + S_other, and compute inv_wsum = 1 / wsum once per row via
// __frcp_rn + one double Newton step. Then:
//   - for k != kmax: p[k] = e[k] * inv_wsum <= 0.5, so 1 - p[k] >= 0.5 and |p[k] - 1| >= 0.5 (zero cancellation);
//   - for k == kmax: 1 - p[kmax] = S_other * inv_wsum = qmax (zero cancellation in our evaluation!).
//
// Error bounds vs the original double expression (N = num_class <= 32):
//   - SoftmaxLeanExpNeg(d) for d in [-700, 0] uses a 512-entry table (k = rint(d_rn * 512/ln2), |k - d*512/ln2| <=
//     0.545 accounting for float rounding of d near -700, so |r| <= 0.000738; single FMA reduction omitting lo:
//     |k * lo| <= 2.34e-14 < 2^-45.27), fp32 tail = rf^2 * (1/2 + rf/6 + rf^2/24) (error <= 2^-22 * 2.73e-7 = 6.5e-14),
//     dr = r + tail, scaled = fma(dr, tbl, tbl): ONLY 3 FP64 ops per exp, total relative error < 2^-43.1 (measured max
//     2^-43.79).
//   - S_other (<= 31 non-negative adds): < 2^-43.0; wsum = 1 + S_other: < 2^-43.0; inv_wsum (one Newton step from
//     __frcp_rn(SoftmaxLeanApproxFloatRN(wsum)), error <= 2^-46): < 2^-42.8 relative to 1 / wsum*.
//   - Original kernel's wsum_orig has relative error < 2^-47.9 and absolute error <= (N - 1)*2^-53*wsum + 2^-51*S_other,
//     so p_orig[k] for k != kmax is within 2^-41.9 (< 2200 double ulps) of our p[k]; margin 4096 ulps for p/g and
//     6144 ulps for h (>2x slack).
//   - For k == kmax:
//     (1) If S_other < 2^-55, then sum_{k != kmax} e_orig[k] < 2^-54 < 0.5 * ulp(1.0), so wsum_orig == 1.0
//         bit-for-bit, p_orig[kmax] == 1.0 exact, g_orig = (label == kmax ? +0.0 : weight), and h_orig = +0.0 exact.
//     (2) Otherwise, original double cancellation in 1 - 1/wsum_orig satisfies |q_orig - q*| <= N * 2^-53 + 2^-50.5*q*,
//         so margin = 4096 (or 6144 for h) + 1.25 * N / SoftmaxLeanApproxFloatRN(qmax).
//     (3) If that kmax margin fails (e.g. S_other in [2^-55, 1e-5]) and S_other < 0.25, we sum e[k] in exact class
//         order using Dekker's FastTwoSum to certify wsum_ord == wsum_orig bit-for-bit (fails only when an addition
//         lands within 2^-41 * S_other of a double midpoint of 1.0, < 0.5% at 1e-6 and < 1e-6 at 1e-10!), then run
//         ONE exact FP64 division 1.0 / wsum_ord for kmax alone without recomputing any exp().
//   - Underflow to +0.0f: for proven non-negative quantities with margin < 2^27 (relative error <= margin * 2^-52 <
//     2^-25), any double in [0, 2^-151) implies original double in [0, 2^-151 * (1 + 2^-25) < 2^-150 = 0.5 *
//     FLT_TRUE_MIN), which provably rounds to +0.0f.
//   - Any row still failing a check runs MulticlassSoftmaxExactFallback (the exact original double expression).

template <bool USE_WEIGHT, int MAX_CLASS>
__device__ __noinline__ void MulticlassSoftmaxExactFallback(
  const double* cuda_scores, const int label, const double weight,
  const double factor, const int num_class, const data_size_t num_data,
  const data_size_t data_index, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const size_t stride = static_cast<size_t>(num_data);
  double p[MAX_CLASS];
#pragma unroll
  for (int k = 0; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      p[k] = cuda_scores[stride * k + data_index];
    }
  }
  double wmax = p[0];
#pragma unroll
  for (int k = 1; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      wmax = max(p[k], wmax);
    }
  }
  double wsum = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      p[k] = exp(p[k] - wmax);
      wsum += p[k];
    }
  }
#pragma unroll
  for (int k = 0; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      const double pk = p[k] / static_cast<double>(wsum);
      const size_t idx = stride * k + data_index;
      if (!USE_WEIGHT) {
        cuda_out_gradients[idx] = static_cast<score_t>(label == k ? pk - 1.0f : pk);
        cuda_out_hessians[idx] = static_cast<score_t>(factor * pk * (1.0f - pk));
      } else {
        cuda_out_gradients[idx] = static_cast<score_t>(label == k ? (pk - 1.0f) * weight : pk * weight);
        cuda_out_hessians[idx] = static_cast<score_t>((factor * pk * (1.0f - pk)) * weight);
      }
    }
  }
}

template <bool USE_WEIGHT, int MAX_CLASS, bool FUSE_MINMAX = false>
__global__ void __launch_bounds__(kSoftmaxLeanBlockSize)
GetGradientsKernel_MulticlassSoftmaxRegistersLean(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const double factor, const int num_class, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_block_minmax = nullptr, const int num_blocks = 0) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const size_t stride = static_cast<size_t>(num_data);
  constexpr int kRows = FUSE_MINMAX ? kSoftmaxLeanRowsPerThread : 1;
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t chunk_start =
    FUSE_MINMAX ? (static_cast<data_size_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_MULTICLASS)
                : (static_cast<data_size_t>(blockIdx.x) * kSoftmaxLeanBlockSize);
  const data_size_t chunk_rem = num_data - chunk_start;
  const bool full_chunk = FUSE_MINMAX ? (chunk_rem >= GET_GRADIENTS_BLOCK_SIZE_MULTICLASS)
                                      : (chunk_rem >= kSoftmaxLeanBlockSize);
  if constexpr (!FUSE_MINMAX) {
    if (static_cast<data_size_t>(threadIdx.x) >= chunk_rem) {
      return;
    }
  }

  [[maybe_unused]] uint32_t fallback_rows = 0;

#pragma unroll 1
  for (int r = 0; r < kRows; ++r) {
    const data_size_t row_offset = static_cast<data_size_t>(r * kSoftmaxLeanBlockSize);
    if constexpr (FUSE_MINMAX) {
      if (r > 0 && row_offset >= chunk_rem) {
        break;
      }
    }
    const data_size_t local_row = row_offset + static_cast<data_size_t>(threadIdx.x);
    if constexpr (FUSE_MINMAX) {
      if (!full_chunk && local_row >= chunk_rem) {
        continue;
      }
    }
    const data_size_t data_index = chunk_start + local_row;
    const int label = static_cast<int>(cuda_labels[data_index]);
    const double weight = USE_WEIGHT ? static_cast<double>(cuda_weights[data_index]) : 1.0;

    bool ok = (num_class >= 2) && SoftmaxLeanWideNormal(factor);
    if (USE_WEIGHT) {
      ok = ok && SoftmaxLeanWideNormal(weight) && (weight > 0.0);
    }

    double p[MAX_CLASS];
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      // Unconditionally define every p[k] so nvvm emits no loop-carried PHI nodes across the r-loop.
      p[k] = (k < num_class) ? cuda_scores[stride * k + data_index] : 0.0;
    }
    double wmax = p[0];
    int kmax = 0;
#pragma unroll
    for (int k = 1; k < MAX_CLASS; ++k) {
      if (k < num_class) {
        if (p[k] > wmax) {
          wmax = p[k];
          kmax = k;
        }
      }
    }
    const unsigned long long wmax_exp =  // NOLINT(runtime/int)
      static_cast<unsigned long long>(__double_as_longlong(wmax)) & 0x7ff0000000000000ull;  // NOLINT(runtime/int)
    if (wmax_exp == 0x7ff0000000000000ull) {
      ok = false;
    }

    double s_other = 0.0;
    double e_label = 0.0;
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      if (k < num_class && k != kmax) {
        const double d = p[k] - wmax;
        double ek = 0.0;
        // Under USE_WEIGHT, require d >= -650.0 so e[k] >= exp(-650) > 2^-938 and pk, h stay strictly inside
        // SoftmaxLeanWideNormal (>= 2^-959) before multiplying by weight (rows with d < -650 fall back so extreme
        // weights like 1e300 cannot turn a clamped 0 into a wrong float). Unweighted rows safely clamp d < -700.0
        // (e[k] < 2^-1009 << 0.5 * FLT_TRUE_MIN) to 0.0.
        if (!(d <= 0.0)) {
          ok = false;
        } else if (d >= (USE_WEIGHT ? -650.0 : -700.0)) {
          ek = SoftmaxLeanExpNeg(d);
          s_other += ek;
        } else if (USE_WEIGHT) {
          ok = false;
        }
        p[k] = ek;
        if (k == label) {
          e_label = ek;
        }
      }
    }

    if (ok) {
      const double wsum = 1.0 + s_other;
      const double inv0 = SoftmaxLeanFloatToDouble(__frcp_rn(SoftmaxLeanApproxFloatRN(wsum)));
      const double inv_wsum = fma(fma(-wsum, inv0, 1.0), inv0, inv0);
      const double f_inv = factor * inv_wsum;

      // Precompute k == kmax ONCE per row (outside the unrolled class loop)
      float g_kmax_out = 0.0f;
      float h_kmax_out = 0.0f;
      bool kmax_ok = true;
      if (s_other < 0x1.0p-55) {
        // Proven wsum_orig == 1.0 exact -> p_max_orig == 1.0 exact -> (1 - p_max_orig) == +0.0 exact
        g_kmax_out = (label == kmax) ? 0.0f : (USE_WEIGHT ? static_cast<float>(weight) : 1.0f);
        h_kmax_out = 0.0f;
      } else {
        const double qmax = s_other * inv_wsum;
        const float qmax_f = SoftmaxLeanApproxFloatRN(qmax);
        if (!(qmax_f > 0.0f)) {
          kmax_ok = false;
        } else {
          const float qmax_cancel_margin = 1.25f * static_cast<float>(num_class) / qmax_f;
          const double g_val = (label == kmax) ? -qmax : inv_wsum;
          const double h_val = f_inv * qmax;
          const double gw = USE_WEIGHT ? (g_val * weight) : g_val;
          const double hw = USE_WEIGHT ? (h_val * weight) : h_val;
          const float g_margin = (label == kmax) ? (4096.0f + qmax_cancel_margin) : 4096.0f;
          const float h_margin = 6144.0f + qmax_cancel_margin;
          if (!SoftmaxLeanSettledFloat(gw, g_margin, &g_kmax_out) ||
              !SoftmaxLeanSettledNonNegFloat(hw, h_margin, &h_kmax_out)) {
            kmax_ok = false;
          }
        }
      }

      // If kmax failed the cancellation margin (e.g. S_other in [2^-55, 1e-5]), try to certify exact class-order
      // wsum_ord == wsum_orig via Dekker's FastTwoSum so we only pay ONE FP64 division (zero exp() calls!).
      if (!kmax_ok && s_other < 0.25) {
        bool wsum_exact = true;
        double acc = 0.0;
        bool seen_kmax = false;
#pragma unroll
        for (int k = 0; k < MAX_CLASS; ++k) {
          if (k < num_class) {
            if (k == kmax) {
              const double s = __dadd_rn(1.0, acc);
              const double rem = __dsub_rn(acc, __dsub_rn(s, 1.0));
              const double err = acc * 0x1.0p-41 + 0x1.0p-90;
              if (!(fabs(rem) + err < 0x1.0p-53)) {
                wsum_exact = false;
              }
              acc = s;
              seen_kmax = true;
            } else if (!seen_kmax) {
              acc = __dadd_rn(acc, p[k]);
            } else {
              const double s = __dadd_rn(acc, p[k]);
              const double rem = __dsub_rn(p[k], __dsub_rn(s, acc));
              const double err = p[k] * 0x1.0p-42 + 0x1.0p-90;
              if (!(fabs(rem) + err < 0x1.0p-53)) {
                wsum_exact = false;
              }
              acc = s;
            }
          }
        }
        if (wsum_exact) {
          const double pk = 1.0 / acc;
          if (!USE_WEIGHT) {
            g_kmax_out = static_cast<float>(label == kmax ? pk - 1.0f : pk);
            h_kmax_out = static_cast<float>(factor * pk * (1.0f - pk));
          } else {
            g_kmax_out = static_cast<float>(label == kmax ? (pk - 1.0f) * weight : pk * weight);
            h_kmax_out = static_cast<float>((factor * pk * (1.0f - pk)) * weight);
          }
          kmax_ok = true;
        }
      }
      if (!kmax_ok) {
        ok = false;
      }

      // Precompute k == label (when label != kmax) ONCE per row (1 DFMA instead of num_class DADDs)
      float g_label_out = 0.0f;
      if (ok && label != kmax && label >= 0 && label < num_class) {
        const double g_val = fma(e_label, inv_wsum, -1.0);
        const double gw = USE_WEIGHT ? (g_val * weight) : g_val;
        if (!SoftmaxLeanSettledFloat(gw, 4096.0f, &g_label_out)) {
          ok = false;
        }
      }

      if (ok) {
#pragma unroll
        for (int k = 0; k < MAX_CLASS; ++k) {
          if (k < num_class) {
            float g_out = g_kmax_out;
            float h_out = h_kmax_out;
            if (k != kmax) {
              const double pk = p[k] * inv_wsum;
              const double fp = p[k] * f_inv;
              const double h_val = fma(-pk, fp, fp);
              const double hw = USE_WEIGHT ? (h_val * weight) : h_val;
              if (!SoftmaxLeanSettledNonNegFloat(hw, 6144.0f, &h_out)) {
                ok = false;
              }
              if (k == label) {
                g_out = g_label_out;
              } else {
                const double gw = USE_WEIGHT ? (pk * weight) : pk;
                if (!SoftmaxLeanSettledNonNegFloat(gw, 4096.0f, &g_out)) {
                  ok = false;
                }
              }
            }
            const size_t idx = stride * k + data_index;
            cuda_out_gradients[idx] = static_cast<score_t>(g_out);
            cuda_out_hessians[idx] = static_cast<score_t>(h_out);
          }
        }
      }
    }

    if (!ok) {
      if constexpr (!FUSE_MINMAX) {
        MulticlassSoftmaxExactFallback<USE_WEIGHT, MAX_CLASS>(
          cuda_scores, label, weight, factor, num_class, num_data, data_index,
          cuda_out_gradients, cuda_out_hessians);
      } else {
        fallback_rows |= (1u << r);
      }
    }
  }

  if constexpr (FUSE_MINMAX) {
    if (fallback_rows != 0) {
      for (int r = 0; r < kRows; ++r) {
        if ((fallback_rows >> r) & 1u) {
          const data_size_t data_index =
            chunk_start + static_cast<data_size_t>(r * kSoftmaxLeanBlockSize) + static_cast<data_size_t>(threadIdx.x);
          const int label = static_cast<int>(cuda_labels[data_index]);
          const double weight = USE_WEIGHT ? static_cast<double>(cuda_weights[data_index]) : 1.0;
          MulticlassSoftmaxExactFallback<USE_WEIGHT, MAX_CLASS>(
            cuda_scores, label, weight, factor, num_class, num_data, data_index,
            cuda_out_gradients, cuda_out_hessians);
        }
      }
    }
    const uint32_t lane = threadIdx.x % WARPSIZE;
    const uint32_t warp_id = threadIdx.x / WARPSIZE;
    ReduceChunkGradHessMinMaxFromOutputs(
      cuda_out_gradients, cuda_out_hessians, num_class, stride,
      chunk_start, chunk_rem, full_chunk, chunk, num_blocks, lane, warp_id, out_block_minmax);
  }
}

template <bool USE_WEIGHT, int MAX_CLASS, bool FUSE_MINMAX>
static bool LaunchMulticlassSoftmaxRegistersLeanForMaxClass(
    const double* scores, const label_t* labels, const label_t* weights,
    const double factor, const int num_class, const data_size_t num_data,
    score_t* gradients, score_t* hessians, score_t* out_block_minmax) {
  if (num_class > MAX_CLASS) {
    return false;
  }
  if constexpr (FUSE_MINMAX) {
    // FUSE_MINMAX lean: 256 threads * 4 rows/thread = 1024-row chunks matching CUDAPrecomputedGradMinMax::kBlockSize
    const int minmax_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
    GetGradientsKernel_MulticlassSoftmaxRegistersLean<USE_WEIGHT, MAX_CLASS, true>
      <<<minmax_blocks, kSoftmaxLeanBlockSize>>>(
        scores, labels, weights, factor, num_class, num_data, gradients, hessians,
        out_block_minmax, minmax_blocks);
  } else {
    const int lean_blocks = CUDABlockCount(num_data, kSoftmaxLeanBlockSize);
    GetGradientsKernel_MulticlassSoftmaxRegistersLean<USE_WEIGHT, MAX_CLASS, false>
      <<<lean_blocks, kSoftmaxLeanBlockSize>>>(
        scores, labels, weights, factor, num_class, num_data, gradients, hessians);
  }
  return true;
}

template <bool USE_WEIGHT>
bool LaunchMulticlassSoftmaxRegistersLeanByWeight(
    const bool fuse_minmax, const double* scores, const label_t* labels,
    const label_t* weights, const double factor, const int num_class,
    const data_size_t num_data, score_t* gradients, score_t* hessians,
    score_t* out_block_minmax) {
  if constexpr (kSoftmaxLeanScoreIsFloat) {
    if (fuse_minmax) {
      return LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 8, true>(
                 scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
             LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 16, true>(
                 scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
             LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 32, true>(
                 scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax);
    }
    return LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 8, false>(
               scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
           LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 16, false>(
               scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
           LaunchMulticlassSoftmaxRegistersLeanForMaxClass<USE_WEIGHT, 32, false>(
               scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr);
  } else {
    (void)fuse_minmax;
    (void)scores;
    (void)labels;
    (void)weights;
    (void)factor;
    (void)num_class;
    (void)num_data;
    (void)gradients;
    (void)hessians;
    (void)out_block_minmax;
    return false;
  }
}

}  // namespace cuda_multiclass_detail

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_LEAN_CUH_
