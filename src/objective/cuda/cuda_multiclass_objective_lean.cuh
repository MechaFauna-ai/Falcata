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

// cuda_plan key softmax_fp64_lean: cancellation-free double-float (hi + lo, ~48 bits via strict round-to-nearest FP32
// FMA) multiclass softmax for num_class <= 32 when score_t is float. Eliminates the FP64 pipe bottleneck on 1/32- and
// 1/64-rate FP64 GPUs (sm_75/86/89/120): only the N-1 logit differences d = s[k] - wmax execute on the FP64 pipe
// (preserving exact cancellation for arbitrary score offsets); the wmax scan and d range checks use order-preserving
// integer bit operations, and exp(d), wsum, reciprocal Newton step, probabilities, gradients, hessians, and rounding
// certification run entirely in zero-FP64 LeanDF.
//
// Why cancellation-free:
//   - For k != kmax: p[k] = e[k] * inv_wsum <= 0.5, so 1 - p[k] >= 0.5 and |p[k] - 1| >= 0.5 (zero cancellation).
//   - For k == kmax: 1 - p[kmax] = S_other * inv_wsum = qmax (zero cancellation in our evaluation).
//
// Certified error bounds vs the original double expression (N = num_class <= 32, factor in (0, 16], d in [-40, 0]):
//   - LeanExpDF(d) for d in [-40, -2^-50]: relative error < 2^-43.3 + 2^-44.5 * 40 < 2^-39.0 (measured max < 2^-40.5);
//     for d in [-2^-50, 0]: e^d = 1 to within 2^-50.
//   - Unweighted d < -115: e^d < 2^-165, so pk < 2^-165 and factor * pk * (1 - pk) < 2^-161 << 2^-150 = 0.5 *
//     FLT_TRUE_MIN, provably rounding to +0.0f (and pk - 1 to -1.0f), with < 2^-160 effect on wsum >= 1.
//   - S_other (<= 31 non-negative DF adds), wsum = 1 + S_other, one DF Newton step for inv_wsum, and pk/omp/h:
//     certified with >= 2x analytical slack (and >5x vs measured max) by eps_g = 2^-38 and eps_h = 2^-37 (plus
//     1.5 * N * 2^-53 / qmax for original double cancellation at k == kmax). LeanSettledDF enforces [2^-60, 2^97)
//     for every accepted output (FTZ-safe; intermediate pk near d = -40 with N = 32 can reach ~2^-63 and falls back).
//   - For high-confidence k == kmax:
//     (1) S_other < 2^-55 proves wsum_orig == 1.0 exact -> p[kmax] == 1.0 exact, g_kmax = (label==kmax ? 0 : w), h = 0.
//     (2) If kmax's cancellation margin fails while S_other < 0.25, exact class-order Dekker FastTwoSum certifies
//         wsum_ord == wsum_orig bit-for-bit (widened error terms 2^-38 / 2^-39 for LeanExpDF), paying ONE FP64
//         division for kmax alone without recomputing any exp().
//   - Any row still failing a check runs MulticlassSoftmaxExactFallback (the original double expression).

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

  // Factor is uniform across all rows in the grid; convert to LeanDF once outside the row loop.
  LeanDF factor_df{0.0f, 0.0f};
  const bool factor_ok = (num_class >= 2) && LeanDoubleToDF(factor, &factor_df) &&
                         LeanDFInSafeRange(factor_df.hi) && (factor_df.hi > 0.0f) && (factor_df.hi <= 16.0f);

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
    const label_t weight_raw = USE_WEIGHT ? cuda_weights[data_index] : static_cast<label_t>(1.0f);

    bool ok = factor_ok;
    float weight_f = 1.0f;
    [[maybe_unused]] LeanDF weight_df{1.0f, 0.0f};
    if (USE_WEIGHT) {
      if constexpr (std::is_same<label_t, float>::value) {
        weight_f = weight_raw;
        ok = ok && (weight_f > 0.0f) && LeanDFInSafeRange(weight_f);
      } else {
        const double weight_d = static_cast<double>(weight_raw);
        ok = ok && (weight_d > 0.0) && LeanDoubleToDF(weight_d, &weight_df) && LeanDFInSafeRange(weight_df.hi);
      }
    }

    // Reuse the same 64-bit register slots for raw double scores (pass 1) and LeanDF exp values (passes 2-3).
    union ScoreOrDF {
      double d;
      LeanDF df;
    };
    ScoreOrDF p[MAX_CLASS];
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      // Unconditionally define every p[k] so nvvm emits no loop-carried PHI nodes across the r-loop.
      p[k].d = (k < num_class) ? cuda_scores[stride * k + data_index] : 0.0;
    }
    // Order-preserving integer key for finite IEEE-754 doubles (avoids FP64 DSETP instructions on sm_75/86/89/120).
    // Reject any NaN or +-Inf score via biased exponent == 0x7ff.
    auto score_key = [&](const double v) -> int64_t {
      const int64_t b = static_cast<int64_t>(__double_as_longlong(v));
      if ((static_cast<uint64_t>(b) & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) {
        ok = false;
      }
      return b ^ ((b >> 63) & 0x7fffffffffffffffll);
    };
    double wmax = p[0].d;
    int64_t wmax_key = score_key(wmax);
    int kmax = 0;
#pragma unroll
    for (int k = 1; k < MAX_CLASS; ++k) {
      if (k < num_class) {
        const int64_t key = score_key(p[k].d);
        if (key > wmax_key) {
          wmax_key = key;
          wmax = p[k].d;
          kmax = k;
        }
      }
    }

    LeanDF s_other{0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      if (k < num_class && k != kmax) {
        const double d = p[k].d - wmax;
        const unsigned long long dbits = static_cast<unsigned long long>(__double_as_longlong(d));  // NOLINT(runtime/int)
        const unsigned long long dmag = dbits & 0x7fffffffffffffffull;  // NOLINT(runtime/int)
        const bool is_neg_or_zero = (dbits == 0ull) || ((dbits >> 63) != 0ull);
        LeanDF ek{0.0f, 0.0f};
        if (!is_neg_or_zero || dmag >= 0x7ff0000000000000ull) {
          ok = false;
        } else if (dmag <= 0x4044000000000000ull) {  // -40.0 <= d <= 0.0
          if (dmag <= 0x3cd0000000000000ull) {       // -2^-50 <= d <= 0.0
            ek = {1.0f, 0.0f};
          } else {
            LeanDF d_df;
            if (!LeanDoubleToDF(d, &d_df)) {
              ok = false;
            } else {
              ek = LeanExpDF(d_df);
            }
          }
          s_other = LeanDFAdd(s_other, ek);
        } else if (!USE_WEIGHT && dmag > 0x405cc00000000000ull) {  // d < -115.0 (finite)
          // e^d < 2^-165 -> pk and factor * pk * (1 - pk) < 2^-161 << 0.5 * FLT_TRUE_MIN, provably +0.0f.
          ek = {0.0f, 0.0f};
        } else {
          ok = false;
        }
        p[k].df = ek;
      }
    }

    if (ok) {
      const LeanDF wsum_s = LeanTwoSum(1.0f, s_other.hi);
      const LeanDF wsum = LeanQuickTwoSum(wsum_s.hi, __fadd_rn(wsum_s.lo, s_other.lo));
      const float inv0 = __frcp_rn(wsum.hi);
      const LeanDF r_inv = LeanDFSub({1.0f, 0.0f}, LeanDFMulF(wsum, inv0));
      const LeanDF inv_wsum = LeanTwoSum(inv0, __fmul_rn(r_inv.hi, inv0));
      const LeanDF f_inv = LeanDFMul(factor_df, inv_wsum);

      // Precompute k == kmax ONCE per row (outside the unrolled class loop)
      float g_kmax_out = 0.0f;
      float h_kmax_out = 0.0f;
      bool kmax_ok = true;
      if (s_other.hi < 0x1.0p-55f) {
        // Proven sum e_orig[k] < 2^-54 < 0.5 * ulp(1.0) -> wsum_orig == 1.0 exact -> p_max_orig == 1.0 exact.
        g_kmax_out = (label == kmax) ? 0.0f : (USE_WEIGHT ? static_cast<float>(weight_raw) : 1.0f);
        h_kmax_out = 0.0f;
      } else {
        const LeanDF qmax = LeanDFMul(s_other, inv_wsum);
        if (!LeanDFInSafeRange(qmax.hi)) {
          kmax_ok = false;
        } else {
          const float cancel_rel =
            __fmul_rn(__fmul_rn(1.5f * static_cast<float>(num_class), 0x1.0p-53f), __frcp_rn(qmax.hi));
          LeanDF gv = (label == kmax) ? LeanDF{-qmax.hi, -qmax.lo} : inv_wsum;
          LeanDF hv = LeanDFMul(f_inv, qmax);
          if (USE_WEIGHT) {
            if (!LeanDFInSafeRange(gv.hi) || !LeanDFInSafeRange(hv.hi)) {
              kmax_ok = false;
            } else if constexpr (std::is_same<label_t, float>::value) {
              gv = LeanDFMulF(gv, weight_f);
              hv = LeanDFMulF(hv, weight_f);
            } else {
              gv = LeanDFMul(gv, weight_df);
              hv = LeanDFMul(hv, weight_df);
            }
          }
          const float eps_g = (label == kmax) ? __fadd_rn(0x1.0p-38f, cancel_rel) : 0x1.0p-38f;
          const float eps_h = __fadd_rn(0x1.0p-37f, cancel_rel);
          if (kmax_ok && (!LeanSettledDF(gv, eps_g, &g_kmax_out) || !LeanSettledDF(hv, eps_h, &h_kmax_out))) {
            kmax_ok = false;
          }
        }
      }

      // If kmax failed the cancellation margin (e.g. S_other in [2^-55, 1e-5]) and S_other < 0.25, certify exact
      // class-order wsum_ord == wsum_orig via Dekker's FastTwoSum so we pay ONE FP64 division (zero exp() calls!).
      if (!kmax_ok && s_other.hi < 0.25f) {
        bool wsum_exact = true;
        double acc = 0.0;
        bool seen_kmax = false;
#pragma unroll
        for (int k = 0; k < MAX_CLASS; ++k) {
          if (k < num_class) {
            if (k == kmax) {
              const double s = __dadd_rn(1.0, acc);
              const double rem = __dsub_rn(acc, __dsub_rn(s, 1.0));
              const double err = acc * 0x1.0p-38 + 0x1.0p-90;
              if (!(fabs(rem) + err < 0x1.0p-53)) {
                wsum_exact = false;
              }
              acc = s;
              seen_kmax = true;
            } else {
              const double pk_d = static_cast<double>(p[k].df.hi) + static_cast<double>(p[k].df.lo);
              if (!seen_kmax) {
                acc = __dadd_rn(acc, pk_d);
              } else {
                const double s = __dadd_rn(acc, pk_d);
                const double rem = __dsub_rn(pk_d, __dsub_rn(s, acc));
                const double err = pk_d * 0x1.0p-38 + 0x1.0p-90;
                if (!(fabs(rem) + err < 0x1.0p-53)) {
                  wsum_exact = false;
                }
                acc = s;
              }
            }
          }
        }
        if (wsum_exact) {
          const double pk = 1.0 / acc;
          if (!USE_WEIGHT) {
            g_kmax_out = static_cast<float>(label == kmax ? pk - 1.0f : pk);
            h_kmax_out = static_cast<float>(factor * pk * (1.0f - pk));
          } else {
            const double weight_d = static_cast<double>(weight_raw);
            g_kmax_out = static_cast<float>(label == kmax ? (pk - 1.0f) * weight_d : pk * weight_d);
            h_kmax_out = static_cast<float>((factor * pk * (1.0f - pk)) * weight_d);
          }
          kmax_ok = true;
        }
      }
      if (!kmax_ok) {
        ok = false;
      }

      if (ok) {
#pragma unroll
        for (int k = 0; k < MAX_CLASS; ++k) {
          if (k < num_class) {
            float g_out = g_kmax_out;
            float h_out = h_kmax_out;
            if (k != kmax) {
              const LeanDF ek = p[k].df;
              if (ek.hi == 0.0f) {
                g_out = (k == label) ? -1.0f : 0.0f;
                h_out = 0.0f;
              } else {
                const LeanDF pk = LeanDFMul(ek, inv_wsum);
                const LeanDF fp = LeanDFMul(ek, f_inv);
                // k != kmax implies pk <= 0.5 < 1.0, so 1.0 >= |pk.hi| holds strictly for QuickTwoSum.
                const LeanDF omp_s = LeanQuickTwoSum(1.0f, -pk.hi);
                const LeanDF omp = LeanQuickTwoSum(omp_s.hi, __fsub_rn(omp_s.lo, pk.lo));
                LeanDF hv = LeanDFMul(fp, omp);
                LeanDF gv = (k == label) ? LeanDF{-omp.hi, -omp.lo} : pk;
                if (USE_WEIGHT) {
                  if (!LeanDFInSafeRange(gv.hi) || !LeanDFInSafeRange(hv.hi)) {
                    ok = false;
                  } else if constexpr (std::is_same<label_t, float>::value) {
                    gv = LeanDFMulF(gv, weight_f);
                    hv = LeanDFMulF(hv, weight_f);
                  } else {
                    gv = LeanDFMul(gv, weight_df);
                    hv = LeanDFMul(hv, weight_df);
                  }
                }
                if (ok && (!LeanSettledDF(gv, 0x1.0p-38f, &g_out) || !LeanSettledDF(hv, 0x1.0p-37f, &h_out))) {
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
        const double weight_d = USE_WEIGHT ? static_cast<double>(weight_raw) : 1.0;
        MulticlassSoftmaxExactFallback<USE_WEIGHT, MAX_CLASS>(
          cuda_scores, label, weight_d, factor, num_class, num_data, data_index,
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
  if constexpr (kLeanScoreIsFloat) {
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
