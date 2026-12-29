/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <vector>

#include "cuda_label_mask.hpp"
#include "cuda_multiclass_objective.hpp"
#include "cuda_multiclass_objective_common.cuh"

namespace Falcata {

// Softmax over a row's num_class values in 2 global scratch passes over cuda_softmax_buffer (1 write + 1 read) plus 2
// reads of cuda_scores, down from 7 scratch accesses + 1 score read: pass 1 reads cuda_scores directly for wmax, pass
// 2 reads cuda_scores and writes exp(s - wmax) once to scratch while accumulating wsum in class order, and pass 3
// reads scratch once to divide by wsum and write grad/hess with label and weight hoisted outside the class loop.
// Class-major layout keeps consecutive rows coalesced across a warp, and double math in class order preserves
// bit-identity with the CPU objective and the register kernel.
template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_MulticlassSoftmax(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const double factor, const int num_class, const data_size_t num_data,
  double* cuda_softmax_buffer, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    const size_t stride = static_cast<size_t>(num_data);
    double* softmax_result = cuda_softmax_buffer + data_index;
    double wmax = cuda_scores[data_index];
    for (int k = 1; k < num_class; ++k) {
      wmax = max(cuda_scores[stride * k + data_index], wmax);
    }
    double wsum = 0.0f;
    for (int k = 0; k < num_class; ++k) {
      const double e = exp(cuda_scores[stride * k + data_index] - wmax);
      softmax_result[k * stride] = e;
      wsum += e;
    }
    const int label = static_cast<int>(cuda_labels[data_index]);
    const double weight = USE_WEIGHT ? static_cast<double>(cuda_weights[data_index]) : 1.0;
    for (int k = 0; k < num_class; ++k) {
      const double p = softmax_result[k * stride] / static_cast<double>(wsum);
      const size_t idx = stride * k + data_index;
      if (!USE_WEIGHT) {
        cuda_out_gradients[idx] = static_cast<score_t>(label == k ? p - 1.0f : p);
        cuda_out_hessians[idx] = static_cast<score_t>(factor * p * (1.0f - p));
      } else {
        cuda_out_gradients[idx] = static_cast<score_t>(label == k ? (p - 1.0f) * weight : p * weight);
        cuda_out_hessians[idx] = static_cast<score_t>((factor * p * (1.0f - p)) * weight);
      }
    }
  }
}

template <bool USE_WEIGHT>
__device__ __noinline__ void MulticlassSoftmaxWideExactFallback(
  const double* cuda_scores, const int label, const double weight,
  const double factor, const int num_class, const data_size_t num_data,
  const data_size_t data_index, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const size_t stride = static_cast<size_t>(num_data);
  double wmax = cuda_scores[data_index];
  for (int k = 1; k < num_class; ++k) {
    wmax = max(cuda_scores[stride * k + data_index], wmax);
  }
  double wsum = 0.0;
  for (int k = 0; k < num_class; ++k) {
    wsum += exp(cuda_scores[stride * k + data_index] - wmax);
  }
  for (int k = 0; k < num_class; ++k) {
    const size_t idx = stride * k + data_index;
    const double pk = exp(cuda_scores[idx] - wmax) / wsum;
    if (!USE_WEIGHT) {
      cuda_out_gradients[idx] = static_cast<score_t>(label == k ? pk - 1.0f : pk);
      cuda_out_hessians[idx] = static_cast<score_t>(factor * pk * (1.0f - pk));
    } else {
      cuda_out_gradients[idx] = static_cast<score_t>(label == k ? (pk - 1.0f) * weight : pk * weight);
      cuda_out_hessians[idx] = static_cast<score_t>((factor * pk * (1.0f - pk)) * weight);
    }
  }
}

// Zero-scratch reduced-FP64 multiclass softmax for num_class <= kMaxSoftmaxWideLeanClasses when
// score_t is float (serving 33..256 when softmax_registers is on, or <= 256 when off). Uses
// SoftmaxLeanExpNeg (3 FP64 ops/exp) + reciprocal Newton step + Dekker FastTwoSum case (3) +
// settled-float certification, recomputing exp in pass 3 to eliminate the O(num_data * num_class)
// double scratch buffer and its global R/W traffic. Error bound for N classes: exp error <= 1024 ulps, sum/reciprocal error <= (1024 + 2N)
// ulps -> p/g error <= ~2048 + 2N ulps (margin 4096 + 4N) and h error <= ~3822 + 4N ulps (margin
// 6144 + 4N). Capped at 256 classes so O(N^2) per-row fallback probability stays small; any
// uncertified row falls back to MulticlassSoftmaxWideExactFallback, keeping outputs bit-identical.
constexpr int kMaxSoftmaxWideLeanClasses = 256;

template <bool USE_WEIGHT, bool FUSE_MINMAX = false>
__global__ void __launch_bounds__(kSoftmaxLeanBlockSize) GetGradientsKernel_MulticlassSoftmaxWideLean(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const double factor, const int num_class, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_block_minmax = nullptr, const int num_blocks = 0) {
  PdlLaunchDependents();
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

  const float base_g_margin = 4096.0f + 4.0f * static_cast<float>(num_class);
  const float base_h_margin = 6144.0f + 4.0f * static_cast<float>(num_class);
  const double min_d = USE_WEIGHT ? -650.0 : -700.0;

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

    bool ok = (num_class >= 2) && LeanWideNormal(factor) &&
              (base_h_margin < static_cast<float>(1 << 26));
    if (USE_WEIGHT) {
      ok = ok && LeanWideNormal(weight) && (weight > 0.0);
    }

    double wmax = cuda_scores[data_index];
    int kmax = 0;
    for (int k = 1; k < num_class; ++k) {
      const double s = cuda_scores[stride * k + data_index];
      if (s > wmax) {
        wmax = s;
        kmax = k;
      }
    }
    const unsigned long long wmax_exp =  // NOLINT(runtime/int)
      static_cast<unsigned long long>(__double_as_longlong(wmax)) & 0x7ff0000000000000ull;  // NOLINT(runtime/int)
    if (wmax_exp == 0x7ff0000000000000ull) {
      ok = false;
    }

    double s_other = 0.0;
    double e_label = 0.0;
    if (ok) {
      for (int k = 0; k < num_class; ++k) {
        if (k == kmax) {
          continue;
        }
        const double d = cuda_scores[stride * k + data_index] - wmax;
        double ek = 0.0;
        if (!(d <= 0.0)) {
          ok = false;
          break;
        } else if (d >= min_d) {
          ek = SoftmaxLeanExpNeg(d);
          s_other += ek;
        } else if (USE_WEIGHT) {
          ok = false;
          break;
        }
        if (k == label) {
          e_label = ek;
        }
      }
    }

    if (ok) {
      const double wsum = 1.0 + s_other;
      const double inv0 = LeanFloatToDouble(__frcp_rn(LeanRoundToFloat(wsum)));
      const double inv_wsum = fma(fma(-wsum, inv0, 1.0), inv0, inv0);
      const double f_inv = factor * inv_wsum;

      float g_kmax_out = 0.0f;
      float h_kmax_out = 0.0f;
      bool kmax_ok = true;
      if (s_other < 0x1.0p-55) {
        g_kmax_out = (label == kmax) ? 0.0f : (USE_WEIGHT ? static_cast<float>(weight) : 1.0f);
        h_kmax_out = 0.0f;
      } else {
        const double qmax = s_other * inv_wsum;
        const float qmax_f = LeanRoundToFloat(qmax);
        if (!(qmax_f > 0.0f)) {
          kmax_ok = false;
        } else {
          const float qmax_cancel_margin = 1.25f * static_cast<float>(num_class) / qmax_f;
          const double g_val = (label == kmax) ? -qmax : inv_wsum;
          const double h_val = f_inv * qmax;
          const double gw = USE_WEIGHT ? (g_val * weight) : g_val;
          const double hw = USE_WEIGHT ? (h_val * weight) : h_val;
          const float g_margin = (label == kmax) ? (base_g_margin + qmax_cancel_margin) : base_g_margin;
          const float h_margin = base_h_margin + qmax_cancel_margin;
          if (!LeanSettledFloat(gw, g_margin, &g_kmax_out) ||
              !LeanSettledNonNegFloat(hw, h_margin, &h_kmax_out)) {
            kmax_ok = false;
          }
        }
      }
      // Dekker FastTwoSum case (3): for confident rows (S_other in [2^-55, ~1e-5]) where kmax's
      // cancellation margin fails, certify exact class-order wsum_ord == wsum_orig so only ONE
      // FP64 division runs (zero libm exp() calls).
      if (!kmax_ok && s_other < 0.25) {
        bool wsum_exact = true;
        double acc = 0.0;
        bool seen_kmax = false;
        for (int k = 0; k < num_class; ++k) {
          if (k == kmax) {
            const double s = __dadd_rn(1.0, acc);
            const double rem = __dsub_rn(acc, __dsub_rn(s, 1.0));
            const double err = acc * 0x1.0p-41 + 0x1.0p-90;
            if (!(fabs(rem) + err < 0x1.0p-53)) {
              wsum_exact = false;
              break;
            }
            acc = s;
            seen_kmax = true;
          } else {
            const double d = cuda_scores[stride * k + data_index] - wmax;
            const double ek = (d >= min_d) ? SoftmaxLeanExpNeg(d) : 0.0;
            if (!seen_kmax) {
              acc = __dadd_rn(acc, ek);
            } else {
              const double s = __dadd_rn(acc, ek);
              const double rem = __dsub_rn(ek, __dsub_rn(s, acc));
              const double err = ek * 0x1.0p-42 + 0x1.0p-90;
              if (!(fabs(rem) + err < 0x1.0p-53)) {
                wsum_exact = false;
                break;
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

      float g_label_out = 0.0f;
      if (ok && label != kmax && label >= 0 && label < num_class) {
        const double g_val = fma(e_label, inv_wsum, -1.0);
        const double gw = USE_WEIGHT ? (g_val * weight) : g_val;
        if (!LeanSettledFloat(gw, base_g_margin, &g_label_out)) {
          ok = false;
        }
      }

      if (ok) {
        for (int k = 0; k < num_class; ++k) {
          const size_t idx = stride * k + data_index;
          float g_out = g_kmax_out;
          float h_out = h_kmax_out;
          if (k != kmax) {
            const double d = cuda_scores[idx] - wmax;
            const double ek = (d >= min_d) ? SoftmaxLeanExpNeg(d) : 0.0;
            const double pk = ek * inv_wsum;
            const double fp = ek * f_inv;
            const double h_val = fma(-pk, fp, fp);
            const double hw = USE_WEIGHT ? (h_val * weight) : h_val;
            if (!LeanSettledNonNegFloat(hw, base_h_margin, &h_out)) {
              ok = false;
              break;
            }
            if (k == label) {
              g_out = g_label_out;
            } else {
              const double gw = USE_WEIGHT ? (pk * weight) : pk;
              if (!LeanSettledNonNegFloat(gw, base_g_margin, &g_out)) {
                ok = false;
                break;
              }
            }
          }
          cuda_out_gradients[idx] = static_cast<score_t>(g_out);
          cuda_out_hessians[idx] = static_cast<score_t>(h_out);
        }
      }
    }

    if (!ok) {
      if constexpr (!FUSE_MINMAX) {
        MulticlassSoftmaxWideExactFallback<USE_WEIGHT>(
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
          MulticlassSoftmaxWideExactFallback<USE_WEIGHT>(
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

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_MulticlassClassShare(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const int num_class, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  PdlLaunchDependents();
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    const size_t stride = static_cast<size_t>(num_data);
    const int label = static_cast<int>(cuda_labels[data_index]);
    const double weight = USE_WEIGHT ? static_cast<double>(cuda_weights[data_index]) : 1.0;
    for (int k = 0; k < num_class; ++k) {
      const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(data_index);
      const double s = cuda_scores[idx];
      const double diff = (label == k) ? (s - 1.0) : s;
      if constexpr (USE_WEIGHT) {
        cuda_out_gradients[idx] = static_cast<score_t>(diff * weight);
        cuda_out_hessians[idx] = static_cast<score_t>(weight);
      } else {
        (void)weight;
        cuda_out_gradients[idx] = static_cast<score_t>(diff);
        cuda_out_hessians[idx] = static_cast<score_t>(1.0f);
      }
    }
  }
}

void CUDAMulticlassSoftmax::LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0 || num_class_ <= 0) {
    return;
  }
  if (class_share_) {
    const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
    if (cuda_weights_ == nullptr) {
      GetGradientsKernel_MulticlassClassShare<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
        scores, cuda_labels_, cuda_weights_, num_class_, num_data_, gradients, hessians);
    } else {
      GetGradientsKernel_MulticlassClassShare<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
        scores, cuda_labels_, cuda_weights_, num_class_, num_data_, gradients, hessians);
    }
    return;
  }
  const FalcataPlan& plan = FalcataPlan::Get();
  if (plan.softmax_registers) {
    // class capacities 8 / 16 (1024 threads) and 32 (256 threads, zero spills) for the non-lean registers kernel; the
    // lean kernel uses 256-thread blocks (and 256 threads * 4 rows/thread = 1024-row chunks when fusing min/max) and
    // stays spill-free across 8 / 16 / 32; wider counts up to kMaxSoftmaxWideLeanClasses use the zero-scratch wide
    // lean kernel when softmax_fp64_lean is on, and larger counts take the 2-pass scratch kernel.
    const bool lean = kLeanScoreIsFloat && plan.softmax_fp64_lean;
    const bool fuse_minmax = plan.grad_minmax_fuse && plan.quant_training && num_class_ <= 32;
    score_t* mm = nullptr;
    if (fuse_minmax) {
      const int minmax_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
      mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, minmax_blocks, num_class_);
    }
    const bool use_weight = (cuda_weights_ != nullptr);
    bool launched = false;
    if constexpr (kLeanScoreIsFloat) {
      if (lean) {
        launched = use_weight
            ? cuda_multiclass_detail::LaunchMulticlassSoftmaxRegistersLeanByWeight<true>(
                  fuse_minmax, scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
                  gradients, hessians, mm)
            : cuda_multiclass_detail::LaunchMulticlassSoftmaxRegistersLeanByWeight<false>(
                  fuse_minmax, scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
                  gradients, hessians, mm);
      } else {
        launched = cuda_multiclass_detail::LaunchMulticlassSoftmaxRegistersNonLean(
            use_weight, fuse_minmax, scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
            gradients, hessians, mm);
      }
    } else {
      launched = cuda_multiclass_detail::LaunchMulticlassSoftmaxRegistersNonLean(
          use_weight, fuse_minmax, scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
          gradients, hessians, mm);
    }
    if (launched) {
      return;
    }
  }
  if constexpr (kLeanScoreIsFloat) {
    if (plan.softmax_fp64_lean && num_class_ <= kMaxSoftmaxWideLeanClasses) {
      const bool fuse_minmax = plan.grad_minmax_fuse && plan.quant_training;
      if (fuse_minmax) {
        const int minmax_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
        score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, minmax_blocks, num_class_);
        if (cuda_weights_ == nullptr) {
          GetGradientsKernel_MulticlassSoftmaxWideLean<false, true>
            <<<minmax_blocks, kSoftmaxLeanBlockSize>>>(
              scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_, gradients, hessians,
              mm, minmax_blocks);
        } else {
          GetGradientsKernel_MulticlassSoftmaxWideLean<true, true>
            <<<minmax_blocks, kSoftmaxLeanBlockSize>>>(
              scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_, gradients, hessians,
              mm, minmax_blocks);
        }
        return;
      }
      const int lean_blocks = CUDABlockCount(num_data_, kSoftmaxLeanBlockSize);
      if (cuda_weights_ == nullptr) {
        GetGradientsKernel_MulticlassSoftmaxWideLean<false, false><<<lean_blocks, kSoftmaxLeanBlockSize>>>(
          scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_, gradients, hessians);
      } else {
        GetGradientsKernel_MulticlassSoftmaxWideLean<true, false><<<lean_blocks, kSoftmaxLeanBlockSize>>>(
          scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_, gradients, hessians);
      }
      return;
    }
  }
  double* softmax_buffer = EnsureSoftmaxBuffer(num_data_);
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_MulticlassSoftmax<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
      scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
      softmax_buffer, gradients, hessians);
  } else {
    GetGradientsKernel_MulticlassSoftmax<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
      scores, cuda_labels_, cuda_weights_, factor_, num_class_, num_data_,
      softmax_buffer, gradients, hessians);
  }
}

// Single-pass register softmax for ConvertOutputCUDA (num_class <= 32): loads each row's class scores into registers
// once, runs the exact FP64 class-order max / exp / sum / divide (bit-identical to ConvertOutputCUDAKernel_MulticlassSoftmax),
// eliminates the global cuda_softmax_buffer_ allocation and 2 extra global passes, and stays aliasing-safe when input == output.
template <int MAX_CLASS>
__global__ void __launch_bounds__(SoftmaxRegistersBlockSize<MAX_CLASS, false>())
ConvertOutputCUDAKernel_MulticlassSoftmaxRegisters(
  const int num_class, const data_size_t num_data, const double* input, double* output) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index >= num_data) {
    return;
  }
  const size_t stride = static_cast<size_t>(num_data);
  double p[MAX_CLASS];
#pragma unroll
  for (int k = 0; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      p[k] = input[stride * k + data_index];
    }
  }
  double wmax = p[0];
#pragma unroll
  for (int k = 1; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      wmax = max(p[k], wmax);
    }
  }
  double wsum = 0.0;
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
      output[stride * k + data_index] = p[k] / wsum;
    }
  }
}

template <int MAX_CLASS>
static bool LaunchConvertOutputMulticlassSoftmaxRegisters(
  const int num_class, const data_size_t num_data, const double* input, double* output) {
  if (num_class > MAX_CLASS) {
    return false;
  }
  constexpr int kBlockSize = SoftmaxRegistersBlockSize<MAX_CLASS, false>();
  const int num_blocks = CUDABlockCount(num_data, kBlockSize);
  ConvertOutputCUDAKernel_MulticlassSoftmaxRegisters<MAX_CLASS><<<num_blocks, kBlockSize>>>(
    num_class, num_data, input, output);
  return true;
}

__global__ void ConvertOutputCUDAKernel_MulticlassSoftmax(
  const int num_class, const data_size_t num_data, const double* input, double* cuda_softmax_buffer, double* output) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    // 2-pass class-major scratch (aliasing-safe even if input == output)
    const size_t stride = static_cast<size_t>(num_data);
    double* softmax_ptr = cuda_softmax_buffer + data_index;
    double wmax = input[data_index];
    for (int class_index = 1; class_index < num_class; ++class_index) {
      wmax = max(input[stride * class_index + data_index], wmax);
    }
    double wsum = 0.0f;
    for (int class_index = 0; class_index < num_class; ++class_index) {
      const double e = exp(input[stride * class_index + data_index] - wmax);
      softmax_ptr[class_index * stride] = e;
      wsum += e;
    }
    for (int class_index = 0; class_index < num_class; ++class_index) {
      output[stride * class_index + data_index] = softmax_ptr[class_index * stride] / static_cast<double>(wsum);
    }
  }
}

__global__ void ConvertOutputCUDAKernel_MulticlassNormalize(
  const int num_class, const data_size_t num_data, const double* input, double* output) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    const size_t stride = static_cast<size_t>(num_data);
    double sum = 0.0;
    double max_val = 0.0;
    bool has_nan = false;
    for (int k = 0; k < num_class; ++k) {
      const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(data_index);
      const double v = input[idx];
      if (isnan(v)) {
        has_nan = true;
      } else {
        const double c = v > 0.0 ? v : 0.0;
        output[idx] = c;
        if (c > max_val) {
          max_val = c;
        }
        sum += c;
      }
    }
    if (has_nan) {
      const double nan_val = static_cast<double>(NAN);
      for (int k = 0; k < num_class; ++k) {
        output[stride * static_cast<size_t>(k) + static_cast<size_t>(data_index)] = nan_val;
      }
    } else if (isinf(sum) && isfinite(max_val) && max_val > 0.0) {
      double scaled_sum = 0.0;
      for (int k = 0; k < num_class; ++k) {
        const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(data_index);
        output[idx] /= max_val;
        scaled_sum += output[idx];
      }
      for (int k = 0; k < num_class; ++k) {
        const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(data_index);
        output[idx] /= scaled_sum;
      }
    } else if (sum > 0.0) {
      for (int k = 0; k < num_class; ++k) {
        const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(data_index);
        output[idx] /= sum;
      }
    } else {
      const double uniform = 1.0 / static_cast<double>(num_class);
      for (int k = 0; k < num_class; ++k) {
        output[stride * static_cast<size_t>(k) + static_cast<size_t>(data_index)] = uniform;
      }
    }
  }
}

const double* CUDAMulticlassSoftmax::LaunchConvertOutputCUDAKernel(
  const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0 || num_class_ <= 0) {
    return output;
  }
  if (class_share_) {
    const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
    ConvertOutputCUDAKernel_MulticlassNormalize<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
      num_class_, num_data, input, output);
    return output;
  }
  if (FalcataPlan::Get().softmax_registers) {
    if (LaunchConvertOutputMulticlassSoftmaxRegisters<8>(num_class_, num_data, input, output) ||
        LaunchConvertOutputMulticlassSoftmaxRegisters<16>(num_class_, num_data, input, output) ||
        LaunchConvertOutputMulticlassSoftmaxRegisters<32>(num_class_, num_data, input, output)) {
      return output;
    }
  }
  double* softmax_buffer = EnsureSoftmaxBuffer(num_data);
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS);
  ConvertOutputCUDAKernel_MulticlassSoftmax<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_MULTICLASS>>>(
    num_class_, num_data, input, softmax_buffer, output);
  return output;
}

template <bool USE_WEIGHTS>
__global__ void GetGradientsKernel_MultiLabelBinaryLogloss(
    const double* scores,
    const label_t* labels,
    const label_t* weights,
    const data_size_t num_data,
    const int num_target,
    const double sigmoid,
    score_t* out_gradients,
    score_t* out_hessians) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  const double sig2 = sigmoid * sigmoid;
  const double w = USE_WEIGHTS ? static_cast<double>(weights[row]) : 1.0;
  const size_t stride = static_cast<size_t>(num_data);
  for (int t = static_cast<int>(blockIdx.y); t < num_target; t += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(t) * stride + static_cast<size_t>(row);
    const double x = sigmoid * scores[idx];
    const double abs_x = fabs(x);
    const double em = exp(-abs_x);
    const double denom = 1.0 + em;
    const double p = (x >= 0.0) ? (1.0 / denom) : (em / denom);
    const double cur = em / (denom * denom);
    const double g = sigmoid * (p - static_cast<double>(labels[idx]));
    const double h = fmax(static_cast<double>(kEpsilon), sig2 * cur);
    out_gradients[idx] = static_cast<score_t>(USE_WEIGHTS ? (g * w) : g);
    out_hessians[idx] = static_cast<score_t>(USE_WEIGHTS ? (h * w) : h);
  }
}

__global__ void ConvertOutputKernel_MultiLabelSigmoid(
    const double* input,
    const data_size_t num_data,
    const int num_target,
    const double sigmoid,
    double* output) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  const size_t stride = static_cast<size_t>(num_data);
  for (int t = static_cast<int>(blockIdx.y); t < num_target; t += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(t) * stride + static_cast<size_t>(row);
    const double x = sigmoid * input[idx];
    if (x >= 0.0) {
      output[idx] = 1.0 / (1.0 + exp(-x));
    } else {
      const double ex = exp(x);
      output[idx] = ex / (1.0 + ex);
    }
  }
}

void CUDAMultiLabelBinaryLogloss::LaunchGetGradientsKernel(
    const double* scores, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0 || num_target_ <= 0) {
    return;
  }
  constexpr int kBlockSize = 256;
  const int grid_x = CUDABlockCount(num_data_, kBlockSize);
  // one launch over all targets, or one per run of targets that still train (SetActiveTargets)
  active_targets_.ForEachRun(num_target_, [&](const int first, const int num_target) {
    const size_t offset = static_cast<size_t>(first) * static_cast<size_t>(num_data_);
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(std::min(num_target, 65535)));
    if (cuda_weights_ != nullptr) {
      GetGradientsKernel_MultiLabelBinaryLogloss<true><<<grid, kBlockSize>>>(
          scores + offset, cuda_labels_ + offset, cuda_weights_, num_data_, num_target, sigmoid_,
          gradients + offset, hessians + offset);
    } else {
      GetGradientsKernel_MultiLabelBinaryLogloss<false><<<grid, kBlockSize>>>(
          scores + offset, cuda_labels_ + offset, nullptr, num_data_, num_target, sigmoid_,
          gradients + offset, hessians + offset);
    }
  });
  LaunchZeroMissingLabelGradients(cuda_label_missing_, 0,
                                  static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_),
                                  gradients, hessians, nullptr);
}

void CUDAMultiLabelBinaryLogloss::ZeroMissingLabelNoise(score_t* gradients) const {
  LaunchZeroMissingLabelGradients(cuda_label_missing_, 0,
                                  static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_),
                                  gradients, gradients, nullptr);
}

template <bool USE_WEIGHTS>
__global__ void GetSingleTargetGradientsKernel_MultiLabelBinaryLogloss(
    const double* target_scores,
    const label_t* target_labels,
    const label_t* weights,
    const data_size_t num_data,
    const double sigmoid,
    score_t* out_gradients,
    score_t* out_hessians) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  const double sig2 = sigmoid * sigmoid;
  const double w = USE_WEIGHTS ? static_cast<double>(weights[row]) : 1.0;
  const double x = sigmoid * target_scores[row];
  const double abs_x = fabs(x);
  const double em = exp(-abs_x);
  const double denom = 1.0 + em;
  const double p = (x >= 0.0) ? (1.0 / denom) : (em / denom);
  const double cur = em / (denom * denom);
  const double g = sigmoid * (p - static_cast<double>(target_labels[row]));
  const double h = fmax(static_cast<double>(kEpsilon), sig2 * cur);
  out_gradients[row] = static_cast<score_t>(USE_WEIGHTS ? (g * w) : g);
  out_hessians[row] = static_cast<score_t>(USE_WEIGHTS ? (h * w) : h);
}

void CUDAMultiLabelBinaryLogloss::LaunchSingleTargetCUDAGradient(
    const int target_id, const double* target_score,
    score_t* target_grad, score_t* target_hess,
    const bool /*write_hess*/, void* cuda_stream) const {
  if (num_data_ <= 0 || target_id < 0 || target_id >= num_target_) {
    return;
  }
  constexpr int kBlockSize = 256;
  const int num_blocks = CUDABlockCount(num_data_, kBlockSize);
  const label_t* target_labels = cuda_labels_ + static_cast<size_t>(target_id) * static_cast<size_t>(num_data_);
  cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  if (cuda_weights_ != nullptr) {
    GetSingleTargetGradientsKernel_MultiLabelBinaryLogloss<true><<<num_blocks, kBlockSize, 0, stream>>>(
        target_score, target_labels, cuda_weights_, num_data_, sigmoid_, target_grad, target_hess);
  } else {
    GetSingleTargetGradientsKernel_MultiLabelBinaryLogloss<false><<<num_blocks, kBlockSize, 0, stream>>>(
        target_score, target_labels, nullptr, num_data_, sigmoid_, target_grad, target_hess);
  }
  LaunchZeroMissingLabelGradients(cuda_label_missing_,
                                  static_cast<size_t>(target_id) * static_cast<size_t>(num_data_),
                                  static_cast<size_t>(num_data_), target_grad, target_hess, stream);
}

const double* CUDAMultiLabelBinaryLogloss::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0 || num_target_ <= 0) {
    return output;
  }
  constexpr int kBlockSize = 256;
  const int grid_x = CUDABlockCount(num_data, kBlockSize);
  const int grid_y = std::min(num_target_, 65535);
  const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
  ConvertOutputKernel_MultiLabelSigmoid<<<grid, kBlockSize>>>(input, num_data, num_target_, sigmoid_, output);
  return output;
}

static_assert(sizeof(unsigned long long) == sizeof(uint64_t),  // NOLINT(runtime/int)
              "NCCL uint64 class-hist reduction requires 64-bit unsigned long long");

__global__ void CountActiveClassHistSharedKernel_OVA(
    const label_t* __restrict__ cuda_labels,
    const uint8_t* __restrict__ cuda_row_mult,
    const data_size_t num_data,
    const int num_class,
    unsigned long long* __restrict__ out_counts) {  // NOLINT(runtime/int)
  constexpr int kMaxSharedClasses = 256;
  __shared__ unsigned long long s_counts[kMaxSharedClasses + 1];  // NOLINT(runtime/int)
  const int slots = num_class + 1;
  for (int c = static_cast<int>(threadIdx.x); c < slots; c += static_cast<int>(blockDim.x)) {
    s_counts[c] = 0ULL;
  }
  __syncthreads();
  const int64_t n64 = static_cast<int64_t>(num_data);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  if (cuda_row_mult == nullptr) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                       static_cast<int64_t>(threadIdx.x);
         idx < n64;
         idx += stride) {
      const int c = static_cast<int>(cuda_labels[static_cast<data_size_t>(idx)]);
      if (c >= 0 && c < num_class) {
        atomicAdd(&s_counts[c], 1ULL);
      }
      atomicAdd(&s_counts[num_class], 1ULL);
    }
  } else {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                       static_cast<int64_t>(threadIdx.x);
         idx < n64;
         idx += stride) {
      const data_size_t i = static_cast<data_size_t>(idx);
      if (cuda_row_mult[i] == 0u) {
        continue;
      }
      const int c = static_cast<int>(cuda_labels[i]);
      if (c >= 0 && c < num_class) {
        atomicAdd(&s_counts[c], 1ULL);
      }
      atomicAdd(&s_counts[num_class], 1ULL);
    }
  }
  __syncthreads();
  for (int c = static_cast<int>(threadIdx.x); c < slots; c += static_cast<int>(blockDim.x)) {
    const unsigned long long v = s_counts[c];  // NOLINT(runtime/int)
    if (v != 0ULL) {
      atomicAdd(out_counts + c, v);
    }
  }
}

__global__ void CountActiveClassHistGlobalKernel_OVA(
    const label_t* __restrict__ cuda_labels,
    const uint8_t* __restrict__ cuda_row_mult,
    const data_size_t num_data,
    const int num_class,
    unsigned long long* __restrict__ out_counts) {  // NOLINT(runtime/int)
  constexpr int kBlock = 256;
  __shared__ unsigned long long s_tot[kBlock / 32];  // NOLINT(runtime/int)
  unsigned long long loc_tot = 0ULL;  // NOLINT(runtime/int)
  const int64_t n64 = static_cast<int64_t>(num_data);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < n64;
       idx += stride) {
    const data_size_t i = static_cast<data_size_t>(idx);
    if (cuda_row_mult != nullptr && cuda_row_mult[i] == 0u) {
      continue;
    }
    const int c = static_cast<int>(cuda_labels[i]);
    if (c >= 0 && c < num_class) {
      atomicAdd(out_counts + c, 1ULL);
    }
    ++loc_tot;
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_tot += __shfl_down_sync(0xffffffffu, loc_tot, off);
  }
  if (lane == 0) {
    s_tot[warp] = loc_tot;
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int kWarps = kBlock / 32;
    unsigned long long vt = (lane < kWarps) ? s_tot[lane] : 0ULL;  // NOLINT(runtime/int)
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vt += __shfl_down_sync(0xffffffffu, vt, off);
    }
    if (lane == 0 && vt != 0ULL) {
      atomicAdd(out_counts + num_class, vt);
    }
  }
}

void CUDAMulticlassOVA::LaunchCountActiveClassHistKernel(const uint8_t* cuda_row_mult,
                                                         std::vector<int64_t>* out_counts) const {
  const size_t slots = static_cast<size_t>(num_class_) + 1u;
  out_counts->assign(slots, 0);
  if (num_class_ <= 0) {
    return;
  }
  if (cuda_active_class_counts_.Size() < slots) {
    cuda_active_class_counts_.Resize(slots);
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_active_class_counts_.RawData(), 0,
                                       slots * sizeof(unsigned long long), 0));  // NOLINT(runtime/int)
  if (num_data_ > 0 && cuda_raw_label_ != nullptr) {
    constexpr int kBlock = 256;
    constexpr int kMaxBlocks = 512;
    const int num_blocks = std::min(kMaxBlocks, CUDABlockCount(num_data_, kBlock));
    if (num_class_ <= 256) {
      CountActiveClassHistSharedKernel_OVA<<<num_blocks, kBlock>>>(
          cuda_raw_label_, cuda_row_mult, num_data_, num_class_, cuda_active_class_counts_.RawData());
    } else {
      CountActiveClassHistGlobalKernel_OVA<<<num_blocks, kBlock>>>(
          cuda_raw_label_, cuda_row_mult, num_data_, num_class_, cuda_active_class_counts_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  if (nccl_communicator_ != nullptr) {
    NCCLAllReduce<unsigned long long>(  // NOLINT(runtime/int)
        cuda_active_class_counts_.RawDataReadOnly(), cuda_active_class_counts_.RawData(),
        slots, ncclUint64, ncclSum, nccl_communicator_);
  }
  std::vector<unsigned long long> host_counts(slots, 0ULL);  // NOLINT(runtime/int)
  CopyFromCUDADeviceToHost<unsigned long long>(  // NOLINT(runtime/int)
      host_counts.data(), cuda_active_class_counts_.RawDataReadOnly(), slots, __FILE__, __LINE__);
  for (size_t i = 0; i < slots; ++i) {
    (*out_counts)[i] = static_cast<int64_t>(host_counts[i]);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
