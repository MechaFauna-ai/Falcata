/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_regression_objective.hpp"
#ifdef USE_NCCL
#include "cuda_nccl_quantile_renew.hpp"
#endif  // USE_NCCL

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../../treelearner/cuda/cuda_pdl_launch.hpp"
#include "cuda_label_mask.hpp"
#include "cuda_lean_fp64.cuh"

namespace Falcata {

static_assert(GET_GRADIENTS_BLOCK_SIZE_REGRESSION == ObjectiveFunction::CUDAPrecomputedGradMinMax::kBlockSize,
              "grad_minmax_fuse requires 1024-row blocks");

namespace {

constexpr int kChunk256Threads = 256;
constexpr int kChunk256RowsPerThread = GET_GRADIENTS_BLOCK_SIZE_REGRESSION / kChunk256Threads;  // 4
static_assert(GET_GRADIENTS_BLOCK_SIZE_REGRESSION == kChunk256Threads * kChunk256RowsPerThread,
              "Chunk256 expects 4 rows per thread over a 1024-row chunk");

// cuda_plan key grad_minmax_fuse: 8-warp (256-thread) block min/max reduction over one 1024-row chunk.
// Uses SelectMin/SelectMax so the discretizer can skip its full-dataset ReduceMinMax pass with
// bit-identical block partials for non-NaN inputs (matching L2 and binary logloss Chunk256).
template <bool REDUCE_HESS>
__device__ __forceinline__ void ReduceChunk256GradHessMinMax(
    score_t g_min, score_t g_max, score_t h_min, score_t h_max,
    const score_t const_h,
    score_t* out_grad_min, score_t* out_grad_max,
    score_t* out_hess_min, score_t* out_hess_max,
    const int chunk) {
  constexpr int kNumWarps = kChunk256Threads / WARPSIZE;  // 8
  __shared__ score_t s_gmin[kNumWarps];
  __shared__ score_t s_gmax[kNumWarps];
  __shared__ score_t s_hmin[REDUCE_HESS ? kNumWarps : 1];
  __shared__ score_t s_hmax[REDUCE_HESS ? kNumWarps : 1];
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  g_min = ShuffleReduceMinWarp<score_t>(g_min, WARPSIZE);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, WARPSIZE);
  if (REDUCE_HESS) {
    h_min = ShuffleReduceMinWarp<score_t>(h_min, WARPSIZE);
    h_max = ShuffleReduceMaxWarp<score_t>(h_max, WARPSIZE);
  }
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    if (REDUCE_HESS) {
      s_hmin[warp_id] = h_min;
      s_hmax[warp_id] = h_max;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    g_min = lane < kNumWarps ? s_gmin[lane] : s_gmin[0];
    g_max = lane < kNumWarps ? s_gmax[lane] : s_gmax[0];
    if (REDUCE_HESS) {
      h_min = lane < kNumWarps ? s_hmin[lane] : s_hmin[0];
      h_max = lane < kNumWarps ? s_hmax[lane] : s_hmax[0];
    }
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      const score_t og_min = __shfl_down_sync(0xffffffff, g_min, offset);
      const score_t og_max = __shfl_down_sync(0xffffffff, g_max, offset);
      g_min = SelectMin(g_min, og_min);
      g_max = SelectMax(g_max, og_max);
      if (REDUCE_HESS) {
        const score_t oh_min = __shfl_down_sync(0xffffffff, h_min, offset);
        const score_t oh_max = __shfl_down_sync(0xffffffff, h_max, offset);
        h_min = SelectMin(h_min, oh_min);
        h_max = SelectMax(h_max, oh_max);
      }
    }
    if (lane == 0) {
      out_grad_min[chunk] = g_min;
      out_grad_max[chunk] = g_max;
      out_hess_min[chunk] = REDUCE_HESS ? h_min : const_h;
      out_hess_max[chunk] = REDUCE_HESS ? h_max : const_h;
    }
  }
}

constexpr bool kRegressionLeanLabelIsFloat = std::is_same<label_t, float>::value;

// cuda_plan key gradient_fp64_lean for Fair regression: replaces two full FP64 divisions
// (c * diff / denom and c * c / (denom * denom)) with an FP32 IEEE reciprocal (__frcp_rn) of
// denom's round-to-nearest float + one double Newton refinement of r = c / denom (~7 FP64 ops total).
// Error bound vs the original double expressions:
//   - denom in [2^-125, 2^126) => d_f = RN(denom) has rel error <= 2^-24, inv0 = __frcp_rn(d_f) is normal
//     with rel error <= 2.001 * 2^-24 vs 1/denom; one double Newton step gives r = c/denom to < 4.1 * 2^-48
//     (< 2^-45.96) relative.
//   - c in [2^-450, 2^126) guarantees c*c, denom*denom, c*diff, r0, r are strictly normal in double (no
//     overflow/underflow/subnormal divergence vs the original expressions).
//   - g = r * diff (* weight) differs from original by < 4.3 * 2^-48 (< 138 double ULPs); margin 512 ULPs.
//   - h = r * r (* weight) differs from original by < 8.5 * 2^-48 (< 272 double ULPs); margin 1024 ULPs.
//   - LeanSettledFloat certifies that every double within the margin rounds to the exact same float,
//     otherwise returning false so the caller runs the original FP64 division expression.
template <bool USE_WEIGHT>
__device__ __forceinline__ bool FairLean(const double score, const label_t label, const double c,
                                         const score_t weight_raw,
                                         float* out_gradient, float* out_hessian) {
  const unsigned long long c_bits = static_cast<unsigned long long>(__double_as_longlong(c));  // NOLINT(runtime/int)
  const int c_biased = static_cast<int>((c_bits >> 52) & 0x7ffu);
  if ((c_bits >> 63) != 0 || c_biased < 1023 - 450 || c_biased > 1023 + 125) {
    return false;
  }
  double label_d;
  if (kRegressionLeanLabelIsFloat) {
    if (!LeanFloatToDoubleChecked(static_cast<float>(label), &label_d)) {
      return false;
    }
  } else {
    label_d = static_cast<double>(label);
  }
  const double diff = score - label_d;
  const double abs_diff = fabs(diff);
  const double denom = abs_diff + c;
  const unsigned long long d_bits = static_cast<unsigned long long>(__double_as_longlong(denom));  // NOLINT(runtime/int)
  const int d_biased = static_cast<int>((d_bits >> 52) & 0x7ffu);
  if ((d_bits >> 63) != 0 || d_biased < 1023 - 125 || d_biased > 1023 + 125) {
    return false;
  }
  const float d_f = LeanRoundToFloat(denom);
  const double inv0 = LeanFloatToDouble(__frcp_rn(d_f));
  const double r0 = c * inv0;
  const double r = fma(fma(-denom, r0, c), inv0, r0);
  double g = r * diff;
  double h = r * r;
  if (USE_WEIGHT) {
    double weight_d;
    if (!LeanFloatToDoubleChecked(static_cast<float>(weight_raw), &weight_d) ||
        !LeanWideNormal(g) || !LeanWideNormal(h) ||
        !LeanWideNormal(weight_d)) {
      return false;
    }
    g = g * weight_d;
    h = h * weight_d;
  }
  float g_out, h_out;
  if (!LeanSettledFloat(g, 512.0f, &g_out) ||
      !LeanSettledFloat(h, 1024.0f, &h_out)) {
    return false;
  }
  *out_gradient = g_out;
  *out_hessian = h_out;
  return true;
}

}  // namespace

template <typename HOST_OBJECTIVE>
void CUDARegressionObjectiveInterface<HOST_OBJECTIVE>::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<HOST_OBJECTIVE>::Init(metadata, num_data);
  const data_size_t num_get_gradients_blocks = CUDABlockCount(this->num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  cuda_block_buffer_.Resize(static_cast<size_t>(num_get_gradients_blocks));
  cuda_init_exact_sums_.Resize(2);
  cuda_init_exact_out_.Resize(2);
  if (this->sqrt_) {
    cuda_trans_label_.Resize(this->trans_label_.size());
    CopyFromHostToCUDADevice<label_t>(cuda_trans_label_.RawData(), this->trans_label_.data(), this->trans_label_.size(), __FILE__, __LINE__);
    this->cuda_labels_ = cuda_trans_label_.RawData();
  }
}

template void CUDARegressionObjectiveInterface<RegressionL2loss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionL1loss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionHuberLoss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionFairLoss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionPoissonLoss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionQuantileloss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionMAPELOSS>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionGammaLoss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionTweedieLoss>::Init(const Metadata& metadata, data_size_t num_data);
template void CUDARegressionObjectiveInterface<RegressionNegBinLoss>::Init(const Metadata& metadata, data_size_t num_data);

template <bool USE_WEIGHT>
__global__ void CalcInitScoreExactKernel_Regression(
    const label_t* __restrict__ cuda_labels,
    const label_t* __restrict__ cuda_weights,
    const data_size_t num_data,
    ExactDoubleAccum* __restrict__ exact_sums) {
  constexpr int kBlock = 256;
  static_assert(kBlock >= kExactDoubleDigits, "Block size must cover ExactDoubleAccum limbs.");
  __shared__ ExactDoubleAccum s_l;
  __shared__ ExactDoubleAccum s_w;
  if (threadIdx.x < static_cast<unsigned int>(kExactDoubleDigits)) {
    s_l.digits[threadIdx.x] = 0LL;
    if (USE_WEIGHT) {
      s_w.digits[threadIdx.x] = 0LL;
    }
  }
  if (threadIdx.x == 0u) {
    s_l.flags = 0u;
    s_l.pad = 0u;
    if (USE_WEIGHT) {
      s_w.flags = 0u;
      s_w.pad = 0u;
    }
  }
  __syncthreads();

  const int64_t n64 = static_cast<int64_t>(num_data);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < n64;
       idx += stride) {
    const data_size_t i = static_cast<data_size_t>(idx);
    if (USE_WEIGHT) {
      const double w = static_cast<double>(cuda_weights[i]);
      const double lw = static_cast<double>(cuda_labels[i]) * w;
      if (lw != 0.0) {
        ExactDoubleAtomicAdd(&s_l, lw);
      }
      if (w != 0.0) {
        ExactDoubleAtomicAdd(&s_w, w);
      }
    } else {
      const double l = static_cast<double>(cuda_labels[i]);
      if (l != 0.0) {
        ExactDoubleAtomicAdd(&s_l, l);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < static_cast<unsigned int>(kExactDoubleDigits)) {
    const unsigned long long dl = static_cast<unsigned long long>(s_l.digits[threadIdx.x]);  // NOLINT(runtime/int)
    if (dl != 0ULL) {
      atomicAdd(reinterpret_cast<unsigned long long*>(exact_sums[0].digits + threadIdx.x), dl);  // NOLINT(runtime/int)
    }
    if (USE_WEIGHT) {
      const unsigned long long dw = static_cast<unsigned long long>(s_w.digits[threadIdx.x]);  // NOLINT(runtime/int)
      if (dw != 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long*>(exact_sums[1].digits + threadIdx.x), dw);  // NOLINT(runtime/int)
      }
    }
  }
  if (threadIdx.x == 0u) {
    if (s_l.flags != 0u) atomicOr(&exact_sums[0].flags, s_l.flags);
    if (USE_WEIGHT && s_w.flags != 0u) atomicOr(&exact_sums[1].flags, s_w.flags);
  }
}

__global__ void FinalizeInitScoreExactKernel_Regression(
    const ExactDoubleAccum* __restrict__ exact_sums,
    const int num_acc,
    double* __restrict__ out_sums) {
  const int idx = static_cast<int>(threadIdx.x);
  if (blockIdx.x == 0u && idx < num_acc) {
    out_sums[idx] = ExactDoubleToDouble(exact_sums[idx]);
  }
}

template <typename HOST_OBJECTIVE>
double CUDARegressionObjectiveInterface<HOST_OBJECTIVE>::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  if (this->num_data_ <= 0) {
    return 0.0 / 0.0;
  }
  constexpr int kBlock = 256;
  constexpr int kMaxBlocks = 512;
  const int num_blocks = std::min(kMaxBlocks, CUDABlockCount(this->num_data_, kBlock));
  const int num_acc = (this->cuda_weights_ != nullptr) ? 2 : 1;
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_init_exact_sums_.RawData(), 0,
                                       static_cast<size_t>(num_acc) * sizeof(ExactDoubleAccum), 0));
  if (this->cuda_weights_ == nullptr) {
    CalcInitScoreExactKernel_Regression<false><<<num_blocks, kBlock>>>(
        this->cuda_labels_, nullptr, this->num_data_, cuda_init_exact_sums_.RawData());
  } else {
    CalcInitScoreExactKernel_Regression<true><<<num_blocks, kBlock>>>(
        this->cuda_labels_, this->cuda_weights_, this->num_data_, cuda_init_exact_sums_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  FinalizeInitScoreExactKernel_Regression<<<1, num_acc>>>(
      cuda_init_exact_sums_.RawDataReadOnly(), num_acc, cuda_init_exact_out_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double h_out[2] = {0.0, 0.0};
  CopyFromCUDADeviceToHost<double>(h_out, cuda_init_exact_out_.RawDataReadOnly(),
                                   static_cast<size_t>(num_acc), __FILE__, __LINE__);
  const double label_sum = h_out[0];
  const double weight_sum = (this->cuda_weights_ != nullptr)
                                ? h_out[1]
                                : static_cast<double>(this->num_data_);
  return label_sum / weight_sum;
}

__global__ void ConvertOutputCUDAKernel_Regression(const data_size_t num_data, const double* input, double* output) {
  const data_size_t data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (data_index < num_data) {
    const double sign = input[data_index] >= 0.0f ? 1 : -1;
    output[data_index] = sign * input[data_index] * input[data_index];
  }
}

template <typename HOST_OBJECTIVE>
const double* CUDARegressionObjectiveInterface<HOST_OBJECTIVE>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (!this->sqrt_ || num_data <= 0) {
    return input;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  ConvertOutputCUDAKernel_Regression<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(num_data, input, output);
  return output;
}

template const double* CUDARegressionObjectiveInterface<RegressionL2loss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionL1loss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionHuberLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionFairLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionPoissonLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionQuantileloss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionMAPELOSS>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionGammaLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionTweedieLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;
template const double* CUDARegressionObjectiveInterface<RegressionNegBinLoss>::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const;

template double CUDARegressionObjectiveInterface<RegressionL2loss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionL1loss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionHuberLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionFairLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionPoissonLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionQuantileloss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionMAPELOSS>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionGammaLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionTweedieLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionNegBinLoss>::LaunchCalcInitScoreKernel(const int class_id) const;

template <bool USE_WEIGHT, bool WRITE_HESS = true, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_RegressionL2(const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    if (!USE_WEIGHT) {
      const score_t g = static_cast<score_t>(cuda_scores[data_index] - cuda_labels[data_index]);
      cuda_out_gradients[data_index] = g;
      if (WRITE_HESS) {
        cuda_out_hessians[data_index] = 1.0f;
      }
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
      }
    } else {
      const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
      const score_t g = static_cast<score_t>(cuda_scores[data_index] - cuda_labels[data_index]) * weight;
      cuda_out_gradients[data_index] = g;
      cuda_out_hessians[data_index] = weight;
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
        h_min = weight;
        h_max = weight;
      }
    }
  }
  if (FUSE_MINMAX) {
    if (!USE_WEIGHT) {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      ReduceBlockGradMinMaxConstHess(g_min, g_max, 1.0f, s_gmin, s_gmax,
                                     out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                     static_cast<int>(blockIdx.x));
    } else {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      __shared__ score_t s_hmin[WARPSIZE];
      __shared__ score_t s_hmax[WARPSIZE];
      ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                                out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                static_cast<int>(blockIdx.x));
    }
  }
}

// cuda_plan key grad_minmax_fuse: one 256-thread block (8 warps, 4 rows/thread) per 1024-row chunk.
// Saturates all SMs from ~250k rows up while keeping 6 blocks/SM (100% occupancy on sm_120) so the
// 8-warp shared min/max reduction never stalls the SM.
template <bool USE_WEIGHT, bool WRITE_HESS>
__global__ void GetGradientsChunk256Kernel_RegressionL2(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  constexpr int kThreads = 256;
  constexpr int kRowsPerThread = GET_GRADIENTS_BLOCK_SIZE_REGRESSION / kThreads;  // 4
  constexpr int kNumWarps = kThreads / WARPSIZE;  // 8
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t chunk_start = static_cast<data_size_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = chunk_start + GET_GRADIENTS_BLOCK_SIZE_REGRESSION <= num_data;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int k = 0; k < kRowsPerThread; ++k) {
    const data_size_t data_index = chunk_start + static_cast<data_size_t>(k * kThreads + threadIdx.x);
    if (full_chunk || data_index < num_data) {
      if (!USE_WEIGHT) {
        const score_t g = static_cast<score_t>(cuda_scores[data_index] - cuda_labels[data_index]);
        cuda_out_gradients[data_index] = g;
        if (WRITE_HESS) {
          cuda_out_hessians[data_index] = 1.0f;
        }
        g_min = SelectMin(g_min, g);
        g_max = SelectMax(g_max, g);
      } else {
        const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
        const score_t g = static_cast<score_t>(cuda_scores[data_index] - cuda_labels[data_index]) * weight;
        cuda_out_gradients[data_index] = g;
        cuda_out_hessians[data_index] = weight;
        g_min = SelectMin(g_min, g);
        g_max = SelectMax(g_max, g);
        h_min = SelectMin(h_min, weight);
        h_max = SelectMax(h_max, weight);
      }
    }
  }
  __shared__ score_t s_gmin[kNumWarps];
  __shared__ score_t s_gmax[kNumWarps];
  __shared__ score_t s_hmin[USE_WEIGHT ? kNumWarps : 1];
  __shared__ score_t s_hmax[USE_WEIGHT ? kNumWarps : 1];
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  g_min = ShuffleReduceMinWarp<score_t>(g_min, WARPSIZE);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, WARPSIZE);
  if (USE_WEIGHT) {
    h_min = ShuffleReduceMinWarp<score_t>(h_min, WARPSIZE);
    h_max = ShuffleReduceMaxWarp<score_t>(h_max, WARPSIZE);
  }
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    if (USE_WEIGHT) {
      s_hmin[warp_id] = h_min;
      s_hmax[warp_id] = h_max;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    g_min = lane < kNumWarps ? s_gmin[lane] : s_gmin[0];
    g_max = lane < kNumWarps ? s_gmax[lane] : s_gmax[0];
    if (USE_WEIGHT) {
      h_min = lane < kNumWarps ? s_hmin[lane] : s_hmin[0];
      h_max = lane < kNumWarps ? s_hmax[lane] : s_hmax[0];
    }
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      const score_t og_min = __shfl_down_sync(0xffffffff, g_min, offset);
      const score_t og_max = __shfl_down_sync(0xffffffff, g_max, offset);
      g_min = SelectMin(g_min, og_min);
      g_max = SelectMax(g_max, og_max);
      if (USE_WEIGHT) {
        const score_t oh_min = __shfl_down_sync(0xffffffff, h_min, offset);
        const score_t oh_max = __shfl_down_sync(0xffffffff, h_max, offset);
        h_min = SelectMin(h_min, oh_min);
        h_max = SelectMax(h_max, oh_max);
      }
    }
    if (lane == 0) {
      out_grad_min[chunk] = g_min;
      out_grad_max[chunk] = g_max;
      out_hess_min[chunk] = USE_WEIGHT ? h_min : 1.0f;
      out_hess_max[chunk] = USE_WEIGHT ? h_max : 1.0f;
    }
  }
}

void CUDARegressionL2loss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training && num_data_ > 0;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_RegressionL2<false, false><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsChunk256Kernel_RegressionL2<false, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsChunk256Kernel_RegressionL2<true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsKernel_RegressionL2<false, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
    } else {
      GetGradientsKernel_RegressionL2<false, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
    }
  } else {
    GetGradientsKernel_RegressionL2<true, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians);
  }
}


// One thread per row, looping over the targets on the grid's y axis: the column-major element of target k is at
// k * num_data + row (64-bit, since num_data * num_target can exceed INT32_MAX), and the row's weight is read once
// instead of recovered with a per-element modulo.
template <bool USE_WEIGHT, bool WRITE_HESS = true, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_MultiRegressionL2(const double* cuda_scores, const label_t* cuda_labels,
  const label_t* cuda_weights, const data_size_t num_data, const int num_target,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_block_minmax = nullptr, const int num_blocks = 0) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t row = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  if (!FUSE_MINMAX && row >= num_data) {
    return;
  }
  const bool valid = row < num_data;
  // per-row weights broadcast over the column-major target dimension
  const score_t weight = (USE_WEIGHT && valid) ? static_cast<score_t>(cuda_weights[row]) : static_cast<score_t>(1.0f);
  for (int k = static_cast<int>(blockIdx.y); k < num_target; k += static_cast<int>(gridDim.y)) {
    score_t g_min = kMaxScore;
    score_t g_max = kMinScore;
    score_t h_min = kMaxScore;
    score_t h_max = kMinScore;
    if (valid) {
      const size_t index = MultiTargetElementIndex(k, num_data, row);
      if (!USE_WEIGHT) {
        const score_t g = static_cast<score_t>(cuda_scores[index] - cuda_labels[index]);
        cuda_out_gradients[index] = g;
        if (WRITE_HESS) {
          cuda_out_hessians[index] = 1.0f;
        }
        if (FUSE_MINMAX) {
          g_min = g;
          g_max = g;
        }
      } else {
        const score_t g = static_cast<score_t>(cuda_scores[index] - cuda_labels[index]) * weight;
        cuda_out_gradients[index] = g;
        cuda_out_hessians[index] = weight;
        if (FUSE_MINMAX) {
          g_min = g;
          g_max = g;
          h_min = weight;
          h_max = weight;
        }
      }
    }
    if (FUSE_MINMAX) {
      const size_t stride = static_cast<size_t>(num_blocks);
      score_t* base = out_block_minmax + static_cast<size_t>(k) * 4 * stride;
      if (!USE_WEIGHT) {
        __shared__ score_t s_gmin[WARPSIZE];
        __shared__ score_t s_gmax[WARPSIZE];
        ReduceBlockGradMinMaxConstHess(g_min, g_max, 1.0f, s_gmin, s_gmax,
                                       base, base + stride, base + 2 * stride, base + 3 * stride,
                                       static_cast<int>(blockIdx.x));
      } else {
        __shared__ score_t s_gmin[WARPSIZE];
        __shared__ score_t s_gmax[WARPSIZE];
        __shared__ score_t s_hmin[WARPSIZE];
        __shared__ score_t s_hmax[WARPSIZE];
        ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                                  base, base + stride, base + 2 * stride, base + 3 * stride,
                                  static_cast<int>(blockIdx.x));
      }
      if (k + static_cast<int>(gridDim.y) < num_target) {
        __syncthreads();
      }
    }
  }
}

// 256-thread x 4-rows/thread (1024-row chunk) multi-target L2 kernel with optional fused per-target min/max.
template <bool USE_WEIGHT, bool WRITE_HESS, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_MultiRegressionL2(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data, const int num_target,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_block_minmax, const int num_blocks) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t row_weights[USE_WEIGHT ? kChunk256RowsPerThread : 1];  // NOLINT(runtime/arrays): a compile-time size
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (USE_WEIGHT) {
#pragma unroll
    for (int r = 0; r < kChunk256RowsPerThread; ++r) {
      const int64_t idx64 = chunk_start64 + static_cast<int64_t>(r * kChunk256Threads + threadIdx.x);
      if (full_chunk || idx64 < num_data) {
        const score_t w = static_cast<score_t>(cuda_weights[static_cast<data_size_t>(idx64)]);
        row_weights[r] = w;
        if (FUSE_MINMAX) {
          h_min = SelectMin(h_min, w);
          h_max = SelectMax(h_max, w);
        }
      }
    }
  }
  for (int k = static_cast<int>(blockIdx.y); k < num_target; k += static_cast<int>(gridDim.y)) {
    const size_t target_offset = MultiTargetElementIndex(k, num_data, 0);
    const double* target_scores = cuda_scores + target_offset;
    const label_t* target_labels = cuda_labels + target_offset;
    score_t* target_out_gradients = cuda_out_gradients + target_offset;
    score_t* target_out_hessians = cuda_out_hessians + target_offset;
    score_t g_min = kMaxScore;
    score_t g_max = kMinScore;
#pragma unroll
    for (int r = 0; r < kChunk256RowsPerThread; ++r) {
      const int64_t idx64 = chunk_start64 + static_cast<int64_t>(r * kChunk256Threads + threadIdx.x);
      if (full_chunk || idx64 < num_data) {
        const data_size_t row = static_cast<data_size_t>(idx64);
        if (!USE_WEIGHT) {
          const score_t g = static_cast<score_t>(target_scores[row] - target_labels[row]);
          target_out_gradients[row] = g;
          if (WRITE_HESS) {
            target_out_hessians[row] = 1.0f;
          }
          if (FUSE_MINMAX) {
            g_min = SelectMin(g_min, g);
            g_max = SelectMax(g_max, g);
          }
        } else {
          const score_t weight = row_weights[r];
          const score_t g = static_cast<score_t>(target_scores[row] - target_labels[row]) * weight;
          target_out_gradients[row] = g;
          target_out_hessians[row] = weight;
          if (FUSE_MINMAX) {
            g_min = SelectMin(g_min, g);
            g_max = SelectMax(g_max, g);
          }
        }
      }
    }
    if (FUSE_MINMAX) {
      const size_t stride = static_cast<size_t>(num_blocks);
      score_t* base = out_block_minmax + static_cast<size_t>(k) * 4 * stride;
      ReduceChunk256GradHessMinMax<USE_WEIGHT>(
        g_min, g_max, h_min, h_max, 1.0f,
        base, base + stride, base + 2 * stride, base + 3 * stride,
        chunk);
      if (k + static_cast<int>(gridDim.y) < num_target) {
        __syncthreads();
      }
    }
  }
}

void CUDAMultiRegressionL2::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0 || num_target_ <= 0) {
    return;
  }
  const int num_blocks = MultiTargetRowBlocks(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  // the fused range would include the gradients of missing labels, which are zeroed below
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training &&
    cuda_label_missing_ == nullptr;
  score_t* mm = fuse_minmax ? PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, num_target_)
                            : nullptr;
  // unweighted without missing labels: the hessians are constant, and need writing once
  const bool skip_hess = cuda_weights_ == nullptr && cuda_label_missing_ == nullptr && SkipConstantHessianWrite(
      hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_));
  // one launch over all targets, or one per run of targets that still train (SetActiveTargets)
  active_targets_.ForEachRun(num_target_, [&](const int first, const int num_target) {
    const size_t offset = MultiTargetElementIndex(first, num_data_, 0);
    const double* run_score = score + offset;
    const label_t* run_labels = cuda_labels_ + offset;
    score_t* run_gradients = gradients + offset;
    score_t* run_hessians = hessians + offset;
    score_t* run_mm = mm == nullptr ? nullptr : mm + static_cast<size_t>(first) * 4 * static_cast<size_t>(num_blocks);
    const int mm_blocks = fuse_minmax ? num_blocks : 0;
    const dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(std::min(num_target, 65535)));
    if (fuse_minmax) {
      if (cuda_weights_ != nullptr) {
        GetGradientsChunk256Kernel_MultiRegressionL2<true, true, true><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      } else if (skip_hess) {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, false, true><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      } else {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, true, true><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      }
    } else {
      if (cuda_weights_ != nullptr) {
        GetGradientsChunk256Kernel_MultiRegressionL2<true, true, false><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      } else if (skip_hess) {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, false, false><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      } else {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, true, false><<<grid, kChunk256Threads>>>(
          run_score, run_labels, cuda_weights_, num_data_, num_target, run_gradients, run_hessians, run_mm, mm_blocks);
      }
    }
  });
  LaunchZeroMissingLabelGradients(cuda_label_missing_, 0,
                                  static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_),
                                  gradients, hessians, nullptr);
}

void CUDAMultiRegressionL2::ZeroMissingLabelNoise(score_t* gradients) const {
  LaunchZeroMissingLabelGradients(cuda_label_missing_, 0,
                                  static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_),
                                  gradients, gradients, nullptr);
}

template <bool USE_WEIGHT, bool WRITE_HESS>
__global__ void GetSingleTargetGradientsKernel_MultiRegressionL2(
    const double* target_scores, const label_t* target_labels, const label_t* cuda_weights,
    const data_size_t num_data, score_t* out_grad, score_t* out_hess) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  if constexpr (USE_WEIGHT) {
    const score_t w = static_cast<score_t>(cuda_weights[row]);
    out_grad[row] = static_cast<score_t>(target_scores[row] - target_labels[row]) * w;
    out_hess[row] = w;
  } else {
    out_grad[row] = static_cast<score_t>(target_scores[row] - target_labels[row]);
    if constexpr (WRITE_HESS) {
      out_hess[row] = 1.0f;
    }
  }
}

void CUDAMultiRegressionL2::LaunchSingleTargetCUDAGradient(
    const int target_id, const double* target_score,
    score_t* target_grad, score_t* target_hess,
    const bool write_hess, void* cuda_stream) const {
  if (num_data_ <= 0 || target_id < 0 || target_id >= num_target_) {
    return;
  }
  constexpr int kBlockSize = 256;
  const int num_blocks = CUDABlockCount(num_data_, kBlockSize);
  const label_t* target_labels = cuda_labels_ + MultiTargetElementIndex(target_id, num_data_, 0);
  cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  if (cuda_weights_ != nullptr) {
    GetSingleTargetGradientsKernel_MultiRegressionL2<true, true><<<num_blocks, kBlockSize, 0, stream>>>(
        target_score, target_labels, cuda_weights_, num_data_, target_grad, target_hess);
  } else if (write_hess || cuda_label_missing_ != nullptr) {
    GetSingleTargetGradientsKernel_MultiRegressionL2<false, true><<<num_blocks, kBlockSize, 0, stream>>>(
        target_score, target_labels, nullptr, num_data_, target_grad, target_hess);
  } else {
    GetSingleTargetGradientsKernel_MultiRegressionL2<false, false><<<num_blocks, kBlockSize, 0, stream>>>(
        target_score, target_labels, nullptr, num_data_, target_grad, target_hess);
  }
  LaunchZeroMissingLabelGradients(cuda_label_missing_, MultiTargetElementIndex(target_id, num_data_, 0),
                                  static_cast<size_t>(num_data_), target_grad, target_hess, stream);
}


double CUDARegressionL1loss::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  const double alpha = 0.5f;
  if (cuda_weights_ == nullptr) {
    PercentileGlobal<label_t, data_size_t, label_t, double, false, false>(
      cuda_labels_, nullptr, cuda_data_indices_buffer_.RawData(), nullptr, nullptr, alpha, num_data_, cuda_percentile_result_.RawData());
  } else {
    static_assert(sizeof(double) >= sizeof(label_t), "cuda_residual_buffer_ must fit num_data_ label_t entries");
    PercentileGlobal<label_t, data_size_t, label_t, double, true, true>(
      cuda_labels_, cuda_weights_, cuda_data_indices_buffer_.RawData(), cuda_weights_prefix_sum_.RawData(),
      cuda_weights_prefix_sum_buffer_.RawData(), alpha, num_data_, cuda_percentile_result_.RawData(),
      reinterpret_cast<label_t*>(cuda_residual_buffer_.RawData()), cuda_weight_by_leaf_buffer_.RawData());
  }
  label_t percentile_result = 0.0f;
  CopyFromCUDADeviceToHost<label_t>(&percentile_result, cuda_percentile_result_.RawData(), 1, __FILE__, __LINE__);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  return static_cast<label_t>(percentile_result);
}

template <bool USE_WEIGHT, bool WRITE_HESS = true, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_RegressionL1(const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    if (!USE_WEIGHT) {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      const score_t g = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
      cuda_out_gradients[data_index] = g;
      if (WRITE_HESS) {
        cuda_out_hessians[data_index] = 1.0f;
      }
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
      }
    } else {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
      const score_t g = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f)) * weight;
      cuda_out_gradients[data_index] = g;
      cuda_out_hessians[data_index] = weight;
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
        h_min = weight;
        h_max = weight;
      }
    }
  }
  if (FUSE_MINMAX) {
    if (!USE_WEIGHT) {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      ReduceBlockGradMinMaxConstHess(g_min, g_max, 1.0f, s_gmin, s_gmax,
                                     out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                     static_cast<int>(blockIdx.x));
    } else {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      __shared__ score_t s_hmin[WARPSIZE];
      __shared__ score_t s_hmax[WARPSIZE];
      ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                                out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                static_cast<int>(blockIdx.x));
    }
  }
}

template <bool USE_WEIGHT, bool WRITE_HESS, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_RegressionL1(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int k = 0; k < kChunk256RowsPerThread; ++k) {
    const int64_t idx64 = chunk_start64 + static_cast<int64_t>(k * kChunk256Threads + threadIdx.x);
    if (full_chunk || idx64 < num_data) {
      const data_size_t data_index = static_cast<data_size_t>(idx64);
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      if (!USE_WEIGHT) {
        const score_t g = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
        cuda_out_gradients[data_index] = g;
        if (WRITE_HESS) {
          cuda_out_hessians[data_index] = 1.0f;
        }
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
        }
      } else {
        const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
        const score_t g = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f)) * weight;
        cuda_out_gradients[data_index] = g;
        cuda_out_hessians[data_index] = weight;
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
          h_min = SelectMin(h_min, weight);
          h_max = SelectMax(h_max, weight);
        }
      }
    }
  }
  if (FUSE_MINMAX) {
    ReduceChunk256GradHessMinMax<USE_WEIGHT>(
      g_min, g_max, h_min, h_max, 1.0f,
      out_grad_min, out_grad_max, out_hess_min, out_hess_max, chunk);
  }
}

void CUDARegressionL1loss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_RegressionL1<false, false, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsChunk256Kernel_RegressionL1<false, true, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsChunk256Kernel_RegressionL1<true, true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsChunk256Kernel_RegressionL1<false, false, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    } else {
      GetGradientsChunk256Kernel_RegressionL1<false, true, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    }
  } else {
    GetGradientsChunk256Kernel_RegressionL1<true, true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
  }
}

template <bool USE_WEIGHT>
__global__ void RenewTreeOutputCUDAKernel_RegressionL1(
  const double* score,
  const label_t* label,
  const label_t* weight,
  double* residual_buffer,
  label_t* weight_by_leaf,
  double* weight_prefix_sum_buffer,
  const data_size_t* data_indices_in_leaf,
  const data_size_t* num_data_in_leaf,
  const data_size_t* data_start_in_leaf,
  data_size_t* data_indices_buffer,
  double* leaf_value) {
  const int leaf_index = static_cast<int>(blockIdx.x);
  const data_size_t data_start = data_start_in_leaf[leaf_index];
  const data_size_t num_data = num_data_in_leaf[leaf_index];
  if (num_data <= 0) {
    return;
  }
  data_size_t* data_indices_buffer_pointer = data_indices_buffer + data_start;
  const label_t* weight_by_leaf_pointer = weight_by_leaf + data_start;
  double* weight_prefix_sum_buffer_pointer = weight_prefix_sum_buffer + data_start;
  const double* residual_buffer_pointer = residual_buffer + data_start;
  const double alpha = 0.5f;
  data_size_t active_cnt = num_data;
  if constexpr (!USE_WEIGHT) {
    for (data_size_t inner_data_index = data_start + static_cast<data_size_t>(threadIdx.x);
      inner_data_index < data_start + num_data; inner_data_index += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t data_index = data_indices_in_leaf[inner_data_index];
      const label_t data_label = label[data_index];
      const double data_score = score[data_index];
      residual_buffer[inner_data_index] = static_cast<double>(data_label) - data_score;
    }
    __syncthreads();
  } else {
    // Deterministically compact strictly positive-weight rows so zero-weight rows cannot
    // pollute weighted median interpolation or stable tie-break order (matching CPU WeightedPercentileFun).
    constexpr int kThreads = GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 4;
    static_assert(kThreads <= 1024, "Warp counts must fit inside one warp.");
    __shared__ data_size_t s_warp_cnt[kThreads / 32];
    __shared__ data_size_t s_chunk_total;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    data_size_t write_base = 0;
    for (data_size_t chunk_start = 0; chunk_start < num_data;
         chunk_start += static_cast<data_size_t>(kThreads)) {
      const data_size_t local_idx = chunk_start + static_cast<data_size_t>(threadIdx.x);
      bool keep = false;
      double resid = 0.0;
      label_t w = static_cast<label_t>(0);
      if (local_idx < num_data) {
        const data_size_t data_index = data_indices_in_leaf[data_start + local_idx];
        w = weight[data_index];
        if (w > static_cast<label_t>(0)) {
          keep = true;
          resid = static_cast<double>(label[data_index]) - score[data_index];
        }
      }
      const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
      const data_size_t lane_off = static_cast<data_size_t>(__popc(ballot & ((1u << lane) - 1u)));
      if (lane == 0) {
        s_warp_cnt[warp] = static_cast<data_size_t>(__popc(ballot));
      }
      __syncthreads();
      if (warp == 0) {
        data_size_t val = (lane < (kThreads / 32)) ? s_warp_cnt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < (kThreads / 32); off <<= 1) {
          const data_size_t prev = __shfl_up_sync(0xffffffffu, val, off);
          if (lane >= off) {
            val += prev;
          }
        }
        if (lane < (kThreads / 32)) {
          s_warp_cnt[lane] = val;
        }
        if (lane == (kThreads / 32) - 1) {
          s_chunk_total = val;
        }
      }
      __syncthreads();
      if (keep) {
        const data_size_t warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const data_size_t dst = data_start + write_base + warp_off + lane_off;
        residual_buffer[dst] = resid;
        weight_by_leaf[dst] = w;
      }
      write_base += s_chunk_total;
      __syncthreads();
    }
    active_cnt = write_base;
  }
  const double renew_leaf_value = (active_cnt > 0)
      ? PercentileDevice<double, data_size_t, label_t, double, USE_WEIGHT, USE_WEIGHT>(
            residual_buffer_pointer, weight_by_leaf_pointer, data_indices_buffer_pointer,
            weight_prefix_sum_buffer_pointer, alpha, active_cnt)
      : 0.0;
  if (threadIdx.x == 0) {
    leaf_value[leaf_index] = renew_leaf_value;
  }
}

void CUDARegressionL1loss::LaunchRenewTreeOutputCUDAKernel(
  const double* score,
  const data_size_t* data_indices_in_leaf,
  const data_size_t* num_data_in_leaf,
  const data_size_t* data_start_in_leaf,
  const int num_leaves,
  double* leaf_value) const {
  if (num_leaves <= 0) {
    return;
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLRenewTreeOutputQuantileCUDA(
        nccl_communicator_, score, cuda_labels_, cuda_weights_,
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/(cuda_weights_ != nullptr),
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        num_leaves, 0.5, leaf_value, 1, 0, nullptr, deterministic_,
        /*preserve_zero_row_leaves=*/true, std::max(0, nccl_gpu_rank_));
    return;
  }
#endif  // USE_NCCL
  if (cuda_weights_ == nullptr) {
    RenewTreeOutputCUDAKernel_RegressionL1<false><<<num_leaves, GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 2>>>(
      score,
      cuda_labels_,
      cuda_weights_,
      cuda_residual_buffer_.RawData(),
      cuda_weight_by_leaf_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(),
      data_indices_in_leaf,
      num_data_in_leaf,
      data_start_in_leaf,
      cuda_data_indices_buffer_.RawData(),
      leaf_value);
  } else {
    RenewTreeOutputCUDAKernel_RegressionL1<true><<<num_leaves, GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 4>>>(
      score,
      cuda_labels_,
      cuda_weights_,
      cuda_residual_buffer_.RawData(),
      cuda_weight_by_leaf_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(),
      data_indices_in_leaf,
      num_data_in_leaf,
      data_start_in_leaf,
      cuda_data_indices_buffer_.RawData(),
      leaf_value);
  }
}


template <bool USE_WEIGHT, bool WRITE_HESS = true, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_Huber(const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights, const data_size_t num_data,
  const double alpha, score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    if (!USE_WEIGHT) {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      score_t g;
      if (fabs(diff) <= alpha) {
        g = static_cast<score_t>(diff);
      } else {
        const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
        g = static_cast<score_t>(sign * alpha);
      }
      cuda_out_gradients[data_index] = g;
      if (WRITE_HESS) {
        cuda_out_hessians[data_index] = 1.0f;
      }
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
      }
    } else {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
      score_t g;
      if (fabs(diff) <= alpha) {
        g = static_cast<score_t>(diff) * weight;
      } else {
        const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
        g = static_cast<score_t>(sign * alpha) * weight;
      }
      cuda_out_gradients[data_index] = g;
      cuda_out_hessians[data_index] = weight;
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
        h_min = weight;
        h_max = weight;
      }
    }
  }
  if (FUSE_MINMAX) {
    if (!USE_WEIGHT) {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      ReduceBlockGradMinMaxConstHess(g_min, g_max, 1.0f, s_gmin, s_gmax,
                                     out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                     static_cast<int>(blockIdx.x));
    } else {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      __shared__ score_t s_hmin[WARPSIZE];
      __shared__ score_t s_hmax[WARPSIZE];
      ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                                out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                static_cast<int>(blockIdx.x));
    }
  }
}

template <bool USE_WEIGHT, bool WRITE_HESS, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_Huber(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data, const double alpha,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int k = 0; k < kChunk256RowsPerThread; ++k) {
    const int64_t idx64 = chunk_start64 + static_cast<int64_t>(k * kChunk256Threads + threadIdx.x);
    if (full_chunk || idx64 < num_data) {
      const data_size_t data_index = static_cast<data_size_t>(idx64);
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      if (!USE_WEIGHT) {
        score_t g;
        if (fabs(diff) <= alpha) {
          g = static_cast<score_t>(diff);
        } else {
          const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
          g = static_cast<score_t>(sign * alpha);
        }
        cuda_out_gradients[data_index] = g;
        if (WRITE_HESS) {
          cuda_out_hessians[data_index] = 1.0f;
        }
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
        }
      } else {
        const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
        score_t g;
        if (fabs(diff) <= alpha) {
          g = static_cast<score_t>(diff) * weight;
        } else {
          const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
          g = static_cast<score_t>(sign * alpha) * weight;
        }
        cuda_out_gradients[data_index] = g;
        cuda_out_hessians[data_index] = weight;
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
          h_min = SelectMin(h_min, weight);
          h_max = SelectMax(h_max, weight);
        }
      }
    }
  }
  if (FUSE_MINMAX) {
    ReduceChunk256GradHessMinMax<USE_WEIGHT>(
      g_min, g_max, h_min, h_max, 1.0f,
      out_grad_min, out_grad_max, out_hess_min, out_hess_max, chunk);
  }
}

void CUDARegressionHuberLoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_Huber<false, false, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsChunk256Kernel_Huber<false, true, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsChunk256Kernel_Huber<true, true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsChunk256Kernel_Huber<false, false, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    } else {
      GetGradientsChunk256Kernel_Huber<false, true, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    }
  } else {
    GetGradientsChunk256Kernel_Huber<true, true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
  }
}


template <bool USE_WEIGHT, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_Fair(const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights, const data_size_t num_data,
  const double c, score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    const double score = cuda_scores[data_index];
    const label_t label = cuda_labels[data_index];
    const score_t weight = USE_WEIGHT ? static_cast<score_t>(cuda_weights[data_index]) : static_cast<score_t>(1.0f);
    score_t grad_val = 0.0f;
    score_t hess_val = 0.0f;
    bool computed = false;
    if (kLeanScoreIsFloat && lean) {
      float lean_gradient, lean_hessian;
      if (FairLean<USE_WEIGHT>(score, label, c, weight, &lean_gradient, &lean_hessian)) {
        grad_val = lean_gradient;
        hess_val = lean_hessian;
        computed = true;
      }
    }
    if (!computed) {
      const double diff = score - static_cast<double>(label);
      const double denom = fabs(diff) + c;
      if (!USE_WEIGHT) {
        grad_val = static_cast<score_t>(c * diff / denom);
        hess_val = static_cast<score_t>(c * c / (denom * denom));
      } else {
        grad_val = static_cast<score_t>(c * diff / denom * weight);
        hess_val = static_cast<score_t>(c * c / (denom * denom) * weight);
      }
    }
    cuda_out_gradients[data_index] = grad_val;
    cuda_out_hessians[data_index] = hess_val;
    if (FUSE_MINMAX) {
      g_min = grad_val;
      g_max = grad_val;
      h_min = hess_val;
      h_max = hess_val;
    }
  }
  if (FUSE_MINMAX) {
    __shared__ score_t s_gmin[WARPSIZE];
    __shared__ score_t s_gmax[WARPSIZE];
    __shared__ score_t s_hmin[WARPSIZE];
    __shared__ score_t s_hmax[WARPSIZE];
    ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                              out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                              static_cast<int>(blockIdx.x));
  }
}

template <bool USE_WEIGHT, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_Fair(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data, const double c,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  for (int k = 0; k < kChunk256RowsPerThread; ++k) {
    const int64_t idx64 = chunk_start64 + static_cast<int64_t>(k * kChunk256Threads + threadIdx.x);
    if (full_chunk || idx64 < num_data) {
      const data_size_t data_index = static_cast<data_size_t>(idx64);
      const double score = cuda_scores[data_index];
      const label_t label = cuda_labels[data_index];
      const score_t weight = USE_WEIGHT ? static_cast<score_t>(cuda_weights[data_index]) : static_cast<score_t>(1.0f);
      score_t grad_val = 0.0f;
      score_t hess_val = 0.0f;
      bool computed = false;
      if (kLeanScoreIsFloat && lean) {
        float lean_gradient, lean_hessian;
        if (FairLean<USE_WEIGHT>(score, label, c, weight, &lean_gradient, &lean_hessian)) {
          grad_val = lean_gradient;
          hess_val = lean_hessian;
          computed = true;
        }
      }
      if (!computed) {
        const double diff = score - static_cast<double>(label);
        const double denom = fabs(diff) + c;
        if (!USE_WEIGHT) {
          grad_val = static_cast<score_t>(c * diff / denom);
          hess_val = static_cast<score_t>(c * c / (denom * denom));
        } else {
          grad_val = static_cast<score_t>(c * diff / denom * weight);
          hess_val = static_cast<score_t>(c * c / (denom * denom) * weight);
        }
      }
      cuda_out_gradients[data_index] = grad_val;
      cuda_out_hessians[data_index] = hess_val;
      if (FUSE_MINMAX) {
        g_min = SelectMin(g_min, grad_val);
        g_max = SelectMax(g_max, grad_val);
        h_min = SelectMin(h_min, hess_val);
        h_max = SelectMax(h_max, hess_val);
      }
    }
  }
  if (FUSE_MINMAX) {
    ReduceChunk256GradHessMinMax<true>(
      g_min, g_max, h_min, h_max, 0.0f,
      out_grad_min, out_grad_max, out_hess_min, out_hess_max, chunk);
  }
}

void CUDARegressionFairLoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool lean = FalcataPlan::Get().gradient_fp64_lean;
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      GetGradientsChunk256Kernel_Fair<false, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsChunk256Kernel_Fair<true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    GetGradientsChunk256Kernel_Fair<false, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  } else {
    GetGradientsChunk256Kernel_Fair<true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  }
}

void CUDARegressionPoissonLoss::LaunchCheckLabelKernel() const {
  ShuffleReduceSumGlobal<label_t, double>(cuda_labels_, static_cast<size_t>(num_data_), cuda_block_buffer_.RawData());
  double label_sum = 0.0f;
  CopyFromCUDADeviceToHost<double>(&label_sum, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);

  ShuffleReduceMinGlobal<label_t, double>(cuda_labels_, static_cast<size_t>(num_data_), cuda_block_buffer_.RawData());
  double label_min = 0.0f;
  CopyFromCUDADeviceToHost<double>(&label_min, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);

  if (label_min < 0.0f) {
    Log::Fatal("[%s]: at least one target label is negative", GetName());
  }
  // one GPU's rows can all be 0: the Booster checked the sum over all rows
  if (label_sum == 0.0f && !IsDataShard()) {
    Log::Fatal("[%s]: sum of labels is zero", GetName());
  }
}

namespace {

// cuda_plan key gradient_fp64_lean for Poisson regression: exp(x) from LeanExp (~6 FP64 ops vs libdevice exp's ~25),
// relative error < 2^-46.5 (total vs libdevice exp < 2^-46 = 128 double ULPs of exp_score). Gradient cancellation in
// (exp_score - label) amplifies error by exp_score / |exp_score - label|; the settled-float check guarantees every
// double within a >2x safety margin rounds to the exact same float as the original double path, otherwise falling back
// to libdevice exp. Compiled out under SCORE_T_USE_DOUBLE.
template <bool USE_WEIGHT>
__device__ __forceinline__ bool PoissonLean(const double score, const label_t label_raw, const double exp_max_delta_step,
                                            const score_t weight_raw, float* out_gradient, float* out_hessian) {
  const unsigned long long x_magnitude =  // NOLINT(runtime/int)
      static_cast<unsigned long long>(__double_as_longlong(score)) & 0x7fffffffffffffffull;  // NOLINT(runtime/int)
  if (!(x_magnitude <= 0x4054000000000000ull)) {  // |score| <= 80 (NaN fails)
    return false;
  }
  double label;
  if (kRegressionLeanLabelIsFloat) {
    if (!LeanFloatToDoubleChecked(static_cast<float>(label_raw), &label)) {
      return false;
    }
  } else {
    label = static_cast<double>(label_raw);
  }
  const double e = LeanExp(score);
  const double g_raw = e - label;
  double g = g_raw;
  double h = e * exp_max_delta_step;
  if (USE_WEIGHT) {
    double sample_weight;
    if (!LeanFloatToDoubleChecked(static_cast<float>(weight_raw), &sample_weight) ||
        !LeanWideNormal(g_raw) || !LeanWideNormal(h) ||
        !LeanWideNormal(sample_weight)) {
      return false;
    }
    g = g * sample_weight;
    h = h * sample_weight;
  }
  const float abs_g_raw_f = LeanTruncateToFloat(fabs(g_raw));
  if (!(abs_g_raw_f > 0.0f)) {
    return false;
  }
  const float g_ratio = LeanTruncateToFloat(e) / abs_g_raw_f;
  float g_out, h_out;
  if (!LeanSettledFloat(g, 256.0f * g_ratio + 16.0f, &g_out) ||
      !LeanSettledFloat(h, 256.0f + 16.0f, &h_out)) {
    return false;
  }
  *out_gradient = g_out;
  *out_hessian = h_out;
  return true;
}

__global__ void ComputeExpScalarKernel(const double x, double* out) {
  *out = exp(x);
}

}  // namespace

void CUDARegressionPoissonLoss::LaunchComputeExpMaxDeltaStepKernel() {
  if (cuda_block_buffer_.Size() > 0) {
    // Evaluate exp(max_delta_step_) once on device so the hoisted constant is bit-identical to device exp().
    ComputeExpScalarKernel<<<1, 1>>>(max_delta_step_, cuda_block_buffer_.RawData());
    CopyFromCUDADeviceToHost<double>(&exp_max_delta_step_, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);
  } else {
    // Fallback for num_data == 0 (when cuda_block_buffer_ is empty and GetGradients will not run on any row).
    exp_max_delta_step_ = std::exp(max_delta_step_);
  }
}

template <bool USE_WEIGHT, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_Poisson(const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights, const data_size_t num_data,
  const double exp_max_delta_step, score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    const double score = cuda_scores[data_index];
    const label_t label = cuda_labels[data_index];
    const score_t weight = USE_WEIGHT ? static_cast<score_t>(cuda_weights[data_index]) : static_cast<score_t>(1.0f);
    score_t grad_val = 0.0f;
    score_t hess_val = 0.0f;
    bool computed = false;
    if (kLeanScoreIsFloat && lean) {
      float lean_gradient, lean_hessian;
      if (PoissonLean<USE_WEIGHT>(score, label, exp_max_delta_step, weight, &lean_gradient, &lean_hessian)) {
        grad_val = lean_gradient;
        hess_val = lean_hessian;
        computed = true;
      }
    }
    if (!computed) {
      const double exp_score = exp(score);
      if (!USE_WEIGHT) {
        grad_val = static_cast<score_t>(exp_score - label);
        hess_val = static_cast<score_t>(exp_score * exp_max_delta_step);
      } else {
        grad_val = static_cast<score_t>((exp_score - label) * weight);
        hess_val = static_cast<score_t>(exp_score * exp_max_delta_step * weight);
      }
    }
    cuda_out_gradients[data_index] = grad_val;
    cuda_out_hessians[data_index] = hess_val;
    if (FUSE_MINMAX) {
      g_min = grad_val;
      g_max = grad_val;
      h_min = hess_val;
      h_max = hess_val;
    }
  }
  if (FUSE_MINMAX) {
    __shared__ score_t s_gmin[WARPSIZE];
    __shared__ score_t s_gmax[WARPSIZE];
    __shared__ score_t s_hmin[WARPSIZE];
    __shared__ score_t s_hmax[WARPSIZE];
    ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                              out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                              static_cast<int>(blockIdx.x));
  }
}

template <bool USE_WEIGHT, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_Poisson(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data, const double exp_max_delta_step,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  for (int k = 0; k < kChunk256RowsPerThread; ++k) {
    const int64_t idx64 = chunk_start64 + static_cast<int64_t>(k * kChunk256Threads + threadIdx.x);
    if (full_chunk || idx64 < num_data) {
      const data_size_t data_index = static_cast<data_size_t>(idx64);
      const double score = cuda_scores[data_index];
      const label_t label = cuda_labels[data_index];
      const score_t weight = USE_WEIGHT ? static_cast<score_t>(cuda_weights[data_index]) : static_cast<score_t>(1.0f);
      score_t grad_val = 0.0f;
      score_t hess_val = 0.0f;
      bool computed = false;
      if (kLeanScoreIsFloat && lean) {
        float lean_gradient, lean_hessian;
        if (PoissonLean<USE_WEIGHT>(score, label, exp_max_delta_step, weight, &lean_gradient, &lean_hessian)) {
          grad_val = lean_gradient;
          hess_val = lean_hessian;
          computed = true;
        }
      }
      if (!computed) {
        const double exp_score = exp(score);
        if (!USE_WEIGHT) {
          grad_val = static_cast<score_t>(exp_score - label);
          hess_val = static_cast<score_t>(exp_score * exp_max_delta_step);
        } else {
          grad_val = static_cast<score_t>((exp_score - label) * weight);
          hess_val = static_cast<score_t>(exp_score * exp_max_delta_step * weight);
        }
      }
      cuda_out_gradients[data_index] = grad_val;
      cuda_out_hessians[data_index] = hess_val;
      if (FUSE_MINMAX) {
        g_min = SelectMin(g_min, grad_val);
        g_max = SelectMax(g_max, grad_val);
        h_min = SelectMin(h_min, hess_val);
        h_max = SelectMax(h_max, hess_val);
      }
    }
  }
  if (FUSE_MINMAX) {
    ReduceChunk256GradHessMinMax<true>(
      g_min, g_max, h_min, h_max, 0.0f,
      out_grad_min, out_grad_max, out_hess_min, out_hess_max, chunk);
  }
}

void CUDARegressionPoissonLoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool lean = FalcataPlan::Get().gradient_fp64_lean;
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      GetGradientsChunk256Kernel_Poisson<false, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsChunk256Kernel_Poisson<true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    GetGradientsChunk256Kernel_Poisson<false, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  } else {
    GetGradientsChunk256Kernel_Poisson<true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  }
}

__global__ void ConvertOutputCUDAKernel_Regression_Poisson(const data_size_t num_data, const double* input, double* output) {
  const int data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (data_index < num_data) {
    output[data_index] = exp(input[data_index]);
  }
}

const double* CUDARegressionPoissonLoss::LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const {
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  ConvertOutputCUDAKernel_Regression_Poisson<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(num_data, input, output);
  return output;
}


double CUDARegressionQuantileloss::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  if (cuda_weights_ == nullptr) {
    PercentileGlobal<label_t, data_size_t, label_t, double, false, false>(
      cuda_labels_, nullptr, cuda_data_indices_buffer_.RawData(), nullptr, nullptr, alpha_, num_data_, cuda_percentile_result_.RawData());
  } else {
    static_assert(sizeof(double) >= sizeof(label_t), "cuda_residual_buffer_ must fit num_data_ label_t entries");
    PercentileGlobal<label_t, data_size_t, label_t, double, true, true>(
      cuda_labels_, cuda_weights_, cuda_data_indices_buffer_.RawData(), cuda_weights_prefix_sum_.RawData(),
      cuda_weights_prefix_sum_buffer_.RawData(), alpha_, num_data_, cuda_percentile_result_.RawData(),
      reinterpret_cast<label_t*>(cuda_residual_buffer_.RawData()), cuda_weight_by_leaf_buffer_.RawData());
  }
  label_t percentile_result = 0.0f;
  CopyFromCUDADeviceToHost<label_t>(&percentile_result, cuda_percentile_result_.RawData(), 1, __FILE__, __LINE__);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  return static_cast<label_t>(percentile_result);
}

template <bool USE_WEIGHT>
__global__ void RenewTreeOutputCUDAKernel_RegressionQuantile(
  const double* score,
  const label_t* label,
  const label_t* weight,
  double* residual_buffer,
  label_t* weight_by_leaf,
  double* weight_prefix_sum_buffer,
  const data_size_t* data_indices_in_leaf,
  const data_size_t* num_data_in_leaf,
  const data_size_t* data_start_in_leaf,
  data_size_t* data_indices_buffer,
  double* leaf_value,
  const double alpha) {
  const int leaf_index = static_cast<int>(blockIdx.x);
  const data_size_t data_start = data_start_in_leaf[leaf_index];
  const data_size_t num_data = num_data_in_leaf[leaf_index];
  if (num_data <= 0) {
    return;
  }
  data_size_t* data_indices_buffer_pointer = data_indices_buffer + data_start;
  const label_t* weight_by_leaf_pointer = weight_by_leaf + data_start;
  double* weight_prefix_sum_buffer_pointer = weight_prefix_sum_buffer + data_start;
  const double* residual_buffer_pointer = residual_buffer + data_start;
  data_size_t active_cnt = num_data;
  if constexpr (!USE_WEIGHT) {
    for (data_size_t inner_data_index = data_start + static_cast<data_size_t>(threadIdx.x);
      inner_data_index < data_start + num_data; inner_data_index += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t data_index = data_indices_in_leaf[inner_data_index];
      const label_t data_label = label[data_index];
      const double data_score = score[data_index];
      residual_buffer[inner_data_index] = static_cast<double>(data_label) - data_score;
    }
    __syncthreads();
  } else {
    // Deterministically compact strictly positive-weight rows so zero-weight rows cannot
    // pollute weighted quantile interpolation or stable tie-break order (matching CPU WeightedPercentileFun).
    constexpr int kThreads = GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 4;
    static_assert(kThreads <= 1024, "Warp counts must fit inside one warp.");
    __shared__ data_size_t s_warp_cnt[kThreads / 32];
    __shared__ data_size_t s_chunk_total;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    data_size_t write_base = 0;
    for (data_size_t chunk_start = 0; chunk_start < num_data;
         chunk_start += static_cast<data_size_t>(kThreads)) {
      const data_size_t local_idx = chunk_start + static_cast<data_size_t>(threadIdx.x);
      bool keep = false;
      double resid = 0.0;
      label_t w = static_cast<label_t>(0);
      if (local_idx < num_data) {
        const data_size_t data_index = data_indices_in_leaf[data_start + local_idx];
        w = weight[data_index];
        if (w > static_cast<label_t>(0)) {
          keep = true;
          resid = static_cast<double>(label[data_index]) - score[data_index];
        }
      }
      const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
      const data_size_t lane_off = static_cast<data_size_t>(__popc(ballot & ((1u << lane) - 1u)));
      if (lane == 0) {
        s_warp_cnt[warp] = static_cast<data_size_t>(__popc(ballot));
      }
      __syncthreads();
      if (warp == 0) {
        data_size_t val = (lane < (kThreads / 32)) ? s_warp_cnt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < (kThreads / 32); off <<= 1) {
          const data_size_t prev = __shfl_up_sync(0xffffffffu, val, off);
          if (lane >= off) {
            val += prev;
          }
        }
        if (lane < (kThreads / 32)) {
          s_warp_cnt[lane] = val;
        }
        if (lane == (kThreads / 32) - 1) {
          s_chunk_total = val;
        }
      }
      __syncthreads();
      if (keep) {
        const data_size_t warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const data_size_t dst = data_start + write_base + warp_off + lane_off;
        residual_buffer[dst] = resid;
        weight_by_leaf[dst] = w;
      }
      write_base += s_chunk_total;
      __syncthreads();
    }
    active_cnt = write_base;
  }
  const double renew_leaf_value = (active_cnt > 0)
      ? PercentileDevice<double, data_size_t, label_t, double, USE_WEIGHT, USE_WEIGHT>(
            residual_buffer_pointer, weight_by_leaf_pointer, data_indices_buffer_pointer,
            weight_prefix_sum_buffer_pointer, alpha, active_cnt)
      : 0.0;
  if (threadIdx.x == 0) {
    leaf_value[leaf_index] = renew_leaf_value;
  }
}

void CUDARegressionQuantileloss::LaunchRenewTreeOutputCUDAKernel(
  const double* score, const data_size_t* data_indices_in_leaf, const data_size_t* num_data_in_leaf,
  const data_size_t* data_start_in_leaf, const int num_leaves, double* leaf_value) const {
  if (num_leaves <= 0) {
    return;
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLRenewTreeOutputQuantileCUDA(
        nccl_communicator_, score, cuda_labels_, cuda_weights_,
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/(cuda_weights_ != nullptr),
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        num_leaves, alpha_, leaf_value, 1, 0, nullptr, deterministic_,
        /*preserve_zero_row_leaves=*/true, std::max(0, nccl_gpu_rank_));
    return;
  }
#endif  // USE_NCCL
  if (cuda_weights_ == nullptr) {
    RenewTreeOutputCUDAKernel_RegressionQuantile<false><<<num_leaves, GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 2>>>(
      score,
      cuda_labels_,
      cuda_weights_,
      cuda_residual_buffer_.RawData(),
      cuda_weight_by_leaf_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(),
      data_indices_in_leaf,
      num_data_in_leaf,
      data_start_in_leaf,
      cuda_data_indices_buffer_.RawData(),
      leaf_value,
      alpha_);
  } else {
    RenewTreeOutputCUDAKernel_RegressionQuantile<true><<<num_leaves, GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 4>>>(
      score,
      cuda_labels_,
      cuda_weights_,
      cuda_residual_buffer_.RawData(),
      cuda_weight_by_leaf_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(),
      data_indices_in_leaf,
      num_data_in_leaf,
      data_start_in_leaf,
      cuda_data_indices_buffer_.RawData(),
      leaf_value,
      alpha_);
  }
}

template <bool USE_WEIGHT, bool WRITE_HESS = true, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_RegressionQuantile(const double* cuda_scores, const label_t* cuda_labels,
  const label_t* cuda_weights, const data_size_t num_data, const double alpha,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    if (!USE_WEIGHT) {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      const score_t g = diff >= 0.0f ? static_cast<score_t>(1.0f - alpha) : static_cast<score_t>(-alpha);
      cuda_out_gradients[data_index] = g;
      if (WRITE_HESS) {
        cuda_out_hessians[data_index] = 1.0f;
      }
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
      }
    } else {
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
      const score_t g = diff >= 0.0f ? static_cast<score_t>((1.0f - alpha) * weight)
                                     : static_cast<score_t>(-alpha * weight);
      cuda_out_gradients[data_index] = g;
      cuda_out_hessians[data_index] = weight;
      if (FUSE_MINMAX) {
        g_min = g;
        g_max = g;
        h_min = weight;
        h_max = weight;
      }
    }
  }
  if (FUSE_MINMAX) {
    if (!USE_WEIGHT) {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      ReduceBlockGradMinMaxConstHess(g_min, g_max, 1.0f, s_gmin, s_gmax,
                                     out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                     static_cast<int>(blockIdx.x));
    } else {
      __shared__ score_t s_gmin[WARPSIZE];
      __shared__ score_t s_gmax[WARPSIZE];
      __shared__ score_t s_hmin[WARPSIZE];
      __shared__ score_t s_hmax[WARPSIZE];
      ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max, s_gmin, s_gmax, s_hmin, s_hmax,
                                out_grad_min, out_grad_max, out_hess_min, out_hess_max,
                                static_cast<int>(blockIdx.x));
    }
  }
}

template <bool USE_WEIGHT, bool WRITE_HESS, bool FUSE_MINMAX>
__global__ void GetGradientsChunk256Kernel_RegressionQuantile(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const data_size_t num_data, const double alpha,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  const int chunk = static_cast<int>(blockIdx.x);
  const int64_t chunk_start64 = static_cast<int64_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  const bool full_chunk = (static_cast<int64_t>(num_data) - chunk_start64) >= GET_GRADIENTS_BLOCK_SIZE_REGRESSION;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int k = 0; k < kChunk256RowsPerThread; ++k) {
    const int64_t idx64 = chunk_start64 + static_cast<int64_t>(k * kChunk256Threads + threadIdx.x);
    if (full_chunk || idx64 < num_data) {
      const data_size_t data_index = static_cast<data_size_t>(idx64);
      const double diff = cuda_scores[data_index] - static_cast<double>(cuda_labels[data_index]);
      if (!USE_WEIGHT) {
        const score_t g = diff >= 0.0f ? static_cast<score_t>(1.0f - alpha) : static_cast<score_t>(-alpha);
        cuda_out_gradients[data_index] = g;
        if (WRITE_HESS) {
          cuda_out_hessians[data_index] = 1.0f;
        }
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
        }
      } else {
        const score_t weight = static_cast<score_t>(cuda_weights[data_index]);
        const score_t g = diff >= 0.0f ? static_cast<score_t>((1.0f - alpha) * weight)
                                       : static_cast<score_t>(-alpha * weight);
        cuda_out_gradients[data_index] = g;
        cuda_out_hessians[data_index] = weight;
        if (FUSE_MINMAX) {
          g_min = SelectMin(g_min, g);
          g_max = SelectMax(g_max, g);
          h_min = SelectMin(h_min, weight);
          h_max = SelectMax(h_max, weight);
        }
      }
    }
  }
  if (FUSE_MINMAX) {
    ReduceChunk256GradHessMinMax<USE_WEIGHT>(
      g_min, g_max, h_min, h_max, 1.0f,
      out_grad_min, out_grad_max, out_hess_min, out_hess_max, chunk);
  }
}

void CUDARegressionQuantileloss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_RegressionQuantile<false, false, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsChunk256Kernel_RegressionQuantile<false, true, true><<<num_blocks, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsChunk256Kernel_RegressionQuantile<true, true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
    return;
  }
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsChunk256Kernel_RegressionQuantile<false, false, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    } else {
      GetGradientsChunk256Kernel_RegressionQuantile<false, true, false><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
    }
  } else {
    GetGradientsChunk256Kernel_RegressionQuantile<true, true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, nullptr, nullptr, nullptr, nullptr);
  }
}

template <bool USE_WEIGHT, bool WRITE_HESS>
__global__ void GetGradientsKernel_RegressionMAPE(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_label_weights,
    const label_t* cuda_weights, const data_size_t num_data,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    const double diff = cuda_scores[i] - static_cast<double>(cuda_labels[i]);
    const double sign = static_cast<double>((diff > 0.0) - (diff < 0.0));
    cuda_out_gradients[i] = static_cast<score_t>(sign * static_cast<double>(cuda_label_weights[i]));
    if (USE_WEIGHT) {
      cuda_out_hessians[i] = cuda_weights[i];
    } else if (WRITE_HESS) {
      cuda_out_hessians[i] = 1.0f;
    }
  }
}

void CUDARegressionMAPELoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (cuda_weights_ == nullptr) {
    if (SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_))) {
      GetGradientsKernel_RegressionMAPE<false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, cuda_label_weight_.RawData(), nullptr, num_data_, gradients, hessians);
    } else {
      GetGradientsKernel_RegressionMAPE<false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, cuda_label_weight_.RawData(), nullptr, num_data_, gradients, hessians);
    }
  } else {
    GetGradientsKernel_RegressionMAPE<true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_label_weight_.RawData(), cuda_weights_, num_data_, gradients, hessians);
  }
}

double CUDARegressionMAPELoss::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  static_assert(sizeof(double) >= sizeof(label_t), "cuda_residual_buffer_ must fit num_data_ label_t entries");
  PercentileGlobal<label_t, data_size_t, label_t, double, true, true>(
      cuda_labels_, cuda_label_weight_.RawData(), cuda_data_indices_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(), cuda_weights_prefix_sum_buffer_.RawData(),
      0.5, num_data_, cuda_percentile_result_.RawData(),
      reinterpret_cast<label_t*>(cuda_residual_buffer_.RawData()), cuda_weight_by_leaf_buffer_.RawData());
  label_t percentile_result = 0.0f;
  CopyFromCUDADeviceToHost<label_t>(&percentile_result, cuda_percentile_result_.RawData(), 1, __FILE__, __LINE__);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  return static_cast<double>(percentile_result);
}

void CUDARegressionMAPELoss::LaunchRenewTreeOutputCUDAKernel(
    const double* score, const data_size_t* data_indices_in_leaf, const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf, const int num_leaves, double* leaf_value) const {
  if (num_leaves <= 0) {
    return;
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLRenewTreeOutputQuantileCUDA(
        nccl_communicator_, score, cuda_labels_, cuda_label_weight_.RawDataReadOnly(),
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/true,
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        num_leaves, 0.5, leaf_value, 1, 0, nullptr, deterministic_,
        /*preserve_zero_row_leaves=*/true, std::max(0, nccl_gpu_rank_));
    return;
  }
#endif  // USE_NCCL
  RenewTreeOutputCUDAKernel_RegressionQuantile<true><<<num_leaves, GET_GRADIENTS_BLOCK_SIZE_REGRESSION / 4>>>(
      score,
      cuda_labels_,
      cuda_label_weight_.RawData(),
      cuda_residual_buffer_.RawData(),
      cuda_weight_by_leaf_buffer_.RawData(),
      cuda_weights_prefix_sum_.RawData(),
      data_indices_in_leaf,
      num_data_in_leaf,
      data_start_in_leaf,
      cuda_data_indices_buffer_.RawData(),
      leaf_value,
      0.5);
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_RegressionGamma(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    if (USE_WEIGHT) {
      const double w = static_cast<double>(cuda_weights[i]);
      if (w == 0.0) {
        cuda_out_gradients[i] = static_cast<score_t>(0.0);
        cuda_out_hessians[i] = static_cast<score_t>(0.0);
        return;
      }
      const double exp_score = exp(-cuda_scores[i]);
      const double label_exp = static_cast<double>(cuda_labels[i]) * exp_score;
      cuda_out_gradients[i] = static_cast<score_t>((1.0 - label_exp) * w);
      cuda_out_hessians[i] = static_cast<score_t>(label_exp * w);
    } else {
      const double exp_score = exp(-cuda_scores[i]);
      const double label_exp = static_cast<double>(cuda_labels[i]) * exp_score;
      cuda_out_gradients[i] = static_cast<score_t>(1.0 - label_exp);
      cuda_out_hessians[i] = static_cast<score_t>(label_exp);
    }
  }
}

void CUDARegressionGammaLoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_RegressionGamma<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
  } else {
    GetGradientsKernel_RegressionGamma<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians);
  }
}

const double* CUDARegressionGammaLoss::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  ConvertOutputCUDAKernel_Regression_Poisson<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(num_data, input, output);
  return output;
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_RegressionTweedie(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, const double rho,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    double w = 1.0;
    if (USE_WEIGHT) {
      w = static_cast<double>(cuda_weights[i]);
      if (w == 0.0) {
        cuda_out_gradients[i] = static_cast<score_t>(0.0);
        cuda_out_hessians[i] = static_cast<score_t>(0.0);
        return;
      }
    }
    const double s = cuda_scores[i];
    const double exp_2_score = exp((2.0 - rho) * s);
    const double y = static_cast<double>(cuda_labels[i]);
    double g = exp_2_score;
    double h = (2.0 - rho) * exp_2_score;
    if (y != 0.0) {
      const double exp_1_score = exp((1.0 - rho) * s);
      g -= y * exp_1_score;
      h -= y * (1.0 - rho) * exp_1_score;
    }
    if (USE_WEIGHT) {
      cuda_out_gradients[i] = static_cast<score_t>(g * w);
      cuda_out_hessians[i] = static_cast<score_t>(h * w);
    } else {
      cuda_out_gradients[i] = static_cast<score_t>(g);
      cuda_out_hessians[i] = static_cast<score_t>(h);
    }
  }
}

void CUDARegressionTweedieLoss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_RegressionTweedie<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, rho_, gradients, hessians);
  } else {
    GetGradientsKernel_RegressionTweedie<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, rho_, gradients, hessians);
  }
}

const double* CUDARegressionTweedieLoss::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  ConvertOutputCUDAKernel_Regression_Poisson<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(num_data, input, output);
  return output;
}

template <bool USE_WEIGHT>
__global__ void NegBinProfileMLEBlockReduceKernel(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, const double log_r, const double r,
    const double psi_r, const double psi1_r, double* block_out) {
  __shared__ double s_g[WARPSIZE];
  __shared__ double s_h[WARPSIZE];
  __shared__ double s_hf[WARPSIZE];
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  double gu = 0.0;
  double hu = 0.0;
  double hf = 0.0;
  if (i < num_data) {
    const double w = USE_WEIGHT ? static_cast<double>(cuda_weights[i]) : 1.0;
    if (w > 0.0) {
      const double y = static_cast<double>(cuda_labels[i]);
      const double m = DistClamp(cuda_scores[i], -80.0, 80.0);
      const double delta = m - log_r;
      double p, q, log_inv_p;
      if (delta >= 0.0) {
        const double e = exp(-delta);
        q = 1.0 / (1.0 + e);
        p = e * q;
        log_inv_p = delta + log1p(e);
      } else {
        const double e = exp(delta);
        p = 1.0 / (1.0 + e);
        q = e * p;
        log_inv_p = log1p(e);
      }
      const double g_i = r * (psi_r - DistDigamma(y + r) + log_inv_p + (y * p / r) - q);
      const double h_i = r * r * (psi1_r - DistTrigamma(y + r)) - r * q * q - y * p * p + g_i;
      const double hf_i = DistNegBinFisherLogR(exp(m), r, p, q);
      gu = w * g_i;
      hu = w * h_i;
      hf = w * hf_i;
    }
  }
  const double bg = ShuffleReduceSum<double>(gu, s_g, blockDim.x);
  const double bh = ShuffleReduceSum<double>(hu, s_h, blockDim.x);
  const double bhf = ShuffleReduceSum<double>(hf, s_hf, blockDim.x);
  if (threadIdx.x == 0) {
    block_out[blockIdx.x * 3 + 0] = bg;
    block_out[blockIdx.x * 3 + 1] = bh;
    block_out[blockIdx.x * 3 + 2] = bhf;
  }
}

__global__ void NegBinProfileMLEFinalReduceKernel(
    const double* block_buf, const int num_blocks, double* out) {
  __shared__ double s_g[WARPSIZE];
  __shared__ double s_h[WARPSIZE];
  __shared__ double s_hf[WARPSIZE];
  double tg = 0.0;
  double th = 0.0;
  double thf = 0.0;
  for (int b = static_cast<int>(threadIdx.x); b < num_blocks; b += static_cast<int>(blockDim.x)) {
    tg += block_buf[b * 3 + 0];
    th += block_buf[b * 3 + 1];
    thf += block_buf[b * 3 + 2];
  }
  const double fg = ShuffleReduceSum<double>(tg, s_g, blockDim.x);
  const double fh = ShuffleReduceSum<double>(th, s_h, blockDim.x);
  const double fhf = ShuffleReduceSum<double>(thf, s_hf, blockDim.x);
  if (threadIdx.x == 0) {
    out[0] = fg;
    out[1] = fh;
    out[2] = fhf;
  }
}

double CUDARegressionNegBinLoss::EstimateProfileMLEDispersionCUDA(const double* score, double init_r) const {
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (cuda_mle_block_buf_.Size() < static_cast<size_t>(num_blocks) * 3) {
    cuda_mle_block_buf_.Resize(static_cast<size_t>(num_blocks) * 3);
  }
  if (cuda_mle_out_.Size() < 3) {
    cuda_mle_out_.Resize(3);
  }
  double log_r = DistClamp(std::log(init_r > 0.0 ? init_r : 1.0), kMinLogDispersion, kMaxLogDispersion);
  double h_res[3] = {0.0, 0.0, 0.0};
  for (int step = 0; step < 8; ++step) {
    const double r = std::exp(log_r);
    const double psi_r = DistDigamma(r);
    const double psi1_r = DistTrigamma(r);
    if (num_data_ <= 0) {
      std::fill(h_res, h_res + 3, 0.0);  // a GPU without rows still takes part in the sum below
    } else if (cuda_weights_ == nullptr) {
      NegBinProfileMLEBlockReduceKernel<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, log_r, r, psi_r, psi1_r, cuda_mle_block_buf_.RawData());
    } else {
      NegBinProfileMLEBlockReduceKernel<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, cuda_weights_, num_data_, log_r, r, psi_r, psi1_r, cuda_mle_block_buf_.RawData());
    }
    if (num_data_ > 0 && num_blocks == 1) {
      CopyFromCUDADeviceToHost<double>(h_res, cuda_mle_block_buf_.RawData(), 3, __FILE__, __LINE__);
    } else if (num_data_ > 0) {
      NegBinProfileMLEFinalReduceKernel<<<1, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          cuda_mle_block_buf_.RawData(), num_blocks, cuda_mle_out_.RawData());
      CopyFromCUDADeviceToHost<double>(h_res, cuda_mle_out_.RawData(), 3, __FILE__, __LINE__);
    }
    SumOverShards(h_res, 3);
    const double sum_g = h_res[0];
    const double sum_h = h_res[1];
    const double sum_hf = h_res[2];
    const double denom = (std::isfinite(sum_h) && sum_h >= 0.1 * sum_hf && sum_h > 1e-12)
                             ? sum_h
                             : (sum_hf > 1e-12 ? sum_hf : 1e-12);
    const double delta_u = DistClamp(sum_g / denom, -1.5, 1.5);
    const double next_log_r = DistClamp(log_r - delta_u, kMinLogDispersion, kMaxLogDispersion);
    if (std::fabs(next_log_r - log_r) < 1e-7) {
      log_r = next_log_r;
      break;
    }
    log_r = next_log_r;
  }
  return std::exp(log_r);
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_RegressionNegBin(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, const double r, const double log_r,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    double w = 1.0;
    if (USE_WEIGHT) {
      w = static_cast<double>(cuda_weights[i]);
      if (w == 0.0) {
        cuda_out_gradients[i] = static_cast<score_t>(0.0);
        cuda_out_hessians[i] = static_cast<score_t>(0.0);
        return;
      }
    }
    const double y = static_cast<double>(cuda_labels[i]);
    const double delta = cuda_scores[i] - log_r;
    double p, q;
    if (delta >= 0.0) {
      const double e = exp(-delta);
      q = 1.0 / (1.0 + e);
      p = e * q;
    } else {
      const double e = exp(delta);
      p = 1.0 / (1.0 + e);
      q = e * p;
    }
    const double g = r * q - p * y;
    const double h = p * q * (y + r);
    if (USE_WEIGHT) {
      const double hw = h * w;
      cuda_out_gradients[i] = static_cast<score_t>(g * w);
      cuda_out_hessians[i] = static_cast<score_t>(hw > 1e-16 * w ? hw : 1e-16 * w);
    } else {
      cuda_out_gradients[i] = static_cast<score_t>(g);
      cuda_out_hessians[i] = static_cast<score_t>(h > 1e-16 ? h : 1e-16);
    }
  }
}

void CUDARegressionNegBinLoss::LaunchGetGradientsKernel(
    const double* score, score_t* gradients, score_t* hessians) const {
  SyncInitialDispersion();
  double active_r = dispersion_;
  if (estimate_dispersion_ && iter_count_ > 0 && (iter_count_ % kDispersionUpdateInterval == 0)) {
    active_r = EstimateProfileMLEDispersionCUDA(score, dispersion_);
  }
  staged_dispersion_ = active_r;
  if (num_data_ <= 0) {
    return;
  }
  const double log_r = std::log(active_r);
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_RegressionNegBin<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, active_r, log_r, gradients, hessians);
  } else {
    GetGradientsKernel_RegressionNegBin<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, active_r, log_r, gradients, hessians);
  }
}

const double* CUDARegressionNegBinLoss::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  ConvertOutputCUDAKernel_Regression_Poisson<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(num_data, input, output);
  return output;
}

}  // namespace Falcata

#endif  // USE_CUDA
