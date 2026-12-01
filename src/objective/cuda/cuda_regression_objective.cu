/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_regression_objective.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../../treelearner/cuda/cuda_pdl_launch.hpp"

namespace Falcata {

static_assert(GET_GRADIENTS_BLOCK_SIZE_REGRESSION == ObjectiveFunction::CUDAPrecomputedGradMinMax::kBlockSize,
              "grad_minmax_fuse requires 1024-row blocks");

namespace {

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

constexpr bool kRegressionLeanScoreIsFloat = std::is_same<score_t, float>::value;
constexpr bool kRegressionLeanLabelIsFloat = std::is_same<label_t, float>::value;

__device__ __forceinline__ float RegressionLeanApproxFloat(const double v) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased <= 1023 - 127) {
    return 0.0f;
  }
  if (biased >= 1023 + 128) {
    return (bits >> 63) ? -INFINITY : INFINITY;
  }
  const unsigned int sign = static_cast<unsigned int>(bits >> 63) << 31;
  const unsigned int fbits = sign | (static_cast<unsigned int>(biased - 1023 + 127) << 23) |
                             static_cast<unsigned int>((bits >> 29) & 0x7fffffu);
  return __int_as_float(static_cast<int>(fbits));
}

// Round-to-nearest integer double -> float in float's normal range (relative error <= 2^-24); avoids F2F.F32.F64.
__device__ __forceinline__ float RegressionLeanApproxFloatRN(const double v) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased <= 1023 - 127) {
    return 0.0f;
  }
  if (biased >= 1023 + 127) {
    return (bits >> 63) ? -INFINITY : INFINITY;
  }
  const unsigned long long magnitude = (bits & 0x7fffffffffffffffull) + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits = (static_cast<unsigned int>(bits >> 63) << 31) |
                             (static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23));
  return __int_as_float(static_cast<int>(fbits));
}

// Exact float -> double for normal floats and +-0.0f only (not subnormals, NaN, or Inf); runs on the integer pipe.
__device__ __forceinline__ double RegressionLeanFloatToDouble(const float f) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if ((fbits & 0x7fffffffu) == 0) {
    return __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
  }
  const unsigned long long biased = ((fbits >> 23) & 0xffu) - 127 + 1023;  // NOLINT(runtime/int)
  return __longlong_as_double(static_cast<long long>(sign | (biased << 52) |  // NOLINT(runtime/int)
                                                     (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
}

// Exact float -> double on the integer pipe, returning false for subnormals, Inf, or NaN so the caller falls back.
__device__ __forceinline__ bool RegressionLeanFloatToDoubleChecked(const float f, double* out) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned int exp = (fbits >> 23) & 0xffu;
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if (exp == 0) {
    if ((fbits & 0x7fffffu) != 0) {
      return false;
    }
    *out = __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
    return true;
  }
  if (exp == 0xffu) {
    return false;
  }
  const unsigned long long biased = static_cast<unsigned long long>(exp) + (1023 - 127);  // NOLINT(runtime/int)
  *out = __longlong_as_double(static_cast<long long>(  // NOLINT(runtime/int)
      sign | (biased << 52) | (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
  return true;
}

__device__ __forceinline__ bool RegressionLeanWideNormal(const double v) {
  const int biased = static_cast<int>((static_cast<unsigned long long>(__double_as_longlong(v)) >> 52) & 0x7ffu);  // NOLINT(runtime/int)
  return biased >= 64 && biased <= 2047 - 64;
}

__device__ __forceinline__ bool RegressionLeanSettledFloat(const double v, const float margin_ulps, float* out) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  const int low = static_cast<int>(bits & ((1ull << 29) - 1));
  const int dist = low >= (1 << 28) ? low - (1 << 28) : (1 << 28) - low;
  if (biased < 1023 - 125 || biased > 1023 + 126 || !(margin_ulps < static_cast<float>(1 << 27)) ||
      dist <= static_cast<int>(margin_ulps) + 1) {
    return false;
  }
  const unsigned long long magnitude = (bits & 0x7fffffffffffffffull) + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits = static_cast<unsigned int>(bits >> 63) << 31 |
                             (static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23));
  *out = __int_as_float(static_cast<int>(fbits));
  return true;
}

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
//   - RegressionLeanSettledFloat certifies that every double within the margin rounds to the exact same float,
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
    if (!RegressionLeanFloatToDoubleChecked(static_cast<float>(label), &label_d)) {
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
  const float d_f = RegressionLeanApproxFloatRN(denom);
  const double inv0 = RegressionLeanFloatToDouble(__frcp_rn(d_f));
  const double r0 = c * inv0;
  const double r = fma(fma(-denom, r0, c), inv0, r0);
  double g = r * diff;
  double h = r * r;
  if (USE_WEIGHT) {
    double weight_d;
    if (!RegressionLeanFloatToDoubleChecked(static_cast<float>(weight_raw), &weight_d) ||
        !RegressionLeanWideNormal(g) || !RegressionLeanWideNormal(h) ||
        !RegressionLeanWideNormal(weight_d)) {
      return false;
    }
    g = g * weight_d;
    h = h * weight_d;
  }
  float g_out, h_out;
  if (!RegressionLeanSettledFloat(g, 512.0f, &g_out) ||
      !RegressionLeanSettledFloat(h, 1024.0f, &h_out)) {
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

template <typename HOST_OBJECTIVE>
double CUDARegressionObjectiveInterface<HOST_OBJECTIVE>::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  double label_sum = 0.0f, weight_sum = 0.0f;
  if (this->cuda_weights_ == nullptr) {
    ShuffleReduceSumGlobal<label_t, double>(this->cuda_labels_,
      static_cast<size_t>(this->num_data_), cuda_block_buffer_.RawData());
    CopyFromCUDADeviceToHost<double>(&label_sum, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);
    weight_sum = static_cast<double>(this->num_data_);
  } else {
    ShuffleReduceDotProdGlobal<label_t, double>(this->cuda_labels_,
      this->cuda_weights_, static_cast<size_t>(this->num_data_), cuda_block_buffer_.RawData());
    CopyFromCUDADeviceToHost<double>(&label_sum, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);
    ShuffleReduceSumGlobal<label_t, double>(this->cuda_weights_,
      static_cast<size_t>(this->num_data_), cuda_block_buffer_.RawData());
    CopyFromCUDADeviceToHost<double>(&weight_sum, cuda_block_buffer_.RawData(), 1, __FILE__, __LINE__);
  }
  return label_sum / weight_sum;
}

template double CUDARegressionObjectiveInterface<RegressionL2loss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionL1loss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionHuberLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionFairLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionPoissonLoss>::LaunchCalcInitScoreKernel(const int class_id) const;
template double CUDARegressionObjectiveInterface<RegressionQuantileloss>::LaunchCalcInitScoreKernel(const int class_id) const;

__global__ void ConvertOutputCUDAKernel_Regression(const bool sqrt, const data_size_t num_data, const double* input, double* output) {
  const int data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (data_index < num_data) {
    if (sqrt) {
      const double sign = input[data_index] >= 0.0f ? 1 : -1;
      output[data_index] = sign * input[data_index] * input[data_index];
    } else {
      output[data_index] = input[data_index];
    }
  }
}

const double* CUDARegressionL2loss::LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const {
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  if (sqrt_) {
    ConvertOutputCUDAKernel_Regression<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(sqrt_, num_data, input, output);
    return output;
  } else {
    return input;
  }
}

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

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

void CUDARegressionL2loss::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training && num_data_ > 0;
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsKernel_RegressionL2<false, false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsKernel_RegressionL2<false, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsKernel_RegressionL2<true, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
#endif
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

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

void CUDAMultiRegressionL2::LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0 || num_target_ <= 0) {
    return;
  }
  const int num_blocks = MultiTargetRowBlocks(num_data_, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
  const dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(std::min(num_target_, 65535)));
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training;
  score_t* mm = fuse_minmax ? PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, num_target_)
                            : nullptr;
#if !defined(__HIP_PLATFORM_AMD__)
  if (fuse_minmax) {
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(
        hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, false, true><<<grid, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, mm, num_blocks);
      } else {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, true, true><<<grid, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, mm, num_blocks);
      }
    } else {
      GetGradientsChunk256Kernel_MultiRegressionL2<true, true, true><<<grid, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, num_target_, gradients, hessians, mm, num_blocks);
    }
  } else {
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(
        hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_));
      if (skip_hess) {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, false, false><<<grid, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, nullptr, 0);
      } else {
        GetGradientsChunk256Kernel_MultiRegressionL2<false, true, false><<<grid, kChunk256Threads>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, nullptr, 0);
      }
    } else {
      GetGradientsChunk256Kernel_MultiRegressionL2<true, true, false><<<grid, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, num_target_, gradients, hessians, nullptr, 0);
    }
  }
#else
  if (fuse_minmax) {
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(
        hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_));
      if (skip_hess) {
        GetGradientsKernel_MultiRegressionL2<false, false, true><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, mm, num_blocks);
      } else {
        GetGradientsKernel_MultiRegressionL2<false, true, true><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians, mm, num_blocks);
      }
    } else {
      GetGradientsKernel_MultiRegressionL2<true, true, true><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, num_target_, gradients, hessians, mm, num_blocks);
    }
  } else {
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(
        hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_));
      if (skip_hess) {
        GetGradientsKernel_MultiRegressionL2<false, false, false><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians);
      } else {
        GetGradientsKernel_MultiRegressionL2<false, true, false><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, num_target_, gradients, hessians);
      }
    } else {
      GetGradientsKernel_MultiRegressionL2<true, true, false><<<grid, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, num_target_, gradients, hessians);
    }
  }
#endif
}


double CUDARegressionL1loss::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  const double alpha = 0.5f;
  if (cuda_weights_ == nullptr) {
    PercentileGlobal<label_t, data_size_t, label_t, double, false, false>(
      cuda_labels_, nullptr, cuda_data_indices_buffer_.RawData(), nullptr, nullptr, alpha, num_data_, cuda_percentile_result_.RawData());
  } else {
    PercentileGlobal<label_t, data_size_t, label_t, double, true, true>(
      cuda_labels_, cuda_weights_, cuda_data_indices_buffer_.RawData(), cuda_weights_prefix_sum_.RawData(),
      cuda_weights_prefix_sum_buffer_.RawData(), alpha, num_data_, cuda_percentile_result_.RawData());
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

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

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
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsKernel_RegressionL1<false, false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsKernel_RegressionL1<false, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsKernel_RegressionL1<true, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsKernel_RegressionL1<false, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
    } else {
      GetGradientsKernel_RegressionL1<false, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
    }
  } else {
    GetGradientsKernel_RegressionL1<true, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians);
  }
#endif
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
  data_size_t* data_indices_buffer_pointer = data_indices_buffer + data_start;
  const label_t* weight_by_leaf_pointer = weight_by_leaf + data_start;
  double* weight_prefix_sum_buffer_pointer = weight_prefix_sum_buffer + data_start;
  const double* residual_buffer_pointer = residual_buffer + data_start;
  const double alpha = 0.5f;
  for (data_size_t inner_data_index = data_start + static_cast<data_size_t>(threadIdx.x);
    inner_data_index < data_start + num_data; inner_data_index += static_cast<data_size_t>(blockDim.x)) {
    const data_size_t data_index = data_indices_in_leaf[inner_data_index];
    const label_t data_label = label[data_index];
    const double data_score = score[data_index];
    residual_buffer[inner_data_index] = static_cast<double>(data_label) - data_score;
    if (USE_WEIGHT) {
      weight_by_leaf[inner_data_index] = weight[data_index];
    }
  }
  __syncthreads();
  const double renew_leaf_value = PercentileDevice<double, data_size_t, label_t, double, USE_WEIGHT, USE_WEIGHT>(
    residual_buffer_pointer, weight_by_leaf_pointer, data_indices_buffer_pointer,
    weight_prefix_sum_buffer_pointer, alpha, num_data);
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
  SynchronizeCUDADevice(__FILE__, __LINE__);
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

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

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
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsKernel_Huber<false, false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsKernel_Huber<false, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsKernel_Huber<true, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsKernel_Huber<false, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians);
    } else {
      GetGradientsKernel_Huber<false, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians);
    }
  } else {
    GetGradientsKernel_Huber<true, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians);
  }
#endif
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
    if (kRegressionLeanScoreIsFloat && lean) {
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

#if !defined(__HIP_PLATFORM_AMD__)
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
      if (kRegressionLeanScoreIsFloat && lean) {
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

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
#if !defined(__HIP_PLATFORM_AMD__)
    if (cuda_weights_ == nullptr) {
      GetGradientsChunk256Kernel_Fair<false, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsChunk256Kernel_Fair<true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
#else
    if (cuda_weights_ == nullptr) {
      GetGradientsKernel_Fair<false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsKernel_Fair<true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
  if (cuda_weights_ == nullptr) {
    GetGradientsChunk256Kernel_Fair<false, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  } else {
    GetGradientsChunk256Kernel_Fair<true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  }
#else
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_Fair<false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, nullptr, num_data_, c_, gradients, hessians, lean);
  } else {
    GetGradientsKernel_Fair<true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, c_, gradients, hessians, lean);
  }
#endif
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
  if (label_sum == 0.0f) {
    Log::Fatal("[%s]: sum of labels is zero", GetName());
  }
}

namespace {

__device__ const double kPoissonLeanExp2Table[64] = {  // 2^(j/64), j = 0..63, rounded to nearest double
  0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
  0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
  0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
  0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
  0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
  0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
  0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
  0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
  0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
  0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
  0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
  0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
  0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
  0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
  0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
  0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0
};

// cuda_plan key gradient_fp64_lean for Poisson regression: Cody-Waite range reduction + FP32 tail / FP64 Horner exp(x)
// (~6 FP64 ops vs libdevice exp's ~25), relative error < 2^-46.5 (total vs libdevice exp < 2^-46 = 128 double ULPs of
// exp_score). Gradient cancellation in (exp_score - label) amplifies error by exp_score / |exp_score - label|; the
// settled-float check guarantees every double within a >2x safety margin rounds to the exact same float as the
// original double path, otherwise falling back to libdevice exp. Compiled out under SCORE_T_USE_DOUBLE.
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
    if (!RegressionLeanFloatToDoubleChecked(static_cast<float>(label_raw), &label)) {
      return false;
    }
  } else {
    label = static_cast<double>(label_raw);
  }
  const float kf = rintf(RegressionLeanApproxFloat(score) * 92.3324826168936f);  // 64 / ln2
  const int k = static_cast<int>(kf);
  const double kd = RegressionLeanFloatToDouble(kf);
  double r = fma(-kd, 0x1.62e42fefa39efp-7, score);  // ln2/64, high and low parts
  r = fma(-kd, 0x1.abc9e3b39803fp-62, r);
  const float rf = RegressionLeanApproxFloat(r);
  float t = 1.38888888888888889e-03f;  // 1/6!
  t = fmaf(t, rf, 8.33333333333333333e-03f);  // 1/5!
  t = fmaf(t, rf, 4.16666666666666667e-02f);  // 1/4!
  t = fmaf(t, rf, 1.66666666666666667e-01f);  // 1/3!
  double p = fma(RegressionLeanFloatToDouble(t), r, 0.5);
  p = fma(p, r, 1.0);
  p = fma(p, r, 1.0);
  const double scaled = p * kPoissonLeanExp2Table[k & 63];
  const unsigned long long e_bits =  // NOLINT(runtime/int)
      static_cast<unsigned long long>(__double_as_longlong(scaled)) +  // NOLINT(runtime/int)
      (static_cast<unsigned long long>(static_cast<long long>(k >> 6)) << 52);  // NOLINT(runtime/int)
  const double e = __longlong_as_double(static_cast<long long>(e_bits));  // NOLINT(runtime/int)
  const double g_raw = e - label;
  double g = g_raw;
  double h = e * exp_max_delta_step;
  if (USE_WEIGHT) {
    double sample_weight;
    if (!RegressionLeanFloatToDoubleChecked(static_cast<float>(weight_raw), &sample_weight) ||
        !RegressionLeanWideNormal(g_raw) || !RegressionLeanWideNormal(h) ||
        !RegressionLeanWideNormal(sample_weight)) {
      return false;
    }
    g = g * sample_weight;
    h = h * sample_weight;
  }
  const float abs_g_raw_f = RegressionLeanApproxFloat(fabs(g_raw));
  if (!(abs_g_raw_f > 0.0f)) {
    return false;
  }
  const float g_ratio = RegressionLeanApproxFloat(e) / abs_g_raw_f;
  float g_out, h_out;
  if (!RegressionLeanSettledFloat(g, 256.0f * g_ratio + 16.0f, &g_out) ||
      !RegressionLeanSettledFloat(h, 256.0f + 16.0f, &h_out)) {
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
    if (kRegressionLeanScoreIsFloat && lean) {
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

#if !defined(__HIP_PLATFORM_AMD__)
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
      if (kRegressionLeanScoreIsFloat && lean) {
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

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
#if !defined(__HIP_PLATFORM_AMD__)
    if (cuda_weights_ == nullptr) {
      GetGradientsChunk256Kernel_Poisson<false, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsChunk256Kernel_Poisson<true, true><<<num_blocks, kChunk256Threads>>>(
        score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
#else
    if (cuda_weights_ == nullptr) {
      GetGradientsKernel_Poisson<false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    } else {
      GetGradientsKernel_Poisson<true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean, g_min, g_max, h_min, h_max);
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
  if (cuda_weights_ == nullptr) {
    GetGradientsChunk256Kernel_Poisson<false, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  } else {
    GetGradientsChunk256Kernel_Poisson<true, false><<<num_blocks, kChunk256Threads>>>(
      score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean, nullptr, nullptr, nullptr, nullptr);
  }
#else
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_Poisson<false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, nullptr, num_data_, exp_max_delta_step_, gradients, hessians, lean);
  } else {
    GetGradientsKernel_Poisson<true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, exp_max_delta_step_, gradients, hessians, lean);
  }
#endif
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
    PercentileGlobal<label_t, data_size_t, label_t, double, true, true>(
      cuda_labels_, cuda_weights_, cuda_data_indices_buffer_.RawData(), cuda_weights_prefix_sum_.RawData(),
      cuda_weights_prefix_sum_buffer_.RawData(), alpha_, num_data_, cuda_percentile_result_.RawData());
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
  data_size_t* data_indices_buffer_pointer = data_indices_buffer + data_start;
  const label_t* weight_by_leaf_pointer = weight_by_leaf + data_start;
  double* weight_prefix_sum_buffer_pointer = weight_prefix_sum_buffer + data_start;
  const double* residual_buffer_pointer = residual_buffer + data_start;
  for (data_size_t inner_data_index = data_start + static_cast<data_size_t>(threadIdx.x); inner_data_index < data_start + num_data; inner_data_index += static_cast<data_size_t>(blockDim.x)) {
    const data_size_t data_index = data_indices_in_leaf[inner_data_index];
    const label_t data_label = label[data_index];
    const double data_score = score[data_index];
    residual_buffer[inner_data_index] = static_cast<double>(data_label) - data_score;
    if (USE_WEIGHT) {
      weight_by_leaf[inner_data_index] = weight[data_index];
    }
  }
  __syncthreads();
  const double renew_leaf_value = PercentileDevice<double, data_size_t, label_t, double, USE_WEIGHT, USE_WEIGHT>(
    residual_buffer_pointer, weight_by_leaf_pointer, data_indices_buffer_pointer,
    weight_prefix_sum_buffer_pointer, alpha, num_data);
  if (threadIdx.x == 0) {
    leaf_value[leaf_index] = renew_leaf_value;
  }
}

void CUDARegressionQuantileloss::LaunchRenewTreeOutputCUDAKernel(
  const double* score, const data_size_t* data_indices_in_leaf, const data_size_t* num_data_in_leaf,
  const data_size_t* data_start_in_leaf, const int num_leaves, double* leaf_value) const {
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
  SynchronizeCUDADevice(__FILE__, __LINE__);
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

#if !defined(__HIP_PLATFORM_AMD__)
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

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
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
    if (cuda_weights_ == nullptr) {
      const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
      if (skip_hess) {
        GetGradientsKernel_RegressionQuantile<false, false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      } else {
        GetGradientsKernel_RegressionQuantile<false, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
          score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
      }
    } else {
      GetGradientsKernel_RegressionQuantile<true, true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians, g_min, g_max, h_min, h_max);
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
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
#else
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = SkipConstantHessianWrite(hessians, static_cast<size_t>(num_data_));
    if (skip_hess) {
      GetGradientsKernel_RegressionQuantile<false, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians);
    } else {
      GetGradientsKernel_RegressionQuantile<false, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
        score, cuda_labels_, nullptr, num_data_, alpha_, gradients, hessians);
    }
  } else {
    GetGradientsKernel_RegressionQuantile<true, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_REGRESSION>>>(
      score, cuda_labels_, cuda_weights_, num_data_, alpha_, gradients, hessians);
  }
#endif
}

}  // namespace Falcata

#endif  // USE_CUDA
