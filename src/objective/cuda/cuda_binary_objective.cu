/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_binary_objective.hpp"

#include "../../treelearner/cuda/cuda_pdl_launch.hpp"
#include "cuda_lean_fp64.cuh"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cfloat>
#include <type_traits>

namespace Falcata {

static_assert(GET_GRADIENTS_BLOCK_SIZE_BINARY == ObjectiveFunction::CUDAPrecomputedGradMinMax::kBlockSize,
              "grad_minmax_fuse requires 1024-row blocks");

// The label (and weight) sums of the init score: each block's partial sum goes to its own slot of block_sums
// (labels in [0, num_blocks), weights in [num_blocks, 2 * num_blocks)), and BoostFromScoreKernel_Sum_BinaryLogloss
// adds the slots in block order. (The blocks used to atomicAdd their partials into one double, in whatever order they
// finished: with weights whose sums are not exact in double, e.g. exp(U(-20, 20)), the init score, and with it the
// whole model, changed from run to run. Block order is one of the orders the atomics could take, so every exact sum
// -- labels, unweighted counts, weights of a few binades -- is unchanged.)
template <bool USE_WEIGHT>
__global__ void BoostFromScoreKernel_1_BinaryLogloss(const label_t* cuda_labels, const data_size_t num_data,
                                                     double* block_sums, const label_t* cuda_weights) {
  __shared__ double shared_buffer[WARPSIZE];
  const uint32_t mask = 0xffffffff;
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t num_warp = blockDim.x / warpSize;
  const data_size_t index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  double label_value = 0.0;
  double weight_value = 0.0;
  if (index < num_data) {
    if (USE_WEIGHT) {
      const label_t cuda_label = cuda_labels[index];
      const double sample_weight = cuda_weights[index];
      const label_t label = cuda_label > 0 ? 1 : 0;
      label_value = label * sample_weight;
      weight_value = sample_weight;
    } else {
      const label_t cuda_label = cuda_labels[index];
      label_value = cuda_label > 0 ? 1 : 0;
    }
  }
  for (uint32_t offset = warpSize / 2; offset >= 1; offset >>= 1) {
    label_value += __shfl_down_sync(mask, label_value, offset);
  }
  if (warpLane == 0) {
    shared_buffer[warpID] = label_value;
  }
  __syncthreads();
  if (warpID == 0) {
    label_value = (warpLane < num_warp ? shared_buffer[warpLane] : 0);
    for (uint32_t offset = warpSize / 2; offset >= 1; offset >>= 1) {
      label_value += __shfl_down_sync(mask, label_value, offset);
    }
  }
  __syncthreads();
  if (USE_WEIGHT) {
    for (uint32_t offset = warpSize / 2; offset >= 1; offset >>= 1) {
      weight_value += __shfl_down_sync(mask, weight_value, offset);
    }
    if (warpLane == 0) {
      shared_buffer[warpID] = weight_value;
    }
    __syncthreads();
    if (warpID == 0) {
      weight_value = (warpLane < num_warp ? shared_buffer[warpLane] : 0);
      for (uint32_t offset = warpSize / 2; offset >= 1; offset >>= 1) {
        weight_value += __shfl_down_sync(mask, weight_value, offset);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_sums[blockIdx.x] = label_value;
    if (USE_WEIGHT) {
      block_sums[gridDim.x + blockIdx.x] = weight_value;
    }
  }
}

// one thread: the block partials added in block order, from 0.0 like the atomics they replace
template <bool USE_WEIGHT>
__global__ void BoostFromScoreKernel_Sum_BinaryLogloss(const double* block_sums, const int num_blocks,
                                                       double* out_cuda_sum_labels, double* out_cuda_sum_weights) {
  double suml = 0.0;
  double sumw = 0.0;
  for (int b = 0; b < num_blocks; ++b) {
    suml += block_sums[b];
    if (USE_WEIGHT) {
      sumw += block_sums[num_blocks + b];
    }
  }
  *out_cuda_sum_labels = suml;
  if (USE_WEIGHT) {
    *out_cuda_sum_weights = sumw;
  }
}

template <bool USE_WEIGHT>
__global__ void BoostFromScoreKernel_2_BinaryLogloss(double* out_cuda_sum_labels, double* out_cuda_sum_weights,
                                                     const data_size_t num_data, const double sigmoid) {
  const double suml = *out_cuda_sum_labels;
  const double sumw = USE_WEIGHT ? *out_cuda_sum_weights : static_cast<double>(num_data);
  double pavg = suml / sumw;
  pavg = min(pavg, 1.0 - kEpsilon);
  pavg = max(pavg, kEpsilon);
  const double init_score = log(pavg / (1.0f - pavg)) / sigmoid;
  *out_cuda_sum_weights = pavg;
  *out_cuda_sum_labels = init_score;
}

double CUDABinaryLogloss::LaunchCalcInitScoreKernel(const int /*class_id*/) const {
  const int num_blocks = (num_data_ + CALC_INIT_SCORE_BLOCK_SIZE_BINARY - 1) / CALC_INIT_SCORE_BLOCK_SIZE_BINARY;
  CHECK_GE(cuda_init_block_sums_.Size(), 2 * static_cast<size_t>(num_blocks));
  if (cuda_weights_ == nullptr) {
    BoostFromScoreKernel_1_BinaryLogloss<false><<<num_blocks, CALC_INIT_SCORE_BLOCK_SIZE_BINARY>>>
      (cuda_label_, num_data_, cuda_init_block_sums_.RawData(), cuda_weights_);
    BoostFromScoreKernel_Sum_BinaryLogloss<false><<<1, 1>>>(cuda_init_block_sums_.RawData(), num_blocks,
                                                            cuda_boost_from_score_.RawData(),
                                                            cuda_sum_weights_.RawData());
  } else {
    BoostFromScoreKernel_1_BinaryLogloss<true><<<num_blocks, CALC_INIT_SCORE_BLOCK_SIZE_BINARY>>>
      (cuda_label_, num_data_, cuda_init_block_sums_.RawData(), cuda_weights_);
    BoostFromScoreKernel_Sum_BinaryLogloss<true><<<1, 1>>>(cuda_init_block_sums_.RawData(), num_blocks,
                                                           cuda_boost_from_score_.RawData(),
                                                           cuda_sum_weights_.RawData());
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  if (focal_gamma_ > 0.0 || focal_alpha_ >= 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0) {
    double suml = 0.0;
    double sumw = static_cast<double>(num_data_);
    if (nccl_communicator_ != nullptr) {
      NCCLAllReduce<double>(cuda_boost_from_score_.RawData(), cuda_boost_from_score_.RawData(), 1, ncclFloat64, ncclSum, nccl_communicator_);
      if (cuda_weights_ == nullptr) {
        sumw = static_cast<double>(NCCLAllReduce<data_size_t>(num_data_, ncclInt32, ncclSum, nccl_communicator_));
      } else {
        NCCLAllReduce<double>(cuda_sum_weights_.RawData(), cuda_sum_weights_.RawData(), 1, ncclFloat64, ncclSum, nccl_communicator_);
      }
    }
    CopyFromCUDADeviceToHost<double>(&suml, cuda_boost_from_score_.RawData(), 1, __FILE__, __LINE__);
    if (cuda_weights_ != nullptr) {
      CopyFromCUDADeviceToHost<double>(&sumw, cuda_sum_weights_.RawData(), 1, __FILE__, __LINE__);
    }
    double pavg = suml / sumw;
    pavg = std::min(pavg, 1.0 - kEpsilon);
    pavg = std::max<double>(pavg, kEpsilon);
    const double init_score = SolveAsymmetricInitScore(
        pavg, 1.0 - pavg, label_weights_[1], label_weights_[0], sigmoid_,
        focal_gamma_, asl_gamma_neg_, binary_pos_margin_);
    Log::Info("[%s:%s]: pavg=%f -> initscore=%f", GetName(), "BoostFromScore", pavg, init_score);
    return init_score;
  }
  if (cuda_weights_ == nullptr) {
    if (nccl_communicator_ == nullptr) {
      BoostFromScoreKernel_2_BinaryLogloss<false><<<1, 1>>>(cuda_boost_from_score_.RawData(), cuda_sum_weights_.RawData(), num_data_, sigmoid_);
    } else {
      NCCLAllReduce<double>(cuda_boost_from_score_.RawData(), cuda_boost_from_score_.RawData(), 1, ncclFloat64, ncclSum, nccl_communicator_);
      const data_size_t global_num_data = NCCLAllReduce<data_size_t>(num_data_, ncclInt32, ncclSum, nccl_communicator_);
      BoostFromScoreKernel_2_BinaryLogloss<false><<<1, 1>>>(cuda_boost_from_score_.RawData(), cuda_sum_weights_.RawData(), global_num_data, sigmoid_);
    }
  } else {
    if (nccl_communicator_ == nullptr) {
      BoostFromScoreKernel_2_BinaryLogloss<true><<<1, 1>>>(cuda_boost_from_score_.RawData(), cuda_sum_weights_.RawData(), num_data_, sigmoid_);
    } else {
      NCCLAllReduce<double>(cuda_boost_from_score_.RawData(), cuda_boost_from_score_.RawData(), 1, ncclFloat64, ncclSum, nccl_communicator_);
      NCCLAllReduce<double>(cuda_sum_weights_.RawData(), cuda_sum_weights_.RawData(), 1, ncclFloat64, ncclSum, nccl_communicator_);
      BoostFromScoreKernel_2_BinaryLogloss<true><<<1, 1>>>(cuda_boost_from_score_.RawData(), cuda_sum_weights_.RawData(), num_data_, sigmoid_);
    }
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  double boost_from_score = 0.0f;
  CopyFromCUDADeviceToHost<double>(&boost_from_score, cuda_boost_from_score_.RawData(), 1, __FILE__, __LINE__);
  double pavg = 0.0f;
  CopyFromCUDADeviceToHost<double>(&pavg, cuda_sum_weights_.RawData(), 1, __FILE__, __LINE__);
  // for some test cases in test_utilities.py which check the log output
  Log::Info("[%s:%s]: pavg=%f -> initscore=%f",  GetName(), "BoostFromScore", pavg, boost_from_score);
  return boost_from_score;
}

// cuda_plan key gradient_fp64_lean: zero-FP64 double-float (hi + lo, ~48 bits via strict round-to-nearest FP32 FMA)
// evaluation of the logloss response and hessian, stored only where every real value within the certified error bound
// rounds to the exact same IEEE-754 float as the original double expression. Eliminates the FP64 pipe bottleneck on
// 1/32- and 1/64-rate FP64 GPUs (sm_75/86/89/120).
//
// Certified error bounds for |x| <= 60, sigmoid in [2^-16, 2^16], all intermediate DF values in LeanDFInSafeRange
// ([2^-60, 2^97), ensuring every intermediate product, residual, and error bound stays strictly normal even under
// --ftz=true):
//   - LeanDoubleToDF (unnormalized |lo| <= ulp(hi)): <= 2^-48 relative; x = LeanDFMul(ls, score_df): < 2^-44.7
//     relative (absolute error < 2^-44.7 * |x|).
//   - LeanExpDF(x): < 2^-43.3 + 2^-44.5 * |x| relative (512-entry table < 2^-49.0, 3-part ln2/512 reduction,
//     fp32 r^2*(0.5 + r/6)); d = 1 + e and one DF Newton step from __frcp_rn(d.hi) (q = (-ls)/d):
//     < 2^-43.1 + 2^-44.3 * |x| relative vs original double (libdevice exp 1 ulp + rounded add & div).
//   - Optional label_weight and sample_weight multiplies keep total response error < 2^-42.7 + 2^-44.0 * |x|,
//     certified with >3x slack by eps_q = 2^-41 + 2^-43 * |x|.
//   - Hessian a * (sigmoid - a) (* weights) amplifies a's error by sigmoid / gap: certified by
//     eps_h = 1.05 * eps_q * (sig.hi / gap.hi) + 2^-41.
// Returns false (caller invokes BinaryLoglossExactFallback) whenever any range or LeanSettledDF certificate fails.
// Compiled out when SCORE_T_USE_DOUBLE (kLeanScoreIsFloat == false).
template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT>
__device__ __forceinline__ bool BinaryLoglossLean(const double score, const bool is_pos, const LeanDF sig_df,
                                                  const bool sig_ok, const double label_weight,
                                                  const label_t sample_weight_raw, float* out_gradient,
                                                  float* out_hessian) {
  if (!sig_ok) {
    return false;
  }
  LeanDF score_df;
  if (!LeanDoubleToDF(score, &score_df)) {
    return false;
  }
  const LeanDF ls = is_pos ? sig_df : LeanDF{-sig_df.hi, -sig_df.lo};
  const LeanDF x = (sig_df.hi == 1.0f && sig_df.lo == 0.0f)
                       ? (is_pos ? score_df : LeanDF{-score_df.hi, -score_df.lo})
                       : LeanDFMul(ls, score_df);
  const float ax = fabsf(x.hi);
  if (!(ax <= 60.0f)) {  // NaN fails
    return false;
  }
  const LeanDF e = LeanExpDF(x);
  const LeanDF d_s = LeanTwoSum(1.0f, e.hi);
  const LeanDF d = LeanQuickTwoSum(d_s.hi, __fadd_rn(d_s.lo, e.lo));
  const float inv0 = __frcp_rn(d.hi);  // IEEE round-to-nearest: the bound's premise
  const LeanDF num = {-ls.hi, -ls.lo};
  const float q0 = __fmul_rn(num.hi, inv0);
  if (!LeanDFInSafeRange(q0)) {
    return false;
  }
  const LeanDF dq0 = LeanDFMulF(d, q0);
  const LeanDF res = LeanDFSub(num, dq0);
  const float dq = __fmul_rn(res.hi, inv0);
  const LeanDF q = LeanTwoSum(q0, dq);
  const unsigned int q_sign = static_cast<unsigned int>(__float_as_int(q.hi)) & 0x80000000u;
  const LeanDF a = {fabsf(q.hi), q_sign ? -q.lo : q.lo};
  const LeanDF gap = LeanDFSub(sig_df, a);
  if (!(gap.hi > 0.0f) || !LeanDFInSafeRange(gap.hi)) {
    return false;
  }
  LeanDF g = q;
  LeanDF h = LeanDFMul(a, gap);
  if (!LeanDFInSafeRange(g.hi) || !LeanDFInSafeRange(h.hi)) {
    return false;
  }
  if (USE_LABEL_WEIGHT) {
    LeanDF lw_df;
    if (!LeanDoubleToDF(label_weight, &lw_df) || !LeanDFInSafeRange(lw_df.hi)) {
      return false;
    }
    g = LeanDFMul(g, lw_df);
    h = LeanDFMul(h, lw_df);
    if (!LeanDFInSafeRange(g.hi) || !LeanDFInSafeRange(h.hi)) {
      return false;
    }
  }
  if (USE_WEIGHT) {
    if constexpr (std::is_same<label_t, float>::value) {
      const float sw_f = sample_weight_raw;
      if (!LeanDFInSafeRange(sw_f)) {
        return false;
      }
      g = LeanDFMulF(g, sw_f);
      h = LeanDFMulF(h, sw_f);
    } else {
      LeanDF sw_df;
      if (!LeanDoubleToDF(static_cast<double>(sample_weight_raw), &sw_df) || !LeanDFInSafeRange(sw_df.hi)) {
        return false;
      }
      g = LeanDFMul(g, sw_df);
      h = LeanDFMul(h, sw_df);
    }
    if (!LeanDFInSafeRange(g.hi) || !LeanDFInSafeRange(h.hi)) {
      return false;
    }
  }
  const float eps_q = __fmaf_rn(0x1.0p-43f, ax, 0x1.0p-41f);
  const float ratio = __fmul_rn(sig_df.hi, __frcp_rn(gap.hi));
  const float eps_h = __fmaf_rn(__fmul_rn(1.05f, eps_q), ratio, 0x1.0p-41f);
  float g_out, h_out;
  if (!LeanSettledDF(g, eps_q, &g_out) || !LeanSettledDF(h, eps_h, &h_out)) {
    return false;
  }
  *out_gradient = g_out;
  *out_hessian = h_out;
  return true;
}

struct BinaryGradHessPair {
  score_t grad;
  score_t hess;
};

template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT>
__device__ __noinline__ BinaryGradHessPair BinaryLoglossExactFallback(
    const double score, const int is_pos, const double sigmoid,
    const double* cuda_label_weights, const label_t sample_weight_raw) {
  const int label = is_pos ? 1 : -1;
  const double response = -label * sigmoid / (1.0f + exp(label * sigmoid * score));
  const double abs_response = fabs(response);
  if (!USE_WEIGHT) {
    if (USE_LABEL_WEIGHT) {
      // label_weights is indexed {0,1} like the CPU's label_weights_[is_pos];
      // indexing it with label {-1,+1} read one double BEFORE the allocation
      // for every negative sample (is_unbalance /
      // scale_pos_weight on device=cuda trained garbage, AUC 0.500 on fraud)
      const double label_weight = cuda_label_weights[is_pos];
      return {static_cast<score_t>(response * label_weight),
              static_cast<score_t>(abs_response * (sigmoid - abs_response) * label_weight)};
    } else {
      return {static_cast<score_t>(response),
              static_cast<score_t>(abs_response * (sigmoid - abs_response))};
    }
  } else {
    const double sample_weight = sample_weight_raw;
    if (USE_LABEL_WEIGHT) {
      const double label_weight = cuda_label_weights[is_pos];
      return {static_cast<score_t>(response * label_weight * sample_weight),
              static_cast<score_t>(abs_response * (sigmoid - abs_response) * label_weight * sample_weight)};
    } else {
      return {static_cast<score_t>(response * sample_weight),
              static_cast<score_t>(abs_response * (sigmoid - abs_response) * sample_weight)};
    }
  }
}

template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT, bool FUSE_MINMAX = false>
__global__ void GetGradientsKernel_BinaryLogloss(const double* cuda_scores, const label_t* cuda_labels,
  const double* cuda_label_weights, const label_t* cuda_weights,
  const double sigmoid, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min = nullptr, score_t* out_grad_max = nullptr,
  score_t* out_hess_min = nullptr, score_t* out_hess_max = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(blockDim.x * blockIdx.x + threadIdx.x);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  if (data_index < num_data) {
    const label_t cuda_label = static_cast<int>(cuda_labels[data_index]);
    const int is_pos = cuda_label > 0 ? 1 : 0;
    const double score = cuda_scores[data_index];
    const label_t sample_weight_raw = USE_WEIGHT ? cuda_weights[data_index] : static_cast<label_t>(1.0f);
    score_t grad_val = 0.0f;
    score_t hess_val = 0.0f;
    bool computed = false;
    if (kLeanScoreIsFloat && lean) {
      LeanDF sig_df{0.0f, 0.0f};
      const bool sig_ok = LeanDoubleToDF(sigmoid, &sig_df) &&
                          (sig_df.hi >= 0x1.0p-16f && sig_df.hi <= 0x1.0p+16f);
      float lean_gradient, lean_hessian;
      const double lean_label_weight = USE_LABEL_WEIGHT ? cuda_label_weights[is_pos] : 1.0;
      if (BinaryLoglossLean<USE_LABEL_WEIGHT, USE_WEIGHT>(score, is_pos != 0, sig_df, sig_ok,
                                                          lean_label_weight, sample_weight_raw,
                                                          &lean_gradient, &lean_hessian)) {
        grad_val = lean_gradient;
        hess_val = lean_hessian;
        computed = true;
      }
    }
    if (!computed) {
      const BinaryGradHessPair exact = BinaryLoglossExactFallback<USE_LABEL_WEIGHT, USE_WEIGHT>(
          score, is_pos, sigmoid, cuda_label_weights, sample_weight_raw);
      grad_val = exact.grad;
      hess_val = exact.hess;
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

#define GetGradientsKernel_BinaryLogloss_ARGS \
  scores, \
  cuda_label_, \
  cuda_label_weights_.RawData(), \
  cuda_weights_, \
  sigmoid_, \
  num_data_, \
  gradients, \
  hessians, \
  FalcataPlan::Get().gradient_fp64_lean

// cuda_plan key grad_minmax_fuse: one 256-thread block (8 warps, 4 rows/thread) per 1024-row chunk.
// Saturates all SMs from ~250k rows up while keeping 5-6 blocks/SM (83-100% occupancy on sm_120) so the
// 8-warp shared min/max reduction never stalls the SM.
template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT>
__global__ void GetGradientsChunk256Kernel_BinaryLogloss(
  const double* cuda_scores, const label_t* cuda_labels,
  const double* cuda_label_weights, const label_t* cuda_weights,
  const double sigmoid, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians, const bool lean,
  score_t* out_grad_min, score_t* out_grad_max,
  score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  constexpr int kThreads = 256;
  constexpr int kRowsPerThread = GET_GRADIENTS_BLOCK_SIZE_BINARY / kThreads;  // 4
  constexpr int kNumWarps = kThreads / WARPSIZE;  // 8
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t chunk_start = static_cast<data_size_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_BINARY;
  const bool full_chunk = chunk_start + GET_GRADIENTS_BLOCK_SIZE_BINARY <= num_data;
  LeanDF sig_df{0.0f, 0.0f};
  const bool sig_ok = (kLeanScoreIsFloat && lean) &&
                      LeanDoubleToDF(sigmoid, &sig_df) &&
                      (sig_df.hi >= 0x1.0p-16f && sig_df.hi <= 0x1.0p+16f);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  for (int k = 0; k < kRowsPerThread; ++k) {
    const data_size_t data_index = chunk_start + static_cast<data_size_t>(k * kThreads + threadIdx.x);
    if (full_chunk || data_index < num_data) {
      const label_t cuda_label = static_cast<int>(cuda_labels[data_index]);
      const int is_pos = cuda_label > 0 ? 1 : 0;
      const double score = cuda_scores[data_index];
      const label_t sample_weight_raw = USE_WEIGHT ? cuda_weights[data_index] : static_cast<label_t>(1.0f);
      score_t grad_val = 0.0f;
      score_t hess_val = 0.0f;
      bool computed = false;
      if (sig_ok) {
        float lean_gradient, lean_hessian;
        const double lean_label_weight = USE_LABEL_WEIGHT ? cuda_label_weights[is_pos] : 1.0;
        if (BinaryLoglossLean<USE_LABEL_WEIGHT, USE_WEIGHT>(score, is_pos != 0, sig_df, true,
                                                            lean_label_weight, sample_weight_raw,
                                                            &lean_gradient, &lean_hessian)) {
          grad_val = lean_gradient;
          hess_val = lean_hessian;
          computed = true;
        }
      }
      if (!computed) {
        const BinaryGradHessPair exact = BinaryLoglossExactFallback<USE_LABEL_WEIGHT, USE_WEIGHT>(
            score, is_pos, sigmoid, cuda_label_weights, sample_weight_raw);
        grad_val = exact.grad;
        hess_val = exact.hess;
      }
      cuda_out_gradients[data_index] = grad_val;
      cuda_out_hessians[data_index] = hess_val;
      g_min = SelectMin(g_min, grad_val);
      g_max = SelectMax(g_max, grad_val);
      h_min = SelectMin(h_min, hess_val);
      h_max = SelectMax(h_max, hess_val);
    }
  }
  __shared__ score_t s_gmin[kNumWarps];
  __shared__ score_t s_gmax[kNumWarps];
  __shared__ score_t s_hmin[kNumWarps];
  __shared__ score_t s_hmax[kNumWarps];
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  g_min = ShuffleReduceMinWarp<score_t>(g_min, WARPSIZE);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, WARPSIZE);
  h_min = ShuffleReduceMinWarp<score_t>(h_min, WARPSIZE);
  h_max = ShuffleReduceMaxWarp<score_t>(h_max, WARPSIZE);
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    s_hmin[warp_id] = h_min;
    s_hmax[warp_id] = h_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    g_min = lane < kNumWarps ? s_gmin[lane] : s_gmin[0];
    g_max = lane < kNumWarps ? s_gmax[lane] : s_gmax[0];
    h_min = lane < kNumWarps ? s_hmin[lane] : s_hmin[0];
    h_max = lane < kNumWarps ? s_hmax[lane] : s_hmax[0];
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      const score_t og_min = __shfl_down_sync(0xffffffff, g_min, offset);
      const score_t og_max = __shfl_down_sync(0xffffffff, g_max, offset);
      const score_t oh_min = __shfl_down_sync(0xffffffff, h_min, offset);
      const score_t oh_max = __shfl_down_sync(0xffffffff, h_max, offset);
      g_min = SelectMin(g_min, og_min);
      g_max = SelectMax(g_max, og_max);
      h_min = SelectMin(h_min, oh_min);
      h_max = SelectMax(h_max, oh_max);
    }
    if (lane == 0) {
      out_grad_min[chunk] = g_min;
      out_grad_max[chunk] = g_max;
      out_hess_min[chunk] = h_min;
      out_hess_max[chunk] = h_max;
    }
  }
}

__device__ __forceinline__ void FocalGradHessCUDA(
    const double score, const int label, const double sigmoid,
    const double gamma_pos, const double gamma_neg, const double pos_margin,
    double* out_g, double* out_h) {
  const bool is_pos = (label > 0);
  const double gamma = is_pos ? gamma_pos : ((gamma_neg > 0.0) ? gamma_neg : gamma_pos);
  const double x = is_pos ? (sigmoid * score - pos_margin) : (-sigmoid * score);
  double pt, qt, log_pt;
  if (x >= 0.0) {
    const double emx = exp(-x);
    const double inv = 1.0 / (1.0 + emx);
    pt = inv;
    qt = emx * inv;
    log_pt = -log1p(emx);
  } else {
    const double ex = exp(x);
    const double inv = 1.0 / (1.0 + ex);
    pt = ex * inv;
    qt = inv;
    log_pt = x - log1p(ex);
  }
  if (gamma == 0.0) {
    *out_g = -static_cast<double>(label) * sigmoid * qt;
    *out_h = sigmoid * sigmoid * pt * qt;
    return;
  }
  const double qg = (gamma == 1.0) ? qt : (gamma == 2.0 ? qt * qt : pow(qt, gamma));
  *out_g = static_cast<double>(label) * sigmoid * qg * (gamma * pt * log_pt - qt);
  const double h_exact = sigmoid * sigmoid * pt * qg *
      (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt);
  const double h_gn = sigmoid * sigmoid * pt * qg * qt;
  *out_h = (h_exact > h_gn) ? h_exact : h_gn;
}

template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT>
__global__ void GetGradientsKernel_BinaryFocal(
    const double* cuda_scores, const label_t* cuda_labels,
    const double* cuda_label_weights, const label_t* cuda_weights,
    const double sigmoid, const double focal_gamma, const double asl_gamma_neg,
    const double binary_pos_margin, const data_size_t num_data,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  PdlLaunchDependents();
  const data_size_t data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (data_index < num_data) {
    const int is_pos = cuda_labels[data_index] > 0 ? 1 : 0;
    const int label = is_pos ? 1 : -1;
    double g = 0.0, h = 0.0;
    FocalGradHessCUDA(cuda_scores[data_index], label, sigmoid, focal_gamma, asl_gamma_neg, binary_pos_margin, &g, &h);
    double w = USE_LABEL_WEIGHT ? cuda_label_weights[is_pos] : 1.0;
    if (USE_WEIGHT) {
      w *= static_cast<double>(cuda_weights[data_index]);
    }
    cuda_out_gradients[data_index] = static_cast<score_t>(g * w);
    cuda_out_hessians[data_index] = static_cast<score_t>(h * w);
  }
}

template <bool USE_LABEL_WEIGHT, bool USE_WEIGHT>
__global__ void GetGradientsChunk256Kernel_BinaryFocal(
    const double* cuda_scores, const label_t* cuda_labels,
    const double* cuda_label_weights, const label_t* cuda_weights,
    const double sigmoid, const double focal_gamma, const double asl_gamma_neg,
    const double binary_pos_margin, const data_size_t num_data,
    score_t* cuda_out_gradients, score_t* cuda_out_hessians,
    score_t* out_grad_min, score_t* out_grad_max,
    score_t* out_hess_min, score_t* out_hess_max) {
  PdlLaunchDependents();
  constexpr int kThreads = 256;
  constexpr int kRowsPerThread = GET_GRADIENTS_BLOCK_SIZE_BINARY / kThreads;  // 4
  constexpr int kNumWarps = kThreads / WARPSIZE;  // 8
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t chunk_start = static_cast<data_size_t>(chunk) * GET_GRADIENTS_BLOCK_SIZE_BINARY;
  const bool full_chunk = chunk_start + GET_GRADIENTS_BLOCK_SIZE_BINARY <= num_data;
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
  for (int k = 0; k < kRowsPerThread; ++k) {
    const data_size_t data_index = chunk_start + static_cast<data_size_t>(k * kThreads + threadIdx.x);
    if (full_chunk || data_index < num_data) {
      const int is_pos = cuda_labels[data_index] > 0 ? 1 : 0;
      const int label = is_pos ? 1 : -1;
      double g = 0.0, h = 0.0;
      FocalGradHessCUDA(cuda_scores[data_index], label, sigmoid, focal_gamma, asl_gamma_neg, binary_pos_margin, &g, &h);
      double w = USE_LABEL_WEIGHT ? cuda_label_weights[is_pos] : 1.0;
      if (USE_WEIGHT) {
        w *= static_cast<double>(cuda_weights[data_index]);
      }
      const score_t grad_val = static_cast<score_t>(g * w);
      const score_t hess_val = static_cast<score_t>(h * w);
      cuda_out_gradients[data_index] = grad_val;
      cuda_out_hessians[data_index] = hess_val;
      g_min = SelectMin(g_min, grad_val);
      g_max = SelectMax(g_max, grad_val);
      h_min = SelectMin(h_min, hess_val);
      h_max = SelectMax(h_max, hess_val);
    }
  }
  __shared__ score_t s_gmin[kNumWarps];
  __shared__ score_t s_gmax[kNumWarps];
  __shared__ score_t s_hmin[kNumWarps];
  __shared__ score_t s_hmax[kNumWarps];
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  g_min = ShuffleReduceMinWarp<score_t>(g_min, WARPSIZE);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, WARPSIZE);
  h_min = ShuffleReduceMinWarp<score_t>(h_min, WARPSIZE);
  h_max = ShuffleReduceMaxWarp<score_t>(h_max, WARPSIZE);
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    s_hmin[warp_id] = h_min;
    s_hmax[warp_id] = h_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    g_min = lane < kNumWarps ? s_gmin[lane] : s_gmin[0];
    g_max = lane < kNumWarps ? s_gmax[lane] : s_gmax[0];
    h_min = lane < kNumWarps ? s_hmin[lane] : s_hmin[0];
    h_max = lane < kNumWarps ? s_hmax[lane] : s_hmax[0];
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      const score_t og_min = __shfl_down_sync(0xffffffff, g_min, offset);
      const score_t og_max = __shfl_down_sync(0xffffffff, g_max, offset);
      const score_t oh_min = __shfl_down_sync(0xffffffff, h_min, offset);
      const score_t oh_max = __shfl_down_sync(0xffffffff, h_max, offset);
      g_min = SelectMin(g_min, og_min);
      g_max = SelectMax(g_max, og_max);
      h_min = SelectMin(h_min, oh_min);
      h_max = SelectMax(h_max, oh_max);
    }
    if (lane == 0) {
      out_grad_min[chunk] = g_min;
      out_grad_max[chunk] = g_max;
      out_hess_min[chunk] = h_min;
      out_hess_max[chunk] = h_max;
    }
  }
}

void CUDABinaryLogloss::LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const {
  const int num_blocks = (num_data_ + GET_GRADIENTS_BLOCK_SIZE_BINARY - 1) / GET_GRADIENTS_BLOCK_SIZE_BINARY;
  const bool fuse_minmax = FalcataPlan::Get().grad_minmax_fuse && FalcataPlan::Get().quant_training && num_data_ > 0;
  if (focal_gamma_ > 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0) {
    if (fuse_minmax) {
      score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
      score_t* g_min = mm;
      score_t* g_max = mm + num_blocks;
      score_t* h_min = mm + 2 * num_blocks;
      score_t* h_max = mm + 3 * num_blocks;
      constexpr int kChunk256Threads = 256;
      #define GetGradientsChunk256_Focal_ARGS \
        scores, cuda_label_, cuda_label_weights_.RawData(), cuda_weights_, sigmoid_, focal_gamma_, \
        asl_gamma_neg_, binary_pos_margin_, num_data_, \
        gradients, hessians, g_min, g_max, h_min, h_max
      if (cuda_label_weights_.Size() == 0) {
        if (cuda_weights_ == nullptr) {
          GetGradientsChunk256Kernel_BinaryFocal<false, false><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Focal_ARGS);
        } else {
          GetGradientsChunk256Kernel_BinaryFocal<false, true><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Focal_ARGS);
        }
      } else {
        if (cuda_weights_ == nullptr) {
          GetGradientsChunk256Kernel_BinaryFocal<true, false><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Focal_ARGS);
        } else {
          GetGradientsChunk256Kernel_BinaryFocal<true, true><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Focal_ARGS);
        }
      }
      #undef GetGradientsChunk256_Focal_ARGS
      return;
    }
    #define GetGradientsKernel_Focal_ARGS \
      scores, cuda_label_, cuda_label_weights_.RawData(), cuda_weights_, sigmoid_, focal_gamma_, \
      asl_gamma_neg_, binary_pos_margin_, num_data_, \
      gradients, hessians
    if (cuda_label_weights_.Size() == 0) {
      if (cuda_weights_ == nullptr) {
        GetGradientsKernel_BinaryFocal<false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_Focal_ARGS);
      } else {
        GetGradientsKernel_BinaryFocal<false, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_Focal_ARGS);
      }
    } else {
      if (cuda_weights_ == nullptr) {
        GetGradientsKernel_BinaryFocal<true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_Focal_ARGS);
      } else {
        GetGradientsKernel_BinaryFocal<true, true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_Focal_ARGS);
      }
    }
    #undef GetGradientsKernel_Focal_ARGS
    return;
  }
  if (fuse_minmax) {
    score_t* mm = PreparePrecomputedGradMinMax(gradients, hessians, num_data_, num_blocks, 1);
    score_t* g_min = mm;
    score_t* g_max = mm + num_blocks;
    score_t* h_min = mm + 2 * num_blocks;
    score_t* h_max = mm + 3 * num_blocks;
    constexpr int kChunk256Threads = 256;
    #define GetGradientsChunk256_Binary_ARGS \
      scores, cuda_label_, cuda_label_weights_.RawData(), cuda_weights_, sigmoid_, num_data_, \
      gradients, hessians, FalcataPlan::Get().gradient_fp64_lean, g_min, g_max, h_min, h_max
    if (cuda_label_weights_.Size() == 0) {
      if (cuda_weights_ == nullptr) {
        GetGradientsChunk256Kernel_BinaryLogloss<false, false><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Binary_ARGS);
      } else {
        GetGradientsChunk256Kernel_BinaryLogloss<false, true><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Binary_ARGS);
      }
    } else {
      if (cuda_weights_ == nullptr) {
        GetGradientsChunk256Kernel_BinaryLogloss<true, false><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Binary_ARGS);
      } else {
        GetGradientsChunk256Kernel_BinaryLogloss<true, true><<<num_blocks, kChunk256Threads>>>(GetGradientsChunk256_Binary_ARGS);
      }
    }
    #undef GetGradientsChunk256_Binary_ARGS
    return;
  }
  if (cuda_label_weights_.Size() == 0) {
    if (cuda_weights_ == nullptr) {
      GetGradientsKernel_BinaryLogloss<false, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_BinaryLogloss_ARGS);
    } else {
      GetGradientsKernel_BinaryLogloss<false, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_BinaryLogloss_ARGS);
    }
  } else {
    if (cuda_weights_ == nullptr) {
      GetGradientsKernel_BinaryLogloss<true, false, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_BinaryLogloss_ARGS);
    } else {
      GetGradientsKernel_BinaryLogloss<true, true, false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(GetGradientsKernel_BinaryLogloss_ARGS);
    }
  }
}

#undef GetGradientsKernel_BinaryLogloss_ARGS

__global__ void ConvertOutputCUDAKernel_BinaryLogloss(const double sigmoid, const data_size_t num_data, const double* input, double* output) {
  const data_size_t data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (data_index < num_data) {
    output[data_index] = 1.0f / (1.0f + exp(-sigmoid * input[data_index]));
  }
}

const double* CUDABinaryLogloss::LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const {
  const int num_blocks = (num_data + GET_GRADIENTS_BLOCK_SIZE_BINARY - 1) / GET_GRADIENTS_BLOCK_SIZE_BINARY;
  ConvertOutputCUDAKernel_BinaryLogloss<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(sigmoid_, num_data, input, output);
  return output;
}

__global__ void ResetOVACUDALabelKernel(
  const int ova_class_id,
  const data_size_t num_data,
  label_t* cuda_label) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    const int int_label = static_cast<int>(cuda_label[data_index]);
    cuda_label[data_index] = (int_label == ova_class_id ? 1.0f : 0.0f);
  }
}

void CUDABinaryLogloss::LaunchResetOVACUDALabelKernel() const {
  const int num_blocks = (num_data_ + GET_GRADIENTS_BLOCK_SIZE_BINARY - 1) / GET_GRADIENTS_BLOCK_SIZE_BINARY;
  ResetOVACUDALabelKernel<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(ova_class_id_, num_data_, cuda_ova_label_.RawData());
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_CrossEntropy(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    const double s = cuda_scores[i];
    const double y = static_cast<double>(cuda_labels[i]);
    double g, h;
    if (s > -37.0) {
      const double exp_tmp = exp(-s);
      const double denom = 1.0 + exp_tmp;
      g = ((1.0 - y) - y * exp_tmp) / denom;
      h = exp_tmp / (denom * denom);
    } else {
      const double exp_tmp = exp(s);
      g = exp_tmp - y;
      h = exp_tmp;
    }
    if (USE_WEIGHT) {
      const double w = static_cast<double>(cuda_weights[i]);
      g *= w;
      h *= w;
    }
    cuda_out_gradients[i] = static_cast<score_t>(g);
    cuda_out_hessians[i] = static_cast<score_t>(h);
  }
}

void CUDACrossEntropy::LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_BINARY);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_CrossEntropy<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(
        scores, cuda_labels_, nullptr, num_data_, gradients, hessians);
  } else {
    GetGradientsKernel_CrossEntropy<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(
        scores, cuda_labels_, cuda_weights_, num_data_, gradients, hessians);
  }
}

const double* CUDACrossEntropy::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_BINARY);
  ConvertOutputCUDAKernel_BinaryLogloss<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(1.0, num_data, input, output);
  return output;
}

__device__ __forceinline__ void StableWeightedCrossEntropyLambdaGradHess(
    double s, double w, double y, double* grad, double* hess) {
  const double p = s >= 0.0 ? 1.0 / (1.0 + exp(-s)) : exp(s) / (1.0 + exp(s));
  const double one_minus_p = s >= 0.0 ? exp(-s) / (1.0 + exp(-s)) : 1.0 / (1.0 + exp(s));
  const double hhat = s > 0.0 ? s + log1p(exp(-s)) : log1p(exp(s));
  const double u = w * hhat;
  const double z = -expm1(-u);
  const double q = exp(-u);
  const double wp = w * p;
  const double a = wp * one_minus_p;
  if (z < DBL_MIN) {
    const double wp_over_z = (hhat > 0.0) ? (p / hhat) : 1.0;
    *grad = wp - y * wp_over_z;
    if (hhat < 1e-4) {
      *hess = a * (1.0 + y * (1.0 - w) / (2.0 * w));
    } else {
      *hess = a * (1.0 - y / fmax(z, DBL_MIN)) + y * wp_over_z * wp_over_z;
    }
    return;
  }
  const double one_minus_y_over_z = (u < 1.0 ? z - y : (1.0 - y) - q) / z;
  *grad = wp * one_minus_y_over_z;
  if (hhat < 1e-4 && u < 1e-8) {
    *hess = a * (1.0 + y * (1.0 - w) / (2.0 * w));
  } else {
    const double z_over_u = (u > 1e-12) ? (z / u) : (1.0 - 0.5 * u);
    const double wp_over_z = (hhat > 0.0) ? (p / (hhat * z_over_u)) : (wp / z);
    *hess = a * one_minus_y_over_z + y * wp_over_z * wp_over_z * q;
  }
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_CrossEntropyLambda(
    const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
    const data_size_t num_data, const double min_reliable_u, const double max_reliable_u,
    const double max_reliable_score, score_t* cuda_out_gradients, score_t* cuda_out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    const double s = cuda_scores[i];
    const double y = static_cast<double>(cuda_labels[i]);
    if (!USE_WEIGHT) {
      const double z = 1.0 / (1.0 + exp(-s));
      cuda_out_gradients[i] = static_cast<score_t>(z - y);
      cuda_out_hessians[i] = static_cast<score_t>(z * (1.0 - z));
    } else {
      const double w = static_cast<double>(cuda_weights[i]);
      const double epf = exp(s);
      const double hhat = log1p(epf);
      const double u = w * hhat;
      if (u < min_reliable_u || u > max_reliable_u || s > max_reliable_score) {
        double grad, hess;
        StableWeightedCrossEntropyLambdaGradHess(s, w, y, &grad, &hess);
        cuda_out_gradients[i] = static_cast<score_t>(grad);
        cuda_out_hessians[i] = static_cast<score_t>(hess);
        return;
      }
      const double z = 1.0 - exp(-u);
      const double enf = 1.0 / epf;
      cuda_out_gradients[i] = static_cast<score_t>((1.0 - y / z) * w / (1.0 + enf));
      const double c = 1.0 / (1.0 - z);
      double d = 1.0 + epf;
      const double a = w * epf / (d * d);
      d = c - 1.0;
      const double b = (c / (d * d)) * (1.0 + w * epf - c);
      cuda_out_hessians[i] = static_cast<score_t>(a * (1.0 + y * b));
    }
  }
}

__global__ void ConvertOutputCUDAKernel_Softplus(const data_size_t num_data, const double* input, double* output) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_data) {
    const double x = input[i];
    output[i] = fmax(x, 0.0) + log1p(exp(-fabs(x)));
  }
}

void CUDACrossEntropyLambda::LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, GET_GRADIENTS_BLOCK_SIZE_BINARY);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_CrossEntropyLambda<false><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(
        scores, cuda_labels_, nullptr, num_data_, kMinReliableU, kMaxReliableU, kMaxReliableScore, gradients, hessians);
  } else {
    GetGradientsKernel_CrossEntropyLambda<true><<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(
        scores, cuda_labels_, cuda_weights_, num_data_, kMinReliableU, kMaxReliableU, kMaxReliableScore, gradients, hessians);
  }
}

const double* CUDACrossEntropyLambda::LaunchConvertOutputCUDAKernel(
    const data_size_t num_data, const double* input, double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_BINARY);
  ConvertOutputCUDAKernel_Softplus<<<num_blocks, GET_GRADIENTS_BLOCK_SIZE_BINARY>>>(num_data, input, output);
  return output;
}

}  // namespace Falcata

#endif  // USE_CUDA
