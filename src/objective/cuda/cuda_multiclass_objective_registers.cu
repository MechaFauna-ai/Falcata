/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <algorithm>

#include "cuda_multiclass_objective_common.cuh"

namespace Falcata {

namespace {

// cuda_plan key softmax_registers: GetGradientsKernel_MulticlassSoftmax with the row's class scores in registers
// instead of the global scratch. MAX_CLASS is a capacity: classes k >= num_class are never read, and the loops
// (unrolled over the capacity) run the softmax operations in class order: the max from class 0 up, the exponentials
// summed from 0.0 in class order, one division per class. The same doubles: bit-identical.
// FUSE_MINMAX (cuda_plan key grad_minmax_fuse) also emits one min/max partial per block for the gradient discretizer,
// which requires 1024-row blocks: see SoftmaxRegistersBlockSize.
template <bool USE_WEIGHT, int MAX_CLASS, bool FUSE_MINMAX = false>
__global__ void __launch_bounds__(SoftmaxRegistersBlockSize<MAX_CLASS, FUSE_MINMAX>())
GetGradientsKernel_MulticlassSoftmaxRegisters(
  const double* cuda_scores, const label_t* cuda_labels, const label_t* cuda_weights,
  const double factor, const int num_class, const data_size_t num_data,
  score_t* cuda_out_gradients, score_t* cuda_out_hessians,
  score_t* out_block_minmax = nullptr, const int num_blocks = 0) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel (index fill, bagging count) may get resident
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (!FUSE_MINMAX && data_index >= num_data) {
    return;
  }
  const bool valid = data_index < num_data;
  double p[MAX_CLASS];
  double wsum = 0.0f;
  int label = 0;
  double weight = 1.0;
  if (valid) {
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      if (k < num_class) {
        p[k] = cuda_scores[static_cast<size_t>(num_data) * k + data_index];
      }
    }
    double wmax = p[0];
#pragma unroll
    for (int k = 1; k < MAX_CLASS; ++k) {
      if (k < num_class) {
        wmax = max(p[k], wmax);
      }
    }
#pragma unroll
    for (int k = 0; k < MAX_CLASS; ++k) {
      if (k < num_class) {
        p[k] = exp(p[k] - wmax);
        wsum += p[k];
      }
    }
    label = static_cast<int>(cuda_labels[data_index]);
    weight = USE_WEIGHT ? static_cast<double>(cuda_weights[data_index]) : 1.0;
  }
  __shared__ score_t s_buf[FUSE_MINMAX ? 2 : 1][4][WARPSIZE];
#pragma unroll
  for (int k = 0; k < MAX_CLASS; ++k) {
    if (k < num_class) {
      score_t g_min = kMaxScore;
      score_t g_max = kMinScore;
      score_t h_min = kMaxScore;
      score_t h_max = kMinScore;
      if (valid) {
        const double pk = p[k] / static_cast<double>(wsum);
        const size_t idx = static_cast<size_t>(num_data) * k + data_index;
        score_t gk;
        score_t hk;
        if (!USE_WEIGHT) {
          gk = static_cast<score_t>(label == k ? pk - 1.0f : pk);
          hk = static_cast<score_t>(factor * pk * (1.0f - pk));
        } else {
          gk = static_cast<score_t>(label == k ? (pk - 1.0f) * weight : pk * weight);
          hk = static_cast<score_t>((factor * pk * (1.0f - pk)) * weight);
        }
        cuda_out_gradients[idx] = gk;
        cuda_out_hessians[idx] = hk;
        if (FUSE_MINMAX) {
          g_min = gk;
          g_max = gk;
          h_min = hk;
          h_max = hk;
        }
      }
      if (FUSE_MINMAX) {
        const size_t stride = static_cast<size_t>(num_blocks);
        score_t* base = out_block_minmax + static_cast<size_t>(k) * 4 * stride;
        const int buf_id = k & 1;
        ReduceBlockGradHessMinMax(g_min, g_max, h_min, h_max,
                                  s_buf[buf_id][0], s_buf[buf_id][1], s_buf[buf_id][2], s_buf[buf_id][3],
                                  base, base + stride, base + 2 * stride, base + 3 * stride,
                                  static_cast<int>(blockIdx.x));
      }
    }
  }
}

template <bool USE_WEIGHT, int MAX_CLASS, bool FUSE_MINMAX>
bool LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass(
    const double* scores, const label_t* labels, const label_t* weights,
    const double factor, const int num_class, const data_size_t num_data,
    score_t* gradients, score_t* hessians, score_t* out_block_minmax) {
  if (num_class > MAX_CLASS) {
    return false;
  }
  // FUSE_MINMAX: 1024-row blocks, so num_blocks is the count PreparePrecomputedGradMinMax sized the partials for
  constexpr int kBlockSize = SoftmaxRegistersBlockSize<MAX_CLASS, FUSE_MINMAX>();
  const int num_blocks = CUDABlockCount(num_data, kBlockSize);
  GetGradientsKernel_MulticlassSoftmaxRegisters<USE_WEIGHT, MAX_CLASS, FUSE_MINMAX><<<num_blocks, kBlockSize>>>(
      scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax, num_blocks);
  return true;
}

}  // namespace

namespace cuda_multiclass_detail {

bool LaunchMulticlassSoftmaxRegistersNonLean(
    const bool use_weight, const bool fuse_minmax, const double* scores, const label_t* labels,
    const label_t* weights, const double factor, const int num_class, const data_size_t num_data,
    score_t* gradients, score_t* hessians, score_t* out_block_minmax) {
  if (fuse_minmax) {
    return use_weight ?
      (LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 8, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
       LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 16, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
       LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 32, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax)) :
      (LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 8, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
       LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 16, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax) ||
       LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 32, true>(
           scores, labels, weights, factor, num_class, num_data, gradients, hessians, out_block_minmax));
  }
  return use_weight ?
    (LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 8, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
     LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 16, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
     LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<true, 32, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr)) :
    (LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 8, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
     LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 16, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr) ||
     LaunchMulticlassSoftmaxRegistersNonLeanForMaxClass<false, 32, false>(
         scores, labels, weights, factor, num_class, num_data, gradients, hessians, nullptr));
}

}  // namespace cuda_multiclass_detail

}  // namespace Falcata

#endif  // USE_CUDA
