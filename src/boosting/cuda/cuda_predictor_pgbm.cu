/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_predictor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kPGBMPredictBlockSize = 256;

__device__ __forceinline__ void ApplyPGBMOutputConversionDevice(
    int conv_kind, double conv_param, double* io_mu, double* io_var) {
  const double v = (*io_var > 0.0 && isfinite(*io_var)) ? *io_var : 0.0;
  switch (conv_kind) {
    case Boosting::OutputConversion::kNone:
      *io_var = v;
      break;
    case Boosting::OutputConversion::kExp: {
      const double clamped_v = fmin(v, 700.0);
      const double m = *io_mu;
      const double mean_y = exp(fmin(700.0, m + 0.5 * clamped_v));
      const double var_y = expm1(clamped_v) * exp(fmin(700.0, 2.0 * m + clamped_v));
      *io_mu = mean_y;
      *io_var = (isfinite(var_y) && var_y >= 0.0) ? var_y : 0.0;
      break;
    }
    case Boosting::OutputConversion::kSigmoid: {
      const double z = conv_param * (*io_mu);
      double p = 0.5;
      if (z >= 0.0) {
        p = 1.0 / (1.0 + exp(-z));
      } else {
        const double ez = exp(z);
        p = ez / (1.0 + ez);
      }
      const double deriv = conv_param * p * (1.0 - p);
      const double var_p = deriv * deriv * v;
      *io_mu = p;
      *io_var = (isfinite(var_p) && var_p >= 0.0) ? var_p : 0.0;
      break;
    }
    case Boosting::OutputConversion::kRegSqrt: {
      const double m = *io_mu;
      *io_mu = (m >= 0.0) ? (m * m) : (-m * m);
      const double var_y = 4.0 * m * m * v + 2.0 * v * v;
      *io_var = (isfinite(var_y) && var_y >= 0.0) ? var_y : 0.0;
      break;
    }
    case Boosting::OutputConversion::kSoftplus: {
      const double m = *io_mu;
      const double sp = (m > 0.0) ? (m + log1p(exp(-m))) : log1p(exp(m));
      const double sig = (m >= 0.0) ? (1.0 / (1.0 + exp(-m))) : (exp(m) / (1.0 + exp(m)));
      const double var_y = sig * sig * v;
      *io_mu = sp;
      *io_var = (isfinite(var_y) && var_y >= 0.0) ? var_y : 0.0;
      break;
    }
    default:
      *io_var = v;
      break;
  }
}

__global__ void PGBMPropagateFromLeavesKernel(const int32_t* __restrict__ leaf_indices,
                                              const int32_t* __restrict__ leaf_offsets,
                                              const double* __restrict__ leaf_values,
                                              const double* __restrict__ leaf_vars,
                                              const int64_t num_row,
                                              const int num_trees,
                                              const double tree_correlation,
                                              const double init_var,
                                              const int conv_kind,
                                              const double conv_param,
                                              double* __restrict__ out_mean_var) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       row < num_row; row += stride) {
    double mu = 0.0;
    double var = init_var;
    const int64_t row_base = row * static_cast<int64_t>(num_trees);
    for (int t = 0; t < num_trees; ++t) {
      const int32_t leaf = leaf_indices[row_base + static_cast<int64_t>(t)];
      const int64_t idx = static_cast<int64_t>(leaf_offsets[t]) + static_cast<int64_t>(leaf);
      mu += leaf_values[idx];
      const double lv = leaf_vars[idx];
      if (lv > 0.0) {
        const double next_v = var + lv - 2.0 * tree_correlation * sqrt(var * lv);
        var = (next_v > 0.0 && isfinite(next_v)) ? next_v : 0.0;
      }
    }
    ApplyPGBMOutputConversionDevice(conv_kind, conv_param, &mu, &var);
    out_mean_var[row * 2] = mu;
    out_mean_var[row * 2 + 1] = var;
  }
}

}  // namespace

void LaunchPGBMPropagateKernel(const int32_t* leaf_indices,
                               const int32_t* leaf_offsets,
                               const double* leaf_values,
                               const double* leaf_vars,
                               int64_t num_row,
                               int num_trees,
                               double tree_correlation,
                               double init_var,
                               const Boosting::OutputConversion& conv,
                               double* out_mean_var,
                               cudaStream_t stream) {
  if (num_row <= 0) {
    return;
  }
  const int64_t needed_blocks = (num_row + kPGBMPredictBlockSize - 1) / kPGBMPredictBlockSize;
  const int blocks = static_cast<int>(std::min<int64_t>(needed_blocks, 65535));
  PGBMPropagateFromLeavesKernel<<<blocks, kPGBMPredictBlockSize, 0, stream>>>(
      leaf_indices, leaf_offsets, leaf_values, leaf_vars, num_row, num_trees,
      tree_correlation, init_var, static_cast<int>(conv.kind), conv.param, out_mean_var);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
