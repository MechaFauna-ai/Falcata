/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor.hpp"
#include "cuda_predictor_common.cuh"
#include <Falcata/utils/quadrature_shap.h>
#include "../../objective/distributional_math.hpp"
#include "../../objective/multi_quantile_math.hpp"
#include "../../objective/rmse_with_uncertainty_math.hpp"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

namespace {

using cuda_predictor_detail::ApplyScalarOutputConversion;
using cuda_predictor_detail::Blocks;
using cuda_predictor_detail::CombineSharedBytes;
using cuda_predictor_detail::HasScalarConversion;
using cuda_predictor_detail::kCombineBlockSize;
using cuda_predictor_detail::kRowBlockSize;
using cuda_predictor_detail::PairwiseFinish;
using cuda_predictor_detail::PairwisePush;

inline size_t AlignUp16(size_t n) { return (n + 15u) & ~size_t(15u); }

// the spans' subtree sums of one (row, output), added by the same aligned tree
__global__ void PairwiseCombineKernel(const double* partials, int64_t cells, int num_spans,
                                      ScalarOutputConversion conv, double* out) {
  extern __shared__ __align__(8) double s_stack[];
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= cells) {
    return;
  }
  double* my_stack = s_stack + threadIdx.x;
  for (int s = 0; s < num_spans; ++s) {
    PairwisePush(my_stack, kCombineBlockSize, static_cast<unsigned>(s),
                 __ldg(partials + static_cast<int64_t>(s) * cells + i));
  }
  double v = PairwiseFinish(my_stack, kCombineBlockSize, static_cast<unsigned>(num_spans));
  if (HasScalarConversion(conv)) {
    v = ApplyScalarOutputConversion(v, conv);
  }
  out[i] = v;
}

// ------------------------------------------------------------------ device-side ConvertOutput kernels

__global__ void ConvertElementwiseKernel(double* out, int64_t n, ScalarOutputConversion conv) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  out[i] = ApplyScalarOutputConversion(out[i], conv);
}

// single-pass register-resident row-major softmax for num_output <= 32 (W lanes per row, W in {4, 8, 16, 32})
template <int W>
__global__ void ConvertSoftmaxSmallKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kRowsPerBlock = kRowBlockSize / W;
  const int row_in_block = threadIdx.x / W;
  const int lane_in_row = threadIdx.x & (W - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  double* p = row < num_row ? out + row * num_output : nullptr;
  double v = 0.0;
  if (p != nullptr) {
    v = p[lane_in_row < num_output ? lane_in_row : 0];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
  }
  double m = v;
  #pragma unroll
  for (int off = W >> 1; off > 0; off >>= 1) {
    const double other = __shfl_xor_sync(0xffffffffu, m, off, W);
    if (other > m) {
      m = other;
    }
  }
  const double e = (p != nullptr && lane_in_row < num_output) ? exp(v - m) : 0.0;
  double sum = e;
  #pragma unroll
  for (int off = 1; off < W; off <<= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off, W);
  }
  if (p != nullptr && lane_in_row < num_output) {
    p[lane_in_row] = e / sum;
  }
}

// streaming warp-per-row row-major softmax for arbitrary num_output > 32 (zero scratch memory)
__global__ void ConvertSoftmaxLargeKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kWarpsPerBlock = kRowBlockSize / 32;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= num_row) {
    return;
  }
  double* p = out + row * num_output;
  double m = p[lane];
  if (avg_div > 1.0) {
    m = __ddiv_rn(m, avg_div);
  }
  for (int c = lane + 32; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (v > m) {
      m = v;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double other = __shfl_xor_sync(0xffffffffu, m, off);
    if (other > m) {
      m = other;
    }
  }
  double sum = 0.0;
  for (int c = lane; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    const double e = exp(v - m);
    p[c] = e;
    sum += e;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  for (int c = lane; c < num_output; c += 32) {
    p[c] /= sum;
  }
}

// single-pass register-resident row-major positive normalization for num_output <= 32 (W lanes per row, W in {4, 8, 16, 32})
template <int W>
__global__ void ConvertNormalizeSmallKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kRowsPerBlock = kRowBlockSize / W;
  const int row_in_block = threadIdx.x / W;
  const int lane_in_row = threadIdx.x & (W - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  double* p = row < num_row ? out + row * num_output : nullptr;
  double c = 0.0;
  int has_nan = 0;
  if (p != nullptr && lane_in_row < num_output) {
    double v = p[lane_in_row];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (isnan(v)) {
      has_nan = 1;
    } else if (v > 0.0) {
      c = v;
    }
  }
  double sum = c;
  double max_val = c;
  #pragma unroll
  for (int off = 1; off < W; off <<= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off, W);
    const double other_max = __shfl_xor_sync(0xffffffffu, max_val, off, W);
    if (other_max > max_val) {
      max_val = other_max;
    }
    has_nan |= __shfl_xor_sync(0xffffffffu, has_nan, off, W);
  }
  const bool overflow = !has_nan && isinf(sum) && isfinite(max_val) && max_val > 0.0;
  if (__any_sync(0xffffffffu, overflow)) {
    if (overflow) {
      c /= max_val;
    }
    double scaled_sum = overflow ? c : 0.0;
    #pragma unroll
    for (int off = 1; off < W; off <<= 1) {
      scaled_sum += __shfl_xor_sync(0xffffffffu, scaled_sum, off, W);
    }
    if (overflow) {
      sum = scaled_sum;
    }
  }
  if (p != nullptr && lane_in_row < num_output) {
    if (has_nan) {
      p[lane_in_row] = static_cast<double>(NAN);
    } else if (sum > 0.0) {
      p[lane_in_row] = c / sum;
    } else {
      p[lane_in_row] = 1.0 / static_cast<double>(num_output);
    }
  }
}

// streaming warp-per-row row-major positive normalization for arbitrary num_output > 32 (zero scratch memory)
__global__ void ConvertNormalizeLargeKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kWarpsPerBlock = kRowBlockSize / 32;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= num_row) {
    return;
  }
  double* p = out + row * num_output;
  double sum = 0.0;
  double max_val = 0.0;
  int has_nan = 0;
  for (int c = lane; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (isnan(v)) {
      has_nan = 1;
    } else {
      const double clamped = v > 0.0 ? v : 0.0;
      p[c] = clamped;
      if (clamped > max_val) {
        max_val = clamped;
      }
      sum += clamped;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const double other_max = __shfl_xor_sync(0xffffffffu, max_val, off);
    if (other_max > max_val) {
      max_val = other_max;
    }
  }
  has_nan = __any_sync(0xffffffffu, has_nan != 0) ? 1 : 0;
  if (!has_nan && isinf(sum) && isfinite(max_val) && max_val > 0.0) {
    double scaled_sum = 0.0;
    for (int c = lane; c < num_output; c += 32) {
      const double scaled = p[c] / max_val;
      p[c] = scaled;
      scaled_sum += scaled;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      scaled_sum += __shfl_xor_sync(0xffffffffu, scaled_sum, off);
    }
    sum = scaled_sum;
  }
  const double uniform = 1.0 / static_cast<double>(num_output);
  for (int c = lane; c < num_output; c += 32) {
    if (has_nan) {
      p[c] = static_cast<double>(NAN);
    } else if (sum > 0.0) {
      p[c] /= sum;
    } else {
      p[c] = uniform;
    }
  }
}

__global__ void ConvertMeanVarianceKernel(double* out, int64_t num_row, double avg_div) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= num_row) {
    return;
  }
  double* p = out + row * 2;
  double mu = p[0];
  double log_std = p[1];
  if (avg_div > 1.0) {
    mu = __ddiv_rn(mu, avg_div);
    log_std = __ddiv_rn(log_std, avg_div);
  }
  p[0] = mu;
  p[1] = UncertaintyLogStdToVariance(log_std);
}

__global__ void ConvertSortQuantilesKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= num_row) {
    return;
  }
  double* p = out + row * static_cast<int64_t>(num_output);
  if (avg_div > 1.0) {
    for (int c = 0; c < num_output; ++c) {
      p[c] = __ddiv_rn(p[c], avg_div);
    }
  }
  SortQuantilesInPlace(p, num_output);
}

__global__ void ConvertDistributionalKernel(double* out, int64_t num_row, int num_output, int family_int,
                                            double avg_div) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const DistFamily family = static_cast<DistFamily>(family_int);
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       row < num_row; row += stride) {
    double* p = out + row * static_cast<int64_t>(num_output);
    double raw[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < num_output && c < 3; ++c) {
      raw[c] = (avg_div > 1.0) ? __ddiv_rn(p[c], avg_div) : p[c];
    }
    double conv_out[3] = {0.0, 0.0, 0.0};
    DistConvertOutput(family, raw, conv_out);
    for (int c = 0; c < num_output && c < 3; ++c) {
      p[c] = conv_out[c];
    }
  }
}

__global__ void VirtualEnsemblePrefixSumKernel(double* segments, int64_t cells, int num_members) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= cells) {
    return;
  }
  double acc = 0.0;
  for (int m = 0; m < num_members; ++m) {
    const int64_t pos = static_cast<int64_t>(m) * cells + idx;
    acc = __dadd_rn(acc, segments[pos]);
    segments[pos] = acc;
  }
}

__global__ void VirtualEnsembleTransposeKernel(const double* __restrict__ in_kmc,
                                               double* __restrict__ out_rmc,
                                               int64_t num_row,
                                               int num_members,
                                               int num_output) {
  const int64_t total = num_row * static_cast<int64_t>(num_members) * static_cast<int64_t>(num_output);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % num_output);
  const int64_t rm = idx / num_output;
  const int m = static_cast<int>(rm % num_members);
  const int64_t r = rm / num_members;
  const int64_t src_pos = (static_cast<int64_t>(m) * num_row + r) * num_output + c;
  out_rmc[idx] = in_kmc[src_pos];
}

__device__ __forceinline__ double VEEntropyTerm(double p) {
  if (p <= 0.0) {
    return 0.0;
  }
  return -p * log(p);
}

__global__ void VirtualEnsembleUncertaintyKernel(const double* __restrict__ in_kmc,
                                                 double* __restrict__ out,
                                                 int64_t num_row,
                                                 int num_members,
                                                 int num_output,
                                                 int kind) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const double inv_k = 1.0 / static_cast<double>(num_members);
  const int64_t member_stride = num_row * static_cast<int64_t>(num_output);
  const int64_t row_base = r * static_cast<int64_t>(num_output);
  if (kind == static_cast<int>(Boosting::VirtualUncertaintyKind::kRegression)) {
    double mean = 0.0;
    for (int m = 0; m < num_members; ++m) {
      mean = __dadd_rn(mean, in_kmc[static_cast<int64_t>(m) * member_stride + row_base]);
    }
    mean = __dmul_rn(mean, inv_k);
    double var = 0.0;
    for (int m = 0; m < num_members; ++m) {
      const double d = __dsub_rn(in_kmc[static_cast<int64_t>(m) * member_stride + row_base], mean);
      var = __dadd_rn(var, __dmul_rn(d, d));
    }
    out[r * 2] = mean;
    out[r * 2 + 1] = __dmul_rn(var, inv_k);
  } else if (kind == static_cast<int>(Boosting::VirtualUncertaintyKind::kMeanVariance)) {
    double mean_mu = 0.0;
    double mean_data_var = 0.0;
    for (int m = 0; m < num_members; ++m) {
      const int64_t pos = static_cast<int64_t>(m) * member_stride + row_base;
      mean_mu = __dadd_rn(mean_mu, in_kmc[pos]);
      mean_data_var = __dadd_rn(mean_data_var, in_kmc[pos + 1]);
    }
    mean_mu = __dmul_rn(mean_mu, inv_k);
    mean_data_var = __dmul_rn(mean_data_var, inv_k);
    double know_var = 0.0;
    for (int m = 0; m < num_members; ++m) {
      const double d = __dsub_rn(in_kmc[static_cast<int64_t>(m) * member_stride + row_base], mean_mu);
      know_var = __dadd_rn(know_var, __dmul_rn(d, d));
    }
    out[r * 3] = mean_mu;
    out[r * 3 + 1] = __dmul_rn(know_var, inv_k);
    out[r * 3 + 2] = mean_data_var;
  } else if (kind == static_cast<int>(Boosting::VirtualUncertaintyKind::kBinary)) {
    double mean_p = 0.0;
    double data_ent = 0.0;
    for (int m = 0; m < num_members; ++m) {
      const double p = in_kmc[static_cast<int64_t>(m) * member_stride + row_base];
      mean_p = __dadd_rn(mean_p, p);
      data_ent = __dadd_rn(data_ent, __dadd_rn(VEEntropyTerm(p), VEEntropyTerm(__dsub_rn(1.0, p))));
    }
    mean_p = __dmul_rn(mean_p, inv_k);
    data_ent = __dmul_rn(data_ent, inv_k);
    const double total_ent = __dadd_rn(VEEntropyTerm(mean_p), VEEntropyTerm(__dsub_rn(1.0, mean_p)));
    const double know_mi = __dsub_rn(total_ent, data_ent);
    out[r * 3] = mean_p;
    out[r * 3 + 1] = know_mi > 0.0 ? know_mi : 0.0;
    out[r * 3 + 2] = data_ent;
  } else if (kind == static_cast<int>(Boosting::VirtualUncertaintyKind::kMulticlass)) {
    double data_ent = 0.0;
    for (int m = 0; m < num_members; ++m) {
      const int64_t pos = static_cast<int64_t>(m) * member_stride + row_base;
      for (int c = 0; c < num_output; ++c) {
        data_ent = __dadd_rn(data_ent, VEEntropyTerm(in_kmc[pos + c]));
      }
    }
    data_ent = __dmul_rn(data_ent, inv_k);
    double total_ent = 0.0;
    for (int c = 0; c < num_output; ++c) {
      double mean_pc = 0.0;
      for (int m = 0; m < num_members; ++m) {
        mean_pc = __dadd_rn(mean_pc, in_kmc[static_cast<int64_t>(m) * member_stride + row_base + c]);
      }
      mean_pc = __dmul_rn(mean_pc, inv_k);
      total_ent = __dadd_rn(total_ent, VEEntropyTerm(mean_pc));
    }
    const double know_mi = __dsub_rn(total_ent, data_ent);
    out[r * 3] = total_ent;
    out[r * 3 + 1] = know_mi > 0.0 ? know_mi : 0.0;
    out[r * 3 + 2] = data_ent;
  } else {
    double* dst = out + r * static_cast<int64_t>(2 * num_output);
    for (int c = 0; c < num_output; ++c) {
      double mean = 0.0;
      for (int m = 0; m < num_members; ++m) {
        mean = __dadd_rn(mean, in_kmc[static_cast<int64_t>(m) * member_stride + row_base + c]);
      }
      mean = __dmul_rn(mean, inv_k);
      double var = 0.0;
      for (int m = 0; m < num_members; ++m) {
        const double d = __dsub_rn(in_kmc[static_cast<int64_t>(m) * member_stride + row_base + c], mean);
        var = __dadd_rn(var, __dmul_rn(d, d));
      }
      dst[2 * c] = mean;
      dst[2 * c + 1] = __dmul_rn(var, inv_k);
    }
  }
}

}  // namespace

void LaunchPairwiseCombineKernel(const double* partials, int64_t cells, int num_spans,
                                 const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  const size_t combine_smem = CombineSharedBytes(num_spans);
  PairwiseCombineKernel<<<Blocks(cells, kCombineBlockSize), kCombineBlockSize, combine_smem, stream>>>(
      partials, cells, num_spans, conv, out);
}

void LaunchScalarConvertKernel(double* out, int64_t n, const ScalarOutputConversion& conv, cudaStream_t stream) {
  if (n <= 0 || !HasScalarConversion(conv)) {
    return;
  }
  ConvertElementwiseKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(out, n, conv);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchConvertOutputKernel(double* out, int64_t num_row, int num_output,
                               const Boosting::OutputConversion& conv, cudaStream_t stream) {
  if (num_row <= 0 || num_output <= 0 || conv.is_noop()) {
    return;
  }
  const double avg_div = conv.average_divisor > 1 ? static_cast<double>(conv.average_divisor) : 1.0;
  if (conv.kind == Boosting::OutputConversion::kSoftmax) {
    if (num_output <= 4) {
      constexpr int kW = 4;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 8) {
      constexpr int kW = 8;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 16) {
      constexpr int kW = 16;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 32) {
      constexpr int kW = 32;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else {
      constexpr int kWarpsPerBlock = kRowBlockSize / 32;
      ConvertSoftmaxLargeKernel<<<Blocks(num_row, kWarpsPerBlock), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else if (conv.kind == Boosting::OutputConversion::kNormalize) {
    if (num_output <= 4) {
      constexpr int kW = 4;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 8) {
      constexpr int kW = 8;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 16) {
      constexpr int kW = 16;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 32) {
      constexpr int kW = 32;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else {
      constexpr int kWarpsPerBlock = kRowBlockSize / 32;
      ConvertNormalizeLargeKernel<<<Blocks(num_row, kWarpsPerBlock), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else if (conv.kind == Boosting::OutputConversion::kMeanVariance) {
    ConvertMeanVarianceKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
        out, num_row, avg_div);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else if (conv.kind == Boosting::OutputConversion::kSortQuantiles) {
    ConvertSortQuantilesKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
        out, num_row, num_output, avg_div);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else if (conv.kind == Boosting::OutputConversion::kDistributional) {
    const unsigned int blocks = std::min(Blocks(num_row, kRowBlockSize), 65535u);
    ConvertDistributionalKernel<<<blocks, kRowBlockSize, 0, stream>>>(
        out, num_row, num_output, static_cast<int>(conv.param + 0.5), avg_div);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    ScalarOutputConversion scalar;
    scalar.kind = static_cast<int>(conv.kind);
    scalar.param = conv.param;
    scalar.avg_div = avg_div;
    LaunchScalarConvertKernel(out, num_row * num_output, scalar, stream);
  }
}

void LaunchVirtualEnsemblePrefixSumKernel(double* segments, int64_t num_row, int num_members,
                                          int num_output, cudaStream_t stream) {
  const int64_t cells = num_row * static_cast<int64_t>(num_output);
  if (cells <= 0 || num_members <= 1) {
    return;
  }
  VirtualEnsemblePrefixSumKernel<<<Blocks(cells, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      segments, cells, num_members);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchVirtualEnsembleTransposeKernel(const double* members_kmc, double* out_rmc,
                                          int64_t num_row, int num_members, int num_output,
                                          cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(num_members) * static_cast<int64_t>(num_output);
  if (total <= 0) {
    return;
  }
  VirtualEnsembleTransposeKernel<<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      members_kmc, out_rmc, num_row, num_members, num_output);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchVirtualEnsembleUncertaintyKernel(const double* members_kmc, double* out,
                                            int64_t num_row, int num_members, int num_output,
                                            Boosting::VirtualUncertaintyKind kind,
                                            cudaStream_t stream) {
  if (num_row <= 0 || num_members <= 0) {
    return;
  }
  VirtualEnsembleUncertaintyKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      members_kmc, out, num_row, num_members, num_output, static_cast<int>(kind));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

size_t TileWsSharedBytes(const PredictPlan& plan, int num_col, size_t input_elem, int num_tree_per_iteration) {
  size_t bytes = static_cast<size_t>(plan.tile_rows) * (2 * (plan.tile_trees + 1) + num_tree_per_iteration) *
                 sizeof(double);
  if (plan.stage_rows) {
    bytes += static_cast<size_t>(plan.tile_rows) * (std::max(num_col, plan.stage_cols) | 1) * input_elem;
  }
  return bytes;
}

size_t MaxSharedBytesPerBlock() {
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  int bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return static_cast<size_t>(bytes);
}

size_t PairwiseSharedBytes(const PairwisePlan& plan, int num_col, size_t input_elem) {
  const size_t pair_cap = static_cast<size_t>(plan.tile_rows) * plan.out_chunk;
  size_t bytes = (static_cast<size_t>(plan.wave_groups) * (pair_cap | 1) +
                  static_cast<size_t>(plan.wave_groups / plan.seg) * pair_cap +
                  static_cast<size_t>(plan.levels) * pair_cap) * sizeof(double);
  if (plan.stage_rows) {
    bytes += static_cast<size_t>(plan.tile_rows) * (std::max(num_col, plan.stage_cols) | 1) * input_elem;
  }
  return bytes;
}

size_t LeafSharedBytes(const LeafPlan& plan, size_t input_elem) {
  const size_t out_bytes = static_cast<size_t>(plan.tile_rows) * (plan.tile_trees | 1) * sizeof(int32_t);
  if (!plan.stage_rows || plan.stage_cols <= 0) {
    return out_bytes;
  }
  const size_t x_bytes = static_cast<size_t>(plan.tile_rows) * (plan.stage_cols | 1) * input_elem;
  return AlignUp16(out_bytes) + x_bytes;
}

size_t ContribScratchWarpBytes(int max_depth) {
  const int subwarp = QuadSHAP::SelectQuadOrder(max_depth);
  const size_t stack_len = static_cast<size_t>(std::max(0, max_depth)) + 2u;
  // Per-row scratch: stack_len * (56B scalar frame + 24B * subwarp lane vectors), rounded to 16B.
  const size_t per_row = AlignUp16(stack_len * (56u + 24u * static_cast<size_t>(subwarp)));
  return static_cast<size_t>(32) * per_row;
}

template <typename TIn, typename TThr>
void LaunchPredictVectorKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                               int num_tree, int num_output, int sms, size_t max_shared,
                               const EarlyStopConfig& early_stop, double* out, cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  if (forest.has_categorical) {
    cuda_predictor_detail::LaunchPredictVectorByCat<TIn, TThr, true>(
        forest, rows, tree_begin, num_tree, num_output, sms, max_shared, early_stop, out, stream);
  } else {
    cuda_predictor_detail::LaunchPredictVectorByCat<TIn, TThr, false>(
        forest, rows, tree_begin, num_tree, num_output, sms, max_shared, early_stop, out, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictPairwiseKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const PairwisePlan& plan,
                                 const ScalarOutputConversion& conv, double* out, double* partials,
                                 cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  if (num_iteration == 0) {
    const int64_t n = rows.num_row * num_tree_per_iteration;
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, sizeof(double) * n, stream));
    LaunchScalarConvertKernel(out, n, conv, stream);
  } else if (forest.has_categorical) {
    cuda_predictor_detail::LaunchPredictPairwiseByCat<TIn, TThr, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, conv, out, partials, stream);
  } else {
    cuda_predictor_detail::LaunchPredictPairwiseByCat<TIn, TThr, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, conv, out, partials, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictEarlyStopKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                  int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                  cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  if (forest.has_categorical) {
    cuda_predictor_detail::LaunchPredictEarlyStopByCat<TIn, TThr, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
  } else {
    cuda_predictor_detail::LaunchPredictEarlyStopByCat<TIn, TThr, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchPredictVectorKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int,
                                                      int, int, int, size_t, const EarlyStopConfig&, double*,
                                                      cudaStream_t);
template void LaunchPredictVectorKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&, int,
                                                        int, int, int, size_t, const EarlyStopConfig&, double*,
                                                        cudaStream_t);
template void LaunchPredictPairwiseKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int,
                                                        int, int, const PairwisePlan&, const ScalarOutputConversion&,
                                                        double*, double*, cudaStream_t);
template void LaunchPredictPairwiseKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                          int, int, int, const PairwisePlan&,
                                                          const ScalarOutputConversion&, double*, double*,
                                                          cudaStream_t);
template void LaunchPredictEarlyStopKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int,
                                                         int, int, const EarlyStopPlan&, const EarlyStopConfig&,
                                                         const ScalarOutputConversion&, double*, cudaStream_t);
template void LaunchPredictEarlyStopKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                           int, int, int, const EarlyStopPlan&, const EarlyStopConfig&,
                                                           const ScalarOutputConversion&, double*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
