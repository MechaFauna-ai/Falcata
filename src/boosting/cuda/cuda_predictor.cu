/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor.hpp"
#include "cuda_predictor_common.cuh"
#include <Falcata/utils/quadrature_shap.h>
#include "../../objective/distributional_math.hpp"
#include "../../objective/multi_quantile_math.hpp"
#include "../../objective/ordinal_cdf_math.hpp"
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

__global__ void ConvertOrdinalCDFKernel(double* out, int64_t num_row, int num_output, int num_lower, double avg_div) {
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
  OrdinalConvertRow(p, 1, p, 1, num_output, num_lower);
}

constexpr int kOrdinalMeanFusedMaxOutputs = 64;

__global__ void ConvertOrdinalCDFToMeanFusedKernel(const double* __restrict__ raw, int64_t num_row, int num_output,
                                                   int num_lower, double avg_div, const double* __restrict__ coef,
                                                   double center, double* __restrict__ out_mean) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= num_row) {
    return;
  }
  const double* src = raw + row * static_cast<int64_t>(num_output);
  double probs[kOrdinalMeanFusedMaxOutputs];
  if (avg_div > 1.0) {
    for (int c = 0; c < num_output; ++c) {
      probs[c] = __ddiv_rn(src[c], avg_div);
    }
    OrdinalConvertRow(probs, 1, probs, 1, num_output, num_lower);
  } else {
    OrdinalConvertRow(src, 1, probs, 1, num_output, num_lower);
  }
  out_mean[row] = OrdinalExpectedValue(probs, 1, coef, num_output, center);
}

__global__ void OrdinalExpectedValueRowKernel(const double* __restrict__ probabilities, int64_t num_row,
                                              int num_output, const double* __restrict__ coef, double center,
                                              double* __restrict__ out_mean) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_row; row += stride) {
    out_mean[row] = OrdinalExpectedValue(probabilities + row * static_cast<int64_t>(num_output), 1, coef, num_output,
                                         center);
  }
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

namespace {

__global__ void ValidateOffsetKernel(const double* offset, int64_t num_offset, bool is_exposure, int* invalid) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_offset) {
    return;
  }
  const double value = offset[i];
  if (!isfinite(value) || (is_exposure && value <= 0.0)) {
    *invalid = 1;
  }
}

__global__ void ApplyOffsetKernel(const double* scores, int64_t num_row, int num_output, double divisor,
                                  const double* offset, bool offset_per_row, bool is_exposure, bool from_prediction,
                                  bool convert_back, ScalarOutputConversion conv, double* out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_row * num_output) {
    return;
  }
  const double value = offset[offset_per_row ? i / num_output : 0];
  const double add = is_exposure ? log(value) : value;
  if (!from_prediction) {
    if (conv.kind == Boosting::OutputConversion::kSoftmax) {
      out[i] = scores[i] / divisor;  // an offset common to all classes cancels; a large one would round the scores
      return;
    }
    out[i] = scores[i] / divisor + add;
    return;
  }
  if (add == 0.0 && convert_back) {
    out[i] = scores[i];
    return;
  }
  const bool negate = Boosting::OutputToMargin::Negate(conv.kind, scores[i]);
  double result = Boosting::OutputToMargin::Convert(conv.kind, conv.param, negate ? -scores[i] : scores[i]) + add;
  if (convert_back) {
    result = ApplyScalarOutputConversion(result, conv);
    result = negate ? -result : result;
  }
  out[i] = result;
}

}  // namespace

void LaunchValidateOffsetKernel(const double* offset, int64_t num_offset, bool is_exposure, int* invalid,
                                cudaStream_t stream) {
  if (num_offset <= 0) {
    return;
  }
  ValidateOffsetKernel<<<Blocks(num_offset, kRowBlockSize), kRowBlockSize, 0, stream>>>(offset, num_offset,
                                                                                        is_exposure, invalid);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchApplyOffsetKernel(const double* scores, int64_t num_row, int num_output, double divisor,
                             const double* offset, bool offset_per_row, bool is_exposure, bool from_prediction,
                             bool convert_back, const ScalarOutputConversion& conv, double* out,
                             cudaStream_t stream) {
  ApplyOffsetKernel<<<Blocks(num_row * num_output, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      scores, num_row, num_output, divisor, offset, offset_per_row, is_exposure, from_prediction, convert_back, conv,
      out);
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
  } else if (conv.kind == Boosting::OutputConversion::kOrdinalCDF) {
    ConvertOrdinalCDFKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
        out, num_row, num_output, static_cast<int>(conv.param), avg_div);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    ScalarOutputConversion scalar;
    scalar.kind = static_cast<int>(conv.kind);
    scalar.param = conv.param;
    scalar.avg_div = avg_div;
    LaunchScalarConvertKernel(out, num_row * num_output, scalar, stream);
  }
}

void LaunchConvertOrdinalCDFToMeanKernel(double* raw, int64_t num_row, int num_output, int num_lower,
                                         double avg_div, const double* coef, double center, double* out_mean,
                                         cudaStream_t stream) {
  if (num_row <= 0 || num_output <= 0) {
    return;
  }
  if (num_output <= kOrdinalMeanFusedMaxOutputs) {
    ConvertOrdinalCDFToMeanFusedKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
        raw, num_row, num_output, num_lower, avg_div, coef, center, out_mean);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    ConvertOrdinalCDFKernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
        raw, num_row, num_output, num_lower, avg_div);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    LaunchOrdinalExpectedValueKernel(raw, num_row, num_output, coef, center, out_mean, stream);
  }
}

void LaunchOrdinalExpectedValueKernel(const double* probabilities, int64_t num_row, int num_output,
                                      const double* coef, double center, double* out_mean, cudaStream_t stream) {
  if (num_row <= 0 || num_output <= 0) {
    return;
  }
  const unsigned int blocks = std::min(Blocks(num_row, kRowBlockSize), 1u << 20);
  OrdinalExpectedValueRowKernel<<<blocks, kRowBlockSize, 0, stream>>>(
      probabilities, num_row, num_output, coef, center, out_mean);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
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

// ------------------------------------------------------------------ CompositeBoosting device helpers

namespace {

__global__ void FillDoubleKernel(double* out, int64_t n, double value) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = value;
  }
}

__global__ void AddClippedScaledKernel(double* acc, const double* term, int64_t n, bool has_clip,
                                       double clip_lo, double clip_hi, double weight, bool has_acc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  double v = term[i];
  if (has_clip) {
    if (v < clip_lo) v = clip_lo;
    if (v > clip_hi) v = clip_hi;
  }
  const double scaled = (weight == 1.0) ? v : __dmul_rn(weight, v);
  acc[i] = has_acc ? __dadd_rn(acc[i], scaled) : scaled;
}

__global__ void AddLog1pTermKernel(double* acc, const double* z_in, int64_t n_rows, double weight,
                                   double smearing, double z_lo, double z_hi, bool has_acc) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= n_rows) {
    return;
  }
  double z = z_in[r];
  if (z < z_lo) z = z_lo;
  if (z > z_hi) z = z_hi;
  const double y_inv = __dmul_rn(weight, __dsub_rn(__dmul_rn(exp(z), smearing), 1.0));
  acc[r] = has_acc ? __dadd_rn(acc[r], y_inv) : y_inv;
}

// host version: MeanSignedMagnitude in signed_magnitude.hpp
__global__ void AddSignedMagnitudeKernel(double* acc, const double* size_raw, const double* direction_raw,
                                         int64_t n_rows, int num_pairs, double weight, double cap, bool has_acc) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= n_rows) {
    return;
  }
  const double* size_row = size_raw + r * num_pairs;
  const double* direction_row = direction_raw + r * num_pairs;
  double sum = 0.0;
  for (int k = 0; k < num_pairs; ++k) {
    double m = size_row[k];
    if (m < 0.0) m = 0.0;
    if (cap > 0.0 && m > cap) m = cap;
    sum = __dadd_rn(sum, __dmul_rn(m, tanh(__dmul_rn(0.5, direction_row[k]))));
  }
  const double v = __dmul_rn(weight, sum / static_cast<double>(num_pairs));
  acc[r] = has_acc ? __dadd_rn(acc[r], v) : v;
}

template <typename TIn>
__global__ void AssembleL2MetaKernel(const double* fam_raw, const double* weights, int k_families,
                                     double l2_intercept, double sig_scale, const TIn* raw_data,
                                     int32_t raw_num_col, int64_t raw_row_stride, int64_t raw_col_stride,
                                     const int32_t* top_col_indices, int n_top_cols, int64_t num_row,
                                     double* out_z_l1, float* out_meta_f32) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int l2_width = 5 + k_families + n_top_cols;
  const double* fraw = fam_raw + r * static_cast<int64_t>(k_families);
  float* mrow = out_meta_f32 + r * static_cast<int64_t>(l2_width);

  double dot = 0.0;
  double f_sum = 0.0;
  double f_min = static_cast<double>(INFINITY);
  double f_max = -static_cast<double>(INFINITY);
  bool any_nan = false;
  for (int j = 0; j < k_families; ++j) {
    const double fs = (sig_scale != 1.0) ? __dmul_rn(fraw[j], sig_scale) : fraw[j];
    if (isnan(fs)) {
      any_nan = true;
    } else {
      if (fs < f_min) f_min = fs;
      if (fs > f_max) f_max = fs;
    }
    f_sum = __dadd_rn(f_sum, fs);
    dot = __dadd_rn(dot, __dmul_rn(fs, weights[j]));
    mrow[5 + j] = static_cast<float>(fs);
  }
  const double z_l1 = __dadd_rn(dot, l2_intercept);
  double f_std = static_cast<double>(NAN);
  double f_spread = static_cast<double>(NAN);
  if (any_nan) {
    f_min = static_cast<double>(NAN);
    f_max = static_cast<double>(NAN);
  } else {
    const double f_mean = __ddiv_rn(f_sum, static_cast<double>(k_families));
    double sq_sum = 0.0;
    for (int j = 0; j < k_families; ++j) {
      const double fs = (sig_scale != 1.0) ? __dmul_rn(fraw[j], sig_scale) : fraw[j];
      const double d = __dsub_rn(fs, f_mean);
      sq_sum = __dadd_rn(sq_sum, __dmul_rn(d, d));
    }
    const double var = __ddiv_rn(sq_sum, static_cast<double>(k_families));
    f_std = isnan(var) ? static_cast<double>(NAN) : sqrt(var > 0.0 ? var : 0.0);
    f_spread = __dsub_rn(f_max, f_min);
  }
  mrow[0] = static_cast<float>(z_l1);
  mrow[1] = static_cast<float>(f_std);
  mrow[2] = static_cast<float>(f_min);
  mrow[3] = static_cast<float>(f_max);
  mrow[4] = static_cast<float>(f_spread);
  const int base = 5 + k_families;
  const TIn* row_base = raw_data + r * raw_row_stride;
  for (int i = 0; i < n_top_cols; ++i) {
    const int32_t c = top_col_indices[i];
    const TIn v = (c >= 0 && c < raw_num_col) ? row_base[static_cast<int64_t>(c) * raw_col_stride] : TIn(0);
    mrow[base + i] = static_cast<float>(v);
  }
  out_z_l1[r] = z_l1;
}

__global__ void CombineL2Kernel(const double* z_l1, const double* delta, int64_t num_row,
                                double sig_scale, double* out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const double z = z_l1[r];
  const double base_margin = (sig_scale != 1.0) ? __ddiv_rn(z, sig_scale) : z;
  out[r] = __dadd_rn(base_margin, delta[r]);
}

__global__ void AddScalarInterceptKernel(double* acc, int64_t n, double intercept, bool has_acc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  acc[i] = has_acc ? __dadd_rn(acc[i], intercept) : intercept;
}

__global__ void AddClassInterceptsKernel(double* acc, const double* class_intercepts, int64_t num_row,
                                         int num_class, bool has_acc) {
  const int64_t total = num_row * static_cast<int64_t>(num_class);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) {
    return;
  }
  const int c = static_cast<int>(i % num_class);
  const double b = class_intercepts[c];
  acc[i] = has_acc ? __dadd_rn(acc[i], b) : b;
}

__global__ void FoldContribKernel(const double* contrib, int32_t num_model_features, int32_t num_input_features,
                                  const int64_t* offsets, const int32_t* cols, const double* shares, double weight,
                                  int64_t num_output_row, double* out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_output_row) {
    return;
  }
  const double* src = contrib + i * (static_cast<int64_t>(num_model_features) + 1);
  double* dst = out + i * (static_cast<int64_t>(num_input_features) + 1);
  for (int32_t f = 0; f < num_model_features; ++f) {
    const double v = src[f];
    if (v == 0.0) {
      continue;
    }
    for (int64_t t = offsets[f]; t < offsets[f + 1]; ++t) {
      dst[cols[t]] = __dadd_rn(dst[cols[t]], __dmul_rn(weight, __dmul_rn(v, shares[t])));
    }
  }
  dst[num_input_features] = __dadd_rn(dst[num_input_features], __dmul_rn(weight, src[num_model_features]));
}

__global__ void ScaleContribInPlaceKernel(double* contrib, int32_t num_features, double weight,
                                          int64_t num_output_row) {
  const int64_t stride = static_cast<int64_t>(num_features) + 1;
  const int64_t total = num_output_row * stride;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t col = idx % stride;
  const double v = contrib[idx];
  if (col < num_features) {
    contrib[idx] = (v == 0.0) ? 0.0 : __dadd_rn(0.0, __dmul_rn(weight, v));
  } else {
    contrib[idx] = __dadd_rn(0.0, __dmul_rn(weight, v));
  }
}

__global__ void DivDoubleKernel(double* out, int64_t n, double denom) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = __ddiv_rn(out[i], denom);
  }
}

template <typename TIn>
__global__ void GatherFloatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                                      int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                                      int64_t num_row, float* out_f32) {
  const int64_t total = num_row * static_cast<int64_t>(num_cols);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t r = idx / num_cols;
  const int32_t j = static_cast<int32_t>(idx - r * num_cols);
  const int32_t c = col_indices[j];
  const TIn v = (c >= 0 && c < raw_num_col)
                    ? raw_data[r * raw_row_stride + static_cast<int64_t>(c) * raw_col_stride]
                    : TIn(0);
  out_f32[idx] = static_cast<float>(v);
}

template <typename TIn>
__global__ void GatherCatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                                    int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                                    int64_t num_row, int32_t* out_i32) {
  const int64_t total = num_row * static_cast<int64_t>(num_cols);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t r = idx / num_cols;
  const int32_t j = static_cast<int32_t>(idx - r * num_cols);
  const int32_t c = col_indices[j];
  const double v = (c >= 0 && c < raw_num_col)
                       ? static_cast<double>(raw_data[r * raw_row_stride + static_cast<int64_t>(c) * raw_col_stride])
                       : 0.0;
  if (isfinite(v) && v >= 0.0 && v <= 2147483647.0) {
    out_i32[idx] = static_cast<int32_t>(rint(v));
  } else {
    out_i32[idx] = -1;
  }
}

template <typename TIn>
__global__ void CopyPadMatrixKernel(const TIn* src, int64_t num_row, int32_t src_cols, int64_t src_row_stride,
                                    int64_t src_col_stride, int32_t dst_cols, TIn* dst_row_major) {
  const int64_t total = num_row * static_cast<int64_t>(dst_cols);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t r = idx / dst_cols;
  const int32_t c = static_cast<int32_t>(idx - r * dst_cols);
  dst_row_major[idx] = (c < src_cols) ? src[r * src_row_stride + static_cast<int64_t>(c) * src_col_stride] : TIn(0);
}

// Device-resident RFF prediction matching rff_detail::TransformRow + RFFKernelModelData::PredictRaw.
template <typename TIn>
__global__ void PredictRFFKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                                 int64_t raw_col_stride, const int32_t* col_indices, int32_t D, int32_t K, int32_t C,
                                 const double* mu, const double* inv_sd, const double* W, const double* b,
                                 const double* weights, double scale_rff, double intercept, double rff_weight,
                                 bool has_acc, int64_t num_row, double* acc) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int64_t P = 1 + static_cast<int64_t>(D) + static_cast<int64_t>(K);
  const TIn* row_base = raw_data + r * raw_row_stride;
  auto eval_x_std = [&](int32_t j) -> double {
    const int32_t c = col_indices[j];
    const float xf = (c >= 0 && c < raw_num_col)
                         ? static_cast<float>(row_base[static_cast<int64_t>(c) * raw_col_stride])
                         : 0.0f;
    const double xv = static_cast<double>(xf);
    const double isd = inv_sd[j];
    if (!isfinite(xv) || isd == 0.0) {
      return 0.0;
    }
    double s = __dmul_rn(__dsub_rn(xv, mu[j]), isd);
    if (s > 6.0) s = 6.0;
    else if (s < -6.0) s = -6.0;
    return s;
  };
  double* out_row = acc + r * static_cast<int64_t>(C);
  for (int32_t cls = 0; cls < C; ++cls) {
    const double* wc = weights + static_cast<int64_t>(cls) * P;
    double pred = wc[0];
    for (int32_t j = 0; j < D; ++j) {
      pred = __dadd_rn(pred, __dmul_rn(wc[1 + j], eval_x_std(j)));
    }
    for (int32_t k = 0; k < K; ++k) {
      const double* Wk = W + static_cast<int64_t>(k) * static_cast<int64_t>(D);
      double dot = b[k];
      for (int32_t j = 0; j < D; ++j) {
        dot = __dadd_rn(dot, __dmul_rn(Wk[j], eval_x_std(j)));
      }
      const double zr = __dmul_rn(scale_rff, cos(dot));
      pred = __dadd_rn(pred, __dmul_rn(wc[1 + D + k], zr));
    }
    if (intercept != 0.0) {
      pred = __dadd_rn(pred, intercept);
    }
    const double scaled = (rff_weight == 1.0) ? pred : __dmul_rn(rff_weight, pred);
    out_row[cls] = has_acc ? __dadd_rn(out_row[cls], scaled) : scaled;
  }
}

}  // namespace

void LaunchFillDoubleKernel(double* out, int64_t n, double value, cudaStream_t stream) {
  if (n <= 0) return;
  FillDoubleKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(out, n, value);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchAddClippedScaledKernel(double* acc, const double* term, int64_t n, bool has_clip,
                                  double clip_lo, double clip_hi, double weight, bool has_acc,
                                  cudaStream_t stream) {
  if (n <= 0) return;
  AddClippedScaledKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      acc, term, n, has_clip, clip_lo, clip_hi, weight, has_acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchAddLog1pTermKernel(double* acc, const double* z_in, int64_t n_rows, double weight,
                              double smearing, double z_lo, double z_hi, bool has_acc,
                              cudaStream_t stream) {
  if (n_rows <= 0) return;
  AddLog1pTermKernel<<<Blocks(n_rows, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      acc, z_in, n_rows, weight, smearing, z_lo, z_hi, has_acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchAddSignedMagnitudeKernel(double* acc, const double* size_raw, const double* direction_raw, int64_t n_rows,
                                    int num_pairs, double weight, double cap, bool has_acc, cudaStream_t stream) {
  if (n_rows <= 0) return;
  AddSignedMagnitudeKernel<<<Blocks(n_rows, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      acc, size_raw, direction_raw, n_rows, num_pairs, weight, cap, has_acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchAssembleL2MetaKernel(const double* fam_raw, const double* weights, int k_families,
                                double l2_intercept, double sig_scale, const TIn* raw_data,
                                int32_t raw_num_col, int64_t raw_row_stride, int64_t raw_col_stride,
                                const int32_t* top_col_indices, int n_top_cols, int64_t num_row,
                                double* out_z_l1, float* out_meta_f32, cudaStream_t stream) {
  if (num_row <= 0) return;
  AssembleL2MetaKernel<TIn><<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      fam_raw, weights, k_families, l2_intercept, sig_scale, raw_data, raw_num_col,
      raw_row_stride, raw_col_stride, top_col_indices, n_top_cols, num_row, out_z_l1, out_meta_f32);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchCombineL2Kernel(const double* z_l1, const double* delta, int64_t num_row,
                           double sig_scale, double* out, cudaStream_t stream) {
  if (num_row <= 0) return;
  CombineL2Kernel<<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      z_l1, delta, num_row, sig_scale, out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchAddScalarInterceptKernel(double* acc, int64_t n, double intercept, bool has_acc,
                                    cudaStream_t stream) {
  if (n <= 0) return;
  AddScalarInterceptKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      acc, n, intercept, has_acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchAddClassInterceptsKernel(double* acc, const double* class_intercepts, int64_t num_row,
                                    int num_class, bool has_acc, cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(num_class);
  if (total <= 0) return;
  AddClassInterceptsKernel<<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      acc, class_intercepts, num_row, num_class, has_acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchFoldContribKernel(const double* contrib, int32_t num_model_features, int32_t num_input_features,
                             const int64_t* offsets, const int32_t* cols, const double* shares, double weight,
                             int64_t num_row, int num_class, double* out, cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(num_class);
  if (total <= 0) return;
  FoldContribKernel<<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      contrib, num_model_features, num_input_features, offsets, cols, shares, weight, total, out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchScaleContribInPlaceKernel(double* contrib, int32_t num_features, double weight,
                                     int64_t num_row, int num_class, cudaStream_t stream) {
  const int64_t total_rows = num_row * static_cast<int64_t>(num_class);
  const int64_t total = total_rows * (static_cast<int64_t>(num_features) + 1);
  if (total <= 0) return;
  ScaleContribInPlaceKernel<<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      contrib, num_features, weight, total_rows);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchDivDoubleKernel(double* out, int64_t n, double denom, cudaStream_t stream) {
  if (n <= 0) return;
  DivDoubleKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(out, n, denom);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchGatherFloatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                                 int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                                 int64_t num_row, float* out_f32, cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(num_cols);
  if (total <= 0) return;
  GatherFloatColsKernel<TIn><<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      raw_data, raw_num_col, raw_row_stride, raw_col_stride, col_indices, num_cols, num_row, out_f32);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchGatherCatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                               int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                               int64_t num_row, int32_t* out_i32, cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(num_cols);
  if (total <= 0) return;
  GatherCatColsKernel<TIn><<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      raw_data, raw_num_col, raw_row_stride, raw_col_stride, col_indices, num_cols, num_row, out_i32);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchCopyPadMatrixKernel(const TIn* src, int64_t num_row, int32_t src_cols, int64_t src_row_stride,
                               int64_t src_col_stride, int32_t dst_cols, TIn* dst_row_major, cudaStream_t stream) {
  const int64_t total = num_row * static_cast<int64_t>(dst_cols);
  if (total <= 0) return;
  CopyPadMatrixKernel<TIn><<<Blocks(total, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      src, num_row, src_cols, src_row_stride, src_col_stride, dst_cols, dst_row_major);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchPredictRFFKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride, int64_t raw_col_stride,
                            const int32_t* col_indices, int32_t D, int32_t K, int32_t C, const double* mu,
                            const double* inv_sd, const double* W, const double* b, const double* weights,
                            double scale_rff, double intercept, double rff_weight, bool has_acc, int64_t num_row,
                            double* acc, cudaStream_t stream) {
  if (num_row <= 0 || C <= 0) return;
  PredictRFFKernel<TIn><<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      raw_data, raw_num_col, raw_row_stride, raw_col_stride, col_indices, D, K, C, mu, inv_sd, W, b, weights,
      scale_rff, intercept, rff_weight, has_acc, num_row, acc);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchAssembleL2MetaKernel<float>(const double*, const double*, int, double, double, const float*,
                                                int32_t, int64_t, int64_t, const int32_t*, int, int64_t,
                                                double*, float*, cudaStream_t);
template void LaunchAssembleL2MetaKernel<double>(const double*, const double*, int, double, double, const double*,
                                                 int32_t, int64_t, int64_t, const int32_t*, int, int64_t,
                                                 double*, float*, cudaStream_t);
template void LaunchGatherFloatColsKernel<float>(const float*, int32_t, int64_t, int64_t, const int32_t*, int32_t,
                                                 int64_t, float*, cudaStream_t);
template void LaunchGatherFloatColsKernel<double>(const double*, int32_t, int64_t, int64_t, const int32_t*, int32_t,
                                                  int64_t, float*, cudaStream_t);
template void LaunchGatherCatColsKernel<float>(const float*, int32_t, int64_t, int64_t, const int32_t*, int32_t,
                                               int64_t, int32_t*, cudaStream_t);
template void LaunchGatherCatColsKernel<double>(const double*, int32_t, int64_t, int64_t, const int32_t*, int32_t,
                                                int64_t, int32_t*, cudaStream_t);
template void LaunchCopyPadMatrixKernel<float>(const float*, int64_t, int32_t, int64_t, int64_t, int32_t, float*,
                                               cudaStream_t);
template void LaunchCopyPadMatrixKernel<double>(const double*, int64_t, int32_t, int64_t, int64_t, int32_t, double*,
                                                cudaStream_t);
template void LaunchPredictRFFKernel<float>(const float*, int32_t, int64_t, int64_t, const int32_t*, int32_t, int32_t,
                                            int32_t, const double*, const double*, const double*, const double*,
                                            const double*, double, double, double, bool, int64_t, double*,
                                            cudaStream_t);
template void LaunchPredictRFFKernel<double>(const double*, int32_t, int64_t, int64_t, const int32_t*, int32_t, int32_t,
                                             int32_t, const double*, const double*, const double*, const double*,
                                             const double*, double, double, double, bool, int64_t, double*,
                                             cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
