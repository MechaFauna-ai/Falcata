/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_common.cuh"
#include "../../objective/distributional_math.hpp"
#include "../../objective/multi_quantile_math.hpp"
#include "../../objective/ordinal_cdf_math.hpp"
#include "../../objective/rmse_with_uncertainty_math.hpp"

#ifdef USE_CUDA

#include <algorithm>
#include <cmath>

namespace Falcata {

namespace cuda_predictor_detail {

constexpr int kPDPMaxTargets = 8;
constexpr int kPDPMaxStack = 64;
constexpr int kPDPMaxOutputs = 64;

__device__ __forceinline__ void AtomicAddDouble(double* address, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(address, val);
#else
  using ULL = unsigned long long int;  // NOLINT(runtime/int)
  ULL* address_as_ull = reinterpret_cast<ULL*>(address);
  ULL old = *address_as_ull;
  ULL assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

template <int BLOCK_SIZE>
__device__ __forceinline__ double BlockReduceSumDouble(double val, double* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = __dadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  double out = 0.0;
  if (tid == 0) {
    constexpr int kNumWarps = BLOCK_SIZE / 32;
    for (int w = 0; w < kNumWarps; ++w) {
      out = __dadd_rn(out, smem[w]);
    }
  }
  return out;
}

template <bool HAS_CAT, bool VECTOR_LEAF>
__global__ void PredictPDPRecursionKernel(const DeviceForestView<double> forest,
                                          int tree_begin,
                                          int num_iteration,
                                          int num_tree_per_iteration,
                                          const int32_t* __restrict__ target_features,
                                          int num_target_features,
                                          const double* __restrict__ grid_values,
                                          int num_grid_points,
                                          double avg_div,
                                          double* __restrict__ out) {
  constexpr int kBlock = 128;
  __shared__ double s_partials[kBlock];

  const int g = static_cast<int>(blockIdx.x);
  if (g >= num_grid_points) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int num_out = VECTOR_LEAF ? forest.leaf_dim : num_tree_per_iteration;
  const int out_k = static_cast<int>(blockIdx.y);
  if (out_k >= num_out) {
    return;
  }

  int32_t tf[kPDPMaxTargets];
  double gp[kPDPMaxTargets];
  for (int t = 0; t < num_target_features; ++t) {
    tf[t] = target_features[t];
    gp[t] = grid_values[static_cast<int64_t>(g) * num_target_features + t];
  }

  // Contiguous iteration slice per thread so thread-order reduction is deterministic.
  const int iters_per_thread = (num_iteration + kBlock - 1) / kBlock;
  const int i_begin = tid * iters_per_thread;
  const int i_end = min(num_iteration, i_begin + iters_per_thread);

  double acc = 0.0;
  int32_t stk_node[kPDPMaxStack];
  double stk_w[kPDPMaxStack];

  for (int i = i_begin; i < i_end; ++i) {
    const int tree_idx = VECTOR_LEAF ? (tree_begin + i) : (tree_begin + i * num_tree_per_iteration + out_k);
    const int32_t root = forest.tree_root[tree_idx];
    if (root < 0) {
      const int leaf = ~root;
      const double lv = VECTOR_LEAF ? forest.leaf_values[static_cast<int64_t>(leaf) * forest.leaf_dim + out_k]
                                    : forest.leaf_values[leaf];
      acc = __dadd_rn(acc, lv);
      continue;
    }

    int sp = 0;
    stk_node[sp] = root;
    stk_w[sp] = 1.0;
    ++sp;
    while (sp > 0) {
      --sp;
      const int32_t u = stk_node[sp];
      const double w = stk_w[sp];
      if (u < 0) {
        const int leaf = ~u;
        const double lv = VECTOR_LEAF ? forest.leaf_values[static_cast<int64_t>(leaf) * forest.leaf_dim + out_k]
                                      : forest.leaf_values[leaf];
        acc = __dadd_rn(acc, __dmul_rn(w, lv));
        continue;
      }
      const PackedNode<double> n = forest.nodes[u];
      const uint32_t ff = n.feature_flags;
      const int feat = static_cast<int>(ff & kNodeFeatureMask);
      int matched = -1;
      for (int t = 0; t < num_target_features; ++t) {
        if (tf[t] == feat) {
          matched = t;
          break;
        }
      }
      if (matched >= 0) {
        const double x = gp[matched];
        const int child = (HAS_CAT && (ff & kNodeCategorical))
                              ? CategoricalNext(n, x, forest)
                              : NumericalNext<double, double, false>(n, x);
        stk_node[sp] = child;
        stk_w[sp] = w;
        ++sp;
      } else {
        const double2 zf = __ldg(forest.node_zero_frac + u);
        if (zf.y > 0.0) {
          stk_node[sp] = n.right;
          stk_w[sp] = __dmul_rn(w, zf.y);
          ++sp;
        }
        if (zf.x > 0.0) {
          stk_node[sp] = n.left;
          stk_w[sp] = __dmul_rn(w, zf.x);
          ++sp;
        }
      }
    }
  }

  s_partials[tid] = acc;
  __syncthreads();
  if (tid == 0) {
    double total = 0.0;
    for (int t = 0; t < kBlock; ++t) {
      total = __dadd_rn(total, s_partials[t]);
    }
    if (avg_div > 1.0) {
      total = __ddiv_rn(total, avg_div);
    }
    out[static_cast<int64_t>(g) * num_out + out_k] = total;
  }
}

__device__ __forceinline__ void ApplyRowwiseConvertDevice(double* vals, int num_out, int conv_kind,
                                                          double conv_param, double avg_div) {
  if (avg_div > 1.0) {
    for (int k = 0; k < num_out; ++k) {
      vals[k] = __ddiv_rn(vals[k], avg_div);
    }
  }
  if (conv_kind == static_cast<int>(Boosting::OutputConversion::kSoftmax)) {
    double max_v = vals[0];
    for (int k = 1; k < num_out; ++k) {
      if (vals[k] > max_v) {
        max_v = vals[k];
      }
    }
    double sum_exp = 0.0;
    for (int k = 0; k < num_out; ++k) {
      vals[k] = exp(vals[k] - max_v);
      sum_exp += vals[k];
    }
    if (sum_exp > 0.0) {
      for (int k = 0; k < num_out; ++k) {
        vals[k] /= sum_exp;
      }
    }
  } else if (conv_kind == static_cast<int>(Boosting::OutputConversion::kNormalize)) {
    double sum_v = 0.0;
    double max_val = 0.0;
    bool has_nan = false;
    for (int k = 0; k < num_out; ++k) {
      if (isnan(vals[k])) {
        has_nan = true;
      } else {
        const double clamped = vals[k] > 0.0 ? vals[k] : 0.0;
        vals[k] = clamped;
        if (clamped > max_val) {
          max_val = clamped;
        }
        sum_v += clamped;
      }
    }
    if (has_nan) {
      for (int k = 0; k < num_out; ++k) {
        vals[k] = static_cast<double>(NAN);
      }
    } else if (isinf(sum_v) && isfinite(max_val) && max_val > 0.0) {
      double scaled_sum = 0.0;
      for (int k = 0; k < num_out; ++k) {
        vals[k] /= max_val;
        scaled_sum += vals[k];
      }
      for (int k = 0; k < num_out; ++k) {
        vals[k] /= scaled_sum;
      }
    } else if (sum_v > 0.0) {
      for (int k = 0; k < num_out; ++k) {
        vals[k] /= sum_v;
      }
    } else {
      const double uniform = 1.0 / static_cast<double>(num_out);
      for (int k = 0; k < num_out; ++k) {
        vals[k] = uniform;
      }
    }
  } else if (conv_kind == static_cast<int>(Boosting::OutputConversion::kMeanVariance)) {
    if (num_out >= 2) {
      vals[1] = UncertaintyLogStdToVariance(vals[1]);
    }
  } else if (conv_kind == static_cast<int>(Boosting::OutputConversion::kSortQuantiles)) {
    SortQuantilesInPlace(vals, num_out);
  } else if (conv_kind == static_cast<int>(Boosting::OutputConversion::kDistributional)) {
    double raw[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < num_out && c < 3; ++c) {
      raw[c] = vals[c];
    }
    double conv_out[3] = {0.0, 0.0, 0.0};
    DistConvertOutput(static_cast<DistFamily>(static_cast<int>(conv_param + 0.5)), raw, conv_out);
    for (int c = 0; c < num_out && c < 3; ++c) {
      vals[c] = conv_out[c];
    }
  } else if (conv_kind == static_cast<int>(Boosting::OutputConversion::kOrdinalCDF)) {
    OrdinalConvertRow(vals, 1, vals, 1, num_out, static_cast<int>(conv_param));
  }
}

template <typename TIn, bool HAS_CAT, bool VECTOR_LEAF>
__global__ void PredictPDPBruteKernel(const DeviceForestView<double> forest,
                                      const DeviceRows<TIn> rows,
                                      int tree_begin,
                                      int num_iteration,
                                      int num_tree_per_iteration,
                                      const int32_t* __restrict__ target_features,
                                      int num_target_features,
                                      const double* __restrict__ grid_values,
                                      int num_grid_points,
                                      const double* __restrict__ sample_weight,
                                      bool apply_convert,
                                      bool rowwise_convert,
                                      ScalarOutputConversion scalar_conv,
                                      double* __restrict__ out) {
  constexpr int kBlock = 256;
  __shared__ double s_warp[kBlock / 32];

  const int g = static_cast<int>(blockIdx.x);
  if (g >= num_grid_points) {
    return;
  }

  int32_t tf[kPDPMaxTargets];
  double gp[kPDPMaxTargets];
  for (int t = 0; t < num_target_features; ++t) {
    tf[t] = target_features[t];
    gp[t] = grid_values[static_cast<int64_t>(g) * num_target_features + t];
  }

  const int num_out = VECTOR_LEAF ? forest.leaf_dim : num_tree_per_iteration;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * kBlock;
  const int64_t r_start = static_cast<int64_t>(blockIdx.y) * kBlock + static_cast<int64_t>(threadIdx.x);

  auto eval_x = [&](int64_t r, int feat) -> double {
    for (int t = 0; t < num_target_features; ++t) {
      if (tf[t] == feat) {
        return gp[t];
      }
    }
    if (feat < rows.num_col) {
      return static_cast<double>(rows.data[r * rows.row_stride + static_cast<int64_t>(feat) * rows.col_stride]);
    }
    return 0.0;
  };
  auto step_node = [&](int64_t r, int32_t u) -> int32_t {
    const PackedNode<double> n = forest.nodes[u];
    const uint32_t ff = n.feature_flags;
    if (forest.has_oblique && (ff & kNodeOblique)) {
      const auto pdp_row = [&](uint32_t feat) -> double { return eval_x(r, static_cast<int>(feat)); };
      return ObliqueNext<double, double>(n, pdp_row, forest);
    }
    const int feat = static_cast<int>(ff & kNodeFeatureMask);
    const double x = eval_x(r, feat);
    return (HAS_CAT && (ff & kNodeCategorical))
               ? CategoricalNext(n, x, forest)
               : NumericalNext<double, double, false>(n, x);
  };

  if (!VECTOR_LEAF && num_out == 1 && !rowwise_convert) {
    double thread_sum = 0.0;
    for (int64_t r = r_start; r < rows.num_row; r += row_step) {
      const double w = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      if (w == 0.0) {
        continue;
      }
      double score = 0.0;
      for (int i = 0; i < num_iteration; ++i) {
        int32_t u = forest.tree_root[tree_begin + i];
        while (u >= 0) {
          u = step_node(r, u);
        }
        score = __dadd_rn(score, forest.leaf_values[~u]);
      }
      if (apply_convert) {
        score = ApplyScalarOutputConversion(score, scalar_conv);
      }
      thread_sum = __dadd_rn(thread_sum, __dmul_rn(w, score));
    }
    const double block_sum = BlockReduceSumDouble<kBlock>(thread_sum, s_warp);
    if (threadIdx.x == 0 && block_sum != 0.0) {
      AtomicAddDouble(out + g, block_sum);
    }
    return;
  }

  double thread_acc[kPDPMaxOutputs];
  for (int k = 0; k < num_out; ++k) {
    thread_acc[k] = 0.0;
  }
  for (int64_t r = r_start; r < rows.num_row; r += row_step) {
    const double w = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
    if (w == 0.0) {
      continue;
    }
    double vals[kPDPMaxOutputs];
    for (int k = 0; k < num_out; ++k) {
      vals[k] = 0.0;
    }
    if (VECTOR_LEAF) {
      for (int i = 0; i < num_iteration; ++i) {
        int32_t u = forest.tree_root[tree_begin + i];
        while (u >= 0) {
          u = step_node(r, u);
        }
        const int64_t leaf_base = static_cast<int64_t>(~u) * forest.leaf_dim;
        for (int k = 0; k < num_out; ++k) {
          vals[k] = __dadd_rn(vals[k], forest.leaf_values[leaf_base + k]);
        }
      }
    } else {
      for (int i = 0; i < num_iteration; ++i) {
        for (int k = 0; k < num_out; ++k) {
          int32_t u = forest.tree_root[tree_begin + i * num_tree_per_iteration + k];
          while (u >= 0) {
            u = step_node(r, u);
          }
          vals[k] = __dadd_rn(vals[k], forest.leaf_values[~u]);
        }
      }
    }
    if (apply_convert) {
      if (rowwise_convert) {
        ApplyRowwiseConvertDevice(vals, num_out, scalar_conv.kind, scalar_conv.param, scalar_conv.avg_div);
      } else {
        for (int k = 0; k < num_out; ++k) {
          vals[k] = ApplyScalarOutputConversion(vals[k], scalar_conv);
        }
      }
    }
    for (int k = 0; k < num_out; ++k) {
      thread_acc[k] = __dadd_rn(thread_acc[k], __dmul_rn(w, vals[k]));
    }
  }

  for (int k = 0; k < num_out; ++k) {
    const double block_sum = BlockReduceSumDouble<kBlock>(thread_acc[k], s_warp);
    if (threadIdx.x == 0 && block_sum != 0.0) {
      AtomicAddDouble(out + static_cast<int64_t>(g) * num_out + k, block_sum);
    }
    __syncthreads();
  }
}

}  // namespace cuda_predictor_detail

void LaunchPredictPDPRecursionKernel(const DeviceForestView<double>& forest,
                                     int tree_begin,
                                     int num_iteration,
                                     int num_tree_per_iteration,
                                     const int32_t* target_features,
                                     int num_target_features,
                                     const double* grid_values,
                                     int num_grid_points,
                                     double avg_div,
                                     double* out,
                                     cudaStream_t stream) {
  if (num_grid_points <= 0 || num_iteration <= 0) {
    return;
  }
  const int num_out = (forest.leaf_dim > 1) ? forest.leaf_dim : num_tree_per_iteration;
  const dim3 grid(static_cast<uint32_t>(num_grid_points), static_cast<uint32_t>(num_out));
  const bool vec = (forest.leaf_dim > 1);
  if (forest.has_categorical) {
    if (vec) {
      cuda_predictor_detail::PredictPDPRecursionKernel<true, true><<<grid, 128, 0, stream>>>(
          forest, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, avg_div, out);
    } else {
      cuda_predictor_detail::PredictPDPRecursionKernel<true, false><<<grid, 128, 0, stream>>>(
          forest, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, avg_div, out);
    }
  } else {
    if (vec) {
      cuda_predictor_detail::PredictPDPRecursionKernel<false, true><<<grid, 128, 0, stream>>>(
          forest, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, avg_div, out);
    } else {
      cuda_predictor_detail::PredictPDPRecursionKernel<false, false><<<grid, 128, 0, stream>>>(
          forest, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, avg_div, out);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn>
void LaunchPredictPDPBruteKernel(const DeviceForestView<double>& forest,
                                 const DeviceRows<TIn>& rows,
                                 int tree_begin,
                                 int num_iteration,
                                 int num_tree_per_iteration,
                                 const int32_t* target_features,
                                 int num_target_features,
                                 const double* grid_values,
                                 int num_grid_points,
                                 const double* sample_weight,
                                 bool apply_convert,
                                 bool rowwise_convert,
                                 const ScalarOutputConversion& scalar_conv,
                                 double* out,
                                 cudaStream_t stream) {
  if (num_grid_points <= 0 || rows.num_row <= 0) {
    return;
  }
  const int64_t blocks_y = std::max<int64_t>(1, std::min<int64_t>((rows.num_row + 255) / 256, 256));
  const dim3 grid(static_cast<uint32_t>(num_grid_points), static_cast<uint32_t>(blocks_y));
  const bool vec = (forest.leaf_dim > 1);
  if (forest.has_categorical) {
    if (vec) {
      cuda_predictor_detail::PredictPDPBruteKernel<TIn, true, true><<<grid, 256, 0, stream>>>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, sample_weight,
          apply_convert, rowwise_convert, scalar_conv, out);
    } else {
      cuda_predictor_detail::PredictPDPBruteKernel<TIn, true, false><<<grid, 256, 0, stream>>>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, sample_weight,
          apply_convert, rowwise_convert, scalar_conv, out);
    }
  } else {
    if (vec) {
      cuda_predictor_detail::PredictPDPBruteKernel<TIn, false, true><<<grid, 256, 0, stream>>>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, sample_weight,
          apply_convert, rowwise_convert, scalar_conv, out);
    } else {
      cuda_predictor_detail::PredictPDPBruteKernel<TIn, false, false><<<grid, 256, 0, stream>>>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, target_features,
          num_target_features, grid_values, num_grid_points, sample_weight,
          apply_convert, rowwise_convert, scalar_conv, out);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchPredictPDPBruteKernel<float>(const DeviceForestView<double>&, const DeviceRows<float>&, int, int,
                                                 int, const int32_t*, int, const double*, int, const double*, bool,
                                                 bool, const ScalarOutputConversion&, double*, cudaStream_t);

template void LaunchPredictPDPBruteKernel<double>(const DeviceForestView<double>&, const DeviceRows<double>&, int, int,
                                                  int, const int32_t*, int, const double*, int, const double*, bool,
                                                  bool, const ScalarOutputConversion&, double*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
