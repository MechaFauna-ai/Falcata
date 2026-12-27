/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Falcata {

namespace {

using cuda_predictor_detail::ApplyScalarOutputConversion;
using cuda_predictor_detail::Blocks;
using cuda_predictor_detail::FindLeaf;
using cuda_predictor_detail::HasScalarConversion;
using cuda_predictor_detail::kRowBlockSize;
using cuda_predictor_detail::LeafValueRuntime;
using cuda_predictor_detail::PairwiseFinish;
using cuda_predictor_detail::PairwisePush;

// ------------------------------------------------------------------ GPU-native CSR scatter into dense device tile

template <typename PtrT, typename TIn>
__global__ void ScatterCSRToDenseKernel(const PtrT* __restrict__ indptr,
                                        int64_t base_offset,
                                        const int32_t* __restrict__ indices,
                                        const TIn* __restrict__ data,
                                        int64_t num_row,
                                        int32_t num_col,
                                        TIn* __restrict__ dense) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int64_t start = static_cast<int64_t>(indptr[r]) - base_offset;
  const int64_t end = static_cast<int64_t>(indptr[r + 1]) - base_offset;
  TIn* row_dst = dense + r * static_cast<int64_t>(num_col);
  // Sequential per-row scatter preserves exact last-write-wins semantics for duplicate/unsorted CSR indices.
  for (int64_t k = start; k < end; ++k) {
    const int32_t col = indices[k];
    if (col >= 0 && col < num_col) {
      row_dst[col] = data[k];
    }
  }
}

// ------------------------------------------------------------------ GPU-native direct CSR evaluation (O(nnz) device memory)

template <typename TIn>
struct CSRRow {
  const int32_t* indices;
  const TIn* values;
  int64_t len;

  __device__ __forceinline__ TIn operator()(uint32_t feature) const {
    const int32_t target = static_cast<int32_t>(feature);
    int64_t lo = 0;
    int64_t hi = len;
    while (lo < hi) {
      const int64_t mid = lo + ((hi - lo) >> 1);
      const int32_t c = __ldg(indices + mid);
      if (c < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo < len && __ldg(indices + lo) == target) {
      return __ldg(values + lo);
    }
    return TIn(0);
  }
};

template <typename TIn, typename TThr, bool HAS_CAT>
__global__ void PredictCSRDirectLeafKernel(const DeviceForestView<TThr> forest,
                                           const int64_t* __restrict__ indptr,
                                           const int32_t* __restrict__ indices,
                                           const TIn* __restrict__ data,
                                           int64_t num_row,
                                           int tree_begin,
                                           int num_tree,
                                           int32_t* __restrict__ out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int64_t start = indptr[r];
  const int64_t end = indptr[r + 1];
  const CSRRow<TIn> row{indices + start, data + start, end - start};
  int32_t* row_out = out + r * static_cast<int64_t>(num_tree);
  for (int t = 0; t < num_tree; ++t) {
    const int tree = tree_begin + t;
    const int leaf = FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree);
    row_out[t] = leaf - __ldg(forest.tree_leaf_begin + tree);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT>
__global__ void PredictCSRDirectScalarKernel(const DeviceForestView<TThr> forest,
                                             const int64_t* __restrict__ indptr,
                                             const int32_t* __restrict__ indices,
                                             const TIn* __restrict__ data,
                                             int64_t num_row,
                                             int tree_begin,
                                             int num_iteration,
                                             int num_tree_per_iteration,
                                             bool deterministic,
                                             const EarlyStopConfig early_stop,
                                             const ScalarOutputConversion conv,
                                             double* __restrict__ out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int64_t start = indptr[r];
  const int64_t end = indptr[r + 1];
  const CSRRow<TIn> row{indices + start, data + start, end - start};
  const int K = num_tree_per_iteration;
  double* row_out = out + r * static_cast<int64_t>(K);
  const bool use_es = early_stop.IsActive(num_iteration);
  if (!deterministic && !use_es) {
    // Canonical pairwise order (groups of kPairwiseGroupIterations iterations in tree order, then aligned binary tree),
    // bit-identical to cuda_predictor_pairwise.cuh.
    const int num_groups = (num_iteration + kPairwiseGroupIterations - 1) / kPairwiseGroupIterations;
    double stack[32];
    for (int k = 0; k < K; ++k) {
      for (int g = 0; g < num_groups; ++g) {
        const int it0 = g * kPairwiseGroupIterations;
        const int it_end = min(num_iteration, it0 + kPairwiseGroupIterations);
        double gsum = 0.0;
        for (int it = it0; it < it_end; ++it) {
          const int tree = tree_begin + it * K + k;
          const int leaf = FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree);
          const double v = LeafValueRuntime<TIn, TThr>(forest, row, tree, leaf);
          gsum = __dadd_rn(gsum, v);
        }
        PairwisePush(stack, 1, static_cast<unsigned>(g), gsum);
      }
      double acc = PairwiseFinish(stack, 1, static_cast<unsigned>(num_groups));
      if (HasScalarConversion(conv)) {
        acc = ApplyScalarOutputConversion(acc, conv);
      }
      row_out[k] = acc;
    }
    return;
  }
  for (int k = 0; k < K; ++k) {
    row_out[k] = 0.0;
  }
  const int period = use_es ? early_stop.round_period : num_iteration;
  const double margin = early_stop.margin_threshold;
  for (int it0 = 0; it0 < num_iteration; it0 += period) {
    const int it_end = min(num_iteration, it0 + period);
    for (int it = it0; it < it_end; ++it) {
      for (int k = 0; k < K; ++k) {
        const int tree = tree_begin + it * K + k;
        const int leaf = FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree);
        const double v = LeafValueRuntime<TIn, TThr>(forest, row, tree, leaf);
        row_out[k] = __dadd_rn(row_out[k], v);
      }
    }
    if (use_es && it_end < num_iteration) {
      bool stop = false;
      if (early_stop.mode == EarlyStopConfig::kBinary) {
        stop = (__dmul_rn(2.0, fabs(row_out[0])) > margin);
      } else {
        double largest = row_out[0];
        double second = row_out[1];
        if (second > largest) {
          const double tmp = largest;
          largest = second;
          second = tmp;
        }
        for (int k = 2; k < K; ++k) {
          const double val = row_out[k];
          if (val > largest) {
            second = largest;
            largest = val;
          } else if (val > second) {
            second = val;
          }
        }
        stop = (__dsub_rn(largest, second) > margin);
      }
      if (stop) {
        break;
      }
    }
  }
  if (HasScalarConversion(conv)) {
    for (int k = 0; k < K; ++k) {
      row_out[k] = ApplyScalarOutputConversion(row_out[k], conv);
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT>
__global__ void PredictCSRDirectVectorKernel(const DeviceForestView<TThr> forest,
                                             const int64_t* __restrict__ indptr,
                                             const int32_t* __restrict__ indices,
                                             const TIn* __restrict__ data,
                                             int64_t num_row,
                                             int tree_begin,
                                             int num_tree,
                                             int num_output,
                                             const EarlyStopConfig early_stop,
                                             double* __restrict__ out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  const int64_t start = indptr[r];
  const int64_t end = indptr[r + 1];
  const CSRRow<TIn> row{indices + start, data + start, end - start};
  double* row_out = out + r * static_cast<int64_t>(num_output);
  for (int k = 0; k < num_output; ++k) {
    row_out[k] = 0.0;
  }
  const int64_t leaf_dim = forest.leaf_dim;
  const bool use_es = early_stop.IsActive(num_tree);
  const int period = use_es ? early_stop.round_period : num_tree;
  const double margin = early_stop.margin_threshold;
  for (int t0 = 0; t0 < num_tree; t0 += period) {
    const int t_end = min(num_tree, t0 + period);
    for (int t = t0; t < t_end; ++t) {
      const int tree = tree_begin + t;
      const int leaf = FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree);
      const double* lv = forest.leaf_values + static_cast<int64_t>(leaf) * leaf_dim;
      for (int k = 0; k < num_output; ++k) {
        row_out[k] = __dadd_rn(row_out[k], __ldg(lv + k));
      }
    }
    if (use_es && t_end < num_tree) {
      bool stop = false;
      if (early_stop.mode == EarlyStopConfig::kBinary) {
        stop = (__dmul_rn(2.0, fabs(row_out[0])) > margin);
      } else {
        double largest = row_out[0];
        double second = row_out[1];
        if (second > largest) {
          const double tmp = largest;
          largest = second;
          second = tmp;
        }
        for (int k = 2; k < num_output; ++k) {
          const double val = row_out[k];
          if (val > largest) {
            second = largest;
            largest = val;
          } else if (val > second) {
            second = val;
          }
        }
        stop = (__dsub_rn(largest, second) > margin);
      }
      if (stop) {
        break;
      }
    }
  }
}

// ------------------------------------------------------------------ GPU-native Arrow column unpacker

template <typename TOut>
__global__ void UnpackArrowColumnKernel(const void* __restrict__ d_raw,
                                        const uint8_t* __restrict__ d_valid,
                                        int32_t col_type_int,
                                        int32_t data_bit_offset,
                                        int32_t valid_bit_offset,
                                        int64_t num_row,
                                        TOut* __restrict__ d_out_col) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_row) {
    return;
  }
  if (d_valid != nullptr) {
    const int64_t vbit = r + static_cast<int64_t>(valid_bit_offset);
    if (((d_valid[vbit >> 3] >> (vbit & 7)) & 1u) == 0u) {
      d_out_col[r] = static_cast<TOut>(NAN);
      return;
    }
  }
  const CUDAArrowColType col_type = static_cast<CUDAArrowColType>(col_type_int);
  TOut val = TOut(0);
  switch (col_type) {
    case CUDAArrowColType::kInt8:
      val = static_cast<TOut>(static_cast<const int8_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kInt16:
      val = static_cast<TOut>(static_cast<const int16_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kInt32:
      val = static_cast<TOut>(static_cast<const int32_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kInt64:
      val = static_cast<TOut>(static_cast<const int64_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kUInt8:
      val = static_cast<TOut>(static_cast<const uint8_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kUInt16:
      val = static_cast<TOut>(static_cast<const uint16_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kUInt32:
      val = static_cast<TOut>(static_cast<const uint32_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kUInt64:
      val = static_cast<TOut>(static_cast<const uint64_t*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kFloat32:
      val = static_cast<TOut>(static_cast<const float*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kFloat64:
      val = static_cast<TOut>(static_cast<const double*>(d_raw)[r]);
      break;
    case CUDAArrowColType::kBool: {
      const uint8_t* bits = static_cast<const uint8_t*>(d_raw);
      const int64_t b = r + static_cast<int64_t>(data_bit_offset);
      val = (((bits[b >> 3] >> (b & 7)) & 1u) != 0u) ? TOut(1) : TOut(0);
      break;
    }
    default:
      val = TOut(0);
      break;
  }
  d_out_col[r] = val;
}

}  // namespace

template <typename PtrT, typename TIn>
void LaunchScatterCSRToDenseKernel(const PtrT* d_indptr, int64_t base_offset, const int32_t* d_indices,
                                   const TIn* d_data, int64_t num_row, int32_t num_col, TIn* d_dense,
                                   cudaStream_t stream) {
  if (num_row <= 0 || num_col <= 0) {
    return;
  }
  ScatterCSRToDenseKernel<PtrT, TIn><<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      d_indptr, base_offset, d_indices, d_data, num_row, num_col, d_dense);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictCSRDirectKernel(const DeviceForestView<TThr>& forest, const int64_t* d_indptr,
                                  const int32_t* d_indices, const TIn* d_data, int64_t num_row,
                                  int tree_begin, int num_iteration, int num_tree_per_iteration,
                                  int num_output, int predict_type, bool vector_leaf, bool deterministic,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv,
                                  void* out, cudaStream_t stream) {
  if (num_row <= 0) {
    return;
  }
  const unsigned int grid = Blocks(num_row, kRowBlockSize);
  if (predict_type == C_API_PREDICT_LEAF_INDEX) {
    const int num_tree = num_iteration * num_tree_per_iteration;
    if (num_tree <= 0) {
      return;
    }
    if (forest.has_categorical) {
      PredictCSRDirectLeafKernel<TIn, TThr, true><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_tree, reinterpret_cast<int32_t*>(out));
    } else {
      PredictCSRDirectLeafKernel<TIn, TThr, false><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_tree, reinterpret_cast<int32_t*>(out));
    }
  } else if (vector_leaf) {
    if (num_iteration <= 0) {
      CUDASUCCESS_OR_FATAL(
          cudaMemsetAsync(out, 0, sizeof(double) * static_cast<size_t>(num_row) * num_output, stream));
    } else if (forest.has_categorical) {
      PredictCSRDirectVectorKernel<TIn, TThr, true><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_iteration, num_output, early_stop,
          reinterpret_cast<double*>(out));
    } else {
      PredictCSRDirectVectorKernel<TIn, TThr, false><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_iteration, num_output, early_stop,
          reinterpret_cast<double*>(out));
    }
  } else {
    if (num_iteration <= 0) {
      const int64_t n = num_row * static_cast<int64_t>(num_output);
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, sizeof(double) * static_cast<size_t>(n), stream));
      LaunchScalarConvertKernel(reinterpret_cast<double*>(out), n, conv, stream);
    } else if (forest.has_categorical) {
      PredictCSRDirectScalarKernel<TIn, TThr, true><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_iteration, num_tree_per_iteration,
          deterministic, early_stop, conv, reinterpret_cast<double*>(out));
    } else {
      PredictCSRDirectScalarKernel<TIn, TThr, false><<<grid, kRowBlockSize, 0, stream>>>(
          forest, d_indptr, d_indices, d_data, num_row, tree_begin, num_iteration, num_tree_per_iteration,
          deterministic, early_stop, conv, reinterpret_cast<double*>(out));
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TOut>
void LaunchUnpackArrowColumnKernel(const void* d_raw, const uint8_t* d_valid, CUDAArrowColType col_type,
                                   int32_t data_bit_offset, int32_t valid_bit_offset, int64_t num_row,
                                   TOut* d_out_col, cudaStream_t stream) {
  if (num_row <= 0) {
    return;
  }
  UnpackArrowColumnKernel<TOut><<<Blocks(num_row, kRowBlockSize), kRowBlockSize, 0, stream>>>(
      d_raw, d_valid, static_cast<int32_t>(col_type), data_bit_offset, valid_bit_offset, num_row, d_out_col);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchScatterCSRToDenseKernel<int32_t, float>(const int32_t*, int64_t, const int32_t*, const float*,
                                                            int64_t, int32_t, float*, cudaStream_t);
template void LaunchScatterCSRToDenseKernel<int64_t, float>(const int64_t*, int64_t, const int32_t*, const float*,
                                                            int64_t, int32_t, float*, cudaStream_t);
template void LaunchScatterCSRToDenseKernel<int32_t, double>(const int32_t*, int64_t, const int32_t*, const double*,
                                                             int64_t, int32_t, double*, cudaStream_t);
template void LaunchScatterCSRToDenseKernel<int64_t, double>(const int64_t*, int64_t, const int32_t*, const double*,
                                                             int64_t, int32_t, double*, cudaStream_t);

template void LaunchPredictCSRDirectKernel<float, float>(const DeviceForestView<float>&, const int64_t*, const int32_t*,
                                                         const float*, int64_t, int, int, int, int, int, bool, bool,
                                                         const EarlyStopConfig&, const ScalarOutputConversion&, void*,
                                                         cudaStream_t);
template void LaunchPredictCSRDirectKernel<double, double>(const DeviceForestView<double>&, const int64_t*,
                                                           const int32_t*, const double*, int64_t, int, int, int, int,
                                                           int, bool, bool, const EarlyStopConfig&,
                                                           const ScalarOutputConversion&, void*, cudaStream_t);

template void LaunchUnpackArrowColumnKernel<float>(const void*, const uint8_t*, CUDAArrowColType, int32_t, int32_t,
                                                   int64_t, float*, cudaStream_t);
template void LaunchUnpackArrowColumnKernel<double>(const void*, const uint8_t*, CUDAArrowColType, int32_t, int32_t,
                                                    int64_t, double*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
