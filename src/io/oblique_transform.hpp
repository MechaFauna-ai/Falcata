/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_
#define FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_

#include <Falcata/c_api.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Falcata {

namespace oblique_detail {

constexpr int kObliqueRowBlock = 8;
constexpr int32_t kMaxNormBlockCols = 4096;
constexpr int64_t kColMajorCopyTile = 64;
constexpr int64_t kMinOpsPerThread = 32768;

template <typename InT, bool kIsFloat16>
inline float LoadAsFloat32(InT val) {
  if constexpr (kIsFloat16) {
    return Common::HalfBitsToFloat(val);
  } else {
    return static_cast<float>(val);
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
inline OutT LoadAsOut(InT val) {
  if constexpr (kIsFloat16) {
    return static_cast<OutT>(Common::HalfBitsToFloat(val));
  } else {
    return static_cast<OutT>(val);
  }
}

template <typename InT, bool kIsFloat16>
inline float NormalizeValue(InT raw, float ctr, float scl) {
  float v = LoadAsFloat32<InT, kIsFloat16>(raw);
  if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
    if (std::isnan(v)) {
      v = ctr;
    }
  }
  return (v - ctr) / scl;
}

template <typename OutT, int kRowBlock>
inline void ComputeProjectionsBlock(const float* norm_block,
                                    int32_t num_proj,
                                    const int64_t* proj_offsets,
                                    const int32_t* proj_cols,
                                    const float* proj_weights,
                                    OutT* out_proj_base,
                                    size_t out_row_stride) {
  for (int32_t j = 0; j < num_proj; ++j) {
    const int64_t t_start = proj_offsets[j];
    const int64_t t_end = proj_offsets[j + 1];
    float acc[kRowBlock] = {};
    for (int64_t t = t_start; t < t_end; ++t) {
      const float* nr = norm_block + static_cast<size_t>(proj_cols[t]) * static_cast<size_t>(kRowBlock);
      const float w = proj_weights[t];
      for (int r = 0; r < kRowBlock; ++r) {
        acc[r] += nr[r] * w;
      }
    }
    for (int r = 0; r < kRowBlock; ++r) {
      out_proj_base[static_cast<size_t>(r) * out_row_stride + static_cast<size_t>(j)] =
          static_cast<OutT>(acc[r]);
    }
  }
}

template <typename OutT>
inline void ComputeProjectionsRowFromNorm(const float* norm_row,
                                          int32_t num_proj,
                                          const int64_t* proj_offsets,
                                          const int32_t* proj_cols,
                                          const float* proj_weights,
                                          OutT* out_proj) {
  for (int32_t j = 0; j < num_proj; ++j) {
    const int64_t t_start = proj_offsets[j];
    const int64_t t_end = proj_offsets[j + 1];
    float acc = 0.0f;
    for (int64_t t = t_start; t < t_end; ++t) {
      acc += norm_row[proj_cols[t]] * proj_weights[t];
    }
    out_proj[j] = static_cast<OutT>(acc);
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
inline void CopyContiguousOrigRow(const InT* in_row, int32_t ncol, OutT* out_orig) {
  if constexpr (std::is_same<InT, OutT>::value && !kIsFloat16) {
    if (ncol > 0) {
      std::memcpy(out_orig, in_row, static_cast<size_t>(ncol) * sizeof(OutT));
    }
  } else {
    for (int32_t c = 0; c < ncol; ++c) {
      out_orig[c] = LoadAsOut<InT, kIsFloat16, OutT>(in_row[c]);
    }
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
void ObliqueTransformTyped(const InT* src,
                           int64_t nrow,
                           int32_t ncol,
                           int64_t row_stride,
                           int64_t col_stride,
                           int32_t num_proj,
                           const int64_t* proj_offsets,
                           const int32_t* proj_cols,
                           const float* proj_weights,
                           const float* center,
                           const float* scale,
                           int copy_orig,
                           OutT* dst,
                           int num_threads) {
  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  const size_t out_row_stride = static_cast<size_t>(out_cols);
  const size_t orig_cols_sz = static_cast<size_t>(orig_cols);
  const int64_t total_terms = (num_proj > 0) ? proj_offsets[num_proj] : 0;
  const bool use_norm_block =
      (num_proj > 0) && (ncol > 0) && (ncol <= kMaxNormBlockCols) && (total_terms >= static_cast<int64_t>(ncol));
  const ptrdiff_t r_stride = static_cast<ptrdiff_t>(row_stride);
  const ptrdiff_t c_stride = static_cast<ptrdiff_t>(col_stride);

  auto process_range = [=](int64_t r_start, int64_t r_end) {
    if (orig_cols == 0 && total_terms == 0) {
      std::fill_n(dst + static_cast<size_t>(r_start) * out_row_stride,
                  static_cast<size_t>(r_end - r_start) * out_row_stride,
                  static_cast<OutT>(0));
      return;
    }
    if (col_stride == 1) {
      if (use_norm_block) {
        std::vector<float> norm_row(static_cast<size_t>(ncol));
        std::vector<float> norm_block(static_cast<size_t>(ncol) * static_cast<size_t>(kObliqueRowBlock));
        float* nr_ptr = norm_row.data();
        float* nb_ptr = norm_block.data();
        int64_t i = r_start;
        for (; i + kObliqueRowBlock <= r_end; i += kObliqueRowBlock) {
          for (int r = 0; r < kObliqueRowBlock; ++r) {
            const InT* in_row = src + static_cast<ptrdiff_t>(i + r) * r_stride;
            if (orig_cols > 0) {
              OutT* out_orig = dst + static_cast<size_t>(i + r) * out_row_stride;
              CopyContiguousOrigRow<InT, kIsFloat16, OutT>(in_row, ncol, out_orig);
            }
            for (int32_t c = 0; c < ncol; ++c) {
              nr_ptr[c] = NormalizeValue<InT, kIsFloat16>(in_row[c], center[c], scale[c]);
            }
            for (int32_t c = 0; c < ncol; ++c) {
              nb_ptr[static_cast<size_t>(c) * static_cast<size_t>(kObliqueRowBlock) + static_cast<size_t>(r)] =
                  nr_ptr[c];
            }
          }
          OutT* out_proj_base = dst + static_cast<size_t>(i) * out_row_stride + orig_cols_sz;
          ComputeProjectionsBlock<OutT, kObliqueRowBlock>(
              nb_ptr, num_proj, proj_offsets, proj_cols, proj_weights, out_proj_base, out_row_stride);
        }
        for (; i < r_end; ++i) {
          const InT* in_row = src + static_cast<ptrdiff_t>(i) * r_stride;
          OutT* out_row = dst + static_cast<size_t>(i) * out_row_stride;
          if (orig_cols > 0) {
            CopyContiguousOrigRow<InT, kIsFloat16, OutT>(in_row, ncol, out_row);
          }
          for (int32_t c = 0; c < ncol; ++c) {
            nr_ptr[c] = NormalizeValue<InT, kIsFloat16>(in_row[c], center[c], scale[c]);
          }
          ComputeProjectionsRowFromNorm<OutT>(
              nr_ptr, num_proj, proj_offsets, proj_cols, proj_weights, out_row + orig_cols_sz);
        }
      } else {
        for (int64_t i = r_start; i < r_end; ++i) {
          const InT* in_row = src + static_cast<ptrdiff_t>(i) * r_stride;
          OutT* out_row = dst + static_cast<size_t>(i) * out_row_stride;
          if (orig_cols > 0) {
            CopyContiguousOrigRow<InT, kIsFloat16, OutT>(in_row, ncol, out_row);
          }
          if (num_proj > 0) {
            OutT* out_proj = out_row + orig_cols_sz;
            for (int32_t j = 0; j < num_proj; ++j) {
              const int64_t t_start = proj_offsets[j];
              const int64_t t_end = proj_offsets[j + 1];
              float acc = 0.0f;
              for (int64_t t = t_start; t < t_end; ++t) {
                const int32_t col = proj_cols[t];
                acc += NormalizeValue<InT, kIsFloat16>(in_row[col], center[col], scale[col]) * proj_weights[t];
              }
              out_proj[j] = static_cast<OutT>(acc);
            }
          }
        }
      }
    } else if (row_stride == 1) {
      if (use_norm_block) {
        std::vector<float> norm_block(static_cast<size_t>(ncol) * static_cast<size_t>(kObliqueRowBlock));
        float* nb_ptr = norm_block.data();
        int64_t i = r_start;
        for (; i + kObliqueRowBlock <= r_end; i += kObliqueRowBlock) {
          OutT* out_block_base = dst + static_cast<size_t>(i) * out_row_stride;
          for (int32_t c = 0; c < ncol; ++c) {
            const InT* in_col = src + static_cast<ptrdiff_t>(c) * c_stride + static_cast<ptrdiff_t>(i);
            const float ctr = center[c];
            const float scl = scale[c];
            float* nb = nb_ptr + static_cast<size_t>(c) * static_cast<size_t>(kObliqueRowBlock);
            if (orig_cols > 0) {
              for (int r = 0; r < kObliqueRowBlock; ++r) {
                const InT raw = in_col[r];
                out_block_base[static_cast<size_t>(r) * out_row_stride + static_cast<size_t>(c)] =
                    LoadAsOut<InT, kIsFloat16, OutT>(raw);
                nb[r] = NormalizeValue<InT, kIsFloat16>(raw, ctr, scl);
              }
            } else {
              for (int r = 0; r < kObliqueRowBlock; ++r) {
                nb[r] = NormalizeValue<InT, kIsFloat16>(in_col[r], ctr, scl);
              }
            }
          }
          ComputeProjectionsBlock<OutT, kObliqueRowBlock>(
              nb_ptr, num_proj, proj_offsets, proj_cols, proj_weights,
              out_block_base + orig_cols_sz, out_row_stride);
        }
        if (i < r_end) {
          std::vector<float> norm_row(static_cast<size_t>(ncol));
          float* nr_ptr = norm_row.data();
          for (; i < r_end; ++i) {
            OutT* out_row = dst + static_cast<size_t>(i) * out_row_stride;
            for (int32_t c = 0; c < ncol; ++c) {
              const InT raw = src[static_cast<ptrdiff_t>(c) * c_stride + static_cast<ptrdiff_t>(i)];
              if (orig_cols > 0) {
                out_row[c] = LoadAsOut<InT, kIsFloat16, OutT>(raw);
              }
              nr_ptr[c] = NormalizeValue<InT, kIsFloat16>(raw, center[c], scale[c]);
            }
            ComputeProjectionsRowFromNorm<OutT>(
                nr_ptr, num_proj, proj_offsets, proj_cols, proj_weights, out_row + orig_cols_sz);
          }
        }
      } else {
        for (int64_t i0 = r_start; i0 < r_end; i0 += kColMajorCopyTile) {
          const int64_t i1 = std::min<int64_t>(r_end, i0 + kColMajorCopyTile);
          if (orig_cols > 0) {
            for (int32_t c = 0; c < ncol; ++c) {
              const InT* in_col = src + static_cast<ptrdiff_t>(c) * c_stride;
              for (int64_t i = i0; i < i1; ++i) {
                dst[static_cast<size_t>(i) * out_row_stride + static_cast<size_t>(c)] =
                    LoadAsOut<InT, kIsFloat16, OutT>(in_col[i]);
              }
            }
          }
          if (num_proj > 0) {
            for (int64_t i = i0; i < i1; ++i) {
              OutT* out_proj = dst + static_cast<size_t>(i) * out_row_stride + orig_cols_sz;
              for (int32_t j = 0; j < num_proj; ++j) {
                const int64_t t_start = proj_offsets[j];
                const int64_t t_end = proj_offsets[j + 1];
                float acc = 0.0f;
                for (int64_t t = t_start; t < t_end; ++t) {
                  const int32_t col = proj_cols[t];
                  const InT raw = src[static_cast<ptrdiff_t>(col) * c_stride + static_cast<ptrdiff_t>(i)];
                  acc += NormalizeValue<InT, kIsFloat16>(raw, center[col], scale[col]) * proj_weights[t];
                }
                out_proj[j] = static_cast<OutT>(acc);
              }
            }
          }
        }
      }
    } else {
      std::vector<float> norm_row;
      if (use_norm_block) {
        norm_row.resize(static_cast<size_t>(ncol));
      }
      float* nr_ptr = norm_row.data();
      for (int64_t i = r_start; i < r_end; ++i) {
        const InT* in_row_base = src + static_cast<ptrdiff_t>(i) * r_stride;
        OutT* out_row = dst + static_cast<size_t>(i) * out_row_stride;
        if (use_norm_block) {
          for (int32_t c = 0; c < ncol; ++c) {
            const InT raw = in_row_base[static_cast<ptrdiff_t>(c) * c_stride];
            if (orig_cols > 0) {
              out_row[c] = LoadAsOut<InT, kIsFloat16, OutT>(raw);
            }
            nr_ptr[c] = NormalizeValue<InT, kIsFloat16>(raw, center[c], scale[c]);
          }
          ComputeProjectionsRowFromNorm<OutT>(
              nr_ptr, num_proj, proj_offsets, proj_cols, proj_weights, out_row + orig_cols_sz);
        } else {
          if (orig_cols > 0) {
            for (int32_t c = 0; c < ncol; ++c) {
              out_row[c] = LoadAsOut<InT, kIsFloat16, OutT>(in_row_base[static_cast<ptrdiff_t>(c) * c_stride]);
            }
          }
          if (num_proj > 0) {
            OutT* out_proj = out_row + orig_cols_sz;
            for (int32_t j = 0; j < num_proj; ++j) {
              const int64_t t_start = proj_offsets[j];
              const int64_t t_end = proj_offsets[j + 1];
              float acc = 0.0f;
              for (int64_t t = t_start; t < t_end; ++t) {
                const int32_t col = proj_cols[t];
                const InT raw = in_row_base[static_cast<ptrdiff_t>(col) * c_stride];
                acc += NormalizeValue<InT, kIsFloat16>(raw, center[col], scale[col]) * proj_weights[t];
              }
              out_proj[j] = static_cast<OutT>(acc);
            }
          }
        }
      }
    }
  };

  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (FLC_MAX_NUM_THREADS > 0 && max_threads > FLC_MAX_NUM_THREADS) {
    max_threads = FLC_MAX_NUM_THREADS;
  }
  if (max_threads < 1) {
    max_threads = 1;
  }
  const int64_t ops_per_row =
      orig_cols + total_terms + (use_norm_block ? static_cast<int64_t>(ncol) : 0);
  const int64_t total_ops = nrow * std::max<int64_t>(1, ops_per_row);
  int par_threads = static_cast<int>(
      std::min<int64_t>(max_threads, std::max<int64_t>(1, total_ops / kMinOpsPerThread)));
  if (static_cast<int64_t>(par_threads) > nrow) {
    par_threads = static_cast<int>(nrow);
  }

  if (par_threads <= 1) {
    process_range(0, nrow);
    return;
  }

  const int64_t rows_per_thread = (nrow + par_threads - 1) / par_threads;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(par_threads) schedule(static, 1)
  for (int t = 0; t < par_threads; ++t) {
    OMP_LOOP_EX_BEGIN();
    const int64_t r_start = std::min<int64_t>(nrow, static_cast<int64_t>(t) * rows_per_thread);
    const int64_t r_end = std::min<int64_t>(nrow, r_start + rows_per_thread);
    if (r_start < r_end) {
      process_range(r_start, r_end);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

template <typename OutT>
void ObliqueTransformDispatchIn(const void* data,
                                int data_type,
                                int64_t nrow,
                                int32_t ncol,
                                int64_t row_stride,
                                int64_t col_stride,
                                int32_t num_proj,
                                const int64_t* proj_offsets,
                                const int32_t* proj_cols,
                                const float* proj_weights,
                                const float* center,
                                const float* scale,
                                int copy_orig,
                                OutT* out,
                                int num_threads) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      ObliqueTransformTyped<float, false, OutT>(
          reinterpret_cast<const float*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT64:
      ObliqueTransformTyped<double, false, OutT>(
          reinterpret_cast<const double*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT32:
      ObliqueTransformTyped<int32_t, false, OutT>(
          reinterpret_cast<const int32_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT64:
      ObliqueTransformTyped<int64_t, false, OutT>(
          reinterpret_cast<const int64_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT8:
      ObliqueTransformTyped<int8_t, false, OutT>(
          reinterpret_cast<const int8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT16:
      ObliqueTransformTyped<int16_t, false, OutT>(
          reinterpret_cast<const int16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_UINT8:
      ObliqueTransformTyped<uint8_t, false, OutT>(
          reinterpret_cast<const uint8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_UINT16:
      ObliqueTransformTyped<uint16_t, false, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT16:
      ObliqueTransformTyped<uint16_t, true, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out, num_threads);
      break;
    default:
      Log::Fatal("FLC_ObliqueTransform: unsupported data_type %d", data_type);
  }
}

}  // namespace oblique_detail

inline int64_t ValidateObliqueTransformArgs(const char* api_name,
                                            const void* data,
                                            int data_type,
                                            int64_t nrow,
                                            int32_t ncol,
                                            int32_t num_proj,
                                            const int64_t* proj_offsets,
                                            const int32_t* proj_cols,
                                            const float* proj_weights,
                                            const float* center,
                                            const float* scale,
                                            int copy_orig,
                                            int out_dtype,
                                            void* out) {
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%" PRId64 ") must be non-negative", api_name, nrow);
  }
  if (ncol < 0) {
    Log::Fatal("%s: ncol (%d) must be non-negative", api_name, ncol);
  }
  if (num_proj < 0) {
    Log::Fatal("%s: num_proj (%d) must be non-negative", api_name, num_proj);
  }
  if (copy_orig != 0 && copy_orig != 1) {
    Log::Fatal("%s: copy_orig (%d) must be 0 or 1", api_name, copy_orig);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal(
        "%s: unsupported out_dtype %d "
        "(expected C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64)",
        api_name, out_dtype);
  }
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
    case C_API_DTYPE_FLOAT64:
    case C_API_DTYPE_INT32:
    case C_API_DTYPE_INT64:
    case C_API_DTYPE_INT8:
    case C_API_DTYPE_INT16:
    case C_API_DTYPE_UINT8:
    case C_API_DTYPE_UINT16:
    case C_API_DTYPE_FLOAT16:
      break;
    default:
      Log::Fatal("%s: unsupported data_type %d", api_name, data_type);
  }

  int64_t total_terms = 0;
  if (num_proj > 0) {
    if (proj_offsets == nullptr) {
      Log::Fatal("%s: projection metadata proj_offsets is null", api_name);
    }
    if (proj_offsets[0] != 0) {
      Log::Fatal("%s: projection metadata proj_offsets[0] (%" PRId64 ") must be 0",
                 api_name, proj_offsets[0]);
    }
    for (int32_t j = 0; j < num_proj; ++j) {
      if (proj_offsets[j + 1] < proj_offsets[j]) {
        Log::Fatal("%s: projection metadata proj_offsets must be non-decreasing at %d", api_name, j);
      }
    }
    total_terms = proj_offsets[num_proj];
    if (total_terms > 0) {
      if (proj_cols == nullptr || proj_weights == nullptr) {
        Log::Fatal("%s: projection metadata proj_cols or proj_weights is null", api_name);
      }
      if (center == nullptr || scale == nullptr) {
        Log::Fatal("%s: projection metadata center or scale is null", api_name);
      }
      for (int64_t t = 0; t < total_terms; ++t) {
        const int32_t col = proj_cols[t];
        if (col < 0 || col >= ncol) {
          Log::Fatal("%s: projection metadata contain invalid feature index %d (ncol=%d)",
                     api_name, col, ncol);
        }
      }
    }
  }

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow > 0 && out_cols > 0) {
    if (out == nullptr) {
      Log::Fatal("%s: out buffer is null", api_name);
    }
    if (data == nullptr && (orig_cols > 0 || total_terms > 0)) {
      Log::Fatal("%s: input data is null", api_name);
    }
  }
  return total_terms;
}

inline void ObliqueTransform(const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int64_t row_stride,
                             int64_t col_stride,
                             int32_t num_proj,
                             const int64_t* proj_offsets,
                             const int32_t* proj_cols,
                             const float* proj_weights,
                             const float* center,
                             const float* scale,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int num_threads) {
  ValidateObliqueTransformArgs(
      "FLC_ObliqueTransform", data, data_type, nrow, ncol, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out_dtype, out);

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow == 0 || out_cols == 0) {
    return;
  }

  if (out_dtype == C_API_DTYPE_FLOAT32) {
    oblique_detail::ObliqueTransformDispatchIn<float>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
        proj_offsets, proj_cols, proj_weights, center, scale, copy_orig,
        reinterpret_cast<float*>(out), num_threads);
  } else {
    oblique_detail::ObliqueTransformDispatchIn<double>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
        proj_offsets, proj_cols, proj_weights, center, scale, copy_orig,
        reinterpret_cast<double*>(out), num_threads);
  }
}

#ifdef USE_CUDA
void ObliqueTransformCUDA(const void* data,
                          int data_type,
                          int64_t nrow,
                          int32_t ncol,
                          int64_t row_stride,
                          int64_t col_stride,
                          int32_t num_proj,
                          const int64_t* proj_offsets,
                          const int32_t* proj_cols,
                          const float* proj_weights,
                          const float* center,
                          const float* scale,
                          int copy_orig,
                          int out_dtype,
                          void* out,
                          int device_id,
                          void* cuda_stream);

void ObliqueGatherSampleRowsCUDA(const void* data,
                                 int data_type,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int64_t row_stride,
                                 int64_t col_stride,
                                 const int64_t* sample_row_indices,
                                 int64_t num_sample_rows,
                                 int device_id,
                                 void* cuda_stream,
                                 float* out_host_sample);
#else
inline void ObliqueTransformCUDA(const void*,
                                 int,
                                 int64_t,
                                 int32_t,
                                 int64_t,
                                 int64_t,
                                 int32_t,
                                 const int64_t*,
                                 const int32_t*,
                                 const float*,
                                 const float*,
                                 const float*,
                                 int,
                                 int,
                                 void*,
                                 int,
                                 void*) {
  Log::Fatal("FLC_ObliqueTransformCUDA: Falcata was not built with CUDA support.");
}

inline void ObliqueGatherSampleRowsCUDA(const void*,
                                        int,
                                        int64_t,
                                        int32_t,
                                        int64_t,
                                        int64_t,
                                        const int64_t*,
                                        int64_t,
                                        int,
                                        void*,
                                        float*) {
  Log::Fatal("FLC_ObliquePoolFit: device data requires Falcata to be built with CUDA support.");
}
#endif

namespace oblique_detail {

// Fixed-algorithm SplitMix64 PRNG for bit-identical cross-platform and CPU/CUDA pools.
class ObliqueRng {
 public:
  explicit ObliqueRng(uint64_t seed) : state_(seed) {}

  uint64_t NextU64() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  // Uniform double in [0, 1) with 53 bits of precision.
  double NextUniform01() {
    return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
  }

  // Uniform double in [-1, 1).
  double NextUniformMinus1To1() {
    return 2.0 * NextUniform01() - 1.0;
  }

  // Unbiased integer in [0, bound).
  uint64_t NextBounded(uint64_t bound) {
    const uint64_t threshold = (0ULL - bound) % bound;
    while (true) {
      const uint64_t r = NextU64();
      if (r >= threshold) {
        return r % bound;
      }
    }
  }

  // Geometric(p) >= 1, clamped to [1, max_val].
  int32_t NextGeometricClamped(double p_prob, int32_t max_val) {
    if (p_prob >= 1.0) {
      return 1;
    }
    const double one_minus_u = 1.0 - NextUniform01();  // strictly in (0, 1]
    const double denom = std::log1p(-p_prob);          // strictly < 0
    const double raw = std::floor(std::log(one_minus_u) / denom) + 1.0;
    if (!(raw >= 1.0)) {
      return 1;
    }
    if (raw >= static_cast<double>(max_val)) {
      return max_val;
    }
    return static_cast<int32_t>(raw);
  }

 private:
  uint64_t state_;
};

inline double LinearQuantileFromMutable(std::vector<float>* vals, double q) {
  const size_t n = vals->size();
  const double pos = q * static_cast<double>(n - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = static_cast<size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  std::nth_element(vals->begin(), vals->begin() + static_cast<ptrdiff_t>(lo), vals->end());
  const double vlo = static_cast<double>((*vals)[lo]);
  if (hi == lo) {
    return vlo;
  }
  const double vhi = static_cast<double>(
      *std::min_element(vals->begin() + static_cast<ptrdiff_t>(lo + 1), vals->end()));
  if (vlo == vhi) {
    return vlo;
  }
  return vlo + frac * (vhi - vlo);
}

template <typename InT, bool kIsFloat16>
void GatherHostColumnSample(const InT* src,
                            int64_t row_stride,
                            int64_t col_stride,
                            int32_t col,
                            const int64_t* sample_rows,
                            int64_t num_sample_rows,
                            std::vector<float>* out_finite) {
  out_finite->clear();
  out_finite->reserve(static_cast<size_t>(num_sample_rows));
  const ptrdiff_t r_stride = static_cast<ptrdiff_t>(row_stride);
  const ptrdiff_t col_offset = static_cast<ptrdiff_t>(col) * static_cast<ptrdiff_t>(col_stride);
  if (sample_rows == nullptr) {
    for (int64_t r = 0; r < num_sample_rows; ++r) {
      const float v = LoadAsFloat32<InT, kIsFloat16>(src[static_cast<ptrdiff_t>(r) * r_stride + col_offset]);
      if (!std::isnan(v)) {
        out_finite->push_back(v);
      }
    }
  } else {
    for (int64_t s = 0; s < num_sample_rows; ++s) {
      const int64_t r = sample_rows[s];
      const float v = LoadAsFloat32<InT, kIsFloat16>(src[static_cast<ptrdiff_t>(r) * r_stride + col_offset]);
      if (!std::isnan(v)) {
        out_finite->push_back(v);
      }
    }
  }
}

inline void GatherHostColumnSampleDispatch(const void* data,
                                           int data_type,
                                           int64_t row_stride,
                                           int64_t col_stride,
                                           int32_t col,
                                           const int64_t* sample_rows,
                                           int64_t num_sample_rows,
                                           std::vector<float>* out_finite) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      GatherHostColumnSample<float, false>(reinterpret_cast<const float*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_FLOAT64:
      GatherHostColumnSample<double, false>(reinterpret_cast<const double*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_INT32:
      GatherHostColumnSample<int32_t, false>(reinterpret_cast<const int32_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_INT64:
      GatherHostColumnSample<int64_t, false>(reinterpret_cast<const int64_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_INT8:
      GatherHostColumnSample<int8_t, false>(reinterpret_cast<const int8_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_INT16:
      GatherHostColumnSample<int16_t, false>(reinterpret_cast<const int16_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_UINT8:
      GatherHostColumnSample<uint8_t, false>(reinterpret_cast<const uint8_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_UINT16:
      GatherHostColumnSample<uint16_t, false>(reinterpret_cast<const uint16_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    case C_API_DTYPE_FLOAT16:
      GatherHostColumnSample<uint16_t, true>(reinterpret_cast<const uint16_t*>(data), row_stride, col_stride, col, sample_rows, num_sample_rows, out_finite);
      break;
    default:
      Log::Fatal("FLC_ObliquePoolFit: unsupported data_type %d", data_type);
  }
}

inline void ComputeColumnMedianAndScale(std::vector<float>* non_nan_vals,
                                        double* out_center,
                                        double* out_scale) {
  if (non_nan_vals->empty()) {
    *out_center = 0.0;
    *out_scale = 1.0;
    return;
  }
  const double q25 = LinearQuantileFromMutable(non_nan_vals, 0.25);
  const double med = LinearQuantileFromMutable(non_nan_vals, 0.50);
  const double q75 = LinearQuantileFromMutable(non_nan_vals, 0.75);
  *out_center = std::isnan(med) ? 0.0 : med;
  const double iqr = q75 - q25;
  *out_scale = (std::isfinite(iqr) && iqr > 0.0) ? iqr : 1.0;
}

}  // namespace oblique_detail

inline void ObliquePoolFit(const void* data,
                           int data_type,
                           int64_t nrow,
                           int32_t ncol,
                           int64_t row_stride,
                           int64_t col_stride,
                           int is_device_data,
                           int device_id,
                           void* cuda_stream,
                           int32_t num_proj,
                           double density,
                           uint64_t seed,
                           int64_t sample_rows,
                           int num_threads,
                           double* out_center,
                           double* out_scale,
                           int64_t* out_proj_offsets,
                           int32_t** out_proj_cols,
                           double** out_proj_weights,
                           int64_t* out_total_terms) {
  if (nrow < 0) {
    Log::Fatal("FLC_ObliquePoolFit: nrow (%" PRId64 ") must be non-negative", nrow);
  }
  if (ncol < 2) {
    Log::Fatal("FLC_ObliquePoolFit: need at least 2 features to form projections (got %d)", ncol);
  }
  if (is_device_data != 0 && is_device_data != 1) {
    Log::Fatal("FLC_ObliquePoolFit: is_device_data (%d) must be 0 or 1", is_device_data);
  }
  if (num_proj <= 0) {
    Log::Fatal("FLC_ObliquePoolFit: num_proj (%d) must be positive", num_proj);
  }
  if (!std::isfinite(density) || density < 1.0) {
    Log::Fatal("FLC_ObliquePoolFit: density (%g) must be finite and >= 1", density);
  }
  if (sample_rows <= 0) {
    Log::Fatal("FLC_ObliquePoolFit: sample_rows (%" PRId64 ") must be positive", sample_rows);
  }
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
    case C_API_DTYPE_FLOAT64:
    case C_API_DTYPE_INT32:
    case C_API_DTYPE_INT64:
    case C_API_DTYPE_INT8:
    case C_API_DTYPE_INT16:
    case C_API_DTYPE_UINT8:
    case C_API_DTYPE_UINT16:
    case C_API_DTYPE_FLOAT16:
      break;
    default:
      Log::Fatal("FLC_ObliquePoolFit: unsupported data_type %d", data_type);
  }
  if (out_center == nullptr || out_scale == nullptr || out_proj_offsets == nullptr ||
      out_proj_cols == nullptr || out_proj_weights == nullptr || out_total_terms == nullptr) {
    Log::Fatal("FLC_ObliquePoolFit: output pointer argument is null");
  }
  if (nrow > 0 && data == nullptr) {
    Log::Fatal("FLC_ObliquePoolFit: input data is null");
  }

  oblique_detail::ObliqueRng rng(seed);

  // 1. Sample up to sample_rows distinct rows without replacement (sorted ascending).
  std::vector<int64_t> sampled_indices;
  const int64_t num_sample = std::min<int64_t>(nrow, sample_rows);
  if (nrow > sample_rows) {
    std::unordered_set<int64_t> chosen;
    chosen.reserve(static_cast<size_t>(num_sample) * 2);
    for (int64_t j = nrow - num_sample; j < nrow; ++j) {
      const int64_t t = static_cast<int64_t>(rng.NextBounded(static_cast<uint64_t>(j + 1)));
      if (!chosen.insert(t).second) {
        chosen.insert(j);
      }
    }
    sampled_indices.assign(chosen.begin(), chosen.end());
    std::sort(sampled_indices.begin(), sampled_indices.end());
  }

  // 2. Compute per-feature robust center (nanmedian) and scale (IQR).
  if (num_sample == 0) {
    for (int32_t c = 0; c < ncol; ++c) {
      out_center[c] = 0.0;
      out_scale[c] = 1.0;
    }
  } else {
    int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
    if (FLC_MAX_NUM_THREADS > 0 && max_threads > FLC_MAX_NUM_THREADS) {
      max_threads = FLC_MAX_NUM_THREADS;
    }
    if (max_threads < 1) {
      max_threads = 1;
    }
    const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, ncol));

    if (is_device_data == 1) {
      std::vector<float> host_sample(static_cast<size_t>(num_sample) * static_cast<size_t>(ncol));
      ObliqueGatherSampleRowsCUDA(
          data, data_type, nrow, ncol, row_stride, col_stride,
          sampled_indices.empty() ? nullptr : sampled_indices.data(),
          num_sample, device_id, cuda_stream, host_sample.data());
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
      for (int32_t c = 0; c < ncol; ++c) {
        OMP_LOOP_EX_BEGIN();
        std::vector<float> col_vals;
        col_vals.reserve(static_cast<size_t>(num_sample));
        for (int64_t r = 0; r < num_sample; ++r) {
          const float v = host_sample[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
          if (!std::isnan(v)) {
            col_vals.push_back(v);
          }
        }
        oblique_detail::ComputeColumnMedianAndScale(&col_vals, &out_center[c], &out_scale[c]);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      const int64_t* sample_ptr = sampled_indices.empty() ? nullptr : sampled_indices.data();
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
      for (int32_t c = 0; c < ncol; ++c) {
        OMP_LOOP_EX_BEGIN();
        std::vector<float> col_vals;
        oblique_detail::GatherHostColumnSampleDispatch(
            data, data_type, row_stride, col_stride, c, sample_ptr, num_sample, &col_vals);
        oblique_detail::ComputeColumnMedianAndScale(&col_vals, &out_center[c], &out_scale[c]);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  // 3. Draw num_proj deterministic sparse projections (geometric around density, min 2, max ncol).
  const double geom_p = 1.0 / density;
  std::vector<int32_t> all_cols;
  std::vector<double> all_weights;
  all_cols.reserve(static_cast<size_t>(num_proj) * static_cast<size_t>(std::min<double>(ncol, std::max(2.0, density + 1.0))));
  all_weights.reserve(all_cols.capacity());

  out_proj_offsets[0] = 0;
  std::vector<int32_t> picked;
  std::vector<std::pair<int32_t, double>> pairs;
  std::unordered_set<int32_t> picked_set;

  for (int32_t j = 0; j < num_proj; ++j) {
    int32_t k = rng.NextGeometricClamped(geom_p, ncol);
    if (k < 2) {
      k = 2;
    }
    if (k > ncol) {
      k = ncol;
    }
    picked.clear();
    picked.reserve(static_cast<size_t>(k));
    if (k <= 16) {
      // Small-k Floyd sampling without hash-table allocations.
      for (int32_t step = ncol - k; step < ncol; ++step) {
        const int32_t t = static_cast<int32_t>(rng.NextBounded(static_cast<uint64_t>(step + 1)));
        bool exists = false;
        for (int32_t v : picked) {
          if (v == t) {
            exists = true;
            break;
          }
        }
        picked.push_back(exists ? step : t);
      }
    } else {
      picked_set.clear();
      picked_set.reserve(static_cast<size_t>(k) * 2);
      for (int32_t step = ncol - k; step < ncol; ++step) {
        const int32_t t = static_cast<int32_t>(rng.NextBounded(static_cast<uint64_t>(step + 1)));
        if (!picked_set.insert(t).second) {
          picked_set.insert(step);
          picked.push_back(step);
        } else {
          picked.push_back(t);
        }
      }
    }
    pairs.resize(static_cast<size_t>(k));
    for (int32_t m = 0; m < k; ++m) {
      pairs[static_cast<size_t>(m)] = {picked[static_cast<size_t>(m)], rng.NextUniformMinus1To1()};
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b) {
                return a.first < b.first;
              });
    for (int32_t m = 0; m < k; ++m) {
      all_cols.push_back(pairs[static_cast<size_t>(m)].first);
      all_weights.push_back(pairs[static_cast<size_t>(m)].second);
    }
    out_proj_offsets[j + 1] = static_cast<int64_t>(all_cols.size());
  }

  const int64_t total_terms = static_cast<int64_t>(all_cols.size());
  std::unique_ptr<int32_t[]> cols_buf;
  std::unique_ptr<double[]> weights_buf;
  if (total_terms > 0) {
    cols_buf.reset(new int32_t[static_cast<size_t>(total_terms)]);
    weights_buf.reset(new double[static_cast<size_t>(total_terms)]);
    std::memcpy(cols_buf.get(), all_cols.data(), static_cast<size_t>(total_terms) * sizeof(int32_t));
    std::memcpy(weights_buf.get(), all_weights.data(), static_cast<size_t>(total_terms) * sizeof(double));
  }
  *out_proj_cols = cols_buf.release();
  *out_proj_weights = weights_buf.release();
  *out_total_terms = total_terms;
}

inline void ObliquePoolFitFree(int32_t* proj_cols, double* proj_weights) {
  delete[] proj_cols;
  delete[] proj_weights;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_
