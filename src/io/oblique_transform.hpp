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
#include <type_traits>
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
  if (nrow < 0) {
    Log::Fatal("FLC_ObliqueTransform: nrow (%" PRId64 ") must be non-negative", nrow);
  }
  if (ncol < 0) {
    Log::Fatal("FLC_ObliqueTransform: ncol (%d) must be non-negative", ncol);
  }
  if (num_proj < 0) {
    Log::Fatal("FLC_ObliqueTransform: num_proj (%d) must be non-negative", num_proj);
  }
  if (copy_orig != 0 && copy_orig != 1) {
    Log::Fatal("FLC_ObliqueTransform: copy_orig (%d) must be 0 or 1", copy_orig);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal(
        "FLC_ObliqueTransform: unsupported out_dtype %d "
        "(expected C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64)",
        out_dtype);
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
      Log::Fatal("FLC_ObliqueTransform: unsupported data_type %d", data_type);
  }

  int64_t total_terms = 0;
  if (num_proj > 0) {
    if (proj_offsets == nullptr) {
      Log::Fatal("FLC_ObliqueTransform: projection metadata proj_offsets is null");
    }
    if (proj_offsets[0] != 0) {
      Log::Fatal("FLC_ObliqueTransform: projection metadata proj_offsets[0] (%" PRId64 ") must be 0",
                 proj_offsets[0]);
    }
    for (int32_t j = 0; j < num_proj; ++j) {
      if (proj_offsets[j + 1] < proj_offsets[j]) {
        Log::Fatal("FLC_ObliqueTransform: projection metadata proj_offsets must be non-decreasing at %d", j);
      }
    }
    total_terms = proj_offsets[num_proj];
    if (total_terms > 0) {
      if (proj_cols == nullptr || proj_weights == nullptr) {
        Log::Fatal("FLC_ObliqueTransform: projection metadata proj_cols or proj_weights is null");
      }
      if (center == nullptr || scale == nullptr) {
        Log::Fatal("FLC_ObliqueTransform: projection metadata center or scale is null");
      }
      for (int64_t t = 0; t < total_terms; ++t) {
        const int32_t col = proj_cols[t];
        if (col < 0 || col >= ncol) {
          Log::Fatal("FLC_ObliqueTransform: projection metadata contain invalid feature index %d (ncol=%d)",
                     col, ncol);
        }
      }
    }
  }

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow == 0 || out_cols == 0) {
    return;
  }
  if (out == nullptr) {
    Log::Fatal("FLC_ObliqueTransform: out buffer is null");
  }
  if (data == nullptr && (orig_cols > 0 || total_terms > 0)) {
    Log::Fatal("FLC_ObliqueTransform: input data is null");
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

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_
