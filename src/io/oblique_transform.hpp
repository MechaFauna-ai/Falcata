/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_
#define FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_

#include <Falcata/c_api.h>
#include <Falcata/oblique_pool.h>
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

template <typename InT, bool kIsFloat16>
inline float NormalizeValueRG(InT raw,
                              int32_t col,
                              float ctr,
                              float scl,
                              const int64_t* rg_offsets,
                              const float* rg_knots_x,
                              const float* rg_knots_z) {
  if (rg_offsets != nullptr) {
    const int64_t lo = rg_offsets[col];
    const int64_t hi = rg_offsets[col + 1];
    if (hi - lo >= 2) {
      const float v = LoadAsFloat32<InT, kIsFloat16>(raw);
      if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
        if (std::isnan(v)) {
          return 0.0f;
        }
      }
      if (v <= rg_knots_x[lo]) {
        return rg_knots_z[lo];
      }
      if (v >= rg_knots_x[hi - 1]) {
        return rg_knots_z[hi - 1];
      }
      int64_t l = lo;
      int64_t r = hi - 1;
      while (l + 1 < r) {
        const int64_t mid = l + ((r - l) >> 1);
        if (rg_knots_x[mid] <= v) {
          l = mid;
        } else {
          r = mid;
        }
      }
      const float dx = rg_knots_x[l + 1] - rg_knots_x[l];
      float t;
      if (std::isfinite(dx)) {
        t = (v - rg_knots_x[l]) / dx;
      } else {
        const float half_dx = (rg_knots_x[l + 1] * 0.5f) - (rg_knots_x[l] * 0.5f);
        t = ((v * 0.5f) - (rg_knots_x[l] * 0.5f)) / half_dx;
      }
      return rg_knots_z[l] + t * (rg_knots_z[l + 1] - rg_knots_z[l]);
    }
  }
  return NormalizeValue<InT, kIsFloat16>(raw, ctr, scl);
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
                           const int64_t* rg_offsets,
                           const float* rg_knots_x,
                           const float* rg_knots_z,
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
              nr_ptr[c] = NormalizeValueRG<InT, kIsFloat16>(
                  in_row[c], c, center[c], scale[c], rg_offsets, rg_knots_x, rg_knots_z);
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
            nr_ptr[c] = NormalizeValueRG<InT, kIsFloat16>(
                in_row[c], c, center[c], scale[c], rg_offsets, rg_knots_x, rg_knots_z);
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
                acc += NormalizeValueRG<InT, kIsFloat16>(
                           in_row[col], col, center[col], scale[col], rg_offsets, rg_knots_x, rg_knots_z) *
                       proj_weights[t];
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
                nb[r] = NormalizeValueRG<InT, kIsFloat16>(raw, c, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z);
              }
            } else {
              for (int r = 0; r < kObliqueRowBlock; ++r) {
                nb[r] = NormalizeValueRG<InT, kIsFloat16>(in_col[r], c, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z);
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
              nr_ptr[c] = NormalizeValueRG<InT, kIsFloat16>(
                  raw, c, center[c], scale[c], rg_offsets, rg_knots_x, rg_knots_z);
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
                  acc += NormalizeValueRG<InT, kIsFloat16>(
                             raw, col, center[col], scale[col], rg_offsets, rg_knots_x, rg_knots_z) *
                         proj_weights[t];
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
            nr_ptr[c] = NormalizeValueRG<InT, kIsFloat16>(
                raw, c, center[c], scale[c], rg_offsets, rg_knots_x, rg_knots_z);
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
                acc += NormalizeValueRG<InT, kIsFloat16>(
                           raw, col, center[col], scale[col], rg_offsets, rg_knots_x, rg_knots_z) *
                       proj_weights[t];
              }
              out_proj[j] = static_cast<OutT>(acc);
            }
          }
        }
      }
    }
  };

  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && max_threads > max_cap) {
    max_threads = max_cap;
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
                                const int64_t* rg_offsets,
                                const float* rg_knots_x,
                                const float* rg_knots_z,
                                int copy_orig,
                                OutT* out,
                                int num_threads) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      ObliqueTransformTyped<float, false, OutT>(
          reinterpret_cast<const float*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT64:
      ObliqueTransformTyped<double, false, OutT>(
          reinterpret_cast<const double*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT32:
      ObliqueTransformTyped<int32_t, false, OutT>(
          reinterpret_cast<const int32_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT64:
      ObliqueTransformTyped<int64_t, false, OutT>(
          reinterpret_cast<const int64_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT8:
      ObliqueTransformTyped<int8_t, false, OutT>(
          reinterpret_cast<const int8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_INT16:
      ObliqueTransformTyped<int16_t, false, OutT>(
          reinterpret_cast<const int16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_UINT8:
      ObliqueTransformTyped<uint8_t, false, OutT>(
          reinterpret_cast<const uint8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_UINT16:
      ObliqueTransformTyped<uint16_t, false, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT16:
      ObliqueTransformTyped<uint16_t, true, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj,
          proj_offsets, proj_cols, proj_weights, center, scale, rg_offsets, rg_knots_x, rg_knots_z,
          copy_orig, out, num_threads);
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

inline int64_t ValidateRankGaussTransformArgs(const char* api_name,
                                              int32_t ncol,
                                              const int64_t* rg_offsets,
                                              const float* rg_knots_x,
                                              const float* rg_knots_z) {
  if (rg_offsets == nullptr) {
    return 0;
  }
  if (rg_offsets[0] != 0) {
    Log::Fatal("%s: rg_offsets[0] (%" PRId64 ") must be 0", api_name, rg_offsets[0]);
  }
  constexpr int32_t kMaxRG = EmbeddedObliquePool::kMaxRankGaussKnots;
  for (int32_t c = 0; c < ncol; ++c) {
    const int64_t lo = rg_offsets[c];
    const int64_t hi = rg_offsets[c + 1];
    if (hi < lo) {
      Log::Fatal("%s: rg_offsets must be non-decreasing at col %d", api_name, c);
    }
    const int64_t k = hi - lo;
    if (k != 0 && (k < 2 || k > kMaxRG)) {
      Log::Fatal("%s: col %d RankGauss knot count (%" PRId64 ") must be 0 or in [2, %d]",
                 api_name, c, k, kMaxRG);
    }
  }
  const int64_t total_rg = rg_offsets[ncol];
  if (total_rg > 0) {
    if (rg_knots_x == nullptr || rg_knots_z == nullptr) {
      Log::Fatal("%s: rg_knots_x and rg_knots_z must not be null when total_rg > 0", api_name);
    }
    for (int32_t c = 0; c < ncol; ++c) {
      const int64_t lo = rg_offsets[c];
      const int64_t hi = rg_offsets[c + 1];
      for (int64_t p = lo; p < hi; ++p) {
        if (!std::isfinite(rg_knots_x[p]) || !std::isfinite(rg_knots_z[p])) {
          Log::Fatal("%s: RankGauss knot[%" PRId64 "] must be finite", api_name, p);
        }
        if (p > lo) {
          if (!(rg_knots_x[p] > rg_knots_x[p - 1])) {
            Log::Fatal("%s: rg_knots_x must be strictly ascending within col %d", api_name, c);
          }
          if (rg_knots_z[p] < rg_knots_z[p - 1]) {
            Log::Fatal("%s: rg_knots_z must be non-decreasing within col %d", api_name, c);
          }
        }
      }
    }
  }
  return total_rg;
}

inline void ObliqueTransformRankGauss(const void* data,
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
                                      const int64_t* rg_offsets,
                                      const float* rg_knots_x,
                                      const float* rg_knots_z,
                                      int copy_orig,
                                      int out_dtype,
                                      void* out,
                                      int num_threads) {
  const char* api_name = (rg_offsets != nullptr) ? "FLC_ObliqueTransformRankGauss" : "FLC_ObliqueTransform";
  ValidateObliqueTransformArgs(
      api_name, data, data_type, nrow, ncol, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out_dtype, out);
  const int64_t total_rg = ValidateRankGaussTransformArgs(
      api_name, ncol, rg_offsets, rg_knots_x, rg_knots_z);
  const int64_t* eff_rg_off = (total_rg > 0) ? rg_offsets : nullptr;
  const float* eff_rg_x = (total_rg > 0) ? rg_knots_x : nullptr;
  const float* eff_rg_z = (total_rg > 0) ? rg_knots_z : nullptr;

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow == 0 || out_cols == 0) {
    return;
  }

  if (out_dtype == C_API_DTYPE_FLOAT32) {
    oblique_detail::ObliqueTransformDispatchIn<float>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
        proj_offsets, proj_cols, proj_weights, center, scale, eff_rg_off, eff_rg_x, eff_rg_z,
        copy_orig, reinterpret_cast<float*>(out), num_threads);
  } else {
    oblique_detail::ObliqueTransformDispatchIn<double>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
        proj_offsets, proj_cols, proj_weights, center, scale, eff_rg_off, eff_rg_x, eff_rg_z,
        copy_orig, reinterpret_cast<double*>(out), num_threads);
  }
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
  ObliqueTransformRankGauss(
      data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale,
      /*rg_offsets=*/nullptr, /*rg_knots_x=*/nullptr, /*rg_knots_z=*/nullptr,
      copy_orig, out_dtype, out, num_threads);
}

#ifdef USE_CUDA
void ObliqueTransformCUDARankGauss(const void* data,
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
                                   const int64_t* rg_offsets,
                                   const float* rg_knots_x,
                                   const float* rg_knots_z,
                                   int copy_orig,
                                   int out_dtype,
                                   void* out,
                                   int device_id,
                                   void* cuda_stream);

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
inline void ObliqueTransformCUDARankGauss(const void*,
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
                                          const int64_t*,
                                          const float*,
                                          const float*,
                                          int,
                                          int,
                                          void*,
                                          int,
                                          void*) {
  Log::Fatal("FLC_ObliqueTransformCUDA: Falcata was not built with CUDA support.");
}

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

#ifdef USE_METAL
void ObliqueTransformMetalRankGauss(const void* data,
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
                                    const int64_t* rg_offsets,
                                    const float* rg_knots_x,
                                    const float* rg_knots_z,
                                    int copy_orig,
                                    int out_dtype,
                                    void* out,
                                    int device_id);

void ObliqueTransformMetal(const void* data,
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
                           int device_id);

bool ObliqueShouldUseMetal(int64_t nrow,
                           int32_t ncol,
                           int64_t total_terms,
                           int has_rank_gauss,
                           int data_type,
                           int out_dtype,
                           int is_c_contiguous);
#else
inline void ObliqueTransformMetalRankGauss(const void*,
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
                                           const int64_t*,
                                           const float*,
                                           const float*,
                                           int,
                                           int,
                                           void*,
                                           int) {
  Log::Fatal("FLC_ObliqueTransformMetalRankGauss: Falcata was not built with Metal support.");
}

inline void ObliqueTransformMetal(const void*,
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
                                  int) {
  Log::Fatal("FLC_ObliqueTransformMetal: Falcata was not built with Metal support.");
}

inline bool ObliqueShouldUseMetal(int64_t, int32_t, int64_t, int, int, int, int) {
  return false;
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

// Peter J. Acklam's rational approximation to the standard normal inverse CDF Phi^{-1}(p),
// accurate to < 1.15e-9 across (0, 1). Clamped smoothly to [-3.0, +3.0].
inline double NormalInvCDFClamped(double p) {
  constexpr double kPLo = 0.0013498980316300933;  // Phi(-3.0)
  constexpr double kPHi = 1.0 - kPLo;
  if (!(p > kPLo)) return -3.0;
  if (!(p < kPHi)) return 3.0;

  constexpr double a1 = -3.969683028665376e+01;
  constexpr double a2 =  2.209460984245205e+02;
  constexpr double a3 = -2.759285104469687e+02;
  constexpr double a4 =  1.383577518672690e+02;
  constexpr double a5 = -3.066479806614716e+01;
  constexpr double a6 =  2.506628277459239e+00;

  constexpr double b1 = -5.447609879822406e+01;
  constexpr double b2 =  1.615858368580409e+02;
  constexpr double b3 = -1.556989798598866e+02;
  constexpr double b4 =  6.680131188771972e+01;
  constexpr double b5 = -1.328068155288572e+01;

  constexpr double c1 = -7.784894002430293e-03;
  constexpr double c2 = -3.223964580411365e-01;
  constexpr double c3 = -2.400758277161838e+00;
  constexpr double c4 = -2.549732539343734e+00;
  constexpr double c5 =  4.374664141464968e+00;
  constexpr double c6 =  2.938163982698783e+00;

  constexpr double d1 =  7.784695709041462e-03;
  constexpr double d2 =  3.224671290700398e-01;
  constexpr double d3 =  2.445134137142996e+00;
  constexpr double d4 =  3.754408661907416e+00;

  constexpr double p_low = 0.02425;
  constexpr double p_high = 1.0 - p_low;
  double z = 0.0;
  if (p < p_low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else if (p <= p_high) {
    const double q = p - 0.5;
    const double r = q * q;
    z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  return std::max(-3.0, std::min(3.0, z));
}

// Construct up to 64 monotone piecewise-linear RankGauss knots (kx, kz) from a column's non-NaN
// float32 sample values. rank_gauss_mode: 0 = off, 1 = auto (heavy-tailed / skewed / spiky), 2 = all continuous.
inline void ComputeColumnRankGaussKnots(const std::vector<float>& non_nan_vals,
                                        int rank_gauss_mode,
                                        std::vector<double>* out_kx,
                                        std::vector<double>* out_kz) {
  out_kx->clear();
  out_kz->clear();
  if (rank_gauss_mode <= 0 || non_nan_vals.size() < 32) {
    return;
  }
  std::vector<float> fin;
  fin.reserve(non_nan_vals.size());
  for (float v : non_nan_vals) {
    if (std::isfinite(v)) {
      fin.push_back(v);
    }
  }
  if (fin.size() < 32) {
    return;
  }
  std::sort(fin.begin(), fin.end());
  if (fin.front() == fin.back()) {
    return;
  }
  // Count distinct float32 values (need >= 8 distinct values to treat as continuous rather than tiny discrete).
  size_t n_uniq = 1;
  for (size_t i = 1; i < fin.size(); ++i) {
    if (fin[i] != fin[i - 1]) {
      if (++n_uniq >= 8) break;
    }
  }
  if (n_uniq < 8) {
    return;
  }

  const size_t n = fin.size();
  auto sorted_q = [&](double p) -> double {
    const double pos = p * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min<size_t>(n - 1, static_cast<size_t>(std::ceil(pos)));
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(fin[lo]) + frac * (static_cast<double>(fin[hi]) - static_cast<double>(fin[lo]));
  };

  if (rank_gauss_mode == 1) {
    // Auto mode: activate RankGauss only on skewed, heavy-tailed, or zero-inflated spiky columns so
    // clean symmetric linear features preserve exact linear oblique geometry.
    const double q25 = sorted_q(0.25);
    const double q50 = sorted_q(0.50);
    const double q75 = sorted_q(0.75);
    const double iqr = q75 - q25;
    const double xmin = static_cast<double>(fin.front());
    const double xmax = static_cast<double>(fin.back());
    bool trigger = false;
    const double span = xmax - xmin;
    if (!(iqr > 1e-6 * span)) {
      // Zero-inflated / spiky column where IQR collapsed relative to the finite span.
      trigger = true;
    } else {
      const double upper_tail = (xmax - q50) / iqr;
      const double lower_tail = (q50 - xmin) / iqr;
      if (upper_tail > 15.0 || lower_tail > 15.0) {
        trigger = true;
      }
    }
    if (!trigger) {
      return;
    }
  }

  constexpr int kGrid = 64;
  constexpr double kPLo = 0.0013498980316300933;
  constexpr double kPHi = 1.0 - kPLo;
  std::vector<float> raw_x;
  std::vector<double> raw_z;
  raw_x.reserve(kGrid);
  raw_z.reserve(kGrid);
  for (int i = 0; i < kGrid; ++i) {
    const double u = kPLo + (kPHi - kPLo) * (static_cast<double>(i) / static_cast<double>(kGrid - 1));
    const size_t idx = std::min<size_t>(n - 1, static_cast<size_t>(std::llround(u * static_cast<double>(n - 1))));
    const float xv = fin[idx];
    const double zv = NormalInvCDFClamped(u);
    raw_x.push_back(xv);
    raw_z.push_back(zv);
  }
  // Merge ties with identical float32 x into mid-rank average z so knots_x is strictly ascending in float32.
  out_kx->reserve(kGrid);
  out_kz->reserve(kGrid);
  for (size_t i = 0; i < raw_x.size();) {
    size_t j = i + 1;
    double z_sum = raw_z[i];
    while (j < raw_x.size() && raw_x[j] == raw_x[i]) {
      z_sum += raw_z[j];
      ++j;
    }
    const double kx = static_cast<double>(raw_x[i]);
    const double kz = static_cast<double>(static_cast<float>(z_sum / static_cast<double>(j - i)));
    if (out_kx->empty() || static_cast<float>(kx) > static_cast<float>(out_kx->back())) {
      const double mono_z = out_kz->empty() ? kz : std::max(out_kz->back(), kz);
      out_kx->push_back(kx);
      out_kz->push_back(mono_z);
    }
    i = j;
  }
  if (out_kx->size() < 4) {
    out_kx->clear();
    out_kz->clear();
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

inline bool SolveCholeskySPD(int32_t n, std::vector<double>* A_inout, std::vector<double>* b_inout) {
  double* A = A_inout->data();
  double* b = b_inout->data();
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j <= i; ++j) {
      double sum = A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)];
      for (int32_t k = 0; k < j; ++k) {
        sum -= A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(k)] *
               A[static_cast<size_t>(j) * static_cast<size_t>(n) + static_cast<size_t>(k)];
      }
      if (i == j) {
        if (!std::isfinite(sum) || sum <= 1e-12) {
          return false;
        }
        A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)] = std::sqrt(sum);
      } else {
        A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] =
            sum / A[static_cast<size_t>(j) * static_cast<size_t>(n) + static_cast<size_t>(j)];
      }
    }
  }
  // Forward substitution: L z = b
  for (int32_t i = 0; i < n; ++i) {
    double sum = b[i];
    for (int32_t k = 0; k < i; ++k) {
      sum -= A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(k)] * b[k];
    }
    b[i] = sum / A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)];
  }
  // Backward substitution: L^T x = z
  for (int32_t i = n - 1; i >= 0; --i) {
    double sum = b[i];
    for (int32_t k = i + 1; k < n; ++k) {
      sum -= A[static_cast<size_t>(k) * static_cast<size_t>(n) + static_cast<size_t>(i)] * b[k];
    }
    b[i] = sum / A[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)];
  }
  return true;
}

template <typename InT, bool kIsFloat16>
void GatherNormalizedColumnSup(const InT* src,
                               int64_t row_stride,
                               int64_t col_stride,
                               int32_t col,
                               const int64_t* orig_rows,
                               int64_t num_rows,
                               float ctr,
                               float scl,
                               const int64_t* rg_offsets,
                               const float* rg_knots_x,
                               const float* rg_knots_z,
                               float* out_col) {
  const ptrdiff_t r_stride = static_cast<ptrdiff_t>(row_stride);
  const ptrdiff_t col_offset = static_cast<ptrdiff_t>(col) * static_cast<ptrdiff_t>(col_stride);
  for (int64_t r = 0; r < num_rows; ++r) {
    const float z = NormalizeValueRG<InT, kIsFloat16>(
        src[static_cast<ptrdiff_t>(orig_rows[r]) * r_stride + col_offset],
        col, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z);
    out_col[r] = std::isfinite(z) ? std::max(-10.0f, std::min(10.0f, z)) : 0.0f;
  }
}

inline void GatherNormalizedColumnSupDispatch(const void* data,
                                              int data_type,
                                              int64_t row_stride,
                                              int64_t col_stride,
                                              int32_t col,
                                              const int64_t* orig_rows,
                                              int64_t num_rows,
                                              float ctr,
                                              float scl,
                                              const int64_t* rg_offsets,
                                              const float* rg_knots_x,
                                              const float* rg_knots_z,
                                              float* out_col) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      GatherNormalizedColumnSup<float, false>(reinterpret_cast<const float*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_FLOAT64:
      GatherNormalizedColumnSup<double, false>(reinterpret_cast<const double*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_INT32:
      GatherNormalizedColumnSup<int32_t, false>(reinterpret_cast<const int32_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_INT64:
      GatherNormalizedColumnSup<int64_t, false>(reinterpret_cast<const int64_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_INT8:
      GatherNormalizedColumnSup<int8_t, false>(reinterpret_cast<const int8_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_INT16:
      GatherNormalizedColumnSup<int16_t, false>(reinterpret_cast<const int16_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_UINT8:
      GatherNormalizedColumnSup<uint8_t, false>(reinterpret_cast<const uint8_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_UINT16:
      GatherNormalizedColumnSup<uint16_t, false>(reinterpret_cast<const uint16_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    case C_API_DTYPE_FLOAT16:
      GatherNormalizedColumnSup<uint16_t, true>(reinterpret_cast<const uint16_t*>(data), row_stride, col_stride, col, orig_rows, num_rows, ctr, scl, rg_offsets, rg_knots_x, rg_knots_z, out_col);
      break;
    default:
      Log::Fatal("FLC_ObliquePoolFitSupervised: unsupported data_type %d", data_type);
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
void ComputeMissingSummaryTyped(const InT* src,
                                int64_t nrow,
                                int32_t ncol,
                                int64_t row_stride,
                                int64_t col_stride,
                                int32_t na_blocks,
                                OutT* dst,
                                int num_threads) {
  const int32_t out_cols = 1 + na_blocks;
  const ptrdiff_t r_stride = static_cast<ptrdiff_t>(row_stride);
  const ptrdiff_t c_stride = static_cast<ptrdiff_t>(col_stride);
  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && max_threads > max_cap) {
    max_threads = max_cap;
  }
  if (max_threads < 1) {
    max_threads = 1;
  }
  const int par_threads = static_cast<int>(
      std::min<int64_t>(max_threads, std::max<int64_t>(1, (nrow * std::max<int32_t>(1, ncol)) / kMinOpsPerThread)));

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    OutT* out_row = dst + static_cast<size_t>(r) * static_cast<size_t>(out_cols);
    int32_t block_counts[32] = {};
    int32_t total_na = 0;
    if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
      const InT* in_row = src + static_cast<ptrdiff_t>(r) * r_stride;
      for (int32_t c = 0; c < ncol; ++c) {
        const InT raw = in_row[static_cast<ptrdiff_t>(c) * c_stride];
        bool is_na = false;
        if constexpr (kIsFloat16) {
          is_na = std::isnan(Common::HalfBitsToFloat(raw));
        } else {
          is_na = std::isnan(raw);
        }
        if (is_na) {
          ++total_na;
          const int32_t b = static_cast<int32_t>((static_cast<int64_t>(c) * na_blocks) / ncol);
          ++block_counts[b];
        }
      }
    }
    out_row[0] = static_cast<OutT>(total_na);
    for (int32_t b = 0; b < na_blocks; ++b) {
      out_row[1 + b] = static_cast<OutT>(block_counts[b]);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

template <typename OutT>
void ComputeMissingSummaryDispatch(const void* data,
                                   int data_type,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int64_t row_stride,
                                   int64_t col_stride,
                                   int32_t na_blocks,
                                   OutT* out,
                                   int num_threads) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      ComputeMissingSummaryTyped<float, false, OutT>(
          reinterpret_cast<const float*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT64:
      ComputeMissingSummaryTyped<double, false, OutT>(
          reinterpret_cast<const double*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_INT32:
      ComputeMissingSummaryTyped<int32_t, false, OutT>(
          reinterpret_cast<const int32_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_INT64:
      ComputeMissingSummaryTyped<int64_t, false, OutT>(
          reinterpret_cast<const int64_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_INT8:
      ComputeMissingSummaryTyped<int8_t, false, OutT>(
          reinterpret_cast<const int8_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_INT16:
      ComputeMissingSummaryTyped<int16_t, false, OutT>(
          reinterpret_cast<const int16_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_UINT8:
      ComputeMissingSummaryTyped<uint8_t, false, OutT>(
          reinterpret_cast<const uint8_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_UINT16:
      ComputeMissingSummaryTyped<uint16_t, false, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    case C_API_DTYPE_FLOAT16:
      ComputeMissingSummaryTyped<uint16_t, true, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, na_blocks, out, num_threads);
      break;
    default:
      Log::Fatal("FLC_ComputeMissingSummary: unsupported data_type %d", data_type);
  }
}

}  // namespace oblique_detail

inline void ComputeMissingSummary(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int64_t row_stride,
                                  int64_t col_stride,
                                  int32_t na_blocks,
                                  int out_dtype,
                                  void* out,
                                  int num_threads) {
  if (nrow < 0) {
    Log::Fatal("FLC_ComputeMissingSummary: nrow (%" PRId64 ") must be non-negative", nrow);
  }
  if (ncol < 1) {
    Log::Fatal("FLC_ComputeMissingSummary: ncol (%d) must be >= 1", ncol);
  }
  if (na_blocks < 1 || na_blocks > 32) {
    Log::Fatal("FLC_ComputeMissingSummary: na_blocks (%d) must be in [1, 32]", na_blocks);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_ComputeMissingSummary: unsupported out_dtype %d", out_dtype);
  }
  if (nrow == 0) {
    return;
  }
  if (data == nullptr || out == nullptr) {
    Log::Fatal("FLC_ComputeMissingSummary: data and out must not be null when nrow > 0");
  }
  if (out_dtype == C_API_DTYPE_FLOAT32) {
    oblique_detail::ComputeMissingSummaryDispatch<float>(
        data, data_type, nrow, ncol, row_stride, col_stride, na_blocks,
        reinterpret_cast<float*>(out), num_threads);
  } else {
    oblique_detail::ComputeMissingSummaryDispatch<double>(
        data, data_type, nrow, ncol, row_stride, col_stride, na_blocks,
        reinterpret_cast<double*>(out), num_threads);
  }
}

inline void ObliquePoolFitRankGauss(const void* data,
                                    int data_type,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int64_t row_stride,
                                    int64_t col_stride,
                                    int is_device_data,
                                    int device_id,
                                    void* cuda_stream,
                                    const double* y,
                                    int32_t num_proj,
                                    double density,
                                    double supervised_fraction,
                                    double ridge_lambda,
                                    int rank_gauss_mode,
                                    uint64_t sample_seed,
                                    uint64_t seed,
                                    int64_t sample_rows,
                                    int num_threads,
                                    double* out_center,
                                    double* out_scale,
                                    int64_t* out_proj_offsets,
                                    int32_t** out_proj_cols,
                                    double** out_proj_weights,
                                    int64_t* out_total_terms,
                                    int64_t* out_rg_offsets,
                                    double** out_rg_knots_x,
                                    double** out_rg_knots_z,
                                    int64_t* out_total_rg_knots) {
  const char* api_name = (rank_gauss_mode > 0) ? "FLC_ObliquePoolFitRankGauss" : "FLC_ObliquePoolFitSupervised";
  if (rank_gauss_mode < 0 || rank_gauss_mode > 2) {
    Log::Fatal("FLC_ObliquePoolFitRankGauss: rank_gauss_mode (%d) must be 0 (off), 1 (auto), or 2 (all)",
               rank_gauss_mode);
  }
  if (rank_gauss_mode > 0 &&
      (out_rg_offsets == nullptr || out_rg_knots_x == nullptr ||
       out_rg_knots_z == nullptr || out_total_rg_knots == nullptr)) {
    Log::Fatal("FLC_ObliquePoolFitRankGauss: RankGauss output pointer argument is null");
  }
  if (out_rg_knots_x != nullptr) *out_rg_knots_x = nullptr;
  if (out_rg_knots_z != nullptr) *out_rg_knots_z = nullptr;
  if (out_total_rg_knots != nullptr) *out_total_rg_knots = 0;
  if (!std::isfinite(supervised_fraction) || supervised_fraction < 0.0 || supervised_fraction > 1.0) {
    Log::Fatal("%s: supervised_fraction (%g) must be in [0, 1]", api_name, supervised_fraction);
  }
  if (!std::isfinite(ridge_lambda) || ridge_lambda <= 0.0) {
    Log::Fatal("%s: ridge_lambda (%g) must be finite and > 0", api_name, ridge_lambda);
  }
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%" PRId64 ") must be non-negative", api_name, nrow);
  }
  if (ncol < 2) {
    Log::Fatal("%s: need at least 2 features to form projections (got %d)", api_name, ncol);
  }
  if (is_device_data != 0 && is_device_data != 1) {
    Log::Fatal("%s: is_device_data (%d) must be 0 or 1", api_name, is_device_data);
  }
  if (num_proj <= 0) {
    Log::Fatal("%s: num_proj (%d) must be positive", api_name, num_proj);
  }
  if (!std::isfinite(density) || density < 1.0) {
    Log::Fatal("%s: density (%g) must be finite and >= 1", api_name, density);
  }
  if (sample_rows <= 0) {
    Log::Fatal("%s: sample_rows (%" PRId64 ") must be positive", api_name, sample_rows);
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
  if (out_center == nullptr || out_scale == nullptr || out_proj_offsets == nullptr ||
      out_proj_cols == nullptr || out_proj_weights == nullptr || out_total_terms == nullptr) {
    Log::Fatal("%s: output pointer argument is null", api_name);
  }
  if (nrow > 0 && data == nullptr) {
    Log::Fatal("%s: input data is null", api_name);
  }

  // Separate row-sampling RNG from projection-drawing RNG when sample_seed != seed so multi-scale
  // density chunks draw identical row samples and normalization statistics when nrow > sample_rows.
  oblique_detail::ObliqueRng sample_rng(sample_seed);
  oblique_detail::ObliqueRng rng(seed);

  // 1. Sample up to sample_rows distinct rows without replacement (sorted ascending).
  std::vector<int64_t> sampled_indices;
  const int64_t num_sample = std::min<int64_t>(nrow, sample_rows);
  if (nrow > sample_rows) {
    oblique_detail::ObliqueRng& s_rng = (sample_seed == seed) ? rng : sample_rng;
    std::unordered_set<int64_t> chosen;
    chosen.reserve(static_cast<size_t>(num_sample) * 2);
    for (int64_t j = nrow - num_sample; j < nrow; ++j) {
      const int64_t t = static_cast<int64_t>(s_rng.NextBounded(static_cast<uint64_t>(j + 1)));
      if (!chosen.insert(t).second) {
        chosen.insert(j);
      }
    }
    sampled_indices.assign(chosen.begin(), chosen.end());
    std::sort(sampled_indices.begin(), sampled_indices.end());
  }

  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && max_threads > max_cap) {
    max_threads = max_cap;
  }
  if (max_threads < 1) {
    max_threads = 1;
  }

  // 2. Compute per-feature robust center (nanmedian), scale (IQR), and optional RankGauss knots.
  std::vector<float> host_sample;
  std::vector<std::vector<double>> col_rg_x(rank_gauss_mode > 0 ? static_cast<size_t>(ncol) : 0);
  std::vector<std::vector<double>> col_rg_z(rank_gauss_mode > 0 ? static_cast<size_t>(ncol) : 0);
  if (num_sample == 0) {
    for (int32_t c = 0; c < ncol; ++c) {
      out_center[c] = 0.0;
      out_scale[c] = 1.0;
    }
  } else {
    const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, ncol));
    if (is_device_data == 1) {
      host_sample.resize(static_cast<size_t>(num_sample) * static_cast<size_t>(ncol));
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
        if (rank_gauss_mode > 0) {
          oblique_detail::ComputeColumnRankGaussKnots(
              col_vals, rank_gauss_mode, &col_rg_x[static_cast<size_t>(c)], &col_rg_z[static_cast<size_t>(c)]);
        }
        oblique_detail::ComputeColumnMedianAndScale(&col_vals, &out_center[c], &out_scale[c]);
        if (rank_gauss_mode > 0 &&
            (!std::isfinite(out_center[c]) || !std::isfinite(static_cast<float>(out_center[c])) ||
             !std::isfinite(out_scale[c]) || !std::isfinite(static_cast<float>(out_scale[c])) ||
             static_cast<float>(out_scale[c]) <= 0.0f)) {
          std::vector<float> fin_only;
          fin_only.reserve(col_vals.size());
          for (float fv : col_vals) {
            if (std::isfinite(fv)) fin_only.push_back(fv);
          }
          oblique_detail::ComputeColumnMedianAndScale(&fin_only, &out_center[c], &out_scale[c]);
          if (!std::isfinite(out_center[c]) || !std::isfinite(static_cast<float>(out_center[c]))) {
            out_center[c] = 0.0;
          }
          if (!std::isfinite(out_scale[c]) || !std::isfinite(static_cast<float>(out_scale[c])) ||
              static_cast<float>(out_scale[c]) <= 0.0f) {
            out_scale[c] = 1.0;
          }
        }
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
        if (rank_gauss_mode > 0) {
          oblique_detail::ComputeColumnRankGaussKnots(
              col_vals, rank_gauss_mode, &col_rg_x[static_cast<size_t>(c)], &col_rg_z[static_cast<size_t>(c)]);
        }
        oblique_detail::ComputeColumnMedianAndScale(&col_vals, &out_center[c], &out_scale[c]);
        if (rank_gauss_mode > 0 &&
            (!std::isfinite(out_center[c]) || !std::isfinite(static_cast<float>(out_center[c])) ||
             !std::isfinite(out_scale[c]) || !std::isfinite(static_cast<float>(out_scale[c])) ||
             static_cast<float>(out_scale[c]) <= 0.0f)) {
          std::vector<float> fin_only;
          fin_only.reserve(col_vals.size());
          for (float fv : col_vals) {
            if (std::isfinite(fv)) fin_only.push_back(fv);
          }
          oblique_detail::ComputeColumnMedianAndScale(&fin_only, &out_center[c], &out_scale[c]);
          if (!std::isfinite(out_center[c]) || !std::isfinite(static_cast<float>(out_center[c]))) {
            out_center[c] = 0.0;
          }
          if (!std::isfinite(out_scale[c]) || !std::isfinite(static_cast<float>(out_scale[c])) ||
              static_cast<float>(out_scale[c]) <= 0.0f) {
            out_scale[c] = 1.0;
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  std::vector<int64_t> rg_off_vec;
  std::vector<double> rg_x_vec;
  std::vector<double> rg_z_vec;
  std::vector<float> rg_x_f32_vec;
  std::vector<float> rg_z_f32_vec;
  if (rank_gauss_mode > 0) {
    rg_off_vec.resize(static_cast<size_t>(ncol) + 1, 0);
    int64_t tot_rg = 0;
    for (int32_t c = 0; c < ncol; ++c) {
      tot_rg += static_cast<int64_t>(col_rg_x[static_cast<size_t>(c)].size());
      rg_off_vec[static_cast<size_t>(c + 1)] = tot_rg;
    }
    rg_x_vec.reserve(static_cast<size_t>(tot_rg));
    rg_z_vec.reserve(static_cast<size_t>(tot_rg));
    rg_x_f32_vec.reserve(static_cast<size_t>(tot_rg));
    rg_z_f32_vec.reserve(static_cast<size_t>(tot_rg));
    for (int32_t c = 0; c < ncol; ++c) {
      const auto& vx = col_rg_x[static_cast<size_t>(c)];
      const auto& vz = col_rg_z[static_cast<size_t>(c)];
      for (size_t i = 0; i < vx.size(); ++i) {
        rg_x_vec.push_back(vx[i]);
        rg_z_vec.push_back(vz[i]);
        rg_x_f32_vec.push_back(static_cast<float>(vx[i]));
        rg_z_f32_vec.push_back(static_cast<float>(vz[i]));
      }
    }
  }
  const int64_t* rg_off_ptr = rg_x_f32_vec.empty() ? nullptr : rg_off_vec.data();
  const float* rg_x_f32_ptr = rg_x_f32_vec.empty() ? nullptr : rg_x_f32_vec.data();
  const float* rg_z_f32_ptr = rg_z_f32_vec.empty() ? nullptr : rg_z_f32_vec.data();

  // 3. Draw num_proj deterministic sparse feature subsets and fallback uniform weights.
  constexpr int32_t kMaxSupFeatures = 24;
  constexpr int64_t kMaxSupRows = 4096;
  int32_t num_sup = 0;
  if (y != nullptr && supervised_fraction > 0.0 && num_sample >= 8) {
    num_sup = static_cast<int32_t>(std::llround(static_cast<double>(num_proj) * supervised_fraction));
    num_sup = std::max<int32_t>(0, std::min<int32_t>(num_proj, num_sup));
  }

  const double geom_p = 1.0 / density;
  const double sup_geom_p = 1.0 / std::max(density, 4.0);
  const int32_t sup_max_k = std::min<int32_t>(ncol, kMaxSupFeatures);
  std::vector<int32_t> all_cols;
  std::vector<double> all_weights;
  all_cols.reserve(static_cast<size_t>(num_proj) * static_cast<size_t>(std::min<double>(ncol, std::max(2.0, density + 1.0))));
  all_weights.reserve(all_cols.capacity());

  out_proj_offsets[0] = 0;
  std::vector<int32_t> picked;
  std::vector<std::pair<int32_t, double>> pairs;
  std::unordered_set<int32_t> picked_set;

  for (int32_t j = 0; j < num_proj; ++j) {
    const bool is_sup = (j < num_sup);
    int32_t k = is_sup ? rng.NextGeometricClamped(sup_geom_p, sup_max_k)
                       : rng.NextGeometricClamped(geom_p, ncol);
    if (k < 2) {
      k = 2;
    }
    const int32_t cap = is_sup ? sup_max_k : ncol;
    if (k > cap) {
      k = cap;
    }
    picked.clear();
    picked.reserve(static_cast<size_t>(k));
    if (k <= 16) {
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

  // 4. Fit regularized Ridge weights on the first num_sup projections (deterministic CPU/CUDA parity).
  if (num_sup > 0) {
    std::vector<int64_t> sup_sample_pos;
    std::vector<int64_t> sup_orig_rows;
    std::vector<double> sup_y;
    const int64_t stride = std::max<int64_t>(1, num_sample / kMaxSupRows);
    sup_sample_pos.reserve(static_cast<size_t>(std::min<int64_t>(num_sample, kMaxSupRows)));
    sup_orig_rows.reserve(sup_sample_pos.capacity());
    sup_y.reserve(sup_sample_pos.capacity());
    for (int64_t pos = 0; pos < num_sample && static_cast<int64_t>(sup_y.size()) < kMaxSupRows; pos += stride) {
      const int64_t orig_r = sampled_indices.empty() ? pos : sampled_indices[static_cast<size_t>(pos)];
      const double yv = y[orig_r];
      if (std::isfinite(yv)) {
        sup_sample_pos.push_back(pos);
        sup_orig_rows.push_back(orig_r);
        sup_y.push_back(yv);
      }
    }
    const int64_t sup_m = static_cast<int64_t>(sup_y.size());
    double y_mean = 0.0;
    double y_var = 0.0;
    if (sup_m >= 8) {
      for (double v : sup_y) {
        y_mean += v;
      }
      y_mean /= static_cast<double>(sup_m);
      for (double& v : sup_y) {
        v -= y_mean;
        y_var += v * v;
      }
      y_var /= static_cast<double>(sup_m);
    }
    if (sup_m >= 8 && std::isfinite(y_var) && y_var > 1e-12) {
      std::vector<int32_t> col_to_local(static_cast<size_t>(ncol), -1);
      std::vector<int32_t> sup_cols;
      const int64_t sup_terms = out_proj_offsets[num_sup];
      for (int64_t t = 0; t < sup_terms; ++t) {
        const int32_t c = all_cols[static_cast<size_t>(t)];
        if (col_to_local[static_cast<size_t>(c)] < 0) {
          col_to_local[static_cast<size_t>(c)] = static_cast<int32_t>(sup_cols.size());
          sup_cols.push_back(c);
        }
      }
      const int32_t num_sup_cols = static_cast<int32_t>(sup_cols.size());
      // Column-major normalized clamped feature matrix Z_sup: [num_sup_cols x sup_m]
      std::vector<float> z_sup(static_cast<size_t>(num_sup_cols) * static_cast<size_t>(sup_m), 0.0f);
      const int gather_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int32_t>(1, num_sup_cols)));
      {
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(gather_threads) schedule(static) if (gather_threads > 1)
        for (int32_t lc = 0; lc < num_sup_cols; ++lc) {
          OMP_LOOP_EX_BEGIN();
          const int32_t c = sup_cols[static_cast<size_t>(lc)];
          const float ctr = static_cast<float>(out_center[c]);
          const float scl = static_cast<float>(out_scale[c]);
          float* dst_col = z_sup.data() + static_cast<size_t>(lc) * static_cast<size_t>(sup_m);
          if (is_device_data == 1) {
            for (int64_t r = 0; r < sup_m; ++r) {
              const int64_t pos = sup_sample_pos[static_cast<size_t>(r)];
              const float v = host_sample[static_cast<size_t>(pos) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
              const float z = oblique_detail::NormalizeValueRG<float, false>(
                  v, c, ctr, scl, rg_off_ptr, rg_x_f32_ptr, rg_z_f32_ptr);
              dst_col[r] = std::isfinite(z) ? std::max(-10.0f, std::min(10.0f, z)) : 0.0f;
            }
          } else {
            oblique_detail::GatherNormalizedColumnSupDispatch(
                data, data_type, row_stride, col_stride, c,
                sup_orig_rows.data(), sup_m, ctr, scl,
                rg_off_ptr, rg_x_f32_ptr, rg_z_f32_ptr, dst_col);
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      }

      const int solve_threads = static_cast<int>(std::min<int64_t>(max_threads, num_sup));
      {
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(solve_threads) schedule(static) if (solve_threads > 1)
        for (int32_t j = 0; j < num_sup; ++j) {
          OMP_LOOP_EX_BEGIN();
          const int64_t t_start = out_proj_offsets[j];
          const int64_t t_end = out_proj_offsets[j + 1];
          const int32_t k = static_cast<int32_t>(t_end - t_start);
          if (k < 2) {
            continue;
          }
          oblique_detail::ObliqueRng prng(
              seed ^ (static_cast<uint64_t>(j + 1) * 0x9e3779b97f4a7c15ULL) ^ 0xbf58476d1ce4e5b9ULL);
          // Subsample ~65% of sup_m rows deterministically per projection for hyperplane diversity.
          std::vector<int64_t> active_rows;
          active_rows.reserve(static_cast<size_t>(sup_m));
          for (int64_t r = 0; r < sup_m; ++r) {
            if (prng.NextUniform01() < 0.65) {
              active_rows.push_back(r);
            }
          }
          if (active_rows.size() < 8) {
            active_rows.clear();
            for (int64_t r = 0; r < sup_m; ++r) {
              active_rows.push_back(r);
            }
          }
          const int64_t m_act = static_cast<int64_t>(active_rows.size());
          const double jitter = std::exp(0.75 * prng.NextUniformMinus1To1());
          const double alpha = ridge_lambda * jitter * static_cast<double>(m_act);

          std::vector<const float*> col_ptrs(static_cast<size_t>(k));
          for (int32_t a = 0; a < k; ++a) {
            const int32_t lc = col_to_local[static_cast<size_t>(all_cols[static_cast<size_t>(t_start + a)])];
            col_ptrs[static_cast<size_t>(a)] = z_sup.data() + static_cast<size_t>(lc) * static_cast<size_t>(sup_m);
          }

          std::vector<double> A(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
          std::vector<double> rhs(static_cast<size_t>(k), 0.0);
          for (int64_t r : active_rows) {
            const double yr = sup_y[static_cast<size_t>(r)];
            for (int32_t a = 0; a < k; ++a) {
              const double za = static_cast<double>(col_ptrs[static_cast<size_t>(a)][r]);
              rhs[static_cast<size_t>(a)] += za * yr;
              double* A_row = A.data() + static_cast<size_t>(a) * static_cast<size_t>(k);
              for (int32_t b = 0; b <= a; ++b) {
                A_row[b] += za * static_cast<double>(col_ptrs[static_cast<size_t>(b)][r]);
              }
            }
          }
          for (int32_t a = 0; a < k; ++a) {
            A[static_cast<size_t>(a) * static_cast<size_t>(k) + static_cast<size_t>(a)] += alpha;
            for (int32_t b = 0; b < a; ++b) {
              A[static_cast<size_t>(b) * static_cast<size_t>(k) + static_cast<size_t>(a)] =
                  A[static_cast<size_t>(a) * static_cast<size_t>(k) + static_cast<size_t>(b)];
            }
          }
          if (oblique_detail::SolveCholeskySPD(k, &A, &rhs)) {
            double norm_sq = 0.0;
            bool all_finite = true;
            for (int32_t a = 0; a < k; ++a) {
              if (!std::isfinite(rhs[static_cast<size_t>(a)])) {
                all_finite = false;
                break;
              }
              norm_sq += rhs[static_cast<size_t>(a)] * rhs[static_cast<size_t>(a)];
            }
            if (all_finite && norm_sq > 1e-24) {
              const double inv_norm = 1.0 / std::sqrt(norm_sq);
              for (int32_t a = 0; a < k; ++a) {
                all_weights[static_cast<size_t>(t_start + a)] = rhs[static_cast<size_t>(a)] * inv_norm;
              }
            }
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      }
    }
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
  const int64_t total_rg = static_cast<int64_t>(rg_x_vec.size());
  std::unique_ptr<double[]> rg_x_buf;
  std::unique_ptr<double[]> rg_z_buf;
  if (rank_gauss_mode > 0) {
    std::memcpy(out_rg_offsets, rg_off_vec.data(), (static_cast<size_t>(ncol) + 1) * sizeof(int64_t));
    if (total_rg > 0) {
      rg_x_buf.reset(new double[static_cast<size_t>(total_rg)]);
      rg_z_buf.reset(new double[static_cast<size_t>(total_rg)]);
      std::memcpy(rg_x_buf.get(), rg_x_vec.data(), static_cast<size_t>(total_rg) * sizeof(double));
      std::memcpy(rg_z_buf.get(), rg_z_vec.data(), static_cast<size_t>(total_rg) * sizeof(double));
    }
    *out_rg_knots_x = rg_x_buf.release();
    *out_rg_knots_z = rg_z_buf.release();
    *out_total_rg_knots = total_rg;
  } else if (out_rg_offsets != nullptr) {
    std::fill_n(out_rg_offsets, static_cast<size_t>(ncol) + 1, static_cast<int64_t>(0));
  }
  *out_proj_cols = cols_buf.release();
  *out_proj_weights = weights_buf.release();
  *out_total_terms = total_terms;
}

inline void ObliquePoolFitSupervised(const void* data,
                                     int data_type,
                                     int64_t nrow,
                                     int32_t ncol,
                                     int64_t row_stride,
                                     int64_t col_stride,
                                     int is_device_data,
                                     int device_id,
                                     void* cuda_stream,
                                     const double* y,
                                     int32_t num_proj,
                                     double density,
                                     double supervised_fraction,
                                     double ridge_lambda,
                                     uint64_t seed,
                                     int64_t sample_rows,
                                     int num_threads,
                                     double* out_center,
                                     double* out_scale,
                                     int64_t* out_proj_offsets,
                                     int32_t** out_proj_cols,
                                     double** out_proj_weights,
                                     int64_t* out_total_terms) {
  ObliquePoolFitRankGauss(
      data, data_type, nrow, ncol, row_stride, col_stride,
      is_device_data, device_id, cuda_stream, y,
      num_proj, density, supervised_fraction, ridge_lambda, /*rank_gauss_mode=*/0,
      /*sample_seed=*/seed, seed, sample_rows, num_threads,
      out_center, out_scale, out_proj_offsets, out_proj_cols, out_proj_weights, out_total_terms,
      /*out_rg_offsets=*/nullptr, /*out_rg_knots_x=*/nullptr,
      /*out_rg_knots_z=*/nullptr, /*out_total_rg_knots=*/nullptr);
}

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
  ObliquePoolFitSupervised(
      data, data_type, nrow, ncol, row_stride, col_stride,
      is_device_data, device_id, cuda_stream,
      /*y=*/nullptr, num_proj, density, /*supervised_fraction=*/0.0, /*ridge_lambda=*/1.0,
      seed, sample_rows, num_threads,
      out_center, out_scale, out_proj_offsets, out_proj_cols, out_proj_weights, out_total_terms);
}

inline void ObliquePoolFitFree(int32_t* proj_cols, double* proj_weights) {
  delete[] proj_cols;
  delete[] proj_weights;
}

inline void ObliquePoolFitRankGaussFree(double* rg_knots_x, double* rg_knots_z) {
  delete[] rg_knots_x;
  delete[] rg_knots_z;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_OBLIQUE_TRANSFORM_HPP_
