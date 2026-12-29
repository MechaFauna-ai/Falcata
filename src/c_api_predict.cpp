/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/arrow.h>
#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/threading.h>

#ifdef USE_METAL
#include <unistd.h>
#endif  // USE_METAL

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include <Falcata/cuda/cuda_utils.hu>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "boosting/cuda/cuda_predictor.hpp"
#endif  // USE_CUDA

#ifdef USE_METAL
#include <cstdlib>
#include <exception>
#include <thread>
#include "boosting/gbdt.h"
#include "boosting/metal/metal_ensemble_aggregate.hpp"
#include "boosting/metal/metal_predictor.hpp"
#include "boosting/metal/metal_predictor_pdp.hpp"
#include "boosting/metal/metal_vector_predictor.hpp"
#include "io/metal/metal_cat_ctr.hpp"
#include "io/metal/metal_feature_pool.hpp"
#include "metal/metal_context.hpp"
#endif  // USE_METAL

#include "application/predictor.hpp"
#include "boosting/predict_device_router.hpp"
#include "c_api_booster_internal.hpp"
#include "c_api_csc_row_iterator.hpp"
#include "boosting/composite_boosting.hpp"
#include "boosting/signed_magnitude.hpp"
#include "boosting/ensemble_aggregate.hpp"
#include "c_api_internal.hpp"
#include "objective/distributional_math.hpp"
#include "objective/ordinal_cdf_objective.hpp"
#ifdef USE_CUDA
#include "objective/cuda/cuda_ordinal_cdf_objective.hpp"
#endif  // USE_CUDA
#include "c_api_predict_batch_threads.hpp"
#ifndef LGB_R_BUILD
#include "arrow/array.hpp"
#endif  // LGB_R_BUILD

namespace Falcata {

#ifndef LGB_R_BUILD
template <typename ArrowT>
static inline void FillArrowNumericTile(const ArrowChunkedArray::StructChunk::Column& col,
                                        int64_t local_start, int32_t count, int row_stride, int col_idx,
                                        double* tile_buf) {
  const ArrowT* src = static_cast<const ArrowT*>(col.data);
  const int64_t base = col.offset + local_start;
  const size_t stride = static_cast<size_t>(row_stride);
  double* dst = tile_buf + static_cast<size_t>(col_idx);
  if (col.validity == nullptr) {
    for (int32_t r = 0; r < count; ++r) {
      dst[static_cast<size_t>(r) * stride] = static_cast<double>(src[base + r]);
    }
  } else {
    const uint8_t* validity = col.validity;
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    for (int32_t r = 0; r < count; ++r) {
      const int64_t idx = base + r;
      dst[static_cast<size_t>(r) * stride] =
          ArrowBitGet(validity, idx) ? static_cast<double>(src[idx]) : nan_val;
    }
  }
}

static inline void FillArrowBoolTile(const ArrowChunkedArray::StructChunk::Column& col,
                                     int64_t local_start, int32_t count, int row_stride, int col_idx,
                                     double* tile_buf) {
  const uint8_t* bits = static_cast<const uint8_t*>(col.data);
  const int64_t base = col.offset + local_start;
  const size_t stride = static_cast<size_t>(row_stride);
  double* dst = tile_buf + static_cast<size_t>(col_idx);
  if (col.validity == nullptr) {
    for (int32_t r = 0; r < count; ++r) {
      dst[static_cast<size_t>(r) * stride] = ArrowBitGet(bits, base + r) ? 1.0 : 0.0;
    }
  } else {
    const uint8_t* validity = col.validity;
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    for (int32_t r = 0; r < count; ++r) {
      const int64_t idx = base + r;
      dst[static_cast<size_t>(r) * stride] =
          ArrowBitGet(validity, idx) ? (ArrowBitGet(bits, idx) ? 1.0 : 0.0) : nan_val;
    }
  }
}

static inline void FillArrowColumnTile(ArrowType col_type,
                                       const ArrowChunkedArray::StructChunk::Column& col,
                                       int64_t local_start, int32_t count, int row_stride, int col_idx,
                                       double* tile_buf) {
  switch (col_type) {
    case ArrowType::DOUBLE:
      FillArrowNumericTile<double>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::FLOAT:
      FillArrowNumericTile<float>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::INT8:
      FillArrowNumericTile<int8_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::INT16:
      FillArrowNumericTile<int16_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::INT32:
      FillArrowNumericTile<int32_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::INT64:
      FillArrowNumericTile<int64_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::UINT8:
      FillArrowNumericTile<uint8_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::UINT16:
      FillArrowNumericTile<uint16_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::UINT32:
      FillArrowNumericTile<uint32_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::UINT64:
      FillArrowNumericTile<uint64_t>(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    case ArrowType::BOOL:
      FillArrowBoolTile(col, local_start, count, row_stride, col_idx, tile_buf);
      break;
    default:
      Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(col_type));
  }
}

static inline double ReadArrowCell(ArrowType col_type,
                                   const ArrowChunkedArray::StructChunk::Column& col,
                                   int64_t local_row) {
  const int64_t idx = col.offset + local_row;
  if (col.validity != nullptr && !ArrowBitGet(col.validity, idx)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  switch (col_type) {
    case ArrowType::DOUBLE:
      return static_cast<const double*>(col.data)[idx];
    case ArrowType::FLOAT:
      return static_cast<double>(static_cast<const float*>(col.data)[idx]);
    case ArrowType::INT8:
      return static_cast<double>(static_cast<const int8_t*>(col.data)[idx]);
    case ArrowType::INT16:
      return static_cast<double>(static_cast<const int16_t*>(col.data)[idx]);
    case ArrowType::INT32:
      return static_cast<double>(static_cast<const int32_t*>(col.data)[idx]);
    case ArrowType::INT64:
      return static_cast<double>(static_cast<const int64_t*>(col.data)[idx]);
    case ArrowType::UINT8:
      return static_cast<double>(static_cast<const uint8_t*>(col.data)[idx]);
    case ArrowType::UINT16:
      return static_cast<double>(static_cast<const uint16_t*>(col.data)[idx]);
    case ArrowType::UINT32:
      return static_cast<double>(static_cast<const uint32_t*>(col.data)[idx]);
    case ArrowType::UINT64:
      return static_cast<double>(static_cast<const uint64_t*>(col.data)[idx]);
    case ArrowType::BOOL:
      return ArrowBitGet(static_cast<const uint8_t*>(col.data), idx) ? 1.0 : 0.0;
    default:
      Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(col_type));
      return 0.0;
  }
}
#endif  // LGB_R_BUILD

static inline double ReadColumnCell(const ColumnArrayDesc& col, int32_t row, bool need_sanitize) {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  if (col.na_mask != nullptr && col.na_mask[row] != 0) {
    return kNaN;
  }
  auto read_val = [&](auto tag, auto is_half_tag, auto is_bool_tag) -> double {
    using T = decltype(tag);
    constexpr bool kIsHalf = decltype(is_half_tag)::value;
    constexpr bool kIsBool = decltype(is_bool_tag)::value;
    T raw = IsAlignedContiguous<T>(col)
                ? static_cast<const T*>(col.data)[row]
                : LoadStridedElem<T>(col.data, col.stride, static_cast<int64_t>(row));
    double v = ConvertColumnVal<T, kIsHalf, kIsBool>(raw, col.neg_is_na);
    if constexpr (std::is_floating_point_v<T> || kIsHalf) {
      if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
        v = 0.0;
      }
    }
    return v;
  };
  switch (col.dtype) {
    case C_API_DTYPE_FLOAT64:
      return read_val(double{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_FLOAT32:
      return read_val(float{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_FLOAT16:
      return read_val(uint16_t{}, std::true_type{}, std::false_type{});
    case C_API_DTYPE_INT8:
      return read_val(int8_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_INT16:
      return read_val(int16_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_INT32:
      return read_val(int32_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_INT64:
      return read_val(int64_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_UINT8:
      return read_val(uint8_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_UINT16:
      return read_val(uint16_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_UINT32:
      return read_val(uint32_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_UINT64:
      return read_val(uint64_t{}, std::false_type{}, std::false_type{});
    case C_API_DTYPE_BOOL:
      return read_val(uint8_t{}, std::false_type{}, std::true_type{});
    default:
      Log::Fatal("Unsupported column dtype %d", col.dtype);
      return 0.0;
  }
}

template <typename T, bool IsHalf = false, bool IsBool = false>
static inline void FillColumnNumericTile(const ColumnArrayDesc& col, int32_t row_start, int32_t count,
                                         int row_stride, int col_idx, bool need_sanitize, double* tile_buf) {
  const size_t dst_stride = static_cast<size_t>(row_stride);
  double* dst = tile_buf + static_cast<size_t>(col_idx);
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const uint8_t* mask = (col.na_mask != nullptr) ? (col.na_mask + row_start) : nullptr;
  const bool contiguous = IsAlignedContiguous<T>(col);
  const bool neg_is_na = col.neg_is_na;

  auto emit = [&](auto get_elem) {
    if (mask == nullptr) {
      if constexpr (std::is_floating_point_v<T> || IsHalf) {
        if (!need_sanitize) {
          for (int32_t r = 0; r < count; ++r) {
            dst[static_cast<size_t>(r) * dst_stride] = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
          }
        } else {
          for (int32_t r = 0; r < count; ++r) {
            const double v = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
            dst[static_cast<size_t>(r) * dst_stride] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
          }
        }
      } else if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
        if (!neg_is_na) {
          for (int32_t r = 0; r < count; ++r) {
            dst[static_cast<size_t>(r) * dst_stride] = static_cast<double>(get_elem(r));
          }
        } else {
          for (int32_t r = 0; r < count; ++r) {
            const T v = get_elem(r);
            dst[static_cast<size_t>(r) * dst_stride] = (v < 0) ? kNaN : static_cast<double>(v);
          }
        }
      } else {
        for (int32_t r = 0; r < count; ++r) {
          dst[static_cast<size_t>(r) * dst_stride] = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
        }
      }
    } else {
      if constexpr (std::is_floating_point_v<T> || IsHalf) {
        if (!need_sanitize) {
          for (int32_t r = 0; r < count; ++r) {
            dst[static_cast<size_t>(r) * dst_stride] =
                (mask[r] != 0) ? kNaN : ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
          }
        } else {
          for (int32_t r = 0; r < count; ++r) {
            if (mask[r] != 0) {
              dst[static_cast<size_t>(r) * dst_stride] = kNaN;
            } else {
              const double v = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
              dst[static_cast<size_t>(r) * dst_stride] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
            }
          }
        }
      } else if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
        if (!neg_is_na) {
          for (int32_t r = 0; r < count; ++r) {
            dst[static_cast<size_t>(r) * dst_stride] = (mask[r] != 0) ? kNaN : static_cast<double>(get_elem(r));
          }
        } else {
          for (int32_t r = 0; r < count; ++r) {
            if (mask[r] != 0) {
              dst[static_cast<size_t>(r) * dst_stride] = kNaN;
            } else {
              const T v = get_elem(r);
              dst[static_cast<size_t>(r) * dst_stride] = (v < 0) ? kNaN : static_cast<double>(v);
            }
          }
        }
      } else {
        for (int32_t r = 0; r < count; ++r) {
          dst[static_cast<size_t>(r) * dst_stride] =
              (mask[r] != 0) ? kNaN : ConvertColumnVal<T, IsHalf, IsBool>(get_elem(r), false);
        }
      }
    }
  };

  if (contiguous) {
    const T* src = static_cast<const T*>(col.data) + row_start;
    emit([&](int32_t r) -> T { return src[r]; });
  } else {
    const uint8_t* base = static_cast<const uint8_t*>(col.data) + static_cast<int64_t>(row_start) * col.stride;
    const int64_t stride = col.stride;
    emit([&](int32_t r) -> T { return LoadStridedElem<T>(base, stride, static_cast<int64_t>(r)); });
  }
}

static inline void FillColumnTile(const ColumnArrayDesc& col, int32_t row_start, int32_t count,
                                  int row_stride, int col_idx, bool need_sanitize, double* tile_buf) {
  switch (col.dtype) {
    case C_API_DTYPE_FLOAT64:
      FillColumnNumericTile<double>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_FLOAT32:
      FillColumnNumericTile<float>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_FLOAT16:
      FillColumnNumericTile<uint16_t, true, false>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_INT8:
      FillColumnNumericTile<int8_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_INT16:
      FillColumnNumericTile<int16_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_INT32:
      FillColumnNumericTile<int32_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_INT64:
      FillColumnNumericTile<int64_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_UINT8:
      FillColumnNumericTile<uint8_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_UINT16:
      FillColumnNumericTile<uint16_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_UINT32:
      FillColumnNumericTile<uint32_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_UINT64:
      FillColumnNumericTile<uint64_t>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    case C_API_DTYPE_BOOL:
      FillColumnNumericTile<uint8_t, false, true>(col, row_start, count, row_stride, col_idx, need_sanitize, tile_buf);
      break;
    default:
      Log::Fatal("Unsupported column dtype %d", col.dtype);
  }
}

// Fast-path prediction config lookup: reuse a single default Config when parameter is empty/null
// instead of constructing and parsing a full Config struct on every low-latency predict call.
static inline const Config& GetPredictionConfig(const char* parameter, std::unique_ptr<Config>* owned) {
  static const Config default_config = Config::ForPrediction(nullptr);
  if (parameter != nullptr && parameter[0] != '\0') {
    owned->reset(new Config());
    (*owned)->SetForPrediction(Config::Str2Map(parameter));
    return **owned;
  }
  return default_config;
}

static inline void CheckDensePredictInput(int data_type, int32_t ncol) {
  if (ncol < 0) {
    Log::Fatal("Number of columns (%d) must be non-negative in dense matrix prediction", ncol);
  }
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
    case C_API_DTYPE_FLOAT64:
    case C_API_DTYPE_INT8:
    case C_API_DTYPE_INT16:
    case C_API_DTYPE_UINT8:
    case C_API_DTYPE_UINT16:
    case C_API_DTYPE_FLOAT16:
      return;
    default:
      Log::Fatal("Unknown data type in dense matrix prediction");
  }
}

template <typename T>
static inline void CopyDenseRawRowTyped(const T* src, int32_t nrow, int32_t ncol, int is_row_major,
                                        int32_t row_idx, int raw_cols, double* dst) {
  if (is_row_major) {
    const T* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    for (int j = 0; j < raw_cols; ++j) {
      dst[j] = static_cast<double>(row_ptr[j]);
    }
  } else {
    const size_t stride = static_cast<size_t>(nrow);
    for (int j = 0; j < raw_cols; ++j) {
      dst[j] = static_cast<double>(src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]);
    }
  }
}

static inline void SanitizeDoubleRow(double* row, int n) {
  for (int j = 0; j < n; ++j) {
    const double v = row[j];
    if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
      row[j] = 0.0;
    }
  }
}

static inline void CopyDenseRawRowUnsanitized(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                              int is_row_major, int32_t row_idx, int raw_cols, double* dst) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT64:
      CopyDenseRawRowTyped(reinterpret_cast<const double*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_FLOAT32:
      CopyDenseRawRowTyped(reinterpret_cast<const float*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_INT8:
      CopyDenseRawRowTyped(reinterpret_cast<const int8_t*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_INT16:
      CopyDenseRawRowTyped(reinterpret_cast<const int16_t*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_UINT8:
      CopyDenseRawRowTyped(reinterpret_cast<const uint8_t*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_UINT16:
      CopyDenseRawRowTyped(reinterpret_cast<const uint16_t*>(data), nrow, ncol, is_row_major, row_idx, raw_cols, dst);
      break;
    case C_API_DTYPE_FLOAT16: {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
      if (is_row_major) {
        const uint16_t* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
        for (int j = 0; j < raw_cols; ++j) {
          dst[j] = static_cast<double>(Falcata::Common::HalfBitsToFloat(row_ptr[j]));
        }
      } else {
        const size_t stride = static_cast<size_t>(nrow);
        for (int j = 0; j < raw_cols; ++j) {
          dst[j] = static_cast<double>(Falcata::Common::HalfBitsToFloat(
              src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]));
        }
      }
      break;
    }
    default:
      Log::Fatal("Unknown data type in dense matrix prediction");
      break;
  }
}

static inline void FillDenseEmbeddedRowDouble(const EmbeddedCatCTRPool* ctr_pool,
                                              const EmbeddedFeaturePool* fp_pool,
                                              const EmbeddedObliquePool* oblique_pool,
                                              const void* data, int data_type,
                                              int32_t nrow, int32_t ncol, int is_row_major, int32_t row_idx,
                                              bool need_sanitize, int total_features, double* dst) {
  const int p_raw = (ctr_pool != nullptr)
                        ? ctr_pool->num_raw_features
                        : ((fp_pool != nullptr) ? fp_pool->num_input_features : oblique_pool->num_raw_features);
  CopyDenseRawRowUnsanitized(data, data_type, nrow, ncol, is_row_major, row_idx, p_raw, dst);
  if (ctr_pool != nullptr) {
    ctr_pool->ComputeCTRRow(dst, dst + ctr_pool->num_raw_features);
  }
  if (fp_pool != nullptr) {
    fp_pool->ComputeFeaturesRow(dst, dst + fp_pool->num_input_features);
  }
  if (oblique_pool != nullptr) {
    oblique_pool->ComputeProjectionsRow(dst, dst + oblique_pool->num_raw_features);
  }
  if (need_sanitize) {
    SanitizeDoubleRow(dst, total_features);
  }
}

static inline void FillDenseEmbeddedRowFloat(const EmbeddedCatCTRPool* ctr_pool,
                                             const EmbeddedFeaturePool* fp_pool,
                                             const EmbeddedObliquePool* oblique_pool,
                                             const float* src,
                                             int32_t nrow, int32_t ncol, int is_row_major, int32_t row_idx,
                                             float* dst) {
  const int p_raw = (ctr_pool != nullptr)
                        ? ctr_pool->num_raw_features
                        : ((fp_pool != nullptr) ? fp_pool->num_input_features : oblique_pool->num_raw_features);
  if (is_row_major || nrow == 1) {
    std::memcpy(dst, src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol),
                static_cast<size_t>(p_raw) * sizeof(float));
  } else {
    const size_t stride = static_cast<size_t>(nrow);
    for (int j = 0; j < p_raw; ++j) {
      dst[j] = src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)];
    }
  }
  if (ctr_pool != nullptr) {
    ctr_pool->ComputeCTRRowFloat(dst, dst + ctr_pool->num_raw_features);
  }
  if (fp_pool != nullptr) {
    fp_pool->ComputeFeaturesRowFloat(dst, dst + fp_pool->num_input_features);
  }
  if (oblique_pool != nullptr) {
    oblique_pool->ComputeProjectionsRow(dst, dst + oblique_pool->num_raw_features);
  }
}

static inline void CheckPredictInputCols(const Boosting* boosting, int ncol, bool disable_shape_check) {
  const EmbeddedCatCTRPool* ctr_pool = boosting->GetCatCTRPool();
  const EmbeddedFeaturePool* fp_pool = boosting->GetFeaturePool();
  const EmbeddedObliquePool* oblique_pool = boosting->GetObliquePool();
  if (ctr_pool != nullptr || fp_pool != nullptr || oblique_pool != nullptr) {
    const int expected_raw =
        (ctr_pool != nullptr)
            ? ctr_pool->num_raw_features
            : ((fp_pool != nullptr) ? fp_pool->num_input_features : oblique_pool->num_raw_features);
    const int n_pools =
        (ctr_pool != nullptr ? 1 : 0) + (fp_pool != nullptr ? 1 : 0) + (oblique_pool != nullptr ? 1 : 0);
    const char* pool_label =
        (n_pools > 1)
            ? "embedded feature transform pools"
            : ((ctr_pool != nullptr)
                   ? "embedded CatCTR pool"
                   : ((fp_pool != nullptr) ? "embedded FeaturePool" : "embedded oblique pool"));
    if (!disable_shape_check && ncol != expected_raw) {
      Log::Fatal("The number of features in data (%d) is not the same as the model's expected raw input features (%d) "
                 "for %s.\n"
                 "You can set ``predict_disable_shape_check=true`` to discard this error (must still supply >= %d columns).",
                 ncol, expected_raw, pool_label, expected_raw);
    }
    if (ncol < expected_raw) {
      Log::Fatal("The number of features in data (%d) is fewer than the model's %s raw features (%d).",
                 ncol, pool_label, expected_raw);
    }
    return;
  }
  if (!disable_shape_check && ncol != boosting->MaxFeatureIdx() + 1) {
    Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"
               "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.",
               ncol, boosting->MaxFeatureIdx() + 1);
  }
}

template <typename T>
static inline void CopyDenseFloatRow(const T* src, int32_t nrow, int32_t ncol, int is_row_major,
                                     int32_t row_idx, int copy_cols, double* dst, bool need_sanitize = true) {
  if (is_row_major) {
    const T* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    if (need_sanitize) {
      for (int j = 0; j < copy_cols; ++j) {
        const double v = static_cast<double>(row_ptr[j]);
        dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
      }
    } else {
      for (int j = 0; j < copy_cols; ++j) {
        dst[j] = static_cast<double>(row_ptr[j]);
      }
    }
  } else {
    const size_t stride = static_cast<size_t>(nrow);
    if (need_sanitize) {
      for (int j = 0; j < copy_cols; ++j) {
        const double v = static_cast<double>(
            src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]);
        dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
      }
    } else {
      for (int j = 0; j < copy_cols; ++j) {
        dst[j] = static_cast<double>(
            src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]);
      }
    }
  }
}

template <typename T>
static inline void CopyDenseIntRow(const T* src, int32_t nrow, int32_t ncol, int is_row_major,
                                   int32_t row_idx, int copy_cols, double* dst) {
  // All non-zero integers have |v| >= 1 > kZeroThreshold and are finite, so no sanitization needed.
  if (is_row_major) {
    const T* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    for (int j = 0; j < copy_cols; ++j) {
      dst[j] = static_cast<double>(row_ptr[j]);
    }
  } else {
    const size_t stride = static_cast<size_t>(nrow);
    for (int j = 0; j < copy_cols; ++j) {
      dst[j] = static_cast<double>(
          src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]);
    }
  }
}

// Prepare a dense double[num_feature] row pointer for direct prediction, matching
// RowFunctionFromDenseMatrix's exact dtype handling and kZeroThreshold sanitization (values with
// 0 < |v| <= kZeroThreshold become 0.0; NaNs are preserved; missing tail columns < num_feature
// are zero). For row-major float64 with ncol >= num_feature and no tiny non-zero entries,
// returns the input pointer directly with zero copies and zero writes.
static inline const double* PrepareDenseRow(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                            int is_row_major, int32_t row_idx, int num_feature,
                                            std::vector<double>* scratch, bool need_sanitize = true) {
  CheckDensePredictInput(data_type, ncol);
  const int copy_cols = std::min<int>(ncol, num_feature);
  if (data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature) {
    const double* row_ptr = reinterpret_cast<const double*>(data) +
                            static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    if (!need_sanitize) {
      return row_ptr;
    }
    bool clean = true;
    for (int j = 0; j < num_feature; ++j) {
      const double v = row_ptr[j];
      if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
        clean = false;
        break;
      }
    }
    if (clean) {
      return row_ptr;
    }
  }
  if (static_cast<int>(scratch->size()) != num_feature) {
    scratch->assign(static_cast<size_t>(num_feature), 0.0);
  }
  double* dst = scratch->data();
  switch (data_type) {
    case C_API_DTYPE_FLOAT64:
      CopyDenseFloatRow(reinterpret_cast<const double*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst,
                        need_sanitize);
      break;
    case C_API_DTYPE_FLOAT32:
      CopyDenseFloatRow(reinterpret_cast<const float*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst,
                        need_sanitize);
      break;
    case C_API_DTYPE_INT8:
      CopyDenseIntRow(reinterpret_cast<const int8_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
      break;
    case C_API_DTYPE_INT16:
      CopyDenseIntRow(reinterpret_cast<const int16_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
      break;
    case C_API_DTYPE_UINT8:
      CopyDenseIntRow(reinterpret_cast<const uint8_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
      break;
    case C_API_DTYPE_UINT16:
      CopyDenseIntRow(reinterpret_cast<const uint16_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
      break;
    case C_API_DTYPE_FLOAT16: {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
      if (is_row_major) {
        const uint16_t* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
        for (int j = 0; j < copy_cols; ++j) {
          const double v = static_cast<double>(Falcata::Common::HalfBitsToFloat(row_ptr[j]));
          dst[j] = (!need_sanitize || std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
        }
      } else {
        const size_t stride = static_cast<size_t>(nrow);
        for (int j = 0; j < copy_cols; ++j) {
          const double v = static_cast<double>(Falcata::Common::HalfBitsToFloat(
              src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]));
          dst[j] = (!need_sanitize || std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
        }
      }
      break;
    }
    default:
      Log::Fatal("Unknown data type in dense matrix prediction");
      return nullptr;
  }
  if (copy_cols < num_feature) {
    std::memset(dst + copy_cols, 0, sizeof(double) * static_cast<size_t>(num_feature - copy_cols));
  }
  return dst;
}

// Prepare one row for cache-blocked dense batch prediction. Returns a direct pointer for clean
// row-major float64 with ncol >= num_feature; otherwise writes into dst_slot (length num_feature).
static inline const double* PrepareDenseBatchRow(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                                 int is_row_major, int32_t row_idx, int num_feature,
                                                 double* dst_slot, bool need_sanitize = true) {
  const int copy_cols = std::min<int>(ncol, num_feature);
  if (data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature) {
    const double* row_ptr = reinterpret_cast<const double*>(data) +
                            static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    if (!need_sanitize) {
      return row_ptr;
    }
    bool clean = true;
    for (int j = 0; j < num_feature; ++j) {
      const double v = row_ptr[j];
      if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
        clean = false;
        break;
      }
    }
    if (clean) {
      return row_ptr;
    }
  }
  switch (data_type) {
    case C_API_DTYPE_FLOAT64:
      CopyDenseFloatRow(reinterpret_cast<const double*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                        dst_slot, need_sanitize);
      break;
    case C_API_DTYPE_FLOAT32:
      CopyDenseFloatRow(reinterpret_cast<const float*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                        dst_slot, need_sanitize);
      break;
    case C_API_DTYPE_INT8:
      CopyDenseIntRow(reinterpret_cast<const int8_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                           dst_slot);
      break;
    case C_API_DTYPE_INT16:
      CopyDenseIntRow(reinterpret_cast<const int16_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                           dst_slot);
      break;
    case C_API_DTYPE_UINT8:
      CopyDenseIntRow(reinterpret_cast<const uint8_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                           dst_slot);
      break;
    case C_API_DTYPE_UINT16:
      CopyDenseIntRow(reinterpret_cast<const uint16_t*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                           dst_slot);
      break;
    case C_API_DTYPE_FLOAT16: {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
      if (is_row_major) {
        const uint16_t* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
        for (int j = 0; j < copy_cols; ++j) {
          const double v = static_cast<double>(Falcata::Common::HalfBitsToFloat(row_ptr[j]));
          dst_slot[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
        }
      } else {
        const size_t stride = static_cast<size_t>(nrow);
        for (int j = 0; j < copy_cols; ++j) {
          const double v = static_cast<double>(Falcata::Common::HalfBitsToFloat(
              src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]));
          dst_slot[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
        }
      }
      break;
    }
    default:
      Log::Fatal("Unknown data type in dense matrix prediction");
      return nullptr;
  }
  if (copy_cols < num_feature) {
    std::memset(dst_slot + copy_cols, 0, sizeof(double) * static_cast<size_t>(num_feature - copy_cols));
  }
  return dst_slot;
}

// Pad row stride by 1 cache line (8 doubles) when num_feature is a multiple of 64 to avoid
// L1d set-conflict aliasing and 4K-aliasing stalls during column-outer staging and 4-row evaluation.
static inline int PaddedStageRowStride(int num_feature) {
  return (num_feature >= 64 && num_feature <= INT32_MAX - 8 && (num_feature & 63) == 0)
             ? (num_feature + 8)
             : num_feature;
}

// Column-outer 8x8 micro-tiled transpose for staging a contiguous row block [row_start, row_start + block_rows)
// from a column-major dense matrix into a row-major double[block_rows * row_stride] staging buffer.
// Reads 8 source columns sequentially into an 8x8 local tile and writes 8-double contiguous rows into dst.
// Caller guarantees columns [copy_cols, num_feature) of dst are already zero-initialized.
template <typename T, typename ConvertFn>
static void StageColMajorTile(const T* src, int32_t nrow, int32_t row_start,
                              int32_t block_rows, int copy_cols, int row_stride,
                              double* dst, ConvertFn&& convert) {
  constexpr int kTileR = 8;
  constexpr int kTileC = 8;
  const size_t src_stride = static_cast<size_t>(nrow);
  const size_t dst_stride = static_cast<size_t>(row_stride);

  int j0 = 0;
  for (; j0 <= copy_cols - kTileC; j0 += kTileC) {
    int32_t r0 = 0;
    for (; r0 <= block_rows - kTileR; r0 += kTileR) {
      double tile[kTileC][kTileR];
      const size_t row_off = static_cast<size_t>(row_start) + static_cast<size_t>(r0);
      for (int c = 0; c < kTileC; ++c) {
        const T* col = src + static_cast<size_t>(j0 + c) * src_stride + row_off;
        for (int r = 0; r < kTileR; ++r) {
          tile[c][r] = convert(col[r]);
        }
      }
      for (int r = 0; r < kTileR; ++r) {
        double* out = dst + static_cast<size_t>(r0 + r) * dst_stride + static_cast<size_t>(j0);
        for (int c = 0; c < kTileC; ++c) {
          out[c] = tile[c][r];
        }
      }
    }
    if (r0 < block_rows) {
      const int32_t rem_r = block_rows - r0;
      const size_t row_off = static_cast<size_t>(row_start) + static_cast<size_t>(r0);
      for (int c = 0; c < kTileC; ++c) {
        const T* col = src + static_cast<size_t>(j0 + c) * src_stride + row_off;
        double* out = dst + static_cast<size_t>(r0) * dst_stride + static_cast<size_t>(j0 + c);
        for (int32_t r = 0; r < rem_r; ++r) {
          out[static_cast<size_t>(r) * dst_stride] = convert(col[r]);
        }
      }
    }
  }
  for (int j = j0; j < copy_cols; ++j) {
    const T* col = src + static_cast<size_t>(j) * src_stride + static_cast<size_t>(row_start);
    double* out = dst + static_cast<size_t>(j);
    for (int32_t r = 0; r < block_rows; ++r) {
      out[static_cast<size_t>(r) * dst_stride] = convert(col[r]);
    }
  }
}

static void StageColMajorDenseBlock(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                    int32_t row_start, int32_t block_rows, int num_feature,
                                    int row_stride, bool need_sanitize, double* dst) {
  const int copy_cols = std::min<int>(ncol, num_feature);
  auto sanitize = [](double v) -> double {
    return (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
  };
  switch (data_type) {
    case C_API_DTYPE_FLOAT64: {
      const double* src = reinterpret_cast<const double*>(data);
      if (need_sanitize) {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst, sanitize);
      } else {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst,
                          [](double v) -> double { return v; });
      }
      break;
    }
    case C_API_DTYPE_FLOAT32: {
      const float* src = reinterpret_cast<const float*>(data);
      if (need_sanitize) {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst,
                          [&](float x) -> double { return sanitize(static_cast<double>(x)); });
      } else {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst,
                          [](float x) -> double { return static_cast<double>(x); });
      }
      break;
    }
    case C_API_DTYPE_INT8:
      StageColMajorTile(reinterpret_cast<const int8_t*>(data), nrow, row_start, block_rows,
                        copy_cols, row_stride, dst, [](int8_t x) -> double { return static_cast<double>(x); });
      break;
    case C_API_DTYPE_INT16:
      StageColMajorTile(reinterpret_cast<const int16_t*>(data), nrow, row_start, block_rows,
                        copy_cols, row_stride, dst, [](int16_t x) -> double { return static_cast<double>(x); });
      break;
    case C_API_DTYPE_UINT8:
      StageColMajorTile(reinterpret_cast<const uint8_t*>(data), nrow, row_start, block_rows,
                        copy_cols, row_stride, dst, [](uint8_t x) -> double { return static_cast<double>(x); });
      break;
    case C_API_DTYPE_UINT16:
      StageColMajorTile(reinterpret_cast<const uint16_t*>(data), nrow, row_start, block_rows,
                        copy_cols, row_stride, dst, [](uint16_t x) -> double { return static_cast<double>(x); });
      break;
    case C_API_DTYPE_FLOAT16: {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
      if (need_sanitize) {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst,
                          [&](uint16_t bits) -> double {
                            return sanitize(static_cast<double>(Falcata::Common::HalfBitsToFloat(bits)));
                          });
      } else {
        StageColMajorTile(src, nrow, row_start, block_rows, copy_cols, row_stride, dst,
                          [](uint16_t bits) -> double {
                            return static_cast<double>(Falcata::Common::HalfBitsToFloat(bits));
                          });
      }
      break;
    }
    default:
      Log::Fatal("Unknown data type in dense matrix prediction");
  }
}

static inline void ReadCSRRowBounds(const void* indptr, int indptr_type, int64_t row_idx,
                                    int64_t* out_start, int64_t* out_end) {
  if (indptr_type == C_API_DTYPE_INT32) {
    const int32_t* ptr = reinterpret_cast<const int32_t*>(indptr);
    *out_start = ptr[row_idx];
    *out_end = ptr[row_idx + 1];
  } else {
    const int64_t* ptr = reinterpret_cast<const int64_t*>(indptr);
    *out_start = ptr[row_idx];
    *out_end = ptr[row_idx + 1];
  }
}

// RAII guard ensuring scattered entries in a reusable dense buffer are always cleared to 0.0,
// even if prediction throws.
struct ScopedSparseBufClear {
  double* buf;
  int num_feature;
  const int32_t* indices;
  int64_t start;
  int64_t end;
  ~ScopedSparseBufClear() {
    if (buf == nullptr) return;
    const size_t nnz = static_cast<size_t>(std::max<int64_t>(0, end - start));
    if (nnz > static_cast<size_t>(num_feature / 2)) {
      std::memset(buf, 0, sizeof(double) * static_cast<size_t>(num_feature));
    } else {
      for (int64_t k = start; k < end; ++k) {
        const int idx = indices[k];
        if (idx >= 0 && idx < num_feature) {
          buf[idx] = 0.0;
        }
      }
    }
  }
};

template <typename DataT>
static inline void PredictCSRRowTyped(const Predictor* predictor, const int32_t* indices, const DataT* data_ptr,
                                      int64_t start, int64_t end, std::vector<double>* dense_buf,
                                      std::unordered_map<int, double>* map_buf, double* out_row) {
  const int num_feature = predictor->num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor->cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor->feature_pool();
  const EmbeddedObliquePool* pool = predictor->oblique_pool();
  const bool has_embed = (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr);
  const size_t row_nnz = static_cast<size_t>(std::max<int64_t>(0, end - start));
  if (!has_embed && !predictor->is_predict_contrib() && !predictor->is_predict_interactions() &&
      num_feature > Predictor::kSparseFeatureThreshold &&
      row_nnz < static_cast<size_t>(0.01 * num_feature)) {
    map_buf->clear();
    for (int64_t k = start; k < end; ++k) {
      const int idx = indices[k];
      if (idx >= 0 && idx < num_feature) {
        (*map_buf)[idx] = static_cast<double>(data_ptr[k]);
      }
    }
    predictor->PredictMapRow(*map_buf, out_row);
    return;
  }
  if (dense_buf->size() != static_cast<size_t>(num_feature)) {
    dense_buf->assign(static_cast<size_t>(num_feature), 0.0);
  }
  double* buf = dense_buf->data();
  const int scatter_limit = predictor->expected_raw_features();
  for (int64_t k = start; k < end; ++k) {
    const int idx = indices[k];
    if (idx >= 0 && idx < scatter_limit) {
      buf[idx] = static_cast<double>(data_ptr[k]);
    }
  }
  if (has_embed) {
    if (ctr_pool != nullptr) {
      ctr_pool->ComputeCTRRow(buf, buf + ctr_pool->num_raw_features);
    }
    if (fp_pool != nullptr) {
      fp_pool->ComputeFeaturesRow(buf, buf + fp_pool->num_input_features);
    }
    if (pool != nullptr) {
      pool->ComputeProjectionsRow(buf, buf + pool->num_raw_features);
    }
    struct ScopedEmbedClear {
      double* tail;
      int tail_len;
      ~ScopedEmbedClear() {
        if (tail_len > 0) {
          std::memset(tail, 0, sizeof(double) * static_cast<size_t>(tail_len));
        }
      }
    } tail_clearer{buf + scatter_limit, num_feature - scatter_limit};
    ScopedSparseBufClear clearer{buf, scatter_limit, indices, start, end};
    predictor->PredictDenseRow(buf, out_row);
    return;
  }
  ScopedSparseBufClear clearer{buf, num_feature, indices, start, end};
  predictor->PredictDenseRow(buf, out_row);
}

static inline void PredictCSRRowDirect(const Predictor* predictor, const void* indptr, int indptr_type,
                                       const int32_t* indices, const void* data, int data_type,
                                       int64_t row_idx, std::vector<double>* dense_buf,
                                       std::unordered_map<int, double>* map_buf, double* out_row) {
  int64_t start = 0;
  int64_t end = 0;
  ReadCSRRowBounds(indptr, indptr_type, row_idx, &start, &end);
  if (data_type == C_API_DTYPE_FLOAT32) {
    PredictCSRRowTyped(predictor, indices, reinterpret_cast<const float*>(data), start, end,
                       dense_buf, map_buf, out_row);
  } else {
    PredictCSRRowTyped(predictor, indices, reinterpret_cast<const double*>(data), start, end,
                       dense_buf, map_buf, out_row);
  }
}

// O(nnz + nrow) CSC-to-CSR transpose matching CSC_RowIterator::Get semantics bit-for-bit:
//   - columns processed in order 0 .. copy_cols - 1
//   - within each sorted column, negative row index stops the column, duplicate row index keeps first entry
//   - filters by (fabs(val) > kZeroThreshold || isnan(val)), matching FLC_BoosterPredictForCSC
template <typename PtrT, typename DataT, typename OutValT = double>
static void TransposeCSCToCSRTyped(const PtrT* col_ptr, const int32_t* row_indices, const DataT* data,
                                   int32_t nrow, int copy_cols, int n_threads, bool preserve_tiny,
                                   std::vector<int64_t>* csr_indptr,
                                   std::vector<int32_t>* csr_indices,
                                   std::vector<OutValT>* csr_values) {
  csr_indptr->assign(static_cast<size_t>(nrow) + 1, 0);
  if (copy_cols <= 0 || nrow <= 0) {
    csr_indices->clear();
    csr_values->clear();
    return;
  }
  const int64_t est_nnz = static_cast<int64_t>(col_ptr[copy_cols]) - static_cast<int64_t>(col_ptr[0]);
  constexpr size_t kMaxParallelScratchCells = (1u << 20);  // <= 12 MiB total for counts + offsets
  const int max_threads_by_mem = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(n_threads), kMaxParallelScratchCells / static_cast<size_t>(nrow)));
  const int par_threads = std::min<int>(copy_cols, max_threads_by_mem);
  const bool use_parallel = par_threads > 1 && copy_cols >= 64 && nrow >= 128 && est_nnz >= 32768;

  if (use_parallel) {
    // Partition [0, copy_cols) into par_threads contiguous slices balanced by column nnz so
    // per-row output stays in strictly ascending column order (bit-identical to serial).
    std::vector<int> col_bounds(static_cast<size_t>(par_threads) + 1, 0);
    col_bounds[0] = 0;
    col_bounds[static_cast<size_t>(par_threads)] = copy_cols;
    const int64_t base_ptr = static_cast<int64_t>(col_ptr[0]);
    for (int t = 1; t < par_threads; ++t) {
      const PtrT target = static_cast<PtrT>(base_ptr + (est_nnz * t) / par_threads);
      const PtrT* it = std::lower_bound(col_ptr, col_ptr + copy_cols, target);
      int c = static_cast<int>(it - col_ptr);
      if (c < col_bounds[static_cast<size_t>(t) - 1]) {
        c = col_bounds[static_cast<size_t>(t) - 1];
      }
      col_bounds[static_cast<size_t>(t)] = c;
    }

    const size_t nrow_sz = static_cast<size_t>(nrow);
    std::vector<int32_t> local_counts(static_cast<size_t>(par_threads) * nrow_sz, 0);
    // Iterate over slices rather than omp_get_thread_num() so every slice is processed even if
    // the OpenMP runtime supplies a smaller team (e.g. OMP_THREAD_LIMIT, OMP_DYNAMIC, nested team).
    #pragma omp parallel for num_threads(par_threads) schedule(static, 1)
    for (int t = 0; t < par_threads; ++t) {
      const int c0 = col_bounds[static_cast<size_t>(t)];
      const int c1 = col_bounds[static_cast<size_t>(t) + 1];
      int32_t* cnt = local_counts.data() + static_cast<size_t>(t) * nrow_sz;
      for (int j = c0; j < c1; ++j) {
        const int64_t start = static_cast<int64_t>(col_ptr[j]);
        const int64_t end = static_cast<int64_t>(col_ptr[j + 1]);
        int32_t prev_row = -1;
        for (int64_t k = start; k < end; ++k) {
          const int32_t r = row_indices[k];
          if (r < 0) break;
          if (r == prev_row) continue;
          prev_row = r;
          if (r >= nrow) break;
          const double v = static_cast<double>(data[k]);
          if (preserve_tiny || std::fabs(v) > kZeroThreshold || std::isnan(v)) {
            ++cnt[static_cast<size_t>(r)];
          }
        }
      }
    }

    std::vector<int64_t> local_offsets(static_cast<size_t>(par_threads) * nrow_sz, 0);
    int64_t running = 0;
    for (size_t r = 0; r < nrow_sz; ++r) {
      (*csr_indptr)[r] = running;
      int64_t row_off = running;
      for (int t = 0; t < par_threads; ++t) {
        const size_t idx = static_cast<size_t>(t) * nrow_sz + r;
        local_offsets[idx] = row_off;
        row_off += local_counts[idx];
      }
      running = row_off;
    }
    (*csr_indptr)[nrow_sz] = running;

    const size_t total_nnz = static_cast<size_t>(running);
    csr_indices->resize(total_nnz);
    csr_values->resize(total_nnz);
    if (total_nnz == 0) {
      return;
    }
    int32_t* out_idx = csr_indices->data();
    OutValT* out_val = csr_values->data();
    #pragma omp parallel for num_threads(par_threads) schedule(static, 1)
    for (int t = 0; t < par_threads; ++t) {
      const int c0 = col_bounds[static_cast<size_t>(t)];
      const int c1 = col_bounds[static_cast<size_t>(t) + 1];
      int64_t* cur = local_offsets.data() + static_cast<size_t>(t) * nrow_sz;
      for (int j = c0; j < c1; ++j) {
        const int64_t start = static_cast<int64_t>(col_ptr[j]);
        const int64_t end = static_cast<int64_t>(col_ptr[j + 1]);
        int32_t prev_row = -1;
        for (int64_t k = start; k < end; ++k) {
          const int32_t r = row_indices[k];
          if (r < 0) break;
          if (r == prev_row) continue;
          prev_row = r;
          if (r >= nrow) break;
          const double v = static_cast<double>(data[k]);
          if (preserve_tiny || std::fabs(v) > kZeroThreshold || std::isnan(v)) {
            const int64_t pos = cur[static_cast<size_t>(r)]++;
            out_idx[pos] = j;
            out_val[pos] = static_cast<OutValT>(data[k]);
          }
        }
      }
    }
    return;
  }

  int64_t* counts = csr_indptr->data() + 1;
  for (int j = 0; j < copy_cols; ++j) {
    const int64_t start = static_cast<int64_t>(col_ptr[j]);
    const int64_t end = static_cast<int64_t>(col_ptr[j + 1]);
    int32_t prev_row = -1;
    for (int64_t k = start; k < end; ++k) {
      const int32_t r = row_indices[k];
      if (r < 0) break;
      if (r == prev_row) continue;
      prev_row = r;
      if (r >= nrow) break;
      const double v = static_cast<double>(data[k]);
      if (preserve_tiny || std::fabs(v) > kZeroThreshold || std::isnan(v)) {
        ++counts[r];
      }
    }
  }
  for (int32_t r = 0; r < nrow; ++r) {
    (*csr_indptr)[static_cast<size_t>(r) + 1] += (*csr_indptr)[static_cast<size_t>(r)];
  }
  const size_t total_nnz = static_cast<size_t>(csr_indptr->back());
  csr_indices->resize(total_nnz);
  csr_values->resize(total_nnz);
  if (total_nnz == 0) {
    return;
  }
  std::vector<int64_t> cursor(csr_indptr->begin(), csr_indptr->begin() + nrow);
  int32_t* out_idx = csr_indices->data();
  OutValT* out_val = csr_values->data();
  for (int j = 0; j < copy_cols; ++j) {
    const int64_t start = static_cast<int64_t>(col_ptr[j]);
    const int64_t end = static_cast<int64_t>(col_ptr[j + 1]);
    int32_t prev_row = -1;
    for (int64_t k = start; k < end; ++k) {
      const int32_t r = row_indices[k];
      if (r < 0) break;
      if (r == prev_row) continue;
      prev_row = r;
      if (r >= nrow) break;
      const double v = static_cast<double>(data[k]);
      if (preserve_tiny || std::fabs(v) > kZeroThreshold || std::isnan(v)) {
        const int64_t pos = cursor[static_cast<size_t>(r)]++;
        out_idx[pos] = j;
        out_val[pos] = static_cast<OutValT>(data[k]);
      }
    }
  }
}

static void TransposeCSCToCSR(const void* col_ptr, int col_ptr_type, const int32_t* row_indices,
                              const void* data, int data_type, int32_t nrow, int copy_cols,
                              int n_threads, bool preserve_tiny, std::vector<int64_t>* csr_indptr,
                              std::vector<int32_t>* csr_indices,
                              std::vector<double>* csr_values) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int32_t*>(col_ptr), row_indices,
                             reinterpret_cast<const float*>(data), nrow, copy_cols, n_threads, preserve_tiny,
                             csr_indptr, csr_indices, csr_values);
      return;
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int64_t*>(col_ptr), row_indices,
                             reinterpret_cast<const float*>(data), nrow, copy_cols, n_threads, preserve_tiny,
                             csr_indptr, csr_indices, csr_values);
      return;
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int32_t*>(col_ptr), row_indices,
                             reinterpret_cast<const double*>(data), nrow, copy_cols, n_threads, preserve_tiny,
                             csr_indptr, csr_indices, csr_values);
      return;
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int64_t*>(col_ptr), row_indices,
                             reinterpret_cast<const double*>(data), nrow, copy_cols, n_threads, preserve_tiny,
                             csr_indptr, csr_indices, csr_values);
      return;
    }
  }
  Log::Fatal("Unknown data type in CSC matrix");
}

static inline int ResolvePredictThreads(int config_num_threads) {
#ifdef _OPENMP
  int n = (config_num_threads > 0) ? config_num_threads : omp_get_max_threads();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && n > max_cap) {
    n = max_cap;
  }
  return n > 0 ? n : 1;
#else
  (void)config_num_threads;
  return 1;
#endif
}

static inline void PredictDenseSingleRowWithPredictor(
    const Predictor& predictor, int predict_type, const void* data, int data_type, int32_t ncol,
    bool supports_dense_float, bool needs_zero_threshold_sanitize, double* out_result, int64_t* out_len) {
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  if (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr) {
    CheckDensePredictInput(data_type, ncol);
    if (data_type == C_API_DTYPE_FLOAT32 && supports_dense_float) {
      constexpr int kStackF32 = 4096;
      if (num_feature <= kStackF32) {
        float aug_f32[kStackF32];
        FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, reinterpret_cast<const float*>(data), 1, ncol, 1, 0, aug_f32);
        predictor.PredictDenseRowFloat(aug_f32, out_result);
      } else {
        static thread_local std::vector<float> tl_f32_buf;
        if (static_cast<int>(tl_f32_buf.size()) != num_feature) {
          tl_f32_buf.resize(static_cast<size_t>(num_feature));
        }
        FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, reinterpret_cast<const float*>(data), 1, ncol, 1, 0, tl_f32_buf.data());
        predictor.PredictDenseRowFloat(tl_f32_buf.data(), out_result);
      }
      if (out_len != nullptr) {
        *out_len = predictor.num_pred_one_row();
      }
      return;
    }
    const bool need_sanitize =
        (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
        needs_zero_threshold_sanitize;
    constexpr int kStackF64 = 2048;
    if (num_feature <= kStackF64) {
      double aug_f64[kStackF64];
      FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data, data_type, 1, ncol, 1, 0, need_sanitize, num_feature, aug_f64);
      predictor.PredictDenseRow(aug_f64, out_result);
    } else {
      static thread_local std::vector<double> tl_row_buf;
      if (static_cast<int>(tl_row_buf.size()) != num_feature) {
        tl_row_buf.resize(static_cast<size_t>(num_feature));
      }
      FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data, data_type, 1, ncol, 1, 0, need_sanitize, num_feature,
                                 tl_row_buf.data());
      predictor.PredictDenseRow(tl_row_buf.data(), out_result);
    }
    if (out_len != nullptr) {
      *out_len = predictor.num_pred_one_row();
    }
    return;
  }
  // For a single row (nrow == 1), row-major and column-major have identical contiguous layout.
  if (data_type == C_API_DTYPE_FLOAT32 && ncol >= num_feature && supports_dense_float) {
    predictor.PredictDenseRowFloat(reinterpret_cast<const float*>(data), out_result);
    if (out_len != nullptr) {
      *out_len = predictor.num_pred_one_row();
    }
    return;
  }
  static thread_local std::vector<double> tl_row_buf;
  constexpr size_t kMaxRetainedTlsFeatures = 131072;
  struct TlsRetentionGuard {
    std::vector<double>* buf;
    ~TlsRetentionGuard() {
      if (buf->capacity() > kMaxRetainedTlsFeatures) {
        std::vector<double>().swap(*buf);
      }
    }
  } tls_guard{&tl_row_buf};
  const bool need_sanitize =
      (!predictor.is_composite() &&
       predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
      needs_zero_threshold_sanitize;
  const double* row_ptr = PrepareDenseRow(
      data, data_type, 1, ncol, /*is_row_major=*/1, 0, num_feature, &tl_row_buf, need_sanitize);
  predictor.PredictDenseRow(row_ptr, out_result);
  if (out_len != nullptr) {
    *out_len = predictor.num_pred_one_row();
  }
}

static void PredictDenseRowsWithPredictor(
    const Predictor& predictor, int predict_type, const void* data, int data_type,
    int32_t nrow, int32_t ncol, int is_row_major, bool supports_dense_float,
    bool needs_zero_threshold_sanitize, int n_threads, double* out_result, int64_t* out_len) {
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    if (out_len != nullptr) {
      *out_len = 0;
    }
    return;
  }
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  const bool need_sanitize =
      (!predictor.is_composite() &&
       predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
      needs_zero_threshold_sanitize;
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  if (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr) {
    CheckDensePredictInput(data_type, ncol);
    if (data_type == C_API_DTYPE_FLOAT32 && supports_dense_float) {
      const float* base = reinterpret_cast<const float*>(data);
      if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
        std::vector<float> row_buf(static_cast<size_t>(num_feature));
        for (int32_t i = 0; i < nrow; ++i) {
          FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, base, nrow, ncol, is_row_major, i, row_buf.data());
          predictor.PredictDenseRowFloat(row_buf.data(),
                                         out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        }
      } else {
        OMP_INIT_EX();
        #pragma omp parallel num_threads(n_threads)
        {
          std::vector<float> row_buf(static_cast<size_t>(num_feature));
          #pragma omp for schedule(static)
          for (int32_t i = 0; i < nrow; ++i) {
            OMP_LOOP_EX_BEGIN();
            FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, base, nrow, ncol, is_row_major, i, row_buf.data());
            predictor.PredictDenseRowFloat(row_buf.data(),
                                           out_result + static_cast<size_t>(num_pred_in_one_row) * i);
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      }
      if (out_len != nullptr) {
        *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
      }
      return;
    }
    if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
      std::vector<double> row_buf(static_cast<size_t>(num_feature));
      for (int32_t i = 0; i < nrow; ++i) {
        FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data, data_type, nrow, ncol, is_row_major, i, need_sanitize,
                                   num_feature, row_buf.data());
        predictor.PredictDenseRow(row_buf.data(), out_result + static_cast<size_t>(num_pred_in_one_row) * i);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads)
      {
        std::vector<double> row_buf(static_cast<size_t>(num_feature));
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < nrow; ++i) {
          OMP_LOOP_EX_BEGIN();
          FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data, data_type, nrow, ncol, is_row_major, i, need_sanitize,
                                     num_feature, row_buf.data());
          predictor.PredictDenseRow(row_buf.data(), out_result + static_cast<size_t>(num_pred_in_one_row) * i);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    if (out_len != nullptr) {
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    }
    return;
  }
  // For nrow == 1, column-major and row-major have identical contiguous layout (NumPy marks 1xM as F-contiguous).
  const bool direct_f32 = (data_type == C_API_DTYPE_FLOAT32 && (is_row_major || nrow == 1) &&
                           ncol >= num_feature && supports_dense_float);
  if (direct_f32) {
    const float* base = reinterpret_cast<const float*>(data);
    if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
      for (int32_t i = 0; i < nrow; ++i) {
        predictor.PredictDenseRowFloat(
            base + static_cast<size_t>(i) * static_cast<size_t>(ncol),
            out_result + static_cast<size_t>(num_pred_in_one_row) * i);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        predictor.PredictDenseRowFloat(
            base + static_cast<size_t>(i) * static_cast<size_t>(ncol),
            out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    if (out_len != nullptr) {
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    }
    return;
  }
  if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
    std::vector<double> row_buf;
    for (int32_t i = 0; i < nrow; ++i) {
      const double* row_ptr = PrepareDenseRow(
          data, data_type, nrow, ncol, is_row_major, i, num_feature, &row_buf, need_sanitize);
      predictor.PredictDenseRow(row_ptr, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(n_threads)
    {
      std::vector<double> row_buf;
      #pragma omp for schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        const double* row_ptr = PrepareDenseRow(
            data, data_type, nrow, ncol, is_row_major, i, num_feature, &row_buf, need_sanitize);
        predictor.PredictDenseRow(row_ptr, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  if (out_len != nullptr) {
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }
}

static void PredictDenseBatchWithPredictor(
    const Predictor& predictor, const void* data, int data_type, int32_t nrow, int32_t ncol,
    int is_row_major, bool supports_dense_float, bool need_sanitize, int max_threads,
    double* out_result, int64_t* out_len) {
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    if (out_len != nullptr) {
      *out_len = 0;
    }
    return;
  }
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  const bool has_embed = (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr);
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  const int active_threads = ChoosePredictBatchThreads(max_threads, nrow, work);
  const bool direct_f64 = (!has_embed && data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature);

  constexpr int32_t kMaxRowBlock = 64;

  if (has_embed && data_type == C_API_DTYPE_FLOAT32 && supports_dense_float) {
    CheckDensePredictInput(data_type, ncol);
    const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>(num_feature)) * sizeof(float);
    int32_t f32_row_block = std::max<int32_t>(
        1, std::min<int32_t>(kMaxRowBlock, static_cast<int32_t>((512u * 1024u) / row_bytes)));
    if (active_threads > 1 && static_cast<int64_t>(nrow) < static_cast<int64_t>(f32_row_block) * active_threads) {
      f32_row_block = std::max<int32_t>(
          1, static_cast<int32_t>((static_cast<int64_t>(nrow) + active_threads - 1) / active_threads));
    }
    const int64_t f32_num_blocks = (static_cast<int64_t>(nrow) + f32_row_block - 1) / f32_row_block;
    const float* base_all = reinterpret_cast<const float*>(data);
    constexpr size_t kStackF32Tile = 4096;
    auto run_embed_f32_block = [&](int64_t blk, float* stack_tile, std::vector<float>* heap_tile) {
      const int32_t row_start = static_cast<int32_t>(blk * f32_row_block);
      const int32_t block_rows = std::min<int32_t>(f32_row_block, nrow - row_start);
      const size_t needed = static_cast<size_t>(block_rows) * static_cast<size_t>(num_feature);
      float* tile_base = stack_tile;
      if (needed > kStackF32Tile) {
        if (heap_tile->size() < needed) {
          heap_tile->resize(needed);
        }
        tile_base = heap_tile->data();
      }
      const float* row_ptrs[kMaxRowBlock];
      for (int32_t r = 0; r < block_rows; ++r) {
        float* slot = tile_base + static_cast<size_t>(r) * static_cast<size_t>(num_feature);
        FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, base_all, nrow, ncol, is_row_major, row_start + r, slot);
        row_ptrs[r] = slot;
      }
      predictor.PredictDenseBatchFloat(
          row_ptrs, block_rows,
          out_result + static_cast<size_t>(num_pred_in_one_row) * static_cast<size_t>(row_start));
    };
    if (f32_num_blocks <= 1 || active_threads <= 1) {
      float stack_tile[kStackF32Tile];
      std::vector<float> heap_tile;
      for (int64_t blk = 0; blk < f32_num_blocks; ++blk) {
        run_embed_f32_block(blk, stack_tile, &heap_tile);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(active_threads)
      {
        float stack_tile[kStackF32Tile];
        std::vector<float> heap_tile;
        #pragma omp for schedule(static)
        for (int64_t blk = 0; blk < f32_num_blocks; ++blk) {
          OMP_LOOP_EX_BEGIN();
          run_embed_f32_block(blk, stack_tile, &heap_tile);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    if (out_len != nullptr) {
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    }
    return;
  }

  if (!has_embed && data_type == C_API_DTYPE_FLOAT32 && is_row_major && ncol >= num_feature && supports_dense_float) {
    // Native float32: traverse the caller's rows in place (no staging, no sanitization).
    int32_t f32_row_block = kMaxRowBlock;
    if (active_threads > 1 && static_cast<int64_t>(nrow) < static_cast<int64_t>(kMaxRowBlock) * active_threads) {
      f32_row_block = std::max<int32_t>(
          1, static_cast<int32_t>((static_cast<int64_t>(nrow) + active_threads - 1) / active_threads));
    }
    const int64_t f32_num_blocks = (static_cast<int64_t>(nrow) + f32_row_block - 1) / f32_row_block;
    const float* base_all = reinterpret_cast<const float*>(data);
    auto run_block_f32 = [&](int64_t blk) {
      const int32_t row_start = static_cast<int32_t>(blk * f32_row_block);
      const int32_t block_rows = std::min<int32_t>(f32_row_block, nrow - row_start);
      const float* row_ptrs[kMaxRowBlock];
      const float* base = base_all + static_cast<size_t>(row_start) * static_cast<size_t>(ncol);
      for (int32_t r = 0; r < block_rows; ++r) {
        row_ptrs[r] = base + static_cast<size_t>(r) * static_cast<size_t>(ncol);
      }
      predictor.PredictDenseBatchFloat(
          row_ptrs, block_rows,
          out_result + static_cast<size_t>(num_pred_in_one_row) * static_cast<size_t>(row_start));
    };
    if (f32_num_blocks <= 1 || active_threads <= 1) {
      for (int64_t blk = 0; blk < f32_num_blocks; ++blk) {
        run_block_f32(blk);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(active_threads) schedule(static)
      for (int64_t blk = 0; blk < f32_num_blocks; ++blk) {
        OMP_LOOP_EX_BEGIN();
        run_block_f32(blk);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    if (out_len != nullptr) {
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    }
    return;
  }

  const int col_stage_stride = !is_row_major ? PaddedStageRowStride(num_feature) : num_feature;
  int32_t max_block = kMaxRowBlock;
  if (!direct_f64 || need_sanitize) {
    const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>(col_stage_stride)) * sizeof(double);
    max_block = std::max<int32_t>(
        1, std::min<int32_t>(kMaxRowBlock, static_cast<int32_t>((1024u * 1024u) / row_bytes)));
  }
  int32_t row_block = max_block;
  if (active_threads > 1 && static_cast<int64_t>(nrow) < static_cast<int64_t>(max_block) * active_threads) {
    row_block = std::max<int32_t>(
        1, static_cast<int32_t>((static_cast<int64_t>(nrow) + active_threads - 1) / active_threads));
  }
  const int64_t num_blocks = (static_cast<int64_t>(nrow) + row_block - 1) / row_block;

  constexpr size_t kStackStageDoubles = 2048;

  auto run_block = [&](int64_t blk, double* stack_stage, std::vector<double>* stage_buf) {
    const int32_t row_start = static_cast<int32_t>(blk * row_block);
    const int32_t block_rows = std::min<int32_t>(row_block, nrow - row_start);
    const double* row_ptrs[kMaxRowBlock];
    if (has_embed) {
      const int raw_limit = predictor.expected_raw_features();
      const size_t needed = static_cast<size_t>(block_rows) * static_cast<size_t>(col_stage_stride);
      double* dst = stack_stage;
      if (needed > kStackStageDoubles) {
        if (stage_buf->size() < needed) {
          stage_buf->resize(needed);
        }
        dst = stage_buf->data();
      }
      if (!is_row_major) {
        StageColMajorDenseBlock(data, data_type, nrow, ncol, row_start, block_rows, raw_limit,
                                col_stage_stride, /*need_sanitize=*/false, dst);
        for (int32_t r = 0; r < block_rows; ++r) {
          double* slot = dst + static_cast<size_t>(r) * static_cast<size_t>(col_stage_stride);
          if (ctr_pool != nullptr) {
            ctr_pool->ComputeCTRRow(slot, slot + ctr_pool->num_raw_features);
          }
          if (fp_pool != nullptr) {
            fp_pool->ComputeFeaturesRow(slot, slot + fp_pool->num_input_features);
          }
          if (pool != nullptr) {
            pool->ComputeProjectionsRow(slot, slot + pool->num_raw_features);
          }
          if (need_sanitize) {
            SanitizeDoubleRow(slot, num_feature);
          }
          row_ptrs[r] = slot;
        }
      } else {
        for (int32_t r = 0; r < block_rows; ++r) {
          double* slot = dst + static_cast<size_t>(r) * static_cast<size_t>(col_stage_stride);
          FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data, data_type, nrow, ncol, /*is_row_major=*/1,
                                     row_start + r, need_sanitize, num_feature, slot);
          row_ptrs[r] = slot;
        }
      }
    } else if (direct_f64 && !need_sanitize) {
      const double* base = reinterpret_cast<const double*>(data) +
                           static_cast<size_t>(row_start) * static_cast<size_t>(ncol);
      for (int32_t r = 0; r < block_rows; ++r) {
        row_ptrs[r] = base + static_cast<size_t>(r) * static_cast<size_t>(ncol);
      }
    } else if (!is_row_major) {
      const size_t needed = static_cast<size_t>(block_rows) * static_cast<size_t>(col_stage_stride);
      if (stage_buf->size() < needed) {
        stage_buf->assign(needed, 0.0);
      }
      double* dst = stage_buf->data();
      StageColMajorDenseBlock(data, data_type, nrow, ncol, row_start, block_rows, num_feature,
                              col_stage_stride, need_sanitize, dst);
      for (int32_t r = 0; r < block_rows; ++r) {
        row_ptrs[r] = dst + static_cast<size_t>(r) * static_cast<size_t>(col_stage_stride);
      }
    } else {
      const size_t needed = static_cast<size_t>(block_rows) * static_cast<size_t>(num_feature);
      double* stage_base = nullptr;
      auto ensure_stage = [&]() -> double* {
        if (stage_base == nullptr) {
          if (needed <= kStackStageDoubles) {
            stage_base = stack_stage;
          } else {
            if (stage_buf->size() < needed) {
              stage_buf->resize(needed);
            }
            stage_base = stage_buf->data();
          }
        }
        return stage_base;
      };
      if (!direct_f64) {
        ensure_stage();
      }
      for (int32_t r = 0; r < block_rows; ++r) {
        if (!direct_f64) {
          double* slot = stage_base + static_cast<size_t>(r) * static_cast<size_t>(num_feature);
          row_ptrs[r] = PrepareDenseBatchRow(data, data_type, nrow, ncol, is_row_major,
                                             row_start + r, num_feature, slot, need_sanitize);
        } else {
          const double* row_ptr = reinterpret_cast<const double*>(data) +
                                  static_cast<size_t>(row_start + r) * static_cast<size_t>(ncol);
          bool clean = true;
          if (need_sanitize) {
            for (int j = 0; j < num_feature; ++j) {
              const double v = row_ptr[j];
              if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
                clean = false;
                break;
              }
            }
          }
          if (clean) {
            row_ptrs[r] = row_ptr;
          } else {
            double* slot = ensure_stage() + static_cast<size_t>(r) * static_cast<size_t>(num_feature);
            CopyDenseFloatRow(reinterpret_cast<const double*>(data), nrow, ncol, /*is_row_major=*/1,
                              row_start + r, num_feature, slot, /*need_sanitize=*/true);
            row_ptrs[r] = slot;
          }
        }
      }
    }
    predictor.PredictDenseBatch(
        row_ptrs, block_rows,
        out_result + static_cast<size_t>(num_pred_in_one_row) * static_cast<size_t>(row_start));
  };

  if (num_blocks <= 1 || active_threads <= 1) {
    double stack_stage[kStackStageDoubles];
    std::vector<double> stage_buf;
    for (int64_t blk = 0; blk < num_blocks; ++blk) {
      run_block(blk, stack_stage, &stage_buf);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(active_threads)
    {
      double stack_stage[kStackStageDoubles];
      std::vector<double> stage_buf;
      #pragma omp for schedule(static)
      for (int64_t blk = 0; blk < num_blocks; ++blk) {
        OMP_LOOP_EX_BEGIN();
        run_block(blk, stack_stage, &stage_buf);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  if (out_len != nullptr) {
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }
}

static inline void PredictDenseMatWithPredictor(
    const Predictor& predictor, int predict_type, const void* data, int data_type,
    int32_t nrow, int32_t ncol, int is_row_major, bool supports_dense_float,
    bool needs_zero_threshold_sanitize, int n_threads, double* out_result, int64_t* out_len) {
  if (nrow <= 0) {
    if (out_len != nullptr) {
      *out_len = 0;
    }
    return;
  }
  if (nrow == 1) {
    PredictDenseSingleRowWithPredictor(
        predictor, predict_type, data, data_type, ncol,
        supports_dense_float, needs_zero_threshold_sanitize, out_result, out_len);
    return;
  }
  const int num_feature = predictor.num_feature();
  const bool has_embed = predictor.has_embedded_transform();
  const bool direct_f64 = (!has_embed && data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature);
  const bool use_batch =
      (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE ||
       predict_type == C_API_PREDICT_LEAF_INDEX) &&
      nrow >= 4 &&
      (num_feature <= 100000 || direct_f64 ||
       (!has_embed && data_type == C_API_DTYPE_FLOAT32 && is_row_major && ncol >= num_feature && supports_dense_float));
  if (use_batch) {
    PredictDenseBatchWithPredictor(
        predictor, data, data_type, nrow, ncol, is_row_major, supports_dense_float,
        needs_zero_threshold_sanitize, n_threads, out_result, out_len);
  } else {
    PredictDenseRowsWithPredictor(
        predictor, predict_type, data, data_type, nrow, ncol, is_row_major, supports_dense_float,
        needs_zero_threshold_sanitize, n_threads, out_result, out_len);
  }
}


template <typename PtrT>
static inline void ValidateCSRIndptrTyped(const PtrT* ptr, int32_t nrow, int64_t nelem) {
  int64_t prev = static_cast<int64_t>(ptr[0]);
  if (prev < 0 || prev > nelem) {
    Log::Fatal("FLC_BoosterPredictForCSRFast: indptr[0] (%" PRId64 ") is out of range [0, %" PRId64 "].",
               prev, nelem);
  }
  for (int32_t i = 0; i < nrow; ++i) {
    const int64_t cur = static_cast<int64_t>(ptr[i + 1]);
    if (cur < prev || cur > nelem) {
      Log::Fatal("FLC_BoosterPredictForCSRFast: invalid indptr[%d]=%" PRId64
                 " (prev=%" PRId64 ", nelem=%" PRId64 ").",
                 i + 1, cur, prev, nelem);
    }
    prev = cur;
  }
}

static inline void ValidateCSRIndptr(const void* indptr, int indptr_type, int32_t nrow, int64_t nelem) {
  if (nrow <= 0) {
    return;
  }
  if (indptr == nullptr) {
    Log::Fatal("indptr cannot be null when nrow (%d) > 0", nrow);
  }
  if (indptr_type == C_API_DTYPE_INT32) {
    ValidateCSRIndptrTyped(reinterpret_cast<const int32_t*>(indptr), nrow, nelem);
  } else {
    ValidateCSRIndptrTyped(reinterpret_cast<const int64_t*>(indptr), nrow, nelem);
  }
}

static void PredictCSRWithPredictor(
    const Predictor& predictor, int32_t nrow, const void* indptr, int indptr_type,
    const int32_t* indices, const void* data, int data_type,
    int max_threads, double* out_result, int64_t* out_len) {
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    if (out_len != nullptr) {
      *out_len = 0;
    }
    return;
  }
  if (indptr == nullptr) {
    Log::Fatal("indptr cannot be null when nrow (%d) > 0", nrow);
  }
  if (num_pred_in_one_row > 0 && out_result == nullptr) {
    Log::Fatal("out_result cannot be null when nrow (%d) > 0", nrow);
  }
  if (indices == nullptr || data == nullptr) {
    for (int32_t i = 0; i < nrow; ++i) {
      int64_t start = 0;
      int64_t end = 0;
      ReadCSRRowBounds(indptr, indptr_type, i, &start, &end);
      if (end > start) {
        Log::Fatal("indices and data cannot be null for non-empty CSR row %d", i);
      }
    }
  }
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  const int active_threads = ChoosePredictBatchThreads(max_threads, nrow, work);
  if (active_threads <= 1) {
    static thread_local std::vector<double> tl_csr_buf;
    static thread_local std::unordered_map<int, double> tl_csr_map;
    constexpr size_t kMaxRetainedTlsFeatures = 131072;
    struct TlsRetentionGuard {
      std::vector<double>* buf;
      std::unordered_map<int, double>* map;
      ~TlsRetentionGuard() {
        if (buf->capacity() > kMaxRetainedTlsFeatures) {
          std::vector<double>().swap(*buf);
        }
        if (map->bucket_count() > kMaxRetainedTlsFeatures) {
          std::unordered_map<int, double>().swap(*map);
        }
      }
    } tls_guard{&tl_csr_buf, &tl_csr_map};
    for (int32_t i = 0; i < nrow; ++i) {
      PredictCSRRowDirect(&predictor, indptr, indptr_type, indices, data, data_type, i,
                          &tl_csr_buf, &tl_csr_map,
                          out_result + static_cast<size_t>(num_pred_in_one_row) * i);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(active_threads)
    {
      std::vector<double> dense_buf;
      std::unordered_map<int, double> map_buf;
      #pragma omp for schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        PredictCSRRowDirect(&predictor, indptr, indptr_type, indices, data, data_type, i,
                            &dense_buf, &map_buf,
                            out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  if (out_len != nullptr) {
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }
}

static void PredictColumnArraysWithPredictor(
    const Predictor& predictor, int predict_type, int32_t nrow,
    const ColumnArrayDesc* cols, int ncol, bool pred_early_stop,
    bool need_sanitize, int max_threads,
    double* out_result, int64_t* out_len) {
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    if (out_len != nullptr) {
      *out_len = 0;
    }
    return;
  }
  if (num_pred_in_one_row > 0 && out_result == nullptr) {
    Log::Fatal("out_result cannot be null when nrow (%d) > 0", nrow);
  }
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  const bool has_embed = (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr);
  const int copy_cols = has_embed ? predictor.expected_raw_features() : std::min<int>(ncol, num_feature);

  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  const int active_threads = ChoosePredictBatchThreads(max_threads, nrow, work);

  // Preserve Predictor's sparse-map memory bound when shape checks are disabled and a very wide
  // (>100K-feature) model receives a narrow table (<1% of features).
  if (!has_embed && num_feature > 100000 && static_cast<size_t>(ncol) < static_cast<size_t>(0.01 * num_feature) &&
      predict_type != C_API_PREDICT_CONTRIB && predict_type != C_API_PREDICT_INTERACTIONS) {
    auto pred_fun = predictor.GetPredictFunction();
    if (nrow <= 1 || active_threads <= 1) {
      std::vector<std::pair<int, double>> one_row;
      one_row.reserve(static_cast<size_t>(copy_cols));
      for (int32_t r = 0; r < nrow; ++r) {
        one_row.clear();
        for (int j = 0; j < copy_cols; ++j) {
          one_row.emplace_back(j, ReadColumnCell(cols[j], r, need_sanitize));
        }
        pred_fun(one_row, out_result + static_cast<size_t>(r) * static_cast<size_t>(num_pred_in_one_row));
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(active_threads)
      {
        std::vector<std::pair<int, double>> one_row;
        #pragma omp for schedule(static)
        for (int32_t r = 0; r < nrow; ++r) {
          OMP_LOOP_EX_BEGIN();
          one_row.clear();
          one_row.reserve(static_cast<size_t>(copy_cols));
          for (int j = 0; j < copy_cols; ++j) {
            one_row.emplace_back(j, ReadColumnCell(cols[j], r, need_sanitize));
          }
          pred_fun(one_row, out_result + static_cast<size_t>(r) * static_cast<size_t>(num_pred_in_one_row));
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    if (out_len != nullptr) {
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    }
    return;
  }

  static constexpr int32_t kMaxColTileRows = 64;
  const int tile_stride = PaddedStageRowStride(num_feature);
  const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>(tile_stride)) * sizeof(double);
  int32_t tile_rows = std::max<int32_t>(
      1, std::min<int32_t>(kMaxColTileRows, static_cast<int32_t>((256u * 1024u) / row_bytes)));
  if (nrow < tile_rows) {
    tile_rows = nrow;
  }
  if (active_threads > 1 && static_cast<int64_t>(nrow) < static_cast<int64_t>(tile_rows) * active_threads) {
    tile_rows = std::max<int32_t>(
        1, static_cast<int32_t>((static_cast<int64_t>(nrow) + active_threads - 1) / active_threads));
  }
  const int64_t num_tiles = (static_cast<int64_t>(nrow) + tile_rows - 1) / tile_rows;
  const size_t tile_buf_elems = static_cast<size_t>(tile_rows) * static_cast<size_t>(tile_stride);
  const bool use_dense_batch =
      predict_type == C_API_PREDICT_LEAF_INDEX ||
      ((predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE) &&
       !pred_early_stop);

  constexpr size_t kStackStageDoubles = 2048;
  const bool use_stack_stage = (tile_buf_elems <= kStackStageDoubles);

  auto run_tile = [&](int64_t ti, double* stack_buf, std::vector<double>* heap_buf) {
    double* buf = nullptr;
    if (use_stack_stage) {
      buf = stack_buf;
    } else {
      if (heap_buf->empty()) {
        heap_buf->assign(tile_buf_elems, 0.0);
      }
      buf = heap_buf->data();
    }
    const int32_t row_start = static_cast<int32_t>(ti * tile_rows);
    const int32_t count = std::min<int32_t>(tile_rows, nrow - row_start);
    const bool fill_sanitize = (!has_embed) && need_sanitize;
    for (int j = 0; j < copy_cols; ++j) {
      FillColumnTile(cols[j], row_start, count, tile_stride, j, fill_sanitize, buf);
    }
    if (has_embed) {
      for (int32_t r = 0; r < count; ++r) {
        double* row_ptr = buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride);
        if (ctr_pool != nullptr) {
          ctr_pool->ComputeCTRRow(row_ptr, row_ptr + ctr_pool->num_raw_features);
        }
        if (fp_pool != nullptr) {
          fp_pool->ComputeFeaturesRow(row_ptr, row_ptr + fp_pool->num_input_features);
        }
        if (pool != nullptr) {
          pool->ComputeProjectionsRow(row_ptr, row_ptr + pool->num_raw_features);
        }
        if (need_sanitize) {
          SanitizeDoubleRow(row_ptr, num_feature);
        }
      }
    }
    if (use_dense_batch && count >= 4) {
      const double* row_ptrs[kMaxColTileRows];
      for (int32_t r = 0; r < count; ++r) {
        row_ptrs[r] = buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride);
      }
      predictor.PredictDenseBatch(
          row_ptrs, count,
          out_result + static_cast<size_t>(row_start) * static_cast<size_t>(num_pred_in_one_row));
    } else {
      for (int32_t r = 0; r < count; ++r) {
        predictor.PredictDenseRow(
            buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride),
            out_result + static_cast<size_t>(row_start + r) * static_cast<size_t>(num_pred_in_one_row));
      }
    }
  };

  if (num_tiles <= 1 || active_threads <= 1) {
    double stack_buf[kStackStageDoubles];
    if (use_stack_stage && copy_cols < num_feature) {
      std::memset(stack_buf, 0, tile_buf_elems * sizeof(double));
    }
    std::vector<double> heap_buf;
    for (int64_t ti = 0; ti < num_tiles; ++ti) {
      run_tile(ti, stack_buf, &heap_buf);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(active_threads)
    {
      double stack_buf[kStackStageDoubles];
      if (use_stack_stage && copy_cols < num_feature) {
        std::memset(stack_buf, 0, tile_buf_elems * sizeof(double));
      }
      std::vector<double> heap_buf;
      #pragma omp for schedule(static)
      for (int64_t ti = 0; ti < num_tiles; ++ti) {
        OMP_LOOP_EX_BEGIN();
        run_tile(ti, stack_buf, &heap_buf);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  if (out_len != nullptr) {
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }
}

// Cached predictor wrapper storing resolved iteration range, generation, and dense fast-path flags
class SingleRowPredictorInner {
 public:
  int64_t num_pred_in_one_row;

  SingleRowPredictorInner(int predict_type, Boosting* boosting, const Config& config, int start_iter, int num_iter,
                          uint64_t model_generation = 0, int data_type = C_API_DTYPE_FLOAT64,
                          int32_t num_cols = -1, int is_row_major = 1, bool probe_dense_float = true) {
    CheckPredictType(predict_type);
    bool is_predict_leaf = false;
    bool is_raw_score = false;
    bool predict_contrib = false;
    bool predict_interactions = false;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      is_predict_leaf = true;
    } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
      is_raw_score = true;
    } else if (predict_type == C_API_PREDICT_CONTRIB) {
      predict_contrib = true;
    } else if (predict_type == C_API_PREDICT_INTERACTIONS) {
      predict_interactions = true;
    }
    early_stop_ = config.pred_early_stop;
    early_stop_freq_ = config.pred_early_stop_freq;
    early_stop_margin_ = config.pred_early_stop_margin;
    start_iter_ = start_iter;
    iter_ = num_iter;
    predictor_.reset(new Predictor(boosting, start_iter, iter_, is_raw_score, is_predict_leaf, predict_contrib,
                                   early_stop_, early_stop_freq_, early_stop_margin_, predict_interactions));
    num_pred_in_one_row = predictor_->num_pred_one_row();
    num_total_model_ = boosting->NumberOfTotalModel();
    model_generation_ = model_generation;
    // Only probe SupportsDenseFloat for dense float32 inputs so float64/CSR/columnar callers do not lazily build the f32 flat forest.
    supports_dense_float_ = probe_dense_float && (data_type == C_API_DTYPE_FLOAT32) && predictor_->SupportsDenseFloat();
    const bool always_direct_f32 =
        supports_dense_float_ && boosting->GetCatCTRPool() == nullptr && boosting->GetFeaturePool() == nullptr &&
        boosting->GetObliquePool() == nullptr &&
        is_row_major != 0 && num_cols >= predictor_->num_feature();
    needs_zero_threshold_sanitize_ = !always_direct_f32 && predictor_->needs_zero_threshold_sanitize();
  }

  ~SingleRowPredictorInner() {}

  bool IsPredictorEqual(const Config& config, int start_iter, int iter, Boosting* boosting) const {
    return early_stop_ == config.pred_early_stop &&
      early_stop_freq_ == config.pred_early_stop_freq &&
      early_stop_margin_ == config.pred_early_stop_margin &&
      start_iter_ == start_iter &&
      iter_ == iter &&
      num_total_model_ == boosting->NumberOfTotalModel();
  }

  inline const PredictFunction& GetPredictFunction() const {
    return predictor_->GetPredictFunction();
  }

  const Predictor* predictor() const { return predictor_.get(); }
  uint64_t model_generation() const { return model_generation_; }
  bool supports_dense_float() const { return supports_dense_float_; }
  bool needs_zero_threshold_sanitize() const { return needs_zero_threshold_sanitize_; }

 private:
  std::unique_ptr<Predictor> predictor_;
  bool early_stop_;
  int early_stop_freq_;
  double early_stop_margin_;
  int start_iter_;
  int iter_;
  int num_total_model_;
  uint64_t model_generation_;
  bool supports_dense_float_;
  bool needs_zero_threshold_sanitize_;
};

/*!
 * \brief Object to store resources meant for Fast Predict methods (single-row and batch).
 *
 * For legacy reasons this is called `FastConfig` in the public C API.
 *
 * Meant to be used by the *Fast* predict methods only.
 * It stores the configuration and prediction resources for reuse across predictions.
 */
struct SingleRowPredictor {
 public:
  SingleRowPredictor(yamc::alternate::shared_mutex* booster_mutex,
                     const std::atomic<uint64_t>* model_generation,
                     const char* parameters,
                     const int data_type,
                     const int32_t num_cols,
                     const int is_row_major,
                     int predict_type,
                     const std::unique_ptr<Boosting>* boosting_slot,
                     int start_iter,
                     int num_iter,
                     FastConfigKind kind = FastConfigKind::kDense)
      : config(Config::ForPrediction(parameters)),
        data_type(data_type),
        num_cols(num_cols),
        is_row_major(is_row_major != 0 ? 1 : 0),
        single_row_predictor_inner(new SingleRowPredictorInner(
            predict_type, boosting_slot->get(), config, start_iter, num_iter,
            model_generation->load(std::memory_order_acquire), data_type, num_cols,
            is_row_major != 0 ? 1 : 0, kind == FastConfigKind::kDense)),
        booster_mutex(booster_mutex),
        model_generation_(model_generation),
        boosting_slot_(boosting_slot),
        predict_type_(predict_type),
        start_iter_(start_iter),
        num_iter_(num_iter),
        kind_(kind) {
    CheckPredictInputCols(boosting_slot->get(), num_cols, config.predict_disable_shape_check);
  }

  int64_t num_pred_in_one_row() const {
    return single_row_predictor_inner->num_pred_in_one_row;
  }

  void RefreshInnerLocked(uint64_t current_generation) const {
    // The predictor resolved its iterations and compiled flat-forest metadata when this FastConfig was made.
    // If the booster has since mutated (training, rollback, merge, refit, leaf edit, parameter reset, shuffle),
    // rebuild the inner predictor: a rollback would otherwise leave it reading freed trees.
    // The output size the caller sized its buffer for must not change, though.
    Boosting* boosting = boosting_slot_->get();
    if (single_row_predictor_inner->model_generation() != current_generation ||
        !single_row_predictor_inner->IsPredictorEqual(config, start_iter_, num_iter_, boosting)) {
      CheckPredictInputCols(boosting, num_cols, config.predict_disable_shape_check);
      std::unique_ptr<SingleRowPredictorInner> fresh(
          new SingleRowPredictorInner(predict_type_, boosting, config, start_iter_, num_iter_,
                                      current_generation, data_type, num_cols, is_row_major,
                                      kind_ == FastConfigKind::kDense));
      if (fresh->num_pred_in_one_row != single_row_predictor_inner->num_pred_in_one_row) {
        Log::Fatal("The booster changed since this FastConfig was created, so a prediction now has %" PRId64
                   " outputs instead of %" PRId64 ". Create a new FastConfig.",
                   fresh->num_pred_in_one_row, single_row_predictor_inner->num_pred_in_one_row);
      }
      single_row_predictor_inner = std::move(fresh);
    }
  }

  void Predict(std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
               double* out_result, int64_t* out_len) const {
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(model_generation_->load(std::memory_order_acquire));

    auto one_row = get_row_fun(0);
    single_row_predictor_inner->GetPredictFunction()(one_row, out_result);

    if (out_len != nullptr) {
      *out_len = single_row_predictor_inner->num_pred_in_one_row;
    }
  }

  void PredictDense(const void* data, double* out_result, int64_t* out_len) const {
    PredictDenseMat(data, 1, out_result, out_len);
  }

  void PredictDenseMat(const void* data, int32_t nrow, double* out_result, int64_t* out_len) const {
    if (kind_ != FastConfigKind::kDense) {
      Log::Fatal("FastConfig handle was not initialized for dense matrix prediction.");
    }
    if (nrow < 0) {
      Log::Fatal("Number of rows (%d) must be non-negative in dense matrix prediction", nrow);
    }
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    const uint64_t current_gen = model_generation_->load(std::memory_order_acquire);
    {
      yamc::shared_lock<yamc::alternate::shared_mutex> fc_shared_lock(&single_row_predictor_mutex);
      const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
      if (inner->model_generation() == current_gen) {
        PredictDenseMatWithPredictor(
            *inner->predictor(), predict_type_, data, data_type, nrow, num_cols, is_row_major,
            inner->supports_dense_float(), inner->needs_zero_threshold_sanitize(),
            ResolvePredictThreads(config.num_threads), out_result, out_len);
        return;
      }
    }
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(current_gen);
    const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
    PredictDenseMatWithPredictor(
        *inner->predictor(), predict_type_, data, data_type, nrow, num_cols, is_row_major,
        inner->supports_dense_float(), inner->needs_zero_threshold_sanitize(),
        ResolvePredictThreads(config.num_threads), out_result, out_len);
  }

  void PredictCSR(const void* indptr, int indptr_type, const int32_t* indices, const void* data,
                  double* out_result, int64_t* out_len) const {
    if (kind_ != FastConfigKind::kCSR) {
      Log::Fatal("FastConfig handle was not initialized for CSR matrix prediction.");
    }
    CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(model_generation_->load(std::memory_order_acquire));

    PredictCSRRowDirect(single_row_predictor_inner->predictor(), indptr, indptr_type, indices,
                        data, data_type, 0, &csr_dense_buf_, &csr_map_buf_, out_result);
    if (out_len != nullptr) {
      *out_len = single_row_predictor_inner->num_pred_in_one_row;
    }
  }

  void PredictCSRMat(const void* indptr, int indptr_type, const int32_t* indices, const void* data,
                     int32_t nrow, int64_t nelem, double* out_result, int64_t* out_len) const {
    if (kind_ != FastConfigKind::kCSR) {
      Log::Fatal("FastConfig handle was not initialized for CSR matrix prediction.");
    }
    if (nelem < 0) {
      Log::Fatal("FLC_BoosterPredictForCSRFast: nelem (%" PRId64 ") must be non-negative.", nelem);
    }
    CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
    if (nrow > 0 && nelem > 0 && (indices == nullptr || data == nullptr)) {
      Log::Fatal("FLC_BoosterPredictForCSRFast: indices and data cannot be null when nelem > 0.");
    }
    ValidateCSRIndptr(indptr, indptr_type, nrow, nelem);
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    const uint64_t current_gen = model_generation_->load(std::memory_order_acquire);
    {
      yamc::shared_lock<yamc::alternate::shared_mutex> fc_shared_lock(&single_row_predictor_mutex);
      const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
      if (inner->model_generation() == current_gen) {
        PredictCSRWithPredictor(
            *inner->predictor(), nrow, indptr, indptr_type, indices, data, data_type,
            ResolvePredictThreads(config.num_threads), out_result, out_len);
        return;
      }
    }
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(current_gen);
    const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
    PredictCSRWithPredictor(
        *inner->predictor(), nrow, indptr, indptr_type, indices, data, data_type,
        ResolvePredictThreads(config.num_threads), out_result, out_len);
  }

  void PredictColumnArrays(int32_t nrow, const void* const* col_data,
                           const uint8_t* const* col_na_mask, const int* col_dtypes,
                           const int64_t* col_strides, const int* col_flags,
                           double* out_result, int64_t* out_len) const {
    if (kind_ != FastConfigKind::kColumnArrays) {
      Log::Fatal("FastConfig handle was not initialized for column array prediction.");
    }
    constexpr int32_t kStackCols = 64;
    ColumnArrayDesc stack_cols[kStackCols];
    std::vector<ColumnArrayDesc> heap_cols;
    ColumnArrayDesc* cols_ptr = stack_cols;
    if (num_cols > kStackCols) {
      heap_cols.resize(static_cast<size_t>(num_cols));
      cols_ptr = heap_cols.data();
    }
    ValidateAndBuildColumnDescsInto(
        nrow, num_cols, col_data, col_na_mask, col_dtypes, col_strides, col_flags,
        "FLC_BoosterPredictForColumnArraysFast", cols_ptr);
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    const uint64_t current_gen = model_generation_->load(std::memory_order_acquire);
    {
      yamc::shared_lock<yamc::alternate::shared_mutex> fc_shared_lock(&single_row_predictor_mutex);
      const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
      if (inner->model_generation() == current_gen) {
        PredictColumnArraysWithPredictor(
            *inner->predictor(), predict_type_, nrow, cols_ptr, num_cols,
            config.pred_early_stop, inner->needs_zero_threshold_sanitize(),
            ResolvePredictThreads(config.num_threads), out_result, out_len);
        return;
      }
    }
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(current_gen);
    const SingleRowPredictorInner* inner = single_row_predictor_inner.get();
    PredictColumnArraysWithPredictor(
        *inner->predictor(), predict_type_, nrow, cols_ptr, num_cols,
        config.pred_early_stop, inner->needs_zero_threshold_sanitize(),
        ResolvePredictThreads(config.num_threads), out_result, out_len);
  }

 public:
  Config config;
  const int data_type;
  const int32_t num_cols;
  const int is_row_major;

 private:
  // replaced (under single_row_predictor_mutex) when the booster mutates, see PredictDenseMat
  mutable std::unique_ptr<SingleRowPredictorInner> single_row_predictor_inner;
  // reusable scratch buffers for direct CSR fast single-row prediction (protected by single_row_predictor_mutex)
  mutable std::vector<double> csr_dense_buf_;
  mutable std::unordered_map<int, double> csr_map_buf_;

  // Prevent the booster from being modified while we have a predictor relying on it during prediction
  yamc::alternate::shared_mutex* booster_mutex;
  const std::atomic<uint64_t>* model_generation_;

  const std::unique_ptr<Boosting>* boosting_slot_;
  const int predict_type_;
  const int start_iter_;
  const int num_iter_;
  const FastConfigKind kind_;

  // Protects inner predictor refresh on booster mutation and CSR scratch buffers;
  // concurrent dense predictions take a shared lock and execute in parallel.
  mutable yamc::alternate::shared_mutex single_row_predictor_mutex;
};

void SingleRowPredictorInnerDeleter::operator()(SingleRowPredictorInner* ptr) const {
  delete ptr;
}

#ifdef USE_CUDA
CUDAPredictor* CreateCUDAPredictor() {
  return new CUDAPredictor();
}

void CUDAPredictorDeleter::operator()(CUDAPredictor* ptr) const {
  delete ptr;
}
#endif  // USE_CUDA

#ifdef USE_METAL
void MetalPredictorDeleter::operator()(MetalPredictor* ptr) const {
  delete ptr;
}

void MetalVectorPredictorDeleter::operator()(MetalVectorPredictor* ptr) const {
  delete ptr;
}

void MetalDeviceCatCTRPoolDeleter::operator()(MetalDeviceCatCTRPool* ptr) const {
  delete ptr;
}

void MetalDeviceFeaturePoolDeleter::operator()(MetalDeviceFeaturePool* ptr) const {
  delete ptr;
}
#endif  // USE_METAL

Booster::~Booster() {
}

void Booster::SetSingleRowPredictorInner(int start_iteration, int num_iteration, int predict_type, const Config& config) {
    UNIQUE_LOCK(mutex_)
    if (single_row_predictor_[predict_type].get() == nullptr ||
        !single_row_predictor_[predict_type]->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
      single_row_predictor_[predict_type].reset(new SingleRowPredictorInner(predict_type, boosting_.get(),
                                                                       config, start_iteration, num_iteration));
    }
}

std::unique_ptr<SingleRowPredictor> Booster::InitSingleRowPredictor(int predict_type, int start_iteration, int num_iteration,
                                                           int data_type, int32_t num_cols, const char* parameters,
                                                           int is_row_major, FastConfigKind kind) {
  SHARED_LOCK(mutex_)

  return std::unique_ptr<SingleRowPredictor>(new SingleRowPredictor(
      &mutex_, &model_generation_, parameters, data_type, num_cols, is_row_major,
      predict_type, &boosting_, start_iteration, num_iteration, kind));
}

void Booster::PredictSingleRow(int predict_type, int ncol,
             std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
             const Config& config,
             double* out_result, int64_t* out_len) const {
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  UNIQUE_LOCK(mutex_)
  const auto& single_row_predictor = single_row_predictor_[predict_type];
  auto one_row = get_row_fun(0);
  auto pred_wrt_ptr = out_result;
  single_row_predictor->GetPredictFunction()(one_row, pred_wrt_ptr);

  *out_len = single_row_predictor->num_pred_in_one_row;
}

void Booster::PredictSingleRowDense(int start_iteration, int num_iteration, int predict_type,
                           const void* data, int data_type, int32_t ncol, int is_row_major,
                           const Config& config, double* out_result, int64_t* out_len) const {
  (void)is_row_major;
  CheckDensePredictInput(data_type, ncol);
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  const bool supports_f32 = (data_type == C_API_DTYPE_FLOAT32) && predictor.SupportsDenseFloat();
  const bool always_direct_f32 = supports_f32 && !predictor.has_embedded_transform() && ncol >= predictor.num_feature();
  const bool need_zero_sanitize = !always_direct_f32 && predictor.needs_zero_threshold_sanitize();
  PredictDenseSingleRowWithPredictor(
      predictor, predict_type, data, data_type, ncol, supports_f32, need_zero_sanitize, out_result, out_len);
}

void Booster::PredictDenseMatUnlocked(int start_iteration, int num_iteration, int predict_type,
                             const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                             const Config& config, double* out_result, int64_t* out_len,
                             int num_threads) const {
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const bool supports_f32 = (data_type == C_API_DTYPE_FLOAT32) && predictor.SupportsDenseFloat();
  const bool always_direct_f32 =
      supports_f32 && !predictor.has_embedded_transform() && (is_row_major || nrow == 1) && ncol >= predictor.num_feature();
  const bool need_zero_sanitize = !always_direct_f32 && predictor.needs_zero_threshold_sanitize();
  PredictDenseMatWithPredictor(
      predictor, predict_type, data, data_type, nrow, ncol, is_row_major,
      supports_f32, need_zero_sanitize, num_threads > 0 ? num_threads : OMP_NUM_THREADS(), out_result, out_len);
}

int64_t Booster::PredictWorkUnlocked(int start_iteration, int num_iteration, int32_t nrow) const {
  const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
  const int64_t num_trees = static_cast<int64_t>(range.num_iteration) * boosting_->NumModelPerIteration();
  return static_cast<int64_t>(nrow) * std::max<int64_t>(1, num_trees);
}

void Booster::PredictDenseMat(int start_iteration, int num_iteration, int predict_type,
                     const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                     const Config& config, double* out_result, int64_t* out_len) const {
  CheckDensePredictInput(data_type, ncol);
  SHARED_LOCK(mutex_);
  PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                          nrow, ncol, is_row_major, config, out_result, out_len);
}

RefitLeaves Booster::PredictRefitLeaves(const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                                        const Config& config, const Config& refit_config) const {
  if (nrow <= 0) {
    Log::Fatal("Predicting leaf indices needs at least one row, got %d", nrow);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("Predicting leaf indices for a refit needs float32 or float64 data, got data type %d", data_type);
  }
  int num_trees = 0;
  {
    SHARED_LOCK(mutex_);
    num_trees = boosting_->NumPredictOneRow(0, -1, true, false);
  }
  const size_t num_data = static_cast<size_t>(nrow);
  const size_t num_values = num_data * static_cast<size_t>(num_trees);
  if (num_values == 0) {
    return RefitLeaves(num_data, 0);
  }
  int64_t out_len = 0;
#ifdef USE_CUDA
  if (refit_config.device_type == std::string("cuda")) {
    Falcata::CUDAPredictRequest request;
    request.data = data;
    request.data_type = data_type;
    request.num_row = nrow;
    request.num_col = ncol;
    request.row_stride = is_row_major ? ncol : 1;
    request.col_stride = is_row_major ? 1 : nrow;
    request.predict_type = C_API_PREDICT_LEAF_INDEX;
    Falcata::CUDAPredictStats stats;
    // The leaves stay on the device. The refits of linear trees and on several GPUs read them on the host, and leaves
    // that would leave too little device memory for the refits go through the host as well.
    request.device_id = std::max(refit_config.gpu_device_id, 0);  // as the CUDA tree learner
    bool does_not_fit = false;
    if (refit_config.num_gpu <= 1 && !boosting_->IsLinear()) {
      int previous_device = 0;
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous_device));
      Falcata::SetCUDADevice(request.device_id, __FILE__, __LINE__);
      const bool fits = Falcata::RefitLeavesFitOnDevice(num_values);
      auto device_leaves = std::make_shared<Falcata::CUDAVector<int>>();
      if (fits) {
        device_leaves->Resize(num_values);
      }
      Falcata::SetCUDADevice(previous_device, __FILE__, __LINE__);
      if (fits) {
        request.out_on_device = true;
        request.out = device_leaves->RawData();
        PredictCUDA(0, -1, config, request, &out_len, &stats);
        cuda_predictor_.reset(Falcata::CreateCUDAPredictor());  // free its copy of the model and its buffers
        CHECK_EQ(out_len, static_cast<int64_t>(num_values));
        RefitLeaves leaves(num_data, static_cast<size_t>(num_trees));
        leaves.checked = true;
        leaves.device_leaves = device_leaves->RawData();
        leaves.device_owner = device_leaves;
        leaves.device_tree_stride = 1;
        leaves.device_row_stride = static_cast<size_t>(num_trees);
        return leaves;
      }
      does_not_fit = true;
    }
    std::vector<int32_t> leaves(num_values);
    request.out = leaves.data();
    PredictCUDA(0, -1, config, request, &out_len, &stats);
    cuda_predictor_.reset(Falcata::CreateCUDAPredictor());
    CHECK_EQ(out_len, static_cast<int64_t>(num_values));
    RefitLeaves host_leaves(leaves.data(), num_data, static_cast<size_t>(num_trees));
    host_leaves.device_decided = does_not_fit;  // else the learner decides whether to upload them
    return host_leaves;
  }
#else
#ifndef USE_METAL
  (void)refit_config;
#endif  // !USE_METAL
#endif  // USE_CUDA
#ifdef USE_METAL
  if (refit_config.device_type == std::string("metal") && !boosting_->IsLinear() &&
      Falcata::MetalPredictor::IsAvailable()) {
    std::vector<int32_t> leaves(num_values);
    PredictLeafMetal(0, -1, data, data_type, nrow, ncol, is_row_major, config, leaves.data(), &out_len);
    CHECK_EQ(out_len, static_cast<int64_t>(num_values));
    return RefitLeaves(leaves.data(), num_data, static_cast<size_t>(num_trees));
  }
#endif  // USE_METAL
  std::vector<double> predictions(num_values);
  PredictDenseMat(0, -1, C_API_PREDICT_LEAF_INDEX, data, data_type, nrow, ncol, is_row_major, config,
                  predictions.data(), &out_len);
  CHECK_EQ(out_len, static_cast<int64_t>(num_values));
  std::vector<int32_t> leaves(num_values);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t i = 0; i < static_cast<int64_t>(num_values); ++i) {
    leaves[i] = static_cast<int32_t>(predictions[i]);
  }
  std::vector<double>().swap(predictions);
  return RefitLeaves(leaves.data(), num_data, static_cast<size_t>(num_trees));
}

int32_t Booster::VirtualEnsembleOutputWidth(int virtual_ensembles_count, int predict_type,
                                            int start_iteration, int num_iteration, bool raw_score) const {
  if (predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS &&
      predict_type != C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY) {
    Log::Fatal("Invalid virtual ensemble predict_type: %d", predict_type);
  }
  SHARED_LOCK(mutex_);
  const Boosting::PredictRange all_range = boosting_->ResolvePredictRange(0, -1, false);
  const std::vector<int> endpoints = Boosting::ComputeVirtualEnsembleEndpoints(
      all_range.num_iteration, start_iteration, num_iteration, virtual_ensembles_count);
  Boosting::PredictRange full_range;
  full_range.start_iteration = 0;
  full_range.num_iteration = endpoints.back();
  const Boosting::TreeRangeView view = boosting_->RangeShape(full_range);
  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (!raw_score) {
    conv = boosting_->DescribeOutputConversion(full_range);
  }
  return Boosting::VirtualEnsembleOutputWidth(
      predict_type, static_cast<int>(endpoints.size()), view.num_output, conv, raw_score);
}

void Booster::PredictVirtualEnsembleMat(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                        int is_row_major, int virtual_ensembles_count, int predict_type,
                                        int start_iteration, int num_iteration, bool raw_score,
                                        int use_cuda, bool deterministic, const Config& config,
                                        int64_t out_capacity, int64_t* out_len, int32_t* out_width,
                                        double* out_result) const {
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictVirtualEnsembleForMat: negative shape (%d rows, %d columns)", nrow, ncol);
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictVirtualEnsembleForMat: out_len must be non-null");
  }
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictVirtualEnsembleForMat: out_result must be non-null when nrow > 0");
  }
  if (predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS &&
      predict_type != C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY) {
    Log::Fatal("Invalid virtual ensemble predict_type: %d", predict_type);
  }
  CheckDensePredictInput(data_type, ncol);
  SHARED_LOCK(mutex_);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  const Boosting::PredictRange all_range = boosting_->ResolvePredictRange(0, -1, false);
  const std::vector<int> endpoints = Boosting::ComputeVirtualEnsembleEndpoints(
      all_range.num_iteration, start_iteration, num_iteration, virtual_ensembles_count);
  Boosting::PredictRange full_range;
  full_range.start_iteration = 0;
  full_range.num_iteration = endpoints.back();
  const Boosting::TreeRangeView view = boosting_->RangeShape(full_range);
  const int num_members = static_cast<int>(endpoints.size());
  const int num_output = view.num_output;
  const Boosting::OutputConversion full_conv = boosting_->DescribeOutputConversion(full_range);
  if (raw_score && predict_type == C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY &&
      full_conv.average_divisor > 1) {
    Log::Fatal("predict_virtual_ensemble with predict_type='total_uncertainty' and raw_score=True "
               "is not supported for average_output models (e.g. Random Forests), because raw sums "
               "scale linearly with each prefix's tree count. Use raw_score=False or predict_type='virt_ensembles'.");
  }
  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (!raw_score) {
    conv = full_conv;
  }
  const int32_t width = Boosting::VirtualEnsembleOutputWidth(
      predict_type, num_members, num_output, conv, raw_score);
  if (out_width != nullptr) {
    *out_width = width;
  }
  const int64_t required = static_cast<int64_t>(nrow) * static_cast<int64_t>(width);
  if (out_capacity > 0 && out_capacity < required) {
    Log::Fatal("FLC_BoosterPredictVirtualEnsembleForMat: out_capacity (%lld) < required (%lld)",
               static_cast<long long>(out_capacity),   // NOLINT(runtime/int)
               static_cast<long long>(required));      // NOLINT(runtime/int)
  }
  if (nrow == 0) {
    *out_len = 0;
    return;
  }

  if (use_cuda == 2) {
#ifdef USE_METAL
    if (!Falcata::MetalPredictor::IsAvailable()) {
      Log::Fatal("Metal virtual ensemble prediction requested, but no usable Metal GPU device was found.");
    }
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("Metal virtual ensemble prediction requires float32 or float64 input");
    }
    Config metal_cfg = config;
    metal_cfg.deterministic = config.deterministic || deterministic;
    metal_cfg.pred_early_stop = false;
    const Boosting::VirtualUncertaintyKind uq_kind =
        Boosting::ResolveVirtualUncertaintyKind(conv, num_output, raw_score);
    const size_t elem_bytes = (data_type == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
    const int64_t doubles_per_row_all =
        static_cast<int64_t>(num_members) * static_cast<int64_t>(num_output);
    // Bound temporary Metal virtual-ensemble scratch memory to ~32 MiB per row tile.
    constexpr int64_t kMaxTileDoubles = 4000000LL;
    const int64_t tile_rows_max = std::max<int64_t>(
        1, std::min<int64_t>(nrow, kMaxTileDoubles / std::max<int64_t>(1, doubles_per_row_all)));
    std::vector<double> seg_buf(static_cast<size_t>(tile_rows_max) * static_cast<size_t>(num_output), 0.0);
    std::vector<double> acc(static_cast<size_t>(tile_rows_max) * static_cast<size_t>(num_output), 0.0);
    std::vector<double> tile_members;
    if (predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
      tile_members.resize(static_cast<size_t>(tile_rows_max) * static_cast<size_t>(doubles_per_row_all), 0.0);
    }
    std::vector<uint8_t> tile_x_buf;
    for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += tile_rows_max) {
      const int32_t cnt = static_cast<int32_t>(std::min<int64_t>(tile_rows_max, static_cast<int64_t>(nrow) - r0));
      const void* tile_ptr = nullptr;
      int tile_rm = is_row_major;
      if (is_row_major != 0) {
        tile_ptr = static_cast<const uint8_t*>(data) +
                   static_cast<size_t>(r0) * static_cast<size_t>(ncol) * elem_bytes;
      } else if (r0 == 0 && cnt == nrow) {
        tile_ptr = data;
      } else {
        tile_x_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(ncol) * elem_bytes);
        tile_rm = 1;
        if (data_type == C_API_DTYPE_FLOAT32) {
          const float* src = static_cast<const float*>(data);
          float* dst = reinterpret_cast<float*>(tile_x_buf.data());
          for (int32_t j = 0; j < ncol; ++j) {
            const float* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t i = 0; i < cnt; ++i) {
              dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
            }
          }
        } else {
          const double* src = static_cast<const double*>(data);
          double* dst = reinterpret_cast<double*>(tile_x_buf.data());
          for (int32_t j = 0; j < ncol; ++j) {
            const double* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t i = 0; i < cnt; ++i) {
              dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
            }
          }
        }
        tile_ptr = tile_x_buf.data();
      }
      std::fill_n(acc.data(), static_cast<size_t>(cnt) * static_cast<size_t>(num_output), 0.0);
      double* members_base = (predict_type == C_API_VIRTUAL_ENSEMBLE_MEMBERS)
                                 ? (out_result + static_cast<size_t>(r0) * static_cast<size_t>(width))
                                 : tile_members.data();
      int prev_end = 0;
      for (int m = 0; m < num_members; ++m) {
        const int seg_end = endpoints[static_cast<size_t>(m)];
        const int seg_len = seg_end - prev_end;
        int64_t seg_out_len = 0;
        if (seg_len > 0) {
          PredictMetalUnlocked(prev_end, seg_len, C_API_PREDICT_RAW_SCORE, tile_ptr, data_type,
                               cnt, ncol, tile_rm, metal_cfg, seg_buf.data(), &seg_out_len);
        } else {
          std::fill_n(seg_buf.data(), static_cast<size_t>(cnt) * static_cast<size_t>(num_output), 0.0);
        }
        Boosting::PredictRange prefix_range;
        prefix_range.start_iteration = 0;
        prefix_range.num_iteration = seg_end;
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (int32_t i = 0; i < cnt; ++i) {
          const size_t base = static_cast<size_t>(i) * static_cast<size_t>(num_output);
          double* dst_m = members_base +
                          (static_cast<size_t>(i) * static_cast<size_t>(num_members) + static_cast<size_t>(m)) *
                              static_cast<size_t>(num_output);
          for (int c = 0; c < num_output; ++c) {
            acc[base + static_cast<size_t>(c)] += seg_buf[base + static_cast<size_t>(c)];
            dst_m[c] = acc[base + static_cast<size_t>(c)];
          }
          if (!raw_score) {
            boosting_->ConvertRawToPrediction(dst_m, prefix_range);
          }
        }
        prev_end = seg_end;
      }
      if (predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (int32_t i = 0; i < cnt; ++i) {
          const double* row_m =
              tile_members.data() +
              static_cast<size_t>(i) * static_cast<size_t>(doubles_per_row_all);
          double* out_row = out_result + static_cast<size_t>(r0 + i) * static_cast<size_t>(width);
          Boosting::AggregateVirtualEnsembleRow(row_m, num_members, num_output, uq_kind, out_row);
        }
      }
    }
    *out_len = static_cast<int64_t>(nrow) * static_cast<int64_t>(width);
    return;
#else
    (void)deterministic;
    Log::Fatal("Metal virtual ensemble prediction requires a Metal build of Falcata");
#endif  // USE_METAL
  }

  if (use_cuda != 0) {
#ifdef USE_CUDA
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("CUDA virtual ensemble prediction requires float32 or float64 input");
    }
    CUDAPredictRequest req;
    req.data = data;
    req.data_type = data_type;
    req.num_row = nrow;
    req.num_col = ncol;
    req.row_stride = is_row_major ? ncol : 1;
    req.col_stride = is_row_major ? 1 : nrow;
    req.on_device = false;
    req.predict_type = C_API_PREDICT_RAW_SCORE;
    req.device_id = config.gpu_device_id;
    req.deterministic = deterministic;
    req.out = out_result;
    CUDAPredictStats stats;
    cuda_predictor_->PredictVirtualEnsemble(
        boosting_.get(), endpoints, predict_type, raw_score, req, &stats);
    int active_dev = -1;
    if (cudaGetDevice(&active_dev) != cudaSuccess) {
      cudaGetLastError();
      active_dev = -1;
    }
    Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);
    *out_len = static_cast<int64_t>(nrow) * static_cast<int64_t>(width);
    return;
#else
    (void)deterministic;
    Log::Fatal("CUDA virtual ensemble prediction requires a CUDA build of Falcata");
#endif  // USE_CUDA
  }

  // CPU single-pass prefix evaluation: every tree in [0, endpoints.back()) walked once per row.
  const int num_feature = view.num_feature;
  const EmbeddedCatCTRPool* ctr_pool = boosting_->GetCatCTRPool();
  const EmbeddedFeaturePool* fp_pool = boosting_->GetFeaturePool();
  const EmbeddedObliquePool* oblique_pool = boosting_->GetObliquePool();
  const bool has_embedded = (ctr_pool != nullptr || fp_pool != nullptr || oblique_pool != nullptr);
  const bool need_sanitize = boosting_->NeedsZeroThresholdSanitize();
  const Boosting::VirtualUncertaintyKind uq_kind =
      Boosting::ResolveVirtualUncertaintyKind(conv, num_output, raw_score);
  const PredictionEarlyStopInstance no_es = CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
  const int n_threads = OMP_NUM_THREADS();

  OMP_INIT_EX();
  #pragma omp parallel num_threads(n_threads)
  {
    std::vector<double> row_buf(static_cast<size_t>(std::max(num_feature, ncol)), 0.0);
    std::vector<double> acc(static_cast<size_t>(num_output), 0.0);
    std::vector<double> seg_delta(static_cast<size_t>(num_output), 0.0);
    std::vector<double> member_preds(static_cast<size_t>(num_members) * static_cast<size_t>(num_output), 0.0);
    #pragma omp for schedule(static)
    for (int32_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (has_embedded) {
        FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, oblique_pool, data, data_type,
                                   nrow, ncol, is_row_major, i, need_sanitize, num_feature, row_buf.data());
      } else {
        const int copy_cols = std::min(ncol, num_feature);
        if (copy_cols < num_feature) {
          std::fill(row_buf.begin() + copy_cols, row_buf.begin() + num_feature, 0.0);
        }
        CopyDenseRawRowUnsanitized(data, data_type, nrow, ncol, is_row_major, i, copy_cols, row_buf.data());
        if (need_sanitize) {
          SanitizeDoubleRow(row_buf.data(), num_feature);
        }
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      int prev_end = 0;
      for (int m = 0; m < num_members; ++m) {
        Boosting::PredictRange seg_range;
        seg_range.start_iteration = prev_end;
        seg_range.num_iteration = endpoints[static_cast<size_t>(m)] - prev_end;
        boosting_->PredictRawInRange(row_buf.data(), seg_delta.data(), &no_es, seg_range);
        double* dst_m = member_preds.data() + static_cast<size_t>(m) * static_cast<size_t>(num_output);
        for (int c = 0; c < num_output; ++c) {
          acc[static_cast<size_t>(c)] += seg_delta[static_cast<size_t>(c)];
          dst_m[c] = acc[static_cast<size_t>(c)];
        }
        if (!raw_score) {
          Boosting::PredictRange prefix_range;
          prefix_range.start_iteration = 0;
          prefix_range.num_iteration = endpoints[static_cast<size_t>(m)];
          boosting_->ConvertRawToPrediction(dst_m, prefix_range);
        }
        prev_end = endpoints[static_cast<size_t>(m)];
      }
      double* out_row = out_result + static_cast<size_t>(i) * static_cast<size_t>(width);
      if (predict_type == C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
        std::memcpy(out_row, member_preds.data(), static_cast<size_t>(width) * sizeof(double));
      } else {
        Boosting::AggregateVirtualEnsembleRow(member_preds.data(), num_members, num_output, uq_kind, out_row);
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  *out_len = static_cast<int64_t>(nrow) * static_cast<int64_t>(width);
}

void Booster::PredictPGBMMat(const void* data, int data_type, int32_t nrow, int32_t ncol,
                             int is_row_major, int start_iteration, int num_iteration,
                             const double* tree_correlation, const double* init_var, bool raw_score,
                             int use_cuda, const Config& config,
                             int64_t out_capacity, int64_t* out_len, double* out_result) const {
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: negative shape (%d rows, %d columns)", nrow, ncol);
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: out_len must be non-null");
  }
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: out_result must be non-null when nrow > 0");
  }
  if (nrow > 0 && ncol > 0 && data == nullptr) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: data must be non-null when nrow > 0 and ncol > 0");
  }
  CheckDensePredictInput(data_type, ncol);
  SHARED_LOCK(mutex_);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
  const Boosting::TreeRangeView view = boosting_->RangeShape(range);
  if (view.num_tree_per_iteration != 1 || view.num_output != 1 || view.vector_leaf) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: only single-output scalar-leaf models are supported.");
  }
  if (!boosting_->HasPGBMLeafVariance(range.start_iteration, range.num_iteration)) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: model trees in [%d, %d) do not carry PGBM leaf variances; "
               "train with pgbm_leaf_variance=true.",
               range.start_iteration, range.start_iteration + range.num_iteration);
  }
  if (!raw_score && boosting_->DescribeOutputConversion(range).kind == Boosting::OutputConversion::kHostOnly) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: raw_score=false is not supported for custom or host-only output "
               "transforms; pass raw_score=true.");
  }
  const double resolved_corr =
      (tree_correlation != nullptr) ? *tree_correlation : boosting_->DefaultPGBMTreeCorrelation();
  if (!std::isfinite(resolved_corr) || resolved_corr < -1.0 || resolved_corr > 0.5) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: tree_correlation must be finite and in [-1.0, 0.5] (got %g).",
               resolved_corr);
  }
  const double resolved_init_var =
      (init_var != nullptr) ? *init_var : ((range.start_iteration == 0) ? boosting_->PGBMInitVar() : 0.0);
  if (!std::isfinite(resolved_init_var) || resolved_init_var < 0.0) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: init_var must be finite and >= 0.0 (got %g).", resolved_init_var);
  }
  const int64_t required = static_cast<int64_t>(nrow) * 2;
  if (out_capacity > 0 && out_capacity < required) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: out_capacity (%lld) < required (%lld)",
               static_cast<long long>(out_capacity),   // NOLINT(runtime/int)
               static_cast<long long>(required));      // NOLINT(runtime/int)
  }
  if (nrow == 0) {
    *out_len = 0;
    return;
  }

  if (use_cuda == 2) {
#ifdef USE_METAL
    if (!Falcata::MetalPredictor::IsAvailable()) {
      Log::Fatal("Metal PGBM prediction requested, but no usable Metal GPU device was found.");
    }
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("Metal PGBM prediction requires float32 or float64 input");
    }
    const int num_trees = range.num_iteration;
    const Boosting::OutputConversion conv =
        raw_score ? Boosting::OutputConversion{Boosting::OutputConversion::kNone, 1.0, 0}
                  : boosting_->DescribeOutputConversion(range);
    if (num_trees == 0) {
      double mu = 0.0;
      double var = resolved_init_var;
      if (!raw_score) {
        Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
      }
      for (int32_t i = 0; i < nrow; ++i) {
        out_result[static_cast<size_t>(i) * 2] = mu;
        out_result[static_cast<size_t>(i) * 2 + 1] = var;
      }
      *out_len = required;
      return;
    }
    std::vector<int64_t> leaf_offsets;
    std::vector<double> leaf_values;
    std::vector<double> leaf_vars;
    boosting_->PackPGBMLeafTables(range.start_iteration, range.num_iteration,
                                  &leaf_offsets, &leaf_values, &leaf_vars);
    const int32_t chunk_rows = static_cast<int32_t>(
        std::max<int64_t>(1, std::min<int64_t>(nrow, 16000000LL / std::max<int64_t>(1, num_trees))));
    std::vector<int32_t> leaf_buf(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees));
    const size_t elem_bytes = (data_type == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
    std::vector<uint8_t> tile_buf;
    for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += chunk_rows) {
      const int32_t cnt = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(nrow) - r0));
      const void* tile_ptr = nullptr;
      int tile_row_major = is_row_major;
      if (is_row_major != 0) {
        tile_ptr = static_cast<const uint8_t*>(data) +
                   static_cast<size_t>(r0) * static_cast<size_t>(ncol) * elem_bytes;
      } else if (r0 == 0 && cnt == nrow) {
        tile_ptr = data;
      } else {
        tile_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(ncol) * elem_bytes);
        tile_row_major = 1;
        if (data_type == C_API_DTYPE_FLOAT32) {
          const float* src = static_cast<const float*>(data);
          float* dst = reinterpret_cast<float*>(tile_buf.data());
          for (int32_t j = 0; j < ncol; ++j) {
            const float* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t i = 0; i < cnt; ++i) {
              dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
            }
          }
        } else {
          const double* src = static_cast<const double*>(data);
          double* dst = reinterpret_cast<double*>(tile_buf.data());
          for (int32_t j = 0; j < ncol; ++j) {
            const double* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t i = 0; i < cnt; ++i) {
              dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
            }
          }
        }
        tile_ptr = tile_buf.data();
      }
      int64_t leaf_len = 0;
      PredictLeafMetalUnlocked(range.start_iteration, range.num_iteration,
                               tile_ptr, data_type, cnt, ncol, tile_row_major, config,
                               leaf_buf.data(), &leaf_len);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int32_t i = 0; i < cnt; ++i) {
        const int32_t* row_l = leaf_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(num_trees);
        double mu = 0.0;
        double var = resolved_init_var;
        for (int t = 0; t < num_trees; ++t) {
          const int64_t idx = leaf_offsets[static_cast<size_t>(t)] + static_cast<int64_t>(row_l[t]);
          mu += leaf_values[static_cast<size_t>(idx)];
          var = Boosting::PropagatePGBMVarianceStep(var, leaf_vars[static_cast<size_t>(idx)], resolved_corr);
        }
        if (!raw_score) {
          Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
        }
        out_result[static_cast<size_t>(r0 + i) * 2] = mu;
        out_result[static_cast<size_t>(r0 + i) * 2 + 1] = var;
      }
    }
    *out_len = required;
    return;
#else
    Log::Fatal("Metal PGBM prediction requires a Metal build of Falcata");
#endif  // USE_METAL
  }

  if (use_cuda != 0) {
#ifdef USE_CUDA
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("CUDA PGBM prediction requires float32 or float64 input");
    }
    CUDAPredictRequest req;
    req.data = data;
    req.data_type = data_type;
    req.num_row = nrow;
    req.num_col = ncol;
    req.row_stride = is_row_major ? ncol : 1;
    req.col_stride = is_row_major ? 1 : nrow;
    req.on_device = false;
    req.predict_type = C_API_PREDICT_LEAF_INDEX;
    req.device_id = config.gpu_device_id;
    req.deterministic = true;
    req.out = out_result;
    CUDAPredictStats stats;
    cuda_predictor_->PredictPGBM(
        boosting_.get(), range, resolved_corr, resolved_init_var, raw_score, req, &stats);
    int active_dev = -1;
    if (cudaGetDevice(&active_dev) != cudaSuccess) {
      cudaGetLastError();
      active_dev = -1;
    }
    Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);
    *out_len = required;
    return;
#else
    Log::Fatal("CUDA PGBM prediction requires a CUDA build of Falcata");
#endif  // USE_CUDA
  }

  const int num_feature = view.num_feature;
  const EmbeddedCatCTRPool* ctr_pool = boosting_->GetCatCTRPool();
  const EmbeddedFeaturePool* fp_pool = boosting_->GetFeaturePool();
  const EmbeddedObliquePool* oblique_pool = boosting_->GetObliquePool();
  const bool has_embedded = (ctr_pool != nullptr || fp_pool != nullptr || oblique_pool != nullptr);
  const bool need_sanitize = boosting_->NeedsZeroThresholdSanitize();
  const int n_threads = OMP_NUM_THREADS();

  OMP_INIT_EX();
  #pragma omp parallel num_threads(n_threads)
  {
    std::vector<double> row_buf(static_cast<size_t>(std::max(num_feature, ncol)), 0.0);
    #pragma omp for schedule(static)
    for (int32_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (has_embedded) {
        FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, oblique_pool, data, data_type,
                                   nrow, ncol, is_row_major, i, need_sanitize, num_feature, row_buf.data());
      } else {
        const int copy_cols = std::min(ncol, num_feature);
        if (copy_cols < num_feature) {
          std::fill(row_buf.begin() + copy_cols, row_buf.begin() + num_feature, 0.0);
        }
        CopyDenseRawRowUnsanitized(data, data_type, nrow, ncol, is_row_major, i, copy_cols, row_buf.data());
        if (need_sanitize) {
          SanitizeDoubleRow(row_buf.data(), num_feature);
        }
      }
      double mean = 0.0;
      double var = 0.0;
      boosting_->PredictPGBMRowUnchecked(row_buf.data(), range,
                                         resolved_corr, resolved_init_var, raw_score, &mean, &var);
      out_result[static_cast<size_t>(i) * 2] = mean;
      out_result[static_cast<size_t>(i) * 2 + 1] = var;
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  *out_len = required;
}

void Booster::CalibratePGBM(const void* data, int data_type, int32_t nrow, int32_t ncol,
                            int is_row_major, const double* label, const double* weight,
                            int start_iteration, int num_iteration, const double* init_var,
                            bool raw_score, int use_cuda, bool update_booster, const Config& config,
                            double* out_tree_correlation, double* out_best_nll) {
  if (nrow <= 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterCalibratePGBM: invalid shape (%d rows, %d columns); nrow must be > 0", nrow, ncol);
  }
  if (ncol > 0 && data == nullptr) {
    Log::Fatal("FLC_BoosterCalibratePGBM: data must be non-null when nrow > 0 and ncol > 0");
  }
  if (label == nullptr) {
    Log::Fatal("FLC_BoosterCalibratePGBM: label must be non-null");
  }
  if (out_tree_correlation == nullptr) {
    Log::Fatal("FLC_BoosterCalibratePGBM: out_tree_correlation must be non-null");
  }
  double total_weight = 0.0;
  for (int32_t i = 0; i < nrow; ++i) {
    if (!std::isfinite(label[i])) {
      Log::Fatal("FLC_BoosterCalibratePGBM: non-finite label at index %d", i);
    }
    const double w = (weight != nullptr) ? weight[i] : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("FLC_BoosterCalibratePGBM: invalid weight %g at index %d (must be finite and >= 0)", w, i);
    }
    total_weight += w;
  }
  if (!(total_weight > 0.0)) {
    Log::Fatal("FLC_BoosterCalibratePGBM: sum of weights must be positive");
  }
  CheckDensePredictInput(data_type, ncol);

  double final_best_rho = 0.03;
  double final_best_nll = 0.0;
  {
    SHARED_LOCK(mutex_);
    CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
    const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
    const Boosting::TreeRangeView view = boosting_->RangeShape(range);
    if (view.num_tree_per_iteration != 1 || view.num_output != 1 || view.vector_leaf) {
      Log::Fatal("FLC_BoosterCalibratePGBM: only single-output scalar-leaf models are supported.");
    }
    if (!boosting_->HasPGBMLeafVariance(range.start_iteration, range.num_iteration)) {
      Log::Fatal("FLC_BoosterCalibratePGBM: model trees in [%d, %d) do not carry PGBM leaf variances; "
                 "train with pgbm_leaf_variance=true.",
                 range.start_iteration, range.start_iteration + range.num_iteration);
    }
    const double resolved_init_var =
        (init_var != nullptr) ? *init_var : ((range.start_iteration == 0) ? boosting_->PGBMInitVar() : 0.0);
    if (!std::isfinite(resolved_init_var) || resolved_init_var < 0.0) {
      Log::Fatal("FLC_BoosterCalibratePGBM: init_var must be finite and >= 0.0 (got %g).", resolved_init_var);
    }

    constexpr double kVarFloor = 1e-12;
    constexpr double kLog2Pi = 1.8378770664093453;
    const int num_trees = range.num_iteration;
    const Boosting::OutputConversion conv =
        raw_score ? Boosting::OutputConversion{Boosting::OutputConversion::kNone, 1.0, 0}
                  : boosting_->DescribeOutputConversion(range);
    if (!raw_score && conv.kind == Boosting::OutputConversion::kHostOnly) {
      Log::Fatal("FLC_BoosterCalibratePGBM: raw_score=false is not supported for custom or host-only output "
                 "transforms; pass raw_score=true.");
    }
    const double default_corr = boosting_->DefaultPGBMTreeCorrelation();

    if (num_trees == 0) {
      double mu = 0.0;
      double var = resolved_init_var;
      if (!raw_score) {
        Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
      }
      const double v_eff = std::max(var, kVarFloor);
      const double log_term = kLog2Pi + std::log(v_eff);
      double nll_sum = 0.0;
      for (int32_t i = 0; i < nrow; ++i) {
        const double w = (weight != nullptr) ? weight[i] : 1.0;
        const double diff = label[i] - mu;
        nll_sum += w * 0.5 * (log_term + (diff * diff) / v_eff);
      }
      final_best_rho = default_corr;
      final_best_nll = nll_sum / total_weight;
    } else {
      const int num_feature = view.num_feature;
      const EmbeddedCatCTRPool* ctr_pool = boosting_->GetCatCTRPool();
      const EmbeddedFeaturePool* fp_pool = boosting_->GetFeaturePool();
      const EmbeddedObliquePool* oblique_pool = boosting_->GetObliquePool();
      const bool has_embedded = (ctr_pool != nullptr || fp_pool != nullptr || oblique_pool != nullptr);
      const bool need_sanitize = boosting_->NeedsZeroThresholdSanitize();

      const int64_t leaf_entries = static_cast<int64_t>(nrow) * static_cast<int64_t>(num_trees);
      constexpr int64_t kMaxCachedLeafEntries = 50000000LL;  // ~200 MB int32 cap
      const int n_threads = OMP_NUM_THREADS();

      std::function<double(double)> eval_nll;
      std::function<void(const double*, int, double*)> eval_nll_batch;
      std::vector<int32_t> leaf_indices;
      std::vector<int64_t> leaf_offsets;
      std::vector<double> leaf_values;
      std::vector<double> leaf_vars;
      std::vector<double> mu_raw;
      std::vector<double> fallback_preds;

      if (leaf_entries <= kMaxCachedLeafEntries) {
        boosting_->PackPGBMLeafTables(range.start_iteration, range.num_iteration,
                                      &leaf_offsets, &leaf_values, &leaf_vars);
        leaf_indices.resize(static_cast<size_t>(leaf_entries));
        if (use_cuda == 2) {
#ifdef USE_METAL
          if (!Falcata::MetalPredictor::IsAvailable()) {
            Log::Fatal("Metal PGBM calibration requested, but no usable Metal GPU device was found.");
          }
          if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
            Log::Fatal("Metal PGBM calibration requires float32 or float64 input");
          }
          int64_t leaf_len = 0;
          PredictLeafMetalUnlocked(range.start_iteration, range.num_iteration,
                                   data, data_type, nrow, ncol, is_row_major, config,
                                   leaf_indices.data(), &leaf_len);
#else
          Log::Fatal("Metal PGBM calibration requires a Metal build of Falcata");
#endif  // USE_METAL
        } else if (use_cuda != 0) {
#ifdef USE_CUDA
          if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
            Log::Fatal("CUDA PGBM calibration requires float32 or float64 input");
          }
          CUDAPredictRequest req;
          req.data = data;
          req.data_type = data_type;
          req.num_row = nrow;
          req.num_col = ncol;
          req.row_stride = is_row_major ? ncol : 1;
          req.col_stride = is_row_major ? 1 : nrow;
          req.on_device = false;
          req.predict_type = C_API_PREDICT_LEAF_INDEX;
          req.device_id = config.gpu_device_id;
          req.deterministic = true;
          req.out = leaf_indices.data();
          CUDAPredictStats stats;
          cuda_predictor_->Predict(boosting_.get(), range, req, &stats);
          int active_dev = -1;
          if (cudaGetDevice(&active_dev) != cudaSuccess) {
            cudaGetLastError();
            active_dev = -1;
          }
          Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);
#else
          Log::Fatal("CUDA PGBM calibration requires a CUDA build of Falcata");
#endif  // USE_CUDA
        } else {
          OMP_INIT_EX();
          #pragma omp parallel num_threads(n_threads)
          {
            std::vector<double> row_buf(static_cast<size_t>(std::max(num_feature, ncol)), 0.0);
            std::vector<double> row_leaves(static_cast<size_t>(num_trees), 0.0);
            #pragma omp for schedule(static)
            for (int32_t i = 0; i < nrow; ++i) {
              OMP_LOOP_EX_BEGIN();
              if (has_embedded) {
                FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, oblique_pool, data, data_type,
                                           nrow, ncol, is_row_major, i, need_sanitize, num_feature, row_buf.data());
              } else {
                const int copy_cols = std::min(ncol, num_feature);
                if (copy_cols < num_feature) {
                  std::fill(row_buf.begin() + copy_cols, row_buf.begin() + num_feature, 0.0);
                }
                CopyDenseRawRowUnsanitized(data, data_type, nrow, ncol, is_row_major, i, copy_cols, row_buf.data());
                if (need_sanitize) {
                  SanitizeDoubleRow(row_buf.data(), num_feature);
                }
              }
              boosting_->PredictLeafIndexInRange(row_buf.data(), row_leaves.data(), range);
              int32_t* dst = leaf_indices.data() + static_cast<size_t>(i) * static_cast<size_t>(num_trees);
              for (int t = 0; t < num_trees; ++t) {
                dst[t] = static_cast<int32_t>(row_leaves[static_cast<size_t>(t)]);
              }
              OMP_LOOP_EX_END();
            }
          }
          OMP_THROW_EX();
        }

        mu_raw.resize(static_cast<size_t>(nrow), 0.0);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int32_t i = 0; i < nrow; ++i) {
          const int32_t* row_l = leaf_indices.data() + static_cast<size_t>(i) * static_cast<size_t>(num_trees);
          double m = 0.0;
          for (int t = 0; t < num_trees; ++t) {
            const int64_t idx = leaf_offsets[static_cast<size_t>(t)] + static_cast<int64_t>(row_l[t]);
            m += leaf_values[static_cast<size_t>(idx)];
          }
          mu_raw[static_cast<size_t>(i)] = m;
        }

        eval_nll = [&](double rho) -> double {
          double nll_sum = 0.0;
          #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:nll_sum)
          for (int32_t i = 0; i < nrow; ++i) {
            const int32_t* row_l = leaf_indices.data() + static_cast<size_t>(i) * static_cast<size_t>(num_trees);
            double mu = mu_raw[static_cast<size_t>(i)];
            double var = resolved_init_var;
            for (int t = 0; t < num_trees; ++t) {
              const int64_t idx = leaf_offsets[static_cast<size_t>(t)] + static_cast<int64_t>(row_l[t]);
              var = Boosting::PropagatePGBMVarianceStep(var, leaf_vars[static_cast<size_t>(idx)], rho);
            }
            if (!raw_score) {
              Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
            }
            const double v_eff = std::max(var, kVarFloor);
            const double diff = label[i] - mu;
            const double w = (weight != nullptr) ? weight[i] : 1.0;
            nll_sum += w * 0.5 * (kLog2Pi + std::log(v_eff) + (diff * diff) / v_eff);
          }
          return nll_sum / total_weight;
        };
      } else {
        fallback_preds.resize(static_cast<size_t>(nrow) * 2);
#ifdef USE_METAL
        std::vector<int64_t> fb_offsets;
        std::vector<double> fb_vals;
        std::vector<double> fb_vars;
        if (use_cuda == 2) {
          if (!Falcata::MetalPredictor::IsAvailable()) {
            Log::Fatal("Metal PGBM calibration requested, but no usable Metal GPU device was found.");
          }
          if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
            Log::Fatal("Metal PGBM calibration requires float32 or float64 input");
          }
          boosting_->PackPGBMLeafTables(range.start_iteration, range.num_iteration,
                                        &fb_offsets, &fb_vals, &fb_vars);
        }
        auto eval_metal_rho_batch = [&](const double* rhos, int n_rhos, double* out_nlls) {
          std::fill_n(out_nlls, n_rhos, 0.0);
          const int64_t chunk_rows =
              std::max<int64_t>(1, std::min<int64_t>(nrow, 16000000LL / std::max<int64_t>(1, num_trees)));
          std::vector<int32_t> chunk_leaves(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees));
          const size_t elem_bytes = (data_type == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
          std::vector<uint8_t> tile_buf;
          const int n_threads = OMP_NUM_THREADS();
          std::vector<double> thread_sums(static_cast<size_t>(n_threads) * static_cast<size_t>(n_rhos), 0.0);
          for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += chunk_rows) {
            const int32_t cnt = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(nrow) - r0));
            const void* tile_ptr = nullptr;
            int tile_rm = is_row_major;
            if (is_row_major != 0) {
              tile_ptr = static_cast<const uint8_t*>(data) +
                         static_cast<size_t>(r0) * static_cast<size_t>(ncol) * elem_bytes;
            } else {
              tile_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(ncol) * elem_bytes);
              tile_rm = 1;
              if (data_type == C_API_DTYPE_FLOAT32) {
                const float* src = static_cast<const float*>(data);
                float* dst = reinterpret_cast<float*>(tile_buf.data());
                for (int32_t j = 0; j < ncol; ++j) {
                  const float* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
                  for (int32_t i = 0; i < cnt; ++i) {
                    dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
                  }
                }
              } else {
                const double* src = static_cast<const double*>(data);
                double* dst = reinterpret_cast<double*>(tile_buf.data());
                for (int32_t j = 0; j < ncol; ++j) {
                  const double* col = src + static_cast<size_t>(j) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
                  for (int32_t i = 0; i < cnt; ++i) {
                    dst[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = col[i];
                  }
                }
              }
              tile_ptr = tile_buf.data();
            }
            int64_t ll = 0;
            PredictLeafMetalUnlocked(range.start_iteration, range.num_iteration,
                                     tile_ptr, data_type, cnt, ncol, tile_rm, config,
                                     chunk_leaves.data(), &ll);
            #pragma omp parallel num_threads(n_threads)
            {
              const int tid = omp_get_thread_num();
              double* t_acc = thread_sums.data() + static_cast<size_t>(tid) * static_cast<size_t>(n_rhos);
              #pragma omp for schedule(static)
              for (int32_t i = 0; i < cnt; ++i) {
                const int32_t* row_l = chunk_leaves.data() + static_cast<size_t>(i) * static_cast<size_t>(num_trees);
                double raw_mu = 0.0;
                for (int t = 0; t < num_trees; ++t) {
                  const int64_t idx = fb_offsets[static_cast<size_t>(t)] + static_cast<int64_t>(row_l[t]);
                  raw_mu += fb_vals[static_cast<size_t>(idx)];
                }
                const double y_i = label[r0 + i];
                const double w_i = (weight != nullptr) ? weight[r0 + i] : 1.0;
                for (int k = 0; k < n_rhos; ++k) {
                  double mu = raw_mu;
                  double var = resolved_init_var;
                  const double rho_k = rhos[k];
                  for (int t = 0; t < num_trees; ++t) {
                    const int64_t idx = fb_offsets[static_cast<size_t>(t)] + static_cast<int64_t>(row_l[t]);
                    var = Boosting::PropagatePGBMVarianceStep(var, fb_vars[static_cast<size_t>(idx)], rho_k);
                  }
                  if (!raw_score) {
                    Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
                  }
                  const double v_eff = std::max(var, kVarFloor);
                  const double diff = y_i - mu;
                  t_acc[k] += w_i * 0.5 * (kLog2Pi + std::log(v_eff) + (diff * diff) / v_eff);
                }
              }
            }
          }
          for (int tid = 0; tid < n_threads; ++tid) {
            const double* t_acc = thread_sums.data() + static_cast<size_t>(tid) * static_cast<size_t>(n_rhos);
            for (int k = 0; k < n_rhos; ++k) {
              out_nlls[k] += t_acc[k];
            }
          }
          for (int k = 0; k < n_rhos; ++k) {
            out_nlls[k] /= total_weight;
          }
        };
        if (use_cuda == 2) {
          eval_nll_batch = eval_metal_rho_batch;
        }
#endif  // USE_METAL
        eval_nll = [&](double rho) -> double {
          if (use_cuda == 2) {
#ifdef USE_METAL
            double single_nll = 0.0;
            eval_metal_rho_batch(&rho, 1, &single_nll);
            return single_nll;
#else
            Log::Fatal("Metal PGBM calibration requires a Metal build of Falcata");
#endif  // USE_METAL
          } else if (use_cuda != 0) {
#ifdef USE_CUDA
            CUDAPredictRequest req;
            req.data = data;
            req.data_type = data_type;
            req.num_row = nrow;
            req.num_col = ncol;
            req.row_stride = is_row_major ? ncol : 1;
            req.col_stride = is_row_major ? 1 : nrow;
            req.on_device = false;
            req.predict_type = C_API_PREDICT_LEAF_INDEX;
            req.device_id = config.gpu_device_id;
            req.deterministic = true;
            req.out = fallback_preds.data();
            CUDAPredictStats stats;
            cuda_predictor_->PredictPGBM(
                boosting_.get(), range, rho, resolved_init_var, raw_score, req, &stats);
#else
            Log::Fatal("CUDA PGBM calibration requires a CUDA build of Falcata");
#endif  // USE_CUDA
          } else {
            OMP_INIT_EX();
            #pragma omp parallel num_threads(OMP_NUM_THREADS())
            {
              std::vector<double> row_buf(static_cast<size_t>(std::max(num_feature, ncol)), 0.0);
              #pragma omp for schedule(static)
              for (int32_t i = 0; i < nrow; ++i) {
                OMP_LOOP_EX_BEGIN();
                if (has_embedded) {
                  FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, oblique_pool, data, data_type,
                                             nrow, ncol, is_row_major, i, need_sanitize, num_feature, row_buf.data());
                } else {
                  const int copy_cols = std::min(ncol, num_feature);
                  if (copy_cols < num_feature) {
                    std::fill(row_buf.begin() + copy_cols, row_buf.begin() + num_feature, 0.0);
                  }
                  CopyDenseRawRowUnsanitized(data, data_type, nrow, ncol, is_row_major, i, copy_cols, row_buf.data());
                  if (need_sanitize) {
                    SanitizeDoubleRow(row_buf.data(), num_feature);
                  }
                }
                double mean = 0.0;
                double var = 0.0;
                boosting_->PredictPGBMRowUnchecked(row_buf.data(), range,
                                                   rho, resolved_init_var, raw_score, &mean, &var);
                fallback_preds[static_cast<size_t>(i) * 2] = mean;
                fallback_preds[static_cast<size_t>(i) * 2 + 1] = var;
                OMP_LOOP_EX_END();
              }
            }
            OMP_THROW_EX();
          }
          double nll_sum = 0.0;
          #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:nll_sum)
          for (int32_t i = 0; i < nrow; ++i) {
            const double mu = fallback_preds[static_cast<size_t>(i) * 2];
            const double v_eff = std::max(fallback_preds[static_cast<size_t>(i) * 2 + 1], kVarFloor);
            const double diff = label[i] - mu;
            const double w = (weight != nullptr) ? weight[i] : 1.0;
            nll_sum += w * 0.5 * (kLog2Pi + std::log(v_eff) + (diff * diff) / v_eff);
          }
          return nll_sum / total_weight;
        };
      }

      // Evaluate model's current default correlation first so flat objectives (e.g. 1 tree with init_var=0,
      // or all-zero leaf variances) preserve default_corr instead of snapping arbitrarily to -1.0.
      constexpr double kRhoMin = -1.0;
      constexpr double kRhoMax = 0.5;
      constexpr int kGridN = 31;
      double best_rho = std::min(kRhoMax, std::max(kRhoMin, default_corr));
      double best_nll = eval_nll(best_rho);
      auto strictly_better = [](double cand, double ref) {
        return cand + 1e-12 * (1.0 + std::fabs(ref)) < ref;
      };
      if (!(num_trees == 1 && resolved_init_var == 0.0)) {
        int best_idx = 0;
        double grid_best_nll = std::numeric_limits<double>::infinity();
        double grid_rhos[kGridN];
        double grid_nlls[kGridN];
        for (int k = 0; k < kGridN; ++k) {
          grid_rhos[k] = kRhoMin + (kRhoMax - kRhoMin) * static_cast<double>(k) / static_cast<double>(kGridN - 1);
        }
        if (eval_nll_batch) {
          eval_nll_batch(grid_rhos, kGridN, grid_nlls);
        } else {
          for (int k = 0; k < kGridN; ++k) {
            grid_nlls[k] = eval_nll(grid_rhos[k]);
          }
        }
        for (int k = 0; k < kGridN; ++k) {
          const double rho = grid_rhos[k];
          const double nll = grid_nlls[k];
          if (nll < grid_best_nll) {
            grid_best_nll = nll;
            best_idx = k;
          }
          if (strictly_better(nll, best_nll)) {
            best_nll = nll;
            best_rho = rho;
          }
        }
        double lo =
            (best_idx > 0)
                ? (kRhoMin + (kRhoMax - kRhoMin) * static_cast<double>(best_idx - 1) / static_cast<double>(kGridN - 1))
                : kRhoMin;
        double hi =
            (best_idx + 1 < kGridN)
                ? (kRhoMin + (kRhoMax - kRhoMin) * static_cast<double>(best_idx + 1) / static_cast<double>(kGridN - 1))
                : kRhoMax;
        const double inv_phi = 0.5 * (std::sqrt(5.0) - 1.0);
        double x1 = hi - inv_phi * (hi - lo);
        double x2 = lo + inv_phi * (hi - lo);
        double f1 = eval_nll(x1);
        double f2 = eval_nll(x2);
        for (int it = 0; it < 35; ++it) {
          if (f1 <= f2) {
            if (strictly_better(f1, best_nll)) {
              best_nll = f1;
              best_rho = x1;
            }
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - inv_phi * (hi - lo);
            f1 = eval_nll(x1);
          } else {
            if (strictly_better(f2, best_nll)) {
              best_nll = f2;
              best_rho = x2;
            }
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + inv_phi * (hi - lo);
            f2 = eval_nll(x2);
          }
        }
        const double mid = 0.5 * (lo + hi);
        const double f_mid = eval_nll(mid);
        if (strictly_better(f_mid, best_nll)) {
          best_nll = f_mid;
          best_rho = mid;
        }
      }
      final_best_rho = std::min(kRhoMax, std::max(kRhoMin, best_rho));
      final_best_nll = best_nll;
    }
  }

  if (update_booster) {
    UNIQUE_LOCK(mutex_);
    boosting_->SetPGBMTreeCorrelation(final_best_rho);
    config_.pgbm_tree_correlation = final_best_rho;
  }
  *out_tree_correlation = final_best_rho;
  if (out_best_nll != nullptr) {
    *out_best_nll = final_best_nll;
  }
}

void Booster::PredictDenseRows(int start_iteration, int num_iteration, int predict_type,
                      const void** data, int data_type, int32_t nrow, int32_t ncol,
                      const Config& config, double* out_result, int64_t* out_len) const {
  CheckDensePredictInput(data_type, ncol);
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  const bool need_sanitize =
      (!predictor.is_composite() &&
       predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
      predictor.needs_zero_threshold_sanitize();
  const int n_threads = OMP_NUM_THREADS();
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  if (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr) {
    if (data_type == C_API_DTYPE_FLOAT32 && predictor.SupportsDenseFloat()) {
      if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
        std::vector<float> row_buf(static_cast<size_t>(num_feature));
        for (int32_t i = 0; i < nrow; ++i) {
          FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, reinterpret_cast<const float*>(data[i]), 1, ncol, 1, 0,
                                    row_buf.data());
          predictor.PredictDenseRowFloat(row_buf.data(),
                                         out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        }
      } else {
        OMP_INIT_EX();
        #pragma omp parallel num_threads(n_threads)
        {
          std::vector<float> row_buf(static_cast<size_t>(num_feature));
          #pragma omp for schedule(static)
          for (int32_t i = 0; i < nrow; ++i) {
            OMP_LOOP_EX_BEGIN();
            FillDenseEmbeddedRowFloat(ctr_pool, fp_pool, pool, reinterpret_cast<const float*>(data[i]), 1, ncol, 1, 0,
                                      row_buf.data());
            predictor.PredictDenseRowFloat(row_buf.data(),
                                           out_result + static_cast<size_t>(num_pred_in_one_row) * i);
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      }
      *out_len = num_pred_in_one_row * nrow;
      return;
    }
    if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
      std::vector<double> row_buf(static_cast<size_t>(num_feature));
      for (int32_t i = 0; i < nrow; ++i) {
        FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data[i], data_type, 1, ncol, 1, 0, need_sanitize, num_feature,
                                   row_buf.data());
        predictor.PredictDenseRow(row_buf.data(), out_result + static_cast<size_t>(num_pred_in_one_row) * i);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads)
      {
        std::vector<double> row_buf(static_cast<size_t>(num_feature));
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < nrow; ++i) {
          OMP_LOOP_EX_BEGIN();
          FillDenseEmbeddedRowDouble(ctr_pool, fp_pool, pool, data[i], data_type, 1, ncol, 1, 0, need_sanitize, num_feature,
                                     row_buf.data());
          predictor.PredictDenseRow(row_buf.data(), out_result + static_cast<size_t>(num_pred_in_one_row) * i);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    *out_len = num_pred_in_one_row * nrow;
    return;
  }
  const bool direct_f32 = (data_type == C_API_DTYPE_FLOAT32 && ncol >= num_feature &&
                           predictor.SupportsDenseFloat());
  if (direct_f32) {
    if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
      for (int32_t i = 0; i < nrow; ++i) {
        predictor.PredictDenseRowFloat(
            reinterpret_cast<const float*>(data[i]),
            out_result + static_cast<size_t>(num_pred_in_one_row) * i);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        predictor.PredictDenseRowFloat(
            reinterpret_cast<const float*>(data[i]),
            out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    *out_len = num_pred_in_one_row * nrow;
    return;
  }
  if (nrow <= 1 || n_threads <= 1 || (nrow < 16 && work < 4096)) {
    std::vector<double> row_buf;
    for (int32_t i = 0; i < nrow; ++i) {
      const double* row_ptr = PrepareDenseRow(
          data[i], data_type, 1, ncol, /*is_row_major=*/1, 0, num_feature, &row_buf, need_sanitize);
      predictor.PredictDenseRow(row_ptr, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(n_threads)
    {
      std::vector<double> row_buf;
      #pragma omp for schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        const double* row_ptr = PrepareDenseRow(
            data[i], data_type, 1, ncol, /*is_row_major=*/1, 0, num_feature, &row_buf, need_sanitize);
        predictor.PredictDenseRow(row_ptr, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  *out_len = num_pred_in_one_row * nrow;
}

Predictor Booster::CreatePredictor(int start_iteration, int num_iteration, int predict_type, int ncol, const Config& config) const {
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  bool is_predict_leaf = false;
  bool is_raw_score = false;
  bool predict_contrib = false;
  bool predict_interactions = false;
  if (predict_type == C_API_PREDICT_LEAF_INDEX) {
    is_predict_leaf = true;
  } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
    is_raw_score = true;
  } else if (predict_type == C_API_PREDICT_CONTRIB) {
    predict_contrib = true;
  } else if (predict_type == C_API_PREDICT_INTERACTIONS) {
    predict_interactions = true;
  } else {
    is_raw_score = false;
  }

  return Predictor(boosting_.get(), start_iteration, num_iteration, is_raw_score, is_predict_leaf, predict_contrib,
                   config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin,
                   predict_interactions);
}

#ifndef LGB_R_BUILD
void Booster::PredictArrow(int start_iteration, int num_iteration, int predict_type,
                  int32_t total_rows, const ArrowChunkedArray& chunked_array,
                  const Config& config, double* out_result, int64_t* out_len) const {
  std::vector<ArrowType> col_types;
  std::vector<ArrowChunkedArray::StructChunk> chunks;
  chunked_array.ExtractStructChunks(&col_types, &chunks);
  const int ncol = static_cast<int>(col_types.size());
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (total_rows <= 0) {
    *out_len = 0;
    return;
  }
  const int num_feature = predictor.num_feature();
  const EmbeddedCatCTRPool* ctr_pool = predictor.cat_ctr_pool();
  const EmbeddedFeaturePool* fp_pool = predictor.feature_pool();
  const EmbeddedObliquePool* pool = predictor.oblique_pool();
  const bool has_embed = (ctr_pool != nullptr || fp_pool != nullptr || pool != nullptr);
  const int copy_cols = has_embed ? predictor.expected_raw_features() : std::min<int>(ncol, num_feature);
  const int n_threads = OMP_NUM_THREADS();

  // Preserve Predictor's sparse-map memory bound when shape checks are disabled and a very wide
  // (>100K-feature) model receives a narrow Arrow table (<1% of features).
  if (!has_embed && num_feature > 100000 && static_cast<size_t>(ncol) < static_cast<size_t>(0.01 * num_feature) &&
      predict_type != C_API_PREDICT_CONTRIB && predict_type != C_API_PREDICT_INTERACTIONS) {
    auto pred_fun = predictor.GetPredictFunction();
    for (const auto& sc : chunks) {
      const int64_t chunk_len = sc.length;
      if (chunk_len <= 1 || n_threads <= 1) {
        std::vector<std::pair<int, double>> one_row;
        one_row.reserve(static_cast<size_t>(copy_cols));
        for (int64_t r = 0; r < chunk_len; ++r) {
          one_row.clear();
          for (int j = 0; j < copy_cols; ++j) {
            one_row.emplace_back(j, ReadArrowCell(col_types[static_cast<size_t>(j)],
                                                  sc.columns[static_cast<size_t>(j)], r));
          }
          pred_fun(one_row,
                   out_result + static_cast<size_t>(sc.row_offset + r) * static_cast<size_t>(num_pred_in_one_row));
        }
      } else {
        OMP_INIT_EX();
        #pragma omp parallel num_threads(n_threads)
        {
          std::vector<std::pair<int, double>> one_row;
          #pragma omp for schedule(static)
          for (int64_t r = 0; r < chunk_len; ++r) {
            OMP_LOOP_EX_BEGIN();
            one_row.clear();
            one_row.reserve(static_cast<size_t>(copy_cols));
            for (int j = 0; j < copy_cols; ++j) {
              one_row.emplace_back(j, ReadArrowCell(col_types[static_cast<size_t>(j)],
                                                    sc.columns[static_cast<size_t>(j)], r));
            }
            pred_fun(one_row,
                     out_result + static_cast<size_t>(sc.row_offset + r) * static_cast<size_t>(num_pred_in_one_row));
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      }
    }
    *out_len = num_pred_in_one_row * static_cast<int64_t>(total_rows);
    return;
  }

  constexpr int32_t kMaxArrowTileRows = 64;
  const int tile_stride = PaddedStageRowStride(num_feature);
  const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>(tile_stride)) * sizeof(double);
  int32_t tile_rows = std::max<int32_t>(
      1, std::min<int32_t>(kMaxArrowTileRows, static_cast<int32_t>((256u * 1024u) / row_bytes)));
  if (n_threads > 1 && static_cast<int64_t>(total_rows) < static_cast<int64_t>(tile_rows) * n_threads) {
    tile_rows = std::max<int32_t>(
        1, static_cast<int32_t>((static_cast<int64_t>(total_rows) + n_threads - 1) / n_threads));
  }

  // O(num_chunks) prefix sum of tile counts (avoids materializing O(nrow) task descriptors).
  std::vector<int64_t> chunk_tile_offsets(chunks.size() + 1, 0);
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    const int64_t n_tiles = (chunks[ci].length + tile_rows - 1) / tile_rows;
    chunk_tile_offsets[ci + 1] = chunk_tile_offsets[ci] + n_tiles;
  }
  const int64_t num_tasks = chunk_tile_offsets.back();
  const size_t tile_buf_elems = static_cast<size_t>(tile_rows) * static_cast<size_t>(tile_stride);
  // Match PredictDenseBatchInRange's batch eligibility (skip row_ptrs setup when it would fall back per-row).
  const bool use_dense_batch =
      predict_type == C_API_PREDICT_LEAF_INDEX ||
      ((predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE) &&
       !config.pred_early_stop);

  auto run_task = [&](int64_t ti, std::vector<double>* tile_buf) {
    if (tile_buf->empty()) {
      tile_buf->assign(tile_buf_elems, 0.0);
    }
    auto it = std::upper_bound(chunk_tile_offsets.begin(), chunk_tile_offsets.end(), ti);
    const size_t ci = static_cast<size_t>(std::distance(chunk_tile_offsets.begin(), it) - 1);
    const auto& sc = chunks[ci];
    const int64_t local_start = (ti - chunk_tile_offsets[ci]) * tile_rows;
    const int32_t count = static_cast<int32_t>(std::min<int64_t>(tile_rows, sc.length - local_start));
    const int64_t global_row = sc.row_offset + local_start;
    double* buf = tile_buf->data();
    for (int j = 0; j < copy_cols; ++j) {
      FillArrowColumnTile(col_types[static_cast<size_t>(j)], sc.columns[static_cast<size_t>(j)],
                          local_start, count, tile_stride, j, buf);
    }
    if (has_embed) {
      const bool arrow_sanitize = predictor.needs_zero_threshold_sanitize();
      for (int32_t r = 0; r < count; ++r) {
        double* row_ptr = buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride);
        if (ctr_pool != nullptr) {
          ctr_pool->ComputeCTRRow(row_ptr, row_ptr + ctr_pool->num_raw_features);
        }
        if (fp_pool != nullptr) {
          fp_pool->ComputeFeaturesRow(row_ptr, row_ptr + fp_pool->num_input_features);
        }
        if (pool != nullptr) {
          pool->ComputeProjectionsRow(row_ptr, row_ptr + pool->num_raw_features);
        }
        if (arrow_sanitize) {
          SanitizeDoubleRow(row_ptr, num_feature);
        }
      }
    }
    if (use_dense_batch && count >= 4) {
      const double* row_ptrs[kMaxArrowTileRows];
      for (int32_t r = 0; r < count; ++r) {
        row_ptrs[r] = buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride);
      }
      predictor.PredictDenseBatch(
          row_ptrs, count,
          out_result + static_cast<size_t>(global_row) * static_cast<size_t>(num_pred_in_one_row));
    } else {
      for (int32_t r = 0; r < count; ++r) {
        predictor.PredictDenseRow(
            buf + static_cast<size_t>(r) * static_cast<size_t>(tile_stride),
            out_result + static_cast<size_t>(global_row + r) * static_cast<size_t>(num_pred_in_one_row));
      }
    }
  };

  if (num_tasks <= 1 || n_threads <= 1) {
    std::vector<double> tile_buf;
    for (int64_t ti = 0; ti < num_tasks; ++ti) {
      run_task(ti, &tile_buf);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(n_threads)
    {
      std::vector<double> tile_buf;
      #pragma omp for schedule(static)
      for (int64_t ti = 0; ti < num_tasks; ++ti) {
        OMP_LOOP_EX_BEGIN();
        run_task(ti, &tile_buf);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  *out_len = num_pred_in_one_row * static_cast<int64_t>(total_rows);
}
#endif  // LGB_R_BUILD

void Booster::PredictColumnArrays(int start_iteration, int num_iteration, int predict_type,
                         int32_t nrow, const std::vector<ColumnArrayDesc>& cols,
                         const Config& config, double* out_result, int64_t* out_len) const {
  const int ncol = static_cast<int>(cols.size());
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  PredictColumnArraysWithPredictor(
      predictor, predict_type, nrow, cols.data(), ncol, config.pred_early_stop,
      predictor.needs_zero_threshold_sanitize(), OMP_NUM_THREADS(), out_result, out_len);
}

void Booster::PredictCSRSingleRow(int start_iteration, int num_iteration, int predict_type,
                         const void* indptr, int indptr_type, const int32_t* indices,
                         const void* data, int data_type, int32_t ncol,
                         const Config& config, double* out_result, int64_t* out_len) {
  CheckPredictType(predict_type);
  CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  static thread_local std::vector<double> tl_csr_buf;
  static thread_local std::unordered_map<int, double> tl_csr_map;
  // Covers the entire dense CSR threshold (<= 100,000 features = <= 800 KiB/thread) without reallocating.
  constexpr size_t kMaxRetainedTlsFeatures = 131072;
  struct TlsRetentionGuard {
    std::vector<double>* buf;
    std::unordered_map<int, double>* map;
    ~TlsRetentionGuard() {
      if (buf->capacity() > kMaxRetainedTlsFeatures) {
        std::vector<double>().swap(*buf);
      }
      if (map->bucket_count() > kMaxRetainedTlsFeatures) {
        std::unordered_map<int, double>().swap(*map);
      }
    }
  } tls_guard{&tl_csr_buf, &tl_csr_map};
  {
    SHARED_LOCK(mutex_);
    CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
    const auto& cached = single_row_predictor_[predict_type];
    if (cached != nullptr && cached->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
      PredictCSRRowDirect(cached->predictor(), indptr, indptr_type, indices, data, data_type, 0,
                          &tl_csr_buf, &tl_csr_map, out_result);
      *out_len = cached->num_pred_in_one_row;
      return;
    }
  }
  UNIQUE_LOCK(mutex_);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  auto& slot = single_row_predictor_[predict_type];
  if (slot == nullptr || !slot->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
    slot.reset(new SingleRowPredictorInner(predict_type, boosting_.get(), config, start_iteration, num_iteration));
  }
  PredictCSRRowDirect(slot->predictor(), indptr, indptr_type, indices, data, data_type, 0,
                      &tl_csr_buf, &tl_csr_map, out_result);
  *out_len = slot->num_pred_in_one_row;
}

void Booster::PredictCSR(int start_iteration, int num_iteration, int predict_type,
                int32_t nrow, int32_t ncol, const void* indptr, int indptr_type,
                const int32_t* indices, const void* data, int data_type,
                const Config& config, double* out_result, int64_t* out_len) const {
  CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  PredictCSRWithPredictor(
      predictor, nrow, indptr, indptr_type, indices, data, data_type,
      OMP_NUM_THREADS(), out_result, out_len);
}

void Booster::PredictCSC(int start_iteration, int num_iteration, int predict_type,
                int32_t nrow, int32_t ncol, const void* col_ptr, int col_ptr_type,
                const int32_t* row_indices, const void* data, int data_type,
                const Config& config, double* out_result, int64_t* out_len) const {
  CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const int num_feature = predictor.num_feature();
  const bool has_embed = predictor.has_embedded_transform();
  const int copy_cols =
      has_embed ? predictor.expected_raw_features() : std::max<int>(0, std::min<int>(ncol, num_feature));
  const int n_threads = static_cast<int>(std::min<int64_t>(OMP_NUM_THREADS(), nrow));
  std::vector<int64_t> csr_indptr;
  std::vector<int32_t> csr_indices;
  std::vector<double> csr_values;
  const bool preserve_tiny = has_embed || predictor.is_composite();
  TransposeCSCToCSR(col_ptr, col_ptr_type, row_indices, data, data_type, nrow, copy_cols,
                    OMP_NUM_THREADS(), preserve_tiny, &csr_indptr, &csr_indices, &csr_values);

  if (nrow <= 1 || n_threads <= 1) {
    std::vector<double> dense_buf;
    std::unordered_map<int, double> map_buf;
    for (int32_t i = 0; i < nrow; ++i) {
      PredictCSRRowTyped(&predictor, csr_indices.data(), csr_values.data(),
                         csr_indptr[static_cast<size_t>(i)], csr_indptr[static_cast<size_t>(i) + 1],
                         &dense_buf, &map_buf,
                         out_result + static_cast<size_t>(num_pred_in_one_row) * i);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(n_threads)
    {
      std::vector<double> dense_buf;
      std::unordered_map<int, double> map_buf;
      #pragma omp for schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        PredictCSRRowTyped(&predictor, csr_indices.data(), csr_values.data(),
                           csr_indptr[static_cast<size_t>(i)], csr_indptr[static_cast<size_t>(i) + 1],
                           &dense_buf, &map_buf,
                           out_result + static_cast<size_t>(num_pred_in_one_row) * i);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
}

void Booster::Predict(int start_iteration, int num_iteration, int predict_type, int nrow, int ncol,
             std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
             const Config& config,
             double* out_result, int64_t* out_len) const {
  SHARED_LOCK(mutex_);
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  bool is_predict_leaf = false;
  bool predict_contrib = false;
  bool predict_interactions = false;
  if (predict_type == C_API_PREDICT_LEAF_INDEX) {
    is_predict_leaf = true;
  } else if (predict_type == C_API_PREDICT_CONTRIB) {
    predict_contrib = true;
  } else if (predict_type == C_API_PREDICT_INTERACTIONS) {
    predict_interactions = true;
  }
  int64_t num_pred_in_one_row = boosting_->NumPredictOneRow64(
      start_iteration, num_iteration, is_predict_leaf, predict_contrib, predict_interactions);
  auto pred_fun = predictor.GetPredictFunction();
  const int n_threads = OMP_NUM_THREADS();
  if (nrow <= 1 || n_threads <= 1) {
    for (int i = 0; i < nrow; ++i) {
      auto one_row = get_row_fun(i);
      auto pred_wrt_ptr = out_result + static_cast<size_t>(num_pred_in_one_row) * i;
      pred_fun(one_row, pred_wrt_ptr);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      auto one_row = get_row_fun(i);
      auto pred_wrt_ptr = out_result + static_cast<size_t>(num_pred_in_one_row) * i;
      pred_fun(one_row, pred_wrt_ptr);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
  *out_len = CheckedMulI64(num_pred_in_one_row, static_cast<int64_t>(nrow), "Booster::Predict");
}

void Booster::PredictSparse(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                   std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                   const Config& config, int64_t* out_elements_size,
                   std::vector<std::vector<std::unordered_map<int, double>>>* agg_ptr,
                   int32_t** out_indices, void** out_data, int data_type,
                   bool* is_data_float32_ptr, int num_matrices) const {
  if (predict_type != C_API_PREDICT_CONTRIB) {
    Log::Fatal("Sparse output prediction only supports C_API_PREDICT_CONTRIB (got predict_type=%d).", predict_type);
  }
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  auto pred_sparse_fun = predictor.GetPredictSparseFunction();
  std::vector<std::vector<std::unordered_map<int, double>>>& agg = *agg_ptr;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t i = 0; i < nrow; ++i) {
    OMP_LOOP_EX_BEGIN();
    auto one_row = get_row_fun(i);
    agg[i] = std::vector<std::unordered_map<int, double>>(num_matrices);
    pred_sparse_fun(one_row, &agg[i]);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  // calculate the nonzero data and indices size
  int64_t elements_size = 0;
  for (int64_t i = 0; i < static_cast<int64_t>(agg.size()); ++i) {
    const auto& row_vector = agg[i];
    for (int j = 0; j < static_cast<int>(row_vector.size()); ++j) {
      elements_size += static_cast<int64_t>(row_vector[j].size());
    }
  }
  *out_elements_size = elements_size;
  *is_data_float32_ptr = false;
  // allocate data and indices arrays
  if (data_type == C_API_DTYPE_FLOAT32) {
    *out_data = new float[elements_size];
    *is_data_float32_ptr = true;
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    *out_data = new double[elements_size];
  } else {
    Log::Fatal("Unknown data type in PredictSparse");
    return;
  }
  *out_indices = new int32_t[elements_size];
}

void Booster::PredictSparseCSR(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                      std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                      const Config& config,
                      int64_t* out_len, void** out_indptr, int indptr_type,
                      int32_t** out_indices, void** out_data, int data_type) const {
  SHARED_LOCK(mutex_);
  // Get the number of trees per iteration (for multiclass scenario we output multiple sparse matrices)
  int num_matrices = boosting_->NumModelPerIteration();
  bool is_indptr_int32 = false;
  bool is_data_float32 = false;
  int64_t indptr_size = (nrow + 1) * num_matrices;
  if (indptr_type == C_API_DTYPE_INT32) {
    *out_indptr = new int32_t[indptr_size];
    is_indptr_int32 = true;
  } else if (indptr_type == C_API_DTYPE_INT64) {
    *out_indptr = new int64_t[indptr_size];
  } else {
    Log::Fatal("Unknown indptr type in PredictSparseCSR");
    return;
  }
  // aggregated per row feature contribution results
  std::vector<std::vector<std::unordered_map<int, double>>> agg(nrow);
  int64_t elements_size = 0;
  PredictSparse(start_iteration, num_iteration, predict_type, nrow, ncol, get_row_fun, config, &elements_size, &agg,
                out_indices, out_data, data_type, &is_data_float32, num_matrices);
  std::vector<int> row_sizes(num_matrices * nrow);
  std::vector<int64_t> row_matrix_offsets(num_matrices * nrow);
  std::vector<int64_t> matrix_offsets(num_matrices);
  int64_t row_vector_cnt = 0;
  for (int m = 0; m < num_matrices; ++m) {
    for (int64_t i = 0; i < static_cast<int64_t>(agg.size()); ++i) {
      const auto& row_vector = agg[i];
      auto row_vector_size = row_vector[m].size();
      // keep track of the row_vector sizes for parallelization
      row_sizes[row_vector_cnt] = static_cast<int>(row_vector_size);
      if (i == 0) {
        row_matrix_offsets[row_vector_cnt] = 0;
      } else {
        row_matrix_offsets[row_vector_cnt] = static_cast<int64_t>(row_sizes[row_vector_cnt - 1] + row_matrix_offsets[row_vector_cnt - 1]);
      }
      row_vector_cnt++;
    }
    if (m == 0) {
      matrix_offsets[m] = 0;
    }
    if (m + 1 < num_matrices) {
      // matrix m ends where its last row does; with no rows it is empty (there is no last row to read)
      const int64_t matrix_size =
          agg.empty() ? 0 : row_matrix_offsets[row_vector_cnt - 1] + row_sizes[row_vector_cnt - 1];
      matrix_offsets[m + 1] = matrix_offsets[m] + matrix_size;
    }
  }
  // copy vector results to output for each row
  int64_t indptr_index = 0;
  for (int m = 0; m < num_matrices; ++m) {
    if (is_indptr_int32) {
      (reinterpret_cast<int32_t*>(*out_indptr))[indptr_index] = 0;
    } else {
      (reinterpret_cast<int64_t*>(*out_indptr))[indptr_index] = 0;
    }
    indptr_index++;
    int64_t matrix_start_index = m * static_cast<int64_t>(agg.size());
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(agg.size()); ++i) {
      OMP_LOOP_EX_BEGIN();
      const auto& row_vector = agg[i];
      int64_t row_start_index = matrix_start_index + i;
      int64_t element_index = row_matrix_offsets[row_start_index] + matrix_offsets[m];
      int64_t indptr_loop_index = indptr_index + i;
      for (auto it = row_vector[m].begin(); it != row_vector[m].end(); ++it) {
        (*out_indices)[element_index] = it->first;
        if (is_data_float32) {
          (reinterpret_cast<float*>(*out_data))[element_index] = static_cast<float>(it->second);
        } else {
          (reinterpret_cast<double*>(*out_data))[element_index] = it->second;
        }
        element_index++;
      }
      int64_t indptr_value = row_matrix_offsets[row_start_index] + row_sizes[row_start_index];
      if (is_indptr_int32) {
        (reinterpret_cast<int32_t*>(*out_indptr))[indptr_loop_index] = static_cast<int32_t>(indptr_value);
      } else {
        (reinterpret_cast<int64_t*>(*out_indptr))[indptr_loop_index] = indptr_value;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    indptr_index += static_cast<int64_t>(agg.size());
  }
  out_len[0] = elements_size;
  out_len[1] = indptr_size;
}

void Booster::PredictSparseCSC(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                      std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                      const Config& config,
                      int64_t* out_len, void** out_col_ptr, int col_ptr_type,
                      int32_t** out_indices, void** out_data, int data_type) const {
  SHARED_LOCK(mutex_);
  // Get the number of trees per iteration (for multiclass scenario we output multiple sparse matrices)
  int num_matrices = boosting_->NumModelPerIteration();
  auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
  auto pred_sparse_fun = predictor.GetPredictSparseFunction();
  bool is_col_ptr_int32 = false;
  bool is_data_float32 = false;
  // one column per input feature plus the expected value, which sits at the model's feature count: with
  // predict_disable_shape_check the input may have fewer columns than the model, and the contributions of
  // the model's last features and the expected value were counted past the end of column_sizes
  int num_output_cols = std::max(ncol, boosting_->MaxFeatureIdx() + 1) + 1;
  int col_ptr_size = (num_output_cols + 1) * num_matrices;
  if (col_ptr_type == C_API_DTYPE_INT32) {
    *out_col_ptr = new int32_t[col_ptr_size];
    is_col_ptr_int32 = true;
  } else if (col_ptr_type == C_API_DTYPE_INT64) {
    *out_col_ptr = new int64_t[col_ptr_size];
  } else {
    Log::Fatal("Unknown col_ptr type in PredictSparseCSC");
    return;
  }
  // aggregated per row feature contribution results
  std::vector<std::vector<std::unordered_map<int, double>>> agg(nrow);
  int64_t elements_size = 0;
  PredictSparse(start_iteration, num_iteration, predict_type, nrow, ncol, get_row_fun, config, &elements_size, &agg,
                out_indices, out_data, data_type, &is_data_float32, num_matrices);
  // calculate number of elements per column to construct
  // the CSC matrix with random access
  std::vector<std::vector<int64_t>> column_sizes(num_matrices);
  for (int m = 0; m < num_matrices; ++m) {
    column_sizes[m] = std::vector<int64_t>(num_output_cols, 0);
    for (int64_t i = 0; i < static_cast<int64_t>(agg.size()); ++i) {
      const auto& row_vector = agg[i];
      for (auto it = row_vector[m].begin(); it != row_vector[m].end(); ++it) {
        column_sizes[m][it->first] += 1;
      }
    }
  }
  // keep track of column counts
  std::vector<std::vector<int64_t>> column_counts(num_matrices);
  // keep track of beginning index for each column
  std::vector<std::vector<int64_t>> column_start_indices(num_matrices);
  // keep track of beginning index for each matrix
  std::vector<int64_t> matrix_start_indices(num_matrices, 0);
  int col_ptr_index = 0;
  for (int m = 0; m < num_matrices; ++m) {
    int64_t col_ptr_value = 0;
    column_start_indices[m] = std::vector<int64_t>(num_output_cols, 0);
    column_counts[m] = std::vector<int64_t>(num_output_cols, 0);
    if (is_col_ptr_int32) {
      (reinterpret_cast<int32_t*>(*out_col_ptr))[col_ptr_index] = static_cast<int32_t>(col_ptr_value);
    } else {
      (reinterpret_cast<int64_t*>(*out_col_ptr))[col_ptr_index] = col_ptr_value;
    }
    col_ptr_index++;
    for (int64_t i = 1; i < static_cast<int64_t>(column_sizes[m].size()); ++i) {
      column_start_indices[m][i] = column_sizes[m][i - 1] + column_start_indices[m][i - 1];
      if (is_col_ptr_int32) {
        (reinterpret_cast<int32_t*>(*out_col_ptr))[col_ptr_index] = static_cast<int32_t>(column_start_indices[m][i]);
      } else {
        (reinterpret_cast<int64_t*>(*out_col_ptr))[col_ptr_index] = column_start_indices[m][i];
      }
      col_ptr_index++;
    }
    int64_t last_elem_index = static_cast<int64_t>(column_sizes[m].size()) - 1;
    int64_t last_column_start_index = column_start_indices[m][last_elem_index];
    int64_t last_column_size = column_sizes[m][last_elem_index];
    if (is_col_ptr_int32) {
      (reinterpret_cast<int32_t*>(*out_col_ptr))[col_ptr_index] = static_cast<int32_t>(last_column_start_index + last_column_size);
    } else {
      (reinterpret_cast<int64_t*>(*out_col_ptr))[col_ptr_index] = last_column_start_index + last_column_size;
    }
    if (m + 1 < num_matrices) {
      matrix_start_indices[m + 1] = matrix_start_indices[m] + last_column_start_index + last_column_size;
    }
    col_ptr_index++;
  }
  // Note: we parallelize across matrices instead of rows because of the column_counts[m][col_idx] increment inside the loop
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int m = 0; m < num_matrices; ++m) {
    OMP_LOOP_EX_BEGIN();
    for (int64_t i = 0; i < static_cast<int64_t>(agg.size()); ++i) {
      const auto& row_vector = agg[i];
      for (auto it = row_vector[m].begin(); it != row_vector[m].end(); ++it) {
        int64_t col_idx = it->first;
        int64_t element_index = column_start_indices[m][col_idx] +
          matrix_start_indices[m] +
          column_counts[m][col_idx];
        // store the row index
        (*out_indices)[element_index] = static_cast<int32_t>(i);
        // update column count
        column_counts[m][col_idx]++;
        if (is_data_float32) {
          (reinterpret_cast<float*>(*out_data))[element_index] = static_cast<float>(it->second);
        } else {
          (reinterpret_cast<double*>(*out_data))[element_index] = it->second;
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  out_len[0] = elements_size;
  out_len[1] = col_ptr_size;
}

void Booster::Predict(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
             int data_has_header, const Config& config,
             const char* result_filename) const {
  SHARED_LOCK(mutex_)
  CheckPredictType(predict_type);
  bool is_predict_leaf = false;
  bool is_raw_score = false;
  bool predict_contrib = false;
  bool predict_interactions = false;
  if (predict_type == C_API_PREDICT_LEAF_INDEX) {
    is_predict_leaf = true;
  } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
    is_raw_score = true;
  } else if (predict_type == C_API_PREDICT_CONTRIB) {
    predict_contrib = true;
  } else if (predict_type == C_API_PREDICT_INTERACTIONS) {
    predict_interactions = true;
  } else {
    is_raw_score = false;
  }
  Predictor predictor(boosting_.get(), start_iteration, num_iteration, is_raw_score, is_predict_leaf, predict_contrib,
                      config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin,
                      predict_interactions);
  bool bool_data_has_header = data_has_header > 0 ? true : false;
  predictor.Predict(data_filename, result_filename, bool_data_has_header, config.predict_disable_shape_check,
                    config.precise_float_parser);
}

void Booster::PredictToArray(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
                    int data_has_header, const Config& config, std::vector<double>* out_result,
                    int64_t* out_num_row) const {
  SHARED_LOCK(mutex_)
  CheckPredictType(predict_type);
  Predictor predictor(boosting_.get(), start_iteration, num_iteration, predict_type == C_API_PREDICT_RAW_SCORE,
                      predict_type == C_API_PREDICT_LEAF_INDEX, predict_type == C_API_PREDICT_CONTRIB,
                      config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin,
                      predict_type == C_API_PREDICT_INTERACTIONS);
  predictor.PredictToArray(data_filename, data_has_header > 0, config.predict_disable_shape_check,
                           config.precise_float_parser, out_result, out_num_row);
}

int64_t Booster::CalcNumPredict(int num_row, int predict_type, int start_iteration, int num_iteration) const {
  SHARED_LOCK(mutex_)
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration,
    predict_type == C_API_PREDICT_LEAF_INDEX, predict_type == C_API_PREDICT_CONTRIB,
    predict_type == C_API_PREDICT_INTERACTIONS);
  return CheckedMulI64(static_cast<int64_t>(num_row), per_row, "FLC_BoosterCalcNumPredict");
}

int64_t Booster::ContribToInput(const double* contrib, int64_t contrib_len, int64_t nrow, int start_iteration,
                                int num_iteration, const int32_t* column_sources, int32_t num_source_columns,
                                int64_t out_capacity, double* out) const {
  SHARED_LOCK(mutex_)
  if (nrow < 0) {
    Log::Fatal("FLC_BoosterContribToInput: nrow (%" PRId64 ") must not be negative", nrow);
  }
  const Boosting* boosting = boosting_.get();
  const auto* comp = dynamic_cast<const CompositeBoosting*>(boosting);
  const Boosting::PredictRange range = boosting->ResolvePredictRange(start_iteration, num_iteration, true);
  const int64_t num_outputs = boosting->NumModelPerIteration();
  const int64_t in_stride = static_cast<int64_t>(boosting->MaxFeatureIdx()) + 2;
  const int64_t out_stride = int64_t{1} + (column_sources == nullptr ? boosting->ExpectedInputNumFeatures() : num_source_columns);
  const int64_t in_len = CheckedMulI64(CheckedMulI64(num_outputs, in_stride, "FLC_BoosterContribToInput"), nrow,
                                       "FLC_BoosterContribToInput");
  const int64_t out_len = CheckedMulI64(CheckedMulI64(num_outputs, out_stride, "FLC_BoosterContribToInput"), nrow,
                                        "FLC_BoosterContribToInput");
  if (out == nullptr || nrow == 0) {
    return out_len;
  }
  CHECK_NOTNULL(contrib);
  if (out_capacity < out_len) {
    Log::Fatal("FLC_BoosterContribToInput: the result has %" PRId64 " values, out has room for %" PRId64, out_len,
               out_capacity);
  }
  if (contrib < out + out_len && out < contrib + in_len) {
    Log::Fatal("FLC_BoosterContribToInput: contrib and out must not overlap");
  }
  if (contrib_len != in_len) {
    Log::Fatal("FLC_BoosterContribToInput: got %" PRId64 " contributions, expected %" PRId64
               " (%" PRId64 " rows x %" PRId64 " outputs x %" PRId64 " values)",
               contrib_len, in_len, nrow, num_outputs, in_stride);
  }
  const InputContribMap to_input(boosting, column_sources, num_source_columns);
  double scale = 1.0;
  if (comp != nullptr) {
    if (comp->kind() == CompositeKind::kHybridAdditive) {
      scale = 1.0 / comp->temperature();
    }
  } else {
    const int divisor = boosting->DescribeOutputConversion(range).average_divisor;
    if (divisor > 1) {
      scale = 1.0 / static_cast<double>(divisor);
    }
  }
  std::fill(out, out + out_len, 0.0);
  const int64_t num_vectors = nrow * num_outputs;
  #pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
  for (int64_t i = 0; i < num_vectors; ++i) {
    to_input.AddFolded(contrib + i * in_stride, scale, out + i * out_stride);
  }
  return out_len;
}

namespace {
double SumSubBoostingMeanSplits(const Boosting* boosting, int start_iteration, int num_iteration) {
  const Boosting::PredictRange range = boosting->ResolvePredictRange(start_iteration, num_iteration, false);
  double splits = 0.0;
  for (const Tree* tree : boosting->TreesInRange(range).trees) {
    splits += tree->MeanSplitsPerRow();
  }
  return splits;
}

double ComputeMeanSplitsPerRow(const Boosting* boosting, int start_iteration, int num_iteration) {
  if (boosting->IsComposite()) {
    const auto* comp = dynamic_cast<const CompositeBoosting*>(boosting);
    if (comp == nullptr) {
      return 0.0;
    }
    (void)comp->ResolvePredictRange(start_iteration, num_iteration, false);
    double splits = 0.0;
    if (comp->primary_gbdt() != nullptr) {
      splits += SumSubBoostingMeanSplits(comp->primary_gbdt(), 0, -1);
    }
    if (comp->secondary_gbdt() != nullptr) {
      splits += SumSubBoostingMeanSplits(comp->secondary_gbdt(), 0, -1);
    }
    for (const auto& lt : comp->hybrid_log1p_terms()) {
      if (lt.weight != 0.0 && lt.booster != nullptr) {
        splits += SumSubBoostingMeanSplits(lt.booster.get(), 0, -1);
      }
    }
    for (const auto& st : comp->hybrid_signed_terms()) {
      if (st.weight != 0.0) {
        splits += SumSubBoostingMeanSplits(st.size.get(), 0, -1) + SumSubBoostingMeanSplits(st.direction.get(), 0, -1);
      }
    }
    const HybridRFFTerm* rff = comp->hybrid_rff_term();
    if (rff != nullptr && rff->weight != 0.0 && rff->model != nullptr) {
      // Approximate per-row RFF MAC work in equivalent tree-split units for CPU vs GPU auto-routing.
      const double rff_ops = static_cast<double>(rff->model->n_rff) *
                             static_cast<double>(std::max<int32_t>(1, rff->model->n_cols));
      splits += rff_ops / 64.0;
    }
    for (const auto& nt : comp->hybrid_neural_terms()) {
      if (nt.weight != 0.0 && nt.model != nullptr) {
        const double nt_ops = static_cast<double>(nt.model->folds.size()) *
                              static_cast<double>(std::max<int32_t>(1, nt.model->k_members)) *
                              static_cast<double>(std::max<int32_t>(1, nt.model->hidden_dim));
        splits += nt_ops / 4.0;
      }
    }
    return splits;
  }
  return SumSubBoostingMeanSplits(boosting, start_iteration, num_iteration);
}
}  // namespace

/*! \brief what FLC_BoosterCUDAPredictCostInputs reports (`what`: 1 the split nodes, 2 the device state) */
void Booster::CUDAPredictCostInputs(int start_iteration, int num_iteration, int gpu_device_id, int what, double* out) const {
  SHARED_LOCK(mutex_);
  out[0] = -1.0;
  out[1] = -1.0;
  out[2] = 0.0;
  if (what & 1) {
    out[0] = ComputeMeanSplitsPerRow(boosting_.get(), start_iteration, num_iteration);
  }
#ifdef USE_CUDA
  if (what & 2) {
    int usable = 0;
    FLC_HasCUDAPredictor(&usable);
    if (usable) {
      const int64_t free_bytes = CUDAPredictor::FreeDeviceBytes(gpu_device_id);
      out[1] = static_cast<double>(free_bytes);
      if (free_bytes >= 0) {
        out[2] = cuda_predictor_->HasForest(gpu_device_id) ? 1.0 : 0.0;
      }
    }
  }
#else
  (void)gpu_device_id;
#endif  // USE_CUDA
}

void Booster::ChoosePredictDevice(int64_t nrow, int32_t ncol, int in_itemsize, int predict_type,
                                  int start_iteration, int num_iteration, int gpu_device_id,
                                  int num_threads, int gpu_loaded_override, const double* cost_overrides,
                                  int* out_use_cuda, double* out_diagnostics) const {
  SHARED_LOCK(mutex_);
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterChoosePredictDevice: negative shape (%" PRId64 " rows, %d columns)", nrow, ncol);
  }
  if (in_itemsize != 4 && in_itemsize != 8) {
    Log::Fatal("FLC_BoosterChoosePredictDevice: in_itemsize (%d) must be 4 or 8", in_itemsize);
  }
  CheckPredictType(predict_type);
  CHECK_NOTNULL(out_use_cuda);

  const Falcata::AutoCudaCostParams cost = Falcata::AutoCudaCostParams::FromArrayOrDefault(cost_overrides);
  const int threads = Falcata::ResolveEffectiveCpuPredictThreads(num_threads);
  const bool loaded = (gpu_loaded_override >= 0)
                          ? (gpu_loaded_override != 0)
                          : Falcata::CudaPredictorLoadedTracker::Instance().IsLoaded(gpu_device_id);

  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  const bool is_inter = (predict_type == C_API_PREDICT_INTERACTIONS);
  const int64_t out_itemsize = is_leaf ? 4 : 8;
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, is_inter);
  const int64_t out_bytes_per_row = per_row * out_itemsize;
  const int32_t num_trees = boosting_->NumberOfTotalModel();

  Falcata::AutoCudaEstimate est;
  if (nrow == 0 || is_contrib || is_inter) {
    est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, 0.0, -1.0,
                                        num_trees, false, loaded, threads, cost);
    est.use_cuda = false;
    est.probe_stage = 0;
  } else {
    const double buf_bytes =
        static_cast<double>(nrow) * (static_cast<double>(ncol) * static_cast<double>(in_itemsize) +
                                     static_cast<double>(out_bytes_per_row));
    if (buf_bytes > cost.max_buffer_bytes) {
      // Stage 0: exceeds fixed buffer cap — decide CPU without touching trees or CUDA.
      est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, 0.0, -1.0,
                                          num_trees, false, loaded, threads, cost);
      est.probe_stage = 0;
    } else {
      // Stage 1: compute host split count and check best-case GPU (free=+inf, packed=true).
      const double splits = ComputeMeanSplitsPerRow(boosting_.get(), start_iteration, num_iteration);
      est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, splits,
                                          std::numeric_limits<double>::infinity(), num_trees, true,
                                          loaded, threads, cost);
      est.probe_stage = 1;
      if (est.use_cuda) {
        int usable = 0;
        FLC_HasCUDAPredictor(&usable);
        if (!usable) {
          est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, splits,
                                              -1.0, num_trees, false, loaded, threads, cost);
          est.probe_stage = 1;
        } else {
#ifdef USE_CUDA
          // Stage 2: query CUDA device free memory and packed-forest status.
          const int64_t free_bytes = CUDAPredictor::FreeDeviceBytes(gpu_device_id);
          const bool packed = (free_bytes >= 0) && cuda_predictor_->HasForest(gpu_device_id);
          est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, splits,
                                              static_cast<double>(free_bytes), num_trees, packed,
                                              loaded, threads, cost);
          est.probe_stage = 2;
#else
          est = Falcata::EvaluateAutoCudaCost(nrow, ncol, in_itemsize, out_bytes_per_row, splits,
                                              -1.0, num_trees, false, loaded, threads, cost);
          est.probe_stage = 1;
#endif  // USE_CUDA
        }
      }
    }
  }

  *out_use_cuda = est.use_cuda ? 1 : 0;
  if (out_diagnostics != nullptr) {
    out_diagnostics[0] = est.cpu_s;
    out_diagnostics[1] = est.cuda_s;
    out_diagnostics[2] = est.buffer_bytes;
    out_diagnostics[3] = est.free_device_bytes;
    out_diagnostics[4] = est.fits ? 1.0 : 0.0;
    out_diagnostics[5] = static_cast<double>(est.probe_stage);
  }
}

#ifdef USE_CUDA
namespace {

EarlyStopConfig BuildCUDAEarlyStopConfig(const Boosting* boosting, const Config& config, int predict_type) {
  EarlyStopConfig es;
  if (config.pred_early_stop && !boosting->NeedAccuratePrediction()) {
    CHECK_GT(config.pred_early_stop_freq, 0);
    CHECK_GE(config.pred_early_stop_margin, 0.0);
    if (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE) {
      es.mode = boosting->NumberOfClasses() == 1 ? EarlyStopConfig::kBinary : EarlyStopConfig::kMulticlass;
      es.round_period = config.pred_early_stop_freq;
      es.margin_threshold = config.pred_early_stop_margin;
    }
  }
  return es;
}

}  // namespace

/*!
* \brief Predict dense rows with the native CUDA predictor (normal, raw score or leaf index); the result equals
*        Predict's on the same rows (see CUDAPredictor)
*/
void Booster::PredictCUDA(int start_iteration, int num_iteration, const Config& config, CUDAPredictRequest request,
                 int64_t* out_len, CUDAPredictStats* stats) const {
  SHARED_LOCK(mutex_);
  CheckPredictType(request.predict_type);
  CheckPredictInputCols(boosting_.get(), request.num_col, config.predict_disable_shape_check);
  if (request.device_id < 0) {
    request.device_id = config.gpu_device_id;
  }
  request.early_stop = BuildCUDAEarlyStopConfig(boosting_.get(), config, request.predict_type);
  const bool is_leaf = request.predict_type == C_API_PREDICT_LEAF_INDEX;
  const bool is_contrib = request.predict_type == C_API_PREDICT_CONTRIB;
  const bool is_inter = request.predict_type == C_API_PREDICT_INTERACTIONS;
  // with contributions/interactions this also checks the model (vector leaves, a FALB model without counts)
  // and sets every tree's depth, as for the CPU predictor
  const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, is_contrib || is_inter);
  int64_t per_row =
      request.ordinal_mean
          ? 1
          : boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, is_inter);
  if (request.fold_contrib_to_input) {
    if (request.column_sources != nullptr && request.num_source_columns < 0) {
      Log::Fatal("FLC_BoosterPredictContribToInputForMatCUDA: num_source_columns (%d) must not be negative",
                 request.num_source_columns);
    }
    const int32_t out_cols = (request.column_sources == nullptr) ? boosting_->ExpectedInputNumFeatures()
                                                                 : request.num_source_columns;
    per_row = CheckedMulI64(static_cast<int64_t>(boosting_->NumModelPerIteration()),
                            static_cast<int64_t>(out_cols) + 1, "FLC_BoosterPredictContribToInputForMatCUDA");
  }
  const int64_t total_out = CheckedMulI64(per_row, request.num_row,
                                          request.fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForMatCUDA"
                                                                        : "FLC_BoosterPredictForMatCUDA");
  cuda_predictor_->Predict(boosting_.get(), range, request, stats);
  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(request.device_id, active_dev);
  *out_len = total_out;
}

void Booster::PredictCSRCUDA(int start_iteration, int num_iteration, const Config& config,
                             CUDACSRPredictRequest request, int64_t* out_len, CUDAPredictStats* stats) const {
  SHARED_LOCK(mutex_);
  CheckPredictType(request.predict_type);
  CheckPredictInputCols(boosting_.get(), request.num_col, config.predict_disable_shape_check);
  if (request.device_id < 0) {
    request.device_id = config.gpu_device_id;
  }
  request.early_stop = BuildCUDAEarlyStopConfig(boosting_.get(), config, request.predict_type);
  const bool is_leaf = request.predict_type == C_API_PREDICT_LEAF_INDEX;
  const bool is_contrib = request.predict_type == C_API_PREDICT_CONTRIB;
  const bool is_inter = request.predict_type == C_API_PREDICT_INTERACTIONS;
  const Boosting::PredictRange range =
      boosting_->ResolvePredictRange(start_iteration, num_iteration, is_contrib || is_inter);
  int64_t per_row =
      request.ordinal_mean
          ? 1
          : boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, is_inter);
  if (request.fold_contrib_to_input) {
    if (request.column_sources != nullptr && request.num_source_columns < 0) {
      Log::Fatal("FLC_BoosterPredictContribToInputForCSRCUDA: num_source_columns (%d) must not be negative",
                 request.num_source_columns);
    }
    const int32_t out_cols = (request.column_sources == nullptr) ? boosting_->ExpectedInputNumFeatures()
                                                                 : request.num_source_columns;
    per_row = CheckedMulI64(static_cast<int64_t>(boosting_->NumModelPerIteration()),
                            static_cast<int64_t>(out_cols) + 1, "FLC_BoosterPredictContribToInputForCSRCUDA");
  }
  const int64_t total_out = CheckedMulI64(per_row, request.num_row,
                                          request.fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForCSRCUDA"
                                                                        : "FLC_BoosterPredictForCSRCUDA");
  cuda_predictor_->PredictCSR(boosting_.get(), range, request, stats);
  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(request.device_id, active_dev);
  *out_len = total_out;
}

void Booster::PredictCSCCUDA(int start_iteration, int num_iteration, int predict_type,
                             int64_t nrow, int32_t ncol,
                             const void* col_ptr, int col_ptr_type, const int32_t* indices,
                             const void* data, int data_type, const Config& config,
                             bool deterministic, void* out_result, int64_t* out_len, CUDAPredictStats* stats,
                             bool ordinal_mean, bool fold_contrib_to_input, const int32_t* column_sources,
                             int32_t num_source_columns) const {
  SHARED_LOCK(mutex_);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  const bool is_inter = (predict_type == C_API_PREDICT_INTERACTIONS);
  const Boosting::PredictRange range =
      boosting_->ResolvePredictRange(start_iteration, num_iteration, is_contrib || is_inter);
  int64_t per_row =
      ordinal_mean ? 1 : boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, is_inter);
  if (fold_contrib_to_input) {
    if (column_sources != nullptr && num_source_columns < 0) {
      Log::Fatal("FLC_BoosterPredictContribToInputForCSCCUDA: num_source_columns (%d) must not be negative",
                 num_source_columns);
    }
    const int32_t out_cols = (column_sources == nullptr) ? boosting_->ExpectedInputNumFeatures() : num_source_columns;
    per_row = CheckedMulI64(static_cast<int64_t>(boosting_->NumModelPerIteration()),
                            static_cast<int64_t>(out_cols) + 1, "FLC_BoosterPredictContribToInputForCSCCUDA");
  }
  const int64_t total_out = CheckedMulI64(per_row, nrow,
                                          fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForCSCCUDA"
                                                                : "FLC_BoosterPredictForCSCCUDA");

  const int32_t nrow32 = CheckedRowCount(nrow, fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForCSCCUDA"
                                                                     : "FLC_BoosterPredictForCSCCUDA");
  const EmbeddedCatCTRPool* ctr = boosting_->IsComposite() ? nullptr : boosting_->GetCatCTRPool();
  const EmbeddedFeaturePool* fp = boosting_->IsComposite() ? nullptr : boosting_->GetFeaturePool();
  const EmbeddedObliquePool* ob = boosting_->IsComposite() ? nullptr : boosting_->GetObliquePool();
  const bool has_embed = (ctr != nullptr || fp != nullptr || ob != nullptr);
  const bool preserve_tiny = has_embed || !boosting_->NeedsZeroThresholdSanitize();
  int copy_cols = 0;
  if (boosting_->IsComposite()) {
    const auto* comp = dynamic_cast<const CompositeBoosting*>(boosting_.get());
    CHECK_NOTNULL(comp);
    copy_cols = std::max<int>(0, std::min<int>(ncol, comp->num_raw_features()));
  } else if (has_embed) {
    const int expected_embed =
        (ctr != nullptr) ? ctr->num_raw_features : ((fp != nullptr) ? fp->num_input_features : ob->num_raw_features);
    copy_cols = std::max<int>(0, std::min<int>(ncol, expected_embed));
  } else {
    copy_cols = std::max<int>(0, std::min<int>(ncol, boosting_->MaxFeatureIdx() + 1));
  }

  std::vector<int64_t> csr_indptr;
  std::vector<int32_t> csr_indices;
  std::vector<float> csr_vals_f32;
  std::vector<double> csr_vals_f64;
  if (nrow32 > 0) {
    if (data_type == C_API_DTYPE_FLOAT32) {
      if (col_ptr_type == C_API_DTYPE_INT32) {
        TransposeCSCToCSRTyped<int32_t, float, float>(
            reinterpret_cast<const int32_t*>(col_ptr), indices, reinterpret_cast<const float*>(data),
            nrow32, copy_cols, OMP_NUM_THREADS(), preserve_tiny, &csr_indptr, &csr_indices, &csr_vals_f32);
      } else {
        TransposeCSCToCSRTyped<int64_t, float, float>(
            reinterpret_cast<const int64_t*>(col_ptr), indices, reinterpret_cast<const float*>(data),
            nrow32, copy_cols, OMP_NUM_THREADS(), preserve_tiny, &csr_indptr, &csr_indices, &csr_vals_f32);
      }
    } else {
      TransposeCSCToCSR(col_ptr, col_ptr_type, indices, data, data_type, nrow32, copy_cols,
                        OMP_NUM_THREADS(), preserve_tiny, &csr_indptr, &csr_indices, &csr_vals_f64);
    }
  } else {
    csr_indptr.assign(1, 0);
  }

  CUDACSRPredictRequest req;
  req.indptr = csr_indptr.data();
  req.indptr_type = C_API_DTYPE_INT64;
  req.indices = csr_indices.empty() ? nullptr : csr_indices.data();
  req.data = (data_type == C_API_DTYPE_FLOAT32)
                 ? static_cast<const void*>(csr_vals_f32.empty() ? nullptr : csr_vals_f32.data())
                 : static_cast<const void*>(csr_vals_f64.empty() ? nullptr : csr_vals_f64.data());
  req.data_type = data_type;
  req.num_row = nrow32;
  req.num_col = ncol;
  req.nelem = static_cast<int64_t>(csr_indices.size());
  req.predict_type = predict_type;
  req.device_id = config.gpu_device_id;
  req.deterministic = deterministic;
  req.ordinal_mean = ordinal_mean;
  req.fold_contrib_to_input = fold_contrib_to_input;
  req.column_sources = column_sources;
  req.num_source_columns = num_source_columns;
  req.early_stop = BuildCUDAEarlyStopConfig(boosting_.get(), config, predict_type);
  req.out = out_result;

  cuda_predictor_->PredictCSR(boosting_.get(), range, req, stats);
  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);
  *out_len = total_out;
}

void Booster::PredictSparseOutputCUDA(int start_iteration, int num_iteration, int predict_type,
                                      int matrix_type, int64_t nrow, int32_t ncol,
                                      const void* indptr, int indptr_type, const int32_t* indices,
                                      const void* data, int data_type, int64_t nelem,
                                      const Config& config, bool deterministic,
                                      int64_t* out_len, void** out_indptr, int32_t** out_indices, void** out_data,
                                      CUDAPredictStats* stats) const {
  SHARED_LOCK(mutex_);
  if (predict_type != C_API_PREDICT_CONTRIB) {
    Log::Fatal("FLC_BoosterPredictSparseOutputCUDA: only C_API_PREDICT_CONTRIB is supported");
  }
  if (matrix_type != C_API_MATRIX_TYPE_CSR && matrix_type != C_API_MATRIX_TYPE_CSC) {
    Log::Fatal("Unknown matrix type in FLC_BoosterPredictSparseOutputCUDA");
  }
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, true);

  std::vector<int64_t> csr_indptr_vec;
  std::vector<int32_t> csr_indices_vec;
  std::vector<float> csr_vals_f32;
  std::vector<double> csr_vals_f64;

  CUDACSRPredictRequest req;
  if (matrix_type == C_API_MATRIX_TYPE_CSR) {
    req.indptr = indptr;
    req.indptr_type = indptr_type;
    req.indices = indices;
    req.data = data;
    req.data_type = data_type;
    req.num_row = nrow;
    req.num_col = ncol;
    req.nelem = nelem;
  } else {
    const int32_t nrow32 = CheckedRowCount(nrow, "FLC_BoosterPredictSparseOutputCUDA");
    const EmbeddedCatCTRPool* ctr = boosting_->IsComposite() ? nullptr : boosting_->GetCatCTRPool();
    const EmbeddedFeaturePool* fp = boosting_->IsComposite() ? nullptr : boosting_->GetFeaturePool();
    const EmbeddedObliquePool* ob = boosting_->IsComposite() ? nullptr : boosting_->GetObliquePool();
    const bool has_embed = (ctr != nullptr || fp != nullptr || ob != nullptr);
    const bool preserve_tiny = has_embed || !boosting_->NeedsZeroThresholdSanitize();
    int copy_cols = 0;
    if (has_embed) {
      const int expected_embed =
          (ctr != nullptr) ? ctr->num_raw_features : ((fp != nullptr) ? fp->num_input_features : ob->num_raw_features);
      copy_cols = std::max<int>(0, std::min<int>(ncol, expected_embed));
    } else {
      copy_cols = std::max<int>(0, std::min<int>(ncol, boosting_->MaxFeatureIdx() + 1));
    }
    if (nrow32 > 0) {
      if (data_type == C_API_DTYPE_FLOAT32) {
        if (indptr_type == C_API_DTYPE_INT32) {
          TransposeCSCToCSRTyped<int32_t, float, float>(
              reinterpret_cast<const int32_t*>(indptr), indices, reinterpret_cast<const float*>(data),
              nrow32, copy_cols, OMP_NUM_THREADS(), preserve_tiny, &csr_indptr_vec, &csr_indices_vec, &csr_vals_f32);
        } else {
          TransposeCSCToCSRTyped<int64_t, float, float>(
              reinterpret_cast<const int64_t*>(indptr), indices, reinterpret_cast<const float*>(data),
              nrow32, copy_cols, OMP_NUM_THREADS(), preserve_tiny, &csr_indptr_vec, &csr_indices_vec, &csr_vals_f32);
        }
      } else {
        TransposeCSCToCSR(indptr, indptr_type, indices, data, data_type, nrow32, copy_cols,
                          OMP_NUM_THREADS(), preserve_tiny, &csr_indptr_vec, &csr_indices_vec, &csr_vals_f64);
      }
    } else {
      csr_indptr_vec.assign(1, 0);
    }
    req.indptr = csr_indptr_vec.data();
    req.indptr_type = C_API_DTYPE_INT64;
    req.indices = csr_indices_vec.empty() ? nullptr : csr_indices_vec.data();
    req.data = (data_type == C_API_DTYPE_FLOAT32)
                   ? static_cast<const void*>(csr_vals_f32.empty() ? nullptr : csr_vals_f32.data())
                   : static_cast<const void*>(csr_vals_f64.empty() ? nullptr : csr_vals_f64.data());
    req.data_type = data_type;
    req.num_row = nrow32;
    req.num_col = ncol;
    req.nelem = static_cast<int64_t>(csr_indices_vec.size());
  }
  req.predict_type = C_API_PREDICT_CONTRIB;
  req.device_id = config.gpu_device_id;
  req.deterministic = deterministic;

  CUDASparseContribResult sparse_res;
  cuda_predictor_->PredictCSRSparseContrib(boosting_.get(), range, req, matrix_type == C_API_MATRIX_TYPE_CSC,
                                           &sparse_res, stats);

  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);

  const int64_t nnz = static_cast<int64_t>(sparse_res.indices.size());
  const int64_t indptr_size = static_cast<int64_t>(sparse_res.indptr.size());
  if (indptr_type == C_API_DTYPE_INT32 && nnz > std::numeric_limits<int32_t>::max()) {
    Log::Fatal("FLC_BoosterPredictSparseOutputCUDA: output nnz (%" PRId64 ") exceeds int32 indptr range", nnz);
  }

  std::unique_ptr<int32_t[]> owned_ip32;
  std::unique_ptr<int64_t[]> owned_ip64;
  if (indptr_type == C_API_DTYPE_INT32) {
    owned_ip32.reset(new int32_t[static_cast<size_t>(indptr_size)]);
    for (int64_t i = 0; i < indptr_size; ++i) {
      owned_ip32[static_cast<size_t>(i)] = static_cast<int32_t>(sparse_res.indptr[static_cast<size_t>(i)]);
    }
  } else {
    owned_ip64.reset(new int64_t[static_cast<size_t>(indptr_size)]);
    if (indptr_size > 0) {
      std::memcpy(owned_ip64.get(), sparse_res.indptr.data(), static_cast<size_t>(indptr_size) * sizeof(int64_t));
    }
  }

  std::unique_ptr<int32_t[]> owned_idx(new int32_t[static_cast<size_t>(nnz)]);
  if (nnz > 0) {
    std::memcpy(owned_idx.get(), sparse_res.indices.data(), static_cast<size_t>(nnz) * sizeof(int32_t));
  }

  std::unique_ptr<float[]> owned_f32;
  std::unique_ptr<double[]> owned_f64;
  if (data_type == C_API_DTYPE_FLOAT32) {
    owned_f32.reset(new float[static_cast<size_t>(nnz)]);
    for (int64_t i = 0; i < nnz; ++i) {
      owned_f32[static_cast<size_t>(i)] = static_cast<float>(sparse_res.data[static_cast<size_t>(i)]);
    }
  } else {
    owned_f64.reset(new double[static_cast<size_t>(nnz)]);
    if (nnz > 0) {
      std::memcpy(owned_f64.get(), sparse_res.data.data(), static_cast<size_t>(nnz) * sizeof(double));
    }
  }

  *out_indptr = (indptr_type == C_API_DTYPE_INT32)
                    ? static_cast<void*>(owned_ip32.release())
                    : static_cast<void*>(owned_ip64.release());
  *out_indices = owned_idx.release();
  *out_data = (data_type == C_API_DTYPE_FLOAT32)
                  ? static_cast<void*>(owned_f32.release())
                  : static_cast<void*>(owned_f64.release());
  out_len[0] = nnz;
  out_len[1] = indptr_size;
}

#ifndef LGB_R_BUILD
static CUDAArrowColType ToCUDAArrowColType(ArrowType t) {
  switch (t) {
    case ArrowType::INT8: return CUDAArrowColType::kInt8;
    case ArrowType::INT16: return CUDAArrowColType::kInt16;
    case ArrowType::INT32: return CUDAArrowColType::kInt32;
    case ArrowType::INT64: return CUDAArrowColType::kInt64;
    case ArrowType::UINT8: return CUDAArrowColType::kUInt8;
    case ArrowType::UINT16: return CUDAArrowColType::kUInt16;
    case ArrowType::UINT32: return CUDAArrowColType::kUInt32;
    case ArrowType::UINT64: return CUDAArrowColType::kUInt64;
    case ArrowType::FLOAT: return CUDAArrowColType::kFloat32;
    case ArrowType::DOUBLE: return CUDAArrowColType::kFloat64;
    case ArrowType::BOOL: return CUDAArrowColType::kBool;
    default:
      Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(t));
      return CUDAArrowColType::kFloat64;
  }
}

void Booster::PredictArrowCUDA(int start_iteration, int num_iteration, int predict_type,
                               const ArrowChunkedArray& chunked_array, const Config& config,
                               bool deterministic, void* out_result, int64_t* out_len,
                               CUDAPredictStats* stats, bool ordinal_mean, bool fold_contrib_to_input,
                               const int32_t* column_sources, int32_t num_source_columns) const {
  std::vector<ArrowType> col_types;
  std::vector<ArrowChunkedArray::StructChunk> chunks;
  chunked_array.ExtractStructChunks(&col_types, &chunks);
  const int32_t ncol = static_cast<int32_t>(col_types.size());
  const int64_t total_rows = chunked_array.get_length();
  if (total_rows < 0) {
    Log::Fatal("%s: negative row count (%" PRId64 ")",
               fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForArrowStreamCUDA"
                                     : "FLC_BoosterPredictForArrowStreamCUDA",
               total_rows);
  }

  SHARED_LOCK(mutex_);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  const bool is_inter = (predict_type == C_API_PREDICT_INTERACTIONS);
  const Boosting::PredictRange range =
      boosting_->ResolvePredictRange(start_iteration, num_iteration, is_contrib || is_inter);
  int64_t per_row =
      ordinal_mean ? 1 : boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, is_inter);
  if (fold_contrib_to_input) {
    if (column_sources != nullptr && num_source_columns < 0) {
      Log::Fatal("FLC_BoosterPredictContribToInputForArrowStreamCUDA: num_source_columns (%d) must not be negative",
                 num_source_columns);
    }
    const int32_t out_cols = (column_sources == nullptr) ? boosting_->ExpectedInputNumFeatures() : num_source_columns;
    per_row = CheckedMulI64(static_cast<int64_t>(boosting_->NumModelPerIteration()),
                            static_cast<int64_t>(out_cols) + 1, "FLC_BoosterPredictContribToInputForArrowStreamCUDA");
  }
  const int64_t total_out = CheckedMulI64(per_row, total_rows,
                                          fold_contrib_to_input ? "FLC_BoosterPredictContribToInputForArrowStreamCUDA"
                                                                : "FLC_BoosterPredictForArrowStreamCUDA");

  std::vector<CUDAArrowColType> cuda_col_types(col_types.size());
  for (size_t j = 0; j < col_types.size(); ++j) {
    cuda_col_types[j] = ToCUDAArrowColType(col_types[j]);
  }
  std::vector<CUDAArrowChunkInput> cuda_chunks;
  cuda_chunks.reserve(chunks.size());
  for (const auto& sc : chunks) {
    CUDAArrowChunkInput cc;
    cc.length = sc.length;
    cc.row_offset = sc.row_offset;
    cc.columns.resize(sc.columns.size());
    for (size_t j = 0; j < sc.columns.size(); ++j) {
      cc.columns[j].type = cuda_col_types[j];
      cc.columns[j].data = sc.columns[j].data;
      cc.columns[j].validity = sc.columns[j].validity;
      cc.columns[j].offset = sc.columns[j].offset;
    }
    cuda_chunks.push_back(std::move(cc));
  }

  CUDAArrowPredictRequest req;
  req.chunks = &cuda_chunks;
  req.total_rows = total_rows;
  req.num_col = ncol;
  req.predict_type = predict_type;
  req.device_id = config.gpu_device_id;
  req.deterministic = deterministic;
  req.ordinal_mean = ordinal_mean;
  req.fold_contrib_to_input = fold_contrib_to_input;
  req.column_sources = column_sources;
  req.num_source_columns = num_source_columns;
  req.early_stop = BuildCUDAEarlyStopConfig(boosting_.get(), config, predict_type);
  req.out = out_result;

  cuda_predictor_->PredictArrow(boosting_.get(), range, req, stats);
  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(req.device_id, active_dev);
  *out_len = total_out;
}
#endif  // LGB_R_BUILD

/*!
* \brief This booster's part of a batched CUDA prediction (FLC_BoostersPredictForMatCUDA), with PredictCUDA's checks;
*        the caller holds SharedLock() until the batch is done
*/
CUDAPredictJob Booster::CUDAJob(int start_iteration, int num_iteration, const Config& config, int predict_type,
                       const void* data, int64_t nrow, int32_t ncol, int64_t row_stride, int64_t col_stride,
                       void* out, int64_t* out_len) const {
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  CUDAPredictJob job;
  job.boosting = boosting_.get();
  job.predictor = cuda_predictor_.get();
  job.range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
  job.data = data;
  job.num_row = nrow;
  job.num_col = ncol;
  job.row_stride = row_stride;
  job.col_stride = col_stride;
  job.early_stop = BuildCUDAEarlyStopConfig(boosting_.get(), config, predict_type);
  job.out = out;
  *out_len = boosting_->NumPredictOneRow(start_iteration, num_iteration, false, false) * nrow;
  return job;
}
#endif  // USE_CUDA

std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>> Booster::SharedLock() const {
  return std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>>(
      new yamc::shared_lock<yamc::alternate::shared_mutex>(&mutex_));
}

void Booster::ChoosePredictDeviceMetal(int64_t nrow, int32_t ncol, int in_itemsize, int predict_type,
                                       int start_iteration, int num_iteration,
                                       int* out_use_metal) const {
  SHARED_LOCK(mutex_);
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterChoosePredictDeviceMetal: negative shape (%" PRId64 " rows, %d columns)", nrow, ncol);
  }
  if (in_itemsize != 4 && in_itemsize != 8) {
    Log::Fatal("FLC_BoosterChoosePredictDeviceMetal: in_itemsize (%d) must be 4 or 8", in_itemsize);
  }
  CheckPredictType(predict_type);
  CHECK_NOTNULL(out_use_metal);
  *out_use_metal = 0;
#ifndef USE_METAL
  (void)start_iteration;
  (void)num_iteration;
  return;
#else
  if (nrow <= 0 || ncol <= 0) {
    return;
  }
  if (predict_type != C_API_PREDICT_NORMAL &&
      predict_type != C_API_PREDICT_RAW_SCORE &&
      predict_type != C_API_PREDICT_LEAF_INDEX &&
      predict_type != C_API_PREDICT_CONTRIB) {
    return;
  }
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  int64_t n_trees = 0;
  int model_k = 1;
  int model_feat = std::max(0, boosting_->MaxFeatureIdx() + 1);
  if (gbdt != nullptr) {
    if (gbdt->IsLinear() || gbdt->LeafValueDim() < 1 ||
        gbdt->GetCatCTRPool() != nullptr || gbdt->GetFeaturePool() != nullptr ||
        gbdt->GetObliquePool() != nullptr) {
      return;
    }
    const int total = gbdt->GetCurrentIteration();
    const int clamped_start = std::max(0, start_iteration);
    const int remaining = std::max(0, total - clamped_start);
    const int n_iter = (num_iteration > 0) ? std::min(num_iteration, remaining) : remaining;
    model_k = gbdt->NumModelPerIteration();
    n_trees = static_cast<int64_t>(model_k) * static_cast<int64_t>(n_iter);
  } else if (const auto* comp = dynamic_cast<const CompositeBoosting*>(boosting_.get())) {
    if (predict_type == C_API_PREDICT_LEAF_INDEX || predict_type == C_API_PREDICT_CONTRIB) {
      return;
    }
    auto count_sub = [](const GBDT* sub) -> int64_t {
      if (sub == nullptr || sub->IsLinear() || sub->LeafValueDim() != 1 ||
          sub->GetCatCTRPool() != nullptr || sub->GetFeaturePool() != nullptr ||
          sub->GetObliquePool() != nullptr) {
        return 0;
      }
      return static_cast<int64_t>(sub->NumModelPerIteration()) * static_cast<int64_t>(sub->GetCurrentIteration());
    };
    n_trees += count_sub(comp->primary_gbdt());
    n_trees += count_sub(comp->secondary_gbdt());
    for (const auto& lt : comp->hybrid_log1p_terms()) {
      if (lt.weight != 0.0) {
        n_trees += count_sub(lt.booster.get());
      }
    }
    for (const auto& st : comp->hybrid_signed_terms()) {
      if (st.weight != 0.0) {
        n_trees += count_sub(st.size.get()) + count_sub(st.direction.get());
      }
    }
  } else {
    return;
  }
  if (n_trees <= 0) {
    return;
  }
  const double work = static_cast<double>(nrow) * static_cast<double>(n_trees);
  if (predict_type == C_API_PREDICT_CONTRIB) {
    if (gbdt == nullptr || gbdt->LeafValueDim() > 1) {
      return;
    }
    if (work < 2000.0) {
      return;
    }
    const double input_bytes =
        static_cast<double>(nrow) * static_cast<double>(ncol) * static_cast<double>(in_itemsize);
    const double output_bytes = static_cast<double>(nrow) * static_cast<double>(model_k) *
                                static_cast<double>(model_feat + 1) * static_cast<double>(sizeof(double));
    // Apple Silicon UMA (~150 GB/s shared memory bandwidth) + lockstep TreeSHAP kernels.
    const double metal_est_s = 0.0004 + (input_bytes + output_bytes) / 150e9 + work * 2.0e-9;
    const double cpu_est_s = work * 100.0e-9;
    if (metal_est_s * 1.3 >= cpu_est_s) {
      return;
    }
    *out_use_metal = Falcata::MetalPredictor::IsAvailable() ? 1 : 0;
    return;
  }
  if (work < 50000.0) {
    return;
  }
  const double input_bytes = static_cast<double>(nrow) * static_cast<double>(ncol) * static_cast<double>(in_itemsize);
  // Apple Silicon UMA: ~150 GB/s shared memory bandwidth (zero PCIe copy), ~0.35 ms CB overhead.
  const double metal_est_s = 0.00035 + input_bytes / 150e9 + work * 0.04e-9;
  const double cpu_est_s = work * 0.65e-9;
  if (metal_est_s * 1.3 >= cpu_est_s) {
    return;
  }
  *out_use_metal = Falcata::MetalPredictor::IsAvailable() ? 1 : 0;
#endif  // USE_METAL
}

#ifdef USE_METAL
namespace {

MetalEarlyStopConfig BuildMetalEarlyStopConfig(const Boosting* boosting, const Config& config, int predict_type) {
  MetalEarlyStopConfig es;
  if (config.pred_early_stop && !boosting->NeedAccuratePrediction()) {
    CHECK_GT(config.pred_early_stop_freq, 0);
    CHECK_GE(config.pred_early_stop_margin, 0.0);
    if (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE) {
      es.mode = (boosting->NumberOfClasses() == 1) ? 1 : 2;
      es.round_period = config.pred_early_stop_freq;
      es.margin_threshold = config.pred_early_stop_margin;
    }
  }
  return es;
}

}  // namespace

void Booster::PredictMetalUnlocked(int start_iteration, int num_iteration, int predict_type,
                                   const void* data, int data_type, int32_t nrow, int32_t ncol,
                                   int is_row_major, const Config& config, double* out_result,
                                   int64_t* out_len, MetalPredictStats* out_stats) const {
  auto record_cpu = [&](int64_t rows, const char* reason) {
    if (out_stats != nullptr) {
      out_stats->cpu_rows += rows;
      if (out_stats->fallback_reason.empty() && reason != nullptr) {
        out_stats->fallback_reason = reason;
      }
    }
  };
  CheckDensePredictInput(data_type, ncol);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  if (const auto* comp = dynamic_cast<const CompositeBoosting*>(boosting_.get())) {
    if ((predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
        (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64)) {
      PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                              nrow, ncol, is_row_major, config, out_result, out_len);
      record_cpu(nrow, "composite_unsupported_predict_type_or_dtype");
      return;
    }
    if (out_result == nullptr) {
      Log::Fatal("FLC_BoosterPredictForMatMetal: out_result cannot be null");
    }
    (void)comp->ResolvePredictRange(start_iteration, num_iteration, false);
    const bool is_raw_score = (predict_type == C_API_PREDICT_RAW_SCORE);
    const int C = comp->NumberOfClasses();
    const int num_raw_feat = comp->MaxFeatureIdx() + 1;
    const MetalEarlyStopConfig no_es;
    const size_t elem_bytes = (data_type == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
    int64_t comp_metal_rows = 0;
    int64_t comp_cpu_rows = 0;
    std::string comp_fallback_reason;

    int32_t chunk_sub_gbdt_calls = 0;
    int64_t chunk_min_metal = 0;
    bool chunk_any_cpu_sub = false;
    std::string chunk_fallback_reason;

    auto eval_sub_gbdt = [&](const GBDT* sub, const void* in_data, int in_dtype, int32_t in_nrow,
                             int32_t in_ncol, int in_rm, int sub_n_feat, bool det_flag, double* dst) {
      if (sub->GetCatCTRPool() == nullptr && sub->GetFeaturePool() == nullptr &&
          sub->GetObliquePool() == nullptr && !sub->IsLinear() && sub->LeafValueDim() == 1 &&
          in_ncol >= (sub->MaxFeatureIdx() + 1) && MetalPredictor::IsAvailable()) {
        MetalPredictor* mp = nullptr;
        {
          std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
          auto& slot = metal_sub_predictors_[sub];
          if (slot == nullptr) {
            slot.reset(new MetalPredictor(sub));
          }
          mp = slot.get();
        }
        if (mp != nullptr && mp->CanPredict(C_API_PREDICT_RAW_SCORE, -1)) {
          MetalPredictStats sub_stats;
          mp->Predict(in_data, in_dtype, in_nrow, in_ncol, in_rm, C_API_PREDICT_RAW_SCORE, 0, -1,
                      det_flag, no_es, dst, &sub_stats);
          if (chunk_sub_gbdt_calls == 0) {
            chunk_min_metal = sub_stats.metal_rows;
          } else {
            chunk_min_metal = std::min(chunk_min_metal, sub_stats.metal_rows);
          }
          ++chunk_sub_gbdt_calls;
          if (sub_stats.cpu_rows > 0) {
            if (chunk_fallback_reason.empty()) chunk_fallback_reason = sub_stats.fallback_reason;
          }
          return;
        }
      }
      chunk_any_cpu_sub = true;
      if (chunk_fallback_reason.empty()) {
        chunk_fallback_reason = "composite_sub_gbdt_cpu_fallback";
      }
      const int sub_c = sub->NumModelPerIteration();
      const int copy_cols = std::min(in_ncol, sub_n_feat);
      constexpr int32_t kChunk = 256;
      const int n_threads = std::max(1, OMP_NUM_THREADS());
      const int32_t nblocks = (in_nrow + kChunk - 1) / kChunk;
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads) if (n_threads > 1 && nblocks > 1)
      {
        std::vector<double> stage(static_cast<size_t>(kChunk) * static_cast<size_t>(std::max(1, sub_n_feat)), 0.0);
        const double* row_ptrs[kChunk];
        #pragma omp for schedule(static)
        for (int32_t b = 0; b < nblocks; ++b) {
          OMP_LOOP_EX_BEGIN();
          const int32_t r0 = b * kChunk;
          const int32_t nr = std::min(kChunk, in_nrow - r0);
          for (int32_t r = 0; r < nr; ++r) {
            double* row_dst = stage.data() + static_cast<size_t>(r) * static_cast<size_t>(std::max(1, sub_n_feat));
            const size_t gr = static_cast<size_t>(r0 + r);
            if (in_rm != 0) {
              if (in_dtype == C_API_DTYPE_FLOAT32) {
                const float* src = reinterpret_cast<const float*>(in_data) + gr * static_cast<size_t>(in_ncol);
                for (int c = 0; c < copy_cols; ++c) row_dst[c] = static_cast<double>(src[c]);
              } else {
                const double* src = reinterpret_cast<const double*>(in_data) + gr * static_cast<size_t>(in_ncol);
                for (int c = 0; c < copy_cols; ++c) row_dst[c] = src[c];
              }
            } else {
              if (in_dtype == C_API_DTYPE_FLOAT32) {
                const float* src = reinterpret_cast<const float*>(in_data);
                for (int c = 0; c < copy_cols; ++c) {
                  row_dst[c] = static_cast<double>(src[static_cast<size_t>(c) * static_cast<size_t>(in_nrow) + gr]);
                }
              } else {
                const double* src = reinterpret_cast<const double*>(in_data);
                for (int c = 0; c < copy_cols; ++c) {
                  row_dst[c] = src[static_cast<size_t>(c) * static_cast<size_t>(in_nrow) + gr];
                }
              }
            }
            for (int c = copy_cols; c < sub_n_feat; ++c) row_dst[c] = 0.0;
            row_ptrs[r] = row_dst;
          }
          CompositeBoosting::EvalGBDTOnRawBatch(
              *sub, row_ptrs, nr, sub_n_feat,
              dst + static_cast<size_t>(r0) * static_cast<size_t>(sub_c));
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    };

    // Bound scratch buffers to ~64k rows per chunk so huge batches (e.g. 1M rows x 64 families)
    // stay within a few MB while saturating Apple Silicon GPU cores.
    constexpr int32_t kCompChunk = 65536;
    std::vector<uint8_t> col_chunk_rm;
    std::vector<double> sec_buf;
    std::vector<double> fam_buf;
    std::vector<float> meta_buf;
    std::vector<double> z_l1_buf;
    std::vector<double> delta_buf;

    for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += kCompChunk) {
      const int32_t nr = static_cast<int32_t>(std::min<int64_t>(kCompChunk, static_cast<int64_t>(nrow) - r0));
      chunk_sub_gbdt_calls = 0;
      chunk_min_metal = 0;
      chunk_any_cpu_sub = false;
      chunk_fallback_reason.clear();
      const size_t chunk_elems = static_cast<size_t>(nr) * static_cast<size_t>(C);
      double* out_chunk = out_result + static_cast<size_t>(r0) * static_cast<size_t>(C);
      const void* chunk_data = nullptr;
      int chunk_rm = 1;
      if (is_row_major != 0) {
        chunk_data = static_cast<const uint8_t*>(data) + static_cast<size_t>(r0) * static_cast<size_t>(ncol) * elem_bytes;
        chunk_rm = 1;
      } else if (nrow <= kCompChunk) {
        chunk_data = data;
        chunk_rm = 0;
      } else {
        col_chunk_rm.resize(static_cast<size_t>(nr) * static_cast<size_t>(ncol) * elem_bytes);
        if (data_type == C_API_DTYPE_FLOAT32) {
          const float* src = reinterpret_cast<const float*>(data);
          float* dst = reinterpret_cast<float*>(col_chunk_rm.data());
          for (int32_t c = 0; c < ncol; ++c) {
            const float* col = src + static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t r = 0; r < nr; ++r) {
              dst[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)] = col[r];
            }
          }
        } else {
          const double* src = reinterpret_cast<const double*>(data);
          double* dst = reinterpret_cast<double*>(col_chunk_rm.data());
          for (int32_t c = 0; c < ncol; ++c) {
            const double* col = src + static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r0);
            for (int32_t r = 0; r < nr; ++r) {
              dst[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)] = col[r];
            }
          }
        }
        chunk_data = col_chunk_rm.data();
        chunk_rm = 1;
      }

      auto read_raw_val = [&](int32_t r, int32_t c) -> double {
        if (c < 0 || c >= ncol) return 0.0;
        const size_t idx = (chunk_rm != 0)
                               ? (static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c))
                               : (static_cast<size_t>(c) * static_cast<size_t>(nr) + static_cast<size_t>(r));
        return (data_type == C_API_DTYPE_FLOAT32) ? static_cast<double>(reinterpret_cast<const float*>(chunk_data)[idx])
                                                  : reinterpret_cast<const double*>(chunk_data)[idx];
      };

      if (comp->kind() == CompositeKind::kAdditiveResidual) {
        if (comp->primary_gbdt() != nullptr) {
          eval_sub_gbdt(comp->primary_gbdt(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, out_chunk);
        } else {
          std::fill(out_chunk, out_chunk + chunk_elems, comp->fallback_intercept());
        }
        sec_buf.resize(chunk_elems);
        eval_sub_gbdt(comp->secondary_gbdt(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                      config.deterministic, sec_buf.data());
        const bool has_clip = comp->has_clip_bounds();
        const double lo = comp->clip_lo();
        const double hi = comp->clip_hi();
        for (size_t i = 0; i < chunk_elems; ++i) {
          double v = sec_buf[i];
          if (has_clip) {
            if (v < lo) v = lo;
            if (v > hi) v = hi;
          }
          out_chunk[i] += v;
        }
      } else if (comp->kind() == CompositeKind::kL2ResidualStack) {
        const auto& weights = comp->l2_weights();
        const auto& top_cols = comp->l2_top_col_indices();
        const int K = static_cast<int>(weights.size());
        const int l2_width = 5 + K + static_cast<int>(top_cols.size());
        fam_buf.resize(static_cast<size_t>(nr) * static_cast<size_t>(K));
        // Always compute L1 margins deterministically because they feed split features of L2 trees.
        eval_sub_gbdt(comp->primary_gbdt(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                      /*det_flag=*/true, fam_buf.data());

        bool all_top_cols_in_bounds = true;
        for (int32_t tc : top_cols) {
          if (tc < 0 || tc >= ncol) {
            all_top_cols_in_bounds = false;
            break;
          }
        }
        meta_buf.resize(static_cast<size_t>(nr) * static_cast<size_t>(l2_width));
        z_l1_buf.resize(static_cast<size_t>(nr));
        const double l2_ic = comp->l2_intercept();
        const double sscale = comp->sig_scale();
        const int n_threads = std::max(1, OMP_NUM_THREADS());
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 1024)
        for (int32_t r = 0; r < nr; ++r) {
          OMP_LOOP_EX_BEGIN();
          const double* fraw = fam_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
          float* mrow = meta_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
          if (chunk_rm != 0 && all_top_cols_in_bounds) {
            if (data_type == C_API_DTYPE_FLOAT32) {
              const float* raw_row = reinterpret_cast<const float*>(chunk_data) + static_cast<size_t>(r) * ncol;
              z_l1_buf[static_cast<size_t>(r)] = CompositeBoosting::ComputeL2Row<float, float>(
                  fraw, weights.data(), K, l2_ic, sscale, raw_row, top_cols, mrow);
            } else {
              const double* raw_row = reinterpret_cast<const double*>(chunk_data) + static_cast<size_t>(r) * ncol;
              z_l1_buf[static_cast<size_t>(r)] = CompositeBoosting::ComputeL2Row<float, double>(
                  fraw, weights.data(), K, l2_ic, sscale, raw_row, top_cols, mrow);
            }
          } else {
            std::vector<double> gather_raw(top_cols.size());
            for (size_t j = 0; j < top_cols.size(); ++j) {
              gather_raw[j] = read_raw_val(r, top_cols[j]);
            }
            z_l1_buf[static_cast<size_t>(r)] = CompositeBoosting::ComputeL2RowCore<float, double>(
                fraw, weights.data(), K, l2_ic, sscale, 0.0, gather_raw.data(), nullptr,
                static_cast<int>(gather_raw.size()), mrow);
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();

        delta_buf.resize(static_cast<size_t>(nr));
        eval_sub_gbdt(comp->secondary_gbdt(), meta_buf.data(), C_API_DTYPE_FLOAT32, nr, l2_width, 1,
                      l2_width, config.deterministic, delta_buf.data());
        for (int32_t r = 0; r < nr; ++r) {
          const double z_l1 = z_l1_buf[static_cast<size_t>(r)];
          const double base_margin = (sscale != 1.0) ? (z_l1 / sscale) : z_l1;
          out_chunk[r] = base_margin + delta_buf[static_cast<size_t>(r)];
        }
      } else {
        // kHybridAdditive
        sec_buf.resize(chunk_elems);
        bool has_acc = false;
        if (comp->primary_gbdt() != nullptr) {
          eval_sub_gbdt(comp->primary_gbdt(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, out_chunk);
          has_acc = true;
        }
        if (comp->secondary_gbdt() != nullptr) {
          eval_sub_gbdt(comp->secondary_gbdt(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, sec_buf.data());
          const bool has_clip = comp->has_clip_bounds();
          const double lo = comp->clip_lo();
          const double hi = comp->clip_hi();
          const double lw = comp->linear_weight();
          for (size_t i = 0; i < chunk_elems; ++i) {
            double v = sec_buf[i];
            if (has_clip) {
              if (v < lo) v = lo;
              if (v > hi) v = hi;
            }
            const double term = (lw == 1.0) ? v : (lw * v);
            out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
          }
          has_acc = true;
        }
        for (const auto& lt : comp->hybrid_log1p_terms()) {
          if (lt.weight == 0.0) continue;
          eval_sub_gbdt(lt.booster.get(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, sec_buf.data());
          for (int32_t r = 0; r < nr; ++r) {
            double z = sec_buf[static_cast<size_t>(r)];
            if (z < lt.z_lo) z = lt.z_lo;
            if (z > lt.z_hi) z = lt.z_hi;
            const double y_inv = lt.weight * (std::exp(z) * lt.smearing - 1.0);
            out_chunk[r] = has_acc ? (out_chunk[r] + y_inv) : y_inv;
          }
          has_acc = true;
        }
        for (const auto& st : comp->hybrid_signed_terms()) {
          if (st.weight == 0.0) continue;
          const int pairs = st.size->NumberOfClasses();
          const size_t n_vals = static_cast<size_t>(nr) * static_cast<size_t>(pairs);
          std::vector<double> size_out(n_vals);
          std::vector<double> direction_out(n_vals);
          eval_sub_gbdt(st.size.get(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, size_out.data());
          eval_sub_gbdt(st.direction.get(), chunk_data, data_type, nr, ncol, chunk_rm, num_raw_feat,
                        config.deterministic, direction_out.data());
          AddSignedMagnitudeTerm(size_out.data(), direction_out.data(), nr, pairs, st.weight, st.magnitude_cap, has_acc,
                                 out_chunk);
          has_acc = true;
        }
        const int inner_threads = (nr >= 64) ? 0 : 1;
        if (comp->hybrid_rff_term() != nullptr && comp->hybrid_rff_term()->weight != 0.0) {
          chunk_any_cpu_sub = true;
          if (chunk_fallback_reason.empty()) {
            chunk_fallback_reason = "composite_cpu_rff_submodel";
          }
          const auto& rff = *comp->hybrid_rff_term();
          const int32_t d_rff = rff.model->n_cols;
          std::vector<float> f32_x(static_cast<size_t>(nr) * static_cast<size_t>(d_rff));
          for (int32_t r = 0; r < nr; ++r) {
            float* dst = f32_x.data() + static_cast<size_t>(r) * static_cast<size_t>(d_rff);
            for (int32_t j = 0; j < d_rff; ++j) {
              dst[j] = static_cast<float>(read_raw_val(r, rff.col_indices[static_cast<size_t>(j)]));
            }
          }
          rff.model->PredictRaw(f32_x.data(), nr, inner_threads, sec_buf.data());
          const double rw = rff.weight;
          for (size_t i = 0; i < chunk_elems; ++i) {
            const double term = rw * sec_buf[i];
            out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
          }
          has_acc = true;
        }
        for (const auto& nt : comp->hybrid_neural_terms()) {
          if (nt.weight == 0.0) continue;
          chunk_any_cpu_sub = true;
          if (chunk_fallback_reason.empty()) {
            chunk_fallback_reason = "composite_cpu_neural_submodel";
          }
          const int32_t n_num = nt.model->n_num;
          const int32_t n_cat = nt.model->n_cat;
          std::vector<float> f32_x;
          std::vector<int32_t> i32_cat;
          const float* x_num_ptr = nullptr;
          const int32_t* x_cat_ptr = nullptr;
          if (n_num > 0) {
            f32_x.resize(static_cast<size_t>(nr) * static_cast<size_t>(n_num));
            for (int32_t r = 0; r < nr; ++r) {
              float* dst = f32_x.data() + static_cast<size_t>(r) * static_cast<size_t>(n_num);
              for (int32_t j = 0; j < n_num; ++j) {
                dst[j] = static_cast<float>(read_raw_val(r, nt.num_col_indices[static_cast<size_t>(j)]));
              }
            }
            x_num_ptr = f32_x.data();
          }
          if (n_cat > 0) {
            i32_cat.resize(static_cast<size_t>(nr) * static_cast<size_t>(n_cat));
            for (int32_t r = 0; r < nr; ++r) {
              int32_t* dst = i32_cat.data() + static_cast<size_t>(r) * static_cast<size_t>(n_cat);
              for (int32_t j = 0; j < n_cat; ++j) {
                const double v = read_raw_val(r, nt.cat_col_indices[static_cast<size_t>(j)]);
                if (std::isfinite(v) && v >= 0.0 && v <= 2147483647.0) {
                  dst[j] = static_cast<int32_t>(std::rint(v));
                } else {
                  dst[j] = -1;
                }
              }
            }
            x_cat_ptr = i32_cat.data();
          }
          PredictNeuralTabular(*nt.model, x_num_ptr, nr, n_num, x_cat_ptr, n_cat,
                               /*use_cuda=*/0, inner_threads,
                               static_cast<int64_t>(chunk_elems), sec_buf.data());
          const double nw = nt.weight;
          for (size_t i = 0; i < chunk_elems; ++i) {
            const double term = nw * sec_buf[i];
            out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
          }
          has_acc = true;
        }
        const auto& cls_ic = comp->hybrid_class_intercepts();
        const double sc_ic = comp->hybrid_scalar_intercept();
        if (!has_acc) {
          if (!cls_ic.empty()) {
            for (int32_t r = 0; r < nr; ++r) {
              std::memcpy(out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C),
                          cls_ic.data(), static_cast<size_t>(C) * sizeof(double));
            }
          } else {
            std::fill(out_chunk, out_chunk + chunk_elems, sc_ic);
          }
        } else {
          if (!cls_ic.empty()) {
            for (int32_t r = 0; r < nr; ++r) {
              double* row_out = out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C);
              for (int c = 0; c < C; ++c) row_out[c] += cls_ic[static_cast<size_t>(c)];
            }
          } else if (sc_ic != 0.0) {
            for (size_t i = 0; i < chunk_elems; ++i) out_chunk[i] += sc_ic;
          }
        }
        if (!is_raw_score && comp->temperature() != 1.0) {
          const double temp = comp->temperature();
          for (size_t i = 0; i < chunk_elems; ++i) out_chunk[i] /= temp;
        }
      }

      if (!is_raw_score && comp->objective_function() != nullptr) {
        const ObjectiveFunction* obj = comp->objective_function();
        const int n_threads = std::max(1, OMP_NUM_THREADS());
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 4096)
        for (int32_t r = 0; r < nr; ++r) {
          OMP_LOOP_EX_BEGIN();
          double* row_out = out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C);
          obj->ConvertOutput(row_out, row_out);
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      }
      int64_t chunk_pure_metal = 0;
      if (!chunk_any_cpu_sub && chunk_sub_gbdt_calls > 0) {
        chunk_pure_metal = std::max<int64_t>(0, std::min<int64_t>(nr, chunk_min_metal));
      }
      const int64_t chunk_cpu = static_cast<int64_t>(nr) - chunk_pure_metal;
      comp_metal_rows += chunk_pure_metal;
      comp_cpu_rows += chunk_cpu;
      if (chunk_cpu > 0 && comp_fallback_reason.empty()) {
        comp_fallback_reason = chunk_fallback_reason.empty() ? "composite_cpu_only" : chunk_fallback_reason;
      }
    }
    if (out_stats != nullptr) {
      out_stats->metal_rows += comp_metal_rows;
      if (comp_cpu_rows > 0) {
        record_cpu(comp_cpu_rows, comp_fallback_reason.empty() ? "composite_cpu_only" : comp_fallback_reason.c_str());
      }
    }
    *out_len = CheckedMulI64(static_cast<int64_t>(C), nrow, "FLC_BoosterPredictForMatMetal");
    return;
  }

  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  if (gbdt == nullptr) {
    PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                            nrow, ncol, is_row_major, config, out_result, out_len);
    record_cpu(nrow, "non_gbdt_boosting");
    return;
  }
  const EmbeddedCatCTRPool* ctr_pool = gbdt->GetCatCTRPool();
  const EmbeddedFeaturePool* fp_pool = gbdt->GetFeaturePool();
  const EmbeddedObliquePool* oblique_pool = gbdt->GetObliquePool();
  const bool has_embedded_pools = (ctr_pool != nullptr || fp_pool != nullptr || oblique_pool != nullptr);
  if (has_embedded_pools) {
    if (gbdt->LeafValueDim() != 1 ||
        (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64)) {
      PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                              nrow, ncol, is_row_major, config, out_result, out_len);
      record_cpu(nrow, "embedded_pool_unsupported_model_or_dtype");
      return;
    }
    const MetalEarlyStopConfig early_stop = BuildMetalEarlyStopConfig(boosting_.get(), config, predict_type);
    {
      std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
      if (metal_predictor_ == nullptr) {
        metal_predictor_.reset(new MetalPredictor(gbdt));
      }
    }
    const int total_features = gbdt->MaxFeatureIdx() + 1;
    const int p_raw = (ctr_pool != nullptr)
                          ? ctr_pool->num_raw_features
                          : ((fp_pool != nullptr) ? fp_pool->num_input_features : oblique_pool->num_raw_features);
    if (total_features <= 0 || ncol < p_raw || !metal_predictor_->CanPredict(predict_type, num_iteration)) {
      PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                              nrow, ncol, is_row_major, config, out_result, out_len);
      record_cpu(nrow, "embedded_pool_metal_cannot_predict");
      return;
    }
    const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
    const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
    if (is_contrib) {
      (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
    }
    const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
    const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForMatMetal");

    const bool use_f32_embed = (data_type == C_API_DTYPE_FLOAT32) && !is_leaf && !is_contrib &&
                               (early_stop.mode == 0) && boosting_->SupportsDenseFloatPredict();
    const bool need_sanitize =
        (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
        boosting_->NeedsZeroThresholdSanitize();
    if (oblique_pool == nullptr && !need_sanitize && (ctr_pool != nullptr || fp_pool != nullptr)) {
      const int aug_dtype = use_f32_embed ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
      const bool ctr_ok = (ctr_pool == nullptr) ||
                          CanTransformCatCTRMetal(*ctr_pool, nrow, ncol, data_type, /*copy_orig=*/1, aug_dtype);
      const bool fp_ok =
          (fp_pool == nullptr) ||
          CanTransformFeaturePoolMetal(*fp_pool, nrow,
                                       (ctr_pool != nullptr) ? total_features : ncol,
                                       (ctr_pool != nullptr) ? aug_dtype : data_type,
                                       (ctr_pool != nullptr) ? 0 : 1, aug_dtype);
      if (ctr_ok && fp_ok) {
        const MetalDeviceCatCTRPool* dev_ctr = nullptr;
        const MetalDeviceFeaturePool* dev_fp = nullptr;
        {
          std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
          if (ctr_pool != nullptr) {
            if (metal_ctr_pool_ == nullptr) {
              metal_ctr_pool_.reset(new MetalDeviceCatCTRPool(*ctr_pool));
            }
            dev_ctr = metal_ctr_pool_.get();
          }
          if (fp_pool != nullptr) {
            if (metal_fp_pool_ == nullptr) {
              metal_fp_pool_.reset(new MetalDeviceFeaturePool(*fp_pool));
            }
            dev_fp = metal_fp_pool_.get();
          }
        }
        PredictWithEmbeddedPoolsMetal(dev_ctr, dev_fp, metal_predictor_.get(), data, data_type,
                                      nrow, ncol, is_row_major, total_features, use_f32_embed,
                                      predict_type, start_iteration, num_iteration, config.deterministic,
                                      early_stop, per_row, out_result, out_stats);
        *out_len = total_out;
        return;
      }
    }
    const int n_omp_threads = OMP_NUM_THREADS();
    const size_t elem_bytes = use_f32_embed ? sizeof(float) : sizeof(double);
    constexpr int64_t kMaxAugChunkBytes = 64LL << 20;
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, kMaxAugChunkBytes / (static_cast<int64_t>(total_features) * static_cast<int64_t>(elem_bytes)));
    const int32_t chunk_rows = static_cast<int32_t>(std::min<int64_t>(nrow, max_chunk_rows));
    if (use_f32_embed) {
      std::vector<float> aug_f32(static_cast<size_t>(chunk_rows) * static_cast<size_t>(total_features));
      const float* src_f32 = reinterpret_cast<const float*>(data);
      for (int32_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
        const int32_t nr = std::min<int32_t>(chunk_rows, nrow - r0);
        OMP_INIT_EX();
        #pragma omp parallel for schedule(static) num_threads(n_omp_threads) if (nr >= 256)
        for (int32_t r = 0; r < nr; ++r) {
          OMP_LOOP_EX_BEGIN();
          FillDenseEmbeddedRowFloat(
              ctr_pool, fp_pool, oblique_pool, src_f32, nrow, ncol, is_row_major, r0 + r,
              aug_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(total_features));
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        metal_predictor_->Predict(
            aug_f32.data(), C_API_DTYPE_FLOAT32, nr, total_features, /*is_row_major=*/1,
            predict_type, start_iteration, num_iteration, config.deterministic, early_stop,
            out_result + static_cast<size_t>(r0) * static_cast<size_t>(per_row), out_stats);
      }
    } else {
      std::vector<double> aug_f64(static_cast<size_t>(chunk_rows) * static_cast<size_t>(total_features));
      for (int32_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
        const int32_t nr = std::min<int32_t>(chunk_rows, nrow - r0);
        OMP_INIT_EX();
        #pragma omp parallel for schedule(static) num_threads(n_omp_threads) if (nr >= 256)
        for (int32_t r = 0; r < nr; ++r) {
          OMP_LOOP_EX_BEGIN();
          FillDenseEmbeddedRowDouble(
              ctr_pool, fp_pool, oblique_pool, data, data_type, nrow, ncol, is_row_major, r0 + r,
              need_sanitize, total_features,
              aug_f64.data() + static_cast<size_t>(r) * static_cast<size_t>(total_features));
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        metal_predictor_->Predict(
            aug_f64.data(), C_API_DTYPE_FLOAT64, nr, total_features, /*is_row_major=*/1,
            predict_type, start_iteration, num_iteration, config.deterministic, early_stop,
            out_result + static_cast<size_t>(r0) * static_cast<size_t>(per_row), out_stats);
      }
    }
    *out_len = total_out;
    return;
  }
  if (gbdt->LeafValueDim() > 1) {
    if (is_row_major == 0 || config.pred_early_stop ||
        (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64)) {
      const char* reason = (is_row_major == 0)
                               ? "vector_leaf_column_major"
                               : (config.pred_early_stop ? "vector_leaf_early_stop" : "vector_leaf_unsupported_dtype");
      Log::Warning("Metal vector-leaf predictor falling back to CPU (%s).", reason);
      PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                              nrow, ncol, is_row_major, config, out_result, out_len);
      record_cpu(nrow, reason);
      return;
    }
    {
      std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
      if (metal_vector_predictor_ == nullptr) {
        metal_vector_predictor_.reset(new MetalVectorPredictor(gbdt));
      }
    }
    if (!metal_vector_predictor_->CanPredict(predict_type, num_iteration)) {
      Log::Warning("Metal vector-leaf predictor falling back to CPU (vector_leaf_unsupported_predict_type).");
      PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                              nrow, ncol, is_row_major, config, out_result, out_len);
      record_cpu(nrow, "vector_leaf_unsupported_predict_type");
      return;
    }
    const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
    const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, false, false);
    const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForMatMetal");
    metal_vector_predictor_->Predict(data, data_type, nrow, ncol, predict_type, start_iteration, num_iteration,
                                     config.deterministic, out_result, out_stats);
    *out_len = total_out;
    return;
  }
  const MetalEarlyStopConfig early_stop = BuildMetalEarlyStopConfig(boosting_.get(), config, predict_type);
  {
    std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
    if (metal_predictor_ == nullptr) {
      metal_predictor_.reset(new MetalPredictor(gbdt));
    }
  }
  if (!metal_predictor_->CanPredict(predict_type, num_iteration)) {
    PredictDenseMatUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                            nrow, ncol, is_row_major, config, out_result, out_len);
    record_cpu(nrow, gbdt->IsLinear() ? "linear_trees_unsupported" : "metal_predictor_cannot_predict");
    return;
  }
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  if (is_contrib) {
    (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
  }
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
  const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForMatMetal");
  metal_predictor_->Predict(data, data_type, nrow, ncol, is_row_major, predict_type,
                            start_iteration, num_iteration, config.deterministic, early_stop,
                            out_result, out_stats);
  *out_len = total_out;
}

void Booster::PredictMetal(int start_iteration, int num_iteration, int predict_type,
                           const void* data, int data_type, int32_t nrow, int32_t ncol,
                           int is_row_major, const Config& config, double* out_result,
                           int64_t* out_len, MetalPredictStats* out_stats) const {
  SHARED_LOCK(mutex_);
  PredictMetalUnlocked(start_iteration, num_iteration, predict_type, data, data_type,
                       nrow, ncol, is_row_major, config, out_result, out_len, out_stats);
}

void Booster::PredictLeafMetalUnlocked(int start_iteration, int num_iteration,
                                       const void* data, int data_type, int32_t nrow, int32_t ncol,
                                       int is_row_major, const Config& config, int32_t* out_result,
                                       int64_t* out_len) const {
  CheckDensePredictInput(data_type, ncol);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, true, false, false);
  const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictLeafForMatMetal");
  if (total_out > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictLeafForMatMetal: out_result cannot be null");
  }
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  if (gbdt != nullptr && gbdt->LeafValueDim() == 1 && !gbdt->IsLinear() &&
      gbdt->GetCatCTRPool() == nullptr && gbdt->GetFeaturePool() == nullptr &&
      gbdt->GetObliquePool() == nullptr) {
    {
      std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
      if (metal_predictor_ == nullptr) {
        metal_predictor_.reset(new MetalPredictor(gbdt));
      }
    }
    if (metal_predictor_->CanPredict(C_API_PREDICT_LEAF_INDEX, num_iteration)) {
      metal_predictor_->PredictLeaf(data, data_type, nrow, ncol, is_row_major,
                                    start_iteration, num_iteration, out_result);
      *out_len = total_out;
      return;
    }
  }
  std::vector<double> tmp(static_cast<size_t>(total_out));
  int64_t tmp_len = 0;
  PredictMetalUnlocked(start_iteration, num_iteration, C_API_PREDICT_LEAF_INDEX, data, data_type,
                       nrow, ncol, is_row_major, config, tmp.data(), &tmp_len);
  for (int64_t i = 0; i < tmp_len; ++i) {
    out_result[i] = static_cast<int32_t>(tmp[static_cast<size_t>(i)]);
  }
  *out_len = tmp_len;
}

void Booster::PredictLeafMetal(int start_iteration, int num_iteration,
                               const void* data, int data_type, int32_t nrow, int32_t ncol,
                               int is_row_major, const Config& config, int32_t* out_result,
                               int64_t* out_len) const {
  SHARED_LOCK(mutex_);
  PredictLeafMetalUnlocked(start_iteration, num_iteration, data, data_type, nrow, ncol,
                           is_row_major, config, out_result, out_len);
}

void Booster::PredictCSRMetal(int start_iteration, int num_iteration, int predict_type,
                              int32_t nrow, int32_t ncol, const void* indptr, int indptr_type,
                              const int32_t* indices, const void* data, int data_type,
                              const Config& config, double* out_result, int64_t* out_len) const {
  CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  SHARED_LOCK(mutex_);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const int32_t model_feat = std::max(0, boosting_->MaxFeatureIdx() + 1);
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  const bool eligible_model =
      (gbdt != nullptr && !gbdt->IsLinear() && gbdt->LeafValueDim() == 1 &&
       gbdt->GetCatCTRPool() == nullptr && gbdt->GetFeaturePool() == nullptr &&
       gbdt->GetObliquePool() == nullptr) ||
      (dynamic_cast<const CompositeBoosting*>(boosting_.get()) != nullptr &&
       (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE));
  if (!eligible_model || !MetalPredictor::IsAvailable() ||
      predict_type == C_API_PREDICT_INTERACTIONS || model_feat <= 0 || model_feat > 4096) {
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    PredictCSRWithPredictor(predictor, nrow, indptr, indptr_type, indices, data, data_type,
                            OMP_NUM_THREADS(), out_result, out_len);
    return;
  }
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  if (is_contrib) {
    (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
  }
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
  const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForCSRMetal");
  const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
  const size_t elem_bytes = is_f64 ? sizeof(double) : sizeof(float);
  const size_t row_bytes = static_cast<size_t>(model_feat) * elem_bytes;
  const int32_t chunk_rows =
      std::max<int32_t>(1, std::min<int32_t>(nrow, static_cast<int32_t>((size_t(64) << 20) / std::max<size_t>(1, row_bytes))));
  const int32_t scatter_limit = std::min(ncol, model_feat);
  const int n_threads = std::max(1, OMP_NUM_THREADS());

  auto get_ptr = [&](int32_t row_idx) -> int64_t {
    if (indptr_type == C_API_DTYPE_INT32) {
      return static_cast<int64_t>(reinterpret_cast<const int32_t*>(indptr)[row_idx]);
    }
    return reinterpret_cast<const int64_t*>(indptr)[row_idx];
  };

  std::vector<float> dense_f32;
  std::vector<double> dense_f64;
  if (is_f64) {
    dense_f64.resize(static_cast<size_t>(chunk_rows) * static_cast<size_t>(model_feat));
  } else {
    dense_f32.resize(static_cast<size_t>(chunk_rows) * static_cast<size_t>(model_feat));
  }
  Config chunk_cfg = config;
  chunk_cfg.predict_disable_shape_check = true;
  for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += chunk_rows) {
    const int32_t nr = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(nrow) - r0));
    if (is_f64) {
      std::fill(dense_f64.begin(), dense_f64.begin() + static_cast<size_t>(nr) * model_feat, 0.0);
      const double* dptr = reinterpret_cast<const double*>(data);
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 512)
      for (int32_t r = 0; r < nr; ++r) {
        OMP_LOOP_EX_BEGIN();
        const int64_t start = get_ptr(static_cast<int32_t>(r0) + r);
        const int64_t end = get_ptr(static_cast<int32_t>(r0) + r + 1);
        double* row_dst = dense_f64.data() + static_cast<size_t>(r) * static_cast<size_t>(model_feat);
        for (int64_t k = start; k < end; ++k) {
          const int32_t idx = indices[k];
          if (idx >= 0 && idx < scatter_limit) {
            row_dst[idx] = dptr[k];
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      std::fill(dense_f32.begin(), dense_f32.begin() + static_cast<size_t>(nr) * model_feat, 0.0f);
      const float* fptr = reinterpret_cast<const float*>(data);
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 512)
      for (int32_t r = 0; r < nr; ++r) {
        OMP_LOOP_EX_BEGIN();
        const int64_t start = get_ptr(static_cast<int32_t>(r0) + r);
        const int64_t end = get_ptr(static_cast<int32_t>(r0) + r + 1);
        float* row_dst = dense_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(model_feat);
        for (int64_t k = start; k < end; ++k) {
          const int32_t idx = indices[k];
          if (idx >= 0 && idx < scatter_limit) {
            row_dst[idx] = fptr[k];
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    int64_t chunk_len = 0;
    const void* chunk_ptr = is_f64 ? static_cast<const void*>(dense_f64.data())
                                   : static_cast<const void*>(dense_f32.data());
    PredictMetalUnlocked(start_iteration, num_iteration, predict_type, chunk_ptr, data_type,
                         nr, model_feat, /*is_row_major=*/1, chunk_cfg,
                         out_result + static_cast<size_t>(r0) * static_cast<size_t>(per_row), &chunk_len);
  }
  *out_len = total_out;
}

void Booster::PredictCSCMetal(int start_iteration, int num_iteration, int predict_type,
                              int32_t nrow, int32_t ncol, const void* col_ptr, int col_ptr_type,
                              const int32_t* row_indices, const void* data, int data_type,
                              const Config& config, double* out_result, int64_t* out_len) const {
  CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  SHARED_LOCK(mutex_);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  const int32_t model_feat = std::max(0, boosting_->MaxFeatureIdx() + 1);
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  const bool eligible_model =
      (gbdt != nullptr && !gbdt->IsLinear() && gbdt->LeafValueDim() == 1 &&
       gbdt->GetCatCTRPool() == nullptr && gbdt->GetFeaturePool() == nullptr &&
       gbdt->GetObliquePool() == nullptr) ||
      (dynamic_cast<const CompositeBoosting*>(boosting_.get()) != nullptr &&
       (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE));
  if (!eligible_model || !MetalPredictor::IsAvailable() ||
      predict_type == C_API_PREDICT_INTERACTIONS || model_feat <= 0 || model_feat > 4096) {
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
    const int num_feature = predictor.num_feature();
    const bool has_embed = predictor.has_embedded_transform();
    const int copy_cols =
        has_embed ? predictor.expected_raw_features() : std::max<int>(0, std::min<int>(ncol, num_feature));
    std::vector<int64_t> csr_indptr;
    std::vector<int32_t> csr_indices;
    std::vector<double> csr_values;
    const bool preserve_tiny = has_embed || predictor.is_composite();
    TransposeCSCToCSR(col_ptr, col_ptr_type, row_indices, data, data_type, nrow, copy_cols,
                      OMP_NUM_THREADS(), preserve_tiny, &csr_indptr, &csr_indices, &csr_values);
    const int n_threads = static_cast<int>(std::min<int64_t>(OMP_NUM_THREADS(), nrow));
    if (nrow <= 1 || n_threads <= 1) {
      std::vector<double> dense_buf;
      std::unordered_map<int, double> map_buf;
      for (int32_t i = 0; i < nrow; ++i) {
        PredictCSRRowTyped(&predictor, csr_indices.data(), csr_values.data(),
                           csr_indptr[static_cast<size_t>(i)], csr_indptr[static_cast<size_t>(i) + 1],
                           &dense_buf, &map_buf, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads)
      {
        std::vector<double> dense_buf;
        std::unordered_map<int, double> map_buf;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < nrow; ++i) {
          OMP_LOOP_EX_BEGIN();
          PredictCSRRowTyped(&predictor, csr_indices.data(), csr_values.data(),
                             csr_indptr[static_cast<size_t>(i)], csr_indptr[static_cast<size_t>(i) + 1],
                             &dense_buf, &map_buf, out_result + static_cast<size_t>(num_pred_in_one_row) * i);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
    return;
  }

  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  if (is_contrib) {
    (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
  }
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
  const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForCSCMetal");
  const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
  const size_t elem_bytes = is_f64 ? sizeof(double) : sizeof(float);
  const size_t row_bytes = static_cast<size_t>(model_feat) * elem_bytes;
  const int32_t chunk_rows =
      std::max<int32_t>(1, std::min<int32_t>(nrow, static_cast<int32_t>((size_t(64) << 20) / std::max<size_t>(1, row_bytes))));
  const int32_t col_limit = std::min(ncol, model_feat);
  const int n_threads = std::max(1, OMP_NUM_THREADS());

  auto get_cptr = [&](int32_t col_idx) -> int64_t {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      return static_cast<int64_t>(reinterpret_cast<const int32_t*>(col_ptr)[col_idx]);
    }
    return reinterpret_cast<const int64_t*>(col_ptr)[col_idx];
  };
  std::vector<int64_t> col_pos(static_cast<size_t>(col_limit));
  std::vector<int64_t> col_end(static_cast<size_t>(col_limit));
  for (int32_t c = 0; c < col_limit; ++c) {
    col_pos[static_cast<size_t>(c)] = get_cptr(c);
    col_end[static_cast<size_t>(c)] = get_cptr(c + 1);
  }

  std::vector<float> dense_f32;
  std::vector<double> dense_f64;
  if (is_f64) {
    dense_f64.resize(static_cast<size_t>(chunk_rows) * static_cast<size_t>(model_feat));
  } else {
    dense_f32.resize(static_cast<size_t>(chunk_rows) * static_cast<size_t>(model_feat));
  }
  const bool preserve_tiny_metal = boosting_->IsComposite();
  Config chunk_cfg = config;
  chunk_cfg.predict_disable_shape_check = true;
  for (int64_t r0 = 0; r0 < static_cast<int64_t>(nrow); r0 += chunk_rows) {
    const int32_t nr = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(nrow) - r0));
    const int64_t r_end = r0 + nr;
    if (is_f64) {
      std::fill(dense_f64.begin(), dense_f64.begin() + static_cast<size_t>(nr) * model_feat, 0.0);
      const double* dptr = reinterpret_cast<const double*>(data);
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && col_limit >= 16)
      for (int32_t c = 0; c < col_limit; ++c) {
        OMP_LOOP_EX_BEGIN();
        int64_t p = col_pos[static_cast<size_t>(c)];
        const int64_t pe = col_end[static_cast<size_t>(c)];
        while (p < pe) {
          const int64_t r = static_cast<int64_t>(row_indices[p]);
          if (r >= r_end) break;
          if (r >= r0) {
            const double v = dptr[p];
            if ((preserve_tiny_metal && v != 0.0) || std::fabs(v) > kZeroThreshold || std::isnan(v)) {
              dense_f64[static_cast<size_t>(r - r0) * static_cast<size_t>(model_feat) + static_cast<size_t>(c)] = v;
            }
          }
          ++p;
        }
        col_pos[static_cast<size_t>(c)] = p;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      std::fill(dense_f32.begin(), dense_f32.begin() + static_cast<size_t>(nr) * model_feat, 0.0f);
      const float* fptr = reinterpret_cast<const float*>(data);
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && col_limit >= 16)
      for (int32_t c = 0; c < col_limit; ++c) {
        OMP_LOOP_EX_BEGIN();
        int64_t p = col_pos[static_cast<size_t>(c)];
        const int64_t pe = col_end[static_cast<size_t>(c)];
        while (p < pe) {
          const int64_t r = static_cast<int64_t>(row_indices[p]);
          if (r >= r_end) break;
          if (r >= r0) {
            const float v = fptr[p];
            if ((preserve_tiny_metal && v != 0.0f) || std::fabs(static_cast<double>(v)) > kZeroThreshold ||
                std::isnan(v)) {
              dense_f32[static_cast<size_t>(r - r0) * static_cast<size_t>(model_feat) + static_cast<size_t>(c)] = v;
            }
          }
          ++p;
        }
        col_pos[static_cast<size_t>(c)] = p;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    int64_t chunk_len = 0;
    const void* chunk_ptr = is_f64 ? static_cast<const void*>(dense_f64.data())
                                   : static_cast<const void*>(dense_f32.data());
    PredictMetalUnlocked(start_iteration, num_iteration, predict_type, chunk_ptr, data_type,
                         nr, model_feat, /*is_row_major=*/1, chunk_cfg,
                         out_result + static_cast<size_t>(r0) * static_cast<size_t>(per_row), &chunk_len);
  }
  *out_len = total_out;
}

void Booster::PredictMTLBuffer(int start_iteration, int num_iteration, int predict_type,
                               void* in_mtl_buffer, int64_t in_byte_offset, int data_type,
                               int32_t nrow, int32_t ncol, int is_row_major, const Config& config,
                               void* out_mtl_buffer, int64_t out_byte_offset, int out_data_type,
                               void* out_host_result, int64_t* out_len) const {
  SHARED_LOCK(mutex_);
  CheckDensePredictInput(data_type, ncol);
  CheckPredictType(predict_type);
  CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
  if (nrow <= 0) {
    *out_len = 0;
    return;
  }
  if (in_mtl_buffer == nullptr) {
    Log::Fatal("FLC_BoosterPredictForMTLBuffer: in_mtl_buffer cannot be null");
  }
  if ((out_mtl_buffer == nullptr) == (out_host_result == nullptr)) {
    Log::Fatal("FLC_BoosterPredictForMTLBuffer: provide exactly one of out_mtl_buffer or out_host_result");
  }
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  if (gbdt == nullptr || gbdt->LeafValueDim() != 1 ||
      gbdt->GetCatCTRPool() != nullptr || gbdt->GetFeaturePool() != nullptr ||
      gbdt->GetObliquePool() != nullptr) {
    Log::Fatal("FLC_BoosterPredictForMTLBuffer currently requires a single-output GBDT without embedded pools");
  }
  const MetalEarlyStopConfig early_stop = BuildMetalEarlyStopConfig(boosting_.get(), config, predict_type);
  {
    std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
    if (metal_predictor_ == nullptr) {
      metal_predictor_.reset(new MetalPredictor(gbdt));
    }
  }
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  if (is_contrib) {
    (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
  }
  const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
  const int64_t total_out = CheckedMulI64(per_row, nrow, "FLC_BoosterPredictForMTLBuffer");
  metal_predictor_->PredictMTLBuffer(in_mtl_buffer, in_byte_offset, data_type, nrow, ncol, is_row_major,
                                     predict_type, start_iteration, num_iteration, config.deterministic,
                                     early_stop, out_mtl_buffer, out_byte_offset, out_data_type, out_host_result);
  *out_len = total_out;
}

#ifndef LGB_R_BUILD
void Booster::PredictArrowMetal(int start_iteration, int num_iteration, int predict_type,
                                int32_t total_rows, const ArrowChunkedArray& chunked_array,
                                const Config& config, double* out_result, int64_t* out_len) const {
  std::vector<ArrowType> col_types;
  std::vector<ArrowChunkedArray::StructChunk> chunks;
  chunked_array.ExtractStructChunks(&col_types, &chunks);
  const int32_t ncol = static_cast<int32_t>(col_types.size());
  {
    SHARED_LOCK(mutex_);
    CheckPredictType(predict_type);
    CheckPredictInputCols(boosting_.get(), ncol, config.predict_disable_shape_check);
    if (total_rows <= 0) {
      *out_len = 0;
      return;
    }
    const int32_t model_feat = std::max(0, boosting_->MaxFeatureIdx() + 1);
    const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
    const bool eligible_model =
        (gbdt != nullptr && !gbdt->IsLinear() && gbdt->LeafValueDim() == 1 &&
         gbdt->GetCatCTRPool() == nullptr && gbdt->GetFeaturePool() == nullptr &&
         gbdt->GetObliquePool() == nullptr) ||
        (dynamic_cast<const CompositeBoosting*>(boosting_.get()) != nullptr &&
         (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE));
    if (eligible_model && MetalPredictor::IsAvailable() &&
        predict_type != C_API_PREDICT_INTERACTIONS && model_feat > 0 && model_feat <= 4096) {
      const int32_t copy_cols = std::min(ncol, model_feat);
      bool all_f32_exact = true;
      for (int32_t j = 0; j < copy_cols; ++j) {
        const ArrowType t = col_types[static_cast<size_t>(j)];
        if (t != ArrowType::FLOAT && t != ArrowType::INT8 && t != ArrowType::INT16 &&
            t != ArrowType::UINT8 && t != ArrowType::UINT16 && t != ArrowType::BOOL) {
          all_f32_exact = false;
          break;
        }
      }
      const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
      const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
      if (is_contrib) {
        (void)boosting_->ResolvePredictRange(start_iteration, num_iteration, true);
      }
      const int64_t per_row = boosting_->NumPredictOneRow64(start_iteration, num_iteration, is_leaf, is_contrib, false);
      const int64_t total_out = CheckedMulI64(per_row, total_rows, "FLC_BoosterPredictForArrowStreamMetal");
      const size_t elem_bytes = all_f32_exact ? sizeof(float) : sizeof(double);
      const size_t row_bytes = static_cast<size_t>(model_feat) * elem_bytes;
      const int32_t max_rows = std::max<int32_t>(1, static_cast<int32_t>((size_t(64) << 20) / std::max<size_t>(1, row_bytes)));
      const int n_threads = std::max(1, OMP_NUM_THREADS());
      std::vector<float> buf_f32;
      std::vector<double> buf_f64;
      Config chunk_cfg = config;
      chunk_cfg.predict_disable_shape_check = true;
      for (const auto& sc : chunks) {
        int64_t local_off = 0;
        while (local_off < sc.length) {
          const int32_t nr = static_cast<int32_t>(std::min<int64_t>(max_rows, sc.length - local_off));
          const int64_t global_r0 = sc.row_offset + local_off;
          if (all_f32_exact) {
            buf_f32.resize(static_cast<size_t>(nr) * static_cast<size_t>(model_feat));
            OMP_INIT_EX();
            #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 512)
            for (int32_t r = 0; r < nr; ++r) {
              OMP_LOOP_EX_BEGIN();
              float* dst = buf_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(model_feat);
              for (int32_t j = 0; j < copy_cols; ++j) {
                dst[j] = static_cast<float>(ReadArrowCell(col_types[static_cast<size_t>(j)],
                                                          sc.columns[static_cast<size_t>(j)], local_off + r));
              }
              for (int32_t j = copy_cols; j < model_feat; ++j) dst[j] = 0.0f;
              OMP_LOOP_EX_END();
            }
            OMP_THROW_EX();
            int64_t chunk_len = 0;
            PredictMetalUnlocked(start_iteration, num_iteration, predict_type, buf_f32.data(), C_API_DTYPE_FLOAT32,
                                 nr, model_feat, /*is_row_major=*/1, chunk_cfg,
                                 out_result + static_cast<size_t>(global_r0) * static_cast<size_t>(per_row), &chunk_len);
          } else {
            buf_f64.resize(static_cast<size_t>(nr) * static_cast<size_t>(model_feat));
            OMP_INIT_EX();
            #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && nr >= 512)
            for (int32_t r = 0; r < nr; ++r) {
              OMP_LOOP_EX_BEGIN();
              double* dst = buf_f64.data() + static_cast<size_t>(r) * static_cast<size_t>(model_feat);
              for (int32_t j = 0; j < copy_cols; ++j) {
                dst[j] = ReadArrowCell(col_types[static_cast<size_t>(j)],
                                       sc.columns[static_cast<size_t>(j)], local_off + r);
              }
              for (int32_t j = copy_cols; j < model_feat; ++j) dst[j] = 0.0;
              OMP_LOOP_EX_END();
            }
            OMP_THROW_EX();
            int64_t chunk_len = 0;
            PredictMetalUnlocked(start_iteration, num_iteration, predict_type, buf_f64.data(), C_API_DTYPE_FLOAT64,
                                 nr, model_feat, /*is_row_major=*/1, chunk_cfg,
                                 out_result + static_cast<size_t>(global_r0) * static_cast<size_t>(per_row), &chunk_len);
          }
          local_off += nr;
        }
      }
      *out_len = total_out;
      return;
    }
  }
  PredictArrow(start_iteration, num_iteration, predict_type, total_rows, chunked_array, config, out_result, out_len);
}
#endif  // LGB_R_BUILD
#endif  // USE_METAL

/*! \brief the model changed: device copies, cached single-row predictors, and external FastConfigs are stale */
void Booster::InvalidateDevicePredictor() {
  model_generation_.fetch_add(1, std::memory_order_release);
#ifdef USE_CUDA
  cuda_predictor_->Invalidate();
#endif  // USE_CUDA
#ifdef USE_METAL
  {
    std::lock_guard<std::mutex> guard(metal_predictor_mutex_);
    metal_predictor_.reset();
    metal_vector_predictor_.reset();
    metal_ctr_pool_.reset();
    metal_fp_pool_.reset();
    metal_sub_predictors_.clear();
  }
#endif  // USE_METAL
  for (int i = 0; i < PREDICTOR_TYPES; ++i) {
    single_row_predictor_[i].reset();
  }
}

void Booster::SetCatCTRPool(std::unique_ptr<EmbeddedCatCTRPool> pool) {
  UNIQUE_LOCK(mutex_);
  boosting_->SetCatCTRPool(std::move(pool));
  InvalidateDevicePredictor();
}

bool Booster::GetCatCTRPoolInfo(int32_t* out_num_raw_features, int32_t* out_num_ctr_features) const {
  SHARED_LOCK(mutex_);
  const EmbeddedCatCTRPool* pool = boosting_->GetCatCTRPool();
  if (pool == nullptr) {
    if (out_num_raw_features != nullptr) {
      *out_num_raw_features = 0;
    }
    if (out_num_ctr_features != nullptr) {
      *out_num_ctr_features = 0;
    }
    return false;
  }
  if (out_num_raw_features != nullptr) {
    *out_num_raw_features = pool->num_raw_features;
  }
  if (out_num_ctr_features != nullptr) {
    *out_num_ctr_features = pool->num_ctr_features;
  }
  return true;
}

void Booster::SetFeaturePool(std::unique_ptr<EmbeddedFeaturePool> pool) {
  UNIQUE_LOCK(mutex_);
  boosting_->SetFeaturePool(std::move(pool));
  InvalidateDevicePredictor();
}

bool Booster::GetFeaturePoolInfo(int32_t* out_num_input_features, int32_t* out_num_generated_features) const {
  SHARED_LOCK(mutex_);
  const EmbeddedFeaturePool* pool = boosting_->GetFeaturePool();
  if (pool == nullptr) {
    if (out_num_input_features != nullptr) {
      *out_num_input_features = 0;
    }
    if (out_num_generated_features != nullptr) {
      *out_num_generated_features = 0;
    }
    return false;
  }
  if (out_num_input_features != nullptr) {
    *out_num_input_features = pool->num_input_features;
  }
  if (out_num_generated_features != nullptr) {
    *out_num_generated_features = pool->num_generated_features;
  }
  return true;
}

void Booster::SetObliquePool(std::unique_ptr<EmbeddedObliquePool> pool) {
  UNIQUE_LOCK(mutex_);
  boosting_->SetObliquePool(std::move(pool));
  InvalidateDevicePredictor();
}

bool Booster::GetObliquePoolInfo(int32_t* out_num_raw_features, int32_t* out_num_proj) const {
  SHARED_LOCK(mutex_);
  const EmbeddedObliquePool* pool = boosting_->GetObliquePool();
  if (pool == nullptr) {
    if (out_num_raw_features != nullptr) {
      *out_num_raw_features = 0;
    }
    if (out_num_proj != nullptr) {
      *out_num_proj = 0;
    }
    return false;
  }
  if (out_num_raw_features != nullptr) {
    *out_num_raw_features = pool->num_raw_features;
  }
  if (out_num_proj != nullptr) {
    *out_num_proj = pool->num_proj;
  }
  return true;
}

}  // namespace Falcata

// explicitly declare symbols from Falcata namespace
#ifndef LGB_R_BUILD
using Falcata::ArrowChunkedArray;
#endif  // LGB_R_BUILD
using Falcata::Booster;
using Falcata::BuildCSCColumnIterators;
using Falcata::CheckCSCRowIndicesSorted;
using Falcata::CheckedRowCount;
using Falcata::Config;
using Falcata::FLC_APIHandleException;
using Falcata::GetPredictionConfig;
using Falcata::kZeroThreshold;
using Falcata::Log;
using Falcata::RowFunctionFromCSR;
using Falcata::SingleRowPredictor;
using Falcata::ValidateAndBuildColumnDescs;

#ifdef _MSC_VER
  #pragma warning(disable : 4702)
#endif
int FLC_BoosterPredictForFile(BoosterHandle handle,
                               const char* data_filename,
                               int data_has_header,
                               int predict_type,
                               int start_iteration,
                               int num_iteration,
                               const char* parameter,
                               const char* result_filename) {
  API_BEGIN();
  auto param = Config::Str2Map(parameter);
  Config config;
  config.SetForPrediction(param);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->Predict(start_iteration, num_iteration, predict_type, data_filename, data_has_header,
                       config, result_filename);
  API_END();
}

int FLC_BoosterPredictForFileToArray(BoosterHandle handle,
                                      const char* data_filename,
                                      int data_has_header,
                                      int predict_type,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_num_row,
                                      int64_t* out_len,
                                      double** out_result) {
  API_BEGIN();
  *out_num_row = 0;
  *out_len = 0;
  *out_result = nullptr;
  auto param = Config::Str2Map(parameter);
  Config config;
  config.SetForPrediction(param);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<double> result;
  int64_t num_row = 0;
  ref_booster->PredictToArray(start_iteration, num_iteration, predict_type, data_filename, data_has_header, config,
                              &result, &num_row);
  if (!result.empty()) {
    std::unique_ptr<double[]> array(new double[result.size()]);
    std::copy(result.begin(), result.end(), array.get());
    *out_result = array.release();
  }
  *out_num_row = num_row;
  *out_len = static_cast<int64_t>(result.size());
  API_END();
}

int FLC_BoosterFreePredictForFileResult(double* result) {
  API_BEGIN();
  delete[] result;
  API_END();
}

int FLC_BoosterCalcNumPredict(BoosterHandle handle,
                               int num_row,
                               int predict_type,
                               int start_iteration,
                               int num_iteration,
                               int64_t* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CheckPredictType(predict_type);
  *out_len = ref_booster->CalcNumPredict(num_row, predict_type, start_iteration, num_iteration);
  API_END();
}

// Naming: In future versions of Falcata, public API named around `FastConfig` should be made named around
// `SingleRowPredictor`, because it is specific to single row prediction, and doesn't actually hold only config.
// For now this is kept as `FastConfig` for backwards compatibility.
// At the same time, one should consider removing the old non-fast single row public API that stores its Predictor
// in the Booster, because that will enable removing these Predictors from the Booster, and associated initialization
// code.
int FLC_FastConfigFree(FastConfigHandle fastConfig) {
  API_BEGIN();
  delete reinterpret_cast<SingleRowPredictor*>(fastConfig);
  API_END();
}

int FLC_BoosterPredictForCSR(BoosterHandle handle,
                              const void* indptr,
                              int indptr_type,
                              const int32_t* indices,
                              const void* data,
                              int data_type,
                              int64_t nindptr,
                              int64_t nelem,
                              int64_t num_col,
                              int predict_type,
                              int start_iteration,
                              int num_iteration,
                              const char* parameter,
                              int64_t* out_len,
                              double* out_result) {
  API_BEGIN();
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int nrow = CheckedRowCount(nindptr - 1, "FLC_BoosterPredictForCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_BoosterPredictForCSR");
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictCSR(start_iteration, num_iteration, predict_type, nrow, static_cast<int32_t>(num_col),
                          indptr, indptr_type, indices, data, data_type, config, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictSparseOutput(BoosterHandle handle,
                                    const void* indptr,
                                    int indptr_type,
                                    const int32_t* indices,
                                    const void* data,
                                    int data_type,
                                    int64_t nindptr,
                                    int64_t nelem,
                                    int64_t num_col_or_row,
                                    int predict_type,
                                    int start_iteration,
                                    int num_iteration,
                                    const char* parameter,
                                    int matrix_type,
                                    int64_t* out_len,
                                    void** out_indptr,
                                    int32_t** out_indices,
                                    void** out_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  auto param = Config::Str2Map(parameter);
  Config config;
  config.SetForPrediction(param);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  if (matrix_type == C_API_MATRIX_TYPE_CSR) {
    if (num_col_or_row <= 0) {
      Log::Fatal("The number of columns should be greater than zero.");
    } else if (num_col_or_row >= INT32_MAX) {
      Log::Fatal("The number of columns should be smaller than INT32_MAX.");
    }
    Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
    Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_BoosterPredictSparseOutput");
    auto get_row_fun = RowFunctionFromCSR<int64_t>(indptr, indptr_type, indices, data, data_type, nindptr, nelem);
    int64_t nrow = nindptr - 1;
    ref_booster->PredictSparseCSR(start_iteration, num_iteration, predict_type, nrow, static_cast<int>(num_col_or_row), get_row_fun,
                                  config, out_len, out_indptr, indptr_type, out_indices, out_data, data_type);
  } else if (matrix_type == C_API_MATRIX_TYPE_CSC) {
    int num_threads = OMP_NUM_THREADS();
    Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in CSC matrix");
    Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_BoosterPredictSparseOutput");
    int ncol = static_cast<int>(nindptr - 1);
    CheckCSCRowIndicesSorted(indptr, indptr_type, indices, nindptr, nelem, "FLC_BoosterPredictSparseOutput");
    // one iterator per column for each thread, built by the thread on its first row (in parallel, and only
    // for the threads that get rows)
    const bool preserve_tiny_csc = (ref_booster->GetBoosting() != nullptr && ref_booster->GetBoosting()->IsComposite()) ||
                                   ref_booster->GetCatCTRPoolInfo(nullptr, nullptr) ||
                                   ref_booster->GetFeaturePoolInfo(nullptr, nullptr) ||
                                   ref_booster->GetObliquePoolInfo(nullptr, nullptr);
    std::vector<std::vector<CSC_RowIterator>> iterators(num_threads, std::vector<CSC_RowIterator>());
    std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun =
      [&iterators, ncol, indptr, indptr_type, indices, data, data_type, nindptr, nelem, preserve_tiny_csc](int64_t i) {
      std::vector<std::pair<int, double>> one_row;
      one_row.reserve(ncol);
      const int tid = omp_get_thread_num();
      if (iterators[tid].empty()) {
        BuildCSCColumnIterators(&iterators[tid], indptr, indptr_type, indices, data, data_type, nindptr, nelem);
      }
      for (int j = 0; j < ncol; ++j) {
        auto val = iterators[tid][j].Get(static_cast<int>(i));
        if ((preserve_tiny_csc && val != 0.0) || std::fabs(val) > kZeroThreshold || std::isnan(val)) {
          one_row.emplace_back(j, val);
        }
      }
      return one_row;
    };
    ref_booster->PredictSparseCSC(start_iteration, num_iteration, predict_type, num_col_or_row, ncol, get_row_fun, config,
                                  out_len, out_indptr, indptr_type, out_indices, out_data, data_type);
  } else {
    Log::Fatal("Unknown matrix type in FLC_BoosterPredictSparseOutput");
  }
  API_END();
}

int FLC_BoosterFreePredictSparse(void* indptr, int32_t* indices, void* data, int indptr_type, int data_type) {
  API_BEGIN();
  if (indptr_type == C_API_DTYPE_INT32) {
    delete[] reinterpret_cast<int32_t*>(indptr);
  } else if (indptr_type == C_API_DTYPE_INT64) {
    delete[] reinterpret_cast<int64_t*>(indptr);
  } else {
    Log::Fatal("Unknown indptr type in FLC_BoosterFreePredictSparse");
  }
  delete[] indices;
  if (data_type == C_API_DTYPE_FLOAT32) {
    delete[] reinterpret_cast<float*>(data);
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    delete[] reinterpret_cast<double*>(data);
  } else {
    Log::Fatal("Unknown data type in FLC_BoosterFreePredictSparse");
  }
  API_END();
}

int FLC_BoosterPredictForCSRSingleRow(BoosterHandle handle,
                                       const void* indptr,
                                       int indptr_type,
                                       const int32_t* indices,
                                       const void* data,
                                       int data_type,
                                       int64_t nindptr,
                                       int64_t nelem,
                                       int64_t num_col,
                                       int predict_type,
                                       int start_iteration,
                                       int num_iteration,
                                       const char* parameter,
                                       int64_t* out_len,
                                       double* out_result) {
  API_BEGIN();
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  if (nindptr < 2) {
    Log::Fatal("FLC_BoosterPredictForCSRSingleRow: nindptr must be at least 2.");
  }
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, 2, nelem, "FLC_BoosterPredictForCSRSingleRow");
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictCSRSingleRow(start_iteration, num_iteration, predict_type, indptr, indptr_type, indices,
                                   data, data_type, static_cast<int32_t>(num_col), config, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictForCSRSingleRowFastInit(BoosterHandle handle,
                                               const int predict_type,
                                               const int start_iteration,
                                               const int num_iteration,
                                               const int data_type,
                                               const int64_t num_col,
                                               const char* parameter,
                                               FastConfigHandle *out_fastConfig) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (out_fastConfig == nullptr) {
    Log::Fatal("out_fastConfig cannot be null.");
  }
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }

  Booster* ref_booster = reinterpret_cast<Booster*>(handle);

  std::unique_ptr<SingleRowPredictor> single_row_predictor =
    ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration, data_type,
                                        static_cast<int32_t>(num_col), parameter, 1,
                                        Falcata::FastConfigKind::kCSR);

  const Falcata::ScopedOmpNumThreads omp_guard(single_row_predictor->config.num_threads);

  *out_fastConfig = single_row_predictor.release();
  API_END();
}

int FLC_BoosterPredictForCSRSingleRowFast(FastConfigHandle fastConfig_handle,
                                           const void* indptr,
                                           const int indptr_type,
                                           const int32_t* indices,
                                           const void* data,
                                           const int64_t nindptr,
                                           const int64_t nelem,
                                           int64_t* out_len,
                                           double* out_result) {
  API_BEGIN();
  if (fastConfig_handle == nullptr) {
    Log::Fatal("FastConfig handle cannot be null.");
  }
  if (nindptr < 2) {
    Log::Fatal("FLC_BoosterPredictForCSRSingleRowFast: nindptr must be at least 2.");
  }
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, 2, nelem, "FLC_BoosterPredictForCSRSingleRowFast");
  SingleRowPredictor *single_row_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  single_row_predictor->PredictCSR(indptr, indptr_type, indices, data, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictForCSRFastInit(BoosterHandle handle,
                                     const int predict_type,
                                     const int start_iteration,
                                     const int num_iteration,
                                     const int data_type,
                                     const int64_t num_col,
                                     const char* parameter,
                                     int64_t* out_num_pred_one_row,
                                     FastConfigHandle* out_fastConfig) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (out_fastConfig == nullptr) {
    Log::Fatal("out_fastConfig cannot be null.");
  }
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  Falcata::CheckCSRDataTypes(C_API_DTYPE_INT32, data_type, "Unknown data type in RowFunctionFromCSR");

  Booster* ref_booster = reinterpret_cast<Booster*>(handle);

  std::unique_ptr<SingleRowPredictor> fast_predictor =
      ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration, data_type,
                                          static_cast<int32_t>(num_col), parameter, 1,
                                          Falcata::FastConfigKind::kCSR);

  const Falcata::ScopedOmpNumThreads omp_guard(fast_predictor->config.num_threads);

  if (out_num_pred_one_row != nullptr) {
    *out_num_pred_one_row = fast_predictor->num_pred_in_one_row();
  }
  *out_fastConfig = fast_predictor.release();
  API_END();
}

int FLC_BoosterPredictForCSRFast(FastConfigHandle fastConfig_handle,
                                 const void* indptr,
                                 const int indptr_type,
                                 const int32_t* indices,
                                 const void* data,
                                 const int64_t nindptr,
                                 const int64_t nelem,
                                 int64_t* out_len,
                                 double* out_result) {
  API_BEGIN();
  if (fastConfig_handle == nullptr) {
    Log::Fatal("FastConfig handle cannot be null.");
  }
  const int32_t nrow = CheckedRowCount(nindptr - 1, "FLC_BoosterPredictForCSRFast");
  SingleRowPredictor* fast_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  fast_predictor->PredictCSRMat(indptr, indptr_type, indices, data, nrow, nelem, out_result, out_len);
  API_END();
}


int FLC_BoosterPredictForCSC(BoosterHandle handle,
                              const void* col_ptr,
                              int col_ptr_type,
                              const int32_t* indices,
                              const void* data,
                              int data_type,
                              int64_t ncol_ptr,
                              int64_t nelem,
                              int64_t num_row,
                              int predict_type,
                              int start_iteration,
                              int num_iteration,
                              const char* parameter,
                              int64_t* out_len,
                              double* out_result) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem, "FLC_BoosterPredictForCSC");
  int ncol = static_cast<int>(ncol_ptr - 1);
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_BoosterPredictForCSC");
  ref_booster->PredictCSC(start_iteration, num_iteration, predict_type,
                          CheckedRowCount(num_row, "FLC_BoosterPredictForCSC"), ncol,
                          col_ptr, col_ptr_type, indices, data, data_type, config, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictForMat(BoosterHandle handle,
                              const void* data,
                              int data_type,
                              int32_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              int predict_type,
                              int start_iteration,
                              int num_iteration,
                              const char* parameter,
                              int64_t* out_len,
                              double* out_result) {
  API_BEGIN();
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictDenseMat(start_iteration, num_iteration, predict_type, data, data_type,
                               nrow, ncol, is_row_major, config, out_result, out_len);
  API_END();
}

int FLC_BoosterVirtualEnsembleOutputWidth(BoosterHandle handle,
                                           int virtual_ensembles_count,
                                           int predict_type,
                                           int start_iteration,
                                           int num_iteration,
                                           int raw_score,
                                           int32_t* out_width) {
  API_BEGIN();
  if (out_width == nullptr) {
    Log::Fatal("FLC_BoosterVirtualEnsembleOutputWidth: out_width must be non-null");
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_width = ref_booster->VirtualEnsembleOutputWidth(
      virtual_ensembles_count, predict_type, start_iteration, num_iteration, raw_score != 0);
  API_END();
}

int FLC_BoosterPredictVirtualEnsembleForMat(BoosterHandle handle,
                                             const void* data,
                                             int data_type,
                                             int32_t nrow,
                                             int32_t ncol,
                                             int is_row_major,
                                             int virtual_ensembles_count,
                                             int predict_type,
                                             int start_iteration,
                                             int num_iteration,
                                             int raw_score,
                                             int use_cuda,
                                             int deterministic,
                                             const char* parameter,
                                             int64_t out_capacity,
                                             int64_t* out_len,
                                             int32_t* out_width,
                                             double* out_result) {
  API_BEGIN();
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictVirtualEnsembleMat(
      data, data_type, nrow, ncol, is_row_major,
      virtual_ensembles_count, predict_type, start_iteration, num_iteration,
      raw_score != 0, use_cuda != 0 ? 1 : 0, deterministic != 0, config,
      out_capacity, out_len, out_width, out_result);
  API_END();
}

int FLC_BoosterPredictVirtualEnsembleForMatEx(BoosterHandle handle,
                                               const void* data,
                                               int data_type,
                                               int32_t nrow,
                                               int32_t ncol,
                                               int is_row_major,
                                               int virtual_ensembles_count,
                                               int predict_type,
                                               int start_iteration,
                                               int num_iteration,
                                               int raw_score,
                                               int device_mode,
                                               int deterministic,
                                               const char* parameter,
                                               int64_t out_capacity,
                                               int64_t* out_len,
                                               int32_t* out_width,
                                               double* out_result) {
  API_BEGIN();
  if (device_mode < 0 || device_mode > 2) {
    Log::Fatal("FLC_BoosterPredictVirtualEnsembleForMatEx: invalid device_mode %d (expected 0=CPU, 1=CUDA, 2=Metal)",
               device_mode);
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictVirtualEnsembleMat(
      data, data_type, nrow, ncol, is_row_major,
      virtual_ensembles_count, predict_type, start_iteration, num_iteration,
      raw_score != 0, device_mode, deterministic != 0, config,
      out_capacity, out_len, out_width, out_result);
  API_END();
}

int FLC_BoosterPredictPGBMForMat(BoosterHandle handle,
                                 const void* data,
                                 int data_type,
                                 int32_t nrow,
                                 int32_t ncol,
                                 int is_row_major,
                                 int start_iteration,
                                 int num_iteration,
                                 const double* tree_correlation,
                                 const double* init_var,
                                 int raw_score,
                                 int use_cuda,
                                 const char* parameter,
                                 int64_t out_capacity,
                                 int64_t* out_len,
                                 double* out_result) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictPGBMForMat: handle must be non-null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictPGBMMat(
      data, data_type, nrow, ncol, is_row_major,
      start_iteration, num_iteration, tree_correlation, init_var,
      raw_score != 0, use_cuda != 0 ? 1 : 0, config,
      out_capacity, out_len, out_result);
  API_END();
}

int FLC_BoosterPredictPGBMForMatEx(BoosterHandle handle,
                                   const void* data,
                                   int data_type,
                                   int32_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int start_iteration,
                                   int num_iteration,
                                   const double* tree_correlation,
                                   const double* init_var,
                                   int raw_score,
                                   int device_mode,
                                   const char* parameter,
                                   int64_t out_capacity,
                                   int64_t* out_len,
                                   double* out_result) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictPGBMForMatEx: handle must be non-null");
  }
  if (device_mode < 0 || device_mode > 2) {
    Log::Fatal("FLC_BoosterPredictPGBMForMatEx: invalid device_mode %d (expected 0=CPU, 1=CUDA, 2=Metal)",
               device_mode);
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictPGBMMat(
      data, data_type, nrow, ncol, is_row_major,
      start_iteration, num_iteration, tree_correlation, init_var,
      raw_score != 0, device_mode, config,
      out_capacity, out_len, out_result);
  API_END();
}

void Booster::PartialDependenceMat(const int32_t* target_features,
                                   int32_t num_target_features,
                                   const double* grid_values,
                                   int32_t num_grid_points,
                                   const void* data,
                                   int data_type,
                                   int32_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   const double* sample_weight,
                                   int method,
                                   bool raw_score,
                                   int start_iteration,
                                   int num_iteration,
                                   int use_cuda,
                                   const Config& config,
                                   int64_t out_capacity,
                                   int64_t* out_len,
                                   double* out_result) const {
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPartialDependence: out_len must be non-null");
  }
  if (target_features == nullptr || num_target_features < 1 || num_target_features > 8) {
    Log::Fatal("FLC_BoosterPartialDependence: num_target_features must be in [1, 8] (got %d)", num_target_features);
  }
  if (num_grid_points < 0) {
    Log::Fatal("FLC_BoosterPartialDependence: num_grid_points must be >= 0 (got %d)", num_grid_points);
  }
  if (num_grid_points > 0 && (grid_values == nullptr || out_result == nullptr)) {
    Log::Fatal("FLC_BoosterPartialDependence: grid_values and out_result must be non-null when num_grid_points > 0");
  }
  if (method != C_API_PDP_METHOD_RECURSION && method != C_API_PDP_METHOD_BRUTE) {
    Log::Fatal("FLC_BoosterPartialDependence: method must be C_API_PDP_METHOD_RECURSION (0) or "
               "C_API_PDP_METHOD_BRUTE (1), got %d",
               method);
  }
  if (method == C_API_PDP_METHOD_RECURSION && !raw_score) {
    Log::Fatal("FLC_BoosterPartialDependence: method=recursion only supports raw_score=1 (margin space); "
               "use method=brute for transformed response partial dependence.");
  }

  const int num_feature = boosting_->MaxFeatureIdx() + 1;
  for (int32_t t = 0; t < num_target_features; ++t) {
    if (target_features[t] < 0 || target_features[t] >= num_feature) {
      Log::Fatal("FLC_BoosterPartialDependence: target feature %d is out of range [0, %d)",
                 target_features[t], num_feature);
    }
    for (int32_t s = 0; s < t; ++s) {
      if (target_features[s] == target_features[t]) {
        Log::Fatal("FLC_BoosterPartialDependence: duplicate target feature %d", target_features[t]);
      }
    }
  }

  const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
  const int num_output = boosting_->RangeShape(range).num_output;
  const int64_t required = static_cast<int64_t>(num_grid_points) * static_cast<int64_t>(num_output);
  if (out_capacity < required) {
    Log::Fatal("FLC_BoosterPartialDependence: out_capacity (%" PRId64 ") < required (%" PRId64 ")",
               out_capacity, required);
  }
  *out_len = required;
  if (num_grid_points == 0) {
    return;
  }

  int64_t row_stride = 0;
  int64_t col_stride = 0;
  if (method == C_API_PDP_METHOD_BRUTE) {
    if (data == nullptr || nrow <= 0 || ncol <= 0) {
      Log::Fatal("FLC_BoosterPartialDependence: method=brute requires non-null data with nrow > 0 and ncol > 0");
    }
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("FLC_BoosterPartialDependence: data_type must be float32 or float64");
    }
    row_stride = is_row_major ? static_cast<int64_t>(ncol) : 1;
    col_stride = is_row_major ? 1 : static_cast<int64_t>(nrow);
  }

  bool run_cuda = false;
  bool run_metal = false;
  if (use_cuda == 2) {
#ifdef USE_METAL
    if (!Falcata::metal::HasMetalDevice()) {
      Log::Fatal("FLC_BoosterPartialDependence: Metal requested (use_cuda=2), but no Metal GPU device is available.");
    }
    run_metal = true;
#elif defined(USE_CUDA)
    run_cuda = true;
#else
    Log::Fatal("FLC_BoosterPartialDependence: Metal requested (use_cuda=2) in a build without USE_METAL.");
#endif
  } else if (use_cuda > 0) {
#ifdef USE_CUDA
    run_cuda = true;
#else
    Log::Fatal("FLC_BoosterPartialDependence: CUDA requested (use_cuda=1) in a CPU-only build.");
#endif
  } else if (use_cuda < 0) {
#ifdef USE_CUDA
    const int64_t work = (method == C_API_PDP_METHOD_BRUTE)
                             ? (static_cast<int64_t>(num_grid_points) * static_cast<int64_t>(nrow) *
                                std::max<int64_t>(1, range.num_iteration))
                             : (static_cast<int64_t>(num_grid_points) * std::max<int64_t>(1, range.num_iteration));
    const int64_t threshold = (method == C_API_PDP_METHOD_BRUTE) ? int64_t{2000000} : int64_t{50000};
    if (work >= threshold) {
      int dev_count = 0;
      if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        run_cuda = true;
      }
    }
#endif
#ifdef USE_METAL
    if (!run_cuda && Falcata::metal::HasMetalDevice()) {
      const int64_t work = (method == C_API_PDP_METHOD_BRUTE)
                               ? (static_cast<int64_t>(num_grid_points) * static_cast<int64_t>(nrow) *
                                  std::max<int64_t>(1, range.num_iteration))
                               : (static_cast<int64_t>(num_grid_points) * std::max<int64_t>(1, range.num_iteration));
      const int64_t threshold = (method == C_API_PDP_METHOD_BRUTE) ? int64_t{500000} : int64_t{20000};
      if (work >= threshold) {
        run_metal = true;
      }
    }
#endif
  }

#ifdef USE_CUDA
  if (run_cuda) {
    const int dev_id = (config.gpu_device_id >= 0) ? config.gpu_device_id : -1;
    cuda_predictor_->PartialDependence(boosting_.get(), range, target_features, num_target_features,
                                       grid_values, num_grid_points, data, data_type, nrow, ncol,
                                       row_stride, col_stride, sample_weight, method, raw_score,
                                       dev_id, out_result);
    return;
  }
#else
  (void)run_cuda;
  (void)config;
#endif
#ifdef USE_METAL
  if (run_metal) {
    MetalPartialDependence(boosting_.get(), range, target_features, num_target_features,
                           grid_values, num_grid_points, data, data_type, nrow, ncol,
                           row_stride, col_stride, sample_weight, method, raw_score, out_result);
    return;
  }
#else
  (void)run_metal;
#endif

  if (method == C_API_PDP_METHOD_RECURSION) {
    boosting_->PartialDependenceRecursion(target_features, num_target_features, grid_values,
                                          num_grid_points, range, out_result);
  } else {
    boosting_->PartialDependenceBrute(target_features, num_target_features, grid_values, num_grid_points,
                                      data, data_type, nrow, ncol, row_stride, col_stride, sample_weight,
                                      raw_score, range, out_result);
  }
}

int FLC_BoosterPartialDependence(BoosterHandle handle,
                                 const int32_t* target_features,
                                 int32_t num_target_features,
                                 const double* grid_values,
                                 int32_t num_grid_points,
                                 const void* data,
                                 int data_type,
                                 int32_t nrow,
                                 int32_t ncol,
                                 int is_row_major,
                                 const double* sample_weight,
                                 int method,
                                 int raw_score,
                                 int start_iteration,
                                 int num_iteration,
                                 int use_cuda,
                                 const char* parameter,
                                 int64_t out_capacity,
                                 int64_t* out_len,
                                 double* out_result) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPartialDependence: handle must be non-null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PartialDependenceMat(target_features, num_target_features, grid_values, num_grid_points,
                                    data, data_type, nrow, ncol, is_row_major, sample_weight, method,
                                    raw_score != 0, start_iteration, num_iteration, use_cuda, config,
                                    out_capacity, out_len, out_result);
  API_END();
}

int FLC_BoosterCalibratePGBM(BoosterHandle handle,
                             const void* data,
                             int data_type,
                             int32_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             const double* label,
                             const double* weight,
                             int start_iteration,
                             int num_iteration,
                             const double* init_var,
                             int raw_score,
                             int use_cuda,
                             int update_booster,
                             const char* parameter,
                             double* out_tree_correlation,
                             double* out_best_nll) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterCalibratePGBM: handle must be non-null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->CalibratePGBM(
      data, data_type, nrow, ncol, is_row_major, label, weight,
      start_iteration, num_iteration, init_var,
      raw_score != 0, use_cuda != 0 ? 1 : 0, update_booster != 0, config,
      out_tree_correlation, out_best_nll);
  API_END();
}

int FLC_BoosterCalibratePGBMEx(BoosterHandle handle,
                               const void* data,
                               int data_type,
                               int32_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               const double* label,
                               const double* weight,
                               int start_iteration,
                               int num_iteration,
                               const double* init_var,
                               int raw_score,
                               int device_mode,
                               int update_booster,
                               const char* parameter,
                               double* out_tree_correlation,
                               double* out_best_nll) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterCalibratePGBMEx: handle must be non-null");
  }
  if (device_mode < 0 || device_mode > 2) {
    Log::Fatal("FLC_BoosterCalibratePGBMEx: invalid device_mode %d (expected 0=CPU, 1=CUDA, 2=Metal)",
               device_mode);
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->CalibratePGBM(
      data, data_type, nrow, ncol, is_row_major, label, weight,
      start_iteration, num_iteration, init_var,
      raw_score != 0, device_mode, update_booster != 0, config,
      out_tree_correlation, out_best_nll);
  API_END();
}

void Booster::DistributionalIntervals(const double* params, int64_t nrow, int32_t ncol,
                                      double alpha, const char* family_override,
                                      double* out_point, double* out_lower, double* out_upper) const {
  SHARED_LOCK(mutex_)
  if (nrow < 0) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: nrow must be >= 0 (got %" PRId64 ").", nrow);
  }
  if (!std::isfinite(alpha) || !(alpha > 0.0 && alpha < 1.0)) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: alpha must be finite and strictly in (0, 1), got %g.", alpha);
  }
  const auto range = boosting_->ResolvePredictRange(0, 0, false);
  const auto conv = boosting_->DescribeOutputConversion(range);
  if (conv.kind != Boosting::OutputConversion::kDistributional) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: Booster objective is not distributional.");
  }
  const int fam_idx = static_cast<int>(std::llround(conv.param));
  if (fam_idx < 0 || fam_idx > 5) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: invalid internal distributional family id %d.", fam_idx);
  }
  const DistFamily native_family = static_cast<DistFamily>(fam_idx);
  if (family_override != nullptr && family_override[0] != '\0') {
    DistFamily requested_family = DistFamily::kNormal;
    if (!TryParseDistFamily(Common::Trim(std::string(family_override)), &requested_family)) {
      Log::Fatal("FLC_BoosterDistributionalIntervals: unknown family override '%s'.", family_override);
    }
    if (requested_family != native_family) {
      Log::Fatal("FLC_BoosterDistributionalIntervals: family='%s' does not match Booster's native "
                 "distributional family '%s'.",
                 DistFamilyToString(requested_family), DistFamilyToString(native_family));
    }
  }
  if (native_family != DistFamily::kNormal && native_family != DistFamily::kLaplace &&
      native_family != DistFamily::kLogNormal && native_family != DistFamily::kStudentT) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: quantile intervals are supported for normal, "
               "laplace, lognormal, and student_t (got %s).",
               DistFamilyToString(native_family));
  }
  const int expected_cols = DistFamilyNumParams(native_family);
  if (ncol != expected_cols) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: family '%s' expects %d parameter columns, got %d.",
               DistFamilyToString(native_family), expected_cols, ncol);
  }
  if (nrow == 0) {
    return;
  }
  if (params == nullptr || out_point == nullptr || out_lower == nullptr || out_upper == nullptr) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: params and output buffers must be non-null when nrow > 0.");
  }
  std::atomic<int64_t> bad_row{-1};
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (nrow >= 512)
  for (int64_t i = 0; i < nrow; ++i) {
    const double* row = params + i * static_cast<int64_t>(ncol);
    if (!DistPredictIntervalRow(native_family, row, alpha, &out_point[i], &out_lower[i], &out_upper[i])) {
      bad_row.store(i, std::memory_order_relaxed);
    }
  }
  const int64_t bad_idx = bad_row.load(std::memory_order_relaxed);
  if (bad_idx >= 0) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: invalid or non-finite %s parameters at row %" PRId64
               " (scale must be > 0, df must be > 2 for student_t).",
               DistFamilyToString(native_family), bad_idx);
  }
}

int FLC_BoosterDistributionalIntervals(BoosterHandle handle,
                                       const double* params,
                                       int64_t nrow,
                                       int32_t ncol,
                                       double alpha,
                                       const char* family_override,
                                       double* out_point,
                                       double* out_lower,
                                       double* out_upper) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterDistributionalIntervals: handle must be non-null");
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->DistributionalIntervals(params, nrow, ncol, alpha, family_override,
                                       out_point, out_lower, out_upper);
  API_END();
}

void Booster::OrdinalExpectedValue(const double* probabilities, int64_t nrow, int32_t ncol, int data_on_device,
                                   void* stream, double* out_result) const {
  SHARED_LOCK(mutex_)
  const auto* objective = dynamic_cast<const OrdinalCDFLoss*>(boosting_->GetObjectiveFunction());
  if (objective == nullptr) {
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: the Booster's objective is not ordinal_cdf.");
  }
  if (nrow < 0) {
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: nrow must be >= 0 (got %" PRId64 ").", nrow);
  }
  if (ncol != objective->num_outputs()) {
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: expected %d columns, one per threshold, got %d.",
               objective->num_outputs(), ncol);
  }
  if (nrow == 0) {
    return;
  }
  if (probabilities == nullptr || out_result == nullptr) {
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: probabilities and out_result must be non-null when nrow > 0.");
  }
  if (data_on_device != 0) {
#ifdef USE_CUDA
    OrdinalExpectedValueCUDA(*objective, probabilities, nrow, out_result, reinterpret_cast<cudaStream_t>(stream));
    return;
#else
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: device input requires a CUDA build of Falcata.");
#endif  // USE_CUDA
  }
  (void)stream;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (nrow >= 1024)
  for (int64_t i = 0; i < nrow; ++i) {
    out_result[i] = objective->ExpectedValue(probabilities + i * static_cast<int64_t>(ncol), 1);
  }
}

void Booster::GetOrdinalInfo(int32_t capacity, int32_t* out_num_thresholds, double* out_thresholds,
                             double* out_coefficients, double* out_center) const {
  SHARED_LOCK(mutex_)
  CHECK_NOTNULL(out_num_thresholds);
  const auto* objective = dynamic_cast<const OrdinalCDFLoss*>(boosting_->GetObjectiveFunction());
  *out_num_thresholds = objective == nullptr ? 0 : objective->num_outputs();
  if (objective == nullptr || capacity < objective->num_outputs()) {
    return;
  }
  if (out_thresholds != nullptr) {
    std::copy(objective->thresholds().begin(), objective->thresholds().end(), out_thresholds);
  }
  if (out_coefficients != nullptr) {
    std::copy(objective->coefficients().begin(), objective->coefficients().end(), out_coefficients);
  }
  if (out_center != nullptr) {
    *out_center = objective->center();
  }
}

int FLC_BoosterOrdinalExpectedValue(BoosterHandle handle,
                                    const double* probabilities,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int data_on_device,
                                    void* stream,
                                    double* out_result) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterOrdinalExpectedValue: handle must be non-null");
  }
  reinterpret_cast<Booster*>(handle)->OrdinalExpectedValue(probabilities, nrow, ncol, data_on_device, stream,
                                                           out_result);
  API_END();
}

int FLC_BoosterPredictOrdinalMeanForMatCUDA(BoosterHandle handle,
                                            const void* data,
                                            int data_type,
                                            int64_t nrow,
                                            int32_t ncol,
                                            int64_t row_stride,
                                            int64_t col_stride,
                                            int data_on_device,
                                            void* stream,
                                            int start_iteration,
                                            int num_iteration,
                                            const char* parameter,
                                            int deterministic,
                                            int64_t* out_len,
                                            double* out_result,
                                            int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)row_stride;
  (void)col_stride;
  (void)data_on_device;
  (void)stream;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForMatCUDA: handle must be non-null");
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForMatCUDA: out_len must be non-null");
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForMatCUDA: negative shape (%s rows, %d columns)",
               std::to_string(nrow).c_str(), ncol);
  }
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForMatCUDA: out_result must be non-null when nrow > 0");
  }
  if (nrow > 0 && ncol > 0 && data == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForMatCUDA: data must be non-null when nrow > 0 and ncol > 0");
  }
  static const Config default_config = Config::ForPrediction(nullptr);
  std::unique_ptr<Config> parsed;
  if (parameter != nullptr && parameter[0] != '\0') {
    parsed.reset(new Config());
    parsed->SetForPrediction(Config::Str2Map(parameter));
  }
  const Config& config = parsed != nullptr ? *parsed : default_config;
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictRequest request;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = ncol;
  request.row_stride = row_stride;
  request.col_stride = col_stride;
  request.on_device = data_on_device != 0;
  request.stream = reinterpret_cast<cudaStream_t>(stream);
  request.predict_type = C_API_PREDICT_NORMAL;
  request.deterministic = deterministic != 0;
  request.ordinal_mean = true;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictOrdinalMeanForCSRCUDA(BoosterHandle handle,
                                            const void* indptr,
                                            int indptr_type,
                                            const int32_t* indices,
                                            const void* data,
                                            int data_type,
                                            int64_t nindptr,
                                            int64_t nelem,
                                            int64_t num_col,
                                            int start_iteration,
                                            int num_iteration,
                                            const char* parameter,
                                            int deterministic,
                                            int64_t* out_len,
                                            double* out_result,
                                            int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)indptr;
  (void)indptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)nindptr;
  (void)nelem;
  (void)num_col;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSRCUDA: handle must be non-null");
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSRCUDA: out_len must be non-null");
  }
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                  "FLC_BoosterPredictOrdinalMeanForCSRCUDA");
  const int64_t nrow = nindptr - 1;
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSRCUDA: out_result must be non-null when nrow > 0");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDACSRPredictRequest request;
  request.indptr = indptr;
  request.indptr_type = indptr_type;
  request.indices = indices;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = static_cast<int32_t>(num_col);
  request.nelem = nelem;
  request.predict_type = C_API_PREDICT_NORMAL;
  request.deterministic = deterministic != 0;
  request.ordinal_mean = true;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSRCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictOrdinalMeanForCSCCUDA(BoosterHandle handle,
                                            const void* col_ptr,
                                            int col_ptr_type,
                                            const int32_t* indices,
                                            const void* data,
                                            int data_type,
                                            int64_t ncol_ptr,
                                            int64_t nelem,
                                            int64_t num_row,
                                            int start_iteration,
                                            int num_iteration,
                                            const char* parameter,
                                            int deterministic,
                                            int64_t* out_len,
                                            double* out_result,
                                            int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)col_ptr;
  (void)col_ptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)ncol_ptr;
  (void)nelem;
  (void)num_row;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSCCUDA: handle must be non-null");
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSCCUDA: out_len must be non-null");
  }
  Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem,
                                  "FLC_BoosterPredictOrdinalMeanForCSCCUDA");
  const int32_t ncol = static_cast<int32_t>(ncol_ptr - 1);
  if (num_row > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForCSCCUDA: out_result must be non-null when num_row > 0");
  }
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem,
                           "FLC_BoosterPredictOrdinalMeanForCSCCUDA");
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSCCUDA(start_iteration, num_iteration, C_API_PREDICT_NORMAL, num_row, ncol,
                              col_ptr, col_ptr_type, indices, data, data_type, config,
                              deterministic != 0, out_result, out_len, &stats, /*ordinal_mean=*/true);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterGetOrdinalInfo(BoosterHandle handle,
                              int32_t capacity,
                              int32_t* out_num_thresholds,
                              double* out_thresholds,
                              double* out_coefficients,
                              double* out_center) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterGetOrdinalInfo: handle must be non-null");
  }
  reinterpret_cast<Booster*>(handle)->GetOrdinalInfo(capacity, out_num_thresholds, out_thresholds,
                                                     out_coefficients, out_center);
  API_END();
}

int FLC_BoosterPGBMIntervals(const double* mean,
                             const double* variance,
                             int64_t nrow,
                             double alpha,
                             double* out_lower,
                             double* out_upper) {
  API_BEGIN();
  if (nrow < 0) {
    Log::Fatal("FLC_BoosterPGBMIntervals: nrow must be >= 0 (got %" PRId64 ").", nrow);
  }
  const double half_alpha = 0.5 * alpha;
  if (!std::isfinite(alpha) || !(alpha > 0.0 && alpha < 1.0) || !(half_alpha > 0.0)) {
    Log::Fatal("FLC_BoosterPGBMIntervals: alpha must be finite and strictly in (0, 1) with 0.5 * alpha > 0, got %g.",
               alpha);
  }
  const double z = Falcata::DistNormalInvSF(half_alpha);
  if (!std::isfinite(z)) {
    Log::Fatal("FLC_BoosterPGBMIntervals: alpha=%g produces a non-finite normal quantile.", alpha);
  }
  if (nrow == 0) {
    return 0;
  }
  if (mean == nullptr || variance == nullptr || out_lower == nullptr || out_upper == nullptr) {
    Log::Fatal("FLC_BoosterPGBMIntervals: input and output buffers must be non-null when nrow > 0.");
  }
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (nrow >= 512)
  for (int64_t i = 0; i < nrow; ++i) {
    const double m = mean[i];
    const double v = (variance[i] < 0.0) ? 0.0 : variance[i];
    const double half = z * std::sqrt(v);
    out_lower[i] = m - half;
    out_upper[i] = m + half;
  }
  API_END();
}

int FLC_BoosterPredictForMatCUDA(BoosterHandle handle,
                                  const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int64_t row_stride,
                                  int64_t col_stride,
                                  int data_on_device,
                                  void* stream,
                                  int predict_type,
                                  int start_iteration,
                                  int num_iteration,
                                  const char* parameter,
                                  int deterministic,
                                  int64_t* out_len,
                                  void* out_result,
                                  int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)row_stride;
  (void)col_stride;
  (void)data_on_device;
  (void)stream;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictForMatCUDA: negative shape (%s rows, %d columns)", std::to_string(nrow).c_str(),
               ncol);
  }
  // no parameters (the usual call): the defaults, set up once -- building a Config costs more than a small prediction
  static const Config default_config = Config::ForPrediction(nullptr);
  std::unique_ptr<Config> parsed;
  if (parameter != nullptr && parameter[0] != '\0') {
    parsed.reset(new Config());
    parsed->SetForPrediction(Config::Str2Map(parameter));
  }
  const Config& config = parsed != nullptr ? *parsed : default_config;
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictRequest request;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = ncol;
  request.row_stride = row_stride;
  request.col_stride = col_stride;
  request.on_device = data_on_device != 0;
  request.stream = reinterpret_cast<cudaStream_t>(stream);
  request.predict_type = predict_type;
  request.deterministic = deterministic != 0;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictContribToInputForMatCUDA(BoosterHandle handle,
                                               const void* data,
                                               int data_type,
                                               int64_t nrow,
                                               int32_t ncol,
                                               int64_t row_stride,
                                               int64_t col_stride,
                                               int data_on_device,
                                               void* stream,
                                               int start_iteration,
                                               int num_iteration,
                                               const char* parameter,
                                               int deterministic,
                                               const int32_t* column_sources,
                                               int32_t num_source_columns,
                                               int out_on_device,
                                               int64_t* out_len,
                                               double* out_result,
                                               int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)row_stride;
  (void)col_stride;
  (void)data_on_device;
  (void)stream;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)column_sources;
  (void)num_source_columns;
  (void)out_on_device;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictContribToInputForMatCUDA: negative shape (%s rows, %d columns)",
               std::to_string(nrow).c_str(), ncol);
  }
  if (nrow > 0 && ncol > 0 && data == nullptr) {
    Log::Fatal("FLC_BoosterPredictContribToInputForMatCUDA: data cannot be null");
  }
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictContribToInputForMatCUDA: out_result cannot be null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictRequest request;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = ncol;
  request.row_stride = row_stride;
  request.col_stride = col_stride;
  request.on_device = data_on_device != 0;
  request.out_on_device = (data_on_device == 0) && (out_on_device != 0);
  request.out_on_host = (data_on_device != 0) && (out_on_device == 0);
  request.stream = reinterpret_cast<cudaStream_t>(stream);
  request.predict_type = C_API_PREDICT_CONTRIB;
  request.deterministic = deterministic != 0;
  request.fold_contrib_to_input = true;
  request.column_sources = column_sources;
  request.num_source_columns = num_source_columns;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictForCSRCUDA(BoosterHandle handle,
                                 const void* indptr,
                                 int indptr_type,
                                 const int32_t* indices,
                                 const void* data,
                                 int data_type,
                                 int64_t nindptr,
                                 int64_t nelem,
                                 int64_t num_col,
                                 int predict_type,
                                 int start_iteration,
                                 int num_iteration,
                                 const char* parameter,
                                 int deterministic,
                                 int64_t* out_len,
                                 void* out_result,
                                 int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)indptr;
  (void)indptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)nindptr;
  (void)nelem;
  (void)num_col;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_BoosterPredictForCSRCUDA");
  const int64_t nrow = nindptr - 1;
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDACSRPredictRequest request;
  request.indptr = indptr;
  request.indptr_type = indptr_type;
  request.indices = indices;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = static_cast<int32_t>(num_col);
  request.nelem = nelem;
  request.predict_type = predict_type;
  request.deterministic = deterministic != 0;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSRCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictContribToInputForCSRCUDA(BoosterHandle handle,
                                               const void* indptr,
                                               int indptr_type,
                                               const int32_t* indices,
                                               const void* data,
                                               int data_type,
                                               int64_t nindptr,
                                               int64_t nelem,
                                               int64_t num_col,
                                               int start_iteration,
                                               int num_iteration,
                                               const char* parameter,
                                               int deterministic,
                                               const int32_t* column_sources,
                                               int32_t num_source_columns,
                                               int64_t* out_len,
                                               double* out_result,
                                               int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)indptr;
  (void)indptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)nindptr;
  (void)nelem;
  (void)num_col;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)column_sources;
  (void)num_source_columns;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                  "FLC_BoosterPredictContribToInputForCSRCUDA");
  const int64_t nrow = nindptr - 1;
  if (nrow > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictContribToInputForCSRCUDA: out_result cannot be null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDACSRPredictRequest request;
  request.indptr = indptr;
  request.indptr_type = indptr_type;
  request.indices = indices;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = static_cast<int32_t>(num_col);
  request.nelem = nelem;
  request.predict_type = C_API_PREDICT_CONTRIB;
  request.deterministic = deterministic != 0;
  request.fold_contrib_to_input = true;
  request.column_sources = column_sources;
  request.num_source_columns = num_source_columns;
  request.out = out_result;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSRCUDA(start_iteration, num_iteration, config, request, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictForCSCCUDA(BoosterHandle handle,
                                 const void* col_ptr,
                                 int col_ptr_type,
                                 const int32_t* indices,
                                 const void* data,
                                 int data_type,
                                 int64_t ncol_ptr,
                                 int64_t nelem,
                                 int64_t num_row,
                                 int predict_type,
                                 int start_iteration,
                                 int num_iteration,
                                 const char* parameter,
                                 int deterministic,
                                 int64_t* out_len,
                                 void* out_result,
                                 int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)col_ptr;
  (void)col_ptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)ncol_ptr;
  (void)nelem;
  (void)num_row;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem, "FLC_BoosterPredictForCSCCUDA");
  const int32_t ncol = static_cast<int32_t>(ncol_ptr - 1);
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_BoosterPredictForCSCCUDA");
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSCCUDA(start_iteration, num_iteration, predict_type, num_row, ncol,
                              col_ptr, col_ptr_type, indices, data, data_type, config,
                              deterministic != 0, out_result, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictContribToInputForCSCCUDA(BoosterHandle handle,
                                               const void* col_ptr,
                                               int col_ptr_type,
                                               const int32_t* indices,
                                               const void* data,
                                               int data_type,
                                               int64_t ncol_ptr,
                                               int64_t nelem,
                                               int64_t num_row,
                                               int start_iteration,
                                               int num_iteration,
                                               const char* parameter,
                                               int deterministic,
                                               const int32_t* column_sources,
                                               int32_t num_source_columns,
                                               int64_t* out_len,
                                               double* out_result,
                                               int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)col_ptr;
  (void)col_ptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)ncol_ptr;
  (void)nelem;
  (void)num_row;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)column_sources;
  (void)num_source_columns;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem,
                                  "FLC_BoosterPredictContribToInputForCSCCUDA");
  const int32_t ncol = static_cast<int32_t>(ncol_ptr - 1);
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem,
                           "FLC_BoosterPredictContribToInputForCSCCUDA");
  if (num_row > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictContribToInputForCSCCUDA: out_result cannot be null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCSCCUDA(start_iteration, num_iteration, C_API_PREDICT_CONTRIB, num_row, ncol,
                              col_ptr, col_ptr_type, indices, data, data_type, config,
                              deterministic != 0, out_result, out_len, &stats,
                              /*ordinal_mean=*/false, /*fold_contrib_to_input=*/true, column_sources,
                              num_source_columns);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictSparseOutputCUDA(BoosterHandle handle,
                                       const void* indptr,
                                       int indptr_type,
                                       const int32_t* indices,
                                       const void* data,
                                       int data_type,
                                       int64_t nindptr,
                                       int64_t nelem,
                                       int64_t num_col_or_row,
                                       int predict_type,
                                       int start_iteration,
                                       int num_iteration,
                                       const char* parameter,
                                       int matrix_type,
                                       int deterministic,
                                       int64_t* out_len,
                                       void** out_indptr,
                                       int32_t** out_indices,
                                       void** out_data,
                                       int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)indptr;
  (void)indptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)nindptr;
  (void)nelem;
  (void)num_col_or_row;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)matrix_type;
  (void)deterministic;
  (void)out_len;
  (void)out_indptr;
  (void)out_indices;
  (void)out_data;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  int64_t nrow = 0;
  int32_t ncol = 0;
  if (matrix_type == C_API_MATRIX_TYPE_CSR) {
    if (num_col_or_row <= 0) {
      Log::Fatal("The number of columns should be greater than zero.");
    } else if (num_col_or_row >= INT32_MAX) {
      Log::Fatal("The number of columns should be smaller than INT32_MAX.");
    }
    Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in CSR matrix");
    Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                    "FLC_BoosterPredictSparseOutputCUDA");
    nrow = nindptr - 1;
    ncol = static_cast<int32_t>(num_col_or_row);
  } else if (matrix_type == C_API_MATRIX_TYPE_CSC) {
    Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in CSC matrix");
    Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                    "FLC_BoosterPredictSparseOutputCUDA");
    CheckCSCRowIndicesSorted(indptr, indptr_type, indices, nindptr, nelem, "FLC_BoosterPredictSparseOutputCUDA");
    nrow = num_col_or_row;
    ncol = static_cast<int32_t>(nindptr - 1);
  } else {
    Log::Fatal("Unknown matrix type in FLC_BoosterPredictSparseOutputCUDA");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictSparseOutputCUDA(start_iteration, num_iteration, predict_type, matrix_type, nrow, ncol,
                                       indptr, indptr_type, indices, data, data_type, nelem, config,
                                       deterministic != 0, out_len, out_indptr, out_indices, out_data, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoostersPredictForMatCUDA(int num_jobs,
                                   const BoosterHandle* handles,
                                   const void* const* data,
                                   int data_type,
                                   const int32_t* nrow,
                                   const int32_t* ncol,
                                   const int32_t* row_stride,
                                   const int32_t* col_stride,
                                   int data_on_device,
                                   void* stream,
                                   int predict_type,
                                   const int* start_iteration,
                                   const int* num_iteration,
                                   const char* parameter,
                                   int deterministic,
                                   void* const* out_result,
                                   int64_t* out_len) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)num_jobs;
  (void)handles;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)row_stride;
  (void)col_stride;
  (void)data_on_device;
  (void)stream;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_result;
  (void)out_len;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (num_jobs < 0) {
    Log::Fatal("FLC_BoostersPredictForMatCUDA: negative number of jobs (%d)", num_jobs);
  }
  if (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) {
    Log::Fatal("FLC_BoostersPredictForMatCUDA: predicts normal or raw scores (C_API_PREDICT_NORMAL or "
               "C_API_PREDICT_RAW_SCORE), got predict_type %d", predict_type);
  }
  std::unique_ptr<Config> parsed;
  Config defaults;
  if (parameter != nullptr && parameter[0] != '\0') {
    parsed.reset(new Config());
    parsed->SetForPrediction(Config::Str2Map(parameter));
  }
  const Config& config = parsed != nullptr ? *parsed : defaults;
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  // each distinct booster is locked once, in address order (two batches never wait on each other's locks)
  std::vector<const Booster*> boosters;
  for (int i = 0; i < num_jobs; ++i) {
    if (handles[i] == nullptr) {
      Log::Fatal("FLC_BoostersPredictForMatCUDA: booster handle %d is null", i);
    }
    if (nrow[i] < 0 || ncol[i] < 0) {
      Log::Fatal("FLC_BoostersPredictForMatCUDA: job %d has a negative shape", i);
    }
    boosters.push_back(reinterpret_cast<const Booster*>(handles[i]));
  }
  std::sort(boosters.begin(), boosters.end());
  boosters.erase(std::unique(boosters.begin(), boosters.end()), boosters.end());
  std::vector<std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>>> locks;
  for (const Booster* b : boosters) {
    locks.push_back(b->SharedLock());
  }
  std::vector<Falcata::CUDAPredictJob> jobs(num_jobs);
  for (int i = 0; i < num_jobs; ++i) {
    jobs[i] = reinterpret_cast<const Booster*>(handles[i])->CUDAJob(
        start_iteration[i], num_iteration[i], config, predict_type, data[i], nrow[i], ncol[i], row_stride[i],
        col_stride[i], out_result[i], &out_len[i]);
  }
  Falcata::CUDAPredictRequest common;
  common.data_type = data_type;
  common.on_device = data_on_device != 0;
  common.stream = reinterpret_cast<cudaStream_t>(stream);
  common.predict_type = predict_type;
  common.device_id = config.gpu_device_id;
  common.deterministic = deterministic != 0;
  Falcata::CUDAPredictStats stats;
  Falcata::CUDAPredictor::PredictMany(jobs, common, &stats);
  int active_dev = -1;
  if (cudaGetDevice(&active_dev) != cudaSuccess) {
    cudaGetLastError();
    active_dev = -1;
  }
  Falcata::CudaPredictorLoadedTracker::Instance().MarkLoaded(common.device_id, active_dev);
#endif  // USE_CUDA
  API_END();
}

int FLC_BoostersPredictForMat(int num_jobs,
                              const BoosterHandle* handles,
                              const void* const* data,
                              int data_type,
                              const int32_t* nrow,
                              const int32_t* ncol,
                              const int* is_row_major,
                              int predict_type,
                              const int* start_iteration,
                              const int* num_iteration,
                              const char* parameter,
                              double* const* out_result,
                              int64_t* out_len) {
  API_BEGIN();
  if (num_jobs < 0) {
    Log::Fatal("FLC_BoostersPredictForMat: negative number of jobs (%d)", num_jobs);
  }
  if (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) {
    Log::Fatal("FLC_BoostersPredictForMat: predicts normal or raw scores (C_API_PREDICT_NORMAL or "
               "C_API_PREDICT_RAW_SCORE), got predict_type %d", predict_type);
  }
  if (num_jobs == 0) {
    return 0;
  }
  CHECK_NOTNULL(handles);
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(nrow);
  CHECK_NOTNULL(ncol);
  CHECK_NOTNULL(is_row_major);
  CHECK_NOTNULL(start_iteration);
  CHECK_NOTNULL(num_iteration);
  CHECK_NOTNULL(out_result);
  CHECK_NOTNULL(out_len);
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_BoostersPredictForMat: data_type must be C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64, got %d",
               data_type);
  }
  std::vector<const Booster*> boosters;
  boosters.reserve(static_cast<size_t>(num_jobs));
  for (int i = 0; i < num_jobs; ++i) {
    if (handles[i] == nullptr) {
      Log::Fatal("FLC_BoostersPredictForMat: booster handle %d is null", i);
    }
    if (nrow[i] < 0 || ncol[i] < 0) {
      Log::Fatal("FLC_BoostersPredictForMat: job %d has a negative shape (%d rows, %d cols)", i, nrow[i], ncol[i]);
    }
    if (nrow[i] > 0) {
      if (ncol[i] > 0 && data[i] == nullptr) {
        Log::Fatal("FLC_BoostersPredictForMat: job %d input data is null", i);
      }
      if (out_result[i] == nullptr) {
        Log::Fatal("FLC_BoostersPredictForMat: job %d output buffer is null", i);
      }
    }
    boosters.push_back(reinterpret_cast<const Booster*>(handles[i]));
  }

  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);

  // Lock each distinct booster once in pointer order (deadlock-free across concurrent batches).
  std::sort(boosters.begin(), boosters.end());
  boosters.erase(std::unique(boosters.begin(), boosters.end()), boosters.end());
  std::vector<std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>>> locks;
  locks.reserve(boosters.size());
  for (const Booster* b : boosters) {
    locks.push_back(b->SharedLock());
  }

  const auto run_job = [&](int i, int num_threads) {
    reinterpret_cast<const Booster*>(handles[i])->PredictDenseMatUnlocked(
        start_iteration[i], num_iteration[i], predict_type, data[i], data_type,
        nrow[i], ncol[i], is_row_major[i], config, out_result[i], &out_len[i], num_threads);
  };
  // A job larger than one thread's share of the batch gets every thread to itself; the others run one per thread.
  const int max_threads = Falcata::ResolvePredictThreads(config.num_threads);
  std::vector<int64_t> work(static_cast<size_t>(num_jobs));
  int64_t total_work = 0;
  for (int i = 0; i < num_jobs; ++i) {
    work[static_cast<size_t>(i)] = reinterpret_cast<const Booster*>(handles[i])->PredictWorkUnlocked(
        start_iteration[i], num_iteration[i], nrow[i]);
    total_work += work[static_cast<size_t>(i)];
  }
  std::vector<int> single_thread_jobs;
  int64_t single_thread_work = 0;
  int32_t single_thread_rows = 0;
  for (int i = 0; i < num_jobs; ++i) {
    const int64_t job_work = work[static_cast<size_t>(i)];
    if (job_work <= total_work / max_threads ||
        Falcata::ChoosePredictBatchThreads(max_threads, nrow[i], job_work) <= 1) {
      single_thread_jobs.push_back(i);
      single_thread_work += job_work;
      single_thread_rows = static_cast<int32_t>(
          std::min<int64_t>(std::numeric_limits<int32_t>::max(), static_cast<int64_t>(single_thread_rows) + nrow[i]));
    } else {
      run_job(i, max_threads);
    }
  }
  const int num_single = static_cast<int>(single_thread_jobs.size());
  // 1 or max_threads, never a smaller team (see c_api_predict_batch_threads.hpp).
  const int num_workers = (num_single <= 1) ? 1 : Falcata::ChoosePredictBatchThreads(
      max_threads, single_thread_rows, single_thread_work);
  if (num_workers <= 1) {
    for (const int i : single_thread_jobs) {
      run_job(i, 1);
    }
  } else {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(num_workers) schedule(dynamic, 1)
    for (int j = 0; j < num_single; ++j) {
      OMP_LOOP_EX_BEGIN();
      run_job(single_thread_jobs[static_cast<size_t>(j)], 1);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
  API_END();
}

int FLC_BoostersPredictForMatMetal(int num_jobs,
                                   const BoosterHandle* handles,
                                   const void* const* data,
                                   int data_type,
                                   const int32_t* nrow,
                                   const int32_t* ncol,
                                   const int* is_row_major,
                                   int predict_type,
                                   const int* start_iteration,
                                   const int* num_iteration,
                                   const char* parameter,
                                   int deterministic,
                                   double* const* out_result,
                                   int64_t* out_len) {
  API_BEGIN();
#ifndef USE_METAL
  (void)num_jobs;
  (void)handles;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_result;
  (void)out_len;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (num_jobs < 0) {
    Log::Fatal("FLC_BoostersPredictForMatMetal: negative number of jobs (%d)", num_jobs);
  }
  if (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) {
    Log::Fatal("FLC_BoostersPredictForMatMetal: predicts normal or raw scores (C_API_PREDICT_NORMAL or "
               "C_API_PREDICT_RAW_SCORE), got predict_type %d", predict_type);
  }
  if (num_jobs == 0) {
    return 0;
  }
  if (!Falcata::MetalPredictor::IsAvailable()) {
    Log::Fatal("FLC_BoostersPredictForMatMetal: Metal predictor is not available on this device");
  }
  CHECK_NOTNULL(handles);
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(nrow);
  CHECK_NOTNULL(ncol);
  CHECK_NOTNULL(is_row_major);
  CHECK_NOTNULL(start_iteration);
  CHECK_NOTNULL(num_iteration);
  CHECK_NOTNULL(out_result);
  CHECK_NOTNULL(out_len);
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_BoostersPredictForMatMetal: data_type must be C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64, got %d",
               data_type);
  }
  Falcata::CheckDensePredictInput(data_type, 0);

  Config config;
  if (parameter != nullptr && parameter[0] != '\0') {
    config.SetForPrediction(Config::Str2Map(parameter));
  } else {
    config = Config::ForPrediction(nullptr);
  }
  config.deterministic = config.deterministic || (deterministic != 0);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);

  // Lock each distinct booster once in deterministic pointer order (deadlock-free across concurrent batches).
  std::vector<const Booster*> boosters;
  boosters.reserve(static_cast<size_t>(num_jobs));
  for (int i = 0; i < num_jobs; ++i) {
    if (handles[i] == nullptr) {
      Log::Fatal("FLC_BoostersPredictForMatMetal: booster handle %d is null", i);
    }
    if (nrow[i] < 0 || ncol[i] < 0) {
      Log::Fatal("FLC_BoostersPredictForMatMetal: job %d has a negative shape (%d rows, %d cols)",
                 i, nrow[i], ncol[i]);
    }
    if (nrow[i] > 0) {
      if (ncol[i] > 0 && data[i] == nullptr) {
        Log::Fatal("FLC_BoostersPredictForMatMetal: job %d input data is null", i);
      }
      if (out_result[i] == nullptr) {
        Log::Fatal("FLC_BoostersPredictForMatMetal: job %d output buffer is null", i);
      }
    }
    boosters.push_back(reinterpret_cast<const Booster*>(handles[i]));
  }
  std::sort(boosters.begin(), boosters.end());
  boosters.erase(std::unique(boosters.begin(), boosters.end()), boosters.end());
  std::vector<std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>>> locks;
  locks.reserve(boosters.size());
  for (const Booster* b : boosters) {
    locks.push_back(b->SharedLock());
  }

  const int orig_omp = config.num_threads;
  const int eff_omp = (orig_omp > 0) ? orig_omp : OMP_NUM_THREADS();
  const int num_workers = std::min(num_jobs, std::min(4, std::max(1, eff_omp)));
  if (num_workers <= 1) {
    for (int i = 0; i < num_jobs; ++i) {
      reinterpret_cast<const Booster*>(handles[i])->PredictMetalUnlocked(
          start_iteration[i], num_iteration[i], predict_type, data[i], data_type,
          nrow[i], ncol[i], is_row_major[i], config, out_result[i], &out_len[i]);
    }
  } else {
    const int worker_omp = std::max(1, eff_omp / num_workers);
    const Falcata::ScopedOmpNumThreads worker_omp_guard(worker_omp);

    std::atomic<int> next_job{0};
    std::mutex err_mtx;
    std::exception_ptr first_err;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_workers));
    struct ThreadJoinGuard {
      std::vector<std::thread>* vec;
      ~ThreadJoinGuard() {
        for (auto& t : *vec) {
          if (t.joinable()) t.join();
        }
      }
    } join_guard{&workers};
    for (int w = 0; w < num_workers; ++w) {
      workers.emplace_back([&, worker_omp]() {
        OMP_SET_NUM_THREADS(worker_omp);
        while (true) {
          const int i = next_job.fetch_add(1, std::memory_order_relaxed);
          if (i >= num_jobs) break;
          {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (first_err != nullptr) break;
          }
          try {
            reinterpret_cast<const Booster*>(handles[i])->PredictMetalUnlocked(
                start_iteration[i], num_iteration[i], predict_type, data[i], data_type,
                nrow[i], ncol[i], is_row_major[i], config, out_result[i], &out_len[i]);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (first_err == nullptr) {
              first_err = std::current_exception();
            }
            break;
          }
        }
      });
    }
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    if (first_err != nullptr) {
      std::rethrow_exception(first_err);
    }
  }
#endif  // USE_METAL
  API_END();
}

int FLC_EnsembleAggregatePredictions(const double* raw_margins,
                                     int64_t nrow,
                                     int32_t num_members,
                                     int agg_mode,
                                     int is_binary,
                                     int raw_score,
                                     const double* weights,
                                     const double* prior_deltas,
                                     const double* sigmoids,
                                     int is_device,
                                     int device_id,
                                     void* cuda_stream,
                                     int num_threads,
                                     double* out) {
  API_BEGIN();
  Falcata::EnsembleAggregatePredictions(
      raw_margins, nrow, num_members, agg_mode, is_binary, raw_score,
      weights, prior_deltas, sigmoids, is_device, device_id, cuda_stream, num_threads, out, nullptr,
      "FLC_EnsembleAggregatePredictions");
  API_END();
}

int FLC_EnsembleAggregatePredictionsEx(const double* raw_margins,
                                       int64_t nrow,
                                       int32_t num_members,
                                       int agg_mode,
                                       int is_binary,
                                       int raw_score,
                                       const double* weights,
                                       const double* prior_deltas,
                                       const double* sigmoids,
                                       const double* member_scales,
                                       int is_device,
                                       int device_id,
                                       void* cuda_stream,
                                       int num_threads,
                                       double* out) {
  API_BEGIN();
  Falcata::EnsembleAggregatePredictions(
      raw_margins, nrow, num_members, agg_mode, is_binary, raw_score,
      weights, prior_deltas, sigmoids, is_device, device_id, cuda_stream, num_threads, out, member_scales,
      "FLC_EnsembleAggregatePredictionsEx");
  API_END();
}

int FLC_EnsembleComputeRFSliceScales(const int32_t* member_num_trees,
                                     const int32_t* member_is_rf,
                                     int32_t num_members,
                                     int32_t start_iteration,
                                     int32_t num_iteration,
                                     double* out_scales,
                                     int* out_any_scaled) {
  API_BEGIN();
  Falcata::ComputeEnsembleRFSliceScales(
      member_num_trees, member_is_rf, num_members, start_iteration, num_iteration, out_scales, out_any_scaled);
  API_END();
}

namespace {
int BoosterPredictEnsembleAggCUDAImpl(const char* api_name,
                                      BoosterHandle handle,
                                      const void* data,
                                      int data_type,
                                      int64_t nrow,
                                      int32_t ncol,
                                      int64_t row_stride,
                                      int64_t col_stride,
                                      int data_on_device,
                                      void* stream,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int deterministic,
                                      int agg_mode,
                                      int is_binary,
                                      int raw_score,
                                      const double* weights,
                                      const double* prior_deltas,
                                      const double* sigmoids,
                                      const double* member_scales,
                                      int out_on_device,
                                      double* out_result,
                                      int64_t* out_len) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)row_stride;
  (void)col_stride;
  (void)data_on_device;
  (void)stream;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)agg_mode;
  (void)is_binary;
  (void)raw_score;
  (void)weights;
  (void)prior_deltas;
  (void)sigmoids;
  (void)member_scales;
  (void)out_on_device;
  (void)out_result;
  (void)out_len;
  Log::Fatal("%s requires a CUDA build of Falcata", api_name);
#else
  if (handle == nullptr) {
    Log::Fatal("%s: booster handle is null", api_name);
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("%s: negative shape (%" PRId64 " rows, %d columns)", api_name, nrow, ncol);
  }
  if (data_on_device != 0 && data_on_device != 1) {
    Log::Fatal("%s: data_on_device (%d) must be 0 or 1", api_name, data_on_device);
  }
  if (out_on_device != 0 && out_on_device != 1) {
    Log::Fatal("%s: out_on_device (%d) must be 0 or 1", api_name, out_on_device);
  }
  using Falcata::gpuAssert;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const int32_t num_members = ref_booster->GetBoosting()->NumberOfClasses();
  Falcata::ensemble_agg_detail::ValidateEnsembleAggArgs(
      api_name,
      reinterpret_cast<const double*>(nrow > 0 ? static_cast<uintptr_t>(1) : uintptr_t{0}),
      nrow, num_members, agg_mode, is_binary, raw_score, weights, prior_deltas, sigmoids, out_result, member_scales);
  const int64_t expected_out_len =
      (agg_mode == Falcata::kEnsembleAggMembers) ? (nrow * static_cast<int64_t>(num_members)) : nrow;
  if (out_len != nullptr) {
    *out_len = expected_out_len;
  }
  if (nrow == 0) {
    return 0;
  }
  if (const char* missing_driver = Falcata::CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }

  static const Config default_config = Config::ForPrediction(nullptr);
  std::unique_ptr<Config> parsed;
  if (parameter != nullptr && parameter[0] != '\0') {
    parsed.reset(new Config());
    parsed->SetForPrediction(Config::Str2Map(parameter));
  }
  const Config& config = parsed != nullptr ? *parsed : default_config;
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);

  int device_id = config.gpu_device_id;
  if (data_on_device != 0 && data != nullptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, data) == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
      device_id = attr.device;
    } else {
      (void)cudaGetLastError();
    }
  }
  int prev_dev = -1;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&prev_dev));
  if (device_id < 0) {
    device_id = prev_dev;
  }
  struct DevGuard {
    int prev;
    bool switched;
    ~DevGuard() {
      if (switched && prev >= 0) {
        (void)cudaSetDevice(prev);
      }
    }
  } dev_guard{prev_dev, prev_dev != device_id};
  if (dev_guard.switched) {
    CUDASUCCESS_OR_FATAL(cudaSetDevice(device_id));
  }

  struct DevAlloc {
    double* ptr = nullptr;
    ~DevAlloc() {
      if (ptr != nullptr) {
        (void)cudaFree(ptr);
      }
    }
  };

  DevAlloc d_raw;
  const size_t raw_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(num_members) * sizeof(double);
  CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&d_raw.ptr), raw_bytes));

  Falcata::CUDAPredictRequest request;
  request.data = data;
  request.data_type = data_type;
  request.num_row = nrow;
  request.num_col = ncol;
  request.row_stride = row_stride;
  request.col_stride = col_stride;
  request.on_device = data_on_device != 0;
  request.out_on_device = true;
  request.device_id = device_id;
  request.stream = reinterpret_cast<cudaStream_t>(stream);
  request.predict_type = C_API_PREDICT_RAW_SCORE;
  request.deterministic = deterministic != 0;
  request.out = d_raw.ptr;

  int64_t raw_out_len = 0;
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictCUDA(start_iteration, num_iteration, config, request, &raw_out_len, &stats);

  cudaStream_t agg_stream = (data_on_device != 0) ? reinterpret_cast<cudaStream_t>(stream) : nullptr;
  if (out_on_device != 0) {
    Falcata::EnsembleAggregatePredictionsCUDA(
        d_raw.ptr, nrow, num_members, agg_mode, is_binary, raw_score,
        weights, prior_deltas, sigmoids, device_id, agg_stream, out_result, member_scales, api_name);
  } else {
    DevAlloc d_out;
    const size_t out_bytes = static_cast<size_t>(expected_out_len) * sizeof(double);
    CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&d_out.ptr), out_bytes));
    Falcata::EnsembleAggregatePredictionsCUDA(
        d_raw.ptr, nrow, num_members, agg_mode, is_binary, raw_score,
        weights, prior_deltas, sigmoids, device_id, agg_stream, d_out.ptr, member_scales, api_name);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(out_result, d_out.ptr, out_bytes, cudaMemcpyDeviceToHost, agg_stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(agg_stream));
  }
#endif  // USE_CUDA
  API_END();
}
}  // namespace

int FLC_BoosterPredictEnsembleAggCUDA(BoosterHandle handle,
                                      const void* data,
                                      int data_type,
                                      int64_t nrow,
                                      int32_t ncol,
                                      int64_t row_stride,
                                      int64_t col_stride,
                                      int data_on_device,
                                      void* stream,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int deterministic,
                                      int agg_mode,
                                      int is_binary,
                                      int raw_score,
                                      const double* weights,
                                      const double* prior_deltas,
                                      const double* sigmoids,
                                      int out_on_device,
                                      double* out_result,
                                      int64_t* out_len) {
  return BoosterPredictEnsembleAggCUDAImpl(
      "FLC_BoosterPredictEnsembleAggCUDA",
      handle, data, data_type, nrow, ncol, row_stride, col_stride, data_on_device, stream,
      start_iteration, num_iteration, parameter, deterministic, agg_mode, is_binary, raw_score,
      weights, prior_deltas, sigmoids, nullptr, out_on_device, out_result, out_len);
}

int FLC_BoosterPredictEnsembleAggCUDAEx(BoosterHandle handle,
                                        const void* data,
                                        int data_type,
                                        int64_t nrow,
                                        int32_t ncol,
                                        int64_t row_stride,
                                        int64_t col_stride,
                                        int data_on_device,
                                        void* stream,
                                        int start_iteration,
                                        int num_iteration,
                                        const char* parameter,
                                        int deterministic,
                                        int agg_mode,
                                        int is_binary,
                                        int raw_score,
                                        const double* weights,
                                        const double* prior_deltas,
                                        const double* sigmoids,
                                        const double* member_scales,
                                        int out_on_device,
                                        double* out_result,
                                        int64_t* out_len) {
  return BoosterPredictEnsembleAggCUDAImpl(
      "FLC_BoosterPredictEnsembleAggCUDAEx",
      handle, data, data_type, nrow, ncol, row_stride, col_stride, data_on_device, stream,
      start_iteration, num_iteration, parameter, deterministic, agg_mode, is_binary, raw_score,
      weights, prior_deltas, sigmoids, member_scales, out_on_device, out_result, out_len);
}

int FLC_BoosterPredictEnsembleAggMetal(BoosterHandle handle,
                                       const void* data,
                                       int data_type,
                                       int64_t nrow,
                                       int32_t ncol,
                                       int is_row_major,
                                       int start_iteration,
                                       int num_iteration,
                                       const char* parameter,
                                       int deterministic,
                                       int agg_mode,
                                       int is_binary,
                                       int raw_score,
                                       const double* weights,
                                       const double* prior_deltas,
                                       const double* sigmoids,
                                       const double* member_scales,
                                       double* out_result,
                                       int64_t* out_len) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)agg_mode;
  (void)is_binary;
  (void)raw_score;
  (void)weights;
  (void)prior_deltas;
  (void)sigmoids;
  (void)member_scales;
  (void)out_result;
  (void)out_len;
  Log::Fatal("FLC_BoosterPredictEnsembleAggMetal requires a Metal build of Falcata");
#else
  const char* api_name = "FLC_BoosterPredictEnsembleAggMetal";
  if (handle == nullptr) {
    Log::Fatal("%s: booster handle is null", api_name);
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("%s: negative shape (%" PRId64 " rows, %d columns)", api_name, nrow, ncol);
  }
  if (nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("%s: nrow (%" PRId64 ") exceeds int32 maximum", api_name, nrow);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("%s: data_type must be C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64, got %d", api_name, data_type);
  }
  Falcata::CheckDensePredictInput(data_type, ncol);
  if (nrow > 0 && ncol > 0 && data == nullptr) {
    Log::Fatal("%s: input data pointer is null", api_name);
  }
  if (!Falcata::MetalPredictor::IsAvailable()) {
    Log::Fatal("%s: Metal predictor is not available on this device", api_name);
  }

  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  auto lock = ref_booster->SharedLock();
  const int32_t num_members = ref_booster->GetBoosting()->NumberOfClasses();
  Falcata::ensemble_agg_detail::ValidateEnsembleAggArgs(
      api_name,
      reinterpret_cast<const double*>(nrow > 0 ? static_cast<uintptr_t>(1) : uintptr_t{0}),
      nrow, num_members, agg_mode, is_binary, raw_score, weights, prior_deltas, sigmoids, out_result, member_scales);
  if (nrow > 0 && num_members > 0 &&
      nrow > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(num_members)) {
    Log::Fatal("%s: raw prediction buffer size (%" PRId64 " x %d) overflows int64", api_name, nrow, num_members);
  }
  const int64_t expected_out_len =
      (agg_mode == Falcata::kEnsembleAggMembers) ? (nrow * static_cast<int64_t>(num_members)) : nrow;
  if (out_len != nullptr) {
    *out_len = expected_out_len;
  }
  if (nrow == 0) {
    return 0;
  }

  Config config;
  if (parameter != nullptr && parameter[0] != '\0') {
    config.SetForPrediction(Config::Str2Map(parameter));
  } else {
    config = Config::ForPrediction(nullptr);
  }
  config.deterministic = config.deterministic || (deterministic != 0);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);

  // Zero-scratch direct path when returning unmodified raw member margins.
  if (agg_mode == Falcata::kEnsembleAggMembers &&
      (is_binary == 0 || raw_score != 0) &&
      prior_deltas == nullptr && member_scales == nullptr) {
    int64_t raw_len = 0;
    ref_booster->PredictMetalUnlocked(
        start_iteration, num_iteration, C_API_PREDICT_RAW_SCORE,
        data, data_type, static_cast<int32_t>(nrow), ncol, is_row_major,
        config, out_result, &raw_len);
    CHECK_EQ(raw_len, expected_out_len);
    return 0;
  }

  const size_t in_elem_bytes = (data_type == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);

  // Bound raw-margin scratch buffer to 64 MiB for row-major non-rank modes;
  // rank_mean requires all nrow rows at once and col-major cannot be sliced by contiguous row offsets.
  int64_t chunk_rows = nrow;
  if (agg_mode != Falcata::kEnsembleAggRankMean && is_row_major != 0) {
    constexpr int64_t kMaxScratchElems = (64LL << 20) / static_cast<int64_t>(sizeof(double));
    const int64_t max_rows = std::max<int64_t>(1, kMaxScratchElems / static_cast<int64_t>(num_members));
    chunk_rows = std::min<int64_t>(nrow, max_rows);
  }
  // Page-aligned raw-margin scratch buffer so Metal GPU aggregation wraps it zero-copy (NoCopy) on UMA.
  const size_t raw_buf_bytes =
      static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_members) * sizeof(double);
  const size_t page_size = static_cast<size_t>(getpagesize());
  const size_t aligned_raw_bytes = ((raw_buf_bytes + page_size - 1) / page_size) * page_size;
  struct AlignedFree {
    void operator()(double* p) const { std::free(p); }
  };
  void* raw_mem = nullptr;
  if (posix_memalign(&raw_mem, page_size, std::max(page_size, aligned_raw_bytes)) != 0 || raw_mem == nullptr) {
    Log::Fatal("%s: failed to allocate %zu bytes for raw prediction scratch buffer", api_name, aligned_raw_bytes);
  }
  std::unique_ptr<double, AlignedFree> raw_buf(reinterpret_cast<double*>(raw_mem));

  for (int64_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
    const int64_t nr = std::min<int64_t>(chunk_rows, nrow - r0);
    const void* chunk_data =
        (r0 == 0 || ncol == 0)
            ? data
            : static_cast<const void*>(static_cast<const uint8_t*>(data) +
                                       static_cast<size_t>(r0) * static_cast<size_t>(ncol) * in_elem_bytes);
    int64_t raw_len = 0;
    ref_booster->PredictMetalUnlocked(
        start_iteration, num_iteration, C_API_PREDICT_RAW_SCORE,
        chunk_data, data_type, static_cast<int32_t>(nr), ncol, is_row_major,
        config, raw_buf.get(), &raw_len);
    CHECK_EQ(raw_len, nr * static_cast<int64_t>(num_members));
    double* chunk_out =
        out_result + ((agg_mode == Falcata::kEnsembleAggMembers)
                          ? (static_cast<size_t>(r0) * static_cast<size_t>(num_members))
                          : static_cast<size_t>(r0));
    // Preserve bit-exact sequential FP64 aggregation when deterministic=true;
    // otherwise offload large batches to zero-copy Metal GPU double-double aggregation.
    const bool agg_done_metal =
        !config.deterministic &&
        Falcata::EnsembleAggregatePredictionsMetal(
            raw_buf.get(), nr, num_members, agg_mode, is_binary, raw_score,
            weights, prior_deltas, sigmoids, member_scales, chunk_out);
    if (!agg_done_metal) {
      Falcata::EnsembleAggregatePredictions(
          raw_buf.get(), nr, num_members, agg_mode, is_binary, raw_score,
          weights, prior_deltas, sigmoids, /*is_device=*/0, /*device_id=*/-1,
          /*cuda_stream=*/nullptr, config.num_threads, chunk_out, member_scales, api_name);
    }
  }
#endif  // USE_METAL
  API_END();
}

int FLC_HasCUDAPredictor(int* out) {
  API_BEGIN();
#ifdef USE_CUDA
  bool driver = true;
  // a driverless host must not reach the CUDA runtime (see CudaDriverShim)
  driver = Falcata::CudaDriverShim::MissingDriverMessage() == nullptr;
  int count = 0;
  if (driver && cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();  // consume the error: no usable device is an answer here, not a failure
    count = 0;
  }
  *out = count > 0 ? 1 : 0;
#else
  *out = 0;
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterCUDAPredictCostInputs(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int what,
                                      double* out_values) {
  API_BEGIN();
  // the split nodes need no parameter; the device state reads gpu_device_id alone (no Config: nothing else is
  // parsed, checked or probed)
  int gpu_device_id = -1;
  if ((what & 2) != 0 && parameter != nullptr && parameter[0] != '\0') {
    Config::GetInt(Config::Str2Map(parameter), "gpu_device_id", &gpu_device_id);
  }
  reinterpret_cast<Booster*>(handle)->CUDAPredictCostInputs(start_iteration, num_iteration, gpu_device_id, what,
                                                            out_values);
  API_END();
}

int FLC_HasMetalPredictor(int* out) {
  API_BEGIN();
#ifdef USE_METAL
  *out = Falcata::MetalPredictor::IsAvailable() ? 1 : 0;
#else
  *out = 0;
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterChoosePredictDeviceMetal(BoosterHandle handle,
                                        int64_t nrow,
                                        int32_t ncol,
                                        int in_itemsize,
                                        int predict_type,
                                        int start_iteration,
                                        int num_iteration,
                                        int* out_use_metal) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterChoosePredictDeviceMetal: booster handle is null");
  }
  reinterpret_cast<const Booster*>(handle)->ChoosePredictDeviceMetal(
      nrow, ncol, in_itemsize, predict_type, start_iteration, num_iteration, out_use_metal);
  API_END();
}

int FLC_BoosterPredictForMatMetal(BoosterHandle handle,
                                  const void* data,
                                  int data_type,
                                  int32_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  int predict_type,
                                  int start_iteration,
                                  int num_iteration,
                                  const char* parameter,
                                  int64_t* out_len,
                                  double* out_result) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_len;
  (void)out_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictForMatMetal: negative shape (%s rows, %d columns)",
               std::to_string(nrow).c_str(), ncol);
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictMetal(start_iteration, num_iteration, predict_type, data, data_type,
                            nrow, ncol, is_row_major, config, out_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterPredictLeafForMatMetal(BoosterHandle handle,
                                      const void* data,
                                      int data_type,
                                      int32_t nrow,
                                      int32_t ncol,
                                      int is_row_major,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_len,
                                      int32_t* out_result) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_len;
  (void)out_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictLeafForMatMetal: booster handle is null");
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictLeafForMatMetal: negative shape (%d rows, %d columns)", nrow, ncol);
  }
  CHECK_NOTNULL(out_len);
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictLeafMetal(start_iteration, num_iteration, data, data_type, nrow, ncol,
                                is_row_major, config, out_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterPredictForCSRMetal(BoosterHandle handle,
                                  const void* indptr,
                                  int indptr_type,
                                  const int32_t* indices,
                                  const void* data,
                                  int data_type,
                                  int64_t nindptr,
                                  int64_t nelem,
                                  int64_t num_col,
                                  int predict_type,
                                  int start_iteration,
                                  int num_iteration,
                                  const char* parameter,
                                  int64_t* out_len,
                                  double* out_result) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)indptr;
  (void)indptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)nindptr;
  (void)nelem;
  (void)num_col;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_len;
  (void)out_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictForCSRMetal: booster handle is null");
  }
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  CHECK_NOTNULL(out_len);
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  const int nrow = CheckedRowCount(nindptr - 1, "FLC_BoosterPredictForCSRMetal");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_BoosterPredictForCSRMetal");
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictCSRMetal(start_iteration, num_iteration, predict_type, nrow, static_cast<int32_t>(num_col),
                               indptr, indptr_type, indices, data, data_type, config, out_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterPredictForCSCMetal(BoosterHandle handle,
                                  const void* col_ptr,
                                  int col_ptr_type,
                                  const int32_t* indices,
                                  const void* data,
                                  int data_type,
                                  int64_t ncol_ptr,
                                  int64_t nelem,
                                  int64_t num_row,
                                  int predict_type,
                                  int start_iteration,
                                  int num_iteration,
                                  const char* parameter,
                                  int64_t* out_len,
                                  double* out_result) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)col_ptr;
  (void)col_ptr_type;
  (void)indices;
  (void)data;
  (void)data_type;
  (void)ncol_ptr;
  (void)nelem;
  (void)num_row;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_len;
  (void)out_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictForCSCMetal: booster handle is null");
  }
  CHECK_NOTNULL(out_len);
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem, "FLC_BoosterPredictForCSCMetal");
  const int ncol = CheckedRowCount(ncol_ptr - 1, "FLC_BoosterPredictForCSCMetal");
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_BoosterPredictForCSCMetal");
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictCSCMetal(start_iteration, num_iteration, predict_type,
                               CheckedRowCount(num_row, "FLC_BoosterPredictForCSCMetal"), ncol,
                               col_ptr, col_ptr_type, indices, data, data_type, config, out_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterPredictForMTLBuffer(BoosterHandle handle,
                                   void* in_mtl_buffer,
                                   int64_t in_byte_offset,
                                   int data_type,
                                   int32_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int predict_type,
                                   int start_iteration,
                                   int num_iteration,
                                   const char* parameter,
                                   void* out_mtl_buffer,
                                   int64_t out_byte_offset,
                                   int out_data_type,
                                   int64_t* out_len,
                                   void* out_host_result) {
  API_BEGIN();
#ifndef USE_METAL
  (void)handle;
  (void)in_mtl_buffer;
  (void)in_byte_offset;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_mtl_buffer;
  (void)out_byte_offset;
  (void)out_data_type;
  (void)out_len;
  (void)out_host_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictForMTLBuffer: booster handle is null");
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictForMTLBuffer: negative shape (%d rows, %d columns)", nrow, ncol);
  }
  CHECK_NOTNULL(out_len);
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictMTLBuffer(start_iteration, num_iteration, predict_type, in_mtl_buffer,
                                in_byte_offset, data_type, nrow, ncol, is_row_major, config,
                                out_mtl_buffer, out_byte_offset, out_data_type, out_host_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterChoosePredictDevice(BoosterHandle handle,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int in_itemsize,
                                   int predict_type,
                                   int start_iteration,
                                   int num_iteration,
                                   const char* parameter,
                                   int num_threads,
                                   int gpu_loaded_override,
                                   const double* cost_overrides,
                                   int* out_use_cuda,
                                   double* out_diagnostics) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterChoosePredictDevice: booster handle is null");
  }
  int gpu_device_id = -1;
  int resolved_threads = num_threads;
  if (parameter != nullptr && parameter[0] != '\0') {
    auto param_map = Config::Str2Map(parameter);
    Falcata::ParameterAlias::KeyAliasTransform(&param_map);
    Config::GetInt(param_map, "gpu_device_id", &gpu_device_id);
    if (resolved_threads <= 0) {
      int param_threads = 0;
      if (Config::GetInt(param_map, "num_threads", &param_threads) && param_threads > 0) {
        resolved_threads = param_threads;
      }
    }
  }
  reinterpret_cast<const Booster*>(handle)->ChoosePredictDevice(
      nrow, ncol, in_itemsize, predict_type, start_iteration, num_iteration,
      gpu_device_id, resolved_threads, gpu_loaded_override, cost_overrides,
      out_use_cuda, out_diagnostics);
  API_END();
}

int FLC_GetAutoCudaCostDefaults(double* out_costs) {
  API_BEGIN();
  if (out_costs == nullptr) {
    Log::Fatal("FLC_GetAutoCudaCostDefaults: out_costs is null");
  }
  Falcata::AutoCudaCostParams::ForHost().ToArray(out_costs);
  API_END();
}

int FLC_EvaluateAutoCudaCost(int64_t nrow,
                             int32_t ncol,
                             int in_itemsize,
                             int64_t out_bytes_per_row,
                             double splits_per_row,
                             double free_device_bytes,
                             int32_t num_trees,
                             int packed,
                             int loaded,
                             int threads,
                             const double* cost_overrides,
                             int* out_use_cuda,
                             double* out_diagnostics) {
  API_BEGIN();
  if (out_use_cuda == nullptr) {
    Log::Fatal("FLC_EvaluateAutoCudaCost: out_use_cuda is null");
  }
  if (nrow < 0 || ncol < 0 || in_itemsize < 0 || out_bytes_per_row < 0 || num_trees < 0) {
    Log::Fatal("FLC_EvaluateAutoCudaCost: shape and size inputs must be non-negative");
  }
  const Falcata::AutoCudaCostParams params = Falcata::AutoCudaCostParams::FromArrayOrDefault(cost_overrides);
  const Falcata::AutoCudaEstimate est = Falcata::EvaluateAutoCudaCost(
      nrow, ncol, in_itemsize, out_bytes_per_row, splits_per_row, free_device_bytes,
      num_trees, packed != 0, loaded != 0, std::max(1, threads), params);
  *out_use_cuda = est.use_cuda ? 1 : 0;
  if (out_diagnostics != nullptr) {
    out_diagnostics[0] = est.cpu_s;
    out_diagnostics[1] = est.cuda_s;
    out_diagnostics[2] = est.buffer_bytes;
    out_diagnostics[3] = est.free_device_bytes;
    out_diagnostics[4] = est.fits ? 1.0 : 0.0;
  }
  API_END();
}

int FLC_BoosterPredictForMatAutoEx(BoosterHandle handle,
                                   const void* data,
                                   int data_type,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int predict_type,
                                   int start_iteration,
                                   int num_iteration,
                                   const char* parameter,
                                   int device_mode,
                                   int deterministic,
                                   const double* cost_overrides,
                                   int* out_selected_backend,
                                   int64_t* out_cpu_rows,
                                   int64_t* out_cuda_rows,
                                   int64_t* out_metal_rows,
                                   size_t fallback_reason_buf_len,
                                   int64_t* out_fallback_reason_len,
                                   char* out_fallback_reason,
                                   double* out_diagnostics,
                                   int64_t* out_len,
                                   double* out_result) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: booster handle is null");
  }
  if (device_mode < 0 || device_mode > 3) {
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: invalid device_mode %d (expected 0=auto, 1=cpu, 2=cuda, 3=metal)",
               device_mode);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: data_type must be C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64");
  }
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: negative shape (%" PRId64 " rows, %d columns)", nrow, ncol);
  }
  CHECK_NOTNULL(out_len);
  if (nrow > 0) {
    CHECK_NOTNULL(out_result);
  }
  const int in_itemsize = (data_type == C_API_DTYPE_FLOAT64) ? 8 : 4;
  int use_cuda = 0;
  int use_metal = 0;
  if (device_mode == 2) {
    use_cuda = 1;
  } else if (device_mode == 3) {
    use_metal = 1;
  } else if (device_mode == 0) {
    int gpu_device_id = -1;
    int param_threads = 0;
    if (parameter != nullptr && parameter[0] != '\0') {
      auto param_map = Config::Str2Map(parameter);
      Falcata::ParameterAlias::KeyAliasTransform(&param_map);
      Config::GetInt(param_map, "gpu_device_id", &gpu_device_id);
      Config::GetInt(param_map, "num_threads", &param_threads);
    }
    reinterpret_cast<const Booster*>(handle)->ChoosePredictDevice(
        nrow, ncol, in_itemsize, predict_type, start_iteration, num_iteration,
        gpu_device_id, param_threads, -1, cost_overrides, &use_cuda, out_diagnostics);
    if (use_cuda == 0 && nrow <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      reinterpret_cast<const Booster*>(handle)->ChoosePredictDeviceMetal(
          nrow, ncol, in_itemsize, predict_type, start_iteration, num_iteration, &use_metal);
    }
  }
  if (device_mode != 0 && out_diagnostics != nullptr) {
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 5; ++i) {
      out_diagnostics[i] = nan_val;
    }
    out_diagnostics[5] = -1.0;
  }
  const int selected_backend = (use_cuda != 0) ? 2 : ((use_metal != 0) ? 3 : 1);
  if (out_selected_backend != nullptr) {
    *out_selected_backend = selected_backend;
  }
  int64_t cpu_rows = 0;
  int64_t cuda_rows = 0;
  int64_t metal_rows = 0;
  std::string fallback_reason;

  int ret = 0;
  if (use_cuda != 0) {
#ifndef USE_CUDA
    (void)deterministic;
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: CUDA prediction requested, but Falcata was not built with CUDA support");
#else
    const int64_t row_stride = (is_row_major != 0) ? static_cast<int64_t>(ncol) : 1;
    const int64_t col_stride = (is_row_major != 0) ? 1 : nrow;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      int64_t per_row = 0;
      ret = FLC_BoosterCalcNumPredict(handle, 1, predict_type, start_iteration, num_iteration, &per_row);
      if (ret == 0) {
        if (per_row > 0 && nrow > std::numeric_limits<int64_t>::max() / per_row) {
          Log::Fatal("FLC_BoosterPredictForMatAutoEx: leaf output size overflows int64");
        }
        const int64_t expected_len = per_row * nrow;
        std::vector<int32_t> leaf_i32(static_cast<size_t>(expected_len));
        int64_t written = 0;
        ret = FLC_BoosterPredictForMatCUDA(
            handle, data, data_type, nrow, ncol, row_stride, col_stride, 0, nullptr,
            predict_type, start_iteration, num_iteration, parameter, deterministic,
            &written, leaf_i32.data(), nullptr);
        if (ret == 0) {
          if (written != expected_len) {
            Log::Fatal("FLC_BoosterPredictForMatAutoEx: CUDA leaf predictor wrote %" PRId64 " values, expected %" PRId64,
                       written, expected_len);
          }
          *out_len = written;
          for (int64_t i = 0; i < written; ++i) {
            out_result[i] = static_cast<double>(leaf_i32[static_cast<size_t>(i)]);
          }
        }
      }
    } else {
      ret = FLC_BoosterPredictForMatCUDA(
          handle, data, data_type, nrow, ncol, row_stride, col_stride, 0, nullptr,
          predict_type, start_iteration, num_iteration, parameter, deterministic,
          out_len, out_result, nullptr);
    }
    if (ret == 0) {
      cuda_rows = nrow;
    }
#endif  // USE_CUDA
  } else if (use_metal != 0) {
#ifndef USE_METAL
    (void)deterministic;
    Log::Fatal("FLC_BoosterPredictForMatAutoEx: Metal prediction requested, but Falcata was not built with Metal support");
#else
    if (!Falcata::MetalPredictor::IsAvailable()) {
      Log::Fatal("FLC_BoosterPredictForMatAutoEx: Metal prediction requested, but no Metal GPU device is available");
    }
    if (nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_BoosterPredictForMatAutoEx: Metal prediction nrow (%" PRId64 ") exceeds int32 maximum", nrow);
    }
    if (nrow > 0 && ncol > 0) {
      CHECK_NOTNULL(data);
    }
    Config metal_cfg;
    if (parameter != nullptr && parameter[0] != '\0') {
      metal_cfg.SetForPrediction(Config::Str2Map(parameter));
    } else {
      metal_cfg = Config::ForPrediction(nullptr);
    }
    metal_cfg.deterministic = metal_cfg.deterministic || (deterministic != 0);
    const Falcata::ScopedOmpNumThreads omp_guard(metal_cfg.num_threads);
    Falcata::MetalPredictStats stats;
    reinterpret_cast<Booster*>(handle)->PredictMetal(
        start_iteration, num_iteration, predict_type, data, data_type,
        static_cast<int32_t>(nrow), ncol, is_row_major, metal_cfg, out_result, out_len, &stats);
    metal_rows = stats.metal_rows;
    cpu_rows = stats.cpu_rows;
    fallback_reason = std::move(stats.fallback_reason);
#endif  // USE_METAL
  } else {
    if (nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_BoosterPredictForMatAutoEx: CPU prediction nrow (%" PRId64 ") exceeds int32 maximum", nrow);
    }
    ret = FLC_BoosterPredictForMat(
        handle, data, data_type, static_cast<int32_t>(nrow), ncol, is_row_major,
        predict_type, start_iteration, num_iteration, parameter, out_len, out_result);
    if (ret == 0) {
      cpu_rows = nrow;
    }
  }
  if (out_cpu_rows != nullptr) {
    *out_cpu_rows = cpu_rows;
  }
  if (out_cuda_rows != nullptr) {
    *out_cuda_rows = cuda_rows;
  }
  if (out_metal_rows != nullptr) {
    *out_metal_rows = metal_rows;
  }
  if (out_fallback_reason_len != nullptr) {
    *out_fallback_reason_len = static_cast<int64_t>(fallback_reason.size() + 1);
  }
  if (out_fallback_reason != nullptr && fallback_reason_buf_len > 0) {
    const size_t copy_len = std::min(fallback_reason.size(), fallback_reason_buf_len - 1);
    if (copy_len > 0) {
      std::memcpy(out_fallback_reason, fallback_reason.data(), copy_len);
    }
    out_fallback_reason[copy_len] = '\0';
  }
  return ret;
  API_END();
}

int FLC_BoosterPredictForMatAuto(BoosterHandle handle,
                                 const void* data,
                                 int data_type,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int is_row_major,
                                 int predict_type,
                                 int start_iteration,
                                 int num_iteration,
                                 const char* parameter,
                                 int device_mode,
                                 int deterministic,
                                 const double* cost_overrides,
                                 int* out_used_cuda,
                                 double* out_diagnostics,
                                 int64_t* out_len,
                                 double* out_result) {
  int selected_backend = 0;
  int ret = FLC_BoosterPredictForMatAutoEx(
      handle, data, data_type, nrow, ncol, is_row_major, predict_type,
      start_iteration, num_iteration, parameter, device_mode, deterministic,
      cost_overrides, &selected_backend, nullptr, nullptr, nullptr,
      0, nullptr, nullptr, out_diagnostics, out_len, out_result);
  if (selected_backend != 0 && out_used_cuda != nullptr) {
    *out_used_cuda = (selected_backend == 2) ? 1 : 0;
  }
  return ret;
}

int FLC_BoosterPredictForMatSingleRow(BoosterHandle handle,
                                       const void* data,
                                       int data_type,
                                       int32_t ncol,
                                       int is_row_major,
                                       int predict_type,
                                       int start_iteration,
                                       int num_iteration,
                                       const char* parameter,
                                       int64_t* out_len,
                                       double* out_result) {
  API_BEGIN();
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictSingleRowDense(start_iteration, num_iteration, predict_type, data, data_type,
                                     ncol, is_row_major, config, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictForMatSingleRowFastInit(BoosterHandle handle,
                                               const int predict_type,
                                               const int start_iteration,
                                               const int num_iteration,
                                               const int data_type,
                                               const int32_t ncol,
                                               const char* parameter,
                                               FastConfigHandle *out_fastConfig) {
  API_BEGIN();
  Falcata::CheckDensePredictInput(data_type, ncol);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);

  std::unique_ptr<SingleRowPredictor> single_row_predictor =
    ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration, data_type, ncol, parameter);

  const Falcata::ScopedOmpNumThreads omp_guard(single_row_predictor->config.num_threads);

  *out_fastConfig = single_row_predictor.release();
  API_END();
}

int FLC_BoosterPredictForMatSingleRowFast(FastConfigHandle fastConfig_handle,
                                           const void* data,
                                           int64_t* out_len,
                                           double* out_result) {
  API_BEGIN();
  if (fastConfig_handle == nullptr) {
    Log::Fatal("FastConfig handle cannot be null.");
  }
  SingleRowPredictor* single_row_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  single_row_predictor->PredictDense(data, out_result, out_len);
  API_END();
}

int FLC_BoosterPredictForMatFastInit(BoosterHandle handle,
                                     const int predict_type,
                                     const int start_iteration,
                                     const int num_iteration,
                                     const int data_type,
                                     const int32_t ncol,
                                     const int is_row_major,
                                     const char* parameter,
                                     int64_t* out_num_pred_one_row,
                                     FastConfigHandle* out_fastConfig) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (out_fastConfig == nullptr) {
    Log::Fatal("out_fastConfig cannot be null.");
  }
  Falcata::CheckDensePredictInput(data_type, ncol);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);

  std::unique_ptr<SingleRowPredictor> fast_predictor =
      ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration,
                                          data_type, ncol, parameter, is_row_major);

  const Falcata::ScopedOmpNumThreads omp_guard(fast_predictor->config.num_threads);

  if (out_num_pred_one_row != nullptr) {
    *out_num_pred_one_row = fast_predictor->num_pred_in_one_row();
  }
  *out_fastConfig = fast_predictor.release();
  API_END();
}

int FLC_BoosterPredictForMatFast(FastConfigHandle fastConfig_handle,
                                 const void* data,
                                 const int32_t nrow,
                                 int64_t* out_len,
                                 double* out_result) {
  API_BEGIN();
  if (fastConfig_handle == nullptr) {
    Log::Fatal("FastConfig handle cannot be null.");
  }
  SingleRowPredictor* fast_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  fast_predictor->PredictDenseMat(data, nrow, out_result, out_len);
  API_END();
}


int FLC_BoosterPredictForMats(BoosterHandle handle,
                               const void** data,
                               int data_type,
                               int32_t nrow,
                               int32_t ncol,
                               int predict_type,
                               int start_iteration,
                               int num_iteration,
                               const char* parameter,
                               int64_t* out_len,
                               double* out_result) {
  API_BEGIN();
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictDenseRows(start_iteration, num_iteration, predict_type, data, data_type,
                                nrow, ncol, config, out_result, out_len);
  API_END();
}

#ifndef LGB_R_BUILD
void FLC_BoosterPredictForArrowChunkedArray(BoosterHandle handle,
                                             ArrowChunkedArray& chunked_array,
                                             int predict_type,
                                             int start_iteration,
                                             int num_iteration,
                                             const char* parameter,
                                             int64_t* out_len,
                                             double* out_result) {
  // Apply the configuration
  static const Config default_config = Config::ForPrediction(nullptr);
  std::unique_ptr<Config> parsed_config;
  if (parameter != nullptr && parameter[0] != '\0') {
    parsed_config.reset(new Config());
    parsed_config->SetForPrediction(Config::Str2Map(parameter));
  }
  const Config& config = parsed_config != nullptr ? *parsed_config : default_config;
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);

  // Validate row count first, then run direct columnar chunk-tiled prediction.
  const int32_t total_rows = CheckedRowCount(chunked_array.get_length(), "FLC_BoosterPredictForArrow");
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictArrow(start_iteration,
                            num_iteration,
                            predict_type,
                            total_rows,
                            chunked_array,
                            config,
                            out_result,
                            out_len);
}

[[deprecated("Use FLC_BoosterPredictForArrowStream instead.")]]
int FLC_BoosterPredictForArrow(BoosterHandle handle,
                                int64_t n_chunks,
                                ArrowArray* chunks,
                                ArrowSchema* schema,
                                int predict_type,
                                int start_iteration,
                                int num_iteration,
                                const char* parameter,
                                int64_t* out_len,
                                double* out_result) {
  API_BEGIN();
  Log::Warning("FLC_BoosterPredictForArrow is deprecated. Please use FLC_BoosterPredictForArrowStream instead.");
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  FLC_BoosterPredictForArrowChunkedArray(
    handle, chunked_array, predict_type, start_iteration, num_iteration, parameter, out_len, out_result);
  API_END();
}

int FLC_BoosterPredictForArrowStream(BoosterHandle handle,
                                      ArrowArrayStream* stream,
                                      int predict_type,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_len,
                                      double* out_result) {
  API_BEGIN();
  ArrowChunkedArray chunked_array(stream);
  FLC_BoosterPredictForArrowChunkedArray(
    handle, chunked_array, predict_type, start_iteration, num_iteration, parameter, out_len, out_result);
  API_END();
}

int FLC_BoosterPredictForArrowStreamMetal(BoosterHandle handle,
                                           ArrowArrayStream* stream,
                                           int predict_type,
                                           int start_iteration,
                                           int num_iteration,
                                           const char* parameter,
                                           int64_t* out_len,
                                           double* out_result) {
  API_BEGIN();
  struct ArrowStreamReleaseGuard {
    ArrowArrayStream* s;
    ~ArrowStreamReleaseGuard() {
      if (s != nullptr && s->release != nullptr) {
        s->release(s);
      }
    }
  } stream_guard{stream};
#ifndef USE_METAL
  (void)handle;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)out_len;
  (void)out_result;
  Log::Fatal("The Metal predictor requires a Metal build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictForArrowStreamMetal: booster handle is null");
  }
  CHECK_NOTNULL(out_len);
  stream_guard.s = nullptr;  // Ownership transferred to ArrowChunkedArray.
  ArrowChunkedArray chunked_array(stream);
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const int32_t total_rows = CheckedRowCount(chunked_array.get_length(), "FLC_BoosterPredictForArrowStreamMetal");
  ref_booster->PredictArrowMetal(start_iteration, num_iteration, predict_type, total_rows, chunked_array,
                                 config, out_result, out_len);
#endif  // USE_METAL
  API_END();
}

int FLC_BoosterPredictForArrowStreamCUDA(BoosterHandle handle,
                                         ArrowArrayStream* stream,
                                         int predict_type,
                                         int start_iteration,
                                         int num_iteration,
                                         const char* parameter,
                                         int deterministic,
                                         int64_t* out_len,
                                         void* out_result,
                                         int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)stream;
  (void)predict_type;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  ArrowChunkedArray chunked_array(stream);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictArrowCUDA(start_iteration, num_iteration, predict_type, chunked_array,
                                config, deterministic != 0, out_result, out_len, &stats);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA(BoosterHandle handle,
                                                    ArrowArrayStream* stream,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int deterministic,
                                                    int64_t* out_len,
                                                    double* out_result,
                                                    int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)stream;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA: handle must be non-null");
  }
  if (out_len == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA: out_len must be non-null");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  ArrowChunkedArray chunked_array(stream);
  if (chunked_array.get_length() > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA: out_result must be non-null when nrow > 0");
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictArrowCUDA(start_iteration, num_iteration, C_API_PREDICT_NORMAL, chunked_array,
                                config, deterministic != 0, out_result, out_len, &stats, /*ordinal_mean=*/true);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}

int FLC_BoosterPredictContribToInputForArrowStreamCUDA(BoosterHandle handle,
                                                       ArrowArrayStream* stream,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       const char* parameter,
                                                       int deterministic,
                                                       const int32_t* column_sources,
                                                       int32_t num_source_columns,
                                                       int64_t* out_len,
                                                       double* out_result,
                                                       int64_t* out_stats) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)stream;
  (void)start_iteration;
  (void)num_iteration;
  (void)parameter;
  (void)deterministic;
  (void)column_sources;
  (void)num_source_columns;
  (void)out_len;
  (void)out_result;
  (void)out_stats;
  Log::Fatal("The CUDA predictor requires a CUDA build of Falcata");
#else
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  ArrowChunkedArray chunked_array(stream);
  if (chunked_array.get_length() > 0 && out_result == nullptr) {
    Log::Fatal("FLC_BoosterPredictContribToInputForArrowStreamCUDA: out_result cannot be null");
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Falcata::CUDAPredictStats stats;
  ref_booster->PredictArrowCUDA(start_iteration, num_iteration, C_API_PREDICT_CONTRIB, chunked_array,
                                config, deterministic != 0, out_result, out_len, &stats,
                                /*ordinal_mean=*/false, /*fold_contrib_to_input=*/true, column_sources,
                                num_source_columns);
  if (out_stats != nullptr) {
    out_stats[0] = stats.forest_bytes;
    out_stats[1] = stats.scratch_bytes;
    out_stats[2] = stats.num_chunks;
    out_stats[3] = stats.chunk_rows;
  }
#endif  // USE_CUDA
  API_END();
}
#endif  // LGB_R_BUILD

int FLC_BoosterPredictForColumnArrays(BoosterHandle handle,
                                      int32_t nrow,
                                      int32_t ncol,
                                      const void* const* col_data,
                                      const uint8_t* const* col_na_mask,
                                      const int* col_dtypes,
                                      const int64_t* col_strides,
                                      const int* col_flags,
                                      int predict_type,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_len,
                                      double* out_result) {
  API_BEGIN();
  std::unique_ptr<Config> owned_config;
  const Config& config = GetPredictionConfig(parameter, &owned_config);
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  const auto cols = Falcata::ValidateAndBuildColumnDescs(
      nrow, ncol, col_data, col_na_mask, col_dtypes, col_strides, col_flags,
      "FLC_BoosterPredictForColumnArrays");
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictColumnArrays(start_iteration,
                                   num_iteration,
                                   predict_type,
                                   nrow,
                                   cols,
                                   config,
                                   out_result,
                                   out_len);
  API_END();
}

int FLC_BoosterPredictForColumnArraysFastInit(BoosterHandle handle,
                                              const int predict_type,
                                              const int start_iteration,
                                              const int num_iteration,
                                              const int32_t ncol,
                                              const char* parameter,
                                              int64_t* out_num_pred_one_row,
                                              FastConfigHandle* out_fastConfig) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (out_fastConfig == nullptr) {
    Log::Fatal("out_fastConfig cannot be null.");
  }
  if (ncol < 0) {
    Log::Fatal("FLC_BoosterPredictForColumnArraysFastInit: ncol (%d) must be non-negative", ncol);
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::unique_ptr<SingleRowPredictor> fast_predictor =
      ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration,
                                          C_API_DTYPE_FLOAT64, ncol, parameter, 1,
                                          Falcata::FastConfigKind::kColumnArrays);

  const Falcata::ScopedOmpNumThreads omp_guard(fast_predictor->config.num_threads);

  if (out_num_pred_one_row != nullptr) {
    *out_num_pred_one_row = fast_predictor->num_pred_in_one_row();
  }
  *out_fastConfig = fast_predictor.release();
  API_END();
}

int FLC_BoosterPredictForColumnArraysFast(FastConfigHandle fastConfig_handle,
                                          const int32_t nrow,
                                          const void* const* col_data,
                                          const uint8_t* const* col_na_mask,
                                          const int* col_dtypes,
                                          const int64_t* col_strides,
                                          const int* col_flags,
                                          int64_t* out_len,
                                          double* out_result) {
  API_BEGIN();
  if (fastConfig_handle == nullptr) {
    Log::Fatal("FastConfig handle cannot be null.");
  }
  SingleRowPredictor* fast_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  fast_predictor->PredictColumnArrays(nrow, col_data, col_na_mask, col_dtypes, col_strides,
                                      col_flags, out_result, out_len);
  API_END();
}

int FLC_BoosterConvertOutput(BoosterHandle handle,
                             int64_t num_rows,
                             const double* raw_scores,
                             double* out_scores) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (num_rows < 0) {
    Log::Fatal("FLC_BoosterConvertOutput: num_rows (%" PRId64 ") must be non-negative", num_rows);
  }
  if (num_rows == 0) {
    return 0;
  }
  if (raw_scores == nullptr || out_scores == nullptr) {
    Log::Fatal("FLC_BoosterConvertOutput: raw_scores and out_scores must not be null.");
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->ConvertOutputScores(num_rows, raw_scores, out_scores);
  API_END();
}

void Booster::ApplyOffset(int start_iteration, int num_iteration, const Falcata::OffsetRequest& request) const {
  yamc::shared_lock<yamc::alternate::shared_mutex> lock(&mutex_);
  Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
  const int num_output =
      static_cast<int>(boosting_->NumPredictOneRow64(range.start_iteration, range.num_iteration, false, false, false));
  if (request.from_prediction) {
    range.num_iteration = 1;  // predictions are averaged already
  }
  if (!request.on_device) {
    boosting_->ApplyOffsetOnHost(range, num_output, request);
    return;
  }
#ifdef USE_CUDA
  Falcata::CUDAPredictor::ApplyOffset(boosting_.get(), range, num_output, request);
#else
  Log::Fatal("FLC_BoosterApplyOffset: device arrays require a CUDA build of Falcata");
#endif  // USE_CUDA
}

int FLC_BoosterApplyOffset(BoosterHandle handle,
                           const double* scores,
                           int64_t num_rows,
                           int from_prediction,
                           const double* offset,
                           int64_t num_offset,
                           int is_exposure,
                           int raw_score,
                           int start_iteration,
                           int num_iteration,
                           int data_on_device,
                           void* stream,
                           int deterministic,
                           double* out_scores) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (num_rows < 0) {
    Log::Fatal("FLC_BoosterApplyOffset: num_rows (%" PRId64 ") must be non-negative", num_rows);
  }
  if (num_offset != 1 && num_offset != num_rows) {
    Log::Fatal("offset/exposure length (%" PRId64 ") must match number of rows (%" PRId64 ").", num_offset, num_rows);
  }
  if ((offset == nullptr && num_offset > 0) || (num_rows > 0 && (scores == nullptr || out_scores == nullptr))) {
    Log::Fatal("FLC_BoosterApplyOffset: scores, offset and out_scores must not be null.");
  }
  Falcata::OffsetRequest request;
  request.scores = scores;
  request.num_rows = num_rows;
  request.from_prediction = from_prediction != 0;
  request.offset = offset;
  request.num_offset = num_offset;
  request.is_exposure = is_exposure != 0;
  request.raw_score = raw_score != 0;
  request.on_device = data_on_device != 0;
  request.stream = stream;
  request.deterministic = deterministic != 0;
  request.out = out_scores;
  reinterpret_cast<const Booster*>(handle)->ApplyOffset(start_iteration, num_iteration, request);
  API_END();
}

int FLC_BoosterHasOutputTransform(BoosterHandle handle, int* out_has_transform) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("Booster handle cannot be null.");
  }
  if (out_has_transform == nullptr) {
    Log::Fatal("FLC_BoosterHasOutputTransform: out_has_transform must not be null.");
  }
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  *out_has_transform = ref_booster->HasNonIdentityOutputTransform() ? 1 : 0;
  API_END();
}
