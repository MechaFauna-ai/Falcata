/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/arrow.h>
#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/metric.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/tree.h>
#include <Falcata/utils/byte_buffer.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/random.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include <Falcata/cuda/cuda_utils.hu>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "boosting/cuda/cuda_predictor.hpp"
#include "io/cuda/cuda_dense_binner.hpp"
#endif  // USE_CUDA

#include "application/predictor.hpp"
#include "c_api_csc_row_iterator.hpp"
#include "io/oblique_transform.hpp"
#ifndef LGB_R_BUILD
#include "arrow/array.hpp"
#endif  // LGB_R_BUILD
#include <Falcata/utils/yamc/alternate_shared_mutex.hpp>
#include <Falcata/utils/yamc/yamc_shared_lock.hpp>

namespace Falcata {

inline int FLC_APIHandleException(const std::exception& ex) {
  FLC_SetLastError(ex.what());
  return -1;
}
inline int FLC_APIHandleException(const std::string& ex) {
  FLC_SetLastError(ex.c_str());
  return -1;
}

#define API_BEGIN() try {
#define API_END() } \
catch(std::exception& ex) { return FLC_APIHandleException(ex); } \
catch(std::string& ex) { return FLC_APIHandleException(ex); } \
catch(...) { return FLC_APIHandleException("unknown exception"); } \
return 0;

#define UNIQUE_LOCK(mtx) \
std::unique_lock<yamc::alternate::shared_mutex> lock(mtx);

#define SHARED_LOCK(mtx) \
yamc::shared_lock<yamc::alternate::shared_mutex> lock(&mtx);

const int PREDICTOR_TYPES = 4;

// predict_type selects the kind of output and so its length (FLC_BoosterCalcNumPredict): an unknown value used to
// predict as C_API_PREDICT_NORMAL silently
static void CheckPredictType(int predict_type) {
  if (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE &&
      predict_type != C_API_PREDICT_LEAF_INDEX && predict_type != C_API_PREDICT_CONTRIB) {
    Log::Fatal("Unknown predict_type %d (expected C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE, "
               "C_API_PREDICT_LEAF_INDEX or C_API_PREDICT_CONTRIB)", predict_type);
  }
}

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

struct ColumnArrayDesc {
  const void* data;
  const uint8_t* na_mask;
  int dtype;
  int64_t stride;
  bool neg_is_na;
};

static inline int64_t ColumnArrayDTypeSize(int data_type) {
  switch (data_type) {
    case C_API_DTYPE_INT8:
    case C_API_DTYPE_UINT8:
    case C_API_DTYPE_BOOL:
      return 1;
    case C_API_DTYPE_INT16:
    case C_API_DTYPE_UINT16:
    case C_API_DTYPE_FLOAT16:
      return 2;
    case C_API_DTYPE_FLOAT32:
    case C_API_DTYPE_INT32:
    case C_API_DTYPE_UINT32:
      return 4;
    case C_API_DTYPE_FLOAT64:
    case C_API_DTYPE_INT64:
    case C_API_DTYPE_UINT64:
      return 8;
    default:
      return 0;
  }
}

static inline bool IsSignedIntColumnDType(int data_type) {
  return data_type == C_API_DTYPE_INT8 || data_type == C_API_DTYPE_INT16 ||
         data_type == C_API_DTYPE_INT32 || data_type == C_API_DTYPE_INT64;
}

static std::vector<ColumnArrayDesc> ValidateAndBuildColumnDescs(
    int32_t nrow, int32_t ncol, const void* const* col_data, const uint8_t* const* col_na_mask,
    const int* col_dtypes, const int64_t* col_strides, const int* col_flags, const char* api_name) {
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%d) must be non-negative", api_name, nrow);
  }
  if (ncol < 0) {
    Log::Fatal("%s: ncol (%d) must be non-negative", api_name, ncol);
  }
  std::vector<ColumnArrayDesc> cols(static_cast<size_t>(ncol));
  if (ncol == 0) {
    return cols;
  }
  if (col_data == nullptr) {
    Log::Fatal("%s: col_data cannot be null when ncol (%d) > 0", api_name, ncol);
  }
  if (col_dtypes == nullptr) {
    Log::Fatal("%s: col_dtypes cannot be null when ncol (%d) > 0", api_name, ncol);
  }
  for (int32_t j = 0; j < ncol; ++j) {
    const int dt = col_dtypes[j];
    const int64_t elem_size = ColumnArrayDTypeSize(dt);
    if (elem_size == 0) {
      Log::Fatal("%s: unsupported column dtype %d at column %d", api_name, dt, j);
    }
    if (nrow > 0 && col_data[j] == nullptr) {
      Log::Fatal("%s: col_data[%d] cannot be null when nrow (%d) > 0", api_name, j, nrow);
    }
    const int flags = (col_flags != nullptr) ? col_flags[j] : C_API_COLUMN_FLAG_NONE;
    if ((flags & ~C_API_COLUMN_FLAG_NEG_IS_NA) != 0) {
      Log::Fatal("%s: unsupported column flags %d at column %d", api_name, flags, j);
    }
    const bool neg_is_na = (flags & C_API_COLUMN_FLAG_NEG_IS_NA) != 0;
    if (neg_is_na && !IsSignedIntColumnDType(dt)) {
      Log::Fatal("%s: C_API_COLUMN_FLAG_NEG_IS_NA requires a signed integer dtype at column %d (got dtype %d)",
                 api_name, j, dt);
    }
    cols[static_cast<size_t>(j)] = {
        col_data[j],
        (col_na_mask != nullptr) ? col_na_mask[j] : nullptr,
        dt,
        (col_strides != nullptr) ? col_strides[j] : elem_size,
        neg_is_na,
    };
  }
  return cols;
}

template <typename T>
static inline bool IsAlignedContiguous(const ColumnArrayDesc& col) {
  return (col.stride == static_cast<int64_t>(sizeof(T))) &&
         ((reinterpret_cast<uintptr_t>(col.data) % alignof(T)) == 0);
}

template <typename T>
static inline T LoadStridedElem(const void* data, int64_t stride, int64_t row) {
  T val;
  std::memcpy(&val, static_cast<const uint8_t*>(data) + row * stride, sizeof(T));
  return val;
}

template <typename T, bool IsHalf = false, bool IsBool = false>
static inline double ConvertColumnVal(T val, bool neg_is_na) {
  if constexpr (IsHalf) {
    return static_cast<double>(Falcata::Common::HalfBitsToFloat(val));
  } else if constexpr (IsBool) {
    return (val != 0) ? 1.0 : 0.0;
  } else if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
    if (neg_is_na && val < 0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return static_cast<double>(val);
  } else {
    return static_cast<double>(val);
  }
}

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

template <typename T, bool IsHalf = false, bool IsBool = false>
static inline void SampleColumnTyped(const ColumnArrayDesc& col, const std::vector<int>& sample_indices,
                                     std::vector<double>* out_values, std::vector<int>* out_idx) {
  const size_t n_samples = sample_indices.size();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const uint8_t* mask = col.na_mask;
  const bool contiguous = IsAlignedContiguous<T>(col);
  const bool neg_is_na = col.neg_is_na;

  auto run = [&](auto get_row) {
    if (mask == nullptr) {
      for (size_t s = 0; s < n_samples; ++s) {
        const double v = ConvertColumnVal<T, IsHalf, IsBool>(get_row(sample_indices[s]), neg_is_na);
        if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
          out_values->emplace_back(v);
          out_idx->emplace_back(static_cast<int>(s));
        }
      }
    } else {
      for (size_t s = 0; s < n_samples; ++s) {
        const int row = sample_indices[s];
        const double v = (mask[row] != 0) ? kNaN : ConvertColumnVal<T, IsHalf, IsBool>(get_row(row), neg_is_na);
        if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
          out_values->emplace_back(v);
          out_idx->emplace_back(static_cast<int>(s));
        }
      }
    }
  };

  if (contiguous) {
    const T* ptr = static_cast<const T*>(col.data);
    run([&](int row) -> T { return ptr[row]; });
  } else {
    const void* data = col.data;
    const int64_t stride = col.stride;
    run([&](int row) -> T { return LoadStridedElem<T>(data, stride, static_cast<int64_t>(row)); });
  }
}

static inline void SampleColumnArray(const ColumnArrayDesc& col, const std::vector<int>& sample_indices,
                                     std::vector<double>* out_values, std::vector<int>* out_idx) {
  switch (col.dtype) {
    case C_API_DTYPE_FLOAT64:
      SampleColumnTyped<double>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_FLOAT32:
      SampleColumnTyped<float>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_FLOAT16:
      SampleColumnTyped<uint16_t, true, false>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_INT8:
      SampleColumnTyped<int8_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_INT16:
      SampleColumnTyped<int16_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_INT32:
      SampleColumnTyped<int32_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_INT64:
      SampleColumnTyped<int64_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_UINT8:
      SampleColumnTyped<uint8_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_UINT16:
      SampleColumnTyped<uint16_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_UINT32:
      SampleColumnTyped<uint32_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_UINT64:
      SampleColumnTyped<uint64_t>(col, sample_indices, out_values, out_idx);
      break;
    case C_API_DTYPE_BOOL:
      SampleColumnTyped<uint8_t, false, true>(col, sample_indices, out_values, out_idx);
      break;
    default:
      Log::Fatal("Unsupported column dtype %d", col.dtype);
  }
}

template <typename T, bool IsHalf = false, bool IsBool = false>
static inline void PushColumnRangeTyped(const ColumnArrayDesc& col, const Dataset::ColumnPushHandle& handle,
                                        const uint32_t* lut, uint32_t nan_bin, int tid,
                                        data_size_t r0, data_size_t r1) {
  static constexpr data_size_t kBlock = 512;
  uint32_t bins[kBlock];
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const float kNaNF = static_cast<float>(kNaN);
  const bool contiguous = IsAlignedContiguous<T>(col);
  const bool neg_is_na = col.neg_is_na;
  const uint8_t* mask_all = col.na_mask;

  auto run = [&](auto get_elem) {
    data_size_t cur = r0;
    while (cur < r1) {
      const data_size_t cnt = std::min<data_size_t>(kBlock, r1 - cur);
      const uint8_t* mask = (mask_all != nullptr) ? (mask_all + cur) : nullptr;
      if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
        constexpr int kLutOff = std::is_same_v<T, int8_t> ? 128 : 0;
        if (lut != nullptr && mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = lut[static_cast<int>(get_elem(cur + k)) + kLutOff];
          }
        } else if (lut != nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = (mask[k] != 0) ? nan_bin : lut[static_cast<int>(get_elem(cur + k)) + kLutOff];
          }
        } else if (mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = handle.EncodeValue(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na));
          }
        } else {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = (mask[k] != 0)
                          ? nan_bin
                          : handle.EncodeValue(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na));
          }
        }
      } else if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
        if (mask == nullptr && !neg_is_na) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = handle.EncodeValue(static_cast<double>(get_elem(cur + k)));
          }
        } else if (mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            const T v = get_elem(cur + k);
            bins[k] = (v < 0) ? nan_bin : handle.EncodeValue(static_cast<double>(v));
          }
        } else if (!neg_is_na) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = (mask[k] != 0) ? nan_bin : handle.EncodeValue(static_cast<double>(get_elem(cur + k)));
          }
        } else {
          for (data_size_t k = 0; k < cnt; ++k) {
            if (mask[k] != 0) {
              bins[k] = nan_bin;
            } else {
              const T v = get_elem(cur + k);
              bins[k] = (v < 0) ? nan_bin : handle.EncodeValue(static_cast<double>(v));
            }
          }
        }
      } else {
        if (mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = handle.EncodeValue(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), false));
          }
        } else {
          for (data_size_t k = 0; k < cnt; ++k) {
            bins[k] = (mask[k] != 0)
                          ? nan_bin
                          : handle.EncodeValue(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), false));
          }
        }
      }

      if (handle.raw_data != nullptr) {
        float* raw = handle.raw_data + cur;
        if (mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            raw[k] = static_cast<float>(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na));
          }
        } else {
          for (data_size_t k = 0; k < cnt; ++k) {
            raw[k] = (mask[k] != 0)
                         ? kNaNF
                         : static_cast<float>(ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na));
          }
        }
      }
      handle.target->PushBlock(tid, cur, cnt, bins);
      cur += cnt;
    }
  };

  if (contiguous) {
    const T* ptr = static_cast<const T*>(col.data);
    run([&](data_size_t row) -> T { return ptr[row]; });
  } else {
    const void* data = col.data;
    const int64_t stride = col.stride;
    run([&](data_size_t row) -> T { return LoadStridedElem<T>(data, stride, static_cast<int64_t>(row)); });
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
static inline void CopyDenseFloatRow(const T* src, int32_t nrow, int32_t ncol, int is_row_major,
                                     int32_t row_idx, int copy_cols, double* dst) {
  if (is_row_major) {
    const T* row_ptr = src + static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
    for (int j = 0; j < copy_cols; ++j) {
      const double v = static_cast<double>(row_ptr[j]);
      dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
    }
  } else {
    const size_t stride = static_cast<size_t>(nrow);
    for (int j = 0; j < copy_cols; ++j) {
      const double v = static_cast<double>(
          src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]);
      dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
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
      CopyDenseFloatRow(reinterpret_cast<const double*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
      break;
    case C_API_DTYPE_FLOAT32:
      CopyDenseFloatRow(reinterpret_cast<const float*>(data), nrow, ncol, is_row_major, row_idx, copy_cols, dst);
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
          dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
        }
      } else {
        const size_t stride = static_cast<size_t>(nrow);
        for (int j = 0; j < copy_cols; ++j) {
          const double v = static_cast<double>(Falcata::Common::HalfBitsToFloat(
              src[static_cast<size_t>(j) * stride + static_cast<size_t>(row_idx)]));
          dst[j] = (std::fabs(v) > kZeroThreshold || std::isnan(v)) ? v : 0.0;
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
                                                 double* dst_slot) {
  const int copy_cols = std::min<int>(ncol, num_feature);
  if (data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature) {
    const double* row_ptr = reinterpret_cast<const double*>(data) +
                            static_cast<size_t>(row_idx) * static_cast<size_t>(ncol);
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
                             dst_slot);
      break;
    case C_API_DTYPE_FLOAT32:
      CopyDenseFloatRow(reinterpret_cast<const float*>(data), nrow, ncol, is_row_major, row_idx, copy_cols,
                             dst_slot);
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

static inline void CheckCSRDataTypes(int indptr_type, int data_type, const char* err_msg) {
  if ((data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) ||
      (indptr_type != C_API_DTYPE_INT32 && indptr_type != C_API_DTYPE_INT64)) {
    Log::Fatal("%s", err_msg);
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
  const size_t row_nnz = static_cast<size_t>(std::max<int64_t>(0, end - start));
  if (!predictor->is_predict_contrib() && num_feature > Predictor::kSparseFeatureThreshold &&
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
  for (int64_t k = start; k < end; ++k) {
    const int idx = indices[k];
    if (idx >= 0 && idx < num_feature) {
      buf[idx] = static_cast<double>(data_ptr[k]);
    }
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
template <typename PtrT, typename DataT>
static void TransposeCSCToCSRTyped(const PtrT* col_ptr, const int32_t* row_indices, const DataT* data,
                                   int32_t nrow, int copy_cols, int n_threads,
                                   std::vector<int64_t>* csr_indptr,
                                   std::vector<int32_t>* csr_indices,
                                   std::vector<double>* csr_values) {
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
          if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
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
    double* out_val = csr_values->data();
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
          if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
            const int64_t pos = cur[static_cast<size_t>(r)]++;
            out_idx[pos] = j;
            out_val[pos] = v;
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
      if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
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
  double* out_val = csr_values->data();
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
      if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
        const int64_t pos = cursor[static_cast<size_t>(r)]++;
        out_idx[pos] = j;
        out_val[pos] = v;
      }
    }
  }
}

static void TransposeCSCToCSR(const void* col_ptr, int col_ptr_type, const int32_t* row_indices,
                              const void* data, int data_type, int32_t nrow, int copy_cols,
                              int n_threads, std::vector<int64_t>* csr_indptr,
                              std::vector<int32_t>* csr_indices,
                              std::vector<double>* csr_values) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int32_t*>(col_ptr), row_indices,
                             reinterpret_cast<const float*>(data), nrow, copy_cols, n_threads,
                             csr_indptr, csr_indices, csr_values);
      return;
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int64_t*>(col_ptr), row_indices,
                             reinterpret_cast<const float*>(data), nrow, copy_cols, n_threads,
                             csr_indptr, csr_indices, csr_values);
      return;
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int32_t*>(col_ptr), row_indices,
                             reinterpret_cast<const double*>(data), nrow, copy_cols, n_threads,
                             csr_indptr, csr_indices, csr_values);
      return;
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      TransposeCSCToCSRTyped(reinterpret_cast<const int64_t*>(col_ptr), row_indices,
                             reinterpret_cast<const double*>(data), nrow, copy_cols, n_threads,
                             csr_indptr, csr_indices, csr_values);
      return;
    }
  }
  Log::Fatal("Unknown data type in CSC matrix");
}

static inline int ResolvePredictThreads(int config_num_threads) {
#ifdef _OPENMP
  int n = (config_num_threads > 0) ? config_num_threads : omp_get_max_threads();
  if (FLC_MAX_NUM_THREADS > 0 && n > FLC_MAX_NUM_THREADS) {
    n = FLC_MAX_NUM_THREADS;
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
      (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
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
  const bool need_sanitize =
      (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
      needs_zero_threshold_sanitize;
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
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
  // Batches below kSerialBatchWork row x tree evaluations run serially: waking the
  // OpenMP team costs more than it saves (~100-500 us on hybrid CPUs vs ~65-120 us serial
  // for 32-64 rows x 100 trees). Anything larger runs on the full team, never a smaller
  // one: when a region asks libgomp for fewer threads than the previous one, the surplus
  // pool threads exit and the next full-size region (e.g. a large batch) has to re-create
  // them, so a per-call thread cap turns mixed batch sizes into thread churn.
  constexpr int64_t kSerialBatchWork = 8192;
  const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
  const int active_threads = (max_threads > 1 && work >= kSerialBatchWork) ? max_threads : 1;
  const bool direct_f64 = (data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature);

  constexpr int32_t kMaxRowBlock = 64;

  if (data_type == C_API_DTYPE_FLOAT32 && is_row_major && ncol >= num_feature && supports_dense_float) {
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
    if (direct_f64 && !need_sanitize) {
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
                                             row_start + r, num_feature, slot);
        } else {
          const double* row_ptr = reinterpret_cast<const double*>(data) +
                                  static_cast<size_t>(row_start + r) * static_cast<size_t>(ncol);
          bool clean = true;
          for (int j = 0; j < num_feature; ++j) {
            const double v = row_ptr[j];
            if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
              clean = false;
              break;
            }
          }
          if (clean) {
            row_ptrs[r] = row_ptr;
          } else {
            double* slot = ensure_stage() + static_cast<size_t>(r) * static_cast<size_t>(num_feature);
            CopyDenseFloatRow(reinterpret_cast<const double*>(data), nrow, ncol, /*is_row_major=*/1,
                              row_start + r, num_feature, slot);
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
  // Preserve Predictor's sparse-map memory bound for very wide (>100K-feature) inputs unless the input is
  // row-major float64, or flat-eligible row-major float32 (normal/raw, no early stopping), with
  // ncol >= num_feature: those read the caller's rows in place with no staging buffer.
  const bool direct_f64 = (data_type == C_API_DTYPE_FLOAT64 && is_row_major && ncol >= num_feature);
  const bool use_batch =
      (predict_type == C_API_PREDICT_NORMAL || predict_type == C_API_PREDICT_RAW_SCORE ||
       predict_type == C_API_PREDICT_LEAF_INDEX) &&
      nrow >= 4 &&
      (num_feature <= 100000 || direct_f64 ||
       (data_type == C_API_DTYPE_FLOAT32 && is_row_major && ncol >= num_feature && supports_dense_float));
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

// Cached predictor wrapper storing resolved iteration range, generation, and dense fast-path flags
class SingleRowPredictorInner {
 public:
  int64_t num_pred_in_one_row;

  SingleRowPredictorInner(int predict_type, Boosting* boosting, const Config& config, int start_iter, int num_iter,
                          uint64_t model_generation = 0, int data_type = C_API_DTYPE_FLOAT64,
                          int32_t num_cols = -1, int is_row_major = 1) {
    CheckPredictType(predict_type);
    bool is_predict_leaf = false;
    bool is_raw_score = false;
    bool predict_contrib = false;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      is_predict_leaf = true;
    } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
      is_raw_score = true;
    } else if (predict_type == C_API_PREDICT_CONTRIB) {
      predict_contrib = true;
    }
    early_stop_ = config.pred_early_stop;
    early_stop_freq_ = config.pred_early_stop_freq;
    early_stop_margin_ = config.pred_early_stop_margin;
    start_iter_ = start_iter;
    iter_ = num_iter;
    predictor_.reset(new Predictor(boosting, start_iter, iter_, is_raw_score, is_predict_leaf, predict_contrib,
                                   early_stop_, early_stop_freq_, early_stop_margin_));
    num_pred_in_one_row = predictor_->num_pred_one_row();
    num_total_model_ = boosting->NumberOfTotalModel();
    model_generation_ = model_generation;
    // Only probe SupportsDenseFloat for float32 inputs so float64 callers do not lazily build the f32 flat forest.
    supports_dense_float_ = (data_type == C_API_DTYPE_FLOAT32) && predictor_->SupportsDenseFloat();
    const bool always_direct_f32 =
        supports_dense_float_ && is_row_major != 0 && num_cols >= predictor_->num_feature();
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
                     Boosting* boosting,
                     int start_iter,
                     int num_iter)
      : config(Config::ForPrediction(parameters)),
        data_type(data_type),
        num_cols(num_cols),
        is_row_major(is_row_major != 0 ? 1 : 0),
        single_row_predictor_inner(new SingleRowPredictorInner(
            predict_type, boosting, config, start_iter, num_iter,
            model_generation->load(std::memory_order_acquire), data_type, num_cols, is_row_major != 0 ? 1 : 0)),
        booster_mutex(booster_mutex),
        model_generation_(model_generation),
        boosting_(boosting),
        predict_type_(predict_type),
        start_iter_(start_iter),
        num_iter_(num_iter) {
    if (!config.predict_disable_shape_check && num_cols != boosting->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"\
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.", num_cols, boosting->MaxFeatureIdx() + 1);
    }
  }

  int64_t num_pred_in_one_row() const {
    return single_row_predictor_inner->num_pred_in_one_row;
  }

  void RefreshInnerLocked(uint64_t current_generation) const {
    // The predictor resolved its iterations and compiled flat-forest metadata when this FastConfig was made.
    // If the booster has since mutated (training, rollback, merge, refit, leaf edit, parameter reset, shuffle),
    // rebuild the inner predictor: a rollback would otherwise leave it reading freed trees.
    // The output size the caller sized its buffer for must not change, though.
    if (single_row_predictor_inner->model_generation() != current_generation ||
        !single_row_predictor_inner->IsPredictorEqual(config, start_iter_, num_iter_, boosting_)) {
      if (!config.predict_disable_shape_check && num_cols != boosting_->MaxFeatureIdx() + 1) {
        Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"\
                   "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.", num_cols, boosting_->MaxFeatureIdx() + 1);
      }
      std::unique_ptr<SingleRowPredictorInner> fresh(
          new SingleRowPredictorInner(predict_type_, boosting_, config, start_iter_, num_iter_,
                                      current_generation, data_type, num_cols, is_row_major));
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

    *out_len = single_row_predictor_inner->num_pred_in_one_row;
  }

  void PredictDense(const void* data, double* out_result, int64_t* out_len) const {
    PredictDenseMat(data, 1, out_result, out_len);
  }

  void PredictDenseMat(const void* data, int32_t nrow, double* out_result, int64_t* out_len) const {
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
    CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
    yamc::shared_lock<yamc::alternate::shared_mutex> booster_shared_lock(booster_mutex);
    UNIQUE_LOCK(single_row_predictor_mutex)
    RefreshInnerLocked(model_generation_->load(std::memory_order_acquire));

    PredictCSRRowDirect(single_row_predictor_inner->predictor(), indptr, indptr_type, indices,
                        data, data_type, 0, &csr_dense_buf_, &csr_map_buf_, out_result);
    *out_len = single_row_predictor_inner->num_pred_in_one_row;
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

  Boosting* boosting_;
  const int predict_type_;
  const int start_iter_;
  const int num_iter_;

  // Protects inner predictor refresh on booster mutation and CSR scratch buffers;
  // concurrent dense predictions take a shared lock and execute in parallel.
  mutable yamc::alternate::shared_mutex single_row_predictor_mutex;
};

class Booster {
 public:
  explicit Booster(const char* filename) {
    boosting_.reset(Boosting::CreateBoosting("gbdt", filename, std::string("cpu"), 0));
  }

  Booster(const Dataset* train_data,
          const char* parameters) {
    auto param = Config::Str2Map(parameters);
    config_.Set(param);
    OMP_SET_NUM_THREADS(config_.num_threads);
    // create boosting
    if (config_.input_model.size() > 0) {
      Log::Warning("Continued train from model is not supported for c_api,\n"
                   "please use continued train with input score");
    }

    boosting_.reset(Boosting::CreateBoosting(config_.boosting, nullptr, config_.device_type, config_.num_gpu));

    train_data_ = train_data;
    train_data_num_total_features_ = train_data_->num_total_features();
    train_data_field_version_ = train_data_->field_version();
    CreateObjectiveAndMetrics();
    // initialize the boosting
    // tree_learner=feature doubles as the CUDA multi-GPU feature-parallel
    // strategy selector (full rows per GPU, feature stripes) -- in-process,
    // no distributed workers involved.
    const bool cuda_feature_parallel =
        config_.device_type == std::string("cuda") && config_.num_gpu > 1 &&
        config_.tree_learner == std::string("feature");
    if (config_.tree_learner == std::string("feature") && !cuda_feature_parallel) {
      Log::Fatal("Do not support feature parallel in c api");
    }
    if (Network::num_machines() == 1 && !cuda_feature_parallel &&
        config_.tree_learner != std::string("serial")) {
      Log::Warning("Only find one worker, will switch to serial tree learner");
      config_.tree_learner = "serial";
    }
    boosting_->Init(&config_, train_data_, objective_fun_.get(),
                    Common::ConstPtrInVectorWrapper<Metric>(train_metric_));
  }

  void MergeFrom(const Booster* other) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    boosting_->MergeFrom(other->boosting_.get());
  }

  ~Booster() {
  }

  void CreateObjectiveAndMetrics() {
    // create objective function
    objective_fun_.reset(ObjectiveFunction::CreateObjectiveFunction(config_.objective,
                                                                    config_));
    if (objective_fun_ == nullptr) {
      Log::Info("Using self-defined objective function");
    }
    // initialize the objective function
    if (objective_fun_ != nullptr) {
      objective_fun_->Init(train_data_->metadata(), train_data_->num_data());
    }

    // create training metric
    train_metric_ = CreateMetrics(train_data_);
  }

  // the metrics of config_.metric on data. Metric::CreateMetric picks the CUDA or the host metrics by
  // ObjectiveFunction::BoostsOnDevice(config_), the predicate the objective factory uses: build the metrics from the
  // config the objective was built from.
  std::vector<std::unique_ptr<Metric>> CreateMetrics(const Dataset* data) const {
    std::vector<std::unique_ptr<Metric>> metrics;
    for (auto metric_type : config_.metric) {
      auto metric = std::unique_ptr<Metric>(Metric::CreateMetric(metric_type, config_));
      if (metric == nullptr) {
        continue;
      }
      metric->Init(data->metadata(), data->num_data());
      metrics.push_back(std::move(metric));
    }
    metrics.shrink_to_fit();
    return metrics;
  }

  void ResetTrainingData(const Dataset* train_data) {
    if (train_data != train_data_) {
      UNIQUE_LOCK(mutex_)
      InvalidateDevicePredictor();
      RequireTrainData("reset its training data");
      // a subset of the extended training Dataset has the same bin mappers as that Dataset, so GBDT would accept
      // it, take its feature count, and only then fail in the stale tree learner
      CheckTrainDataUnchanged();
      // build the new objective and metrics first and commit them only after GBDT accepted the data: GBDT
      // rejects data with other bin mappers (Fatal), and it must then keep pointing at objects that still
      // exist (replacing objective_fun_ up front freed the objective GBDT kept: use-after-free on the next
      // iteration)
      std::unique_ptr<ObjectiveFunction> objective(
          ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
      if (objective == nullptr) {
        Log::Info("Using self-defined objective function");
      } else {
        objective->Init(train_data->metadata(), train_data->num_data());
      }
      auto train_metric = CreateMetrics(train_data);
      try {
        boosting_->ResetTrainingData(train_data, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
      } catch (...) {
        // GBDT may fail after it took the new objective and metrics (a later step of the reset). It then points
        // at either the old or the new objects, so keep both alive for the Booster's lifetime.
        rejected_reset_objectives_.push_back(std::move(objective));
        rejected_reset_metrics_.push_back(std::move(train_metric));
        throw;
      }
      train_data_ = train_data;
      train_data_num_total_features_ = train_data_->num_total_features();
      objective_fun_ = std::move(objective);
      train_metric_ = std::move(train_metric);
      train_data_field_version_ = train_data_->field_version();
    }
  }

  static void CheckDatasetResetConfig(
      const Config& old_config,
      const std::unordered_map<std::string, std::string>& new_param) {
    Config new_config;
    new_config.Set(new_param);
    if (new_param.count("data_random_seed") &&
        new_config.data_random_seed != old_config.data_random_seed) {
      Log::Fatal("Cannot change data_random_seed after constructed Dataset handle.");
    }
    if ((new_param.count("device_type") || new_param.count("device")) &&
        new_config.device_type != old_config.device_type &&
        (new_config.device_type == std::string("cuda") ||
         old_config.device_type == std::string("cuda"))) {
      // CUDA needs device-specific metadata baked in at construction; switching
      // a Dataset to/from cuda after the fact leaves cuda_metadata_ unset and
      // SIGSEGVs. cpu is the only other device type, so guarding the cuda case
      // covers every switch.
      Log::Fatal("Cannot change device_type to/from cuda after constructed Dataset handle.");
    }
    if (new_param.count("max_bin") &&
        new_config.max_bin != old_config.max_bin) {
      Log::Fatal("Cannot change max_bin after constructed Dataset handle.");
    }
    if (new_param.count("max_bin_by_feature") &&
        new_config.max_bin_by_feature != old_config.max_bin_by_feature) {
      Log::Fatal(
          "Cannot change max_bin_by_feature after constructed Dataset handle.");
    }
    if (new_param.count("bin_construct_sample_cnt") &&
        new_config.bin_construct_sample_cnt !=
            old_config.bin_construct_sample_cnt) {
      Log::Fatal(
          "Cannot change bin_construct_sample_cnt after constructed Dataset "
          "handle.");
    }
    if (new_param.count("min_data_in_bin") &&
        new_config.min_data_in_bin != old_config.min_data_in_bin) {
      Log::Fatal(
          "Cannot change min_data_in_bin after constructed Dataset handle.");
    }
    if (new_param.count("use_missing") &&
        new_config.use_missing != old_config.use_missing) {
      Log::Fatal("Cannot change use_missing after constructed Dataset handle.");
    }
    if (new_param.count("zero_as_missing") &&
        new_config.zero_as_missing != old_config.zero_as_missing) {
      Log::Fatal(
          "Cannot change zero_as_missing after constructed Dataset handle.");
    }
    if (new_param.count("categorical_feature") &&
        new_config.categorical_feature != old_config.categorical_feature) {
      Log::Fatal(
          "Cannot change categorical_feature after constructed Dataset "
          "handle.");
    }
    if (new_param.count("feature_pre_filter") &&
        new_config.feature_pre_filter != old_config.feature_pre_filter) {
      Log::Fatal(
          "Cannot change feature_pre_filter after constructed Dataset handle.");
    }
    if (new_param.count("is_enable_sparse") &&
        new_config.is_enable_sparse != old_config.is_enable_sparse) {
      Log::Fatal(
          "Cannot change is_enable_sparse after constructed Dataset handle.");
    }
    if (new_param.count("pre_partition") &&
        new_config.pre_partition != old_config.pre_partition) {
      Log::Fatal(
          "Cannot change pre_partition after constructed Dataset handle.");
    }
    if (new_param.count("enable_bundle") &&
        new_config.enable_bundle != old_config.enable_bundle) {
      Log::Fatal(
          "Cannot change enable_bundle after constructed Dataset handle.");
    }
    if (new_param.count("header") && new_config.header != old_config.header) {
      Log::Fatal("Cannot change header after constructed Dataset handle.");
    }
    if (new_param.count("two_round") &&
        new_config.two_round != old_config.two_round) {
      Log::Fatal("Cannot change two_round after constructed Dataset handle.");
    }
    if (new_param.count("label_column") &&
        new_config.label_column != old_config.label_column) {
      Log::Fatal(
          "Cannot change label_column after constructed Dataset handle.");
    }
    if (new_param.count("weight_column") &&
        new_config.weight_column != old_config.weight_column) {
      Log::Fatal(
          "Cannot change weight_column after constructed Dataset handle.");
    }
    if (new_param.count("group_column") &&
        new_config.group_column != old_config.group_column) {
      Log::Fatal(
          "Cannot change group_column after constructed Dataset handle.");
    }
    if (new_param.count("ignore_column") &&
        new_config.ignore_column != old_config.ignore_column) {
      Log::Fatal(
          "Cannot change ignore_column after constructed Dataset handle.");
    }
    if (new_param.count("forcedbins_filename") &&
        new_config.forcedbins_filename != old_config.forcedbins_filename) {
      Log::Fatal("Cannot change forced bins after constructed Dataset handle.");
    }
    if (new_param.count("min_data_in_leaf") &&
        new_config.min_data_in_leaf < old_config.min_data_in_leaf &&
        old_config.feature_pre_filter) {
      Log::Fatal(
          "Reducing `min_data_in_leaf` with `feature_pre_filter=true` may "
          "cause unexpected behaviour "
          "for features that were pre-filtered by the larger "
          "`min_data_in_leaf`.\n"
          "You need to set `feature_pre_filter=false` to dynamically change "
          "the `min_data_in_leaf`.");
    }
    if (new_param.count("linear_tree") && new_config.linear_tree != old_config.linear_tree) {
      Log::Fatal("Cannot change linear_tree after constructed Dataset handle.");
    }
    if (new_param.count("precise_float_parser") &&
        new_config.precise_float_parser != old_config.precise_float_parser) {
      Log::Fatal("Cannot change precise_float_parser after constructed Dataset handle.");
    }
  }

  /*! \brief Whether a reset map sets one of the given parameters */
  template <size_t N>
  static bool ResetsAnyOf(const std::unordered_map<std::string, std::string>& param, const char* const (&names)[N]) {
    for (const char* name : names) {
      if (param.count(name) > 0) {
        return true;
      }
    }
    return false;
  }

  void ResetConfig(const char* parameters) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    CheckTrainDataUnchanged();
    auto param = Config::Str2Map(parameters);
    // Config::Set reads an unset device_type as "auto" (cuda when a GPU is usable), and a reset's map holds only the
    // reset keys: carry the booster's device, or a reset of a device_type=cpu booster would build CUDA objects (an
    // objective-named reset then builds a CUDA objective for a CPU booster and its cpu Dataset). The other keys
    // Config::Set resolves from absence (max_delta_step, num_leaves under max_depth, quant_mode under deterministic)
    // resolve the same way again from the values config_ already holds.
    // Only for a booster with training data: its config_ was Set from its parameters at construction (a
    // model-loaded booster's config_ never was, and keeps the previous behaviour).
    if (param.count("device_type") == 0 && train_data_ != nullptr) {
      param["device_type"] = config_.device_type;
    }
    // Likewise the resolved quant_mode: deterministic=true maps an unset quant_mode to fixedpoint, so a reset map
    // without the key flipped a quant_mode=none booster to quantized training and its CUDA learner, which has no
    // gradient discretizer, crashed in BeforeTrain (Booster.update with a custom objective resets objective=none).
    if (param.count("quant_mode") == 0 && param.count("use_quantized_grad") == 0 && train_data_ != nullptr) {
      param["quant_mode"] = config_.quant_mode;
    }
    Config new_config;
    new_config.Set(param);
    if (train_data_ == nullptr && !new_config.forcedsplits_filename.empty()) {
      Log::Fatal("forcedsplits_filename can only be changed for a booster with training data");
    }
    if (param.count("num_class") && new_config.num_class != config_.num_class) {
      Log::Fatal("Cannot change num_class during training");
    }
    if (param.count("boosting") && new_config.boosting != config_.boosting) {
      Log::Fatal("Cannot change boosting during training");
    }
    if (param.count("metric") && new_config.metric != config_.metric) {
      Log::Fatal("Cannot change metric during training");
    }
    // GBDT::Init builds the sample strategy object (bagging or GOSS) once and a reset only reconfigures it, while the
    // objective and metric factories read config_.data_sample_strategy: a changed strategy would leave the two
    // disagreeing. boosting=goss is the legacy spelling of data_sample_strategy=goss.
    std::string boosting_value = param.count("boosting") > 0 ? param.at("boosting") : std::string();
    std::transform(boosting_value.begin(), boosting_value.end(), boosting_value.begin(),
                   [](unsigned char c) { return std::tolower(c); });  // as GetBoostingType reads it
    const bool names_sample_strategy = param.count("data_sample_strategy") > 0 || boosting_value == std::string("goss");
    if (names_sample_strategy && new_config.data_sample_strategy != config_.data_sample_strategy) {
      Log::Fatal("Cannot change data_sample_strategy during training");
    }
    CheckDatasetResetConfig(config_, param);
    if (train_data_ != nullptr) {
      // The tree learners pick the quantized or float histogram storage, the
      // gradient discretizer and their split-search functions once, at Init:
      // ResetConfig rebuilds none of them, so a reset may not switch
      // quantization on, off, or between modes. Compare the config this reset
      // would produce (quant flags can also follow from e.g. deterministic).
      Config reset_config(config_);
      reset_config.Set(param);
      if (reset_config.use_quantized_grad != config_.use_quantized_grad ||
          (config_.use_quantized_grad && reset_config.ResolvedQuantMode() != config_.ResolvedQuantMode())) {
        Log::Fatal("Cannot change quantized training (use_quantized_grad/quant_mode: %s/%s -> %s/%s) "
                   "by resetting parameters; construct a new Booster instead",
                   config_.use_quantized_grad ? "true" : "false", config_.quant_mode.c_str(),
                   reset_config.use_quantized_grad ? "true" : "false", reset_config.quant_mode.c_str());
      }
    }

    // a failed reset keeps the previous parameters: without this, the rejected keys stayed in
    // config_ and were merged into every later reset (and GBDT::ResetConfig rolls its own
    // state back to the config it keeps)
    const Config previous_config(config_);
    config_.Set(param);

    try {
      OMP_SET_NUM_THREADS(config_.num_threads);

      // The objective and the metrics are built from one config: a CUDA metric converts the score only through a
      // CUDA objective, so a new objective needs new metrics (train and every valid set) when it moves between the
      // device and the host (binary <-> cross_entropy, update(fobj=...) resetting the objective to "none").
      // Both copy their parameters when they are built, so a reset of one of those rebuilds them too (otherwise the
      // reset was silently ignored): an objective parameter rebuilds the objective and the metrics, a metric parameter
      // only the metrics, so the objective keeps its state (ranking position biases, rank_xendcg generators). These
      // are the Objective and Metric parameters of docs/Parameters.rst; num_class and metric cannot change in a reset.
      static const char* const kObjectiveParameters[] = {
          "objective_seed", "is_unbalance", "scale_pos_weight", "sigmoid", "boost_from_average", "reg_sqrt", "alpha",
          "fair_c", "poisson_max_delta_step", "tweedie_variance_power", "lambdarank_truncation_level",
          "lambdarank_norm", "label_gain", "lambdarank_position_bias_regularization"};
      static const char* const kMetricParameters[] = {"eval_at", "multi_error_top_k", "auc_mu_weights"};
      // a model-loaded booster has no objective or metrics to rebuild: its parameter resets only update config_
      const bool rebuild_objective =
          param.count("objective") > 0 || (train_data_ != nullptr && ResetsAnyOf(param, kObjectiveParameters));
      const bool rebuild_metrics =
          rebuild_objective || (train_data_ != nullptr && ResetsAnyOf(param, kMetricParameters));
      if (rebuild_metrics) {
        // recreating the objective requires training data to initialize
        // against; a model-loaded booster has none
        if (train_data_ == nullptr) {
          Log::Fatal("Cannot change objective for a Booster with no training data.");
        }
        // build and initialize everything first (objective and metric Init can Fatal), so a Fatal here leaves the
        // booster and GBDT on the previous objective and metrics
        std::unique_ptr<ObjectiveFunction> objective;
        if (rebuild_objective) {
          objective.reset(ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
          if (objective == nullptr) {
            Log::Info("Using self-defined objective function");
          } else {
            objective->Init(train_data_->metadata(), train_data_->num_data());
          }
        }
        auto train_metric = CreateMetrics(train_data_);
        std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics;
        for (const Dataset* valid_data : valid_data_) {
          valid_metrics.push_back(CreateMetrics(valid_data));
        }
        // then commit: the new objects replace the old ones only after GBDT holds the new pointers
        boosting_->ResetTrainingData(train_data_, rebuild_objective ? objective.get() : objective_fun_.get(),
                                     Common::ConstPtrInVectorWrapper<Metric>(train_metric));
        for (size_t i = 0; i < valid_metrics.size(); ++i) {
          boosting_->ResetValidMetrics(static_cast<int>(i), Common::ConstPtrInVectorWrapper<Metric>(valid_metrics[i]));
        }
        if (rebuild_objective) {
          objective_fun_ = std::move(objective);
        }
        train_metric_ = std::move(train_metric);
        valid_metrics_ = std::move(valid_metrics);
        if (rebuild_objective) {
          // a metric-only rebuild keeps the objective, which may still hold the old metadata
          train_data_field_version_ = train_data_->field_version();
        }
        for (size_t i = 0; i < valid_data_.size(); ++i) {
          valid_data_field_versions_[i] = valid_data_[i]->field_version();
        }
      }

      boosting_->ResetConfig(&config_);
    } catch (...) {
      config_ = previous_config;
      OMP_SET_NUM_THREADS(config_.num_threads);
      throw;
    }
  }

  void AddValidData(const Dataset* valid_data) {
    UNIQUE_LOCK(mutex_)
    RequireTrainData("add validation data");
    CheckTrainDataUnchanged();
    // register the validation set only after GBDT accepted it: a rejected one (other bin mappers, ...) used to stay
    // in valid_data_, so a later objective reset built metrics on it after the caller had freed the Dataset
    // (heap-use-after-free) and GBDT and the Booster disagreed on the number of validation sets
    auto metrics = CreateMetrics(valid_data);
    boosting_->AddValidDataset(valid_data, Common::ConstPtrInVectorWrapper<Metric>(metrics));
    valid_data_.push_back(valid_data);
    valid_data_field_versions_.push_back(valid_data->field_version());
    valid_metrics_.push_back(std::move(metrics));
  }

  bool TrainOneIter() {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckTrainDataUnchanged();
    RebuildObjectiveIfTrainFieldsChanged();
    return boosting_->TrainOneIter(nullptr, nullptr);
  }

  void TrainManyIters(int num_iters,
                      bool stop_on_empty_tree,
                      int* out_completed_iters,
                      int* out_produced_empty_tree) {
    int completed = 0;
    bool produced_empty = false;
    struct OutputGuard {
      int* completed_out;
      int* produced_empty_out;
      const int& completed_ref;
      const bool& produced_empty_ref;
      ~OutputGuard() {
        if (completed_out != nullptr) {
          *completed_out = completed_ref;
        }
        if (produced_empty_out != nullptr) {
          *produced_empty_out = produced_empty_ref ? 1 : 0;
        }
      }
    } output_guard{out_completed_iters, out_produced_empty_tree, completed, produced_empty};

    CHECK_GE(num_iters, 0);
    if (num_iters > 0) {
      UNIQUE_LOCK(mutex_)
      InvalidateDevicePredictor();
      RequireTrainData("train");
      CheckTrainDataUnchanged();
      RebuildObjectiveIfTrainFieldsChanged();
      for (int i = 0; i < num_iters; ++i) {
        produced_empty = boosting_->TrainOneIter(nullptr, nullptr);
        ++completed;
        if (stop_on_empty_tree && produced_empty) {
          break;
        }
      }
    }
  }

  void TrainManyItersWithEval(
      int num_iters,
      int init_iteration,
      int start_step,
      int total_iters,
      int eval_freq,
      int num_eval_datasets,
      const int* eval_data_indices,
      int stopping_rounds,
      int min_iterations,
      const int8_t* early_stop_active,
      const int8_t* higher_better,
      const double* min_delta,
      int* es_has_best,
      double* es_best_score,
      int* es_best_iter,
      int* es_evals_since_best,
      double* es_best_score_rows,
      int* out_completed_iters,
      int* out_num_evals,
      int* out_stop_reason,
      int* out_winning_slot,
      double* out_eval_results,
      double* out_last_eval_results) {
    int completed_iters = 0;
    int num_evals = 0;
    int stop_reason = 0;
    int winning_slot = -1;
    struct OutputGuard {
      int* completed_out;
      int* num_evals_out;
      int* stop_reason_out;
      int* winning_slot_out;
      const int& completed_ref;
      const int& num_evals_ref;
      const int& stop_reason_ref;
      const int& winning_slot_ref;
      ~OutputGuard() {
        if (completed_out != nullptr) {
          *completed_out = completed_ref;
        }
        if (num_evals_out != nullptr) {
          *num_evals_out = num_evals_ref;
        }
        if (stop_reason_out != nullptr) {
          *stop_reason_out = stop_reason_ref;
        }
        if (winning_slot_out != nullptr) {
          *winning_slot_out = winning_slot_ref;
        }
      }
    } output_guard{
        out_completed_iters, out_num_evals, out_stop_reason, out_winning_slot,
        completed_iters, num_evals, stop_reason, winning_slot};

    CHECK_GE(num_iters, 0);
    CHECK_GE(start_step, 0);
    CHECK_LE(num_iters, total_iters - start_step);
    CHECK_GE(eval_freq, 1);
    CHECK_GE(num_eval_datasets, 0);
    CHECK_GE(min_iterations, 0);
    if (num_eval_datasets > 0) {
      CHECK_NOTNULL(eval_data_indices);
    }

    if (num_iters > 0) {
      UNIQUE_LOCK(mutex_)
      InvalidateDevicePredictor();
      RequireTrainData("train");
      CheckTrainDataUnchanged();
      RebuildObjectiveIfTrainFieldsChanged();

      const int num_datasets = 1 + static_cast<int>(valid_data_.size());
      for (int d = 0; d < num_eval_datasets; ++d) {
        CHECK_GE(eval_data_indices[d], 0);
        CHECK_LT(eval_data_indices[d], num_datasets);
      }

      int num_metrics = 0;
      for (const auto& metric : train_metric_) {
        num_metrics += static_cast<int>(metric->GetName().size());
      }
      const int num_slots = num_eval_datasets * num_metrics;
      const bool use_early_stopping = (stopping_rounds > 0 && num_slots > 0);
      if (use_early_stopping) {
        CHECK_NOTNULL(early_stop_active);
        CHECK_NOTNULL(higher_better);
        CHECK_NOTNULL(min_delta);
        CHECK_NOTNULL(es_has_best);
        CHECK_NOTNULL(es_best_score);
        CHECK_NOTNULL(es_best_iter);
        CHECK_NOTNULL(es_evals_since_best);
        CHECK_NOTNULL(es_best_score_rows);
      }

      std::vector<double> cur_eval(static_cast<size_t>(num_slots));

      for (int local_iter = 0; local_iter < num_iters; ++local_iter) {
        const int step = start_step + local_iter;
        const int global_iter = init_iteration + step;

        boosting_->TrainOneIter(nullptr, nullptr);
        ++completed_iters;

        const bool is_final_iter = (step == total_iters - 1);
        const bool is_eval_iter =
            (num_slots > 0) &&
            (eval_freq == 1 || ((step + 1) % eval_freq == 0) || is_final_iter);

        if (!is_eval_iter) {
          continue;
        }

        int slot_offset = 0;
        for (int d = 0; d < num_eval_datasets; ++d) {
          auto scores = boosting_->GetEvalAt(eval_data_indices[d]);
          CHECK_EQ(static_cast<int>(scores.size()), num_metrics);
          for (int m = 0; m < num_metrics; ++m) {
            cur_eval[static_cast<size_t>(slot_offset + m)] = static_cast<double>(scores[m]);
          }
          slot_offset += num_metrics;
        }

        if (out_eval_results != nullptr) {
          double* dst = out_eval_results + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
          std::memcpy(dst, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
        }
        if (out_last_eval_results != nullptr) {
          std::memcpy(out_last_eval_results, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
        }
        ++num_evals;

        if (!use_early_stopping) {
          continue;
        }

        if (global_iter + 1 < min_iterations) {
          continue;
        }

        const bool first_time = (*es_has_best == 0);
        bool triggered_stop = false;
        for (int slot = 0; slot < num_slots; ++slot) {
          const double metric_value = cur_eval[static_cast<size_t>(slot)];
          bool improved = first_time;
          if (!improved) {
            if (higher_better[slot] != 0) {
              improved = metric_value > es_best_score[slot] + min_delta[slot];
            } else {
              improved = metric_value < es_best_score[slot] - min_delta[slot];
            }
          }
          if (improved) {
            es_best_score[slot] = metric_value;
            es_best_iter[slot] = global_iter;
            std::memcpy(
                es_best_score_rows + static_cast<size_t>(slot) * static_cast<size_t>(num_slots),
                cur_eval.data(),
                static_cast<size_t>(num_slots) * sizeof(double));
            es_evals_since_best[slot] = 0;
          } else {
            ++es_evals_since_best[slot];
          }

          if (early_stop_active[slot] == 0) {
            continue;
          }
          if (es_evals_since_best[slot] >= stopping_rounds) {
            stop_reason = 1;
            winning_slot = slot;
            triggered_stop = true;
            break;
          }
          if (is_final_iter) {
            stop_reason = 2;
            winning_slot = slot;
            triggered_stop = true;
            break;
          }
        }
        if (first_time) {
          *es_has_best = triggered_stop ? 2 : 1;
        }
        if (triggered_stop) {
          break;
        }
      }
    }
  }

  void Refit(const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    CheckTrainDataUnchanged();
    boosting_->RefitTree(leaf_preds, nrow, ncol);
  }

  bool TrainOneIter(const score_t* gradients, const score_t* hessians) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckTrainDataUnchanged();
    RebuildObjectiveIfTrainFieldsChanged();
    return boosting_->TrainOneIter(gradients, hessians);
  }

  // The tree learner sized itself for the training Dataset's features when it was set up; features added to that
  // Dataset afterwards (FLC_DatasetAddFeaturesFrom) would be read through those stale sizes. Every operation that
  // reaches the tree learner or the training Dataset's bin mappers checks this: training, parameter resets (the
  // histogram pool re-reads the feature metadata: heap-use-after-free), refit and adding validation data.
  void CheckTrainDataUnchanged() const {
    if (train_data_ != nullptr && train_data_->num_total_features() != train_data_num_total_features_) {
      Log::Fatal("The training Dataset gained features (%d, was %d) after this Booster was created on it; "
                 "create a new Booster to train on the extended Dataset",
                 train_data_->num_total_features(), train_data_num_total_features_);
    }
  }

  // The objective and the training metrics hold pointers into the training Dataset's metadata (labels, weights,
  // query boundaries). FLC_DatasetSetField on that Dataset after the Booster was created reallocates them: a new
  // group layout left lambdarank reading the freed query boundaries (heap-use-after-free), and new or cleared
  // weights were silently ignored. Rebuild both from the current metadata before training on it.
  void RebuildObjectiveIfTrainFieldsChanged() {
    // validation metrics hold pointers into their own Dataset's metadata the same way (NDCG read freed query
    // boundaries after a validation Dataset's group was set)
    for (size_t i = 0; i < valid_data_.size(); ++i) {
      if (valid_data_[i]->field_version() != valid_data_field_versions_[i]) {
        auto metrics = CreateMetrics(valid_data_[i]);
        boosting_->ResetValidMetrics(static_cast<int>(i), Common::ConstPtrInVectorWrapper<Metric>(metrics));
        valid_metrics_[i] = std::move(metrics);
        valid_data_field_versions_[i] = valid_data_[i]->field_version();
      }
    }
    if (train_data_ == nullptr || train_data_->field_version() == train_data_field_version_) {
      return;
    }
    if (boosting_->LeafValueDim() > 1) {
      // GBDT::ResetTrainingData refuses vector-leaf models, so their objective keeps its metadata (as before)
      return;
    }
    std::unique_ptr<ObjectiveFunction> objective(
        ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
    if (objective != nullptr) {
      objective->Init(train_data_->metadata(), train_data_->num_data());
    }
    auto train_metric = CreateMetrics(train_data_);
    // same Dataset: GBDT only takes the new objective and metrics (after its checks, so a Fatal leaves the old ones)
    boosting_->ResetTrainingData(train_data_, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
    objective_fun_ = std::move(objective);
    train_metric_ = std::move(train_metric);
    train_data_field_version_ = train_data_->field_version();
  }

  // A Booster loaded from a model (FLC_BoosterCreateFromModelfile, FLC_BoosterLoadModelFromString, ...) has no
  // training data, objective or training config: the GBDT methods that use them dereferenced null pointers.
  void RequireTrainData(const char* operation) const {
    if (train_data_ == nullptr) {
      Log::Fatal("Cannot %s: this Booster has no training data (it was loaded from a model, or its Datasets were freed)", operation);
    }
  }

  void RollbackOneIter() {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    boosting_->RollbackOneIter();
  }

  void SetSingleRowPredictorInner(int start_iteration, int num_iteration, int predict_type, const Config& config) {
      UNIQUE_LOCK(mutex_)
      if (single_row_predictor_[predict_type].get() == nullptr ||
          !single_row_predictor_[predict_type]->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
        single_row_predictor_[predict_type].reset(new SingleRowPredictorInner(predict_type, boosting_.get(),
                                                                         config, start_iteration, num_iteration));
      }
  }

  std::unique_ptr<SingleRowPredictor> InitSingleRowPredictor(int predict_type, int start_iteration, int num_iteration,
                                                             int data_type, int32_t num_cols, const char* parameters,
                                                             int is_row_major = 1) {
    SHARED_LOCK(mutex_)

    return std::unique_ptr<SingleRowPredictor>(new SingleRowPredictor(
        &mutex_, &model_generation_, parameters, data_type, num_cols, is_row_major,
        predict_type, boosting_.get(), start_iteration, num_iteration));
  }

  void PredictSingleRow(int predict_type, int ncol,
               std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
               const Config& config,
               double* out_result, int64_t* out_len) const {
    if (!config.predict_disable_shape_check && ncol != boosting_->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"\
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.", ncol, boosting_->MaxFeatureIdx() + 1);
    }
    UNIQUE_LOCK(mutex_)
    const auto& single_row_predictor = single_row_predictor_[predict_type];
    auto one_row = get_row_fun(0);
    auto pred_wrt_ptr = out_result;
    single_row_predictor->GetPredictFunction()(one_row, pred_wrt_ptr);

    *out_len = single_row_predictor->num_pred_in_one_row;
  }

  void PredictSingleRowDense(int start_iteration, int num_iteration, int predict_type,
                             const void* data, int data_type, int32_t ncol, int is_row_major,
                             const Config& config, double* out_result, int64_t* out_len) const {
    (void)is_row_major;
    CheckDensePredictInput(data_type, ncol);
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    const bool supports_f32 = (data_type == C_API_DTYPE_FLOAT32) && predictor.SupportsDenseFloat();
    const bool always_direct_f32 = supports_f32 && ncol >= predictor.num_feature();
    const bool need_zero_sanitize = !always_direct_f32 && predictor.needs_zero_threshold_sanitize();
    PredictDenseSingleRowWithPredictor(
        predictor, predict_type, data, data_type, ncol, supports_f32, need_zero_sanitize, out_result, out_len);
  }

  void PredictDenseMat(int start_iteration, int num_iteration, int predict_type,
                       const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                       const Config& config, double* out_result, int64_t* out_len) const {
    CheckDensePredictInput(data_type, ncol);
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    if (nrow <= 0) {
      *out_len = 0;
      return;
    }
    const bool supports_f32 = (data_type == C_API_DTYPE_FLOAT32) && predictor.SupportsDenseFloat();
    const bool always_direct_f32 =
        supports_f32 && (is_row_major || nrow == 1) && ncol >= predictor.num_feature();
    const bool need_zero_sanitize = !always_direct_f32 && predictor.needs_zero_threshold_sanitize();
    PredictDenseMatWithPredictor(
        predictor, predict_type, data, data_type, nrow, ncol, is_row_major,
        supports_f32, need_zero_sanitize, OMP_NUM_THREADS(), out_result, out_len);
  }

  void PredictDenseRows(int start_iteration, int num_iteration, int predict_type,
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
    const bool need_sanitize =
        (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE) ||
        predictor.needs_zero_threshold_sanitize();
    const int n_threads = OMP_NUM_THREADS();
    const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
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

  Predictor CreatePredictor(int start_iteration, int num_iteration, int predict_type, int ncol, const Config& config) const {
    CheckPredictType(predict_type);
    if (!config.predict_disable_shape_check && ncol != boosting_->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n" \
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.", ncol, boosting_->MaxFeatureIdx() + 1);
    }
    bool is_predict_leaf = false;
    bool is_raw_score = false;
    bool predict_contrib = false;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      is_predict_leaf = true;
    } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
      is_raw_score = true;
    } else if (predict_type == C_API_PREDICT_CONTRIB) {
      predict_contrib = true;
    } else {
      is_raw_score = false;
    }

    return Predictor(boosting_.get(), start_iteration, num_iteration, is_raw_score, is_predict_leaf, predict_contrib,
                     config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin);
  }

#ifndef LGB_R_BUILD
  void PredictArrow(int start_iteration, int num_iteration, int predict_type,
                    int32_t total_rows, const std::vector<ArrowType>& col_types,
                    const std::vector<ArrowChunkedArray::StructChunk>& chunks,
                    const Config& config, double* out_result, int64_t* out_len) const {
    const int ncol = static_cast<int>(col_types.size());
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
    if (total_rows <= 0) {
      *out_len = 0;
      return;
    }
    const int num_feature = predictor.num_feature();
    const int copy_cols = std::min<int>(ncol, num_feature);
    const int n_threads = OMP_NUM_THREADS();

    // Preserve Predictor's sparse-map memory bound when shape checks are disabled and a very wide
    // (>100K-feature) model receives a narrow Arrow table (<1% of features).
    if (num_feature > 100000 && static_cast<size_t>(ncol) < static_cast<size_t>(0.01 * num_feature) &&
        predict_type != C_API_PREDICT_CONTRIB) {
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

  void PredictColumnArrays(int start_iteration, int num_iteration, int predict_type,
                           int32_t nrow, const std::vector<ColumnArrayDesc>& cols,
                           const Config& config, double* out_result, int64_t* out_len) const {
    const int ncol = static_cast<int>(cols.size());
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
    if (nrow <= 0) {
      *out_len = 0;
      return;
    }
    const int num_feature = predictor.num_feature();
    const int copy_cols = std::min<int>(ncol, num_feature);
    const bool need_sanitize = predictor.needs_zero_threshold_sanitize();

    constexpr int64_t kSerialBatchWork = 8192;
    const int max_threads = OMP_NUM_THREADS();
    const int64_t work = static_cast<int64_t>(nrow) * std::max<int>(1, predictor.num_trees_in_range());
    const int active_threads = (max_threads > 1 && work >= kSerialBatchWork) ? max_threads : 1;

    // Preserve Predictor's sparse-map memory bound when shape checks are disabled and a very wide
    // (>100K-feature) model receives a narrow table (<1% of features).
    if (num_feature > 100000 && static_cast<size_t>(ncol) < static_cast<size_t>(0.01 * num_feature) &&
        predict_type != C_API_PREDICT_CONTRIB) {
      auto pred_fun = predictor.GetPredictFunction();
      if (nrow <= 1 || active_threads <= 1) {
        std::vector<std::pair<int, double>> one_row;
        one_row.reserve(static_cast<size_t>(copy_cols));
        for (int32_t r = 0; r < nrow; ++r) {
          one_row.clear();
          for (int j = 0; j < copy_cols; ++j) {
            one_row.emplace_back(j, ReadColumnCell(cols[static_cast<size_t>(j)], r, need_sanitize));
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
              one_row.emplace_back(j, ReadColumnCell(cols[static_cast<size_t>(j)], r, need_sanitize));
            }
            pred_fun(one_row, out_result + static_cast<size_t>(r) * static_cast<size_t>(num_pred_in_one_row));
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      }
      *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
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
         !config.pred_early_stop);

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
      for (int j = 0; j < copy_cols; ++j) {
        FillColumnTile(cols[static_cast<size_t>(j)], row_start, count, tile_stride, j, need_sanitize, buf);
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
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }
  void PredictCSRSingleRow(int start_iteration, int num_iteration, int predict_type,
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
      if (!config.predict_disable_shape_check && ncol != boosting_->MaxFeatureIdx() + 1) {
        Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"
                   "You can set ``predict_disable_shape_check=true`` to discard this error, "
                   "but please be aware what you are doing.",
                   ncol, boosting_->MaxFeatureIdx() + 1);
      }
      const auto& cached = single_row_predictor_[predict_type];
      if (cached != nullptr && cached->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
        PredictCSRRowDirect(cached->predictor(), indptr, indptr_type, indices, data, data_type, 0,
                            &tl_csr_buf, &tl_csr_map, out_result);
        *out_len = cached->num_pred_in_one_row;
        return;
      }
    }
    UNIQUE_LOCK(mutex_);
    if (!config.predict_disable_shape_check && ncol != boosting_->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n"
                 "You can set ``predict_disable_shape_check=true`` to discard this error, "
                 "but please be aware what you are doing.",
                 ncol, boosting_->MaxFeatureIdx() + 1);
    }
    auto& slot = single_row_predictor_[predict_type];
    if (slot == nullptr || !slot->IsPredictorEqual(config, start_iteration, num_iteration, boosting_.get())) {
      slot.reset(new SingleRowPredictorInner(predict_type, boosting_.get(), config, start_iteration, num_iteration));
    }
    PredictCSRRowDirect(slot->predictor(), indptr, indptr_type, indices, data, data_type, 0,
                        &tl_csr_buf, &tl_csr_map, out_result);
    *out_len = slot->num_pred_in_one_row;
  }

  void PredictCSR(int start_iteration, int num_iteration, int predict_type,
                  int32_t nrow, int32_t ncol, const void* indptr, int indptr_type,
                  const int32_t* indices, const void* data, int data_type,
                  const Config& config, double* out_result, int64_t* out_len) const {
    CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    const int64_t num_pred_in_one_row = predictor.num_pred_one_row();
    if (nrow <= 0) {
      *out_len = 0;
      return;
    }
    const int n_threads = static_cast<int>(std::min<int64_t>(OMP_NUM_THREADS(), nrow));
    if (nrow <= 1 || n_threads <= 1) {
      std::vector<double> dense_buf;
      std::unordered_map<int, double> map_buf;
      for (int32_t i = 0; i < nrow; ++i) {
        PredictCSRRowDirect(&predictor, indptr, indptr_type, indices, data, data_type, i,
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
          PredictCSRRowDirect(&predictor, indptr, indptr_type, indices, data, data_type, i,
                              &dense_buf, &map_buf,
                              out_result + static_cast<size_t>(num_pred_in_one_row) * i);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    *out_len = num_pred_in_one_row * static_cast<int64_t>(nrow);
  }

  void PredictCSC(int start_iteration, int num_iteration, int predict_type,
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
    const int copy_cols = std::max<int>(0, std::min<int>(ncol, num_feature));
    const int n_threads = static_cast<int>(std::min<int64_t>(OMP_NUM_THREADS(), nrow));
    std::vector<int64_t> csr_indptr;
    std::vector<int32_t> csr_indices;
    std::vector<double> csr_values;
    TransposeCSCToCSR(col_ptr, col_ptr_type, row_indices, data, data_type, nrow, copy_cols,
                      OMP_NUM_THREADS(), &csr_indptr, &csr_indices, &csr_values);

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

  void Predict(int start_iteration, int num_iteration, int predict_type, int nrow, int ncol,
               std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
               const Config& config,
               double* out_result, int64_t* out_len) const {
    SHARED_LOCK(mutex_);
    auto predictor = CreatePredictor(start_iteration, num_iteration, predict_type, ncol, config);
    bool is_predict_leaf = false;
    bool predict_contrib = false;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      is_predict_leaf = true;
    } else if (predict_type == C_API_PREDICT_CONTRIB) {
      predict_contrib = true;
    }
    int64_t num_pred_in_one_row = boosting_->NumPredictOneRow(start_iteration, num_iteration, is_predict_leaf, predict_contrib);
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
    *out_len = num_pred_in_one_row * nrow;
  }

  void PredictSparse(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                     std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                     const Config& config, int64_t* out_elements_size,
                     std::vector<std::vector<std::unordered_map<int, double>>>* agg_ptr,
                     int32_t** out_indices, void** out_data, int data_type,
                     bool* is_data_float32_ptr, int num_matrices) const {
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

  void PredictSparseCSR(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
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

  void PredictSparseCSC(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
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

  void Predict(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
               int data_has_header, const Config& config,
               const char* result_filename) const {
    SHARED_LOCK(mutex_)
    CheckPredictType(predict_type);
    bool is_predict_leaf = false;
    bool is_raw_score = false;
    bool predict_contrib = false;
    if (predict_type == C_API_PREDICT_LEAF_INDEX) {
      is_predict_leaf = true;
    } else if (predict_type == C_API_PREDICT_RAW_SCORE) {
      is_raw_score = true;
    } else if (predict_type == C_API_PREDICT_CONTRIB) {
      predict_contrib = true;
    } else {
      is_raw_score = false;
    }
    Predictor predictor(boosting_.get(), start_iteration, num_iteration, is_raw_score, is_predict_leaf, predict_contrib,
                        config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin);
    bool bool_data_has_header = data_has_header > 0 ? true : false;
    predictor.Predict(data_filename, result_filename, bool_data_has_header, config.predict_disable_shape_check,
                      config.precise_float_parser);
  }

  void PredictToArray(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
                      int data_has_header, const Config& config, std::vector<double>* out_result,
                      int64_t* out_num_row) const {
    SHARED_LOCK(mutex_)
    CheckPredictType(predict_type);
    Predictor predictor(boosting_.get(), start_iteration, num_iteration, predict_type == C_API_PREDICT_RAW_SCORE,
                        predict_type == C_API_PREDICT_LEAF_INDEX, predict_type == C_API_PREDICT_CONTRIB,
                        config.pred_early_stop, config.pred_early_stop_freq, config.pred_early_stop_margin);
    predictor.PredictToArray(data_filename, data_has_header > 0, config.predict_disable_shape_check,
                             config.precise_float_parser, out_result, out_num_row);
  }

  void GetPredictAt(int data_idx, double* out_result, int64_t* out_len) const {
    if (data_idx == 0) {
      RequireTrainData("get the training scores");
    }
    boosting_->GetPredictAt(data_idx, out_result, out_len);
  }

  int64_t GetNumPredictAt(int data_idx) const {
    if (data_idx == 0) {
      RequireTrainData("get the training scores");
    }
    return boosting_->GetNumPredictAt(data_idx);
  }

  void SaveModelToFile(int start_iteration, int num_iteration, int feature_importance_type, const char* filename) const {
    SHARED_LOCK(mutex_)
    boosting_->SaveModelToFile(start_iteration, num_iteration, feature_importance_type, filename);
  }

  void LoadModelFromString(const char* model_str) {
    InvalidateDevicePredictor();
    size_t len = std::strlen(model_str);
    boosting_->LoadModelFromString(model_str, len);
  }

  std::string SaveModelToString(int start_iteration, int num_iteration,
                                int feature_importance_type) const {
    SHARED_LOCK(mutex_)
    return boosting_->SaveModelToString(start_iteration,
                                        num_iteration, feature_importance_type);
  }

  std::string SaveModelToBinary(int start_iteration, int num_iteration,
                                int feature_importance_type, bool with_stats,
                                bool with_diagnostics, bool f32_leaves,
                                int compress_level) const {
    SHARED_LOCK(mutex_)
    return boosting_->SaveModelToBinary(start_iteration, num_iteration,
                                        feature_importance_type, with_stats,
                                        with_diagnostics, f32_leaves,
                                        compress_level);
  }

  void LoadModelFromBinary(const char* buffer, size_t len) {
    InvalidateDevicePredictor();
    boosting_->LoadModelFromBinary(buffer, len);
  }

  void LoadModelFromXGBoostJson(const char* buffer, size_t len,
                                const std::vector<std::string>* feature_names) {
    InvalidateDevicePredictor();
    boosting_->LoadModelFromXGBoostJson(buffer, len, feature_names);
  }

  void LoadModelFromCatBoostJson(const char* buffer, size_t len,
                                 const std::vector<std::string>* feature_names) {
    InvalidateDevicePredictor();
    boosting_->LoadModelFromCatBoostJson(buffer, len, feature_names);
  }

  std::string DumpModel(int start_iteration, int num_iteration,
                        int feature_importance_type) const {
    SHARED_LOCK(mutex_)
    return boosting_->DumpModel(start_iteration, num_iteration,
                                feature_importance_type);
  }

  void GetTreesToDataFrameSizes(int start_iteration,
                                int num_iteration,
                                int64_t* out_num_nodes,
                                int64_t* out_node_index_buf_len,
                                int64_t* out_cat_threshold_buf_len) const {
    SHARED_LOCK(mutex_)
    boosting_->GetTreesToDataFrameSizes(start_iteration, num_iteration,
                                        out_num_nodes, out_node_index_buf_len,
                                        out_cat_threshold_buf_len);
  }

  void TreesToDataFrame(int start_iteration,
                        int num_iteration,
                        int64_t num_nodes,
                        int64_t node_index_buf_len,
                        int64_t cat_threshold_buf_len,
                        const TreeDataFrameBuffers& bufs,
                        uint32_t* out_flags) const {
    SHARED_LOCK(mutex_)
    boosting_->TreesToDataFrame(start_iteration, num_iteration,
                                num_nodes, node_index_buf_len, cat_threshold_buf_len,
                                bufs, out_flags);
  }

  std::vector<double> FeatureImportance(int num_iteration, int importance_type) const {
    SHARED_LOCK(mutex_)
    return boosting_->FeatureImportance(num_iteration, importance_type);
  }

  // Read under the shared lock: another thread training this Booster appends to the model vector meanwhile.
  int GetCurrentIteration() const {
    SHARED_LOCK(mutex_)
    return boosting_->GetCurrentIteration();
  }

  int64_t CalcNumPredict(int num_row, int predict_type, int start_iteration, int num_iteration) const {
    SHARED_LOCK(mutex_)
    return static_cast<int64_t>(num_row) * boosting_->NumPredictOneRow(start_iteration, num_iteration,
      predict_type == C_API_PREDICT_LEAF_INDEX, predict_type == C_API_PREDICT_CONTRIB);
  }

  double UpperBoundValue() const {
    SHARED_LOCK(mutex_)
    return boosting_->GetUpperBoundValue();
  }

  double LowerBoundValue() const {
    SHARED_LOCK(mutex_)
    return boosting_->GetLowerBoundValue();
  }

  double GetLeafValue(int tree_idx, int leaf_idx) const {
    SHARED_LOCK(mutex_)
    return dynamic_cast<GBDTBase*>(boosting_.get())->GetLeafValue(tree_idx, leaf_idx);
  }

  void SetLeafValue(int tree_idx, int leaf_idx, double val) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    dynamic_cast<GBDTBase*>(boosting_.get())->SetLeafValue(tree_idx, leaf_idx, val);
  }

  void ShuffleModels(int start_iter, int end_iter) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    boosting_->ShuffleModels(start_iter, end_iter);
  }

  int GetEvalCounts() const {
    SHARED_LOCK(mutex_)
    int ret = 0;
    for (const auto& metric : train_metric_) {
      ret += static_cast<int>(metric->GetName().size());
    }
    return ret;
  }

  int GetEvalNames(char** out_strs, const int len, const size_t buffer_len, size_t *out_buffer_len) const {
    SHARED_LOCK(mutex_)
    *out_buffer_len = 0;
    int idx = 0;
    for (const auto& metric : train_metric_) {
      for (const auto& name : metric->GetName()) {
        // buffer_len == 0 is a size query: nothing may be written
        if (idx < len && buffer_len > 0) {
          std::memcpy(out_strs[idx], name.c_str(), std::min(name.size() + 1, buffer_len));
          out_strs[idx][buffer_len - 1] = '\0';
        }
        *out_buffer_len = std::max(name.size() + 1, *out_buffer_len);
        ++idx;
      }
    }
    return idx;
  }

  int GetFeatureNames(char** out_strs, const int len, const size_t buffer_len, size_t *out_buffer_len) const {
    SHARED_LOCK(mutex_)
    *out_buffer_len = 0;
    int idx = 0;
    for (const auto& name : boosting_->FeatureNames()) {
      // buffer_len == 0 is a size query: nothing may be written
      if (idx < len && buffer_len > 0) {
        std::memcpy(out_strs[idx], name.c_str(), std::min(name.size() + 1, buffer_len));
        out_strs[idx][buffer_len - 1] = '\0';
      }
      *out_buffer_len = std::max(name.size() + 1, *out_buffer_len);
      ++idx;
    }
    return idx;
  }

  const Boosting* GetBoosting() const { return boosting_.get(); }

  /*! \brief what FLC_BoosterCUDAPredictCostInputs reports (`what`: 1 the split nodes, 2 the device state) */
  void CUDAPredictCostInputs(int start_iteration, int num_iteration, int gpu_device_id, int what, double* out) const {
    SHARED_LOCK(mutex_);
    out[0] = -1.0;
    out[1] = -1.0;
    out[2] = 0.0;
    if (what & 1) {
      const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
      double splits = 0.0;
      for (const Tree* tree : boosting_->TreesInRange(range).trees) {
        splits += tree->MeanSplitsPerRow();
      }
      out[0] = splits;
    }
#ifdef USE_CUDA
    if (what & 2) {
      int usable = 0;
      FLC_HasCUDAPredictor(&usable);
      if (usable) {
        const int64_t free_bytes = CUDAPredictor::FreeDeviceBytes(gpu_device_id);
        out[1] = static_cast<double>(free_bytes);
        if (free_bytes >= 0) {
          out[2] = cuda_predictor_.HasForest(gpu_device_id) ? 1.0 : 0.0;
        }
      }
    }
#else
    (void)gpu_device_id;
#endif  // USE_CUDA
  }

#ifdef USE_CUDA
  /*!
  * \brief Predict dense rows with the native CUDA predictor (normal, raw score or leaf index); the result equals
  *        Predict's on the same rows (see CUDAPredictor)
  */
  void PredictCUDA(int start_iteration, int num_iteration, const Config& config, CUDAPredictRequest request,
                   int64_t* out_len, CUDAPredictStats* stats) const {
    SHARED_LOCK(mutex_);
    CheckPredictType(request.predict_type);
    if (config.pred_early_stop) {
      Log::Fatal("pred_early_stop is not implemented by the CUDA predictor; predict with device='cpu' to use it");
    }
    if (!config.predict_disable_shape_check && request.num_col != boosting_->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n" \
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.",
                 request.num_col, boosting_->MaxFeatureIdx() + 1);
    }
    if (request.device_id < 0) {
      request.device_id = config.gpu_device_id;
    }
    const bool is_leaf = request.predict_type == C_API_PREDICT_LEAF_INDEX;
    const bool is_contrib = request.predict_type == C_API_PREDICT_CONTRIB;
    // with contributions this also checks the model (vector leaves, a FALB model without counts) and sets every
    // tree's depth, as for the CPU predictor
    const Boosting::PredictRange range = boosting_->ResolvePredictRange(start_iteration, num_iteration, is_contrib);
    const int64_t per_row = boosting_->NumPredictOneRow(start_iteration, num_iteration, is_leaf, is_contrib);
    cuda_predictor_.Predict(boosting_.get(), range, request, stats);
    *out_len = per_row * request.num_row;
  }

  /*!
  * \brief This booster's part of a batched CUDA prediction (FLC_BoostersPredictForMatCUDA), with PredictCUDA's checks;
  *        the caller holds SharedLock() until the batch is done
  */
  CUDAPredictJob CUDAJob(int start_iteration, int num_iteration, const Config& config, int predict_type,
                         const void* data, int64_t nrow, int32_t ncol, int64_t row_stride, int64_t col_stride,
                         void* out, int64_t* out_len) const {
    CheckPredictType(predict_type);
    if (config.pred_early_stop) {
      Log::Fatal("pred_early_stop is not implemented by the CUDA predictor; predict with device='cpu' to use it");
    }
    if (!config.predict_disable_shape_check && ncol != boosting_->MaxFeatureIdx() + 1) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n" \
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.",
                 ncol, boosting_->MaxFeatureIdx() + 1);
    }
    CUDAPredictJob job;
    job.boosting = boosting_.get();
    job.predictor = &cuda_predictor_;
    job.range = boosting_->ResolvePredictRange(start_iteration, num_iteration, false);
    job.data = data;
    job.num_row = nrow;
    job.num_col = ncol;
    job.row_stride = row_stride;
    job.col_stride = col_stride;
    job.out = out;
    *out_len = boosting_->NumPredictOneRow(start_iteration, num_iteration, false, false) * nrow;
    return job;
  }

  std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>> SharedLock() const {
    return std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>>(
        new yamc::shared_lock<yamc::alternate::shared_mutex>(&mutex_));
  }
#endif  // USE_CUDA

 private:
  /*! \brief the model changed: device copies, cached single-row predictors, and external FastConfigs are stale */
  void InvalidateDevicePredictor() {
    model_generation_.fetch_add(1, std::memory_order_release);
#ifdef USE_CUDA
    cuda_predictor_.Invalidate();
#endif  // USE_CUDA
    for (int i = 0; i < PREDICTOR_TYPES; ++i) {
      single_row_predictor_[i].reset();
    }
  }
#ifdef USE_CUDA
  /*! \brief the model packed for the CUDA predictor, kept across predictions until the model changes */
  mutable CUDAPredictor cuda_predictor_;
#endif  // USE_CUDA

  // nullptr for a model-loaded Booster: the filename constructor never
  // attaches training data
  const Dataset* train_data_ = nullptr;
  /*! \brief train_data_->field_version() when the objective and training metrics were built from its metadata */
  uint64_t train_data_field_version_ = 0;
  /*! \brief valid_data_[i]->field_version() when valid_metrics_[i] were built */
  std::vector<uint64_t> valid_data_field_versions_;
  /*! \brief train_data_->num_total_features() when the boosting was set up on it */
  int train_data_num_total_features_ = 0;
  std::unique_ptr<Boosting> boosting_;
  std::unique_ptr<SingleRowPredictorInner> single_row_predictor_[PREDICTOR_TYPES];

  /*! \brief All configs */
  Config config_;
  /*! \brief Metric for training data */
  std::vector<std::unique_ptr<Metric>> train_metric_;
  /*! \brief objectives and metrics of failed ResetTrainingData calls, which GBDT may still point at */
  std::vector<std::unique_ptr<ObjectiveFunction>> rejected_reset_objectives_;
  std::vector<std::vector<std::unique_ptr<Metric>>> rejected_reset_metrics_;
  /*! \brief Metrics for validation data */
  std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics_;
  /*! \brief Validation data, one per valid_metrics_ entry (their metrics are rebuilt when the objective changes) */
  std::vector<const Dataset*> valid_data_;
  /*! \brief Training objective function */
  std::unique_ptr<ObjectiveFunction> objective_fun_;
  /*! \brief Monotonic counter incremented on every model or parameter mutation for O(1) FastConfig validation */
  std::atomic<uint64_t> model_generation_{0};
  /*! \brief mutex for threading safe call */
  mutable yamc::alternate::shared_mutex mutex_;
};

}  // namespace Falcata

// explicitly declare symbols from Falcata namespace
using Falcata::AllgatherFunction;
#ifndef LGB_R_BUILD
using Falcata::ArrowBitGet;
using Falcata::ArrowChunkedArray;
using Falcata::ArrowType;
using Falcata::ArrowTypeString;
#endif  // LGB_R_BUILD
using Falcata::Booster;
using Falcata::Common::CheckElementsIntervalClosed;
using Falcata::Common::HalfBitsToFloat;
using Falcata::Common::RemoveQuotationSymbol;
using Falcata::Common::Vector2Ptr;
using Falcata::Common::VectorSize;
using Falcata::Config;
using Falcata::data_size_t;
using Falcata::Dataset;
using Falcata::DatasetLoader;
using Falcata::kZeroThreshold;
using Falcata::FLC_APIHandleException;
using Falcata::Log;
using Falcata::Network;
using Falcata::Random;
using Falcata::ReduceScatterFunction;
using Falcata::SingleRowPredictor;
#ifdef USE_CUDA
using Falcata::CUDAGatherSampleRowsToHost;
using Falcata::gpuAssert;
#endif  // USE_CUDA

// some help functions used to convert data

std::function<std::vector<double>(int row_idx)>
RowFunctionFromDenseMatrix(const void* data, int num_row, int num_col, int data_type, int is_row_major);

template <typename T, bool IS_FLOAT16 = false>
void SampleDenseSmallInt(const void** data, const std::vector<int32_t>& sample_indices,
                         const int32_t* nrow, int32_t ncol, const int* is_row_major,
                         std::vector<std::vector<double>>* sample_values,
                         std::vector<std::vector<int>>* sample_idx);

template <typename T>
void SampleDenseFloat(const void** data, const std::vector<int32_t>& sample_indices,
                      const int32_t* nrow, int32_t ncol, const int* is_row_major,
                      std::vector<std::vector<double>>* sample_values,
                      std::vector<std::vector<int>>* sample_idx);

template<typename T>
std::function<std::vector<std::pair<int, double>>(T idx)>
RowFunctionFromCSR(const void* indptr, int indptr_type, const int32_t* indices,
                   const void* data, int data_type, int64_t nindptr, int64_t nelem);

// CSC_RowIterator: row iterator of one column of a CSC matrix, in c_api_csc_row_iterator.hpp

// Dataset rows and the prediction row loops are 32-bit (data_size_t / int):
// reject larger counts instead of letting them wrap.
static int32_t CheckedRowCount(int64_t nrow, const char* what) {
  if (nrow < 0 || nrow > static_cast<int64_t>(INT32_MAX)) {
    Log::Fatal("%s: %s rows is outside the supported range [0, INT32_MAX]", what,
               std::to_string(nrow).c_str());
  }
  return static_cast<int32_t>(nrow);
}

// The streaming push functions write rows [start_row, start_row + nrow) of a Dataset allocated for num_data rows:
// a range outside it wrote past the bins (heap-buffer-overflow).
static void CheckPushRowRange(const Dataset* dataset, int64_t start_row, int64_t nrow) {
  // a finished Dataset ignores pushed values, so rows pushed after the push that reached the last row
  // (the automatic finish) were dropped without a word
  if (dataset->is_finish_load()) {
    Log::Fatal("Cannot push rows at start_row %s: the Dataset has already finished loading. Without "
               "FLC_DatasetSetWaitForManualFinish, it finishes when a push reaches its last row, so push the rows "
               "in order, or set it and call FLC_DatasetMarkFinished after the last push",
               std::to_string(start_row).c_str());
  }
  const int64_t num_data = dataset->num_data();
  // compare against the remaining rows, so a huge start_row (CSR takes an int64_t) cannot overflow the check
  if (start_row < 0 || nrow < 0 || start_row > num_data || nrow > num_data - start_row) {
    Log::Fatal("Cannot push %s rows at start_row %s: the Dataset has %d rows", std::to_string(nrow).c_str(),
               std::to_string(start_row).c_str(), dataset->num_data());
  }
}

// A Dataset filled by the push functions holds complete bins only after FinishLoad (which merges the per-thread
// push buffers): reading it earlier reads uninitialized bin state. It finishes when a push reaches its last row,
// or on FLC_DatasetMarkFinished when FLC_DatasetSetWaitForManualFinish is set.
static void CheckDatasetFinished(const Dataset* dataset, const char* what) {
  if (dataset != nullptr && !dataset->is_finish_load()) {
    Log::Fatal("Cannot %s: the Dataset has not finished loading. Push all of its rows (the push that reaches the "
               "last row finishes it), or call FLC_DatasetMarkFinished when FLC_DatasetSetWaitForManualFinish is set",
               what);
  }
}

// One iterator per column of a CSC matrix, built by a prediction thread on its first row; out of line so the
// per-row check in the prediction loop stays a single compare.
#if defined(__GNUC__)
__attribute__((noinline, cold))
#endif
static void BuildCSCColumnIterators(std::vector<CSC_RowIterator>* iterators, const void* col_ptr, int col_ptr_type,
                             const int32_t* indices, const void* data, int data_type, int64_t ncol_ptr,
                             int64_t nelem) {
  const int ncol = static_cast<int>(ncol_ptr - 1);
  iterators->reserve(ncol);
  for (int j = 0; j < ncol; ++j) {
    iterators->emplace_back(col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nelem, j);
  }
}

// start of c_api functions

namespace {
// One buffer per thread for the whole library: FLC_SetLastError and FLC_GetLastError are both defined here, so a
// caller in another translation unit or library (the SWIG wrapper) sets the message FLC_GetLastError returns.
constexpr size_t kLastErrorBufferSize = 512;
char* LastErrorMsg() {
  static THREAD_LOCAL char err_msg[kLastErrorBufferSize] = "Everything is fine";
  return err_msg;
}
}  // namespace

const char* FLC_GetLastError() {
  return LastErrorMsg();
}

void FLC_SetLastError(const char* msg) {
  snprintf(LastErrorMsg(), kLastErrorBufferSize, "%s", msg);
}

int FLC_DumpParamAliases(int64_t buffer_len,
                          int64_t* out_len,
                          char* out_str) {
  API_BEGIN();
  std::string aliases = Config::DumpAliases();
  *out_len = static_cast<int64_t>(aliases.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, aliases.c_str(), *out_len);
  }
  API_END();
}

int FLC_RegisterLogCallback(void (*callback)(const char*)) {
  API_BEGIN();
  Log::ResetCallBack(callback);
  API_END();
}

static inline int SampleCount(int32_t total_nrow, const Config& config) {
  return static_cast<int>(total_nrow < config.bin_construct_sample_cnt ? total_nrow : config.bin_construct_sample_cnt);
}

static inline std::vector<int32_t> CreateSampleIndices(int32_t total_nrow, const Config& config) {
  Random rand(config.data_random_seed);
  int sample_cnt = SampleCount(total_nrow, config);
  return rand.Sample(total_nrow, sample_cnt);
}

#ifdef USE_CUDA
// Creates the CUDA context of the device a device_type=cuda construct uses
// (gpu_device_id, else device 0 as training does) on a helper thread, so the
// one-time context creation overlaps the construct's host work (sampling, bin
// finding, bundling) instead of stalling its first CUDA call. Joins on
// destruction. Errors stay on the helper thread; a construct that cannot use
// the device fails at its own first CUDA call as before.
class CUDAContextWarmup {
 public:
  explicit CUDAContextWarmup(const Config& config) {
    if (config.device_type != std::string("cuda")) {
      return;
    }
    const int device = config.gpu_device_id >= 0 ? config.gpu_device_id : 0;
    thread_ = std::thread([device]() {
      if (cudaSetDevice(device) == cudaSuccess) {
        cudaFree(nullptr);
      }
    });
  }
  ~CUDAContextWarmup() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }
  CUDAContextWarmup(const CUDAContextWarmup&) = delete;
  CUDAContextWarmup& operator=(const CUDAContextWarmup&) = delete;

 private:
  std::thread thread_;
};
#endif  // USE_CUDA

// Parses and validates the missing_sentinel dataset parameter for a dense
// matrix input of the given C API dtype. Returns NaN when the parameter is
// unset (NaN compares unequal to every value, so all sentinel rewrites
// downstream become no-ops).
static double DenseMissingSentinel(const Config& config, int data_type) {
  if (config.missing_sentinel.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double sentinel = 0.0;
  if (!Falcata::Common::AtofAndCheck(config.missing_sentinel.c_str(),
                                     &sentinel) ||
      !std::isfinite(sentinel)) {
    Log::Fatal("missing_sentinel=%s is not a finite number",
               config.missing_sentinel.c_str());
  }
  if (sentinel == 0.0) {
    // zero is filtered from the bin-boundary sample before the rewrite could
    // see it (and usually IS a most-frequent value); use zero_as_missing
    Log::Fatal("missing_sentinel must be nonzero (use zero_as_missing "
               "instead)");
  }
  if (!config.use_missing) {
    Log::Fatal("missing_sentinel requires use_missing=true");
  }
  if (config.linear_tree) {
    Log::Fatal("missing_sentinel is not supported with linear_tree");
  }
  if (data_type == C_API_DTYPE_FLOAT32 || data_type == C_API_DTYPE_FLOAT64) {
    Log::Fatal("missing_sentinel is only supported for integer and float16 "
               "matrix inputs; convert the sentinel to NaN in float32/64 "
               "data directly");
  }
  return sentinel;
}

// Rewrites sampled values equal to the declared sentinel to NaN before bin
// boundaries are found, mirroring the caller-side sentinel-to-NaN conversion
// the sentinel stands in for. No-op when the sentinel is unset (NaN).
static void ApplyMissingSentinelToSample(
    double sentinel, std::vector<std::vector<double>>* sample_values) {
  if (std::isnan(sentinel)) {
    return;
  }
  for (auto& col : *sample_values) {
    for (auto& value : col) {
      if (value == sentinel) {
        value = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
}

// CSC_RowIterator walks a column's stored rows in order and returns 0 for a row it has passed, so row
// indices that are not strictly increasing within a column (unsorted, or a row stored twice) were read as
// different values without any error: training and prediction silently used the wrong matrix.
static void CheckCSCRowIndicesSorted(const void* col_ptr, int col_ptr_type, const int32_t* indices,
                                     int64_t ncol_ptr, int64_t nelem, const char* what) {
  if (col_ptr == nullptr || indices == nullptr || ncol_ptr < 2) {
    return;
  }
  if (col_ptr_type != C_API_DTYPE_INT32 && col_ptr_type != C_API_DTYPE_INT64) {
    return;  // rejected where the column pointers are read
  }
  auto col_start = [col_ptr, col_ptr_type](int64_t j) -> int64_t {
    return col_ptr_type == C_API_DTYPE_INT32 ? static_cast<const int32_t*>(col_ptr)[j]
                                             : static_cast<const int64_t*>(col_ptr)[j];
  };
  const int64_t num_cols = ncol_ptr - 1;
  if (nelem >= 65536 && num_cols >= 4 && OMP_NUM_THREADS() > 1) {
    std::atomic<int64_t> first_bad_col(num_cols);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int64_t j = 0; j < num_cols; ++j) {
      if (j >= first_bad_col.load(std::memory_order_relaxed)) {
        continue;
      }
      const int64_t start = col_start(j);
      const int64_t end = col_start(j + 1);
      if (start < 0 || end > nelem || start > end) {
        continue;  // a malformed range is not this check's to report
      }
      for (int64_t k = start + 1; k < end; ++k) {
        if (indices[k] <= indices[k - 1]) {
          int64_t prev = first_bad_col.load(std::memory_order_relaxed);
          while (j < prev && !first_bad_col.compare_exchange_weak(prev, j, std::memory_order_relaxed)) {
          }
          break;
        }
      }
    }
    const int64_t bad_col = first_bad_col.load(std::memory_order_relaxed);
    if (bad_col < num_cols) {
      const int64_t start = col_start(bad_col);
      const int64_t end = col_start(bad_col + 1);
      for (int64_t k = start + 1; k < end; ++k) {
        if (indices[k] <= indices[k - 1]) {
          Log::Fatal("%s: the row indices of column %s are not strictly increasing (row %d follows row %d). Sort "
                     "each column's row indices and merge duplicate entries (scipy: sum_duplicates())",
                     what, std::to_string(bad_col).c_str(), indices[k], indices[k - 1]);
        }
      }
    }
    return;
  }
  for (int64_t j = 0; j < num_cols; ++j) {
    const int64_t start = col_start(j);
    const int64_t end = col_start(j + 1);
    if (start < 0 || end > nelem || start > end) {
      continue;  // a malformed range is not this check's to report
    }
    for (int64_t k = start + 1; k < end; ++k) {
      if (indices[k] <= indices[k - 1]) {
        Log::Fatal("%s: the row indices of column %s are not strictly increasing (row %d follows row %d). Sort "
                   "each column's row indices and merge duplicate entries (scipy: sum_duplicates())",
                   what, std::to_string(j).c_str(), indices[k], indices[k - 1]);
      }
    }
  }
}

template <typename IndPtrT, typename DataT>
static void SampleCSRDirect(const void* indptr, const int32_t* indices, const void* data,
                            int64_t num_col, const std::vector<int32_t>& sample_indices,
                            std::vector<std::vector<double>>* sample_values,
                            std::vector<std::vector<int>>* sample_idx) {
  const int32_t sample_cnt = static_cast<int32_t>(sample_indices.size());
  if (sample_cnt <= 0) {
    return;
  }
  const int num_cols = static_cast<int>(num_col);
  const IndPtrT* indptr_ptr = reinterpret_cast<const IndPtrT*>(indptr);
  const DataT* data_ptr = reinterpret_cast<const DataT*>(data);

  int sample_threads = std::min<int>(OMP_NUM_THREADS(), std::max<int>(1, sample_cnt / 256));
  const int64_t max_threads_mem = std::max<int64_t>(
      1, (64LL * 1024 * 1024) / (std::max<int64_t>(1, num_col) * static_cast<int64_t>(sizeof(size_t))));
  sample_threads = static_cast<int>(std::min<int64_t>(sample_threads, max_threads_mem));

  if (sample_threads <= 1) {
    for (int32_t i = 0; i < sample_cnt; ++i) {
      const int32_t row = sample_indices[static_cast<size_t>(i)];
      const int64_t start = static_cast<int64_t>(indptr_ptr[row]);
      const int64_t end = static_cast<int64_t>(indptr_ptr[row + 1]);
      for (int64_t k = start; k < end; ++k) {
        const int32_t col = indices[k];
        if (col < 0 || col >= num_cols) {
          Log::Fatal("CSR column index %d is outside [0, %d)", col, num_cols);
        }
        const double val = static_cast<double>(data_ptr[k]);
        if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
          (*sample_values)[static_cast<size_t>(col)].emplace_back(val);
          (*sample_idx)[static_cast<size_t>(col)].emplace_back(i);
        }
      }
    }
    return;
  }

  // Two-pass parallel count + exact allocation + lock-free scatter across disjoint
  // contiguous sample-index chunks preserves the exact single-threaded sample order.
  // Iterate over chunk indices (not omp_get_thread_num()) so every chunk is processed
  // even when OpenMP supplies a smaller team (OMP_THREAD_LIMIT, OMP_DYNAMIC, nested team).
  const int32_t chunk = (sample_cnt + sample_threads - 1) / sample_threads;
  std::vector<size_t> counts(static_cast<size_t>(sample_threads) * static_cast<size_t>(num_cols), 0);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(sample_threads) schedule(static, 1)
  for (int t = 0; t < sample_threads; ++t) {
    OMP_LOOP_EX_BEGIN();
    const int32_t r_start = std::min<int32_t>(sample_cnt, t * chunk);
    const int32_t r_end = std::min<int32_t>(sample_cnt, r_start + chunk);
    size_t* my_counts = counts.data() + static_cast<size_t>(t) * static_cast<size_t>(num_cols);
    for (int32_t i = r_start; i < r_end; ++i) {
      const int32_t row = sample_indices[static_cast<size_t>(i)];
      const int64_t start = static_cast<int64_t>(indptr_ptr[row]);
      const int64_t end = static_cast<int64_t>(indptr_ptr[row + 1]);
      for (int64_t k = start; k < end; ++k) {
        const int32_t col = indices[k];
        if (col < 0 || col >= num_cols) {
          Log::Fatal("CSR column index %d is outside [0, %d)", col, num_cols);
        }
        const double val = static_cast<double>(data_ptr[k]);
        if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
          ++my_counts[col];
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  #pragma omp parallel for num_threads(sample_threads) schedule(static)
  for (int col = 0; col < num_cols; ++col) {
    size_t sum = 0;
    for (int t = 0; t < sample_threads; ++t) {
      size_t& entry = counts[static_cast<size_t>(t) * static_cast<size_t>(num_cols) + static_cast<size_t>(col)];
      const size_t c = entry;
      entry = sum;
      sum += c;
    }
    (*sample_values)[static_cast<size_t>(col)].resize(sum);
    (*sample_idx)[static_cast<size_t>(col)].resize(sum);
  }

  #pragma omp parallel for num_threads(sample_threads) schedule(static, 1)
  for (int t = 0; t < sample_threads; ++t) {
    const int32_t r_start = std::min<int32_t>(sample_cnt, t * chunk);
    const int32_t r_end = std::min<int32_t>(sample_cnt, r_start + chunk);
    size_t* my_offsets = counts.data() + static_cast<size_t>(t) * static_cast<size_t>(num_cols);
    for (int32_t i = r_start; i < r_end; ++i) {
      const int32_t row = sample_indices[static_cast<size_t>(i)];
      const int64_t start = static_cast<int64_t>(indptr_ptr[row]);
      const int64_t end = static_cast<int64_t>(indptr_ptr[row + 1]);
      for (int64_t k = start; k < end; ++k) {
        const int32_t col = indices[k];
        const double val = static_cast<double>(data_ptr[k]);
        if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
          const size_t pos = my_offsets[col]++;
          (*sample_values)[static_cast<size_t>(col)][pos] = val;
          (*sample_idx)[static_cast<size_t>(col)][pos] = i;
        }
      }
    }
  }
}

static void SampleCSR(const void* indptr, int indptr_type, const int32_t* indices,
                      const void* data, int data_type, int64_t num_col,
                      const std::vector<int32_t>& sample_indices,
                      std::vector<std::vector<double>>* sample_values,
                      std::vector<std::vector<int>>* sample_idx) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (indptr_type == C_API_DTYPE_INT32) {
      SampleCSRDirect<int32_t, float>(indptr, indices, data, num_col, sample_indices, sample_values, sample_idx);
    } else if (indptr_type == C_API_DTYPE_INT64) {
      SampleCSRDirect<int64_t, float>(indptr, indices, data, num_col, sample_indices, sample_values, sample_idx);
    } else {
      Log::Fatal("Unknown data type in RowFunctionFromCSR");
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (indptr_type == C_API_DTYPE_INT32) {
      SampleCSRDirect<int32_t, double>(indptr, indices, data, num_col, sample_indices, sample_values, sample_idx);
    } else if (indptr_type == C_API_DTYPE_INT64) {
      SampleCSRDirect<int64_t, double>(indptr, indices, data, num_col, sample_indices, sample_values, sample_idx);
    } else {
      Log::Fatal("Unknown data type in RowFunctionFromCSR");
    }
  } else {
    Log::Fatal("Unknown data type in RowFunctionFromCSR");
  }
}

static void PushCSRToDataset(Dataset* dataset, const void* indptr, int indptr_type,
                             const int32_t* indices, const void* data, int data_type,
                             int32_t nrow, data_size_t start_row, int push_threads,
                             int tid_offset = 0) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (indptr_type == C_API_DTYPE_INT32) {
      dataset->PushCSRRows(reinterpret_cast<const int32_t*>(indptr), indices,
                           reinterpret_cast<const float*>(data), nrow, start_row, push_threads, tid_offset);
    } else if (indptr_type == C_API_DTYPE_INT64) {
      dataset->PushCSRRows(reinterpret_cast<const int64_t*>(indptr), indices,
                           reinterpret_cast<const float*>(data), nrow, start_row, push_threads, tid_offset);
    } else {
      Log::Fatal("Unknown data type in RowFunctionFromCSR");
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (indptr_type == C_API_DTYPE_INT32) {
      dataset->PushCSRRows(reinterpret_cast<const int32_t*>(indptr), indices,
                           reinterpret_cast<const double*>(data), nrow, start_row, push_threads, tid_offset);
    } else if (indptr_type == C_API_DTYPE_INT64) {
      dataset->PushCSRRows(reinterpret_cast<const int64_t*>(indptr), indices,
                           reinterpret_cast<const double*>(data), nrow, start_row, push_threads, tid_offset);
    } else {
      Log::Fatal("Unknown data type in RowFunctionFromCSR");
    }
  } else {
    Log::Fatal("Unknown data type in RowFunctionFromCSR");
  }
}

template <typename ColPtrT, typename DataT>
static void SampleCSCDirect(const void* col_ptr, const int32_t* indices, const void* data,
                            int64_t ncol_ptr, int32_t nrow,
                            const std::vector<int32_t>& sample_indices,
                            std::vector<std::vector<double>>* sample_values,
                            std::vector<std::vector<int>>* sample_idx) {
  const int num_cols = static_cast<int>(ncol_ptr - 1);
  const int sample_cnt = static_cast<int>(sample_indices.size());
  if (num_cols <= 0 || sample_cnt <= 0) {
    return;
  }
  const ColPtrT* col_ptr_typed = reinterpret_cast<const ColPtrT*>(col_ptr);
  const DataT* data_typed = reinterpret_cast<const DataT*>(data);
  const bool all_rows_sampled = (sample_cnt == nrow);
  // Build a direct row->sample_idx LUT when nrow fits comfortably in L3 cache (<= 8 MB).
  constexpr int32_t kMaxRowLut = 2 << 20;
  std::vector<int32_t> row_to_sample;
  if (!all_rows_sampled && nrow <= kMaxRowLut) {
    row_to_sample.assign(static_cast<size_t>(nrow), -1);
    for (int j = 0; j < sample_cnt; ++j) {
      row_to_sample[static_cast<size_t>(sample_indices[static_cast<size_t>(j)])] = j;
    }
  }
  const int32_t* r2s_ptr = row_to_sample.empty() ? nullptr : row_to_sample.data();
  const int32_t* sample_ptr = sample_indices.data();
  const uint32_t nrow_u32 = static_cast<uint32_t>(nrow);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < num_cols; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int64_t start = static_cast<int64_t>(col_ptr_typed[i]);
    const int64_t end = static_cast<int64_t>(col_ptr_typed[i + 1]);
    // Match CSC_RowIterator::Get/NextNonZero: a negative stored row index terminates
    // the column scan (since indices are strictly increasing, start holds the minimum).
    if (start >= end || indices[start] < 0) {
      continue;
    }
    auto& vals = (*sample_values)[static_cast<size_t>(i)];
    auto& idxs = (*sample_idx)[static_cast<size_t>(i)];
    const int64_t col_nnz = end - start;
    if (all_rows_sampled) {
      const size_t cap = static_cast<size_t>(std::min<int64_t>(col_nnz, sample_cnt));
      vals.reserve(cap);
      idxs.reserve(cap);
      for (int64_t k = start; k < end; ++k) {
        const int32_t r = indices[k];
        if (static_cast<uint32_t>(r) >= nrow_u32) {
          continue;
        }
        const double val = static_cast<double>(data_typed[k]);
        if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
          vals.emplace_back(val);
          idxs.emplace_back(r);
        }
      }
    } else if (r2s_ptr != nullptr) {
      const size_t est = static_cast<size_t>(std::min<int64_t>(
          col_nnz, (col_nnz * static_cast<int64_t>(sample_cnt)) / std::max<int32_t>(1, nrow) + 32));
      vals.reserve(est);
      idxs.reserve(est);
      for (int64_t k = start; k < end; ++k) {
        const int32_t r = indices[k];
        if (static_cast<uint32_t>(r) >= nrow_u32) {
          continue;
        }
        const int32_t sidx = r2s_ptr[r];
        if (sidx >= 0) {
          const double val = static_cast<double>(data_typed[k]);
          if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
            vals.emplace_back(val);
            idxs.emplace_back(sidx);
          }
        }
      }
    } else if (col_nnz * 16 < static_cast<int64_t>(sample_cnt)) {
      int j_lo = 0;
      for (int64_t k = start; k < end && j_lo < sample_cnt; ++k) {
        const int32_t r = indices[k];
        if (r < sample_ptr[j_lo]) {
          continue;
        }
        const int32_t* it = std::lower_bound(sample_ptr + j_lo, sample_ptr + sample_cnt, r);
        j_lo = static_cast<int>(it - sample_ptr);
        if (j_lo < sample_cnt && *it == r) {
          const double val = static_cast<double>(data_typed[k]);
          if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
            vals.emplace_back(val);
            idxs.emplace_back(j_lo);
          }
          ++j_lo;
        }
      }
    } else {
      int64_t k = start;
      int j = 0;
      while (k < end && j < sample_cnt) {
        const int32_t r = indices[k];
        const int32_t s = sample_ptr[j];
        if (r < s) {
          ++k;
        } else if (r > s) {
          ++j;
        } else {
          const double val = static_cast<double>(data_typed[k]);
          if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
            vals.emplace_back(val);
            idxs.emplace_back(j);
          }
          ++k;
          ++j;
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

static void SampleCSC(const void* col_ptr, int col_ptr_type, const int32_t* indices,
                      const void* data, int data_type, int64_t ncol_ptr, int32_t nrow,
                      const std::vector<int32_t>& sample_indices,
                      std::vector<std::vector<double>>* sample_values,
                      std::vector<std::vector<int>>* sample_idx) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      SampleCSCDirect<int32_t, float>(col_ptr, indices, data, ncol_ptr, nrow, sample_indices, sample_values, sample_idx);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      SampleCSCDirect<int64_t, float>(col_ptr, indices, data, ncol_ptr, nrow, sample_indices, sample_values, sample_idx);
    } else {
      Log::Fatal("Unknown data type in CSC matrix");
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      SampleCSCDirect<int32_t, double>(col_ptr, indices, data, ncol_ptr, nrow, sample_indices, sample_values, sample_idx);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      SampleCSCDirect<int64_t, double>(col_ptr, indices, data, ncol_ptr, nrow, sample_indices, sample_values, sample_idx);
    } else {
      Log::Fatal("Unknown data type in CSC matrix");
    }
  } else {
    Log::Fatal("Unknown data type in CSC matrix");
  }
}

template <typename ColPtrT, typename DataT>
static void PushCSCDirect(Dataset* dataset, const void* col_ptr, const int32_t* indices,
                          const void* data, int64_t ncol_ptr, int32_t nrow) {
  const int num_cols = static_cast<int>(ncol_ptr - 1);
  if (num_cols <= 0 || nrow <= 0) {
    return;
  }
  const ColPtrT* col_ptr_typed = reinterpret_cast<const ColPtrT*>(col_ptr);
  const DataT* data_typed = reinterpret_cast<const DataT*>(data);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < num_cols; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int tid = omp_get_thread_num();
    const Dataset::ColumnPushHandle handle = dataset->GetColumnPushHandle(i);
    if (handle.target == nullptr) {
      continue;
    }
    const int64_t start = static_cast<int64_t>(col_ptr_typed[i]);
    const int64_t end = static_cast<int64_t>(col_ptr_typed[i + 1]);
    constexpr data_size_t kBlock = 512;
    if (handle.mapper->GetDefaultBin() == handle.mapper->GetMostFreqBin()) {
      data_size_t row_buf[kBlock];
      uint32_t bin_buf[kBlock];
      data_size_t buf_cnt = 0;
      for (int64_t k = start; k < end; ++k) {
        const int32_t row_idx = indices[k];
        if (row_idx < 0 || row_idx >= nrow) {
          break;
        }
        const double val = static_cast<double>(data_typed[k]);
        const uint32_t encoded = handle.EncodeValue(val);
        if (encoded != Falcata::Bin::kSkipBin) {
          row_buf[buf_cnt] = row_idx;
          bin_buf[buf_cnt] = encoded;
          ++buf_cnt;
          if (buf_cnt == kBlock) {
            handle.target->PushIndexedBlock(tid, buf_cnt, row_buf, bin_buf);
            buf_cnt = 0;
          }
        }
        if (handle.raw_data != nullptr) {
          handle.raw_data[row_idx] = static_cast<float>(val);
        }
      }
      if (buf_cnt > 0) {
        handle.target->PushIndexedBlock(tid, buf_cnt, row_buf, bin_buf);
      }
    } else {
      const uint32_t zero_bin = handle.EncodeValue(0.0);
      uint32_t bins[kBlock];
      // Match CSC_RowIterator::Get: a negative stored row index terminates the column scan.
      int64_t k = (start < end && indices[start] < 0) ? end : start;
      for (data_size_t r0 = 0; r0 < nrow; r0 += kBlock) {
        const data_size_t cnt = std::min<data_size_t>(kBlock, nrow - r0);
        const data_size_t r1 = r0 + cnt;
        std::fill_n(bins, cnt, zero_bin);
        if (handle.raw_data != nullptr) {
          std::fill_n(handle.raw_data + r0, cnt, 0.0f);
        }
        while (k < end && indices[k] < r1) {
          const data_size_t r = indices[k];
          const double val = static_cast<double>(data_typed[k]);
          bins[r - r0] = handle.EncodeValue(val);
          if (handle.raw_data != nullptr) {
            handle.raw_data[r] = static_cast<float>(val);
          }
          ++k;
        }
        handle.target->PushBlock(tid, r0, cnt, bins);
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

static void PushCSCToDataset(Dataset* dataset, const void* col_ptr, int col_ptr_type,
                             const int32_t* indices, const void* data, int data_type,
                             int64_t ncol_ptr, int32_t nrow) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      PushCSCDirect<int32_t, float>(dataset, col_ptr, indices, data, ncol_ptr, nrow);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      PushCSCDirect<int64_t, float>(dataset, col_ptr, indices, data, ncol_ptr, nrow);
    } else {
      Log::Fatal("Unknown data type in CSC matrix");
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      PushCSCDirect<int32_t, double>(dataset, col_ptr, indices, data, ncol_ptr, nrow);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      PushCSCDirect<int64_t, double>(dataset, col_ptr, indices, data, ncol_ptr, nrow);
    } else {
      Log::Fatal("Unknown data type in CSC matrix");
    }
  } else {
    Log::Fatal("Unknown data type in CSC matrix");
  }
}

// The push buffers of a sparse bin are indexed by OpenMP thread id (plus omp_max_threads * tid after
// InitStreaming). They were sized by the thread counts at bin creation / InitStreaming, but a push ran with the
// OpenMP thread count of the moment and took any tid: a larger count, or a tid past those InitStreaming
// registered, wrote past the buffers. Returns the OpenMP threads the push may use.
static int PreparePushThreads(Dataset* dataset, int32_t tid) {
  if (dataset->streaming_num_threads() > 0) {
    if (tid < 0 || tid >= dataset->streaming_num_threads()) {
      Log::Fatal("Push thread id %d is outside the %d threads registered by FLC_DatasetInitStreaming", tid,
                 dataset->streaming_num_threads());
    }
    // concurrent pushes share the buffers sized by InitStreaming: stay within them rather than grow them
    return std::max(1, std::min(OMP_NUM_THREADS(), dataset->omp_max_threads()));
  }
  if (tid < 0) {
    Log::Fatal("Push thread id %d must be non-negative", tid);
  }
  const int num_threads = OMP_NUM_THREADS();
  if (tid == 0) {
    // grow-only, so it does not reallocate under a concurrent push from another external thread (without
    // InitStreaming, such pushes keep their old layout: omp thread + num_threads * tid)
    dataset->ReservePushThreads(num_threads);
  }
  return num_threads;
}

// Guard for input formats that do not implement the sentinel rewrite: a
// silently ignored sentinel would bin the sentinel as a real value.
static void CheckNoMissingSentinel(const Config& config, const char* what) {
  if (!config.missing_sentinel.empty()) {
    Log::Fatal("missing_sentinel is not supported for %s input", what);
  }
}

int FLC_GetSampleCount(int32_t num_total_row,
                        const char* parameters,
                        int* out) {
  API_BEGIN();
  if (out == nullptr) {
    Log::Fatal("FLC_GetSampleCount output is nullptr");
  }
  if (num_total_row < 0) {
    Log::Fatal("FLC_GetSampleCount: num_total_row (%d) is negative", num_total_row);
  }
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);

  *out = SampleCount(num_total_row, config);
  API_END();
}

int FLC_SampleIndices(int32_t num_total_row,
                       const char* parameters,
                       void* out,
                       int32_t* out_len) {
  // This API is to keep python binding's behavior the same with C++ implementation.
  // Sample count, random seed etc. should be provided in parameters.
  API_BEGIN();
  if (out == nullptr) {
    Log::Fatal("FLC_SampleIndices output is nullptr");
  }
  if (num_total_row < 0) {
    Log::Fatal("FLC_SampleIndices: num_total_row (%d) is negative", num_total_row);
  }
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);

  auto sample_indices = CreateSampleIndices(num_total_row, config);
  if (!sample_indices.empty()) {  // an empty vector's data() may be null, which memcpy must not get
    memcpy(out, sample_indices.data(), sizeof(int32_t) * sample_indices.size());
  }
  *out_len = static_cast<int32_t>(sample_indices.size());
  API_END();
}

int FLC_ByteBufferGetAt(ByteBufferHandle handle, int32_t index, uint8_t* out_val) {
  API_BEGIN();
  Falcata::ByteBuffer* byteBuffer = reinterpret_cast<Falcata::ByteBuffer*>(handle);
  *out_val = byteBuffer->GetAt(index);
  API_END();
}

int FLC_ByteBufferFree(ByteBufferHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::ByteBuffer*>(handle);
  API_END();
}

int FLC_DatasetCreateFromFile(const char* filename,
                               const char* parameters,
                               const DatasetHandle reference,
                               DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  CheckNoMissingSentinel(config, "file");
  DatasetLoader loader(config, nullptr, 1, filename);
  if (reference == nullptr) {
    if (Network::num_machines() == 1) {
      *out = loader.LoadFromFile(filename);
    } else {
      *out = loader.LoadFromFile(filename, Network::rank(), Network::num_machines());
    }
  } else {
    *out = loader.LoadFromFileAlignWithOtherDataset(filename,
                                                    reinterpret_cast<const Dataset*>(reference));
  }
  API_END();
}

int FLC_DatasetCreateFromSampledColumn(double** sample_data,
                                        int** sample_indices,
                                        int32_t ncol,
                                        const int* num_per_col,
                                        int32_t num_sample_row,
                                        int32_t num_local_row,
                                        int64_t num_dist_row,
                                        const char* parameters,
                                        DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  DatasetLoader loader(config, nullptr, 1, nullptr);
  *out = loader.ConstructFromSampleData(sample_data,
                                        sample_indices,
                                        ncol,
                                        num_per_col,
                                        num_sample_row,
                                        static_cast<data_size_t>(num_local_row),
                                        num_dist_row);
  API_END();
}

int FLC_DatasetCreateByReference(const DatasetHandle reference,
                                  int64_t num_total_row,
                                  DatasetHandle* out) {
  API_BEGIN();
  std::unique_ptr<Dataset> ret;
  data_size_t nrows = static_cast<data_size_t>(num_total_row);
  ret.reset(new Dataset(nrows));
  const Dataset* reference_dataset = reinterpret_cast<const Dataset*>(reference);
  ret->CreateValid(reference_dataset);
  ret->InitByReference(nrows, reference_dataset);
  if (ret->has_raw()) {
    // size it once here: the push functions then resize to the same size, a
    // no-op, so concurrent streaming pushes never reallocate the raw buffer
    ret->ResizeRaw(nrows);
  }
  *out = ret.release();
  API_END();
}

int FLC_DatasetCreateFromSerializedReference(const void* ref_buffer,
                                              int32_t ref_buffer_size,
                                              int64_t num_row,
                                              int32_t num_classes,
                                              const char* parameters,
                                              DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  DatasetLoader loader(config, nullptr, 1, nullptr);
  *out = loader.LoadFromSerializedReference(static_cast<const char*>(ref_buffer),
    static_cast<size_t>(ref_buffer_size),
    static_cast<data_size_t>(num_row),
    num_classes);
  API_END();
}

int FLC_DatasetInitStreaming(DatasetHandle dataset,
                              int32_t has_weights,
                              int32_t has_init_scores,
                              int32_t has_queries,
                              int32_t nclasses,
                              int32_t nthreads,
                              int32_t omp_max_threads) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  auto num_data = p_dataset->num_data();
  p_dataset->InitStreaming(num_data, has_weights, has_init_scores, has_queries, nclasses, nthreads, omp_max_threads);
  if (p_dataset->has_raw()) {
    // allocate before the (possibly concurrent) pushes, which then only
    // resize to the same size
    p_dataset->ResizeRaw(num_data);
  }
  p_dataset->set_wait_for_manual_finish(true);
  API_END();
}

int FLC_DatasetPushRows(DatasetHandle dataset,
                         const void* data,
                         int data_type,
                         int32_t nrow,
                         int32_t ncol,
                         int32_t start_row) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  CheckPushRowRange(p_dataset, start_row, nrow);
  auto get_row_fun = RowFunctionFromDenseMatrix(data, nrow, ncol, data_type, 1);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }
  const int push_threads = PreparePushThreads(p_dataset, 0);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(push_threads) schedule(static)
  for (int i = 0; i < nrow; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int tid = omp_get_thread_num();
    auto one_row = get_row_fun(i);
    p_dataset->PushOneRow(tid, start_row + i, one_row);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  if (!p_dataset->wait_for_manual_finish() && (start_row + nrow == p_dataset->num_data())) {
    p_dataset->FinishLoad();
  }
  API_END();
}

int FLC_DatasetPushRowsWithMetadata(DatasetHandle dataset,
                                     const void* data,
                                     int data_type,
                                     int32_t nrow,
                                     int32_t ncol,
                                     int32_t start_row,
                                     const float* labels,
                                     const float* weights,
                                     const double* init_scores,
                                     const int32_t* queries,
                                     int32_t tid) {
  API_BEGIN();
#ifdef LABEL_T_USE_DOUBLE
  Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#endif
  if (!data) {
    Log::Fatal("data cannot be null.");
  }
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  CheckPushRowRange(p_dataset, start_row, nrow);
  auto get_row_fun = RowFunctionFromDenseMatrix(data, nrow, ncol, data_type, 1);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }

  const int push_threads = PreparePushThreads(p_dataset, tid);
  // the stride of the external thread ids: the buffers InitStreaming made per external thread
  const int max_omp_threads = p_dataset->streaming_num_threads() > 0 ? p_dataset->omp_max_threads() : push_threads;

  OMP_INIT_EX();
#pragma omp parallel for num_threads(push_threads) schedule(static)
  for (int i = 0; i < nrow; ++i) {
    OMP_LOOP_EX_BEGIN();
    // convert internal thread id to be unique based on external thread id
    const int internal_tid = omp_get_thread_num() + (max_omp_threads * tid);
    auto one_row = get_row_fun(i);
    p_dataset->PushOneRow(internal_tid, start_row + i, one_row);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  p_dataset->InsertMetadataAt(start_row, nrow, labels, weights, init_scores, queries);

  if (!p_dataset->wait_for_manual_finish() && (start_row + nrow == p_dataset->num_data())) {
    p_dataset->FinishLoad();
  }
  API_END();
}

int FLC_DatasetPushRowsByCSR(DatasetHandle dataset,
                              const void* indptr,
                              int indptr_type,
                              const int32_t* indices,
                              const void* data,
                              int data_type,
                              int64_t nindptr,
                              int64_t /*nelem*/,
                              int64_t,
                              int64_t start_row) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "CSR rows to push");
  CheckPushRowRange(p_dataset, start_row, nrow);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }
  const int push_threads = PreparePushThreads(p_dataset, 0);
  PushCSRToDataset(p_dataset, indptr, indptr_type, indices, data, data_type,
                   nrow, static_cast<data_size_t>(start_row), push_threads);
  if (!p_dataset->wait_for_manual_finish() && (start_row + nrow == static_cast<int64_t>(p_dataset->num_data()))) {
    p_dataset->FinishLoad();
  }
  API_END();
}

int FLC_DatasetPushRowsByCSRWithMetadata(DatasetHandle dataset,
                                          const void* indptr,
                                          int indptr_type,
                                          const int32_t* indices,
                                          const void* data,
                                          int data_type,
                                          int64_t nindptr,
                                          int64_t /*nelem*/,
                                          int64_t start_row,
                                          const float* labels,
                                          const float* weights,
                                          const double* init_scores,
                                          const int32_t* queries,
                                          int32_t tid) {
  API_BEGIN();
#ifdef LABEL_T_USE_DOUBLE
  Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#endif
  if (!data) {
    Log::Fatal("data cannot be null.");
  }
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "CSR rows to push");
  CheckPushRowRange(p_dataset, start_row, nrow);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }

  const int push_threads = PreparePushThreads(p_dataset, tid);
  // the stride of the external thread ids: the buffers InitStreaming made per external thread
  const int max_omp_threads = p_dataset->streaming_num_threads() > 0 ? p_dataset->omp_max_threads() : push_threads;

  PushCSRToDataset(p_dataset, indptr, indptr_type, indices, data, data_type,
                   nrow, static_cast<data_size_t>(start_row), push_threads, max_omp_threads * tid);

  p_dataset->InsertMetadataAt(static_cast<int32_t>(start_row), nrow, labels, weights, init_scores, queries);

  if (!p_dataset->wait_for_manual_finish() && (start_row + nrow == static_cast<int64_t>(p_dataset->num_data()))) {
    p_dataset->FinishLoad();
  }
  API_END();
}

int FLC_DatasetSetWaitForManualFinish(DatasetHandle dataset, int wait) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  p_dataset->set_wait_for_manual_finish(wait);
  API_END();
}

int FLC_DatasetMarkFinished(DatasetHandle dataset) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  p_dataset->FinishLoad();
  API_END();
}

// A Dataset built against a reference takes the reference's bin mappers, one per column: a different column count put
// values on the wrong features (fewer columns) or past them (more columns: a heap overflow in the CSC push, silently
// dropped values for dense and CSR input). The Arrow path checks the same (#539).
static void CheckReferenceColumns(const Dataset* reference, int64_t num_col, const char* what) {
  if (num_col != reference->num_total_features()) {
    Log::Fatal("%s has %lld columns, but its reference Dataset has %d", what, static_cast<long long>(num_col),  // NOLINT
               reference->num_total_features());
  }
}

int FLC_DatasetCreateFromMat(const void* data,
                              int data_type,
                              int32_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              const char* parameters,
                              const DatasetHandle reference,
                              DatasetHandle* out) {
  return FLC_DatasetCreateFromMats(1,
                                    &data,
                                    data_type,
                                    &nrow,
                                    ncol,
                                    &is_row_major,
                                    parameters,
                                    reference,
                                    out);
}

int FLC_DatasetCreateFromMats(int32_t nmat,
                               const void** data,
                               int data_type,
                               int32_t* nrow,
                               int32_t ncol,
                               int* is_row_major,
                               const char* parameters,
                               const DatasetHandle reference,
                               DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
#ifdef USE_CUDA
  const CUDAContextWarmup cuda_warmup(config);
#endif  // USE_CUDA
  const double missing_sentinel = DenseMissingSentinel(config, data_type);
  std::unique_ptr<Dataset> ret;
  int64_t total_nrow64 = 0;
  for (int j = 0; j < nmat; ++j) {
    total_nrow64 += CheckedRowCount(nrow[j], "FLC_DatasetCreateFromMats matrix");
  }
  const int32_t total_nrow = CheckedRowCount(total_nrow64, "FLC_DatasetCreateFromMats total");

  std::vector<std::function<std::vector<double>(int row_idx)>> get_row_fun;
  for (int j = 0; j < nmat; ++j) {
    get_row_fun.push_back(RowFunctionFromDenseMatrix(data[j], nrow[j], ncol, data_type, is_row_major[j]));
  }

  if (reference == nullptr) {
    // sample data first
    auto sample_indices = CreateSampleIndices(total_nrow, config);
    int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(ncol);
    std::vector<std::vector<int>> sample_idx(ncol);

    if (data_type == C_API_DTYPE_INT8) {
      SampleDenseSmallInt<int8_t>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_INT16) {
      SampleDenseSmallInt<int16_t>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_UINT8) {
      SampleDenseSmallInt<uint8_t>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_UINT16) {
      SampleDenseSmallInt<uint16_t>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_FLOAT16) {
      SampleDenseSmallInt<uint16_t, true>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_FLOAT32) {
      SampleDenseFloat<float>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_FLOAT64) {
      SampleDenseFloat<double>(data, sample_indices, nrow, ncol, is_row_major, &sample_values, &sample_idx);
    } else {
      int offset = 0;
      int j = 0;
      for (size_t i = 0; i < sample_indices.size(); ++i) {
        auto idx = sample_indices[i];
        while ((idx - offset) >= nrow[j]) {
          offset += nrow[j];
          ++j;
        }

        auto row = get_row_fun[j](static_cast<int>(idx - offset));
        for (size_t k = 0; k < row.size(); ++k) {
          if (std::fabs(row[k]) > kZeroThreshold || std::isnan(row[k])) {
            sample_values[k].emplace_back(row[k]);
            sample_idx[k].emplace_back(static_cast<int>(i));
          }
        }
      }
    }
    ApplyMissingSentinelToSample(missing_sentinel, &sample_values);
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             ncol,
                                             VectorSize<double>(sample_values).data(),
                                             sample_cnt,
                                             total_nrow,
                                             total_nrow,
                                             /*optimistic_gpu_efb=*/true));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), ncol, "The matrix");
    ret.reset(new Dataset(total_nrow));
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(total_nrow);
    }
  }
  int32_t start_row = 0;
  bool gpu_binned = false;
#ifdef USE_CUDA
  if (nmat >= 1 && total_nrow > 0) {
    // bin the dense matrix (or list of matrices) on the CUDA device when
    // possible; the packed bins are copied back into the host storage, so this
    // is byte-identical to the host push loops below (FALCATA_GPU_CONSTRUCT=0
    // disables, FALCATA_GPU_CONSTRUCT_VERIFY=1 runs both paths and compares)
    Dataset::DenseBinnerDType binner_dtype;
    bool dtype_supported = true;
    if (data_type == C_API_DTYPE_FLOAT32) {
      binner_dtype = Dataset::DenseBinnerDType::kFloat32;
    } else if (data_type == C_API_DTYPE_FLOAT64) {
      binner_dtype = Dataset::DenseBinnerDType::kFloat64;
    } else if (data_type == C_API_DTYPE_INT8) {
      binner_dtype = Dataset::DenseBinnerDType::kInt8;
    } else if (data_type == C_API_DTYPE_INT16) {
      binner_dtype = Dataset::DenseBinnerDType::kInt16;
    } else if (data_type == C_API_DTYPE_UINT8) {
      binner_dtype = Dataset::DenseBinnerDType::kUInt8;
    } else if (data_type == C_API_DTYPE_UINT16) {
      binner_dtype = Dataset::DenseBinnerDType::kUInt16;
    } else if (data_type == C_API_DTYPE_FLOAT16) {
      binner_dtype = Dataset::DenseBinnerDType::kFloat16Bits;
    } else {
      dtype_supported = false;
      binner_dtype = Dataset::DenseBinnerDType::kFloat32;
    }
    if (dtype_supported) {
      // Match GPUBinDenseRows: avoid running ~CUDADenseBinnerCtx (which calls
      // CUDASUCCESS_OR_FATAL) during stack unwinding on a sticky CUDA error.
      Falcata::CUDADenseBinnerCtx* binner = ret->GPUDenseBinnerBegin(
          binner_dtype, ncol, /*host_input_possible=*/true,
          /*input_is_device=*/false, missing_sentinel);
      if (binner != nullptr) {
        data_size_t chunk_start = 0;
        for (int j = 0; j < nmat; ++j) {
          if (nrow[j] > 0) {
            binner->BinChunk(data[j], nrow[j], is_row_major[j] != 0,
                             /*data_is_device=*/false, chunk_start);
            chunk_start += nrow[j];
          }
        }
        binner->Finalize();
        const bool has_collision = binner->HasEFBCollision();
        const bool verify = binner->verify();
        gpu_binned = !verify && !has_collision;
        if (has_collision) {
          ret->MaterializeStagedEFBForHostPush(&binner->collided_groups(), !verify);
        } else if (verify) {
          ret->MaterializeStagedEFBForHostPush(nullptr, false);
        }
        delete binner;
      }
    }
  }
  if (!gpu_binned) {
    ret->MaterializeStagedEFBForHostPush(nullptr, false);
  }
#endif  // USE_CUDA
  for (int j = 0; j < nmat && !gpu_binned; ++j) {
    if (data_type == C_API_DTYPE_FLOAT32) {
      ret->PushDenseFloatRows(reinterpret_cast<const float*>(data[j]), nrow[j], ncol, is_row_major[j], start_row);
    } else if (data_type == C_API_DTYPE_FLOAT64) {
      ret->PushDenseFloatRows(reinterpret_cast<const double*>(data[j]), nrow[j], ncol, is_row_major[j], start_row);
    } else if (data_type == C_API_DTYPE_INT8) {
      ret->PushDenseSmallIntRows(reinterpret_cast<const int8_t*>(data[j]), nrow[j], ncol, is_row_major[j], start_row, missing_sentinel);
    } else if (data_type == C_API_DTYPE_INT16) {
      ret->PushDenseSmallIntRows(reinterpret_cast<const int16_t*>(data[j]), nrow[j], ncol, is_row_major[j], start_row, missing_sentinel);
    } else if (data_type == C_API_DTYPE_UINT8) {
      ret->PushDenseSmallIntRows(reinterpret_cast<const uint8_t*>(data[j]), nrow[j], ncol, is_row_major[j], start_row, missing_sentinel);
    } else if (data_type == C_API_DTYPE_UINT16) {
      ret->PushDenseSmallIntRows(reinterpret_cast<const uint16_t*>(data[j]), nrow[j], ncol, is_row_major[j], start_row, missing_sentinel);
    } else if (data_type == C_API_DTYPE_FLOAT16) {
      ret->PushDenseSmallIntRows<uint16_t, true>(reinterpret_cast<const uint16_t*>(data[j]), nrow[j], ncol, is_row_major[j], start_row, missing_sentinel);
    } else {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < nrow[j]; ++i) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        auto one_row = get_row_fun[j](i);
        ret->PushOneRow(tid, start_row + i, one_row);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    start_row += nrow[j];
  }
  ret->FinishLoad();
  *out = ret.release();
  API_END();
}

#ifdef USE_CUDA
namespace {

// element size of a dense-matrix C API dtype (0 = unsupported)
int64_t DenseMatDTypeSize(int data_type) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      return 4;
    case C_API_DTYPE_FLOAT64:
      return 8;
    case C_API_DTYPE_INT8:
    case C_API_DTYPE_UINT8:
      return 1;
    case C_API_DTYPE_INT16:
    case C_API_DTYPE_UINT16:
    case C_API_DTYPE_FLOAT16:
      return 2;
    default:
      return 0;
  }
}

// pushes rows rows of a host chunk (row major, or column major with a
// leading dimension of rows) through the normal host push loops
void PushHostChunk(Dataset* ret, const void* chunk, int data_type, int32_t rows, int32_t ncol,
                   int is_row_major, data_size_t dst_row, double missing_sentinel) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    ret->PushDenseFloatRows(reinterpret_cast<const float*>(chunk), rows, ncol, is_row_major, dst_row);
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    ret->PushDenseFloatRows(reinterpret_cast<const double*>(chunk), rows, ncol, is_row_major, dst_row);
  } else if (data_type == C_API_DTYPE_INT8) {
    ret->PushDenseSmallIntRows(reinterpret_cast<const int8_t*>(chunk), rows, ncol, is_row_major, dst_row, missing_sentinel);
  } else if (data_type == C_API_DTYPE_INT16) {
    ret->PushDenseSmallIntRows(reinterpret_cast<const int16_t*>(chunk), rows, ncol, is_row_major, dst_row, missing_sentinel);
  } else if (data_type == C_API_DTYPE_UINT8) {
    ret->PushDenseSmallIntRows(reinterpret_cast<const uint8_t*>(chunk), rows, ncol, is_row_major, dst_row, missing_sentinel);
  } else if (data_type == C_API_DTYPE_UINT16) {
    ret->PushDenseSmallIntRows(reinterpret_cast<const uint16_t*>(chunk), rows, ncol, is_row_major, dst_row, missing_sentinel);
  } else if (data_type == C_API_DTYPE_FLOAT16) {
    ret->PushDenseSmallIntRows<uint16_t, true>(reinterpret_cast<const uint16_t*>(chunk), rows, ncol, is_row_major, dst_row, missing_sentinel);
  } else {
    auto get_row_fun = RowFunctionFromDenseMatrix(chunk, rows, ncol, data_type, is_row_major);
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < rows; ++i) {
      OMP_LOOP_EX_BEGIN();
      const int tid = omp_get_thread_num();
      auto one_row = get_row_fun(i);
      ret->PushOneRow(tid, dst_row + i, one_row);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
}

// fallback for device matrices the GPU binner cannot handle: stream row
// chunks to the host and feed them through the normal host push loops.
// base_row offsets the pushed rows so the matrix may be one chunk of a
// larger dataset build. The copies go through two pinned buffers on their
// own stream, so the copy of the next chunk overlaps the push of this one;
// if pinned memory is not available it copies each chunk synchronously.
void PushDeviceMatrixViaHost(Dataset* ret, const void* data, int data_type,
                             int64_t elem_size, int32_t nrow, int32_t ncol,
                             int is_row_major, data_size_t base_row,
                             double missing_sentinel) {
  const int64_t row_bytes = static_cast<int64_t>(ncol) * elem_size;
  const int32_t chunk_rows = static_cast<int32_t>(std::max<int64_t>(
      1, std::min<int64_t>(nrow, (32LL << 20) / std::max<int64_t>(row_bytes, 1))));
  const size_t chunk_bytes = static_cast<size_t>(chunk_rows) * row_bytes;
  const uint8_t* base = static_cast<const uint8_t*>(data);
  // copies rows [start_row, start_row + rows) into dst (on stream, or synchronously when stream is null)
  const auto copy_rows = [&](void* dst, int32_t start_row, int32_t rows, cudaStream_t stream) {
    if (is_row_major) {
      const void* src = base + static_cast<int64_t>(start_row) * row_bytes;
      const size_t bytes = static_cast<size_t>(rows) * row_bytes;
      if (stream != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
      }
    } else {
      const void* src = base + static_cast<int64_t>(start_row) * elem_size;
      const size_t dpitch = static_cast<size_t>(rows) * elem_size;
      const size_t spitch = static_cast<size_t>(nrow) * elem_size;
      if (stream != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaMemcpy2DAsync(dst, dpitch, src, spitch, dpitch, static_cast<size_t>(ncol),
                                               cudaMemcpyDeviceToHost, stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemcpy2D(dst, dpitch, src, spitch, dpitch, static_cast<size_t>(ncol),
                                          cudaMemcpyDeviceToHost));
      }
    }
  };
  void* pinned[2] = {nullptr, nullptr};
  cudaStream_t stream = nullptr;
  cudaEvent_t copied[2] = {nullptr, nullptr};
  bool overlap = nrow > chunk_rows;
  if (overlap) {
    overlap = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
              cudaHostAlloc(&pinned[0], chunk_bytes, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc(&pinned[1], chunk_bytes, cudaHostAllocDefault) == cudaSuccess &&
              cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) == cudaSuccess;
    if (!overlap) {
      cudaGetLastError();  // clear the failed allocation; fall back to synchronous copies
    }
  }
  const auto release = [&]() {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
    }
    for (int b = 0; b < 2; ++b) {
      if (copied[b] != nullptr) {
        cudaEventDestroy(copied[b]);
      }
      if (pinned[b] != nullptr) {
        cudaFreeHost(pinned[b]);
      }
    }
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  };
  try {
    if (overlap) {
      copy_rows(pinned[0], 0, chunk_rows, stream);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(copied[0], stream));
      int buffer = 0;
      for (int32_t start_row = 0; start_row < nrow; start_row += chunk_rows, buffer ^= 1) {
        const int32_t rows = std::min(chunk_rows, nrow - start_row);
        const int32_t next_row = start_row + chunk_rows;
        if (next_row < nrow) {
          // the other buffer's chunk was pushed in the previous iteration
          copy_rows(pinned[buffer ^ 1], next_row, std::min(chunk_rows, nrow - next_row), stream);
          CUDASUCCESS_OR_FATAL(cudaEventRecord(copied[buffer ^ 1], stream));
        }
        CUDASUCCESS_OR_FATAL(cudaEventSynchronize(copied[buffer]));
        PushHostChunk(ret, pinned[buffer], data_type, rows, ncol, is_row_major, base_row + start_row,
                      missing_sentinel);
      }
    } else {
      std::vector<uint8_t> host_chunk(chunk_bytes);
      for (int32_t start_row = 0; start_row < nrow; start_row += chunk_rows) {
        const int32_t rows = std::min(chunk_rows, nrow - start_row);
        copy_rows(host_chunk.data(), start_row, rows, nullptr);
        PushHostChunk(ret, host_chunk.data(), data_type, rows, ncol, is_row_major, base_row + start_row,
                      missing_sentinel);
      }
    }
  } catch (...) {
    release();
    throw;
  }
  release();
}

}  // anonymous namespace
#endif  // USE_CUDA

int FLC_DatasetCreateFromMatDevice(const void* data,
                                    int data_type,
                                    int32_t nrow,
                                    int32_t ncol,
                                    int is_row_major,
                                    const char* parameters,
                                    const DatasetHandle reference,
                                    DatasetHandle* out) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)parameters;
  (void)reference;
  (void)out;
  Log::Fatal("FLC_DatasetCreateFromMatDevice requires a CUDA build of Falcata");
#else
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  if (config.device_type != std::string("cuda")) {
    Log::Fatal("FLC_DatasetCreateFromMatDevice requires device_type=cuda");
  }
  const double missing_sentinel = DenseMissingSentinel(config, data_type);
  const int64_t elem_size = DenseMatDTypeSize(data_type);
  if (elem_size == 0) {
    Log::Fatal("Unsupported data type %d for FLC_DatasetCreateFromMatDevice", data_type);
  }
  if (nrow <= 0 || ncol <= 0) {
    Log::Fatal("FLC_DatasetCreateFromMatDevice needs a non-empty matrix");
  }
  // the array interface producer may have pending work on another stream;
  // a one-off device-wide sync is cheap at dataset construction scale
  CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
  std::unique_ptr<Dataset> ret;
  if (reference == nullptr) {
    // sample on device, copy only the sampled rows to the host, and feed
    // them through the regular samplers with identity indices: this yields
    // exactly the sample the host path draws from an equal host matrix
    auto sample_indices = CreateSampleIndices(nrow, config);
    const int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<uint8_t> sample_block(
        static_cast<size_t>(sample_cnt) * ncol * elem_size);
    CUDAGatherSampleRowsToHost(data, elem_size, is_row_major != 0, nrow, ncol,
                               sample_indices.data(), sample_cnt,
                               sample_block.data());
    std::vector<std::vector<double>> sample_values(ncol);
    std::vector<std::vector<int>> sample_idx(ncol);
    const void* block = sample_block.data();
    int32_t block_nrow = sample_cnt;
    int block_row_major = 1;
    std::vector<int32_t> identity(sample_cnt);
    for (int i = 0; i < sample_cnt; ++i) {
      identity[i] = i;
    }
    if (data_type == C_API_DTYPE_INT8) {
      SampleDenseSmallInt<int8_t>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_INT16) {
      SampleDenseSmallInt<int16_t>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_UINT8) {
      SampleDenseSmallInt<uint8_t>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_UINT16) {
      SampleDenseSmallInt<uint16_t>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_FLOAT16) {
      SampleDenseSmallInt<uint16_t, true>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else if (data_type == C_API_DTYPE_FLOAT32) {
      SampleDenseFloat<float>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    } else {
      SampleDenseFloat<double>(&block, identity, &block_nrow, ncol, &block_row_major, &sample_values, &sample_idx);
    }
    ApplyMissingSentinelToSample(missing_sentinel, &sample_values);
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             ncol,
                                             VectorSize<double>(sample_values).data(),
                                             sample_cnt,
                                             nrow,
                                             nrow,
                                             /*optimistic_gpu_efb=*/true));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), ncol, "The matrix");
    ret.reset(new Dataset(nrow));
    ret->CreateValid(reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }
  Dataset::DenseBinnerDType binner_dtype;
  if (data_type == C_API_DTYPE_FLOAT32) {
    binner_dtype = Dataset::DenseBinnerDType::kFloat32;
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    binner_dtype = Dataset::DenseBinnerDType::kFloat64;
  } else if (data_type == C_API_DTYPE_INT8) {
    binner_dtype = Dataset::DenseBinnerDType::kInt8;
  } else if (data_type == C_API_DTYPE_INT16) {
    binner_dtype = Dataset::DenseBinnerDType::kInt16;
  } else if (data_type == C_API_DTYPE_UINT8) {
    binner_dtype = Dataset::DenseBinnerDType::kUInt8;
  } else if (data_type == C_API_DTYPE_UINT16) {
    binner_dtype = Dataset::DenseBinnerDType::kUInt16;
  } else {
    binner_dtype = Dataset::DenseBinnerDType::kFloat16Bits;
  }
  if (!ret->GPUBinDenseRows(data, binner_dtype, nrow, ncol, is_row_major != 0,
                            /*data_is_device=*/true, missing_sentinel)) {
    PushDeviceMatrixViaHost(ret.get(), data, data_type, elem_size, nrow, ncol,
                            is_row_major, /*base_row=*/0, missing_sentinel);
  }
  ret->FinishLoad();
  *out = ret.release();
#endif  // USE_CUDA
  API_END();
}

#ifdef USE_CUDA
namespace {

Dataset::DenseBinnerDType DenseBinnerDTypeFromCApi(int data_type) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      return Dataset::DenseBinnerDType::kFloat32;
    case C_API_DTYPE_FLOAT64:
      return Dataset::DenseBinnerDType::kFloat64;
    case C_API_DTYPE_INT8:
      return Dataset::DenseBinnerDType::kInt8;
    case C_API_DTYPE_INT16:
      return Dataset::DenseBinnerDType::kInt16;
    case C_API_DTYPE_UINT8:
      return Dataset::DenseBinnerDType::kUInt8;
    case C_API_DTYPE_UINT16:
      return Dataset::DenseBinnerDType::kUInt16;
    default:
      return Dataset::DenseBinnerDType::kFloat16Bits;
  }
}

// One column of the bin-construction sample, expanded exactly as the dense
// samplers (SampleDenseSmallInt / SampleDenseFloat followed by
// ApplyMissingSentinelToSample) expand it: the kept values in sample order as
// double, NaN kept, (near) zeros skipped, a declared sentinel turned into NaN.
template <typename T, bool IS_FLOAT16, bool IS_FLOAT>
inline bool SampleCellKept(T value) {
  if (IS_FLOAT) {
    const double v = static_cast<double>(value);
    return std::fabs(v) > kZeroThreshold || std::isnan(v);
  } else if (IS_FLOAT16) {
    return (static_cast<uint16_t>(value) & 0x7FFF) != 0;  // not +-0
  } else {
    return value != 0;
  }
}

template <typename T, bool IS_FLOAT16, bool IS_FLOAT>
inline double SampleCellValue(T value) {
  if (IS_FLOAT16) {
    return static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(value)));
  }
  return static_cast<double>(value);
}

template <typename T, bool IS_FLOAT16, bool IS_FLOAT>
void ExpandSampleColumn(const T* col, int n, double sentinel,
                        std::vector<double>* values, std::vector<int>* indices) {
  values->clear();
  indices->clear();
  for (int i = 0; i < n; ++i) {
    if (SampleCellKept<T, IS_FLOAT16, IS_FLOAT>(col[i])) {
      values->push_back(SampleCellValue<T, IS_FLOAT16, IS_FLOAT>(col[i]));
      indices->push_back(i);
    }
  }
  if (!std::isnan(sentinel)) {
    for (auto& value : *values) {
      if (value == sentinel) {
        value = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
}

template <typename T, bool IS_FLOAT16, bool IS_FLOAT>
void SampleColumnIndices(const T* col, int n, std::vector<int>* indices) {
  indices->clear();
  for (int i = 0; i < n; ++i) {
    if (SampleCellKept<T, IS_FLOAT16, IS_FLOAT>(col[i])) {
      indices->push_back(i);
    }
  }
}

// The streaming builder's sample as it is gathered: the raw sampled cells,
// column-major (sample_cnt values per column, in the input's element type).
// Columns are expanded on demand, so the bin mappers are built with threads x
// one expanded column on the host instead of 12 more bytes per sampled cell
// for all columns at once.
class SampleBlockSource : public Falcata::SampleColumnSource {
 public:
  SampleBlockSource(const uint8_t* block, int data_type, int64_t elem_size,
                    int sample_cnt, int ncol, double sentinel)
      : block_(block), data_type_(data_type), elem_size_(elem_size),
        sample_cnt_(sample_cnt), ncol_(ncol), sentinel_(sentinel) {}

  int num_col() const override { return ncol_; }

  void GetColumn(int col, std::vector<double>* values,
                 std::vector<int>* indices) const override {
    const void* c = Column(col);
    switch (data_type_) {
      case C_API_DTYPE_INT8:
        ExpandSampleColumn<int8_t, false, false>(static_cast<const int8_t*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      case C_API_DTYPE_INT16:
        ExpandSampleColumn<int16_t, false, false>(static_cast<const int16_t*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      case C_API_DTYPE_UINT8:
        ExpandSampleColumn<uint8_t, false, false>(static_cast<const uint8_t*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      case C_API_DTYPE_UINT16:
        ExpandSampleColumn<uint16_t, false, false>(static_cast<const uint16_t*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      case C_API_DTYPE_FLOAT16:
        ExpandSampleColumn<uint16_t, true, false>(static_cast<const uint16_t*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      case C_API_DTYPE_FLOAT32:
        ExpandSampleColumn<float, false, true>(static_cast<const float*>(c), sample_cnt_, sentinel_, values, indices);
        break;
      default:
        ExpandSampleColumn<double, false, true>(static_cast<const double*>(c), sample_cnt_, sentinel_, values, indices);
        break;
    }
  }

  void GetColumnIndices(int col, std::vector<int>* indices) const override {
    const void* c = Column(col);
    switch (data_type_) {
      case C_API_DTYPE_INT8:
        SampleColumnIndices<int8_t, false, false>(static_cast<const int8_t*>(c), sample_cnt_, indices);
        break;
      case C_API_DTYPE_INT16:
        SampleColumnIndices<int16_t, false, false>(static_cast<const int16_t*>(c), sample_cnt_, indices);
        break;
      case C_API_DTYPE_UINT8:
        SampleColumnIndices<uint8_t, false, false>(static_cast<const uint8_t*>(c), sample_cnt_, indices);
        break;
      case C_API_DTYPE_UINT16:
        SampleColumnIndices<uint16_t, false, false>(static_cast<const uint16_t*>(c), sample_cnt_, indices);
        break;
      case C_API_DTYPE_FLOAT16:
        SampleColumnIndices<uint16_t, true, false>(static_cast<const uint16_t*>(c), sample_cnt_, indices);
        break;
      case C_API_DTYPE_FLOAT32:
        SampleColumnIndices<float, false, true>(static_cast<const float*>(c), sample_cnt_, indices);
        break;
      default:
        SampleColumnIndices<double, false, true>(static_cast<const double*>(c), sample_cnt_, indices);
        break;
    }
  }

 private:
  const void* Column(int col) const {
    return block_ + static_cast<size_t>(col) * sample_cnt_ * elem_size_;
  }
  const uint8_t* block_;
  const int data_type_;
  const int64_t elem_size_;
  const int sample_cnt_;
  const int ncol_;
  const double sentinel_;
};

// Copies the given chunk-local rows of a host chunk into the column-major
// sample block at sample positions [pos, pos + rows.size()).
template <typename E>
void GatherHostRowsColMajor(const unsigned char* src, int32_t nrow, int32_t ncol,
                            bool is_row_major, const std::vector<int32_t>& rows,
                            size_t pos, size_t sample_cnt, E* dst) {
  // the caller's buffer need not be aligned to E: read it bytewise (memcpy)
  const int64_t num_rows = static_cast<int64_t>(rows.size());
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int32_t c = 0; c < ncol; ++c) {
    E* out = dst + static_cast<size_t>(c) * sample_cnt + pos;
    if (is_row_major) {
      for (int64_t i = 0; i < num_rows; ++i) {
        std::memcpy(out + i, src + (static_cast<size_t>(rows[i]) * ncol + c) * sizeof(E), sizeof(E));
      }
    } else {
      const unsigned char* in = src + static_cast<size_t>(c) * nrow * sizeof(E);
      for (int64_t i = 0; i < num_rows; ++i) {
        std::memcpy(out + i, in + static_cast<size_t>(rows[i]) * sizeof(E), sizeof(E));
      }
    }
  }
}

// Scatters a row-major block of `num_rows` gathered rows into the
// column-major sample block at sample positions [pos, pos + num_rows).
template <typename E>
void ScatterRowsColMajor(const E* rows_block, int64_t num_rows, int32_t ncol,
                         size_t pos, size_t sample_cnt, E* dst) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int32_t c = 0; c < ncol; ++c) {
    E* out = dst + static_cast<size_t>(c) * sample_cnt + pos;
    for (int64_t i = 0; i < num_rows; ++i) {
      out[i] = rows_block[static_cast<size_t>(i) * ncol + c];
    }
  }
}

// State of one chunked (streaming) dataset build behind the
// FLC_DatasetDeviceBuilder* C API: rows arrive as dense matrix chunks (device
// or host resident), the bin-boundary sample is accumulated across every
// chunk first, and each pushed chunk is then binned at its dataset row offset
// with the input buffer reusable as soon as the call returns. Peak device
// memory is one caller chunk plus the binner's staging ring, never the whole
// raw matrix.
class DeviceDatasetBuilder {
 public:
  DeviceDatasetBuilder(int32_t total_nrow, int32_t ncol, int data_type,
                       const char* parameters, const Dataset* reference)
      : total_nrow_(total_nrow), ncol_(ncol), data_type_(data_type),
        reference_(reference) {
    auto param = Config::Str2Map(parameters);
    config_.Set(param);
    OMP_SET_NUM_THREADS(config_.num_threads);
    if (config_.device_type != std::string("cuda")) {
      Log::Fatal("FLC_DatasetDeviceBuilderCreate requires device_type=cuda");
    }
    missing_sentinel_ = DenseMissingSentinel(config_, data_type);
    elem_size_ = DenseMatDTypeSize(data_type);
    if (elem_size_ == 0) {
      Log::Fatal("Unsupported data type %d for FLC_DatasetDeviceBuilderCreate",
                 data_type);
    }
    if (total_nrow <= 0 || ncol <= 0) {
      Log::Fatal("FLC_DatasetDeviceBuilderCreate needs a non-empty dataset "
                 "shape");
    }
    if (reference_ == nullptr) {
      sample_indices_ = CreateSampleIndices(total_nrow_, config_);
      sample_block_.resize(sample_indices_.size() *
                           static_cast<size_t>(ncol_) * elem_size_);
    }
  }

  void SampleChunk(const void* data, int32_t nrow, bool is_row_major,
                   bool is_device) {
    OMP_SET_NUM_THREADS(config_.num_threads);
    if (reference_ != nullptr) {
      Log::Fatal("the sampling phase is not used when a reference dataset "
                 "is given; push chunks directly");
    }
    if (dataset_ != nullptr) {
      Log::Fatal("FLC_DatasetDeviceBuilderSampleChunk cannot be called after "
                 "the first FLC_DatasetDeviceBuilderPushChunk");
    }
    if (nrow <= 0) {
      Log::Fatal("chunks must have at least one row");
    }
    if (static_cast<int64_t>(sample_cursor_) + nrow > total_nrow_) {
      Log::Fatal("sampled chunks hold more than the declared %d total rows",
                 total_nrow_);
    }
    // global sample row ids falling into this chunk, made chunk-local
    // (sample_indices_ is ascending, chunks arrive in ascending row order)
    const size_t block_pos = sample_pos_;
    std::vector<int32_t> local_rows;
    while (sample_pos_ < sample_indices_.size() &&
           sample_indices_[sample_pos_] < sample_cursor_ + nrow) {
      local_rows.push_back(sample_indices_[sample_pos_] - sample_cursor_);
      ++sample_pos_;
    }
    if (!local_rows.empty()) {
      if (is_device) {
        // the producer of the chunk may still have work in flight
        CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
        // gather row-major in bounded row batches (at most about 64 MB of
        // staging), then scatter into the column-major block
        const size_t row_bytes = static_cast<size_t>(ncol_) * elem_size_;
        const size_t batch_rows = std::max<size_t>(
            1, (static_cast<size_t>(64) << 20) / row_bytes);
        std::vector<uint8_t> staging;
        for (size_t start = 0; start < local_rows.size(); start += batch_rows) {
          const size_t cnt = std::min(batch_rows, local_rows.size() - start);
          staging.resize(cnt * row_bytes);
          CUDAGatherSampleRowsToHost(data, elem_size_, is_row_major, nrow,
                                     ncol_, local_rows.data() + start,
                                     static_cast<int>(cnt), staging.data());
          ScatterRows(staging.data(), static_cast<int64_t>(cnt),
                      block_pos + start);
        }
      } else {
        GatherHostRows(data, nrow, is_row_major, local_rows, block_pos);
      }
    }
    sample_cursor_ += nrow;
  }

  void PushChunk(const void* data, int32_t nrow, bool is_row_major,
                 bool is_device) {
    OMP_SET_NUM_THREADS(config_.num_threads);
    if (nrow <= 0) {
      Log::Fatal("chunks must have at least one row");
    }
    if (static_cast<int64_t>(push_cursor_) + nrow > total_nrow_) {
      Log::Fatal("pushed chunks hold more than the declared %d total rows",
                 total_nrow_);
    }
    if (dataset_ == nullptr) {
      InitDataset(is_device);
    }
    if (is_device) {
      // the producer of the chunk may still have work in flight
      CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
    }
    if (binner_ != nullptr) {
      binner_->BinChunk(data, nrow, is_row_major, is_device, push_cursor_);
    }
    if (binner_ == nullptr || binner_->verify()) {
      HostPush(data, nrow, is_row_major, is_device, push_cursor_);
    }
    push_cursor_ += nrow;
  }

  Dataset* Finish() {
    OMP_SET_NUM_THREADS(config_.num_threads);
    if (push_cursor_ != total_nrow_) {
      Log::Fatal("FLC_DatasetDeviceBuilderFinish: only %d of the declared %d "
                 "rows were pushed", push_cursor_, total_nrow_);
    }
    if (binner_ != nullptr) {
      binner_->Finalize();
    }
    dataset_->FinishLoad();
    return dataset_.release();
  }

 private:
  void InitDataset(bool first_chunk_is_device) {
    if (reference_ == nullptr) {
      if (sample_cursor_ != total_nrow_) {
        Log::Fatal("the sampling phase covered %d of the declared %d rows; "
                   "pass every chunk to FLC_DatasetDeviceBuilderSampleChunk "
                   "before the first push", sample_cursor_, total_nrow_);
      }
      // the sample is expanded one column at a time from the raw sampled
      // cells (SampleBlockSource): the same values, row ids and order per
      // column as the standard samplers yield over the gathered block (and
      // the host FromMats path over the equal concatenated matrix), so the
      // same bin mappers and bundles; host peak is the block plus threads x
      // one expanded column instead of the block expanded for all columns
      const int sample_cnt = static_cast<int>(sample_indices_.size());
      const SampleBlockSource source(sample_block_.data(), data_type_,
                                     elem_size_, sample_cnt, ncol_,
                                     missing_sentinel_);
      DatasetLoader loader(config_, nullptr, 1, nullptr);
      dataset_.reset(loader.ConstructFromSampleSource(
          source, static_cast<size_t>(sample_cnt), total_nrow_, total_nrow_));
      std::vector<uint8_t>().swap(sample_block_);
    } else {
      CheckReferenceColumns(reference_, ncol_, "The matrix");
      dataset_.reset(new Dataset(total_nrow_));
      dataset_->CreateValid(reference_);
      if (dataset_->has_raw()) {
        dataset_->ResizeRaw(total_nrow_);
      }
    }
    binner_.reset(dataset_->GPUDenseBinnerBegin(
        DenseBinnerDTypeFromCApi(data_type_), ncol_,
        /*host_input_possible=*/true,
        /*input_is_device=*/first_chunk_is_device, missing_sentinel_));
  }

  // bitwise copies of the given chunk-local rows of a host chunk into the
  // column-major sample block, starting at sample position `pos`
  void GatherHostRows(const void* src, int32_t nrow, bool is_row_major,
                      const std::vector<int32_t>& rows, size_t pos) {
    const size_t cnt = sample_indices_.size();
    switch (elem_size_) {
      case 1:
        GatherHostRowsColMajor<uint8_t>(static_cast<const unsigned char*>(src), nrow, ncol_, is_row_major, rows, pos, cnt,
                               reinterpret_cast<uint8_t*>(sample_block_.data()));
        break;
      case 2:
        GatherHostRowsColMajor<uint16_t>(static_cast<const unsigned char*>(src), nrow, ncol_, is_row_major, rows, pos, cnt,
                               reinterpret_cast<uint16_t*>(sample_block_.data()));
        break;
      case 4:
        GatherHostRowsColMajor<uint32_t>(static_cast<const unsigned char*>(src), nrow, ncol_, is_row_major, rows, pos, cnt,
                               reinterpret_cast<uint32_t*>(sample_block_.data()));
        break;
      default:
        GatherHostRowsColMajor<uint64_t>(static_cast<const unsigned char*>(src), nrow, ncol_, is_row_major, rows, pos, cnt,
                               reinterpret_cast<uint64_t*>(sample_block_.data()));
        break;
    }
  }

  // a row-major block of gathered rows into the column-major sample block
  void ScatterRows(const uint8_t* rows_block, int64_t num_rows, size_t pos) {
    const size_t cnt = sample_indices_.size();
    switch (elem_size_) {
      case 1:
        ScatterRowsColMajor(rows_block, num_rows, ncol_, pos, cnt, sample_block_.data());
        break;
      case 2:
        ScatterRowsColMajor(reinterpret_cast<const uint16_t*>(rows_block), num_rows, ncol_, pos, cnt,
                            reinterpret_cast<uint16_t*>(sample_block_.data()));
        break;
      case 4:
        ScatterRowsColMajor(reinterpret_cast<const uint32_t*>(rows_block), num_rows, ncol_, pos, cnt,
                            reinterpret_cast<uint32_t*>(sample_block_.data()));
        break;
      default:
        ScatterRowsColMajor(reinterpret_cast<const uint64_t*>(rows_block), num_rows, ncol_, pos, cnt,
                            reinterpret_cast<uint64_t*>(sample_block_.data()));
        break;
    }
  }

  // host push loops for chunks the GPU binner does not handle (and the
  // reference run of FALCATA_GPU_CONSTRUCT_VERIFY=1)
  void HostPush(const void* data, int32_t nrow, bool is_row_major,
                bool is_device, data_size_t base_row) {
    if (is_device) {
      PushDeviceMatrixViaHost(dataset_.get(), data, data_type_, elem_size_,
                              nrow, ncol_, is_row_major ? 1 : 0, base_row,
                              missing_sentinel_);
      return;
    }
    const int layout = is_row_major ? 1 : 0;
    if (data_type_ == C_API_DTYPE_FLOAT32) {
      dataset_->PushDenseFloatRows(reinterpret_cast<const float*>(data), nrow, ncol_, layout, base_row);
    } else if (data_type_ == C_API_DTYPE_FLOAT64) {
      dataset_->PushDenseFloatRows(reinterpret_cast<const double*>(data), nrow, ncol_, layout, base_row);
    } else if (data_type_ == C_API_DTYPE_INT8) {
      dataset_->PushDenseSmallIntRows(reinterpret_cast<const int8_t*>(data), nrow, ncol_, layout, base_row, missing_sentinel_);
    } else if (data_type_ == C_API_DTYPE_INT16) {
      dataset_->PushDenseSmallIntRows(reinterpret_cast<const int16_t*>(data), nrow, ncol_, layout, base_row, missing_sentinel_);
    } else if (data_type_ == C_API_DTYPE_UINT8) {
      dataset_->PushDenseSmallIntRows(reinterpret_cast<const uint8_t*>(data), nrow, ncol_, layout, base_row, missing_sentinel_);
    } else if (data_type_ == C_API_DTYPE_UINT16) {
      dataset_->PushDenseSmallIntRows(reinterpret_cast<const uint16_t*>(data), nrow, ncol_, layout, base_row, missing_sentinel_);
    } else if (data_type_ == C_API_DTYPE_FLOAT16) {
      dataset_->PushDenseSmallIntRows<uint16_t, true>(reinterpret_cast<const uint16_t*>(data), nrow, ncol_, layout, base_row, missing_sentinel_);
    } else {
      auto get_row_fun =
          RowFunctionFromDenseMatrix(data, nrow, ncol_, data_type_, layout);
      Dataset* ret = dataset_.get();
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        auto one_row = get_row_fun(i);
        ret->PushOneRow(tid, base_row + i, one_row);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  const int32_t total_nrow_;
  const int32_t ncol_;
  const int data_type_;
  const Dataset* reference_;
  Config config_;
  double missing_sentinel_ = std::numeric_limits<double>::quiet_NaN();
  int64_t elem_size_ = 0;
  std::vector<int32_t> sample_indices_;
  std::vector<uint8_t> sample_block_;  // column-major gathered sample cells
  size_t sample_pos_ = 0;              // next unplaced sample index
  int32_t sample_cursor_ = 0;          // rows covered by SampleChunk calls
  int32_t push_cursor_ = 0;            // rows covered by PushChunk calls
  std::unique_ptr<Dataset> dataset_;
  std::unique_ptr<Falcata::CUDADenseBinnerCtx> binner_;
};

}  // anonymous namespace
#endif  // USE_CUDA

int FLC_DatasetDeviceBuilderCreate(int32_t total_nrow,
                                    int32_t ncol,
                                    int data_type,
                                    const char* parameters,
                                    const DatasetHandle reference,
                                    DatasetBuilderHandle* out) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)total_nrow;
  (void)ncol;
  (void)data_type;
  (void)parameters;
  (void)reference;
  (void)out;
  Log::Fatal("FLC_DatasetDeviceBuilderCreate requires a CUDA build of "
             "Falcata");
#else
  *out = new DeviceDatasetBuilder(
      total_nrow, ncol, data_type, parameters,
      reinterpret_cast<const Dataset*>(reference));
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetDeviceBuilderSampleChunk(DatasetBuilderHandle handle,
                                         const void* data,
                                         int32_t nrow,
                                         int is_row_major,
                                         int is_device_ptr) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)nrow;
  (void)is_row_major;
  (void)is_device_ptr;
  Log::Fatal("FLC_DatasetDeviceBuilderSampleChunk requires a CUDA build of "
             "Falcata");
#else
  reinterpret_cast<DeviceDatasetBuilder*>(handle)->SampleChunk(
      data, nrow, is_row_major != 0, is_device_ptr != 0);
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetDeviceBuilderPushChunk(DatasetBuilderHandle handle,
                                       const void* data,
                                       int32_t nrow,
                                       int is_row_major,
                                       int is_device_ptr) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)data;
  (void)nrow;
  (void)is_row_major;
  (void)is_device_ptr;
  Log::Fatal("FLC_DatasetDeviceBuilderPushChunk requires a CUDA build of "
             "Falcata");
#else
  reinterpret_cast<DeviceDatasetBuilder*>(handle)->PushChunk(
      data, nrow, is_row_major != 0, is_device_ptr != 0);
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetDeviceBuilderFinish(DatasetBuilderHandle handle,
                                    DatasetHandle* out) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  (void)out;
  Log::Fatal("FLC_DatasetDeviceBuilderFinish requires a CUDA build of "
             "Falcata");
#else
  auto* builder = reinterpret_cast<DeviceDatasetBuilder*>(handle);
  *out = builder->Finish();
  delete builder;
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetDeviceBuilderFree(DatasetBuilderHandle handle) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)handle;
  Log::Fatal("FLC_DatasetDeviceBuilderFree requires a CUDA build of Falcata");
#else
  delete reinterpret_cast<DeviceDatasetBuilder*>(handle);
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetCreateFromMatsDevice(int32_t nmat,
                                     const void** data,
                                     int data_type,
                                     const int32_t* nrow,
                                     int32_t ncol,
                                     const int* is_row_major,
                                     const char* parameters,
                                     const DatasetHandle reference,
                                     DatasetHandle* out) {
  API_BEGIN();
#ifndef USE_CUDA
  (void)nmat;
  (void)data;
  (void)data_type;
  (void)nrow;
  (void)ncol;
  (void)is_row_major;
  (void)parameters;
  (void)reference;
  (void)out;
  Log::Fatal("FLC_DatasetCreateFromMatsDevice requires a CUDA build of "
             "Falcata");
#else
  if (nmat <= 0) {
    Log::Fatal("FLC_DatasetCreateFromMatsDevice needs at least one matrix");
  }
  int64_t total_nrow = 0;
  for (int32_t j = 0; j < nmat; ++j) {
    total_nrow += nrow[j];
  }
  if (total_nrow >= INT32_MAX) {
    Log::Fatal("The total number of rows should be smaller than INT32_MAX");
  }
  std::unique_ptr<DeviceDatasetBuilder> builder(new DeviceDatasetBuilder(
      static_cast<int32_t>(total_nrow), ncol, data_type, parameters,
      reinterpret_cast<const Dataset*>(reference)));
  if (reference == nullptr) {
    for (int32_t j = 0; j < nmat; ++j) {
      builder->SampleChunk(data[j], nrow[j], is_row_major[j] != 0, true);
    }
  }
  for (int32_t j = 0; j < nmat; ++j) {
    builder->PushChunk(data[j], nrow[j], is_row_major[j] != 0, true);
  }
  *out = builder->Finish();
#endif  // USE_CUDA
  API_END();
}

int FLC_DatasetCreateFromCSR(const void* indptr,
                              int indptr_type,
                              const int32_t* indices,
                              const void* data,
                              int data_type,
                              int64_t nindptr,
                              int64_t /*nelem*/,
                              int64_t num_col,
                              const char* parameters,
                              const DatasetHandle reference,
                              DatasetHandle* out) {
  API_BEGIN();
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  CheckNoMissingSentinel(config, "CSR");
  std::unique_ptr<Dataset> ret;
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "FLC_DatasetCreateFromCSR");
  if (reference == nullptr) {
    // sample data first
    auto sample_indices = CreateSampleIndices(nrow, config);
    int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(num_col);
    std::vector<std::vector<int>> sample_idx(num_col);
    SampleCSR(indptr, indptr_type, indices, data, data_type, num_col,
              sample_indices, &sample_values, &sample_idx);
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             static_cast<int>(num_col),
                                             VectorSize<double>(sample_values).data(),
                                             sample_cnt,
                                             nrow,
                                             nrow));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), num_col, "The CSR matrix");
    ret.reset(new Dataset(nrow));
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }
  PushCSRToDataset(ret.get(), indptr, indptr_type, indices, data, data_type,
                   nrow, 0, OMP_NUM_THREADS());
  ret->FinishLoad();
  *out = ret.release();
  API_END();
}

int FLC_DatasetCreateFromCSRFunc(void* get_row_funptr,
                                  int num_rows,
                                  int64_t num_col,
                                  const char* parameters,
                                  const DatasetHandle reference,
                                  DatasetHandle* out) {
  API_BEGIN();
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  auto get_row_fun = *static_cast<std::function<void(int idx, std::vector<std::pair<int, double>>&)>*>(get_row_funptr);
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  CheckNoMissingSentinel(config, "CSR");
  std::unique_ptr<Dataset> ret;
  int32_t nrow = num_rows;
  if (reference == nullptr) {
    // sample data first
    auto sample_indices = CreateSampleIndices(nrow, config);
    int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(num_col);
    std::vector<std::vector<int>> sample_idx(num_col);
    // local buffer to re-use memory
    std::vector<std::pair<int, double>> buffer;
    for (size_t i = 0; i < sample_indices.size(); ++i) {
      auto idx = sample_indices[i];
      get_row_fun(static_cast<int>(idx), buffer);
      for (std::pair<int, double>& inner_data : buffer) {
        if (inner_data.first < 0 || inner_data.first >= num_col) {
          Log::Fatal("CSR column index %d is outside [0, %d)", inner_data.first, static_cast<int>(num_col));
        }
        if (std::fabs(inner_data.second) > kZeroThreshold || std::isnan(inner_data.second)) {
          sample_values[inner_data.first].emplace_back(inner_data.second);
          sample_idx[inner_data.first].emplace_back(static_cast<int>(i));
        }
      }
    }
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             static_cast<int>(num_col),
                                             VectorSize<double>(sample_values).data(),
                                             sample_cnt,
                                             nrow,
                                             nrow));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), num_col, "The CSR row function");
    ret.reset(new Dataset(nrow));
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }

  OMP_INIT_EX();
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    std::vector<std::pair<int, double>> thread_buffer;
    Dataset::RowPushScratch scratch;
    const int tid = omp_get_thread_num();
    #pragma omp for schedule(static)
    for (int i = 0; i < num_rows; ++i) {
      OMP_LOOP_EX_BEGIN();
      get_row_fun(i, thread_buffer);
      ret->PushOneRow(tid, i, thread_buffer, &scratch);
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  ret->FinishLoad();
  *out = ret.release();
  API_END();
}

int FLC_DatasetCreateFromCSC(const void* col_ptr,
                              int col_ptr_type,
                              const int32_t* indices,
                              const void* data,
                              int data_type,
                              int64_t ncol_ptr,
                              int64_t nelem,
                              int64_t num_row,
                              const char* parameters,
                              const DatasetHandle reference,
                              DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  CheckNoMissingSentinel(config, "CSC");
  std::unique_ptr<Dataset> ret;
  int32_t nrow = CheckedRowCount(num_row, "FLC_DatasetCreateFromCSC");
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_DatasetCreateFromCSC");
  if (ncol_ptr > 1) {
    Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  }
  if (reference == nullptr) {
    // sample data first
    auto sample_indices = CreateSampleIndices(nrow, config);
    int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(ncol_ptr - 1);
    std::vector<std::vector<int>> sample_idx(ncol_ptr - 1);
    SampleCSC(col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nrow,
              sample_indices, &sample_values, &sample_idx);
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             static_cast<int>(sample_values.size()),
                                             VectorSize<double>(sample_values).data(),
                                             sample_cnt,
                                             nrow,
                                             nrow));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), ncol_ptr - 1, "The CSC matrix");
    ret.reset(new Dataset(nrow));
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }
  PushCSCToDataset(ret.get(), col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nrow);
  ret->FinishLoad();
  *out = ret.release();
  API_END();
}

#ifndef LGB_R_BUILD
void DatasetCreateFromArrowChunkedArray(ArrowChunkedArray& chunked_array,
                                        const char* parameters,
                                        const DatasetHandle reference,
                                        DatasetHandle* out) {
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  CheckNoMissingSentinel(config, "Arrow");

  std::unique_ptr<Dataset> ret;
  auto chunked_array_view = chunked_array.view();
  const int32_t num_rows = CheckedRowCount(chunked_array.get_length(), "FLC_DatasetCreateFromArrow");

  // Initialize the dataset
  if (reference == nullptr) {
    // If there is no reference dataset, we first sample indices
    auto sample_indices = CreateSampleIndices(num_rows, config);
    auto sample_count = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(chunked_array.get_num_fields());
    std::vector<std::vector<int>> sample_idx(chunked_array.get_num_fields());

    // Then, we obtain sample values by parallelizing across columns
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int64_t j = 0; j < chunked_array.get_num_fields(); ++j) {
      OMP_LOOP_EX_BEGIN();

      // Values need to be copied from the record batches.
      sample_values[j].reserve(sample_indices.size());
      sample_idx[j].reserve(sample_indices.size());

      // Walk Arrow chunks directly to avoid per-sample iterator/chunk-lookup overhead.
      chunked_array_view.field(j).visit<double>([&](auto&& visitor) {
        using VisitorT = typename std::decay<decltype(visitor)>::type;
        using ArrowT = typename VisitorT::arrow_type;
        const auto& chunks = visitor.chunks();
        const auto& offsets = visitor.chunk_offsets();
        const size_t n_samples = sample_indices.size();
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        size_t s_pos = 0;
        for (size_t c = 0; c < chunks.size() && s_pos < n_samples; ++c) {
          const int64_t c_start = offsets[c];
          const int64_t c_end = offsets[c + 1];
          if (sample_indices[s_pos] >= c_end) {
            continue;
          }
          const struct ArrowArray* arr = chunks[c];
          const uint8_t* validity = static_cast<const uint8_t*>(arr->buffers[0]);
          // Per the Arrow C Data Interface spec, null_count == 0 guarantees no nulls
          // (unknown null counts are encoded as -1, which conservatively checks validity).
          const bool has_nulls = (validity != nullptr && arr->null_count != 0);
          const int64_t bit_off = arr->offset;
          if constexpr (std::is_same_v<ArrowT, bool>) {
            const uint8_t* bits = static_cast<const uint8_t*>(arr->buffers[1]);
            while (s_pos < n_samples && sample_indices[s_pos] < c_end) {
              const int64_t local = sample_indices[s_pos] - c_start;
              const double v = (!has_nulls || ArrowBitGet(validity, bit_off + local))
                                   ? static_cast<double>(ArrowBitGet(bits, bit_off + local))
                                   : kNaN;
              if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
                sample_values[j].emplace_back(v);
                sample_idx[j].emplace_back(static_cast<int>(s_pos));
              }
              ++s_pos;
            }
          } else {
            const ArrowT* ptr = static_cast<const ArrowT*>(arr->buffers[1]) + bit_off;
            if (!has_nulls) {
              while (s_pos < n_samples && sample_indices[s_pos] < c_end) {
                const double v = static_cast<double>(ptr[sample_indices[s_pos] - c_start]);
                if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
                  sample_values[j].emplace_back(v);
                  sample_idx[j].emplace_back(static_cast<int>(s_pos));
                }
                ++s_pos;
              }
            } else {
              while (s_pos < n_samples && sample_indices[s_pos] < c_end) {
                const int64_t local = sample_indices[s_pos] - c_start;
                const double v = ArrowBitGet(validity, bit_off + local)
                                     ? static_cast<double>(ptr[local])
                                     : kNaN;
                if (std::fabs(v) > kZeroThreshold || std::isnan(v)) {
                  sample_values[j].emplace_back(v);
                  sample_idx[j].emplace_back(static_cast<int>(s_pos));
                }
                ++s_pos;
              }
            }
          }
        }
      });
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    // Finally, we initialize a loader from the sampled values
    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             static_cast<int>(chunked_array.get_num_fields()),
                                             VectorSize<double>(sample_values).data(),
                                             sample_count,
                                             num_rows,
                                             num_rows));
  } else {
    // every Arrow field is pushed as the reference's column of the same index: a field past the
    // reference's columns would index its feature maps out of bounds
    const int reference_num_features = reinterpret_cast<const Dataset*>(reference)->num_total_features();
    if (chunked_array.get_num_fields() != reference_num_features) {
      Log::Fatal("The number of columns in the Arrow data (%s) is not the same as in the reference Dataset (%d)",
                 std::to_string(chunked_array.get_num_fields()).c_str(), reference_num_features);
    }
    ret.reset(new Dataset(num_rows));
    ret->CreateValid(reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(num_rows);
    }
  }

  // After sampling and properly initializing all bins, push chunk data directly
  // using raw typed chunk pointers and Bin::PushBlock (with 256-entry LUTs for
  // 8-bit/bool columns). Parallelize across disjoint row tiles (or feature
  // groups for very short wide tables) so EFB single-value bundles remain
  // deterministic and race-free while saturating all threads even on narrow tables.
  const int64_t num_fields = chunked_array.get_num_fields();
  std::vector<ArrowChunkedArray::View> field_views;
  field_views.reserve(num_fields);
  std::vector<Dataset::ColumnPushHandle> col_handles(num_fields);
  std::vector<std::vector<uint32_t>> col_lut(num_fields);
  std::vector<uint32_t> col_nan_bin(num_fields, Falcata::Bin::kSkipBin);
  std::vector<std::vector<int64_t>> col_chunk_offsets(num_fields);
  std::vector<int> active_cols;
  active_cols.reserve(num_fields);
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  for (int64_t j = 0; j < num_fields; ++j) {
    field_views.push_back(chunked_array_view.field(j));
    col_handles[j] = ret->GetColumnPushHandle(static_cast<int>(j));
    if (col_handles[j].target != nullptr) {
      active_cols.push_back(static_cast<int>(j));
      col_nan_bin[j] = col_handles[j].EncodeValue(kNaN);
      const auto& chunks = field_views[j].chunks();
      auto& offs = col_chunk_offsets[j];
      offs.reserve(chunks.size() + 1);
      offs.push_back(0);
      for (const auto* arr : chunks) {
        offs.push_back(offs.back() + arr->length);
      }
    }
  }
  if (!active_cols.empty() && num_rows > 0) {
    // Precompute tiny 256-entry value->bin LUTs for 8-bit / bool columns.
    if (num_rows >= 512) {
      const int num_active = static_cast<int>(active_cols.size());
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_active >= 4)
      for (int idx = 0; idx < num_active; ++idx) {
        OMP_LOOP_EX_BEGIN();
        const int j = active_cols[idx];
        const auto& handle = col_handles[j];
        field_views[j].visit<double>([&](auto&& visitor) {
          using VisitorT = typename std::decay<decltype(visitor)>::type;
          using ArrowT = typename VisitorT::arrow_type;
          if constexpr (std::is_same_v<ArrowT, int8_t>) {
            auto& lut = col_lut[j];
            lut.resize(256);
            for (int v = 0; v < 256; ++v) {
              lut[v] = handle.EncodeValue(static_cast<double>(static_cast<int8_t>(v - 128)));
            }
          } else if constexpr (std::is_same_v<ArrowT, uint8_t>) {
            auto& lut = col_lut[j];
            lut.resize(256);
            for (int v = 0; v < 256; ++v) {
              lut[v] = handle.EncodeValue(static_cast<double>(v));
            }
          } else if constexpr (std::is_same_v<ArrowT, bool>) {
            auto& lut = col_lut[j];
            lut.resize(2);
            lut[0] = handle.EncodeValue(0.0);
            lut[1] = handle.EncodeValue(1.0);
          }
        });
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }

    auto push_col_range = [&](int tid, int j, data_size_t r0, data_size_t r1) {
      const auto& handle = col_handles[j];
      const uint32_t* lut = col_lut[j].empty() ? nullptr : col_lut[j].data();
      const uint32_t nan_bin = col_nan_bin[j];
      const auto& chunks = field_views[j].chunks();
      const auto& offsets = col_chunk_offsets[j];
      constexpr data_size_t kBlock = 512;
      uint32_t bins[kBlock];
      auto run_typed = [&](auto tag) {
        using ArrowT = decltype(tag);
        size_t c = 0;
        if (chunks.size() > 1 && r0 > 0) {
          auto it = std::upper_bound(offsets.begin(), offsets.end(), static_cast<int64_t>(r0));
          c = static_cast<size_t>(std::distance(offsets.begin(), it) - 1);
        }
        data_size_t cur = r0;
        while (cur < r1 && c < chunks.size()) {
          const int64_t c_start = offsets[c];
          const int64_t c_end = offsets[c + 1];
          const data_size_t seg_end = std::min<data_size_t>(r1, static_cast<data_size_t>(c_end));
          const struct ArrowArray* arr = chunks[c];
          const uint8_t* validity = static_cast<const uint8_t*>(arr->buffers[0]);
          // Per the Arrow C Data Interface spec, null_count == 0 guarantees no nulls
          // (unknown null counts are encoded as -1, which conservatively checks validity).
          const bool has_nulls = (validity != nullptr && arr->null_count != 0);
          const int64_t bit_off = arr->offset;
          while (cur < seg_end) {
            const data_size_t cnt = std::min<data_size_t>(kBlock, seg_end - cur);
            const int64_t local0 = static_cast<int64_t>(cur) - c_start;
            if constexpr (std::is_same_v<ArrowT, bool>) {
              const uint8_t* bits = static_cast<const uint8_t*>(arr->buffers[1]);
              if (lut != nullptr && !has_nulls) {
                for (data_size_t k = 0; k < cnt; ++k) {
                  bins[k] = lut[ArrowBitGet(bits, bit_off + local0 + k) ? 1 : 0];
                }
              } else if (lut != nullptr) {
                for (data_size_t k = 0; k < cnt; ++k) {
                  bins[k] = ArrowBitGet(validity, bit_off + local0 + k)
                                ? lut[ArrowBitGet(bits, bit_off + local0 + k) ? 1 : 0]
                                : nan_bin;
                }
              } else {
                for (data_size_t k = 0; k < cnt; ++k) {
                  const double v = (!has_nulls || ArrowBitGet(validity, bit_off + local0 + k))
                                       ? static_cast<double>(ArrowBitGet(bits, bit_off + local0 + k))
                                       : kNaN;
                  bins[k] = handle.EncodeValue(v);
                }
              }
              if (handle.raw_data != nullptr) {
                float* raw = handle.raw_data + cur;
                for (data_size_t k = 0; k < cnt; ++k) {
                  raw[k] = (!has_nulls || ArrowBitGet(validity, bit_off + local0 + k))
                               ? static_cast<float>(ArrowBitGet(bits, bit_off + local0 + k))
                               : static_cast<float>(kNaN);
                }
              }
            } else {
              const ArrowT* ptr = static_cast<const ArrowT*>(arr->buffers[1]) + bit_off + local0;
              if constexpr (std::is_same_v<ArrowT, int8_t> || std::is_same_v<ArrowT, uint8_t>) {
                constexpr int kLutOff = std::is_same_v<ArrowT, int8_t> ? 128 : 0;
                if (lut != nullptr && !has_nulls) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = lut[static_cast<int>(ptr[k]) + kLutOff];
                  }
                } else if (lut != nullptr) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = ArrowBitGet(validity, bit_off + local0 + k)
                                  ? lut[static_cast<int>(ptr[k]) + kLutOff]
                                  : nan_bin;
                  }
                } else if (!has_nulls) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = handle.EncodeValue(static_cast<double>(ptr[k]));
                  }
                } else {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = ArrowBitGet(validity, bit_off + local0 + k)
                                  ? handle.EncodeValue(static_cast<double>(ptr[k]))
                                  : nan_bin;
                  }
                }
              } else {
                if (!has_nulls) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = handle.EncodeValue(static_cast<double>(ptr[k]));
                  }
                } else {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    bins[k] = ArrowBitGet(validity, bit_off + local0 + k)
                                  ? handle.EncodeValue(static_cast<double>(ptr[k]))
                                  : nan_bin;
                  }
                }
              }
              if (handle.raw_data != nullptr) {
                float* raw = handle.raw_data + cur;
                // Cast via double to match PushOneValue's ArrowT->double->float rounding for 64-bit ints.
                if (!has_nulls) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    raw[k] = static_cast<float>(static_cast<double>(ptr[k]));
                  }
                } else {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    raw[k] = ArrowBitGet(validity, bit_off + local0 + k)
                                 ? static_cast<float>(static_cast<double>(ptr[k]))
                                 : static_cast<float>(kNaN);
                  }
                }
              }
            }
            handle.target->PushBlock(tid, cur, cnt, bins);
            cur += cnt;
          }
          ++c;
        }
      };
      switch (field_views[j].type()) {
        case ArrowType::INT8:    run_typed(int8_t{}); break;
        case ArrowType::INT16:   run_typed(int16_t{}); break;
        case ArrowType::INT32:   run_typed(int32_t{}); break;
        case ArrowType::INT64:   run_typed(int64_t{}); break;
        case ArrowType::UINT8:   run_typed(uint8_t{}); break;
        case ArrowType::UINT16:  run_typed(uint16_t{}); break;
        case ArrowType::UINT32:  run_typed(uint32_t{}); break;
        case ArrowType::UINT64:  run_typed(uint64_t{}); break;
        case ArrowType::FLOAT:   run_typed(float{}); break;
        case ArrowType::DOUBLE:  run_typed(double{}); break;
        case ArrowType::BOOL:    run_typed(bool{}); break;
        default:
          Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(field_views[j].type()));
      }
    };

    const int num_threads = OMP_NUM_THREADS();
    const int num_groups = ret->num_feature_groups();
    if (num_rows < static_cast<data_size_t>(num_threads) * 64 && num_groups >= num_threads) {
      // Very short, wide table: parallelize across FeatureGroups (pushing
      // columns within each group in ascending column order).
      std::vector<std::vector<int>> group_cols(num_groups);
      for (int j : active_cols) {
        group_cols[col_handles[j].group_id].push_back(j);
      }
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
      for (int gid = 0; gid < num_groups; ++gid) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        for (int j : group_cols[gid]) {
          push_col_range(tid, j, 0, num_rows);
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      constexpr int64_t kMaxTileRows = 4096;
      const int64_t denom = static_cast<int64_t>(num_threads) * 4;
      const int64_t tile_rows = std::min<int64_t>(
          kMaxTileRows,
          std::max<int64_t>(64, (static_cast<int64_t>(num_rows) + denom - 1) / denom));
      const int64_t num_tiles = (static_cast<int64_t>(num_rows) + tile_rows - 1) / tile_rows;
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int64_t tile = 0; tile < num_tiles; ++tile) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        const data_size_t r0 = static_cast<data_size_t>(tile * tile_rows);
        const data_size_t r1 = static_cast<data_size_t>(
            std::min<int64_t>(num_rows, (tile + 1) * tile_rows));
        for (int j : active_cols) {
          push_col_range(tid, j, r0, r1);
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  ret->FinishLoad();
  *out = ret.release();
}

[[deprecated("Use FLC_DatasetCreateFromArrowStream instead.")]]
int FLC_DatasetCreateFromArrow(int64_t n_chunks,
                                ArrowArray* chunks,
                                ArrowSchema* schema,
                                const char* parameters,
                                const DatasetHandle reference,
                                DatasetHandle *out) {
  API_BEGIN();
  Log::Warning("FLC_DatasetCreateFromArrow is deprecated. Please use FLC_DatasetCreateFromArrowStream instead.");
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  DatasetCreateFromArrowChunkedArray(chunked_array, parameters, reference, out);
  API_END();
}

int FLC_DatasetCreateFromArrowStream(ArrowArrayStream* stream,
                                      const char* parameters,
                                      const DatasetHandle reference,
                                      DatasetHandle *out) {
  API_BEGIN();
  ArrowChunkedArray chunked_array(stream);
  DatasetCreateFromArrowChunkedArray(chunked_array, parameters, reference, out);
  API_END();
}
#endif  // LGB_R_BUILD

int FLC_DatasetCreateFromColumnArrays(int32_t nrow,
                                      int32_t ncol,
                                      const void* const* col_data,
                                      const uint8_t* const* col_na_mask,
                                      const int* col_dtypes,
                                      const int64_t* col_strides,
                                      const int* col_flags,
                                      const char* parameters,
                                      const DatasetHandle reference,
                                      DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
#ifdef USE_CUDA
  const CUDAContextWarmup cuda_warmup(config);
#endif  // USE_CUDA
  CheckNoMissingSentinel(config, "columnar");

  const auto cols = Falcata::ValidateAndBuildColumnDescs(
      nrow, ncol, col_data, col_na_mask, col_dtypes, col_strides, col_flags,
      "FLC_DatasetCreateFromColumnArrays");

  std::unique_ptr<Dataset> ret;
  if (reference == nullptr) {
    auto sample_indices = CreateSampleIndices(nrow, config);
    const int sample_count = static_cast<int>(sample_indices.size());
    std::vector<std::vector<double>> sample_values(static_cast<size_t>(ncol));
    std::vector<std::vector<int>> sample_idx(static_cast<size_t>(ncol));

    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t j = 0; j < ncol; ++j) {
      OMP_LOOP_EX_BEGIN();
      sample_values[static_cast<size_t>(j)].reserve(sample_indices.size());
      sample_idx[static_cast<size_t>(j)].reserve(sample_indices.size());
      Falcata::SampleColumnArray(cols[static_cast<size_t>(j)], sample_indices,
                                 &sample_values[static_cast<size_t>(j)],
                                 &sample_idx[static_cast<size_t>(j)]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    DatasetLoader loader(config, nullptr, 1, nullptr);
    ret.reset(loader.ConstructFromSampleData(Vector2Ptr<double>(&sample_values).data(),
                                             Vector2Ptr<int>(&sample_idx).data(),
                                             ncol,
                                             VectorSize<double>(sample_values).data(),
                                             sample_count,
                                             nrow,
                                             nrow));
  } else {
    CheckReferenceColumns(reinterpret_cast<const Dataset*>(reference), ncol, "The columnar data");
    ret.reset(new Dataset(nrow));
    ret->CreateValid(reinterpret_cast<const Dataset*>(reference));
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }

  std::vector<Dataset::ColumnPushHandle> col_handles(static_cast<size_t>(ncol));
  std::vector<std::vector<uint32_t>> col_lut(static_cast<size_t>(ncol));
  std::vector<uint32_t> col_nan_bin(static_cast<size_t>(ncol), Falcata::Bin::kSkipBin);
  std::vector<int> active_cols;
  active_cols.reserve(static_cast<size_t>(ncol));
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  for (int32_t j = 0; j < ncol; ++j) {
    col_handles[static_cast<size_t>(j)] = ret->GetColumnPushHandle(j);
    if (col_handles[static_cast<size_t>(j)].target != nullptr) {
      active_cols.push_back(j);
      col_nan_bin[static_cast<size_t>(j)] = col_handles[static_cast<size_t>(j)].EncodeValue(kNaN);
    }
  }

  if (!active_cols.empty() && nrow > 0) {
    // Precompute tiny 256-entry value->bin LUTs for 8-bit / bool columns (including int8 categoricals).
    if (nrow >= 512) {
      const int num_active = static_cast<int>(active_cols.size());
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_active >= 4)
      for (int idx = 0; idx < num_active; ++idx) {
        OMP_LOOP_EX_BEGIN();
        const int j = active_cols[static_cast<size_t>(idx)];
        const auto& col = cols[static_cast<size_t>(j)];
        const auto& handle = col_handles[static_cast<size_t>(j)];
        if (col.dtype == C_API_DTYPE_INT8) {
          auto& lut = col_lut[static_cast<size_t>(j)];
          lut.resize(256);
          const uint32_t nan_bin = col_nan_bin[static_cast<size_t>(j)];
          for (int v = 0; v < 256; ++v) {
            const int8_t sv = static_cast<int8_t>(v - 128);
            lut[static_cast<size_t>(v)] =
                (col.neg_is_na && sv < 0) ? nan_bin : handle.EncodeValue(static_cast<double>(sv));
          }
        } else if (col.dtype == C_API_DTYPE_UINT8) {
          auto& lut = col_lut[static_cast<size_t>(j)];
          lut.resize(256);
          for (int v = 0; v < 256; ++v) {
            lut[static_cast<size_t>(v)] = handle.EncodeValue(static_cast<double>(v));
          }
        } else if (col.dtype == C_API_DTYPE_BOOL) {
          auto& lut = col_lut[static_cast<size_t>(j)];
          lut.resize(256);
          const uint32_t bin0 = handle.EncodeValue(0.0);
          const uint32_t bin1 = handle.EncodeValue(1.0);
          lut[0] = bin0;
          for (int v = 1; v < 256; ++v) {
            lut[static_cast<size_t>(v)] = bin1;
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }

    auto push_col_range = [&](int tid, int j, data_size_t r0, data_size_t r1) {
      const auto& col = cols[static_cast<size_t>(j)];
      const auto& handle = col_handles[static_cast<size_t>(j)];
      const uint32_t* lut = col_lut[static_cast<size_t>(j)].empty() ? nullptr : col_lut[static_cast<size_t>(j)].data();
      const uint32_t nan_bin = col_nan_bin[static_cast<size_t>(j)];
      switch (col.dtype) {
        case C_API_DTYPE_FLOAT64:
          Falcata::PushColumnRangeTyped<double>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_FLOAT32:
          Falcata::PushColumnRangeTyped<float>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_FLOAT16:
          Falcata::PushColumnRangeTyped<uint16_t, true, false>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_INT8:
          Falcata::PushColumnRangeTyped<int8_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_INT16:
          Falcata::PushColumnRangeTyped<int16_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_INT32:
          Falcata::PushColumnRangeTyped<int32_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_INT64:
          Falcata::PushColumnRangeTyped<int64_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_UINT8:
          Falcata::PushColumnRangeTyped<uint8_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_UINT16:
          Falcata::PushColumnRangeTyped<uint16_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_UINT32:
          Falcata::PushColumnRangeTyped<uint32_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_UINT64:
          Falcata::PushColumnRangeTyped<uint64_t>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        case C_API_DTYPE_BOOL:
          Falcata::PushColumnRangeTyped<uint8_t, false, true>(col, handle, lut, nan_bin, tid, r0, r1);
          break;
        default:
          Log::Fatal("Unsupported column dtype %d", col.dtype);
      }
    };

    const int num_threads = OMP_NUM_THREADS();
    const int num_groups = ret->num_feature_groups();
    if (nrow < static_cast<data_size_t>(num_threads) * 64 && num_groups >= num_threads) {
      std::vector<std::vector<int>> group_cols(static_cast<size_t>(num_groups));
      for (int j : active_cols) {
        group_cols[static_cast<size_t>(col_handles[static_cast<size_t>(j)].group_id)].push_back(j);
      }
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
      for (int gid = 0; gid < num_groups; ++gid) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        for (int j : group_cols[static_cast<size_t>(gid)]) {
          push_col_range(tid, j, 0, nrow);
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      constexpr int64_t kMaxTileRows = 4096;
      const int64_t denom = static_cast<int64_t>(num_threads) * 4;
      const int64_t tile_rows = std::min<int64_t>(
          kMaxTileRows,
          std::max<int64_t>(64, (static_cast<int64_t>(nrow) + denom - 1) / denom));
      const int64_t num_tiles = (static_cast<int64_t>(nrow) + tile_rows - 1) / tile_rows;
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int64_t tile = 0; tile < num_tiles; ++tile) {
        OMP_LOOP_EX_BEGIN();
        const int tid = omp_get_thread_num();
        const data_size_t r0 = static_cast<data_size_t>(tile * tile_rows);
        const data_size_t r1 = static_cast<data_size_t>(
            std::min<int64_t>(nrow, (tile + 1) * tile_rows));
        for (int j : active_cols) {
          push_col_range(tid, j, r0, r1);
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  ret->FinishLoad();
  *out = ret.release();
  API_END();
}

int FLC_DatasetGetSubset(
  const DatasetHandle handle,
  const int32_t* used_row_indices,
  int32_t num_used_row_indices,
  const char* parameters,
  DatasetHandle* out) {
  API_BEGIN();
  auto param = Config::Str2Map(parameters);
  Config config;
  config.Set(param);
  OMP_SET_NUM_THREADS(config.num_threads);
  auto full_dataset = reinterpret_cast<const Dataset*>(handle);
  CheckDatasetFinished(full_dataset, "take a subset of the Dataset");
  if (num_used_row_indices <= 0) {
    Log::Fatal("Cannot create a subset with no rows (num_used_row_indices=%d)", num_used_row_indices);
  }
  const int32_t lower = 0;
  const int32_t upper = full_dataset->num_data() - 1;
  CheckElementsIntervalClosed(used_row_indices, lower, upper, num_used_row_indices, "Used indices of subset");
  if (!std::is_sorted(used_row_indices, used_row_indices + num_used_row_indices)) {
    Log::Fatal("used_row_indices should be sorted in Subset");
  }
  auto ret = std::unique_ptr<Dataset>(new Dataset(num_used_row_indices));
  ret->CopyFeatureMapperFrom(full_dataset);
  ret->CopySubrow(full_dataset, used_row_indices, num_used_row_indices, true);
  *out = ret.release();
  API_END();
}

int FLC_DatasetSetFeatureNames(
  DatasetHandle handle,
  const char** feature_names,
  int num_feature_names) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  std::vector<std::string> feature_names_str;
  for (int i = 0; i < num_feature_names; ++i) {
    feature_names_str.emplace_back(feature_names[i]);
  }
  dataset->set_feature_names(feature_names_str);
  API_END();
}

int FLC_DatasetGetFeatureNames(
    DatasetHandle handle,
    const int len,
    int* num_feature_names,
    const size_t buffer_len,
    size_t* out_buffer_len,
    char** feature_names) {
  API_BEGIN();
  *out_buffer_len = 0;
  auto dataset = reinterpret_cast<Dataset*>(handle);
  auto inside_feature_name = dataset->feature_names();
  *num_feature_names = static_cast<int>(inside_feature_name.size());
  for (int i = 0; i < *num_feature_names; ++i) {
    // buffer_len == 0 is a size query: nothing may be written
    if (i < len && buffer_len > 0) {
      std::memcpy(feature_names[i], inside_feature_name[i].c_str(), std::min(inside_feature_name[i].size() + 1, buffer_len));
      feature_names[i][buffer_len - 1] = '\0';
    }
    *out_buffer_len = std::max(inside_feature_name[i].size() + 1, *out_buffer_len);
  }
  API_END();
}

#ifdef _MSC_VER
  #pragma warning(disable : 4702)
#endif
int FLC_DatasetFree(DatasetHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Dataset*>(handle);
  API_END();
}

int FLC_DatasetFreeDeviceData(DatasetHandle handle) {
  API_BEGIN();
  reinterpret_cast<Dataset*>(handle)->ReleaseCUDAColumnData();
  API_END();
}

int FLC_DatasetSaveBinary(DatasetHandle handle,
                           const char* filename) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  CheckDatasetFinished(dataset, "save the Dataset");
  dataset->SaveBinaryFile(filename);
  API_END();
}

int FLC_DatasetSerializeReferenceToBinary(DatasetHandle handle,
                                           ByteBufferHandle* out,
                                           int32_t* out_len) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  std::unique_ptr<Falcata::ByteBuffer> ret;
  ret.reset(new Falcata::ByteBuffer());
  dataset->SerializeReference(ret.get());
  *out_len = static_cast<int32_t>(ret->GetSize());
  *out = ret.release();
  API_END();
}

int FLC_DatasetDumpText(DatasetHandle handle,
                         const char* filename) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  dataset->DumpTextFile(filename);
  API_END();
}

int FLC_DatasetSetField(DatasetHandle handle,
                         const char* field_name,
                         const void* field_data,
                         int num_element,
                         int type) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  bool is_success = false;
  if (type == C_API_DTYPE_FLOAT32) {
    is_success = dataset->SetFloatField(field_name, reinterpret_cast<const float*>(field_data), static_cast<int32_t>(num_element));
  } else if (type == C_API_DTYPE_INT32) {
    is_success = dataset->SetIntField(field_name, reinterpret_cast<const int*>(field_data), static_cast<int32_t>(num_element));
  } else if (type == C_API_DTYPE_FLOAT64) {
    is_success = dataset->SetDoubleField(field_name, reinterpret_cast<const double*>(field_data), static_cast<int32_t>(num_element));
  }
  if (!is_success) {
    Log::Fatal("Input data type error or field not found");
  }
  API_END();
}

#ifndef LGB_R_BUILD
[[deprecated("Use FLC_DatasetSetFieldFromArrowStream instead.")]]
int FLC_DatasetSetFieldFromArrow(DatasetHandle handle,
                                  const char* field_name,
                                  int64_t n_chunks,
                                  ArrowArray* chunks,
                                  ArrowSchema* schema) {
  API_BEGIN();
  Log::Warning("FLC_DatasetSetFieldFromArrow is deprecated. Please use FLC_DatasetSetFieldFromArrowStream instead.");
  auto dataset = reinterpret_cast<Dataset*>(handle);
  auto is_success = dataset->SetFieldFromArrow(field_name, n_chunks, chunks, schema);
  if (!is_success) {
    Log::Fatal("Input field is not supported");
  }
  API_END();
}

int FLC_DatasetSetFieldFromArrowStream(DatasetHandle handle,
                                        const char* field_name,
                                        ArrowArrayStream* stream) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  auto is_success = dataset->SetFieldFromArrow(field_name, stream);
  if (!is_success) {
    Log::Fatal("Input field is not supported");
  }
  API_END();
}
#endif  // LGB_R_BUILD

int FLC_DatasetGetField(DatasetHandle handle,
                         const char* field_name,
                         int* out_len,
                         const void** out_ptr,
                         int* out_type) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  bool is_success = false;
  if (dataset->GetFloatField(field_name, out_len, reinterpret_cast<const float**>(out_ptr))) {
    *out_type = C_API_DTYPE_FLOAT32;
    is_success = true;
  } else if (dataset->GetIntField(field_name, out_len, reinterpret_cast<const int**>(out_ptr))) {
    *out_type = C_API_DTYPE_INT32;
    is_success = true;
  } else if (dataset->GetDoubleField(field_name, out_len, reinterpret_cast<const double**>(out_ptr))) {
    *out_type = C_API_DTYPE_FLOAT64;
    is_success = true;
  }
  if (!is_success) {
    Log::Fatal("Field not found");
  }
  if (*out_ptr == nullptr) {
    *out_len = 0;
  }
  API_END();
}

int FLC_DatasetUpdateParamChecking(const char* old_parameters, const char* new_parameters) {
  API_BEGIN();
  auto old_param = Config::Str2Map(old_parameters);
  Config old_config;
  old_config.Set(old_param);
  auto new_param = Config::Str2Map(new_parameters);
  Booster::CheckDatasetResetConfig(old_config, new_param);
  API_END();
}

int FLC_DatasetGetNumData(DatasetHandle handle,
                           int* out) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  *out = dataset->num_data();
  API_END();
}

int FLC_DatasetGetNumFeature(DatasetHandle handle,
                              int* out) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  *out = dataset->num_total_features();
  API_END();
}

int FLC_DatasetGetFeatureNumBin(DatasetHandle handle,
                                 int feature,
                                 int* out) {
  API_BEGIN();
  auto dataset = reinterpret_cast<Dataset*>(handle);
  int num_features = dataset->num_total_features();
  if (feature < 0 || feature >= num_features) {
    Log::Fatal("Tried to retrieve number of bins for feature index %d, "
               "but the valid feature indices are [0, %d].", feature, num_features - 1);
  }
  int inner_idx = dataset->InnerFeatureIndex(feature);
  if (inner_idx >= 0) {
    *out = dataset->FeatureNumBin(inner_idx);
  } else {
    *out = 0;
  }
  API_END();
}

int FLC_DatasetAddFeaturesFrom(DatasetHandle target,
                                DatasetHandle source) {
  API_BEGIN();
  auto target_d = reinterpret_cast<Dataset*>(target);
  auto source_d = reinterpret_cast<Dataset*>(source);
  target_d->AddFeaturesFrom(source_d);
  API_END();
}

// ---- start of booster

int FLC_BoosterCreate(const DatasetHandle train_data,
                       const char* parameters,
                       BoosterHandle* out) {
  API_BEGIN();
  const Dataset* p_train_data = reinterpret_cast<const Dataset*>(train_data);
  CheckDatasetFinished(p_train_data, "train on the Dataset");
  auto ret = std::unique_ptr<Booster>(new Booster(p_train_data, parameters));
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromModelfile(
  const char* filename,
  int* out_num_iterations,
  BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(filename));
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterLoadModelFromString(
  const char* model_str,
  int* out_num_iterations,
  BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromString(model_str);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterGetLoadedParam(
  BoosterHandle handle,
  int64_t buffer_len,
  int64_t* out_len,
  char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string params = ref_booster->GetBoosting()->GetLoadedParam();
  *out_len = static_cast<int64_t>(params.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, params.c_str(), *out_len);
  }
  API_END();
}

#ifdef _MSC_VER
  #pragma warning(disable : 4702)
#endif
int FLC_BoosterFree(BoosterHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Booster*>(handle);
  API_END();
}

int FLC_BoosterShuffleModels(BoosterHandle handle, int start_iter, int end_iter) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->ShuffleModels(start_iter, end_iter);
  API_END();
}

int FLC_BoosterMerge(BoosterHandle handle,
                      BoosterHandle other_handle) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Booster* ref_other_booster = reinterpret_cast<Booster*>(other_handle);
  ref_booster->MergeFrom(ref_other_booster);
  API_END();
}

int FLC_BoosterAddValidData(BoosterHandle handle,
                             const DatasetHandle valid_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const Dataset* p_dataset = reinterpret_cast<const Dataset*>(valid_data);
  CheckDatasetFinished(p_dataset, "validate on the Dataset");
  ref_booster->AddValidData(p_dataset);
  API_END();
}

int FLC_BoosterResetTrainingData(BoosterHandle handle,
                                  const DatasetHandle train_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const Dataset* p_dataset = reinterpret_cast<const Dataset*>(train_data);
  CheckDatasetFinished(p_dataset, "train on the Dataset");
  ref_booster->ResetTrainingData(p_dataset);
  API_END();
}

int FLC_BoosterResetParameter(BoosterHandle handle, const char* parameters) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->ResetConfig(parameters);
  API_END();
}

int FLC_BoosterGetNumClasses(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetBoosting()->NumberOfClasses();
  API_END();
}

int FLC_BoosterGetLinear(BoosterHandle handle, int* out) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->GetBoosting()->IsLinear()) {
    *out = 1;
  } else {
    *out = 0;
  }
  API_END();
}

int FLC_BoosterGetLeafValueDim(BoosterHandle handle, int* out) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out = ref_booster->GetBoosting()->LeafValueDim();
  API_END();
}

int FLC_BoosterRefit(BoosterHandle handle, const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->Refit(leaf_preds, nrow, ncol);
  API_END();
}

int FLC_BoosterUpdateOneIter(BoosterHandle handle, int* produced_empty_tree) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->TrainOneIter()) {
    *produced_empty_tree = 1;
  } else {
    *produced_empty_tree = 0;
  }
  API_END();
}

int FLC_BoosterUpdateManyIters(BoosterHandle handle,
                               int num_iters,
                               int stop_on_empty_tree,
                               int* out_completed_iters,
                               int* out_produced_empty_tree) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TrainManyIters(num_iters,
                              stop_on_empty_tree != 0,
                              out_completed_iters,
                              out_produced_empty_tree);
  API_END();
}

int FLC_BoosterUpdateManyItersWithEval(
    BoosterHandle handle,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_score_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_results,
    double* out_last_eval_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TrainManyItersWithEval(
      num_iters,
      init_iteration,
      start_step,
      total_iters,
      eval_freq,
      num_eval_datasets,
      eval_data_indices,
      stopping_rounds,
      min_iterations,
      early_stop_active,
      higher_better,
      min_delta,
      es_has_best,
      es_best_score,
      es_best_iter,
      es_evals_since_best,
      es_best_score_rows,
      out_completed_iters,
      out_num_evals,
      out_stop_reason,
      out_winning_slot,
      out_eval_results,
      out_last_eval_results);
  API_END();
}

int FLC_BoosterUpdateOneIterCustom(BoosterHandle handle,
                                    const float* grad,
                                    const float* hess,
                                    int* produced_empty_tree) {
  API_BEGIN();
  #ifdef SCORE_T_USE_DOUBLE
  (void) handle;       // UNUSED VARIABLE
  (void) grad;         // UNUSED VARIABLE
  (void) hess;         // UNUSED VARIABLE
  (void) produced_empty_tree;  // UNUSED VARIABLE
  Log::Fatal("Don't support custom loss function when SCORE_T_USE_DOUBLE is enabled");
  #else
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->TrainOneIter(grad, hess)) {
    *produced_empty_tree = 1;
  } else {
    *produced_empty_tree = 0;
  }
  #endif
  API_END();
}

int FLC_BoosterRollbackOneIter(BoosterHandle handle) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->RollbackOneIter();
  API_END();
}

int FLC_BoosterGetCurrentIteration(BoosterHandle handle, int* out_iteration) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_iteration = ref_booster->GetCurrentIteration();
  API_END();
}

int FLC_BoosterNumModelPerIteration(BoosterHandle handle, int* out_tree_per_iteration) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_tree_per_iteration = ref_booster->GetBoosting()->NumModelPerIteration();
  API_END();
}

int FLC_BoosterNumberOfTotalModel(BoosterHandle handle, int* out_models) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_models = ref_booster->GetBoosting()->NumberOfTotalModel();
  API_END();
}

int FLC_BoosterGetEvalCounts(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetEvalCounts();
  API_END();
}

int FLC_BoosterGetEvalNames(BoosterHandle handle,
                             const int len,
                             int* out_len,
                             const size_t buffer_len,
                             size_t* out_buffer_len,
                             char** out_strs) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetEvalNames(out_strs, len, buffer_len, out_buffer_len);
  API_END();
}

int FLC_BoosterGetFeatureNames(BoosterHandle handle,
                                const int len,
                                int* out_len,
                                const size_t buffer_len,
                                size_t* out_buffer_len,
                                char** out_strs) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetFeatureNames(out_strs, len, buffer_len, out_buffer_len);
  API_END();
}

int FLC_BoosterGetNumFeature(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetBoosting()->MaxFeatureIdx() + 1;
  API_END();
}

int FLC_BoosterGetEval(BoosterHandle handle,
                        int data_idx,
                        int* out_len,
                        double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  auto boosting = ref_booster->GetBoosting();
  auto result_buf = boosting->GetEvalAt(data_idx);
  *out_len = static_cast<int>(result_buf.size());
  for (size_t i = 0; i < result_buf.size(); ++i) {
    (out_results)[i] = static_cast<double>(result_buf[i]);
  }
  API_END();
}

int FLC_BoosterGetNumPredict(BoosterHandle handle,
                              int data_idx,
                              int64_t* out_len) {
  API_BEGIN();
  *out_len = reinterpret_cast<Booster*>(handle)->GetNumPredictAt(data_idx);
  API_END();
}

int FLC_BoosterGetPredict(BoosterHandle handle,
                           int data_idx,
                           int64_t* out_len,
                           double* out_result) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->GetPredictAt(data_idx, out_result, out_len);
  API_END();
}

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
  OMP_SET_NUM_THREADS(config.num_threads);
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
  OMP_SET_NUM_THREADS(config.num_threads);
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
  (void)nelem;
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  OMP_SET_NUM_THREADS(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  int nrow = CheckedRowCount(nindptr - 1, "FLC_BoosterPredictForCSR");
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
  OMP_SET_NUM_THREADS(config.num_threads);
  if (matrix_type == C_API_MATRIX_TYPE_CSR) {
    if (num_col_or_row <= 0) {
      Log::Fatal("The number of columns should be greater than zero.");
    } else if (num_col_or_row >= INT32_MAX) {
      Log::Fatal("The number of columns should be smaller than INT32_MAX.");
    }
    auto get_row_fun = RowFunctionFromCSR<int64_t>(indptr, indptr_type, indices, data, data_type, nindptr, nelem);
    int64_t nrow = nindptr - 1;
    ref_booster->PredictSparseCSR(start_iteration, num_iteration, predict_type, nrow, static_cast<int>(num_col_or_row), get_row_fun,
                                  config, out_len, out_indptr, indptr_type, out_indices, out_data, data_type);
  } else if (matrix_type == C_API_MATRIX_TYPE_CSC) {
    int num_threads = OMP_NUM_THREADS();
    int ncol = static_cast<int>(nindptr - 1);
    CheckCSCRowIndicesSorted(indptr, indptr_type, indices, nindptr, nelem, "FLC_BoosterPredictSparseOutput");
    // one iterator per column for each thread, built by the thread on its first row (in parallel, and only
    // for the threads that get rows)
    std::vector<std::vector<CSC_RowIterator>> iterators(num_threads, std::vector<CSC_RowIterator>());
    std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun =
      [&iterators, ncol, indptr, indptr_type, indices, data, data_type, nindptr, nelem](int64_t i) {
      std::vector<std::pair<int, double>> one_row;
      one_row.reserve(ncol);
      const int tid = omp_get_thread_num();
      if (iterators[tid].empty()) {
        BuildCSCColumnIterators(&iterators[tid], indptr, indptr_type, indices, data, data_type, nindptr, nelem);
      }
      for (int j = 0; j < ncol; ++j) {
        auto val = iterators[tid][j].Get(static_cast<int>(i));
        if (std::fabs(val) > kZeroThreshold || std::isnan(val)) {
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
  (void)nindptr;
  (void)nelem;
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }
  std::unique_ptr<Config> owned_config;
  const Config& config = Falcata::GetPredictionConfig(parameter, &owned_config);
  OMP_SET_NUM_THREADS(config.num_threads);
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
  if (num_col <= 0) {
    Log::Fatal("The number of columns should be greater than zero.");
  } else if (num_col >= INT32_MAX) {
    Log::Fatal("The number of columns should be smaller than INT32_MAX.");
  }

  Booster* ref_booster = reinterpret_cast<Booster*>(handle);

  std::unique_ptr<SingleRowPredictor> single_row_predictor =
    ref_booster->InitSingleRowPredictor(predict_type, start_iteration, num_iteration, data_type, static_cast<int32_t>(num_col), parameter);

  OMP_SET_NUM_THREADS(single_row_predictor->config.num_threads);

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
  (void)nindptr;
  (void)nelem;
  SingleRowPredictor *single_row_predictor = reinterpret_cast<SingleRowPredictor*>(fastConfig_handle);
  single_row_predictor->PredictCSR(indptr, indptr_type, indices, data, out_result, out_len);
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
  OMP_SET_NUM_THREADS(config.num_threads);
  int ncol = static_cast<int>(ncol_ptr - 1);
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_BoosterPredictForCSC");
  ref_booster->PredictCSC(start_iteration, num_iteration, predict_type,
                          CheckedRowCount(num_row, "FLC_BoosterPredictForCSC"), ncol,
                          col_ptr, col_ptr_type, indices, data, data_type, config, out_result, out_len);
  API_END();
}

int FLC_BoosterValidateFeatureNames(BoosterHandle handle,
                                     const char** data_names,
                                     int data_num_features) {
  API_BEGIN();
  int booster_num_features = 0;
  size_t out_buffer_len = 0;
  // the nested calls record their own error message; pass the failure on
  if (FLC_BoosterGetFeatureNames(handle, 0, &booster_num_features, 0, &out_buffer_len, nullptr) != 0) {
    return -1;
  }
  if (booster_num_features != data_num_features) {
    Log::Fatal("Model was trained on %d features, but got %d input features to predict.", booster_num_features, data_num_features);
  }
  std::vector<std::vector<char>> tmp_names(booster_num_features, std::vector<char>(out_buffer_len));
  std::vector<char*> booster_names = Vector2Ptr(&tmp_names);
  if (FLC_BoosterGetFeatureNames(handle, data_num_features, &booster_num_features, out_buffer_len, &out_buffer_len,
                                 booster_names.data()) != 0) {
    return -1;
  }
  for (int i = 0; i < booster_num_features; ++i) {
    // training stored "a b" as "a_b" (Dataset::set_feature_names): the frame it was trained on must still validate
    if (Dataset::StoredFeatureName(data_names[i]) != booster_names[i]) {
      Log::Fatal("Expected '%s' at position %d but found '%s'", booster_names[i], i, data_names[i]);
    }
  }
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
  OMP_SET_NUM_THREADS(config.num_threads);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictDenseMat(start_iteration, num_iteration, predict_type, data, data_type,
                               nrow, ncol, is_row_major, config, out_result, out_len);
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
  OMP_SET_NUM_THREADS(config.num_threads);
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
  OMP_SET_NUM_THREADS(config.num_threads);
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
#endif  // USE_CUDA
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
  OMP_SET_NUM_THREADS(config.num_threads);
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

  OMP_SET_NUM_THREADS(single_row_predictor->config.num_threads);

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

  OMP_SET_NUM_THREADS(fast_predictor->config.num_threads);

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
  OMP_SET_NUM_THREADS(config.num_threads);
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
  OMP_SET_NUM_THREADS(config.num_threads);

  // Validate row count first, then extract validated column types and direct per-chunk descriptors.
  const int32_t total_rows = CheckedRowCount(chunked_array.get_length(), "FLC_BoosterPredictForArrow");
  std::vector<ArrowType> col_types;
  std::vector<ArrowChunkedArray::StructChunk> chunks;
  chunked_array.ExtractStructChunks(&col_types, &chunks);

  // Run direct columnar chunk-tiled prediction
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->PredictArrow(start_iteration,
                            num_iteration,
                            predict_type,
                            total_rows,
                            col_types,
                            chunks,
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
  OMP_SET_NUM_THREADS(config.num_threads);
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

int FLC_BoosterSaveModel(BoosterHandle handle,
                          int start_iteration,
                          int num_iteration,
                          int feature_importance_type,
                          const char* filename) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SaveModelToFile(start_iteration, num_iteration,
                               feature_importance_type, filename);
  API_END();
}

int FLC_BoosterSaveModelToString(BoosterHandle handle,
                                  int start_iteration,
                                  int num_iteration,
                                  int feature_importance_type,
                                  int64_t buffer_len,
                                  int64_t* out_len,
                                  char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToString(
      start_iteration, num_iteration, feature_importance_type);
  *out_len = static_cast<int64_t>(model.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, model.c_str(), *out_len);
  }
  API_END();
}

int FLC_BoosterSaveModelToBinary(BoosterHandle handle,
                                 int start_iteration,
                                 int num_iteration,
                                 int feature_importance_type,
                                 int with_stats,
                                 int with_diagnostics,
                                 int f32_leaves,
                                 int compress_level,
                                 int64_t buffer_len,
                                 int64_t* out_len,
                                 char* out_buf) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToBinary(
      start_iteration, num_iteration, feature_importance_type,
      with_stats != 0, with_diagnostics != 0, f32_leaves != 0, compress_level);
  // binary payload: the length is exact, no NUL terminator
  *out_len = static_cast<int64_t>(model.size());
  if (*out_len <= buffer_len) {
    std::memcpy(out_buf, model.data(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_BoosterSaveModelToBinaryOwned(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      int feature_importance_type,
                                      int with_stats,
                                      int with_diagnostics,
                                      int f32_leaves,
                                      int compress_level,
                                      int64_t* out_len,
                                      char** out_buf) {
  API_BEGIN();
  *out_len = 0;
  *out_buf = nullptr;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToBinary(
      start_iteration, num_iteration, feature_importance_type,
      with_stats != 0, with_diagnostics != 0, f32_leaves != 0, compress_level);
  std::unique_ptr<char[]> owned(new char[model.size()]);
  if (!model.empty()) {
    std::memcpy(owned.get(), model.data(), model.size());
  }
  *out_len = static_cast<int64_t>(model.size());
  *out_buf = owned.release();
  API_END();
}

void FLC_FreeOwnedBuffer(char* buffer) {
  delete[] buffer;
}

int FLC_BoosterCreateFromBinary(const char* buf,
                                int64_t len,
                                int* out_num_iterations,
                                BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromBinary(buf, static_cast<size_t>(len));
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

namespace {

const std::vector<std::string>* BuildFeatureNameOverride(
    const char** feature_names,
    int num_feature_names,
    std::vector<std::string>* storage) {
  if (num_feature_names < 0) {
    return nullptr;
  }
  storage->clear();
  storage->reserve(static_cast<size_t>(num_feature_names));
  if (num_feature_names > 0 && feature_names == nullptr) {
    throw std::invalid_argument("feature_names cannot be null when num_feature_names > 0");
  }
  for (int i = 0; i < num_feature_names; ++i) {
    if (feature_names[i] == nullptr) {
      throw std::invalid_argument("feature names must be non-empty and contain no whitespace");
    }
    storage->emplace_back(feature_names[i]);
  }
  return storage;
}

struct OwnedByteBuffer {
  std::unique_ptr<char[]> owned;
  std::vector<char> fallback;
  const char* data = nullptr;
  size_t size = 0;
};

OwnedByteBuffer ReadModelJsonFile(const char* filename) {
  if (filename == nullptr || filename[0] == '\0') {
    throw std::invalid_argument("model filename cannot be empty");
  }
  auto reader = Falcata::VirtualFileReader::Make(filename);
  if (!reader->Init()) {
    throw std::runtime_error(std::string("Could not open model file ") + filename);
  }
  OwnedByteBuffer buf;
  // Fast uninitialized single-buffer direct read when local file size is known.
  {
    std::ifstream probe(filename, std::ios::binary | std::ios::ate);
    if (probe.good()) {
      const auto pos = probe.tellg();
      if (pos > 0) {
        const size_t expected = static_cast<size_t>(pos);
        buf.owned.reset(new char[expected]);
        size_t total = 0;
        while (total < expected) {
          const size_t got = reader->Read(buf.owned.get() + total, expected - total);
          if (got == 0) {
            break;
          }
          total += got;
        }
        // Check if the file grew concurrently beyond `expected`.
        char extra_probe[4096];
        const size_t extra_got = (total == expected) ? reader->Read(extra_probe, sizeof(extra_probe)) : 0;
        if (extra_got == 0) {
          buf.data = buf.owned.get();
          buf.size = total;
          return buf;
        }
        buf.fallback.reserve(total + extra_got + 65536);
        buf.fallback.insert(buf.fallback.end(), buf.owned.get(), buf.owned.get() + total);
        buf.fallback.insert(buf.fallback.end(), extra_probe, extra_probe + extra_got);
        buf.owned.reset();
        std::vector<char> chunk(4 * 1024 * 1024);
        size_t got = 0;
        while ((got = reader->Read(chunk.data(), chunk.size())) > 0) {
          buf.fallback.insert(buf.fallback.end(), chunk.data(), chunk.data() + got);
        }
        buf.data = buf.fallback.data();
        buf.size = buf.fallback.size();
        return buf;
      }
    }
  }
  std::vector<char> chunk(4 * 1024 * 1024);
  size_t got = 0;
  while ((got = reader->Read(chunk.data(), chunk.size())) > 0) {
    buf.fallback.insert(buf.fallback.end(), chunk.data(), chunk.data() + got);
  }
  buf.data = buf.fallback.data();
  buf.size = buf.fallback.size();
  return buf;
}

}  // namespace

int FLC_BoosterCreateFromXGBoostJson(const char* json_str,
                                     int64_t json_len,
                                     const char** feature_names,
                                     int num_feature_names,
                                     int* out_num_iterations,
                                     BoosterHandle* out) {
  API_BEGIN();
  if (json_len < 0) {
    throw std::invalid_argument("XGBoost JSON length cannot be negative");
  }
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromXGBoostJson(json_str, static_cast<size_t>(json_len), names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromXGBoostFile(const char* filename,
                                     const char** feature_names,
                                     int num_feature_names,
                                     int* out_num_iterations,
                                     BoosterHandle* out) {
  API_BEGIN();
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  const OwnedByteBuffer content = ReadModelJsonFile(filename);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromXGBoostJson(content.data, content.size, names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromCatBoostJson(const char* json_str,
                                      int64_t json_len,
                                      const char** feature_names,
                                      int num_feature_names,
                                      int* out_num_iterations,
                                      BoosterHandle* out) {
  API_BEGIN();
  if (json_len < 0) {
    throw std::invalid_argument("CatBoost JSON length cannot be negative");
  }
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromCatBoostJson(json_str, static_cast<size_t>(json_len), names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromCatBoostFile(const char* filename,
                                      const char** feature_names,
                                      int num_feature_names,
                                      int* out_num_iterations,
                                      BoosterHandle* out) {
  API_BEGIN();
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  const OwnedByteBuffer content = ReadModelJsonFile(filename);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromCatBoostJson(content.data, content.size, names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterDumpModel(BoosterHandle handle,
                          int start_iteration,
                          int num_iteration,
                          int feature_importance_type,
                          int64_t buffer_len,
                          int64_t* out_len,
                          char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->DumpModel(start_iteration, num_iteration,
                                             feature_importance_type);
  *out_len = static_cast<int64_t>(model.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, model.c_str(), *out_len);
  }
  API_END();
}

int FLC_BoosterGetTreesToDataFrameSizes(BoosterHandle handle,
                                        int start_iteration,
                                        int num_iteration,
                                        int64_t* out_num_nodes,
                                        int64_t* out_node_index_buf_len,
                                        int64_t* out_cat_threshold_buf_len) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_num_nodes);
  CHECK_NOTNULL(out_node_index_buf_len);
  CHECK_NOTNULL(out_cat_threshold_buf_len);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->GetTreesToDataFrameSizes(
      start_iteration, num_iteration,
      out_num_nodes, out_node_index_buf_len, out_cat_threshold_buf_len);
  API_END();
}

int FLC_BoosterTreesToDataFrame(BoosterHandle handle,
                                int start_iteration,
                                int num_iteration,
                                int64_t num_nodes,
                                int64_t node_index_buf_len,
                                int64_t cat_threshold_buf_len,
                                int64_t* out_tree_index,
                                int64_t* out_node_depth,
                                int64_t* out_node_index_offsets,
                                char* out_node_index_buf,
                                int32_t* out_left_child_row,
                                int32_t* out_right_child_row,
                                int32_t* out_parent_row,
                                int32_t* out_split_feature,
                                double* out_split_gain,
                                double* out_threshold,
                                int64_t* out_cat_threshold_offsets,
                                char* out_cat_threshold_buf,
                                int8_t* out_decision_type,
                                int8_t* out_missing_direction,
                                int8_t* out_missing_type,
                                double* out_value,
                                double* out_weight,
                                int64_t* out_count,
                                uint32_t* out_flags) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  static_assert(C_API_TREES_DF_FLAG_HAS_SPLIT == Falcata::kTreeDataFrameFlagHasSplit,
                "C API flag mismatch: HAS_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE == Falcata::kTreeDataFrameFlagHasSingleNodeTree,
                "C API flag mismatch: HAS_SINGLE_NODE_TREE");
  static_assert(C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT == Falcata::kTreeDataFrameFlagHasNumericSplit,
                "C API flag mismatch: HAS_NUMERIC_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT == Falcata::kTreeDataFrameFlagHasCategoricalSplit,
                "C API flag mismatch: HAS_CATEGORICAL_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT == Falcata::kTreeDataFrameFlagAllWeightsInt,
                "C API flag mismatch: ALL_WEIGHTS_INT");
  static_assert(C_API_TREES_DF_FLAG_ALL_VALUES_INT == Falcata::kTreeDataFrameFlagAllValuesInt,
                "C API flag mismatch: ALL_VALUES_INT");
  Falcata::TreeDataFrameBuffers bufs;
  bufs.tree_index = out_tree_index;
  bufs.node_depth = out_node_depth;
  bufs.node_index_offsets = out_node_index_offsets;
  bufs.node_index_buf = out_node_index_buf;
  bufs.left_child_row = out_left_child_row;
  bufs.right_child_row = out_right_child_row;
  bufs.parent_row = out_parent_row;
  bufs.split_feature = out_split_feature;
  bufs.split_gain = out_split_gain;
  bufs.threshold = out_threshold;
  bufs.cat_threshold_offsets = out_cat_threshold_offsets;
  bufs.cat_threshold_buf = out_cat_threshold_buf;
  bufs.decision_type = out_decision_type;
  bufs.missing_direction = out_missing_direction;
  bufs.missing_type = out_missing_type;
  bufs.value = out_value;
  bufs.weight = out_weight;
  bufs.count = out_count;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TreesToDataFrame(
      start_iteration, num_iteration,
      num_nodes, node_index_buf_len, cat_threshold_buf_len,
      bufs, out_flags);
  API_END();
}

int FLC_BoosterGetLeafValue(BoosterHandle handle,
                             int tree_idx,
                             int leaf_idx,
                             double* out_val) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_val = static_cast<double>(ref_booster->GetLeafValue(tree_idx, leaf_idx));
  API_END();
}

int FLC_BoosterSetLeafValue(BoosterHandle handle,
                             int tree_idx,
                             int leaf_idx,
                             double val) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SetLeafValue(tree_idx, leaf_idx, val);
  API_END();
}

int FLC_BoosterFeatureImportance(BoosterHandle handle,
                                  int num_iteration,
                                  int importance_type,
                                  double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<double> feature_importances = ref_booster->FeatureImportance(num_iteration, importance_type);
  for (size_t i = 0; i < feature_importances.size(); ++i) {
    (out_results)[i] = feature_importances[i];
  }
  API_END();
}

int FLC_BoosterGetUpperBoundValue(BoosterHandle handle,
                                   double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  double max_value = ref_booster->UpperBoundValue();
  *out_results = max_value;
  API_END();
}

int FLC_BoosterGetLowerBoundValue(BoosterHandle handle,
                                   double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  double min_value = ref_booster->LowerBoundValue();
  *out_results = min_value;
  API_END();
}

int FLC_NetworkInit(const char* machines,
                     int local_listen_port,
                     int listen_time_out,
                     int num_machines) {
  API_BEGIN();
  Config config;
  config.machines = RemoveQuotationSymbol(std::string(machines));
  config.local_listen_port = local_listen_port;
  config.num_machines = num_machines;
  config.time_out = listen_time_out;
  if (num_machines > 1) {
    Network::Init(config);
  }
  API_END();
}

int FLC_NetworkFree() {
  API_BEGIN();
  Network::Dispose();
  API_END();
}

int FLC_NetworkInitWithFunctions(int num_machines, int rank,
                                  void* reduce_scatter_ext_fun,
                                  void* allgather_ext_fun) {
  API_BEGIN();
  if (num_machines > 1) {
    Network::Init(num_machines, rank, (ReduceScatterFunction)reduce_scatter_ext_fun, (AllgatherFunction)allgather_ext_fun);
  }
  API_END();
}

int FLC_SetMaxThreads(int num_threads) {
  API_BEGIN();
  if (num_threads <= 0) {
    FLC_MAX_NUM_THREADS = -1;
  } else {
    FLC_MAX_NUM_THREADS = num_threads;
  }
  API_END();
}

int FLC_GetMaxThreads(int* out) {
  API_BEGIN();
  *out = FLC_MAX_NUM_THREADS;
  API_END();
}

int FLC_ObliqueTransform(const void* data,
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
  API_BEGIN();
  Falcata::ObliqueTransform(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                            proj_offsets, proj_cols, proj_weights, center, scale,
                            copy_orig, out_dtype, out, num_threads);
  API_END();
}


// ---- start of some help functions


template<typename T, bool IS_FLOAT16 = false>
std::function<std::vector<double>(int row_idx)>
RowFunctionFromDenseMatrix_helper(const void* data, int num_row, int num_col, int is_row_major) {
  const T* data_ptr = reinterpret_cast<const T*>(data);
  if (is_row_major) {
    return [=] (int row_idx) {
      std::vector<double> ret(num_col);
      auto tmp_ptr = data_ptr + static_cast<size_t>(num_col) * row_idx;
      for (int i = 0; i < num_col; ++i) {
        ret[i] = IS_FLOAT16 ? static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(*(tmp_ptr + i))))
                            : static_cast<double>(*(tmp_ptr + i));
      }
      return ret;
    };
  } else {
    return [=] (int row_idx) {
      std::vector<double> ret(num_col);
      for (int i = 0; i < num_col; ++i) {
        const T value = *(data_ptr + static_cast<size_t>(num_row) * i + row_idx);
        ret[i] = IS_FLOAT16 ? static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(value)))
                            : static_cast<double>(value);
      }
      return ret;
    };
  }
}

std::function<std::vector<double>(int row_idx)>
RowFunctionFromDenseMatrix(const void* data, int num_row, int num_col, int data_type, int is_row_major) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    return RowFunctionFromDenseMatrix_helper<float>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    return RowFunctionFromDenseMatrix_helper<double>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_INT8) {
    return RowFunctionFromDenseMatrix_helper<int8_t>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_INT16) {
    return RowFunctionFromDenseMatrix_helper<int16_t>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_UINT8) {
    return RowFunctionFromDenseMatrix_helper<uint8_t>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_UINT16) {
    return RowFunctionFromDenseMatrix_helper<uint16_t>(data, num_row, num_col, is_row_major);
  } else if (data_type == C_API_DTYPE_FLOAT16) {
    return RowFunctionFromDenseMatrix_helper<uint16_t, true>(data, num_row, num_col, is_row_major);
  }
  Log::Fatal("Unknown data type in RowFunctionFromDenseMatrix");
  return nullptr;
}

// Column-parallel bin-mapper sampler for dense small-int matrices. Produces exactly
// what the row-function sampling loop would: ints are never NaN and pass the
// kZeroThreshold check iff nonzero, and per-column appends stay in sample order.
// For halves every value except +-0 passes: NaNs via isnan and the rest via the
// kZeroThreshold check (the smallest half subnormal is ~6e-8 >> kZeroThreshold).
template <typename T, bool IS_FLOAT16>
void SampleDenseSmallInt(const void** data, const std::vector<int32_t>& sample_indices,
                         const int32_t* nrow, int32_t ncol, const int* is_row_major,
                         std::vector<std::vector<double>>* sample_values,
                         std::vector<std::vector<int>>* sample_idx) {
  const size_t n = sample_indices.size();
  if (n == 0 || ncol == 0) {
    return;
  }
  std::vector<int> mat_of(n);
  std::vector<int32_t> row_of(n);
  int offset = 0;
  int j = 0;
  bool contiguous_single_row_major = true;
  bool all_row_major = true;
  bool all_col_major = true;
  for (size_t i = 0; i < n; ++i) {
    auto idx = sample_indices[i];
    while ((idx - offset) >= nrow[j]) {
      offset += nrow[j];
      ++j;
    }
    mat_of[i] = j;
    row_of[i] = idx - offset;
    if (is_row_major[j]) {
      all_col_major = false;
    } else {
      all_row_major = false;
    }
    if (j != mat_of[0] || row_of[i] != static_cast<int32_t>(i)) {
      contiguous_single_row_major = false;
    }
  }
  contiguous_single_row_major = contiguous_single_row_major && all_row_major;
  std::unique_ptr<T[]> gathered;
  const T* row_major_src = nullptr;
  if (all_row_major) {
    if (contiguous_single_row_major) {
      row_major_src = reinterpret_cast<const T*>(data[mat_of[0]]);
    } else {
      gathered.reset(new T[n * static_cast<size_t>(ncol)]);
      const int64_t n_signed = static_cast<int64_t>(n);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int64_t i = 0; i < n_signed; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        std::memcpy(gathered.get() + static_cast<size_t>(i) * ncol,
                    mat + static_cast<size_t>(row_of[i]) * ncol,
                    sizeof(T) * ncol);
      }
      row_major_src = gathered.get();
    }
  }
  const int num_col_blocks = OMP_NUM_THREADS();
  constexpr int kColTile = 128;
  #pragma omp parallel for num_threads(num_col_blocks) schedule(static, 1)
  for (int block = 0; block < num_col_blocks; ++block) {
    const int col_lo = static_cast<int>(static_cast<int64_t>(ncol) * block / num_col_blocks);
    const int col_hi = static_cast<int>(static_cast<int64_t>(ncol) * (block + 1) / num_col_blocks);
    if (all_row_major) {
      for (int c0 = col_lo; c0 < col_hi; c0 += kColTile) {
        const int tile_w = std::min(kColTile, col_hi - c0);
        int counts[kColTile] = {0};
        for (size_t i = 0; i < n; ++i) {
          const T* row_ptr = row_major_src + i * static_cast<size_t>(ncol) + c0;
          for (int t = 0; t < tile_w; ++t) {
            const T value = row_ptr[t];
            if (IS_FLOAT16 ? ((static_cast<uint16_t>(value) & 0x7FFF) != 0) : (value != 0)) {
              ++counts[t];
            }
          }
        }
        double* vptr[kColTile];
        int* iptr[kColTile];
        for (int t = 0; t < tile_w; ++t) {
          (*sample_values)[c0 + t].resize(counts[t]);
          (*sample_idx)[c0 + t].resize(counts[t]);
          vptr[t] = (*sample_values)[c0 + t].data();
          iptr[t] = (*sample_idx)[c0 + t].data();
        }
        for (size_t i = 0; i < n; ++i) {
          const T* row_ptr = row_major_src + i * static_cast<size_t>(ncol) + c0;
          const int ii = static_cast<int>(i);
          for (int t = 0; t < tile_w; ++t) {
            const T value = row_ptr[t];
            if (IS_FLOAT16) {
              if ((static_cast<uint16_t>(value) & 0x7FFF) != 0) {
                *vptr[t]++ = static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(value)));
                *iptr[t]++ = ii;
              }
            } else if (value != 0) {
              *vptr[t]++ = static_cast<double>(value);
              *iptr[t]++ = ii;
            }
          }
        }
      }
    } else if (all_col_major) {
      // Column-outer loop gives sequential reads along each column.
      for (int col = col_lo; col < col_hi; ++col) {
        int cnt = 0;
        for (size_t i = 0; i < n; ++i) {
          const int m = mat_of[i];
          const T* col_ptr = reinterpret_cast<const T*>(data[m]) +
                             static_cast<size_t>(nrow[m]) * col;
          const T value = col_ptr[row_of[i]];
          if (IS_FLOAT16 ? ((static_cast<uint16_t>(value) & 0x7FFF) != 0) : (value != 0)) {
            ++cnt;
          }
        }
        (*sample_values)[col].resize(cnt);
        (*sample_idx)[col].resize(cnt);
        double* vp = (*sample_values)[col].data();
        int* ip = (*sample_idx)[col].data();
        for (size_t i = 0; i < n; ++i) {
          const int m = mat_of[i];
          const T* col_ptr = reinterpret_cast<const T*>(data[m]) +
                             static_cast<size_t>(nrow[m]) * col;
          const T value = col_ptr[row_of[i]];
          if (IS_FLOAT16) {
            if ((static_cast<uint16_t>(value) & 0x7FFF) != 0) {
              *vp++ = static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(value)));
              *ip++ = static_cast<int>(i);
            }
          } else if (value != 0) {
            *vp++ = static_cast<double>(value);
            *ip++ = static_cast<int>(i);
          }
        }
      }
    } else {
      // Mixed row-major and column-major matrices across chunks.
      std::vector<int> counts(col_hi - col_lo, 0);
      for (size_t i = 0; i < n; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        const size_t r = static_cast<size_t>(row_of[i]);
        const bool rm = is_row_major[mat_of[i]] != 0;
        const size_t nr = static_cast<size_t>(nrow[mat_of[i]]);
        for (int col = col_lo; col < col_hi; ++col) {
          const T value = rm ? mat[r * ncol + col] : mat[nr * col + r];
          if (IS_FLOAT16 ? ((static_cast<uint16_t>(value) & 0x7FFF) != 0) : (value != 0)) {
            ++counts[col - col_lo];
          }
        }
      }
      for (int col = col_lo; col < col_hi; ++col) {
        (*sample_values)[col].reserve(counts[col - col_lo]);
        (*sample_idx)[col].reserve(counts[col - col_lo]);
      }
      for (size_t i = 0; i < n; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        const size_t r = static_cast<size_t>(row_of[i]);
        const bool rm = is_row_major[mat_of[i]] != 0;
        const size_t nr = static_cast<size_t>(nrow[mat_of[i]]);
        for (int col = col_lo; col < col_hi; ++col) {
          const T value = rm ? mat[r * ncol + col] : mat[nr * col + r];
          if (IS_FLOAT16) {
            if ((static_cast<uint16_t>(value) & 0x7FFF) != 0) {
              (*sample_values)[col].emplace_back(
                  static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(value))));
              (*sample_idx)[col].emplace_back(static_cast<int>(i));
            }
          } else if (value != 0) {
            (*sample_values)[col].emplace_back(static_cast<double>(value));
            (*sample_idx)[col].emplace_back(static_cast<int>(i));
          }
        }
      }
    }
  }
}

// column-block parallel float/double sampling; produces exactly the
// per-column value/index sequences of the sequential per-row loop
template <typename T>
void SampleDenseFloat(const void** data, const std::vector<int32_t>& sample_indices,
                      const int32_t* nrow, int32_t ncol, const int* is_row_major,
                      std::vector<std::vector<double>>* sample_values,
                      std::vector<std::vector<int>>* sample_idx) {
  const size_t n = sample_indices.size();
  if (n == 0 || ncol == 0) {
    return;
  }
  std::vector<int> mat_of(n);
  std::vector<int32_t> row_of(n);
  int offset = 0;
  int j = 0;
  bool contiguous_single_row_major = true;
  bool all_row_major = true;
  bool all_col_major = true;
  for (size_t i = 0; i < n; ++i) {
    auto idx = sample_indices[i];
    while ((idx - offset) >= nrow[j]) {
      offset += nrow[j];
      ++j;
    }
    mat_of[i] = j;
    row_of[i] = idx - offset;
    if (is_row_major[j]) {
      all_col_major = false;
    } else {
      all_row_major = false;
    }
    if (j != mat_of[0] || row_of[i] != static_cast<int32_t>(i)) {
      contiguous_single_row_major = false;
    }
  }
  contiguous_single_row_major = contiguous_single_row_major && all_row_major;
  std::unique_ptr<T[]> gathered;
  const T* row_major_src = nullptr;
  if (all_row_major) {
    if (contiguous_single_row_major) {
      row_major_src = reinterpret_cast<const T*>(data[mat_of[0]]);
    } else {
      gathered.reset(new T[n * static_cast<size_t>(ncol)]);
      const int64_t n_signed = static_cast<int64_t>(n);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int64_t i = 0; i < n_signed; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        std::memcpy(gathered.get() + static_cast<size_t>(i) * ncol,
                    mat + static_cast<size_t>(row_of[i]) * ncol,
                    sizeof(T) * ncol);
      }
      row_major_src = gathered.get();
    }
  }
  const int num_col_blocks = OMP_NUM_THREADS();
  constexpr int kColTile = 128;
  #pragma omp parallel for num_threads(num_col_blocks) schedule(static, 1)
  for (int block = 0; block < num_col_blocks; ++block) {
    const int col_lo = static_cast<int>(static_cast<int64_t>(ncol) * block / num_col_blocks);
    const int col_hi = static_cast<int>(static_cast<int64_t>(ncol) * (block + 1) / num_col_blocks);
    if (all_row_major) {
      for (int c0 = col_lo; c0 < col_hi; c0 += kColTile) {
        const int tile_w = std::min(kColTile, col_hi - c0);
        int counts[kColTile] = {0};
        for (size_t i = 0; i < n; ++i) {
          const T* row_ptr = row_major_src + i * static_cast<size_t>(ncol) + c0;
          for (int t = 0; t < tile_w; ++t) {
            const double value = static_cast<double>(row_ptr[t]);
            if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
              ++counts[t];
            }
          }
        }
        double* vptr[kColTile];
        int* iptr[kColTile];
        for (int t = 0; t < tile_w; ++t) {
          (*sample_values)[c0 + t].resize(counts[t]);
          (*sample_idx)[c0 + t].resize(counts[t]);
          vptr[t] = (*sample_values)[c0 + t].data();
          iptr[t] = (*sample_idx)[c0 + t].data();
        }
        for (size_t i = 0; i < n; ++i) {
          const T* row_ptr = row_major_src + i * static_cast<size_t>(ncol) + c0;
          const int ii = static_cast<int>(i);
          for (int t = 0; t < tile_w; ++t) {
            const double value = static_cast<double>(row_ptr[t]);
            if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
              *vptr[t]++ = value;
              *iptr[t]++ = ii;
            }
          }
        }
      }
    } else if (all_col_major) {
      for (int col = col_lo; col < col_hi; ++col) {
        int cnt = 0;
        for (size_t i = 0; i < n; ++i) {
          const int m = mat_of[i];
          const T* col_ptr = reinterpret_cast<const T*>(data[m]) +
                             static_cast<size_t>(nrow[m]) * col;
          const double value = static_cast<double>(col_ptr[row_of[i]]);
          if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
            ++cnt;
          }
        }
        (*sample_values)[col].resize(cnt);
        (*sample_idx)[col].resize(cnt);
        double* vp = (*sample_values)[col].data();
        int* ip = (*sample_idx)[col].data();
        for (size_t i = 0; i < n; ++i) {
          const int m = mat_of[i];
          const T* col_ptr = reinterpret_cast<const T*>(data[m]) +
                             static_cast<size_t>(nrow[m]) * col;
          const double value = static_cast<double>(col_ptr[row_of[i]]);
          if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
            *vp++ = value;
            *ip++ = static_cast<int>(i);
          }
        }
      }
    } else {
      std::vector<int> counts(col_hi - col_lo, 0);
      for (size_t i = 0; i < n; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        const size_t r = static_cast<size_t>(row_of[i]);
        const bool rm = is_row_major[mat_of[i]] != 0;
        const size_t nr = static_cast<size_t>(nrow[mat_of[i]]);
        for (int col = col_lo; col < col_hi; ++col) {
          const double value = static_cast<double>(rm ? mat[r * ncol + col] : mat[nr * col + r]);
          if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
            ++counts[col - col_lo];
          }
        }
      }
      for (int col = col_lo; col < col_hi; ++col) {
        (*sample_values)[col].reserve(counts[col - col_lo]);
        (*sample_idx)[col].reserve(counts[col - col_lo]);
      }
      for (size_t i = 0; i < n; ++i) {
        const T* mat = reinterpret_cast<const T*>(data[mat_of[i]]);
        const size_t r = static_cast<size_t>(row_of[i]);
        const bool rm = is_row_major[mat_of[i]] != 0;
        const size_t nr = static_cast<size_t>(nrow[mat_of[i]]);
        for (int col = col_lo; col < col_hi; ++col) {
          const double value = static_cast<double>(rm ? mat[r * ncol + col] : mat[nr * col + r]);
          if (std::fabs(value) > kZeroThreshold || std::isnan(value)) {
            (*sample_values)[col].emplace_back(value);
            (*sample_idx)[col].emplace_back(static_cast<int>(i));
          }
        }
      }
    }
  }
}

template<typename T, typename T1, typename T2>
std::function<std::vector<std::pair<int, double>>(T idx)>
RowFunctionFromCSR_helper(const void* indptr, const int32_t* indices, const void* data) {
  const T1* data_ptr = reinterpret_cast<const T1*>(data);
  const T2* ptr_indptr = reinterpret_cast<const T2*>(indptr);
  return [=] (T idx) {
    std::vector<std::pair<int, double>> ret;
    int64_t start = ptr_indptr[idx];
    int64_t end = ptr_indptr[idx + 1];
    if (end - start > 0)  {
      ret.reserve(end - start);
    }
    for (int64_t i = start; i < end; ++i) {
      ret.emplace_back(indices[i], data_ptr[i]);
    }
    return ret;
  };
}

template<typename T>
std::function<std::vector<std::pair<int, double>>(T idx)>
RowFunctionFromCSR(const void* indptr, int indptr_type, const int32_t* indices, const void* data, int data_type, int64_t , int64_t ) {
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (indptr_type == C_API_DTYPE_INT32) {
     return RowFunctionFromCSR_helper<T, float, int32_t>(indptr, indices, data);
    } else if (indptr_type == C_API_DTYPE_INT64) {
     return RowFunctionFromCSR_helper<T, float, int64_t>(indptr, indices, data);
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (indptr_type == C_API_DTYPE_INT32) {
     return RowFunctionFromCSR_helper<T, double, int32_t>(indptr, indices, data);
    } else if (indptr_type == C_API_DTYPE_INT64) {
     return RowFunctionFromCSR_helper<T, double, int64_t>(indptr, indices, data);
    }
  }
  Log::Fatal("Unknown data type in RowFunctionFromCSR");
  return nullptr;
}



template <typename T1, typename T2>
std::function<std::pair<int, double>(int idx)> IterateFunctionFromCSC_helper(const void* col_ptr, const int32_t* indices, const void* data, int col_idx) {
  const T1* data_ptr = reinterpret_cast<const T1*>(data);
  const T2* ptr_col_ptr = reinterpret_cast<const T2*>(col_ptr);
  int64_t start = ptr_col_ptr[col_idx];
  int64_t end = ptr_col_ptr[col_idx + 1];
  return [=] (int offset) {
    int64_t i = static_cast<int64_t>(start + offset);
    if (i >= end) {
      return std::make_pair(-1, 0.0);
    }
    int idx = static_cast<int>(indices[i]);
    double val = static_cast<double>(data_ptr[i]);
    return std::make_pair(idx, val);
  };
}

std::function<std::pair<int, double>(int idx)>
IterateFunctionFromCSC(const void* col_ptr, int col_ptr_type, const int32_t* indices, const void* data, int data_type, int64_t ncol_ptr, int64_t , int col_idx) {
  // ptr[col_idx + 1] is read below, so col_idx must leave room for it
  CHECK(col_idx >= 0 && col_idx < ncol_ptr - 1);
  if (data_type == C_API_DTYPE_FLOAT32) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      return IterateFunctionFromCSC_helper<float, int32_t>(col_ptr, indices, data, col_idx);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      return IterateFunctionFromCSC_helper<float, int64_t>(col_ptr, indices, data, col_idx);
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    if (col_ptr_type == C_API_DTYPE_INT32) {
      return IterateFunctionFromCSC_helper<double, int32_t>(col_ptr, indices, data, col_idx);
    } else if (col_ptr_type == C_API_DTYPE_INT64) {
      return IterateFunctionFromCSC_helper<double, int64_t>(col_ptr, indices, data, col_idx);
    }
  }
  Log::Fatal("Unknown data type in CSC matrix");
  return nullptr;
}

CSC_RowIterator::CSC_RowIterator(const void* col_ptr, int col_ptr_type, const int32_t* indices,
                                 const void* data, int data_type, int64_t ncol_ptr, int64_t nelem, int col_idx) {
  iter_fun_ = IterateFunctionFromCSC(col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nelem, col_idx);
}

std::pair<int, double> CSC_RowIterator::NextNonZero() {
  if (!is_end_) {
    auto ret = iter_fun_(nonzero_idx_);
    ++nonzero_idx_;
    if (ret.first < 0) {
      is_end_ = true;
    }
    return ret;
  } else {
    return std::make_pair(-1, 0.0);
  }
}
