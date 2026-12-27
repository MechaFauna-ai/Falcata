/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_C_API_INTERNAL_HPP_
#define FALCATA_SRC_C_API_INTERNAL_HPP_

#include <Falcata/c_api.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/yamc/alternate_shared_mutex.hpp>
#include <Falcata/utils/yamc/yamc_shared_lock.hpp>

#include "c_api_csc_row_iterator.hpp"

namespace Falcata {

struct Config;
class Dataset;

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

const int PREDICTOR_TYPES = 5;
static_assert(PREDICTOR_TYPES == C_API_PREDICT_INTERACTIONS + 1,
              "PREDICTOR_TYPES must cover all C_API_PREDICT_* values");

inline int64_t CheckedMulI64(int64_t a, int64_t b, const char* what) {
  if (a < 0 || b < 0) {
    Log::Fatal("%s: negative count (%" PRId64 " * %" PRId64 ")", what, a, b);
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    Log::Fatal("%s: element count overflow (%" PRId64 " * %" PRId64 ")", what, a, b);
  }
  return a * b;
}


// predict_type selects the kind of output and so its length (FLC_BoosterCalcNumPredict): an unknown value used to
// predict as C_API_PREDICT_NORMAL silently
inline void CheckPredictType(int predict_type) {
  if (predict_type != C_API_PREDICT_NORMAL && predict_type != C_API_PREDICT_RAW_SCORE &&
      predict_type != C_API_PREDICT_LEAF_INDEX && predict_type != C_API_PREDICT_CONTRIB &&
      predict_type != C_API_PREDICT_INTERACTIONS) {
    Log::Fatal("Unknown predict_type %d (expected C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE, "
               "C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB or C_API_PREDICT_INTERACTIONS)", predict_type);
  }
}

inline void CheckCSRDataTypes(int indptr_type, int data_type, const char* err_msg) {
  if ((data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) ||
      (indptr_type != C_API_DTYPE_INT32 && indptr_type != C_API_DTYPE_INT64)) {
    Log::Fatal("%s", err_msg);
  }
}

// Dataset rows and the prediction row loops are 32-bit (data_size_t / int):
// reject larger counts instead of letting them wrap.
inline int32_t CheckedRowCount(int64_t nrow, const char* what) {
  if (nrow < 0 || nrow > static_cast<int64_t>(INT32_MAX)) {
    Log::Fatal("%s: %s rows is outside the supported range [0, INT32_MAX]", what,
               std::to_string(nrow).c_str());
  }
  return static_cast<int32_t>(nrow);
}

void CheckDatasetFinished(const Dataset* dataset, const char* what);

void CheckDatasetResetConfig(const Config& old_config,
                             const std::unordered_map<std::string, std::string>& new_param);

void ValidateCompressedPtrs(const void* ptr, int ptr_type, const int32_t* indices,
                            const void* data, int64_t nptr, int64_t nelem, const char* what,
                            bool allow_base_offset = false);

void CheckCSCRowIndicesSorted(const void* col_ptr, int col_ptr_type, const int32_t* indices,
                              int64_t ncol_ptr, int64_t nelem, const char* what);

void BuildCSCColumnIterators(std::vector<CSC_RowIterator>* iterators, const void* col_ptr, int col_ptr_type,
                             const int32_t* indices, const void* data, int data_type, int64_t ncol_ptr,
                             int64_t nelem);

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

struct ColumnArrayDesc {
  const void* data;
  const uint8_t* na_mask;
  int dtype;
  int64_t stride;
  bool neg_is_na;
};

inline int64_t ColumnArrayDTypeSize(int data_type) {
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

inline bool IsSignedIntColumnDType(int data_type) {
  return data_type == C_API_DTYPE_INT8 || data_type == C_API_DTYPE_INT16 ||
         data_type == C_API_DTYPE_INT32 || data_type == C_API_DTYPE_INT64;
}

void ValidateAndBuildColumnDescsInto(
    int32_t nrow, int32_t ncol, const void* const* col_data, const uint8_t* const* col_na_mask,
    const int* col_dtypes, const int64_t* col_strides, const int* col_flags, const char* api_name,
    ColumnArrayDesc* out_cols);

std::vector<ColumnArrayDesc> ValidateAndBuildColumnDescs(
    int32_t nrow, int32_t ncol, const void* const* col_data, const uint8_t* const* col_na_mask,
    const int* col_dtypes, const int64_t* col_strides, const int* col_flags, const char* api_name);

template <typename T>
inline bool IsAlignedContiguous(const ColumnArrayDesc& col) {
  return (col.stride == static_cast<int64_t>(sizeof(T))) &&
         ((reinterpret_cast<uintptr_t>(col.data) % alignof(T)) == 0);
}

template <typename T>
inline T LoadStridedElem(const void* data, int64_t stride, int64_t row) {
  T val;
  std::memcpy(&val, static_cast<const uint8_t*>(data) + row * stride, sizeof(T));
  return val;
}

template <typename T, bool IsHalf = false, bool IsBool = false>
inline double ConvertColumnVal(T val, bool neg_is_na) {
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

}  // namespace Falcata

#endif  // FALCATA_SRC_C_API_INTERNAL_HPP_
