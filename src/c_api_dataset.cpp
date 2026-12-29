/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/arrow.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/network.h>
#include <Falcata/utils/byte_buffer.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/random.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include <Falcata/cuda/cuda_utils.hu>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "io/cuda/cuda_dense_binner.hpp"
#endif  // USE_CUDA

#include "c_api_csc_row_iterator.hpp"
#include "c_api_internal.hpp"
#ifndef LGB_R_BUILD
#include "arrow/array.hpp"
#endif  // LGB_R_BUILD

namespace Falcata {

void ValidateAndBuildColumnDescsInto(
    int32_t nrow, int32_t ncol, const void* const* col_data, const uint8_t* const* col_na_mask,
    const int* col_dtypes, const int64_t* col_strides, const int* col_flags, const char* api_name,
    ColumnArrayDesc* out_cols) {
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%d) must be non-negative", api_name, nrow);
  }
  if (ncol < 0) {
    Log::Fatal("%s: ncol (%d) must be non-negative", api_name, ncol);
  }
  if (ncol == 0) {
    return;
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
    out_cols[j] = {
        col_data[j],
        (col_na_mask != nullptr) ? col_na_mask[j] : nullptr,
        dt,
        (col_strides != nullptr) ? col_strides[j] : elem_size,
        neg_is_na,
    };
  }
}

std::vector<ColumnArrayDesc> ValidateAndBuildColumnDescs(
    int32_t nrow, int32_t ncol, const void* const* col_data, const uint8_t* const* col_na_mask,
    const int* col_dtypes, const int64_t* col_strides, const int* col_flags, const char* api_name) {
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%d) must be non-negative", api_name, nrow);
  }
  if (ncol < 0) {
    Log::Fatal("%s: ncol (%d) must be non-negative", api_name, ncol);
  }
  std::vector<ColumnArrayDesc> cols(static_cast<size_t>(ncol));
  ValidateAndBuildColumnDescsInto(nrow, ncol, col_data, col_na_mask, col_dtypes, col_strides,
                                  col_flags, api_name, cols.data());
  return cols;
}

// A Dataset filled by the push functions holds complete bins only after FinishLoad (which merges the per-thread
// push buffers): reading it earlier reads uninitialized bin state. It finishes when a push reaches its last row,
// or on FLC_DatasetMarkFinished when FLC_DatasetSetWaitForManualFinish is set.
void CheckDatasetFinished(const Dataset* dataset, const char* what) {
  if (dataset != nullptr && !dataset->is_finish_load()) {
    Log::Fatal("Cannot %s: the Dataset has not finished loading. Push all of its rows (the push that reaches the "
               "last row finishes it), or call FLC_DatasetMarkFinished when FLC_DatasetSetWaitForManualFinish is set",
               what);
  }
}

// Validate compressed CSR/CSC pointer arrays before indexing into indices/data.
// When allow_base_offset is true (streaming CSR push batches where indptr is
// sliced into a larger CSR while indices/data stay at the base pointer and
// nelem is the batch's non-zero count), checks monotonicity and batch width
// (indptr[i] - indptr[0] <= nelem); otherwise enforces absolute [0, nelem] bounds.
template <typename PtrT>
static void ValidateCompressedPtrsTyped(const PtrT* ptr, int64_t n_major, int64_t nelem,
                                        const int32_t* indices, const void* data, const char* what,
                                        bool allow_base_offset) {
  const int64_t base = static_cast<int64_t>(ptr[0]);
  if (base < 0 || (!allow_base_offset && base > nelem)) {
    Log::Fatal("%s: indptr[0] (%s) is out of range [0, %s].", what,
               std::to_string(base).c_str(), std::to_string(nelem).c_str());
  }
  int64_t prev = base;
  for (int64_t i = 0; i < n_major; ++i) {
    const int64_t cur = static_cast<int64_t>(ptr[i + 1]);
    // Short-circuit monotonicity first so cur >= prev >= base >= 0 before cur - base.
    if (cur < prev || (allow_base_offset ? (cur - base > nelem) : (cur > nelem))) {
      Log::Fatal("%s: invalid indptr[%s]=%s (prev=%s, base=%s, nelem=%s).",
                 what, std::to_string(i + 1).c_str(), std::to_string(cur).c_str(),
                 std::to_string(prev).c_str(), std::to_string(base).c_str(),
                 std::to_string(nelem).c_str());
    }
    prev = cur;
  }
  if (prev > base && (indices == nullptr || data == nullptr)) {
    Log::Fatal("%s: indices and data cannot be null when non-empty entries exist.", what);
  }
}

void ValidateCompressedPtrs(const void* ptr, int ptr_type, const int32_t* indices,
                            const void* data, int64_t nptr, int64_t nelem, const char* what,
                            bool allow_base_offset) {
  if (nelem < 0) {
    Log::Fatal("%s: nelem (%s) must be non-negative.", what, std::to_string(nelem).c_str());
  }
  if (nptr < 1) {
    Log::Fatal("%s: pointer array length (%s) must be at least 1.", what, std::to_string(nptr).c_str());
  }
  const int64_t n_major = nptr - 1;
  if (n_major == 0) {
    return;
  }
  if (ptr == nullptr) {
    Log::Fatal("%s: pointer array cannot be null.", what);
  }
  if (ptr_type == C_API_DTYPE_INT32) {
    ValidateCompressedPtrsTyped(reinterpret_cast<const int32_t*>(ptr), n_major, nelem, indices, data,
                                what, allow_base_offset);
  } else if (ptr_type == C_API_DTYPE_INT64) {
    ValidateCompressedPtrsTyped(reinterpret_cast<const int64_t*>(ptr), n_major, nelem, indices, data,
                                what, allow_base_offset);
  } else {
    Log::Fatal("%s: unknown indptr type %d.", what, ptr_type);
  }
}

// CSC_RowIterator walks a column's stored rows in order and returns 0 for a row it has passed, so row
// indices that are not strictly increasing within a column (unsorted, or a row stored twice) were read as
// different values without any error: training and prediction silently used the wrong matrix.
void CheckCSCRowIndicesSorted(const void* col_ptr, int col_ptr_type, const int32_t* indices,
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

// One iterator per column of a CSC matrix, built by a prediction thread on its first row; out of line so the
// per-row check in the prediction loop stays a single compare.
#if defined(__GNUC__)
__attribute__((noinline, cold))
#endif
void BuildCSCColumnIterators(std::vector<CSC_RowIterator>* iterators, const void* col_ptr, int col_ptr_type,
                             const int32_t* indices, const void* data, int data_type, int64_t ncol_ptr,
                             int64_t nelem) {
  const int ncol = static_cast<int>(ncol_ptr - 1);
  iterators->reserve(ncol);
  for (int j = 0; j < ncol; ++j) {
    iterators->emplace_back(col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nelem, j);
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
        double* raw_d = (handle.raw_data_double != nullptr) ? (handle.raw_data_double + cur) : nullptr;
        const double kNaN64 = std::numeric_limits<double>::quiet_NaN();
        if (mask == nullptr) {
          for (data_size_t k = 0; k < cnt; ++k) {
            const double dv = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na);
            raw[k] = static_cast<float>(dv);
            if (raw_d != nullptr) {
              raw_d[k] = dv;
            }
          }
        } else {
          for (data_size_t k = 0; k < cnt; ++k) {
            if (mask[k] != 0) {
              raw[k] = kNaNF;
              if (raw_d != nullptr) {
                raw_d[k] = kNaN64;
              }
            } else {
              const double dv = ConvertColumnVal<T, IsHalf, IsBool>(get_elem(cur + k), neg_is_na);
              raw[k] = static_cast<float>(dv);
              if (raw_d != nullptr) {
                raw_d[k] = dv;
              }
            }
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

}  // namespace Falcata

// explicitly declare symbols from Falcata namespace
#ifndef LGB_R_BUILD
using Falcata::ArrowBitGet;
using Falcata::ArrowChunkedArray;
using Falcata::ArrowType;
using Falcata::ArrowTypeString;
#endif  // LGB_R_BUILD
using Falcata::CheckCSCRowIndicesSorted;
using Falcata::CheckCSRDataTypes;
using Falcata::CheckDatasetFinished;
using Falcata::CheckedRowCount;
using Falcata::ColumnArrayDesc;
using Falcata::Common::CheckElementsIntervalClosed;
using Falcata::Common::HalfBitsToFloat;
using Falcata::Common::RemoveQuotationSymbol;
using Falcata::Common::Vector2Ptr;
using Falcata::Common::VectorSize;
using Falcata::Config;
using Falcata::data_size_t;
using Falcata::Dataset;
using Falcata::DatasetLoader;
using Falcata::FLC_APIHandleException;
using Falcata::kZeroThreshold;
using Falcata::Log;
using Falcata::Network;
using Falcata::Random;
using Falcata::RowFunctionFromCSR;
using Falcata::ValidateAndBuildColumnDescs;
#ifdef USE_CUDA
using Falcata::CUDAGatherSampleRowsToHost;
using Falcata::gpuAssert;
#endif  // USE_CUDA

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
        if (handle.raw_data_double != nullptr) {
          handle.raw_data_double[row_idx] = val;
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
        if (handle.raw_data_double != nullptr) {
          std::fill_n(handle.raw_data_double + r0, cnt, 0.0);
        }
        while (k < end && indices[k] < r1) {
          const data_size_t r = indices[k];
          const double val = static_cast<double>(data_typed[k]);
          bins[r - r0] = handle.EncodeValue(val);
          if (handle.raw_data != nullptr) {
            handle.raw_data[r] = static_cast<float>(val);
          }
          if (handle.raw_data_double != nullptr) {
            handle.raw_data_double[r] = val;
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  CheckNoMissingSentinel(config, "file");
  DatasetLoader loader(config, nullptr, 1, filename);
  Dataset* dataset = nullptr;
  if (reference == nullptr) {
    if (Network::num_machines() == 1) {
      dataset = loader.LoadFromFile(filename);
    } else {
      dataset = loader.LoadFromFile(filename, Network::rank(), Network::num_machines());
    }
  } else {
    dataset = loader.LoadFromFileAlignWithOtherDataset(filename,
                                                       reinterpret_cast<const Dataset*>(reference));
  }
  dataset->set_num_threads(config.num_threads);
  *out = dataset;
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  DatasetLoader loader(config, nullptr, 1, nullptr);
  Dataset* dataset = loader.ConstructFromSampleData(sample_data,
                                                    sample_indices,
                                                    ncol,
                                                    num_per_col,
                                                    num_sample_row,
                                                    static_cast<data_size_t>(num_local_row),
                                                    num_dist_row);
  dataset->set_num_threads(config.num_threads);
  *out = dataset;
  API_END();
}

int FLC_DatasetCreateByReferenceEx(const DatasetHandle reference,
                                   int64_t num_total_row,
                                   const char* parameters,
                                   DatasetHandle* out) {
  API_BEGIN();
  std::unique_ptr<Dataset> ret;
  data_size_t nrows = static_cast<data_size_t>(num_total_row);
  ret.reset(new Dataset(nrows));
  const Dataset* reference_dataset = reinterpret_cast<const Dataset*>(reference);
  int zc_override = -1;
  int ds_num_threads = reference_dataset->num_threads();
  if (parameters != nullptr && parameters[0] != '\0') {
    // Parse only cuda_plan and num_threads aliases without calling Config::Str2Map() so unrelated
    // parameters (e.g. verbosity, strict_params, training keys) have zero side effects or validation errors.
    const auto args = Falcata::Common::Split(parameters, " \t\n\r");
    for (const auto& arg : args) {
      const std::string trimmed = Falcata::Common::Trim(arg);
      const size_t eq_pos = trimmed.find('=');
      if (eq_pos == std::string::npos) {
        continue;
      }
      const std::string key = Falcata::Common::RemoveQuotationSymbol(Falcata::Common::Trim(trimmed.substr(0, eq_pos)));
      const std::string val = Falcata::Common::RemoveQuotationSymbol(Falcata::Common::Trim(trimmed.substr(eq_pos + 1)));
      if (key == std::string("cuda_plan")) {
        Config config;
        config.cuda_plan = val;
        const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
        if (local_plan.zerocopy_cols_explicit) {
          zc_override = local_plan.zerocopy_cols;
        }
      } else if (key == std::string("num_threads") || key == std::string("num_thread") ||
                 key == std::string("nthread") || key == std::string("nthreads") ||
                 key == std::string("n_jobs")) {
        int parsed = 0;
        if (Falcata::Common::AtoiAndCheck(val.c_str(), &parsed)) {
          ds_num_threads = parsed;
        }
      }
    }
  }
  const Falcata::ScopedOmpNumThreads omp_guard(ds_num_threads);
  ret->CreateValid(reference_dataset, /*force_dense=*/false, zc_override);
  ret->set_num_threads(ds_num_threads);
  ret->InitByReference(nrows, reference_dataset);
  if (ret->has_raw()) {
    // size it once here: the push functions then resize to the same size, a
    // no-op, so concurrent streaming pushes never reallocate the raw buffer
    ret->ResizeRaw(nrows);
  }
  *out = ret.release();
  API_END();
}

int FLC_DatasetCreateByReference(const DatasetHandle reference,
                                  int64_t num_total_row,
                                  DatasetHandle* out) {
  return FLC_DatasetCreateByReferenceEx(reference, num_total_row, "", out);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  DatasetLoader loader(config, nullptr, 1, nullptr);
  Dataset* dataset = loader.LoadFromSerializedReference(static_cast<const char*>(ref_buffer),
    static_cast<size_t>(ref_buffer_size),
    static_cast<data_size_t>(num_row),
    num_classes);
  dataset->set_num_threads(config.num_threads);
  *out = dataset;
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
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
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
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
  CheckPushRowRange(p_dataset, start_row, nrow);
  auto get_row_fun = RowFunctionFromDenseMatrix(data, nrow, ncol, data_type, 1);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }
  [[maybe_unused]] const int push_threads = PreparePushThreads(p_dataset, 0);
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
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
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
                              int64_t nelem,
                              int64_t,
                              int64_t start_row) {
  API_BEGIN();
  auto p_dataset = reinterpret_cast<Dataset*>(dataset);
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "CSR rows to push");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                  "FLC_DatasetPushRowsByCSR", true);
  CheckPushRowRange(p_dataset, start_row, nrow);
  if (p_dataset->has_raw()) {
    p_dataset->ResizeRaw(p_dataset->num_data());
  }
  [[maybe_unused]] const int push_threads = PreparePushThreads(p_dataset, 0);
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
                                          int64_t nelem,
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
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "CSR rows to push");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem,
                                  "FLC_DatasetPushRowsByCSRWithMetadata", true);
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
  const Falcata::ScopedOmpNumThreads omp_guard(p_dataset->num_threads());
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

#ifdef USE_CUDA
namespace {

// Resolves the CUDA device ID CUDADenseBinnerCtx will execute on (`dataset_gpu_id`,
// or the current CUDA device when < 0). Returns -1 if no device can be resolved.
int ResolveBinnerDevice(int dataset_gpu_id) {
  if (dataset_gpu_id >= 0) {
    return dataset_gpu_id;
  }
  int current_gpu = -1;
  if (cudaGetDevice(&current_gpu) != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  return current_gpu;
}

// Temporarily switches to the CUDA device that owns `data` (when it is a
// device pointer on a different GPU) and restores the previous device on exit.
// Ensures device syncs and sampling gather kernels execute on the pointer's
// owning device without requiring P2P access.
struct ScopedPointerDevice {
  int prev_gpu_ = -1;
  bool switched_ = false;
  explicit ScopedPointerDevice(const void* data) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, data) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    if (attr.type != cudaMemoryTypeDevice || attr.device < 0) {
      return;
    }
    if (cudaGetDevice(&prev_gpu_) != cudaSuccess) {
      cudaGetLastError();
      prev_gpu_ = -1;
      return;
    }
    if (attr.device != prev_gpu_) {
      Falcata::SetCUDADevice(attr.device, __FILE__, __LINE__);
      switched_ = true;
    }
  }
  ~ScopedPointerDevice() {
    if (switched_ && prev_gpu_ >= 0) {
      (void)cudaSetDevice(prev_gpu_);
    }
  }
};

// Returns true only when `data` is directly readable by kernels running on
// `binner_gpu`. Peer access is never enabled in Falcata, so foreign-GPU
// pointers and failed attribute queries fail closed to host staging.
bool DevicePointerMatchesDevice(const void* data, int binner_gpu) {
  if (binner_gpu < 0) {
    return false;
  }
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, data) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.type == cudaMemoryTypeDevice) {
    return attr.device == binner_gpu;
  }
  return attr.type == cudaMemoryTypeManaged;
}

bool IsDenseValidBinnerEligible(const Dataset* ref_dataset, int data_type,
                                double missing_sentinel,
                                const Falcata::FalcataPlan& plan) {
  if (ref_dataset == nullptr ||
      ref_dataset->device_type() != std::string("cuda") ||
      ref_dataset->has_raw() || ref_dataset->num_features() > 65535 ||
      !plan.gpu_construct) {
    return false;
  }
  const bool dtype_is_lut =
      data_type == C_API_DTYPE_INT8 || data_type == C_API_DTYPE_INT16 ||
      data_type == C_API_DTYPE_UINT8 || data_type == C_API_DTYPE_UINT16 ||
      data_type == C_API_DTYPE_FLOAT16;
  const bool dtype_is_float =
      data_type == C_API_DTYPE_FLOAT32 || data_type == C_API_DTYPE_FLOAT64;
  return dtype_is_lut || (dtype_is_float && std::isnan(missing_sentinel));
}

}  // namespace
#endif  // USE_CUDA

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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
    const Dataset* ref_dataset = reinterpret_cast<const Dataset*>(reference);
    CheckReferenceColumns(ref_dataset, ncol, "The matrix");
    ret.reset(new Dataset(total_nrow));
    bool force_dense_valid = false;
    int zc_override = -1;
#ifdef USE_CUDA
    const bool has_plan_override = param.find("cuda_plan") != param.end();
    const Falcata::FalcataPlan local_plan =
        has_plan_override ? Falcata::FalcataPlan::FromConfig(config) : Falcata::FalcataPlan::Get();
    if (has_plan_override && local_plan.zerocopy_cols_explicit) {
      zc_override = local_plan.zerocopy_cols;
    }
    if (nmat >= 1 && total_nrow > 0) {
      force_dense_valid = IsDenseValidBinnerEligible(ref_dataset, data_type, missing_sentinel, local_plan);
    }
#endif  // USE_CUDA
    ret->CreateValid(ref_dataset, force_dense_valid, zc_override);
    if (ret->has_raw()) {
      ret->ResizeRaw(total_nrow);
    }
  }
  int32_t start_row = 0;
  bool gpu_binned = false;
#ifdef USE_CUDA
  if (nmat >= 1 && total_nrow > 0) {
    const bool has_plan_override = reference != nullptr && param.find("cuda_plan") != param.end();
    const Falcata::FalcataPlan local_plan =
        has_plan_override ? Falcata::FalcataPlan::FromConfig(config) : Falcata::FalcataPlan::Get();
    const Falcata::FalcataPlan* plan_override = has_plan_override ? &local_plan : nullptr;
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
          /*input_is_device=*/false, missing_sentinel, plan_override);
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
  ret->set_num_threads(config.num_threads);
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
              Falcata::AllocatePinnedHost(&pinned[0], chunk_bytes) == cudaSuccess &&
              Falcata::AllocatePinnedHost(&pinned[1], chunk_bytes) == cudaSuccess &&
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
        Falcata::FreePinnedHost(pinned[b]);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
  // synchronize on the device that owns `data`
  {
    const ScopedPointerDevice ptr_dev(data);
    Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  std::unique_ptr<Dataset> ret;
  bool device_ptr_accessible = true;
  const bool has_plan_override = reference != nullptr && param.find("cuda_plan") != param.end();
  const Falcata::FalcataPlan local_plan =
      has_plan_override ? Falcata::FalcataPlan::FromConfig(config) : Falcata::FalcataPlan::Get();
  const Falcata::FalcataPlan* plan_override = has_plan_override ? &local_plan : nullptr;
  if (reference == nullptr) {
    // sample on device, copy only the sampled rows to the host, and feed
    // them through the regular samplers with identity indices: this yields
    // exactly the sample the host path draws from an equal host matrix
    auto sample_indices = CreateSampleIndices(nrow, config);
    const int sample_cnt = static_cast<int>(sample_indices.size());
    std::vector<uint8_t> sample_block(
        static_cast<size_t>(sample_cnt) * ncol * elem_size);
    {
      const ScopedPointerDevice ptr_dev(data);
      CUDAGatherSampleRowsToHost(data, elem_size, is_row_major != 0, nrow, ncol,
                                 sample_indices.data(), sample_cnt,
                                 sample_block.data());
    }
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
    device_ptr_accessible =
        DevicePointerMatchesDevice(data, ResolveBinnerDevice(ret->gpu_device_id()));
  } else {
    const Dataset* ref_dataset = reinterpret_cast<const Dataset*>(reference);
    CheckReferenceColumns(ref_dataset, ncol, "The matrix");
    ret.reset(new Dataset(nrow));
    bool force_dense_valid = false;
    if (ref_dataset->device_type() == std::string("cuda")) {
      device_ptr_accessible =
          DevicePointerMatchesDevice(data, ResolveBinnerDevice(ref_dataset->gpu_device_id()));
      force_dense_valid = device_ptr_accessible &&
                          IsDenseValidBinnerEligible(ref_dataset, data_type, missing_sentinel, local_plan);
    }
    const int zc_override = (has_plan_override && local_plan.zerocopy_cols_explicit) ? local_plan.zerocopy_cols : -1;
    ret->CreateValid(ref_dataset, force_dense_valid, zc_override);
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
  if (!device_ptr_accessible) {
    ret->MaterializeStagedEFBForHostPush(nullptr, false);
    PushDeviceMatrixViaHost(ret.get(), data, data_type, elem_size, nrow, ncol,
                            is_row_major, /*base_row=*/0, missing_sentinel);
  } else if (!ret->GPUBinDenseRows(data, binner_dtype, nrow, ncol, is_row_major != 0,
                                   /*data_is_device=*/true, missing_sentinel, plan_override)) {
    PushDeviceMatrixViaHost(ret.get(), data, data_type, elem_size, nrow, ncol,
                            is_row_major, /*base_row=*/0, missing_sentinel);
  }
  ret->set_num_threads(config.num_threads);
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
    has_cuda_plan_override_ = param.find("cuda_plan") != param.end();
    config_.Set(param);
    const Falcata::ScopedOmpNumThreads omp_guard(config_.num_threads);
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
    const Falcata::ScopedOmpNumThreads omp_guard(config_.num_threads);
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
        // the producer of the chunk may still have work in flight; sync and
        // gather on the device that owns `data`
        const ScopedPointerDevice ptr_dev(data);
        Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);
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
    const Falcata::ScopedOmpNumThreads omp_guard(config_.num_threads);
    if (nrow <= 0) {
      Log::Fatal("chunks must have at least one row");
    }
    if (static_cast<int64_t>(push_cursor_) + nrow > total_nrow_) {
      Log::Fatal("pushed chunks hold more than the declared %d total rows",
                 total_nrow_);
    }
    if (dataset_ == nullptr) {
      InitDataset(is_device, data);
    }
    if (is_device) {
      // the producer of the chunk may still have work in flight; synchronize
      // on the device that owns `data`
      const ScopedPointerDevice ptr_dev(data);
      Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);
    }
    const bool chunk_gpu_accessible =
        !is_device || DevicePointerMatchesDevice(data, binner_gpu_device_);
    if (binner_ != nullptr) {
      if (chunk_gpu_accessible) {
        binner_->BinChunk(data, nrow, is_row_major, is_device, push_cursor_);
        if (binner_->verify()) {
          HostPush(data, nrow, is_row_major, is_device, push_cursor_);
        }
      } else {
        // Foreign-GPU chunk while binner_ is active: stage D2H in bounded row
        // batches and push through binner_->BinChunk(..., data_is_device=false)
        // so 4-bit odd rows, Finalize(), and verify mode stay exact.
        const int64_t row_bytes = static_cast<int64_t>(ncol_) * elem_size_;
        const int32_t batch_rows = static_cast<int32_t>(std::min<int64_t>(
            nrow, std::max<int64_t>(1, (static_cast<int64_t>(64) << 20) / std::max<int64_t>(row_bytes, 1))));
        std::vector<uint8_t> host_batch(static_cast<size_t>(batch_rows) * static_cast<size_t>(row_bytes));
        const uint8_t* src_base = static_cast<const uint8_t*>(data);
        for (int32_t start = 0; start < nrow; start += batch_rows) {
          const int32_t rows = std::min(batch_rows, nrow - start);
          if (is_row_major) {
            CUDASUCCESS_OR_FATAL(cudaMemcpy(
                host_batch.data(), src_base + static_cast<int64_t>(start) * row_bytes,
                static_cast<size_t>(rows) * static_cast<size_t>(row_bytes), cudaMemcpyDeviceToHost));
          } else {
            const size_t dpitch = static_cast<size_t>(rows) * static_cast<size_t>(elem_size_);
            const size_t spitch = static_cast<size_t>(nrow) * static_cast<size_t>(elem_size_);
            CUDASUCCESS_OR_FATAL(cudaMemcpy2D(
                host_batch.data(), dpitch, src_base + static_cast<int64_t>(start) * elem_size_, spitch,
                dpitch, static_cast<size_t>(ncol_), cudaMemcpyDeviceToHost));
          }
          binner_->BinChunk(host_batch.data(), rows, is_row_major, /*data_is_device=*/false,
                            push_cursor_ + start);
          if (binner_->verify()) {
            HostPush(host_batch.data(), rows, is_row_major, /*is_device=*/false, push_cursor_ + start);
          }
        }
      }
    } else {
      HostPush(data, nrow, is_row_major, is_device, push_cursor_);
    }
    push_cursor_ += nrow;
  }

  Dataset* Finish() {
    const Falcata::ScopedOmpNumThreads omp_guard(config_.num_threads);
    if (push_cursor_ != total_nrow_) {
      Log::Fatal("FLC_DatasetDeviceBuilderFinish: only %d of the declared %d "
                 "rows were pushed", push_cursor_, total_nrow_);
    }
    if (binner_ != nullptr) {
      binner_->Finalize();
    }
    dataset_->set_num_threads(config_.num_threads);
    dataset_->FinishLoad();
    return dataset_.release();
  }

 private:
  void InitDataset(bool first_chunk_is_device, const void* first_chunk_data) {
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
      binner_gpu_device_ = ResolveBinnerDevice(dataset_->gpu_device_id());
      const bool first_chunk_device_direct =
          first_chunk_is_device && DevicePointerMatchesDevice(first_chunk_data, binner_gpu_device_);
      binner_.reset(dataset_->GPUDenseBinnerBegin(
          DenseBinnerDTypeFromCApi(data_type_), ncol_,
          /*host_input_possible=*/true,
          /*input_is_device=*/first_chunk_device_direct, missing_sentinel_));
    } else {
      CheckReferenceColumns(reference_, ncol_, "The matrix");
      dataset_.reset(new Dataset(total_nrow_));
      const Falcata::FalcataPlan local_plan =
          has_cuda_plan_override_ ? Falcata::FalcataPlan::FromConfig(config_) : Falcata::FalcataPlan::Get();
      const Falcata::FalcataPlan* plan_override = has_cuda_plan_override_ ? &local_plan : nullptr;
      binner_gpu_device_ = ResolveBinnerDevice(reference_->gpu_device_id());
      const bool ptr_accessible =
          !first_chunk_is_device ||
          DevicePointerMatchesDevice(first_chunk_data, binner_gpu_device_);
      const bool force_dense_valid =
          ptr_accessible &&
          IsDenseValidBinnerEligible(reference_, data_type_, missing_sentinel_, local_plan);
      const int zc_override =
          (has_cuda_plan_override_ && local_plan.zerocopy_cols_explicit) ? local_plan.zerocopy_cols : -1;
      dataset_->CreateValid(reference_, force_dense_valid, zc_override);
      if (dataset_->has_raw()) {
        dataset_->ResizeRaw(total_nrow_);
      }
      if (ptr_accessible) {
        binner_.reset(dataset_->GPUDenseBinnerBegin(
            DenseBinnerDTypeFromCApi(data_type_), ncol_,
            /*host_input_possible=*/true,
            /*input_is_device=*/first_chunk_is_device, missing_sentinel_, plan_override));
      }
    }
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
  bool has_cuda_plan_override_ = false;
  int binner_gpu_device_ = -1;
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
                              int64_t nelem,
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  CheckNoMissingSentinel(config, "CSR");
  std::unique_ptr<Dataset> ret;
  Falcata::CheckCSRDataTypes(indptr_type, data_type, "Unknown data type in RowFunctionFromCSR");
  int32_t nrow = CheckedRowCount(nindptr - 1, "FLC_DatasetCreateFromCSR");
  Falcata::ValidateCompressedPtrs(indptr, indptr_type, indices, data, nindptr, nelem, "FLC_DatasetCreateFromCSR");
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
    int zc_override = -1;
    if (param.find("cuda_plan") != param.end()) {
      const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
      if (local_plan.zerocopy_cols_explicit) {
        zc_override = local_plan.zerocopy_cols;
      }
    }
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference), /*force_dense=*/false, zc_override);
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }
  PushCSRToDataset(ret.get(), indptr, indptr_type, indices, data, data_type,
                   nrow, 0, OMP_NUM_THREADS());
  ret->set_num_threads(config.num_threads);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
    int zc_override = -1;
    if (param.find("cuda_plan") != param.end()) {
      const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
      if (local_plan.zerocopy_cols_explicit) {
        zc_override = local_plan.zerocopy_cols;
      }
    }
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference), /*force_dense=*/false, zc_override);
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
  ret->set_num_threads(config.num_threads);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
  CheckNoMissingSentinel(config, "CSC");
  std::unique_ptr<Dataset> ret;
  int32_t nrow = CheckedRowCount(num_row, "FLC_DatasetCreateFromCSC");
  if (ncol_ptr > 1) {
    Falcata::CheckCSRDataTypes(col_ptr_type, data_type, "Unknown data type in CSC matrix");
  }
  Falcata::ValidateCompressedPtrs(col_ptr, col_ptr_type, indices, data, ncol_ptr, nelem, "FLC_DatasetCreateFromCSC");
  CheckCSCRowIndicesSorted(col_ptr, col_ptr_type, indices, ncol_ptr, nelem, "FLC_DatasetCreateFromCSC");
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
    int zc_override = -1;
    if (param.find("cuda_plan") != param.end()) {
      const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
      if (local_plan.zerocopy_cols_explicit) {
        zc_override = local_plan.zerocopy_cols;
      }
    }
    ret->CreateValid(
      reinterpret_cast<const Dataset*>(reference), /*force_dense=*/false, zc_override);
    if (ret->has_raw()) {
      ret->ResizeRaw(nrow);
    }
  }
  PushCSCToDataset(ret.get(), col_ptr, col_ptr_type, indices, data, data_type, ncol_ptr, nrow);
  ret->set_num_threads(config.num_threads);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
    int zc_override = -1;
    if (param.find("cuda_plan") != param.end()) {
      const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
      if (local_plan.zerocopy_cols_explicit) {
        zc_override = local_plan.zerocopy_cols;
      }
    }
    ret->CreateValid(reinterpret_cast<const Dataset*>(reference), /*force_dense=*/false, zc_override);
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
                double* raw_d = (handle.raw_data_double != nullptr) ? (handle.raw_data_double + cur) : nullptr;
                for (data_size_t k = 0; k < cnt; ++k) {
                  const double dv = (!has_nulls || ArrowBitGet(validity, bit_off + local0 + k))
                                        ? static_cast<double>(ArrowBitGet(bits, bit_off + local0 + k))
                                        : kNaN;
                  raw[k] = static_cast<float>(dv);
                  if (raw_d != nullptr) {
                    raw_d[k] = dv;
                  }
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
                double* raw_d = (handle.raw_data_double != nullptr) ? (handle.raw_data_double + cur) : nullptr;
                // Cast via double to match PushOneValue's ArrowT->double->float rounding for 64-bit ints.
                if (!has_nulls) {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    const double dv = static_cast<double>(ptr[k]);
                    raw[k] = static_cast<float>(dv);
                    if (raw_d != nullptr) {
                      raw_d[k] = dv;
                    }
                  }
                } else {
                  for (data_size_t k = 0; k < cnt; ++k) {
                    const double dv = ArrowBitGet(validity, bit_off + local0 + k)
                                          ? static_cast<double>(ptr[k])
                                          : kNaN;
                    raw[k] = static_cast<float>(dv);
                    if (raw_d != nullptr) {
                      raw_d[k] = dv;
                    }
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

  ret->set_num_threads(config.num_threads);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
    int zc_override = -1;
    if (param.find("cuda_plan") != param.end()) {
      const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
      if (local_plan.zerocopy_cols_explicit) {
        zc_override = local_plan.zerocopy_cols;
      }
    }
    ret->CreateValid(reinterpret_cast<const Dataset*>(reference), /*force_dense=*/false, zc_override);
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

  ret->set_num_threads(config.num_threads);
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
  const Falcata::ScopedOmpNumThreads omp_guard(config.num_threads);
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
  int zc_override = -1;
  if (param.find("cuda_plan") != param.end()) {
    const Falcata::FalcataPlan local_plan = Falcata::FalcataPlan::FromConfig(config);
    if (local_plan.zerocopy_cols_explicit) {
      zc_override = local_plan.zerocopy_cols;
    }
  }
  ret->CopySubrow(full_dataset, used_row_indices, num_used_row_indices, true, zc_override);
  ret->mutable_metadata()->DropEmptyLabelMask();
  ret->set_num_threads(config.num_threads > 0 ? config.num_threads : full_dataset->num_threads());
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
  const Falcata::ScopedOmpNumThreads omp_guard(dataset->num_threads());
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
  const Falcata::ScopedOmpNumThreads omp_guard(dataset->num_threads());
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
  const Falcata::ScopedOmpNumThreads omp_guard(dataset->num_threads());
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
  const Falcata::ScopedOmpNumThreads omp_guard(dataset->num_threads());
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
  Falcata::CheckDatasetResetConfig(old_config, new_param);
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
  const Falcata::ScopedOmpNumThreads omp_guard(target_d->num_threads());
  auto source_d = reinterpret_cast<Dataset*>(source);
  target_d->AddFeaturesFrom(source_d);
  API_END();
}

// ---- start of booster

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

#if defined(__aarch64__)
// Bin-mapper sampler for dense matrices: per column, the sampled values that `keep` accepts (as `convert` makes them)
// and their sample positions, in sample order, exactly what the row-function sampling loop collects.
//
// Two passes over each batch of columns. The first transposes the sampled rows into one column-major block, in tiles
// that stay in the L1/L2 cache, so that the source is read once. The second compacts each column on its own. Scattering
// row by row into the per-column vectors instead walks 2 * ncol output streams at once. A batch's block takes at most
// kMaxBlockBytes (or one column tile). Measured on ARM64 only, so other CPUs keep the samplers below.
template <typename T, typename Convert, typename Keep>
static void SampleDenseMatrix(const void** data, const std::vector<int32_t>& sample_indices,
                              const int32_t* nrow, int32_t ncol, const int* is_row_major,
                              const Convert& convert, const Keep& keep,
                              std::vector<std::vector<double>>* sample_values,
                              std::vector<std::vector<int>>* sample_idx) {
  const int64_t n = static_cast<int64_t>(sample_indices.size());
  if (n == 0 || ncol == 0) {
    return;
  }
  std::vector<int> mat_of(n);
  std::vector<int32_t> row_of(n);
  int offset = 0;
  int j = 0;
  for (int64_t i = 0; i < n; ++i) {
    const auto idx = sample_indices[i];
    while ((idx - offset) >= nrow[j]) {
      offset += nrow[j];
      ++j;
    }
    mat_of[i] = j;
    row_of[i] = idx - offset;
  }
  constexpr int64_t kRowTile = 256;
  constexpr int kColTile = 64;
  constexpr int64_t kMaxBlockBytes = int64_t{256} << 20;
  const int64_t fitting = kMaxBlockBytes / (n * static_cast<int64_t>(sizeof(T)) * kColTile) * kColTile;
  const int batch = static_cast<int>(std::min<int64_t>(ncol, std::max<int64_t>(fitting, kColTile)));
  // [column of the batch][sample]
  std::unique_ptr<T[]> columns(new T[static_cast<size_t>(n) * static_cast<size_t>(batch)]);
  const int64_t num_row_tiles = (n + kRowTile - 1) / kRowTile;
  for (int batch_begin = 0; batch_begin < ncol; batch_begin += batch) {
    const int batch_end = std::min(batch_begin + batch, ncol);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int64_t tile = 0; tile < num_row_tiles; ++tile) {
      const int64_t row_begin = tile * kRowTile;
      const int row_cnt = static_cast<int>(std::min(kRowTile, n - row_begin));
      // value of (row k of the tile, column c): base[k][c * step[k]]
      const T* base[kRowTile];
      size_t step[kRowTile];
      bool unit_step = true;
      for (int k = 0; k < row_cnt; ++k) {
        const int m = mat_of[row_begin + k];
        const T* mat = reinterpret_cast<const T*>(data[m]);
        const size_t row = static_cast<size_t>(row_of[row_begin + k]);
        base[k] = is_row_major[m] ? mat + row * static_cast<size_t>(ncol) : mat + row;
        step[k] = is_row_major[m] ? 1 : static_cast<size_t>(nrow[m]);
        unit_step = unit_step && step[k] == 1;
      }
      for (int c0 = batch_begin; c0 < batch_end; c0 += kColTile) {
        const int c1 = std::min(c0 + kColTile, batch_end);
        for (int c = c0; c < c1; ++c) {
          T* out = columns.get() + static_cast<size_t>(c - batch_begin) * static_cast<size_t>(n) + row_begin;
          if (unit_step) {
            for (int k = 0; k < row_cnt; ++k) {
              out[k] = base[k][c];
            }
          } else {
            for (int k = 0; k < row_cnt; ++k) {
              out[k] = base[k][static_cast<size_t>(c) * step[k]];
            }
          }
        }
      }
    }
    OMP_INIT_EX();
    #pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      std::vector<double> values;
      std::vector<int> positions;
      #pragma omp for schedule(static)
      for (int col = batch_begin; col < batch_end; ++col) {
        OMP_LOOP_EX_BEGIN();
        values.resize(n);
        positions.resize(n);
        const T* in = columns.get() + static_cast<size_t>(col - batch_begin) * static_cast<size_t>(n);
        double* v = values.data();
        int* p = positions.data();
        int64_t cnt = 0;
        for (int64_t i = 0; i < n; ++i) {
          cnt += keep(in[i]) ? 1 : 0;
        }
        if (cnt == n) {
          for (int64_t i = 0; i < n; ++i) {
            v[i] = convert(in[i]);
            p[i] = static_cast<int>(i);
          }
        } else {
          cnt = 0;
          for (int64_t i = 0; i < n; ++i) {
            v[cnt] = convert(in[i]);
            p[cnt] = static_cast<int>(i);
            cnt += keep(in[i]) ? 1 : 0;
          }
        }
        (*sample_values)[col].assign(v, v + cnt);
        (*sample_idx)[col].assign(p, p + cnt);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
}

// Ints are never NaN and pass the kZeroThreshold check iff nonzero. For halves every value except +-0 passes: NaNs via
// isnan and the rest via the kZeroThreshold check (the smallest half subnormal is ~6e-8 >> kZeroThreshold).
template <typename T, bool IS_FLOAT16>
void SampleDenseSmallInt(const void** data, const std::vector<int32_t>& sample_indices,
                         const int32_t* nrow, int32_t ncol, const int* is_row_major,
                         std::vector<std::vector<double>>* sample_values,
                         std::vector<std::vector<int>>* sample_idx) {
  if (IS_FLOAT16) {
    SampleDenseMatrix<T>(
        data, sample_indices, nrow, ncol, is_row_major,
        [](T x) { return static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(x))); },
        [](T x) { return (static_cast<uint16_t>(x) & 0x7FFF) != 0; }, sample_values, sample_idx);
  } else {
    SampleDenseMatrix<T>(
        data, sample_indices, nrow, ncol, is_row_major, [](T x) { return static_cast<double>(x); },
        [](T x) { return x != 0; }, sample_values, sample_idx);
  }
}

template <typename T>
void SampleDenseFloat(const void** data, const std::vector<int32_t>& sample_indices,
                      const int32_t* nrow, int32_t ncol, const int* is_row_major,
                      std::vector<std::vector<double>>* sample_values,
                      std::vector<std::vector<int>>* sample_idx) {
  SampleDenseMatrix<T>(
      data, sample_indices, nrow, ncol, is_row_major, [](T x) { return static_cast<double>(x); },
      [](T x) { return std::fabs(static_cast<double>(x)) > kZeroThreshold || std::isnan(x); }, sample_values,
      sample_idx);
}

#else  // !__aarch64__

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

#endif  // __aarch64__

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
