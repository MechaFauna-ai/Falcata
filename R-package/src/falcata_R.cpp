/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include "falcata_R.h"

#include <Falcata/config.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/text_reader.h>

#include <R_ext/Rdynload.h>
#include <R_ext/Altrep.h>

#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif

#ifndef R_USE_C99_IN_CXX
#define R_USE_C99_IN_CXX
#endif

#include <R_ext/Error.h>

#include <cctype>
#include <cmath>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <utility>
#include <vector>
#include <algorithm>
#include <type_traits>

R_altrep_class_t lgb_altrepped_char_vec;
R_altrep_class_t lgb_altrepped_int_arr;
R_altrep_class_t lgb_altrepped_dbl_arr;

template <class T>
void delete_cpp_array(SEXP R_ptr) {
  T *ptr_to_cpp_obj = static_cast<T*>(R_ExternalPtrAddr(R_ptr));
  delete[] ptr_to_cpp_obj;
  R_ClearExternalPtr(R_ptr);
}

void delete_cpp_char_vec(SEXP R_ptr) {
  std::vector<char> *ptr_to_cpp_obj = static_cast<std::vector<char>*>(R_ExternalPtrAddr(R_ptr));
  delete ptr_to_cpp_obj;
  R_ClearExternalPtr(R_ptr);
}

// Note: MSVC has issues with Altrep classes, so they are disabled for it.
// See: https://github.com/lightgbm-org/LightGBM/pull/6213#issuecomment-2111025768
#ifdef _MSC_VER
#  define LGB_NO_ALTREP
#endif

#ifndef LGB_NO_ALTREP
SEXP make_altrepped_raw_vec(void *void_ptr) {
  std::unique_ptr<std::vector<char>> *ptr_to_cpp_vec = static_cast<std::unique_ptr<std::vector<char>>*>(void_ptr);
  SEXP R_ptr = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  SEXP R_raw = Rf_protect(R_new_altrep(lgb_altrepped_char_vec, R_NilValue, R_NilValue));

  R_SetExternalPtrAddr(R_ptr, ptr_to_cpp_vec->get());
  R_RegisterCFinalizerEx(R_ptr, delete_cpp_char_vec, TRUE);
  ptr_to_cpp_vec->release();

  R_set_altrep_data1(R_raw, R_ptr);
  Rf_unprotect(2);
  return R_raw;
}
#else
SEXP make_r_raw_vec(void *void_ptr) {
  std::unique_ptr<std::vector<char>> *ptr_to_cpp_vec = static_cast<std::unique_ptr<std::vector<char>>*>(void_ptr);
  R_xlen_t len = ptr_to_cpp_vec->get()->size();
  SEXP out = Rf_protect(Rf_allocVector(RAWSXP, len));
  std::copy(ptr_to_cpp_vec->get()->begin(), ptr_to_cpp_vec->get()->end(), reinterpret_cast<char*>(RAW(out)));
  Rf_unprotect(1);
  return out;
}
#define make_altrepped_raw_vec make_r_raw_vec
#endif

std::vector<char>* get_ptr_from_altrepped_raw(SEXP R_raw) {
  return static_cast<std::vector<char>*>(R_ExternalPtrAddr(R_altrep_data1(R_raw)));
}

R_xlen_t get_altrepped_raw_len(SEXP R_raw) {
  return get_ptr_from_altrepped_raw(R_raw)->size();
}

const void* get_altrepped_raw_dataptr_or_null(SEXP R_raw) {
  return get_ptr_from_altrepped_raw(R_raw)->data();
}

void* get_altrepped_raw_dataptr(SEXP R_raw, Rboolean writeable) {
  return get_ptr_from_altrepped_raw(R_raw)->data();
}

#ifndef LGB_NO_ALTREP
template <class T>
R_altrep_class_t get_altrep_class_for_type() {
  if (std::is_same<T, double>::value) {
    return lgb_altrepped_dbl_arr;
  } else {
    return lgb_altrepped_int_arr;
  }
}
#else
template <class T>
SEXPTYPE get_sexptype_class_for_type() {
  if (std::is_same<T, double>::value) {
    return REALSXP;
  } else {
    return INTSXP;
  }
}

template <class T>
T* get_r_vec_ptr(SEXP x) {
  if (std::is_same<T, double>::value) {
    return static_cast<T*>(static_cast<void*>(REAL(x)));
  } else {
    return static_cast<T*>(static_cast<void*>(INTEGER(x)));
  }
}
#endif

template <class T>
struct arr_and_len {
  T *arr;
  int64_t len;
};

#ifndef LGB_NO_ALTREP
template <class T>
SEXP make_altrepped_vec_from_arr(void *void_ptr) {
  T *arr = static_cast<arr_and_len<T>*>(void_ptr)->arr;
  uint64_t len = static_cast<arr_and_len<T>*>(void_ptr)->len;
  SEXP R_ptr = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  SEXP R_len = Rf_protect(Rf_allocVector(REALSXP, 1));
  SEXP R_vec = Rf_protect(R_new_altrep(get_altrep_class_for_type<T>(), R_NilValue, R_NilValue));

  REAL(R_len)[0] = static_cast<double>(len);
  R_SetExternalPtrAddr(R_ptr, arr);
  R_RegisterCFinalizerEx(R_ptr, delete_cpp_array<T>, TRUE);

  R_set_altrep_data1(R_vec, R_ptr);
  R_set_altrep_data2(R_vec, R_len);
  Rf_unprotect(3);
  return R_vec;
}
#else
template <class T>
SEXP make_R_vec_from_arr(void *void_ptr) {
  T *arr = static_cast<arr_and_len<T>*>(void_ptr)->arr;
  uint64_t len = static_cast<arr_and_len<T>*>(void_ptr)->len;
  SEXP out = Rf_protect(Rf_allocVector(get_sexptype_class_for_type<T>(), len));
  std::copy(arr, arr + len, get_r_vec_ptr<T>(out));
  Rf_unprotect(1);
  return out;
}
#define make_altrepped_vec_from_arr make_R_vec_from_arr
#endif

R_xlen_t get_altrepped_vec_len(SEXP R_vec) {
  return static_cast<R_xlen_t>(Rf_asReal(R_altrep_data2(R_vec)));
}

const void* get_altrepped_vec_dataptr_or_null(SEXP R_vec) {
  return R_ExternalPtrAddr(R_altrep_data1(R_vec));
}

void* get_altrepped_vec_dataptr(SEXP R_vec, Rboolean writeable) {
  return R_ExternalPtrAddr(R_altrep_data1(R_vec));
}

#define COL_MAJOR (0)

#define MAX_LENGTH_ERR_MSG 1024
char R_errmsg_buffer[MAX_LENGTH_ERR_MSG];
struct FLC_R_ErrorClass { SEXP cont_token; };
void FLC_R_save_exception_msg(const std::exception &err);
void FLC_R_save_exception_msg(const std::string &err);

#define R_API_BEGIN() \
  try {
#define R_API_END() } \
  catch(FLC_R_ErrorClass &cont) { R_ContinueUnwind(cont.cont_token); } \
  catch(std::exception& ex) { FLC_R_save_exception_msg(ex); } \
  catch(std::string& ex) { FLC_R_save_exception_msg(ex); } \
  catch(...) { Rf_error("unknown exception"); } \
  Rf_error("%s", R_errmsg_buffer); \
  return R_NilValue; /* <- won't be reached */

#define CHECK_CALL(x) \
  if ((x) != 0) { \
    throw std::runtime_error(FLC_GetLastError()); \
  }

// These are helper functions to allow doing a stack unwind
// after an R allocation error, which would trigger a long jump.
void FLC_R_save_exception_msg(const std::exception &err) {
  std::snprintf(R_errmsg_buffer, MAX_LENGTH_ERR_MSG, "%s\n", err.what());
}

void FLC_R_save_exception_msg(const std::string &err) {
  std::snprintf(R_errmsg_buffer, MAX_LENGTH_ERR_MSG, "%s\n", err.c_str());
}

// A count argument of a sparse-matrix entry point: a whole number in [0, INT32_MAX] (the C API takes int32 index
// pointers, so a valid sparse input never needs more). Rf_asInteger would turn a larger value into NA (INT_MIN) with
// only a warning, and the library then reported an unrelated error or, for a Dataset, accepted it.
int64_t SparseCountArg(SEXP value, const char* name) {
  const double v = Rf_asReal(value);
  if (!(v >= 0.0 && v <= static_cast<double>(std::numeric_limits<int32_t>::max())) || v != std::floor(v)) {
    Falcata::Log::Fatal("%s must be a whole number in [0, %d], got %g", name, std::numeric_limits<int32_t>::max(), v);
  }
  return static_cast<int64_t>(v);
}

// The element count of one sparse row, checked before the narrowing to the C API's int32 and before the data
// vector is touched (an ALTREP sequence would otherwise be materialized first).
int SparseRowNnz(SEXP data) {
  const R_xlen_t nnz = Rf_xlength(data);
  if (nnz > std::numeric_limits<int32_t>::max()) {
    Falcata::Log::Fatal("A sparse row cannot hold more than %d values, got %.0f", std::numeric_limits<int32_t>::max(),
               static_cast<double>(nnz));
  }
  return static_cast<int>(nnz);
}

SEXP wrapped_R_string(void *len) {
  return Rf_allocVector(STRSXP, *(reinterpret_cast<R_xlen_t*>(len)));
}

SEXP wrapped_R_raw(void *len) {
  return Rf_allocVector(RAWSXP, *(reinterpret_cast<R_xlen_t*>(len)));
}

SEXP wrapped_Rf_mkChar(void *txt) {
  return Rf_mkChar(reinterpret_cast<char*>(txt));
}

void throw_R_memerr(void *ptr_cont_token, Rboolean jump) {
  if (jump) {
    FLC_R_ErrorClass err{*(reinterpret_cast<SEXP*>(ptr_cont_token))};
    throw err;
  }
}

SEXP safe_R_string(R_xlen_t len, SEXP *cont_token) {
  return R_UnwindProtect(wrapped_R_string, reinterpret_cast<void*>(&len), throw_R_memerr, cont_token, *cont_token);
}

SEXP safe_R_raw(R_xlen_t len, SEXP *cont_token) {
  return R_UnwindProtect(wrapped_R_raw, reinterpret_cast<void*>(&len), throw_R_memerr, cont_token, *cont_token);
}

SEXP safe_R_mkChar(char *txt, SEXP *cont_token) {
  return R_UnwindProtect(wrapped_Rf_mkChar, reinterpret_cast<void*>(txt), throw_R_memerr, cont_token, *cont_token);
}

using Falcata::Common::Split;
using Falcata::Log;

SEXP FLC_HandleIsNull_R(SEXP handle) {
  return Rf_ScalarLogical(R_ExternalPtrAddr(handle) == NULL);
}

void _DatasetFinalizer(SEXP handle) {
  FLC_DatasetFree_R(handle);
}

SEXP FLC_NullBoosterHandleError_R() {
  Rf_error(
      "Attempting to use a Booster which no longer exists and/or cannot be restored. "
      "This can happen if the Booster's finalizer was called "
      "or if this Booster was saved through saveRDS() using 'serializable=FALSE'.");
  return R_NilValue;
}

void _AssertBoosterHandleNotNull(SEXP handle) {
  if (Rf_isNull(handle) || !R_ExternalPtrAddr(handle)) {
    FLC_NullBoosterHandleError_R();
  }
}

void _AssertDatasetHandleNotNull(SEXP handle) {
  if (Rf_isNull(handle) || !R_ExternalPtrAddr(handle)) {
    Rf_error(
      "Attempting to use a Dataset which no longer exists. "
      "This can happen if the Dataset's finalizer was called or if this Dataset was saved with saveRDS(). "
      "To avoid this error in the future, use lgb.Dataset.save() or Dataset$save_binary() to save falcata Datasets.");
  }
}

SEXP FLC_DatasetCreateFromFile_R(SEXP filename,
  SEXP parameters,
  SEXP reference) {
  R_API_BEGIN();
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  DatasetHandle handle = nullptr;
  DatasetHandle ref = nullptr;
  if (!Rf_isNull(reference)) {
    ref = R_ExternalPtrAddr(reference);
  }
  const char* filename_ptr = CHAR(Rf_protect(Rf_asChar(filename)));
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  CHECK_CALL(FLC_DatasetCreateFromFile(filename_ptr, parameters_ptr, ref, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _DatasetFinalizer, TRUE);
  Rf_unprotect(3);
  return ret;
  R_API_END();
}

SEXP FLC_DatasetCreateFromCSC_R(SEXP indptr,
  SEXP indices,
  SEXP data,
  SEXP num_indptr,
  SEXP nelem,
  SEXP num_row,
  SEXP parameters,
  SEXP reference) {
  R_API_BEGIN();
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  const int* p_indptr = INTEGER(indptr);
  const int* p_indices = INTEGER(indices);
  const double* p_data = REAL(data);
  int64_t nindptr = SparseCountArg(num_indptr, "num_indptr");
  int64_t ndata = SparseCountArg(nelem, "nelem");
  int64_t nrow = SparseCountArg(num_row, "num_row");
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  DatasetHandle handle = nullptr;
  DatasetHandle ref = nullptr;
  if (!Rf_isNull(reference)) {
    ref = R_ExternalPtrAddr(reference);
  }
  CHECK_CALL(FLC_DatasetCreateFromCSC(p_indptr, C_API_DTYPE_INT32, p_indices,
    p_data, C_API_DTYPE_FLOAT64, nindptr, ndata,
    nrow, parameters_ptr, ref, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _DatasetFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_DatasetCreateFromMat_R(SEXP data,
  SEXP num_row,
  SEXP num_col,
  SEXP parameters,
  SEXP reference) {
  R_API_BEGIN();
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  int32_t nrow = static_cast<int32_t>(Rf_asInteger(num_row));
  int32_t ncol = static_cast<int32_t>(Rf_asInteger(num_col));
  double* p_mat = REAL(data);
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  DatasetHandle handle = nullptr;
  DatasetHandle ref = nullptr;
  if (!Rf_isNull(reference)) {
    ref = R_ExternalPtrAddr(reference);
  }
  CHECK_CALL(FLC_DatasetCreateFromMat(p_mat, C_API_DTYPE_FLOAT64, nrow, ncol, COL_MAJOR,
    parameters_ptr, ref, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _DatasetFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_DatasetGetSubset_R(SEXP handle,
  SEXP used_row_indices,
  SEXP len_used_row_indices,
  SEXP parameters) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  int32_t len = static_cast<int32_t>(Rf_asInteger(len_used_row_indices));
  std::unique_ptr<int32_t[]> idxvec(new int32_t[len]);
  // convert from one-based to zero-based index
  const int *used_row_indices_ = INTEGER(used_row_indices);
#ifndef _MSC_VER
#pragma omp simd
#endif
  for (int32_t i = 0; i < len; ++i) {
    idxvec[i] = static_cast<int32_t>(used_row_indices_[i] - 1);
  }
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  DatasetHandle res = nullptr;
  CHECK_CALL(FLC_DatasetGetSubset(R_ExternalPtrAddr(handle),
    idxvec.get(), len, parameters_ptr,
    &res));
  R_SetExternalPtrAddr(ret, res);
  R_RegisterCFinalizerEx(ret, _DatasetFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_DatasetSetFeatureNames_R(SEXP handle,
  SEXP feature_names) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  auto vec_names = Split(CHAR(Rf_protect(Rf_asChar(feature_names))), '\t');
  int len = static_cast<int>(vec_names.size());
  std::unique_ptr<const char*[]> vec_sptr(new const char*[len]);
  for (int i = 0; i < len; ++i) {
    vec_sptr[i] = vec_names[i].c_str();
  }
  CHECK_CALL(FLC_DatasetSetFeatureNames(R_ExternalPtrAddr(handle),
    vec_sptr.get(), len));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetFeatureNames_R(SEXP handle) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  SEXP feature_names;
  int len = 0;
  CHECK_CALL(FLC_DatasetGetNumFeature(R_ExternalPtrAddr(handle), &len));
  const size_t reserved_string_size = 256;
  std::vector<std::vector<char>> names(len);
  std::vector<char*> ptr_names(len);
  for (int i = 0; i < len; ++i) {
    names[i].resize(reserved_string_size);
    ptr_names[i] = names[i].data();
  }
  int out_len;
  size_t required_string_size;
  CHECK_CALL(
    FLC_DatasetGetFeatureNames(
      R_ExternalPtrAddr(handle),
      len, &out_len,
      reserved_string_size, &required_string_size,
      ptr_names.data()));
  // if any feature names were larger than allocated size,
  // allow for a larger size and try again
  if (required_string_size > reserved_string_size) {
    for (int i = 0; i < len; ++i) {
      names[i].resize(required_string_size);
      ptr_names[i] = names[i].data();
    }
    CHECK_CALL(
      FLC_DatasetGetFeatureNames(
        R_ExternalPtrAddr(handle),
        len,
        &out_len,
        required_string_size,
        &required_string_size,
        ptr_names.data()));
  }
  CHECK_EQ(len, out_len);
  feature_names = Rf_protect(safe_R_string(static_cast<R_xlen_t>(len), &cont_token));
  for (int i = 0; i < len; ++i) {
    SET_STRING_ELT(feature_names, i, safe_R_mkChar(ptr_names[i], &cont_token));
  }
  Rf_unprotect(2);
  return feature_names;
  R_API_END();
}

SEXP FLC_DatasetSaveBinary_R(SEXP handle,
  SEXP filename) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  const char* filename_ptr = CHAR(Rf_protect(Rf_asChar(filename)));
  CHECK_CALL(FLC_DatasetSaveBinary(R_ExternalPtrAddr(handle),
    filename_ptr));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetFree_R(SEXP handle) {
  R_API_BEGIN();
  if (!Rf_isNull(handle) && R_ExternalPtrAddr(handle)) {
    CHECK_CALL(FLC_DatasetFree(R_ExternalPtrAddr(handle)));
    R_ClearExternalPtr(handle);
  }
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetSetField_R(SEXP handle,
  SEXP field_name,
  SEXP field_data,
  SEXP num_element) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  int len = Rf_asInteger(num_element);
  const char* name = CHAR(Rf_protect(Rf_asChar(field_name)));
  if (!strcmp("group", name) || !strcmp("query", name)) {
    CHECK_CALL(FLC_DatasetSetField(R_ExternalPtrAddr(handle), name, INTEGER(field_data), len, C_API_DTYPE_INT32));
  } else if (!strcmp("init_score", name)) {
    CHECK_CALL(FLC_DatasetSetField(R_ExternalPtrAddr(handle), name, REAL(field_data), len, C_API_DTYPE_FLOAT64));
  } else {
    std::unique_ptr<float[]> vec(new float[len]);
    std::copy(REAL(field_data), REAL(field_data) + len, vec.get());
    CHECK_CALL(FLC_DatasetSetField(R_ExternalPtrAddr(handle), name, vec.get(), len, C_API_DTYPE_FLOAT32));
  }
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetField_R(SEXP handle,
  SEXP field_name,
  SEXP field_data) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  const char* name = CHAR(Rf_protect(Rf_asChar(field_name)));
  int out_len = 0;
  int out_type = 0;
  const void* res;
  CHECK_CALL(FLC_DatasetGetField(R_ExternalPtrAddr(handle), name, &out_len, &res, &out_type));
  if (!strcmp("group", name) || !strcmp("query", name)) {
    auto p_data = reinterpret_cast<const int32_t*>(res);
    // convert from boundaries to size
    int *field_data_ = INTEGER(field_data);
#ifndef _MSC_VER
#pragma omp simd
#endif
    for (int i = 0; i < out_len - 1; ++i) {
      field_data_[i] = p_data[i + 1] - p_data[i];
    }
  } else if (!strcmp("init_score", name)) {
    auto p_data = reinterpret_cast<const double*>(res);
    std::copy(p_data, p_data + out_len, REAL(field_data));
  } else {
    // only label and weight reach here (Dataset$get_field() limits names to .INFO_KEYS()), both float32
    auto p_data = reinterpret_cast<const float*>(res);
    std::copy(p_data, p_data + out_len, REAL(field_data));
  }
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetFieldSize_R(SEXP handle,
  SEXP field_name,
  SEXP out) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  const char* name = CHAR(Rf_protect(Rf_asChar(field_name)));
  int out_len = 0;
  int out_type = 0;
  const void* res;
  CHECK_CALL(FLC_DatasetGetField(R_ExternalPtrAddr(handle), name, &out_len, &res, &out_type));
  if (!strcmp("group", name) || !strcmp("query", name)) {
    out_len -= 1;
  }
  INTEGER(out)[0] = out_len;
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetUpdateParamChecking_R(SEXP old_params,
  SEXP new_params) {
  R_API_BEGIN();
  const char* old_params_ptr = CHAR(Rf_protect(Rf_asChar(old_params)));
  const char* new_params_ptr = CHAR(Rf_protect(Rf_asChar(new_params)));
  CHECK_CALL(FLC_DatasetUpdateParamChecking(old_params_ptr, new_params_ptr));
  Rf_unprotect(2);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetNumData_R(SEXP handle, SEXP out) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  int nrow;
  CHECK_CALL(FLC_DatasetGetNumData(R_ExternalPtrAddr(handle), &nrow));
  INTEGER(out)[0] = nrow;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetNumFeature_R(SEXP handle,
  SEXP out) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  int nfeature;
  CHECK_CALL(FLC_DatasetGetNumFeature(R_ExternalPtrAddr(handle), &nfeature));
  INTEGER(out)[0] = nfeature;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_DatasetGetFeatureNumBin_R(SEXP handle, SEXP feature_idx, SEXP out) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(handle);
  int feature = Rf_asInteger(feature_idx);
  int nbins;
  CHECK_CALL(FLC_DatasetGetFeatureNumBin(R_ExternalPtrAddr(handle), feature, &nbins));
  INTEGER(out)[0] = nbins;
  return R_NilValue;
  R_API_END();
}

// --- start Booster interfaces

void _BoosterFinalizer(SEXP handle) {
  FLC_BoosterFree_R(handle);
}

SEXP FLC_BoosterFree_R(SEXP handle) {
  R_API_BEGIN();
  if (!Rf_isNull(handle) && R_ExternalPtrAddr(handle)) {
    CHECK_CALL(FLC_BoosterFree(R_ExternalPtrAddr(handle)));
    R_ClearExternalPtr(handle);
  }
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterCreate_R(SEXP train_data,
  SEXP parameters) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(train_data);
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  BoosterHandle handle = nullptr;
  CHECK_CALL(FLC_BoosterCreate(R_ExternalPtrAddr(train_data), parameters_ptr, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _BoosterFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterCreateContinued_R(SEXP train_data,
  SEXP init_model,
  SEXP parameters) {
  R_API_BEGIN();
  _AssertDatasetHandleNotNull(train_data);
  _AssertBoosterHandleNotNull(init_model);
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  BoosterHandle handle = nullptr;
  CHECK_CALL(FLC_BoosterCreateContinued(R_ExternalPtrAddr(train_data), R_ExternalPtrAddr(init_model), parameters_ptr,
                                        &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _BoosterFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterCreateFromModelfile_R(SEXP filename) {
  R_API_BEGIN();
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  int out_num_iterations = 0;
  const char* filename_ptr = CHAR(Rf_protect(Rf_asChar(filename)));
  BoosterHandle handle = nullptr;
  CHECK_CALL(FLC_BoosterCreateFromModelfile(filename_ptr, &out_num_iterations, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _BoosterFinalizer, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterLoadModelFromString_R(SEXP model_str) {
  R_API_BEGIN();
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  SEXP temp = NULL;
  int n_protected = 1;
  int out_num_iterations = 0;
  const char* model_str_ptr = nullptr;
  std::string raw_model;
  switch (TYPEOF(model_str)) {
    case RAWSXP: {
      raw_model.assign(reinterpret_cast<const char*>(RAW(model_str)), Rf_xlength(model_str));
      model_str_ptr = raw_model.c_str();
      break;
    }
    case CHARSXP: {
      model_str_ptr = reinterpret_cast<const char*>(CHAR(model_str));
      break;
    }
    case STRSXP: {
      if (Rf_xlength(model_str) != 1) {
        Log::Fatal("model_str must contain exactly one string");
      }
      temp = Rf_protect(STRING_ELT(model_str, 0));
      n_protected++;
      model_str_ptr = reinterpret_cast<const char*>(CHAR(temp));
      break;
    }
    default:
      Log::Fatal("model_str must be a raw vector or a string");
  }
  BoosterHandle handle = nullptr;
  CHECK_CALL(FLC_BoosterLoadModelFromString(model_str_ptr, &out_num_iterations, &handle));
  R_SetExternalPtrAddr(ret, handle);
  R_RegisterCFinalizerEx(ret, _BoosterFinalizer, TRUE);
  Rf_unprotect(n_protected);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterMerge_R(SEXP handle,
  SEXP other_handle) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  _AssertBoosterHandleNotNull(other_handle);
  CHECK_CALL(FLC_BoosterMerge(R_ExternalPtrAddr(handle), R_ExternalPtrAddr(other_handle)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterAddValidData_R(SEXP handle,
  SEXP valid_data) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  _AssertDatasetHandleNotNull(valid_data);
  CHECK_CALL(FLC_BoosterAddValidData(R_ExternalPtrAddr(handle), R_ExternalPtrAddr(valid_data)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterResetTrainingData_R(SEXP handle,
  SEXP train_data) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  _AssertDatasetHandleNotNull(train_data);
  CHECK_CALL(FLC_BoosterResetTrainingData(R_ExternalPtrAddr(handle), R_ExternalPtrAddr(train_data)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterResetParameter_R(SEXP handle,
  SEXP parameters) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  const char* parameters_ptr = CHAR(Rf_protect(Rf_asChar(parameters)));
  CHECK_CALL(FLC_BoosterResetParameter(R_ExternalPtrAddr(handle), parameters_ptr));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetNumClasses_R(SEXP handle,
  SEXP out) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int num_class;
  CHECK_CALL(FLC_BoosterGetNumClasses(R_ExternalPtrAddr(handle), &num_class));
  INTEGER(out)[0] = num_class;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetNumFeature_R(SEXP handle) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int out = 0;
  CHECK_CALL(FLC_BoosterGetNumFeature(R_ExternalPtrAddr(handle), &out));
  return Rf_ScalarInteger(out);
  R_API_END();
}

SEXP FLC_BoosterUpdateOneIter_R(SEXP handle) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int produced_empty_tree = 0;
  CHECK_CALL(FLC_BoosterUpdateOneIter(R_ExternalPtrAddr(handle), &produced_empty_tree));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterUpdateOneIterCustom_R(SEXP handle,
  SEXP grad,
  SEXP hess,
  SEXP len) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int produced_empty_tree = 0;
  int int_len = Rf_asInteger(len);
  std::unique_ptr<float[]> tgrad(new float[int_len]), thess(new float[int_len]);
  std::copy(REAL(grad), REAL(grad) + int_len, tgrad.get());
  std::copy(REAL(hess), REAL(hess) + int_len, thess.get());
  CHECK_CALL(FLC_BoosterUpdateOneIterCustom(R_ExternalPtrAddr(handle), tgrad.get(), thess.get(),
    &produced_empty_tree));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterRollbackOneIter_R(SEXP handle) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  CHECK_CALL(FLC_BoosterRollbackOneIter(R_ExternalPtrAddr(handle)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetOOBStopIterations_R(SEXP handle) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int out_len = 0;
  CHECK_CALL(FLC_BoosterGetOOBStopIterations(R_ExternalPtrAddr(handle), 0, &out_len, nullptr));
  SEXP out = PROTECT(Rf_allocVector(INTSXP, out_len));
  CHECK_CALL(FLC_BoosterGetOOBStopIterations(R_ExternalPtrAddr(handle), out_len, &out_len, INTEGER(out)));
  UNPROTECT(1);
  return out;
  R_API_END();
}

SEXP FLC_BoosterGetCurrentIteration_R(SEXP handle, SEXP out) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int out_iteration;
  CHECK_CALL(FLC_BoosterGetCurrentIteration(R_ExternalPtrAddr(handle), &out_iteration));
  INTEGER(out)[0] = out_iteration;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterNormalizeInitScore_R(SEXP handle, SEXP scores) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  SEXP out = PROTECT(Rf_duplicate(Rf_coerceVector(scores, REALSXP)));
  const R_xlen_t n = Rf_xlength(out);
  CHECK_CALL(FLC_BoosterNormalizeInitScore(R_ExternalPtrAddr(handle), REAL(out), static_cast<int64_t>(n)));
  UNPROTECT(1);
  return out;
  R_API_END();
}

SEXP FLC_BoosterNumModelPerIteration_R(SEXP handle, SEXP out) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int models_per_iter;
  CHECK_CALL(FLC_BoosterNumModelPerIteration(R_ExternalPtrAddr(handle), &models_per_iter));
  INTEGER(out)[0] = models_per_iter;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterNumberOfTotalModel_R(SEXP handle, SEXP out) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int total_models;
  CHECK_CALL(FLC_BoosterNumberOfTotalModel(R_ExternalPtrAddr(handle), &total_models));
  INTEGER(out)[0] = total_models;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetUpperBoundValue_R(SEXP handle,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  double* ptr_ret = REAL(out_result);
  CHECK_CALL(FLC_BoosterGetUpperBoundValue(R_ExternalPtrAddr(handle), ptr_ret));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetLowerBoundValue_R(SEXP handle,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  double* ptr_ret = REAL(out_result);
  CHECK_CALL(FLC_BoosterGetLowerBoundValue(R_ExternalPtrAddr(handle), ptr_ret));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetEvalNames_R(SEXP handle) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  SEXP eval_names;
  int len;
  CHECK_CALL(FLC_BoosterGetEvalCounts(R_ExternalPtrAddr(handle), &len));
  const size_t reserved_string_size = 128;
  std::vector<std::vector<char>> names(len);
  std::vector<char*> ptr_names(len);
  for (int i = 0; i < len; ++i) {
    names[i].resize(reserved_string_size);
    ptr_names[i] = names[i].data();
  }

  int out_len;
  size_t required_string_size;
  CHECK_CALL(
    FLC_BoosterGetEvalNames(
      R_ExternalPtrAddr(handle),
      len, &out_len,
      reserved_string_size, &required_string_size,
      ptr_names.data()));
  // if any eval names were larger than allocated size,
  // allow for a larger size and try again
  if (required_string_size > reserved_string_size) {
    for (int i = 0; i < len; ++i) {
      names[i].resize(required_string_size);
      ptr_names[i] = names[i].data();
    }
    CHECK_CALL(
      FLC_BoosterGetEvalNames(
        R_ExternalPtrAddr(handle),
        len,
        &out_len,
        required_string_size,
        &required_string_size,
        ptr_names.data()));
  }
  CHECK_EQ(out_len, len);
  eval_names = Rf_protect(safe_R_string(static_cast<R_xlen_t>(len), &cont_token));
  for (int i = 0; i < len; ++i) {
    SET_STRING_ELT(eval_names, i, safe_R_mkChar(ptr_names[i], &cont_token));
  }
  Rf_unprotect(2);
  return eval_names;
  R_API_END();
}

SEXP FLC_BoosterGetEval_R(SEXP handle,
  SEXP data_idx,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int len;
  CHECK_CALL(FLC_BoosterGetEvalCounts(R_ExternalPtrAddr(handle), &len));
  // the library writes len values: refuse a smaller buffer before it does
  if (Rf_xlength(out_result) < len) {
    Log::Fatal("out_result holds %.0f values, but the booster has %d evaluation results",
               static_cast<double>(Rf_xlength(out_result)), len);
  }
  double* ptr_ret = REAL(out_result);
  int out_len;
  CHECK_CALL(FLC_BoosterGetEval(R_ExternalPtrAddr(handle), Rf_asInteger(data_idx), &out_len, ptr_ret));
  CHECK_EQ(out_len, len);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetNumPredict_R(SEXP handle,
  SEXP data_idx,
  SEXP out) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int64_t len;
  CHECK_CALL(FLC_BoosterGetNumPredict(R_ExternalPtrAddr(handle), Rf_asInteger(data_idx), &len));
  if (len > std::numeric_limits<int>::max()) {
    Log::Fatal("Prediction length exceeds the R integer limit");
  }
  INTEGER(out)[0] = static_cast<int>(len);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterGetPredict_R(SEXP handle,
  SEXP data_idx,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  double* ptr_ret = REAL(out_result);
  int64_t out_len;
  CHECK_CALL(FLC_BoosterGetPredict(R_ExternalPtrAddr(handle), Rf_asInteger(data_idx), &out_len, ptr_ret));
  return R_NilValue;
  R_API_END();
}

int GetPredictType(SEXP is_rawscore, SEXP is_leafidx, SEXP is_predcontrib) {
  int pred_type = C_API_PREDICT_NORMAL;
  if (Rf_asInteger(is_rawscore)) {
    pred_type = C_API_PREDICT_RAW_SCORE;
  }
  if (Rf_asInteger(is_leafidx)) {
    pred_type = C_API_PREDICT_LEAF_INDEX;
  }
  const int contrib_flag = Rf_asInteger(is_predcontrib);
  if (contrib_flag == 2) {
    pred_type = C_API_PREDICT_INTERACTIONS;
  } else if (contrib_flag) {
    pred_type = C_API_PREDICT_CONTRIB;
  }
  return pred_type;
}

SEXP FLC_BoosterPredictForFile_R(SEXP handle,
  SEXP data_filename,
  SEXP data_has_header,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP result_filename) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  const char* data_filename_ptr = CHAR(Rf_protect(Rf_asChar(data_filename)));
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  const char* result_filename_ptr = CHAR(Rf_protect(Rf_asChar(result_filename)));
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  CHECK_CALL(FLC_BoosterPredictForFile(R_ExternalPtrAddr(handle), data_filename_ptr,
    Rf_asInteger(data_has_header), pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), parameter_ptr,
    result_filename_ptr));
  Rf_unprotect(3);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterCalcNumPredict_R(SEXP handle,
  SEXP num_row,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP out_len) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  int64_t len = 0;
  CHECK_CALL(FLC_BoosterCalcNumPredict(R_ExternalPtrAddr(handle), Rf_asInteger(num_row),
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), &len));
  if (len > std::numeric_limits<int>::max()) {
    Log::Fatal("Prediction length exceeds the R integer limit");
  }
  INTEGER(out_len)[0] = static_cast<int>(len);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterPredictForCSC_R(SEXP handle,
  SEXP indptr,
  SEXP indices,
  SEXP data,
  SEXP num_indptr,
  SEXP nelem,
  SEXP num_row,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  const int* p_indptr = INTEGER(indptr);
  const int32_t* p_indices = reinterpret_cast<const int32_t*>(INTEGER(indices));
  const double* p_data = REAL(data);
  int64_t nindptr = SparseCountArg(num_indptr, "num_indptr");
  int64_t ndata = SparseCountArg(nelem, "nelem");
  int64_t nrow = SparseCountArg(num_row, "num_row");
  double* ptr_ret = REAL(out_result);
  int64_t out_len;
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  CHECK_CALL(FLC_BoosterPredictForCSC(R_ExternalPtrAddr(handle),
    p_indptr, C_API_DTYPE_INT32, p_indices,
    p_data, C_API_DTYPE_FLOAT64, nindptr, ndata,
    nrow, pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), parameter_ptr, &out_len, ptr_ret));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterPredictForCSR_R(SEXP handle,
  SEXP indptr,
  SEXP indices,
  SEXP data,
  SEXP ncols,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  int64_t out_len;
  CHECK_CALL(FLC_BoosterPredictForCSR(R_ExternalPtrAddr(handle),
    INTEGER(indptr), C_API_DTYPE_INT32, INTEGER(indices),
    REAL(data), C_API_DTYPE_FLOAT64,
    Rf_xlength(indptr), Rf_xlength(data), Rf_asInteger(ncols),
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    parameter_ptr, &out_len, REAL(out_result)));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterPredictForCSRSingleRow_R(SEXP handle,
  SEXP indices,
  SEXP data,
  SEXP ncols,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  int nnz = SparseRowNnz(data);
  const int indptr[] = {0, nnz};
  int64_t out_len;
  CHECK_CALL(FLC_BoosterPredictForCSRSingleRow(R_ExternalPtrAddr(handle),
    indptr, C_API_DTYPE_INT32, INTEGER(indices),
    REAL(data), C_API_DTYPE_FLOAT64,
    2, nnz, Rf_asInteger(ncols),
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    parameter_ptr, &out_len, REAL(out_result)));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

void FLC_FastConfigFree_wrapped(SEXP handle) {
  FLC_FastConfigFree(static_cast<FastConfigHandle*>(R_ExternalPtrAddr(handle)));
}

SEXP FLC_BoosterPredictForCSRSingleRowFastInit_R(SEXP handle,
  SEXP ncols,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  FastConfigHandle out_fastConfig;
  CHECK_CALL(FLC_BoosterPredictForCSRSingleRowFastInit(R_ExternalPtrAddr(handle),
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    C_API_DTYPE_FLOAT64, Rf_asInteger(ncols),
    parameter_ptr, &out_fastConfig));
  R_SetExternalPtrAddr(ret, out_fastConfig);
  R_RegisterCFinalizerEx(ret, FLC_FastConfigFree_wrapped, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterPredictForCSRSingleRowFast_R(SEXP handle_fastConfig,
  SEXP indices,
  SEXP data,
  SEXP out_result) {
  R_API_BEGIN();
  if (Rf_isNull(handle_fastConfig) || R_ExternalPtrAddr(handle_fastConfig) == nullptr) {
    Log::Fatal("FastConfig handle is null; initialize fast prediction before predicting");
  }
  int nnz = SparseRowNnz(data);
  const int indptr[] = {0, nnz};
  int64_t out_len;
  CHECK_CALL(FLC_BoosterPredictForCSRSingleRowFast(R_ExternalPtrAddr(handle_fastConfig),
    indptr, C_API_DTYPE_INT32, INTEGER(indices),
    REAL(data),
    2, nnz,
    &out_len, REAL(out_result)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterPredictForMat_R(SEXP handle,
  SEXP data,
  SEXP num_row,
  SEXP num_col,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  int32_t nrow = static_cast<int32_t>(Rf_asInteger(num_row));
  int32_t ncol = static_cast<int32_t>(Rf_asInteger(num_col));
  const double* p_mat = REAL(data);
  double* ptr_ret = REAL(out_result);
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  int64_t out_len;
#ifdef USE_METAL
  int device_mode = 1;  // Preserve CPU default unless caller opts into Metal or auto.
  int deterministic = 0;
  std::string forwarded_params;
  if (parameter_ptr != nullptr && parameter_ptr[0] != '\0') {
    auto param_map = Falcata::Config::Str2Map(parameter_ptr);
    Falcata::ParameterAlias::KeyAliasTransform(&param_map);
    std::string req_dev;
    Falcata::Config::GetString(param_map, "device_type", &req_dev);
    std::transform(req_dev.begin(), req_dev.end(), req_dev.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (req_dev == "metal") {
      device_mode = 3;
    } else if (req_dev == "auto") {
      device_mode = 0;
    }
    bool det_flag = false;
    if (Falcata::Config::GetBool(param_map, "deterministic", &det_flag) && det_flag) {
      deterministic = 1;
    }
    if (device_mode != 1) {
      // Strip device/device_type routing tokens before forwarding so Config::SetForPrediction
      // does not reject device_type=auto (even under strict_params=true).
      for (const auto& token : Falcata::Common::Split(parameter_ptr, " \t\n\r")) {
        if (token.empty()) continue;
        const size_t eq = token.find('=');
        if (eq != std::string::npos) {
          std::string key = token.substr(0, eq);
          std::transform(key.begin(), key.end(), key.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
          if (key == "device" || key == "device_type") {
            continue;
          }
        }
        if (!forwarded_params.empty()) {
          forwarded_params.push_back(' ');
        }
        forwarded_params.append(token);
      }
    }
  }
  if (device_mode != 1) {
    CHECK_CALL(FLC_BoosterPredictForMatAutoEx(R_ExternalPtrAddr(handle),
      p_mat, C_API_DTYPE_FLOAT64, static_cast<int64_t>(nrow), ncol, COL_MAJOR,
      pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
      forwarded_params.c_str(), device_mode, deterministic, nullptr,
      nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
      &out_len, ptr_ret));
  } else {
    CHECK_CALL(FLC_BoosterPredictForMat(R_ExternalPtrAddr(handle),
      p_mat, C_API_DTYPE_FLOAT64, nrow, ncol, COL_MAJOR,
      pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), parameter_ptr, &out_len, ptr_ret));
  }
#else
  CHECK_CALL(FLC_BoosterPredictForMat(R_ExternalPtrAddr(handle),
    p_mat, C_API_DTYPE_FLOAT64, nrow, ncol, COL_MAJOR,
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), parameter_ptr, &out_len, ptr_ret));
#endif
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

struct SparseOutputPointers {
  void* indptr;
  int32_t* indices;
  void* data;
  SparseOutputPointers(void* indptr, int32_t* indices, void* data)
  : indptr(indptr), indices(indices), data(data) {}
};

void delete_SparseOutputPointers(SparseOutputPointers *ptr) {
  FLC_BoosterFreePredictSparse(ptr->indptr, ptr->indices, ptr->data, C_API_DTYPE_INT32, C_API_DTYPE_FLOAT64);
  delete ptr;
}

SEXP FLC_BoosterPredictSparseOutput_R(SEXP handle,
  SEXP indptr,
  SEXP indices,
  SEXP data,
  SEXP is_csr,
  SEXP nrows,
  SEXP ncols,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  const char* out_names[] = {"indptr", "indices", "data", ""};
  SEXP out = Rf_protect(Rf_mkNamed(VECSXP, out_names));
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));

  int64_t out_len[2];
  void *out_indptr;
  int32_t *out_indices;
  void *out_data;

  CHECK_CALL(FLC_BoosterPredictSparseOutput(R_ExternalPtrAddr(handle),
    INTEGER(indptr), C_API_DTYPE_INT32, INTEGER(indices),
    REAL(data), C_API_DTYPE_FLOAT64,
    Rf_xlength(indptr), Rf_xlength(data),
    Rf_asLogical(is_csr)? Rf_asInteger(ncols) : Rf_asInteger(nrows),
    C_API_PREDICT_CONTRIB, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    parameter_ptr,
    Rf_asLogical(is_csr)? C_API_MATRIX_TYPE_CSR : C_API_MATRIX_TYPE_CSC,
    out_len, &out_indptr, &out_indices, &out_data));

  std::unique_ptr<SparseOutputPointers, decltype(&delete_SparseOutputPointers)> pointers_struct = {
    new SparseOutputPointers(
      out_indptr,
      out_indices,
      out_data),
    &delete_SparseOutputPointers
  };

  arr_and_len<int> indptr_str{static_cast<int*>(out_indptr), out_len[1]};
  SET_VECTOR_ELT(
    out, 0,
    R_UnwindProtect(make_altrepped_vec_from_arr<int>,
      static_cast<void*>(&indptr_str), throw_R_memerr, &cont_token, cont_token));
  pointers_struct->indptr = nullptr;

  arr_and_len<int> indices_str{static_cast<int*>(out_indices), out_len[0]};
  SET_VECTOR_ELT(
    out, 1,
    R_UnwindProtect(make_altrepped_vec_from_arr<int>,
      static_cast<void*>(&indices_str), throw_R_memerr, &cont_token, cont_token));
  pointers_struct->indices = nullptr;

  arr_and_len<double> data_str{static_cast<double*>(out_data), out_len[0]};
  SET_VECTOR_ELT(
    out, 2,
    R_UnwindProtect(make_altrepped_vec_from_arr<double>,
      static_cast<void*>(&data_str), throw_R_memerr, &cont_token, cont_token));
  pointers_struct->data = nullptr;

  Rf_unprotect(3);
  return out;
  R_API_END();
}

SEXP FLC_BoosterPredictForMatSingleRow_R(SEXP handle,
  SEXP data,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter,
  SEXP out_result) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  double* ptr_ret = REAL(out_result);
  int64_t out_len;
  CHECK_CALL(FLC_BoosterPredictForMatSingleRow(R_ExternalPtrAddr(handle),
    REAL(data), C_API_DTYPE_FLOAT64, Rf_xlength(data), 1,
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    parameter_ptr, &out_len, ptr_ret));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterPredictForMatSingleRowFastInit_R(SEXP handle,
  SEXP ncols,
  SEXP is_rawscore,
  SEXP is_leafidx,
  SEXP is_predcontrib,
  SEXP start_iteration,
  SEXP num_iteration,
  SEXP parameter) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int pred_type = GetPredictType(is_rawscore, is_leafidx, is_predcontrib);
  SEXP ret = Rf_protect(R_MakeExternalPtr(nullptr, R_NilValue, R_NilValue));
  const char* parameter_ptr = CHAR(Rf_protect(Rf_asChar(parameter)));
  FastConfigHandle out_fastConfig;
  CHECK_CALL(FLC_BoosterPredictForMatSingleRowFastInit(R_ExternalPtrAddr(handle),
    pred_type, Rf_asInteger(start_iteration), Rf_asInteger(num_iteration),
    C_API_DTYPE_FLOAT64, Rf_asInteger(ncols),
    parameter_ptr, &out_fastConfig));
  R_SetExternalPtrAddr(ret, out_fastConfig);
  R_RegisterCFinalizerEx(ret, FLC_FastConfigFree_wrapped, TRUE);
  Rf_unprotect(2);
  return ret;
  R_API_END();
}

SEXP FLC_BoosterPredictForMatSingleRowFast_R(SEXP handle_fastConfig,
  SEXP data,
  SEXP out_result) {
  R_API_BEGIN();
  if (Rf_isNull(handle_fastConfig) || R_ExternalPtrAddr(handle_fastConfig) == nullptr) {
    Log::Fatal("FastConfig handle is null; initialize fast prediction before predicting");
  }
  int64_t out_len;
  CHECK_CALL(FLC_BoosterPredictForMatSingleRowFast(R_ExternalPtrAddr(handle_fastConfig),
    REAL(data), &out_len, REAL(out_result)));
  return R_NilValue;
  R_API_END();
}

SEXP FLC_BoosterSaveModel_R(SEXP handle,
  SEXP num_iteration,
  SEXP feature_importance_type,
  SEXP filename,
  SEXP start_iteration) {
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  const char* filename_ptr = CHAR(Rf_protect(Rf_asChar(filename)));
  CHECK_CALL(FLC_BoosterSaveModel(R_ExternalPtrAddr(handle), Rf_asInteger(start_iteration), Rf_asInteger(num_iteration), Rf_asInteger(feature_importance_type), filename_ptr));
  Rf_unprotect(1);
  return R_NilValue;
  R_API_END();
}

// Note: for some reason, MSVC crashes when an error is thrown here
// if the buffer variable is defined as 'std::unique_ptr<std::vector<char>>',
// but not if it is defined as '<std::vector<char>'.
#ifndef _MSC_VER
SEXP FLC_BoosterSaveModelToString_R(SEXP handle,
  SEXP num_iteration,
  SEXP feature_importance_type,
  SEXP start_iteration) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int64_t out_len = 0;
  int64_t buf_len = 1024 * 1024;
  int num_iter = Rf_asInteger(num_iteration);
  int start_iter = Rf_asInteger(start_iteration);
  int importance_type = Rf_asInteger(feature_importance_type);
  std::unique_ptr<std::vector<char>> inner_char_buf(new std::vector<char>(buf_len));
  CHECK_CALL(FLC_BoosterSaveModelToString(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, buf_len, &out_len, inner_char_buf->data()));
  inner_char_buf->resize(out_len);
  if (out_len > buf_len) {
    CHECK_CALL(FLC_BoosterSaveModelToString(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, out_len, &out_len, inner_char_buf->data()));
  }
  SEXP out = R_UnwindProtect(make_altrepped_raw_vec, &inner_char_buf, throw_R_memerr, &cont_token, cont_token);
  Rf_unprotect(1);
  return out;
  R_API_END();
}
#else
SEXP FLC_BoosterSaveModelToString_R(SEXP handle,
  SEXP num_iteration,
  SEXP feature_importance_type,
  SEXP start_iteration) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  int64_t out_len = 0;
  int64_t buf_len = 1024 * 1024;
  int num_iter = Rf_asInteger(num_iteration);
  int start_iter = Rf_asInteger(start_iteration);
  int importance_type = Rf_asInteger(feature_importance_type);
  std::vector<char> inner_char_buf(buf_len);
  CHECK_CALL(FLC_BoosterSaveModelToString(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, buf_len, &out_len, inner_char_buf.data()));
  SEXP model_str = Rf_protect(safe_R_raw(out_len, &cont_token));
  // if the model string was larger than the initial buffer, call the function again, writing directly to the R object
  if (out_len > buf_len) {
    CHECK_CALL(FLC_BoosterSaveModelToString(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, out_len, &out_len, reinterpret_cast<char*>(RAW(model_str))));
  } else {
    std::copy(inner_char_buf.begin(), inner_char_buf.begin() + out_len, reinterpret_cast<char*>(RAW(model_str)));
  }
  Rf_unprotect(2);
  return model_str;
  R_API_END();
}
#endif

SEXP FLC_BoosterDumpModel_R(SEXP handle,
  SEXP num_iteration,
  SEXP feature_importance_type,
  SEXP start_iteration) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  SEXP model_str;
  int64_t out_len = 0;
  // FLC_BoosterDumpModel serializes the whole model on every call and reports the size it needs, so a buffer that
  // is too small costs a second full serialization. Start from a large, uninitialized buffer: the pages a dump does
  // not write are never touched, so the reserve is free, and a dump of up to 64 MiB takes one call (the old 1 MiB
  // zero-filled start serialized every larger model twice).
  int64_t buf_len = 64 * 1024 * 1024;
  int num_iter = Rf_asInteger(num_iteration);
  int start_iter = Rf_asInteger(start_iteration);
  int importance_type = Rf_asInteger(feature_importance_type);
  std::unique_ptr<char[]> inner_char_buf(new char[buf_len]);
  CHECK_CALL(FLC_BoosterDumpModel(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, buf_len, &out_len, inner_char_buf.get()));
  // if the model string was larger than the initial buffer, allocate a bigger buffer and try again
  if (out_len > buf_len) {
    buf_len = out_len;
    inner_char_buf.reset(new char[buf_len]);
    CHECK_CALL(FLC_BoosterDumpModel(R_ExternalPtrAddr(handle), start_iter, num_iter, importance_type, buf_len, &out_len, inner_char_buf.get()));
  }
  model_str = Rf_protect(safe_R_string(static_cast<R_xlen_t>(1), &cont_token));
  SET_STRING_ELT(model_str, 0, safe_R_mkChar(inner_char_buf.get(), &cont_token));
  Rf_unprotect(2);
  return model_str;
  R_API_END();
}

SEXP FLC_DumpParamAliases_R() {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  SEXP aliases_str;
  int64_t out_len = 0;
  int64_t buf_len = 1024 * 1024;
  std::vector<char> inner_char_buf(buf_len);
  CHECK_CALL(FLC_DumpParamAliases(buf_len, &out_len, inner_char_buf.data()));
  // if aliases string was larger than the initial buffer, allocate a bigger buffer and try again
  if (out_len > buf_len) {
    inner_char_buf.resize(out_len);
    CHECK_CALL(FLC_DumpParamAliases(out_len, &out_len, inner_char_buf.data()));
  }
  aliases_str = Rf_protect(safe_R_string(static_cast<R_xlen_t>(1), &cont_token));
  SET_STRING_ELT(aliases_str, 0, safe_R_mkChar(inner_char_buf.data(), &cont_token));
  Rf_unprotect(2);
  return aliases_str;
  R_API_END();
}

SEXP FLC_BoosterGetLoadedParam_R(SEXP handle) {
  SEXP cont_token = Rf_protect(R_MakeUnwindCont());
  R_API_BEGIN();
  _AssertBoosterHandleNotNull(handle);
  SEXP params_str;
  int64_t out_len = 0;
  int64_t buf_len = 1024 * 1024;
  std::vector<char> inner_char_buf(buf_len);
  CHECK_CALL(FLC_BoosterGetLoadedParam(R_ExternalPtrAddr(handle), buf_len, &out_len, inner_char_buf.data()));
  // if aliases string was larger than the initial buffer, allocate a bigger buffer and try again
  if (out_len > buf_len) {
    inner_char_buf.resize(out_len);
    CHECK_CALL(FLC_BoosterGetLoadedParam(R_ExternalPtrAddr(handle), out_len, &out_len, inner_char_buf.data()));
  }
  params_str = Rf_protect(safe_R_string(static_cast<R_xlen_t>(1), &cont_token));
  SET_STRING_ELT(params_str, 0, safe_R_mkChar(inner_char_buf.data(), &cont_token));
  Rf_unprotect(2);
  return params_str;
  R_API_END();
}

SEXP FLC_GetMaxThreads_R(SEXP out) {
  R_API_BEGIN();
  int num_threads;
  CHECK_CALL(FLC_GetMaxThreads(&num_threads));
  INTEGER(out)[0] = num_threads;
  return R_NilValue;
  R_API_END();
}

SEXP FLC_SetMaxThreads_R(SEXP num_threads) {
  R_API_BEGIN();
  int new_num_threads = Rf_asInteger(num_threads);
  CHECK_CALL(FLC_SetMaxThreads(new_num_threads));
  return R_NilValue;
  R_API_END();
}

static void FLC_RangerForestFinalizer_R(SEXP ptr) {
  if (!R_ExternalPtrAddr(ptr)) return;
  FLC_RangerForestFree(R_ExternalPtrAddr(ptr));
  R_ClearExternalPtr(ptr);
}

static std::vector<float> RMatToRowMajorFloat(SEXP x_mat, int32_t* out_nrow, int32_t* out_ncol) {
  SEXP dims = Rf_getAttrib(x_mat, R_DimSymbol);
  const int32_t nrow = INTEGER(dims)[0];
  const int32_t ncol = INTEGER(dims)[1];
  *out_nrow = nrow;
  *out_ncol = ncol;
  std::vector<float> buf(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  const double* src = REAL(x_mat);
  for (int32_t c = 0; c < ncol; ++c) {
    const double* col = src + static_cast<size_t>(c) * static_cast<size_t>(nrow);
    for (int32_t r = 0; r < nrow; ++r) {
      const double v = col[r];
      buf[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)] =
          ISNA(v) ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(v);
    }
  }
  return buf;
}

SEXP FLC_RangerForestFit_R(
    SEXP x_mat,
    SEXP y_vec,
    SEXP int_params,
    SEXP dbl_params,
    SEXP case_weights,
    SEXP class_weights,
    SEXP per_class_sample_frac,
    SEXP split_select_weights,
    SEXP always_split_vars,
    SEXP is_categorical) {
  R_API_BEGIN();
  int32_t nrow = 0, ncol = 0;
  std::vector<float> x_buf = RMatToRowMajorFloat(x_mat, &nrow, &ncol);
  std::vector<float> y_buf(static_cast<size_t>(nrow));
  const double* y_src = REAL(y_vec);
  for (int32_t r = 0; r < nrow; ++r) y_buf[static_cast<size_t>(r)] = static_cast<float>(y_src[r]);

  const int* ip = INTEGER(int_params);
  const double* dp = REAL(dbl_params);
  // ip: [num_classes, task_type, split_rule, num_trees, mtry, min_node_size, max_depth, max_bin,
  //      replace, num_random_splits, importance_mode, scale_perm, local_imp, quantreg, keep_inbag,
  //      holdout, respect_unordered, seed, num_threads, device_type, gpu_device_id, ssw_per_tree]
  std::vector<float> cw_buf;
  const float* cw_ptr = nullptr;
  if (!Rf_isNull(case_weights)) {
    cw_buf.resize(static_cast<size_t>(nrow));
    const double* s = REAL(case_weights);
    for (int32_t r = 0; r < nrow; ++r) cw_buf[static_cast<size_t>(r)] = static_cast<float>(s[r]);
    cw_ptr = cw_buf.data();
  }
  const double* clw_ptr = Rf_isNull(class_weights) ? nullptr : REAL(class_weights);
  const double* pcsf_ptr = Rf_isNull(per_class_sample_frac) ? nullptr : REAL(per_class_sample_frac);
  const double* ssw_ptr = Rf_isNull(split_select_weights) ? nullptr : REAL(split_select_weights);
  const int32_t* asv_ptr = Rf_isNull(always_split_vars) ? nullptr : reinterpret_cast<const int32_t*>(INTEGER(always_split_vars));
  const int32_t n_asv = Rf_isNull(always_split_vars) ? 0 : static_cast<int32_t>(Rf_length(always_split_vars));
  std::vector<uint8_t> cat_buf;
  const uint8_t* cat_ptr = nullptr;
  if (!Rf_isNull(is_categorical)) {
    cat_buf.resize(static_cast<size_t>(ncol));
    const int* s = INTEGER(is_categorical);
    for (int32_t c = 0; c < ncol; ++c) cat_buf[static_cast<size_t>(c)] = static_cast<uint8_t>(s[c] != 0 ? 1 : 0);
    cat_ptr = cat_buf.data();
  }

  RangerForestHandle handle = nullptr;
  CHECK_CALL(FLC_RangerForestFit(
      x_buf.data(), y_buf.data(), nrow, ncol,
      ip[0], ip[1], ip[2], ip[3], ip[4], ip[5], ip[6], ip[7], ip[8],
      dp[0], ip[9], dp[1], dp[2], ip[10], ip[11], ip[12], ip[13], ip[14],
      ip[15], ip[16], static_cast<uint32_t>(ip[17]), ip[18], ip[19], ip[20],
      cw_ptr, clw_ptr, pcsf_ptr, ssw_ptr, ip[21], asv_ptr, n_asv, cat_ptr,
      &handle));

  SEXP ext_ptr = PROTECT(R_MakeExternalPtr(handle, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ext_ptr, FLC_RangerForestFinalizer_R, TRUE);

  int32_t out_n = 0, out_p = 0, out_c = 0, out_t = 0, out_cuda = 0;
  double oob_err = 0.0;
  CHECK_CALL(FLC_RangerForestGetMeta(handle, &out_n, &out_p, &out_c, &out_t, &out_cuda, &oob_err));

  const int32_t is_reg = (ip[1] == 0) ? 1 : 0;
  const int32_t oob_dim = is_reg ? 1 : out_c;
  SEXP r_oob = PROTECT(is_reg ? Rf_allocVector(REALSXP, out_n) : Rf_allocMatrix(REALSXP, out_n, out_c));
  SEXP r_imp = PROTECT(Rf_allocVector(REALSXP, out_p));
  SEXP r_imp_norm = PROTECT(Rf_allocVector(REALSXP, out_p));
  SEXP r_local = PROTECT(ip[12] != 0 ? Rf_allocMatrix(REALSXP, out_n, out_p) : R_NilValue);
  SEXP r_inbag = PROTECT(ip[14] != 0 ? Rf_allocMatrix(INTSXP, out_n, out_t) : R_NilValue);

  std::vector<double> oob_rm(static_cast<size_t>(out_n) * static_cast<size_t>(oob_dim));
  std::vector<double> loc_rm;
  if (ip[12] != 0) loc_rm.resize(static_cast<size_t>(out_n) * static_cast<size_t>(out_p));
  std::vector<uint16_t> inbag_rm;
  if (ip[14] != 0) inbag_rm.resize(static_cast<size_t>(out_n) * static_cast<size_t>(out_t));

  CHECK_CALL(FLC_RangerForestGetOutputs(
      handle, oob_rm.data(), REAL(r_imp), REAL(r_imp_norm),
      ip[12] != 0 ? loc_rm.data() : nullptr,
      ip[14] != 0 ? inbag_rm.data() : nullptr));

  double* oob_dst = REAL(r_oob);
  for (int32_t c = 0; c < oob_dim; ++c) {
    for (int32_t r = 0; r < out_n; ++r) {
      oob_dst[static_cast<size_t>(c) * static_cast<size_t>(out_n) + static_cast<size_t>(r)] =
          oob_rm[static_cast<size_t>(r) * static_cast<size_t>(oob_dim) + static_cast<size_t>(c)];
    }
  }
  if (ip[12] != 0) {
    double* ldst = REAL(r_local);
    for (int32_t c = 0; c < out_p; ++c) {
      for (int32_t r = 0; r < out_n; ++r) {
        ldst[static_cast<size_t>(c) * static_cast<size_t>(out_n) + static_cast<size_t>(r)] =
            loc_rm[static_cast<size_t>(r) * static_cast<size_t>(out_p) + static_cast<size_t>(c)];
      }
    }
  }
  if (ip[14] != 0) {
    int* idst = INTEGER(r_inbag);
    for (int32_t t = 0; t < out_t; ++t) {
      for (int32_t r = 0; r < out_n; ++r) {
        idst[static_cast<size_t>(t) * static_cast<size_t>(out_n) + static_cast<size_t>(r)] =
            static_cast<int>(inbag_rm[static_cast<size_t>(r) * static_cast<size_t>(out_t) + static_cast<size_t>(t)]);
      }
    }
  }

  SEXP res = PROTECT(Rf_allocVector(VECSXP, 8));
  SEXP names = PROTECT(Rf_allocVector(STRSXP, 8));
  SET_VECTOR_ELT(res, 0, ext_ptr);       SET_STRING_ELT(names, 0, Rf_mkChar("handle"));
  SET_VECTOR_ELT(res, 1, r_oob);         SET_STRING_ELT(names, 1, Rf_mkChar("predictions"));
  SET_VECTOR_ELT(res, 2, Rf_ScalarReal(oob_err)); SET_STRING_ELT(names, 2, Rf_mkChar("prediction.error"));
  SET_VECTOR_ELT(res, 3, r_imp);         SET_STRING_ELT(names, 3, Rf_mkChar("variable.importance"));
  SET_VECTOR_ELT(res, 4, r_imp_norm);    SET_STRING_ELT(names, 4, Rf_mkChar("variable.importance.normalized"));
  SET_VECTOR_ELT(res, 5, r_local);       SET_STRING_ELT(names, 5, Rf_mkChar("variable.importance.local"));
  SET_VECTOR_ELT(res, 6, r_inbag);       SET_STRING_ELT(names, 6, Rf_mkChar("inbag.counts"));
  SET_VECTOR_ELT(res, 7, Rf_ScalarLogical(out_cuda != 0)); SET_STRING_ELT(names, 7, Rf_mkChar("used.cuda"));
  Rf_setAttrib(res, R_NamesSymbol, names);
  UNPROTECT(8);
  return res;
  R_API_END();
}

SEXP FLC_RangerForestPredict_R(SEXP handle, SEXP x_mat, SEXP se_mode, SEXP num_threads) {
  R_API_BEGIN();
  RangerForestHandle h = R_ExternalPtrAddr(handle);
  int32_t out_n = 0, out_p = 0, out_c = 0, out_t = 0, out_cuda = 0;
  double oob_err = 0.0;
  CHECK_CALL(FLC_RangerForestGetMeta(h, &out_n, &out_p, &out_c, &out_t, &out_cuda, &oob_err));
  int32_t nrow = 0, ncol = 0;
  std::vector<float> x_buf = RMatToRowMajorFloat(x_mat, &nrow, &ncol);
  const int32_t sm = Rf_asInteger(se_mode);
  const int32_t nt = Rf_asInteger(num_threads);
  const int32_t out_dim = out_c;
  std::vector<double> preds_rm(static_cast<size_t>(nrow) * static_cast<size_t>(out_dim));
  std::vector<double> se_rm;
  if (sm != 0) se_rm.resize(static_cast<size_t>(nrow) * static_cast<size_t>(out_dim));
  CHECK_CALL(FLC_RangerForestPredict(h, x_buf.data(), nrow, sm, nt, preds_rm.data(),
                                     sm != 0 ? se_rm.data() : nullptr));

  SEXP r_pred = PROTECT(out_dim == 1 ? Rf_allocVector(REALSXP, nrow) : Rf_allocMatrix(REALSXP, nrow, out_dim));
  SEXP r_se = PROTECT(sm == 0 ? R_NilValue : (out_dim == 1 ? Rf_allocVector(REALSXP, nrow) : Rf_allocMatrix(REALSXP, nrow, out_dim)));
  double* pdst = REAL(r_pred);
  for (int32_t c = 0; c < out_dim; ++c) {
    for (int32_t r = 0; r < nrow; ++r) {
      pdst[static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r)] =
          preds_rm[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)];
    }
  }
  if (sm != 0) {
    double* sdst = REAL(r_se);
    for (int32_t c = 0; c < out_dim; ++c) {
      for (int32_t r = 0; r < nrow; ++r) {
        sdst[static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r)] =
            se_rm[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)];
      }
    }
  }
  SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
  SEXP names = PROTECT(Rf_allocVector(STRSXP, 2));
  SET_VECTOR_ELT(res, 0, r_pred); SET_STRING_ELT(names, 0, Rf_mkChar("predictions"));
  SET_VECTOR_ELT(res, 1, r_se);   SET_STRING_ELT(names, 1, Rf_mkChar("se"));
  Rf_setAttrib(res, R_NamesSymbol, names);
  UNPROTECT(4);
  return res;
  R_API_END();
}

SEXP FLC_RangerForestPredictTerminalNodes_R(SEXP handle, SEXP x_mat, SEXP num_threads) {
  R_API_BEGIN();
  RangerForestHandle h = R_ExternalPtrAddr(handle);
  int32_t out_n = 0, out_p = 0, out_c = 0, out_t = 0, out_cuda = 0;
  double oob_err = 0.0;
  CHECK_CALL(FLC_RangerForestGetMeta(h, &out_n, &out_p, &out_c, &out_t, &out_cuda, &oob_err));
  int32_t nrow = 0, ncol = 0;
  std::vector<float> x_buf = RMatToRowMajorFloat(x_mat, &nrow, &ncol);
  std::vector<int32_t> nodes_rm(static_cast<size_t>(nrow) * static_cast<size_t>(out_t));
  CHECK_CALL(FLC_RangerForestPredictTerminalNodes(h, x_buf.data(), nrow, Rf_asInteger(num_threads), nodes_rm.data()));
  SEXP r_mat = PROTECT(Rf_allocMatrix(INTSXP, nrow, out_t));
  int* dst = INTEGER(r_mat);
  for (int32_t t = 0; t < out_t; ++t) {
    for (int32_t r = 0; r < nrow; ++r) {
      dst[static_cast<size_t>(t) * static_cast<size_t>(nrow) + static_cast<size_t>(r)] =
          nodes_rm[static_cast<size_t>(r) * static_cast<size_t>(out_t) + static_cast<size_t>(t)];
    }
  }
  UNPROTECT(1);
  return r_mat;
  R_API_END();
}

SEXP FLC_RangerForestPredictQuantiles_R(SEXP handle, SEXP x_mat, SEXP quantiles, SEXP num_threads) {
  R_API_BEGIN();
  RangerForestHandle h = R_ExternalPtrAddr(handle);
  int32_t nrow = 0, ncol = 0;
  std::vector<float> x_buf = RMatToRowMajorFloat(x_mat, &nrow, &ncol);
  const int32_t nq = static_cast<int32_t>(Rf_length(quantiles));
  std::vector<double> q_rm(static_cast<size_t>(nrow) * static_cast<size_t>(nq));
  CHECK_CALL(FLC_RangerForestPredictQuantiles(h, x_buf.data(), nrow, REAL(quantiles), nq,
                                              Rf_asInteger(num_threads), q_rm.data()));
  SEXP r_mat = PROTECT(Rf_allocMatrix(REALSXP, nrow, nq));
  double* dst = REAL(r_mat);
  for (int32_t q = 0; q < nq; ++q) {
    for (int32_t r = 0; r < nrow; ++r) {
      dst[static_cast<size_t>(q) * static_cast<size_t>(nrow) + static_cast<size_t>(r)] =
          q_rm[static_cast<size_t>(r) * static_cast<size_t>(nq) + static_cast<size_t>(q)];
    }
  }
  UNPROTECT(1);
  return r_mat;
  R_API_END();
}

SEXP FLC_RangerForestGetTreeInfo_R(SEXP handle, SEXP tree_idx) {
  R_API_BEGIN();
  RangerForestHandle h = R_ExternalPtrAddr(handle);
  int32_t out_n = 0, out_p = 0, out_c = 0, out_t = 0, out_cuda = 0;
  double oob_err = 0.0;
  CHECK_CALL(FLC_RangerForestGetMeta(h, &out_n, &out_p, &out_c, &out_t, &out_cuda, &oob_err));
  const int32_t tidx = Rf_asInteger(tree_idx);
  int32_t nn = 0;
  CHECK_CALL(FLC_RangerForestGetTreeInfo(h, tidx, &nn, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr));
  SEXP r_left = PROTECT(Rf_allocVector(INTSXP, nn));
  SEXP r_right = PROTECT(Rf_allocVector(INTSXP, nn));
  SEXP r_sfeat = PROTECT(Rf_allocVector(INTSXP, nn));
  SEXP r_sthr = PROTECT(Rf_allocVector(REALSXP, nn));
  SEXP r_lcnt = PROTECT(Rf_allocVector(INTSXP, nn));
  SEXP r_vals = PROTECT(out_c == 1 ? Rf_allocVector(REALSXP, nn) : Rf_allocMatrix(REALSXP, nn, out_c));
  std::vector<uint8_t> defl(static_cast<size_t>(nn));
  std::vector<uint8_t> iscat(static_cast<size_t>(nn));
  std::vector<double> vals_rm(static_cast<size_t>(nn) * static_cast<size_t>(out_c));
  CHECK_CALL(FLC_RangerForestGetTreeInfo(
      h, tidx, &nn,
      reinterpret_cast<int32_t*>(INTEGER(r_left)),
      reinterpret_cast<int32_t*>(INTEGER(r_right)),
      reinterpret_cast<int32_t*>(INTEGER(r_sfeat)),
      REAL(r_sthr), defl.data(), iscat.data(),
      reinterpret_cast<int32_t*>(INTEGER(r_lcnt)),
      vals_rm.data()));
  double* vdst = REAL(r_vals);
  for (int32_t c = 0; c < out_c; ++c) {
    for (int32_t r = 0; r < nn; ++r) {
      vdst[static_cast<size_t>(c) * static_cast<size_t>(nn) + static_cast<size_t>(r)] =
          vals_rm[static_cast<size_t>(r) * static_cast<size_t>(out_c) + static_cast<size_t>(c)];
    }
  }
  SEXP res = PROTECT(Rf_allocVector(VECSXP, 6));
  SEXP names = PROTECT(Rf_allocVector(STRSXP, 6));
  SET_VECTOR_ELT(res, 0, r_left);  SET_STRING_ELT(names, 0, Rf_mkChar("leftChild"));
  SET_VECTOR_ELT(res, 1, r_right); SET_STRING_ELT(names, 1, Rf_mkChar("rightChild"));
  SET_VECTOR_ELT(res, 2, r_sfeat); SET_STRING_ELT(names, 2, Rf_mkChar("splitvarID"));
  SET_VECTOR_ELT(res, 3, r_sthr);  SET_STRING_ELT(names, 3, Rf_mkChar("splitval"));
  SET_VECTOR_ELT(res, 4, r_lcnt);  SET_STRING_ELT(names, 4, Rf_mkChar("leafCount"));
  SET_VECTOR_ELT(res, 5, r_vals);  SET_STRING_ELT(names, 5, Rf_mkChar("prediction"));
  Rf_setAttrib(res, R_NamesSymbol, names);
  UNPROTECT(8);
  return res;
  R_API_END();
}

// .Call() calls
static const R_CallMethodDef CallEntries[] = {
  {"FLC_HandleIsNull_R"                         , (DL_FUNC) &FLC_HandleIsNull_R                         , 1},
  {"FLC_DatasetCreateFromFile_R"                , (DL_FUNC) &FLC_DatasetCreateFromFile_R                , 3},
  {"FLC_DatasetCreateFromCSC_R"                 , (DL_FUNC) &FLC_DatasetCreateFromCSC_R                 , 8},
  {"FLC_DatasetCreateFromMat_R"                 , (DL_FUNC) &FLC_DatasetCreateFromMat_R                 , 5},
  {"FLC_DatasetGetSubset_R"                     , (DL_FUNC) &FLC_DatasetGetSubset_R                     , 4},
  {"FLC_DatasetSetFeatureNames_R"               , (DL_FUNC) &FLC_DatasetSetFeatureNames_R               , 2},
  {"FLC_DatasetGetFeatureNames_R"               , (DL_FUNC) &FLC_DatasetGetFeatureNames_R               , 1},
  {"FLC_DatasetSaveBinary_R"                    , (DL_FUNC) &FLC_DatasetSaveBinary_R                    , 2},
  {"FLC_DatasetFree_R"                          , (DL_FUNC) &FLC_DatasetFree_R                          , 1},
  {"FLC_DatasetSetField_R"                      , (DL_FUNC) &FLC_DatasetSetField_R                      , 4},
  {"FLC_DatasetGetFieldSize_R"                  , (DL_FUNC) &FLC_DatasetGetFieldSize_R                  , 3},
  {"FLC_DatasetGetField_R"                      , (DL_FUNC) &FLC_DatasetGetField_R                      , 3},
  {"FLC_DatasetUpdateParamChecking_R"           , (DL_FUNC) &FLC_DatasetUpdateParamChecking_R           , 2},
  {"FLC_DatasetGetNumData_R"                    , (DL_FUNC) &FLC_DatasetGetNumData_R                    , 2},
  {"FLC_DatasetGetNumFeature_R"                 , (DL_FUNC) &FLC_DatasetGetNumFeature_R                 , 2},
  {"FLC_DatasetGetFeatureNumBin_R"              , (DL_FUNC) &FLC_DatasetGetFeatureNumBin_R              , 3},
  {"FLC_BoosterCreate_R"                        , (DL_FUNC) &FLC_BoosterCreate_R                        , 2},
  {"FLC_BoosterCreateContinued_R"               , (DL_FUNC) &FLC_BoosterCreateContinued_R               , 3},
  {"FLC_BoosterFree_R"                          , (DL_FUNC) &FLC_BoosterFree_R                          , 1},
  {"FLC_BoosterCreateFromModelfile_R"           , (DL_FUNC) &FLC_BoosterCreateFromModelfile_R           , 1},
  {"FLC_BoosterLoadModelFromString_R"           , (DL_FUNC) &FLC_BoosterLoadModelFromString_R           , 1},
  {"FLC_BoosterMerge_R"                         , (DL_FUNC) &FLC_BoosterMerge_R                         , 2},
  {"FLC_BoosterAddValidData_R"                  , (DL_FUNC) &FLC_BoosterAddValidData_R                  , 2},
  {"FLC_BoosterResetTrainingData_R"             , (DL_FUNC) &FLC_BoosterResetTrainingData_R             , 2},
  {"FLC_BoosterResetParameter_R"                , (DL_FUNC) &FLC_BoosterResetParameter_R                , 2},
  {"FLC_BoosterGetNumClasses_R"                 , (DL_FUNC) &FLC_BoosterGetNumClasses_R                 , 2},
  {"FLC_BoosterGetNumFeature_R"                 , (DL_FUNC) &FLC_BoosterGetNumFeature_R                 , 1},
  {"FLC_BoosterGetLoadedParam_R"                , (DL_FUNC) &FLC_BoosterGetLoadedParam_R                , 1},
  {"FLC_BoosterUpdateOneIter_R"                 , (DL_FUNC) &FLC_BoosterUpdateOneIter_R                 , 1},
  {"FLC_BoosterUpdateOneIterCustom_R"           , (DL_FUNC) &FLC_BoosterUpdateOneIterCustom_R           , 4},
  {"FLC_BoosterRollbackOneIter_R"               , (DL_FUNC) &FLC_BoosterRollbackOneIter_R               , 1},
  {"FLC_BoosterGetCurrentIteration_R"           , (DL_FUNC) &FLC_BoosterGetCurrentIteration_R           , 2},
  {"FLC_BoosterNormalizeInitScore_R"            , (DL_FUNC) &FLC_BoosterNormalizeInitScore_R            , 2},
  {"FLC_BoosterGetOOBStopIterations_R"          , (DL_FUNC) &FLC_BoosterGetOOBStopIterations_R          , 1},
  {"FLC_BoosterNumModelPerIteration_R"          , (DL_FUNC) &FLC_BoosterNumModelPerIteration_R          , 2},
  {"FLC_BoosterNumberOfTotalModel_R"            , (DL_FUNC) &FLC_BoosterNumberOfTotalModel_R            , 2},
  {"FLC_BoosterGetUpperBoundValue_R"            , (DL_FUNC) &FLC_BoosterGetUpperBoundValue_R            , 2},
  {"FLC_BoosterGetLowerBoundValue_R"            , (DL_FUNC) &FLC_BoosterGetLowerBoundValue_R            , 2},
  {"FLC_BoosterGetEvalNames_R"                  , (DL_FUNC) &FLC_BoosterGetEvalNames_R                  , 1},
  {"FLC_BoosterGetEval_R"                       , (DL_FUNC) &FLC_BoosterGetEval_R                       , 3},
  {"FLC_BoosterGetNumPredict_R"                 , (DL_FUNC) &FLC_BoosterGetNumPredict_R                 , 3},
  {"FLC_BoosterGetPredict_R"                    , (DL_FUNC) &FLC_BoosterGetPredict_R                    , 3},
  {"FLC_BoosterPredictForFile_R"                , (DL_FUNC) &FLC_BoosterPredictForFile_R                , 10},
  {"FLC_BoosterCalcNumPredict_R"                , (DL_FUNC) &FLC_BoosterCalcNumPredict_R                , 8},
  {"FLC_BoosterPredictForCSC_R"                 , (DL_FUNC) &FLC_BoosterPredictForCSC_R                 , 14},
  {"FLC_BoosterPredictForCSR_R"                 , (DL_FUNC) &FLC_BoosterPredictForCSR_R                 , 12},
  {"FLC_BoosterPredictForCSRSingleRow_R"        , (DL_FUNC) &FLC_BoosterPredictForCSRSingleRow_R        , 11},
  {"FLC_BoosterPredictForCSRSingleRowFastInit_R", (DL_FUNC) &FLC_BoosterPredictForCSRSingleRowFastInit_R, 8},
  {"FLC_BoosterPredictForCSRSingleRowFast_R"    , (DL_FUNC) &FLC_BoosterPredictForCSRSingleRowFast_R    , 4},
  {"FLC_BoosterPredictSparseOutput_R"           , (DL_FUNC) &FLC_BoosterPredictSparseOutput_R           , 10},
  {"FLC_BoosterPredictForMat_R"                 , (DL_FUNC) &FLC_BoosterPredictForMat_R                 , 11},
  {"FLC_BoosterPredictForMatSingleRow_R"        , (DL_FUNC) &FLC_BoosterPredictForMatSingleRow_R        , 9},
  {"FLC_BoosterPredictForMatSingleRowFastInit_R", (DL_FUNC) &FLC_BoosterPredictForMatSingleRowFastInit_R, 8},
  {"FLC_BoosterPredictForMatSingleRowFast_R"    , (DL_FUNC) &FLC_BoosterPredictForMatSingleRowFast_R    , 3},
  {"FLC_BoosterSaveModel_R"                     , (DL_FUNC) &FLC_BoosterSaveModel_R                     , 5},
  {"FLC_BoosterSaveModelToString_R"             , (DL_FUNC) &FLC_BoosterSaveModelToString_R             , 4},
  {"FLC_BoosterDumpModel_R"                     , (DL_FUNC) &FLC_BoosterDumpModel_R                     , 4},
  {"FLC_NullBoosterHandleError_R"               , (DL_FUNC) &FLC_NullBoosterHandleError_R               , 0},
  {"FLC_DumpParamAliases_R"                     , (DL_FUNC) &FLC_DumpParamAliases_R                     , 0},
  {"FLC_GetMaxThreads_R"                        , (DL_FUNC) &FLC_GetMaxThreads_R                        , 1},
  {"FLC_SetMaxThreads_R"                        , (DL_FUNC) &FLC_SetMaxThreads_R                        , 1},
  {"FLC_RangerForestFit_R"                      , (DL_FUNC) &FLC_RangerForestFit_R                      , 10},
  {"FLC_RangerForestPredict_R"                  , (DL_FUNC) &FLC_RangerForestPredict_R                  , 4},
  {"FLC_RangerForestPredictTerminalNodes_R"     , (DL_FUNC) &FLC_RangerForestPredictTerminalNodes_R     , 3},
  {"FLC_RangerForestPredictQuantiles_R"         , (DL_FUNC) &FLC_RangerForestPredictQuantiles_R         , 4},
  {"FLC_RangerForestGetTreeInfo_R"              , (DL_FUNC) &FLC_RangerForestGetTreeInfo_R              , 2},
  {NULL, NULL, 0}
};

FALCATA_C_EXPORT void R_init_falcata(DllInfo *dll);

void R_init_falcata(DllInfo *dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);

#ifndef LGB_NO_ALTREP
  lgb_altrepped_char_vec = R_make_altraw_class("lgb_altrepped_char_vec", "falcata", dll);
  R_set_altrep_Length_method(lgb_altrepped_char_vec, get_altrepped_raw_len);
  R_set_altvec_Dataptr_method(lgb_altrepped_char_vec, get_altrepped_raw_dataptr);
  R_set_altvec_Dataptr_or_null_method(lgb_altrepped_char_vec, get_altrepped_raw_dataptr_or_null);

  lgb_altrepped_int_arr = R_make_altinteger_class("lgb_altrepped_int_arr", "falcata", dll);
  R_set_altrep_Length_method(lgb_altrepped_int_arr, get_altrepped_vec_len);
  R_set_altvec_Dataptr_method(lgb_altrepped_int_arr, get_altrepped_vec_dataptr);
  R_set_altvec_Dataptr_or_null_method(lgb_altrepped_int_arr, get_altrepped_vec_dataptr_or_null);

  lgb_altrepped_dbl_arr = R_make_altreal_class("lgb_altrepped_dbl_arr", "falcata", dll);
  R_set_altrep_Length_method(lgb_altrepped_dbl_arr, get_altrepped_vec_len);
  R_set_altvec_Dataptr_method(lgb_altrepped_dbl_arr, get_altrepped_vec_dataptr);
  R_set_altvec_Dataptr_or_null_method(lgb_altrepped_dbl_arr, get_altrepped_vec_dataptr_or_null);
#endif
}
