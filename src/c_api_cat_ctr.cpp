/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>

#include <cinttypes>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "io/cat_ctr_transform.hpp"
#ifdef USE_CUDA
#include "io/cuda/cuda_pool_transform.hpp"
#endif  // USE_CUDA
#ifdef USE_METAL
#include "io/metal/metal_cat_ctr.hpp"
#include "metal/metal_context.hpp"
#endif  // USE_METAL

using Falcata::FLC_APIHandleException;

int FLC_CatCTRFitTransform(const void* data,
                           int data_type,
                           int64_t nrow,
                           int32_t ncol,
                           int is_row_major,
                           const int32_t* cat_cols,
                           int32_t num_cat_cols,
                           const double* y,
                           const double* sample_weight,
                           const uint8_t* fold_ids,
                           int max_order,
                           int max_pairs,
                           const double* priors,
                           int num_priors,
                           int n_perms,
                           uint64_t seed,
                           int num_threads,
                           int out_dtype,
                           int copy_orig,
                           void* out_ctr,
                           int64_t out_ctr_len,
                           int32_t* out_num_cols,
                           CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTRPoolAndTransform(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, sample_weight, fold_ids,
      max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads, out_dtype, copy_orig,
      out_ctr, out_ctr_len, out_num_cols, &pool);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRFitTransformMulticlass(const void* data,
                                     int data_type,
                                     int64_t nrow,
                                     int32_t ncol,
                                     int is_row_major,
                                     const int32_t* cat_cols,
                                     int32_t num_cat_cols,
                                     const double* y,
                                     int32_t num_classes,
                                     const double* sample_weight,
                                     const uint8_t* fold_ids,
                                     int max_order,
                                     int max_pairs,
                                     const double* priors,
                                     int num_priors,
                                     int n_perms,
                                     uint64_t seed,
                                     int num_threads,
                                     int out_dtype,
                                     int copy_orig,
                                     void* out_ctr,
                                     int64_t out_ctr_len,
                                     int32_t* out_num_cols,
                                     CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTRPoolAndTransform(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, sample_weight, fold_ids,
      max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads, out_dtype, copy_orig,
      out_ctr, out_ctr_len, out_num_cols, &pool, num_classes);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRFitTransformV3(const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             const int32_t* cat_cols,
                             int32_t num_cat_cols,
                             const int32_t* num_cols,
                             int32_t num_num_cols,
                             const double* y,
                             int32_t num_classes,
                             const double* sample_weight,
                             const uint8_t* fold_ids,
                             int max_order,
                             int max_pairs,
                             int32_t max_rsfc_specs,
                             double rsfc_min_gain,
                             const double* priors,
                             int num_priors,
                             int n_perms,
                             uint64_t seed,
                             int num_threads,
                             int out_dtype,
                             int copy_orig,
                             void* out_ctr,
                             int64_t out_ctr_len,
                             int32_t* out_num_cols,
                             CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTRPoolAndTransform(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, sample_weight, fold_ids,
      max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads, out_dtype, copy_orig,
      out_ctr, out_ctr_len, out_num_cols, &pool, num_classes, num_cols, num_num_cols, max_rsfc_specs, rsfc_min_gain);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRFitTransformEx(const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             const int32_t* cat_cols,
                             int32_t num_cat_cols,
                             const int32_t* num_cols,
                             int32_t num_num_cols,
                             const double* y,
                             int32_t num_classes,
                             const double* sample_weight,
                             const uint8_t* fold_ids,
                             int max_order,
                             int max_pairs,
                             int pair_selection_mode,
                             int32_t max_rsfc_specs,
                             double rsfc_min_gain,
                             const double* priors,
                             int num_priors,
                             int n_perms,
                             uint64_t seed,
                             int num_threads,
                             int use_cuda,
                             int gpu_device_id,
                             int out_dtype,
                             int copy_orig,
                             void* out_ctr,
                             int64_t out_ctr_len,
                             int32_t* out_num_cols,
                             CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTRPoolAndTransform(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, sample_weight, fold_ids,
      max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads, out_dtype, copy_orig,
      out_ctr, out_ctr_len, out_num_cols, &pool, num_classes, num_cols, num_num_cols, max_rsfc_specs, rsfc_min_gain,
      use_cuda, gpu_device_id, pair_selection_mode);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRFitOrderedPerms(const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              const int32_t* cat_cols,
                              int32_t num_cat_cols,
                              const double* y,
                              int32_t num_classes,
                              const double* sample_weight,
                              int max_order,
                              int max_pairs,
                              const double* priors,
                              int num_priors,
                              int n_perms,
                              uint64_t seed,
                              int num_threads,
                              int use_cuda,
                              int gpu_device_id,
                              int out_dtype,
                              int copy_orig,
                              void* const* out_perms,
                              int64_t out_perm_len,
                              int32_t* out_num_cols,
                              CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTROrderedPerms(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, num_classes,
      sample_weight, max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads,
      use_cuda, gpu_device_id, out_dtype, copy_orig, out_perms, out_perm_len, out_num_cols, &pool);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRFitOrderedPermsEx(const void* data,
                                int data_type,
                                int64_t nrow,
                                int32_t ncol,
                                int is_row_major,
                                const int32_t* cat_cols,
                                int32_t num_cat_cols,
                                const double* y,
                                int32_t num_classes,
                                const double* sample_weight,
                                int max_order,
                                int max_pairs,
                                int pair_selection_mode,
                                const double* priors,
                                int num_priors,
                                int n_perms,
                                uint64_t seed,
                                int num_threads,
                                int use_cuda,
                                int gpu_device_id,
                                int out_dtype,
                                int copy_orig,
                                void* const* out_perms,
                                int64_t out_perm_len,
                                int32_t* out_num_cols,
                                CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool;
  Falcata::FitCatCTROrderedPerms(
      data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols, y, num_classes,
      sample_weight, max_order, max_pairs, priors, num_priors, n_perms, seed, num_threads,
      use_cuda, gpu_device_id, out_dtype, copy_orig, out_perms, out_perm_len, out_num_cols, &pool,
      pair_selection_mode);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}

int FLC_CatCTRTransform(CatCTRPoolHandle pool_handle,
                        const void* data,
                        int data_type,
                        int64_t nrow,
                        int32_t ncol,
                        int is_row_major,
                        int copy_orig,
                        int out_dtype,
                        void* out,
                        int num_threads) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  Falcata::TransformCatCTRPoolCPU(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                  num_threads);
  API_END();
}

int FLC_CatCTRTransformEx(CatCTRPoolHandle pool_handle,
                          const void* data,
                          int data_type,
                          int64_t nrow,
                          int32_t ncol,
                          int is_row_major,
                          int copy_orig,
                          int out_dtype,
                          void* out,
                          int num_threads,
                          int device_mode,
                          int gpu_device_id) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  if (device_mode < -1 || device_mode > 2) {
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: device_mode (%d) must be -1 (auto), 0 (CPU), 1 (CUDA), or 2 (Metal)",
                        device_mode);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow < 0) {
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: nrow (%" PRId64 ") must be >= 0", nrow);
  }
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  if (device_mode == 1) {
#ifdef USE_CUDA
    Falcata::TransformCatCTRPoolCUDA(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
        num_threads, gpu_device_id);
    return 0;
#else
    (void)gpu_device_id;
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: device_mode=1 (CUDA) requires a CUDA-enabled Falcata build.");
#endif  // USE_CUDA
  }
  if (device_mode == 2) {
#ifdef USE_METAL
    if (!Falcata::metal::HasMetalDevice()) {
      Falcata::Log::Fatal("FLC_CatCTRTransformEx: Apple Metal GPU is not available.");
    }
    if (nrow == 0) {
      return 0;
    }
    Falcata::TransformCatCTRPoolMetal(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out);
    return 0;
#else
    Falcata::Log::Fatal("FLC_CatCTRTransformEx: Apple Metal backend requires a Metal-enabled Falcata build.");
#endif  // USE_METAL
  }
  if (nrow == 0) {
    return 0;
  }
#ifdef USE_METAL
  const int64_t total_entries = pool->TotalEntries();
  const int64_t work_lookups =
      (pool->num_specs > 0 && nrow <= std::numeric_limits<int64_t>::max() / static_cast<int64_t>(pool->num_specs))
          ? (nrow * static_cast<int64_t>(pool->num_specs))
          : std::numeric_limits<int64_t>::max();
  if (device_mode == -1 && nrow >= 2048 && work_lookups >= (total_entries / 2) &&
      Falcata::CanTransformCatCTRMetal(*pool, nrow, ncol, data_type, copy_orig, out_dtype)) {
    Falcata::TransformCatCTRPoolMetal(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out);
    return 0;
  }
#endif  // USE_METAL
  Falcata::TransformCatCTRPoolCPU(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                  num_threads);
  API_END();
}

int FLC_CatCTRFitNestedFold(CatCTRPoolHandle pool_handle,
                            const void* data,
                            int data_type,
                            int64_t nrow,
                            int32_t ncol,
                            int is_row_major,
                            const double* y,
                            const double* sample_weight,
                            const uint8_t* outer_fold_ids,
                            int target_fold,
                            int inner_nfold,
                            uint64_t seed,
                            int num_threads,
                            int out_dtype,
                            int copy_orig,
                            void* out_ctr,
                            int64_t out_ctr_len) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  Falcata::FitNestedCatCTRFold(*pool, data, data_type, nrow, ncol, is_row_major, y, sample_weight, outer_fold_ids,
                               target_fold, inner_nfold, seed, num_threads, out_dtype, copy_orig, out_ctr, out_ctr_len);
  API_END();
}

int FLC_CatCTRPoolGetInfo(CatCTRPoolHandle pool_handle,
                          int32_t* out_num_raw_features,
                          int32_t* out_num_ctr_features,
                          int32_t* out_num_specs,
                          int64_t* out_total_entries) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  if (out_num_raw_features != nullptr) *out_num_raw_features = pool->num_raw_features;
  if (out_num_ctr_features != nullptr) *out_num_ctr_features = pool->num_ctr_features;
  if (out_num_specs != nullptr) *out_num_specs = pool->num_specs;
  if (out_total_entries != nullptr) *out_total_entries = pool->TotalEntries();
  API_END();
}

int FLC_CatCTRPoolGetNumTargets(CatCTRPoolHandle pool_handle,
                                int32_t* out_num_targets) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  CHECK_NOTNULL(out_num_targets);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  *out_num_targets = pool->num_targets;
  API_END();
}

int FLC_CatCTRPoolGetNumRSFCSpecs(CatCTRPoolHandle pool_handle,
                                  int32_t* out_num_rsfc_specs) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  CHECK_NOTNULL(out_num_rsfc_specs);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  *out_num_rsfc_specs = pool->NumRSFCSpecs();
  API_END();
}

int FLC_CatCTRPoolFree(CatCTRPoolHandle pool_handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::EmbeddedCatCTRPool*>(pool_handle);
  API_END();
}

int FLC_BoosterSetCatCTRPool(BoosterHandle handle, CatCTRPoolHandle pool_handle) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  auto* ref_booster = reinterpret_cast<Falcata::Booster*>(handle);
  if (pool_handle == nullptr) {
    ref_booster->SetCatCTRPool(nullptr);
  } else {
    const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
    ref_booster->SetCatCTRPool(pool->Clone());
  }
  API_END();
}

int FLC_BoosterHasCatCTRPool(BoosterHandle handle,
                             int* out_has_pool,
                             int32_t* out_num_raw_features,
                             int32_t* out_num_ctr_features) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* ref_booster = reinterpret_cast<const Falcata::Booster*>(handle);
  int32_t num_raw = 0;
  int32_t num_ctr = 0;
  const bool has = ref_booster->GetCatCTRPoolInfo(&num_raw, &num_ctr);
  if (out_has_pool != nullptr) *out_has_pool = has ? 1 : 0;
  if (out_num_raw_features != nullptr) *out_num_raw_features = num_raw;
  if (out_num_ctr_features != nullptr) *out_num_ctr_features = num_ctr;
  API_END();
}

int FLC_CatCTRPoolToString(CatCTRPoolHandle pool_handle,
                           int64_t buffer_len,
                           int64_t* out_len,
                           char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  CHECK_NOTNULL(out_len);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedCatCTRPool*>(pool_handle);
  std::string text;
  pool->AppendToModelString(&text);
  const int64_t req = static_cast<int64_t>(text.size()) + 1;
  *out_len = req;
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_str);
    if (buffer_len < req) {
      Falcata::Log::Fatal("FLC_CatCTRPoolToString: buffer_len (%" PRId64 ") < required (%" PRId64 ")",
                          buffer_len, req);
    }
    std::memcpy(out_str, text.data(), text.size());
    out_str[text.size()] = '\0';
  }
  API_END();
}

int FLC_CatCTRPoolFromString(const char* pool_str,
                             CatCTRPoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(pool_str);
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  const char* p = pool_str;
  const char* end = pool_str + std::strlen(pool_str);
  bool in_section = false;
  bool closed = false;
  std::vector<std::string> lines;
  while (p < end) {
    const auto line_len = Falcata::Common::GetLine(p);
    if (line_len > 0) {
      std::string line(p, line_len);
      if (!in_section) {
        if (line == "cat_ctr_pool:") {
          in_section = true;
        }
      } else {
        if (line == "end of cat_ctr_pool") {
          closed = true;
          break;
        }
        lines.push_back(std::move(line));
      }
    }
    p += line_len;
    p = Falcata::Common::SkipNewLine(p);
  }
  if (!in_section || !closed) {
    Falcata::Log::Fatal("FLC_CatCTRPoolFromString: invalid or unterminated cat_ctr_pool text");
  }
  std::unique_ptr<Falcata::EmbeddedCatCTRPool> pool =
      Falcata::EmbeddedCatCTRPool::ParseFromLines(lines, -1);
  *out_pool = reinterpret_cast<CatCTRPoolHandle>(pool.release());
  API_END();
}
