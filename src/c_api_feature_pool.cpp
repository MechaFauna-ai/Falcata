/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/feature_pool.h>

#include <cinttypes>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "io/datetime_parser.hpp"
#include "io/feature_pool_transform.hpp"
#ifdef USE_CUDA
#include "io/cuda/cuda_pool_transform.hpp"
#endif  // USE_CUDA
#ifdef USE_METAL
#include "io/metal/metal_feature_pool.hpp"
#include "metal/metal_context.hpp"
#endif  // USE_METAL

using Falcata::FLC_APIHandleException;

int FLC_FeaturePoolFitTransform(const void* data,
                                int data_type,
                                int64_t nrow,
                                int32_t ncol,
                                int is_row_major,
                                const int32_t* num_cols,
                                int32_t num_num_cols,
                                const int32_t* cat_cols,
                                int32_t num_cat_cols,
                                const double* y,
                                int32_t num_classes,
                                const uint8_t* fold_ids,
                                int32_t max_interactions,
                                int32_t max_groupby_pairs,
                                double groupby_prior,
                                double min_interaction_gain,
                                int num_threads,
                                int out_dtype,
                                int copy_orig,
                                void* out_buf,
                                int64_t out_buf_len,
                                int32_t* out_num_cols,
                                FeaturePoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedFeaturePool> pool;
  Falcata::FitFeaturePoolAndTransform(
      data, data_type, nrow, ncol, is_row_major, num_cols, num_num_cols, cat_cols, num_cat_cols,
      y, num_classes, fold_ids, max_interactions, max_groupby_pairs, groupby_prior, min_interaction_gain,
      num_threads, out_dtype, copy_orig, out_buf, out_buf_len, out_num_cols, &pool);
  *out_pool = reinterpret_cast<FeaturePoolHandle>(pool.release());
  API_END();
}

int FLC_FeaturePoolTransform(FeaturePoolHandle pool_handle,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int64_t out_len,
                             int num_threads) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  Falcata::TransformFeaturePoolCPU(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                   out_len, num_threads);
  API_END();
}

int FLC_FeaturePoolTransformEx(FeaturePoolHandle pool_handle,
                               const void* data,
                               int data_type,
                               int64_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               int copy_orig,
                               int out_dtype,
                               void* out,
                               int64_t out_len,
                               int num_threads,
                               int device_mode,
                               int gpu_device_id) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  if (device_mode < -1 || device_mode > 2) {
    Falcata::Log::Fatal(
        "FLC_FeaturePoolTransformEx: device_mode (%d) must be -1 (auto), 0 (CPU), 1 (CUDA), or 2 (Metal)", device_mode);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow < 0) {
    Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: nrow (%" PRId64 ") must be >= 0", nrow);
  }
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  if (device_mode == 1) {
#ifdef USE_CUDA
    Falcata::TransformFeaturePoolCUDA(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
        out_len, num_threads, gpu_device_id);
    return 0;
#else
    (void)gpu_device_id;
    Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: device_mode=1 (CUDA) requires a CUDA-enabled Falcata build.");
#endif  // USE_CUDA
  }
  if (device_mode == 2) {
#ifdef USE_METAL
    if (!Falcata::metal::HasMetalDevice()) {
      Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: Apple Metal GPU is not available.");
    }
    if (nrow == 0) {
      return 0;
    }
    Falcata::TransformFeaturePoolMetal(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                       out_len);
    return 0;
#else
    Falcata::Log::Fatal("FLC_FeaturePoolTransformEx: Apple Metal backend requires a Metal-enabled Falcata build.");
#endif  // USE_METAL
  }
  if (nrow == 0) {
    return 0;
  }
#ifdef USE_METAL
  const int64_t total_gb_entries = pool->TotalGroupbyEntries();
  const int64_t work_gen =
      (pool->num_generated_features > 0 &&
       nrow <= std::numeric_limits<int64_t>::max() / static_cast<int64_t>(pool->num_generated_features))
          ? (nrow * static_cast<int64_t>(pool->num_generated_features))
          : std::numeric_limits<int64_t>::max();
  if (device_mode == -1 && nrow >= 4096 && work_gen >= total_gb_entries &&
      Falcata::CanTransformFeaturePoolMetal(*pool, nrow, ncol, data_type, copy_orig, out_dtype)) {
    Falcata::TransformFeaturePoolMetal(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                       out_len);
    return 0;
  }
#endif  // USE_METAL
  Falcata::TransformFeaturePoolCPU(*pool, data, data_type, nrow, ncol, is_row_major, copy_orig, out_dtype, out,
                                   out_len, num_threads);
  API_END();
}

int FLC_FeaturePoolGetInfo(FeaturePoolHandle pool_handle,
                           int32_t* out_num_input_features,
                           int32_t* out_num_generated_features,
                           int32_t* out_num_interactions,
                           int32_t* out_num_groupby) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  if (out_num_input_features != nullptr) *out_num_input_features = pool->num_input_features;
  if (out_num_generated_features != nullptr) *out_num_generated_features = pool->num_generated_features;
  if (out_num_interactions != nullptr) *out_num_interactions = pool->num_interactions;
  if (out_num_groupby != nullptr) *out_num_groupby = pool->num_groupby;
  API_END();
}

int FLC_FeaturePoolFitTransformV3(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  const int32_t* num_cols,
                                  int32_t num_num_cols,
                                  const int32_t* cat_cols,
                                  int32_t num_cat_cols,
                                  const double* y,
                                  int32_t num_classes,
                                  const uint8_t* fold_ids,
                                  int32_t max_interactions,
                                  int32_t max_groupby_pairs,
                                  double groupby_prior,
                                  double min_interaction_gain,
                                  int32_t max_freq_cols,
                                  int enable_row_stats,
                                  int enable_low_card_int_groupby,
                                  int num_threads,
                                  int out_dtype,
                                  int copy_orig,
                                  void* out_buf,
                                  int64_t out_buf_len,
                                  int32_t* out_num_cols,
                                  FeaturePoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedFeaturePool> pool;
  Falcata::FitFeaturePoolAndTransformV3(
      data, data_type, nrow, ncol, is_row_major, num_cols, num_num_cols, cat_cols, num_cat_cols,
      y, num_classes, fold_ids, max_interactions, max_groupby_pairs, groupby_prior, min_interaction_gain,
      max_freq_cols, enable_row_stats, enable_low_card_int_groupby,
      num_threads, out_dtype, copy_orig, out_buf, out_buf_len, out_num_cols, &pool);
  *out_pool = reinterpret_cast<FeaturePoolHandle>(pool.release());
  API_END();
}

int FLC_FeaturePoolGetInfoV3(FeaturePoolHandle pool_handle,
                             int32_t* out_num_input_features,
                             int32_t* out_num_generated_features,
                             int32_t* out_num_interactions,
                             int32_t* out_num_groupby,
                             int32_t* out_num_freq,
                             int32_t* out_num_row_stats) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  if (out_num_input_features != nullptr) *out_num_input_features = pool->num_input_features;
  if (out_num_generated_features != nullptr) *out_num_generated_features = pool->num_generated_features;
  if (out_num_interactions != nullptr) *out_num_interactions = pool->num_interactions;
  if (out_num_groupby != nullptr) *out_num_groupby = pool->num_groupby;
  if (out_num_freq != nullptr) *out_num_freq = pool->num_freq;
  if (out_num_row_stats != nullptr) *out_num_row_stats = pool->num_row_stats;
  API_END();
}

int FLC_FeaturePoolFitTransformV4(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  const int32_t* num_cols,
                                  int32_t num_num_cols,
                                  const int32_t* cat_cols,
                                  int32_t num_cat_cols,
                                  const double* y,
                                  int32_t num_classes,
                                  const uint8_t* fold_ids,
                                  int32_t max_interactions,
                                  int32_t max_groupby_pairs,
                                  double groupby_prior,
                                  double min_interaction_gain,
                                  int32_t max_freq_cols,
                                  int32_t min_freq_cardinality,
                                  int enable_row_stats,
                                  int enable_low_card_int_groupby,
                                  int32_t svd_rank,
                                  int32_t svd_max_terms,
                                  uint64_t svd_seed,
                                  int num_threads,
                                  int out_dtype,
                                  int copy_orig,
                                  void* out_buf,
                                  int64_t out_buf_len,
                                  int32_t* out_num_cols,
                                  FeaturePoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedFeaturePool> pool;
  Falcata::FitFeaturePoolAndTransformV4(
      data, data_type, nrow, ncol, is_row_major, num_cols, num_num_cols, cat_cols, num_cat_cols,
      y, num_classes, fold_ids, max_interactions, max_groupby_pairs, groupby_prior, min_interaction_gain,
      max_freq_cols, min_freq_cardinality, enable_row_stats, enable_low_card_int_groupby,
      svd_rank, svd_max_terms, svd_seed,
      num_threads, out_dtype, copy_orig, out_buf, out_buf_len, out_num_cols, &pool);
  *out_pool = reinterpret_cast<FeaturePoolHandle>(pool.release());
  API_END();
}

int FLC_FeaturePoolFitTransformEx(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  const int32_t* num_cols,
                                  int32_t num_num_cols,
                                  const int32_t* cat_cols,
                                  int32_t num_cat_cols,
                                  const double* y,
                                  int32_t num_classes,
                                  const uint8_t* fold_ids,
                                  int32_t max_interactions,
                                  int32_t max_groupby_pairs,
                                  double groupby_prior,
                                  double min_interaction_gain,
                                  int32_t max_freq_cols,
                                  int32_t min_freq_cardinality,
                                  int enable_row_stats,
                                  int enable_low_card_int_groupby,
                                  int32_t svd_rank,
                                  int32_t svd_max_terms,
                                  uint64_t svd_seed,
                                  int num_threads,
                                  int use_cuda,
                                  int gpu_device_id,
                                  int out_dtype,
                                  int copy_orig,
                                  void* out_buf,
                                  int64_t out_buf_len,
                                  int32_t* out_num_cols,
                                  FeaturePoolHandle* out_pool) {
  API_BEGIN();
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  std::unique_ptr<Falcata::EmbeddedFeaturePool> pool;
  Falcata::FitFeaturePoolAndTransformV4(
      data, data_type, nrow, ncol, is_row_major, num_cols, num_num_cols, cat_cols, num_cat_cols,
      y, num_classes, fold_ids, max_interactions, max_groupby_pairs, groupby_prior, min_interaction_gain,
      max_freq_cols, min_freq_cardinality, enable_row_stats, enable_low_card_int_groupby,
      svd_rank, svd_max_terms, svd_seed,
      num_threads, out_dtype, copy_orig, out_buf, out_buf_len, out_num_cols, &pool,
      use_cuda, gpu_device_id);
  *out_pool = reinterpret_cast<FeaturePoolHandle>(pool.release());
  API_END();
}

int FLC_FeaturePoolGetInfoV4(FeaturePoolHandle pool_handle,
                             int32_t* out_num_input_features,
                             int32_t* out_num_generated_features,
                             int32_t* out_num_interactions,
                             int32_t* out_num_groupby,
                             int32_t* out_num_freq,
                             int32_t* out_num_row_stats,
                             int32_t* out_svd_rank) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  if (out_num_input_features != nullptr) *out_num_input_features = pool->num_input_features;
  if (out_num_generated_features != nullptr) *out_num_generated_features = pool->num_generated_features;
  if (out_num_interactions != nullptr) *out_num_interactions = pool->num_interactions;
  if (out_num_groupby != nullptr) *out_num_groupby = pool->num_groupby;
  if (out_num_freq != nullptr) *out_num_freq = pool->num_freq;
  if (out_num_row_stats != nullptr) *out_num_row_stats = pool->num_row_stats;
  if (out_svd_rank != nullptr) *out_svd_rank = pool->svd_rank;
  API_END();
}

int FLC_ParseDatetimeStrings(const char* const* strings,
                             int64_t n_rows,
                             int32_t format_hint,
                             int32_t* out_detected_format,
                             double* out_features,
                             int64_t out_len) {
  API_BEGIN();
  Falcata::ParseDatetimeStringsColumn(strings, n_rows, format_hint, out_detected_format, out_features, out_len);
  API_END();
}

int FLC_FeaturePoolFree(FeaturePoolHandle pool_handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::EmbeddedFeaturePool*>(pool_handle);
  API_END();
}

int FLC_BoosterSetFeaturePool(BoosterHandle handle, FeaturePoolHandle pool_handle) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  auto* ref_booster = reinterpret_cast<Falcata::Booster*>(handle);
  if (pool_handle == nullptr) {
    ref_booster->SetFeaturePool(nullptr);
  } else {
    const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
    ref_booster->SetFeaturePool(pool->Clone());
  }
  API_END();
}

int FLC_BoosterHasFeaturePool(BoosterHandle handle,
                              int* out_has_pool,
                              int32_t* out_num_input_features,
                              int32_t* out_num_generated_features) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* ref_booster = reinterpret_cast<const Falcata::Booster*>(handle);
  int32_t num_in = 0;
  int32_t num_gen = 0;
  const bool has = ref_booster->GetFeaturePoolInfo(&num_in, &num_gen);
  if (out_has_pool != nullptr) *out_has_pool = has ? 1 : 0;
  if (out_num_input_features != nullptr) *out_num_input_features = num_in;
  if (out_num_generated_features != nullptr) *out_num_generated_features = num_gen;
  API_END();
}

int FLC_FeaturePoolToString(FeaturePoolHandle pool_handle,
                            int64_t buffer_len,
                            int64_t* out_len,
                            char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(pool_handle);
  CHECK_NOTNULL(out_len);
  const auto* pool = reinterpret_cast<const Falcata::EmbeddedFeaturePool*>(pool_handle);
  std::string text;
  pool->AppendToModelString(&text);
  const int64_t req = static_cast<int64_t>(text.size()) + 1;
  *out_len = req;
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_str);
    if (buffer_len < req) {
      Falcata::Log::Fatal("FLC_FeaturePoolToString: buffer_len (%" PRId64 ") < required (%" PRId64 ")",
                          buffer_len, req);
    }
    std::memcpy(out_str, text.data(), text.size());
    out_str[text.size()] = '\0';
  }
  API_END();
}

int FLC_FeaturePoolFromString(const char* pool_str,
                              FeaturePoolHandle* out_pool) {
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
        if (line == "feature_pool:") {
          in_section = true;
        }
      } else {
        if (line == "end of feature_pool") {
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
    Falcata::Log::Fatal("FLC_FeaturePoolFromString: invalid or unterminated feature_pool text");
  }
  std::unique_ptr<Falcata::EmbeddedFeaturePool> pool =
      Falcata::EmbeddedFeaturePool::ParseFromLines(lines, -1);
  *out_pool = reinterpret_cast<FeaturePoolHandle>(pool.release());
  API_END();
}
