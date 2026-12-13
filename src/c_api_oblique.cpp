/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/oblique_pool.h>

#include <cinttypes>
#include <memory>
#include <utility>

#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "io/oblique_transform.hpp"

using Falcata::FLC_APIHandleException;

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

int FLC_ObliqueTransformCUDA(const void* data,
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
                             void* cuda_stream) {
  API_BEGIN();
  Falcata::ObliqueTransformCUDA(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                                proj_offsets, proj_cols, proj_weights, center, scale,
                                copy_orig, out_dtype, out, device_id, cuda_stream);
  API_END();
}

int FLC_ObliquePoolFit(const void* data,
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
  API_BEGIN();
  Falcata::ObliquePoolFit(data, data_type, nrow, ncol, row_stride, col_stride,
                          is_device_data, device_id, cuda_stream,
                          num_proj, density, seed, sample_rows, num_threads,
                          out_center, out_scale, out_proj_offsets,
                          out_proj_cols, out_proj_weights, out_total_terms);
  API_END();
}

int FLC_ObliquePoolFitFree(int32_t* proj_cols,
                           double* proj_weights) {
  API_BEGIN();
  Falcata::ObliquePoolFitFree(proj_cols, proj_weights);
  API_END();
}

int FLC_BoosterSetObliquePool(BoosterHandle handle,
                              int32_t num_raw_features,
                              int32_t num_proj,
                              const int64_t* proj_offsets,
                              const int32_t* proj_cols,
                              const double* proj_weights,
                              const double* center,
                              const double* scale) {
  API_BEGIN();
  if (handle == nullptr) {
    Falcata::Log::Fatal("FLC_BoosterSetObliquePool: booster handle is null");
  }
  if (num_raw_features < 2 || num_proj < 1) {
    Falcata::Log::Fatal("FLC_BoosterSetObliquePool: invalid shape (num_raw_features=%d, num_proj=%d)",
                        num_raw_features, num_proj);
  }
  if (proj_offsets == nullptr || center == nullptr || scale == nullptr) {
    Falcata::Log::Fatal("FLC_BoosterSetObliquePool: proj_offsets, center, and scale must not be null");
  }
  if (proj_offsets[0] != 0) {
    Falcata::Log::Fatal("FLC_BoosterSetObliquePool: proj_offsets[0] (%" PRId64 ") must be 0", proj_offsets[0]);
  }
  constexpr int64_t kMaxTotalTerms = static_cast<int64_t>(1) << 30;
  for (int32_t k = 0; k < num_proj; ++k) {
    if (proj_offsets[k + 1] < proj_offsets[k] || proj_offsets[k + 1] > kMaxTotalTerms) {
      Falcata::Log::Fatal("FLC_BoosterSetObliquePool: invalid proj_offsets[%d]=%" PRId64 " (prev=%" PRId64 ")",
                          k + 1, proj_offsets[k + 1], proj_offsets[k]);
    }
  }
  const int64_t total_terms = proj_offsets[num_proj];
  if (total_terms > 0 && (proj_cols == nullptr || proj_weights == nullptr)) {
    Falcata::Log::Fatal("FLC_BoosterSetObliquePool: proj_cols and proj_weights must not be null when total_terms > 0");
  }
  std::unique_ptr<Falcata::EmbeddedObliquePool> pool(new Falcata::EmbeddedObliquePool());
  pool->num_raw_features = num_raw_features;
  pool->num_proj = num_proj;
  pool->center.assign(center, center + num_raw_features);
  pool->scale.assign(scale, scale + num_raw_features);
  pool->proj_offsets.assign(proj_offsets, proj_offsets + num_proj + 1);
  if (total_terms > 0) {
    pool->proj_cols.assign(proj_cols, proj_cols + total_terms);
    pool->proj_weights.assign(proj_weights, proj_weights + total_terms);
  }
  Falcata::Booster* ref_booster = reinterpret_cast<Falcata::Booster*>(handle);
  ref_booster->SetObliquePool(std::move(pool));
  API_END();
}

int FLC_BoosterClearObliquePool(BoosterHandle handle) {
  API_BEGIN();
  if (handle == nullptr) {
    Falcata::Log::Fatal("FLC_BoosterClearObliquePool: booster handle is null");
  }
  Falcata::Booster* ref_booster = reinterpret_cast<Falcata::Booster*>(handle);
  ref_booster->SetObliquePool(nullptr);
  API_END();
}

int FLC_BoosterHasObliquePool(BoosterHandle handle,
                              int* out_has_pool,
                              int32_t* out_num_raw_features,
                              int32_t* out_num_proj) {
  API_BEGIN();
  if (handle == nullptr) {
    Falcata::Log::Fatal("FLC_BoosterHasObliquePool: booster handle is null");
  }
  const Falcata::Booster* ref_booster = reinterpret_cast<const Falcata::Booster*>(handle);
  int32_t raw_f = 0;
  int32_t proj_f = 0;
  const bool has_pool = ref_booster->GetObliquePoolInfo(&raw_f, &proj_f);
  if (out_has_pool != nullptr) {
    *out_has_pool = has_pool ? 1 : 0;
  }
  if (out_num_raw_features != nullptr) {
    *out_num_raw_features = raw_f;
  }
  if (out_num_proj != nullptr) {
    *out_num_proj = proj_f;
  }
  API_END();
}
