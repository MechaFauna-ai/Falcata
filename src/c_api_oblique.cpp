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

int FLC_ObliqueTransformMetal(const void* data,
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
                              int device_id) {
  API_BEGIN();
  Falcata::ObliqueTransformMetal(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                                 proj_offsets, proj_cols, proj_weights, center, scale,
                                 copy_orig, out_dtype, out, device_id);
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

int FLC_ObliquePoolFitSupervised(const void* data,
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
  API_BEGIN();
  Falcata::ObliquePoolFitSupervised(data, data_type, nrow, ncol, row_stride, col_stride,
                                    is_device_data, device_id, cuda_stream, y,
                                    num_proj, density, supervised_fraction, ridge_lambda,
                                    seed, sample_rows, num_threads,
                                    out_center, out_scale, out_proj_offsets,
                                    out_proj_cols, out_proj_weights, out_total_terms);
  API_END();
}

int FLC_ComputeMissingSummary(const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int64_t row_stride,
                              int64_t col_stride,
                              int32_t na_blocks,
                              int out_dtype,
                              void* out,
                              int num_threads) {
  API_BEGIN();
  Falcata::ComputeMissingSummary(data, data_type, nrow, ncol, row_stride, col_stride,
                                 na_blocks, out_dtype, out, num_threads);
  API_END();
}

int FLC_ObliqueTransformRankGauss(const void* data,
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
  API_BEGIN();
  Falcata::ObliqueTransformRankGauss(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                                     proj_offsets, proj_cols, proj_weights, center, scale,
                                     rg_offsets, rg_knots_x, rg_knots_z,
                                     copy_orig, out_dtype, out, num_threads);
  API_END();
}

int FLC_ObliqueTransformCUDARankGauss(const void* data,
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
                                      void* cuda_stream) {
  API_BEGIN();
  Falcata::ObliqueTransformCUDARankGauss(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                                         proj_offsets, proj_cols, proj_weights, center, scale,
                                         rg_offsets, rg_knots_x, rg_knots_z,
                                         copy_orig, out_dtype, out, device_id, cuda_stream);
  API_END();
}

int FLC_ObliqueTransformMetalRankGauss(const void* data,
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
                                       int device_id) {
  API_BEGIN();
  Falcata::ObliqueTransformMetalRankGauss(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                                          proj_offsets, proj_cols, proj_weights, center, scale,
                                          rg_offsets, rg_knots_x, rg_knots_z,
                                          copy_orig, out_dtype, out, device_id);
  API_END();
}

int FLC_ObliqueShouldUseMetal(int64_t nrow,
                              int32_t ncol,
                              int64_t total_terms,
                              int has_rank_gauss,
                              int data_type,
                              int out_dtype,
                              int is_c_contiguous,
                              int* out_use_metal) {
  API_BEGIN();
  if (out_use_metal == nullptr) {
    Falcata::Log::Fatal("FLC_ObliqueShouldUseMetal: out_use_metal must be non-null.");
  }
  *out_use_metal = Falcata::ObliqueShouldUseMetal(
      nrow, ncol, total_terms, has_rank_gauss, data_type, out_dtype, is_c_contiguous)
                       ? 1
                       : 0;
  API_END();
}

int FLC_ObliquePoolFitRankGauss(const void* data,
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
  API_BEGIN();
  Falcata::ObliquePoolFitRankGauss(data, data_type, nrow, ncol, row_stride, col_stride,
                                   is_device_data, device_id, cuda_stream, y,
                                   num_proj, density, supervised_fraction, ridge_lambda, rank_gauss_mode,
                                   sample_seed, seed, sample_rows, num_threads,
                                   out_center, out_scale, out_proj_offsets,
                                   out_proj_cols, out_proj_weights, out_total_terms,
                                   out_rg_offsets, out_rg_knots_x, out_rg_knots_z, out_total_rg_knots);
  API_END();
}

int FLC_ObliquePoolFitRankGaussFree(double* rg_knots_x,
                                    double* rg_knots_z) {
  API_BEGIN();
  Falcata::ObliquePoolFitRankGaussFree(rg_knots_x, rg_knots_z);
  API_END();
}

int FLC_ObliquePoolFitFree(int32_t* proj_cols,
                           double* proj_weights) {
  API_BEGIN();
  Falcata::ObliquePoolFitFree(proj_cols, proj_weights);
  API_END();
}

namespace {

void SetObliquePoolImpl(const char* api_name,
                        BoosterHandle handle,
                        int32_t num_raw_features,
                        int32_t num_proj,
                        const int64_t* proj_offsets,
                        const int32_t* proj_cols,
                        const double* proj_weights,
                        const double* center,
                        const double* scale,
                        int32_t na_summary_blocks,
                        int32_t na_raw_limit,
                        const int64_t* rg_offsets,
                        const double* rg_knots_x,
                        const double* rg_knots_z) {
  if (handle == nullptr) {
    Falcata::Log::Fatal("%s: booster handle is null", api_name);
  }
  if (num_raw_features < 1 || num_proj < 0 || (num_proj > 0 && num_raw_features < 2)) {
    Falcata::Log::Fatal("%s: invalid shape (num_raw_features=%d, num_proj=%d)",
                        api_name, num_raw_features, num_proj);
  }
  if (na_summary_blocks < 0 || na_summary_blocks > Falcata::EmbeddedObliquePool::kMaxNaSummaryBlocks) {
    Falcata::Log::Fatal("%s: invalid na_summary_blocks=%d", api_name, na_summary_blocks);
  }
  if (num_proj == 0 && na_summary_blocks == 0) {
    Falcata::Log::Fatal("%s: must provide num_proj >= 1 or na_summary_blocks >= 1", api_name);
  }
  if (proj_offsets == nullptr || center == nullptr || scale == nullptr) {
    Falcata::Log::Fatal("%s: proj_offsets, center, and scale must not be null", api_name);
  }
  if (proj_offsets[0] != 0) {
    Falcata::Log::Fatal("%s: proj_offsets[0] (%" PRId64 ") must be 0", api_name, proj_offsets[0]);
  }
  constexpr int64_t kMaxTotalTerms = static_cast<int64_t>(1) << 30;
  for (int32_t k = 0; k < num_proj; ++k) {
    if (proj_offsets[k + 1] < proj_offsets[k] || proj_offsets[k + 1] > kMaxTotalTerms) {
      Falcata::Log::Fatal("%s: invalid proj_offsets[%d]=%" PRId64 " (prev=%" PRId64 ")",
                          api_name, k + 1, proj_offsets[k + 1], proj_offsets[k]);
    }
  }
  const int64_t total_terms = proj_offsets[num_proj];
  if (total_terms > 0 && (proj_cols == nullptr || proj_weights == nullptr)) {
    Falcata::Log::Fatal("%s: proj_cols and proj_weights must not be null when total_terms > 0", api_name);
  }
  std::unique_ptr<Falcata::EmbeddedObliquePool> pool(new Falcata::EmbeddedObliquePool());
  pool->num_raw_features = num_raw_features;
  pool->num_proj = num_proj;
  pool->na_summary_blocks = na_summary_blocks;
  pool->na_raw_limit = na_raw_limit;
  pool->center.assign(center, center + num_raw_features);
  pool->scale.assign(scale, scale + num_raw_features);
  pool->proj_offsets.assign(proj_offsets, proj_offsets + num_proj + 1);
  if (total_terms > 0) {
    pool->proj_cols.assign(proj_cols, proj_cols + total_terms);
    pool->proj_weights.assign(proj_weights, proj_weights + total_terms);
  }
  if (rg_offsets != nullptr && total_terms > 0) {
    if (rg_offsets[0] != 0) {
      Falcata::Log::Fatal("%s: rg_offsets[0] (%" PRId64 ") must be 0", api_name, rg_offsets[0]);
    }
    for (int32_t c = 0; c < num_raw_features; ++c) {
      if (rg_offsets[c + 1] < rg_offsets[c] || rg_offsets[c + 1] > kMaxTotalTerms) {
        Falcata::Log::Fatal("%s: invalid rg_offsets[%d]=%" PRId64 " (prev=%" PRId64 ")",
                            api_name, c + 1, rg_offsets[c + 1], rg_offsets[c]);
      }
    }
    const int64_t total_rg = rg_offsets[num_raw_features];
    if (total_rg > 0) {
      if (rg_knots_x == nullptr || rg_knots_z == nullptr) {
        Falcata::Log::Fatal("%s: rg_knots_x and rg_knots_z must not be null when total_rg > 0", api_name);
      }
      pool->rg_offsets.assign(rg_offsets, rg_offsets + num_raw_features + 1);
      pool->rg_knots_x.assign(rg_knots_x, rg_knots_x + total_rg);
      pool->rg_knots_z.assign(rg_knots_z, rg_knots_z + total_rg);
    }
  }
  Falcata::Booster* ref_booster = reinterpret_cast<Falcata::Booster*>(handle);
  ref_booster->SetObliquePool(std::move(pool));
}

}  // namespace

int FLC_BoosterSetObliquePoolV2(BoosterHandle handle,
                                int32_t num_raw_features,
                                int32_t num_proj,
                                const int64_t* proj_offsets,
                                const int32_t* proj_cols,
                                const double* proj_weights,
                                const double* center,
                                const double* scale,
                                int32_t na_summary_blocks,
                                int32_t na_raw_limit,
                                const int64_t* rg_offsets,
                                const double* rg_knots_x,
                                const double* rg_knots_z) {
  API_BEGIN();
  SetObliquePoolImpl("FLC_BoosterSetObliquePoolV2", handle, num_raw_features, num_proj, proj_offsets,
                     proj_cols, proj_weights, center, scale, na_summary_blocks, na_raw_limit,
                     rg_offsets, rg_knots_x, rg_knots_z);
  API_END();
}

int FLC_BoosterSetObliquePoolEx(BoosterHandle handle,
                                int32_t num_raw_features,
                                int32_t num_proj,
                                const int64_t* proj_offsets,
                                const int32_t* proj_cols,
                                const double* proj_weights,
                                const double* center,
                                const double* scale,
                                int32_t na_summary_blocks,
                                int32_t na_raw_limit) {
  API_BEGIN();
  SetObliquePoolImpl("FLC_BoosterSetObliquePoolEx", handle, num_raw_features, num_proj, proj_offsets,
                     proj_cols, proj_weights, center, scale, na_summary_blocks, na_raw_limit,
                     nullptr, nullptr, nullptr);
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
  SetObliquePoolImpl("FLC_BoosterSetObliquePool", handle, num_raw_features, num_proj, proj_offsets,
                     proj_cols, proj_weights, center, scale, 0, 0, nullptr, nullptr, nullptr);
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
