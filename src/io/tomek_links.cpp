/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/utils/tomek_links.hpp>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif  // USE_CUDA

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#ifdef USE_CUDA
#include <Falcata/cuda/cuda_driver_shim.hpp>
#endif  // USE_CUDA
#ifdef USE_METAL
#include "../metal/metal_context.hpp"
#endif  // USE_METAL

namespace Falcata {

namespace {

void Exact1NNCPU(const float* X_norm,
                 const std::vector<int32_t>& query_ids,
                 const int32_t num_rows,
                 const int32_t num_features,
                 std::vector<int32_t>* out_nn_idx) {
  const int32_t n_q = static_cast<int32_t>(query_ids.size());
  out_nn_idx->assign(static_cast<size_t>(n_q), -1);
  if (n_q == 0) {
    return;
  }
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int32_t qi = 0; qi < n_q; ++qi) {
    const int32_t orig_q = query_ids[static_cast<size_t>(qi)];
    const float* q_row = X_norm + static_cast<size_t>(orig_q) * static_cast<size_t>(num_features);
    float best_dist = std::numeric_limits<float>::infinity();
    int32_t best_idx = -1;
    for (int32_t r = 0; r < num_rows; ++r) {
      if (r == orig_q) {
        continue;
      }
      const float* db_row = X_norm + static_cast<size_t>(r) * static_cast<size_t>(num_features);
      float dist = 0.0f;
      for (int32_t f = 0; f < num_features; ++f) {
        const float d = q_row[f] - db_row[f];
        dist += d * d;
      }
      if (best_idx < 0 || dist < best_dist || (dist == best_dist && r < best_idx)) {
        best_dist = dist;
        best_idx = r;
      }
    }
    (*out_nn_idx)[static_cast<size_t>(qi)] = best_idx;
  }
}

}  // namespace

void FindTomekLinksCPU(const float* X,
                       const float* y,
                       const int32_t num_rows,
                       const int32_t num_features,
                       const int standardize,
                       const int remove_mode,
                       uint8_t* out_keep_mult,
                       int32_t* out_num_links,
                       double* out_elapsed_ms,
                       const uint8_t* fold_ids,
                       uint8_t* out_exempt_fold) {
  const auto t0 = std::chrono::steady_clock::now();
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_keep_mult);
  if (num_features <= 0) {
    Log::Fatal("FindTomekLinks requires num_features > 0, got %d", num_features);
  }
  if (remove_mode != 0 && remove_mode != 1) {
    Log::Fatal("FindTomekLinks remove_mode must be 0 (majority) or 1 (both), got %d", remove_mode);
  }
  if (num_rows <= 0) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  std::memset(out_keep_mult, 1, static_cast<size_t>(num_rows));
  if (out_exempt_fold != nullptr) {
    std::memset(out_exempt_fold, 255, static_cast<size_t>(num_rows));
  }
  if (num_rows == 1) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  std::vector<int32_t> pos_rows;
  std::vector<int32_t> neg_rows;
  pos_rows.reserve(static_cast<size_t>(num_rows) / 4);
  neg_rows.reserve(static_cast<size_t>(num_rows));
  for (int32_t r = 0; r < num_rows; ++r) {
    if (y[r] > 0.5f) {
      pos_rows.push_back(r);
    } else {
      neg_rows.push_back(r);
    }
  }
  if (pos_rows.empty() || neg_rows.empty()) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  // Standardize / sanitize non-finite features in double precision (matches GPU kernel).
  std::vector<float> X_norm(static_cast<size_t>(num_rows) * static_cast<size_t>(num_features), 0.0f);
  std::vector<double> means(static_cast<size_t>(num_features), 0.0);
  std::vector<double> inv_stds(static_cast<size_t>(num_features), 1.0);
  if (standardize != 0) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t f = 0; f < num_features; ++f) {
      double sum = 0.0;
      double sumsq = 0.0;
      int64_t cnt = 0;
      for (int32_t r = 0; r < num_rows; ++r) {
        const float v = X[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
        if (std::isfinite(v)) {
          const double dv = static_cast<double>(v);
          sum += dv;
          sumsq += dv * dv;
          ++cnt;
        }
      }
      if (cnt > 0) {
        const double mean = sum / static_cast<double>(cnt);
        const double var = (sumsq / static_cast<double>(cnt)) - mean * mean;
        const double sd = (var > 1e-16) ? std::sqrt(var) : 0.0;
        means[static_cast<size_t>(f)] = mean;
        inv_stds[static_cast<size_t>(f)] = (sd > 1e-8) ? (1.0 / sd) : 0.0;
      } else {
        means[static_cast<size_t>(f)] = 0.0;
        inv_stds[static_cast<size_t>(f)] = 0.0;
      }
    }
  }
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int32_t r = 0; r < num_rows; ++r) {
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(num_features);
    for (int32_t f = 0; f < num_features; ++f) {
      const float v = X[base + static_cast<size_t>(f)];
      if (std::isfinite(v)) {
        X_norm[base + static_cast<size_t>(f)] =
            (standardize != 0)
                ? static_cast<float>((static_cast<double>(v) - means[static_cast<size_t>(f)]) *
                                     inv_stds[static_cast<size_t>(f)])
                : v;
      } else {
        X_norm[base + static_cast<size_t>(f)] = 0.0f;
      }
    }
  }

  const bool min_is_pos = (pos_rows.size() <= neg_rows.size());
  const std::vector<int32_t>& min_rows = min_is_pos ? pos_rows : neg_rows;
  const int32_t n_min = static_cast<int32_t>(min_rows.size());

  // Pass 1: exact 1-NN for every minority row across all N rows.
  std::vector<int32_t> min_nn_idx;
  Exact1NNCPU(X_norm.data(), min_rows, num_rows, num_features, &min_nn_idx);

  // Collect unique majority points that are the 1-NN of at least one minority row using O(1) flat tables.
  std::vector<uint8_t> maj_seen(static_cast<size_t>(num_rows), 0u);
  std::vector<int32_t> cand_maj_rows;
  cand_maj_rows.reserve(static_cast<size_t>(n_min));
  std::vector<int32_t> min_row_to_nn(static_cast<size_t>(num_rows), -1);

  for (int32_t pi = 0; pi < n_min; ++pi) {
    const int32_t p = min_rows[static_cast<size_t>(pi)];
    const int32_t q = min_nn_idx[static_cast<size_t>(pi)];
    if (q < 0) continue;
    min_row_to_nn[static_cast<size_t>(p)] = q;
    const bool q_is_pos = (y[q] > 0.5f);
    if (q_is_pos != min_is_pos) {
      if (maj_seen[static_cast<size_t>(q)] == 0u) {
        maj_seen[static_cast<size_t>(q)] = 1u;
        cand_maj_rows.push_back(q);
      }
    }
  }

  const bool track_exempt = (fold_ids != nullptr && out_exempt_fold != nullptr);
  int32_t num_links = 0;
  if (!cand_maj_rows.empty()) {
    // Pass 2: exact 1-NN for candidate majority points to verify mutual 1-NN.
    std::vector<int32_t> maj_nn_idx;
    Exact1NNCPU(X_norm.data(), cand_maj_rows, num_rows, num_features, &maj_nn_idx);
    const int32_t n_cand = static_cast<int32_t>(cand_maj_rows.size());
    for (int32_t ci = 0; ci < n_cand; ++ci) {
      const int32_t q = cand_maj_rows[static_cast<size_t>(ci)];
      const int32_t p = maj_nn_idx[static_cast<size_t>(ci)];
      if (p < 0) continue;
      if (min_row_to_nn[static_cast<size_t>(p)] == q) {
        out_keep_mult[q] = 0u;
        if (track_exempt && fold_ids[p] != fold_ids[q] && fold_ids[p] < 255u) {
          out_exempt_fold[q] = fold_ids[p];
        }
        if (remove_mode != 0) {
          out_keep_mult[p] = 0u;
          if (track_exempt && fold_ids[p] != fold_ids[q] && fold_ids[q] < 255u) {
            out_exempt_fold[p] = fold_ids[q];
          }
        }
        ++num_links;
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (out_num_links != nullptr) {
    *out_num_links = num_links;
  }
  if (out_elapsed_ms != nullptr) {
    *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
}

void FindTomekLinks(const float* X,
                    const float* y,
                    const int32_t num_rows,
                    const int32_t num_features,
                    const int standardize,
                    const int remove_mode,
                    const int device_type,
                    uint8_t* out_keep_mult,
                    int32_t* out_num_links,
                    double* out_elapsed_ms,
                    const uint8_t* fold_ids,
                    uint8_t* out_exempt_fold) {
  if (device_type == 1) {
    FindTomekLinksCPU(X, y, num_rows, num_features, standardize, remove_mode,
                      out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
  }
  if (device_type == 2) {
#ifdef USE_CUDA
    if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
      Log::Fatal("%s", missing_driver);
    }
    FindTomekLinksCUDA(X, y, num_rows, num_features, standardize, remove_mode,
                       out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
#else
    Log::Fatal("FindTomekLinks requested device='cuda', but Falcata was built without CUDA support.");
#endif  // USE_CUDA
  }
  if (device_type == 3) {
#ifdef USE_METAL
    FindTomekLinksMetal(X, y, num_rows, num_features, standardize, remove_mode,
                        out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
#else
    Log::Fatal("FindTomekLinks requested device='metal', but Falcata was built without Metal support.");
#endif  // USE_METAL
  }
  if (device_type != 0) {
    Log::Fatal("FindTomekLinks invalid device_type %d (expected 0=auto, 1=cpu, 2=cuda, 3=metal)", device_type);
  }
  // device_type == 0 (auto): use CUDA or Metal when compiled in and a GPU is present.
#ifdef USE_CUDA
  int device_count = 0;
  if (CudaDriverShim::MissingDriverMessage() == nullptr &&
      cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    FindTomekLinksCUDA(X, y, num_rows, num_features, standardize, remove_mode,
                       out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
  }
#endif  // USE_CUDA
#ifdef USE_METAL
  if (metal::HasMetalDevice() && static_cast<int64_t>(num_rows) * static_cast<int64_t>(num_rows) >= 4000000LL) {
    FindTomekLinksMetal(X, y, num_rows, num_features, standardize, remove_mode,
                        out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
  }
#endif  // USE_METAL
  FindTomekLinksCPU(X, y, num_rows, num_features, standardize, remove_mode,
                    out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
}

}  // namespace Falcata
