/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include <Falcata/utils/tomek_links.hpp>

namespace Falcata {

namespace {

constexpr int kTomekBQ = 128;  // queries per block (1 thread per query)
constexpr int kTomekBD = 32;   // database rows per shared-memory tile
constexpr int kTomekTF = 8;    // features per inner tile

__global__ void StandardizeFeaturesKernel(const float* __restrict__ X_raw,
                                          float* __restrict__ X_norm,
                                          const int num_rows,
                                          const int num_features,
                                          const int f_pad,
                                          const int standardize) {
  const int f = static_cast<int>(blockIdx.x);
  if (f >= f_pad) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  if (f >= num_features) {
    for (int r = tid; r < num_rows; r += stride) {
      X_norm[static_cast<size_t>(r) * static_cast<size_t>(f_pad) + static_cast<size_t>(f)] = 0.0f;
    }
    return;
  }

  double mean = 0.0;
  double inv_std = 1.0;
  if (standardize != 0) {
    __shared__ double s_sum[256];
    __shared__ double s_sumsq[256];
    __shared__ int64_t s_cnt[256];

    double local_sum = 0.0;
    double local_sumsq = 0.0;
    int64_t local_cnt = 0;
    for (int r = tid; r < num_rows; r += stride) {
      const float v = X_raw[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
      if (isfinite(v)) {
        const double dv = static_cast<double>(v);
        local_sum += dv;
        local_sumsq += dv * dv;
        ++local_cnt;
      }
    }
    s_sum[tid] = local_sum;
    s_sumsq[tid] = local_sumsq;
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (int s = stride / 2; s > 0; s >>= 1) {
      if (tid < s) {
        s_sum[tid] += s_sum[tid + s];
        s_sumsq[tid] += s_sumsq[tid + s];
        s_cnt[tid] += s_cnt[tid + s];
      }
      __syncthreads();
    }
    if (s_cnt[0] > 0) {
      mean = s_sum[0] / static_cast<double>(s_cnt[0]);
      const double var = (s_sumsq[0] / static_cast<double>(s_cnt[0])) - mean * mean;
      const double sd = (var > 1e-16) ? sqrt(var) : 0.0;
      inv_std = (sd > 1e-8) ? (1.0 / sd) : 0.0;
    } else {
      mean = 0.0;
      inv_std = 0.0;
    }
  }

  for (int r = tid; r < num_rows; r += stride) {
    const float v = X_raw[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
    float out = 0.0f;
    if (isfinite(v)) {
      out = (standardize != 0) ? static_cast<float>((static_cast<double>(v) - mean) * inv_std) : v;
    }
    X_norm[static_cast<size_t>(r) * static_cast<size_t>(f_pad) + static_cast<size_t>(f)] = out;
  }
}

__global__ void GatherRowsKernel(const float* __restrict__ X_norm,
                                 const int32_t* __restrict__ query_ids,
                                 float* __restrict__ Q,
                                 const int num_queries,
                                 const int f_pad) {
  const int qi = static_cast<int>(blockIdx.x);
  if (qi >= num_queries) {
    return;
  }
  const int orig_r = query_ids[qi];
  const float* src = X_norm + static_cast<size_t>(orig_r) * static_cast<size_t>(f_pad);
  float* dst = Q + static_cast<size_t>(qi) * static_cast<size_t>(f_pad);
  for (int f = static_cast<int>(threadIdx.x); f < f_pad; f += static_cast<int>(blockDim.x)) {
    dst[f] = src[f];
  }
}

__global__ void TiledExact1NNKernel(const float* __restrict__ Q,
                                    const int32_t* __restrict__ query_orig_ids,
                                    const int num_queries,
                                    const float* __restrict__ X_norm,
                                    const int num_rows,
                                    const int f_pad,
                                    int32_t* __restrict__ out_nn_idx,
                                    float* __restrict__ out_nn_dist) {
  __shared__ float s_db[kTomekBD][kTomekTF + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int qi = static_cast<int>(blockIdx.x) * kTomekBQ + tid;
  const bool valid_q = (qi < num_queries);
  const int orig_q_id = valid_q ? query_orig_ids[qi] : -1;
  const float* q_row = valid_q ? (Q + static_cast<size_t>(qi) * static_cast<size_t>(f_pad)) : nullptr;

  float best_dist = INFINITY;
  int32_t best_idx = -1;

  for (int db0 = 0; db0 < num_rows; db0 += kTomekBD) {
    float dist[kTomekBD];
#pragma unroll
    for (int b = 0; b < kTomekBD; ++b) {
      dist[b] = 0.0f;
    }

    const int db_count = min(kTomekBD, num_rows - db0);

    for (int f0 = 0; f0 < f_pad; f0 += kTomekTF) {
      const int e0 = tid;
      const int e1 = tid + kTomekBQ;
      {
        const int b = e0 / kTomekTF;
        const int tf = e0 % kTomekTF;
        s_db[b][tf] = (b < db_count)
                          ? X_norm[static_cast<size_t>(db0 + b) * static_cast<size_t>(f_pad) +
                                   static_cast<size_t>(f0 + tf)]
                          : 0.0f;
      }
      {
        const int b = e1 / kTomekTF;
        const int tf = e1 % kTomekTF;
        s_db[b][tf] = (b < db_count)
                          ? X_norm[static_cast<size_t>(db0 + b) * static_cast<size_t>(f_pad) +
                                   static_cast<size_t>(f0 + tf)]
                          : 0.0f;
      }
      __syncthreads();

      if (valid_q) {
        const float q0 = q_row[f0 + 0];
        const float q1 = q_row[f0 + 1];
        const float q2 = q_row[f0 + 2];
        const float q3 = q_row[f0 + 3];
        const float q4 = q_row[f0 + 4];
        const float q5 = q_row[f0 + 5];
        const float q6 = q_row[f0 + 6];
        const float q7 = q_row[f0 + 7];

#pragma unroll
        for (int b = 0; b < kTomekBD; ++b) {
          const float d0 = q0 - s_db[b][0];
          const float d1 = q1 - s_db[b][1];
          const float d2 = q2 - s_db[b][2];
          const float d3 = q3 - s_db[b][3];
          const float d4 = q4 - s_db[b][4];
          const float d5 = q5 - s_db[b][5];
          const float d6 = q6 - s_db[b][6];
          const float d7 = q7 - s_db[b][7];
          dist[b] += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
                     d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        }
      }
      __syncthreads();
    }

    if (valid_q) {
      for (int b = 0; b < db_count; ++b) {
        const int db_id = db0 + b;
        if (db_id == orig_q_id) {
          continue;
        }
        const float d = dist[b];
        if (best_idx < 0 || d < best_dist || (d == best_dist && db_id < best_idx)) {
          best_dist = d;
          best_idx = db_id;
        }
      }
    }
  }

  if (valid_q) {
    out_nn_idx[qi] = best_idx;
    out_nn_dist[qi] = best_dist;
  }
}

}  // namespace

void FindTomekLinksCUDA(const float* X,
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

  const bool min_is_pos = (pos_rows.size() <= neg_rows.size());
  const std::vector<int32_t>& min_rows = min_is_pos ? pos_rows : neg_rows;
  const int32_t n_min = static_cast<int32_t>(min_rows.size());
  const int32_t f_pad = ((num_features + kTomekTF - 1) / kTomekTF) * kTomekTF;

  // Upload raw features and standardize on GPU.
  CUDAVector<float> d_X_raw;
  CUDAVector<float> d_X_norm;
  d_X_raw.Resize(static_cast<size_t>(num_rows) * static_cast<size_t>(num_features));
  d_X_norm.Resize(static_cast<size_t>(num_rows) * static_cast<size_t>(f_pad));
  CopyFromHostToCUDADevice<float>(d_X_raw.RawData(), X,
                                  static_cast<size_t>(num_rows) * static_cast<size_t>(num_features),
                                  __FILE__, __LINE__);
  StandardizeFeaturesKernel<<<f_pad, 256>>>(d_X_raw.RawDataReadOnly(), d_X_norm.RawData(),
                                            num_rows, num_features, f_pad, standardize);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  d_X_raw.Clear();

  // Pass 1: exact 1-NN for every minority point across all N rows.
  CUDAVector<int32_t> d_q_ids;
  CUDAVector<float> d_Q;
  CUDAVector<int32_t> d_nn_idx;
  CUDAVector<float> d_nn_dist;
  d_q_ids.Resize(static_cast<size_t>(n_min));
  d_Q.Resize(static_cast<size_t>(n_min) * static_cast<size_t>(f_pad));
  d_nn_idx.Resize(static_cast<size_t>(n_min));
  d_nn_dist.Resize(static_cast<size_t>(n_min));

  CopyFromHostToCUDADevice<int32_t>(d_q_ids.RawData(), min_rows.data(), static_cast<size_t>(n_min),
                                    __FILE__, __LINE__);
  GatherRowsKernel<<<n_min, 128>>>(d_X_norm.RawDataReadOnly(), d_q_ids.RawDataReadOnly(),
                                   d_Q.RawData(), n_min, f_pad);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  const int grid1 = (n_min + kTomekBQ - 1) / kTomekBQ;
  TiledExact1NNKernel<<<grid1, kTomekBQ>>>(d_Q.RawDataReadOnly(), d_q_ids.RawDataReadOnly(), n_min,
                                           d_X_norm.RawDataReadOnly(), num_rows, f_pad,
                                           d_nn_idx.RawData(), d_nn_dist.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<int32_t> min_nn_idx(static_cast<size_t>(n_min));
  CopyFromCUDADeviceToHost<int32_t>(min_nn_idx.data(), d_nn_idx.RawDataReadOnly(), static_cast<size_t>(n_min),
                                    __FILE__, __LINE__);

  // Filter: keep unique majority points that are the 1-NN of at least one minority point using O(1) flat tables.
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
    const int32_t n_cand = static_cast<int32_t>(cand_maj_rows.size());
    d_q_ids.Resize(static_cast<size_t>(n_cand));
    d_Q.Resize(static_cast<size_t>(n_cand) * static_cast<size_t>(f_pad));
    d_nn_idx.Resize(static_cast<size_t>(n_cand));
    d_nn_dist.Resize(static_cast<size_t>(n_cand));

    CopyFromHostToCUDADevice<int32_t>(d_q_ids.RawData(), cand_maj_rows.data(), static_cast<size_t>(n_cand),
                                      __FILE__, __LINE__);
    GatherRowsKernel<<<n_cand, 128>>>(d_X_norm.RawDataReadOnly(), d_q_ids.RawDataReadOnly(),
                                      d_Q.RawData(), n_cand, f_pad);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    const int grid2 = (n_cand + kTomekBQ - 1) / kTomekBQ;
    TiledExact1NNKernel<<<grid2, kTomekBQ>>>(d_Q.RawDataReadOnly(), d_q_ids.RawDataReadOnly(), n_cand,
                                             d_X_norm.RawDataReadOnly(), num_rows, f_pad,
                                             d_nn_idx.RawData(), d_nn_dist.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<int32_t> maj_nn_idx(static_cast<size_t>(n_cand));
    CopyFromCUDADeviceToHost<int32_t>(maj_nn_idx.data(), d_nn_idx.RawDataReadOnly(), static_cast<size_t>(n_cand),
                                      __FILE__, __LINE__);

    for (int32_t ci = 0; ci < n_cand; ++ci) {
      const int32_t q = cand_maj_rows[static_cast<size_t>(ci)];
      const int32_t p = maj_nn_idx[static_cast<size_t>(ci)];
      if (p < 0) continue;
      if (min_row_to_nn[static_cast<size_t>(p)] == q) {
        // Exact mutual 1-NN pair (p, q) with opposite classes -> Tomek link!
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

}  // namespace Falcata

#endif  // USE_CUDA
