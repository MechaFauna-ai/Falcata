/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_AGGREGATE_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_AGGREGATE_HPP_

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace Falcata {

constexpr int kEnsembleAggMarginMean = 0;
constexpr int kEnsembleAggProbMean = 1;
constexpr int kEnsembleAggRankMean = 2;
constexpr int kEnsembleAggMembers = 3;

namespace ensemble_agg_detail {

inline double StableSigmoid(double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + std::exp(-x));
  }
  const double ex = std::exp(x);
  return ex / (1.0 + ex);
}

inline int ResolveNumThreads(int num_threads) {
  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && max_threads > max_cap) {
    max_threads = max_cap;
  }
  return std::max(1, max_threads);
}

inline void ValidateEnsembleAggArgs(const char* api_name,
                                    const double* raw_margins,
                                    int64_t nrow,
                                    int32_t num_members,
                                    int agg_mode,
                                    int is_binary,
                                    int raw_score,
                                    const double* weights,
                                    const double* prior_deltas,
                                    const double* sigmoids,
                                    double* out,
                                    const double* member_scales = nullptr) {
  if (nrow < 0) {
    Log::Fatal("%s: nrow (%" PRId64 ") must be non-negative", api_name, nrow);
  }
  if (num_members <= 0) {
    Log::Fatal("%s: num_members (%d) must be positive", api_name, num_members);
  }
  if (agg_mode < kEnsembleAggMarginMean || agg_mode > kEnsembleAggMembers) {
    Log::Fatal("%s: unsupported agg_mode %d (expected 0=margin_mean, 1=prob_mean, 2=rank_mean, 3=members)",
               api_name, agg_mode);
  }
  if (is_binary != 0 && is_binary != 1) {
    Log::Fatal("%s: is_binary (%d) must be 0 or 1", api_name, is_binary);
  }
  if (raw_score != 0 && raw_score != 1) {
    Log::Fatal("%s: raw_score (%d) must be 0 or 1", api_name, raw_score);
  }
  if (weights != nullptr) {
    for (int32_t k = 0; k < num_members; ++k) {
      if (!std::isfinite(weights[k])) {
        Log::Fatal("%s: weights[%d] must be finite", api_name, k);
      }
    }
  }
  if (prior_deltas != nullptr) {
    for (int32_t k = 0; k < num_members; ++k) {
      if (!std::isfinite(prior_deltas[k])) {
        Log::Fatal("%s: prior_deltas[%d] must be finite", api_name, k);
      }
    }
  }
  if (sigmoids != nullptr) {
    for (int32_t k = 0; k < num_members; ++k) {
      if (!std::isfinite(sigmoids[k]) || sigmoids[k] <= 0.0) {
        Log::Fatal("%s: sigmoids[%d] must be finite and positive", api_name, k);
      }
    }
  }
  if (member_scales != nullptr) {
    for (int32_t k = 0; k < num_members; ++k) {
      if (!std::isfinite(member_scales[k])) {
        Log::Fatal("%s: member_scales[%d] must be finite", api_name, k);
      }
    }
  }
  if (nrow > 0) {
    if (raw_margins == nullptr) {
      Log::Fatal("%s: raw_margins is null", api_name);
    }
    if (out == nullptr) {
      Log::Fatal("%s: out buffer is null", api_name);
    }
  }
}

}  // namespace ensemble_agg_detail

inline void ComputeEnsembleRFSliceScales(const int32_t* member_num_trees,
                                         const int32_t* member_is_rf,
                                         int32_t num_members,
                                         int32_t start_iteration,
                                         int32_t num_iteration,
                                         double* out_scales,
                                         int* out_any_scaled) {
  if (num_members <= 0) {
    Log::Fatal("FLC_EnsembleComputeRFSliceScales: num_members (%d) must be positive", num_members);
  }
  if (member_num_trees == nullptr || member_is_rf == nullptr || out_scales == nullptr) {
    Log::Fatal("FLC_EnsembleComputeRFSliceScales: member_num_trees, member_is_rf, and out_scales must be non-null");
  }
  const int32_t s_idx = std::max<int32_t>(0, start_iteration);
  const bool has_num_iter = (num_iteration > 0);
  int any_scaled = 0;
  for (int32_t j = 0; j < num_members; ++j) {
    double scale = 1.0;
    if (member_is_rf[j] != 0) {
      const int32_t total_j = member_num_trees[j];
      if (total_j < 0) {
        Log::Fatal("FLC_EnsembleComputeRFSliceScales: member_num_trees[%d] (%d) must be non-negative", j, total_j);
      }
      const int64_t end_j = has_num_iter
          ? std::min<int64_t>(static_cast<int64_t>(total_j),
                              static_cast<int64_t>(s_idx) + static_cast<int64_t>(num_iteration))
          : static_cast<int64_t>(total_j);
      const int64_t used_j = std::max<int64_t>(0, end_j - static_cast<int64_t>(s_idx));
      if (used_j > 0 && used_j != static_cast<int64_t>(total_j)) {
        scale = static_cast<double>(total_j) / static_cast<double>(used_j);
        any_scaled = 1;
      }
    }
    out_scales[j] = scale;
  }
  if (out_any_scaled != nullptr) {
    *out_any_scaled = any_scaled;
  }
}

#ifdef USE_CUDA
void EnsembleAggregatePredictionsCUDA(const double* raw_margins,
                                      int64_t nrow,
                                      int32_t num_members,
                                      int agg_mode,
                                      int is_binary,
                                      int raw_score,
                                      const double* weights,
                                      const double* prior_deltas,
                                      const double* sigmoids,
                                      int device_id,
                                      void* cuda_stream,
                                      double* out,
                                      const double* member_scales = nullptr,
                                      const char* api_name = "FLC_EnsembleAggregatePredictions");
#else
inline void EnsembleAggregatePredictionsCUDA(const double*,
                                             int64_t,
                                             int32_t,
                                             int,
                                             int,
                                             int,
                                             const double*,
                                             const double*,
                                             const double*,
                                             int,
                                             void*,
                                             double*,
                                             const double* = nullptr,
                                             const char* api_name = "FLC_EnsembleAggregatePredictions") {
  Log::Fatal("%s: device aggregation requires Falcata to be built with CUDA support.", api_name);
}
#endif

inline void EnsembleAggregatePredictions(const double* raw_margins,
                                         int64_t nrow,
                                         int32_t num_members,
                                         int agg_mode,
                                         int is_binary,
                                         int raw_score,
                                         const double* weights,
                                         const double* prior_deltas,
                                         const double* sigmoids,
                                         int is_device,
                                         int device_id,
                                         void* cuda_stream,
                                         int num_threads,
                                         double* out,
                                         const double* member_scales = nullptr,
                                         const char* api_name = "FLC_EnsembleAggregatePredictions") {
  if (is_device != 0 && is_device != 1) {
    Log::Fatal("%s: is_device (%d) must be 0 or 1", api_name, is_device);
  }
  ensemble_agg_detail::ValidateEnsembleAggArgs(
      api_name, raw_margins, nrow, num_members, agg_mode,
      is_binary, raw_score, weights, prior_deltas, sigmoids, out, member_scales);
  if (nrow == 0) {
    return;
  }

  if (is_device == 1) {
    EnsembleAggregatePredictionsCUDA(
        raw_margins, nrow, num_members, agg_mode, is_binary, raw_score,
        weights, prior_deltas, sigmoids, device_id, cuda_stream, out, member_scales, api_name);
    return;
  }

  const int32_t K = num_members;
  std::vector<double> w_buf(static_cast<size_t>(K), 1.0 / static_cast<double>(K));
  if (weights != nullptr) {
    for (int32_t k = 0; k < K; ++k) {
      w_buf[static_cast<size_t>(k)] = weights[k];
    }
  }
  std::vector<double> d_buf(static_cast<size_t>(K), 0.0);
  if (prior_deltas != nullptr) {
    for (int32_t k = 0; k < K; ++k) {
      d_buf[static_cast<size_t>(k)] = prior_deltas[k];
    }
  }
  std::vector<double> s_buf(static_cast<size_t>(K), 1.0);
  if (sigmoids != nullptr) {
    for (int32_t k = 0; k < K; ++k) {
      s_buf[static_cast<size_t>(k)] = sigmoids[k];
    }
  }
  std::vector<double> sc_buf(static_cast<size_t>(K), 1.0);
  if (member_scales != nullptr) {
    for (int32_t k = 0; k < K; ++k) {
      sc_buf[static_cast<size_t>(k)] = member_scales[k];
    }
  }

  const int max_threads = ensemble_agg_detail::ResolveNumThreads(num_threads);
  const double* w = w_buf.data();
  const double* delta = d_buf.data();
  const double* sig = s_buf.data();
  const double* scale = sc_buf.data();

  if (agg_mode == kEnsembleAggMarginMean) {
    const bool apply_sig = (is_binary != 0 && raw_score == 0);
    const double sig0 = sig[0];
    const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, nrow / 4096)));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      const double* row = raw_margins + static_cast<size_t>(i) * static_cast<size_t>(K);
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        acc += (row[k] * scale[k] + delta[k]) * w[k];
      }
      out[i] = apply_sig ? ensemble_agg_detail::StableSigmoid(sig0 * acc) : acc;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  if (agg_mode == kEnsembleAggProbMean) {
    const bool apply_sig = (is_binary != 0);
    const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, nrow / 4096)));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      const double* row = raw_margins + static_cast<size_t>(i) * static_cast<size_t>(K);
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        const double v = row[k] * scale[k] + delta[k];
        const double p = apply_sig ? ensemble_agg_detail::StableSigmoid(sig[k] * v) : v;
        acc += p * w[k];
      }
      out[i] = acc;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  if (agg_mode == kEnsembleAggMembers) {
    const bool apply_sig = (is_binary != 0 && raw_score == 0);
    const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, nrow / 4096)));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      const double* row = raw_margins + static_cast<size_t>(i) * static_cast<size_t>(K);
      double* dst = out + static_cast<size_t>(i) * static_cast<size_t>(K);
      for (int32_t k = 0; k < K; ++k) {
        const double v = row[k] * scale[k] + delta[k];
        dst[k] = apply_sig ? ensemble_agg_detail::StableSigmoid(sig[k] * v) : v;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  // agg_mode == kEnsembleAggRankMean
  if (nrow <= 1) {
    for (int64_t i = 0; i < nrow; ++i) {
      out[i] = 0.0;
    }
    return;
  }

  const double inv_denom = 1.0 / static_cast<double>(nrow - 1);
  // Store per-member ranks in (K, nrow) for deterministic weighted reduction across K.
  std::vector<double> member_ranks(static_cast<size_t>(K) * static_cast<size_t>(nrow));
  const int sort_threads = static_cast<int>(std::min<int32_t>(max_threads, K));
  {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(sort_threads) schedule(static) if (sort_threads > 1)
    for (int32_t k = 0; k < K; ++k) {
      OMP_LOOP_EX_BEGIN();
      std::vector<int64_t> order(static_cast<size_t>(nrow));
      std::iota(order.begin(), order.end(), int64_t{0});
      const double dk = delta[k];
      const double sck = scale[k];
      std::vector<double> col_vals(static_cast<size_t>(nrow));
      for (int64_t i = 0; i < nrow; ++i) {
        col_vals[static_cast<size_t>(i)] =
            raw_margins[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)] * sck + dk;
      }
      // Sort ascending with NaNs placed strictly at the end (matching NumPy mergesort).
      std::stable_sort(order.begin(), order.end(), [&col_vals](int64_t a, int64_t b) {
        const double va = col_vals[static_cast<size_t>(a)];
        const double vb = col_vals[static_cast<size_t>(b)];
        const bool na = std::isnan(va);
        const bool nb = std::isnan(vb);
        if (na != nb) {
          return !na;
        }
        if (na) {
          return false;
        }
        return va < vb;
      });

      double* ranks_k = member_ranks.data() + static_cast<size_t>(k) * static_cast<size_t>(nrow);
      int64_t pos = 0;
      while (pos < nrow) {
        const double v0 = col_vals[static_cast<size_t>(order[static_cast<size_t>(pos)])];
        int64_t end = pos + 1;
        if (!std::isnan(v0)) {
          while (end < nrow && col_vals[static_cast<size_t>(order[static_cast<size_t>(end)])] == v0) {
            ++end;
          }
        }
        const double avg_rank = 0.5 * static_cast<double>(pos + end - 1) * inv_denom;
        for (int64_t p = pos; p < end; ++p) {
          ranks_k[static_cast<size_t>(order[static_cast<size_t>(p)])] = avg_rank;
        }
        pos = end;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  const int sum_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, nrow / 8192)));
  {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(sum_threads) schedule(static) if (sum_threads > 1)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        acc += member_ranks[static_cast<size_t>(k) * static_cast<size_t>(nrow) + static_cast<size_t>(i)] * w[k];
      }
      out[i] = acc;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
}

inline void ComposeRowMult(int num_arrays,
                           const uint8_t* const* arrays,
                           int64_t num_data,
                           uint8_t* out,
                           int num_threads) {
  if (num_arrays <= 0) {
    Log::Fatal("FLC_ComposeRowMult: num_arrays (%d) must be positive", num_arrays);
  }
  if (num_data < 0) {
    Log::Fatal("FLC_ComposeRowMult: num_data (%" PRId64 ") must be non-negative", num_data);
  }
  if (arrays == nullptr) {
    Log::Fatal("FLC_ComposeRowMult: arrays pointer is null");
  }
  for (int a = 0; a < num_arrays; ++a) {
    if (num_data > 0 && arrays[a] == nullptr) {
      Log::Fatal("FLC_ComposeRowMult: arrays[%d] is null", a);
    }
  }
  if (num_data == 0) {
    return;
  }
  if (out == nullptr) {
    Log::Fatal("FLC_ComposeRowMult: out buffer is null");
  }
  const int max_threads = ensemble_agg_detail::ResolveNumThreads(num_threads);
  const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, num_data / 32768)));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
  for (int64_t i = 0; i < num_data; ++i) {
    OMP_LOOP_EX_BEGIN();
    uint32_t acc = arrays[0][i];
    for (int a = 1; a < num_arrays && acc != 0u; ++a) {
      acc *= static_cast<uint32_t>(arrays[a][i]);
      if (acc > 255u) {
        acc = 255u;
      }
    }
    out[i] = static_cast<uint8_t>(acc);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void RecalibratePrior(const double* preds,
                             int64_t n,
                             double true_prior,
                             double train_prior,
                             int is_raw_score,
                             double* out,
                             int num_threads) {
  if (n < 0) {
    Log::Fatal("FLC_RecalibratePrior: n (%" PRId64 ") must be non-negative", n);
  }
  if (!(true_prior > 0.0 && true_prior < 1.0)) {
    Log::Fatal("FLC_RecalibratePrior: true_prior (%g) must be in (0, 1)", true_prior);
  }
  if (!(train_prior > 0.0 && train_prior < 1.0)) {
    Log::Fatal("FLC_RecalibratePrior: train_prior (%g) must be in (0, 1)", train_prior);
  }
  if (is_raw_score != 0 && is_raw_score != 1) {
    Log::Fatal("FLC_RecalibratePrior: is_raw_score (%d) must be 0 or 1", is_raw_score);
  }
  if (n == 0) {
    return;
  }
  if (preds == nullptr || out == nullptr) {
    Log::Fatal("FLC_RecalibratePrior: preds or out buffer is null");
  }
  const double delta = std::log((true_prior / (1.0 - true_prior)) / (train_prior / (1.0 - train_prior)));
  const int max_threads = ensemble_agg_detail::ResolveNumThreads(num_threads);
  const int par_threads = static_cast<int>(std::min<int64_t>(max_threads, std::max<int64_t>(1, n / 16384)));
  constexpr double kEps = 1e-15;
  constexpr double kOneMinusEps = 1.0 - 1e-15;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(par_threads) schedule(static) if (par_threads > 1)
  for (int64_t i = 0; i < n; ++i) {
    OMP_LOOP_EX_BEGIN();
    if (is_raw_score != 0) {
      out[i] = preds[i] + delta;
    } else {
      double p = preds[i];
      if (!std::isnan(p)) {
        if (p < kEps) {
          p = kEps;
        } else if (p > kOneMinusEps) {
          p = kOneMinusEps;
        }
      }
      const double logit = std::log(p / (1.0 - p)) + delta;
      out[i] = ensemble_agg_detail::StableSigmoid(logit);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_AGGREGATE_HPP_
