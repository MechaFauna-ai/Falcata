/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include "feature_neutral.hpp"

#include <Falcata/bin.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

// Estimate spectral norm upper bound gamma >= lambda_max((1/W) X D_w X^T) via
// deterministic power iteration on contiguous slice [beg, end) in CSR/row order.
double EstimateSpectralBound(const std::vector<float>& x_hat,
                             data_size_t num_data,
                             int32_t num_features,
                             data_size_t beg,
                             data_size_t end,
                             const data_size_t* pos_to_row,
                             const label_t* weights,
                             double wsum) {
  if (num_features <= 1 || !(wsum > 0.0) || end <= beg) {
    return 1.0;
  }
  const int32_t n_slice = end - beg;
  std::vector<double> v(static_cast<size_t>(num_features), 0.0);
  double norm0 = 0.0;
  for (int32_t j = 0; j < num_features; ++j) {
    // Non-canceling deterministic initial vector.
    const double val = 1.0 + 0.1 * std::cos(static_cast<double>(j + 1));
    v[static_cast<size_t>(j)] = val;
    norm0 += val * val;
  }
  norm0 = std::sqrt(norm0);
  for (int32_t j = 0; j < num_features; ++j) {
    v[static_cast<size_t>(j)] /= norm0;
  }

  std::vector<double> u(static_cast<size_t>(n_slice), 0.0);
  std::vector<double> v_next(static_cast<size_t>(num_features), 0.0);
  double lambda_est = 1.0;
  const double inv_wsum = 1.0 / wsum;
  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;

  constexpr int kPowerIters = 16;
  for (int it = 0; it < kPowerIters; ++it) {
    // u[k] = sum_j v[j] * x_hat[j * num_data + beg + k]
    #pragma omp parallel for schedule(static) num_threads(n_threads) if (n_slice >= 4096)
    for (data_size_t k = 0; k < n_slice; ++k) {
      const size_t pos = static_cast<size_t>(beg + k);
      double acc = 0.0;
      for (int32_t j = 0; j < num_features; ++j) {
        acc += v[static_cast<size_t>(j)] *
               static_cast<double>(x_hat[static_cast<size_t>(j) * static_cast<size_t>(num_data) + pos]);
      }
      u[static_cast<size_t>(k)] = acc;
    }

    // v_next[j] = (1 / wsum) * sum_k w_k * u[k] * x_hat[j * num_data + beg + k]
    #pragma omp parallel for schedule(static) num_threads(n_threads) if (num_features >= 4 && n_slice >= 1024)
    for (int32_t j = 0; j < num_features; ++j) {
      const float* col = x_hat.data() + static_cast<size_t>(j) * static_cast<size_t>(num_data) +
                         static_cast<size_t>(beg);
      double acc = 0.0;
      for (data_size_t k = 0; k < n_slice; ++k) {
        const data_size_t row = (pos_to_row != nullptr) ? pos_to_row[beg + k] : (beg + k);
        const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
        acc += w * u[static_cast<size_t>(k)] * static_cast<double>(col[k]);
      }
      v_next[static_cast<size_t>(j)] = acc * inv_wsum;
    }

    double norm_sq = 0.0;
    for (int32_t j = 0; j < num_features; ++j) {
      norm_sq += v_next[static_cast<size_t>(j)] * v_next[static_cast<size_t>(j)];
    }
    const double norm = std::sqrt(norm_sq);
    if (!(norm > 1e-12) || !std::isfinite(norm)) {
      return 1.0;
    }
    lambda_est = norm;
    const double inv_norm = 1.0 / norm;
    for (int32_t j = 0; j < num_features; ++j) {
      v[static_cast<size_t>(j)] = v_next[static_cast<size_t>(j)] * inv_norm;
    }
  }
  // 5% safety cushion guarantees gamma >= lambda_max(G) even with near-tied top eigenvalues.
  return std::max<double>(1.0, 1.05 * lambda_est);
}

}  // namespace

void FeatureNeutralizer::Init(const Dataset* train_data, const Config& config, bool use_cuda) {
  active_ = false;
  cuda_ready_ = false;
  per_era_ = config.feature_neutral_per_era;
  SetLambda(config.feature_neutral_lambda, config.learning_rate);
  max_features_ = config.feature_neutral_max_features;
  num_data_ = 0;
  num_features_ = 0;
  weights_ = nullptr;
  total_weight_ = 0.0;
  global_gamma_ = 1.0;
  x_hat_.clear();
  era_offsets_.clear();
  era_rows_.clear();
  pos_era_.clear();
  era_wsum_.clear();
  era_gamma_.clear();
  era_valid_.clear();
  block_starts_.clear();
  block_ends_.clear();
  block_era_.clear();
  era_block_offsets_.clear();
  num_global_chunks_ = 0;
  total_era_blocks_ = 0;

  if (!(lambda_ > 0.0) || train_data == nullptr) {
    return;
  }

  num_data_ = train_data->num_data();
  if (num_data_ < 2) {
    return;
  }

  const Metadata& meta = train_data->metadata();
  weights_ = meta.weights();
  total_weight_ = 0.0;
  for (data_size_t i = 0; i < num_data_; ++i) {
    const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("FeatureNeutralizer: invalid sample weight %g at row %d.", w, i);
    }
    total_weight_ += w;
  }
  if (!(total_weight_ > 0.0)) {
    return;
  }

  if (per_era_) {
    const data_size_t* eras = meta.eras();
    num_eras_ = meta.num_eras();
    if (eras == nullptr || num_eras_ < 1) {
      Log::Fatal("feature_neutral_per_era=true requires Dataset era metadata (got %d eras). "
                 "Pass era=... to Dataset or call dataset.set_era(...).", num_eras_);
    }
    std::vector<data_size_t> counts(static_cast<size_t>(num_eras_), 0);
    era_wsum_.assign(static_cast<size_t>(num_eras_), 0.0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras[i];
      if (e < 0 || e >= num_eras_) {
        Log::Fatal("FeatureNeutralizer: era[%d]=%d out of [0, %d).", i, e, num_eras_);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      ++counts[static_cast<size_t>(e)];
      era_wsum_[static_cast<size_t>(e)] += w;
    }
    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] =
          era_offsets_[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }
    era_rows_.resize(static_cast<size_t>(num_data_));
    pos_era_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = era_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras[i];
      const data_size_t pos = cursor[static_cast<size_t>(e)]++;
      era_rows_[static_cast<size_t>(pos)] = i;
      pos_era_[static_cast<size_t>(pos)] = e;
    }
    era_valid_.assign(static_cast<size_t>(num_eras_), 0u);
    int32_t valid_eras = 0;
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (counts[static_cast<size_t>(e)] >= 2 && era_wsum_[static_cast<size_t>(e)] > 0.0) {
        era_valid_[static_cast<size_t>(e)] = 1u;
        ++valid_eras;
      }
    }
    if (valid_eras < 1) {
      Log::Warning("FeatureNeutralizer: no valid eras with >= 2 rows and positive weight; neutralization skipped.");
      return;
    }
  }

  // Select eligible non-constant numerical features.
  std::vector<int> eligible;
  const int n_inner = train_data->num_features();
  eligible.reserve(static_cast<size_t>(n_inner));
  for (int f = 0; f < n_inner; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) {
      continue;
    }
    eligible.push_back(f);
  }
  if (eligible.empty()) {
    Log::Warning("FeatureNeutralizer: no non-constant numerical features found; neutralization skipped.");
    return;
  }

  std::vector<int> selected;
  if (max_features_ > 0 && static_cast<int>(eligible.size()) > max_features_) {
    selected.reserve(static_cast<size_t>(max_features_));
    for (int k = 0; k < max_features_; ++k) {
      const size_t idx = (static_cast<size_t>(k) * eligible.size()) / static_cast<size_t>(max_features_);
      selected.push_back(eligible[idx]);
    }
  } else {
    selected = std::move(eligible);
  }

  // Extract raw (if available) or bin-midpoint feature values, then standardize globally or per-era.
  const bool has_raw = train_data->has_raw();
  const bool has_raw_double = train_data->has_raw_double();
  std::vector<float> tmp_col(static_cast<size_t>(num_data_), 0.0f);
  std::vector<double> raw_vals(static_cast<size_t>(num_data_), 0.0);
  std::vector<float> kept_cols;
  kept_cols.reserve(selected.size() * static_cast<size_t>(num_data_));
  int32_t kept_count = 0;

  for (int f : selected) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (has_raw) {
      const double* raw_d = has_raw_double ? train_data->raw_index_double(f) : nullptr;
      if (raw_d != nullptr) {
        for (data_size_t i = 0; i < num_data_; ++i) {
          raw_vals[static_cast<size_t>(i)] = raw_d[i];
        }
      } else {
        const float* raw_f = train_data->raw_index(f);
        for (data_size_t i = 0; i < num_data_; ++i) {
          raw_vals[static_cast<size_t>(i)] = static_cast<double>(raw_f[i]);
        }
      }
    } else {
      std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
      if (iter == nullptr) continue;
      for (data_size_t i = 0; i < num_data_; ++i) {
        raw_vals[static_cast<size_t>(i)] = bm->BinRepresentativeValue(iter->Get(i));
      }
    }

    bool any_non_zero = false;
    if (!per_era_) {
      double w_fin = 0.0;
      double sum_wx = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        w_fin += w;
        sum_wx += w * v;
      }
      if (!(w_fin > 0.0)) continue;
      const double mean = sum_wx / w_fin;
      double sum_wvar = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        const double d = v - mean;
        sum_wvar += w * d * d;
      }
      const double std_v = std::sqrt(std::max<double>(0.0, sum_wvar / total_weight_));
      if (!(std_v > 1e-12) || !std::isfinite(std_v)) continue;
      const double inv_std = 1.0 / std_v;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        tmp_col[static_cast<size_t>(i)] = std::isfinite(v) ? static_cast<float>((v - mean) * inv_std) : 0.0f;
      }
      any_non_zero = true;
    } else {
      std::fill(tmp_col.begin(), tmp_col.end(), 0.0f);
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
        const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
        const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
        double w_fin = 0.0;
        double sum_wx = 0.0;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          if (!std::isfinite(v)) continue;
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          w_fin += w;
          sum_wx += w * v;
        }
        if (!(w_fin > 0.0)) continue;
        const double mean = sum_wx / w_fin;
        double sum_wvar = 0.0;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          if (!std::isfinite(v)) continue;
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          const double d = v - mean;
          sum_wvar += w * d * d;
        }
        const double std_v = std::sqrt(std::max<double>(0.0, sum_wvar / era_wsum_[static_cast<size_t>(e)]));
        if (!(std_v > 1e-12) || !std::isfinite(std_v)) continue;
        const double inv_std = 1.0 / std_v;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          tmp_col[static_cast<size_t>(p)] = std::isfinite(v) ? static_cast<float>((v - mean) * inv_std) : 0.0f;
        }
        any_non_zero = true;
      }
    }

    if (any_non_zero) {
      kept_cols.insert(kept_cols.end(), tmp_col.begin(), tmp_col.end());
      ++kept_count;
    }
  }

  if (kept_count == 0) {
    Log::Warning("FeatureNeutralizer: all selected numerical features had zero variance; neutralization skipped.");
    return;
  }

  num_features_ = kept_count;
  x_hat_ = std::move(kept_cols);

  if (!per_era_) {
    global_gamma_ = EstimateSpectralBound(x_hat_, num_data_, num_features_, 0, num_data_,
                                          nullptr, weights_, total_weight_);
    num_global_chunks_ = static_cast<int32_t>((static_cast<int64_t>(num_data_) + kChunkElems - 1) / kChunkElems);
  } else {
    era_gamma_.assign(static_cast<size_t>(num_eras_), 1.0);
    era_block_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      if (era_valid_[static_cast<size_t>(e)] != 0u) {
        era_gamma_[static_cast<size_t>(e)] = EstimateSpectralBound(
            x_hat_, num_data_, num_features_, beg, end,
            era_rows_.data(), weights_, era_wsum_[static_cast<size_t>(e)]);
      }
      era_block_offsets_[static_cast<size_t>(e)] = static_cast<int32_t>(block_starts_.size());
      for (int64_t pos = static_cast<int64_t>(beg); pos < static_cast<int64_t>(end); pos += kChunkElems) {
        block_starts_.push_back(static_cast<data_size_t>(pos));
        block_ends_.push_back(static_cast<data_size_t>(std::min<int64_t>(pos + kChunkElems, end)));
        block_era_.push_back(e);
      }
    }
    era_block_offsets_[static_cast<size_t>(num_eras_)] = static_cast<int32_t>(block_starts_.size());
    total_era_blocks_ = static_cast<int32_t>(block_starts_.size());
  }

  active_ = true;

#ifdef USE_CUDA
  if (use_cuda) {
    UploadToCUDA(train_data);
  }
#else
  (void)use_cuda;
#endif  // USE_CUDA
}

void FeatureNeutralizer::ApplyCPU(const double* scores, score_t* gradients, score_t* hessians) const {
  if (!active_ || !(lambda_ > 0.0) || scores == nullptr || gradients == nullptr || hessians == nullptr) {
    return;
  }
  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;

  if (!per_era_) {
    // Pass 1: weighted score mean (improves numerical stability with large score offsets).
    double sum_ws = 0.0;
    #pragma omp parallel for schedule(static) num_threads(n_threads) reduction(+:sum_ws)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      sum_ws += w * scores[i];
    }
    const double sm = sum_ws / total_weight_;

    // Pass 2: per-feature exposure c_j = (1/W) sum_i w_i (s_i - sm) x_hat_{ji}, alpha_j = (lambda/gamma) c_j.
    std::vector<double> alpha(static_cast<size_t>(num_features_), 0.0);
    const double scale = lambda_ / (global_gamma_ * total_weight_);
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t j = 0; j < num_features_; ++j) {
      const float* col = x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(num_data_);
      double dot = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        dot += w * (scores[i] - sm) * static_cast<double>(col[i]);
      }
      alpha[static_cast<size_t>(j)] = scale * dot;
    }

    // Pass 3: add penalty gradient and majorizer Hessian to every row.
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!(w > 0.0)) continue;
      double acc = 0.0;
      for (int32_t j = 0; j < num_features_; ++j) {
        acc += alpha[static_cast<size_t>(j)] *
               static_cast<double>(x_hat_[static_cast<size_t>(j) * static_cast<size_t>(num_data_) +
                                          static_cast<size_t>(i)]);
      }
      gradients[i] += static_cast<score_t>(w * acc);
      hessians[i] += static_cast<score_t>(hess_lambda_ * w);
    }
  } else {
    // Per-era mode: independent exposure neutralization within each valid era.
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      const double we = era_wsum_[static_cast<size_t>(e)];
      double sum_ws = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        sum_ws += w * scores[row];
      }
      const double sm = sum_ws / we;

      std::vector<double> alpha(static_cast<size_t>(num_features_), 0.0);
      const double scale = lambda_ / (era_gamma_[static_cast<size_t>(e)] * we);
      for (int32_t j = 0; j < num_features_; ++j) {
        const float* col = x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(num_data_);
        double dot = 0.0;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          dot += w * (scores[row] - sm) * static_cast<double>(col[p]);
        }
        alpha[static_cast<size_t>(j)] = scale * dot;
      }

      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        double acc = 0.0;
        for (int32_t j = 0; j < num_features_; ++j) {
          acc += alpha[static_cast<size_t>(j)] *
                 static_cast<double>(x_hat_[static_cast<size_t>(j) * static_cast<size_t>(num_data_) +
                                            static_cast<size_t>(p)]);
        }
        gradients[row] += static_cast<score_t>(w * acc);
        hessians[row] += static_cast<score_t>(hess_lambda_ * w);
      }
    }
  }
}

}  // namespace Falcata
