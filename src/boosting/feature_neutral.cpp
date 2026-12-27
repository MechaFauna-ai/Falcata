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
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

// Estimate dominant eigenvalue of G = (1/W) X_hat D_w X_hat^T via deterministic
// power iteration using a mixed-sign pseudo-random starting vector (avoids alignment
// with symmetric subdominant eigenvectors) plus a 5% cushion.
double EstimateSpectralScale(const std::vector<float>& x_hat,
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
  uint64_t rng_state = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(num_features);
  for (int32_t j = 0; j < num_features; ++j) {
    // SplitMix64 deterministic mixed-sign starting direction in [-1, 1].
    rng_state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const double val = (static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    v[static_cast<size_t>(j)] = val;
    norm0 += val * val;
  }
  norm0 = std::sqrt(norm0);
  if (!(norm0 > 1e-12)) {
    v[0] = 1.0;
    norm0 = 1.0;
  }
  for (int32_t j = 0; j < num_features; ++j) {
    v[static_cast<size_t>(j)] /= norm0;
  }

  std::vector<double> u(static_cast<size_t>(n_slice), 0.0);
  std::vector<double> v_next(static_cast<size_t>(num_features), 0.0);
  double lambda_est = 1.0;
  const double inv_wsum = 1.0 / wsum;
  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;

  constexpr int kPowerIters = 24;
  for (int it = 0; it < kPowerIters; ++it) {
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
  return std::max<double>(1.0, 1.05 * lambda_est);
}

}  // namespace

void FeatureNeutralizer::Init(const Dataset* train_data, const Config& config, bool use_cuda) {
  active_ = false;
  cuda_ready_ = false;
  built_for_cuda_ = use_cuda;
  deterministic_ = config.deterministic;
  per_era_ = config.feature_neutral_per_era;
  SetLambda(config.feature_neutral_lambda, config.learning_rate);
  max_features_ = config.feature_neutral_max_features;
  dataset_ptr_ = train_data;
  field_version_ = (train_data != nullptr) ? train_data->field_version() : 0;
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
  if (meta.has_non_finite_weight()) {
    Log::Fatal("FeatureNeutralizer requires finite sample weights (NaN or +/-inf detected).");
  }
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

  // Collect all candidate non-constant numerical features.
  std::vector<int> candidates;
  const int n_inner = train_data->num_features();
  candidates.reserve(static_cast<size_t>(n_inner));
  for (int f = 0; f < n_inner; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) {
      continue;
    }
    candidates.push_back(f);
  }
  if (candidates.empty()) {
    Log::Warning("FeatureNeutralizer: no non-constant numerical features found; neutralization skipped.");
    return;
  }

  // Extract raw (if available) or bin-midpoint feature values, filtering out features
  // that are constant (globally or within every era) BEFORE capping to max_features_.
  const bool has_raw = train_data->has_raw();
  const bool has_raw_double = train_data->has_raw_double();
  std::vector<float> tmp_col(static_cast<size_t>(num_data_), 0.0f);
  std::vector<double> raw_vals(static_cast<size_t>(num_data_), 0.0);

  // First pass: identify usable non-zero-variance feature indices without allocating full matrix up front
  // if max_features_ caps the final basis size.
  std::vector<int> usable_feats;
  usable_feats.reserve(candidates.size());

  auto extract_raw = [&](int f) -> bool {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (has_raw) {
      const double* raw_d = has_raw_double ? train_data->raw_index_double(f) : nullptr;
      if (raw_d != nullptr) {
        for (data_size_t i = 0; i < num_data_; ++i) raw_vals[static_cast<size_t>(i)] = raw_d[i];
      } else {
        const float* raw_f = train_data->raw_index(f);
        for (data_size_t i = 0; i < num_data_; ++i) raw_vals[static_cast<size_t>(i)] = static_cast<double>(raw_f[i]);
      }
      return true;
    }
    std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
    if (iter == nullptr) return false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      raw_vals[static_cast<size_t>(i)] = bm->BinRepresentativeValue(iter->Get(i));
    }
    return true;
  };

  auto standardize_current = [&](std::vector<uint8_t>* era_has_signal) -> bool {
    bool any_non_zero = false;
    if (!per_era_) {
      double v_min = std::numeric_limits<double>::infinity();
      double v_max = -std::numeric_limits<double>::infinity();
      double v_ref = 0.0;
      double w_fin = 0.0;
      bool has_pos = false;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (!(w > 0.0)) continue;
        if (!has_pos) {
          v_ref = v;
          has_pos = true;
        }
        if (v < v_min) v_min = v;
        if (v > v_max) v_max = v;
        w_fin += w;
      }
      const double v_scale = std::max<double>(1.0, std::max<double>(std::fabs(v_min), std::fabs(v_max)));
      if (!has_pos || !(w_fin > 0.0) || !(v_max - v_min > 1e-12 * v_scale)) return false;

      double sum_wdv = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (!(w > 0.0)) continue;
        sum_wdv += w * (v - v_ref);
      }
      const double mean = v_ref + sum_wdv / w_fin;
      double sum_wvar = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double v = raw_vals[static_cast<size_t>(i)];
        if (!std::isfinite(v)) continue;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (!(w > 0.0)) continue;
        const double d = v - mean;
        sum_wvar += w * d * d;
      }
      const double std_v = std::sqrt(std::max<double>(0.0, sum_wvar / total_weight_));
      if (!(std_v > 1e-12 * v_scale) || !std::isfinite(std_v)) return false;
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
        double v_min = std::numeric_limits<double>::infinity();
        double v_max = -std::numeric_limits<double>::infinity();
        double v_ref = 0.0;
        double w_fin = 0.0;
        bool has_pos = false;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          if (!std::isfinite(v)) continue;
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          if (!(w > 0.0)) continue;
          if (!has_pos) {
            v_ref = v;
            has_pos = true;
          }
          if (v < v_min) v_min = v;
          if (v > v_max) v_max = v;
          w_fin += w;
        }
        const double v_scale = std::max<double>(1.0, std::max<double>(std::fabs(v_min), std::fabs(v_max)));
        if (!has_pos || !(w_fin > 0.0) || !(v_max - v_min > 1e-12 * v_scale)) continue;

        double sum_wdv = 0.0;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          if (!std::isfinite(v)) continue;
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          if (!(w > 0.0)) continue;
          sum_wdv += w * (v - v_ref);
        }
        const double mean = v_ref + sum_wdv / w_fin;
        double sum_wvar = 0.0;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          if (!std::isfinite(v)) continue;
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
          if (!(w > 0.0)) continue;
          const double d = v - mean;
          sum_wvar += w * d * d;
        }
        const double std_v = std::sqrt(std::max<double>(0.0, sum_wvar / era_wsum_[static_cast<size_t>(e)]));
        if (!(std_v > 1e-12 * v_scale) || !std::isfinite(std_v)) continue;
        const double inv_std = 1.0 / std_v;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          const double v = raw_vals[static_cast<size_t>(row)];
          tmp_col[static_cast<size_t>(p)] = std::isfinite(v) ? static_cast<float>((v - mean) * inv_std) : 0.0f;
        }
        if (era_has_signal != nullptr) {
          (*era_has_signal)[static_cast<size_t>(e)] = 1u;
        }
        any_non_zero = true;
      }
    }
    return any_non_zero;
  };

  std::vector<float> kept_cols;
  std::vector<uint8_t> era_has_signal(static_cast<size_t>(per_era_ ? num_eras_ : 0), 0u);
  int32_t kept_count = 0;

  if (max_features_ > 0 && static_cast<int>(candidates.size()) > max_features_) {
    // Filter out constant/zero-variance features first so max_features_ never wastes slots on unusable columns.
    for (int f : candidates) {
      if (!extract_raw(f)) continue;
      if (standardize_current(nullptr)) {
        usable_feats.push_back(f);
      }
    }
    if (usable_feats.empty()) {
      Log::Warning("FeatureNeutralizer: all selected numerical features had zero variance; neutralization skipped.");
      return;
    }
    std::vector<int> selected;
    if (static_cast<int>(usable_feats.size()) > max_features_) {
      selected.reserve(static_cast<size_t>(max_features_));
      for (int k = 0; k < max_features_; ++k) {
        const size_t idx = (static_cast<size_t>(k) * usable_feats.size()) / static_cast<size_t>(max_features_);
        selected.push_back(usable_feats[idx]);
      }
    } else {
      selected = std::move(usable_feats);
    }
    kept_cols.reserve(selected.size() * static_cast<size_t>(num_data_));
    for (int f : selected) {
      if (!extract_raw(f)) continue;
      if (standardize_current(per_era_ ? &era_has_signal : nullptr)) {
        kept_cols.insert(kept_cols.end(), tmp_col.begin(), tmp_col.end());
        ++kept_count;
      }
    }
  } else {
    kept_cols.reserve(candidates.size() * static_cast<size_t>(num_data_));
    for (int f : candidates) {
      if (!extract_raw(f)) continue;
      if (standardize_current(per_era_ ? &era_has_signal : nullptr)) {
        kept_cols.insert(kept_cols.end(), tmp_col.begin(), tmp_col.end());
        ++kept_count;
      }
    }
  }

  if (kept_count == 0) {
    Log::Warning("FeatureNeutralizer: all selected numerical features had zero variance; neutralization skipped.");
    return;
  }

  num_features_ = kept_count;
  x_hat_ = std::move(kept_cols);

  if (!per_era_) {
    global_gamma_ = EstimateSpectralScale(x_hat_, num_data_, num_features_, 0, num_data_,
                                          nullptr, weights_, total_weight_);
    num_global_chunks_ = static_cast<int32_t>((static_cast<int64_t>(num_data_) + kChunkElems - 1) / kChunkElems);
  } else {
    // Only eras with at least one varying feature receive exposure penalty gradients and Hessians.
    int32_t active_eras = 0;
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_has_signal[static_cast<size_t>(e)] == 0u) {
        era_valid_[static_cast<size_t>(e)] = 0u;
      } else if (era_valid_[static_cast<size_t>(e)] != 0u) {
        ++active_eras;
      }
    }
    if (active_eras < 1) {
      x_hat_.clear();
      num_features_ = 0;
      Log::Warning("FeatureNeutralizer: no era had non-zero feature variance; neutralization skipped.");
      return;
    }

    era_gamma_.assign(static_cast<size_t>(num_eras_), 1.0);
    era_block_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      if (era_valid_[static_cast<size_t>(e)] != 0u) {
        era_gamma_[static_cast<size_t>(e)] = EstimateSpectralScale(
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

#ifdef USE_CUDA
void FeatureNeutralizer::InitShardFromGlobal(const FeatureNeutralizer& global_fn,
                                             const Dataset* local_dataset,
                                             const data_size_t local_start,
#ifdef USE_NCCL
                                             const data_size_t local_num_data,
                                             ncclComm_t nccl_comm) {
#else
                                             const data_size_t local_num_data) {
#endif  // USE_NCCL
  active_ = false;
  cuda_ready_ = false;
  built_for_cuda_ = true;
  deterministic_ = global_fn.deterministic_;
  per_era_ = global_fn.per_era_;
  lambda_ = global_fn.lambda_;
  hess_lambda_ = global_fn.hess_lambda_;
  max_features_ = global_fn.max_features_;
  dataset_ptr_ = local_dataset;
  field_version_ = (local_dataset != nullptr) ? local_dataset->field_version() : 0;
  num_data_ = local_num_data;
  num_features_ = global_fn.num_features_;
  total_weight_ = global_fn.total_weight_;
  global_gamma_ = global_fn.global_gamma_;
  num_eras_ = global_fn.num_eras_;
  era_wsum_ = global_fn.era_wsum_;
  era_gamma_ = global_fn.era_gamma_;
  era_valid_ = global_fn.era_valid_;
#ifdef USE_NCCL
  nccl_comm_ = nccl_comm;
#endif  // USE_NCCL
  x_hat_.clear();
  era_offsets_.clear();
  era_rows_.clear();
  pos_era_.clear();
  block_starts_.clear();
  block_ends_.clear();
  block_era_.clear();
  era_block_offsets_.clear();
  num_global_chunks_ = 0;
  total_era_blocks_ = 0;

  if (!global_fn.active_ || num_features_ <= 0 || local_dataset == nullptr) {
    return;
  }
  const Metadata& local_meta = local_dataset->metadata();
  weights_ = local_meta.weights();
  const data_size_t global_n = global_fn.num_data_;
  CHECK_GE(local_start, 0);
  CHECK_GE(local_num_data, 0);
  CHECK_LE(local_start + local_num_data, global_n);

  if (!per_era_) {
    x_hat_.assign(static_cast<size_t>(num_features_) * static_cast<size_t>(num_data_), 0.0f);
    for (int32_t j = 0; j < num_features_; ++j) {
      const float* src = global_fn.x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(global_n) +
                         static_cast<size_t>(local_start);
      float* dst = x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(num_data_);
      if (num_data_ > 0) {
        std::copy(src, src + static_cast<size_t>(num_data_), dst);
      }
    }
    num_global_chunks_ =
        (num_data_ > 0) ? static_cast<int32_t>((static_cast<int64_t>(num_data_) + kChunkElems - 1) / kChunkElems) : 0;
  } else {
    // Map global row -> global CSR position in global_fn.era_rows_, then build local CSR schedule.
    std::vector<data_size_t> global_row_to_pos(static_cast<size_t>(global_n), -1);
    for (data_size_t pos = 0; pos < global_n; ++pos) {
      global_row_to_pos[static_cast<size_t>(global_fn.era_rows_[static_cast<size_t>(pos)])] = pos;
    }
    const data_size_t* local_eras = local_meta.eras();
    std::vector<data_size_t> counts(static_cast<size_t>(num_eras_), 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = local_eras[i];
      if (e >= 0 && e < num_eras_) {
        ++counts[static_cast<size_t>(e)];
      }
    }
    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] = era_offsets_[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }
    era_rows_.resize(static_cast<size_t>(num_data_));
    pos_era_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = era_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = local_eras[i];
      if (e >= 0 && e < num_eras_) {
        const data_size_t pos = cursor[static_cast<size_t>(e)]++;
        era_rows_[static_cast<size_t>(pos)] = i;
        pos_era_[static_cast<size_t>(pos)] = e;
      }
    }
    x_hat_.assign(static_cast<size_t>(num_features_) * static_cast<size_t>(num_data_), 0.0f);
    for (int32_t j = 0; j < num_features_; ++j) {
      const float* src_col = global_fn.x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(global_n);
      float* dst_col = x_hat_.data() + static_cast<size_t>(j) * static_cast<size_t>(num_data_);
      for (data_size_t pos = 0; pos < num_data_; ++pos) {
        const data_size_t g_row = local_start + era_rows_[static_cast<size_t>(pos)];
        const data_size_t g_pos = global_row_to_pos[static_cast<size_t>(g_row)];
        dst_col[static_cast<size_t>(pos)] = (g_pos >= 0) ? src_col[static_cast<size_t>(g_pos)] : 0.0f;
      }
    }
    era_block_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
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
  UploadToCUDA(local_dataset);
}
#endif  // USE_CUDA

void FeatureNeutralizer::ApplyCPU(const double* scores, score_t* gradients, score_t* hessians) const {
  if (!active_ || !(lambda_ > 0.0) || scores == nullptr || gradients == nullptr || hessians == nullptr) {
    return;
  }
  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;

  if (!per_era_) {
    // Pass 1: weighted score mean (deterministic ordered reduction when deterministic_ is true).
    double sum_ws = 0.0;
    if (deterministic_) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        sum_ws += w * scores[i];
      }
    } else {
      #pragma omp parallel for schedule(static) num_threads(n_threads) reduction(+:sum_ws)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        sum_ws += w * scores[i];
      }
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

    // Pass 3: add penalty gradient and LR-damped curvature to every row.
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
