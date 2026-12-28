/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_ERA_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_ERA_OBJECTIVE_HPP_

#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Per-era Pearson correlation (``era_corr``) and clipped per-era correlation Sharpe-ratio
 *        surrogate (``era_sharpe``) boosting objectives for multi-era / temporally shifted
 *        datasets such as Numerai and TabReD (requires ``Dataset(..., era=...)``).
 *
 * For each valid era e with rows I_e (n_e >= 2, positive weighted target variance):
 *   y_hat_i = (y_i - mean_e(y)) / std_e(y)
 *   s_bar_e = weighted mean of predictions in era e
 *   s_std_e = hypot(sqrt(weighted var_e(s)), era_corr_eps)
 *   r_e     = (1 / W_e) * sum_{i in I_e} w_i * (s_i - s_bar_e) * y_hat_i / s_std_e
 *
 * ``era_corr`` maximizes mean_e(r_e).
 * ``era_sharpe`` uses the population-variance Sharpe chain-rule per-era weights
 * u_e = max(era_sharpe_min_weight, 1 - (mu_r / sigma_r^2) * (r_e - mu_r)) (renormalized to
 * mean 1.0) to up-weight lagging eras while keeping every era's curvature strictly positive.
 * Note that clamping u_e >= era_sharpe_min_weight >= 0 makes ``era_sharpe`` a positive-weight
 * Sharpe-inspired surrogate (exact Sharpe gradients can assign negative weights to leading eras),
 * and the ``era_sharpe`` evaluation metric uses sample variance (ddof=1, Numerai convention).
 *
 * Uses the orthogonal correlation curvature ``max(r_e, kCurvatureFloor) * inv_sstd^2`` globally
 * normalized so total Hessian mass equals total valid sample weight at every iteration, keeping
 * Newton steps proportional to ``s_std_e`` on weak-signal data instead of overshooting.
 */
class EraObjective : public ObjectiveFunction {
 public:
  static constexpr double kCurvatureFloor = 0.05;

  enum class Mode : int {
    kEraCorr = 0,
    kEraSharpe = 1,
  };

  explicit EraObjective(const Config& config, Mode mode = Mode::kEraCorr)
      : mode_(mode),
        corr_eps_(config.era_corr_eps),
        sharpe_eps_(config.era_sharpe_eps),
        sharpe_min_weight_(config.era_sharpe_min_weight) {
    ValidateParams();
  }

  explicit EraObjective(const std::vector<std::string>& strs, Mode mode = Mode::kEraCorr)
      : mode_(mode) {
    for (const auto& s : strs) {
      auto tok = Common::Split(s.c_str(), ':');
      if (tok.size() == 2) {
        if (tok[0] == std::string("corr_eps")) {
          Common::Atof(tok[1].c_str(), &corr_eps_);
        } else if (tok[0] == std::string("sharpe_eps")) {
          Common::Atof(tok[1].c_str(), &sharpe_eps_);
        } else if (tok[0] == std::string("min_weight")) {
          Common::Atof(tok[1].c_str(), &sharpe_min_weight_);
        }
      }
    }
    ValidateParams();
  }

  ~EraObjective() override {}

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kNone, 1.0};
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    eras_ = metadata.eras();
    num_eras_ = metadata.num_eras();

    if (metadata.has_nan_label() && metadata.first_nan_label_row() >= 0) {
      Log::Fatal("objective=%s requires finite labels (NaN at row %d).",
                 GetName(), metadata.first_nan_label_row());
    }
    if (metadata.has_non_finite_label()) {
      Log::Fatal("objective=%s requires finite labels (NaN or +/-inf detected).", GetName());
    }
    if (metadata.has_non_finite_weight()) {
      Log::Fatal("objective=%s requires finite sample weights (NaN or +/-inf detected).", GetName());
    }
    if (eras_ == nullptr || num_eras_ < 1) {
      Log::Fatal("objective=%s requires Dataset era metadata (got %d eras). "
                 "Pass era=... to Dataset or call dataset.set_era(...).",
                 GetName(), num_eras_);
    }

    std::vector<data_size_t> era_counts(static_cast<size_t>(num_eras_), 0);
    era_wsum_.assign(static_cast<size_t>(num_eras_), 0.0);

    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras_[i];
      if (e < 0 || e >= num_eras_) {
        Log::Fatal("EraObjective: era[%d]=%d out of [0, %d).", i, e, num_eras_);
      }
      const double y = static_cast<double>(label_[i]);
      if (!std::isfinite(y)) {
        Log::Fatal("EraObjective: non-finite label at row %d.", i);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("EraObjective: invalid sample weight %g at row %d.", w, i);
      }
      ++era_counts[static_cast<size_t>(e)];
      era_wsum_[static_cast<size_t>(e)] += w;
    }

    // Build deterministic CSR era -> sorted row indices.
    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] =
          era_offsets_[static_cast<size_t>(e)] + era_counts[static_cast<size_t>(e)];
    }
    era_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = era_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t e = static_cast<size_t>(eras_[i]);
      era_rows_[static_cast<size_t>(cursor[e]++)] = i;
    }

    era_ymean_.assign(static_cast<size_t>(num_eras_), 0.0);
    era_ystd_.assign(static_cast<size_t>(num_eras_), 0.0);
    era_valid_.assign(static_cast<size_t>(num_eras_), 0u);
    era_ref_row_.assign(static_cast<size_t>(num_eras_), 0);
    y_hat_.assign(static_cast<size_t>(num_data_), 0.0);

    num_valid_eras_ = 0;
    total_valid_weight_ = 0.0;
    for (int32_t e = 0; e < num_eras_; ++e) {
      const double we = era_wsum_[static_cast<size_t>(e)];
      if (era_counts[static_cast<size_t>(e)] < 2 || !(we > 0.0)) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];

      // Exact constancy check over positive-weight rows + shifted mean for catastrophic-cancellation safety.
      double y_min = std::numeric_limits<double>::infinity();
      double y_max = -std::numeric_limits<double>::infinity();
      double y_ref = 0.0;
      bool has_pos_w = false;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        const double y = static_cast<double>(label_[row]);
        if (!has_pos_w) {
          y_ref = y;
          era_ref_row_[static_cast<size_t>(e)] = row;
          has_pos_w = true;
        }
        if (y < y_min) y_min = y;
        if (y > y_max) y_max = y;
      }
      const double y_scale = std::max<double>(1.0, std::max<double>(std::fabs(y_min), std::fabs(y_max)));
      if (!has_pos_w || !(y_max - y_min > 1e-12 * y_scale)) {
        continue;
      }

      double sum_wdy_ref = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        sum_wdy_ref += w * (static_cast<double>(label_[row]) - y_ref);
      }
      const double ym = y_ref + sum_wdy_ref / we;
      era_ymean_[static_cast<size_t>(e)] = ym;

      double var_acc = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        const double dy = static_cast<double>(label_[row]) - ym;
        var_acc += w * dy * dy;
      }
      const double ystd = std::sqrt(std::max<double>(0.0, var_acc / we));
      era_ystd_[static_cast<size_t>(e)] = ystd;
      if (ystd > 1e-12 * y_scale && std::isfinite(ystd)) {
        era_valid_[static_cast<size_t>(e)] = 1u;
        ++num_valid_eras_;
        total_valid_weight_ += we;
        const double inv_ystd = 1.0 / ystd;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          y_hat_[static_cast<size_t>(row)] = (static_cast<double>(label_[row]) - ym) * inv_ystd;
        }
      }
    }

    if (num_valid_eras_ < 1) {
      Log::Fatal("objective=%s requires at least 1 valid era with >= 2 positive-weight rows and non-constant labels.",
                 GetName());
    }
    if (mode_ == Mode::kEraSharpe && num_valid_eras_ < 2) {
      Log::Fatal("objective=era_sharpe requires at least 2 valid eras with non-constant labels (got %d).",
                 num_valid_eras_);
    }

    era_params_.assign(static_cast<size_t>(num_eras_) * 4, 0.0);
  }

  void InitFromGlobalMetadata(const Metadata& global_metadata,
                              const data_size_t global_num_data,
                              const Metadata& local_metadata,
                              const data_size_t local_start,
                              const data_size_t local_num_data) {
    CHECK_GE(local_start, 0);
    CHECK_GE(local_num_data, 0);
    CHECK_LE(local_start + local_num_data, global_num_data);
    // Compute exact global era validity, global era_wsum_, global era_ymean_/era_ystd_, and global y_hat_.
    Init(global_metadata, global_num_data);

    // Slice y_hat_ and rebuild local CSR era_offsets_/era_rows_ for this rank's shard.
    std::vector<double> local_y_hat(static_cast<size_t>(local_num_data), 0.0);
    for (data_size_t i = 0; i < local_num_data; ++i) {
      local_y_hat[static_cast<size_t>(i)] = y_hat_[static_cast<size_t>(local_start + i)];
    }
    y_hat_.swap(local_y_hat);

    num_data_ = local_num_data;
    label_ = local_metadata.label();
    weights_ = local_metadata.weights();
    eras_ = local_metadata.eras();
    if (local_num_data > 0 && eras_ == nullptr) {
      Log::Fatal("EraObjective::InitFromGlobalMetadata requires local era metadata.");
    }
    std::vector<data_size_t> local_counts(static_cast<size_t>(num_eras_), 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras_[i];
      if (e < 0 || e >= num_eras_) {
        Log::Fatal("EraObjective: local era[%d]=%d out of [0, %d).", i, e, num_eras_);
      }
      ++local_counts[static_cast<size_t>(e)];
    }
    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] =
          era_offsets_[static_cast<size_t>(e)] + local_counts[static_cast<size_t>(e)];
    }
    era_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = era_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t e = static_cast<size_t>(eras_[i]);
      era_rows_[static_cast<size_t>(cursor[e]++)] = i;
    }
    era_ref_row_.assign(static_cast<size_t>(num_eras_), 0);
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    std::vector<double> era_sdelta_mean(static_cast<size_t>(num_eras_), 0.0);
    std::vector<double> era_svar(static_cast<size_t>(num_eras_), 0.0);
    std::vector<double> era_cov(static_cast<size_t>(num_eras_), 0.0);

    // Two-pass shifted centered score mean, variance, and covariance with y_hat
    // (shift by era_ref_row_[e] prevents catastrophic cancellation on constant offset scores).
    const int n_threads = OMP_NUM_THREADS();
    (void)n_threads;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      const double we = era_wsum_[static_cast<size_t>(e)];
      const double inv_we = 1.0 / we;
      const double s_ref = score[era_ref_row_[static_cast<size_t>(e)]];
      double sum_wds_ref = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        sum_wds_ref += w * (score[row] - s_ref);
      }
      const double dsm = sum_wds_ref / we;
      era_sdelta_mean[static_cast<size_t>(e)] = dsm;
      double sum_ds2 = 0.0;
      double sum_dsy = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        const double ds = (score[row] - s_ref) - dsm;
        sum_ds2 += w * ds * ds;
        sum_dsy += w * ds * y_hat_[static_cast<size_t>(row)];
      }
      era_svar[static_cast<size_t>(e)] = std::max<double>(0.0, sum_ds2 * inv_we);
      era_cov[static_cast<size_t>(e)] = sum_dsy * inv_we;
    }

    ComputeEraGradParams(era_sdelta_mean, era_svar, era_cov, &era_params_);

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras_[i];
      if (era_valid_[static_cast<size_t>(e)] == 0u) {
        gradients[i] = 0.0f;
        hessians[i] = 0.0f;
        continue;
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!(w > 0.0)) {
        gradients[i] = 0.0f;
        hessians[i] = 0.0f;
        continue;
      }
      const double* ep = era_params_.data() + static_cast<size_t>(e) * 4;
      const double dsm = ep[0];
      const double inv_sstd = ep[1];
      const double r_e = ep[2];
      const double coeff = ep[3];
      const double s_ref = score[era_ref_row_[static_cast<size_t>(e)]];
      const double s_norm = ((score[i] - s_ref) - dsm) * inv_sstd;
      const double r_curv = std::max<double>(r_e, kCurvatureFloor);
      const double g = -(coeff * inv_sstd) * w * (y_hat_[static_cast<size_t>(i)] - r_e * s_norm);
      const double h = (coeff * inv_sstd) * (inv_sstd * r_curv) * w;
      gradients[i] = static_cast<score_t>(g);
      hessians[i] = static_cast<score_t>(h);
    }
  }

  const char* GetName() const override {
    return (mode_ == Mode::kEraSharpe) ? "era_sharpe" : "era_corr";
  }

  bool IsConstantHessian() const override { return false; }

  double BoostFromScore(int) const override {
    // Correlation is shift-invariant per era; starting at 0.0 keeps initial scores clean.
    return 0.0;
  }

  std::string ToString() const override {
    std::stringstream ss;
    ss << GetName() << " corr_eps:" << corr_eps_
       << " sharpe_eps:" << sharpe_eps_
       << " min_weight:" << sharpe_min_weight_;
    return ss.str();
  }

 protected:
  void ValidateParams() const {
    if (!std::isfinite(corr_eps_) || corr_eps_ < 1e-12 || corr_eps_ > 1e6) {
      Log::Fatal("era_corr_eps must be finite and in [1e-12, 1e6] (got %g).", corr_eps_);
    }
    if (!std::isfinite(sharpe_eps_) || sharpe_eps_ < 1e-12 || sharpe_eps_ > 1e6) {
      Log::Fatal("era_sharpe_eps must be finite and in [1e-12, 1e6] (got %g).", sharpe_eps_);
    }
    if (!std::isfinite(sharpe_min_weight_) || sharpe_min_weight_ < 0.0 || sharpe_min_weight_ > 1e6) {
      Log::Fatal("era_sharpe_min_weight must be finite and in [0, 1e6] (got %g).", sharpe_min_weight_);
    }
  }

  // Given per-era (s_delta_mean, s_var, cov_sy) shifted by era_ref_row_[e], compute packed per-era
  // parameters [4 * num_eras_]:
  //   [0] = s_delta_mean, [1] = inv_sstd, [2] = r_e,
  //   [3] = coeff_e = u_e * (W_tot / (E_valid * W_e)) * global_norm.
  void ComputeEraGradParams(const std::vector<double>& era_smean,
                            const std::vector<double>& era_svar,
                            const std::vector<double>& era_cov,
                            std::vector<double>* out_params) const {
    out_params->assign(static_cast<size_t>(num_eras_) * 4, 0.0);
    std::vector<double> era_r(static_cast<size_t>(num_eras_), 0.0);
    std::vector<double> era_inv_sstd(static_cast<size_t>(num_eras_), 0.0);
    double sum_r = 0.0;

    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      // Use std::hypot to avoid underflow/overflow across extreme score or epsilon scales.
      const double sstd = std::hypot(std::sqrt(std::max<double>(0.0, era_svar[static_cast<size_t>(e)])), corr_eps_);
      const double inv_sstd = 1.0 / sstd;
      double r_e = era_cov[static_cast<size_t>(e)] * inv_sstd;
      if (r_e > 1.0) r_e = 1.0;
      if (r_e < -1.0) r_e = -1.0;
      era_r[static_cast<size_t>(e)] = r_e;
      era_inv_sstd[static_cast<size_t>(e)] = inv_sstd;
      sum_r += r_e;
    }

    std::vector<double> era_u(static_cast<size_t>(num_eras_), 0.0);
    if (mode_ == Mode::kEraCorr) {
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] != 0u) era_u[static_cast<size_t>(e)] = 1.0;
      }
    } else {
      const double mu_r = sum_r / static_cast<double>(num_valid_eras_);
      double var_r = 0.0;
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
        const double dr = era_r[static_cast<size_t>(e)] - mu_r;
        var_r += dr * dr;
      }
      var_r /= static_cast<double>(num_valid_eras_);
      const double sigma_r = std::hypot(std::sqrt(std::max<double>(0.0, var_r)), sharpe_eps_);
      const double inv_sigma_r2 = 1.0 / (sigma_r * sigma_r);

      double sum_u = 0.0;
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
        const double dr = era_r[static_cast<size_t>(e)] - mu_r;
        // Clipped population-Sharpe chain-rule weight (>= sharpe_min_weight_ >= 0 keeps Hessians positive).
        const double raw_u = 1.0 - (mu_r * inv_sigma_r2) * dr;
        const double clamped_u = std::max<double>(sharpe_min_weight_, raw_u);
        era_u[static_cast<size_t>(e)] = clamped_u;
        sum_u += clamped_u;
      }
      const double norm_u = (sum_u > 0.0) ? (static_cast<double>(num_valid_eras_) / sum_u) : 1.0;
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] != 0u) era_u[static_cast<size_t>(e)] *= norm_u;
      }
    }

    // Normalize both gradients and Hessians by a single positive global constant so total Hessian
    // mass equals total_valid_weight_ at every iteration while preserving relative per-era ratios.
    const double base_scale = total_valid_weight_ / static_cast<double>(num_valid_eras_);
    double raw_hess_mass = 0.0;
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      const double inv_sstd = era_inv_sstd[static_cast<size_t>(e)];
      const double r_curv = std::max<double>(era_r[static_cast<size_t>(e)], kCurvatureFloor);
      raw_hess_mass += era_u[static_cast<size_t>(e)] * base_scale * r_curv * inv_sstd * inv_sstd;
    }
    const double global_norm = (raw_hess_mass > 0.0) ? (total_valid_weight_ / raw_hess_mass) : 1.0;

    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      double* ep = out_params->data() + static_cast<size_t>(e) * 4;
      ep[0] = era_smean[static_cast<size_t>(e)];
      ep[1] = era_inv_sstd[static_cast<size_t>(e)];
      ep[2] = era_r[static_cast<size_t>(e)];
      ep[3] = era_u[static_cast<size_t>(e)] * (base_scale / era_wsum_[static_cast<size_t>(e)]) * global_norm;
    }
  }

  Mode mode_ = Mode::kEraCorr;
  double corr_eps_ = 1e-2;
  double sharpe_eps_ = 1e-2;
  double sharpe_min_weight_ = 0.1;

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  const data_size_t* eras_ = nullptr;
  int32_t num_eras_ = 0;
  int32_t num_valid_eras_ = 0;
  double total_valid_weight_ = 0.0;

  std::vector<data_size_t> era_offsets_;
  std::vector<data_size_t> era_rows_;
  std::vector<double> era_wsum_;
  std::vector<double> era_ymean_;
  std::vector<double> era_ystd_;
  std::vector<uint8_t> era_valid_;
  std::vector<data_size_t> era_ref_row_;
  std::vector<double> y_hat_;
  mutable std::vector<double> era_params_;
};

class EraCorrObjective : public EraObjective {
 public:
  explicit EraCorrObjective(const Config& config) : EraObjective(config, Mode::kEraCorr) {}
  explicit EraCorrObjective(const std::vector<std::string>& strs) : EraObjective(strs, Mode::kEraCorr) {}
};

class EraSharpeObjective : public EraObjective {
 public:
  explicit EraSharpeObjective(const Config& config) : EraObjective(config, Mode::kEraSharpe) {}
  explicit EraSharpeObjective(const std::vector<std::string>& strs) : EraObjective(strs, Mode::kEraSharpe) {}
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_ERA_OBJECTIVE_HPP_
