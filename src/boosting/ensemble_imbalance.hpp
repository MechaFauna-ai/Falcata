/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

class Dataset;

/*! \brief Mild data-adaptive minority:majority target, ``min(0.5, max(0.05, 5 * minority_rate))``.
 *
 * Shared by ``BalancedRUS(ratio="auto")`` and ``BalancedROS(ratio="auto")`` so severely skewed data keeps
 * ample majority coverage (RUS) and small minority multiplicities (ROS).
 */
inline double AutoBalanceRatio(double minority_rate) {
  if (!(minority_rate > 0.0)) {
    return 1.0;
  }
  return std::min(0.5, std::max(0.05, 5.0 * minority_rate));
}

/*! \brief Shared binary class-weight helper matching BinaryLogloss (used by both CPU and CUDA ensemble trainers). */
inline void ComputeBinaryLabelWeights(bool is_unbalance, double scale_pos_weight, double focal_alpha,
                                      data_size_t cnt_pos, data_size_t cnt_neg,
                                      double* out_lw_pos, double* out_lw_neg) {
  double lw_pos = 1.0;
  double lw_neg = 1.0;
  if (is_unbalance && cnt_pos > 0 && cnt_neg > 0) {
    if (cnt_pos > cnt_neg) {
      lw_neg = static_cast<double>(cnt_pos) / static_cast<double>(cnt_neg);
    } else {
      lw_pos = static_cast<double>(cnt_neg) / static_cast<double>(cnt_pos);
    }
  }
  lw_pos *= scale_pos_weight;
  if (focal_alpha >= 0.0) {
    lw_pos = focal_alpha;
    lw_neg = 1.0 - focal_alpha;
  }
  *out_lw_pos = lw_pos;
  *out_lw_neg = lw_neg;
}

/*! \brief Refuse the options of an ensemble member that need hard classes, or that cross_entropy ignores.
 *
 * Shared by the CPU and CUDA ensemble trainers for objective=cross_entropy (soft labels in [0, 1]).
 */
inline void CheckSoftLabelMemberConfig(const Config& config, const char* api_name, int member) {
  const char* option = nullptr;
  if (config.is_unbalance) {
    option = "is_unbalance";
  } else if (std::fabs(config.scale_pos_weight - 1.0) > 1e-6) {
    option = "scale_pos_weight";
  } else if (config.focal_gamma > 0.0) {
    option = "focal_gamma";
  } else if (config.focal_alpha >= 0.0) {
    option = "focal_alpha";
  } else if (config.asl_gamma_neg > 0.0) {
    option = "asl_gamma_neg";
  } else if (config.binary_pos_margin > 0.0) {
    option = "binary_pos_margin";
  } else if (config.rf_breiman_leaves) {
    option = "rf_breiman_leaves";
  } else if (config.sigmoid != 1.0) {
    option = "sigmoid";
  } else if (config.pos_bagging_fraction != 1.0 || config.neg_bagging_fraction != 1.0) {
    option = "pos_bagging_fraction / neg_bagging_fraction";
  }
  if (option != nullptr) {
    Log::Fatal("%s: member %d sets %s, which objective=cross_entropy (soft labels) does not support",
               api_name, member, option);
  }
}

/*! \brief Refuse labels that are not probabilities, and negative weights, on every row: held-out folds are scored on theirs. */
template <typename MEMBER_SPEC>
void CheckSoftLabels(const Metadata& metadata, data_size_t num_data, const uint8_t* fold_ids,
                     const std::vector<MEMBER_SPEC>& members, const char* api_name) {
  if (metadata.has_non_finite_weight()) {
    Log::Fatal("%s: objective=cross_entropy needs finite weights, but the Dataset had a NaN or infinite one", api_name);
  }
  if (metadata.has_non_finite_label()) {
    Log::Fatal("%s: objective=cross_entropy needs labels in [0, 1], but the Dataset had a NaN or infinite label",
               api_name);
  }
  if (metadata.label_size() != static_cast<size_t>(num_data)) {
    Log::Fatal("%s: objective=cross_entropy needs one label per row, got %zu labels for %d rows", api_name,
               metadata.label_size(), static_cast<int>(num_data));
  }
  const label_t* label = metadata.label();
  const label_t* weight = metadata.weights();
  for (data_size_t i = 0; i < num_data; ++i) {
    if (weight != nullptr && !(weight[i] >= 0.0f)) {
      Log::Fatal("%s: objective=cross_entropy needs non-negative weights, got %g at row %d", api_name,
                 static_cast<double>(weight[i]), static_cast<int>(i));
    }
    if (!(label[i] >= 0.0f && label[i] <= 1.0f)) {
      Log::Fatal("%s: objective=cross_entropy needs labels in [0, 1], got %g at row %d", api_name,
                 static_cast<double>(label[i]), static_cast<int>(i));
    }
  }
  if (weight != nullptr && fold_ids != nullptr) {
    // the loss of a held-out fold without weight is undefined; as 0 it would stop its member after one round
    std::array<double, 256> fold_weight{};
    for (data_size_t i = 0; i < num_data; ++i) {
      fold_weight[fold_ids[i]] += static_cast<double>(weight[i]);
    }
    std::array<bool, 256> has_rows{};
    for (data_size_t i = 0; i < num_data; ++i) {
      has_rows[fold_ids[i]] = true;
    }
    for (const auto& member : members) {
      if (member.fold_id >= 0 && member.fold_id < 256 && has_rows[member.fold_id] &&
          !(fold_weight[member.fold_id] > 0.0)) {
        Log::Fatal("%s: the held-out rows of fold %d have a zero sum of weights", api_name, member.fold_id);
      }
    }
  }
}

/*! \brief Exact analytical Bayes log-odds shift to map a model trained at ``eff_prior`` back to ``true_prior``.
 *
 * Returns 0 when the priors match (bit-identical to uncalibrated validation for standard CV members).
 */
inline double ComputePriorOddsOffset(double true_prior, double eff_prior, double sigmoid) {
  if (!(sigmoid > 0.0) || !std::isfinite(true_prior) || !std::isfinite(eff_prior)) {
    return 0.0;
  }
  if (std::fabs(true_prior - eff_prior) <= 1e-15) {
    return 0.0;
  }
  const double pt = std::min(1.0 - 1e-12, std::max(1e-12, true_prior));
  const double pe = std::min(1.0 - 1e-12, std::max(1e-12, eff_prior));
  return (std::log(pt / (1.0 - pt)) - std::log(pe / (1.0 - pe))) / sigmoid;
}

/*! \brief Compact per-row tuple for cache-linear exact weighted Average Precision (PR-AUC). */
struct BinaryAPRow {
  double score;
  double weight;
  uint8_t is_pos;
};

/*! \brief Exact tie-aware weighted Average Precision (PR-AUC) over held-out validation rows.
 *
 * Shared by both CPU and CUDA ensemble trainers so validation metrics and early-stopping decisions
 * are bit-identical and match ``ComputeNegPRAUC`` / ``sklearn.metrics.average_precision_score``.
 * Returns NaN if any score is non-finite, and 0.0 when the validation fold has zero positive weight.
 */
inline double ComputeBinaryAveragePrecision(const double* valid_scores,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const std::vector<data_size_t>& valid_rows,
                                            std::vector<BinaryAPRow>* scratch) {
  const size_t n = valid_rows.size();
  if (n == 0) {
    return 0.0;
  }
  std::vector<BinaryAPRow> local_buf;
  std::vector<BinaryAPRow>& buf = (scratch != nullptr) ? *scratch : local_buf;
  buf.resize(n);
  double total_pos = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double s = valid_scores[i];
    if (!std::isfinite(s)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const data_size_t row = valid_rows[i];
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("ComputeBinaryAveragePrecision: weights[%d] must be finite and >= 0, got %g",
                 static_cast<int>(row), w);
    }
    const uint8_t is_pos = (labels[row] > 0.0f) ? 1u : 0u;
    if (is_pos != 0u) {
      total_pos += w;
    }
    buf[i] = {s, w, is_pos};
  }
  if (total_pos <= 0.0) {
    return 0.0;
  }
  std::sort(buf.begin(), buf.end(), [](const BinaryAPRow& a, const BinaryAPRow& b) {
    return a.score > b.score;
  });
  double tp = 0.0;
  double fp = 0.0;
  double ap_num = 0.0;
  bool perfect = true;
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    const double cur_s = buf[i].score;
    double group_pos = 0.0;
    double group_neg = 0.0;
    while (j < n && buf[j].score == cur_s) {
      if (buf[j].is_pos != 0u) {
        group_pos += buf[j].weight;
      } else {
        group_neg += buf[j].weight;
      }
      ++j;
    }
    tp += group_pos;
    fp += group_neg;
    if (group_pos > 0.0 && (tp + fp) > 0.0) {
      if (fp > 0.0) {
        perfect = false;
      }
      ap_num += group_pos * (tp / (tp + fp));
    }
    i = j;
  }
  if (perfect) {
    return 1.0;
  }
  return std::min(1.0, std::max(0.0, ap_num / total_pos));
}

/*! \brief Exact tie-aware weighted ROC-AUC over held-out validation rows.
 *
 * Shared by CPU and CUDA ensemble trainers so validation metrics and early-stopping decisions
 * agree bit-for-bit. Returns NaN if any score is non-finite, and 1.0 when either class has zero weight.
 */
inline double ComputeBinaryAUC(const double* valid_scores,
                               const label_t* labels,
                               const label_t* weights,
                               const std::vector<data_size_t>& valid_rows,
                               std::vector<BinaryAPRow>* scratch) {
  const size_t n = valid_rows.size();
  if (n == 0) {
    return 1.0;
  }
  std::vector<BinaryAPRow> local_buf;
  std::vector<BinaryAPRow>& buf = (scratch != nullptr) ? *scratch : local_buf;
  buf.resize(n);
  double total_pos = 0.0;
  double total_neg = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double s = valid_scores[i];
    if (!std::isfinite(s)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const data_size_t row = valid_rows[i];
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("ComputeBinaryAUC: weights[%d] must be finite and >= 0, got %g",
                 static_cast<int>(row), w);
    }
    const uint8_t is_pos = (labels[row] > 0.0f) ? 1u : 0u;
    if (is_pos != 0u) {
      total_pos += w;
    } else {
      total_neg += w;
    }
    buf[i] = {s, w, is_pos};
  }
  if (total_pos <= 0.0 || total_neg <= 0.0) {
    return 1.0;
  }
  std::sort(buf.begin(), buf.end(), [](const BinaryAPRow& a, const BinaryAPRow& b) {
    return a.score > b.score;
  });
  double prev_pos = 0.0;
  double auc_num = 0.0;
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    const double cur_s = buf[i].score;
    double group_pos = 0.0;
    double group_neg = 0.0;
    while (j < n && buf[j].score == cur_s) {
      if (buf[j].is_pos != 0u) {
        group_pos += buf[j].weight;
      } else {
        group_neg += buf[j].weight;
      }
      ++j;
    }
    auc_num += group_neg * (prev_pos + 0.5 * group_pos);
    prev_pos += group_pos;
    i = j;
  }
  return auc_num / (total_pos * total_neg);
}

/*! \brief Unweighted binary class counts over a member's training rows. */
struct BinaryClassCounts {
  double n_pos = 0.0;
  double n_neg = 0.0;
  double minority() const { return std::min(n_pos, n_neg); }
  double majority() const { return std::max(n_pos, n_neg); }
  bool pos_is_minority() const { return n_pos <= n_neg; }
  double minority_rate() const {
    const double t = n_pos + n_neg;
    return t > 0.0 ? minority() / t : 0.0;
  }
  double pos_rate() const {
    const double t = n_pos + n_neg;
    return t > 0.0 ? n_pos / t : 0.0;
  }
};

/*! \brief OpenMP-parallel per-fold class counts (both unmasked and base_row_mult-masked) in one O(N) pass.
 *
 * Supports mixed ensembles where some members apply ``base_row_mult`` (e.g. Tomek cleaning with optional
 * CV-clean ``base_exempt_fold``) and others do not. Also tracks weighted positive/negative sums over
 * unresampled training rows so calibrated validation early-stopping offsets never touch held-out labels.
 */
class FoldClassCounts {
 public:
  FoldClassCounts(const label_t* labels, data_size_t num_data, const uint8_t* base_row_mult,
                  const uint8_t* fold_ids, const uint8_t* base_exempt_fold = nullptr,
                  const label_t* weights = nullptr)
      : has_base_(base_row_mult != nullptr),
        has_folds_(fold_ids != nullptr),
        has_exempt_(base_row_mult != nullptr && fold_ids != nullptr && base_exempt_fold != nullptr),
        by_fold_unmasked_(has_folds_ ? 256 : 0),
        by_fold_masked_(has_folds_ && has_base_ ? 256 : 0),
        exempt_by_fold_(has_exempt_ ? 256 : 0),
        w_by_fold_unmasked_(has_folds_ ? 256 : 0) {
    struct RawCounts {
      int64_t pos = 0;
      int64_t neg = 0;
    };
    struct WeightedCounts {
      double pos = 0.0;
      double neg = 0.0;
    };
    const int nthreads = (num_data >= 16384) ? std::max(1, OMP_NUM_THREADS()) : 1;
    std::vector<RawCounts> t_tot_u(static_cast<size_t>(nthreads));
    std::vector<RawCounts> t_tot_m(static_cast<size_t>(nthreads));
    std::vector<WeightedCounts> t_wtot_u(static_cast<size_t>(nthreads));
    std::vector<std::array<RawCounts, 256>> t_fu(has_folds_ ? static_cast<size_t>(nthreads) : 0);
    std::vector<std::array<RawCounts, 256>> t_fm(has_folds_ && has_base_ ? static_cast<size_t>(nthreads) : 0);
    std::vector<std::array<RawCounts, 256>> t_ex(has_exempt_ ? static_cast<size_t>(nthreads) : 0);
    std::vector<std::array<WeightedCounts, 256>> t_wfu(has_folds_ ? static_cast<size_t>(nthreads) : 0);

    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
      RawCounts lu{};
      RawCounts lm{};
      WeightedCounts lwu{};
      RawCounts* fu = has_folds_ ? t_fu[static_cast<size_t>(tid)].data() : nullptr;
      RawCounts* fm = (has_folds_ && has_base_) ? t_fm[static_cast<size_t>(tid)].data() : nullptr;
      RawCounts* ex = has_exempt_ ? t_ex[static_cast<size_t>(tid)].data() : nullptr;
      WeightedCounts* wfu = has_folds_ ? t_wfu[static_cast<size_t>(tid)].data() : nullptr;

      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < num_data; ++i) {
        const bool pos = (labels[i] > 0.5f);
        const double w = (weights != nullptr) ? static_cast<double>(weights[i]) : 1.0;
        if (pos) {
          ++lu.pos;
          lwu.pos += w;
        } else {
          ++lu.neg;
          lwu.neg += w;
        }
        const uint8_t fid = has_folds_ ? fold_ids[i] : 0u;
        if (has_folds_) {
          if (pos) {
            ++fu[fid].pos;
            wfu[fid].pos += w;
          } else {
            ++fu[fid].neg;
            wfu[fid].neg += w;
          }
        }
        if (has_base_) {
          if (base_row_mult[i] != 0u) {
            if (pos) {
              ++lm.pos;
            } else {
              ++lm.neg;
            }
            if (has_folds_) {
              if (pos) {
                ++fm[fid].pos;
              } else {
                ++fm[fid].neg;
              }
            }
          } else if (has_exempt_) {
            const uint8_t ef = base_exempt_fold[i];
            if (ef < 255u && ef != fid) {
              if (pos) {
                ++ex[ef].pos;
              } else {
                ++ex[ef].neg;
              }
            }
          }
        }
      }
      t_tot_u[static_cast<size_t>(tid)] = lu;
      t_tot_m[static_cast<size_t>(tid)] = lm;
      t_wtot_u[static_cast<size_t>(tid)] = lwu;
    }

    int64_t tot_u_pos = 0, tot_u_neg = 0;
    int64_t tot_m_pos = 0, tot_m_neg = 0;
    for (int t = 0; t < nthreads; ++t) {
      tot_u_pos += t_tot_u[static_cast<size_t>(t)].pos;
      tot_u_neg += t_tot_u[static_cast<size_t>(t)].neg;
      tot_m_pos += t_tot_m[static_cast<size_t>(t)].pos;
      tot_m_neg += t_tot_m[static_cast<size_t>(t)].neg;
      w_total_unmasked_.n_pos += t_wtot_u[static_cast<size_t>(t)].pos;
      w_total_unmasked_.n_neg += t_wtot_u[static_cast<size_t>(t)].neg;
      if (has_folds_) {
        for (size_t f = 0; f < 256; ++f) {
          by_fold_unmasked_[f].n_pos += static_cast<double>(t_fu[static_cast<size_t>(t)][f].pos);
          by_fold_unmasked_[f].n_neg += static_cast<double>(t_fu[static_cast<size_t>(t)][f].neg);
          w_by_fold_unmasked_[f].n_pos += t_wfu[static_cast<size_t>(t)][f].pos;
          w_by_fold_unmasked_[f].n_neg += t_wfu[static_cast<size_t>(t)][f].neg;
          if (has_base_) {
            by_fold_masked_[f].n_pos += static_cast<double>(t_fm[static_cast<size_t>(t)][f].pos);
            by_fold_masked_[f].n_neg += static_cast<double>(t_fm[static_cast<size_t>(t)][f].neg);
          }
          if (has_exempt_) {
            exempt_by_fold_[f].n_pos += static_cast<double>(t_ex[static_cast<size_t>(t)][f].pos);
            exempt_by_fold_[f].n_neg += static_cast<double>(t_ex[static_cast<size_t>(t)][f].neg);
          }
        }
      }
    }
    total_unmasked_.n_pos = static_cast<double>(tot_u_pos);
    total_unmasked_.n_neg = static_cast<double>(tot_u_neg);
    total_masked_.n_pos = static_cast<double>(tot_m_pos);
    total_masked_.n_neg = static_cast<double>(tot_m_neg);
  }

  /*! \brief Unweighted class counts over a member's training rows (``fold_id < 0``: no held-out fold). */
  BinaryClassCounts TrainingCounts(int fold_id, bool apply_base = true) const {
    const bool use_base = has_base_ && apply_base;
    if (fold_id < 0 || !has_folds_) {
      return use_base ? total_masked_ : total_unmasked_;
    }
    const size_t f = static_cast<size_t>(fold_id);
    if (!use_base) {
      BinaryClassCounts c = total_unmasked_;
      c.n_pos -= by_fold_unmasked_[f].n_pos;
      c.n_neg -= by_fold_unmasked_[f].n_neg;
      return c;
    }
    BinaryClassCounts c = total_masked_;
    c.n_pos -= by_fold_masked_[f].n_pos;
    c.n_neg -= by_fold_masked_[f].n_neg;
    if (has_exempt_) {
      c.n_pos += exempt_by_fold_[f].n_pos;
      c.n_neg += exempt_by_fold_[f].n_neg;
    }
    return c;
  }

  /*! \brief Weighted positive rate of unresampled training rows outside ``fold_id`` (zero held-out leakage). */
  double UnresampledTrainingPrior(int fold_id) const {
    BinaryClassCounts c = w_total_unmasked_;
    if (fold_id >= 0 && has_folds_) {
      const size_t f = static_cast<size_t>(fold_id);
      c.n_pos -= w_by_fold_unmasked_[f].n_pos;
      c.n_neg -= w_by_fold_unmasked_[f].n_neg;
    }
    return c.pos_rate();
  }

 private:
  bool has_base_ = false;
  bool has_folds_ = false;
  bool has_exempt_ = false;
  BinaryClassCounts total_unmasked_;
  BinaryClassCounts total_masked_;
  BinaryClassCounts w_total_unmasked_;
  std::vector<BinaryClassCounts> by_fold_unmasked_;
  std::vector<BinaryClassCounts> by_fold_masked_;
  std::vector<BinaryClassCounts> exempt_by_fold_;
  std::vector<BinaryClassCounts> w_by_fold_unmasked_;
};

/*! \brief Resolve a BalancedRUS/ROS target ratio: ``row_param > 0`` is explicit, ``<= 0`` means "auto". */
inline double ResolveBalanceRatio(double row_param, const BinaryClassCounts& counts) {
  return row_param > 0.0 ? row_param : AutoBalanceRatio(counts.minority_rate());
}

/*! \brief Imbalance summary of binary labels, used to decide whether imbalance-aware families apply. */
struct ImbalanceProfile {
  double minority_rate = 0.0;  // (weighted) share of the rarer class, in [0, 0.5]
  int minority_label = 1;      // 1 when positives are the rarer class, else 0
  double auto_ratio = 1.0;     // AutoBalanceRatio(minority_rate)
  bool apply = false;          // minority_rate < threshold
};

/*!
 * \brief Profile binary labels (``label > 0.5`` is positive), optionally weighted.
 * \param threshold Imbalance-aware families apply when ``minority_rate < threshold`` (in (0, 0.5]).
 */
ImbalanceProfile ComputeImbalanceProfile(const float* labels, const float* weights, int64_t num_data,
                                         double threshold);

/*!
 * \brief JSON catalog of the imbalance-aware ensemble families for ``preset`` ("fast" | "standard" | "automl" | "max" | "tabarena").
 */
std::string ImbalancedEnsembleFamiliesJSON(const std::string& preset);

/*!
 * \brief Select up to ``top_k`` diverse candidate families from Stage-1 screening OOF losses.
 *
 * Guarantees the overall top ``max(1, top_k / 2)`` families by OOF loss survive, then promotes up to
 * ``min_per_archetype`` best-performing members from every present structural archetype (ordered by
 * archetype champion loss), then fills remaining slots up to ``top_k`` by lowest OOF loss.
 * Selected indices are written in ascending order.
 */
void SelectDiverseTopKFamilies(int n_families,
                               const double* oof_losses,
                               const int32_t* archetype_ids,
                               int top_k,
                               int min_per_archetype,
                               int32_t* out_selected_indices,
                               int* out_num_selected);

/*!
 * \brief Unified JSON catalog of all diverse ensemble families (standard + optional oblique + optional imbalanced).
 *
 * Single C++ source of truth for ``default_diverse_specs`` and ``imbalanced_diverse_specs`` across all bindings.
 */
std::string DiverseEnsembleFamiliesJSON(const std::string& task,
                                        const std::string& preset,
                                        bool has_categoricals,
                                        bool include_oblique,
                                        bool include_imbalanced,
                                        double na_rate = 0.0);

/*!
 * \brief JSON catalog of optional piecewise-linear leaf GBDT (``linear_tree=true``) families.
 */
std::string LinearEnsembleFamiliesJSON(const std::string& task,
                                       const std::string& preset,
                                       int n_orig_num,
                                       int64_t n_rows,
                                       double na_rate,
                                       bool force);

/*!
 * \brief Returns true when ``selector`` targets top-tail PR-AUC (or is empty/unspecified),
 *        enabling top-tail Asymmetric Loss (ASL) families in the imbalanced binary catalog.
 */
bool SelectorPrefersASL(const std::string& selector);

/*!
 * \brief Unified JSON catalog with native small-N adaptive leaf/regularization scaling when
 *        ``n_rows > 0`` and training fold size ``round(n_rows * (nfold - 1) / nfold) < 5000``,
 *        plus selector-aware gating of top-tail ASL families.
 */
std::string DiverseEnsembleFamiliesAdaptiveJSON(const std::string& task,
                                                const std::string& preset,
                                                bool has_categoricals,
                                                bool include_oblique,
                                                bool include_imbalanced,
                                                int64_t n_rows,
                                                int nfold,
                                                int64_t min_class_count,
                                                int default_num_boost_round,
                                                int default_early_stopping_rounds,
                                                double na_rate = 0.0,
                                                bool enable_regression_convergence = true,
                                                const std::string& selector = "",
                                                const std::string& device_type = "");

/*!
 * \brief Compute the adaptive histogram bin count (``max_bin``) for a diverse ensemble table.
 */
int ComputeEnsembleAutoMaxBin(int64_t n_rows, int n_features, bool is_cuda = false);

/*!
 * \brief Device-aware adaptive histogram bin count (``max_bin``) for a diverse ensemble table.
 *
 * Keeps ``max_bin = 255`` on ``"metal"`` so numerical features stay on 8-bit Metal GPU histogram kernels.
 */
int ComputeEnsembleAutoMaxBinForDevice(int64_t n_rows, int n_features, const std::string& device_type);

/*!
 * \brief Resolve the effective training device for a single member/family spec given an already-resolved
 *        ensemble device type (e.g., routing Metal-unsupported ``linear_tree`` or ``sparse_oblique`` specs to ``"cpu"``).
 */
std::string ResolveSpecDeviceType(const std::string& effective_device, const std::string& spec_params);

/*!
 * \brief Resolve ``nfold="auto"`` for a diverse ensemble given preset, row count, and rarest class count.
 */
int ComputeEnsembleAutoNFold(const std::string& preset, int64_t n_rows, int64_t min_class_count);

/*!
 * \brief Resolve ``n_repeats="auto"`` for small-N repeated CV bagging given preset, row count, and fold count.
 */
int ComputeEnsembleAutoNRepeats(const std::string& preset, int64_t n_rows, int nfold);

/*!
 * \brief Compute a native binary keep mask (1=keep, 0=prune) over Dataset features, dropping trivial/constant
 *        columns and columns with missing rate ``>= max_missing_rate`` while guaranteeing at least
 *        ``min(min_keep_features, limit)`` kept features.
 */
void ComputeSparseFeatureMask(const Dataset* ds,
                              double max_missing_rate,
                              int min_keep_features,
                              int feature_limit,
                              uint8_t* out_mask,
                              int* out_num_pruned,
                              double* out_pruned_ratio);

/*!
 * \brief Extended native sparse + 1-feature 2-fold OOF histogram gain feature mask.
 *
 * Drops trivial/constant features, features with missing rate ``>= max_missing_rate``,
 * and (when ``labels != nullptr`` and ``gain_missing_threshold < max_missing_rate``)
 * sparse features with missing rate in ``[gain_missing_threshold, max_missing_rate)``
 * whose 2-fold out-of-sample 1-feature histogram variance/logloss gain is ``<= min_oof_gain``.
 */
void ComputeSparseFeatureMaskEx(const Dataset* ds,
                                double max_missing_rate,
                                double gain_missing_threshold,
                                double min_oof_gain,
                                const float* labels,
                                int num_classes,
                                int min_keep_features,
                                int feature_limit,
                                uint8_t* out_mask,
                                int* out_num_pruned,
                                double* out_pruned_ratio);

/*!
 * \brief Native C++ JSON catalog of family-masked sparse-pruned GBDT families.
 */
std::string SparsePrunedFamiliesJSON(const std::string& task,
                                     const std::string& preset,
                                     bool include_imbalanced,
                                     int64_t n_rows,
                                     int nfold,
                                     int64_t min_class_count,
                                     int default_num_boost_round,
                                     int default_early_stopping_rounds,
                                     const std::string& device_type = "");

/*!
 * \brief Native C++ JSON catalog of interaction-masked (raw+CTR+groupby) GBDT families.
 */
std::string NoInteractionFamiliesJSON(const std::string& task,
                                      const std::string& preset,
                                      int64_t n_rows,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      const std::string& device_type = "");

/*!
 * \brief Native C++ JSON catalog of in-tree GPU/CPU supervised MHLD sparse oblique GBDT families.
 */
std::string SparseObliqueFamiliesJSON(const std::string& task,
                                      const std::string& preset,
                                      bool has_categoricals,
                                      int n_orig_num,
                                      int64_t n_rows,
                                      int num_class,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      bool force);

/*!
 * \brief Native C++ JSON catalog of TabM-mini neural tabular zoo configs.
 */
std::string NeuralEnsembleConfigsJSON(const std::string& task,
                                      const std::string& preset,
                                      int64_t n_rows,
                                      int n_num,
                                      int n_cat,
                                      bool is_cuda,
                                      int default_k_members,
                                      int default_hidden_dim,
                                      int default_max_epochs);

/*! \brief Skewness & positivity profile of a continuous regression target. */
struct RegressionTargetProfile {
  double y_min = 0.0;
  double y_max = 0.0;
  double skewness = 0.0;
  double huber_alpha = 1.0;
  bool recommend_log1p = false;
  bool recommend_huber = false;
};

/*!
 * \brief Profile regression labels for heavy skew, scale, and non-negativity.
 */
RegressionTargetProfile ComputeRegressionTargetProfile(const float* y, int64_t n_rows);

/*!
 * \brief Native C++ JSON catalog of skewed-target regression families (Huber and/or ``log1p`` GBDT).
 */
std::string SkewedRegressionFamiliesJSON(const std::string& preset,
                                         bool recommend_huber,
                                         bool recommend_log1p,
                                         bool include_oblique,
                                         double huber_alpha,
                                         int default_num_boost_round,
                                         int default_early_stopping_rounds);

/*!
 * \brief CV-clean Duan's smearing inversion for ``log1p``-target regression predictions.
 */
void ComputeDuanSmearingCV(const double* y_log,
                           const double* z_log_oof,
                           const uint8_t* fold_ids,
                           int64_t n_rows,
                           int nfold,
                           double* out_global_smearing,
                           double* out_oof_inverted,
                           double* out_z_min_clamp,
                           double* out_z_max_clamp);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_
