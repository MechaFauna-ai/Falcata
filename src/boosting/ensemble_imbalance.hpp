/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_

#include <Falcata/meta.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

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
};

/*! \brief Class counts of every CV fold plus the total, over rows kept by ``base_row_mult``.
 *
 * A member's training rows are "all rows with base_row_mult != 0, minus its held-out fold", so its
 * counts are ``total - by_fold[fold_id]`` (see ``TrainingCounts``). One O(N) pass serves every member.
 */
class FoldClassCounts {
 public:
  FoldClassCounts(const label_t* labels, data_size_t num_data, const uint8_t* base_row_mult,
                  const uint8_t* fold_ids)
      : by_fold_(fold_ids != nullptr ? 256 : 0) {
    for (data_size_t i = 0; i < num_data; ++i) {
      if (base_row_mult != nullptr && base_row_mult[i] == 0u) {
        continue;
      }
      const bool pos = labels[i] > 0;
      (pos ? total_.n_pos : total_.n_neg) += 1.0;
      if (fold_ids != nullptr) {
        (pos ? by_fold_[fold_ids[i]].n_pos : by_fold_[fold_ids[i]].n_neg) += 1.0;
      }
    }
  }

  /*! \brief Counts over a member's training rows (``fold_id < 0``: no held-out fold). */
  BinaryClassCounts TrainingCounts(int fold_id) const {
    if (fold_id < 0 || by_fold_.empty()) {
      return total_;
    }
    BinaryClassCounts c = total_;
    c.n_pos -= by_fold_[static_cast<size_t>(fold_id)].n_pos;
    c.n_neg -= by_fold_[static_cast<size_t>(fold_id)].n_neg;
    return c;
  }

 private:
  BinaryClassCounts total_;
  std::vector<BinaryClassCounts> by_fold_;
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
 * \brief Profile binary labels (``label > 0`` is positive), optionally weighted.
 * \param threshold Imbalance-aware families apply when ``minority_rate < threshold`` (in (0, 0.5]).
 */
ImbalanceProfile ComputeImbalanceProfile(const float* labels, const float* weights, int64_t num_data,
                                         double threshold);

/*!
 * \brief JSON catalog of the imbalance-aware ensemble families for ``preset`` ("fast" | "standard" | "automl").
 *
 * A JSON array of objects ``{"name", "params": {...}, "row_policy", "row_param", "row_stochastic", "tomek",
 * "num_boost_round", "early_stopping_rounds"}``. ``row_policy`` uses the ``RowMultPolicy`` codes and
 * ``row_param <= 0`` means "auto"; ``num_boost_round`` / ``early_stopping_rounds`` of ``-1`` inherit the
 * ensemble defaults. Fails (``Log::Fatal``) on an unknown preset.
 */
std::string ImbalancedEnsembleFamiliesJSON(const std::string& preset);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_IMBALANCE_HPP_
