/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_SIGNED_MAGNITUDE_HPP_
#define FALCATA_SRC_BOOSTING_SIGNED_MAGNITUDE_HPP_

#include <Falcata/dataset.h>
#include <Falcata/meta.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gbdt.h"

namespace Falcata {

/*!
 * \brief One prediction of a two-model signed candidate: ``min(max(0, size), cap) * (2 * q - 1)``.
 *
 * ``direction_raw`` is the raw margin of the cross-entropy model, so ``2 * q - 1`` is ``tanh(direction_raw / 2)``.
 *
 * \param size_raw      Prediction of the L2 model fitted to the magnitudes
 * \param direction_raw Raw margin of the cross-entropy model fitted to the directions
 * \param cap           Upper bound on the magnitude; 0 means no bound
 */
inline double CombineSignedMagnitude(double size_raw, double direction_raw, double cap) {
  double m = size_raw;
  if (m < 0.0) m = 0.0;
  if (cap > 0.0 && m > cap) m = cap;
  return m * std::tanh(0.5 * direction_raw);
}

/*! \brief Mean of the ``num_pairs`` combined predictions of one row (each pair is combined before averaging). */
inline double MeanSignedMagnitude(const double* size_raw, const double* direction_raw, int num_pairs, double cap) {
  double sum = 0.0;
  for (int k = 0; k < num_pairs; ++k) {
    sum += CombineSignedMagnitude(size_raw[k], direction_raw[k], cap);
  }
  return sum / static_cast<double>(num_pairs);
}

/*! \brief Add (or, without ``has_acc``, write) ``weight`` times the mean combined prediction of each row to ``out``. */
inline void AddSignedMagnitudeTerm(const double* size_raw, const double* direction_raw, int64_t num_rows,
                                   int num_pairs, double weight, double cap, bool has_acc, double* out) {
  for (int64_t r = 0; r < num_rows; ++r) {
    const int64_t off = r * num_pairs;
    const double v = weight * MeanSignedMagnitude(size_raw + off, direction_raw + off, num_pairs, cap);
    out[r] = has_acc ? (out[r] + v) : v;
  }
}

/*! \brief Training targets of the two heads. */
struct SignedMagnitudeTargets {
  /*! \brief L2 target ``S``: ``min(A + B, cap)``, or ``min(|y|, cap)`` */
  std::vector<label_t> size;
  /*! \brief Fractional cross-entropy target ``(1 + D / S) / 2`` with ``D = A - B`` clamped to ``[-S, S]``; 0.5 at S = 0 */
  std::vector<label_t> direction;
  /*! \brief Cross-entropy weight ``w * S`` */
  std::vector<label_t> direction_weight;
};

/*!
 * \brief Build the targets of the two heads from a signed target, or from separate positive and negative magnitudes.
 *
 * \param y        Signed target; read when ``positive`` and ``negative`` are null
 * \param positive Non-negative upward magnitudes ``A``, or null
 * \param negative Non-negative downward magnitudes ``B``, or null (both or neither)
 * \param weights  Row weights, or null for 1
 * \param num_data Number of rows
 * \param cap      Upper bound on the magnitude; 0 means no bound
 */
SignedMagnitudeTargets BuildSignedMagnitudeTargets(const label_t* y, const double* positive, const double* negative,
                                                   const label_t* weights, int64_t num_data, double cap);

/*! \brief Settings of one two-model signed candidate. */
struct SignedMagnitudeConfig {
  std::string base_parameters;
  std::string param_override;
  int spec_index = 0;
  int num_iterations = 100;
  int early_stopping_rounds = 0;
  std::vector<uint8_t> allowed_features;
  double magnitude_cap = 0.0;
  int nfold = 5;
  int n_repeats = 1;
  bool is_cuda = false;
  int seed = 42;
  int base_seed_offset = 0;
  double time_limit_sec = 0.0;
};

/*! \brief The two fitted heads and the out-of-fold prediction of the combined candidate. */
struct SignedMagnitudeResult {
  /*! \brief One output per (repeat, fold) pair, in the same order for both heads; null when no repeat completed */
  std::unique_ptr<GBDT> size_model;
  std::unique_ptr<GBDT> direction_model;
  std::vector<int> size_best_iterations;
  std::vector<int> direction_best_iterations;
  std::vector<double> oof_predictions;
  int completed_reps = 0;
  bool time_limit_reached = false;
  double train_s = 0.0;
  int64_t trees_trained = 0;
  int64_t effective_trees = 0;
  double peak_vram_mb = 0.0;  ///< Largest device memory use of either head, 0 if not measured
};

/*!
 * \brief Train both heads inside every fold of every repeat and combine them before out-of-fold scoring.
 *
 * The labels and weights of the Datasets are replaced while a head trains and always put back. Rows with a zero
 * direction weight do not enter the direction head at all, so they do not count towards ``min_data_in_leaf``.
 */
SignedMagnitudeResult TrainSignedMagnitude(Dataset* train_data, const std::vector<Dataset*>& nested_fold_datasets,
                                           const std::vector<uint8_t>& repeat_use_nested, const double* positive,
                                           const double* negative, const uint8_t* repeated_fold_ids, int64_t num_data,
                                           const SignedMagnitudeConfig& cfg);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_SIGNED_MAGNITUDE_HPP_
