/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_OVERRIDE_POLICY_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_OVERRIDE_POLICY_HPP_

#include <Falcata/c_api.h>
#include <Falcata/config.h>

#include <string>
#include <unordered_map>
#include <unordered_set>

namespace Falcata {

/*!
 * \brief Classify an ensemble member parameter override key (resolving all canonical Falcata aliases).
 *
 * Returns one of:
 *   - C_API_ENSEMBLE_OVERRIDE_FREE      (0)
 *   - C_API_ENSEMBLE_OVERRIDE_WORK      (1)
 *   - C_API_ENSEMBLE_OVERRIDE_SHAPE     (2)
 *   - C_API_ENSEMBLE_OVERRIDE_IMMUTABLE (3)
 */
inline int ClassifyEnsembleOverrideKey(const std::string& raw_key) {
  static const std::unordered_set<std::string> kImmutable = {
      "objective",
      "use_quantized_grad",
      "quant_mode",
      "num_grad_quant_bins",
      "stochastic_rounding",
      "quant_train_renew_leaf",
      "deterministic",
      "cuda_precision",
      "max_bin",
      "device_type",
      "data_random_seed",
      "linear_tree",
      "bagging_by_query",
      "num_gpu",
      "data_sample_strategy",
      "reg_sqrt",
      "pos_bagging_fraction",
      "neg_bagging_fraction",
      "forcedsplits_filename",
  };
  static const std::unordered_set<std::string> kShape = {
      "max_depth",
      "num_leaves",
      "num_iterations",
  };
  static const std::unordered_set<std::string> kWork = {
      "bagging_fraction",
      "feature_fraction",
  };

  const auto alias_it = Config::alias_table().find(raw_key);
  const std::string& canon_key = (alias_it != Config::alias_table().end()) ? alias_it->second : raw_key;

  if (kImmutable.count(canon_key) > 0 || kImmutable.count(raw_key) > 0) {
    return C_API_ENSEMBLE_OVERRIDE_IMMUTABLE;
  }
  if (kShape.count(canon_key) > 0 || kShape.count(raw_key) > 0) {
    return C_API_ENSEMBLE_OVERRIDE_SHAPE;
  }
  if (kWork.count(canon_key) > 0 || kWork.count(raw_key) > 0) {
    return C_API_ENSEMBLE_OVERRIDE_WORK;
  }
  return C_API_ENSEMBLE_OVERRIDE_FREE;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_OVERRIDE_POLICY_HPP_
