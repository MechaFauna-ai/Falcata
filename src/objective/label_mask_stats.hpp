/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_LABEL_MASK_STATS_HPP_
#define FALCATA_SRC_OBJECTIVE_LABEL_MASK_STATS_HPP_

#include <Falcata/meta.h>
#include <Falcata/network.h>
#include <Falcata/utils/exact_sum.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/threading.h>

#include <vector>

namespace Falcata {

/*! \brief Total weight (row count without weights) of the rows in which target ``target`` has a label, on this machine */
inline double LabelledWeight(const uint32_t* missing, const label_t* weights, int target,
                             data_size_t num_data, bool deterministic) {
  const size_t offset = static_cast<size_t>(target) * static_cast<size_t>(num_data);
  if (weights == nullptr) {
    return Threading::ParallelSum<data_size_t>(num_data, deterministic, [=](data_size_t i) {
      return IsLabelMissing(missing, offset + static_cast<size_t>(i)) ? 0.0 : 1.0;
    });
  }
  return ParallelExactDoubleSum<data_size_t>(num_data, [=](data_size_t i) {
    if (IsLabelMissing(missing, offset + static_cast<size_t>(i))) {
      return 0.0;
    }
    return static_cast<double>(weights[i]);
  });
}

/*! \brief Total weight over every labelled (row, target) pair: the denominator of the multi-target metrics */
inline double SumLabelledWeights(const uint32_t* missing, const label_t* weights, int num_target,
                                 data_size_t num_data) {
  double sum = 0.0;
  for (int k = 0; k < num_target; ++k) {
    sum += LabelledWeight(missing, weights, k, num_data, true);
  }
  return sum;
}

/*!
 * \brief Stop when labels are missing and several GPUs share the rows. For the objective over all rows, before they are
 *        split: a subset of a dataset keeps its mask even if no bit is set, so the bits are counted.
 */
inline void CheckMissingLabelsUseOneGPU(const uint32_t* missing, int num_target, data_size_t num_data, int num_gpu,
                                        const char* objective_name, const char* advice) {
  if (missing == nullptr || num_gpu <= 1) {
    return;
  }
  for (int k = 0; k < num_target; ++k) {
    if (LabelledWeight(missing, nullptr, k, num_data, false) < static_cast<double>(num_data)) {
      Log::Fatal("objective=%s with missing (NaN) labels is not supported with num_gpu > 1. %s", objective_name, advice);
    }
  }
}

/*! \brief True if any machine has missing labels: every machine must then train with non-constant Hessians */
inline bool AnyMachineHasMissingLabels(const uint32_t* missing) {
  double any = (missing != nullptr) ? 1.0 : 0.0;
  if (Network::num_machines() > 1) {
    any = Network::GlobalSyncUpBySum(any);
  }
  return any > 0.0;
}

/*!
 * \brief Which targets have at least one label on any machine. Warns about targets without labels and stops when no
 *        target has any. is_shard: these are one GPU's rows only, so a target may have its labels elsewhere; the
 *        objective over all rows has made the checks.
 */
inline std::vector<bool> FindLabelledTargets(const uint32_t* missing, data_size_t num_data, int num_target,
                                             const char* objective_name, bool is_shard) {
  if (is_shard) {
    return std::vector<bool>(static_cast<size_t>(num_target), true);
  }
  std::vector<bool> has_label(static_cast<size_t>(num_target), false);
  int num_labelled = 0;
  for (int k = 0; k < num_target; ++k) {
    double count = LabelledWeight(missing, nullptr, k, num_data, false);
    if (Network::num_machines() > 1) {
      count = Network::GlobalSyncUpBySum(count);
    }
    if (count > 0.0) {
      has_label[static_cast<size_t>(k)] = true;
      ++num_labelled;
    } else {
      Log::Warning("%s: target %d has no labels (all NaN); the model predicts its initial score.", objective_name, k);
    }
  }
  if (num_labelled == 0) {
    Log::Fatal("%s: every label is missing (NaN).", objective_name);
  }
  return has_label;
}

/*! \brief Which targets have a label of positive weight on any machine */
inline std::vector<bool> FindTargetsWithGradients(const uint32_t* missing, const label_t* weights,
                                                  data_size_t num_data, int num_target) {
  std::vector<bool> has_gradients;
  for (int k = 0; k < num_target; ++k) {
    double weight = LabelledWeight(missing, weights, k, num_data, false);
    if (Network::num_machines() > 1) {
      weight = Network::GlobalSyncUpBySum(weight);
    }
    has_gradients.push_back(weight > 0.0);
  }
  return has_gradients;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_LABEL_MASK_STATS_HPP_
