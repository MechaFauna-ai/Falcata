/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_OOB_EARLY_STOPPING_HPP_
#define FALCATA_SRC_BOOSTING_OOB_EARLY_STOPPING_HPP_

#include <Falcata/meta.h>
#include <Falcata/pointwise_loss.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

/*! \brief What the loss of the left-out rows is measured on. The pointers are all host or all device memory, and the
 *  same struct serves the measurement before and after a tree, so both use the same rows, weights and loss. */
struct OOBLossInputs {
  PointwiseLoss loss;
  /*! \brief column-major, [target * num_data + row], as score */
  const label_t* label = nullptr;
  /*! \brief Metadata::label_missing: these labels are left out of the loss and of its weight */
  const uint32_t* label_missing = nullptr;
  const label_t* weight = nullptr;
  const double* score = nullptr;
  data_size_t num_data = 0;
  /*! \brief the left-out rows */
  const data_size_t* rows = nullptr;
  data_size_t num_rows = 0;
  /*! \brief class-wise bagging: rescales the left-out rows to the class mix the trees are grown on */
  double positive_factor = 1.0;
  double negative_factor = 1.0;
  /*! \brief the targets that still train */
  std::vector<int> targets;

  bool HasRowWeight() const { return weight != nullptr || positive_factor != 1.0 || negative_factor != 1.0; }

  /*! \brief weight of a row in the mean improvement */
  FLC_HOSTDEV static double RowWeight(double sample_weight, double label, double positive_factor,
                                      double negative_factor) {
    return sample_weight * (label > 0.0 ? positive_factor : negative_factor);
  }
};

/*! \brief The weighted loss of the left-out rows of each target, and their total weight per target. Fixed chunks added in order:
 *  the sums do not depend on the number of threads. */
inline void MeasureOOBLoss(const OOBLossInputs& in, std::vector<double>* loss_sums,
                           std::vector<double>* weight_sums) {
  constexpr data_size_t kChunk = 4096;
  const int num_targets = static_cast<int>(in.targets.size());
  const int num_chunks = static_cast<int>((static_cast<int64_t>(in.num_rows) + kChunk - 1) / kChunk);
  std::vector<double> chunk_loss(static_cast<size_t>(num_targets) * num_chunks, 0.0);
  std::vector<double> chunk_weight(static_cast<size_t>(num_targets) * num_chunks, 0.0);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) collapse(2)
  for (int k = 0; k < num_targets; ++k) {
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
      const size_t offset = static_cast<size_t>(in.targets[k]) * in.num_data;
      const data_size_t end = static_cast<data_size_t>(
          std::min<int64_t>(in.num_rows, (static_cast<int64_t>(chunk) + 1) * kChunk));
      double loss = 0.0;
      double weight = 0.0;
      for (data_size_t i = chunk * kChunk; i < end; ++i) {
        const data_size_t row = in.rows[i];
        if (IsLabelMissing(in.label_missing, offset + row)) {
          continue;
        }
        const double label = in.label[offset + row];
        const double w = OOBLossInputs::RowWeight(in.weight == nullptr ? 1.0 : in.weight[row], label,
                                                  in.positive_factor, in.negative_factor);
        if (w == 0.0) {
          continue;
        }
        const double value = in.loss.Value(in.score[offset + row], label, w);
        loss += in.loss.WeightInLoss() ? value : w * value;
        weight += w;
      }
      chunk_loss[static_cast<size_t>(k) * num_chunks + chunk] = loss;
      chunk_weight[static_cast<size_t>(k) * num_chunks + chunk] = weight;
    }
  }
  loss_sums->assign(num_targets, 0.0);
  weight_sums->assign(num_targets, 0.0);
  for (int k = 0; k < num_targets; ++k) {
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
      (*loss_sums)[k] += chunk_loss[static_cast<size_t>(k) * num_chunks + chunk];
      (*weight_sums)[k] += chunk_weight[static_cast<size_t>(k) * num_chunks + chunk];
    }
  }
}

/*! \brief The rule of oob_early_stopping_window: a target is finished once the mean improvement of its last window
 *  trees is not positive. Iterations count the model's iterations (GBDT::GetCurrentIteration after the tree). */
class OOBEarlyStopping {
 public:
  void Reset(int window, int num_targets, uint64_t data_version = 0) {
    data_version_ = data_version;
    window_ = window;
    history_.assign(window > 0 ? num_targets : 0, std::vector<std::pair<int, double>>());
    stop_iteration_.assign(window > 0 ? num_targets : 0, 0);
  }

  int window() const { return window_; }

  bool enabled() const { return window_ > 0; }

  /*! \brief field_version of the training data the improvements were measured on */
  uint64_t data_version() const { return data_version_; }

  /*! \brief field_version of the training data the current bag was drawn from; Reset() keeps it */
  uint64_t bag_version() const { return bag_version_; }
  void set_bag_version(uint64_t version) { bag_version_ = version; }

  /*! \brief per target, the number of iterations it was trained for when it stopped; 0 while it trains */
  const std::vector<int>& stop_iterations() const { return stop_iteration_; }

  bool AllStopped() const {
    return !stop_iteration_.empty() &&
           std::all_of(stop_iteration_.begin(), stop_iteration_.end(), [](int iteration) { return iteration > 0; });
  }

  /*! \brief Adds the improvement of the target's tree of an iteration; true when that finishes the target. A tree that
   *  left no row out (measured = false) takes its place in the window with improvement 0, but finishes nothing */
  bool Add(int target, int iteration, double improvement, bool measured = true) {
    auto& history = history_[target];
    history.emplace_back(iteration, improvement);
    if (!measured || stop_iteration_[target] > 0 || history.size() < static_cast<size_t>(window_)) {
      return false;
    }
    // summed anew: a running sum would keep the rounding errors of the terms that left it
    double sum = 0.0;
    for (size_t i = history.size() - window_; i < history.size(); ++i) {
      sum += history[i].second;
    }
    if (sum > 0.0) {
      return false;
    }
    stop_iteration_[target] = iteration;
    return true;
  }

  /*! \brief Finishes a target that the objective does not train (one class only) */
  void Stop(int target, int iteration) { stop_iteration_[target] = iteration; }

  double WindowMean(int target) const {
    const auto& history = history_[target];
    const size_t n = std::min(history.size(), static_cast<size_t>(window_));
    double sum = 0.0;
    for (size_t i = history.size() - n; i < history.size(); ++i) {
      sum += history[i].second;
    }
    return n == 0 ? 0.0 : sum / static_cast<double>(n);
  }

  /*! \brief num_iterations iterations were put in front of the model */
  void Shift(int num_iterations) {
    for (auto& history : history_) {
      for (auto& entry : history) {
        entry.first += num_iterations;
      }
    }
    for (int& iteration : stop_iteration_) {
      iteration += iteration > 0 ? num_iterations : 0;
    }
  }

  /*! \brief Forgets the iterations after num_iterations (they were rolled back); returns the targets that train again */
  std::vector<int> Truncate(int num_iterations) {
    std::vector<int> resumed;
    for (size_t k = 0; k < history_.size(); ++k) {
      while (!history_[k].empty() && history_[k].back().first > num_iterations) {
        history_[k].pop_back();
      }
      if (stop_iteration_[k] > num_iterations) {
        stop_iteration_[k] = 0;
        resumed.push_back(static_cast<int>(k));
      }
    }
    return resumed;
  }

 private:
  int window_ = 0;
  uint64_t data_version_ = 0;
  uint64_t bag_version_ = 0;
  /*! \brief per target: (iteration, improvement) of every measured tree */
  std::vector<std::vector<std::pair<int, double>>> history_;
  std::vector<int> stop_iteration_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_OOB_EARLY_STOPPING_HPP_
