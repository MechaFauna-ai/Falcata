/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_MONOTONE_CONSTRAINTS_HPP_
#define FALCATA_SRC_TREELEARNER_MONOTONE_CONSTRAINTS_HPP_

#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "split_info.hpp"

namespace Falcata {

class LeafConstraintsBase;

struct BasicConstraint {
  double min = -std::numeric_limits<double>::max();
  double max = std::numeric_limits<double>::max();

  BasicConstraint(double min, double max) : min(min), max(max) {}

  BasicConstraint() = default;
};

struct FeatureConstraint {
  virtual void InitCumulativeConstraints(bool /*REVERSE*/, int /*missing_dir*/ = 0) const {}
  virtual void SetMissingDirection(int /*missing_dir*/) const {}
  virtual void Update(int) const {}
  virtual BasicConstraint LeftToBasicConstraint() const = 0;
  virtual BasicConstraint RightToBasicConstraint() const = 0;
  virtual BasicConstraint GetMissingConstraint() const { return LeftToBasicConstraint(); }
  virtual bool ConstraintDifferentDependingOnThreshold() const = 0;
  virtual ~FeatureConstraint() {}
};

struct ConstraintEntry {
  virtual ~ConstraintEntry() {}
  virtual void Reset() = 0;
  virtual void UpdateMin(double new_min) = 0;
  virtual void UpdateMax(double new_max) = 0;
  virtual bool UpdateMinAndReturnBoolIfChanged(double new_min) = 0;
  virtual bool UpdateMaxAndReturnBoolIfChanged(double new_max) = 0;
  virtual ConstraintEntry *clone() const = 0;

  virtual void RecomputeConstraintsIfNeeded(LeafConstraintsBase *, int, int,
                                            uint32_t,
                                            MissingType = MissingType::None) {}

  virtual FeatureConstraint *GetFeatureConstraint(int feature_index) = 0;
};

// used by both BasicLeafConstraints and IntermediateLeafConstraints
struct BasicConstraintEntry : ConstraintEntry,
                              FeatureConstraint,
                              BasicConstraint {
  bool ConstraintDifferentDependingOnThreshold() const final { return false; }

  BasicConstraintEntry *clone() const final {
    return new BasicConstraintEntry(*this);
  };

  void Reset() final {
    min = -std::numeric_limits<double>::max();
    max = std::numeric_limits<double>::max();
  }

  void UpdateMin(double new_min) final { min = std::max(new_min, min); }

  void UpdateMax(double new_max) final { max = std::min(new_max, max); }

  bool UpdateMinAndReturnBoolIfChanged(double new_min) final {
    if (new_min > min) {
      min = new_min;
      return true;
    }
    return false;
  }

  bool UpdateMaxAndReturnBoolIfChanged(double new_max) final {
    if (new_max < max) {
      max = new_max;
      return true;
    }
    return false;
  }

  BasicConstraint LeftToBasicConstraint() const final { return *this; }

  BasicConstraint RightToBasicConstraint() const final { return *this; }

  FeatureConstraint *GetFeatureConstraint(int) final { return this; }
};

struct FeatureMinOrMaxConstraints {
  std::vector<double> constraints;
  // the constraint number i is valid on the slice
  // [thresholds[i]:threshold[i+1])
  // if threshold[i+1] does not exist, then it is valid for thresholds following
  // threshold[i]
  std::vector<uint32_t> thresholds;
  // Extremum from constraining leaves that can receive this feature's special
  // missing value (NaN for MissingType::NaN, or Zero/NaN for MissingType::Zero).
  double missing_constraint = 0.0;

  FeatureMinOrMaxConstraints() {
    constraints.reserve(32);
    thresholds.reserve(32);
  }

  size_t Size() const { return thresholds.size(); }

  explicit FeatureMinOrMaxConstraints(double extremum)
      : missing_constraint(extremum) {
    constraints.reserve(32);
    thresholds.reserve(32);

    constraints.push_back(extremum);
    thresholds.push_back(0);
  }

  void Reset(double extremum) {
    constraints.resize(1);
    constraints[0] = extremum;
    thresholds.resize(1);
    thresholds[0] = 0;
    missing_constraint = extremum;
  }

  void UpdateMin(double min) {
    for (size_t j = 0; j < constraints.size(); ++j) {
      if (min > constraints[j]) {
        constraints[j] = min;
      }
    }
    if (min > missing_constraint) {
      missing_constraint = min;
    }
  }

  void UpdateMax(double max) {
    for (size_t j = 0; j < constraints.size(); ++j) {
      if (max < constraints[j]) {
        constraints[j] = max;
      }
    }
    if (max < missing_constraint) {
      missing_constraint = max;
    }
  }

  void UpdateMissing(double extremum, bool use_max_operator) {
    if (use_max_operator) {
      if (extremum > missing_constraint) {
        missing_constraint = extremum;
      }
    } else {
      if (extremum < missing_constraint) {
        missing_constraint = extremum;
      }
    }
  }
};

struct CumulativeFeatureConstraint {
  std::vector<uint32_t> thresholds_min_constraints;
  std::vector<uint32_t> thresholds_max_constraints;
  std::vector<double> cumulative_min_constraints_left_to_right;
  std::vector<double> cumulative_min_constraints_right_to_left;
  std::vector<double> cumulative_max_constraints_left_to_right;
  std::vector<double> cumulative_max_constraints_right_to_left;
  size_t index_min_constraints_left_to_right;
  size_t index_min_constraints_right_to_left;
  size_t index_max_constraints_left_to_right;
  size_t index_max_constraints_right_to_left;
  double missing_min_constraint = -std::numeric_limits<double>::max();
  double missing_max_constraint = std::numeric_limits<double>::max();
  // 0: no special missing routing, -1: missing goes left, +1: missing goes right
  int missing_dir_ = 0;
  bool is_reverse_ = true;

  static void CumulativeExtremum(
      const double &(*extremum_function)(const double &, const double &),
      bool is_direction_from_left_to_right,
      std::vector<double>* cumulative_extremum) {
    if (cumulative_extremum->size() == 1) {
      return;
    }

#ifdef DEBUG
    CHECK_NE(cumulative_extremum->size(), 0);
#endif

    size_t n_exts = cumulative_extremum->size();
    int step = is_direction_from_left_to_right ? 1 : -1;
    size_t start = is_direction_from_left_to_right ? 0 : n_exts - 1;
    size_t end = is_direction_from_left_to_right ? n_exts - 1 : 0;

    for (auto i = start; i != end; i = i + step) {
      (*cumulative_extremum)[i + step] = extremum_function(
          (*cumulative_extremum)[i + step], (*cumulative_extremum)[i]);
    }
  }

  CumulativeFeatureConstraint() = default;

  CumulativeFeatureConstraint(FeatureMinOrMaxConstraints min_constraints,
                              FeatureMinOrMaxConstraints max_constraints,
                              bool REVERSE,
                              int missing_dir = 0) {
    thresholds_min_constraints = min_constraints.thresholds;
    thresholds_max_constraints = max_constraints.thresholds;
    cumulative_min_constraints_left_to_right = min_constraints.constraints;
    cumulative_min_constraints_right_to_left = min_constraints.constraints;
    cumulative_max_constraints_left_to_right = max_constraints.constraints;
    cumulative_max_constraints_right_to_left = max_constraints.constraints;
    missing_min_constraint = min_constraints.missing_constraint;
    missing_max_constraint = max_constraints.missing_constraint;
    missing_dir_ = missing_dir;

    const double &(*min)(const double &, const double &) = std::min<double>;
    const double &(*max)(const double &, const double &) = std::max<double>;
    CumulativeExtremum(max, true, &cumulative_min_constraints_left_to_right);
    CumulativeExtremum(max, false, &cumulative_min_constraints_right_to_left);
    CumulativeExtremum(min, true, &cumulative_max_constraints_left_to_right);
    CumulativeExtremum(min, false, &cumulative_max_constraints_right_to_left);

    is_reverse_ = REVERSE;
    if (REVERSE) {
      index_min_constraints_left_to_right =
          thresholds_min_constraints.size() - 1;
      index_min_constraints_right_to_left =
          thresholds_min_constraints.size() - 1;
      index_max_constraints_left_to_right =
          thresholds_max_constraints.size() - 1;
      index_max_constraints_right_to_left =
          thresholds_max_constraints.size() - 1;
    } else {
      index_min_constraints_left_to_right = 0;
      index_min_constraints_right_to_left = 0;
      index_max_constraints_left_to_right = 0;
      index_max_constraints_right_to_left = 0;
    }
  }

  void SetMissingDirection(int missing_dir) {
    missing_dir_ = missing_dir;
  }

  // Called from either the REVERSE (right-to-left) or forward (left-to-right) threshold sweep
  // with threshold >= 1 (left is [0, threshold - 1], right is [threshold, num_bin - 1]).
  void Update(int threshold) {
    if (is_reverse_) {
      while (
          index_min_constraints_left_to_right > 0 &&
          static_cast<int>(
              thresholds_min_constraints[index_min_constraints_left_to_right]) >
          threshold - 1) {
        index_min_constraints_left_to_right -= 1;
      }
      while (
          index_min_constraints_right_to_left > 0 &&
          static_cast<int>(
              thresholds_min_constraints[index_min_constraints_right_to_left]) >
          threshold) {
        index_min_constraints_right_to_left -= 1;
      }
      while (
          index_max_constraints_left_to_right > 0 &&
          static_cast<int>(
              thresholds_max_constraints[index_max_constraints_left_to_right]) >
          threshold - 1) {
        index_max_constraints_left_to_right -= 1;
      }
      while (
          index_max_constraints_right_to_left > 0 &&
          static_cast<int>(
              thresholds_max_constraints[index_max_constraints_right_to_left]) >
          threshold) {
        index_max_constraints_right_to_left -= 1;
      }
    } else {
      while (
          index_min_constraints_left_to_right + 1 <
              thresholds_min_constraints.size() &&
          static_cast<int>(
              thresholds_min_constraints[index_min_constraints_left_to_right + 1]) <=
          threshold - 1) {
        index_min_constraints_left_to_right += 1;
      }
      while (
          index_min_constraints_right_to_left + 1 <
              thresholds_min_constraints.size() &&
          static_cast<int>(
              thresholds_min_constraints[index_min_constraints_right_to_left + 1]) <=
          threshold) {
        index_min_constraints_right_to_left += 1;
      }
      while (
          index_max_constraints_left_to_right + 1 <
              thresholds_max_constraints.size() &&
          static_cast<int>(
              thresholds_max_constraints[index_max_constraints_left_to_right + 1]) <=
          threshold - 1) {
        index_max_constraints_left_to_right += 1;
      }
      while (
          index_max_constraints_right_to_left + 1 <
              thresholds_max_constraints.size() &&
          static_cast<int>(
              thresholds_max_constraints[index_max_constraints_right_to_left + 1]) <=
          threshold) {
        index_max_constraints_right_to_left += 1;
      }
    }
  }

  double GetRightMin() const {
    const double base = cumulative_min_constraints_right_to_left
        [index_min_constraints_right_to_left];
    return (missing_dir_ > 0) ? std::max(base, missing_min_constraint) : base;
  }
  double GetRightMax() const {
    const double base = cumulative_max_constraints_right_to_left
        [index_max_constraints_right_to_left];
    return (missing_dir_ > 0) ? std::min(base, missing_max_constraint) : base;
  }
  double GetLeftMin() const {
    const double base = cumulative_min_constraints_left_to_right
        [index_min_constraints_left_to_right];
    return (missing_dir_ < 0) ? std::max(base, missing_min_constraint) : base;
  }
  double GetLeftMax() const {
    const double base = cumulative_max_constraints_left_to_right
        [index_max_constraints_left_to_right];
    return (missing_dir_ < 0) ? std::min(base, missing_max_constraint) : base;
  }
};

struct AdvancedFeatureConstraints : FeatureConstraint {
  FeatureMinOrMaxConstraints min_constraints;
  FeatureMinOrMaxConstraints max_constraints;
  mutable CumulativeFeatureConstraint cumulative_feature_constraint;
  bool min_constraints_to_be_recomputed = false;
  bool max_constraints_to_be_recomputed = false;

  void InitCumulativeConstraints(bool REVERSE, int missing_dir = 0) const final {
    cumulative_feature_constraint =
        CumulativeFeatureConstraint(min_constraints, max_constraints, REVERSE, missing_dir);
  }

  void SetMissingDirection(int missing_dir) const final {
    cumulative_feature_constraint.SetMissingDirection(missing_dir);
  }

  void Update(int threshold) const final {
    cumulative_feature_constraint.Update(threshold);
  }

  FeatureMinOrMaxConstraints &GetMinConstraints() { return min_constraints; }

  FeatureMinOrMaxConstraints &GetMaxConstraints() { return max_constraints; }

  bool ConstraintDifferentDependingOnThreshold() const final {
    return min_constraints.Size() > 1 || max_constraints.Size() > 1;
  }

  BasicConstraint RightToBasicConstraint() const final {
    return BasicConstraint(cumulative_feature_constraint.GetRightMin(),
                           cumulative_feature_constraint.GetRightMax());
  }

  BasicConstraint LeftToBasicConstraint() const final {
    return BasicConstraint(cumulative_feature_constraint.GetLeftMin(),
                           cumulative_feature_constraint.GetLeftMax());
  }

  BasicConstraint GetMissingConstraint() const final {
    return BasicConstraint(min_constraints.missing_constraint,
                           max_constraints.missing_constraint);
  }

  void Reset() {
    min_constraints.Reset(-std::numeric_limits<double>::max());
    max_constraints.Reset(std::numeric_limits<double>::max());
  }

  void UpdateMax(double new_max, bool trigger_a_recompute) {
    if (trigger_a_recompute) {
      max_constraints_to_be_recomputed = true;
    }
    max_constraints.UpdateMax(new_max);
  }

  bool FeatureMaxConstraintsToBeUpdated() const {
    return max_constraints_to_be_recomputed;
  }

  bool FeatureMinConstraintsToBeUpdated() const {
    return min_constraints_to_be_recomputed;
  }

  void ResetUpdates() {
    min_constraints_to_be_recomputed = false;
    max_constraints_to_be_recomputed = false;
  }

  void UpdateMin(double new_min, bool trigger_a_recompute) {
    if (trigger_a_recompute) {
      min_constraints_to_be_recomputed = true;
    }
    min_constraints.UpdateMin(new_min);
  }
};

class LeafConstraintsBase {
 public:
  virtual ~LeafConstraintsBase() {}
  virtual const ConstraintEntry* Get(int leaf_idx) = 0;
  virtual FeatureConstraint* GetFeatureConstraint(int leaf_idx, int feature_index) = 0;
  virtual void Reset() = 0;
  virtual void BeforeSplit(int leaf, int new_leaf,
                           int8_t monotone_type) = 0;
  virtual std::vector<int> Update(
      bool is_numerical_split,
      int leaf, int new_leaf, int8_t monotone_type, double right_output,
      double left_output, int split_feature, const SplitInfo& split_info,
      const std::vector<SplitInfo>& best_split_per_leaf) = 0;

  virtual void RecomputeFeatureConstraints(
      int /*feature_for_constraint*/, int /*leaf_idx*/,
      FeatureMinOrMaxConstraints* /*feature_constraint*/,
      bool /*min_constraints_to_be_updated*/,
      uint32_t /*last_threshold*/,
      MissingType /*feature_missing_type*/) {}

  virtual void RecomputeConstraintsIfNeeded(
      LeafConstraintsBase *constraints_,
      int feature_for_constraint, int leaf_idx, uint32_t it_end,
      MissingType feature_missing_type = MissingType::None) = 0;

  virtual bool IsInMonotoneSubtree(int /*leaf_idx*/) const { return false; }

  inline static LeafConstraintsBase* Create(const Config* config, int num_leaves, int num_features);

  double ComputeMonotoneSplitGainPenalty(int leaf_index, double penalization) {
    int depth = tree_->leaf_depth(leaf_index);
    if (penalization >= depth + 1.) {
      return kEpsilon;
    }
    if (penalization <= 1.) {
      return 1. - penalization / pow(2., depth) + kEpsilon;
    }
    return 1. - pow(2, penalization - 1. - depth) + kEpsilon;
  }

  void ShareTreePointer(const Tree* tree) {
    tree_ = tree;
  }

  void SetFeatureMeta(const Dataset* train_data) {
    if (train_data == nullptr) {
      feature_max_non_missing_bin_.clear();
      feature_has_empty_non_missing_.clear();
      return;
    }
    const int n_feat = train_data->num_features();
    feature_max_non_missing_bin_.assign(static_cast<size_t>(n_feat),
                                        std::numeric_limits<uint32_t>::max());
    feature_has_empty_non_missing_.assign(static_cast<size_t>(n_feat), false);
    for (int f = 0; f < n_feat; ++f) {
      const auto* mapper = train_data->FeatureBinMapper(f);
      if (mapper != nullptr && mapper->bin_type() == BinType::NumericalBin) {
        const uint32_t nb = static_cast<uint32_t>(train_data->FeatureNumBin(f));
        if (mapper->missing_type() == MissingType::NaN) {
          if (nb >= 2) {
            feature_max_non_missing_bin_[static_cast<size_t>(f)] = nb - 2;
          } else {
            feature_has_empty_non_missing_[static_cast<size_t>(f)] = true;
          }
        } else if (nb >= 1) {
          feature_max_non_missing_bin_[static_cast<size_t>(f)] = nb - 1;
        } else {
          feature_has_empty_non_missing_[static_cast<size_t>(f)] = true;
        }
      }
    }
  }

 protected:
  const Tree* tree_;
  std::vector<uint32_t> feature_max_non_missing_bin_;
  std::vector<bool> feature_has_empty_non_missing_;
};

// used by AdvancedLeafConstraints
struct AdvancedConstraintEntry : ConstraintEntry {
  std::vector<AdvancedFeatureConstraints> constraints;

  AdvancedConstraintEntry *clone() const final {
    return new AdvancedConstraintEntry(*this);
  };

  void RecomputeConstraintsIfNeeded(LeafConstraintsBase *constraints_,
                                    int feature_for_constraint, int leaf_idx,
                                    uint32_t it_end,
                                    MissingType feature_missing_type = MissingType::None) final {
    auto& fc = constraints[feature_for_constraint];
    const bool update_min = fc.FeatureMinConstraintsToBeUpdated();
    const bool update_max = fc.FeatureMaxConstraintsToBeUpdated();
    if (update_min) {
      FeatureMinOrMaxConstraints& min_c = fc.GetMinConstraints();
      min_c.Reset(-std::numeric_limits<double>::max());
      constraints_->RecomputeFeatureConstraints(
          feature_for_constraint, leaf_idx, &min_c, /*min_constraints_to_be_updated=*/true,
          it_end, feature_missing_type);
    }
    if (update_max) {
      FeatureMinOrMaxConstraints& max_c = fc.GetMaxConstraints();
      max_c.Reset(std::numeric_limits<double>::max());
      constraints_->RecomputeFeatureConstraints(
          feature_for_constraint, leaf_idx, &max_c, /*min_constraints_to_be_updated=*/false,
          it_end, feature_missing_type);
    }
    if (update_min || update_max) {
      fc.ResetUpdates();
    }
  }

  // for each feature, an array of constraints needs to be stored
  explicit AdvancedConstraintEntry(int num_features) {
    constraints.resize(num_features);
  }

  void Reset() final {
    for (size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].Reset();
    }
  }

  void UpdateMin(double new_min) final {
    for (size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].UpdateMin(new_min, false);
    }
  }

  void UpdateMax(double new_max) final {
    for (size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].UpdateMax(new_max, false);
    }
  }

  bool UpdateMinAndReturnBoolIfChanged(double new_min) final {
    for (size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].UpdateMin(new_min, true);
    }
    // even if nothing changed, this could have been unconstrained so it needs
    // to be recomputed from the beginning
    return true;
  }

  bool UpdateMaxAndReturnBoolIfChanged(double new_max) final {
    for (size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].UpdateMax(new_max, true);
    }
    // even if nothing changed, this could have been unconstrained so it needs
    // to be recomputed from the beginning
    return true;
  }

  FeatureConstraint *GetFeatureConstraint(int feature_index) final {
    return &constraints[feature_index];
  }
};

class BasicLeafConstraints : public LeafConstraintsBase {
 public:
  explicit BasicLeafConstraints(int num_leaves) : num_leaves_(num_leaves) {
    for (int i = 0; i < num_leaves; ++i) {
      entries_.emplace_back(new BasicConstraintEntry());
    }
  }

  void Reset() override {
    for (auto& entry : entries_) {
      entry->Reset();
    }
  }

  void RecomputeConstraintsIfNeeded(
      LeafConstraintsBase* constraints_,
      int feature_for_constraint, int leaf_idx, uint32_t it_end,
      MissingType feature_missing_type = MissingType::None) override {
    entries_[~leaf_idx]->RecomputeConstraintsIfNeeded(
        constraints_, feature_for_constraint, leaf_idx, it_end, feature_missing_type);
  }

  void BeforeSplit(int, int, int8_t) override {}

  std::vector<int> Update(bool is_numerical_split, int leaf, int new_leaf,
                          int8_t monotone_type, double right_output,
                          double left_output, int, const SplitInfo& ,
                          const std::vector<SplitInfo>&) override {
    entries_[new_leaf].reset(entries_[leaf]->clone());
    if (is_numerical_split) {
      double mid = (left_output + right_output) / 2.0f;
      if (monotone_type < 0) {
        entries_[leaf]->UpdateMin(mid);
        entries_[new_leaf]->UpdateMax(mid);
      } else if (monotone_type > 0) {
        entries_[leaf]->UpdateMax(mid);
        entries_[new_leaf]->UpdateMin(mid);
      }
    }
    return std::vector<int>();
  }

  const ConstraintEntry* Get(int leaf_idx) override { return entries_[leaf_idx].get(); }

  FeatureConstraint* GetFeatureConstraint(int leaf_idx, int feature_index) final {
    return entries_[leaf_idx]->GetFeatureConstraint(feature_index);
  }

 protected:
  int num_leaves_;
  std::vector<std::unique_ptr<ConstraintEntry>> entries_;
};

class IntermediateLeafConstraints : public BasicLeafConstraints {
 public:
  explicit IntermediateLeafConstraints(const Config* config, int num_leaves)
      : BasicLeafConstraints(num_leaves), config_(config) {
    leaf_is_in_monotone_subtree_.resize(num_leaves_, false);
    node_parent_.resize(num_leaves_ - 1, -1);
    leaves_to_update_.reserve(num_leaves_);
  }

  bool IsInMonotoneSubtree(int leaf_idx) const override {
    return leaf_idx >= 0 && static_cast<size_t>(leaf_idx) < leaf_is_in_monotone_subtree_.size() &&
           leaf_is_in_monotone_subtree_[leaf_idx];
  }

  void Reset() override {
    BasicLeafConstraints::Reset();
    std::fill_n(leaf_is_in_monotone_subtree_.begin(), num_leaves_, false);
    std::fill_n(node_parent_.begin(), num_leaves_ - 1, -1);
    leaves_to_update_.clear();
  }

  void BeforeSplit(int leaf, int new_leaf,
                   int8_t monotone_type) override {
    if (monotone_type != 0 || leaf_is_in_monotone_subtree_[leaf]) {
      leaf_is_in_monotone_subtree_[leaf] = true;
      leaf_is_in_monotone_subtree_[new_leaf] = true;
    }
#ifdef DEBUG
    CHECK_GE(new_leaf - 1, 0);
    CHECK_LT(static_cast<size_t>(new_leaf - 1), node_parent_.size());
#endif
    node_parent_[new_leaf - 1] = tree_->leaf_parent(leaf);
  }

  void UpdateConstraintsWithOutputs(bool is_numerical_split, int leaf,
                                    int new_leaf, int8_t monotone_type,
                                    double right_output, double left_output) {
    entries_[new_leaf].reset(entries_[leaf]->clone());
    if (is_numerical_split) {
      if (monotone_type < 0) {
        entries_[leaf]->UpdateMin(right_output);
        entries_[new_leaf]->UpdateMax(left_output);
      } else if (monotone_type > 0) {
        entries_[leaf]->UpdateMax(right_output);
        entries_[new_leaf]->UpdateMin(left_output);
      }
    }
  }

  struct PathFeatureDomain {
    int inner_feature = -1;
    uint32_t min_bin = 0;
    uint32_t max_bin = std::numeric_limits<uint32_t>::max();
    bool has_missing_type = false;
    bool can_be_missing = false;
  };

  struct SeenUpSides {
    int inner_feature = -1;
    bool seen_left_side = false;
    bool seen_right_side = false;
  };

  PathFeatureDomain FullDomainForFeature(int inner_feature,
                                         bool has_missing_type) const {
    PathFeatureDomain d;
    d.inner_feature = inner_feature;
    d.has_missing_type = has_missing_type;
    d.can_be_missing = has_missing_type;
    if (inner_feature >= 0 &&
        static_cast<size_t>(inner_feature) < feature_max_non_missing_bin_.size()) {
      if (feature_has_empty_non_missing_[static_cast<size_t>(inner_feature)]) {
        d.min_bin = 1;
        d.max_bin = 0;
      } else {
        d.min_bin = 0;
        d.max_bin = feature_max_non_missing_bin_[static_cast<size_t>(inner_feature)];
      }
    } else {
      d.min_bin = 0;
      d.max_bin = std::numeric_limits<uint32_t>::max();
    }
    return d;
  }

  static PathFeatureDomain IntersectBranch(const PathFeatureDomain& d,
                                           uint32_t threshold,
                                           bool is_right_child,
                                           bool has_missing_type,
                                           bool default_left) {
    PathFeatureDomain out = d;
    if (is_right_child) {
      if (threshold == std::numeric_limits<uint32_t>::max()) {
        out.min_bin = std::numeric_limits<uint32_t>::max();
        out.max_bin = 0;
      } else {
        out.min_bin = std::max(out.min_bin, threshold + 1);
      }
    } else {
      out.max_bin = std::min(out.max_bin, threshold);
    }
    if (has_missing_type) {
      if (!out.has_missing_type) {
        out.has_missing_type = true;
        out.can_be_missing = true;
      }
      const bool branch_accepts_missing = is_right_child ? !default_left : default_left;
      out.can_be_missing = out.can_be_missing && branch_accepts_missing;
    }
    return out;
  }

  static bool DomainsOverlap(const PathFeatureDomain& a, const PathFeatureDomain& b) {
    const bool non_missing_overlap =
        (a.min_bin <= a.max_bin) && (b.min_bin <= b.max_bin) &&
        (std::max(a.min_bin, b.min_bin) <= std::min(a.max_bin, b.max_bin));
    if (non_missing_overlap) {
      return true;
    }
    return a.has_missing_type && b.has_missing_type && a.can_be_missing && b.can_be_missing;
  }

  static const PathFeatureDomain* FindDomain(const std::vector<PathFeatureDomain>& domains,
                                             int inner_feature) {
    for (const auto& d : domains) {
      if (d.inner_feature == inner_feature) {
        return &d;
      }
    }
    return nullptr;
  }

  static void RecordSeenSide(std::vector<SeenUpSides>* seen,
                             int inner_feature,
                             bool is_right_child) {
    for (auto& s : *seen) {
      if (s.inner_feature == inner_feature) {
        if (is_right_child) {
          s.seen_right_side = true;
        } else {
          s.seen_left_side = true;
        }
        return;
      }
    }
    SeenUpSides entry;
    entry.inner_feature = inner_feature;
    entry.seen_left_side = !is_right_child;
    entry.seen_right_side = is_right_child;
    seen->push_back(entry);
  }

  // Compute the exact root-to-node domain for every numerical feature split on the path
  // from the root to node_idx (node_idx < 0 denotes leaf ~node_idx, >= 0 internal node).
  // Because any split above an LCA v restricts both children of v identically (A & B_u) & (A & B_w) = (A & B_u) & B_w,
  // intersecting against global_domains automatically enforces all interval and missing-routing
  // restrictions above v as well as between v and node_idx.
  void ComputeGlobalDomains(int node_idx, std::vector<PathFeatureDomain>* out) const {
    out->clear();
    int cur = node_idx;
    int parent_idx = (cur < 0) ? tree_->leaf_parent(~cur) : node_parent_[cur];
    while (parent_idx != -1) {
      if (tree_->IsNumericalSplit(parent_idx)) {
        const int inner_f = tree_->split_feature_inner(parent_idx);
        const bool is_right = (tree_->right_child(parent_idx) == cur);
        const uint32_t thr = tree_->threshold_in_bin(parent_idx);
        const int8_t dt = tree_->decision_type(parent_idx);
        const bool node_has_miss = (Tree::GetMissingType(dt) != MissingType::None);
        const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
        bool found = false;
        for (auto& d : *out) {
          if (d.inner_feature == inner_f) {
            d = IntersectBranch(d, thr, is_right, node_has_miss, def_left);
            found = true;
            break;
          }
        }
        if (!found) {
          PathFeatureDomain fresh = FullDomainForFeature(inner_f, node_has_miss);
          out->push_back(IntersectBranch(fresh, thr, is_right, node_has_miss, def_left));
        }
      }
      cur = parent_idx;
      parent_idx = node_parent_[cur];
    }
  }

  // Check whether descending into the opposite child of an ancestor split on inner_feature
  // can be skipped via transitivity. When missing values follow default_left, an intervening
  // split on the same feature can have an empty non-missing interval (e.g. a NaN-only split),
  // breaking transitivity, so we never skip when missing_type != MissingType::None.
  static bool OppositeChildShouldBeUpdated(
      bool is_split_numerical,
      bool has_missing_type,
      const std::vector<SeenUpSides>& seen_below,
      int inner_feature,
      bool is_in_right_child) {
    if (!is_split_numerical) {
      return false;
    }
    if (has_missing_type) {
      return true;
    }
    for (const auto& s : seen_below) {
      if (s.inner_feature == inner_feature) {
        if (is_in_right_child ? s.seen_right_side : s.seen_left_side) {
          return false;
        }
        break;
      }
    }
    return true;
  }

  std::vector<int> Update(bool is_numerical_split, int leaf,
                          int new_leaf, int8_t monotone_type,
                          double right_output, double left_output,
                          int split_feature, const SplitInfo& split_info,
                          const std::vector<SplitInfo>& best_split_per_leaf) final {
    leaves_to_update_.clear();
    if (leaf_is_in_monotone_subtree_[leaf]) {
      UpdateConstraintsWithOutputs(is_numerical_split, leaf, new_leaf,
                                   monotone_type, right_output, left_output);

      const int split_node = tree_->leaf_parent(new_leaf);
      const int depth = tree_->leaf_depth(new_leaf) - 1;

      std::vector<PathFeatureDomain> global_domains;
      global_domains.reserve(static_cast<size_t>(std::max(0, depth)));
      ComputeGlobalDomains(split_node, &global_domains);

      PathFeatureDomain split_left_dom;
      PathFeatureDomain split_right_dom;
      bool split_has_miss = false;
      if (is_numerical_split) {
        const int8_t dt = tree_->decision_type(split_node);
        split_has_miss = (Tree::GetMissingType(dt) != MissingType::None);
        const bool split_def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
        const uint32_t split_thr = tree_->threshold_in_bin(split_node);
        const PathFeatureDomain* existing = FindDomain(global_domains, split_feature);
        const PathFeatureDomain base_dom =
            (existing != nullptr) ? *existing : FullDomainForFeature(split_feature, split_has_miss);
        split_left_dom = IntersectBranch(base_dom, split_thr, false, split_has_miss, split_def_left);
        split_right_dom = IntersectBranch(base_dom, split_thr, true, split_has_miss, split_def_left);
      }

      std::vector<SeenUpSides> seen_below;
      seen_below.reserve(static_cast<size_t>(std::max(0, depth)));

      GoUpToFindLeavesToUpdate(split_node,
                               global_domains,
                               &seen_below,
                               is_numerical_split,
                               split_feature,
                               split_has_miss,
                               split_left_dom,
                               split_right_dom,
                               split_info,
                               best_split_per_leaf);
    }
    return leaves_to_update_;
  }

  // Recursive function that goes up the tree, and then down to find leaves that
  // have constraints to be updated
  void GoUpToFindLeavesToUpdate(
      int node_idx,
      const std::vector<PathFeatureDomain>& global_domains,
      std::vector<SeenUpSides>* seen_below,
      bool is_new_split_numerical,
      int split_feature,
      bool split_has_miss,
      const PathFeatureDomain& split_left_dom,
      const PathFeatureDomain& split_right_dom,
      const SplitInfo& split_info,
      const std::vector<SplitInfo>& best_split_per_leaf) {
#ifdef DEBUG
    CHECK_GE(node_idx, 0);
    CHECK_LT(static_cast<size_t>(node_idx), node_parent_.size());
#endif
    int parent_idx = node_parent_[node_idx];
    // if not at the root
    if (parent_idx != -1) {
      int inner_feature = tree_->split_feature_inner(parent_idx);
      int feature = tree_->split_feature(parent_idx);
      int8_t monotone_type = config_->monotone_constraints[feature];
      bool is_in_right_child = tree_->right_child(parent_idx) == node_idx;
      bool is_split_numerical = tree_->IsNumericalSplit(parent_idx);
      const int8_t dt = tree_->decision_type(parent_idx);
      const bool has_miss = is_split_numerical && (Tree::GetMissingType(dt) != MissingType::None);

      bool opposite_child_should_be_updated = OppositeChildShouldBeUpdated(
          is_split_numerical, has_miss, *seen_below, inner_feature, is_in_right_child);

      if (opposite_child_should_be_updated && monotone_type != 0) {
        int left_child_idx = tree_->left_child(parent_idx);
        int right_child_idx = tree_->right_child(parent_idx);
        bool left_child_is_curr_idx = (left_child_idx == node_idx);
        int opposite_child_idx =
            (left_child_is_curr_idx) ? right_child_idx : left_child_idx;
        bool update_max_constraints_in_opposite_child_leaves =
            (monotone_type < 0) ? left_child_is_curr_idx
                                : !left_child_is_curr_idx;

        std::vector<PathFeatureDomain> down_domains;
        down_domains.reserve(global_domains.size() + 1);
        PathFeatureDomain down_split_dom = FullDomainForFeature(split_feature, split_has_miss);

        GoDownToFindLeavesToUpdate(
            opposite_child_idx,
            inner_feature,
            global_domains,
            &down_domains,
            update_max_constraints_in_opposite_child_leaves,
            is_new_split_numerical,
            split_feature,
            split_left_dom,
            split_right_dom,
            down_split_dom,
            split_info,
            best_split_per_leaf);
      }

      if (is_split_numerical) {
        RecordSeenSide(seen_below, inner_feature, is_in_right_child);
      }

      // since current node is not the root, keep going up
      GoUpToFindLeavesToUpdate(
          parent_idx, global_domains, seen_below, is_new_split_numerical, split_feature,
          split_has_miss, split_left_dom, split_right_dom, split_info,
          best_split_per_leaf);
    }
  }

  std::pair<bool, bool> ShouldKeepGoingLeftRight(
      int node_idx,
      int root_monotone_feature,
      const std::vector<PathFeatureDomain>& global_domains,
      const std::vector<PathFeatureDomain>& down_domains) const {
    if (!tree_->IsNumericalSplit(node_idx)) {
      return std::pair<bool, bool>(true, true);
    }
    const int inner_feature = tree_->split_feature_inner(node_idx);
    // Never prune on the LCA's constrained feature itself: the compared inputs
    // have different values on root_monotone_feature (x_c < x'_c).
    if (inner_feature == root_monotone_feature) {
      return std::pair<bool, bool>(true, true);
    }
    const PathFeatureDomain* up_dom = FindDomain(global_domains, inner_feature);
    if (up_dom == nullptr) {
      return std::pair<bool, bool>(true, true);
    }
    const uint32_t threshold = tree_->threshold_in_bin(node_idx);
    const int8_t dt = tree_->decision_type(node_idx);
    const bool has_miss = (Tree::GetMissingType(dt) != MissingType::None);
    const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);

    const PathFeatureDomain* existing_down = FindDomain(down_domains, inner_feature);
    const PathFeatureDomain cur_down =
        (existing_down != nullptr)
            ? *existing_down
            : FullDomainForFeature(inner_feature, has_miss);

    const PathFeatureDomain left_down =
        IntersectBranch(cur_down, threshold, false, has_miss, def_left);
    const PathFeatureDomain right_down =
        IntersectBranch(cur_down, threshold, true, has_miss, def_left);

    return std::pair<bool, bool>(
        DomainsOverlap(*up_dom, left_down),
        DomainsOverlap(*up_dom, right_down));
  }

  void GoDownToFindLeavesToUpdate(
      int node_idx,
      int root_monotone_feature,
      const std::vector<PathFeatureDomain>& global_domains,
      std::vector<PathFeatureDomain>* down_domains,
      bool update_max_constraints,
      bool is_new_split_numerical,
      int split_feature,
      const PathFeatureDomain& split_left_dom,
      const PathFeatureDomain& split_right_dom,
      const PathFeatureDomain& down_split_dom,
      const SplitInfo& split_info,
      const std::vector<SplitInfo>& best_split_per_leaf) {
    // if leaf
    if (node_idx < 0) {
      int leaf_idx = ~node_idx;

      // splits that are not to be used shall not be updated,
      // included leaf at max depth
      if (best_split_per_leaf[leaf_idx].gain == kMinScore) {
        return;
      }

      bool use_left_leaf = true;
      bool use_right_leaf = true;
      if (is_new_split_numerical && split_feature != root_monotone_feature) {
        use_left_leaf = DomainsOverlap(split_left_dom, down_split_dom);
        use_right_leaf = DomainsOverlap(split_right_dom, down_split_dom);
        if (!use_left_leaf && !use_right_leaf) {
          return;
        }
      }

      std::pair<double, double> min_max_constraints;
      bool something_changed = false;
      if (use_right_leaf && use_left_leaf) {
        min_max_constraints =
            std::minmax(split_info.right_output, split_info.left_output);
      } else if (use_right_leaf && !use_left_leaf) {
        min_max_constraints = std::pair<double, double>(
            split_info.right_output, split_info.right_output);
      } else {
        min_max_constraints = std::pair<double, double>(split_info.left_output,
                                                        split_info.left_output);
      }

#ifdef DEBUG
      if (update_max_constraints) {
        CHECK_GE(min_max_constraints.first, tree_->LeafOutput(leaf_idx));
      } else {
        CHECK_LE(min_max_constraints.second, tree_->LeafOutput(leaf_idx));
      }
#endif
      if (!update_max_constraints) {
        something_changed = entries_[leaf_idx]->UpdateMinAndReturnBoolIfChanged(
            min_max_constraints.second);
      } else {
        something_changed = entries_[leaf_idx]->UpdateMaxAndReturnBoolIfChanged(
            min_max_constraints.first);
      }
      if (!something_changed) {
        return;
      }
      leaves_to_update_.push_back(leaf_idx);

    } else {  // if node
      std::pair<bool, bool> keep_going_left_right = ShouldKeepGoingLeftRight(
          node_idx, root_monotone_feature, global_domains, *down_domains);
      const bool is_split_numerical = tree_->IsNumericalSplit(node_idx);
      const int inner_feature = tree_->split_feature_inner(node_idx);
      const uint32_t threshold = tree_->threshold_in_bin(node_idx);
      const int8_t dt = tree_->decision_type(node_idx);
      const bool has_miss = is_split_numerical && (Tree::GetMissingType(dt) != MissingType::None);
      const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);

      const bool track_in_down =
          is_split_numerical && inner_feature != root_monotone_feature &&
          FindDomain(global_domains, inner_feature) != nullptr;
      const bool track_split_feat =
          is_new_split_numerical && is_split_numerical &&
          inner_feature == split_feature && split_feature != root_monotone_feature;

      // Save/restore any mutated entry in down_domains to avoid heap copies during DFS.
      size_t saved_idx = down_domains->size();
      PathFeatureDomain saved_dom;
      bool had_existing = false;
      if (track_in_down) {
        for (size_t i = 0; i < down_domains->size(); ++i) {
          if ((*down_domains)[i].inner_feature == inner_feature) {
            saved_idx = i;
            saved_dom = (*down_domains)[i];
            had_existing = true;
            break;
          }
        }
        if (!had_existing) {
          saved_dom = FullDomainForFeature(inner_feature, has_miss);
          down_domains->push_back(saved_dom);
        }
      }

      if (keep_going_left_right.first) {
        if (track_in_down) {
          (*down_domains)[saved_idx] = IntersectBranch(saved_dom, threshold, false, has_miss, def_left);
        }
        const PathFeatureDomain next_split_dom =
            track_split_feat
                ? IntersectBranch(down_split_dom, threshold, false, has_miss, def_left)
                : down_split_dom;
        GoDownToFindLeavesToUpdate(
            tree_->left_child(node_idx), root_monotone_feature, global_domains,
            down_domains, update_max_constraints, is_new_split_numerical,
            split_feature, split_left_dom, split_right_dom, next_split_dom,
            split_info, best_split_per_leaf);
      }
      if (keep_going_left_right.second) {
        if (track_in_down) {
          (*down_domains)[saved_idx] = IntersectBranch(saved_dom, threshold, true, has_miss, def_left);
        }
        const PathFeatureDomain next_split_dom =
            track_split_feat
                ? IntersectBranch(down_split_dom, threshold, true, has_miss, def_left)
                : down_split_dom;
        GoDownToFindLeavesToUpdate(
            tree_->right_child(node_idx), root_monotone_feature, global_domains,
            down_domains, update_max_constraints, is_new_split_numerical,
            split_feature, split_left_dom, split_right_dom, next_split_dom,
            split_info, best_split_per_leaf);
      }

      if (track_in_down) {
        if (had_existing) {
          (*down_domains)[saved_idx] = saved_dom;
        } else {
          down_domains->pop_back();
        }
      }
    }
  }

 protected:
  const Config* config_;
  std::vector<int> leaves_to_update_;
  // add parent node information
  std::vector<int> node_parent_;
  // Keeps track of the monotone splits above the leaf
  std::vector<bool> leaf_is_in_monotone_subtree_;
};

class AdvancedLeafConstraints : public IntermediateLeafConstraints {
 public:
  AdvancedLeafConstraints(const Config *config, int num_leaves,
                          int num_features)
      : IntermediateLeafConstraints(config, num_leaves) {
    for (int i = 0; i < num_leaves; ++i) {
      entries_[i].reset(new AdvancedConstraintEntry(num_features));
    }
  }

  // at any point in time, for an index i, the constraint constraint[i] has to
  // be valid on [threshold[i]: threshold[i + 1]) (or [threshold[i]: +inf) if i
  // is the last index of the array)
  void UpdateConstraints(FeatureMinOrMaxConstraints* feature_constraint,
                         double extremum, uint32_t it_start, uint32_t it_end,
                         bool use_max_operator, uint32_t last_threshold) {
    bool start_done = false;
    bool end_done = false;
    // previous constraint have to be tracked
    // for example when adding a constraints cstr2 on thresholds [1:2),
    // on an existing constraints cstr1 on thresholds [0, +inf),
    // the thresholds and constraints must become
    // [0, 1, 2] and [cstr1, cstr2, cstr1]
    // so since we loop through thresholds only once,
    // the previous constraint that still applies needs to be recorded
    double previous_constraint = use_max_operator
      ? -std::numeric_limits<double>::max()
      : std::numeric_limits<double>::max();
    double current_constraint;
    for (size_t i = 0; i < feature_constraint->thresholds.size(); ++i) {
      current_constraint = feature_constraint->constraints[i];
      // easy case when the thresholds match
      if (feature_constraint->thresholds[i] == it_start) {
        feature_constraint->constraints[i] =
            (use_max_operator)
                ? std::max(extremum, feature_constraint->constraints[i])
                : std::min(extremum, feature_constraint->constraints[i]);
        start_done = true;
      }
      if (feature_constraint->thresholds[i] > it_start) {
        // existing constraint is updated if there is a need for it
        if (feature_constraint->thresholds[i] < it_end) {
          feature_constraint->constraints[i] =
              (use_max_operator)
                  ? std::max(extremum, feature_constraint->constraints[i])
                  : std::min(extremum, feature_constraint->constraints[i]);
        }
        // when thresholds don't match, a new threshold
        // and a new constraint may need to be inserted
        if (!start_done) {
          start_done = true;
          if ((use_max_operator && extremum > previous_constraint) ||
              (!use_max_operator && extremum < previous_constraint)) {
            feature_constraint->constraints.insert(
                feature_constraint->constraints.begin() + i, extremum);
            feature_constraint->thresholds.insert(
                feature_constraint->thresholds.begin() + i, it_start);
            ++i;
          }
        }
      }
      // easy case when the end thresholds match
      if (feature_constraint->thresholds[i] == it_end) {
        end_done = true;
        break;
      }
      // if they don't then, the previous constraint needs to be added back
      // where the current one ends
      if (feature_constraint->thresholds[i] > it_end) {
        if (i != 0 &&
            previous_constraint != feature_constraint->constraints[i - 1]) {
          feature_constraint->constraints.insert(
              feature_constraint->constraints.begin() + i, previous_constraint);
          feature_constraint->thresholds.insert(
              feature_constraint->thresholds.begin() + i, it_end);
        }
        end_done = true;
        break;
      }
      // If 2 successive constraints are the same then the second one may as
      // well be deleted
      if (i != 0 && feature_constraint->constraints[i] ==
                        feature_constraint->constraints[i - 1]) {
        feature_constraint->constraints.erase(
            feature_constraint->constraints.begin() + i);
        feature_constraint->thresholds.erase(
            feature_constraint->thresholds.begin() + i);
        previous_constraint = current_constraint;
        --i;
      }
      previous_constraint = current_constraint;
    }
    // if the loop didn't get to an index greater than it_start, it needs to be
    // added at the end
    if (!start_done) {
      if ((use_max_operator &&
           extremum > feature_constraint->constraints.back()) ||
          (!use_max_operator &&
           extremum < feature_constraint->constraints.back())) {
        feature_constraint->constraints.push_back(extremum);
        feature_constraint->thresholds.push_back(it_start);
      } else {
        end_done = true;
      }
    }
    // if we didn't get to an index after it_end, then the previous constraint
    // needs to be set back, unless it_end goes up to the last bin of the feature
    if (!end_done && it_end != last_threshold &&
        previous_constraint != feature_constraint->constraints.back()) {
      feature_constraint->constraints.push_back(previous_constraint);
      feature_constraint->thresholds.push_back(it_end);
    }
  }

  // this function is called only when computing constraints when the monotone
  // precise mode is set to true
  // it makes sure that it is worth it to visit a branch, as it could
  // not contain any relevant constraint (for example if the a branch
  // with bigger values is also constraining the original leaf, then
  // it is useless to visit the branch with smaller values)
  std::pair<bool, bool>
  LeftRightContainsRelevantInformation(bool min_constraints_to_be_updated,
                                       int feature,
                                       bool split_feature_is_inner_feature) {
    if (split_feature_is_inner_feature) {
      return std::pair<bool, bool>(true, true);
    }
    int8_t monotone_type = config_->monotone_constraints[feature];
    if (monotone_type == 0) {
      return std::pair<bool, bool>(true, true);
    }
    if ((monotone_type == -1 && min_constraints_to_be_updated) ||
        (monotone_type == 1 && !min_constraints_to_be_updated)) {
      return std::pair<bool, bool>(true, false);
    } else {
      //    Same as
      //    if ((monotone_type == 1 && min_constraints_to_be_updated) ||
      //        (monotone_type == -1 && !min_constraints_to_be_updated))
      return std::pair<bool, bool>(false, true);
    }
  }

  // this function goes down in a subtree to find the
  // constraints that would apply on the original leaf
  void GoDownToFindConstrainingLeaves(
      int feature_for_constraint,
      int root_monotone_feature,
      int node_idx,
      bool min_constraints_to_be_updated,
      const PathFeatureDomain& u_target_domain,
      const PathFeatureDomain& w_target_domain,
      const std::vector<PathFeatureDomain>& global_domains,
      std::vector<PathFeatureDomain>* down_domains,
      FeatureMinOrMaxConstraints* feature_constraint,
      uint32_t last_threshold,
      bool target_is_nan_missing) {
    if (node_idx < 0) {
      const double extremum = tree_->LeafOutput(~node_idx);
      if (feature_for_constraint == root_monotone_feature) {
        // Every value reaching this constraining leaf is strictly ordered against
        // every value reaching the target leaf along root_monotone_feature, so
        // the constraint applies uniformly to all bins and missing values.
        if (last_threshold > 0) {
          UpdateConstraints(feature_constraint, extremum, 0, last_threshold,
                            min_constraints_to_be_updated, last_threshold);
        }
        feature_constraint->UpdateMissing(extremum, min_constraints_to_be_updated);
      } else {
        const bool updates_missing =
            u_target_domain.has_missing_type && u_target_domain.can_be_missing &&
            w_target_domain.has_missing_type && w_target_domain.can_be_missing;
        if (u_target_domain.min_bin <= u_target_domain.max_bin &&
            w_target_domain.min_bin <= w_target_domain.max_bin) {
          const uint32_t lo = std::max(u_target_domain.min_bin, w_target_domain.min_bin);
          const uint32_t hi = std::min(u_target_domain.max_bin, w_target_domain.max_bin);
          if (lo <= hi && hi < last_threshold) {
            uint32_t end_excl = hi + 1;
            // Preserve the constant-bound fast path for NaN-bearing features when
            // the excluded NaN bin (last_threshold - 1) carries the same bound
            // (because missing values are also constrained, or cannot reach u).
            if (target_is_nan_missing && end_excl + 1 == last_threshold &&
                (updates_missing || !u_target_domain.can_be_missing)) {
              end_excl = last_threshold;
            }
            UpdateConstraints(feature_constraint, extremum, lo, end_excl,
                              min_constraints_to_be_updated, last_threshold);
          }
        }
        if (updates_missing) {
          feature_constraint->UpdateMissing(extremum, min_constraints_to_be_updated);
        }
      }
      return;
    }

    std::pair<bool, bool> keep_going_left_right = ShouldKeepGoingLeftRight(
        node_idx, root_monotone_feature, global_domains, *down_domains);
    const bool is_split_numerical = tree_->IsNumericalSplit(node_idx);
    const int inner_feature = tree_->split_feature_inner(node_idx);
    const int feature = tree_->split_feature(node_idx);
    const uint32_t threshold = tree_->threshold_in_bin(node_idx);
    const int8_t dt = tree_->decision_type(node_idx);
    const bool has_miss = is_split_numerical && (Tree::GetMissingType(dt) != MissingType::None);
    const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);

    const bool split_feature_is_inner_feature =
        is_split_numerical && (inner_feature == feature_for_constraint);
    const bool split_feature_is_monotone_feature =
        (root_monotone_feature == feature_for_constraint);
    const bool track_target_domain =
        split_feature_is_inner_feature && !split_feature_is_monotone_feature;

    // Only apply the monotone dominance skip on numerical splits without special
    // missing-value routing; when missing values follow default_left, visit both
    // overlapping children so missing-routed leaves are never dropped.
    std::pair<bool, bool> left_right_contain_relevant_information(true, true);
    if (is_split_numerical && !has_miss) {
      left_right_contain_relevant_information = LeftRightContainsRelevantInformation(
          min_constraints_to_be_updated, feature, track_target_domain);
    }

    PathFeatureDomain left_target_dom = w_target_domain;
    PathFeatureDomain right_target_dom = w_target_domain;
    if (track_target_domain) {
      left_target_dom = IntersectBranch(w_target_domain, threshold, false, has_miss, def_left);
      right_target_dom = IntersectBranch(w_target_domain, threshold, true, has_miss, def_left);
      if (!DomainsOverlap(u_target_domain, left_target_dom)) {
        keep_going_left_right.first = false;
      }
      if (!DomainsOverlap(u_target_domain, right_target_dom)) {
        keep_going_left_right.second = false;
      }
    }

    const bool track_in_down =
        is_split_numerical && inner_feature != root_monotone_feature &&
        FindDomain(global_domains, inner_feature) != nullptr;
    size_t saved_idx = down_domains->size();
    PathFeatureDomain saved_dom;
    bool had_existing = false;
    if (track_in_down) {
      for (size_t i = 0; i < down_domains->size(); ++i) {
        if ((*down_domains)[i].inner_feature == inner_feature) {
          saved_idx = i;
          saved_dom = (*down_domains)[i];
          had_existing = true;
          break;
        }
      }
      if (!had_existing) {
        saved_dom = FullDomainForFeature(inner_feature, has_miss);
        down_domains->push_back(saved_dom);
      }
    }

    if (keep_going_left_right.first &&
        (left_right_contain_relevant_information.first ||
         !keep_going_left_right.second)) {
      if (track_in_down) {
        (*down_domains)[saved_idx] = IntersectBranch(saved_dom, threshold, false, has_miss, def_left);
      }
      GoDownToFindConstrainingLeaves(
          feature_for_constraint, root_monotone_feature,
          tree_->left_child(node_idx), min_constraints_to_be_updated,
          u_target_domain, left_target_dom, global_domains, down_domains,
          feature_constraint, last_threshold, target_is_nan_missing);
    }
    if (keep_going_left_right.second &&
        (left_right_contain_relevant_information.second ||
         !keep_going_left_right.first)) {
      if (track_in_down) {
        (*down_domains)[saved_idx] = IntersectBranch(saved_dom, threshold, true, has_miss, def_left);
      }
      GoDownToFindConstrainingLeaves(
          feature_for_constraint, root_monotone_feature,
          tree_->right_child(node_idx), min_constraints_to_be_updated,
          u_target_domain, right_target_dom, global_domains, down_domains,
          feature_constraint, last_threshold, target_is_nan_missing);
    }

    if (track_in_down) {
      if (had_existing) {
        (*down_domains)[saved_idx] = saved_dom;
      } else {
        down_domains->pop_back();
      }
    }
  }

  // Recompute min or max threshold-dependent constraints for leaf_idx (< 0) on
  // feature_for_constraint by walking up from leaf_idx to the root and descending
  // opposite subtrees of ancestor monotone splits.
  void RecomputeFeatureConstraints(
      int feature_for_constraint,
      int leaf_idx,
      FeatureMinOrMaxConstraints* feature_constraint,
      bool min_constraints_to_be_updated,
      uint32_t last_threshold,
      MissingType feature_missing_type) final {
    const bool f_has_miss = (feature_missing_type != MissingType::None);
    const bool target_is_nan_missing = (feature_missing_type == MissingType::NaN);
    PathFeatureDomain full_target_domain;
    full_target_domain.inner_feature = feature_for_constraint;
    full_target_domain.has_missing_type = f_has_miss;
    full_target_domain.can_be_missing = f_has_miss;
    if (last_threshold == 0 ||
        (target_is_nan_missing && last_threshold <= 1)) {
      full_target_domain.min_bin = 1;
      full_target_domain.max_bin = 0;
    } else {
      full_target_domain.min_bin = 0;
      full_target_domain.max_bin =
          target_is_nan_missing ? (last_threshold - 2) : (last_threshold - 1);
    }

    std::vector<PathFeatureDomain> global_domains;
    global_domains.reserve(static_cast<size_t>(std::max(0, tree_->leaf_depth(~leaf_idx))));
    ComputeGlobalDomains(leaf_idx, &global_domains);

    const PathFeatureDomain* existing_target = FindDomain(global_domains, feature_for_constraint);
    PathFeatureDomain u_target_domain = full_target_domain;
    if (existing_target != nullptr) {
      u_target_domain.min_bin = std::max(u_target_domain.min_bin, existing_target->min_bin);
      u_target_domain.max_bin = std::min(u_target_domain.max_bin, existing_target->max_bin);
      if (f_has_miss && existing_target->has_missing_type) {
        u_target_domain.can_be_missing = existing_target->can_be_missing;
      }
    }

    std::vector<SeenUpSides> seen_below;
    seen_below.reserve(global_domains.size());
    std::vector<PathFeatureDomain> down_domains;

    int cur_node = leaf_idx;
    int parent_idx = tree_->leaf_parent(~cur_node);
    while (parent_idx != -1) {
      const int inner_feature = tree_->split_feature_inner(parent_idx);
      const int feature = tree_->split_feature(parent_idx);
      const int8_t monotone_type = config_->monotone_constraints[feature];
      const bool is_in_right_child = (tree_->right_child(parent_idx) == cur_node);
      const bool is_split_numerical = tree_->IsNumericalSplit(parent_idx);
      const int8_t dt = tree_->decision_type(parent_idx);
      const bool has_miss = is_split_numerical && (Tree::GetMissingType(dt) != MissingType::None);

      const bool opposite_child_necessary = OppositeChildShouldBeUpdated(
          is_split_numerical, has_miss, seen_below, inner_feature, is_in_right_child);

      if (opposite_child_necessary && monotone_type != 0) {
        const int left_child_idx = tree_->left_child(parent_idx);
        const int right_child_idx = tree_->right_child(parent_idx);
        const bool left_child_is_curr_idx = (left_child_idx == cur_node);
        const bool update_min_in_curr =
            (monotone_type < 0) ? left_child_is_curr_idx : !left_child_is_curr_idx;
        if (update_min_in_curr == min_constraints_to_be_updated) {
          const int opposite_child_idx =
              left_child_is_curr_idx ? right_child_idx : left_child_idx;
          down_domains.clear();
          GoDownToFindConstrainingLeaves(
              feature_for_constraint, inner_feature, opposite_child_idx,
              min_constraints_to_be_updated, u_target_domain, full_target_domain,
              global_domains, &down_domains, feature_constraint, last_threshold,
              target_is_nan_missing);
        }
      }

      if (is_split_numerical) {
        RecordSeenSide(&seen_below, inner_feature, is_in_right_child);
      }

      cur_node = parent_idx;
      parent_idx = node_parent_[cur_node];
    }
  }
};

LeafConstraintsBase* LeafConstraintsBase::Create(const Config* config,
                                                 int num_leaves, int num_features) {
  if (config->monotone_constraints_method == "intermediate") {
    return new IntermediateLeafConstraints(config, num_leaves);
  }
  if (config->monotone_constraints_method == "advanced") {
    return new AdvancedLeafConstraints(config, num_leaves, num_features);
  }
  return new BasicLeafConstraints(num_leaves);
}

}  // namespace Falcata
#endif  // FALCATA_SRC_TREELEARNER_MONOTONE_CONSTRAINTS_HPP_
