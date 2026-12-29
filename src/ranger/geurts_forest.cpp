/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "geurts_math.hpp"

namespace Falcata {
namespace ranger_detail {

GeurtsData PrepareGeurts(const RangerFitInput& input, const RangerParams& params) {
  if (input.x == nullptr || input.y == nullptr || input.n_rows <= 0 || input.n_features <= 0) {
    Log::Fatal("split_rule=geurts: x, y must be non-null and n_rows, n_features > 0.");
  }
  if (params.sklearn_rules != 0 && input.per_class_sample_frac != nullptr) {
    Log::Fatal("FitRangerForest: a sample fraction per class cannot be combined with sklearn_rules.");
  }
  if (params.importance_mode == kRangerImpImpurityCorrected) {
    Log::Fatal("split_rule=geurts does not support importance=impurity_corrected.");
  }
  if (params.quantreg != 0) {
    Log::Fatal("split_rule=geurts does not support quantreg.");
  }
  if (input.split_select_weights != nullptr || (input.always_split_vars != nullptr && input.n_always_split > 0)) {
    Log::Fatal("split_rule=geurts does not support split_select_weights or always_split_variables.");
  }
  if (params.num_random_splits > 1) {
    Log::Fatal("split_rule=geurts draws one threshold per feature: num_random_splits must be 1.");
  }
  if (params.respect_unordered_factors != kRangerFactorIgnore) {
    Log::Fatal("split_rule=geurts splits categories by their code: respect_unordered_factors must be ignore.");
  }

  GeurtsData d;
  const int32_t n = input.n_rows;
  const int32_t p = input.n_features;
  const bool is_reg = params.task_type == kRangerTaskRegression;
  d.n_threads = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
  d.n_classes = is_reg ? 1 : std::max(2, input.num_classes);
  d.mtry = std::min(p, (params.mtry > 0) ? params.mtry
                                         : std::max(1, static_cast<int32_t>(std::sqrt(static_cast<double>(p)))));
  d.min_split = std::max(2, params.min_node_size);
  d.min_bucket = std::max(1, params.min_bucket);
  if (!(params.min_weight_fraction >= 0.0 && params.min_weight_fraction <= 0.5)) {
    Log::Fatal("min_weight_fraction must be in [0, 0.5], got %g.", params.min_weight_fraction);
  }
  d.min_weight_fraction = params.min_weight_fraction;
  d.max_depth = (params.max_depth > 0) ? params.max_depth : std::numeric_limits<int32_t>::max();
  d.sampled = params.replace != 0 || params.sample_fraction < 1.0 || (!is_reg && input.per_class_sample_frac != nullptr);
  if (!d.sampled && params.holdout == 0 && (params.importance_mode == kRangerImpPermutation || params.local_importance != 0)) {
    Log::Fatal("split_rule=geurts: permutation importance needs out-of-bag rows; sample the rows of each tree.");
  }

  if (!is_reg && input.class_weights != nullptr) {
    for (int32_t c = 0; c < d.n_classes; ++c) {
      if (!(input.class_weights[c] >= 0.0) || !std::isfinite(input.class_weights[c])) {
        Log::Fatal("split_rule=geurts: class weights must be finite and non-negative, class %d has %g.", c,
                   input.class_weights[c]);
      }
    }
  }
  if (params.num_draws > 0 && !is_reg && input.per_class_sample_frac != nullptr) {
    Log::Fatal("num_draws cannot be combined with a sample fraction per class.");
  }

  // Rows and weights.
  std::vector<double> weight(static_cast<size_t>(n), 1.0);
  bool uniform = true;
  double first_weight = -1.0;
  double max_weight = 0.0;
  d.draw_weight.assign(static_cast<size_t>(n), 0.0f);
  for (int32_t r = 0; r < n; ++r) {
    const float y = input.y[r];
    if (!std::isfinite(y)) continue;
    double w = (input.sample_weights != nullptr) ? input.sample_weights[r] : 1.0;
    if (!is_reg) {
      const int32_t c = static_cast<int32_t>(y);
      if (c < 0 || c >= d.n_classes) continue;
      if (input.class_weights != nullptr) w *= input.class_weights[c];
    }
    const float draw = (input.case_weights != nullptr) ? input.case_weights[r] : 1.0f;
    if (!(w > 0.0) || !std::isfinite(w) || !(draw > 0.0f)) continue;
    weight[r] = w;
    d.draw_weight[r] = draw;
    d.pool.push_back(r);
    if (first_weight < 0.0) first_weight = w;
    uniform = uniform && (w == first_weight);
    max_weight = std::max(max_weight, w);
  }
  if (d.pool.empty()) {
    Log::Fatal("split_rule=geurts: no training row has a positive weight and a finite target.");
  }
  // Only rows that can train decide the bins, so a weight of 0 is the same as leaving the row out. Categories are split
  // by their code like any other number.
  std::vector<uint8_t> in_pool(static_cast<size_t>(n), 0u);
  for (const int32_t r : d.pool) in_pool[r] = 1u;
  RangerFitInput numeric = input;
  numeric.is_categorical = nullptr;
  d.binned = BinRangerFeatures(numeric, params.max_bin, d.n_threads, in_pool.data());
  d.value_offsets.assign(static_cast<size_t>(p) + 1, 0);
  for (int32_t f = 0; f < p; ++f) {
    d.value_offsets[f + 1] = d.value_offsets[f] + d.binned.num_bins[f];
  }
  d.bin_lo.assign(static_cast<size_t>(d.value_offsets[p]), std::numeric_limits<float>::infinity());
  d.bin_hi.assign(static_cast<size_t>(d.value_offsets[p]), -std::numeric_limits<float>::infinity());
  d.has_missing.assign(static_cast<size_t>(p), 0u);
  #pragma omp parallel for num_threads(d.n_threads) schedule(static)
  for (int32_t f = 0; f < p; ++f) {
    const uint8_t* bins = d.binned.bins.data() + static_cast<size_t>(f) * static_cast<size_t>(n);
    float* lo = d.bin_lo.data() + d.value_offsets[f];
    float* hi = d.bin_hi.data() + d.value_offsets[f];
    for (const int32_t r : d.pool) {
      const uint8_t b = bins[r];
      if (b == kRangerMissingBin) {
        d.has_missing[f] = 1u;
        continue;
      }
      const float v = input.x[static_cast<size_t>(r) * static_cast<size_t>(p) + static_cast<size_t>(f)];
      lo[b] = std::min(lo[b], v);
      hi[b] = std::max(hi[b], v);
    }
  }

  d.weight_scale = max_weight;

  d.sample_fraction = params.sample_fraction;
  if (params.num_draws > 0) {
    if (params.replace == 0) Log::Fatal("num_draws needs sampling with replacement.");
    d.sample_fraction = static_cast<double>(params.num_draws) / static_cast<double>(d.pool.size());
  } else if (params.replace != 0) {
    // scikit-learn rounds a fraction of the rows down, SampleTreeRows to the nearest count
    const double pool = static_cast<double>(d.pool.size());
    d.sample_fraction = std::max(1.0, std::floor(params.sample_fraction * pool + 1e-9)) / pool;
  }
  // The in-bag count of a row has 16 bits. Refuse draws whose expected count comes near that.
  double max_draws = static_cast<double>(n);
  const auto check_draws = [&](double fraction, int32_t cls) {
    double count = 0.0;
    double sum = 0.0;
    double largest = 0.0;
    for (const int32_t r : d.pool) {
      if (cls >= 0 && static_cast<int32_t>(input.y[r]) != cls) continue;
      count += 1.0;
      sum += static_cast<double>(d.draw_weight[r]);
      largest = std::max(largest, static_cast<double>(d.draw_weight[r]));
    }
    if (count == 0.0) return 0.0;
    const double draws = fraction * count + 1.0;
    if (params.replace != 0 && draws * (largest / sum) > 60000.0) {
      Log::Fatal("split_rule=geurts: a single row would be drawn about %.0f times per tree; the limit is 60000.",
                 draws * (largest / sum));
    }
    return draws;
  };
  if (!is_reg && input.per_class_sample_frac != nullptr) {
    double draws = 0.0;
    for (int32_t c = 0; c < d.n_classes; ++c) draws += check_draws(input.per_class_sample_frac[c], c);
    max_draws = std::max(max_draws, draws);
  } else if (d.sampled) {
    max_draws = std::max(max_draws, check_draws(d.sample_fraction, -1));
  }

  // Fixed point: no sum over a tree's draws (each of weight <= 1) can overflow 63 bits.
  const int log2_n = std::max(1, static_cast<int>(std::ceil(std::log2(max_draws + d.n_classes))));
  if (log2_n > 40) Log::Fatal("split_rule=geurts: the sample fraction is too large.");
  const double unit = std::ldexp(1.0, 61 - log2_n);
  // Smallest weight, 10 bits above the resolution. With a million rows this is 5e-10 of the largest weight.
  constexpr int64_t kMinWeight = 1024;
  if (is_reg || !uniform) d.unit = unit;
  if (!uniform) {
    d.q_weight.assign(static_cast<size_t>(n), 0);
    for (const int32_t r : d.pool) {
      d.q_weight[r] = std::max<int64_t>(kMinWeight, std::llrint(weight[r] / max_weight * unit));
    }
  }
  if (is_reg) {
    double sum = 0.0;
    for (const int32_t r : d.pool) sum += static_cast<double>(input.y[r]);
    d.y_mean = sum / static_cast<double>(d.pool.size());
    double scale = 0.0;
    for (const int32_t r : d.pool) scale = std::max(scale, std::fabs(static_cast<double>(input.y[r]) - d.y_mean));
    d.y_scale = (scale > 0.0) ? scale : 1.0;
    d.q_target.assign(static_cast<size_t>(n), 0);
    if (!uniform) {
      d.q_rest.assign(static_cast<size_t>(n), 0);
      d.rest_scale = 1.0 / unit;
    }
    for (const int32_t r : d.pool) {
      const double w = uniform ? unit : static_cast<double>(d.q_weight[r]);
      const double target = (static_cast<double>(input.y[r]) - d.y_mean) / d.y_scale * w;
      d.q_target[r] = std::llrint(target);
      // A small weight leaves few digits for the target; the leaf values need them.
      if (!uniform) d.q_rest[r] = std::llrint((target - static_cast<double>(d.q_target[r])) * unit);
    }
  } else {
    d.cls.assign(static_cast<size_t>(n), 0);
    for (const int32_t r : d.pool) d.cls[r] = static_cast<int32_t>(input.y[r]);
  }
  return d;
}

std::unique_ptr<RangerForestModel> NewGeurtsModel(const RangerFitInput& input, const RangerParams& params,
                                                  const GeurtsData& data, bool used_cuda) {
  auto model = std::make_unique<RangerForestModel>();
  model->params = params;
  model->n_rows = input.n_rows;
  model->n_features = input.n_features;
  model->num_classes = data.n_classes;
  model->used_cuda = used_cuda;
  model->num_bins = data.binned.num_bins;
  model->bin_offsets = data.binned.bin_offsets;
  model->bin_bounds = data.binned.bin_bounds;
  model->is_categorical = data.binned.is_categorical;
  model->trees.resize(static_cast<size_t>(std::max(1, params.num_trees)));
  return model;
}

void SampleGeurtsRows(const RangerFitInput& input, const RangerParams& params, const GeurtsData& data,
                      int32_t tree_id, std::vector<uint16_t>* inbag, std::vector<int32_t>* rows) {
  RangerFitInput draw = input;
  draw.case_weights = data.draw_weight.data();
  RangerParams draw_params = params;
  draw_params.sample_fraction = data.sample_fraction;
  SampleTreeRows(draw, draw_params, tree_id, inbag, rows);
}

int64_t GeurtsMinWeight(const GeurtsData& data, const std::vector<int32_t>& rows, const std::vector<uint16_t>& inbag) {
  if (data.min_weight_fraction <= 0.0) return 1;
  int64_t total = 0;
  for (const int32_t r : rows) {
    const int64_t w = data.q_weight.empty() ? static_cast<int64_t>(data.unit) : data.q_weight[r];
    total += data.sampled ? w * static_cast<int64_t>(inbag[r]) : w;
  }
  // The slack keeps a child that holds exactly the fraction from failing by rounding.
  return std::max<int64_t>(1, static_cast<int64_t>(
      std::ceil(data.min_weight_fraction * static_cast<double>(total) * (1.0 - 1e-9))));
}

void FinishGeurtsModel(const RangerFitInput& input, const RangerParams& params, const GeurtsData& data,
                       const std::vector<std::vector<double>>& tree_importance,
                       std::vector<uint16_t>&& inbag_all, RangerForestModel* model,
                       bool oob_already_computed) {
  const size_t p = static_cast<size_t>(input.n_features);
  const size_t n = static_cast<size_t>(input.n_rows);
  const size_t n_trees = model->trees.size();
  if (!oob_already_computed || params.importance_mode != kRangerImpPermutation) {
    model->importance_raw.assign(p, 0.0);
    model->importance_normalized.assign(p, 0.0);
  }
  if (params.importance_mode == kRangerImpImpurity) {
    const double scale = data.y_scale * data.y_scale * data.weight_scale / (data.unit * static_cast<double>(n_trees));
    for (size_t f = 0; f < p; ++f) {
      for (size_t t = 0; t < n_trees; ++t) model->importance_raw[f] += tree_importance[t][f];
      model->importance_raw[f] *= scale;
    }
    AverageTreeImportances(tree_importance, &model->importance_normalized);
  }
  if (!data.sampled && ((!oob_already_computed && params.holdout != 0) || params.keep_inbag != 0)) {
    inbag_all.assign(n * n_trees, 0u);
    for (const int32_t r : data.pool) {
      std::fill_n(inbag_all.begin() + static_cast<size_t>(r) * n_trees, n_trees, static_cast<uint16_t>(1));
    }
  }
  if (!oob_already_computed) {
    if (data.sampled || params.holdout != 0) {
      ComputeOOBAndPermImportance(input, params, data.binned, inbag_all, model);
    } else {  // no row is out of bag
      model->oob_predictions.assign(n * static_cast<size_t>(data.n_classes), std::numeric_limits<double>::quiet_NaN());
      model->oob_error = std::numeric_limits<double>::quiet_NaN();
    }
  }
  if (params.keep_inbag != 0) {
    model->inbag_counts = std::move(inbag_all);
  }
}

namespace {

// Grows the trees of one thread; the buffers are reused from tree to tree.
class GeurtsGrower {
 public:
  GeurtsGrower(const RangerFitInput& input, const RangerParams& params, const GeurtsData& data)
      : input_(input), data_(data), is_reg_(params.task_type == kRangerTaskRegression),
        weighted_(data.sampled || !data.q_weight.empty()),
        feistel_bits_(RFComputeFeistelBits(input.n_features)),
        seed_(params.seed),
        class_slot_(static_cast<size_t>(data.n_classes), -1),
        known_const_(static_cast<size_t>((input.n_features + 63) / 64), 0ULL) {
    const_trail_.reserve(static_cast<size_t>(input.n_features));
  }

  void Grow(int32_t tree_id, const std::vector<int32_t>& rows, const std::vector<uint16_t>& inbag, RangerTree* tree,
            std::vector<double>* importance) {
    tree_ = tree;
    importance_ = importance;
    const size_t n = rows.size();
    row_ = rows;
    min_weight_ = GeurtsMinWeight(data_, rows, inbag);
    bin_.resize(n);
    if (is_reg_) {
      target_.resize(n);
    } else {
      class_.resize(n);
      slot_.resize(n);
    }
    if (weighted_) weight_.resize(n);
    if (!data_.q_rest.empty()) rest_.resize(n);
    if (data_.sampled) count_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const int32_t r = rows[i];
      const int64_t mult = data_.sampled ? inbag[r] : 1;
      if (data_.sampled) count_[i] = static_cast<int32_t>(mult);
      if (weighted_) weight_[i] = mult * (data_.q_weight.empty() ? RowUnit() : data_.q_weight[r]);
      if (is_reg_) {
        target_[i] = mult * data_.q_target[r];
        if (!data_.q_rest.empty()) rest_[i] = mult * data_.q_rest[r];
      } else {
        class_[i] = data_.cls[r];
      }
    }
    UnwindConst(0u);
    stack_.clear();
    stack_.push_back({AddNode(), 0, static_cast<int32_t>(n), 0, GeurtsRootKey(seed_, tree_id), -1});
    while (!stack_.empty()) {
      const Node node = stack_.back();
      stack_.pop_back();
      if (node.id < 0) {
        UnwindConst(static_cast<size_t>(node.start));
        continue;
      }
      GrowNode(node);
    }
    UnwindConst(0u);
  }

 private:
  struct Node {
    int32_t id, start, end, depth;
    uint64_t key;
    int32_t extra_const_feat;
  };
  struct Split {
    double gain = -1.0;
    int32_t feature = -1;
    int32_t bin = 0;
    double threshold = 0.0;
    bool missing_left = false;
    bool left_const = false;
    bool right_const = false;
  };

  bool IsKnownConst(int32_t f) const {
    return ((known_const_[static_cast<size_t>(f) >> 6] >> (f & 63)) & 1ULL) != 0ULL;
  }

  void MarkKnownConst(int32_t f) {
    const size_t w = static_cast<size_t>(f) >> 6;
    const uint64_t mask = 1ULL << (f & 63);
    if ((known_const_[w] & mask) == 0ULL) {
      known_const_[w] |= mask;
      const_trail_.push_back(f);
    }
  }

  void UnwindConst(size_t target) {
    while (const_trail_.size() > target) {
      const int32_t f = const_trail_.back();
      const_trail_.pop_back();
      known_const_[static_cast<size_t>(f) >> 6] &= ~(1ULL << (f & 63));
    }
  }

  int64_t RowUnit() const { return static_cast<int64_t>(data_.unit); }

  int32_t AddNode() {
    const int32_t id = static_cast<int32_t>(tree_->left_child.size());
    tree_->left_child.push_back(-1);
    tree_->right_child.push_back(-1);
    tree_->split_feature.push_back(-1);
    tree_->split_threshold.push_back(0.0);
    tree_->split_bin.push_back(0u);
    tree_->default_left.push_back(1u);
    tree_->is_cat_split.push_back(0u);
    tree_->cat_mask_offset.push_back(-1);
    tree_->leaf_count.push_back(0);
    tree_->node_values.resize(tree_->node_values.size() + static_cast<size_t>(data_.n_classes), 0.0);
    return id;
  }

  // Sums of the node, its prediction, and whether it may be split.
  bool Summarize(const Node& node) {
    const int32_t n = node.end - node.start;
    int64_t draws = n;
    if (data_.sampled) {
      draws = 0;
      for (int32_t i = node.start; i < node.end; ++i) draws += count_[i];
    }
    tree_->leaf_count[node.id] = static_cast<int32_t>(draws);
    node_weight_ = 0;
    if (weighted_) {
      for (int32_t i = node.start; i < node.end; ++i) node_weight_ += weight_[i];
    } else {
      node_weight_ = static_cast<int64_t>(n) * RowUnit();
    }
    double* value = tree_->node_values.data() + static_cast<size_t>(node.id) * static_cast<size_t>(data_.n_classes);
    bool pure = true;
    if (is_reg_) {
      node_target_ = 0;
      int64_t rest = 0;
      if (!data_.q_rest.empty()) {
        for (int32_t i = node.start; i < node.end; ++i) rest += rest_[i];
      }
      float lo = input_.y[row_[node.start]];
      float hi = lo;
      for (int32_t i = node.start; i < node.end; ++i) {
        node_target_ += target_[i];
        const float y = input_.y[row_[i]];
        lo = std::min(lo, y);
        hi = std::max(hi, y);
      }
      pure = (lo == hi);
      value[0] = pure ? static_cast<double>(lo)
                      : data_.y_mean + data_.y_scale * GeurtsMean(node_target_, rest, data_.rest_scale, node_weight_);
    } else {
      // Only the classes present in the node are carried through the split search.
      present_.clear();
      for (int32_t i = node.start; i < node.end; ++i) {
        const int32_t c = class_[i];
        if (class_slot_[c] < 0) {
          class_slot_[c] = 0;
          present_.push_back(c);
        }
      }
      std::sort(present_.begin(), present_.end());
      for (size_t k = 0; k < present_.size(); ++k) class_slot_[present_[k]] = static_cast<int32_t>(k);
      node_class_.assign(present_.size(), 0);
      for (int32_t i = node.start; i < node.end; ++i) {
        slot_[i] = class_slot_[class_[i]];
        node_class_[slot_[i]] += weighted_ ? weight_[i] : 1;
      }
      for (size_t k = 0; k < present_.size(); ++k) {
        value[present_[k]] = static_cast<double>(node_class_[k]) / static_cast<double>(node_weight_);
        class_slot_[present_[k]] = -1;
      }
      pure = present_.size() <= 1;
    }
    return !pure && n >= data_.min_split && n >= 2 * static_cast<int64_t>(data_.min_bucket) &&
           node_weight_ >= 2 * min_weight_ &&
           node.depth < data_.max_depth;
  }

  // Reads the feature's bins for the node's rows into bin_. Returns the number of missing values.
  int32_t LoadBins(const Node& node, int32_t f, int32_t* lo, int32_t* hi) {
    const uint8_t* col = data_.binned.bins.data() + static_cast<size_t>(f) * static_cast<size_t>(input_.n_rows);
    uint8_t mn = 255u;
    uint8_t mx = 0u;
    int32_t missing = 0;
    for (int32_t i = node.start; i < node.end; ++i) bin_[i] = col[row_[i]];
    if (data_.has_missing[f] == 0u) {
      for (int32_t i = node.start; i < node.end; ++i) {
        mn = std::min(mn, bin_[i]);
        mx = std::max(mx, bin_[i]);
      }
    } else {
      for (int32_t i = node.start; i < node.end; ++i) {
        if (bin_[i] == kRangerMissingBin) {
          ++missing;
        } else {
          mn = std::min(mn, bin_[i]);
          mx = std::max(mx, bin_[i]);
        }
      }
    }
    *lo = mn;
    *hi = mx;
    return missing;
  }

  // Scores the random cut of one feature. False when the feature is constant in the node.
  bool TryFeature(const Node& node, int32_t f, Split* best) {
    int32_t lo = 0;
    int32_t hi = 0;
    const int32_t n = node.end - node.start;
    const int32_t missing = LoadBins(node, f, &lo, &hi);
    if (missing == n || (lo == hi && missing == 0)) return false;

    // With a single value next to missing ones, the split is present against missing.
    GeurtsCut cut{kRangerMissingBin - 1, std::numeric_limits<double>::infinity()};
    if (lo < hi) {
      const int32_t off = data_.value_offsets[f];
      cut = GeurtsDrawCut(data_.bin_lo.data() + off, data_.bin_hi.data() + off, lo, hi, GeurtsUniform(node.key, f));
    }

    int32_t left_n = 0;
    int64_t left_w = 0;
    int64_t left_t = 0;
    int64_t miss_w = 0;
    int64_t miss_t = 0;
    for (int32_t i = node.start; i < node.end; ++i) left_n += (bin_[i] <= cut.bin) ? 1 : 0;
    if (weighted_) {
      for (int32_t i = node.start; i < node.end; ++i) left_w += (bin_[i] <= cut.bin) ? weight_[i] : 0;
      if (missing > 0) {
        for (int32_t i = node.start; i < node.end; ++i) miss_w += (bin_[i] == kRangerMissingBin) ? weight_[i] : 0;
      }
    } else {
      left_w = static_cast<int64_t>(left_n) * RowUnit();
      miss_w = static_cast<int64_t>(missing) * RowUnit();
    }
    const size_t n_present = present_.size();
    if (is_reg_) {
      for (int32_t i = node.start; i < node.end; ++i) left_t += (bin_[i] <= cut.bin) ? target_[i] : 0;
      if (missing > 0) {
        for (int32_t i = node.start; i < node.end; ++i) miss_t += (bin_[i] == kRangerMissingBin) ? target_[i] : 0;
      }
    } else {
      left_class_.assign(n_present, 0);
      miss_class_.assign(n_present, 0);
      for (int32_t i = node.start; i < node.end; ++i) {
        left_class_[slot_[i]] += (bin_[i] <= cut.bin) ? (weighted_ ? weight_[i] : 1) : 0;
      }
      if (missing > 0) {
        for (int32_t i = node.start; i < node.end; ++i) {
          miss_class_[slot_[i]] += (bin_[i] == kRangerMissingBin) ? (weighted_ ? weight_[i] : 1) : 0;
        }
      }
    }

    Split own;
    for (int32_t side = 0; side < (missing > 0 ? 2 : 1); ++side) {
      const int32_t ln = left_n + side * missing;
      const int64_t lw = left_w + side * miss_w;
      const int64_t rw = node_weight_ - lw;
      if (ln < data_.min_bucket || n - ln < data_.min_bucket || lw < min_weight_ || rw < min_weight_) {
        continue;
      }
      double gain = 0.0;
      if (is_reg_) {
        const int64_t lt = left_t + side * miss_t;
        gain = GeurtsMeanDiff2(lt, lw, node_target_ - lt, rw);
      } else {
        for (size_t k = 0; k < n_present; ++k) {
          const int64_t lc = left_class_[k] + side * miss_class_[k];
          gain += GeurtsMeanDiff2(lc, lw, node_class_[k] - lc, rw);
        }
      }
      gain = GeurtsMul(gain, GeurtsGainFactor(lw, rw));
      if (GeurtsBetter(gain, own.gain, node_weight_)) {
        own.gain = gain;
        own.feature = f;
        own.bin = cut.bin;
        own.threshold = cut.threshold;
        // Without missing values in the node, a missing value met later follows the larger child.
        own.missing_left = (missing > 0) ? (side == 1) : (ln > n - ln);
        if (lo < hi) {
          own.left_const = (lo == cut.bin && !(missing > 0 && own.missing_left));
          own.right_const = (cut.bin + 1 == hi && !(missing > 0 && !own.missing_left));
        } else {
          own.left_const = !own.missing_left;
          own.right_const = !own.missing_left;
        }
      }
    }
    if (own.feature >= 0 && GeurtsBetter(own.gain, best->gain, node_weight_)) *best = own;
    return true;
  }

  int32_t Partition(const Node& node, const Split& split) {
    int32_t lo = 0;
    int32_t hi = 0;
    LoadBins(node, split.feature, &lo, &hi);
    int32_t mid = node.start;
    for (int32_t i = node.start; i < node.end; ++i) {
      const bool left = (bin_[i] == kRangerMissingBin) ? split.missing_left : (bin_[i] <= split.bin);
      if (!left) continue;
      std::swap(row_[mid], row_[i]);
      std::swap(bin_[mid], bin_[i]);
      if (is_reg_) {
        std::swap(target_[mid], target_[i]);
        if (!data_.q_rest.empty()) std::swap(rest_[mid], rest_[i]);
      } else {
        std::swap(class_[mid], class_[i]);
      }
      if (weighted_) std::swap(weight_[mid], weight_[i]);
      if (data_.sampled) std::swap(count_[mid], count_[i]);
      ++mid;
    }
    return mid;
  }

  void GrowNode(const Node& node) {
    const size_t entry_mark = const_trail_.size();
    if (node.extra_const_feat >= 0) MarkKnownConst(node.extra_const_feat);
    if (!Summarize(node)) {
      UnwindConst(entry_mark);
      return;
    }
    Split best;
    bool varies = false;
    if (static_cast<int32_t>(const_trail_.size()) < input_.n_features) {
      const int32_t rot = (input_.n_features <= 32) ? 0 : UniformBijectionRotation(node.key, input_.n_features);
      for (int32_t k = 0; k < input_.n_features && (k < data_.mtry || !varies); ++k) {
        const int32_t f = UniformBijectionPermuteWithRot(node.key, k, input_.n_features, feistel_bits_, rot);
        if (IsKnownConst(f)) continue;
        if (TryFeature(node, f, &best)) {
          varies = true;
        } else {
          MarkKnownConst(f);
          if (static_cast<int32_t>(const_trail_.size()) == input_.n_features) break;
        }
      }
    }
    if (best.feature < 0) {
      UnwindConst(entry_mark);
      return;
    }
    (*importance_)[best.feature] += best.gain;
    const int32_t mid = Partition(node, best);
    const int32_t left = AddNode();
    const int32_t right = AddNode();
    tree_->left_child[node.id] = left;
    tree_->right_child[node.id] = right;
    tree_->split_feature[node.id] = best.feature;
    tree_->split_bin[node.id] = static_cast<uint8_t>(best.bin);
    tree_->split_threshold[node.id] = best.threshold;
    tree_->default_left[node.id] = best.missing_left ? 1u : 0u;
    stack_.push_back({-1, static_cast<int32_t>(entry_mark), 0, 0, 0ull, -1});
    stack_.push_back({right, mid, node.end, node.depth + 1, GeurtsChildKey(node.key, true),
                      best.right_const ? best.feature : -1});
    stack_.push_back({left, node.start, mid, node.depth + 1, GeurtsChildKey(node.key, false),
                      best.left_const ? best.feature : -1});
  }

  const RangerFitInput& input_;
  const GeurtsData& data_;
  const bool is_reg_;
  const bool weighted_;  // weight_ holds each row's weight; otherwise all weigh RowUnit()
  const int32_t feistel_bits_;
  const uint32_t seed_;
  RangerTree* tree_ = nullptr;
  std::vector<double>* importance_ = nullptr;
  std::vector<Node> stack_;
  // The tree's rows, partitioned in place; the per-row values move with them.
  std::vector<int32_t> row_;
  std::vector<uint8_t> bin_;
  std::vector<int64_t> target_;
  std::vector<int64_t> rest_;
  std::vector<int64_t> weight_;
  std::vector<int32_t> count_;
  std::vector<int32_t> class_;
  std::vector<int32_t> slot_;  // position of the row's class in present_
  // The current node.
  int64_t min_weight_ = 1;
  int64_t node_weight_ = 0;
  int64_t node_target_ = 0;
  std::vector<int32_t> present_;
  std::vector<int64_t> node_class_, left_class_, miss_class_;
  std::vector<int32_t> class_slot_;
  std::vector<uint64_t> known_const_;
  std::vector<int32_t> const_trail_;
};

}  // namespace

std::unique_ptr<RangerForestModel> FitGeurtsForestCPU(const RangerFitInput& input, const RangerParams& params) {
  const GeurtsData data = PrepareGeurts(input, params);
  std::unique_ptr<RangerForestModel> model = NewGeurtsModel(input, params, data, false);
  const int32_t n_trees = static_cast<int32_t>(model->trees.size());
  const size_t n = static_cast<size_t>(input.n_rows);
  std::vector<uint16_t> inbag_all;
  if (data.sampled) inbag_all.assign(n * static_cast<size_t>(n_trees), 0u);
  std::vector<std::vector<double>> importance(static_cast<size_t>(n_trees),
                                              std::vector<double>(static_cast<size_t>(input.n_features), 0.0));
  #pragma omp parallel num_threads(data.n_threads)
  {
    GeurtsGrower grower(input, params, data);
    std::vector<uint16_t> inbag;
    std::vector<int32_t> rows;
    #pragma omp for schedule(dynamic, 1)
    for (int32_t t = 0; t < n_trees; ++t) {
      if (data.sampled) {
        SampleGeurtsRows(input, params, data, t, &inbag, &rows);
        for (size_t r = 0; r < n; ++r) inbag_all[r * static_cast<size_t>(n_trees) + static_cast<size_t>(t)] = inbag[r];
      }
      grower.Grow(t, data.sampled ? rows : data.pool, inbag, &model->trees[t], &importance[t]);
    }
  }
  FinishGeurtsModel(input, params, data, importance, std::move(inbag_all), model.get());
  return model;
}

}  // namespace ranger_detail
}  // namespace Falcata
