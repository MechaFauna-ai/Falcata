/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "signed_magnitude.hpp"

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ensemble_orchestrator.hpp"
#include "ensemble_train_cv.hpp"

namespace Falcata {

namespace {

constexpr double kMinRepeatSeconds = 1.0;

/*! \brief Replaces the labels and weights of a set of Datasets and puts the originals back. */
class ScopedTargets {
 public:
  explicit ScopedTargets(std::vector<Dataset*> datasets) : datasets_(std::move(datasets)) {
    for (const Dataset* ds : datasets_) {
      const Metadata& meta = ds->metadata();
      const size_t n = static_cast<size_t>(ds->num_data());
      if (meta.label() == nullptr || meta.label_size() != n) {
        Log::Fatal("A signed magnitude candidate needs one label per row, got %zu labels for %zu rows",
                   static_cast<size_t>(meta.label_size()), n);
      }
      if (meta.has_non_finite_label() || meta.has_non_finite_weight()) {
        Log::Fatal("A signed magnitude candidate needs finite labels and weights");
      }
      if (meta.query_boundaries() != nullptr) {
        Log::Fatal("A signed magnitude candidate does not support query groups");
      }
      if (meta.init_score() != nullptr) {
        Log::Fatal("A signed magnitude candidate does not support init_score");
      }
      target_versions_.push_back(datasets_[labels_.size()]->target_version());
      labels_.emplace_back(meta.label(), meta.label() + n);
      weights_.emplace_back();
      if (meta.weights() != nullptr) {
        weights_.back().assign(meta.weights(), meta.weights() + n);
      }
    }
  }

  ScopedTargets(const ScopedTargets&) = delete;
  ScopedTargets& operator=(const ScopedTargets&) = delete;

  ~ScopedTargets() {
    if (!changed_) return;
    try {
      for (size_t k = 0; k < datasets_.size(); ++k) {
        SetOne(k, labels_[k], weights_[k]);
        datasets_[k]->RestoreTargetVersion(target_versions_[k]);
      }
    } catch (const std::exception& ex) {
      Log::Warning("Could not restore the labels and weights after training a signed magnitude candidate: %s",
                   ex.what());
    }
  }

  /*! \brief Use these labels and weights in every Dataset; an empty weight vector means no weights. */
  void Set(const std::vector<label_t>& labels, const std::vector<label_t>& weights) {
    changed_ = true;
    for (size_t k = 0; k < datasets_.size(); ++k) {
      SetOne(k, labels, weights);
    }
  }

  const std::vector<label_t>& labels() const { return labels_.front(); }
  const std::vector<label_t>& weights() const { return weights_.front(); }

 private:
  void SetOne(size_t k, const std::vector<label_t>& labels, const std::vector<label_t>& weights) {
    const data_size_t n = datasets_[k]->num_data();
    datasets_[k]->SetFloatField("label", labels.data(), n);
    datasets_[k]->SetFloatField("weight", weights.empty() ? nullptr : weights.data(), weights.empty() ? 0 : n);
  }

  std::vector<Dataset*> datasets_;
  std::vector<std::vector<label_t>> labels_;
  std::vector<std::vector<label_t>> weights_;
  std::vector<uint64_t> target_versions_;
  bool changed_ = false;
};

using ParamMap = std::unordered_map<std::string, std::string>;

ParamMap ParseParams(const std::string& params) {
  ParamMap m = Config::Str2Map(params.c_str());
  ParameterAlias::KeyAliasTransform(&m);
  return m;
}

std::string JoinParams(const ParamMap& m) {
  std::vector<std::string> items;
  items.reserve(m.size());
  for (const auto& kv : m) {
    items.push_back(kv.first + "=" + kv.second);
  }
  std::sort(items.begin(), items.end());
  std::string out;
  for (const auto& item : items) {
    if (!out.empty()) out.push_back(' ');
    out.append(item);
  }
  return out;
}

void CheckSupported(const Config& c) {
  auto refuse = [](const char* what) {
    Log::Fatal("A signed magnitude candidate does not support %s", what);
  };
  if (c.objective != std::string("regression")) {
    Log::Fatal("A signed magnitude candidate needs objective=regression, got %s", c.objective.c_str());
  }
  if (c.reg_sqrt) refuse("reg_sqrt");
  if (c.linear_tree) refuse("linear_tree");
  if (c.split_axis == std::string("sparse_oblique")) refuse("split_axis=sparse_oblique");
  if (c.tree_mode == std::string("vector_leaf")) refuse("tree_mode=vector_leaf");
  if (c.boosting == std::string("rf")) refuse("boosting=rf");
  if (!c.monotone_constraints.empty()) refuse("monotone_constraints");
  // these rescale earlier trees after their out-of-fold scores were taken, so the scores would not match the model
  if (c.model_shrink_rate > 0.0) refuse("model_shrink_rate");
  if (c.nesterov) refuse("nesterov");
}

/*!
 * \brief Per-fold factors that give the direction head the same total weight as its rows' own weights.
 *
 * 0 marks a fold with no direction to learn from; its direction model is replaced by a constant 0.
 */
std::vector<double> DirectionWeightScales(const std::vector<label_t>& weights,
                                          const std::vector<label_t>& direction_weight, const uint8_t* fold_ids,
                                          int nfold) {
  std::vector<double> fold_w(static_cast<size_t>(nfold), 0.0);
  std::vector<double> fold_ws(static_cast<size_t>(nfold), 0.0);
  for (size_t i = 0; i < direction_weight.size(); ++i) {
    if (direction_weight[i] > 0.0f) {
      fold_w[fold_ids[i]] += weights.empty() ? 1.0 : static_cast<double>(weights[i]);
      fold_ws[fold_ids[i]] += static_cast<double>(direction_weight[i]);
    }
  }
  std::vector<double> scales(static_cast<size_t>(nfold), 0.0);
  for (int f = 0; f < nfold; ++f) {
    // sum the other folds: subtracting the held-out one from a total would leave its rounding in the scale
    double w = 0.0;
    double ws = 0.0;
    for (int g = 0; g < nfold; ++g) {
      if (g == f) continue;
      w += fold_w[static_cast<size_t>(g)];
      ws += fold_ws[static_cast<size_t>(g)];
    }
    if (ws > 0.0) scales[static_cast<size_t>(f)] = w / ws;
  }
  return scales;
}

std::unique_ptr<GBDT> MergePairs(const std::vector<std::unique_ptr<Boosting>>& models, const std::vector<int>& best,
                                 const std::vector<uint8_t>& use_model) {
  std::vector<const GBDT*> members;
  std::vector<std::unique_ptr<GBDT>> zeros;
  std::vector<int> iterations(best);
  members.reserve(models.size());
  for (size_t k = 0; k < models.size(); ++k) {
    const auto* g = dynamic_cast<const GBDT*>(models[k].get());
    if (g == nullptr) {
      Log::Fatal("A signed magnitude candidate needs GBDT models");
    }
    if (use_model[k] == 0u) {
      // the pair keeps its place, with a constant 0 as its model
      zeros.push_back(GBDT::BuildMergedEnsemble({g}, {0.0}, /*strided_members=*/false, {}, /*intercept=*/0.0));
      g = zeros.back().get();
      iterations[k] = g->NumberOfTotalModel();
    }
    members.push_back(g);
  }
  return GBDT::BuildMergedEnsemble(members, std::vector<double>(members.size(), 1.0), /*strided_members=*/true, iterations,
                                   /*intercept=*/0.0);
}

}  // namespace

SignedMagnitudeTargets BuildSignedMagnitudeTargets(const label_t* y, const double* positive, const double* negative,
                                                   const label_t* weights, int64_t num_data, double cap) {
  if ((positive == nullptr) != (negative == nullptr)) {
    Log::Fatal("Signed magnitude targets need both the positive and the negative magnitudes, or neither");
  }
  if (positive == nullptr && y == nullptr) {
    Log::Fatal("Signed magnitude targets need a signed target or separate magnitudes");
  }
  if (!std::isfinite(cap) || cap < 0.0) {
    Log::Fatal("magnitude_cap must be finite and positive, or 0 for no bound; got %g", cap);
  }
  SignedMagnitudeTargets out;
  const size_t n = static_cast<size_t>(num_data);
  out.size.resize(n);
  out.direction.resize(n);
  out.direction_weight.resize(n);
  for (size_t i = 0; i < n; ++i) {
    double size = 0.0;
    double diff = 0.0;
    if (positive != nullptr) {
      const double a = positive[i];
      const double b = negative[i];
      if (!std::isfinite(a) || !std::isfinite(b) || a < 0.0 || b < 0.0) {
        Log::Fatal("Signed magnitudes must be finite and >= 0, got (%g, %g) at row %zu", a, b, i);
      }
      size = a + b;
      diff = a - b;
    } else {
      if (!std::isfinite(y[i])) {
        Log::Fatal("A signed magnitude candidate needs finite labels, got %g at row %zu", static_cast<double>(y[i]), i);
      }
      size = std::fabs(static_cast<double>(y[i]));
      diff = static_cast<double>(y[i]);
    }
    if (cap > 0.0 && size > cap) size = cap;
    // cap first, then the ratio: a capped row keeps |D| <= S and so a direction target in [0, 1]
    diff = std::max(-size, std::min(size, diff));
    const label_t size_f = static_cast<label_t>(size);
    const double w = (weights == nullptr) ? 1.0 : static_cast<double>(weights[i]);
    if (w < 0.0) {
      Log::Fatal("A signed magnitude candidate needs weights >= 0, got %g at row %zu", w, i);
    }
    const label_t dir_w = static_cast<label_t>(w * size);
    if (!std::isfinite(size_f) || !std::isfinite(dir_w)) {
      Log::Fatal("The magnitude at row %zu is too large for a float32 label or weight", i);
    }
    out.size[i] = size_f;
    out.direction[i] = (size > 0.0) ? static_cast<label_t>(0.5 * (1.0 + diff / size)) : static_cast<label_t>(0.5);
    out.direction_weight[i] = dir_w;
  }
  return out;
}

SignedMagnitudeResult TrainSignedMagnitude(Dataset* train_data, const std::vector<Dataset*>& nested_fold_datasets,
                                           const std::vector<uint8_t>& repeat_use_nested, const double* positive,
                                           const double* negative, const uint8_t* repeated_fold_ids, int64_t num_data,
                                           const SignedMagnitudeConfig& cfg) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(repeated_fold_ids);
  if (num_data <= 0 || num_data != static_cast<int64_t>(train_data->num_data())) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: num_data (%" PRId64 ") != train_data num_data (%d)", num_data,
               train_data->num_data());
  }
  if (cfg.nfold < 2 || cfg.nfold > 256) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: nfold (%d) must be in [2, 256]", cfg.nfold);
  }
  if (cfg.n_repeats < 1) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: n_repeats (%d) must be >= 1", cfg.n_repeats);
  }
  if (!std::isfinite(cfg.time_limit_sec) || cfg.time_limit_sec < 0.0) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: time_limit_sec (%g) must be finite and >= 0", cfg.time_limit_sec);
  }
  const size_t n = static_cast<size_t>(num_data);
  for (size_t i = 0; i < n * static_cast<size_t>(cfg.n_repeats); ++i) {
    if (static_cast<int>(repeated_fold_ids[i]) >= cfg.nfold) {
      Log::Fatal("FLC_EnsembleTrainSignedMagnitude: fold id %d at position %zu is not below nfold (%d)",
                 static_cast<int>(repeated_fold_ids[i]), i, cfg.nfold);
    }
  }

  const ParamMap base_map = ParseParams(cfg.base_parameters);
  const ParamMap ov_map = ParseParams(cfg.param_override);
  ParamMap merged = base_map;
  for (const auto& kv : ov_map) merged[kv.first] = kv.second;
  Config full;
  full.Set(merged);
  CheckSupported(full);

  // As for other candidates, the parameters decide when the explicit patience is 0. Settle that and the objective once,
  // so that both heads get the same settings and no override looks like a change to the trainers.
  const int patience = cfg.early_stopping_rounds > 0 ? cfg.early_stopping_rounds : std::max(0, full.early_stopping_round);
  ParamMap size_base = base_map;
  ParamMap size_ov = ov_map;
  size_base.erase("early_stopping_round");
  size_ov.erase("early_stopping_round");
  size_base["objective"] = "regression";
  size_ov.erase("objective");

  // the direction head keeps every tree setting and only changes what it is fitted to and scored on
  ParamMap direction_base = size_base;
  direction_base["objective"] = "cross_entropy";
  direction_base["metric"] = "cross_entropy";
  ParamMap direction_ov = size_ov;
  direction_ov.erase("metric");

  std::vector<Dataset*> all_datasets{train_data};
  for (Dataset* ds : nested_fold_datasets) {
    CHECK_NOTNULL(ds);
    if (ds->num_data() != train_data->num_data()) {
      Log::Fatal("FLC_EnsembleTrainSignedMagnitude: a nested fold Dataset has %d rows, expected %d", ds->num_data(),
                 train_data->num_data());
    }
    all_datasets.push_back(ds);
  }
  const std::vector<const Dataset*> nested(nested_fold_datasets.begin(), nested_fold_datasets.end());
  ScopedTargets scoped(std::move(all_datasets));
  const std::vector<label_t>& weights = scoped.weights();
  const SignedMagnitudeTargets targets =
      BuildSignedMagnitudeTargets(scoped.labels().data(), positive, negative, weights.empty() ? nullptr : weights.data(),
                                  num_data, cfg.magnitude_cap);
  std::vector<uint8_t> direction_rows(n);
  for (size_t i = 0; i < n; ++i) {
    direction_rows[i] = targets.direction_weight[i] > 0.0f ? 1u : 0u;
  }

  GroupFamilySpec family;
  family.spec_index = cfg.spec_index;
  family.num_iterations = cfg.num_iterations;
  family.early_stopping_rounds = patience;
  family.allowed_features = cfg.allowed_features;

  GroupTrainConfig group;
  group.nfold = cfg.nfold;
  group.n_repeats = 1;
  group.is_cuda = cfg.is_cuda;
  group.default_num_iterations = cfg.num_iterations;
  group.default_early_stopping_rounds = patience;
  group.seed = cfg.seed;

  SignedMagnitudeResult result;
  result.oof_predictions.assign(n, 0.0);
  std::vector<std::unique_ptr<Boosting>> size_models;
  std::vector<std::unique_ptr<Boosting>> direction_models;
  std::vector<uint8_t> direction_used;
  const auto t_start = std::chrono::steady_clock::now();
  auto remaining = [&]() {
    return cfg.time_limit_sec - std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };

  auto record = [&](const GroupTrainResult& res) {
    const auto& stats = res.family_stats[0];
    // a single family is timed as a family, not as a batch
    result.train_s += res.batch_wall_s > 0.0 ? res.batch_wall_s : stats.train_s;
    result.trees_trained += stats.trees_trained;
    result.peak_vram_mb = std::max(result.peak_vram_mb, stats.peak_vram_mb);
    result.time_limit_reached = result.time_limit_reached || res.time_limit_reached;
  };

  for (int rep = 0; rep < cfg.n_repeats; ++rep) {
    if (cfg.time_limit_sec > 0.0 && rep > 0 && remaining() < kMinRepeatSeconds) {
      result.time_limit_reached = true;
      break;
    }
    const uint8_t* fold_ids = repeated_fold_ids + static_cast<size_t>(rep) * n;
    std::vector<uint8_t> use_nested;
    if (!nested.empty() && !repeat_use_nested.empty()) {
      use_nested.push_back(repeat_use_nested[static_cast<size_t>(rep)]);
    }
    // the seeds a repeat of any other candidate group gets
    group.base_seed_offset = cfg.base_seed_offset + rep * 10007;
    auto train_head = [&](double time_limit) {
      group.time_limit_sec = time_limit;
      return TrainEnsembleGroup(train_data, nested, use_nested, {family}, fold_ids, num_data, /*tomek_keep=*/nullptr,
                                /*tomek_exempt=*/nullptr, /*num_tomek_masks=*/0, /*tomek_x=*/nullptr,
                                /*tomek_num_features=*/0, /*tomek_device_type=*/0, /*y_log=*/nullptr, group);
    };

    scoped.Set(targets.size, weights);
    family.param_override = JoinParams(size_ov);
    group.base_parameters = JoinParams(size_base);
    group.use_fold_members = false;
    group.seed_mode = EnsembleOrchestratorSeedMode::kBatched;
    group.fold_row_options = nullptr;
    GroupTrainResult size_res = train_head(cfg.time_limit_sec > 0.0 ? std::max(1e-3, 0.5 * remaining()) : 0.0);
    record(size_res);
    if (size_res.completed_reps == 0) {
      break;  // a pair needs both heads
    }

    FoldRowOptions row_options;
    row_options.train_rows = direction_rows.data();
    row_options.weight_scale = DirectionWeightScales(weights, targets.direction_weight, fold_ids, cfg.nfold);
    scoped.Set(targets.direction, targets.direction_weight);
    family.param_override = JoinParams(direction_ov);
    group.base_parameters = JoinParams(direction_base);
    group.use_fold_members = true;
    group.seed_mode = EnsembleOrchestratorSeedMode::kFoldMembers;
    group.fold_row_options = &row_options;
    GroupTrainResult direction_res = train_head(cfg.time_limit_sec > 0.0 ? std::max(1e-3, remaining()) : 0.0);

    record(direction_res);
    if (direction_res.completed_reps == 0) {
      break;
    }
    for (size_t i = 0; i < n; ++i) {
      // stochastic gradients can grow trees even where there is nothing to learn, so such a model is not used
      const double direction = row_options.weight_scale[fold_ids[i]] > 0.0 ? direction_res.oof_predictions[i] : 0.0;
      result.oof_predictions[i] += CombineSignedMagnitude(size_res.oof_predictions[i], direction, cfg.magnitude_cap);
    }
    for (size_t k = 0; k < static_cast<size_t>(cfg.nfold); ++k) {
      size_models.push_back(std::move(size_res.family_models[0][k]));
      direction_models.push_back(std::move(direction_res.family_models[0][k]));
      direction_used.push_back(row_options.weight_scale[k] > 0.0 ? 1u : 0u);
      result.size_best_iterations.push_back(size_res.family_best_iterations[0][k]);
      // an unused direction model is stored as one constant tree
      result.direction_best_iterations.push_back(
          direction_used.back() != 0u ? direction_res.family_best_iterations[0][k] : 1);
      // a best iteration of 0 keeps every tree
      const int size_best = result.size_best_iterations.back();
      const int direction_best = result.direction_best_iterations.back();
      result.effective_trees += size_best > 0 ? size_best : size_models.back()->NumberOfTotalModel();
      result.effective_trees += direction_best > 0 ? direction_best : direction_models.back()->NumberOfTotalModel();
    }
    ++result.completed_reps;
  }

  if (result.completed_reps == 0) {
    std::fill(result.oof_predictions.begin(), result.oof_predictions.end(), std::numeric_limits<double>::quiet_NaN());
    return result;
  }
  // the batched trainer does not count a constant first tree, though the model keeps it
  result.trees_trained = std::max(result.trees_trained, result.effective_trees);
  for (double& v : result.oof_predictions) {
    v /= static_cast<double>(result.completed_reps);
  }
  result.size_model = MergePairs(size_models, result.size_best_iterations,
                                 std::vector<uint8_t>(size_models.size(), 1u));
  result.direction_model = MergePairs(direction_models, result.direction_best_iterations, direction_used);
  return result;
}

}  // namespace Falcata
