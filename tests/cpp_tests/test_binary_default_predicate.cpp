/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <vector>

#include "../../src/objective/binary_objective.hpp"
#include "../../src/objective/multiclass_objective.hpp"

namespace {
class ReplacedBinaryPredicate : public Falcata::BinaryLogloss {
 public:
  explicit ReplacedBinaryPredicate(const Falcata::Config& config) : BinaryLogloss(config) {
    is_pos_ = [](Falcata::label_t label) { return label == 2; };
  }
};
}  // namespace

TEST(BinaryObjective, DefaultAndCustomPredicatesAgree) {
  Falcata::Config config;
  config.sigmoid = 1.5;
  config.scale_pos_weight = 2.5;
  const Falcata::label_t labels[] = {-3, 0, 1, 2};
  const Falcata::label_t weights[] = {1, 2, 3, 4};
  const double scores[] = {-2, -0.5, 0.5, 2};
  for (bool weighted : {false, true}) {
    for (bool one_vs_all : {false, true}) {
      Falcata::Metadata metadata, remapped;
      metadata.Init(4, -1, -1);
      remapped.Init(4, -1, -1);
      metadata.SetLabel(labels, 4);
      std::vector<Falcata::label_t> mapped;
      for (auto label : labels) mapped.push_back(one_vs_all ? label == 2 : label > 0);
      remapped.SetLabel(mapped.data(), 4);
      if (weighted) {
        metadata.SetWeights(weights, 4);
        remapped.SetWeights(weights, 4);
      }
      Falcata::BinaryLogloss direct(config);
      Falcata::BinaryLogloss custom(config, [one_vs_all](Falcata::label_t label) {
        return one_vs_all ? label == 2 : label > 0;
      });
      direct.Init(remapped, 4);
      custom.Init(metadata, 4);
      std::vector<Falcata::score_t> expected_g(4), expected_h(4), actual_g(4), actual_h(4);
      direct.GetGradients(scores, expected_g.data(), expected_h.data());
      custom.GetGradients(scores, actual_g.data(), actual_h.data());
      EXPECT_EQ(expected_g, actual_g);
      EXPECT_EQ(expected_h, actual_h);
      if (one_vs_all) {
        ReplacedBinaryPredicate replaced(config);
        replaced.Init(metadata, 4);
        replaced.GetGradients(scores, actual_g.data(), actual_h.data());
        EXPECT_EQ(expected_g, actual_g);
        EXPECT_EQ(expected_h, actual_h);
      }
    }
  }
}

TEST(BinaryObjective, SharedObjectiveRowMultIsolation) {
  constexpr int32_t kRows = 200;
  constexpr int32_t kCols = 3;
  std::mt19937 rng(1455);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::vector<double> x(static_cast<size_t>(kRows) * kCols);
  for (double& v : x) v = norm(rng);

  // Full dataset: 50% pos / 50% neg; masked subset: 10% pos / 90% neg.
  std::vector<float> y_bin(kRows);
  std::vector<uint8_t> mask(kRows, 0u);
  for (int32_t i = 0; i < kRows; ++i) {
    y_bin[i] = (i < 100) ? 1.0f : 0.0f;
    if (i < 10 || (i >= 100 && i < 190)) {
      mask[i] = 1u;
    }
  }

  DatasetHandle ds_handle = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
                                        "verbose=-1", nullptr, &ds_handle))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_DatasetSetField(ds_handle, "label", y_bin.data(), kRows, C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  const auto* ds = reinterpret_cast<const Falcata::Dataset*>(ds_handle);

  Falcata::Config cfg;
  cfg.objective = "binary";
  cfg.is_unbalance = true;
  cfg.num_leaves = 7;
  cfg.learning_rate = 0.1;
  cfg.boost_from_average = true;
  cfg.deterministic = true;
  cfg.seed = 7;
  cfg.verbosity = -1;

  Falcata::BinaryLogloss shared_obj(cfg);
  shared_obj.Init(ds->metadata(), kRows);
  Falcata::BinaryLogloss isolated_a_obj(cfg);
  isolated_a_obj.Init(ds->metadata(), kRows);
  Falcata::BinaryLogloss isolated_b_obj(cfg);
  isolated_b_obj.Init(ds->metadata(), kRows);

  std::unique_ptr<Falcata::Boosting> shared_a(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  std::unique_ptr<Falcata::Boosting> shared_b(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  std::unique_ptr<Falcata::Boosting> iso_a(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  std::unique_ptr<Falcata::Boosting> iso_b(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  shared_a->Init(&cfg, ds, &shared_obj, {});
  shared_b->Init(&cfg, ds, &shared_obj, {});
  iso_a->Init(&cfg, ds, &isolated_a_obj, {});
  iso_b->Init(&cfg, ds, &isolated_b_obj, {});

  shared_a->SetRowMult(mask.data(), kRows);
  iso_a->SetRowMult(mask.data(), kRows);

  // Interleave masked booster A and unmasked booster B sharing the exact same BinaryLogloss instance.
  for (int iter = 0; iter < 6; ++iter) {
    ASSERT_FALSE(shared_a->TrainOneIter(nullptr, nullptr));
    ASSERT_FALSE(shared_b->TrainOneIter(nullptr, nullptr));
    ASSERT_FALSE(iso_a->TrainOneIter(nullptr, nullptr));
    ASSERT_FALSE(iso_b->TrainOneIter(nullptr, nullptr));
  }

  shared_a->InitPredict(0, -1, false);
  shared_b->InitPredict(0, -1, false);
  iso_a->InitPredict(0, -1, false);
  iso_b->InitPredict(0, -1, false);

  double max_ab_diff = 0.0;
  for (int32_t i = 0; i < 20; ++i) {
    const double* row = x.data() + static_cast<size_t>(i) * kCols;
    double pa_shared = 0.0, pa_iso = 0.0, pb_shared = 0.0, pb_iso = 0.0;
    shared_a->PredictRaw(row, &pa_shared, nullptr);
    iso_a->PredictRaw(row, &pa_iso, nullptr);
    shared_b->PredictRaw(row, &pb_shared, nullptr);
    iso_b->PredictRaw(row, &pb_iso, nullptr);
    EXPECT_DOUBLE_EQ(pa_shared, pa_iso) << "row " << i;
    EXPECT_DOUBLE_EQ(pb_shared, pb_iso) << "row " << i;
    max_ab_diff = std::max(max_ab_diff, std::fabs(pa_shared - pb_shared));
  }
  EXPECT_GT(max_ab_diff, 1e-3);

  // Also verify RefitTree on an unmasked booster sharing a focal+margin objective after a masked
  // booster just mutated the objective's weights.
  Falcata::Config refit_cfg = cfg;
  refit_cfg.focal_gamma = 1.5;
  refit_cfg.binary_pos_margin = 1.0;
  Falcata::BinaryLogloss shared_refit_obj(refit_cfg);
  shared_refit_obj.Init(ds->metadata(), kRows);
  Falcata::BinaryLogloss iso_refit_obj(refit_cfg);
  iso_refit_obj.Init(ds->metadata(), kRows);

  std::unique_ptr<Falcata::Boosting> masked_peer(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  std::unique_ptr<Falcata::Boosting> refit_shared(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  std::unique_ptr<Falcata::Boosting> refit_iso(Falcata::Boosting::CreateBoosting("gbdt", "", "cpu", 1));
  masked_peer->Init(&refit_cfg, ds, &shared_refit_obj, {});
  refit_shared->Init(&refit_cfg, ds, &shared_refit_obj, {});
  refit_iso->Init(&refit_cfg, ds, &iso_refit_obj, {});

  for (int iter = 0; iter < 3; ++iter) {
    ASSERT_FALSE(refit_shared->TrainOneIter(nullptr, nullptr));
    ASSERT_FALSE(refit_iso->TrainOneIter(nullptr, nullptr));
  }
  // Now mutate shared_refit_obj via masked_peer right before refitting refit_shared.
  masked_peer->SetRowMult(mask.data(), kRows);
  ASSERT_FALSE(masked_peer->TrainOneIter(nullptr, nullptr));

  refit_shared->InitPredict(0, -1, false);
  const int n_trees = refit_shared->GetCurrentIteration();
  std::vector<int> leaf_preds(static_cast<size_t>(kRows) * static_cast<size_t>(n_trees), 0);
  std::vector<double> leaf_buf(static_cast<size_t>(n_trees), 0.0);
  for (int32_t i = 0; i < kRows; ++i) {
    refit_shared->PredictLeafIndex(x.data() + static_cast<size_t>(i) * kCols, leaf_buf.data());
    for (int t = 0; t < n_trees; ++t) {
      leaf_preds[static_cast<size_t>(i) * static_cast<size_t>(n_trees) + static_cast<size_t>(t)] =
          static_cast<int>(leaf_buf[static_cast<size_t>(t)]);
    }
  }
  refit_shared->RefitTree(leaf_preds.data(), static_cast<size_t>(kRows), static_cast<size_t>(n_trees));
  refit_iso->RefitTree(leaf_preds.data(), static_cast<size_t>(kRows), static_cast<size_t>(n_trees));
  refit_shared->InitPredict(0, -1, false);
  refit_iso->InitPredict(0, -1, false);
  for (int32_t i = 0; i < 20; ++i) {
    const double* row = x.data() + static_cast<size_t>(i) * kCols;
    double ps = 0.0, pi = 0.0;
    refit_shared->PredictRaw(row, &ps, nullptr);
    refit_iso->PredictRaw(row, &pi, nullptr);
    EXPECT_DOUBLE_EQ(ps, pi) << "refit row " << i;
  }
  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}
