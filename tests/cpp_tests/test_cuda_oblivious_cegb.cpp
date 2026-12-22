/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/treelearner/oblivious_cegb.hpp"

using Falcata::Boosting;
using Falcata::Config;
using Falcata::Dataset;
using Falcata::DatasetLoader;
using Falcata::Metric;
using Falcata::ObjectiveFunction;
using Falcata::ObliviousCEGBState;
using Falcata::ParameterAlias;

namespace {

std::unique_ptr<Dataset> MakeSyntheticDataset(int n_rows, int n_feats,
                                              const Config& cfg,
                                              std::vector<float>* labels_out) {
  std::vector<double> raw(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats), 0.0);
  labels_out->resize(static_cast<size_t>(n_rows), 0.0f);
  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_u = [&]() -> double {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<double>(rng & 0xFFFFFFFFULL) / 4294967296.0 - 0.5;
  };
  for (int i = 0; i < n_rows; ++i) {
    for (int f = 0; f < n_feats; ++f) {
      raw[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)] = next_u();
    }
    const double x0 = raw[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 0];
    const double x1 = raw[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 1];
    const double x2 = raw[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 2];
    (*labels_out)[static_cast<size_t>(i)] = static_cast<float>(3.0 * x0 + 2.0 * x1 - 1.5 * x2 + 0.05 * next_u());
  }

  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::unique_ptr<Dataset> out;
  {
    std::vector<double*> sample_ptrs(static_cast<size_t>(n_feats));
    std::vector<std::vector<double>> cols(static_cast<size_t>(n_feats),
                                          std::vector<double>(static_cast<size_t>(n_rows)));
    std::vector<int> sample_cnt(static_cast<size_t>(n_feats), n_rows);
    for (int f = 0; f < n_feats; ++f) {
      for (int i = 0; i < n_rows; ++i) {
        cols[static_cast<size_t>(f)][static_cast<size_t>(i)] =
            raw[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)];
      }
      sample_ptrs[static_cast<size_t>(f)] = cols[static_cast<size_t>(f)].data();
    }
    out.reset(loader.ConstructFromSampleData(
        sample_ptrs.data(), nullptr, n_feats, sample_cnt.data(), n_rows, n_rows, n_rows));
    for (int i = 0; i < n_rows; ++i) {
      std::vector<double> row(static_cast<size_t>(n_feats));
      for (int f = 0; f < n_feats; ++f) {
        row[static_cast<size_t>(f)] = cols[static_cast<size_t>(f)][static_cast<size_t>(i)];
      }
      out->PushOneRow(0, i, row);
    }
    out->FinishLoad();
    out->SetFloatField("label", labels_out->data(), n_rows);
  }
  return out;
}

#ifdef USE_CUDA
int CountFeatureSplitsInModel(const std::string& model_str, int target_feat) {
  std::istringstream iss(model_str);
  std::string line;
  int count = 0;
  const std::string prefix = "split_feature=";
  while (std::getline(iss, line)) {
    if (line.compare(0, prefix.size(), prefix) == 0) {
      std::istringstream ls(line.substr(prefix.size()));
      int f = -1;
      while (ls >> f) {
        if (f == target_feat) {
          ++count;
        }
      }
    }
  }
  return count;
}
#endif  // USE_CUDA

}  // namespace

TEST(ObliviousCEGBMath, BitsetCoupledAndLazyAccounting) {
  Config cfg;
  cfg.device_type = "cpu";
  cfg.cegb_tradeoff = 2.0;
  cfg.cegb_penalty_split = 0.25;
  cfg.cegb_penalty_feature_coupled = {10.0, 0.0, 5.0, 1.0};
  cfg.cegb_penalty_feature_lazy = {0.5, 1.0, 0.0, 0.2};

  std::vector<float> y;
  auto ds = MakeSyntheticDataset(100, 4, cfg, &y);

  ObliviousCEGBState st;
  ASSERT_TRUE(ObliviousCEGBState::IsEnabled(&cfg));
  st.Configure(&cfg, ds.get(), /*preserve_history=*/false);
  ASSERT_TRUE(st.IsActive());
  ASSERT_TRUE(st.HasLazy());

  // Tree 1 on subset [0..39] (40 rows):
  std::vector<int32_t> bag1(40);
  for (int i = 0; i < 40; ++i) bag1[static_cast<size_t>(i)] = i;
  st.BeginTree(bag1.data(), 40);
  // feat 0: tradeoff * (split*40 + coupled + lazy*40) = 2 * (10 + 10 + 20) = 80
  EXPECT_NEAR(st.PenaltyForFeature(0), 80.0, 1e-12);
  // feat 1: 2 * (10 + 0 + 40) = 100
  EXPECT_NEAR(st.PenaltyForFeature(1), 100.0, 1e-12);
  // feat 2: 2 * (10 + 5 + 0) = 30
  EXPECT_NEAR(st.PenaltyForFeature(2), 30.0, 1e-12);

  // Select feat 0 at level 0 of tree 1 -> same tree subsequent level only pays split penalty (2 * 10 = 20).
  st.OnSplitSelected(0, bag1.data(), 40);
  EXPECT_NEAR(st.PenaltyForFeature(0), 20.0, 1e-12);

  // Select feat 2 (which currently has lazy=0.0) on bag1 -> rows [0..39] are still recorded!
  st.OnSplitSelected(2, bag1.data(), 40);

  // Tree 2 on overlapping subset [20..69] (50 rows, 20 already used feat 0, 30 unused):
  std::vector<int32_t> bag2(50);
  for (int i = 0; i < 50; ++i) bag2[static_cast<size_t>(i)] = 20 + i;
  st.BeginTree(bag2.data(), 50);
  // feat 0: coupled already paid -> 2 * (0.25*50 + 0 + 0.5*30) = 2 * (12.5 + 15) = 55
  EXPECT_NEAR(st.PenaltyForFeature(0), 55.0, 1e-12);
  // feat 1: still unused -> 2 * (0.25*50 + 0 + 1.0*50) = 125
  EXPECT_NEAR(st.PenaltyForFeature(1), 125.0, 1e-12);

  // Snapshot / restore round-trip preserves exact history.
  const auto snap = st.SaveSnapshot();
  st.ClearHistory();
  st.BeginTree(bag2.data(), 50);
  // After ClearHistory, feat 0 is charged coupled + all 50 rows again: 2 * (12.5 + 10 + 25) = 95
  EXPECT_NEAR(st.PenaltyForFeature(0), 95.0, 1e-12);
  st.RestoreSnapshot(snap);
  st.BeginTree(bag2.data(), 50);
  EXPECT_NEAR(st.PenaltyForFeature(0), 55.0, 1e-12);

  // Reset config: toggle feat 0 lazy -> 0.0 -> 0.5, and enable feat 2 lazy (0.0 -> 1.0):
  // both feat 0 and feat 2 must retain their exact bag1 usage history!
  Config cfg_zero = cfg;
  cfg_zero.cegb_penalty_feature_lazy = {0.0, 0.0, 0.0, 0.0};
  st.Configure(&cfg_zero, ds.get(), /*preserve_history=*/true);

  Config cfg_re = cfg;
  cfg_re.cegb_penalty_feature_lazy = {0.5, 1.0, 1.0, 0.2};
  st.Configure(&cfg_re, ds.get(), /*preserve_history=*/true);
  st.BeginTree(bag2.data(), 50);
  EXPECT_NEAR(st.PenaltyForFeature(0), 55.0, 1e-12);
  // feat 2 already used on [0..39], so on [20..69] only 30 rows are unused, and coupled already paid:
  // 2 * (0.25*50 + 0 + 1.0*30) = 85
  EXPECT_NEAR(st.PenaltyForFeature(2), 85.0, 1e-12);

  // Zero tradeoff short-circuits IsEnabled & PenaltyForFeature cleanly (even with huge finite penalty).
  Config cfg_t0 = cfg;
  cfg_t0.cegb_tradeoff = 0.0;
  cfg_t0.cegb_penalty_feature_lazy = {1e308, 1e308, 1e308, 1e308};
  EXPECT_FALSE(ObliviousCEGBState::IsEnabled(&cfg_t0));
  st.Configure(&cfg_t0, ds.get(), /*preserve_history=*/true);
  st.BeginTree(bag2.data(), 50);
  EXPECT_DOUBLE_EQ(st.PenaltyForFeature(0), 0.0);

  // SyncUsedFeatures with reset_existing=true resets coupled history to exact list.
  st.Configure(&cfg, ds.get(), /*preserve_history=*/true);
  st.SyncUsedFeatures({3}, /*reset_existing=*/true);
  st.BeginTree(bag2.data(), 50);
  // feat 0 coupled restored (+20), lazy still 30 unused -> 55 + 20 = 75
  EXPECT_NEAR(st.PenaltyForFeature(0), 75.0, 1e-12);
}

#ifdef USE_CUDA
TEST(CUDAObliviousCEGB, ParityAndAliases) {
  auto run_train = [](const std::string& device_type,
                      const std::string& first_use,
                      const std::string& per_obj,
                      const std::string& coeff,
                      std::vector<double>* out_preds,
                      std::string* out_model) {
    std::unordered_map<std::string, std::string> params = {
        {"objective", "regression"},
        {"device_type", device_type},
        {"tree_growth", "oblivious"},
        {"quant_mode", "none"},
        {"cuda_plan", "auto,nonquant_deterministic:on"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "5"},
        {"learning_rate", "0.15"},
        {"num_threads", "1"},
        {"verbosity", "-1"},
        {"seed", "7"},
        {"penalties_coefficient", coeff},
        {"first_feature_use_penalties", first_use},
        {"per_object_feature_penalties", per_obj},
        {"cegb_penalty_split", "0.01"},
    };
    ParameterAlias::KeyAliasTransform(&params);
    Config cfg;
    cfg.Set(params);

    std::vector<float> y;
    auto ds = MakeSyntheticDataset(400, 4, cfg, &y);

    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
    obj->Init(ds->metadata(), ds->num_data());
    std::vector<const Metric*> metrics;

    std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type, cfg.num_gpu));
    boosting->Init(&cfg, ds.get(), obj.get(), metrics);
    for (int it = 0; it < 6; ++it) {
      boosting->TrainOneIter(nullptr, nullptr);
    }

    *out_model = boosting->SaveModelToString(0, -1, 0);
    out_preds->resize(static_cast<size_t>(ds->num_data()), 0.0);
    for (int i = 0; i < ds->num_data(); ++i) {
      std::vector<double> row(4);
      for (int f = 0; f < 4; ++f) {
        row[static_cast<size_t>(f)] = static_cast<double>(i % 7 - 3) * 0.1 * (f + 1);
      }
      boosting->PredictRaw(row.data(), out_preds->data() + i, nullptr);
    }
  };

  // Suppress feature 0 heavily with first_feature_use_penalties; verify exact CPU/CUDA parity
  // and that feature 0 is never chosen while baseline chooses feature 0.
  std::vector<double> base_cpu, pen_cpu, pen_cuda;
  std::string base_model, cpu_model, cuda_model;
  run_train("cpu", "0,0,0,0", "0,0,0,0", "1.0", &base_cpu, &base_model);
  run_train("cpu", "100000,0,0,0", "0,0.02,0.01,0", "1.0", &pen_cpu, &cpu_model);
  run_train("cuda", "100000,0,0,0", "0,0.02,0.01,0", "1.0", &pen_cuda, &cuda_model);

  EXPECT_GT(CountFeatureSplitsInModel(base_model, 0), 0);
  EXPECT_EQ(CountFeatureSplitsInModel(cpu_model, 0), 0);
  EXPECT_EQ(CountFeatureSplitsInModel(cuda_model, 0), 0);

  ASSERT_EQ(pen_cpu.size(), pen_cuda.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < pen_cpu.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(pen_cpu[i] - pen_cuda[i]));
  }
  EXPECT_LT(max_diff, 1e-10) << "CPU vs CUDA oblivious CEGB parity mismatch";
}
#endif  // USE_CUDA
