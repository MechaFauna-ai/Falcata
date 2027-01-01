/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#ifdef USE_CUDA

#include <cuda_runtime.h>

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/meta.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../../src/treelearner/cuda/cuda_ensemble_trainer.hpp"

namespace {

using Falcata::Config;
using Falcata::CUDAEnsembleTrainer;
using Falcata::Dataset;
using Falcata::DatasetLoader;
using Falcata::EnsembleEarlyStoppingMode;
using Falcata::EnsembleMemberSpec;
using Falcata::EnsembleTrainResult;
using Falcata::EnsembleValidMetricKind;
using MultiGPUValidMeanBarrier = CUDAEnsembleTrainer::MultiGPUValidMeanBarrier;
using MultiGPUValidMeanBarrierAborted = CUDAEnsembleTrainer::MultiGPUValidMeanBarrierAborted;
using MultiGPUValidMeanStep = CUDAEnsembleTrainer::MultiGPUValidMeanStep;
using Falcata::RowMultPolicy;
using Falcata::data_size_t;
using Falcata::label_t;

TEST(CUDAEnsembleMultiGPU, EmptyMemberDeviceMeansCardZero) {
  // an ensemble on card 1 cannot be set up on a one-card machine, so the check is called by itself
  std::vector<EnsembleMemberSpec> members(1);
  members[0].param_overrides = "gpu_device_id=";
  EXPECT_THROW(CUDAEnsembleTrainer::ValidateSingleGPUMemberDevices(members, 1), std::runtime_error);
  EXPECT_NO_THROW(CUDAEnsembleTrainer::ValidateSingleGPUMemberDevices(members, 0));
}

TEST(CUDAEnsembleMultiGPU, ResolveGPUListAndLPTSharding) {
  // Explicit list filtering & deduplication.
  EXPECT_EQ(CUDAEnsembleTrainer::ResolveGPUList(4, "2,0,2,9,-1", -1, 4), (std::vector<int>{2, 0}));
  // Truncated to num_gpu when list is longer.
  EXPECT_EQ(CUDAEnsembleTrainer::ResolveGPUList(2, "3,1,0", -1, 4), (std::vector<int>{3, 1}));
  // Fallback from num_gpu + default_gpu_id.
  EXPECT_EQ(CUDAEnsembleTrainer::ResolveGPUList(1, "", 2, 4), (std::vector<int>{2}));
  EXPECT_EQ(CUDAEnsembleTrainer::ResolveGPUList(3, "", 2, 4), (std::vector<int>{0, 1, 2}));
  // Clamped to available device count.
  EXPECT_EQ(CUDAEnsembleTrainer::ResolveGPUList(8, "", -1, 2), (std::vector<int>{0, 1}));

  // LPT cost-balanced sharding: two expensive (127-leaf) members should land on separate GPUs.
  std::vector<EnsembleMemberSpec> members(4);
  members[0].param_overrides = "num_leaves=15";
  members[1].param_overrides = "num_leaves=127";
  members[2].param_overrides = "num_leaves=15";
  members[3].param_overrides = "num_leaves=127";
  const auto shards = CUDAEnsembleTrainer::PlanMultiGPUShards(members, "device_type=cuda", 100, 2);
  ASSERT_EQ(shards.size(), 2u);
  EXPECT_EQ(shards[0], (std::vector<int>{0, 1}));
  EXPECT_EQ(shards[1], (std::vector<int>{2, 3}));
}

TEST(CUDAEnsembleMultiGPU, ValidMeanBarrierDeterministicOrderAndAbortNoHang) {
  // 1. Exact member-order reduction matches Codex repro: [1, 1e-16, 1e-16, 1e-16] vs [1, 0, 0, 0].
  {
    MultiGPUValidMeanBarrier barrier(/*num_shards=*/2, /*total_members=*/4,
                                     /*early_stopping_rounds=*/1, /*higher_better=*/false,
                                     /*min_delta=*/0.0);
    const std::vector<int> s0_ids = {0, 2};
    const std::vector<int> s1_ids = {1, 3};
    const std::vector<uint8_t> ones = {1, 1};
    // Round 1: fold metrics = [1, 1e-16, 1e-16, 1e-16] -> sequential sum in member order == 1.0.
    // Round 2: fold metrics = [1, 0, 0, 0] -> sequential sum == 1.0 -> NOT strictly better -> stops at iter 2!
    std::vector<MultiGPUValidMeanStep> r1(2), r2(2);
    auto run_shard = [&](int s, const std::vector<int>& ids, const std::vector<double>& v1,
                         const std::vector<double>& v2) {
      bool any_dl = false;
      EXPECT_FALSE(barrier.PreStep(false, false, &any_dl));
      r1[s] = barrier.Exchange(1, ids, v1, ones, ones);
      EXPECT_FALSE(barrier.PreStep(false, false, &any_dl));
      r2[s] = barrier.Exchange(2, ids, v2, ones, ones);
    };
    std::thread t0(run_shard, 0, s0_ids, std::vector<double>{1.0, 1e-16}, std::vector<double>{1.0, 0.0});
    std::thread t1(run_shard, 1, s1_ids, std::vector<double>{1e-16, 1e-16}, std::vector<double>{0.0, 0.0});
    t0.join();
    t1.join();
    EXPECT_TRUE(r1[0].is_new_best);
    EXPECT_EQ(r1[0].global_best_iter, 1);
    EXPECT_FALSE(r2[0].is_new_best);
    EXPECT_TRUE(r2[0].should_stop);
    EXPECT_EQ(r2[0].global_best_iter, 1);
  }

  // 2. Abort wakes parked waiters deterministically with MultiGPUValidMeanBarrierAborted.
  {
    MultiGPUValidMeanBarrier barrier(/*num_shards=*/3, /*total_members=*/3,
                                     /*early_stopping_rounds=*/2, /*higher_better=*/false,
                                     /*min_delta=*/0.0);
    int caught_aborts = 0;
    std::mutex mu;
    std::vector<std::thread> waiters;
    for (int g = 0; g < 2; ++g) {
      waiters.emplace_back([&]() {
        try {
          barrier.PreStep(false, false);
        } catch (const MultiGPUValidMeanBarrierAborted&) {
          std::lock_guard<std::mutex> lk(mu);
          ++caught_aborts;
        }
      });
    }
    while (barrier.arrived_count_for_test() < 2) {
      std::this_thread::yield();
    }
    barrier.Abort();
    for (auto& th : waiters) th.join();
    EXPECT_EQ(caught_aborts, 2);
  }
}

TEST(CUDAEnsembleMultiGPU, TwoShardParityVsSingleGPU) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    GTEST_SKIP() << "No CUDA device available on this host";
  }

  constexpr int kNumRows = 1024;
  constexpr int kNumFeatures = 12;
  constexpr int kNumFolds = 4;
  std::mt19937 rng(2026);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<std::vector<double>> cols(kNumFeatures, std::vector<double>(kNumRows));
  for (int f = 0; f < kNumFeatures; ++f) {
    for (int i = 0; i < kNumRows; ++i) {
      cols[f][i] = norm_dist(rng);
    }
  }

  auto build_dataset = [&](const std::vector<label_t>& labels) {
    Config cfg;
    auto pm = Config::Str2Map("device_type=cuda max_bin=63 min_data_in_bin=2 verbose=-1");
    cfg.Set(pm);
    DatasetLoader loader(cfg, nullptr, 1, nullptr);
    std::vector<std::vector<double>> sample_vals(kNumFeatures);
    std::vector<std::vector<int>> sample_idxs(kNumFeatures);
    std::vector<double*> sample_ptrs(kNumFeatures);
    std::vector<int*> sample_idx_ptrs(kNumFeatures);
    std::vector<int> sample_cnts(kNumFeatures, kNumRows);
    for (int f = 0; f < kNumFeatures; ++f) {
      sample_vals[f] = cols[f];
      sample_idxs[f].resize(kNumRows);
      for (int i = 0; i < kNumRows; ++i) sample_idxs[f][i] = i;
      sample_ptrs[f] = sample_vals[f].data();
      sample_idx_ptrs[f] = sample_idxs[f].data();
    }
    std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
        sample_ptrs.data(), sample_idx_ptrs.data(), kNumFeatures,
        sample_cnts.data(), static_cast<size_t>(kNumRows), kNumRows, kNumRows, false));
    for (int i = 0; i < kNumRows; ++i) {
      for (int f = 0; f < kNumFeatures; ++f) {
        ds->PushOneValue(0, i, f, cols[f][i]);
      }
    }
    ds->FinishLoad();
    ds->SetFloatField("label", labels.data(), kNumRows);
    return ds;
  };

  std::vector<uint8_t> fold_ids(kNumRows);
  for (int i = 0; i < kNumRows; ++i) {
    fold_ids[i] = static_cast<uint8_t>(i % kNumFolds);
  }

  // Regression parity: 4 folds with lockstep mean ES + heterogeneous feature masks (tests global shared_feature_sampling).
  {
    std::vector<label_t> y(kNumRows);
    for (int i = 0; i < kNumRows; ++i) {
      y[i] = static_cast<label_t>(1.5 * cols[0][i] - 0.9 * cols[1][i] + 0.4 * cols[2][i] + 0.1 * norm_dist(rng));
    }
    auto ds = build_dataset(y);
    std::vector<EnsembleMemberSpec> specs(kNumFolds);
    for (int k = 0; k < kNumFolds; ++k) {
      specs[k].row_policy = RowMultPolicy::kFoldMask;
      specs[k].fold_id = k;
      specs[k].member_seed = static_cast<uint32_t>(100 + k);
      specs[k].allowed_features.assign(kNumFeatures, 0);
      for (int f = 0; f < 3; ++f) specs[k].allowed_features[f] = 1;
      for (int f = (k % 2 == 0 ? 3 : 6); f < (k % 2 == 0 ? 6 : 9); ++f) specs[k].allowed_features[f] = 1;
    }
    const std::string base_params =
        "objective=regression device_type=cuda max_depth=4 num_leaves=15 learning_rate=0.1 "
        "feature_fraction=0.7 deterministic=true seed=42 verbose=-1";

    CUDAEnsembleTrainer single(ds.get(), base_params, specs, fold_ids.data(), nullptr, true, nullptr);
    EnsembleTrainResult r1 = single.Train(25, 6, EnsembleEarlyStoppingMode::kMeanAcrossFolds,
                                          true, false, EnsembleValidMetricKind::kRMSE, 1, true, 0.0);

    EnsembleTrainResult r2 = CUDAEnsembleTrainer::TrainMultiGPUOnDevices(
        ds.get(), base_params, specs, fold_ids.data(), nullptr, true, nullptr,
        25, 6, EnsembleEarlyStoppingMode::kMeanAcrossFolds,
        true, false, EnsembleValidMetricKind::kRMSE, 1, true, 0.0, {0, 0});

    EXPECT_EQ(r1.stats.shared_feature_sampling, r2.stats.shared_feature_sampling);
    EXPECT_FALSE(r2.stats.shared_feature_sampling);
    EXPECT_EQ(r1.global_best_iteration, r2.global_best_iteration);
    EXPECT_EQ(r1.best_iterations, r2.best_iterations);
    ASSERT_EQ(r1.valid_metrics.size(), r2.valid_metrics.size());
    for (size_t i = 0; i < r1.valid_metrics.size(); ++i) {
      EXPECT_NEAR(r1.valid_metrics[i], r2.valid_metrics[i], 1e-10);
    }
    ASSERT_EQ(r1.oof_predictions.size(), r2.oof_predictions.size());
    for (size_t i = 0; i < r1.oof_predictions.size(); ++i) {
      EXPECT_NEAR(r1.oof_predictions[i], r2.oof_predictions[i], 1e-10);
    }
    ASSERT_EQ(r1.member_train_priors.size(), r2.member_train_priors.size());
    for (size_t k = 0; k < r1.member_train_priors.size(); ++k) {
      EXPECT_NEAR(r1.member_train_priors[k], r2.member_train_priors[k], 1e-12);
      EXPECT_EQ(r1.models[k]->NumberOfTotalModel(), r2.models[k]->NumberOfTotalModel());
    }
  }

  // Binary parity + duplicate fold_id ownership order: folds [0, 1, 1, 2] across 2 shards.
  {
    std::vector<label_t> y(kNumRows);
    for (int i = 0; i < kNumRows; ++i) {
      const double p = 1.0 / (1.0 + std::exp(-(1.2 * cols[0][i] - 0.8 * cols[1][i])));
      y[i] = (p > 0.5) ? 1.0f : 0.0f;
    }
    auto ds = build_dataset(y);
    std::vector<EnsembleMemberSpec> specs(4);
    const int fids[4] = {0, 1, 1, 2};
    for (int k = 0; k < 4; ++k) {
      specs[k].row_policy = RowMultPolicy::kFoldMask;
      specs[k].fold_id = fids[k];
      specs[k].member_seed = static_cast<uint32_t>(200 + k);
    }
    const std::string base_params =
        "objective=binary device_type=cuda max_depth=4 num_leaves=15 learning_rate=0.1 "
        "deterministic=true seed=7 verbose=-1";

    CUDAEnsembleTrainer single(ds.get(), base_params, specs, fold_ids.data(), nullptr, false, nullptr);
    EnsembleTrainResult r1 = single.Train(20, 5, EnsembleEarlyStoppingMode::kMeanAcrossFolds,
                                          true, false, EnsembleValidMetricKind::kBinaryLogloss, 1, true, 0.0);

    EnsembleTrainResult r2 = CUDAEnsembleTrainer::TrainMultiGPUOnDevices(
        ds.get(), base_params, specs, fold_ids.data(), nullptr, false, nullptr,
        20, 5, EnsembleEarlyStoppingMode::kMeanAcrossFolds,
        true, false, EnsembleValidMetricKind::kBinaryLogloss, 1, true, 0.0, {0, 0});

    EXPECT_EQ(r1.global_best_iteration, r2.global_best_iteration);
    EXPECT_EQ(r1.best_iterations, r2.best_iterations);
    ASSERT_EQ(r1.valid_metrics.size(), r2.valid_metrics.size());
    for (size_t i = 0; i < r1.valid_metrics.size(); ++i) {
      EXPECT_NEAR(r1.valid_metrics[i], r2.valid_metrics[i], 1e-10);
    }
    ASSERT_EQ(r1.oof_predictions.size(), r2.oof_predictions.size());
    for (size_t i = 0; i < r1.oof_predictions.size(); ++i) {
      if (std::isnan(r1.oof_predictions[i])) {
        EXPECT_TRUE(std::isnan(r2.oof_predictions[i]));
      } else {
        EXPECT_NEAR(r1.oof_predictions[i], r2.oof_predictions[i], 1e-10);
      }
    }
  }
}

}  // namespace

#endif  // USE_CUDA
