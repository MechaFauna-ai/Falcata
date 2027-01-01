/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/deadline_clock.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include "../../src/io/neural_tabular.hpp"
#ifdef USE_CUDA
#include "../../src/treelearner/cuda/cuda_ensemble_trainer.hpp"
#endif

namespace {

using SteadyTP = std::chrono::steady_clock::time_point;

struct StepClockState {
  SteadyTP base{};
  std::atomic<int64_t> calls{0};
  int64_t expire_after_calls = 0;
  double jump_sec = 100.0;
  // Optional second threshold for mixed Phase-1 / Phase-2 tests.
  int64_t second_expire_after_calls = -1;
  double second_jump_sec = 100.0;
};

StepClockState g_clock;

SteadyTP StepClockNow() {
  const int64_t idx = g_clock.calls.fetch_add(1, std::memory_order_relaxed);
  double offset_s = 0.0;
  if (g_clock.second_expire_after_calls >= 0 && idx > g_clock.second_expire_after_calls) {
    offset_s = g_clock.second_jump_sec;
  } else if (idx > g_clock.expire_after_calls) {
    offset_s = g_clock.jump_sec;
  }
  return g_clock.base +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(offset_s));
}

void ResetStepClock(int64_t expire_after_calls,
                    double jump_sec = 100.0,
                    int64_t second_expire_after_calls = -1,
                    double second_jump_sec = 100.0) {
  g_clock.base = SteadyTP{std::chrono::seconds{1000}};
  g_clock.calls.store(0, std::memory_order_relaxed);
  g_clock.expire_after_calls = expire_after_calls;
  g_clock.jump_sec = jump_sec;
  g_clock.second_expire_after_calls = second_expire_after_calls;
  g_clock.second_jump_sec = second_jump_sec;
}

int64_t StepClockCalls() {
  return g_clock.calls.load(std::memory_order_relaxed);
}

struct SyntheticData {
  int32_t rows = 120;
  int32_t cols = 6;
  std::vector<float> X;
  std::vector<float> y_bin;
  std::vector<float> y_mc;
  std::vector<double> y_bin_d;
};

SyntheticData MakeSyntheticData(int32_t rows = 120, int32_t cols = 6) {
  SyntheticData d;
  d.rows = rows;
  d.cols = cols;
  d.X.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  d.y_bin.resize(static_cast<size_t>(rows));
  d.y_mc.resize(static_cast<size_t>(rows));
  d.y_bin_d.resize(static_cast<size_t>(rows));
  for (int32_t i = 0; i < rows; ++i) {
    for (int32_t j = 0; j < cols; ++j) {
      d.X[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
          std::sin(0.17f * static_cast<float>(i + 1) + 0.61f * static_cast<float>(j + 1));
    }
    const float x0 = d.X[static_cast<size_t>(i) * static_cast<size_t>(cols)];
    const float x1 = d.X[static_cast<size_t>(i) * static_cast<size_t>(cols) + 1];
    d.y_bin[static_cast<size_t>(i)] = (x0 - 0.5f * x1 > 0.0f) ? 1.0f : 0.0f;
    d.y_bin_d[static_cast<size_t>(i)] = static_cast<double>(d.y_bin[static_cast<size_t>(i)]);
    if (x0 > 0.35f) {
      d.y_mc[static_cast<size_t>(i)] = 0.0f;
    } else if (x1 > 0.0f) {
      d.y_mc[static_cast<size_t>(i)] = 1.0f;
    } else {
      d.y_mc[static_cast<size_t>(i)] = 2.0f;
    }
  }
  return d;
}

DatasetHandle MakeDataset(const SyntheticData& d, const std::vector<float>& y, const char* params) {
  DatasetHandle ds = nullptr;
  const int create_ret =
      FLC_DatasetCreateFromMat(d.X.data(), C_API_DTYPE_FLOAT32, d.rows, d.cols, 1, params, nullptr, &ds);
  EXPECT_EQ(create_ret, 0);
  if (create_ret != 0 || ds == nullptr) {
    return nullptr;
  }
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), d.rows, C_API_DTYPE_FLOAT32), 0);
  return ds;
}

#ifdef USE_CUDA
bool HasUsableCUDADeviceForTest() {
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}
#endif

void ExpectBoosterPredictFinite(BoosterHandle bst, const SyntheticData& d, int64_t expected_cols = 1) {
  int64_t out_len = 0;
  std::vector<double> preds(static_cast<size_t>(16 * expected_cols), 0.0);
  ASSERT_EQ(FLC_BoosterPredictForMat(
                bst, d.X.data(), C_API_DTYPE_FLOAT32, 16, d.cols, 1, C_API_PREDICT_NORMAL, 0, -1,
                "num_threads=1", &out_len, preds.data()),
            0);
  ASSERT_EQ(out_len, 16 * expected_cols);
  for (double v : preds) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

void RunCpuEnsembleExactRounds(const char* growth_params) {
  const auto d = MakeSyntheticData();
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cpu verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 4;
  constexpr int kMaxIters = 120;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kMembers);
  }
  const char* ovs[kMembers] = {"seed=1", "seed=2", "seed=3", "seed=4"};
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy, kFoldPolicy, kFoldPolicy, kFoldPolicy};
  int m_fids[kMembers] = {0, 1, 2, 3};
  double rparams[kMembers] = {1.0, 1.0, 1.0, 1.0};
  int rstoch[kMembers] = {1, 1, 1, 1};
  uint32_t seeds[kMembers] = {10, 11, 12, 13};
  int miters[kMembers] = {-1, -1, -1, -1};
  int oof_grps[kMembers] = {0, 0, 0, 0};

  const std::string base_params =
      std::string("objective=binary device_type=cpu learning_rate=0.05 min_data_in_leaf=5 verbose=-1 num_threads=1 ") +
      growth_params;

  for (int k : {0, 1, 3, 17}) {
    SCOPED_TRACE(::testing::Message() << "growth=" << growth_params << " k=" << k);
    ResetStepClock(static_cast<int64_t>(k) * (1 + kMembers));
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int best_iters[kMembers] = {};
    int global_best = 0;
    int completed = -1;
    int tl_hit = -1;
    std::vector<double> valid_metrics(static_cast<size_t>(kMaxIters) * kMembers, -999.0);
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);

    ASSERT_EQ(FLC_EnsembleTrainCPUEx3(
                  ds, base_params.c_str(), kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                  boosters, best_iters, &global_best, &completed, valid_metrics.data(), oof.data(),
                  static_cast<int64_t>(oof.size()), nullptr, nullptr, nullptr, &tl_hit),
              0);

    EXPECT_EQ(tl_hit, 1);
    EXPECT_EQ(completed, k);
    for (int m = 0; m < kMembers; ++m) {
      ASSERT_NE(boosters[m], nullptr);
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      EXPECT_EQ(n_iter, k);
      EXPECT_EQ(best_iters[m], 0);
      for (int32_t i = 0; i < d.rows; ++i) {
        if (static_cast<int>(fold_ids[static_cast<size_t>(i)]) == m) {
          if (k == 0) {
            EXPECT_TRUE(std::isnan(oof[static_cast<size_t>(i)]));
          } else {
            EXPECT_TRUE(std::isfinite(oof[static_cast<size_t>(i)]));
          }
        }
      }
      ExpectBoosterPredictFinite(boosters[m], d);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
  }

  // Mid-round expiry: round 3 stops before member 2 (members 0,1 get 3 rounds; 2,3 get 2 rounds).
  {
    constexpr int kRound = 3;
    constexpr int kStopBeforeMember = 2;
    const int64_t expire_after = static_cast<int64_t>(kRound - 1) * (1 + kMembers) + 1 + kStopBeforeMember;
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int best_iters[kMembers] = {};
    int global_best = 0;
    int completed = -1;
    int tl_hit = -1;
    std::vector<double> valid_metrics(static_cast<size_t>(kMaxIters) * kMembers, -999.0);
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);

    ASSERT_EQ(FLC_EnsembleTrainCPUEx3(
                  ds, base_params.c_str(), kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                  boosters, best_iters, &global_best, &completed, valid_metrics.data(), oof.data(),
                  static_cast<int64_t>(oof.size()), nullptr, nullptr, nullptr, &tl_hit),
              0);

    EXPECT_EQ(tl_hit, 1);
    EXPECT_EQ(completed, kRound);
    for (int m = 0; m < kMembers; ++m) {
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      EXPECT_EQ(n_iter, (m < kStopBeforeMember) ? kRound : (kRound - 1));
      const double vm = valid_metrics[static_cast<size_t>(kRound - 1) * kMembers + static_cast<size_t>(m)];
      if (m < kStopBeforeMember) {
        EXPECT_TRUE(std::isfinite(vm));
      } else {
        EXPECT_TRUE(std::isnan(vm));
      }
      ExpectBoosterPredictFinite(boosters[m], d);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

}  // namespace

TEST(TimeLimitClock, EnsembleCPULearnerLeafWiseExactRounds) {
  RunCpuEnsembleExactRounds("tree_growth=leaf_wise num_leaves=15");
}

TEST(TimeLimitClock, EnsembleCPULearnerObliviousExactRounds) {
  RunCpuEnsembleExactRounds("tree_growth=oblivious max_depth=4");
}

TEST(TimeLimitClock, FoldMembersCPUMulticlassExactRounds) {
  const auto d = MakeSyntheticData(150, 6);
  DatasetHandle ds = MakeDataset(d, d.y_mc, "device_type=cpu verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 3;
  constexpr int kClasses = 3;
  constexpr int kMaxIters = 120;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kMembers);
  }
  const char* ovs[kMembers] = {"seed=1", "seed=2", "seed=3"};
  int m_fids[kMembers] = {0, 1, 2};
  int miters[kMembers] = {kMaxIters, kMaxIters, kMaxIters};
  int oof_grps[kMembers] = {0, 0, 0};
  const char* base_params =
      "objective=multiclass num_class=3 device_type=cpu num_leaves=15 learning_rate=0.05 "
      "min_data_in_leaf=5 verbose=-1 num_threads=1";

  for (int k : {0, 1, 3, 17}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    // Init is call 0; member 0 entry check is call 1; member 0 iters 1..k are calls 2..1+k.
    const int64_t expire_after = (k == 0) ? 0 : (1 + k);
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int best_iters[kMembers] = {};
    int64_t total_trees = -1;
    double train_ms = 0.0;
    int tl_hit = -1;
    std::vector<double> oof(static_cast<size_t>(d.rows) * kClasses, 0.0);

    ASSERT_EQ(FLC_EnsembleTrainFoldMembersEx2(
                  ds, base_params, kMembers, ovs, m_fids, miters, nullptr, nullptr, 0, oof_grps, 1,
                  fold_ids.data(), d.rows, kMaxIters, 0, 1,
                  nullptr, 0, 0, 0, 1, nullptr, 0, 0, -1, 0, nullptr, -1, 0, 1, 0, 0, 0,
                  9.0, boosters, best_iters, oof.data(), static_cast<int64_t>(oof.size()),
                  &total_trees, &train_ms, &tl_hit),
              0);

    EXPECT_EQ(tl_hit, 1);
    EXPECT_EQ(total_trees, static_cast<int64_t>(k) * kClasses);

    for (int m = 0; m < kMembers; ++m) {
      ASSERT_NE(boosters[m], nullptr);
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      const int expected_iter = (m == 0) ? k : 0;
      EXPECT_EQ(n_iter, expected_iter);
      EXPECT_EQ(best_iters[m], expected_iter);
      for (int32_t i = 0; i < d.rows; ++i) {
        if (static_cast<int>(fold_ids[static_cast<size_t>(i)]) == m) {
          for (int c = 0; c < kClasses; ++c) {
            const double val = oof[static_cast<size_t>(i) * kClasses + static_cast<size_t>(c)];
            if (expected_iter == 0) {
              EXPECT_TRUE(std::isnan(val));
            } else {
              EXPECT_TRUE(std::isfinite(val));
            }
          }
        }
      }
      ExpectBoosterPredictFinite(boosters[m], d, kClasses);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
  }

  // Fair per-member slicing: expiring member 0's slice (+4s > 9/3s) without expiring the global
  // deadline (9s) stops member 0 after 2 rounds and still lets member 1 and 2 train.
  {
    ResetStepClock(/*expire_after_calls=*/1 + 2, /*jump_sec=*/4.0);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int best_iters[kMembers] = {};
    int64_t total_trees = -1;
    double train_ms = 0.0;
    int tl_hit = -1;
    std::vector<double> oof(static_cast<size_t>(d.rows) * kClasses, 0.0);

    ASSERT_EQ(FLC_EnsembleTrainFoldMembersEx2(
                  ds, base_params, kMembers, ovs, m_fids, miters, nullptr, nullptr, 0, oof_grps, 1,
                  fold_ids.data(), d.rows, kMaxIters, 0, 1,
                  nullptr, 0, 0, 0, 1, nullptr, 0, 0, -1, 0, nullptr, -1, 0, 1, 0, 0, 0,
                  9.0, boosters, best_iters, oof.data(), static_cast<int64_t>(oof.size()),
                  &total_trees, &train_ms, &tl_hit),
              0);

    EXPECT_EQ(tl_hit, 1);
    for (int m = 0; m < kMembers; ++m) {
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      if (m == 0) {
        EXPECT_EQ(n_iter, 2);
      } else {
        EXPECT_GT(n_iter, 0);
      }
      for (int32_t i = 0; i < d.rows; ++i) {
        if (static_cast<int>(fold_ids[static_cast<size_t>(i)]) == m) {
          for (int c = 0; c < kClasses; ++c) {
            EXPECT_TRUE(std::isfinite(oof[static_cast<size_t>(i) * kClasses + static_cast<size_t>(c)]));
          }
        }
      }
      ExpectBoosterPredictFinite(boosters[m], d, kClasses);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(TimeLimitClock, NeuralTabularCPUPerEpochExact) {
  const auto d = MakeSyntheticData(120, 6);
  constexpr int32_t kFolds = 3;
  std::vector<int32_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = i % kFolds;
  }

  Falcata::NeuralTabularTrainConfig cfg;
  cfg.task = 1;
  cfg.num_classes = 1;
  cfg.k_members = 2;
  cfg.hidden_dim = 16;
  cfg.max_epochs = 120;
  cfg.patience = 500;
  cfg.use_cuda = 0;
  cfg.num_threads = 1;
  cfg.time_limit_sec = 30.0;

  std::vector<double> oof_zero;
  for (int k : {0, 1, 3, 17}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    // Init is call 0. Fold 0 checks rem_s (1), rem_cpu (2), fold_deadline init (3), then 2 calls/epoch
    // (epoch start + batch 0, since n_tr=80 with batch_size=64 gives 2 batches).
    const int64_t expire_after = (k == 0) ? 0 : (3 + 2 * k);
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
    double cv_loss = 0.0;
    bool tl_hit = false;
    std::unique_ptr<Falcata::NeuralTabularModelData> model;
    Falcata::FitNeuralTabularCV(
        d.X.data(), d.rows, d.cols, nullptr, 0, d.y_bin_d.data(), fold_ids.data(),
        cfg, oof.data(), &cv_loss, &model, &tl_hit);

    EXPECT_TRUE(tl_hit);
    EXPECT_TRUE(std::isfinite(cv_loss));
    EXPECT_LE(model->folds[0].best_epoch, k);
    for (int32_t f = 1; f < kFolds; ++f) {
      EXPECT_EQ(model->folds[static_cast<size_t>(f)].best_epoch, 0);
    }
    const int64_t expected_calls = (k == 0) ? (1 + kFolds) : (1 + (3 + 2 * k + 1) + (kFolds - 1));
    EXPECT_EQ(StepClockCalls(), expected_calls);
    for (double v : oof) {
      EXPECT_TRUE(std::isfinite(v));
    }
    std::vector<double> preds(16, 0.0);
    Falcata::PredictNeuralTabular(*model, d.X.data(), 16, d.cols, nullptr, 0, 0, 1, 16, preds.data());
    for (double v : preds) {
      EXPECT_TRUE(std::isfinite(v));
    }
    if (k == 0) {
      oof_zero = oof;
    } else {
      bool any_changed = false;
      for (size_t i = 0; i < oof.size(); ++i) {
        if (oof[i] != oof_zero[i]) {
          any_changed = true;
          break;
        }
      }
      EXPECT_TRUE(any_changed);
    }
  }
}

#ifdef USE_CUDA

TEST(TimeLimitClock, EnsembleCUDALeafWiseSingleSlotExactRounds) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 1;
  constexpr int kMaxIters = 120;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 3);
  }
  const char* ovs[kMembers] = {"seed=1"};
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy};
  int m_fids[kMembers] = {0};
  double rparams[kMembers] = {1.0};
  int rstoch[kMembers] = {1};
  uint32_t seeds[kMembers] = {10};
  int miters[kMembers] = {-1};
  int oof_grps[kMembers] = {0};
  const char* base_params =
      "objective=binary device_type=cuda cuda_plan=auto,nonquant_deterministic:on "
      "tree_growth=leaf_wise num_leaves=15 learning_rate=0.05 min_data_in_leaf=5 verbose=-1";

  for (int k : {0, 1, 3, 17}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    // Init (0), seed-slot check (1), start_next_iter_on_slot checks for iters 1..k (2..1+k).
    const int64_t expire_after = (k == 0) ? 0 : (1 + k);
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int best_iters[kMembers] = {};
    int global_best = 0;
    int completed = -1;
    int stats_ints[7] = {};
    int tl_hit = -1;
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);

    ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                  ds, base_params, kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                  boosters, best_iters, &global_best, &completed, nullptr, oof.data(),
                  static_cast<int64_t>(oof.size()), nullptr, stats_ints, nullptr, &tl_hit),
              0);

    EXPECT_EQ(tl_hit, 1);
    EXPECT_EQ(stats_ints[1], 1);  // 1 slot allocated -> no batched multi-slot overshoot.
    int n_iter = -1;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[0], &n_iter), 0);
    EXPECT_EQ(n_iter, k);
    for (int32_t i = 0; i < d.rows; ++i) {
      if (fold_ids[static_cast<size_t>(i)] == 0) {
        if (k == 0) {
          EXPECT_TRUE(std::isnan(oof[static_cast<size_t>(i)]));
        } else {
          EXPECT_TRUE(std::isfinite(oof[static_cast<size_t>(i)]));
        }
      }
    }
    ExpectBoosterPredictFinite(boosters[0], d);
    ASSERT_EQ(FLC_BoosterFree(boosters[0]), 0);
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(TimeLimitClock, EnsembleCUDALeafWiseMultiSlotBatchBound) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 4;
  constexpr int kMaxIters = 120;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kMembers);
  }
  const char* ovs[kMembers] = {"seed=1", "seed=2", "seed=3", "seed=4"};
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy, kFoldPolicy, kFoldPolicy, kFoldPolicy};
  int m_fids[kMembers] = {0, 1, 2, 3};
  double rparams[kMembers] = {1.0, 1.0, 1.0, 1.0};
  int rstoch[kMembers] = {1, 1, 1, 1};
  uint32_t seeds[kMembers] = {10, 11, 12, 13};
  int miters[kMembers] = {-1, -1, -1, -1};
  int oof_grps[kMembers] = {0, 0, 0, 0};
  const char* base_params =
      "objective=binary device_type=cuda cuda_plan=auto,nonquant_deterministic:on "
      "tree_growth=leaf_wise num_leaves=15 learning_rate=0.05 min_data_in_leaf=5 verbose=-1";

  // Expired before seeding any slot: 0 total iterations across all members.
  {
    ResetStepClock(0);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int stats_ints[7] = {};
    int tl_hit = -1;
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
    ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                  ds, base_params, kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                  boosters, nullptr, nullptr, nullptr, nullptr, oof.data(),
                  static_cast<int64_t>(oof.size()), nullptr, stats_ints, nullptr, &tl_hit),
              0);
    EXPECT_EQ(tl_hit, 1);
    for (int m = 0; m < kMembers; ++m) {
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      EXPECT_EQ(n_iter, 0);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
    for (double v : oof) {
      EXPECT_TRUE(std::isnan(v));
    }
  }

  // Probe how many slots this GPU actually allocates for this workload (depends on free VRAM).
  int probe_slots = 0;
  {
    BoosterHandle boosters[kMembers] = {};
    int stats_ints[7] = {};
    int tl_hit = -1;
    ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                  ds, base_params, kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, 1, 0, 0, 0, 1, 2, 0.0,
                  boosters, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, stats_ints, nullptr, &tl_hit),
              0);
    probe_slots = stats_ints[1];
    ASSERT_GE(probe_slots, 1);
    ASSERT_LE(probe_slots, kMembers);
    for (int m = 0; m < kMembers; ++m) {
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
  }

  // Expired right after initial wave seeding: up to slots_allocated (batch size) in-flight
  // iterations complete, and no second round starts on any slot.
  {
    ResetStepClock(/*expire_after_calls=*/2 * probe_slots);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    BoosterHandle boosters[kMembers] = {};
    int stats_ints[7] = {};
    int tl_hit = -1;
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
    ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                  ds, base_params, kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                  nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                  fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                  boosters, nullptr, nullptr, nullptr, nullptr, oof.data(),
                  static_cast<int64_t>(oof.size()), nullptr, stats_ints, nullptr, &tl_hit),
              0);
    const int slots = stats_ints[1];
    EXPECT_GE(slots, 1);
    EXPECT_LE(slots, kMembers);
    EXPECT_EQ(tl_hit, 1);
    int total_iters = 0;
    int members_started = 0;
    for (int m = 0; m < kMembers; ++m) {
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
      if (n_iter > 0) {
        ++members_started;
      }
      if (slots == probe_slots) {
        EXPECT_LE(n_iter, 1);
      }
      total_iters += n_iter;
      for (int32_t i = 0; i < d.rows; ++i) {
        if (static_cast<int>(fold_ids[static_cast<size_t>(i)]) == m) {
          if (n_iter == 0) {
            EXPECT_TRUE(std::isnan(oof[static_cast<size_t>(i)]));
          } else {
            EXPECT_TRUE(std::isfinite(oof[static_cast<size_t>(i)]));
          }
        }
      }
      ExpectBoosterPredictFinite(boosters[m], d);
      ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
    }
    if (slots == probe_slots) {
      EXPECT_EQ(members_started, slots);
      EXPECT_EQ(total_iters, slots);
    } else {
      EXPECT_LT(total_iters, kMembers * kMaxIters);
    }
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

// Members of one fold share its out-of-fold rows. Those that the time limit kept from starting must not blank them.
TEST(TimeLimitClock, EnsembleCUDAUnstartedMembersKeepTheFoldsPredictions) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 64;
  constexpr int kFolds = 2;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kFolds);
  }
  std::vector<int> policies(kMembers, static_cast<int>(Falcata::RowMultPolicy::kFoldMask));
  std::vector<int> m_fids(kMembers), rstoch(kMembers, 1), miters(kMembers, -1), oof_grps(kMembers, 0);
  std::vector<const char*> ovs(kMembers, "");
  std::vector<double> rparams(kMembers, 1.0);
  std::vector<uint32_t> seeds(kMembers);
  for (int m = 0; m < kMembers; ++m) {
    m_fids[static_cast<size_t>(m)] = m % kFolds;
    seeds[static_cast<size_t>(m)] = static_cast<uint32_t>(10 + m);
  }
  const char* base_params =
      "objective=binary device_type=cuda cuda_plan=auto,nonquant_deterministic:on feature_fraction=0.5 "
      "tree_growth=leaf_wise num_leaves=15 learning_rate=0.05 min_data_in_leaf=5 verbose=-1";

  for (const int expire_after : {3, 12}) {
    SCOPED_TRACE(::testing::Message() << "expire_after=" << expire_after);
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);
    std::vector<BoosterHandle> boosters(kMembers, nullptr);
    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
    int stats_ints[7] = {};
    int tl_hit = -1;
    ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                  ds, base_params, kMembers, ovs.data(), policies.data(), m_fids.data(), rparams.data(),
                  rstoch.data(), seeds.data(), miters.data(), nullptr, oof_grps.data(), 1, nullptr, nullptr, nullptr,
                  nullptr, nullptr, fold_ids.data(), nullptr, nullptr, 0, 50, 0, 0, 1, 1, 2, 10.0, boosters.data(),
                  nullptr, nullptr, nullptr, nullptr, oof.data(), static_cast<int64_t>(oof.size()), nullptr,
                  stats_ints, nullptr, &tl_hit),
              0);
    EXPECT_EQ(tl_hit, 1);

    int last_started[kFolds] = {-1, -1};
    int unstarted = 0;
    for (int m = 0; m < kMembers; ++m) {
      int n_iter = -1;
      ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[static_cast<size_t>(m)], &n_iter), 0);
      if (n_iter > 0) {
        last_started[m % kFolds] = m;
      } else {
        ++unstarted;
      }
    }
    EXPECT_GT(unstarted, 0);
    EXPECT_GE(last_started[0], 0);
    for (int f = 0; f < kFolds; ++f) {
      if (last_started[f] < 0) {
        continue;
      }
      std::vector<double> raw(static_cast<size_t>(d.rows));
      int64_t out_len = 0;
      ASSERT_EQ(FLC_BoosterPredictForMat(boosters[static_cast<size_t>(last_started[f])], d.X.data(),
                                         C_API_DTYPE_FLOAT32, d.rows, d.cols, 1, C_API_PREDICT_RAW_SCORE, 0, -1,
                                         "num_threads=1", &out_len, raw.data()),
                0);
      for (int32_t i = f; i < d.rows; i += kFolds) {
        ASSERT_NEAR(oof[static_cast<size_t>(i)], raw[static_cast<size_t>(i)], 1e-5) << "row " << i;
      }
    }
    for (BoosterHandle booster : boosters) {
      ASSERT_EQ(FLC_BoosterFree(booster), 0);
    }
  }
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(TimeLimitClock, EnsembleCUDALockstepExactRounds) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);

  // Oblivious Phase-2 lockstep (binary) and multiclass lockstep both check DeadlineNow() once per round.
  struct Case {
    const char* name;
    const std::vector<float>* y;
    const char* params;
    int num_classes;
    int num_members;
    int metric_kind;
  };
  const Case cases[] = {
      {"oblivious", &d.y_bin,
       "objective=binary device_type=cuda cuda_plan=auto,nonquant_deterministic:on "
       "tree_growth=oblivious max_depth=4 learning_rate=0.05 min_data_in_leaf=5 verbose=-1",
       1, 1, 2},
      {"multiclass", &d.y_mc,
       "objective=multiclass num_class=3 device_type=cuda cuda_plan=auto,nonquant_deterministic:on "
       "tree_growth=leaf_wise num_leaves=15 learning_rate=0.05 min_data_in_leaf=5 verbose=-1",
       3, 3, 6},
  };

  for (const auto& tc : cases) {
    DatasetHandle ds = MakeDataset(d, *tc.y, "device_type=cuda verbose=-1");
    ASSERT_NE(ds, nullptr);
    constexpr int kMaxIters = 120;
    std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
    const int n_folds = (tc.num_members == 1) ? 3 : tc.num_members;
    for (int32_t i = 0; i < d.rows; ++i) {
      fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % n_folds);
    }
    std::vector<const char*> ovs(static_cast<size_t>(tc.num_members), "seed=1");
    const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
    std::vector<int> policies(static_cast<size_t>(tc.num_members), kFoldPolicy);
    std::vector<int> m_fids(static_cast<size_t>(tc.num_members));
    std::vector<double> rparams(static_cast<size_t>(tc.num_members), 1.0);
    std::vector<int> rstoch(static_cast<size_t>(tc.num_members), 1);
    std::vector<uint32_t> seeds(static_cast<size_t>(tc.num_members));
    std::vector<int> miters(static_cast<size_t>(tc.num_members), -1);
    std::vector<int> oof_grps(static_cast<size_t>(tc.num_members), 0);
    for (int m = 0; m < tc.num_members; ++m) {
      m_fids[static_cast<size_t>(m)] = m;
      seeds[static_cast<size_t>(m)] = static_cast<uint32_t>(10 + m);
    }

    for (int k : {0, 1, 3, 17}) {
      SCOPED_TRACE(::testing::Message() << "case=" << tc.name << " k=" << k);
      // Oblivious Phase-2 single-slot worker checks claim (call 1) then every iter (calls 2..1+k).
      // Multiclass lockstep checks once per round (calls 1..k).
      const bool is_ob = (tc.num_members == 1);
      const int64_t expire_after = (k == 0) ? 0 : (is_ob ? (1 + k) : k);
      ResetStepClock(expire_after);
      Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

      std::vector<BoosterHandle> boosters(static_cast<size_t>(tc.num_members), nullptr);
      int completed = -1;
      int tl_hit = -1;
      std::vector<double> oof(static_cast<size_t>(d.rows) * static_cast<size_t>(tc.num_classes), 0.0);
      ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                    ds, tc.params, tc.num_members, ovs.data(), policies.data(), m_fids.data(),
                    rparams.data(), rstoch.data(), seeds.data(), miters.data(),
                    nullptr, oof_grps.data(), 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                    fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, tc.metric_kind, 10.0,
                    boosters.data(), nullptr, nullptr, &completed, nullptr, oof.data(),
                    static_cast<int64_t>(oof.size()), nullptr, nullptr, nullptr, &tl_hit),
                0);
      EXPECT_EQ(tl_hit, 1);
      EXPECT_EQ(completed, k);
      for (int m = 0; m < tc.num_members; ++m) {
        int n_iter = -1;
        ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[static_cast<size_t>(m)], &n_iter), 0);
        EXPECT_EQ(n_iter, k);
        for (int32_t i = 0; i < d.rows; ++i) {
          if (static_cast<int>(fold_ids[static_cast<size_t>(i)]) == m) {
            for (int c = 0; c < tc.num_classes; ++c) {
              const double v = oof[static_cast<size_t>(i) * static_cast<size_t>(tc.num_classes) + static_cast<size_t>(c)];
              if (k == 0) {
                EXPECT_TRUE(std::isnan(v));
              } else {
                EXPECT_TRUE(std::isfinite(v));
              }
            }
          }
        }
        ExpectBoosterPredictFinite(boosters[static_cast<size_t>(m)], d, tc.num_classes);
        ASSERT_EQ(FLC_BoosterFree(boosters[static_cast<size_t>(m)]), 0);
      }
    }

    ASSERT_EQ(FLC_DatasetFree(ds), 0);
  }
}

TEST(TimeLimitClock, EnsembleCUDAMixedPhaseReserve) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);

  constexpr int kMembers = 2;
  constexpr int kMaxIters = 120;
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 2);
  }
  const char* ovs[kMembers] = {"tree_growth=leaf_wise num_leaves=15 seed=1", "tree_growth=oblivious max_depth=4 seed=2"};
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy, kFoldPolicy};
  int m_fids[kMembers] = {0, 1};
  double rparams[kMembers] = {1.0, 1.0};
  int rstoch[kMembers] = {1, 1};
  uint32_t seeds[kMembers] = {10, 11};
  int miters[kMembers] = {-1, -1};
  int oof_grps[kMembers] = {0, 0};
  const char* base_params =
      "objective=binary device_type=cuda cuda_plan=auto,nonquant_deterministic:on "
      "learning_rate=0.05 min_data_in_leaf=5 verbose=-1";

  // Jump to +9.0s (past Phase-1 85% = 8.5s, before global 10.0s) after Phase-1 seeds (1) and runs 2 rounds (2,3),
  // then Phase-2 claims (5) and runs 2 rounds (6,7) before jumping to +10.5s.
  ResetStepClock(/*expire_after_calls=*/3, /*jump_sec=*/9.0, /*second_expire_after_calls=*/7, /*second_jump_sec=*/10.5);
  Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

  BoosterHandle boosters[kMembers] = {};
  int tl_hit = -1;
  std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
  ASSERT_EQ(FLC_EnsembleTrainCUDAEx3(
                ds, base_params, kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                fold_ids.data(), nullptr, nullptr, 0, kMaxIters, 0, 0, 1, 1, 2, 10.0,
                boosters, nullptr, nullptr, nullptr, nullptr, oof.data(),
                static_cast<int64_t>(oof.size()), nullptr, nullptr, nullptr, &tl_hit),
            0);
  EXPECT_EQ(tl_hit, 1);
  int leaf_iters = -1;
  int ob_iters = -1;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[0], &leaf_iters), 0);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[1], &ob_iters), 0);
  EXPECT_EQ(leaf_iters, 2);
  EXPECT_EQ(ob_iters, 2);
  ExpectBoosterPredictFinite(boosters[0], d);
  ExpectBoosterPredictFinite(boosters[1], d);
  ASSERT_EQ(FLC_BoosterFree(boosters[0]), 0);
  ASSERT_EQ(FLC_BoosterFree(boosters[1]), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

/*! \brief A binary one-member ensemble whose rare class is weighted so low that no split beats the safety term. */
struct SplitlessRun {
  int tl_hit = -1;
  int iterations = -1;
  bool has_split = false;
  int64_t clock_calls = 0;
};

SplitlessRun TrainSplitlessMember(DatasetHandle ds, const std::vector<uint8_t>& fold_ids, const std::string& plan,
                                  const std::string& weight) {
  const char* ovs[1] = {"seed=1"};
  int policies[1] = {static_cast<int>(Falcata::RowMultPolicy::kFoldMask)};
  int m_fids[1] = {0};
  double rparams[1] = {1.0};
  int rstoch[1] = {1};
  uint32_t seeds[1] = {10};
  int miters[1] = {-1};
  int oof_grps[1] = {0};
  const std::string params =
      "objective=binary device_type=cuda quant_mode=fixedpoint tree_growth=leaf_wise num_leaves=15 "
      "learning_rate=0.05 min_data_in_leaf=5 verbose=-1 scale_pos_weight=" + weight + " cuda_plan=" + plan;
  SplitlessRun run;
  BoosterHandle booster[1] = {};
  EXPECT_EQ(FLC_EnsembleTrainCUDAEx3(
                ds, params.c_str(), 1, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                nullptr, oof_grps, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                fold_ids.data(), nullptr, nullptr, 0, 5, 0, 0, 0, 0, 2, 10.0,
                booster, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, &run.tl_hit),
            0);
  run.clock_calls = StepClockCalls();
  EXPECT_EQ(FLC_BoosterGetCurrentIteration(booster[0], &run.iterations), 0);
  int64_t length = 0;
  std::vector<char> text(1 << 20);
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster[0], 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
                                         static_cast<int64_t>(text.size()), &length, text.data()),
            0);
  const std::string model(text.data());
  for (size_t at = model.find("\nnum_leaves="); at != std::string::npos; at = model.find("\nnum_leaves=", at + 1)) {
    run.has_split = run.has_split || std::stoi(model.substr(at + 12)) > 1;
  }
  EXPECT_EQ(FLC_BoosterFree(booster[0]), 0);
  return run;
}

/*! \brief Small integer features and a noisy linear label: no feature separates the classes on its own. */
SyntheticData MakeNoisyData(int32_t rows) {
  SyntheticData d;
  d.rows = rows;
  d.cols = 5;
  uint32_t state = 1;
  const auto draw = [&state]() {
    state = (state * 1103515245U + 12345U) % (1U << 31);
    return static_cast<int>(state >> 16);
  };
  const int weight[5] = {3, -2, 1, -1, 2};
  for (int32_t i = 0; i < rows; ++i) {
    int total = 0;
    for (int j = 0; j < 5; ++j) {
      const int value = draw() % 13 - 6;
      d.X.push_back(static_cast<float>(value));
      total += weight[j] * value;
    }
    d.y_bin.push_back(total + draw() % 41 - 20 > 0 ? 1.0f : 0.0f);
  }
  return d;
}

TEST(TimeLimitClock, EnsembleCUDASplitlessRetryEndsAtTheFirstDeadline) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeNoisyData(9600);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 3);
  }
  Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

  // a weight of the rare class at which the safety term stops every split, and a training without it splits
  std::string weight;
  SplitlessRun first;
  for (const char* candidate : {"0.001", "0.0003", "0.0001", "0.00003", "0.00001"}) {
    // how often the first training alone reads the clock
    ResetStepClock(1000000);
    first = TrainSplitlessMember(ds, fold_ids, "auto,ridge_retries:0", candidate);
    ResetStepClock(1000000);
    if (!first.has_split && TrainSplitlessMember(ds, fold_ids, "auto", candidate).has_split) {
      weight = candidate;
      break;
    }
  }
  ASSERT_FALSE(weight.empty()) << "no weight leaves the first training without a split and the second with one";
  EXPECT_EQ(first.tl_hit, 0);

  // the limit ends between the two trainings: no second one, and it is reported
  ResetStepClock(first.clock_calls - 1);
  const SplitlessRun between = TrainSplitlessMember(ds, fold_ids, "auto", weight);
  EXPECT_EQ(between.tl_hit, 1);
  EXPECT_FALSE(between.has_split);
  EXPECT_EQ(between.clock_calls, first.clock_calls + 1);

  // 9 of 10 s are gone when the second training starts: it ends at the first one's deadline after 1 round
  ResetStepClock(first.clock_calls, 9.0, first.clock_calls + 3, 10.5);
  const SplitlessRun second = TrainSplitlessMember(ds, fold_ids, "auto", weight);
  EXPECT_EQ(second.tl_hit, 1);
  EXPECT_TRUE(second.has_split);
  EXPECT_EQ(second.iterations, 1);

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(TimeLimitClock, EnsembleCUDAShardSecondTrainingKeepsThePhaseReserveInsideTheDeadline) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(240, 8);
  DatasetHandle ds = MakeDataset(d, d.y_bin, "device_type=cuda verbose=-1");
  ASSERT_NE(ds, nullptr);
  std::vector<uint8_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 2);
  }
  std::vector<Falcata::EnsembleMemberSpec> specs(2);
  specs[0].param_overrides = "tree_growth=leaf_wise num_leaves=15 seed=1";
  specs[1].param_overrides = "tree_growth=oblivious max_depth=4 seed=2";
  for (int k = 0; k < 2; ++k) {
    specs[static_cast<size_t>(k)].row_policy = Falcata::RowMultPolicy::kFoldMask;
    specs[static_cast<size_t>(k)].fold_id = k;
  }
  const std::string params =
      "objective=binary device_type=cuda quant_mode=fixedpoint learning_rate=0.05 min_data_in_leaf=5 verbose=-1";
  Falcata::CUDAEnsembleTrainer trainer(static_cast<const Falcata::Dataset*>(ds), params, specs, fold_ids.data(),
                                       nullptr, false, nullptr, /*is_multigpu_shard=*/true, -1, false,
                                       /*quant_ridge_off=*/true);
  // a shard starting 8 s into a 10 s limit: the first phase ends at 9.7 s, not at 8 + 8.5 s
  ResetStepClock(-1, 8.0, 3, 9.8);
  Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);
  const Falcata::EnsembleTrainResult result = trainer.Train(
      5, 0, Falcata::EnsembleEarlyStoppingMode::kNone, false, false, Falcata::EnsembleValidMetricKind::kBinaryLogloss, 1,
      false, 10.0, nullptr, 0, nullptr, /*has_external_deadline=*/true, g_clock.base + std::chrono::seconds{10});
  EXPECT_TRUE(result.stats.time_limit_reached);
  EXPECT_EQ(result.models[0]->NumberOfTotalModel(), 2);
  EXPECT_EQ(result.models[1]->NumberOfTotalModel(), 5);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(TimeLimitClock, NeuralTabularCUDAPerEpochExact) {
  if (!HasUsableCUDADeviceForTest()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const auto d = MakeSyntheticData(120, 6);
  constexpr int32_t kFolds = 3;
  std::vector<int32_t> fold_ids(static_cast<size_t>(d.rows));
  for (int32_t i = 0; i < d.rows; ++i) {
    fold_ids[static_cast<size_t>(i)] = i % kFolds;
  }

  Falcata::NeuralTabularTrainConfig cfg;
  cfg.task = 1;
  cfg.num_classes = 1;
  cfg.k_members = 2;
  cfg.hidden_dim = 16;
  cfg.max_epochs = 120;
  cfg.patience = 500;
  cfg.use_cuda = 1;
  cfg.num_threads = 1;
  cfg.time_limit_sec = 30.0;

  std::vector<double> oof_zero;
  for (int k : {0, 1, 3, 17}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    // Init (0). Fold 0 checks rem_s (1), CUDA fold_deadline init (2), then 2 calls/epoch (header + batch 0).
    const int64_t expire_after = (k == 0) ? 0 : (2 + 2 * k);
    ResetStepClock(expire_after);
    Falcata::testing::ScopedDeadlineClock guard(&StepClockNow);

    std::vector<double> oof(static_cast<size_t>(d.rows), 0.0);
    double cv_loss = 0.0;
    bool tl_hit = false;
    std::unique_ptr<Falcata::NeuralTabularModelData> model;
    Falcata::FitNeuralTabularCV(
        d.X.data(), d.rows, d.cols, nullptr, 0, d.y_bin_d.data(), fold_ids.data(),
        cfg, oof.data(), &cv_loss, &model, &tl_hit);

    EXPECT_TRUE(tl_hit);
    EXPECT_TRUE(std::isfinite(cv_loss));
    EXPECT_LE(model->folds[0].best_epoch, k);
    for (int32_t f = 1; f < kFolds; ++f) {
      EXPECT_EQ(model->folds[static_cast<size_t>(f)].best_epoch, 0);
    }
    const int64_t expected_calls = (k == 0) ? (1 + kFolds) : (1 + (2 + 2 * k + 1) + (kFolds - 1));
    EXPECT_EQ(StepClockCalls(), expected_calls);
    for (double v : oof) {
      EXPECT_TRUE(std::isfinite(v));
    }
    if (k == 0) {
      oof_zero = oof;
    } else {
      // If CUDA had silently fallen back to CPU, rem_cpu + cpu_init would consume an extra tick
      // so k=1 would expire mid-epoch-0 and leave oof identical to oof_zero.
      bool any_changed = false;
      for (size_t i = 0; i < oof.size(); ++i) {
        if (oof[i] != oof_zero[i]) {
          any_changed = true;
          break;
        }
      }
      EXPECT_TRUE(any_changed);
    }
    std::vector<double> preds(16, 0.0);
    Falcata::PredictNeuralTabular(*model, d.X.data(), 16, d.cols, nullptr, 0, 1, 1, 16, preds.data());
    for (double v : preds) {
      EXPECT_TRUE(std::isfinite(v));
    }
  }
}

#endif  // USE_CUDA
