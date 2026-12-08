/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

DatasetHandle MakeSyntheticDataset(int n_rows, int n_cols, int seed_offset, DatasetHandle reference) {
  std::vector<double> x(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  std::vector<float> y(static_cast<size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    double acc = 0.0;
    for (int j = 0; j < n_cols; ++j) {
      double v = std::sin(static_cast<double>(i + seed_offset) * 0.17 * (j + 1) + 0.3 * j);
      x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] = v;
      acc += (j % 2 == 0 ? 1.0 : -0.5) * v;
    }
    // Add deterministic noise so validation error eventually stops improving.
    double noise = 0.4 * std::cos(static_cast<double>(i + seed_offset) * 1.37);
    y[static_cast<size_t>(i)] = static_cast<float>(acc + noise);
  }
  DatasetHandle ds = nullptr;
  EXPECT_EQ(
      FLC_DatasetCreateFromMat(
          x.data(),
          C_API_DTYPE_FLOAT64,
          n_rows,
          n_cols,
          1,
          "max_bin=63 verbose=-1",
          reference,
          &ds),
      0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  return ds;
}

std::string DumpModel(BoosterHandle booster) {
  int64_t out_len = 0;
  std::vector<char> buf(65536);
  EXPECT_EQ(
      FLC_BoosterSaveModelToString(
          booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
          static_cast<int64_t>(buf.size()), &out_len, buf.data()),
      0)
      << FLC_GetLastError();
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(
        FLC_BoosterSaveModelToString(
            booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
            static_cast<int64_t>(buf.size()), &out_len, buf.data()),
        0)
        << FLC_GetLastError();
  }
  return std::string(buf.data());
}

}  // namespace

TEST(UpdateManyIters, BitIdenticalToUpdateOneIter) {
  DatasetHandle train_a = MakeSyntheticDataset(200, 6, 0, nullptr);
  DatasetHandle train_b = MakeSyntheticDataset(200, 6, 0, nullptr);

  const char* params =
      "objective=regression metric=l2,l1 num_leaves=15 min_data_in_leaf=5 "
      "learning_rate=0.1 num_threads=2 deterministic=true seed=42 device=cpu verbose=-1";
  BoosterHandle bst_one = nullptr;
  BoosterHandle bst_many = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(train_a, params, &bst_one), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterCreate(train_b, params, &bst_many), 0) << FLC_GetLastError();

  const int num_iters = 25;
  for (int i = 0; i < num_iters; ++i) {
    int empty = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst_one, &empty), 0) << FLC_GetLastError();
  }

  int completed = -1;
  int empty = -1;
  ASSERT_EQ(FLC_BoosterUpdateManyIters(bst_many, num_iters, 0, &completed, &empty), 0)
      << FLC_GetLastError();
  EXPECT_EQ(completed, num_iters);
  EXPECT_EQ(empty, 0);

  int iter_one = 0;
  int iter_many = 0;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst_one, &iter_one), 0);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst_many, &iter_many), 0);
  EXPECT_EQ(iter_one, num_iters);
  EXPECT_EQ(iter_many, num_iters);
  EXPECT_EQ(DumpModel(bst_one), DumpModel(bst_many));

  FLC_BoosterFree(bst_one);
  FLC_BoosterFree(bst_many);
  FLC_DatasetFree(train_a);
  FLC_DatasetFree(train_b);
}

TEST(UpdateManyIters, ZeroAndNegativeItersAndStopOnEmptyTree) {
  // Tiny constant dataset where no split is possible (min_data_in_leaf=10 > n_rows=4).
  std::vector<double> x = {1.0, 1.0, 1.0, 1.0};
  std::vector<float> y = {0.0f, 1.0f, 0.0f, 1.0f};
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, 4, 1, 1, "min_data_in_bin=1 verbose=-1", nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), 4, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle bst = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, "objective=regression min_data_in_leaf=10 device=cpu verbose=-1", &bst), 0);

  int completed = -1;
  int empty = -1;
  EXPECT_NE(FLC_BoosterUpdateManyIters(bst, -1, 0, &completed, &empty), 0);
  EXPECT_EQ(completed, 0);
  EXPECT_EQ(empty, 0);

  ASSERT_EQ(FLC_BoosterUpdateManyIters(bst, 0, 1, &completed, &empty), 0);
  EXPECT_EQ(completed, 0);
  EXPECT_EQ(empty, 0);

  // stop_on_empty_tree=1 stops after 1 iteration.
  ASSERT_EQ(FLC_BoosterUpdateManyIters(bst, 5, 1, &completed, &empty), 0);
  EXPECT_EQ(completed, 1);
  EXPECT_EQ(empty, 1);

  // stop_on_empty_tree=0 executes all requested iterations.
  ASSERT_EQ(FLC_BoosterUpdateManyIters(bst, 4, 0, &completed, &empty), 0);
  EXPECT_EQ(completed, 4);
  EXPECT_EQ(empty, 1);

  FLC_BoosterFree(bst);
  FLC_DatasetFree(ds);
}

TEST(UpdateManyIters, WithEvalAndEarlyStoppingMatchesOneByOne) {
  DatasetHandle train_a = MakeSyntheticDataset(160, 6, 0, nullptr);
  DatasetHandle valid_a = MakeSyntheticDataset(80, 6, 1000, train_a);
  DatasetHandle train_b = MakeSyntheticDataset(160, 6, 0, nullptr);
  DatasetHandle valid_b = MakeSyntheticDataset(80, 6, 1000, train_b);

  const char* params =
      "objective=regression metric=l2,l1 num_leaves=31 min_data_in_leaf=3 "
      "learning_rate=0.3 num_threads=2 deterministic=true seed=7 device=cpu verbose=-1";
  BoosterHandle bst_ref = nullptr;
  BoosterHandle bst_bat = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(train_a, params, &bst_ref), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(bst_ref, valid_a), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterCreate(train_b, params, &bst_bat), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(bst_bat, valid_b), 0) << FLC_GetLastError();

  const int total_iters = 60;
  const int eval_freq = 2;
  const int stopping_rounds = 3;
  const int min_iterations = 4;
  const int eval_indices[2] = {0, 1};
  // 2 datasets x 2 metrics = 4 slots: train l2, train l1, valid l2, valid l1.
  // Train slots (0, 1) are inactive for early stopping; valid slots (2, 3) are active.
  const int num_slots = 4;
  const int8_t active[num_slots] = {0, 0, 1, 1};
  const int8_t higher_better[num_slots] = {0, 0, 0, 0};
  const double min_delta[num_slots] = {0.0, 0.0, 0.0, 0.0};

  int es_has_best = 0;
  std::vector<double> es_best_score(num_slots, 1e300);
  std::vector<int> es_best_iter(num_slots, 0);
  std::vector<int> es_evals_since_best(num_slots, 0);
  std::vector<double> es_best_score_rows(num_slots * num_slots, 0.0);

  std::vector<double> eval_history(static_cast<size_t>(total_iters) * num_slots, 0.0);
  std::vector<double> last_eval(num_slots, 0.0);
  int completed = 0;
  int num_evals = 0;
  int stop_reason = -1;
  int winning_slot = -1;

  ASSERT_EQ(
      FLC_BoosterUpdateManyItersWithEval(
          bst_bat,
          total_iters,
          0,
          0,
          total_iters,
          eval_freq,
          2,
          eval_indices,
          stopping_rounds,
          min_iterations,
          active,
          higher_better,
          min_delta,
          &es_has_best,
          es_best_score.data(),
          es_best_iter.data(),
          es_evals_since_best.data(),
          es_best_score_rows.data(),
          &completed,
          &num_evals,
          &stop_reason,
          &winning_slot,
          eval_history.data(),
          last_eval.data()),
      0)
      << FLC_GetLastError();

  EXPECT_GT(completed, 0);
  EXPECT_LE(completed, total_iters);
  EXPECT_TRUE(stop_reason == 1 || stop_reason == 2);
  EXPECT_GE(winning_slot, 2);
  EXPECT_LT(winning_slot, 4);
  EXPECT_GE(es_best_iter[winning_slot] + 1, min_iterations);

  // Reproduce the exact same completed iterations with UpdateOneIter + GetEval.
  int ref_eval_idx = 0;
  for (int step = 0; step < completed; ++step) {
    int empty = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst_ref, &empty), 0) << FLC_GetLastError();
    const bool is_eval = ((step + 1) % eval_freq == 0) || (step == total_iters - 1);
    if (is_eval) {
      double scores_tr[2] = {0.0, 0.0};
      double scores_va[2] = {0.0, 0.0};
      int len = 0;
      ASSERT_EQ(FLC_BoosterGetEval(bst_ref, 0, &len, scores_tr), 0);
      ASSERT_EQ(len, 2);
      ASSERT_EQ(FLC_BoosterGetEval(bst_ref, 1, &len, scores_va), 0);
      ASSERT_EQ(len, 2);
      const size_t base = static_cast<size_t>(ref_eval_idx) * num_slots;
      EXPECT_DOUBLE_EQ(eval_history[base + 0], scores_tr[0]);
      EXPECT_DOUBLE_EQ(eval_history[base + 1], scores_tr[1]);
      EXPECT_DOUBLE_EQ(eval_history[base + 2], scores_va[0]);
      EXPECT_DOUBLE_EQ(eval_history[base + 3], scores_va[1]);
      ++ref_eval_idx;
    }
  }
  EXPECT_EQ(ref_eval_idx, num_evals);
  EXPECT_EQ(DumpModel(bst_ref), DumpModel(bst_bat));

  // Verify invalid inputs fail cleanly.
  EXPECT_NE(
      FLC_BoosterUpdateManyItersWithEval(
          bst_bat, -1, 0, 0, 10, 1, 0, nullptr, 0, 0,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
      0);
  EXPECT_NE(
      FLC_BoosterUpdateManyItersWithEval(
          bst_bat, 1, 0, 0, 10, 0, 0, nullptr, 0, 0,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
      0);
  int bad_idx = 5;
  EXPECT_NE(
      FLC_BoosterUpdateManyItersWithEval(
          bst_bat, 1, 0, 0, 10, 1, 1, &bad_idx, 0, 0,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
      0);

  FLC_BoosterFree(bst_ref);
  FLC_BoosterFree(bst_bat);
  FLC_DatasetFree(train_a);
  FLC_DatasetFree(valid_a);
  FLC_DatasetFree(train_b);
  FLC_DatasetFree(valid_b);
}

TEST(UpdateManyIters, MidBatchFailureReportsPartialProgress) {
  // learning_rate=2.2 grows residuals steadily enough to stay finite through warmup (64 iters)
  // and trigger CheckGradientNormForDivergence mid-batch, verifying RAII partial progress output.
  DatasetHandle ds = MakeSyntheticDataset(64, 4, 0, nullptr);
  const char* params =
      "objective=regression metric=l2 num_leaves=4 min_data_in_leaf=10 "
      "learning_rate=2.2 num_threads=1 deterministic=true seed=1 device=cpu verbose=-1";

  const int total = 200;
  BoosterHandle bst1 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &bst1), 0) << FLC_GetLastError();
  int completed = -1;
  int empty = -1;
  EXPECT_NE(FLC_BoosterUpdateManyIters(bst1, total, 0, &completed, &empty), 0);
  EXPECT_GT(completed, 0);
  EXPECT_LT(completed, total);
  int cur_iter = 0;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst1, &cur_iter), 0);
  EXPECT_EQ(completed, cur_iter);
  FLC_BoosterFree(bst1);

  BoosterHandle bst2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &bst2), 0) << FLC_GetLastError();
  const int eval_idx = 0;
  int completed2 = -1;
  int num_evals = -1;
  int stop_reason = -1;
  int winning_slot = 99;
  std::vector<double> eval_buf(static_cast<size_t>(total), 0.0);
  EXPECT_NE(
      FLC_BoosterUpdateManyItersWithEval(
          bst2, total, 0, 0, total, 1, 1, &eval_idx, 0, 0,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          &completed2, &num_evals, &stop_reason, &winning_slot,
          eval_buf.data(), nullptr),
      0);
  EXPECT_GT(completed2, 0);
  EXPECT_LT(completed2, total);
  EXPECT_EQ(num_evals, completed2);
  EXPECT_EQ(stop_reason, 0);
  EXPECT_EQ(winning_slot, -1);
  FLC_BoosterFree(bst2);
  FLC_DatasetFree(ds);
}
