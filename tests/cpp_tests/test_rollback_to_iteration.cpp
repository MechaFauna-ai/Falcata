/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/objective_function.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

std::vector<double> MakeFeatures(int n_rows, int n_cols, int offset) {
  std::vector<double> x(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  for (int i = 0; i < n_rows; ++i) {
    for (int j = 0; j < n_cols; ++j) {
      x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] =
          std::sin(static_cast<double>(i + offset) * 0.13 * (j + 1) + 0.37 * j);
    }
  }
  return x;
}

std::vector<float> MakeRegressionLabels(const std::vector<double>& x, int n_rows, int n_cols, int offset) {
  std::vector<float> y(static_cast<size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    const double x0 = x[static_cast<size_t>(i) * static_cast<size_t>(n_cols)];
    const double x1 = x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 1];
    const double x2 = x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 2];
    const double noise = 0.25 * std::cos(static_cast<double>(i + offset) * 0.71);
    y[static_cast<size_t>(i)] = static_cast<float>(x0 * x1 + 0.5 * x2 + noise);
  }
  return y;
}

DatasetHandle MakeDataset(const std::vector<double>& x,
                          int n_rows,
                          int n_cols,
                          const std::vector<float>& y,
                          DatasetHandle ref,
                          const char* ds_params) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(
      FLC_DatasetCreateFromMat(
          x.data(), C_API_DTYPE_FLOAT64, n_rows, n_cols, 1, ds_params, ref, &ds),
      0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  return ds;
}

void TrainIters(BoosterHandle bst, int iters) {
  for (int i = 0; i < iters; ++i) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst, &finished), 0) << FLC_GetLastError();
  }
}

double GetFirstValidEval(BoosterHandle bst) {
  int out_len = 0;
  double val = 0.0;
  EXPECT_EQ(FLC_BoosterGetEval(bst, 1, &out_len, &val), 0) << FLC_GetLastError();
  EXPECT_EQ(out_len, 1);
  return val;
}

std::vector<double> PredictRaw(BoosterHandle bst, const std::vector<double>& x, int n_rows, int n_cols) {
  std::vector<double> out(static_cast<size_t>(n_rows), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(
      FLC_BoosterPredictForMat(
          bst, x.data(), C_API_DTYPE_FLOAT64, n_rows, n_cols, 1,
          C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=2", &out_len, out.data()),
      0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, n_rows);
  return out;
}

std::string SaveModelString(BoosterHandle bst, int num_iter = -1) {
  int64_t out_len = 0;
  std::vector<char> buf(65536);
  EXPECT_EQ(
      FLC_BoosterSaveModelToString(
          bst, 0, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
          static_cast<int64_t>(buf.size()), &out_len, buf.data()),
      0)
      << FLC_GetLastError();
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(
        FLC_BoosterSaveModelToString(
            bst, 0, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
            static_cast<int64_t>(buf.size()), &out_len, buf.data()),
        0)
        << FLC_GetLastError();
  }
  return std::string(buf.data());
}

void RunStrongModelShrinkTest(const std::string& device_params, double tol) {
  const int n_tr = 300;
  const int n_va = 120;
  const int n_cols = 6;
  const auto x_tr = MakeFeatures(n_tr, n_cols, 0);
  const auto y_tr = MakeRegressionLabels(x_tr, n_tr, n_cols, 0);
  const auto x_va = MakeFeatures(n_va, n_cols, 1000);
  const auto y_va = MakeRegressionLabels(x_va, n_va, n_cols, 1000);

  const std::string ds_params = "max_bin=63 verbose=-1 " + device_params;
  DatasetHandle dtr = MakeDataset(x_tr, n_tr, n_cols, y_tr, nullptr, ds_params.c_str());
  DatasetHandle dva = MakeDataset(x_va, n_va, n_cols, y_va, dtr, ds_params.c_str());

  const std::string params =
      "objective=regression metric=l2 num_leaves=15 min_data_in_leaf=5 learning_rate=0.5 "
      "model_shrink_rate=0.5 deterministic=true seed=7 num_threads=2 verbose=-1 " + device_params;

  // Train reference to 10 iterations and 15 iterations.
  BoosterHandle ref10 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, params.c_str(), &ref10), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(ref10, dva), 0) << FLC_GetLastError();
  TrainIters(ref10, 10);
  const double ref10_eval = GetFirstValidEval(ref10);
  const auto ref10_pred = PredictRaw(ref10, x_va, n_va, n_cols);
  TrainIters(ref10, 5);
  const double ref15_eval = GetFirstValidEval(ref10);
  const auto ref15_pred = PredictRaw(ref10, x_va, n_va, n_cols);

  // Train 160 iterations (150 discarded strong-shrink rounds: 0.75^150 ~ 1.8e-19!).
  // Call PredictRaw BEFORE rollback to force FlushLazyShrinkage() and verify unscaled snapshots survive.
  BoosterHandle bst = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, params.c_str(), &bst), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(bst, dva), 0) << FLC_GetLastError();
  TrainIters(bst, 160);
  const auto pre_rb_pred = PredictRaw(bst, x_va, n_va, n_cols);
  ASSERT_EQ(pre_rb_pred.size(), static_cast<size_t>(n_va));

  int needed = 0;
  ASSERT_EQ(FLC_BoosterNeedsPrefixRollback(bst, 10, &needed), 0) << FLC_GetLastError();
  EXPECT_EQ(needed, 1);

  ASSERT_EQ(FLC_BoosterRollbackToIteration(bst, 10), 0) << FLC_GetLastError();
  int cur_iter = 0;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst, &cur_iter), 0) << FLC_GetLastError();
  EXPECT_EQ(cur_iter, 10);

  const double rb_eval = GetFirstValidEval(bst);
  ASSERT_TRUE(std::isfinite(rb_eval));
  EXPECT_NEAR(rb_eval, ref10_eval, tol);

  const auto rb_pred = PredictRaw(bst, x_va, n_va, n_cols);
  ASSERT_EQ(rb_pred.size(), ref10_pred.size());
  for (size_t i = 0; i < rb_pred.size(); ++i) {
    EXPECT_NEAR(rb_pred[i], ref10_pred[i], tol) << "row=" << i;
  }

  // Continued training for 5 rounds must match exact 15-round reference.
  TrainIters(bst, 5);
  EXPECT_NEAR(GetFirstValidEval(bst), ref15_eval, tol);
  const auto cont_pred = PredictRaw(bst, x_va, n_va, n_cols);
  for (size_t i = 0; i < cont_pred.size(); ++i) {
    EXPECT_NEAR(cont_pred[i], ref15_pred[i], tol) << "cont row=" << i;
  }

  // Also test C API compat alias LGBM_BoosterRollbackToIteration / LGBM_BoosterNeedsPrefixRollback.
  int compat_needed = 0;
  ASSERT_EQ(LGBM_BoosterNeedsPrefixRollback(bst, 10, &compat_needed), 0);
  EXPECT_EQ(compat_needed, 1);
  ASSERT_EQ(LGBM_BoosterRollbackToIteration(bst, 10), 0);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst, &cur_iter), 0);
  EXPECT_EQ(cur_iter, 10);

  FLC_BoosterFree(bst);
  FLC_BoosterFree(ref10);
  FLC_DatasetFree(dva);
  FLC_DatasetFree(dtr);
}

void RunNesterovRollbackTest(const std::string& device_params, const std::string& sched, double tol) {
  const int n_tr = 300;
  const int n_va = 120;
  const int n_cols = 6;
  const auto x_tr = MakeFeatures(n_tr, n_cols, 13);
  const auto y_tr = MakeRegressionLabels(x_tr, n_tr, n_cols, 13);
  const auto x_va = MakeFeatures(n_va, n_cols, 2000);
  const auto y_va = MakeRegressionLabels(x_va, n_va, n_cols, 2000);

  const std::string ds_params = "max_bin=63 verbose=-1 " + device_params;
  DatasetHandle dtr = MakeDataset(x_tr, n_tr, n_cols, y_tr, nullptr, ds_params.c_str());
  DatasetHandle dva = MakeDataset(x_va, n_va, n_cols, y_va, dtr, ds_params.c_str());

  const std::string params =
      "objective=regression metric=l2 num_leaves=15 min_data_in_leaf=5 learning_rate=0.15 "
      "nesterov=true nesterov_max_momentum=0.6 nesterov_schedule=" + sched +
      " nesterov_restart=true deterministic=true seed=11 num_threads=2 verbose=-1 " + device_params;

  BoosterHandle ref = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, params.c_str(), &ref), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(ref, dva), 0) << FLC_GetLastError();
  TrainIters(ref, 12);
  const double ref12_eval = GetFirstValidEval(ref);
  const auto ref12_pred = PredictRaw(ref, x_va, n_va, n_cols);
  TrainIters(ref, 5);
  const double ref17_eval = GetFirstValidEval(ref);
  const auto ref17_pred = PredictRaw(ref, x_va, n_va, n_cols);

  BoosterHandle bst = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, params.c_str(), &bst), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(bst, dva), 0) << FLC_GetLastError();
  TrainIters(bst, 40);

  int needed = 0;
  ASSERT_EQ(FLC_BoosterNeedsPrefixRollback(bst, 12, &needed), 0);
  EXPECT_EQ(needed, 1);

  ASSERT_EQ(FLC_BoosterRollbackToIteration(bst, 12), 0) << FLC_GetLastError();
  int cur_iter = 0;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(bst, &cur_iter), 0);
  EXPECT_EQ(cur_iter, 12);
  EXPECT_NEAR(GetFirstValidEval(bst), ref12_eval, tol);
  const auto rb_pred = PredictRaw(bst, x_va, n_va, n_cols);
  for (size_t i = 0; i < rb_pred.size(); ++i) {
    EXPECT_NEAR(rb_pred[i], ref12_pred[i], tol) << "row=" << i;
  }

  // Continued training after one-shot Nesterov rollback must match exact 17-round reference.
  TrainIters(bst, 5);
  EXPECT_NEAR(GetFirstValidEval(bst), ref17_eval, tol);
  const auto cont_pred = PredictRaw(bst, x_va, n_va, n_cols);
  for (size_t i = 0; i < cont_pred.size(); ++i) {
    EXPECT_NEAR(cont_pred[i], ref17_pred[i], tol) << "cont row=" << i;
  }

  FLC_BoosterFree(bst);
  FLC_BoosterFree(ref);
  FLC_DatasetFree(dva);
  FLC_DatasetFree(dtr);
}

TEST(RollbackToIteration, ModelShrinkStrongNoEvalBlowupCPU) {
  RunStrongModelShrinkTest("device_type=cpu", 1e-10);
}

TEST(RollbackToIteration, NesterovExactCheckpointAndContinuationCPU) {
  RunNesterovRollbackTest("device_type=cpu", "nesterov", 1e-10);
  RunNesterovRollbackTest("device_type=cpu", "constant", 1e-10);
}

#ifdef USE_CUDA
TEST(RollbackToIteration, ModelShrinkStrongNoEvalBlowupCUDA) {
  RunStrongModelShrinkTest("device_type=cuda quant_mode=none cuda_plan=auto,nonquant_deterministic:on", 1e-5);
}

TEST(RollbackToIteration, NesterovExactCheckpointAndContinuationCUDA) {
  RunNesterovRollbackTest("device_type=cuda quant_mode=none cuda_plan=auto,nonquant_deterministic:on", "nesterov", 1e-5);
  RunNesterovRollbackTest("device_type=cuda quant_mode=none cuda_plan=auto,nonquant_deterministic:on", "constant", 1e-5);
}
#endif  // USE_CUDA

TEST(RollbackToIteration, ResetParameterTogglesAndPrefixSave) {
  const int n_tr = 250;
  const int n_va = 100;
  const int n_cols = 6;
  const auto x_tr = MakeFeatures(n_tr, n_cols, 29);
  const auto y_tr = MakeRegressionLabels(x_tr, n_tr, n_cols, 29);
  const auto x_va = MakeFeatures(n_va, n_cols, 3000);
  const auto y_va = MakeRegressionLabels(x_va, n_va, n_cols, 3000);

  DatasetHandle dtr = MakeDataset(x_tr, n_tr, n_cols, y_tr, nullptr, "max_bin=63 verbose=-1 device_type=cpu");
  DatasetHandle dva = MakeDataset(x_va, n_va, n_cols, y_va, dtr, "max_bin=63 verbose=-1 device_type=cpu");

  // 1. Nesterov (1..10) -> reset_parameter(nesterov=false, model_shrink_rate=0.2) (11..18) -> rollback to 6.
  const char* nes_params =
      "objective=regression metric=l2 num_leaves=15 min_data_in_leaf=5 learning_rate=0.15 "
      "nesterov=true nesterov_max_momentum=0.6 deterministic=true seed=19 num_threads=2 verbose=-1 device_type=cpu";
  BoosterHandle ref6 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, nes_params, &ref6), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(ref6, dva), 0) << FLC_GetLastError();
  TrainIters(ref6, 6);
  const double ref6_eval = GetFirstValidEval(ref6);
  const auto ref6_pred = PredictRaw(ref6, x_va, n_va, n_cols);

  BoosterHandle bst = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, nes_params, &bst), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterAddValidData(bst, dva), 0) << FLC_GetLastError();
  TrainIters(bst, 10);
  ASSERT_EQ(FLC_BoosterResetParameter(bst, "nesterov=false model_shrink_rate=0.2"), 0) << FLC_GetLastError();
  TrainIters(bst, 8);

  int needed = 0;
  ASSERT_EQ(FLC_BoosterNeedsPrefixRollback(bst, 6, &needed), 0);
  EXPECT_EQ(needed, 1);

  // SaveModelToString(0, 6) before rolling back must also restore exact round-6 checkpoint!
  const std::string saved6 = SaveModelString(bst, 6);
  BoosterHandle loaded6 = nullptr;
  int n_loaded = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(saved6.c_str(), &n_loaded, &loaded6), 0) << FLC_GetLastError();
  EXPECT_EQ(n_loaded, 6);
  const auto loaded6_pred = PredictRaw(loaded6, x_va, n_va, n_cols);
  for (size_t i = 0; i < ref6_pred.size(); ++i) {
    EXPECT_NEAR(loaded6_pred[i], ref6_pred[i], 1e-10) << "loaded6 row=" << i;
  }
  FLC_BoosterFree(loaded6);

  // Now rollback bst in-place to 6 and verify both eval_valid and predict!
  ASSERT_EQ(FLC_BoosterRollbackToIteration(bst, 6), 0) << FLC_GetLastError();
  EXPECT_NEAR(GetFirstValidEval(bst), ref6_eval, 1e-10);
  const auto rb6_pred = PredictRaw(bst, x_va, n_va, n_cols);
  for (size_t i = 0; i < ref6_pred.size(); ++i) {
    EXPECT_NEAR(rb6_pred[i], ref6_pred[i], 1e-10) << "rb6 row=" << i;
  }

  FLC_BoosterFree(bst);
  FLC_BoosterFree(ref6);

  // 2. Plain GBDT returns NeedsPrefixRollback == 0; invalid target_iteration fails cleanly.
  const char* plain_params =
      "objective=regression metric=l2 num_leaves=15 min_data_in_leaf=5 learning_rate=0.15 "
      "deterministic=true seed=19 num_threads=2 verbose=-1 device_type=cpu";
  BoosterHandle plain = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtr, plain_params, &plain), 0) << FLC_GetLastError();
  TrainIters(plain, 10);
  ASSERT_EQ(FLC_BoosterNeedsPrefixRollback(plain, 5, &needed), 0);
  EXPECT_EQ(needed, 0);
  // Target >= current is a no-op; negative target returns error.
  ASSERT_EQ(FLC_BoosterRollbackToIteration(plain, 20), 0);
  int cur_iter = 0;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(plain, &cur_iter), 0);
  EXPECT_EQ(cur_iter, 10);
  EXPECT_EQ(FLC_BoosterRollbackToIteration(plain, -1), -1);

  // Continuation via FLC_BoosterCreateContinued: cannot rollback before num_init_iteration.
  BoosterHandle cont = nullptr;
  ASSERT_EQ(FLC_BoosterCreateContinued(dtr, plain, plain_params, &cont), 0) << FLC_GetLastError();
  TrainIters(cont, 4);
  EXPECT_EQ(FLC_BoosterRollbackToIteration(cont, 9), -1);
  ASSERT_EQ(FLC_BoosterRollbackToIteration(cont, 10), 0);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(cont, &cur_iter), 0);
  EXPECT_EQ(cur_iter, 10);

  FLC_BoosterFree(cont);
  FLC_BoosterFree(plain);
  FLC_DatasetFree(dva);
  FLC_DatasetFree(dtr);
}

TEST(RollbackToIteration, ClampsInitializedPredictRangeStartAndCount) {
  const int n_tr = 160;
  const int n_cols = 5;
  const auto x_tr = MakeFeatures(n_tr, n_cols, 43);
  const auto y_tr = MakeRegressionLabels(x_tr, n_tr, n_cols, 43);
  DatasetHandle dtr_handle = MakeDataset(x_tr, n_tr, n_cols, y_tr, nullptr, "max_bin=63 verbose=-1 device_type=cpu");
  const auto* dtr = reinterpret_cast<const Falcata::Dataset*>(dtr_handle);

  Falcata::Config cfg;
  cfg.Set(Falcata::Config::Str2Map(
      "objective=regression num_leaves=7 min_data_in_leaf=5 learning_rate=0.1 "
      "deterministic=true seed=43 num_threads=2 verbose=-1 device_type=cpu"));
  std::unique_ptr<Falcata::ObjectiveFunction> obj(
      Falcata::ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
  obj->Init(dtr->metadata(), dtr->num_data());

  std::unique_ptr<Falcata::Boosting> bst(
      Falcata::Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type, cfg.num_gpu));
  bst->Init(&cfg, dtr, obj.get(), {});
  for (int i = 0; i < 12; ++i) {
    ASSERT_FALSE(bst->TrainOneIter(nullptr, nullptr));
  }

  // Legacy InitPredict(5, 6) requests iterations [5, 11). Rolling back to 7 must clamp to [5, 7).
  bst->InitPredict(5, 6, false);
  bst->RollbackToIteration(7);
  double pred_clamped = 0.0;
  bst->PredictRaw(x_tr.data(), &pred_clamped, nullptr);

  // Explicit InitPredict(5, 2) on the 7-iteration model must match exactly.
  bst->InitPredict(5, 2, false);
  double pred_explicit = 0.0;
  bst->PredictRaw(x_tr.data(), &pred_explicit, nullptr);
  EXPECT_NEAR(pred_clamped, pred_explicit, 1e-12);

  // Rolling back below start_iteration (to 4) must clamp range to empty (0.0 raw prediction).
  bst->InitPredict(5, 6, false);
  bst->RollbackToIteration(4);
  double pred_empty = 123.0;
  bst->PredictRaw(x_tr.data(), &pred_empty, nullptr);
  EXPECT_NEAR(pred_empty, 0.0, 1e-12);

  FLC_DatasetFree(dtr_handle);
}

}  // namespace
