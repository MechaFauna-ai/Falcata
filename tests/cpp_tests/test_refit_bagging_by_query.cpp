/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
// Regression tests for issue #1485: refitting a model configured with
// bagging_by_query=true must compute full-dataset gradients without drawing a
// query bag inside GBDT::Boosting() (which previously swapped CPU subset
// bagging back onto the learner and triggered leaf_pred.size() == num_data_
// failures, or left out-of-bag queries with stale/zero gradients when
// index-based bagging was active).

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif  // USE_CUDA

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

#ifdef USE_CUDA
bool HasCUDADevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
#endif  // USE_CUDA

struct RankingData {
  std::vector<double> x;
  std::vector<float> y;
  std::vector<int32_t> group;
  int32_t nrow = 0;
  int32_t ncol = 4;
};

RankingData MakeRankingData(const std::vector<int32_t>& groups, int32_t ncol, uint64_t seed) {
  RankingData data;
  data.group = groups;
  data.ncol = ncol;
  data.nrow = std::accumulate(groups.begin(), groups.end(), 0);
  data.x.resize(static_cast<size_t>(data.nrow) * static_cast<size_t>(ncol));
  data.y.resize(static_cast<size_t>(data.nrow));

  uint64_t state = seed;
  auto next_u32 = [&]() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<uint32_t>(state & 0xFFFFFFFFULL);
  };
  auto next_unit = [&]() -> double {
    return (static_cast<double>(next_u32()) / 4294967296.0 - 0.5) * 4.0;
  };

  for (int32_t i = 0; i < data.nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      data.x[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = next_unit();
    }
    data.y[static_cast<size_t>(i)] = static_cast<float>(next_u32() % 4);
  }
  return data;
}

DatasetHandle MakeDataset(const RankingData& data, const std::string& params) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(data.x.data(), C_API_DTYPE_FLOAT64, data.nrow, data.ncol, 1,
                                     params.c_str(), nullptr, &ds),
            0);
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", data.y.data(), data.nrow, C_API_DTYPE_FLOAT32), 0);
  EXPECT_EQ(FLC_DatasetSetField(ds, "group", data.group.data(),
                                static_cast<int32_t>(data.group.size()), C_API_DTYPE_INT32),
            0);
  return ds;
}

std::vector<double> PredictRaw(BoosterHandle booster, const RankingData& data) {
  int64_t out_len = 0;
  std::vector<double> out(static_cast<size_t>(data.nrow), 0.0);
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, data.x.data(), C_API_DTYPE_FLOAT64, data.nrow, data.ncol, 1,
                                     C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, out.data()),
            0);
  out.resize(static_cast<size_t>(out_len));
  return out;
}

std::vector<int32_t> PredictLeaves(BoosterHandle booster, const RankingData& data, int32_t* out_ntrees) {
  int n_trees = 0;
  EXPECT_EQ(FLC_BoosterNumberOfTotalModel(booster, &n_trees), 0);
  *out_ntrees = n_trees;
  std::vector<double> raw_leaves(static_cast<size_t>(data.nrow) * static_cast<size_t>(n_trees), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, data.x.data(), C_API_DTYPE_FLOAT64, data.nrow, data.ncol, 1,
                                     C_API_PREDICT_LEAF_INDEX, 0, -1, "", &out_len, raw_leaves.data()),
            0);
  EXPECT_EQ(out_len, static_cast<int64_t>(data.nrow) * static_cast<int64_t>(n_trees));
  std::vector<int32_t> leaves(static_cast<size_t>(out_len), 0);
  for (size_t i = 0; i < leaves.size(); ++i) {
    leaves[i] = static_cast<int32_t>(raw_leaves[i]);
  }
  return leaves;
}

std::string SaveModelTreesOnly(BoosterHandle booster) {
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0);
  std::string buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
                                         out_len, &out_len, &buf[0]),
            0);
  const auto pos = buf.find("parameters:");
  if (pos != std::string::npos) {
    buf.resize(pos);
  }
  return buf;
}

std::string BuildParams(const char* device_type, const char* objective, const char* boosting,
                        int bagging_freq, double bagging_fraction, bool bagging_by_query,
                        double refit_decay_rate = 0.9) {
  std::string params =
      std::string("boosting=") + boosting +
      " objective=" + objective +
      " device_type=" + device_type +
      " num_leaves=7 min_data_in_leaf=5 num_threads=2 verbosity=-1 deterministic=true seed=7 bagging_seed=11" +
      " bagging_fraction=" + std::to_string(bagging_fraction) +
      " bagging_freq=" + std::to_string(bagging_freq) +
      " bagging_by_query=" + (bagging_by_query ? "true" : "false") +
      " refit_decay_rate=" + std::to_string(refit_decay_rate);
  if (std::string(device_type) == "cuda") {
    params += " cuda_plan=auto,nonquant_deterministic:on";
  }
  return params;
}

void RunRefitParityCase(const char* device_type, const char* objective, const char* boosting,
                        int bagging_freq, double bagging_fraction, double decay_rate,
                        const RankingData& train_data, const RankingData& refit_data) {
  const std::string train_params =
      BuildParams(device_type, objective, boosting, bagging_freq, bagging_fraction, true, decay_rate);
  const std::string refit_true_params = train_params;
  const std::string refit_false_params =
      BuildParams(device_type, objective, boosting, bagging_freq, bagging_fraction, false, decay_rate);

  DatasetHandle dtrain = MakeDataset(train_data, train_params);
  BoosterHandle trained = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, train_params.c_str(), &trained), 0);
  int is_finished = 0;
  for (int it = 0; it < 5; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(trained, &is_finished), 0);
  }

  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeaves(trained, refit_data, &n_trees);
  ASSERT_GT(n_trees, 0);

  // Refit with bagging_by_query=true (fresh booster + merge + refit).
  DatasetHandle drefit_true = MakeDataset(refit_data, refit_true_params);
  BoosterHandle refit_true = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(drefit_true, refit_true_params.c_str(), &refit_true), 0);
  ASSERT_EQ(FLC_BoosterMerge(refit_true, trained), 0);
  ASSERT_EQ(FLC_BoosterRefit(refit_true, leaves.data(), refit_data.nrow, n_trees), 0);

  // Reference refit with bagging_by_query=false.
  DatasetHandle drefit_false = MakeDataset(refit_data, refit_false_params);
  BoosterHandle refit_false = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(drefit_false, refit_false_params.c_str(), &refit_false), 0);
  ASSERT_EQ(FLC_BoosterMerge(refit_false, trained), 0);
  ASSERT_EQ(FLC_BoosterRefit(refit_false, leaves.data(), refit_data.nrow, n_trees), 0);

  const std::vector<double> pred_before = PredictRaw(trained, refit_data);
  const std::vector<double> pred_true = PredictRaw(refit_true, refit_data);
  const std::vector<double> pred_false = PredictRaw(refit_false, refit_data);
  ASSERT_EQ(pred_true.size(), pred_false.size());
  double max_change = 0.0;
  for (size_t i = 0; i < pred_true.size(); ++i) {
    EXPECT_TRUE(std::isfinite(pred_true[i]));
    EXPECT_NEAR(pred_true[i], pred_false[i], 1e-12);
    max_change = std::max(max_change, std::fabs(pred_true[i] - pred_before[i]));
  }
  if (decay_rate < 1.0) {
    EXPECT_GT(max_change, 1e-6);
  }
  EXPECT_EQ(SaveModelTreesOnly(refit_true), SaveModelTreesOnly(refit_false));

  // Reference refit for the second target with bagging_by_query=false.
  RankingData refit_data2 = refit_data;
  for (int32_t i = 0; i < refit_data.nrow; ++i) {
    refit_data2.y[static_cast<size_t>(i)] = 3.0f - refit_data.y[static_cast<size_t>(i)];
  }
  DatasetHandle drefit_false2 = MakeDataset(refit_data2, refit_false_params);
  BoosterHandle refit_false2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(drefit_false2, refit_false_params.c_str(), &refit_false2), 0);
  ASSERT_EQ(FLC_BoosterMerge(refit_false2, trained), 0);
  ASSERT_EQ(FLC_BoosterRefit(refit_false2, leaves.data(), refit_data.nrow, n_trees), 0);

  // RefitManyForMat (RefitTreeShared) with bagging_by_query=true must match separate refits for both targets.
  std::vector<float> targets(static_cast<size_t>(refit_data.nrow) * 2);
  std::copy(refit_data.y.begin(), refit_data.y.end(), targets.begin());
  std::copy(refit_data2.y.begin(), refit_data2.y.end(), targets.begin() + refit_data.nrow);
  BoosterHandle many_handles[2] = {nullptr, nullptr};
  ASSERT_EQ(FLC_BoosterRefitManyForMat(trained, refit_data.x.data(), C_API_DTYPE_FLOAT64,
                                       refit_data.nrow, refit_data.ncol, 1, "",
                                       drefit_true, refit_true_params.c_str(),
                                       targets.data(), 2, many_handles),
            0);
  const std::vector<double> pred_many0 = PredictRaw(many_handles[0], refit_data);
  const std::vector<double> pred_many1 = PredictRaw(many_handles[1], refit_data);
  const std::vector<double> pred_false2 = PredictRaw(refit_false2, refit_data);
  ASSERT_EQ(pred_many0.size(), pred_false.size());
  ASSERT_EQ(pred_many1.size(), pred_false2.size());
  for (size_t i = 0; i < pred_many0.size(); ++i) {
    EXPECT_NEAR(pred_many0[i], pred_false[i], 1e-12);
    EXPECT_NEAR(pred_many1[i], pred_false2[i], 1e-12);
  }
  EXPECT_EQ(SaveModelTreesOnly(many_handles[0]), SaveModelTreesOnly(refit_false));
  EXPECT_EQ(SaveModelTreesOnly(many_handles[1]), SaveModelTreesOnly(refit_false2));

  ASSERT_EQ(FLC_BoosterFree(many_handles[0]), 0);
  ASSERT_EQ(FLC_BoosterFree(many_handles[1]), 0);
  ASSERT_EQ(FLC_BoosterFree(refit_false2), 0);
  ASSERT_EQ(FLC_BoosterFree(refit_false), 0);
  ASSERT_EQ(FLC_BoosterFree(refit_true), 0);
  ASSERT_EQ(FLC_BoosterFree(trained), 0);
  ASSERT_EQ(FLC_DatasetFree(drefit_false2), 0);
  ASSERT_EQ(FLC_DatasetFree(drefit_false), 0);
  ASSERT_EQ(FLC_DatasetFree(drefit_true), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

void RunInPlaceNoopRefitThenContinueCase(const char* device_type, int bagging_freq, int start_iters) {
  const RankingData data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x1485BEEFULL);
  const std::string params = BuildParams(device_type, "lambdarank", "gbdt", bagging_freq, 0.7, true, 1.0);

  DatasetHandle d1 = MakeDataset(data, params);
  DatasetHandle d2 = MakeDataset(data, params);
  BoosterHandle b1 = nullptr;
  BoosterHandle b2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(d1, params.c_str(), &b1), 0);
  ASSERT_EQ(FLC_BoosterCreate(d2, params.c_str(), &b2), 0);

  int is_finished = 0;
  for (int it = 0; it < start_iters; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b1, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b2, &is_finished), 0);
  }

  // In-place refit with decay_rate=1.0 must not mutate bagging RNG/subset state.
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeaves(b2, data, &n_trees);
  ASSERT_EQ(FLC_BoosterRefit(b2, leaves.data(), data.nrow, n_trees), 0);

  for (int it = 0; it < 4; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b1, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b2, &is_finished), 0);
  }

  const std::vector<double> p1 = PredictRaw(b1, data);
  const std::vector<double> p2 = PredictRaw(b2, data);
  ASSERT_EQ(p1.size(), p2.size());
  for (size_t i = 0; i < p1.size(); ++i) {
    EXPECT_DOUBLE_EQ(p1[i], p2[i]);
  }
  EXPECT_EQ(SaveModelTreesOnly(b1), SaveModelTreesOnly(b2));

  ASSERT_EQ(FLC_BoosterFree(b2), 0);
  ASSERT_EQ(FLC_BoosterFree(b1), 0);
  ASSERT_EQ(FLC_DatasetFree(d2), 0);
  ASSERT_EQ(FLC_DatasetFree(d1), 0);
}

TEST(RefitBaggingByQuery, CPULambdarankSubsetAndIndexBagging) {
  const RankingData train_data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x14850001ULL);
  const RankingData refit_unequal = MakeRankingData({1, 2, 7, 15, 25, 50, 100, 100}, 4, 0x14850002ULL);
  const RankingData refit_larger = MakeRankingData(std::vector<int32_t>(30, 18), 4, 0x14850003ULL);

  // freq=3 triggers CPU subset bagging (0.7 / 3 <= 0.5); freq=1 triggers index bagging (0.7 > 0.5).
  RunRefitParityCase("cpu", "lambdarank", "gbdt", 3, 0.7, 0.9, train_data, train_data);
  RunRefitParityCase("cpu", "lambdarank", "gbdt", 1, 0.7, 0.5, train_data, train_data);
  RunRefitParityCase("cpu", "lambdarank", "gbdt", 3, 0.6, 0.0, train_data, refit_unequal);
  RunRefitParityCase("cpu", "lambdarank", "gbdt", 1, 0.6, 0.8, train_data, refit_larger);
}

TEST(RefitBaggingByQuery, CPURankXENDCGAndDartAndRegressionWithGroups) {
  const RankingData train_data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x14850004ULL);
  const RankingData refit_data = MakeRankingData({1, 3, 9, 17, 40, 80}, 4, 0x14850005ULL);

  RunRefitParityCase("cpu", "rank_xendcg", "gbdt", 3, 0.7, 0.5, train_data, refit_data);
  RunRefitParityCase("cpu", "rank_xendcg", "gbdt", 1, 0.7, 0.9, train_data, refit_data);
  RunRefitParityCase("cpu", "lambdarank", "dart", 3, 0.7, 0.5, train_data, refit_data);
  RunRefitParityCase("cpu", "regression", "gbdt", 3, 0.7, 0.5, train_data, refit_data);
}

void RunInPlaceRefitAfterBaggingResetCase(const char* device_type, bool bagging_by_query,
                                         const char* reset_param) {
  const RankingData data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x1485CAFEULL);
  const std::string params = BuildParams(device_type, "lambdarank", "gbdt", 3, 0.7, bagging_by_query, 0.5);
  DatasetHandle ds = MakeDataset(data, params);
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params.c_str(), &booster), 0);
  int is_finished = 0;
  for (int it = 0; it < 4; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  ASSERT_EQ(FLC_BoosterResetParameter(booster, reset_param), 0);
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeaves(booster, data, &n_trees);
  ASSERT_EQ(FLC_BoosterRefit(booster, leaves.data(), data.nrow, n_trees), 0);
  for (int it = 0; it < 2; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  const std::vector<double> preds = PredictRaw(booster, data);
  for (double v : preds) {
    EXPECT_TRUE(std::isfinite(v));
  }
  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

void RunInPlaceLinearTreeSubsetRefitWithNaN(const char* device_type, bool bagging_by_query) {
  RankingData data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x1485F00DULL);
  // Place NaNs in later queries so out-of-bag rows contain NaNs when subset bagging is active.
  for (int32_t q = 14; q < 20; ++q) {
    data.x[static_cast<size_t>(q * 20 + 3) * static_cast<size_t>(data.ncol) + 1] =
        std::numeric_limits<double>::quiet_NaN();
  }
  const std::string params =
      BuildParams(device_type, "lambdarank", "gbdt", 3, 0.7, bagging_by_query, 0.5) + " linear_tree=true";
  DatasetHandle ds = MakeDataset(data, params);
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params.c_str(), &booster), 0);
  int is_finished = 0;
  for (int it = 0; it < 4; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeaves(booster, data, &n_trees);
  ASSERT_EQ(FLC_BoosterRefit(booster, leaves.data(), data.nrow, n_trees), 0);
  const std::vector<double> preds_after_refit = PredictRaw(booster, data);
  for (double v : preds_after_refit) {
    EXPECT_TRUE(std::isfinite(v));
  }
  for (int it = 0; it < 2; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  const std::vector<double> preds_after_train = PredictRaw(booster, data);
  for (double v : preds_after_train) {
    EXPECT_TRUE(std::isfinite(v));
  }
  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(RefitBaggingByQuery, CPUInPlaceNoopRefitPreservesBaggingState) {
  RunInPlaceNoopRefitThenContinueCase("cpu", 1, 3);
  RunInPlaceNoopRefitThenContinueCase("cpu", 1, 4);
  RunInPlaceNoopRefitThenContinueCase("cpu", 3, 3);
  RunInPlaceNoopRefitThenContinueCase("cpu", 3, 4);
}

TEST(RefitBaggingByQuery, CPUInPlaceRefitAfterBaggingResetAndLinearSubsetNaN) {
  for (bool by_query : {false, true}) {
    RunInPlaceRefitAfterBaggingResetCase("cpu", by_query, "bagging_freq=0");
    RunInPlaceRefitAfterBaggingResetCase("cpu", by_query, "bagging_fraction=1.0");
    RunInPlaceRefitAfterBaggingResetCase("cpu", by_query, "bagging_freq=1");
    RunInPlaceLinearTreeSubsetRefitWithNaN("cpu", by_query);
  }
}

#ifdef USE_CUDA
TEST(RefitBaggingByQuery, CUDALambdarankAndRankXENDCGAndCrossDeviceParity) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const RankingData train_data = MakeRankingData(std::vector<int32_t>(20, 20), 4, 0x14850010ULL);
  const RankingData refit_unequal = MakeRankingData({1, 2, 7, 15, 25, 50, 100, 100}, 4, 0x14850011ULL);

  RunRefitParityCase("cuda", "lambdarank", "gbdt", 3, 0.7, 0.9, train_data, train_data);
  RunRefitParityCase("cuda", "lambdarank", "gbdt", 1, 0.7, 0.5, train_data, refit_unequal);
  RunRefitParityCase("cuda", "rank_xendcg", "gbdt", 3, 0.7, 0.5, train_data, refit_unequal);
  RunRefitParityCase("cuda", "lambdarank", "dart", 3, 0.7, 0.5, train_data, refit_unequal);

  RunInPlaceNoopRefitThenContinueCase("cuda", 1, 3);
  RunInPlaceNoopRefitThenContinueCase("cuda", 3, 3);
  RunInPlaceNoopRefitThenContinueCase("cuda", 3, 4);
  for (bool by_query : {false, true}) {
    RunInPlaceRefitAfterBaggingResetCase("cuda", by_query, "bagging_freq=0");
    RunInPlaceRefitAfterBaggingResetCase("cuda", by_query, "bagging_fraction=1.0");
    RunInPlaceRefitAfterBaggingResetCase("cuda", by_query, "bagging_freq=1");
    RunInPlaceLinearTreeSubsetRefitWithNaN("cuda", by_query);
  }

  // Cross-device CPU vs CUDA refit parity on the same trained model.
  const std::string cpu_params = BuildParams("cpu", "lambdarank", "gbdt", 3, 0.7, true, 0.5);
  const std::string cuda_params = BuildParams("cuda", "lambdarank", "gbdt", 3, 0.7, true, 0.5);
  DatasetHandle dtrain = MakeDataset(train_data, cpu_params);
  BoosterHandle trained = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, cpu_params.c_str(), &trained), 0);
  int is_finished = 0;
  for (int it = 0; it < 5; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(trained, &is_finished), 0);
  }
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeaves(trained, refit_unequal, &n_trees);

  DatasetHandle dcpu = MakeDataset(refit_unequal, cpu_params);
  BoosterHandle bcpu = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dcpu, cpu_params.c_str(), &bcpu), 0);
  ASSERT_EQ(FLC_BoosterMerge(bcpu, trained), 0);
  ASSERT_EQ(FLC_BoosterRefit(bcpu, leaves.data(), refit_unequal.nrow, n_trees), 0);

  DatasetHandle dcuda = MakeDataset(refit_unequal, cuda_params);
  BoosterHandle bcuda = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dcuda, cuda_params.c_str(), &bcuda), 0);
  ASSERT_EQ(FLC_BoosterMerge(bcuda, trained), 0);
  ASSERT_EQ(FLC_BoosterRefit(bcuda, leaves.data(), refit_unequal.nrow, n_trees), 0);

  const std::vector<double> p_cpu = PredictRaw(bcpu, refit_unequal);
  const std::vector<double> p_cuda = PredictRaw(bcuda, refit_unequal);
  ASSERT_EQ(p_cpu.size(), p_cuda.size());
  for (size_t i = 0; i < p_cpu.size(); ++i) {
    EXPECT_NEAR(p_cpu[i], p_cuda[i], 1e-6);
  }

  ASSERT_EQ(FLC_BoosterFree(bcuda), 0);
  ASSERT_EQ(FLC_BoosterFree(bcpu), 0);
  ASSERT_EQ(FLC_BoosterFree(trained), 0);
  ASSERT_EQ(FLC_DatasetFree(dcuda), 0);
  ASSERT_EQ(FLC_DatasetFree(dcpu), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}
#endif  // USE_CUDA

}  // namespace
