/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

#ifdef USE_CUDA
bool HasCUDADevice() {
  int usable = 0;
  if (FLC_HasCUDAPredictor(&usable) != 0 || usable == 0) {
    return false;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}
#endif

DatasetHandle MakeDatasetF64(const std::vector<double>& x, int32_t nrow, int32_t ncol,
                             const std::vector<float>& y, const char* params,
                             const std::vector<float>* weights = nullptr,
                             const std::vector<int32_t>* eras = nullptr,
                             const std::vector<double>* init_score = nullptr) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  if (ds == nullptr) return nullptr;
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), static_cast<int>(y.size()), C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  if (weights != nullptr) {
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "weight", weights->data(), static_cast<int>(weights->size()),
                                     C_API_DTYPE_FLOAT32))
        << FLC_GetLastError();
  }
  if (eras != nullptr) {
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "era", eras->data(), static_cast<int>(eras->size()),
                                     C_API_DTYPE_INT32))
        << FLC_GetLastError();
  }
  if (init_score != nullptr) {
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "init_score", init_score->data(), static_cast<int>(init_score->size()),
                                     C_API_DTYPE_FLOAT64))
        << FLC_GetLastError();
  }
  return ds;
}

std::vector<double> PredictMat(BoosterHandle b, const std::vector<double>& x, int32_t nrow, int32_t ncol,
                               int pred_type = C_API_PREDICT_NORMAL) {
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterCalcNumPredict(b, nrow, pred_type, 0, -1, &out_len)) << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(out_len), 0.0);
  int64_t actual = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(b, x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, pred_type, 0, -1,
                                        "num_threads=1", &actual, out.data()))
      << FLC_GetLastError();
  EXPECT_EQ(actual, out_len);
  return out;
}

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT_EQ(a.size(), b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void VerifyFailedFirstUpdateRollback(const std::string& device, bool vector_leaf,
                                     const std::string& quant_mode,
                                     const std::string& extra_params = "") {
  constexpr int32_t kN = 1200;
  constexpr int32_t kF = 4;
  std::mt19937 rng(0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> x(static_cast<size_t>(kN) * kF);
  for (double& v : x) {
    v = normal(rng);
  }
  std::vector<float> y(vector_leaf ? static_cast<size_t>(kN) * 2 : static_cast<size_t>(kN));
  for (int32_t i = 0; i < kN; ++i) {
    const double y0 = x[static_cast<size_t>(i) * kF] + 10.0 + normal(rng);
    y[static_cast<size_t>(i)] = static_cast<float>(y0);
    if (vector_leaf) {
      y[static_cast<size_t>(kN) + static_cast<size_t>(i)] =
          static_cast<float>(-0.5 * x[static_cast<size_t>(i) * kF + 1] + 5.0 + normal(rng));
    }
  }
  std::vector<int32_t> era(static_cast<size_t>(kN));
  for (int32_t i = 0; i < kN; ++i) {
    era[static_cast<size_t>(i)] = i / 100;
  }

  std::string params = std::string("objective=") + (vector_leaf ? "multi_regression num_class=2" : "regression") +
                       " tree_mode=" + (vector_leaf ? "vector_leaf" : "scalar") +
                       " era_split_mode=mean device_type=" + device +
                       " quant_mode=" + quant_mode +
                       " verbosity=-1 seed=1 deterministic=true num_threads=1 free_raw_data=false " + extra_params;

  DatasetHandle ds_retry = MakeDatasetF64(x, kN, kF, y, params.c_str());
  DatasetHandle val_retry = MakeDatasetF64(x, kN, kF, y, params.c_str(), nullptr, &era);
  ASSERT_NE(ds_retry, nullptr);
  ASSERT_NE(val_retry, nullptr);

  BoosterHandle booster_retry = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds_retry, params.c_str(), &booster_retry)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterAddValidData(booster_retry, val_retry)) << FLC_GetLastError();

  // Two failed first updates must leave train & valid scores and learner state cleanly un-shifted.
  int is_finished = 0;
  for (int attempt = 0; attempt < 2; ++attempt) {
    EXPECT_NE(0, FLC_BoosterUpdateOneIter(booster_retry, &is_finished));
  }
  ASSERT_EQ(0, FLC_DatasetSetField(ds_retry, "era", era.data(), static_cast<int>(era.size()), C_API_DTYPE_INT32))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster_retry, &is_finished)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster_retry, &is_finished)) << FLC_GetLastError();

  DatasetHandle ds_fresh = MakeDatasetF64(x, kN, kF, y, params.c_str(), nullptr, &era);
  DatasetHandle val_fresh = MakeDatasetF64(x, kN, kF, y, params.c_str(), nullptr, &era);
  ASSERT_NE(ds_fresh, nullptr);
  ASSERT_NE(val_fresh, nullptr);

  BoosterHandle booster_fresh = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds_fresh, params.c_str(), &booster_fresh)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterAddValidData(booster_fresh, val_fresh)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster_fresh, &is_finished)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster_fresh, &is_finished)) << FLC_GetLastError();

  const std::vector<double> pred_retry = PredictMat(booster_retry, x, kN, kF);
  const std::vector<double> pred_fresh = PredictMat(booster_fresh, x, kN, kF);
  EXPECT_EQ(0.0, MaxAbsDiff(pred_retry, pred_fresh))
      << "device=" << device << " vector_leaf=" << vector_leaf << " quant_mode=" << quant_mode;

  // Verify validation score updater was also rolled back cleanly.
  int eval_len_retry = 0;
  int eval_len_fresh = 0;
  double eval_retry[4] = {0.0, 0.0, 0.0, 0.0};
  double eval_fresh[4] = {0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(0, FLC_BoosterGetEval(booster_retry, 1, &eval_len_retry, eval_retry)) << FLC_GetLastError();
  ASSERT_EQ(0, FLC_BoosterGetEval(booster_fresh, 1, &eval_len_fresh, eval_fresh)) << FLC_GetLastError();
  ASSERT_EQ(eval_len_retry, eval_len_fresh);
  for (int i = 0; i < eval_len_retry; ++i) {
    EXPECT_DOUBLE_EQ(eval_retry[i], eval_fresh[i]);
  }

  FLC_BoosterFree(booster_retry);
  FLC_BoosterFree(booster_fresh);
  FLC_DatasetFree(ds_retry);
  FLC_DatasetFree(val_retry);
  FLC_DatasetFree(ds_fresh);
  FLC_DatasetFree(val_fresh);
}

#ifdef USE_CUDA
void VerifyNoEmptyLeavesCUDA(int seed, bool vector_leaf, const std::string& extra_params = "") {
  std::mt19937 rng(static_cast<uint32_t>(seed));
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> uni01(0.0, 1.0);
  std::uniform_real_distribution<double> wdist(0.1, 3.0);
  std::uniform_int_distribution<int> cdist(0, 2);

  const int32_t n = (seed % 2 == 0) ? 200 : 600;
  constexpr int32_t kF = 3;
  std::vector<double> x(static_cast<size_t>(n) * kF);
  for (double& v : x) {
    v = (uni01(rng) < 0.1) ? std::numeric_limits<double>::quiet_NaN() : normal(rng);
  }
  std::vector<float> y(static_cast<size_t>(n));
  std::vector<float> w(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    y[static_cast<size_t>(i)] = static_cast<float>(cdist(rng));
    w[static_cast<size_t>(i)] = static_cast<float>(wdist(rng));
  }

  std::string params = std::string("objective=multiclass num_class=3 device_type=cuda quant_mode=none ") +
                       "tree_mode=" + (vector_leaf ? "vector_leaf" : "scalar") +
                       " extra_trees=true extra_seed=" + std::to_string(seed) +
                       " num_leaves=60 min_data_in_leaf=1 min_sum_hessian_in_leaf=0.0 lambda_l2=0.0 verbosity=-1 " +
                       extra_params;
  DatasetHandle ds = MakeDatasetF64(x, n, kF, y, params.c_str(), &w);
  ASSERT_NE(ds, nullptr);
  BoosterHandle b = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &b)) << FLC_GetLastError();
  int is_finished = 0;
  for (int it = 0; it < 4 && !is_finished; ++it) {
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b, &is_finished)) << FLC_GetLastError();
  }

  int num_trees = 0;
  ASSERT_EQ(0, FLC_BoosterNumberOfTotalModel(b, &num_trees)) << FLC_GetLastError();
  int64_t model_len = 0;
  ASSERT_EQ(0, FLC_BoosterSaveModelToString(b, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &model_len, nullptr))
      << FLC_GetLastError();
  std::string model_str(static_cast<size_t>(model_len), '\0');
  ASSERT_EQ(0, FLC_BoosterSaveModelToString(
      b, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, model_len, &model_len, &model_str[0]))
      << FLC_GetLastError();
  std::vector<int> declared_num_leaves;
  std::istringstream iss(model_str);
  std::string line;
  while (std::getline(iss, line)) {
    constexpr const char* kPrefix = "num_leaves=";
    if (line.rfind(kPrefix, 0) == 0) {
      declared_num_leaves.push_back(std::stoi(line.substr(11)));
    }
  }
  ASSERT_EQ(static_cast<int>(declared_num_leaves.size()), num_trees);

  const std::vector<double> leaf_preds = PredictMat(b, x, n, kF, C_API_PREDICT_LEAF_INDEX);
  for (int t = 0; t < num_trees; ++t) {
    std::set<int> used_leaves;
    for (int32_t i = 0; i < n; ++i) {
      const int lid = static_cast<int>(leaf_preds[static_cast<size_t>(i) * num_trees + t]);
      used_leaves.insert(lid);
    }
    EXPECT_EQ(static_cast<int>(used_leaves.size()), declared_num_leaves[static_cast<size_t>(t)])
        << "Empty leaf detected on seed=" << seed << " vector_leaf=" << vector_leaf << " tree=" << t;
  }

  FLC_BoosterFree(b);
  FLC_DatasetFree(ds);
}

void VerifyQuantPathSmoothParity(int seed, bool vector_leaf, bool uniform_weights) {
  constexpr int32_t kN = 240;
  std::mt19937 rng(static_cast<uint32_t>(seed));
  std::uniform_int_distribution<int> xdist(0, 19);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> wdist(0.1, 3.0);

  std::vector<double> x(static_cast<size_t>(kN));
  for (double& v : x) {
    v = static_cast<double>(xdist(rng));
  }
  std::vector<float> w(static_cast<size_t>(kN));
  if (uniform_weights) {
    for (float& v : w) {
      v = static_cast<float>(wdist(rng));
    }
  } else {
    for (int32_t i = 0; i < kN; ++i) {
      w[static_cast<size_t>(i)] = (i < 120) ? 1.0f : ((i < 180) ? 2.0f : 4.0f);
    }
    std::shuffle(w.begin(), w.end(), rng);
  }
  std::vector<float> y(vector_leaf ? static_cast<size_t>(kN) * 2 : static_cast<size_t>(kN));
  for (int32_t i = 0; i < kN; ++i) {
    y[static_cast<size_t>(i)] = static_cast<float>(x[static_cast<size_t>(i)] * 0.3 + normal(rng));
    if (vector_leaf) {
      y[static_cast<size_t>(kN) + static_cast<size_t>(i)] =
          static_cast<float>(-x[static_cast<size_t>(i)] * 0.2 + normal(rng));
    }
  }

  auto run_device = [&](const char* dev) {
    std::string params =
        std::string("objective=") + (vector_leaf ? "multi_regression num_class=2" : "regression") +
        " tree_mode=" + (vector_leaf ? "vector_leaf" : "scalar") +
        " device_type=" + dev +
        " use_quantized_grad=true quant_mode=stochastic num_grad_quant_bins=4"
        " num_leaves=2 path_smooth=20.0 min_data_in_leaf=5 min_sum_hessian_in_leaf=0"
        " learning_rate=1.0 boost_from_average=false verbosity=-1 seed=0 num_threads=1";
    DatasetHandle ds = MakeDatasetF64(x, kN, 1, y, params.c_str(), &w);
    BoosterHandle b = nullptr;
    EXPECT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &b)) << FLC_GetLastError();
    int is_finished = 0;
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(b, &is_finished)) << FLC_GetLastError();
    std::vector<double> pred = PredictMat(b, x, kN, 1);
    FLC_BoosterFree(b);
    FLC_DatasetFree(ds);
    return pred;
  };

  const std::vector<double> pred_cpu = run_device("cpu");
  const std::vector<double> pred_cuda = run_device("cuda");
  EXPECT_LT(MaxAbsDiff(pred_cpu, pred_cuda), 1e-6)
      << "seed=" << seed << " vector_leaf=" << vector_leaf << " uniform_weights=" << uniform_weights;
}
#endif

}  // namespace

TEST(GBDTInitRollback, FailedFirstUpdateScalarCPU) {
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "none");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "fixedpoint");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "stochastic");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "none",
                                  "bagging_freq=1 bagging_fraction=0.75");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "none",
                                  "feature_fraction_bylevel=0.5");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/false, "none",
                                  "boosting=dart drop_rate=0.2");
}

TEST(GBDTInitRollback, FailedFirstUpdateVectorLeafCPU) {
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/true, "none");
  VerifyFailedFirstUpdateRollback("cpu", /*vector_leaf=*/true, "fixedpoint");
}

#ifdef USE_CUDA
TEST(GBDTInitRollback, FailedFirstUpdateScalarCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device";
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "none");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "fixedpoint");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "stochastic");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "none",
                                  "bagging_freq=1 bagging_fraction=0.75");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "none",
                                  "feature_fraction_bylevel=0.5");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/false, "none",
                                  "boosting=dart drop_rate=0.2");
}

TEST(GBDTInitRollback, FailedFirstUpdateVectorLeafCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device";
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/true, "none");
  VerifyFailedFirstUpdateRollback("cuda", /*vector_leaf=*/true, "fixedpoint");
}

TEST(CUDAEmptySplitUndo, ScalarAndVectorLeafNoEmptyLeaves) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device";
  for (int seed : {56, 48, 54}) {
    VerifyNoEmptyLeavesCUDA(seed, /*vector_leaf=*/false);
    VerifyNoEmptyLeavesCUDA(seed, /*vector_leaf=*/true);
  }
  // Also cover depth-limited batched level-wise prefix and classic per-split path.
  VerifyNoEmptyLeavesCUDA(56, /*vector_leaf=*/false, "max_depth=6");
  VerifyNoEmptyLeavesCUDA(48, /*vector_leaf=*/true, "max_depth=6");
}

TEST(QuantPathSmoothParity, ScalarAndVectorLeafExactAndUniformWeights) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device";
  for (int seed : {0, 1, 7, 19, 36}) {
    VerifyQuantPathSmoothParity(seed, /*vector_leaf=*/false, /*uniform_weights=*/false);
    VerifyQuantPathSmoothParity(seed, /*vector_leaf=*/false, /*uniform_weights=*/true);
    VerifyQuantPathSmoothParity(seed, /*vector_leaf=*/true, /*uniform_weights=*/false);
    VerifyQuantPathSmoothParity(seed, /*vector_leaf=*/true, /*uniform_weights=*/true);
  }
}
#endif
