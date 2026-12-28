/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<double> MakeFeatureMatrix(int n_rows, int n_cols, int seed_offset, bool with_cat) {
  std::vector<double> x(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  for (int i = 0; i < n_rows; ++i) {
    for (int j = 0; j < n_cols; ++j) {
      if (with_cat && j == 0) {
        x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] =
            static_cast<double>((i + seed_offset) % 5);
      } else {
        x[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] =
            std::sin(static_cast<double>(i + seed_offset) * 0.17 * (j + 1) + 0.3 * j);
      }
    }
  }
  return x;
}

DatasetHandle MakeDataset(const std::vector<double>& x,
                          int n_rows,
                          int n_cols,
                          const std::vector<float>& y,
                          const char* ds_params) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(
      FLC_DatasetCreateFromMat(
          x.data(),
          C_API_DTYPE_FLOAT64,
          n_rows,
          n_cols,
          1,
          ds_params,
          nullptr,
          &ds),
      0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  return ds;
}

std::string SaveModelString(BoosterHandle booster, int start_iter = 0, int num_iter = -1) {
  int64_t out_len = 0;
  std::vector<char> buf(65536);
  EXPECT_EQ(
      FLC_BoosterSaveModelToString(
          booster, start_iter, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
          static_cast<int64_t>(buf.size()), &out_len, buf.data()),
      0)
      << FLC_GetLastError();
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(
        FLC_BoosterSaveModelToString(
            booster, start_iter, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
            static_cast<int64_t>(buf.size()), &out_len, buf.data()),
        0)
        << FLC_GetLastError();
  }
  return std::string(buf.data());
}

std::string DumpModelJson(BoosterHandle booster, int start_iter = 0, int num_iter = -1) {
  int64_t out_len = 0;
  std::vector<char> buf(65536);
  EXPECT_EQ(
      FLC_BoosterDumpModel(
          booster, start_iter, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
          static_cast<int64_t>(buf.size()), &out_len, buf.data()),
      0)
      << FLC_GetLastError();
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(
        FLC_BoosterDumpModel(
            booster, start_iter, num_iter, C_API_FEATURE_IMPORTANCE_SPLIT,
            static_cast<int64_t>(buf.size()), &out_len, buf.data()),
        0)
        << FLC_GetLastError();
  }
  return std::string(buf.data());
}

std::string GetLoadedParamJson(BoosterHandle booster) {
  int64_t out_len = 0;
  std::vector<char> buf(65536);
  EXPECT_EQ(
      FLC_BoosterGetLoadedParam(
          booster, static_cast<int64_t>(buf.size()), &out_len, buf.data()),
      0)
      << FLC_GetLastError();
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(
        FLC_BoosterGetLoadedParam(
            booster, static_cast<int64_t>(buf.size()), &out_len, buf.data()),
        0)
        << FLC_GetLastError();
  }
  return std::string(buf.data());
}

std::vector<double> PredictMat(BoosterHandle booster,
                               const std::vector<double>& x,
                               int n_rows,
                               int n_cols,
                               int predict_type,
                               int start_iter = 0,
                               int num_iter = -1) {
  int64_t expected_len = 0;
  EXPECT_EQ(
      FLC_BoosterCalcNumPredict(
          booster, n_rows, predict_type, start_iter, num_iter, &expected_len),
      0)
      << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(expected_len), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(
      FLC_BoosterPredictForMat(
          booster,
          x.data(),
          C_API_DTYPE_FLOAT64,
          n_rows,
          n_cols,
          1,
          predict_type,
          start_iter,
          num_iter,
          "num_threads=2",
          &out_len,
          out.data()),
      0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, expected_len);
  return out;
}

void ExpectBitIdenticalVectors(const std::vector<double>& a, const std::vector<double>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t bits_a = 0;
    uint64_t bits_b = 0;
    std::memcpy(&bits_a, &a[i], sizeof(double));
    std::memcpy(&bits_b, &b[i], sizeof(double));
    EXPECT_EQ(bits_a, bits_b) << "Mismatch at index " << i << " (" << a[i] << " vs " << b[i] << ")";
  }
}

void TrainIters(BoosterHandle bst, int iters) {
  for (int i = 0; i < iters; ++i) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst, &finished), 0) << FLC_GetLastError();
  }
}

}  // namespace

TEST(BoosterClone, RegressionParityIndependenceAndDetachment) {
  const int n_rows = 200;
  const int n_cols = 4;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 0, false);
  auto x_test = MakeFeatureMatrix(50, n_cols, 1000, false);
  std::vector<float> y(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = static_cast<float>(x_train[i * n_cols] * 2.0 - x_train[i * n_cols + 1] + 0.1 * (i % 7));
  }

  DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 verbose=-1");
  BoosterHandle src = nullptr;
  const char* params =
      "objective=regression num_leaves=15 min_data_in_leaf=5 learning_rate=0.1 "
      "monotone_constraints=1,0,-1,0 num_threads=2 deterministic=true seed=42 device=cpu verbose=-1";
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
  TrainIters(src, 15);

  BoosterHandle cloned = nullptr;
  ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();
  ASSERT_NE(cloned, nullptr);

  const std::string src_str = SaveModelString(src);
  const std::string clone_str = SaveModelString(cloned);
  EXPECT_EQ(clone_str, src_str);
  EXPECT_EQ(DumpModelJson(cloned), DumpModelJson(src));

  // Verify loaded parameters match text round-trip.
  BoosterHandle text_reloaded = nullptr;
  int text_iters = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(src_str.c_str(), &text_iters, &text_reloaded), 0)
      << FLC_GetLastError();
  EXPECT_EQ(GetLoadedParamJson(cloned), GetLoadedParamJson(text_reloaded));

  // Bit-identical predictions across normal, raw, leaf, and contrib modes.
  for (int ptype : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                    C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 50, n_cols, ptype),
        PredictMat(src, x_test, 50, n_cols, ptype));
  }

  // Detached from training data: UpdateOneIter must fail cleanly.
  int finished = 0;
  EXPECT_NE(FLC_BoosterUpdateOneIter(cloned, &finished), 0);

  // Mutating clone leaf must not mutate source.
  double orig_leaf = 0.0;
  ASSERT_EQ(FLC_BoosterGetLeafValue(src, 0, 0, &orig_leaf), 0);
  ASSERT_EQ(FLC_BoosterSetLeafValue(cloned, 0, 0, orig_leaf + 123.5), 0);
  double src_leaf_after = 0.0;
  ASSERT_EQ(FLC_BoosterGetLeafValue(src, 0, 0, &src_leaf_after), 0);
  EXPECT_EQ(src_leaf_after, orig_leaf);

  // Restore leaf, free source & dataset, and ensure clone remains fully usable.
  ASSERT_EQ(FLC_BoosterSetLeafValue(cloned, 0, 0, orig_leaf), 0);
  const auto expected_pred = PredictMat(src, x_test, 50, n_cols, C_API_PREDICT_NORMAL);
  ASSERT_EQ(FLC_BoosterFree(src), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);

  ExpectBitIdenticalVectors(
      PredictMat(cloned, x_test, 50, n_cols, C_API_PREDICT_NORMAL),
      expected_pred);
  EXPECT_EQ(SaveModelString(cloned), src_str);

  ASSERT_EQ(FLC_BoosterFree(text_reloaded), 0);
  ASSERT_EQ(FLC_BoosterFree(cloned), 0);
}

TEST(BoosterClone, MulticlassSlicingAndEdgeBounds) {
  const int n_rows = 240;
  const int n_cols = 4;
  const int num_class = 4;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 7, false);
  auto x_test = MakeFeatureMatrix(40, n_cols, 500, false);
  std::vector<float> y(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = static_cast<float>(i % num_class);
  }

  DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 verbose=-1");
  BoosterHandle src = nullptr;
  const char* params =
      "objective=multiclass num_class=4 num_leaves=7 min_data_in_leaf=5 "
      "learning_rate=0.1 num_threads=2 deterministic=true seed=11 device=cpu verbose=-1";
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
  TrainIters(src, 18);

  const std::vector<std::pair<int, int>> slices = {
      {0, -1},
      {0, 7},
      {5, 8},
      {-5, 6},
      {18, 5},
      {100, 10},
  };

  for (const auto& slice : slices) {
    const int start_iter = slice.first;
    const int num_iter = slice.second;
    BoosterHandle cloned = nullptr;
    ASSERT_EQ(FLC_BoosterClone(src, start_iter, num_iter, &cloned), 0) << FLC_GetLastError();

    const std::string expected_str = SaveModelString(src, start_iter, num_iter);
    BoosterHandle reloaded = nullptr;
    int reloaded_iters = 0;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(expected_str.c_str(), &reloaded_iters, &reloaded), 0)
        << FLC_GetLastError();

    int cloned_iters = -1;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(cloned, &cloned_iters), 0);
    EXPECT_EQ(cloned_iters, reloaded_iters);

    int cloned_classes = -1;
    ASSERT_EQ(FLC_BoosterGetNumClasses(cloned, &cloned_classes), 0);
    EXPECT_EQ(cloned_classes, num_class);

    EXPECT_EQ(SaveModelString(cloned), SaveModelString(reloaded));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 40, n_cols, C_API_PREDICT_NORMAL),
        PredictMat(reloaded, x_test, 40, n_cols, C_API_PREDICT_NORMAL));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 40, n_cols, C_API_PREDICT_RAW_SCORE),
        PredictMat(reloaded, x_test, 40, n_cols, C_API_PREDICT_RAW_SCORE));

    ASSERT_EQ(FLC_BoosterFree(reloaded), 0);
    ASSERT_EQ(FLC_BoosterFree(cloned), 0);
  }

  // INT_MAX bounds must not overflow signed 32-bit arithmetic.
  {
    BoosterHandle cloned_all = nullptr;
    ASSERT_EQ(FLC_BoosterClone(src, 0, std::numeric_limits<int>::max(), &cloned_all), 0)
        << FLC_GetLastError();
    int cloned_iters = -1;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(cloned_all, &cloned_iters), 0);
    EXPECT_EQ(cloned_iters, 18);
    EXPECT_EQ(SaveModelString(cloned_all), SaveModelString(src));
    ASSERT_EQ(FLC_BoosterFree(cloned_all), 0);

    BoosterHandle cloned_empty = nullptr;
    ASSERT_EQ(
        FLC_BoosterClone(
            src, std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), &cloned_empty),
        0)
        << FLC_GetLastError();
    cloned_iters = -1;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(cloned_empty, &cloned_iters), 0);
    EXPECT_EQ(cloned_iters, 0);
    ASSERT_EQ(FLC_BoosterFree(cloned_empty), 0);
  }

  ASSERT_EQ(FLC_BoosterFree(src), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(BoosterClone, BinaryRFAndDARTParity) {
  const int n_rows = 200;
  const int n_cols = 5;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 19, true);
  auto x_test = MakeFeatureMatrix(45, n_cols, 900, true);
  std::vector<float> y(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = (x_train[i * n_cols + 1] + 0.3 * x_train[i * n_cols] > 0.5) ? 1.0f : 0.0f;
  }

  const std::vector<const char*> configs = {
      "objective=binary boosting=gbdt num_leaves=11 min_data_in_leaf=5 "
      "learning_rate=0.1 num_threads=2 deterministic=true seed=3 device=cpu verbose=-1",
      "objective=binary boosting=rf bagging_freq=1 bagging_fraction=0.8 feature_fraction=0.8 "
      "num_leaves=11 min_data_in_leaf=5 num_threads=2 deterministic=true seed=3 device=cpu verbose=-1",
      "objective=binary boosting=dart drop_rate=0.25 num_leaves=11 min_data_in_leaf=5 "
      "learning_rate=0.1 num_threads=2 deterministic=true seed=3 device=cpu verbose=-1",
  };

  for (const char* params : configs) {
    DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 categorical_feature=0 verbose=-1");
    BoosterHandle src = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
    TrainIters(src, 12);

    BoosterHandle cloned = nullptr;
    ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();

    EXPECT_EQ(SaveModelString(cloned), SaveModelString(src));
    EXPECT_EQ(DumpModelJson(cloned), DumpModelJson(src));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 45, n_cols, C_API_PREDICT_NORMAL),
        PredictMat(src, x_test, 45, n_cols, C_API_PREDICT_NORMAL));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 45, n_cols, C_API_PREDICT_RAW_SCORE),
        PredictMat(src, x_test, 45, n_cols, C_API_PREDICT_RAW_SCORE));

    ASSERT_EQ(FLC_BoosterFree(cloned), 0);
    ASSERT_EQ(FLC_BoosterFree(src), 0);
    ASSERT_EQ(FLC_DatasetFree(ds), 0);
  }
}

TEST(BoosterClone, LinearTreeAndParallelClonePath) {
  const int n_rows = 200;
  const int n_cols = 4;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 31, false);
  auto x_test = MakeFeatureMatrix(40, n_cols, 700, false);
  std::vector<float> y(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = static_cast<float>(3.0 * x_train[i * n_cols] - 1.5 * x_train[i * n_cols + 2]);
  }

  // Linear tree model
  {
    DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 linear_tree=true verbose=-1");
    BoosterHandle src = nullptr;
    const char* params =
        "objective=regression linear_tree=true num_leaves=7 min_data_in_leaf=10 "
        "learning_rate=0.1 num_threads=2 deterministic=true seed=5 device=cpu verbose=-1";
    ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
    TrainIters(src, 10);

    BoosterHandle cloned = nullptr;
    ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();

    int is_linear = 0;
    ASSERT_EQ(FLC_BoosterGetLinear(cloned, &is_linear), 0);
    EXPECT_EQ(is_linear, 1);
    EXPECT_EQ(SaveModelString(cloned), SaveModelString(src));
    EXPECT_EQ(DumpModelJson(cloned), DumpModelJson(src));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 40, n_cols, C_API_PREDICT_NORMAL),
        PredictMat(src, x_test, 40, n_cols, C_API_PREDICT_NORMAL));

    ASSERT_EQ(FLC_BoosterFree(cloned), 0);
    ASSERT_EQ(FLC_BoosterFree(src), 0);
    ASSERT_EQ(FLC_DatasetFree(ds), 0);
  }

  // Parallel clone path (>= 64 trees)
  {
    DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 verbose=-1");
    BoosterHandle src = nullptr;
    const char* params =
        "objective=regression num_leaves=7 min_data_in_leaf=5 "
        "learning_rate=0.05 num_threads=2 deterministic=true seed=9 device=cpu verbose=-1";
    ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
    TrainIters(src, 70);

    BoosterHandle cloned = nullptr;
    ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();

    EXPECT_EQ(SaveModelString(cloned), SaveModelString(src));
    EXPECT_EQ(DumpModelJson(cloned), DumpModelJson(src));
    ExpectBitIdenticalVectors(
        PredictMat(cloned, x_test, 40, n_cols, C_API_PREDICT_NORMAL),
        PredictMat(src, x_test, 40, n_cols, C_API_PREDICT_NORMAL));

    ASSERT_EQ(FLC_BoosterFree(cloned), 0);
    ASSERT_EQ(FLC_BoosterFree(src), 0);
    ASSERT_EQ(FLC_DatasetFree(ds), 0);
  }
}

TEST(BoosterClone, ZeroTreeAndNullArguments) {
  const int n_rows = 60;
  const int n_cols = 3;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 0, false);
  std::vector<float> y(n_rows, 1.0f);
  DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=31 verbose=-1");
  BoosterHandle src = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, "objective=regression device=cpu verbose=-1", &src), 0)
      << FLC_GetLastError();

  BoosterHandle cloned = nullptr;
  ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();
  int iters = -1;
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(cloned, &iters), 0);
  EXPECT_EQ(iters, 0);
  EXPECT_EQ(SaveModelString(cloned), SaveModelString(src));

  // Null argument checks
  BoosterHandle dummy = nullptr;
  EXPECT_NE(FLC_BoosterClone(nullptr, 0, -1, &dummy), 0);
  EXPECT_NE(FLC_BoosterClone(src, 0, -1, nullptr), 0);

  ASSERT_EQ(FLC_BoosterFree(cloned), 0);
  ASSERT_EQ(FLC_BoosterFree(src), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(BoosterClone, VectorLeafModelAndEmptyRangePreservesLayout) {
  const std::string model_str =
      "tree\n"
      "version=v4\n"
      "num_class=3\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=1\n"
      "objective=multi_regression num_class:3\n"
      "feature_names=Column_0 Column_1\n"
      "feature_infos=[-1:1] [-1:1]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1.5\n"
      "threshold=0.25\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value_dim=3\n"
      "leaf_value=1.25 -0.5 2.75 -1.5 3.25 0.125\n"
      "leaf_weight=10 12\n"
      "leaf_count=10 12\n"
      "internal_value=0\n"
      "internal_weight=22\n"
      "internal_count=22\n"
      "is_linear=0\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n"
      "\n"
      "feature_importances:\n"
      "Column_0=1\n"
      "\n"
      "parameters:\n"
      "[objective: multi_regression]\n"
      "[num_class: 3]\n"
      "[tree_mode: vector_leaf]\n"
      "\n"
      "end of parameters\n";

  BoosterHandle src = nullptr;
  int loaded_iters = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(model_str.c_str(), &loaded_iters, &src), 0)
      << FLC_GetLastError();
  ASSERT_EQ(loaded_iters, 1);

  std::vector<double> x_test = {-0.5, 0.1, 0.5, -0.2, 0.25, 0.9};

  // Full clone preserves vector-leaf dim, predictions, and serialized text.
  BoosterHandle full_clone = nullptr;
  ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &full_clone), 0) << FLC_GetLastError();
  int dim = 0;
  ASSERT_EQ(FLC_BoosterGetLeafValueDim(full_clone, &dim), 0);
  EXPECT_EQ(dim, 3);
  EXPECT_EQ(SaveModelString(full_clone), SaveModelString(src));
  EXPECT_EQ(DumpModelJson(full_clone), DumpModelJson(src));
  ExpectBitIdenticalVectors(
      PredictMat(full_clone, x_test, 3, 2, C_API_PREDICT_NORMAL),
      PredictMat(src, x_test, 3, 2, C_API_PREDICT_NORMAL));

  // Empty range clone still preserves multi-output vector-leaf layout.
  BoosterHandle empty_clone = nullptr;
  ASSERT_EQ(FLC_BoosterClone(src, 5, 2, &empty_clone), 0) << FLC_GetLastError();
  int empty_dim = 0;
  int empty_classes = 0;
  int empty_iters = -1;
  ASSERT_EQ(FLC_BoosterGetLeafValueDim(empty_clone, &empty_dim), 0);
  ASSERT_EQ(FLC_BoosterGetNumClasses(empty_clone, &empty_classes), 0);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(empty_clone, &empty_iters), 0);
  EXPECT_EQ(empty_dim, 3);
  EXPECT_EQ(empty_classes, 3);
  EXPECT_EQ(empty_iters, 0);
  const auto empty_preds = PredictMat(empty_clone, x_test, 3, 2, C_API_PREDICT_NORMAL);
  ASSERT_EQ(empty_preds.size(), 9u);
  for (double v : empty_preds) {
    EXPECT_EQ(v, 0.0);
  }

  ASSERT_EQ(FLC_BoosterFree(empty_clone), 0);
  ASSERT_EQ(FLC_BoosterFree(full_clone), 0);
  ASSERT_EQ(FLC_BoosterFree(src), 0);
}

TEST(BoosterClone, ConcurrentCloneAndPredContrib) {
  const int n_rows = 200;
  const int n_cols = 4;
  auto x_train = MakeFeatureMatrix(n_rows, n_cols, 13, false);
  auto x_test = MakeFeatureMatrix(40, n_cols, 400, false);
  std::vector<float> y(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = static_cast<float>(x_train[i * n_cols] - x_train[i * n_cols + 1]);
  }
  DatasetHandle ds = MakeDataset(x_train, n_rows, n_cols, y, "max_bin=63 verbose=-1");
  BoosterHandle src = nullptr;
  const char* params =
      "objective=regression num_leaves=11 min_data_in_leaf=5 learning_rate=0.1 "
      "num_threads=1 deterministic=true seed=42 device=cpu verbose=-1";
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
  TrainIters(src, 20);

  const std::string expected_str = SaveModelString(src);

  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    if (t % 2 == 0) {
      threads.emplace_back([src, &expected_str]() {
        for (int r = 0; r < 5; ++r) {
          BoosterHandle cloned = nullptr;
          ASSERT_EQ(FLC_BoosterClone(src, 0, -1, &cloned), 0) << FLC_GetLastError();
          EXPECT_EQ(SaveModelString(cloned), expected_str);
          ASSERT_EQ(FLC_BoosterFree(cloned), 0);
        }
      });
    } else {
      threads.emplace_back([src, &x_test]() {
        for (int r = 0; r < 5; ++r) {
          auto contrib = PredictMat(src, x_test, 40, n_cols, C_API_PREDICT_CONTRIB);
          EXPECT_EQ(contrib.size(), static_cast<size_t>(40 * (n_cols + 1)));
        }
      });
    }
  }
  for (auto& th : threads) {
    th.join();
  }

  ASSERT_EQ(FLC_BoosterFree(src), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(BoosterRefitMany, MatchesSeparateRefits) {
  const int n_rows = 300;
  const int n_cols = 4;
  const auto x = MakeFeatureMatrix(n_rows, n_cols, 7, false);
  std::vector<float> y(n_rows);
  std::vector<float> targets(2 * n_rows);
  for (int i = 0; i < n_rows; ++i) {
    y[i] = static_cast<float>(x[i * n_cols] - x[i * n_cols + 1]);
    targets[i] = 2.0f * y[i] + 1.0f;
    targets[n_rows + i] = y[i] * y[i];
  }
  DatasetHandle ds = MakeDataset(x, n_rows, n_cols, y, "verbose=-1");
  const char* params = "objective=regression num_leaves=7 min_data_in_leaf=5 verbose=-1 refit_decay_rate=0.3";
  BoosterHandle src = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &src), 0) << FLC_GetLastError();
  int finished = 0;
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(src, &finished), 0) << FLC_GetLastError();
  }
  const std::string src_text = SaveModelString(src);

  const auto leaves = PredictMat(src, x, n_rows, n_cols, C_API_PREDICT_LEAF_INDEX);
  const std::vector<int32_t> leaf_preds(leaves.begin(), leaves.end());
  const int32_t num_trees = static_cast<int32_t>(leaf_preds.size()) / n_rows;

  BoosterHandle from_leaves[2] = {nullptr, nullptr};
  BoosterHandle from_matrix[2] = {nullptr, nullptr};
  ASSERT_EQ(LGBM_BoosterRefitMany(src, leaf_preds.data(), n_rows, num_trees, ds, params, targets.data(), 2,
                                  from_leaves), 0) << FLC_GetLastError();
  ASSERT_EQ(LGBM_BoosterRefitManyForMat(src, x.data(), C_API_DTYPE_FLOAT64, n_rows, n_cols, 1, "", ds, params,
                                        targets.data(), 2, from_matrix), 0) << FLC_GetLastError();
  EXPECT_EQ(SaveModelString(src), src_text);

  for (int t = 0; t < 2; ++t) {
    const std::vector<float> target(targets.begin() + t * n_rows, targets.begin() + (t + 1) * n_rows);
    DatasetHandle target_ds = MakeDataset(x, n_rows, n_cols, target, "verbose=-1");
    BoosterHandle expected = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(target_ds, params, &expected), 0) << FLC_GetLastError();
    ASSERT_EQ(FLC_BoosterMerge(expected, src), 0) << FLC_GetLastError();
    ASSERT_EQ(FLC_BoosterRefit(expected, leaf_preds.data(), n_rows, num_trees), 0) << FLC_GetLastError();
    EXPECT_EQ(SaveModelString(from_leaves[t]), SaveModelString(expected));
    EXPECT_EQ(SaveModelString(from_matrix[t]), SaveModelString(expected));
    FLC_BoosterFree(expected);
    FLC_DatasetFree(target_ds);
    FLC_BoosterFree(from_leaves[t]);
    FLC_BoosterFree(from_matrix[t]);
  }

  // the Dataset has its own label again
  int out_len = 0;
  int out_type = 0;
  const void* label = nullptr;
  ASSERT_EQ(FLC_DatasetGetField(ds, "label", &out_len, &label, &out_type), 0);
  ASSERT_EQ(out_len, n_rows);
  EXPECT_EQ(std::memcmp(label, y.data(), sizeof(float) * n_rows), 0);

  FLC_BoosterFree(src);
  FLC_DatasetFree(ds);
}
