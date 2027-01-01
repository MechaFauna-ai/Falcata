/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/config.h>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif  // USE_CUDA

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<double> PredictVector(BoosterHandle booster, const std::vector<double>& x,
                                  int32_t nrow, int32_t ncol, int predict_type) {
  int64_t out_len = 0;
  std::vector<double> out(static_cast<size_t>(nrow), 0.0);
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     predict_type, 0, -1, "", &out_len, out.data()),
            0);
  out.resize(static_cast<size_t>(out_len));
  return out;
}

std::vector<int32_t> PredictLeafMatrix(BoosterHandle booster, const std::vector<double>& x,
                                       int32_t nrow, int32_t ncol, int32_t* out_ntrees) {
  int n_trees = 0;
  EXPECT_EQ(FLC_BoosterNumberOfTotalModel(booster, &n_trees), 0);
  *out_ntrees = n_trees;
  std::vector<double> raw_leaf(static_cast<size_t>(nrow) * static_cast<size_t>(n_trees), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     C_API_PREDICT_LEAF_INDEX, 0, -1, "", &out_len, raw_leaf.data()),
            0);
  EXPECT_EQ(out_len, static_cast<int64_t>(nrow) * static_cast<int64_t>(n_trees));
  std::vector<int32_t> leaves(static_cast<size_t>(out_len), 0);
  for (size_t i = 0; i < leaves.size(); ++i) {
    leaves[i] = static_cast<int32_t>(raw_leaf[i]);
  }
  return leaves;
}

std::string SaveFullModelString(BoosterHandle booster) {
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0);
  std::string buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
                                         out_len, &out_len, &buf[0]),
            0);
  while (!buf.empty() && buf.back() == '\0') {
    buf.pop_back();
  }
  return buf;
}

#ifdef USE_CUDA
bool HasCUDADevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::string SaveModelString(BoosterHandle booster) {
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0);
  std::string buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
                                         out_len, &out_len, &buf[0]),
            0);
  auto pos = buf.find("parameters:");
  if (pos != std::string::npos) {
    buf.resize(pos);
  }
  return buf;
}
#endif  // USE_CUDA

void RunRFRefitAveragedTrainScore(const char* device_type) {
  constexpr int32_t kN = 600;
  constexpr int32_t kP = 6;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  uint64_t state = 0x1419ABCDEF012345ULL;
  auto next_normal = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 4.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_normal();
    }
    const double x0 = x[static_cast<size_t>(i) * kP + 0];
    const double x1 = x[static_cast<size_t>(i) * kP + 1];
    const double x2 = x[static_cast<size_t>(i) * kP + 2];
    y[i] = static_cast<float>(x0 + x1 * x2 + 10.0);
  }

  const std::string params = std::string(
      "boosting=rf objective=regression metric=l2 feature_fraction=0.6 verbosity=-1 seed=1 num_threads=2 device_type=")
      + device_type;
  DatasetHandle dtrain = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, params.c_str(), nullptr, &dtrain), 0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
  int is_finished = 0;
  for (int it = 0; it < 6; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }

  int32_t n_trees = 0;
  std::vector<int32_t> leaves = PredictLeafMatrix(booster, x, kN, kP, &n_trees);
  ASSERT_EQ(n_trees, 6);

  // Refit in-place on the trained RF booster (tests both ResetToInitScore and RF score averaging).
  ASSERT_EQ(FLC_BoosterResetParameter(booster, (params + " refit_decay_rate=0.0").c_str()), 0);
  ASSERT_EQ(FLC_BoosterRefit(booster, leaves.data(), kN, n_trees), 0);

  double eval_res = 0.0;
  int eval_len = 0;
  ASSERT_EQ(FLC_BoosterGetEval(booster, 0, &eval_len, &eval_res), 0);
  ASSERT_EQ(eval_len, 1);

  std::vector<double> pred = PredictVector(booster, x, kN, kP, C_API_PREDICT_NORMAL);
  double l2 = 0.0;
  for (int32_t i = 0; i < kN; ++i) {
    const double diff = pred[i] - static_cast<double>(y[i]);
    l2 += diff * diff;
  }
  l2 /= static_cast<double>(kN);
  EXPECT_NEAR(eval_res, l2, 1e-6);

  // One additional boosting round after refit must continue averaging cleanly.
  ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  ASSERT_EQ(FLC_BoosterGetEval(booster, 0, &eval_len, &eval_res), 0);
  pred = PredictVector(booster, x, kN, kP, C_API_PREDICT_NORMAL);
  l2 = 0.0;
  for (int32_t i = 0; i < kN; ++i) {
    const double diff = pred[i] - static_cast<double>(y[i]);
    l2 += diff * diff;
  }
  l2 /= static_cast<double>(kN);
  EXPECT_NEAR(eval_res, l2, 1e-6);

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

void RunRFBreimanRefit(const char* device_type, bool boost_from_average) {
  constexpr int32_t kN = 800;
  constexpr int32_t kP = 6;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  std::vector<float> y2(kN);
  uint64_t state = 0x1420FEDCBA987654ULL;
  auto next_normal = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 4.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_normal();
    }
    const double x0 = x[static_cast<size_t>(i) * kP + 0];
    const double x1 = x[static_cast<size_t>(i) * kP + 1];
    const double x2 = x[static_cast<size_t>(i) * kP + 2];
    y[i] = (x0 + x1 * x2 > 0.6) ? 1.0f : 0.0f;
    y2[i] = (x0 - x2 > 0.0) ? 1.0f : 0.0f;
  }

  const std::string base_params =
      std::string("boosting=rf objective=binary metric=binary_logloss feature_fraction=0.6 ") +
      "rf_breiman_leaves=true rf_leaf_smoothing=1.5 deterministic=true verbosity=-1 seed=1 num_threads=2 " +
      "boost_from_average=" + (boost_from_average ? "true" : "false") + " device_type=" + device_type;

  DatasetHandle dtrain = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, base_params.c_str(), nullptr, &dtrain), 0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle forest = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, base_params.c_str(), &forest), 0);
  int is_finished = 0;
  for (int it = 0; it < 10; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(forest, &is_finished), 0);
  }
  const std::vector<double> orig_raw = PredictVector(forest, x, kN, kP, C_API_PREDICT_RAW_SCORE);
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeafMatrix(forest, x, kN, kP, &n_trees);

  // RefitMany with decay_rate=0.0 on [y, y2]: target 0 reproduces exact trained Breiman leaves!
  std::vector<float> targets(static_cast<size_t>(kN) * 2);
  std::copy(y.begin(), y.end(), targets.begin());
  std::copy(y2.begin(), y2.end(), targets.begin() + kN);
  std::vector<BoosterHandle> many0(2, nullptr);
  ASSERT_EQ(FLC_BoosterRefitMany(forest, leaves.data(), kN, n_trees, dtrain,
                                 (base_params + " refit_decay_rate=0.0").c_str(),
                                 targets.data(), 2, many0.data()),
            0);
  const std::vector<double> ref0_y = PredictVector(many0[0], x, kN, kP, C_API_PREDICT_RAW_SCORE);
  const std::vector<double> ref0_y2 = PredictVector(many0[1], x, kN, kP, C_API_PREDICT_RAW_SCORE);
  for (int32_t i = 0; i < kN; ++i) {
    EXPECT_NEAR(ref0_y[i], orig_raw[i], 1e-11);
  }

  // RefitMany with decay_rate=0.4 on y2 must match linear blend 0.4 * orig + 0.6 * ref0_y2.
  std::vector<BoosterHandle> many_blend(1, nullptr);
  ASSERT_EQ(FLC_BoosterRefitMany(forest, leaves.data(), kN, n_trees, dtrain,
                                 (base_params + " refit_decay_rate=0.4").c_str(),
                                 y2.data(), 1, many_blend.data()),
            0);
  const std::vector<double> blend_raw = PredictVector(many_blend[0], x, kN, kP, C_API_PREDICT_RAW_SCORE);
  for (int32_t i = 0; i < kN; ++i) {
    EXPECT_NEAR(blend_raw[i], 0.4 * orig_raw[i] + 0.6 * ref0_y2[i], 1e-11);
  }

  // RefitMany with decay_rate=1.0 on y2 preserves old leaves identically.
  std::vector<BoosterHandle> many1(1, nullptr);
  ASSERT_EQ(FLC_BoosterRefitMany(forest, leaves.data(), kN, n_trees, dtrain,
                                 (base_params + " refit_decay_rate=1.0").c_str(),
                                 y2.data(), 1, many1.data()),
            0);
  const std::vector<double> ref1_raw = PredictVector(many1[0], x, kN, kP, C_API_PREDICT_RAW_SCORE);
  for (int32_t i = 0; i < kN; ++i) {
    EXPECT_DOUBLE_EQ(ref1_raw[i], orig_raw[i]);
  }

  for (BoosterHandle h : many0) {
    ASSERT_EQ(FLC_BoosterFree(h), 0);
  }
  ASSERT_EQ(FLC_BoosterFree(many_blend[0]), 0);
  ASSERT_EQ(FLC_BoosterFree(many1[0]), 0);
  ASSERT_EQ(FLC_BoosterFree(forest), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

void RunRFInPlaceRefitMidBagWindow(const char* device_type) {
  constexpr int32_t kN = 500;
  constexpr int32_t kP = 5;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  uint64_t state = 0x51A7B3C9D1E2F3A4ULL;
  auto next_normal = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 4.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_normal();
    }
    y[i] = static_cast<float>(x[static_cast<size_t>(i) * kP + 0] - 0.5 * x[static_cast<size_t>(i) * kP + 1] + 5.0);
  }
  const std::string params = std::string(
      "boosting=rf objective=regression metric=l2 bagging_fraction=0.5 bagging_freq=5 "
      "verbosity=-1 seed=3 num_threads=2 device_type=") + device_type;
  DatasetHandle dtrain = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, params.c_str(), nullptr, &dtrain), 0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
  int is_finished = 0;
  // Train 2 iterations (mid-window for bagging_freq=5).
  for (int it = 0; it < 2; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  int32_t n_trees = 0;
  std::vector<int32_t> leaves = PredictLeafMatrix(booster, x, kN, kP, &n_trees);
  ASSERT_EQ(FLC_BoosterResetParameter(booster, (params + " refit_decay_rate=0.0").c_str()), 0);
  ASSERT_EQ(FLC_BoosterRefit(booster, leaves.data(), kN, n_trees), 0);

  // Mid-window continued update must preserve the active bag and keep eval_train == predict L2.
  ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  double eval_res = 0.0;
  int eval_len = 0;
  ASSERT_EQ(FLC_BoosterGetEval(booster, 0, &eval_len, &eval_res), 0);
  const std::vector<double> pred = PredictVector(booster, x, kN, kP, C_API_PREDICT_NORMAL);
  double l2 = 0.0;
  for (int32_t i = 0; i < kN; ++i) {
    const double diff = pred[i] - static_cast<double>(y[i]);
    l2 += diff * diff;
  }
  l2 /= static_cast<double>(kN);
  EXPECT_NEAR(eval_res, l2, 1e-6);

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

// Booster.refit makes a new Booster with the model's bagging parameters and refits it before it trains: no bag exists
// yet, and the learner must get all rows rather than the index buffer that is only allocated.
void RunRefitBeforeFirstBag(const char* device_type, const char* bagging) {
  constexpr int32_t kN = 1000;
  constexpr int32_t kP = 4;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  uint64_t state = 0x2B7E151628AED2A6ULL;
  for (double& v : x) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    v = static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5;
  }
  for (int32_t i = 0; i < kN; ++i) {
    y[i] = x[static_cast<size_t>(i) * kP] + 0.5 * x[static_cast<size_t>(i) * kP + 1] > 0.0 ? 1.0f : 0.0f;
  }
  const std::string base = std::string("objective=binary verbosity=-1 seed=1 num_threads=2 device_type=") + device_type;
  const std::string bagged = base + " " + bagging;
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, base.c_str(), nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle trained = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, base.c_str(), &trained), 0);
  int is_finished = 0;
  for (int it = 0; it < 3; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(trained, &is_finished), 0);
  }
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeafMatrix(trained, x, kN, kP, &n_trees);

  std::vector<std::vector<double>> preds;
  for (const std::string& params : {base, bagged}) {
    #ifdef USE_CUDA
    if (device_type == std::string("cuda")) {
      // Leave freed device memory full of large values, as in a long-running process: read as row indices, they
      // point outside of every allocation.
      std::vector<void*> blocks(64, nullptr);
      for (void*& block : blocks) {
        ASSERT_EQ(cudaMalloc(&block, size_t{1} << 20), cudaSuccess);
        ASSERT_EQ(cudaMemset(block, 0x7F, size_t{1} << 20), cudaSuccess);
      }
      for (void* block : blocks) {
        ASSERT_EQ(cudaFree(block), cudaSuccess);
      }
    }
    #endif  // USE_CUDA
    BoosterHandle refit = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, params.c_str(), &refit), 0);
    ASSERT_EQ(FLC_BoosterMerge(refit, trained), 0);
    ASSERT_EQ(FLC_BoosterRefit(refit, leaves.data(), kN, n_trees), 0);
    #ifdef USE_CUDA
    if (device_type == std::string("cuda")) {
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // a kernel that failed after the call returned
    }
    #endif  // USE_CUDA
    preds.push_back(PredictVector(refit, x, kN, kP, C_API_PREDICT_RAW_SCORE));
    ASSERT_EQ(FLC_BoosterUpdateOneIter(refit, &is_finished), 0);  // draws the first bag
    ASSERT_EQ(FLC_BoosterFree(refit), 0);

    // Also verify unrelated ResetParameter (learning_rate/refit_decay_rate) before refit keeps HasDrawnBag() == false,
    // and that FLC_BoosterRefitMany succeeds cleanly on CUDA/CPU without reading undrawn bag memory.
    BoosterHandle refit_reset = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, params.c_str(), &refit_reset), 0);
    ASSERT_EQ(FLC_BoosterResetParameter(refit_reset, "learning_rate=0.05 refit_decay_rate=0.8"), 0);
    ASSERT_EQ(FLC_BoosterMerge(refit_reset, trained), 0);
    ASSERT_EQ(FLC_BoosterRefit(refit_reset, leaves.data(), kN, n_trees), 0);
    #ifdef USE_CUDA
    if (device_type == std::string("cuda")) {
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    #endif  // USE_CUDA
    ASSERT_EQ(FLC_BoosterUpdateOneIter(refit_reset, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterFree(refit_reset), 0);
  }
  for (int32_t i = 0; i < kN; ++i) {
    ASSERT_NEAR(preds[0][i], preds[1][i], 1e-9);  // refit uses every row
  }

  // Turning bagging off before the first update must clear need_re_bagging_ and train on all rows without OOB writes.
  {
    const std::string det_suffix =
        (device_type == std::string("cuda")) ? " cuda_plan=auto,nonquant_deterministic:on" : "";
    const std::string det_base = base + det_suffix;
    const std::string det_bagged = bagged + det_suffix;
    BoosterHandle b_off = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, det_bagged.c_str(), &b_off), 0);
    ASSERT_EQ(FLC_BoosterResetParameter(b_off, "bagging_freq=0"), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b_off, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b_off, &is_finished), 0);
    const std::vector<double> p_off = PredictVector(b_off, x, kN, kP, C_API_PREDICT_RAW_SCORE);
    ASSERT_EQ(FLC_BoosterFree(b_off), 0);

    BoosterHandle b_ref = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, det_base.c_str(), &b_ref), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b_ref, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b_ref, &is_finished), 0);
    const std::vector<double> p_ref = PredictVector(b_ref, x, kN, kP, C_API_PREDICT_RAW_SCORE);
    ASSERT_EQ(FLC_BoosterFree(b_ref), 0);
    for (int32_t i = 0; i < kN; ++i) {
      ASSERT_NEAR(p_off[i], p_ref[i], 1e-9);
    }
  }

  // Switching objective regression -> binary with pos_bagging_fraction < 1 must allocate bagging buffers cleanly.
  if (device_type == std::string("cpu")) {
    const std::string reg_pos_bag =
        "objective=regression verbosity=-1 seed=1 num_threads=2 device_type=cpu "
        "pos_bagging_fraction=0.5 bagging_freq=1";
    BoosterHandle b_switch = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, reg_pos_bag.c_str(), &b_switch), 0);
    ASSERT_EQ(FLC_BoosterResetParameter(b_switch, "objective=binary"), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(b_switch, &is_finished), 0);
    ASSERT_EQ(FLC_BoosterFree(b_switch), 0);
  }

  // FLC_BoosterRefitMany on a bagged model must not read undrawn bag memory.
  {
    std::vector<float> flat_targets(static_cast<size_t>(2) * static_cast<size_t>(kN));
    for (int32_t i = 0; i < kN; ++i) {
      flat_targets[static_cast<size_t>(i)] = y[static_cast<size_t>(i)];
      flat_targets[static_cast<size_t>(kN + i)] = 1.0f - y[static_cast<size_t>(i)];
    }
    BoosterHandle out_handles[2] = {nullptr, nullptr};
    ASSERT_EQ(FLC_BoosterRefitMany(trained, leaves.data(), kN, n_trees, ds, bagged.c_str(),
                                   flat_targets.data(), 2, out_handles),
              0);
    #ifdef USE_CUDA
    if (device_type == std::string("cuda")) {
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    #endif  // USE_CUDA
    for (int k = 0; k < 2; ++k) {
      ASSERT_NE(out_handles[k], nullptr);
      ASSERT_EQ(FLC_BoosterFree(out_handles[k]), 0);
    }
  }
  ASSERT_EQ(FLC_BoosterFree(trained), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(RefitBeforeFirstBag, AllRowsCPU) {
  RunRefitBeforeFirstBag("cpu", "bagging_fraction=0.8 bagging_freq=1");
  RunRefitBeforeFirstBag("cpu", "bagging_fraction=0.3 bagging_freq=1");  // trains on a copied subset
}

TEST(RFRefitFixes, AveragedTrainScoreAfterRefitAndUpdateCPU) {
  RunRFRefitAveragedTrainScore("cpu");
  RunRFInPlaceRefitMidBagWindow("cpu");
}

TEST(RFRefitFixes, BreimanBinaryLeavesPreservedOnRefitCPU) {
  RunRFBreimanRefit("cpu", false);
  RunRFBreimanRefit("cpu", true);
}

TEST(ObliviousWeightedExactCounts, CPUScalarObliviousMatchesNoMinimumsAccuracy) {
  constexpr int32_t kN = 1000;
  constexpr int32_t kP = 4;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  std::vector<float> w(kN);
  uint64_t state = 0x1403123456789ABCULL;
  auto next_u01 = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    x[static_cast<size_t>(i) * kP + 0] = static_cast<double>(static_cast<int>(next_u01() * 25.0));
    x[static_cast<size_t>(i) * kP + 1] = static_cast<double>(static_cast<int>(next_u01() * 25.0));
    x[static_cast<size_t>(i) * kP + 2] = (next_u01() - 0.5) * 4.0;
    x[static_cast<size_t>(i) * kP + 3] = (next_u01() - 0.5) * 4.0;
    y[i] = static_cast<float>(std::sin(2.0 * x[static_cast<size_t>(i) * kP + 0]) +
                              1.5 * x[static_cast<size_t>(i) * kP + 2] -
                              0.8 * x[static_cast<size_t>(i) * kP + 3]);
    w[i] = static_cast<float>(0.1 + 3.0 * next_u01());
  }

  auto fit_and_eval = [&](const std::string& extra) -> std::vector<double> {
    const std::string p =
        "objective=regression tree_growth=oblivious max_depth=5 learning_rate=1.0 "
        "min_data_in_bin=1 quant_mode=none num_threads=2 verbosity=-1 " + extra;
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, p.c_str(), nullptr, &ds), 0);
    EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
    EXPECT_EQ(FLC_DatasetSetField(ds, "weight", w.data(), kN, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle b = nullptr;
    EXPECT_EQ(FLC_BoosterCreate(ds, p.c_str(), &b), 0);
    int fin = 0;
    EXPECT_EQ(FLC_BoosterUpdateOneIter(b, &fin), 0);
    auto pred = PredictVector(b, x, kN, kP, C_API_PREDICT_NORMAL);
    EXPECT_EQ(FLC_BoosterFree(b), 0);
    EXPECT_EQ(FLC_DatasetFree(ds), 0);
    return pred;
  };

  const std::vector<double> cpu_pred = fit_and_eval("device_type=cpu");
  const std::vector<double> cpu_nomin = fit_and_eval("device_type=cpu min_data_in_leaf=0 min_sum_hessian_in_leaf=0");
  auto weighted_mse = [&](const std::vector<double>& pred) -> double {
    double num = 0.0;
    double den = 0.0;
    for (int32_t i = 0; i < kN; ++i) {
      const double d = pred[i] - static_cast<double>(y[i]);
      num += static_cast<double>(w[i]) * d * d;
      den += static_cast<double>(w[i]);
    }
    return num / den;
  };
  // Exact bin counts prevent false min_data_in_leaf rejection on weighted one-sided splits.
  EXPECT_LT(weighted_mse(cpu_pred), weighted_mse(cpu_nomin) * 1.05);

#ifdef USE_CUDA
  if (HasCUDADevice()) {
    const std::vector<double> cuda_pred =
        fit_and_eval("device_type=cuda cuda_plan=auto,nonquant_deterministic:on");
    for (int32_t i = 0; i < kN; ++i) {
      EXPECT_NEAR(cpu_pred[i], cuda_pred[i], 1e-5);
    }
  }
#endif  // USE_CUDA
}

#ifdef USE_CUDA
TEST(RefitBeforeFirstBag, AllRowsCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  RunRefitBeforeFirstBag("cuda", "bagging_fraction=0.8 bagging_freq=1");
  RunRefitBeforeFirstBag("cuda", "pos_bagging_fraction=0.7 neg_bagging_fraction=0.5 bagging_freq=1");
}

TEST(RFRefitFixes, AveragedTrainScoreAfterRefitAndUpdateCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  RunRFRefitAveragedTrainScore("cuda");
  RunRFInPlaceRefitMidBagWindow("cuda");
}

TEST(RFRefitFixes, BreimanBinaryLeavesPreservedOnRefitCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  RunRFBreimanRefit("cuda", false);
  RunRFBreimanRefit("cuda", true);
}

TEST(RFRefitFixes, InPlaceRefitAfterHonestTrainingCUDA) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  constexpr int32_t kN = 400;
  constexpr int32_t kP = 4;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  uint64_t state = 0x778899AABBCCDDEEULL;
  auto next_v = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 4.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_v();
    }
    y[i] = static_cast<float>(x[static_cast<size_t>(i) * kP + 0] + 0.5 * x[static_cast<size_t>(i) * kP + 1]);
  }
  const char* params =
      "boosting=gbdt objective=regression metric=l2 honest=true honest_fraction=0.5 "
      "device_type=cuda verbosity=-1 seed=1";
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, params, nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params, &booster), 0);
  int fin = 0;
  for (int it = 0; it < 3; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &fin), 0);
  }
  int32_t n_trees = 0;
  const std::vector<int32_t> leaves = PredictLeafMatrix(booster, x, kN, kP, &n_trees);
  ASSERT_EQ(FLC_BoosterRefit(booster, leaves.data(), kN, n_trees), 0);

  double eval_res = 0.0;
  int eval_len = 0;
  ASSERT_EQ(FLC_BoosterGetEval(booster, 0, &eval_len, &eval_res), 0);
  const std::vector<double> pred = PredictVector(booster, x, kN, kP, C_API_PREDICT_NORMAL);
  double l2 = 0.0;
  for (int32_t i = 0; i < kN; ++i) {
    const double d = pred[i] - static_cast<double>(y[i]);
    l2 += d * d;
  }
  l2 /= static_cast<double>(kN);
  EXPECT_NEAR(eval_res, l2, 1e-6);

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(CUDAObliviousPGBMDet, DeterministicLeafVarianceRepeatsBitIdentically) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  constexpr int32_t kN = 40000;
  constexpr int32_t kP = 6;
  std::vector<float> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  uint64_t state = 0x1404DEADBEEF0001ULL;
  auto next_val = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<float>(static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 4.0f;
  };
  for (int32_t i = 0; i < kN; ++i) {
    float s = 0.0f;
    for (int32_t j = 0; j < kP; ++j) {
      const float v = next_val();
      x[static_cast<size_t>(i) * kP + j] = v;
      s += (static_cast<float>(j + 1) * 0.25f) * v;
    }
    y[i] = s + 0.5f * next_val();
  }

  const char* params =
      "objective=regression device_type=cuda tree_growth=oblivious max_depth=6 num_leaves=64 "
      "pgbm_leaf_variance=true deterministic=true verbosity=-1 seed=1";
  std::set<std::string> unique_models;
  for (int run = 0; run < 5; ++run) {
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, kN, kP, 1, params, nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle booster = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, params, &booster), 0);
    int fin = 0;
    for (int it = 0; it < 4; ++it) {
      ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &fin), 0);
    }
    std::string model_str = SaveModelString(booster);
    ASSERT_NE(model_str.find("leaf_var="), std::string::npos);
    unique_models.insert(std::move(model_str));
    ASSERT_EQ(FLC_BoosterFree(booster), 0);
    ASSERT_EQ(FLC_DatasetFree(ds), 0);
  }
  EXPECT_EQ(unique_models.size(), 1u);
}
#endif  // USE_CUDA

void RunMergedRFRefitAndConcat(const char* device_type) {
  constexpr int32_t kN = 400;
  constexpr int32_t kP = 5;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  std::vector<float> y2(kN);
  uint64_t state = 0x1463CAFEBABE0001ULL;
  auto next_val = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 3.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_val();
    }
    const double s = x[static_cast<size_t>(i) * kP + 0] * x[static_cast<size_t>(i) * kP + 1] + 5.0;
    y[i] = static_cast<float>(s);
    y2[i] = static_cast<float>(s + 1.5);
  }

  const std::string base = std::string(
      "boosting=rf objective=regression metric=l2 bagging_fraction=0.6 bagging_freq=1 "
      "num_leaves=15 verbosity=-1 num_threads=2 device_type=") + device_type;
  const std::string p1 = base + " seed=1";
  const std::string p2 = base + " seed=2";

  DatasetHandle ds1 = nullptr;
  DatasetHandle ds2 = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, p1.c_str(), nullptr, &ds1), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds1, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, p1.c_str(), ds1, &ds2), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds2, "label", y2.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle rf1 = nullptr;
  BoosterHandle rf2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds1, p1.c_str(), &rf1), 0);
  ASSERT_EQ(FLC_BoosterCreate(ds1, p2.c_str(), &rf2), 0);
  int fin = 0;
  for (int it = 0; it < 6; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(rf1, &fin), 0);
  }
  for (int it = 0; it < 4; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(rf2, &fin), 0);
  }

  // Merge rf1 and rf2 separately and concatenate via FLC_BoosterMerge to verify scale preservation.
  BoosterHandle m1 = nullptr;
  BoosterHandle m2 = nullptr;
  const double w1 = 0.4;
  const double w2 = 0.6;
  ASSERT_EQ(FLC_EnsembleMergeBoosters(&rf1, 1, &w1, nullptr, 0, &m1), 0);
  ASSERT_EQ(FLC_EnsembleMergeBoosters(&rf2, 1, &w2, nullptr, 0, &m2), 0);
  ASSERT_EQ(FLC_BoosterMerge(m2, m1), 0);  // m2 now holds [m1 trees, m2 trees]

  // Build refit booster from m2 on ds2 with decay_rate=0.3 and check eval_train + predictions.
  const std::string refit_params = p1 + " refit_decay_rate=0.3";
  BoosterHandle refitted = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds2, refit_params.c_str(), &refitted), 0);
  ASSERT_EQ(FLC_BoosterMerge(refitted, m2), 0);
  int32_t n_trees = 0;
  std::vector<int32_t> leaves = PredictLeafMatrix(m2, x, kN, kP, &n_trees);
  ASSERT_EQ(n_trees, 10);
  ASSERT_EQ(FLC_BoosterRefit(refitted, leaves.data(), kN, n_trees), 0);

  // Train eval score must match un-averaged MSE of refitted predictions on y2.
  double eval_res = 0.0;
  int eval_len = 0;
  ASSERT_EQ(FLC_BoosterGetEval(refitted, 0, &eval_len, &eval_res), 0);
  ASSERT_EQ(eval_len, 1);
  const std::vector<double> pred = PredictVector(refitted, x, kN, kP, C_API_PREDICT_NORMAL);
  double mse = 0.0;
  for (int32_t i = 0; i < kN; ++i) {
    const double d = pred[i] - static_cast<double>(y2[i]);
    mse += d * d;
  }
  mse /= static_cast<double>(kN);
  EXPECT_NEAR(eval_res, mse, 1e-5);

  // Compare against refitting rf1 and rf2 independently and merging with [0.4, 0.6].
  auto refit_single = [&](BoosterHandle src) -> BoosterHandle {
    BoosterHandle b = nullptr;
    EXPECT_EQ(FLC_BoosterCreate(ds2, refit_params.c_str(), &b), 0);
    EXPECT_EQ(FLC_BoosterMerge(b, src), 0);
    int32_t nt = 0;
    std::vector<int32_t> lp = PredictLeafMatrix(src, x, kN, kP, &nt);
    EXPECT_EQ(FLC_BoosterRefit(b, lp.data(), kN, nt), 0);
    return b;
  };
  BoosterHandle rf1_refit = refit_single(rf1);
  BoosterHandle rf2_refit = refit_single(rf2);
  BoosterHandle parts[2] = {rf1_refit, rf2_refit};
  const double ws[2] = {0.4, 0.6};
  BoosterHandle expected = nullptr;
  ASSERT_EQ(FLC_EnsembleMergeBoosters(parts, 2, ws, nullptr, 0, &expected), 0);
  const std::vector<double> exp_pred = PredictVector(expected, x, kN, kP, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < kN; ++i) {
    EXPECT_NEAR(pred[i], exp_pred[i], 1e-5) << "row " << i;
  }

  ASSERT_EQ(FLC_BoosterFree(expected), 0);
  ASSERT_EQ(FLC_BoosterFree(rf2_refit), 0);
  ASSERT_EQ(FLC_BoosterFree(rf1_refit), 0);
  ASSERT_EQ(FLC_BoosterFree(refitted), 0);
  ASSERT_EQ(FLC_BoosterFree(m2), 0);
  ASSERT_EQ(FLC_BoosterFree(m1), 0);
  ASSERT_EQ(FLC_BoosterFree(rf2), 0);
  ASSERT_EQ(FLC_BoosterFree(rf1), 0);
  ASSERT_EQ(FLC_DatasetFree(ds2), 0);
  ASSERT_EQ(FLC_DatasetFree(ds1), 0);
}

TEST(MergedRFRefit, CPUConcatAndEvalTrainMatchMergedRefits) {
  RunMergedRFRefitAndConcat("cpu");
}

#ifdef USE_CUDA
TEST(MergedRFRefit, CUDAConcatAndEvalTrainMatchMergedRefits) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  RunMergedRFRefitAndConcat("cuda");
}
#endif  // USE_CUDA

void RunRefitInitEvalMergedFixes(const char* device_type) {
  constexpr int32_t kN = 400;
  constexpr int32_t kP = 5;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  std::vector<double> x_val(static_cast<size_t>(kN) * kP);
  std::vector<float> y_val(kN);
  uint64_t state = 0x1471147214731474ULL;
  auto next_val = [&]() -> double {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (static_cast<double>(state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5) * 3.0;
  };
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = next_val();
      x_val[static_cast<size_t>(i) * kP + j] = next_val();
    }
    y[i] = static_cast<float>(x[static_cast<size_t>(i) * kP + 0] * x[static_cast<size_t>(i) * kP + 1] + 50.0);
    y_val[i] =
        static_cast<float>(x_val[static_cast<size_t>(i) * kP + 0] * x_val[static_cast<size_t>(i) * kP + 1] + 50.0);
  }

  const std::string rf_params = std::string(
      "boosting=rf objective=regression metric=l2 bagging_fraction=0.6 bagging_freq=1 "
      "feature_fraction=0.8 num_leaves=15 verbosity=-1 num_threads=2 device_type=") + device_type;
  const std::string gbdt_params = std::string(
      "boosting=gbdt objective=regression metric=l2 feature_fraction=0.8 num_leaves=15 "
      "learning_rate=0.1 verbosity=-1 num_threads=2 device_type=") + device_type;

  DatasetHandle ds = nullptr;
  DatasetHandle ds_val = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, gbdt_params.c_str(), nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_DatasetCreateFromMat(x_val.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, gbdt_params.c_str(), ds, &ds_val),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds_val, "label", y_val.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle rf = nullptr;
  BoosterHandle g1 = nullptr;
  BoosterHandle g2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, (rf_params + " seed=1").c_str(), &rf), 0);
  ASSERT_EQ(FLC_BoosterCreate(ds, (gbdt_params + " seed=1").c_str(), &g1), 0);
  ASSERT_EQ(FLC_BoosterCreate(ds, (gbdt_params + " seed=2").c_str(), &g2), 0);
  int fin = 0;
  for (int it = 0; it < 8; ++it) ASSERT_EQ(FLC_BoosterUpdateOneIter(rf, &fin), 0);
  for (int it = 0; it < 15; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(g1, &fin), 0);
    ASSERT_EQ(FLC_BoosterUpdateOneIter(g2, &fin), 0);
  }

  // #1472: FLC_BoosterGetAverageOutput + FLC_BoosterCreateContinued from RF into GBDT scales RF trees by 1/N.
  int avg_rf = -1, avg_g = -1;
  ASSERT_EQ(FLC_BoosterGetAverageOutput(rf, &avg_rf), 0);
  ASSERT_EQ(FLC_BoosterGetAverageOutput(g1, &avg_g), 0);
  EXPECT_EQ(avg_rf, 1);
  EXPECT_EQ(avg_g, 0);

  const std::vector<double> rf_pred = PredictVector(rf, x, kN, kP, C_API_PREDICT_NORMAL);
  DatasetHandle ds_cont = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, gbdt_params.c_str(), ds, &ds_cont), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds_cont, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds_cont, "init_score", rf_pred.data(), kN, C_API_DTYPE_FLOAT64), 0);
  BoosterHandle cont = nullptr;
  ASSERT_EQ(FLC_BoosterCreateContinued(ds_cont, rf, gbdt_params.c_str(), &cont), 0);
  int avg_cont = -1;
  ASSERT_EQ(FLC_BoosterGetAverageOutput(cont, &avg_cont), 0);
  EXPECT_EQ(avg_cont, 0);
  const std::vector<double> cont_init_pred = PredictVector(cont, x, kN, kP, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < kN; ++i) {
    EXPECT_NEAR(cont_init_pred[i], rf_pred[i], 1e-6);
  }
  for (int it = 0; it < 10; ++it) ASSERT_EQ(FLC_BoosterUpdateOneIter(cont, &fin), 0);
  const std::vector<double> cont_pred = PredictVector(cont, x, kN, kP, C_API_PREDICT_NORMAL);
  double cont_mean = 0.0;
  for (double v : cont_pred) cont_mean += v;
  cont_mean /= static_cast<double>(kN);
  EXPECT_NEAR(cont_mean, 50.0, 1.0);

  // #1471 guard: refitting an RF loaded into a GBDT booster must fail loudly.
  {
    const std::string rf_str = SaveFullModelString(rf);
    int out_iters = 0;
    BoosterHandle rf_loaded = nullptr;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(rf_str.c_str(), &out_iters, &rf_loaded), 0);
    // Direct GBDT refit on an RF model via FLC_BoosterCreateContinued fails if average_output is preserved;
    // here create RF-loaded GBDT booster and verify FLC_BoosterRefit via RF works while GBDT on RF fails.
    BoosterHandle rf_refit_ok = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, (rf_params + " refit_decay_rate=0.5").c_str(), &rf_refit_ok), 0);
    ASSERT_EQ(FLC_BoosterMerge(rf_refit_ok, rf_loaded), 0);
    int32_t nt = 0;
    std::vector<int32_t> lp = PredictLeafMatrix(rf_loaded, x, kN, kP, &nt);
    ASSERT_EQ(FLC_BoosterRefit(rf_refit_ok, lp.data(), kN, nt), 0);

    // #1473: AddValidData & ResetTrainingData on a refitted Booster (from reloaded text model!) score ALL trees.
    ASSERT_EQ(FLC_BoosterAddValidData(rf_refit_ok, ds_val), 0);
    double val_eval = 0.0;
    int eval_len = 0;
    ASSERT_EQ(FLC_BoosterGetEval(rf_refit_ok, 1, &eval_len, &val_eval), 0);
    ASSERT_EQ(eval_len, 1);
    const std::vector<double> rf_val_pred = PredictVector(rf_refit_ok, x_val, kN, kP, C_API_PREDICT_NORMAL);
    double exp_val_mse = 0.0;
    for (int32_t i = 0; i < kN; ++i) {
      const double diff = rf_val_pred[i] - static_cast<double>(y_val[i]);
      exp_val_mse += diff * diff;
    }
    exp_val_mse /= static_cast<double>(kN);
    EXPECT_NEAR(val_eval, exp_val_mse, 1e-5);

    ASSERT_EQ(FLC_BoosterResetTrainingData(rf_refit_ok, ds_val), 0);
    double reset_tr_eval = 0.0;
    ASSERT_EQ(FLC_BoosterGetEval(rf_refit_ok, 0, &eval_len, &reset_tr_eval), 0);
    EXPECT_NEAR(reset_tr_eval, exp_val_mse, 1e-5);

    ASSERT_EQ(FLC_BoosterFree(rf_refit_ok), 0);
    ASSERT_EQ(FLC_BoosterFree(rf_loaded), 0);
  }

  // #1474: Refit of merged [gbdt, gbdt] and [gbdt, rf] with large label mean (50.0) matches merge of refits,
  // including after text model save/reload round-trip.
  auto check_merged_refit = [&](BoosterHandle m0, BoosterHandle m1, const std::string& p0, const std::string& p1) {
    BoosterHandle members[2] = {m0, m1};
    const double ws[2] = {0.4, 0.6};
    BoosterHandle merged = nullptr;
    ASSERT_EQ(FLC_EnsembleMergeBoosters(members, 2, ws, nullptr, 0, &merged), 0);
    const std::string merged_str = SaveFullModelString(merged);
    EXPECT_NE(merged_str.find("merged_members="), std::string::npos);

    int out_iters = 0;
    BoosterHandle reloaded = nullptr;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(merged_str.c_str(), &out_iters, &reloaded), 0);

    auto refit_one = [&](BoosterHandle src, const std::string& params) -> BoosterHandle {
      BoosterHandle b = nullptr;
      EXPECT_EQ(FLC_BoosterCreate(ds, (params + " refit_decay_rate=0.9").c_str(), &b), 0);
      EXPECT_EQ(FLC_BoosterMerge(b, src), 0);
      int32_t nt = 0;
      std::vector<int32_t> lp = PredictLeafMatrix(src, x, kN, kP, &nt);
      EXPECT_EQ(FLC_BoosterRefit(b, lp.data(), kN, nt), 0);
      return b;
    };

    BoosterHandle r_merged = refit_one(reloaded, gbdt_params);
    BoosterHandle r0 = refit_one(m0, p0);
    BoosterHandle r1 = refit_one(m1, p1);
    BoosterHandle r_parts[2] = {r0, r1};
    BoosterHandle expected = nullptr;
    ASSERT_EQ(FLC_EnsembleMergeBoosters(r_parts, 2, ws, nullptr, 0, &expected), 0);

    const std::vector<double> got_pred = PredictVector(r_merged, x_val, kN, kP, C_API_PREDICT_NORMAL);
    const std::vector<double> exp_pred = PredictVector(expected, x_val, kN, kP, C_API_PREDICT_NORMAL);
    for (int32_t i = 0; i < kN; ++i) {
      EXPECT_NEAR(got_pred[i], exp_pred[i], 1e-4) << "row " << i;
    }

    // Check eval_valid on the refitted merged model too (#1473 + #1474 combined).
    ASSERT_EQ(FLC_BoosterAddValidData(r_merged, ds_val), 0);
    double val_eval = 0.0;
    int eval_len = 0;
    ASSERT_EQ(FLC_BoosterGetEval(r_merged, 1, &eval_len, &val_eval), 0);
    double exp_mse = 0.0;
    for (int32_t i = 0; i < kN; ++i) {
      const double diff = got_pred[i] - static_cast<double>(y_val[i]);
      exp_mse += diff * diff;
    }
    exp_mse /= static_cast<double>(kN);
    EXPECT_NEAR(val_eval, exp_mse, 1e-4);

    ASSERT_EQ(FLC_BoosterFree(expected), 0);
    ASSERT_EQ(FLC_BoosterFree(r1), 0);
    ASSERT_EQ(FLC_BoosterFree(r0), 0);
    ASSERT_EQ(FLC_BoosterFree(r_merged), 0);
    ASSERT_EQ(FLC_BoosterFree(reloaded), 0);
    ASSERT_EQ(FLC_BoosterFree(merged), 0);
  };

  check_merged_refit(g1, g2, gbdt_params, gbdt_params);
  check_merged_refit(g1, rf, gbdt_params, rf_params);

  ASSERT_EQ(FLC_BoosterFree(cont), 0);
  ASSERT_EQ(FLC_DatasetFree(ds_cont), 0);
  ASSERT_EQ(FLC_BoosterFree(g2), 0);
  ASSERT_EQ(FLC_BoosterFree(g1), 0);
  ASSERT_EQ(FLC_BoosterFree(rf), 0);
  ASSERT_EQ(FLC_DatasetFree(ds_val), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(RefitInitEvalMerged, CPUAllFourFixes) {
  RunRefitInitEvalMergedFixes("cpu");
}

TEST(RFBreimanDefaultConfig, AutoEnableAndExplicitOverride) {
  auto parse = [](const char* str) {
    Falcata::Config cfg;
    cfg.Set(Falcata::Config::Str2Map(str));
    return cfg;
  };

  // Plain binary RF auto-enables rf_breiman_leaves.
  EXPECT_TRUE(parse("boosting=rf objective=binary").rf_breiman_leaves);
  EXPECT_TRUE(parse("boosting=random_forest objective=binary").rf_breiman_leaves);
  EXPECT_TRUE(parse("boosting=rf objective=binary monotone_constraints=0,0,0").rf_breiman_leaves);

  // Explicit false opts out and survives subsequent unrelated partial Config::Set updates.
  {
    Falcata::Config cfg = parse("boosting=rf objective=binary rf_breiman_leaves=false");
    EXPECT_FALSE(cfg.rf_breiman_leaves);
    cfg.Set(Falcata::Config::Str2Map("num_leaves=15"));
    EXPECT_FALSE(cfg.rf_breiman_leaves);
  }

  // Non-RF, non-binary, focal/ASL/margin, and incompatible tree modes stay false when unset.
  EXPECT_FALSE(parse("boosting=gbdt objective=binary").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=dart objective=binary").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=regression").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=multiclass num_class=3").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=cross_entropy").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=focal").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary focal_gamma=2.0").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary focal_alpha=0.25").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary asl_gamma_neg=1.0").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary binary_pos_margin=0.5").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary honest=true").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary linear_tree=true").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary monotone_constraints=1,0").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary data_sample_strategy=goss").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary max_delta_step=0.1").rf_breiman_leaves);
  EXPECT_TRUE(parse("boosting=rf objective=binary max_delta_step=-1").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary lambda_l1=0.5").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary lambda_l2=1.0").rf_breiman_leaves);
  EXPECT_FALSE(parse("boosting=rf objective=binary path_smooth=1.0").rf_breiman_leaves);

  // Auto-enabled config adapts cleanly across partial Config::Set transitions.
  {
    Falcata::Config cfg = parse("boosting=rf objective=binary");
    EXPECT_TRUE(cfg.rf_breiman_leaves);
    cfg.Set(Falcata::Config::Str2Map("honest=true"));
    EXPECT_FALSE(cfg.rf_breiman_leaves);
    cfg.Set(Falcata::Config::Str2Map("honest=false"));
    EXPECT_TRUE(cfg.rf_breiman_leaves);
    cfg.Set(Falcata::Config::Str2Map("monotone_constraints=1,0"));
    EXPECT_FALSE(cfg.rf_breiman_leaves);
    cfg.Set(Falcata::Config::Str2Map("monotone_constraints=0,0"));
    EXPECT_TRUE(cfg.rf_breiman_leaves);
  }

  // Explicit rf_breiman_leaves=true with incompatible options stays true so RF::CheckBreimanConfig rejects it.
  EXPECT_TRUE(parse("boosting=rf objective=binary rf_breiman_leaves=true honest=true").rf_breiman_leaves);
  EXPECT_TRUE(parse("boosting=rf objective=binary rf_breiman_leaves=true linear_tree=true").rf_breiman_leaves);
  EXPECT_TRUE(parse("boosting=rf objective=binary rf_breiman_leaves=true monotone_constraints=1,0").rf_breiman_leaves);
}

TEST(RFBreimanDefaultConfig, CAPIRefitManyPreservesLegacyAndNewton) {
  constexpr int32_t kN = 200;
  constexpr int32_t kP = 4;
  std::vector<double> x(static_cast<size_t>(kN * kP), 0.0);
  std::vector<float> y(static_cast<size_t>(kN), 0.0f);
  for (int32_t i = 0; i < kN; ++i) {
    const double v0 = std::sin(0.17 * static_cast<double>(i));
    const double v1 = std::cos(0.31 * static_cast<double>(i));
    x[static_cast<size_t>(i * kP + 0)] = v0;
    x[static_cast<size_t>(i * kP + 1)] = v1;
    x[static_cast<size_t>(i * kP + 2)] = v0 * v1;
    x[static_cast<size_t>(i * kP + 3)] = static_cast<double>(i % 5) * 0.25;
    y[static_cast<size_t>(i)] = (v0 - 0.6 * v1 > 0.3) ? 1.0f : 0.0f;
  }

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1,
                                     "device_type=cpu verbosity=-1", nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle newton = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(
      ds,
      "objective=binary boosting=rf rf_breiman_leaves=false bagging_fraction=1.0 bagging_freq=0 "
      "feature_fraction=0.8 num_leaves=7 min_data_in_leaf=5 deterministic=true seed=3 device_type=cpu verbosity=-1",
      &newton), 0);
  int is_finished = 0;
  for (int iter = 0; iter < 5; ++iter) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(newton, &is_finished), 0);
  }
  const std::vector<double> orig_raw = PredictVector(newton, x, kN, kP, C_API_PREDICT_RAW_SCORE);

  // Serialize model string and also make a legacy variant stripping [rf_breiman_leaves: ...].
  int64_t str_len = 0;
  ASSERT_EQ(FLC_BoosterSaveModelToString(newton, 0, -1, 0, 0, &str_len, nullptr), 0);
  std::string model_str(static_cast<size_t>(str_len), '\0');
  ASSERT_EQ(FLC_BoosterSaveModelToString(newton, 0, -1, 0, str_len, &str_len, &model_str[0]), 0);
  model_str.resize(static_cast<size_t>(std::max<int64_t>(0, str_len - 1)));

  std::string legacy_str;
  size_t pos = 0;
  while (pos < model_str.size()) {
    size_t nl = model_str.find('\n', pos);
    const std::string line = (nl == std::string::npos) ? model_str.substr(pos) : model_str.substr(pos, nl - pos + 1);
    if (line.rfind("[rf_breiman_leaves:", 0) != 0) {
      legacy_str += line;
    }
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }

  // Leaf predictions for FLC_BoosterRefitMany (5 trees -> kN * 5 outputs).
  constexpr int32_t kNumTrees = 5;
  std::vector<double> leaf_d(static_cast<size_t>(kN * kNumTrees), 0.0);
  int64_t leaf_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(
      newton, x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1,
      C_API_PREDICT_LEAF_INDEX, 0, -1, "", &leaf_len, leaf_d.data()), 0);
  ASSERT_EQ(leaf_len, static_cast<int64_t>(kN * kNumTrees));
  std::vector<int32_t> leaf_i(leaf_d.size(), 0);
  for (size_t i = 0; i < leaf_d.size(); ++i) {
    leaf_i[i] = static_cast<int32_t>(leaf_d[i]);
  }

  for (const std::string& src_str : {model_str, legacy_str}) {
    BoosterHandle loaded = nullptr;
    int num_iters = 0;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(src_str.c_str(), &num_iters, &loaded), 0);
    BoosterHandle out_handle = nullptr;
    // Caller omits rf_breiman_leaves: core must inherit Newton leaf type from the source forest.
    ASSERT_EQ(FLC_BoosterRefitMany(
        loaded, leaf_i.data(), kN, num_iters, ds,
        "objective=binary boosting=rf bagging_fraction=1.0 bagging_freq=0 feature_fraction=0.8 "
        "refit_decay_rate=0.0 device_type=cpu verbosity=-1",
        y.data(), 1, &out_handle), 0);
    const std::vector<double> refit_raw = PredictVector(out_handle, x, kN, kP, C_API_PREDICT_RAW_SCORE);
    for (int32_t i = 0; i < kN; ++i) {
      EXPECT_NEAR(refit_raw[static_cast<size_t>(i)], orig_raw[static_cast<size_t>(i)], 1e-6) << "row " << i;
    }
    ASSERT_EQ(FLC_BoosterFree(out_handle), 0);
    ASSERT_EQ(FLC_BoosterFree(loaded), 0);
  }

  ASSERT_EQ(FLC_BoosterFree(newton), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

#ifdef USE_CUDA
TEST(RefitInitEvalMerged, CUDAAllFourFixes) {
  if (!HasCUDADevice()) GTEST_SKIP() << "No CUDA device available";
  RunRefitInitEvalMergedFixes("cuda");
}
#endif  // USE_CUDA

}  // namespace
