/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {
namespace {

struct ScopedTempFile {
  std::string path;
  explicit ScopedTempFile(const std::string& content, const std::string& suffix) {
    static int counter = 0;
    path = "/tmp/falcata_test_1238_" + std::to_string(getpid()) + "_" +
           std::to_string(++counter) + "_" + suffix;
    std::ofstream ofs(path, std::ios::binary);
    ofs << content;
  }
  ~ScopedTempFile() {
    std::remove(path.c_str());
  }
};

std::unique_ptr<Dataset> BuildDataset(
    const std::vector<double>& X,
    const std::vector<label_t>& y,
    const int num_data,
    const int num_features,
    const Config& cfg,
    const bool create_cuda_meta,
    const std::vector<label_t>* weights = nullptr) {
  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(num_features));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(num_features));
  std::vector<double*> val_ptrs(static_cast<size_t>(num_features));
  std::vector<int*> idx_ptrs(static_cast<size_t>(num_features));
  std::vector<int> sizes(static_cast<size_t>(num_features), num_data);
  for (int f = 0; f < num_features; ++f) {
    sample_values[f].resize(static_cast<size_t>(num_data));
    sample_indices[f].resize(static_cast<size_t>(num_data));
    for (int i = 0; i < num_data; ++i) {
      sample_values[f][i] = X[static_cast<size_t>(i) * num_features + f];
      sample_indices[f][i] = i;
    }
    val_ptrs[f] = sample_values[f].data();
    idx_ptrs[f] = sample_indices[f].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), num_features, sizes.data(),
      static_cast<size_t>(num_data), num_data, num_data));
  std::vector<double> row_buf(static_cast<size_t>(num_features));
  for (int i = 0; i < num_data; ++i) {
    for (int f = 0; f < num_features; ++f) {
      row_buf[static_cast<size_t>(f)] = X[static_cast<size_t>(i) * num_features + f];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", y.data(), num_data);
  if (weights != nullptr && !weights->empty()) {
    ds->SetFloatField("weight", weights->data(), num_data);
  }
  if (create_cuda_meta) {
    const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  }
  return ds;
}

std::vector<double> TrainAndPredict(
    const std::vector<double>& X,
    const std::vector<label_t>& y,
    const int num_data,
    const int num_features,
    const std::vector<double>& X_eval,
    const int num_eval,
    const std::unordered_map<std::string, std::string>& params,
    const int num_rounds,
    std::string* out_model_str = nullptr,
    const std::vector<label_t>* weights = nullptr) {
  Config cfg;
  cfg.Set(params);
  const bool is_cuda = (cfg.device_type == std::string("cuda"));
  auto ds = BuildDataset(X, y, num_data, num_features, cfg, is_cuda, weights);
  std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
  obj->Init(ds->metadata(), num_data);
  std::unique_ptr<Boosting> booster(
      Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type, cfg.num_gpu));
  std::vector<const Metric*> metrics;
  booster->Init(&cfg, ds.get(), obj.get(), metrics);
  for (int r = 0; r < num_rounds; ++r) {
    if (booster->TrainOneIter(nullptr, nullptr)) {
      break;
    }
  }
  if (out_model_str != nullptr) {
    *out_model_str = booster->SaveModelToString(0, -1, 0);
  }
  const int num_class = booster->NumberOfClasses();
  std::vector<double> preds(static_cast<size_t>(num_eval) * static_cast<size_t>(num_class), 0.0);
  PredictionEarlyStopInstance early_stop = CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
  booster->InitPredict(0, -1, false);
  for (int i = 0; i < num_eval; ++i) {
    booster->PredictRaw(X_eval.data() + static_cast<size_t>(i) * num_features,
                        preds.data() + static_cast<size_t>(i) * num_class,
                        &early_stop);
  }
  return preds;
}

void AssertMonotoneOnGrid(
    const std::vector<double>& X_base,
    const int num_probes,
    const int num_features,
    const int feature_idx,
    const int direction,
    const std::vector<double>& grid_vals,
    const std::unordered_map<std::string, std::string>& params,
    const std::vector<double>& X_train,
    const std::vector<label_t>& y_train,
    const int num_train,
    const int num_rounds) {
  const int G = static_cast<int>(grid_vals.size());
  std::vector<double> X_eval(static_cast<size_t>(num_probes * G) * num_features);
  for (int p = 0; p < num_probes; ++p) {
    for (int g = 0; g < G; ++g) {
      const size_t dst = static_cast<size_t>(p * G + g) * num_features;
      const size_t src = static_cast<size_t>(p) * num_features;
      for (int f = 0; f < num_features; ++f) {
        X_eval[dst + f] = X_base[src + f];
      }
      X_eval[dst + feature_idx] = grid_vals[static_cast<size_t>(g)];
    }
  }
  const std::vector<double> preds =
      TrainAndPredict(X_train, y_train, num_train, num_features, X_eval, num_probes * G, params, num_rounds);
  for (int p = 0; p < num_probes; ++p) {
    for (int g = 1; g < G; ++g) {
      const double prev = preds[static_cast<size_t>(p * G + g - 1)];
      const double curr = preds[static_cast<size_t>(p * G + g)];
      ASSERT_TRUE(std::isfinite(prev));
      ASSERT_TRUE(std::isfinite(curr));
      if (direction > 0) {
        EXPECT_GE(curr - prev, -1e-7) << "Monotone +1 violated at probe=" << p << " g=" << g;
      } else if (direction < 0) {
        EXPECT_LE(curr - prev, 1e-7) << "Monotone -1 violated at probe=" << p << " g=" << g;
      }
    }
  }
}

// 1. Advanced monotone constraints on CUDA (with & without monotone_penalty, regression & binary)
TEST(CUDAMonotoneForcedCat, AdvancedMonotoneRegressionAndBinaryParity) {
  const int N = 500;
  const int F = 4;
  std::mt19937 rng(123801);
  std::uniform_real_distribution<double> udist(-2.0, 2.0);
  std::normal_distribution<double> noise(0.0, 0.25);
  std::vector<double> X(static_cast<size_t>(N) * F);
  std::vector<label_t> y_reg(N);
  std::vector<label_t> y_bin(N);
  for (int i = 0; i < N; ++i) {
    const double x0 = udist(rng);
    const double x1 = udist(rng);
    const double x2 = udist(rng);
    const double x3 = udist(rng);
    X[i * F + 0] = x0;
    X[i * F + 1] = x1;
    X[i * F + 2] = x2;
    X[i * F + 3] = x3;
    // Deliberately include non-monotone interactions so advanced bounds are actively exercised
    const double signal = 1.5 * x0 - 1.2 * x1 + 0.8 * std::sin(2.5 * x2) + 0.4 * x0 * x3 + noise(rng);
    y_reg[i] = static_cast<label_t>(signal);
    y_bin[i] = (signal > 0.0) ? 1.0f : 0.0f;
  }

  std::vector<double> grid;
  for (int g = 0; g <= 20; ++g) {
    grid.push_back(-2.0 + 0.2 * g);
  }

  for (const std::string obj : {"regression", "binary"}) {
    const auto& y = (obj == "regression") ? y_reg : y_bin;
    for (const std::string penalty : {"0.0", "1.5"}) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", obj},
          {"monotone_constraints", "1,-1,0,0"},
          {"monotone_constraints_method", "advanced"},
          {"monotone_penalty", penalty},
          {"num_leaves", "15"},
          {"learning_rate", "0.1"},
          {"min_data_in_leaf", "10"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";
      gpu_p["quant_mode"] = "none";

      const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 12);
      const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 12);
      double max_diff = 0.0;
      for (int i = 0; i < N; ++i) {
        ASSERT_TRUE(std::isfinite(p_gpu[i]));
        max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
      }
      EXPECT_LT(max_diff, 1e-4) << "obj=" << obj << " penalty=" << penalty;

      // Verify strict monotonicity on both constrained features on a dense probe grid
      AssertMonotoneOnGrid(X, 24, F, 0, +1, grid, gpu_p, X, y, N, 12);
      AssertMonotoneOnGrid(X, 24, F, 1, -1, grid, gpu_p, X, y, N, 12);
    }
  }
}

// 2. Forced splits on categorical features on CUDA (single, nested, mixed numerical+categorical)
TEST(CUDAMonotoneForcedCat, ForcedCategoricalSplitsParity) {
  const int N = 480;
  const int F = 4;
  std::mt19937 rng(123802);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(N) * F);
  std::vector<label_t> y(N);
  for (int i = 0; i < N; ++i) {
    const int c0 = i % 6;
    const int c1 = (i / 3) % 5;
    const double x2 = ndist(rng);
    const double x3 = ndist(rng);
    X[i * F + 0] = static_cast<double>(c0);
    X[i * F + 1] = static_cast<double>(c1);
    X[i * F + 2] = x2;
    X[i * F + 3] = x3;
    const double cat_eff = (c0 == 2 ? 2.5 : (c0 == 4 ? -1.8 : 0.2 * c0)) + (c1 == 3 ? -1.5 : 0.3 * c1);
    y[i] = static_cast<label_t>(cat_eff + 0.7 * x2 - 0.5 * x3 + 0.15 * ndist(rng));
  }

  // Nested forced split: root on categorical f=0 (cat 2), left child on categorical f=1 (cat 3),
  // right child on numerical f=2 (threshold 0.0)
  const std::string forced_json =
      "{\"feature\": 0, \"threshold\": 2, "
      "\"left\": {\"feature\": 1, \"threshold\": 3}, "
      "\"right\": {\"feature\": 2, \"threshold\": 0.0}}";
  ScopedTempFile fs_file(forced_json, "forced_cat.json");

  std::unordered_map<std::string, std::string> base = {
      {"objective", "regression"},
      {"categorical_feature", "0,1"},
      {"forcedsplits_filename", fs_file.path},
      {"num_leaves", "15"},
      {"learning_rate", "0.1"},
      {"min_data_in_leaf", "8"},
      {"verbose", "-1"},
      {"num_threads", "2"},
  };
  auto cpu_p = base;
  cpu_p["device_type"] = "cpu";
  auto gpu_p = base;
  gpu_p["device_type"] = "cuda";
  gpu_p["quant_mode"] = "none";

  std::string cpu_model, gpu_model;
  const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 8, &cpu_model);
  const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 8, &gpu_model);

  // Root split must be on feature 0 (the forced categorical split)
  EXPECT_NE(gpu_model.find("split_feature=0 "), std::string::npos);
  double max_diff = 0.0;
  for (int i = 0; i < N; ++i) {
    ASSERT_TRUE(std::isfinite(p_gpu[i]));
    max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
  }
  EXPECT_LT(max_diff, 1e-4);

  // Also test quantized CUDA with categorical forced split
  auto gpu_q = base;
  gpu_q["device_type"] = "cuda";
  gpu_q["use_quantized_grad"] = "true";
  gpu_q["num_grad_quant_bins"] = "32";
  std::string gpu_q_model;
  const auto p_gpu_q = TrainAndPredict(X, y, N, F, X, N, gpu_q, 8, &gpu_q_model);
  EXPECT_NE(gpu_q_model.find("split_feature=0 "), std::string::npos);
  for (double v : p_gpu_q) {
    ASSERT_TRUE(std::isfinite(v));
  }
}

// 3. Forced splits combined with intermediate & advanced monotone constraints on CUDA
TEST(CUDAMonotoneForcedCat, ForcedSplitsWithIntermediateAndAdvancedMonotone) {
  const int N = 500;
  const int F = 4;
  std::mt19937 rng(123803);
  std::uniform_real_distribution<double> udist(-2.0, 2.0);
  std::normal_distribution<double> noise(0.0, 0.2);
  std::vector<double> X(static_cast<size_t>(N) * F);
  std::vector<label_t> y(N);
  for (int i = 0; i < N; ++i) {
    const double x0 = udist(rng);
    const double x1 = udist(rng);
    const double x2 = udist(rng);
    const int c3 = i % 5;
    X[i * F + 0] = x0;
    X[i * F + 1] = x1;
    X[i * F + 2] = x2;
    X[i * F + 3] = static_cast<double>(c3);
    y[i] = static_cast<label_t>(1.6 * x0 - 1.3 * x1 + 0.9 * x2 + (c3 == 1 ? 1.2 : -0.3 * c3) + noise(rng));
  }

  std::vector<double> grid;
  for (int g = 0; g <= 20; ++g) {
    grid.push_back(-2.0 + 0.2 * g);
  }

  // Test both a numerical forced split on non-monotone feature 2 and a categorical forced split on feature 3
  const std::vector<std::pair<std::string, std::string>> forced_cases = {
      {"num_forced", "{\"feature\": 2, \"threshold\": 0.0}"},
      {"cat_forced", "{\"feature\": 3, \"threshold\": 1, \"right\": {\"feature\": 2, \"threshold\": 0.2}}"},
  };

  for (const auto& fc : forced_cases) {
    ScopedTempFile fs_file(fc.second, fc.first + ".json");
    for (const std::string method : {"basic", "intermediate", "advanced"}) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", "regression"},
          {"categorical_feature", "3"},
          {"monotone_constraints", "1,-1,0,0"},
          {"monotone_constraints_method", method},
          {"forcedsplits_filename", fs_file.path},
          {"num_leaves", "15"},
          {"learning_rate", "0.1"},
          {"min_data_in_leaf", "10"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";
      gpu_p["quant_mode"] = "none";

      const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 10);
      const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 10);
      double max_diff = 0.0;
      for (int i = 0; i < N; ++i) {
        ASSERT_TRUE(std::isfinite(p_gpu[i]));
        max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
      }
      EXPECT_LT(max_diff, 1e-4) << "case=" << fc.first << " method=" << method;

      // Monotonicity MUST hold on f=0 (+1) and f=1 (-1)
      AssertMonotoneOnGrid(X, 20, F, 0, +1, grid, gpu_p, X, y, N, 10);
      AssertMonotoneOnGrid(X, 20, F, 1, -1, grid, gpu_p, X, y, N, 10);
    }
  }
}

// 4. Quantized gradients with categorical features of >256 bins on CUDA (300, 512, 1024 bins)
TEST(CUDAMonotoneForcedCat, QuantizedGradHighCardinalityCategorical) {
  for (const int card : {300, 512, 1024}) {
    const int N = std::max(2400, card * 4);
    const int F = 3;
    std::mt19937 rng(123804 + card);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::vector<double> cat_effect(static_cast<size_t>(card));
    for (int c = 0; c < card; ++c) {
      cat_effect[static_cast<size_t>(c)] = ((c % 7) - 3) * 0.6;
    }
    std::vector<double> X(static_cast<size_t>(N) * F);
    std::vector<label_t> y_reg(N);
    std::vector<label_t> y_bin(N);
    std::vector<label_t> y_multi(N);
    for (int i = 0; i < N; ++i) {
      const int c = i % card;
      const double x1 = ndist(rng);
      const double x2 = ndist(rng);
      X[i * F + 0] = static_cast<double>(c);
      X[i * F + 1] = x1;
      X[i * F + 2] = x2;
      const double s = cat_effect[static_cast<size_t>(c)] + 0.5 * x1 - 0.4 * x2 + 0.1 * ndist(rng);
      y_reg[i] = static_cast<label_t>(s);
      y_bin[i] = (s > 0.0) ? 1.0f : 0.0f;
      y_multi[i] = static_cast<label_t>((s < -0.5) ? 0 : ((s < 0.5) ? 1 : 2));
    }

    auto check_obj = [&](const std::string& obj, const std::vector<label_t>& y, int num_class) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", obj},
          {"categorical_feature", "0"},
          {"use_quantized_grad", "true"},
          {"num_grad_quant_bins", "32"},
          {"stochastic_rounding", "false"},
          {"min_data_per_group", "4"},
          {"cat_smooth", "1.0"},
          {"num_leaves", "15"},
          {"learning_rate", "0.1"},
          {"min_data_in_leaf", "10"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      if (num_class > 1) {
        base["num_class"] = std::to_string(num_class);
      }
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";

      const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 8);
      const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 8);
      double sum_sq_diff = 0.0;
      double sum_sq_cpu = 0.0;
      for (size_t k = 0; k < p_gpu.size(); ++k) {
        ASSERT_TRUE(std::isfinite(p_gpu[k]));
        const double d = p_gpu[k] - p_cpu[k];
        sum_sq_diff += d * d;
        sum_sq_cpu += p_cpu[k] * p_cpu[k];
      }
      const double rmse_diff = std::sqrt(sum_sq_diff / static_cast<double>(p_gpu.size()));
      const double cpu_rms = std::sqrt(sum_sq_cpu / static_cast<double>(p_gpu.size()));
      EXPECT_LT(rmse_diff, std::max(0.08, 0.12 * cpu_rms))
          << "card=" << card << " obj=" << obj << " rmse_diff=" << rmse_diff;
    };

    check_obj("regression", y_reg, 1);
    if (card == 300) {
      check_obj("binary", y_bin, 1);
      check_obj("multiclass", y_multi, 3);
    }
  }
}

// 5. Many-vs-many categorical search beyond 255 categories on CUDA
TEST(CUDAMonotoneForcedCat, ManyVsManyBeyond255SelectsRareHighSignalCategories) {
  // Construct 360 categories where categories 0..269 are frequent (12 rows each) with y ~ 0,
  // and categories 270..359 are rarer (6 rows each, ranked > 255 by frequency!) with y ~ +5.0.
  // If CUDA truncated to the 255 most frequent categories, it could NEVER split out categories 270..359!
  const int freq_cats = 270;
  const int rare_cats = 90;
  const int total_cats = freq_cats + rare_cats;
  const int freq_cnt = 12;
  const int rare_cnt = 6;
  const int N = freq_cats * freq_cnt + rare_cats * rare_cnt;
  const int F = 2;
  std::mt19937 rng(123805);
  std::normal_distribution<double> noise(0.0, 0.05);
  std::vector<double> X(static_cast<size_t>(N) * F);
  std::vector<label_t> y(N);
  int idx = 0;
  for (int c = 0; c < freq_cats; ++c) {
    for (int r = 0; r < freq_cnt; ++r) {
      X[idx * F + 0] = static_cast<double>(c);
      X[idx * F + 1] = noise(rng);
      y[idx] = static_cast<label_t>(noise(rng));
      ++idx;
    }
  }
  for (int c = freq_cats; c < total_cats; ++c) {
    for (int r = 0; r < rare_cnt; ++r) {
      X[idx * F + 0] = static_cast<double>(c);
      X[idx * F + 1] = noise(rng);
      y[idx] = static_cast<label_t>(5.0 + noise(rng));
      ++idx;
    }
  }
  ASSERT_EQ(idx, N);

  // Test both max_cat_threshold=128 (<= 256) and max_cat_threshold=300 (> 256 global prefix scan)
  for (const std::string mct : {"128", "300"}) {
    for (const bool quant : {false, true}) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", "regression"},
          {"categorical_feature", "0"},
          {"max_cat_threshold", mct},
          {"cat_smooth", "1.0"},
          {"cat_l2", "1.0"},
          {"min_data_per_group", "2"},
          {"min_data_in_leaf", "10"},
          {"num_leaves", "4"},
          {"learning_rate", "0.5"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      if (quant) {
        base["use_quantized_grad"] = "true";
        base["num_grad_quant_bins"] = "32";
        base["stochastic_rounding"] = "false";
      }
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";
      if (!quant) {
        gpu_p["quant_mode"] = "none";
      }

      const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 6);
      const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 6);

      // Verify rare categories (270..359) were separated from frequent categories (0..269)
      double mean_freq = 0.0, mean_rare = 0.0;
      const int freq_rows = freq_cats * freq_cnt;
      for (int i = 0; i < freq_rows; ++i) {
        mean_freq += p_gpu[i];
      }
      mean_freq /= static_cast<double>(freq_rows);
      for (int i = freq_rows; i < N; ++i) {
        mean_rare += p_gpu[i];
      }
      mean_rare /= static_cast<double>(N - freq_rows);
      EXPECT_LT(std::fabs(mean_freq - 0.0), 0.3) << "mct=" << mct << " quant=" << quant;
      EXPECT_GT(mean_rare, 4.5) << "Rare categories ranked >255 must be selected! mct=" << mct << " quant=" << quant;

      double max_diff = 0.0;
      for (int i = 0; i < N; ++i) {
        max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
      }
      EXPECT_LT(max_diff, quant ? 0.15 : 1e-3) << "mct=" << mct << " quant=" << quant;
    }
  }

  // Exercise the global-memory prefix scan (> 256 thresholds):
  // (used_bin + 1) / 2 must exceed 256, so use 600 categories (310 frequent low-signal,
  // 290 rarer high-signal) with max_cat_threshold=300 so optimal prefix > 256.
  {
    const int g_freq = 310;
    const int g_rare = 290;
    const int g_total = g_freq + g_rare;
    const int g_cnt = 4;
    const int gN = g_total * g_cnt;
    std::vector<double> gX(static_cast<size_t>(gN) * F);
    std::vector<label_t> gy(gN);
    int gi = 0;
    for (int c = 0; c < g_total; ++c) {
      const double base_y = (c < g_freq) ? 0.0 : 4.0;
      for (int r = 0; r < g_cnt; ++r) {
        gX[gi * F + 0] = static_cast<double>(c);
        gX[gi * F + 1] = noise(rng);
        gy[gi] = static_cast<label_t>(base_y + noise(rng));
        ++gi;
      }
    }
    for (const bool quant : {false, true}) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", "regression"},
          {"categorical_feature", "0"},
          {"max_cat_threshold", "300"},
          {"cat_smooth", "1.0"},
          {"cat_l2", "1.0"},
          {"min_data_per_group", "2"},
          {"min_data_in_leaf", "10"},
          {"num_leaves", "4"},
          {"learning_rate", "0.5"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      if (quant) {
        base["use_quantized_grad"] = "true";
        base["num_grad_quant_bins"] = "32";
        base["stochastic_rounding"] = "false";
      }
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";
      if (!quant) {
        gpu_p["quant_mode"] = "none";
      }
      const auto p_cpu = TrainAndPredict(gX, gy, gN, F, gX, gN, cpu_p, 6);
      const auto p_gpu = TrainAndPredict(gX, gy, gN, F, gX, gN, gpu_p, 6);
      double mean_lo = 0.0, mean_hi = 0.0;
      for (int i = 0; i < g_freq * g_cnt; ++i) mean_lo += p_gpu[i];
      mean_lo /= static_cast<double>(g_freq * g_cnt);
      for (int i = g_freq * g_cnt; i < gN; ++i) mean_hi += p_gpu[i];
      mean_hi /= static_cast<double>(g_rare * g_cnt);
      EXPECT_LT(std::fabs(mean_lo), 0.3) << "global scan quant=" << quant;
      EXPECT_GT(mean_hi, 3.5) << "global scan quant=" << quant;
      double max_diff = 0.0;
      for (int i = 0; i < gN; ++i) {
        max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
      }
      EXPECT_LT(max_diff, quant ? 0.15 : 1e-3) << "global scan quant=" << quant;
    }
  }
}

// 6. Edge cases: forced split on monotone feature (opposing & aligned), empty forced categorical child
//    with path_smooth > 0, forced categorical child exceeding max_depth, and advanced monotone with
//    quantized gradients, missing values (local_imputation), and >256 numerical bins.
TEST(CUDAMonotoneForcedCat, ForcedSplitEdgeCasesAndAdvancedExtendedCoverage) {
  std::mt19937 rng(123806);
  std::uniform_real_distribution<double> u(-2.0, 2.0);
  std::normal_distribution<double> noise(0.0, 0.1);

  // (a) Forced split on a monotone-constrained feature where y = -2*x0 contradicts mc=+1:
  //     BOTH CPU and CUDA must reject the violating forced split and preserve monotonicity.
  {
    const int N = 300;
    const int F = 3;
    std::vector<double> X(static_cast<size_t>(N) * F);
    std::vector<label_t> y(N);
    for (int i = 0; i < N; ++i) {
      X[i * F + 0] = u(rng);
      X[i * F + 1] = u(rng);
      X[i * F + 2] = u(rng);
      y[i] = static_cast<label_t>(-2.0 * X[i * F + 0] + 1.5 * X[i * F + 1] + noise(rng));
    }
    ScopedTempFile fs(R"({"feature": 0, "threshold": 0.0})", "fs_mono_viol.json");
    for (const std::string method : {"basic", "intermediate", "advanced"}) {
      std::unordered_map<std::string, std::string> base = {
          {"objective", "regression"},
          {"monotone_constraints", "1,0,0"},
          {"monotone_constraints_method", method},
          {"forcedsplits_filename", fs.path},
          {"num_leaves", "15"},
          {"learning_rate", "0.1"},
          {"min_data_in_leaf", "10"},
          {"verbose", "-1"},
          {"num_threads", "2"},
      };
      auto cpu_p = base;
      cpu_p["device_type"] = "cpu";
      auto gpu_p = base;
      gpu_p["device_type"] = "cuda";
      gpu_p["quant_mode"] = "none";

      // Sweep grid on feature 0 to verify monotonicity holds strictly on GPU & CPU.
      std::vector<double> grid;
      const int G = 40;
      for (int r = 0; r < 5; ++r) {
        for (int g = 0; g < G; ++g) {
          grid.push_back(-2.0 + 4.0 * static_cast<double>(g) / (G - 1));
          grid.push_back(X[r * F + 1]);
          grid.push_back(X[r * F + 2]);
        }
      }
      const auto p_cpu = TrainAndPredict(X, y, N, F, grid, 5 * G, cpu_p, 6);
      const auto p_gpu = TrainAndPredict(X, y, N, F, grid, 5 * G, gpu_p, 6);
      for (int r = 0; r < 5; ++r) {
        for (int g = 1; g < G; ++g) {
          EXPECT_GE(p_gpu[r * G + g] - p_gpu[r * G + g - 1], -1e-6) << "GPU violated mc=+1 method=" << method;
          EXPECT_GE(p_cpu[r * G + g] - p_cpu[r * G + g - 1], -1e-6) << "CPU violated mc=+1 method=" << method;
        }
      }
      double max_diff = 0.0;
      for (size_t k = 0; k < p_gpu.size(); ++k) {
        max_diff = std::max(max_diff, std::fabs(p_gpu[k] - p_cpu[k]));
      }
      EXPECT_LT(max_diff, 1e-3) << "method=" << method;
    }
  }

  // (b) Empty forced categorical child under path_smooth=100 must be rejected (no empty leaf).
  {
    const int N = 200;
    const int F = 2;
    std::vector<double> X(static_cast<size_t>(N) * F);
    std::vector<label_t> y(N);
    for (int i = 0; i < N; ++i) {
      X[i * F + 0] = (i < 100) ? 0.0 : 1.0;
      X[i * F + 1] = u(rng);
      y[i] = static_cast<label_t>((i < 100) ? 0.0 : 2.0);
    }
    // Root forces cat 0 left (all rows have cat 0); left child forces cat 1 (absent from left leaf!)
    ScopedTempFile fs(R"({"feature": 0, "threshold": 0, "left": {"feature": 0, "threshold": 1}})",
                      "fs_empty_cat.json");
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"categorical_feature", "0"},
        {"forcedsplits_filename", fs.path},
        {"path_smooth", "100.0"},
        {"num_leaves", "4"},
        {"min_data_in_leaf", "5"},
        {"verbose", "-1"},
        {"num_threads", "2"},
    };
    std::string model_gpu, model_cpu;
    auto cpu_p = base;
    cpu_p["device_type"] = "cpu";
    auto gpu_p = base;
    gpu_p["device_type"] = "cuda";
    gpu_p["quant_mode"] = "none";
    const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 1, &model_cpu);
    const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 1, &model_gpu);
    // Verify tree has no empty leaf (leaf_count line has no 0 entry)
    const size_t lc_pos = model_gpu.find("leaf_count=");
    ASSERT_NE(lc_pos, std::string::npos);
    const size_t lc_end = model_gpu.find('\n', lc_pos);
    const std::string lc_line = model_gpu.substr(lc_pos, lc_end - lc_pos);
    EXPECT_EQ(lc_line.find("=0"), std::string::npos) << lc_line;
    EXPECT_EQ(lc_line.find(" 0"), std::string::npos) << lc_line;
    double max_diff = 0.0;
    for (int i = 0; i < N; ++i) {
      ASSERT_TRUE(std::isfinite(p_gpu[i]));
      max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
    }
    EXPECT_LT(max_diff, 1e-4);
  }

  // (c) Forced categorical child exceeding max_depth=1 must NOT create depth-2 splits.
  {
    const int N = 240;
    const int F = 2;
    std::vector<double> X(static_cast<size_t>(N) * F);
    std::vector<label_t> y(N);
    for (int i = 0; i < N; ++i) {
      X[i * F + 0] = u(rng);
      X[i * F + 1] = static_cast<double>(i % 4);
      y[i] = static_cast<label_t>(2.0 * (X[i * F + 0] > 0.0) + 1.5 * (X[i * F + 1] == 1.0) + noise(rng));
    }
    ScopedTempFile fs(R"({"feature": 0, "threshold": 0.0, "left": {"feature": 1, "threshold": 1}})",
                      "fs_maxdepth.json");
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"categorical_feature", "1"},
        {"forcedsplits_filename", fs.path},
        {"max_depth", "1"},
        {"num_leaves", "4"},
        {"min_data_in_leaf", "5"},
        {"verbose", "-1"},
        {"num_threads", "2"},
    };
    std::string model_gpu, model_cpu;
    auto cpu_p = base;
    cpu_p["device_type"] = "cpu";
    auto gpu_p = base;
    gpu_p["device_type"] = "cuda";
    gpu_p["quant_mode"] = "none";
    const auto p_cpu = TrainAndPredict(X, y, N, F, X, N, cpu_p, 1, &model_cpu);
    const auto p_gpu = TrainAndPredict(X, y, N, F, X, N, gpu_p, 1, &model_gpu);
    EXPECT_NE(model_gpu.find("num_leaves=2"), std::string::npos);
    double max_diff = 0.0;
    for (int i = 0; i < N; ++i) {
      max_diff = std::max(max_diff, std::fabs(p_gpu[i] - p_cpu[i]));
    }
    EXPECT_LT(max_diff, 1e-4);
  }

  // (d) Advanced monotone with quantized gradients, missing values (local_imputation), and max_bin=511.
  {
    const int N = 600;
    const int F = 3;
    std::vector<double> X(static_cast<size_t>(N) * F);
    std::vector<label_t> y(N);
    for (int i = 0; i < N; ++i) {
      const double x0 = u(rng);
      const double x1 = u(rng);
      const double x2 = u(rng);
      X[i * F + 0] = (i % 13 == 0) ? std::numeric_limits<double>::quiet_NaN() : x0;
      X[i * F + 1] = x1;
      X[i * F + 2] = x2;
      y[i] = static_cast<label_t>(1.8 * x0 - 1.4 * x1 + 0.6 * x2 + noise(rng));
    }
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"monotone_constraints", "1,-1,0"},
        {"monotone_constraints_method", "advanced"},
        {"missing_value_policy", "local_imputation"},
        {"max_bin", "511"},
        {"use_quantized_grad", "true"},
        {"num_grad_quant_bins", "32"},
        {"stochastic_rounding", "false"},
        {"quant_train_renew_leaf", "false"},
        {"num_leaves", "15"},
        {"min_data_in_leaf", "10"},
        {"verbose", "-1"},
        {"num_threads", "2"},
    };
    auto gpu_p = base;
    gpu_p["device_type"] = "cuda";
    std::vector<double> grid;
    const int G = 40;
    for (int g = 0; g < G; ++g) {
      grid.push_back(-2.0 + 4.0 * static_cast<double>(g) / (G - 1));
      grid.push_back(0.2);
      grid.push_back(-0.1);
    }
    const auto p_gpu = TrainAndPredict(X, y, N, F, grid, G, gpu_p, 8);
    for (int g = 1; g < G; ++g) {
      ASSERT_TRUE(std::isfinite(p_gpu[g]));
      EXPECT_GE(p_gpu[g] - p_gpu[g - 1], -1e-6);
    }
  }
}

// 7. Regression test for #1448: scalar CUDA with cuda_precision=fp32, local_imputation /
//    random_local_imputation, and row weights must never split observed from missing rows
//    when all observed values are identical (nor diverge on empty-bin node_sig).
TEST(CUDAMonotoneForcedCat, LocalImputationFP32WeightedConstantObservedNoSpuriousSplit) {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> X_base = {-1.0, -1.0, kNaN, kNaN};
  const std::vector<label_t> y_base = {1.0f, 1.0f, -1.0f, -1.0f};
  const std::vector<label_t> w_base = {0.4f, 0.6f, 0.5f, 0.5f};

  for (const int repeat : {1, 8}) {
    for (const float scale : {1.0f, 1e8f}) {
      std::vector<double> X;
      std::vector<label_t> y, w;
      for (int r = 0; r < repeat; ++r) {
        X.insert(X.end(), X_base.begin(), X_base.end());
        y.insert(y.end(), y_base.begin(), y_base.end());
        for (const float wi : w_base) {
          w.push_back(wi * scale);
        }
      }
      const int n = static_cast<int>(y.size());
      for (const std::string policy : {"local_imputation", "random_local_imputation"}) {
        for (const std::string prec : {"fp64", "fp32"}) {
          for (const std::string plan : {"auto", "auto,nonquant_hist_cost:off"}) {
            for (const int max_depth : {-1, 2}) {
              std::unordered_map<std::string, std::string> p = {
                  {"objective", "regression"},
                  {"device_type", "cuda"},
                  {"cuda_precision", prec},
                  {"quant_mode", "none"},
                  {"cuda_plan", plan},
                  {"missing_value_policy", policy},
                  {"boost_from_average", "false"},
                  {"num_leaves", max_depth > 0 ? "4" : "31"},
                  {"max_depth", std::to_string(max_depth)},
                  {"min_data_in_leaf", "1"},
                  {"min_data_in_bin", "1"},
                  {"min_sum_hessian_in_leaf", "0"},
                  {"feature_pre_filter", "false"},
                  {"learning_rate", "1.0"},
                  {"verbose", "-1"},
              };
              std::string model_str;
              const auto preds = TrainAndPredict(X, y, n, 1, X, n, p, 1, &model_str, &w);
              EXPECT_NE(model_str.find("num_leaves=1"), std::string::npos)
                  << "spurious split for repeat=" << repeat << " scale=" << scale
                  << " policy=" << policy << " prec=" << prec << " plan=" << plan
                  << " max_depth=" << max_depth;
              for (const double v : preds) {
                EXPECT_NEAR(v, 0.0, 1e-5);
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
