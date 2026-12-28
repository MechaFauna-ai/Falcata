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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace Falcata {
namespace {

struct SynthData {
  int n_rows = 0;
  int n_feats = 0;
  std::vector<double> X;
  std::vector<label_t> y;
  std::vector<int> eras;
};

SynthData MakeSyntheticDataset(int n_rows, int n_feats, int num_classes, int num_eras,
                               bool with_nans, bool has_cat_last, uint32_t seed) {
  SynthData d;
  d.n_rows = n_rows;
  d.n_feats = n_feats;
  d.X.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats));
  d.y.resize(static_cast<size_t>(n_rows));
  d.eras.resize(static_cast<size_t>(n_rows), 0);

  std::mt19937 rng(seed);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::uniform_int_distribution<int> cat_dist(0, 4);

  for (int i = 0; i < n_rows; ++i) {
    const int e = (num_eras > 0) ? (i * num_eras / n_rows) : 0;
    d.eras[static_cast<size_t>(i)] = 10 + e;
    for (int f = 0; f < n_feats; ++f) {
      double v = 0.0;
      if (has_cat_last && f == n_feats - 1) {
        v = static_cast<double>(cat_dist(rng));
      } else {
        v = norm_dist(rng);
        if (with_nans && ((i * 11 + f * 5) % 23 == 0)) {
          v = std::numeric_limits<double>::quiet_NaN();
        }
      }
      d.X[static_cast<size_t>(i) * n_feats + f] = v;
    }
    const double x0 = std::isnan(d.X[static_cast<size_t>(i) * n_feats + 0])
                          ? 0.0
                          : d.X[static_cast<size_t>(i) * n_feats + 0];
    const double x1 = (n_feats > 1 && !std::isnan(d.X[static_cast<size_t>(i) * n_feats + 1]))
                          ? d.X[static_cast<size_t>(i) * n_feats + 1]
                          : 0.0;
    const double x2 = (n_feats > 2 && !std::isnan(d.X[static_cast<size_t>(i) * n_feats + 2]))
                          ? d.X[static_cast<size_t>(i) * n_feats + 2]
                          : 0.0;
    const double cat_eff = has_cat_last ? (0.4 * d.X[static_cast<size_t>(i) * n_feats + n_feats - 1] - 0.8) : 0.0;
    const double era_flip = (num_eras > 1 && (e % 2 == 1)) ? -1.0 : 1.0;
    const double signal = 1.4 * x0 - 0.9 * x1 + 0.7 * era_flip * x2 + 0.5 * x0 * x1 + cat_eff;
    if (num_classes <= 1) {
      d.y[static_cast<size_t>(i)] = static_cast<label_t>(signal + 0.25 * norm_dist(rng));
    } else if (num_classes == 2) {
      const double p = 1.0 / (1.0 + std::exp(-signal));
      d.y[static_cast<size_t>(i)] = static_cast<label_t>(p > 0.5 ? 1.0 : 0.0);
    } else {
      const double s0 = signal;
      const double s1 = -0.8 * x0 + 1.3 * x1 + 0.3 * x2;
      const double s2 = 0.5 * x2 - 0.4 * x0 - 0.5 * x1;
      int cls = 0;
      if (s1 > s0 && s1 >= s2) cls = 1;
      else if (s2 > s0 && s2 > s1) cls = 2;
      d.y[static_cast<size_t>(i)] = static_cast<label_t>(cls);
    }
  }
  return d;
}

std::unique_ptr<Dataset> BuildDataset(const SynthData& d, const Config& cfg, bool set_eras) {
  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(d.n_feats));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(d.n_feats));
  std::vector<double*> val_ptrs(static_cast<size_t>(d.n_feats));
  std::vector<int*> idx_ptrs(static_cast<size_t>(d.n_feats));
  std::vector<int> sizes(static_cast<size_t>(d.n_feats), d.n_rows);
  for (int f = 0; f < d.n_feats; ++f) {
    sample_values[f].resize(static_cast<size_t>(d.n_rows));
    sample_indices[f].resize(static_cast<size_t>(d.n_rows));
    for (int i = 0; i < d.n_rows; ++i) {
      sample_values[f][i] = d.X[static_cast<size_t>(i) * d.n_feats + f];
      sample_indices[f][i] = i;
    }
    val_ptrs[f] = sample_values[f].data();
    idx_ptrs[f] = sample_indices[f].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), d.n_feats, sizes.data(),
      static_cast<size_t>(d.n_rows), d.n_rows, d.n_rows));
  std::vector<double> row(static_cast<size_t>(d.n_feats));
  for (int i = 0; i < d.n_rows; ++i) {
    for (int f = 0; f < d.n_feats; ++f) {
      row[static_cast<size_t>(f)] = d.X[static_cast<size_t>(i) * d.n_feats + f];
    }
    ds->PushOneRow(0, i, row);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", d.y.data(), d.n_rows);
  if (set_eras) {
    ds->SetIntField("era", d.eras.data(), d.n_rows);
  }
  if (cfg.device_type == std::string("cuda")) {
    const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  }
  return ds;
}

struct TrainResult {
  std::string model_str;
  std::vector<double> preds;
  double metric_val = 0.0;
};

TrainResult TrainAndPredict(const SynthData& d,
                            const std::unordered_map<std::string, std::string>& params,
                            int num_rounds,
                            int num_classes,
                            bool set_eras) {
  Config cfg;
  cfg.Set(params);
  auto ds = BuildDataset(d, cfg, set_eras);
  std::unique_ptr<ObjectiveFunction> obj(
      ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
  obj->Init(ds->metadata(), ds->num_data());
  std::unique_ptr<Boosting> bst(
      Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type, cfg.num_gpu));
  bst->Init(&cfg, ds.get(), obj.get(), {});
  for (int r = 0; r < num_rounds; ++r) {
    bst->TrainOneIter(nullptr, nullptr);
  }
  TrainResult res;
  res.model_str = bst->SaveModelToString(0, -1, 0);
  bst->InitPredict(0, -1, false);
  const int out_dim = (num_classes > 2) ? num_classes : 1;
  res.preds.resize(static_cast<size_t>(d.n_rows) * static_cast<size_t>(out_dim));
  std::vector<double> row_out(static_cast<size_t>(out_dim), 0.0);
  for (int i = 0; i < d.n_rows; ++i) {
    bst->Predict(d.X.data() + static_cast<size_t>(i) * d.n_feats, row_out.data(), nullptr);
    for (int k = 0; k < out_dim; ++k) {
      res.preds[static_cast<size_t>(i) * out_dim + k] = row_out[static_cast<size_t>(k)];
    }
  }
  if (num_classes <= 1) {
    double mse = 0.0;
    for (int i = 0; i < d.n_rows; ++i) {
      const double diff = res.preds[static_cast<size_t>(i)] - static_cast<double>(d.y[static_cast<size_t>(i)]);
      mse += diff * diff;
    }
    res.metric_val = std::sqrt(mse / static_cast<double>(d.n_rows));
  } else if (num_classes == 2) {
    int correct = 0;
    for (int i = 0; i < d.n_rows; ++i) {
      const int pred_cls = (res.preds[static_cast<size_t>(i)] >= 0.5) ? 1 : 0;
      if (pred_cls == static_cast<int>(d.y[static_cast<size_t>(i)])) ++correct;
    }
    res.metric_val = static_cast<double>(correct) / static_cast<double>(d.n_rows);
  } else {
    int correct = 0;
    for (int i = 0; i < d.n_rows; ++i) {
      int best_c = 0;
      double best_p = res.preds[static_cast<size_t>(i) * out_dim];
      for (int c = 1; c < out_dim; ++c) {
        if (res.preds[static_cast<size_t>(i) * out_dim + c] > best_p) {
          best_p = res.preds[static_cast<size_t>(i) * out_dim + c];
          best_c = c;
        }
      }
      if (best_c == static_cast<int>(d.y[static_cast<size_t>(i)])) ++correct;
    }
    res.metric_val = static_cast<double>(correct) / static_cast<double>(d.n_rows);
  }
  return res;
}

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT_EQ(a.size(), b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i]));
    EXPECT_TRUE(std::isfinite(b[i]));
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// ============================================================================
// 1. linear_split_gain (GBDT-PL) + GOSS on CUDA
// ============================================================================

TEST(CUDAGossPLEraOblique, LinearSplitGainGossRegressionBinaryMulticlass) {
  // Regression with categorical + NaNs + GOSS (learning_rate=0.25 -> GOSS active from iter 4..11)
  {
    const auto d = MakeSyntheticDataset(640, 6, 1, 0, /*with_nans=*/true, /*has_cat_last=*/true, 1001);
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"data_sample_strategy", "goss"},
        {"top_rate", "0.3"},
        {"other_rate", "0.2"},
        {"linear_tree", "true"},
        {"linear_split_gain", "true"},
        {"linear_lambda", "0.1"},
        {"categorical_feature", "5"},
        {"num_leaves", "7"},
        {"max_depth", "3"},
        {"min_data_in_leaf", "15"},
        {"learning_rate", "0.25"},
        {"seed", "42"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";
    auto p_gpu_det = p_gpu;
    p_gpu_det["deterministic"] = "true";

    const auto r_cpu = TrainAndPredict(d, p_cpu, 12, 1, false);
    const auto r_gpu1 = TrainAndPredict(d, p_gpu, 12, 1, false);
    const auto r_gpu2 = TrainAndPredict(d, p_gpu, 12, 1, false);
    const auto r_gpu_det1 = TrainAndPredict(d, p_gpu_det, 12, 1, false);
    const auto r_gpu_det2 = TrainAndPredict(d, p_gpu_det, 12, 1, false);

    // CUDA GOSS + GBDT-PL must be bit-reproducible across repeated runs.
    EXPECT_EQ(r_gpu1.model_str, r_gpu2.model_str);
    EXPECT_EQ(r_gpu1.preds, r_gpu2.preds);
    EXPECT_EQ(r_gpu_det1.model_str, r_gpu_det2.model_str);
    EXPECT_EQ(r_gpu_det1.preds, r_gpu_det2.preds);
    // Strong RMSE improvement and parity with CPU GOSS + GBDT-PL.
    EXPECT_LT(r_gpu1.metric_val, 0.85);
    EXPECT_NEAR(r_gpu1.metric_val, r_cpu.metric_val, 0.15);
  }

  // Binary classification with GOSS + GBDT-PL
  {
    const auto d = MakeSyntheticDataset(640, 5, 2, 0, /*with_nans=*/false, /*has_cat_last=*/false, 1002);
    std::unordered_map<std::string, std::string> base = {
        {"objective", "binary"},
        {"data_sample_strategy", "goss"},
        {"top_rate", "0.3"},
        {"other_rate", "0.2"},
        {"linear_tree", "true"},
        {"linear_split_gain", "true"},
        {"linear_lambda", "0.2"},
        {"num_leaves", "7"},
        {"max_depth", "3"},
        {"min_data_in_leaf", "15"},
        {"learning_rate", "0.25"},
        {"seed", "43"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";

    const auto r_cpu = TrainAndPredict(d, p_cpu, 12, 2, false);
    const auto r_gpu = TrainAndPredict(d, p_gpu, 12, 2, false);
    EXPECT_GT(r_gpu.metric_val, 0.85);
    EXPECT_NEAR(r_gpu.metric_val, r_cpu.metric_val, 0.08);
  }

  // Multiclass classification with GOSS + GBDT-PL (exercises multi-tree RestoreBagOrder)
  {
    const auto d = MakeSyntheticDataset(660, 5, 3, 0, /*with_nans=*/false, /*has_cat_last=*/false, 1003);
    std::unordered_map<std::string, std::string> base = {
        {"objective", "multiclass"},
        {"num_class", "3"},
        {"data_sample_strategy", "goss"},
        {"top_rate", "0.3"},
        {"other_rate", "0.2"},
        {"linear_tree", "true"},
        {"linear_split_gain", "true"},
        {"linear_lambda", "0.2"},
        {"num_leaves", "7"},
        {"max_depth", "3"},
        {"min_data_in_leaf", "15"},
        {"learning_rate", "0.25"},
        {"seed", "44"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";

    const auto r_cpu = TrainAndPredict(d, p_cpu, 10, 3, false);
    const auto r_gpu1 = TrainAndPredict(d, p_gpu, 10, 3, false);
    const auto r_gpu2 = TrainAndPredict(d, p_gpu, 10, 3, false);
    EXPECT_EQ(r_gpu1.model_str, r_gpu2.model_str);
    EXPECT_EQ(r_gpu1.preds, r_gpu2.preds);
    EXPECT_GT(r_gpu1.metric_val, 0.80);
    EXPECT_NEAR(r_gpu1.metric_val, r_cpu.metric_val, 0.10);
  }
}

// ============================================================================
// 2. Era splitting + deterministic=true + use_quantized_grad=true on CUDA
// ============================================================================

TEST(CUDAGossPLEraOblique, EraSplittingDeterministicAndQuantizedParity) {
  const auto d_reg = MakeSyntheticDataset(800, 6, 1, 10, /*with_nans=*/true, /*has_cat_last=*/false, 2001);
  const auto d_bin = MakeSyntheticDataset(800, 6, 2, 10, /*with_nans=*/true, /*has_cat_last=*/false, 2002);

  // 2a. Non-quantized deterministic=true: bit-identical across 5 runs + tight CPU parity
  for (const std::string mode : {"mean", "boltzmann", "directional", "directional_gain"}) {
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"era_split_mode", mode},
        {"era_split_buckets", "10"},
        {"era_split_beta", "-2.0"},
        {"era_split_directional_power", "2.0"},
        {"era_split_min_eras", "2"},
        {"deterministic", "true"},
        {"quant_mode", "none"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "77"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";

    const auto r_cpu = TrainAndPredict(d_reg, p_cpu, 8, 1, true);
    const auto r_ref = TrainAndPredict(d_reg, p_gpu, 8, 1, true);
    EXPECT_LT(MaxAbsDiff(r_cpu.preds, r_ref.preds), 1e-4) << "mode=" << mode;
    for (int rep = 0; rep < 4; ++rep) {
      const auto r_rep = TrainAndPredict(d_reg, p_gpu, 8, 1, true);
      EXPECT_EQ(r_ref.model_str, r_rep.model_str) << "non-deterministic model on mode=" << mode;
      EXPECT_EQ(r_ref.preds, r_rep.preds) << "non-deterministic preds on mode=" << mode;
    }
  }

  // 2b. Quantized gradients (fixedpoint + stochastic + renew_leaf) AND deterministic+quantized together
  for (const std::string mode : {"boltzmann", "directional", "directional_gain"}) {
    for (const std::string qmode : {"fixedpoint", "stochastic"}) {
      for (const bool renew : {false, true}) {
        std::unordered_map<std::string, std::string> base = {
            {"objective", "regression"},
            {"era_split_mode", mode},
            {"era_split_buckets", "8"},
            {"era_split_beta", "-1.5"},
            {"era_split_min_eras", "2"},
            {"deterministic", "true"},
            {"quant_mode", qmode},
            {"num_grad_quant_bins", "16"},
            {"quant_train_renew_leaf", renew ? "true" : "false"},
            {"num_leaves", "15"},
            {"max_depth", "4"},
            {"min_data_in_leaf", "10"},
            {"learning_rate", "0.1"},
            {"seed", "88"},
            {"num_threads", "2"},
            {"verbosity", "-1"},
        };
        auto p_cpu = base;
        p_cpu["device_type"] = "cpu";
        auto p_gpu = base;
        p_gpu["device_type"] = "cuda";

        const auto r_cpu_1 = TrainAndPredict(d_reg, p_cpu, 1, 1, true);
        const auto r_gpu_1 = TrainAndPredict(d_reg, p_gpu, 1, 1, true);
        EXPECT_LT(MaxAbsDiff(r_cpu_1.preds, r_gpu_1.preds), 1e-5)
            << "Tree-0 CPU/CUDA quantized era parity failed for " << mode << " " << qmode << " renew=" << renew;

        const auto r_cpu = TrainAndPredict(d_reg, p_cpu, 6, 1, true);
        const auto r_gpu1 = TrainAndPredict(d_reg, p_gpu, 6, 1, true);
        const auto r_gpu2 = TrainAndPredict(d_reg, p_gpu, 6, 1, true);

        EXPECT_EQ(r_gpu1.model_str, r_gpu2.model_str) << mode << " " << qmode;
        EXPECT_EQ(r_gpu1.preds, r_gpu2.preds) << mode << " " << qmode;
        EXPECT_NEAR(r_gpu1.metric_val, r_cpu.metric_val, 0.03)
            << "Multi-round CPU/CUDA quantized era RMSE parity failed for " << mode << " " << qmode << " renew=" << renew;
      }
    }
  }

  // 2c. Binary classification + deterministic + explicit fixedpoint + monotone + renew_leaf + path_smooth
  {
    std::unordered_map<std::string, std::string> base = {
        {"objective", "binary"},
        {"era_split_mode", "directional"},
        {"era_split_buckets", "10"},
        {"deterministic", "true"},
        {"quant_mode", "fixedpoint"},
        {"num_grad_quant_bins", "16"},
        {"monotone_constraints", "1,0,0,0,0,0"},
        {"path_smooth", "5.0"},
        {"quant_train_renew_leaf", "true"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "99"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    {
      Config check_cfg;
      check_cfg.Set(p_gpu);
      ASSERT_TRUE(check_cfg.use_quantized_grad);
    }

    const auto r_cpu = TrainAndPredict(d_bin, p_cpu, 8, 2, true);
    const auto r_ref = TrainAndPredict(d_bin, p_gpu, 8, 2, true);
    EXPECT_GT(r_ref.metric_val, 0.70);
    EXPECT_NEAR(r_ref.metric_val, r_cpu.metric_val, 0.05);
    for (int rep = 0; rep < 4; ++rep) {
      const auto r_rep = TrainAndPredict(d_bin, p_gpu, 8, 2, true);
      EXPECT_EQ(r_ref.model_str, r_rep.model_str);
      EXPECT_EQ(r_ref.preds, r_rep.preds);
    }
  }

  // 2d. Strict monotonicity preserved under quantized era splitting + renew_leaf on BOTH CPU and CUDA
  {
    SynthData dm;
    dm.n_rows = 36;
    dm.n_feats = 2;
    const std::vector<std::pair<std::pair<double, double>, int>> pattern = {
        {{0.0, 0.0}, 0},
        {{0.0, 1.0}, 1}, {{0.0, 1.0}, 1}, {{0.0, 1.0}, 0}, {{0.0, 1.0}, 0}, {{0.0, 1.0}, 0}, {{0.0, 1.0}, 0},
        {{1.0, 0.0}, 0},
        {{1.0, 1.0}, 1}, {{1.0, 1.0}, 1}, {{1.0, 1.0}, 1}, {{1.0, 1.0}, 1}, {{1.0, 1.0}, 1},
        {{1.0, 1.0}, 1}, {{1.0, 1.0}, 1}, {{1.0, 1.0}, 0}, {{1.0, 1.0}, 0}, {{1.0, 1.0}, 0},
    };
    dm.X.reserve(72);
    dm.y.reserve(36);
    dm.eras.reserve(36);
    for (int era = 0; era < 2; ++era) {
      for (const auto& item : pattern) {
        dm.X.push_back(item.first.first);
        dm.X.push_back(item.first.second);
        dm.y.push_back(static_cast<label_t>(item.second));
        dm.eras.push_back(era);
      }
    }
    for (const std::string dev : {"cpu", "cuda"}) {
      std::unordered_map<std::string, std::string> p = {
          {"device_type", dev},
          {"objective", "binary"},
          {"era_split_mode", "mean"},
          {"monotone_constraints", "1,0"},
          {"quant_mode", "fixedpoint"},
          {"num_grad_quant_bins", "4"},
          {"quant_train_renew_leaf", "true"},
          {"deterministic", "true"},
          {"num_leaves", "3"},
          {"min_data_in_leaf", "1"},
          {"min_data_in_bin", "1"},
          {"learning_rate", "1.0"},
          {"num_threads", "1"},
          {"verbosity", "-1"},
      };
      const auto r = TrainAndPredict(dm, p, 1, 2, true);
      // Row 0 is (0, 0), row 7 is (1, 0): monotone constraint +1 on feature 0 requires pred(1, 0) >= pred(0, 0).
      EXPECT_GE(r.preds[7] + 1e-12, r.preds[0]) << "Monotonicity violated on " << dev;
    }
  }

  // 2e. cuda_plan="auto,nonquant_deterministic:on" (with deterministic=false) + bagging/honest/post_prune
  {
    std::unordered_map<std::string, std::string> p_plan = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"era_split_mode", "boltzmann"},
        {"era_split_buckets", "8"},
        {"deterministic", "false"},
        {"quant_mode", "none"},
        {"cuda_plan", "auto,nonquant_deterministic:on"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "101"},
        {"verbosity", "-1"},
    };
    const auto r1 = TrainAndPredict(d_reg, p_plan, 6, 1, true);
    const auto r2 = TrainAndPredict(d_reg, p_plan, 6, 1, true);
    EXPECT_EQ(r1.model_str, r2.model_str);
    EXPECT_EQ(r1.preds, r2.preds);

    std::unordered_map<std::string, std::string> p_combo = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"era_split_mode", "boltzmann"},
        {"era_split_buckets", "8"},
        {"quant_mode", "fixedpoint"},
        {"quant_train_renew_leaf", "true"},
        {"bagging_fraction", "0.8"},
        {"bagging_freq", "1"},
        {"honest", "true"},
        {"post_prune_gamma", "0.5"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "102"},
        {"verbosity", "-1"},
    };
    const auto rc1 = TrainAndPredict(d_reg, p_combo, 5, 1, true);
    const auto rc2 = TrainAndPredict(d_reg, p_combo, 5, 1, true);
    EXPECT_EQ(rc1.model_str, rc2.model_str);
    EXPECT_EQ(rc1.preds, rc2.preds);
  }
}

// ============================================================================
// 3. Sparse-oblique splits + deterministic=true on CUDA
// ============================================================================

TEST(CUDAGossPLEraOblique, SparseObliqueDeterministicAllModesAndParity) {
  const auto d_reg = MakeSyntheticDataset(720, 8, 1, 0, /*with_nans=*/true, /*has_cat_last=*/false, 3001);
  const auto d_bin = MakeSyntheticDataset(720, 8, 2, 0, /*with_nans=*/true, /*has_cat_last=*/false, 3002);
  const auto d_mc = MakeSyntheticDataset(720, 8, 3, 0, /*with_nans=*/false, /*has_cat_last=*/false, 3003);

  // 3a. Regression across histogram / adaptive / exact split modes and standard / MHLD weights
  struct Case {
    std::string split_mode;
    std::string weights;
    bool mhld;
  };
  const std::vector<Case> cases = {
      {"histogram", "continuous", false},
      {"adaptive", "binary", true},
      {"exact", "mhld", true},
  };
  for (const auto& c : cases) {
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"split_axis", "sparse_oblique"},
        {"sparse_oblique_split_mode", c.split_mode},
        {"sparse_oblique_weights", c.weights},
        {"sparse_oblique_mhld", c.mhld ? "true" : "false"},
        {"sparse_oblique_exact_threshold", "256"},
        {"sparse_oblique_max_num_projections", "32"},
        {"sparse_oblique_seed", "17"},
        {"deterministic", "true"},
        {"feature_fraction_bynode", "0.8"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "123"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    auto p_cpu = base;
    p_cpu["device_type"] = "cpu";
    auto p_gpu = base;
    p_gpu["device_type"] = "cuda";

    const auto r_cpu = TrainAndPredict(d_reg, p_cpu, 6, 1, false);
    const auto r_ref = TrainAndPredict(d_reg, p_gpu, 6, 1, false);
    EXPECT_LT(r_ref.metric_val, 1.35) << c.split_mode << "/" << c.weights;
    EXPECT_NEAR(r_ref.metric_val, r_cpu.metric_val, 0.10) << c.split_mode << "/" << c.weights;
    for (int rep = 0; rep < 4; ++rep) {
      const auto r_rep = TrainAndPredict(d_reg, p_gpu, 6, 1, false);
      EXPECT_EQ(r_ref.model_str, r_rep.model_str) << "non-deterministic " << c.split_mode << "/" << c.weights;
      EXPECT_EQ(r_ref.preds, r_rep.preds) << "non-deterministic " << c.split_mode << "/" << c.weights;
    }
  }

  // 3b. Binary + Multiclass with deterministic=true on CUDA (5 repeated runs bit-identical)
  for (int nc : {2, 3}) {
    const auto& d = (nc == 2) ? d_bin : d_mc;
    std::unordered_map<std::string, std::string> p_gpu = {
        {"device_type", "cuda"},
        {"objective", nc == 2 ? "binary" : "multiclass"},
        {"split_axis", "sparse_oblique"},
        {"sparse_oblique_split_mode", "histogram"},
        {"sparse_oblique_mhld", "true"},
        {"sparse_oblique_max_num_projections", "32"},
        {"deterministic", "true"},
        {"num_leaves", "11"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.15"},
        {"seed", "321"},
        {"num_threads", "2"},
        {"verbosity", "-1"},
    };
    if (nc == 3) {
      p_gpu["num_class"] = "3";
    }
    auto p_cpu = p_gpu;
    p_cpu["device_type"] = "cpu";

    const auto r_cpu = TrainAndPredict(d, p_cpu, 6, nc, false);
    const auto r_ref = TrainAndPredict(d, p_gpu, 6, nc, false);
    EXPECT_GT(r_ref.metric_val, 0.78);
    EXPECT_NEAR(r_ref.metric_val, r_cpu.metric_val, 0.08);
    for (int rep = 0; rep < 4; ++rep) {
      const auto r_rep = TrainAndPredict(d, p_gpu, 6, nc, false);
      EXPECT_EQ(r_ref.model_str, r_rep.model_str);
      EXPECT_EQ(r_ref.preds, r_rep.preds);
    }
  }

  // 3c. cuda_plan="auto,nonquant_deterministic:on" (with deterministic=false) is bit-reproducible
  {
    std::unordered_map<std::string, std::string> p_plan = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"split_axis", "sparse_oblique"},
        {"sparse_oblique_split_mode", "histogram"},
        {"sparse_oblique_max_num_projections", "24"},
        {"deterministic", "false"},
        {"cuda_plan", "auto,nonquant_deterministic:on"},
        {"num_leaves", "11"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"seed", "777"},
        {"verbosity", "-1"},
    };
    const auto r1 = TrainAndPredict(d_reg, p_plan, 5, 1, false);
    const auto r2 = TrainAndPredict(d_reg, p_plan, 5, 1, false);
    EXPECT_EQ(r1.model_str, r2.model_str);
    EXPECT_EQ(r1.preds, r2.preds);
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
