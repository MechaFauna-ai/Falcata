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
#include <Falcata/era_split_math.h>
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

std::unique_ptr<Dataset> MakeEraDataset(int num_eras, int rows_per_era, int num_features,
                                        const Config& cfg, bool with_nans) {
  const int num_data = num_eras * rows_per_era;
  std::mt19937 rng(202605);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> features(static_cast<size_t>(num_data) * static_cast<size_t>(num_features));
  for (int i = 0; i < num_data; ++i) {
    for (int f = 0; f < num_features; ++f) {
      double v = norm_dist(rng);
      if (with_nans && ((i * 7 + f * 3) % 19 == 0)) {
        v = std::numeric_limits<double>::quiet_NaN();
      }
      features[static_cast<size_t>(i) * num_features + f] = v;
    }
  }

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
      sample_values[f][i] = features[static_cast<size_t>(i) * num_features + f];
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
      row_buf[static_cast<size_t>(f)] = features[static_cast<size_t>(i) * num_features + f];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();

  std::vector<label_t> y(static_cast<size_t>(num_data));
  std::vector<int> eras(static_cast<size_t>(num_data));
  for (int e = 0; e < num_eras; ++e) {
    for (int r = 0; r < rows_per_era; ++r) {
      const int i = e * rows_per_era + r;
      eras[static_cast<size_t>(i)] = 100 + e;
      const double x0 = std::isnan(features[static_cast<size_t>(i) * num_features])
                            ? 0.0
                            : features[static_cast<size_t>(i) * num_features];
      const double x1 = std::isnan(features[static_cast<size_t>(i) * num_features + 1])
                            ? 0.0
                            : features[static_cast<size_t>(i) * num_features + 1];
      const double sign1 = (e % 2 == 0) ? 1.5 : -1.5;
      y[static_cast<size_t>(i)] = static_cast<label_t>(0.9 * x0 + sign1 * x1 + 0.2 * norm_dist(rng));
    }
  }
  ds->SetFloatField("label", y.data(), num_data);
  ds->SetIntField("era", eras.data(), num_data);
  const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  return ds;
}

TEST(CUDAEraSplitting, BucketMappingInvariants) {
  EXPECT_EQ(ResolveEraNumBuckets(10, 16), 10);
  EXPECT_EQ(ResolveEraNumBuckets(1000, 16), 16);
  EXPECT_EQ(ResolveEraNumBuckets(500, 0), 256);
  EXPECT_EQ(EraToBucket(0, 100, 16), 0);
  EXPECT_EQ(EraToBucket(99, 100, 16), 15);
  int prev = 0;
  for (int e = 0; e < 100; ++e) {
    const int b = EraToBucket(e, 100, 16);
    EXPECT_GE(b, prev);
    EXPECT_LT(b, 16);
    prev = b;
  }
}

TEST(CUDAEraSplitting, AllModesCpuCudaParityAndSanitizer) {
  for (const std::string mode : {"mean", "boltzmann", "directional", "directional_gain"}) {
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"era_split_mode", mode},
        {"era_split_buckets", "8"},
        {"era_split_beta", "-2.0"},
        {"era_split_directional_power", "2.0"},
        {"era_split_min_eras", "2"},
        {"num_leaves", "15"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "10"},
        {"lambda_l2", "1.0"},
        {"learning_rate", "0.1"},
        {"seed", "42"},
        {"verbosity", "-1"},
    };
    Config cpu_cfg;
    base["device_type"] = "cpu";
    cpu_cfg.Set(base);

    Config gpu_cfg;
    base["device_type"] = "cuda";
    gpu_cfg.Set(base);

    auto ds_cpu = MakeEraDataset(12, 32, 6, cpu_cfg, true);
    auto ds_gpu = MakeEraDataset(12, 32, 6, gpu_cfg, true);

    std::unique_ptr<ObjectiveFunction> obj_cpu(
        ObjectiveFunction::CreateObjectiveFunction(cpu_cfg.objective, cpu_cfg));
    std::unique_ptr<ObjectiveFunction> obj_gpu(
        ObjectiveFunction::CreateObjectiveFunction(gpu_cfg.objective, gpu_cfg));
    obj_cpu->Init(ds_cpu->metadata(), ds_cpu->num_data());
    obj_gpu->Init(ds_gpu->metadata(), ds_gpu->num_data());

    std::unique_ptr<Boosting> b_cpu(Boosting::CreateBoosting("gbdt", "", "cpu", 1));
    std::unique_ptr<Boosting> b_gpu(Boosting::CreateBoosting("gbdt", "", "cuda", 1));
    std::vector<const Metric*> metrics;
    b_cpu->Init(&cpu_cfg, ds_cpu.get(), obj_cpu.get(), metrics);
    b_gpu->Init(&gpu_cfg, ds_gpu.get(), obj_gpu.get(), metrics);

    for (int it = 0; it < 5; ++it) {
      ASSERT_FALSE(b_cpu->TrainOneIter(nullptr, nullptr));
      ASSERT_FALSE(b_gpu->TrainOneIter(nullptr, nullptr));
    }
    std::vector<double> probe = {0.5, -0.3, 0.1, 0.0, 1.2, -0.7};
    double p_cpu = 0.0;
    double p_gpu = 0.0;
    b_cpu->Predict(probe.data(), &p_cpu, nullptr);
    b_gpu->Predict(probe.data(), &p_gpu, nullptr);
    EXPECT_TRUE(std::isfinite(p_gpu)) << "mode=" << mode;
    EXPECT_NEAR(p_gpu, p_cpu, 1e-5) << "CPU/CUDA parity mismatch for mode=" << mode;
  }
}

TEST(CUDAEraSplitting, BaggingByNodeAndMonotone) {
  std::unordered_map<std::string, std::string> params = {
      {"objective", "regression"},
      {"device_type", "cuda"},
      {"era_split_mode", "directional_gain"},
      {"era_split_buckets", "16"},
      {"num_leaves", "15"},
      {"max_depth", "4"},
      {"bagging_fraction", "0.75"},
      {"bagging_freq", "1"},
      {"feature_fraction", "0.8"},
      {"feature_fraction_bynode", "0.8"},
      {"monotone_constraints", "1,0,0,0,0,0"},
      {"learning_rate", "0.1"},
      {"seed", "17"},
      {"verbosity", "-1"},
  };
  Config cfg;
  cfg.Set(params);
  auto ds = MakeEraDataset(20, 24, 6, cfg, false);
  std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
  obj->Init(ds->metadata(), ds->num_data());
  std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting("gbdt", "", "cuda", 1));
  std::vector<const Metric*> metrics;
  boosting->Init(&cfg, ds.get(), obj.get(), metrics);
  for (int it = 0; it < 4; ++it) {
    ASSERT_FALSE(boosting->TrainOneIter(nullptr, nullptr));
  }
  std::vector<double> lo = {-2.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<double> hi = {2.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double p_lo = 0.0;
  double p_hi = 0.0;
  boosting->Predict(lo.data(), &p_lo, nullptr);
  boosting->Predict(hi.data(), &p_hi, nullptr);
  EXPECT_GE(p_hi, p_lo - 1e-12);
}

TEST(CUDAEraSplitting, MultiWarpBucketCountsAndSanitizer) {
  for (const int buckets : {31, 32, 33, 64, 65, 128, 256}) {
    for (const std::string mode : {"boltzmann", "directional_gain"}) {
      std::unordered_map<std::string, std::string> params = {
          {"objective", "regression"},
          {"device_type", "cuda"},
          {"era_split_mode", mode},
          {"era_split_buckets", std::to_string(buckets)},
          {"era_split_beta", "-2.0"},
          {"num_leaves", "7"},
          {"max_depth", "3"},
          {"min_data_in_leaf", "10"},
          {"learning_rate", "0.1"},
          {"seed", "19"},
          {"verbosity", "-1"},
      };
      Config cfg;
      cfg.Set(params);
      auto ds = MakeEraDataset(buckets, 8, 4, cfg, true);
      std::unique_ptr<ObjectiveFunction> obj(
          ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
      obj->Init(ds->metadata(), ds->num_data());
      std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting("gbdt", "", "cuda", 1));
      std::vector<const Metric*> metrics;
      boosting->Init(&cfg, ds.get(), obj.get(), metrics);
      for (int it = 0; it < 2; ++it) {
        ASSERT_FALSE(boosting->TrainOneIter(nullptr, nullptr));
      }
      std::vector<double> probe = {0.3, -0.4, 0.2, 0.1};
      double pred = 0.0;
      boosting->Predict(probe.data(), &pred, nullptr);
      EXPECT_TRUE(std::isfinite(pred)) << "buckets=" << buckets << " mode=" << mode;
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
