/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/file_io.h>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using Falcata::Config;
using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::Metadata;
using Falcata::Metric;
using Falcata::ObjectiveFunction;

void ConfigureMetadataForObjective(const std::string& objective,
                                   data_size_t num_data,
                                   data_size_t nan_row,
                                   bool use_cuda,
                                   Metadata* meta) {
  meta->Init(num_data, -1, -1);
  std::vector<label_t> labels(static_cast<size_t>(num_data), 1.0f);
  if (objective == "binary" || objective == "fairgbm") {
    for (data_size_t i = 0; i < num_data; ++i) {
      labels[static_cast<size_t>(i)] = static_cast<label_t>(i % 2);
    }
  } else if (objective == "cross_entropy" || objective == "cross_entropy_lambda") {
    for (data_size_t i = 0; i < num_data; ++i) {
      labels[static_cast<size_t>(i)] = (i % 2 == 0) ? 0.2f : 0.8f;
    }
  } else if (objective == "multiclass" || objective == "multiclassova") {
    for (data_size_t i = 0; i < num_data; ++i) {
      labels[static_cast<size_t>(i)] = static_cast<label_t>(i % 3);
    }
  } else if (objective == "lambdarank" || objective == "rank_xendcg" ||
             objective == "query_softmax" || objective == "yetirank") {
    for (data_size_t i = 0; i < num_data; ++i) {
      labels[static_cast<size_t>(i)] = static_cast<label_t>(i % 4);
    }
    const std::vector<data_size_t> groups = {num_data / 2, num_data - num_data / 2};
    meta->SetQuery(groups.data(), static_cast<data_size_t>(groups.size()));
  } else if (objective == "survival_aft") {
    std::vector<label_t> upper(static_cast<size_t>(num_data), 5.0f);
    meta->SetLabelUpperBound(upper.data(), num_data);
  }
  if (objective == "fairgbm") {
    std::vector<data_size_t> cgroups(static_cast<size_t>(num_data), 0);
    for (data_size_t i = 0; i < num_data; ++i) {
      cgroups[static_cast<size_t>(i)] = i % 2;
    }
    meta->SetConstraintGroup(cgroups.data(), num_data);
  }
  if (objective == "era_corr" || objective == "era_sharpe") {
    std::vector<data_size_t> eras(static_cast<size_t>(num_data), 0);
    for (data_size_t i = 0; i < num_data; ++i) {
      eras[static_cast<size_t>(i)] = i % 2;
    }
    meta->SetEra(eras.data(), num_data);
  }
  if (nan_row >= 0 && nan_row < num_data) {
    labels[static_cast<size_t>(nan_row)] = std::numeric_limits<label_t>::quiet_NaN();
  }
  meta->SetLabel(labels.data(), num_data);
  #ifdef USE_CUDA
  if (use_cuda) {
    meta->CreateCUDAMetadata(0);
  }
  #else
  (void)use_cuda;
  #endif  // USE_CUDA
}

Config MakeObjectiveConfig(const std::string& objective, const std::string& device_type) {
  Config config;
  config.objective = objective;
  config.device_type = device_type;
  if (objective == "multiclass" || objective == "multiclassova") {
    config.num_class = 3;
  }
  return config;
}

std::vector<std::string> SingleTargetObjectives() {
  return {
      "regression",
      "regression_l1",
      "huber",
      "fair",
      "poisson",
      "quantile",
      "mape",
      "tweedie",
      "gamma",
      "negative_binomial",
      "binary",
      "fairgbm",
      "cross_entropy",
      "cross_entropy_lambda",
      "multiclass",
      "multiclassova",
      "lambdarank",
      "rank_xendcg",
      "query_softmax",
      "yetirank",
      "survival_aft",
      "survival_cox",
      "rmse_with_uncertainty",
      "distributional",
      "era_corr",
      "era_sharpe",
  };
}

}  // namespace

TEST(NaNLabelValidation, SingleTargetObjectivesRejectNaNOnCPU) {
  const data_size_t kNumData = 20;
  const data_size_t kNaNRow = 7;
  for (const std::string& obj_name : SingleTargetObjectives()) {
    Metadata meta;
    ConfigureMetadataForObjective(obj_name, kNumData, kNaNRow, /*use_cuda=*/false, &meta);
    ASSERT_TRUE(meta.has_nan_label()) << obj_name;
    ASSERT_EQ(meta.first_nan_label_row(), kNaNRow) << obj_name;

    Config config = MakeObjectiveConfig(obj_name, "cpu");
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(obj_name, config));
    ASSERT_NE(obj, nullptr) << obj_name;
    try {
      obj->Init(meta, kNumData);
      FAIL() << "Expected Fatal for NaN label in CPU objective '" << obj_name << "'";
    } catch (const std::runtime_error& err) {
      const std::string msg(err.what());
      EXPECT_NE(msg.find("NaN"), std::string::npos) << obj_name << ": " << msg;
      EXPECT_NE(msg.find("row 7"), std::string::npos) << obj_name << ": " << msg;
    }
  }
}

#ifdef USE_CUDA
TEST(NaNLabelValidation, SingleTargetObjectivesRejectNaNOnCUDA) {
  const data_size_t kNumData = 20;
  const data_size_t kNaNRow = 11;
  for (const std::string& obj_name : SingleTargetObjectives()) {
    Metadata meta;
    ConfigureMetadataForObjective(obj_name, kNumData, kNaNRow, /*use_cuda=*/true, &meta);
    Config config = MakeObjectiveConfig(obj_name, "cuda");
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(obj_name, config));
    ASSERT_NE(obj, nullptr) << obj_name;
    try {
      obj->Init(meta, kNumData);
      FAIL() << "Expected Fatal for NaN label in CUDA objective '" << obj_name << "'";
    } catch (const std::runtime_error& err) {
      const std::string msg(err.what());
      EXPECT_NE(msg.find("NaN"), std::string::npos) << obj_name << ": " << msg;
      EXPECT_NE(msg.find("row 11"), std::string::npos) << obj_name << ": " << msg;
    }
  }
}
#endif  // USE_CUDA

TEST(NaNLabelValidation, SingleTargetMetricsRejectNaN) {
  const data_size_t kNumData = 20;
  const data_size_t kNaNRow = 5;
  const std::vector<std::pair<std::string, std::string>> metric_cases = {
      {"rmse", "regression"},
      {"l1", "regression"},
      {"r2", "regression"},
      {"gamma", "gamma"},
      {"binary_logloss", "binary"},
      {"auc", "binary"},
      {"average_precision", "binary"},
      {"cross_entropy", "cross_entropy"},
      {"cross_entropy_lambda", "cross_entropy_lambda"},
      {"kullback_leibler", "cross_entropy"},
      {"multi_logloss", "multiclass"},
      {"auc_mu", "multiclass"},
      {"ndcg", "lambdarank"},
      {"map", "lambdarank"},
      {"aft_nll", "survival_aft"},
      {"cox_nll", "survival_cox"},
      {"c_index", "survival_aft"},
      {"rmse_with_uncertainty", "rmse_with_uncertainty"},
      {"fpr_diff", "fairgbm"},
      {"dist_nll", "distributional"},
      {"era_corr", "era_corr"},
  };
  for (const auto& kv : metric_cases) {
    Metadata meta;
    ConfigureMetadataForObjective(kv.second, kNumData, kNaNRow, /*use_cuda=*/false, &meta);
    Config config = MakeObjectiveConfig(kv.second, "cpu");
    std::unique_ptr<Metric> metric(Metric::CreateMetric(kv.first, config));
    ASSERT_NE(metric, nullptr) << kv.first;
    try {
      metric->Init(meta, kNumData);
      FAIL() << "Expected Fatal for NaN label in metric '" << kv.first << "'";
    } catch (const std::runtime_error& err) {
      const std::string msg(err.what());
      EXPECT_NE(msg.find("NaN"), std::string::npos) << kv.first << ": " << msg;
      if (kv.first != "dist_nll" && kv.first != "era_corr") {
        EXPECT_NE(msg.find("row 5"), std::string::npos) << kv.first << ": " << msg;
      }
    }
  }
  #ifdef USE_CUDA
  for (const auto& kv : metric_cases) {
    Metadata meta;
    ConfigureMetadataForObjective(kv.second, kNumData, kNaNRow, /*use_cuda=*/true, &meta);
    Config config = MakeObjectiveConfig(kv.second, "cuda");
    std::unique_ptr<Metric> metric(Metric::CreateMetric(kv.first, config));
    ASSERT_NE(metric, nullptr) << kv.first;
    try {
      metric->Init(meta, kNumData);
      FAIL() << "Expected Fatal for NaN label in CUDA metric '" << kv.first << "'";
    } catch (const std::runtime_error& err) {
      const std::string msg(err.what());
      EXPECT_NE(msg.find("NaN"), std::string::npos) << kv.first << ": " << msg;
      if (kv.first != "dist_nll" && kv.first != "era_corr") {
        EXPECT_NE(msg.find("row 5"), std::string::npos) << kv.first << ": " << msg;
      }
    }
  }
  #endif  // USE_CUDA
}

TEST(NaNLabelValidation, MetadataTracksSubsetsPartitionStashAndBinaryRoundtrip) {
  const data_size_t kNumData = 20;
  Metadata full;
  full.Init(kNumData, -1, -1);
  std::vector<label_t> y(static_cast<size_t>(kNumData), 2.0f);
  y[4] = std::numeric_limits<label_t>::quiet_NaN();
  y[15] = std::numeric_limits<label_t>::quiet_NaN();
  full.SetLabel(y.data(), kNumData);
  EXPECT_TRUE(full.has_nan_label());
  EXPECT_EQ(full.first_nan_label_row(), 4);

  // Clean subset excludes NaN rows: must clear has_nan_label.
  const std::vector<data_size_t> clean_idx = {0, 1, 2, 3, 5, 6, 7};
  Metadata clean_sub;
  clean_sub.Init(full, clean_idx.data(), static_cast<data_size_t>(clean_idx.size()));
  EXPECT_FALSE(clean_sub.has_nan_label());
  EXPECT_EQ(clean_sub.first_nan_label_row(), -1);

  // Dirty subset remaps row 15 to subset index 2.
  const std::vector<data_size_t> dirty_idx = {10, 12, 15, 18};
  Metadata dirty_sub;
  dirty_sub.Init(full, dirty_idx.data(), static_cast<data_size_t>(dirty_idx.size()));
  EXPECT_TRUE(dirty_sub.has_nan_label());
  EXPECT_EQ(dirty_sub.first_nan_label_row(), 2);

  // PartitionLabel remaps row 15 to index 1.
  Metadata part;
  part.Init(kNumData, -1, -1);
  part.SetLabel(y.data(), kNumData);
  part.PartitionLabel({10, 15, 18});
  EXPECT_TRUE(part.has_nan_label());
  EXPECT_EQ(part.first_nan_label_row(), 1);

  // StashLabel / RestoreLabel preserves NaN metadata.
  Metadata::StashedLabel stash;
  full.StashLabel(&stash);
  EXPECT_FALSE(full.has_nan_label());
  EXPECT_EQ(full.first_nan_label_row(), -1);
  full.RestoreLabel(&stash);
  EXPECT_TRUE(full.has_nan_label());
  EXPECT_EQ(full.first_nan_label_row(), 4);

  // Replacing with clean labels clears NaN state.
  std::vector<label_t> clean_y(static_cast<size_t>(kNumData), 3.0f);
  full.SetLabel(clean_y.data(), kNumData);
  EXPECT_FALSE(full.has_nan_label());
  EXPECT_EQ(full.first_nan_label_row(), -1);

  // SetLabelAt tracks exact first row AND clears stale NaN markers when overwritten with finite values.
  Metadata via_at;
  via_at.Init(10, -1, -1);
  for (data_size_t i = 9; i >= 0; --i) {
    const label_t v = (i == 6 || i == 2) ? std::numeric_limits<label_t>::quiet_NaN() : 1.0f;
    via_at.SetLabelAt(i, v);
  }
  EXPECT_TRUE(via_at.has_nan_label());
  EXPECT_EQ(via_at.first_nan_label_row(), 2);
  via_at.SetLabelAt(2, 1.5f);
  EXPECT_TRUE(via_at.has_nan_label());
  EXPECT_EQ(via_at.first_nan_label_row(), 6);
  via_at.SetLabelAt(6, 2.5f);
  EXPECT_FALSE(via_at.has_nan_label());
  EXPECT_EQ(via_at.first_nan_label_row(), -1);

  // InsertAt tracks exact first row AND clears overwritten ranges.
  Metadata via_insert;
  via_insert.Init(10, -1, -1);
  std::vector<label_t> chunk0(5, 1.0f);
  std::vector<label_t> chunk1(5, 1.0f);
  chunk1[3] = std::numeric_limits<label_t>::quiet_NaN();
  via_insert.InsertAt(0, 5, chunk0.data(), nullptr, nullptr, nullptr);
  via_insert.InsertAt(5, 5, chunk1.data(), nullptr, nullptr, nullptr);
  EXPECT_TRUE(via_insert.has_nan_label());
  EXPECT_EQ(via_insert.first_nan_label_row(), 8);

  // Binary serialization roundtrip preserves full NaN mask so clean subsets still work after reload.
  struct MemWriter : Falcata::BinaryWriter {
    std::vector<char> data;
    size_t Write(const void* ptr, size_t bytes) override {
      const char* c = reinterpret_cast<const char*>(ptr);
      data.insert(data.end(), c, c + bytes);
      return bytes;
    }
  } writer;
  via_insert.SaveBinaryToFile(&writer);
  ASSERT_EQ(writer.data.size(), via_insert.SizesInByte());
  Metadata reloaded;
  reloaded.LoadFromMemory(writer.data.data(), writer.data.size());
  EXPECT_TRUE(reloaded.has_nan_label());
  EXPECT_EQ(reloaded.first_nan_label_row(), 8);

  const std::vector<data_size_t> reloaded_clean_idx = {0, 1, 2, 3, 4, 5, 6, 7, 9};
  Metadata reloaded_clean_sub;
  reloaded_clean_sub.Init(reloaded, reloaded_clean_idx.data(),
                          static_cast<data_size_t>(reloaded_clean_idx.size()));
  EXPECT_FALSE(reloaded_clean_sub.has_nan_label());
  EXPECT_EQ(reloaded_clean_sub.first_nan_label_row(), -1);

  const std::vector<data_size_t> reloaded_dirty_idx = {6, 7, 8, 9};
  Metadata reloaded_dirty_sub;
  reloaded_dirty_sub.Init(reloaded, reloaded_dirty_idx.data(),
                          static_cast<data_size_t>(reloaded_dirty_idx.size()));
  EXPECT_TRUE(reloaded_dirty_sub.has_nan_label());
  EXPECT_EQ(reloaded_dirty_sub.first_nan_label_row(), 2);

  // Overwriting the NaN chunk via InsertAt clears has_nan_label.
  std::vector<label_t> clean_chunk1(5, 2.0f);
  via_insert.InsertAt(5, 5, clean_chunk1.data(), nullptr, nullptr, nullptr);
  EXPECT_FALSE(via_insert.has_nan_label());
  EXPECT_EQ(via_insert.first_nan_label_row(), -1);
}

TEST(NaNLabelValidation, SetFeatureNamesIsExceptionSafe) {
  std::vector<double> data = {0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0};
  DatasetHandle handle = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, 4, 2, 1,
                                     "device_type=cpu min_data_in_bin=1 verbose=-1", nullptr, &handle),
            0);
  ASSERT_NE(handle, nullptr);
  const char* good_names[2] = {"f0", "f1"};
  ASSERT_EQ(FLC_DatasetSetFeatureNames(handle, good_names, 2), 0);

  const char* dup_names[2] = {"dup", "dup"};
  EXPECT_EQ(FLC_DatasetSetFeatureNames(handle, dup_names, 2), -1);
  const char* empty_names[2] = {"ok", ""};
  EXPECT_EQ(FLC_DatasetSetFeatureNames(handle, empty_names, 2), -1);

  int out_len = 0;
  size_t out_buf_len = 0;
  char buf0[32] = {};
  char buf1[32] = {};
  char* out_names[2] = {buf0, buf1};
  ASSERT_EQ(FLC_DatasetGetFeatureNames(handle, 2, &out_len, sizeof(buf0), &out_buf_len, out_names), 0);
  EXPECT_EQ(out_len, 2);
  EXPECT_STREQ(buf0, "f0");
  EXPECT_STREQ(buf1, "f1");
  ASSERT_EQ(FLC_DatasetFree(handle), 0);
}

TEST(NaNLabelValidation, MultiTargetObjectivesStillAcceptNaNLabels) {
  const data_size_t kNumData = 16;
  const int kNumTargets = 3;
  // multi_regression and multi_label (2D column-major [target * num_data + i])
  Metadata meta_2d;
  meta_2d.Init(kNumData, -1, -1);
  std::vector<label_t> y2d(static_cast<size_t>(kNumData * kNumTargets), 0.5f);
  y2d[3] = std::numeric_limits<label_t>::quiet_NaN();
  meta_2d.SetLabel(y2d.data(), kNumData * kNumTargets);
  EXPECT_TRUE(meta_2d.has_nan_label());

  for (const char* obj_name : {"multi_regression", "multi_label"}) {
    Config cfg;
    cfg.objective = obj_name;
    cfg.device_type = "cpu";
    cfg.num_class = kNumTargets;
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(obj_name, cfg));
    ASSERT_NE(obj, nullptr);
    EXPECT_NO_THROW(obj->Init(meta_2d, kNumData)) << obj_name;
  }

  // multi_quantile (1D label)
  Metadata meta_1d;
  meta_1d.Init(kNumData, -1, -1);
  std::vector<label_t> y1d(static_cast<size_t>(kNumData), 1.0f);
  y1d[4] = std::numeric_limits<label_t>::quiet_NaN();
  meta_1d.SetLabel(y1d.data(), kNumData);
  Config mq_cfg;
  mq_cfg.objective = "multi_quantile";
  mq_cfg.device_type = "cpu";
  mq_cfg.quantile_alpha = {0.2, 0.5, 0.8};
  std::unique_ptr<ObjectiveFunction> mq_obj(ObjectiveFunction::CreateObjectiveFunction("multi_quantile", mq_cfg));
  ASSERT_NE(mq_obj, nullptr);
  EXPECT_NO_THROW(mq_obj->Init(meta_1d, kNumData));
}
