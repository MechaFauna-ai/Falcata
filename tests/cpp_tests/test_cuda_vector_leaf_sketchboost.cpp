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
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "Falcata/cuda/cuda_metadata.hpp"
#include "Falcata/cuda/cuda_utils.hu"
#include "Falcata/cuda/vector_cudahost.h"

namespace Falcata {
namespace {

std::unique_ptr<Metadata> MakeMultiLabelMetadata(int num_data, int num_class, bool with_weights,
                                                 std::vector<label_t>* out_labels,
                                                 std::vector<label_t>* out_weights) {
  std::mt19937 rng(202604);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  out_labels->resize(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
  for (int i = 0; i < num_data; ++i) {
    for (int t = 0; t < num_class; ++t) {
      // Mix hard {0, 1} labels and soft targets in [0, 1]
      const float r = u01(rng);
      (*out_labels)[static_cast<size_t>(i) * num_class + t] =
          (t % 3 == 0) ? r : (r > 0.55f ? 1.0f : 0.0f);
    }
  }
  std::unique_ptr<Metadata> meta(new Metadata());
  meta->Init(num_data, with_weights ? 1 : -1, -1);
  meta->SetLabel(out_labels->data(), num_data * num_class);
  if (with_weights) {
    out_weights->resize(static_cast<size_t>(num_data));
    for (int i = 0; i < num_data; ++i) {
      (*out_weights)[static_cast<size_t>(i)] = 0.25f + 2.0f * u01(rng);
    }
    meta->SetWeights(out_weights->data(), num_data);
  }
  meta->CreateCUDAMetadata(0);
  return meta;
}

TEST(CUDAMultiLabel, ObjectiveAndMetricCpuCudaParity) {
  for (const bool with_weights : {false, true}) {
    const int num_data = 257;
    const int num_class = 19;
    std::vector<label_t> labels;
    std::vector<label_t> weights;
    auto meta = MakeMultiLabelMetadata(num_data, num_class, with_weights, &labels, &weights);

    Config cpu_cfg;
    cpu_cfg.Set({{"objective", "multi_label"},
                 {"num_class", std::to_string(num_class)},
                 {"device_type", "cpu"}});
    Config cuda_cfg;
    cuda_cfg.Set({{"objective", "multi_label"},
                  {"num_class", std::to_string(num_class)},
                  {"device_type", "cuda"}});

    std::unique_ptr<ObjectiveFunction> cpu_obj(
        ObjectiveFunction::CreateObjectiveFunction(cpu_cfg.objective, cpu_cfg));
    std::unique_ptr<ObjectiveFunction> cuda_obj(
        ObjectiveFunction::CreateObjectiveFunction(cuda_cfg.objective, cuda_cfg));
    ASSERT_NE(cpu_obj, nullptr);
    ASSERT_NE(cuda_obj, nullptr);
    ASSERT_TRUE(cuda_obj->IsCUDAObjective());
    cpu_obj->Init(*meta, num_data);
    cuda_obj->Init(*meta, num_data);

    // Check BoostFromScore parity per output
    for (int t = 0; t < num_class; ++t) {
      EXPECT_NEAR(cpu_obj->BoostFromScore(t), cuda_obj->BoostFromScore(t), 1e-6);
    }

    // Check extreme + moderate logits in column-major [T, N] layout
    std::mt19937 rng(99 + (with_weights ? 1 : 0));
    std::normal_distribution<double> norm_dist(0.0, 4.0);
    const size_t total = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
    std::vector<double> scores(total);
    for (size_t i = 0; i < total; ++i) {
      scores[i] = norm_dist(rng);
    }
    scores[0] = 60.0;
    scores[1] = -60.0;
    scores[total - 1] = 0.0;

    std::vector<score_t> cpu_g(total, 0.0f);
    std::vector<score_t> cpu_h(total, 0.0f);
    cpu_obj->GetGradients(scores.data(), cpu_g.data(), cpu_h.data());

    CUDAVector<double> d_scores(total);
    CUDAVector<score_t> d_g(total);
    CUDAVector<score_t> d_h(total);
    CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), total, __FILE__, __LINE__);
    cuda_obj->GetGradients(d_scores.RawDataReadOnly(), d_g.RawData(), d_h.RawData());
    SynchronizeCUDADevice(__FILE__, __LINE__);

    std::vector<score_t> gpu_g(total, 0.0f);
    std::vector<score_t> gpu_h(total, 0.0f);
    CopyFromCUDADeviceToHost<score_t>(gpu_g.data(), d_g.RawDataReadOnly(), total, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(gpu_h.data(), d_h.RawDataReadOnly(), total, __FILE__, __LINE__);

    for (size_t i = 0; i < total; ++i) {
      EXPECT_TRUE(std::isfinite(gpu_g[i]));
      EXPECT_TRUE(std::isfinite(gpu_h[i]));
      EXPECT_NEAR(cpu_g[i], gpu_g[i], 1e-5f) << "grad mismatch at " << i;
      EXPECT_NEAR(cpu_h[i], gpu_h[i], 1e-5f) << "hess mismatch at " << i;
    }

    // Check ConvertOutputCUDA parity
    std::vector<double> cpu_prob(num_class);
    std::vector<double> row_raw(num_class);
    for (int t = 0; t < num_class; ++t) {
      row_raw[t] = scores[static_cast<size_t>(t) * num_data];
    }
    cpu_obj->ConvertOutput(row_raw.data(), cpu_prob.data());
    CUDAVector<double> d_in(num_class);
    CUDAVector<double> d_out(num_class);
    CopyFromHostToCUDADevice<double>(d_in.RawData(), row_raw.data(), num_class, __FILE__, __LINE__);
    cuda_obj->ConvertOutputCUDA(1, d_in.RawDataReadOnly(), d_out.RawData());
    SynchronizeCUDADevice(__FILE__, __LINE__);
    std::vector<double> gpu_prob(num_class);
    CopyFromCUDADeviceToHost<double>(gpu_prob.data(), d_out.RawDataReadOnly(), num_class, __FILE__, __LINE__);
    for (int t = 0; t < num_class; ++t) {
      EXPECT_NEAR(cpu_prob[t], gpu_prob[t], 1e-12);
    }

    // Check ToString() round-trip
    const std::string obj_str = cuda_obj->ToString();
    std::unique_ptr<ObjectiveFunction> reloaded(
        ObjectiveFunction::CreateObjectiveFunction(obj_str));
    ASSERT_NE(reloaded, nullptr);
    EXPECT_EQ(reloaded->NumModelPerIteration(), num_class);

    // Check MultiBinaryLoglossMetric CPU vs CUDA parity
    std::unique_ptr<Metric> cpu_metric(Metric::CreateMetric("multi_binary_logloss", cpu_cfg));
    std::unique_ptr<Metric> cuda_metric(Metric::CreateMetric("multi_binary_logloss", cuda_cfg));
    ASSERT_NE(cpu_metric, nullptr);
    ASSERT_NE(cuda_metric, nullptr);
    ASSERT_TRUE(cuda_metric->IsCUDAMetric());
    cpu_metric->Init(*meta, num_data);
    cuda_metric->Init(*meta, num_data);
    const auto cpu_eval = cpu_metric->Eval(scores.data(), cpu_obj.get());
    const auto gpu_eval = cuda_metric->Eval(d_scores.RawDataReadOnly(), cuda_obj.get());
    ASSERT_EQ(cpu_eval.size(), 1u);
    ASSERT_EQ(gpu_eval.size(), 1u);
    EXPECT_TRUE(std::isfinite(gpu_eval[0]));
    EXPECT_NEAR(cpu_eval[0], gpu_eval[0], 1e-6);
  }
}

std::unique_ptr<Dataset> MakeSyntheticDataset(int num_data, int num_features,
                                              int num_class, const std::string& kind,
                                              const Config& cfg) {
  std::mt19937 rng(777);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> features(static_cast<size_t>(num_data) * static_cast<size_t>(num_features));
  for (auto& v : features) {
    v = norm_dist(rng);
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

  if (kind == "multiclass") {
    std::vector<label_t> y(static_cast<size_t>(num_data));
    for (int i = 0; i < num_data; ++i) {
      const double s = features[static_cast<size_t>(i) * num_features] * 3.0 +
                       features[static_cast<size_t>(i) * num_features + 1];
      int c = static_cast<int>(std::floor((s + 6.0) * num_class / 12.0));
      c = std::max(0, std::min(num_class - 1, c));
      y[static_cast<size_t>(i)] = static_cast<label_t>(c);
    }
    ds->SetFloatField("label", y.data(), num_data);
  } else if (kind == "multi_label") {
    std::vector<label_t> y(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
    for (int i = 0; i < num_data; ++i) {
      const double x0 = features[static_cast<size_t>(i) * num_features];
      const double x1 = features[static_cast<size_t>(i) * num_features + 1];
      for (int t = 0; t < num_class; ++t) {
        const double z = std::sin(static_cast<double>(t + 1)) * x0 +
                         std::cos(static_cast<double>(t + 1)) * x1;
        y[static_cast<size_t>(i) * num_class + t] = z > 0.0 ? 1.0f : 0.0f;
      }
    }
    ds->SetFloatField("label", y.data(), num_data * num_class);
  } else if (kind == "multi_regression") {
    std::vector<label_t> y(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
    for (int i = 0; i < num_data; ++i) {
      const double x0 = features[static_cast<size_t>(i) * num_features];
      const double x1 = features[static_cast<size_t>(i) * num_features + 1];
      for (int t = 0; t < num_class; ++t) {
        y[static_cast<size_t>(i) * num_class + t] =
            static_cast<label_t>((t + 1) * 0.1 * x0 - 0.5 * x1);
      }
    }
    ds->SetFloatField("label", y.data(), num_data * num_class);
  } else {
    // multi_quantile uses 1D label
    std::vector<label_t> y(static_cast<size_t>(num_data));
    for (int i = 0; i < num_data; ++i) {
      y[static_cast<size_t>(i)] = static_cast<label_t>(
          features[static_cast<size_t>(i) * num_features] * 2.0 -
          features[static_cast<size_t>(i) * num_features + 1]);
    }
    ds->SetFloatField("label", y.data(), num_data);
  }
  const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  return ds;
}

void RunSketchBoostTraining(const std::string& objective,
                            int num_class,
                            const std::string& sketch_method,
                            int sketch_outputs,
                            const std::string& quant_mode,
                            bool with_bagging,
                            double min_gain_to_split,
                            int num_iters) {
  std::unordered_map<std::string, std::string> params = {
      {"objective", objective},
      {"device_type", "cuda"},
      {"tree_mode", "vector_leaf"},
      {"sketch_method", sketch_method},
      {"sketch_outputs", std::to_string(sketch_outputs)},
      {"quant_mode", quant_mode},
      {"num_leaves", "15"},
      {"max_depth", "4"},
      {"min_data_in_leaf", "10"},
      {"min_gain_to_split", std::to_string(min_gain_to_split)},
      {"learning_rate", "0.1"},
      {"seed", "42"},
      {"verbosity", "-1"},
  };
  if (objective == "multi_quantile") {
    params["quantile_alpha"] = "0.1,0.3,0.5,0.7,0.9";
  } else {
    params["num_class"] = std::to_string(num_class);
  }
  if (with_bagging) {
    params["bagging_fraction"] = "0.75";
    params["bagging_freq"] = "1";
  }
  Config cfg;
  cfg.Set(params);
  auto ds = MakeSyntheticDataset(256, 8, num_class, objective, cfg);
  std::unique_ptr<ObjectiveFunction> obj(
      ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
  ASSERT_NE(obj, nullptr);
  obj->Init(ds->metadata(), ds->num_data());

  std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting("gbdt", "", "cuda", 1));
  ASSERT_NE(boosting, nullptr);
  std::vector<const Metric*> metrics;
  boosting->Init(&cfg, ds.get(), obj.get(), metrics);
  for (int it = 0; it < num_iters; ++it) {
    const bool stopped = boosting->TrainOneIter(nullptr, nullptr);
    if (min_gain_to_split > 1e6) {
      // Stump iteration returns true (no further splits) after full refit.
      EXPECT_TRUE(stopped);
      break;
    }
    ASSERT_FALSE(stopped);
  }
  const int expected_dim = (objective == "multi_quantile") ? 5 : num_class;
  if (min_gain_to_split <= 1e6) {
    EXPECT_EQ(boosting->NumberOfTotalModel(), num_iters);
  } else {
    EXPECT_GE(boosting->NumberOfTotalModel(), 1);
  }
  std::vector<double> row(8, 0.25);
  std::vector<double> pred(static_cast<size_t>(expected_dim), 0.0);
  boosting->Predict(row.data(), pred.data(), nullptr);
  for (int t = 0; t < expected_dim; ++t) {
    EXPECT_TRUE(std::isfinite(pred[static_cast<size_t>(t)]))
        << "non-finite pred for " << objective << " " << sketch_method;
  }
}

TEST(CUDAVectorLeafSketchBoost, MultiLabelRandomProjFixedpoint) {
  RunSketchBoostTraining("multi_label", 20, "random_proj", 6, "fixedpoint", false, 0.0, 4);
}

TEST(CUDAVectorLeafSketchBoost, MulticlassTopKBaggingNoneQuant) {
  RunSketchBoostTraining("multiclass", 20, "top_k", 6, "none", true, 0.0, 4);
}

TEST(CUDAVectorLeafSketchBoost, MultiRegressionRandomSampleAndStump) {
  RunSketchBoostTraining("multi_regression", 24, "random_sample", 8, "fixedpoint", false, 0.0, 3);
  // Stump edge case (huge min_gain_to_split forces 1-leaf trees with full refit)
  RunSketchBoostTraining("multi_regression", 24, "random_proj", 6, "fixedpoint", false, 1e9, 2);
}

TEST(CUDAVectorLeafSketchBoost, MultiQuantileVectorLeafFixedpoint) {
  RunSketchBoostTraining("multi_quantile", 5, "none", 0, "fixedpoint", false, 0.0, 3);
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
