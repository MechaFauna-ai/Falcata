/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/ranger_forest.h>
#include <gtest/gtest.h>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Falcata::DeserializeRangerForest;
using Falcata::FitRangerForestCPU;
#ifdef USE_CUDA
using Falcata::FitRangerForestCUDA;
#endif
using Falcata::kRangerFactorIgnore;
using Falcata::kRangerFactorOrder;
using Falcata::kRangerSENone;
using Falcata::kRangerSplitGini;
using Falcata::kRangerSplitVariance;
using Falcata::kRangerTaskClassification;
using Falcata::kRangerTaskProbability;
using Falcata::kRangerTaskRegression;
using Falcata::RangerFitInput;
using Falcata::RangerForestModel;
using Falcata::RangerParams;
using Falcata::RangerTree;
using Falcata::SerializeRangerForest;

void ExpectDeserializeError(const std::string& bytes, const char* expected_substr) {
  std::unique_ptr<RangerForestModel> out;
  try {
    DeserializeRangerForest(bytes.data(), bytes.size(), &out);
    FAIL() << "Expected DeserializeRangerForest to fail with: " << expected_substr;
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(expected_substr), std::string::npos)
        << "Actual error: " << e.what();
  }
}

// Verify that when a tree is grown on all rows (replace=0, sample_fraction=1.0),
// PredictTerminalNodes routes every training row to a leaf whose count and mean/probabilities
// exactly match what was recorded during training (0 misrouted rows).
void VerifyTrainingLeafRoutingExact(const RangerForestModel& model,
                                    const std::vector<float>& X,
                                    const std::vector<float>& y,
                                    int32_t n_rows) {
  const int32_t T = static_cast<int32_t>(model.trees.size());
  std::vector<int32_t> leaves(static_cast<size_t>(n_rows) * static_cast<size_t>(T), -1);
  model.PredictTerminalNodes(X.data(), n_rows, 4, leaves.data());

  const bool is_reg = (model.params.task_type == kRangerTaskRegression);
  const int32_t C = model.num_classes;

  for (int32_t t = 0; t < T; ++t) {
    const RangerTree& tree = model.trees[static_cast<size_t>(t)];
    const int32_t nn = static_cast<int32_t>(tree.left_child.size());
    std::vector<int32_t> routed(static_cast<size_t>(nn), 0);
    std::vector<double> sum_y(static_cast<size_t>(nn), 0.0);
    std::vector<std::vector<int32_t>> cls_cnt(static_cast<size_t>(nn),
                                              std::vector<int32_t>(static_cast<size_t>(C), 0));

    for (int32_t r = 0; r < n_rows; ++r) {
      const int32_t leaf = leaves[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t)];
      ASSERT_GE(leaf, 0);
      ASSERT_LT(leaf, nn);
      EXPECT_LT(tree.left_child[static_cast<size_t>(leaf)], 0);
      routed[static_cast<size_t>(leaf)] += 1;
      if (is_reg) {
        sum_y[static_cast<size_t>(leaf)] += static_cast<double>(y[static_cast<size_t>(r)]);
      } else {
        const int32_t c = static_cast<int32_t>(y[static_cast<size_t>(r)]);
        ASSERT_GE(c, 0);
        ASSERT_LT(c, C);
        cls_cnt[static_cast<size_t>(leaf)][static_cast<size_t>(c)] += 1;
      }
    }

    int32_t misrouted_2x = 0;
    for (int32_t nid = 0; nid < nn; ++nid) {
      if (tree.left_child[static_cast<size_t>(nid)] >= 0) continue;
      misrouted_2x += std::abs(routed[static_cast<size_t>(nid)] - tree.leaf_count[static_cast<size_t>(nid)]);
      EXPECT_EQ(routed[static_cast<size_t>(nid)], tree.leaf_count[static_cast<size_t>(nid)])
          << "tree=" << t << " leaf=" << nid;
      if (routed[static_cast<size_t>(nid)] > 0) {
        if (is_reg) {
          const double expected_mean =
              sum_y[static_cast<size_t>(nid)] / static_cast<double>(routed[static_cast<size_t>(nid)]);
          EXPECT_NEAR(tree.node_values[static_cast<size_t>(nid)], expected_mean, 1e-6);
        } else {
          for (int32_t c = 0; c < C; ++c) {
            const double expected_p =
                static_cast<double>(cls_cnt[static_cast<size_t>(nid)][static_cast<size_t>(c)]) /
                static_cast<double>(routed[static_cast<size_t>(nid)]);
            EXPECT_NEAR(tree.node_values[static_cast<size_t>(nid) * static_cast<size_t>(C) + static_cast<size_t>(c)],
                        expected_p, 1e-6);
          }
        }
      }
    }
    EXPECT_EQ(misrouted_2x, 0) << "tree=" << t;
  }
}

void BuildHighCardData(int32_t n_rows,
                       int32_t n_cats,
                       int32_t stride,
                       int32_t offset,
                       uint64_t seed,
                       std::vector<float>* X,
                       std::vector<float>* y_reg,
                       std::vector<float>* y_cls) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int32_t> cat_dist(0, n_cats - 1);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  X->resize(static_cast<size_t>(n_rows) * 2);
  y_reg->resize(static_cast<size_t>(n_rows));
  y_cls->resize(static_cast<size_t>(n_rows));
  for (int32_t r = 0; r < n_rows; ++r) {
    const int32_t code = cat_dist(rng);
    const float cat_val = static_cast<float>(code * stride + offset);
    const float num_val = norm(rng);
    (*X)[static_cast<size_t>(r) * 2 + 0] = cat_val;
    (*X)[static_cast<size_t>(r) * 2 + 1] = num_val;
    (*y_reg)[static_cast<size_t>(r)] = static_cast<float>(code % 7) + 0.1f * num_val;
    (*y_cls)[static_cast<size_t>(r)] = static_cast<float>(code % 3);
  }
}

}  // namespace

TEST(RangerIgnoreHighCardCPU, ExactLeafRoutingRegressionAndClassification) {
  const int32_t n_rows = 3000;
  std::vector<float> X, y_reg, y_cls;
  BuildHighCardData(n_rows, 300, 1, 0, 42ULL, &X, &y_reg, &y_cls);
  const uint8_t is_cat[2] = {1u, 0u};

  for (int32_t mode : {kRangerFactorIgnore, kRangerFactorOrder}) {
    // Regression
    {
      RangerParams p;
      p.task_type = kRangerTaskRegression;
      p.split_rule = kRangerSplitVariance;
      p.num_trees = 4;
      p.mtry = 2;
      p.min_node_size = 1;
      p.replace = 0;
      p.sample_fraction = 1.0;
      p.respect_unordered_factors = mode;
      p.quantreg = 1;
      p.seed = 17u;
      p.num_threads = 4;

      RangerFitInput in;
      in.x = X.data();
      in.y = y_reg.data();
      in.n_rows = n_rows;
      in.n_features = 2;
      in.num_classes = 1;
      in.is_categorical = is_cat;

      auto model = FitRangerForestCPU(in, p);
      VerifyTrainingLeafRoutingExact(*model, X, y_reg, n_rows);

      // Serialization round-trip must preserve Predict and PredictTerminalNodes bit-for-bit.
      std::string bytes;
      SerializeRangerForest(*model, &bytes);
      std::unique_ptr<RangerForestModel> loaded;
      DeserializeRangerForest(bytes.data(), bytes.size(), &loaded);

      std::vector<double> pred1(static_cast<size_t>(n_rows)), pred2(static_cast<size_t>(n_rows));
      std::vector<int32_t> leaf1(static_cast<size_t>(n_rows) * 4), leaf2(static_cast<size_t>(n_rows) * 4);
      model->Predict(X.data(), n_rows, kRangerSENone, 4, pred1.data(), nullptr);
      loaded->Predict(X.data(), n_rows, kRangerSENone, 4, pred2.data(), nullptr);
      model->PredictTerminalNodes(X.data(), n_rows, 4, leaf1.data());
      loaded->PredictTerminalNodes(X.data(), n_rows, 4, leaf2.data());
      EXPECT_EQ(leaf1, leaf2);
      for (int32_t r = 0; r < n_rows; ++r) {
        EXPECT_DOUBLE_EQ(pred1[static_cast<size_t>(r)], pred2[static_cast<size_t>(r)]);
      }

      // Quantile predictions must also be finite and monotone.
      const double qs[3] = {0.1, 0.5, 0.9};
      std::vector<double> q_out(60 * 3);
      loaded->PredictQuantiles(X.data(), 60, qs, 3, 4, q_out.data());
      for (int32_t r = 0; r < 60; ++r) {
        EXPECT_LE(q_out[static_cast<size_t>(r) * 3 + 0], q_out[static_cast<size_t>(r) * 3 + 1] + 1e-12);
        EXPECT_LE(q_out[static_cast<size_t>(r) * 3 + 1], q_out[static_cast<size_t>(r) * 3 + 2] + 1e-12);
      }
    }

    // Classification & Probability
    for (int32_t task : {kRangerTaskClassification, kRangerTaskProbability}) {
      RangerParams p;
      p.task_type = task;
      p.split_rule = kRangerSplitGini;
      p.num_trees = 3;
      p.mtry = 2;
      p.min_node_size = 1;
      p.replace = 0;
      p.sample_fraction = 1.0;
      p.respect_unordered_factors = mode;
      p.seed = 23u;
      p.num_threads = 4;

      RangerFitInput in;
      in.x = X.data();
      in.y = y_cls.data();
      in.n_rows = n_rows;
      in.n_features = 2;
      in.num_classes = 3;
      in.is_categorical = is_cat;

      auto model = FitRangerForestCPU(in, p);
      VerifyTrainingLeafRoutingExact(*model, X, y_cls, n_rows);
    }
  }

  // Exercise the non-precomputed direct lookup path in TraverseTreeRaw (cat_feats.size() > 2 * num_trees).
  {
    const int32_t n_sub = 600;
    const int32_t p_wide = 5;
    std::mt19937_64 rng(2026ULL);
    std::uniform_int_distribution<int32_t> cat_dist(0, 299);
    std::vector<float> Xw(static_cast<size_t>(n_sub) * static_cast<size_t>(p_wide));
    std::vector<float> yw(static_cast<size_t>(n_sub));
    const uint8_t is_cat_w[5] = {1u, 1u, 1u, 1u, 1u};
    for (int32_t r = 0; r < n_sub; ++r) {
      int32_t s = 0;
      for (int32_t f = 0; f < p_wide; ++f) {
        const int32_t c = cat_dist(rng);
        Xw[static_cast<size_t>(r) * static_cast<size_t>(p_wide) + static_cast<size_t>(f)] = static_cast<float>(c);
        s += (c % 5);
      }
      yw[static_cast<size_t>(r)] = static_cast<float>(s);
    }
    RangerParams pw;
    pw.task_type = kRangerTaskRegression;
    pw.split_rule = kRangerSplitVariance;
    pw.num_trees = 1;
    pw.mtry = p_wide;
    pw.min_node_size = 1;
    pw.replace = 0;
    pw.sample_fraction = 1.0;
    pw.respect_unordered_factors = kRangerFactorIgnore;
    pw.seed = 31u;
    pw.num_threads = 2;
    RangerFitInput inw;
    inw.x = Xw.data();
    inw.y = yw.data();
    inw.n_rows = n_sub;
    inw.n_features = p_wide;
    inw.num_classes = 1;
    inw.is_categorical = is_cat_w;
    auto model_w = FitRangerForestCPU(inw, pw);
    VerifyTrainingLeafRoutingExact(*model_w, Xw, yw, n_sub);
  }
}

TEST(RangerIgnoreHighCardCPU, SparseNegativeNonIntegerUnseenNaNAndHoldoutOOB) {
  // Sparse negative-to-positive category codes with custom max_bin=32 (< 80 categories).
  const int32_t n_rows = 1200;
  std::vector<float> X, y_reg, y_cls;
  BuildHighCardData(n_rows, 80, 5, -100, 99ULL, &X, &y_reg, &y_cls);
  // Add small sub-0.5 fractional jitter to categorical values and some NaNs.
  for (int32_t r = 0; r < n_rows; ++r) {
    if (r % 37 == 0) {
      X[static_cast<size_t>(r) * 2 + 0] = std::numeric_limits<float>::quiet_NaN();
    } else if (r % 11 == 0) {
      X[static_cast<size_t>(r) * 2 + 0] += 0.3f;  // rounds back to same integer code
    }
  }
  const uint8_t is_cat[2] = {1u, 0u};

  // Holdout test: verify OOB predictions (TraverseTreeBinned) exactly match Predict() (TraverseTreeRaw).
  std::vector<float> case_w(static_cast<size_t>(n_rows), 1.0f);
  for (int32_t r = 0; r < 200; ++r) case_w[static_cast<size_t>(r)] = 0.0f;

  RangerParams p;
  p.task_type = kRangerTaskRegression;
  p.split_rule = kRangerSplitVariance;
  p.num_trees = 10;
  p.mtry = 2;
  p.min_node_size = 2;
  p.max_bin = 32;
  p.replace = 0;
  p.sample_fraction = 1.0;
  p.holdout = 1;
  p.respect_unordered_factors = kRangerFactorIgnore;
  p.seed = 77u;
  p.num_threads = 4;

  RangerFitInput in;
  in.x = X.data();
  in.y = y_reg.data();
  in.n_rows = n_rows;
  in.n_features = 2;
  in.num_classes = 1;
  in.case_weights = case_w.data();
  in.is_categorical = is_cat;

  auto model = FitRangerForestCPU(in, p);

  std::vector<double> preds(200);
  model->Predict(X.data(), 200, kRangerSENone, 4, preds.data(), nullptr);
  for (int32_t r = 0; r < 200; ++r) {
    EXPECT_DOUBLE_EQ(preds[static_cast<size_t>(r)], model->oob_predictions[static_cast<size_t>(r)])
        << "holdout row " << r;
  }

  // Unseen categories (below min, between sparse codes, above max), dropped categories, and NaN/Inf
  // must ALL follow the exact same missing-value route as NaN!
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  const float probe_cats[] = {
      nan_f,
      inf_f,
      -inf_f,
      -999.0f,       // below min kept category (-100)
      -98.0f,        // unseen between sparse kept codes (-100, -95)
      250.0f,        // dropped category (code 70 * 5 - 100 = 250, beyond 32 kept bins)
      10000.0f,      // far above max
      1e20f,         // huge finite float
  };
  const int32_t n_probes = static_cast<int32_t>(sizeof(probe_cats) / sizeof(probe_cats[0]));
  std::vector<float> X_probe(static_cast<size_t>(n_probes) * 2);
  for (int32_t i = 0; i < n_probes; ++i) {
    X_probe[static_cast<size_t>(i) * 2 + 0] = probe_cats[i];
    X_probe[static_cast<size_t>(i) * 2 + 1] = 0.25f;
  }
  std::vector<int32_t> probe_leaves(static_cast<size_t>(n_probes) * 10);
  model->PredictTerminalNodes(X_probe.data(), n_probes, 2, probe_leaves.data());
  for (int32_t i = 1; i < n_probes; ++i) {
    for (int32_t t = 0; t < 10; ++t) {
      EXPECT_EQ(probe_leaves[static_cast<size_t>(i) * 10 + static_cast<size_t>(t)],
                probe_leaves[static_cast<size_t>(t)])
          << "probe index=" << i << " tree=" << t;
    }
  }
}

TEST(RangerIgnoreHighCardCPU, DeserializationRejectsCorruptedCategoryMetadata) {
  const int32_t n_rows = 120;
  std::vector<float> X, y_reg, y_cls;
  BuildHighCardData(n_rows, 10, 1, 0, 7ULL, &X, &y_reg, &y_cls);
  const uint8_t is_cat[2] = {1u, 0u};

  RangerParams p;
  p.num_trees = 1;
  p.mtry = 2;
  p.min_node_size = 2;
  p.respect_unordered_factors = kRangerFactorOrder;
  p.seed = 5u;

  RangerFitInput in;
  in.x = X.data();
  in.y = y_reg.data();
  in.n_rows = n_rows;
  in.n_features = 2;
  in.num_classes = 1;
  in.is_categorical = is_cat;

  auto model = FitRangerForestCPU(in, p);

  // 1. Unsorted category bounds rejected.
  {
    RangerForestModel bad = *model;
    ASSERT_GE(bad.bin_offsets[1] - bad.bin_offsets[0], 2);
    std::swap(bad.bin_bounds[0], bad.bin_bounds[1]);
    std::string bytes;
    SerializeRangerForest(bad, &bytes);
    ExpectDeserializeError(bytes, "unsorted category bounds");
  }

  // 2. Non-finite category bound rejected.
  {
    RangerForestModel bad = *model;
    bad.bin_bounds[0] = std::numeric_limits<double>::quiet_NaN();
    std::string bytes;
    SerializeRangerForest(bad, &bytes);
    ExpectDeserializeError(bytes, "non-finite category bound");
  }

  // 3. Categorical bitset split on numeric feature rejected.
  {
    RangerForestModel bad = *model;
    bool found_cat_split = false;
    for (size_t i = 0; i < bad.trees[0].is_cat_split.size(); ++i) {
      if (bad.trees[0].left_child[i] >= 0 && bad.trees[0].is_cat_split[i] != 0u) {
        bad.is_categorical[static_cast<size_t>(bad.trees[0].split_feature[i])] = 0u;
        found_cat_split = true;
        break;
      }
    }
    ASSERT_TRUE(found_cat_split);
    std::string bytes;
    SerializeRangerForest(bad, &bytes);
    ExpectDeserializeError(bytes, "categorical split on numeric feature");
  }

  // 4. >= 255 categories in bin_bounds rejected.
  {
    RangerForestModel bad = *model;
    const int32_t old_n0 = bad.bin_offsets[1] - bad.bin_offsets[0];
    const int32_t extra = 255 - old_n0;
    std::vector<double> new_bounds;
    for (int32_t k = 0; k < 255; ++k) new_bounds.push_back(static_cast<double>(k));
    new_bounds.insert(new_bounds.end(), bad.bin_bounds.begin() + bad.bin_offsets[1], bad.bin_bounds.end());
    bad.bin_bounds = std::move(new_bounds);
    bad.bin_offsets[1] += extra;
    bad.bin_offsets[2] += extra;
    std::string bytes;
    SerializeRangerForest(bad, &bytes);
    ExpectDeserializeError(bytes, "too many categories");
  }

  // 5. Out-of-bounds intermediate bin_offsets before a categorical feature must be rejected without reading OOB.
  {
    std::vector<float> X3(static_cast<size_t>(n_rows) * 3, 0.0f);
    for (int32_t r = 0; r < n_rows; ++r) {
      X3[static_cast<size_t>(r) * 3 + 0] = X[static_cast<size_t>(r) * 2 + 1];
      X3[static_cast<size_t>(r) * 3 + 1] = X[static_cast<size_t>(r) * 2 + 0];
      X3[static_cast<size_t>(r) * 3 + 2] = X[static_cast<size_t>(r) * 2 + 1] * 0.5f;
    }
    const uint8_t is_cat3[3] = {0u, 1u, 0u};
    RangerFitInput in3 = in;
    in3.x = X3.data();
    in3.n_features = 3;
    in3.is_categorical = is_cat3;
    RangerParams p3 = p;
    p3.mtry = 3;
    auto m3 = FitRangerForestCPU(in3, p3);
    RangerForestModel bad = *m3;
    // Feature 0..1 offsets jump far beyond bin_bounds.size() while front()==0 and back()==size().
    bad.bin_offsets[1] = 1000000000;
    bad.bin_offsets[2] = 1000000010;
    std::string bytes;
    SerializeRangerForest(bad, &bytes);
    ExpectDeserializeError(bytes, "bad bin offsets");
  }

  // 6. Corrupted split_bin (e.g. 255) and mismatched split_threshold on ignore-mode categorical split rejected.
  {
    RangerParams p_ign = p;
    p_ign.respect_unordered_factors = kRangerFactorIgnore;
    auto m_ign = FitRangerForestCPU(in, p_ign);
    size_t cat_node = m_ign->trees[0].left_child.size();
    for (size_t i = 0; i < m_ign->trees[0].left_child.size(); ++i) {
      if (m_ign->trees[0].left_child[i] >= 0 && m_ign->trees[0].split_feature[i] == 0) {
        cat_node = i;
        break;
      }
    }
    ASSERT_LT(cat_node, m_ign->trees[0].left_child.size());

    RangerForestModel bad_bin = *m_ign;
    bad_bin.trees[0].split_bin[cat_node] = 255u;
    std::string bytes_bin;
    SerializeRangerForest(bad_bin, &bytes_bin);
    ExpectDeserializeError(bytes_bin, "bad categorical split bin");

    RangerForestModel bad_thr = *m_ign;
    bad_thr.trees[0].split_threshold[cat_node] += 1.0;
    std::string bytes_thr;
    SerializeRangerForest(bad_thr, &bytes_thr);
    ExpectDeserializeError(bytes_thr, "categorical split threshold mismatch");
  }
}

#ifdef USE_CUDA
TEST(RangerIgnoreHighCardCUDA, ExactLeafRoutingAndCPUParity) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }

  const int32_t n_train = 3000;
  const int32_t n_test = 600;
  std::vector<float> X_tr, y_tr, y_cls_tr;
  std::vector<float> X_te, y_te, y_cls_te;
  BuildHighCardData(n_train, 300, 1, 0, 42ULL, &X_tr, &y_tr, &y_cls_tr);
  BuildHighCardData(n_test, 320, 1, 0, 1234ULL, &X_te, &y_te, &y_cls_te);
  const uint8_t is_cat[2] = {1u, 0u};

  for (int32_t mode : {kRangerFactorIgnore, kRangerFactorOrder}) {
    RangerParams p;
    p.task_type = kRangerTaskRegression;
    p.split_rule = kRangerSplitVariance;
    p.num_trees = 2;
    p.mtry = 2;
    p.min_node_size = 1;
    p.replace = 0;
    p.sample_fraction = 1.0;
    p.respect_unordered_factors = mode;
    p.seed = 17u;
    p.num_threads = 4;

    RangerFitInput in;
    in.x = X_tr.data();
    in.y = y_tr.data();
    in.n_rows = n_train;
    in.n_features = 2;
    in.num_classes = 1;
    in.is_categorical = is_cat;

    auto gpu_model = FitRangerForestCUDA(in, p);
    ASSERT_TRUE(gpu_model->used_cuda);
    VerifyTrainingLeafRoutingExact(*gpu_model, X_tr, y_tr, n_train);

    // Serialization round-trip on CUDA-trained model.
    std::string bytes;
    SerializeRangerForest(*gpu_model, &bytes);
    std::unique_ptr<RangerForestModel> loaded;
    DeserializeRangerForest(bytes.data(), bytes.size(), &loaded);
    std::vector<double> p_gpu_te(static_cast<size_t>(n_test)), p_loaded_te(static_cast<size_t>(n_test));
    gpu_model->Predict(X_te.data(), n_test, kRangerSENone, 4, p_gpu_te.data(), nullptr);
    loaded->Predict(X_te.data(), n_test, kRangerSENone, 4, p_loaded_te.data(), nullptr);
    for (int32_t r = 0; r < n_test; ++r) {
      EXPECT_DOUBLE_EQ(p_gpu_te[static_cast<size_t>(r)], p_loaded_te[static_cast<size_t>(r)]);
    }

    // With mtry = n_features, CPU and CUDA models should closely agree on held-out test rows
    // (including dropped >254 and unseen 300..319 categories).
    auto cpu_model = FitRangerForestCPU(in, p);
    std::vector<double> p_cpu_te(static_cast<size_t>(n_test));
    cpu_model->Predict(X_te.data(), n_test, kRangerSENone, 4, p_cpu_te.data(), nullptr);
    double sse_cpu = 0.0, sse_gpu = 0.0, max_diff = 0.0;
    for (int32_t r = 0; r < n_test; ++r) {
      const double ec = p_cpu_te[static_cast<size_t>(r)] - static_cast<double>(y_te[static_cast<size_t>(r)]);
      const double eg = p_gpu_te[static_cast<size_t>(r)] - static_cast<double>(y_te[static_cast<size_t>(r)]);
      sse_cpu += ec * ec;
      sse_gpu += eg * eg;
      max_diff = std::max(max_diff, std::abs(p_cpu_te[static_cast<size_t>(r)] - p_gpu_te[static_cast<size_t>(r)]));
    }
    EXPECT_NEAR(std::sqrt(sse_cpu / n_test), std::sqrt(sse_gpu / n_test), 0.05);
    EXPECT_LT(max_diff, 1.0);
  }
}
#endif
