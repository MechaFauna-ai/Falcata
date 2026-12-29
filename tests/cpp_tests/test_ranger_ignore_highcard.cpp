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
#include <thread>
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

TEST(RangerCompactPredictCPU, ExactDoubleThresholdBoundaryParity) {
  // Verify that compact float-floor thresholds route every float value (including midpoints between
  // adjacent floats, subnormals, +-0.0, +-FLT_MAX, +-inf, NaN) identically to double comparison.
  const float f_one = 1.0f;
  const float f_one_next = std::nextafter(f_one, 2.0f);
  const float f_neg = -3.25f;
  const float f_neg_next = std::nextafter(f_neg, 0.0f);
  const float f_sub = std::numeric_limits<float>::denorm_min();
  const float f_max = std::numeric_limits<float>::max();
  const double d_inf = std::numeric_limits<double>::infinity();
  const double d_nan = std::numeric_limits<double>::quiet_NaN();

  const std::vector<double> thresholds = {
      0.5 * (static_cast<double>(f_one) + static_cast<double>(f_one_next)),
      static_cast<double>(f_one),
      static_cast<double>(f_one_next),
      0.5 * (static_cast<double>(f_neg) + static_cast<double>(f_neg_next)),
      0.0,
      -0.0,
      1e-50,
      -1e-50,
      static_cast<double>(f_sub),
      -static_cast<double>(f_sub),
      static_cast<double>(f_max),
      -static_cast<double>(f_max),
      1e40,
      -1e40,
      d_inf,
      -d_inf,
      d_nan,
  };

  const std::vector<float> probes = {
      std::nextafter(f_one, 0.0f),
      f_one,
      f_one_next,
      std::nextafter(f_one_next, 2.0f),
      std::nextafter(f_neg, -10.0f),
      f_neg,
      f_neg_next,
      -f_sub,
      -0.0f,
      0.0f,
      f_sub,
      -f_max,
      f_max,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };

  for (uint8_t def_left : {uint8_t{0u}, uint8_t{1u}}) {
    for (double thr : thresholds) {
      RangerForestModel m;
      m.params.task_type = kRangerTaskRegression;
      m.params.num_trees = 1;
      m.n_rows = 2;
      m.n_features = 1;
      m.num_classes = 1;
      m.num_bins = {2};
      m.bin_offsets = {0, 1};
      m.bin_bounds = {0.0};
      m.is_categorical = {0u};
      m.importance_raw = {0.0};
      m.importance_normalized = {0.0};
      m.oob_predictions = {0.0, 0.0};

      RangerTree t;
      t.left_child = {1, -1, -1};
      t.right_child = {2, -1, -1};
      t.split_feature = {0, -1, -1};
      t.split_threshold = {thr, 0.0, 0.0};
      t.split_bin = {0u, 0u, 0u};
      t.default_left = {def_left, 1u, 1u};
      t.is_cat_split = {0u, 0u, 0u};
      t.cat_mask_offset = {-1, -1, -1};
      t.leaf_count = {2, 1, 1};
      t.node_values = {0.0, -10.0, 20.0};
      m.trees.push_back(std::move(t));

      const int32_t n_p = static_cast<int32_t>(probes.size());
      std::vector<double> preds(static_cast<size_t>(n_p), 0.0);
      std::vector<int32_t> leaves(static_cast<size_t>(n_p), -1);
      m.Predict(probes.data(), n_p, kRangerSENone, 2, preds.data(), nullptr);
      m.PredictTerminalNodes(probes.data(), n_p, 2, leaves.data());

      for (int32_t i = 0; i < n_p; ++i) {
        const float v = probes[static_cast<size_t>(i)];
        const bool go_left = std::isfinite(v) ? (static_cast<double>(v) <= thr) : (def_left != 0u);
        const int32_t expected_leaf = go_left ? 1 : 2;
        const double expected_pred = go_left ? -10.0 : 20.0;
        EXPECT_EQ(leaves[static_cast<size_t>(i)], expected_leaf) << "thr=" << thr << " v=" << v;
        EXPECT_DOUBLE_EQ(preds[static_cast<size_t>(i)], expected_pred) << "thr=" << thr << " v=" << v;
      }

      // Also test finite-only subset (no NaN/Inf in block -> exercises kFiniteOnly=true fast path).
      std::vector<float> finite_probes;
      for (float v : probes) {
        if (std::isfinite(v)) finite_probes.push_back(v);
      }
      const int32_t n_f = static_cast<int32_t>(finite_probes.size());
      std::vector<double> f_preds(static_cast<size_t>(n_f), 0.0);
      m.Predict(finite_probes.data(), n_f, kRangerSENone, 1, f_preds.data(), nullptr);
      for (int32_t i = 0; i < n_f; ++i) {
        const float v = finite_probes[static_cast<size_t>(i)];
        const bool go_left = (static_cast<double>(v) <= thr);
        EXPECT_DOUBLE_EQ(f_preds[static_cast<size_t>(i)], go_left ? -10.0 : 20.0)
            << "finite fast path thr=" << thr << " v=" << v;
      }
    }
  }
}

TEST(RangerCompactPredictCPU, CopyMutateCacheResetAndConcurrentPredict) {
  const int32_t n_rows = 400;
  const int32_t n_feats = 10;
  std::mt19937_64 rng(20261319ULL);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats));
  std::vector<float> y(static_cast<size_t>(n_rows));
  for (int32_t r = 0; r < n_rows; ++r) {
    float acc = 0.0f;
    for (int32_t f = 0; f < n_feats; ++f) {
      const float v = norm(rng);
      X[static_cast<size_t>(r) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)] = v;
      if (f < 3) acc += v * static_cast<float>(f + 1);
    }
    y[static_cast<size_t>(r)] = acc;
  }

  RangerParams p;
  p.task_type = kRangerTaskRegression;
  p.split_rule = kRangerSplitVariance;
  p.num_trees = 16;
  p.mtry = 4;
  p.min_node_size = 2;
  p.quantreg = 1;
  p.keep_inbag = 1;
  p.sklearn_rules = 1;
  p.seed = 99u;
  p.num_threads = 4;

  RangerFitInput in;
  in.x = X.data();
  in.y = y.data();
  in.n_rows = n_rows;
  in.n_features = n_feats;
  in.num_classes = 1;

  auto model = FitRangerForestCPU(in, p);

  std::vector<double> base_preds(static_cast<size_t>(n_rows));
  model->Predict(X.data(), n_rows, kRangerSENone, 4, base_preds.data(), nullptr);

  // Copy must reset the compiled predict cache so mutating node_values takes effect.
  RangerForestModel copy = *model;
  for (auto& tree : copy.trees) {
    for (double& v : tree.node_values) v += 100.0;
  }
  std::vector<double> copy_preds(static_cast<size_t>(n_rows));
  std::vector<double> orig_again(static_cast<size_t>(n_rows));
  copy.Predict(X.data(), n_rows, kRangerSENone, 2, copy_preds.data(), nullptr);
  model->Predict(X.data(), n_rows, kRangerSENone, 2, orig_again.data(), nullptr);
  for (int32_t r = 0; r < n_rows; ++r) {
    EXPECT_DOUBLE_EQ(orig_again[static_cast<size_t>(r)], base_preds[static_cast<size_t>(r)]);
    EXPECT_NEAR(copy_preds[static_cast<size_t>(r)], base_preds[static_cast<size_t>(r)] + 100.0, 1e-9);
  }

  // Move preserves predictions cleanly.
  RangerForestModel moved = std::move(copy);
  std::vector<double> moved_preds(static_cast<size_t>(n_rows));
  moved.Predict(X.data(), n_rows, kRangerSENone, 2, moved_preds.data(), nullptr);
  for (int32_t r = 0; r < n_rows; ++r) {
    EXPECT_EQ(moved_preds[static_cast<size_t>(r)], copy_preds[static_cast<size_t>(r)]);
  }

  // In-place mutation of an already-warm model takes effect immediately after InvalidatePredictCache().
  for (auto& tree : moved.trees) {
    for (double& v : tree.node_values) v += 50.0;
  }
  moved.InvalidatePredictCache();
  std::vector<double> invalidated_preds(static_cast<size_t>(n_rows));
  moved.Predict(X.data(), n_rows, kRangerSENone, 2, invalidated_preds.data(), nullptr);
  for (int32_t r = 0; r < n_rows; ++r) {
    EXPECT_NEAR(invalidated_preds[static_cast<size_t>(r)], copy_preds[static_cast<size_t>(r)] + 50.0, 1e-9);
  }

  // Cold-cache small batch (< 32 rows, raw path) vs warm-cache compact path must match bit-for-bit.
  {
    std::string raw_bytes;
    SerializeRangerForest(*model, &raw_bytes);
    std::unique_ptr<RangerForestModel> cold_small;
    DeserializeRangerForest(raw_bytes.data(), raw_bytes.size(), &cold_small);
    std::vector<double> p_cold_small(12), p_warm_all(static_cast<size_t>(n_rows));
    std::vector<int32_t> l_cold_small(12 * 16), l_warm_all(static_cast<size_t>(n_rows) * 16);
    cold_small->Predict(X.data(), 12, kRangerSENone, 2, p_cold_small.data(), nullptr);
    cold_small->PredictTerminalNodes(X.data(), 12, 2, l_cold_small.data());
    cold_small->Predict(X.data(), n_rows, kRangerSENone, 2, p_warm_all.data(), nullptr);
    cold_small->PredictTerminalNodes(X.data(), n_rows, 2, l_warm_all.data());
    for (int32_t r = 0; r < 12; ++r) {
      EXPECT_EQ(p_cold_small[static_cast<size_t>(r)], p_warm_all[static_cast<size_t>(r)]);
      for (int32_t t = 0; t < 16; ++t) {
        EXPECT_EQ(l_cold_small[static_cast<size_t>(r) * 16 + static_cast<size_t>(t)],
                  l_warm_all[static_cast<size_t>(r) * 16 + static_cast<size_t>(t)]);
      }
    }
  }

  // Concurrent Predict / PredictTerminalNodes / PredictQuantiles on a freshly deserialized cold-cache model.
  std::string bytes;
  SerializeRangerForest(*model, &bytes);
  std::unique_ptr<RangerForestModel> cold;
  DeserializeRangerForest(bytes.data(), bytes.size(), &cold);

  const double qs[3] = {0.1, 0.5, 0.9};
  std::vector<int32_t> ref_leaves(static_cast<size_t>(n_rows) * 16);
  std::vector<double> ref_quant(static_cast<size_t>(n_rows) * 3);
  model->PredictTerminalNodes(X.data(), n_rows, 1, ref_leaves.data());
  model->PredictQuantiles(X.data(), n_rows, qs, 3, 1, ref_quant.data());

  constexpr int kThreads = 8;
  std::vector<std::vector<double>> thr_preds(kThreads, std::vector<double>(static_cast<size_t>(n_rows)));
  std::vector<std::vector<int32_t>> thr_leaves(kThreads, std::vector<int32_t>(static_cast<size_t>(n_rows) * 16));
  std::vector<std::vector<double>> thr_quant(kThreads, std::vector<double>(static_cast<size_t>(n_rows) * 3));
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      cold->Predict(X.data(), n_rows, kRangerSENone, 2, thr_preds[static_cast<size_t>(t)].data(), nullptr);
      cold->PredictTerminalNodes(X.data(), n_rows, 2, thr_leaves[static_cast<size_t>(t)].data());
      cold->PredictQuantiles(X.data(), n_rows, qs, 3, 2, thr_quant[static_cast<size_t>(t)].data());
    });
  }
  for (auto& w : workers) w.join();

  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(thr_leaves[static_cast<size_t>(t)], ref_leaves);
    for (int32_t r = 0; r < n_rows; ++r) {
      EXPECT_DOUBLE_EQ(thr_preds[static_cast<size_t>(t)][static_cast<size_t>(r)], base_preds[static_cast<size_t>(r)]);
    }
    for (size_t i = 0; i < ref_quant.size(); ++i) {
      EXPECT_DOUBLE_EQ(thr_quant[static_cast<size_t>(t)][i], ref_quant[i]);
    }
  }
}

TEST(RangerCompactPredictCPU, EdgeBatchSizesImpureLeavesSEAndRootLeaf) {
  // Single-node root-leaf tree + impure leaves + edge batch sizes (0, 1, 2, 7, 8, 9, 17, 65) + jack/infjack SE.
  const int32_t n_rows = 200;
  const int32_t n_feats = 6;
  std::mt19937_64 rng(777ULL);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats));
  std::vector<float> y_cls(static_cast<size_t>(n_rows));
  std::vector<float> y_const(static_cast<size_t>(n_rows), 3.5f);
  for (int32_t r = 0; r < n_rows; ++r) {
    for (int32_t f = 0; f < n_feats; ++f) {
      X[static_cast<size_t>(r) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)] = norm(rng);
    }
    if (r % 19 == 0) {
      X[static_cast<size_t>(r) * static_cast<size_t>(n_feats) + (r % n_feats)] =
          std::numeric_limits<float>::quiet_NaN();
    }
    y_cls[static_cast<size_t>(r)] = static_cast<float>(r % 4);
  }

  // Constant target produces single-node root-leaf trees.
  {
    RangerParams p;
    p.task_type = kRangerTaskRegression;
    p.num_trees = 5;
    p.seed = 1u;
    RangerFitInput in;
    in.x = X.data();
    in.y = y_const.data();
    in.n_rows = n_rows;
    in.n_features = n_feats;
    in.num_classes = 1;
    auto m = FitRangerForestCPU(in, p);
    for (int32_t sz : {0, 1, 2, 7, 8, 9, 17, 65}) {
      std::vector<double> out(static_cast<size_t>(std::max(1, sz)), -99.0);
      std::vector<int32_t> nodes(static_cast<size_t>(std::max(1, sz)) * 5, -99);
      m->Predict(X.data(), sz, kRangerSENone, 4, out.data(), nullptr);
      m->PredictTerminalNodes(X.data(), sz, 4, nodes.data());
      for (int32_t r = 0; r < sz; ++r) {
        EXPECT_DOUBLE_EQ(out[static_cast<size_t>(r)], 3.5);
        for (int32_t t = 0; t < 5; ++t) EXPECT_EQ(nodes[static_cast<size_t>(r) * 5 + static_cast<size_t>(t)], 0);
      }
    }
  }

  // Shallow probability & hard-vote classification (impure leaves!) + SE jack/infjack + thread invariance.
  for (int32_t task : {kRangerTaskProbability, kRangerTaskClassification}) {
    RangerParams p;
    p.task_type = task;
    p.split_rule = kRangerSplitGini;
    p.num_trees = 20;
    p.max_depth = 3;  // guarantees impure leaves
    p.keep_inbag = 1;
    p.sklearn_rules = 1;
    p.seed = 13u;
    p.num_threads = 4;

    RangerFitInput in;
    in.x = X.data();
    in.y = y_cls.data();
    in.n_rows = n_rows;
    in.n_features = n_feats;
    in.num_classes = 4;
    auto m = FitRangerForestCPU(in, p);

    for (int32_t sz : {1, 2, 7, 8, 9, 17, 65, n_rows}) {
      std::vector<double> p1(static_cast<size_t>(sz) * 4), p4(static_cast<size_t>(sz) * 4);
      std::vector<double> se_j(static_cast<size_t>(sz) * 4), se_ij(static_cast<size_t>(sz) * 4);
      std::vector<double> p_se_j(static_cast<size_t>(sz) * 4), p_se_ij(static_cast<size_t>(sz) * 4);
      m->Predict(X.data(), sz, kRangerSENone, 1, p1.data(), nullptr);
      m->Predict(X.data(), sz, kRangerSENone, 4, p4.data(), nullptr);
      m->Predict(X.data(), sz, Falcata::kRangerSEJack, 4, p_se_j.data(), se_j.data());
      m->Predict(X.data(), sz, Falcata::kRangerSEInfJack, 4, p_se_ij.data(), se_ij.data());
      for (size_t i = 0; i < p1.size(); ++i) {
        EXPECT_EQ(p1[i], p4[i]);
        EXPECT_EQ(p1[i], p_se_j[i]);
        EXPECT_EQ(p1[i], p_se_ij[i]);
        EXPECT_TRUE(std::isfinite(se_j[i]) && se_j[i] >= 0.0);
        EXPECT_TRUE(std::isfinite(se_ij[i]) && se_ij[i] >= 0.0);
      }
    }
  }

  // Exercise multi-chunk loop (>= 2 chunks on 1 thread) and raw holdout OOB path.
  {
    const int32_t n_wide = 512;
    const int32_t n_fit = 80;
    const int32_t n_big = 9000;  // 9000 * 512 * 4 = 18.4 MB > 16 MB chunk cap -> forces 2+ chunks
    std::vector<float> Xf(static_cast<size_t>(n_fit) * static_cast<size_t>(n_wide), 0.0f);
    std::vector<float> yf(static_cast<size_t>(n_fit));
    std::vector<float> cw(static_cast<size_t>(n_fit), 1.0f);
    for (int32_t r = 0; r < n_fit; ++r) {
      Xf[static_cast<size_t>(r) * static_cast<size_t>(n_wide) + 0] = static_cast<float>(r % 10);
      Xf[static_cast<size_t>(r) * static_cast<size_t>(n_wide) + 1] = static_cast<float>(r % 7);
      yf[static_cast<size_t>(r)] = static_cast<float>((r % 10) + 2 * (r % 7));
      if (r < 12) cw[static_cast<size_t>(r)] = 0.0f;  // holdout rows
    }
    RangerParams pw;
    pw.task_type = kRangerTaskRegression;
    pw.split_rule = kRangerSplitVariance;
    pw.num_trees = 4;
    pw.mtry = 16;
    pw.min_node_size = 2;
    pw.replace = 0;
    pw.sample_fraction = 1.0;
    pw.holdout = 1;
    pw.sklearn_rules = 1;
    pw.seed = 41u;
    pw.num_threads = 2;
    RangerFitInput inw;
    inw.x = Xf.data();
    inw.y = yf.data();
    inw.n_rows = n_fit;
    inw.n_features = n_wide;
    inw.num_classes = 1;
    inw.case_weights = cw.data();
    auto mw = FitRangerForestCPU(inw, pw);

    // Holdout OOB rows must exactly match Predict() on those rows.
    std::vector<double> holdout_preds(12);
    mw->Predict(Xf.data(), 12, kRangerSENone, 1, holdout_preds.data(), nullptr);
    for (int32_t r = 0; r < 12; ++r) {
      EXPECT_EQ(holdout_preds[static_cast<size_t>(r)], mw->oob_predictions[static_cast<size_t>(r)]);
    }

    // Multi-chunk Predict and PredictTerminalNodes parity between 1 thread and 4 threads.
    std::vector<float> Xb(static_cast<size_t>(n_big) * static_cast<size_t>(n_wide), 0.0f);
    for (int32_t r = 0; r < n_big; ++r) {
      Xb[static_cast<size_t>(r) * static_cast<size_t>(n_wide) + 0] = static_cast<float>(r % 11);
      Xb[static_cast<size_t>(r) * static_cast<size_t>(n_wide) + 1] = static_cast<float>(r % 9);
    }
    std::vector<double> pb1(static_cast<size_t>(n_big)), pb4(static_cast<size_t>(n_big));
    std::vector<int32_t> lb1(static_cast<size_t>(n_big) * 4), lb4(static_cast<size_t>(n_big) * 4);
    mw->Predict(Xb.data(), n_big, kRangerSENone, 1, pb1.data(), nullptr);
    mw->Predict(Xb.data(), n_big, kRangerSENone, 4, pb4.data(), nullptr);
    mw->PredictTerminalNodes(Xb.data(), n_big, 1, lb1.data());
    mw->PredictTerminalNodes(Xb.data(), n_big, 4, lb4.data());
    EXPECT_EQ(pb1, pb4);
    EXPECT_EQ(lb1, lb4);
  }
}

namespace {

void BuildWideOneHotData(int32_t n_rows, int32_t n_cols, uint64_t seed,
                         std::vector<float>* X, std::vector<float>* y_cls, std::vector<float>* y_reg) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int32_t> col_dist(0, n_cols - 1);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  X->assign(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols), 0.0f);
  y_cls->resize(static_cast<size_t>(n_rows));
  y_reg->resize(static_cast<size_t>(n_rows));
  for (int32_t r = 0; r < n_rows; ++r) {
    float score = 0.0f;
    for (int k = 0; k < 3; ++k) {
      const int32_t c = col_dist(rng);
      (*X)[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)] = 1.0f;
      if (c < 20) score += 1.0f;
    }
    // Inject special columns: col 0 globally constant (0), col 1 all-NaN, col 2 single value + NaN.
    (*X)[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + 0] = 0.0f;
    (*X)[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + 1] = std::numeric_limits<float>::quiet_NaN();
    (*X)[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + 2] =
        (r % 7 == 0) ? std::numeric_limits<float>::quiet_NaN() : 3.5f;
    if (u01(rng) < 0.02f) {
      (*X)[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + 3] = std::numeric_limits<float>::quiet_NaN();
    }
    (*y_reg)[static_cast<size_t>(r)] = score + 0.5f * static_cast<float>(r % 5);
    (*y_cls)[static_cast<size_t>(r)] = static_cast<float>((static_cast<int32_t>(score) + (r % 3)) % 3);
  }
}

void AssertSameTreesBitwise(const RangerForestModel& a, const RangerForestModel& b) {
  ASSERT_EQ(a.trees.size(), b.trees.size());
  for (size_t t = 0; t < a.trees.size(); ++t) {
    const RangerTree& ta = a.trees[t];
    const RangerTree& tb = b.trees[t];
    ASSERT_EQ(ta.left_child.size(), tb.left_child.size()) << "tree=" << t;
    std::vector<std::pair<int32_t, int32_t>> stack = {{0, 0}};
    while (!stack.empty()) {
      const auto [ia, ib] = stack.back();
      stack.pop_back();
      EXPECT_EQ(ta.split_feature[static_cast<size_t>(ia)], tb.split_feature[static_cast<size_t>(ib)]);
      EXPECT_DOUBLE_EQ(ta.split_threshold[static_cast<size_t>(ia)], tb.split_threshold[static_cast<size_t>(ib)]);
      EXPECT_EQ(ta.default_left[static_cast<size_t>(ia)], tb.default_left[static_cast<size_t>(ib)]);
      EXPECT_EQ(ta.leaf_count[static_cast<size_t>(ia)], tb.leaf_count[static_cast<size_t>(ib)]);
      const bool la = ta.left_child[static_cast<size_t>(ia)] < 0;
      const bool lb = tb.left_child[static_cast<size_t>(ib)] < 0;
      ASSERT_EQ(la, lb);
      if (!la) {
        stack.emplace_back(ta.left_child[static_cast<size_t>(ia)], tb.left_child[static_cast<size_t>(ib)]);
        stack.emplace_back(ta.right_child[static_cast<size_t>(ia)], tb.right_child[static_cast<size_t>(ib)]);
      }
    }
  }
}

}  // namespace

TEST(RangerKnownConstantCPU, WideOneHotMissingAndSpecialModes) {
  const int32_t n_rows = 400;
  const int32_t n_cols = 200;
  std::vector<float> X, y_cls, y_reg;
  BuildWideOneHotData(n_rows, n_cols, 77ULL, &X, &y_cls, &y_reg);

  std::vector<double> split_w(static_cast<size_t>(n_cols), 1.0);
  split_w[0] = 0.0;
  split_w[4] = 3.0;
  const int32_t always_vars[2] = {0, 2};

  // Exercise RF (gini + variance), ExtraTrees (geurts + ranger extratrees), AIR mode, always_split, weighted select.
  for (int32_t split_rule : {Falcata::kRangerSplitGini, Falcata::kRangerSplitVariance,
                             Falcata::kRangerSplitExtraTrees, Falcata::kRangerSplitGeurts}) {
    const bool is_reg = (split_rule == Falcata::kRangerSplitVariance);
    RangerParams p;
    p.task_type = is_reg ? kRangerTaskRegression : kRangerTaskProbability;
    p.split_rule = split_rule;
    p.sklearn_rules = 1;
    p.num_trees = 4;
    p.mtry = 12;
    p.min_node_size = 2;
    p.replace = 0;
    p.sample_fraction = 1.0;
    p.seed = 123u;
    p.num_threads = 4;

    RangerFitInput in;
    in.x = X.data();
    in.y = is_reg ? y_reg.data() : y_cls.data();
    in.n_rows = n_rows;
    in.n_features = n_cols;
    in.num_classes = is_reg ? 1 : 3;

    auto m4 = FitRangerForestCPU(in, p);
    VerifyTrainingLeafRoutingExact(*m4, X, is_reg ? y_reg : y_cls, n_rows);

    // Multi-thread vs single-thread must be bit-identical.
    RangerParams p1 = p;
    p1.num_threads = 1;
    auto m1 = FitRangerForestCPU(in, p1);
    AssertSameTreesBitwise(*m1, *m4);

    if (split_rule != Falcata::kRangerSplitGeurts) {
      // AIR mode + always_split_vars + split_select_weights: verify thread-invariance and non-degenerate splits.
      RangerParams p_air = p;
      p_air.importance_mode = Falcata::kRangerImpImpurityCorrected;
      RangerFitInput in_w = in;
      in_w.always_split_vars = always_vars;
      in_w.n_always_split = 2;
      in_w.split_select_weights = split_w.data();
      auto m_air4 = FitRangerForestCPU(in_w, p_air);
      RangerParams p_air1 = p_air;
      p_air1.num_threads = 1;
      auto m_air1 = FitRangerForestCPU(in_w, p_air1);
      AssertSameTreesBitwise(*m_air1, *m_air4);
      EXPECT_EQ(m_air4->importance_raw.size(), static_cast<size_t>(n_cols));
      // Verify feature 0 (weight 0, always_split, globally constant) is never chosen as a split feature.
      for (const auto& t : m_air4->trees) {
        for (int32_t sf : t.split_feature) {
          EXPECT_NE(sf, 0);
          EXPECT_NE(sf, 1);
        }
      }
    }
  }
}

#ifdef USE_CUDA
TEST(RangerKnownConstantCUDA, WideOneHotMissingAndCPUParity) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const int32_t n_rows = 400;
  const int32_t n_cols = 200;
  std::vector<float> X, y_cls, y_reg;
  BuildWideOneHotData(n_rows, n_cols, 77ULL, &X, &y_cls, &y_reg);

  std::vector<double> split_w(static_cast<size_t>(n_cols), 1.0);
  split_w[0] = 0.0;
  split_w[4] = 3.0;
  const int32_t always_vars[2] = {0, 2};

  for (int32_t split_rule : {Falcata::kRangerSplitGini, Falcata::kRangerSplitVariance,
                             Falcata::kRangerSplitExtraTrees, Falcata::kRangerSplitGeurts}) {
    const bool is_reg = (split_rule == Falcata::kRangerSplitVariance);
    RangerParams p;
    p.task_type = is_reg ? kRangerTaskRegression : kRangerTaskProbability;
    p.split_rule = split_rule;
    p.sklearn_rules = 1;
    p.num_trees = 4;
    p.mtry = 12;
    p.min_node_size = 2;
    p.replace = 0;
    p.sample_fraction = 1.0;
    p.seed = 123u;
    p.num_threads = 4;

    RangerFitInput in;
    in.x = X.data();
    in.y = is_reg ? y_reg.data() : y_cls.data();
    in.n_rows = n_rows;
    in.n_features = n_cols;
    in.num_classes = is_reg ? 1 : 3;

    auto cpu_m = FitRangerForestCPU(in, p);
    auto gpu_m = FitRangerForestCUDA(in, p);
    ASSERT_TRUE(gpu_m->used_cuda);
    VerifyTrainingLeafRoutingExact(*gpu_m, X, is_reg ? y_reg : y_cls, n_rows);

    // Geurts is guaranteed bit-exact CPU == CUDA.
    if (split_rule == Falcata::kRangerSplitGeurts) {
      AssertSameTreesBitwise(*cpu_m, *gpu_m);
    } else {
      // Also exercise weighted split_select_weights + always_split_vars + AIR mode on CUDA, verifying determinism and
      // that globally constant/all-NaN features (0, 1) are never selected.
      RangerParams p_air = p;
      p_air.importance_mode = Falcata::kRangerImpImpurityCorrected;
      RangerFitInput in_w = in;
      in_w.always_split_vars = always_vars;
      in_w.n_always_split = 2;
      in_w.split_select_weights = split_w.data();
      auto gpu_air1 = FitRangerForestCUDA(in_w, p_air);
      auto gpu_air2 = FitRangerForestCUDA(in_w, p_air);
      AssertSameTreesBitwise(*gpu_air1, *gpu_air2);
      for (const auto& t : gpu_air1->trees) {
        for (int32_t sf : t.split_feature) {
          EXPECT_NE(sf, 0);
          EXPECT_NE(sf, 1);
        }
      }
    }
  }

  // Exercise GeurtsCandidateKernel (>8192 rows) with many constant columns and large mtry: CPU == CUDA must be
  // bit-identical and race-free across warps.
  {
    const int32_t n_large = 10000;
    const int32_t p_large = 64;
    std::vector<float> Xl, ycl, yrl;
    BuildWideOneHotData(n_large, p_large, 31415ULL, &Xl, &ycl, &yrl);
    // Make half of the columns globally constant so many pre-scored candidates in GeurtsCandidateKernel have varies==0.
    for (int32_t r = 0; r < n_large; ++r) {
      for (int32_t f = 0; f < 32; ++f) {
        Xl[static_cast<size_t>(r) * static_cast<size_t>(p_large) + static_cast<size_t>(f)] = 0.0f;
      }
    }
    RangerParams pl;
    pl.task_type = kRangerTaskProbability;
    pl.split_rule = Falcata::kRangerSplitGeurts;
    pl.sklearn_rules = 1;
    pl.num_trees = 3;
    pl.mtry = 32;
    pl.min_node_size = 2;
    pl.max_depth = 6;
    pl.replace = 0;
    pl.sample_fraction = 1.0;
    pl.seed = 2026u;
    pl.num_threads = 4;

    RangerFitInput inl;
    inl.x = Xl.data();
    inl.y = ycl.data();
    inl.n_rows = n_large;
    inl.n_features = p_large;
    inl.num_classes = 3;

    auto cpu_l = FitRangerForestCPU(inl, pl);
    auto gpu_l = FitRangerForestCUDA(inl, pl);
    AssertSameTreesBitwise(*cpu_l, *gpu_l);
  }
}
#endif

#ifdef USE_CUDA
TEST(RangerSmallSubtreeCUDA, BoundariesClassWeightsMissingAndDeterminism) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // Exercise warp-32 (n <= 32), warp-64 (33 <= n <= 64), and large->small handoff (n > 64)
  // across regression, multiclass (C <= 8 fast path & C > 8 tiled path), binary Hellinger,
  // Poisson regression, binary indicator + continuous + NaN features, and rules="sklearn" vs "ranger".
  for (int32_t n_rows : {16, 32, 33, 64, 65, 300}) {
    const int32_t n_feats = 10;
    std::mt19937_64 rng(1355ULL + static_cast<uint64_t>(n_rows));
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats));
    std::vector<float> y_reg(static_cast<size_t>(n_rows));
    std::vector<float> y_pois(static_cast<size_t>(n_rows));
    std::vector<float> y_bin(static_cast<size_t>(n_rows));
    std::vector<float> y_mc7(static_cast<size_t>(n_rows));
    std::vector<float> y_mc12(static_cast<size_t>(n_rows));
    for (int32_t r = 0; r < n_rows; ++r) {
      for (int32_t f = 0; f < 4; ++f) {
        X[static_cast<size_t>(r) * n_feats + f] = (norm(rng) > 0.0f) ? 1.0f : 0.0f;  // binary indicator cols
      }
      for (int32_t f = 4; f < n_feats; ++f) {
        X[static_cast<size_t>(r) * n_feats + f] = norm(rng);
      }
      if (r % 13 == 0) {
        X[static_cast<size_t>(r) * n_feats + (r % n_feats)] = std::numeric_limits<float>::quiet_NaN();
      }
      const float sig = 1.5f * X[static_cast<size_t>(r) * n_feats + 0] -
                        0.8f * (std::isnan(X[static_cast<size_t>(r) * n_feats + 4]) ? 0.0f : X[static_cast<size_t>(r) * n_feats + 4]) +
                        0.5f * (std::isnan(X[static_cast<size_t>(r) * n_feats + 5]) ? 0.0f : X[static_cast<size_t>(r) * n_feats + 5]);
      y_reg[static_cast<size_t>(r)] = sig;
      y_pois[static_cast<size_t>(r)] = std::max(0.0f, sig + 4.0f);
      y_bin[static_cast<size_t>(r)] = (sig > 0.0f) ? 1.0f : 0.0f;
      y_mc7[static_cast<size_t>(r)] = static_cast<float>(r % 7);
      y_mc12[static_cast<size_t>(r)] = static_cast<float>(r % 12);
    }

    // 1. Regression (variance, sklearn_rules=1): exact CPU vs CUDA parity & CUDA determinism.
    {
      RangerParams p;
      p.task_type = kRangerTaskRegression;
      p.split_rule = kRangerSplitVariance;
      p.num_trees = 6;
      p.mtry = 4;
      p.min_node_size = 2;
      p.min_bucket = 1;
      p.sklearn_rules = 1;
      p.importance_mode = Falcata::kRangerImpImpurity;
      p.seed = 42u;
      p.num_threads = 2;
      RangerFitInput in;
      in.x = X.data();
      in.y = y_reg.data();
      in.n_rows = n_rows;
      in.n_features = n_feats;
      in.num_classes = 1;
      auto m_cpu = FitRangerForestCPU(in, p);
      auto m_gpu1 = FitRangerForestCUDA(in, p);
      auto m_gpu2 = FitRangerForestCUDA(in, p);
      std::vector<double> pc(static_cast<size_t>(n_rows)), pg1(static_cast<size_t>(n_rows)), pg2(static_cast<size_t>(n_rows));
      m_cpu->Predict(X.data(), n_rows, kRangerSENone, 2, pc.data(), nullptr);
      m_gpu1->Predict(X.data(), n_rows, kRangerSENone, 2, pg1.data(), nullptr);
      m_gpu2->Predict(X.data(), n_rows, kRangerSENone, 2, pg2.data(), nullptr);
      EXPECT_EQ(pg1, pg2) << "n_rows=" << n_rows;
      for (int32_t r = 0; r < n_rows; ++r) {
        EXPECT_NEAR(pc[static_cast<size_t>(r)], pg1[static_cast<size_t>(r)], 1e-4)
            << "reg parity n_rows=" << n_rows << " r=" << r;
      }
      for (int32_t f = 0; f < n_feats; ++f) {
        EXPECT_TRUE(std::isfinite(m_gpu1->importance_normalized[static_cast<size_t>(f)]));
        EXPECT_NEAR(m_cpu->importance_normalized[static_cast<size_t>(f)],
                    m_gpu1->importance_normalized[static_cast<size_t>(f)], 1e-4);
      }
    }

    // 2. Multiclass C=7 (fast path <= 8) and C=12 (tiled path > 8) with sklearn_rules=1.
    for (int32_t nc : {7, 12}) {
      RangerParams p;
      p.task_type = kRangerTaskProbability;
      p.split_rule = kRangerSplitGini;
      p.num_trees = 4;
      p.mtry = 4;
      p.min_node_size = 2;
      p.min_bucket = 1;
      p.sklearn_rules = 1;
      p.seed = 99u;
      p.num_threads = 2;
      RangerFitInput in;
      in.x = X.data();
      in.y = (nc == 7) ? y_mc7.data() : y_mc12.data();
      in.n_rows = n_rows;
      in.n_features = n_feats;
      in.num_classes = nc;
      auto m_gpu = FitRangerForestCUDA(in, p);
      std::vector<double> probs(static_cast<size_t>(n_rows) * static_cast<size_t>(nc));
      m_gpu->Predict(X.data(), n_rows, kRangerSENone, 2, probs.data(), nullptr);
      for (int32_t r = 0; r < n_rows; ++r) {
        double s = 0.0;
        for (int32_t c = 0; c < nc; ++c) {
          const double v = probs[static_cast<size_t>(r) * nc + c];
          EXPECT_TRUE(std::isfinite(v) && v >= -1e-12 && v <= 1.0 + 1e-12);
          s += v;
        }
        EXPECT_NEAR(s, 1.0, 1e-9);
      }
    }

    // 3. Binary Hellinger & Poisson regression under rules="ranger".
    {
      RangerParams ph;
      ph.task_type = kRangerTaskProbability;
      ph.split_rule = Falcata::kRangerSplitHellinger;
      ph.num_trees = 4;
      ph.mtry = 4;
      ph.min_node_size = 2;
      ph.seed = 17u;
      ph.num_threads = 2;
      RangerFitInput in_hellinger;
      in_hellinger.x = X.data();
      in_hellinger.y = y_bin.data();
      in_hellinger.n_rows = n_rows;
      in_hellinger.n_features = n_feats;
      in_hellinger.num_classes = 2;
      auto mh = FitRangerForestCUDA(in_hellinger, ph);
      std::vector<double> pr(static_cast<size_t>(n_rows) * 2);
      mh->Predict(X.data(), n_rows, kRangerSENone, 2, pr.data(), nullptr);
      for (double v : pr) EXPECT_TRUE(std::isfinite(v) && v >= 0.0 && v <= 1.0);

      RangerParams pp;
      pp.task_type = kRangerTaskRegression;
      pp.split_rule = Falcata::kRangerSplitPoisson;
      pp.num_trees = 4;
      pp.mtry = 4;
      pp.min_node_size = 2;
      pp.seed = 18u;
      pp.num_threads = 2;
      RangerFitInput inp;
      inp.x = X.data();
      inp.y = y_pois.data();
      inp.n_rows = n_rows;
      inp.n_features = n_feats;
      inp.num_classes = 1;
      auto mp = FitRangerForestCUDA(inp, pp);
      std::vector<double> prp(static_cast<size_t>(n_rows));
      mp->Predict(X.data(), n_rows, kRangerSENone, 2, prp.data(), nullptr);
      for (double v : prp) EXPECT_TRUE(std::isfinite(v) && v >= 0.0);
    }
  }

  // 4. Tiny class weights (1e-13), zero class weight under rules="ranger" + extratrees,
  //    and min_weight_fraction > 0 (device-side root min_weight kernel).
  {
    const int32_t n_rows = 48;
    const int32_t n_feats = 4;
    std::mt19937_64 rng(2026ULL);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> X(static_cast<size_t>(n_rows) * n_feats);
    std::vector<float> y2(static_cast<size_t>(n_rows));
    std::vector<float> y3(static_cast<size_t>(n_rows));
    for (int32_t r = 0; r < n_rows; ++r) {
      for (int32_t f = 0; f < n_feats; ++f) X[static_cast<size_t>(r) * n_feats + f] = norm(rng);
      y2[static_cast<size_t>(r)] = (X[static_cast<size_t>(r) * n_feats + 0] > 0.0f) ? 1.0f : 0.0f;
      y3[static_cast<size_t>(r)] = static_cast<float>(r % 3);
    }

    // Tiny uniform class weights {1e-13, 1e-13} must produce identical trees to {1.0, 1.0}.
    const double cw_tiny[2] = {1e-13, 1e-13};
    const double cw_unit[2] = {1.0, 1.0};
    RangerParams p_tiny;
    p_tiny.task_type = kRangerTaskProbability;
    p_tiny.split_rule = kRangerSplitGini;
    p_tiny.num_trees = 4;
    p_tiny.mtry = 4;
    p_tiny.min_node_size = 2;
    p_tiny.min_bucket = 1;
    p_tiny.min_weight_fraction = 0.1;
    p_tiny.replace = 0;
    p_tiny.sample_fraction = 1.0;
    p_tiny.sklearn_rules = 1;
    p_tiny.seed = 55u;
    RangerFitInput in_tiny;
    in_tiny.x = X.data();
    in_tiny.y = y2.data();
    in_tiny.n_rows = n_rows;
    in_tiny.n_features = n_feats;
    in_tiny.num_classes = 2;
    in_tiny.class_weights = cw_tiny;
    auto m_tiny = FitRangerForestCUDA(in_tiny, p_tiny);
    in_tiny.class_weights = cw_unit;
    auto m_unit = FitRangerForestCUDA(in_tiny, p_tiny);
    std::vector<double> pt(static_cast<size_t>(n_rows) * 2), pu(static_cast<size_t>(n_rows) * 2);
    m_tiny->Predict(X.data(), n_rows, kRangerSENone, 2, pt.data(), nullptr);
    m_unit->Predict(X.data(), n_rows, kRangerSENone, 2, pu.data(), nullptr);
    for (size_t i = 0; i < pt.size(); ++i) {
      EXPECT_NEAR(pt[i], pu[i], 1e-12) << "tiny class weight mismatch at " << i;
    }

    // Zero weight for class 2 under rules="ranger" + extratrees: class 2 prob must be 0 and no NaN.
    const double cw_zero[3] = {1.0, 1.0, 0.0};
    RangerParams p_zero;
    p_zero.task_type = kRangerTaskProbability;
    p_zero.split_rule = Falcata::kRangerSplitExtraTrees;
    p_zero.num_trees = 4;
    p_zero.mtry = 4;
    p_zero.min_node_size = 2;
    p_zero.replace = 0;
    p_zero.sample_fraction = 1.0;
    p_zero.sklearn_rules = 0;
    p_zero.seed = 77u;
    RangerFitInput in_zero;
    in_zero.x = X.data();
    in_zero.y = y3.data();
    in_zero.n_rows = n_rows;
    in_zero.n_features = n_feats;
    in_zero.num_classes = 3;
    in_zero.class_weights = cw_zero;
    auto m_zero = FitRangerForestCUDA(in_zero, p_zero);
    std::vector<double> pz(static_cast<size_t>(n_rows) * 3);
    m_zero->Predict(X.data(), n_rows, kRangerSENone, 2, pz.data(), nullptr);
    for (int32_t r = 0; r < n_rows; ++r) {
      EXPECT_DOUBLE_EQ(pz[static_cast<size_t>(r) * 3 + 2], 0.0);
      EXPECT_NEAR(pz[static_cast<size_t>(r) * 3 + 0] + pz[static_cast<size_t>(r) * 3 + 1], 1.0, 1e-12);
    }

    // Extreme class-weight ratio {1.0, 1e-17} where class 1 is only on missing values:
    // direct miss_w summation must still separate present vs missing without cancellation.
    {
      const float nan_f = std::numeric_limits<float>::quiet_NaN();
      const std::vector<float> X_ext = {1.0f, 1.0f, 1.0f, 1.0f, nan_f, nan_f, nan_f, nan_f};
      const std::vector<float> y_ext = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
      const double cw_ext[2] = {1.0, 1e-17};
      RangerParams p_ext;
      p_ext.task_type = kRangerTaskProbability;
      p_ext.split_rule = kRangerSplitGini;
      p_ext.num_trees = 1;
      p_ext.mtry = 1;
      p_ext.min_node_size = 2;
      p_ext.min_bucket = 1;
      p_ext.replace = 0;
      p_ext.sample_fraction = 1.0;
      p_ext.sklearn_rules = 1;
      p_ext.seed = 1u;
      RangerFitInput in_ext;
      in_ext.x = X_ext.data();
      in_ext.y = y_ext.data();
      in_ext.n_rows = 8;
      in_ext.n_features = 1;
      in_ext.num_classes = 2;
      in_ext.class_weights = cw_ext;
      auto m_ext_cpu = FitRangerForestCPU(in_ext, p_ext);
      auto m_ext_gpu = FitRangerForestCUDA(in_ext, p_ext);
      std::vector<double> p_cpu(16), p_gpu(16);
      m_ext_cpu->Predict(X_ext.data(), 8, kRangerSENone, 1, p_cpu.data(), nullptr);
      m_ext_gpu->Predict(X_ext.data(), 8, kRangerSENone, 1, p_gpu.data(), nullptr);
      for (int32_t r = 0; r < 4; ++r) {
        EXPECT_DOUBLE_EQ(p_gpu[static_cast<size_t>(r) * 2 + 0], 1.0);
        EXPECT_DOUBLE_EQ(p_gpu[static_cast<size_t>(r) * 2 + 1], 0.0);
      }
      for (int32_t r = 4; r < 8; ++r) {
        EXPECT_DOUBLE_EQ(p_gpu[static_cast<size_t>(r) * 2 + 0], 0.0);
        EXPECT_DOUBLE_EQ(p_gpu[static_cast<size_t>(r) * 2 + 1], 1.0);
      }
      EXPECT_EQ(p_cpu, p_gpu);
    }
  }
}
#endif
