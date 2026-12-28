/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../../src/treelearner/col_sampler.hpp"

using Falcata::ColSampler;
using Falcata::Config;
using Falcata::Dataset;
using Falcata::Tree;

namespace {

DatasetHandle MakeNumericDataset(int nrow, int ncol, bool with_constant_cols, bool sparse_zeros, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> mat(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0);
  for (int r = 0; r < nrow; ++r) {
    for (int c = 0; c < ncol; ++c) {
      if (with_constant_cols && (c == 0 || c == 5)) {
        mat[static_cast<size_t>(r) * ncol + c] = 0.0;
      } else if (!sparse_zeros || u01(rng) < 0.15) {
        mat[static_cast<size_t>(r) * ncol + c] = normal(rng);
      }
    }
  }
  DatasetHandle ds = nullptr;
  const int rc = FLC_DatasetCreateFromMat(
      mat.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, "verbose=-1 min_data_in_bin=1", nullptr, &ds);
  EXPECT_EQ(0, rc);
  return ds;
}

void AssertNodeListMatchesMaskAndTree(const ColSampler& sampler,
                                      const std::vector<int>& feat_list,
                                      const std::vector<int8_t>& feat_mask,
                                      int num_inner) {
  const auto& bytree = sampler.is_feature_used_bytree();
  ASSERT_EQ(static_cast<size_t>(num_inner), bytree.size());
  ASSERT_EQ(static_cast<size_t>(num_inner), feat_mask.size());
  std::vector<int> from_mask;
  for (int f = 0; f < num_inner; ++f) {
    if (feat_mask[static_cast<size_t>(f)]) {
      from_mask.push_back(f);
      EXPECT_EQ(1, bytree[static_cast<size_t>(f)]) << "Node selected inner feature " << f << " outside tree sample";
    }
  }
  EXPECT_EQ(from_mask, feat_list);
}

}  // namespace

TEST(ColSamplerTest, CustomNodeSamplingStaysWithinTreeSample) {
  DatasetHandle ds_handle = MakeNumericDataset(300, 30, /*with_constant_cols=*/true, /*sparse_zeros=*/false, 42);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  const int n_total = ds->num_total_features();
  const int n_inner = ds->num_features();
  ASSERT_EQ(30, n_total);
  ASSERT_LT(n_inner, n_total);  // constant columns 0 and 5 dropped

  Tree dummy_tree(8, false, false);

  auto check_config = [&](const Config& cfg, const std::vector<int>& expected_always_raw,
                          const std::set<int>& zero_blocked_raw) {
    ColSampler s_list(&cfg);
    ColSampler s_mask(&cfg);
    s_list.SetTrainingData(ds);
    s_mask.SetTrainingData(ds);

    for (int t = 0; t < 25; ++t) {
      s_list.ResetByTree();
      s_mask.ResetByTree();
      EXPECT_EQ(s_list.is_feature_used_bytree(), s_mask.is_feature_used_bytree());
      EXPECT_EQ(s_list.used_feature_indices(), s_mask.used_feature_indices());

      const auto& bytree = s_list.is_feature_used_bytree();
      for (int raw : expected_always_raw) {
        const int inner = ds->InnerFeatureIndex(raw);
        if (inner >= 0) {
          EXPECT_EQ(1, bytree[static_cast<size_t>(inner)])
              << "always_split raw feature " << raw << " missing from tree mask";
        }
      }
      for (int raw : zero_blocked_raw) {
        const int inner = ds->InnerFeatureIndex(raw);
        if (inner >= 0) {
          EXPECT_EQ(0, bytree[static_cast<size_t>(inner)])
              << "zero-weight raw feature " << raw << " leaked into tree mask";
        }
      }

      for (int node = 0; node < 6; ++node) {
        std::vector<int> list;
        std::vector<int8_t> mask_from_list;
        s_list.GetByNodeFeatureList(&dummy_tree, 0, &list, &mask_from_list);
        std::vector<int8_t> mask_scratch;
        const std::vector<int8_t>& mask = s_mask.GetByNode(&dummy_tree, 0, &mask_scratch);
        EXPECT_EQ(mask_from_list, mask);
        AssertNodeListMatchesMaskAndTree(s_list, list, mask, n_inner);

        for (int raw : expected_always_raw) {
          const int inner = ds->InnerFeatureIndex(raw);
          if (inner >= 0) {
            EXPECT_EQ(1, mask[static_cast<size_t>(inner)])
                << "always_split raw feature " << raw << " missing from node sample";
          }
        }
        for (int raw : zero_blocked_raw) {
          const int inner = ds->InnerFeatureIndex(raw);
          if (inner >= 0) {
            EXPECT_EQ(0, mask[static_cast<size_t>(inner)])
                << "zero-weight raw feature " << raw << " leaked into node sample";
          }
        }
      }
    }
  };

  // 1. split_select_weights with zero-weight features + feature_fraction < 1
  {
    Config cfg;
    cfg.feature_fraction = 0.25;
    cfg.feature_fraction_bynode = 0.4;
    cfg.feature_fraction_seed = 7;
    cfg.split_select_weights.assign(n_total, 1.0);
    std::set<int> blocked;
    for (int f = 10; f < 20; ++f) {
      cfg.split_select_weights[f] = 0.0;
      blocked.insert(f);
    }
    check_config(cfg, {}, blocked);
  }

  // 2. always_split_variables (including dropped col 0, duplicate 1, out-of-range 99) + feature_fraction < 1
  {
    Config cfg;
    cfg.feature_fraction = 0.2;
    cfg.feature_fraction_bynode = 0.4;
    cfg.feature_fraction_seed = 11;
    cfg.always_split_variables = {0, 1, 1, 2, 99};
    check_config(cfg, {1, 2}, {});
  }

  // 3. always_split_variables with zero split_select_weights on the always-split feature
  {
    Config cfg;
    cfg.feature_fraction = 0.2;
    cfg.feature_fraction_bynode = 0.4;
    cfg.feature_fraction_seed = 13;
    cfg.split_select_weights.assign(n_total, 1.0);
    cfg.split_select_weights[1] = 0.0;
    cfg.split_select_weights[3] = 0.0;
    cfg.always_split_variables = {1};
    check_config(cfg, {1}, {3});
  }

  // 4. feature_groups + feature_group_weights + split_select_weights + always_split_variables
  {
    Config cfg;
    cfg.feature_fraction = 0.3;
    cfg.feature_fraction_bynode = 0.4;
    cfg.feature_fraction_seed = 17;
    cfg.feature_groups.resize(n_total);
    for (int f = 0; f < n_total; ++f) cfg.feature_groups[f] = f % 3;
    cfg.feature_group_weights = {3.0, 1.0, 0.5};
    cfg.split_select_weights.assign(n_total, 1.0);
    cfg.split_select_weights[4] = 0.0;
    cfg.always_split_variables = {2};
    check_config(cfg, {2}, {4});
  }

  // 5. All-zero split_select_weights (no always_split -> empty trees & nodes)
  {
    Config cfg;
    cfg.feature_fraction = 0.2;
    cfg.feature_fraction_bynode = 0.4;
    cfg.split_select_weights.assign(n_total, 0.0);
    std::set<int> all_raw;
    for (int f = 0; f < n_total; ++f) all_raw.insert(f);
    check_config(cfg, {}, all_raw);
  }

  // 6. All features in always_split_variables (empty sample_pool_raw_)
  {
    Config cfg;
    cfg.feature_fraction = 0.2;
    cfg.feature_fraction_bynode = 0.4;
    for (int f = 0; f < n_total; ++f) cfg.always_split_variables.push_back(f);
    check_config(cfg, cfg.always_split_variables, {});
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, WeightedTreeSamplingRespectsWeights) {
  DatasetHandle ds_handle = MakeNumericDataset(100, 20, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 99);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);

  Config cfg;
  cfg.feature_fraction = 0.25;  // 5 features per tree
  cfg.feature_fraction_bynode = 1.0;
  cfg.feature_fraction_seed = 123;
  cfg.split_select_weights.assign(20, 1.0);
  for (int f = 0; f < 5; ++f) cfg.split_select_weights[f] = 50.0;
  for (int f = 15; f < 20; ++f) cfg.split_select_weights[f] = 0.0;

  ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds);

  std::vector<int> counts(20, 0);
  for (int t = 0; t < 200; ++t) {
    sampler.ResetByTree();
    const auto& mask = sampler.is_feature_used_bytree();
    for (int raw = 0; raw < 20; ++raw) {
      const int inner = ds->InnerFeatureIndex(raw);
      if (mask[static_cast<size_t>(inner)]) ++counts[raw];
    }
  }
  int heavy_sum = 0, light_sum = 0, zero_sum = 0;
  for (int f = 0; f < 5; ++f) heavy_sum += counts[f];
  for (int f = 5; f < 15; ++f) light_sum += counts[f];
  for (int f = 15; f < 20; ++f) zero_sum += counts[f];

  EXPECT_EQ(0, zero_sum);
  EXPECT_GT(heavy_sum, light_sum * 3);
  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, PeekNextByTreeAndSetByTreeSampleParity) {
  DatasetHandle ds_handle = MakeNumericDataset(150, 24, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 55);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  Tree dummy_tree(4, false, false);

  Config cfg;
  cfg.feature_fraction = 0.25;
  cfg.feature_fraction_bynode = 0.4;
  cfg.feature_fraction_seed = 77;
  cfg.split_select_weights.assign(24, 1.0);
  cfg.split_select_weights[0] = 5.0;
  cfg.split_select_weights[23] = 0.0;
  cfg.always_split_variables = {1};
  cfg.feature_groups.resize(24);
  for (int f = 0; f < 24; ++f) cfg.feature_groups[f] = f / 12;

  ColSampler s_direct(&cfg);
  ColSampler s_peek(&cfg);
  ColSampler s_installed(&cfg);
  s_direct.SetTrainingData(ds);
  s_peek.SetTrainingData(ds);
  s_installed.SetTrainingData(ds);

  for (int t = 0; t < 15; ++t) {
    std::vector<int8_t> peeked_mask;
    ASSERT_TRUE(s_peek.PeekNextByTree(&peeked_mask));
    s_direct.ResetByTree();
    s_peek.ResetByTree();
    EXPECT_EQ(s_direct.is_feature_used_bytree(), peeked_mask);
    EXPECT_EQ(s_direct.is_feature_used_bytree(), s_peek.is_feature_used_bytree());
    EXPECT_EQ(s_direct.used_feature_indices(), s_peek.used_feature_indices());

    s_installed.SetByTreeSample(s_direct.used_feature_indices());
    EXPECT_EQ(s_direct.is_feature_used_bytree(), s_installed.is_feature_used_bytree());

    for (int node = 0; node < 4; ++node) {
      std::vector<int> l_direct, l_peek, l_inst;
      s_direct.GetByNodeFeatureList(&dummy_tree, 0, &l_direct);
      s_peek.GetByNodeFeatureList(&dummy_tree, 0, &l_peek);
      s_installed.GetByNodeFeatureList(&dummy_tree, 0, &l_inst);
      EXPECT_EQ(l_direct, l_peek);
      for (int inner : l_inst) {
        EXPECT_EQ(1, s_installed.is_feature_used_bytree()[static_cast<size_t>(inner)]);
      }
    }
  }

  // SetByTreeSample with an external sample omitting always_split_variables must still keep it in the tree mask.
  s_installed.SetByTreeSample({3, 4, 5});
  const int always_inner = ds->InnerFeatureIndex(1);
  EXPECT_EQ(1, s_installed.is_feature_used_bytree()[static_cast<size_t>(always_inner)]);
  std::vector<int> list_after;
  s_installed.GetByNodeFeatureList(&dummy_tree, 0, &list_after);
  EXPECT_NE(list_after.end(), std::find(list_after.begin(), list_after.end(), always_inner));
  for (int inner : list_after) {
    EXPECT_EQ(1, s_installed.is_feature_used_bytree()[static_cast<size_t>(inner)]);
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, SetConfigAndAllowedFeaturesTransitions) {
  DatasetHandle ds_handle = MakeNumericDataset(150, 20, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 88);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  Tree dummy_tree(4, false, false);

  Config cfg;
  cfg.feature_fraction = 1.0;
  cfg.feature_fraction_bynode = 0.4;
  cfg.split_select_weights.assign(20, 1.0);
  cfg.always_split_variables = {0, 1};

  ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds);
  sampler.ResetByTree();
  EXPECT_FALSE(sampler.need_reset_bytree());

  // Lower feature_fraction via SetConfig (simulating Booster.reset_parameter)
  cfg.feature_fraction = 0.25;
  sampler.SetConfig(&cfg);
  EXPECT_TRUE(sampler.need_reset_bytree());
  sampler.ResetByTree();
  std::vector<int> list;
  std::vector<int8_t> mask;
  sampler.GetByNodeFeatureList(&dummy_tree, 0, &list, &mask);
  AssertNodeListMatchesMaskAndTree(sampler, list, mask, ds->num_features());
  EXPECT_EQ(1, mask[static_cast<size_t>(ds->InnerFeatureIndex(0))]);
  EXPECT_EQ(1, mask[static_cast<size_t>(ds->InnerFeatureIndex(1))]);

  // Restrict allowed features so raw feature 0 is disallowed (member feature mask)
  std::vector<uint8_t> allowed(20, 1);
  allowed[0] = 0;
  sampler.SetAllowedFeatures(allowed);
  sampler.ResetByTree();
  sampler.GetByNodeFeatureList(&dummy_tree, 0, &list, &mask);
  AssertNodeListMatchesMaskAndTree(sampler, list, mask, ds->num_features());
  EXPECT_EQ(0, sampler.is_feature_used_bytree()[static_cast<size_t>(ds->InnerFeatureIndex(0))]);
  EXPECT_EQ(0, mask[static_cast<size_t>(ds->InnerFeatureIndex(0))]);
  EXPECT_EQ(1, mask[static_cast<size_t>(ds->InnerFeatureIndex(1))]);

  // Restore feature_fraction = 1.0
  cfg.feature_fraction = 1.0;
  sampler.SetConfig(&cfg);
  sampler.ResetByTree();
  EXPECT_FALSE(sampler.need_reset_bytree());
  sampler.GetByNodeFeatureList(&dummy_tree, 0, &list, &mask);
  AssertNodeListMatchesMaskAndTree(sampler, list, mask, ds->num_features());
  EXPECT_EQ(0, mask[static_cast<size_t>(ds->InnerFeatureIndex(0))]);
  EXPECT_EQ(1, mask[static_cast<size_t>(ds->InnerFeatureIndex(1))]);

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, EndToEndSparseColWiseMatchesRowWise) {
  const int nrow = 600;
  const int ncol = 30;
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(nrow) * ncol, 0.0);
  std::vector<float> y(nrow, 0.0f);
  for (int r = 0; r < nrow; ++r) {
    for (int c = 0; c < ncol; ++c) {
      if (u01(rng) < 0.15) {
        X[static_cast<size_t>(r) * ncol + c] = normal(rng);
      }
    }
    y[r] = static_cast<float>(3.0 * X[static_cast<size_t>(r) * ncol + 0] +
                              X[static_cast<size_t>(r) * ncol + 1] + 0.1 * normal(rng));
  }

  std::string ones;
  for (int c = 0; c < ncol; ++c) {
    if (c > 0) ones += ",";
    ones += "1.0";
  }
  std::string groups;
  for (int c = 0; c < ncol; ++c) {
    if (c > 0) groups += ",";
    groups += (c < 15 ? "0" : "1");
  }

  const std::vector<std::string> extras = {
      "split_select_weights=" + ones,
      "always_split_variables=0",
      "feature_groups=" + groups,
  };

  for (const std::string& extra : extras) {
    for (bool do_reset : {false, true}) {
      const std::string base =
          "objective=regression device_type=cpu num_threads=1 verbose=-1 seed=1 "
          "num_leaves=7 boost_from_average=false lambda_l1=0 lambda_l2=0 "
          "feature_fraction=" +
          std::string(do_reset ? "1.0" : "0.2") + " feature_fraction_bynode=0.4 " + extra;
      const std::string p_col = base + " force_col_wise=true";
      const std::string p_row = base + " force_row_wise=true";

      DatasetHandle d_col = nullptr, d_row = nullptr;
      ASSERT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, p_col.c_str(), nullptr, &d_col));
      ASSERT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, p_row.c_str(), nullptr, &d_row));
      ASSERT_EQ(0, FLC_DatasetSetField(d_col, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));
      ASSERT_EQ(0, FLC_DatasetSetField(d_row, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));

      BoosterHandle b_col = nullptr, b_row = nullptr;
      ASSERT_EQ(0, FLC_BoosterCreate(d_col, p_col.c_str(), &b_col));
      ASSERT_EQ(0, FLC_BoosterCreate(d_row, p_row.c_str(), &b_row));

      for (int iter = 0; iter < 15; ++iter) {
        if (do_reset && iter == 4) {
          ASSERT_EQ(0, FLC_BoosterResetParameter(b_col, "feature_fraction=0.2"));
          ASSERT_EQ(0, FLC_BoosterResetParameter(b_row, "feature_fraction=0.2"));
        }
        int fin_col = 0, fin_row = 0;
        ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_col, &fin_col));
        ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_row, &fin_row));
        EXPECT_EQ(fin_col, fin_row);
        if (fin_col) break;
      }

      int64_t out_len_col = 0, out_len_row = 0;
      std::vector<double> pred_col(nrow), pred_row(nrow);
      ASSERT_EQ(0, FLC_BoosterPredictForMat(b_col, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                            C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=1",
                                            &out_len_col, pred_col.data()));
      ASSERT_EQ(0, FLC_BoosterPredictForMat(b_row, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                            C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=1",
                                            &out_len_row, pred_row.data()));
      ASSERT_EQ(nrow, out_len_col);
      ASSERT_EQ(nrow, out_len_row);
      for (int r = 0; r < nrow; ++r) {
        EXPECT_NEAR(pred_col[r], pred_row[r], 1e-8) << "Mismatch for " << extra << " reset=" << do_reset;
      }

      EXPECT_EQ(0, FLC_BoosterFree(b_col));
      EXPECT_EQ(0, FLC_BoosterFree(b_row));
      EXPECT_EQ(0, FLC_DatasetFree(d_col));
      EXPECT_EQ(0, FLC_DatasetFree(d_row));
    }
  }
}

TEST(ColSamplerTest, FeatureGroupsPreservesSmallGroupPerTree) {
  const int n_total = 208;
  DatasetHandle ds_handle = MakeNumericDataset(80, n_total, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 321);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  Tree dummy_tree(4, false, false);

  Config cfg;
  cfg.feature_fraction = 0.1;
  cfg.feature_fraction_bynode = 0.25;
  cfg.feature_fraction_seed = 42;
  // Group 0: 8 clinical features; Group 1: 200 omics features.
  cfg.feature_groups.assign(n_total, 1);
  for (int f = 0; f < 8; ++f) cfg.feature_groups[f] = 0;

  ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds);

  for (int t = 0; t < 40; ++t) {
    sampler.ResetByTree();
    const auto& bytree = sampler.is_feature_used_bytree();
    int clinical_in_tree = 0;
    int omics_in_tree = 0;
    for (int f = 0; f < 8; ++f) {
      clinical_in_tree += bytree[static_cast<size_t>(ds->InnerFeatureIndex(f))];
    }
    for (int f = 8; f < n_total; ++f) {
      omics_in_tree += bytree[static_cast<size_t>(ds->InnerFeatureIndex(f))];
    }
    EXPECT_GE(clinical_in_tree, 1) << "Clinical group dropped on tree " << t;
    EXPECT_EQ(20, omics_in_tree);

    std::vector<int> list;
    std::vector<int8_t> mask;
    sampler.GetByNodeFeatureList(&dummy_tree, 0, &list, &mask);
    AssertNodeListMatchesMaskAndTree(sampler, list, mask, ds->num_features());
    int clinical_in_node = 0;
    for (int f = 0; f < 8; ++f) {
      clinical_in_node += mask[static_cast<size_t>(ds->InnerFeatureIndex(f))];
    }
    EXPECT_GE(clinical_in_node, 1) << "Clinical group dropped at node on tree " << t;
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, WeightedSamplingWideBeyond15BitPrecision) {
  // Verify p > 32,768 equal-weight features are all reachable (not stuck on 32,768 15-bit CDF positions)
  // and large k (> pos_cnt / 2) uses direct Efraimidis-Spirakis cleanly.
  const int nrow = 20;
  const int ncol = 40000;
  std::vector<float> mat(static_cast<size_t>(nrow) * ncol);
  for (int r = 0; r < nrow; ++r) {
    const float v = static_cast<float>(r);
    for (int c = 0; c < ncol; ++c) {
      mat[static_cast<size_t>(r) * ncol + c] = v;
    }
  }
  DatasetHandle ds_handle = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(mat.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                        "verbose=-1 min_data_in_bin=1 min_data_in_leaf=1", nullptr, &ds_handle));
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  ASSERT_EQ(ncol, ds->num_features());

  // 1. Small k (CDF rejection path): across draws, > 32,768 distinct features must be hit.
  {
    Config cfg;
    cfg.feature_fraction = 0.25;  // k = 10,000 <= pos_cnt / 2
    cfg.feature_fraction_bynode = 1.0;
    cfg.feature_fraction_seed = 7;
    cfg.split_select_weights.assign(ncol, 1.0);
    ColSampler sampler(&cfg);
    sampler.SetTrainingData(ds);

    std::vector<uint8_t> seen(ncol, 0);
    for (int t = 0; t < 15; ++t) {
      sampler.ResetByTree();
      EXPECT_EQ(10000u, sampler.used_feature_indices().size());
      for (int vi : sampler.used_feature_indices()) {
        seen[static_cast<size_t>(vi)] = 1;
      }
    }
    int total_seen = 0;
    for (uint8_t s : seen) total_seen += s;
    // With 15-bit NextFloat, at most 32,768 distinct features could EVER be hit; with 30-bit,
    // 1 - (0.75)^15 = 98.7% -> ~39,400 distinct features are hit.
    EXPECT_GT(total_seen, 38000);
  }

  // 2. Large k (> pos_cnt / 2, direct Efraimidis-Spirakis path): exact count and zero duplicates.
  {
    Config cfg;
    cfg.feature_fraction = 0.65;  // k = 26,000 > pos_cnt / 2
    cfg.feature_fraction_bynode = 1.0;
    cfg.feature_fraction_seed = 9;
    cfg.split_select_weights.assign(ncol, 1.0);
    cfg.split_select_weights[0] = 0.0;
    ColSampler sampler(&cfg);
    sampler.SetTrainingData(ds);
    sampler.ResetByTree();
    // 39,999 positive-weight features * 0.65 = 25,999.35 -> rounds to 25,999.
    EXPECT_EQ(25999u, sampler.used_feature_indices().size());
    EXPECT_EQ(0, sampler.is_feature_used_bytree()[static_cast<size_t>(ds->InnerFeatureIndex(0))]);
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, GroupedUniformSamplingIsDecorrelated) {
  // With feature_groups=[0,0,1,1] and feature_fraction=0.5, each group draws 1 of 2 features.
  // Decorrelated high-word draws must reach all 4 features across trees (not alternate into the same pair).
  DatasetHandle ds_handle = MakeNumericDataset(60, 4, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 11);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);

  Config cfg;
  cfg.feature_fraction = 0.5;
  cfg.feature_fraction_bynode = 1.0;
  cfg.feature_groups = {0, 0, 1, 1};

  ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds);

  std::vector<int> counts(4, 0);
  for (int t = 0; t < 100; ++t) {
    sampler.ResetByTree();
    const auto& mask = sampler.is_feature_used_bytree();
    for (int f = 0; f < 4; ++f) {
      counts[f] += mask[static_cast<size_t>(ds->InnerFeatureIndex(f))];
    }
  }
  for (int f = 0; f < 4; ++f) {
    EXPECT_GT(counts[f], 20) << "Feature " << f << " under-sampled in grouped uniform draw";
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, SparseWeightsDenominatorConsistentAcrossFeatureFraction) {
  // With 100 features, 10 positive weights, and feature_fraction_bynode=0.1,
  // both feature_fraction=1.0 and feature_fraction=0.999 must sample the exact same count (1).
  DatasetHandle ds_handle = MakeNumericDataset(60, 100, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 19);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  Tree dummy_tree(4, false, false);

  std::vector<double> w(100, 0.0);
  for (int f = 0; f < 10; ++f) w[f] = 1.0;

  for (double ff : {1.0, 0.999}) {
    Config cfg;
    cfg.feature_fraction = ff;
    cfg.feature_fraction_bynode = 0.1;
    cfg.feature_fraction_seed = 7;
    cfg.split_select_weights = w;

    ColSampler sampler(&cfg);
    sampler.SetTrainingData(ds);
    sampler.ResetByTree();
    std::vector<int> list;
    sampler.GetByNodeFeatureList(&dummy_tree, 0, &list);
    EXPECT_EQ(1u, list.size()) << "Inconsistent node sample count at feature_fraction=" << ff;
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, ExtremeWeightsDoNotOverflowOrUnderflowCdf) {
  DatasetHandle ds_handle = MakeNumericDataset(60, 4, /*with_constant_cols=*/false, /*sparse_zeros=*/false, 23);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);

  for (double extreme_w : {1e308, 1e-308}) {
    Config cfg;
    cfg.feature_fraction = 0.25;
    cfg.feature_fraction_bynode = 1.0;
    cfg.feature_fraction_seed = 5;
    cfg.split_select_weights.assign(4, extreme_w);

    ColSampler sampler(&cfg);
    sampler.SetTrainingData(ds);
    std::vector<int> counts(4, 0);
    for (int t = 0; t < 120; ++t) {
      sampler.ResetByTree();
      const auto& mask = sampler.is_feature_used_bytree();
      for (int f = 0; f < 4; ++f) {
        counts[f] += mask[static_cast<size_t>(ds->InnerFeatureIndex(f))];
      }
    }
    for (int f = 0; f < 4; ++f) {
      EXPECT_GT(counts[f], 10) << "Feature " << f << " starved at weight=" << extreme_w;
    }
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, GetByNodeKeyedNullMaskMatchesMaskOutput) {
  DatasetHandle ds_handle = MakeNumericDataset(80, 64, /*with_constant_cols=*/true, /*sparse_zeros=*/false, 31);
  ASSERT_NE(nullptr, ds_handle);
  const Dataset* ds = static_cast<const Dataset*>(ds_handle);
  const int n_inner = ds->num_features();

  for (double bytree : {1.0, 0.5}) {
    for (double bylevel : {1.0, 0.5}) {
      Config cfg;
      cfg.feature_fraction = bytree;
      cfg.feature_fraction_bylevel = bylevel;
      cfg.feature_fraction_bynode = 0.25;
      cfg.feature_fraction_seed = 17;

      ColSampler sampler(&cfg);
      sampler.SetTrainingData(ds);
      for (int t = 0; t < 4; ++t) {
        sampler.ResetByTree();
        uint64_t key = ColSampler::MixKey(static_cast<uint64_t>(t) ^ 0x3C6EF372FE94F82BULL);
        for (int depth = 0; depth < 3; ++depth) {
          std::vector<int8_t> mask(static_cast<size_t>(n_inner), 0);
          std::vector<int> list_with_mask;
          std::vector<int> list_null_mask;
          sampler.GetByNodeKeyed(key, mask.data(), &list_with_mask, depth);
          sampler.GetByNodeKeyed(key, nullptr, &list_null_mask, depth);
          EXPECT_EQ(list_with_mask, list_null_mask);
          std::vector<int> from_mask;
          for (int f = 0; f < n_inner; ++f) {
            if (mask[static_cast<size_t>(f)]) {
              from_mask.push_back(f);
            }
          }
          std::vector<int> sorted_list = list_null_mask;
          std::sort(sorted_list.begin(), sorted_list.end());
          EXPECT_EQ(from_mask, sorted_list);
          key = (depth % 2 == 0) ? ColSampler::LeftChildKey(key) : ColSampler::RightChildKey(key);
        }
      }
    }
  }

  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
}

TEST(ColSamplerTest, WideByNodeHistogramsWithCoupledCEGBMatchesDefault) {
  // Regression for #1396: CPU wide_bynode_histograms=true with cegb_penalty_feature_coupled
  // must clear stale cached parent splits on reused leaf indices and match wide=false.
  constexpr int kRows = 240;
  constexpr int kCols = 1050;
  std::mt19937 rng(0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> X(static_cast<size_t>(kRows) * static_cast<size_t>(kCols));
  std::vector<float> y(kRows, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    double acc = normal(rng);
    for (int c = 0; c < kCols; ++c) {
      const float v = static_cast<float>(normal(rng));
      X[static_cast<size_t>(r) * kCols + c] = v;
      if (c < 6) {
        acc += (2.0 - 0.25 * c) * static_cast<double>(v);
      }
    }
    y[r] = static_cast<float>(acc);
  }

  auto make_pen_str = [](double scale, bool asym) {
    std::string s;
    s.reserve(kCols * 6);
    for (int c = 0; c < kCols; ++c) {
      if (c > 0) s.push_back(',');
      if (asym && (c % 3 == 0)) {
        s += "0";
      } else {
        s += std::to_string(scale);
      }
    }
    return s;
  };

  auto train_preds = [&](const std::string& params) {
    DatasetHandle ds = nullptr;
    EXPECT_EQ(0, FLC_DatasetCreateFromMat(
        X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, params.c_str(), nullptr, &ds));
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32));
    BoosterHandle bst = nullptr;
    EXPECT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &bst));
    for (int it = 0; it < 10; ++it) {
      int finished = 0;
      EXPECT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished));
      if (finished) break;
    }
    std::vector<double> preds(kRows, 0.0);
    int64_t out_len = 0;
    EXPECT_EQ(0, FLC_BoosterPredictForMat(
        bst, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
        C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &out_len, preds.data()));
    EXPECT_EQ(kRows, out_len);
    EXPECT_EQ(0, FLC_BoosterFree(bst));
    EXPECT_EQ(0, FLC_DatasetFree(ds));
    return preds;
  };

  struct Case {
    const char* name;
    double pen;
    bool asym;
    double bylevel;
  };
  const Case cases[] = {
      {"negligible", 1e-12, false, 1.0},
      {"moderate", 0.5, false, 1.0},
      {"strong", 5.0, false, 1.0},
      {"asymmetric", 1.5, true, 1.0},
      {"with_bylevel", 5.0, false, 0.5},
  };
  for (const auto& tc : cases) {
    const std::string common =
        "objective=regression device_type=cpu num_leaves=15 min_data_in_leaf=5 "
        "feature_fraction_bynode=0.1 deterministic=true seed=0 num_threads=2 verbose=-1 "
        "feature_fraction_bylevel=" + std::to_string(tc.bylevel) +
        " cegb_penalty_feature_coupled=" + make_pen_str(tc.pen, tc.asym);
    const std::vector<double> p_wide = train_preds(common + " wide_bynode_histograms=true");
    const std::vector<double> p_def = train_preds(common + " wide_bynode_histograms=false");
    double max_diff = 0.0;
    for (int r = 0; r < kRows; ++r) {
      max_diff = std::max(max_diff, std::abs(p_wide[r] - p_def[r]));
    }
    EXPECT_LT(max_diff, 1e-12) << "Case " << tc.name << " diverged: max_diff=" << max_diff;
  }
}
