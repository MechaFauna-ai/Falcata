/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/tree.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_tree.hpp>

#include "../../src/treelearner/col_sampler.hpp"
#include "../../src/treelearner/cuda/cuda_small_tree_batch_grower.hpp"

namespace {

std::unique_ptr<Falcata::Dataset> BuildDatasetFromDense(
    const std::vector<double>& row_major, int num_rows, int num_features, const Falcata::Config& cfg) {
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(num_features));
  std::vector<double*> sample_ptrs(static_cast<size_t>(num_features));
  std::vector<int> sample_cnts(static_cast<size_t>(num_features), num_rows);
  for (int f = 0; f < num_features; ++f) {
    sample_values[static_cast<size_t>(f)].resize(static_cast<size_t>(num_rows));
    for (int r = 0; r < num_rows; ++r) {
      sample_values[static_cast<size_t>(f)][static_cast<size_t>(r)] =
          row_major[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
    }
    sample_ptrs[static_cast<size_t>(f)] = sample_values[static_cast<size_t>(f)].data();
  }
  Falcata::DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::unique_ptr<Falcata::Dataset> ds(loader.ConstructFromSampleData(
      sample_ptrs.data(), nullptr, num_features, sample_cnts.data(),
      static_cast<size_t>(num_rows), static_cast<Falcata::data_size_t>(num_rows),
      static_cast<int64_t>(num_rows), false));
  std::vector<double> row_buf(static_cast<size_t>(num_features));
  for (int r = 0; r < num_rows; ++r) {
    for (int f = 0; f < num_features; ++f) {
      row_buf[static_cast<size_t>(f)] =
          row_major[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
    }
    ds->PushOneRow(0, r, row_buf);
  }
  ds->FinishLoad();
  return ds;
}

std::vector<double> MakeDenseData(int num_rows, int num_features, uint32_t seed,
                                  bool add_nan = false, bool add_cat = false) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  // 3 observed categories -> 4 bins (bin 0 reserved for missing/unseen), so max_cat_to_onehot=4 triggers one-hot!
  std::uniform_int_distribution<int> cat_small(0, 2);
  std::uniform_int_distribution<int> cat_large(0, 11);
  std::vector<double> data(static_cast<size_t>(num_rows) * static_cast<size_t>(num_features));
  for (int r = 0; r < num_rows; ++r) {
    for (int f = 0; f < num_features; ++f) {
      double v = norm_dist(rng);
      if (add_cat && f == 0) {
        v = static_cast<double>(cat_small(rng));
      } else if (add_cat && f == 1 && num_features > 1) {
        v = static_cast<double>(cat_large(rng));
      } else if (add_nan && ud(rng) < 0.12) {
        v = std::numeric_limits<double>::quiet_NaN();
      }
      data[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)] = v;
    }
  }
  return data;
}

}  // namespace

TEST(CUDASmallTreeBatch, EligibilityGuards) {
  Falcata::Config cfg;
  cfg.Set({{"device_type", "cuda"},
           {"boosting", "rf"},
           {"num_leaves", "64"},
           {"feature_fraction_bynode", "0.25"},
           {"bagging_fraction", "0.8"},
           {"bagging_freq", "1"}});
  auto raw = MakeDenseData(120, 20, 101);
  auto ds = BuildDatasetFromDense(raw, 120, 20, cfg);
  Falcata::ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds.get());

  EXPECT_TRUE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &cfg, sampler));

  // Monotone constraints, vector_leaf, oblivious, quantized, extra_trees, fp32, post_prune, shallow full-feat rejected.
  Falcata::Config mono_cfg = cfg;
  mono_cfg.Set({{"monotone_constraints", "1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &mono_cfg, sampler));

  Falcata::Config vl_cfg = cfg;
  vl_cfg.Set({{"tree_mode", "vector_leaf"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &vl_cfg, sampler));

  Falcata::Config obv_cfg = cfg;
  obv_cfg.Set({{"tree_growth", "oblivious"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &obv_cfg, sampler));

  Falcata::Config q_cfg = cfg;
  q_cfg.Set({{"use_quantized_grad", "true"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &q_cfg, sampler));

  Falcata::Config et_cfg = cfg;
  et_cfg.Set({{"extra_trees", "true"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &et_cfg, sampler));

  Falcata::Config fp32_cfg = cfg;
  fp32_cfg.Set({{"cuda_precision", "fp32"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &fp32_cfg, sampler));

  Falcata::Config pp_cfg = cfg;
  pp_cfg.Set({{"post_prune_gamma", "0.5"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &pp_cfg, sampler));

  Falcata::Config shallow_full = cfg;
  shallow_full.Set({{"num_leaves", "31"}, {"feature_fraction_bynode", "1.0"}});
  EXPECT_FALSE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &shallow_full, sampler));
}

TEST(CUDASmallTreeBatch, BatchSizeInvarianceAndCUDATreeOutput) {
  const int n_rows = 200;
  const int n_feat = 40;
  Falcata::Config cfg;
  cfg.Set({{"device_type", "cuda"},
           {"boosting", "rf"},
           {"num_leaves", "128"},
           {"min_data_in_leaf", "1"},
           {"min_sum_hessian_in_leaf", "0.0"},
           {"feature_fraction_bynode", "0.15"},
           {"bagging_fraction", "0.7"},
           {"bagging_freq", "1"},
           {"cuda_plan", "auto,nonquant_deterministic:on"},
           {"seed", "7"}});
  auto raw = MakeDenseData(n_rows, n_feat, 7, /*add_nan=*/true);
  auto ds = BuildDatasetFromDense(raw, n_rows, n_feat, cfg);
  Falcata::ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds.get());
  ASSERT_TRUE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &cfg, sampler));

  std::mt19937 rng(99);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  const int B = 8;
  std::vector<Falcata::score_t> h_g(static_cast<size_t>(B) * n_rows);
  std::vector<Falcata::score_t> h_h(static_cast<size_t>(B) * n_rows);
  for (size_t i = 0; i < h_g.size(); ++i) {
    h_g[i] = static_cast<Falcata::score_t>(norm_dist(rng));
    h_h[i] = (i % 13 == 0) ? static_cast<Falcata::score_t>(0.0f)
                           : static_cast<Falcata::score_t>(0.5f + static_cast<float>(i % 5) * 0.25f);
  }
  Falcata::CUDAVector<Falcata::score_t> d_g;
  Falcata::CUDAVector<Falcata::score_t> d_h;
  d_g.InitFromHostVector(h_g);
  d_h.InitFromHostVector(h_h);

  std::vector<int> cand_tmp;
  auto shape = sampler.GetByNodeKeyedShape(&cand_tmp);
  std::vector<int32_t> flat_cands(cand_tmp.begin(), cand_tmp.end());

  std::vector<Falcata::CUDASmallTreeBatchGrower::Job> jobs(B);
  for (int b = 0; b < B; ++b) {
    jobs[b].bag = nullptr;
    jobs[b].bag_cnt = n_rows;
    jobs[b].gradients = d_g.RawData() + static_cast<size_t>(b) * n_rows;
    jobs[b].hessians = d_h.RawData() + static_cast<size_t>(b) * n_rows;
    jobs[b].bynode_tree_id = static_cast<uint64_t>(b);
    jobs[b].cand_offset = 0;
  }

  Falcata::CUDASmallTreeBatchGrower grower(&cfg, ds.get(), sampler, 0);
  std::vector<std::unique_ptr<Falcata::Tree>> batch_trees;
  grower.TrainBatch(jobs, flat_cands, shape, &batch_trees);
  ASSERT_EQ(static_cast<int>(batch_trees.size()), B);

  for (int b = 0; b < B; ++b) {
    // Every tree must be a GPU-scorable CUDATree (no silent CPU fallback in CUDAScoreUpdater).
    EXPECT_NE(dynamic_cast<const Falcata::CUDATree*>(batch_trees[b].get()), nullptr);
    std::vector<Falcata::CUDASmallTreeBatchGrower::Job> single_job = {jobs[b]};
    std::vector<std::unique_ptr<Falcata::Tree>> single_trees;
    grower.TrainBatch(single_job, flat_cands, shape, &single_trees);
    ASSERT_EQ(single_trees.size(), 1u);
    EXPECT_EQ(batch_trees[b]->num_leaves(), single_trees[0]->num_leaves());
    EXPECT_GT(batch_trees[b]->num_leaves(), 10);
    for (int r = 0; r < n_rows; ++r) {
      const double* row_ptr = raw.data() + static_cast<size_t>(r) * n_feat;
      EXPECT_DOUBLE_EQ(batch_trees[b]->Predict(row_ptr), single_trees[0]->Predict(row_ptr));
    }
  }
}

TEST(CUDASmallTreeBatch, PathsABCCategoricalOneHotAllowedFeaturesAndEdgeCases) {
  const int n_rows = 160;
  const int n_feat = 12;
  Falcata::Config cfg;
  cfg.Set({{"device_type", "cuda"},
           {"boosting", "rf"},
           {"num_leaves", "64"},
           {"min_data_in_leaf", "2"},
           {"min_sum_hessian_in_leaf", "0.0"},
           {"feature_fraction_bynode", "0.5"},
           {"categorical_feature", "0,1"},
           {"max_cat_to_onehot", "4"},
           {"cat_smooth", "1.0"},
           {"min_data_per_group", "2"},
           {"bagging_fraction", "0.8"},
           {"bagging_freq", "1"},
           {"cuda_plan", "auto,nonquant_deterministic:on"}});
  auto raw = MakeDenseData(n_rows, n_feat, 314, /*add_nan=*/true, /*add_cat=*/true);
  auto ds = BuildDatasetFromDense(raw, n_rows, n_feat, cfg);
  const int inner_f0 = ds->InnerFeatureIndex(0);
  const int inner_f1 = ds->InnerFeatureIndex(1);
  ASSERT_GE(inner_f0, 0);
  ASSERT_GE(inner_f1, 0);
  ASSERT_LE(ds->FeatureBinMapper(inner_f0)->num_bin(), 4);  // Confirms raw feature 0 exercises the one-hot branch.
  ASSERT_GT(ds->FeatureBinMapper(inner_f1)->num_bin(), 4);  // Confirms raw feature 1 exercises the CTR-sorted branch.

  Falcata::ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds.get());
  ASSERT_TRUE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &cfg, sampler));

  std::vector<Falcata::score_t> h_g(n_rows);
  std::vector<Falcata::score_t> h_h(n_rows, static_cast<Falcata::score_t>(1.0f));
  for (int r = 0; r < n_rows; ++r) {
    const double c0 = raw[static_cast<size_t>(r) * n_feat + 0];
    const double c1 = raw[static_cast<size_t>(r) * n_feat + 1];
    const double x2 = raw[static_cast<size_t>(r) * n_feat + 2];
    const double sig = (c0 == 0.0 ? -4.0 : 2.0) + (c1 < 5.0 ? -1.5 : 1.5) + (std::isnan(x2) ? 0.0 : x2);
    h_g[r] = static_cast<Falcata::score_t>(-sig);
  }
  Falcata::CUDAVector<Falcata::score_t> d_g;
  Falcata::CUDAVector<Falcata::score_t> d_h;
  d_g.InitFromHostVector(h_g);
  d_h.InitFromHostVector(h_h);

  std::vector<int> cand_tmp;
  auto shape = sampler.GetByNodeKeyedShape(&cand_tmp);
  std::vector<int32_t> flat_cands(cand_tmp.begin(), cand_tmp.end());

  // 4 jobs: bag_cnt = 0 (empty), 24 (Path A), 48 (Path B -> A), 160 (Path C -> B -> A).
  const int bag_sizes[4] = {0, 24, 48, 160};
  std::vector<Falcata::CUDASmallTreeBatchGrower::Job> jobs(4);
  for (int b = 0; b < 4; ++b) {
    jobs[b].bag = nullptr;
    jobs[b].bag_cnt = bag_sizes[b];
    jobs[b].gradients = d_g.RawData();
    jobs[b].hessians = d_h.RawData();
    jobs[b].bynode_tree_id = static_cast<uint64_t>(b);
    jobs[b].cand_offset = 0;
  }

  Falcata::CUDASmallTreeBatchGrower grower(&cfg, ds.get(), sampler, 0);
  std::vector<std::unique_ptr<Falcata::Tree>> trees;
  grower.TrainBatch(jobs, flat_cands, shape, &trees);
  ASSERT_EQ(trees.size(), 4u);
  EXPECT_EQ(trees[0]->num_leaves(), 1);
  EXPECT_DOUBLE_EQ(trees[0]->LeafOutput(0), 0.0);
  EXPECT_GT(trees[1]->num_leaves(), 2);
  EXPECT_GT(trees[2]->num_leaves(), 4);
  EXPECT_GT(trees[3]->num_leaves(), 10);

  // Restrict allowed features to feature 0 alone (one-hot categorical) and verify it splits on feature 0!
  std::vector<uint8_t> only_f0(static_cast<size_t>(n_feat), 0u);
  only_f0[0] = 1u;
  sampler.SetAllowedFeatures(only_f0);
  auto f0_shape = sampler.GetByNodeKeyedShape(&cand_tmp);
  std::vector<int32_t> f0_cands(cand_tmp.begin(), cand_tmp.end());
  std::vector<Falcata::CUDASmallTreeBatchGrower::Job> one_job = {jobs[3]};
  grower.TrainBatch(one_job, f0_cands, f0_shape, &trees);
  ASSERT_EQ(trees.size(), 1u);
  EXPECT_GT(trees[0]->num_leaves(), 1);
  EXPECT_EQ(trees[0]->split_feature(0), 0);

  // Empty allowed-feature mask on a non-empty bag must still emit the root Newton output (not 0.0!).
  std::vector<uint8_t> none_allowed(static_cast<size_t>(n_feat), 0u);
  sampler.SetAllowedFeatures(none_allowed);
  auto empty_shape = sampler.GetByNodeKeyedShape(&cand_tmp);
  std::vector<int32_t> empty_cands(cand_tmp.begin(), cand_tmp.end());
  grower.TrainBatch(one_job, empty_cands, empty_shape, &trees);
  ASSERT_EQ(trees.size(), 1u);
  EXPECT_EQ(trees[0]->num_leaves(), 1);
  double expected_g = 0.0;
  for (int r = 0; r < n_rows; ++r) expected_g += static_cast<double>(h_g[r]);
  EXPECT_NEAR(trees[0]->LeafOutput(0), -expected_g / static_cast<double>(n_rows), 1e-5);
}

TEST(CUDASmallTreeBatch, LeadingNaNLeftSplitAndTinyPositiveHessians) {
  // Leading NaN-left split before first occupied finite bin: [1,1,2,2,NaN,NaN] with labels [0,0,0,0,1,1].
  Falcata::Config cfg;
  cfg.Set({{"device_type", "cuda"},
           {"boosting", "rf"},
           {"num_leaves", "64"},
           {"min_data_in_leaf", "1"},
           {"min_sum_hessian_in_leaf", "0.0"},
           {"min_data_in_bin", "1"},
           {"feature_fraction_bynode", "1.0"},
           {"bagging_fraction", "1.0"},
           {"bagging_freq", "0"}});
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  // Include 0.0 in dataset so bin 0 exists, while the bag selects only rows {1..6} = [1,1,2,2,NaN,NaN].
  std::vector<double> raw = {0.0, 1.0, 1.0, 2.0, 2.0, nan_v, nan_v};
  auto ds = BuildDatasetFromDense(raw, 7, 1, cfg);
  Falcata::ColSampler sampler(&cfg);
  sampler.SetTrainingData(ds.get());
  ASSERT_TRUE(Falcata::CUDASmallTreeBatchGrower::CanUse(ds.get(), &cfg, sampler));

  std::vector<Falcata::data_size_t> h_bag = {1, 2, 3, 4, 5, 6};
  std::vector<Falcata::score_t> h_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, -1.0f};
  std::vector<Falcata::score_t> h_h = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  Falcata::CUDAVector<Falcata::data_size_t> d_bag;
  Falcata::CUDAVector<Falcata::score_t> d_g;
  Falcata::CUDAVector<Falcata::score_t> d_h;
  d_bag.InitFromHostVector(h_bag);
  d_g.InitFromHostVector(h_g);
  d_h.InitFromHostVector(h_h);

  std::vector<int> cand_tmp;
  auto shape = sampler.GetByNodeKeyedShape(&cand_tmp);
  std::vector<int32_t> flat_cands(cand_tmp.begin(), cand_tmp.end());

  Falcata::CUDASmallTreeBatchGrower::Job job;
  job.bag = d_bag.RawData();
  job.bag_cnt = 6;
  job.gradients = d_g.RawData();
  job.hessians = d_h.RawData();
  job.bynode_tree_id = 0;
  job.cand_offset = 0;

  Falcata::CUDASmallTreeBatchGrower grower(&cfg, ds.get(), sampler, 0);
  std::vector<std::unique_ptr<Falcata::Tree>> trees;
  grower.TrainBatch({job}, flat_cands, shape, &trees);
  ASSERT_EQ(trees.size(), 1u);
  ASSERT_EQ(trees[0]->num_leaves(), 2);
  // CPU reference selects default_left=true at threshold bin 0 (unseen 0.0 routes with NaNs -> 1.0).
  const double x_zero = 0.0;
  const double x_one = 1.0;
  EXPECT_NEAR(trees[0]->Predict(&x_zero), 1.0, 1e-6);
  EXPECT_NEAR(trees[0]->Predict(&x_one), 0.0, 1e-6);

  // Tiny positive Hessians (1e-18) must produce valid Newton step (not discarded by kEpsilon floor).
  std::vector<Falcata::score_t> tiny_g(7, static_cast<Falcata::score_t>(-4e-18f));
  std::vector<Falcata::score_t> tiny_h(7, static_cast<Falcata::score_t>(1e-18f));
  d_g.InitFromHostVector(tiny_g);
  d_h.InitFromHostVector(tiny_h);
  job.bag = nullptr;
  job.bag_cnt = 7;
  job.gradients = d_g.RawData();
  job.hessians = d_h.RawData();
  grower.TrainBatch({job}, flat_cands, shape, &trees);
  ASSERT_EQ(trees.size(), 1u);
  EXPECT_NEAR(trees[0]->LeafOutput(0), 4.0, 1e-5);
}

#endif  // USE_CUDA
