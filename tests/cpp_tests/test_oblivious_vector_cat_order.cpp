/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Regression tests for oblivious vector-leaf categorical ordering, non-finite ratios, and CUDA buffer sizing.
 */

#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../../src/treelearner/col_sampler.hpp"
#include "../../src/treelearner/vector_leaf_cat_sort.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>

#include <Falcata/cuda/cuda_utils.hu>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "../../src/treelearner/cuda/cuda_oblivious_vector_tree.hpp"
#endif

namespace Falcata {
namespace {

TEST(ObliviousVectorCatOrder, NonFiniteMeanAndInterleavedNaNKeysUseStrictWeakOrder) {
  // Plane 0 sums (1e308 + 1e308) -> +inf then + (-1e308 - 1e308) -> NaN, while plane 1 stays finite.
  // Before guarding !isfinite(mean)/!isfinite(d), plane 0 produced NaN centered values while plane 1
  // left max_abs finite, tainting cov and turning every category's sort key into NaN.
  // Non-finite categories (bins 2 and 5) are interleaved with finite categories (bins 1, 3, 4, 6).
  const int K = 4;
  const int num_cats = 6;
  const double huge = 1e308;
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> vals = {
      huge,  -1.0,  0.5,  0.2,   // bin 1: finite
      inf,    0.0,  0.0,  0.0,   // bin 2: non-finite
      huge,   1.0, -0.5, -0.2,   // bin 3: finite
      -huge,  0.3,  0.1,  0.0,   // bin 4: finite
      -inf,   1.0,  2.0,  3.0,   // bin 5: non-finite
      -huge, -0.3, -0.1,  0.4,   // bin 6: finite
  };
  std::vector<std::pair<double, int>> sorted;
  for (int i = 0; i < num_cats; ++i) {
    sorted.emplace_back(0.0, i + 1);
  }
  ComputeVectorCatSortKeysCPU(vals.data(), num_cats, K, &sorted);
  // Finite categories must receive finite key 0.0 (not NaN); non-finite categories receive NaN.
  for (int idx : {0, 2, 3, 5}) {
    EXPECT_TRUE(std::isfinite(sorted[static_cast<size_t>(idx)].first));
    EXPECT_DOUBLE_EQ(sorted[static_cast<size_t>(idx)].first, 0.0);
  }
  for (int idx : {1, 4}) {
    EXPECT_TRUE(std::isnan(sorted[static_cast<size_t>(idx)].first));
  }
  // Exercise the production comparator directly on interleaved finite and NaN keys.
  std::sort(sorted.begin(), sorted.end(), VectorCatSortKeyLess);
  const std::vector<int> expected_bins = {1, 3, 4, 6, 2, 5};
  ASSERT_EQ(sorted.size(), expected_bins.size());
  for (size_t i = 0; i < expected_bins.size(); ++i) {
    EXPECT_EQ(sorted[i].second, expected_bins[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_TRUE(std::isfinite(sorted[i].first));
  }
  for (size_t i = 4; i < 6; ++i) {
    EXPECT_TRUE(std::isnan(sorted[i].first));
  }
}

#ifdef USE_CUDA

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

std::unique_ptr<Dataset> BuildDenseDataset(int32_t n_rows, int32_t n_num, int32_t n_cat, int32_t n_cats, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::uniform_int_distribution<int> cdist(0, std::max<int32_t>(0, n_cats - 1));
  const int32_t n_feats = n_num + n_cat;

  Config cfg;
  cfg.device_type = "cuda";
  cfg.max_bin = 63;
  cfg.min_data_in_bin = 1;
  cfg.num_threads = 2;
  for (int32_t c = 0; c < n_cat; ++c) {
    if (!cfg.categorical_feature.empty()) {
      cfg.categorical_feature += ",";
    }
    cfg.categorical_feature += std::to_string(n_num + c);
  }
  DatasetLoader loader(cfg, nullptr, 1, nullptr);

  std::vector<std::vector<double>> sample_vals(static_cast<size_t>(n_feats), std::vector<double>(static_cast<size_t>(n_rows)));
  std::vector<std::vector<int>> sample_idx(static_cast<size_t>(n_feats), std::vector<int>(static_cast<size_t>(n_rows)));
  for (int32_t f = 0; f < n_feats; ++f) {
    for (int32_t i = 0; i < n_rows; ++i) {
      sample_vals[static_cast<size_t>(f)][static_cast<size_t>(i)] = (f < n_num) ? ndist(rng) : static_cast<double>(cdist(rng));
      sample_idx[static_cast<size_t>(f)][static_cast<size_t>(i)] = i;
    }
  }
  std::vector<double*> val_ptrs(static_cast<size_t>(n_feats));
  std::vector<int*> idx_ptrs(static_cast<size_t>(n_feats));
  std::vector<int> val_lens(static_cast<size_t>(n_feats), n_rows);
  for (int32_t f = 0; f < n_feats; ++f) {
    val_ptrs[static_cast<size_t>(f)] = sample_vals[static_cast<size_t>(f)].data();
    idx_ptrs[static_cast<size_t>(f)] = sample_idx[static_cast<size_t>(f)].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), n_feats, val_lens.data(), static_cast<size_t>(n_rows), n_rows, n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    std::vector<double> row(static_cast<size_t>(n_feats));
    for (int32_t f = 0; f < n_feats; ++f) {
      row[static_cast<size_t>(f)] = sample_vals[static_cast<size_t>(f)][static_cast<size_t>(i)];
    }
    ds->PushOneRow(0, i, row);
  }
  ds->FinishLoad();
  return ds;
}

TEST(ObliviousVectorCatOrder, CUDANumericalOnlyDoesNotAllocateCategoricalBuffers) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "no CUDA device is visible";
  }
  const int32_t n_rows = 1024;
  const int32_t n_num = 32;
  const int K = 16;
  auto ds = BuildDenseDataset(n_rows, n_num, 0, 0, 17u);

  Config cfg;
  cfg.device_type = "cuda";
  cfg.max_depth = 4;
  cfg.num_leaves = 16;
  cfg.min_data_in_leaf = 10;
  cfg.num_class = K;
  cfg.tree_mode = "vector_leaf";
  cfg.tree_growth = "oblivious";

  const CUDAColumnData* col_data = ds->cuda_column_data();
  ASSERT_NE(col_data, nullptr);
  ColSampler col_sampler(&cfg);
  col_sampler.SetTrainingData(ds.get());
  col_sampler.ResetByTree();

  std::mt19937 rng(23u);
  std::normal_distribution<float> gdist(0.0f, 1.0f);
  std::vector<score_t> h_grad(static_cast<size_t>(K) * static_cast<size_t>(n_rows));
  std::vector<score_t> h_hess(static_cast<size_t>(n_rows), 1.0f);
  for (auto& g : h_grad) {
    g = gdist(rng);
  }
  CUDAVector<score_t> d_grad;
  CUDAVector<score_t> d_hess;
  d_grad.InitFromHostVector(h_grad);
  d_hess.InitFromHostVector(h_hess);
  CUDAVector<int> d_row_to_leaf(static_cast<size_t>(n_rows));

  std::vector<double> plane_scales(static_cast<size_t>(K), 1.0);
  CUDAObliviousVectorInput input;
  input.gradients = d_grad.RawDataReadOnly();
  input.hessians = d_hess.RawDataReadOnly();
  input.num_planes = K;
  input.plane_scales = plane_scales.data();
  input.num_used = n_rows;
  input.set_outputs = true;

  CUDAObliviousVectorTrainer trainer;
  CUDATree tree(cfg.num_leaves, false, false, 0, false, nullptr, K);
  trainer.Train(ds.get(), col_data, &cfg, &col_sampler, input, &tree, d_row_to_leaf.RawData());
  EXPECT_GT(tree.num_leaves(), 1);
  EXPECT_EQ(trainer.bin_order_capacity(), 0u);
  EXPECT_EQ(trainer.bin_totals_capacity(), 0u);
}

TEST(ObliviousVectorCatOrder, CUDAMixedDatasetSizesCategoricalBuffersToCategoricalBinsOnly) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "no CUDA device is visible";
  }
  const int32_t n_rows = 1024;
  const int32_t n_num = 40;
  const int32_t n_cat = 2;
  const int32_t n_cats = 16;
  const int K = 8;
  auto ds = BuildDenseDataset(n_rows, n_num, n_cat, n_cats, 29u);

  Config cfg;
  cfg.device_type = "cuda";
  cfg.max_depth = 3;
  cfg.num_leaves = 8;
  cfg.min_data_in_leaf = 10;
  cfg.num_class = K;
  cfg.tree_mode = "vector_leaf";
  cfg.tree_growth = "oblivious";

  const CUDAColumnData* col_data = ds->cuda_column_data();
  ASSERT_NE(col_data, nullptr);
  ColSampler col_sampler(&cfg);
  col_sampler.SetTrainingData(ds.get());
  col_sampler.ResetByTree();

  std::mt19937 rng(31u);
  std::normal_distribution<float> gdist(0.0f, 1.0f);
  std::vector<score_t> h_grad(static_cast<size_t>(K) * static_cast<size_t>(n_rows));
  std::vector<score_t> h_hess(static_cast<size_t>(n_rows), 1.0f);
  for (auto& g : h_grad) {
    g = gdist(rng);
  }
  CUDAVector<score_t> d_grad;
  CUDAVector<score_t> d_hess;
  d_grad.InitFromHostVector(h_grad);
  d_hess.InitFromHostVector(h_hess);
  CUDAVector<int> d_row_to_leaf(static_cast<size_t>(n_rows));

  std::vector<double> plane_scales(static_cast<size_t>(K), 1.0);
  CUDAObliviousVectorInput input;
  input.gradients = d_grad.RawDataReadOnly();
  input.hessians = d_hess.RawDataReadOnly();
  input.num_planes = K;
  input.plane_scales = plane_scales.data();
  input.num_used = n_rows;
  input.set_outputs = true;

  CUDAObliviousVectorTrainer trainer;
  CUDATree tree(cfg.num_leaves, false, false, 0, true, nullptr, K);
  trainer.Train(ds.get(), col_data, &cfg, &col_sampler, input, &tree, d_row_to_leaf.RawData());

  size_t total_cat_bins = 0;
  for (int f = 0; f < ds->num_features(); ++f) {
    if (ds->FeatureBinMapper(f)->bin_type() == BinType::CategoricalBin) {
      total_cat_bins += static_cast<size_t>(ds->FeatureNumBin(f));
    }
  }
  EXPECT_GT(total_cat_bins, 0u);
  EXPECT_EQ(trainer.bin_order_capacity(), total_cat_bins);
  EXPECT_EQ(trainer.bin_totals_capacity(), static_cast<size_t>(K + 2) * total_cat_bins);
}

#endif  // USE_CUDA

}  // namespace
}  // namespace Falcata
