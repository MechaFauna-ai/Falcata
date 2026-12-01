/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

namespace {

struct DatasetDeleter {
  void operator()(Falcata::Dataset* ds) const {
    if (ds != nullptr) {
      FLC_DatasetFree(ds);
    }
  }
};
using DatasetPtr = std::unique_ptr<Falcata::Dataset, DatasetDeleter>;

DatasetPtr MakeNumericAndCatDataset(int rows, int cols, int seed, const char* extra_params,
                                    const Falcata::Dataset* reference = nullptr) {
  std::vector<double> X(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  uint64_t state = static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1ULL;
  auto next_u32 = [&]() -> uint32_t {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state >> 32);
  };
  for (int r = 0; r < rows; ++r) {
    // col 0: low-cardinality categorical (0..15) -> 1-word inline bitset
    X[static_cast<size_t>(r) * cols + 0] = static_cast<double>(next_u32() % 16);
    // col 1: high-cardinality categorical (0..149) -> multi-word (>2) external bitset
    X[static_cast<size_t>(r) * cols + 1] = static_cast<double>(next_u32() % 150);
    // col 2: numerical with NaN missing values
    const uint32_t v2 = next_u32() % 100;
    X[static_cast<size_t>(r) * cols + 2] = (v2 < 10) ? std::nan("") : static_cast<double>(v2);
    // remaining numerical columns
    for (int c = 3; c < cols; ++c) {
      X[static_cast<size_t>(r) * cols + c] = static_cast<double>(static_cast<int>(next_u32() % 200) - 100) * 0.1;
    }
  }
  std::string params = "device_type=cuda verbose=-1 categorical_feature=0,1 max_bin=255";
  if (extra_params != nullptr && extra_params[0] != '\0') {
    params += " ";
    params += extra_params;
  }
  DatasetHandle handle = nullptr;
  const int rc = FLC_DatasetCreateFromMat(
      X.data(), C_API_DTYPE_FLOAT64, rows, cols, 1, params.c_str(),
      const_cast<Falcata::Dataset*>(reference), &handle);
  EXPECT_EQ(rc, 0);
  return DatasetPtr(static_cast<Falcata::Dataset*>(handle));
}

// Build a finished post-ToHost CUDATree (cuda_split_feature_inner_ empty) with
// numerical, inline categorical (1-word), and external categorical (>2-word) splits,
// optionally with vector-leaf outputs of dimension `dim`.
std::unique_ptr<Falcata::CUDATree> MakeFinishedMixedTree(const Falcata::Dataset* ds, int dim) {
  auto tree = std::make_unique<Falcata::CUDATree>(
      8, false, false, 0, true, nullptr, dim, nullptr, nullptr, nullptr, 0, false);
  const int f0 = ds->InnerFeatureIndex(0);
  const int f1 = ds->InnerFeatureIndex(1);
  const int f2 = ds->InnerFeatureIndex(2);
  EXPECT_GE(f0, 0);
  EXPECT_GE(f1, 0);
  EXPECT_GE(f2, 0);

  std::vector<Falcata::CUDATreeHostSplit> splits;

  // Split 0 (root, leaf 0 -> leaves 0, 1): external multi-word categorical on feature 1 (5 uint32 words)
  {
    Falcata::CUDATreeHostSplit s;
    s.leaf_index = 0;
    s.real_feature_index = 1;
    s.real_threshold = 0.0;
    s.missing_type = static_cast<int>(Falcata::MissingType::None);
    s.inner_feature_index = f1;
    s.threshold_in_bin = 0;
    s.gain = 10.0;
    s.default_left = 0;
    s.left_sum_hessians = 100.0;
    s.right_sum_hessians = 100.0;
    s.left_count = 100;
    s.right_count = 100;
    s.left_value = 0.25;
    s.right_value = -0.5;
    s.num_cat_threshold = 5;
    s.cat_bitset = {0x55555555u, 0xAAAAAAAAu, 0x0F0F0F0Fu, 0xF0F0F0F0u, 0x00FF00FFu};
    s.cat_bitset_inner = s.cat_bitset;
    if (dim > 1) {
      for (int t = 0; t < dim; ++t) {
        s.vec_left_values.push_back(0.1 * (t + 1));
        s.vec_right_values.push_back(-0.2 * (t + 1));
      }
    }
    splits.push_back(std::move(s));
  }

  // Split 1 (leaf 0 -> leaves 0, 2): inline 1-word categorical on feature 0
  {
    Falcata::CUDATreeHostSplit s;
    s.leaf_index = 0;
    s.real_feature_index = 0;
    s.real_threshold = 0.0;
    s.missing_type = static_cast<int>(Falcata::MissingType::None);
    s.inner_feature_index = f0;
    s.threshold_in_bin = 0;
    s.gain = 5.0;
    s.default_left = 0;
    s.left_sum_hessians = 50.0;
    s.right_sum_hessians = 50.0;
    s.left_count = 50;
    s.right_count = 50;
    s.left_value = 1.25;
    s.right_value = -0.75;
    s.num_cat_threshold = 1;
    s.cat_bitset = {0x00003333u};
    s.cat_bitset_inner = s.cat_bitset;
    if (dim > 1) {
      for (int t = 0; t < dim; ++t) {
        s.vec_left_values.push_back(0.5 + 0.05 * t);
        s.vec_right_values.push_back(-0.3 - 0.02 * t);
      }
    }
    splits.push_back(std::move(s));
  }

  // Split 2 (leaf 1 -> leaves 1, 3): numerical with NaN missing_type default_left=1 on feature 2
  {
    Falcata::CUDATreeHostSplit s;
    s.leaf_index = 1;
    s.real_feature_index = 2;
    s.real_threshold = 50.0;
    s.missing_type = static_cast<int>(Falcata::MissingType::NaN);
    s.inner_feature_index = f2;
    s.threshold_in_bin = 40;
    s.gain = 3.0;
    s.default_left = 1;
    s.left_sum_hessians = 60.0;
    s.right_sum_hessians = 40.0;
    s.left_count = 60;
    s.right_count = 40;
    s.left_value = 2.0;
    s.right_value = -1.5;
    if (dim > 1) {
      for (int t = 0; t < dim; ++t) {
        s.vec_left_values.push_back(1.0 - 0.1 * t);
        s.vec_right_values.push_back(-1.0 + 0.15 * t);
      }
    }
    splits.push_back(std::move(s));
  }

  tree->RebuildFromHostSplits(splits);
  return tree;
}

std::vector<double> ScoreTree(const Falcata::CUDATree& tree, const Falcata::Dataset* ds,
                              const std::vector<Falcata::data_size_t>* indices, int repeat_async,
                              bool enable_node_table) {
  const bool prev = Falcata::FalcataPlan::Mutable().oob_node_table;
  Falcata::FalcataPlan::Mutable().oob_node_table = enable_node_table;

  const int dim = std::max(tree.leaf_value_dim(), 1);
  const size_t total = static_cast<size_t>(ds->num_data()) * static_cast<size_t>(dim);
  Falcata::CUDAVector<double> d_score(total);
  Falcata::SetCUDAMemory<double>(d_score.RawData(), 0, total, __FILE__, __LINE__);

  Falcata::CUDAVector<Falcata::data_size_t> d_indices;
  if (indices != nullptr && !indices->empty()) {
    d_indices.InitFromHostVector(*indices);
  }
  for (int rep = 0; rep < repeat_async; ++rep) {
    if (indices == nullptr) {
      tree.AddPredictionToScore(ds, ds->num_data(), d_score.RawData());
    } else {
      tree.AddPredictionToScore(ds, d_indices.RawDataReadOnly(),
                                static_cast<Falcata::data_size_t>(indices->size()), d_score.RawData());
    }
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  Falcata::FalcataPlan::Mutable().oob_node_table = prev;
  return d_score.ToHost();
}

}  // namespace

TEST(CUDATreeScoreNodeTable, UnifiedScalarAndVectorCatMatchesLegacyBitForBitAcrossRingWrap) {
  DatasetPtr ds1 = MakeNumericAndCatDataset(2049, 6, 11, "");
  DatasetPtr ds2 = MakeNumericAndCatDataset(777, 6, 29, "", ds1.get());
  ASSERT_NE(ds1, nullptr);
  ASSERT_NE(ds2, nullptr);

  std::vector<Falcata::data_size_t> subset_idx;
  for (Falcata::data_size_t i = 0; i < ds1->num_data(); i += 3) {
    subset_idx.push_back(i);
  }

  for (int dim : {1, 4, 8}) {
    auto tree = MakeFinishedMixedTree(ds1.get(), dim);
    // 10 back-to-back async scoring calls wrap the 4-slot pinned staging ring >2x.
    const auto fast_full = ScoreTree(*tree, ds1.get(), nullptr, 10, true);
    const auto ref_full = ScoreTree(*tree, ds1.get(), nullptr, 10, false);
    ASSERT_EQ(fast_full.size(), ref_full.size());
    for (size_t i = 0; i < fast_full.size(); ++i) {
      EXPECT_EQ(std::memcmp(&fast_full[i], &ref_full[i], sizeof(double)), 0)
          << "dim=" << dim << " full mismatch at " << i;
    }

    // Indexed subset (OOB path)
    const auto fast_sub = ScoreTree(*tree, ds1.get(), &subset_idx, 6, true);
    const auto ref_sub = ScoreTree(*tree, ds1.get(), &subset_idx, 6, false);
    ASSERT_EQ(fast_sub.size(), ref_sub.size());
    for (size_t i = 0; i < fast_sub.size(); ++i) {
      EXPECT_EQ(std::memcmp(&fast_sub[i], &ref_sub[i], sizeof(double)), 0)
          << "dim=" << dim << " subset mismatch at " << i;
    }

    // Second dataset with distinct CUDAColumnData* pointers & row count scored by same tree
    const auto fast_ds2 = ScoreTree(*tree, ds2.get(), nullptr, 5, true);
    const auto ref_ds2 = ScoreTree(*tree, ds2.get(), nullptr, 5, false);
    ASSERT_EQ(fast_ds2.size(), ref_ds2.size());
    for (size_t i = 0; i < fast_ds2.size(); ++i) {
      EXPECT_EQ(std::memcmp(&fast_ds2[i], &ref_ds2[i], sizeof(double)), 0)
          << "dim=" << dim << " ds2 mismatch at " << i;
    }
  }
}

TEST(CUDATreeScoreNodeTable, ZeroRowsAndImmediateDestructionAfterAsyncLaunchAreSafe) {
  DatasetPtr ds = MakeNumericAndCatDataset(1024, 6, 41, "");
  ASSERT_NE(ds, nullptr);
  auto tree = MakeFinishedMixedTree(ds.get(), 1);

  Falcata::CUDAVector<double> d_score(static_cast<size_t>(ds->num_data()));
  Falcata::SetCUDAMemory<double>(d_score.RawData(), 0, d_score.Size(), __FILE__, __LINE__);

  // 0-row launch must be a clean no-op leaving no pending CUDA error.
  tree->AddPredictionToScore(ds.get(), nullptr, 0, d_score.RawData());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  // LeafIndexOnDevice must match legacy path identically.
  Falcata::CUDAVector<int> leaf_fast(static_cast<size_t>(ds->num_data()));
  Falcata::CUDAVector<int> leaf_ref(static_cast<size_t>(ds->num_data()));
  const bool prev = Falcata::FalcataPlan::Mutable().oob_node_table;
  Falcata::FalcataPlan::Mutable().oob_node_table = true;
  tree->LeafIndexOnDevice(ds.get(), nullptr, ds->num_data(), leaf_fast.RawData());
  Falcata::FalcataPlan::Mutable().oob_node_table = false;
  tree->LeafIndexOnDevice(ds.get(), nullptr, ds->num_data(), leaf_ref.RawData());
  Falcata::FalcataPlan::Mutable().oob_node_table = prev;
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(leaf_fast.ToHost(), leaf_ref.ToHost());

  // Launch multiple async passes without syncing, then immediately destroy Dataset/CUDAColumnData.
  for (int i = 0; i < 6; ++i) {
    tree->AddPredictionToScore(ds.get(), ds->num_data(), d_score.RawData());
  }
  ds.reset();
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}
