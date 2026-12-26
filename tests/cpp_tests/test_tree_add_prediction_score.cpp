/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../src/treelearner/serial_tree_learner.h"

namespace {

using Falcata::BinIterator;
using Falcata::Config;
using Falcata::DataPartition;
using Falcata::Dataset;
using Falcata::MissingType;
using Falcata::SerialTreeLearner;
using Falcata::Tree;
using Falcata::data_size_t;

// Independent reference evaluator built strictly on BinIterator + DecisionInner
// semantics, so Tree::AddPredictionToScore fastpaths and fallbacks are verified
// bit-for-bit against it.
class RefTreeEvaluator : public Tree {
 public:
  using Tree::Tree;

  void PromoteToVectorDim(int dim) {
    leaf_value_dim_ = dim;
    leaf_values_vec_.assign(static_cast<size_t>(num_leaves_) * static_cast<size_t>(dim), 0.0);
  }

  void RefAddScore(const Dataset* data, const data_size_t* used_indices,
                   data_size_t num_data, double* score) const {
    const int dim = leaf_value_dim();
    const size_t plane_stride = static_cast<size_t>(data->num_data());
    if (num_leaves_ <= 1) {
      for (int t = 0; t < dim; ++t) {
        const double val = LeafOutput(0, t);
        if (val != 0.0) {
          double* plane = score + static_cast<size_t>(t) * plane_stride;
          for (data_size_t i = 0; i < num_data; ++i) {
            const data_size_t row = used_indices ? used_indices[i] : i;
            plane[row] += val;
          }
        }
      }
      return;
    }
    const int n_nodes = num_leaves_ - 1;
    std::vector<std::unique_ptr<BinIterator>> iters(n_nodes);
    std::vector<uint32_t> default_bins(n_nodes);
    std::vector<uint32_t> max_bins(n_nodes);
    for (int n = 0; n < n_nodes; ++n) {
      const int fidx = split_feature_inner_[n];
      iters[n].reset(data->FeatureIterator(fidx));
      if (num_data > 0) {
        iters[n]->Reset(used_indices ? used_indices[0] : 0);
      }
      const auto* bm = data->FeatureBinMapper(fidx);
      default_bins[n] = bm->GetDefaultBin();
      max_bins[n] = static_cast<uint32_t>(bm->num_bin() - 1);
    }
    for (data_size_t i = 0; i < num_data; ++i) {
      const data_size_t row = used_indices ? used_indices[i] : i;
      int node = 0;
      while (node >= 0) {
        node = DecisionInner(iters[node]->Get(row), node, default_bins[node], max_bins[node]);
      }
      const int leaf = ~node;
      for (int t = 0; t < dim; ++t) {
        score[static_cast<size_t>(t) * plane_stride + row] += LeafOutput(leaf, t);
      }
    }
  }
};

class PartitionTestLearner : public SerialTreeLearner {
 public:
  explicit PartitionTestLearner(const Config* config) : SerialTreeLearner(config) {}

  void SetPartition(const std::vector<int>& leaf_pred, int num_leaves) {
    num_data_ = static_cast<data_size_t>(leaf_pred.size());
    data_partition_.reset(new DataPartition(num_data_, num_leaves));
    data_partition_->ResetByLeafPred(leaf_pred, num_leaves);
  }
};

DatasetHandle CreateMatDataset(const std::vector<double>& mat, int32_t nrow, int32_t ncol,
                               const std::string& params) {
  DatasetHandle handle = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(mat.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     params.c_str(), nullptr, &handle),
            0);
  return handle;
}

void VerifyTreeAgainstRef(const RefTreeEvaluator& tree, const Dataset* data,
                          const std::vector<data_size_t>& subset_indices) {
  const data_size_t n = data->num_data();
  const int dim = tree.leaf_value_dim();
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(dim);

  // Full dataset overload with non-zero initial scores.
  std::vector<double> got(total);
  std::vector<double> ref(total);
  for (size_t i = 0; i < total; ++i) {
    got[i] = ref[i] = static_cast<double>((static_cast<int>(i % 19) - 9) * 0.0625);
  }
  tree.AddPredictionToScore(data, n, got.data());
  tree.RefAddScore(data, nullptr, n, ref.data());
  ASSERT_EQ(std::memcmp(got.data(), ref.data(), total * sizeof(double)), 0)
      << "Full-dataset bit mismatch (n=" << n << ", dim=" << dim << ")";

  // Indexed / OOB subset overload (including odd/unaligned sizes and empty).
  for (size_t sub_len : {size_t{0}, size_t{1}, size_t{3}, size_t{4}, size_t{5},
                         subset_indices.size()}) {
    if (sub_len > subset_indices.size()) continue;
    std::vector<double> got_sub(total);
    std::vector<double> ref_sub(total);
    for (size_t i = 0; i < total; ++i) {
      got_sub[i] = ref_sub[i] = static_cast<double>((static_cast<int>(i % 13) - 6) * 0.125);
    }
    const data_size_t cnt = static_cast<data_size_t>(sub_len);
    const data_size_t* idx_ptr = sub_len > 0 ? subset_indices.data() : nullptr;
    tree.AddPredictionToScore(data, idx_ptr, cnt, got_sub.data());
    tree.RefAddScore(data, idx_ptr, cnt, ref_sub.data());
    ASSERT_EQ(std::memcmp(got_sub.data(), ref_sub.data(), total * sizeof(double)), 0)
        << "Subset bit mismatch (sub_len=" << sub_len << ", dim=" << dim << ")";
  }
}

}  // namespace

TEST(TreeDatasetScore, Dense4Bit8Bit16BitAndMixedBitWidthsBitIdentical) {
  // Exercise 4-bit (max_bin=15), 8-bit (max_bin=255), 16-bit (max_bin=511),
  // and mixed bit-width columns in the same tree, across small & parallel row counts.
  for (const data_size_t nrow : {5, 17, 2500}) {
    const int ncol = 4;
    std::vector<double> mat(static_cast<size_t>(nrow) * ncol);
    for (data_size_t r = 0; r < nrow; ++r) {
      mat[static_cast<size_t>(r) * ncol + 0] = static_cast<double>((r * 3) % 12);
      mat[static_cast<size_t>(r) * ncol + 1] = static_cast<double>((r * 7) % 200);
      mat[static_cast<size_t>(r) * ncol + 2] = static_cast<double>((r * 13) % 450);
      mat[static_cast<size_t>(r) * ncol + 3] = static_cast<double>((r * 17) % 450) - 225.0;
    }
    std::vector<data_size_t> subset;
    for (data_size_t r = nrow - 1; r >= 0; r -= 2) {
      subset.push_back(r);
    }

    struct WidthCase {
      std::string params;
      std::vector<uint8_t> expected_bits_by_col;
    };
    // Note: (r * 3) % 12 has 4 distinct values {0, 3, 6, 9}, so col 0 automatically packs as 2-bit!
    const std::vector<WidthCase> cases = {
        {"device_type=cpu max_bin=15 min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
         {2, 4, 4, 4}},
        {"device_type=cpu max_bin=255 min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
         {2, 8, 8, 8}},
        {"device_type=cpu max_bin=511 min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
         {2, 8, 16, 16}},
        {"device_type=cpu max_bin_by_feature=15,255,511,15 min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
         {2, 8, 16, 4}},
    };
    for (const auto& tc : cases) {
      DatasetHandle handle = CreateMatDataset(mat, nrow, ncol, tc.params);
      const auto* data = static_cast<const Dataset*>(handle);
      // Confirm the dense fastpath sees the expected 4/8/16-bit DenseBin layouts
      for (int col = 0; col < ncol; ++col) {
        const int f = data->InnerFeatureIndex(col);
        ASSERT_GE(f, 0);
        uint8_t bit_type = 0;
        uint32_t min_b = 0, max_b = 0, mfb = 0;
        const void* ptr = data->GetDenseFeatureData(f, &bit_type, &min_b, &max_b, &mfb);
        ASSERT_NE(ptr, nullptr) << "col " << col << " unexpectedly non-dense for " << tc.params;
        if (nrow >= 500) {
          EXPECT_EQ(bit_type, tc.expected_bits_by_col[col])
              << "col " << col << " (inner " << f << ") for " << tc.params;
        }
      }

      RefTreeEvaluator tree(8, false, false);
      auto mid_bin = [data](int f) {
        return static_cast<uint32_t>(std::max(0, data->FeatureNumBin(f) / 2));
      };
      tree.Split(0, 0, 0, mid_bin(0), 0.0, -1.25, 0.75, 1, 1, 1.0, 1.0, 1.0f, MissingType::None, true);
      tree.Split(0, 1, 1, mid_bin(1), 0.0, -2.5, 0.5, 1, 1, 1.0, 1.0, 1.0f, MissingType::None, false);
      tree.Split(1, 2, 2, mid_bin(2), 0.0, 1.125, -0.375, 1, 1, 1.0, 1.0, 1.0f, MissingType::None, true);
      tree.Split(2, 3, 3, mid_bin(3), 0.0, 3.0, -0.625, 1, 1, 1.0, 1.0, 1.0f, MissingType::None, false);

      VerifyTreeAgainstRef(tree, data, subset);
      ASSERT_EQ(FLC_DatasetFree(handle), 0);
    }
  }
}

TEST(TreeDatasetScore, MissingNaNZeroAsMissingAndEFBBundleBitIdentical) {
  const data_size_t nrow = 2600;
  const int ncol = 4;
  std::vector<double> mat(static_cast<size_t>(nrow) * ncol, 0.0);
  for (data_size_t r = 0; r < nrow; ++r) {
    // Col 0: dense with NaNs
    if (r % 11 == 0) {
      mat[static_cast<size_t>(r) * ncol + 0] = std::numeric_limits<double>::quiet_NaN();
    } else {
      mat[static_cast<size_t>(r) * ncol + 0] = static_cast<double>(r % 40) - 20.0;
    }
    // Col 1: dense with zeros (default_bin in the middle)
    if (r % 5 == 0) {
      mat[static_cast<size_t>(r) * ncol + 1] = 0.0;
    } else {
      mat[static_cast<size_t>(r) * ncol + 1] = static_cast<double>((r % 30) - 15);
    }
    // Col 2 & 3: mutually exclusive (~20% non-zero each) so EFB bundles them
    // into a single non-multi-val DenseBin with non-trivial min_bin/max_bin.
    if (r % 5 == 1) {
      mat[static_cast<size_t>(r) * ncol + 2] = static_cast<double>((r % 10) + 1);
    } else if (r % 5 == 2) {
      mat[static_cast<size_t>(r) * ncol + 3] = static_cast<double>((r % 10) + 1);
    }
  }
  std::vector<data_size_t> subset;
  for (data_size_t r = 0; r < nrow; r += 3) {
    subset.push_back(r);
  }

  for (const bool zero_as_missing : {false, true}) {
    const std::string params =
        std::string("max_bin=63 min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false "
                    "use_missing=true verbosity=-1 zero_as_missing=") +
        (zero_as_missing ? "true" : "false");
    DatasetHandle handle = CreateMatDataset(mat, nrow, ncol, params);
    const auto* data = static_cast<const Dataset*>(handle);

    for (const bool def_left : {false, true}) {
      RefTreeEvaluator tree(8, false, false);
      const MissingType mt0 = zero_as_missing ? MissingType::Zero : MissingType::NaN;
      const MissingType mt1 = zero_as_missing ? MissingType::Zero : MissingType::None;
      tree.Split(0, 0, 0, 10, 0.0, -1.5, 2.25, 1, 1, 1.0, 1.0, 1.0f, mt0, def_left);
      tree.Split(0, 1, 1, 12, 0.0, -0.75, 0.875, 1, 1, 1.0, 1.0, 1.0f, mt1, !def_left);
      tree.Split(1, 2, 2, 3, 0.0, 1.25, -2.125, 1, 1, 1.0, 1.0, 1.0f, mt1, def_left);
      tree.Split(2, 3, 3, 4, 0.0, 0.375, -0.5, 1, 1, 1.0, 1.0, 1.0f, mt1, !def_left);
      VerifyTreeAgainstRef(tree, data, subset);
    }
    ASSERT_EQ(FLC_DatasetFree(handle), 0);
  }
}

TEST(TreeDatasetScore, CategoricalSingleAndMultiWordAndSparseFallbackBitIdentical) {
  const data_size_t nrow = 2400;
  const int ncol = 4;
  std::vector<double> mat(static_cast<size_t>(nrow) * ncol, 0.0);
  for (data_size_t r = 0; r < nrow; ++r) {
    // Col 0: categorical with 80 categories (multi-word bitset > 32)
    mat[static_cast<size_t>(r) * ncol + 0] = static_cast<double>(r % 80);
    // Col 1: categorical with 10 categories (single-word bitset)
    mat[static_cast<size_t>(r) * ncol + 1] = static_cast<double>(r % 10);
    // Col 2 & 3: 80% zero (>= kSparseThreshold=0.7) and overlapping on the same
    // rows so EFB places them in a multi-val group backed by SparseBin.
    if (r % 5 == 0) {
      mat[static_cast<size_t>(r) * ncol + 2] = static_cast<double>((r % 7) + 1);
      mat[static_cast<size_t>(r) * ncol + 3] = static_cast<double>((r % 9) + 1);
    }
  }
  std::vector<data_size_t> subset;
  for (data_size_t r = 1; r < nrow; r += 2) {
    subset.push_back(r);
  }

  DatasetHandle handle = CreateMatDataset(
      mat, nrow, ncol,
      "device_type=cpu max_bin=255 categorical_feature=0,1 min_data_in_bin=1 min_data_in_leaf=1 "
      "feature_pre_filter=false max_conflict_rate=0 verbosity=-1");
  const auto* data = static_cast<const Dataset*>(handle);
  const int f0 = data->InnerFeatureIndex(0);
  const int f1 = data->InnerFeatureIndex(1);
  const int f2 = data->InnerFeatureIndex(2);
  ASSERT_GE(f0, 0);
  ASSERT_GE(f1, 0);
  ASSERT_GE(f2, 0);

  // Tree using only dense categorical columns (hits dense categorical fastpath)
  {
    uint8_t bit_type = 0;
    uint32_t min_b = 0, max_b = 0, mfb = 0;
    ASSERT_NE(data->GetDenseFeatureData(f0, &bit_type, &min_b, &max_b, &mfb), nullptr);
    ASSERT_NE(data->GetDenseFeatureData(f1, &bit_type, &min_b, &max_b, &mfb), nullptr);
    ASSERT_EQ(data->GetDenseFeatureData(f2, &bit_type, &min_b, &max_b, &mfb), nullptr);
    RefTreeEvaluator cat_tree(6, false, false);
    const uint32_t multi_bits[3] = {0x000000A5u, 0x0000F00Fu, 0x00000015u};
    const uint32_t single_bits[1] = {0x00000055u};
    cat_tree.SplitCategorical(0, f0, 0, multi_bits, 3, multi_bits, 3,
                              -1.25, 1.75, 1, 1, 1.0, 1.0, 1.0f, MissingType::None);
    cat_tree.SplitCategorical(0, f1, 1, single_bits, 1, single_bits, 1,
                              0.5, -0.25, 1, 1, 1.0, 1.0, 1.0f, MissingType::None);
    VerifyTreeAgainstRef(cat_tree, data, subset);
  }

  // Tree mixing categorical + sparse column (exercises BinIterator fallback cleanly)
  {
    RefTreeEvaluator mixed_tree(6, false, false);
    const uint32_t single_bits[1] = {0x00000033u};
    mixed_tree.SplitCategorical(0, f1, 1, single_bits, 1, single_bits, 1,
                                -1.0, 1.0, 1, 1, 1.0, 1.0, 1.0f, MissingType::None);
    mixed_tree.Split(1, f2, 2, 2, 0.0, 2.5, -3.5, 1, 1, 1.0, 1.0, 1.0f, MissingType::None, true);
    VerifyTreeAgainstRef(mixed_tree, data, subset);
  }

  ASSERT_EQ(FLC_DatasetFree(handle), 0);
}

TEST(SerialTreeLearnerScore, LoadBalancedAndSmallPartitionsBitIdentical) {
  struct ScopedOmpThreads {
    int prev;
    explicit ScopedOmpThreads(int n) : prev(OMP_NUM_THREADS()) { OMP_SET_NUM_THREADS(n); }
    ~ScopedOmpThreads() { OMP_SET_NUM_THREADS(prev); }
  } omp_guard(4);

  Config config;
  PartitionTestLearner learner(&config);

  // 1. Skewed large partition: leaf 0 has 50,000 rows, leaves 1..62 have 1..62 rows
  {
    const int num_leaves = 63;
    std::vector<int> leaf_pred;
    leaf_pred.reserve(52000);
    for (int i = 0; i < 50000; ++i) {
      leaf_pred.push_back(0);
    }
    for (int leaf = 1; leaf < num_leaves; ++leaf) {
      for (int k = 0; k < leaf; ++k) {
        leaf_pred.push_back(leaf);
      }
    }
    const size_t n = leaf_pred.size();
    learner.SetPartition(leaf_pred, num_leaves);

    Tree tree(num_leaves, false, false);
    for (int leaf = 1; leaf < num_leaves; ++leaf) {
      tree.Split(0, 0, 0, 0, 0.0, 0.125, static_cast<double>(leaf) * -0.0625,
                 1, 1, 1.0, 1.0, 1.0f, MissingType::None, true);
    }
    // Set leaf 5 to exact 0.0 and initialize scores with -0.0 to check IEEE-754 bit-identity
    tree.SetLeafOutput(5, 0.0);

    std::vector<double> got(n);
    std::vector<double> ref(n);
    for (size_t i = 0; i < n; ++i) {
      const double init = (i % 7 == 0) ? -0.0 : static_cast<double>(static_cast<int>(i % 23) - 11) * 0.25;
      got[i] = init;
      ref[i] = init + tree.LeafOutput(leaf_pred[i]);
    }
    learner.AddPredictionToScore(&tree, got.data());
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), n * sizeof(double)), 0);
  }

  // 2. Small partition (< 4096 rows, serial path) including empty leaf & tiny leaf (< 16)
  {
    const int num_leaves = 5;
    std::vector<int> leaf_pred(500);
    for (size_t i = 0; i < leaf_pred.size(); ++i) {
      // Leave leaf 2 completely empty
      const int bucket = static_cast<int>(i % 4);
      leaf_pred[i] = (bucket >= 2) ? (bucket + 1) : bucket;
    }
    learner.SetPartition(leaf_pred, num_leaves);

    Tree tree(num_leaves, false, false);
    for (int leaf = 1; leaf < num_leaves; ++leaf) {
      tree.Split(0, 0, 0, 0, 0.0, 0.5, static_cast<double>(leaf) * 0.375,
                 1, 1, 1.0, 1.0, 1.0f, MissingType::None, true);
    }
    std::vector<double> got(leaf_pred.size(), 1.5);
    std::vector<double> ref(leaf_pred.size(), 1.5);
    for (size_t i = 0; i < leaf_pred.size(); ++i) {
      ref[i] += tree.LeafOutput(leaf_pred[i]);
    }
    learner.AddPredictionToScore(&tree, got.data());
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(double)), 0);
  }
}

TEST(TreeDatasetScore, VectorLeafMultiPlaneFullAndIndexedBitIdentical) {
  const data_size_t nrow = 1200;
  const int ncol = 5;
  const int dim = 3;
  std::vector<double> mat(static_cast<size_t>(nrow) * ncol);
  for (data_size_t r = 0; r < nrow; ++r) {
    mat[static_cast<size_t>(r) * ncol + 0] = static_cast<double>(r % 8);  // categorical
    mat[static_cast<size_t>(r) * ncol + 1] = static_cast<double>((r * 5) % 40) * 0.1;
    mat[static_cast<size_t>(r) * ncol + 2] = static_cast<double>((r * 7) % 50) * 0.1;
    mat[static_cast<size_t>(r) * ncol + 3] = static_cast<double>((r * 11) % 60) * 0.1;
    mat[static_cast<size_t>(r) * ncol + 4] = static_cast<double>((r * 13) % 70) * 0.1;
  }
  DatasetHandle handle = CreateMatDataset(mat, nrow, ncol, "categorical_feature=0 min_data_in_bin=1");
  ASSERT_NE(handle, nullptr);
  const auto* data = reinterpret_cast<const Dataset*>(handle);

  std::vector<data_size_t> subset;
  for (data_size_t r = 1; r < nrow; r += 3) {
    subset.push_back(r);
  }

  auto assign_vec_outputs = [&](RefTreeEvaluator* tree) {
    tree->PromoteToVectorDim(dim);
    for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
      for (int t = 0; t < dim; ++t) {
        tree->SetLeafOutput(leaf, t, static_cast<double>((leaf + 1) * (t + 2)) * 0.125 * ((t % 2) ? -1.0 : 1.0));
      }
    }
  };

  // 1. Stump vector-leaf tree (1 leaf, full + indexed).
  {
    RefTreeEvaluator tree(2, false, false);
    assign_vec_outputs(&tree);
    VerifyTreeAgainstRef(tree, data, subset);
  }

  // 2. Numerical vector-leaf tree with num_features > num_leaves - 1 (3 leaves).
  {
    RefTreeEvaluator tree(4, false, false);
    tree.Split(0, 1, 1, 10, 1.0, 0.0, 0.0, 100, 100, 100.0, 100.0, 1.0f, MissingType::None, true);
    tree.Split(1, 2, 2, 15, 1.5, 0.0, 0.0, 50, 50, 50.0, 50.0, 1.0f, MissingType::None, false);
    assign_vec_outputs(&tree);
    VerifyTreeAgainstRef(tree, data, subset);
  }

  // 3. Numerical vector-leaf tree with num_features <= num_leaves - 1 (7 leaves).
  {
    RefTreeEvaluator tree(8, false, false);
    for (int i = 0; i < 6; ++i) {
      const int f = 1 + (i % 4);
      tree.Split(i, f, f, static_cast<uint32_t>(5 + i * 3), 1.0, 0.0, 0.0, 20, 20, 20.0, 20.0, 1.0f,
                 MissingType::None, (i % 2) == 0);
    }
    assign_vec_outputs(&tree);
    VerifyTreeAgainstRef(tree, data, subset);
  }

  // 4. Categorical vector-leaf tree with num_features > num_leaves - 1 (3 leaves).
  {
    RefTreeEvaluator tree(4, false, false);
    std::vector<uint32_t> cat_bits = {0x00000015u};
    tree.SplitCategorical(0, 0, 0, cat_bits.data(), 1, cat_bits.data(), 1, 0.0, 0.0, 100, 100, 100.0, 100.0, 1.0f,
                          MissingType::None);
    tree.Split(1, 2, 2, 12, 1.2, 0.0, 0.0, 50, 50, 50.0, 50.0, 1.0f, MissingType::None, true);
    assign_vec_outputs(&tree);
    VerifyTreeAgainstRef(tree, data, subset);
  }

  // 5. Categorical vector-leaf tree with num_features <= num_leaves - 1 (7 leaves).
  {
    RefTreeEvaluator tree(8, false, false);
    std::vector<uint32_t> cat_bits = {0x00000015u};
    tree.SplitCategorical(0, 0, 0, cat_bits.data(), 1, cat_bits.data(), 1, 0.0, 0.0, 100, 100, 100.0, 100.0, 1.0f,
                          MissingType::None);
    for (int i = 1; i < 6; ++i) {
      const int f = 1 + (i % 4);
      tree.Split(i, f, f, static_cast<uint32_t>(6 + i * 3), 1.0, 0.0, 0.0, 20, 20, 20.0, 20.0, 1.0f,
                 MissingType::None, true);
    }
    assign_vec_outputs(&tree);
    VerifyTreeAgainstRef(tree, data, subset);
  }

  ASSERT_EQ(FLC_DatasetFree(handle), 0);
}
