/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

TEST(CVFolds, KFoldUnshuffledAndShuffledDeterminism) {
  constexpr int64_t kN = 103;
  constexpr int32_t kFolds = 5;
  std::vector<int32_t> fids(kN, -1);

  // Unshuffled matches contiguous array_split: first 3 folds have 21 rows, last 2 have 20 rows.
  ASSERT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_KFOLD, 0, 0, nullptr, nullptr, fids.data()), 0);
  std::vector<int64_t> counts(kFolds, 0);
  for (int64_t i = 0; i < kN; ++i) {
    ASSERT_GE(fids[i], 0);
    ASSERT_LT(fids[i], kFolds);
    counts[fids[i]] += 1;
  }
  EXPECT_EQ(counts, (std::vector<int64_t>{21, 21, 21, 20, 20}));
  EXPECT_EQ(fids[0], 0);
  EXPECT_EQ(fids[20], 0);
  EXPECT_EQ(fids[21], 1);
  EXPECT_EQ(fids[kN - 1], 4);

  // Shuffled is deterministic for the same seed and differs for different seeds.
  std::vector<int32_t> shuf1(kN), shuf2(kN), shuf3(kN);
  ASSERT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_KFOLD, 1, 42, nullptr, nullptr, shuf1.data()), 0);
  ASSERT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_KFOLD, 1, 42, nullptr, nullptr, shuf2.data()), 0);
  ASSERT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_KFOLD, 1, 99, nullptr, nullptr, shuf3.data()), 0);
  EXPECT_EQ(shuf1, shuf2);
  EXPECT_NE(shuf1, shuf3);
  EXPECT_NE(shuf1, fids);
}

TEST(CVFolds, StratifiedKFoldBalanceAndNaNRejection) {
  constexpr int64_t kN = 103;
  constexpr int32_t kFolds = 5;
  // Imbalanced 3-class labels: 53 of class 0, 33 of class 1, 17 of class 2 (and -0.0 normalization).
  std::vector<double> labels(kN);
  for (int64_t i = 0; i < kN; ++i) {
    if (i < 53) {
      labels[i] = (i % 2 == 0) ? 0.0 : -0.0;
    } else if (i < 86) {
      labels[i] = 1.0;
    } else {
      labels[i] = 2.0;
    }
  }

  std::vector<int32_t> fids(kN, -1);
  ASSERT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_STRATIFIED, 1, 123, labels.data(), nullptr, fids.data()), 0);

  std::vector<int64_t> total_per_fold(kFolds, 0);
  std::map<double, std::vector<int64_t>> class_per_fold;
  for (int64_t i = 0; i < kN; ++i) {
    ASSERT_GE(fids[i], 0);
    ASSERT_LT(fids[i], kFolds);
    total_per_fold[fids[i]] += 1;
    const double key = (labels[i] == 0.0) ? 0.0 : labels[i];
    auto& vec = class_per_fold[key];
    if (vec.empty()) {
      vec.assign(kFolds, 0);
    }
    vec[fids[i]] += 1;
  }

  // Every fold total differs by at most 1, and every class count across folds differs by at most 1.
  auto check_balanced = [](const std::vector<int64_t>& v) {
    const auto mm = std::minmax_element(v.begin(), v.end());
    EXPECT_LE(*mm.second - *mm.first, 1);
  };
  check_balanced(total_per_fold);
  for (const auto& kv : class_per_fold) {
    check_balanced(kv.second);
  }

  // Continuous (non-integer) labels must fail cleanly for stratified CV.
  std::vector<double> cont_labels = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  std::vector<int32_t> cont_fids(6);
  EXPECT_EQ(FLC_BuildFoldIds(6, 3, C_API_CV_FOLD_STRATIFIED, 1, 7, cont_labels.data(), nullptr, cont_fids.data()), -1);

  // All classes smaller than nfold (e.g., unique integer regression targets) must also fail cleanly.
  std::vector<double> all_small_labels = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  EXPECT_EQ(FLC_BuildFoldIds(6, 3, C_API_CV_FOLD_STRATIFIED, 1, 7, all_small_labels.data(), nullptr, cont_fids.data()),
            -1);

  // NaN label must fail cleanly.
  labels[10] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(FLC_BuildFoldIds(kN, kFolds, C_API_CV_FOLD_STRATIFIED, 0, 0, labels.data(), nullptr, fids.data()), -1);
}

TEST(CVFolds, GroupKFoldExclusivityHeapPathAndSklearnTieBreak) {
  // 10 equal-sized groups of size 4, 3 folds: sklearn puts largest group_id first when counts tie.
  std::vector<int64_t> groups;
  for (int64_t g = 0; g < 10; ++g) {
    for (int r = 0; r < 4; ++r) {
      groups.push_back(g);
    }
  }
  std::vector<int32_t> fids(groups.size(), -1);
  ASSERT_EQ(FLC_BuildFoldIds(static_cast<int64_t>(groups.size()), 3, C_API_CV_FOLD_GROUP, 0, 0,
                             nullptr, groups.data(), fids.data()),
            0);
  // Group 9 -> fold 0, group 8 -> fold 1, group 7 -> fold 2, group 6 -> fold 0, ...
  EXPECT_EQ(fids[9 * 4], 0);
  EXPECT_EQ(fids[8 * 4], 1);
  EXPECT_EQ(fids[7 * 4], 2);
  EXPECT_EQ(fids[6 * 4], 0);
  for (int64_t g = 0; g < 10; ++g) {
    for (int r = 1; r < 4; ++r) {
      EXPECT_EQ(fids[g * 4 + r], fids[g * 4]);
    }
  }

  // Test min-heap branch (nfold > 64): 200 groups, 70 folds.
  std::vector<int64_t> many_groups;
  for (int64_t g = 0; g < 200; ++g) {
    const int sz = static_cast<int>(1 + (g % 5));
    for (int r = 0; r < sz; ++r) {
      many_groups.push_back(g * 10);
    }
  }
  std::vector<int32_t> many_fids(many_groups.size(), -1);
  ASSERT_EQ(FLC_BuildFoldIds(static_cast<int64_t>(many_groups.size()), 70, C_API_CV_FOLD_GROUP, 0, 0,
                             nullptr, many_groups.data(), many_fids.data()),
            0);
  std::vector<int64_t> fold_counts(70, 0);
  for (int32_t f : many_fids) {
    ASSERT_GE(f, 0);
    ASSERT_LT(f, 70);
    fold_counts[f] += 1;
  }
  for (int64_t c : fold_counts) {
    EXPECT_GT(c, 0);
  }

  // Fewer unique groups than nfold must fail cleanly.
  std::vector<int64_t> two_groups(20, 0);
  two_groups[19] = 1;
  std::vector<int32_t> bad_fids(20);
  EXPECT_EQ(FLC_BuildFoldIds(20, 3, C_API_CV_FOLD_GROUP, 0, 0, nullptr, two_groups.data(), bad_fids.data()), -1);
}

TEST(CVFolds, BuildFoldIdsFromDatasetLabelsAndGroups) {
  constexpr int32_t kRows = 60;
  constexpr int32_t kCols = 4;
  std::vector<float> X(static_cast<size_t>(kRows) * kCols, 1.0f);
  std::vector<float> y(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    y[i] = static_cast<float>(i % 3);
  }
  std::vector<int32_t> query_counts(12, 5);  // 12 queries of 5 rows = 60 rows

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, "verbose=-1", nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "group", query_counts.data(), static_cast<int>(query_counts.size()),
                                C_API_DTYPE_INT32),
            0);

  std::vector<int32_t> fids_stratified(kRows, -1);
  ASSERT_EQ(FLC_BuildFoldIdsFromDataset(ds, 4, C_API_CV_FOLD_STRATIFIED, 1, 7, fids_stratified.data()), 0);
  std::vector<int64_t> counts(4, 0);
  for (int32_t f : fids_stratified) {
    ASSERT_GE(f, 0);
    ASSERT_LT(f, 4);
    counts[f] += 1;
  }
  EXPECT_EQ(counts, (std::vector<int64_t>{15, 15, 15, 15}));

  std::vector<int32_t> fids_grp(kRows, -1);
  ASSERT_EQ(FLC_BuildFoldIdsFromDataset(ds, 4, C_API_CV_FOLD_GROUP, 0, 0, fids_grp.data()), 0);
  for (int q = 0; q < 12; ++q) {
    for (int r = 1; r < 5; ++r) {
      EXPECT_EQ(fids_grp[q * 5 + r], fids_grp[q * 5]);
    }
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}
