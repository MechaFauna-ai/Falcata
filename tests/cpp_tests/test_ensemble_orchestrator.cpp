/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/row_mult.hpp>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif  // USE_CUDA

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

struct DatasetGuard {
  DatasetHandle h = nullptr;
  DatasetGuard() = default;
  explicit DatasetGuard(DatasetHandle handle) : h(handle) {}
  DatasetGuard(const DatasetGuard&) = delete;
  DatasetGuard& operator=(const DatasetGuard&) = delete;
  DatasetGuard(DatasetGuard&& other) noexcept : h(other.h) { other.h = nullptr; }
  DatasetGuard& operator=(DatasetGuard&& other) noexcept {
    if (this != &other) {
      if (h != nullptr) FLC_DatasetFree(h);
      h = other.h;
      other.h = nullptr;
    }
    return *this;
  }
  ~DatasetGuard() {
    if (h != nullptr) FLC_DatasetFree(h);
  }
};

struct BoosterVecGuard {
  std::vector<BoosterHandle> handles;
  explicit BoosterVecGuard(size_t n) : handles(n, nullptr) {}
  BoosterVecGuard(const BoosterVecGuard&) = delete;
  BoosterVecGuard& operator=(const BoosterVecGuard&) = delete;
  BoosterVecGuard(BoosterVecGuard&& other) noexcept : handles(std::move(other.handles)) {}
  BoosterVecGuard& operator=(BoosterVecGuard&& other) noexcept {
    if (this != &other) {
      for (BoosterHandle h : handles) {
        if (h != nullptr) FLC_BoosterFree(h);
      }
      handles = std::move(other.handles);
    }
    return *this;
  }
  ~BoosterVecGuard() {
    for (BoosterHandle h : handles) {
      if (h != nullptr) FLC_BoosterFree(h);
    }
  }
};

DatasetGuard MakeSyntheticDataset(int32_t n_rows, int32_t n_cols, int task, int num_class,
                                  std::vector<double>* out_y_f64 = nullptr,
                                  std::vector<float>* out_X_f32 = nullptr) {
  std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  std::vector<float> y(static_cast<size_t>(n_rows));
  if (out_y_f64 != nullptr) out_y_f64->resize(static_cast<size_t>(n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    for (int32_t j = 0; j < n_cols; ++j) {
      const double v = std::sin(static_cast<double>(i + 1) * (0.17 * (j + 1))) +
                       0.3 * std::cos(static_cast<double>(i * 3 + j * 7) * 0.11);
      X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] = static_cast<float>(v);
    }
    const double x0 = X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 0];
    const double x1 = X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 1];
    double yv = 0.0;
    if (task == 0) {
      yv = std::exp(0.7 * x0 - 0.4 * x1 + 1.2) + 0.1 * static_cast<double>(i % 5);
    } else if (task == 1) {
      yv = (0.8 * x0 - 0.6 * x1 > 0.1) ? 1.0 : 0.0;
    } else {
      const double s = 1.2 * x0 - 0.9 * x1;
      int cls = 0;
      if (s > 0.4) {
        cls = std::min(num_class - 1, 2);
      } else if (s > -0.4) {
        cls = 1;
      }
      yv = static_cast<double>(cls);
    }
    y[static_cast<size_t>(i)] = static_cast<float>(yv);
    if (out_y_f64 != nullptr) (*out_y_f64)[static_cast<size_t>(i)] = yv;
  }
  if (out_X_f32 != nullptr) *out_X_f32 = X;
  DatasetGuard g;
  EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, n_rows, n_cols, 1,
                                     "verbose=-1 min_data_in_leaf=5", nullptr, &g.h),
            0);
  EXPECT_EQ(FLC_DatasetSetField(g.h, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0);
  return g;
}

std::vector<uint8_t> MakeRepeatedFolds(int32_t n_rows, int nfold, int n_repeats) {
  std::vector<uint8_t> fids(static_cast<size_t>(n_repeats) * static_cast<size_t>(n_rows));
  for (int r = 0; r < n_repeats; ++r) {
    for (int32_t i = 0; i < n_rows; ++i) {
      fids[static_cast<size_t>(r) * static_cast<size_t>(n_rows) + static_cast<size_t>(i)] =
          static_cast<uint8_t>((i + r * 2) % nfold);
    }
  }
  return fids;
}

}  // namespace

TEST(EnsembleOrchestrator, RepeatedCVCPUAllAtOnceAndByFamilyParityAnd3RepeatBitExactness) {
  constexpr int32_t kRows = 180;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kRepeats = 3;
  constexpr int kFamilies = 3;

  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1);
  std::vector<uint8_t> rep_fids = MakeRepeatedFolds(kRows, kFolds, kRepeats);

  const char* ovs[kFamilies] = {
      "num_leaves=7 learning_rate=0.1",
      "num_leaves=15 learning_rate=0.08 extra_trees=true",
      "num_leaves=7 learning_rate=0.12 colsample_bytree=0.8",
  };
  int spec_indices[kFamilies] = {0, 2, 5};
  int fam_iters[kFamilies] = {12, 10, 14};
  int fam_es[kFamilies] = {0, 0, 0};
  int32_t arch_ids[kFamilies] = {0, 1, 0};
  uint8_t deferred[kFamilies] = {0, 0, 0};

  // Run all_at_once across 3 repeats
  BoosterVecGuard b_all(kFamilies * kRepeats * kFolds);
  std::vector<int> best_all(kFamilies * kRepeats * kFolds, -1);
  int num_b_all[kFamilies] = {};
  std::vector<double> oof_all(static_cast<size_t>(kRows) * kFamilies, 0.0);
  int comp_all = 0, tl_all = -1;
  double train_s_all[kFamilies] = {};
  int64_t trees_all[kFamilies] = {}, eff_all[kFamilies] = {};
  double vram_all[kFamilies] = {};
  double batch_wall_all = 0.0;

  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, spec_indices, fam_iters, fam_es, arch_ids, deferred,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                12, 0, 42, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                b_all.handles.data(), best_all.data(), num_b_all,
                oof_all.data(), static_cast<int64_t>(oof_all.size()),
                &comp_all, &tl_all, train_s_all, trees_all, eff_all, vram_all,
                &batch_wall_all, nullptr, nullptr),
            0);

  EXPECT_EQ(comp_all, kRepeats);
  EXPECT_EQ(tl_all, 0);
  EXPECT_GE(batch_wall_all, 0.0);
  for (int p = 0; p < kFamilies; ++p) {
    EXPECT_EQ(num_b_all[p], kRepeats * kFolds);
    EXPECT_GT(trees_all[p], 0);
    EXPECT_GT(eff_all[p], 0);
  }

  // Run by_family on identical inputs & verify exact bit-level OOF parity.
  BoosterVecGuard b_bf(kFamilies * kRepeats * kFolds);
  std::vector<int> best_bf(kFamilies * kRepeats * kFolds, -1);
  int num_b_bf[kFamilies] = {};
  std::vector<double> oof_bf(static_cast<size_t>(kRows) * kFamilies, 0.0);
  int comp_bf = 0, tl_bf = -1;

  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, spec_indices, fam_iters, fam_es, arch_ids, deferred,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/1, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                12, 0, 42, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                b_bf.handles.data(), best_bf.data(), num_b_bf,
                oof_bf.data(), static_cast<int64_t>(oof_bf.size()),
                &comp_bf, &tl_bf, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);

  EXPECT_EQ(comp_bf, kRepeats);
  EXPECT_EQ(tl_bf, 0);
  for (size_t i = 0; i < oof_all.size(); ++i) {
    EXPECT_DOUBLE_EQ(oof_all[i], oof_bf[i]);
  }

  // Verify 3-repeat averaging matches sum(oof_r * (1.0 / 3.0)) bit-for-bit.
  std::vector<double> oof_ref(static_cast<size_t>(kRows) * kFamilies, 0.0);
  const double inv3 = 1.0 / 3.0;
  for (int r = 0; r < kRepeats; ++r) {
    BoosterVecGuard b_r(kFamilies * kFolds);
    std::vector<double> oof_r(static_cast<size_t>(kRows) * kFamilies, 0.0);
    ASSERT_EQ(FLC_EnsembleTrainGroup(
                  ds.h, nullptr, 0, nullptr,
                  "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                  kFamilies, ovs, spec_indices, fam_iters, fam_es, arch_ids, deferred,
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                  kFolds, 1, rep_fids.data() + static_cast<size_t>(r) * kRows, kRows,
                  nullptr, nullptr, 0, nullptr, 0, 0,
                  0, 0, 0, 1, 12, 0, 42, r * 10007, 0, 0.0, 1.0, 0, nullptr,
                  b_r.handles.data(), nullptr, nullptr,
                  oof_r.data(), static_cast<int64_t>(oof_r.size()),
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr),
              0);
    for (size_t i = 0; i < oof_ref.size(); ++i) {
      oof_ref[i] += oof_r[i] * inv3;
    }
  }
  for (size_t i = 0; i < oof_all.size(); ++i) {
    EXPECT_DOUBLE_EQ(oof_all[i], oof_ref[i]);
  }
}

TEST(EnsembleOrchestrator, BatchedMulticlassAndNumClassValidation) {
  constexpr int32_t kRows = 150;
  constexpr int32_t kCols = 5;
  constexpr int kFolds = 3;
  constexpr int kClasses = 3;
  constexpr int kFamilies = 2;

  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses);
  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, kFolds, 1);
  const char* ovs[kFamilies] = {"num_leaves=7 learning_rate=0.1", "num_leaves=11 learning_rate=0.08"};

  // Valid batched multiclass (use_fold_members=0, num_class=3) must stay strictly in bounds and produce finite OOF.
  BoosterVecGuard boosters(kFamilies * kFolds);
  int num_b[kFamilies] = {};
  std::vector<double> oof(static_cast<size_t>(kRows) * kFamilies * kClasses, 0.0);
  int comp_reps = 0;
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=multiclass num_class=3 verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, kClasses,
                8, 0, 42, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                boosters.handles.data(), nullptr, num_b,
                oof.data(), static_cast<int64_t>(oof.size()),
                &comp_reps, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  EXPECT_EQ(comp_reps, 1);
  for (int p = 0; p < kFamilies; ++p) EXPECT_EQ(num_b[p], kFolds);
  for (double v : oof) EXPECT_TRUE(std::isfinite(v));

  // Mismatched num_class=1 with multiclass objective must fail cleanly before training.
  BoosterVecGuard b_bad(kFamilies * kFolds);
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=multiclass num_class=3 verbose=-1 num_threads=2",
                kFamilies, ovs, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                0, 0, 0, /*num_class=*/1, 8, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b_bad.handles.data(), nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);
}

TEST(EnsembleOrchestrator, Log1pDuanSmearingAndFeatureMasksAndLazyTomek) {
  constexpr int32_t kRows = 150;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kRepeats = 2;
  constexpr int kFamilies = 2;

  std::vector<double> y_orig;
  DatasetGuard ds_raw = MakeSyntheticDataset(kRows, kCols, /*task=*/0, /*num_class=*/1, &y_orig);
  std::vector<double> y_log(kRows);
  std::vector<float> y_log_f32(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    y_log[static_cast<size_t>(i)] = std::log1p(y_orig[static_cast<size_t>(i)]);
    y_log_f32[static_cast<size_t>(i)] = static_cast<float>(y_log[static_cast<size_t>(i)]);
  }
  ASSERT_EQ(FLC_DatasetSetField(ds_raw.h, "label", y_log_f32.data(), kRows, C_API_DTYPE_FLOAT32), 0);

  std::vector<uint8_t> rep_fids = MakeRepeatedFolds(kRows, kFolds, kRepeats);
  uint8_t masks[kFamilies * kCols] = {
      1, 1, 1, 1, 0, 0,
      1, 1, 0, 1, 1, 1,
  };
  const char* ovs[kFamilies] = {"num_leaves=7 learning_rate=0.1", "num_leaves=15 learning_rate=0.1"};

  BoosterVecGuard boosters(kFamilies * kRepeats * kFolds);
  int num_b[kFamilies] = {};
  std::vector<double> oof(static_cast<size_t>(kRows) * kFamilies, 0.0);
  double duan_params[kFamilies * kRepeats * 3] = {};
  int duan_counts[kFamilies] = {};
  int comp_reps = 0;

  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds_raw.h, nullptr, 0, nullptr,
                "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, masks, kCols,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                10, 0, 7, 0, /*seed_mode=*/0, 0.0, 1.0,
                /*apply_duan_smearing=*/1, y_log.data(),
                boosters.handles.data(), nullptr, num_b,
                oof.data(), static_cast<int64_t>(oof.size()),
                &comp_reps, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, duan_params, duan_counts),
            0);

  EXPECT_EQ(comp_reps, kRepeats);
  for (int p = 0; p < kFamilies; ++p) {
    EXPECT_EQ(num_b[p], kRepeats * kFolds);
    EXPECT_EQ(duan_counts[p], kRepeats);
    for (int r = 0; r < kRepeats; ++r) {
      const size_t off = static_cast<size_t>((p * kRepeats + r) * 3);
      EXPECT_GT(duan_params[off + 0], 0.0);
      EXPECT_TRUE(std::isfinite(duan_params[off + 0]));
      EXPECT_LT(duan_params[off + 1], duan_params[off + 2]);
    }
  }
  for (double v : oof) EXPECT_TRUE(std::isfinite(v));

  // Lazy per-repeat CV-clean Tomek links on binary dataset.
  std::vector<float> X_bin;
  DatasetGuard ds_bin = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1, nullptr, &X_bin);
  uint8_t apply_tomek[kFamilies] = {1, 0};
  BoosterVecGuard b_tk(kFamilies * kRepeats * kFolds);
  std::vector<double> oof_tk(static_cast<size_t>(kRows) * kFamilies, 0.0);
  int comp_tk = 0;
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds_bin.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, apply_tomek, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, X_bin.data(), kCols, /*tomek_device_type=*/1,
                0, 0, 0, 1, 8, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b_tk.handles.data(), nullptr, nullptr,
                oof_tk.data(), static_cast<int64_t>(oof_tk.size()),
                &comp_tk, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  EXPECT_EQ(comp_tk, kRepeats);
  for (double v : oof_tk) EXPECT_TRUE(std::isfinite(v));
}

TEST(EnsembleOrchestrator, MulticlassAndNestedFoldDatasets) {
  constexpr int32_t kRows = 150;
  constexpr int32_t kCols = 5;
  constexpr int kFolds = 3;
  constexpr int kClasses = 3;
  constexpr int kFamilies = 2;

  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses);
  DatasetGuard ds_f0 = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses);
  DatasetGuard ds_f1 = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses);
  DatasetGuard ds_f2 = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses);
  DatasetHandle nested[kFolds] = {ds_f0.h, ds_f1.h, ds_f2.h};

  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, kFolds, 1);
  const char* ovs[kFamilies] = {"num_leaves=7 learning_rate=0.1", "num_leaves=11 learning_rate=0.1"};

  BoosterVecGuard boosters(kFamilies * kFolds);
  int num_b[kFamilies] = {};
  std::vector<double> oof(static_cast<size_t>(kRows) * kFamilies * kClasses, 0.0);
  int64_t eff_trees[kFamilies] = {};
  int comp_reps = 0;

  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nested, kFolds, nullptr,
                "objective=multiclass num_class=3 verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/1, kClasses,
                8, 0, 123, 0, /*seed_mode=*/1, 0.0, 1.0, 0, nullptr,
                boosters.handles.data(), nullptr, num_b,
                oof.data(), static_cast<int64_t>(oof.size()),
                &comp_reps, nullptr, nullptr, nullptr, eff_trees, nullptr,
                nullptr, nullptr, nullptr),
            0);

  EXPECT_EQ(comp_reps, 1);
  for (int p = 0; p < kFamilies; ++p) {
    EXPECT_EQ(num_b[p], kFolds);
    EXPECT_EQ(eff_trees[p], kFolds * 8 * kClasses);
  }
  for (double v : oof) EXPECT_TRUE(std::isfinite(v));
}

TEST(EnsembleOrchestrator, TimeLimitAbortsSecondRepeatAndZeroCompletedOnTinyBudget) {
  constexpr int32_t kRows = 160;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kRepeats = 3;
  constexpr int kFamilies = 4;

  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1);
  std::vector<uint8_t> rep_fids = MakeRepeatedFolds(kRows, kFolds, kRepeats);
  int32_t arch_ids[kFamilies] = {0, 0, 1, 2};
  uint8_t deferred[kFamilies] = {0, 0, 0, 1};

  BoosterVecGuard boosters(kFamilies * kRepeats * kFolds);
  int num_b[kFamilies] = {};
  std::vector<double> oof(static_cast<size_t>(kRows) * kFamilies, 0.0);
  int comp_reps = 0;
  int tl_reached = 0;

  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, nullptr, nullptr, nullptr, nullptr, arch_ids, deferred,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                10, 0, 42, 0, /*seed_mode=*/0,
                /*time_limit_sec=*/5.0, /*min_repeat_remaining_sec=*/10.0,
                0, nullptr,
                boosters.handles.data(), nullptr, num_b,
                oof.data(), static_cast<int64_t>(oof.size()),
                &comp_reps, &tl_reached, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);

  EXPECT_EQ(comp_reps, 1);
  EXPECT_EQ(tl_reached, 1);
  for (int p = 0; p < kFamilies; ++p) {
    EXPECT_EQ(num_b[p], kFolds);
    for (int k = kFolds; k < kRepeats * kFolds; ++k) {
      EXPECT_EQ(boosters.handles[static_cast<size_t>(p * kRepeats * kFolds + k)], nullptr);
    }
  }
}

TEST(EnsembleOrchestrator, Stage1HalvingPromotesDiverseTopK) {
  constexpr int32_t kRows = 180;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kFamilies = 6;
  constexpr int kTopK = 3;

  std::vector<double> y_f64;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1, &y_f64);
  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, kFolds, 1);

  const char* ovs[kFamilies] = {
      "num_leaves=7 learning_rate=0.1",
      "num_leaves=15 learning_rate=0.05",
      "num_leaves=7 extra_trees=true learning_rate=0.1",
      "num_leaves=15 extra_trees=true learning_rate=0.08",
      "boosting=rf bagging_fraction=0.8 bagging_freq=1 num_leaves=15",
      "boosting=dart learning_rate=0.1 num_leaves=7",
  };
  int32_t arch_ids[kFamilies] = {0, 0, 1, 1, 4, 3};
  uint8_t deferred[kFamilies] = {0, 0, 0, 0, 0, 1};

  double pilot_losses[kFamilies] = {};
  int32_t selected[kTopK] = {};
  int num_selected = 0;
  double wall_s = 0.0;
  int tl_reached = -1;

  ASSERT_EQ(FLC_EnsembleRunStage1Halving(
                ds.h, nullptr, 0,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, arch_ids, deferred,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, fids.data(), kRows, y_f64.data(),
                nullptr, nullptr,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                100, 15, /*stage1_rounds=*/12, /*stage1_early_stopping=*/5,
                42, 20011, /*seed_mode=*/0, /*time_limit_sec=*/0.0,
                /*stage1_metric_kind=*/2, /*sigmoid=*/1.0, kTopK, /*min_per_archetype=*/1,
                2, pilot_losses, selected, &num_selected, &wall_s, &tl_reached),
            0);

  EXPECT_EQ(num_selected, kTopK);
  EXPECT_EQ(tl_reached, 0);
  EXPECT_GE(wall_s, 0.0);
  for (int p = 0; p < kFamilies; ++p) {
    EXPECT_TRUE(std::isfinite(pilot_losses[p]));
  }
  std::vector<int32_t> sel_vec(selected, selected + num_selected);
  std::sort(sel_vec.begin(), sel_vec.end());
  EXPECT_EQ(std::unique(sel_vec.begin(), sel_vec.end()), sel_vec.end());
  EXPECT_GE(sel_vec.front(), 0);
  EXPECT_LT(sel_vec.back(), kFamilies);
}

TEST(EnsembleOrchestrator, ByFamilyEarlyStoppingParamFallbackAnd256FoldsAndMetricParity) {
  constexpr int32_t kRows = 120;
  constexpr int32_t kCols = 5;
  constexpr int kFolds = 3;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1);
  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, kFolds, 1);

  // early_stopping_round in base_params honored when default_early_stopping_rounds == 0 in by_family mode.
  BoosterVecGuard b_es(kFolds);
  int best_es[kFolds] = {};
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary early_stopping_round=2 verbose=-1 num_threads=2 min_data_in_leaf=5",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/1, /*is_cuda=*/0, /*use_fold_members=*/0, 1,
                40, /*default_es=*/0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b_es.handles.data(), best_es, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  bool any_best_pos = false;
  for (int f = 0; f < kFolds; ++f) {
    if (best_es[f] > 0) any_best_pos = true;
  }
  EXPECT_TRUE(any_best_pos);

  // Inherited per-family metric=auc in all_at_once matches by_family.
  const char* ov_auc[2] = {"metric=auc num_leaves=7", "num_leaves=7"};
  BoosterVecGuard b_p(2 * kFolds), b_f(2 * kFolds);
  int best_p[2 * kFolds] = {}, best_f[2 * kFolds] = {};
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                2, ov_auc, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                0, 0, 0, 1, 25, 3, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b_p.handles.data(), best_p, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary verbose=-1 num_threads=2 min_data_in_leaf=5",
                2, ov_auc, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, 1, fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                1, 0, 0, 1, 25, 3, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b_f.handles.data(), best_f, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  for (int k = 0; k < 2 * kFolds; ++k) {
    EXPECT_EQ(best_p[k], best_f[k]);
  }

  // nfold=256 (all 256 uint8 fold values) works cleanly when Tomek exemption is not used.
  DatasetGuard ds256 = MakeSyntheticDataset(256, 3, /*task=*/0, 1);
  std::vector<uint8_t> fids256(256);
  std::iota(fids256.begin(), fids256.end(), uint8_t{0});
  BoosterVecGuard b256(256);
  std::vector<double> oof256(256, 0.0);
  int comp256 = 0;
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds256.h, nullptr, 0, nullptr,
                "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                256, 1, fids256.data(), 256,
                nullptr, nullptr, 0, nullptr, 0, 0,
                1, 0, 0, 1, 2, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                b256.handles.data(), nullptr, nullptr, oof256.data(), 256,
                &comp256, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  EXPECT_EQ(comp256, 1);
  for (double v : oof256) EXPECT_TRUE(std::isfinite(v));
}

TEST(EnsembleOrchestrator, PruneIncompleteFamiliesScalarAndMulticlassAndInPlace) {
  constexpr int64_t kRows = 4;
  constexpr int kFams = 5;
  constexpr int kFolds = 3;
  std::vector<double> oof(static_cast<size_t>(kRows * kFams), 0.0);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int f = 0; f < kFams; ++f) {
      oof[static_cast<size_t>(i * kFams + f)] = static_cast<double>(i * 10 + f);
    }
  }
  oof[static_cast<size_t>(2 * kFams + 1)] = std::numeric_limits<double>::quiet_NaN();

  uint8_t is_non_tree[kFams] = {0, 0, 0, 0, 1};
  int offsets[kFams + 1] = {0, 3, 6, 9, 12, 12};
  int tree_counts[12] = {
      20, 22, 18,
      10, 10, 10,
      15, 0, 15,
      2, 100, 100,
  };

  int32_t kept[kFams] = {};
  int num_kept = -1;
  std::vector<double> compacted(static_cast<size_t>(kRows * kFams), -1.0);
  ASSERT_EQ(FLC_EnsemblePruneIncompleteFamilies(
                oof.data(), kRows, kFams, /*num_classes=*/1, kFolds,
                is_non_tree, offsets, tree_counts, 0.25, 2,
                kept, &num_kept, compacted.data()),
            0);
  ASSERT_EQ(num_kept, 2);
  EXPECT_EQ(kept[0], 0);
  EXPECT_EQ(kept[1], 4);
  for (int64_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(compacted[static_cast<size_t>(i * 2 + 0)], static_cast<double>(i * 10 + 0));
    EXPECT_DOUBLE_EQ(compacted[static_cast<size_t>(i * 2 + 1)], static_cast<double>(i * 10 + 4));
  }

  // Test in-place compaction on multiclass [kRows, 3, 2] keeping families {0, 2}
  constexpr int kMcFams = 3;
  constexpr int kC = 2;
  std::vector<double> oof_mc(static_cast<size_t>(kRows * kMcFams * kC));
  for (int64_t i = 0; i < kRows; ++i) {
    for (int f = 0; f < kMcFams; ++f) {
      for (int c = 0; c < kC; ++c) {
        oof_mc[static_cast<size_t>((i * kMcFams + f) * kC + c)] = static_cast<double>(i * 100 + f * 10 + c);
      }
    }
  }
  int mc_offsets[kMcFams + 1] = {0, 3, 5, 8};
  int mc_counts[8] = {10, 12, 11, 10, 10, 8, 9, 8};
  int32_t mc_kept[kMcFams] = {};
  int mc_n_kept = 0;
  ASSERT_EQ(FLC_EnsemblePruneIncompleteFamilies(
                oof_mc.data(), kRows, kMcFams, kC, kFolds,
                nullptr, mc_offsets, mc_counts, 0.25, 2,
                mc_kept, &mc_n_kept, oof_mc.data()),
            0);
  ASSERT_EQ(mc_n_kept, 2);
  EXPECT_EQ(mc_kept[0], 0);
  EXPECT_EQ(mc_kept[1], 2);
  for (int64_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(oof_mc[static_cast<size_t>((i * 2 + 0) * kC + 0)], static_cast<double>(i * 100 + 0));
    EXPECT_DOUBLE_EQ(oof_mc[static_cast<size_t>((i * 2 + 0) * kC + 1)], static_cast<double>(i * 100 + 1));
    EXPECT_DOUBLE_EQ(oof_mc[static_cast<size_t>((i * 2 + 1) * kC + 0)], static_cast<double>(i * 100 + 20));
    EXPECT_DOUBLE_EQ(oof_mc[static_cast<size_t>((i * 2 + 1) * kC + 1)], static_cast<double>(i * 100 + 21));
  }

  // Fallback to complete_specs when all complete families are imbalanced
  int fb_offsets[2] = {0, 3};
  int fb_counts[3] = {1, 100, 100};
  double fb_oof[4] = {1.0, 2.0, 3.0, 4.0};
  int32_t fb_kept[1] = {};
  int fb_n_kept = 0;
  ASSERT_EQ(FLC_EnsemblePruneIncompleteFamilies(
                fb_oof, 4, 1, 1, 3, nullptr, fb_offsets, fb_counts, 0.25, 1,
                fb_kept, &fb_n_kept, nullptr),
            0);
  ASSERT_EQ(fb_n_kept, 1);
  EXPECT_EQ(fb_kept[0], 0);
}

#ifndef USE_CUDA
TEST(EnsembleOrchestrator, RejectsCudaInABuildWithoutCuda) {
  constexpr int32_t kRows = 60;
  constexpr int32_t kCols = 4;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1);
  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, 3, 1);
  BoosterHandle out_b[3] = {};
  for (int is_cuda : {0, 1}) {
    const int ret = FLC_EnsembleTrainGroup(
        ds.h, nullptr, 0, nullptr, "objective=binary verbose=-1",
        1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
        0, is_cuda, 0, 1, 5, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
        out_b, nullptr, nullptr, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr);
    EXPECT_EQ(ret, is_cuda ? -1 : 0);
    if (is_cuda) {
      EXPECT_NE(std::string(FLC_GetLastError()).find("CUDA Tree Learner was not enabled"), std::string::npos);
    }
    for (BoosterHandle& b : out_b) {
      if (b != nullptr) {
        FLC_BoosterFree(b);
        b = nullptr;
      }
    }
  }
}
#endif  // USE_CUDA

TEST(EnsembleOrchestrator, RejectsInvalidArgumentsMetricsAndImmutableOverrides) {
  constexpr int32_t kRows = 60;
  constexpr int32_t kCols = 4;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1);
  std::vector<uint8_t> fids = MakeRepeatedFolds(kRows, 3, 1);
  BoosterHandle out_b[3] = {};
  double oof_small[10] = {};

  // OOF buffer too small
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr, "objective=binary verbose=-1",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
                0, 0, 0, 1, 5, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                out_b, nullptr, nullptr, oof_small, 10,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);
  EXPECT_EQ(out_b[0], nullptr);

  // Invalid seed_mode
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr, "objective=binary verbose=-1",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
                0, 0, 0, 1, 5, 0, 42, 0, 99, 0.0, 1.0, 0, nullptr,
                out_b, nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);

  // Unsupported fold validation metric rejected
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr, "objective=binary metric=binary_error verbose=-1",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
                1, 0, 0, 1, 5, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                out_b, nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);

  // Multiple fold validation metrics rejected
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr, "objective=binary metric=auc,binary_logloss verbose=-1",
                1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
                1, 0, 0, 1, 5, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                out_b, nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);

  // Immutable dataset override in by_family mode rejected
  const char* bad_ov[1] = {"max_bin=2"};
  EXPECT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr, "objective=binary verbose=-1",
                1, bad_ov, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                3, 1, fids.data(), kRows, nullptr, nullptr, 0, nullptr, 0, 0,
                1, 0, 0, 1, 5, 0, 42, 0, 0, 0.0, 1.0, 0, nullptr,
                out_b, nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            -1);

  // Invalid min_median_ratio in prune
  int32_t kept[1] = {};
  int n_kept = 0;
  double dummy[2] = {1.0, 2.0};
  int offsets[2] = {0, 0};
  EXPECT_EQ(FLC_EnsemblePruneIncompleteFamilies(
                dummy, 2, 1, 1, 2, nullptr, offsets, nullptr, -0.1, 1, kept, &n_kept, nullptr),
            -1);
  EXPECT_EQ(FLC_EnsemblePruneIncompleteFamilies(
                dummy, 2, 1, 1, 2, nullptr, offsets, nullptr, 1.5, 1, kept, &n_kept, nullptr),
            -1);
}

#ifdef USE_CUDA
TEST(EnsembleOrchestrator, CUDAGroupTrainingAndStage1Parity) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "No CUDA device available on this host";
  }

  constexpr int32_t kRows = 200;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kRepeats = 2;
  constexpr int kFamilies = 3;

  std::vector<double> y_f64;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/1, /*num_class=*/1, &y_f64);
  std::vector<uint8_t> rep_fids = MakeRepeatedFolds(kRows, kFolds, kRepeats);
  const char* ovs[kFamilies] = {
      "num_leaves=7 learning_rate=0.1",
      "num_leaves=15 learning_rate=0.08",
      "num_leaves=7 learning_rate=0.12 extra_trees=true",
  };
  int32_t arch_ids[kFamilies] = {0, 0, 1};

  BoosterVecGuard b_cuda(kFamilies * kRepeats * kFolds);
  int num_b[kFamilies] = {};
  std::vector<double> oof_cuda(static_cast<size_t>(kRows) * kFamilies, 0.0);
  int comp_reps = 0;
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary device_type=cuda verbose=-1 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/1, /*use_fold_members=*/0, /*num_class=*/1,
                10, 0, 42, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                b_cuda.handles.data(), nullptr, num_b,
                oof_cuda.data(), static_cast<int64_t>(oof_cuda.size()),
                &comp_reps, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  EXPECT_EQ(comp_reps, kRepeats);
  for (int p = 0; p < kFamilies; ++p) EXPECT_EQ(num_b[p], kRepeats * kFolds);
  for (double v : oof_cuda) EXPECT_TRUE(std::isfinite(v));

  // Compare against CPU OOF for real numerical parity on standard GBDT family 0.
  BoosterVecGuard b_cpu(kFamilies * kRepeats * kFolds);
  std::vector<double> oof_cpu(static_cast<size_t>(kRows) * kFamilies, 0.0);
  ASSERT_EQ(FLC_EnsembleTrainGroup(
                ds.h, nullptr, 0, nullptr,
                "objective=binary device_type=cpu verbose=-1 num_threads=2 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, kRepeats, rep_fids.data(), kRows,
                nullptr, nullptr, 0, nullptr, 0, 0,
                /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1,
                10, 0, 42, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                b_cpu.handles.data(), nullptr, nullptr,
                oof_cpu.data(), static_cast<int64_t>(oof_cpu.size()),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr),
            0);
  double max_diff_fam0 = 0.0;
  for (int32_t i = 0; i < kRows; ++i) {
    max_diff_fam0 = std::max(max_diff_fam0, std::fabs(oof_cuda[static_cast<size_t>(i) * kFamilies] -
                                                      oof_cpu[static_cast<size_t>(i) * kFamilies]));
  }
  EXPECT_LT(max_diff_fam0, 1e-4);

  // Stage-1 halving on CUDA
  double pilot_losses[kFamilies] = {};
  int32_t selected[2] = {};
  int num_sel = 0;
  ASSERT_EQ(FLC_EnsembleRunStage1Halving(
                ds.h, nullptr, 0,
                "objective=binary device_type=cuda verbose=-1 min_data_in_leaf=5",
                kFamilies, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                kFolds, rep_fids.data(), kRows, y_f64.data(),
                nullptr, nullptr,
                /*batch_mode=*/0, /*is_cuda=*/1, /*use_fold_members=*/0, /*num_class=*/1,
                50, 10, 10, 5, 42, 20011, 0, 0.0, 2, 1.0, 2, 1, 2,
                pilot_losses, selected, &num_sel, nullptr, nullptr),
            0);
  EXPECT_EQ(num_sel, 2);
  for (double l : pilot_losses) EXPECT_TRUE(std::isfinite(l));
}
#endif  // USE_CUDA

namespace {

DatasetGuard MakeImbalancedBinaryDataset(int32_t n_rows, int32_t n_cols, std::vector<float>* out_X) {
  std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  std::vector<float> y(static_cast<size_t>(n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    for (int32_t j = 0; j < n_cols; ++j) {
      const double v = std::sin(static_cast<double>(i + 1) * (0.19 * (j + 1))) +
                       0.35 * std::cos(static_cast<double>(i * 5 + j * 11) * 0.13);
      X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)] = static_cast<float>(v);
    }
    const double x0 = X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 0];
    const double x1 = X[static_cast<size_t>(i) * static_cast<size_t>(n_cols) + 1];
    // ~15-20% positives so both BalancedRUS and BalancedROS resample non-trivially.
    y[static_cast<size_t>(i)] = (x0 * x1 + 0.35 * x0 > 0.65) ? 1.0f : 0.0f;
  }
  if (out_X != nullptr) *out_X = X;
  DatasetGuard g;
  EXPECT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, n_rows, n_cols, 1,
                "max_bin=63 min_data_in_bin=1 verbose=-1", nullptr, &g.h),
            0);
  EXPECT_EQ(FLC_DatasetSetField(g.h, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0);
  return g;
}

std::vector<double> PredictRaw(BoosterHandle booster, const std::vector<float>& X, int32_t n_rows, int32_t n_cols) {
  std::vector<double> out(static_cast<size_t>(n_rows), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(
                booster, X.data(), C_API_DTYPE_FLOAT32, n_rows, n_cols, 1,
                C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=2", &out_len, out.data()),
            0);
  EXPECT_EQ(out_len, static_cast<int64_t>(n_rows));
  return out;
}

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT_EQ(a.size(), b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void VerifyRowPolicyBaggingSeedPrecedence(bool use_cuda) {
  constexpr int32_t kRows = 1200;
  constexpr int32_t kCols = 6;
  std::vector<float> X;
  DatasetGuard ds = MakeImbalancedBinaryDataset(kRows, kCols, &X);

  const std::string base_params =
      use_cuda
          ? "objective=binary device_type=cuda num_leaves=7 learning_rate=0.1 min_data_in_leaf=5 "
            "bagging_seed=77 cuda_plan=auto,nonquant_deterministic:on verbose=-1"
          : "objective=binary device_type=cpu num_leaves=7 learning_rate=0.1 min_data_in_leaf=5 "
            "bagging_seed=77 num_threads=2 verbose=-1";

  const int policies[] = {
      static_cast<int>(Falcata::RowMultPolicy::kSubsample),
      static_cast<int>(Falcata::RowMultPolicy::kBootstrap),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedRUS),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedROS),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedRUSDynamic),
  };
  const double row_params[] = {0.5, 1.0, 1.0, 1.0, 1.0};

  auto run_pair = [&](int policy, double row_param, const char* ov0, const char* ov1,
                      const uint32_t* seeds_ptr) -> std::pair<std::vector<double>, std::vector<double>> {
    const char* ovs[2] = {ov0, ov1};
    const int rps[2] = {policy, policy};
    const int fids[2] = {-1, -1};
    const double rparams[2] = {row_param, row_param};
    const int rstoch[2] = {1, 1};
    const int max_iters[2] = {-1, -1};
    BoosterVecGuard boosters(2);
    int best_iters[2] = {};
    int global_best = 0;
    int completed = 0;
    int rc = -1;
    if (use_cuda) {
#ifdef USE_CUDA
      rc = FLC_EnsembleTrainCUDAEx3(
          ds.h, base_params.c_str(), 2, ovs, rps, fids, rparams, rstoch, seeds_ptr, max_iters,
          nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, 0, 10, 0, 0, 0, 0, 2, 0.0,
          boosters.handles.data(), best_iters, &global_best, &completed,
          nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr);
#else
      ADD_FAILURE() << "CUDA requested in CPU-only build";
      return {};
#endif
    } else {
      rc = FLC_EnsembleTrainCPUEx3(
          ds.h, base_params.c_str(), 2, ovs, rps, fids, rparams, rstoch, seeds_ptr, max_iters,
          nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, 0, 10, 0, 0, 0, 0, 2, 0.0,
          boosters.handles.data(), best_iters, &global_best, &completed,
          nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr);
    }
    if (rc != 0 || boosters.handles[0] == nullptr || boosters.handles[1] == nullptr) {
      ADD_FAILURE() << "Ensemble train failed (rc=" << rc << "): " << FLC_GetLastError();
      return {};
    }
    return {PredictRaw(boosters.handles[0], X, kRows, kCols),
            PredictRaw(boosters.handles[1], X, kRows, kCols)};
  };

  for (size_t idx = 0; idx < 5; ++idx) {
    const int policy = policies[idx];
    const double rparam = row_params[idx];
    const bool is_dyn_rus = (policy == static_cast<int>(Falcata::RowMultPolicy::kBalancedRUSDynamic));

    // 1. Without bagging_seed overrides, distinct member_seeds (including 0) select distinct rows
    //    and are NOT collapsed by base_params' bagging_seed=77.
    const uint32_t seeds_0_9[2] = {0u, 9u};
    const auto base_pair = run_pair(policy, rparam, "", "", seeds_0_9);
    ASSERT_FALSE(base_pair.first.empty());
    EXPECT_GT(MaxAbsDiff(base_pair.first, base_pair.second), 1e-3) << "policy=" << policy;

    // 2. Empty/whitespace bagging_seed overrides (including alias) count as unset.
    const auto empty_pair = run_pair(policy, rparam, "bagging_seed=", "bagging_fraction_seed= ", seeds_0_9);
    ASSERT_FALSE(empty_pair.first.empty());
    EXPECT_DOUBLE_EQ(MaxAbsDiff(base_pair.first, empty_pair.first), 0.0) << "policy=" << policy;
    EXPECT_DOUBLE_EQ(MaxAbsDiff(base_pair.second, empty_pair.second), 0.0) << "policy=" << policy;

    // 3. When member_seeds == nullptr, explicit bagging_seed (and alias) selects the rows,
    //    and omitted overrides fall back to base_params' bagging_seed=77 identically on CPU and CUDA.
    const auto null_ov_0_9 = run_pair(policy, rparam, "bagging_seed=0", "bagging_fraction_seed=9", nullptr);
    ASSERT_FALSE(null_ov_0_9.first.empty());
    EXPECT_DOUBLE_EQ(MaxAbsDiff(null_ov_0_9.first, base_pair.first), 0.0) << "policy=" << policy;
    EXPECT_DOUBLE_EQ(MaxAbsDiff(null_ov_0_9.second, base_pair.second), 0.0) << "policy=" << policy;

    const auto null_base_77 = run_pair(policy, rparam, "", "", nullptr);
    const uint32_t seeds_77[2] = {77u, 77u};
    const auto explicit_77 = run_pair(policy, rparam, "", "", seeds_77);
    ASSERT_FALSE(null_base_77.first.empty());
    EXPECT_DOUBLE_EQ(MaxAbsDiff(null_base_77.first, explicit_77.first), 0.0) << "policy=" << policy;
    EXPECT_DOUBLE_EQ(MaxAbsDiff(null_base_77.second, explicit_77.second), 0.0) << "policy=" << policy;

    // 4. Signed negative bagging_seed (with member_seeds=nullptr) matches bit-cast uint32 member_seed.
    const uint32_t seeds_hi[2] = {0xFFFFFFFFu, 0x80000000u};
    const auto hi_ms = run_pair(policy, rparam, "", "", seeds_hi);
    const auto hi_ov = run_pair(policy, rparam, "bagging_seed=-1", "bagging_seed=-2147483648", nullptr);
    ASSERT_FALSE(hi_ms.first.empty());
    ASSERT_FALSE(hi_ov.first.empty());
    EXPECT_DOUBLE_EQ(MaxAbsDiff(hi_ms.first, hi_ov.first), 0.0) << "policy=" << policy;
    EXPECT_DOUBLE_EQ(MaxAbsDiff(hi_ms.second, hi_ov.second), 0.0) << "policy=" << policy;
    EXPECT_GT(MaxAbsDiff(hi_ms.first, hi_ms.second), 1e-3) << "policy=" << policy;

    // 5. Dynamic RUS gives explicit bagging_seed override precedence over member_seeds;
    //    static policies keep member_seeds independent of per-iteration bagging_seed when supplied.
    const uint32_t seeds_11_12[2] = {11u, 12u};
    const auto both_pair = run_pair(policy, rparam, "bagging_seed=0", "bagging_fraction_seed=9", seeds_11_12);
    ASSERT_FALSE(both_pair.first.empty());
    if (is_dyn_rus) {
      EXPECT_DOUBLE_EQ(MaxAbsDiff(both_pair.first, base_pair.first), 0.0);
      EXPECT_DOUBLE_EQ(MaxAbsDiff(both_pair.second, base_pair.second), 0.0);
    } else {
      const auto ref_11_12 = run_pair(policy, rparam, "", "", seeds_11_12);
      ASSERT_FALSE(ref_11_12.first.empty());
      EXPECT_DOUBLE_EQ(MaxAbsDiff(both_pair.first, ref_11_12.first), 0.0) << "policy=" << policy;
      EXPECT_DOUBLE_EQ(MaxAbsDiff(both_pair.second, ref_11_12.second), 0.0) << "policy=" << policy;
    }
  }
}

void VerifyTrainGroupRowPolicyBaggingSeed(bool use_cuda) {
  constexpr int32_t kRows = 1200;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  std::vector<float> X;
  DatasetGuard ds = MakeImbalancedBinaryDataset(kRows, kCols, &X);
  std::vector<uint8_t> fids(static_cast<size_t>(kRows));
  for (int32_t i = 0; i < kRows; ++i) fids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kFolds);

  const std::string base_params =
      use_cuda
          ? "objective=binary device_type=cuda verbose=-1 min_data_in_leaf=5 bagging_seed=77 "
            "cuda_plan=auto,nonquant_deterministic:on"
          : "objective=binary device_type=cpu verbose=-1 num_threads=2 min_data_in_leaf=5 bagging_seed=77";

  const int policies[] = {
      static_cast<int>(Falcata::RowMultPolicy::kSubsample),
      static_cast<int>(Falcata::RowMultPolicy::kBootstrap),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedRUS),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedROS),
      static_cast<int>(Falcata::RowMultPolicy::kBalancedRUSDynamic),
  };
  const double row_params[] = {0.5, 1.0, 1.0, 1.0, 1.0};

  auto run_group = [&](int policy, double rparam, const char* fam0_ov, int batch_mode,
                       int ens_seed, bool packed) -> std::vector<double> {
    const int n_fam = packed ? 2 : 1;
    const char* ovs[2] = {fam0_ov, "num_leaves=5 learning_rate=0.1"};
    const int32_t arch_ids[2] = {0, 0};
    const int rps[2] = {policy, static_cast<int>(Falcata::RowMultPolicy::kAll)};
    const double rps_param[2] = {rparam, 1.0};
    const int rps_stoch[2] = {1, 1};
    BoosterVecGuard boosters(static_cast<size_t>(n_fam) * kFolds);
    std::vector<double> oof(static_cast<size_t>(kRows) * static_cast<size_t>(n_fam), 0.0);
    EXPECT_EQ(FLC_EnsembleTrainGroup(
                  ds.h, nullptr, 0, nullptr, base_params.c_str(),
                  n_fam, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                  rps, rps_param, rps_stoch, nullptr, nullptr, nullptr, 0,
                  kFolds, 1, fids.data(), kRows,
                  nullptr, nullptr, 0, nullptr, 0, 0,
                  batch_mode, /*is_cuda=*/use_cuda ? 1 : 0, /*use_fold_members=*/0, /*num_class=*/1,
                  10, 0, ens_seed, 0, /*seed_mode=*/0, 0.0, 1.0, 0, nullptr,
                  boosters.handles.data(), nullptr, nullptr,
                  oof.data(), static_cast<int64_t>(oof.size()),
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr),
              0);
    std::vector<double> fam0(static_cast<size_t>(kRows));
    for (int32_t i = 0; i < kRows; ++i) {
      fam0[static_cast<size_t>(i)] = oof[static_cast<size_t>(i) * static_cast<size_t>(n_fam)];
    }
    return fam0;
  };

  for (size_t idx = 0; idx < 5; ++idx) {
    const int policy = policies[idx];
    const double rparam = row_params[idx];

    // Family's own bagging_seed changes OOF and is identical across alone / packed / by_family.
    const auto s9_alone = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1 bagging_seed=9", 0, 1, false);
    const auto s9_packed = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1 bagging_seed=9", 0, 1, true);
    const auto s9_byfam = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1 bagging_seed=9", 1, 1, true);
    const auto s10_alone = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1 bagging_seed=10", 0, 1, false);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(s9_alone, s9_packed), 0.0) << "policy=" << policy;
    EXPECT_DOUBLE_EQ(MaxAbsDiff(s9_alone, s9_byfam), 0.0) << "policy=" << policy;
    EXPECT_GT(MaxAbsDiff(s9_alone, s10_alone), 1e-3) << "policy=" << policy;

    // Without family bagging_seed (or with empty bagging_seed), OOF still varies with ensemble seed.
    const auto def_s1 = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1", 0, 1, false);
    const auto def_s1_empty = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1 bagging_seed=", 0, 1, false);
    const auto def_s2 = run_group(policy, rparam, "num_leaves=7 learning_rate=0.1", 0, 2, false);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(def_s1, def_s1_empty), 0.0) << "policy=" << policy;
    EXPECT_GT(MaxAbsDiff(def_s1, def_s2), 1e-3) << "policy=" << policy;
  }
}

void VerifyMulticlassFoldMembersRowPolicies(bool use_cuda) {
  constexpr int32_t kRows = 450;
  constexpr int32_t kCols = 6;
  constexpr int kFolds = 3;
  constexpr int kClasses = 3;
  std::vector<double> y_f64;
  DatasetGuard ds = MakeSyntheticDataset(kRows, kCols, /*task=*/2, kClasses, &y_f64);
  std::vector<uint8_t> fids(static_cast<size_t>(kRows));
  for (int32_t i = 0; i < kRows; ++i) fids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % kFolds);

  const std::string base_params =
      use_cuda
          ? "objective=multiclass num_class=3 device_type=cuda verbose=-1 min_data_in_leaf=5 "
            "cuda_plan=auto,nonquant_deterministic:on"
          : "objective=multiclass num_class=3 device_type=cpu verbose=-1 num_threads=2 min_data_in_leaf=5";

  auto run_mc = [&](int policy, double rparam, const char* fam_ov, int ens_seed) -> std::vector<double> {
    const char* ovs[1] = {fam_ov};
    const int32_t arch_ids[1] = {0};
    const int rps[1] = {policy};
    const double rps_param[1] = {rparam};
    const int rps_stoch[1] = {1};
    BoosterVecGuard boosters(kFolds);
    std::vector<double> oof(static_cast<size_t>(kRows) * kClasses, 0.0);
    const int rc = FLC_EnsembleTrainGroup(
        ds.h, nullptr, 0, nullptr, base_params.c_str(),
        1, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
        rps, rps_param, rps_stoch, nullptr, nullptr, nullptr, 0,
        kFolds, 1, fids.data(), kRows,
        nullptr, nullptr, 0, nullptr, 0, 0,
        /*batch_mode=*/0, /*is_cuda=*/use_cuda ? 1 : 0, /*use_fold_members=*/1, kClasses,
        8, 0, ens_seed, 0, /*seed_mode=*/1, 0.0, 1.0, 0, nullptr,
        boosters.handles.data(), nullptr, nullptr,
        oof.data(), static_cast<int64_t>(oof.size()),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr);
    if (rc != 0) {
      ADD_FAILURE() << "FLC_EnsembleTrainGroup multiclass failed (rc=" << rc << "): " << FLC_GetLastError();
      return {};
    }
    return oof;
  };

  auto max_diff = [](const std::vector<double>& a, const std::vector<double>& b) -> double {
    if (a.size() != b.size() || a.empty()) {
      ADD_FAILURE() << "OOF size mismatch: " << a.size() << " vs " << b.size();
      return -1.0;
    }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
  };

  const size_t expected_oof = static_cast<size_t>(kRows) * kClasses;
  const auto oof_all = run_mc(static_cast<int>(Falcata::RowMultPolicy::kAll), 1.0, "num_leaves=7 learning_rate=0.1", 1);
  ASSERT_EQ(oof_all.size(), expected_oof);

  const auto oof_sub1 =
      run_mc(static_cast<int>(Falcata::RowMultPolicy::kSubsample), 1.0, "num_leaves=7 learning_rate=0.1", 1);
  ASSERT_EQ(oof_sub1.size(), expected_oof);
  EXPECT_DOUBLE_EQ(max_diff(oof_all, oof_sub1), 0.0);

  for (const auto& pol : std::vector<std::pair<int, double>>{
           {static_cast<int>(Falcata::RowMultPolicy::kBootstrap), 1.0},
           {static_cast<int>(Falcata::RowMultPolicy::kSubsample), 0.5}}) {
    const auto oof_def = run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1", 1);
    const auto oof_empty = run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1 bagging_seed=", 1);
    const auto oof_s2 = run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1", 2);
    const auto oof_b9 = run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1 bagging_seed=9", 1);
    const auto oof_b9_alias =
        run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1 bagging_fraction_seed=9", 1);
    const auto oof_b10 = run_mc(pol.first, pol.second, "num_leaves=7 learning_rate=0.1 bagging_seed=10", 1);
    ASSERT_EQ(oof_def.size(), expected_oof);
    ASSERT_EQ(oof_empty.size(), expected_oof);
    ASSERT_EQ(oof_s2.size(), expected_oof);
    ASSERT_EQ(oof_b9.size(), expected_oof);
    ASSERT_EQ(oof_b9_alias.size(), expected_oof);
    ASSERT_EQ(oof_b10.size(), expected_oof);
    EXPECT_GT(max_diff(oof_def, oof_all), 1e-3) << "policy=" << pol.first;
    EXPECT_DOUBLE_EQ(max_diff(oof_def, oof_empty), 0.0) << "policy=" << pol.first;
    EXPECT_GT(max_diff(oof_def, oof_s2), 1e-3) << "policy=" << pol.first;
    EXPECT_DOUBLE_EQ(max_diff(oof_b9, oof_b9_alias), 0.0) << "policy=" << pol.first;
    EXPECT_GT(max_diff(oof_b9, oof_b10), 1e-3) << "policy=" << pol.first;
  }

  // Unsupported RUS/ROS policies and SetRowMult-incompatible configs must fail upfront.
  {
    const char* ovs[1] = {"num_leaves=7"};
    const int32_t arch_ids[1] = {0};
    const int rus_rp[1] = {static_cast<int>(Falcata::RowMultPolicy::kBalancedRUS)};
    const double rus_param[1] = {1.0};
    const int rus_stoch[1] = {1};
    BoosterVecGuard bad_boosters(kFolds);
    std::vector<double> bad_oof(expected_oof, 0.0);
    EXPECT_NE(FLC_EnsembleTrainGroup(
                  ds.h, nullptr, 0, nullptr, base_params.c_str(),
                  1, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                  rus_rp, rus_param, rus_stoch, nullptr, nullptr, nullptr, 0,
                  kFolds, 1, fids.data(), kRows,
                  nullptr, nullptr, 0, nullptr, 0, 0,
                  0, use_cuda ? 1 : 0, 1, kClasses,
                  4, 0, 1, 0, 1, 0.0, 1.0, 0, nullptr,
                  bad_boosters.handles.data(), nullptr, nullptr,
                  bad_oof.data(), static_cast<int64_t>(bad_oof.size()),
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr),
              0);
  }
  {
    const char* ovs[1] = {"num_leaves=7 tree_mode=vector_leaf"};
    const int32_t arch_ids[1] = {0};
    const int boot_rp[1] = {static_cast<int>(Falcata::RowMultPolicy::kBootstrap)};
    const double boot_param[1] = {1.0};
    const int boot_stoch[1] = {1};
    BoosterVecGuard bad_boosters(kFolds);
    std::vector<double> bad_oof(expected_oof, 0.0);
    EXPECT_NE(FLC_EnsembleTrainGroup(
                  ds.h, nullptr, 0, nullptr, base_params.c_str(),
                  1, ovs, nullptr, nullptr, nullptr, arch_ids, nullptr,
                  boot_rp, boot_param, boot_stoch, nullptr, nullptr, nullptr, 0,
                  kFolds, 1, fids.data(), kRows,
                  nullptr, nullptr, 0, nullptr, 0, 0,
                  0, use_cuda ? 1 : 0, 1, kClasses,
                  4, 0, 1, 0, 1, 0.0, 1.0, 0, nullptr,
                  bad_boosters.handles.data(), nullptr, nullptr,
                  bad_oof.data(), static_cast<int64_t>(bad_oof.size()),
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr),
              0);
  }
}

}  // namespace

TEST(EnsembleOrchestrator, RowPolicyBaggingSeedPrecedenceCPU) {
  VerifyRowPolicyBaggingSeedPrecedence(/*use_cuda=*/false);
  VerifyTrainGroupRowPolicyBaggingSeed(/*use_cuda=*/false);
}

TEST(EnsembleOrchestrator, MulticlassFoldMembersRowPoliciesCPU) {
  VerifyMulticlassFoldMembersRowPolicies(/*use_cuda=*/false);
}

#ifdef USE_CUDA
TEST(EnsembleOrchestrator, RowPolicyBaggingSeedPrecedenceCUDA) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  VerifyRowPolicyBaggingSeedPrecedence(/*use_cuda=*/true);
  VerifyTrainGroupRowPolicyBaggingSeed(/*use_cuda=*/true);
}

TEST(EnsembleOrchestrator, MulticlassFoldMembersRowPoliciesCUDA) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  VerifyMulticlassFoldMembersRowPolicies(/*use_cuda=*/true);
}
#endif  // USE_CUDA
