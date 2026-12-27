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
