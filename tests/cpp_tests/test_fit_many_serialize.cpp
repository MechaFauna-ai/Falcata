/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <Falcata/c_api.h>
#include <Falcata/fit_many.h>
#include <gtest/gtest.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {
namespace {

uint64_t TestFnv1a64(const char* data, size_t len) {
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint8_t>(data[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

void RecomputeTrailerChecksum(std::string* buf) {
  ASSERT_GE(buf->size(), sizeof(uint64_t));
  const size_t payload_len = buf->size() - sizeof(uint64_t);
  const uint64_t csum = TestFnv1a64(buf->data(), payload_len);
  std::memcpy(&(*buf)[payload_len], &csum, sizeof(csum));
}

void RunRoundTripForDevice(int32_t device_type) {
  constexpr int32_t kRows = 160;
  constexpr int32_t kFeat = 5;
  constexpr int32_t kModels = 3;

  std::mt19937 rng(1492);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(kRows) * kFeat);
  for (size_t i = 0; i < X.size(); ++i) {
    X[i] = norm(rng);
  }
  // Inject NaNs to exercise default_left routing as well.
  for (int32_t r = 0; r < kRows; r += 11) {
    X[static_cast<size_t>(r) * kFeat + (r % kFeat)] = std::numeric_limits<float>::quiet_NaN();
  }

  std::vector<float> Y(static_cast<size_t>(kModels) * kRows);
  for (int32_t r = 0; r < kRows; ++r) {
    const float x0 = std::isfinite(X[static_cast<size_t>(r) * kFeat]) ? X[static_cast<size_t>(r) * kFeat] : 0.0f;
    const float x1 =
        std::isfinite(X[static_cast<size_t>(r) * kFeat + 1]) ? X[static_cast<size_t>(r) * kFeat + 1] : 0.0f;
    Y[0 * kRows + r] = x0 + 0.5f * x1;
    Y[1 * kRows + r] = (x0 - x1 > 0.0f) ? 1.0f : 0.0f;
    Y[2 * kRows + r] = (x0 + x1 > 0.2f) ? 1.0f : 0.0f;
  }
  const int32_t tasks[kModels] = {kFitManyTaskRegression, kFitManyTaskBinary, kFitManyTaskBinary};
  const uint32_t seeds[kModels] = {11u, 22u, 33u};

  FitManyBinnedHandle binned = nullptr;
  ASSERT_EQ(FLC_FitManyBinnedCreate(X.data(), kRows, kFeat, 64, 1, &binned), 0);
  ASSERT_NE(binned, nullptr);

  for (int32_t learner : {kFitManyLearnerGBDT, kFitManyLearnerRF, kFitManyLearnerExtraTrees}) {
    std::vector<double> imp_gain(static_cast<size_t>(kModels) * kFeat);
    std::vector<double> imp_raw(static_cast<size_t>(kModels) * kFeat);
    std::vector<double> imp_split(static_cast<size_t>(kModels) * kFeat);
    std::vector<int32_t> n_iters(kModels);
    double peak_gpu_mb = 0.0;
    FitManyModelHandle orig = nullptr;

    ASSERT_EQ(FLC_FitManyRun(binned, kModels, Y.data(), tasks, seeds, nullptr, nullptr, nullptr, kFeat, nullptr, 0,
                             nullptr, 0, nullptr, learner, /*n_estimators=*/8, /*max_depth=*/4,
                             /*min_child_samples=*/2, /*learning_rate=*/0.1, /*reg_lambda=*/1.0,
                             /*min_split_gain=*/0.0, /*subsample=*/1.0, /*bootstrap=*/(learner == 1 ? 1 : 0),
                             /*max_features=*/1.0, /*early_stopping_window=*/0, device_type, /*gpu_device_id=*/0,
                             /*num_threads=*/1, /*keep_models=*/1, /*max_active_slots=*/0, imp_gain.data(),
                             imp_raw.data(), imp_split.data(), n_iters.data(), nullptr, nullptr, nullptr, &peak_gpu_mb,
                             &orig),
              0);
    ASSERT_NE(orig, nullptr);

    std::vector<double> preds_orig(static_cast<size_t>(kModels) * kRows);
    std::vector<double> raw_orig(static_cast<size_t>(kModels) * kRows);
    ASSERT_EQ(FLC_FitManyModelPredict(orig, X.data(), kRows, /*raw_score=*/0, 1, preds_orig.data()), 0);
    ASSERT_EQ(FLC_FitManyModelPredict(orig, X.data(), kRows, /*raw_score=*/1, 1, raw_orig.data()), 0);

    int32_t n_paths_orig = 0;
    int32_t n_entries_orig = 0;
    ASSERT_EQ(FLC_FitManyExportPaths(orig, &n_paths_orig, &n_entries_orig, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, nullptr),
              0);
    std::vector<int32_t> p_midx_orig(static_cast<size_t>(n_paths_orig));
    std::vector<int32_t> p_tidx_orig(static_cast<size_t>(n_paths_orig));
    std::vector<double> p_val_orig(static_cast<size_t>(n_paths_orig));
    std::vector<int32_t> p_w_orig(static_cast<size_t>(n_paths_orig));
    std::vector<int32_t> p_indptr_orig(static_cast<size_t>(n_paths_orig) + 1);
    std::vector<int32_t> p_feat_orig(static_cast<size_t>(n_entries_orig));
    std::vector<int8_t> p_sign_orig(static_cast<size_t>(n_entries_orig));
    ASSERT_EQ(FLC_FitManyExportPaths(orig, &n_paths_orig, &n_entries_orig, p_midx_orig.data(), p_tidx_orig.data(),
                                     p_val_orig.data(), p_w_orig.data(), p_indptr_orig.data(), p_feat_orig.data(),
                                     p_sign_orig.data()),
              0);

    // Query required size, then serialize.
    int64_t req_len = 0;
    ASSERT_EQ(FLC_FitManyModelSaveToBuffer(orig, 0, &req_len, nullptr), 0);
    ASSERT_GT(req_len, 32);
    std::vector<char> buf(static_cast<size_t>(req_len));
    int64_t written_len = 0;
    ASSERT_EQ(FLC_FitManyModelSaveToBuffer(orig, req_len, &written_len, buf.data()), 0);
    EXPECT_EQ(written_len, req_len);
    EXPECT_EQ(std::memcmp(buf.data(), "FLFM", 4), 0);

    // Load into an independent handle, then free original BEFORE predicting with loaded handle.
    FitManyModelHandle loaded = nullptr;
    ASSERT_EQ(FLC_FitManyModelLoadFromBuffer(buf.data(), req_len, &loaded), 0);
    ASSERT_NE(loaded, nullptr);
    ASSERT_NE(loaded, orig);
    ASSERT_EQ(FLC_FitManyModelFree(orig), 0);
    orig = nullptr;

    // Query metadata via FLC_FitManyModelGetInfo.
    int32_t info_models = 0;
    int32_t info_features = 0;
    int32_t info_learner = -1;
    int32_t info_trees = 0;
    ASSERT_EQ(FLC_FitManyModelGetInfo(loaded, &info_models, &info_features, &info_learner, &info_trees), 0);
    EXPECT_EQ(info_models, kModels);
    EXPECT_EQ(info_features, kFeat);
    EXPECT_EQ(info_learner, learner);
    int32_t expected_trees = 0;
    for (int32_t c : n_iters) expected_trees += c;
    EXPECT_EQ(info_trees, expected_trees);
    // Optional NULL output pointers are allowed.
    ASSERT_EQ(FLC_FitManyModelGetInfo(loaded, nullptr, &info_features, nullptr, nullptr), 0);
    EXPECT_EQ(info_features, kFeat);

    std::vector<double> preds_loaded(static_cast<size_t>(kModels) * kRows);
    std::vector<double> raw_loaded(static_cast<size_t>(kModels) * kRows);
    ASSERT_EQ(FLC_FitManyModelPredict(loaded, X.data(), kRows, /*raw_score=*/0, 1, preds_loaded.data()), 0);
    ASSERT_EQ(FLC_FitManyModelPredict(loaded, X.data(), kRows, /*raw_score=*/1, 1, raw_loaded.data()), 0);
    EXPECT_EQ(preds_loaded, preds_orig);
    EXPECT_EQ(raw_loaded, raw_orig);

    int32_t n_paths_loaded = 0;
    int32_t n_entries_loaded = 0;
    ASSERT_EQ(FLC_FitManyExportPaths(loaded, &n_paths_loaded, &n_entries_loaded, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, nullptr),
              0);
    EXPECT_EQ(n_paths_loaded, n_paths_orig);
    EXPECT_EQ(n_entries_loaded, n_entries_orig);
    std::vector<int32_t> p_midx_loaded(static_cast<size_t>(n_paths_loaded));
    std::vector<int32_t> p_tidx_loaded(static_cast<size_t>(n_paths_loaded));
    std::vector<double> p_val_loaded(static_cast<size_t>(n_paths_loaded));
    std::vector<int32_t> p_w_loaded(static_cast<size_t>(n_paths_loaded));
    std::vector<int32_t> p_indptr_loaded(static_cast<size_t>(n_paths_loaded) + 1);
    std::vector<int32_t> p_feat_loaded(static_cast<size_t>(n_entries_loaded));
    std::vector<int8_t> p_sign_loaded(static_cast<size_t>(n_entries_loaded));
    ASSERT_EQ(FLC_FitManyExportPaths(loaded, &n_paths_loaded, &n_entries_loaded, p_midx_loaded.data(),
                                     p_tidx_loaded.data(), p_val_loaded.data(), p_w_loaded.data(),
                                     p_indptr_loaded.data(), p_feat_loaded.data(), p_sign_loaded.data()),
              0);
    EXPECT_EQ(p_midx_loaded, p_midx_orig);
    EXPECT_EQ(p_tidx_loaded, p_tidx_orig);
    EXPECT_EQ(p_val_loaded, p_val_orig);
    EXPECT_EQ(p_w_loaded, p_w_orig);
    EXPECT_EQ(p_indptr_loaded, p_indptr_orig);
    EXPECT_EQ(p_feat_loaded, p_feat_orig);
    EXPECT_EQ(p_sign_loaded, p_sign_orig);

    // Re-serializing loaded handle must produce byte-identical buffer.
    int64_t re_len = 0;
    ASSERT_EQ(FLC_FitManyModelSaveToBuffer(loaded, 0, &re_len, nullptr), 0);
    ASSERT_EQ(re_len, req_len);
    std::vector<char> re_buf(static_cast<size_t>(re_len));
    ASSERT_EQ(FLC_FitManyModelSaveToBuffer(loaded, re_len, &re_len, re_buf.data()), 0);
    EXPECT_EQ(re_buf, buf);

    ASSERT_EQ(FLC_FitManyModelFree(loaded), 0);
  }

  ASSERT_EQ(FLC_FitManyBinnedFree(binned), 0);
}

TEST(FitManySerialize1492, RoundTripCPU) { RunRoundTripForDevice(/*device_type=*/1); }

#ifdef USE_CUDA
TEST(FitManySerialize1492, RoundTripCUDA) {
  int dev_cnt = 0;
  if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }
  RunRoundTripForDevice(/*device_type=*/2);
}
#endif

TEST(FitManySerialize1492, EmptyAndNoLeafCountRoundTrip) {
  // Empty model set (0 models, 0 trees).
  {
    FitManyModelSet empty;
    empty.n_models = 0;
    empty.n_features = 4;
    empty.learner_type = kFitManyLearnerGBDT;
    empty.tree_offsets = {0};
    std::string bytes;
    SerializeFitManyModelSet(empty, &bytes);
    EXPECT_EQ(bytes.size(), ComputeFitManyModelSetSerializedBytes(empty));
    std::unique_ptr<FitManyModelSet> loaded;
    DeserializeFitManyModelSet(bytes.data(), bytes.size(), &loaded);
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->n_models, 0);
    EXPECT_EQ(loaded->n_features, 4);
    EXPECT_TRUE(loaded->trees.empty());
  }

  // Tree with empty leaf_count (flags = 0).
  {
    FitManyModelSet ms;
    ms.n_models = 1;
    ms.n_features = 2;
    ms.learner_type = kFitManyLearnerRF;
    ms.task_types = {kFitManyTaskRegression};
    ms.base_scores = {0.0};
    ms.tree_offsets = {0, 1};
    FitManyTree tr;
    tr.max_depth = 1;
    tr.feature = {0, -1, -1};
    tr.bin_thr = {3u, 0u, 0u};
    tr.default_left = {1u, 0u, 0u};
    tr.value = {0.0, 1.25, -2.5};
    tr.split_threshold = {0.5, 0.0, 0.0};
    // leaf_count intentionally empty.
    ms.trees.push_back(std::move(tr));

    std::string bytes;
    SerializeFitManyModelSet(ms, &bytes);
    std::unique_ptr<FitManyModelSet> loaded;
    DeserializeFitManyModelSet(bytes.data(), bytes.size(), &loaded);
    ASSERT_NE(loaded, nullptr);
    ASSERT_EQ(loaded->trees.size(), 1u);
    EXPECT_TRUE(loaded->trees[0].leaf_count.empty());
    EXPECT_EQ(loaded->trees[0].value, ms.trees[0].value);
  }
}

TEST(FitManySerialize1492, RejectsCorruptedAndInvalidInputs) {
  FitManyModelSet ms;
  ms.n_models = 1;
  ms.n_features = 2;
  ms.learner_type = kFitManyLearnerGBDT;
  ms.task_types = {kFitManyTaskRegression};
  ms.base_scores = {0.5};
  ms.tree_offsets = {0, 1};
  FitManyTree tr;
  tr.max_depth = 1;
  tr.feature = {0, -1, -1};
  tr.bin_thr = {1u, 0u, 0u};
  tr.default_left = {1u, 0u, 0u};
  tr.value = {0.0, 1.0, 2.0};
  tr.split_threshold = {0.0, 0.0, 0.0};
  tr.leaf_count = {10, 4, 6};
  ms.trees.push_back(std::move(tr));

  std::string valid;
  SerializeFitManyModelSet(ms, &valid);

  // C API argument validation.
  int64_t out_len = 0;
  int32_t out_nm = 0;
  FitManyModelHandle h = nullptr;
  EXPECT_EQ(FLC_FitManyModelSaveToBuffer(nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_FitManyModelSaveToBuffer(&ms, -1, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_FitManyModelSaveToBuffer(&ms, 0, nullptr, nullptr), -1);
  EXPECT_EQ(FLC_FitManyModelSaveToBuffer(&ms, 4, &out_len, nullptr), -1);
  std::vector<char> small_buf(4);
  EXPECT_EQ(FLC_FitManyModelSaveToBuffer(&ms, 4, &out_len, small_buf.data()), -1);
  EXPECT_EQ(FLC_FitManyModelGetInfo(nullptr, &out_nm, nullptr, nullptr, nullptr), -1);

  EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(nullptr, 32, &h), -1);
  EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(valid.data(), -1, &h), -1);
  EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(valid.data(), static_cast<int64_t>(valid.size()), nullptr), -1);

  // Truncated at every prefix.
  for (size_t cut = 0; cut < valid.size(); ++cut) {
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(valid.data(), static_cast<int64_t>(cut), &h), -1) << "cut=" << cut;
  }

  // Raw bit-flip anywhere in the buffer (including n_features, thresholds, leaf values, checksum) is rejected.
  for (size_t pos : {size_t{0}, size_t{4}, size_t{12}, size_t{28}, valid.size() - 16, valid.size() - 1}) {
    std::string flipped = valid;
    flipped[pos] ^= static_cast<char>(0x01u);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(flipped.data(), static_cast<int64_t>(flipped.size()), &h), -1)
        << "pos=" << pos;
  }

  // Trailing byte rejected (even if checksum is recomputed over longer payload).
  {
    std::string extra = valid;
    extra.insert(extra.end() - static_cast<std::ptrdiff_t>(sizeof(uint64_t)), '\0');
    RecomputeTrailerChecksum(&extra);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(extra.data(), static_cast<int64_t>(extra.size()), &h), -1);
  }

  // Structural checks with recomputed checksum (defense in depth).
  // Bad version.
  {
    std::string bad = valid;
    uint32_t ver = 99u;
    std::memcpy(&bad[4], &ver, sizeof(ver));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }

  // Forged huge total_trees (must reject before allocating).
  {
    std::string bad = valid;
    int32_t huge = 1000000000;
    std::memcpy(&bad[20], &huge, sizeof(huge));
    const size_t tree_off1 = 24 + sizeof(int32_t) + sizeof(double) + sizeof(int32_t);
    std::memcpy(&bad[tree_off1], &huge, sizeof(huge));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }

  // Invalid learner_type & task_type.
  {
    std::string bad = valid;
    int32_t bad_learner = 9;
    std::memcpy(&bad[16], &bad_learner, sizeof(bad_learner));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }
  {
    std::string bad = valid;
    int32_t bad_task = 7;
    std::memcpy(&bad[24], &bad_task, sizeof(bad_task));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }

  const size_t tree_hdr_offset = 24 + sizeof(int32_t) + sizeof(double) + 2 * sizeof(int32_t);
  const size_t feat_offset = tree_hdr_offset + 9;

  // Heap size inconsistent with max_depth (e.g., max_depth=1 expects 3, set heap_size=0 or 2).
  {
    std::string bad = valid;
    int32_t bad_hsz = 0;
    std::memcpy(&bad[tree_hdr_offset + 4], &bad_hsz, sizeof(bad_hsz));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }

  // Negative feature index < -1 rejected.
  {
    std::string bad = valid;
    int32_t bad_neg_f = -2;
    std::memcpy(&bad[feat_offset], &bad_neg_f, sizeof(bad_neg_f));
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }

  // Out-of-range split feature and internal node at leaf position (heap OOB guard).
  {
    std::string bad_feat = valid;
    int32_t oob_f = 4;  // >= 2 * n_features (4)
    std::memcpy(&bad_feat[feat_offset], &oob_f, sizeof(oob_f));
    RecomputeTrailerChecksum(&bad_feat);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad_feat.data(), static_cast<int64_t>(bad_feat.size()), &h), -1);

    std::string bad_leaf_internal = valid;
    int32_t split_at_leaf = 0;  // nid=1 has 2*1+2=4 >= heap_size(3)
    std::memcpy(&bad_leaf_internal[feat_offset + sizeof(int32_t)], &split_at_leaf, sizeof(split_at_leaf));
    RecomputeTrailerChecksum(&bad_leaf_internal);
    EXPECT_EQ(
        FLC_FitManyModelLoadFromBuffer(bad_leaf_internal.data(), static_cast<int64_t>(bad_leaf_internal.size()), &h),
        -1);
  }

  // Unknown tree flags rejected.
  {
    std::string bad = valid;
    bad[tree_hdr_offset + 8] = static_cast<char>(0x02u);
    RecomputeTrailerChecksum(&bad);
    EXPECT_EQ(FLC_FitManyModelLoadFromBuffer(bad.data(), static_cast<int64_t>(bad.size()), &h), -1);
  }
}

TEST(FitManySerialize1492, RejectsInvalidTaskAndLearnerAtTrainTime) {
  std::vector<float> X(40, 0.5f);
  std::vector<float> Y(20, 1.0f);
  FitManyBinnedHandle binned = nullptr;
  ASSERT_EQ(FLC_FitManyBinnedCreate(X.data(), 20, 2, 16, 1, &binned), 0);

  double imp_g[2] = {}, imp_r[2] = {}, imp_s[2] = {};
  int32_t n_iters[1] = {};
  const int32_t bad_task[1] = {2};
  EXPECT_EQ(FLC_FitManyRun(binned, 1, Y.data(), bad_task, nullptr, nullptr, nullptr, nullptr, 2, nullptr, 0, nullptr, 0,
                           nullptr, kFitManyLearnerGBDT, 2, 2, 2, 0.1, 1.0, 0.0, 1.0, 0, 1.0, 0, 1, 0, 1, 0, 0, imp_g,
                           imp_r, imp_s, n_iters, nullptr, nullptr, nullptr, nullptr, nullptr),
            -1);
  EXPECT_EQ(FLC_FitManyRun(binned, 1, Y.data(), nullptr, nullptr, nullptr, nullptr, nullptr, 2, nullptr, 0, nullptr, 0,
                           nullptr, /*learner_type=*/9, 2, 2, 2, 0.1, 1.0, 0.0, 1.0, 0, 1.0, 0, 1, 0, 1, 0, 0, imp_g,
                           imp_r, imp_s, n_iters, nullptr, nullptr, nullptr, nullptr, nullptr),
            -1);
  ASSERT_EQ(FLC_FitManyBinnedFree(binned), 0);
}

}  // namespace
}  // namespace Falcata
