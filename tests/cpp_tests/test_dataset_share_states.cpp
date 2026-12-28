/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/train_share_states.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using Falcata::Dataset;
using Falcata::TrainingShareStates;

namespace {

struct TimingOverrideGuard {
  explicit TimingOverrideGuard(int mode) {
    Dataset::SetShareStateTimingOverrideForTest(mode);
  }
  ~TimingOverrideGuard() {
    Dataset::SetShareStateTimingOverrideForTest(0);
  }
};

// Non-associative dense data where col-wise (single row-ordered sum) and row-wise
// (block-split sum merged in block order) produce different models when num_threads > 1.
void MakeNonAssocDense(int32_t nrow, int32_t ncol,
                       std::vector<float>* X, std::vector<float>* y) {
  X->assign(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0f);
  y->assign(static_cast<size_t>(nrow), 1.0f);
  for (int32_t i = 0; i < nrow; ++i) {
    (*X)[static_cast<size_t>(i) * ncol + 1] = static_cast<float>(i) / static_cast<float>(nrow);
    (*X)[static_cast<size_t>(i) * ncol + 2] = std::sin(static_cast<float>(i));
    (*X)[static_cast<size_t>(i) * ncol + 3] = std::cos(static_cast<float>(i));
  }
  (*y)[0] = 1e16f;
  (*y)[1000] = -1e16f;
}

// Sparse matrix with conflicting non-zero columns so Dataset forms a multi-value group.
void MakeSparseConflicting(int32_t nrow, int32_t ncol,
                           std::vector<float>* X, std::vector<float>* y) {
  X->assign(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0f);
  y->assign(static_cast<size_t>(nrow), 0.0f);
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      if ((i + j * 7) % 10 == 0) {
        (*X)[static_cast<size_t>(i) * ncol + j] =
            static_cast<float>((i * 13 + j * 5) % 97) / 97.0f + 0.1f;
      }
    }
    (*y)[i] = std::sin(static_cast<float>(i) * 0.01f) + 0.5f * (*X)[static_cast<size_t>(i) * ncol];
  }
}

bool SelectIsColWise(const std::vector<float>& X, int32_t nrow, int32_t ncol,
                     bool force_col_wise, bool force_row_wise, bool deterministic) {
  DatasetHandle ds_handle = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(
      X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "verbose=-1", nullptr, &ds_handle));
  const Dataset* ds = reinterpret_cast<const Dataset*>(ds_handle);
  std::vector<Falcata::score_t> grads(static_cast<size_t>(nrow), 0.5f);
  std::vector<Falcata::score_t> hess(static_cast<size_t>(nrow), 1.0f);
  std::vector<int8_t> used(static_cast<size_t>(ds->num_features()), 1);
  std::unique_ptr<TrainingShareStates> states(
      ds->GetShareStates<false, 0>(
          grads.data(), hess.data(), used, true,
          force_col_wise, force_row_wise, 0,
          /*is_cuda_tree_learner=*/false, deterministic));
  const bool is_col_wise = states->is_col_wise;
  EXPECT_EQ(0, FLC_DatasetFree(ds_handle));
  return is_col_wise;
}

std::string TrainModelString(const std::vector<float>& X, const std::vector<float>& y,
                             int32_t nrow, int32_t ncol, const char* params, int rounds) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, params, nullptr, &ds));
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));
  BoosterHandle bst = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params, &bst));
  int finished = 0;
  for (int i = 0; i < rounds; ++i) {
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished));
  }
  int64_t out_len = 0;
  std::string buf(1024 * 256, '\0');
  EXPECT_EQ(0, FLC_BoosterSaveModelToString(
      bst, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, buf.size(), &out_len, &buf[0]));
  if (static_cast<size_t>(out_len) > buf.size()) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(0, FLC_BoosterSaveModelToString(
        bst, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, buf.size(), &out_len, &buf[0]));
  }
  buf.resize(static_cast<size_t>(out_len > 0 ? out_len - 1 : 0));
  EXPECT_EQ(0, FLC_BoosterFree(bst));
  EXPECT_EQ(0, FLC_DatasetFree(ds));
  const auto end_pos = buf.find("\nend of trees");
  return end_pos != std::string::npos ? buf.substr(0, end_pos) : buf;
}

}  // namespace

TEST(DatasetShareStates, DeterministicSkipsTimingTestEvenWhenTimingForcedEitherWay) {
  constexpr int32_t nrow = 20000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  // Directly assert the chosen histogram layout regardless of timing override.
  {
    TimingOverrideGuard guard(1);
    EXPECT_TRUE(SelectIsColWise(X, nrow, ncol, false, false, true));
  }
  {
    TimingOverrideGuard guard(2);
    EXPECT_TRUE(SelectIsColWise(X, nrow, ncol, false, false, true));
  }

  // End-to-end training matches explicit force_col_wise=true under both timing overrides.
  for (const char* bfa : {"boost_from_average=false", "boost_from_average=true"}) {
    const std::string det_auto =
        std::string("device_type=cpu objective=regression deterministic=true ") + bfa +
        " num_leaves=15 num_threads=4 seed=42 verbose=-1";
    const std::string det_col = det_auto + " force_col_wise=true";

    std::string m_forced_col, m_forced_row, m_explicit_col;
    {
      TimingOverrideGuard guard(1);  // force timing branch to col-wise
      m_forced_col = TrainModelString(X, y, nrow, ncol, det_auto.c_str(), 5);
    }
    {
      TimingOverrideGuard guard(2);  // force timing branch to row-wise
      m_forced_row = TrainModelString(X, y, nrow, ncol, det_auto.c_str(), 5);
    }
    m_explicit_col = TrainModelString(X, y, nrow, ncol, det_col.c_str(), 5);

    EXPECT_EQ(m_forced_col, m_forced_row);
    EXPECT_EQ(m_forced_col, m_explicit_col);
  }
}

TEST(DatasetShareStates, NonDeterministicStillFollowsTimingTest) {
  constexpr int32_t nrow = 2000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  {
    TimingOverrideGuard guard(1);
    EXPECT_TRUE(SelectIsColWise(X, nrow, ncol, false, false, false));
  }
  {
    TimingOverrideGuard guard(2);
    EXPECT_FALSE(SelectIsColWise(X, nrow, ncol, false, false, false));
  }
}

TEST(DatasetShareStates, ExplicitForceRowWiseOverridesDeterministic) {
  constexpr int32_t nrow = 2000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  EXPECT_TRUE(SelectIsColWise(X, nrow, ncol, false, false, true));
  EXPECT_FALSE(SelectIsColWise(X, nrow, ncol, false, true, true));
  EXPECT_TRUE(SelectIsColWise(X, nrow, ncol, true, false, true));
}

TEST(DatasetShareStates, DeterministicDenseMatchesAcrossThreadCounts) {
  constexpr int32_t nrow = 20000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  for (const char* bfa : {"boost_from_average=false", "boost_from_average=true"}) {
    const std::string det_t1 =
        std::string("device_type=cpu objective=regression deterministic=true ") + bfa +
        " num_leaves=15 num_threads=1 seed=42 verbose=-1";
    const std::string det_t4 =
        std::string("device_type=cpu objective=regression deterministic=true ") + bfa +
        " num_leaves=15 num_threads=4 seed=42 verbose=-1";

    EXPECT_EQ(TrainModelString(X, y, nrow, ncol, det_t1.c_str(), 5),
              TrainModelString(X, y, nrow, ncol, det_t4.c_str(), 5));
  }
}

TEST(DatasetShareStates, DeterministicSparseMultiValGroupRepeatsAtFixedThreads) {
  constexpr int32_t nrow = 4000;
  constexpr int32_t ncol = 24;
  std::vector<float> X, y;
  MakeSparseConflicting(nrow, ncol, &X, &y);

  const char* det_auto =
      "device_type=cpu objective=regression deterministic=true "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1";

  std::string m_forced_col, m_forced_row;
  {
    TimingOverrideGuard guard(1);
    m_forced_col = TrainModelString(X, y, nrow, ncol, det_auto, 5);
  }
  {
    TimingOverrideGuard guard(2);
    m_forced_row = TrainModelString(X, y, nrow, ncol, det_auto, 5);
  }
  EXPECT_EQ(m_forced_col, m_forced_row);
}
