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

  const char* det_auto =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1";
  const char* det_col =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1 force_col_wise=true";

  std::string m_forced_col, m_forced_row, m_explicit_col;
  {
    TimingOverrideGuard guard(1);  // force timing branch to col-wise
    m_forced_col = TrainModelString(X, y, nrow, ncol, det_auto, 5);
  }
  {
    TimingOverrideGuard guard(2);  // force timing branch to row-wise
    m_forced_row = TrainModelString(X, y, nrow, ncol, det_auto, 5);
  }
  m_explicit_col = TrainModelString(X, y, nrow, ncol, det_col, 5);

  EXPECT_EQ(m_forced_col, m_forced_row);
  EXPECT_EQ(m_forced_col, m_explicit_col);
}

TEST(DatasetShareStates, NonDeterministicStillFollowsTimingTest) {
  constexpr int32_t nrow = 20000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  const char* nondet_auto =
      "device_type=cpu objective=regression deterministic=false boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1";

  std::string m_col, m_row;
  {
    TimingOverrideGuard guard(1);
    m_col = TrainModelString(X, y, nrow, ncol, nondet_auto, 5);
  }
  {
    TimingOverrideGuard guard(2);
    m_row = TrainModelString(X, y, nrow, ncol, nondet_auto, 5);
  }
  EXPECT_NE(m_col, m_row);
}

TEST(DatasetShareStates, ExplicitForceRowWiseOverridesDeterministic) {
  constexpr int32_t nrow = 20000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  const char* det_auto =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1";
  const char* det_row =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1 force_row_wise=true";

  const std::string m_auto = TrainModelString(X, y, nrow, ncol, det_auto, 5);
  const std::string m_row = TrainModelString(X, y, nrow, ncol, det_row, 5);
  EXPECT_NE(m_auto, m_row);
}

TEST(DatasetShareStates, DeterministicDenseMatchesAcrossThreadCounts) {
  constexpr int32_t nrow = 20000;
  constexpr int32_t ncol = 4;
  std::vector<float> X, y;
  MakeNonAssocDense(nrow, ncol, &X, &y);

  const char* det_t1 =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=1 seed=42 verbose=-1";
  const char* det_t4 =
      "device_type=cpu objective=regression deterministic=true boost_from_average=false "
      "num_leaves=15 num_threads=4 seed=42 verbose=-1";

  EXPECT_EQ(TrainModelString(X, y, nrow, ncol, det_t1, 5),
            TrainModelString(X, y, nrow, ncol, det_t4, 5));
}
