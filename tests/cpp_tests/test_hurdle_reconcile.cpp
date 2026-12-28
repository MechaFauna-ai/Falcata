/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Result {
  int status = 0;
  std::vector<double> masses, means, signed_mean;
  int64_t count = -1;
  double max = -1.0;
};

Result Reconcile(const std::vector<double>& p_pos, const std::vector<double>& p_neg, const std::vector<double>& a,
                 const std::vector<double>& b, int policy, int32_t num_seeds = 1) {
  const int64_t nrow = static_cast<int64_t>(p_pos.size()) / num_seeds;
  Result r;
  r.masses.assign(static_cast<size_t>(3 * nrow), -7.0);
  r.means.assign(static_cast<size_t>(2 * nrow), -7.0);
  r.signed_mean.assign(static_cast<size_t>(nrow), -7.0);
  r.status = FLC_HurdleReconcile(p_pos.data(), p_neg.data(), a.data(), b.data(), C_API_DTYPE_FLOAT64, nrow, num_seeds,
                                 num_seeds, 1, policy, 0, -1, nullptr, 2, r.masses.data(), r.means.data(),
                                 r.signed_mean.data(), &r.count, &r.max);
  return r;
}

}  // namespace

TEST(HurdleReconcile, IssueExampleUnderEveryPolicy) {
  Result r = Reconcile({0.8}, {0.6}, {2.0}, {1.0}, C_API_HURDLE_REPORT_ONLY);
  ASSERT_EQ(r.status, 0) << FLC_GetLastError();
  EXPECT_NEAR(r.masses[1], -0.4, 1e-15);
  EXPECT_NEAR(r.signed_mean[0], 1.0, 1e-15);
  EXPECT_EQ(r.count, 1);
  EXPECT_NEAR(r.max, 0.4, 1e-15);

  r = Reconcile({0.8}, {0.6}, {2.0}, {1.0}, C_API_HURDLE_MEAN_PRESERVING);
  ASSERT_EQ(r.status, 0) << FLC_GetLastError();
  EXPECT_NEAR(r.masses[0], 1.0 / 3.0, 1e-15);
  EXPECT_EQ(r.masses[1], 0.0);
  EXPECT_NEAR(r.masses[2], 2.0 / 3.0, 1e-15);
  EXPECT_NEAR(r.signed_mean[0], 1.0, 1e-15);
  EXPECT_EQ(r.count, 1);

  r = Reconcile({0.8}, {0.6}, {2.0}, {1.0}, C_API_HURDLE_PROPORTIONAL);
  ASSERT_EQ(r.status, 0) << FLC_GetLastError();
  EXPECT_NEAR(r.signed_mean[0], 1.0 / 1.4, 1e-15);
  EXPECT_EQ(r.masses[1], 0.0);
}

TEST(HurdleReconcile, PoolsWeightedMagnitudesBeforeConditionalMeans) {
  // Seeds (0.9, 1) and (0.1, 5): E[y | y > 0] is (0.9 + 0.5) / 1.0, not the mean magnitude 3.
  const Result r = Reconcile({0.9, 0.1}, {0.0, 0.2}, {1.0, 5.0}, {7.0, 2.0}, C_API_HURDLE_MEAN_PRESERVING, 2);
  ASSERT_EQ(r.status, 0) << FLC_GetLastError();
  EXPECT_NEAR(r.masses[2], 0.5, 1e-15);
  EXPECT_NEAR(r.masses[0], 0.1, 1e-15);
  EXPECT_NEAR(r.masses[1], 0.4, 1e-15);
  EXPECT_NEAR(r.means[1], 1.4, 1e-15);
  EXPECT_NEAR(r.means[0], 2.0, 1e-15);
  EXPECT_NEAR(r.signed_mean[0], 0.5, 1e-15);
  EXPECT_EQ(r.count, 0);
  EXPECT_EQ(r.max, 0.0);
}

TEST(HurdleReconcile, ExtremeRowsStayCoherent) {
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double huge = std::numeric_limits<double>::max() / 2.0;
  const Result r = Reconcile({0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-15}, {0.0, 1.0, 1.0, 1.0, tiny, 1.0, 1.0},
                             {3.0, 0.0, 2.0, huge, 1.0, tiny, 0.0}, {4.0, 0.0, 0.0, huge, 0.25, tiny, 9.0},
                             C_API_HURDLE_MEAN_PRESERVING);
  ASSERT_EQ(r.status, 0) << FLC_GetLastError();
  for (size_t i = 0; i < r.signed_mean.size(); ++i) {
    const double* m = &r.masses[3 * i];
    EXPECT_GE(m[0], 0.0) << i;
    EXPECT_GE(m[1], 0.0) << i;
    EXPECT_GE(m[2], 0.0) << i;
    EXPECT_NEAR(m[0] + m[1] + m[2], 1.0, 1e-15) << i;
    EXPECT_TRUE(std::isfinite(r.signed_mean[i])) << i;
  }
  EXPECT_EQ(r.masses[1], 1.0);   // no sign mass at all
  EXPECT_EQ(r.masses[3], 0.5);   // both magnitudes zero: half each
  EXPECT_EQ(r.masses[5], 0.5);
  EXPECT_EQ(r.masses[6], 0.0);   // only the positive magnitude counts, so the negative mass gives way
  EXPECT_EQ(r.masses[8], 1.0);
  EXPECT_EQ(r.means[8], 0.25);   // although the product with denorm_min is 0
  EXPECT_EQ(r.means[10], tiny);
}

TEST(HurdleReconcile, RejectsInvalidInputsWithoutWriting) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Result r = Reconcile({0.5, nan, 1.5, 0.5}, {0.5, 0.5, -0.1, 0.5}, {1.0, 1.0, 1.0, inf}, {1.0, 1.0, 1.0, -2.0},
                       C_API_HURDLE_MEAN_PRESERVING);
  EXPECT_EQ(r.status, -1);
  const std::string error = FLC_GetLastError();
  EXPECT_NE(error.find("1 probabilities not finite, 2 probabilities outside [0, 1], 1 magnitudes not finite"),
            std::string::npos) << error;
  EXPECT_NE(error.find("1 magnitudes negative; first invalid row 1"), std::string::npos) << error;
  for (double v : r.masses) EXPECT_EQ(v, -7.0);
  EXPECT_EQ(r.count, -1);

  EXPECT_EQ(Reconcile({0.5}, {0.5}, {1.0}, {1.0}, 3).status, -1);
  EXPECT_EQ(Reconcile({0.5}, {0.5}, {1.0}, {1.0}, -1).status, -1);
}

TEST(HurdleReconcile, EmptyInputAndNullOutputs) {
  int64_t count = -1;
  double max = -1.0;
  ASSERT_EQ(FLC_HurdleReconcile(nullptr, nullptr, nullptr, nullptr, C_API_DTYPE_FLOAT32, 0, 1, 1, 1, 1, 0, -1, nullptr,
                                0, nullptr, nullptr, nullptr, &count, &max), 0) << FLC_GetLastError();
  EXPECT_EQ(count, 0);
  EXPECT_EQ(max, 0.0);
  const float p = 0.75f, m = 1.0f;
  ASSERT_EQ(FLC_HurdleReconcile(&p, &p, &m, &m, C_API_DTYPE_FLOAT32, 1, 1, 1, 1, 0, 0, -1, nullptr, 0, nullptr, nullptr,
                                nullptr, &count, &max), 0) << FLC_GetLastError();
  EXPECT_EQ(count, 1);
  EXPECT_EQ(max, 0.5);
}
