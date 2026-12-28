/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/exact_sum.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/objective/binary_objective.hpp"
#include "../../src/objective/regression_objective.hpp"
#include "../../src/objective/xentropy_objective.hpp"

namespace Falcata {
namespace {

TEST(ExactDoubleSum, CatastrophicCancellationAndPermutationInvariance) {
  std::vector<double> vals = {
      1e100, 1.0, -1e100, 1e-100, -1e-100, 3.141592653589793,
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::denorm_min(),
      -std::numeric_limits<double>::denorm_min(),
      std::ldexp(1.0, -53), std::ldexp(1.0, -53),
  };
  ExactDoubleAccum ref;
  ExactDoubleZero(&ref);
  for (double v : vals) {
    ExactDoubleAdd(&ref, v);
  }
  const double expected = 1.0 + 3.141592653589793 + std::ldexp(1.0, -52);
  EXPECT_EQ(ExactDoubleToDouble(ref), expected);

  std::mt19937_64 rng(42);
  for (int trial = 0; trial < 50; ++trial) {
    std::shuffle(vals.begin(), vals.end(), rng);
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    for (double v : vals) {
      ExactDoubleAdd(&acc, v);
    }
    EXPECT_EQ(ExactDoubleToDouble(acc), expected) << "trial " << trial;
  }
}

TEST(ExactDoubleSum, RoundToNearestEvenAndBoundaries) {
  // Exact halfway tie on even LSB (1.0 + 2^-53) rounds down to 1.0.
  {
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, 1.0);
    ExactDoubleAdd(&acc, std::ldexp(1.0, -53));
    EXPECT_EQ(ExactDoubleToDouble(acc), 1.0);
  }
  // Exact halfway tie on odd LSB (1.0 + 2^-52 + 2^-53) rounds up to 1.0 + 2^-51.
  {
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, 1.0);
    ExactDoubleAdd(&acc, std::ldexp(1.0, -52));
    ExactDoubleAdd(&acc, std::ldexp(1.0, -53));
    EXPECT_EQ(ExactDoubleToDouble(acc), 1.0 + std::ldexp(1.0, -51));
  }
  // Sticky bit breaks halfway tie on even LSB upward: 1.0 + 2^-53 + 2^-1074 -> 1.0 + 2^-52.
  {
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, 1.0);
    ExactDoubleAdd(&acc, std::ldexp(1.0, -53));
    ExactDoubleAdd(&acc, std::numeric_limits<double>::denorm_min());
    EXPECT_EQ(ExactDoubleToDouble(acc), 1.0 + std::ldexp(1.0, -52));
  }
  // Negative round-to-nearest-even matches negated positive.
  {
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, -1.0);
    ExactDoubleAdd(&acc, -std::ldexp(1.0, -52));
    ExactDoubleAdd(&acc, -std::ldexp(1.0, -53));
    EXPECT_EQ(ExactDoubleToDouble(acc), -(1.0 + std::ldexp(1.0, -51)));
  }
  // Subnormal exact addition and transition across 2^-1022.
  {
    const double dmin = std::numeric_limits<double>::denorm_min();
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, dmin);
    ExactDoubleAdd(&acc, dmin);
    ExactDoubleAdd(&acc, dmin);
    EXPECT_EQ(ExactDoubleToDouble(acc), 3.0 * dmin);

    const double largest_sub = std::nextafter(std::numeric_limits<double>::min(), 0.0);
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, largest_sub);
    ExactDoubleAdd(&acc, dmin);
    EXPECT_EQ(ExactDoubleToDouble(acc), std::numeric_limits<double>::min());
  }
  // Overflow to +/-Inf.
  {
    const double dmax = std::numeric_limits<double>::max();
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, dmax);
    ExactDoubleAdd(&acc, dmax);
    EXPECT_TRUE(std::isinf(ExactDoubleToDouble(acc)) && ExactDoubleToDouble(acc) > 0.0);

    ExactDoubleZero(&acc);
    ExactDoubleAdd(&acc, -dmax);
    ExactDoubleAdd(&acc, -dmax);
    EXPECT_TRUE(std::isinf(ExactDoubleToDouble(acc)) && ExactDoubleToDouble(acc) < 0.0);
  }
  // Non-finite order independence.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    ExactDoubleAccum a, b;
    ExactDoubleZero(&a);
    ExactDoubleAdd(&a, 1.0);
    ExactDoubleAdd(&a, inf);
    EXPECT_TRUE(std::isinf(ExactDoubleToDouble(a)) && ExactDoubleToDouble(a) > 0.0);

    ExactDoubleZero(&b);
    ExactDoubleAdd(&b, inf);
    ExactDoubleAdd(&b, -inf);
    EXPECT_TRUE(std::isnan(ExactDoubleToDouble(b)));

    ExactDoubleZero(&b);
    ExactDoubleAdd(&b, qnan);
    ExactDoubleAdd(&b, 1.0);
    EXPECT_TRUE(std::isnan(ExactDoubleToDouble(b)));
  }
}

TEST(ExactDoubleSum, ParallelAndFoldSubsetInitScoresMatchExactly) {
  const data_size_t n = 6000;
  std::mt19937 rng(1344);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::uniform_real_distribution<double> logw(-12.0, 12.0);
  std::vector<label_t> reg_labels(n), xent_labels(n), bin_labels(n), weights(n);
  std::vector<uint8_t> row_mult(n);
  std::vector<label_t> sub_reg, sub_xent, sub_bin, sub_w;
  for (data_size_t i = 0; i < n; ++i) {
    reg_labels[i] = static_cast<label_t>((u01(rng) - 0.5) * 10.0);
    xent_labels[i] = static_cast<label_t>(u01(rng));
    bin_labels[i] = static_cast<label_t>(u01(rng) > 0.4 ? 1.0 : 0.0);
    weights[i] = static_cast<label_t>(std::exp(logw(rng)));
    row_mult[i] = static_cast<uint8_t>((i % 5 == 0) ? 0u : 1u);
    if (row_mult[i] > 0u) {
      sub_reg.push_back(reg_labels[i]);
      sub_xent.push_back(xent_labels[i]);
      sub_bin.push_back(bin_labels[i]);
      sub_w.push_back(weights[i]);
    }
  }
  const data_size_t n_sub = static_cast<data_size_t>(sub_w.size());

  auto check_obj = [&](const std::string& obj_name, const std::vector<label_t>& full_y,
                       const std::vector<label_t>& fold_y) {
    SCOPED_TRACE(obj_name);
    Config cfg;
    cfg.Set({{"device_type", "cpu"}, {"objective", obj_name}, {"verbosity", "-1"}});
    Metadata full_meta, fold_meta;
    full_meta.Init(n, -1, -1);
    full_meta.SetLabel(full_y.data(), n);
    full_meta.SetWeights(weights.data(), n);
    fold_meta.Init(n_sub, -1, -1);
    fold_meta.SetLabel(fold_y.data(), n_sub);
    fold_meta.SetWeights(sub_w.data(), n_sub);

    std::unique_ptr<ObjectiveFunction> full_obj(ObjectiveFunction::CreateObjectiveFunction(obj_name, cfg));
    std::unique_ptr<ObjectiveFunction> fold_obj(ObjectiveFunction::CreateObjectiveFunction(obj_name, cfg));
    full_obj->Init(full_meta, n);
    fold_obj->Init(fold_meta, n_sub);
    EXPECT_EQ(full_obj->BoostFromScoreWithRowMult(0, row_mult.data()), fold_obj->BoostFromScore(0));
  };

  check_obj("regression", reg_labels, sub_reg);
  check_obj("cross_entropy", xent_labels, sub_xent);
  check_obj("binary", bin_labels, sub_bin);

  // OpenMP thread-count invariance on ParallelExactDoubleSum2 (n > 4096).
  const int saved_threads = OMP_NUM_THREADS();
  OMP_SET_NUM_THREADS(1);
  const auto sums_1 = ParallelExactDoubleSum2<data_size_t>(
      n, [&](data_size_t i, double* sl, double* sw) {
        const double w = static_cast<double>(weights[i]);
        *sl = static_cast<double>(reg_labels[i]) * w;
        *sw = w;
      });
  OMP_SET_NUM_THREADS(4);
  const auto sums_4 = ParallelExactDoubleSum2<data_size_t>(
      n, [&](data_size_t i, double* sl, double* sw) {
        const double w = static_cast<double>(weights[i]);
        *sl = static_cast<double>(reg_labels[i]) * w;
        *sw = w;
      });
  OMP_SET_NUM_THREADS(saved_threads);
  EXPECT_EQ(sums_1.first, sums_4.first);
  EXPECT_EQ(sums_1.second, sums_4.second);
}

TEST(ExactDoubleSum, MultiTargetAndBaggedRowMultParity) {
  // 1. multi_regression vs regression with catastrophic cancellation ([1e18, 1, -1e18]).
  {
    const std::vector<label_t> y = {1e18f, 1.0f, -1e18f};
    std::vector<label_t> y2(6);
    for (int i = 0; i < 3; ++i) {
      y2[i] = y[i];
      y2[3 + i] = y[i];
    }
    Metadata m1, m2;
    m1.Init(3, -1, -1);
    m1.SetLabel(y.data(), 3);
    m2.Init(3, -1, -1);
    m2.SetLabel(y2.data(), 6);
    Config c1, c2;
    c1.Set({{"device_type", "cpu"}, {"objective", "regression"}, {"verbosity", "-1"}});
    c2.Set({{"device_type", "cpu"}, {"objective", "multi_regression"}, {"num_class", "2"}, {"verbosity", "-1"}});
    std::unique_ptr<ObjectiveFunction> o1(ObjectiveFunction::CreateObjectiveFunction("regression", c1));
    std::unique_ptr<ObjectiveFunction> o2(ObjectiveFunction::CreateObjectiveFunction("multi_regression", c2));
    o1->Init(m1, 3);
    o2->Init(m2, 3);
    EXPECT_EQ(o1->BoostFromScore(0), o2->BoostFromScore(0));
    EXPECT_EQ(o1->BoostFromScore(0), o2->BoostFromScore(1));
  }

  // 2. multi_label vs binary with extreme weight disparity (2^53 vs 31 unit negatives).
  {
    const data_size_t n = 32;
    std::vector<label_t> y(n, 0.0f);
    std::vector<label_t> w(n, 1.0f);
    y[0] = 1.0f;
    w[0] = static_cast<label_t>(std::ldexp(1.0, 24));
    std::vector<label_t> y2(2 * n);
    for (data_size_t i = 0; i < n; ++i) {
      y2[i] = y[i];
      y2[n + i] = y[i];
    }
    Metadata m1, m2;
    m1.Init(n, -1, -1);
    m1.SetLabel(y.data(), n);
    m1.SetWeights(w.data(), n);
    m2.Init(n, -1, -1);
    m2.SetLabel(y2.data(), 2 * n);
    m2.SetWeights(w.data(), n);
    Config c1, c2;
    c1.Set({{"device_type", "cpu"}, {"objective", "binary"}, {"verbosity", "-1"}});
    c2.Set({{"device_type", "cpu"}, {"objective", "multi_label"}, {"num_class", "2"}, {"verbosity", "-1"}});
    std::unique_ptr<ObjectiveFunction> o1(ObjectiveFunction::CreateObjectiveFunction("binary", c1));
    std::unique_ptr<ObjectiveFunction> o2(ObjectiveFunction::CreateObjectiveFunction("multi_label", c2));
    o1->Init(m1, n);
    o2->Init(m2, n);
    EXPECT_EQ(o1->BoostFromScore(0), o2->BoostFromScore(0));
    EXPECT_EQ(o1->BoostFromScore(0), o2->BoostFromScore(1));
  }
}

}  // namespace
}  // namespace Falcata
