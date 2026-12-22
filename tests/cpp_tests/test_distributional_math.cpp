/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "../../src/objective/distributional_math.hpp"

namespace Falcata {
namespace {

TEST(DistributionalMath, FiniteDifferenceGradientsAndObservedHessiansAllFamilies) {
  const double eps = 1e-5;
  const struct Case {
    DistFamily fam;
    DistScoringRule rule;
    int k;
    double y;
    double f[3];
  } cases[] = {
      {DistFamily::kNormal, DistScoringRule::kNLL, 2, 1.35, {0.4, -0.25, 0.0}},
      {DistFamily::kNormal, DistScoringRule::kCRPS, 2, 0.55, {0.3, 0.15, 0.0}},
      {DistFamily::kStudentT, DistScoringRule::kNLL, 3, 0.7, {-0.2, 0.1, 0.7}},
      {DistFamily::kLaplace, DistScoringRule::kNLL, 2, -1.7, {0.2, -0.3, 0.0}},
      {DistFamily::kLaplace, DistScoringRule::kCRPS, 2, 0.15, {-0.1, 0.2, 0.0}},
      {DistFamily::kLogNormal, DistScoringRule::kNLL, 2, 2.75, {0.5, -0.4, 0.0}},
      {DistFamily::kGamma, DistScoringRule::kNLL, 2, 3.2, {0.8, 0.9, 0.0}},
      // NegBin with mu/r < 1 (p > 0.5), mu/r == 1 (p == 0.5), and mu/r > 1 (p < 0.5)
      {DistFamily::kNegBin, DistScoringRule::kNLL, 2, 1.0, {0.0, 2.302585092994046, 0.0}},
      {DistFamily::kNegBin, DistScoringRule::kNLL, 2, 2.0, {0.6931471805599453, 1.6094379124341003, 0.0}},
      {DistFamily::kNegBin, DistScoringRule::kNLL, 2, 5.0, {1.2, 0.6, 0.0}},
      {DistFamily::kNegBin, DistScoringRule::kNLL, 2, 0.0, {2.302585092994046, 0.6931471805599453, 0.0}},
  };
  for (const auto& tc : cases) {
    score_t g_nat[3] = {0.0f, 0.0f, 0.0f};
    score_t h_nat[3] = {0.0f, 0.0f, 0.0f};
    score_t g_obs[3] = {0.0f, 0.0f, 0.0f};
    score_t h_obs[3] = {0.0f, 0.0f, 0.0f};
    DistGradHess(tc.fam, tc.rule, true, tc.y, tc.f, 1.0, g_nat, h_nat);
    DistGradHess(tc.fam, tc.rule, false, tc.y, tc.f, 1.0, g_obs, h_obs);

    for (int c = 0; c < tc.k; ++c) {
      ASSERT_TRUE(std::isfinite(g_nat[c]));
      ASSERT_TRUE(std::isfinite(h_nat[c]));
      ASSERT_TRUE(std::isfinite(g_obs[c]));
      ASSERT_TRUE(std::isfinite(h_obs[c]));
      EXPECT_GT(h_nat[c], 0.0f);
      EXPECT_GT(h_obs[c], 0.0f);
      EXPECT_NEAR(static_cast<double>(g_nat[c]), static_cast<double>(g_obs[c]), 1e-6);

      double fp[3] = {tc.f[0], tc.f[1], tc.f[2]};
      double fm[3] = {tc.f[0], tc.f[1], tc.f[2]};
      fp[c] += eps;
      fm[c] -= eps;
      const double l0 = (tc.rule == DistScoringRule::kCRPS) ? DistCRPSPointwise(tc.fam, tc.y, tc.f)
                                                            : DistNLLPointwise(tc.fam, tc.y, tc.f);
      const double lp = (tc.rule == DistScoringRule::kCRPS) ? DistCRPSPointwise(tc.fam, tc.y, fp)
                                                            : DistNLLPointwise(tc.fam, tc.y, fp);
      const double lm = (tc.rule == DistScoringRule::kCRPS) ? DistCRPSPointwise(tc.fam, tc.y, fm)
                                                            : DistNLLPointwise(tc.fam, tc.y, fm);
      const double fd1 = (lp - lm) / (2.0 * eps);
      EXPECT_NEAR(static_cast<double>(g_obs[c]), fd1, 1e-4 * (1.0 + std::abs(fd1)))
          << "fam=" << static_cast<int>(tc.fam) << " rule=" << static_cast<int>(tc.rule) << " c=" << c;

      // Verify observed second derivative whenever it is above the relative Fisher fallback threshold
      // (and excluding Laplace NLL channel 0 whose pointwise 2nd derivative is 0 a.e.).
      const bool is_laplace_loc = (tc.fam == DistFamily::kLaplace && tc.rule == DistScoringRule::kNLL && c == 0);
      const double fd2 = (lp - 2.0 * l0 + lm) / (eps * eps);
      if (!is_laplace_loc && fd2 >= 0.15 * static_cast<double>(h_nat[c])) {
        EXPECT_NEAR(static_cast<double>(h_obs[c]), fd2, 2e-3 * (1.0 + std::abs(fd2)))
            << "2nd-diff mismatch fam=" << static_cast<int>(tc.fam) << " rule=" << static_cast<int>(tc.rule)
            << " c=" << c << " y=" << tc.y;
      }
    }
  }
}

TEST(DistributionalMath, NegBinExactFisherMatchesDirectPMFSum) {
  const struct Pair {
    double mu;
    double r;
  } grid[] = {
      {0.1, 0.1},
      {1.0, 1.0},
      {3.0, 1.5},
      {10.0, 2.0},
      {50.0, 0.5},
      {500.0, 2.0},
  };
  for (const auto& pt : grid) {
    const double p = pt.r / (pt.mu + pt.r);
    const double q = pt.mu / (pt.mu + pt.r);
    // Direct PMF sum of r^2 * (psi1(r) - psi1(y + r)) - r * q up to 1e-13 tail
    double pmf = std::pow(p, pt.r);
    double acc = 0.0;
    double cum = 0.0;
    const double psi1_r = DistTrigamma(pt.r);
    for (int y = 0; y < 50000; ++y) {
      acc += pmf * (psi1_r - DistTrigamma(pt.r + static_cast<double>(y)));
      cum += pmf;
      if (1.0 - cum < 1e-13 && y > static_cast<int>(pt.mu)) {
        break;
      }
      pmf *= ((pt.r + static_cast<double>(y)) / static_cast<double>(y + 1)) * q;
    }
    const double ref = pt.r * pt.r * acc - pt.r * q;
    const double got = DistNegBinFisherLogR(pt.mu, pt.r, p, q);
    EXPECT_NEAR(got, ref, 1e-2 * ref) << "mu=" << pt.mu << " r=" << pt.r;
  }
}

TEST(DistributionalMath, WeightScalingAndLargeScaleInvariance) {
  // Large sigma = 1e5 -> h_mu = 1e-10 must NOT be distorted by a 1e-6 floor,
  // and multiplying weight by 1e-7 must scale g and h proportionally.
  const double raw[3] = {1e5, std::log(1e5), 0.0};
  const double y = 2.5e5;
  score_t g1[3], h1[3], gw[3], hw[3];
  DistGradHess(DistFamily::kNormal, DistScoringRule::kNLL, true, y, raw, 1.0, g1, h1);
  DistGradHess(DistFamily::kNormal, DistScoringRule::kNLL, true, y, raw, 1e-7, gw, hw);
  EXPECT_NEAR(static_cast<double>(h1[0]), 1e-10, 1e-14);
  EXPECT_NEAR(static_cast<double>(gw[0]) / static_cast<double>(g1[0]), 1e-7, 1e-11);
  EXPECT_NEAR(static_cast<double>(hw[0]) / static_cast<double>(h1[0]), 1e-7, 1e-11);
  EXPECT_NEAR(static_cast<double>(hw[1]) / static_cast<double>(h1[1]), 1e-7, 1e-11);

  // Zero weight produces exact zeros
  score_t gz[3], hz[3];
  DistGradHess(DistFamily::kNormal, DistScoringRule::kNLL, true, y, raw, 0.0, gz, hz);
  EXPECT_EQ(gz[0], 0.0f);
  EXPECT_EQ(hz[0], 0.0f);
  EXPECT_EQ(gz[1], 0.0f);
  EXPECT_EQ(hz[1], 0.0f);
}

TEST(DistributionalMath, ExtremeStudentTResidualAndExactQuantiles) {
  // Student-t NLL and gradients must stay finite at z = 1e180.
  const double raw[3] = {1e180, 0.0, 1.0};
  const double nll = DistNLLPointwise(DistFamily::kStudentT, 0.0, raw);
  EXPECT_TRUE(std::isfinite(nll));
  score_t g[3], h[3];
  DistGradHess(DistFamily::kStudentT, DistScoringRule::kNLL, false, 0.0, raw, 1.0, g, h);
  for (int c = 0; c < 3; ++c) {
    EXPECT_TRUE(std::isfinite(g[c]));
    EXPECT_TRUE(std::isfinite(h[c]));
    EXPECT_GT(h[c], 0.0f);
  }

  // Normal InvSF accuracy down to sf = 5e-18 (alpha = 1e-17).
  const double sfs[] = {0.49, 0.25, 0.05, 5e-4, 5e-9, 5e-13, 5e-18};
  for (double sf : sfs) {
    const double z = DistNormalInvSF(sf);
    ASSERT_TRUE(std::isfinite(z));
    const double sf_back = 0.5 * std::erfc(z * kDistInvSqrt2);
    EXPECT_NEAR(sf_back, sf, 1e-11 * sf) << "sf=" << sf;
  }

  // Student-t InvSF round-trip accuracy across df in [2.006738, 400] and alpha down to 1e-17.
  const double dfs[] = {2.006738, 3.0, 6.0, 15.0, 50.0, 400.0};
  const double alphas[] = {0.9, 0.5, 0.1, 0.001, 1e-8, 1e-12, 1e-17};
  for (double df : dfs) {
    const double a = 0.5 * df;
    const double b = 0.5;
    const double log_B = DistLgamma(a) + DistLgamma(b) - DistLgamma(a + b);
    for (double alpha : alphas) {
      const double q = DistStudentTInvSF(0.5 * alpha, df);
      ASSERT_TRUE(std::isfinite(q));
      ASSERT_GT(q, 0.0);
      const double x = df / (df + q * q);
      const double omx = (q * q) / (df + q * q);
      const double log_bt = -log_B + a * std::log(x) + b * std::log(omx);
      double alpha_back;
      if (x < (a + 1.0) / (a + b + 2.0)) {
        alpha_back = std::exp(log_bt) * DistBetaCF(a, b, x) / a;
      } else {
        alpha_back = 1.0 - std::exp(log_bt) * DistBetaCF(b, a, omx) / b;
      }
      EXPECT_NEAR(alpha_back, alpha, 1e-9 * alpha + 1e-13) << "df=" << df << " alpha=" << alpha;
    }
  }
}

}  // namespace
}  // namespace Falcata
