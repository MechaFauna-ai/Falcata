/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "../../src/boosting/ibug.hpp"

namespace Falcata {
namespace {

TEST(CUDAIBUG, ExactCPUGPUParityCountAndNormalizedAndCalibrate) {
  std::mt19937 rng(2026);
  // Test both T < 256 (1-pass count radix) and T >= 256 (2-pass count radix), plus normalized (4-pass float radix).
  for (int n_trees : {64, 300}) {
    const int n_train = 750;
    const int n_query = 120;
    std::uniform_int_distribution<int32_t> leaf_dist(0, 15);
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<int32_t> tr_leaves(static_cast<size_t>(n_train) * n_trees);
    std::vector<double> tr_labels(static_cast<size_t>(n_train));
    for (int i = 0; i < n_train; ++i) {
      for (int t = 0; t < n_trees; ++t) {
        tr_leaves[static_cast<size_t>(i) * n_trees + t] = leaf_dist(rng);
      }
      tr_labels[static_cast<size_t>(i)] = norm(rng) * (0.5 + static_cast<double>(tr_leaves[static_cast<size_t>(i) * n_trees]) * 0.2);
    }

    std::vector<int32_t> q_leaves(static_cast<size_t>(n_query) * n_trees);
    std::vector<double> q_pts(static_cast<size_t>(n_query));
    std::vector<double> q_labels(static_cast<size_t>(n_query));
    for (int q = 0; q < n_query; ++q) {
      for (int t = 0; t < n_trees; ++t) {
        // Inject some unseen leaf IDs (> 15) on row 0 to test OOB-safe empty leaf handling.
        q_leaves[static_cast<size_t>(q) * n_trees + t] = (q == 0 && t % 2 == 0) ? 25 : leaf_dist(rng);
      }
      q_pts[static_cast<size_t>(q)] = 0.25 * norm(rng);
      q_labels[static_cast<size_t>(q)] = q_pts[static_cast<size_t>(q)] + norm(rng);
    }

    IBUGIndex idx(tr_leaves.data(), tr_labels.data(), n_train, n_trees);

    for (IBUGAffinityMode mode : {IBUGAffinityMode::kCount, IBUGAffinityMode::kNormalized}) {
      const int k = 25;
      std::vector<int32_t> cpu_r(static_cast<size_t>(n_query) * k), gpu_r(static_cast<size_t>(n_query) * k);
      std::vector<float> cpu_a(static_cast<size_t>(n_query) * k), gpu_a(static_cast<size_t>(n_query) * k);

      idx.ComputeTopK(q_leaves.data(), n_query, k, mode, false, 0, cpu_r.data(), cpu_a.data());
      idx.ComputeTopK(q_leaves.data(), n_query, k, mode, true, 0, gpu_r.data(), gpu_a.data());

      for (size_t i = 0; i < cpu_r.size(); ++i) {
        EXPECT_EQ(cpu_r[i], gpu_r[i]) << "n_trees=" << n_trees << " mode=" << static_cast<int>(mode) << " i=" << i;
        EXPECT_FLOAT_EQ(cpu_a[i], gpu_a[i]) << "n_trees=" << n_trees << " mode=" << static_cast<int>(mode) << " i=" << i;
      }

      // Full Predict parity (weighted + empirical intervals)
      std::vector<double> cm(n_query), cv(n_query), cl(n_query), ch(n_query);
      std::vector<double> gm(n_query), gv(n_query), gl(n_query), gh(n_query);
      idx.Predict(q_leaves.data(), q_pts.data(), n_query, n_trees, k, mode, true, 1.3, 0.05, 0.1,
                  IBUGIntervalMode::kEmpirical, false, 0, cm.data(), cv.data(), nullptr, nullptr, cl.data(), ch.data());
      idx.Predict(q_leaves.data(), q_pts.data(), n_query, n_trees, k, mode, true, 1.3, 0.05, 0.1,
                  IBUGIntervalMode::kEmpirical, true, 0, gm.data(), gv.data(), nullptr, nullptr, gl.data(), gh.data());
      for (int q = 0; q < n_query; ++q) {
        EXPECT_NEAR(cm[q], gm[q], 1e-12);
        EXPECT_NEAR(cv[q], gv[q], 1e-12);
        EXPECT_NEAR(cl[q], gl[q], 1e-12);
        EXPECT_NEAR(ch[q], gh[q], 1e-12);
      }

      // Calibrate parity
      const int32_t k_grid[] = {5, 11, 25};
      int32_t ck = 0, gk = 0;
      double cg = 0.0, cd = 0.0, cn = 0.0, gg = 0.0, gd = 0.0, gn = 0.0;
      idx.Calibrate(q_leaves.data(), q_labels.data(), q_pts.data(), n_query, n_trees, k_grid, 3,
                    mode, false, true, false, 0, &ck, &cg, &cd, &cn);
      idx.Calibrate(q_leaves.data(), q_labels.data(), q_pts.data(), n_query, n_trees, k_grid, 3,
                    mode, false, true, true, 0, &gk, &gg, &gd, &gn);
      EXPECT_EQ(ck, gk);
      EXPECT_NEAR(cg, gg, 1e-12);
      EXPECT_NEAR(cd, gd, 1e-12);
      EXPECT_NEAR(cn, gn, 1e-12);
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
