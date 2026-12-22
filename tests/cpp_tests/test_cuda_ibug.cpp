/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include "../../src/boosting/ibug.hpp"

namespace Falcata {
namespace {

TEST(CUDAIBUG, BitExactCPUGPUParityMatrixAndSparseLeavesAndConcurrency) {
  std::mt19937 rng(2026);

  // Matrix covering T < 256 (1-pass), T >= 256 (2-pass), boundary N_tr (255, 256, 257),
  // multi-chunk queries (300 > 256), k=1, k=N_tr, sparse INT32_MAX leaves, and all-unseen queries.
  struct Case {
    int n_train;
    int n_trees;
    int n_query;
    int k;
    bool sparse_huge_leaf;
  };
  const Case cases[] = {
      {255, 64, 40, 1, false},
      {256, 256, 300, 25, false},
      {257, 300, 80, 257, true},
  };

  for (const auto& tc : cases) {
    std::uniform_int_distribution<int32_t> leaf_dist(0, 15);
    std::normal_distribution<double> norm(0.0, 1.0);
    const int32_t kMaxLeaf = std::numeric_limits<int32_t>::max();

    std::vector<int32_t> tr_leaves(static_cast<size_t>(tc.n_train) * tc.n_trees);
    std::vector<double> tr_labels(static_cast<size_t>(tc.n_train));
    for (int i = 0; i < tc.n_train; ++i) {
      for (int t = 0; t < tc.n_trees; ++t) {
        int32_t lid = leaf_dist(rng);
        if (tc.sparse_huge_leaf && t == 0 && lid == 15) {
          lid = kMaxLeaf;
        }
        tr_leaves[static_cast<size_t>(i) * tc.n_trees + t] = lid;
      }
      tr_labels[static_cast<size_t>(i)] = norm(rng);
    }

    std::vector<int32_t> q_leaves(static_cast<size_t>(tc.n_query) * tc.n_trees);
    std::vector<double> q_pts(static_cast<size_t>(tc.n_query));
    std::vector<double> q_labels(static_cast<size_t>(tc.n_query));
    for (int q = 0; q < tc.n_query; ++q) {
      for (int t = 0; t < tc.n_trees; ++t) {
        if (q == 0) {
          // Fully unseen query
          q_leaves[static_cast<size_t>(q) * tc.n_trees + t] = 99999;
        } else if (tc.sparse_huge_leaf && t == 0 && q % 3 == 0) {
          q_leaves[static_cast<size_t>(q) * tc.n_trees + t] = kMaxLeaf;
        } else {
          q_leaves[static_cast<size_t>(q) * tc.n_trees + t] = leaf_dist(rng);
        }
      }
      q_pts[static_cast<size_t>(q)] = 0.25 * norm(rng);
      q_labels[static_cast<size_t>(q)] = q_pts[static_cast<size_t>(q)] + norm(rng);
    }

    IBUGIndex idx(tr_leaves.data(), tr_labels.data(), tc.n_train, tc.n_trees);

    for (IBUGAffinityMode mode : {IBUGAffinityMode::kCount, IBUGAffinityMode::kNormalized}) {
      const size_t n_out = static_cast<size_t>(tc.n_query) * tc.k;
      std::vector<int32_t> cpu_r(n_out), gpu_r(n_out);
      std::vector<uint32_t> cpu_k(n_out), gpu_k(n_out);

      idx.ComputeTopKKeys(q_leaves.data(), tc.n_query, tc.k, mode, false, 0, cpu_r.data(), cpu_k.data());
      idx.ComputeTopKKeys(q_leaves.data(), tc.n_query, tc.k, mode, true, 0, gpu_r.data(), gpu_k.data());

      // Exact bit-for-bit equality for BOTH neighbor indices AND uint32 keys (including float bit patterns).
      for (size_t i = 0; i < n_out; ++i) {
        ASSERT_EQ(cpu_r[i], gpu_r[i]) << "n_train=" << tc.n_train << " n_trees=" << tc.n_trees
                                      << " k=" << tc.k << " mode=" << static_cast<int>(mode) << " i=" << i;
        ASSERT_EQ(cpu_k[i], gpu_k[i]) << "n_train=" << tc.n_train << " n_trees=" << tc.n_trees
                                      << " k=" << tc.k << " mode=" << static_cast<int>(mode) << " i=" << i;
      }

      // Full Predict + Calibrate parity
      std::vector<double> cm(tc.n_query), cv(tc.n_query), cl(tc.n_query), ch(tc.n_query);
      std::vector<double> gm(tc.n_query), gv(tc.n_query), gl(tc.n_query), gh(tc.n_query);
      idx.Predict(q_leaves.data(), q_pts.data(), tc.n_query, tc.n_trees, tc.k, mode, true, 1.3, 0.05, 0.1,
                  IBUGIntervalMode::kEmpirical, false, 0, cm.data(), cv.data(), nullptr, nullptr, cl.data(), ch.data());
      idx.Predict(q_leaves.data(), q_pts.data(), tc.n_query, tc.n_trees, tc.k, mode, true, 1.3, 0.05, 0.1,
                  IBUGIntervalMode::kEmpirical, true, 0, gm.data(), gv.data(), nullptr, nullptr, gl.data(), gh.data());
      for (int q = 0; q < tc.n_query; ++q) {
        EXPECT_DOUBLE_EQ(cm[q], gm[q]);
        EXPECT_DOUBLE_EQ(cv[q], gv[q]);
        EXPECT_DOUBLE_EQ(cl[q], gl[q]);
        EXPECT_DOUBLE_EQ(ch[q], gh[q]);
      }

      const int32_t k_grid[] = {1, std::min(11, tc.n_train), tc.k};
      int32_t ck = 0, gk = 0;
      double cg = 0.0, cd = 0.0, cn = 0.0, gg = 0.0, gd = 0.0, gn = 0.0;
      idx.Calibrate(q_leaves.data(), q_labels.data(), q_pts.data(), tc.n_query, tc.n_trees, k_grid, 3,
                    mode, false, true, false, 0, &ck, &cg, &cd, &cn);
      idx.Calibrate(q_leaves.data(), q_labels.data(), q_pts.data(), tc.n_query, tc.n_trees, k_grid, 3,
                    mode, false, true, true, 0, &gk, &gg, &gd, &gn);
      EXPECT_EQ(ck, gk);
      EXPECT_DOUBLE_EQ(cg, gg);
      EXPECT_DOUBLE_EQ(cd, gd);
      EXPECT_DOUBLE_EQ(cn, gn);
    }

    // Concurrent multi-threaded GPU queries on the same IBUGIndex
    if (tc.n_train == 256) {
      std::vector<int32_t> ref_r(static_cast<size_t>(tc.n_query) * tc.k);
      std::vector<uint32_t> ref_k(static_cast<size_t>(tc.n_query) * tc.k);
      idx.ComputeTopKKeys(q_leaves.data(), tc.n_query, tc.k, IBUGAffinityMode::kCount, true, 0,
                          ref_r.data(), ref_k.data());
      std::vector<std::thread> threads;
      for (int th = 0; th < 3; ++th) {
        threads.emplace_back([&]() {
          std::vector<int32_t> tr_r(ref_r.size());
          std::vector<uint32_t> tr_k(ref_k.size());
          idx.ComputeTopKKeys(q_leaves.data(), tc.n_query, tc.k, IBUGAffinityMode::kCount, true, 0,
                              tr_r.data(), tr_k.data());
          EXPECT_EQ(tr_r, ref_r);
          EXPECT_EQ(tr_k, ref_k);
        });
      }
      for (auto& th : threads) th.join();
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
