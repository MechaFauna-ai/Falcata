/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <typename T>
struct DevVec {
  T* ptr = nullptr;
  size_t n = 0;

  DevVec() = default;
  explicit DevVec(const std::vector<T>& h) { Upload(h); }
  ~DevVec() {
    if (ptr != nullptr) (void)cudaFree(ptr);
  }

  void Allocate(size_t count) {
    if (ptr != nullptr) (void)cudaFree(ptr);
    n = count;
    if (n > 0) {
      ASSERT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
    }
  }

  void Upload(const std::vector<T>& h) {
    Allocate(h.size());
    if (n > 0) {
      ASSERT_EQ(cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }
  }

  std::vector<T> Download() const {
    std::vector<T> out(n);
    if (n > 0) {
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    }
    return out;
  }

  DevVec(const DevVec&) = delete;
  DevVec& operator=(const DevVec&) = delete;
};

TEST(CUDAEnsembleSelector, GroupBalancedBlendParityDeviceAndHost) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  constexpr int64_t kRows = 2500;
  constexpr int kCand = 7;
  std::mt19937_64 rng(1277);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kRows * kCand));
  std::vector<double> y(static_cast<size_t>(kRows));
  std::vector<double> sw(static_cast<size_t>(kRows));
  std::vector<uint8_t> folds(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    folds[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 5);
    sw[static_cast<size_t>(i)] = (i % 19 == 0) ? 0.0 : (0.5 + static_cast<double>(i % 7));
    const double base = norm_dist(rng);
    for (int j = 0; j < kCand; ++j) {
      if (j == 4) {
        X[static_cast<size_t>(i * kCand + j)] = 3.25;  // constant column
      } else {
        X[static_cast<size_t>(i * kCand + j)] = (j + 1) * base + norm_dist(rng) * 0.4 + 10.0 * j;
      }
    }
    y[static_cast<size_t>(i)] = 2.0 * base + 1.5 + norm_dist(rng) * 0.2;
  }

  const int member_cands[] = {0, 1, 2, 3, 4, 5, 6};
  const int member_groups[] = {0, 0, 1, 1, 1, 2, -1};
  const double member_w[] = {1.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0};
  const double group_w[] = {1.0, 2.5, 0.5};

  DevVec<double> d_X(X), d_y(y), d_sw(sw);
  DevVec<uint8_t> d_folds(folds);
  DevVec<double> d_pred;
  d_pred.Allocate(static_cast<size_t>(kRows));

  for (int zm = 0; zm <= 1; ++zm) {
    for (int zg = 0; zg <= 1; ++zg) {
      std::vector<double> w_cpu(kCand), w_dev(kCand), w_host(kCand);
      std::vector<double> p_cpu(static_cast<size_t>(kRows)), p_host(static_cast<size_t>(kRows));
      double b_cpu = 0.0, b_dev = 0.0, b_host = 0.0;
      double l_cpu = 0.0, l_dev = 0.0, l_host = 0.0;

      ASSERT_EQ(FLC_EnsembleFitGroupBalancedBlend(
          X.data(), y.data(), sw.data(), folds.data(), kRows, kCand,
          member_cands, member_groups, member_w, kCand, group_w, 3, zm, zg, 2,
          w_cpu.data(), &b_cpu, p_cpu.data(), &l_cpu), 0);

      // Device pointers (including device out_oof_pred -> zero row-sized host copy!).
      ASSERT_EQ(FLC_EnsembleFitGroupBalancedBlendCUDA(
          d_X.ptr, d_y.ptr, d_sw.ptr, d_folds.ptr, kRows, kCand,
          member_cands, member_groups, member_w, kCand, group_w, 3, zm, zg, -1,
          w_dev.data(), &b_dev, d_pred.ptr, &l_dev), 0);
      auto p_dev = d_pred.Download();

      // Host pointers uploaded on CUDA path.
      ASSERT_EQ(FLC_EnsembleFitGroupBalancedBlendCUDA(
          X.data(), y.data(), sw.data(), folds.data(), kRows, kCand,
          member_cands, member_groups, member_w, kCand, group_w, 3, zm, zg, -1,
          w_host.data(), &b_host, p_host.data(), &l_host), 0);

      EXPECT_NEAR(b_dev, b_cpu, 1e-11);
      EXPECT_NEAR(b_host, b_cpu, 1e-11);
      EXPECT_NEAR(l_dev, l_cpu, 1e-11);
      EXPECT_NEAR(l_host, l_cpu, 1e-11);
      for (int j = 0; j < kCand; ++j) {
        EXPECT_NEAR(w_dev[static_cast<size_t>(j)], w_cpu[static_cast<size_t>(j)], 1e-11);
        EXPECT_NEAR(w_host[static_cast<size_t>(j)], w_cpu[static_cast<size_t>(j)], 1e-11);
      }
      for (int64_t i = 0; i < kRows; ++i) {
        EXPECT_NEAR(p_dev[static_cast<size_t>(i)], p_cpu[static_cast<size_t>(i)], 1e-10);
        EXPECT_NEAR(p_host[static_cast<size_t>(i)], p_cpu[static_cast<size_t>(i)], 1e-10);
      }
      if (zm != 0) {
        EXPECT_EQ(w_dev[4], 0.0);  // constant column gets exact 0
      }
      EXPECT_EQ(w_dev[3], 0.0);  // zero member weight
      EXPECT_EQ(w_dev[6], 0.0);  // excluded candidate
    }
  }
}

TEST(CUDAEnsembleSelector, RidgeLogisticCaruanaCVParity) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  constexpr int64_t kRows = 3000;
  constexpr int kModels = 8;
  std::mt19937_64 rng(9001);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kRows * kModels));
  std::vector<double> y_reg(static_cast<size_t>(kRows));
  std::vector<double> y_bin(static_cast<size_t>(kRows));
  std::vector<double> sw(static_cast<size_t>(kRows));
  std::vector<uint8_t> folds(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    folds[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
    sw[static_cast<size_t>(i)] = 0.5 + static_cast<double>(i % 5) * 0.25;
    const double s = norm_dist(rng);
    for (int j = 0; j < kModels; ++j) {
      X[static_cast<size_t>(i * kModels + j)] = (j == 6) ? 2.0 : (s * (0.5 + 0.1 * j) + norm_dist(rng) * (0.2 + 0.1 * j));
    }
    y_reg[static_cast<size_t>(i)] = 0.4 * X[static_cast<size_t>(i * kModels + 0)] +
                                    0.6 * X[static_cast<size_t>(i * kModels + 2)] + 0.75 + 0.1 * norm_dist(rng);
    const double prob = 1.0 / (1.0 + std::exp(-(0.8 * X[static_cast<size_t>(i * kModels + 1)] +
                                                0.5 * X[static_cast<size_t>(i * kModels + 3)] - 0.2)));
    y_bin[static_cast<size_t>(i)] = (prob > 0.5) ? 1.0 : 0.0;
  }

  DevVec<double> d_X(X), d_yreg(y_reg), d_ybin(y_bin), d_sw(sw);
  DevVec<uint8_t> d_folds(folds);

  // 1. Non-negative Ridge (regular & simplex)
  for (int simplex = 0; simplex <= 1; ++simplex) {
    std::vector<double> wc(kModels), wg(kModels);
    double bc = 0.0, bg = 0.0;
    ASSERT_EQ(FLC_FitNonNegativeRidge(X.data(), y_reg.data(), sw.data(), kRows, kModels, 1e-2, 1, simplex,
                                      2000, 1e-10, 2, wc.data(), &bc), 0);
    ASSERT_EQ(FLC_FitNonNegativeRidgeCUDA(d_X.ptr, d_yreg.ptr, d_sw.ptr, kRows, kModels, 1e-2, 1, simplex,
                                          2000, 1e-10, -1, wg.data(), &bg), 0);
    EXPECT_NEAR(bg, bc, 1e-8);
    for (int j = 0; j < kModels; ++j) EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-8);
  }

  // 2. Non-negative Logistic (regular & simplex)
  for (int simplex = 0; simplex <= 1; ++simplex) {
    std::vector<double> wc(kModels), wg(kModels);
    double bc = 0.0, bg = 0.0;
    ASSERT_EQ(FLC_FitNonNegativeLogistic(X.data(), y_bin.data(), sw.data(), kRows, kModels, 1e-2, 1, simplex,
                                         500, 1e-8, 2, wc.data(), &bc), 0);
    ASSERT_EQ(FLC_FitNonNegativeLogisticCUDA(d_X.ptr, d_ybin.ptr, d_sw.ptr, kRows, kModels, 1e-2, 1, simplex,
                                             500, 1e-8, -1, wg.data(), &bg), 0);
    EXPECT_NEAR(bg, bc, 1e-6);
    for (int j = 0; j < kModels; ++j) EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-6);
  }

  // 3. Caruana Greedy across all 4 metrics (MSE, Logloss, NegROCAUC, NegPRAUC)
  for (int mk = 0; mk <= 3; ++mk) {
    const double* y_cpu = (mk == 0) ? y_reg.data() : y_bin.data();
    const double* y_dev = (mk == 0) ? d_yreg.ptr : d_ybin.ptr;
    std::vector<double> wc(kModels), wg(kModels);
    double lc = 0.0, lg = 0.0;
    ASSERT_EQ(FLC_FitCaruanaGreedy(X.data(), y_cpu, sw.data(), kRows, kModels, mk, 20, 2, 2, wc.data(), &lc), 0);
    ASSERT_EQ(FLC_FitCaruanaGreedyCUDA(d_X.ptr, y_dev, d_sw.ptr, kRows, kModels, mk, 20, 2, -1, wg.data(), &lg), 0);
    EXPECT_NEAR(lg, lc, 1e-7);
    for (int j = 0; j < kModels; ++j) EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-6);
  }

  // 4. SelectEnsembleWeightsCV (all 4 solver_kinds)
  const double alphas[] = {1e-4, 1e-2, 1.0, 10.0};
  for (int sk = 0; sk <= 3; ++sk) {
    const int es = (sk < 2) ? 0 : 2;
    const double* y_cpu = (sk < 2) ? y_reg.data() : y_bin.data();
    const double* y_dev = (sk < 2) ? d_yreg.ptr : d_ybin.ptr;
    std::vector<double> wc(kModels), wg(kModels);
    double bc = 0.0, bg = 0.0, ac = 0.0, ag = 0.0, lc = 0.0, lg = 0.0;
    ASSERT_EQ(FLC_SelectEnsembleWeightsCV(X.data(), y_cpu, sw.data(), folds.data(), kRows, kModels, sk, es,
                                          alphas, 4, 1, 500, 1e-8, 2, wc.data(), &bc, &ac, &lc), 0);
    ASSERT_EQ(FLC_SelectEnsembleWeightsCVCUDA(d_X.ptr, y_dev, d_sw.ptr, d_folds.ptr, kRows, kModels, sk, es,
                                              alphas, 4, 1, 500, 1e-8, -1, wg.data(), &bg, &ag, &lg), 0);
    EXPECT_NEAR(ac, ag, 1e-12);
    EXPECT_NEAR(lc, lg, 1e-6);
    EXPECT_NEAR(bc, bg, 1e-6);
    for (int j = 0; j < kModels; ++j) EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-6);
  }
}

TEST(CUDAEnsembleSelector, PearsonAndSelectAndMergeAllMethodsParity) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  constexpr int64_t kRows = 1200;
  constexpr int kModels = 6;
  std::mt19937_64 rng(4242);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kRows * kModels));
  std::vector<double> y_reg(static_cast<size_t>(kRows));
  std::vector<double> y_bin(static_cast<size_t>(kRows));
  std::vector<double> sw(static_cast<size_t>(kRows));
  std::vector<uint8_t> folds(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    folds[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
    sw[static_cast<size_t>(i)] = 1.0 + 0.5 * static_cast<double>(i % 3);
    const double s = norm_dist(rng);
    for (int j = 0; j < kModels; ++j) {
      X[static_cast<size_t>(i * kModels + j)] = (j == 5) ? 1.5 : (s + 0.35 * (j + 1) * norm_dist(rng) + 0.2 * j);
    }
    y_reg[static_cast<size_t>(i)] = 1.5 * s + 0.4 + 0.2 * norm_dist(rng);
    y_bin[static_cast<size_t>(i)] = (s + 0.3 * norm_dist(rng) > 0.2) ? 1.0 : 0.0;
  }

  DevVec<double> d_X(X), d_yreg(y_reg), d_ybin(y_bin), d_sw(sw);
  DevVec<uint8_t> d_folds(folds);

  // Pearson best / top_k / blend
  const double shrinkages[] = {0.0, 0.25, 0.5};
  for (int mk = 0; mk <= 2; ++mk) {
    std::vector<double> wc(kModels), wg(kModels), rc(kModels), rg(kModels);
    double bc = 0.0, bg = 0.0, sc = 0.0, sg = 0.0, cc = 0.0, cg = 0.0, hc = 0.0, hg = 0.0;
    const double* sh = (mk == 2) ? shrinkages : nullptr;
    const int nsh = (mk == 2) ? 3 : 0;
    ASSERT_EQ(FLC_EnsembleSelectPearson(X.data(), y_reg.data(), sw.data(), folds.data(), kRows, kModels,
                                        mk, 3, sh, nsh, 1, nullptr, nullptr, nullptr, 0, 2,
                                        wc.data(), &bc, &sc, &cc, &hc, rc.data(), nullptr), 0);
    ASSERT_EQ(FLC_EnsembleSelectPearsonCUDA(d_X.ptr, d_yreg.ptr, d_sw.ptr, d_folds.ptr, kRows, kModels,
                                            mk, 3, sh, nsh, 1, nullptr, nullptr, nullptr, 0, -1,
                                            wg.data(), &bg, &sg, &cg, &hg, rg.data(), nullptr), 0);
    EXPECT_NEAR(bg, bc, 1e-10);
    EXPECT_NEAR(sg, sc, 1e-12);
    EXPECT_NEAR(cg, cc, 1e-11);
    EXPECT_NEAR(hg, hc, 1e-11);
    for (int j = 0; j < kModels; ++j) {
      EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-10);
      if (std::isnan(rc[static_cast<size_t>(j)])) {
        EXPECT_TRUE(std::isnan(rg[static_cast<size_t>(j)]));
      } else {
        EXPECT_NEAR(rg[static_cast<size_t>(j)], rc[static_cast<size_t>(j)], 1e-11);
      }
    }
  }

  // SelectAndMerge across regression methods (0, 1, 3, 4, 7, 8) and ALL binary methods (0..16)
  const double alphas[] = {1e-3, 1e-1, 1.0};
  const int reg_methods[] = {0, 1, 3, 4, 7, 8};
  for (int mk : reg_methods) {
    std::vector<double> wc(kModels), wg(kModels);
    double bc = 0.0, bg = 0.0, ac = 0.0, ag = 0.0, lc = 0.0, lg = 0.0;
    int pc = -1, pg = -1;
    ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
        X.data(), y_reg.data(), sw.data(), folds.data(), kRows, kModels, 0, 1.0, mk, alphas, 3, 3, 15, 1, -1, 1.0,
        nullptr, nullptr, nullptr, 0, 2, 0, 1, 0, wc.data(), &bc, &ac, &lc, &pc, nullptr, nullptr), 0);
    ASSERT_EQ(FLC_EnsembleSelectAndMergeCUDA(
        d_X.ptr, d_yreg.ptr, d_sw.ptr, d_folds.ptr, kRows, kModels, 0, 1.0, mk, alphas, 3, 3, 15, 1, -1, 1.0,
        nullptr, nullptr, nullptr, 0, 0, 1, 0, -1, wg.data(), &bg, &ag, &lg, &pg, nullptr, nullptr), 0);
    EXPECT_EQ(pg, pc);
    EXPECT_NEAR(lg, lc, 1e-6);
    EXPECT_NEAR(bg, bc, 1e-6);
    for (int j = 0; j < kModels; ++j) EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-6);
  }

  for (int mk = 0; mk <= 16; ++mk) {
    std::vector<double> wc(kModels), wg(kModels);
    double bc = 0.0, bg = 0.0, ac = 0.0, ag = 0.0, lc = 0.0, lg = 0.0;
    double tc[4] = {}, tg[4] = {};
    int pc = -1, pg = -1;
    const int tm = (mk == 16) ? -1 : 0;
    ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
        X.data(), y_bin.data(), sw.data(), folds.data(), kRows, kModels, 1, 1.0, mk, alphas, 3, 3, 12, 1, tm, 1.0,
        nullptr, nullptr, nullptr, 0, 2, 0, 1, 0, wc.data(), &bc, &ac, &lc, &pc, tm >= 0 ? tc : nullptr, nullptr), 0);
    ASSERT_EQ(FLC_EnsembleSelectAndMergeCUDA(
        d_X.ptr, d_ybin.ptr, d_sw.ptr, d_folds.ptr, kRows, kModels, 1, 1.0, mk, alphas, 3, 3, 12, 1, tm, 1.0,
        nullptr, nullptr, nullptr, 0, 0, 1, 0, -1, wg.data(), &bg, &ag, &lg, &pg, tm >= 0 ? tg : nullptr, nullptr), 0);
    EXPECT_EQ(pg, pc) << "method_kind=" << mk;
    EXPECT_NEAR(lg, lc, 1e-5) << "method_kind=" << mk;
    EXPECT_NEAR(bg, bc, 1e-5) << "method_kind=" << mk;
    for (int j = 0; j < kModels; ++j) {
      EXPECT_NEAR(wg[static_cast<size_t>(j)], wc[static_cast<size_t>(j)], 1e-5) << "method_kind=" << mk;
    }
    if (tm >= 0) {
      EXPECT_NEAR(tg[1], tc[1], 1e-6) << "threshold score method_kind=" << mk;
    }
  }
}

TEST(CUDAEnsembleSelector, MulticlassSoftmaxSharesAndTempParity) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  constexpr int64_t kRows = 1000;
  constexpr int kModels = 5;
  constexpr int kClasses = 4;
  std::mt19937_64 rng(7331);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kRows * kModels * kClasses));
  std::vector<double> X_shares(static_cast<size_t>(kRows * kModels * kClasses));
  std::vector<double> y(static_cast<size_t>(kRows));
  std::vector<double> sw(static_cast<size_t>(kRows));
  std::vector<uint8_t> folds(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    folds[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
    sw[static_cast<size_t>(i)] = 0.5 + static_cast<double>(i % 3);
    const int cls = static_cast<int>(i % kClasses);
    y[static_cast<size_t>(i)] = static_cast<double>(cls);
    for (int m = 0; m < kModels; ++m) {
      double ssum = 0.0;
      for (int c = 0; c < kClasses; ++c) {
        const double z = (c == cls ? (1.2 - 0.15 * m) : 0.0) + 0.6 * norm_dist(rng);
        X[static_cast<size_t>((i * kModels + m) * kClasses + c)] = z;
        const double sh = std::exp(0.5 * z);
        X_shares[static_cast<size_t>((i * kModels + m) * kClasses + c)] = sh;
        ssum += sh;
      }
      for (int c = 0; c < kClasses; ++c) {
        X_shares[static_cast<size_t>((i * kModels + m) * kClasses + c)] /= ssum;
      }
    }
  }

  DevVec<double> d_X(X), d_Xs(X_shares), d_y(y), d_sw(sw);
  DevVec<uint8_t> d_folds(folds);
  const double alphas[] = {1e-3, 1e-1, 1.0};

  // Softmax + temperature calibration
  for (int simplex = 0; simplex <= 1; ++simplex) {
    std::vector<double> wc(kModels), wg(kModels), bc(kClasses), bg(kClasses);
    double ac = 0.0, ag = 0.0, lc = 0.0, lg = 0.0, tc = 1.0, tg = 1.0;
    int apc = 0, apg = 0, csc = 0, csg = 0;
    ASSERT_EQ(FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx(
        X.data(), y.data(), sw.data(), folds.data(), kRows, kModels, kClasses, simplex,
        alphas, 3, 1, 1, 0.25, 4.0, 1e-4, 200, 1e-8, 2, 0, -1.0,
        wc.data(), bc.data(), &ac, &lc, &tc, &apc, &csc), 0);
    ASSERT_EQ(FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
        d_X.ptr, d_y.ptr, d_sw.ptr, d_folds.ptr, kRows, kModels, kClasses, simplex,
        alphas, 3, 1, 1, 0.25, 4.0, 1e-4, 200, 1e-8, 0, -1.0, -1,
        wg.data(), bg.data(), &ag, &lg, &tg, &apg, &csg), 0);
    EXPECT_EQ(apg, apc);
    EXPECT_EQ(csg, csc);
    EXPECT_NEAR(ag, ac, 1e-12);
    EXPECT_NEAR(lg, lc, 1e-6);
    EXPECT_NEAR(tg, tc, 1e-6);
    for (int m = 0; m < kModels; ++m) EXPECT_NEAR(wg[static_cast<size_t>(m)], wc[static_cast<size_t>(m)], 1e-6);
    for (int c = 0; c < kClasses; ++c) EXPECT_NEAR(bg[static_cast<size_t>(c)], bc[static_cast<size_t>(c)], 1e-6);
  }

  // Forest class shares
  {
    std::vector<double> wc(kModels), wg(kModels), bc(kClasses), bg(kClasses);
    double ac = 0.0, ag = 0.0, lc = 0.0, lg = 0.0, tc = 1.0, tg = 1.0;
    int apc = 0, apg = 0, csc = 0, csg = 0;
    ASSERT_EQ(FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx(
        X_shares.data(), y.data(), sw.data(), folds.data(), kRows, kModels, kClasses, 0,
        alphas, 3, 1, 1, 0.25, 4.0, 1e-4, 200, 1e-8, 2, 1, 0.005,
        wc.data(), bc.data(), &ac, &lc, &tc, &apc, &csc), 0);
    ASSERT_EQ(FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
        d_Xs.ptr, d_y.ptr, d_sw.ptr, d_folds.ptr, kRows, kModels, kClasses, 0,
        alphas, 3, 1, 1, 0.25, 4.0, 1e-4, 200, 1e-8, 1, 0.005, -1,
        wg.data(), bg.data(), &ag, &lg, &tg, &apg, &csg), 0);
    EXPECT_EQ(csg, csc);
    EXPECT_NEAR(lg, lc, 1e-6);
    for (int m = 0; m < kModels; ++m) EXPECT_NEAR(wg[static_cast<size_t>(m)], wc[static_cast<size_t>(m)], 1e-5);
    for (int c = 0; c < kClasses; ++c) EXPECT_NEAR(bg[static_cast<size_t>(c)], bc[static_cast<size_t>(c)], 1e-5);
  }
}

TEST(CUDAEnsembleSelector, NaNInputRejected) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  std::vector<double> X = {1.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0};
  std::vector<double> y = {1.0, 2.0};
  DevVec<double> d_X(X), d_y(y);
  double w[2] = {}, b = 0.0;
  EXPECT_NE(FLC_FitNonNegativeRidgeCUDA(d_X.ptr, d_y.ptr, nullptr, 2, 2, 0.0, 1, 0, 100, 1e-8, -1, w, &b), 0);
  EXPECT_NE(FLC_FitNonNegativeLogisticCUDA(d_X.ptr, d_y.ptr, nullptr, 2, 2, 0.01, 1, 0, 100, 1e-8, -1, w, &b), 0);
  const int mc[] = {0, 1};
  const int mg[] = {0, 0};
  EXPECT_NE(FLC_EnsembleFitGroupBalancedBlendCUDA(
      d_X.ptr, d_y.ptr, nullptr, nullptr, 2, 2, mc, mg, nullptr, 2, nullptr, 1, 1, 0, -1, w, &b, nullptr, nullptr), 0);
}

}  // namespace

#endif  // USE_CUDA
