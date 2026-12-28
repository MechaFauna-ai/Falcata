/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/meta.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../src/metric/binary_metric.hpp"
#include "../../src/metric/cuda/cuda_rank_metric.hpp"
#include "../../src/metric/cuda/cuda_ranking_binary_metric.hpp"
#include "../../src/metric/cuda/cuda_regression_metric.hpp"
#include "../../src/metric/cuda/cuda_xentropy_metric.hpp"
#include "../../src/metric/map_metric.hpp"
#include "../../src/metric/multiclass_metric.hpp"
#include "../../src/metric/rank_metric.hpp"
#include "../../src/metric/regression_metric.hpp"
#include "../../src/metric/xentropy_metric.hpp"

namespace {

using Falcata::Config;
using Falcata::CopyFromHostToCUDADevice;
using Falcata::CUDAVector;
using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::Metadata;
using Falcata::Metric;

TEST(CUDAMetricsAll, AllBuiltinMetricsAreCUDAMetrics) {
  // Verify that every single built-in metric dispatches to a native GPU metric when boosting on CUDA.
  Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;
  cfg.objective = "regression";
  cfg.num_class = 3;
  cfg.quantile_alpha = {0.2, 0.5, 0.8};
  cfg.ordinal_thresholds = {-0.5, 0.5};
  const std::vector<std::string> metrics = {
      "l2", "rmse", "l1", "quantile", "multi_quantile", "huber", "fair", "poisson",
      "binary_logloss", "binary_focal", "binary_error",
      "fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff",
      "auc", "average_precision", "auc_mu", "ndcg", "map",
      "multi_logloss", "multi_error", "multi_rmse", "multi_binary_logloss",
      "cross_entropy", "cross_entropy_lambda", "kullback_leibler",
      "mape", "gamma", "gamma_deviance", "mean_gamma_deviance", "poisson_deviance", "tweedie", "tweedie_deviance", "r2",
      "negbin", "negbin_deviance", "multi_regression", "pearson",
      "aft_nll", "cox_nll", "c_index", "rmse_with_uncertainty",
      "dist_nll", "dist_crps", "era_corr", "era_sharpe", "ordinal_cdf", "ordinal_rmse",
  };
  for (const std::string& name : metrics) {
    std::unique_ptr<Metric> m(Metric::CreateMetric(name, cfg));
    ASSERT_NE(m, nullptr) << "Failed to create metric " << name;
    EXPECT_TRUE(m->IsCUDAMetric()) << "Metric " << name << " fell back to CPU!";
  }
}

TEST(CUDAMetricsAll, BinaryAUCAndAPExactCPUParityWithTiesWeightsAndNaN) {
  constexpr data_size_t kN = 12000;
  std::vector<label_t> labels(kN);
  std::vector<label_t> weights(kN);
  std::vector<double> scores(kN);
  uint64_t rng = 0x123456789abcdef0ULL;
  auto next_u32 = [&rng]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  for (data_size_t i = 0; i < kN; ++i) {
    labels[i] = (next_u32() % 5 == 0) ? 1.0f : 0.0f;
    weights[i] = (i % 17 == 0) ? 0.0f : static_cast<label_t>(1 + (next_u32() % 8)) * 0.25f;
    // Heavy tie groups plus -0.0 and +0.0 ties.
    const uint32_t bucket = next_u32() % 50;
    if (bucket == 0) {
      scores[i] = -0.0;
    } else if (bucket == 1) {
      scores[i] = +0.0;
    } else {
      scores[i] = static_cast<double>(static_cast<int>(bucket) - 25) * 0.125;
    }
  }

  Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;

  for (bool weighted : {false, true}) {
    Metadata meta;
    meta.Init(kN, -1, -1);
    meta.SetLabel(labels.data(), kN);
    if (weighted) meta.SetWeights(weights.data(), kN);
    meta.CreateCUDAMetadata(0);

    Falcata::AUCMetric cpu_auc(cfg);
    Falcata::CUDAAUCMetric gpu_auc(cfg);
    Falcata::AveragePrecisionMetric cpu_ap(cfg);
    Falcata::CUDAAveragePrecisionMetric gpu_ap(cfg);
    cpu_auc.Init(meta, kN);
    gpu_auc.Init(meta, kN);
    cpu_ap.Init(meta, kN);
    gpu_ap.Init(meta, kN);

    CUDAVector<double> d_scores(kN);
    CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), kN, __FILE__, __LINE__);

    EXPECT_NEAR(gpu_auc.Eval(d_scores.RawDataReadOnly(), nullptr)[0],
                cpu_auc.Eval(scores.data(), nullptr)[0], 1e-12)
        << "weighted=" << weighted;
    EXPECT_NEAR(gpu_ap.Eval(d_scores.RawDataReadOnly(), nullptr)[0],
                cpu_ap.Eval(scores.data(), nullptr)[0], 1e-12)
        << "weighted=" << weighted;

    // Indexed subset evaluation via CUDABinaryRankingWorkspace (used by CUDAEnsembleTrainer).
    std::vector<data_size_t> sub_idx;
    std::vector<label_t> sub_l, sub_w;
    std::vector<double> sub_s;
    double sub_wsum = 0.0;
    for (data_size_t i = 0; i < kN; i += 3) {
      sub_idx.push_back(i);
      sub_l.push_back(labels[i]);
      sub_s.push_back(scores[i]);
      if (weighted) {
        sub_w.push_back(weights[i]);
        sub_wsum += weights[i];
      } else {
        sub_wsum += 1.0;
      }
    }
    CUDAVector<data_size_t> d_sub_idx;
    d_sub_idx.InitFromHostVector(sub_idx);
    Falcata::CUDABinaryRankingWorkspace ws;
    bool had_nan = false;
    const double ws_auc = ws.EvalBinary(
        d_scores.RawDataReadOnly(), meta.cuda_metadata()->cuda_label(),
        weighted ? meta.cuda_metadata()->cuda_weights() : nullptr,
        d_sub_idx.RawDataReadOnly(), /*scores_indexed=*/true,
        static_cast<data_size_t>(sub_idx.size()), sub_wsum, /*compute_ap=*/false, nullptr, &had_nan);
    EXPECT_FALSE(had_nan);
    Metadata sub_meta;
    sub_meta.Init(static_cast<data_size_t>(sub_idx.size()), -1, -1);
    sub_meta.SetLabel(sub_l.data(), static_cast<data_size_t>(sub_idx.size()));
    if (weighted) sub_meta.SetWeights(sub_w.data(), static_cast<data_size_t>(sub_idx.size()));
    Falcata::AUCMetric cpu_sub_auc(cfg);
    cpu_sub_auc.Init(sub_meta, static_cast<data_size_t>(sub_idx.size()));
    EXPECT_NEAR(ws_auc, cpu_sub_auc.Eval(sub_s.data(), nullptr)[0], 1e-12);

    // NaN score fallback matches CPU exactly.
    std::vector<double> nan_scores = scores;
    nan_scores[77] = std::numeric_limits<double>::quiet_NaN();
    CopyFromHostToCUDADevice<double>(d_scores.RawData(), nan_scores.data(), kN, __FILE__, __LINE__);
    EXPECT_NEAR(gpu_auc.Eval(d_scores.RawDataReadOnly(), nullptr)[0],
                cpu_auc.Eval(nan_scores.data(), nullptr)[0], 1e-12);
    EXPECT_NEAR(gpu_ap.Eval(d_scores.RawDataReadOnly(), nullptr)[0],
                cpu_ap.Eval(nan_scores.data(), nullptr)[0], 1e-12);
  }

  // Extreme dynamic-range weights [1, 2^53, 1, 1] on perfectly ranked data (no negative cancellation!).
  {
    std::vector<label_t> y_ext = {1.0f, 1.0f, 1.0f, 0.0f};
    std::vector<label_t> w_ext = {1.0f, static_cast<label_t>(9007199254740992.0), 1.0f, 1.0f};
    std::vector<double> s_ext = {3.0, 2.0, 1.0, 0.0};
    Metadata meta_ext;
    meta_ext.Init(4, -1, -1);
    meta_ext.SetLabel(y_ext.data(), 4);
    meta_ext.SetWeights(w_ext.data(), 4);
    meta_ext.CreateCUDAMetadata(0);
    Falcata::CUDAAUCMetric gpu_ext(cfg);
    gpu_ext.Init(meta_ext, 4);
    CUDAVector<double> d_se(4);
    CopyFromHostToCUDADevice<double>(d_se.RawData(), s_ext.data(), 4, __FILE__, __LINE__);
    EXPECT_NEAR(gpu_ext.Eval(d_se.RawDataReadOnly(), nullptr)[0], 1.0, 1e-12);
  }
}

TEST(CUDAMetricsAll, AucMuExactCPUParity) {
  constexpr data_size_t kN = 1500;
  constexpr int kC = 4;
  std::vector<label_t> labels(kN);
  std::vector<label_t> weights(kN);
  std::vector<double> scores(static_cast<size_t>(kN) * kC);
  uint64_t rng = 0xfeedface1234ULL;
  auto next_u32 = [&rng]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  for (data_size_t i = 0; i < kN; ++i) {
    labels[i] = static_cast<label_t>(i % kC);
    weights[i] = static_cast<label_t>(1 + (next_u32() % 5)) * 0.5f;
    for (int c = 0; c < kC; ++c) {
      scores[static_cast<size_t>(c) * kN + i] =
          static_cast<double>(static_cast<int>(next_u32() % 40) - 20) * 0.1;
    }
  }
  Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;
  cfg.num_class = kC;

  for (bool weighted : {false, true}) {
    Metadata meta;
    meta.Init(kN, -1, -1);
    meta.SetLabel(labels.data(), kN);
    if (weighted) meta.SetWeights(weights.data(), kN);
    meta.CreateCUDAMetadata(0);

    Falcata::AucMuMetric cpu_m(cfg);
    Falcata::CUDAAucMuMetric gpu_m(cfg);
    cpu_m.Init(meta, kN);
    gpu_m.Init(meta, kN);

    CUDAVector<double> d_scores(scores.size());
    CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), scores.size(), __FILE__, __LINE__);
    EXPECT_NEAR(gpu_m.Eval(d_scores.RawDataReadOnly(), nullptr)[0],
                cpu_m.Eval(scores.data(), nullptr)[0], 1e-10)
        << "weighted=" << weighted;
  }

  // Adversarial auc_mu cases:
  // (a) kEpsilon near-tie ([1e-16, 0, 0, 0] -> 0.5)
  // (b) Equal +Inf projections (-> CPU fallback parity: 0.0)
  // (c) Zero-weight nonempty class (-> NaN parity)
  // (d) Unweighted -> weighted metric reuse on same size
  {
    Config cfg2;
    cfg2.device_type = "cuda";
    cfg2.gpu_device_id = 0;
    cfg2.num_class = 2;

    std::vector<label_t> y2 = {0.0f, 1.0f};
    std::vector<double> s_near = {1e-16, 0.0, 0.0, 0.0};
    Metadata m2;
    m2.Init(2, -1, -1);
    m2.SetLabel(y2.data(), 2);
    m2.CreateCUDAMetadata(0);
    Falcata::AucMuMetric cpu2(cfg2);
    Falcata::CUDAAucMuMetric gpu2(cfg2);
    cpu2.Init(m2, 2);
    gpu2.Init(m2, 2);
    CUDAVector<double> d_s2(4);
    CopyFromHostToCUDADevice<double>(d_s2.RawData(), s_near.data(), 4, __FILE__, __LINE__);
    EXPECT_NEAR(gpu2.Eval(d_s2.RawDataReadOnly(), nullptr)[0], cpu2.Eval(s_near.data(), nullptr)[0], 1e-12);

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> s_inf = {inf, inf, 0.0, 0.0};
    CopyFromHostToCUDADevice<double>(d_s2.RawData(), s_inf.data(), 4, __FILE__, __LINE__);
    EXPECT_NEAR(gpu2.Eval(d_s2.RawDataReadOnly(), nullptr)[0], cpu2.Eval(s_inf.data(), nullptr)[0], 1e-12);

    std::vector<label_t> w_zero = {0.0f, 1.0f};
    Metadata m_zw;
    m_zw.Init(2, -1, -1);
    m_zw.SetLabel(y2.data(), 2);
    m_zw.SetWeights(w_zero.data(), 2);
    m_zw.CreateCUDAMetadata(0);
    cpu2.Init(m_zw, 2);
    gpu2.Init(m_zw, 2);
    CopyFromHostToCUDADevice<double>(d_s2.RawData(), s_near.data(), 4, __FILE__, __LINE__);
    EXPECT_TRUE(std::isnan(gpu2.Eval(d_s2.RawDataReadOnly(), nullptr)[0]));
    EXPECT_TRUE(std::isnan(cpu2.Eval(s_near.data(), nullptr)[0]));

    std::vector<label_t> y3 = {0.0f, 0.0f, 1.0f};
    std::vector<label_t> w3 = {9.0f, 1.0f, 1.0f};
    std::vector<double> s3 = {0.9, 0.1, 0.5, 0.1, 0.9, 0.5};
    Metadata m3_u, m3_w;
    m3_u.Init(3, -1, -1);
    m3_u.SetLabel(y3.data(), 3);
    m3_u.CreateCUDAMetadata(0);
    m3_w.Init(3, -1, -1);
    m3_w.SetLabel(y3.data(), 3);
    m3_w.SetWeights(w3.data(), 3);
    m3_w.CreateCUDAMetadata(0);
    CUDAVector<double> d_s3(6);
    CopyFromHostToCUDADevice<double>(d_s3.RawData(), s3.data(), 6, __FILE__, __LINE__);
    Falcata::CUDAAucMuMetric reuse_gpu(cfg2);
    Falcata::AucMuMetric reuse_cpu(cfg2);
    reuse_gpu.Init(m3_u, 3);
    (void)reuse_gpu.Eval(d_s3.RawDataReadOnly(), nullptr);
    reuse_gpu.Init(m3_w, 3);
    reuse_cpu.Init(m3_w, 3);
    EXPECT_NEAR(reuse_gpu.Eval(d_s3.RawDataReadOnly(), nullptr)[0],
                reuse_cpu.Eval(s3.data(), nullptr)[0], 1e-12);
  }
}

TEST(CUDAMetricsAll, NDCGAndMapExactCPUParitySmallAndLargeQueries) {
  // Include small queries (<=1024), all-zero query, and one large query (1500 docs > 1024) with score ties!
  const std::vector<data_size_t> q_sizes = {1, 5, 17, 100, 1500, 32};
  data_size_t total_n = 0;
  for (data_size_t s : q_sizes) total_n += s;
  std::vector<label_t> labels(total_n);
  std::vector<label_t> weights(total_n);
  std::vector<double> scores(total_n);
  uint64_t rng = 0xcafebabe77ULL;
  auto next_u32 = [&rng]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  data_size_t off = 0;
  for (size_t q = 0; q < q_sizes.size(); ++q) {
    const float qw = static_cast<float>(q + 1) * 0.5f;
    for (data_size_t i = 0; i < q_sizes[q]; ++i) {
      // Query 1 is all-zero labels -> tests the NDCG/MAP = 1.0 edge case.
      labels[off + i] = (q == 1) ? 0.0f : static_cast<label_t>(next_u32() % 5);
      weights[off + i] = qw;
      scores[off + i] = static_cast<double>(static_cast<int>(next_u32() % 20) - 10) * 0.25;
    }
    off += q_sizes[q];
  }

  Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;
  cfg.eval_at = {1, 3, 5, 10, 50};

  for (bool weighted : {false, true}) {
    Metadata meta;
    meta.Init(total_n, -1, -1);
    meta.SetLabel(labels.data(), total_n);
    meta.SetQuery(q_sizes.data(), static_cast<data_size_t>(q_sizes.size()));
    if (weighted) meta.SetWeights(weights.data(), total_n);
    meta.CreateCUDAMetadata(0);

    Falcata::NDCGMetric cpu_ndcg(cfg);
    Falcata::CUDANDCGMetric gpu_ndcg(cfg);
    Falcata::MapMetric cpu_map(cfg);
    Falcata::CUDAMapMetric gpu_map(cfg);
    cpu_ndcg.Init(meta, total_n);
    gpu_ndcg.Init(meta, total_n);
    cpu_map.Init(meta, total_n);
    gpu_map.Init(meta, total_n);

    CUDAVector<double> d_scores(total_n);
    CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), total_n, __FILE__, __LINE__);

    const auto c_ndcg = cpu_ndcg.Eval(scores.data(), nullptr);
    const auto g_ndcg = gpu_ndcg.Eval(d_scores.RawDataReadOnly(), nullptr);
    const auto g_ndcg_repeat = gpu_ndcg.Eval(d_scores.RawDataReadOnly(), nullptr);
    ASSERT_EQ(g_ndcg.size(), c_ndcg.size());
    for (size_t e = 0; e < c_ndcg.size(); ++e) {
      EXPECT_EQ(g_ndcg[e], g_ndcg_repeat[e]) << "NDCG must be bit-deterministic across repeats";
      EXPECT_NEAR(g_ndcg[e], c_ndcg[e], 1e-12) << "ndcg@" << cfg.eval_at[e] << " weighted=" << weighted;
    }

    const auto c_map = cpu_map.Eval(scores.data(), nullptr);
    const auto g_map = gpu_map.Eval(d_scores.RawDataReadOnly(), nullptr);
    const auto g_map_repeat = gpu_map.Eval(d_scores.RawDataReadOnly(), nullptr);
    ASSERT_EQ(g_map.size(), c_map.size());
    for (size_t e = 0; e < c_map.size(); ++e) {
      EXPECT_EQ(g_map[e], g_map_repeat[e]) << "MAP must be bit-deterministic across repeats";
      EXPECT_NEAR(g_map[e], c_map[e], 1e-12) << "map@" << cfg.eval_at[e] << " weighted=" << weighted;
    }
  }
}

TEST(CUDAMetricsAll, R2AndXEntropyMetricsExactCPUParity) {
  constexpr data_size_t kN = 4096;
  std::vector<label_t> labels(kN);
  std::vector<label_t> weights(kN);
  std::vector<double> probs(kN);
  std::vector<double> raw_scores(kN);
  for (data_size_t i = 0; i < kN; ++i) {
    labels[i] = static_cast<label_t>((i % 11) / 10.0);
    weights[i] = static_cast<label_t>(0.5 + (i % 7) * 0.25);
    probs[i] = 0.05 + 0.90 * static_cast<double>((i * 13) % 101) / 100.0;
    raw_scores[i] = -2.0 + 4.0 * static_cast<double>((i * 17) % 97) / 96.0;
  }

  Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;

  for (bool weighted : {false, true}) {
    Metadata meta;
    meta.Init(kN, -1, -1);
    meta.SetLabel(labels.data(), kN);
    if (weighted) meta.SetWeights(weights.data(), kN);
    meta.CreateCUDAMetadata(0);

    CUDAVector<double> d_probs(kN), d_raw(kN);
    CopyFromHostToCUDADevice<double>(d_probs.RawData(), probs.data(), kN, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<double>(d_raw.RawData(), raw_scores.data(), kN, __FILE__, __LINE__);

    Falcata::R2Metric cpu_r2(cfg);
    Falcata::CUDAR2Metric gpu_r2(cfg);
    cpu_r2.Init(meta, kN);
    gpu_r2.Init(meta, kN);
    EXPECT_NEAR(gpu_r2.Eval(d_raw.RawDataReadOnly(), nullptr)[0],
                cpu_r2.Eval(raw_scores.data(), nullptr)[0], 1e-12);

    Falcata::CrossEntropyMetric cpu_xe(cfg);
    Falcata::CUDACrossEntropyMetric gpu_xe(cfg);
    cpu_xe.Init(meta, kN);
    gpu_xe.Init(meta, kN);
    EXPECT_NEAR(gpu_xe.Eval(d_probs.RawDataReadOnly(), nullptr)[0],
                cpu_xe.Eval(probs.data(), nullptr)[0], 1e-12);

    Falcata::CrossEntropyLambdaMetric cpu_xel(cfg);
    Falcata::CUDACrossEntropyLambdaMetric gpu_xel(cfg);
    cpu_xel.Init(meta, kN);
    gpu_xel.Init(meta, kN);
    EXPECT_NEAR(gpu_xel.Eval(d_raw.RawDataReadOnly(), nullptr)[0],
                cpu_xel.Eval(raw_scores.data(), nullptr)[0], 1e-12);

    Falcata::KullbackLeiblerDivergence cpu_kl(cfg);
    Falcata::CUDAKullbackLeiblerDivergence gpu_kl(cfg);
    cpu_kl.Init(meta, kN);
    gpu_kl.Init(meta, kN);
    EXPECT_NEAR(gpu_kl.Eval(d_probs.RawDataReadOnly(), nullptr)[0],
                cpu_kl.Eval(probs.data(), nullptr)[0], 1e-12);
  }
}

}  // namespace

#endif  // USE_CUDA
