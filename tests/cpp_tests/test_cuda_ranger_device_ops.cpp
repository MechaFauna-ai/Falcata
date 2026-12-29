/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/ranger_forest.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../src/ranger/cuda/cuda_ranger_buffer.hpp"
#include "../../src/ranger/cuda/cuda_ranger_device_ops.hpp"
#include "../../src/ranger/geurts_math.hpp"
#include "../../src/ranger/ranger_internal.hpp"

namespace {

using Falcata::DeserializeRangerForest;
using Falcata::FitRangerForestCPU;
using Falcata::FitRangerForestCUDA;
using Falcata::kRangerDeviceCUDA;
using Falcata::kRangerFactorIgnore;
using Falcata::kRangerFactorOrder;
using Falcata::kRangerImpPermutation;
using Falcata::kRangerSEInfJack;
using Falcata::kRangerSEJack;
using Falcata::kRangerSENone;
using Falcata::kRangerSplitGeurts;
using Falcata::kRangerSplitGini;
using Falcata::kRangerSplitVariance;
using Falcata::kRangerTaskClassification;
using Falcata::kRangerTaskProbability;
using Falcata::kRangerTaskRegression;
using Falcata::RangerFitInput;
using Falcata::RangerForestModel;
using Falcata::RangerParams;
using Falcata::SerializeRangerForest;
using Falcata::ranger_detail::BinForForest;
using Falcata::ranger_detail::BinnedRangerData;
using Falcata::ranger_detail::ComputeOOBAndPermImportance;
using Falcata::ranger_detail::ComputeOOBAndPermImportanceCUDA;
using Falcata::ranger_detail::CudaBuf;
using Falcata::ranger_detail::GeurtsData;
using Falcata::ranger_detail::GeurtsMinWeight;
using Falcata::ranger_detail::PrepareGeurts;
using Falcata::ranger_detail::RangerRowSamplerCUDA;
using Falcata::ranger_detail::SampleGeurtsRows;
using Falcata::ranger_detail::SampleTreeRows;

bool HasCudaDevice() {
  int cnt = 0;
  return cudaGetDeviceCount(&cnt) == cudaSuccess && cnt > 0;
}

void VerifyRowSamplerCase(const RangerFitInput& input,
                          const RangerParams& params,
                          int32_t num_trees,
                          int32_t batch_size,
                          const char* label) {
  const int32_t n = input.n_rows;
  RangerRowSamplerCUDA sampler;
  sampler.Init(input, params, num_trees);

  CudaBuf<uint16_t> d_inbag;
  CudaBuf<int32_t> d_row_idx;
  CudaBuf<int32_t> d_root_len;
  d_inbag.Alloc(static_cast<size_t>(batch_size) * static_cast<size_t>(n));
  d_row_idx.Alloc(static_cast<size_t>(batch_size) * static_cast<size_t>(n));
  d_root_len.Alloc(static_cast<size_t>(batch_size));

  std::vector<uint16_t> gpu_inbag_all(static_cast<size_t>(n) * static_cast<size_t>(num_trees), 0u);
  std::vector<uint16_t> h_inbag_batch;
  std::vector<int32_t> h_rows_batch;
  std::vector<int32_t> h_root_len;

  for (int32_t t0 = 0; t0 < num_trees; t0 += batch_size) {
    const int32_t B = std::min(batch_size, num_trees - t0);
    sampler.SampleBatch(t0, B, d_inbag.ptr, d_row_idx.ptr, d_root_len.ptr, &h_root_len,
                        gpu_inbag_all.data(), num_trees, 2);

    h_inbag_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(n));
    h_rows_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(n));
    ASSERT_EQ(cudaMemcpy(h_inbag_batch.data(), d_inbag.ptr,
                         h_inbag_batch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows_batch.data(), d_row_idx.ptr,
                         h_rows_batch.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (int32_t b = 0; b < B; ++b) {
      std::vector<uint16_t> cpu_inbag;
      std::vector<int32_t> cpu_rows;
      SampleTreeRows(input, params, t0 + b, &cpu_inbag, &cpu_rows);

      ASSERT_EQ(h_root_len[static_cast<size_t>(b)], static_cast<int32_t>(cpu_rows.size()))
          << label << " tree=" << (t0 + b);
      const uint16_t* g_ib = h_inbag_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n);
      const int32_t* g_rows = h_rows_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n);
      for (int32_t r = 0; r < n; ++r) {
        ASSERT_EQ(g_ib[r], cpu_inbag[static_cast<size_t>(r)]) << label << " tree=" << (t0 + b) << " r=" << r;
        ASSERT_EQ(gpu_inbag_all[static_cast<size_t>(r) * static_cast<size_t>(num_trees) + static_cast<size_t>(t0 + b)],
                  cpu_inbag[static_cast<size_t>(r)])
            << label << " keep_inbag tree=" << (t0 + b) << " r=" << r;
      }
      for (size_t i = 0; i < cpu_rows.size(); ++i) {
        ASSERT_EQ(g_rows[i], cpu_rows[i]) << label << " active_row tree=" << (t0 + b) << " i=" << i;
      }
    }
  }
}

TEST(RangerDeviceOpsCUDA, RowSamplingBitIdenticalAllFiveModesAndGeurtsMinWeight) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available.";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> unif(0.1f, 5.0f);

  const int32_t n_small = 1024;
  const int32_t p = 4;
  std::vector<float> X(static_cast<size_t>(n_small) * static_cast<size_t>(p));
  std::vector<float> y_reg(static_cast<size_t>(n_small));
  std::vector<float> y_cls(static_cast<size_t>(n_small));
  std::vector<float> cw(static_cast<size_t>(n_small));
  for (int32_t r = 0; r < n_small; ++r) {
    for (int32_t f = 0; f < p; ++f) X[static_cast<size_t>(r) * p + f] = norm(rng);
    y_reg[static_cast<size_t>(r)] = X[static_cast<size_t>(r) * p];
    y_cls[static_cast<size_t>(r)] = static_cast<float>(r % 3);
    cw[static_cast<size_t>(r)] = (r % 11 == 0) ? 0.0f : unif(rng);
  }
  y_reg[7] = std::numeric_limits<float>::quiet_NaN();

  RangerFitInput in;
  in.x = X.data();
  in.y = y_reg.data();
  in.n_rows = n_small;
  in.n_features = p;
  in.num_classes = 1;

  // Mode 1: replace=1, uniform weights.
  {
    RangerParams pr;
    pr.replace = 1;
    pr.sample_fraction = 1.0;
    pr.seed = 11u;
    VerifyRowSamplerCase(in, pr, 10, 4, "replace1_uniform");
  }
  // Mode 2: replace=1, weighted + holdout zeros.
  {
    RangerFitInput in_w = in;
    in_w.case_weights = cw.data();
    RangerParams pr;
    pr.replace = 1;
    pr.sample_fraction = 0.8;
    pr.holdout = 1;
    pr.seed = 22u;
    VerifyRowSamplerCase(in_w, pr, 10, 4, "replace1_weighted_holdout");
  }
  // Mode 3: replace=0, k_eff >= m.
  {
    RangerParams pr;
    pr.replace = 0;
    pr.sample_fraction = 1.0;
    pr.seed = 33u;
    VerifyRowSamplerCase(in, pr, 6, 4, "replace0_all");
  }
  // Mode 4a: replace=0, uniform weights, Fisher-Yates shared memory path (m <= 8192).
  {
    RangerParams pr;
    pr.replace = 0;
    pr.sample_fraction = 0.632;
    pr.seed = 44u;
    VerifyRowSamplerCase(in, pr, 10, 4, "replace0_fy_smem");
  }
  // Mode 4b: replace=0, uniform weights, Fisher-Yates global memory path (m > 8192).
  {
    const int32_t n_big = 10000;
    std::vector<float> X_big(static_cast<size_t>(n_big) * 2, 1.0f);
    std::vector<float> y_big(static_cast<size_t>(n_big), 0.5f);
    RangerFitInput in_big;
    in_big.x = X_big.data();
    in_big.y = y_big.data();
    in_big.n_rows = n_big;
    in_big.n_features = 2;
    in_big.num_classes = 1;
    RangerParams pr;
    pr.replace = 0;
    pr.sample_fraction = 0.632;
    pr.seed = 45u;
    VerifyRowSamplerCase(in_big, pr, 6, 3, "replace0_fy_global");
  }
  // Mode 5: replace=0, weighted (Efraimidis-Spirakis).
  {
    RangerFitInput in_w = in;
    in_w.case_weights = cw.data();
    RangerParams pr;
    pr.replace = 0;
    pr.sample_fraction = 0.6;
    pr.seed = 55u;
    VerifyRowSamplerCase(in_w, pr, 8, 4, "replace0_weighted_es");
  }
  // Mode 6: per_class_sample_frac (both replace=1 and replace=0 with weights).
  {
    const double pcsf[3] = {0.5, 0.75, 0.6};
    RangerFitInput in_c = in;
    in_c.y = y_cls.data();
    in_c.num_classes = 3;
    in_c.per_class_sample_frac = pcsf;
    in_c.case_weights = cw.data();
    RangerParams pr;
    pr.task_type = kRangerTaskProbability;
    pr.replace = 1;
    pr.seed = 66u;
    VerifyRowSamplerCase(in_c, pr, 8, 4, "per_class_replace1_w");
    pr.replace = 0;
    pr.seed = 67u;
    VerifyRowSamplerCase(in_c, pr, 8, 4, "per_class_replace0_w");
  }
  // GeurtsMinWeight GPU vs CPU exact int64 parity.
  {
    std::vector<double> sw(static_cast<size_t>(n_small));
    for (int32_t r = 0; r < n_small; ++r) sw[static_cast<size_t>(r)] = static_cast<double>(unif(rng));
    RangerFitInput in_g = in;
    in_g.sample_weights = sw.data();
    RangerParams pr;
    pr.split_rule = kRangerSplitGeurts;
    pr.replace = 1;
    pr.sample_fraction = 0.8;
    pr.min_weight_fraction = 0.1;
    pr.seed = 77u;
    const GeurtsData gd = PrepareGeurts(in_g, pr);
    RangerFitInput draw_in = in_g;
    draw_in.case_weights = gd.draw_weight.data();
    RangerParams draw_p = pr;
    draw_p.sample_fraction = gd.sample_fraction;

    RangerRowSamplerCUDA sampler;
    sampler.Init(draw_in, draw_p, 8);
    CudaBuf<uint16_t> d_ib;
    CudaBuf<int32_t> d_rows, d_rlen;
    CudaBuf<int64_t> d_qw;
    d_ib.Alloc(static_cast<size_t>(8) * static_cast<size_t>(n_small));
    d_rows.Alloc(static_cast<size_t>(8) * static_cast<size_t>(n_small));
    d_rlen.Alloc(8);
    d_qw.Upload(gd.q_weight.data(), gd.q_weight.size());
    std::vector<int32_t> h_rlen;
    std::vector<int64_t> gpu_mw;
    sampler.SampleBatch(0, 8, d_ib.ptr, d_rows.ptr, d_rlen.ptr, &h_rlen, nullptr, 8, 2);
    sampler.ComputeGeurtsMinWeightBatch(8, d_ib.ptr, d_qw.ptr, static_cast<int64_t>(gd.unit),
                                        gd.min_weight_fraction, &gpu_mw);
    for (int32_t t = 0; t < 8; ++t) {
      std::vector<uint16_t> c_ib;
      std::vector<int32_t> c_rows;
      SampleGeurtsRows(in_g, pr, gd, t, &c_ib, &c_rows);
      const int64_t cpu_mw = GeurtsMinWeight(gd, c_rows, c_ib);
      EXPECT_EQ(gpu_mw[static_cast<size_t>(t)], cpu_mw) << "GeurtsMinWeight tree=" << t;
    }
  }
}

TEST(RangerDeviceOpsCUDA, IdenticalModelOOBPermLocalAndPredictParityWithDevicePointers) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available.";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

  std::mt19937 rng(1289);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const int32_t n = 600;
  const int32_t p = 8;
  std::vector<float> X(static_cast<size_t>(n) * static_cast<size_t>(p));
  std::vector<float> y_reg(static_cast<size_t>(n));
  std::vector<float> y_cls(static_cast<size_t>(n));
  std::vector<uint8_t> is_cat(static_cast<size_t>(p), 0u);
  is_cat[0] = 1u;
  for (int32_t r = 0; r < n; ++r) {
    X[static_cast<size_t>(r) * p + 0] = static_cast<float>((r * 7) % 10);
    for (int32_t f = 1; f < p; ++f) X[static_cast<size_t>(r) * p + f] = norm(rng);
    if (r % 17 == 0) X[static_cast<size_t>(r) * p + 1] = std::numeric_limits<float>::quiet_NaN();
    if (r % 23 == 0) X[static_cast<size_t>(r) * p + 0] = std::numeric_limits<float>::quiet_NaN();
    y_reg[static_cast<size_t>(r)] =
        2.0f * (std::isfinite(X[static_cast<size_t>(r) * p + 1]) ? X[static_cast<size_t>(r) * p + 1] : 0.0f) -
        1.5f * X[static_cast<size_t>(r) * p + 2] + ((r % 10 < 5) ? 1.5f : -1.5f);
    y_cls[static_cast<size_t>(r)] = static_cast<float>((y_reg[static_cast<size_t>(r)] > 0.5f)
                                                           ? 2
                                                           : ((y_reg[static_cast<size_t>(r)] < -0.5f) ? 0 : 1));
  }

  // Build test queries of size 4500 (> 4096 to exercise tiled path) and 64 (< 4096 to exercise warp path).
  const int32_t n_big_test = 4500;
  std::vector<float> X_test(static_cast<size_t>(n_big_test) * static_cast<size_t>(p));
  for (int32_t r = 0; r < n_big_test; ++r) {
    X_test[static_cast<size_t>(r) * p + 0] = static_cast<float>(r % 12);  // includes unseen cats 10, 11
    for (int32_t f = 1; f < p; ++f) X_test[static_cast<size_t>(r) * p + f] = norm(rng);
    if (r % 19 == 0) X_test[static_cast<size_t>(r) * p + 1] = std::numeric_limits<float>::quiet_NaN();
  }

  for (int tc = 0; tc < 4; ++tc) {
    RangerFitInput in;
    in.x = X.data();
    in.y = (tc == 0 || tc == 1) ? y_reg.data() : y_cls.data();
    in.n_rows = n;
    in.n_features = p;
    in.num_classes = (tc == 0 || tc == 1) ? 1 : 3;
    in.is_categorical = (tc == 1) ? nullptr : is_cat.data();

    RangerParams pr;
    pr.task_type = (tc <= 1) ? kRangerTaskRegression : ((tc == 2) ? kRangerTaskProbability : kRangerTaskClassification);
    pr.split_rule = (tc <= 1) ? kRangerSplitVariance : kRangerSplitGini;
    pr.num_trees = 40;
    pr.max_depth = 6;
    pr.importance_mode = kRangerImpPermutation;
    pr.scale_permutation_importance = (tc % 2);
    pr.local_importance = 1;
    pr.keep_inbag = 1;
    pr.quantreg = (tc <= 1) ? 1 : 0;
    pr.respect_unordered_factors = (tc == 0) ? kRangerFactorOrder : kRangerFactorIgnore;
    pr.sklearn_rules = (tc == 1) ? 1 : 0;
    pr.seed = static_cast<uint32_t>(100 + tc);

    auto cpu_model = FitRangerForestCPU(in, pr);
    RangerForestModel gpu_model = *cpu_model;
    gpu_model.used_cuda = true;
    gpu_model.params.device_type = kRangerDeviceCUDA;

    // 1. Compare ComputeOOBAndPermImportanceCUDA directly on the EXACT same trees & inbag counts!
    const BinnedRangerData binned = BinForForest(in, pr, 2);
    CudaBuf<uint8_t> d_bins;
    CudaBuf<float> d_y;
    d_bins.Upload(binned.bins.data(), binned.bins.size());
    d_y.Upload(in.y, static_cast<size_t>(n));
    const int32_t row_words = (n + 31) / 32;
    std::vector<uint32_t> h_bits(static_cast<size_t>(pr.num_trees) * static_cast<size_t>(row_words), 0u);
    for (int32_t t = 0; t < pr.num_trees; ++t) {
      for (int32_t r = 0; r < n; ++r) {
        if (cpu_model->inbag_counts[static_cast<size_t>(r) * static_cast<size_t>(pr.num_trees) + static_cast<size_t>(t)] != 0u) {
          h_bits[static_cast<size_t>(t) * static_cast<size_t>(row_words) + static_cast<size_t>(r >> 5)] |=
              (1u << (r & 31));
        }
      }
    }
    CudaBuf<uint32_t> d_bits;
    d_bits.Upload(h_bits.data(), h_bits.size());

    gpu_model.oob_predictions.clear();
    gpu_model.oob_error = -1.0;
    gpu_model.importance_raw.clear();
    gpu_model.importance_normalized.clear();
    gpu_model.local_importance.clear();
    ComputeOOBAndPermImportanceCUDA(in, pr, d_bins.ptr, d_y.ptr, d_bits.ptr, &gpu_model);

    ASSERT_EQ(gpu_model.oob_predictions.size(), cpu_model->oob_predictions.size());
    for (size_t i = 0; i < cpu_model->oob_predictions.size(); ++i) {
      if (std::isnan(cpu_model->oob_predictions[i])) {
        EXPECT_TRUE(std::isnan(gpu_model.oob_predictions[i])) << "tc=" << tc << " i=" << i;
      } else {
        EXPECT_DOUBLE_EQ(gpu_model.oob_predictions[i], cpu_model->oob_predictions[i]) << "tc=" << tc << " i=" << i;
      }
    }
    EXPECT_NEAR(gpu_model.oob_error, cpu_model->oob_error, 1e-12) << "tc=" << tc;
    for (int32_t f = 0; f < p; ++f) {
      EXPECT_NEAR(gpu_model.importance_raw[static_cast<size_t>(f)],
                  cpu_model->importance_raw[static_cast<size_t>(f)], 1e-11)
          << "tc=" << tc << " f=" << f;
      EXPECT_NEAR(gpu_model.importance_normalized[static_cast<size_t>(f)],
                  cpu_model->importance_normalized[static_cast<size_t>(f)], 1e-11)
          << "tc=" << tc << " f=" << f;
    }
    ASSERT_EQ(gpu_model.local_importance.size(), cpu_model->local_importance.size());
    for (size_t i = 0; i < cpu_model->local_importance.size(); ++i) {
      EXPECT_NEAR(gpu_model.local_importance[i], cpu_model->local_importance[i], 1e-11) << "tc=" << tc << " i=" << i;
    }

    // 2. Compare Predict on both warp (<4096) and tiled (>=4096) sizes, host & device pointers.
    const int32_t out_dim = (pr.task_type == kRangerTaskRegression) ? 1 : pr.num_trees ? in.num_classes : 1;
    for (int32_t nt : {64, n_big_test}) {
      std::vector<double> p_cpu(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));
      std::vector<double> p_gpu(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));
      cpu_model->Predict(X_test.data(), nt, kRangerSENone, 2, p_cpu.data(), nullptr);
      gpu_model.Predict(X_test.data(), nt, kRangerSENone, 2, p_gpu.data(), nullptr);
      for (size_t i = 0; i < p_cpu.size(); ++i) {
        EXPECT_DOUBLE_EQ(p_gpu[i], p_cpu[i]) << "Predict tc=" << tc << " nt=" << nt << " i=" << i;
      }
    }

    // Device pointers end-to-end (x, preds, se, nodes, quantiles).
    {
      const int32_t nt = 64;
      CudaBuf<float> d_x_test;
      CudaBuf<double> d_preds_out, d_se_out;
      d_x_test.Upload(X_test.data(), static_cast<size_t>(nt) * static_cast<size_t>(p));
      d_preds_out.Alloc(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));
      d_se_out.Alloc(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));

      for (int32_t se_mode : {kRangerSEInfJack, kRangerSEJack}) {
        std::vector<double> p_cpu(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));
        std::vector<double> s_cpu(static_cast<size_t>(nt) * static_cast<size_t>(out_dim));
        cpu_model->Predict(X_test.data(), nt, se_mode, 2, p_cpu.data(), s_cpu.data());
        gpu_model.Predict(d_x_test.ptr, nt, se_mode, 2, d_preds_out.ptr, d_se_out.ptr);

        std::vector<double> p_dev(p_cpu.size()), s_dev(s_cpu.size());
        ASSERT_EQ(cudaMemcpy(p_dev.data(), d_preds_out.ptr, p_dev.size() * sizeof(double), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(s_dev.data(), d_se_out.ptr, s_dev.size() * sizeof(double), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (size_t i = 0; i < p_cpu.size(); ++i) {
          EXPECT_DOUBLE_EQ(p_dev[i], p_cpu[i]) << "SE pred tc=" << tc << " se_mode=" << se_mode;
          EXPECT_NEAR(s_dev[i], s_cpu[i], 1e-10) << "SE val tc=" << tc << " se_mode=" << se_mode << " i=" << i;
        }
      }

      // PredictTerminalNodes (device pointers).
      std::vector<int32_t> n_cpu(static_cast<size_t>(nt) * static_cast<size_t>(pr.num_trees));
      CudaBuf<int32_t> d_nodes_out;
      d_nodes_out.Alloc(n_cpu.size());
      cpu_model->PredictTerminalNodes(X_test.data(), nt, 2, n_cpu.data());
      gpu_model.PredictTerminalNodes(d_x_test.ptr, nt, 2, d_nodes_out.ptr);
      std::vector<int32_t> n_dev(n_cpu.size());
      ASSERT_EQ(cudaMemcpy(n_dev.data(), d_nodes_out.ptr, n_dev.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(n_dev, n_cpu) << "PredictTerminalNodes tc=" << tc;

      // PredictQuantiles (device pointers) when quantreg == 1.
      if (pr.quantreg != 0) {
        const std::vector<double> qs = {-0.1, 0.0, 0.1, 0.5, 0.9, 1.0, 1.2};
        std::vector<double> q_cpu(static_cast<size_t>(nt) * qs.size());
        CudaBuf<double> d_qs, d_q_out;
        d_qs.Upload(qs.data(), qs.size());
        d_q_out.Alloc(q_cpu.size());
        cpu_model->PredictQuantiles(X_test.data(), nt, qs.data(), static_cast<int32_t>(qs.size()), 2, q_cpu.data());
        gpu_model.PredictQuantiles(d_x_test.ptr, nt, d_qs.ptr, static_cast<int32_t>(qs.size()), 2, d_q_out.ptr);
        std::vector<double> q_dev(q_cpu.size());
        ASSERT_EQ(cudaMemcpy(q_dev.data(), d_q_out.ptr, q_dev.size() * sizeof(double), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (size_t i = 0; i < q_cpu.size(); ++i) {
          EXPECT_NEAR(q_dev[i], q_cpu[i], 1e-6) << "Quantiles tc=" << tc << " i=" << i;
        }
      }
    }

    // 3. Serialization round-trip + cache invalidation check.
    std::string bytes;
    SerializeRangerForest(gpu_model, &bytes);
    std::unique_ptr<RangerForestModel> restored;
    DeserializeRangerForest(bytes.data(), bytes.size(), &restored);
    ASSERT_TRUE(restored->used_cuda);
    std::vector<double> p_orig(64 * static_cast<size_t>(out_dim));
    std::vector<double> p_rest(64 * static_cast<size_t>(out_dim));
    gpu_model.Predict(X_test.data(), 64, kRangerSENone, 2, p_orig.data(), nullptr);
    restored->Predict(X_test.data(), 64, kRangerSENone, 2, p_rest.data(), nullptr);
    EXPECT_EQ(p_rest, p_orig);

    // Mutate a leaf value and invalidate CUDA cache: predictions must reflect mutation.
    if (pr.task_type == kRangerTaskRegression) {
      for (size_t nid = 0; nid < restored->trees[0].left_child.size(); ++nid) {
        if (restored->trees[0].left_child[nid] < 0) {
          restored->trees[0].node_values[nid] += 1000.0;
        }
      }
      restored->InvalidatePredictCache();
      std::vector<double> p_mut(64);
      restored->Predict(X_test.data(), 64, kRangerSENone, 2, p_mut.data(), nullptr);
      for (int32_t r = 0; r < 64; ++r) {
        EXPECT_NEAR(p_mut[static_cast<size_t>(r)] - p_orig[static_cast<size_t>(r)],
                    1000.0 / static_cast<double>(pr.num_trees), 1e-9);
      }
    }
  }
}

TEST(RangerDeviceOpsCUDA, QuantileExactBoundaryAndNaNAndTiedWeightSamplingParity) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available.";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

  // 1. Exact cumulative-weight boundary regression (26 equal-weight observations 0..25 at q=0.5) + NaN quantile.
  {
    const int32_t n = 26;
    std::vector<float> X(static_cast<size_t>(n), 0.0f);  // constant feature -> single unsplit root leaf
    std::vector<float> y(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) y[static_cast<size_t>(i)] = static_cast<float>(i);
    RangerFitInput in;
    in.x = X.data();
    in.y = y.data();
    in.n_rows = n;
    in.n_features = 1;
    in.num_classes = 1;
    RangerParams pr;
    pr.num_trees = 1;
    pr.replace = 0;
    pr.sample_fraction = 1.0;
    pr.quantreg = 1;
    pr.seed = 1u;

    auto cpu_m = FitRangerForestCPU(in, pr);
    auto gpu_m = FitRangerForestCUDA(in, pr);

    const std::vector<double> qs = {
        0.0, 0.25, 0.5, 0.75, 1.0,
        std::numeric_limits<double>::quiet_NaN(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
    };
    std::vector<double> q_cpu(qs.size()), q_gpu(qs.size());
    cpu_m->PredictQuantiles(X.data(), 1, qs.data(), static_cast<int32_t>(qs.size()), 1, q_cpu.data());
    gpu_m->PredictQuantiles(X.data(), 1, qs.data(), static_cast<int32_t>(qs.size()), 1, q_gpu.data());
    for (size_t i = 0; i < qs.size(); ++i) {
      EXPECT_DOUBLE_EQ(q_gpu[i], q_cpu[i]) << "quantile idx=" << i;
    }
    EXPECT_DOUBLE_EQ(q_gpu[2], 12.0);  // exact median boundary
  }

  // 2. Tied-weight Efraimidis-Spirakis sampling parity (100,000 rows, w[0]=2, rest 1, sf=0.20698).
  {
    const int32_t n = 100000;
    std::vector<float> X(static_cast<size_t>(n), 1.0f);
    std::vector<float> y(static_cast<size_t>(n), 1.0f);
    std::vector<float> w(static_cast<size_t>(n), 1.0f);
    w[0] = 2.0f;
    RangerFitInput in;
    in.x = X.data();
    in.y = y.data();
    in.case_weights = w.data();
    in.n_rows = n;
    in.n_features = 1;
    in.num_classes = 1;
    RangerParams pr;
    pr.replace = 0;
    pr.sample_fraction = 0.20698;
    pr.seed = 42u;
    VerifyRowSamplerCase(in, pr, 2, 2, "tied_es_100k");
  }
}

TEST(RangerDeviceOpsCUDA, HighClassCountsZeroOOBAndConcurrentCacheInvalidation) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available.";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

  std::mt19937 rng(777);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const int32_t n = 400;
  const int32_t p = 6;
  std::vector<float> X(static_cast<size_t>(n) * static_cast<size_t>(p));
  for (float& v : X) v = norm(rng);

  // High class counts C=16 (in [9, 32]) and C=40 (> 32) on both probability and hard-vote classification.
  for (int32_t C : {16, 40}) {
    std::vector<float> y(static_cast<size_t>(n));
    for (int32_t r = 0; r < n; ++r) y[static_cast<size_t>(r)] = static_cast<float>(r % C);
    for (int32_t task : {kRangerTaskProbability, kRangerTaskClassification}) {
      RangerFitInput in;
      in.x = X.data();
      in.y = y.data();
      in.n_rows = n;
      in.n_features = p;
      in.num_classes = C;
      RangerParams pr;
      pr.task_type = task;
      pr.split_rule = kRangerSplitGeurts;
      pr.num_trees = 40;
      pr.max_depth = 5;
      pr.replace = 1;
      pr.seed = static_cast<uint32_t>(500 + C + task);

      auto cpu_m = FitRangerForestCPU(in, pr);
      auto gpu_m = FitRangerForestCUDA(in, pr);
      EXPECT_EQ(gpu_m->oob_predictions, cpu_m->oob_predictions) << "C=" << C << " task=" << task;
      std::vector<double> p_cpu(static_cast<size_t>(n) * static_cast<size_t>(C));
      std::vector<double> p_gpu(static_cast<size_t>(n) * static_cast<size_t>(C));
      cpu_m->Predict(X.data(), n, kRangerSENone, 2, p_cpu.data(), nullptr);
      gpu_m->Predict(X.data(), n, kRangerSENone, 2, p_gpu.data(), nullptr);
      EXPECT_EQ(p_gpu, p_cpu) << "C=" << C << " task=" << task;
    }
  }

  // Zero-OOB fast path (replace=0, sample_fraction=1.0, sklearn_rules=1).
  {
    std::vector<float> y_reg(static_cast<size_t>(n));
    for (int32_t r = 0; r < n; ++r) y_reg[static_cast<size_t>(r)] = X[static_cast<size_t>(r) * p];
    RangerFitInput in;
    in.x = X.data();
    in.y = y_reg.data();
    in.n_rows = n;
    in.n_features = p;
    in.num_classes = 1;
    RangerParams pr;
    pr.num_trees = 16;
    pr.max_depth = 5;
    pr.replace = 0;
    pr.sample_fraction = 1.0;
    pr.sklearn_rules = 1;
    pr.seed = 888u;
    auto gpu_m = FitRangerForestCUDA(in, pr);
    EXPECT_TRUE(std::isnan(gpu_m->oob_error));
    for (double v : gpu_m->oob_predictions) EXPECT_TRUE(std::isnan(v));

    // Concurrent Predict + InvalidatePredictCache stress test (verifies no UAF race).
    std::vector<double> ref(static_cast<size_t>(n));
    gpu_m->Predict(X.data(), n, kRangerSENone, 1, ref.data(), nullptr);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t]() {
        std::vector<double> out(static_cast<size_t>(n));
        for (int it = 0; it < 20; ++it) {
          if (t == 0 && (it % 3 == 0)) gpu_m->InvalidatePredictCache();
          gpu_m->Predict(X.data(), n, kRangerSENone, 1, out.data(), nullptr);
          EXPECT_EQ(out, ref);
        }
      });
    }
    for (auto& th : threads) th.join();
  }
}

}  // namespace

#endif  // USE_CUDA
