/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/catset_forest.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

void MakeMixedData(int64_t nrow,
                   int32_t vocab_small,
                   int32_t vocab_large,
                   uint64_t seed,
                   std::vector<float>* Xnum,
                   std::vector<int64_t>* offs0,
                   std::vector<int32_t>* toks0,
                   std::vector<int64_t>* offs1,
                   std::vector<int32_t>* toks1,
                   std::vector<double>* y_reg,
                   std::vector<double>* y_bin,
                   std::vector<double>* y_multi) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_int_distribution<int32_t> len0(0, 4);
  std::uniform_int_distribution<int32_t> len1(0, 5);
  std::uniform_int_distribution<int32_t> t0_dist(0, vocab_small - 1);
  std::uniform_int_distribution<int32_t> t1_dist(0, vocab_large - 1);

  Xnum->resize(static_cast<size_t>(nrow) * 3);
  offs0->assign(static_cast<size_t>(nrow + 1), 0);
  offs1->assign(static_cast<size_t>(nrow + 1), 0);
  toks0->clear();
  toks1->clear();
  y_reg->resize(static_cast<size_t>(nrow));
  y_bin->resize(static_cast<size_t>(nrow));
  y_multi->resize(static_cast<size_t>(nrow));

  for (int64_t i = 0; i < nrow; ++i) {
    const float x0 = norm(rng);
    const float x1 = norm(rng);
    const float x2 = norm(rng);
    (*Xnum)[static_cast<size_t>(i) * 3 + 0] = (i % 23 == 0) ? std::numeric_limits<float>::quiet_NaN() : x0;
    (*Xnum)[static_cast<size_t>(i) * 3 + 1] = x1;
    (*Xnum)[static_cast<size_t>(i) * 3 + 2] = x2;

    bool hit_pos = false;
    bool hit_neg = false;
    const int32_t k0 = len0(rng);
    for (int32_t j = 0; j < k0; ++j) {
      const int32_t t = t0_dist(rng);
      toks0->push_back(t);
      if (t == 2 || t == 5) hit_pos = true;
    }
    (*offs0)[static_cast<size_t>(i + 1)] = static_cast<int64_t>(toks0->size());

    const int32_t k1 = len1(rng);
    for (int32_t j = 0; j < k1; ++j) {
      const int32_t t = t1_dist(rng);
      toks1->push_back(t);
      if (t == 11 || t == 299) hit_neg = true;
    }
    (*offs1)[static_cast<size_t>(i + 1)] = static_cast<int64_t>(toks1->size());

    const double s = (hit_pos ? 1.9 : 0.0) - (hit_neg ? 1.7 : 0.0) + 0.8 * x1 - 0.5 * x2;
    (*y_reg)[static_cast<size_t>(i)] = s;
    (*y_bin)[static_cast<size_t>(i)] = (s > 0.2) ? 1.0 : 0.0;
    (*y_multi)[static_cast<size_t>(i)] = (s < -0.6) ? 0.0 : ((s < 0.9) ? 1.0 : 2.0);
  }
}

}  // namespace

TEST(CUDACatSetForest, ExactCpuCudaParityAndDeterminismAcrossModes) {
  const int64_t nrow = 640;
  // Exercises both shared-memory rank hist (vocab=48 <= 256) and global rank hist (vocab=320 > 256).
  const int32_t vocab_small = 48;
  const int32_t vocab_large = 320;
  std::vector<float> Xnum;
  std::vector<int64_t> offs0, offs1;
  std::vector<int32_t> toks0, toks1;
  std::vector<double> y_reg, y_bin, y_multi;
  MakeMixedData(nrow, vocab_small, vocab_large, 777ULL,
                &Xnum, &offs0, &toks0, &offs1, &toks1, &y_reg, &y_bin, &y_multi);
  Falcata::CatSetColumnView cols[2] = {
      {offs0.data(), toks0.data(), vocab_small},
      {offs1.data(), toks1.data(), vocab_large},
  };

  for (int32_t obj : {0, 1, 2}) {
    for (int32_t btype : {0, 1}) {
      const double* y_ptr = (obj == 0) ? y_reg.data() : ((obj == 1) ? y_bin.data() : y_multi.data());
      const int32_t n_cls = (obj == 2) ? 3 : 1;

      Falcata::CatSetConfig cfg;
      cfg.objective = obj;
      cfg.boosting_type = btype;
      cfg.num_class = n_cls;
      cfg.num_trees = 10;
      cfg.max_depth = 5;
      cfg.max_leaves = 16;
      cfg.min_samples_leaf = 6;
      cfg.subsample_fraction = (btype == 1) ? 0.85 : 0.9;
      cfg.colsample_fraction = 1.0;  // ensure both small and large vocab columns are always evaluated
      cfg.min_token_count = 2;
      cfg.seed = static_cast<uint64_t>(42 + obj * 10 + btype);

      cfg.use_cuda = 0;
      std::unique_ptr<Falcata::CatSetForestModel> m_cpu;
      Falcata::FitCatSetForest(Xnum.data(), nrow, 3, cols, 2, y_ptr, nullptr, cfg, &m_cpu);

      cfg.use_cuda = 1;
      std::unique_ptr<Falcata::CatSetForestModel> m_gpu1, m_gpu2;
      Falcata::FitCatSetForest(Xnum.data(), nrow, 3, cols, 2, y_ptr, nullptr, cfg, &m_gpu1);
      Falcata::FitCatSetForest(Xnum.data(), nrow, 3, cols, 2, y_ptr, nullptr, cfg, &m_gpu2);

      // Verify exact bit-identical serialized model between GPU runs (and identical structure vs CPU).
      std::vector<char> bytes_cpu, bytes_gpu1, bytes_gpu2;
      Falcata::SerializeCatSetForest(*m_cpu, &bytes_cpu);
      Falcata::SerializeCatSetForest(*m_gpu1, &bytes_gpu1);
      Falcata::SerializeCatSetForest(*m_gpu2, &bytes_gpu2);
      EXPECT_EQ(bytes_gpu1, bytes_gpu2) << "obj=" << obj << " btype=" << btype;
      EXPECT_EQ(bytes_cpu, bytes_gpu1) << "obj=" << obj << " btype=" << btype;

      const size_t out_len = static_cast<size_t>(nrow) * static_cast<size_t>(n_cls);
      std::vector<double> p_cpu(out_len), p_gpu1(out_len), p_gpu2(out_len), p_gpu_on_cpu(out_len);
      Falcata::PredictCatSetForest(*m_cpu, Xnum.data(), nrow, 3, cols, 2, 0, 0, 0, p_cpu.data());
      Falcata::PredictCatSetForest(*m_gpu1, Xnum.data(), nrow, 3, cols, 2, 0, 1, 0, p_gpu1.data());
      Falcata::PredictCatSetForest(*m_gpu2, Xnum.data(), nrow, 3, cols, 2, 0, 1, 0, p_gpu2.data());
      Falcata::PredictCatSetForest(*m_gpu1, Xnum.data(), nrow, 3, cols, 2, 0, 0, 0, p_gpu_on_cpu.data());

      double max_diff_cpu_gpu = 0.0;
      double max_diff_pred = 0.0;
      for (size_t i = 0; i < out_len; ++i) {
        // Bit-identical GPU run-to-run determinism!
        EXPECT_DOUBLE_EQ(p_gpu1[i], p_gpu2[i]) << "obj=" << obj << " btype=" << btype << " i=" << i;
        max_diff_cpu_gpu = std::max(max_diff_cpu_gpu, std::fabs(p_cpu[i] - p_gpu1[i]));
        max_diff_pred = std::max(max_diff_pred, std::fabs(p_gpu1[i] - p_gpu_on_cpu[i]));
      }
      EXPECT_LT(max_diff_cpu_gpu, 1e-10) << "obj=" << obj << " btype=" << btype;
      EXPECT_LT(max_diff_pred, 1e-12) << "obj=" << obj << " btype=" << btype;
    }
  }
}

#endif  // USE_CUDA
