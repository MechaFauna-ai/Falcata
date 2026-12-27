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

TEST(CUDACatSetForest, ExactCpuCudaParityLargeVocabItemSamplingAndRegularization) {
  const int64_t nrow = 512;
  const int32_t vocab_small = 64;
  const int32_t vocab_xl = 1536;  // > 1024 -> exercises CUB DeviceSelect + DeviceRadixSort ranking path
  std::vector<float> Xnum;
  std::vector<int64_t> offs0, offs1;
  std::vector<int32_t> toks0, toks1;
  std::vector<double> y_reg, y_bin, y_multi;
  MakeMixedData(nrow, vocab_small, vocab_xl, 20261141ULL,
                &Xnum, &offs0, &toks0, &offs1, &toks1, &y_reg, &y_bin, &y_multi);
  // Make column 0 a single finite value + NaNs AND inject strong signal on both missingness of col 0
  // and frequent tokens of the large-vocab col 1 so both code paths are guaranteed to win splits.
  offs1.assign(static_cast<size_t>(nrow + 1), 0);
  toks1.clear();
  for (int64_t i = 0; i < nrow; ++i) {
    const bool is_nan = (i % 4 == 0);
    Xnum[static_cast<size_t>(i) * 3 + 0] = is_nan ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
    const bool has_hot = (i % 3 == 0);
    if (has_hot) {
      toks1.push_back(1400);
      toks1.push_back(1500);
    }
    toks1.push_back(static_cast<int32_t>((i * 17) % vocab_xl));
    offs1[static_cast<size_t>(i + 1)] = static_cast<int64_t>(toks1.size());
    y_reg[static_cast<size_t>(i)] += (is_nan ? 4.0 : 0.0) + (has_hot ? -3.5 : 0.0);
  }
  Falcata::CatSetColumnView cols[2] = {
      {offs0.data(), toks0.data(), vocab_small},
      {offs1.data(), toks1.data(), vocab_xl},
  };

  for (const double item_ratio : {1.0, 0.75}) {
    Falcata::CatSetConfig cfg;
    cfg.objective = 0;
    cfg.boosting_type = 0;
    cfg.num_trees = 6;
    cfg.max_depth = 4;
    cfg.max_leaves = 12;
    cfg.min_samples_leaf = 4;
    cfg.lambda_l1 = 0.25;
    cfg.lambda_l2 = 1.5;
    cfg.min_token_count = 1;
    cfg.min_item_frequency = 0.005;
    cfg.item_sampling_ratio = item_ratio;
    cfg.max_selected_items = 5;
    cfg.colsample_fraction = 1.0;
    cfg.subsample_fraction = 0.9;
    cfg.seed = (item_ratio < 1.0) ? 909ULL : 808ULL;

    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::CatSetForestModel> m_cpu;
    Falcata::FitCatSetForest(Xnum.data(), nrow, 3, cols, 2, y_reg.data(), nullptr, cfg, &m_cpu);

    cfg.use_cuda = 1;
    std::unique_ptr<Falcata::CatSetForestModel> m_gpu;
    Falcata::FitCatSetForest(Xnum.data(), nrow, 3, cols, 2, y_reg.data(), nullptr, cfg, &m_gpu);

    int num0_splits = 0;
    int set1_splits = 0;
    for (const auto& tr : m_cpu->trees) {
      for (const auto& node : tr.nodes) {
        if (node.split_type == 1u && node.feature_idx == 0) ++num0_splits;
        if (node.split_type == 2u && node.feature_idx == 1) ++set1_splits;
      }
    }
    EXPECT_GT(num0_splits, 0) << "missing-only numerical split must win at item_ratio=" << item_ratio;
    EXPECT_GT(set1_splits, 0) << "large-vocab CUB split must win at item_ratio=" << item_ratio;

    std::vector<char> bytes_cpu, bytes_gpu;
    Falcata::SerializeCatSetForest(*m_cpu, &bytes_cpu);
    Falcata::SerializeCatSetForest(*m_gpu, &bytes_gpu);
    EXPECT_EQ(bytes_cpu, bytes_gpu) << "item_ratio=" << item_ratio;
  }
}

TEST(CUDACatSetForest, ExactCpuCudaParityBoundaryVocabsAndZeroOneCandidates) {
  // Cover V boundaries (1, 256, 257, 1024, 1025, 70000) and forced K=0 / K=1 on both small & CUB paths.
  const int64_t nrow = 128;
  const std::vector<int32_t> vocabs = {1, 256, 257, 1024, 1025, 70000};
  for (const int32_t V : vocabs) {
    for (const int mode : {0, 1, 2}) {  // 0=normal, 1=forced K=0, 2=forced K=1
      std::vector<int64_t> offs(static_cast<size_t>(nrow + 1), 0);
      std::vector<int32_t> toks;
      std::vector<double> y(static_cast<size_t>(nrow), 0.0);
      for (int64_t i = 0; i < nrow; ++i) {
        if (mode == 2) {
          // Only token V-1 meets min_token_count=20 -> forces K=1.
          if (i % 2 == 0) toks.push_back(V - 1);
          if (V > 1) toks.push_back(static_cast<int32_t>(i % (V - 1)));
          y[static_cast<size_t>(i)] = (i % 2 == 0) ? 2.0 : -1.0;
        } else {
          if (i % 3 == 0) toks.push_back(0);
          if (V > 1 && i % 4 == 0) toks.push_back(V - 1);
          toks.push_back(static_cast<int32_t>((i * 13) % V));
          y[static_cast<size_t>(i)] = (i % 3 == 0 ? 1.5 : 0.0) - (i % 4 == 0 ? 1.2 : 0.0);
        }
        offs[static_cast<size_t>(i + 1)] = static_cast<int64_t>(toks.size());
      }
      Falcata::CatSetColumnView col{offs.data(), toks.data(), V};
      Falcata::CatSetConfig cfg;
      cfg.objective = 0;
      cfg.boosting_type = 0;
      cfg.num_trees = 3;
      cfg.max_depth = 3;
      cfg.max_leaves = 8;
      cfg.min_samples_leaf = 4;
      cfg.min_token_count = (mode == 1) ? 1000 : ((mode == 2) ? 20 : 2);
      cfg.item_sampling_ratio = (mode == 0 && V >= 1024) ? 0.8 : 1.0;
      cfg.seed = static_cast<uint64_t>(300 + V + mode);

      cfg.use_cuda = 0;
      std::unique_ptr<Falcata::CatSetForestModel> m_cpu;
      Falcata::FitCatSetForest(nullptr, nrow, 0, &col, 1, y.data(), nullptr, cfg, &m_cpu);

      cfg.use_cuda = 1;
      std::unique_ptr<Falcata::CatSetForestModel> m_gpu;
      Falcata::FitCatSetForest(nullptr, nrow, 0, &col, 1, y.data(), nullptr, cfg, &m_gpu);

      std::vector<char> b_cpu, b_gpu;
      Falcata::SerializeCatSetForest(*m_cpu, &b_cpu);
      Falcata::SerializeCatSetForest(*m_gpu, &b_gpu);
      EXPECT_EQ(b_cpu, b_gpu) << "V=" << V << " mode=" << mode;
    }
  }
}

#endif  // USE_CUDA
