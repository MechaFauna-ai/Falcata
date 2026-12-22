/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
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

void BuildSyntheticTagData(int64_t nrow,
                           int32_t vocab_size,
                           uint64_t seed,
                           std::vector<float>* num_data,
                           std::vector<int64_t>* offsets,
                           std::vector<int32_t>* tokens,
                           std::vector<double>* y_reg,
                           std::vector<double>* y_bin,
                           std::vector<double>* y_multi) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_int_distribution<int32_t> len_dist(0, 5);
  std::uniform_int_distribution<int32_t> tok_dist(0, vocab_size - 1);

  num_data->resize(static_cast<size_t>(nrow) * 2);
  offsets->assign(static_cast<size_t>(nrow + 1), 0);
  tokens->clear();
  y_reg->resize(static_cast<size_t>(nrow));
  y_bin->resize(static_cast<size_t>(nrow));
  y_multi->resize(static_cast<size_t>(nrow));

  for (int64_t i = 0; i < nrow; ++i) {
    const float x0 = norm(rng);
    const float x1 = norm(rng);
    (*num_data)[static_cast<size_t>(i) * 2 + 0] = (i % 19 == 0) ? std::numeric_limits<float>::quiet_NaN() : x0;
    (*num_data)[static_cast<size_t>(i) * 2 + 1] = x1;

    const int32_t k = len_dist(rng);
    bool has_pos = false;
    bool has_neg = false;
    for (int32_t j = 0; j < k; ++j) {
      const int32_t t = tok_dist(rng);
      tokens->push_back(t);
      if (t == 1 || t == 3 || t == 5) has_pos = true;
      if (t == 2 || t == 4) has_neg = true;
    }
    // Intentionally insert a duplicate token on some rows to exercise ingestion deduplication.
    if (k > 0 && i % 5 == 0) {
      tokens->push_back(tokens->back());
    }
    (*offsets)[static_cast<size_t>(i + 1)] = static_cast<int64_t>(tokens->size());

    const double signal = (has_pos ? 2.0 : 0.0) - (has_neg ? 1.8 : 0.0) +
                          0.7 * (std::isnan((*num_data)[static_cast<size_t>(i) * 2]) ? 0.0 : x0);
    (*y_reg)[static_cast<size_t>(i)] = signal;
    (*y_bin)[static_cast<size_t>(i)] = (signal > 0.3) ? 1.0 : 0.0;
    (*y_multi)[static_cast<size_t>(i)] = (signal < -0.5) ? 0.0 : ((signal < 1.0) ? 1.0 : 2.0);
  }
}

}  // namespace

TEST(CatSetForestCPU, RegressionBinaryMulticlassGBDTAndRF) {
  const int64_t nrow = 600;
  const int32_t vocab = 32;
  std::vector<float> Xnum;
  std::vector<int64_t> offs;
  std::vector<int32_t> toks;
  std::vector<double> y_reg, y_bin, y_multi;
  BuildSyntheticTagData(nrow, vocab, 101ULL, &Xnum, &offs, &toks, &y_reg, &y_bin, &y_multi);
  Falcata::CatSetColumnView col{offs.data(), toks.data(), vocab};

  // 1. Regression GBDT
  {
    Falcata::CatSetConfig cfg;
    cfg.objective = 0;
    cfg.boosting_type = 0;
    cfg.num_trees = 35;
    cfg.max_depth = 5;
    cfg.max_leaves = 16;
    cfg.learning_rate = 0.15;
    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::CatSetForestModel> model;
    Falcata::FitCatSetForest(Xnum.data(), nrow, 2, &col, 1, y_reg.data(), nullptr, cfg, &model);
    std::vector<double> preds(static_cast<size_t>(nrow));
    Falcata::PredictCatSetForest(*model, Xnum.data(), nrow, 2, &col, 1, 0, 0, 0, preds.data());
    double mse = 0.0;
    for (int64_t i = 0; i < nrow; ++i) {
      const double e = preds[static_cast<size_t>(i)] - y_reg[static_cast<size_t>(i)];
      mse += e * e;
    }
    mse /= static_cast<double>(nrow);
    EXPECT_LT(mse, 0.25);

    // Binary serialization round-trip must be bit-identical.
    std::vector<char> bytes;
    Falcata::SerializeCatSetForest(*model, &bytes);
    std::unique_ptr<Falcata::CatSetForestModel> loaded;
    Falcata::DeserializeCatSetForest(bytes.data(), static_cast<int64_t>(bytes.size()), &loaded);
    std::vector<double> preds2(static_cast<size_t>(nrow));
    Falcata::PredictCatSetForest(*loaded, Xnum.data(), nrow, 2, &col, 1, 0, 0, 0, preds2.data());
    for (int64_t i = 0; i < nrow; ++i) {
      EXPECT_DOUBLE_EQ(preds[static_cast<size_t>(i)], preds2[static_cast<size_t>(i)]);
    }
  }

  // 2. Binary RF
  {
    Falcata::CatSetConfig cfg;
    cfg.objective = 1;
    cfg.boosting_type = 1;
    cfg.num_trees = 30;
    cfg.max_depth = 6;
    cfg.max_leaves = 24;
    cfg.subsample_fraction = 0.8;
    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::CatSetForestModel> model;
    Falcata::FitCatSetForest(Xnum.data(), nrow, 2, &col, 1, y_bin.data(), nullptr, cfg, &model);
    std::vector<double> probs(static_cast<size_t>(nrow));
    Falcata::PredictCatSetForest(*model, Xnum.data(), nrow, 2, &col, 1, 0, 0, 0, probs.data());
    int correct = 0;
    for (int64_t i = 0; i < nrow; ++i) {
      EXPECT_GE(probs[static_cast<size_t>(i)], 0.0);
      EXPECT_LE(probs[static_cast<size_t>(i)], 1.0);
      if ((probs[static_cast<size_t>(i)] >= 0.5 ? 1.0 : 0.0) == y_bin[static_cast<size_t>(i)]) ++correct;
    }
    EXPECT_GT(static_cast<double>(correct) / static_cast<double>(nrow), 0.88);
  }

  // 3. Multiclass GBDT (pure categorical-set, zero numerical features)
  {
    Falcata::CatSetConfig cfg;
    cfg.objective = 2;
    cfg.boosting_type = 0;
    cfg.num_class = 3;
    cfg.num_trees = 25;
    cfg.max_depth = 5;
    cfg.max_leaves = 16;
    cfg.learning_rate = 0.2;
    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::CatSetForestModel> model;
    Falcata::FitCatSetForest(nullptr, nrow, 0, &col, 1, y_multi.data(), nullptr, cfg, &model);
    std::vector<double> probs(static_cast<size_t>(nrow) * 3);
    Falcata::PredictCatSetForest(*model, nullptr, nrow, 0, &col, 1, 0, 0, 0, probs.data());
    for (int64_t i = 0; i < nrow; ++i) {
      const double s = probs[static_cast<size_t>(i) * 3 + 0] +
                       probs[static_cast<size_t>(i) * 3 + 1] +
                       probs[static_cast<size_t>(i) * 3 + 2];
      EXPECT_NEAR(s, 1.0, 1e-9);
    }
  }
}

TEST(CatSetForestCPU, CorruptBinaryRejected) {
  std::unique_ptr<Falcata::CatSetForestModel> out;
  const char bad_magic[12] = {'B', 'A', 'D', '!', 1, 0, 0, 0, 0, 0, 0, 0};
  EXPECT_THROW(Falcata::DeserializeCatSetForest(bad_magic, 12, &out), std::runtime_error);
  const char truncated[6] = {'F', 'L', 'C', 'S', 1, 0};
  EXPECT_THROW(Falcata::DeserializeCatSetForest(truncated, 6, &out), std::runtime_error);

  // Build a valid tiny serialized model and test oversized header / trailing byte corruption.
  std::vector<int64_t> offs = {0, 1, 2, 3, 4};
  std::vector<int32_t> toks = {0, 1, 0, 1};
  std::vector<double> y = {0.0, 1.0, 0.0, 1.0};
  Falcata::CatSetColumnView col{offs.data(), toks.data(), 2};
  Falcata::CatSetConfig cfg;
  cfg.num_trees = 1;
  cfg.min_samples_leaf = 1;
  std::unique_ptr<Falcata::CatSetForestModel> m;
  Falcata::FitCatSetForest(nullptr, 4, 0, &col, 1, y.data(), nullptr, cfg, &m);
  std::vector<char> bytes;
  Falcata::SerializeCatSetForest(*m, &bytes);

  // Trailing byte rejected.
  std::vector<char> with_extra = bytes;
  with_extra.push_back(0);
  EXPECT_THROW(
      Falcata::DeserializeCatSetForest(with_extra.data(), static_cast<int64_t>(with_extra.size()), &out),
      std::runtime_error);

  // Crafted huge num_set_features rejected without OOM.
  std::vector<char> huge_feats = bytes;
  const int32_t evil = 5000000;
  // Offset of num_set_features: 8(header) + 120(config) + 4(num_num_features) = 132.
  ASSERT_GT(huge_feats.size(), 136u);
  std::memcpy(huge_feats.data() + 132, &evil, sizeof(int32_t));
  EXPECT_THROW(
      Falcata::DeserializeCatSetForest(huge_feats.data(), static_cast<int64_t>(huge_feats.size()), &out),
      std::runtime_error);
}
