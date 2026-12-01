/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/tree.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../../src/boosting/flat_forest.hpp"

namespace {

uint64_t DoubleBits(double x) {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(double));
  return b;
}

std::vector<double> EdgeFeatureValues() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  return {
      qnan,
      -inf,
      inf,
      -1e100,
      1e100,
      -1e300,
      1e300,
      -2147483649.0,
      -2147483648.0,
      -2.0,
      -1.0,
      -0.999999999999,
      -0.5,
      -1e-36,
      -0.0,
      0.0,
      1e-36,
      0.5,
      0.999999999999,
      1.0,
      2.0,
      31.0,
      31.9999,
      32.0,
      33.0,
      52.0,
      62.0,
      63.0,
      63.9999,
      64.0,
      65.0,
      127.0,
      128.0,
      255.0,
      256.0,
      299.0,
      300.0,
      2147483647.0,
      2147483647.5,
      2147483648.0,
      static_cast<double>(std::numeric_limits<float>::max()),
      3.4028235677973366e+38,  // exact double threshold that rounds to float +inf
  };
}

}  // namespace

TEST(FlatForestPredict, CategoricalInlineMultiWordAndGeneralExactParity) {
  // Tree 0: inline categorical (word_count <= 2) + numerical, includes sNaN-shaped mask (bits 52..62 + 0)
  //         and trailing-zero words that should trim into kFlatCatInline.
  auto t_inline = std::make_unique<Falcata::Tree>(8, false, false);
  const uint32_t snan_mask_words[4] = {0x00000001u, 0x7ff00000u, 0x00000000u, 0x00000000u};
  t_inline->SplitCategorical(0, 0, 0, snan_mask_words, 4, snan_mask_words, 4,
                             1.25, -2.5, 10, 10, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN);
  // Empty categorical bitset (0 words) on leaf 0
  t_inline->SplitCategorical(0, 1, 1, nullptr, 0, nullptr, 0,
                             3.5, 4.5, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::None);
  // Numerical split on leaf 1 (|thr| > kZeroThreshold, MissingType::NaN)
  t_inline->Split(1, 2, 2, 0, 1.5, -5.25, 6.75, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, true);

  // Tree 1: multi-word categorical (>64 and >256 categories) + inline cat + numerical -> kFlatCatMulti
  auto t_multi = std::make_unique<Falcata::Tree>(8, false, false);
  uint32_t wide_bits[10] = {};
  wide_bits[0] = (1u << 0) | (1u << 31);
  wide_bits[2] = (1u << 0) | (1u << 1);   // categories 64, 65
  wide_bits[8] = (1u << 0);               // category 256
  wide_bits[9] = (1u << 11);              // category 299
  t_multi->SplitCategorical(0, 0, 0, wide_bits, 10, wide_bits, 10,
                            10.0, 20.0, 10, 10, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN);
  const uint32_t small_bits[1] = {(1u << 0) | (1u << 2)};
  t_multi->SplitCategorical(0, 1, 1, small_bits, 1, small_bits, 1,
                            11.5, 12.5, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN);
  t_multi->Split(1, 2, 2, 0, -0.5, 21.5, 22.5, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, false);

  std::vector<std::unique_ptr<Falcata::Tree>> clean_models;
  clean_models.push_back(std::move(t_inline));
  clean_models.push_back(std::move(t_multi));

  Falcata::FlatForest ff_clean;
  Falcata::TreeFlatPacker::Build(clean_models, 1, &ff_clean);
  ASSERT_EQ(ff_clean.trees.size(), 2u);
  EXPECT_EQ(ff_clean.trees[0].kind, Falcata::kFlatCatInline);
  EXPECT_EQ(ff_clean.trees[1].kind, Falcata::kFlatCatMulti);
  EXPECT_FALSE(ff_clean.needs_zero_threshold_sanitize);

  // Tree 2: categorical + MissingType::Zero numerical override -> kFlatCatGeneral
  auto t_gen = std::make_unique<Falcata::Tree>(8, false, false);
  const uint32_t gen_bits[3] = {1u, 0u, 1u};  // categories 0 and 64
  t_gen->SplitCategorical(0, 0, 0, gen_bits, 3, gen_bits, 3,
                          1.0, 2.0, 10, 10, 1.0, 1.0, 1.0f, Falcata::MissingType::Zero);
  t_gen->Split(0, 2, 2, 0, -1.0, 3.0, 4.0, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::Zero, true);
  t_gen->Split(1, 2, 2, 0, 1.0, 5.0, 6.0, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::Zero, false);

  std::vector<std::unique_ptr<Falcata::Tree>> all_models;
  all_models.push_back(std::move(clean_models[0]));
  all_models.push_back(std::move(clean_models[1]));
  all_models.push_back(std::move(t_gen));
  // Add a kFlatSimple tree so we have 4 trees to test 4-tree lockstep traversals too.
  auto t_simple = std::make_unique<Falcata::Tree>(4, false, false);
  t_simple->Split(0, 2, 2, 0, 0.25, -1.0, 1.0, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, true);
  all_models.push_back(std::move(t_simple));

  Falcata::FlatForest ff;
  Falcata::TreeFlatPacker::Build(all_models, 1, &ff);
  ASSERT_EQ(ff.trees.size(), 4u);
  EXPECT_EQ(ff.trees[0].kind, Falcata::kFlatCatInline);
  EXPECT_EQ(ff.trees[1].kind, Falcata::kFlatCatMulti);
  EXPECT_EQ(ff.trees[2].kind, Falcata::kFlatCatGeneral);
  EXPECT_EQ(ff.trees[3].kind, Falcata::kFlatSimple);
  // Every numerical threshold has |thr| > kZeroThreshold and mode 2/3 handles |v| <= kZeroThreshold directly.
  EXPECT_FALSE(ff.needs_zero_threshold_sanitize);

  // Adding a numerical split with |thr| <= kZeroThreshold must flip needs_zero_threshold_sanitize to true.
  auto t_tiny_thr = std::make_unique<Falcata::Tree>(4, false, false);
  t_tiny_thr->Split(0, 2, 2, 0, 0.0, -1.0, 1.0, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, true);
  std::vector<std::unique_ptr<Falcata::Tree>> tiny_models;
  tiny_models.push_back(std::move(t_tiny_thr));
  Falcata::FlatForest ff_tiny;
  Falcata::TreeFlatPacker::Build(tiny_models, 1, &ff_tiny);
  EXPECT_TRUE(ff_tiny.needs_zero_threshold_sanitize);

  const auto vals = EdgeFeatureValues();
  std::vector<std::array<double, 3>> rows;
  for (size_t i = 0; i < vals.size(); ++i) {
    rows.push_back({vals[i], vals[(i * 7 + 3) % vals.size()], vals[(i * 13 + 5) % vals.size()]});
  }

  for (size_t t = 0; t < all_models.size(); ++t) {
    for (const auto& row : rows) {
      const double ref = all_models[t]->Predict(row.data());
      const double got = Falcata::FlatForestEval::EvalScalarTree(ff, all_models, static_cast<int>(t), row.data());
      EXPECT_EQ(DoubleBits(got), DoubleBits(ref)) << "tree=" << t << " f0=" << row[0] << " f2=" << row[2];
      const int ref_leaf = all_models[t]->PredictLeafIndex(row.data());
      const int got_leaf = Falcata::FlatForestEval::EvalLeafIndex(ff, all_models, static_cast<int>(t), row.data());
      EXPECT_EQ(got_leaf, ref_leaf) << "tree=" << t;
    }
  }

  // Verify 4-row lockstep traversal for every kind.
  for (size_t r = 0; r + 4 <= rows.size(); r += 4) {
    int l0, l1, l2, l3;
    Falcata::FlatForestEval::TraverseCatInline4Rows(
        ff.nodes.data() + ff.trees[0].node_offset,
        rows[r].data(), rows[r + 1].data(), rows[r + 2].data(), rows[r + 3].data(),
        &l0, &l1, &l2, &l3);
    EXPECT_EQ(l0, all_models[0]->PredictLeafIndex(rows[r].data()));
    EXPECT_EQ(l1, all_models[0]->PredictLeafIndex(rows[r + 1].data()));
    EXPECT_EQ(l2, all_models[0]->PredictLeafIndex(rows[r + 2].data()));
    EXPECT_EQ(l3, all_models[0]->PredictLeafIndex(rows[r + 3].data()));

    Falcata::FlatForestEval::TraverseCatMulti4Rows(
        ff.nodes.data() + ff.trees[1].node_offset, ff.cat_words.data(),
        rows[r].data(), rows[r + 1].data(), rows[r + 2].data(), rows[r + 3].data(),
        &l0, &l1, &l2, &l3);
    EXPECT_EQ(l0, all_models[1]->PredictLeafIndex(rows[r].data()));
    EXPECT_EQ(l1, all_models[1]->PredictLeafIndex(rows[r + 1].data()));
    EXPECT_EQ(l2, all_models[1]->PredictLeafIndex(rows[r + 2].data()));
    EXPECT_EQ(l3, all_models[1]->PredictLeafIndex(rows[r + 3].data()));

    Falcata::FlatForestEval::TraverseCatGeneral4Rows(
        ff.nodes.data() + ff.trees[2].node_offset, ff.cat_words.data(),
        rows[r].data(), rows[r + 1].data(), rows[r + 2].data(), rows[r + 3].data(),
        &l0, &l1, &l2, &l3);
    EXPECT_EQ(l0, all_models[2]->PredictLeafIndex(rows[r].data()));
    EXPECT_EQ(l1, all_models[2]->PredictLeafIndex(rows[r + 1].data()));
    EXPECT_EQ(l2, all_models[2]->PredictLeafIndex(rows[r + 2].data()));
    EXPECT_EQ(l3, all_models[2]->PredictLeafIndex(rows[r + 3].data()));
  }

  // Verify 4-tree lockstep traversal across mixed kinds.
  for (const auto& row : rows) {
    int l0, l1, l2, l3;
    Falcata::FlatForestEval::TraverseCatGeneral4Trees(
        ff.nodes.data() + ff.trees[0].node_offset,
        ff.nodes.data() + ff.trees[1].node_offset,
        ff.nodes.data() + ff.trees[2].node_offset,
        ff.nodes.data() + ff.trees[3].node_offset,
        ff.cat_words.data(), row.data(), &l0, &l1, &l2, &l3);
    EXPECT_EQ(l0, all_models[0]->PredictLeafIndex(row.data()));
    EXPECT_EQ(l1, all_models[1]->PredictLeafIndex(row.data()));
    EXPECT_EQ(l2, all_models[2]->PredictLeafIndex(row.data()));
    EXPECT_EQ(l3, all_models[3]->PredictLeafIndex(row.data()));
  }
}

TEST(FlatForestPredict, LinearTreesSimpleGeneralConstAndExtraCoeffsParity) {
  // Tree 0: 1-leaf linear tree with no terms -> kFlatConst (returns leaf_const_[0], no sanitize needed alone)
  auto t_const = std::make_unique<Falcata::Tree>(4, false, true);
  t_const->SetLeafConst(0, 7.25);
  t_const->SetLeafOutput(0, -99.0);  // differs intentionally from leaf_const_[0]

  std::vector<std::unique_ptr<Falcata::Tree>> const_only;
  const_only.push_back(std::move(t_const));
  Falcata::FlatForest ff_const;
  Falcata::TreeFlatPacker::Build(const_only, 1, &ff_const);
  EXPECT_EQ(ff_const.trees[0].kind, Falcata::kFlatConst);
  EXPECT_FALSE(ff_const.needs_zero_threshold_sanitize);

  // Tree 1: numerical linear tree with extra unused coeffs + empty-feature leaf -> kFlatLinearSimple
  auto t_lin_simple = std::make_unique<Falcata::Tree>(4, false, true);
  t_lin_simple->Split(0, 0, 0, 0, 0.5, -1.5, 2.5, 10, 10, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, true);
  t_lin_simple->Split(1, 1, 1, 0, -0.25, 3.5, 4.5, 5, 5, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN, false);
  t_lin_simple->SetLeafConst(0, 0.75);
  t_lin_simple->SetLeafFeatures(0, {});
  t_lin_simple->SetLeafCoeffs(0, {999.0});  // unused extra coeff
  t_lin_simple->SetLeafConst(1, -0.5);
  t_lin_simple->SetLeafFeatures(1, {0, 2});
  t_lin_simple->SetLeafCoeffs(1, {1.25, -0.75, 42.0});  // extra coeff at index 2 must be ignored
  t_lin_simple->SetLeafConst(2, 1.125);
  t_lin_simple->SetLeafFeatures(2, {2, 0, 1});  // non-trivial stored order must be preserved
  t_lin_simple->SetLeafCoeffs(2, {0.3, -0.7, 0.11});

  // Tree 2: categorical + numerical linear tree -> kFlatLinearGeneral
  auto t_lin_cat = std::make_unique<Falcata::Tree>(4, false, true);
  const uint32_t bits[3] = {0x5u, 0x0u, 0x2u};  // categories 0, 2, 65
  t_lin_cat->SplitCategorical(0, 0, 0, bits, 3, bits, 3,
                              -10.0, 10.0, 10, 10, 1.0, 1.0, 1.0f, Falcata::MissingType::NaN);
  t_lin_cat->SetLeafConst(0, 2.0);
  t_lin_cat->SetLeafFeatures(0, {1, 2});
  t_lin_cat->SetLeafCoeffs(0, {0.5, -1.5});
  t_lin_cat->SetLeafConst(1, -2.0);
  t_lin_cat->SetLeafFeatures(1, {2});
  t_lin_cat->SetLeafCoeffs(1, {2.25});

  // Tree 3: 1-leaf linear tree WITH active terms -> kFlatFallback (exact parity)
  auto t_lin_1leaf = std::make_unique<Falcata::Tree>(4, false, true);
  t_lin_1leaf->SetLeafOutput(0, -7.0);
  t_lin_1leaf->SetLeafConst(0, 0.25);
  t_lin_1leaf->SetLeafFeatures(0, {1});
  t_lin_1leaf->SetLeafCoeffs(0, {3.0});

  std::vector<std::unique_ptr<Falcata::Tree>> models;
  models.push_back(std::move(const_only[0]));
  models.push_back(std::move(t_lin_simple));
  models.push_back(std::move(t_lin_cat));
  models.push_back(std::move(t_lin_1leaf));

  Falcata::FlatForest ff;
  Falcata::TreeFlatPacker::Build(models, 1, &ff);
  ASSERT_EQ(ff.trees.size(), 4u);
  EXPECT_EQ(ff.trees[0].kind, Falcata::kFlatConst);
  EXPECT_EQ(ff.trees[1].kind, Falcata::kFlatLinearSimple);
  EXPECT_EQ(ff.trees[2].kind, Falcata::kFlatLinearGeneral);
  EXPECT_EQ(ff.trees[3].kind, Falcata::kFlatFallback);
  EXPECT_TRUE(ff.needs_zero_threshold_sanitize);

  const auto vals = EdgeFeatureValues();
  for (size_t i = 0; i < vals.size(); ++i) {
    const double row[3] = {vals[i], vals[(i * 5 + 1) % vals.size()], vals[(i * 11 + 2) % vals.size()]};
    for (size_t t = 0; t < models.size(); ++t) {
      const double ref = models[t]->Predict(row);
      const double got = Falcata::FlatForestEval::EvalScalarTree(ff, models, static_cast<int>(t), row);
      EXPECT_EQ(DoubleBits(got), DoubleBits(ref))
          << "tree=" << t << " row=(" << row[0] << ", " << row[1] << ", " << row[2] << ")";
      EXPECT_EQ(Falcata::FlatForestEval::EvalLeafIndex(ff, models, static_cast<int>(t), row),
                models[t]->PredictLeafIndex(row));
    }
  }
}
