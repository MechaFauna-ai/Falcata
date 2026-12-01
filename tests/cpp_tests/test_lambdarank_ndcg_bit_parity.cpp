/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Bit-for-bit parity tests for the zero-alloc L1-gathered LambdarankNDCG inner loop,
// top-K partial_sort DCGCalculator::CalDCG, and cache-line padded NDCGMetric::Eval
// against verbatim textbook reference implementations of the original algorithms.

#include <gtest/gtest.h>
#include <Falcata/config.h>
#include <Falcata/meta.h>
#include <Falcata/metric.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/metric/rank_metric.hpp"
#include "../../src/objective/rank_objective.hpp"

namespace {

using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::score_t;

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

uint64_t DoubleBits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

void ExpectScoreBitEq(score_t actual, score_t expected, const char* what, data_size_t idx) {
  if constexpr (sizeof(score_t) == sizeof(float)) {
    EXPECT_EQ(FloatBits(static_cast<float>(actual)), FloatBits(static_cast<float>(expected)))
        << what << " mismatch at idx=" << idx << " actual=" << actual << " expected=" << expected;
  } else {
    EXPECT_EQ(DoubleBits(static_cast<double>(actual)), DoubleBits(static_cast<double>(expected)))
        << what << " mismatch at idx=" << idx << " actual=" << actual << " expected=" << expected;
  }
}

void ExpectDoubleBitEq(double actual, double expected, const char* what, size_t idx) {
  EXPECT_EQ(DoubleBits(actual), DoubleBits(expected))
      << what << " mismatch at idx=" << idx << " actual=" << actual << " expected=" << expected;
}

// Reference implementation matching original LambdarankNDCG::GetGradientsForOneQuery verbatim.
void ReferenceLambdarankOneQuery(const Falcata::LambdarankNDCG& obj,
                                 const std::vector<double>& label_gain,
                                 const double sigmoid,
                                 const bool norm,
                                 const int truncation_level,
                                 const data_size_t cnt,
                                 const label_t* label,
                                 const double* score,
                                 score_t* lambdas,
                                 score_t* hessians) {
  if (cnt <= 0) {
    return;
  }
  double max_dcg = Falcata::DCGCalculator::CalMaxDCGAtK(truncation_level, label, cnt);
  const double inverse_max_dcg = (max_dcg > 0.0) ? (1.0f / max_dcg) : max_dcg;
  for (data_size_t i = 0; i < cnt; ++i) {
    lambdas[i] = 0.0f;
    hessians[i] = 0.0f;
  }
  std::vector<data_size_t> sorted_idx(static_cast<size_t>(cnt));
  for (data_size_t i = 0; i < cnt; ++i) {
    sorted_idx[static_cast<size_t>(i)] = i;
  }
  std::stable_sort(
      sorted_idx.begin(), sorted_idx.end(),
      [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
  const double best_score = score[sorted_idx[0]];
  data_size_t worst_idx = cnt - 1;
  if (worst_idx > 0 && score[sorted_idx[static_cast<size_t>(worst_idx)]] == Falcata::kMinScore) {
    worst_idx -= 1;
  }
  const double worst_score = score[sorted_idx[static_cast<size_t>(worst_idx)]];
  double sum_lambdas = 0.0;
  for (data_size_t i = 0; i < cnt - 1 && i < truncation_level; ++i) {
    if (score[sorted_idx[static_cast<size_t>(i)]] == Falcata::kMinScore) {
      continue;
    }
    for (data_size_t j = i + 1; j < cnt; ++j) {
      if (score[sorted_idx[static_cast<size_t>(j)]] == Falcata::kMinScore) {
        continue;
      }
      if (label[sorted_idx[static_cast<size_t>(i)]] == label[sorted_idx[static_cast<size_t>(j)]]) {
        continue;
      }
      data_size_t high_rank, low_rank;
      if (label[sorted_idx[static_cast<size_t>(i)]] > label[sorted_idx[static_cast<size_t>(j)]]) {
        high_rank = i;
        low_rank = j;
      } else {
        high_rank = j;
        low_rank = i;
      }
      const data_size_t high = sorted_idx[static_cast<size_t>(high_rank)];
      const int high_label = static_cast<int>(label[high]);
      const double high_score = score[high];
      const double high_label_gain = label_gain[static_cast<size_t>(high_label)];
      const double high_discount = Falcata::DCGCalculator::GetDiscount(high_rank);
      const data_size_t low = sorted_idx[static_cast<size_t>(low_rank)];
      const int low_label = static_cast<int>(label[low]);
      const double low_score = score[low];
      const double low_label_gain = label_gain[static_cast<size_t>(low_label)];
      const double low_discount = Falcata::DCGCalculator::GetDiscount(low_rank);

      const double delta_score = high_score - low_score;
      const double dcg_gap = high_label_gain - low_label_gain;
      const double paired_discount = std::fabs(high_discount - low_discount);
      double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
      if (norm && best_score != worst_score) {
        delta_pair_NDCG /= (0.01f + std::fabs(delta_score));
      }
      double p_lambda = obj.GetSigmoid(delta_score);
      double p_hessian = p_lambda * (1.0f - p_lambda);
      p_lambda *= -sigmoid * delta_pair_NDCG;
      p_hessian *= sigmoid * sigmoid * delta_pair_NDCG;
      lambdas[low] -= static_cast<score_t>(p_lambda);
      hessians[low] += static_cast<score_t>(p_hessian);
      lambdas[high] += static_cast<score_t>(p_lambda);
      hessians[high] += static_cast<score_t>(p_hessian);
      sum_lambdas -= 2 * p_lambda;
    }
  }
  if (norm && sum_lambdas > 0) {
    const double norm_factor = std::log2(1 + sum_lambdas) / sum_lambdas;
    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] = static_cast<score_t>(lambdas[i] * norm_factor);
      hessians[i] = static_cast<score_t>(hessians[i] * norm_factor);
    }
  }
}

// Reference implementation matching original DCGCalculator::CalDCG verbatim.
void ReferenceCalDCG(const std::vector<data_size_t>& ks,
                     const std::vector<double>& label_gain,
                     const label_t* label,
                     const double* score,
                     const data_size_t num_data,
                     std::vector<double>* out) {
  std::vector<data_size_t> sorted_idx(static_cast<size_t>(num_data));
  for (data_size_t i = 0; i < num_data; ++i) {
    sorted_idx[static_cast<size_t>(i)] = i;
  }
  std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                   [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
  double cur_result = 0.0f;
  data_size_t cur_left = 0;
  for (size_t i = 0; i < ks.size(); ++i) {
    data_size_t cur_k = ks[i];
    if (cur_k > num_data) {
      cur_k = num_data;
    }
    for (data_size_t j = cur_left; j < cur_k; ++j) {
      const data_size_t idx = sorted_idx[static_cast<size_t>(j)];
      cur_result += label_gain[static_cast<size_t>(static_cast<int>(label[idx]))] *
                    Falcata::DCGCalculator::GetDiscount(j);
    }
    (*out)[i] = cur_result;
    cur_left = cur_k;
  }
}

Falcata::Config MakeRankConfig(bool norm, int trunc, const std::vector<int>& eval_at) {
  Falcata::Config config;
  std::unordered_map<std::string, std::string> params = {
      {"objective", "lambdarank"},
      {"lambdarank_norm", norm ? "true" : "false"},
      {"lambdarank_truncation_level", std::to_string(trunc)},
  };
  config.Set(params);
  config.eval_at = eval_at;
  return config;
}

struct QueryBatch {
  std::vector<data_size_t> groups;
  std::vector<label_t> labels;
  std::vector<double> scores;
  std::vector<label_t> weights;
};

QueryBatch BuildEdgeCaseBatch(bool weighted, bool include_nan_same_label) {
  QueryBatch b;
  std::mt19937 rng(20261201);
  std::uniform_int_distribution<int> label_dist(0, 4);
  std::normal_distribution<double> score_dist(0.0, 2.0);
  std::uniform_real_distribution<double> weight_dist(0.25, 2.5);

  auto add_query = [&](const std::vector<label_t>& lbls, const std::vector<double>& scs) {
    b.groups.push_back(static_cast<data_size_t>(lbls.size()));
    b.labels.insert(b.labels.end(), lbls.begin(), lbls.end());
    b.scores.insert(b.scores.end(), scs.begin(), scs.end());
    if (weighted) {
      const label_t q_w = static_cast<label_t>(weight_dist(rng));
      for (size_t i = 0; i < lbls.size(); ++i) {
        b.weights.push_back(q_w);
      }
    }
  };

  // 1. Single-doc query
  add_query({3.0f}, {1.25});

  // 2. All-equal labels (all zeros and all twos)
  add_query(std::vector<label_t>(25, 0.0f), std::vector<double>(25, 0.5));
  {
    std::vector<double> s(20);
    for (size_t i = 0; i < s.size(); ++i) s[i] = score_dist(rng);
    if (include_nan_same_label) {
      s[7] = std::numeric_limits<double>::quiet_NaN();
    }
    add_query(std::vector<label_t>(20, 2.0f), s);
  }

  // 3. Ties including -0.0 vs +0.0 and exact duplicate scores
  add_query(
      {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 0.0f, 4.0f, 1.0f, 2.0f, 3.0f},
      {-0.0, +0.0, -0.0, +0.0, 1.5, 1.5, -1.5, -1.5, +0.0, -0.0});

  // 4. All-equal scores (first boosting round)
  add_query({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 2.0f, 4.0f},
            std::vector<double>(8, 0.0));

  // 5. Already-sorted descending and strictly ascending scores
  {
    std::vector<label_t> l(40);
    std::vector<double> desc(40), asc(40);
    for (int i = 0; i < 40; ++i) {
      l[static_cast<size_t>(i)] = static_cast<label_t>(i % 5);
      desc[static_cast<size_t>(i)] = 100.0 - static_cast<double>(i);
      asc[static_cast<size_t>(i)] = static_cast<double>(i) - 20.0;
    }
    add_query(l, desc);
    add_query(l, asc);
  }

  // 6. kMinScore (-inf) entries (single, multiple, and all-but-one)
  {
    const double min_s = static_cast<double>(Falcata::kMinScore);
    add_query({0.0f, 2.0f, 4.0f, 1.0f, 3.0f, 2.0f},
              {min_s, 1.0, -0.5, min_s, 2.0, 0.0});
    add_query({0.0f, 3.0f, 1.0f, 4.0f},
              {min_s, min_s, 0.25, min_s});
    add_query({1.0f, 2.0f, 3.0f},
              {min_s, min_s, min_s});
  }

  // 7. Large query (cnt = 500) with frequent ties and extreme scores
  {
    const int cnt = 500;
    std::vector<label_t> l(static_cast<size_t>(cnt));
    std::vector<double> s(static_cast<size_t>(cnt));
    for (int i = 0; i < cnt; ++i) {
      l[static_cast<size_t>(i)] = static_cast<label_t>(label_dist(rng));
      double val = score_dist(rng);
      if (i % 4 == 0) {
        val = std::round(val * 2.0) / 2.0;
      } else if (i % 19 == 0) {
        val = (i % 38 == 0) ? 100.0 : -100.0;  // saturate sigmoid bounds
      } else if (i % 23 == 0) {
        val = (i % 46 == 0) ? -0.0 : +0.0;
      }
      s[static_cast<size_t>(i)] = val;
    }
    add_query(l, s);
  }

  // 8. Medium queries (cnt = 10, 50, 100, 250) to exercise multi-threaded workspace reuse
  for (int cnt : {10, 50, 100, 250, 12, 75, 130, 3}) {
    std::vector<label_t> l(static_cast<size_t>(cnt));
    std::vector<double> s(static_cast<size_t>(cnt));
    for (int i = 0; i < cnt; ++i) {
      l[static_cast<size_t>(i)] = static_cast<label_t>(label_dist(rng));
      s[static_cast<size_t>(i)] = score_dist(rng);
    }
    add_query(l, s);
  }

  return b;
}

}  // namespace

TEST(LambdarankNDCGBitParity, GradientsAndHessiansMatchReferenceBitForBit) {
  for (bool weighted : {false, true}) {
    const QueryBatch batch = BuildEdgeCaseBatch(weighted, /*include_nan_same_label=*/true);
    const data_size_t n = static_cast<data_size_t>(batch.labels.size());

    Falcata::Metadata metadata;
    metadata.Init(n, -1, -1);
    metadata.SetLabel(batch.labels.data(), n);
    metadata.SetQuery(batch.groups.data(), static_cast<data_size_t>(batch.groups.size()));
    if (weighted) {
      metadata.SetWeights(batch.weights.data(), n);
    }

    for (bool norm : {true, false}) {
      for (int trunc : {10, 30, 100}) {
        Falcata::Config config = MakeRankConfig(norm, trunc, {1, 3, 5, 10});
        Falcata::LambdarankNDCG obj(config);
        obj.Init(metadata, n);

        std::vector<double> label_gain = config.label_gain;
        Falcata::DCGCalculator::DefaultLabelGain(&label_gain);

        std::vector<score_t> actual_g(static_cast<size_t>(n), -99.0f);
        std::vector<score_t> actual_h(static_cast<size_t>(n), -99.0f);
        obj.GetGradients(batch.scores.data(), actual_g.data(), actual_h.data());

        std::vector<score_t> expected_g(static_cast<size_t>(n), 0.0f);
        std::vector<score_t> expected_h(static_cast<size_t>(n), 0.0f);
        data_size_t offset = 0;
        for (size_t q = 0; q < batch.groups.size(); ++q) {
          const data_size_t cnt = batch.groups[q];
          ReferenceLambdarankOneQuery(
              obj, label_gain, config.sigmoid, norm, trunc, cnt,
              batch.labels.data() + offset, batch.scores.data() + offset,
              expected_g.data() + offset, expected_h.data() + offset);
          if (weighted) {
            for (data_size_t j = 0; j < cnt; ++j) {
              expected_g[static_cast<size_t>(offset + j)] = static_cast<score_t>(
                  expected_g[static_cast<size_t>(offset + j)] *
                  batch.weights[static_cast<size_t>(offset + j)]);
              expected_h[static_cast<size_t>(offset + j)] = static_cast<score_t>(
                  expected_h[static_cast<size_t>(offset + j)] *
                  batch.weights[static_cast<size_t>(offset + j)]);
            }
          }
          offset += cnt;
        }

        for (data_size_t i = 0; i < n; ++i) {
          ExpectScoreBitEq(actual_g[static_cast<size_t>(i)], expected_g[static_cast<size_t>(i)],
                           "grad", i);
          ExpectScoreBitEq(actual_h[static_cast<size_t>(i)], expected_h[static_cast<size_t>(i)],
                           "hess", i);
        }

        // Also verify direct GetGradientsForOneQuery (unweighted) on the large query.
        const size_t large_q_idx = 10;  // cnt = 500
        const data_size_t large_start = metadata.query_boundaries()[large_q_idx];
        const data_size_t large_cnt = batch.groups[large_q_idx];
        ASSERT_EQ(large_cnt, 500);
        std::vector<score_t> direct_g(static_cast<size_t>(large_cnt), -7.0f);
        std::vector<score_t> direct_h(static_cast<size_t>(large_cnt), -7.0f);
        std::vector<score_t> ref_g(static_cast<size_t>(large_cnt), 0.0f);
        std::vector<score_t> ref_h(static_cast<size_t>(large_cnt), 0.0f);
        obj.GetGradientsForOneQuery(static_cast<data_size_t>(large_q_idx), large_cnt,
                                    batch.labels.data() + large_start,
                                    batch.scores.data() + large_start,
                                    direct_g.data(), direct_h.data());
        ReferenceLambdarankOneQuery(
            obj, label_gain, config.sigmoid, norm, trunc, large_cnt,
            batch.labels.data() + large_start, batch.scores.data() + large_start,
            ref_g.data(), ref_h.data());
        for (data_size_t i = 0; i < large_cnt; ++i) {
          ExpectScoreBitEq(direct_g[static_cast<size_t>(i)], ref_g[static_cast<size_t>(i)],
                           "direct_grad", i);
          ExpectScoreBitEq(direct_h[static_cast<size_t>(i)], ref_h[static_cast<size_t>(i)],
                           "direct_hess", i);
        }
      }
    }
  }
}

TEST(LambdarankNDCGBitParity, SampledQueriesAndEmptyQuery) {
  const QueryBatch batch = BuildEdgeCaseBatch(/*weighted=*/false, /*include_nan_same_label=*/false);
  const data_size_t n = static_cast<data_size_t>(batch.labels.size());
  Falcata::Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(batch.labels.data(), n);
  metadata.SetQuery(batch.groups.data(), static_cast<data_size_t>(batch.groups.size()));

  Falcata::Config config = MakeRankConfig(/*norm=*/true, /*trunc=*/30, {5, 10});
  Falcata::LambdarankNDCG obj(config);
  obj.Init(metadata, n);

  // Empty query (cnt = 0) should be a safe no-op.
  obj.GetGradientsForOneQuery(0, 0, nullptr, nullptr, nullptr, nullptr);

  // Sampled subset of queries matches full GetGradients bit-for-bit on those queries.
  std::vector<score_t> full_g(static_cast<size_t>(n), 0.0f);
  std::vector<score_t> full_h(static_cast<size_t>(n), 0.0f);
  obj.GetGradients(batch.scores.data(), full_g.data(), full_h.data());

  const std::vector<data_size_t> sampled = {0, 3, 6, 10, 13};
  std::vector<score_t> samp_g(static_cast<size_t>(n), 0.0f);
  std::vector<score_t> samp_h(static_cast<size_t>(n), 0.0f);
  obj.GetGradientsWithSampledQueries(batch.scores.data(),
                                     static_cast<data_size_t>(sampled.size()),
                                     sampled.data(), samp_g.data(), samp_h.data());
  const data_size_t* bounds = metadata.query_boundaries();
  for (data_size_t q : sampled) {
    for (data_size_t i = bounds[q]; i < bounds[q + 1]; ++i) {
      ExpectScoreBitEq(samp_g[static_cast<size_t>(i)], full_g[static_cast<size_t>(i)], "samp_g", i);
      ExpectScoreBitEq(samp_h[static_cast<size_t>(i)], full_h[static_cast<size_t>(i)], "samp_h", i);
    }
  }
}

TEST(LambdarankNDCGBitParity, MixedLabelNaNFallbackAndPositionBias) {
  // 1. Mixed labels + NaN score exercises GetGradientsForOneQueryFallback directly.
  // Top-2 docs (above truncation_level=2) share label 2 with the trailing NaN doc so
  // no pair invokes GetSigmoid(NaN) while finite pairs produce non-zero gradients.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<label_t> labels = {2.0f, 2.0f, 0.0f, 1.0f, 3.0f, 2.0f};
    const std::vector<double> scores = {5.0, 4.0, 3.0, 2.0, 1.0, qnan};
    const std::vector<data_size_t> groups = {6};
    const data_size_t n = 6;

    Falcata::Metadata metadata;
    metadata.Init(n, -1, -1);
    metadata.SetLabel(labels.data(), n);
    metadata.SetQuery(groups.data(), 1);

    for (bool norm : {true, false}) {
      Falcata::Config config = MakeRankConfig(norm, /*trunc=*/2, {5});
      Falcata::LambdarankNDCG obj(config);
      obj.Init(metadata, n);

      std::vector<double> label_gain = config.label_gain;
      Falcata::DCGCalculator::DefaultLabelGain(&label_gain);

      std::vector<score_t> actual_g(static_cast<size_t>(n), -9.0f);
      std::vector<score_t> actual_h(static_cast<size_t>(n), -9.0f);
      obj.GetGradients(scores.data(), actual_g.data(), actual_h.data());

      std::vector<score_t> expected_g(static_cast<size_t>(n), 0.0f);
      std::vector<score_t> expected_h(static_cast<size_t>(n), 0.0f);
      ReferenceLambdarankOneQuery(obj, label_gain, config.sigmoid, norm, /*truncation_level=*/2,
                                  n, labels.data(), scores.data(),
                                  expected_g.data(), expected_h.data());

      bool any_nonzero = false;
      for (data_size_t i = 0; i < n; ++i) {
        ExpectScoreBitEq(actual_g[static_cast<size_t>(i)], expected_g[static_cast<size_t>(i)],
                         "nan_fallback_g", i);
        ExpectScoreBitEq(actual_h[static_cast<size_t>(i)], expected_h[static_cast<size_t>(i)],
                         "nan_fallback_h", i);
        if (actual_g[static_cast<size_t>(i)] != 0.0f) {
          any_nonzero = true;
        }
      }
      EXPECT_TRUE(any_nonzero);
    }
  }

  // 2. Position bias path (num_position_ids_ > 0) exercises ws.score_adjusted reuse
  // across multiple queries and two consecutive boosting rounds (non-zero pos_biases_ on round 2).
  {
    const std::vector<data_size_t> groups = {8, 12, 5};
    const data_size_t n = 25;
    std::mt19937 rng(9911);
    std::uniform_int_distribution<int> label_dist(0, 4);
    std::normal_distribution<double> score_dist(0.0, 1.0);
    std::vector<label_t> labels(static_cast<size_t>(n));
    std::vector<double> scores(static_cast<size_t>(n));
    std::vector<data_size_t> positions(static_cast<size_t>(n));
    data_size_t idx = 0;
    for (data_size_t cnt : groups) {
      for (data_size_t j = 0; j < cnt; ++j) {
        labels[static_cast<size_t>(idx)] = static_cast<label_t>(label_dist(rng));
        scores[static_cast<size_t>(idx)] = score_dist(rng);
        positions[static_cast<size_t>(idx)] = j % 4;
        ++idx;
      }
    }

    Falcata::Metadata metadata;
    metadata.Init(n, -1, -1);
    metadata.SetLabel(labels.data(), n);
    metadata.SetQuery(groups.data(), static_cast<data_size_t>(groups.size()));
    metadata.SetPosition(positions.data(), n);

    Falcata::Config config = MakeRankConfig(/*norm=*/true, /*trunc=*/10, {5});
    Falcata::LambdarankNDCG obj(config);
    obj.Init(metadata, n);

    // Run 2 rounds so round 2 has non-zero pos_biases_ updated by round 1, and verify
    // RankingObjective::GetGradientsWithSampledQueries produces bit-identical outputs.
    Falcata::LambdarankNDCG obj_ref(config);
    obj_ref.Init(metadata, n);

    std::vector<score_t> g1(static_cast<size_t>(n), 0.0f), h1(static_cast<size_t>(n), 0.0f);
    std::vector<score_t> g2(static_cast<size_t>(n), 0.0f), h2(static_cast<size_t>(n), 0.0f);
    for (int round = 0; round < 2; ++round) {
      obj.GetGradients(scores.data(), g1.data(), h1.data());
      obj_ref.RankingObjective::GetGradientsWithSampledQueries(
          scores.data(), static_cast<data_size_t>(groups.size()), nullptr,
          g2.data(), h2.data());
      for (data_size_t i = 0; i < n; ++i) {
        ExpectScoreBitEq(g1[static_cast<size_t>(i)], g2[static_cast<size_t>(i)], "pos_g", i);
        ExpectScoreBitEq(h1[static_cast<size_t>(i)], h2[static_cast<size_t>(i)], "pos_h", i);
      }
    }
  }
}

TEST(DCGCalculatorBitParity, TopKPartialSortAndWorkspaceReuseAndNaN) {
  std::vector<double> label_gain;
  Falcata::DCGCalculator::DefaultLabelGain(&label_gain);
  Falcata::DCGCalculator::Init(label_gain);

  std::mt19937 rng(7777);
  std::uniform_int_distribution<int> label_dist(0, 4);
  std::normal_distribution<double> score_dist(0.0, 1.5);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  std::vector<Falcata::DCGCalculator::ScoreIndex> ws;
  const std::vector<std::vector<data_size_t>> ks_list = {
      {1},
      {1, 3, 5, 10},
      {5, 10},
      {100},
      {1, 5, 5, 25, 1000},
  };

  struct CaseSpec {
    int cnt;
    int mode;  // 0=random, 1=ties+-0, 2=nan, 3=sorted, 4=inf, 5=all_equal
  };
  const std::vector<CaseSpec> cases = {
      {1, 0},    {2, 1},    {5, 2},    {10, 1},   {10, 2},
      {50, 0},   {50, 1},   {50, 2},   {100, 0},  {100, 3},
      {100, 4},  {100, 5},  {250, 0},  {500, 0},  {500, 1},
      {500, 2},  {15, 0},   {1, 2},
  };

  for (const auto& cs : cases) {
    std::vector<label_t> labels(static_cast<size_t>(cs.cnt));
    std::vector<double> scores(static_cast<size_t>(cs.cnt));
    for (int i = 0; i < cs.cnt; ++i) {
      labels[static_cast<size_t>(i)] = static_cast<label_t>(label_dist(rng));
      double s = score_dist(rng);
      if (cs.mode == 1) {
        if (i % 3 == 0) s = -0.0;
        else if (i % 3 == 1) s = +0.0;
        else s = std::round(s * 2.0) / 2.0;
      } else if (cs.mode == 2) {
        if (i == 0 || i == cs.cnt / 2 || i == cs.cnt - 1) s = qnan;
      } else if (cs.mode == 3) {
        s = static_cast<double>(cs.cnt - i);
      } else if (cs.mode == 4) {
        if (i % 7 == 0) s = inf;
        else if (i % 11 == 0) s = -inf;
      } else if (cs.mode == 5) {
        s = 0.0;
      }
      scores[static_cast<size_t>(i)] = s;
    }

    for (const auto& ks : ks_list) {
      std::vector<double> actual(ks.size(), -1.0);
      std::vector<double> expected(ks.size(), -1.0);
      Falcata::DCGCalculator::CalDCG(ks, labels.data(), scores.data(), cs.cnt, actual.data(), &ws);
      ReferenceCalDCG(ks, label_gain, labels.data(), scores.data(), cs.cnt, &expected);
      for (size_t j = 0; j < ks.size(); ++j) {
        ExpectDoubleBitEq(actual[j], expected[j], "CalDCG_ws", j);
      }
      // Also test the 5-arg backwards-compatible overload.
      std::vector<double> actual5(ks.size(), -1.0);
      Falcata::DCGCalculator::CalDCG(ks, labels.data(), scores.data(), cs.cnt, &actual5);
      for (size_t j = 0; j < ks.size(); ++j) {
        ExpectDoubleBitEq(actual5[j], expected[j], "CalDCG_5arg", j);
      }
    }
  }
}

TEST(NDCGMetricBitParity, EvalMatchesReferenceWithNaNTiesWeightsAndLargeQueries) {
  for (bool weighted : {false, true}) {
    QueryBatch batch = BuildEdgeCaseBatch(weighted, /*include_nan_same_label=*/true);
    // Add an extra query with mixed labels and NaN scores specifically for NDCGMetric::Eval.
    {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const std::vector<label_t> l = {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 4.0f, 0.0f, 2.0f};
      const std::vector<double> s = {qnan, 0.5, -0.0, qnan, +0.0, 0.5, -1.0, qnan};
      batch.groups.push_back(static_cast<data_size_t>(l.size()));
      batch.labels.insert(batch.labels.end(), l.begin(), l.end());
      batch.scores.insert(batch.scores.end(), s.begin(), s.end());
      if (weighted) {
        for (size_t i = 0; i < l.size(); ++i) batch.weights.push_back(1.75f);
      }
    }

    const data_size_t n = static_cast<data_size_t>(batch.labels.size());
    Falcata::Metadata metadata;
    metadata.Init(n, -1, -1);
    metadata.SetLabel(batch.labels.data(), n);
    metadata.SetQuery(batch.groups.data(), static_cast<data_size_t>(batch.groups.size()));
    if (weighted) {
      metadata.SetWeights(batch.weights.data(), n);
    }

    for (const std::vector<int>& eval_at :
         std::vector<std::vector<int>>{{1}, {1, 3, 5, 10}, {100}}) {
      Falcata::Config config = MakeRankConfig(/*norm=*/true, /*trunc=*/30, eval_at);
      Falcata::NDCGMetric metric(config);
      metric.Init(metadata, n);

      std::vector<double> label_gain = config.label_gain;
      Falcata::DCGCalculator::DefaultLabelGain(&label_gain);

      const std::vector<double> actual = metric.Eval(batch.scores.data(), nullptr);

      // Compute exact reference reproducing OpenMP static schedule per-tid reduction order.
      const int num_threads = OMP_NUM_THREADS();
      const data_size_t num_queries = metadata.num_queries();
      const data_size_t* bounds = metadata.query_boundaries();
      const label_t* q_weights = metadata.query_weights();
      double sum_q_weights = 0.0;
      if (q_weights == nullptr) {
        sum_q_weights = static_cast<double>(num_queries);
      } else {
        for (data_size_t q = 0; q < num_queries; ++q) sum_q_weights += q_weights[q];
      }
      std::vector<std::vector<double>> ref_buf(
          static_cast<size_t>(num_threads), std::vector<double>(eval_at.size(), 0.0));
      std::vector<double> tmp_dcg(eval_at.size(), 0.0);
      std::vector<double> tmp_max(eval_at.size(), 0.0);
#pragma omp parallel for num_threads(num_threads) schedule(static) firstprivate(tmp_dcg, tmp_max)
      for (data_size_t q = 0; q < num_queries; ++q) {
        const int tid = omp_get_thread_num();
        const data_size_t start = bounds[q];
        const data_size_t cnt = bounds[q + 1] - start;
        Falcata::DCGCalculator::CalMaxDCG(eval_at, batch.labels.data() + start, cnt, &tmp_max);
        if (tmp_max[0] <= 0.0f) {
          for (size_t j = 0; j < eval_at.size(); ++j) {
            ref_buf[static_cast<size_t>(tid)][j] += (q_weights == nullptr) ? 1.0f : q_weights[q];
          }
        } else {
          ReferenceCalDCG(eval_at, label_gain, batch.labels.data() + start,
                          batch.scores.data() + start, cnt, &tmp_dcg);
          for (size_t j = 0; j < eval_at.size(); ++j) {
            const double inv_max = (tmp_max[j] > 0.0f) ? (1.0f / tmp_max[j]) : -1.0f;
            if (q_weights == nullptr) {
              ref_buf[static_cast<size_t>(tid)][j] += tmp_dcg[j] * inv_max;
            } else {
              ref_buf[static_cast<size_t>(tid)][j] += tmp_dcg[j] * inv_max * q_weights[q];
            }
          }
        }
      }
      std::vector<double> expected(eval_at.size(), 0.0);
      for (size_t j = 0; j < eval_at.size(); ++j) {
        for (int t = 0; t < num_threads; ++t) {
          expected[j] += ref_buf[static_cast<size_t>(t)][j];
        }
        expected[j] /= sum_q_weights;
        ExpectDoubleBitEq(actual[j], expected[j], "NDCGMetric::Eval", j);
      }
    }
  }
}
