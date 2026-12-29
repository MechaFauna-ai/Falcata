/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "../../src/metric/binary_metric.hpp"

namespace {

using Falcata::AUCMetric;
using Falcata::AveragePrecisionMetric;
namespace Common = Falcata::Common;
using Falcata::Config;
using Falcata::Metadata;
using Falcata::data_size_t;
using Falcata::label_t;

double ReferenceAUC(const double* score, const label_t* label, const label_t* weights, data_size_t num_data) {
  std::vector<data_size_t> sorted_idx(num_data);
  std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
  Common::ParallelSort(sorted_idx.begin(), sorted_idx.end(),
                       [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
  double sum_weights = 0.0f;
  if (weights == nullptr) {
    sum_weights = static_cast<double>(num_data);
  } else {
    for (data_size_t i = 0; i < num_data; ++i) {
      sum_weights += weights[i];
    }
  }
  double cur_pos = 0.0f;
  double sum_pos = 0.0f;
  double accum = 0.0f;
  double cur_neg = 0.0f;
  double threshold = score[sorted_idx[0]];
  if (weights == nullptr) {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        accum += cur_neg * (cur_pos * 0.5f + sum_pos);
        sum_pos += cur_pos;
        cur_neg = cur_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0);
      cur_pos += (cur_label > 0);
    }
  } else {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      const label_t cur_weight = weights[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        accum += cur_neg * (cur_pos * 0.5f + sum_pos);
        sum_pos += cur_pos;
        cur_neg = cur_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0) * cur_weight;
      cur_pos += (cur_label > 0) * cur_weight;
    }
  }
  accum += cur_neg * (cur_pos * 0.5f + sum_pos);
  sum_pos += cur_pos;
  double auc = 1.0f;
  if (sum_pos > 0.0f && sum_pos != sum_weights) {
    auc = accum / (sum_pos * (sum_weights - sum_pos));
  }
  return auc;
}

double ReferenceAP(const double* score, const label_t* label, const label_t* weights, data_size_t num_data) {
  std::vector<data_size_t> sorted_idx(num_data);
  std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
  Common::ParallelSort(sorted_idx.begin(), sorted_idx.end(),
                       [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
  double sum_weights = 0.0f;
  if (weights == nullptr) {
    sum_weights = static_cast<double>(num_data);
  } else {
    for (data_size_t i = 0; i < num_data; ++i) {
      sum_weights += weights[i];
    }
  }
  double cur_actual_pos = 0.0f;
  double sum_actual_pos = 0.0f;
  double sum_pred_pos = 0.0f;
  double accum_prec = 1.0f;
  double accum = 0.0f;
  double cur_neg = 0.0f;
  double threshold = score[sorted_idx[0]];
  if (weights == nullptr) {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        sum_actual_pos += cur_actual_pos;
        sum_pred_pos += cur_actual_pos + cur_neg;
        accum_prec = sum_pred_pos > 0.0 ? sum_actual_pos / sum_pred_pos : 0.0;
        accum += cur_actual_pos * accum_prec;
        cur_neg = cur_actual_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0);
      cur_actual_pos += (cur_label > 0);
    }
  } else {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      const label_t cur_weight = weights[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        sum_actual_pos += cur_actual_pos;
        sum_pred_pos += cur_actual_pos + cur_neg;
        accum_prec = sum_pred_pos > 0.0 ? sum_actual_pos / sum_pred_pos : 0.0;
        accum += cur_actual_pos * accum_prec;
        cur_neg = cur_actual_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0) * cur_weight;
      cur_actual_pos += (cur_label > 0) * cur_weight;
    }
  }
  sum_actual_pos += cur_actual_pos;
  sum_pred_pos += cur_actual_pos + cur_neg;
  accum_prec = sum_pred_pos > 0.0 ? sum_actual_pos / sum_pred_pos : 0.0;
  accum += cur_actual_pos * accum_prec;
  double ap = 1.0f;
  if (sum_actual_pos > 0.0f && sum_actual_pos != sum_weights) {
    ap = accum / sum_actual_pos;
  }
  return ap;
}

void ExpectBitIdentical(double actual, double expected) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
    return;
  }
  uint64_t actual_bits = 0;
  uint64_t expected_bits = 0;
  std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
  std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
  EXPECT_EQ(actual_bits, expected_bits)
      << "actual=" << actual << " expected=" << expected;
}

void VerifyBothMetricsBitIdentical(
    const std::vector<double>& scores,
    const std::vector<label_t>& labels,
    const std::vector<label_t>* weights = nullptr) {
  const data_size_t n = static_cast<data_size_t>(scores.size());
  ASSERT_EQ(labels.size(), scores.size());
  Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(labels.data(), n);
  if (weights != nullptr) {
    ASSERT_EQ(weights->size(), scores.size());
    metadata.SetWeights(weights->data(), n);
  }

  Config config;
  AUCMetric auc(config);
  AveragePrecisionMetric ap(config);
  auc.Init(metadata, n);
  ap.Init(metadata, n);

  const double ref_auc = ReferenceAUC(scores.data(), metadata.label(), metadata.weights(), n);
  const double ref_ap = ReferenceAP(scores.data(), metadata.label(), metadata.weights(), n);

  // Evaluate twice to also verify reusable scratch buffers produce identical output.
  ExpectBitIdentical(auc.Eval(scores.data(), nullptr)[0], ref_auc);
  ExpectBitIdentical(auc.Eval(scores.data(), nullptr)[0], ref_auc);
  ExpectBitIdentical(ap.Eval(scores.data(), nullptr)[0], ref_ap);
  ExpectBitIdentical(ap.Eval(scores.data(), nullptr)[0], ref_ap);
}

struct ScopedOmpThreads {
  explicit ScopedOmpThreads(int n) : prev_default_(FLC_DEFAULT_NUM_THREADS) {
    OMP_SET_NUM_THREADS(n);
  }
  ~ScopedOmpThreads() {
    OMP_SET_NUM_THREADS(prev_default_);
  }
  int prev_default_;
};

}  // namespace

TEST(BinaryRankingMetricsRadix, DescendingKeyBijectionAndSignedZero) {
  using Falcata::binary_metric_detail::DoubleToDescendingKey;
  const double inf = std::numeric_limits<double>::infinity();
  const double dmax = std::numeric_limits<double>::max();
  const double dmin = std::numeric_limits<double>::min();
  const double dsub = std::numeric_limits<double>::denorm_min();

  EXPECT_EQ(DoubleToDescendingKey(-0.0), DoubleToDescendingKey(+0.0));

  const std::vector<double> strictly_descending = {
      inf, dmax, 1e100, 1.0, dmin, dsub, +0.0, -dsub, -dmin, -1.0, -1e100, -dmax, -inf};
  for (size_t i = 1; i < strictly_descending.size(); ++i) {
    EXPECT_LT(DoubleToDescendingKey(strictly_descending[i - 1]),
              DoubleToDescendingKey(strictly_descending[i]))
        << "Failed ordering between index " << (i - 1) << " and " << i;
  }
}

TEST(BinaryRankingMetricsRadix, SmallAndThresholdBoundarySizes) {
  std::mt19937_64 rng(202601);
  std::normal_distribution<double> score_dist(0.0, 2.0);
  std::uniform_real_distribution<float> weight_dist(0.1f, 2.0f);

  for (data_size_t n : {1, 2, 10, 4095, 4096, 4097, 8191, 8192, 8193}) {
    std::vector<double> scores(n);
    std::vector<label_t> labels(n);
    std::vector<label_t> weights(n);
    for (data_size_t i = 0; i < n; ++i) {
      scores[i] = score_dist(rng);
      labels[i] = static_cast<label_t>(i & 1);
      weights[i] = weight_dist(rng);
    }
    VerifyBothMetricsBitIdentical(scores, labels, nullptr);
    VerifyBothMetricsBitIdentical(scores, labels, &weights);
  }
}

TEST(BinaryRankingMetricsRadix, AllTiesAndPartialTies) {
  const data_size_t n = 10000;
  std::mt19937_64 rng(202602);
  std::uniform_real_distribution<float> weight_dist(0.2f, 3.0f);
  std::vector<label_t> labels(n);
  std::vector<label_t> weights(n);
  for (data_size_t i = 0; i < n; ++i) {
    labels[i] = static_cast<label_t>((i * 7) % 3 == 0 ? 1 : 0);
    weights[i] = weight_dist(rng);
  }

  // All-ties (0 radix passes executed)
  for (double val : {0.0, -0.0, 42.5, -1e-5}) {
    std::vector<double> all_tied(n, val);
    VerifyBothMetricsBitIdentical(all_tied, labels, nullptr);
    VerifyBothMetricsBitIdentical(all_tied, labels, &weights);
  }

  // 31-leaf GBDT-like partial ties
  std::vector<double> leaf_values(31);
  std::normal_distribution<double> dist(0.0, 1.5);
  for (double& v : leaf_values) {
    v = dist(rng);
  }
  std::vector<double> partial_ties(n);
  for (data_size_t i = 0; i < n; ++i) {
    partial_ties[i] = leaf_values[rng() % leaf_values.size()];
  }
  VerifyBothMetricsBitIdentical(partial_ties, labels, nullptr);
  VerifyBothMetricsBitIdentical(partial_ties, labels, &weights);
}

TEST(BinaryRankingMetricsRadix, SignedZeroInfAndSubnormals) {
  const data_size_t n = 8192;
  const double inf = std::numeric_limits<double>::infinity();
  const double dmax = std::numeric_limits<double>::max();
  const double dmin = std::numeric_limits<double>::min();
  const double dsub = std::numeric_limits<double>::denorm_min();

  const std::vector<double> special_pool = {
      -inf, -dmax, -123.456, -dmin, -dsub, -0.0, +0.0, dsub, dmin, 123.456, dmax, inf};

  std::mt19937_64 rng(202603);
  std::vector<double> scores(n);
  std::vector<label_t> labels(n);
  std::vector<label_t> weights(n);
  for (data_size_t i = 0; i < n; ++i) {
    scores[i] = special_pool[rng() % special_pool.size()];
    labels[i] = static_cast<label_t>(rng() & 1u);
    weights[i] = static_cast<label_t>(1 + (rng() % 5));
  }
  VerifyBothMetricsBitIdentical(scores, labels, nullptr);
  VerifyBothMetricsBitIdentical(scores, labels, &weights);
}

TEST(BinaryRankingMetricsRadix, NaNScoresFallback) {
  // Eval with NaN scores falls back to Common::ParallelSort with a comparator that is not a
  // strict weak ordering under NaN (undefined behaviour; MSVC debug iterators abort with
  // "sequence not ordered"). So check only that the radix sort declines NaN input, which is
  // what sends Eval to the fallback, on the serial (team of 1) and parallel (team of 4) paths.
  namespace d = Falcata::binary_metric_detail;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (int threads : {1, 4}) {
    for (data_size_t n : {8192, 16384}) {
      std::mt19937_64 rng(202604);
      std::normal_distribution<double> dist(0.0, 1.0);
      {
        // Control: the same kind of input without NaN is sorted, so nullptr below means NaN.
        std::vector<double> scores(n);
        for (double& s : scores) {
          s = dist(rng);
        }
        d::BinaryRankBuffers<d::UnweightedRankEntry> control;
        EXPECT_NE(nullptr, d::SortEntriesByDescendingScore(
                               scores.data(), n, &control,
                               [](uint64_t key, data_size_t) { return d::UnweightedRankEntry{key, 1u}; },
                               threads))
            << "threads=" << threads << " n=" << n;
      }
      for (data_size_t nan_pos : {0, 1, n / 2, n - 1}) {
        std::vector<double> scores(n);
        for (double& s : scores) {
          s = dist(rng);
        }
        scores[nan_pos] = qnan;
        d::BinaryRankBuffers<d::UnweightedRankEntry> unweighted;
        EXPECT_EQ(nullptr, d::SortEntriesByDescendingScore(
                               scores.data(), n, &unweighted,
                               [](uint64_t key, data_size_t) { return d::UnweightedRankEntry{key, 1u}; },
                               threads))
            << "threads=" << threads << " n=" << n << " nan_pos=" << nan_pos;
        d::BinaryRankBuffers<d::WeightedRankEntry> weighted;
        EXPECT_EQ(nullptr, d::SortEntriesByDescendingScore(
                               scores.data(), n, &weighted,
                               [](uint64_t key, data_size_t) { return d::WeightedRankEntry{key, 1.0f, 1u}; },
                               threads))
            << "threads=" << threads << " n=" << n << " nan_pos=" << nan_pos;
      }
    }
  }
}

TEST(BinaryRankingMetricsRadix, AllPositiveAllNegativeFractionalAndNaNLabels) {
  const data_size_t n = 8192;
  std::mt19937_64 rng(202605);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> scores(n);
  for (data_size_t i = 0; i < n; ++i) {
    scores[i] = dist(rng);
  }

  std::vector<label_t> all_pos(n, 1.0f);
  std::vector<label_t> all_neg(n, 0.0f);
  std::vector<label_t> fractional(n);
  std::vector<label_t> with_nan_label(n);
  for (data_size_t i = 0; i < n; ++i) {
    fractional[i] = (i % 3 == 0) ? 0.25f : ((i % 3 == 1) ? -0.5f : 0.0f);
    with_nan_label[i] = (i % 17 == 0)
                            ? std::numeric_limits<label_t>::quiet_NaN()
                            : static_cast<label_t>(i & 1);
  }

  VerifyBothMetricsBitIdentical(scores, all_pos, nullptr);
  VerifyBothMetricsBitIdentical(scores, all_neg, nullptr);
  VerifyBothMetricsBitIdentical(scores, fractional, nullptr);

  // Single-target binary ranking metrics reject NaN labels during Init (row 0 is NaN here).
  {
    Metadata nan_meta;
    nan_meta.Init(n, -1, -1);
    nan_meta.SetLabel(with_nan_label.data(), n);
    Config cfg;
    AUCMetric auc_metric(cfg);
    EXPECT_THROW(auc_metric.Init(nan_meta, n), std::runtime_error);
    AveragePrecisionMetric ap_metric(cfg);
    EXPECT_THROW(ap_metric.Init(nan_meta, n), std::runtime_error);
  }

  // Directly exercise raw NaN labels (bypassing Metadata::SetLabel's AvoidInf sanitization)
  EXPECT_EQ(Falcata::binary_metric_detail::EncodeBinaryLabelFlags(
                std::numeric_limits<label_t>::quiet_NaN()),
            0u);
  const double raw_nan_auc = Falcata::binary_metric_detail::EvalBinaryRankingMetric<
      Falcata::binary_metric_detail::AUCAccumulator>(
      scores.data(), with_nan_label.data(), nullptr, n, static_cast<double>(n), false);
  const double raw_nan_ap = Falcata::binary_metric_detail::EvalBinaryRankingMetric<
      Falcata::binary_metric_detail::APAccumulator>(
      scores.data(), with_nan_label.data(), nullptr, n, static_cast<double>(n), false);
  ExpectBitIdentical(raw_nan_auc, ReferenceAUC(scores.data(), with_nan_label.data(), nullptr, n));
  ExpectBitIdentical(raw_nan_ap, ReferenceAP(scores.data(), with_nan_label.data(), nullptr, n));
}

TEST(BinaryRankingMetricsRadix, WeightedOrderIndependenceAndWideRangeFallback) {
  const data_size_t n = 16384;
  std::mt19937_64 rng(202606);
  std::vector<double> scores(n);
  std::vector<label_t> labels(n);
  for (data_size_t i = 0; i < n; ++i) {
    // 16 tie groups to exercise within-tie weighted accumulation
    scores[i] = static_cast<double>(i % 16) * 0.25 - 2.0;
    labels[i] = static_cast<label_t>((i * 5) % 2);
  }

  // Case 1: Zero weights mixed with bounded positive weights -> exact-certified radix path
  std::vector<label_t> zero_mixed(n, 1.0f);
  for (data_size_t i = 0; i < n; i += 4) {
    zero_mixed[i] = 0.0f;
  }
  double sw = 0.0;
  EXPECT_TRUE(Falcata::binary_metric_detail::ComputeSumWeightsAndCheckOrderIndependence(
      zero_mixed.data(), n, &sw));
  VerifyBothMetricsBitIdentical(scores, labels, &zero_mixed);

  // Case 2: All zero weights -> exact-certified radix path
  std::vector<label_t> all_zero(n, 0.0f);
  EXPECT_TRUE(Falcata::binary_metric_detail::ComputeSumWeightsAndCheckOrderIndependence(
      all_zero.data(), n, &sw));
  VerifyBothMetricsBitIdentical(scores, labels, &all_zero);

  // Case 3: Extreme dynamic range weights (1e-10f mixed with 1.0f) -> falls back to ParallelSort
  std::vector<label_t> wide_range(n, 1.0f);
  for (data_size_t i = 0; i < n; i += 3) {
    wide_range[i] = 1e-10f;
  }
  EXPECT_FALSE(Falcata::binary_metric_detail::ComputeSumWeightsAndCheckOrderIndependence(
      wide_range.data(), n, &sw));
  VerifyBothMetricsBitIdentical(scores, labels, &wide_range);
}

TEST(BinaryRankingMetricsRadix, LargeScale500KSingleAndMultiThread) {
  const data_size_t n = 500000;
  std::mt19937_64 rng(202607);
  std::normal_distribution<double> score_dist(0.0, 2.0);
  std::uniform_real_distribution<float> weight_dist(0.1f, 2.0f);

  std::vector<double> scores(n);
  std::vector<label_t> labels(n);
  std::vector<label_t> weights(n);
  for (data_size_t i = 0; i < n; ++i) {
    scores[i] = score_dist(rng);
    labels[i] = static_cast<label_t>((scores[i] + ((i % 2) ? 0.5 : -0.5)) > 0.0 ? 1 : 0);
    weights[i] = weight_dist(rng);
  }

  // Verify bit-identity under single thread (radix single-thread path)
  {
    ScopedOmpThreads guard(1);
    VerifyBothMetricsBitIdentical(scores, labels, nullptr);
    VerifyBothMetricsBitIdentical(scores, labels, &weights);
  }
  // Verify bit-identity under multi-thread (force >= 4 threads so parallel path runs even on 1-vCPU CI)
  {
    ScopedOmpThreads guard(4);
    VerifyBothMetricsBitIdentical(scores, labels, nullptr);
    VerifyBothMetricsBitIdentical(scores, labels, &weights);
  }
}

// ComparisonSortTeamSize must never shrink the OpenMP team: it returns 1
// (serial, no OpenMP region) while underfilled (< 1,024 rows/thread) and the
// full OMP_NUM_THREADS() team once every thread has >= 1,024 rows (#752).
TEST(BinaryRankingMetricsRadix, TeamSizeMatchesComparisonSort) {
  using Falcata::binary_metric_detail::ComparisonSortTeamSize;
#ifdef _OPENMP
  {
    ScopedOmpThreads guard(23);
    EXPECT_EQ(ComparisonSortTeamSize(1024), 1);
    EXPECT_EQ(ComparisonSortTeamSize(1025), 1);
    EXPECT_EQ(ComparisonSortTeamSize(8192), 1);
    EXPECT_EQ(ComparisonSortTeamSize(23 * 1024 - 1), 1);
    EXPECT_EQ(ComparisonSortTeamSize(23 * 1024), 23);
    EXPECT_EQ(ComparisonSortTeamSize(5000000), 23);
  }
#endif
  {
    ScopedOmpThreads guard(1);
    EXPECT_EQ(ComparisonSortTeamSize(5000000), 1);
  }
}

// Drives the sort directly with every team size, including the parallel bucket path
// at sizes the metrics would sort serially, and checks that it returns a permutation
// of the rows ordered by descending score.
TEST(BinaryRankingMetricsRadix, SortEntriesAllTeamSizesAndSkewedKeys) {
  using Falcata::binary_metric_detail::BinaryRankBuffers;
  using Falcata::binary_metric_detail::DoubleToDescendingKey;
  using Falcata::binary_metric_detail::SortEntriesByDescendingScore;
  using Falcata::binary_metric_detail::UnweightedRankEntry;
  std::mt19937_64 rng(202609);
  std::normal_distribution<double> dist(0.0, 1.0);
  // Ask for no larger a team than the process's OpenMP default: a team bigger than that
  // makes LLVM libomp allocate thread descriptors it never frees, which LeakSanitizer
  // reports at exit on small CI runners. Larger machines still cover teams of 8 and 23.
  const int max_team = std::max(1, OMP_NUM_THREADS());
  for (data_size_t n : {1, 2, 255, 256, 1000, 5000, 70001}) {
    std::vector<std::vector<double>> inputs(5, std::vector<double>(n));
    for (data_size_t i = 0; i < n; ++i) {
      const double x = dist(rng);
      inputs[0][i] = x;                                  // distinct
      inputs[1][i] = std::round(x * 4.0) / 4.0;          // many ties
      inputs[2][i] = 0.25;                               // all equal
      inputs[3][i] = (i % 97 == 0) ? x : 1.0;            // one dominant tie group
      inputs[4][i] = static_cast<double>(n - i) * 1e-3;  // already sorted
    }
    for (const auto& scores : inputs) {
      for (int team : {1, 2, 3, 8, 23}) {
        if (team > max_team) {
          continue;
        }
        BinaryRankBuffers<UnweightedRankEntry> buffers;
        const UnweightedRankEntry* sorted = SortEntriesByDescendingScore(
            scores.data(), n, &buffers,
            [](uint64_t key, data_size_t i) {
              return UnweightedRankEntry{key, static_cast<uint32_t>(i)};
            },
            team);
        ASSERT_NE(sorted, nullptr);
        std::vector<char> seen(n, 0);
        for (data_size_t i = 0; i < n; ++i) {
          const uint32_t row = sorted[i].flags;
          ASSERT_LT(row, static_cast<uint32_t>(n));
          ASSERT_EQ(seen[row], 0) << "row " << row << " appears twice, team=" << team;
          seen[row] = 1;
          ASSERT_EQ(sorted[i].key, DoubleToDescendingKey(scores[row]));
          if (i > 0) {
            ASSERT_LE(sorted[i - 1].key, sorted[i].key) << "n=" << n << " team=" << team << " i=" << i;
          }
        }
      }
    }
  }
  // A NaN anywhere makes every team size report failure, so the caller falls back.
  std::vector<double> with_nan(5000, 1.0);
  with_nan[4321] = std::numeric_limits<double>::quiet_NaN();
  for (int team : {1, 2, 8, 23}) {
    if (team > max_team) {
      continue;
    }
    BinaryRankBuffers<UnweightedRankEntry> buffers;
    EXPECT_EQ(SortEntriesByDescendingScore(
                  with_nan.data(), 5000, &buffers,
                  [](uint64_t key, data_size_t i) {
                    return UnweightedRankEntry{key, static_cast<uint32_t>(i)};
                  },
                  team),
              nullptr);
  }
}

TEST(BinaryRankingMetricsRadix, ConcurrentEvalOnConstMetricIsThreadSafe) {
  const data_size_t n = 20000;
  std::mt19937_64 rng(202608);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> scores_a(n);
  std::vector<double> scores_b(n);
  std::vector<label_t> labels(n);
  for (data_size_t i = 0; i < n; ++i) {
    scores_a[i] = dist(rng);
    scores_b[i] = dist(rng);
    labels[i] = static_cast<label_t>(rng() & 1u);
  }

  Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(labels.data(), n);
  Config config;
  AUCMetric auc(config);
  AveragePrecisionMetric ap(config);
  auc.Init(metadata, n);
  ap.Init(metadata, n);

  const double ref_auc_a = ReferenceAUC(scores_a.data(), labels.data(), nullptr, n);
  const double ref_auc_b = ReferenceAUC(scores_b.data(), labels.data(), nullptr, n);
  const double ref_ap_a = ReferenceAP(scores_a.data(), labels.data(), nullptr, n);
  const double ref_ap_b = ReferenceAP(scores_b.data(), labels.data(), nullptr, n);

  double got_auc_a = 0.0, got_auc_b = 0.0, got_ap_a = 0.0, got_ap_b = 0.0;
  std::thread t1([&]() {
    for (int iter = 0; iter < 5; ++iter) {
      got_auc_a = auc.Eval(scores_a.data(), nullptr)[0];
      got_ap_a = ap.Eval(scores_a.data(), nullptr)[0];
    }
  });
  std::thread t2([&]() {
    for (int iter = 0; iter < 5; ++iter) {
      got_auc_b = auc.Eval(scores_b.data(), nullptr)[0];
      got_ap_b = ap.Eval(scores_b.data(), nullptr)[0];
    }
  });
  t1.join();
  t2.join();

  ExpectBitIdentical(got_auc_a, ref_auc_a);
  ExpectBitIdentical(got_auc_b, ref_auc_b);
  ExpectBitIdentical(got_ap_a, ref_ap_a);
  ExpectBitIdentical(got_ap_b, ref_ap_b);
}

// Verifies Common::ParallelSort preserves the exact chunk-and-merge element
// ordering (including tie order, such as order-dependent extreme weights) across
// both underfilled serial crossover and full-team parallel sizes, and verifies
// end-to-end Eval parity across serial crossover and full-team thresholds.
TEST(BinaryRankingMetricsRadix, ParallelSortFullTeamExactOrderAndTiePreservation) {
  const int max_team = std::max(1, OMP_NUM_THREADS());
  std::mt19937_64 rng(202611);
  std::normal_distribution<double> dist(0.0, 1.0);

  // Independent non-overlapping chunk-and-merge reference (matches ParallelSort's
  // chunk boundaries and std::merge tie semantics without overlapping ranges).
  auto serial_reference = [](std::vector<data_size_t>* arr,
                             const std::vector<double>& scores,
                             int threads) {
    const size_t len = arr->size();
    const size_t kMinInnerLen = 1024;
    auto pred = [&scores](data_size_t a, data_size_t b) { return scores[a] > scores[b]; };
    if (len <= kMinInnerLen || threads <= 1) {
      std::sort(arr->begin(), arr->end(), pred);
      return;
    }
    const size_t inner_size = std::max((len + threads - 1) / threads, kMinInnerLen);
    const int num_chunks = static_cast<int>((len + inner_size - 1) / inner_size);
    for (int i = 0; i < num_chunks; ++i) {
      const size_t left = inner_size * i;
      const size_t right = std::min(left + inner_size, len);
      if (right > left) {
        std::sort(arr->begin() + left, arr->begin() + right, pred);
      }
    }
    std::vector<data_size_t> merged(len);
    for (size_t s = inner_size; s < len; s *= 2) {
      const int loop_size = static_cast<int>((len + s * 2 - 1) / (s * 2));
      for (int i = 0; i < loop_size; ++i) {
        const size_t left = i * 2 * s;
        const size_t mid = left + s;
        const size_t right = std::min(len, mid + s);
        if (mid >= right) {
          continue;
        }
        std::merge(arr->begin() + left, arr->begin() + mid,
                   arr->begin() + mid, arr->begin() + right,
                   merged.begin() + left, pred);
        std::copy(merged.begin() + left, merged.begin() + right, arr->begin() + left);
      }
    }
  };

  for (int threads : {1, std::min(4, max_team), std::min(8, max_team), max_team}) {
    ScopedOmpThreads guard(threads);
    for (data_size_t n : {0, 1, 1024, 1025, 2048, 2049, 4000, 4096, 4097, 8191, 10000, 20000, 30000}) {
      std::vector<double> scores(n);
      for (data_size_t i = 0; i < n; ++i) {
        scores[i] = (i % 7 == 0) ? 0.0 : dist(rng);
      }
      std::vector<data_size_t> idx(n);
      std::iota(idx.begin(), idx.end(), 0);
      std::vector<data_size_t> expected = idx;
      Common::ParallelSort(idx.begin(), idx.end(),
                           [&scores](data_size_t a, data_size_t b) { return scores[a] > scores[b]; });
      serial_reference(&expected, scores, threads);
      EXPECT_EQ(idx, expected) << "threads=" << threads << " n=" << n;
    }
  }

#ifdef _OPENMP
  // Adversarial order-dependent extreme-weight tie case (4,096 tied scores with
  // 2^53 weight at row 0): with >= 5 threads, ParallelSort runs its underfilled
  // serial chunk-and-merge path in 1,024-row chunks, preserving exact tie order
  // and keeping AUC = 0.5 (skip when the host exposes < 5 threads so we do not
  // exceed the default OpenMP pool on small LSan CI runners).
  if (max_team >= 5) {
    const data_size_t n = 4096;
    std::vector<double> scores(n, 0.0);
    std::vector<label_t> labels(n, 1.0f);
    std::vector<label_t> weights(n, 1.0f);
    weights[0] = static_cast<label_t>(9007199254740992.0f);  // 2^53
    for (data_size_t i = 1; i < 1024; ++i) {
      labels[i] = 0.0f;
      weights[i] = 4.0f;
    }
    ScopedOmpThreads guard(std::min(8, max_team));
    Metadata metadata;
    metadata.Init(n, -1, -1);
    metadata.SetLabel(labels.data(), n);
    metadata.SetWeights(weights.data(), n);
    Config config;
    AUCMetric auc(config);
    auc.Init(metadata, n);
    EXPECT_DOUBLE_EQ(auc.Eval(scores.data(), nullptr)[0], 0.5);
  }
#endif

  // End-to-end Eval parity across underfilled serial crossover and full-team sizes.
  {
    ScopedOmpThreads guard(max_team);
    for (data_size_t n : {4000, 10000, 16384, 30000}) {
      std::vector<double> scores(n);
      std::vector<label_t> labels(n);
      std::vector<label_t> weights(n);
      for (data_size_t i = 0; i < n; ++i) {
        scores[i] = (i % 7 == 0) ? 0.25 : dist(rng);
        labels[i] = static_cast<label_t>((i * 3) & 1);
        weights[i] = static_cast<label_t>(1 + (i % 4));
      }
      VerifyBothMetricsBitIdentical(scores, labels, nullptr);
      VerifyBothMetricsBitIdentical(scores, labels, &weights);
    }
  }
}
