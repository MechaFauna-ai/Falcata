/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "../../src/metric/multiclass_metric.hpp"
#include "../../src/objective/multiclass_objective.hpp"

using Falcata::Common::Softmax;
using Falcata::Config;
using Falcata::data_size_t;
using Falcata::kEpsilon;
using Falcata::label_t;
using Falcata::Metadata;
using Falcata::MulticlassOVA;
using Falcata::MulticlassSoftmax;
using Falcata::MultiErrorMetric;
using Falcata::MultiSoftmaxLoglossMetric;
using Falcata::ObjectiveFunction;
using Falcata::score_t;

namespace {

struct ScopedOmpThreads {
  explicit ScopedOmpThreads(int threads) : prev_(OMP_NUM_THREADS()) {
    OMP_SET_NUM_THREADS(threads);
  }
  ~ScopedOmpThreads() {
    OMP_SET_NUM_THREADS(prev_);
  }
  int prev_;
};

uint32_t FloatBits(score_t x) {
  uint32_t bits = 0;
  static_assert(sizeof(score_t) == sizeof(uint32_t), "score_t must be 32-bit float");
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

uint64_t DoubleBits(double x) {
  uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

void ReferenceSoftmaxGradients(const double* score, const label_t* labels, const label_t* weights,
                               data_size_t num_data, int num_class,
                               std::vector<score_t>* out_grad, std::vector<score_t>* out_hess) {
  const double factor = static_cast<double>(num_class) / (num_class - 1.0f);
  out_grad->resize(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
  out_hess->resize(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
  std::vector<double> rec(static_cast<size_t>(num_class));
  for (data_size_t i = 0; i < num_data; ++i) {
    const int label = static_cast<int>(labels[i]);
    for (int k = 0; k < num_class; ++k) {
      const size_t idx = static_cast<size_t>(num_data) * static_cast<size_t>(k) + static_cast<size_t>(i);
      rec[k] = static_cast<double>(score[idx]);
    }
    Softmax(&rec);
    for (int k = 0; k < num_class; ++k) {
      const double p = rec[k];
      const size_t idx = static_cast<size_t>(num_data) * static_cast<size_t>(k) + static_cast<size_t>(i);
      if (weights == nullptr) {
        if (label == k) {
          (*out_grad)[idx] = static_cast<score_t>(p - 1.0f);
        } else {
          (*out_grad)[idx] = static_cast<score_t>(p);
        }
        (*out_hess)[idx] = static_cast<score_t>(factor * p * (1.0f - p));
      } else {
        if (label == k) {
          (*out_grad)[idx] = static_cast<score_t>((p - 1.0f) * weights[i]);
        } else {
          (*out_grad)[idx] = static_cast<score_t>(p * weights[i]);
        }
        (*out_hess)[idx] = static_cast<score_t>((factor * p * (1.0f - p)) * weights[i]);
      }
    }
  }
}

template <typename LossCalc>
double ReferenceMetricEvalSequential(const double* score, const label_t* labels, const label_t* weights,
                                     data_size_t num_data, int num_class,
                                     const ObjectiveFunction* objective, const Config& config) {
  int num_tree_per_iteration = num_class;
  int num_pred_per_row = num_class;
  if (objective != nullptr) {
    num_tree_per_iteration = objective->NumModelPerIteration();
    num_pred_per_row = objective->NumPredictOneRow();
  }
  double sum_weights = static_cast<double>(num_data);
  if (weights != nullptr) {
    sum_weights = 0.0;
    for (data_size_t i = 0; i < num_data; ++i) {
      sum_weights += weights[i];
    }
  }
  double sum_loss = 0.0;
  std::vector<double> raw_score(static_cast<size_t>(num_tree_per_iteration));
  std::vector<double> rec(static_cast<size_t>(num_pred_per_row));
  for (data_size_t i = 0; i < num_data; ++i) {
    if (objective != nullptr) {
      for (int k = 0; k < num_tree_per_iteration; ++k) {
        const size_t idx = static_cast<size_t>(num_data) * static_cast<size_t>(k) + static_cast<size_t>(i);
        raw_score[k] = static_cast<double>(score[idx]);
      }
      objective->ConvertOutput(raw_score.data(), rec.data());
    } else {
      for (int k = 0; k < num_tree_per_iteration; ++k) {
        const size_t idx = static_cast<size_t>(num_data) * static_cast<size_t>(k) + static_cast<size_t>(i);
        rec[k] = static_cast<double>(score[idx]);
      }
    }
    const double pt = LossCalc::LossOnPoint(labels[i], &rec, config);
    if (weights == nullptr) {
      sum_loss += pt;
    } else {
      sum_loss += pt * weights[i];
    }
  }
  return sum_loss / sum_weights;
}

void FillTestScores(std::mt19937_64* rng, data_size_t num_data, int num_class, bool extreme,
                    std::vector<double>* scores) {
  scores->resize(static_cast<size_t>(num_data) * static_cast<size_t>(num_class));
  std::uniform_real_distribution<double> dist(extreme ? -1000.0 : -10.0, extreme ? 1000.0 : 10.0);
  for (size_t idx = 0; idx < scores->size(); ++idx) {
    (*scores)[idx] = dist(*rng);
  }
  // Inject edge-case rows: all zeros, extreme +/-1e4, near-ties (0.0 vs -1e-17), and large negative spreads.
  if (num_data >= 1 && num_class >= 2) {
    for (int k = 0; k < num_class; ++k) {
      (*scores)[static_cast<size_t>(k) * static_cast<size_t>(num_data) + 0] = 0.0;
    }
  }
  if (num_data >= 2 && num_class >= 2) {
    for (int k = 0; k < num_class; ++k) {
      (*scores)[static_cast<size_t>(k) * static_cast<size_t>(num_data) + 1] = (k == 0) ? 0.0 : -1e-17;
    }
  }
  if (num_data >= 3 && num_class >= 2) {
    for (int k = 0; k < num_class; ++k) {
      (*scores)[static_cast<size_t>(k) * static_cast<size_t>(num_data) + 2] = (k == num_class - 1) ? 1e4 : -1e4;
    }
  }
  if (num_data >= 4 && num_class >= 2) {
    for (int k = 0; k < num_class; ++k) {
      (*scores)[static_cast<size_t>(k) * static_cast<size_t>(num_data) + 3] = -500.0 - static_cast<double>(k);
    }
  }
}

void VerifyGetGradientsCase(data_size_t num_data, int num_class, bool weighted, bool extreme, int threads) {
  ScopedOmpThreads guard(threads);
  std::mt19937_64 rng(static_cast<uint64_t>(num_data) * 1000003ULL + static_cast<uint64_t>(num_class) * 31ULL
                      + (weighted ? 1ULL : 0ULL) + (extreme ? 2ULL : 0ULL));
  std::vector<double> scores;
  FillTestScores(&rng, num_data, num_class, extreme, &scores);

  std::uniform_int_distribution<int> label_dist(0, num_class - 1);
  std::vector<label_t> labels(static_cast<size_t>(num_data));
  for (data_size_t i = 0; i < num_data; ++i) {
    labels[i] = static_cast<label_t>(label_dist(rng));
  }
  std::vector<label_t> weights;
  if (weighted) {
    std::uniform_real_distribution<float> w_dist(0.0f, 5.0f);
    weights.resize(static_cast<size_t>(num_data));
    for (data_size_t i = 0; i < num_data; ++i) {
      weights[i] = w_dist(rng);
    }
  }

  Metadata metadata;
  metadata.Init(num_data, -1, -1);
  metadata.SetLabel(labels.data(), num_data);
  if (weighted) {
    metadata.SetWeights(weights.data(), num_data);
  }

  Config config;
  config.num_class = num_class;
  MulticlassSoftmax objective(config);
  objective.Init(metadata, num_data);

  const size_t total = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
  std::vector<score_t> got_grad(total, -999.0f);
  std::vector<score_t> got_hess(total, -999.0f);
  objective.GetGradients(scores.data(), got_grad.data(), got_hess.data());

  std::vector<score_t> ref_grad;
  std::vector<score_t> ref_hess;
  ReferenceSoftmaxGradients(scores.data(), labels.data(), weighted ? weights.data() : nullptr,
                            num_data, num_class, &ref_grad, &ref_hess);

  ASSERT_EQ(got_grad.size(), ref_grad.size());
  ASSERT_EQ(got_hess.size(), ref_hess.size());
  for (size_t idx = 0; idx < total; ++idx) {
    ASSERT_EQ(FloatBits(got_grad[idx]), FloatBits(ref_grad[idx]))
        << "grad mismatch at idx=" << idx << " n=" << num_data << " K=" << num_class
        << " weighted=" << weighted << " extreme=" << extreme;
    ASSERT_EQ(FloatBits(got_hess[idx]), FloatBits(ref_hess[idx]))
        << "hess mismatch at idx=" << idx << " n=" << num_data << " K=" << num_class
        << " weighted=" << weighted << " extreme=" << extreme;
  }
}

void VerifyMetricsCase(data_size_t num_data, int num_class, bool weighted, bool extreme, int top_k) {
  std::mt19937_64 rng(static_cast<uint64_t>(num_data) * 999983ULL + static_cast<uint64_t>(num_class) * 131ULL
                      + (weighted ? 7ULL : 0ULL) + (extreme ? 17ULL : 0ULL) + static_cast<uint64_t>(top_k));
  std::vector<double> scores;
  FillTestScores(&rng, num_data, num_class, extreme, &scores);

  std::uniform_int_distribution<int> label_dist(0, num_class - 1);
  std::vector<label_t> labels(static_cast<size_t>(num_data));
  for (data_size_t i = 0; i < num_data; ++i) {
    labels[i] = static_cast<label_t>(label_dist(rng));
  }
  std::vector<label_t> weights;
  if (weighted) {
    std::uniform_real_distribution<float> w_dist(0.1f, 5.0f);
    weights.resize(static_cast<size_t>(num_data));
    for (data_size_t i = 0; i < num_data; ++i) {
      weights[i] = w_dist(rng);
    }
  }

  Metadata metadata;
  metadata.Init(num_data, -1, -1);
  metadata.SetLabel(labels.data(), num_data);
  if (weighted) {
    metadata.SetWeights(weights.data(), num_data);
  }

  Config config;
  config.num_class = num_class;
  config.multi_error_top_k = top_k;
  MulticlassSoftmax softmax_obj(config);
  softmax_obj.Init(metadata, num_data);
  MulticlassOVA ova_obj(config);
  ova_obj.Init(metadata, num_data);

  MultiSoftmaxLoglossMetric logloss_metric(config);
  logloss_metric.Init(metadata, num_data);
  MultiErrorMetric error_metric(config);
  error_metric.Init(metadata, num_data);

  // Build valid probability scores for objective == nullptr path.
  std::vector<double> prob_scores(scores.size());
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);
  for (size_t idx = 0; idx < prob_scores.size(); ++idx) {
    prob_scores[idx] = prob_dist(rng);
  }
  if (num_data >= 1) {
    for (int k = 0; k < num_class; ++k) {
      prob_scores[static_cast<size_t>(k) * static_cast<size_t>(num_data)] = 0.0;
    }
  }

  const label_t* w_ptr = weighted ? weights.data() : nullptr;

  // Single-threaded: 100% bit-identical to sequential reference across softmax, OVA, and nullptr objectives.
  {
    ScopedOmpThreads guard(1);
    const double ref_ll_sm = ReferenceMetricEvalSequential<MultiSoftmaxLoglossMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &softmax_obj, config);
    const double got_ll_sm = logloss_metric.Eval(scores.data(), &softmax_obj)[0];
    EXPECT_EQ(DoubleBits(got_ll_sm), DoubleBits(ref_ll_sm))
        << "logloss(softmax) n=" << num_data << " K=" << num_class << " w=" << weighted << " ext=" << extreme;

    const double ref_err_sm = ReferenceMetricEvalSequential<MultiErrorMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &softmax_obj, config);
    const double got_err_sm = error_metric.Eval(scores.data(), &softmax_obj)[0];
    EXPECT_EQ(DoubleBits(got_err_sm), DoubleBits(ref_err_sm))
        << "error(softmax) n=" << num_data << " K=" << num_class << " w=" << weighted << " ext=" << extreme;

    const double ref_ll_ova = ReferenceMetricEvalSequential<MultiSoftmaxLoglossMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &ova_obj, config);
    const double got_ll_ova = logloss_metric.Eval(scores.data(), &ova_obj)[0];
    EXPECT_EQ(DoubleBits(got_ll_ova), DoubleBits(ref_ll_ova))
        << "logloss(ova) n=" << num_data << " K=" << num_class << " w=" << weighted;

    const double ref_err_ova = ReferenceMetricEvalSequential<MultiErrorMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &ova_obj, config);
    const double got_err_ova = error_metric.Eval(scores.data(), &ova_obj)[0];
    EXPECT_EQ(DoubleBits(got_err_ova), DoubleBits(ref_err_ova))
        << "error(ova) n=" << num_data << " K=" << num_class << " w=" << weighted;

    const double ref_ll_null = ReferenceMetricEvalSequential<MultiSoftmaxLoglossMetric>(
        prob_scores.data(), labels.data(), w_ptr, num_data, num_class, nullptr, config);
    const double got_ll_null = logloss_metric.Eval(prob_scores.data(), nullptr)[0];
    EXPECT_EQ(DoubleBits(got_ll_null), DoubleBits(ref_ll_null))
        << "logloss(null) n=" << num_data << " K=" << num_class << " w=" << weighted;

    const double ref_err_null = ReferenceMetricEvalSequential<MultiErrorMetric>(
        prob_scores.data(), labels.data(), w_ptr, num_data, num_class, nullptr, config);
    const double got_err_null = error_metric.Eval(prob_scores.data(), nullptr)[0];
    EXPECT_EQ(DoubleBits(got_err_null), DoubleBits(ref_err_null))
        << "error(null) n=" << num_data << " K=" << num_class << " w=" << weighted;
  }

  // Multi-threaded: deterministic across repeated calls and matches sequential sum within FP tolerance.
  {
    ScopedOmpThreads guard(4);
    const double got_ll_a = logloss_metric.Eval(scores.data(), &softmax_obj)[0];
    const double got_ll_b = logloss_metric.Eval(scores.data(), &softmax_obj)[0];
    EXPECT_EQ(DoubleBits(got_ll_a), DoubleBits(got_ll_b));
    const double ref_ll_sm = ReferenceMetricEvalSequential<MultiSoftmaxLoglossMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &softmax_obj, config);
    EXPECT_NEAR(got_ll_a, ref_ll_sm, 1e-12 * std::fabs(ref_ll_sm) + 1e-15);

    const double got_err_a = error_metric.Eval(scores.data(), &softmax_obj)[0];
    const double got_err_b = error_metric.Eval(scores.data(), &softmax_obj)[0];
    EXPECT_EQ(DoubleBits(got_err_a), DoubleBits(got_err_b));
    const double ref_err_sm = ReferenceMetricEvalSequential<MultiErrorMetric>(
        scores.data(), labels.data(), w_ptr, num_data, num_class, &softmax_obj, config);
    if (!weighted) {
      EXPECT_EQ(DoubleBits(got_err_a), DoubleBits(ref_err_sm));
    } else {
      EXPECT_NEAR(got_err_a, ref_err_sm, 1e-12 * std::fabs(ref_err_sm) + 1e-15);
    }
  }
}

}  // namespace

TEST(MulticlassSoftmaxTiling, GetGradientsBitIdenticalAcrossShapesAndWeights) {
  for (int num_class : {3, 10, 50, 64, 100, 150, 250}) {
    for (data_size_t num_data : {1, 7, 63, 64, 65, 257}) {
      for (bool weighted : {false, true}) {
        VerifyGetGradientsCase(num_data, num_class, weighted, false, 4);
      }
    }
  }
  // Larger row count covering multiple OpenMP tiles per thread and extreme logits.
  for (int num_class : {3, 10, 50, 150}) {
    for (bool weighted : {false, true}) {
      VerifyGetGradientsCase(10000, num_class, weighted, true, 4);
    }
  }
  // Large-K fallback path (num_class > 4096).
  VerifyGetGradientsCase(9, 4100, false, false, 2);
  VerifyGetGradientsCase(9, 4100, true, true, 2);
}

TEST(MulticlassSoftmaxTiling, MetricsBitIdenticalAcrossShapesObjectivesAndWeights) {
  for (int num_class : {3, 10, 50, 150}) {
    for (data_size_t num_data : {1, 7, 63, 64, 65}) {
      for (bool weighted : {false, true}) {
        VerifyMetricsCase(num_data, num_class, weighted, false, 1);
      }
    }
  }
  // Larger row count + extreme logits + top_k=3.
  for (int num_class : {3, 10, 50, 150}) {
    VerifyMetricsCase(10000, num_class, false, true, 1);
    VerifyMetricsCase(10000, num_class, true, true, std::min(3, num_class));
  }
}

TEST(MulticlassSoftmaxTiling, SoftmaxUnderflowTieMatchesOriginalMultiError) {
  // exp(0.0) == exp(-1e-17) == 1.0 in FP64 softmax, so MultiErrorMetric must see a tie (error == 1.0).
  const data_size_t num_data = 65;
  const int num_class = 10;
  std::vector<double> scores(static_cast<size_t>(num_data) * static_cast<size_t>(num_class), -1e-17);
  std::vector<label_t> labels(static_cast<size_t>(num_data), 0.0f);
  for (data_size_t i = 0; i < num_data; ++i) {
    scores[static_cast<size_t>(i)] = 0.0;
  }
  Metadata metadata;
  metadata.Init(num_data, -1, -1);
  metadata.SetLabel(labels.data(), num_data);

  Config config;
  config.num_class = num_class;
  config.multi_error_top_k = 1;
  MulticlassSoftmax softmax_obj(config);
  softmax_obj.Init(metadata, num_data);
  MultiErrorMetric error_metric(config);
  error_metric.Init(metadata, num_data);

  EXPECT_EQ(DoubleBits(error_metric.Eval(scores.data(), &softmax_obj)[0]), DoubleBits(1.0));
}

TEST(MulticlassSoftmaxTiling, MultiErrorNearTieAndSubnormalFallbackBitIdentical) {
  // Construct rows exercising:
  //  - Row 0: near-tie where e_k < e_true within ~2e-16 so e_k / wsum rounds equal to e_true / wsum
  //  - Row 1: deep underflow where e_true == 0.0 and another class also underflows to 0.0
  //  - Row 2: subnormal e_true (~1e-310)
  const data_size_t num_data = 4;
  const int num_class = 5;
  std::vector<double> scores(static_cast<size_t>(num_data) * static_cast<size_t>(num_class), -10.0);
  std::vector<label_t> labels = {0.0f, 0.0f, 0.0f, 1.0f};
  auto set = [&](data_size_t i, int k, double v) {
    scores[static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i)] = v;
  };
  // Row 0: wmax = 0.0 (class 0), class 1 has score = -2.2e-16 -> exp(0) = 1.0, exp(-2.2e-16) < 1.0,
  // and class 2..4 make wsum ~ 1.9 so division rounds to tie or near-tie.
  set(0, 0, 0.0);
  set(0, 1, -2.220446049250313e-16);
  set(0, 2, -0.10536051565782628);
  // Row 1: true class 0 and class 1 both deeply negative -> exp == 0.0.
  set(1, 0, -1000.0);
  set(1, 1, -2000.0);
  set(1, 2, 0.0);
  // Row 2: true class 0 has exp(-710) (subnormal ~2.2e-309).
  set(2, 0, -710.0);
  set(2, 1, -710.5);
  set(2, 2, 0.0);
  // Row 3: NaN in non-true class.
  set(3, 0, 0.0);
  set(3, 1, 1.0);
  set(3, 2, std::numeric_limits<double>::quiet_NaN());

  Metadata metadata;
  metadata.Init(num_data, -1, -1);
  metadata.SetLabel(labels.data(), num_data);
  Config config;
  config.num_class = num_class;
  config.multi_error_top_k = 1;
  MulticlassSoftmax softmax_obj(config);
  softmax_obj.Init(metadata, num_data);
  MultiErrorMetric error_metric(config);
  error_metric.Init(metadata, num_data);
  MultiSoftmaxLoglossMetric logloss_metric(config);
  logloss_metric.Init(metadata, num_data);

  ScopedOmpThreads guard(1);
  const double ref_err = ReferenceMetricEvalSequential<MultiErrorMetric>(
      scores.data(), labels.data(), nullptr, num_data, num_class, &softmax_obj, config);
  const double got_err = error_metric.Eval(scores.data(), &softmax_obj)[0];
  EXPECT_EQ(DoubleBits(got_err), DoubleBits(ref_err));

  // Also check GetGradients on these exact edge rows (ignoring NaN payload bits, checking finiteness/exactness).
  std::vector<score_t> got_g(scores.size()), got_h(scores.size());
  std::vector<score_t> ref_g, ref_h;
  softmax_obj.GetGradients(scores.data(), got_g.data(), got_h.data());
  ReferenceSoftmaxGradients(scores.data(), labels.data(), nullptr, num_data, num_class, &ref_g, &ref_h);
  for (size_t idx = 0; idx < scores.size(); ++idx) {
    if (std::isnan(ref_g[idx])) {
      EXPECT_TRUE(std::isnan(got_g[idx]));
    } else {
      EXPECT_EQ(FloatBits(got_g[idx]), FloatBits(ref_g[idx]));
    }
    if (std::isnan(ref_h[idx])) {
      EXPECT_TRUE(std::isnan(got_h[idx]));
    } else {
      EXPECT_EQ(FloatBits(got_h[idx]), FloatBits(ref_h[idx]));
    }
  }
}
