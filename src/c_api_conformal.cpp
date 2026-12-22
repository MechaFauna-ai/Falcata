/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/conformal.h>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;

int FLC_ConformalExpDecayWeights(int64_t n, double decay, double* out_weights) {
  API_BEGIN();
  Falcata::ComputeConformalExpDecayWeights(n, decay, out_weights);
  API_END();
}

int FLC_ConformalQuantile(const double* scores,
                          int64_t n,
                          const double* weights,
                          double test_weight,
                          const double* alphas,
                          int32_t num_alphas,
                          double* out_quantiles) {
  API_BEGIN();
  Falcata::ComputeConformalQuantiles(scores, n, weights, test_weight, alphas, num_alphas, out_quantiles);
  API_END();
}

int FLC_ConformalRegressionCalibrate(int32_t mode,
                                     const double* y_cal,
                                     const double* pred_a,
                                     const double* pred_b,
                                     int64_t n,
                                     double eps,
                                     const double* weights,
                                     double test_weight,
                                     const double* alphas,
                                     int32_t num_alphas,
                                     double* out_scores,
                                     double* out_quantiles) {
  API_BEGIN();
  Falcata::CalibrateConformalRegression(mode, y_cal, pred_a, pred_b, n, eps, weights, test_weight,
                                        alphas, num_alphas, out_scores, out_quantiles);
  API_END();
}

int FLC_ConformalRegressionPredict(int32_t mode,
                                   const double* pred_a,
                                   const double* pred_b,
                                   int64_t n_test,
                                   double q_hat,
                                   double eps,
                                   int32_t num_threads,
                                   double* out_lower,
                                   double* out_upper) {
  API_BEGIN();
  Falcata::PredictConformalRegression(mode, pred_a, pred_b, n_test, q_hat, eps, num_threads,
                                      out_lower, out_upper);
  API_END();
}

int FLC_ConformalCVPlusPrepare(int32_t mode,
                               const double* y_cal,
                               const double* oof_a,
                               const double* oof_b,
                               const int32_t* fold_ids,
                               int64_t n,
                               int32_t num_folds,
                               double eps,
                               const double* weights,
                               int64_t* out_fold_offsets,
                               double* out_sorted_scores,
                               double* out_sorted_weights,
                               double* out_prefix_weights,
                               double* out_total_cal_weight,
                               double* out_weight_scale) {
  API_BEGIN();
  Falcata::PrepareConformalCVPlus(mode, y_cal, oof_a, oof_b, fold_ids, n, num_folds, eps, weights,
                                  out_fold_offsets, out_sorted_scores, out_sorted_weights,
                                  out_prefix_weights, out_total_cal_weight, out_weight_scale);
  API_END();
}

int FLC_ConformalCVPlusPredict(int32_t mode,
                               const int64_t* fold_offsets,
                               const double* sorted_scores,
                               const double* sorted_weights,
                               const double* prefix_weights,
                               int64_t num_scores,
                               double total_cal_weight,
                               double weight_scale,
                               int32_t num_folds,
                               double test_weight,
                               double alpha,
                               double eps,
                               const double* fold_pred_a,
                               const double* fold_pred_b,
                               int64_t n_test,
                               int32_t num_threads,
                               double* out_lower,
                               double* out_upper) {
  API_BEGIN();
  Falcata::PredictConformalCVPlus(mode, fold_offsets, sorted_scores, sorted_weights, prefix_weights,
                                  num_scores, total_cal_weight, weight_scale, num_folds, test_weight,
                                  alpha, eps, fold_pred_a, fold_pred_b, n_test, num_threads,
                                  out_lower, out_upper);
  API_END();
}

int FLC_ConformalClassifyCalibrate(int32_t mode,
                                   const double* probs_cal,
                                   const int32_t* y_cal,
                                   int64_t n,
                                   int32_t num_classes,
                                   double lambda_reg,
                                   int32_t k_reg,
                                   int32_t randomized,
                                   uint64_t seed,
                                   const double* weights,
                                   double test_weight,
                                   const double* alphas,
                                   int32_t num_alphas,
                                   int32_t num_threads,
                                   double* out_scores,
                                   double* out_quantiles) {
  API_BEGIN();
  Falcata::CalibrateConformalClassification(mode, probs_cal, y_cal, n, num_classes, lambda_reg, k_reg,
                                            randomized, seed, weights, test_weight, alphas, num_alphas,
                                            num_threads, out_scores, out_quantiles);
  API_END();
}

int FLC_ConformalClassifyPredict(int32_t mode,
                                 const double* probs_test,
                                 int64_t n_test,
                                 int32_t num_classes,
                                 double q_hat,
                                 double lambda_reg,
                                 int32_t k_reg,
                                 int32_t randomized,
                                 int32_t allow_empty_sets,
                                 uint64_t seed,
                                 uint64_t row_offset,
                                 int32_t num_threads,
                                 uint8_t* out_sets) {
  API_BEGIN();
  Falcata::PredictConformalClassification(mode, probs_test, n_test, num_classes, q_hat, lambda_reg,
                                          k_reg, randomized, allow_empty_sets, seed, row_offset,
                                          num_threads, out_sets);
  API_END();
}

int FLC_ConformalRegressionMetrics(const double* y_true,
                                   const double* lower,
                                   const double* upper,
                                   int64_t n,
                                   double alpha,
                                   double* out_coverage,
                                   double* out_mean_width,
                                   double* out_median_width,
                                   double* out_winkler) {
  API_BEGIN();
  Falcata::ComputeConformalRegressionMetrics(y_true, lower, upper, n, alpha, out_coverage,
                                             out_mean_width, out_median_width, out_winkler);
  API_END();
}

int FLC_ConformalClassificationMetrics(const int32_t* y_true,
                                       const uint8_t* pred_sets,
                                       int64_t n,
                                       int32_t num_classes,
                                       double* out_coverage,
                                       double* out_mean_set_size,
                                       double* out_singleton_rate,
                                       double* out_empty_rate) {
  API_BEGIN();
  Falcata::ComputeConformalClassificationMetrics(y_true, pred_sets, n, num_classes, out_coverage,
                                                 out_mean_set_size, out_singleton_rate, out_empty_rate);
  API_END();
}
