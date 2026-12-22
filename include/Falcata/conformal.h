/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CONFORMAL_H_
#define FALCATA_INCLUDE_FALCATA_CONFORMAL_H_

#include <cstdint>

namespace Falcata {

/*! \brief Nonconformity score type for conformal regression. */
enum ConformalRegressionMode : int32_t {
  kConformalRegSplit = 0,          ///< |y - y_hat|
  kConformalRegNormalized = 1,     ///< |y - y_hat| / max(sigma, eps)
  kConformalRegCQR = 2,            ///< max(q_lo - y, y - q_hi)
  kConformalRegCQRNormalized = 3,  ///< max(q_lo - y, y - q_hi) / max(q_hi - q_lo, eps)
};

/*! \brief Nonconformity score type for conformal classification. */
enum ConformalClassificationMode : int32_t {
  kConformalClsLAC = 0,   ///< 1 - p(y | x)
  kConformalClsAPS = 1,   ///< Adaptive Prediction Sets (Romano et al., 2020)
  kConformalClsRAPS = 2,  ///< Regularized APS (Angelopoulos et al., 2021)
};

/*!
 * \brief Compute exponential recency weights w_i = decay^(n - 1 - i) for NexCP.
 */
void ComputeConformalExpDecayWeights(int64_t n, double decay, double* out_weights);

/*!
 * \brief Compute exact finite-sample conformal quantile(s) of nonconformity scores.
 *
 * When \p weights is nullptr, computes the ceil((1 - alpha) * (n + test_weight))-th
 * smallest score (with test_weight = 1.0 giving the standard ceil((1 - alpha) * (n + 1))
 * conformal quantile, returning +inf whenever (1 - alpha) * test_weight > alpha * n).
 * When \p weights is non-null, computes the non-exchangeable weighted conformal quantile
 * (Barber et al., 2023) with test-point weight \p test_weight placed at +inf, rescaled
 * internally for overflow safety and uniform-weight scale invariance.
 */
void ComputeConformalQuantiles(const double* scores,
                               int64_t n,
                               const double* weights,
                               double test_weight,
                               const double* alphas,
                               int32_t num_alphas,
                               double* out_quantiles);

/*!
 * \brief Compute regression nonconformity scores and optionally conformal quantiles.
 */
void CalibrateConformalRegression(int32_t mode,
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
                                  double* out_quantiles);

/*!
 * \brief Predict conformal regression intervals [lower, upper] for n_test rows.
 *
 * For CQR / CQR-r, if a negative calibrated quantile shrinks an interval past empty
 * (lower > upper), it is conservatively collapsed to the zero-width midpoint [mid, mid]
 * so lower <= upper and interval width >= 0 always hold without reducing coverage.
 */
void PredictConformalRegression(int32_t mode,
                                const double* pred_a,
                                const double* pred_b,
                                int64_t n_test,
                                double q_hat,
                                double eps,
                                int32_t num_threads,
                                double* out_lower,
                                double* out_upper);

/*!
 * \brief Prepare per-fold sorted residual and rescaled weight arrays for CV+ / Jackknife+.
 *
 * Outputs compact arrays containing only calibration rows with strictly positive weight,
 * normalized by \p out_weight_scale = max_i(w_i) (1.0 when unweighted).
 * The caller allocates:
 *   - out_fold_offsets: length num_folds + 1
 *   - out_sorted_scores: length n
 *   - out_sorted_weights: length n
 *   - out_prefix_weights: length n + num_folds (one extra leading 0.0 per fold)
 */
void PrepareConformalCVPlus(int32_t mode,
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
                            double* out_weight_scale);

/*!
 * \brief Compute Barber et al. (2021) CV+ / Jackknife+ / CQR-CV+ intervals.
 *
 * Uses O(K log^2 n) weighted-median-of-midpoints selection across K pre-sorted fold
 * arrays (with O(n) expected-time weighted quickselect fallback when K > 256, e.g. LOO).
 * Input arrays must come unmodified from PrepareConformalCVPlus().
 */
void PredictConformalCVPlus(int32_t mode,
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
                            double* out_upper);

/*!
 * \brief Calibrate conformal classification (LAC, APS, or RAPS) and compute quantiles.
 */
void CalibrateConformalClassification(int32_t mode,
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
                                      double* out_quantiles);

/*!
 * \brief Predict conformal classification sets (n_test x num_classes uint8 mask).
 *
 * Deterministic APS/RAPS includes class c iff its calibrated score <= q_hat.
 * Randomized APS/RAPS uses SplitMix64(seed, row_offset + i) matching Angelopoulos et al. (2021).
 */
void PredictConformalClassification(int32_t mode,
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
                                    uint8_t* out_sets);

/*!
 * \brief Compute marginal coverage, mean width, median width, and mean Winkler score.
 */
void ComputeConformalRegressionMetrics(const double* y_true,
                                       const double* lower,
                                       const double* upper,
                                       int64_t n,
                                       double alpha,
                                       double* out_coverage,
                                       double* out_mean_width,
                                       double* out_median_width,
                                       double* out_winkler);

/*!
 * \brief Compute marginal coverage, mean set size, singleton rate, and empty-set rate.
 */
void ComputeConformalClassificationMetrics(const int32_t* y_true,
                                           const uint8_t* pred_sets,
                                           int64_t n,
                                           int32_t num_classes,
                                           double* out_coverage,
                                           double* out_mean_set_size,
                                           double* out_singleton_rate,
                                           double* out_empty_rate);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_CONFORMAL_H_
