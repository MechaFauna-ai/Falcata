/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace Falcata {

namespace detail {

inline int EffectiveSelectorThreads(int num_threads) {
  return (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
}

/*!
 * \brief Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}
 *        (Duchi et al., ICML 2008).
 */
inline void ProjectSimplex(std::vector<double>* w) {
  const int m = static_cast<int>(w->size());
  if (m <= 0) {
    return;
  }
  if (m == 1) {
    (*w)[0] = 1.0;
    return;
  }
  std::vector<double> u(*w);
  std::sort(u.begin(), u.end(), [](double a, double b) { return a > b; });
  double cssv = 0.0;
  int rho = -1;
  for (int i = 0; i < m; ++i) {
    cssv += u[static_cast<size_t>(i)];
    const double t = (cssv - 1.0) / static_cast<double>(i + 1);
    if (u[static_cast<size_t>(i)] - t > 0.0) {
      rho = i;
    }
  }
  double theta = 0.0;
  if (rho >= 0) {
    double sum_rho = 0.0;
    for (int i = 0; i <= rho; ++i) {
      sum_rho += u[static_cast<size_t>(i)];
    }
    theta = (sum_rho - 1.0) / static_cast<double>(rho + 1);
  }
  for (int i = 0; i < m; ++i) {
    (*w)[static_cast<size_t>(i)] = std::max(0.0, (*w)[static_cast<size_t>(i)] - theta);
  }
}

inline double ComputeBinaryLoglossRaw(const double* scores,
                                      const double* y,
                                      const double* sample_weight,
                                      int64_t n) {
  double sum_loss = 0.0;
  double sum_w = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
    const double z = scores[i];
    const double softplus = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
    sum_loss += wi * (softplus - yi * z);
    sum_w += wi;
  }
  return (sum_w > 0.0) ? (sum_loss / sum_w) : 0.0;
}

inline double ComputeMSEScore(const double* scores,
                              const double* y,
                              const double* sample_weight,
                              int64_t n) {
  double sum_sq = 0.0;
  double sum_w = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    const double diff = scores[i] - y[i];
    sum_sq += wi * diff * diff;
    sum_w += wi;
  }
  return (sum_w > 0.0) ? (sum_sq / sum_w) : 0.0;
}

/*!
 * \brief Exact tie-aware weighted ROC-AUC (returns 1.0 - AUC as a minimization loss).
 */
inline double ComputeNegROCAUC(const double* scores,
                               const double* y,
                               const double* sample_weight,
                               int64_t n,
                               std::vector<int64_t>* order_buf) {
  order_buf->resize(static_cast<size_t>(n));
  std::iota(order_buf->begin(), order_buf->end(), 0);
  std::sort(order_buf->begin(), order_buf->end(), [scores](int64_t a, int64_t b) {
    return scores[a] > scores[b];
  });
  double total_pos = 0.0;
  double total_neg = 0.0;
  double tp = 0.0;
  double auc_num = 0.0;
  int64_t i = 0;
  while (i < n) {
    int64_t j = i;
    const double cur_s = scores[(*order_buf)[static_cast<size_t>(i)]];
    double group_pos = 0.0;
    double group_neg = 0.0;
    while (j < n && scores[(*order_buf)[static_cast<size_t>(j)]] == cur_s) {
      const int64_t idx = (*order_buf)[static_cast<size_t>(j)];
      const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
      if (y[idx] > 0.0) {
        group_pos += wi;
      } else {
        group_neg += wi;
      }
      ++j;
    }
    auc_num += group_neg * (tp + 0.5 * group_pos);
    tp += group_pos;
    total_pos += group_pos;
    total_neg += group_neg;
    i = j;
  }
  if (total_pos <= 0.0 || total_neg <= 0.0) {
    return 0.5;
  }
  const double auc = auc_num / (total_pos * total_neg);
  return 1.0 - auc;
}

/*!
 * \brief Exact tie-aware weighted Average Precision / PR-AUC (returns 1.0 - AP as a minimization loss).
 */
inline double ComputeNegPRAUC(const double* scores,
                              const double* y,
                              const double* sample_weight,
                              int64_t n,
                              std::vector<int64_t>* order_buf) {
  double total_pos = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    if (!std::isfinite(scores[i])) {
      Log::Fatal("ComputeNegPRAUC: scores[%" PRId64 "] must be finite, got %g", i, scores[i]);
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("ComputeNegPRAUC: sample_weight[%" PRId64 "] must be finite and >= 0, got %g", i, wi);
    }
    if (y[i] > 0.0) {
      total_pos += wi;
    }
  }
  if (total_pos <= 0.0) {
    return 1.0;
  }
  order_buf->resize(static_cast<size_t>(n));
  std::iota(order_buf->begin(), order_buf->end(), 0);
  std::sort(order_buf->begin(), order_buf->end(), [scores](int64_t a, int64_t b) {
    return scores[a] > scores[b];
  });
  double tp = 0.0;
  double fp = 0.0;
  double ap = 0.0;
  int64_t i = 0;
  while (i < n) {
    int64_t j = i;
    const double cur_s = scores[(*order_buf)[static_cast<size_t>(i)]];
    double group_pos = 0.0;
    double group_neg = 0.0;
    while (j < n && scores[(*order_buf)[static_cast<size_t>(j)]] == cur_s) {
      const int64_t idx = (*order_buf)[static_cast<size_t>(j)];
      const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
      if (y[idx] > 0.0) {
        group_pos += wi;
      } else {
        group_neg += wi;
      }
      ++j;
    }
    tp += group_pos;
    fp += group_neg;
    if (group_pos > 0.0 && (tp + fp) > 0.0) {
      ap += (group_pos / total_pos) * (tp / (tp + fp));
    }
    i = j;
  }
  return 1.0 - ap;
}

}  // namespace detail

/*!
 * \brief Fit Non-Negative Ridge Regression natively in C++:
 *        min_{w >= 0, b} (1 / (2W)) sum_i w_i (X_i . w + b - y_i)^2 + (alpha / 2) ||w||_2^2
 *        with optional simplex constraint (sum(w) == 1, w >= 0).
 *
 * Uses an exact OpenMP-parallelized M x M Gram matrix reduction followed by cyclic coordinate
 * descent (unconstrained non-negative) or FISTA with Duchi simplex projection (simplex).
 */
inline void FitNonNegativeRidge(const double* X,
                                const double* y,
                                const double* sample_weight,
                                int64_t n_rows,
                                int n_models,
                                double alpha,
                                bool fit_intercept,
                                bool simplex,
                                int max_iter,
                                double tol,
                                int num_threads,
                                double* out_weights,
                                double* out_intercept) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) {
    Log::Fatal("FLC_FitNonNegativeRidge: n_rows (%" PRId64 ") must be > 0", n_rows);
  }
  if (n_models <= 0) {
    Log::Fatal("FLC_FitNonNegativeRidge: n_models (%d) must be > 0", n_models);
  }
  if (!std::isfinite(alpha) || alpha < 0.0) {
    Log::Fatal("FLC_FitNonNegativeRidge: alpha (%g) must be finite and >= 0", alpha);
  }
  if (max_iter <= 0) {
    max_iter = 2000;
  }
  if (!(tol > 0.0)) {
    tol = 1e-10;
  }

  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const size_t M = static_cast<size_t>(n_models);

  // 1. Validate inputs and compute total weight + weighted means (for exact intercept centering).
  double sum_w = 0.0;
  double y_mean = 0.0;
  std::vector<double> x_mean(M, 0.0);

  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_FitNonNegativeRidge: sample_weight[%" PRId64 "] must be finite and >= 0", i);
    }
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_FitNonNegativeRidge: y[%" PRId64 "] must be finite", i);
    }
    const double* row = X + static_cast<size_t>(i) * M;
    for (size_t j = 0; j < M; ++j) {
      if (!std::isfinite(row[j])) {
        Log::Fatal("FLC_FitNonNegativeRidge: X[%" PRId64 ", %zu] must be finite", i, j);
      }
    }
    sum_w += wi;
  }
  if (!(sum_w > 0.0)) {
    Log::Fatal("FLC_FitNonNegativeRidge: sum of sample weights must be > 0");
  }
  const double inv_w = 1.0 / sum_w;

  if (fit_intercept) {
    std::vector<double> t_y(static_cast<size_t>(nthreads), 0.0);
    std::vector<std::vector<double>> t_x(static_cast<size_t>(nthreads), std::vector<double>(M, 0.0));
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      double ly = 0.0;
      double* lx = t_x[static_cast<size_t>(tid)].data();
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) {
          continue;
        }
        ly += wi * y[i];
        const double* row = X + static_cast<size_t>(i) * M;
        for (size_t j = 0; j < M; ++j) {
          lx[j] += wi * row[j];
        }
      }
      t_y[static_cast<size_t>(tid)] = ly;
    }
    for (int t = 0; t < nthreads; ++t) {
      y_mean += t_y[static_cast<size_t>(t)];
      for (size_t j = 0; j < M; ++j) {
        x_mean[j] += t_x[static_cast<size_t>(t)][j];
      }
    }
    y_mean *= inv_w;
    for (size_t j = 0; j < M; ++j) {
      x_mean[j] *= inv_w;
    }
  }

  // 2. Compute M x M Gram matrix G = (1/W) X_c^T D X_c and RHS c = (1/W) X_c^T D y_c.
  std::vector<std::vector<double>> t_G(static_cast<size_t>(nthreads), std::vector<double>(M * M, 0.0));
  std::vector<std::vector<double>> t_c(static_cast<size_t>(nthreads), std::vector<double>(M, 0.0));
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    double* lG = t_G[static_cast<size_t>(tid)].data();
    double* lc = t_c[static_cast<size_t>(tid)].data();
    std::vector<double> xc(M);
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) {
        continue;
      }
      const double* row = X + static_cast<size_t>(i) * M;
      const double yc = y[i] - y_mean;
      for (size_t j = 0; j < M; ++j) {
        xc[j] = row[j] - x_mean[j];
      }
      for (size_t j = 0; j < M; ++j) {
        const double w_xj = wi * xc[j];
        lc[j] += w_xj * yc;
        double* Gj = lG + j * M;
        for (size_t k = j; k < M; ++k) {
          Gj[k] += w_xj * xc[k];
        }
      }
    }
  }

  std::vector<double> G(M * M, 0.0);
  std::vector<double> c(M, 0.0);
  for (int t = 0; t < nthreads; ++t) {
    const double* lG = t_G[static_cast<size_t>(t)].data();
    const double* lc = t_c[static_cast<size_t>(t)].data();
    for (size_t j = 0; j < M; ++j) {
      c[j] += lc[j];
      for (size_t k = j; k < M; ++k) {
        G[j * M + k] += lG[j * M + k];
      }
    }
  }
  for (size_t j = 0; j < M; ++j) {
    c[j] *= inv_w;
    for (size_t k = j; k < M; ++k) {
      const double val = G[j * M + k] * inv_w;
      G[j * M + k] = val;
      G[k * M + j] = val;
    }
    G[j * M + j] += alpha;
  }

  std::vector<double> w(M, simplex ? (1.0 / static_cast<double>(M)) : 0.0);

  if (!simplex) {
    // 3a. Exact cyclic coordinate descent on min_{w >= 0} 0.5 w^T G w - c^T w.
    std::vector<double> r(M);
    for (size_t j = 0; j < M; ++j) {
      r[j] = -c[j];
    }
    for (int it = 0; it < max_iter; ++it) {
      double max_delta = 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double diag = G[j * M + j];
        if (!(diag > 1e-15)) {
          continue;
        }
        const double w_old = w[j];
        const double w_new = std::max(0.0, w_old - r[j] / diag);
        const double delta = w_new - w_old;
        if (delta != 0.0) {
          w[j] = w_new;
          const double* Gj = G.data() + j * M;
          for (size_t k = 0; k < M; ++k) {
            r[k] += delta * Gj[k];
          }
          max_delta = std::max(max_delta, std::fabs(delta));
        }
      }
      if (max_delta <= tol) {
        break;
      }
    }
  } else {
    // 3b. FISTA on simplex {w >= 0, sum(w) = 1} with a guaranteed upper bound on lambda_max(G):
    // both the Frobenius norm and Gershgorin max absolute row sum upper-bound lambda_max(G) for any
    // symmetric PSD matrix, avoiding power-iteration seed orthogonality issues.
    double frob2 = 0.0;
    double max_row_sum = 0.0;
    for (size_t j = 0; j < M; ++j) {
      double row_sum = 0.0;
      const double* Gj = G.data() + j * M;
      for (size_t k = 0; k < M; ++k) {
        const double v_jk = Gj[k];
        frob2 += v_jk * v_jk;
        row_sum += std::fabs(v_jk);
      }
      max_row_sum = std::max(max_row_sum, row_sum);
    }
    const double L = std::min(std::sqrt(frob2), max_row_sum);
    const double step = 1.0 / std::max(L, 1e-12);
    std::vector<double> y_acc = w;
    std::vector<double> w_next(M);
    double t_k = 1.0;
    for (int it = 0; it < max_iter; ++it) {
      for (size_t j = 0; j < M; ++j) {
        double grad_j = -c[j];
        const double* Gj = G.data() + j * M;
        for (size_t k = 0; k < M; ++k) {
          grad_j += Gj[k] * y_acc[k];
        }
        w_next[j] = y_acc[j] - step * grad_j;
      }
      detail::ProjectSimplex(&w_next);
      double max_delta = 0.0;
      double restart_dot = 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double d = w_next[j] - w[j];
        max_delta = std::max(max_delta, std::fabs(d));
        restart_dot += (y_acc[j] - w_next[j]) * d;
      }
      if (restart_dot > 0.0) {
        // O'Donoghue-Candes adaptive gradient restart for monotone FISTA convergence.
        t_k = 1.0;
        y_acc = w_next;
      } else {
        const double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_k * t_k));
        const double beta = (t_k - 1.0) / t_next;
        for (size_t j = 0; j < M; ++j) {
          y_acc[j] = w_next[j] + beta * (w_next[j] - w[j]);
        }
        t_k = t_next;
      }
      w.swap(w_next);
      if (max_delta <= tol) {
        break;
      }
    }
  }

  // Zero numerical dust and re-normalize simplex if requested.
  double w_sum = 0.0;
  for (size_t j = 0; j < M; ++j) {
    if (w[j] < 1e-12) {
      w[j] = 0.0;
    }
    w_sum += w[j];
  }
  if (simplex && w_sum > 0.0) {
    for (size_t j = 0; j < M; ++j) {
      w[j] /= w_sum;
    }
  }

  double intercept = 0.0;
  if (fit_intercept) {
    double xw = 0.0;
    for (size_t j = 0; j < M; ++j) {
      xw += x_mean[j] * w[j];
    }
    intercept = y_mean - xw;
  }

  for (size_t j = 0; j < M; ++j) {
    out_weights[j] = w[j];
  }
  if (out_intercept != nullptr) {
    *out_intercept = intercept;
  }
}

/*!
 * \brief Fit Non-Negative L2-Regularized Logistic Regression on raw-margin OOF predictions:
 *        min_{w >= 0, b} (1/W) sum_i w_i [softplus(z_i) - y_i z_i] + (alpha/2) ||w||_2^2
 *        where z_i = X_i . w + b, with optional simplex constraint (sum(w) == 1, w >= 0).
 *
 * Uses 2nd-order Projected Newton (OpenMP exact IRLS Hessian + cyclic coordinate descent or
 * Schur-complement adaptive-restart FISTA subproblem + Armijo backtracking).
 */
inline void FitNonNegativeLogistic(const double* X,
                                   const double* y,
                                   const double* sample_weight,
                                   int64_t n_rows,
                                   int n_models,
                                   double alpha,
                                   bool fit_intercept,
                                   bool simplex,
                                   int max_iter,
                                   double tol,
                                   int num_threads,
                                   double* out_weights,
                                   double* out_intercept) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) {
    Log::Fatal("FLC_FitNonNegativeLogistic: n_rows (%" PRId64 ") must be > 0", n_rows);
  }
  if (n_models <= 0) {
    Log::Fatal("FLC_FitNonNegativeLogistic: n_models (%d) must be > 0", n_models);
  }
  if (!std::isfinite(alpha) || alpha < 0.0) {
    Log::Fatal("FLC_FitNonNegativeLogistic: alpha (%g) must be finite and >= 0", alpha);
  }
  if (max_iter <= 0) {
    max_iter = 500;
  }
  if (!(tol > 0.0)) {
    tol = 1e-8;
  }

  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const size_t M = static_cast<size_t>(n_models);

  double sum_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_FitNonNegativeLogistic: sample_weight[%" PRId64 "] must be finite and >= 0", i);
    }
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_FitNonNegativeLogistic: y[%" PRId64 "] must be finite", i);
    }
    const double* row = X + static_cast<size_t>(i) * M;
    for (size_t j = 0; j < M; ++j) {
      if (!std::isfinite(row[j])) {
        Log::Fatal("FLC_FitNonNegativeLogistic: X[%" PRId64 ", %zu] must be finite", i, j);
      }
    }
    sum_w += wi;
  }
  if (!(sum_w > 0.0)) {
    Log::Fatal("FLC_FitNonNegativeLogistic: sum of sample weights must be > 0");
  }
  const double inv_w = 1.0 / sum_w;

  std::vector<double> w(M, 1.0 / static_cast<double>(M));
  double b = 0.0;

  const size_t D = fit_intercept ? (M + 1) : M;
  std::vector<double> t_loss(static_cast<size_t>(nthreads), 0.0);
  std::vector<std::vector<double>> t_g(static_cast<size_t>(nthreads), std::vector<double>(D, 0.0));
  std::vector<std::vector<double>> t_H(static_cast<size_t>(nthreads), std::vector<double>(D * D, 0.0));

  const auto eval_loss_only = [&](const std::vector<double>& cur_w, double cur_b) -> double {
    std::fill(t_loss.begin(), t_loss.end(), 0.0);
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      double lloss = 0.0;
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) {
          continue;
        }
        const double* row = X + static_cast<size_t>(i) * M;
        double z = cur_b;
        for (size_t j = 0; j < M; ++j) {
          z += row[j] * cur_w[j];
        }
        const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
        const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
        lloss += wi * (sp - yi * z);
      }
      t_loss[static_cast<size_t>(tid)] = lloss;
    }
    double loss = 0.0;
    for (int t = 0; t < nthreads; ++t) {
      loss += t_loss[static_cast<size_t>(t)];
    }
    loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) {
      reg += cur_w[j] * cur_w[j];
    }
    return loss + 0.5 * alpha * reg;
  };

  // Projected Newton (IRLS with exact D x D Hessian + cyclic coordinate descent / FISTA subproblem).
  // Converges to 1e-10 in ~6-15 outer iterations even with strongly collinear OOF logits.
  const int newton_iters = std::min(max_iter, 60);
  std::vector<double> g(D, 0.0);
  std::vector<double> H(D * D, 0.0);
  std::vector<double> w_target(M);
  std::vector<double> w_cand(M);

  for (int it = 0; it < newton_iters; ++it) {
    std::fill(t_loss.begin(), t_loss.end(), 0.0);
    for (int t = 0; t < nthreads; ++t) {
      std::fill(t_g[static_cast<size_t>(t)].begin(), t_g[static_cast<size_t>(t)].end(), 0.0);
      std::fill(t_H[static_cast<size_t>(t)].begin(), t_H[static_cast<size_t>(t)].end(), 0.0);
    }
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      double lloss = 0.0;
      double* lg = t_g[static_cast<size_t>(tid)].data();
      double* lH = t_H[static_cast<size_t>(tid)].data();
      std::fill(lg, lg + D, 0.0);
      std::fill(lH, lH + D * D, 0.0);
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) {
          continue;
        }
        const double* row = X + static_cast<size_t>(i) * M;
        double z = b;
        for (size_t j = 0; j < M; ++j) {
          z += row[j] * w[j];
        }
        const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
        double p = 0.0;
        double sp = 0.0;
        if (z >= 0.0) {
          const double emz = std::exp(-z);
          p = 1.0 / (1.0 + emz);
          sp = z + std::log1p(emz);
        } else {
          const double ez = std::exp(z);
          p = ez / (1.0 + ez);
          sp = std::log1p(ez);
        }
        lloss += wi * (sp - yi * z);
        const double diff = wi * (p - yi);
        const double hv = wi * std::max(1e-8, p * (1.0 - p));
        for (size_t j = 0; j < M; ++j) {
          const double xj = row[j];
          lg[j] += diff * xj;
          const double hv_xj = hv * xj;
          double* Hj = lH + j * D;
          for (size_t k = j; k < M; ++k) {
            Hj[k] += hv_xj * row[k];
          }
          if (fit_intercept) {
            Hj[M] += hv_xj;
          }
        }
        if (fit_intercept) {
          lg[M] += diff;
          lH[M * D + M] += hv;
        }
      }
      t_loss[static_cast<size_t>(tid)] = lloss;
    }

    double f_val = 0.0;
    std::fill(g.begin(), g.end(), 0.0);
    std::fill(H.begin(), H.end(), 0.0);
    for (int t = 0; t < nthreads; ++t) {
      f_val += t_loss[static_cast<size_t>(t)];
      const double* lg = t_g[static_cast<size_t>(t)].data();
      const double* lH = t_H[static_cast<size_t>(t)].data();
      for (size_t j = 0; j < D; ++j) {
        g[j] += lg[j];
        for (size_t k = j; k < D; ++k) {
          H[j * D + k] += lH[j * D + k];
        }
      }
    }
    f_val *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) {
      g[j] = g[j] * inv_w + alpha * w[j];
      reg += w[j] * w[j];
    }
    if (fit_intercept) {
      g[M] *= inv_w;
    }
    f_val += 0.5 * alpha * reg;

    // Symmetrize H and add ridge + small Levenberg-Marquardt damping for numerical stability.
    for (size_t j = 0; j < D; ++j) {
      for (size_t k = j; k < D; ++k) {
        const double val = H[j * D + k] * inv_w;
        H[j * D + k] = val;
        H[k * D + j] = val;
      }
      H[j * D + j] += (j < M ? alpha : 0.0) + 1e-10;
    }

    // Solve constrained quadratic Newton subproblem:
    // min_{d: w + d_w feasible} 0.5 d^T H d + g^T d.
    std::vector<double> d(D, 0.0);
    std::vector<double> r = g;  // r = H d + g
    if (!simplex) {
      for (int cd = 0; cd < 200; ++cd) {
        double max_cd = 0.0;
        for (size_t j = 0; j < D; ++j) {
          const double diag = H[j * D + j];
          const double d_old = d[j];
          double d_new = d_old - r[j] / diag;
          if (j < M && w[j] + d_new < 0.0) {
            d_new = -w[j];
          }
          const double delta = d_new - d_old;
          if (delta != 0.0) {
            d[j] = d_new;
            const double* Hj = H.data() + j * D;
            for (size_t k = 0; k < D; ++k) {
              r[k] += delta * Hj[k];
            }
            max_cd = std::max(max_cd, std::fabs(delta));
          }
        }
        if (max_cd <= 1e-12) {
          break;
        }
      }
    } else {
      // Simplex-constrained quadratic subproblem via adaptive-restart FISTA in w_target = w + d_w.
      // Eliminate d_b analytically at each step if fit_intercept: d_b = -(g_b + H_bw . d_w) / H_bb.
      std::vector<double> H_eff(M * M, 0.0);
      std::vector<double> g_eff(M, 0.0);
      const double inv_hbb = fit_intercept ? (1.0 / H[M * D + M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        g_eff[j] = g[j] - (fit_intercept ? (H[j * D + M] * inv_hbb * g[M]) : 0.0);
        for (size_t k = 0; k < M; ++k) {
          H_eff[j * M + k] = H[j * D + k] - (fit_intercept ? (H[j * D + M] * inv_hbb * H[k * D + M]) : 0.0);
        }
      }
      // Guaranteed Lipschitz upper bound on lambda_max(H_eff): min(Frobenius, Gershgorin row sum).
      double frob2 = 0.0;
      double max_row_sum = 0.0;
      for (size_t j = 0; j < M; ++j) {
        double row_sum = 0.0;
        for (size_t k = 0; k < M; ++k) {
          const double v_jk = H_eff[j * M + k];
          frob2 += v_jk * v_jk;
          row_sum += std::fabs(v_jk);
        }
        max_row_sum = std::max(max_row_sum, row_sum);
      }
      const double L = std::min(std::sqrt(frob2), max_row_sum);
      const double step_f = 1.0 / std::max(L, 1e-8);
      w_target = w;
      std::vector<double> y_acc = w;
      std::vector<double> w_next(M);
      double tk = 1.0;
      for (int fi = 0; fi < 250; ++fi) {
        for (size_t j = 0; j < M; ++j) {
          double gr = g_eff[j];
          for (size_t k = 0; k < M; ++k) {
            gr += H_eff[j * M + k] * (y_acc[k] - w[k]);
          }
          w_next[j] = y_acc[j] - step_f * gr;
        }
        detail::ProjectSimplex(&w_next);
        double max_mv = 0.0;
        double rdot = 0.0;
        for (size_t j = 0; j < M; ++j) {
          const double mv = w_next[j] - w_target[j];
          max_mv = std::max(max_mv, std::fabs(mv));
          rdot += (y_acc[j] - w_next[j]) * mv;
        }
        if (rdot > 0.0) {
          tk = 1.0;
          y_acc = w_next;
        } else {
          const double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * tk * tk));
          const double beta = (tk - 1.0) / t_next;
          for (size_t j = 0; j < M; ++j) {
            y_acc[j] = w_next[j] + beta * (w_next[j] - w_target[j]);
          }
          tk = t_next;
        }
        w_target.swap(w_next);
        if (max_mv <= 1e-11) {
          break;
        }
      }
      for (size_t j = 0; j < M; ++j) {
        d[j] = w_target[j] - w[j];
      }
      if (fit_intercept) {
        double hbd = 0.0;
        for (size_t j = 0; j < M; ++j) {
          hbd += H[M * D + j] * d[j];
        }
        d[M] = -(g[M] + hbd) * inv_hbb;
      }
    }

    double dir_deriv = 0.0;
    double max_d = 0.0;
    for (size_t j = 0; j < D; ++j) {
      dir_deriv += g[j] * d[j];
      max_d = std::max(max_d, std::fabs(d[j]));
    }
    if (max_d <= tol || dir_deriv >= -1e-15) {
      break;
    }

    // Armijo backtracking along the feasible Newton segment (convex set preserves feasibility).
    double t_ls = 1.0;
    double b_cand = b;
    bool accepted = false;
    for (int ls = 0; ls < 25; ++ls) {
      for (size_t j = 0; j < M; ++j) {
        w_cand[j] = std::max(0.0, w[j] + t_ls * d[j]);
      }
      b_cand = fit_intercept ? (b + t_ls * d[M]) : 0.0;
      const double f_next = eval_loss_only(w_cand, b_cand);
      if (f_next <= f_val + 1e-4 * t_ls * dir_deriv) {
        accepted = true;
        break;
      }
      t_ls *= 0.5;
    }
    if (!accepted) {
      break;
    }
    double max_step = fit_intercept ? std::fabs(b_cand - b) : 0.0;
    for (size_t j = 0; j < M; ++j) {
      max_step = std::max(max_step, std::fabs(w_cand[j] - w[j]));
    }
    w.swap(w_cand);
    b = b_cand;
    if (max_step <= tol) {
      break;
    }
  }

  double w_sum = 0.0;
  for (size_t j = 0; j < M; ++j) {
    if (w[j] < 1e-12) {
      w[j] = 0.0;
    }
    w_sum += w[j];
  }
  if (simplex && w_sum > 0.0) {
    for (size_t j = 0; j < M; ++j) {
      w[j] /= w_sum;
    }
  }

  for (size_t j = 0; j < M; ++j) {
    out_weights[j] = w[j];
  }
  if (out_intercept != nullptr) {
    *out_intercept = fit_intercept ? b : 0.0;
  }
}

/*!
 * \brief Caruana et al. (2004) greedy forward ensemble selection with replacement.
 *
 * metric_kind: 0 = MSE, 1 = BinaryLogloss (raw margins), 2 = NegROCAUC (1 - AUC).
 * Returns exact rational simplex weights count[j] / best_step for the best prefix step.
 */
inline void FitCaruanaGreedy(const double* X,
                             const double* y,
                             const double* sample_weight,
                             int64_t n_rows,
                             int n_models,
                             int metric_kind,
                             int max_steps,
                             int init_top_k,
                             int num_threads,
                             double* out_weights,
                             double* out_best_loss) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) {
    Log::Fatal("FLC_FitCaruanaGreedy: n_rows (%" PRId64 ") must be > 0", n_rows);
  }
  if (n_models <= 0) {
    Log::Fatal("FLC_FitCaruanaGreedy: n_models (%d) must be > 0", n_models);
  }
  if (metric_kind < 0 || metric_kind > 3) {
    Log::Fatal("FLC_FitCaruanaGreedy: invalid metric_kind %d (expected 0=MSE, 1=Logloss, 2=NegROCAUC, 3=NegPRAUC)",
               metric_kind);
  }
  if (max_steps <= 0) {
    max_steps = 50;
  }
  if (init_top_k < 0) {
    init_top_k = 0;
  }
  if (init_top_k > n_models) {
    init_top_k = n_models;
  }

  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const size_t M = static_cast<size_t>(n_models);
  const size_t N = static_cast<size_t>(n_rows);

  double sum_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_FitCaruanaGreedy: sample_weight[%" PRId64 "] must be finite and >= 0", i);
    }
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_FitCaruanaGreedy: y[%" PRId64 "] must be finite", i);
    }
    const double* row = X + static_cast<size_t>(i) * M;
    for (size_t j = 0; j < M; ++j) {
      if (!std::isfinite(row[j])) {
        Log::Fatal("FLC_FitCaruanaGreedy: X[%" PRId64 ", %zu] must be finite", i, j);
      }
    }
    sum_w += wi;
  }
  if (!(sum_w > 0.0)) {
    Log::Fatal("FLC_FitCaruanaGreedy: sum of sample weights must be > 0");
  }

  // Transpose X into column-major [M x N] once for contiguous vectorizable column scoring.
  std::vector<double> X_col(M * N);
  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t i = 0; i < n_rows; ++i) {
    const double* row = X + static_cast<size_t>(i) * M;
    for (size_t j = 0; j < M; ++j) {
      X_col[j * N + static_cast<size_t>(i)] = row[j];
    }
  }

  const auto eval_vec = [&](const double* scores, std::vector<int64_t>* order_buf) -> double {
    if (metric_kind == 0) {
      return detail::ComputeMSEScore(scores, y, sample_weight, n_rows);
    }
    if (metric_kind == 1) {
      return detail::ComputeBinaryLoglossRaw(scores, y, sample_weight, n_rows);
    }
    if (metric_kind == 2) {
      return detail::ComputeNegROCAUC(scores, y, sample_weight, n_rows, order_buf);
    }
    return detail::ComputeNegPRAUC(scores, y, sample_weight, n_rows, order_buf);
  };

  std::vector<double> running_sum(N, 0.0);
  std::vector<int> counts(M, 0);
  int current_steps = 0;
  double best_loss = std::numeric_limits<double>::infinity();
  std::vector<int> best_counts(M, 0);
  int best_steps = 0;

  // Optional warm-start with top-K single models (Caruana init_top_k).
  if (init_top_k > 0) {
    std::vector<double> single_losses(M, std::numeric_limits<double>::infinity());
    #pragma omp parallel num_threads(nthreads)
    {
      std::vector<int64_t> order_buf;
      #pragma omp for schedule(static)
      for (int j = 0; j < n_models; ++j) {
        single_losses[static_cast<size_t>(j)] =
            eval_vec(X_col.data() + static_cast<size_t>(j) * N, &order_buf);
      }
    }
    std::vector<int> idx(M);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      return single_losses[static_cast<size_t>(a)] < single_losses[static_cast<size_t>(b)];
    });
    const int k_init = std::min(init_top_k, max_steps);
    for (int t = 0; t < k_init; ++t) {
      const int m = idx[static_cast<size_t>(t)];
      counts[static_cast<size_t>(m)] += 1;
      ++current_steps;
      const double* col = X_col.data() + static_cast<size_t>(m) * N;
      for (size_t i = 0; i < N; ++i) {
        running_sum[i] += col[i];
      }
    }
    std::vector<double> cand(N);
    const double inv_s = 1.0 / static_cast<double>(current_steps);
    for (size_t i = 0; i < N; ++i) {
      cand[i] = running_sum[i] * inv_s;
    }
    std::vector<int64_t> order_buf;
    best_loss = eval_vec(cand.data(), &order_buf);
    best_counts = counts;
    best_steps = current_steps;
  }

  // Greedy forward selection with replacement.
  std::vector<double> step_losses(M, 0.0);
  while (current_steps < max_steps) {
    const double inv_next = 1.0 / static_cast<double>(current_steps + 1);
    #pragma omp parallel num_threads(nthreads)
    {
      std::vector<double> cand(N);
      std::vector<int64_t> order_buf;
      #pragma omp for schedule(static)
      for (int j = 0; j < n_models; ++j) {
        const double* col = X_col.data() + static_cast<size_t>(j) * N;
        for (size_t i = 0; i < N; ++i) {
          cand[i] = (running_sum[i] + col[i]) * inv_next;
        }
        step_losses[static_cast<size_t>(j)] = eval_vec(cand.data(), &order_buf);
      }
    }
    int best_j = 0;
    double step_best = step_losses[0];
    for (int j = 1; j < n_models; ++j) {
      if (step_losses[static_cast<size_t>(j)] < step_best) {
        step_best = step_losses[static_cast<size_t>(j)];
        best_j = j;
      }
    }
    counts[static_cast<size_t>(best_j)] += 1;
    ++current_steps;
    const double* col = X_col.data() + static_cast<size_t>(best_j) * N;
    for (size_t i = 0; i < N; ++i) {
      running_sum[i] += col[i];
    }
    if (step_best < best_loss) {
      best_loss = step_best;
      best_counts = counts;
      best_steps = current_steps;
    }
  }

  const double denom = static_cast<double>(std::max(1, best_steps));
  for (size_t j = 0; j < M; ++j) {
    out_weights[j] = static_cast<double>(best_counts[j]) / denom;
  }
  if (out_best_loss != nullptr) {
    *out_best_loss = best_loss;
  }
}

/*!
 * \brief Native C++ cross-validated alpha selection + final fit for Non-Negative Ridge / Logistic selectors.
 *
 * Eliminates Python alpha x fold loops and repeated NumPy array slicing: partitions folds once in C++ and
 * evaluates the full alpha grid before refitting on all rows with the winning alpha.
 *
 * solver_kind: 0 = nn_ridge, 1 = nn_ridge_simplex, 2 = nn_logistic, 3 = nn_logistic_simplex.
 * eval_space:  0 = MSE (regression / probability Brier), 1 = binary logloss on probabilities,
 *              2 = binary logloss on raw margins.
 */
inline void SelectEnsembleWeightsCV(const double* X,
                                    const double* y,
                                    const double* sample_weight,
                                    const uint8_t* fold_ids,
                                    int64_t n_rows,
                                    int n_models,
                                    int solver_kind,
                                    int eval_space,
                                    const double* alphas,
                                    int num_alphas,
                                    bool fit_intercept,
                                    int max_iter,
                                    double tol,
                                    int num_threads,
                                    double* out_weights,
                                    double* out_intercept,
                                    double* out_best_alpha,
                                    double* out_cv_loss) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(alphas);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_models <= 0 || num_alphas <= 0) {
    Log::Fatal("FLC_SelectEnsembleWeightsCV: n_rows (%" PRId64 "), n_models (%d), num_alphas (%d) must be > 0",
               n_rows, n_models, num_alphas);
  }
  if (solver_kind < 0 || solver_kind > 3) {
    Log::Fatal("FLC_SelectEnsembleWeightsCV: invalid solver_kind %d (expected 0..3)", solver_kind);
  }
  if (eval_space < 0 || eval_space > 2) {
    Log::Fatal("FLC_SelectEnsembleWeightsCV: invalid eval_space %d (expected 0=mse, 1=prob_logloss, 2=raw_logloss)",
               eval_space);
  }
  const bool is_logistic = (solver_kind >= 2);
  const bool simplex = (solver_kind == 1 || solver_kind == 3);
  const size_t M = static_cast<size_t>(n_models);

  const auto fit_one = [&](const double* X_in, const double* y_in, const double* sw_in, int64_t nr,
                           double alpha, double* w_out, double* b_out) {
    if (is_logistic) {
      FitNonNegativeLogistic(X_in, y_in, sw_in, nr, n_models, alpha, fit_intercept, simplex,
                             max_iter, tol, num_threads, w_out, b_out);
    } else {
      FitNonNegativeRidge(X_in, y_in, sw_in, nr, n_models, alpha, fit_intercept, simplex,
                          max_iter, tol, num_threads, w_out, b_out);
    }
  };

  double chosen_alpha = alphas[0];
  double best_cv = std::numeric_limits<double>::infinity();

  if (fold_ids != nullptr && num_alphas > 1) {
    // Identify unique folds and pre-slice training data ONCE per fold (not once per alpha x fold).
    std::vector<uint8_t> uniq_folds;
    bool seen[256] = {};
    for (int64_t i = 0; i < n_rows; ++i) {
      if (!seen[fold_ids[i]]) {
        seen[fold_ids[i]] = true;
        uniq_folds.push_back(fold_ids[i]);
      }
    }
    std::sort(uniq_folds.begin(), uniq_folds.end());

    if (uniq_folds.size() >= 2) {
      const size_t F = uniq_folds.size();
      struct FoldSlice {
        std::vector<double> X_tr;
        std::vector<double> y_tr;
        std::vector<double> sw_tr;
        std::vector<int64_t> val_idx;
        int64_t n_tr = 0;
      };
      std::vector<FoldSlice> slices(F);
      for (size_t fi = 0; fi < F; ++fi) {
        const uint8_t f = uniq_folds[fi];
        auto& sl = slices[fi];
        int64_t n_val = 0;
        for (int64_t i = 0; i < n_rows; ++i) {
          if (fold_ids[i] == f) ++n_val;
        }
        sl.n_tr = n_rows - n_val;
        sl.X_tr.resize(static_cast<size_t>(sl.n_tr) * M);
        sl.y_tr.resize(static_cast<size_t>(sl.n_tr));
        if (sample_weight != nullptr) {
          sl.sw_tr.resize(static_cast<size_t>(sl.n_tr));
        }
        sl.val_idx.reserve(static_cast<size_t>(n_val));
        int64_t tr_pos = 0;
        for (int64_t i = 0; i < n_rows; ++i) {
          if (fold_ids[i] == f) {
            sl.val_idx.push_back(i);
          } else {
            const double* src = X + static_cast<size_t>(i) * M;
            double* dst = sl.X_tr.data() + static_cast<size_t>(tr_pos) * M;
            for (size_t j = 0; j < M; ++j) {
              dst[j] = src[j];
            }
            sl.y_tr[static_cast<size_t>(tr_pos)] = y[i];
            if (sample_weight != nullptr) {
              sl.sw_tr[static_cast<size_t>(tr_pos)] = sample_weight[i];
            }
            ++tr_pos;
          }
        }
      }

      std::vector<double> cv_preds(static_cast<size_t>(n_rows), 0.0);
      std::vector<double> w_tmp(M, 0.0);
      for (int ai = 0; ai < num_alphas; ++ai) {
        const double a = alphas[ai];
        for (size_t fi = 0; fi < F; ++fi) {
          const auto& sl = slices[fi];
          double b_tmp = 0.0;
          fit_one(sl.X_tr.data(), sl.y_tr.data(),
                  sample_weight != nullptr ? sl.sw_tr.data() : nullptr,
                  sl.n_tr, a, w_tmp.data(), &b_tmp);
          for (const int64_t idx : sl.val_idx) {
            const double* row = X + static_cast<size_t>(idx) * M;
            double pred = b_tmp;
            for (size_t j = 0; j < M; ++j) {
              pred += row[j] * w_tmp[j];
            }
            cv_preds[static_cast<size_t>(idx)] = pred;
          }
        }
        double loss_a = 0.0;
        if (eval_space == 2) {
          loss_a = detail::ComputeBinaryLoglossRaw(cv_preds.data(), y, sample_weight, n_rows);
        } else if (eval_space == 1) {
          double sum_l = 0.0, sum_w = 0.0;
          for (int64_t i = 0; i < n_rows; ++i) {
            const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
            const double p = std::min(1.0 - 1e-15, std::max(1e-15, cv_preds[static_cast<size_t>(i)]));
            const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
            sum_l += wi * (-(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p)));
            sum_w += wi;
          }
          loss_a = (sum_w > 0.0) ? (sum_l / sum_w) : 0.0;
        } else {
          loss_a = detail::ComputeMSEScore(cv_preds.data(), y, sample_weight, n_rows);
        }
        if (loss_a < best_cv) {
          best_cv = loss_a;
          chosen_alpha = a;
        }
      }
    }
  }

  fit_one(X, y, sample_weight, n_rows, chosen_alpha, out_weights, out_intercept);
  if (out_best_alpha != nullptr) {
    *out_best_alpha = chosen_alpha;
  }
  if (out_cv_loss != nullptr) {
    *out_cv_loss = std::isfinite(best_cv) ? best_cv : 0.0;
  }
}

/*!
 * \brief Exact O(N log N) decision threshold optimizer for binary classification scores/probabilities.
 *
 * metric_kind: 0 = F1, 1 = F-beta (with ``beta > 0``), 2 = Youden-J (TPR - FPR), 3 = MCC.
 * Sweeps every distinct score boundary in descending order so rare-class imbalanced classifiers get an
 * exact optimal operating threshold with zero manual tuning.
 */
inline void OptimizeBinaryThreshold(const double* scores,
                                    const double* y,
                                    const double* sample_weight,
                                    int64_t n_rows,
                                    int metric_kind,
                                    double beta,
                                    double* out_threshold,
                                    double* out_best_score,
                                    double* out_precision,
                                    double* out_recall) {
  CHECK_NOTNULL(scores);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_threshold);
  if (n_rows <= 0) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: n_rows (%" PRId64 ") must be > 0", n_rows);
  }
  if (metric_kind < 0 || metric_kind > 3) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: invalid metric_kind %d (expected 0=F1, 1=Fbeta, 2=YoudenJ, 3=MCC)",
               metric_kind);
  }
  if (metric_kind == 1 && !(std::isfinite(beta) && beta > 0.0)) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: beta (%g) must be finite and > 0 for F-beta", beta);
  }

  double total_pos = 0.0;
  double total_neg = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    if (!std::isfinite(scores[i])) {
      Log::Fatal("FLC_OptimizeBinaryThreshold: scores[%" PRId64 "] must be finite, got %g", i, scores[i]);
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_OptimizeBinaryThreshold: sample_weight[%" PRId64 "] must be finite and >= 0, got %g", i, wi);
    }
    if (y[i] > 0.0) {
      total_pos += wi;
    } else {
      total_neg += wi;
    }
  }
  if (total_pos <= 0.0 || total_neg <= 0.0) {
    *out_threshold = 0.5;
    if (out_best_score != nullptr) *out_best_score = 0.0;
    if (out_precision != nullptr) *out_precision = 0.0;
    if (out_recall != nullptr) *out_recall = 0.0;
    return;
  }

  std::vector<int64_t> order(static_cast<size_t>(n_rows));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [scores](int64_t a, int64_t b) {
    return scores[a] > scores[b];
  });

  const double beta2 = (metric_kind == 1) ? (beta * beta) : 1.0;
  double tp = 0.0;
  double fp = 0.0;
  double best_metric = -std::numeric_limits<double>::infinity();
  double best_thr = 0.5;
  double best_prec = 0.0;
  double best_rec = 0.0;

  int64_t i = 0;
  while (i < n_rows) {
    int64_t j = i;
    const double cur_s = scores[order[static_cast<size_t>(i)]];
    while (j < n_rows && scores[order[static_cast<size_t>(j)]] == cur_s) {
      const int64_t idx = order[static_cast<size_t>(j)];
      const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
      if (y[idx] > 0.0) {
        tp += wi;
      } else {
        fp += wi;
      }
      ++j;
    }
    const double fn = (j < n_rows) ? std::max(0.0, total_pos - tp) : 0.0;
    const double tn = (j < n_rows) ? std::max(0.0, total_neg - fp) : 0.0;
    const double prec = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    const double rec = tp / total_pos;
    double score_val = 0.0;
    if (metric_kind == 0 || metric_kind == 1) {
      const double denom = (1.0 + beta2) * tp + beta2 * fn + fp;
      score_val = (denom > 0.0) ? ((1.0 + beta2) * tp / denom) : 0.0;
    } else if (metric_kind == 2) {
      score_val = rec - (fp / total_neg);
    } else {
      const double d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn);
      score_val = (d > 0.0) ? ((tp * tn - fp * fn) / std::sqrt(d)) : 0.0;
    }
    if (score_val > best_metric) {
      best_metric = score_val;
      best_thr = (j < n_rows) ? (0.5 * (cur_s + scores[order[static_cast<size_t>(j)]])) : cur_s;
      best_prec = prec;
      best_rec = rec;
    }
    i = j;
  }

  *out_threshold = best_thr;
  if (out_best_score != nullptr) *out_best_score = best_metric;
  if (out_precision != nullptr) *out_precision = best_prec;
  if (out_recall != nullptr) *out_recall = best_rec;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_
