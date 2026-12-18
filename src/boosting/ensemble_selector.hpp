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

inline double ValidateSelectorInputs(const double* X,
                                     const double* y,
                                     const double* sample_weight,
                                     int64_t n_rows,
                                     size_t M,
                                     int nthreads,
                                     const char* fn_name) {
  int64_t bad_sw_row = -1;
  int64_t bad_y_row = -1;
  int64_t bad_x_row = -1;
  size_t bad_x_col = 0;
  double sum_w = 0.0;
  const int eff_threads = (n_rows >= 4096) ? nthreads : 1;
  std::vector<double> t_sum_w(static_cast<size_t>(eff_threads), 0.0);
  #pragma omp parallel num_threads(eff_threads)
  {
    const int tid = omp_get_thread_num();
    double lw = 0.0;
    int64_t l_bad_sw = -1;
    int64_t l_bad_y = -1;
    int64_t l_bad_x = -1;
    size_t l_bad_xc = 0;
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (l_bad_sw < 0 && (!std::isfinite(wi) || wi < 0.0)) {
        l_bad_sw = i;
      }
      if (l_bad_y < 0 && !std::isfinite(y[i])) {
        l_bad_y = i;
      }
      const double* row = X + static_cast<size_t>(i) * M;
      if (l_bad_x < 0) {
        for (size_t j = 0; j < M; ++j) {
          if (!std::isfinite(row[j])) {
            l_bad_x = i;
            l_bad_xc = j;
            break;
          }
        }
      }
      lw += wi;
    }
    t_sum_w[static_cast<size_t>(tid)] = lw;
    if (l_bad_sw >= 0 || l_bad_y >= 0 || l_bad_x >= 0) {
      #pragma omp critical
      {
        if (l_bad_sw >= 0 && (bad_sw_row < 0 || l_bad_sw < bad_sw_row)) bad_sw_row = l_bad_sw;
        if (l_bad_y >= 0 && (bad_y_row < 0 || l_bad_y < bad_y_row)) bad_y_row = l_bad_y;
        if (l_bad_x >= 0 && (bad_x_row < 0 || l_bad_x < bad_x_row)) {
          bad_x_row = l_bad_x;
          bad_x_col = l_bad_xc;
        }
      }
    }
  }
  if (bad_sw_row >= 0) {
    Log::Fatal("%s: sample_weight[%" PRId64 "] must be finite and >= 0", fn_name, bad_sw_row);
  }
  if (bad_y_row >= 0) {
    Log::Fatal("%s: y[%" PRId64 "] must be finite", fn_name, bad_y_row);
  }
  if (bad_x_row >= 0) {
    Log::Fatal("%s: X[%" PRId64 ", %zu] must be finite", fn_name, bad_x_row, bad_x_col);
  }
  for (int t = 0; t < eff_threads; ++t) {
    sum_w += t_sum_w[static_cast<size_t>(t)];
  }
  if (!(sum_w > 0.0)) {
    Log::Fatal("%s: sum of sample weights must be > 0", fn_name);
  }
  return sum_w;
}

/*!
 * \brief Solve min_{w >= 0} 0.5 w^T (G_base + alpha I) w - c^T w (optionally on simplex)
 *        and recover intercept y_mean - x_mean . w.
 */
inline void SolveNonNegativeRidgeFromGram(const std::vector<double>& G_base,
                                          const std::vector<double>& c,
                                          const std::vector<double>& x_mean,
                                          double y_mean,
                                          size_t M,
                                          double alpha,
                                          bool fit_intercept,
                                          bool simplex,
                                          int max_iter,
                                          double tol,
                                          double* out_weights,
                                          double* out_intercept,
                                          const double* init_w = nullptr) {
  std::vector<double> G = G_base;
  for (size_t j = 0; j < M; ++j) {
    G[j * M + j] += alpha;
  }

  std::vector<double> w(M, simplex ? (1.0 / static_cast<double>(M)) : 0.0);
  if (init_w != nullptr) {
    for (size_t j = 0; j < M; ++j) {
      w[j] = std::max(0.0, init_w[j]);
    }
    if (simplex) {
      ProjectSimplex(&w);
    }
  }

  if (!simplex) {
    std::vector<double> r(M, 0.0);
    for (size_t j = 0; j < M; ++j) {
      double rj = -c[j];
      const double* Gj = G.data() + j * M;
      for (size_t k = 0; k < M; ++k) {
        rj += Gj[k] * w[k];
      }
      r[j] = rj;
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
      ProjectSimplex(&w_next);
      double max_delta = 0.0;
      double restart_dot = 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double d = w_next[j] - w[j];
        max_delta = std::max(max_delta, std::fabs(d));
        restart_dot += (y_acc[j] - w_next[j]) * d;
      }
      if (restart_dot > 0.0) {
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
 * \brief Core Projected Newton IRLS logistic solver operating over rows [0, skip_start) U [skip_end, n_rows)
 *        with optional warm start and zero OpenMP overhead when nthreads == 1.
 */
inline void FitNonNegativeLogisticCore(const double* X,
                                       const double* y,
                                       const double* sample_weight,
                                       int64_t n_rows,
                                       int64_t skip_start,
                                       int64_t skip_end,
                                       double sum_w,
                                       int n_models,
                                       double alpha,
                                       bool fit_intercept,
                                       bool simplex,
                                       int max_iter,
                                       double tol,
                                       int nthreads,
                                       const double* init_w,
                                       double init_b,
                                       double* out_weights,
                                       double* out_intercept) {
  const size_t M = static_cast<size_t>(n_models);
  const double inv_w = 1.0 / sum_w;
  const int eff_threads = (nthreads > 1 && (n_rows - (skip_end - skip_start)) >= 4096) ? nthreads : 1;

  std::vector<double> w(M, 1.0 / static_cast<double>(M));
  double b = fit_intercept ? init_b : 0.0;
  if (init_w != nullptr) {
    for (size_t j = 0; j < M; ++j) {
      w[j] = std::max(0.0, init_w[j]);
    }
    if (simplex) {
      ProjectSimplex(&w);
    }
  }

  const size_t D = fit_intercept ? (M + 1) : M;
  std::vector<double> t_loss(static_cast<size_t>(eff_threads), 0.0);
  std::vector<std::vector<double>> t_g(static_cast<size_t>(eff_threads), std::vector<double>(D, 0.0));
  std::vector<std::vector<double>> t_H(static_cast<size_t>(eff_threads), std::vector<double>(D * D, 0.0));

  const auto eval_loss_only = [&](const std::vector<double>& cur_w, double cur_b) -> double {
    double loss = 0.0;
    if (eff_threads == 1) {
      for (int seg = 0; seg < 2; ++seg) {
        const int64_t r0 = (seg == 0) ? 0 : skip_end;
        const int64_t r1 = (seg == 0) ? skip_start : n_rows;
        for (int64_t i = r0; i < r1; ++i) {
          const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
          if (wi == 0.0) continue;
          const double* row = X + static_cast<size_t>(i) * M;
          double z = cur_b;
          for (size_t j = 0; j < M; ++j) z += row[j] * cur_w[j];
          const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
          const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
          loss += wi * (sp - yi * z);
        }
      }
    } else {
      std::fill(t_loss.begin(), t_loss.end(), 0.0);
      #pragma omp parallel num_threads(eff_threads)
      {
        const int tid = omp_get_thread_num();
        double lloss = 0.0;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          if (i >= skip_start && i < skip_end) continue;
          const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
          if (wi == 0.0) continue;
          const double* row = X + static_cast<size_t>(i) * M;
          double z = cur_b;
          for (size_t j = 0; j < M; ++j) z += row[j] * cur_w[j];
          const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
          const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
          lloss += wi * (sp - yi * z);
        }
        t_loss[static_cast<size_t>(tid)] = lloss;
      }
      for (int t = 0; t < eff_threads; ++t) loss += t_loss[static_cast<size_t>(t)];
    }
    loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) reg += cur_w[j] * cur_w[j];
    return loss + 0.5 * alpha * reg;
  };

  const int newton_iters = std::min(max_iter, 60);
  std::vector<double> g(D, 0.0);
  std::vector<double> H(D * D, 0.0);
  std::vector<double> w_target(M);
  std::vector<double> w_cand(M);

  for (int it = 0; it < newton_iters; ++it) {
    double f_val = 0.0;
    std::fill(g.begin(), g.end(), 0.0);
    std::fill(H.begin(), H.end(), 0.0);

    const auto accum_row = [&](int64_t i, double* lloss_p, double* lg, double* lH) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) return;
      const double* row = X + static_cast<size_t>(i) * M;
      double z = b;
      for (size_t j = 0; j < M; ++j) z += row[j] * w[j];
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
      *lloss_p += wi * (sp - yi * z);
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
    };

    if (eff_threads == 1) {
      for (int seg = 0; seg < 2; ++seg) {
        const int64_t r0 = (seg == 0) ? 0 : skip_end;
        const int64_t r1 = (seg == 0) ? skip_start : n_rows;
        for (int64_t i = r0; i < r1; ++i) {
          accum_row(i, &f_val, g.data(), H.data());
        }
      }
    } else {
      std::fill(t_loss.begin(), t_loss.end(), 0.0);
      int actual_threads = 1;
      #pragma omp parallel num_threads(eff_threads)
      {
        #pragma omp single
        {
          actual_threads = omp_get_num_threads();
        }
        const int tid = omp_get_thread_num();
        double lloss = 0.0;
        double* lg = t_g[static_cast<size_t>(tid)].data();
        double* lH = t_H[static_cast<size_t>(tid)].data();
        std::fill(lg, lg + D, 0.0);
        std::fill(lH, lH + D * D, 0.0);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          if (i >= skip_start && i < skip_end) continue;
          accum_row(i, &lloss, lg, lH);
        }
        t_loss[static_cast<size_t>(tid)] = lloss;
      }
      for (int t = 0; t < actual_threads; ++t) {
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

    for (size_t j = 0; j < D; ++j) {
      for (size_t k = j; k < D; ++k) {
        const double val = H[j * D + k] * inv_w;
        H[j * D + k] = val;
        H[k * D + j] = val;
      }
      H[j * D + j] += (j < M ? alpha : 0.0) + 1e-10;
    }

    std::vector<double> d(D, 0.0);
    std::vector<double> r = g;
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
      std::vector<double> H_eff(M * M, 0.0);
      std::vector<double> g_eff(M, 0.0);
      const double inv_hbb = fit_intercept ? (1.0 / H[M * D + M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        g_eff[j] = g[j] - (fit_intercept ? (H[j * D + M] * inv_hbb * g[M]) : 0.0);
        for (size_t k = 0; k < M; ++k) {
          H_eff[j * M + k] = H[j * D + k] - (fit_intercept ? (H[j * D + M] * inv_hbb * H[k * D + M]) : 0.0);
        }
      }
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
        ProjectSimplex(&w_next);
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
  const double sum_w = detail::ValidateSelectorInputs(X, y, sample_weight, n_rows, M, nthreads, "FLC_FitNonNegativeRidge");
  const double inv_w = 1.0 / sum_w;
  double y_mean = 0.0;
  std::vector<double> x_mean(M, 0.0);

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
  }

  detail::SolveNonNegativeRidgeFromGram(
      G, c, x_mean, y_mean, M, alpha, fit_intercept, simplex, max_iter, tol, out_weights, out_intercept);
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
  const double sum_w =
      detail::ValidateSelectorInputs(X, y, sample_weight, n_rows, M, nthreads, "FLC_FitNonNegativeLogistic");
  detail::FitNonNegativeLogisticCore(X, y, sample_weight, n_rows, 0, 0, sum_w, n_models, alpha,
                                     fit_intercept, simplex, max_iter, tol, nthreads, nullptr, 0.0,
                                     out_weights, out_intercept);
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
  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const int eff_max_iter = (max_iter > 0) ? max_iter : (is_logistic ? 500 : 2000);
  const double eff_tol = (tol > 0.0) ? tol : (is_logistic ? 1e-8 : 1e-10);
  for (int ai = 0; ai < num_alphas; ++ai) {
    if (!std::isfinite(alphas[ai]) || alphas[ai] < 0.0) {
      Log::Fatal("FLC_SelectEnsembleWeightsCV: alphas[%d] (%g) must be finite and >= 0", ai, alphas[ai]);
    }
  }

  // Validate X, y, sample_weight ONCE in parallel instead of on every (alpha x fold) solve.
  const double total_w =
      detail::ValidateSelectorInputs(X, y, sample_weight, n_rows, M, nthreads, "FLC_SelectEnsembleWeightsCV");

  double chosen_alpha = alphas[0];
  double best_cv = std::numeric_limits<double>::infinity();
  bool final_solved = false;

  if (fold_ids != nullptr && num_alphas > 1) {
    int fold_to_idx[256];
    std::fill(fold_to_idx, fold_to_idx + 256, -1);
    std::vector<uint8_t> uniq_folds;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (fold_to_idx[fold_ids[i]] < 0) {
        fold_to_idx[fold_ids[i]] = 0;
        uniq_folds.push_back(fold_ids[i]);
      }
    }
    std::sort(uniq_folds.begin(), uniq_folds.end());
    for (size_t fi = 0; fi < uniq_folds.size(); ++fi) {
      fold_to_idx[uniq_folds[fi]] = static_cast<int>(fi);
    }

    if (uniq_folds.size() >= 2) {
      const size_t F = uniq_folds.size();
      // Sort alpha indices descending (strongest L2 first) for warm-started regularization paths.
      std::vector<int> alpha_order(static_cast<size_t>(num_alphas));
      std::iota(alpha_order.begin(), alpha_order.end(), 0);
      std::stable_sort(alpha_order.begin(), alpha_order.end(),
                       [alphas](int a, int b) { return alphas[a] > alphas[b]; });

      // Helper: evaluate weighted validation loss over a contiguous prediction/label block.
      const auto eval_block_loss = [&](const double* preds, const double* y_blk, const double* sw_blk,
                                       int64_t n_blk, double* out_sum_l, double* out_sum_w) {
        double sl = 0.0, sw = 0.0;
        if (eval_space == 2) {
          for (int64_t i = 0; i < n_blk; ++i) {
            const double wi = (sw_blk != nullptr) ? sw_blk[i] : 1.0;
            const double yi = (y_blk[i] > 0.0) ? 1.0 : 0.0;
            const double z = preds[i];
            const double sp = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
            sl += wi * (sp - yi * z);
            sw += wi;
          }
        } else if (eval_space == 1) {
          for (int64_t i = 0; i < n_blk; ++i) {
            const double wi = (sw_blk != nullptr) ? sw_blk[i] : 1.0;
            const double p = std::min(1.0 - 1e-15, std::max(1e-15, preds[i]));
            const double yi = (y_blk[i] > 0.0) ? 1.0 : 0.0;
            sl += wi * (-(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p)));
            sw += wi;
          }
        } else {
          for (int64_t i = 0; i < n_blk; ++i) {
            const double wi = (sw_blk != nullptr) ? sw_blk[i] : 1.0;
            const double diff = preds[i] - y_blk[i];
            sl += wi * diff * diff;
            sw += wi;
          }
        }
        *out_sum_l = sl;
        *out_sum_w = sw;
      };

      if (!is_logistic) {
        // EXACT ONE-PASS PER-FOLD GRAM SUBTRACTION FOR RIDGE:
        // Zero training-fold data copies and 1 Gram pass instead of F * num_alphas passes!
        double g_y_mean = 0.0;
        std::vector<double> g_x_mean(M, 0.0);
        if (fit_intercept) {
          const int m_threads = (n_rows >= 4096) ? nthreads : 1;
          std::vector<double> t_y(static_cast<size_t>(m_threads), 0.0);
          std::vector<std::vector<double>> t_x(static_cast<size_t>(m_threads), std::vector<double>(M, 0.0));
          #pragma omp parallel num_threads(m_threads)
          {
            const int tid = omp_get_thread_num();
            double ly = 0.0;
            double* lx = t_x[static_cast<size_t>(tid)].data();
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_rows; ++i) {
              const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
              if (wi == 0.0) continue;
              ly += wi * y[i];
              const double* row = X + static_cast<size_t>(i) * M;
              for (size_t j = 0; j < M; ++j) lx[j] += wi * row[j];
            }
            t_y[static_cast<size_t>(tid)] = ly;
          }
          const double inv_tw = 1.0 / total_w;
          for (int t = 0; t < m_threads; ++t) {
            g_y_mean += t_y[static_cast<size_t>(t)];
            for (size_t j = 0; j < M; ++j) g_x_mean[j] += t_x[static_cast<size_t>(t)][j];
          }
          g_y_mean *= inv_tw;
          for (size_t j = 0; j < M; ++j) g_x_mean[j] *= inv_tw;
        }

        // Accumulate per-fold centered raw Gram G_f, c_f, dx_sum_f, dy_sum_f, w_f in ONE OpenMP pass.
        // Cap g_threads so per-thread Gram buffers stay <= 32 MiB even for large F or M.
        const size_t gram_bytes_per_thread = std::max<size_t>(1, F * M * M * sizeof(double));
        const int max_mem_threads = std::max<int>(1, static_cast<int>((32ULL << 20) / gram_bytes_per_thread));
        const int g_threads = (n_rows >= 4096) ? std::min(nthreads, max_mem_threads) : 1;
        std::vector<std::vector<double>> t_Gf(static_cast<size_t>(g_threads), std::vector<double>(F * M * M, 0.0));
        std::vector<std::vector<double>> t_cf(static_cast<size_t>(g_threads), std::vector<double>(F * M, 0.0));
        std::vector<std::vector<double>> t_dxf(static_cast<size_t>(g_threads), std::vector<double>(F * M, 0.0));
        std::vector<std::vector<double>> t_dyf(static_cast<size_t>(g_threads), std::vector<double>(F, 0.0));
        std::vector<std::vector<double>> t_wf(static_cast<size_t>(g_threads), std::vector<double>(F, 0.0));
        #pragma omp parallel num_threads(g_threads)
        {
          const int tid = omp_get_thread_num();
          double* lGf = t_Gf[static_cast<size_t>(tid)].data();
          double* lcf = t_cf[static_cast<size_t>(tid)].data();
          double* ldxf = t_dxf[static_cast<size_t>(tid)].data();
          double* ldyf = t_dyf[static_cast<size_t>(tid)].data();
          double* lwf = t_wf[static_cast<size_t>(tid)].data();
          std::vector<double> dx(M);
          #pragma omp for schedule(static)
          for (int64_t i = 0; i < n_rows; ++i) {
            const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
            if (wi == 0.0) continue;
            const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
            const double* row = X + static_cast<size_t>(i) * M;
            const double dy = y[i] - g_y_mean;
            lwf[fi] += wi;
            ldyf[fi] += wi * dy;
            double* dxf = ldxf + fi * M;
            double* cf = lcf + fi * M;
            double* Gf = lGf + fi * M * M;
            for (size_t j = 0; j < M; ++j) {
              dx[j] = row[j] - g_x_mean[j];
              dxf[j] += wi * dx[j];
            }
            for (size_t j = 0; j < M; ++j) {
              const double w_xj = wi * dx[j];
              cf[j] += w_xj * dy;
              double* Gj = Gf + j * M;
              for (size_t k = j; k < M; ++k) {
                Gj[k] += w_xj * dx[k];
              }
            }
          }
        }

        std::vector<double> G_f(F * M * M, 0.0), c_f(F * M, 0.0), dx_f(F * M, 0.0), dy_f(F, 0.0), w_f(F, 0.0);
        std::vector<double> G_tot(M * M, 0.0), c_tot(M, 0.0);
        for (int t = 0; t < g_threads; ++t) {
          for (size_t i = 0; i < F * M * M; ++i) G_f[i] += t_Gf[static_cast<size_t>(t)][i];
          for (size_t i = 0; i < F * M; ++i) {
            c_f[i] += t_cf[static_cast<size_t>(t)][i];
            dx_f[i] += t_dxf[static_cast<size_t>(t)][i];
          }
          for (size_t fi = 0; fi < F; ++fi) {
            dy_f[fi] += t_dyf[static_cast<size_t>(t)][fi];
            w_f[fi] += t_wf[static_cast<size_t>(t)][fi];
          }
        }
        for (size_t fi = 0; fi < F; ++fi) {
          const double* cf = c_f.data() + fi * M;
          const double* Gf = G_f.data() + fi * M * M;
          for (size_t j = 0; j < M; ++j) {
            c_tot[j] += cf[j];
            for (size_t k = j; k < M; ++k) G_tot[j * M + k] += Gf[j * M + k];
          }
        }

        // Precompute per-fold validation row index lists once for fast CV scoring.
        std::vector<std::vector<int64_t>> val_rows(F);
        for (int64_t i = 0; i < n_rows; ++i) {
          val_rows[static_cast<size_t>(fold_to_idx[fold_ids[i]])].push_back(i);
        }

        // Solve all F folds x num_alphas in parallel across folds by summing the F-1 training folds' Gram matrices
        // directly (avoids floating-point subtraction cancellation when a fold holds all weight).
        std::vector<double> fold_alpha_loss(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<double> fold_alpha_w(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<uint8_t> fold_usable(F, 0u);
        const int f_threads = std::min<int>(nthreads, static_cast<int>(F));
        #pragma omp parallel for num_threads(f_threads) schedule(static)
        for (int fi_i = 0; fi_i < static_cast<int>(F); ++fi_i) {
          const size_t fi = static_cast<size_t>(fi_i);
          double tr_w = 0.0;
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj != fi) tr_w += w_f[fj];
          }
          if (!(tr_w > 0.0)) continue;
          fold_usable[fi] = 1u;
          const double inv_tr_w = 1.0 / tr_w;
          std::vector<double> tr_dx_mean(M, 0.0);
          std::vector<double> tr_x_mean(M, 0.0);
          double tr_dy_mean = 0.0;
          double tr_y_mean = 0.0;
          if (fit_intercept) {
            double sum_dy = 0.0;
            for (size_t fj = 0; fj < F; ++fj) {
              if (fj == fi) continue;
              sum_dy += dy_f[fj];
              const double* dxfj = dx_f.data() + fj * M;
              for (size_t j = 0; j < M; ++j) tr_dx_mean[j] += dxfj[j];
            }
            tr_dy_mean = sum_dy * inv_tr_w;
            tr_y_mean = g_y_mean + tr_dy_mean;
            for (size_t j = 0; j < M; ++j) {
              tr_dx_mean[j] *= inv_tr_w;
              tr_x_mean[j] = g_x_mean[j] + tr_dx_mean[j];
            }
          }
          std::vector<double> G_tr(M * M, 0.0);
          std::vector<double> c_tr(M, 0.0);
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj == fi) continue;
            const double* Gfj = G_f.data() + fj * M * M;
            const double* cfj = c_f.data() + fj * M;
            for (size_t j = 0; j < M; ++j) {
              c_tr[j] += cfj[j];
              for (size_t k = j; k < M; ++k) G_tr[j * M + k] += Gfj[j * M + k];
            }
          }
          for (size_t j = 0; j < M; ++j) {
            c_tr[j] = c_tr[j] * inv_tr_w - (fit_intercept ? tr_dx_mean[j] * tr_dy_mean : 0.0);
            for (size_t k = j; k < M; ++k) {
              const double v =
                  G_tr[j * M + k] * inv_tr_w - (fit_intercept ? tr_dx_mean[j] * tr_dx_mean[k] : 0.0);
              G_tr[j * M + k] = v;
              G_tr[k * M + j] = v;
            }
          }
          std::vector<double> w_cur(M, 0.0);
          bool has_warm = false;
          const auto& vrows = val_rows[fi];
          std::vector<double> vpreds(vrows.size());
          std::vector<double> vy(vrows.size());
          std::vector<double> vsw(sample_weight != nullptr ? vrows.size() : 0);
          for (size_t p = 0; p < vrows.size(); ++p) {
            vy[p] = y[vrows[p]];
            if (sample_weight != nullptr) vsw[p] = sample_weight[vrows[p]];
          }
          for (int ord = 0; ord < num_alphas; ++ord) {
            const int ai = alpha_order[static_cast<size_t>(ord)];
            const bool use_warm = has_warm && (alphas[ai] > 0.0);
            double b_cur = 0.0;
            detail::SolveNonNegativeRidgeFromGram(
                G_tr, c_tr, tr_x_mean, tr_y_mean, M, alphas[ai], fit_intercept, simplex, eff_max_iter, eff_tol,
                w_cur.data(), &b_cur, use_warm ? w_cur.data() : nullptr);
            has_warm = true;
            for (size_t p = 0; p < vrows.size(); ++p) {
              const double* row = X + static_cast<size_t>(vrows[p]) * M;
              double pred = b_cur;
              for (size_t j = 0; j < M; ++j) pred += row[j] * w_cur[j];
              vpreds[p] = pred;
            }
            double sl = 0.0, sw = 0.0;
            eval_block_loss(vpreds.data(), vy.data(), sample_weight != nullptr ? vsw.data() : nullptr,
                            static_cast<int64_t>(vrows.size()), &sl, &sw);
            fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sl;
            fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sw;
          }
        }
        bool any_usable_fold = false;
        for (size_t fi = 0; fi < F; ++fi) {
          if (fold_usable[fi] != 0u) any_usable_fold = true;
        }
        if (!any_usable_fold) {
          Log::Fatal("FLC_SelectEnsembleWeightsCV: no CV fold has positive training sample weight.");
        }

        for (int ai = 0; ai < num_alphas; ++ai) {
          double sum_l = 0.0, sum_w = 0.0;
          for (size_t fi = 0; fi < F; ++fi) {
            sum_l += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
            sum_w += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
          }
          const double loss_a = (sum_w > 0.0) ? (sum_l / sum_w) : 0.0;
          if (loss_a < best_cv) {
            best_cv = loss_a;
            chosen_alpha = alphas[ai];
          }
        }

        // Reuse the already-computed full-data Gram matrix G_tot, c_tot directly (ZERO extra pass over X!).
        const double inv_tw = 1.0 / total_w;
        for (size_t j = 0; j < M; ++j) {
          c_tot[j] *= inv_tw;
          for (size_t k = j; k < M; ++k) {
            const double val = G_tot[j * M + k] * inv_tw;
            G_tot[j * M + k] = val;
            G_tot[k * M + j] = val;
          }
        }
        detail::SolveNonNegativeRidgeFromGram(
            G_tot, c_tot, g_x_mean, g_y_mean, M, chosen_alpha, fit_intercept, simplex, eff_max_iter, eff_tol,
            out_weights, out_intercept);
        final_solved = true;
      } else {
        // LOGISTIC CV: partition rows ONCE into a single fold-contiguous layout (1x memory instead of (F-1)x!),
        // run all F folds in parallel with warm-started descending alpha paths, then warm-start the full refit!
        std::vector<int64_t> fold_counts(F, 0);
        std::vector<double> fold_w(F, 0.0);
        for (int64_t i = 0; i < n_rows; ++i) {
          const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
          ++fold_counts[fi];
          fold_w[fi] += (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        }
        std::vector<int64_t> fold_start(F + 1, 0);
        for (size_t fi = 0; fi < F; ++fi) {
          fold_start[fi + 1] = fold_start[fi] + fold_counts[fi];
        }
        std::vector<double> X_grp(static_cast<size_t>(n_rows) * M);
        std::vector<double> y_grp(static_cast<size_t>(n_rows));
        std::vector<double> sw_grp(sample_weight != nullptr ? static_cast<size_t>(n_rows) : 0);
        std::vector<int64_t> write_pos(fold_start.begin(), fold_start.begin() + static_cast<ptrdiff_t>(F));
        for (int64_t i = 0; i < n_rows; ++i) {
          const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
          const int64_t dst_i = write_pos[fi]++;
          const double* src = X + static_cast<size_t>(i) * M;
          double* dst = X_grp.data() + static_cast<size_t>(dst_i) * M;
          for (size_t j = 0; j < M; ++j) dst[j] = src[j];
          y_grp[static_cast<size_t>(dst_i)] = y[i];
          if (sample_weight != nullptr) sw_grp[static_cast<size_t>(dst_i)] = sample_weight[i];
        }

        std::vector<double> fold_alpha_loss(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<double> fold_alpha_w(F * static_cast<size_t>(num_alphas), 0.0);
        // Save per-(fold, alpha) weights/intercepts to warm-start the full refit at chosen_alpha.
        std::vector<double> saved_w(F * static_cast<size_t>(num_alphas) * M, 0.0);
        std::vector<double> saved_b(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<uint8_t> fold_usable(F, 0u);
        // For very large N*M (>= 4M) with more cores than folds, parallelize inside each fold's Hessian pass
        // instead of capping at F threads; for small/medium N*M, parallelize across folds in ONE OpenMP region
        // to avoid per-Newton-iteration barrier/futex overhead.
        const bool inner_parallel = (static_cast<int64_t>(n_rows) * static_cast<int64_t>(M) >= 4000000) &&
                                    (nthreads > static_cast<int>(F));
        const int outer_threads = inner_parallel ? 1 : std::min<int>(nthreads, static_cast<int>(F));
        const int inner_threads = inner_parallel ? nthreads : 1;
        #pragma omp parallel for num_threads(outer_threads) schedule(static)
        for (int fi_i = 0; fi_i < static_cast<int>(F); ++fi_i) {
          const size_t fi = static_cast<size_t>(fi_i);
          const int64_t v_start = fold_start[fi];
          const int64_t v_end = fold_start[fi + 1];
          const int64_t n_val = v_end - v_start;
          double tr_w = 0.0;
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj != fi) tr_w += fold_w[fj];
          }
          if (!(tr_w > 0.0) || n_val <= 0) continue;
          fold_usable[fi] = 1u;
          std::vector<double> w_cur(M, 1.0 / static_cast<double>(M));
          double b_cur = 0.0;
          bool has_warm = false;
          std::vector<double> vpreds(static_cast<size_t>(n_val));
          for (int ord = 0; ord < num_alphas; ++ord) {
            const int ai = alpha_order[static_cast<size_t>(ord)];
            const bool use_warm = has_warm && (alphas[ai] > 0.0);
            detail::FitNonNegativeLogisticCore(
                X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
                n_rows, v_start, v_end, tr_w, n_models, alphas[ai], fit_intercept, simplex,
                eff_max_iter, eff_tol, inner_threads,
                use_warm ? w_cur.data() : nullptr, use_warm ? b_cur : 0.0,
                w_cur.data(), &b_cur);
            has_warm = true;
            double* sw_dst = saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)) * M;
            for (size_t j = 0; j < M; ++j) sw_dst[j] = w_cur[j];
            saved_b[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = b_cur;

            for (int64_t p = 0; p < n_val; ++p) {
              const double* row = X_grp.data() + static_cast<size_t>(v_start + p) * M;
              double pred = b_cur;
              for (size_t j = 0; j < M; ++j) pred += row[j] * w_cur[j];
              vpreds[static_cast<size_t>(p)] = pred;
            }
            double sl = 0.0, sw = 0.0;
            eval_block_loss(vpreds.data(), y_grp.data() + v_start,
                            sample_weight != nullptr ? (sw_grp.data() + v_start) : nullptr,
                            n_val, &sl, &sw);
            fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sl;
            fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sw;
          }
        }
        bool any_usable_fold = false;
        for (size_t fi = 0; fi < F; ++fi) {
          if (fold_usable[fi] != 0u) any_usable_fold = true;
        }
        if (!any_usable_fold) {
          Log::Fatal("FLC_SelectEnsembleWeightsCV: no CV fold has positive training sample weight.");
        }

        int best_ai = 0;
        for (int ai = 0; ai < num_alphas; ++ai) {
          double sum_l = 0.0, sum_w = 0.0;
          for (size_t fi = 0; fi < F; ++fi) {
            sum_l += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
            sum_w += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
          }
          const double loss_a = (sum_w > 0.0) ? (sum_l / sum_w) : 0.0;
          if (loss_a < best_cv) {
            best_cv = loss_a;
            chosen_alpha = alphas[ai];
            best_ai = ai;
          }
        }

        // Warm-start full-data refit from the fold-averaged solution at best_ai (~2-3 Newton steps!).
        std::vector<double> warm_w(M, 0.0);
        double warm_b = 0.0;
        const double inv_F = 1.0 / static_cast<double>(F);
        for (size_t fi = 0; fi < F; ++fi) {
          const double* sw_src =
              saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * M;
          for (size_t j = 0; j < M; ++j) warm_w[j] += sw_src[j] * inv_F;
          warm_b += saved_b[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)] * inv_F;
        }
        detail::FitNonNegativeLogisticCore(
            X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
            n_rows, 0, 0, total_w, n_models, chosen_alpha, fit_intercept, simplex,
            eff_max_iter, eff_tol, nthreads, warm_w.data(), warm_b,
            out_weights, out_intercept);
        final_solved = true;
      }
    }
  }

  if (!final_solved) {
    if (is_logistic) {
      detail::FitNonNegativeLogisticCore(
          X, y, sample_weight, n_rows, 0, 0, total_w, n_models, chosen_alpha, fit_intercept, simplex,
          eff_max_iter, eff_tol, nthreads, nullptr, 0.0, out_weights, out_intercept);
    } else {
      FitNonNegativeRidge(X, y, sample_weight, n_rows, n_models, chosen_alpha, fit_intercept, simplex,
                          eff_max_iter, eff_tol, num_threads, out_weights, out_intercept);
    }
  }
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
