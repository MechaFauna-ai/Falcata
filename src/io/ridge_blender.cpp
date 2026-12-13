/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/ridge_blender.hpp>

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif  // USE_CUDA

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kDefaultNumAlphas = 25;

std::vector<double> DefaultAlphaGrid() {
  std::vector<double> grid(kDefaultNumAlphas);
  for (int i = 0; i < kDefaultNumAlphas; ++i) {
    const double exp_val = -3.0 + 8.0 * static_cast<double>(i) / static_cast<double>(kDefaultNumAlphas - 1);
    grid[static_cast<size_t>(i)] = std::pow(10.0, exp_val);
  }
  return grid;
}

// Minimum-norm least squares fallback via symmetric Jacobi eigendecomposition
// for singular / rank-deficient symmetric PSD matrices (e.g. alpha == 0 with collinear columns).
bool SolveSymmetricPseudoinverse(const std::vector<double>& A_in,
                                 const std::vector<double>& b,
                                 int k,
                                 std::vector<double>* out_x) {
  out_x->assign(static_cast<size_t>(k), 0.0);
  if (k <= 0) {
    return true;
  }
  std::vector<double> A = A_in;
  double mat_scale = 0.0;
  for (double v : A) {
    mat_scale = std::max(mat_scale, std::fabs(v));
  }
  if (!(mat_scale > 0.0)) {
    return true;
  }
  const double rot_cutoff = 1e-15 * mat_scale;
  const double sweep_tol = 1e-14 * mat_scale;
  std::vector<double> V(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
  for (int i = 0; i < k; ++i) {
    V[static_cast<size_t>(i) * k + i] = 1.0;
  }
  const int max_sweeps = 100;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < k; ++p) {
      for (int q = p + 1; q < k; ++q) {
        const double apq = A[static_cast<size_t>(p) * k + q];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) {
          max_off = abs_apq;
        }
        if (abs_apq <= rot_cutoff) {
          continue;
        }
        const double app = A[static_cast<size_t>(p) * k + p];
        const double aqq = A[static_cast<size_t>(q) * k + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[static_cast<size_t>(p) * k + p] = app - t * apq;
        A[static_cast<size_t>(q) * k + q] = aqq + t * apq;
        A[static_cast<size_t>(p) * k + q] = 0.0;
        A[static_cast<size_t>(q) * k + p] = 0.0;
        for (int r = 0; r < k; ++r) {
          if (r == p || r == q) {
            continue;
          }
          const double arp = A[static_cast<size_t>(r) * k + p];
          const double arq = A[static_cast<size_t>(r) * k + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          A[static_cast<size_t>(r) * k + p] = nrp;
          A[static_cast<size_t>(p) * k + r] = nrp;
          A[static_cast<size_t>(r) * k + q] = nrq;
          A[static_cast<size_t>(q) * k + r] = nrq;
        }
        for (int r = 0; r < k; ++r) {
          const double vrp = V[static_cast<size_t>(r) * k + p];
          const double vrq = V[static_cast<size_t>(r) * k + q];
          V[static_cast<size_t>(r) * k + p] = c * vrp - s * vrq;
          V[static_cast<size_t>(r) * k + q] = s * vrp + c * vrq;
        }
      }
    }
    if (max_off <= sweep_tol) {
      break;
    }
  }
  double max_eig = 0.0;
  for (int i = 0; i < k; ++i) {
    max_eig = std::max(max_eig, std::fabs(A[static_cast<size_t>(i) * k + i]));
  }
  const double cutoff = max_eig * 1e-12;
  std::vector<double> vt_b(static_cast<size_t>(k), 0.0);
  for (int i = 0; i < k; ++i) {
    double acc = 0.0;
    for (int r = 0; r < k; ++r) {
      acc += V[static_cast<size_t>(r) * k + i] * b[static_cast<size_t>(r)];
    }
    const double eig = A[static_cast<size_t>(i) * k + i];
    vt_b[static_cast<size_t>(i)] = (eig > cutoff) ? (acc / eig) : 0.0;
  }
  for (int r = 0; r < k; ++r) {
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
      acc += V[static_cast<size_t>(r) * k + i] * vt_b[static_cast<size_t>(i)];
    }
    (*out_x)[static_cast<size_t>(r)] = acc;
  }
  return true;
}

// Partial-pivoting Gaussian elimination on a K x K system; returns false if singular.
bool SolveDenseSystem(const std::vector<double>& A_in,
                      const std::vector<double>& b_in,
                      int k,
                      std::vector<double>* out_x) {
  out_x->assign(static_cast<size_t>(k), 0.0);
  if (k <= 0) {
    return true;
  }
  std::vector<double> M = A_in;
  std::vector<double> rhs = b_in;
  double max_diag = 0.0;
  for (int i = 0; i < k; ++i) {
    max_diag = std::max(max_diag, std::fabs(M[static_cast<size_t>(i) * k + i]));
  }
  const double eps = std::max(1e-15, max_diag * 1e-13);

  for (int col = 0; col < k; ++col) {
    int pivot_row = col;
    double best_val = std::fabs(M[static_cast<size_t>(col) * k + col]);
    for (int r = col + 1; r < k; ++r) {
      const double v = std::fabs(M[static_cast<size_t>(r) * k + col]);
      if (v > best_val) {
        best_val = v;
        pivot_row = r;
      }
    }
    if (!(best_val > eps)) {
      return false;
    }
    if (pivot_row != col) {
      for (int c = col; c < k; ++c) {
        std::swap(M[static_cast<size_t>(col) * k + c], M[static_cast<size_t>(pivot_row) * k + c]);
      }
      std::swap(rhs[static_cast<size_t>(col)], rhs[static_cast<size_t>(pivot_row)]);
    }
    const double piv = M[static_cast<size_t>(col) * k + col];
    for (int r = col + 1; r < k; ++r) {
      const double factor = M[static_cast<size_t>(r) * k + col] / piv;
      if (factor == 0.0) {
        continue;
      }
      M[static_cast<size_t>(r) * k + col] = 0.0;
      for (int c = col + 1; c < k; ++c) {
        M[static_cast<size_t>(r) * k + c] -= factor * M[static_cast<size_t>(col) * k + c];
      }
      rhs[static_cast<size_t>(r)] -= factor * rhs[static_cast<size_t>(col)];
    }
  }
  for (int r = k - 1; r >= 0; --r) {
    double acc = rhs[static_cast<size_t>(r)];
    for (int c = r + 1; c < k; ++c) {
      acc -= M[static_cast<size_t>(r) * k + c] * (*out_x)[static_cast<size_t>(c)];
    }
    const double val = acc / M[static_cast<size_t>(r) * k + r];
    if (!std::isfinite(val)) {
      return false;
    }
    (*out_x)[static_cast<size_t>(r)] = val;
  }
  return true;
}

std::vector<double> SolveRidgeGram(const std::vector<double>& gram,
                                   const std::vector<double>& rhs,
                                   int k,
                                   double alpha,
                                   bool non_negative,
                                   int max_iter,
                                   double tol) {
  std::vector<double> w(static_cast<size_t>(k), 0.0);
  if (k <= 0) {
    return w;
  }
  std::vector<double> reg = gram;
  for (int i = 0; i < k; ++i) {
    reg[static_cast<size_t>(i) * k + i] += alpha;
  }
  if (!non_negative) {
    if (!SolveDenseSystem(reg, rhs, k, &w)) {
      SolveSymmetricPseudoinverse(reg, rhs, k, &w);
    }
    return w;
  }

  // Warm-start from clamped unconstrained solve when well-conditioned.
  std::vector<double> w_unc;
  if (SolveDenseSystem(reg, rhs, k, &w_unc)) {
    for (int j = 0; j < k; ++j) {
      w[static_cast<size_t>(j)] = std::max(0.0, w_unc[static_cast<size_t>(j)]);
    }
  }

  std::vector<double> grad(static_cast<size_t>(k), 0.0);
  for (int i = 0; i < k; ++i) {
    double acc = -rhs[static_cast<size_t>(i)];
    const size_t row_off = static_cast<size_t>(i) * k;
    for (int j = 0; j < k; ++j) {
      acc += reg[row_off + j] * w[static_cast<size_t>(j)];
    }
    grad[static_cast<size_t>(i)] = acc;
  }

  for (int iter = 0; iter < max_iter; ++iter) {
    double max_delta = 0.0;
    for (int j = 0; j < k; ++j) {
      const double dj = reg[static_cast<size_t>(j) * k + j];
      if (!(dj > 0.0)) {
        continue;
      }
      const double old_w = w[static_cast<size_t>(j)];
      const double new_w = std::max(0.0, old_w - grad[static_cast<size_t>(j)] / dj);
      const double delta = new_w - old_w;
      if (delta != 0.0) {
        w[static_cast<size_t>(j)] = new_w;
        for (int i = 0; i < k; ++i) {
          grad[static_cast<size_t>(i)] += reg[static_cast<size_t>(i) * k + j] * delta;
        }
        max_delta = std::max(max_delta, std::fabs(delta));
      }
    }
    if (max_delta <= tol) {
      break;
    }
  }
  return w;
}

void CenterStats(double ws,
                 const std::vector<double>& ps,
                 double ys,
                 const std::vector<double>& gram,
                 const std::vector<double>& rhs,
                 int k,
                 bool fit_intercept,
                 std::vector<double>* out_gram_c,
                 std::vector<double>* out_rhs_c,
                 std::vector<double>* out_p_mean,
                 double* out_y_mean) {
  if (!fit_intercept || !(ws > 0.0)) {
    *out_gram_c = gram;
    *out_rhs_c = rhs;
    out_p_mean->assign(static_cast<size_t>(k), 0.0);
    *out_y_mean = 0.0;
    return;
  }
  out_p_mean->resize(static_cast<size_t>(k));
  for (int j = 0; j < k; ++j) {
    (*out_p_mean)[static_cast<size_t>(j)] = ps[static_cast<size_t>(j)] / ws;
  }
  const double ym = ys / ws;
  *out_y_mean = ym;
  out_gram_c->resize(static_cast<size_t>(k) * static_cast<size_t>(k));
  out_rhs_c->resize(static_cast<size_t>(k));
  for (int i = 0; i < k; ++i) {
    const double pmi = (*out_p_mean)[static_cast<size_t>(i)];
    (*out_rhs_c)[static_cast<size_t>(i)] = rhs[static_cast<size_t>(i)] - ws * ym * pmi;
    for (int j = i; j < k; ++j) {
      const double pmj = (*out_p_mean)[static_cast<size_t>(j)];
      const double gij = 0.5 * (gram[static_cast<size_t>(i) * k + j] + gram[static_cast<size_t>(j) * k + i]) -
                         ws * pmi * pmj;
      const double val = (i == j) ? std::max(0.0, gij) : gij;
      (*out_gram_c)[static_cast<size_t>(i) * k + j] = val;
      (*out_gram_c)[static_cast<size_t>(j) * k + i] = val;
    }
  }
}

double ValWeightedSSE(const std::vector<double>& w,
                      double intercept,
                      double ws,
                      const double* ps,
                      double ys,
                      double ysq,
                      const double* gram,
                      const double* rhs,
                      int k) {
  double quad = 0.0;
  double lin_py = 0.0;
  double lin_p = 0.0;
  for (int i = 0; i < k; ++i) {
    const double wi = w[static_cast<size_t>(i)];
    lin_py += wi * rhs[i];
    lin_p += wi * ps[i];
    const double* grow = gram + static_cast<size_t>(i) * k;
    double gw = 0.0;
    for (int j = 0; j < k; ++j) {
      gw += grow[j] * w[static_cast<size_t>(j)];
    }
    quad += wi * gw;
  }
  const double sse = quad + ws * intercept * intercept + ysq +
                     2.0 * intercept * lin_p - 2.0 * lin_py - 2.0 * intercept * ys;
  return std::max(0.0, sse);
}

RidgeFoldStats SliceFoldStats(const RidgeFoldStats& full, const std::vector<int>& kept) {
  RidgeFoldStats sub;
  sub.num_folds = full.num_folds;
  const int ks = static_cast<int>(kept.size());
  const int kf = full.num_members;
  sub.num_members = ks;
  sub.w_sum = full.w_sum;
  sub.y_sum = full.y_sum;
  sub.y_sq = full.y_sq;
  sub.p_sum.resize(static_cast<size_t>(sub.num_folds) * static_cast<size_t>(ks));
  sub.rhs.resize(static_cast<size_t>(sub.num_folds) * static_cast<size_t>(ks));
  sub.gram.resize(static_cast<size_t>(sub.num_folds) * static_cast<size_t>(ks) * static_cast<size_t>(ks));
  for (int f = 0; f < sub.num_folds; ++f) {
    const double* ps_f = full.p_sum.data() + static_cast<size_t>(f) * kf;
    const double* rhs_f = full.rhs.data() + static_cast<size_t>(f) * kf;
    const double* g_f = full.gram.data() + static_cast<size_t>(f) * kf * kf;
    double* ps_s = sub.p_sum.data() + static_cast<size_t>(f) * ks;
    double* rhs_s = sub.rhs.data() + static_cast<size_t>(f) * ks;
    double* g_s = sub.gram.data() + static_cast<size_t>(f) * ks * ks;
    for (int i = 0; i < ks; ++i) {
      const int ki = kept[static_cast<size_t>(i)];
      ps_s[i] = ps_f[ki];
      rhs_s[i] = rhs_f[ki];
      for (int j = 0; j < ks; ++j) {
        g_s[static_cast<size_t>(i) * ks + j] = g_f[static_cast<size_t>(ki) * kf + kept[static_cast<size_t>(j)]];
      }
    }
  }
  return sub;
}

struct SubsetFitResult {
  std::vector<double> weights;
  double intercept = 0.0;
  double best_alpha = 0.0;
  std::vector<double> cv_scores;
};

SubsetFitResult FitFromFoldStats(const RidgeFoldStats& stats,
                                 const std::vector<double>& alphas,
                                 bool non_negative,
                                 bool fit_intercept,
                                 int max_iter,
                                 double tol) {
  const int n_folds = stats.num_folds;
  const int k = stats.num_members;
  const size_t kk = static_cast<size_t>(k) * static_cast<size_t>(k);

  double w_tot = 0.0;
  double y_tot = 0.0;
  std::vector<double> p_tot(static_cast<size_t>(k), 0.0);
  std::vector<double> g_tot(kk, 0.0);
  std::vector<double> r_tot(static_cast<size_t>(k), 0.0);
  for (int f = 0; f < n_folds; ++f) {
    w_tot += stats.w_sum[static_cast<size_t>(f)];
    y_tot += stats.y_sum[static_cast<size_t>(f)];
    const double* pf = stats.p_sum.data() + static_cast<size_t>(f) * k;
    const double* rf = stats.rhs.data() + static_cast<size_t>(f) * k;
    const double* gf = stats.gram.data() + static_cast<size_t>(f) * kk;
    for (int j = 0; j < k; ++j) {
      p_tot[static_cast<size_t>(j)] += pf[j];
      r_tot[static_cast<size_t>(j)] += rf[j];
    }
    for (size_t idx = 0; idx < kk; ++idx) {
      g_tot[idx] += gf[idx];
    }
  }
  if (!(w_tot > 0.0)) {
    Log::Fatal("RidgeBlendFit: sum of sample_weight must be > 0.");
  }

  SubsetFitResult res;
  res.cv_scores.assign(alphas.size(), std::numeric_limits<double>::quiet_NaN());
  double best_alpha = alphas[0];

  if (alphas.size() > 1 && n_folds >= 2) {
    struct TrainSplit {
      int fold;
      double wt;
      std::vector<double> gc;
      std::vector<double> rc;
      std::vector<double> pm;
      double ym;
    };
    std::vector<TrainSplit> splits;
    splits.reserve(static_cast<size_t>(n_folds));
    for (int f = 0; f < n_folds; ++f) {
      const double wf = stats.w_sum[static_cast<size_t>(f)];
      const double wt = w_tot - wf;
      if (!(wt > 0.0) || !(wf > 0.0)) {
        continue;
      }
      std::vector<double> p_tr(static_cast<size_t>(k));
      std::vector<double> r_tr(static_cast<size_t>(k));
      std::vector<double> g_tr(kk);
      const double* pf = stats.p_sum.data() + static_cast<size_t>(f) * k;
      const double* rf = stats.rhs.data() + static_cast<size_t>(f) * k;
      const double* gf = stats.gram.data() + static_cast<size_t>(f) * kk;
      for (int j = 0; j < k; ++j) {
        p_tr[static_cast<size_t>(j)] = p_tot[static_cast<size_t>(j)] - pf[j];
        r_tr[static_cast<size_t>(j)] = r_tot[static_cast<size_t>(j)] - rf[j];
      }
      for (size_t idx = 0; idx < kk; ++idx) {
        g_tr[idx] = g_tot[idx] - gf[idx];
      }
      TrainSplit ts;
      ts.fold = f;
      ts.wt = wt;
      CenterStats(wt, p_tr, y_tot - stats.y_sum[static_cast<size_t>(f)], g_tr, r_tr,
                  k, fit_intercept, &ts.gc, &ts.rc, &ts.pm, &ts.ym);
      splits.push_back(std::move(ts));
    }

    double best_mse = std::numeric_limits<double>::infinity();
    for (size_t ai = 0; ai < alphas.size(); ++ai) {
      const double alpha = alphas[ai];
      double sse_total = 0.0;
      double val_w_total = 0.0;
      for (const TrainSplit& ts : splits) {
        const double scaled_alpha = alpha * ts.wt / std::max(w_tot, 1e-12);
        const std::vector<double> w_tr =
            SolveRidgeGram(ts.gc, ts.rc, k, scaled_alpha, non_negative, max_iter, tol);
        double b_tr = 0.0;
        if (fit_intercept) {
          double dot_pm = 0.0;
          for (int j = 0; j < k; ++j) {
            dot_pm += ts.pm[static_cast<size_t>(j)] * w_tr[static_cast<size_t>(j)];
          }
          b_tr = ts.ym - dot_pm;
        }
        const int f = ts.fold;
        sse_total += ValWeightedSSE(
            w_tr, b_tr, stats.w_sum[static_cast<size_t>(f)],
            stats.p_sum.data() + static_cast<size_t>(f) * k,
            stats.y_sum[static_cast<size_t>(f)],
            stats.y_sq[static_cast<size_t>(f)],
            stats.gram.data() + static_cast<size_t>(f) * kk,
            stats.rhs.data() + static_cast<size_t>(f) * k,
            k);
        val_w_total += stats.w_sum[static_cast<size_t>(f)];
      }
      const double mse = sse_total / std::max(val_w_total, 1e-12);
      res.cv_scores[ai] = mse;
      if (mse < best_mse) {
        best_mse = mse;
        best_alpha = alpha;
      }
    }
  }

  std::vector<double> gc, rc, pm;
  double ym = 0.0;
  CenterStats(w_tot, p_tot, y_tot, g_tot, r_tot, k, fit_intercept, &gc, &rc, &pm, &ym);
  res.weights = SolveRidgeGram(gc, rc, k, best_alpha, non_negative, max_iter, tol);
  if (fit_intercept) {
    double dot_pm = 0.0;
    for (int j = 0; j < k; ++j) {
      dot_pm += pm[static_cast<size_t>(j)] * res.weights[static_cast<size_t>(j)];
    }
    res.intercept = ym - dot_pm;
  } else {
    res.intercept = 0.0;
  }
  res.best_alpha = best_alpha;
  return res;
}

}  // namespace

int RidgeBlendDefaultNumAlphas() {
  return kDefaultNumAlphas;
}

void RidgeBlendComputeFoldStatsCPU(const double* member_preds,
                                   const double* y,
                                   const double* sample_weight,
                                   const double* p_ref,
                                   const double y_ref,
                                   const int64_t num_rows,
                                   const int num_members,
                                   const int num_folds,
                                   RidgeFoldStats* out_stats) {
  CHECK_NOTNULL(member_preds);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_stats);
  CHECK_GT(num_rows, 0);
  CHECK_GT(num_members, 0);
  CHECK_GT(num_folds, 0);

  const int k = num_members;
  const size_t kk = static_cast<size_t>(k) * static_cast<size_t>(k);
  out_stats->num_folds = num_folds;
  out_stats->num_members = k;
  out_stats->w_sum.assign(static_cast<size_t>(num_folds), 0.0);
  out_stats->p_sum.assign(static_cast<size_t>(num_folds) * static_cast<size_t>(k), 0.0);
  out_stats->y_sum.assign(static_cast<size_t>(num_folds), 0.0);
  out_stats->y_sq.assign(static_cast<size_t>(num_folds), 0.0);
  out_stats->gram.assign(static_cast<size_t>(num_folds) * kk, 0.0);
  out_stats->rhs.assign(static_cast<size_t>(num_folds) * static_cast<size_t>(k), 0.0);

  // Bound per-thread Gram workspace to <= 64 MiB for large K.
  const size_t per_thread_bytes =
      static_cast<size_t>(num_folds) * (kk + 2u * static_cast<size_t>(k) + 3u) * sizeof(double);
  constexpr size_t kMaxWorkspaceBytes = 64u * 1024u * 1024u;
  const int max_mem_threads =
      (per_thread_bytes > 0) ? static_cast<int>(std::max<size_t>(1, kMaxWorkspaceBytes / per_thread_bytes)) : 1;
  const int num_threads = std::max(1, std::min(OMP_NUM_THREADS(), max_mem_threads));
  std::vector<std::vector<double>> t_ws(static_cast<size_t>(num_threads),
                                        std::vector<double>(static_cast<size_t>(num_folds), 0.0));
  std::vector<std::vector<double>> t_ys(static_cast<size_t>(num_threads),
                                        std::vector<double>(static_cast<size_t>(num_folds), 0.0));
  std::vector<std::vector<double>> t_ysq(static_cast<size_t>(num_threads),
                                         std::vector<double>(static_cast<size_t>(num_folds), 0.0));
  std::vector<std::vector<double>> t_ps(static_cast<size_t>(num_threads),
                                        std::vector<double>(static_cast<size_t>(num_folds) * k, 0.0));
  std::vector<std::vector<double>> t_rhs(static_cast<size_t>(num_threads),
                                         std::vector<double>(static_cast<size_t>(num_folds) * k, 0.0));
  std::vector<std::vector<double>> t_gram(static_cast<size_t>(num_threads),
                                          std::vector<double>(static_cast<size_t>(num_folds) * kk, 0.0));
  std::vector<int> t_err(static_cast<size_t>(num_threads), 0);

  #pragma omp parallel num_threads(num_threads)
  {
    const int tid = omp_get_thread_num();
    double* l_ws = t_ws[static_cast<size_t>(tid)].data();
    double* l_ys = t_ys[static_cast<size_t>(tid)].data();
    double* l_ysq = t_ysq[static_cast<size_t>(tid)].data();
    double* l_ps = t_ps[static_cast<size_t>(tid)].data();
    double* l_rhs = t_rhs[static_cast<size_t>(tid)].data();
    double* l_gram = t_gram[static_cast<size_t>(tid)].data();
    int err = 0;

    #pragma omp for schedule(static)
    for (int64_t r = 0; r < num_rows; ++r) {
      if (err != 0) {
        continue;
      }
      const double yr_raw = y[r];
      if (!std::isfinite(yr_raw)) {
        err |= 2;
        continue;
      }
      const double wr = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      if (!std::isfinite(wr) || wr < 0.0) {
        err |= 4;
        continue;
      }
      const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(k);
      for (int j = 0; j < k; ++j) {
        if (!std::isfinite(row[j])) {
          err |= 1;
          break;
        }
      }
      if (err != 0 || wr == 0.0) {
        continue;
      }
      const double yr = yr_raw - y_ref;
      const int f = static_cast<int>(r % num_folds);
      l_ws[f] += wr;
      const double wyr = wr * yr;
      l_ys[f] += wyr;
      l_ysq[f] += wyr * yr;
      double* ps_f = l_ps + static_cast<size_t>(f) * k;
      double* rhs_f = l_rhs + static_cast<size_t>(f) * k;
      double* g_f = l_gram + static_cast<size_t>(f) * kk;
      for (int i = 0; i < k; ++i) {
        const double pi = row[i] - ((p_ref != nullptr) ? p_ref[i] : 0.0);
        const double wpi = wr * pi;
        ps_f[i] += wpi;
        rhs_f[i] += wpi * yr;
        double* g_row = g_f + static_cast<size_t>(i) * k;
        for (int j = i; j < k; ++j) {
          const double pj = row[j] - ((p_ref != nullptr) ? p_ref[j] : 0.0);
          g_row[j] += wpi * pj;
        }
      }
    }
    t_err[static_cast<size_t>(tid)] = err;
  }

  int any_err = 0;
  for (int e : t_err) {
    any_err |= e;
  }
  if ((any_err & 1) != 0) {
    Log::Fatal("RidgeBlendFit: member_predictions must contain only finite values.");
  }
  if ((any_err & 2) != 0) {
    Log::Fatal("RidgeBlendFit: y must contain only finite values.");
  }
  if ((any_err & 4) != 0) {
    Log::Fatal("RidgeBlendFit: sample_weight must be finite and non-negative.");
  }

  for (int tid = 0; tid < num_threads; ++tid) {
    for (int f = 0; f < num_folds; ++f) {
      out_stats->w_sum[static_cast<size_t>(f)] += t_ws[static_cast<size_t>(tid)][static_cast<size_t>(f)];
      out_stats->y_sum[static_cast<size_t>(f)] += t_ys[static_cast<size_t>(tid)][static_cast<size_t>(f)];
      out_stats->y_sq[static_cast<size_t>(f)] += t_ysq[static_cast<size_t>(tid)][static_cast<size_t>(f)];
    }
    for (size_t idx = 0; idx < out_stats->p_sum.size(); ++idx) {
      out_stats->p_sum[idx] += t_ps[static_cast<size_t>(tid)][idx];
      out_stats->rhs[idx] += t_rhs[static_cast<size_t>(tid)][idx];
    }
    for (size_t idx = 0; idx < out_stats->gram.size(); ++idx) {
      out_stats->gram[idx] += t_gram[static_cast<size_t>(tid)][idx];
    }
  }
  // Mirror upper triangle to lower triangle.
  for (int f = 0; f < num_folds; ++f) {
    double* g_f = out_stats->gram.data() + static_cast<size_t>(f) * kk;
    for (int i = 0; i < k; ++i) {
      for (int j = i + 1; j < k; ++j) {
        g_f[static_cast<size_t>(j) * k + i] = g_f[static_cast<size_t>(i) * k + j];
      }
    }
  }
}

void RidgeBlendPredictCPU(const double* member_preds,
                          const int64_t num_rows,
                          const int num_members,
                          const double* weights,
                          const double intercept,
                          double* out_preds) {
  CHECK_NOTNULL(member_preds);
  CHECK_NOTNULL(weights);
  CHECK_NOTNULL(out_preds);
  if (num_rows <= 0 || num_members <= 0) {
    return;
  }
  const int num_threads = std::max(1, OMP_NUM_THREADS());
  #pragma omp parallel for num_threads(num_threads) schedule(static) if (num_rows >= 2048)
  for (int64_t r = 0; r < num_rows; ++r) {
    const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(num_members);
    double acc = intercept;
    for (int j = 0; j < num_members; ++j) {
      acc += row[j] * weights[j];
    }
    out_preds[r] = acc;
  }
}

void RidgeBlendPredict(const double* member_preds,
                       const int64_t num_rows,
                       const int num_members,
                       const double* weights,
                       const double intercept,
                       const int device_type,
                       double* out_preds) {
  if (device_type == 1) {
    RidgeBlendPredictCPU(member_preds, num_rows, num_members, weights, intercept, out_preds);
    return;
  }
  if (device_type == 2) {
#ifdef USE_CUDA
    RidgeBlendPredictCUDA(member_preds, num_rows, num_members, weights, intercept, out_preds);
    return;
#else
    Log::Fatal("RidgeBlendPredict requested device='cuda', but Falcata was built without CUDA support.");
#endif  // USE_CUDA
  }
  if (device_type != 0) {
    Log::Fatal("RidgeBlendPredict invalid device_type %d (expected 0=auto, 1=cpu, 2=cuda)", device_type);
  }
#ifdef USE_CUDA
  // For auto mode, only use CUDA for predict when inputs are already on device;
  // host-pointer matvec is memory-bound and faster on OpenMP CPU than PCIe H2D+D2H.
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, member_preds) == cudaSuccess &&
      (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
    RidgeBlendPredictCUDA(member_preds, num_rows, num_members, weights, intercept, out_preds);
    return;
  }
  cudaGetLastError();
#endif  // USE_CUDA
  RidgeBlendPredictCPU(member_preds, num_rows, num_members, weights, intercept, out_preds);
}

void RidgeBlendFit(const double* member_preds,
                   const double* y,
                   const double* sample_weight,
                   const int64_t num_rows,
                   const int num_members,
                   const double* alphas,
                   const int num_alphas,
                   const int non_negative,
                   const double min_weight,
                   const int fit_intercept,
                   const int normalize_weights,
                   const int cv_folds,
                   const int max_iter,
                   const double tol,
                   const int device_type,
                   double* out_weights,
                   double* out_intercept,
                   int* out_kept_indices,
                   int* out_num_kept,
                   double* out_best_alpha,
                   const int out_cv_scores_len,
                   double* out_alphas,
                   double* out_cv_scores,
                   double* out_elapsed_ms) {
  const auto t0 = std::chrono::steady_clock::now();

  if (member_preds == nullptr || y == nullptr || out_weights == nullptr) {
    Log::Fatal("RidgeBlendFit: member_preds, y, and out_weights must be non-null.");
  }
  if (num_rows <= 0 || num_members <= 0) {
    Log::Fatal("RidgeBlendFit: num_rows (%" PRId64 ") and num_members (%d) must be > 0.",
               num_rows, num_members);
  }
  if (!std::isfinite(min_weight) || min_weight < 0.0 || min_weight >= 1.0) {
    Log::Fatal("RidgeBlendFit: min_weight must be in [0, 1), got %g.", min_weight);
  }
  if (cv_folds < 2 || cv_folds > 65535) {
    Log::Fatal("RidgeBlendFit: cv_folds must be in [2, 65535], got %d.", cv_folds);
  }
  if (max_iter <= 0 || !std::isfinite(tol) || tol < 0.0) {
    Log::Fatal("RidgeBlendFit: invalid max_iter (%d) or tol (%g).", max_iter, tol);
  }
  if (device_type < 0 || device_type > 2) {
    Log::Fatal("RidgeBlendFit: invalid device_type %d (expected 0=auto, 1=cpu, 2=cuda).", device_type);
  }

  std::vector<double> alpha_grid;
  if (alphas == nullptr) {
    alpha_grid = DefaultAlphaGrid();
  } else {
    if (num_alphas <= 0) {
      Log::Fatal("RidgeBlendFit: num_alphas must be > 0 when alphas is non-null, got %d.", num_alphas);
    }
    alpha_grid.assign(alphas, alphas + num_alphas);
    for (double a : alpha_grid) {
      if (!std::isfinite(a) || a < 0.0) {
        Log::Fatal("RidgeBlendFit: alphas must be finite and >= 0, got %g.", a);
      }
    }
  }
  if ((out_cv_scores != nullptr || out_alphas != nullptr) &&
      out_cv_scores_len < static_cast<int>(alpha_grid.size())) {
    Log::Fatal("RidgeBlendFit: out_cv_scores_len (%d) < effective num_alphas (%zu).",
               out_cv_scores_len, alpha_grid.size());
  }

  const int n_folds = static_cast<int>(std::min<int64_t>(cv_folds, num_rows));
  const bool nn = (non_negative != 0);
  const bool fi = (fit_intercept != 0);
  const bool nw = (normalize_weights != 0);

  bool use_cuda = false;
  if (device_type == 2) {
#ifdef USE_CUDA
    use_cuda = true;
#else
    Log::Fatal("RidgeBlendFit requested device='cuda', but Falcata was built without CUDA support.");
#endif  // USE_CUDA
  } else if (device_type == 0) {
#ifdef USE_CUDA
    if (num_rows * static_cast<int64_t>(num_members) >= 65536) {
      int device_count = 0;
      if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
        use_cuda = true;
      }
    }
#endif  // USE_CUDA
  }

  // Shift by a finite reference row when fit_intercept is enabled to eliminate catastrophic
  // cancellation on large-offset targets/predictions (e.g., y = 1e7 + signal) and make constant
  // targets yield bitwise-zero centered RHS on both CPU and CUDA.
  std::vector<double> p_ref_vec;
  const double* p_ref = nullptr;
  double y_ref = 0.0;
  if (fi) {
    bool host_readable = true;
#ifdef USE_CUDA
    auto is_dev = [](const void* ptr) {
      if (ptr == nullptr) return false;
      cudaPointerAttributes a{};
      if (cudaPointerGetAttributes(&a, ptr) != cudaSuccess) {
        cudaGetLastError();
        return false;
      }
      return a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged;
    };
    host_readable = !is_dev(member_preds) && !is_dev(y) && !is_dev(sample_weight);
#endif  // USE_CUDA
    if (host_readable) {
      for (int64_t r = 0; r < num_rows; ++r) {
        const double wr = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        if (!std::isfinite(wr) || wr <= 0.0) continue;
        const double yr = y[r];
        if (!std::isfinite(yr)) continue;
        const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(num_members);
        bool ok = true;
        for (int j = 0; j < num_members; ++j) {
          if (!std::isfinite(row[j])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          p_ref_vec.assign(row, row + num_members);
          p_ref = p_ref_vec.data();
          y_ref = yr;
          break;
        }
      }
    }
#ifdef USE_CUDA
    if (!host_readable) {
      // Device-resident inputs: sample row 0 as reference if finite.
      p_ref_vec.resize(static_cast<size_t>(num_members));
      double y0 = 0.0;
      if (cudaMemcpy(p_ref_vec.data(), member_preds, static_cast<size_t>(num_members) * sizeof(double),
                     cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(&y0, y, sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess &&
          std::isfinite(y0)) {
        bool ok = true;
        for (int j = 0; j < num_members; ++j) {
          if (!std::isfinite(p_ref_vec[static_cast<size_t>(j)])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          p_ref = p_ref_vec.data();
          y_ref = y0;
        }
      }
    }
#endif  // USE_CUDA
  }

  RidgeFoldStats stats;
  if (use_cuda) {
#ifdef USE_CUDA
    RidgeBlendComputeFoldStatsCUDA(member_preds, y, sample_weight, p_ref, y_ref,
                                   num_rows, num_members, n_folds, &stats);
#endif  // USE_CUDA
  } else {
    RidgeBlendComputeFoldStatsCPU(member_preds, y, sample_weight, p_ref, y_ref,
                                  num_rows, num_members, n_folds, &stats);
  }

  SubsetFitResult fit_res = FitFromFoldStats(stats, alpha_grid, nn, fi, max_iter, tol);

  const int k = num_members;
  double total_abs = 0.0;
  for (int j = 0; j < k; ++j) {
    total_abs += std::fabs(fit_res.weights[static_cast<size_t>(j)]);
  }

  std::vector<double> w_full(static_cast<size_t>(k), 0.0);
  double intercept_shifted = fit_res.intercept;
  double best_alpha = fit_res.best_alpha;
  std::vector<double> cv_scores = fit_res.cv_scores;

  if (total_abs > 0.0) {
    std::vector<int> kept;
    kept.reserve(static_cast<size_t>(k));
    if (min_weight > 0.0) {
      for (int j = 0; j < k; ++j) {
        if (std::fabs(fit_res.weights[static_cast<size_t>(j)]) / total_abs >= min_weight) {
          kept.push_back(j);
        }
      }
      if (kept.empty()) {
        int best_j = 0;
        for (int j = 1; j < k; ++j) {
          if (std::fabs(fit_res.weights[static_cast<size_t>(j)]) >
              std::fabs(fit_res.weights[static_cast<size_t>(best_j)])) {
            best_j = j;
          }
        }
        kept.push_back(best_j);
      }
    } else {
      for (int j = 0; j < k; ++j) {
        if (std::fabs(fit_res.weights[static_cast<size_t>(j)]) > 0.0) {
          kept.push_back(j);
        }
      }
    }

    if (!kept.empty() && static_cast<int>(kept.size()) < k) {
      // Zero extra passes over N rows: slice precomputed fold sufficient statistics directly.
      const RidgeFoldStats sub_stats = SliceFoldStats(stats, kept);
      const SubsetFitResult sub_res = FitFromFoldStats(sub_stats, alpha_grid, nn, fi, max_iter, tol);
      for (size_t i = 0; i < kept.size(); ++i) {
        w_full[static_cast<size_t>(kept[i])] = sub_res.weights[i];
      }
      intercept_shifted = sub_res.intercept;
      best_alpha = sub_res.best_alpha;
      cv_scores = sub_res.cv_scores;
    } else {
      w_full = fit_res.weights;
    }
  }

  std::vector<int> final_kept;
  final_kept.reserve(static_cast<size_t>(k));
  double w_sum = 0.0;
  double w_abs_sum = 0.0;
  for (int j = 0; j < k; ++j) {
    const double wj = w_full[static_cast<size_t>(j)];
    if (std::fabs(wj) > 0.0) {
      final_kept.push_back(j);
      w_sum += wj;
      w_abs_sum += std::fabs(wj);
    } else {
      w_full[static_cast<size_t>(j)] = 0.0;
    }
  }

  if (nw && !final_kept.empty()) {
    if (!(w_sum > 1e-12 * std::max(1.0, w_abs_sum))) {
      Log::Fatal("RidgeBlendFit: normalize_weights requires a strictly positive sum of active weights, got %g.",
                 w_sum);
    }
    for (int j = 0; j < k; ++j) {
      w_full[static_cast<size_t>(j)] /= w_sum;
    }
    if (fi) {
      // Recompute exact optimal shifted intercept from sufficient statistics (zero row scan).
      double total_w = 0.0;
      double total_y = 0.0;
      std::vector<double> total_p(static_cast<size_t>(k), 0.0);
      for (int f = 0; f < n_folds; ++f) {
        total_w += stats.w_sum[static_cast<size_t>(f)];
        total_y += stats.y_sum[static_cast<size_t>(f)];
        const double* pf = stats.p_sum.data() + static_cast<size_t>(f) * k;
        for (int j = 0; j < k; ++j) {
          total_p[static_cast<size_t>(j)] += pf[j];
        }
      }
      double dot_pw = 0.0;
      for (int j = 0; j < k; ++j) {
        dot_pw += total_p[static_cast<size_t>(j)] * w_full[static_cast<size_t>(j)];
      }
      intercept_shifted = (total_y - dot_pw) / total_w;
    }
  }

  // Map intercept back from shifted coordinates: y = y_ref + b_shifted + (P - p_ref) w
  //                                                = (y_ref + b_shifted - dot(p_ref, w)) + P w.
  double intercept = intercept_shifted;
  if (fi && p_ref != nullptr) {
    double dot_pref_w = 0.0;
    for (int j = 0; j < k; ++j) {
      dot_pref_w += p_ref[j] * w_full[static_cast<size_t>(j)];
    }
    intercept = (y_ref - dot_pref_w) + intercept_shifted;
  }

  for (int j = 0; j < k; ++j) {
    out_weights[j] = w_full[static_cast<size_t>(j)];
  }
  if (out_intercept != nullptr) {
    *out_intercept = intercept;
  }
  if (out_kept_indices != nullptr) {
    for (size_t i = 0; i < final_kept.size(); ++i) {
      out_kept_indices[i] = final_kept[i];
    }
  }
  if (out_num_kept != nullptr) {
    *out_num_kept = static_cast<int>(final_kept.size());
  }
  if (out_best_alpha != nullptr) {
    *out_best_alpha = best_alpha;
  }
  if (out_alphas != nullptr) {
    for (size_t i = 0; i < alpha_grid.size(); ++i) {
      out_alphas[i] = alpha_grid[i];
    }
  }
  if (out_cv_scores != nullptr) {
    for (size_t i = 0; i < cv_scores.size(); ++i) {
      out_cv_scores[i] = cv_scores[i];
    }
  }
  if (out_elapsed_ms != nullptr) {
    const auto t1 = std::chrono::steady_clock::now();
    *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
}

}  // namespace Falcata
