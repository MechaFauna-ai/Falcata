/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_RFF_KERNEL_HPP_
#define FALCATA_SRC_IO_RFF_KERNEL_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace Falcata {

namespace rff_detail {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kStdClip = 6.0;
constexpr double kMinStd = 1e-12;
constexpr int kMaxTotalFeatures = 4096;
constexpr int kMinRff = 8;
constexpr int kMaxRff = 2048;

inline uint64_t SplitMix64Next(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline double SplitMix64Uniform01(uint64_t* state) {
  // 53 bits of precision in (0, 1)
  const uint64_t bits = SplitMix64Next(state) >> 11;
  return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
}

inline double SplitMix64Normal(uint64_t* state, bool* has_spare, double* spare) {
  if (*has_spare) {
    *has_spare = false;
    return *spare;
  }
  const double u1 = std::max(SplitMix64Uniform01(state), 1e-300);
  const double u2 = SplitMix64Uniform01(state);
  const double r = std::sqrt(-2.0 * std::log(u1));
  const double theta = kTwoPi * u2;
  *spare = r * std::sin(theta);
  *has_spare = true;
  return r * std::cos(theta);
}

inline int EffectiveRffThreads(int num_threads) {
  if (num_threads > 0) return num_threads;
  const int nt = OMP_NUM_THREADS();
  return (nt > 0) ? nt : 1;
}

inline double StableSigmoid(double z) {
  if (z >= 0.0) {
    const double ez = std::exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const double ez = std::exp(z);
  return ez / (1.0 + ez);
}

inline double StableBinaryLogLoss(double z, double y) {
  const double az = std::fabs(z);
  const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-az))) : std::log1p(std::exp(-az));
  return sp - y * z;
}

/*!
 * \brief Solve symmetric positive definite system A * x = rhs via lower-triangular Cholesky.
 *        A is stored row-major (only lower triangle read); retries with tiny diagonal jitter
 *        if A is numerically near-singular.
 */
inline bool SolveCholeskyLower(const std::vector<double>& A_lower,
                               size_t P,
                               const std::vector<double>& rhs,
                               std::vector<double>* out_x) {
  out_x->assign(P, 0.0);
  if (P == 0) return true;
  static constexpr double kJitters[4] = {0.0, 1e-10, 1e-8, 1e-6};
  std::vector<double> L(P * P, 0.0);
  for (double jitter : kJitters) {
    bool ok = true;
    for (size_t i = 0; i < P; ++i) {
      const double* Ai = A_lower.data() + i * P;
      double* Li = L.data() + i * P;
      for (size_t j = 0; j <= i; ++j) {
        const double* Lj = L.data() + j * P;
        double sum = Ai[j] + ((i == j) ? jitter : 0.0);
        for (size_t k = 0; k < j; ++k) {
          sum -= Li[k] * Lj[k];
        }
        if (i == j) {
          if (!(sum > 0.0) || !std::isfinite(sum)) {
            ok = false;
            break;
          }
          Li[j] = std::sqrt(sum);
        } else {
          Li[j] = sum / Lj[j];
        }
      }
      if (!ok) break;
    }
    if (!ok) continue;

    // Forward substitution: L y = rhs
    std::vector<double> y(P, 0.0);
    for (size_t i = 0; i < P; ++i) {
      const double* Li = L.data() + i * P;
      double sum = rhs[i];
      for (size_t k = 0; k < i; ++k) sum -= Li[k] * y[k];
      y[i] = sum / Li[i];
    }
    // Backward substitution: L^T x = y
    for (size_t ii = P; ii > 0; --ii) {
      const size_t i = ii - 1;
      double sum = y[i];
      for (size_t k = i + 1; k < P; ++k) sum -= L[k * P + i] * (*out_x)[k];
      const double val = sum / L[i * P + i];
      if (!std::isfinite(val)) {
        ok = false;
        break;
      }
      (*out_x)[i] = val;
    }
    if (ok) return true;
  }
  return false;
}

/*!
 * \brief Compute feature row z[0..P-1] = [1, x_std[0..D-1], scale * cos(W x_std + b)] for one input row.
 */
inline void TransformRow(const float* x_row,
                         int32_t D,
                         int32_t K,
                         const double* mu,
                         const double* inv_sd,
                         const double* W,
                         const double* b,
                         double scale_rff,
                         double* out_z) {
  out_z[0] = 1.0;
  double* x_std = out_z + 1;
  for (int32_t j = 0; j < D; ++j) {
    const double xv = static_cast<double>(x_row[j]);
    if (!std::isfinite(xv) || inv_sd[j] == 0.0) {
      x_std[j] = 0.0;
    } else {
      double s = (xv - mu[j]) * inv_sd[j];
      if (s > kStdClip) s = kStdClip;
      else if (s < -kStdClip) s = -kStdClip;
      x_std[j] = s;
    }
  }
  double* z_rff = out_z + 1 + D;
  for (int32_t k = 0; k < K; ++k) {
    const double* Wk = W + static_cast<size_t>(k) * static_cast<size_t>(D);
    double dot = b[k];
    for (int32_t j = 0; j < D; ++j) {
      dot += Wk[j] * x_std[j];
    }
    z_rff[k] = scale_rff * std::cos(dot);
  }
}

inline size_t CheckedMulSize(size_t a, size_t b, size_t max_elems, const char* caller) {
  if (a > 0 && b > max_elems / a) {
    Log::Fatal("%s: buffer size (%zu x %zu) overflows allocation limit", caller, a, b);
  }
  return a * b;
}

inline void ComputeColumnStatsParallel(const float* X,
                                       const double* sample_weight,
                                       int64_t n_rows,
                                       int32_t D,
                                       int nthreads,
                                       double* out_mu,
                                       double* out_inv_sd,
                                       int32_t* out_active_cols) {
  const int eff_t = std::min<int>(nthreads, static_cast<int>(D));
  std::vector<int32_t> is_active(static_cast<size_t>(D), 0);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(static)
  for (int32_t j = 0; j < D; ++j) {
    OMP_LOOP_EX_BEGIN();
    int64_t cnt = 0;
    double mean = 0.0;
    double m2 = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (sample_weight != nullptr && !(sample_weight[i] > 0.0)) continue;
      const double v = static_cast<double>(X[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(j)]);
      if (!std::isfinite(v)) continue;
      ++cnt;
      const double delta = v - mean;
      mean += delta / static_cast<double>(cnt);
      const double delta2 = v - mean;
      m2 += delta * delta2;
    }
    if (cnt <= 1 || !std::isfinite(mean) || !std::isfinite(m2)) {
      out_mu[j] = (cnt >= 1 && std::isfinite(mean)) ? mean : 0.0;
      out_inv_sd[j] = 0.0;
      is_active[static_cast<size_t>(j)] = 0;
    } else {
      const double var = m2 / static_cast<double>(cnt);
      const double sd = (var > 0.0) ? std::sqrt(var) : 0.0;
      out_mu[j] = mean;
      if (sd > kMinStd && std::isfinite(sd)) {
        out_inv_sd[j] = 1.0 / sd;
        is_active[static_cast<size_t>(j)] = 1;
      } else {
        out_inv_sd[j] = 0.0;
        is_active[static_cast<size_t>(j)] = 0;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  int32_t active = 0;
  for (int32_t j = 0; j < D; ++j) active += is_active[static_cast<size_t>(j)];
  *out_active_cols = active;
}

inline void BuildFoldGramsRegressionParallel(const float* X,
                                             const double* y,
                                             const double* sample_weight,
                                             int32_t D,
                                             int32_t K,
                                             size_t P,
                                             const double* mu,
                                             const double* inv_sd,
                                             const double* W,
                                             const double* b,
                                             double scale_rff,
                                             const std::vector<std::vector<int64_t>>& fold_rows,
                                             int nthreads,
                                             std::vector<std::vector<double>>* fold_G,
                                             std::vector<std::vector<double>>* fold_rhs) {
  const size_t F = fold_rows.size();
  fold_G->assign(F, std::vector<double>(P * P, 0.0));
  fold_rhs->assign(F, std::vector<double>(P, 0.0));
  const int eff_t = std::min<int>(nthreads, static_cast<int>(F));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(dynamic)
  for (int fi = 0; fi < static_cast<int>(F); ++fi) {
    OMP_LOOP_EX_BEGIN();
    const auto& rows = fold_rows[static_cast<size_t>(fi)];
    double* G = (*fold_G)[static_cast<size_t>(fi)].data();
    double* rhs = (*fold_rhs)[static_cast<size_t>(fi)].data();
    std::vector<double> z(P, 0.0);
    for (int64_t idx : rows) {
      const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
      if (wi == 0.0) continue;
      TransformRow(X + static_cast<size_t>(idx) * static_cast<size_t>(D),
                   D, K, mu, inv_sd, W, b, scale_rff, z.data());
      const double wy = wi * y[idx];
      for (size_t r = 0; r < P; ++r) {
        const double zr = z[r];
        rhs[r] += wy * zr;
        const double wzr = wi * zr;
        double* Gr = G + r * P;
        for (size_t c = 0; c <= r; ++c) {
          Gr[c] += wzr * z[c];
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void EvalRegressionFoldsParallel(const float* X,
                                        const double* y,
                                        const double* sample_weight,
                                        int32_t D,
                                        int32_t K,
                                        size_t P,
                                        const double* mu,
                                        const double* inv_sd,
                                        const double* W,
                                        const double* b,
                                        double scale_rff,
                                        const std::vector<std::vector<int64_t>>& fold_rows,
                                        const std::vector<double>& fold_w,
                                        const std::vector<std::vector<double>>& fold_G,
                                        const std::vector<std::vector<double>>& fold_rhs,
                                        const std::vector<double>& lam_grid,
                                        int nthreads,
                                        std::vector<std::vector<std::vector<double>>>* fold_weights_out,
                                        std::vector<double>* fold_lam_se,
                                        std::vector<double>* fold_lam_w) {
  const size_t F = fold_rows.size();
  const size_t L = lam_grid.size();
  fold_weights_out->assign(F, std::vector<std::vector<double>>(L, std::vector<double>(P, 0.0)));
  fold_lam_se->assign(F * L, 0.0);
  fold_lam_w->assign(F * L, 0.0);
  const int eff_t = std::min<int>(nthreads, static_cast<int>(F));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(dynamic)
  for (int fi = 0; fi < static_cast<int>(F); ++fi) {
    OMP_LOOP_EX_BEGIN();
    const size_t f = static_cast<size_t>(fi);
    // Sum complementary fold weights and Gram matrices directly (avoids catastrophic cancellation
    // when one fold dominates total_w, e.g. 1e20 vs 1.0).
    double tr_w = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != f) tr_w += fold_w[fj];
    }
    if (!(tr_w > 0.0)) continue;
    const double inv_tr_w = 1.0 / tr_w;
    std::vector<double> A_base(P * P, 0.0);
    std::vector<double> rhs_tr(P, 0.0);
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj == f) continue;
      for (size_t r = 0; r < P; ++r) {
        rhs_tr[r] += fold_rhs[fj][r];
        const double* Gfj_r = fold_G[fj].data() + r * P;
        double* Ab_r = A_base.data() + r * P;
        for (size_t c = 0; c <= r; ++c) {
          Ab_r[c] += Gfj_r[c];
        }
      }
    }
    for (size_t r = 0; r < P; ++r) {
      rhs_tr[r] *= inv_tr_w;
      double* Ab_r = A_base.data() + r * P;
      for (size_t c = 0; c <= r; ++c) {
        Ab_r[c] *= inv_tr_w;
      }
    }
    std::vector<double> A_work(P * P, 0.0);
    std::vector<uint8_t> solved(L, 0u);
    for (size_t li = 0; li < L; ++li) {
      const double lam = lam_grid[li];
      for (size_t r = 0; r < P; ++r) {
        for (size_t c = 0; c <= r; ++c) {
          A_work[r * P + c] = A_base[r * P + c];
        }
        A_work[r * P + r] += (r == 0) ? 1e-12 : lam;
      }
      if (SolveCholeskyLower(A_work, P, rhs_tr, &(*fold_weights_out)[f][li])) {
        solved[li] = 1u;
      } else {
        // Fallback to intercept-only mean.
        std::fill((*fold_weights_out)[f][li].begin(), (*fold_weights_out)[f][li].end(), 0.0);
        (*fold_weights_out)[f][li][0] = rhs_tr[0];
        solved[li] = 1u;
      }
    }
    // Single validation pass over fold f evaluating all L lambdas at once.
    std::vector<double> z(P, 0.0);
    const auto& rows = fold_rows[f];
    for (int64_t idx : rows) {
      const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
      if (wi == 0.0) continue;
      TransformRow(X + static_cast<size_t>(idx) * static_cast<size_t>(D),
                   D, K, mu, inv_sd, W, b, scale_rff, z.data());
      const double yi = y[idx];
      for (size_t li = 0; li < L; ++li) {
        if (solved[li] == 0u) continue;
        const auto& wvec = (*fold_weights_out)[f][li];
        double pred = 0.0;
        for (size_t p = 0; p < P; ++p) pred += wvec[p] * z[p];
        const double diff = pred - yi;
        (*fold_lam_se)[f * L + li] += wi * diff * diff;
        (*fold_lam_w)[f * L + li] += wi;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void WriteRegressionOofParallel(const float* X,
                                       int32_t D,
                                       int32_t K,
                                       size_t P,
                                       const double* mu,
                                       const double* inv_sd,
                                       const double* W,
                                       const double* b,
                                       double scale_rff,
                                       const std::vector<std::vector<int64_t>>& fold_rows,
                                       const std::vector<std::vector<std::vector<double>>>& fold_weights,
                                       size_t best_li,
                                       int nthreads,
                                       double* out_oof) {
  const size_t F = fold_rows.size();
  const int eff_t = std::min<int>(nthreads, static_cast<int>(F));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(dynamic)
  for (int fi = 0; fi < static_cast<int>(F); ++fi) {
    OMP_LOOP_EX_BEGIN();
    const size_t f = static_cast<size_t>(fi);
    const auto& wvec = fold_weights[f][best_li];
    std::vector<double> z(P, 0.0);
    for (int64_t idx : fold_rows[f]) {
      TransformRow(X + static_cast<size_t>(idx) * static_cast<size_t>(D),
                   D, K, mu, inv_sd, W, b, scale_rff, z.data());
      double pred = 0.0;
      for (size_t p = 0; p < P; ++p) pred += wvec[p] * z[p];
      out_oof[idx] = pred;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void TransformMatrixParallel(const float* X,
                                    int64_t n_rows,
                                    int32_t D,
                                    int32_t K,
                                    size_t P,
                                    const double* mu,
                                    const double* inv_sd,
                                    const double* W,
                                    const double* b,
                                    double scale_rff,
                                    int nthreads,
                                    std::vector<double>* out_Z) {
  const size_t max_elems = std::min<size_t>(std::numeric_limits<size_t>::max(), out_Z->max_size());
  const size_t total_elems = CheckedMulSize(static_cast<size_t>(n_rows), P, max_elems, "FLC_RFFKernelFitCV");
  out_Z->resize(total_elems);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t i = 0; i < n_rows; ++i) {
    OMP_LOOP_EX_BEGIN();
    TransformRow(X + static_cast<size_t>(i) * static_cast<size_t>(D),
                 D, K, mu, inv_sd, W, b, scale_rff,
                 out_Z->data() + static_cast<size_t>(i) * P);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

/*!
 * \brief Fit L2-regularized Kernel Logistic Regression via damped Newton-Cholesky (IRLS)
 *        on all rows except excluded_fold (if excluded_fold >= 0).
 */
inline void FitBinaryLogisticCore(const double* Z,
                                  const double* y_bin,
                                  const double* sample_weight,
                                  const int32_t* fold_idx_arr,
                                  int64_t n_rows,
                                  size_t P,
                                  int32_t excluded_fold,
                                  double tr_w,
                                  double lambda,
                                  int max_iter,
                                  double tol,
                                  std::vector<double>* w_io) {
  const double inv_w = 1.0 / tr_w;
  // Check class balance on training rows.
  double pos_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    if (excluded_fold >= 0 && fold_idx_arr[i] == excluded_fold) continue;
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    pos_w += wi * y_bin[i];
  }
  const double p_bar = std::max(1e-6, std::min(1.0 - 1e-6, pos_w * inv_w));
  if (pos_w <= 0.0 || pos_w >= tr_w) {
    std::fill(w_io->begin(), w_io->end(), 0.0);
    (*w_io)[0] = std::log(p_bar / (1.0 - p_bar));
    return;
  }

  auto eval_obj = [&](const std::vector<double>& wvec) -> double {
    double loss = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (excluded_fold >= 0 && fold_idx_arr[i] == excluded_fold) continue;
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) continue;
      const double* zi = Z + static_cast<size_t>(i) * P;
      double eta = 0.0;
      for (size_t p = 0; p < P; ++p) eta += wvec[p] * zi[p];
      loss += wi * StableBinaryLogLoss(eta, y_bin[i]);
    }
    double reg = 0.0;
    for (size_t p = 1; p < P; ++p) reg += wvec[p] * wvec[p];
    return loss * inv_w + 0.5 * lambda * reg;
  };

  std::vector<double> grad(P, 0.0);
  std::vector<double> H(P * P, 0.0);
  std::vector<double> step(P, 0.0);
  std::vector<double> w_try(P, 0.0);
  double cur_obj = eval_obj(*w_io);

  for (int it = 0; it < max_iter; ++it) {
    std::fill(grad.begin(), grad.end(), 0.0);
    std::fill(H.begin(), H.end(), 0.0);
    for (int64_t i = 0; i < n_rows; ++i) {
      if (excluded_fold >= 0 && fold_idx_arr[i] == excluded_fold) continue;
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) continue;
      const double* zi = Z + static_cast<size_t>(i) * P;
      double eta = 0.0;
      for (size_t p = 0; p < P; ++p) eta += (*w_io)[p] * zi[p];
      const double pi = StableSigmoid(eta);
      const double gi = wi * (pi - y_bin[i]);
      const double hi = wi * std::max(pi * (1.0 - pi), 1e-12);
      for (size_t r = 0; r < P; ++r) {
        const double zr = zi[r];
        grad[r] += gi * zr;
        const double hzr = hi * zr;
        double* Hr = H.data() + r * P;
        for (size_t c = 0; c <= r; ++c) {
          Hr[c] += hzr * zi[c];
        }
      }
    }
    double g_norm = 0.0;
    for (size_t r = 0; r < P; ++r) {
      grad[r] = grad[r] * inv_w + ((r == 0) ? 0.0 : lambda * (*w_io)[r]);
      g_norm = std::max(g_norm, std::fabs(grad[r]));
      for (size_t c = 0; c <= r; ++c) {
        H[r * P + c] *= inv_w;
      }
      H[r * P + r] += (r == 0) ? 1e-8 : lambda;
    }
    if (g_norm <= tol) break;

    if (!SolveCholeskyLower(H, P, grad, &step)) {
      for (size_t r = 0; r < P; ++r) {
        step[r] = grad[r] / std::max(H[r * P + r], 1e-6);
      }
    }
    double dir_deriv = 0.0;
    for (size_t r = 0; r < P; ++r) dir_deriv -= grad[r] * step[r];
    if (!(dir_deriv < 0.0)) {
      for (size_t r = 0; r < P; ++r) step[r] = grad[r] / std::max(H[r * P + r], 1e-6);
      dir_deriv = 0.0;
      for (size_t r = 0; r < P; ++r) dir_deriv -= grad[r] * step[r];
    }

    double alpha = 1.0;
    bool accepted = false;
    double max_delta = 0.0;
    for (int ls = 0; ls < 20; ++ls) {
      for (size_t r = 0; r < P; ++r) w_try[r] = (*w_io)[r] - alpha * step[r];
      const double next_obj = eval_obj(w_try);
      if (std::isfinite(next_obj) && next_obj <= cur_obj + 1e-4 * alpha * dir_deriv + 1e-12) {
        max_delta = 0.0;
        for (size_t r = 0; r < P; ++r) max_delta = std::max(max_delta, std::fabs(w_try[r] - (*w_io)[r]));
        w_io->swap(w_try);
        cur_obj = next_obj;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted || max_delta <= tol) break;
  }
}

inline void EvalBinaryFoldsParallel(const double* Z,
                                    const double* y_bin,
                                    const double* sample_weight,
                                    const int32_t* fold_idx_arr,
                                    int64_t n_rows,
                                    size_t P,
                                    const std::vector<std::vector<int64_t>>& fold_rows,
                                    const std::vector<double>& fold_w,
                                    const std::vector<double>& lam_grid_desc,
                                    int max_iter,
                                    int nthreads,
                                    std::vector<std::vector<std::vector<double>>>* fold_weights_out,
                                    std::vector<double>* fold_lam_loss,
                                    std::vector<double>* fold_lam_w) {
  const size_t F = fold_rows.size();
  const size_t L = lam_grid_desc.size();
  fold_weights_out->assign(F, std::vector<std::vector<double>>(L, std::vector<double>(P, 0.0)));
  fold_lam_loss->assign(F * L, 0.0);
  fold_lam_w->assign(F * L, 0.0);
  const int eff_t = std::min<int>(nthreads, static_cast<int>(F));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(dynamic)
  for (int fi = 0; fi < static_cast<int>(F); ++fi) {
    OMP_LOOP_EX_BEGIN();
    const size_t f = static_cast<size_t>(fi);
    double tr_w = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != f) tr_w += fold_w[fj];
    }
    if (!(tr_w > 0.0)) continue;
    // Initialize warm start from training log-odds.
    double pos_w = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (fold_idx_arr[i] == fi) continue;
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      pos_w += wi * y_bin[i];
    }
    const double p_bar = std::max(1e-6, std::min(1.0 - 1e-6, pos_w / tr_w));
    std::vector<double> w_cur(P, 0.0);
    w_cur[0] = std::log(p_bar / (1.0 - p_bar));
    for (size_t li = 0; li < L; ++li) {
      FitBinaryLogisticCore(Z, y_bin, sample_weight, fold_idx_arr, n_rows, P, fi, tr_w,
                            lam_grid_desc[li], max_iter, 1e-6, &w_cur);
      (*fold_weights_out)[f][li] = w_cur;
      double loss_sum = 0.0;
      double w_sum = 0.0;
      for (int64_t idx : fold_rows[f]) {
        const double wi = (sample_weight != nullptr) ? sample_weight[idx] : 1.0;
        if (wi == 0.0) continue;
        const double* zi = Z + static_cast<size_t>(idx) * P;
        double eta = 0.0;
        for (size_t p = 0; p < P; ++p) eta += w_cur[p] * zi[p];
        loss_sum += wi * StableBinaryLogLoss(eta, y_bin[idx]);
        w_sum += wi;
      }
      (*fold_lam_loss)[f * L + li] = loss_sum;
      (*fold_lam_w)[f * L + li] = w_sum;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void PredictSerialOrParallel(const float* X,
                                    int64_t n_rows,
                                    int32_t D,
                                    int32_t K,
                                    const double* mu,
                                    const double* inv_sd,
                                    const double* W,
                                    const double* b,
                                    const double* weights,
                                    int nthreads,
                                    double* out_preds) {
  const double scale_rff = std::sqrt(2.0 / static_cast<double>(K));
  const double bias = weights[0];
  const double* w_lin = weights + 1;
  const double* w_rff = weights + 1 + D;
  if (n_rows < 64 || nthreads <= 1) {
    std::vector<double> x_std(static_cast<size_t>(D), 0.0);
    for (int64_t i = 0; i < n_rows; ++i) {
      const float* xr = X + static_cast<size_t>(i) * static_cast<size_t>(D);
      double acc = bias;
      for (int32_t j = 0; j < D; ++j) {
        const double xv = static_cast<double>(xr[j]);
        double s = 0.0;
        if (std::isfinite(xv) && inv_sd[j] != 0.0) {
          s = (xv - mu[j]) * inv_sd[j];
          if (s > kStdClip) s = kStdClip;
          else if (s < -kStdClip) s = -kStdClip;
        }
        x_std[static_cast<size_t>(j)] = s;
        acc += w_lin[j] * s;
      }
      for (int32_t k = 0; k < K; ++k) {
        const double* Wk = W + static_cast<size_t>(k) * static_cast<size_t>(D);
        double dot = b[k];
        for (int32_t j = 0; j < D; ++j) dot += Wk[j] * x_std[static_cast<size_t>(j)];
        acc += w_rff[k] * (scale_rff * std::cos(dot));
      }
      out_preds[i] = acc;
    }
    return;
  }

  // Pre-allocate per-thread scratch before entering OpenMP so no allocation can escape OMP_LOOP_EX.
  const int max_t = std::max(1, nthreads);
  std::vector<double> scratch_all(
      CheckedMulSize(static_cast<size_t>(max_t), static_cast<size_t>(D),
                     std::vector<double>().max_size(), "FLC_RFFKernelPredict"),
      0.0);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(max_t) schedule(static)
  for (int64_t i = 0; i < n_rows; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int tid = std::min(omp_get_thread_num(), max_t - 1);
    double* x_std = scratch_all.data() + static_cast<size_t>(tid) * static_cast<size_t>(D);
    const float* xr = X + static_cast<size_t>(i) * static_cast<size_t>(D);
    double acc = bias;
    for (int32_t j = 0; j < D; ++j) {
      const double xv = static_cast<double>(xr[j]);
      double s = 0.0;
      if (std::isfinite(xv) && inv_sd[j] != 0.0) {
        s = (xv - mu[j]) * inv_sd[j];
        if (s > kStdClip) s = kStdClip;
        else if (s < -kStdClip) s = -kStdClip;
      }
      x_std[static_cast<size_t>(j)] = s;
      acc += w_lin[j] * s;
    }
    for (int32_t k = 0; k < K; ++k) {
      const double* Wk = W + static_cast<size_t>(k) * static_cast<size_t>(D);
      double dot = b[k];
      for (int32_t j = 0; j < D; ++j) dot += Wk[j] * x_std[static_cast<size_t>(j)];
      acc += w_rff[k] * (scale_rff * std::cos(dot));
    }
    out_preds[i] = acc;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace rff_detail

/*!
 * \brief Fit a multi-scale Random Fourier Feature Kernel Ridge (regression) or Kernel Logistic
 *        (binary) model with cross-validated regularization selection and exact OOF predictions.
 */
inline void RFFKernelFitCV(const float* X,
                           int64_t n_rows,
                           int32_t n_cols,
                           const double* y,
                           const double* sample_weight,
                           const int32_t* fold_ids,
                           int32_t task,
                           int32_t n_rff,
                           uint64_t seed,
                           int32_t n_lambdas,
                           const double* lambdas,
                           int32_t max_iter,
                           int32_t num_threads,
                           double* out_mu,
                           double* out_inv_sd,
                           double* out_W,
                           double* out_b,
                           double* out_weights,
                           double* out_oof,
                           double* out_best_lambda,
                           double* out_cv_loss) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(out_mu);
  CHECK_NOTNULL(out_inv_sd);
  CHECK_NOTNULL(out_W);
  CHECK_NOTNULL(out_b);
  CHECK_NOTNULL(out_weights);
  CHECK_NOTNULL(out_oof);

  if (n_rows < 2 || n_cols < 1) {
    Log::Fatal("FLC_RFFKernelFitCV: invalid shape n_rows=%" PRId64 ", n_cols=%d (require n_rows >= 2, n_cols >= 1)",
               n_rows, n_cols);
  }
  if (task != 0 && task != 1) {
    Log::Fatal("FLC_RFFKernelFitCV: invalid task=%d (must be 0=regression or 1=binary)", task);
  }
  if (n_rff < rff_detail::kMinRff || n_rff > rff_detail::kMaxRff) {
    Log::Fatal("FLC_RFFKernelFitCV: n_rff=%d must lie in [%d, %d]",
               n_rff, rff_detail::kMinRff, rff_detail::kMaxRff);
  }
  const int64_t P_i64 = 1 + static_cast<int64_t>(n_cols) + static_cast<int64_t>(n_rff);
  if (P_i64 > rff_detail::kMaxTotalFeatures) {
    Log::Fatal("FLC_RFFKernelFitCV: 1 + n_cols + n_rff (%" PRId64 ") exceeds maximum %d",
               P_i64, rff_detail::kMaxTotalFeatures);
  }
  const size_t P = static_cast<size_t>(P_i64);
  if (n_lambdas < 0) {
    Log::Fatal("FLC_RFFKernelFitCV: n_lambdas=%d must be >= 0", n_lambdas);
  }

  std::vector<double> lam_grid;
  if (n_lambdas == 0) {
    if (task == 0) {
      lam_grid = {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0};
    } else {
      lam_grid = {10.0, 1.0, 1e-1, 1e-2, 1e-3, 1e-4};
    }
  } else {
    CHECK_NOTNULL(lambdas);
    lam_grid.reserve(static_cast<size_t>(n_lambdas));
    for (int32_t l = 0; l < n_lambdas; ++l) {
      if (!std::isfinite(lambdas[l]) || !(lambdas[l] > 0.0)) {
        Log::Fatal("FLC_RFFKernelFitCV: lambdas[%d]=%g must be finite and > 0", l, lambdas[l]);
      }
      lam_grid.push_back(lambdas[l]);
    }
  }

  // Validate y, sample_weight, and remap arbitrary fold_ids to 0..F-1.
  std::vector<double> y_work(static_cast<size_t>(n_rows), 0.0);
  std::vector<int32_t> uniq_folds(static_cast<size_t>(n_rows));
  double total_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_RFFKernelFitCV: non-finite y[%" PRId64 "]", i);
    }
    y_work[static_cast<size_t>(i)] = (task == 1) ? (y[i] > 0.0 ? 1.0 : 0.0) : y[i];
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_RFFKernelFitCV: invalid sample_weight[%" PRId64 "]", i);
    }
    total_w += wi;
    uniq_folds[static_cast<size_t>(i)] = fold_ids[i];
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_RFFKernelFitCV: sum of sample weights must be finite and > 0");
  }

  std::sort(uniq_folds.begin(), uniq_folds.end());
  uniq_folds.erase(std::unique(uniq_folds.begin(), uniq_folds.end()), uniq_folds.end());
  const size_t F = uniq_folds.size();
  if (F < 2 || F > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_RFFKernelFitCV: fold_ids must contain between 2 and INT32_MAX distinct folds, got %zu", F);
  }
  std::vector<int32_t> fold_idx_arr(static_cast<size_t>(n_rows), 0);
  std::vector<std::vector<int64_t>> fold_rows(F);
  std::vector<double> fold_w(F, 0.0);
  for (int64_t i = 0; i < n_rows; ++i) {
    const auto it = std::lower_bound(uniq_folds.begin(), uniq_folds.end(), fold_ids[i]);
    const size_t f = static_cast<size_t>(it - uniq_folds.begin());
    fold_idx_arr[static_cast<size_t>(i)] = static_cast<int32_t>(f);
    fold_rows[f].push_back(i);
    fold_w[f] += (sample_weight != nullptr) ? sample_weight[i] : 1.0;
  }
  size_t usable_folds = 0;
  for (size_t f = 0; f < F; ++f) {
    double tr_w_f = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != f) tr_w_f += fold_w[fj];
    }
    if (fold_w[f] > 0.0 && tr_w_f > 0.0) ++usable_folds;
  }
  if (usable_folds < 2) {
    Log::Fatal("FLC_RFFKernelFitCV: fewer than 2 folds have positive training and validation weight");
  }

  const int nthreads = rff_detail::EffectiveRffThreads(num_threads);

  // 1. Unsupervised standardization over positive-weight rows (Welford's algorithm ignoring NaN/Inf).
  int32_t active_cols = 0;
  rff_detail::ComputeColumnStatsParallel(
      X, sample_weight, n_rows, n_cols, nthreads, out_mu, out_inv_sd, &active_cols);

  // 2. Sample deterministic multi-scale RBF random Fourier frequencies W[K, D] and phases b[K].
  const double eff_d = static_cast<double>(std::max<int32_t>(1, active_cols));
  const double sigmas[3] = {
      std::sqrt(0.25 / eff_d),
      std::sqrt(1.0 / eff_d),
      std::sqrt(4.0 / eff_d),
  };
  uint64_t rng_state = seed ^ 0x517cc1b727220a95ULL;
  bool has_spare = false;
  double spare = 0.0;
  for (int32_t k = 0; k < n_rff; ++k) {
    const double sigma = sigmas[static_cast<size_t>(k) % 3u];
    double* Wk = out_W + static_cast<size_t>(k) * static_cast<size_t>(n_cols);
    for (int32_t j = 0; j < n_cols; ++j) {
      Wk[j] = sigma * rff_detail::SplitMix64Normal(&rng_state, &has_spare, &spare);
    }
    out_b[k] = rff_detail::kTwoPi * rff_detail::SplitMix64Uniform01(&rng_state);
  }
  const double scale_rff = std::sqrt(2.0 / static_cast<double>(n_rff));

  // 3. Solve CV lambda grid and final weights.
  if (task == 0) {
    // Regression: per-fold Gram matrices + fold-complement Cholesky.
    std::vector<std::vector<double>> fold_G;
    std::vector<std::vector<double>> fold_rhs;
    rff_detail::BuildFoldGramsRegressionParallel(
        X, y_work.data(), sample_weight, n_cols, n_rff, P,
        out_mu, out_inv_sd, out_W, out_b, scale_rff,
        fold_rows, nthreads, &fold_G, &fold_rhs);

    std::vector<double> G_total(P * P, 0.0);
    std::vector<double> rhs_total(P, 0.0);
    for (size_t f = 0; f < F; ++f) {
      for (size_t r = 0; r < P; ++r) {
        rhs_total[r] += fold_rhs[f][r];
        for (size_t c = 0; c <= r; ++c) {
          G_total[r * P + c] += fold_G[f][r * P + c];
        }
      }
    }

    std::vector<std::vector<std::vector<double>>> fold_weights;
    std::vector<double> fold_lam_se;
    std::vector<double> fold_lam_w;
    rff_detail::EvalRegressionFoldsParallel(
        X, y_work.data(), sample_weight, n_cols, n_rff, P,
        out_mu, out_inv_sd, out_W, out_b, scale_rff,
        fold_rows, fold_w, fold_G, fold_rhs,
        lam_grid, nthreads, &fold_weights, &fold_lam_se, &fold_lam_w);

    const size_t L = lam_grid.size();
    size_t best_li = 0;
    double best_mse = std::numeric_limits<double>::infinity();
    for (size_t li = 0; li < L; ++li) {
      double se = 0.0;
      double sw = 0.0;
      for (size_t f = 0; f < F; ++f) {
        se += fold_lam_se[f * L + li];
        sw += fold_lam_w[f * L + li];
      }
      if (sw > 0.0) {
        const double mse = se / sw;
        if (std::isfinite(mse) && mse < best_mse) {
          best_mse = mse;
          best_li = li;
        }
      }
    }
    if (!std::isfinite(best_mse)) {
      Log::Fatal("FLC_RFFKernelFitCV: numerical failure produced non-finite regression CV loss");
    }

    rff_detail::WriteRegressionOofParallel(
        X, n_cols, n_rff, P, out_mu, out_inv_sd, out_W, out_b, scale_rff,
        fold_rows, fold_weights, best_li, nthreads, out_oof);

    // Solve final full-data weights at best_lambda.
    const double best_lam = lam_grid[best_li];
    const double inv_tot = 1.0 / total_w;
    std::vector<double> A_fin(P * P, 0.0);
    std::vector<double> rhs_fin(P, 0.0);
    for (size_t r = 0; r < P; ++r) {
      rhs_fin[r] = rhs_total[r] * inv_tot;
      for (size_t c = 0; c <= r; ++c) {
        A_fin[r * P + c] = G_total[r * P + c] * inv_tot;
      }
      A_fin[r * P + r] += (r == 0) ? 1e-12 : best_lam;
    }
    std::vector<double> w_fin(P, 0.0);
    if (!rff_detail::SolveCholeskyLower(A_fin, P, rhs_fin, &w_fin)) {
      std::fill(w_fin.begin(), w_fin.end(), 0.0);
      w_fin[0] = rhs_fin[0];
    }
    std::copy(w_fin.begin(), w_fin.end(), out_weights);
    if (out_best_lambda != nullptr) *out_best_lambda = best_lam;
    if (out_cv_loss != nullptr) *out_cv_loss = std::sqrt(std::max(0.0, best_mse));
    return;
  }

  // Binary classification: sort lambdas descending for warm-start continuation path.
  std::vector<double> lam_desc = lam_grid;
  std::sort(lam_desc.begin(), lam_desc.end(), [](double a, double b) { return a > b; });
  const int eff_max_iter = (max_iter > 0) ? max_iter : 20;

  std::vector<double> Z;
  rff_detail::TransformMatrixParallel(X, n_rows, n_cols, n_rff, P,
                                      out_mu, out_inv_sd, out_W, out_b, scale_rff,
                                      nthreads, &Z);

  std::vector<std::vector<std::vector<double>>> fold_weights;
  std::vector<double> fold_lam_loss;
  std::vector<double> fold_lam_w;
  rff_detail::EvalBinaryFoldsParallel(
      Z.data(), y_work.data(), sample_weight, fold_idx_arr.data(),
      n_rows, P, fold_rows, fold_w, lam_desc, eff_max_iter, nthreads,
      &fold_weights, &fold_lam_loss, &fold_lam_w);

  const size_t L = lam_desc.size();
  size_t best_li = 0;
  double best_ll = std::numeric_limits<double>::infinity();
  for (size_t li = 0; li < L; ++li) {
    double sl = 0.0;
    double sw = 0.0;
    for (size_t f = 0; f < F; ++f) {
      sl += fold_lam_loss[f * L + li];
      sw += fold_lam_w[f * L + li];
    }
    if (sw > 0.0) {
      const double ll = sl / sw;
      if (std::isfinite(ll) && ll < best_ll) {
        best_ll = ll;
        best_li = li;
      }
    }
  }
  if (!std::isfinite(best_ll)) {
    Log::Fatal("FLC_RFFKernelFitCV: numerical failure produced non-finite binary CV loss");
  }

  // Write exact OOF raw logits from best_li.
  for (size_t f = 0; f < F; ++f) {
    const auto& wvec = fold_weights[f][best_li];
    for (int64_t idx : fold_rows[f]) {
      const double* zi = Z.data() + static_cast<size_t>(idx) * P;
      double eta = 0.0;
      for (size_t p = 0; p < P; ++p) eta += wvec[p] * zi[p];
      out_oof[idx] = eta;
    }
  }

  // Warm-start full-data fit from average of fold weights at best_li.
  std::vector<double> w_fin(P, 0.0);
  size_t cnt_solved = 0;
  for (size_t f = 0; f < F; ++f) {
    double tr_w_f = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != f) tr_w_f += fold_w[fj];
    }
    if (fold_w[f] > 0.0 && tr_w_f > 0.0) {
      ++cnt_solved;
      for (size_t p = 0; p < P; ++p) w_fin[p] += fold_weights[f][best_li][p];
    }
  }
  if (cnt_solved > 0) {
    const double inv_cnt = 1.0 / static_cast<double>(cnt_solved);
    for (size_t p = 0; p < P; ++p) w_fin[p] *= inv_cnt;
  }
  rff_detail::FitBinaryLogisticCore(Z.data(), y_work.data(), sample_weight, fold_idx_arr.data(),
                                    n_rows, P, /*excluded_fold=*/-1, total_w,
                                    lam_desc[best_li], eff_max_iter, 1e-6, &w_fin);
  std::copy(w_fin.begin(), w_fin.end(), out_weights);
  if (out_best_lambda != nullptr) *out_best_lambda = lam_desc[best_li];
  if (out_cv_loss != nullptr) *out_cv_loss = best_ll;
}

/*!
 * \brief Predict raw regression values or binary log-odds with a fitted RFFKernel model.
 */
inline void RFFKernelPredict(const float* X,
                             int64_t n_rows,
                             int32_t n_cols,
                             int32_t n_rff,
                             const double* mu,
                             const double* inv_sd,
                             const double* W,
                             const double* b,
                             const double* weights,
                             int32_t num_threads,
                             double* out_preds) {
  CHECK_NOTNULL(mu);
  CHECK_NOTNULL(inv_sd);
  CHECK_NOTNULL(W);
  CHECK_NOTNULL(b);
  CHECK_NOTNULL(weights);
  if (n_rows < 0 || n_cols < 1 || n_rff < 1) {
    Log::Fatal("FLC_RFFKernelPredict: invalid dims n_rows=%" PRId64 ", n_cols=%d, n_rff=%d",
               n_rows, n_cols, n_rff);
  }
  if (n_rows == 0) return;
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(out_preds);
  const int nthreads = rff_detail::EffectiveRffThreads(num_threads);
  rff_detail::PredictSerialOrParallel(X, n_rows, n_cols, n_rff, mu, inv_sd, W, b, weights, nthreads, out_preds);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_RFF_KERNEL_HPP_
