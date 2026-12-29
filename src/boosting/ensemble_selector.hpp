/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace detail {

inline int EffectiveSelectorThreads(int num_threads) {
  int nt = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && nt > max_cap) {
    nt = max_cap;
  }
  return std::max(1, nt);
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

/*! \brief Target of a binary log loss: the class of a hard label, or the label itself when it is a probability. */
inline double BinaryLoglossTarget(double y, bool soft_labels) {
  return soft_labels ? y : ((y > 0.0) ? 1.0 : 0.0);
}

inline double ComputeBinaryLoglossRaw(const double* scores,
                                      const double* y,
                                      const double* sample_weight,
                                      int64_t n,
                                      bool soft_labels = false) {
  double sum_loss = 0.0;
  double sum_w = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    const double yi = BinaryLoglossTarget(y[i], soft_labels);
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

struct RankRadixPair {
  uint64_t key;
  uint32_t tag;
};

struct RankRadixWorkspace {
  std::vector<RankRadixPair> a;
  std::vector<RankRadixPair> b;
};

inline uint64_t DoubleToAscSortKey(double v) {
  // Canonicalize -0.0 to +0.0 so both map to the exact same tie-equal key.
  if (v == 0.0) {
    v = 0.0;
  }
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return (u >> 63) ? ~u : (u ^ (uint64_t{1} << 63));
}

inline uint64_t DoubleToDescSortKey(double v) {
  return ~DoubleToAscSortKey(v);
}

/*!
 * \brief Exact 6-pass 11-bit LSD radix sort of 64-bit unsigned keys in ascending order.
 *        Skips passes where all keys share the same 11-bit digit. Returns pointer to sorted buffer.
 */
inline const RankRadixPair* RadixSortPairs(RankRadixPair* src, RankRadixPair* dst, size_t n) {
  if (n == 0) {
    return src;
  }
  constexpr int kPasses = 6;
  constexpr int kBits = 11;
  constexpr size_t kBuckets = size_t{1} << kBits;
  constexpr uint64_t kMask = kBuckets - 1;
  uint32_t hist[kPasses][kBuckets];
  std::memset(hist, 0, sizeof(hist));
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k = src[i].key;
    ++hist[0][k & kMask];
    ++hist[1][(k >> 11) & kMask];
    ++hist[2][(k >> 22) & kMask];
    ++hist[3][(k >> 33) & kMask];
    ++hist[4][(k >> 44) & kMask];
    ++hist[5][(k >> 55) & kMask];
  }
  for (int p = 0; p < kPasses; ++p) {
    uint32_t* h = hist[p];
    const int shift = p * kBits;
    const size_t first_b = static_cast<size_t>((src[0].key >> shift) & kMask);
    if (static_cast<size_t>(h[first_b]) == n) {
      continue;
    }
    uint32_t sum = 0;
    for (size_t b = 0; b < kBuckets; ++b) {
      const uint32_t c = h[b];
      h[b] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) {
      const RankRadixPair item = src[i];
      dst[h[(item.key >> shift) & kMask]++] = item;
    }
    std::swap(src, dst);
  }
  return src;
}

/*!
 * \brief Exact tie-aware weighted ROC-AUC (returns 1.0 - AUC as a minimization loss).
 */
inline double ComputeNegROCAUC(const double* scores,
                               const double* y,
                               const double* sample_weight,
                               int64_t n,
                               std::vector<int64_t>* order_buf,
                               RankRadixWorkspace* ws = nullptr) {
  for (int64_t i = 0; i < n; ++i) {
    if (!std::isfinite(scores[i])) {
      return 1.0;
    }
  }
  if (n >= 2048 && n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    RankRadixWorkspace local_ws;
    RankRadixWorkspace* w = (ws != nullptr) ? ws : &local_ws;
    const size_t nu = static_cast<size_t>(n);
    w->a.resize(nu);
    w->b.resize(nu);
    if (sample_weight == nullptr) {
      for (size_t i = 0; i < nu; ++i) {
        w->a[i] = {DoubleToDescSortKey(scores[i]), (y[i] > 0.0) ? 1u : 0u};
      }
    } else {
      for (size_t i = 0; i < nu; ++i) {
        w->a[i] = {DoubleToDescSortKey(scores[i]), static_cast<uint32_t>(i)};
      }
    }
    const RankRadixPair* sorted = RadixSortPairs(w->a.data(), w->b.data(), nu);
    double total_pos = 0.0;
    double total_neg = 0.0;
    double tp = 0.0;
    double auc_num = 0.0;
    size_t i = 0;
    while (i < nu) {
      size_t j = i;
      const uint64_t cur_k = sorted[i].key;
      double group_pos = 0.0;
      double group_neg = 0.0;
      if (sample_weight == nullptr) {
        uint64_t gp = 0;
        uint64_t gn = 0;
        while (j < nu && sorted[j].key == cur_k) {
          gp += sorted[j].tag;
          gn += 1u - sorted[j].tag;
          ++j;
        }
        group_pos = static_cast<double>(gp);
        group_neg = static_cast<double>(gn);
      } else {
        while (j < nu && sorted[j].key == cur_k) {
          const uint32_t idx = sorted[j].tag;
          const double wi = sample_weight[idx];
          if (y[idx] > 0.0) {
            group_pos += wi;
          } else {
            group_neg += wi;
          }
          ++j;
        }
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
  order_buf->resize(static_cast<size_t>(n));
  std::iota(order_buf->begin(), order_buf->end(), int64_t{0});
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
                              std::vector<int64_t>* order_buf,
                              RankRadixWorkspace* ws = nullptr) {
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
  if (n >= 2048 && n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    RankRadixWorkspace local_ws;
    RankRadixWorkspace* w = (ws != nullptr) ? ws : &local_ws;
    const size_t nu = static_cast<size_t>(n);
    w->a.resize(nu);
    w->b.resize(nu);
    if (sample_weight == nullptr) {
      for (size_t i = 0; i < nu; ++i) {
        w->a[i] = {DoubleToDescSortKey(scores[i]), (y[i] > 0.0) ? 1u : 0u};
      }
    } else {
      for (size_t i = 0; i < nu; ++i) {
        w->a[i] = {DoubleToDescSortKey(scores[i]), static_cast<uint32_t>(i)};
      }
    }
    const RankRadixPair* sorted = RadixSortPairs(w->a.data(), w->b.data(), nu);
    double tp = 0.0;
    double fp = 0.0;
    double ap = 0.0;
    size_t i = 0;
    while (i < nu) {
      size_t j = i;
      const uint64_t cur_k = sorted[i].key;
      double group_pos = 0.0;
      double group_neg = 0.0;
      if (sample_weight == nullptr) {
        uint64_t gp = 0;
        uint64_t gn = 0;
        while (j < nu && sorted[j].key == cur_k) {
          gp += sorted[j].tag;
          gn += 1u - sorted[j].tag;
          ++j;
        }
        group_pos = static_cast<double>(gp);
        group_neg = static_cast<double>(gn);
      } else {
        while (j < nu && sorted[j].key == cur_k) {
          const uint32_t idx = sorted[j].tag;
          const double wi = sample_weight[idx];
          if (y[idx] > 0.0) {
            group_pos += wi;
          } else {
            group_neg += wi;
          }
          ++j;
        }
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
  order_buf->resize(static_cast<size_t>(n));
  std::iota(order_buf->begin(), order_buf->end(), int64_t{0});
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

/*!
 * \brief 2-D damped Newton-Raphson Platt calibration min_{a >= 1e-4, b} weighted_logloss(a * z + b, y).
 *        Preserves monotonic ranking (exact PR-AUC and ROC-AUC) while calibrating raw logits for LogLoss.
 */
inline void FitPlattCalibration(const double* z,
                                const double* y,
                                const double* sample_weight,
                                int64_t n_rows,
                                int num_threads,
                                double* out_scale,
                                double* out_bias,
                                bool fit_bias = true) {
  double a = 1.0;
  double b = 0.0;
  const int nthreads = EffectiveSelectorThreads(num_threads);
  const int eff_threads = (n_rows >= 4096) ? nthreads : 1;
  (void)eff_threads;

  // Guard degenerate all-positive or all-negative weighted targets.
  double w_pos = 0.0, w_neg = 0.0;
  #pragma omp parallel for num_threads(eff_threads) schedule(static) reduction(+:w_pos, w_neg)
  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (y[i] > 0.0) {
      w_pos += wi;
    } else {
      w_neg += wi;
    }
  }
  if (!(w_pos > 0.0) || !(w_neg > 0.0)) {
    *out_scale = a;
    *out_bias = 0.0;
    return;
  }

  auto eval_loss = [&](double ca, double cb) -> double {
    double sl = 0.0;
    double sw = 0.0;
    // MSVC (C2326) rejects a combined `parallel for` inside a lambda that uses a
    // captured local in its clauses; use a lambda-local copy and split the
    // construct, as the other selector lambdas do.
    const int lt = eff_threads;
    (void)lt;
    #pragma omp parallel num_threads(lt)
    {
      #pragma omp for schedule(static) reduction(+:sl, sw)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
        const double s = ca * z[i] + cb;
        const double sp = (s >= 0.0) ? (s + std::log1p(std::exp(-s))) : std::log1p(std::exp(s));
        sl += wi * (sp - yi * s);
        sw += wi;
      }
    }
    return (sw > 0.0) ? (sl / sw) : 0.0;
  };

  double cur_loss = eval_loss(a, b);
  constexpr double kMinScale = 1e-4;
  constexpr double kMaxBias = 50.0;
  constexpr double kReg = 1e-8;
  for (int it = 0; it < 60; ++it) {
    double g0 = 0.0, g1 = 0.0;
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    double sw = 0.0;
    #pragma omp parallel for num_threads(eff_threads) schedule(static) reduction(+:g0, g1, h00, h01, h11, sw)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
      const double zi = z[i];
      const double s = a * zi + b;
      const double p = (s >= 0.0) ? (1.0 / (1.0 + std::exp(-s))) : (std::exp(s) / (1.0 + std::exp(s)));
      const double r = p - yi;
      const double v = std::max(1e-12, p * (1.0 - p));
      g0 += wi * r * zi;
      g1 += wi * r;
      h00 += wi * v * zi * zi;
      h01 += wi * v * zi;
      h11 += wi * v;
      sw += wi;
    }
    if (!(sw > 0.0)) {
      break;
    }
    const double inv_w = 1.0 / sw;
    g0 *= inv_w;
    g1 *= inv_w;
    h00 = h00 * inv_w + kReg;
    h01 = h01 * inv_w;
    h11 = h11 * inv_w + kReg;

    double da = 0.0;
    double db = 0.0;
    if (!fit_bias) {
      da = -g0 / h00;
      if (a <= kMinScale + 1e-12 && da < 0.0) {
        break;
      }
    } else {
      const double det = h00 * h11 - h01 * h01;
      if (!(det > 1e-18)) {
        break;
      }
      da = -(h11 * g0 - h01 * g1) / det;
      db = -(-h01 * g0 + h00 * g1) / det;
      // When the lower bound on scale is active and Newton points infeasible, optimize bias in 1-D.
      if (a <= kMinScale + 1e-12 && da < 0.0) {
        da = 0.0;
        db = -g1 / h11;
      }
    }
    if (std::max(std::fabs(da), std::fabs(db)) < 1e-10) {
      break;
    }
    double step = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 20; ++ls) {
      const double na = std::max(kMinScale, a + step * da);
      const double nb = fit_bias ? std::max(-kMaxBias, std::min(kMaxBias, b + step * db)) : 0.0;
      const double nl = eval_loss(na, nb);
      if (nl <= cur_loss + 1e-12) {
        a = na;
        b = nb;
        cur_loss = nl;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) {
      break;
    }
  }
  *out_scale = a;
  *out_bias = fit_bias ? b : 0.0;
}

/*!
 * \brief Per-family 1-D Platt logit alignment via centered/standardized coordinates.
 *
 * Standardizing each family column before running 2-D Newton-Raphson Platt calibration prevents
 * saturation and intercept clamping on heavily shifted or compressed families (e.g. RUS, ROS,
 * Focal, ASL, LDAM), then maps ``(a_std, b_std)`` back algebraically into raw-logit parameters
 * ``(fam_a[j], fam_b[j])`` so ``X_aligned[i, j] = fam_a[j] * X[i, j] + fam_b[j]``.
 */
inline void AlignFamiliesPlatt(const double* X_sel,
                               const double* y,
                               const double* sample_weight,
                               int64_t n_rows,
                               int n_sel,
                               bool align_bias,
                               int num_threads,
                               std::vector<double>* fam_a,
                               std::vector<double>* fam_b,
                               std::vector<double>* X_aligned) {
  const size_t N = static_cast<size_t>(n_rows);
  const size_t Ms = static_cast<size_t>(n_sel);
  fam_a->assign(Ms, 1.0);
  fam_b->assign(Ms, 0.0);
  X_aligned->assign(N * Ms, 0.0);
  if (n_rows <= 0 || n_sel <= 0) {
    return;
  }
  const int nthreads = EffectiveSelectorThreads(num_threads);
  const int a_threads = std::max(1, std::min<int>(nthreads, n_sel));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(a_threads) schedule(static)
  for (int j = 0; j < n_sel; ++j) {
    OMP_LOOP_EX_BEGIN();
    double mean_j = 0.0;
    if (align_bias) {
      double sum_w = 0.0;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        mean_j += wi * X_sel[static_cast<size_t>(i) * Ms + static_cast<size_t>(j)];
        sum_w += wi;
      }
      mean_j = (sum_w > 0.0) ? (mean_j / sum_w) : 0.0;
    }
    double var_j = 0.0;
    double sum_w = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      const double d = X_sel[static_cast<size_t>(i) * Ms + static_cast<size_t>(j)] - mean_j;
      var_j += wi * d * d;
      sum_w += wi;
    }
    const double sd_j = (sum_w > 0.0 && var_j > 0.0) ? std::sqrt(var_j / sum_w) : 0.0;
    if (!(sd_j > 1e-12)) {
      (*fam_a)[static_cast<size_t>(j)] = 1.0;
      (*fam_b)[static_cast<size_t>(j)] = align_bias ? (-mean_j) : 0.0;
      continue;
    }
    const double inv_sd = 1.0 / sd_j;
    std::vector<double> col(N);
    for (int64_t i = 0; i < n_rows; ++i) {
      col[static_cast<size_t>(i)] =
          (X_sel[static_cast<size_t>(i) * Ms + static_cast<size_t>(j)] - mean_j) * inv_sd;
    }
    double a_std = 1.0, b_std = 0.0;
    FitPlattCalibration(col.data(), y, sample_weight, n_rows, /*num_threads=*/1,
                        &a_std, &b_std, align_bias);
    a_std = std::min(50.0, std::max(1e-4, a_std));
    const double aj = a_std * inv_sd;
    (*fam_a)[static_cast<size_t>(j)] = aj;
    (*fam_b)[static_cast<size_t>(j)] = align_bias ? (b_std - aj * mean_j) : 0.0;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  const int p_threads = (n_rows >= 4096) ? nthreads : 1;
  (void)p_threads;
  #pragma omp parallel for num_threads(p_threads) schedule(static)
  for (int64_t i = 0; i < n_rows; ++i) {
    const double* src = X_sel + static_cast<size_t>(i) * Ms;
    double* dst = X_aligned->data() + static_cast<size_t>(i) * Ms;
    for (size_t j = 0; j < Ms; ++j) {
      dst[j] = (*fam_a)[j] * src[j] + (*fam_b)[j];
    }
  }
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
      if (y != nullptr && l_bad_y < 0 && !std::isfinite(y[i])) {
        l_bad_y = i;
      }
      if (X != nullptr && l_bad_x < 0) {
        const double* row = X + static_cast<size_t>(i) * M;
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
inline bool SolveCholeskySPD(const std::vector<double>& A,
                             size_t n,
                             const std::vector<double>& rhs,
                             std::vector<double>* out) {
  out->assign(n, 0.0);
  if (n == 0) {
    return true;
  }
  std::vector<double> L(n * n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double sum = A[i * n + j];
      const double* Li = L.data() + i * n;
      const double* Lj = L.data() + j * n;
      for (size_t k = 0; k < j; ++k) {
        sum -= Li[k] * Lj[k];
      }
      if (i == j) {
        if (!(sum > 1e-18)) {
          return false;
        }
        L[i * n + i] = std::sqrt(sum);
      } else {
        L[i * n + j] = sum / L[j * n + j];
      }
    }
  }
  std::vector<double> y(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    double sum = rhs[i];
    const double* Li = L.data() + i * n;
    for (size_t k = 0; k < i; ++k) {
      sum -= Li[k] * y[k];
    }
    y[i] = sum / L[i * n + i];
  }
  for (size_t ii = n; ii > 0; --ii) {
    const size_t i = ii - 1;
    double sum = y[i];
    for (size_t k = i + 1; k < n; ++k) {
      sum -= L[k * n + i] * (*out)[k];
    }
    (*out)[i] = sum / L[i * n + i];
  }
  return true;
}

inline void SolveBoxConstrainedQP(const std::vector<double>& H,
                                  const std::vector<double>& g,
                                  const std::vector<double>& lb,
                                  size_t n,
                                  std::vector<double>* out_d) {
  out_d->assign(n, 0.0);
  if (n == 0) {
    return;
  }
  // Fast path: unconstrained Cholesky solve is exact whenever all coordinates satisfy d >= lb.
  std::vector<double> neg_g(n);
  for (size_t j = 0; j < n; ++j) {
    neg_g[j] = -g[j];
  }
  std::vector<double> d_unc;
  if (SolveCholeskySPD(H, n, neg_g, &d_unc)) {
    bool feasible = true;
    for (size_t j = 0; j < n; ++j) {
      if (d_unc[j] < lb[j] - 1e-14) {
        feasible = false;
        break;
      }
    }
    if (feasible) {
      for (size_t j = 0; j < n; ++j) {
        (*out_d)[j] = std::max(lb[j], d_unc[j]);
      }
      return;
    }
  }

  // Exact primal-dual active-set Cholesky for small/medium SPD QPs (converges in a few swaps even
  // under extreme collinearity where Gauss-Seidel coordinate descent stalls).
  std::vector<uint8_t> is_free(n, 1u);
  for (size_t j = 0; j < n; ++j) {
    if (!d_unc.empty() && d_unc[j] < lb[j]) {
      is_free[j] = 0u;
    }
  }
  std::vector<double> d_as(n, 0.0);
  bool as_solved = false;
  for (int swap_it = 0; swap_it < 24; ++swap_it) {
    std::vector<size_t> free_idx;
    free_idx.reserve(n);
    for (size_t j = 0; j < n; ++j) {
      if (is_free[j] != 0u) {
        free_idx.push_back(j);
      } else {
        d_as[j] = lb[j];
      }
    }
    const size_t nf = free_idx.size();
    if (nf > 0) {
      std::vector<double> H_ff(nf * nf, 0.0);
      std::vector<double> rhs_f(nf, 0.0);
      for (size_t a = 0; a < nf; ++a) {
        const size_t ja = free_idx[a];
        double r_val = -g[ja];
        for (size_t k = 0; k < n; ++k) {
          if (is_free[k] == 0u && lb[k] != 0.0) {
            r_val -= H[ja * n + k] * lb[k];
          }
        }
        rhs_f[a] = r_val;
        for (size_t b = 0; b < nf; ++b) {
          H_ff[a * nf + b] = H[ja * n + free_idx[b]];
        }
      }
      std::vector<double> sol_f;
      if (!SolveCholeskySPD(H_ff, nf, rhs_f, &sol_f)) {
        break;
      }
      for (size_t a = 0; a < nf; ++a) {
        d_as[free_idx[a]] = sol_f[a];
      }
    }
    // Check primal feasibility on free set and dual feasibility on locked set.
    size_t worst_viol = n;
    double worst_viol_amt = 1e-13;
    for (size_t a = 0; a < nf; ++a) {
      const size_t j = free_idx[a];
      const double viol = lb[j] - d_as[j];
      if (viol > worst_viol_amt) {
        worst_viol_amt = viol;
        worst_viol = j;
      }
    }
    if (worst_viol < n) {
      is_free[worst_viol] = 0u;
      continue;
    }
    size_t best_release = n;
    double most_neg_grad = -1e-12;
    for (size_t j = 0; j < n; ++j) {
      if (is_free[j] == 0u) {
        double grad_j = g[j];
        const double* Hj = H.data() + j * n;
        for (size_t k = 0; k < n; ++k) {
          grad_j += Hj[k] * d_as[k];
        }
        if (grad_j < most_neg_grad) {
          most_neg_grad = grad_j;
          best_release = j;
        }
      }
    }
    if (best_release < n) {
      is_free[best_release] = 1u;
      continue;
    }
    as_solved = true;
    break;
  }
  if (as_solved) {
    for (size_t j = 0; j < n; ++j) {
      (*out_d)[j] = std::max(lb[j], d_as[j]);
    }
    return;
  }

  // Guaranteed fallback: Gauss-Seidel coordinate descent from d = 0.
  std::vector<double> r = g;
  for (int cd = 0; cd < 400; ++cd) {
    double max_cd = 0.0;
    for (size_t j = 0; j < n; ++j) {
      const double diag = H[j * n + j];
      const double d_old = (*out_d)[j];
      double d_new = d_old - r[j] / diag;
      if (d_new < lb[j]) {
        d_new = lb[j];
      }
      const double delta = d_new - d_old;
      if (delta != 0.0) {
        (*out_d)[j] = d_new;
        const double* Hj = H.data() + j * n;
        for (size_t k = 0; k < n; ++k) {
          r[k] += delta * Hj[k];
        }
        max_cd = std::max(max_cd, std::fabs(delta));
      }
    }
    if (max_cd <= 1e-12) {
      break;
    }
  }
}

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
                                       double* out_intercept,
                                       bool soft_labels = false) {
  const size_t M = static_cast<size_t>(n_models);
  const double inv_w = 1.0 / sum_w;
  const int64_t eff_rows = n_rows - (skip_end - skip_start);
  const int eff_threads = (nthreads > 1 && eff_rows >= 4096) ? nthreads : 1;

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
  std::vector<std::vector<double>> t_H;

  const auto eval_loss_only = [&](const std::vector<double>& cur_w, double cur_b) -> double {
    double loss = 0.0;
    const double* cw = cur_w.data();
    if (eff_threads == 1) {
      for (int seg = 0; seg < 2; ++seg) {
        const int64_t r0 = (seg == 0) ? 0 : skip_end;
        const int64_t r1 = (seg == 0) ? skip_start : n_rows;
        for (int64_t i = r0; i < r1; ++i) {
          const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
          if (wi == 0.0) continue;
          const double* row = X + static_cast<size_t>(i) * M;
          double z = cur_b;
          for (size_t j = 0; j < M; ++j) z += row[j] * cw[j];
          const double yi = BinaryLoglossTarget(y[i], soft_labels);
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
          for (size_t j = 0; j < M; ++j) z += row[j] * cw[j];
          const double yi = BinaryLoglossTarget(y[i], soft_labels);
          const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
          lloss += wi * (sp - yi * z);
        }
        t_loss[static_cast<size_t>(tid)] = lloss;
      }
      for (int t = 0; t < eff_threads; ++t) loss += t_loss[static_cast<size_t>(t)];
    }
    loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) reg += cw[j] * cw[j];
    return loss + 0.5 * alpha * reg;
  };

  const auto eval_loss_and_grad = [&](const std::vector<double>& cur_w, double cur_b,
                                      double* out_f, std::vector<double>* out_g) {
    double loss = 0.0;
    out_g->assign(D, 0.0);
    const double* cw = cur_w.data();
    const auto accum_fg = [&](int64_t i, double* lloss_p, double* lg) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) return;
      const double* row = X + static_cast<size_t>(i) * M;
      double z = cur_b;
      for (size_t j = 0; j < M; ++j) z += row[j] * cw[j];
      const double yi = BinaryLoglossTarget(y[i], soft_labels);
      double p = 0.0, sp = 0.0;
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
      for (size_t j = 0; j < M; ++j) {
        lg[j] += diff * row[j];
      }
      if (fit_intercept) {
        lg[M] += diff;
      }
    };
    if (eff_threads == 1) {
      for (int seg = 0; seg < 2; ++seg) {
        const int64_t r0 = (seg == 0) ? 0 : skip_end;
        const int64_t r1 = (seg == 0) ? skip_start : n_rows;
        for (int64_t i = r0; i < r1; ++i) {
          accum_fg(i, &loss, out_g->data());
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
        std::fill(lg, lg + D, 0.0);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          if (i >= skip_start && i < skip_end) continue;
          accum_fg(i, &lloss, lg);
        }
        t_loss[static_cast<size_t>(tid)] = lloss;
      }
      for (int t = 0; t < actual_threads; ++t) {
        loss += t_loss[static_cast<size_t>(t)];
        const double* lg = t_g[static_cast<size_t>(t)].data();
        for (size_t j = 0; j < D; ++j) {
          (*out_g)[j] += lg[j];
        }
      }
    }
    loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) {
      (*out_g)[j] = (*out_g)[j] * inv_w + alpha * cw[j];
      reg += cw[j] * cw[j];
    }
    if (fit_intercept) {
      (*out_g)[M] *= inv_w;
    }
    *out_f = loss + 0.5 * alpha * reg;
  };

  std::vector<double> g(D, 0.0);
  std::vector<double> w_target(M);
  std::vector<double> w_cand(M);
  double f_val = 0.0;
  bool have_fg = false;

  // Stage 1: Cheap O(N*M) Barzilai-Borwein Spectral Projected Gradient warm-up for cold-started
  // large non-simplex problems. Rapidly identifies the active set and enters the quadratic basin
  // without O(N*M^2) Hessian passes, then hands off to exact Active-Set Cholesky-Newton.
  // Warm-started solves (init_w != nullptr, i.e. along the descending CV alpha path) are already
  // inside the quadratic basin and converge in 2-4 exact Newton steps directly.
  if (!simplex && init_w == nullptr && M >= 8 && eff_rows >= 4096) {
    eval_loss_and_grad(w, b, &f_val, &g);
    have_fg = true;
    const double bb_stop_tol = std::max(5e-4, 100.0 * tol);
    double bb_step = 1.0;
    std::vector<double> g_cand(D, 0.0);
    std::vector<double> f_hist;
    f_hist.reserve(8);
    f_hist.push_back(f_val);
    const int bb_iters = std::min(max_iter, 25);
    for (int bit = 0; bit < bb_iters; ++bit) {
      double pg_inf = fit_intercept ? std::fabs(g[M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double pg = w[j] - std::max(0.0, w[j] - g[j]);
        pg_inf = std::max(pg_inf, std::fabs(pg));
      }
      if (pg_inf <= bb_stop_tol) {
        break;
      }
      double f_ref = f_hist[0];
      for (double fv : f_hist) f_ref = std::max(f_ref, fv);
      double step = bb_step;
      double f_next = f_val;
      double b_cand = b;
      bool accepted = false;
      for (int ls = 0; ls < 12; ++ls) {
        double d_dot_g = 0.0;
        for (size_t j = 0; j < M; ++j) {
          w_cand[j] = std::max(0.0, w[j] - step * g[j]);
          d_dot_g += (w_cand[j] - w[j]) * g[j];
        }
        b_cand = fit_intercept ? (b - step * g[M]) : 0.0;
        if (fit_intercept) {
          d_dot_g += (b_cand - b) * g[M];
        }
        if (ls == 0) {
          eval_loss_and_grad(w_cand, b_cand, &f_next, &g_cand);
        } else {
          f_next = eval_loss_only(w_cand, b_cand);
        }
        if (f_next <= f_ref + 1e-4 * d_dot_g) {
          if (ls > 0) {
            eval_loss_and_grad(w_cand, b_cand, &f_next, &g_cand);
          }
          accepted = true;
          break;
        }
        step *= 0.5;
      }
      if (!accepted) {
        break;
      }
      double s_dot_s = 0.0, s_dot_y = 0.0, y_dot_y = 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double sj = w_cand[j] - w[j];
        const double yj = g_cand[j] - g[j];
        s_dot_s += sj * sj;
        s_dot_y += sj * yj;
        y_dot_y += yj * yj;
      }
      if (fit_intercept) {
        const double sb = b_cand - b;
        const double yb = g_cand[M] - g[M];
        s_dot_s += sb * sb;
        s_dot_y += sb * yb;
        y_dot_y += yb * yb;
      }
      w.swap(w_cand);
      b = b_cand;
      f_val = f_next;
      g.swap(g_cand);
      if (f_hist.size() >= 6) {
        f_hist.erase(f_hist.begin());
      }
      f_hist.push_back(f_val);
      if (s_dot_y > 1e-18 && s_dot_s > 1e-24) {
        const double raw_bb = ((bit & 1) == 0) ? (s_dot_s / s_dot_y) : (s_dot_y / std::max(y_dot_y, 1e-24));
        bb_step = std::min(1e4, std::max(1e-4, raw_bb));
      } else {
        bb_step = 1.0;
      }
    }
  }

  // Stage 2: Exact Active-Set Damped Newton with Cholesky QP solver.
  // For non-simplex solves, builds the Hessian ONLY over free/active columns F = {j : w_j > 0 or g_j < 0}
  // (shrinking Hessian work by (M / |F|)^2) and solves the constrained QP via exact active-set Cholesky.
  const int newton_iters = std::min(max_iter, 60);
  std::vector<size_t> act_cols;
  act_cols.reserve(M);
  std::vector<double> H_act;
  std::vector<double> g_act;
  std::vector<double> lb_act;
  std::vector<double> d_act;
  std::vector<double> d(D, 0.0);

  for (int it = 0; it < newton_iters; ++it) {
    if (!have_fg) {
      eval_loss_and_grad(w, b, &f_val, &g);
      have_fg = true;
    }

    // Check KKT convergence before building any Hessian!
    if (!simplex) {
      double pg_inf = fit_intercept ? std::fabs(g[M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double pg = w[j] - std::max(0.0, w[j] - g[j]);
        pg_inf = std::max(pg_inf, std::fabs(pg));
      }
      if (pg_inf <= tol) {
        break;
      }
    }

    act_cols.clear();
    if (!simplex) {
      for (size_t j = 0; j < M; ++j) {
        if (w[j] > 0.0 || g[j] < -1e-12) {
          act_cols.push_back(j);
        }
      }
    } else {
      for (size_t j = 0; j < M; ++j) {
        act_cols.push_back(j);
      }
    }
    const size_t Ma = act_cols.size();
    const size_t Da = fit_intercept ? (Ma + 1) : Ma;
    if (Da == 0) {
      break;
    }

    // Build ONLY the Da x Da active-set Hessian H_act in one parallel pass.
    H_act.assign(Da * Da, 0.0);
    if (eff_threads > 1) {
      if (t_H.size() < static_cast<size_t>(eff_threads)) {
        t_H.resize(static_cast<size_t>(eff_threads));
      }
      for (int t = 0; t < eff_threads; ++t) {
        if (t_H[static_cast<size_t>(t)].size() < Da * Da) {
          t_H[static_cast<size_t>(t)].resize(Da * Da, 0.0);
        }
      }
    }

    const size_t* aidx = act_cols.data();
    const double* cw = w.data();
    const bool all_cols = (Ma == M);
    const auto accum_h_row = [&](int64_t i, double* lH, double* xa_buf) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) return;
      const double* row = X + static_cast<size_t>(i) * M;
      double z = b;
      if (all_cols) {
        for (size_t j = 0; j < M; ++j) z += row[j] * cw[j];
      } else {
        for (size_t a = 0; a < Ma; ++a) {
          const size_t col = aidx[a];
          const double v = row[col];
          xa_buf[a] = v;
          z += v * cw[col];
        }
      }
      double p = 0.0;
      if (z >= 0.0) {
        p = 1.0 / (1.0 + std::exp(-z));
      } else {
        const double ez = std::exp(z);
        p = ez / (1.0 + ez);
      }
      const double hv = wi * std::max(1e-8, p * (1.0 - p));
      const double* xv = all_cols ? row : xa_buf;
      for (size_t a = 0; a < Ma; ++a) {
        const double hv_xa = hv * xv[a];
        double* Ha = lH + a * Da;
        for (size_t c = a; c < Ma; ++c) {
          Ha[c] += hv_xa * xv[c];
        }
        if (fit_intercept) {
          Ha[Ma] += hv_xa;
        }
      }
      if (fit_intercept) {
        lH[Ma * Da + Ma] += hv;
      }
    };

    if (eff_threads == 1) {
      std::vector<double> xa_buf(all_cols ? 0 : Ma);
      for (int seg = 0; seg < 2; ++seg) {
        const int64_t r0 = (seg == 0) ? 0 : skip_end;
        const int64_t r1 = (seg == 0) ? skip_start : n_rows;
        for (int64_t i = r0; i < r1; ++i) {
          accum_h_row(i, H_act.data(), xa_buf.data());
        }
      }
    } else {
      int actual_threads = 1;
      #pragma omp parallel num_threads(eff_threads)
      {
        #pragma omp single
        {
          actual_threads = omp_get_num_threads();
        }
        const int tid = omp_get_thread_num();
        double* lH = t_H[static_cast<size_t>(tid)].data();
        std::fill(lH, lH + Da * Da, 0.0);
        std::vector<double> xa_buf(all_cols ? 0 : Ma);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          if (i >= skip_start && i < skip_end) continue;
          accum_h_row(i, lH, xa_buf.data());
        }
      }
      for (int t = 0; t < actual_threads; ++t) {
        const double* lH = t_H[static_cast<size_t>(t)].data();
        for (size_t a = 0; a < Da; ++a) {
          for (size_t c = a; c < Da; ++c) {
            H_act[a * Da + c] += lH[a * Da + c];
          }
        }
      }
    }

    for (size_t a = 0; a < Da; ++a) {
      for (size_t c = a; c < Da; ++c) {
        const double val = H_act[a * Da + c] * inv_w;
        H_act[a * Da + c] = val;
        H_act[c * Da + a] = val;
      }
      H_act[a * Da + a] += (a < Ma ? alpha : 0.0) + 1e-10;
    }

    std::fill(d.begin(), d.end(), 0.0);
    if (!simplex) {
      g_act.resize(Da);
      lb_act.resize(Da);
      for (size_t a = 0; a < Ma; ++a) {
        const size_t col = act_cols[a];
        g_act[a] = g[col];
        lb_act[a] = -w[col];
      }
      if (fit_intercept) {
        g_act[Ma] = g[M];
        lb_act[Ma] = -std::numeric_limits<double>::infinity();
      }
      SolveBoxConstrainedQP(H_act, g_act, lb_act, Da, &d_act);
      for (size_t a = 0; a < Ma; ++a) {
        d[act_cols[a]] = d_act[a];
      }
      if (fit_intercept) {
        d[M] = d_act[Ma];
      }
    } else {
      const std::vector<double>& H = H_act;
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
    double f_next = f_val;
    std::vector<double> g_next;
    bool accepted = false;
    bool have_next_fg = false;
    for (int ls = 0; ls < 25; ++ls) {
      for (size_t j = 0; j < M; ++j) {
        w_cand[j] = std::max(0.0, w[j] + t_ls * d[j]);
      }
      b_cand = fit_intercept ? (b + t_ls * d[M]) : 0.0;
      if (ls == 0) {
        // Full Newton step succeeds almost always; fuse next gradient to avoid a second pass over X.
        eval_loss_and_grad(w_cand, b_cand, &f_next, &g_next);
        have_next_fg = true;
      } else {
        f_next = eval_loss_only(w_cand, b_cand);
        have_next_fg = false;
      }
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
    f_val = f_next;
    if (have_next_fg) {
      g.swap(g_next);
      have_fg = true;
    } else {
      have_fg = false;
    }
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
                             double* out_best_loss,
                             bool allow_large_n_approx = false,
                             bool soft_labels = false) {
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

  const auto eval_vec = [&](const double* scores,
                            std::vector<int64_t>* order_buf,
                            detail::RankRadixWorkspace* ws) -> double {
    if (metric_kind == 0) {
      return detail::ComputeMSEScore(scores, y, sample_weight, n_rows);
    }
    if (metric_kind == 1) {
      return detail::ComputeBinaryLoglossRaw(scores, y, sample_weight, n_rows, soft_labels);
    }
    if (metric_kind == 2) {
      return detail::ComputeNegROCAUC(scores, y, sample_weight, n_rows, order_buf, ws);
    }
    return detail::ComputeNegPRAUC(scores, y, sample_weight, n_rows, order_buf, ws);
  };

  std::vector<double> running_mean(N, 0.0);
  std::vector<int> counts(M, 0);
  int current_steps = 0;
  double best_loss = std::numeric_limits<double>::infinity();
  std::vector<int> best_counts(M, 0);
  int best_steps = 0;

  // When explicitly opted in by large-N nested-CV ranking blend selection (outer n_rows >= 100k),
  // shortlist the top-20 single models by individual ranking loss and allow early stop after 10
  // plateau steps once >= 15 steps have run, keeping public FLC_FitCaruanaGreedy exact by default.
  const bool large_n_rank = (allow_large_n_approx && metric_kind >= 2);
  std::vector<int> active_models(M);
  std::iota(active_models.begin(), active_models.end(), 0);
  const bool need_single_losses = (init_top_k > 0) || (large_n_rank && n_models > 20);
  if (need_single_losses) {
    std::vector<double> single_losses(M, std::numeric_limits<double>::infinity());
    if (nthreads <= 1) {
      std::vector<int64_t> order_buf;
      detail::RankRadixWorkspace ws;
      for (int j = 0; j < n_models; ++j) {
        single_losses[static_cast<size_t>(j)] =
            eval_vec(X_col.data() + static_cast<size_t>(j) * N, &order_buf, &ws);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(nthreads)
      {
        std::vector<int64_t> order_buf;
        detail::RankRadixWorkspace ws;
        #pragma omp for schedule(static)
        for (int j = 0; j < n_models; ++j) {
          OMP_LOOP_EX_BEGIN();
          single_losses[static_cast<size_t>(j)] =
              eval_vec(X_col.data() + static_cast<size_t>(j) * N, &order_buf, &ws);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    std::vector<int> idx(M);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      return single_losses[static_cast<size_t>(a)] < single_losses[static_cast<size_t>(b)];
    });
    if (large_n_rank && n_models > 20) {
      active_models.assign(idx.begin(), idx.begin() + 20);
    }
    if (init_top_k > 0) {
      const int k_init = std::min(init_top_k, max_steps);
      for (int t = 0; t < k_init; ++t) {
        const int m = idx[static_cast<size_t>(t)];
        counts[static_cast<size_t>(m)] += 1;
        const double w_old = static_cast<double>(current_steps) / static_cast<double>(current_steps + 1);
        const double w_new = 1.0 / static_cast<double>(current_steps + 1);
        ++current_steps;
        const double* col = X_col.data() + static_cast<size_t>(m) * N;
        for (size_t i = 0; i < N; ++i) {
          running_mean[i] = running_mean[i] * w_old + col[i] * w_new;
        }
      }
      std::vector<int64_t> order_buf;
      detail::RankRadixWorkspace ws;
      best_loss = eval_vec(running_mean.data(), &order_buf, &ws);
      best_counts = counts;
      best_steps = current_steps;
    }
  }

  // Greedy forward selection with replacement (overflow-safe running mean update).
  // Skip scratch allocation entirely if warm-start already reached max_steps.
  if (current_steps < max_steps) {
    const int n_active = static_cast<int>(active_models.size());
    std::vector<double> step_losses(static_cast<size_t>(n_active), 0.0);
    int no_improve_steps = 0;
    bool stop_early = false;
    if (nthreads <= 1) {
      std::vector<double> cand(N);
      std::vector<int64_t> order_buf;
      detail::RankRadixWorkspace ws;
      while (current_steps < max_steps && !stop_early) {
        const double w_old = static_cast<double>(current_steps) / static_cast<double>(current_steps + 1);
        const double w_new = 1.0 / static_cast<double>(current_steps + 1);
        for (int ai = 0; ai < n_active; ++ai) {
          const int j = active_models[static_cast<size_t>(ai)];
          const double* col = X_col.data() + static_cast<size_t>(j) * N;
          for (size_t i = 0; i < N; ++i) {
            cand[i] = running_mean[i] * w_old + col[i] * w_new;
          }
          step_losses[static_cast<size_t>(ai)] = eval_vec(cand.data(), &order_buf, &ws);
        }
        int best_ai = 0;
        double step_best = step_losses[0];
        for (int ai = 1; ai < n_active; ++ai) {
          if (step_losses[static_cast<size_t>(ai)] < step_best) {
            step_best = step_losses[static_cast<size_t>(ai)];
            best_ai = ai;
          }
        }
        const int best_j = active_models[static_cast<size_t>(best_ai)];
        counts[static_cast<size_t>(best_j)] += 1;
        ++current_steps;
        const double* col = X_col.data() + static_cast<size_t>(best_j) * N;
        for (size_t i = 0; i < N; ++i) {
          running_mean[i] = running_mean[i] * w_old + col[i] * w_new;
        }
        if (step_best < best_loss) {
          const double gain = best_loss - step_best;
          best_loss = step_best;
          best_counts = counts;
          best_steps = current_steps;
          no_improve_steps = (gain > 1e-7) ? 0 : (no_improve_steps + 1);
        } else {
          ++no_improve_steps;
        }
        if (large_n_rank && current_steps >= 15 && no_improve_steps >= 10) {
          stop_early = true;
        }
      }
    } else {
      OMP_INIT_EX();
      std::atomic<bool> omp_failed(false);
      #pragma omp parallel num_threads(nthreads)
      {
        std::vector<double> cand;
        std::vector<int64_t> order_buf;
        detail::RankRadixWorkspace ws;
        try {
          cand.resize(N);
        } catch (std::exception& ex) {
          Log::Warning("%s", ex.what());
          omp_except_helper.CaptureException();
          omp_failed.store(true, std::memory_order_relaxed);
        } catch (...) {
          omp_except_helper.CaptureException();
          omp_failed.store(true, std::memory_order_relaxed);
        }
        #pragma omp barrier
        while (current_steps < max_steps && !stop_early) {
          const double w_old = static_cast<double>(current_steps) / static_cast<double>(current_steps + 1);
          const double w_new = 1.0 / static_cast<double>(current_steps + 1);
          #pragma omp for schedule(static)
          for (int ai = 0; ai < n_active; ++ai) {
            if (omp_failed.load(std::memory_order_relaxed)) {
              continue;
            }
            try {
              const int j = active_models[static_cast<size_t>(ai)];
              const double* col = X_col.data() + static_cast<size_t>(j) * N;
              for (size_t i = 0; i < N; ++i) {
                cand[i] = running_mean[i] * w_old + col[i] * w_new;
              }
              step_losses[static_cast<size_t>(ai)] = eval_vec(cand.data(), &order_buf, &ws);
            } catch (std::exception& ex) {
              Log::Warning("%s", ex.what());
              omp_except_helper.CaptureException();
              omp_failed.store(true, std::memory_order_relaxed);
            } catch (...) {
              omp_except_helper.CaptureException();
              omp_failed.store(true, std::memory_order_relaxed);
            }
          }
          #pragma omp single
          {
            if (omp_failed.load(std::memory_order_relaxed)) {
              stop_early = true;
            } else {
              int best_ai = 0;
              double step_best = step_losses[0];
              for (int ai = 1; ai < n_active; ++ai) {
                if (step_losses[static_cast<size_t>(ai)] < step_best) {
                  step_best = step_losses[static_cast<size_t>(ai)];
                  best_ai = ai;
                }
              }
              const int best_j = active_models[static_cast<size_t>(best_ai)];
              counts[static_cast<size_t>(best_j)] += 1;
              ++current_steps;
              const double* col = X_col.data() + static_cast<size_t>(best_j) * N;
              for (size_t i = 0; i < N; ++i) {
                running_mean[i] = running_mean[i] * w_old + col[i] * w_new;
              }
              if (step_best < best_loss) {
                const double gain = best_loss - step_best;
                best_loss = step_best;
                best_counts = counts;
                best_steps = current_steps;
                no_improve_steps = (gain > 1e-7) ? 0 : (no_improve_steps + 1);
              } else {
                ++no_improve_steps;
              }
              if (large_n_rank && current_steps >= 15 && no_improve_steps >= 10) {
                stop_early = true;
              }
            }
          }
        }
      }
      OMP_THROW_EX();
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
                                    double* out_cv_loss,
                                    bool soft_labels = false) {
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
            const double yi = detail::BinaryLoglossTarget(y_blk[i], soft_labels);
            const double z = preds[i];
            const double sp = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
            sl += wi * (sp - yi * z);
            sw += wi;
          }
        } else if (eval_space == 1) {
          for (int64_t i = 0; i < n_blk; ++i) {
            const double wi = (sw_blk != nullptr) ? sw_blk[i] : 1.0;
            const double p = std::min(1.0 - 1e-15, std::max(1e-15, preds[i]));
            const double yi = detail::BinaryLoglossTarget(y_blk[i], soft_labels);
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
            const bool use_warm = has_warm;
            detail::FitNonNegativeLogisticCore(
                X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
                n_rows, v_start, v_end, tr_w, n_models, alphas[ai], fit_intercept, simplex,
                eff_max_iter, eff_tol, inner_threads,
                use_warm ? w_cur.data() : nullptr, use_warm ? b_cur : 0.0,
                w_cur.data(), &b_cur, soft_labels);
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
            out_weights, out_intercept, soft_labels);
        final_solved = true;
      }
    }
  }

  if (!final_solved) {
    if (is_logistic) {
      detail::FitNonNegativeLogisticCore(
          X, y, sample_weight, n_rows, 0, 0, total_w, n_models, chosen_alpha, fit_intercept, simplex,
          eff_max_iter, eff_tol, nthreads, nullptr, 0.0, out_weights, out_intercept, soft_labels);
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

namespace detail {

/*!
 * \brief Core Projected Active-Set Newton multinomial logistic ensemble solver operating over
 *        rows [0, skip_start) U [skip_end, n_rows) for contiguous (N, M, C) raw logits.
 */
inline void FitMulticlassNonNegativeLogisticCore(
    const double* X,
    const int* y_cls,
    const double* sample_weight,
    int64_t n_rows,
    int64_t skip_start,
    int64_t skip_end,
    double sum_w,
    int n_models,
    int n_classes,
    double alpha,
    bool fit_intercept,
    bool simplex,
    int max_iter,
    double tol,
    int nthreads,
    const double* init_w,
    const double* init_b,
    double* out_weights,
    double* out_class_intercepts) {
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const size_t row_stride = M * C;
  const double w0_target = 1.0 / static_cast<double>(M);
  const double alpha_b = std::max(alpha, 1e-4);

  std::vector<double> w(M, w0_target);
  std::vector<double> b(C, 0.0);
  if (init_w != nullptr) {
    for (size_t m = 0; m < M; ++m) w[m] = std::max(0.0, init_w[m]);
    if (simplex) ProjectSimplex(&w);
  }
  if (fit_intercept && init_b != nullptr) {
    double b_mean = 0.0;
    for (size_t c = 0; c < C; ++c) {
      b[c] = init_b[c];
      b_mean += b[c];
    }
    b_mean /= static_cast<double>(C);
    for (size_t c = 0; c < C; ++c) b[c] -= b_mean;
  }

  const int eff_threads = (n_rows >= 2048 && nthreads > 1) ? nthreads : 1;
  const double inv_w = 1.0 / sum_w;

  auto eval_obj = [&](const std::vector<double>& cw, const std::vector<double>& cb) -> double {
    double sl = 0.0;
    // MSVC (C2326) rejects a captured local in the clauses of a parallel region
    // with a reduction inside a lambda; use a lambda-local copy.
    const int lt = eff_threads;
    (void)lt;
    #pragma omp parallel num_threads(lt) reduction(+:sl)
    {
      std::vector<double> z(C);
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        if (i >= skip_start && i < skip_end) continue;
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        const double* row = X + static_cast<size_t>(i) * row_stride;
        double max_z = -std::numeric_limits<double>::infinity();
        for (size_t c = 0; c < C; ++c) {
          double acc = fit_intercept ? cb[c] : 0.0;
          for (size_t m = 0; m < M; ++m) {
            if (cw[m] != 0.0) acc += cw[m] * row[m * C + c];
          }
          z[c] = acc;
          if (acc > max_z) max_z = acc;
        }
        double sum_exp = 0.0;
        for (size_t c = 0; c < C; ++c) sum_exp += std::exp(z[c] - max_z);
        sl += wi * ((max_z - z[static_cast<size_t>(y_cls[i])]) + std::log(sum_exp));
      }
    }
    double loss = sl * inv_w;
    double reg_w = 0.0;
    for (size_t m = 0; m < M; ++m) {
      const double d = cw[m] - w0_target;
      reg_w += d * d;
    }
    loss += 0.5 * alpha * reg_w;
    if (fit_intercept) {
      double reg_b = 0.0;
      for (size_t c = 0; c < C; ++c) reg_b += cb[c] * cb[c];
      loss += 0.5 * alpha_b * reg_b;
    }
    return loss;
  };

  double cur_obj = eval_obj(w, b);
  std::vector<std::vector<double>> t_gw(static_cast<size_t>(eff_threads), std::vector<double>(M, 0.0));
  std::vector<std::vector<double>> t_H(static_cast<size_t>(eff_threads), std::vector<double>(M * M, 0.0));
  std::vector<std::vector<double>> t_gb(static_cast<size_t>(eff_threads), std::vector<double>(C, 0.0));
  std::vector<std::vector<double>> t_Hb(static_cast<size_t>(eff_threads), std::vector<double>(C, 0.0));
  std::vector<double> gw(M), H(M * M), gb(C), Hb(C);
  std::vector<double> dw(M), db(C), w_try(M), b_try(C);

  for (int it = 0; it < max_iter; ++it) {
    for (int t = 0; t < eff_threads; ++t) {
      std::fill(t_gw[static_cast<size_t>(t)].begin(), t_gw[static_cast<size_t>(t)].end(), 0.0);
      std::fill(t_H[static_cast<size_t>(t)].begin(), t_H[static_cast<size_t>(t)].end(), 0.0);
      if (fit_intercept) {
        std::fill(t_gb[static_cast<size_t>(t)].begin(), t_gb[static_cast<size_t>(t)].end(), 0.0);
        std::fill(t_Hb[static_cast<size_t>(t)].begin(), t_Hb[static_cast<size_t>(t)].end(), 0.0);
      }
    }
    #pragma omp parallel num_threads(eff_threads)
    {
      const int tid = omp_get_thread_num();
      double* lgw = t_gw[static_cast<size_t>(tid)].data();
      double* lH = t_H[static_cast<size_t>(tid)].data();
      double* lgb = fit_intercept ? t_gb[static_cast<size_t>(tid)].data() : nullptr;
      double* lHb = fit_intercept ? t_Hb[static_cast<size_t>(tid)].data() : nullptr;
      std::vector<double> z(C), p(C), mu(M), dx(M);
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        if (i >= skip_start && i < skip_end) continue;
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        const double* row = X + static_cast<size_t>(i) * row_stride;
        double max_z = -std::numeric_limits<double>::infinity();
        for (size_t c = 0; c < C; ++c) {
          double acc = fit_intercept ? b[c] : 0.0;
          for (size_t m = 0; m < M; ++m) {
            if (w[m] != 0.0) acc += w[m] * row[m * C + c];
          }
          z[c] = acc;
          if (acc > max_z) max_z = acc;
        }
        double sum_exp = 0.0;
        for (size_t c = 0; c < C; ++c) {
          p[c] = std::exp(z[c] - max_z);
          sum_exp += p[c];
        }
        const double inv_se = 1.0 / sum_exp;
        for (size_t c = 0; c < C; ++c) p[c] *= inv_se;

        const size_t yc = static_cast<size_t>(y_cls[i]);
        for (size_t m = 0; m < M; ++m) {
          const double* rm = row + m * C;
          double mum = 0.0;
          for (size_t c = 0; c < C; ++c) mum += p[c] * rm[c];
          mu[m] = mum;
          lgw[m] += wi * (mum - rm[yc]);
        }
        for (size_t c = 0; c < C; ++c) {
          const double pc = p[c];
          if (fit_intercept) {
            lgb[c] += wi * (pc - (c == yc ? 1.0 : 0.0));
            lHb[c] += wi * pc * (1.0 - pc);
          }
          const double wpc = wi * pc;
          for (size_t m = 0; m < M; ++m) dx[m] = row[m * C + c] - mu[m];
          for (size_t m1 = 0; m1 < M; ++m1) {
            const double v1 = wpc * dx[m1];
            double* Hm1 = lH + m1 * M;
            for (size_t m2 = m1; m2 < M; ++m2) {
              Hm1[m2] += v1 * dx[m2];
            }
          }
        }
      }
    }

    std::fill(gw.begin(), gw.end(), 0.0);
    std::fill(H.begin(), H.end(), 0.0);
    if (fit_intercept) {
      std::fill(gb.begin(), gb.end(), 0.0);
      std::fill(Hb.begin(), Hb.end(), 0.0);
    }
    for (int t = 0; t < eff_threads; ++t) {
      for (size_t m = 0; m < M; ++m) gw[m] += t_gw[static_cast<size_t>(t)][m];
      for (size_t idx = 0; idx < M * M; ++idx) H[idx] += t_H[static_cast<size_t>(t)][idx];
      if (fit_intercept) {
        for (size_t c = 0; c < C; ++c) {
          gb[c] += t_gb[static_cast<size_t>(t)][c];
          Hb[c] += t_Hb[static_cast<size_t>(t)][c];
        }
      }
    }
    for (size_t m = 0; m < M; ++m) {
      gw[m] = gw[m] * inv_w + alpha * (w[m] - w0_target);
      for (size_t m2 = m; m2 < M; ++m2) {
        const double v = H[m * M + m2] * inv_w;
        H[m * M + m2] = v;
        H[m2 * M + m] = v;
      }
      H[m * M + m] += alpha + 1e-6;
    }
    if (fit_intercept) {
      for (size_t c = 0; c < C; ++c) {
        gb[c] = gb[c] * inv_w + alpha_b * b[c];
        Hb[c] = Hb[c] * inv_w + alpha_b + 1e-6;
      }
    }

    std::fill(dw.begin(), dw.end(), 0.0);
    if (!simplex) {
      std::vector<size_t> free_idx;
      free_idx.reserve(M);
      for (size_t m = 0; m < M; ++m) {
        if (w[m] > 0.0 || gw[m] < 0.0) free_idx.push_back(m);
      }
      const size_t F = free_idx.size();
      if (F > 0) {
        std::vector<double> Hf(F * F), rhs(F), sol(F);
        for (size_t a = 0; a < F; ++a) {
          rhs[a] = -gw[free_idx[a]];
          for (size_t b_i = 0; b_i < F; ++b_i) {
            Hf[a * F + b_i] = H[free_idx[a] * M + free_idx[b_i]];
          }
        }
        if (SolveCholeskySPD(Hf, F, rhs, &sol)) {
          for (size_t a = 0; a < F; ++a) dw[free_idx[a]] = sol[a];
        } else {
          for (size_t a = 0; a < F; ++a) dw[free_idx[a]] = -gw[free_idx[a]] / std::max(H[free_idx[a] * M + free_idx[a]], 1e-6);
        }
      }
    } else {
      double avg_diag = 0.0;
      for (size_t m = 0; m < M; ++m) avg_diag += H[m * M + m];
      const double step_diag = 1.0 / std::max(avg_diag / static_cast<double>(M), 1e-6);
      for (size_t m = 0; m < M; ++m) dw[m] = -gw[m] * step_diag;
    }

    std::fill(db.begin(), db.end(), 0.0);
    if (fit_intercept) {
      double db_mean = 0.0;
      for (size_t c = 0; c < C; ++c) {
        db[c] = -gb[c] / Hb[c];
        db_mean += db[c];
      }
      db_mean /= static_cast<double>(C);
      for (size_t c = 0; c < C; ++c) db[c] -= db_mean;
    }

    double step = 1.0;
    bool accepted = false;
    double max_delta = 0.0;
    for (int ls = 0; ls < 25; ++ls) {
      if (simplex) {
        for (size_t m = 0; m < M; ++m) w_try[m] = w[m] + step * dw[m];
        ProjectSimplex(&w_try);
      } else {
        for (size_t m = 0; m < M; ++m) w_try[m] = std::max(0.0, w[m] + step * dw[m]);
      }
      if (fit_intercept) {
        double bm = 0.0;
        for (size_t c = 0; c < C; ++c) {
          b_try[c] = b[c] + step * db[c];
          bm += b_try[c];
        }
        bm /= static_cast<double>(C);
        for (size_t c = 0; c < C; ++c) b_try[c] -= bm;
      }
      const double next_obj = eval_obj(w_try, b_try);
      if (next_obj <= cur_obj + 1e-12) {
        max_delta = 0.0;
        for (size_t m = 0; m < M; ++m) max_delta = std::max(max_delta, std::fabs(w_try[m] - w[m]));
        if (fit_intercept) {
          for (size_t c = 0; c < C; ++c) max_delta = std::max(max_delta, std::fabs(b_try[c] - b[c]));
        }
        w.swap(w_try);
        if (fit_intercept) b.swap(b_try);
        cur_obj = next_obj;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted || max_delta <= tol) {
      break;
    }
  }

  double w_sum = 0.0;
  for (size_t m = 0; m < M; ++m) w_sum += w[m];
  const double prune_thr = std::max(1e-12, 1e-6 * w_sum);
  double kept_sum = 0.0;
  for (size_t m = 0; m < M; ++m) {
    if (w[m] < prune_thr) w[m] = 0.0;
    kept_sum += w[m];
  }
  if (simplex && kept_sum > 0.0) {
    for (size_t m = 0; m < M; ++m) w[m] /= kept_sum;
  }
  for (size_t m = 0; m < M; ++m) out_weights[m] = w[m];
  if (out_class_intercepts != nullptr) {
    for (size_t c = 0; c < C; ++c) out_class_intercepts[c] = fit_intercept ? b[c] : 0.0;
  }
}

/*! \brief Log loss of one row of blended class shares, converted as a forest does it: clipped at 0, divided by their sum. */
inline double ClassShareLogLoss(const double* z, size_t C, size_t y_cls) {
  double max_pos = 0.0;
  for (size_t c = 0; c < C; ++c) {
    if (z[c] > max_pos) max_pos = z[c];
  }
  double p = 1.0 / static_cast<double>(C);
  if (max_pos > 0.0) {
    double sum = 0.0;
    for (size_t c = 0; c < C; ++c) {
      if (z[c] > 0.0) sum += z[c] / max_pos;
    }
    p = (z[y_cls] > 0.0) ? ((z[y_cls] / max_pos) / sum) : 0.0;
  }
  return -std::log(std::max(p, 1e-15));
}

/*!
 * \brief Fit weights and class intercepts of forests whose blended class shares are normalized:
 *        ``p_c = max(0, z_c) / sum_k max(0, z_k)`` with ``z = b + sum_m w_m * X_m``, ``w >= 0``, ``b >= 0``.
 *
 * Minimizes the mean log loss plus ``alpha / 2 * ||w - 1/M||^2 + max(alpha, 1e-4) / 2 * ||b||^2`` over the rows
 * [0, skip_start) U [skip_end, n_rows). The common scale of ``w`` and ``b`` does not change ``p``, so every trial point is
 * rescaled to ``sum(w) = 1``. The intercepts keep a class without any share from getting probability 0. For that they are
 * fitted with one more row of average weight, in which the forests give no share to the true class, and every class is
 * equally likely. The Newton steps use the positive semidefinite part of the Hessian, without the terms between ``w``
 * and ``b``.
 */
inline void FitClassShareWeightsCore(
    const double* X,
    const int* y_cls,
    const double* sample_weight,
    int64_t n_rows,
    int64_t skip_start,
    int64_t skip_end,
    double sum_w,
    int n_models,
    int n_classes,
    double alpha,
    bool fit_intercept,
    int max_iter,
    double tol,
    int nthreads,
    const double* init_w,
    const double* init_b,
    double* out_weights,
    double* out_class_intercepts) {
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const size_t row_stride = M * C;
  const double equal = 1.0 / static_cast<double>(M);
  const double alpha_b = std::max(alpha, 1e-4);
  static constexpr double kMinIntercept = 1e-12;
  auto rescale = [](std::vector<double>* w, std::vector<double>* b) {
    double sum = 0.0;
    for (double x : *w) sum += x;
    if (!(sum > 1e-300) || !std::isfinite(sum)) return false;
    for (double& x : *w) x /= sum;
    for (double& x : *b) x = std::max(x / sum, kMinIntercept);
    return true;
  };
  std::vector<double> w(M, equal);
  std::vector<double> b(fit_intercept ? C : 0, 0.01 / static_cast<double>(C));
  if (init_w != nullptr) {
    std::vector<double> w0(init_w, init_w + M), b0(b);
    if (fit_intercept && init_b != nullptr) std::copy_n(init_b, C, b0.begin());
    if (rescale(&w0, &b0)) {
      w.swap(w0);
      b.swap(b0);
    }
  }
  int64_t used_rows = 0;
  for (int64_t i = 0; i < n_rows; ++i) {
    used_rows += ((i < skip_start || i >= skip_end) && (sample_weight == nullptr || sample_weight[i] > 0.0)) ? 1 : 0;
  }
  const double extra_row = 1.0 / static_cast<double>(std::max<int64_t>(1, used_rows));
  const int eff_threads = (n_rows >= 2048 && nthreads > 1) ? nthreads : 1;
  // Sums over fixed blocks of rows, so that the result does not depend on the number of threads.
  const int n_blocks = static_cast<int>(std::min<int64_t>(64, (n_rows + 1023) / 1024));
  const size_t grad_w = 1, hess_w = grad_w + M, grad_b = hess_w + M * M, hess_b = grad_b + C, stats = hess_b + C;
  std::vector<double> block_stats(static_cast<size_t>(n_blocks) * stats);
  std::vector<double> total(stats);

  // Returns the objective, and puts the derivatives of the mean log loss into ``total``.
  auto evaluate = [&](const std::vector<double>& cw, const std::vector<double>& cb, bool derivatives) {
    std::fill(block_stats.begin(), block_stats.end(), 0.0);
    const int lt = eff_threads;
    (void)lt;
    #pragma omp parallel for num_threads(lt) schedule(static) if (lt > 1)
    for (int blk = 0; blk < n_blocks; ++blk) {
      double* st = block_stats.data() + static_cast<size_t>(blk) * stats;
      std::vector<double> z(C), hit(M), share_sum(M);
      const int64_t end = n_rows * (blk + 1) / n_blocks;
      for (int64_t i = n_rows * blk / n_blocks; i < end; ++i) {
        if (i >= skip_start && i < skip_end) continue;
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        const double* row = X + static_cast<size_t>(i) * row_stride;
        if (fit_intercept) {
          std::copy(cb.begin(), cb.end(), z.begin());
        } else {
          std::fill(z.begin(), z.end(), 0.0);
        }
        for (size_t m = 0; m < M; ++m) {
          if (cw[m] == 0.0) continue;
          for (size_t c = 0; c < C; ++c) z[c] += cw[m] * row[m * C + c];
        }
        const size_t yc = static_cast<size_t>(y_cls[i]);
        st[0] += wi * ClassShareLogLoss(z.data(), C, yc);
        if (!derivatives) continue;
        double best_share = z[yc];
        for (size_t m = 0; m < M; ++m) best_share = std::max(best_share, row[m * C + yc]);
        if (best_share <= 0.0) continue;  // no weights change the clipped loss of this row
        double sum = 0.0;
        for (size_t c = 0; c < C; ++c) sum += std::max(0.0, z[c]);
        const double inv_sum = 1.0 / std::max(sum, 1e-15);
        const double inv_hit = (z[yc] < 0.0) ? 0.0 : 1.0 / std::max(z[yc], 1e-15);
        std::fill(share_sum.begin(), share_sum.end(), 0.0);
        for (size_t c = 0; c < C; ++c) {
          if (z[c] < 0.0) continue;  // clipped
          for (size_t m = 0; m < M; ++m) share_sum[m] += row[m * C + c];
          st[grad_b + c] += wi * inv_sum;
        }
        for (size_t m = 0; m < M; ++m) hit[m] = row[m * C + yc] * inv_hit;
        for (size_t m = 0; m < M; ++m) {
          st[grad_w + m] += wi * (share_sum[m] * inv_sum - hit[m]);
          for (size_t m2 = m; m2 < M; ++m2) st[hess_w + m * M + m2] += wi * hit[m] * hit[m2];
        }
        st[grad_b + yc] -= wi * inv_hit;
        st[hess_b + yc] += wi * inv_hit * inv_hit;
      }
    }
    std::fill(total.begin(), total.end(), 0.0);
    for (int blk = 0; blk < n_blocks; ++blk) {
      const double* st = block_stats.data() + static_cast<size_t>(blk) * stats;
      for (size_t k = 0; k < stats; ++k) total[k] += st[k];
    }
    for (double& v : total) v /= sum_w;
    double reg_w = 0.0, reg_b = 0.0;
    for (double v : cw) reg_w += (v - equal) * (v - equal);
    double sum_b = 0.0, sum_log_b = 0.0;
    for (double v : cb) {
      reg_b += v * v;
      sum_b += v;
      sum_log_b += std::log(v);
    }
    const double extra_loss = extra_row * (std::log(1.0 + sum_b) - sum_log_b / static_cast<double>(C));
    return total[0] + 0.5 * alpha * reg_w + 0.5 * alpha_b * reg_b + extra_loss;
  };

  std::vector<double> dw(M), db(b.size()), gw(M), gb(b.size()), reg_grad_b(b.size()), w_try, b_try;
  auto try_line_search = [&](const std::vector<double>& dir_w, const std::vector<double>& dir_b,
                             double cur_obj, int max_ls, double* out_obj) {
    double step = 1.0;
    for (int ls = 0; ls < max_ls; ++ls, step *= 0.5) {
      w_try = w;
      b_try = b;
      for (size_t m = 0; m < M; ++m) {
        w_try[m] = std::max(0.0, w[m] + step * dir_w[m]);
      }
      if (*std::max_element(w_try.begin(), w_try.end()) <= 0.0) w_try = w;  // the intercepts can still improve
      for (size_t c = 0; c < b.size(); ++c) b_try[c] = std::max(0.1 * b[c], b[c] + step * dir_b[c]);
      if (rescale(&w_try, &b_try)) {
        const double cand_obj = evaluate(w_try, b_try, false);
        if (std::isfinite(cand_obj) && cand_obj < cur_obj) {
          *out_obj = cand_obj;
          return true;
        }
      }
    }
    return false;
  };
  for (int it = 0; it < max_iter && (M > 1 || fit_intercept); ++it) {
    const double cur_obj = evaluate(w, b, true);
    std::fill(dw.begin(), dw.end(), 0.0);
    std::fill(gw.begin(), gw.end(), 0.0);
    const double sum_b = std::accumulate(b.begin(), b.end(), 0.0);
    for (size_t c = 0; c < b.size(); ++c) {
      const double extra_hit = 1.0 / b[c];
      reg_grad_b[c] = alpha_b * b[c] + extra_row * (1.0 / (1.0 + sum_b) - extra_hit / static_cast<double>(C));
      gb[c] = total[grad_b + c] + reg_grad_b[c];
      const double hess = total[hess_b + c] + alpha_b + extra_row * extra_hit * extra_hit / static_cast<double>(C);
      db[c] = -gb[c] / hess;
    }
    if (M > 1) {
      // derivative of the terms next to the log loss along the common scale, which the rescaling removes
      double along_scale = 0.0;
      for (double v : w) along_scale += alpha * (v - equal) * v;
      for (size_t c = 0; c < b.size(); ++c) along_scale += reg_grad_b[c] * b[c];
      std::vector<size_t> free_idx;
      std::vector<double> rhs;
      for (size_t m = 0; m < M; ++m) {
        const double g = total[grad_w + m] + alpha * (w[m] - equal) - along_scale;
        gw[m] = g;
        if (w[m] > 0.0 || g < 0.0) {
          free_idx.push_back(m);
          rhs.push_back(-g);
        }
      }
      const size_t F = free_idx.size();
      std::vector<double> Hf(F * F), sol(F);
      for (size_t r = 0; r < F; ++r) {
        for (size_t c = r; c < F; ++c) {
          Hf[r * F + c] = Hf[c * F + r] = total[hess_w + free_idx[r] * M + free_idx[c]];
        }
        Hf[r * F + r] += alpha + 1e-6;
      }
      if (!SolveCholeskySPD(Hf, F, rhs, &sol)) {
        for (size_t r = 0; r < F; ++r) sol[r] = rhs[r] / Hf[r * F + r];
      }
      for (size_t r = 0; r < F; ++r) dw[free_idx[r]] = sol[r];
    }
    double next_obj = cur_obj;
    bool accepted = try_line_search(dw, db, cur_obj, 40, &next_obj);
    if (!accepted) {
      // Fallback to projected steepest descent (log-scaled on b) when the approximate Newton step
      // is not a descent direction or stalls along the simplex boundary.
      std::vector<double> sd_w(M, 0.0), sd_b(b.size(), 0.0);
      double max_dir = 0.0;
      if (M > 1) {
        for (size_t m = 0; m < M; ++m) {
          if (w[m] > 0.0 || gw[m] < 0.0) {
            sd_w[m] = -gw[m];
            max_dir = std::max(max_dir, std::fabs(sd_w[m]));
          }
        }
      }
      for (size_t c = 0; c < b.size(); ++c) {
        sd_b[c] = -b[c] * gb[c];
        max_dir = std::max(max_dir, std::fabs(sd_b[c]) / std::max(b[c], kMinIntercept));
      }
      if (max_dir > 0.0 && std::isfinite(max_dir)) {
        for (double& v : sd_w) v /= max_dir;
        for (double& v : sd_b) v /= max_dir;
        accepted = try_line_search(sd_w, sd_b, cur_obj, 40, &next_obj);
      }
    }
    if (!accepted) break;
    double max_delta = 0.0;
    for (size_t m = 0; m < M; ++m) max_delta = std::max(max_delta, std::fabs(w_try[m] - w[m]));
    for (size_t c = 0; c < b.size(); ++c) {
      const double denom = std::max(kMinIntercept, std::max(b[c], b_try[c]));
      max_delta = std::max(max_delta, std::fabs(b_try[c] - b[c]) / denom);
    }
    w.swap(w_try);
    b.swap(b_try);
    if (max_delta <= tol) break;
  }
  {
    std::vector<double> w_pruned = w;
    std::vector<double> b_pruned = b;
    bool changed = false;
    for (double& v : w_pruned) {
      if (v > 0.0 && v < 1e-6) {
        v = 0.0;
        changed = true;
      }
    }
    if (changed && rescale(&w_pruned, &b_pruned)) {
      const double obj_before = evaluate(w, b, false);
      const double obj_after = evaluate(w_pruned, b_pruned, false);
      if (std::isfinite(obj_after) && obj_after <= obj_before + 1e-9) {
        w.swap(w_pruned);
        b.swap(b_pruned);
      }
    }
  }
  std::copy(w.begin(), w.end(), out_weights);
  if (out_class_intercepts != nullptr) {
    std::fill_n(out_class_intercepts, C, 0.0);
    std::copy(b.begin(), b.end(), out_class_intercepts);
  }
}

}  // namespace detail

/*!
 * \brief Native OpenMP C++ CV multiclass softmax ensemble selector over (N, M, C) raw OOF logits.
 *
 * With ``class_shares`` the columns are class shares of forests. The probabilities are then the blended shares divided
 * by their sum instead of a softmax. The weights then sum to 1, and the intercepts are not negative.
 */
inline void SelectMulticlassEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_oof_logits = nullptr,
    bool class_shares = false) {
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(alphas);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_models <= 0 || n_classes < 2 || num_alphas <= 0) {
    Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: invalid dims n_rows=%" PRId64 ", n_models=%d, n_classes=%d, num_alphas=%d",
               n_rows, n_models, n_classes, num_alphas);
  }
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const size_t row_stride = M * C;
  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const int eff_max_iter = (max_iter > 0) ? max_iter : 200;
  const double eff_tol = (tol > 0.0) ? tol : 1e-8;
  for (int ai = 0; ai < num_alphas; ++ai) {
    if (!std::isfinite(alphas[ai]) || alphas[ai] < 0.0) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: alphas[%d] (%g) must be finite and >= 0", ai, alphas[ai]);
    }
  }

  std::vector<int> y_cls(static_cast<size_t>(n_rows), 0);
  double total_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: invalid sample_weight[%" PRId64 "]", i);
    }
    const double yv = y[i];
    if (!std::isfinite(yv) || yv < -1e-6 || yv > static_cast<double>(n_classes - 1) + 1e-6 ||
        std::fabs(yv - std::round(yv)) > 1e-6) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: y[%" PRId64 "]=%g must be an integer in [0, %d)",
                 i, yv, n_classes);
    }
    const int yi = static_cast<int>(std::llround(yv));
    y_cls[static_cast<size_t>(i)] = yi;
    const double* row = X + static_cast<size_t>(i) * row_stride;
    for (size_t q = 0; q < row_stride; ++q) {
      if (!std::isfinite(row[q])) {
        Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: non-finite X at row %" PRId64, i);
      }
    }
    total_w += wi;
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: sum of sample weights must be finite and > 0");
  }

  double chosen_alpha = alphas[0];
  double best_cv = std::numeric_limits<double>::infinity();
  bool final_solved = false;

  if (fold_ids != nullptr && num_alphas >= 1) {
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
    for (size_t fi = 0; fi < uniq_folds.size(); ++fi) fold_to_idx[uniq_folds[fi]] = static_cast<int>(fi);

    if (uniq_folds.size() >= 2) {
      const size_t F = uniq_folds.size();
      std::vector<int> alpha_order(static_cast<size_t>(num_alphas));
      std::iota(alpha_order.begin(), alpha_order.end(), 0);
      std::stable_sort(alpha_order.begin(), alpha_order.end(),
                       [alphas](int a, int b) { return alphas[a] > alphas[b]; });

      std::vector<int64_t> fold_counts(F, 0);
      std::vector<double> fold_w(F, 0.0);
      for (int64_t i = 0; i < n_rows; ++i) {
        const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
        ++fold_counts[fi];
        fold_w[fi] += (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      }
      std::vector<int64_t> fold_start(F + 1, 0);
      for (size_t fi = 0; fi < F; ++fi) fold_start[fi + 1] = fold_start[fi] + fold_counts[fi];

      std::vector<double> X_grp(static_cast<size_t>(n_rows) * row_stride);
      std::vector<int> y_grp(static_cast<size_t>(n_rows));
      std::vector<double> sw_grp(sample_weight != nullptr ? static_cast<size_t>(n_rows) : 0);
      std::vector<int64_t> grp_to_orig(out_oof_logits != nullptr ? static_cast<size_t>(n_rows) : 0);
      std::vector<int64_t> write_pos(fold_start.begin(), fold_start.begin() + static_cast<ptrdiff_t>(F));
      for (int64_t i = 0; i < n_rows; ++i) {
        const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
        const int64_t dst_i = write_pos[fi]++;
        std::copy_n(X + static_cast<size_t>(i) * row_stride, row_stride,
                    X_grp.data() + static_cast<size_t>(dst_i) * row_stride);
        y_grp[static_cast<size_t>(dst_i)] = y_cls[static_cast<size_t>(i)];
        if (sample_weight != nullptr) sw_grp[static_cast<size_t>(dst_i)] = sample_weight[i];
        if (out_oof_logits != nullptr) grp_to_orig[static_cast<size_t>(dst_i)] = i;
      }

      std::vector<double> fold_alpha_loss(F * static_cast<size_t>(num_alphas), 0.0);
      std::vector<double> fold_alpha_w(F * static_cast<size_t>(num_alphas), 0.0);
      std::vector<uint8_t> fold_solved(F, 0u);
      std::vector<double> saved_w(F * static_cast<size_t>(num_alphas) * M, 0.0);
      std::vector<double> saved_b(F * static_cast<size_t>(num_alphas) * C, 0.0);
      const int outer_threads = std::min<int>(nthreads, static_cast<int>(F));
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(outer_threads) schedule(static)
      for (int fi_i = 0; fi_i < static_cast<int>(F); ++fi_i) {
        OMP_LOOP_EX_BEGIN();
        const size_t fi = static_cast<size_t>(fi_i);
        const int64_t v_start = fold_start[fi];
        const int64_t v_end = fold_start[fi + 1];
        const int64_t n_val = v_end - v_start;
        double tr_w = 0.0;
        for (size_t fj = 0; fj < F; ++fj) {
          if (fj != fi) tr_w += fold_w[fj];
        }
        if (!(tr_w > 0.0) || n_val <= 0) continue;
        fold_solved[fi] = 1u;
        std::vector<double> w_cur(M, 1.0 / static_cast<double>(M));
        std::vector<double> b_cur(C, 0.0);
        std::vector<double> z(C);
        bool has_warm = false;
        for (int ord = 0; ord < num_alphas; ++ord) {
          const int ai = alpha_order[static_cast<size_t>(ord)];
          if (class_shares) {
            detail::FitClassShareWeightsCore(
                X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
                n_rows, v_start, v_end, tr_w, n_models, n_classes, alphas[ai], fit_intercept, eff_max_iter, eff_tol,
                /*nthreads=*/1, has_warm ? w_cur.data() : nullptr, has_warm ? b_cur.data() : nullptr,
                w_cur.data(), b_cur.data());
          } else {
            detail::FitMulticlassNonNegativeLogisticCore(
                X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
                n_rows, v_start, v_end, tr_w, n_models, n_classes, alphas[ai], fit_intercept, simplex,
                eff_max_iter, eff_tol, /*nthreads=*/1,
                has_warm ? w_cur.data() : nullptr, has_warm ? b_cur.data() : nullptr,
                w_cur.data(), b_cur.data());
          }
          has_warm = true;
          std::copy_n(w_cur.data(), M,
                      saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)) * M);
          std::copy_n(b_cur.data(), C,
                      saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)) * C);

          double sl = 0.0, sw = 0.0;
          for (int64_t p = v_start; p < v_end; ++p) {
            const double wi = (sample_weight != nullptr) ? sw_grp[static_cast<size_t>(p)] : 1.0;
            const double* row = X_grp.data() + static_cast<size_t>(p) * row_stride;
            double max_z = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < C; ++c) {
              double acc = fit_intercept ? b_cur[c] : 0.0;
              for (size_t m = 0; m < M; ++m) {
                if (w_cur[m] != 0.0) acc += w_cur[m] * row[m * C + c];
              }
              z[c] = acc;
              if (acc > max_z) max_z = acc;
            }
            sw += wi;
            if (class_shares) {
              sl += wi * detail::ClassShareLogLoss(z.data(), C, static_cast<size_t>(y_grp[static_cast<size_t>(p)]));
              continue;
            }
            double sum_exp = 0.0;
            for (size_t c = 0; c < C; ++c) sum_exp += std::exp(z[c] - max_z);
            sl += wi * ((max_z - z[static_cast<size_t>(y_grp[static_cast<size_t>(p)])]) + std::log(sum_exp));
          }
          fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sl;
          fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = sw;
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();

      int best_ai = 0;
      bool any_valid_cv = false;
      for (int ai = 0; ai < num_alphas; ++ai) {
        double sl = 0.0, sw = 0.0;
        for (size_t fi = 0; fi < F; ++fi) {
          sl += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
          sw += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
        }
        if (sw > 0.0) {
          const double loss_a = sl / sw;
          if (std::isfinite(loss_a) && loss_a < best_cv) {
            best_cv = loss_a;
            chosen_alpha = alphas[ai];
            best_ai = ai;
            any_valid_cv = true;
          }
        }
      }
      if (!any_valid_cv) {
        Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: no usable CV folds with positive train and valid weight");
      }
      int solved_cnt = 0;
      for (size_t fi = 0; fi < F; ++fi) solved_cnt += (fold_solved[fi] != 0u) ? 1 : 0;
      std::vector<double> warm_w(M, 0.0), warm_b(C, 0.0);
      const double inv_solved = 1.0 / static_cast<double>(std::max(1, solved_cnt));
      for (size_t fi = 0; fi < F; ++fi) {
        if (fold_solved[fi] == 0u) continue;
        const double* sw_src = saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * M;
        const double* sb_src = saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * C;
        for (size_t m = 0; m < M; ++m) warm_w[m] += sw_src[m] * inv_solved;
        for (size_t c = 0; c < C; ++c) warm_b[c] += sb_src[c] * inv_solved;
      }
      std::vector<double> cb_final(C, 0.0);
      if (class_shares) {
        detail::FitClassShareWeightsCore(
            X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
            n_rows, 0, 0, total_w, n_models, n_classes, chosen_alpha, fit_intercept, eff_max_iter, eff_tol, nthreads,
            warm_w.data(), warm_b.data(), out_weights, cb_final.data());
      } else {
        detail::FitMulticlassNonNegativeLogisticCore(
            X_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
            n_rows, 0, 0, total_w, n_models, n_classes, chosen_alpha, fit_intercept, simplex,
            eff_max_iter, eff_tol, nthreads, warm_w.data(), warm_b.data(),
            out_weights, fit_intercept ? cb_final.data() : nullptr);
      }
      if (out_class_intercepts != nullptr) {
        std::copy_n(cb_final.data(), C, out_class_intercepts);
      }
      if (out_oof_logits != nullptr) {
        for (size_t fi = 0; fi < F; ++fi) {
          const double* wf = (fold_solved[fi] != 0u)
                                 ? (saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * M)
                                 : out_weights;
          const double* bf = (fold_solved[fi] != 0u)
                                 ? (saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * C)
                                 : cb_final.data();
          for (int64_t p = fold_start[fi]; p < fold_start[fi + 1]; ++p) {
            const double* row = X_grp.data() + static_cast<size_t>(p) * row_stride;
            double* dst = out_oof_logits + static_cast<size_t>(grp_to_orig[static_cast<size_t>(p)]) * C;
            for (size_t c = 0; c < C; ++c) {
              double acc = fit_intercept ? bf[c] : 0.0;
              for (size_t m = 0; m < M; ++m) {
                if (wf[m] != 0.0) acc += wf[m] * row[m * C + c];
              }
              dst[c] = acc;
            }
          }
        }
      }
      final_solved = true;
    }
  }

  if (!final_solved) {
    std::vector<double> cb_local(C, 0.0);
    if (class_shares) {
      detail::FitClassShareWeightsCore(
          X, y_cls.data(), sample_weight, n_rows, 0, 0, total_w, n_models, n_classes,
          chosen_alpha, fit_intercept, eff_max_iter, eff_tol, nthreads, nullptr, nullptr, out_weights,
          cb_local.data());
    } else {
      detail::FitMulticlassNonNegativeLogisticCore(
          X, y_cls.data(), sample_weight, n_rows, 0, 0, total_w, n_models, n_classes,
          chosen_alpha, fit_intercept, simplex, eff_max_iter, eff_tol, nthreads,
          nullptr, nullptr, out_weights, fit_intercept ? cb_local.data() : nullptr);
    }
    if (out_class_intercepts != nullptr) {
      std::copy_n(cb_local.data(), C, out_class_intercepts);
    }
    double sl = 0.0;
    std::vector<double> z(C);
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      const double* row = X + static_cast<size_t>(i) * row_stride;
      double max_z = -std::numeric_limits<double>::infinity();
      for (size_t c = 0; c < C; ++c) {
        double acc = fit_intercept ? cb_local[c] : 0.0;
        for (size_t m = 0; m < M; ++m) {
          if (out_weights[m] != 0.0) acc += out_weights[m] * row[m * C + c];
        }
        z[c] = acc;
        if (out_oof_logits != nullptr) {
          out_oof_logits[static_cast<size_t>(i) * C + c] = acc;
        }
        if (acc > max_z) max_z = acc;
      }
      if (class_shares) {
        sl += wi * detail::ClassShareLogLoss(z.data(), C, static_cast<size_t>(y_cls[static_cast<size_t>(i)]));
        continue;
      }
      double sum_exp = 0.0;
      for (size_t c = 0; c < C; ++c) sum_exp += std::exp(z[c] - max_z);
      sl += wi * ((max_z - z[static_cast<size_t>(y_cls[static_cast<size_t>(i)])]) + std::log(sum_exp));
    }
    best_cv = sl / total_w;
  }

  if (!std::isfinite(best_cv)) {
    Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCV: numerical failure produced non-finite loss");
  }
  if (out_best_alpha != nullptr) *out_best_alpha = chosen_alpha;
  if (out_cv_loss != nullptr) *out_cv_loss = best_cv;
}

namespace detail {

/*!
 * \brief Compute weighted multiclass softmax logloss at inverse temperature s = 1/T
 *        over rows in [0, n_rows) excluding [excl_start, excl_end), or only on [excl_start, excl_end)
 *        when only_range is true. Shift-invariant (cancellation-free even for large logit offsets).
 */
inline double EvalMulticlassTempLoss(const double* logits,
                                     const int* y_cls,
                                     const double* sample_weight,
                                     int64_t n_rows,
                                     size_t C,
                                     int64_t range_start,
                                     int64_t range_end,
                                     bool only_range,
                                     double s,
                                     double* out_w_sum = nullptr) {
  double loss_sum = 0.0;
  double w_sum = 0.0;
  const int64_t lo = only_range ? range_start : 0;
  const int64_t hi = only_range ? range_end : n_rows;
  for (int64_t i = lo; i < hi; ++i) {
    if (!only_range && i >= range_start && i < range_end) continue;
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = logits + static_cast<size_t>(i) * C;
    double z_max = row[0];
    for (size_t c = 1; c < C; ++c) {
      if (row[c] > z_max) z_max = row[c];
    }
    // Shift by z_max so d_c <= 0; guard overflow on extreme finite spans (e.g. +1e308 vs -1e308).
    double sum_exp = 0.0;
    for (size_t c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      sum_exp += std::isfinite(dc) ? std::exp(s * dc) : 0.0;
    }
    const double dy = row[static_cast<size_t>(y_cls[static_cast<size_t>(i)])] - z_max;
    if (!std::isfinite(dy) || !std::isfinite(s * dy)) {
      return std::numeric_limits<double>::infinity();
    }
    loss_sum += wi * (std::log(sum_exp) - s * dy);
    w_sum += wi;
  }
  if (out_w_sum != nullptr) *out_w_sum = w_sum;
  return (w_sum > 0.0) ? (loss_sum / w_sum) : std::numeric_limits<double>::infinity();
}

/*!
 * \brief Fit strictly convex 1-D inverse temperature s = 1/T in [s_lo, s_hi] via damped Newton-Raphson.
 */
inline double FitMulticlassInvTempCore(const double* logits,
                                       const int* y_cls,
                                       const double* sample_weight,
                                       int64_t n_rows,
                                       size_t C,
                                       int64_t excl_start,
                                       int64_t excl_end,
                                       double s_lo,
                                       double s_hi,
                                       double s_init,
                                       int max_iter,
                                       double tol) {
  double s = std::max(s_lo, std::min(s_hi, s_init));
  double cur_loss = EvalMulticlassTempLoss(logits, y_cls, sample_weight, n_rows, C,
                                           excl_start, excl_end, /*only_range=*/false, s);
  std::vector<double> d_buf(C, 0.0);
  std::vector<double> p_buf(C, 0.0);
  for (int it = 0; it < max_iter; ++it) {
    double grad = 0.0;
    double hess = 0.0;
    double w_sum = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (i >= excl_start && i < excl_end) continue;
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) continue;
      const double* row = logits + static_cast<size_t>(i) * C;
      double z_max = row[0];
      for (size_t c = 1; c < C; ++c) {
        if (row[c] > z_max) z_max = row[c];
      }
      double sum_exp = 0.0;
      for (size_t c = 0; c < C; ++c) {
        const double dc = row[c] - z_max;
        d_buf[c] = dc;
        const double ep = std::isfinite(dc) ? std::exp(s * dc) : 0.0;
        p_buf[c] = ep;
        sum_exp += ep;
      }
      const double inv_se = 1.0 / sum_exp;
      double mu = 0.0;
      for (size_t c = 0; c < C; ++c) {
        const double pc = p_buf[c] * inv_se;
        p_buf[c] = pc;
        // Skip zero-probability terms so 0.0 * (-Inf) never produces NaN on extreme logit spans.
        if (pc > 0.0) {
          mu += pc * d_buf[c];
        }
      }
      double var = 0.0;
      for (size_t c = 0; c < C; ++c) {
        if (p_buf[c] > 0.0) {
          const double diff = d_buf[c] - mu;
          var += p_buf[c] * diff * diff;
        }
      }
      const double dy = d_buf[static_cast<size_t>(y_cls[static_cast<size_t>(i)])];
      if (!std::isfinite(dy)) {
        return s;
      }
      grad += wi * (mu - dy);
      hess += wi * var;
      w_sum += wi;
    }
    if (!(w_sum > 0.0)) break;
    grad /= w_sum;
    hess /= w_sum;
    if (!std::isfinite(grad) || !std::isfinite(hess)) break;
    if (std::fabs(grad) <= tol) break;
    if ((s <= s_lo + 1e-15 && grad >= 0.0) || (s >= s_hi - 1e-15 && grad <= 0.0)) break;

    const double denom = std::max(hess, 1e-8);
    double step = -grad / denom;
    // Cap single Newton jump to avoid extreme overshoots before backtracking.
    if (step > 2.0) step = 2.0;
    else if (step < -2.0) step = -2.0;

    double alpha = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 25; ++ls) {
      const double s_try = std::max(s_lo, std::min(s_hi, s + alpha * step));
      const double ds = s_try - s;
      if (std::fabs(ds) <= 1e-15) break;
      const double next_loss = EvalMulticlassTempLoss(logits, y_cls, sample_weight, n_rows, C,
                                                      excl_start, excl_end, /*only_range=*/false, s_try);
      if (std::isfinite(next_loss) && next_loss <= cur_loss + 1e-12) {
        s = s_try;
        cur_loss = next_loss;
        accepted = true;
        if (std::fabs(ds) <= tol) {
          return s;
        }
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }
  return s;
}

inline void FitMulticlassTempFoldsParallel(const double* logits_grp,
                                           const int* y_grp,
                                           const double* sw_grp,
                                           int64_t n_rows,
                                           size_t C,
                                           const std::vector<int64_t>& fold_start,
                                           const std::vector<double>& fold_w,
                                           double s_lo,
                                           double s_hi,
                                           int max_iter,
                                           double tol,
                                           int nthreads,
                                           std::vector<double>* fold_s,
                                           std::vector<double>* fold_raw_loss_w,
                                           std::vector<double>* fold_cal_loss_w,
                                           std::vector<double>* fold_val_w,
                                           std::vector<uint8_t>* fold_ok) {
  const size_t F = fold_w.size();
  fold_s->assign(F, 1.0);
  fold_raw_loss_w->assign(F, 0.0);
  fold_cal_loss_w->assign(F, 0.0);
  fold_val_w->assign(F, 0.0);
  fold_ok->assign(F, 0u);
  const int eff_t = std::min<int>(nthreads, static_cast<int>(F));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_t) schedule(static)
  for (int fi = 0; fi < static_cast<int>(F); ++fi) {
    OMP_LOOP_EX_BEGIN();
    const size_t f = static_cast<size_t>(fi);
    double tr_w = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != f) tr_w += fold_w[fj];
    }
    if (!(tr_w > 0.0) || !(fold_w[f] > 0.0)) continue;
    const int64_t vs = fold_start[f];
    const int64_t ve = fold_start[f + 1];
    const double sf = FitMulticlassInvTempCore(
        logits_grp, y_grp, sw_grp, n_rows, C, vs, ve, s_lo, s_hi, 1.0, max_iter, tol);
    double vw_raw = 0.0;
    double vw_cal = 0.0;
    const double l_raw = EvalMulticlassTempLoss(logits_grp, y_grp, sw_grp, n_rows, C, vs, ve, true, 1.0, &vw_raw);
    const double l_cal = EvalMulticlassTempLoss(logits_grp, y_grp, sw_grp, n_rows, C, vs, ve, true, sf, &vw_cal);
    (*fold_s)[f] = sf;
    (*fold_raw_loss_w)[f] = l_raw * vw_raw;
    (*fold_cal_loss_w)[f] = l_cal * vw_cal;
    (*fold_val_w)[f] = vw_cal;
    (*fold_ok)[f] = 1u;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace detail

/*!
 * \brief Native OpenMP C++ CV-gated multiclass temperature scaling over (n_rows, n_classes) logits.
 *
 * Fits scalar temperature T in [min_temperature, max_temperature] such that calibrated logits are
 * z_cal = z / T. Only activates (out_applied = 1) when CV logloss strictly improves over T = 1.0
 * by at least min_rel_improve (relative); otherwise returns T = 1.0 and out_applied = 0.
 */
inline void FitMulticlassTemperatureCV(const double* logits,
                                       const double* y,
                                       const double* sample_weight,
                                       const uint8_t* fold_ids,
                                       int64_t n_rows,
                                       int n_classes,
                                       double min_temperature,
                                       double max_temperature,
                                       double min_rel_improve,
                                       int max_iter,
                                       double tol,
                                       int num_threads,
                                       double* out_temperature,
                                       double* out_raw_cv_loss,
                                       double* out_cal_cv_loss,
                                       int* out_applied) {
  CHECK_NOTNULL(logits);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_temperature);
  if (n_rows <= 0 || n_classes < 2) {
    Log::Fatal("FLC_FitMulticlassTemperatureCV: invalid dims n_rows=%" PRId64 ", n_classes=%d",
               n_rows, n_classes);
  }
  const double eff_min_t = (min_temperature > 0.0) ? min_temperature : 0.25;
  const double eff_max_t = (max_temperature > 0.0) ? max_temperature : 4.0;
  if (!std::isfinite(eff_min_t) || !std::isfinite(eff_max_t) || !(eff_min_t > 0.0) || eff_min_t > eff_max_t) {
    Log::Fatal("FLC_FitMulticlassTemperatureCV: invalid temperature bounds [%g, %g]",
               min_temperature, max_temperature);
  }
  const double eff_min_rel = (min_rel_improve >= 0.0) ? min_rel_improve : 1e-4;
  if (!std::isfinite(eff_min_rel)) {
    Log::Fatal("FLC_FitMulticlassTemperatureCV: min_rel_improve must be finite");
  }
  const int eff_max_iter = (max_iter > 0) ? max_iter : 50;
  const double eff_tol = (tol > 0.0) ? tol : 1e-8;
  const size_t C = static_cast<size_t>(n_classes);

  std::vector<int> y_cls(static_cast<size_t>(n_rows), 0);
  double total_w = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_FitMulticlassTemperatureCV: invalid sample_weight[%" PRId64 "]", i);
    }
    const double yv = y[i];
    if (!std::isfinite(yv) || yv < -1e-6 || yv > static_cast<double>(n_classes - 1) + 1e-6 ||
        std::fabs(yv - std::round(yv)) > 1e-6) {
      Log::Fatal("FLC_FitMulticlassTemperatureCV: y[%" PRId64 "]=%g must be an integer in [0, %d)",
                 i, yv, n_classes);
    }
    y_cls[static_cast<size_t>(i)] = static_cast<int>(std::llround(yv));
    const double* row = logits + static_cast<size_t>(i) * C;
    for (size_t c = 0; c < C; ++c) {
      if (!std::isfinite(row[c])) {
        Log::Fatal("FLC_FitMulticlassTemperatureCV: non-finite logits at row %" PRId64, i);
      }
    }
    total_w += wi;
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_FitMulticlassTemperatureCV: sum of sample weights must be finite and > 0");
  }

  const double s_lo = 1.0 / eff_max_t;
  const double s_hi = 1.0 / eff_min_t;
  const int nthreads = detail::EffectiveSelectorThreads(num_threads);

  if (fold_ids == nullptr) {
    // Without CV folds, never activate in-sample temperature scaling under a CV-gated API.
    const double raw_loss = detail::EvalMulticlassTempLoss(
        logits, y_cls.data(), sample_weight, n_rows, C, 0, 0, false, 1.0);
    *out_temperature = 1.0;
    if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_loss;
    if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = raw_loss;
    if (out_applied != nullptr) *out_applied = 0;
    return;
  }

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
  for (size_t fi = 0; fi < uniq_folds.size(); ++fi) fold_to_idx[uniq_folds[fi]] = static_cast<int>(fi);
  const size_t F = uniq_folds.size();
  if (F < 2) {
    const double raw_loss = detail::EvalMulticlassTempLoss(
        logits, y_cls.data(), sample_weight, n_rows, C, 0, 0, false, 1.0);
    *out_temperature = 1.0;
    if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_loss;
    if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = raw_loss;
    if (out_applied != nullptr) *out_applied = 0;
    return;
  }

  std::vector<int64_t> fold_counts(F, 0);
  std::vector<double> fold_w(F, 0.0);
  for (int64_t i = 0; i < n_rows; ++i) {
    const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
    ++fold_counts[fi];
    fold_w[fi] += (sample_weight != nullptr) ? sample_weight[i] : 1.0;
  }
  size_t usable = 0;
  for (size_t fi = 0; fi < F; ++fi) {
    double tr_w_f = 0.0;
    for (size_t fj = 0; fj < F; ++fj) {
      if (fj != fi) tr_w_f += fold_w[fj];
    }
    if (fold_w[fi] > 0.0 && tr_w_f > 0.0) ++usable;
  }
  if (usable < 2) {
    const double raw_loss = detail::EvalMulticlassTempLoss(
        logits, y_cls.data(), sample_weight, n_rows, C, 0, 0, false, 1.0);
    *out_temperature = 1.0;
    if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_loss;
    if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = raw_loss;
    if (out_applied != nullptr) *out_applied = 0;
    return;
  }

  std::vector<int64_t> fold_start(F + 1, 0);
  for (size_t fi = 0; fi < F; ++fi) fold_start[fi + 1] = fold_start[fi] + fold_counts[fi];

  const size_t max_dbl = std::vector<double>().max_size();
  if (static_cast<size_t>(n_rows) > max_dbl / C) {
    Log::Fatal("FLC_FitMulticlassTemperatureCV: logits buffer size (%" PRId64 " x %zu) overflows", n_rows, C);
  }
  std::vector<double> logits_grp(static_cast<size_t>(n_rows) * C);
  std::vector<int> y_grp(static_cast<size_t>(n_rows));
  std::vector<double> sw_grp(sample_weight != nullptr ? static_cast<size_t>(n_rows) : 0);
  std::vector<int64_t> write_pos(fold_start.begin(), fold_start.begin() + static_cast<ptrdiff_t>(F));
  for (int64_t i = 0; i < n_rows; ++i) {
    const size_t fi = static_cast<size_t>(fold_to_idx[fold_ids[i]]);
    const int64_t dst_i = write_pos[fi]++;
    std::copy_n(logits + static_cast<size_t>(i) * C, C, logits_grp.data() + static_cast<size_t>(dst_i) * C);
    y_grp[static_cast<size_t>(dst_i)] = y_cls[static_cast<size_t>(i)];
    if (sample_weight != nullptr) sw_grp[static_cast<size_t>(dst_i)] = sample_weight[i];
  }

  std::vector<double> fold_s, fold_raw_lw, fold_cal_lw, fold_vw;
  std::vector<uint8_t> fold_ok;
  detail::FitMulticlassTempFoldsParallel(
      logits_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
      n_rows, C, fold_start, fold_w, s_lo, s_hi, eff_max_iter, eff_tol, nthreads,
      &fold_s, &fold_raw_lw, &fold_cal_lw, &fold_vw, &fold_ok);

  double sum_raw = 0.0, sum_cal = 0.0, sum_vw = 0.0, mean_s = 0.0;
  int n_ok = 0;
  for (size_t fi = 0; fi < F; ++fi) {
    if (fold_ok[fi] == 0u) continue;
    sum_raw += fold_raw_lw[fi];
    sum_cal += fold_cal_lw[fi];
    sum_vw += fold_vw[fi];
    mean_s += fold_s[fi];
    ++n_ok;
  }
  const double raw_cv = (sum_vw > 0.0) ? (sum_raw / sum_vw) : std::numeric_limits<double>::infinity();
  const double cal_cv = (sum_vw > 0.0) ? (sum_cal / sum_vw) : std::numeric_limits<double>::infinity();
  const bool apply = (n_ok >= 2) && std::isfinite(raw_cv) && std::isfinite(cal_cv) &&
                     (cal_cv < raw_cv) && ((raw_cv - cal_cv) >= eff_min_rel * std::max(raw_cv, 1e-12));

  double out_t = 1.0;
  if (apply) {
    const double s_init = mean_s / static_cast<double>(n_ok);
    const double s_fin = detail::FitMulticlassInvTempCore(
        logits_grp.data(), y_grp.data(), sample_weight != nullptr ? sw_grp.data() : nullptr,
        n_rows, C, 0, 0, s_lo, s_hi, s_init, eff_max_iter, eff_tol);
    out_t = 1.0 / s_fin;
  }
  *out_temperature = out_t;
  if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_cv;
  if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = cal_cv;
  if (out_applied != nullptr) *out_applied = apply ? 1 : 0;
}

/*!
 * \brief Select multiclass ensemble weights with optional leak-free nested CV temperature calibration.
 */
inline void SelectMulticlassEnsembleWeightsCVCalibrated(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    bool calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied) {
  std::vector<double> oof_logits;
  if (calibrate_temperature) {
    if (n_rows <= 0 || n_classes < 2) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibrated: invalid dims n_rows=%" PRId64 ", n_classes=%d",
                 n_rows, n_classes);
    }
    const size_t max_dbl = std::vector<double>().max_size();
    if (static_cast<size_t>(n_rows) > max_dbl / static_cast<size_t>(n_classes)) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibrated: OOF logits size (%" PRId64 " x %d) overflows",
                 n_rows, n_classes);
    }
    oof_logits.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_classes), 0.0);
  }
  double cv_loss = 0.0;
  SelectMulticlassEnsembleWeightsCV(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex,
      alphas, num_alphas, fit_intercept, max_iter, tol, num_threads,
      out_weights, out_class_intercepts, out_best_alpha, &cv_loss,
      calibrate_temperature ? oof_logits.data() : nullptr);

  double temp = 1.0;
  int applied = 0;
  if (calibrate_temperature) {
    double raw_t_cv = cv_loss;
    double cal_t_cv = cv_loss;
    FitMulticlassTemperatureCV(
        oof_logits.data(), y, sample_weight, fold_ids, n_rows, n_classes,
        min_temperature, max_temperature, min_rel_improve, 50, tol, num_threads,
        &temp, &raw_t_cv, &cal_t_cv, &applied);
    if (applied != 0 && std::isfinite(temp) && temp > 0.0) {
      const double inv_t = 1.0 / temp;
      for (int m = 0; m < n_models; ++m) out_weights[m] *= inv_t;
      if (out_class_intercepts != nullptr) {
        for (int c = 0; c < n_classes; ++c) out_class_intercepts[c] *= inv_t;
      }
      cv_loss = cal_t_cv;
    }
  }
  if (out_cv_loss != nullptr) *out_cv_loss = cv_loss;
  if (out_temperature != nullptr) *out_temperature = temp;
  if (out_temp_applied != nullptr) *out_temp_applied = applied;
}

/*!
 * \brief Select the weights of a multiclass ensemble of forests, and how it makes probabilities from the blended shares.
 *
 * Fits two formulas and keeps the one with the lower CV log loss:
 *   softmax:      softmax(class_intercepts + sum_m w_m * X_m), as ``SelectMulticlassEnsembleWeightsCVCalibrated``
 *   class shares: class_intercepts + sum_m w_m * X_m, clipped at 0 and divided by its sum over the classes, with
 *                 sum(w) = 1 and class_intercepts >= 0
 * Softmax must be better by ``min_rel_softmax_gain``. Without two usable folds nothing can be compared out of fold, and
 * the class shares are used.
 */
inline void SelectMulticlassForestWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    bool calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    double min_rel_softmax_gain,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares) {
  double fold_w[256] = {0.0};
  if (fold_ids != nullptr && n_rows > 0) {
    for (int64_t i = 0; i < n_rows; ++i) {
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (std::isfinite(wi) && wi > 0.0) fold_w[fold_ids[i]] += wi;
    }
  }
  const bool has_cv = std::count_if(fold_w, fold_w + 256, [](double fw) { return fw > 0.0; }) >= 2;
  double share_alpha = 0.0;
  double share_loss = 0.0;
  // also checks the arguments
  SelectMulticlassEnsembleWeightsCV(
      X, y, sample_weight, has_cv ? fold_ids : nullptr, n_rows, n_models, n_classes, simplex, alphas, num_alphas, fit_intercept,
      max_iter, tol, num_threads, out_weights, out_class_intercepts, &share_alpha, &share_loss, nullptr, /*class_shares=*/true);

  if (has_cv) {
    std::vector<double> w(static_cast<size_t>(n_models));
    std::vector<double> b(static_cast<size_t>(n_classes));
    double alpha = 0.0, loss = 0.0, temperature = 1.0;
    int temp_applied = 0;
    SelectMulticlassEnsembleWeightsCVCalibrated(
        X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex, alphas, num_alphas, fit_intercept,
        calibrate_temperature, min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
        w.data(), b.data(), &alpha, &loss, &temperature, &temp_applied);
    if (loss < share_loss * (1.0 - min_rel_softmax_gain)) {
      std::copy(w.begin(), w.end(), out_weights);
      if (out_class_intercepts != nullptr) std::copy(b.begin(), b.end(), out_class_intercepts);
      if (out_best_alpha != nullptr) *out_best_alpha = alpha;
      if (out_cv_loss != nullptr) *out_cv_loss = loss;
      if (out_temperature != nullptr) *out_temperature = temperature;
      if (out_temp_applied != nullptr) *out_temp_applied = temp_applied;
      *out_class_shares = 0;
      return;
    }
  }
  if (out_best_alpha != nullptr) *out_best_alpha = share_alpha;
  if (out_cv_loss != nullptr) *out_cv_loss = share_loss;
  if (out_temperature != nullptr) *out_temperature = 1.0;
  if (out_temp_applied != nullptr) *out_temp_applied = 0;
  *out_class_shares = 1;
}

/*!
 * \brief Native OpenMP C++ Stage-1 OOF loss evaluator across all M candidate families.
 *
 * metric_kind:
 *   0 = regression RMSE
 *   1 = binary raw-margin logloss (scaled by sigmoid)
 *   2 = binary 1.0 - ROC-AUC (exact tie-aware)
 *   3 = binary 1.0 - PR-AUC / Average Precision (exact tie-aware)
 *   4 = multiclass raw-logit logloss (X shape (n_rows, n_models, n_classes))
 *   6 = multiclass logloss of normalized class shares (same shape)
 */
inline void ScoreStage1OOF(const double* oof,
                           const double* y,
                           const double* sample_weight,
                           int64_t n_rows,
                           int n_models,
                           int n_classes,
                           int metric_kind,
                           double sigmoid,
                           int num_threads,
                           double* out_losses) {
  CHECK_NOTNULL(oof);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_losses);
  if (n_rows <= 0 || n_models <= 0) {
    Log::Fatal("FLC_EnsembleScoreStage1OOF: invalid dims n_rows=%" PRId64 ", n_models=%d", n_rows, n_models);
  }
  const bool is_multiclass = metric_kind == 4 || metric_kind == 6;
  if (metric_kind < 0 || metric_kind > 6) {
    Log::Fatal("FLC_EnsembleScoreStage1OOF: invalid metric_kind=%d (expected 0..6)", metric_kind);
  }
  if (is_multiclass && n_classes < 2) {
    Log::Fatal("FLC_EnsembleScoreStage1OOF: multiclass metric_kind=%d requires n_classes >= 2, got %d", metric_kind,
               n_classes);
  }
  if (!std::isfinite(sigmoid) || !(sigmoid > 0.0)) {
    Log::Fatal("FLC_EnsembleScoreStage1OOF: sigmoid (%g) must be finite and > 0", sigmoid);
  }
  double total_w = 0.0;
  std::vector<int> y_cls;
  if (is_multiclass) y_cls.resize(static_cast<size_t>(n_rows), 0);
  for (int64_t i = 0; i < n_rows; ++i) {
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_EnsembleScoreStage1OOF: non-finite y[%" PRId64 "]", i);
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_EnsembleScoreStage1OOF: invalid sample_weight[%" PRId64 "]", i);
    }
    total_w += wi;
    if (metric_kind == 5 && (y[i] < 0.0 || y[i] > 1.0)) {
      Log::Fatal("FLC_EnsembleScoreStage1OOF: soft label y[%" PRId64 "]=%g must be in [0, 1]", i, y[i]);
    }
    if (is_multiclass) {
      const double yv = y[i];
      if (yv < -1e-6 || yv > static_cast<double>(n_classes - 1) + 1e-6 || std::fabs(yv - std::round(yv)) > 1e-6) {
        Log::Fatal("FLC_EnsembleScoreStage1OOF: y[%" PRId64 "]=%g must be an integer in [0, %d)", i, yv, n_classes);
      }
      y_cls[static_cast<size_t>(i)] = static_cast<int>(std::llround(yv));
    }
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_EnsembleScoreStage1OOF: sum of sample weights must be finite and > 0");
  }

  const size_t M = static_cast<size_t>(n_models);
  const size_t C = is_multiclass ? static_cast<size_t>(n_classes) : size_t{1};
  const int nthreads = std::min<int>(detail::EffectiveSelectorThreads(num_threads), n_models);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic)
  for (int m = 0; m < n_models; ++m) {
    OMP_LOOP_EX_BEGIN();
    const size_t ms = static_cast<size_t>(m);
    if (is_multiclass) {
      double loss_sum = 0.0;
      bool ok = true;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double* row = oof + (static_cast<size_t>(i) * M + ms) * C;
        double z_max = row[0];
        if (!std::isfinite(z_max)) {
          ok = false;
          break;
        }
        for (size_t c = 1; c < C; ++c) {
          if (!std::isfinite(row[c])) {
            ok = false;
            break;
          }
          if (row[c] > z_max) z_max = row[c];
        }
        if (!ok) break;
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        if (metric_kind == 6) {
          loss_sum += wi * detail::ClassShareLogLoss(row, C, static_cast<size_t>(y_cls[static_cast<size_t>(i)]));
          continue;
        }
        double sum_exp = 0.0;
        for (size_t c = 0; c < C; ++c) {
          const double dc = row[c] - z_max;
          sum_exp += std::isfinite(dc) ? std::exp(dc) : 0.0;
        }
        const double dy = row[static_cast<size_t>(y_cls[static_cast<size_t>(i)])] - z_max;
        if (!std::isfinite(dy)) {
          ok = false;
          break;
        }
        loss_sum += wi * (std::log(sum_exp) - dy);
      }
      out_losses[m] = (ok && std::isfinite(loss_sum)) ? (loss_sum / total_w) : std::numeric_limits<double>::infinity();
    } else if (metric_kind == 0) {
      double se = 0.0;
      bool ok = true;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double v = oof[static_cast<size_t>(i) * M + ms];
        if (!std::isfinite(v)) {
          ok = false;
          break;
        }
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        const double d = v - y[i];
        se += wi * d * d;
      }
      out_losses[m] = (ok && std::isfinite(se)) ? std::sqrt(std::max(0.0, se / total_w))
                                                : std::numeric_limits<double>::infinity();
    } else if (metric_kind == 1 || metric_kind == 5) {
      double ll = 0.0;
      bool ok = true;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double v = oof[static_cast<size_t>(i) * M + ms] * sigmoid;
        if (!std::isfinite(v)) {
          ok = false;
          break;
        }
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        const double yb = detail::BinaryLoglossTarget(y[i], metric_kind == 5);
        const double av = std::fabs(v);
        const double sp = (v >= 0.0) ? (v + std::log1p(std::exp(-av))) : std::log1p(std::exp(-av));
        ll += wi * (sp - yb * v);
      }
      out_losses[m] = (ok && std::isfinite(ll)) ? (ll / total_w) : std::numeric_limits<double>::infinity();
    } else {
      std::vector<double> col(static_cast<size_t>(n_rows), 0.0);
      bool ok = true;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double v = oof[static_cast<size_t>(i) * M + ms] * sigmoid;
        if (!std::isfinite(v)) {
          ok = false;
          break;
        }
        col[static_cast<size_t>(i)] = v;
      }
      if (!ok) {
        out_losses[m] = std::numeric_limits<double>::infinity();
      } else {
        std::vector<int64_t> order_buf;
        out_losses[m] = (metric_kind == 2)
                            ? detail::ComputeNegROCAUC(col.data(), y, sample_weight, n_rows, &order_buf)
                            : detail::ComputeNegPRAUC(col.data(), y, sample_weight, n_rows, &order_buf);
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

namespace detail {

/*!
 * \brief Compute exact integer doubled tie-averaged ranks ``(pos + end - 1)`` for column ``j``
 *        of row-major ``(N, M)`` matrix ``X`` (requires ``N >= 2``).
 *
 * Non-NaN entries are sorted ascending (``-0.0`` canonicalized to ``+0.0``). Constant columns
 * receive ``N - 1``; NaN entries are placed after all non-NaN entries in original row order
 * without tie-grouping, receiving ``2 * (n_non_nan + k)``. Uses 11-bit LSD radix sort when
 * ``n_non_nan >= 2048`` and ``N <= UINT32_MAX``.
 */
inline void ComputeColumnDoubledRanks(const double* X,
                                      size_t N,
                                      size_t M,
                                      size_t j,
                                      uint64_t* out_doubled) {
  std::vector<double> col_vals(N);
  std::vector<size_t> nan_rows;
  double first_val = 0.0;
  bool has_first = false;
  bool all_equal = true;
  for (size_t i = 0; i < N; ++i) {
    const double v = X[i * M + j];
    col_vals[i] = v;
    if (std::isnan(v)) {
      nan_rows.push_back(i);
      all_equal = false;
    } else if (!has_first) {
      first_val = v;
      has_first = true;
    } else if (v != first_val) {
      all_equal = false;
    }
  }
  const size_t n_nan = nan_rows.size();
  const size_t n_non_nan = N - n_nan;
  if (n_nan == 0 && all_equal) {
    const uint64_t mid = static_cast<uint64_t>(N - 1);
    for (size_t i = 0; i < N; ++i) {
      out_doubled[i] = mid;
    }
    return;
  }
  if (n_non_nan >= 2048 && N <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    RankRadixWorkspace ws;
    ws.a.reserve(n_non_nan);
    ws.b.resize(n_non_nan);
    for (size_t i = 0; i < N; ++i) {
      const double v = col_vals[i];
      if (!std::isnan(v)) {
        ws.a.push_back({DoubleToAscSortKey(v), static_cast<uint32_t>(i)});
      }
    }
    const RankRadixPair* sorted = RadixSortPairs(ws.a.data(), ws.b.data(), n_non_nan);
    size_t pos = 0;
    while (pos < n_non_nan) {
      const uint64_t cur_k = sorted[pos].key;
      size_t end = pos + 1;
      while (end < n_non_nan && sorted[end].key == cur_k) {
        ++end;
      }
      const uint64_t doubled = static_cast<uint64_t>(pos + end - 1);
      for (size_t p = pos; p < end; ++p) {
        out_doubled[static_cast<size_t>(sorted[p].tag)] = doubled;
      }
      pos = end;
    }
  } else if (n_non_nan > 0) {
    std::vector<size_t> order;
    order.reserve(n_non_nan);
    for (size_t i = 0; i < N; ++i) {
      if (!std::isnan(col_vals[i])) {
        order.push_back(i);
      }
    }
    std::sort(order.begin(), order.end(), [&col_vals](size_t a, size_t b) {
      return col_vals[a] < col_vals[b];
    });
    size_t pos = 0;
    while (pos < n_non_nan) {
      const double v0 = col_vals[order[pos]];
      size_t end = pos + 1;
      while (end < n_non_nan && col_vals[order[end]] == v0) {
        ++end;
      }
      const uint64_t doubled = static_cast<uint64_t>(pos + end - 1);
      for (size_t p = pos; p < end; ++p) {
        out_doubled[order[p]] = doubled;
      }
      pos = end;
    }
  }
  for (size_t k = 0; k < n_nan; ++k) {
    out_doubled[nan_rows[k]] = static_cast<uint64_t>(2 * (n_non_nan + k));
  }
}

/*!
 * \brief Exact tie-preserving uniform rank-mean across ``n_cols`` columns.
 *
 * Accumulates exact integer doubled ranks across columns before applying the single common
 * denominator ``2 * (n_rows - 1) * n_cols`` so mathematically tied rows remain bit-identical
 * regardless of column order.
 */
inline void ComputeUniformRankMeanScores(const double* X,
                                         int64_t n_rows,
                                         int n_cols,
                                         int num_threads,
                                         double* out_scores) {
  if (n_rows <= 0 || n_cols <= 0) {
    return;
  }
  const size_t N = static_cast<size_t>(n_rows);
  const size_t M = static_cast<size_t>(n_cols);
  if (n_rows == 1) {
    out_scores[0] = 0.0;
    return;
  }
  std::vector<uint64_t> col_doubled(M * N);
  const int nthreads = EffectiveSelectorThreads(num_threads);
  const int c_threads = std::max(1, std::min<int>(nthreads, n_cols));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(c_threads) schedule(static) if (c_threads > 1)
  for (int col_j = 0; col_j < n_cols; ++col_j) {
    OMP_LOOP_EX_BEGIN();
    const size_t j = static_cast<size_t>(col_j);
    ComputeColumnDoubledRanks(X, N, M, j, col_doubled.data() + j * N);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  const double denom = 2.0 * static_cast<double>(n_rows - 1) * static_cast<double>(n_cols);
  const int e_threads = (n_rows >= 4096) ? nthreads : 1;
  (void)e_threads;
  #pragma omp parallel for num_threads(e_threads) schedule(static) if (e_threads > 1)
  for (int64_t i = 0; i < n_rows; ++i) {
    const size_t idx = static_cast<size_t>(i);
    uint64_t acc = 0;
    for (size_t j = 0; j < M; ++j) {
      acc += col_doubled[j * N + idx];
    }
    out_scores[idx] = static_cast<double>(acc) / denom;
  }
}

}  // namespace detail

/*!
 * \brief Exact tie-averaged column-wise rank normalization to [0, 1].
 *
 * For each column independently, sorts non-NaN entries in ascending order (with ``-0.0``
 * canonicalized to ``+0.0``) and assigns tie-averaged normalized ranks
 * ``0.5 * (start + end - 1) / (n_rows - 1)``. Constant columns with ``n_rows >= 2`` receive
 * ``0.5``; single-row inputs (``n_rows == 1``) receive ``0.0``; NaN entries are placed after all
 * non-NaN entries in original row order and are not tie-grouped with each other (matching NumPy
 * mergesort and ``FLC_EnsembleAggregatePredictions``). Uses 11-bit LSD radix sort when
 * ``n_non_nan >= 2048`` and ``n_rows <= UINT32_MAX``. Safe for in-place execution (``X == out``).
 */
inline void RankNormalizeCols(const double* X,
                              int64_t n_rows,
                              int n_cols,
                              int num_threads,
                              double* out) {
  if (n_rows < 0 || n_cols < 0) {
    Log::Fatal("FLC_RankNormalizeCols: n_rows (%" PRId64 ") and n_cols (%d) must be >= 0",
               n_rows, n_cols);
  }
  if (n_rows == 0 || n_cols == 0) {
    return;
  }
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(out);
  if (n_rows > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(n_cols)) {
    Log::Fatal("FLC_RankNormalizeCols: matrix size n_rows (%" PRId64 ") * n_cols (%d) overflows int64",
               n_rows, n_cols);
  }
  const size_t N = static_cast<size_t>(n_rows);
  const size_t M = static_cast<size_t>(n_cols);
  if (n_rows == 1) {
    for (size_t j = 0; j < M; ++j) {
      out[j] = 0.0;
    }
    return;
  }
  const double denom = static_cast<double>(n_rows - 1);
  const int c_threads = std::max(1, std::min<int>(detail::EffectiveSelectorThreads(num_threads), n_cols));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(c_threads) schedule(static) if (c_threads > 1)
  for (int col_j = 0; col_j < n_cols; ++col_j) {
    OMP_LOOP_EX_BEGIN();
    const size_t j = static_cast<size_t>(col_j);
    std::vector<uint64_t> doubled(N);
    detail::ComputeColumnDoubledRanks(X, N, M, j, doubled.data());
    for (size_t i = 0; i < N; ++i) {
      out[i * M + j] = 0.5 * static_cast<double>(doubled[i]) / denom;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

/*!
 * \brief Evaluate a single OOF prediction vector/matrix loss natively in C++.
 *
 * task_kind:
 *   0 = regression (requires metric_kind == 0, is_prob == 0)
 *   1 = binary     (requires metric_kind in {1, 2, 3, 5})
 *   2 = multiclass (requires metric_kind in {4, 6}, num_classes >= 2, is_prob == 0)
 *
 * metric_kind:
 *   0 = regression RMSE
 *   1 = binary logloss (raw logit via softplus if is_prob == 0; clipped probability if is_prob == 1)
 *   2 = binary 1.0 - ROC-AUC (exact tie-aware)
 *   3 = binary 1.0 - PR-AUC / Average Precision (exact tie-aware)
 *   4 = multiclass raw-logit logloss (row-wise log-sum-exp over (n_rows, num_classes))
 *   5 = binary logloss against soft labels in [0, 1] (raw logit or probability, as for 1)
 *   6 = multiclass logloss of class shares: clipped at 0 and divided by their sum over the classes
 *
 * Any non-finite element in ``preds`` (including on zero-weight rows) yields ``+inf`` in ``*out_loss``.
 */
inline void EvalOOFLoss(const double* preds,
                        const double* y,
                        const double* sample_weight,
                        int64_t n_rows,
                        int num_classes,
                        int task_kind,
                        int is_prob,
                        int metric_kind,
                        double* out_loss) {
  CHECK_NOTNULL(preds);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_loss);
  if (n_rows <= 0) {
    Log::Fatal("FLC_EnsembleEvalOOFLoss: n_rows (%" PRId64 ") must be > 0", n_rows);
  }
  if (task_kind < 0 || task_kind > 2) {
    Log::Fatal("FLC_EnsembleEvalOOFLoss: invalid task_kind=%d (expected 0=regression, 1=binary, 2=multiclass)",
               task_kind);
  }
  if (is_prob != 0 && is_prob != 1) {
    Log::Fatal("FLC_EnsembleEvalOOFLoss: is_prob (%d) must be 0 or 1", is_prob);
  }
  if (task_kind == 0) {
    if (metric_kind != 0) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: regression task_kind=0 requires metric_kind=0 (RMSE), got %d",
                 metric_kind);
    }
    if (is_prob != 0) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: is_prob=1 is only valid for binary task_kind=1");
    }
  } else if (task_kind == 1) {
    if ((metric_kind < 1 || metric_kind > 3) && metric_kind != 5) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: binary task_kind=1 requires metric_kind in {1, 2, 3, 5}, got %d",
                 metric_kind);
    }
  } else {
    if (metric_kind != 4 && metric_kind != 6) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: multiclass task_kind=2 requires metric_kind in {4, 6}, got %d", metric_kind);
    }
    if (is_prob != 0) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: is_prob=1 is only valid for binary task_kind=1");
    }
    if (num_classes < 2) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: multiclass requires num_classes >= 2, got %d", num_classes);
    }
    if (n_rows > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(num_classes)) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: n_rows (%" PRId64 ") * num_classes (%d) overflows int64",
                 n_rows, num_classes);
    }
  }

  double total_w = 0.0;
  std::vector<int> y_cls;
  if (task_kind == 2) {
    y_cls.resize(static_cast<size_t>(n_rows), 0);
  }
  for (int64_t i = 0; i < n_rows; ++i) {
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: non-finite y[%" PRId64 "]", i);
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: invalid sample_weight[%" PRId64 "]", i);
    }
    total_w += wi;
    if (metric_kind == 5 && (y[i] < 0.0 || y[i] > 1.0)) {
      Log::Fatal("FLC_EnsembleEvalOOFLoss: soft label y[%" PRId64 "]=%g must be in [0, 1]", i, y[i]);
    }
    if (task_kind == 2) {
      const double yv = y[i];
      if (yv < -1e-6 || yv > static_cast<double>(num_classes - 1) + 1e-6 ||
          std::fabs(yv - std::round(yv)) > 1e-6) {
        Log::Fatal("FLC_EnsembleEvalOOFLoss: y[%" PRId64 "]=%g must be an integer in [0, %d)",
                   i, yv, num_classes);
      }
      y_cls[static_cast<size_t>(i)] = static_cast<int>(std::llround(yv));
    }
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_EnsembleEvalOOFLoss: sum of sample weights must be finite and > 0");
  }

  const double kInf = std::numeric_limits<double>::infinity();
  if (metric_kind == 0) {
    double se = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      const double v = preds[i];
      if (!std::isfinite(v)) {
        *out_loss = kInf;
        return;
      }
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (wi == 0.0) continue;
      const double d = v - y[i];
      se += wi * d * d;
    }
    *out_loss = std::isfinite(se) ? std::sqrt(std::max(0.0, se / total_w)) : kInf;
    return;
  }

  if (metric_kind == 1 || metric_kind == 5) {
    double ll = 0.0;
    if (is_prob != 0) {
      constexpr double kEps = 1e-15;
      constexpr double kOneMinusEps = 1.0 - 1e-15;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double raw_p = preds[i];
        if (!std::isfinite(raw_p)) {
          *out_loss = kInf;
          return;
        }
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        const double p = std::min(kOneMinusEps, std::max(kEps, raw_p));
        const double yb = detail::BinaryLoglossTarget(y[i], metric_kind == 5);
        ll += wi * (-(yb * std::log(p) + (1.0 - yb) * std::log(1.0 - p)));
      }
    } else {
      for (int64_t i = 0; i < n_rows; ++i) {
        const double z = preds[i];
        if (!std::isfinite(z)) {
          *out_loss = kInf;
          return;
        }
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        if (wi == 0.0) continue;
        const double yb = detail::BinaryLoglossTarget(y[i], metric_kind == 5);
        const double sp = (z >= 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
        ll += wi * (sp - yb * z);
      }
    }
    *out_loss = std::isfinite(ll) ? (ll / total_w) : kInf;
    return;
  }

  if (metric_kind == 2 || metric_kind == 3) {
    for (int64_t i = 0; i < n_rows; ++i) {
      if (!std::isfinite(preds[i])) {
        *out_loss = kInf;
        return;
      }
    }
    std::vector<int64_t> order_buf;
    *out_loss = (metric_kind == 2)
                    ? detail::ComputeNegROCAUC(preds, y, sample_weight, n_rows, &order_buf)
                    : detail::ComputeNegPRAUC(preds, y, sample_weight, n_rows, &order_buf);
    return;
  }

  // metric_kind == 4: multiclass raw-logit logloss, 6: logloss of normalized class shares
  const size_t C = static_cast<size_t>(num_classes);
  double ll = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double* row = preds + static_cast<size_t>(i) * C;
    double z_max = row[0];
    if (!std::isfinite(z_max)) {
      *out_loss = kInf;
      return;
    }
    for (size_t c = 1; c < C; ++c) {
      if (!std::isfinite(row[c])) {
        *out_loss = kInf;
        return;
      }
      if (row[c] > z_max) z_max = row[c];
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (wi == 0.0) continue;
    if (metric_kind == 6) {
      ll += wi * detail::ClassShareLogLoss(row, C, static_cast<size_t>(y_cls[static_cast<size_t>(i)]));
      continue;
    }
    double sum_exp = 0.0;
    for (size_t c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      sum_exp += std::isfinite(dc) ? std::exp(dc) : 0.0;
    }
    const double dy = row[static_cast<size_t>(y_cls[static_cast<size_t>(i)])] - z_max;
    if (!std::isfinite(dy)) {
      *out_loss = kInf;
      return;
    }
    ll += wi * (std::log(sum_exp) - dy);
  }
  *out_loss = std::isfinite(ll) ? (ll / total_w) : kInf;
}

/*!
 * \brief Round-robin interleave item positions across structural archetypes, placing deferred items last.
 *
 * Non-deferred items (``is_deferred == nullptr || is_deferred[i] == 0``) are bucketed by
 * ``archetype_ids[i]`` in first-seen archetype order and emitted one per bucket per round-robin
 * pass. Deferred items (e.g. slow DART families) are appended afterward in their original order.
 */
inline void InterleaveByArchetype(const int32_t* archetype_ids,
                                  const uint8_t* is_deferred,
                                  int n_items,
                                  int32_t* out_order) {
  if (n_items < 0) {
    Log::Fatal("FLC_EnsembleInterleaveByArchetype: n_items (%d) must be >= 0", n_items);
  }
  if (n_items == 0) {
    return;
  }
  CHECK_NOTNULL(archetype_ids);
  CHECK_NOTNULL(out_order);
  std::unordered_map<int32_t, size_t> arch_to_bucket;
  std::vector<std::vector<int32_t>> buckets;
  std::vector<int32_t> deferred;
  for (int i = 0; i < n_items; ++i) {
    if (is_deferred != nullptr && is_deferred[i] != 0) {
      deferred.push_back(static_cast<int32_t>(i));
      continue;
    }
    const int32_t aid = archetype_ids[i];
    auto it = arch_to_bucket.find(aid);
    if (it == arch_to_bucket.end()) {
      const size_t b_idx = buckets.size();
      arch_to_bucket.emplace(aid, b_idx);
      buckets.emplace_back(1, static_cast<int32_t>(i));
    } else {
      buckets[it->second].push_back(static_cast<int32_t>(i));
    }
  }
  int out_pos = 0;
  size_t max_len = 0;
  for (const auto& b : buckets) {
    if (b.size() > max_len) max_len = b.size();
  }
  for (size_t round = 0; round < max_len; ++round) {
    for (const auto& b : buckets) {
      if (round < b.size()) {
        out_order[out_pos++] = b[round];
      }
    }
  }
  for (int32_t pos : deferred) {
    out_order[out_pos++] = pos;
  }
}

/*!
 * \brief Leak-free nested-CV + fold-bagged binary ranking blend selector.
 *
 * blend_mode:
 *   0 = pr_auc_blend     (maximize PR-AUC with scale-aware calibrated LogLoss guard
 *                         ``<= min(1.005 * base_ll + 1.5e-4, 1.05 * base_ll)``)
 *   1 = auc_blend        (maximize ROC-AUC with <= +1.5% LogLoss guard)
 *   2 = roc_auc_optimal  (strictly maximize ROC-AUC with Platt probability calibration; no LogLoss veto)
 *
 * When ``fold_ids`` provides >= 2 valid folds (each with both classes present in its complement),
 * evaluates all (source_mode, beta) candidates on strictly out-of-fold nested-CV predictions (with
 * fold-complement Platt calibration for ``pr_auc_blend``) and averages the K fold-complement weight
 * vectors across ranked passing candidates.
 */
inline void SelectBinaryRankBlendCV(const double* X_sel,
                                    const double* y,
                                    const double* sample_weight,
                                    const uint8_t* fold_ids,
                                    int64_t n_rows,
                                    int n_sel,
                                    int blend_mode,
                                    const double* alphas,
                                    int num_alphas,
                                    int caruana_steps,
                                    bool fit_intercept,
                                    int num_threads,
                                    double* out_weights,
                                    double* out_intercept,
                                    double* out_best_alpha) {
  CHECK_NOTNULL(X_sel);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  const size_t N = static_cast<size_t>(n_rows);
  const size_t Ms = static_cast<size_t>(n_sel);
  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  const int eff_steps = (caruana_steps > 0) ? caruana_steps : 50;
  const int caruana_metric = (blend_mode == 0) ? 3 : 2;
  const bool align_bias = fit_intercept;
  // Decide large-N Caruana shortlist/early-stop once from outer n_rows so CV folds and refit stay identical.
  const bool large_n_caruana = (n_rows >= 100000);

  std::vector<double> w_log(Ms, 0.0);
  double b_log = 0.0, best_alpha = 0.0, cv_loss = 0.0;
  SelectEnsembleWeightsCV(
      X_sel, y, sample_weight, fold_ids, n_rows, n_sel,
      /*solver_kind=*/2, /*eval_space=*/2, alphas, num_alphas, fit_intercept,
      /*max_iter=*/500, /*tol=*/1e-8, num_threads,
      w_log.data(), &b_log, &best_alpha, &cv_loss);
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;

  // Check whether fold_ids provides >= 2 positive-weight CV folds with both classes in every complement
  // (summing complementary folds directly to avoid catastrophic floating-point cancellation).
  std::vector<int> fold_map(256, -1);
  int n_folds_raw = 0;
  std::vector<int64_t> fold_cnt_raw;
  std::vector<double> fold_w_pos_raw, fold_w_neg_raw;
  bool use_nested_cv = false;
  if (fold_ids != nullptr && n_rows >= 4) {
    for (int64_t i = 0; i < n_rows; ++i) {
      const int raw_f = static_cast<int>(fold_ids[i]);
      if (fold_map[static_cast<size_t>(raw_f)] < 0) {
        fold_map[static_cast<size_t>(raw_f)] = n_folds_raw++;
        fold_cnt_raw.push_back(0);
        fold_w_pos_raw.push_back(0.0);
        fold_w_neg_raw.push_back(0.0);
      }
      const int f = fold_map[static_cast<size_t>(raw_f)];
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      ++fold_cnt_raw[static_cast<size_t>(f)];
      if (y[i] > 0.0) {
        fold_w_pos_raw[static_cast<size_t>(f)] += wi;
      } else {
        fold_w_neg_raw[static_cast<size_t>(f)] += wi;
      }
    }
  }
  // Keep only positive-weight folds for nested CV and bagging; zero-weight folds never perturb weights.
  std::vector<int> active_fold_ids;
  std::vector<double> active_comp_w;
  if (n_folds_raw >= 2) {
    for (int f = 0; f < n_folds_raw; ++f) {
      const double fw = fold_w_pos_raw[static_cast<size_t>(f)] + fold_w_neg_raw[static_cast<size_t>(f)];
      if (!(fw > 0.0)) continue;
      double c_pos = 0.0, c_neg = 0.0;
      for (int g = 0; g < n_folds_raw; ++g) {
        if (g == f) continue;
        c_pos += fold_w_pos_raw[static_cast<size_t>(g)];
        c_neg += fold_w_neg_raw[static_cast<size_t>(g)];
      }
      if (c_pos > 0.0 && c_neg > 0.0 && std::isfinite(c_pos + c_neg)) {
        active_fold_ids.push_back(f);
        active_comp_w.push_back(c_pos + c_neg);
      }
    }
    use_nested_cv = (active_fold_ids.size() >= 2);
  }

  static const double kBetas[] = {0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0};
  constexpr int kNumBetas = static_cast<int>(sizeof(kBetas) / sizeof(kBetas[0]));
  const int num_src = (blend_mode == 0) ? 3 : 2;
  std::vector<double> w_sel = w_log;
  double intercept = b_log;

  // Scale-aware LogLoss cap for pr_auc_blend: tight ~0.5% on normal entropy, relaxed by up to
  // 1.5e-4 nats on ultra-rare-positive tables (capped at +5% relative so tiny-LL tables stay well calibrated).
  auto compute_ll_cap = [blend_mode](double base_ll, double mult) -> double {
    if (blend_mode == 0) {
      return std::min(base_ll * 1.005 + 1.5e-4, base_ll * 1.05);
    }
    return base_ll * mult + 1e-12;
  };

  // Scale-invariant effective positive sample size (sum w)^2 / (sum w^2) over positive rows.
  auto compute_eff_pos = [](const double* y_arr, const double* sw_arr, int64_t n_len) -> double {
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    for (int64_t i = 0; i < n_len; ++i) {
      if (y_arr[i] > 0.0) {
        const double wi = (sw_arr != nullptr) ? sw_arr[i] : 1.0;
        if (wi > 0.0 && std::isfinite(wi)) {
          sum_w += wi;
          sum_w2 += wi * wi;
        }
      }
    }
    return (sum_w2 > 0.0) ? ((sum_w * sum_w) / sum_w2) : 0.0;
  };

  // Variance-reduced uniform top-K weights ranked by complement PR-AUC (used as src_mode == 2 for pr_auc_blend).
  auto build_topk_pr_auc_weights = [&](const double* X_in,
                                       const double* y_in,
                                       const double* sw_in,
                                       int64_t n_in,
                                       std::vector<double>* out_w_top) {
    out_w_top->assign(Ms, 0.0);
    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(Ms);
    std::vector<double> col_buf(static_cast<size_t>(n_in), 0.0);
    std::vector<int64_t> ord_buf;
    for (size_t j = 0; j < Ms; ++j) {
      bool ok = true;
      for (int64_t i = 0; i < n_in; ++i) {
        const double v = X_in[static_cast<size_t>(i) * Ms + j];
        if (!std::isfinite(v)) {
          ok = false;
          break;
        }
        col_buf[static_cast<size_t>(i)] = v;
      }
      if (!ok) continue;
      const double neg_ap = detail::ComputeNegPRAUC(col_buf.data(), y_in, sw_in, n_in, &ord_buf);
      if (std::isfinite(neg_ap)) {
        scored.emplace_back(neg_ap, j);
      }
    }
    if (scored.empty()) {
      return;
    }
    std::sort(scored.begin(), scored.end(), [](const std::pair<double, size_t>& a, const std::pair<double, size_t>& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    const size_t k_target = std::max<size_t>(3, std::min<size_t>(8, (Ms + 2) / 3));
    const size_t k_top = std::min<size_t>(scored.size(), k_target);
    const double inv_k = 1.0 / static_cast<double>(k_top);
    for (size_t r = 0; r < k_top; ++r) {
      (*out_w_top)[scored[r].second] = inv_k;
    }
  };

  if (use_nested_cv) {
    const int n_active = static_cast<int>(active_fold_ids.size());
    // Group rows contiguously by raw fold so each fold complement is [0, fs) U [fe, N).
    std::vector<int64_t> f_start(static_cast<size_t>(n_folds_raw) + 1, 0);
    for (int f = 0; f < n_folds_raw; ++f) {
      f_start[static_cast<size_t>(f) + 1] = f_start[static_cast<size_t>(f)] + fold_cnt_raw[static_cast<size_t>(f)];
    }
    std::vector<int64_t> cursor(f_start.begin(), f_start.begin() + n_folds_raw);
    std::vector<double> X_grp(N * Ms, 0.0);
    std::vector<double> y_grp(N, 0.0);
    std::vector<double> sw_grp(sample_weight != nullptr ? N : 0, 1.0);
    for (int64_t i = 0; i < n_rows; ++i) {
      const int f = fold_map[static_cast<size_t>(fold_ids[i])];
      const int64_t dst = cursor[static_cast<size_t>(f)]++;
      std::copy(X_sel + static_cast<size_t>(i) * Ms, X_sel + (static_cast<size_t>(i) + 1) * Ms,
                X_grp.data() + static_cast<size_t>(dst) * Ms);
      y_grp[static_cast<size_t>(dst)] = y[i];
      if (sample_weight != nullptr) sw_grp[static_cast<size_t>(dst)] = sample_weight[i];
    }

    const double* sw_grp_ptr = (sample_weight != nullptr) ? sw_grp.data() : nullptr;
    std::vector<double> z_log_cv(N, 0.0);
    std::vector<double> z_rank_cv[3];
    std::vector<std::vector<double>> fold_w_rank[3];
    std::vector<double> fold_b_rank[3];
    for (int s = 0; s < num_src; ++s) {
      z_rank_cv[s].assign(N, 0.0);
      fold_w_rank[s].assign(static_cast<size_t>(n_active), std::vector<double>(Ms, 0.0));
      fold_b_rank[s].assign(static_cast<size_t>(n_active), 0.0);
    }
    // For pr_auc_blend, calibrate each (src_mode, beta) candidate strictly inside each outer fold
    // complement [0, fs) U [fe, N) and apply that calibrator out-of-fold to [fs, fe) (zero leakage).
    std::vector<std::vector<double>> z_blend_cal_cv;
    if (blend_mode == 0) {
      z_blend_cal_cv.assign(static_cast<size_t>(num_src * kNumBetas), std::vector<double>(N, 0.0));
    }

    // For large (N * M), run outer folds sequentially with full inner threads to cap peak memory.
    const bool large_problem = (N > 2000000 / std::max<size_t>(Ms, 1));
    const int f_threads = large_problem ? 1 : std::max(1, std::min<int>(nthreads, n_active));
    const int inner_threads = large_problem ? nthreads : 1;
    (void)f_threads;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(f_threads) schedule(dynamic)
    for (int af = 0; af < n_active; ++af) {
      OMP_LOOP_EX_BEGIN();
      const int f = active_fold_ids[static_cast<size_t>(af)];
      const int64_t fs = f_start[static_cast<size_t>(f)];
      const int64_t fe = f_start[static_cast<size_t>(f) + 1];
      const int64_t n_comp = n_rows - (fe - fs);
      const double comp_w = active_comp_w[static_cast<size_t>(af)];

      // 1. Fold-complement nn_logistic at best_alpha (cold-started: never sees held-out fold).
      std::vector<double> wf_log(Ms, 0.0);
      double bf_log = 0.0;
      detail::FitNonNegativeLogisticCore(
          X_grp.data(), y_grp.data(), sw_grp_ptr, n_rows, fs, fe, comp_w, n_sel,
          best_alpha, fit_intercept, /*simplex=*/false, /*max_iter=*/500, /*tol=*/1e-8,
          inner_threads, /*init_w=*/nullptr, /*init_b=*/0.0, wf_log.data(), &bf_log);
      for (int64_t i = fs; i < fe; ++i) {
        const double* row = X_grp.data() + static_cast<size_t>(i) * Ms;
        double acc = bf_log;
        for (size_t j = 0; j < Ms; ++j) acc += row[j] * wf_log[j];
        z_log_cv[static_cast<size_t>(i)] = acc;
      }

      // 2. Pack complement [0, fs) U [fe, N) for Caruana / Top-K + Platt alignment/calibration.
      std::vector<double> X_comp(static_cast<size_t>(n_comp) * Ms, 0.0);
      std::vector<double> y_comp(static_cast<size_t>(n_comp), 0.0);
      std::vector<double> sw_comp(sample_weight != nullptr ? static_cast<size_t>(n_comp) : 0, 1.0);
      int64_t dst = 0;
      for (int64_t i = 0; i < fs; ++i, ++dst) {
        std::copy(X_grp.data() + static_cast<size_t>(i) * Ms, X_grp.data() + (static_cast<size_t>(i) + 1) * Ms,
                  X_comp.data() + static_cast<size_t>(dst) * Ms);
        y_comp[static_cast<size_t>(dst)] = y_grp[static_cast<size_t>(i)];
        if (sample_weight != nullptr) sw_comp[static_cast<size_t>(dst)] = sw_grp[static_cast<size_t>(i)];
      }
      for (int64_t i = fe; i < n_rows; ++i, ++dst) {
        std::copy(X_grp.data() + static_cast<size_t>(i) * Ms, X_grp.data() + (static_cast<size_t>(i) + 1) * Ms,
                  X_comp.data() + static_cast<size_t>(dst) * Ms);
        y_comp[static_cast<size_t>(dst)] = y_grp[static_cast<size_t>(i)];
        if (sample_weight != nullptr) sw_comp[static_cast<size_t>(dst)] = sw_grp[static_cast<size_t>(i)];
      }
      const double* sw_comp_ptr = (sample_weight != nullptr) ? sw_comp.data() : nullptr;

      std::vector<double> z_log_comp;
      std::vector<double> z_blend_comp;
      if (blend_mode == 0) {
        z_log_comp.assign(static_cast<size_t>(n_comp), 0.0);
        z_blend_comp.assign(static_cast<size_t>(n_comp), 0.0);
        for (int64_t i = 0; i < n_comp; ++i) {
          const double* row = X_comp.data() + static_cast<size_t>(i) * Ms;
          double acc = bf_log;
          for (size_t j = 0; j < Ms; ++j) acc += row[j] * wf_log[j];
          z_log_comp[static_cast<size_t>(i)] = acc;
        }
      }

      std::vector<double> fam_a, fam_b, X_comp_aligned;
      detail::AlignFamiliesPlatt(X_comp.data(), y_comp.data(), sw_comp_ptr, n_comp, n_sel, align_bias,
                                 inner_threads, &fam_a, &fam_b, &X_comp_aligned);
      std::vector<double> z_comp(static_cast<size_t>(n_comp), 0.0);
      for (int src_mode = 0; src_mode < num_src; ++src_mode) {
        std::vector<double> w_car(Ms, 0.0);
        if (src_mode == 2) {
          build_topk_pr_auc_weights(X_comp_aligned.data(), y_comp.data(), sw_comp_ptr, n_comp, &w_car);
        } else {
          double best_c = 0.0;
          const double* X_car = (src_mode == 0) ? X_comp.data() : X_comp_aligned.data();
          FitCaruanaGreedy(X_car, y_comp.data(), sw_comp_ptr, n_comp, n_sel, caruana_metric,
                           eff_steps, /*init_top_k=*/0, inner_threads, w_car.data(), &best_c, large_n_caruana);
        }
        std::vector<double> w_r(Ms, 0.0);
        double b_r = 0.0;
        if (src_mode == 0) {
          w_r = w_car;
        } else {
          for (size_t j = 0; j < Ms; ++j) {
            w_r[j] = w_car[j] * fam_a[j];
            b_r += w_car[j] * fam_b[j];
          }
        }
        bool comp_finite = std::isfinite(b_r);
        for (int64_t i = 0; i < n_comp; ++i) {
          const double* row = X_comp.data() + static_cast<size_t>(i) * Ms;
          double acc = b_r;
          for (size_t j = 0; j < Ms; ++j) acc += row[j] * w_r[j];
          if (!std::isfinite(acc)) comp_finite = false;
          z_comp[static_cast<size_t>(i)] = acc;
        }
        double r_scale = 1.0, r_bias = 0.0;
        if (comp_finite) {
          detail::FitPlattCalibration(z_comp.data(), y_comp.data(), sw_comp_ptr, n_comp, inner_threads,
                                      &r_scale, &r_bias, align_bias);
        }
        if (!std::isfinite(r_scale) || r_scale <= 0.0 || !std::isfinite(r_bias)) {
          r_scale = 1.0;
          r_bias = 0.0;
        }
        for (size_t j = 0; j < Ms; ++j) w_r[j] *= r_scale;
        const double b_r_cal = align_bias ? (r_scale * b_r + r_bias) : 0.0;
        fold_w_rank[src_mode][static_cast<size_t>(af)] = w_r;
        fold_b_rank[src_mode][static_cast<size_t>(af)] = b_r_cal;
        for (int64_t i = fs; i < fe; ++i) {
          const double* row = X_grp.data() + static_cast<size_t>(i) * Ms;
          double acc = b_r_cal;
          for (size_t j = 0; j < Ms; ++j) acc += row[j] * w_r[j];
          z_rank_cv[src_mode][static_cast<size_t>(i)] = acc;
        }
        if (blend_mode == 0) {
          for (int64_t i = 0; i < n_comp; ++i) {
            z_comp[static_cast<size_t>(i)] = r_scale * z_comp[static_cast<size_t>(i)] + (align_bias ? r_bias : 0.0);
          }
          for (int bi = 0; bi < kNumBetas; ++bi) {
            const double beta = kBetas[bi];
            const double omb = 1.0 - beta;
            bool b_fin = comp_finite;
            for (int64_t i = 0; i < n_comp; ++i) {
              const double v = omb * z_log_comp[static_cast<size_t>(i)] + beta * z_comp[static_cast<size_t>(i)];
              if (!std::isfinite(v)) b_fin = false;
              z_blend_comp[static_cast<size_t>(i)] = v;
            }
            double ca = 1.0, cb = 0.0;
            if (b_fin && bi < kNumBetas - 1) {
              // beta == 1.0 is already Platt-calibrated by (r_scale, r_bias) above.
              detail::FitPlattCalibration(z_blend_comp.data(), y_comp.data(), sw_comp_ptr, n_comp, inner_threads,
                                          &ca, &cb, align_bias);
              if (!std::isfinite(ca) || ca <= 0.0 || !std::isfinite(cb)) {
                ca = 1.0;
                cb = 0.0;
              }
            }
            const double eff_cb = align_bias ? cb : 0.0;
            std::vector<double>& out_cal = z_blend_cal_cv[static_cast<size_t>(src_mode * kNumBetas + bi)];
            for (int64_t i = fs; i < fe; ++i) {
              const double raw_v = omb * z_log_cv[static_cast<size_t>(i)] +
                                   beta * z_rank_cv[src_mode][static_cast<size_t>(i)];
              out_cal[static_cast<size_t>(i)] = ca * raw_v + eff_cb;
            }
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    // Evaluate all (src_mode, beta) candidates on active-fold CV predictions only.
    std::vector<double> ev_z_log, ev_y, ev_sw;
    std::vector<double> ev_z_rank[3];
    std::vector<std::vector<double>> ev_z_blend_cal;
    ev_z_log.reserve(N);
    ev_y.reserve(N);
    for (int s = 0; s < num_src; ++s) ev_z_rank[s].reserve(N);
    if (blend_mode == 0) {
      ev_z_blend_cal.resize(static_cast<size_t>(num_src * kNumBetas));
      for (auto& v : ev_z_blend_cal) v.reserve(N);
    }
    if (sample_weight != nullptr) ev_sw.reserve(N);
    for (int af = 0; af < n_active; ++af) {
      const int f = active_fold_ids[static_cast<size_t>(af)];
      for (int64_t i = f_start[static_cast<size_t>(f)]; i < f_start[static_cast<size_t>(f) + 1]; ++i) {
        ev_z_log.push_back(z_log_cv[static_cast<size_t>(i)]);
        for (int s = 0; s < num_src; ++s) ev_z_rank[s].push_back(z_rank_cv[s][static_cast<size_t>(i)]);
        if (blend_mode == 0) {
          for (size_t ci = 0; ci < ev_z_blend_cal.size(); ++ci) {
            ev_z_blend_cal[ci].push_back(z_blend_cal_cv[ci][static_cast<size_t>(i)]);
          }
        }
        ev_y.push_back(y_grp[static_cast<size_t>(i)]);
        if (sample_weight != nullptr) ev_sw.push_back(sw_grp[static_cast<size_t>(i)]);
      }
    }
    const int64_t n_ev = static_cast<int64_t>(ev_y.size());
    const double* ev_sw_ptr = (sample_weight != nullptr) ? ev_sw.data() : nullptr;
    const double n_eff_pos_ev = compute_eff_pos(ev_y.data(), ev_sw_ptr, n_ev);

    const double base_ll_cv = detail::ComputeBinaryLoglossRaw(ev_z_log.data(), ev_y.data(), ev_sw_ptr, n_ev);
    std::vector<int64_t> order_buf;
    const double base_neg_rank_cv = (blend_mode == 0)
        ? detail::ComputeNegPRAUC(ev_z_log.data(), ev_y.data(), ev_sw_ptr, n_ev, &order_buf)
        : detail::ComputeNegROCAUC(ev_z_log.data(), ev_y.data(), ev_sw_ptr, n_ev, &order_buf);
    const double caruana_min_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.005 / std::sqrt(std::max(n_eff_pos_ev, 1.0)))
                          : ((blend_mode == 2) ? 1e-7 : 1e-5);
    const double topk_min_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.002 / std::sqrt(std::max(n_eff_pos_ev, 1.0))) : 1e-5;
    const double max_ll_mult = (blend_mode == 0) ? 1.005 : 1.015;
    const double ll_cap_cv = compute_ll_cap(base_ll_cv, max_ll_mult);

    struct PassingCand {
      double nr_cv;
      int src_mode;
      double beta;
    };
    std::vector<PassingCand> passing_cands;
    std::vector<double> z_cand_cv(static_cast<size_t>(n_ev), 0.0);
    for (int src_mode = 0; src_mode < num_src; ++src_mode) {
      bool src_finite = true;
      for (int64_t i = 0; i < n_ev; ++i) {
        if (!std::isfinite(ev_z_rank[src_mode][static_cast<size_t>(i)])) {
          src_finite = false;
          break;
        }
      }
      if (!src_finite) continue;
      const double src_min_gain = (blend_mode == 0 && src_mode == 2) ? topk_min_gain : caruana_min_gain;
      for (int bi = 0; bi < kNumBetas; ++bi) {
        const double beta = kBetas[bi];
        const double omb = 1.0 - beta;
        bool cand_finite = true;
        for (int64_t i = 0; i < n_ev; ++i) {
          const double v = omb * ev_z_log[static_cast<size_t>(i)] +
                           beta * ev_z_rank[src_mode][static_cast<size_t>(i)];
          if (!std::isfinite(v)) {
            cand_finite = false;
            break;
          }
          z_cand_cv[static_cast<size_t>(i)] = v;
        }
        if (!cand_finite) continue;
        const double nr_cv = (blend_mode == 0)
            ? detail::ComputeNegPRAUC(z_cand_cv.data(), ev_y.data(), ev_sw_ptr, n_ev, &order_buf)
            : detail::ComputeNegROCAUC(z_cand_cv.data(), ev_y.data(), ev_sw_ptr, n_ev, &order_buf);
        if (!std::isfinite(nr_cv) || !(nr_cv < base_neg_rank_cv - src_min_gain)) continue;
        bool ll_ok = true;
        if (blend_mode != 2) {
          const double ll_cv = detail::ComputeBinaryLoglossRaw(z_cand_cv.data(), ev_y.data(), ev_sw_ptr, n_ev);
          ll_ok = std::isfinite(ll_cv) && (ll_cv <= ll_cap_cv);
          if (!ll_ok && blend_mode == 0) {
            const std::vector<double>& cal_vec = ev_z_blend_cal[static_cast<size_t>(src_mode * kNumBetas + bi)];
            const double cal_ll_cv = detail::ComputeBinaryLoglossRaw(cal_vec.data(), ev_y.data(), ev_sw_ptr, n_ev);
            ll_ok = std::isfinite(cal_ll_cv) && (cal_ll_cv <= ll_cap_cv);
          }
        }
        if (ll_ok) {
          passing_cands.push_back({nr_cv, src_mode, beta});
        }
      }
    }

    // Rank all CV-passing candidates by CV PR-AUC/ROC-AUC; if the top candidate fails the final
    // full-data calibration guard, try runner-up passing candidates before reverting to nn_logistic.
    std::stable_sort(passing_cands.begin(), passing_cands.end(),
                     [](const PassingCand& a, const PassingCand& b) { return a.nr_cv < b.nr_cv; });

    if (!passing_cands.empty()) {
      const int p_threads = (n_rows >= 4096) ? nthreads : 1;
      (void)p_threads;
      std::vector<double> z_log_full(N, 0.0), z_full(N, 0.0);
      #pragma omp parallel for num_threads(p_threads) schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double* row = X_sel + static_cast<size_t>(i) * Ms;
        double acc_l = b_log;
        for (size_t j = 0; j < Ms; ++j) acc_l += row[j] * w_log[j];
        z_log_full[static_cast<size_t>(i)] = acc_l;
      }
      const double base_ll_full =
          (blend_mode != 2) ? detail::ComputeBinaryLoglossRaw(z_log_full.data(), y, sample_weight, n_rows) : 0.0;
      const double base_nr_full =
          (blend_mode != 2)
              ? ((blend_mode == 0)
                     ? detail::ComputeNegPRAUC(z_log_full.data(), y, sample_weight, n_rows, &order_buf)
                     : detail::ComputeNegROCAUC(z_log_full.data(), y, sample_weight, n_rows, &order_buf))
              : 0.0;
      const double ll_cap_full = compute_ll_cap(base_ll_full, max_ll_mult);

      // Precompute fold-bagged rank weight vectors once per source.
      std::vector<std::vector<double>> w_bag_src(static_cast<size_t>(num_src), std::vector<double>(Ms, 0.0));
      std::vector<double> b_bag_src(static_cast<size_t>(num_src), 0.0);
      const double inv_k = 1.0 / static_cast<double>(n_active);
      for (int s = 0; s < num_src; ++s) {
        for (int af = 0; af < n_active; ++af) {
          for (size_t j = 0; j < Ms; ++j) {
            w_bag_src[static_cast<size_t>(s)][j] += fold_w_rank[s][static_cast<size_t>(af)][j] * inv_k;
          }
          b_bag_src[static_cast<size_t>(s)] += fold_b_rank[s][static_cast<size_t>(af)] * inv_k;
        }
      }

      for (const auto& cand : passing_cands) {
        const int best_src = cand.src_mode;
        const double best_beta = cand.beta;
        const std::vector<double>& w_bag = w_bag_src[static_cast<size_t>(best_src)];
        const double b_bag = b_bag_src[static_cast<size_t>(best_src)];
        const double omb = 1.0 - best_beta;
        std::vector<double> w_comb(Ms, 0.0);
        bool comb_finite = std::isfinite(b_bag);
        for (size_t j = 0; j < Ms; ++j) {
          w_comb[j] = std::max(0.0, omb * w_log[j] + best_beta * w_bag[j]);
          if (!std::isfinite(w_comb[j])) comb_finite = false;
        }
        const double b_comb = align_bias ? (omb * b_log + best_beta * b_bag) : 0.0;
        if (!comb_finite || !std::isfinite(b_comb)) continue;
        #pragma omp parallel for num_threads(p_threads) schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          const double* row = X_sel + static_cast<size_t>(i) * Ms;
          double acc = b_comb;
          for (size_t j = 0; j < Ms; ++j) acc += row[j] * w_comb[j];
          z_full[static_cast<size_t>(i)] = acc;
        }
        bool full_finite = true;
        for (int64_t i = 0; i < n_rows; ++i) {
          if (!std::isfinite(z_full[static_cast<size_t>(i)])) {
            full_finite = false;
            break;
          }
        }
        if (!full_finite) continue;
        double c_scale = 1.0, c_bias = 0.0;
        detail::FitPlattCalibration(z_full.data(), y, sample_weight, n_rows, num_threads,
                                    &c_scale, &c_bias, align_bias);
        if (!std::isfinite(c_scale) || c_scale <= 0.0 || !std::isfinite(c_bias)) continue;
        bool cal_finite = true;
        for (int64_t i = 0; i < n_rows; ++i) {
          z_full[static_cast<size_t>(i)] = c_scale * z_full[static_cast<size_t>(i)] + (align_bias ? c_bias : 0.0);
          if (!std::isfinite(z_full[static_cast<size_t>(i)])) cal_finite = false;
        }
        bool accept_final = cal_finite;
        if (accept_final && blend_mode != 2) {
          const double cand_ll_full = detail::ComputeBinaryLoglossRaw(z_full.data(), y, sample_weight, n_rows);
          const double cand_nr_full = (blend_mode == 0)
              ? detail::ComputeNegPRAUC(z_full.data(), y, sample_weight, n_rows, &order_buf)
              : detail::ComputeNegROCAUC(z_full.data(), y, sample_weight, n_rows, &order_buf);
          accept_final = std::isfinite(cand_ll_full) && (cand_ll_full <= ll_cap_full) &&
                         std::isfinite(cand_nr_full) && (cand_nr_full <= base_nr_full + 1e-7);
        }
        if (accept_final) {
          for (size_t j = 0; j < Ms; ++j) w_sel[j] = c_scale * w_comb[j];
          intercept = align_bias ? (c_scale * b_comb + c_bias) : 0.0;
          break;
        }
      }
    }
  } else {
    // Fallback when fold_ids is null or has < 2 valid positive-weight folds: full-OOF selection.
    const int p_threads = (n_rows >= 4096) ? nthreads : 1;
    (void)p_threads;
    std::vector<double> z_log(N, 0.0), z_cand(N, 0.0);
    #pragma omp parallel for num_threads(p_threads) schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double* row = X_sel + static_cast<size_t>(i) * Ms;
      double al = b_log;
      for (size_t j = 0; j < Ms; ++j) {
        if (w_log[j] != 0.0) al += row[j] * w_log[j];
      }
      z_log[static_cast<size_t>(i)] = al;
    }
    const double base_ll = detail::ComputeBinaryLoglossRaw(z_log.data(), y, sample_weight, n_rows);
    std::vector<int64_t> order_buf;
    double best_neg_rank = (blend_mode == 0)
        ? detail::ComputeNegPRAUC(z_log.data(), y, sample_weight, n_rows, &order_buf)
        : detail::ComputeNegROCAUC(z_log.data(), y, sample_weight, n_rows, &order_buf);
    const double base_neg_rank = best_neg_rank;
    const double n_eff_pos_fb = compute_eff_pos(y, sample_weight, n_rows);
    const double fb_caruana_gain = (blend_mode == 0)
        ? std::max(1e-5, 0.005 / std::sqrt(std::max(n_eff_pos_fb, 1.0)))
        : ((blend_mode == 1)
               ? std::max(5e-4, 0.05 / std::sqrt(static_cast<double>(std::max<int64_t>(n_rows, 1))))
               : 1e-7);
    const double fb_topk_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.002 / std::sqrt(std::max(n_eff_pos_fb, 1.0))) : fb_caruana_gain;
    const double max_ll_mult = 1.005;
    const double ll_cap_fb = compute_ll_cap(base_ll, max_ll_mult);

    std::vector<double> fam_a, fam_b, X_aligned;
    detail::AlignFamiliesPlatt(X_sel, y, sample_weight, n_rows, n_sel, align_bias,
                               num_threads, &fam_a, &fam_b, &X_aligned);
    std::vector<double> z_rank(N, 0.0), z_rank_cal(N, 0.0);
    for (int src_mode = 0; src_mode < num_src; ++src_mode) {
      const double src_min_gain = (blend_mode == 0 && src_mode == 2) ? fb_topk_gain : fb_caruana_gain;
      std::vector<double> w_car(Ms, 0.0);
      if (src_mode == 2) {
        build_topk_pr_auc_weights(X_aligned.data(), y, sample_weight, n_rows, &w_car);
      } else {
        double best_c = 0.0;
        const double* X_car = (src_mode == 0) ? X_sel : X_aligned.data();
        FitCaruanaGreedy(X_car, y, sample_weight, n_rows, n_sel, caruana_metric,
                         eff_steps, /*init_top_k=*/0, num_threads, w_car.data(), &best_c, large_n_caruana);
      }
      std::vector<double> w_rank(Ms, 0.0);
      double b_rank_raw = 0.0;
      if (src_mode == 0) {
        w_rank = w_car;
      } else {
        for (size_t j = 0; j < Ms; ++j) {
          w_rank[j] = w_car[j] * fam_a[j];
          b_rank_raw += w_car[j] * fam_b[j];
        }
      }
      #pragma omp parallel for num_threads(p_threads) schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double* row = X_sel + static_cast<size_t>(i) * Ms;
        double ar = b_rank_raw;
        for (size_t j = 0; j < Ms; ++j) {
          if (w_rank[j] != 0.0) ar += row[j] * w_rank[j];
        }
        z_rank[static_cast<size_t>(i)] = ar;
      }
      bool rank_finite = std::isfinite(b_rank_raw);
      for (int64_t i = 0; i < n_rows; ++i) {
        if (!std::isfinite(z_rank[static_cast<size_t>(i)])) {
          rank_finite = false;
          break;
        }
      }
      if (!rank_finite) continue;
      double rank_scale = 1.0, rank_bias = 0.0;
      detail::FitPlattCalibration(z_rank.data(), y, sample_weight, n_rows, num_threads,
                                  &rank_scale, &rank_bias, align_bias);
      if (!std::isfinite(rank_scale) || rank_scale <= 0.0 || !std::isfinite(rank_bias)) {
        rank_scale = 1.0;
        rank_bias = 0.0;
      }
      for (size_t j = 0; j < Ms; ++j) w_rank[j] *= rank_scale;
      const double b_rank = align_bias ? (rank_scale * b_rank_raw + rank_bias) : 0.0;
      #pragma omp parallel for num_threads(p_threads) schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        z_rank_cal[static_cast<size_t>(i)] = rank_scale * z_rank[static_cast<size_t>(i)] +
                                             (align_bias ? rank_bias : 0.0);
      }
      for (double beta : kBetas) {
        const double omb = 1.0 - beta;
        #pragma omp parallel for num_threads(p_threads) schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          z_cand[static_cast<size_t>(i)] = omb * z_log[static_cast<size_t>(i)] +
                                           beta * z_rank_cal[static_cast<size_t>(i)];
        }
        bool cand_finite = true;
        for (int64_t i = 0; i < n_rows; ++i) {
          if (!std::isfinite(z_cand[static_cast<size_t>(i)])) {
            cand_finite = false;
            break;
          }
        }
        if (!cand_finite) continue;
        double c_scale = 1.0, c_bias = 0.0;
        detail::FitPlattCalibration(z_cand.data(), y, sample_weight, n_rows, num_threads,
                                    &c_scale, &c_bias, align_bias);
        if (!std::isfinite(c_scale) || c_scale <= 0.0 || !std::isfinite(c_bias)) continue;
        #pragma omp parallel for num_threads(p_threads) schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          z_cand[static_cast<size_t>(i)] = c_scale * z_cand[static_cast<size_t>(i)] +
                                           (align_bias ? c_bias : 0.0);
        }
        bool ll_ok = true;
        if (blend_mode != 2) {
          const double ll = detail::ComputeBinaryLoglossRaw(z_cand.data(), y, sample_weight, n_rows);
          ll_ok = std::isfinite(ll) && (ll <= ll_cap_fb);
        }
        if (ll_ok) {
          const double neg_rank = (blend_mode == 0)
              ? detail::ComputeNegPRAUC(z_cand.data(), y, sample_weight, n_rows, &order_buf)
              : detail::ComputeNegROCAUC(z_cand.data(), y, sample_weight, n_rows, &order_buf);
          const double req_thresh = (best_neg_rank == base_neg_rank) ? src_min_gain : 1e-7;
          if (std::isfinite(neg_rank) && neg_rank < best_neg_rank - req_thresh) {
            best_neg_rank = neg_rank;
            for (size_t j = 0; j < Ms; ++j) {
              w_sel[j] = c_scale * (omb * w_log[j] + beta * w_rank[j]);
            }
            intercept = align_bias ? (c_scale * (omb * b_log + beta * b_rank) + c_bias) : 0.0;
          }
        }
      }
    }
  }

  for (size_t j = 0; j < Ms; ++j) out_weights[j] = w_sel[j];
  if (out_intercept != nullptr) *out_intercept = intercept;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_SELECTOR_HPP_
