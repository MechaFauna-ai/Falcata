/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_CAUSAL_CAUSAL_SPLIT_MATH_HPP_
#define FALCATA_SRC_CAUSAL_CAUSAL_SPLIT_MATH_HPP_

#include <Falcata/causal_forest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#define CF_HD __host__ __device__ __forceinline__
#else
#define CF_HD inline
#endif

namespace Falcata {
namespace CausalMath {

CF_HD bool CFIsFinite(double x) {
#ifdef __CUDA_ARCH__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

CF_HD double CFLog(double x) {
#ifdef __CUDA_ARCH__
  return log(x);
#else
  return std::log(x);
#endif
}

CF_HD double CFExp(double x) {
#ifdef __CUDA_ARCH__
  return exp(x);
#else
  return std::exp(x);
#endif
}

CF_HD double CFErfc(double x) {
#ifdef __CUDA_ARCH__
  return erfc(x);
#else
  return std::erfc(x);
#endif
}

CF_HD double CFSqrt(double x) {
#ifdef __CUDA_ARCH__
  return sqrt(x);
#else
  return std::sqrt(x);
#endif
}

CF_HD double CFNaN() {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(0x7ff8000000000000LL);
#else
  return std::numeric_limits<double>::quiet_NaN();
#endif
}

constexpr double kEps = 1e-12;
constexpr double kProbEps = 1e-6;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kSqrt2OverPi = 0.79788456080286535588;

struct BinStats {
  double s1 = 0.0;   // sum w_i
  double sw = 0.0;   // sum w_i * W_i
  double sy = 0.0;   // sum w_i * Y_i
  double sww = 0.0;  // sum w_i * W_i^2
  double swy = 0.0;  // sum w_i * W_i * Y_i
  double st = 0.0;   // sum w_i * arm_i (original binary treated weight; 0 for continuous W)

  CF_HD void Reset() {
    s1 = 0.0;
    sw = 0.0;
    sy = 0.0;
    sww = 0.0;
    swy = 0.0;
    st = 0.0;
  }

  CF_HD void Add(const BinStats& o) {
    s1 += o.s1;
    sw += o.sw;
    sy += o.sy;
    sww += o.sww;
    swy += o.swy;
    st += o.st;
  }

  CF_HD BinStats Sub(const BinStats& o) const {
    BinStats r;
    r.s1 = s1 - o.s1;
    r.sw = sw - o.sw;
    r.sy = sy - o.sy;
    r.sww = sww - o.sww;
    r.swy = swy - o.swy;
    r.st = st - o.st;
    return r;
  }
};

CF_HD double ClampProb(double p) {
  if (p < kProbEps) return kProbEps;
  if (p > 1.0 - kProbEps) return 1.0 - kProbEps;
  return p;
}

CF_HD double BinaryEntropy(double p) {
  const double pc = ClampProb(p);
  return -(pc * CFLog(pc) + (1.0 - pc) * CFLog(1.0 - pc));
}

CF_HD double BinaryGini(double p) {
  const double pc = (p < 0.0) ? 0.0 : ((p > 1.0) ? 1.0 : p);
  return 2.0 * pc * (1.0 - pc);
}

// Compute divergence D(p_t, p_c) for binary-treatment uplift criteria (Rzepakowski & Jaroszewicz, 2012).
// Note: for uplift criteria, W is uncentered binary {0, 1}, so st == sw == n_t.
CF_HD double UpliftNodeDivergence(const BinStats& st, int32_t criterion) {
  const double n_t = st.st;
  const double n_c = st.s1 - st.st;
  if (n_t <= kEps || n_c <= kEps) {
    return 0.0;
  }
  const double y_t = st.swy;
  const double y_c = st.sy - st.swy;
  if (criterion == kCausalCriterionEuclidean) {
    const double m_t = y_t / n_t;
    const double m_c = y_c / n_c;
    const double diff = m_t - m_c;
    // Binary-distribution squared Euclidean divergence: (p_t - p_c)^2 + ((1 - p_t) - (1 - p_c))^2 = 2*(p_t - p_c)^2.
    return 2.0 * diff * diff;
  }
  const double p_t = ClampProb((y_t + kProbEps) / (n_t + 2.0 * kProbEps));
  const double p_c = ClampProb((y_c + kProbEps) / (n_c + 2.0 * kProbEps));
  if (criterion == kCausalCriterionKL) {
    return p_t * CFLog(p_t / p_c) + (1.0 - p_t) * CFLog((1.0 - p_t) / (1.0 - p_c));
  }
  // kCausalCriterionChiSquared
  const double diff = p_t - p_c;
  return (diff * diff) / (p_c * (1.0 - p_c));
}

// Compute leaf CATE estimate from sufficient statistics (returns false if degenerate).
// Note: for GRF, W and Y are pre-centered by global weighted means, eliminating catastrophic
// cancellation even when raw continuous W has a large offset (e.g. 1e10).
CF_HD bool ComputeLeafCATE(const BinStats& st,
                           bool is_binary_raw,
                           bool has_binary_arm,
                           double var_w_tol,
                           double* out_tau,
                           double* out_mean_w,
                           double* out_mean_y,
                           double* out_mean_ww,
                           double* out_mean_wy) {
  if (st.s1 <= kEps) {
    return false;
  }
  if (has_binary_arm) {
    const double n_t = st.st;
    const double n_c = st.s1 - st.st;
    if (n_t <= kEps || n_c <= kEps) {
      return false;
    }
  }
  const double inv_s1 = 1.0 / st.s1;
  const double mw = st.sw * inv_s1;
  const double my = st.sy * inv_s1;
  const double mww = st.sww * inv_s1;
  const double mwy = st.swy * inv_s1;
  if (is_binary_raw) {
    // Raw uncentered binary {0, 1} treatment (uplift criteria): direct difference in means.
    const double n_t = st.st;
    const double n_c = st.s1 - st.st;
    *out_tau = (st.swy / n_t) - ((st.sy - st.swy) / n_c);
  } else {
    const double var_w = mww - mw * mw;
    if (!(var_w > var_w_tol)) {
      return false;
    }
    *out_tau = (mwy - mw * my) / var_w;
  }
  *out_mean_w = mw;
  *out_mean_y = my;
  *out_mean_ww = mww;
  *out_mean_wy = mwy;
  return CFIsFinite(*out_tau);
}

// Precomputed parent quantities for fast split scoring across all bins.
struct ParentSplitInfo {
  BinStats total;
  double mean_w = 0.0;
  double mean_y = 0.0;
  double var_w = 0.0;
  double tau_p = 0.0;
  double parent_div = 0.0;
  bool splittable = false;
};

CF_HD ParentSplitInfo PrepareParent(const BinStats& total,
                                    int32_t criterion,
                                    bool has_binary_arm,
                                    double var_w_tol,
                                    double min_samples_leaf,
                                    double min_treatment_leaf) {
  ParentSplitInfo info;
  info.total = total;
  if (total.s1 < 2.0 * min_samples_leaf || total.s1 <= kEps) {
    return info;
  }
  if (has_binary_arm) {
    const double n_t = total.st;
    const double n_c = total.s1 - total.st;
    if (n_t < 2.0 * min_treatment_leaf || n_c < 2.0 * min_treatment_leaf) {
      return info;
    }
  }
  info.mean_w = total.sw / total.s1;
  info.mean_y = total.sy / total.s1;
  info.var_w = total.sww - total.s1 * info.mean_w * info.mean_w;
  if (!(info.var_w > var_w_tol * total.s1)) {
    return info;
  }
  const double cov_wy = total.swy - total.s1 * info.mean_w * info.mean_y;
  info.tau_p = cov_wy / info.var_w;
  if (!CFIsFinite(info.tau_p)) {
    return info;
  }
  if (criterion != kCausalCriterionGRF) {
    info.parent_div = UpliftNodeDivergence(total, criterion);
  }
  info.splittable = true;
  return info;
}

// Score a candidate split (L, R = P - L). Returns <= 0.0 if invalid or non-improving.
CF_HD double ScoreSplit(const ParentSplitInfo& p,
                        const BinStats& left,
                        int32_t criterion,
                        bool has_binary_arm,
                        double var_w_tol,
                        double min_samples_leaf,
                        double min_treatment_leaf,
                        double alpha_imbalance,
                        bool stabilize_splits,
                        bool normalization_penalty) {
  const BinStats right = p.total.Sub(left);
  const double min_child_w = (alpha_imbalance * p.total.s1 > min_samples_leaf)
                                 ? (alpha_imbalance * p.total.s1)
                                 : min_samples_leaf;
  if (left.s1 < min_child_w || right.s1 < min_child_w) {
    return -1.0;
  }
  if (has_binary_arm) {
    const double nt_l = left.st;
    const double nc_l = left.s1 - left.st;
    const double nt_r = right.st;
    const double nc_r = right.s1 - right.st;
    if (nt_l < min_treatment_leaf || nc_l < min_treatment_leaf ||
        nt_r < min_treatment_leaf || nc_r < min_treatment_leaf) {
      return -1.0;
    }
  }

  if (criterion == kCausalCriterionGRF) {
    const double mw_l = left.sw / left.s1;
    const double mw_r = right.sw / right.s1;
    const double var_l = left.sww - left.s1 * mw_l * mw_l;
    const double var_r = right.sww - right.s1 * mw_r * mw_r;
    if (!(var_l > var_w_tol * left.s1) || !(var_r > var_w_tol * right.s1)) {
      return -1.0;
    }
    // Reference GRF split stabilization enforces treatment-variation balance across children
    // as an admissibility constraint (preventing weakly-identified children), while always
    // scoring with the exact Athey-Tibshirani-Wager (2019) gradient criterion using child weights.
    if (stabilize_splits) {
      const double min_child_var = alpha_imbalance * p.var_w;
      if (var_l < min_child_var || var_r < min_child_var) {
        return -1.0;
      }
    }
    // Exact GRF gradient residual sum:
    //   R_L = sum_{i in L} w_i * (W_i - W_P) * ((Y_i - Y_P) - tau_P * (W_i - W_P))
    // Since R_L + R_R = 0 identically, pseudo-outcome sum is (n_P / V_P) * R_L, and
    //   Delta(L, R) = (n_P / V_P)^2 * R_L^2 * (1 / n_L + 1 / n_R).
    const double dwy_l = left.swy - p.mean_y * left.sw - p.mean_w * left.sy + p.mean_w * p.mean_y * left.s1;
    const double dww_l = left.sww - 2.0 * p.mean_w * left.sw + p.mean_w * p.mean_w * left.s1;
    const double r_l = dwy_l - p.tau_p * dww_l;
    const double inv_vp = p.total.s1 / p.var_w;
    const double scaled_r = inv_vp * r_l;
    const double score = (scaled_r * scaled_r) * (1.0 / left.s1 + 1.0 / right.s1);
    return (CFIsFinite(score) && score > 0.0) ? score : -1.0;
  }

  // YDF / Rzepakowski-Jaroszewicz (2012) Uplift split gain
  const double div_l = UpliftNodeDivergence(left, criterion);
  const double div_r = UpliftNodeDivergence(right, criterion);
  double gain = (left.s1 / p.total.s1) * div_l + (right.s1 / p.total.s1) * div_r - p.parent_div;
  if (!(gain > 0.0) || !CFIsFinite(gain)) {
    return -1.0;
  }
  if (normalization_penalty) {
    const double pt = p.total.st / p.total.s1;
    const double p_l_t = left.st / p.total.st;
    const double p_l_c = (left.s1 - left.st) / (p.total.s1 - p.total.st);
    const double p_lt_c = ClampProb(p_l_t);
    const double p_lc_c = ClampProb(p_l_c);
    double norm = 0.5;
    if (criterion == kCausalCriterionKL) {
      const double split_div =
          p_lt_c * CFLog(p_lt_c / p_lc_c) + (1.0 - p_lt_c) * CFLog((1.0 - p_lt_c) / (1.0 - p_lc_c));
      norm = BinaryEntropy(pt) * split_div + pt * BinaryEntropy(p_l_t) + (1.0 - pt) * BinaryEntropy(p_l_c) + 0.5;
    } else if (criterion == kCausalCriterionEuclidean) {
      // Exact Rzepakowski-Jaroszewicz (2012) Section IV Euclidean normalization using Gini impurity
      // and binary-distribution squared Euclidean divergence 2 * (p_lt - p_lc)^2.
      const double d = p_lt_c - p_lc_c;
      const double split_div = 2.0 * d * d;
      norm = BinaryGini(pt) * split_div + pt * BinaryGini(p_l_t) + (1.0 - pt) * BinaryGini(p_l_c) + 0.5;
    } else {
      // Chi-Squared normalization using Gini impurity and Pearson Chi-Squared split divergence.
      const double d = p_lt_c - p_lc_c;
      const double split_div = (d * d) / (p_lc_c * (1.0 - p_lc_c));
      norm = BinaryGini(pt) * split_div + pt * BinaryGini(p_l_t) + (1.0 - pt) * BinaryGini(p_l_c) + 0.5;
    }
    if (norm > kEps) {
      gain /= norm;
    }
  }
  return (CFIsFinite(gain) && gain > 0.0) ? gain : -1.0;
}

// Bayes-optimal finite-forest variance debiaser (Athey, Tibshirani & Wager 2019 / GRF).
// Given v_total = Var_g(bar_psi_g) and v_noise = mean_g(within_var_g) / K over G complete groups
// of size K >= 2, computes E[sigma^2 | v_raw = v_total - v_noise] under a flat prior on sigma^2 >= 0,
// avoiding zero-width CI collapse when finite-forest Monte Carlo noise exceeds signal variance.
CF_HD double BayesDebiasVariance(double v_total, double v_noise, int32_t num_groups, int32_t ci_group_size) {
  const double v_raw = v_total - v_noise;
  if (num_groups < 2 || ci_group_size < 2) {
    return CFNaN();
  }
  const double df_tot = static_cast<double>(num_groups - 1);
  const double df_noise = static_cast<double>(num_groups) * static_cast<double>(ci_group_size - 1);
  const double var_of_vraw = 2.0 * (v_total * v_total) / df_tot + 2.0 * (v_noise * v_noise) / df_noise;
  if (!(var_of_vraw > 0.0) || !CFIsFinite(var_of_vraw)) {
    return (v_raw > 0.0) ? v_raw : 0.0;
  }
  const double se = CFSqrt(var_of_vraw);
  const double z = v_raw / se;
  if (z >= -4.0) {
    // f(z) = z + phi(z) / Phi(z), where phi(z) / Phi(z) = sqrt(2/pi) * exp(-z^2/2) / erfc(-z/sqrt(2)).
    const double denom = CFErfc(-z * kInvSqrt2);
    if (denom > 1e-300) {
      const double mills = kSqrt2OverPi * CFExp(-0.5 * z * z) / denom;
      const double out = se * (z + mills);
      return (out > 0.0) ? out : 0.0;
    }
  }
  // Asymptotic Laplace continued fraction for z < -4 (u = -z > 4):
  //   phi(-u)/Phi(-u) - u = 1 / (u + 2 / (u + 3 / (u + ... + 8 / u))).
  const double u = -z;
  double cf = 8.0 / u;
  cf = 7.0 / (u + cf);
  cf = 6.0 / (u + cf);
  cf = 5.0 / (u + cf);
  cf = 4.0 / (u + cf);
  cf = 3.0 / (u + cf);
  cf = 2.0 / (u + cf);
  const double out = se / (u + cf);
  return (out > 0.0) ? out : 0.0;
}

// Compact upper-triangular 4x4 symmetric accumulator (10 doubles) for exact single-pass
// GRF influence-function BLB variance:
//   psi_t(x) = a^T v_t + c_0, where v_t = (m_w, m_y, m_ww, m_wy)
//   V_total  = a^T B a,  V_within = a^T W a.
struct Sym4x4 {
  double d[10];

  CF_HD void Reset() {
    for (int i = 0; i < 10; ++i) d[i] = 0.0;
  }

  CF_HD void AddOuter(const double v[4], double scale) {
    d[0] += scale * v[0] * v[0];
    d[1] += scale * v[0] * v[1];
    d[2] += scale * v[0] * v[2];
    d[3] += scale * v[0] * v[3];
    d[4] += scale * v[1] * v[1];
    d[5] += scale * v[1] * v[2];
    d[6] += scale * v[1] * v[3];
    d[7] += scale * v[2] * v[2];
    d[8] += scale * v[2] * v[3];
    d[9] += scale * v[3] * v[3];
  }

  CF_HD void AddScaled(const Sym4x4& o, double scale) {
    for (int i = 0; i < 10; ++i) d[i] += scale * o.d[i];
  }

  CF_HD double QuadForm(const double a[4]) const {
    const double q =
        a[0] * a[0] * d[0] + a[1] * a[1] * d[4] + a[2] * a[2] * d[7] + a[3] * a[3] * d[9] +
        2.0 * (a[0] * a[1] * d[1] + a[0] * a[2] * d[2] + a[0] * a[3] * d[3] +
               a[1] * a[2] * d[5] + a[1] * a[3] * d[6] + a[2] * a[3] * d[8]);
    return (q > 0.0) ? q : 0.0;
  }
};

// Shared host helper: finalize honest or in-sample leaves using ONLY ancestors within the same
// estimation sample (strict honesty: never falls back to structure outcomes or global training data).
inline void FinalizeCausalTreeLeaves(const BinStats* node_stats,
                                     bool is_binary_raw,
                                     bool has_binary_arm,
                                     double var_w_tol,
                                     const std::vector<int32_t>& feat,
                                     const std::vector<int32_t>& left,
                                     const std::vector<int32_t>& right,
                                     const std::vector<int32_t>& parent,
                                     std::vector<double>* out_tau,
                                     std::vector<double>* out_mw,
                                     std::vector<double>* out_my,
                                     std::vector<double>* out_mww,
                                     std::vector<double>* out_mwy,
                                     std::vector<double>* out_wt) {
  const size_t n_nodes = feat.size();
  out_tau->assign(n_nodes, 0.0);
  out_mw->assign(n_nodes, 0.0);
  out_my->assign(n_nodes, 0.0);
  out_mww->assign(n_nodes, 0.0);
  out_mwy->assign(n_nodes, 0.0);
  out_wt->assign(n_nodes, 0.0);

  if (node_stats == nullptr) {
    return;
  }

  // Propagate leaf statistics bottom-up strictly within this sample's tree.
  std::vector<BinStats> agg(node_stats, node_stats + n_nodes);
  for (int32_t u = static_cast<int32_t>(n_nodes) - 1; u >= 0; --u) {
    if (feat[static_cast<size_t>(u)] >= 0) {
      const int32_t lc = left[static_cast<size_t>(u)];
      const int32_t rc = right[static_cast<size_t>(u)];
      BinStats s;
      if (lc >= 0) s.Add(agg[static_cast<size_t>(lc)]);
      if (rc >= 0) s.Add(agg[static_cast<size_t>(rc)]);
      agg[static_cast<size_t>(u)] = s;
    }
  }

  for (size_t u = 0; u < n_nodes; ++u) {
    if (feat[u] >= 0) continue;  // internal node
    int32_t cur = static_cast<int32_t>(u);
    double tau = 0.0, mw = 0.0, my = 0.0, mww = 0.0, mwy = 0.0, wt = 0.0;
    while (cur >= 0) {
      if (ComputeLeafCATE(agg[static_cast<size_t>(cur)], is_binary_raw, has_binary_arm, var_w_tol,
                          &tau, &mw, &my, &mww, &mwy)) {
        wt = agg[static_cast<size_t>(cur)].s1;
        break;
      }
      cur = parent[static_cast<size_t>(cur)];
    }
    // If even root 0 has no usable treatment variation in this sample, leave wt = 0.0
    // so this leaf/tree does not contribute at prediction time (strict honesty & BLB isolation).
    (*out_tau)[u] = tau;
    (*out_mw)[u] = mw;
    (*out_my)[u] = my;
    (*out_mww)[u] = mww;
    (*out_mwy)[u] = mwy;
    (*out_wt)[u] = wt;
  }
}

// Acklam's rational approximation to standard normal inverse CDF (relative error < 1.15e-9).
inline double NormalQuantile(double p) {
  static constexpr double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01};
  static constexpr double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static constexpr double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00};
  constexpr double plow = 0.02425;
  constexpr double phigh = 1.0 - plow;
  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  if (p <= phigh) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
         ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

// Deterministic Philox4x32-10 PRNG (matching Falcata's RowMultPhilox10Host for exact CPU/GPU parity).
CF_HD uint32_t CFPhiloxU32(uint32_t key_lo,
                           uint32_t key_hi,
                           uint32_t c0,
                           uint32_t c1,
                           uint32_t c2,
                           uint32_t c3) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ key_lo;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ key_hi;
    c3 = lo0;
    key_lo += kW0;
    key_hi += kW1;
  }
  return c0;
}

CF_HD uint32_t CFPhiloxBounded(uint32_t key_lo,
                               uint32_t key_hi,
                               uint32_t tree_id,
                               uint32_t* step,
                               uint32_t domain,
                               uint32_t range) {
  if (range <= 1u) {
    return 0u;
  }
  const uint32_t threshold = (0u - range) % range;
  while (true) {
    const uint32_t r = CFPhiloxU32(key_lo, key_hi, tree_id, (*step)++, 0u, domain);
    const uint64_t m = static_cast<uint64_t>(r) * static_cast<uint64_t>(range);
    if (static_cast<uint32_t>(m) >= threshold) {
      return static_cast<uint32_t>(m >> 32);
    }
  }
}

}  // namespace CausalMath
}  // namespace Falcata

#undef CF_HD

#endif  // FALCATA_SRC_CAUSAL_CAUSAL_SPLIT_MATH_HPP_
