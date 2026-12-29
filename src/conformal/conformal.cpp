/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/conformal.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int32_t kCVPlusDirectThresholdFolds = 256;
constexpr double kProbBoundTol = 1e-6;
constexpr double kProbSumTol = 1e-3;

inline int ResolveOmpThreads(int32_t num_threads) {
  const int default_t = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 0) {
    return default_t;
  }
  int req = static_cast<int>(num_threads);
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && req > max_cap) {
    req = max_cap;
  }
  return req;
}

inline double SplitMix64Uniform01(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (idx + 1ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  // 53-bit uniform in [0, 1)
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// Single affine evaluation helper so all call sites in CV+ selection round identically.
inline double EvalAffine(double shift, double scale, double score) {
  return shift + scale * score;
}

inline void ValidateAlpha(double alpha, const char* fn) {
  if (!std::isfinite(alpha) || alpha <= 0.0 || alpha >= 1.0) {
    Log::Fatal("%s: alpha must be finite and strictly in (0, 1), got %g", fn, alpha);
  }
}

inline void ValidateTestWeight(double test_weight, const char* fn) {
  if (!std::isfinite(test_weight) || test_weight <= 0.0) {
    Log::Fatal("%s: test_weight must be finite and > 0, got %g", fn, test_weight);
  }
}

inline void ValidateEps(double eps, const char* fn) {
  if (!std::isfinite(eps) || eps <= 0.0) {
    Log::Fatal("%s: eps must be finite and > 0, got %g", fn, eps);
  }
}

inline void ValidateRegMode(int32_t mode, const char* fn) {
  if (mode < kConformalRegSplit || mode > kConformalRegCQRNormalized) {
    Log::Fatal("%s: invalid regression conformal mode %d (expected 0..3)", fn, mode);
  }
}

inline void ValidateClsMode(int32_t mode, const char* fn) {
  if (mode < kConformalClsLAC || mode > kConformalClsRAPS) {
    Log::Fatal("%s: invalid classification conformal mode %d (expected 0..2)", fn, mode);
  }
}

// Validate non-negative finite weights and return max positive weight (or fatal if sum <= 0).
double ValidateAndFindMaxWeight(const double* weights, int64_t n, const char* fn) {
  double max_w = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double w = weights[i];
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("%s: weights[%" PRId64 "] must be finite and >= 0, got %g", fn, i, w);
    }
    if (w > max_w) {
      max_w = w;
    }
  }
  if (max_w <= 0.0) {
    Log::Fatal("%s: at least one calibration weight must be strictly > 0", fn);
  }
  return max_w;
}

// Overflow-free exact infinity boundary test and scaled target mass calculation.
// Given calibration weight sum `cal_sum_scaled` in units of `weight_scale` (so true sum is
// `cal_sum_scaled * weight_scale`), plus positive `test_weight`, checks whether:
//   (1 - alpha) * (cal_sum + test_weight) > cal_sum  <=>  (1 - alpha) * test_weight > alpha * cal_sum.
// Returns true if target falls on the +inf test-point atom; otherwise sets `*out_target` in the
// exact same units as `cal_sum_scaled` (guaranteed finite and <= cal_sum_scaled).
bool ComputeScaledTargetMass(double cal_sum_scaled,
                             double weight_scale,
                             double test_weight,
                             double alpha,
                             double* out_target) {
  // Normalize weight_scale and test_weight to [0, 1] so no product or sum can overflow.
  const double s_max = std::max(weight_scale, test_weight);
  const long double cal_common =
      static_cast<long double>(cal_sum_scaled) * (static_cast<long double>(weight_scale) / static_cast<long double>(s_max));
  const long double tw_common = static_cast<long double>(test_weight) / static_cast<long double>(s_max);
  const long double ld_alpha = static_cast<long double>(alpha);
  const long double one_minus_alpha = 1.0L - ld_alpha;
  // Exact boundary check: avoids rounding (1 - alpha) * (S + T) down to S when alpha < T / (S + T).
  if (one_minus_alpha * tw_common > ld_alpha * cal_common) {
    return true;
  }
  // Now test_weight / weight_scale <= (alpha / (1 - alpha)) * cal_sum_scaled is guaranteed finite.
  const long double tw_in_cal = static_cast<long double>(test_weight) / static_cast<long double>(weight_scale);
  const long double total_mass = static_cast<long double>(cal_sum_scaled) + tw_in_cal;
  const long double target_ld = one_minus_alpha * total_mass;
  if (target_ld > static_cast<long double>(cal_sum_scaled)) {
    return true;
  }
  *out_target = static_cast<double>(target_ld);
  return false;
}

// Snap a rank target down to an exact integer ONLY when within 4 ULPs of an integer (prevents
// decimal representation artifacts like alpha=0.7 -> 3.0000000000000004 from bumping rank 3 -> 4,
// while preserving strict conservatism on genuinely non-integer ranks).
int64_t SafeUnweightedRank(double cal_n, double test_weight, double alpha, bool* is_inf) {
  double target = 0.0;
  if (ComputeScaledTargetMass(cal_n, 1.0, test_weight, alpha, &target)) {
    *is_inf = true;
    return 0;
  }
  *is_inf = false;
  const double nearest = std::round(target);
  const double tol = 4.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, nearest);
  double adj_target = target;
  if (target > nearest && (target - nearest) <= tol) {
    adj_target = nearest;
  }
  if (adj_target >= cal_n) {
    return static_cast<int64_t>(cal_n);
  }
  const int64_t rank = static_cast<int64_t>(std::ceil(adj_target));
  return std::max<int64_t>(1, std::min<int64_t>(rank, static_cast<int64_t>(cal_n)));
}

inline double ComputeRegScore(int32_t mode, double y, double a, double b, double eps, const char* fn, int64_t row) {
  double score = 0.0;
  if (mode == kConformalRegSplit) {
    score = std::fabs(y - a);
  } else if (mode == kConformalRegNormalized) {
    const double scale = std::max(b, eps);
    score = std::fabs(y - a) / scale;
  } else {
    const double err = std::max(a - y, y - b);
    if (mode == kConformalRegCQR) {
      score = err;
    } else {
      const double diff = b - a;
      if (!std::isfinite(diff)) {
        Log::Fatal("%s: CQR-r quantile width (upper - lower) overflowed at row %" PRId64, fn, row);
      }
      const double width = std::max(diff, eps);
      score = err / width;
    }
  }
  if (!std::isfinite(score)) {
    Log::Fatal("%s: derived nonconformity score overflowed to non-finite value at row %" PRId64, fn, row);
  }
  return score;
}

void ValidateProbMatrix(const double* probs, int64_t n, int32_t num_classes, const char* fn) {
  for (int64_t i = 0; i < n; ++i) {
    const double* row = probs + i * static_cast<int64_t>(num_classes);
    double sum_p = 0.0;
    for (int32_t c = 0; c < num_classes; ++c) {
      if (!std::isfinite(row[c]) || row[c] < -kProbBoundTol || row[c] > 1.0 + kProbBoundTol) {
        Log::Fatal("%s: probability %g out of [0, 1] at row %" PRId64 ", class %d", fn, row[c], i, c);
      }
      sum_p += row[c];
    }
    if (!std::isfinite(sum_p) || std::fabs(sum_p - 1.0) > kProbSumTol) {
      Log::Fatal("%s: probabilities at row %" PRId64 " sum to %g (expected 1.0 within %g)",
                 fn, i, sum_p, kProbSumTol);
    }
  }
}

// Compute exact weighted quantile from pre-sorted (score, rescaled_weight) arrays.
double WeightedQuantileFromSorted(const std::vector<double>& sorted_scores,
                                  const std::vector<double>& prefix_w,
                                  double total_cal_weight,
                                  double weight_scale,
                                  double test_weight,
                                  double alpha) {
  double target = 0.0;
  if (ComputeScaledTargetMass(total_cal_weight, weight_scale, test_weight, alpha, &target)) {
    return std::numeric_limits<double>::infinity();
  }
  if (target <= 0.0) {
    return sorted_scores.front();
  }
  auto it = std::lower_bound(prefix_w.begin() + 1, prefix_w.end(), target);
  if (it == prefix_w.end()) {
    // target <= total_cal_weight was already verified; floating-point tail falls on last element.
    return sorted_scores.back();
  }
  const size_t idx = static_cast<size_t>(it - (prefix_w.begin() + 1));
  return sorted_scores[idx];
}

// Exact weighted order statistic across K pre-sorted affine sequences:
//   A_k[j] = EvalAffine(shift[k], scale[k], sorted_scores[fold_offsets[k] + j])
// with scale[k] > 0. Finds v* such that:
//   sum_{A_k[j] < v*} w_{k,j} < target <= sum_{A_k[j] <= v*} w_{k,j}.
// Uses count-weighted median of active midpoints: guaranteed >= 25% element elimination per
// step, O(K log^2 n) worst-case, zero subtraction drift, plus strict progress guard.
double SelectWeightedOrderStatKSorted(const int64_t* fold_offsets,
                                      const double* sorted_scores,
                                      const double* prefix_weights,
                                      int32_t num_folds,
                                      const double* shifts,
                                      const double* scales,
                                      double target,
                                      double total_cal_weight,
                                      std::vector<int64_t>* lo_buf,
                                      std::vector<int64_t>* hi_buf,
                                      std::vector<std::pair<double, int64_t>>* cand_buf) {
  if (target > total_cal_weight) {
    return std::numeric_limits<double>::infinity();
  }
  auto& lo = *lo_buf;
  auto& hi = *hi_buf;
  auto& cands = *cand_buf;
  lo.resize(static_cast<size_t>(num_folds));
  hi.resize(static_cast<size_t>(num_folds));
  for (int32_t k = 0; k < num_folds; ++k) {
    lo[static_cast<size_t>(k)] = 0;
    hi[static_cast<size_t>(k)] = fold_offsets[k + 1] - fold_offsets[k];
  }

  if (target <= 0.0) {
    double min_val = std::numeric_limits<double>::infinity();
    for (int32_t k = 0; k < num_folds; ++k) {
      if (hi[static_cast<size_t>(k)] > 0) {
        const double v = EvalAffine(shifts[k], scales[k], sorted_scores[fold_offsets[k]]);
        if (v < min_val) min_val = v;
      }
    }
    return min_val;
  }

  int64_t prev_active = std::numeric_limits<int64_t>::max();
  for (;;) {
    cands.clear();
    int64_t total_active = 0;
    for (int32_t k = 0; k < num_folds; ++k) {
      const int64_t l = lo[static_cast<size_t>(k)];
      const int64_t h = hi[static_cast<size_t>(k)];
      if (l < h) {
        const int64_t cnt = h - l;
        const int64_t mid = l + (cnt >> 1);
        const double v = EvalAffine(shifts[k], scales[k], sorted_scores[fold_offsets[k] + mid]);
        if (!std::isfinite(v)) {
          Log::Fatal("PredictConformalCVPlus: non-finite affine candidate during K-sorted selection");
        }
        cands.emplace_back(v, cnt);
        total_active += cnt;
      }
    }
    if (cands.empty()) {
      // target <= total_cal_weight was verified, so return max across folds on tie/rounding boundary.
      double max_val = -std::numeric_limits<double>::infinity();
      for (int32_t k = 0; k < num_folds; ++k) {
        const int64_t len = fold_offsets[k + 1] - fold_offsets[k];
        if (len > 0) {
          const double v = EvalAffine(shifts[k], scales[k], sorted_scores[fold_offsets[k] + len - 1]);
          if (v > max_val) max_val = v;
        }
      }
      return max_val;
    }
    if (total_active >= prev_active) {
      Log::Fatal("PredictConformalCVPlus: K-sorted selection failed to make strict progress");
    }
    prev_active = total_active;

    std::sort(cands.begin(), cands.end(),
              [](const std::pair<double, int64_t>& x, const std::pair<double, int64_t>& y) {
                return x.first < y.first;
              });
    const int64_t half_cnt = (total_active + 1) >> 1;
    int64_t acc_cnt = 0;
    double pivot = cands.back().first;
    for (const auto& kv : cands) {
      acc_cnt += kv.second;
      if (acc_cnt >= half_cnt) {
        pivot = kv.first;
        break;
      }
    }

    long double w_lt = 0.0L;
    long double w_le = 0.0L;
    int64_t lt_idx[kCVPlusDirectThresholdFolds];
    int64_t le_idx[kCVPlusDirectThresholdFolds];
    for (int32_t k = 0; k < num_folds; ++k) {
      const int64_t base = fold_offsets[k];
      const int64_t pw_base = base + static_cast<int64_t>(k);
      const int64_t l = lo[static_cast<size_t>(k)];
      const int64_t h = hi[static_cast<size_t>(k)];
      if (l >= h) {
        lt_idx[k] = l;
        le_idx[k] = l;
        w_lt += static_cast<long double>(prefix_weights[pw_base + l]);
        w_le += static_cast<long double>(prefix_weights[pw_base + l]);
        continue;
      }
      const double a_k = shifts[k];
      const double b_k = scales[k];
      int64_t left = l;
      int64_t right = h;
      while (left < right) {
        const int64_t mid = left + ((right - left) >> 1);
        const double val = EvalAffine(a_k, b_k, sorted_scores[base + mid]);
        if (val < pivot) {
          left = mid + 1;
        } else {
          right = mid;
        }
      }
      const int64_t lt = left;

      left = lt;
      right = h;
      while (left < right) {
        const int64_t mid = left + ((right - left) >> 1);
        const double val = EvalAffine(a_k, b_k, sorted_scores[base + mid]);
        if (val <= pivot) {
          left = mid + 1;
        } else {
          right = mid;
        }
      }
      const int64_t le = left;

      lt_idx[k] = lt;
      le_idx[k] = le;
      w_lt += static_cast<long double>(prefix_weights[pw_base + lt]);
      w_le += static_cast<long double>(prefix_weights[pw_base + le]);
    }

    const long double target_ld = static_cast<long double>(target);
    if (w_lt < target_ld && target_ld <= w_le) {
      return pivot;
    }
    if (target_ld <= w_lt) {
      for (int32_t k = 0; k < num_folds; ++k) {
        hi[static_cast<size_t>(k)] = lt_idx[k];
      }
    } else {
      for (int32_t k = 0; k < num_folds; ++k) {
        lo[static_cast<size_t>(k)] = le_idx[k];
      }
    }
  }
}

// O(n) expected-time 3-way weighted quickselect fallback when num_folds > 256 (e.g. LOO Jackknife+).
// Uses raw rescaled weights directly (zero prefix-difference precision loss) and long double sums.
double SelectWeightedOrderStatDirect(const int64_t* fold_offsets,
                                     const double* sorted_scores,
                                     const double* sorted_weights,
                                     int32_t num_folds,
                                     const double* shifts,
                                     const double* scales,
                                     double target,
                                     double total_cal_weight,
                                     std::vector<std::pair<double, double>>* pairs_buf) {
  if (target > total_cal_weight) {
    return std::numeric_limits<double>::infinity();
  }
  const int64_t total_n = fold_offsets[num_folds];
  auto& pairs = *pairs_buf;
  pairs.clear();
  pairs.reserve(static_cast<size_t>(total_n));
  for (int32_t k = 0; k < num_folds; ++k) {
    const int64_t base = fold_offsets[k];
    const int64_t len = fold_offsets[k + 1] - base;
    const double a_k = shifts[k];
    const double b_k = scales[k];
    for (int64_t j = 0; j < len; ++j) {
      const double v = EvalAffine(a_k, b_k, sorted_scores[base + j]);
      if (!std::isfinite(v)) {
        Log::Fatal("PredictConformalCVPlus: non-finite affine candidate in direct selection");
      }
      pairs.emplace_back(v, sorted_weights[base + j]);
    }
  }
  if (pairs.empty()) {
    return std::numeric_limits<double>::infinity();
  }

  size_t lo = 0;
  size_t hi = pairs.size();
  long double cum_before = 0.0L;
  const long double target_ld = static_cast<long double>(target);
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    // Median-of-three pivot value
    double v0 = pairs[lo].first;
    double v1 = pairs[mid].first;
    double v2 = pairs[hi - 1].first;
    if (v1 < v0) std::swap(v0, v1);
    if (v2 < v1) std::swap(v1, v2);
    if (v1 < v0) std::swap(v0, v1);
    const double pivot = v1;

    // Dutch National Flag 3-way partition: [lo, lt) < pivot, [lt, gt) == pivot, [gt, hi) > pivot
    size_t lt = lo;
    size_t cur = lo;
    size_t gt = hi;
    long double w_lt_part = 0.0L;
    long double w_eq_part = 0.0L;
    while (cur < gt) {
      if (pairs[cur].first < pivot) {
        w_lt_part += static_cast<long double>(pairs[cur].second);
        std::swap(pairs[lt], pairs[cur]);
        ++lt;
        ++cur;
      } else if (pairs[cur].first > pivot) {
        --gt;
        std::swap(pairs[cur], pairs[gt]);
      } else {
        w_eq_part += static_cast<long double>(pairs[cur].second);
        ++cur;
      }
    }

    const long double total_lt = cum_before + w_lt_part;
    const long double total_le = total_lt + w_eq_part;
    if (total_lt < target_ld && target_ld <= total_le) {
      return pivot;
    }
    if (target_ld <= total_lt) {
      hi = lt;
    } else {
      cum_before = total_le;
      lo = gt;
    }
  }

  // target <= total_cal_weight was verified; return maximum value if rounding lands at end.
  double max_v = pairs[0].first;
  for (const auto& vw : pairs) {
    if (vw.first > max_v) max_v = vw.first;
  }
  return max_v;
}

}  // namespace

void ComputeConformalExpDecayWeights(int64_t n, double decay, double* out_weights) {
  if (n <= 0) {
    Log::Fatal("ComputeConformalExpDecayWeights: n must be >= 1, got %" PRId64, n);
  }
  if (!std::isfinite(decay) || decay <= 0.0 || decay > 1.0) {
    Log::Fatal("ComputeConformalExpDecayWeights: decay must be finite and in (0, 1], got %g", decay);
  }
  CHECK_NOTNULL(out_weights);
  if (decay == 1.0) {
    std::fill(out_weights, out_weights + n, 1.0);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    out_weights[i] = std::pow(decay, static_cast<double>(n - 1 - i));
  }
}

void ComputeConformalQuantiles(const double* scores,
                               int64_t n,
                               const double* weights,
                               double test_weight,
                               const double* alphas,
                               int32_t num_alphas,
                               double* out_quantiles) {
  if (n <= 0) {
    Log::Fatal("ComputeConformalQuantiles: n must be >= 1, got %" PRId64, n);
  }
  if (num_alphas <= 0) {
    Log::Fatal("ComputeConformalQuantiles: num_alphas must be >= 1, got %d", num_alphas);
  }
  CHECK_NOTNULL(scores);
  CHECK_NOTNULL(alphas);
  CHECK_NOTNULL(out_quantiles);
  ValidateTestWeight(test_weight, "ComputeConformalQuantiles");
  for (int32_t a = 0; a < num_alphas; ++a) {
    ValidateAlpha(alphas[a], "ComputeConformalQuantiles");
  }
  for (int64_t i = 0; i < n; ++i) {
    if (!std::isfinite(scores[i])) {
      Log::Fatal("ComputeConformalQuantiles: non-finite score at index %" PRId64, i);
    }
  }

  if (weights == nullptr) {
    const double cal_n = static_cast<double>(n);
    if (num_alphas == 1) {
      bool is_inf = false;
      const int64_t rank = SafeUnweightedRank(cal_n, test_weight, alphas[0], &is_inf);
      if (is_inf) {
        out_quantiles[0] = std::numeric_limits<double>::infinity();
        return;
      }
      const int64_t idx = rank - 1;
      std::vector<double> buf(scores, scores + n);
      std::nth_element(buf.begin(), buf.begin() + idx, buf.end());
      out_quantiles[0] = buf[static_cast<size_t>(idx)];
      return;
    }
    std::vector<double> sorted(scores, scores + n);
    std::sort(sorted.begin(), sorted.end());
    for (int32_t a = 0; a < num_alphas; ++a) {
      bool is_inf = false;
      const int64_t rank = SafeUnweightedRank(cal_n, test_weight, alphas[a], &is_inf);
      if (is_inf) {
        out_quantiles[a] = std::numeric_limits<double>::infinity();
      } else {
        out_quantiles[a] = sorted[static_cast<size_t>(rank - 1)];
      }
    }
    return;
  }

  const double max_w = ValidateAndFindMaxWeight(weights, n, "ComputeConformalQuantiles");
  const double inv_scale = 1.0 / max_w;
  std::vector<std::pair<double, double>> pairs;
  pairs.reserve(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const double w = weights[i];
    if (w > 0.0) {
      const double ws = (w == max_w) ? 1.0 : (w * inv_scale);
      if (ws > 0.0) {
        pairs.emplace_back(scores[i], ws);
      }
    }
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const std::pair<double, double>& x, const std::pair<double, double>& y) {
              return x.first < y.first;
            });

  const size_t m = pairs.size();
  std::vector<double> sorted_s(m);
  std::vector<double> prefix_w(m + 1, 0.0);
  long double acc = 0.0L;
  for (size_t i = 0; i < m; ++i) {
    sorted_s[i] = pairs[i].first;
    acc += static_cast<long double>(pairs[i].second);
    prefix_w[i + 1] = static_cast<double>(acc);
  }
  const double exact_sum_w = static_cast<double>(acc);
  for (int32_t a = 0; a < num_alphas; ++a) {
    out_quantiles[a] = WeightedQuantileFromSorted(sorted_s, prefix_w, exact_sum_w, max_w, test_weight, alphas[a]);
  }
}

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
                                  double* out_quantiles) {
  ValidateRegMode(mode, "CalibrateConformalRegression");
  ValidateEps(eps, "CalibrateConformalRegression");
  ValidateTestWeight(test_weight, "CalibrateConformalRegression");
  if (n <= 0) {
    Log::Fatal("CalibrateConformalRegression: n must be >= 1, got %" PRId64, n);
  }
  if (num_alphas < 0) {
    Log::Fatal("CalibrateConformalRegression: num_alphas must be >= 0, got %d", num_alphas);
  }
  CHECK_NOTNULL(y_cal);
  CHECK_NOTNULL(pred_a);
  if (mode != kConformalRegSplit) {
    CHECK_NOTNULL(pred_b);
  }
  if (weights != nullptr) {
    (void)ValidateAndFindMaxWeight(weights, n, "CalibrateConformalRegression");
  }

  std::vector<double> local_scores;
  double* score_dst = out_scores;
  if (score_dst == nullptr) {
    local_scores.resize(static_cast<size_t>(n));
    score_dst = local_scores.data();
  }

  for (int64_t i = 0; i < n; ++i) {
    const double y = y_cal[i];
    const double a = pred_a[i];
    const double b = (pred_b != nullptr) ? pred_b[i] : 0.0;
    if (!std::isfinite(y) || !std::isfinite(a) || (mode != kConformalRegSplit && !std::isfinite(b))) {
      Log::Fatal("CalibrateConformalRegression: non-finite calibration input at row %" PRId64, i);
    }
    if (mode == kConformalRegNormalized && b < 0.0) {
      Log::Fatal("CalibrateConformalRegression: negative sigma %g at row %" PRId64, b, i);
    }
    score_dst[i] = ComputeRegScore(mode, y, a, b, eps, "CalibrateConformalRegression", i);
  }

  if (num_alphas > 0) {
    CHECK_NOTNULL(out_quantiles);
    ComputeConformalQuantiles(score_dst, n, weights, test_weight, alphas, num_alphas, out_quantiles);
  }
}

void PredictConformalRegression(int32_t mode,
                                const double* pred_a,
                                const double* pred_b,
                                int64_t n_test,
                                double q_hat,
                                double eps,
                                int32_t num_threads,
                                double* out_lower,
                                double* out_upper) {
  ValidateRegMode(mode, "PredictConformalRegression");
  ValidateEps(eps, "PredictConformalRegression");
  if (n_test < 0) {
    Log::Fatal("PredictConformalRegression: n_test must be >= 0, got %" PRId64, n_test);
  }
  if (std::isnan(q_hat) || (std::isinf(q_hat) && q_hat < 0.0)) {
    Log::Fatal("PredictConformalRegression: q_hat must not be NaN or -inf, got %g", q_hat);
  }
  if ((mode == kConformalRegSplit || mode == kConformalRegNormalized) && q_hat < 0.0) {
    Log::Fatal("PredictConformalRegression: q_hat must be >= 0 for split/normalized modes, got %g", q_hat);
  }
  if (n_test == 0) {
    return;
  }
  CHECK_NOTNULL(pred_a);
  if (mode != kConformalRegSplit) {
    CHECK_NOTNULL(pred_b);
  }
  CHECK_NOTNULL(out_lower);
  CHECK_NOTNULL(out_upper);

  for (int64_t i = 0; i < n_test; ++i) {
    if (!std::isfinite(pred_a[i])) {
      Log::Fatal("PredictConformalRegression: non-finite pred_a at row %" PRId64, i);
    }
    if (mode != kConformalRegSplit) {
      if (!std::isfinite(pred_b[i])) {
        Log::Fatal("PredictConformalRegression: non-finite pred_b at row %" PRId64, i);
      }
      if (mode == kConformalRegNormalized && pred_b[i] < 0.0) {
        Log::Fatal("PredictConformalRegression: negative sigma %g at row %" PRId64, pred_b[i], i);
      }
      if (mode == kConformalRegCQRNormalized && !std::isfinite(pred_b[i] - pred_a[i])) {
        Log::Fatal("PredictConformalRegression: CQR-r quantile width overflow at row %" PRId64, i);
      }
    }
  }

  const bool is_inf = std::isinf(q_hat) && q_hat > 0.0;
  [[maybe_unused]] const int omp_threads = ResolveOmpThreads(num_threads);
  OMP_INIT_EX();
#pragma omp parallel for num_threads(omp_threads) schedule(static)
  for (int64_t i = 0; i < n_test; ++i) {
    OMP_LOOP_EX_BEGIN();
    if (is_inf) {
      out_lower[i] = -std::numeric_limits<double>::infinity();
      out_upper[i] = std::numeric_limits<double>::infinity();
      continue;
    }
    const double a = pred_a[i];
    double lo = 0.0;
    double hi = 0.0;
    if (mode == kConformalRegSplit) {
      lo = a - q_hat;
      hi = a + q_hat;
    } else if (mode == kConformalRegNormalized) {
      const double half = q_hat * std::max(pred_b[i], eps);
      lo = a - half;
      hi = a + half;
    } else if (mode == kConformalRegCQR) {
      lo = a - q_hat;
      hi = pred_b[i] + q_hat;
      if (lo > hi) {
        // Conservatively collapse empty shrunk CQR interval to zero-width midpoint [mid, mid]
        const double mid = 0.5 * lo + 0.5 * hi;
        lo = mid;
        hi = mid;
      }
    } else {
      const double b = pred_b[i];
      const double margin = q_hat * std::max(b - a, eps);
      lo = a - margin;
      hi = b + margin;
      if (lo > hi) {
        const double mid = 0.5 * lo + 0.5 * hi;
        lo = mid;
        hi = mid;
      }
    }
    out_lower[i] = lo;
    out_upper[i] = hi;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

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
                            double* out_weight_scale) {
  ValidateRegMode(mode, "PrepareConformalCVPlus");
  ValidateEps(eps, "PrepareConformalCVPlus");
  if (n <= 0) {
    Log::Fatal("PrepareConformalCVPlus: n must be >= 1, got %" PRId64, n);
  }
  if (num_folds <= 0) {
    Log::Fatal("PrepareConformalCVPlus: num_folds must be >= 1, got %d", num_folds);
  }
  CHECK_NOTNULL(y_cal);
  CHECK_NOTNULL(oof_a);
  if (mode != kConformalRegSplit) {
    CHECK_NOTNULL(oof_b);
  }
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(out_fold_offsets);
  CHECK_NOTNULL(out_sorted_scores);
  CHECK_NOTNULL(out_sorted_weights);
  CHECK_NOTNULL(out_prefix_weights);
  CHECK_NOTNULL(out_total_cal_weight);
  CHECK_NOTNULL(out_weight_scale);

  const double weight_scale =
      (weights != nullptr) ? ValidateAndFindMaxWeight(weights, n, "PrepareConformalCVPlus") : 1.0;
  const double inv_scale = 1.0 / weight_scale;

  std::vector<std::vector<std::pair<double, double>>> per_fold(static_cast<size_t>(num_folds));
  for (int64_t i = 0; i < n; ++i) {
    const int32_t f = fold_ids[i];
    if (f < 0 || f >= num_folds) {
      Log::Fatal("PrepareConformalCVPlus: fold_ids[%" PRId64 "]=%d out of range [0, %d)", i, f, num_folds);
    }
    const double y = y_cal[i];
    const double a = oof_a[i];
    const double b = (oof_b != nullptr) ? oof_b[i] : 0.0;
    if (!std::isfinite(y) || !std::isfinite(a) || (mode != kConformalRegSplit && !std::isfinite(b))) {
      Log::Fatal("PrepareConformalCVPlus: non-finite OOF calibration input at row %" PRId64, i);
    }
    if (mode == kConformalRegNormalized && b < 0.0) {
      Log::Fatal("PrepareConformalCVPlus: negative oof_sigma %g at row %" PRId64, b, i);
    }
    double ws = 1.0;
    if (weights != nullptr) {
      const double w = weights[i];
      if (w == 0.0) {
        continue;
      }
      ws = (w == weight_scale) ? 1.0 : (w * inv_scale);
      if (ws <= 0.0) {
        continue;
      }
    }
    const double score = ComputeRegScore(mode, y, a, b, eps, "PrepareConformalCVPlus", i);
    per_fold[static_cast<size_t>(f)].emplace_back(score, ws);
  }

  int64_t offset = 0;
  long double exact_total = 0.0L;
  for (int32_t k = 0; k < num_folds; ++k) {
    out_fold_offsets[k] = offset;
    auto& vec = per_fold[static_cast<size_t>(k)];
    std::sort(vec.begin(), vec.end(),
              [](const std::pair<double, double>& x, const std::pair<double, double>& y) {
                return x.first < y.first;
              });
    const int64_t pw_base = offset + static_cast<int64_t>(k);
    out_prefix_weights[pw_base] = 0.0;
    long double acc = 0.0L;
    for (size_t j = 0; j < vec.size(); ++j) {
      out_sorted_scores[offset + static_cast<int64_t>(j)] = vec[j].first;
      out_sorted_weights[offset + static_cast<int64_t>(j)] = vec[j].second;
      acc += static_cast<long double>(vec[j].second);
      out_prefix_weights[pw_base + static_cast<int64_t>(j) + 1] = static_cast<double>(acc);
    }
    offset += static_cast<int64_t>(vec.size());
    exact_total += acc;
  }
  out_fold_offsets[num_folds] = offset;
  *out_total_cal_weight = static_cast<double>(exact_total);
  *out_weight_scale = weight_scale;
}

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
                            double* out_upper) {
  ValidateRegMode(mode, "PredictConformalCVPlus");
  ValidateAlpha(alpha, "PredictConformalCVPlus");
  ValidateTestWeight(test_weight, "PredictConformalCVPlus");
  ValidateEps(eps, "PredictConformalCVPlus");
  if (num_folds <= 0) {
    Log::Fatal("PredictConformalCVPlus: num_folds must be >= 1, got %d", num_folds);
  }
  if (num_scores <= 0) {
    Log::Fatal("PredictConformalCVPlus: num_scores must be >= 1, got %" PRId64, num_scores);
  }
  if (!std::isfinite(total_cal_weight) || total_cal_weight <= 0.0) {
    Log::Fatal("PredictConformalCVPlus: total_cal_weight must be finite and > 0, got %g", total_cal_weight);
  }
  if (!std::isfinite(weight_scale) || weight_scale <= 0.0) {
    Log::Fatal("PredictConformalCVPlus: weight_scale must be finite and > 0, got %g", weight_scale);
  }
  if (n_test < 0) {
    Log::Fatal("PredictConformalCVPlus: n_test must be >= 0, got %" PRId64, n_test);
  }
  CHECK_NOTNULL(fold_offsets);
  CHECK_NOTNULL(sorted_scores);
  CHECK_NOTNULL(sorted_weights);
  CHECK_NOTNULL(prefix_weights);
  if (fold_offsets[0] != 0 || fold_offsets[num_folds] != num_scores) {
    Log::Fatal("PredictConformalCVPlus: fold_offsets endpoints [%" PRId64 ", %" PRId64 "] do not match num_scores=%" PRId64,
               fold_offsets[0], fold_offsets[num_folds], num_scores);
  }
  double max_abs_score = 0.0;
  for (int32_t k = 0; k < num_folds; ++k) {
    const int64_t start = fold_offsets[k];
    const int64_t end = fold_offsets[k + 1];
    if (end < start) {
      Log::Fatal("PredictConformalCVPlus: fold_offsets must be non-decreasing");
    }
    const int64_t pw_base = start + static_cast<int64_t>(k);
    if (!std::isfinite(prefix_weights[pw_base]) || prefix_weights[pw_base] != 0.0) {
      Log::Fatal("PredictConformalCVPlus: prefix_weights sentinel at fold %d must be 0.0", k);
    }
    for (int64_t j = start; j < end; ++j) {
      const double sc = sorted_scores[j];
      const double sw = sorted_weights[j];
      if (!std::isfinite(sc)) {
        Log::Fatal("PredictConformalCVPlus: non-finite sorted_scores at index %" PRId64, j);
      }
      if (j > start && sc < sorted_scores[j - 1]) {
        Log::Fatal("PredictConformalCVPlus: sorted_scores not sorted in fold %d", k);
      }
      if (!std::isfinite(sw) || sw <= 0.0) {
        Log::Fatal("PredictConformalCVPlus: sorted_weights must be finite and > 0 at index %" PRId64, j);
      }
      const double pw_next = prefix_weights[pw_base + (j - start) + 1];
      const double pw_prev = prefix_weights[pw_base + (j - start)];
      if (!std::isfinite(pw_next) || pw_next < pw_prev) {
        Log::Fatal("PredictConformalCVPlus: prefix_weights not finite/non-decreasing in fold %d", k);
      }
      const double abs_sc = std::fabs(sc);
      if (abs_sc > max_abs_score) {
        max_abs_score = abs_sc;
      }
    }
  }

  if (n_test == 0) {
    return;
  }
  if (static_cast<uint64_t>(n_test) >
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / static_cast<uint64_t>(num_folds)) {
    Log::Fatal("PredictConformalCVPlus: n_test * num_folds overflows int64");
  }
  CHECK_NOTNULL(fold_pred_a);
  if (mode != kConformalRegSplit) {
    CHECK_NOTNULL(fold_pred_b);
  }
  CHECK_NOTNULL(out_lower);
  CHECK_NOTNULL(out_upper);

  const int64_t total_entries = n_test * static_cast<int64_t>(num_folds);
  for (int64_t idx = 0; idx < total_entries; ++idx) {
    const double a = fold_pred_a[idx];
    if (!std::isfinite(a)) {
      Log::Fatal("PredictConformalCVPlus: non-finite fold_pred_a at index %" PRId64, idx);
    }
    double scale = 1.0;
    double hi_shift = a;
    double lo_neg_shift = -a;
    if (mode != kConformalRegSplit) {
      const double b = fold_pred_b[idx];
      if (!std::isfinite(b)) {
        Log::Fatal("PredictConformalCVPlus: non-finite fold_pred_b at index %" PRId64, idx);
      }
      if (mode == kConformalRegNormalized) {
        if (b < 0.0) {
          Log::Fatal("PredictConformalCVPlus: negative fold_sigma %g at index %" PRId64, b, idx);
        }
        scale = std::max(b, eps);
      } else if (mode == kConformalRegCQR) {
        hi_shift = b;
      } else {
        const double diff = b - a;
        if (!std::isfinite(diff)) {
          Log::Fatal("PredictConformalCVPlus: CQR-r quantile width (upper - lower) overflowed at index %" PRId64, idx);
        }
        hi_shift = b;
        scale = std::max(diff, eps);
      }
    }
    const double max_term = scale * max_abs_score;
    if (!std::isfinite(max_term) || !std::isfinite(hi_shift + max_term) || !std::isfinite(hi_shift - max_term) ||
        !std::isfinite(lo_neg_shift + max_term) || !std::isfinite(lo_neg_shift - max_term)) {
      Log::Fatal("PredictConformalCVPlus: affine interval candidate overflows double precision at index %" PRId64, idx);
    }
  }

  double target = 0.0;
  const bool force_inf = ComputeScaledTargetMass(total_cal_weight, weight_scale, test_weight, alpha, &target);
  const bool use_ksorted = (num_folds <= kCVPlusDirectThresholdFolds);
  [[maybe_unused]] const int omp_threads = ResolveOmpThreads(num_threads);

  OMP_INIT_EX();
#pragma omp parallel num_threads(omp_threads)
  {
    std::vector<double> hi_shifts;
    std::vector<double> lo_neg_shifts;
    std::vector<double> scales;
    std::vector<int64_t> lo_buf;
    std::vector<int64_t> hi_buf;
    std::vector<std::pair<double, int64_t>> cand_buf;
    std::vector<std::pair<double, double>> direct_buf;
    bool scratch_ok = false;

    OMP_LOOP_EX_BEGIN();
    hi_shifts.resize(static_cast<size_t>(num_folds));
    lo_neg_shifts.resize(static_cast<size_t>(num_folds));
    scales.assign(static_cast<size_t>(num_folds), 1.0);
    if (!use_ksorted) {
      direct_buf.reserve(static_cast<size_t>(num_scores));
    }
    scratch_ok = true;
    OMP_LOOP_EX_END();

#pragma omp for schedule(static)
    for (int64_t i = 0; i < n_test; ++i) {
      if (!scratch_ok) {
        continue;
      }
      OMP_LOOP_EX_BEGIN();
      if (force_inf) {
        out_lower[i] = -std::numeric_limits<double>::infinity();
        out_upper[i] = std::numeric_limits<double>::infinity();
        continue;
      }
      const double* row_a = fold_pred_a + i * static_cast<int64_t>(num_folds);
      const double* row_b = (fold_pred_b != nullptr) ? (fold_pred_b + i * static_cast<int64_t>(num_folds)) : nullptr;
      for (int32_t k = 0; k < num_folds; ++k) {
        const double a = row_a[k];
        if (mode == kConformalRegSplit) {
          hi_shifts[static_cast<size_t>(k)] = a;
          lo_neg_shifts[static_cast<size_t>(k)] = -a;
          scales[static_cast<size_t>(k)] = 1.0;
        } else if (mode == kConformalRegNormalized) {
          hi_shifts[static_cast<size_t>(k)] = a;
          lo_neg_shifts[static_cast<size_t>(k)] = -a;
          scales[static_cast<size_t>(k)] = std::max(row_b[k], eps);
        } else if (mode == kConformalRegCQR) {
          hi_shifts[static_cast<size_t>(k)] = row_b[k];
          lo_neg_shifts[static_cast<size_t>(k)] = -a;
          scales[static_cast<size_t>(k)] = 1.0;
        } else {
          const double b = row_b[k];
          hi_shifts[static_cast<size_t>(k)] = b;
          lo_neg_shifts[static_cast<size_t>(k)] = -a;
          scales[static_cast<size_t>(k)] = std::max(b - a, eps);
        }
      }

      double upper = 0.0;
      double neg_lower = 0.0;
      if (use_ksorted) {
        upper = SelectWeightedOrderStatKSorted(
            fold_offsets, sorted_scores, prefix_weights, num_folds, hi_shifts.data(), scales.data(),
            target, total_cal_weight, &lo_buf, &hi_buf, &cand_buf);
        neg_lower = SelectWeightedOrderStatKSorted(
            fold_offsets, sorted_scores, prefix_weights, num_folds, lo_neg_shifts.data(), scales.data(),
            target, total_cal_weight, &lo_buf, &hi_buf, &cand_buf);
      } else {
        upper = SelectWeightedOrderStatDirect(
            fold_offsets, sorted_scores, sorted_weights, num_folds, hi_shifts.data(), scales.data(),
            target, total_cal_weight, &direct_buf);
        neg_lower = SelectWeightedOrderStatDirect(
            fold_offsets, sorted_scores, sorted_weights, num_folds, lo_neg_shifts.data(), scales.data(),
            target, total_cal_weight, &direct_buf);
      }
      double lo = -neg_lower;
      double hi = upper;
      if (lo > hi && (mode == kConformalRegCQR || mode == kConformalRegCQRNormalized)) {
        const double mid = 0.5 * lo + 0.5 * hi;
        lo = mid;
        hi = mid;
      }
      out_lower[i] = lo;
      out_upper[i] = hi;
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}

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
                                      double* out_quantiles) {
  ValidateClsMode(mode, "CalibrateConformalClassification");
  ValidateTestWeight(test_weight, "CalibrateConformalClassification");
  if (n <= 0) {
    Log::Fatal("CalibrateConformalClassification: n must be >= 1, got %" PRId64, n);
  }
  if (num_classes < 2) {
    Log::Fatal("CalibrateConformalClassification: num_classes must be >= 2, got %d", num_classes);
  }
  if (num_alphas < 0) {
    Log::Fatal("CalibrateConformalClassification: num_alphas must be >= 0, got %d", num_alphas);
  }
  if (mode == kConformalClsRAPS) {
    if (!std::isfinite(lambda_reg) || lambda_reg < 0.0) {
      Log::Fatal("CalibrateConformalClassification: lambda_reg must be finite and >= 0, got %g", lambda_reg);
    }
    if (k_reg < 0) {
      Log::Fatal("CalibrateConformalClassification: k_reg must be >= 0, got %d", k_reg);
    }
  }
  CHECK_NOTNULL(probs_cal);
  CHECK_NOTNULL(y_cal);
  if (weights != nullptr) {
    (void)ValidateAndFindMaxWeight(weights, n, "CalibrateConformalClassification");
  }

  for (int64_t i = 0; i < n; ++i) {
    if (y_cal[i] < 0 || y_cal[i] >= num_classes) {
      Log::Fatal("CalibrateConformalClassification: y_cal[%" PRId64 "]=%d out of range [0, %d)",
                 i, y_cal[i], num_classes);
    }
  }
  ValidateProbMatrix(probs_cal, n, num_classes, "CalibrateConformalClassification");

  std::vector<double> local_scores;
  double* score_dst = out_scores;
  if (score_dst == nullptr) {
    local_scores.resize(static_cast<size_t>(n));
    score_dst = local_scores.data();
  }

  [[maybe_unused]] const int omp_threads = ResolveOmpThreads(num_threads);
  const double eff_lambda = (mode == kConformalClsRAPS) ? lambda_reg : 0.0;

  OMP_INIT_EX();
  if (mode == kConformalClsLAC) {
#pragma omp parallel for num_threads(omp_threads) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      OMP_LOOP_EX_BEGIN();
      const double p_y = probs_cal[i * static_cast<int64_t>(num_classes) + y_cal[i]];
      score_dst[i] = 1.0 - p_y;
      OMP_LOOP_EX_END();
    }
  } else {
#pragma omp parallel num_threads(omp_threads)
    {
      std::vector<int32_t> order;
      bool scratch_ok = false;
      OMP_LOOP_EX_BEGIN();
      order.resize(static_cast<size_t>(num_classes));
      scratch_ok = true;
      OMP_LOOP_EX_END();

#pragma omp for schedule(static)
      for (int64_t i = 0; i < n; ++i) {
        if (!scratch_ok) {
          continue;
        }
        OMP_LOOP_EX_BEGIN();
        const double* row = probs_cal + i * static_cast<int64_t>(num_classes);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [row](int32_t a, int32_t b) {
          if (row[a] != row[b]) return row[a] > row[b];
          return a < b;
        });
        const int32_t y_true = y_cal[i];
        double cum_prob = 0.0;
        for (int32_t rank = 0; rank < num_classes; ++rank) {
          const int32_t c = order[static_cast<size_t>(rank)];
          const int32_t rank1 = rank + 1;
          const double pen_total =
              (eff_lambda > 0.0 && rank1 > k_reg) ? (eff_lambda * static_cast<double>(rank1 - k_reg)) : 0.0;
          if (c == y_true) {
            if (randomized != 0) {
              const double u = SplitMix64Uniform01(seed, static_cast<uint64_t>(i));
              // Angelopoulos et al. (2021) Eq. (6) / Romano et al. (2020):
              // E(x, y, u) = sum_{j < rank(y)} p_(j) + u * p_y + lambda * max(0, rank(y) - k_reg)
              score_dst[i] = cum_prob + u * row[c] + pen_total;
            } else {
              score_dst[i] = cum_prob + row[c] + pen_total;
            }
            break;
          }
          cum_prob += row[c];
        }
        OMP_LOOP_EX_END();
      }
    }
  }
  OMP_THROW_EX();

  if (num_alphas > 0) {
    CHECK_NOTNULL(out_quantiles);
    ComputeConformalQuantiles(score_dst, n, weights, test_weight, alphas, num_alphas, out_quantiles);
  }
}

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
                                    uint8_t* out_sets) {
  ValidateClsMode(mode, "PredictConformalClassification");
  if (n_test < 0) {
    Log::Fatal("PredictConformalClassification: n_test must be >= 0, got %" PRId64, n_test);
  }
  if (num_classes < 2) {
    Log::Fatal("PredictConformalClassification: num_classes must be >= 2, got %d", num_classes);
  }
  if (std::isnan(q_hat) || (std::isinf(q_hat) && q_hat < 0.0)) {
    Log::Fatal("PredictConformalClassification: q_hat must not be NaN or -inf, got %g", q_hat);
  }
  if (mode == kConformalClsRAPS) {
    if (!std::isfinite(lambda_reg) || lambda_reg < 0.0) {
      Log::Fatal("PredictConformalClassification: lambda_reg must be finite and >= 0, got %g", lambda_reg);
    }
    if (k_reg < 0) {
      Log::Fatal("PredictConformalClassification: k_reg must be >= 0, got %d", k_reg);
    }
  }
  if (n_test == 0) {
    return;
  }
  CHECK_NOTNULL(probs_test);
  CHECK_NOTNULL(out_sets);
  ValidateProbMatrix(probs_test, n_test, num_classes, "PredictConformalClassification");

  const bool is_inf = std::isinf(q_hat) && q_hat > 0.0;
  [[maybe_unused]] const int omp_threads = ResolveOmpThreads(num_threads);
  const double eff_lambda = (mode == kConformalClsRAPS) ? lambda_reg : 0.0;

  OMP_INIT_EX();
  if (mode == kConformalClsLAC) {
#pragma omp parallel for num_threads(omp_threads) schedule(static)
    for (int64_t i = 0; i < n_test; ++i) {
      OMP_LOOP_EX_BEGIN();
      const double* row = probs_test + i * static_cast<int64_t>(num_classes);
      uint8_t* dst = out_sets + i * static_cast<int64_t>(num_classes);
      int32_t count = 0;
      int32_t argmax_c = 0;
      double max_p = -1.0;
      for (int32_t c = 0; c < num_classes; ++c) {
        if (row[c] > max_p) {
          max_p = row[c];
          argmax_c = c;
        }
        const uint8_t inc = (is_inf || (1.0 - row[c] <= q_hat)) ? 1u : 0u;
        dst[c] = inc;
        count += static_cast<int32_t>(inc);
      }
      if (allow_empty_sets == 0 && count == 0) {
        dst[argmax_c] = 1u;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

#pragma omp parallel num_threads(omp_threads)
  {
    std::vector<int32_t> order;
    bool scratch_ok = false;
    OMP_LOOP_EX_BEGIN();
    order.resize(static_cast<size_t>(num_classes));
    scratch_ok = true;
    OMP_LOOP_EX_END();

#pragma omp for schedule(static)
    for (int64_t i = 0; i < n_test; ++i) {
      if (!scratch_ok) {
        continue;
      }
      OMP_LOOP_EX_BEGIN();
      const double* row = probs_test + i * static_cast<int64_t>(num_classes);
      uint8_t* dst = out_sets + i * static_cast<int64_t>(num_classes);
      for (int32_t c = 0; c < num_classes; ++c) {
        dst[c] = is_inf ? 1u : 0u;
      }
      if (is_inf) {
        continue;
      }
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [row](int32_t a, int32_t b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
      });
      const double u =
          (randomized != 0) ? SplitMix64Uniform01(seed, row_offset + static_cast<uint64_t>(i)) : 1.0;
      double cum_prob = 0.0;
      int32_t included = 0;
      for (int32_t rank = 0; rank < num_classes; ++rank) {
        const int32_t c = order[static_cast<size_t>(rank)];
        const int32_t rank1 = rank + 1;
        const double pen_total =
            (eff_lambda > 0.0 && rank1 > k_reg) ? (eff_lambda * static_cast<double>(rank1 - k_reg)) : 0.0;
        // Exact inversion of calibrated score E(x, c, u) = cum_prob + u * p_c + pen_total
        // (with u = 1.0 when deterministic). Preserves zero-probability ties at exact threshold.
        const double score_c = cum_prob + u * row[c] + pen_total;
        if (score_c <= q_hat) {
          dst[c] = 1u;
          ++included;
        }
        cum_prob += row[c];
        // For any later rank r' > rank, score >= cum_prob + pen_total(r') >= cum_prob + pen_total.
        if (cum_prob + pen_total > q_hat) {
          break;
        }
      }
      if (allow_empty_sets == 0 && included == 0) {
        dst[order[0]] = 1u;
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}

void ComputeConformalRegressionMetrics(const double* y_true,
                                       const double* lower,
                                       const double* upper,
                                       int64_t n,
                                       double alpha,
                                       double* out_coverage,
                                       double* out_mean_width,
                                       double* out_median_width,
                                       double* out_winkler) {
  if (n <= 0) {
    Log::Fatal("ComputeConformalRegressionMetrics: n must be >= 1, got %" PRId64, n);
  }
  ValidateAlpha(alpha, "ComputeConformalRegressionMetrics");
  CHECK_NOTNULL(y_true);
  CHECK_NOTNULL(lower);
  CHECK_NOTNULL(upper);

  int64_t covered = 0;
  double sum_width = 0.0;
  double sum_winkler = 0.0;
  std::vector<double> widths;
  if (out_median_width != nullptr) {
    widths.resize(static_cast<size_t>(n));
  }
  const double inv_alpha_2 = 2.0 / alpha;

  for (int64_t i = 0; i < n; ++i) {
    const double y = y_true[i];
    const double lo = lower[i];
    const double hi = upper[i];
    if (!std::isfinite(y)) {
      Log::Fatal("ComputeConformalRegressionMetrics: non-finite y_true at index %" PRId64, i);
    }
    if (std::isnan(lo) || std::isnan(hi)) {
      Log::Fatal("ComputeConformalRegressionMetrics: NaN interval bound at index %" PRId64, i);
    }
    if (lo > hi) {
      Log::Fatal("ComputeConformalRegressionMetrics: inverted interval lower (%g) > upper (%g) at index %" PRId64,
                 lo, hi, i);
    }
    if ((std::isinf(lo) && lo > 0.0) || (std::isinf(hi) && hi < 0.0)) {
      Log::Fatal("ComputeConformalRegressionMetrics: degenerate infinite interval [%g, %g] at index %" PRId64,
                 lo, hi, i);
    }
    if (y >= lo && y <= hi) {
      ++covered;
    }
    const double w = hi - lo;
    sum_width += w;
    if (out_median_width != nullptr) {
      widths[static_cast<size_t>(i)] = w;
    }
    double wink = w;
    if (y < lo) {
      wink += inv_alpha_2 * (lo - y);
    } else if (y > hi) {
      wink += inv_alpha_2 * (y - hi);
    }
    sum_winkler += wink;
  }

  const double inv_n = 1.0 / static_cast<double>(n);
  if (out_coverage != nullptr) {
    *out_coverage = static_cast<double>(covered) * inv_n;
  }
  if (out_mean_width != nullptr) {
    *out_mean_width = sum_width * inv_n;
  }
  if (out_median_width != nullptr) {
    const size_t mid = static_cast<size_t>(n / 2);
    std::nth_element(widths.begin(), widths.begin() + mid, widths.end());
    double med = widths[mid];
    if ((n & 1) == 0) {
      const double lo_mid = *std::max_element(widths.begin(), widths.begin() + mid);
      med = (std::isinf(lo_mid) || std::isinf(med)) ? std::numeric_limits<double>::infinity() : (0.5 * (lo_mid + med));
    }
    *out_median_width = med;
  }
  if (out_winkler != nullptr) {
    *out_winkler = sum_winkler * inv_n;
  }
}

void ComputeConformalClassificationMetrics(const int32_t* y_true,
                                           const uint8_t* pred_sets,
                                           int64_t n,
                                           int32_t num_classes,
                                           double* out_coverage,
                                           double* out_mean_set_size,
                                           double* out_singleton_rate,
                                           double* out_empty_rate) {
  if (n <= 0) {
    Log::Fatal("ComputeConformalClassificationMetrics: n must be >= 1, got %" PRId64, n);
  }
  if (num_classes < 2) {
    Log::Fatal("ComputeConformalClassificationMetrics: num_classes must be >= 2, got %d", num_classes);
  }
  CHECK_NOTNULL(y_true);
  CHECK_NOTNULL(pred_sets);

  int64_t covered = 0;
  int64_t total_size = 0;
  int64_t singletons = 0;
  int64_t empties = 0;

  for (int64_t i = 0; i < n; ++i) {
    const int32_t y = y_true[i];
    if (y < 0 || y >= num_classes) {
      Log::Fatal("ComputeConformalClassificationMetrics: y_true[%" PRId64 "]=%d out of range [0, %d)",
                 i, y, num_classes);
    }
    const uint8_t* row = pred_sets + i * static_cast<int64_t>(num_classes);
    if (row[y] != 0) {
      ++covered;
    }
    int32_t sz = 0;
    for (int32_t c = 0; c < num_classes; ++c) {
      sz += (row[c] != 0) ? 1 : 0;
    }
    total_size += sz;
    if (sz == 1) ++singletons;
    if (sz == 0) ++empties;
  }

  const double inv_n = 1.0 / static_cast<double>(n);
  if (out_coverage != nullptr) {
    *out_coverage = static_cast<double>(covered) * inv_n;
  }
  if (out_mean_set_size != nullptr) {
    *out_mean_set_size = static_cast<double>(total_size) * inv_n;
  }
  if (out_singleton_rate != nullptr) {
    *out_singleton_rate = static_cast<double>(singletons) * inv_n;
  }
  if (out_empty_rate != nullptr) {
    *out_empty_rate = static_cast<double>(empties) * inv_n;
  }
}

}  // namespace Falcata
