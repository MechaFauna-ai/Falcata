/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "feature_pool_transform.hpp"

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

inline int EffectiveFPThreads(int num_threads) {
  const int max_t = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 0) return max_t;
  return std::min(num_threads, max_t);
}

inline double ReadInputVal(const void* data, int data_type, int64_t nrow, int32_t ncol,
                           int is_row_major, int64_t row, int32_t col) {
  const size_t idx = (is_row_major != 0)
                         ? (static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(col))
                         : (static_cast<size_t>(col) * static_cast<size_t>(nrow) + static_cast<size_t>(row));
  if (data_type == C_API_DTYPE_FLOAT32) {
    return static_cast<double>(reinterpret_cast<const float*>(data)[idx]);
  }
  return reinterpret_cast<const double*>(data)[idx];
}

inline void WriteOutputVal(void* out, int out_dtype, size_t idx, double val) {
  if (out_dtype == C_API_DTYPE_FLOAT32) {
    reinterpret_cast<float*>(out)[idx] = static_cast<float>(val);
  } else {
    reinterpret_cast<double*>(out)[idx] = val;
  }
}

inline int64_t CheckedMulI64(int64_t a, int64_t b, const char* context) {
  if (a < 0 || b < 0) {
    Log::Fatal("%s: negative buffer dimension (%" PRId64 " x %" PRId64 ")", context, a, b);
  }
  if (a > 0 && b > std::numeric_limits<int64_t>::max() / a) {
    Log::Fatal("%s: buffer element count overflows int64 (%" PRId64 " x %" PRId64 ")", context, a, b);
  }
  return a * b;
}

inline double CanonicalizeGenVal(double v) {
  return static_cast<double>(static_cast<float>(EmbeddedFeaturePool::ClampAbs(v)));
}

inline uint32_t EncodeBinKeyFromEdges(double v, const std::vector<double>& edges) {
  if (edges.empty()) {
    return EmbeddedCatCTRPool::EncodeCatCode(v);
  }
  if (!std::isfinite(v)) {
    return 0u;
  }
  const auto it = std::lower_bound(edges.begin(), edges.end(), v);
  return static_cast<uint32_t>((it - edges.begin()) + 1);
}

// Compute shrunk 16-bin equal-frequency histogram variance-reduction (scalar) or
// Gini/Brier variance-reduction (multiclass) score in [0, 1]. Captures non-linear,
// threshold, U-shaped, and heavy-tailed split gains missed by linear Pearson |r|.
double ScoreHistogramSignal(const std::vector<double>& x,
                            const std::vector<double>& y_sub,
                            const std::vector<int32_t>& cls_sub,
                            int32_t num_classes) {
  const size_t n = x.size();
  if (n < 64) return 0.0;
  constexpr size_t kMaxHistRows = 8192;
  const size_t stride = (n > kMaxHistRows) ? (n / kMaxHistRows) : 1;
  constexpr double kBinPrior = 10.0;

  if (num_classes <= 1) {
    std::vector<std::pair<double, double>> pts;
    pts.reserve(std::min(n, kMaxHistRows + 16));
    double sy = 0.0;
    for (size_t i = 0; i < n; i += stride) {
      const double xv = x[i];
      const double yv = y_sub[i];
      if (std::isfinite(xv) && std::isfinite(yv)) {
        pts.emplace_back(xv, yv);
        sy += yv;
      }
    }
    const size_t cnt = pts.size();
    if (cnt < 64) return 0.0;
    const double dn = static_cast<double>(cnt);
    const double mu = sy / dn;
    double ss_tot = 0.0;
    for (size_t i = 0; i < cnt; ++i) {
      const double d = pts[i].second - mu;
      ss_tot += d * d;
    }
    if (!(ss_tot > 1e-12)) return 0.0;
    std::sort(pts.begin(), pts.end(),
              [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
                return a.first < b.first;
              });
    if (pts.front().first == pts.back().first) return 0.0;
    const size_t n_bins = std::min<size_t>(16, std::max<size_t>(2, cnt / 32));
    double ss_bet = 0.0;
    size_t start = 0;
    for (size_t b = 0; b < n_bins && start < cnt; ++b) {
      size_t target_end = ((b + 1) * cnt) / n_bins;
      if (target_end <= start) target_end = start + 1;
      if (target_end > cnt) target_end = cnt;
      // Keep tied x-values strictly in the same bin so arbitrary tie ordering never leaks signal.
      const double edge_x = pts[target_end - 1].first;
      while (target_end < cnt && pts[target_end].first == edge_x) {
        ++target_end;
      }
      const size_t nb = target_end - start;
      double sb = 0.0;
      for (size_t i = start; i < target_end; ++i) sb += pts[i].second;
      const double dnb = static_cast<double>(nb);
      const double mu_b = (sb + kBinPrior * mu) / (dnb + kBinPrior);
      const double d = mu_b - mu;
      ss_bet += dnb * d * d;
      start = target_end;
    }
    const double r2 = std::max(0.0, std::min(1.0, ss_bet / ss_tot));
    return std::sqrt(r2);
  }

  // Multiclass: shrunk between-bin Brier/Gini variance reduction across num_classes.
  std::vector<std::pair<double, int32_t>> pts;
  pts.reserve(std::min(n, kMaxHistRows + 16));
  std::vector<int64_t> tot_c(static_cast<size_t>(num_classes), 0);
  for (size_t i = 0; i < n; i += stride) {
    const double xv = x[i];
    if (!std::isfinite(xv)) continue;
    const int32_t c = cls_sub[i];
    if (c < 0 || c >= num_classes) continue;
    pts.emplace_back(xv, c);
    ++tot_c[static_cast<size_t>(c)];
  }
  const size_t cnt = pts.size();
  if (cnt < 64) return 0.0;
  const double dn = static_cast<double>(cnt);
  std::vector<double> p_global(static_cast<size_t>(num_classes), 0.0);
  double gini_tot = 0.0;
  for (int32_t c = 0; c < num_classes; ++c) {
    const double pc = static_cast<double>(tot_c[static_cast<size_t>(c)]) / dn;
    p_global[static_cast<size_t>(c)] = pc;
    gini_tot += pc * (1.0 - pc);
  }
  if (!(gini_tot > 1e-12)) return 0.0;
  std::sort(pts.begin(), pts.end(),
            [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
              return a.first < b.first;
            });
  if (pts.front().first == pts.back().first) return 0.0;
  const size_t n_bins = std::min<size_t>(16, std::max<size_t>(2, cnt / 32));
  std::vector<int64_t> bin_c(static_cast<size_t>(num_classes), 0);
  double num = 0.0;
  size_t start = 0;
  for (size_t b = 0; b < n_bins && start < cnt; ++b) {
    size_t target_end = ((b + 1) * cnt) / n_bins;
    if (target_end <= start) target_end = start + 1;
    if (target_end > cnt) target_end = cnt;
    const double edge_x = pts[target_end - 1].first;
    while (target_end < cnt && pts[target_end].first == edge_x) {
      ++target_end;
    }
    const size_t nb = target_end - start;
    std::fill(bin_c.begin(), bin_c.end(), 0);
    for (size_t i = start; i < target_end; ++i) {
      ++bin_c[static_cast<size_t>(pts[i].second)];
    }
    const double dnb = static_cast<double>(nb);
    const double denom = dnb + kBinPrior;
    double sq_diff = 0.0;
    for (int32_t c = 0; c < num_classes; ++c) {
      const double pg = p_global[static_cast<size_t>(c)];
      const double pbc = (static_cast<double>(bin_c[static_cast<size_t>(c)]) + kBinPrior * pg) / denom;
      const double d = pbc - pg;
      sq_diff += d * d;
    }
    num += dnb * sq_diff;
    start = target_end;
  }
  const double eta2 = std::max(0.0, std::min(1.0, num / (dn * gini_tot)));
  return std::sqrt(eta2);
}

// Compute max(linear Pearson/ANOVA score, non-linear shrunk 16-bin histogram split-gain score)
// on a subsample vector x[0..n_sub) against y_sub / cls_sub. Returns value in [0, 1].
double ScoreNumericSignal(const std::vector<double>& x,
                          const std::vector<double>& y_sub,
                          const std::vector<int32_t>& cls_sub,
                          int32_t num_classes) {
  const size_t n = x.size();
  if (n < 10) return 0.0;
  double lin_score = 0.0;
  if (num_classes <= 1) {
    double sx = 0.0, sy = 0.0;
    int64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
      const double xv = x[i];
      const double yv = y_sub[i];
      if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
      sx += xv;
      sy += yv;
      ++cnt;
    }
    if (cnt >= 10) {
      const double dn = static_cast<double>(cnt);
      const double mx = sx / dn;
      const double my = sy / dn;
      double vx = 0.0, vy = 0.0, cov = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double xv = x[i];
        const double yv = y_sub[i];
        if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
        const double dx = xv - mx;
        const double dy = yv - my;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
      }
      if (vx > 1e-12 && vy > 1e-12) {
        const double r = std::fabs(cov) / std::sqrt(vx * vy);
        lin_score = std::isfinite(r) ? std::min(1.0, r) : 0.0;
      }
    }
  } else {
    // Multiclass: eta = sqrt(between-class SS / total SS), two-pass centered.
    std::vector<double> c_sum(static_cast<size_t>(num_classes), 0.0);
    std::vector<int64_t> c_cnt(static_cast<size_t>(num_classes), 0);
    double tot_s = 0.0;
    int64_t tot_n = 0;
    for (size_t i = 0; i < n; ++i) {
      const double xv = x[i];
      if (!std::isfinite(xv)) continue;
      const int32_t c = cls_sub[i];
      if (c < 0 || c >= num_classes) continue;
      tot_s += xv;
      ++tot_n;
      c_sum[static_cast<size_t>(c)] += xv;
      ++c_cnt[static_cast<size_t>(c)];
    }
    if (tot_n >= 10) {
      const double dn = static_cast<double>(tot_n);
      const double mu = tot_s / dn;
      double ss_tot = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double xv = x[i];
        if (!std::isfinite(xv)) continue;
        const int32_t c = cls_sub[i];
        if (c < 0 || c >= num_classes) continue;
        const double d = xv - mu;
        ss_tot += d * d;
      }
      if (ss_tot > 1e-12) {
        double ss_bet = 0.0;
        for (int32_t c = 0; c < num_classes; ++c) {
          if (c_cnt[static_cast<size_t>(c)] > 0) {
            const double cn = static_cast<double>(c_cnt[static_cast<size_t>(c)]);
            const double d = (c_sum[static_cast<size_t>(c)] / cn) - mu;
            ss_bet += cn * d * d;
          }
        }
        const double eta2 = std::max(0.0, std::min(1.0, ss_bet / ss_tot));
        lin_score = std::sqrt(eta2);
      }
    }
  }
  const double hist_score = ScoreHistogramSignal(x, y_sub, cls_sub, num_classes);
  return std::max(lin_score, hist_score);
}

struct GroupKeyRow {
  uint32_t key;
  int64_t row;
};

}  // namespace

void FitFeaturePoolAndTransform(const void* data,
                                int data_type,
                                int64_t nrow,
                                int32_t ncol,
                                int is_row_major,
                                const int32_t* num_cols,
                                int32_t num_num_cols,
                                const int32_t* cat_cols,
                                int32_t num_cat_cols,
                                const double* y,
                                int32_t num_classes,
                                const uint8_t* fold_ids,
                                int32_t max_interactions,
                                int32_t max_groupby_pairs,
                                double groupby_prior,
                                double min_interaction_gain,
                                int num_threads,
                                int out_dtype,
                                int copy_orig,
                                void* out_buf,
                                int64_t out_buf_len,
                                int32_t* out_num_cols,
                                std::unique_ptr<EmbeddedFeaturePool>* out_pool) {
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolFitTransform: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolFitTransform: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0 || ncol <= 0) {
    Log::Fatal("FLC_FeaturePoolFitTransform: nrow (%" PRId64 ") and ncol (%d) must be > 0", nrow, ncol);
  }
  if (max_interactions < 0 || max_groupby_pairs < 0) {
    Log::Fatal("FLC_FeaturePoolFitTransform: max_interactions (%d) and max_groupby_pairs (%d) must be >= 0",
               max_interactions, max_groupby_pairs);
  }
  if (!std::isfinite(groupby_prior) || groupby_prior <= 0.0) {
    Log::Fatal("FLC_FeaturePoolFitTransform: groupby_prior (%g) must be finite and > 0", groupby_prior);
  }
  if (!std::isfinite(min_interaction_gain) || min_interaction_gain < 0.0) {
    Log::Fatal("FLC_FeaturePoolFitTransform: min_interaction_gain (%g) must be finite and >= 0", min_interaction_gain);
  }
  if (num_classes < 1 || num_classes > 1024) {
    Log::Fatal("FLC_FeaturePoolFitTransform: num_classes (%d) must lie in [1, 1024]", num_classes);
  }
  if (num_num_cols < 0 || num_cat_cols < 0) {
    Log::Fatal("FLC_FeaturePoolFitTransform: num_num_cols and num_cat_cols must be >= 0");
  }
  if (num_num_cols > 0) CHECK_NOTNULL(num_cols);
  if (num_cat_cols > 0) CHECK_NOTNULL(cat_cols);

  std::vector<int32_t> clean_nums;
  clean_nums.reserve(static_cast<size_t>(num_num_cols));
  for (int32_t i = 0; i < num_num_cols; ++i) {
    if (num_cols[i] < 0 || num_cols[i] >= ncol) {
      Log::Fatal("FLC_FeaturePoolFitTransform: num_cols[%d]=%d out of range [0, %d)", i, num_cols[i], ncol);
    }
    clean_nums.push_back(num_cols[i]);
  }
  std::sort(clean_nums.begin(), clean_nums.end());
  clean_nums.erase(std::unique(clean_nums.begin(), clean_nums.end()), clean_nums.end());

  std::vector<int32_t> clean_cats;
  clean_cats.reserve(static_cast<size_t>(num_cat_cols));
  for (int32_t i = 0; i < num_cat_cols; ++i) {
    if (cat_cols[i] < 0 || cat_cols[i] >= ncol) {
      Log::Fatal("FLC_FeaturePoolFitTransform: cat_cols[%d]=%d out of range [0, %d)", i, cat_cols[i], ncol);
    }
    clean_cats.push_back(cat_cols[i]);
  }
  std::sort(clean_cats.begin(), clean_cats.end());
  clean_cats.erase(std::unique(clean_cats.begin(), clean_cats.end()), clean_cats.end());

  const int nthreads = EffectiveFPThreads(num_threads);

  // Build deterministic stride subsample (up to 50,000 rows) for fast feature scoring.
  constexpr int64_t kMaxScoreRows = 50000;
  const int64_t step = (nrow > kMaxScoreRows) ? (nrow / kMaxScoreRows) : 1;
  const int64_t n_sub = 1 + (nrow - 1) / step;
  const bool has_y = (y != nullptr);

  std::vector<double> y_sub;
  std::vector<int32_t> cls_sub;
  if (has_y) {
    y_sub.resize(static_cast<size_t>(n_sub), 0.0);
    if (num_classes >= 2) {
      cls_sub.resize(static_cast<size_t>(n_sub), 0);
    }
    int64_t si = 0;
    for (int64_t r = 0; r < nrow; r += step) {
      const double yv = y[r];
      if (!std::isfinite(yv)) {
        Log::Fatal("FLC_FeaturePoolFitTransform: y[%" PRId64 "] must be finite", r);
      }
      y_sub[static_cast<size_t>(si)] = yv;
      if (num_classes >= 2) {
        if (std::trunc(yv) != yv || yv < 0.0 || yv >= static_cast<double>(num_classes)) {
          Log::Fatal("FLC_FeaturePoolFitTransform: multiclass y[%" PRId64 "]=%g must be exact integer in [0, %d)",
                     r, yv, num_classes);
        }
        cls_sub[static_cast<size_t>(si)] = static_cast<int32_t>(yv);
      }
      ++si;
    }
  }

  // Score individual numeric columns once in parallel.
  const int32_t n_nums = static_cast<int32_t>(clean_nums.size());
  std::vector<double> num_scores(static_cast<size_t>(n_nums), 0.0);
  std::vector<double> num_vars(static_cast<size_t>(n_nums), 0.0);
  std::vector<int64_t> num_finite_cnt(static_cast<size_t>(n_nums), 0);
  if (n_nums > 0 && (max_interactions > 0 || max_groupby_pairs > 0)) {
    const int score_threads = std::min<int>(nthreads, n_nums);
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(score_threads) schedule(static)
    for (int32_t ni = 0; ni < n_nums; ++ni) {
      OMP_LOOP_EX_BEGIN();
      const int32_t col = clean_nums[static_cast<size_t>(ni)];
      std::vector<double> col_sub(static_cast<size_t>(n_sub));
      double s1 = 0.0;
      int64_t cnt = 0;
      int64_t si = 0;
      for (int64_t r = 0; r < nrow; r += step) {
        const double v = ReadInputVal(data, data_type, nrow, ncol, is_row_major, r, col);
        col_sub[static_cast<size_t>(si++)] = v;
        if (std::isfinite(v)) {
          s1 += v;
          ++cnt;
        }
      }
      num_finite_cnt[static_cast<size_t>(ni)] = cnt;
      if (cnt >= 10) {
        const double dn = static_cast<double>(cnt);
        const double mu = s1 / dn;
        double ss = 0.0;
        for (int64_t r = 0; r < n_sub; ++r) {
          const double v = col_sub[static_cast<size_t>(r)];
          if (std::isfinite(v)) {
            const double d = v - mu;
            ss += d * d;
          }
        }
        num_vars[static_cast<size_t>(ni)] = ss / dn;
      }
      if (num_vars[static_cast<size_t>(ni)] > 1e-12 && has_y && max_interactions > 0) {
        num_scores[static_cast<size_t>(ni)] = ScoreNumericSignal(col_sub, y_sub, cls_sub, num_classes);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // Rank non-constant numeric columns by target signal (fallback: variance if y == nullptr).
  std::vector<int32_t> top_num_local;
  for (int32_t ni = 0; ni < n_nums; ++ni) {
    if (num_vars[static_cast<size_t>(ni)] > 1e-12) {
      top_num_local.push_back(ni);
    }
  }
  std::sort(top_num_local.begin(), top_num_local.end(), [&](int32_t a, int32_t b) {
    if (has_y && num_scores[static_cast<size_t>(a)] != num_scores[static_cast<size_t>(b)]) {
      return num_scores[static_cast<size_t>(a)] > num_scores[static_cast<size_t>(b)];
    }
    if (num_vars[static_cast<size_t>(a)] != num_vars[static_cast<size_t>(b)]) {
      return num_vars[static_cast<size_t>(a)] > num_vars[static_cast<size_t>(b)];
    }
    return a < b;
  });

  // 1) Select top-K pairwise numeric interactions that improve over main effects by >= min_interaction_gain.
  struct InterSpec {
    int32_t c0;
    int32_t c1;
    int32_t op;
    double gain;
  };
  std::vector<InterSpec> selected_inters;
  if (max_interactions > 0 && has_y && top_num_local.size() >= 2 && nrow >= 30) {
    const size_t m_top = std::min<size_t>(16, top_num_local.size());
    std::vector<std::vector<double>> top_sub(m_top, std::vector<double>(static_cast<size_t>(n_sub)));
    for (size_t k = 0; k < m_top; ++k) {
      const int32_t col = clean_nums[static_cast<size_t>(top_num_local[k])];
      int64_t si = 0;
      for (int64_t r = 0; r < nrow; r += step) {
        top_sub[k][static_cast<size_t>(si++)] = ReadInputVal(data, data_type, nrow, ncol, is_row_major, r, col);
      }
    }
    struct PairIdx {
      size_t i;
      size_t j;
    };
    std::vector<PairIdx> pairs;
    pairs.reserve(m_top * (m_top - 1) / 2);
    for (size_t i = 0; i < m_top; ++i) {
      for (size_t j = i + 1; j < m_top; ++j) {
        pairs.push_back(PairIdx{i, j});
      }
    }
    const int64_t n_pairs = static_cast<int64_t>(pairs.size());
    std::vector<InterSpec> best_per_pair(static_cast<size_t>(n_pairs), InterSpec{-1, -1, 0, -1.0});
    const int p_threads = std::min<int>(nthreads, static_cast<int>(n_pairs));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(p_threads) schedule(dynamic, 1)
    for (int64_t pi = 0; pi < n_pairs; ++pi) {
      OMP_LOOP_EX_BEGIN();
      const size_t ia = pairs[static_cast<size_t>(pi)].i;
      const size_t ib = pairs[static_cast<size_t>(pi)].j;
      const int32_t la = top_num_local[ia];
      const int32_t lb = top_num_local[ib];
      const int32_t ca = clean_nums[static_cast<size_t>(la)];
      const int32_t cb = clean_nums[static_cast<size_t>(lb)];
      const double base_sc = std::max(num_scores[static_cast<size_t>(la)], num_scores[static_cast<size_t>(lb)]);
      const auto& xa = top_sub[ia];
      const auto& xb = top_sub[ib];
      std::vector<double> cand(static_cast<size_t>(n_sub));

      // Evaluate 9 candidate ops per pair:
      // {diff, sum, prod, ratio(a/b), ratio(b/a), signed_ratio(a/b), signed_ratio(b/a), norm_diff, log_ratio};
      // keep the single strongest op per pair so collinear ops never crowd out distinct pairs.
      struct OpCand {
        int32_t op;
        bool swap_ab;
      };
      static constexpr OpCand kOpCands[9] = {
          {EmbeddedFeaturePool::kOpDiff, false},
          {EmbeddedFeaturePool::kOpSum, false},
          {EmbeddedFeaturePool::kOpProd, false},
          {EmbeddedFeaturePool::kOpRatio, false},
          {EmbeddedFeaturePool::kOpRatio, true},
          {EmbeddedFeaturePool::kOpSignedRatio, false},
          {EmbeddedFeaturePool::kOpSignedRatio, true},
          {EmbeddedFeaturePool::kOpNormDiff, false},
          {EmbeddedFeaturePool::kOpLogRatio, false},
      };

      double best_gain = -1.0;
      int32_t best_op = 0;
      int32_t best_c0 = ca;
      int32_t best_c1 = cb;
      for (int32_t oi = 0; oi < 9; ++oi) {
        const int32_t actual_op = kOpCands[oi].op;
        const bool swap_ab = kOpCands[oi].swap_ab;
        for (int64_t r = 0; r < n_sub; ++r) {
          const double va = swap_ab ? xb[static_cast<size_t>(r)] : xa[static_cast<size_t>(r)];
          const double vb = swap_ab ? xa[static_cast<size_t>(r)] : xb[static_cast<size_t>(r)];
          cand[static_cast<size_t>(r)] = EmbeddedFeaturePool::EvalInteractionOp(va, vb, actual_op);
        }
        const double sc = ScoreNumericSignal(cand, y_sub, cls_sub, num_classes);
        const double gain = sc - base_sc;
        if (gain > best_gain) {
          best_gain = gain;
          best_op = actual_op;
          best_c0 = swap_ab ? cb : ca;
          best_c1 = swap_ab ? ca : cb;
        }
      }
      if (best_gain >= min_interaction_gain) {
        best_per_pair[static_cast<size_t>(pi)] = InterSpec{best_c0, best_c1, best_op, best_gain};
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    for (const auto& sp : best_per_pair) {
      if (sp.c0 >= 0) {
        selected_inters.push_back(sp);
      }
    }
    std::stable_sort(selected_inters.begin(), selected_inters.end(), [](const InterSpec& a, const InterSpec& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.c0 != b.c0) return a.c0 < b.c0;
      if (a.c1 != b.c1) return a.c1 < b.c1;
      return a.op < b.op;
    });
    if (static_cast<int32_t>(selected_inters.size()) > max_interactions) {
      selected_inters.resize(static_cast<size_t>(max_interactions));
    }
    // Canonical deterministic ordering.
    std::sort(selected_inters.begin(), selected_inters.end(), [](const InterSpec& a, const InterSpec& b) {
      if (a.c0 != b.c0) return a.c0 < b.c0;
      if (a.c1 != b.c1) return a.c1 < b.c1;
      return a.op < b.op;
    });
  }

  // 2) Select top (cat_col, num_col) group-by aggregation pairs using purely unsupervised R^2 = Var(E[x|g])/Var(x).
  // Both categorical (plus optional pseudo-categorical quantile-binned numerics on all/low-cat tables)
  // and numeric candidate shortlists are constructed strictly without inspecting labels y.
  struct GroupBySpec {
    int32_t cat_col;
    int32_t num_col;
    double r2;
    std::vector<double> bin_edges;  // empty for true categoricals; sorted thresholds for pseudo-categoricals
  };
  std::vector<GroupBySpec> selected_gbs;
  if (max_groupby_pairs > 0 && !top_num_local.empty() && nrow >= 30) {
    // Strictly target-independent numeric shortlist for group-by (ranked by non-missing coverage, then col index).
    std::vector<int32_t> unsup_num_local;
    for (int32_t ni = 0; ni < n_nums; ++ni) {
      if (num_vars[static_cast<size_t>(ni)] > 1e-12) {
        unsup_num_local.push_back(ni);
      }
    }
    std::sort(unsup_num_local.begin(), unsup_num_local.end(), [&](int32_t a, int32_t b) {
      if (num_finite_cnt[static_cast<size_t>(a)] != num_finite_cnt[static_cast<size_t>(b)]) {
        return num_finite_cnt[static_cast<size_t>(a)] > num_finite_cnt[static_cast<size_t>(b)];
      }
      return clean_nums[static_cast<size_t>(a)] < clean_nums[static_cast<size_t>(b)];
    });

    // Filter categorical columns to informative cardinality [2, min(2000, 0.35 * nrow)],
    // ranked deterministically by cardinality descending (moderate-to-high cardinality first) up to 16.
    const size_t max_card_ok = std::min<size_t>(2000, std::max<size_t>(2, static_cast<size_t>(0.35 * nrow)));
    struct CatCand {
      int32_t col;
      size_t card;
      std::vector<uint32_t> codes;
      std::vector<double> bin_edges;
    };
    std::vector<CatCand> cat_cands;
    for (int32_t cc : clean_cats) {
      std::vector<uint32_t> codes(static_cast<size_t>(n_sub));
      int64_t si = 0;
      for (int64_t r = 0; r < nrow; r += step) {
        codes[static_cast<size_t>(si++)] =
            EmbeddedCatCTRPool::EncodeCatCode(ReadInputVal(data, data_type, nrow, ncol, is_row_major, r, cc));
      }
      std::vector<uint32_t> uniq = codes;
      std::sort(uniq.begin(), uniq.end());
      const size_t card = static_cast<size_t>(std::unique(uniq.begin(), uniq.end()) - uniq.begin());
      if (card >= 2 && card <= max_card_ok) {
        cat_cands.push_back(CatCand{cc, card, std::move(codes), {}});
      }
    }
    std::sort(cat_cands.begin(), cat_cands.end(), [](const CatCand& a, const CatCand& b) {
      return (a.card != b.card) ? (a.card > b.card) : (a.col < b.col);
    });
    if (cat_cands.size() > 16) {
      cat_cands.resize(16);
    }

    // On all-numeric or single-categorical tables, construct up to 4 pseudo-categorical 8-bin
    // quantile keys from high-coverage numeric columns (strictly target-independent).
    if (cat_cands.size() < 2 && unsup_num_local.size() >= 3 && nrow >= 100) {
      constexpr size_t kPseudoBins = 8;
      const size_t max_pseudo = std::min<size_t>(4, unsup_num_local.size());
      size_t added_pseudo = 0;
      for (size_t k = 0; k < unsup_num_local.size() && added_pseudo < max_pseudo; ++k) {
        const int32_t col = clean_nums[static_cast<size_t>(unsup_num_local[k])];
        if (std::binary_search(clean_cats.begin(), clean_cats.end(), col)) continue;
        std::vector<double> col_sub(static_cast<size_t>(n_sub));
        std::vector<double> fin_vals;
        fin_vals.reserve(static_cast<size_t>(n_sub));
        int64_t si = 0;
        for (int64_t r = 0; r < nrow; r += step) {
          const double v = ReadInputVal(data, data_type, nrow, ncol, is_row_major, r, col);
          col_sub[static_cast<size_t>(si++)] = v;
          if (std::isfinite(v)) fin_vals.push_back(v);
        }
        if (fin_vals.size() < 64) continue;
        std::sort(fin_vals.begin(), fin_vals.end());
        if (fin_vals.front() == fin_vals.back()) continue;
        std::vector<double> edges;
        edges.reserve(kPseudoBins - 1);
        for (size_t b = 1; b < kPseudoBins; ++b) {
          const size_t pos = (b * fin_vals.size()) / kPseudoBins;
          // Quantize threshold to float32 precision so CPU float32/float64 and CUDA assign identical bins.
          const double e = static_cast<double>(static_cast<float>(fin_vals[std::min(pos, fin_vals.size() - 1)]));
          if (std::isfinite(e) && (edges.empty() || e > edges.back())) {
            edges.push_back(e);
          }
        }
        if (edges.size() < 2) continue;
        std::vector<uint32_t> codes(static_cast<size_t>(n_sub));
        for (int64_t r = 0; r < n_sub; ++r) {
          codes[static_cast<size_t>(r)] = EncodeBinKeyFromEdges(col_sub[static_cast<size_t>(r)], edges);
        }
        cat_cands.push_back(CatCand{col, edges.size() + 1, std::move(codes), std::move(edges)});
        ++added_pseudo;
      }
    }

    if (!cat_cands.empty()) {
      std::vector<int32_t> valid_cats;
      std::vector<std::vector<uint32_t>> cat_sub_codes;
      std::vector<std::vector<double>> cat_bin_edges;
      valid_cats.reserve(cat_cands.size());
      cat_sub_codes.reserve(cat_cands.size());
      cat_bin_edges.reserve(cat_cands.size());
      for (auto& cc : cat_cands) {
        valid_cats.push_back(cc.col);
        cat_sub_codes.push_back(std::move(cc.codes));
        cat_bin_edges.push_back(std::move(cc.bin_edges));
      }

      const size_t m_num_gb = std::min<size_t>(16, unsup_num_local.size());
      std::vector<int32_t> gb_nums;
      std::vector<std::vector<double>> gb_num_sub;
      for (size_t k = 0; k < m_num_gb; ++k) {
        const int32_t nc = clean_nums[static_cast<size_t>(unsup_num_local[k])];
        gb_nums.push_back(nc);
        std::vector<double> vals(static_cast<size_t>(n_sub));
        int64_t si = 0;
        for (int64_t r = 0; r < nrow; r += step) {
          vals[static_cast<size_t>(si++)] = ReadInputVal(data, data_type, nrow, ncol, is_row_major, r, nc);
        }
        gb_num_sub.push_back(std::move(vals));
      }

      struct CandGB {
        size_t ci;
        size_t ni;
        double r2;
      };
      std::vector<CandGB> gb_cands;
      gb_cands.reserve(valid_cats.size() * gb_nums.size());
      for (size_t ci = 0; ci < valid_cats.size(); ++ci) {
        for (size_t ni = 0; ni < gb_nums.size(); ++ni) {
          if (valid_cats[ci] == gb_nums[ni]) continue;  // never group a pseudo-cat column by itself
          gb_cands.push_back(CandGB{ci, ni, 0.0});
        }
      }
      const int64_t n_gb_cands = static_cast<int64_t>(gb_cands.size());
      if (n_gb_cands > 0) {
        const int g_threads = std::min<int>(nthreads, static_cast<int>(n_gb_cands));
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
        for (int64_t gi = 0; gi < n_gb_cands; ++gi) {
          OMP_LOOP_EX_BEGIN();
          const auto& codes = cat_sub_codes[gb_cands[static_cast<size_t>(gi)].ci];
          const auto& vals = gb_num_sub[gb_cands[static_cast<size_t>(gi)].ni];
          std::vector<std::pair<uint32_t, double>> pairs;
          pairs.reserve(static_cast<size_t>(n_sub));
          double tot_s = 0.0;
          for (int64_t r = 0; r < n_sub; ++r) {
            const double v = vals[static_cast<size_t>(r)];
            if (std::isfinite(v)) {
              pairs.emplace_back(codes[static_cast<size_t>(r)], v);
              tot_s += v;
            }
          }
          const size_t cnt = pairs.size();
          if (cnt >= 10) {
            const double dn = static_cast<double>(cnt);
            const double mu = tot_s / dn;
            double ss_tot = 0.0;
            for (size_t r = 0; r < cnt; ++r) {
              const double d = pairs[r].second - mu;
              ss_tot += d * d;
            }
            if (ss_tot > 1e-12) {
              std::sort(pairs.begin(), pairs.end(),
                        [](const std::pair<uint32_t, double>& a, const std::pair<uint32_t, double>& b) {
                          return a.first < b.first;
                        });
              double ss_bet = 0.0;
              for (size_t i = 0; i < cnt;) {
                const uint32_t k = pairs[i].first;
                double gs = 0.0;
                size_t gc = 0;
                while (i < cnt && pairs[i].first == k) {
                  gs += pairs[i].second;
                  ++gc;
                  ++i;
                }
                if (gc >= 3) {
                  const double gmu = (gs + groupby_prior * mu) / (static_cast<double>(gc) + groupby_prior);
                  const double d = gmu - mu;
                  ss_bet += static_cast<double>(gc) * d * d;
                }
              }
              gb_cands[static_cast<size_t>(gi)].r2 = std::max(0.0, std::min(1.0, ss_bet / ss_tot));
            }
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();

        for (const auto& cg : gb_cands) {
          if (cg.r2 >= 0.02 && cg.r2 <= 0.98) {
            selected_gbs.push_back(GroupBySpec{valid_cats[cg.ci], gb_nums[cg.ni], cg.r2, cat_bin_edges[cg.ci]});
          }
        }
        std::stable_sort(selected_gbs.begin(), selected_gbs.end(), [](const GroupBySpec& a, const GroupBySpec& b) {
          if (a.r2 != b.r2) return a.r2 > b.r2;
          if (a.cat_col != b.cat_col) return a.cat_col < b.cat_col;
          return a.num_col < b.num_col;
        });
        if (static_cast<int32_t>(selected_gbs.size()) > max_groupby_pairs) {
          selected_gbs.resize(static_cast<size_t>(max_groupby_pairs));
        }
        std::sort(selected_gbs.begin(), selected_gbs.end(), [](const GroupBySpec& a, const GroupBySpec& b) {
          return (a.cat_col != b.cat_col) ? (a.cat_col < b.cat_col) : (a.num_col < b.num_col);
        });
      }
    }
  }

  const int32_t n_inter = static_cast<int32_t>(selected_inters.size());
  const int32_t n_gb = static_cast<int32_t>(selected_gbs.size());
  if (n_inter == 0 && n_gb == 0) {
    const int32_t out_w = (copy_orig != 0) ? ncol : 0;
    if (out_num_cols != nullptr) *out_num_cols = out_w;
    if (out_buf != nullptr && copy_orig != 0) {
      const int64_t req = CheckedMulI64(nrow, static_cast<int64_t>(out_w), "FLC_FeaturePoolFitTransform");
      if (out_buf_len < req) {
        Log::Fatal("FLC_FeaturePoolFitTransform: out_buf_len (%" PRId64 ") < required (%" PRId64 ")", out_buf_len, req);
      }
      const int cp_threads = (nrow >= 2048) ? nthreads : 1;
      #pragma omp parallel for num_threads(cp_threads) schedule(static)
      for (int64_t i = 0; i < nrow; ++i) {
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(out_w);
        for (int32_t c = 0; c < ncol; ++c) {
          WriteOutputVal(out_buf, out_dtype, base + static_cast<size_t>(c),
                         ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, c));
        }
      }
    }
    return;
  }

  constexpr int32_t kGbFeats = EmbeddedFeaturePool::kGroupByFeaturesV2;
  const int64_t gen_i64 = static_cast<int64_t>(n_inter) + static_cast<int64_t>(n_gb) * static_cast<int64_t>(kGbFeats);
  if (gen_i64 > std::numeric_limits<int32_t>::max() ||
      static_cast<int64_t>(ncol) + gen_i64 > std::numeric_limits<int32_t>::max()) {
    Log::Fatal("FLC_FeaturePoolFitTransform: generated feature count overflows int32");
  }
  const int32_t n_gen = static_cast<int32_t>(gen_i64);
  const int32_t fp_col_off = (copy_orig != 0) ? ncol : 0;
  const int32_t out_width = fp_col_off + n_gen;
  if (out_num_cols != nullptr) *out_num_cols = out_width;
  if (out_buf != nullptr) {
    const int64_t req = CheckedMulI64(nrow, static_cast<int64_t>(out_width), "FLC_FeaturePoolFitTransform");
    if (out_buf_len < req) {
      Log::Fatal("FLC_FeaturePoolFitTransform: out_buf_len (%" PRId64 ") < required (%" PRId64 ")", out_buf_len, req);
    }
  }

  // Copy raw columns + evaluate pairwise interactions in one parallel pass.
  if (out_buf != nullptr && (copy_orig != 0 || n_inter > 0)) {
    const int row_threads = (nrow >= 1024) ? nthreads : 1;
    #pragma omp parallel for num_threads(row_threads) schedule(static)
    for (int64_t i = 0; i < nrow; ++i) {
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(out_width);
      if (copy_orig != 0) {
        for (int32_t c = 0; c < ncol; ++c) {
          WriteOutputVal(out_buf, out_dtype, base + static_cast<size_t>(c),
                         ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, c));
        }
      }
      for (int32_t k = 0; k < n_inter; ++k) {
        const double a =
            ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, selected_inters[static_cast<size_t>(k)].c0);
        const double b =
            ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, selected_inters[static_cast<size_t>(k)].c1);
        const double val =
            CanonicalizeGenVal(EmbeddedFeaturePool::EvalInteractionOp(a, b, selected_inters[static_cast<size_t>(k)].op));
        WriteOutputVal(out_buf, out_dtype, base + static_cast<size_t>(fp_col_off + k), val);
      }
    }
  }

  // Build fold mapping for OOF group-by aggregations.
  int fold_to_idx[256];
  std::fill(std::begin(fold_to_idx), std::end(fold_to_idx), -1);
  int F = 0;
  if (fold_ids != nullptr) {
    bool fold_seen[256] = {};
    for (int64_t i = 0; i < nrow; ++i) fold_seen[fold_ids[i]] = true;
    for (int f = 0; f < 256; ++f) {
      if (fold_seen[f]) fold_to_idx[f] = F++;
    }
  }
  const bool use_fold_oof = (F >= 2);

  // Build group-by CSR lookup tables + write OOF/LOO relative group-by features in parallel across specs.
  // Uses two-pass / Chan's parallel variance and law-of-total-variance empirical-Bayes mixture
  // so there is zero catastrophic cancellation even for large shifted numeric features (e.g. 1e9 + delta).
  auto mix_mu_sd = [](double n_g, double mu_g, double var_g, double alpha, double mu_0, double var_0,
                      double* out_mu, double* out_sd) {
    const double denom = n_g + alpha;
    const double mu = (n_g * mu_g + alpha * mu_0) / denom;
    const double d_g = mu_g - mu;
    const double d_0 = mu_0 - mu;
    const double var = (n_g * (var_g + d_g * d_g) + alpha * (var_0 + d_0 * d_0)) / denom;
    *out_mu = mu;
    *out_sd = std::sqrt(std::max(0.0, var));
  };

  std::vector<double> gb_gmean(static_cast<size_t>(n_gb), 0.0);
  std::vector<double> gb_gstd(static_cast<size_t>(n_gb), 0.0);
  std::vector<std::vector<uint32_t>> gb_keys(static_cast<size_t>(n_gb));
  std::vector<std::vector<double>> gb_means(static_cast<size_t>(n_gb));
  std::vector<std::vector<double>> gb_stds(static_cast<size_t>(n_gb));

  if (n_gb > 0) {
    const int gb_threads = std::min<int>(nthreads, n_gb);
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(gb_threads) schedule(dynamic, 1)
    for (int32_t g = 0; g < n_gb; ++g) {
      OMP_LOOP_EX_BEGIN();
      const int32_t cc = selected_gbs[static_cast<size_t>(g)].cat_col;
      const int32_t nc = selected_gbs[static_cast<size_t>(g)].num_col;
      const auto& edges = selected_gbs[static_cast<size_t>(g)].bin_edges;

      std::vector<GroupKeyRow> kr(static_cast<size_t>(nrow));
      std::vector<double> x_col(static_cast<size_t>(nrow));
      double tot_c = 0.0, tot_x = 0.0;
      std::vector<double> fold_c(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> fold_x(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);

      for (int64_t i = 0; i < nrow; ++i) {
        const double cv = ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, cc);
        const uint32_t code = EncodeBinKeyFromEdges(cv, edges);
        const double xv = ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, nc);
        kr[static_cast<size_t>(i)] = GroupKeyRow{code, i};
        x_col[static_cast<size_t>(i)] = xv;
        if (std::isfinite(xv)) {
          tot_c += 1.0;
          tot_x += xv;
          if (use_fold_oof) {
            const int fi = fold_to_idx[fold_ids[i]];
            fold_c[static_cast<size_t>(fi)] += 1.0;
            fold_x[static_cast<size_t>(fi)] += xv;
          }
        }
      }
      const double gmean = (tot_c > 0.0) ? (tot_x / tot_c) : 0.0;
      std::vector<double> fold_m(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> fold_ss(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      if (use_fold_oof) {
        for (int fi = 0; fi < F; ++fi) {
          if (fold_c[static_cast<size_t>(fi)] > 0.0) {
            fold_m[static_cast<size_t>(fi)] = fold_x[static_cast<size_t>(fi)] / fold_c[static_cast<size_t>(fi)];
          }
        }
      }
      double tot_ss = 0.0;
      for (int64_t i = 0; i < nrow; ++i) {
        const double xv = x_col[static_cast<size_t>(i)];
        if (std::isfinite(xv)) {
          const double d = xv - gmean;
          tot_ss += d * d;
          if (use_fold_oof) {
            const int fi = fold_to_idx[fold_ids[i]];
            const double df = xv - fold_m[static_cast<size_t>(fi)];
            fold_ss[static_cast<size_t>(fi)] += df * df;
          }
        }
      }
      const double gvar = (tot_c > 0.0) ? (tot_ss / tot_c) : 0.0;
      gb_gmean[static_cast<size_t>(g)] = gmean;
      gb_gstd[static_cast<size_t>(g)] = std::sqrt(std::max(0.0, gvar));

      // Complementary-fold global mean/var via Chan's parallel variance merge.
      std::vector<double> f_gmean(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> f_gvar(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      if (use_fold_oof) {
        for (int fi = 0; fi < F; ++fi) {
          double oc = 0.0, om = 0.0, oss = 0.0;
          for (int h = 0; h < F; ++h) {
            const double hc = fold_c[static_cast<size_t>(h)];
            if (h == fi || hc <= 0.0) continue;
            const double nc_tot = oc + hc;
            const double delta = fold_m[static_cast<size_t>(h)] - om;
            oss += fold_ss[static_cast<size_t>(h)] + delta * delta * (oc * hc / nc_tot);
            om += delta * (hc / nc_tot);
            oc = nc_tot;
          }
          if (oc > 0.0) {
            f_gmean[static_cast<size_t>(fi)] = om;
            f_gvar[static_cast<size_t>(fi)] = oss / oc;
          }
        }
      }

      std::sort(kr.begin(), kr.end(), [](const GroupKeyRow& a, const GroupKeyRow& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.row < b.row);
      });

      auto& out_k = gb_keys[static_cast<size_t>(g)];
      auto& out_m = gb_means[static_cast<size_t>(g)];
      auto& out_s = gb_stds[static_cast<size_t>(g)];

      std::vector<double> fc(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> fx(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> fm(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> fss(use_fold_oof ? static_cast<size_t>(F) : 0, 0.0);
      const int32_t gb_col_base = fp_col_off + n_inter + g * kGbFeats;
      const double alpha = groupby_prior;

      for (int64_t i = 0; i < nrow;) {
        int64_t j = i;
        const uint32_t k = kr[static_cast<size_t>(i)].key;
        double gc = 0.0, gx = 0.0;
        if (use_fold_oof) {
          std::fill(fc.begin(), fc.end(), 0.0);
          std::fill(fx.begin(), fx.end(), 0.0);
          std::fill(fm.begin(), fm.end(), 0.0);
          std::fill(fss.begin(), fss.end(), 0.0);
        }
        while (j < nrow && kr[static_cast<size_t>(j)].key == k) {
          const int64_t r = kr[static_cast<size_t>(j)].row;
          const double xv = x_col[static_cast<size_t>(r)];
          if (std::isfinite(xv)) {
            gc += 1.0;
            gx += xv;
            if (use_fold_oof) {
              const int fi = fold_to_idx[fold_ids[r]];
              fc[static_cast<size_t>(fi)] += 1.0;
              fx[static_cast<size_t>(fi)] += xv;
            }
          }
          ++j;
        }
        const double gm_k = (gc > 0.0) ? (gx / gc) : 0.0;
        if (use_fold_oof) {
          for (int fi = 0; fi < F; ++fi) {
            if (fc[static_cast<size_t>(fi)] > 0.0) {
              fm[static_cast<size_t>(fi)] = fx[static_cast<size_t>(fi)] / fc[static_cast<size_t>(fi)];
            }
          }
        }
        double gss = 0.0;
        for (int64_t q = i; q < j; ++q) {
          const int64_t r = kr[static_cast<size_t>(q)].row;
          const double xv = x_col[static_cast<size_t>(r)];
          if (std::isfinite(xv)) {
            const double d = xv - gm_k;
            gss += d * d;
            if (use_fold_oof) {
              const int fi = fold_to_idx[fold_ids[r]];
              const double df = xv - fm[static_cast<size_t>(fi)];
              fss[static_cast<size_t>(fi)] += df * df;
            }
          }
        }
        const double gv_k = (gc > 0.0) ? (gss / gc) : 0.0;
        double full_mu = 0.0, full_sd = 0.0;
        mix_mu_sd(gc, gm_k, gv_k, alpha, gmean, gvar, &full_mu, &full_sd);
        out_k.push_back(k);
        out_m.push_back(full_mu);
        out_s.push_back(full_sd);

        if (out_buf != nullptr) {
          auto write_gb_row = [&](int64_t r, double xv, double mu, double sd) {
            const bool x_fin = std::isfinite(xv);
            const double z = x_fin ? CanonicalizeGenVal((xv - mu) / (sd + EmbeddedFeaturePool::kZScoreEps))
                                   : std::numeric_limits<double>::quiet_NaN();
            const double rdiff = x_fin ? CanonicalizeGenVal(xv - mu) : std::numeric_limits<double>::quiet_NaN();
            const double rratio = x_fin ? CanonicalizeGenVal(xv / (std::fabs(mu) + EmbeddedFeaturePool::kRatioEps))
                                        : std::numeric_limits<double>::quiet_NaN();
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(out_width) +
                                static_cast<size_t>(gb_col_base);
            WriteOutputVal(out_buf, out_dtype, base, CanonicalizeGenVal(mu));
            WriteOutputVal(out_buf, out_dtype, base + 1, CanonicalizeGenVal(sd));
            WriteOutputVal(out_buf, out_dtype, base + 2, z);
            WriteOutputVal(out_buf, out_dtype, base + 3, rdiff);
            WriteOutputVal(out_buf, out_dtype, base + 4, rratio);
          };

          if (use_fold_oof) {
            std::vector<double> oof_mu(static_cast<size_t>(F), 0.0);
            std::vector<double> oof_sd(static_cast<size_t>(F), 0.0);
            for (int fi = 0; fi < F; ++fi) {
              double oc = 0.0, om = 0.0, oss = 0.0;
              for (int h = 0; h < F; ++h) {
                const double hc = fc[static_cast<size_t>(h)];
                if (h == fi || hc <= 0.0) continue;
                const double nc_tot = oc + hc;
                const double delta = fm[static_cast<size_t>(h)] - om;
                oss += fss[static_cast<size_t>(h)] + delta * delta * (oc * hc / nc_tot);
                om += delta * (hc / nc_tot);
                oc = nc_tot;
              }
              const double ovar = (oc > 0.0) ? (oss / oc) : 0.0;
              mix_mu_sd(oc, om, ovar, alpha, f_gmean[static_cast<size_t>(fi)], f_gvar[static_cast<size_t>(fi)],
                        &oof_mu[static_cast<size_t>(fi)], &oof_sd[static_cast<size_t>(fi)]);
            }
            for (int64_t q = i; q < j; ++q) {
              const int64_t r = kr[static_cast<size_t>(q)].row;
              const int fi = fold_to_idx[fold_ids[r]];
              write_gb_row(r, x_col[static_cast<size_t>(r)], oof_mu[static_cast<size_t>(fi)],
                           oof_sd[static_cast<size_t>(fi)]);
            }
          } else {
            // Leave-one-out via exact Welford downdate of BOTH group and global prior statistics.
            for (int64_t q = i; q < j; ++q) {
              const int64_t r = kr[static_cast<size_t>(q)].row;
              const double xv = x_col[static_cast<size_t>(r)];
              double tr_c = gc, tr_m = gm_k, tr_v = gv_k;
              double g_tr_m = gmean, g_tr_v = gvar;
              if (std::isfinite(xv)) {
                if (gc <= 1.0) {
                  tr_c = 0.0;
                  tr_m = 0.0;
                  tr_v = 0.0;
                } else {
                  tr_c = gc - 1.0;
                  tr_m = gm_k + (gm_k - xv) / tr_c;
                  const double tr_ss = std::max(0.0, gss - (xv - gm_k) * (xv - tr_m));
                  tr_v = tr_ss / tr_c;
                }
                if (tot_c <= 1.0) {
                  g_tr_m = 0.0;
                  g_tr_v = 0.0;
                } else {
                  const double g_rem = tot_c - 1.0;
                  g_tr_m = gmean + (gmean - xv) / g_rem;
                  const double g_rem_ss = std::max(0.0, tot_ss - (xv - gmean) * (xv - g_tr_m));
                  g_tr_v = g_rem_ss / g_rem;
                }
              }
              double mu = 0.0, sd = 0.0;
              mix_mu_sd(tr_c, tr_m, tr_v, alpha, g_tr_m, g_tr_v, &mu, &sd);
              write_gb_row(r, xv, mu, sd);
            }
          }
        }
        i = j;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // Assemble compact CSR EmbeddedFeaturePool (format v2).
  auto pool = std::unique_ptr<EmbeddedFeaturePool>(new EmbeddedFeaturePool());
  pool->format_version = EmbeddedFeaturePool::kFormatVersion;
  pool->gb_features_per_spec = EmbeddedFeaturePool::kGroupByFeaturesV2;
  pool->num_input_features = ncol;
  pool->num_interactions = n_inter;
  pool->inter_col0.reserve(static_cast<size_t>(n_inter));
  pool->inter_col1.reserve(static_cast<size_t>(n_inter));
  pool->inter_op.reserve(static_cast<size_t>(n_inter));
  for (const auto& sp : selected_inters) {
    pool->inter_col0.push_back(sp.c0);
    pool->inter_col1.push_back(sp.c1);
    pool->inter_op.push_back(sp.op);
  }
  pool->num_groupby = n_gb;
  pool->groupby_prior = groupby_prior;
  pool->gb_cat_col.reserve(static_cast<size_t>(n_gb));
  pool->gb_num_col.reserve(static_cast<size_t>(n_gb));
  pool->gb_global_mean = std::move(gb_gmean);
  pool->gb_global_std = std::move(gb_gstd);
  pool->gb_table_offsets.resize(static_cast<size_t>(n_gb) + 1, 0);
  pool->gb_bin_offsets.resize(static_cast<size_t>(n_gb) + 1, 0);
  int64_t total_entries = 0;
  int64_t total_bins = 0;
  for (int32_t g = 0; g < n_gb; ++g) {
    pool->gb_cat_col.push_back(selected_gbs[static_cast<size_t>(g)].cat_col);
    pool->gb_num_col.push_back(selected_gbs[static_cast<size_t>(g)].num_col);
    total_entries += static_cast<int64_t>(gb_keys[static_cast<size_t>(g)].size());
    pool->gb_table_offsets[static_cast<size_t>(g + 1)] = total_entries;
    total_bins += static_cast<int64_t>(selected_gbs[static_cast<size_t>(g)].bin_edges.size());
    pool->gb_bin_offsets[static_cast<size_t>(g + 1)] = total_bins;
  }
  pool->gb_table_keys.reserve(static_cast<size_t>(total_entries));
  pool->gb_table_mean.reserve(static_cast<size_t>(total_entries));
  pool->gb_table_std.reserve(static_cast<size_t>(total_entries));
  pool->gb_bin_edges.reserve(static_cast<size_t>(total_bins));
  for (int32_t g = 0; g < n_gb; ++g) {
    pool->gb_table_keys.insert(pool->gb_table_keys.end(), gb_keys[static_cast<size_t>(g)].begin(),
                               gb_keys[static_cast<size_t>(g)].end());
    pool->gb_table_mean.insert(pool->gb_table_mean.end(), gb_means[static_cast<size_t>(g)].begin(),
                               gb_means[static_cast<size_t>(g)].end());
    pool->gb_table_std.insert(pool->gb_table_std.end(), gb_stds[static_cast<size_t>(g)].begin(),
                              gb_stds[static_cast<size_t>(g)].end());
    const auto& be = selected_gbs[static_cast<size_t>(g)].bin_edges;
    pool->gb_bin_edges.insert(pool->gb_bin_edges.end(), be.begin(), be.end());
  }
  pool->ValidateAndPrepare(-1);
  *out_pool = std::move(pool);
}

void TransformFeaturePoolCPU(const EmbeddedFeaturePool& pool,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int64_t out_len,
                             int num_threads) {
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolTransform: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolTransform: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0) return;
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out);
  if (ncol < pool.num_input_features) {
    Log::Fatal("FLC_FeaturePoolTransform: ncol (%d) < pool.num_input_features (%d)", ncol, pool.num_input_features);
  }
  const int32_t out_width = (copy_orig != 0 ? pool.num_input_features : 0) + pool.num_generated_features;
  const int64_t req_out = CheckedMulI64(nrow, static_cast<int64_t>(out_width), "FLC_FeaturePoolTransform");
  if (out_len < req_out) {
    Log::Fatal("FLC_FeaturePoolTransform: out_len (%" PRId64 ") < required (%" PRId64 ")", out_len, req_out);
  }
  const int32_t gen_off = (copy_orig != 0) ? pool.num_input_features : 0;
  const int nthreads = (nrow >= 512) ? EffectiveFPThreads(num_threads) : 1;

  OMP_INIT_EX();
  #pragma omp parallel num_threads(nthreads)
  {
    std::vector<double> in_row;
    std::vector<double> gen_row;
    OMP_LOOP_EX_BEGIN();
    in_row.resize(static_cast<size_t>(pool.num_input_features));
    gen_row.resize(static_cast<size_t>(pool.num_generated_features));
    OMP_LOOP_EX_END();
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (in_row.empty()) continue;
      for (int32_t c = 0; c < pool.num_input_features; ++c) {
        in_row[static_cast<size_t>(c)] = ReadInputVal(data, data_type, nrow, ncol, is_row_major, i, c);
      }
      pool.ComputeFeaturesRow(in_row.data(), gen_row.data());
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(out_width);
      if (copy_orig != 0) {
        for (int32_t c = 0; c < pool.num_input_features; ++c) {
          WriteOutputVal(out, out_dtype, base + static_cast<size_t>(c), in_row[static_cast<size_t>(c)]);
        }
      }
      for (int32_t j = 0; j < pool.num_generated_features; ++j) {
        WriteOutputVal(out, out_dtype, base + static_cast<size_t>(gen_off + j), gen_row[static_cast<size_t>(j)]);
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}

}  // namespace Falcata
