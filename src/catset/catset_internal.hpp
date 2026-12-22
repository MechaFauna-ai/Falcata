/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_CATSET_CATSET_INTERNAL_HPP_
#define FALCATA_SRC_CATSET_CATSET_INTERNAL_HPP_

#include <Falcata/catset_forest.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {
namespace CatSetInternal {

constexpr double kCatSetMinGain = -std::numeric_limits<double>::infinity();
constexpr double kCatSetEps = 1e-12;
constexpr int32_t kMaxCatSetVocab = 1 << 24;

inline uint64_t Mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double RandUniform(uint64_t* state) {
  *state = Mix64(*state);
  return static_cast<double>((*state >> 11) & ((1ULL << 53) - 1)) *
         (1.0 / static_cast<double>(1ULL << 53));
}

// IEEE-754 order-preserving quantized key (~40 bits mantissa) for strict weak ordering
// and deterministic tie-breaking across CPU and CUDA.
inline int64_t QuantizeScoreKey(double v) {
  if (!std::isfinite(v)) {
    return (v > 0.0) ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
  }
  if (v == 0.0) v = 0.0;  // canonicalize -0.0
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(uint64_t));
  uint64_t ordered = (bits & 0x8000000000000000ULL) ? ~bits : (bits | 0x8000000000000000ULL);
  ordered = (ordered + 0x800ULL) >> 12;
  return static_cast<int64_t>(ordered);
}

inline double ApplyL1(double sum_g, double l1) {
  if (l1 <= 0.0) return sum_g;
  if (sum_g > l1) return sum_g - l1;
  if (sum_g < -l1) return sum_g + l1;
  return 0.0;
}

inline double LeafOutput(double sum_g, double sum_h, double l1, double l2) {
  const double denom = sum_h + l2;
  if (!(denom > kCatSetEps)) return 0.0;
  return -ApplyL1(sum_g, l1) / denom;
}

inline double LeafGain(double sum_g, double sum_h, double l1, double l2) {
  const double denom = sum_h + l2;
  if (!(denom > kCatSetEps)) return 0.0;
  const double g_eff = ApplyL1(sum_g, l1);
  return 0.5 * (g_eff * g_eff) / denom;
}

struct GradHessQuant {
  double scale_g = 1.0;
  double scale_h = 1.0;
  double inv_scale_g = 1.0;
  double inv_scale_h = 1.0;
  std::vector<int64_t> qg;
  std::vector<int64_t> qh;
};

// Fixed-point int64 quantization so CPU and CUDA atomic int64 histograms are
// associative, bit-deterministic, overflow-proof, and match identically.
inline void QuantizeGradHess(const std::vector<double>& grad,
                             const std::vector<double>& hess,
                             int64_t nrow,
                             GradHessQuant* out) {
  double max_g = 0.0;
  double max_h = 0.0;
  for (int64_t i = 0; i < nrow; ++i) {
    const double ag = std::fabs(grad[static_cast<size_t>(i)]);
    const double ah = std::fabs(hess[static_cast<size_t>(i)]);
    if (ag > max_g) max_g = ag;
    if (ah > max_h) max_h = ah;
  }
  // Max sum across all rows <= nrow * (max_val * scale) <= 2^58 << 2^63 - 1.
  const double max_per_row_int =
      std::min<double>(static_cast<double>(1ULL << 32),
                       static_cast<double>(1ULL << 58) / static_cast<double>(std::max<int64_t>(1, nrow)));
  const double sg = (max_g > 0.0 && std::isfinite(max_g)) ? (max_per_row_int / max_g) : 1.0;
  const double sh = (max_h > 0.0 && std::isfinite(max_h)) ? (max_per_row_int / max_h) : 1.0;
  out->scale_g = std::max<double>(1e-200, std::min<double>(1e200, (sg >= 1.0 && sg <= 1e15) ? std::floor(sg) : sg));
  out->scale_h = std::max<double>(1e-200, std::min<double>(1e200, (sh >= 1.0 && sh <= 1e15) ? std::floor(sh) : sh));
  out->inv_scale_g = 1.0 / out->scale_g;
  out->inv_scale_h = 1.0 / out->scale_h;
  out->qg.resize(static_cast<size_t>(nrow));
  out->qh.resize(static_cast<size_t>(nrow));
  for (int64_t i = 0; i < nrow; ++i) {
    out->qg[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(grad[static_cast<size_t>(i)] * out->scale_g));
    out->qh[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(hess[static_cast<size_t>(i)] * out->scale_h));
  }
}

// Sample active rows for a tree:
// - GBDT: without-replacement subsample of size max(1, round(subsample_fraction * nrow))
// - RF: bootstrap with replacement of size max(1, round(subsample_fraction * nrow)) -> multiplicities
inline void SampleTreeRows(int64_t nrow,
                           int32_t boosting_type,
                           double subsample_fraction,
                           uint64_t seed_key,
                           std::vector<int32_t>* out_active_rows,
                           std::vector<int32_t>* out_row_mult) {
  out_active_rows->clear();
  out_row_mult->assign(static_cast<size_t>(nrow), 0);
  const int64_t target = std::max<int64_t>(
      1, std::min<int64_t>(nrow, static_cast<int64_t>(std::llround(subsample_fraction * static_cast<double>(nrow)))));
  uint64_t rng = Mix64(seed_key);

  if (boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF)) {
    for (int64_t k = 0; k < target; ++k) {
      rng = Mix64(rng);
      const int64_t idx = static_cast<int64_t>(rng % static_cast<uint64_t>(nrow));
      (*out_row_mult)[static_cast<size_t>(idx)] += 1;
    }
    out_active_rows->reserve(static_cast<size_t>(target));
    for (int64_t i = 0; i < nrow; ++i) {
      if ((*out_row_mult)[static_cast<size_t>(i)] > 0) {
        out_active_rows->push_back(static_cast<int32_t>(i));
      }
    }
    return;
  }

  // GBDT without replacement.
  if (target >= nrow) {
    out_active_rows->resize(static_cast<size_t>(nrow));
    for (int64_t i = 0; i < nrow; ++i) {
      (*out_active_rows)[static_cast<size_t>(i)] = static_cast<int32_t>(i);
      (*out_row_mult)[static_cast<size_t>(i)] = 1;
    }
    return;
  }
  std::vector<int32_t> perm(static_cast<size_t>(nrow));
  for (int64_t i = 0; i < nrow; ++i) perm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  for (int64_t i = 0; i < target; ++i) {
    rng = Mix64(rng);
    const int64_t j = i + static_cast<int64_t>(rng % static_cast<uint64_t>(nrow - i));
    std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
  }
  out_active_rows->assign(perm.begin(), perm.begin() + target);
  std::sort(out_active_rows->begin(), out_active_rows->end());
  for (int32_t r : *out_active_rows) {
    (*out_row_mult)[static_cast<size_t>(r)] = 1;
  }
}

// Sample active feature indices across [0 .. num_num + num_set - 1].
inline void SampleTreeFeatures(int32_t num_num,
                               int32_t num_set,
                               double colsample_fraction,
                               uint64_t seed_key,
                               std::vector<int32_t>* out_active_num,
                               std::vector<int32_t>* out_active_set) {
  out_active_num->clear();
  out_active_set->clear();
  const int32_t total = num_num + num_set;
  if (total <= 0) return;
  const int32_t k = std::max<int32_t>(
      1, std::min<int32_t>(total, static_cast<int32_t>(std::llround(colsample_fraction * static_cast<double>(total)))));
  std::vector<int32_t> idx(static_cast<size_t>(total));
  for (int32_t i = 0; i < total; ++i) idx[static_cast<size_t>(i)] = i;
  if (k < total) {
    uint64_t rng = Mix64(seed_key);
    for (int32_t i = 0; i < k; ++i) {
      rng = Mix64(rng);
      const int32_t j = i + static_cast<int32_t>(rng % static_cast<uint64_t>(total - i));
      std::swap(idx[static_cast<size_t>(i)], idx[static_cast<size_t>(j)]);
    }
    idx.resize(static_cast<size_t>(k));
    std::sort(idx.begin(), idx.end());
  }
  for (int32_t f : idx) {
    if (f < num_num) out_active_num->push_back(f);
    else out_active_set->push_back(f - num_num);
  }
}

struct SplitCandidate {
  bool valid = false;
  uint8_t split_type = 0;   // 1=numerical, 2=catset
  uint8_t default_left = 1;
  int32_t feature_idx = -1;
  int32_t num_bin_threshold = -1;
  double threshold = 0.0;
  double gain = kCatSetMinGain;
  int64_t gain_key = std::numeric_limits<int64_t>::min();
  std::vector<int32_t> selected_tokens;  // non-empty for catset split
};

inline bool IsBetterSplit(const SplitCandidate& cand, const SplitCandidate& cur) {
  if (!cand.valid) return false;
  if (!cur.valid) return true;
  if (cand.gain_key != cur.gain_key) return cand.gain_key > cur.gain_key;
  if (cand.split_type != cur.split_type) return cand.split_type < cur.split_type;
  if (cand.feature_idx != cur.feature_idx) return cand.feature_idx < cur.feature_idx;
  if (cand.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical)) {
    if (cand.num_bin_threshold != cur.num_bin_threshold) {
      return cand.num_bin_threshold < cur.num_bin_threshold;
    }
    return cand.default_left > cur.default_left;
  }
  return cand.selected_tokens.size() < cur.selected_tokens.size();
}

// Evaluate best numerical split from a 256-bin + NaN-bin (bin == n_bins) int64 histogram.
// Also evaluates a missing-vs-present split (bin <= n_bins - 1, default_left = 0) when NaNs exist,
// so features with one distinct finite value plus NaNs can still split on missingness.
inline void EvaluateNumHistogramBestSplit(int32_t feature_idx,
                                          int32_t n_bins,
                                          const std::vector<double>& bin_edges,
                                          const int64_t* hist_qg,
                                          const int64_t* hist_qh,
                                          const int64_t* hist_cnt,
                                          double inv_scale_g,
                                          double inv_scale_h,
                                          double node_g,
                                          double node_h,
                                          int64_t node_cnt,
                                          double parent_gain,
                                          const CatSetConfig& cfg,
                                          SplitCandidate* best) {
  if (n_bins < 1) return;
  const double nan_g = static_cast<double>(hist_qg[n_bins]) * inv_scale_g;
  const double nan_h = static_cast<double>(hist_qh[n_bins]) * inv_scale_h;
  const int64_t nan_c = hist_cnt[n_bins];
  if (n_bins < 2 && nan_c == 0) return;

  // Sweep 1: NaNs go left (default_left = 1); Sweep 2: NaNs go right (default_left = 0) if nan_c > 0.
  const int num_sweeps = (nan_c > 0) ? 2 : 1;
  for (int sw = 0; sw < num_sweeps; ++sw) {
    const uint8_t def_left = (sw == 0) ? 1u : 0u;
    double lg = (def_left != 0u) ? nan_g : 0.0;
    double lh = (def_left != 0u) ? nan_h : 0.0;
    int64_t lc = (def_left != 0u) ? nan_c : 0;

    // When def_left == 0 and nan_c > 0, also allow b == n_bins - 1 (all finite left, NaN right).
    const int32_t max_b = (def_left == 0u && nan_c > 0) ? n_bins : (n_bins - 1);
    for (int32_t b = 0; b < max_b; ++b) {
      lg += static_cast<double>(hist_qg[b]) * inv_scale_g;
      lh += static_cast<double>(hist_qh[b]) * inv_scale_h;
      lc += hist_cnt[b];
      const int64_t rc = node_cnt - lc;
      const double rh = node_h - lh;
      if (lc < cfg.min_samples_leaf || rc < cfg.min_samples_leaf ||
          lh < cfg.min_sum_hessian_leaf || rh < cfg.min_sum_hessian_leaf) {
        continue;
      }
      const double rg = node_g - lg;
      const double gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2) +
                          LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2) - parent_gain;
      if (gain > cfg.min_gain_to_split && std::isfinite(gain)) {
        SplitCandidate cand;
        cand.valid = true;
        cand.split_type = static_cast<uint8_t>(CatSetSplitType::kNumerical);
        cand.default_left = def_left;
        cand.feature_idx = feature_idx;
        cand.num_bin_threshold = b;
        cand.threshold = (b < static_cast<int32_t>(bin_edges.size()))
                             ? bin_edges[static_cast<size_t>(b)]
                             : std::numeric_limits<double>::max();
        cand.gain = gain;
        cand.gain_key = QuantizeScoreKey(gain);
        if (IsBetterSplit(cand, *best)) *best = std::move(cand);
      }
    }
  }
}

// Rank candidate tokens by Fisher score -G[v]/(H[v]+l2) descending (arXiv:2009.09991).
// Populates ordered_desc (length K) and rank_desc (length V, value K for excluded tokens).
inline int32_t RankCandidateTokens(int32_t vocab_size,
                                   const int64_t* tok_qg,
                                   const int64_t* tok_qh,
                                   const int64_t* tok_cnt,
                                   double inv_scale_g,
                                   double inv_scale_h,
                                   int64_t node_cnt,
                                   const CatSetConfig& cfg,
                                   uint64_t seed_key,
                                   std::vector<int32_t>* ordered_desc,
                                   std::vector<int32_t>* rank_desc) {
  ordered_desc->clear();
  const int64_t min_cnt = std::max<int64_t>(
      static_cast<int64_t>(cfg.min_token_count),
      static_cast<int64_t>(std::ceil(cfg.min_item_frequency * static_cast<double>(node_cnt))));

  struct TokScore {
    int64_t score_key;
    int32_t tok;
  };
  std::vector<TokScore> active;
  uint64_t rng = Mix64(seed_key);
  const bool sample_items = (cfg.item_sampling_ratio < 1.0 - 1e-12);

  for (int32_t v = 0; v < vocab_size; ++v) {
    if (tok_cnt[v] < min_cnt) continue;
    if (sample_items && RandUniform(&rng) >= cfg.item_sampling_ratio) continue;
    const double tg = static_cast<double>(tok_qg[v]) * inv_scale_g;
    const double th = static_cast<double>(tok_qh[v]) * inv_scale_h;
    const double score = -tg / (th + cfg.lambda_l2 + kCatSetEps);
    active.push_back(TokScore{QuantizeScoreKey(score), v});
  }

  const int32_t K = static_cast<int32_t>(active.size());
  rank_desc->assign(static_cast<size_t>(vocab_size), K);
  if (K == 0) return 0;

  // Deterministic descending sort by quantized score, tie-break ascending token ID.
  std::sort(active.begin(), active.end(), [](const TokScore& a, const TokScore& b) {
    if (a.score_key != b.score_key) return a.score_key > b.score_key;
    return a.tok < b.tok;
  });

  ordered_desc->resize(static_cast<size_t>(K));
  for (int32_t r = 0; r < K; ++r) {
    const int32_t tok = active[static_cast<size_t>(r)].tok;
    (*ordered_desc)[static_cast<size_t>(r)] = tok;
    (*rank_desc)[static_cast<size_t>(tok)] = r;
  }
  return K;
}

// Evaluate all 2K nested prefix masks from the min-rank (desc) and max-rank (asc) 1D histograms
// in O(K) time (arXiv:2009.09991).
inline void EvaluateCatSetRankHistograms(int32_t set_feature_idx,
                                         int32_t K,
                                         const std::vector<int32_t>& ordered_desc,
                                         const int64_t* desc_qg,
                                         const int64_t* desc_qh,
                                         const int64_t* desc_cnt,
                                         const int64_t* asc_qg,
                                         const int64_t* asc_qh,
                                         const int64_t* asc_cnt,
                                         double inv_scale_g,
                                         double inv_scale_h,
                                         double node_g,
                                         double node_h,
                                         int64_t node_cnt,
                                         double parent_gain,
                                         const CatSetConfig& cfg,
                                         SplitCandidate* best) {
  if (K <= 0) return;
  const int32_t max_k = (cfg.max_selected_items > 0)
                            ? std::min<int32_t>(K, cfg.max_selected_items)
                            : K;

  for (int dir = 0; dir < 2; ++dir) {
    const int64_t* h_qg = (dir == 0) ? desc_qg : asc_qg;
    const int64_t* h_qh = (dir == 0) ? desc_qh : asc_qh;
    const int64_t* h_cnt = (dir == 0) ? desc_cnt : asc_cnt;

    double rg = 0.0;
    double rh = 0.0;
    int64_t rc = 0;
    int32_t best_k = -1;
    double best_dir_gain = kCatSetMinGain;
    int64_t best_dir_key = std::numeric_limits<int64_t>::min();

    for (int32_t k = 0; k < max_k; ++k) {
      rg += static_cast<double>(h_qg[k]) * inv_scale_g;
      rh += static_cast<double>(h_qh[k]) * inv_scale_h;
      rc += h_cnt[k];
      const int64_t lc = node_cnt - rc;
      const double lh = node_h - rh;
      if (lc < cfg.min_samples_leaf || rc < cfg.min_samples_leaf ||
          lh < cfg.min_sum_hessian_leaf || rh < cfg.min_sum_hessian_leaf) {
        continue;
      }
      const double lg = node_g - rg;
      const double gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2) +
                          LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2) - parent_gain;
      if (gain > cfg.min_gain_to_split && std::isfinite(gain)) {
        const int64_t gk = QuantizeScoreKey(gain);
        if (gk > best_dir_key) {
          best_dir_key = gk;
          best_dir_gain = gain;
          best_k = k;
        }
      }
    }

    if (best_k >= 0) {
      SplitCandidate cand;
      cand.valid = true;
      cand.split_type = static_cast<uint8_t>(CatSetSplitType::kCatSet);
      cand.default_left = 1;
      cand.feature_idx = set_feature_idx;
      cand.gain = best_dir_gain;
      cand.gain_key = best_dir_key;
      cand.selected_tokens.reserve(static_cast<size_t>(best_k + 1));
      if (dir == 0) {
        for (int32_t i = 0; i <= best_k; ++i) {
          cand.selected_tokens.push_back(ordered_desc[static_cast<size_t>(i)]);
        }
      } else {
        for (int32_t i = 0; i <= best_k; ++i) {
          cand.selected_tokens.push_back(ordered_desc[static_cast<size_t>(K - 1 - i)]);
        }
      }
      if (IsBetterSplit(cand, *best)) *best = std::move(cand);
    }
  }
}

inline void ComputeBaseScoresAndInitPreds(const double* label,
                                          const std::vector<double>& weights,
                                          int64_t nrow,
                                          const CatSetConfig& cfg,
                                          std::vector<double>* base_scores,
                                          std::vector<double>* raw_preds) {
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  base_scores->assign(static_cast<size_t>(n_out), 0.0);
  raw_preds->assign(static_cast<size_t>(nrow) * static_cast<size_t>(n_out), 0.0);

  double w_sum = 0.0;
  for (int64_t i = 0; i < nrow; ++i) w_sum += weights[static_cast<size_t>(i)];
  if (!(w_sum > 0.0)) return;

  if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF)) {
    // Center RF targets around the weighted prior mean / class prevalence so L2 leaf
    // regularization shrinks leaves toward the prior rather than toward zero.
    if (cfg.objective == static_cast<int32_t>(CatSetObjective::kRegression) ||
        cfg.objective == static_cast<int32_t>(CatSetObjective::kBinary)) {
      double wy = 0.0;
      for (int64_t i = 0; i < nrow; ++i) wy += weights[static_cast<size_t>(i)] * label[i];
      (*base_scores)[0] = wy / w_sum;
    } else {
      std::vector<double> wc(static_cast<size_t>(n_out), 0.0);
      for (int64_t i = 0; i < nrow; ++i) {
        const int32_t c = static_cast<int32_t>(label[i]);
        if (c >= 0 && c < n_out) wc[static_cast<size_t>(c)] += weights[static_cast<size_t>(i)];
      }
      for (int32_t k = 0; k < n_out; ++k) {
        (*base_scores)[static_cast<size_t>(k)] = wc[static_cast<size_t>(k)] / w_sum;
      }
    }
    return;
  }

  if (cfg.objective == static_cast<int32_t>(CatSetObjective::kRegression)) {
    double wy = 0.0;
    for (int64_t i = 0; i < nrow; ++i) wy += weights[static_cast<size_t>(i)] * label[i];
    (*base_scores)[0] = wy / w_sum;
  } else if (cfg.objective == static_cast<int32_t>(CatSetObjective::kBinary)) {
    double wp = 0.0;
    for (int64_t i = 0; i < nrow; ++i) wp += weights[static_cast<size_t>(i)] * label[i];
    const double p = std::max<double>(1e-7, std::min<double>(1.0 - 1e-7, wp / w_sum));
    (*base_scores)[0] = std::log(p / (1.0 - p));
  } else {
    std::vector<double> wc(static_cast<size_t>(n_out), 0.0);
    for (int64_t i = 0; i < nrow; ++i) {
      const int32_t c = static_cast<int32_t>(label[i]);
      if (c >= 0 && c < n_out) wc[static_cast<size_t>(c)] += weights[static_cast<size_t>(i)];
    }
    for (int32_t k = 0; k < n_out; ++k) {
      const double pk = std::max<double>(1e-7, wc[static_cast<size_t>(k)] / w_sum);
      (*base_scores)[static_cast<size_t>(k)] = std::log(pk);
    }
    // Center log-priors for numerical cleanliness.
    double mean_b = 0.0;
    for (int32_t k = 0; k < n_out; ++k) mean_b += (*base_scores)[static_cast<size_t>(k)];
    mean_b /= static_cast<double>(n_out);
    for (int32_t k = 0; k < n_out; ++k) (*base_scores)[static_cast<size_t>(k)] -= mean_b;
  }

  for (int64_t i = 0; i < nrow; ++i) {
    for (int32_t k = 0; k < n_out; ++k) {
      (*raw_preds)[static_cast<size_t>(i) * static_cast<size_t>(n_out) + static_cast<size_t>(k)] =
          (*base_scores)[static_cast<size_t>(k)];
    }
  }
}

// Compute per-class gradients and hessians for all classes in O(nrow * num_class) per round.
inline void ComputeRoundGradHess(const double* label,
                                 const std::vector<double>& weights,
                                 const std::vector<double>& base_scores,
                                 const std::vector<double>& raw_preds,
                                 int64_t nrow,
                                 const CatSetConfig& cfg,
                                 std::vector<std::vector<double>>* round_grads,
                                 std::vector<std::vector<double>>* round_hess) {
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  round_grads->resize(static_cast<size_t>(n_out));
  round_hess->resize(static_cast<size_t>(n_out));
  for (int32_t k = 0; k < n_out; ++k) {
    (*round_grads)[static_cast<size_t>(k)].resize(static_cast<size_t>(nrow));
    (*round_hess)[static_cast<size_t>(k)].resize(static_cast<size_t>(nrow));
  }

  if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF)) {
    for (int32_t k = 0; k < n_out; ++k) {
      const double bk = (k < static_cast<int32_t>(base_scores.size())) ? base_scores[static_cast<size_t>(k)] : 0.0;
      auto& g_dst = (*round_grads)[static_cast<size_t>(k)];
      auto& h_dst = (*round_hess)[static_cast<size_t>(k)];
      for (int64_t i = 0; i < nrow; ++i) {
        const double w = weights[static_cast<size_t>(i)];
        double y_val = label[i];
        if (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass)) {
          y_val = (static_cast<int32_t>(label[i]) == k) ? 1.0 : 0.0;
        }
        g_dst[static_cast<size_t>(i)] = -w * (y_val - bk);
        h_dst[static_cast<size_t>(i)] = w;
      }
    }
    return;
  }

  if (cfg.objective == static_cast<int32_t>(CatSetObjective::kRegression)) {
    auto& g0 = (*round_grads)[0];
    auto& h0 = (*round_hess)[0];
    for (int64_t i = 0; i < nrow; ++i) {
      const double w = weights[static_cast<size_t>(i)];
      g0[static_cast<size_t>(i)] = w * (raw_preds[static_cast<size_t>(i)] - label[i]);
      h0[static_cast<size_t>(i)] = w;
    }
  } else if (cfg.objective == static_cast<int32_t>(CatSetObjective::kBinary)) {
    auto& g0 = (*round_grads)[0];
    auto& h0 = (*round_hess)[0];
    for (int64_t i = 0; i < nrow; ++i) {
      const double w = weights[static_cast<size_t>(i)];
      const double f = raw_preds[static_cast<size_t>(i)];
      const double p = (f >= 0.0) ? (1.0 / (1.0 + std::exp(-f)))
                                  : (std::exp(f) / (1.0 + std::exp(f)));
      g0[static_cast<size_t>(i)] = w * (p - label[i]);
      h0[static_cast<size_t>(i)] = w * std::max<double>(1e-12, p * (1.0 - p));
    }
  } else {
    const double factor = static_cast<double>(n_out) / static_cast<double>(n_out - 1);
    std::vector<double> exp_buf(static_cast<size_t>(n_out));
    for (int64_t i = 0; i < nrow; ++i) {
      const double w = weights[static_cast<size_t>(i)];
      const double* row_f = raw_preds.data() + static_cast<size_t>(i) * static_cast<size_t>(n_out);
      double max_f = row_f[0];
      for (int32_t k = 1; k < n_out; ++k) {
        if (row_f[k] > max_f) max_f = row_f[k];
      }
      double sum_exp = 0.0;
      for (int32_t k = 0; k < n_out; ++k) {
        const double e = std::exp(row_f[k] - max_f);
        exp_buf[static_cast<size_t>(k)] = e;
        sum_exp += e;
      }
      const double inv_sum = 1.0 / sum_exp;
      const int32_t yi = static_cast<int32_t>(label[i]);
      for (int32_t k = 0; k < n_out; ++k) {
        const double pk = exp_buf[static_cast<size_t>(k)] * inv_sum;
        const double yk = (yi == k) ? 1.0 : 0.0;
        (*round_grads)[static_cast<size_t>(k)][static_cast<size_t>(i)] = w * (pk - yk);
        (*round_hess)[static_cast<size_t>(k)][static_cast<size_t>(i)] =
            w * std::max<double>(1e-12, factor * pk * (1.0 - pk));
      }
    }
  }
}

inline void AppendBitsetMask(const std::vector<int32_t>& tokens,
                             int32_t vocab_size,
                             std::vector<uint64_t>* mask_words,
                             int32_t* out_offset,
                             int32_t* out_word_count) {
  int32_t max_tok = -1;
  for (int32_t t : tokens) {
    if (t >= 0 && t < vocab_size && t > max_tok) max_tok = t;
  }
  const int32_t n_words = (max_tok >= 0) ? ((max_tok >> 6) + 1) : 0;
  *out_offset = static_cast<int32_t>(mask_words->size());
  *out_word_count = n_words;
  mask_words->resize(mask_words->size() + static_cast<size_t>(n_words), 0ULL);
  uint64_t* dst = mask_words->data() + *out_offset;
  for (int32_t t : tokens) {
    if (t >= 0 && t < vocab_size) {
      dst[t >> 6] |= (1ULL << (t & 63));
    }
  }
}

inline double TraverseTreeSingleRow(const CatSetTree& tree,
                                    const float* num_row,
                                    int32_t num_num,
                                    const CatSetColumnView* set_cols,
                                    int64_t row_idx) {
  int32_t cur = 0;
  const int32_t n_nodes = static_cast<int32_t>(tree.nodes.size());
  while (cur >= 0 && cur < n_nodes) {
    const CatSetNode& node = tree.nodes[static_cast<size_t>(cur)];
    if (node.split_type == static_cast<uint8_t>(CatSetSplitType::kLeaf) || node.left_child < 0) {
      return node.value;
    }
    bool go_left = true;
    if (node.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical)) {
      const float v = (node.feature_idx >= 0 && node.feature_idx < num_num)
                          ? num_row[node.feature_idx]
                          : std::numeric_limits<float>::quiet_NaN();
      if (std::isnan(v)) {
        go_left = (node.default_left != 0u);
      } else {
        go_left = (static_cast<double>(v) <= node.threshold);
      }
    } else {
      // Categorical-set intersection: S_i \cap M != \emptyset -> right, disjoint -> left.
      const CatSetColumnView& col = set_cols[node.feature_idx];
      const int64_t beg = col.offsets[row_idx];
      const int64_t end = col.offsets[row_idx + 1];
      const uint64_t* words = tree.mask_words.data() + node.mask_word_offset;
      const int64_t max_tok = static_cast<int64_t>(node.mask_word_count) * 64LL;
      bool intersects = false;
      for (int64_t p = beg; p < end; ++p) {
        const int32_t tok = col.tokens[p];
        if (tok >= 0 && static_cast<int64_t>(tok) < max_tok) {
          if (((words[tok >> 6] >> (tok & 63)) & 1ULL) != 0ULL) {
            intersects = true;
            break;
          }
        }
      }
      go_left = !intersects;
    }
    cur = go_left ? node.left_child : node.right_child;
  }
  return 0.0;
}

inline void FinalizePredictionsInPlace(const CatSetForestModel& model,
                                       int64_t nrow,
                                       int32_t raw_score,
                                       double* preds) {
  const int32_t obj = model.config.objective;
  const int32_t btype = model.config.boosting_type;
  const int32_t n_out = (obj == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;
  if (btype == static_cast<int32_t>(CatSetBoostingType::kRF)) {
    if (obj == static_cast<int32_t>(CatSetObjective::kBinary) && raw_score == 0) {
      for (int64_t i = 0; i < nrow; ++i) {
        preds[i] = std::max<double>(0.0, std::min<double>(1.0, preds[i]));
      }
    } else if (obj == static_cast<int32_t>(CatSetObjective::kMulticlass) && raw_score == 0) {
      for (int64_t i = 0; i < nrow; ++i) {
        double* row = preds + static_cast<size_t>(i) * static_cast<size_t>(n_out);
        double s = 0.0;
        for (int32_t k = 0; k < n_out; ++k) {
          row[k] = std::max<double>(0.0, row[k]);
          s += row[k];
        }
        if (s > 0.0) {
          const double inv_s = 1.0 / s;
          for (int32_t k = 0; k < n_out; ++k) row[k] *= inv_s;
        } else {
          const double u = 1.0 / static_cast<double>(n_out);
          for (int32_t k = 0; k < n_out; ++k) row[k] = u;
        }
      }
    }
    return;
  }

  if (raw_score != 0 || obj == static_cast<int32_t>(CatSetObjective::kRegression)) return;

  if (obj == static_cast<int32_t>(CatSetObjective::kBinary)) {
    for (int64_t i = 0; i < nrow; ++i) {
      const double f = preds[i];
      preds[i] = (f >= 0.0) ? (1.0 / (1.0 + std::exp(-f)))
                            : (std::exp(f) / (1.0 + std::exp(f)));
    }
  } else {
    for (int64_t i = 0; i < nrow; ++i) {
      double* row = preds + static_cast<size_t>(i) * static_cast<size_t>(n_out);
      double max_f = row[0];
      for (int32_t k = 1; k < n_out; ++k) {
        if (row[k] > max_f) max_f = row[k];
      }
      double sum_e = 0.0;
      for (int32_t k = 0; k < n_out; ++k) {
        row[k] = std::exp(row[k] - max_f);
        sum_e += row[k];
      }
      const double inv_s = 1.0 / sum_e;
      for (int32_t k = 0; k < n_out; ++k) row[k] *= inv_s;
    }
  }
}

}  // namespace CatSetInternal
}  // namespace Falcata

#endif  // FALCATA_SRC_CATSET_CATSET_INTERNAL_HPP_
