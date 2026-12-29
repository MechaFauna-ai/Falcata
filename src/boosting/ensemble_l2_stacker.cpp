/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "ensemble_l2_stacker.hpp"

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../io/cv_folds.hpp"
#include "composite_boosting.hpp"

namespace Falcata {

namespace {

inline int ResolveL2Threads(int num_threads) {
  int max_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0 && max_threads > max_cap) {
    max_threads = max_cap;
  }
  return std::max(1, max_threads);
}

inline int64_t RoundHalfToEven(double x) {
  return static_cast<int64_t>(std::nearbyint(x));
}

template <typename OutT, typename RawT>
void BuildL2MatrixTyped(const double* fam_margins,
                        int64_t n_rows,
                        int n_families,
                        const double* weights,
                        double intercept,
                        double sig_scale,
                        const double* z_l1_override,
                        const void* raw_cols,
                        int n_raw_cols_total,
                        const int32_t* top_col_indices,
                        int n_top_cols,
                        int num_threads,
                        void* out_l2,
                        double* out_z_l1) {
  const auto* raw_typed = static_cast<const RawT*>(raw_cols);
  auto* out_typed = static_cast<OutT*>(out_l2);
  const size_t fam_stride = static_cast<size_t>(n_families);
  const size_t raw_stride = static_cast<size_t>(n_raw_cols_total);
  const size_t out_width = static_cast<size_t>(5) + static_cast<size_t>(n_families) + static_cast<size_t>(n_top_cols);
  [[maybe_unused]] const int threads = (n_rows >= 1024) ? ResolveL2Threads(num_threads) : 1;

  #pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t r = 0; r < n_rows; ++r) {
    const double* fam_row = fam_margins + static_cast<size_t>(r) * fam_stride;
    const RawT* raw_row = (n_top_cols > 0) ? (raw_typed + static_cast<size_t>(r) * raw_stride) : nullptr;
    OutT* out_row = out_typed + static_cast<size_t>(r) * out_width;
    const double z_ovr = (z_l1_override != nullptr) ? z_l1_override[r] : 0.0;
    const double z_l1 = CompositeBoosting::ComputeL2RowCore<OutT, RawT>(
        fam_row, weights, n_families, intercept, sig_scale, z_ovr,
        raw_row, top_col_indices, n_top_cols, out_row);
    if (out_z_l1 != nullptr) {
      out_z_l1[r] = z_l1;
    }
  }
}

}  // namespace

void EnsembleBuildL2Matrix(const double* fam_margins,
                           int64_t n_rows,
                           int n_families,
                           const double* weights,
                           double intercept,
                           double sig_scale,
                           const double* z_l1_override,
                           const void* raw_cols,
                           int raw_dtype,
                           int n_raw_cols_total,
                           const int32_t* top_col_indices,
                           int n_top_cols,
                           int num_threads,
                           void* out_l2,
                           int out_dtype,
                           double* out_z_l1) {
  if (n_rows < 0) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: n_rows (%" PRId64 ") must be >= 0", n_rows);
  }
  if (n_families <= 0) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: n_families (%d) must be > 0", n_families);
  }
  if (n_top_cols < 0) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: n_top_cols (%d) must be >= 0", n_top_cols);
  }
  if (n_raw_cols_total < 0) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: n_raw_cols_total (%d) must be >= 0", n_raw_cols_total);
  }
  if (!std::isfinite(sig_scale) || !(sig_scale > 0.0)) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: sig_scale (%g) must be finite and > 0", sig_scale);
  }
  if (weights != nullptr && z_l1_override != nullptr) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: pass either weights or z_l1_override, not both");
  }
  if (n_rows > 0 && weights == nullptr && z_l1_override == nullptr) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: one of weights or z_l1_override must be non-NULL when n_rows > 0");
  }
  if (weights != nullptr) {
    if (!std::isfinite(intercept)) {
      Log::Fatal("FLC_EnsembleBuildL2Matrix: intercept must be finite");
    }
    for (int j = 0; j < n_families; ++j) {
      if (!std::isfinite(weights[j])) {
        Log::Fatal("FLC_EnsembleBuildL2Matrix: weights[%d] must be finite", j);
      }
    }
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_EnsembleBuildL2Matrix: unsupported out_dtype %d (expected FLOAT32=%d or FLOAT64=%d)",
               out_dtype, C_API_DTYPE_FLOAT32, C_API_DTYPE_FLOAT64);
  }
  if (n_top_cols > 0) {
    if (raw_dtype != C_API_DTYPE_FLOAT32 && raw_dtype != C_API_DTYPE_FLOAT64) {
      Log::Fatal("FLC_EnsembleBuildL2Matrix: unsupported raw_dtype %d (expected FLOAT32=%d or FLOAT64=%d)",
                 raw_dtype, C_API_DTYPE_FLOAT32, C_API_DTYPE_FLOAT64);
    }
    if (top_col_indices != nullptr) {
      if (n_raw_cols_total <= 0) {
        Log::Fatal("FLC_EnsembleBuildL2Matrix: n_raw_cols_total (%d) must be > 0 when n_top_cols > 0",
                   n_raw_cols_total);
      }
      for (int i = 0; i < n_top_cols; ++i) {
        const int32_t c = top_col_indices[i];
        if (c < 0 || c >= n_raw_cols_total) {
          Log::Fatal("FLC_EnsembleBuildL2Matrix: top_col_indices[%d]=%d out of range [0, %d)",
                     i, c, n_raw_cols_total);
        }
      }
    } else if (n_raw_cols_total < n_top_cols) {
      Log::Fatal("FLC_EnsembleBuildL2Matrix: n_raw_cols_total (%d) must be >= n_top_cols (%d) when top_col_indices is NULL",
                 n_raw_cols_total, n_top_cols);
    }
  }
  if (n_rows == 0) {
    return;
  }
  CHECK_NOTNULL(fam_margins);
  CHECK_NOTNULL(out_l2);
  if (n_top_cols > 0) {
    CHECK_NOTNULL(raw_cols);
  }
  const int effective_raw_dtype = (n_top_cols > 0) ? raw_dtype : C_API_DTYPE_FLOAT32;
  if (out_dtype == C_API_DTYPE_FLOAT32) {
    if (effective_raw_dtype == C_API_DTYPE_FLOAT32) {
      BuildL2MatrixTyped<float, float>(
          fam_margins, n_rows, n_families, weights, intercept, sig_scale, z_l1_override,
          raw_cols, n_raw_cols_total, top_col_indices, n_top_cols, num_threads, out_l2, out_z_l1);
    } else {
      BuildL2MatrixTyped<float, double>(
          fam_margins, n_rows, n_families, weights, intercept, sig_scale, z_l1_override,
          raw_cols, n_raw_cols_total, top_col_indices, n_top_cols, num_threads, out_l2, out_z_l1);
    }
  } else {
    if (effective_raw_dtype == C_API_DTYPE_FLOAT32) {
      BuildL2MatrixTyped<double, float>(
          fam_margins, n_rows, n_families, weights, intercept, sig_scale, z_l1_override,
          raw_cols, n_raw_cols_total, top_col_indices, n_top_cols, num_threads, out_l2, out_z_l1);
    } else {
      BuildL2MatrixTyped<double, double>(
          fam_margins, n_rows, n_families, weights, intercept, sig_scale, z_l1_override,
          raw_cols, n_raw_cols_total, top_col_indices, n_top_cols, num_threads, out_l2, out_z_l1);
    }
  }
}

void EnsembleSelectTopRawColsByGain(const std::vector<std::vector<double>>& booster_gains,
                                    int num_raw_features,
                                    const int32_t* exclude_cols,
                                    int num_exclude_cols,
                                    int max_cols,
                                    int32_t* out_cols,
                                    int32_t* out_num_cols) {
  CHECK_NOTNULL(out_num_cols);
  *out_num_cols = 0;
  if (num_raw_features < 0) {
    Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: num_raw_features (%d) must be >= 0", num_raw_features);
  }
  if (num_exclude_cols < 0) {
    Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: num_exclude_cols (%d) must be >= 0", num_exclude_cols);
  }
  if (max_cols < 0) {
    Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: max_cols (%d) must be >= 0", max_cols);
  }
  if (num_exclude_cols > 0) {
    CHECK_NOTNULL(exclude_cols);
    for (int i = 0; i < num_exclude_cols; ++i) {
      if (exclude_cols[i] < 0) {
        Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: exclude_cols[%d]=%d must be >= 0", i, exclude_cols[i]);
      }
    }
  }
  if (booster_gains.empty() || num_raw_features == 0 || max_cols == 0) {
    return;
  }
  CHECK_NOTNULL(out_cols);

  const size_t raw_cap = static_cast<size_t>(num_raw_features);
  std::vector<double> total_gains(raw_cap, 0.0);
  size_t max_imp_len = 0;
  for (const auto& imp : booster_gains) {
    if (imp.size() > max_imp_len) {
      max_imp_len = imp.size();
    }
    const size_t n_copy = std::min(raw_cap, imp.size());
    for (size_t c = 0; c < n_copy; ++c) {
      const double g = imp[c];
      if (!std::isnan(g)) {
        total_gains[c] += g;
      }
    }
  }

  const size_t eff_raw = std::min(raw_cap, max_imp_len);
  if (eff_raw == 0) {
    return;
  }
  std::vector<uint8_t> is_excluded(eff_raw, 0);
  for (int i = 0; i < num_exclude_cols; ++i) {
    const size_t c = static_cast<size_t>(exclude_cols[i]);
    if (c < eff_raw) {
      is_excluded[c] = 1;
    }
  }

  std::vector<int32_t> candidates;
  candidates.reserve(eff_raw);
  for (size_t c = 0; c < eff_raw; ++c) {
    if (!is_excluded[c]) {
      candidates.push_back(static_cast<int32_t>(c));
    }
  }
  if (candidates.empty()) {
    return;
  }

  std::sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
    const double ga = total_gains[static_cast<size_t>(a)];
    const double gb = total_gains[static_cast<size_t>(b)];
    if (ga != gb) {
      return ga > gb;
    }
    return a < b;
  });

  const size_t n_take = std::min(candidates.size(), static_cast<size_t>(max_cols));
  for (size_t i = 0; i < n_take; ++i) {
    out_cols[i] = candidates[i];
  }
  *out_num_cols = static_cast<int32_t>(n_take);
}

void BuildNestedInnerFolds(const uint8_t* outer_fold_ids,
                           int64_t n_rows,
                           int outer_fold,
                           int inner_nfold,
                           const double* y,
                           const int64_t* group_ids,
                           int is_classification,
                           uint64_t seed,
                           uint8_t* out_inner_fids,
                           int* out_inner_nfold) {
  CHECK_NOTNULL(out_inner_nfold);
  *out_inner_nfold = 0;
  if (n_rows < 0) {
    Log::Fatal("FLC_BuildNestedInnerFolds: n_rows (%" PRId64 ") must be >= 0", n_rows);
  }
  if (outer_fold < 0 || outer_fold > 255) {
    Log::Fatal("FLC_BuildNestedInnerFolds: outer_fold (%d) must be in [0, 255]", outer_fold);
  }
  if (inner_nfold < 0 || inner_nfold == 1 || inner_nfold > 255) {
    Log::Fatal("FLC_BuildNestedInnerFolds: inner_nfold (%d) must be 0 (auto) or in [2, 255]", inner_nfold);
  }
  if (is_classification != 0 && is_classification != 1) {
    Log::Fatal("FLC_BuildNestedInnerFolds: is_classification (%d) must be 0 or 1", is_classification);
  }
  if (n_rows == 0) {
    return;
  }
  CHECK_NOTNULL(outer_fold_ids);

  const uint8_t outer_u8 = static_cast<uint8_t>(outer_fold);
  std::vector<int64_t> tr_idx;
  tr_idx.reserve(static_cast<size_t>(n_rows));
  bool seen_outer[256] = {};
  for (int64_t i = 0; i < n_rows; ++i) {
    const uint8_t f = outer_fold_ids[i];
    if (f != outer_u8) {
      tr_idx.push_back(i);
      seen_outer[f] = true;
    }
  }
  const int64_t n_tr = static_cast<int64_t>(tr_idx.size());
  if (n_tr < 2) {
    return;
  }
  CHECK_NOTNULL(out_inner_fids);

  // In auto mode (inner_nfold == 0), remap remaining outer folds to 0..(K-1) whenever >= 2
  // outer folds remain, preserving any group/time/stratified boundaries encoded in outer_fold_ids
  // without touching held-out outer rows. Explicit inner_nfold >= 2 always constructs fresh folds
  // via GroupKFold / StratifiedKFold / modulo so caller-requested splitting is honored.
  if (inner_nfold == 0) {
    std::vector<uint8_t> uniq_outer;
    uniq_outer.reserve(16);
    for (int v = 0; v < 256; ++v) {
      if (seen_outer[v]) {
        uniq_outer.push_back(static_cast<uint8_t>(v));
      }
    }
    if (uniq_outer.size() > 255) {
      Log::Fatal("FLC_BuildNestedInnerFolds: remaining unique outer fold count (%zu) exceeds 255", uniq_outer.size());
    }
    if (uniq_outer.size() >= 2) {
      uint8_t remap[256] = {};
      for (size_t r = 0; r < uniq_outer.size(); ++r) {
        remap[uniq_outer[r]] = static_cast<uint8_t>(r);
      }
      for (int64_t t = 0; t < n_tr; ++t) {
        out_inner_fids[t] = remap[outer_fold_ids[tr_idx[static_cast<size_t>(t)]]];
      }
      *out_inner_nfold = static_cast<int>(uniq_outer.size());
      return;
    }
  }

  const int target_k = (inner_nfold == 0) ? 2 : inner_nfold;
  if (n_tr < static_cast<int64_t>(target_k)) {
    return;
  }

  if (group_ids != nullptr) {
    std::vector<int64_t> tr_groups(static_cast<size_t>(n_tr));
    std::unordered_set<int64_t> uniq_g;
    uniq_g.reserve(static_cast<size_t>(std::min<int64_t>(n_tr, 1024)));
    for (int64_t t = 0; t < n_tr; ++t) {
      const int64_t g = group_ids[tr_idx[static_cast<size_t>(t)]];
      tr_groups[static_cast<size_t>(t)] = g;
      if (uniq_g.size() < static_cast<size_t>(target_k)) {
        uniq_g.insert(g);
      }
    }
    if (uniq_g.size() < static_cast<size_t>(target_k)) {
      return;
    }
    std::vector<int32_t> tmp_fids(static_cast<size_t>(n_tr));
    BuildFoldIds(n_tr, target_k, C_API_CV_FOLD_GROUP, /*shuffle=*/0, /*seed=*/0,
                 nullptr, tr_groups.data(), tmp_fids.data());
    for (int64_t t = 0; t < n_tr; ++t) {
      out_inner_fids[t] = static_cast<uint8_t>(tmp_fids[static_cast<size_t>(t)]);
    }
    *out_inner_nfold = target_k;
    return;
  }

  if (is_classification != 0 && y != nullptr) {
    std::vector<double> y_tr(static_cast<size_t>(n_tr));
    std::unordered_map<double, int64_t> class_counts;
    class_counts.reserve(16);
    bool all_discrete_int = true;
    for (int64_t t = 0; t < n_tr; ++t) {
      double v = y[tr_idx[static_cast<size_t>(t)]];
      y_tr[static_cast<size_t>(t)] = v;
      if (!std::isfinite(v) || std::trunc(v) != v) {
        all_discrete_int = false;
      } else {
        if (v == 0.0) {
          v = 0.0;
        }
        ++class_counts[v];
      }
    }
    bool can_stratify = all_discrete_int && class_counts.size() >= 2;
    if (can_stratify) {
      for (const auto& kv : class_counts) {
        if (kv.second < static_cast<int64_t>(target_k)) {
          can_stratify = false;
          break;
        }
      }
    }
    if (can_stratify) {
      std::vector<int32_t> tmp_fids(static_cast<size_t>(n_tr));
      BuildFoldIds(n_tr, target_k, C_API_CV_FOLD_STRATIFIED, /*shuffle=*/1, seed,
                   y_tr.data(), nullptr, tmp_fids.data());
      for (int64_t t = 0; t < n_tr; ++t) {
        out_inner_fids[t] = static_cast<uint8_t>(tmp_fids[static_cast<size_t>(t)]);
      }
      *out_inner_nfold = target_k;
      return;
    }
  }

  for (int64_t t = 0; t < n_tr; ++t) {
    out_inner_fids[t] = static_cast<uint8_t>(t % static_cast<int64_t>(target_k));
  }
  *out_inner_nfold = target_k;
}

void BuildL2InnerEarlyStopSplit(int64_t n_train,
                                const double* y_train,
                                const int64_t* group_ids,
                                int is_classification,
                                double valid_frac,
                                uint64_t seed,
                                uint8_t* out_is_valid,
                                int64_t* out_n_valid) {
  if (n_train < 0) {
    Log::Fatal("FLC_BuildL2InnerEarlyStopSplit: n_train (%" PRId64 ") must be >= 0", n_train);
  }
  if (is_classification != 0 && is_classification != 1) {
    Log::Fatal("FLC_BuildL2InnerEarlyStopSplit: is_classification (%d) must be 0 or 1", is_classification);
  }
  if (!std::isfinite(valid_frac) || !(valid_frac > 0.0) || !(valid_frac < 1.0)) {
    Log::Fatal("FLC_BuildL2InnerEarlyStopSplit: valid_frac (%g) must be finite and in (0, 1)", valid_frac);
  }
  if (n_train > 0) {
    CHECK_NOTNULL(out_is_valid);
    std::memset(out_is_valid, 0, static_cast<size_t>(n_train));
  }
  if (out_n_valid != nullptr) {
    *out_n_valid = 0;
  }
  if (n_train < 2) {
    return;
  }
  const bool is_cls = (is_classification != 0);
  if (is_cls) {
    CHECK_NOTNULL(y_train);
  }

  detail::FoldMT19937 rng(seed);

  if (group_ids != nullptr) {
    // Collect unique groups in sorted ascending group_id order (matching np.unique).
    std::unordered_map<int64_t, size_t> raw_to_tmp;
    raw_to_tmp.reserve(static_cast<size_t>(std::min<int64_t>(n_train, 1024)));
    std::vector<int64_t> uniq_gids;
    for (int64_t i = 0; i < n_train; ++i) {
      const int64_t g = group_ids[i];
      if (raw_to_tmp.find(g) == raw_to_tmp.end()) {
        raw_to_tmp.emplace(g, uniq_gids.size());
        uniq_gids.push_back(g);
      }
    }
    const size_t n_groups = uniq_gids.size();
    if (n_groups < 2) {
      // Never split a single group across L2 training and early stopping.
      return;
    }
    std::sort(uniq_gids.begin(), uniq_gids.end());
    std::unordered_map<int64_t, size_t> gid_to_sorted;
    gid_to_sorted.reserve(n_groups);
    for (size_t g = 0; g < n_groups; ++g) {
      gid_to_sorted.emplace(uniq_gids[g], g);
    }

    std::vector<size_t> g_inv(static_cast<size_t>(n_train));
    std::vector<int64_t> g_counts(n_groups, 0);
    std::vector<uint8_t> g_has_pos(n_groups, 0);
    std::vector<uint8_t> g_has_neg(n_groups, 0);
    for (int64_t i = 0; i < n_train; ++i) {
      const size_t gi = gid_to_sorted[group_ids[i]];
      g_inv[static_cast<size_t>(i)] = gi;
      ++g_counts[gi];
      if (is_cls) {
        if (y_train[i] > 0.5) {
          g_has_pos[gi] = 1;
        } else {
          g_has_neg[gi] = 1;
        }
      }
    }

    size_t total_pos_groups = 0;
    size_t total_neg_groups = 0;
    if (is_cls) {
      for (size_t g = 0; g < n_groups; ++g) {
        total_pos_groups += g_has_pos[g];
        total_neg_groups += g_has_neg[g];
      }
    }
    const bool need_pos = is_cls && (total_pos_groups > 0);
    const bool need_neg = is_cls && (total_neg_groups > 0);

    const int64_t target_rows = std::max<int64_t>(
        1, RoundHalfToEven(valid_frac * static_cast<double>(n_train)));
    const int64_t max_es_rows = std::max<int64_t>(1, n_train / 2);

    std::vector<size_t> g_order(n_groups);
    std::iota(g_order.begin(), g_order.end(), size_t{0});
    detail::ShuffleInPlace(&g_order, &rng);

    std::vector<uint8_t> chosen(n_groups, 0);
    size_t chosen_count = 0;
    size_t chosen_pos = 0;
    size_t chosen_neg = 0;
    int64_t es_rows = 0;

    const auto fit_keeps_classes = [&](size_t gi) -> bool {
      if (chosen_count + 1 >= n_groups) {
        return false;
      }
      if (!is_cls) {
        return true;
      }
      if (need_pos && (chosen_pos + g_has_pos[gi]) >= total_pos_groups) {
        return false;
      }
      if (need_neg && (chosen_neg + g_has_neg[gi]) >= total_neg_groups) {
        return false;
      }
      return true;
    };

    const auto add_group = [&](size_t gi) {
      chosen[gi] = 1;
      ++chosen_count;
      chosen_pos += g_has_pos[gi];
      chosen_neg += g_has_neg[gi];
      es_rows += g_counts[gi];
    };

    if (is_cls) {
      for (size_t gi : g_order) {
        if (!g_has_pos[gi] || chosen[gi]) continue;
        if (es_rows + g_counts[gi] > max_es_rows) continue;
        if (fit_keeps_classes(gi)) {
          add_group(gi);
          break;
        }
      }
      for (size_t gi : g_order) {
        if (!g_has_neg[gi] || chosen[gi]) continue;
        if (es_rows + g_counts[gi] > max_es_rows) continue;
        if (fit_keeps_classes(gi)) {
          add_group(gi);
          break;
        }
      }
    }

    for (size_t gi : g_order) {
      if (chosen[gi]) continue;
      if (es_rows >= target_rows && chosen_count > 0) break;
      if (es_rows + g_counts[gi] > max_es_rows) continue;
      if (fit_keeps_classes(gi)) {
        add_group(gi);
      }
    }

    if (chosen_count == 0) {
      std::vector<size_t> by_size(n_groups);
      std::iota(by_size.begin(), by_size.end(), size_t{0});
      std::stable_sort(by_size.begin(), by_size.end(),
                       [&](size_t a, size_t b) { return g_counts[a] < g_counts[b]; });
      size_t pick = by_size[0];
      for (size_t gi : by_size) {
        if (fit_keeps_classes(gi)) {
          pick = gi;
          break;
        }
      }
      add_group(pick);
    }

    int64_t n_valid = 0;
    for (int64_t i = 0; i < n_train; ++i) {
      if (chosen[g_inv[static_cast<size_t>(i)]]) {
        out_is_valid[i] = 1;
        ++n_valid;
      }
    }
    if (out_n_valid != nullptr) {
      *out_n_valid = n_valid;
    }
    return;
  }

  if (is_cls) {
    std::vector<int64_t> pos_idx;
    std::vector<int64_t> neg_idx;
    pos_idx.reserve(static_cast<size_t>(n_train));
    neg_idx.reserve(static_cast<size_t>(n_train));
    for (int64_t i = 0; i < n_train; ++i) {
      if (y_train[i] > 0.5) {
        pos_idx.push_back(i);
      } else {
        neg_idx.push_back(i);
      }
    }
    detail::ShuffleInPlace(&pos_idx, &rng);
    detail::ShuffleInPlace(&neg_idx, &rng);
    const int64_t n_pos = static_cast<int64_t>(pos_idx.size());
    const int64_t n_neg = static_cast<int64_t>(neg_idx.size());
    const int64_t n_pos_es = (n_pos >= 2)
        ? std::min<int64_t>(n_pos - 1, std::max<int64_t>(1, static_cast<int64_t>(valid_frac * static_cast<double>(n_pos))))
        : 0;
    const int64_t n_neg_es = (n_neg >= 2)
        ? std::min<int64_t>(n_neg - 1, std::max<int64_t>(1, static_cast<int64_t>(valid_frac * static_cast<double>(n_neg))))
        : 0;
    const int64_t total_es = n_pos_es + n_neg_es;
    if (total_es > 0 && total_es < n_train) {
      for (int64_t i = 0; i < n_pos_es; ++i) {
        out_is_valid[pos_idx[static_cast<size_t>(i)]] = 1;
      }
      for (int64_t i = 0; i < n_neg_es; ++i) {
        out_is_valid[neg_idx[static_cast<size_t>(i)]] = 1;
      }
      if (out_n_valid != nullptr) {
        *out_n_valid = total_es;
      }
      return;
    }
    // Fallback when neither class has >= 2 rows (e.g. n_train == 2 with 1 pos and 1 neg).
    std::vector<int64_t> perm(static_cast<size_t>(n_train));
    std::iota(perm.begin(), perm.end(), int64_t{0});
    detail::ShuffleInPlace(&perm, &rng);
    const int64_t split_pt = std::clamp<int64_t>(
        RoundHalfToEven(valid_frac * static_cast<double>(n_train)), 1, n_train - 1);
    for (int64_t i = 0; i < split_pt; ++i) {
      out_is_valid[perm[static_cast<size_t>(i)]] = 1;
    }
    if (out_n_valid != nullptr) {
      *out_n_valid = split_pt;
    }
    return;
  }

  // Regression / unstratified random holdout: strictly monotonic in valid_frac, always in [1, n_train - 1].
  std::vector<int64_t> perm(static_cast<size_t>(n_train));
  std::iota(perm.begin(), perm.end(), int64_t{0});
  detail::ShuffleInPlace(&perm, &rng);
  const int64_t split_pt = std::clamp<int64_t>(
      RoundHalfToEven(valid_frac * static_cast<double>(n_train)), 1, n_train - 1);
  for (int64_t i = 0; i < split_pt; ++i) {
    out_is_valid[perm[static_cast<size_t>(i)]] = 1;
  }
  if (out_n_valid != nullptr) {
    *out_n_valid = split_pt;
  }
}

}  // namespace Falcata
