/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/survival_forest.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "survival_split_math.hpp"
#include "../metal/specialized_device.hpp"

namespace Falcata {

namespace {

constexpr char kSFMagic[4] = {'F', 'L', 'S', 'F'};
constexpr uint32_t kSFVersion = 1u;

inline int32_t ResolveNumThreads(int32_t requested) {
  const int32_t max_threads = std::max<int32_t>(1, OMP_NUM_THREADS());
  if (requested <= 0) return max_threads;
  return std::min<int32_t>(requested, max_threads);
}

// Compute a finite threshold e strictly satisfying a <= e < b (for float32 a < b, possibly +-inf).
inline float SafeFiniteMidpoint(float a, float b) {
  if (std::isfinite(a) && std::isfinite(b)) {
    const double mid = 0.5 * (static_cast<double>(a) + static_cast<double>(b));
    float e = static_cast<float>(mid);
    if (!std::isfinite(e) || !(e < b)) e = a;
    return e;
  }
  if (!std::isfinite(a) && std::isfinite(b)) {
    // a is -inf, b is finite: pick largest finite float strictly less than b (or -FLT_MAX).
    const float prev = std::nextafter(b, -std::numeric_limits<float>::infinity());
    return std::isfinite(prev) ? prev : -FLT_MAX;
  }
  if (std::isfinite(a) && !std::isfinite(b)) {
    // a is finite, b is +inf: threshold = a routes finite values <= a left and +inf right.
    return a;
  }
  // a == -inf and b == +inf
  return 0.0f;
}

void ValidateSurvivalForestConfig(const SurvivalForestConfig& cfg, int64_t nrow, int32_t ncol) {
  if (nrow <= 0 || nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FitSurvivalForest: nrow must be in [1, INT32_MAX] (got %lld).",
               static_cast<long long>(nrow));  // NOLINT(runtime/int)
  }
  if (ncol <= 0) {
    Log::Fatal("FitSurvivalForest: ncol must be > 0 (got %d).", ncol);
  }
  if (cfg.num_trees <= 0 || cfg.num_trees > 100000) {
    Log::Fatal("FitSurvivalForest: num_trees must be in [1, 100000] (got %d).", cfg.num_trees);
  }
  if (cfg.max_depth < 1 || cfg.max_depth > kSurvivalMaxDepth) {
    Log::Fatal("FitSurvivalForest: max_depth must be in [1, %d] (got %d).",
               kSurvivalMaxDepth, cfg.max_depth);
  }
  if (cfg.max_leaves < 2 || cfg.max_leaves > (1 << 20)) {
    Log::Fatal("FitSurvivalForest: max_leaves must be in [2, 1048576] (got %d).", cfg.max_leaves);
  }
  if (cfg.max_bins < 2 || cfg.max_bins > kSurvivalMaxBins) {
    Log::Fatal("FitSurvivalForest: max_bins must be in [2, %d] (got %d).",
               kSurvivalMaxBins, cfg.max_bins);
  }
  if (cfg.max_time_grid < 0 || cfg.max_time_grid > kSurvivalMaxTimeGridCap) {
    Log::Fatal("FitSurvivalForest: max_time_grid must be in [0, %d] (got %d).",
               kSurvivalMaxTimeGridCap, cfg.max_time_grid);
  }
  if (cfg.min_samples_leaf < 1) {
    Log::Fatal("FitSurvivalForest: min_samples_leaf must be >= 1 (got %d).", cfg.min_samples_leaf);
  }
  if (cfg.min_events_leaf < 0) {
    Log::Fatal("FitSurvivalForest: min_events_leaf must be >= 0 (got %d).", cfg.min_events_leaf);
  }
  if (cfg.criterion != kSurvivalCriterionLogRank &&
      cfg.criterion != kSurvivalCriterionLogRankScore &&
      cfg.criterion != kSurvivalCriterionBreslow &&
      cfg.criterion != kSurvivalCriterionCIndex &&
      cfg.criterion != kSurvivalCriterionMaxstat) {
    Log::Fatal("FitSurvivalForest: unknown criterion %d.", cfg.criterion);
  }
  if (!std::isfinite(cfg.maxstat_minprop) ||
      cfg.maxstat_minprop <= 0.0 || cfg.maxstat_minprop >= 0.5) {
    Log::Fatal("FitSurvivalForest: maxstat_minprop must be in (0, 0.5) (got %g).",
               cfg.maxstat_minprop);
  }
  if (!std::isfinite(cfg.maxstat_alpha) ||
      cfg.maxstat_alpha <= 0.0 || cfg.maxstat_alpha > 1.0) {
    Log::Fatal("FitSurvivalForest: maxstat_alpha must be in (0, 1] (got %g).",
               cfg.maxstat_alpha);
  }
  if (cfg.bootstrap != 0 && cfg.bootstrap != 1) {
    Log::Fatal("FitSurvivalForest: bootstrap must be 0 or 1 (got %d).", cfg.bootstrap);
  }
  if (cfg.bootstrap == 0) {
    if (!std::isfinite(cfg.subsample_fraction) ||
        cfg.subsample_fraction <= 0.0 || cfg.subsample_fraction > 1.0) {
      Log::Fatal("FitSurvivalForest: subsample_fraction must be in (0, 1] (got %g).",
                 cfg.subsample_fraction);
    }
  }
  if (!std::isfinite(cfg.colsample_fraction) ||
      cfg.colsample_fraction < 0.0 || cfg.colsample_fraction > 1.0) {
    Log::Fatal("FitSurvivalForest: colsample_fraction must be 0 (auto sqrt) or in (0, 1] (got %g).",
               cfg.colsample_fraction);
  }
  if (cfg.honest != 0 && cfg.honest != 1) {
    Log::Fatal("FitSurvivalForest: honest must be 0 or 1 (got %d).", cfg.honest);
  }
  if (cfg.honest == 1) {
    if (!std::isfinite(cfg.honest_fraction) ||
        cfg.honest_fraction <= 0.0 || cfg.honest_fraction >= 1.0) {
      Log::Fatal("FitSurvivalForest: honest_fraction must be in (0, 1) (got %g).",
                 cfg.honest_fraction);
    }
  }
  if (cfg.compute_oob != 0 && cfg.compute_oob != 1) {
    Log::Fatal("FitSurvivalForest: compute_oob must be 0 or 1 (got %d).", cfg.compute_oob);
  }
  if (cfg.gpu_device_id < 0) {
    Log::Fatal("FitSurvivalForest: gpu_device_id must be >= 0 (got %d).", cfg.gpu_device_id);
  }
}

int32_t ResolveMtry(int32_t ncol, double colsample_fraction) {
  if (colsample_fraction <= 0.0) {
    const int32_t sq = static_cast<int32_t>(std::ceil(std::sqrt(static_cast<double>(ncol))));
    return std::max<int32_t>(1, std::min<int32_t>(ncol, sq));
  }
  const int32_t m = static_cast<int32_t>(
      std::ceil(colsample_fraction * static_cast<double>(ncol)));
  return std::max<int32_t>(1, std::min<int32_t>(ncol, m));
}

// Build globally descending-time-ordered quantized dataset and evaluation time grid.
void PreprocessSurvivalDataset(const float* data_row_major,
                               int32_t nrow,
                               int32_t ncol,
                               const double* time,
                               const uint8_t* event,
                               const double* sample_weight,
                               const SurvivalForestConfig& cfg,
                               int32_t num_threads,
                               SurvivalBinnedData* out) {
  out->nrow = nrow;
  out->ncol = ncol;
  out->max_bins = cfg.max_bins;

  // 1. Validate survival times, events, and optional weights; normalize weights via max-rescaling
  // so arbitrary scales (e.g., 1e-300..1e300) never overflow or underflow.
  double max_w = 0.0;
  int64_t cnt_pos_w = 0;
  int64_t cnt_pos_ev = 0;
  bool all_unit = (sample_weight == nullptr);
  for (int32_t i = 0; i < nrow; ++i) {
    const double t = time[i];
    if (!std::isfinite(t) || t < 0.0) {
      Log::Fatal("FitSurvivalForest: time[%d] must be finite and >= 0 (got %g).", i, t);
    }
    const uint8_t ev = event[i];
    if (ev != 0u && ev != 1u) {
      Log::Fatal("FitSurvivalForest: event[%d] must be 0 or 1 (got %u).",
                 i, static_cast<unsigned>(ev));
    }
    const double w = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("FitSurvivalForest: sample_weight[%d] must be finite and >= 0 (got %g).", i, w);
    }
    if (w > 0.0) {
      if (w != 1.0) all_unit = false;
      if (w > max_w) max_w = w;
      ++cnt_pos_w;
      if (ev != 0u) ++cnt_pos_ev;
    }
  }
  if (cnt_pos_w == 0) {
    Log::Fatal("FitSurvivalForest: at least one row must have positive weight.");
  }
  if (cnt_pos_ev == 0) {
    Log::Fatal("FitSurvivalForest: at least one positive-weight uncensored event (event == 1) is required.");
  }
  if (cfg.honest != 0 && cnt_pos_w < 2) {
    Log::Fatal("FitSurvivalForest: honest mode requires at least 2 positive-weight rows.");
  }

  double sum_scaled_w = 0.0;
  if (!all_unit) {
    for (int32_t i = 0; i < nrow; ++i) {
      const double w = sample_weight[i];
      if (w > 0.0) sum_scaled_w += (w / max_w);
    }
    if (!std::isfinite(sum_scaled_w) || !(sum_scaled_w > 0.0)) {
      Log::Fatal("FitSurvivalForest: non-finite normalized weight sum.");
    }
  }
  out->is_unweighted = all_unit;
  const double norm_factor = all_unit ? 1.0 : (static_cast<double>(cnt_pos_w) / sum_scaled_w);

  // 2. Sort rows in descending survival time order (ties broken by event DESC, orig_idx ASC).
  out->desc_to_orig.resize(static_cast<size_t>(nrow));
  std::iota(out->desc_to_orig.begin(), out->desc_to_orig.end(), 0);
  std::stable_sort(out->desc_to_orig.begin(), out->desc_to_orig.end(),
                   [time, event](int32_t a, int32_t b) {
                     if (time[a] != time[b]) return time[a] > time[b];
                     if (event[a] != event[b]) return event[a] > event[b];
                     return a < b;
                   });
  out->orig_to_desc.resize(static_cast<size_t>(nrow));
  out->time_group.resize(static_cast<size_t>(nrow));
  out->desc_time.resize(static_cast<size_t>(nrow));
  out->event.resize(static_cast<size_t>(nrow));
  out->weight.resize(static_cast<size_t>(nrow));

  int32_t cur_tg = -1;
  double prev_t = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> uniq_event_times;
  uniq_event_times.reserve(static_cast<size_t>(nrow));
  std::vector<SurvivalRowMult> all_pos_rows;
  all_pos_rows.reserve(static_cast<size_t>(cnt_pos_w));

  for (int32_t d = 0; d < nrow; ++d) {
    const int32_t orig = out->desc_to_orig[static_cast<size_t>(d)];
    out->orig_to_desc[static_cast<size_t>(orig)] = d;
    const double t = time[orig];
    if (d == 0 || t != prev_t) {
      ++cur_tg;
      prev_t = t;
    }
    out->time_group[static_cast<size_t>(d)] = cur_tg;
    out->desc_time[static_cast<size_t>(d)] = t;
    out->event[static_cast<size_t>(d)] = event[orig];
    double nw = 0.0;
    if (all_unit) {
      nw = 1.0;
    } else {
      const double raw_w = sample_weight[orig];
      if (raw_w > 0.0) {
        nw = (raw_w / max_w) * norm_factor;
      }
    }
    out->weight[static_cast<size_t>(d)] = nw;
    if (nw > 0.0) {
      all_pos_rows.push_back({d, 1});
      if (event[orig] != 0u) {
        if (uniq_event_times.empty() || uniq_event_times.back() != t) {
          uniq_event_times.push_back(t);
        }
      }
    }
  }
  out->num_time_groups = cur_tg + 1;
  std::reverse(uniq_event_times.begin(), uniq_event_times.end());

  // 3. Build evaluation time grid (exact unique event times if <= cap, else quantile knots).
  const int32_t grid_cap = (cfg.max_time_grid > 0) ? cfg.max_time_grid : kSurvivalMaxTimeGridCap;
  if (static_cast<int32_t>(uniq_event_times.size()) <= grid_cap) {
    out->time_grid = std::move(uniq_event_times);
  } else {
    out->time_grid.clear();
    out->time_grid.reserve(static_cast<size_t>(grid_cap));
    const size_t K = uniq_event_times.size();
    for (int32_t m = 0; m < grid_cap; ++m) {
      const size_t idx = (grid_cap == 1)
          ? (K - 1)
          : static_cast<size_t>((static_cast<uint64_t>(m) * (K - 1)) /
                                static_cast<uint64_t>(grid_cap - 1));
      const double tv = uniq_event_times[idx];
      if (out->time_grid.empty() || tv > out->time_grid.back()) {
        out->time_grid.push_back(tv);
      }
    }
  }
  out->num_times = static_cast<int32_t>(out->time_grid.size());
  const int32_t M = out->num_times;

  // 4. Compute exact uncoarsened global fallback Nelson-Aalen CHF and Kaplan-Meier curves.
  out->root_chf.resize(static_cast<size_t>(M));
  out->root_surv.resize(static_cast<size_t>(M));
  ComputeExactSurvivalCurve(*out, all_pos_rows.data(), static_cast<int32_t>(all_pos_rows.size()),
                            out->root_chf.data(), out->root_surv.data(), &out->root_mortality);

  // 5. Quantile-bin each feature column in descending-time row order (skipping zero-weight rows).
  out->feat_bin_counts.resize(static_cast<size_t>(ncol), 1);
  out->binned_cols.assign(static_cast<size_t>(ncol) * static_cast<size_t>(nrow),
                          kSurvivalMissingBin);
  std::vector<std::vector<float>> per_feat_edges(static_cast<size_t>(ncol));

  const int32_t max_bins = cfg.max_bins;
  (void)num_threads;
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t f = 0; f < ncol; ++f) {
    OMP_LOOP_EX_BEGIN();
    std::vector<float> vals;
    vals.reserve(static_cast<size_t>(nrow));
    for (int32_t d = 0; d < nrow; ++d) {
      if (!(out->weight[static_cast<size_t>(d)] > 0.0)) continue;
      const int32_t orig = out->desc_to_orig[static_cast<size_t>(d)];
      const float v = data_row_major[static_cast<size_t>(orig) * static_cast<size_t>(ncol) +
                                     static_cast<size_t>(f)];
      if (!std::isnan(v)) {
        vals.push_back(v);
      }
    }
    std::vector<float> edges;
    if (!vals.empty()) {
      std::sort(vals.begin(), vals.end());
      std::vector<float> uniq;
      uniq.reserve(vals.size());
      for (float v : vals) {
        if (uniq.empty() || v != uniq.back()) uniq.push_back(v);
      }
      if (static_cast<int32_t>(uniq.size()) <= max_bins) {
        edges.reserve(uniq.size() > 0 ? uniq.size() - 1 : 0);
        for (size_t i = 0; i + 1 < uniq.size(); ++i) {
          const float e = SafeFiniteMidpoint(uniq[i], uniq[i + 1]);
          if (std::isfinite(e) && (edges.empty() || e > edges.back())) {
            edges.push_back(e);
          }
        }
      } else {
        edges.reserve(static_cast<size_t>(max_bins - 1));
        const size_t nv = vals.size();
        for (int32_t b = 1; b < max_bins; ++b) {
          const size_t pos = static_cast<size_t>(
              (static_cast<uint64_t>(b) * static_cast<uint64_t>(nv)) /
              static_cast<uint64_t>(max_bins));
          const float v = vals[std::min<size_t>(pos, nv - 1)];
          auto it_next = std::upper_bound(uniq.begin(), uniq.end(), v);
          float e = 0.0f;
          if (it_next == uniq.end()) {
            if (uniq.size() >= 2) {
              e = SafeFiniteMidpoint(uniq[uniq.size() - 2], uniq.back());
            } else {
              continue;
            }
          } else {
            e = SafeFiniteMidpoint(v, *it_next);
          }
          if (std::isfinite(e) && (edges.empty() || e > edges.back())) {
            edges.push_back(e);
          }
        }
      }
    }
    const int32_t nbins = static_cast<int32_t>(edges.size()) + 1;
    out->feat_bin_counts[static_cast<size_t>(f)] = nbins;
    uint8_t* col_dst = out->binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
    for (int32_t d = 0; d < nrow; ++d) {
      const int32_t orig = out->desc_to_orig[static_cast<size_t>(d)];
      const float v = data_row_major[static_cast<size_t>(orig) * static_cast<size_t>(ncol) +
                                     static_cast<size_t>(f)];
      if (std::isnan(v)) {
        col_dst[d] = kSurvivalMissingBin;
      } else if (edges.empty()) {
        col_dst[d] = 0u;
      } else {
        auto it = std::lower_bound(edges.begin(), edges.end(), v);
        col_dst[d] = static_cast<uint8_t>(it - edges.begin());
      }
    }
    per_feat_edges[static_cast<size_t>(f)] = std::move(edges);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  out->feat_edge_offsets.resize(static_cast<size_t>(ncol) + 1, 0);
  int64_t total_edges = 0;
  for (int32_t f = 0; f < ncol; ++f) {
    out->feat_edge_offsets[static_cast<size_t>(f)] = total_edges;
    total_edges += static_cast<int64_t>(per_feat_edges[static_cast<size_t>(f)].size());
  }
  out->feat_edge_offsets[static_cast<size_t>(ncol)] = total_edges;
  out->feat_bin_edges.resize(static_cast<size_t>(total_edges));
  for (int32_t f = 0; f < ncol; ++f) {
    const auto& ev = per_feat_edges[static_cast<size_t>(f)];
    if (!ev.empty()) {
      std::memcpy(out->feat_bin_edges.data() + out->feat_edge_offsets[static_cast<size_t>(f)],
                  ev.data(), ev.size() * sizeof(float));
    }
  }
}

struct SplitChoice {
  double score = -1.0;
  int32_t feat = -1;
  int32_t bin = -1;
  uint8_t def_left = 1u;
};

void ScoreFeatureExactLogRankCPU(const SurvivalBinnedData& binned,
                                 const SurvivalRowMult* rows,
                                 int32_t n_rows,
                                 int32_t feat,
                                 int32_t criterion,
                                 double feat_weight,
                                 double node_w_total,
                                 double node_ev_total,
                                 double min_samples_leaf,
                                 double min_events_leaf,
                                 SplitChoice* best) {
  const int32_t nbins = binned.feat_bin_counts[static_cast<size_t>(feat)];
  if (nbins < 2 || n_rows < 2 || !(feat_weight > 0.0)) return;
  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned.binned_cols.data() +
                       static_cast<size_t>(feat) * static_cast<size_t>(binned.nrow);

  double bin_Y[256];
  double bin_d[256];
  double bin_ev_tot[256];
  double U_dr[256], V_dr[256], S_dr[256];
  double U_dl[256], V_dl[256], S_dl[256];
  for (int32_t b = 0; b < nbins; ++b) {
    bin_Y[b] = 0.0;
    bin_d[b] = 0.0;
    bin_ev_tot[b] = 0.0;
    U_dr[b] = 0.0;
    V_dr[b] = 0.0;
    S_dr[b] = 0.0;
    U_dl[b] = 0.0;
    V_dl[b] = 0.0;
    S_dl[b] = 0.0;
  }

  double Y_total = 0.0;
  int32_t n_total = 0;
  double d_cur = 0.0;
  double Y_nan = 0.0;
  double d_nan_cur = 0.0;
  double ev_nan_tot = 0.0;
  bool has_nan = false;

  for (int32_t i = 0; i < n_rows; ++i) {
    if (col[rows[i].desc_row] == kSurvivalMissingBin) {
      has_nan = true;
      break;
    }
  }

  auto flush_group = [&]() {
    if (!(d_cur > 0.0)) return;
    const double fpc = SurvivalMath::ComputeLogRankFPC(Y_total, d_cur, n_total);
    if (fpc > 0.0) {
      const double tw = (criterion == kSurvivalCriterionBreslow)
          ? (Y_total / node_w_total)
          : 1.0;
      const double tw2 = tw * tw;
      const double inv_Y = 1.0 / Y_total;
      double pref_Y = 0.0;
      double pref_d = 0.0;
      for (int32_t b = 0; b < n_splits; ++b) {
        pref_Y += bin_Y[b];
        pref_d += bin_d[b];
        const double p = pref_Y * inv_Y;
        const double exp_d = p * d_cur;
        U_dr[b] += tw * (pref_d - exp_d);
        S_dr[b] += tw * (pref_d + exp_d);
        V_dr[b] += tw2 * p * (1.0 - p) * fpc * d_cur;
        if (has_nan) {
          const double p_l = (pref_Y + Y_nan) * inv_Y;
          const double d_l = pref_d + d_nan_cur;
          const double exp_dl = p_l * d_cur;
          U_dl[b] += tw * (d_l - exp_dl);
          S_dl[b] += tw * (d_l + exp_dl);
          V_dl[b] += tw2 * p_l * (1.0 - p_l) * fpc * d_cur;
        }
      }
    }
    d_cur = 0.0;
    d_nan_cur = 0.0;
    for (int32_t b = 0; b < nbins; ++b) bin_d[b] = 0.0;
  };

  int32_t cur_tg = -1;
  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t r = rows[i].desc_row;
    const int32_t mult = rows[i].mult;
    const int32_t tg = binned.time_group[static_cast<size_t>(r)];
    if (i > 0 && tg != cur_tg) {
      flush_group();
    }
    cur_tg = tg;
    const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(mult);
    const uint8_t ev = binned.event[static_cast<size_t>(r)];
    const uint8_t bin = col[r];
    Y_total += w;
    n_total += mult;
    if (ev != 0u) d_cur += w;
    if (bin == kSurvivalMissingBin) {
      Y_nan += w;
      if (ev != 0u) {
        d_nan_cur += w;
        ev_nan_tot += w;
      }
    } else {
      bin_Y[bin] += w;
      if (ev != 0u) {
        bin_d[bin] += w;
        bin_ev_tot[bin] += w;
      }
    }
  }
  flush_group();

  double pref_w = 0.0;
  double pref_ev = 0.0;
  for (int32_t b = 0; b < n_splits; ++b) {
    pref_w += bin_Y[b];
    pref_ev += bin_ev_tot[b];
    {
      const double w_l = pref_w;
      const double w_r = node_w_total - w_l;
      const double e_l = pref_ev;
      const double e_r = node_ev_total - e_l;
      const double raw_sc = SurvivalMath::FinalizeLogRankScore(
          U_dr[b], V_dr[b], S_dr[b], w_l, w_r, e_l, e_r, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, dl,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + Y_nan;
      const double w_r = node_w_total - w_l;
      const double e_l = pref_ev + ev_nan_tot;
      const double e_r = node_ev_total - e_l;
      const double raw_sc = SurvivalMath::FinalizeLogRankScore(
          U_dl[b], V_dl[b], S_dl[b], w_l, w_r, e_l, e_r, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, 1u,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = 1u;
      }
    }
  }
}

// Compute explicitly centered Martingale residuals m_i = (E_i - H_S(T_i)) - m_bar,
// unbiased finite-sample permutation variance S^2_m, and sum_i w_i |m_i|.
void ComputeNodeMartingaleResidualsCPU(const SurvivalBinnedData& binned,
                                       const SurvivalRowMult* rows,
                                       int32_t n_rows,
                                       double node_w_total,
                                       std::vector<double>* out_m,
                                       double* out_var_m,
                                       double* out_abs_scale) {
  out_m->assign(static_cast<size_t>(n_rows), 0.0);
  *out_var_m = 0.0;
  *out_abs_scale = 0.0;
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) return;

  struct GroupStat {
    int32_t start;
    int32_t end;
    double Y_k;
    double d_k;
  };
  std::vector<GroupStat> groups;
  groups.reserve(64);
  double Y_running = 0.0;
  int64_t n_total_mult = 0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = binned.time_group[static_cast<size_t>(rows[i].desc_row)];
    int32_t end = i;
    double d_k = 0.0;
    while (end < n_rows &&
           binned.time_group[static_cast<size_t>(rows[end].desc_row)] == tg) {
      const int32_t r = rows[end].desc_row;
      const int32_t mult = rows[end].mult;
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(mult);
      Y_running += w;
      n_total_mult += static_cast<int64_t>(mult);
      if (binned.event[static_cast<size_t>(r)] != 0u) d_k += w;
      ++end;
    }
    groups.push_back({i, end, Y_running, d_k});
    i = end;
  }
  if (n_total_mult < 2) return;

  // Pass 2 (ascending time): compute raw m_i = ev_i - H_S(T_i) and weighted mean m_bar.
  double cum_H = 0.0;
  double sum_wm = 0.0;
  for (int32_t g = static_cast<int32_t>(groups.size()) - 1; g >= 0; --g) {
    const auto& gs = groups[static_cast<size_t>(g)];
    if (gs.d_k > 0.0 && gs.Y_k > SurvivalMath::kEps) {
      cum_H += gs.d_k / gs.Y_k;
    }
    for (int32_t pos = gs.start; pos < gs.end; ++pos) {
      const int32_t r = rows[pos].desc_row;
      const double ev = (binned.event[static_cast<size_t>(r)] != 0u) ? 1.0 : 0.0;
      const double m = ev - cum_H;
      (*out_m)[static_cast<size_t>(pos)] = m;
      const double w = binned.weight[static_cast<size_t>(r)] *
                       static_cast<double>(rows[pos].mult);
      sum_wm += w * m;
    }
  }
  const double m_bar = sum_wm / node_w_total;

  // Explicitly center m_i and compute unbiased finite-sample variance S^2_m.
  double sum_wm2 = 0.0;
  double abs_scale = 0.0;
  for (int32_t pos = 0; pos < n_rows; ++pos) {
    const double mc = (*out_m)[static_cast<size_t>(pos)] - m_bar;
    (*out_m)[static_cast<size_t>(pos)] = mc;
    const int32_t r = rows[pos].desc_row;
    const double w = binned.weight[static_cast<size_t>(r)] *
                     static_cast<double>(rows[pos].mult);
    sum_wm2 += w * mc * mc;
    abs_scale += w * std::fabs(mc);
  }
  const double denom = node_w_total * (1.0 - 1.0 / static_cast<double>(n_total_mult));
  *out_var_m = (denom > SurvivalMath::kEps) ? (sum_wm2 / denom) : 0.0;
  *out_abs_scale = abs_scale;
}

void ScoreFeatureLogRankScoreCPU(const SurvivalBinnedData& binned,
                                 const SurvivalRowMult* rows,
                                 int32_t n_rows,
                                 const std::vector<double>& row_m,
                                 double parent_var_m,
                                 double m_abs_scale,
                                 int32_t feat,
                                 double feat_weight,
                                 double node_w_total,
                                 double node_ev_total,
                                 double min_samples_leaf,
                                 double min_events_leaf,
                                 SplitChoice* best) {
  const int32_t nbins = binned.feat_bin_counts[static_cast<size_t>(feat)];
  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) || !(feat_weight > 0.0)) {
    return;
  }
  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned.binned_cols.data() +
                       static_cast<size_t>(feat) * static_cast<size_t>(binned.nrow);

  double hist_w[256];
  double hist_ev[256];
  double hist_wm[256];
  for (int32_t b = 0; b < nbins; ++b) {
    hist_w[b] = 0.0;
    hist_ev[b] = 0.0;
    hist_wm[b] = 0.0;
  }
  double nan_w = 0.0;
  double nan_ev = 0.0;
  double nan_wm = 0.0;
  bool has_nan = false;

  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t r = rows[i].desc_row;
    const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[i].mult);
    const double ev = (binned.event[static_cast<size_t>(r)] != 0u) ? w : 0.0;
    const double wm = w * row_m[static_cast<size_t>(i)];
    const uint8_t bin = col[r];
    if (bin == kSurvivalMissingBin) {
      has_nan = true;
      nan_w += w;
      nan_ev += ev;
      nan_wm += wm;
    } else {
      hist_w[bin] += w;
      hist_ev[bin] += ev;
      hist_wm[bin] += wm;
    }
  }

  double pref_w = 0.0;
  double pref_ev = 0.0;
  double pref_wm = 0.0;
  for (int32_t b = 0; b < n_splits; ++b) {
    pref_w += hist_w[b];
    pref_ev += hist_ev[b];
    pref_wm += hist_wm[b];
    {
      const double raw_sc = SurvivalMath::FinalizeLogRankScoreStat(
          pref_wm, m_abs_scale, pref_w, node_w_total - pref_w, node_w_total, parent_var_m,
          pref_ev, node_ev_total - pref_ev, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, dl,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double e_l = pref_ev + nan_ev;
      const double wm_l = pref_wm + nan_wm;
      const double raw_sc = SurvivalMath::FinalizeLogRankScoreStat(
          wm_l, m_abs_scale, w_l, node_w_total - w_l, node_w_total, parent_var_m,
          e_l, node_ev_total - e_l, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, 1u,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = 1u;
      }
    }
  }
}

// Compute exact O(N) Harrell's C-index linear row scores c_i = delta_i * A_i - B_i,
// total comparable pair weight C_total, and sum_i w_i |c_i| for a node.
void ComputeNodeCIndexScoresCPU(const SurvivalBinnedData& binned,
                                const SurvivalRowMult* rows,
                                int32_t n_rows,
                                std::vector<double>* out_c,
                                double* out_c_total,
                                double* out_abs_scale) {
  out_c->assign(static_cast<size_t>(n_rows), 0.0);
  *out_c_total = 0.0;
  *out_abs_scale = 0.0;
  if (n_rows < 2) return;

  struct CGroupStat {
    int32_t start;
    int32_t end;
    double w_ev;
    double a_ev;
  };
  std::vector<CGroupStat> groups;
  groups.reserve(64);

  double Y_running = 0.0;
  double c_total = 0.0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = binned.time_group[static_cast<size_t>(rows[i].desc_row)];
    int32_t end = i;
    double w_ev = 0.0;
    while (end < n_rows &&
           binned.time_group[static_cast<size_t>(rows[end].desc_row)] == tg) {
      const int32_t r = rows[end].desc_row;
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[end].mult);
      Y_running += w;
      if (binned.event[static_cast<size_t>(r)] != 0u) w_ev += w;
      ++end;
    }
    const double a_ev = std::max<double>(0.0, Y_running - w_ev);
    c_total += w_ev * a_ev;
    groups.push_back({i, end, w_ev, a_ev});
    i = end;
  }
  if (!(c_total > SurvivalMath::kEps)) return;

  double e_strictly_less = 0.0;
  double abs_scale = 0.0;
  for (int32_t g = static_cast<int32_t>(groups.size()) - 1; g >= 0; --g) {
    const auto& gs = groups[static_cast<size_t>(g)];
    const double e_le = e_strictly_less + gs.w_ev;
    for (int32_t pos = gs.start; pos < gs.end; ++pos) {
      const int32_t r = rows[pos].desc_row;
      const bool is_ev = (binned.event[static_cast<size_t>(r)] != 0u);
      const double ci = is_ev ? (gs.a_ev - e_strictly_less) : (-e_le);
      (*out_c)[static_cast<size_t>(pos)] = ci;
      const double w = binned.weight[static_cast<size_t>(r)] *
                       static_cast<double>(rows[pos].mult);
      abs_scale += w * std::fabs(ci);
    }
    e_strictly_less = e_le;
  }
  *out_c_total = c_total;
  *out_abs_scale = abs_scale;
}

void ScoreFeatureCIndexCPU(const SurvivalBinnedData& binned,
                           const SurvivalRowMult* rows,
                           int32_t n_rows,
                           const std::vector<double>& row_c,
                           double c_total,
                           double c_abs_scale,
                           int32_t feat,
                           double feat_weight,
                           double node_w_total,
                           double node_ev_total,
                           double min_samples_leaf,
                           double min_events_leaf,
                           SplitChoice* best) {
  const int32_t nbins = binned.feat_bin_counts[static_cast<size_t>(feat)];
  if (nbins < 2 || n_rows < 2 || !(c_total > SurvivalMath::kEps) || !(feat_weight > 0.0)) return;
  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned.binned_cols.data() +
                       static_cast<size_t>(feat) * static_cast<size_t>(binned.nrow);

  double hist_w[256];
  double hist_ev[256];
  double hist_wc[256];
  for (int32_t b = 0; b < nbins; ++b) {
    hist_w[b] = 0.0;
    hist_ev[b] = 0.0;
    hist_wc[b] = 0.0;
  }
  double nan_w = 0.0;
  double nan_ev = 0.0;
  double nan_wc = 0.0;
  bool has_nan = false;

  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t r = rows[i].desc_row;
    const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[i].mult);
    const double ev = (binned.event[static_cast<size_t>(r)] != 0u) ? w : 0.0;
    const double wc = w * row_c[static_cast<size_t>(i)];
    const uint8_t bin = col[r];
    if (bin == kSurvivalMissingBin) {
      has_nan = true;
      nan_w += w;
      nan_ev += ev;
      nan_wc += wc;
    } else {
      hist_w[bin] += w;
      hist_ev[bin] += ev;
      hist_wc[bin] += wc;
    }
  }

  double pref_w = 0.0;
  double pref_ev = 0.0;
  double pref_wc = 0.0;
  for (int32_t b = 0; b < n_splits; ++b) {
    pref_w += hist_w[b];
    pref_ev += hist_ev[b];
    pref_wc += hist_wc[b];
    {
      const double raw_sc = SurvivalMath::FinalizeCIndexScore(
          pref_wc, c_abs_scale, c_total, pref_w, node_w_total - pref_w,
          pref_ev, node_ev_total - pref_ev, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, dl,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double e_l = pref_ev + nan_ev;
      const double wc_l = pref_wc + nan_wc;
      const double raw_sc = SurvivalMath::FinalizeCIndexScore(
          wc_l, c_abs_scale, c_total, w_l, node_w_total - w_l,
          e_l, node_ev_total - e_l, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * feat_weight) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, b, 1u,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = b;
        best->def_left = 1u;
      }
    }
  }
}

void ScoreFeatureMaxstatCPU(const SurvivalBinnedData& binned,
                            const SurvivalRowMult* rows,
                            int32_t n_rows,
                            const std::vector<double>& row_m,
                            double parent_var_m,
                            double m_abs_scale,
                            int32_t feat,
                            double feat_weight,
                            double node_w_total,
                            double node_ev_total,
                            double min_samples_leaf,
                            double min_events_leaf,
                            double minprop,
                            double min_neg_log_p,
                            SplitChoice* best) {
  const int32_t nbins = binned.feat_bin_counts[static_cast<size_t>(feat)];
  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) ||
      !(node_w_total > SurvivalMath::kEps) || !(feat_weight > 0.0)) {
    return;
  }
  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned.binned_cols.data() +
                       static_cast<size_t>(feat) * static_cast<size_t>(binned.nrow);

  double hist_w[256];
  double hist_ev[256];
  double hist_wm[256];
  int32_t hist_cnt[256];
  for (int32_t b = 0; b < nbins; ++b) {
    hist_w[b] = 0.0;
    hist_ev[b] = 0.0;
    hist_wm[b] = 0.0;
    hist_cnt[b] = 0;
  }
  double nan_w = 0.0;
  double nan_ev = 0.0;
  double nan_wm = 0.0;
  bool has_nan = false;

  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t r = rows[i].desc_row;
    const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[i].mult);
    const double ev = (binned.event[static_cast<size_t>(r)] != 0u) ? w : 0.0;
    const double wm = w * row_m[static_cast<size_t>(i)];
    const uint8_t bin = col[r];
    if (bin == kSurvivalMissingBin) {
      has_nan = true;
      nan_w += w;
      nan_ev += ev;
      nan_wm += wm;
    } else {
      hist_w[bin] += w;
      hist_ev[bin] += ev;
      hist_wm[bin] += wm;
      hist_cnt[bin] += 1;
    }
  }

  const double prop_lo = minprop * (1.0 - SurvivalMath::kMinLeafRelSlack);
  const double prop_hi = (1.0 - minprop) * (1.0 + SurvivalMath::kMinLeafRelSlack);

  double feat_max_z = -1.0;
  int32_t feat_best_bin = -1;
  uint8_t feat_best_dl = 1u;
  int32_t n_cutpoints = 0;
  double eps1 = 1.0;
  double eps2 = 0.0;

  double pref_w = 0.0;
  double pref_ev = 0.0;
  double pref_wm = 0.0;
  for (int32_t b = 0; b < n_splits; ++b) {
    pref_w += hist_w[b];
    pref_ev += hist_ev[b];
    pref_wm += hist_wm[b];
    if (b > 0 && hist_cnt[b] == 0) continue;
    {
      const double prop = pref_w / node_w_total;
      if (prop >= prop_lo && prop <= prop_hi) {
        const double z = SurvivalMath::FinalizeLogRankScoreStat(
            pref_wm, m_abs_scale, pref_w, node_w_total - pref_w, node_w_total, parent_var_m,
            pref_ev, node_ev_total - pref_ev, min_samples_leaf, min_events_leaf);
        if (z > 0.0) {
          ++n_cutpoints;
          if (prop < eps1) eps1 = prop;
          if (prop > eps2) eps2 = prop;
          const uint8_t dl = has_nan ? 0u : 1u;
          if (SurvivalMath::IsBetterSplit(z, feat, b, dl,
                                          feat_max_z, (feat_best_bin >= 0) ? feat : -1,
                                          feat_best_bin, feat_best_dl)) {
            feat_max_z = z;
            feat_best_bin = b;
            feat_best_dl = dl;
          }
        }
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double prop = w_l / node_w_total;
      if (prop >= prop_lo && prop <= prop_hi) {
        const double e_l = pref_ev + nan_ev;
        const double wm_l = pref_wm + nan_wm;
        const double z = SurvivalMath::FinalizeLogRankScoreStat(
            wm_l, m_abs_scale, w_l, node_w_total - w_l, node_w_total, parent_var_m,
            e_l, node_ev_total - e_l, min_samples_leaf, min_events_leaf);
        if (z > 0.0) {
          ++n_cutpoints;
          if (prop < eps1) eps1 = prop;
          if (prop > eps2) eps2 = prop;
          if (SurvivalMath::IsBetterSplit(z, feat, b, 1u,
                                          feat_max_z, (feat_best_bin >= 0) ? feat : -1,
                                          feat_best_bin, feat_best_dl)) {
            feat_max_z = z;
            feat_best_bin = b;
            feat_best_dl = 1u;
          }
        }
      }
    }
  }

  if (feat_best_bin >= 0 && n_cutpoints > 0) {
    const double nlp = SurvivalMath::ComputeMaxstatNegLogPValue(
        feat_max_z, eps1, eps2, n_cutpoints);
    if (nlp > SurvivalMath::kNullNumeratorRelTol &&
        nlp >= min_neg_log_p * (1.0 - SurvivalMath::kMinLeafRelSlack)) {
      const double sc = nlp * feat_weight;
      if (SurvivalMath::IsBetterSplit(sc, feat, feat_best_bin, feat_best_dl,
                                      best->score, best->feat, best->bin, best->def_left)) {
        best->score = sc;
        best->feat = feat;
        best->bin = feat_best_bin;
        best->def_left = feat_best_dl;
      }
    }
  }
}

struct BuiltTree {
  std::vector<int32_t> node_feature;
  std::vector<int32_t> node_left;
  std::vector<int32_t> node_right;
  std::vector<float> node_threshold;
  std::vector<uint8_t> node_default_left;
  std::vector<int32_t> node_leaf_local_id;
  int32_t num_leaves = 0;
  int32_t sample_attempt = 0;
  std::vector<double> leaf_mortality;
  std::vector<float> leaf_chf;
  std::vector<float> leaf_surv;
  std::vector<double> feat_imp;
};

inline int32_t TraverseBinnedTreeByBin(const std::vector<int32_t>& node_feature,
                                       const std::vector<int32_t>& node_split_bin,
                                       const std::vector<uint8_t>& node_default_left,
                                       const std::vector<int32_t>& node_left,
                                       const std::vector<int32_t>& node_right,
                                       const SurvivalBinnedData& binned,
                                       int32_t desc_row) {
  int32_t node = 0;
  while (node_feature[static_cast<size_t>(node)] >= 0) {
    const int32_t f = node_feature[static_cast<size_t>(node)];
    const uint8_t bin = binned.binned_cols[static_cast<size_t>(f) * static_cast<size_t>(binned.nrow) +
                                           static_cast<size_t>(desc_row)];
    const bool go_left = (bin == kSurvivalMissingBin)
        ? (node_default_left[static_cast<size_t>(node)] != 0u)
        : (static_cast<int32_t>(bin) <= node_split_bin[static_cast<size_t>(node)]);
    node = go_left ? node_left[static_cast<size_t>(node)]
                   : node_right[static_cast<size_t>(node)];
  }
  return node;
}

void BuildSingleTreeCPU(const SurvivalBinnedData& binned,
                        const SurvivalForestConfig& cfg,
                        const SurvivalBlockPlan& block_plan,
                        int32_t tree_id,
                        BuiltTree* out) {
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);

  // 1. Deterministic sampling with bounded retry & strict disjointness in honest mode.
  std::vector<SurvivalRowMult> struct_rows;
  std::vector<SurvivalRowMult> est_rows;
  SampleTreeRowsDeterministic(binned, cfg, tree_id, &struct_rows, &est_rows,
                              nullptr, &out->sample_attempt);

  // 2. Initialize root node.
  out->node_feature.clear();
  out->node_left.clear();
  out->node_right.clear();
  out->node_threshold.clear();
  out->node_default_left.clear();
  out->feat_imp.assign(static_cast<size_t>(ncol), 0.0);
  std::vector<int32_t> node_split_bin;

  auto add_leaf_node = [&]() -> int32_t {
    const int32_t id = static_cast<int32_t>(out->node_feature.size());
    out->node_feature.push_back(-1);
    out->node_left.push_back(-1);
    out->node_right.push_back(-1);
    out->node_threshold.push_back(0.0f);
    out->node_default_left.push_back(1u);
    node_split_bin.push_back(-1);
    return id;
  };

  struct ActiveNode {
    int32_t node_id;
    int32_t start;
    int32_t end;
    double w_total;
    double ev_total;
  };

  double root_w = 0.0;
  double root_ev = 0.0;
  for (const auto& rm : struct_rows) {
    const double w = binned.weight[static_cast<size_t>(rm.desc_row)] * static_cast<double>(rm.mult);
    root_w += w;
    if (binned.event[static_cast<size_t>(rm.desc_row)] != 0u) root_ev += w;
  }

  const int32_t root_id = add_leaf_node();
  std::vector<ActiveNode> cur_level;
  cur_level.push_back({root_id, 0, static_cast<int32_t>(struct_rows.size()), root_w, root_ev});
  std::vector<SurvivalRowMult> next_rows(struct_rows.size());
  std::vector<int32_t> sampled_feats(static_cast<size_t>(block_plan.total_mtry));
  std::vector<std::pair<uint32_t, int32_t>> feat_scratch;
  std::vector<double> row_m;
  int32_t current_leaves = 1;

  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);
  const double maxstat_min_nlp =
      (cfg.maxstat_alpha < 1.0) ? -std::log(cfg.maxstat_alpha) : 0.0;

  // 3. Level-wise growth respecting max_depth and max_leaves (identical to CUDA).
  for (int32_t depth = 0; depth < cfg.max_depth && !cur_level.empty() && current_leaves < cfg.max_leaves;
       ++depth) {
    const size_t n_act = cur_level.size();
    std::vector<SplitChoice> level_splits(n_act);

    for (size_t a = 0; a < n_act; ++a) {
      const auto& an = cur_level[a];
      const int32_t n_rows = an.end - an.start;
      if (n_rows < 2 ||
          !SurvivalMath::MeetsMinBound(an.w_total, 2.0 * min_samples_leaf) ||
          !SurvivalMath::MeetsMinBound(an.ev_total, 2.0 * min_events_leaf)) {
        continue;
      }
      SampleNodeFeaturesDeterministic(key_lo, key_hi, tree_id, an.node_id, block_plan,
                                      sampled_feats.data(), &feat_scratch);
      SplitChoice best;
      if (cfg.criterion == kSurvivalCriterionLogRankScore ||
          cfg.criterion == kSurvivalCriterionMaxstat) {
        double parent_var_m = 0.0;
        double m_abs_scale = 0.0;
        ComputeNodeMartingaleResidualsCPU(
            binned, struct_rows.data() + an.start, n_rows, an.w_total,
            &row_m, &parent_var_m, &m_abs_scale);
        if (parent_var_m > SurvivalMath::kEps) {
          if (cfg.criterion == kSurvivalCriterionLogRankScore) {
            for (int32_t f : sampled_feats) {
              ScoreFeatureLogRankScoreCPU(binned, struct_rows.data() + an.start, n_rows,
                                          row_m, parent_var_m, m_abs_scale, f,
                                          block_plan.feat_weight[static_cast<size_t>(f)],
                                          an.w_total, an.ev_total,
                                          min_samples_leaf, min_events_leaf, &best);
            }
          } else {
            for (int32_t f : sampled_feats) {
              ScoreFeatureMaxstatCPU(binned, struct_rows.data() + an.start, n_rows,
                                     row_m, parent_var_m, m_abs_scale, f,
                                     block_plan.feat_weight[static_cast<size_t>(f)],
                                     an.w_total, an.ev_total,
                                     min_samples_leaf, min_events_leaf,
                                     cfg.maxstat_minprop, maxstat_min_nlp, &best);
            }
          }
        }
      } else if (cfg.criterion == kSurvivalCriterionCIndex) {
        double c_total = 0.0;
        double c_abs_scale = 0.0;
        ComputeNodeCIndexScoresCPU(
            binned, struct_rows.data() + an.start, n_rows,
            &row_m, &c_total, &c_abs_scale);
        if (c_total > SurvivalMath::kEps) {
          for (int32_t f : sampled_feats) {
            ScoreFeatureCIndexCPU(binned, struct_rows.data() + an.start, n_rows,
                                  row_m, c_total, c_abs_scale, f,
                                  block_plan.feat_weight[static_cast<size_t>(f)],
                                  an.w_total, an.ev_total,
                                  min_samples_leaf, min_events_leaf, &best);
          }
        }
      } else {
        for (int32_t f : sampled_feats) {
          ScoreFeatureExactLogRankCPU(binned, struct_rows.data() + an.start, n_rows, f,
                                      cfg.criterion,
                                      block_plan.feat_weight[static_cast<size_t>(f)],
                                      an.w_total, an.ev_total,
                                      min_samples_leaf, min_events_leaf, &best);
        }
      }
      level_splits[a] = best;
    }

    std::vector<size_t> valid_idx;
    valid_idx.reserve(n_act);
    for (size_t a = 0; a < n_act; ++a) {
      if (level_splits[a].feat >= 0) valid_idx.push_back(a);
    }
    if (valid_idx.empty()) break;

    const int32_t rem_splits = cfg.max_leaves - current_leaves;
    if (static_cast<int32_t>(valid_idx.size()) > rem_splits) {
      // Strict weak ordering: quantized score descending, then node_id ascending.
      std::stable_sort(valid_idx.begin(), valid_idx.end(), [&](size_t ia, size_t ib) {
        const uint64_t qa = SurvivalMath::QuantizePositiveScore(level_splits[ia].score);
        const uint64_t qb = SurvivalMath::QuantizePositiveScore(level_splits[ib].score);
        if (qa != qb) return qa > qb;
        return cur_level[ia].node_id < cur_level[ib].node_id;
      });
      valid_idx.resize(static_cast<size_t>(rem_splits));
      std::sort(valid_idx.begin(), valid_idx.end());
    }

    std::vector<ActiveNode> next_level;
    next_level.reserve(valid_idx.size() * 2);

    for (size_t a : valid_idx) {
      const auto& an = cur_level[a];
      const auto& sc = level_splits[a];
      const int32_t left_id = add_leaf_node();
      const int32_t right_id = add_leaf_node();
      const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(sc.feat)];

      out->node_feature[static_cast<size_t>(an.node_id)] = sc.feat;
      out->node_left[static_cast<size_t>(an.node_id)] = left_id;
      out->node_right[static_cast<size_t>(an.node_id)] = right_id;
      out->node_threshold[static_cast<size_t>(an.node_id)] =
          binned.feat_bin_edges[static_cast<size_t>(edge_off + sc.bin)];
      out->node_default_left[static_cast<size_t>(an.node_id)] = sc.def_left;
      node_split_bin[static_cast<size_t>(an.node_id)] = sc.bin;
      out->feat_imp[static_cast<size_t>(sc.feat)] += sc.score;
      ++current_leaves;

      const uint8_t* col = binned.binned_cols.data() +
                           static_cast<size_t>(sc.feat) * static_cast<size_t>(nrow);
      int32_t n_left = 0;
      for (int32_t i = an.start; i < an.end; ++i) {
        const uint8_t bin = col[struct_rows[static_cast<size_t>(i)].desc_row];
        const bool go_left = (bin == kSurvivalMissingBin)
            ? (sc.def_left != 0u)
            : (static_cast<int32_t>(bin) <= sc.bin);
        if (go_left) ++n_left;
      }
      int32_t lp = an.start;
      int32_t rp = an.start + n_left;
      double lw = 0.0, lev = 0.0, rw = 0.0, rev = 0.0;
      for (int32_t i = an.start; i < an.end; ++i) {
        const SurvivalRowMult rm = struct_rows[static_cast<size_t>(i)];
        const uint8_t bin = col[rm.desc_row];
        const bool go_left = (bin == kSurvivalMissingBin)
            ? (sc.def_left != 0u)
            : (static_cast<int32_t>(bin) <= sc.bin);
        const double w = binned.weight[static_cast<size_t>(rm.desc_row)] *
                         static_cast<double>(rm.mult);
        const double ev = (binned.event[static_cast<size_t>(rm.desc_row)] != 0u) ? w : 0.0;
        if (go_left) {
          next_rows[static_cast<size_t>(lp++)] = rm;
          lw += w;
          lev += ev;
        } else {
          next_rows[static_cast<size_t>(rp++)] = rm;
          rw += w;
          rev += ev;
        }
      }
      std::copy(next_rows.begin() + an.start, next_rows.begin() + an.end,
                struct_rows.begin() + an.start);

      next_level.push_back({left_id, an.start, an.start + n_left, lw, lev});
      next_level.push_back({right_id, an.start + n_left, an.end, rw, rev});
    }
    cur_level.swap(next_level);
  }

  // 4. Assign dense local leaf IDs [0 .. num_leaves - 1].
  const size_t n_nodes = out->node_feature.size();
  out->node_leaf_local_id.assign(n_nodes, -1);
  int32_t leaf_cnt = 0;
  for (size_t u = 0; u < n_nodes; ++u) {
    if (out->node_feature[u] < 0) {
      out->node_leaf_local_id[u] = leaf_cnt++;
    }
  }
  out->num_leaves = leaf_cnt;

  // 5. Populate exact uncoarsened Nelson-Aalen CHF and Kaplan-Meier curves per leaf.
  // In honest mode, estimation uses ONLY est_rows with ancestor backoff (never struct_rows).
  const std::vector<SurvivalRowMult>& leaf_src = (cfg.honest != 0) ? est_rows : struct_rows;
  PopulateTreeLeafCurvesWithAncestorBackoff(
      binned, out->node_feature, node_split_bin, out->node_default_left,
      out->node_left, out->node_right, out->node_leaf_local_id,
      leaf_cnt, leaf_src, &out->leaf_chf, &out->leaf_surv, &out->leaf_mortality);
}

void FinalizeOOBFromModel(const SurvivalBinnedData& binned,
                          const SurvivalForestConfig& cfg,
                          const std::vector<int32_t>& tree_attempts,
                          const double* time,
                          const uint8_t* event,
                          const double* sample_weight,
                          const float* data_row_major,
                          int32_t num_threads,
                          SurvivalForestModel* model) {
  if (cfg.compute_oob == 0) {
    model->has_oob = false;
    model->oob_risk.clear();
    model->oob_c_index = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t T = model->num_trees;

  std::vector<double> oob_sum(static_cast<size_t>(nrow), 0.0);
  std::vector<int32_t> oob_cnt(static_cast<size_t>(nrow), 0);

  const int32_t n_threads = ResolveNumThreads(num_threads);
  std::vector<std::vector<double>> thr_sum(static_cast<size_t>(n_threads),
                                           std::vector<double>(static_cast<size_t>(nrow), 0.0));
  std::vector<std::vector<int32_t>> thr_cnt(static_cast<size_t>(n_threads),
                                            std::vector<int32_t>(static_cast<size_t>(nrow), 0));

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
  for (int32_t t = 0; t < T; ++t) {
    OMP_LOOP_EX_BEGIN();
    // If tree t used the all-rows fallback, every positive-weight row was in-bag; skip for OOB.
    if (tree_attempts[static_cast<size_t>(t)] < 0) continue;

    const int tid = omp_get_thread_num();
    auto& lsum = thr_sum[static_cast<size_t>(tid)];
    auto& lcnt = thr_cnt[static_cast<size_t>(tid)];

    std::vector<SurvivalRowMult> dummy_s, dummy_e;
    std::vector<uint8_t> in_bag;
    int32_t attempt_check = 0;
    SampleTreeRowsDeterministic(binned, cfg, t, &dummy_s, &dummy_e, &in_bag, &attempt_check);

    const int32_t base = model->tree_node_offsets[static_cast<size_t>(t)];
    for (int32_t orig = 0; orig < nrow; ++orig) {
      if (in_bag[static_cast<size_t>(orig)] != 0u) continue;
      if (!(binned.weight[static_cast<size_t>(binned.orig_to_desc[static_cast<size_t>(orig)])] > 0.0)) {
        continue;
      }
      const float* row = data_row_major + static_cast<size_t>(orig) * static_cast<size_t>(ncol);
      int32_t node = 0;
      while (model->node_feature[static_cast<size_t>(base + node)] >= 0) {
        const int32_t gidx = base + node;
        const float v = row[model->node_feature[static_cast<size_t>(gidx)]];
        const bool go_left = std::isnan(v)
            ? (model->node_default_left[static_cast<size_t>(gidx)] != 0u)
            : (v <= model->node_threshold[static_cast<size_t>(gidx)]);
        node = go_left ? model->node_left[static_cast<size_t>(gidx)]
                       : model->node_right[static_cast<size_t>(gidx)];
      }
      const int32_t lid = model->node_leaf_id[static_cast<size_t>(base + node)];
      lsum[static_cast<size_t>(orig)] += model->leaf_mortality[static_cast<size_t>(lid)];
      lcnt[static_cast<size_t>(orig)] += 1;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  for (int32_t tid = 0; tid < n_threads; ++tid) {
    for (int32_t i = 0; i < nrow; ++i) {
      oob_sum[static_cast<size_t>(i)] += thr_sum[static_cast<size_t>(tid)][static_cast<size_t>(i)];
      oob_cnt[static_cast<size_t>(i)] += thr_cnt[static_cast<size_t>(tid)][static_cast<size_t>(i)];
    }
  }

  model->oob_risk.resize(static_cast<size_t>(nrow));
  std::vector<double> valid_t;
  std::vector<uint8_t> valid_e;
  std::vector<double> valid_r;
  std::vector<double> valid_w;
  valid_t.reserve(static_cast<size_t>(nrow));
  valid_e.reserve(static_cast<size_t>(nrow));
  valid_r.reserve(static_cast<size_t>(nrow));
  if (sample_weight != nullptr) valid_w.reserve(static_cast<size_t>(nrow));

  for (int32_t i = 0; i < nrow; ++i) {
    if (oob_cnt[static_cast<size_t>(i)] > 0) {
      const double r = oob_sum[static_cast<size_t>(i)] /
                       static_cast<double>(oob_cnt[static_cast<size_t>(i)]);
      model->oob_risk[static_cast<size_t>(i)] = r;
      valid_t.push_back(time[i]);
      valid_e.push_back(event[i]);
      valid_r.push_back(r);
      if (sample_weight != nullptr) valid_w.push_back(sample_weight[i]);
    } else {
      model->oob_risk[static_cast<size_t>(i)] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  model->has_oob = true;
  if (valid_t.size() >= 2) {
    model->oob_c_index = ComputeSurvivalConcordanceIndex(
        valid_t.data(), valid_e.data(), valid_r.data(),
        (sample_weight != nullptr) ? valid_w.data() : nullptr,
        static_cast<int64_t>(valid_t.size()));
  } else {
    model->oob_c_index = std::numeric_limits<double>::quiet_NaN();
  }
}

template <typename T>
void WriteScalar(std::string* out, const T& v) {
  out->append(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
void WriteVec(std::string* out, const std::vector<T>& vec) {
  const uint64_t n = static_cast<uint64_t>(vec.size());
  WriteScalar(out, n);
  if (n > 0) {
    out->append(reinterpret_cast<const char*>(vec.data()), n * sizeof(T));
  }
}

template <typename T>
bool ReadScalar(const char* buf, size_t len, size_t* pos, T* out) {
  if (sizeof(T) > len - *pos) return false;
  std::memcpy(out, buf + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

template <typename T>
bool ReadVec(const char* buf, size_t len, size_t* pos, std::vector<T>* out) {
  uint64_t n = 0;
  if (!ReadScalar(buf, len, pos, &n)) return false;
  const size_t rem = len - *pos;
  if (n > rem / sizeof(T)) return false;
  out->resize(static_cast<size_t>(n));
  if (n > 0) {
    std::memcpy(out->data(), buf + *pos, static_cast<size_t>(n) * sizeof(T));
    *pos += static_cast<size_t>(n) * sizeof(T);
  }
  return true;
}

}  // namespace

void BuildSurvivalBlockPlan(const SurvivalForestConfig& cfg,
                            int32_t ncol,
                            SurvivalBlockPlan* out_plan) {
  out_plan->enabled = false;
  out_plan->ncol = ncol;
  out_plan->block_features.clear();
  out_plan->block_mtry.clear();
  out_plan->feat_weight.assign(static_cast<size_t>(ncol), 1.0);

  if (cfg.feature_blocks.empty()) {
    out_plan->total_mtry = ResolveMtry(ncol, cfg.colsample_fraction);
    return;
  }
  if (static_cast<int32_t>(cfg.feature_blocks.size()) != ncol) {
    Log::Fatal("FitSurvivalForest: feature_blocks length (%zu) must equal ncol (%d).",
               cfg.feature_blocks.size(), ncol);
  }
  int32_t max_blk = -1;
  for (int32_t f = 0; f < ncol; ++f) {
    const int32_t b = cfg.feature_blocks[static_cast<size_t>(f)];
    if (b < 0) {
      Log::Fatal("FitSurvivalForest: feature_blocks[%d] must be >= 0 (got %d).", f, b);
    }
    if (b > max_blk) max_blk = b;
  }
  const int32_t num_blocks = max_blk + 1;
  out_plan->block_features.resize(static_cast<size_t>(num_blocks));
  for (int32_t f = 0; f < ncol; ++f) {
    out_plan->block_features[static_cast<size_t>(cfg.feature_blocks[static_cast<size_t>(f)])]
        .push_back(f);
  }

  std::vector<double> bw(static_cast<size_t>(num_blocks), 1.0);
  if (!cfg.block_weights.empty()) {
    if (static_cast<int32_t>(cfg.block_weights.size()) != num_blocks) {
      Log::Fatal("FitSurvivalForest: block_weights length (%zu) must equal num_blocks (%d).",
                 cfg.block_weights.size(), num_blocks);
    }
    bool any_pos = false;
    for (int32_t b = 0; b < num_blocks; ++b) {
      const double w = cfg.block_weights[static_cast<size_t>(b)];
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("FitSurvivalForest: block_weights[%d] must be finite and >= 0 (got %g).", b, w);
      }
      if (w > 0.0 && !out_plan->block_features[static_cast<size_t>(b)].empty()) {
        any_pos = true;
      }
      bw[static_cast<size_t>(b)] = w;
    }
    if (!any_pos) {
      Log::Fatal("FitSurvivalForest: at least one non-empty block must have block_weight > 0.");
    }
  }
  for (int32_t f = 0; f < ncol; ++f) {
    out_plan->feat_weight[static_cast<size_t>(f)] =
        bw[static_cast<size_t>(cfg.feature_blocks[static_cast<size_t>(f)])];
  }

  out_plan->block_mtry.resize(static_cast<size_t>(num_blocks), 0);
  if (!cfg.block_mtry.empty()) {
    if (static_cast<int32_t>(cfg.block_mtry.size()) != num_blocks) {
      Log::Fatal("FitSurvivalForest: block_mtry length (%zu) must equal num_blocks (%d).",
                 cfg.block_mtry.size(), num_blocks);
    }
    for (int32_t b = 0; b < num_blocks; ++b) {
      const int32_t bsz = static_cast<int32_t>(out_plan->block_features[static_cast<size_t>(b)].size());
      const int32_t bm = cfg.block_mtry[static_cast<size_t>(b)];
      if (bm < 0 || bm > bsz) {
        Log::Fatal("FitSurvivalForest: block_mtry[%d] (%d) must be in [0, %d].", b, bm, bsz);
      }
      out_plan->block_mtry[static_cast<size_t>(b)] = bm;
    }
  } else {
    for (int32_t b = 0; b < num_blocks; ++b) {
      const int32_t bsz = static_cast<int32_t>(out_plan->block_features[static_cast<size_t>(b)].size());
      if (bsz > 0) {
        out_plan->block_mtry[static_cast<size_t>(b)] = ResolveMtry(bsz, cfg.colsample_fraction);
      }
    }
  }

  int32_t total_mtry = 0;
  for (int32_t bm : out_plan->block_mtry) total_mtry += bm;
  if (total_mtry <= 0) {
    Log::Fatal("FitSurvivalForest: total sampled features across blocks must be > 0.");
  }
  out_plan->total_mtry = total_mtry;
  out_plan->enabled = true;
}

void SampleNodeFeaturesDeterministic(uint32_t key_lo, uint32_t key_hi,
                                     int32_t tree_id, int32_t node_id,
                                     const SurvivalBlockPlan& plan,
                                     int32_t* out_feats,
                                     std::vector<std::pair<uint32_t, int32_t>>* scratch) {
  if (!plan.enabled) {
    const int32_t ncol = plan.ncol;
    const int32_t mtry = plan.total_mtry;
    if (mtry >= ncol) {
      for (int32_t f = 0; f < ncol; ++f) out_feats[f] = f;
      return;
    }
    scratch->resize(static_cast<size_t>(ncol));
    for (int32_t f = 0; f < ncol; ++f) {
      const uint32_t h = SurvivalMath::SFPhiloxU32(
          key_lo, key_hi,
          static_cast<uint32_t>(tree_id),
          static_cast<uint32_t>(node_id),
          static_cast<uint32_t>(f),
          SurvivalMath::kDomainColSample);
      (*scratch)[static_cast<size_t>(f)] = {h, f};
    }
    std::nth_element(scratch->begin(), scratch->begin() + mtry, scratch->end());
    for (int32_t i = 0; i < mtry; ++i) {
      out_feats[i] = (*scratch)[static_cast<size_t>(i)].second;
    }
    std::sort(out_feats, out_feats + mtry);
    return;
  }

  int32_t pos = 0;
  const size_t n_blocks = plan.block_features.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    const auto& feats = plan.block_features[b];
    const int32_t bm = plan.block_mtry[b];
    if (bm <= 0 || feats.empty()) continue;
    const int32_t bsz = static_cast<int32_t>(feats.size());
    if (bm >= bsz) {
      for (int32_t f : feats) out_feats[pos++] = f;
    } else {
      scratch->resize(static_cast<size_t>(bsz));
      for (int32_t i = 0; i < bsz; ++i) {
        const int32_t f = feats[static_cast<size_t>(i)];
        const uint32_t h = SurvivalMath::SFPhiloxU32(
            key_lo, key_hi,
            static_cast<uint32_t>(tree_id),
            static_cast<uint32_t>(node_id),
            static_cast<uint32_t>(f),
            SurvivalMath::kDomainColSample);
        (*scratch)[static_cast<size_t>(i)] = {h, f};
      }
      std::nth_element(scratch->begin(), scratch->begin() + bm, scratch->end());
      for (int32_t i = 0; i < bm; ++i) {
        out_feats[pos++] = (*scratch)[static_cast<size_t>(i)].second;
      }
    }
  }
  std::sort(out_feats, out_feats + pos);
}

void ComputeExactSurvivalCurve(const SurvivalBinnedData& binned,
                               const SurvivalRowMult* rows,
                               int32_t n_rows,
                               float* out_chf,
                               float* out_surv,
                               double* out_mortality) {
  const int32_t M = binned.num_times;
  if (n_rows <= 0) {
    for (int32_t m = 0; m < M; ++m) {
      out_chf[m] = 0.0f;
      out_surv[m] = 1.0f;
    }
    *out_mortality = 0.0;
    return;
  }

  // Pass 1 (descending time order): compute exact (Y_k, d_k) at every distinct event time.
  struct EventStep {
    double t;
    double d;
    double Y;
  };
  std::vector<EventStep> steps;
  steps.reserve(static_cast<size_t>(std::min<int32_t>(n_rows, 256)));

  double Y_running = 0.0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = binned.time_group[static_cast<size_t>(rows[i].desc_row)];
    const double t = binned.desc_time[static_cast<size_t>(rows[i].desc_row)];
    double d_k = 0.0;
    int32_t end = i;
    while (end < n_rows && binned.time_group[static_cast<size_t>(rows[end].desc_row)] == tg) {
      const int32_t r = rows[end].desc_row;
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[end].mult);
      Y_running += w;
      if (binned.event[static_cast<size_t>(r)] != 0u) d_k += w;
      ++end;
    }
    if (d_k > 0.0 && Y_running > SurvivalMath::kEps) {
      steps.push_back({t, d_k, Y_running});
    }
    i = end;
  }

  // Pass 2 (ascending time order): exact Nelson-Aalen & Kaplan-Meier sampled onto binned.time_grid.
  double cum_h = 0.0;
  double surv = 1.0;
  double mort = 0.0;
  int32_t s_idx = static_cast<int32_t>(steps.size()) - 1;
  for (int32_t m = 0; m < M; ++m) {
    const double knot = binned.time_grid[static_cast<size_t>(m)];
    while (s_idx >= 0 && steps[static_cast<size_t>(s_idx)].t <= knot) {
      const auto& st = steps[static_cast<size_t>(s_idx)];
      const double haz = st.d / st.Y;
      cum_h += haz;
      const double ratio = std::min<double>(1.0, std::max<double>(0.0, haz));
      surv *= (1.0 - ratio);
      if (surv < 0.0) surv = 0.0;
      --s_idx;
    }
    const float hf = static_cast<float>(cum_h);
    const float sf = static_cast<float>(surv);
    out_chf[m] = hf;
    out_surv[m] = sf;
    mort += static_cast<double>(hf);
  }
  *out_mortality = mort;
}

void PopulateTreeLeafCurvesWithAncestorBackoff(
    const SurvivalBinnedData& binned,
    const std::vector<int32_t>& node_feature,
    const std::vector<int32_t>& node_split_bin,
    const std::vector<uint8_t>& node_default_left,
    const std::vector<int32_t>& node_left,
    const std::vector<int32_t>& node_right,
    const std::vector<int32_t>& node_leaf_local_id,
    int32_t num_leaves,
    const std::vector<SurvivalRowMult>& est_rows,
    std::vector<float>* leaf_chf,
    std::vector<float>* leaf_surv,
    std::vector<double>* leaf_mortality) {
  const int32_t M = binned.num_times;
  const size_t n_nodes = node_feature.size();
  leaf_chf->assign(static_cast<size_t>(num_leaves) * static_cast<size_t>(M), 0.0f);
  leaf_surv->assign(static_cast<size_t>(num_leaves) * static_cast<size_t>(M), 1.0f);
  leaf_mortality->assign(static_cast<size_t>(num_leaves), 0.0);

  // Build parent pointers for strict ancestor backoff.
  std::vector<int32_t> parent(n_nodes, -1);
  for (size_t u = 0; u < n_nodes; ++u) {
    if (node_feature[u] >= 0) {
      parent[static_cast<size_t>(node_left[u])] = static_cast<int32_t>(u);
      parent[static_cast<size_t>(node_right[u])] = static_cast<int32_t>(u);
    }
  }

  // Bucket estimation rows (already strictly descending in time) by leaf node.
  std::vector<std::vector<SurvivalRowMult>> leaf_buckets(static_cast<size_t>(num_leaves));
  std::vector<int32_t> leaf_to_node(static_cast<size_t>(num_leaves), 0);
  for (size_t u = 0; u < n_nodes; ++u) {
    if (node_leaf_local_id[u] >= 0) {
      leaf_to_node[static_cast<size_t>(node_leaf_local_id[u])] = static_cast<int32_t>(u);
    }
  }
  for (const auto& rm : est_rows) {
    if (!(binned.weight[static_cast<size_t>(rm.desc_row)] > 0.0)) continue;
    const int32_t node = TraverseBinnedTreeByBin(
        node_feature, node_split_bin, node_default_left, node_left, node_right,
        binned, rm.desc_row);
    const int32_t lid = node_leaf_local_id[static_cast<size_t>(node)];
    leaf_buckets[static_cast<size_t>(lid)].push_back(rm);
  }

  bool any_empty = false;
  for (int32_t l = 0; l < num_leaves; ++l) {
    const auto& bucket = leaf_buckets[static_cast<size_t>(l)];
    if (!bucket.empty()) {
      const size_t base = static_cast<size_t>(l) * static_cast<size_t>(M);
      ComputeExactSurvivalCurve(binned, bucket.data(), static_cast<int32_t>(bucket.size()),
                                leaf_chf->data() + base, leaf_surv->data() + base,
                                &(*leaf_mortality)[static_cast<size_t>(l)]);
    } else {
      any_empty = true;
    }
  }

  if (!any_empty) return;

  // Strict ancestor backoff using ONLY est_rows (never struct_rows):
  // Collect estimation rows at every internal ancestor node in descending time order.
  std::vector<std::vector<SurvivalRowMult>> node_buckets(n_nodes);
  for (const auto& rm : est_rows) {
    if (!(binned.weight[static_cast<size_t>(rm.desc_row)] > 0.0)) continue;
    int32_t node = 0;
    while (true) {
      node_buckets[static_cast<size_t>(node)].push_back(rm);
      if (node_feature[static_cast<size_t>(node)] < 0) break;
      const int32_t f = node_feature[static_cast<size_t>(node)];
      const uint8_t bin = binned.binned_cols[static_cast<size_t>(f) * static_cast<size_t>(binned.nrow) +
                                             static_cast<size_t>(rm.desc_row)];
      const bool go_left = (bin == kSurvivalMissingBin)
          ? (node_default_left[static_cast<size_t>(node)] != 0u)
          : (static_cast<int32_t>(bin) <= node_split_bin[static_cast<size_t>(node)]);
      node = go_left ? node_left[static_cast<size_t>(node)]
                     : node_right[static_cast<size_t>(node)];
    }
  }

  for (int32_t l = 0; l < num_leaves; ++l) {
    if (!leaf_buckets[static_cast<size_t>(l)].empty()) continue;
    int32_t ancestor = parent[static_cast<size_t>(leaf_to_node[static_cast<size_t>(l)])];
    while (ancestor >= 0 && node_buckets[static_cast<size_t>(ancestor)].empty()) {
      ancestor = parent[static_cast<size_t>(ancestor)];
    }
    const size_t base = static_cast<size_t>(l) * static_cast<size_t>(M);
    if (ancestor >= 0 && !node_buckets[static_cast<size_t>(ancestor)].empty()) {
      const auto& ab = node_buckets[static_cast<size_t>(ancestor)];
      ComputeExactSurvivalCurve(binned, ab.data(), static_cast<int32_t>(ab.size()),
                                leaf_chf->data() + base, leaf_surv->data() + base,
                                &(*leaf_mortality)[static_cast<size_t>(l)]);
    } else {
      std::memcpy(leaf_chf->data() + base, binned.root_chf.data(),
                  static_cast<size_t>(M) * sizeof(float));
      std::memcpy(leaf_surv->data() + base, binned.root_surv.data(),
                  static_cast<size_t>(M) * sizeof(float));
      (*leaf_mortality)[static_cast<size_t>(l)] = binned.root_mortality;
    }
  }
}

void SampleTreeRowsDeterministic(const SurvivalBinnedData& binned,
                                 const SurvivalForestConfig& cfg,
                                 int32_t tree_id,
                                 std::vector<SurvivalRowMult>* out_struct_rows,
                                 std::vector<SurvivalRowMult>* out_est_rows,
                                 std::vector<uint8_t>* out_in_bag_orig,
                                 int32_t* out_attempt) {
  const int32_t nrow = binned.nrow;
  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const uint64_t sub_thresh = (cfg.bootstrap == 0)
      ? ((cfg.subsample_fraction >= 1.0)
             ? (1ULL << 32)
             : static_cast<uint64_t>(std::floor(cfg.subsample_fraction * 4294967296.0)))
      : (1ULL << 32);
  const uint64_t est_thresh = (cfg.honest != 0)
      ? static_cast<uint64_t>(std::floor(cfg.honest_fraction * 4294967296.0))
      : 0ULL;

  std::vector<int32_t> mult_by_desc(static_cast<size_t>(nrow), 0);

  for (int32_t attempt = 0; attempt < kSurvivalMaxSampleRetries; ++attempt) {
    std::fill(mult_by_desc.begin(), mult_by_desc.end(), 0);
    if (cfg.bootstrap != 0) {
      for (int32_t k = 0; k < nrow; ++k) {
        const uint32_t h = SurvivalMath::SFPhiloxU32(
            key_lo, key_hi, static_cast<uint32_t>(tree_id), static_cast<uint32_t>(k),
            static_cast<uint32_t>(attempt), SurvivalMath::kDomainBootstrap);
        const int32_t orig = static_cast<int32_t>(
            SurvivalMath::SFMapRange(h, static_cast<uint32_t>(nrow)));
        const int32_t d = binned.orig_to_desc[static_cast<size_t>(orig)];
        if (binned.weight[static_cast<size_t>(d)] > 0.0) {
          ++mult_by_desc[static_cast<size_t>(d)];
        }
      }
    } else {
      for (int32_t d = 0; d < nrow; ++d) {
        if (!(binned.weight[static_cast<size_t>(d)] > 0.0)) continue;
        const int32_t orig = binned.desc_to_orig[static_cast<size_t>(d)];
        if (sub_thresh >= (1ULL << 32)) {
          mult_by_desc[static_cast<size_t>(d)] = 1;
        } else {
          const uint32_t hs = SurvivalMath::SFPhiloxU32(
              key_lo, key_hi, static_cast<uint32_t>(tree_id), static_cast<uint32_t>(orig),
              static_cast<uint32_t>(attempt), SurvivalMath::kDomainSubsample);
          if (static_cast<uint64_t>(hs) < sub_thresh) {
            mult_by_desc[static_cast<size_t>(d)] = 1;
          }
        }
      }
    }

    out_struct_rows->clear();
    out_est_rows->clear();
    for (int32_t d = 0; d < nrow; ++d) {
      const int32_t m = mult_by_desc[static_cast<size_t>(d)];
      if (m <= 0) continue;
      if (cfg.honest != 0) {
        const int32_t orig = binned.desc_to_orig[static_cast<size_t>(d)];
        const uint32_t he = SurvivalMath::SFPhiloxU32(
            key_lo, key_hi, static_cast<uint32_t>(tree_id), static_cast<uint32_t>(orig),
            static_cast<uint32_t>(attempt), SurvivalMath::kDomainHonest);
        if (static_cast<uint64_t>(he) < est_thresh) {
          out_est_rows->push_back({d, m});
        } else {
          out_struct_rows->push_back({d, m});
        }
      } else {
        out_struct_rows->push_back({d, m});
      }
    }

    const bool valid = (cfg.honest != 0)
        ? (!out_struct_rows->empty() && !out_est_rows->empty())
        : (!out_struct_rows->empty());
    if (valid) {
      *out_attempt = attempt;
      if (out_in_bag_orig != nullptr) {
        out_in_bag_orig->assign(static_cast<size_t>(nrow), 0u);
        for (int32_t d = 0; d < nrow; ++d) {
          if (mult_by_desc[static_cast<size_t>(d)] > 0) {
            (*out_in_bag_orig)[static_cast<size_t>(binned.desc_to_orig[static_cast<size_t>(d)])] = 1u;
          }
        }
      }
      return;
    }
  }

  // Deterministic fallback when all retries are degenerate: mark attempt = -1 (all positive rows in-bag
  // so OOB never leaks them), and in honest mode partition positive rows into strictly disjoint halves.
  *out_attempt = -1;
  out_struct_rows->clear();
  out_est_rows->clear();
  if (out_in_bag_orig != nullptr) {
    out_in_bag_orig->assign(static_cast<size_t>(nrow), 0u);
  }
  if (cfg.honest != 0) {
    std::vector<std::pair<uint32_t, int32_t>> pos_order;
    for (int32_t d = 0; d < nrow; ++d) {
      if (!(binned.weight[static_cast<size_t>(d)] > 0.0)) continue;
      const int32_t orig = binned.desc_to_orig[static_cast<size_t>(d)];
      const uint32_t h = SurvivalMath::SFPhiloxU32(
          key_lo, key_hi, static_cast<uint32_t>(tree_id), static_cast<uint32_t>(orig),
          0xFFFFFFFFu, SurvivalMath::kDomainHonest);
      pos_order.push_back({h, d});
      if (out_in_bag_orig != nullptr) (*out_in_bag_orig)[static_cast<size_t>(orig)] = 1u;
    }
    std::sort(pos_order.begin(), pos_order.end());
    const size_t n_est = std::max<size_t>(
        1, std::min<size_t>(pos_order.size() - 1,
                            static_cast<size_t>(std::llround(cfg.honest_fraction *
                                                             static_cast<double>(pos_order.size())))));
    std::vector<uint8_t> is_est_desc(static_cast<size_t>(nrow), 0u);
    for (size_t i = 0; i < n_est; ++i) {
      is_est_desc[static_cast<size_t>(pos_order[i].second)] = 1u;
    }
    for (int32_t d = 0; d < nrow; ++d) {
      if (!(binned.weight[static_cast<size_t>(d)] > 0.0)) continue;
      if (is_est_desc[static_cast<size_t>(d)] != 0u) {
        out_est_rows->push_back({d, 1});
      } else {
        out_struct_rows->push_back({d, 1});
      }
    }
  } else {
    for (int32_t d = 0; d < nrow; ++d) {
      if (binned.weight[static_cast<size_t>(d)] > 0.0) {
        out_struct_rows->push_back({d, 1});
        if (out_in_bag_orig != nullptr) {
          (*out_in_bag_orig)[static_cast<size_t>(binned.desc_to_orig[static_cast<size_t>(d)])] = 1u;
        }
      }
    }
  }
}

void ValidateSurvivalForestModel(const SurvivalForestModel& model, const char* context) {
  if (model.num_trees <= 0 || model.num_trees > 100000 ||
      model.num_features <= 0 ||
      model.num_times <= 0 || model.num_times > kSurvivalMaxTimeGridCap ||
      model.num_leaves_total <= 0) {
    Log::Fatal("%s: invalid dimensions (trees=%d, features=%d, times=%d, leaves=%d).",
               context, model.num_trees, model.num_features,
               model.num_times, model.num_leaves_total);
  }
  if (model.time_grid.size() != static_cast<size_t>(model.num_times)) {
    Log::Fatal("%s: time_grid size mismatch.", context);
  }
  for (int32_t m = 0; m < model.num_times; ++m) {
    const double t = model.time_grid[static_cast<size_t>(m)];
    if (!std::isfinite(t) || t < 0.0) {
      Log::Fatal("%s: time_grid[%d] must be finite and >= 0.", context, m);
    }
    if (m > 0 && !(t > model.time_grid[static_cast<size_t>(m - 1)])) {
      Log::Fatal("%s: time_grid must be strictly increasing at index %d.", context, m);
    }
  }
  if (model.tree_node_offsets.size() != static_cast<size_t>(model.num_trees) + 1) {
    Log::Fatal("%s: tree_node_offsets size mismatch.", context);
  }
  if (model.tree_node_offsets[0] != 0) {
    Log::Fatal("%s: tree_node_offsets[0] must be 0.", context);
  }
  const int32_t total_nodes_i32 = model.tree_node_offsets[static_cast<size_t>(model.num_trees)];
  if (total_nodes_i32 < model.num_trees) {
    Log::Fatal("%s: invalid total_nodes=%d.", context, total_nodes_i32);
  }
  const size_t total_nodes = static_cast<size_t>(total_nodes_i32);
  if (model.node_feature.size() != total_nodes ||
      model.node_left.size() != total_nodes ||
      model.node_right.size() != total_nodes ||
      model.node_threshold.size() != total_nodes ||
      model.node_default_left.size() != total_nodes ||
      model.node_leaf_id.size() != total_nodes) {
    Log::Fatal("%s: node array size mismatch (total_nodes=%zu).", context, total_nodes);
  }

  std::vector<uint8_t> leaf_seen(static_cast<size_t>(model.num_leaves_total), 0u);
  int64_t total_leaves_found = 0;
  for (int32_t t = 0; t < model.num_trees; ++t) {
    const int32_t start = model.tree_node_offsets[static_cast<size_t>(t)];
    const int32_t end = model.tree_node_offsets[static_cast<size_t>(t + 1)];
    if (start < 0 || end <= start || end > total_nodes_i32) {
      Log::Fatal("%s: invalid tree_node_offsets for tree %d.", context, t);
    }
    const int32_t n_local = end - start;
    std::vector<int32_t> in_deg(static_cast<size_t>(n_local), 0);
    for (int32_t u = 0; u < n_local; ++u) {
      const int32_t g = start + u;
      const int32_t f = model.node_feature[static_cast<size_t>(g)];
      const int32_t l = model.node_left[static_cast<size_t>(g)];
      const int32_t r = model.node_right[static_cast<size_t>(g)];
      const int32_t lid = model.node_leaf_id[static_cast<size_t>(g)];
      if (f < 0) {
        if (l != -1 || r != -1 || lid < 0 || lid >= model.num_leaves_total) {
          Log::Fatal("%s: invalid leaf node %d in tree %d.", context, u, t);
        }
        if (leaf_seen[static_cast<size_t>(lid)] != 0u) {
          Log::Fatal("%s: duplicate leaf_id %d.", context, lid);
        }
        leaf_seen[static_cast<size_t>(lid)] = 1u;
        ++total_leaves_found;
      } else {
        if (f >= model.num_features ||
            l <= u || l >= n_local || r <= u || r >= n_local || l == r ||
            lid != -1 || !std::isfinite(model.node_threshold[static_cast<size_t>(g)])) {
          Log::Fatal("%s: invalid internal node %d in tree %d.", context, u, t);
        }
        ++in_deg[static_cast<size_t>(l)];
        ++in_deg[static_cast<size_t>(r)];
      }
    }
    if (in_deg[0] != 0) {
      Log::Fatal("%s: root node has non-zero in-degree in tree %d.", context, t);
    }
    for (int32_t u = 1; u < n_local; ++u) {
      if (in_deg[static_cast<size_t>(u)] != 1) {
        Log::Fatal("%s: node %d in tree %d is unreachable or shared (in_deg=%d).",
                   context, u, t, in_deg[static_cast<size_t>(u)]);
      }
    }
  }
  if (total_leaves_found != static_cast<int64_t>(model.num_leaves_total)) {
    Log::Fatal("%s: leaf count mismatch (referenced=%lld, declared=%d).",
               context, static_cast<long long>(total_leaves_found),  // NOLINT(runtime/int)
               model.num_leaves_total);
  }

  const size_t curve_len = static_cast<size_t>(model.num_leaves_total) *
                           static_cast<size_t>(model.num_times);
  if (model.leaf_mortality.size() != static_cast<size_t>(model.num_leaves_total) ||
      model.leaf_chf.size() != curve_len ||
      model.leaf_surv.size() != curve_len) {
    Log::Fatal("%s: leaf curve array size mismatch.", context);
  }
  for (int32_t l = 0; l < model.num_leaves_total; ++l) {
    const double mort = model.leaf_mortality[static_cast<size_t>(l)];
    if (!std::isfinite(mort) || mort < 0.0) {
      Log::Fatal("%s: invalid leaf_mortality[%d].", context, l);
    }
    const size_t base = static_cast<size_t>(l) * static_cast<size_t>(model.num_times);
    double sum_h = 0.0;
    for (int32_t m = 0; m < model.num_times; ++m) {
      const float h = model.leaf_chf[base + static_cast<size_t>(m)];
      const float s = model.leaf_surv[base + static_cast<size_t>(m)];
      if (!std::isfinite(h) || h < 0.0f ||
          !std::isfinite(s) || s < 0.0f || s > 1.0f) {
        Log::Fatal("%s: invalid leaf curve value at leaf %d time %d.", context, l, m);
      }
      if (m > 0) {
        if (h < model.leaf_chf[base + static_cast<size_t>(m - 1)] - 1e-6f ||
            s > model.leaf_surv[base + static_cast<size_t>(m - 1)] + 1e-6f) {
          Log::Fatal("%s: non-monotone leaf curve at leaf %d time %d.", context, l, m);
        }
      }
      sum_h += static_cast<double>(h);
    }
    if (std::fabs(mort - sum_h) > 1e-3 * std::max<double>(1.0, sum_h)) {
      Log::Fatal("%s: leaf_mortality[%d] (%g) inconsistent with sum(leaf_chf) (%g).",
                 context, l, mort, sum_h);
    }
  }
  if (model.feature_importances.size() != static_cast<size_t>(model.num_features)) {
    Log::Fatal("%s: feature_importances size mismatch.", context);
  }
  for (int32_t f = 0; f < model.num_features; ++f) {
    const double imp = model.feature_importances[static_cast<size_t>(f)];
    if (!std::isfinite(imp) || imp < 0.0) {
      Log::Fatal("%s: invalid feature_importances[%d].", context, f);
    }
  }
  if (!model.has_oob && !model.oob_risk.empty()) {
    Log::Fatal("%s: oob_risk must be empty when has_oob is false.", context);
  }
  if (!model.feature_names.empty() &&
      model.feature_names.size() != static_cast<size_t>(model.num_features)) {
    Log::Fatal("%s: feature_names size mismatch.", context);
  }
  for (const auto& nm : model.feature_names) {
    if (nm.size() > static_cast<size_t>(kSurvivalMaxFeatureNameLen)) {
      Log::Fatal("%s: feature_name exceeds maximum length.", context);
    }
  }
}

void FitSurvivalForest(const float* data_row_major,
                       int64_t nrow,
                       int32_t ncol,
                       const double* time,
                       const uint8_t* event,
                       const double* sample_weight,
                       const SurvivalForestConfig& cfg,
                       std::unique_ptr<SurvivalForestModel>* out_model) {
  if (data_row_major == nullptr || time == nullptr || event == nullptr || out_model == nullptr) {
    Log::Fatal("FitSurvivalForest: null pointer argument.");
  }
  ValidateSurvivalForestConfig(cfg, nrow, ncol);

  const int32_t n32 = static_cast<int32_t>(nrow);
  const int32_t num_threads = ResolveNumThreads(cfg.num_threads);

  SurvivalBinnedData binned;
  PreprocessSurvivalDataset(data_row_major, n32, ncol, time, event, sample_weight,
                            cfg, num_threads, &binned);

  auto model = std::make_unique<SurvivalForestModel>();
  model->num_trees = cfg.num_trees;
  model->num_features = ncol;
  model->num_times = binned.num_times;
  model->max_depth = cfg.max_depth;
  model->max_leaves = cfg.max_leaves;
  model->max_bins = cfg.max_bins;
  model->max_time_grid = cfg.max_time_grid;
  model->min_samples_leaf = cfg.min_samples_leaf;
  model->min_events_leaf = cfg.min_events_leaf;
  model->criterion = cfg.criterion;
  model->bootstrap = cfg.bootstrap;
  model->subsample_fraction = cfg.subsample_fraction;
  model->colsample_fraction = cfg.colsample_fraction;
  model->honest = cfg.honest;
  model->honest_fraction = cfg.honest_fraction;
  model->device_id = cfg.gpu_device_id;
  model->seed = cfg.seed;
  model->time_grid = binned.time_grid;
  model->feature_importances.assign(static_cast<size_t>(ncol), 0.0);

  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(cfg.use_cuda, "FitSurvivalForest");
#ifdef USE_METAL
  // Calibrated Metal-only auto routing (explicit device="metal" always runs on Metal):
  // exact logrank/breslow win on Metal for moderate+ workloads, while linear-stat criteria
  // (logrank_score/cindex/maxstat) are CPU-bound by per-node O(n) score prep unless the
  // per-level histogram work is very large.
  if (resolved_dev == SpecializedDevice::kMetal &&
      cfg.use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto)) {
    const bool is_exact_lr =
        (cfg.criterion == kSurvivalCriterionLogRank || cfg.criterion == kSurvivalCriterionBreslow);
    const int64_t work = static_cast<int64_t>(nrow) * static_cast<int64_t>(cfg.num_trees);
    if (is_exact_lr) {
      if (work < 500000LL) {
        resolved_dev = SpecializedDevice::kCPU;
      }
    } else {
      SurvivalBlockPlan auto_plan;
      BuildSurvivalBlockPlan(cfg, ncol, &auto_plan);
      const int64_t hist_work = work * static_cast<int64_t>(std::max<int32_t>(1, auto_plan.total_mtry));
      if (hist_work < 120000000LL) {
        resolved_dev = SpecializedDevice::kCPU;
      }
    }
  }
#endif  // USE_METAL
  std::vector<int32_t> tree_attempts(static_cast<size_t>(cfg.num_trees), 0);

  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    model->trained_on_cuda = true;
    FitSurvivalForestCUDA(binned, cfg, num_threads, model.get(), &tree_attempts);
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    model->trained_on_cuda = false;
    FitSurvivalForestMetal(binned, cfg, num_threads, model.get(), &tree_attempts);
#endif
  } else {
    model->trained_on_cuda = false;
    SurvivalBlockPlan block_plan;
    BuildSurvivalBlockPlan(cfg, ncol, &block_plan);
    std::vector<BuiltTree> trees(static_cast<size_t>(cfg.num_trees));

    OMP_INIT_EX();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
    for (int32_t t = 0; t < cfg.num_trees; ++t) {
      OMP_LOOP_EX_BEGIN();
      BuildSingleTreeCPU(binned, cfg, block_plan, t, &trees[static_cast<size_t>(t)]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    // Checked 64-bit accumulation before packing into compact CSR forest arrays.
    model->tree_node_offsets.resize(static_cast<size_t>(cfg.num_trees) + 1, 0);
    int64_t total_nodes_64 = 0;
    int64_t total_leaves_64 = 0;
    for (int32_t t = 0; t < cfg.num_trees; ++t) {
      tree_attempts[static_cast<size_t>(t)] = trees[static_cast<size_t>(t)].sample_attempt;
      model->tree_node_offsets[static_cast<size_t>(t)] = static_cast<int32_t>(total_nodes_64);
      total_nodes_64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].node_feature.size());
      total_leaves_64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].num_leaves);
      if (total_nodes_64 > std::numeric_limits<int32_t>::max() ||
          total_leaves_64 > std::numeric_limits<int32_t>::max()) {
        Log::Fatal("FitSurvivalForest: forest exceeds int32 node/leaf CSR capacity.");
      }
    }
    model->tree_node_offsets[static_cast<size_t>(cfg.num_trees)] =
        static_cast<int32_t>(total_nodes_64);
    model->num_leaves_total = static_cast<int32_t>(total_leaves_64);

    const size_t total_nodes = static_cast<size_t>(total_nodes_64);
    const size_t total_leaves = static_cast<size_t>(total_leaves_64);
    const size_t M = static_cast<size_t>(binned.num_times);
    model->node_feature.resize(total_nodes);
    model->node_left.resize(total_nodes);
    model->node_right.resize(total_nodes);
    model->node_threshold.resize(total_nodes);
    model->node_default_left.resize(total_nodes);
    model->node_leaf_id.resize(total_nodes);
    model->leaf_mortality.resize(total_leaves);
    model->leaf_chf.resize(total_leaves * M);
    model->leaf_surv.resize(total_leaves * M);

    int64_t leaf_offset = 0;
    for (int32_t t = 0; t < cfg.num_trees; ++t) {
      const auto& tr = trees[static_cast<size_t>(t)];
      const size_t node_off = static_cast<size_t>(model->tree_node_offsets[static_cast<size_t>(t)]);
      const size_t nn = tr.node_feature.size();
      std::memcpy(model->node_feature.data() + node_off, tr.node_feature.data(),
                  nn * sizeof(int32_t));
      std::memcpy(model->node_left.data() + node_off, tr.node_left.data(),
                  nn * sizeof(int32_t));
      std::memcpy(model->node_right.data() + node_off, tr.node_right.data(),
                  nn * sizeof(int32_t));
      std::memcpy(model->node_threshold.data() + node_off, tr.node_threshold.data(),
                  nn * sizeof(float));
      std::memcpy(model->node_default_left.data() + node_off, tr.node_default_left.data(),
                  nn * sizeof(uint8_t));
      for (size_t u = 0; u < nn; ++u) {
        const int32_t lid = tr.node_leaf_local_id[u];
        model->node_leaf_id[node_off + u] =
            (lid >= 0) ? static_cast<int32_t>(leaf_offset + lid) : -1;
      }
      const size_t loff = static_cast<size_t>(leaf_offset);
      const size_t nl = static_cast<size_t>(tr.num_leaves);
      std::memcpy(model->leaf_mortality.data() + loff, tr.leaf_mortality.data(),
                  nl * sizeof(double));
      std::memcpy(model->leaf_chf.data() + loff * M, tr.leaf_chf.data(), nl * M * sizeof(float));
      std::memcpy(model->leaf_surv.data() + loff * M, tr.leaf_surv.data(), nl * M * sizeof(float));
      leaf_offset += tr.num_leaves;
      for (int32_t f = 0; f < ncol; ++f) {
        model->feature_importances[static_cast<size_t>(f)] += tr.feat_imp[static_cast<size_t>(f)];
      }
    }
  }

  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }

  FinalizeOOBFromModel(binned, cfg, tree_attempts, time, event, sample_weight, data_row_major,
                       num_threads, model.get());

  ValidateSurvivalForestModel(*model, "FitSurvivalForest");
  *out_model = std::move(model);
}

void PredictSurvivalForestRisk(const SurvivalForestModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               int32_t ncol,
                               int32_t use_cuda,
                               int32_t num_threads,
                               double* out_risk) {
  if (nrow < 0 || ncol != model.num_features) {
    Log::Fatal("PredictSurvivalForestRisk: invalid shape (nrow=%lld, ncol=%d, expected ncol=%d).",
               static_cast<long long>(nrow), ncol, model.num_features);  // NOLINT(runtime/int)
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "PredictSurvivalForestRisk");
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal &&
      use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      static_cast<int64_t>(nrow) * static_cast<int64_t>(model.num_trees) < 200000LL) {
    resolved_dev = SpecializedDevice::kCPU;
  }
#endif  // USE_METAL
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_risk == nullptr) {
    Log::Fatal("PredictSurvivalForestRisk: null pointer argument.");
  }
  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    PredictSurvivalForestRiskCUDA(model, data_row_major, nrow, ncol, out_risk);
    return;
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    PredictSurvivalForestRiskMetal(model, data_row_major, nrow, ncol, out_risk);
    return;
#endif
  }

  const int32_t T = model.num_trees;
  const double inv_T = 1.0 / static_cast<double>(T);
  const int32_t n_threads = ResolveNumThreads(num_threads);
  (void)n_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    double sum_risk = 0.0;
    for (int32_t t = 0; t < T; ++t) {
      const int32_t base = model.tree_node_offsets[static_cast<size_t>(t)];
      int32_t node = 0;
      while (true) {
        const int32_t g = base + node;
        const int32_t f = model.node_feature[static_cast<size_t>(g)];
        if (f < 0) {
          sum_risk += model.leaf_mortality[static_cast<size_t>(model.node_leaf_id[static_cast<size_t>(g)])];
          break;
        }
        const float v = row[f];
        const bool go_left = std::isnan(v)
            ? (model.node_default_left[static_cast<size_t>(g)] != 0u)
            : (v <= model.node_threshold[static_cast<size_t>(g)]);
        node = go_left ? model.node_left[static_cast<size_t>(g)]
                       : model.node_right[static_cast<size_t>(g)];
      }
    }
    out_risk[r] = sum_risk * inv_T;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

namespace {

void PredictSurvivalForestCurveCPU(const SurvivalForestModel& model,
                                   const float* data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   bool survival_mode,
                                   int32_t num_threads,
                                   double* out_curve) {
  const int32_t T = model.num_trees;
  const int32_t M = model.num_times;
  const double inv_T = 1.0 / static_cast<double>(T);
  const float* leaf_table = survival_mode ? model.leaf_surv.data() : model.leaf_chf.data();
  const int32_t n_threads = ResolveNumThreads(num_threads);
  (void)n_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    double* dst = out_curve + static_cast<size_t>(r) * static_cast<size_t>(M);
    for (int32_t m = 0; m < M; ++m) dst[m] = 0.0;
    for (int32_t t = 0; t < T; ++t) {
      const int32_t base = model.tree_node_offsets[static_cast<size_t>(t)];
      int32_t node = 0;
      while (true) {
        const int32_t g = base + node;
        const int32_t f = model.node_feature[static_cast<size_t>(g)];
        if (f < 0) {
          const int32_t lid = model.node_leaf_id[static_cast<size_t>(g)];
          const float* src = leaf_table + static_cast<size_t>(lid) * static_cast<size_t>(M);
          for (int32_t m = 0; m < M; ++m) dst[m] += static_cast<double>(src[m]);
          break;
        }
        const float v = row[f];
        const bool go_left = std::isnan(v)
            ? (model.node_default_left[static_cast<size_t>(g)] != 0u)
            : (v <= model.node_threshold[static_cast<size_t>(g)]);
        node = go_left ? model.node_left[static_cast<size_t>(g)]
                       : model.node_right[static_cast<size_t>(g)];
      }
    }
    for (int32_t m = 0; m < M; ++m) dst[m] *= inv_T;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace

void PredictSurvivalForestCHF(const SurvivalForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              int32_t ncol,
                              int32_t use_cuda,
                              int32_t num_threads,
                              double* out_chf) {
  if (nrow < 0 || ncol != model.num_features) {
    Log::Fatal("PredictSurvivalForestCHF: invalid shape (nrow=%lld, ncol=%d, expected ncol=%d).",
               static_cast<long long>(nrow), ncol, model.num_features);  // NOLINT(runtime/int)
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "PredictSurvivalForestCHF");
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal &&
      use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      static_cast<int64_t>(nrow) * static_cast<int64_t>(model.num_trees) < 100000LL) {
    resolved_dev = SpecializedDevice::kCPU;
  }
#endif  // USE_METAL
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_chf == nullptr) {
    Log::Fatal("PredictSurvivalForestCHF: null pointer argument.");
  }
  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    PredictSurvivalForestCurveCUDA(model, data_row_major, nrow, ncol, false, out_chf);
    return;
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    PredictSurvivalForestCurveMetal(model, data_row_major, nrow, ncol, false, ResolveNumThreads(num_threads), out_chf);
    return;
#endif
  }
  PredictSurvivalForestCurveCPU(model, data_row_major, nrow, ncol, false, num_threads, out_chf);
}

void PredictSurvivalForestSurvival(const SurvivalForestModel& model,
                                   const float* data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int32_t use_cuda,
                                   int32_t num_threads,
                                   double* out_surv) {
  if (nrow < 0 || ncol != model.num_features) {
    Log::Fatal("PredictSurvivalForestSurvival: invalid shape (nrow=%lld, ncol=%d, expected ncol=%d).",
               static_cast<long long>(nrow), ncol, model.num_features);  // NOLINT(runtime/int)
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "PredictSurvivalForestSurvival");
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal &&
      use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      static_cast<int64_t>(nrow) * static_cast<int64_t>(model.num_trees) < 100000LL) {
    resolved_dev = SpecializedDevice::kCPU;
  }
#endif  // USE_METAL
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_surv == nullptr) {
    Log::Fatal("PredictSurvivalForestSurvival: null pointer argument.");
  }
  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    PredictSurvivalForestCurveCUDA(model, data_row_major, nrow, ncol, true, out_surv);
    return;
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    PredictSurvivalForestCurveMetal(model, data_row_major, nrow, ncol, true, ResolveNumThreads(num_threads), out_surv);
    return;
#endif
  }
  PredictSurvivalForestCurveCPU(model, data_row_major, nrow, ncol, true, num_threads, out_surv);
}

double ComputeSurvivalConcordanceIndex(const double* time,
                                       const uint8_t* event,
                                       const double* risk_score,
                                       const double* sample_weight,
                                       int64_t nrow) {
  if (nrow < 0) {
    Log::Fatal("ComputeSurvivalConcordanceIndex: nrow must be >= 0.");
  }
  if (nrow <= 1) return 0.5;
  if (time == nullptr || event == nullptr || risk_score == nullptr) {
    Log::Fatal("ComputeSurvivalConcordanceIndex: null pointer argument.");
  }

  std::vector<int64_t> active;
  active.reserve(static_cast<size_t>(nrow));
  double max_w = 0.0;
  for (int64_t i = 0; i < nrow; ++i) {
    if (!std::isfinite(time[i]) || time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalConcordanceIndex: invalid time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (event[i] != 0u && event[i] != 1u) {
      Log::Fatal("ComputeSurvivalConcordanceIndex: invalid event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    const double w = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("ComputeSurvivalConcordanceIndex: invalid sample_weight[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (w > 0.0) {
      if (!std::isfinite(risk_score[i])) {
        Log::Fatal("ComputeSurvivalConcordanceIndex: non-finite risk_score[%lld].",
                   static_cast<long long>(i));  // NOLINT(runtime/int)
      }
      if (w > max_w) max_w = w;
      active.push_back(i);
    }
  }
  const size_t n = active.size();
  if (n <= 1 || !(max_w > 0.0)) return 0.5;
  const double inv_max_w = (sample_weight != nullptr) ? (1.0 / max_w) : 1.0;

  std::vector<double> uniq_risk(n);
  for (size_t k = 0; k < n; ++k) uniq_risk[k] = risk_score[active[k]];
  std::sort(uniq_risk.begin(), uniq_risk.end());
  uniq_risk.erase(std::unique(uniq_risk.begin(), uniq_risk.end()), uniq_risk.end());
  const size_t m = uniq_risk.size();

  std::stable_sort(active.begin(), active.end(), [time](int64_t a, int64_t b) {
    return time[a] > time[b];
  });

  std::vector<double> bit(m + 1, 0.0);
  auto bit_add = [&](size_t idx, double delta) {
    while (idx <= m) {
      bit[idx] += delta;
      const size_t step = idx & (~idx + static_cast<size_t>(1));
      if (step > m - idx) break;
      idx += step;
    }
  };
  auto bit_sum = [&](size_t idx) -> double {
    double s = 0.0;
    while (idx > 0) {
      s += bit[idx];
      idx -= idx & (~idx + static_cast<size_t>(1));
    }
    return s;
  };

  double concordant = 0.0;
  double tied_risk = 0.0;
  double comparable = 0.0;
  double inserted_w = 0.0;

  // Harrell / scikit-survival tie convention:
  // At equal time t, censored subjects are assumed to outlive events at t, so we:
  // 1) insert censored rows at cur_t into the Fenwick tree,
  // 2) query event rows at cur_t against all inserted rows (t_j > cur_t OR censored at cur_t),
  // 3) insert event rows at cur_t for smaller-time events.
  size_t idx = 0;
  while (idx < n) {
    const double cur_t = time[active[idx]];
    size_t end = idx;
    while (end < n && time[active[end]] == cur_t) ++end;

    // 1. Insert censored rows at cur_t first.
    for (size_t k = idx; k < end; ++k) {
      const int64_t row = active[k];
      if (event[row] != 0u) continue;
      const double wi = (sample_weight != nullptr) ? (sample_weight[row] * inv_max_w) : 1.0;
      const size_t rk = static_cast<size_t>(
          std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
          uniq_risk.begin()) + static_cast<size_t>(1);
      bit_add(rk, wi);
      inserted_w += wi;
    }

    // 2. Query event rows at cur_t against all observations known to outlive cur_t.
    for (size_t k = idx; k < end; ++k) {
      const int64_t row = active[k];
      if (event[row] == 0u) continue;
      const double wi = (sample_weight != nullptr) ? (sample_weight[row] * inv_max_w) : 1.0;
      const size_t rk = static_cast<size_t>(
          std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
          uniq_risk.begin()) + static_cast<size_t>(1);
      const double lower_w = bit_sum(rk - static_cast<size_t>(1));
      const double le_w = bit_sum(rk);
      const double eq_w = le_w - lower_w;
      comparable += wi * inserted_w;
      concordant += wi * lower_w;
      tied_risk += wi * eq_w;
    }

    // 3. Insert event rows at cur_t for strictly smaller-time events.
    for (size_t k = idx; k < end; ++k) {
      const int64_t row = active[k];
      if (event[row] == 0u) continue;
      const double wi = (sample_weight != nullptr) ? (sample_weight[row] * inv_max_w) : 1.0;
      const size_t rk = static_cast<size_t>(
          std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
          uniq_risk.begin()) + static_cast<size_t>(1);
      bit_add(rk, wi);
      inserted_w += wi;
    }
    idx = end;
  }
  return (comparable > 0.0) ? ((concordant + 0.5 * tied_risk) / comparable) : 0.5;
}

double ComputeSurvivalUnoConcordanceIndex(const double* train_time,
                                          const uint8_t* train_event,
                                          int64_t nrow_train,
                                          const double* test_time,
                                          const uint8_t* test_event,
                                          const double* risk_score,
                                          int64_t nrow_test,
                                          double tau) {
  if (nrow_train <= 0 || nrow_test <= 0) {
    Log::Fatal("ComputeSurvivalUnoConcordanceIndex: sizes must be positive.");
  }
  if (train_time == nullptr || train_event == nullptr ||
      test_time == nullptr || test_event == nullptr || risk_score == nullptr) {
    Log::Fatal("ComputeSurvivalUnoConcordanceIndex: null pointer argument.");
  }
  if (nrow_test <= 1) return 0.5;

  // 1. Estimate censoring survival distribution G(t) = P(C > t) from training data via
  // reverse Kaplan-Meier (events drop out before censored observations at tied times).
  std::vector<int64_t> ord_tr(static_cast<size_t>(nrow_train));
  std::iota(ord_tr.begin(), ord_tr.end(), 0);
  bool all_events = true;
  for (int64_t i = 0; i < nrow_train; ++i) {
    if (!std::isfinite(train_time[i]) || train_time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalUnoConcordanceIndex: invalid train_time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (train_event[i] != 0u && train_event[i] != 1u) {
      Log::Fatal("ComputeSurvivalUnoConcordanceIndex: invalid train_event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (train_event[i] == 0u) all_events = false;
  }
  std::stable_sort(ord_tr.begin(), ord_tr.end(), [train_time](int64_t a, int64_t b) {
    return train_time[a] < train_time[b];
  });
  const double max_train_time = train_time[ord_tr.back()];

  std::vector<double> km_t;
  std::vector<double> km_G;
  km_t.reserve(static_cast<size_t>(nrow_train));
  km_G.reserve(static_cast<size_t>(nrow_train));
  double G_last = 1.0;
  if (!all_events) {
    double at_risk = static_cast<double>(nrow_train);
    double G = 1.0;
    int64_t pos = 0;
    while (pos < nrow_train) {
      const double t = train_time[ord_tr[static_cast<size_t>(pos)]];
      int64_t end = pos;
      double n_cens = 0.0;
      double n_ev = 0.0;
      while (end < nrow_train && train_time[ord_tr[static_cast<size_t>(end)]] == t) {
        if (train_event[ord_tr[static_cast<size_t>(end)]] == 0u) {
          n_cens += 1.0;
        } else {
          n_ev += 1.0;
        }
        ++end;
      }
      const double risk_for_cens = at_risk - n_ev;
      if (n_cens > 0.0 && risk_for_cens > 0.0) {
        G *= (1.0 - n_cens / risk_for_cens);
        if (G < 0.0) G = 0.0;
      }
      km_t.push_back(t);
      km_G.push_back(G);
      G_last = G;
      at_risk -= (n_ev + n_cens);
      pos = end;
    }
  }

  auto eval_G = [&](double t) -> double {
    if (all_events) {
      if (t > max_train_time) {
        Log::Fatal("ComputeSurvivalUnoConcordanceIndex: test time %g exceeds max train time %g.",
                   t, max_train_time);
      }
      return 1.0;
    }
    if (t > max_train_time) {
      if (G_last > 0.0) {
        Log::Fatal("ComputeSurvivalUnoConcordanceIndex: test time %g exceeds max train time %g.",
                   t, max_train_time);
      }
      return 0.0;
    }
    auto it = std::upper_bound(km_t.begin(), km_t.end(), t);
    if (it == km_t.begin()) return 1.0;
    return km_G[static_cast<size_t>(it - km_t.begin() - 1)];
  };

  // 2. Validate test arrays and compute per-event IPCW weight w_i = 1 / G(T_i)^2.
  const bool use_tau = std::isfinite(tau) && tau > 0.0;
  for (int64_t i = 0; i < nrow_test; ++i) {
    if (!std::isfinite(test_time[i]) || test_time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalUnoConcordanceIndex: invalid test_time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (test_event[i] != 0u && test_event[i] != 1u) {
      Log::Fatal("ComputeSurvivalUnoConcordanceIndex: invalid test_event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (!std::isfinite(risk_score[i])) {
      Log::Fatal("ComputeSurvivalUnoConcordanceIndex: non-finite risk_score[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
  }

  const size_t n = static_cast<size_t>(nrow_test);
  std::vector<double> uniq_risk(n);
  for (size_t k = 0; k < n; ++k) uniq_risk[k] = risk_score[k];
  std::sort(uniq_risk.begin(), uniq_risk.end());
  uniq_risk.erase(std::unique(uniq_risk.begin(), uniq_risk.end()), uniq_risk.end());
  const size_t m = uniq_risk.size();

  std::vector<int64_t> ord_te(n);
  std::iota(ord_te.begin(), ord_te.end(), 0);
  std::stable_sort(ord_te.begin(), ord_te.end(), [test_time](int64_t a, int64_t b) {
    return test_time[a] > test_time[b];
  });

  std::vector<int64_t> bit(m + 1, 0);
  auto bit_add = [&](size_t idx, int64_t delta) {
    while (idx <= m) {
      bit[idx] += delta;
      const size_t step = idx & (~idx + static_cast<size_t>(1));
      if (step > m - idx) break;
      idx += step;
    }
  };
  auto bit_sum = [&](size_t idx) -> int64_t {
    int64_t s = 0;
    while (idx > 0) {
      s += bit[idx];
      idx -= idx & (~idx + static_cast<size_t>(1));
    }
    return s;
  };

  double numerator = 0.0;
  double denominator = 0.0;
  int64_t inserted_cnt = 0;

  size_t idx = 0;
  while (idx < n) {
    const double cur_t = test_time[ord_te[idx]];
    size_t end = idx;
    while (end < n && test_time[ord_te[end]] == cur_t) ++end;

    // 1. Insert censored rows at cur_t first (Harrell/sksurv tie convention).
    for (size_t k = idx; k < end; ++k) {
      const int64_t row = ord_te[k];
      if (test_event[row] != 0u) continue;
      const size_t rk = static_cast<size_t>(
          std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
          uniq_risk.begin()) + static_cast<size_t>(1);
      bit_add(rk, 1);
      ++inserted_cnt;
    }

    // 2. Query event rows at cur_t with weight w_i = 1 / G(cur_t)^2 (0 if cur_t >= tau).
    if (!use_tau || cur_t < tau) {
      bool has_ev_here = false;
      for (size_t k = idx; k < end; ++k) {
        if (test_event[ord_te[k]] != 0u) {
          has_ev_here = true;
          break;
        }
      }
      if (has_ev_here) {
        const double g_val = eval_G(cur_t);
        if (!(g_val > 0.0)) {
          Log::Fatal("ComputeSurvivalUnoConcordanceIndex: censoring survival function G(%g) == 0.",
                     cur_t);
        }
        const double wi = 1.0 / (g_val * g_val);
        for (size_t k = idx; k < end; ++k) {
          const int64_t row = ord_te[k];
          if (test_event[row] == 0u) continue;
          const size_t rk = static_cast<size_t>(
              std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
              uniq_risk.begin()) + static_cast<size_t>(1);
          const int64_t lower_cnt = bit_sum(rk - static_cast<size_t>(1));
          const int64_t le_cnt = bit_sum(rk);
          const int64_t eq_cnt = le_cnt - lower_cnt;
          denominator += wi * static_cast<double>(inserted_cnt);
          numerator += wi * (static_cast<double>(lower_cnt) + 0.5 * static_cast<double>(eq_cnt));
        }
      }
    }

    // 3. Insert event rows at cur_t for smaller-time events.
    for (size_t k = idx; k < end; ++k) {
      const int64_t row = ord_te[k];
      if (test_event[row] == 0u) continue;
      const size_t rk = static_cast<size_t>(
          std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk_score[row]) -
          uniq_risk.begin()) + static_cast<size_t>(1);
      bit_add(rk, 1);
      ++inserted_cnt;
    }
    idx = end;
  }
  return (denominator > 0.0) ? (numerator / denominator) : 0.5;
}

void ComputeSurvivalBreslowBaseline(const double* train_time,
                                    const uint8_t* train_event,
                                    const double* train_log_risk,
                                    const double* sample_weight,
                                    int64_t nrow_train,
                                    int32_t max_time_grid,
                                    std::vector<double>* out_time_grid,
                                    std::vector<double>* out_baseline_chf) {
  if (nrow_train <= 0) {
    Log::Fatal("ComputeSurvivalBreslowBaseline: nrow_train must be > 0.");
  }
  if (train_time == nullptr || train_event == nullptr || train_log_risk == nullptr ||
      out_time_grid == nullptr || out_baseline_chf == nullptr) {
    Log::Fatal("ComputeSurvivalBreslowBaseline: null pointer argument.");
  }
  if (max_time_grid < 0) {
    Log::Fatal("ComputeSurvivalBreslowBaseline: max_time_grid must be >= 0.");
  }

  std::vector<int64_t> ord;
  ord.reserve(static_cast<size_t>(nrow_train));
  double max_eta = -std::numeric_limits<double>::infinity();
  for (int64_t i = 0; i < nrow_train; ++i) {
    if (!std::isfinite(train_time[i]) || train_time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalBreslowBaseline: invalid train_time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (train_event[i] != 0u && train_event[i] != 1u) {
      Log::Fatal("ComputeSurvivalBreslowBaseline: invalid train_event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (!std::isfinite(train_log_risk[i])) {
      Log::Fatal("ComputeSurvivalBreslowBaseline: non-finite train_log_risk[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    const double w = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("ComputeSurvivalBreslowBaseline: invalid sample_weight[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (w > 0.0) {
      ord.push_back(i);
      if (train_log_risk[i] > max_eta) max_eta = train_log_risk[i];
    }
  }
  if (ord.empty()) {
    Log::Fatal("ComputeSurvivalBreslowBaseline: no positive-weight rows.");
  }

  // Sort in descending survival time order so cumulative risk sum R_k = sum_{T_i >= t_k} w_i exp(eta_i)
  // is computed accurately in a single pass with log-sum-exp shift to prevent overflow.
  std::stable_sort(ord.begin(), ord.end(), [train_time](int64_t a, int64_t b) {
    return train_time[a] > train_time[b];
  });

  struct BreslowStep {
    double t;
    double d_k;
    double risk_shifted;
  };
  std::vector<BreslowStep> steps;
  steps.reserve(ord.size());

  double running_risk_shifted = 0.0;
  size_t pos = 0;
  while (pos < ord.size()) {
    const double cur_t = train_time[ord[pos]];
    double d_k = 0.0;
    size_t end = pos;
    while (end < ord.size() && train_time[ord[end]] == cur_t) {
      const int64_t row = ord[end];
      const double w = (sample_weight != nullptr) ? sample_weight[row] : 1.0;
      running_risk_shifted += w * std::exp(train_log_risk[row] - max_eta);
      if (train_event[row] != 0u) d_k += w;
      ++end;
    }
    if (d_k > 0.0 && running_risk_shifted > SurvivalMath::kEps) {
      steps.push_back({cur_t, d_k, running_risk_shifted});
    }
    pos = end;
  }
  if (steps.empty()) {
    Log::Fatal("ComputeSurvivalBreslowBaseline: at least one positive-weight event is required.");
  }

  std::reverse(steps.begin(), steps.end());
  const double inv_exp_max = std::exp(-max_eta);
  std::vector<double> all_t(steps.size());
  std::vector<double> all_h0(steps.size());
  double cum_h0 = 0.0;
  for (size_t k = 0; k < steps.size(); ++k) {
    cum_h0 += (steps[k].d_k / steps[k].risk_shifted) * inv_exp_max;
    all_t[k] = steps[k].t;
    all_h0[k] = cum_h0;
  }

  if (max_time_grid <= 0 || static_cast<int32_t>(all_t.size()) <= max_time_grid) {
    *out_time_grid = std::move(all_t);
    *out_baseline_chf = std::move(all_h0);
  } else {
    out_time_grid->clear();
    out_baseline_chf->clear();
    out_time_grid->reserve(static_cast<size_t>(max_time_grid));
    out_baseline_chf->reserve(static_cast<size_t>(max_time_grid));
    const size_t K = all_t.size();
    for (int32_t m = 0; m < max_time_grid; ++m) {
      const size_t idx = (max_time_grid == 1)
          ? (K - 1)
          : static_cast<size_t>((static_cast<uint64_t>(m) * (K - 1)) /
                                static_cast<uint64_t>(max_time_grid - 1));
      if (out_time_grid->empty() || all_t[idx] > out_time_grid->back()) {
        out_time_grid->push_back(all_t[idx]);
        out_baseline_chf->push_back(all_h0[idx]);
      }
    }
  }
}

double ComputeSurvivalIntegratedBrierScore(const double* train_time,
                                           const uint8_t* train_event,
                                           int64_t nrow_train,
                                           const double* test_time,
                                           const uint8_t* test_event,
                                           int64_t nrow_test,
                                           const double* surv_probs,
                                           const double* time_grid,
                                           int32_t num_times) {
  if (nrow_train <= 0 || nrow_test <= 0 || num_times <= 0) {
    Log::Fatal("ComputeSurvivalIntegratedBrierScore: sizes must be positive.");
  }
  if (train_time == nullptr || train_event == nullptr ||
      test_time == nullptr || test_event == nullptr ||
      surv_probs == nullptr || time_grid == nullptr) {
    Log::Fatal("ComputeSurvivalIntegratedBrierScore: null pointer argument.");
  }
  for (int32_t m = 0; m < num_times; ++m) {
    if (!std::isfinite(time_grid[m]) || time_grid[m] < 0.0) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: invalid time_grid[%d].", m);
    }
    if (m > 0 && !(time_grid[m] > time_grid[m - 1])) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: time_grid must be strictly increasing.");
    }
  }

  std::vector<int64_t> ord(static_cast<size_t>(nrow_train));
  std::iota(ord.begin(), ord.end(), 0);
  for (int64_t i = 0; i < nrow_train; ++i) {
    if (!std::isfinite(train_time[i]) || train_time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: invalid train_time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (train_event[i] != 0u && train_event[i] != 1u) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: invalid train_event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
  }
  std::stable_sort(ord.begin(), ord.end(), [train_time](int64_t a, int64_t b) {
    return train_time[a] < train_time[b];
  });

  std::vector<double> km_t;
  std::vector<double> km_G;
  km_t.reserve(static_cast<size_t>(nrow_train));
  km_G.reserve(static_cast<size_t>(nrow_train));
  double at_risk = static_cast<double>(nrow_train);
  double G = 1.0;
  int64_t pos = 0;
  while (pos < nrow_train) {
    const double t = train_time[ord[static_cast<size_t>(pos)]];
    int64_t end = pos;
    double n_cens = 0.0;
    double n_ev = 0.0;
    while (end < nrow_train && train_time[ord[static_cast<size_t>(end)]] == t) {
      if (train_event[ord[static_cast<size_t>(end)]] == 0u) {
        n_cens += 1.0;
      } else {
        n_ev += 1.0;
      }
      ++end;
    }
    const double risk_for_cens = at_risk - n_ev;
    if (n_cens > 0.0 && risk_for_cens > 0.0) {
      G *= (1.0 - n_cens / risk_for_cens);
      if (G < 0.0) G = 0.0;
      km_t.push_back(t);
      km_G.push_back(G);
    }
    at_risk -= (n_ev + n_cens);
    pos = end;
  }

  auto eval_G = [&](double t) -> double {
    auto it = std::upper_bound(km_t.begin(), km_t.end(), t);
    if (it == km_t.begin()) return 1.0;
    return km_G[static_cast<size_t>(it - km_t.begin() - 1)];
  };
  auto eval_G_minus = [&](double t) -> double {
    auto it = std::lower_bound(km_t.begin(), km_t.end(), t);
    if (it == km_t.begin()) return 1.0;
    return km_G[static_cast<size_t>(it - km_t.begin() - 1)];
  };

  for (int64_t i = 0; i < nrow_test; ++i) {
    if (!std::isfinite(test_time[i]) || test_time[i] < 0.0) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: invalid test_time[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
    if (test_event[i] != 0u && test_event[i] != 1u) {
      Log::Fatal("ComputeSurvivalIntegratedBrierScore: invalid test_event[%lld].",
                 static_cast<long long>(i));  // NOLINT(runtime/int)
    }
  }

  std::vector<double> inv_G_test_minus(static_cast<size_t>(nrow_test), 0.0);
  for (int64_t i = 0; i < nrow_test; ++i) {
    const double gm = eval_G_minus(test_time[i]);
    inv_G_test_minus[static_cast<size_t>(i)] = (gm > SurvivalMath::kEps) ? (1.0 / gm) : 0.0;
  }

  std::vector<double> valid_times;
  std::vector<double> brier_vals;
  valid_times.reserve(static_cast<size_t>(num_times));
  brier_vals.reserve(static_cast<size_t>(num_times));

  for (int32_t m = 0; m < num_times; ++m) {
    const double tau = time_grid[m];
    for (int64_t i = 0; i < nrow_test; ++i) {
      const double s_hat = surv_probs[static_cast<size_t>(i) * static_cast<size_t>(num_times) +
                                      static_cast<size_t>(m)];
      if (!std::isfinite(s_hat) || s_hat < 0.0 || s_hat > 1.0) {
        Log::Fatal("ComputeSurvivalIntegratedBrierScore: surv_probs must be finite and in [0, 1] (got %g).",
                   s_hat);
      }
    }
    const double g_tau = eval_G(tau);
    if (!(g_tau > SurvivalMath::kEps)) continue;
    const double inv_g_tau = 1.0 / g_tau;
    double sum_bs = 0.0;
    for (int64_t i = 0; i < nrow_test; ++i) {
      const double s_hat = surv_probs[static_cast<size_t>(i) * static_cast<size_t>(num_times) +
                                      static_cast<size_t>(m)];
      if (test_time[i] <= tau && test_event[i] != 0u) {
        sum_bs += s_hat * s_hat * inv_G_test_minus[static_cast<size_t>(i)];
      } else if (test_time[i] > tau) {
        const double diff = 1.0 - s_hat;
        sum_bs += diff * diff * inv_g_tau;
      }
    }
    valid_times.push_back(tau);
    brier_vals.push_back(sum_bs / static_cast<double>(nrow_test));
  }

  if (valid_times.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (valid_times.size() == 1) {
    return brier_vals[0];
  }
  // Exact scale-invariant trapezoidal integration over [valid_times.front(), valid_times.back()].
  double area = 0.0;
  for (size_t i = 0; i + 1 < valid_times.size(); ++i) {
    area += 0.5 * (brier_vals[i] + brier_vals[i + 1]) * (valid_times[i + 1] - valid_times[i]);
  }
  const double span = valid_times.back() - valid_times.front();
  return (span > 0.0) ? (area / span) : brier_vals[0];
}

size_t ComputeSurvivalForestSerializedBytes(const SurvivalForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  ValidateSurvivalForestModel(model, "ComputeSurvivalForestSerializedBytes");
  size_t total = 0;
  total += 4;                 // magic
  total += sizeof(uint32_t);  // version
  total += 12 * sizeof(int32_t);
  total += 3 * sizeof(double);
  total += sizeof(uint64_t);  // seed
  total += sizeof(uint8_t);   // flags
  total += sizeof(double);    // oob_c_index
  auto add_vec = [&](size_t count, size_t elem_sz) {
    total += sizeof(uint64_t) + count * elem_sz;
  };
  add_vec(model.time_grid.size(), sizeof(double));
  add_vec(model.tree_node_offsets.size(), sizeof(int32_t));
  add_vec(model.node_feature.size(), sizeof(int32_t));
  add_vec(model.node_left.size(), sizeof(int32_t));
  add_vec(model.node_right.size(), sizeof(int32_t));
  add_vec(model.node_threshold.size(), sizeof(float));
  add_vec(model.node_default_left.size(), sizeof(uint8_t));
  add_vec(model.node_leaf_id.size(), sizeof(int32_t));
  add_vec(model.leaf_mortality.size(), sizeof(double));
  add_vec(model.leaf_chf.size(), sizeof(float));
  add_vec(model.leaf_surv.size(), sizeof(float));
  add_vec(model.feature_importances.size(), sizeof(double));
  add_vec(model.oob_risk.size(), sizeof(double));
  total += sizeof(uint64_t);
  for (const auto& s : model.feature_names) {
    total += sizeof(uint64_t) + s.size();
  }
  return total;
}

void SerializeSurvivalForest(const SurvivalForestModel& model, std::string* out_bytes) {
  if (out_bytes == nullptr) Log::Fatal("SerializeSurvivalForest: null out_bytes.");
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  ValidateSurvivalForestModel(model, "SerializeSurvivalForest");
  out_bytes->clear();

  out_bytes->append(kSFMagic, 4);
  WriteScalar(out_bytes, kSFVersion);
  WriteScalar(out_bytes, model.num_trees);
  WriteScalar(out_bytes, model.num_features);
  WriteScalar(out_bytes, model.num_times);
  WriteScalar(out_bytes, model.num_leaves_total);
  WriteScalar(out_bytes, model.max_depth);
  WriteScalar(out_bytes, model.max_leaves);
  WriteScalar(out_bytes, model.max_bins);
  WriteScalar(out_bytes, model.max_time_grid);
  WriteScalar(out_bytes, model.min_samples_leaf);
  WriteScalar(out_bytes, model.min_events_leaf);
  WriteScalar(out_bytes, model.criterion);
  WriteScalar(out_bytes, model.bootstrap);
  WriteScalar(out_bytes, model.subsample_fraction);
  WriteScalar(out_bytes, model.colsample_fraction);
  WriteScalar(out_bytes, model.honest_fraction);
  WriteScalar(out_bytes, model.seed);
  const uint8_t flags = static_cast<uint8_t>(
      (model.honest != 0 ? 1u : 0u) | (model.has_oob ? 2u : 0u));
  WriteScalar(out_bytes, flags);
  WriteScalar(out_bytes, model.oob_c_index);

  WriteVec(out_bytes, model.time_grid);
  WriteVec(out_bytes, model.tree_node_offsets);
  WriteVec(out_bytes, model.node_feature);
  WriteVec(out_bytes, model.node_left);
  WriteVec(out_bytes, model.node_right);
  WriteVec(out_bytes, model.node_threshold);
  WriteVec(out_bytes, model.node_default_left);
  WriteVec(out_bytes, model.node_leaf_id);
  WriteVec(out_bytes, model.leaf_mortality);
  WriteVec(out_bytes, model.leaf_chf);
  WriteVec(out_bytes, model.leaf_surv);
  WriteVec(out_bytes, model.feature_importances);
  WriteVec(out_bytes, model.oob_risk);

  const uint64_t n_names = static_cast<uint64_t>(model.feature_names.size());
  WriteScalar(out_bytes, n_names);
  for (const auto& s : model.feature_names) {
    const uint64_t slen = static_cast<uint64_t>(s.size());
    WriteScalar(out_bytes, slen);
    if (slen > 0) out_bytes->append(s.data(), s.size());
  }
}

void DeserializeSurvivalForest(const char* buffer,
                               size_t buffer_len,
                               int32_t gpu_device_id,
                               std::unique_ptr<SurvivalForestModel>* out_model) {
  if (buffer == nullptr || out_model == nullptr) {
    Log::Fatal("DeserializeSurvivalForest: null pointer argument.");
  }
  if (gpu_device_id < 0) {
    Log::Fatal("DeserializeSurvivalForest: gpu_device_id must be >= 0.");
  }
  if (buffer_len < 8 || std::memcmp(buffer, kSFMagic, 4) != 0) {
    Log::Fatal("DeserializeSurvivalForest: invalid magic header (expected FLSF).");
  }
  size_t pos = 4;
  uint32_t version = 0;
  if (!ReadScalar(buffer, buffer_len, &pos, &version) || version != kSFVersion) {
    Log::Fatal("DeserializeSurvivalForest: unsupported format version %u.", version);
  }

  auto model = std::make_unique<SurvivalForestModel>();
  model->device_id = gpu_device_id;
  uint8_t flags = 0;
  bool ok = true;
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->num_trees);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->num_features);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->num_times);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->num_leaves_total);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->max_depth);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->max_leaves);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->max_bins);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->max_time_grid);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->min_samples_leaf);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->min_events_leaf);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->criterion);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->bootstrap);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->subsample_fraction);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->colsample_fraction);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->honest_fraction);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->seed);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &flags);
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &model->oob_c_index);
  if (!ok) {
    Log::Fatal("DeserializeSurvivalForest: truncated header.");
  }
  model->honest = (flags & 1u) != 0u ? 1 : 0;
  model->has_oob = (flags & 2u) != 0u;

  // Validate header dimensions before allocating any variable-length vectors.
  if (model->num_trees <= 0 || model->num_trees > 100000 ||
      model->num_features <= 0 ||
      model->num_times <= 0 || model->num_times > kSurvivalMaxTimeGridCap ||
      model->num_leaves_total <= 0) {
    Log::Fatal("DeserializeSurvivalForest: invalid header dimensions.");
  }

  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->time_grid);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->tree_node_offsets);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_feature);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_left);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_right);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_threshold);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_default_left);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->node_leaf_id);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->leaf_mortality);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->leaf_chf);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->leaf_surv);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->feature_importances);
  ok = ok && ReadVec(buffer, buffer_len, &pos, &model->oob_risk);

  uint64_t n_names = 0;
  ok = ok && ReadScalar(buffer, buffer_len, &pos, &n_names);
  if (!ok ||
      (n_names != 0 && n_names != static_cast<uint64_t>(model->num_features)) ||
      n_names > (buffer_len - pos) / sizeof(uint64_t) ||
      model->feature_importances.size() != static_cast<size_t>(model->num_features)) {
    Log::Fatal("DeserializeSurvivalForest: truncated or corrupted buffer.");
  }
  model->feature_names.reserve(static_cast<size_t>(n_names));
  for (uint64_t i = 0; i < n_names; ++i) {
    uint64_t slen = 0;
    if (!ReadScalar(buffer, buffer_len, &pos, &slen) ||
        slen > static_cast<uint64_t>(kSurvivalMaxFeatureNameLen) ||
        slen > buffer_len - pos) {
      Log::Fatal("DeserializeSurvivalForest: truncated or oversized feature_name.");
    }
    model->feature_names.emplace_back(buffer + pos, static_cast<size_t>(slen));
    pos += static_cast<size_t>(slen);
  }
  if (pos != buffer_len) {
    Log::Fatal("DeserializeSurvivalForest: trailing bytes in buffer (%zu unread).",
               buffer_len - pos);
  }

  ValidateSurvivalForestModel(*model, "DeserializeSurvivalForest");
  *out_model = std::move(model);
}

void SaveSurvivalForestToFile(const SurvivalForestModel& model, const char* filename) {
  if (filename == nullptr || filename[0] == '\0') {
    Log::Fatal("SaveSurvivalForestToFile: empty filename.");
  }
  std::string bytes;
  SerializeSurvivalForest(model, &bytes);
  auto writer = VirtualFileWriter::Make(filename);
  if (!writer || !writer->Init()) {
    Log::Fatal("SaveSurvivalForestToFile: could not open '%s' for writing.", filename);
  }
  const size_t written = writer->Write(bytes.data(), bytes.size());
  const bool closed_ok = writer->Close();
  if (written != bytes.size() || !closed_ok) {
    Log::Fatal("SaveSurvivalForestToFile: failed to write '%s'.", filename);
  }
}

void LoadSurvivalForestFromFile(const char* filename,
                                int32_t gpu_device_id,
                                std::unique_ptr<SurvivalForestModel>* out_model) {
  if (filename == nullptr || filename[0] == '\0') {
    Log::Fatal("LoadSurvivalForestFromFile: empty filename.");
  }
  auto reader = VirtualFileReader::Make(filename);
  if (!reader || !reader->Init()) {
    Log::Fatal("LoadSurvivalForestFromFile: could not open '%s' for reading.", filename);
  }
  std::vector<char> buf;
  constexpr size_t kChunk = 1 << 20;
  std::vector<char> tmp(kChunk);
  while (true) {
    const size_t got = reader->Read(tmp.data(), kChunk);
    if (got == 0) break;
    buf.insert(buf.end(), tmp.data(), tmp.data() + got);
  }
  DeserializeSurvivalForest(buf.data(), buf.size(), gpu_device_id, out_model);
}

}  // namespace Falcata
