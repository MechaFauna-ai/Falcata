/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/causal_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "causal_split_math.hpp"
#include "../metal/specialized_device.hpp"

namespace Falcata {

namespace {

constexpr uint32_t kDomainHalfSample = 0x43464853u;  // "CFHS"
constexpr uint32_t kDomainSubsample = 0x43465353u;   // "CFSS"
constexpr uint32_t kDomainHonest = 0x4346484Eu;      // "CFHN"
constexpr uint32_t kDomainColSample = 0x43464353u;   // "CFCS"
constexpr uint32_t kDomainQuantile = 0x43465154u;    // "CFQT"

constexpr char kCausalForestMagic[4] = {'F', 'L', 'C', 'F'};
constexpr uint32_t kCausalForestFormatVersion = 1u;

inline int EffectiveThreads(int32_t num_threads) {
  return (num_threads > 0) ? static_cast<int>(num_threads) : OMP_NUM_THREADS();
}

inline int32_t EffectiveMaxLeaves(const CausalForestConfig& cfg) {
  const int32_t depth_cap = 1 << cfg.max_depth;
  return std::min<int32_t>(cfg.max_leaves, depth_cap);
}

inline int32_t EffectiveNumTrees(const CausalForestConfig& cfg) {
  if (cfg.ci_group_size < 2) {
    return cfg.num_trees;
  }
  const int64_t k = static_cast<int64_t>(cfg.ci_group_size);
  const int64_t n = static_cast<int64_t>(cfg.num_trees);
  const int64_t rounded = ((n + k - 1) / k) * k;
  if (rounded > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("CausalForest: num_trees (%d) rounded to ci_group_size (%d) overflows INT32_MAX.",
               cfg.num_trees, cfg.ci_group_size);
  }
  return static_cast<int32_t>(rounded);
}

struct ValidatedInputs {
  bool is_binary_raw = false;
  bool has_binary_arm = false;
  int32_t eff_num_trees = 0;
  int32_t eff_max_leaves = 0;
  double y_offset = 0.0;
  double w_offset = 0.0;
  double var_w_tol = 1e-12;
  std::vector<double> y_centered;
  std::vector<double> w_centered;
  std::vector<uint8_t> arm_buf;
};

void ValidateAndCenterCausalInputs(int64_t nrow,
                                   int32_t ncol,
                                   const double* y,
                                   const double* treatment,
                                   const double* sample_weight,
                                   const uint8_t* treatment_arm,
                                   const CausalForestConfig& cfg,
                                   ValidatedInputs* out) {
  if (nrow < 2 || nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("CausalForest: nrow (%" PRId64 ") must be in [2, INT32_MAX].", nrow);
  }
  if (ncol < 1) {
    Log::Fatal("CausalForest: ncol (%d) must be >= 1.", ncol);
  }
  if (cfg.num_trees < 1) {
    Log::Fatal("CausalForest: num_trees (%d) must be >= 1.", cfg.num_trees);
  }
  if (cfg.max_depth < 1 || cfg.max_depth > kCausalMaxDepth) {
    Log::Fatal("CausalForest: max_depth (%d) must be in [1, %d].", cfg.max_depth, kCausalMaxDepth);
  }
  if (cfg.max_leaves < 2) {
    Log::Fatal("CausalForest: max_leaves (%d) must be >= 2.", cfg.max_leaves);
  }
  if (cfg.max_bins < 2 || cfg.max_bins > kCausalMaxBins) {
    Log::Fatal("CausalForest: max_bins (%d) must be in [2, %d].", cfg.max_bins, kCausalMaxBins);
  }
  if (cfg.min_samples_leaf < 1) {
    Log::Fatal("CausalForest: min_samples_leaf (%d) must be >= 1.", cfg.min_samples_leaf);
  }
  if (cfg.min_treatment_leaf < 1) {
    Log::Fatal("CausalForest: min_treatment_leaf (%d) must be >= 1.", cfg.min_treatment_leaf);
  }
  if (cfg.criterion < kCausalCriterionGRF || cfg.criterion > kCausalCriterionChiSquared) {
    Log::Fatal("CausalForest: invalid criterion (%d); expected 0 (grf), 1 (kl), 2 (euclidean), or 3 (chi_squared).",
               cfg.criterion);
  }
  if (cfg.default_aggregation != kCausalAggGRF && cfg.default_aggregation != kCausalAggTreeMean) {
    Log::Fatal("CausalForest: invalid default_aggregation (%d); expected 0 (grf) or 1 (tree_mean).",
               cfg.default_aggregation);
  }
  if (!std::isfinite(cfg.honest_fraction) || cfg.honest_fraction <= 0.0 || cfg.honest_fraction >= 1.0) {
    Log::Fatal("CausalForest: honest_fraction (%g) must lie in (0, 1).", cfg.honest_fraction);
  }
  if (!std::isfinite(cfg.subsample_fraction) || cfg.subsample_fraction <= 0.0 || cfg.subsample_fraction > 1.0) {
    Log::Fatal("CausalForest: subsample_fraction (%g) must lie in (0, 1].", cfg.subsample_fraction);
  }
  if (cfg.ci_group_size < 1) {
    Log::Fatal("CausalForest: ci_group_size (%d) must be >= 1.", cfg.ci_group_size);
  }
  if (cfg.ci_group_size >= 2 && cfg.subsample_fraction > 0.5) {
    Log::Fatal("CausalForest: subsample_fraction (%g) must be <= 0.5 when ci_group_size (%d) >= 2 "
               "(BLB half-sample variance requires each tree subsample to fit inside a 50%% half-sample; "
               "set ci_group_size=1 to allow subsample_fraction > 0.5).",
               cfg.subsample_fraction, cfg.ci_group_size);
  }
  if (!std::isfinite(cfg.colsample_fraction) || cfg.colsample_fraction <= 0.0 || cfg.colsample_fraction > 1.0) {
    Log::Fatal("CausalForest: colsample_fraction (%g) must lie in (0, 1].", cfg.colsample_fraction);
  }
  if (!std::isfinite(cfg.alpha_imbalance) || cfg.alpha_imbalance < 0.0 || cfg.alpha_imbalance >= 0.5) {
    Log::Fatal("CausalForest: alpha_imbalance (%g) must lie in [0, 0.5).", cfg.alpha_imbalance);
  }
  if (cfg.gpu_device_id < 0) {
    Log::Fatal("CausalForest: gpu_device_id (%d) must be >= 0.", cfg.gpu_device_id);
  }
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(treatment);

  out->eff_num_trees = EffectiveNumTrees(cfg);
  out->eff_max_leaves = EffectiveMaxLeaves(cfg);

  bool raw_binary_w = true;
  bool is_unit_y = true;
  double total_weight = 0.0;
  double sum_wy = 0.0;
  double sum_ww = 0.0;
  double raw_t_weight = 0.0;
  double raw_c_weight = 0.0;
  double arm_t_weight = 0.0;
  double arm_c_weight = 0.0;

  for (int64_t i = 0; i < nrow; ++i) {
    const double yi = y[i];
    const double wi = treatment[i];
    if (!std::isfinite(yi)) {
      Log::Fatal("CausalForest: y[%" PRId64 "] is non-finite.", i);
    }
    if (!std::isfinite(wi)) {
      Log::Fatal("CausalForest: treatment[%" PRId64 "] is non-finite.", i);
    }
    double sw = 1.0;
    if (sample_weight != nullptr) {
      sw = sample_weight[i];
      if (!std::isfinite(sw) || sw < 0.0) {
        Log::Fatal("CausalForest: sample_weight[%" PRId64 "] (%g) must be finite and >= 0.", i, sw);
      }
    }
    if (wi == 0.0) {
      raw_c_weight += sw;
    } else if (wi == 1.0) {
      raw_t_weight += sw;
    } else {
      raw_binary_w = false;
    }
    if (treatment_arm != nullptr) {
      if (treatment_arm[i] > 1u) {
        Log::Fatal("CausalForest: treatment_arm[%" PRId64 "] (%u) must be 0 or 1.",
                   i, static_cast<unsigned>(treatment_arm[i]));
      }
      if (treatment_arm[i] == 1u) {
        arm_t_weight += sw;
      } else {
        arm_c_weight += sw;
      }
    }
    if (sw > 0.0 && (yi < 0.0 || yi > 1.0)) {
      is_unit_y = false;
    }
    total_weight += sw;
    sum_wy += sw * yi;
    sum_ww += sw * wi;
  }

  if (!(total_weight > 0.0)) {
    Log::Fatal("CausalForest: total sample weight must be > 0.");
  }

  const double mean_y = sum_wy / total_weight;
  const double mean_w = sum_ww / total_weight;

  // Two-pass weighted variance of treatment (avoids catastrophic cancellation for large offsets).
  double sum_sq_w = 0.0;
  for (int64_t i = 0; i < nrow; ++i) {
    const double sw = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!(sw > 0.0)) continue;
    const double dw = treatment[i] - mean_w;
    sum_sq_w += sw * dw * dw;
  }
  const double global_var_w = sum_sq_w / total_weight;

  if (cfg.criterion != kCausalCriterionGRF) {
    if (!raw_binary_w || !(raw_t_weight > 0.0) || !(raw_c_weight > 0.0)) {
      Log::Fatal("CausalForest: uplift criteria (kl, euclidean, chi_squared) require binary treatment in {0, 1} "
                 "with positive sample weight in both treated and control arms.");
    }
    if ((cfg.criterion == kCausalCriterionKL || cfg.criterion == kCausalCriterionChiSquared) && !is_unit_y) {
      Log::Fatal("CausalForest: KL and Chi-Squared uplift criteria require outcomes y in [0, 1] "
                 "on rows with positive sample weight.");
    }
  } else {
    if (!(global_var_w > 0.0) || !std::isfinite(global_var_w)) {
      Log::Fatal("CausalForest: treatment has zero effective variance after weighting; cannot identify CATE.");
    }
    if (treatment_arm != nullptr && (!(arm_t_weight > 0.0) || !(arm_c_weight > 0.0))) {
      Log::Fatal("CausalForest: binary treatment_arm requires positive sample weight in both arms.");
    }
  }

  out->var_w_tol = std::max(1e-30, 1e-12 * global_var_w);
  out->is_binary_raw = (cfg.criterion != kCausalCriterionGRF);
  out->has_binary_arm = (treatment_arm != nullptr) || (raw_binary_w && raw_t_weight > 0.0 && raw_c_weight > 0.0);

  const size_t n_sz = static_cast<size_t>(nrow);
  out->y_centered.resize(n_sz);
  out->w_centered.resize(n_sz);

  if (cfg.criterion == kCausalCriterionGRF) {
    // Center W and Y by global weighted means so all raw moment computations are immune to
    // large offsets (e.g., W ~ 1e10 + noise) while preserving exact CATE slopes and GRF scores.
    out->y_offset = mean_y;
    out->w_offset = mean_w;
    for (size_t i = 0; i < n_sz; ++i) {
      out->y_centered[i] = y[i] - mean_y;
      out->w_centered[i] = treatment[i] - mean_w;
    }
  } else {
    out->y_offset = 0.0;
    out->w_offset = 0.0;
    std::memcpy(out->y_centered.data(), y, n_sz * sizeof(double));
    std::memcpy(out->w_centered.data(), treatment, n_sz * sizeof(double));
  }

  if (out->has_binary_arm) {
    out->arm_buf.resize(n_sz);
    if (treatment_arm != nullptr) {
      std::memcpy(out->arm_buf.data(), treatment_arm, n_sz * sizeof(uint8_t));
    } else {
      for (size_t i = 0; i < n_sz; ++i) {
        out->arm_buf[i] = (treatment[i] == 1.0) ? 1u : 0u;
      }
    }
  }
}

// Quantize row-major float32 X into column-major uint8 bins [0..num_bins-1] + 255 (NaN).
// Deterministic quantile edges shared identically between CPU and CUDA trainers.
void BuildCausalBinnedData(const float* data_row_major,
                           int32_t nrow,
                           int32_t ncol,
                           int32_t max_bins,
                           uint64_t seed,
                           int nthreads,
                           CausalBinnedData* out) {
  out->nrow = nrow;
  out->ncol = ncol;
  out->max_bins = max_bins;
  out->binned_cols.resize(static_cast<size_t>(ncol) * static_cast<size_t>(nrow));
  out->feat_bin_counts.assign(static_cast<size_t>(ncol), 0);
  out->feat_edge_offsets.assign(static_cast<size_t>(ncol) + 1u, 0);

  constexpr int32_t kMaxQuantileSample = 200000;
  std::vector<std::vector<float>> per_feat_edges(static_cast<size_t>(ncol));
  const uint32_t key_lo = static_cast<uint32_t>(seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(seed >> 32);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
  for (int32_t f = 0; f < ncol; ++f) {
    OMP_LOOP_EX_BEGIN();
    std::vector<float> sample_vals;
    if (nrow <= kMaxQuantileSample) {
      sample_vals.reserve(static_cast<size_t>(nrow));
      for (int32_t r = 0; r < nrow; ++r) {
        const float v = data_row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
        if (std::isfinite(v)) {
          sample_vals.push_back(v);
        }
      }
    } else {
      sample_vals.reserve(static_cast<size_t>(kMaxQuantileSample));
      const uint64_t thresh = static_cast<uint64_t>(
          (static_cast<double>(kMaxQuantileSample) / static_cast<double>(nrow)) * 4294967296.0);
      for (int32_t r = 0; r < nrow; ++r) {
        const uint32_t h = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(f),
                                                   static_cast<uint32_t>(r), 0u, kDomainQuantile);
        if (static_cast<uint64_t>(h) < thresh) {
          const float v = data_row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
          if (std::isfinite(v)) {
            sample_vals.push_back(v);
          }
        }
      }
    }

    auto& edges = per_feat_edges[static_cast<size_t>(f)];
    if (!sample_vals.empty()) {
      std::sort(sample_vals.begin(), sample_vals.end());
      std::vector<float> uniq = sample_vals;
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      if (static_cast<int32_t>(uniq.size()) <= max_bins) {
        if (uniq.size() >= 2u) {
          edges.assign(uniq.begin(), uniq.end() - 1);
        }
      } else {
        edges.reserve(static_cast<size_t>(max_bins - 1));
        const size_t n_s = sample_vals.size();
        for (int32_t b = 1; b < max_bins; ++b) {
          const size_t idx = std::min(n_s - 1, (static_cast<size_t>(b) * n_s) / static_cast<size_t>(max_bins));
          const float e = sample_vals[idx];
          if (edges.empty() || e > edges.back()) {
            edges.push_back(e);
          }
        }
        if (!edges.empty() && !(edges.back() < sample_vals.back())) {
          edges.pop_back();
        }
      }
    }

    const int32_t num_bins = static_cast<int32_t>(edges.size()) + 1;
    out->feat_bin_counts[static_cast<size_t>(f)] = num_bins;

    uint8_t* dst_col = out->binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
    for (int32_t r = 0; r < nrow; ++r) {
      const float v = data_row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
      if (std::isnan(v)) {
        dst_col[static_cast<size_t>(r)] = kCausalMissingBin;
      } else if (edges.empty()) {
        dst_col[static_cast<size_t>(r)] = 0u;
      } else {
        const auto it = std::lower_bound(edges.begin(), edges.end(), v);
        dst_col[static_cast<size_t>(r)] = static_cast<uint8_t>(it - edges.begin());
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  int64_t total_edges = 0;
  for (int32_t f = 0; f < ncol; ++f) {
    out->feat_edge_offsets[static_cast<size_t>(f)] = total_edges;
    total_edges += static_cast<int64_t>(per_feat_edges[static_cast<size_t>(f)].size());
  }
  out->feat_edge_offsets[static_cast<size_t>(ncol)] = total_edges;
  out->feat_bin_edges.resize(static_cast<size_t>(total_edges));
  for (int32_t f = 0; f < ncol; ++f) {
    const auto& edges = per_feat_edges[static_cast<size_t>(f)];
    if (!edges.empty()) {
      std::memcpy(out->feat_bin_edges.data() + out->feat_edge_offsets[static_cast<size_t>(f)],
                  edges.data(), edges.size() * sizeof(float));
    }
  }
}

struct LocalTree {
  std::vector<int32_t> feature;
  std::vector<int32_t> left;
  std::vector<int32_t> right;
  std::vector<int32_t> parent;
  std::vector<int32_t> split_bin;
  std::vector<float> threshold;
  std::vector<uint8_t> default_left;
  std::vector<double> leaf_tau;
  std::vector<double> leaf_mean_w;
  std::vector<double> leaf_mean_y;
  std::vector<double> leaf_mean_ww;
  std::vector<double> leaf_mean_wy;
  std::vector<double> leaf_weight;
  std::vector<double> feat_imp;
};

void FitSingleTreeCPU(int32_t tree_id,
                      const CausalBinnedData& binned,
                      const double* y_centered,
                      const double* w_centered,
                      const double* sample_weight,
                      const uint8_t* arm,
                      const CausalForestConfig& cfg,
                      int32_t eff_num_trees,
                      int32_t eff_max_leaves,
                      bool is_binary_raw,
                      bool has_binary_arm,
                      double var_w_tol,
                      LocalTree* tree) {
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const bool use_half_sample =
      (cfg.ci_group_size >= 2 && static_cast<int64_t>(eff_num_trees) >= 2LL * static_cast<int64_t>(cfg.ci_group_size));
  const uint32_t group_id = use_half_sample ? static_cast<uint32_t>(tree_id / cfg.ci_group_size) : 0u;
  const double eff_sub_prob = use_half_sample
                                  ? std::min(1.0, 2.0 * cfg.subsample_fraction)
                                  : cfg.subsample_fraction;
  const uint64_t sub_thresh = (eff_sub_prob >= 1.0)
                                  ? (1ULL << 32)
                                  : static_cast<uint64_t>(eff_sub_prob * 4294967296.0);
  const uint64_t est_thresh = static_cast<uint64_t>(cfg.honest_fraction * 4294967296.0);

  std::vector<int32_t> struct_rows;
  std::vector<int32_t> est_rows;
  struct_rows.reserve(static_cast<size_t>(nrow));
  if (cfg.honest != 0) {
    est_rows.reserve(static_cast<size_t>(nrow));
  }

  CausalMath::BinStats root_stats;
  for (int32_t r = 0; r < nrow; ++r) {
    const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
    if (!(wi > 0.0)) continue;
    if (use_half_sample) {
      const uint32_t hh = CausalMath::CFPhiloxU32(key_lo, key_hi, group_id,
                                                  static_cast<uint32_t>(r), 0u, kDomainHalfSample);
      if ((hh & 1u) != 0u) continue;
    }
    if (sub_thresh < (1ULL << 32)) {
      const uint32_t hs = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                                  static_cast<uint32_t>(r), 0u, kDomainSubsample);
      if (static_cast<uint64_t>(hs) >= sub_thresh) continue;
    }
    if (cfg.honest != 0) {
      const uint32_t he = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                                  static_cast<uint32_t>(r), 0u, kDomainHonest);
      if (static_cast<uint64_t>(he) < est_thresh) {
        est_rows.push_back(r);
        continue;
      }
    }
    struct_rows.push_back(r);
    const double W = w_centered[r];
    const double Y = y_centered[r];
    const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
    root_stats.s1 += wi;
    root_stats.sw += wi * W;
    root_stats.sy += wi * Y;
    root_stats.sww += wi * W * W;
    root_stats.swy += wi * W * Y;
    root_stats.st += wi * A;
  }

  tree->feature.clear();
  tree->left.clear();
  tree->right.clear();
  tree->parent.clear();
  tree->split_bin.clear();
  tree->threshold.clear();
  tree->default_left.clear();
  tree->feat_imp.assign(static_cast<size_t>(ncol), 0.0);

  auto push_leaf = [&](int32_t par) -> int32_t {
    const int32_t id = static_cast<int32_t>(tree->feature.size());
    tree->feature.push_back(-1);
    tree->left.push_back(-1);
    tree->right.push_back(-1);
    tree->parent.push_back(par);
    tree->split_bin.push_back(-1);
    tree->threshold.push_back(0.0f);
    tree->default_left.push_back(1u);
    return id;
  };

  push_leaf(-1);  // root = node 0
  std::vector<CausalMath::BinStats> node_struct_stats(1, root_stats);
  std::vector<int32_t> node_start(1, 0);
  std::vector<int32_t> node_end(1, static_cast<int32_t>(struct_rows.size()));

  std::vector<int32_t> active_nodes = {0};
  int32_t num_leaves = 1;
  const int32_t mtry = std::max<int32_t>(
      1, std::min<int32_t>(ncol, static_cast<int32_t>(std::lround(cfg.colsample_fraction * ncol))));
  std::vector<int32_t> feat_pool(static_cast<size_t>(ncol));
  std::iota(feat_pool.begin(), feat_pool.end(), 0);
  uint32_t col_step = 0u;

  std::vector<CausalMath::BinStats> hist(256);
  std::vector<int32_t> tmp_rows(struct_rows.size());

  struct SplitProposal {
    int32_t node_id = -1;
    int32_t best_feat = -1;
    int32_t best_bin = -1;
    uint8_t best_def_left = 1u;
    double best_gain = -1.0;
    CausalMath::BinStats left_stats;
    CausalMath::BinStats right_stats;
  };

  for (int32_t depth = 0; depth < cfg.max_depth && !active_nodes.empty() && num_leaves < eff_max_leaves; ++depth) {
    std::vector<SplitProposal> proposals;
    proposals.reserve(active_nodes.size());

    for (int32_t node_id : active_nodes) {
      const CausalMath::ParentSplitInfo pinfo = CausalMath::PrepareParent(
          node_struct_stats[static_cast<size_t>(node_id)],
          cfg.criterion, has_binary_arm, var_w_tol,
          static_cast<double>(cfg.min_samples_leaf),
          static_cast<double>(cfg.min_treatment_leaf));
      if (!pinfo.splittable) continue;

      for (int32_t k = 0; k < mtry; ++k) {
        const uint32_t j = k + CausalMath::CFPhiloxBounded(
                                   key_lo, key_hi, static_cast<uint32_t>(tree_id),
                                   &col_step, kDomainColSample, static_cast<uint32_t>(ncol - k));
        std::swap(feat_pool[static_cast<size_t>(k)], feat_pool[static_cast<size_t>(j)]);
      }

      const int32_t r_begin = node_start[static_cast<size_t>(node_id)];
      const int32_t r_end = node_end[static_cast<size_t>(node_id)];
      SplitProposal best;
      best.node_id = node_id;

      for (int32_t fi = 0; fi < mtry; ++fi) {
        const int32_t f = feat_pool[static_cast<size_t>(fi)];
        const int32_t n_bins = binned.feat_bin_counts[static_cast<size_t>(f)];
        const uint8_t* col_bins = binned.binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);

        for (int32_t b = 0; b < n_bins; ++b) hist[static_cast<size_t>(b)].Reset();
        hist[kCausalMissingBin].Reset();

        for (int32_t idx = r_begin; idx < r_end; ++idx) {
          const int32_t r = struct_rows[static_cast<size_t>(idx)];
          const uint8_t b = col_bins[static_cast<size_t>(r)];
          const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
          const double W = w_centered[r];
          const double Y = y_centered[r];
          const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
          auto& h = hist[b];
          h.s1 += wi;
          h.sw += wi * W;
          h.sy += wi * Y;
          h.sww += wi * W * W;
          h.swy += wi * W * Y;
          h.st += wi * A;
        }

        const CausalMath::BinStats& miss_st = hist[kCausalMissingBin];
        CausalMath::BinStats prefix;
        for (int32_t b = 0; b < n_bins - 1; ++b) {
          prefix.Add(hist[static_cast<size_t>(b)]);
          // Direction 0: NaN goes right (left = prefix)
          const double g0 = CausalMath::ScoreSplit(
              pinfo, prefix, cfg.criterion, has_binary_arm, var_w_tol,
              static_cast<double>(cfg.min_samples_leaf),
              static_cast<double>(cfg.min_treatment_leaf),
              cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
          if (g0 > best.best_gain || (g0 > 0.0 && g0 == best.best_gain && f < best.best_feat)) {
            best.best_gain = g0;
            best.best_feat = f;
            best.best_bin = b;
            best.best_def_left = 0u;
            best.left_stats = prefix;
            best.right_stats = pinfo.total.Sub(prefix);
          }
          // Direction 1: NaN goes left (left = prefix + miss_st)
          if (miss_st.s1 > 0.0) {
            CausalMath::BinStats left_with_miss = prefix;
            left_with_miss.Add(miss_st);
            const double g1 = CausalMath::ScoreSplit(
                pinfo, left_with_miss, cfg.criterion, has_binary_arm, var_w_tol,
                static_cast<double>(cfg.min_samples_leaf),
                static_cast<double>(cfg.min_treatment_leaf),
                cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
            if (g1 > best.best_gain || (g1 > 0.0 && g1 == best.best_gain && f < best.best_feat)) {
              best.best_gain = g1;
              best.best_feat = f;
              best.best_bin = b;
              best.best_def_left = 1u;
              best.left_stats = left_with_miss;
              best.right_stats = pinfo.total.Sub(left_with_miss);
            }
          }
        }
        // Missing-vs-present split (all finite bins left, NaN right) — supports missing-only features.
        if (miss_st.s1 > 0.0) {
          const CausalMath::BinStats finite_all = pinfo.total.Sub(miss_st);
          const double gm = CausalMath::ScoreSplit(
              pinfo, finite_all, cfg.criterion, has_binary_arm, var_w_tol,
              static_cast<double>(cfg.min_samples_leaf),
              static_cast<double>(cfg.min_treatment_leaf),
              cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
          if (gm > best.best_gain || (gm > 0.0 && gm == best.best_gain && f < best.best_feat)) {
            best.best_gain = gm;
            best.best_feat = f;
            best.best_bin = n_bins - 1;
            best.best_def_left = 0u;
            best.left_stats = finite_all;
            best.right_stats = miss_st;
          }
        }
      }

      if (best.best_feat >= 0 && best.best_gain > 0.0) {
        proposals.push_back(best);
      }
    }

    if (proposals.empty()) break;

    const int32_t budget = eff_max_leaves - num_leaves;
    if (static_cast<int32_t>(proposals.size()) > budget) {
      std::stable_sort(proposals.begin(), proposals.end(), [](const SplitProposal& a, const SplitProposal& b) {
        if (a.best_gain != b.best_gain) return a.best_gain > b.best_gain;
        return a.node_id < b.node_id;
      });
      proposals.resize(static_cast<size_t>(budget));
    }

    std::vector<int32_t> next_active;
    next_active.reserve(proposals.size() * 2u);

    for (const auto& prop : proposals) {
      const int32_t u = prop.node_id;
      const int32_t f = prop.best_feat;
      const int32_t b = prop.best_bin;
      const uint8_t def_l = prop.best_def_left;
      const int32_t n_bins = binned.feat_bin_counts[static_cast<size_t>(f)];
      const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(f)];
      const float thr = (b < n_bins - 1) ? binned.feat_bin_edges[static_cast<size_t>(edge_off + b)]
                                         : std::numeric_limits<float>::max();

      const int32_t lc = push_leaf(u);
      const int32_t rc = push_leaf(u);
      tree->feature[static_cast<size_t>(u)] = f;
      tree->left[static_cast<size_t>(u)] = lc;
      tree->right[static_cast<size_t>(u)] = rc;
      tree->split_bin[static_cast<size_t>(u)] = b;
      tree->threshold[static_cast<size_t>(u)] = thr;
      tree->default_left[static_cast<size_t>(u)] = def_l;
      tree->feat_imp[static_cast<size_t>(f)] += prop.best_gain;

      const int32_t r_begin = node_start[static_cast<size_t>(u)];
      const int32_t r_end = node_end[static_cast<size_t>(u)];
      const uint8_t* col_bins = binned.binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
      int32_t l_pos = r_begin;
      int32_t r_pos = r_end;
      for (int32_t idx = r_begin; idx < r_end; ++idx) {
        const int32_t r = struct_rows[static_cast<size_t>(idx)];
        const uint8_t bin = col_bins[static_cast<size_t>(r)];
        const bool go_left = (bin == kCausalMissingBin) ? (def_l != 0u) : (static_cast<int32_t>(bin) <= b);
        if (go_left) {
          tmp_rows[static_cast<size_t>(l_pos++)] = r;
        } else {
          tmp_rows[static_cast<size_t>(--r_pos)] = r;
        }
      }
      std::memcpy(struct_rows.data() + r_begin, tmp_rows.data() + r_begin,
                  static_cast<size_t>(r_end - r_begin) * sizeof(int32_t));

      node_struct_stats.push_back(prop.left_stats);
      node_struct_stats.push_back(prop.right_stats);
      node_start.push_back(r_begin);
      node_end.push_back(l_pos);
      node_start.push_back(l_pos);
      node_end.push_back(r_end);

      next_active.push_back(lc);
      next_active.push_back(rc);
      ++num_leaves;
    }

    active_nodes = std::move(next_active);
  }

  // Strict honest leaf estimation: route ONLY disjoint I_est rows down the fixed tree structure.
  // Never falls back to structure outcomes or global training data.
  if (cfg.honest != 0) {
    if (!est_rows.empty()) {
      std::vector<CausalMath::BinStats> est_stats(tree->feature.size());
      for (int32_t r : est_rows) {
        int32_t u = 0;
        while (tree->feature[static_cast<size_t>(u)] >= 0) {
          const int32_t f = tree->feature[static_cast<size_t>(u)];
          const uint8_t bin = binned.binned_cols[static_cast<size_t>(f) * static_cast<size_t>(nrow) +
                                                 static_cast<size_t>(r)];
          const bool go_left = (bin == kCausalMissingBin)
                                   ? (tree->default_left[static_cast<size_t>(u)] != 0u)
                                   : (static_cast<int32_t>(bin) <= tree->split_bin[static_cast<size_t>(u)]);
          u = go_left ? tree->left[static_cast<size_t>(u)] : tree->right[static_cast<size_t>(u)];
        }
        const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        const double W = w_centered[r];
        const double Y = y_centered[r];
        const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
        auto& st = est_stats[static_cast<size_t>(u)];
        st.s1 += wi;
        st.sw += wi * W;
        st.sy += wi * Y;
        st.sww += wi * W * W;
        st.swy += wi * W * Y;
        st.st += wi * A;
      }
      CausalMath::FinalizeCausalTreeLeaves(
          est_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
          tree->feature, tree->left, tree->right, tree->parent,
          &tree->leaf_tau, &tree->leaf_mean_w, &tree->leaf_mean_y,
          &tree->leaf_mean_ww, &tree->leaf_mean_wy, &tree->leaf_weight);
    } else {
      CausalMath::FinalizeCausalTreeLeaves(
          nullptr, is_binary_raw, has_binary_arm, var_w_tol,
          tree->feature, tree->left, tree->right, tree->parent,
          &tree->leaf_tau, &tree->leaf_mean_w, &tree->leaf_mean_y,
          &tree->leaf_mean_ww, &tree->leaf_mean_wy, &tree->leaf_weight);
    }
  } else {
    CausalMath::FinalizeCausalTreeLeaves(
        node_struct_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
        tree->feature, tree->left, tree->right, tree->parent,
        &tree->leaf_tau, &tree->leaf_mean_w, &tree->leaf_mean_y,
        &tree->leaf_mean_ww, &tree->leaf_mean_wy, &tree->leaf_weight);
  }
}

void AssembleModelFromTrees(const std::vector<LocalTree>& trees,
                            int32_t ncol,
                            CausalForestModel* model) {
  const int32_t T = static_cast<int32_t>(trees.size());
  model->tree_node_offsets.resize(static_cast<size_t>(T) + 1u);
  int64_t total_nodes_i64 = 0;
  for (int32_t t = 0; t < T; ++t) {
    if (total_nodes_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("CausalForest: total node count exceeds INT32_MAX.");
    }
    model->tree_node_offsets[static_cast<size_t>(t)] = static_cast<int32_t>(total_nodes_i64);
    total_nodes_i64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].feature.size());
  }
  if (total_nodes_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("CausalForest: total node count (%" PRId64 ") exceeds INT32_MAX.", total_nodes_i64);
  }
  const size_t total_nodes = static_cast<size_t>(total_nodes_i64);
  model->tree_node_offsets[static_cast<size_t>(T)] = static_cast<int32_t>(total_nodes_i64);

  model->node_feature.resize(total_nodes);
  model->node_left.resize(total_nodes);
  model->node_right.resize(total_nodes);
  model->node_threshold.resize(total_nodes);
  model->node_default_left.resize(total_nodes);
  model->node_leaf_tau.resize(total_nodes);
  model->node_leaf_mean_w.resize(total_nodes);
  model->node_leaf_mean_y.resize(total_nodes);
  model->node_leaf_mean_ww.resize(total_nodes);
  model->node_leaf_mean_wy.resize(total_nodes);
  model->node_leaf_weight.resize(total_nodes);
  model->feature_importances.assign(static_cast<size_t>(ncol), 0.0);

  for (int32_t t = 0; t < T; ++t) {
    const auto& tr = trees[static_cast<size_t>(t)];
    const int32_t off = model->tree_node_offsets[static_cast<size_t>(t)];
    const size_t cnt = tr.feature.size();
    std::memcpy(model->node_feature.data() + off, tr.feature.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_left.data() + off, tr.left.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_right.data() + off, tr.right.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_threshold.data() + off, tr.threshold.data(), cnt * sizeof(float));
    std::memcpy(model->node_default_left.data() + off, tr.default_left.data(), cnt * sizeof(uint8_t));
    std::memcpy(model->node_leaf_tau.data() + off, tr.leaf_tau.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_w.data() + off, tr.leaf_mean_w.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_y.data() + off, tr.leaf_mean_y.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_ww.data() + off, tr.leaf_mean_ww.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_wy.data() + off, tr.leaf_mean_wy.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_weight.data() + off, tr.leaf_weight.data(), cnt * sizeof(double));
    for (int32_t f = 0; f < ncol; ++f) {
      model->feature_importances[static_cast<size_t>(f)] += tr.feat_imp[static_cast<size_t>(f)];
    }
  }
}

void VerifyForestHasValidLeaves(const CausalForestModel& model) {
  for (size_t i = 0; i < model.node_leaf_weight.size(); ++i) {
    if (model.node_feature[i] < 0 && model.node_leaf_weight[i] > CausalMath::kEps) {
      return;
    }
  }
  Log::Fatal("CausalForest: no valid trees could be estimated (every tree's estimation sample lacked usable "
             "treatment variation; increase data size, subsample_fraction, or adjust honest_fraction).");
}

void PredictCausalForestCPU(const CausalForestModel& model,
                            const float* data_row_major,
                            int64_t nrow,
                            int32_t ncol,
                            int32_t aggregation_mode,
                            int nthreads,
                            double* out_cate,
                            double* out_std) {
  const int32_t T = model.num_trees;
  const int32_t K = model.ci_group_size;
  const bool want_std = (out_std != nullptr);
  const bool use_blb = (want_std && K >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(K));
  const int32_t G = use_blb ? (T / K) : 0;
  const double inv_k = (K > 0) ? (1.0 / static_cast<double>(K)) : 0.0;
  const double inv_km1 = (K > 1) ? (1.0 / static_cast<double>(K - 1)) : 0.0;
  const int32_t eff_threads = (nrow >= 256) ? nthreads : 1;

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(eff_threads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);

    double sum_tau = 0.0;
    double sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
    int32_t valid_trees = 0;

    // Shifted single-pass BLB accumulators (exact GRF influence-function variance via Sym4x4
    // or exact scalar variance for tree_mean).
    bool has_ref = false;
    double v_ref[4] = {0.0, 0.0, 0.0, 0.0};
    double tau_ref = 0.0;

    int32_t valid_groups = 0;
    double sum_gu[4] = {0.0, 0.0, 0.0, 0.0};
    CausalMath::Sym4x4 sum_guu;
    CausalMath::Sym4x4 sum_W;
    sum_guu.Reset();
    sum_W.Reset();

    double g_u[4] = {0.0, 0.0, 0.0, 0.0};
    CausalMath::Sym4x4 g_uu;
    g_uu.Reset();

    double sum_gtau = 0.0, sum_gtau2 = 0.0, sum_wtau = 0.0;
    double g_tau_s = 0.0, g_tau2_s = 0.0;
    int32_t g_cnt = 0;

    for (int32_t t = 0; t < T; ++t) {
      const int32_t off = model.tree_node_offsets[static_cast<size_t>(t)];
      int32_t u = 0;
      while (true) {
        const int32_t f = model.node_feature[static_cast<size_t>(off + u)];
        if (f < 0) break;
        const float xv = row[static_cast<size_t>(f)];
        const bool go_left = std::isnan(xv)
                                 ? (model.node_default_left[static_cast<size_t>(off + u)] != 0u)
                                 : (xv <= model.node_threshold[static_cast<size_t>(off + u)]);
        u = go_left ? model.node_left[static_cast<size_t>(off + u)]
                    : model.node_right[static_cast<size_t>(off + u)];
      }
      const size_t idx = static_cast<size_t>(off + u);
      const double tau = model.node_leaf_tau[idx];
      const double mw = model.node_leaf_mean_w[idx];
      const double my = model.node_leaf_mean_y[idx];
      const double mww = model.node_leaf_mean_ww[idx];
      const double mwy = model.node_leaf_mean_wy[idx];
      const double wt = model.node_leaf_weight[idx];

      if (wt > CausalMath::kEps) {
        sum_tau += tau;
        sum_mw += mw;
        sum_my += my;
        sum_mww += mww;
        sum_mwy += mwy;
        ++valid_trees;

        if (use_blb && t < G * K) {
          if (!has_ref) {
            v_ref[0] = mw;
            v_ref[1] = my;
            v_ref[2] = mww;
            v_ref[3] = mwy;
            tau_ref = tau;
            has_ref = true;
          }
          if (aggregation_mode == kCausalAggGRF) {
            const double du[4] = {mw - v_ref[0], my - v_ref[1], mww - v_ref[2], mwy - v_ref[3]};
            for (int j = 0; j < 4; ++j) g_u[j] += du[j];
            g_uu.AddOuter(du, 1.0);
          } else {
            const double dt = tau - tau_ref;
            g_tau_s += dt;
            g_tau2_s += dt * dt;
          }
          ++g_cnt;
        }
      }

      if (use_blb && t < G * K && ((t + 1) % K == 0)) {
        if (g_cnt == K) {
          if (aggregation_mode == kCausalAggGRF) {
            const double g_mean[4] = {g_u[0] * inv_k, g_u[1] * inv_k, g_u[2] * inv_k, g_u[3] * inv_k};
            sum_W.AddScaled(g_uu, inv_km1);
            sum_W.AddOuter(g_mean, -static_cast<double>(K) * inv_km1);
            for (int j = 0; j < 4; ++j) sum_gu[j] += g_mean[j];
            sum_guu.AddOuter(g_mean, 1.0);
          } else {
            const double g_m = g_tau_s * inv_k;
            const double w_num = g_tau2_s - static_cast<double>(K) * g_m * g_m;
            sum_wtau += (w_num > 0.0 ? w_num : 0.0) * inv_km1;
            sum_gtau += g_m;
            sum_gtau2 += g_m * g_m;
          }
          ++valid_groups;
        }
        g_u[0] = g_u[1] = g_u[2] = g_u[3] = 0.0;
        g_uu.Reset();
        g_tau_s = g_tau2_s = 0.0;
        g_cnt = 0;
      }
    }

    double pred = CausalMath::CFNaN();
    double se = CausalMath::CFNaN();
    if (valid_trees > 0) {
      const double inv_t = 1.0 / static_cast<double>(valid_trees);
      if (aggregation_mode == kCausalAggGRF) {
        const double avg_w = sum_mw * inv_t;
        const double avg_y = sum_my * inv_t;
        const double var_w = sum_mww * inv_t - avg_w * avg_w;
        if (var_w > model.var_w_tol) {
          pred = (sum_mwy * inv_t - avg_w * avg_y) / var_w;
          if (want_std && use_blb && valid_groups >= 2) {
            const double inv_g = 1.0 / static_cast<double>(valid_groups);
            const double inv_gm1 = 1.0 / static_cast<double>(valid_groups - 1);
            const double mean_gu[4] = {sum_gu[0] * inv_g, sum_gu[1] * inv_g,
                                       sum_gu[2] * inv_g, sum_gu[3] * inv_g};
            CausalMath::Sym4x4 B;
            B.Reset();
            B.AddScaled(sum_guu, inv_gm1);
            B.AddOuter(mean_gu, -static_cast<double>(valid_groups) * inv_gm1);

            const double inv_vw = 1.0 / var_w;
            const double a[4] = {(2.0 * pred * avg_w - avg_y) * inv_vw,
                                 -avg_w * inv_vw,
                                 -pred * inv_vw,
                                 inv_vw};
            const double v_total = B.QuadForm(a);
            const double v_within = sum_W.QuadForm(a) * inv_g;
            const double var_est = CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K);
            se = std::sqrt(var_est);
          }
        }
      } else {
        pred = sum_tau * inv_t;
        if (want_std && use_blb && valid_groups >= 2) {
          const double inv_g = 1.0 / static_cast<double>(valid_groups);
          const double mean_g = sum_gtau * inv_g;
          const double b_num = sum_gtau2 - static_cast<double>(valid_groups) * mean_g * mean_g;
          const double v_total = (b_num > 0.0 ? b_num : 0.0) / static_cast<double>(valid_groups - 1);
          const double v_within = sum_wtau * inv_g;
          const double var_est = CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K);
          se = std::sqrt(var_est);
        }
      }
    }
    out_cate[r] = pred;
    if (want_std) {
      out_std[r] = se;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void AccumulateATEInfluenceCPU(const CausalForestModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               int32_t ncol,
                               int32_t aggregation_mode,
                               int nthreads,
                               double* out_cate_sum,
                               int64_t* out_valid_rows,
                               std::vector<double>* out_tree_psi_sum,
                               std::vector<int64_t>* out_tree_valid_rows) {
  const int32_t T = model.num_trees;
  out_tree_psi_sum->assign(static_cast<size_t>(T), 0.0);
  out_tree_valid_rows->assign(static_cast<size_t>(T), 0);
  *out_cate_sum = 0.0;
  *out_valid_rows = 0;

  const int eff_threads = (nrow >= 256) ? nthreads : 1;
  std::vector<double> thr_cate(static_cast<size_t>(eff_threads), 0.0);
  std::vector<int64_t> thr_rows(static_cast<size_t>(eff_threads), 0);
  std::vector<std::vector<double>> thr_psi(static_cast<size_t>(eff_threads),
                                           std::vector<double>(static_cast<size_t>(T), 0.0));
  std::vector<std::vector<int64_t>> thr_tcnt(static_cast<size_t>(eff_threads),
                                             std::vector<int64_t>(static_cast<size_t>(T), 0));

  OMP_INIT_EX();
  #pragma omp parallel num_threads(eff_threads)
  {
    const int tid = omp_get_thread_num();
    std::vector<size_t> leaf_idx(static_cast<size_t>(T), 0);
    #pragma omp for schedule(static)
    for (int64_t r = 0; r < nrow; ++r) {
      OMP_LOOP_EX_BEGIN();
      const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
      double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
      int32_t valid_trees = 0;

      for (int32_t t = 0; t < T; ++t) {
        const int32_t off = model.tree_node_offsets[static_cast<size_t>(t)];
        int32_t u = 0;
        while (true) {
          const int32_t f = model.node_feature[static_cast<size_t>(off + u)];
          if (f < 0) break;
          const float xv = row[static_cast<size_t>(f)];
          const bool go_left = std::isnan(xv)
                                   ? (model.node_default_left[static_cast<size_t>(off + u)] != 0u)
                                   : (xv <= model.node_threshold[static_cast<size_t>(off + u)]);
          u = go_left ? model.node_left[static_cast<size_t>(off + u)]
                      : model.node_right[static_cast<size_t>(off + u)];
        }
        const size_t idx = static_cast<size_t>(off + u);
        leaf_idx[static_cast<size_t>(t)] = idx;
        if (model.node_leaf_weight[idx] > CausalMath::kEps) {
          sum_tau += model.node_leaf_tau[idx];
          sum_mw += model.node_leaf_mean_w[idx];
          sum_my += model.node_leaf_mean_y[idx];
          sum_mww += model.node_leaf_mean_ww[idx];
          sum_mwy += model.node_leaf_mean_wy[idx];
          ++valid_trees;
        }
      }
      if (valid_trees == 0) continue;

      const double inv_vt = 1.0 / static_cast<double>(valid_trees);
      double pred = 0.0;
      double avg_w = 0.0, avg_y = 0.0, var_w = 0.0;
      if (aggregation_mode == kCausalAggGRF) {
        avg_w = sum_mw * inv_vt;
        avg_y = sum_my * inv_vt;
        var_w = sum_mww * inv_vt - avg_w * avg_w;
        if (!(var_w > model.var_w_tol)) continue;
        pred = (sum_mwy * inv_vt - avg_w * avg_y) / var_w;
      } else {
        pred = sum_tau * inv_vt;
      }

      thr_cate[static_cast<size_t>(tid)] += pred;
      thr_rows[static_cast<size_t>(tid)] += 1;

      const double scale_t = static_cast<double>(T) * inv_vt;
      auto& l_psi = thr_psi[static_cast<size_t>(tid)];
      auto& l_cnt = thr_tcnt[static_cast<size_t>(tid)];
      for (int32_t t = 0; t < T; ++t) {
        const size_t idx = leaf_idx[static_cast<size_t>(t)];
        if (!(model.node_leaf_weight[idx] > CausalMath::kEps)) continue;
        double psi = 0.0;
        if (aggregation_mode == kCausalAggGRF) {
          const double mw = model.node_leaf_mean_w[idx];
          const double my = model.node_leaf_mean_y[idx];
          const double mww = model.node_leaf_mean_ww[idx];
          const double mwy = model.node_leaf_mean_wy[idx];
          const double num = (mwy - mw * avg_y - avg_w * my + avg_w * avg_y) -
                             pred * (mww - 2.0 * avg_w * mw + avg_w * avg_w);
          psi = scale_t * (num / var_w);
        } else {
          psi = scale_t * (model.node_leaf_tau[idx] - pred);
        }
        l_psi[static_cast<size_t>(t)] += psi;
        l_cnt[static_cast<size_t>(t)] += 1;
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();

  for (int tid = 0; tid < eff_threads; ++tid) {
    *out_cate_sum += thr_cate[static_cast<size_t>(tid)];
    *out_valid_rows += thr_rows[static_cast<size_t>(tid)];
    for (int32_t t = 0; t < T; ++t) {
      (*out_tree_psi_sum)[static_cast<size_t>(t)] += thr_psi[static_cast<size_t>(tid)][static_cast<size_t>(t)];
      (*out_tree_valid_rows)[static_cast<size_t>(t)] += thr_tcnt[static_cast<size_t>(tid)][static_cast<size_t>(t)];
    }
  }
}

template <typename T>
void AppendPOD(std::string* out, const T& val) {
  out->append(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
void AppendVec(std::string* out, const std::vector<T>& v) {
  if (!v.empty()) {
    out->append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
  }
}

template <typename T>
void ReadPOD(const char* data, size_t len, size_t* off, T* out) {
  if (*off > len || sizeof(T) > len - *off) {
    Log::Fatal("CausalForest deserialize: truncated buffer.");
  }
  std::memcpy(out, data + *off, sizeof(T));
  *off += sizeof(T);
}

template <typename T>
void ReadVec(const char* data, size_t len, size_t* off, size_t count, std::vector<T>* out) {
  if (*off > len || count > (len - *off) / sizeof(T)) {
    Log::Fatal("CausalForest deserialize: truncated vector payload.");
  }
  out->resize(count);
  if (count > 0) {
    std::memcpy(out->data(), data + *off, count * sizeof(T));
    *off += count * sizeof(T);
  }
}

}  // namespace

void FitCausalForest(const float* data_row_major,
                     int64_t nrow,
                     int32_t ncol,
                     const double* y,
                     const double* treatment,
                     const double* sample_weight,
                     const uint8_t* treatment_arm,
                     const CausalForestConfig& cfg,
                     std::unique_ptr<CausalForestModel>* out_model) {
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(out_model);
  *out_model = nullptr;

  ValidatedInputs vi;
  ValidateAndCenterCausalInputs(nrow, ncol, y, treatment, sample_weight, treatment_arm, cfg, &vi);

  const int32_t nrow32 = static_cast<int32_t>(nrow);
  const int nthreads = EffectiveThreads(cfg.num_threads);

  CausalBinnedData binned;
  BuildCausalBinnedData(data_row_major, nrow32, ncol, cfg.max_bins, cfg.seed, nthreads, &binned);

  CausalForestConfig eff_cfg = cfg;
  eff_cfg.num_trees = vi.eff_num_trees;
  eff_cfg.max_leaves = vi.eff_max_leaves;

  auto model = std::unique_ptr<CausalForestModel>(new CausalForestModel());
  model->num_trees = eff_cfg.num_trees;
  model->num_features = ncol;
  model->max_depth = eff_cfg.max_depth;
  model->max_leaves = eff_cfg.max_leaves;
  model->max_bins = eff_cfg.max_bins;
  model->min_samples_leaf = eff_cfg.min_samples_leaf;
  model->min_treatment_leaf = eff_cfg.min_treatment_leaf;
  model->criterion = eff_cfg.criterion;
  model->honest = eff_cfg.honest;
  model->honest_fraction = eff_cfg.honest_fraction;
  model->subsample_fraction = eff_cfg.subsample_fraction;
  model->colsample_fraction = eff_cfg.colsample_fraction;
  model->alpha_imbalance = eff_cfg.alpha_imbalance;
  model->stabilize_splits = eff_cfg.stabilize_splits;
  model->normalization_penalty = eff_cfg.normalization_penalty;
  model->ci_group_size = eff_cfg.ci_group_size;
  model->default_aggregation = eff_cfg.default_aggregation;
  model->is_binary_treatment = vi.is_binary_raw ? 1 : 0;
  model->has_binary_arm = vi.has_binary_arm ? 1 : 0;
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(eff_cfg.use_cuda, "FitCausalForest");
#ifdef USE_METAL
  // Calibrated Metal-only auto routing (explicit device="metal" always uses Metal):
  // route small workloads to CPU where multi-core Apple Silicon beats GPU launch overhead.
  if (resolved_dev == SpecializedDevice::kMetal &&
      eff_cfg.use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto)) {
    const int64_t work = static_cast<int64_t>(nrow) * static_cast<int64_t>(ncol) *
                         static_cast<int64_t>(eff_cfg.num_trees);
    if (work < 35000000LL) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif  // USE_METAL
  model->device_id = eff_cfg.gpu_device_id;
  model->trained_on_cuda = (resolved_dev == SpecializedDevice::kCUDA);
  model->seed = eff_cfg.seed;
  model->y_offset = vi.y_offset;
  model->w_offset = vi.w_offset;
  model->var_w_tol = vi.var_w_tol;

  const uint8_t* arm_ptr = vi.has_binary_arm ? vi.arm_buf.data() : nullptr;

  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    FitCausalForestCUDA(binned, vi.y_centered.data(), vi.w_centered.data(), sample_weight, arm_ptr,
                        eff_cfg, vi.is_binary_raw, vi.has_binary_arm, vi.var_w_tol, model.get());
#endif  // USE_CUDA
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    FitCausalForestMetal(binned, vi.y_centered.data(), vi.w_centered.data(), sample_weight, arm_ptr,
                         eff_cfg, vi.is_binary_raw, vi.has_binary_arm, vi.var_w_tol, model.get());
#endif  // USE_METAL
  } else {
    std::vector<LocalTree> trees(static_cast<size_t>(eff_cfg.num_trees));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int32_t t = 0; t < eff_cfg.num_trees; ++t) {
      OMP_LOOP_EX_BEGIN();
      FitSingleTreeCPU(t, binned, vi.y_centered.data(), vi.w_centered.data(), sample_weight, arm_ptr,
                       eff_cfg, eff_cfg.num_trees, eff_cfg.max_leaves,
                       vi.is_binary_raw, vi.has_binary_arm, vi.var_w_tol,
                       &trees[static_cast<size_t>(t)]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    AssembleModelFromTrees(trees, ncol, model.get());
  }

  VerifyForestHasValidLeaves(*model);
  *out_model = std::move(model);
}

void PredictCausalForest(const CausalForestModel& model,
                         const float* data_row_major,
                         int64_t nrow,
                         int32_t ncol,
                         int32_t aggregation_mode,
                         int32_t use_cuda,
                         int32_t num_threads,
                         double* out_cate,
                         double* out_std) {
  if (nrow < 0) {
    Log::Fatal("CausalForest predict: nrow (%" PRId64 ") must be >= 0.", nrow);
  }
  if (ncol != model.num_features) {
    Log::Fatal("CausalForest predict: ncol (%d) != fitted num_features (%d).", ncol, model.num_features);
  }
  const int32_t eff_agg = (aggregation_mode < 0) ? model.default_aggregation : aggregation_mode;
  if (eff_agg != kCausalAggGRF && eff_agg != kCausalAggTreeMean) {
    Log::Fatal("CausalForest predict: invalid aggregation_mode (%d); expected -1, 0 (grf), or 1 (tree_mean).",
               aggregation_mode);
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "PredictCausalForest");
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal &&
      use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      static_cast<int64_t>(nrow) * static_cast<int64_t>(model.num_trees) < 500000LL) {
    resolved_dev = SpecializedDevice::kCPU;
  }
#endif  // USE_METAL
  if (nrow == 0) {
    return;
  }
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(out_cate);
  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    PredictCausalForestCUDA(model, data_row_major, nrow, ncol, eff_agg, out_cate, out_std);
#endif  // USE_CUDA
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    PredictCausalForestMetal(model, data_row_major, nrow, ncol, eff_agg,
                             EffectiveThreads(num_threads), out_cate, out_std);
#endif  // USE_METAL
  } else {
    PredictCausalForestCPU(model, data_row_major, nrow, ncol, eff_agg,
                           EffectiveThreads(num_threads), out_cate, out_std);
  }
}

void PredictCausalForestInterval(const CausalForestModel& model,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t aggregation_mode,
                                 double alpha,
                                 int32_t use_cuda,
                                 int32_t num_threads,
                                 double* out_cate,
                                 double* out_lower,
                                 double* out_upper) {
  if (!std::isfinite(alpha) || alpha <= 0.0 || alpha >= 1.0) {
    Log::Fatal("CausalForest predict_interval: alpha (%g) must lie in (0, 1).", alpha);
  }
  if (nrow < 0) {
    Log::Fatal("CausalForest predict_interval: nrow (%" PRId64 ") must be >= 0.", nrow);
  }
  if (nrow == 0) {
    if (ncol != model.num_features) {
      Log::Fatal("CausalForest predict_interval: ncol (%d) != fitted num_features (%d).", ncol, model.num_features);
    }
    return;
  }
  CHECK_NOTNULL(out_cate);
  CHECK_NOTNULL(out_lower);
  CHECK_NOTNULL(out_upper);

  std::vector<double> std_buf(static_cast<size_t>(nrow));
  PredictCausalForest(model, data_row_major, nrow, ncol, aggregation_mode,
                      use_cuda, num_threads, out_cate, std_buf.data());
  const double z = CausalMath::NormalQuantile(1.0 - 0.5 * alpha);
  for (int64_t i = 0; i < nrow; ++i) {
    const double c = out_cate[i];
    const double s = std_buf[static_cast<size_t>(i)];
    out_lower[i] = c - z * s;
    out_upper[i] = c + z * s;
  }
}

void EstimateCausalForestATE(const CausalForestModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t aggregation_mode,
                             double alpha,
                             int32_t use_cuda,
                             int32_t num_threads,
                             double* out_ate,
                             double* out_se,
                             double* out_lower,
                             double* out_upper) {
  if (!std::isfinite(alpha) || alpha <= 0.0 || alpha >= 1.0) {
    Log::Fatal("CausalForest estimate_ate: alpha (%g) must lie in (0, 1).", alpha);
  }
  if (nrow < 0) {
    Log::Fatal("CausalForest estimate_ate: nrow (%" PRId64 ") must be >= 0.", nrow);
  }
  if (ncol != model.num_features) {
    Log::Fatal("CausalForest estimate_ate: ncol (%d) != fitted num_features (%d).", ncol, model.num_features);
  }
  const int32_t eff_agg = (aggregation_mode < 0) ? model.default_aggregation : aggregation_mode;
  if (eff_agg != kCausalAggGRF && eff_agg != kCausalAggTreeMean) {
    Log::Fatal("CausalForest estimate_ate: invalid aggregation_mode (%d).", aggregation_mode);
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "EstimateCausalForestATE");
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal &&
      use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      static_cast<int64_t>(nrow) * static_cast<int64_t>(model.num_trees) < 500000LL) {
    resolved_dev = SpecializedDevice::kCPU;
  }
#endif  // USE_METAL
  CHECK_NOTNULL(out_ate);

  const double nan_val = CausalMath::CFNaN();
  if (nrow == 0) {
    *out_ate = nan_val;
    if (out_se != nullptr) *out_se = nan_val;
    if (out_lower != nullptr) *out_lower = nan_val;
    if (out_upper != nullptr) *out_upper = nan_val;
    return;
  }
  CHECK_NOTNULL(data_row_major);

  double cate_sum = 0.0;
  int64_t valid_rows = 0;
  std::vector<double> tree_psi_sum;
  std::vector<int64_t> tree_valid_rows;

  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    AccumulateATEInfluenceCUDA(model, data_row_major, nrow, ncol, eff_agg,
                               &cate_sum, &valid_rows, &tree_psi_sum, &tree_valid_rows);
#endif  // USE_CUDA
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    AccumulateATEInfluenceMetal(model, data_row_major, nrow, ncol, eff_agg,
                                EffectiveThreads(num_threads),
                                &cate_sum, &valid_rows, &tree_psi_sum, &tree_valid_rows);
#endif  // USE_METAL
  } else {
    AccumulateATEInfluenceCPU(model, data_row_major, nrow, ncol, eff_agg,
                              EffectiveThreads(num_threads),
                              &cate_sum, &valid_rows, &tree_psi_sum, &tree_valid_rows);
  }

  if (valid_rows == 0) {
    *out_ate = nan_val;
    if (out_se != nullptr) *out_se = nan_val;
    if (out_lower != nullptr) *out_lower = nan_val;
    if (out_upper != nullptr) *out_upper = nan_val;
    return;
  }

  const double ate = cate_sum / static_cast<double>(valid_rows);
  double se = nan_val;

  const int32_t T = model.num_trees;
  const int32_t K = model.ci_group_size;
  if (K >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(K)) {
    const int32_t G = T / K;
    const double inv_rows = 1.0 / static_cast<double>(valid_rows);
    const double inv_k = 1.0 / static_cast<double>(K);
    const double inv_km1 = 1.0 / static_cast<double>(K - 1);

    std::vector<double> group_means;
    group_means.reserve(static_cast<size_t>(G));
    double sum_within = 0.0;

    for (int32_t g = 0; g < G; ++g) {
      bool group_ok = true;
      double g_sum = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        const size_t t = static_cast<size_t>(g * K + j);
        if (tree_valid_rows[t] == 0) {
          group_ok = false;
          break;
        }
        g_sum += tree_psi_sum[t] * inv_rows;
      }
      if (!group_ok) continue;
      const double g_mean = g_sum * inv_k;
      double sq = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        const size_t t = static_cast<size_t>(g * K + j);
        const double d = tree_psi_sum[t] * inv_rows - g_mean;
        sq += d * d;
      }
      sum_within += sq * inv_km1;
      group_means.push_back(g_mean);
    }

    const int32_t valid_groups = static_cast<int32_t>(group_means.size());
    if (valid_groups >= 2) {
      double mean_g = 0.0;
      for (double gm : group_means) mean_g += gm;
      mean_g /= static_cast<double>(valid_groups);
      double b_sq = 0.0;
      for (double gm : group_means) {
        const double d = gm - mean_g;
        b_sq += d * d;
      }
      const double v_total = b_sq / static_cast<double>(valid_groups - 1);
      const double v_within = sum_within / static_cast<double>(valid_groups);
      const double var_est = CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K);
      se = std::sqrt(var_est);
    }
  }

  const double z = CausalMath::NormalQuantile(1.0 - 0.5 * alpha);
  *out_ate = ate;
  if (out_se != nullptr) *out_se = se;
  if (out_lower != nullptr) *out_lower = ate - z * se;
  if (out_upper != nullptr) *out_upper = ate + z * se;
}

void ComputeUpliftMetrics(const double* y_true,
                          const double* uplift_pred,
                          const double* treatment,
                          int64_t nrow,
                          double k_fraction,
                          int32_t normalize,
                          double* out_qini,
                          double* out_auuc,
                          double* out_uplift_at_k) {
  if (nrow < 1) {
    Log::Fatal("UpliftMetrics: inputs must be non-empty (nrow >= 1).");
  }
  CHECK_NOTNULL(y_true);
  CHECK_NOTNULL(uplift_pred);
  CHECK_NOTNULL(treatment);
  if (out_uplift_at_k != nullptr && (!std::isfinite(k_fraction) || k_fraction <= 0.0 || k_fraction > 1.0)) {
    Log::Fatal("UpliftMetrics: k_fraction (%g) must lie in (0, 1].", k_fraction);
  }

  double total_nt = 0.0;
  double total_nc = 0.0;
  for (int64_t i = 0; i < nrow; ++i) {
    if (!std::isfinite(y_true[i])) {
      Log::Fatal("UpliftMetrics: y_true[%" PRId64 "] is non-finite.", i);
    }
    if (!std::isfinite(uplift_pred[i])) {
      Log::Fatal("UpliftMetrics: uplift_pred[%" PRId64 "] is non-finite.", i);
    }
    const double t = treatment[i];
    if (t == 1.0) {
      total_nt += 1.0;
    } else if (t == 0.0) {
      total_nc += 1.0;
    } else {
      Log::Fatal("UpliftMetrics: treatment[%" PRId64 "] (%g) must be binary {0, 1}.", i, t);
    }
  }
  if (total_nt <= 0.0 || total_nc <= 0.0) {
    Log::Fatal("UpliftMetrics: both treated (1) and control (0) observations are required.");
  }

  std::vector<int64_t> order(static_cast<size_t>(nrow));
  std::iota(order.begin(), order.end(), int64_t{0});
  std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    return uplift_pred[a] > uplift_pred[b];
  });

  // Evaluate curves strictly at distinct predicted score thresholds (tie blocks aggregated as a unit)
  // for exact permutation invariance and a neutral 0.0 baseline on constant predictions.
  const double inv_n = 1.0 / static_cast<double>(nrow);
  const int64_t top_n = std::max<int64_t>(
      1, static_cast<int64_t>(std::ceil(k_fraction * static_cast<double>(nrow))));

  double prev_x = 0.0;
  double prev_qini = 0.0;
  double prev_auuc = 0.0;
  double area_qini = 0.0;
  double area_auuc = 0.0;

  double cum_nt = 0.0, cum_nc = 0.0, cum_yt = 0.0, cum_yc = 0.0;
  double top_nt = 0.0, top_nc = 0.0, top_yt = 0.0, top_yc = 0.0;
  bool top_done = false;

  int64_t pos = 0;
  while (pos < nrow) {
    const double score = uplift_pred[order[static_cast<size_t>(pos)]];
    int64_t end = pos + 1;
    while (end < nrow && uplift_pred[order[static_cast<size_t>(end)]] == score) {
      ++end;
    }
    double blk_nt = 0.0, blk_nc = 0.0, blk_yt = 0.0, blk_yc = 0.0;
    for (int64_t j = pos; j < end; ++j) {
      const int64_t idx = order[static_cast<size_t>(j)];
      if (treatment[idx] == 1.0) {
        blk_nt += 1.0;
        blk_yt += y_true[idx];
      } else {
        blk_nc += 1.0;
        blk_yc += y_true[idx];
      }
    }

    if (!top_done) {
      if (end <= top_n) {
        top_nt += blk_nt;
        top_nc += blk_nc;
        top_yt += blk_yt;
        top_yc += blk_yc;
        if (end == top_n) top_done = true;
      } else {
        // Expected (permutation-invariant) inclusion fraction for a tie block spanning top_n.
        const double frac = static_cast<double>(top_n - pos) / static_cast<double>(end - pos);
        top_nt += frac * blk_nt;
        top_nc += frac * blk_nc;
        top_yt += frac * blk_yt;
        top_yc += frac * blk_yc;
        top_done = true;
      }
    }

    cum_nt += blk_nt;
    cum_nc += blk_nc;
    cum_yt += blk_yt;
    cum_yc += blk_yc;

    const double cur_x = static_cast<double>(end) * inv_n;
    const double cur_qini = (cum_nc > 0.0) ? (cum_yt - cum_yc * (cum_nt / cum_nc)) : cum_yt;
    const double rate_t = (cum_nt > 0.0) ? (cum_yt / cum_nt) : 0.0;
    const double rate_c = (cum_nc > 0.0) ? (cum_yc / cum_nc) : 0.0;
    const double cur_auuc = (rate_t - rate_c) * cur_x;

    const double dx = cur_x - prev_x;
    area_qini += 0.5 * (prev_qini + cur_qini) * dx;
    area_auuc += 0.5 * (prev_auuc + cur_auuc) * dx;

    prev_x = cur_x;
    prev_qini = cur_qini;
    prev_auuc = cur_auuc;
    pos = end;
  }

  if (out_qini != nullptr) {
    const double area_rand = 0.5 * prev_qini;
    const double diff = area_qini - area_rand;
    *out_qini = (normalize != 0) ? (diff / total_nt) : diff;
  }
  if (out_auuc != nullptr) {
    const double area_rand = 0.5 * prev_auuc;
    *out_auuc = (normalize != 0) ? (area_auuc - area_rand) : area_auuc;
  }
  if (out_uplift_at_k != nullptr) {
    if (top_nt <= 0.0 || top_nc <= 0.0) {
      *out_uplift_at_k = CausalMath::CFNaN();
    } else {
      *out_uplift_at_k = (top_yt / top_nt) - (top_yc / top_nc);
    }
  }
}

size_t ComputeCausalForestSerializedBytes(const CausalForestModel& model) {
  const size_t total_nodes = model.node_feature.size();
  const size_t T = static_cast<size_t>(model.num_trees);
  const size_t P = static_cast<size_t>(model.num_features);
  size_t bytes = 4u + sizeof(uint32_t);  // magic + version
  bytes += 17u * sizeof(int32_t) + 7u * sizeof(double) + sizeof(uint64_t) + sizeof(int64_t);
  bytes += (T + 1u) * sizeof(int32_t);
  bytes += total_nodes * (3u * sizeof(int32_t) + sizeof(float) + sizeof(uint8_t) + 6u * sizeof(double));
  bytes += P * sizeof(double);
  return bytes;
}

void SerializeCausalForest(const CausalForestModel& model, std::string* out_bytes) {
  CHECK_NOTNULL(out_bytes);
  out_bytes->clear();
  out_bytes->reserve(ComputeCausalForestSerializedBytes(model));

  out_bytes->append(kCausalForestMagic, 4);
  AppendPOD<uint32_t>(out_bytes, kCausalForestFormatVersion);
  AppendPOD<int32_t>(out_bytes, model.num_trees);
  AppendPOD<int32_t>(out_bytes, model.num_features);
  AppendPOD<int32_t>(out_bytes, model.max_depth);
  AppendPOD<int32_t>(out_bytes, model.max_leaves);
  AppendPOD<int32_t>(out_bytes, model.max_bins);
  AppendPOD<int32_t>(out_bytes, model.min_samples_leaf);
  AppendPOD<int32_t>(out_bytes, model.min_treatment_leaf);
  AppendPOD<int32_t>(out_bytes, model.criterion);
  AppendPOD<int32_t>(out_bytes, model.honest);
  AppendPOD<int32_t>(out_bytes, model.stabilize_splits);
  AppendPOD<int32_t>(out_bytes, model.normalization_penalty);
  AppendPOD<int32_t>(out_bytes, model.ci_group_size);
  AppendPOD<int32_t>(out_bytes, model.default_aggregation);
  AppendPOD<int32_t>(out_bytes, model.is_binary_treatment);
  AppendPOD<int32_t>(out_bytes, model.has_binary_arm);
  AppendPOD<int32_t>(out_bytes, model.device_id);
  AppendPOD<int32_t>(out_bytes, model.trained_on_cuda ? 1 : 0);
  AppendPOD<double>(out_bytes, model.honest_fraction);
  AppendPOD<double>(out_bytes, model.subsample_fraction);
  AppendPOD<double>(out_bytes, model.colsample_fraction);
  AppendPOD<double>(out_bytes, model.alpha_imbalance);
  AppendPOD<double>(out_bytes, model.y_offset);
  AppendPOD<double>(out_bytes, model.w_offset);
  AppendPOD<double>(out_bytes, model.var_w_tol);
  AppendPOD<uint64_t>(out_bytes, model.seed);
  AppendPOD<int64_t>(out_bytes, static_cast<int64_t>(model.node_feature.size()));

  AppendVec(out_bytes, model.tree_node_offsets);
  AppendVec(out_bytes, model.node_feature);
  AppendVec(out_bytes, model.node_left);
  AppendVec(out_bytes, model.node_right);
  AppendVec(out_bytes, model.node_threshold);
  AppendVec(out_bytes, model.node_default_left);
  AppendVec(out_bytes, model.node_leaf_tau);
  AppendVec(out_bytes, model.node_leaf_mean_w);
  AppendVec(out_bytes, model.node_leaf_mean_y);
  AppendVec(out_bytes, model.node_leaf_mean_ww);
  AppendVec(out_bytes, model.node_leaf_mean_wy);
  AppendVec(out_bytes, model.node_leaf_weight);
  AppendVec(out_bytes, model.feature_importances);
}

void DeserializeCausalForest(const char* buffer,
                             size_t buffer_len,
                             int32_t gpu_device_id,
                             std::unique_ptr<CausalForestModel>* out_model) {
  CHECK_NOTNULL(out_model);
  *out_model = nullptr;
  if (buffer == nullptr || buffer_len < 8u) {
    Log::Fatal("CausalForest deserialize: invalid or truncated buffer.");
  }
  if (std::memcmp(buffer, kCausalForestMagic, 4) != 0) {
    Log::Fatal("CausalForest deserialize: invalid magic bytes (expected FLCF).");
  }
  size_t off = 4u;
  uint32_t ver = 0u;
  ReadPOD(buffer, buffer_len, &off, &ver);
  if (ver != kCausalForestFormatVersion) {
    Log::Fatal("CausalForest deserialize: unsupported format version %u.", ver);
  }

  auto m = std::unique_ptr<CausalForestModel>(new CausalForestModel());
  int32_t trained_cuda_int = 0;
  int64_t total_nodes_i64 = 0;
  ReadPOD(buffer, buffer_len, &off, &m->num_trees);
  ReadPOD(buffer, buffer_len, &off, &m->num_features);
  ReadPOD(buffer, buffer_len, &off, &m->max_depth);
  ReadPOD(buffer, buffer_len, &off, &m->max_leaves);
  ReadPOD(buffer, buffer_len, &off, &m->max_bins);
  ReadPOD(buffer, buffer_len, &off, &m->min_samples_leaf);
  ReadPOD(buffer, buffer_len, &off, &m->min_treatment_leaf);
  ReadPOD(buffer, buffer_len, &off, &m->criterion);
  ReadPOD(buffer, buffer_len, &off, &m->honest);
  ReadPOD(buffer, buffer_len, &off, &m->stabilize_splits);
  ReadPOD(buffer, buffer_len, &off, &m->normalization_penalty);
  ReadPOD(buffer, buffer_len, &off, &m->ci_group_size);
  ReadPOD(buffer, buffer_len, &off, &m->default_aggregation);
  ReadPOD(buffer, buffer_len, &off, &m->is_binary_treatment);
  ReadPOD(buffer, buffer_len, &off, &m->has_binary_arm);
  ReadPOD(buffer, buffer_len, &off, &m->device_id);
  ReadPOD(buffer, buffer_len, &off, &trained_cuda_int);
  ReadPOD(buffer, buffer_len, &off, &m->honest_fraction);
  ReadPOD(buffer, buffer_len, &off, &m->subsample_fraction);
  ReadPOD(buffer, buffer_len, &off, &m->colsample_fraction);
  ReadPOD(buffer, buffer_len, &off, &m->alpha_imbalance);
  ReadPOD(buffer, buffer_len, &off, &m->y_offset);
  ReadPOD(buffer, buffer_len, &off, &m->w_offset);
  ReadPOD(buffer, buffer_len, &off, &m->var_w_tol);
  ReadPOD(buffer, buffer_len, &off, &m->seed);
  ReadPOD(buffer, buffer_len, &off, &total_nodes_i64);

  m->trained_on_cuda = (trained_cuda_int != 0);
  if (gpu_device_id >= 0) {
    m->device_id = gpu_device_id;
  }
  if (m->device_id < 0) {
    m->device_id = 0;
  }

  // Validate header invariants before allocating vectors.
  if (m->num_trees < 1 || m->num_features < 1 ||
      m->max_depth < 1 || m->max_depth > kCausalMaxDepth ||
      m->max_leaves < 2 || m->max_bins < 2 || m->max_bins > kCausalMaxBins ||
      m->min_samples_leaf < 1 || m->min_treatment_leaf < 1 ||
      m->criterion < kCausalCriterionGRF || m->criterion > kCausalCriterionChiSquared ||
      (m->default_aggregation != kCausalAggGRF && m->default_aggregation != kCausalAggTreeMean) ||
      m->ci_group_size < 1 ||
      !std::isfinite(m->honest_fraction) || m->honest_fraction <= 0.0 || m->honest_fraction >= 1.0 ||
      !std::isfinite(m->subsample_fraction) || m->subsample_fraction <= 0.0 || m->subsample_fraction > 1.0 ||
      !std::isfinite(m->colsample_fraction) || m->colsample_fraction <= 0.0 || m->colsample_fraction > 1.0 ||
      !std::isfinite(m->alpha_imbalance) || m->alpha_imbalance < 0.0 || m->alpha_imbalance >= 0.5 ||
      !std::isfinite(m->y_offset) || !std::isfinite(m->w_offset) ||
      !std::isfinite(m->var_w_tol) || m->var_w_tol < 0.0 ||
      total_nodes_i64 < static_cast<int64_t>(m->num_trees) ||
      total_nodes_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("CausalForest deserialize: corrupt header fields.");
  }

  const size_t total_nodes = static_cast<size_t>(total_nodes_i64);
  ReadVec(buffer, buffer_len, &off, static_cast<size_t>(m->num_trees) + 1u, &m->tree_node_offsets);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_feature);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_left);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_right);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_threshold);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_default_left);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_tau);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_mean_w);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_mean_y);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_mean_ww);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_mean_wy);
  ReadVec(buffer, buffer_len, &off, total_nodes, &m->node_leaf_weight);
  ReadVec(buffer, buffer_len, &off, static_cast<size_t>(m->num_features), &m->feature_importances);

  if (off != buffer_len) {
    Log::Fatal("CausalForest deserialize: trailing bytes (%zu != %zu).", off, buffer_len);
  }

  // First validate the ENTIRE tree_node_offsets array in checked 64-bit arithmetic before
  // accessing any node array (prevents OOB on non-monotonic or negative intermediate offsets).
  if (m->tree_node_offsets.size() != static_cast<size_t>(m->num_trees) + 1u ||
      m->tree_node_offsets.front() != 0 ||
      static_cast<int64_t>(m->tree_node_offsets.back()) != total_nodes_i64) {
    Log::Fatal("CausalForest deserialize: invalid tree_node_offsets endpoints.");
  }
  for (int32_t t = 0; t < m->num_trees; ++t) {
    const int64_t beg = static_cast<int64_t>(m->tree_node_offsets[static_cast<size_t>(t)]);
    const int64_t end = static_cast<int64_t>(m->tree_node_offsets[static_cast<size_t>(t) + 1u]);
    if (beg < 0 || end <= beg || end > total_nodes_i64) {
      Log::Fatal("CausalForest deserialize: non-monotonic or out-of-range tree_node_offsets at tree %d "
                 "(beg=%" PRId64 ", end=%" PRId64 ", total_nodes=%" PRId64 ").",
                 t, beg, end, total_nodes_i64);
    }
  }

  // Now validate every tree's DAG structure and node contents.
  for (int32_t t = 0; t < m->num_trees; ++t) {
    const int64_t beg = static_cast<int64_t>(m->tree_node_offsets[static_cast<size_t>(t)]);
    const int64_t end = static_cast<int64_t>(m->tree_node_offsets[static_cast<size_t>(t) + 1u]);
    const int64_t n_local = end - beg;
    for (int64_t u = 0; u < n_local; ++u) {
      const size_t idx = static_cast<size_t>(beg + u);
      const int32_t f = m->node_feature[idx];
      const int32_t lc = m->node_left[idx];
      const int32_t rc = m->node_right[idx];
      if (f < -1 || f >= m->num_features) {
        Log::Fatal("CausalForest deserialize: invalid feature index %d at tree %d node %" PRId64 ".", f, t, u);
      }
      if (f >= 0) {
        if (static_cast<int64_t>(lc) <= u || static_cast<int64_t>(lc) >= n_local ||
            static_cast<int64_t>(rc) <= u || static_cast<int64_t>(rc) >= n_local ||
            lc == rc) {
          Log::Fatal("CausalForest deserialize: invalid child indices (%d, %d) at tree %d node %" PRId64 ".",
                     lc, rc, t, u);
        }
        if (!std::isfinite(m->node_threshold[idx]) || m->node_default_left[idx] > 1u) {
          Log::Fatal("CausalForest deserialize: invalid threshold or default_left at tree %d node %" PRId64 ".",
                     t, u);
        }
      } else {
        if (lc != -1 || rc != -1) {
          Log::Fatal("CausalForest deserialize: leaf node %" PRId64 " in tree %d has non-negative children.", u, t);
        }
        if (!std::isfinite(m->node_leaf_tau[idx]) || !std::isfinite(m->node_leaf_mean_w[idx]) ||
            !std::isfinite(m->node_leaf_mean_y[idx]) || !std::isfinite(m->node_leaf_mean_ww[idx]) ||
            !std::isfinite(m->node_leaf_mean_wy[idx]) || !std::isfinite(m->node_leaf_weight[idx]) ||
            m->node_leaf_weight[idx] < 0.0) {
          Log::Fatal("CausalForest deserialize: invalid leaf statistics at tree %d node %" PRId64 ".", t, u);
        }
      }
    }
  }
  for (int32_t f = 0; f < m->num_features; ++f) {
    if (!std::isfinite(m->feature_importances[static_cast<size_t>(f)]) ||
        m->feature_importances[static_cast<size_t>(f)] < 0.0) {
      Log::Fatal("CausalForest deserialize: invalid feature_importances[%d].", f);
    }
  }

  *out_model = std::move(m);
}

void SaveCausalForestToFile(const CausalForestModel& model, const char* filename) {
  CHECK_NOTNULL(filename);
  std::string bytes;
  SerializeCausalForest(model, &bytes);
  std::ofstream ofs(filename, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    Log::Fatal("CausalForest: failed to open '%s' for writing.", filename);
  }
  if (!bytes.empty()) {
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  ofs.flush();
  ofs.close();
  if (ofs.fail()) {
    Log::Fatal("CausalForest: failed writing serialized model to '%s'.", filename);
  }
}

void LoadCausalForestFromFile(const char* filename,
                              int32_t gpu_device_id,
                              std::unique_ptr<CausalForestModel>* out_model) {
  CHECK_NOTNULL(filename);
  std::ifstream ifs(filename, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    Log::Fatal("CausalForest: failed to open '%s' for reading.", filename);
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) {
    Log::Fatal("CausalForest: failed to determine file size of '%s'.", filename);
  }
  ifs.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (sz > 0 && !ifs.read(&buf[0], sz)) {
    Log::Fatal("CausalForest: failed reading '%s'.", filename);
  }
  DeserializeCausalForest(buf.data(), buf.size(), gpu_device_id, out_model);
}

}  // namespace Falcata
