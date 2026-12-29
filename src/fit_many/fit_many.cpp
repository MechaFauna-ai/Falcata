/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/fit_many.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fit_many_math.hpp"

namespace Falcata {

namespace {

inline uint8_t LookupBin(double val, const double* bounds, int32_t n_bounds) {
  if (!std::isfinite(val)) {
    return kFitManyMissingBin;
  }
  if (n_bounds <= 0) {
    return 0u;
  }
  // Binary search: smallest b in [0, n_bounds] such that val <= bounds[b] (or n_bounds if > all).
  int32_t lo = 0;
  int32_t hi = n_bounds;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (val <= bounds[mid]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return static_cast<uint8_t>(lo);
}

inline int32_t ResolveNumThreads(int32_t requested) {
  if (requested > 0) {
    return requested;
  }
  return OMP_NUM_THREADS();
}

}  // namespace

void BinMatrixFitMany(const float* x_row_major,
                      int32_t n_rows,
                      int32_t n_features,
                      int32_t max_bin,
                      int32_t num_threads,
                      FitManyBinnedMatrix* out) {
  if (out == nullptr) {
    Log::Fatal("BinMatrixFitMany: output pointer cannot be null.");
  }
  if (n_rows <= 0 || n_features <= 0) {
    Log::Fatal("BinMatrixFitMany: n_rows (%d) and n_features (%d) must be positive.", n_rows, n_features);
  }
  if (x_row_major == nullptr) {
    Log::Fatal("BinMatrixFitMany: x_row_major cannot be null.");
  }
  if (max_bin < 2 || max_bin > 254) {
    Log::Fatal("BinMatrixFitMany: max_bin must be in [2, 254], got %d.", max_bin);
  }

  out->n_rows = n_rows;
  out->n_features = n_features;
  out->max_bin = max_bin;
  out->bins.assign(static_cast<size_t>(n_features) * static_cast<size_t>(n_rows), 0u);
  out->num_bins.assign(static_cast<size_t>(n_features), 1);
  out->has_missing.assign(static_cast<size_t>(n_features), 0u);

  std::vector<std::vector<double>> per_feat_bounds(static_cast<size_t>(n_features));
  const int32_t n_thr = ResolveNumThreads(num_threads);

  #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 4)
  for (int32_t f = 0; f < n_features; ++f) {
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(n_rows));
    uint8_t any_missing = 0u;
    for (int32_t r = 0; r < n_rows; ++r) {
      const float v = x_row_major[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
      if (std::isfinite(v)) {
        vals.push_back(static_cast<double>(v));
      } else {
        any_missing = 1u;
      }
    }
    out->has_missing[static_cast<size_t>(f)] = any_missing;
    std::vector<double> bounds;
    if (vals.size() >= 2) {
      std::sort(vals.begin(), vals.end());
      // Extract unique values first if <= max_bin (exact binning for binary/genotype/discrete features).
      std::vector<double> uniq;
      uniq.reserve(std::min<size_t>(vals.size(), static_cast<size_t>(max_bin) + 1));
      uniq.push_back(vals[0]);
      bool too_many_unique = false;
      for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] != uniq.back()) {
          if (static_cast<int32_t>(uniq.size()) >= max_bin) {
            too_many_unique = true;
            break;
          }
          uniq.push_back(vals[i]);
        }
      }
      if (!too_many_unique) {
        if (uniq.size() >= 2) {
          bounds.reserve(uniq.size() - 1);
          for (size_t i = 0; i + 1 < uniq.size(); ++i) {
            bounds.push_back(0.5 * (uniq[i] + uniq[i + 1]));
          }
        }
      } else {
        // Equal-frequency quantile bin upper bounds.
        bounds.reserve(static_cast<size_t>(max_bin - 1));
        const size_t nv = vals.size();
        for (int32_t b = 1; b < max_bin; ++b) {
          const size_t idx = (static_cast<size_t>(b) * nv) / static_cast<size_t>(max_bin);
          const double cand = vals[idx > 0 ? idx - 1 : 0];
          if (bounds.empty() || cand > bounds.back()) {
            if (cand < vals.back()) {
              bounds.push_back(cand);
            }
          }
        }
      }
    }
    const int32_t n_bounds = static_cast<int32_t>(bounds.size());
    out->num_bins[static_cast<size_t>(f)] = n_bounds + 1;
    uint8_t* dst = out->bins.data() + static_cast<size_t>(f) * static_cast<size_t>(n_rows);
    for (int32_t r = 0; r < n_rows; ++r) {
      const float v = x_row_major[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
      dst[static_cast<size_t>(r)] = LookupBin(static_cast<double>(v), bounds.data(), n_bounds);
    }
    per_feat_bounds[static_cast<size_t>(f)] = std::move(bounds);
  }

  out->bin_offsets.assign(static_cast<size_t>(n_features) + 1, 0);
  int32_t total_bounds = 0;
  for (int32_t f = 0; f < n_features; ++f) {
    out->bin_offsets[static_cast<size_t>(f)] = total_bounds;
    total_bounds += static_cast<int32_t>(per_feat_bounds[static_cast<size_t>(f)].size());
  }
  out->bin_offsets[static_cast<size_t>(n_features)] = total_bounds;
  out->bin_bounds.resize(static_cast<size_t>(total_bounds));
  for (int32_t f = 0; f < n_features; ++f) {
    const auto& bv = per_feat_bounds[static_cast<size_t>(f)];
    if (!bv.empty()) {
      std::memcpy(out->bin_bounds.data() + out->bin_offsets[static_cast<size_t>(f)],
                  bv.data(), bv.size() * sizeof(double));
    }
  }
}

void RunFitManyCPU(const FitManyBinnedMatrix& binned,
                   const FitManyBatchInput& input,
                   const FitManyParams& params,
                   FitManyOutput* output) {
  if (output == nullptr) {
    Log::Fatal("RunFitManyCPU: output cannot be null.");
  }
  const int32_t n_rows = binned.n_rows;
  const int32_t n_features = binned.n_features;
  const int32_t n_models = input.n_models;
  const int32_t n_feat_out = (input.n_features_out > 0) ? input.n_features_out : n_features;
  if (n_models <= 0) {
    return;
  }
  if (input.y == nullptr) {
    Log::Fatal("RunFitManyCPU: y cannot be null.");
  }
  const int32_t max_depth = std::max(1, std::min(params.max_depth, 10));
  const int32_t heap_size = (1 << (max_depth + 1)) - 1;
  const int32_t feistel_bits = FMComputeFeistelBits(n_rows);
  const bool is_gbdt = (params.learner_type == kFitManyLearnerGBDT);
  const int32_t n_thr = ResolveNumThreads(params.num_threads);

  // Pre-bin x_test once if streaming test predictions are requested.
  std::vector<uint8_t> x_test_bins;
  const int32_t n_test = (input.x_test != nullptr && input.n_test > 0 && output->out_test_preds != nullptr)
                             ? input.n_test
                             : 0;
  if (n_test > 0) {
    x_test_bins.resize(static_cast<size_t>(n_features) * static_cast<size_t>(n_test));
    #pragma omp parallel for num_threads(n_thr) schedule(static)
    for (int32_t f = 0; f < n_features; ++f) {
      const double* bounds = binned.bin_bounds.data() + binned.bin_offsets[static_cast<size_t>(f)];
      const int32_t n_bounds = binned.bin_offsets[static_cast<size_t>(f) + 1] - binned.bin_offsets[static_cast<size_t>(f)];
      uint8_t* dst = x_test_bins.data() + static_cast<size_t>(f) * static_cast<size_t>(n_test);
      for (int32_t r = 0; r < n_test; ++r) {
        const float v = input.x_test[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
        dst[static_cast<size_t>(r)] = LookupBin(static_cast<double>(v), bounds, n_bounds);
      }
    }
  }

  std::vector<std::vector<FitManyTree>> kept_per_model;
  std::vector<double> kept_base_scores;
  std::vector<int32_t> kept_task_types;
  if (params.keep_models != 0) {
    kept_per_model.resize(static_cast<size_t>(n_models));
    kept_base_scores.assign(static_cast<size_t>(n_models), 0.0);
    kept_task_types.assign(static_cast<size_t>(n_models), kFitManyTaskRegression);
  }

  #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
  for (int32_t t = 0; t < n_models; ++t) {
    const float* y_t = input.y + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
    const int32_t task = (input.task_types != nullptr) ? input.task_types[t] : kFitManyTaskRegression;
    const uint32_t seed = (input.seeds != nullptr) ? input.seeds[t] : static_cast<uint32_t>(42 + t);
    const uint32_t perm_seed = (input.perm_seeds != nullptr) ? input.perm_seeds[t] : (seed ^ 0x9E3779B9u);

    const float* w_t = nullptr;
    if (input.row_weights_mode == 1 && input.row_weights != nullptr) {
      w_t = input.row_weights;
    } else if (input.row_weights_mode == 2 && input.row_weights != nullptr) {
      w_t = input.row_weights + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
    }

    // Build model's available feature list.
    std::vector<int32_t> avail_feats;
    if (input.feature_mask_indptr != nullptr && input.feature_mask_indices != nullptr) {
      const int32_t s_idx = input.feature_mask_indptr[t];
      const int32_t e_idx = input.feature_mask_indptr[t + 1];
      avail_feats.assign(input.feature_mask_indices + s_idx, input.feature_mask_indices + e_idx);
    } else {
      const int32_t excl = (input.exclude_feature != nullptr) ? input.exclude_feature[t] : -1;
      avail_feats.reserve(static_cast<size_t>(n_features));
      for (int32_t f = 0; f < n_features; ++f) {
        if (f != excl) {
          avail_feats.push_back(f);
        }
      }
    }
    const int32_t n_avail = static_cast<int32_t>(avail_feats.size());
    const int32_t mtry = FMResolveMtry(params.max_features, n_avail);

    // Compute initial base_score over weighted active rows.
    double sum_w = 0.0;
    double sum_wy = 0.0;
    for (int32_t r = 0; r < n_rows; ++r) {
      const double w = (w_t != nullptr) ? static_cast<double>(w_t[r]) : 1.0;
      if (w > 0.0 && std::isfinite(y_t[r])) {
        sum_w += w;
        sum_wy += w * static_cast<double>(y_t[r]);
      }
    }
    double base_score = 0.0;
    if (is_gbdt && sum_w > 0.0) {
      const double mean_y = sum_wy / sum_w;
      if (task == kFitManyTaskBinary) {
        const double p = std::max(1e-7, std::min(1.0 - 1e-7, mean_y));
        base_score = std::log(p / (1.0 - p));
      } else {
        base_score = mean_y;
      }
    }
    if (params.keep_models != 0) {
      kept_base_scores[static_cast<size_t>(t)] = base_score;
      kept_task_types[static_cast<size_t>(t)] = task;
      kept_per_model[static_cast<size_t>(t)].reserve(static_cast<size_t>(params.n_estimators));
    }

    // Per-model working buffers.
    std::vector<double> pred(static_cast<size_t>(n_rows), base_score);
    std::vector<double> grad(static_cast<size_t>(n_rows), 0.0);
    std::vector<double> hess(static_cast<size_t>(n_rows), 0.0);
    std::vector<uint8_t> inbag(static_cast<size_t>(n_rows), 1u);
    std::vector<int32_t> node_id(static_cast<size_t>(n_rows), 0);

    std::vector<double> oob_sum;
    std::vector<int32_t> oob_cnt;
    if (output->out_oob_preds != nullptr) {
      oob_sum.assign(static_cast<size_t>(n_rows), 0.0);
      oob_cnt.assign(static_cast<size_t>(n_rows), 0);
    }
    std::vector<double> rf_train_sum;
    if (!is_gbdt && output->out_train_preds != nullptr) {
      rf_train_sum.assign(static_cast<size_t>(n_rows), 0.0);
    }
    std::vector<double> test_pred;
    if (n_test > 0) {
      test_pred.assign(static_cast<size_t>(n_test), is_gbdt ? base_score : 0.0);
    }

    std::vector<double> imp_gain_raw(static_cast<size_t>(n_feat_out), 0.0);
    std::vector<double> imp_split(static_cast<size_t>(n_feat_out), 0.0);

    // Node heap stats per tree.
    std::vector<double> node_g(static_cast<size_t>(heap_size), 0.0);
    std::vector<double> node_h(static_cast<size_t>(heap_size), 0.0);
    std::vector<int32_t> node_cnt(static_cast<size_t>(heap_size), 0);
    std::vector<int32_t> node_feat(static_cast<size_t>(heap_size), -1);
    std::vector<uint8_t> node_thr(static_cast<size_t>(heap_size), 0u);
    std::vector<uint8_t> node_def_left(static_cast<size_t>(heap_size), 1u);
    std::vector<double> node_val(static_cast<size_t>(heap_size), 0.0);

    // Histogram scratch (256 bins).
    double hist_g[256];
    double hist_h[256];
    uint32_t hist_cnt[256];

    // Rolling OOB early-stopping window for GBDT.
    const int32_t es_win = (is_gbdt && params.early_stopping_window > 0 &&
                            (params.subsample < 1.0 || params.bootstrap != 0))
                               ? params.early_stopping_window
                               : 0;
    std::vector<double> oob_imp_ring(static_cast<size_t>(std::max(1, es_win)), 0.0);
    double oob_imp_sum = 0.0;

    int32_t iters_fitted = 0;
    for (int32_t tree_id = 0; tree_id < params.n_estimators; ++tree_id) {
      std::fill(node_g.begin(), node_g.end(), 0.0);
      std::fill(node_h.begin(), node_h.end(), 0.0);
      std::fill(node_cnt.begin(), node_cnt.end(), 0);
      std::fill(node_feat.begin(), node_feat.end(), -1);
      std::fill(node_val.begin(), node_val.end(), 0.0);

      double root_g = 0.0;
      double root_h = 0.0;
      int32_t root_cnt = 0;

      const bool subsample_wo_replace = (params.bootstrap == 0 && params.subsample < 1.0);
      const FMRowSubsamplePlan row_sub_plan =
          subsample_wo_replace ? FMPrepareRowSubsample(n_rows, params.subsample, seed, tree_id)
                               : FMRowSubsamplePlan{n_rows, 0ull, 0};

      for (int32_t r = 0; r < n_rows; ++r) {
        const double bw = (w_t != nullptr) ? static_cast<double>(w_t[r]) : 1.0;
        const bool valid_row = (bw > 0.0) && std::isfinite(y_t[r]);
        uint8_t mult = 0u;
        if (valid_row) {
          if (subsample_wo_replace) {
            mult = FMSampleRowMultWithPlan(r, n_rows, feistel_bits, row_sub_plan);
          } else {
            mult = FMSampleRowMult(r, n_rows, feistel_bits, params.subsample,
                                   params.bootstrap, seed, tree_id);
          }
        }
        inbag[static_cast<size_t>(r)] = mult;
        node_id[static_cast<size_t>(r)] = 0;
        if (mult > 0u) {
          const double w_eff = bw * static_cast<double>(mult);
          const double yv = static_cast<double>(y_t[r]);
          double g = 0.0;
          double h = 0.0;
          if (is_gbdt) {
            if (task == kFitManyTaskBinary) {
              const double p = FMSigmoid(pred[static_cast<size_t>(r)]);
              g = (p - yv) * w_eff;
              h = std::max(p * (1.0 - p), 1e-12) * w_eff;
            } else {
              g = (pred[static_cast<size_t>(r)] - yv) * w_eff;
              h = w_eff;
            }
          } else {
            // RF / Extra-Trees: fit target directly (g = -y * w, h = w -> leaf = -sum_g / sum_h = weighted mean of y).
            g = -yv * w_eff;
            h = w_eff;
          }
          grad[static_cast<size_t>(r)] = g;
          hess[static_cast<size_t>(r)] = h;
          root_g += g;
          root_h += h;
          root_cnt += static_cast<int32_t>(mult);
        } else {
          grad[static_cast<size_t>(r)] = 0.0;
          hess[static_cast<size_t>(r)] = 0.0;
        }
      }

      node_g[0] = root_g;
      node_h[0] = root_h;
      node_cnt[0] = root_cnt;

      // Grow tree level-by-level.
      for (int32_t d = 0; d < max_depth; ++d) {
        const int32_t lvl_start = (1 << d) - 1;
        const int32_t lvl_end = (1 << (d + 1)) - 1;
        bool any_split = false;

        for (int32_t nid = lvl_start; nid < lvl_end; ++nid) {
          if (node_cnt[static_cast<size_t>(nid)] < 2 * params.min_child_samples ||
              !(node_h[static_cast<size_t>(nid)] > 1e-12) || n_avail <= 0) {
            continue;
          }
          FMCandSplit best;
          best.gain = -1.0;
          best.feat_out = -1;
          best.bin_thr = 0u;
          best.default_left = 1u;
          best.left_g = 0.0;
          best.left_h = 0.0;
          best.left_cnt = 0;

          // Optional Efraimidis-Spirakis weighted without-replacement feature sampling for iRF.
          std::vector<int32_t> weighted_cands;
          int32_t n_cands_eff = mtry;
          if (input.feature_weights != nullptr) {
            std::vector<std::pair<double, int32_t>> keys;
            keys.reserve(static_cast<size_t>(n_avail));
            for (int32_t ai = 0; ai < n_avail; ++ai) {
              const int32_t feat_idx = avail_feats[static_cast<size_t>(ai)];
              const double w = (feat_idx >= 0 && feat_idx < n_feat_out) ? input.feature_weights[feat_idx] : 0.0;
              if (w > 0.0) {
                keys.emplace_back(FMWeightedFeatKey(feat_idx, w, seed, tree_id, nid), feat_idx);
              }
            }
            const int32_t k_take = std::min<int32_t>(mtry, static_cast<int32_t>(keys.size()));
            if (k_take > 0) {
              std::partial_sort(keys.begin(), keys.begin() + k_take, keys.end());
              weighted_cands.resize(static_cast<size_t>(k_take));
              for (int32_t k = 0; k < k_take; ++k) {
                weighted_cands[static_cast<size_t>(k)] = keys[static_cast<size_t>(k)].second;
              }
            }
            n_cands_eff = k_take;
          }

          for (int32_t ck = 0; ck < n_cands_eff; ++ck) {
            const int32_t feat_out =
                (input.feature_weights != nullptr)
                    ? weighted_cands[static_cast<size_t>(ck)]
                    : avail_feats[static_cast<size_t>(FMSampleNodeFeatureSlot(ck, n_avail, mtry, seed, tree_id, nid))];
            const bool is_perm = (feat_out >= n_features);
            const int32_t real_f = is_perm ? (feat_out - n_features) : feat_out;
            const int32_t nbins = binned.num_bins[static_cast<size_t>(real_f)];
            if (nbins <= 1) {
              continue;
            }
            std::memset(hist_g, 0, static_cast<size_t>(nbins) * sizeof(double));
            std::memset(hist_h, 0, static_cast<size_t>(nbins) * sizeof(double));
            std::memset(hist_cnt, 0, static_cast<size_t>(nbins) * sizeof(uint32_t));
            double miss_g = 0.0;
            double miss_h = 0.0;
            uint32_t miss_cnt = 0u;

            const uint8_t* col_bins = binned.bins.data() + static_cast<size_t>(real_f) * static_cast<size_t>(n_rows);
            for (int32_t r = 0; r < n_rows; ++r) {
              const uint8_t m = inbag[static_cast<size_t>(r)];
              if (m == 0u || node_id[static_cast<size_t>(r)] != nid) {
                continue;
              }
              const int32_t src_r = is_perm ? FMFeistelPermute(r, n_rows, feistel_bits, perm_seed,
                                                               static_cast<uint32_t>(real_f))
                                            : r;
              const uint8_t b = col_bins[static_cast<size_t>(src_r)];
              if (b == kFitManyMissingBin) {
                miss_g += grad[static_cast<size_t>(r)];
                miss_h += hess[static_cast<size_t>(r)];
                miss_cnt += static_cast<uint32_t>(m);
              } else {
                hist_g[b] += grad[static_cast<size_t>(r)];
                hist_h[b] += hess[static_cast<size_t>(r)];
                hist_cnt[b] += static_cast<uint32_t>(m);
              }
            }

            const FMCandSplit cand = FMEvalHistBestSplit(
                hist_g, hist_h, hist_cnt, nbins, miss_g, miss_h, miss_cnt,
                node_g[static_cast<size_t>(nid)], node_h[static_cast<size_t>(nid)],
                node_cnt[static_cast<size_t>(nid)],
                params.min_child_samples, params.reg_lambda, params.min_split_gain,
                feat_out, params.learner_type, seed, tree_id, nid);
            if (cand.gain > best.gain ||
                (cand.gain == best.gain && cand.gain > params.min_split_gain &&
                 (best.feat_out < 0 || cand.feat_out < best.feat_out))) {
              best = cand;
            }
          }

          if (best.feat_out >= 0 && best.gain > params.min_split_gain) {
            any_split = true;
            node_feat[static_cast<size_t>(nid)] = best.feat_out;
            node_thr[static_cast<size_t>(nid)] = best.bin_thr;
            node_def_left[static_cast<size_t>(nid)] = best.default_left;
            const int32_t left_id = 2 * nid + 1;
            const int32_t right_id = 2 * nid + 2;
            node_g[static_cast<size_t>(left_id)] = best.left_g;
            node_h[static_cast<size_t>(left_id)] = best.left_h;
            node_cnt[static_cast<size_t>(left_id)] = best.left_cnt;
            node_g[static_cast<size_t>(right_id)] = node_g[static_cast<size_t>(nid)] - best.left_g;
            node_h[static_cast<size_t>(right_id)] = node_h[static_cast<size_t>(nid)] - best.left_h;
            node_cnt[static_cast<size_t>(right_id)] = node_cnt[static_cast<size_t>(nid)] - best.left_cnt;
            imp_gain_raw[static_cast<size_t>(best.feat_out)] += best.gain;
            imp_split[static_cast<size_t>(best.feat_out)] += 1.0;
          }
        }

        if (!any_split) {
          break;
        }
        // Partition ALL rows (both in-bag and OOB) down one level so OOB predictions & early stopping work seamlessly!
        for (int32_t r = 0; r < n_rows; ++r) {
          const int32_t nid = node_id[static_cast<size_t>(r)];
          const int32_t f_out = node_feat[static_cast<size_t>(nid)];
          if (f_out < 0) {
            continue;
          }
          const bool is_perm = (f_out >= n_features);
          const int32_t real_f = is_perm ? (f_out - n_features) : f_out;
          const int32_t src_r = is_perm ? FMFeistelPermute(r, n_rows, feistel_bits, perm_seed,
                                                           static_cast<uint32_t>(real_f))
                                        : r;
          const uint8_t b = binned.bins[static_cast<size_t>(real_f) * static_cast<size_t>(n_rows) +
                                        static_cast<size_t>(src_r)];
          const bool go_left = (b == kFitManyMissingBin) ? (node_def_left[static_cast<size_t>(nid)] != 0u)
                                                         : (b <= node_thr[static_cast<size_t>(nid)]);
          node_id[static_cast<size_t>(r)] = go_left ? (2 * nid + 1) : (2 * nid + 2);
        }
      }

      // Compute leaf values.
      const double step_scale = is_gbdt ? params.learning_rate : 1.0;
      const double leaf_lambda = is_gbdt ? params.reg_lambda : 0.0;
      for (int32_t nid = 0; nid < heap_size; ++nid) {
        if (node_feat[static_cast<size_t>(nid)] < 0 && node_cnt[static_cast<size_t>(nid)] > 0) {
          const double denom = node_h[static_cast<size_t>(nid)] + leaf_lambda;
          node_val[static_cast<size_t>(nid)] = (denom > 1e-12) ? (-step_scale * node_g[static_cast<size_t>(nid)] / denom)
                                                               : 0.0;
        }
      }

      // Save tree if keep_models == 1.
      if (params.keep_models != 0) {
        FitManyTree tree;
        tree.max_depth = max_depth;
        tree.feature = node_feat;
        tree.bin_thr = node_thr;
        tree.default_left = node_def_left;
        tree.value = node_val;
        tree.leaf_count = node_cnt;
        tree.split_threshold.assign(static_cast<size_t>(heap_size), 0.0);
        for (int32_t nid = 0; nid < heap_size; ++nid) {
          const int32_t f_out = node_feat[static_cast<size_t>(nid)];
          if (f_out >= 0) {
            const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
            const int32_t off = binned.bin_offsets[static_cast<size_t>(real_f)];
            const int32_t n_b = binned.bin_offsets[static_cast<size_t>(real_f) + 1] - off;
            const int32_t b = static_cast<int32_t>(node_thr[static_cast<size_t>(nid)]);
            tree.split_threshold[static_cast<size_t>(nid)] =
                (b < n_b) ? binned.bin_bounds[static_cast<size_t>(off + b)] : 0.0;
          }
        }
        kept_per_model[static_cast<size_t>(t)].push_back(std::move(tree));
      }

      // Update predictions, OOB predictions, and compute GBDT OOB improvement.
      double oob_imp_num = 0.0;
      double oob_imp_w = 0.0;
      for (int32_t r = 0; r < n_rows; ++r) {
        const double lv = node_val[static_cast<size_t>(node_id[static_cast<size_t>(r)])];
        const double bw = (w_t != nullptr) ? static_cast<double>(w_t[r]) : 1.0;
        const bool is_oob = (inbag[static_cast<size_t>(r)] == 0u) && (bw > 0.0) && std::isfinite(y_t[r]);
        if (is_gbdt) {
          const double prev = pred[static_cast<size_t>(r)];
          const double next = prev + lv;
          pred[static_cast<size_t>(r)] = next;
          if (es_win > 0 && is_oob) {
            const double yv = static_cast<double>(y_t[r]);
            double l_prev, l_next;
            if (task == kFitManyTaskBinary) {
              l_prev = FMBinaryLoglossPoint(prev, yv);
              l_next = FMBinaryLoglossPoint(next, yv);
            } else {
              const double d0 = yv - prev;
              const double d1 = yv - next;
              l_prev = d0 * d0;
              l_next = d1 * d1;
            }
            oob_imp_num += bw * (l_prev - l_next);
            oob_imp_w += bw;
          }
        } else {
          if (output->out_train_preds != nullptr) {
            rf_train_sum[static_cast<size_t>(r)] += lv;
          }
          if (output->out_oob_preds != nullptr && is_oob) {
            oob_sum[static_cast<size_t>(r)] += lv;
            oob_cnt[static_cast<size_t>(r)] += 1;
          }
        }
      }

      // Streaming test predictions on this tree.
      if (n_test > 0) {
        for (int32_t r = 0; r < n_test; ++r) {
          int32_t nid = 0;
          while (nid < heap_size) {
            const int32_t f_out = node_feat[static_cast<size_t>(nid)];
            if (f_out < 0) break;
            const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
            const uint8_t b = x_test_bins[static_cast<size_t>(real_f) * static_cast<size_t>(n_test) +
                                          static_cast<size_t>(r)];
            const bool go_left = (b == kFitManyMissingBin) ? (node_def_left[static_cast<size_t>(nid)] != 0u)
                                                           : (b <= node_thr[static_cast<size_t>(nid)]);
            nid = go_left ? (2 * nid + 1) : (2 * nid + 2);
          }
          test_pred[static_cast<size_t>(r)] += node_val[static_cast<size_t>(nid)];
        }
      }

      ++iters_fitted;

      if (es_win > 0) {
        // a tree that left no row out has no improvement to measure: it still takes its place in the window
        const double imp = oob_imp_w > 0.0 ? oob_imp_num / oob_imp_w : 0.0;
        const int32_t ring_idx = tree_id % es_win;
        if (tree_id >= es_win) {
          oob_imp_sum -= oob_imp_ring[static_cast<size_t>(ring_idx)];
        }
        oob_imp_ring[static_cast<size_t>(ring_idx)] = imp;
        oob_imp_sum += imp;
        if (oob_imp_w > 0.0 && tree_id + 1 >= es_win && (oob_imp_sum / static_cast<double>(es_win)) <= 0.0) {
          break;
        }
      }
    }

    // Write streaming outputs for model t.
    if (output->n_iters != nullptr) {
      output->n_iters[t] = iters_fitted;
    }
    double total_gain = 0.0;
    for (int32_t f = 0; f < n_feat_out; ++f) {
      total_gain += imp_gain_raw[static_cast<size_t>(f)];
    }
    const size_t imp_off = static_cast<size_t>(t) * static_cast<size_t>(n_feat_out);
    for (int32_t f = 0; f < n_feat_out; ++f) {
      if (output->importances_gain_raw != nullptr) {
        output->importances_gain_raw[imp_off + static_cast<size_t>(f)] = imp_gain_raw[static_cast<size_t>(f)];
      }
      if (output->importances_gain != nullptr) {
        output->importances_gain[imp_off + static_cast<size_t>(f)] =
            (total_gain > 0.0) ? (imp_gain_raw[static_cast<size_t>(f)] / total_gain) : 0.0;
      }
      if (output->importances_split != nullptr) {
        output->importances_split[imp_off + static_cast<size_t>(f)] = imp_split[static_cast<size_t>(f)];
      }
    }
    if (output->out_train_preds != nullptr) {
      double* dst = output->out_train_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      const double inv_t = (iters_fitted > 0) ? (1.0 / static_cast<double>(iters_fitted)) : 1.0;
      for (int32_t r = 0; r < n_rows; ++r) {
        if (is_gbdt) {
          dst[static_cast<size_t>(r)] =
              (task == kFitManyTaskBinary) ? FMSigmoid(pred[static_cast<size_t>(r)]) : pred[static_cast<size_t>(r)];
        } else {
          dst[static_cast<size_t>(r)] = rf_train_sum[static_cast<size_t>(r)] * inv_t;
        }
      }
    }
    if (output->out_oob_preds != nullptr) {
      double* dst = output->out_oob_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      for (int32_t r = 0; r < n_rows; ++r) {
        if (is_gbdt) {
          dst[static_cast<size_t>(r)] =
              (task == kFitManyTaskBinary) ? FMSigmoid(pred[static_cast<size_t>(r)]) : pred[static_cast<size_t>(r)];
        } else if (oob_cnt[static_cast<size_t>(r)] > 0) {
          dst[static_cast<size_t>(r)] =
              oob_sum[static_cast<size_t>(r)] / static_cast<double>(oob_cnt[static_cast<size_t>(r)]);
        } else {
          dst[static_cast<size_t>(r)] = std::numeric_limits<double>::quiet_NaN();
        }
      }
    }
    if (n_test > 0) {
      double* dst = output->out_test_preds + static_cast<size_t>(t) * static_cast<size_t>(n_test);
      const double inv_t = (iters_fitted > 0) ? (1.0 / static_cast<double>(iters_fitted)) : 1.0;
      for (int32_t r = 0; r < n_test; ++r) {
        if (is_gbdt) {
          dst[static_cast<size_t>(r)] =
              (task == kFitManyTaskBinary) ? FMSigmoid(test_pred[static_cast<size_t>(r)])
                                           : test_pred[static_cast<size_t>(r)];
        } else {
          dst[static_cast<size_t>(r)] = test_pred[static_cast<size_t>(r)] * inv_t;
        }
      }
    }
  }

  if (params.keep_models != 0) {
    auto mset = std::make_unique<FitManyModelSet>();
    mset->n_models = n_models;
    mset->n_features = n_features;
    mset->learner_type = params.learner_type;
    mset->task_types = std::move(kept_task_types);
    mset->base_scores = std::move(kept_base_scores);
    mset->tree_offsets.assign(static_cast<size_t>(n_models) + 1, 0);
    int32_t total_trees = 0;
    for (int32_t t = 0; t < n_models; ++t) {
      mset->tree_offsets[static_cast<size_t>(t)] = total_trees;
      total_trees += static_cast<int32_t>(kept_per_model[static_cast<size_t>(t)].size());
    }
    mset->tree_offsets[static_cast<size_t>(n_models)] = total_trees;
    mset->trees.reserve(static_cast<size_t>(total_trees));
    for (int32_t t = 0; t < n_models; ++t) {
      for (auto& tr : kept_per_model[static_cast<size_t>(t)]) {
        mset->trees.push_back(std::move(tr));
      }
    }
    output->kept_models = std::move(mset);
  }
  if (output->out_peak_gpu_mb != nullptr) {
    *output->out_peak_gpu_mb = 0.0;
  }
}

void PredictFitManyModelSet(const FitManyModelSet& model_set,
                            const float* x_row_major,
                            int32_t n_rows,
                            int32_t raw_score,
                            int32_t num_threads,
                            double* out_preds) {
  if (n_rows <= 0 || model_set.n_models <= 0) {
    return;
  }
  const int32_t n_features = model_set.n_features;
  const bool is_gbdt = (model_set.learner_type == kFitManyLearnerGBDT);
  const int32_t n_thr = ResolveNumThreads(num_threads);

  #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
  for (int32_t t = 0; t < model_set.n_models; ++t) {
    const int32_t t_start = model_set.tree_offsets[static_cast<size_t>(t)];
    const int32_t t_end = model_set.tree_offsets[static_cast<size_t>(t) + 1];
    const int32_t n_trees = t_end - t_start;
    const double base = is_gbdt ? model_set.base_scores[static_cast<size_t>(t)] : 0.0;
    const int32_t task = model_set.task_types[static_cast<size_t>(t)];
    const double inv_t = (n_trees > 0) ? (1.0 / static_cast<double>(n_trees)) : 1.0;
    double* dst = out_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);

    for (int32_t r = 0; r < n_rows; ++r) {
      const float* row = x_row_major + static_cast<size_t>(r) * static_cast<size_t>(n_features);
      double acc = base;
      for (int32_t ti = t_start; ti < t_end; ++ti) {
        const FitManyTree& tree = model_set.trees[static_cast<size_t>(ti)];
        int32_t nid = 0;
        const int32_t hsz = static_cast<int32_t>(tree.feature.size());
        if (hsz <= 0) continue;
        while (nid < hsz) {
          const int32_t f_out = tree.feature[static_cast<size_t>(nid)];
          if (f_out < 0) break;
          const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
          const float v = row[static_cast<size_t>(real_f)];
          const bool go_left = !std::isfinite(v)
                                   ? (tree.default_left[static_cast<size_t>(nid)] != 0u)
                                   : (static_cast<double>(v) <= tree.split_threshold[static_cast<size_t>(nid)]);
          nid = go_left ? (2 * nid + 1) : (2 * nid + 2);
        }
        acc += tree.value[static_cast<size_t>(nid)];
      }
      if (!is_gbdt) {
        acc *= inv_t;
      } else if (raw_score == 0 && task == kFitManyTaskBinary) {
        acc = FMSigmoid(acc);
      }
      dst[static_cast<size_t>(r)] = acc;
    }
  }
}

namespace {

constexpr char kFitManyMagic[4] = {'F', 'L', 'F', 'M'};
constexpr uint32_t kFitManyFormatVersion = 1u;
constexpr uint8_t kFitManyTreeFlagHasLeafCount = 0x01u;
constexpr int32_t kFitManyMaxSerializedDepth = 29;
constexpr size_t kFitManyHeaderBytes = 24u;
constexpr size_t kFitManyChecksumBytes = sizeof(uint64_t);

uint64_t ComputeFnv1a64(const char* data, size_t len) {
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint8_t>(data[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

uint64_t ExpectedHeapSizeForDepth(int32_t max_depth) {
  return (uint64_t{1} << (static_cast<uint32_t>(max_depth) + 1u)) - 1u;
}

template <typename T>
void AppendPod(std::string* out, const T& val) {
  out->append(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
void AppendVector(std::string* out, const std::vector<T>& vec) {
  if (!vec.empty()) {
    out->append(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(T));
  }
}

template <typename T>
void ReadPod(const char* buf, size_t len, size_t* cursor, T* out) {
  if (len - *cursor < sizeof(T)) {
    Log::Fatal("DeserializeFitManyModelSet: truncated binary buffer.");
  }
  std::memcpy(out, buf + *cursor, sizeof(T));
  *cursor += sizeof(T);
}

template <typename T>
void ReadVector(const char* buf, size_t len, size_t* cursor, size_t count, std::vector<T>* out) {
  if (count > (len - *cursor) / sizeof(T)) {
    Log::Fatal("DeserializeFitManyModelSet: truncated binary buffer.");
  }
  out->resize(count);
  if (count > 0) {
    const size_t bytes = count * sizeof(T);
    std::memcpy(out->data(), buf + *cursor, bytes);
    *cursor += bytes;
  }
}

void ValidateFitManyModelSetForSerialize(const FitManyModelSet& model_set) {
  if (model_set.n_models < 0 || model_set.n_features < 0) {
    Log::Fatal("SerializeFitManyModelSet: invalid negative dimensions.");
  }
  if (model_set.learner_type != kFitManyLearnerGBDT &&
      model_set.learner_type != kFitManyLearnerRF &&
      model_set.learner_type != kFitManyLearnerExtraTrees) {
    Log::Fatal("SerializeFitManyModelSet: invalid learner_type %d.", model_set.learner_type);
  }
  const size_t nm = static_cast<size_t>(model_set.n_models);
  if (model_set.task_types.size() != nm || model_set.base_scores.size() != nm ||
      model_set.tree_offsets.size() != nm + 1) {
    Log::Fatal("SerializeFitManyModelSet: inconsistent model metadata array lengths.");
  }
  if (model_set.trees.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("SerializeFitManyModelSet: tree count exceeds int32 limit.");
  }
  const int32_t total_trees = static_cast<int32_t>(model_set.trees.size());
  if (model_set.tree_offsets[0] != 0 || model_set.tree_offsets[nm] != total_trees) {
    Log::Fatal("SerializeFitManyModelSet: invalid tree_offsets bounds.");
  }
  for (size_t t = 0; t < nm; ++t) {
    const int32_t task = model_set.task_types[t];
    if (task != kFitManyTaskRegression && task != kFitManyTaskBinary) {
      Log::Fatal("SerializeFitManyModelSet: invalid task_type %d.", task);
    }
    if (model_set.tree_offsets[t] > model_set.tree_offsets[t + 1]) {
      Log::Fatal("SerializeFitManyModelSet: non-monotonic tree_offsets.");
    }
  }
  const int64_t max_feat_out = 2LL * static_cast<int64_t>(model_set.n_features);
  for (const auto& tree : model_set.trees) {
    if (tree.max_depth < 0 || tree.max_depth > kFitManyMaxSerializedDepth) {
      Log::Fatal("SerializeFitManyModelSet: invalid tree max_depth %d.", tree.max_depth);
    }
    const uint64_t expected_hsz = ExpectedHeapSizeForDepth(tree.max_depth);
    if (static_cast<uint64_t>(tree.feature.size()) != expected_hsz) {
      Log::Fatal("SerializeFitManyModelSet: tree heap size %zu does not match max_depth %d (expected %" PRIu64 ").",
                 tree.feature.size(), tree.max_depth, expected_hsz);
    }
    const size_t hsz = tree.feature.size();
    if (tree.bin_thr.size() != hsz || tree.default_left.size() != hsz ||
        tree.value.size() != hsz || tree.split_threshold.size() != hsz ||
        (!tree.leaf_count.empty() && tree.leaf_count.size() != hsz)) {
      Log::Fatal("SerializeFitManyModelSet: inconsistent tree node array lengths.");
    }
    for (size_t nid = 0; nid < hsz; ++nid) {
      const int32_t f_out = tree.feature[nid];
      if (f_out < -1) {
        Log::Fatal("SerializeFitManyModelSet: invalid negative split feature index %d.", f_out);
      }
      if (f_out >= 0) {
        if (model_set.n_features <= 0 || static_cast<int64_t>(f_out) >= max_feat_out) {
          Log::Fatal("SerializeFitManyModelSet: split feature index %d out of range [0, %" PRId64 ").",
                     f_out, max_feat_out);
        }
        if (2u * nid + 2u >= hsz) {
          Log::Fatal("SerializeFitManyModelSet: internal node %zu exceeds heap bounds %zu.", nid, hsz);
        }
      }
    }
  }
}

}  // namespace

size_t ComputeFitManyModelSetSerializedBytes(const FitManyModelSet& model_set) {
  ValidateFitManyModelSetForSerialize(model_set);
  const size_t nm = static_cast<size_t>(model_set.n_models);
  // Header (24 bytes) + per-model arrays + per-tree payloads + 8-byte FNV-1a checksum trailer.
  size_t total = kFitManyHeaderBytes;
  total += nm * sizeof(int32_t);         // task_types
  total += nm * sizeof(double);          // base_scores
  total += (nm + 1u) * sizeof(int32_t);  // tree_offsets
  for (const auto& tree : model_set.trees) {
    const size_t hsz = tree.feature.size();
    const bool has_leaf_count = !tree.leaf_count.empty();
    // Per-tree header: max_depth (4) + heap_size (4) + flags (1) = 9 bytes
    total += 9u;
    const size_t per_node = sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint8_t) +
                            sizeof(double) + sizeof(double) +
                            (has_leaf_count ? sizeof(int32_t) : 0u);
    total += hsz * per_node;
  }
  total += kFitManyChecksumBytes;
  return total;
}

void SerializeFitManyModelSet(const FitManyModelSet& model_set, std::string* out_bytes) {
  if (out_bytes == nullptr) {
    Log::Fatal("SerializeFitManyModelSet: out_bytes cannot be null.");
  }
  const size_t expected_bytes = ComputeFitManyModelSetSerializedBytes(model_set);
  out_bytes->clear();
  out_bytes->reserve(expected_bytes);

  out_bytes->append(kFitManyMagic, sizeof(kFitManyMagic));
  AppendPod(out_bytes, kFitManyFormatVersion);
  AppendPod(out_bytes, model_set.n_models);
  AppendPod(out_bytes, model_set.n_features);
  AppendPod(out_bytes, model_set.learner_type);
  const int32_t total_trees = static_cast<int32_t>(model_set.trees.size());
  AppendPod(out_bytes, total_trees);

  AppendVector(out_bytes, model_set.task_types);
  AppendVector(out_bytes, model_set.base_scores);
  AppendVector(out_bytes, model_set.tree_offsets);

  for (const auto& tree : model_set.trees) {
    const int32_t hsz = static_cast<int32_t>(tree.feature.size());
    const uint8_t flags = tree.leaf_count.empty() ? 0u : kFitManyTreeFlagHasLeafCount;
    AppendPod(out_bytes, tree.max_depth);
    AppendPod(out_bytes, hsz);
    AppendPod(out_bytes, flags);
    AppendVector(out_bytes, tree.feature);
    AppendVector(out_bytes, tree.bin_thr);
    AppendVector(out_bytes, tree.default_left);
    AppendVector(out_bytes, tree.value);
    AppendVector(out_bytes, tree.split_threshold);
    if (!tree.leaf_count.empty()) {
      AppendVector(out_bytes, tree.leaf_count);
    }
  }
  const uint64_t checksum = ComputeFnv1a64(out_bytes->data(), out_bytes->size());
  AppendPod(out_bytes, checksum);
  if (out_bytes->size() != expected_bytes) {
    Log::Fatal("SerializeFitManyModelSet: internal serialized size mismatch.");
  }
}

void DeserializeFitManyModelSet(const char* buffer,
                                size_t buffer_len,
                                std::unique_ptr<FitManyModelSet>* out_model_set) {
  if (out_model_set == nullptr) {
    Log::Fatal("DeserializeFitManyModelSet: out_model_set cannot be null.");
  }
  if (buffer == nullptr || buffer_len < kFitManyHeaderBytes + kFitManyChecksumBytes) {
    Log::Fatal("DeserializeFitManyModelSet: buffer is null or shorter than FLFM header.");
  }
  if (std::memcmp(buffer, kFitManyMagic, sizeof(kFitManyMagic)) != 0) {
    Log::Fatal("DeserializeFitManyModelSet: invalid FLFM magic header.");
  }
  const size_t payload_len = buffer_len - kFitManyChecksumBytes;
  uint64_t stored_checksum = 0;
  std::memcpy(&stored_checksum, buffer + payload_len, kFitManyChecksumBytes);
  const uint64_t computed_checksum = ComputeFnv1a64(buffer, payload_len);
  if (stored_checksum != computed_checksum) {
    Log::Fatal("DeserializeFitManyModelSet: FLFM checksum mismatch (corrupted buffer).");
  }

  size_t cursor = sizeof(kFitManyMagic);
  uint32_t version = 0;
  ReadPod(buffer, payload_len, &cursor, &version);
  if (version != kFitManyFormatVersion) {
    Log::Fatal("DeserializeFitManyModelSet: unsupported FLFM version %u.", version);
  }

  auto mset = std::make_unique<FitManyModelSet>();
  int32_t total_trees = 0;
  ReadPod(buffer, payload_len, &cursor, &mset->n_models);
  ReadPod(buffer, payload_len, &cursor, &mset->n_features);
  ReadPod(buffer, payload_len, &cursor, &mset->learner_type);
  ReadPod(buffer, payload_len, &cursor, &total_trees);

  if (mset->n_models < 0 || mset->n_features < 0 || total_trees < 0) {
    Log::Fatal("DeserializeFitManyModelSet: negative header dimensions.");
  }
  if (mset->learner_type != kFitManyLearnerGBDT &&
      mset->learner_type != kFitManyLearnerRF &&
      mset->learner_type != kFitManyLearnerExtraTrees) {
    Log::Fatal("DeserializeFitManyModelSet: invalid learner_type %d.", mset->learner_type);
  }

  const size_t nm = static_cast<size_t>(mset->n_models);
  ReadVector(buffer, payload_len, &cursor, nm, &mset->task_types);
  ReadVector(buffer, payload_len, &cursor, nm, &mset->base_scores);
  ReadVector(buffer, payload_len, &cursor, nm + 1u, &mset->tree_offsets);

  if (mset->tree_offsets[0] != 0 || mset->tree_offsets[nm] != total_trees) {
    Log::Fatal("DeserializeFitManyModelSet: invalid tree_offsets bounds.");
  }
  for (size_t t = 0; t < nm; ++t) {
    const int32_t task = mset->task_types[t];
    if (task != kFitManyTaskRegression && task != kFitManyTaskBinary) {
      Log::Fatal("DeserializeFitManyModelSet: invalid task_type %d.", task);
    }
    if (mset->tree_offsets[t] > mset->tree_offsets[t + 1]) {
      Log::Fatal("DeserializeFitManyModelSet: non-monotonic tree_offsets.");
    }
  }

  // Bounds-check remaining payload before reserving trees vector to prevent OOM on forged headers.
  const size_t min_tree_header_bytes = 9u;
  if (static_cast<size_t>(total_trees) > (payload_len - cursor) / min_tree_header_bytes) {
    Log::Fatal("DeserializeFitManyModelSet: truncated tree section.");
  }
  mset->trees.reserve(static_cast<size_t>(total_trees));

  const int64_t max_feat_out = 2LL * static_cast<int64_t>(mset->n_features);
  for (int32_t ti = 0; ti < total_trees; ++ti) {
    FitManyTree tree;
    int32_t hsz_i32 = 0;
    uint8_t flags = 0;
    ReadPod(buffer, payload_len, &cursor, &tree.max_depth);
    ReadPod(buffer, payload_len, &cursor, &hsz_i32);
    ReadPod(buffer, payload_len, &cursor, &flags);

    if (tree.max_depth < 0 || tree.max_depth > kFitManyMaxSerializedDepth) {
      Log::Fatal("DeserializeFitManyModelSet: invalid tree max_depth %d.", tree.max_depth);
    }
    const uint64_t expected_hsz = ExpectedHeapSizeForDepth(tree.max_depth);
    if (hsz_i32 <= 0 || static_cast<uint64_t>(hsz_i32) != expected_hsz) {
      Log::Fatal("DeserializeFitManyModelSet: tree heap size %d does not match max_depth %d (expected %" PRIu64 ").",
                 hsz_i32, tree.max_depth, expected_hsz);
    }
    if ((flags & ~kFitManyTreeFlagHasLeafCount) != 0u) {
      Log::Fatal("DeserializeFitManyModelSet: unsupported tree flags 0x%02x.", static_cast<unsigned>(flags));
    }
    const size_t hsz = static_cast<size_t>(hsz_i32);
    const bool has_leaf_count = (flags & kFitManyTreeFlagHasLeafCount) != 0u;
    const size_t per_node = sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint8_t) +
                            sizeof(double) + sizeof(double) +
                            (has_leaf_count ? sizeof(int32_t) : 0u);
    if (hsz > (payload_len - cursor) / per_node) {
      Log::Fatal("DeserializeFitManyModelSet: truncated tree node payload.");
    }

    ReadVector(buffer, payload_len, &cursor, hsz, &tree.feature);
    ReadVector(buffer, payload_len, &cursor, hsz, &tree.bin_thr);
    ReadVector(buffer, payload_len, &cursor, hsz, &tree.default_left);
    ReadVector(buffer, payload_len, &cursor, hsz, &tree.value);
    ReadVector(buffer, payload_len, &cursor, hsz, &tree.split_threshold);
    if (has_leaf_count) {
      ReadVector(buffer, payload_len, &cursor, hsz, &tree.leaf_count);
    }

    for (size_t nid = 0; nid < hsz; ++nid) {
      const int32_t f_out = tree.feature[nid];
      if (f_out < -1) {
        Log::Fatal("DeserializeFitManyModelSet: invalid negative split feature index %d.", f_out);
      }
      if (f_out >= 0) {
        if (mset->n_features <= 0 || static_cast<int64_t>(f_out) >= max_feat_out) {
          Log::Fatal("DeserializeFitManyModelSet: split feature index %d out of range [0, %" PRId64 ").",
                     f_out, max_feat_out);
        }
        if (2u * nid + 2u >= hsz) {
          Log::Fatal("DeserializeFitManyModelSet: internal node %zu exceeds heap bounds %zu.", nid, hsz);
        }
      }
    }
    mset->trees.push_back(std::move(tree));
  }

  if (cursor != payload_len) {
    Log::Fatal("DeserializeFitManyModelSet: unexpected trailing bytes (%zu unread).", payload_len - cursor);
  }
  *out_model_set = std::move(mset);
}

}  // namespace Falcata
