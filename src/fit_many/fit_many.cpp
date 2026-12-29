/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/fit_many.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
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
constexpr int32_t kFitManyMaxSerializedDepth = 24;

uint32_t ComputeCRC32(const char* data, size_t len) {
  static const uint32_t* kTable = []() {
    static uint32_t table[256];
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
      }
      table[i] = c;
    }
    return table;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  const auto* bytes = reinterpret_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
  }
  return ~crc;
}

size_t CheckedAdd(size_t a, size_t b, const char* context) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    Log::Fatal("%s: serialized size overflow.", context);
  }
  return a + b;
}

size_t CheckedMul(size_t a, size_t b, const char* context) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    Log::Fatal("%s: serialized size overflow.", context);
  }
  return a * b;
}

size_t FitManyTreePayloadBytes(size_t heap_size, const char* context) {
  // feature (4) + bin_thr (1) + default_left (1) + value (8) + split_threshold (8) + leaf_count (4) = 26 bytes/node
  constexpr size_t kBytesPerNode =
      sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint8_t) + sizeof(double) + sizeof(double) + sizeof(int32_t);
  return CheckedMul(heap_size, kBytesPerNode, context);
}

void ValidateFitManyModelSetStructure(const FitManyModelSet& m, const char* context) {
  if (m.n_models < 0 || m.n_features < 0) {
    Log::Fatal("%s: negative model or feature count.", context);
  }
  if (m.learner_type < kFitManyLearnerGBDT || m.learner_type > kFitManyLearnerExtraTrees) {
    Log::Fatal("%s: invalid learner_type %d.", context, m.learner_type);
  }
  const size_t n_models = static_cast<size_t>(m.n_models);
  if (m.task_types.size() != n_models || m.base_scores.size() != n_models ||
      m.tree_offsets.size() != n_models + 1) {
    Log::Fatal("%s: inconsistent model metadata vector sizes.", context);
  }
  if (m.trees.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("%s: too many trees (%zu).", context, m.trees.size());
  }
  const int32_t n_trees = static_cast<int32_t>(m.trees.size());
  if (m.tree_offsets[0] != 0 || m.tree_offsets[n_models] != n_trees) {
    Log::Fatal("%s: invalid tree_offsets endpoints.", context);
  }
  for (size_t i = 0; i < n_models; ++i) {
    if (m.task_types[i] != kFitManyTaskRegression && m.task_types[i] != kFitManyTaskBinary) {
      Log::Fatal("%s: invalid task_type %d at model %zu.", context, m.task_types[i], i);
    }
    if (!std::isfinite(m.base_scores[i])) {
      Log::Fatal("%s: non-finite base_score at model %zu.", context, i);
    }
    if (m.tree_offsets[i] > m.tree_offsets[i + 1]) {
      Log::Fatal("%s: non-monotonic tree_offsets at model %zu.", context, i);
    }
  }
  for (size_t ti = 0; ti < m.trees.size(); ++ti) {
    const FitManyTree& t = m.trees[ti];
    if (t.max_depth < 0 || t.max_depth > kFitManyMaxSerializedDepth) {
      Log::Fatal("%s: invalid tree max_depth %d at tree %zu.", context, t.max_depth, ti);
    }
    const size_t expected_hsz = static_cast<size_t>((1 << (t.max_depth + 1)) - 1);
    const size_t hsz = t.feature.size();
    if (hsz != expected_hsz ||
        t.bin_thr.size() != hsz || t.default_left.size() != hsz ||
        t.value.size() != hsz || t.split_threshold.size() != hsz || t.leaf_count.size() != hsz) {
      Log::Fatal("%s: inconsistent node array sizes at tree %zu.", context, ti);
    }
  }
}

template <typename T>
void WritePod(char* dst, size_t* pos, size_t cap, const T& val) {
  if (*pos + sizeof(T) > cap) {
    Log::Fatal("SerializeFitManyModelSet: destination buffer too small.");
  }
  std::memcpy(dst + *pos, &val, sizeof(T));
  *pos += sizeof(T);
}

template <typename T>
void WriteVec(char* dst, size_t* pos, size_t cap, const std::vector<T>& vec) {
  const size_t nbytes = CheckedMul(vec.size(), sizeof(T), "SerializeFitManyModelSet");
  if (nbytes == 0) return;
  if (*pos > cap || nbytes > cap - *pos) {
    Log::Fatal("SerializeFitManyModelSet: destination buffer too small.");
  }
  std::memcpy(dst + *pos, vec.data(), nbytes);
  *pos += nbytes;
}

template <typename T>
void ReadPod(const char* src, size_t* pos, size_t len, T* out) {
  if (*pos > len || sizeof(T) > len - *pos) {
    Log::Fatal("DeserializeFitManyModelSet: truncated buffer.");
  }
  std::memcpy(out, src + *pos, sizeof(T));
  *pos += sizeof(T);
}

template <typename T>
void ReadVec(const char* src, size_t* pos, size_t len, size_t count, std::vector<T>* out) {
  const size_t nbytes = CheckedMul(count, sizeof(T), "DeserializeFitManyModelSet");
  if (*pos > len || nbytes > len - *pos) {
    Log::Fatal("DeserializeFitManyModelSet: truncated buffer.");
  }
  out->resize(count);
  if (nbytes > 0) {
    std::memcpy(out->data(), src + *pos, nbytes);
    *pos += nbytes;
  }
}

}  // namespace

size_t ComputeFitManyModelSetSerializedBytes(const FitManyModelSet& model_set) {
  ValidateFitManyModelSetStructure(model_set, "ComputeFitManyModelSetSerializedBytes");
  // Header: magic(4) + version(4) + n_models(4) + n_features(4) + learner_type(4) + n_trees(4)
  size_t total = 4 + sizeof(uint32_t) + 4 * sizeof(int32_t);
  const size_t n_models = static_cast<size_t>(model_set.n_models);
  total = CheckedAdd(total, CheckedMul(n_models, sizeof(int32_t), "ComputeFitManyModelSetSerializedBytes"),
                     "ComputeFitManyModelSetSerializedBytes");
  total = CheckedAdd(total, CheckedMul(n_models, sizeof(double), "ComputeFitManyModelSetSerializedBytes"),
                     "ComputeFitManyModelSetSerializedBytes");
  total = CheckedAdd(total, CheckedMul(n_models + 1, sizeof(int32_t), "ComputeFitManyModelSetSerializedBytes"),
                     "ComputeFitManyModelSetSerializedBytes");
  for (const FitManyTree& t : model_set.trees) {
    total = CheckedAdd(total, 2 * sizeof(int32_t), "ComputeFitManyModelSetSerializedBytes");
    total = CheckedAdd(total, FitManyTreePayloadBytes(t.feature.size(), "ComputeFitManyModelSetSerializedBytes"),
                       "ComputeFitManyModelSetSerializedBytes");
  }
  // Trailing IEEE CRC-32 checksum over all preceding header and payload bytes.
  total = CheckedAdd(total, sizeof(uint32_t), "ComputeFitManyModelSetSerializedBytes");
  return total;
}

void SerializeFitManyModelSet(const FitManyModelSet& model_set, char* out_buffer, size_t buffer_len) {
  const size_t needed = ComputeFitManyModelSetSerializedBytes(model_set);
  if (out_buffer == nullptr || buffer_len < needed) {
    Log::Fatal("SerializeFitManyModelSet: destination buffer is null or smaller than required (%zu < %zu).",
               buffer_len, needed);
  }
  size_t pos = 0;
  std::memcpy(out_buffer + pos, kFitManyMagic, 4);
  pos += 4;
  WritePod(out_buffer, &pos, buffer_len, kFitManyFormatVersion);
  WritePod(out_buffer, &pos, buffer_len, model_set.n_models);
  WritePod(out_buffer, &pos, buffer_len, model_set.n_features);
  WritePod(out_buffer, &pos, buffer_len, model_set.learner_type);
  const int32_t n_trees = static_cast<int32_t>(model_set.trees.size());
  WritePod(out_buffer, &pos, buffer_len, n_trees);
  WriteVec(out_buffer, &pos, buffer_len, model_set.task_types);
  WriteVec(out_buffer, &pos, buffer_len, model_set.base_scores);
  WriteVec(out_buffer, &pos, buffer_len, model_set.tree_offsets);
  const int64_t max_feat_out = static_cast<int64_t>(model_set.n_features) * 2;
  for (size_t ti = 0; ti < model_set.trees.size(); ++ti) {
    const FitManyTree& t = model_set.trees[ti];
    WritePod(out_buffer, &pos, buffer_len, t.max_depth);
    const size_t hsz_u = t.feature.size();
    const int32_t hsz = static_cast<int32_t>(hsz_u);
    WritePod(out_buffer, &pos, buffer_len, hsz);
    WriteVec(out_buffer, &pos, buffer_len, t.feature);
    // Validate per-node fields in a single write-time pass and canonicalize split-only fields
    // on leaf/unused nodes (feature < 0) so GPU and CPU models serialize deterministically.
    std::vector<uint8_t> canon_bin_thr(t.bin_thr);
    std::vector<uint8_t> canon_default_left(t.default_left);
    std::vector<double> canon_split_thr(t.split_threshold);
    for (size_t nid = 0; nid < hsz_u; ++nid) {
      const int32_t f_out = t.feature[nid];
      if (f_out < -1) {
        Log::Fatal("SerializeFitManyModelSet: invalid feature index %d at tree %zu node %zu.", f_out, ti, nid);
      }
      if (!std::isfinite(t.value[nid])) {
        Log::Fatal("SerializeFitManyModelSet: non-finite node value at tree %zu node %zu.", ti, nid);
      }
      if (t.leaf_count[nid] < 0) {
        Log::Fatal("SerializeFitManyModelSet: negative leaf_count %d at tree %zu node %zu.",
                   t.leaf_count[nid], ti, nid);
      }
      if (f_out < 0) {
        canon_bin_thr[nid] = 0u;
        canon_default_left[nid] = 0u;
        canon_split_thr[nid] = 0.0;
      } else {
        if (model_set.n_features <= 0 || static_cast<int64_t>(f_out) >= max_feat_out) {
          Log::Fatal("SerializeFitManyModelSet: feature index %d out of range [0, %lld) at tree %zu node %zu.",
                     f_out, static_cast<long long>(max_feat_out), ti, nid);  // NOLINT(runtime/int)
        }
        if (static_cast<int64_t>(nid) * 2 + 2 >= static_cast<int64_t>(hsz_u)) {
          Log::Fatal("SerializeFitManyModelSet: internal node %zu lacks children in heap_size %zu at tree %zu.",
                     nid, hsz_u, ti);
        }
        if (t.default_left[nid] > 1u) {
          Log::Fatal("SerializeFitManyModelSet: invalid default_left flag %u at tree %zu node %zu.",
                     static_cast<unsigned int>(t.default_left[nid]), ti, nid);
        }
        if (!std::isfinite(t.split_threshold[nid])) {
          Log::Fatal("SerializeFitManyModelSet: non-finite split_threshold at tree %zu node %zu.", ti, nid);
        }
      }
    }
    WriteVec(out_buffer, &pos, buffer_len, canon_bin_thr);
    WriteVec(out_buffer, &pos, buffer_len, canon_default_left);
    WriteVec(out_buffer, &pos, buffer_len, t.value);
    WriteVec(out_buffer, &pos, buffer_len, canon_split_thr);
    WriteVec(out_buffer, &pos, buffer_len, t.leaf_count);
  }
  const uint32_t crc = ComputeCRC32(out_buffer, pos);
  WritePod(out_buffer, &pos, buffer_len, crc);
  if (pos != needed) {
    Log::Fatal("SerializeFitManyModelSet: internal size mismatch (%zu != %zu).", pos, needed);
  }
}

void DeserializeFitManyModelSet(const char* buffer,
                                size_t buffer_len,
                                std::unique_ptr<FitManyModelSet>* out_model) {
  if (out_model == nullptr) {
    Log::Fatal("DeserializeFitManyModelSet: out_model cannot be null.");
  }
  constexpr size_t kHeaderBytes = 4 + sizeof(uint32_t) + 4 * sizeof(int32_t);
  if (buffer == nullptr || buffer_len < kHeaderBytes + sizeof(uint32_t)) {
    Log::Fatal("DeserializeFitManyModelSet: buffer is null or truncated.");
  }
  if (std::memcmp(buffer, kFitManyMagic, 4) != 0) {
    Log::Fatal("DeserializeFitManyModelSet: invalid magic header (expected FLFM).");
  }
  const size_t payload_len = buffer_len - sizeof(uint32_t);
  size_t pos = 4;
  uint32_t version = 0;
  ReadPod(buffer, &pos, payload_len, &version);
  if (version != kFitManyFormatVersion) {
    Log::Fatal("DeserializeFitManyModelSet: unsupported format version %u.", version);
  }
  uint32_t stored_crc = 0;
  std::memcpy(&stored_crc, buffer + payload_len, sizeof(uint32_t));
  const uint32_t computed_crc = ComputeCRC32(buffer, payload_len);
  if (stored_crc != computed_crc) {
    Log::Fatal("DeserializeFitManyModelSet: checksum mismatch (corrupted buffer).");
  }

  auto m = std::make_unique<FitManyModelSet>();
  int32_t n_trees = 0;
  ReadPod(buffer, &pos, payload_len, &m->n_models);
  ReadPod(buffer, &pos, payload_len, &m->n_features);
  ReadPod(buffer, &pos, payload_len, &m->learner_type);
  ReadPod(buffer, &pos, payload_len, &n_trees);

  if (m->n_models < 0 || m->n_features < 0 || n_trees < 0) {
    Log::Fatal("DeserializeFitManyModelSet: negative header count.");
  }
  if (m->learner_type < kFitManyLearnerGBDT || m->learner_type > kFitManyLearnerExtraTrees) {
    Log::Fatal("DeserializeFitManyModelSet: invalid learner_type %d.", m->learner_type);
  }
  const size_t n_models = static_cast<size_t>(m->n_models);
  ReadVec(buffer, &pos, payload_len, n_models, &m->task_types);
  ReadVec(buffer, &pos, payload_len, n_models, &m->base_scores);
  ReadVec(buffer, &pos, payload_len, n_models + 1, &m->tree_offsets);

  if (m->tree_offsets[0] != 0 || m->tree_offsets[n_models] != n_trees) {
    Log::Fatal("DeserializeFitManyModelSet: invalid tree_offsets endpoints.");
  }
  for (size_t i = 0; i < n_models; ++i) {
    if (m->task_types[i] != kFitManyTaskRegression && m->task_types[i] != kFitManyTaskBinary) {
      Log::Fatal("DeserializeFitManyModelSet: invalid task_type %d at model %zu.", m->task_types[i], i);
    }
    if (!std::isfinite(m->base_scores[i])) {
      Log::Fatal("DeserializeFitManyModelSet: non-finite base_score at model %zu.", i);
    }
    if (m->tree_offsets[i] > m->tree_offsets[i + 1]) {
      Log::Fatal("DeserializeFitManyModelSet: non-monotonic tree_offsets at model %zu.", i);
    }
  }

  // Every tree requires at least 2*sizeof(int32_t) header + 1 node payload (26 bytes) = 34 bytes.
  const size_t min_tree_bytes = CheckedAdd(2 * sizeof(int32_t), FitManyTreePayloadBytes(1, "DeserializeFitManyModelSet"),
                                           "DeserializeFitManyModelSet");
  const size_t min_total_tree_bytes = CheckedMul(static_cast<size_t>(n_trees), min_tree_bytes,
                                                 "DeserializeFitManyModelSet");
  if (min_total_tree_bytes > payload_len - pos) {
    Log::Fatal("DeserializeFitManyModelSet: buffer too small for %d trees.", n_trees);
  }

  m->trees.resize(static_cast<size_t>(n_trees));
  const int64_t max_feat_out = static_cast<int64_t>(m->n_features) * 2;
  for (int32_t ti = 0; ti < n_trees; ++ti) {
    FitManyTree& t = m->trees[static_cast<size_t>(ti)];
    int32_t hsz = 0;
    ReadPod(buffer, &pos, payload_len, &t.max_depth);
    ReadPod(buffer, &pos, payload_len, &hsz);
    if (t.max_depth < 0 || t.max_depth > kFitManyMaxSerializedDepth) {
      Log::Fatal("DeserializeFitManyModelSet: invalid max_depth %d at tree %d.", t.max_depth, ti);
    }
    const int32_t expected_hsz = (1 << (t.max_depth + 1)) - 1;
    if (hsz <= 0 || hsz != expected_hsz) {
      Log::Fatal("DeserializeFitManyModelSet: invalid heap_size %d (expected %d) at tree %d.",
                 hsz, expected_hsz, ti);
    }
    const size_t hsz_u = static_cast<size_t>(hsz);
    const size_t payload_bytes = FitManyTreePayloadBytes(hsz_u, "DeserializeFitManyModelSet");
    if (payload_bytes > payload_len - pos) {
      Log::Fatal("DeserializeFitManyModelSet: truncated tree %d.", ti);
    }
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.feature);
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.bin_thr);
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.default_left);
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.value);
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.split_threshold);
    ReadVec(buffer, &pos, payload_len, hsz_u, &t.leaf_count);

    // Validate internal node structural, feature-index, numeric, flag, and leaf-count bounds.
    for (int32_t nid = 0; nid < hsz; ++nid) {
      const size_t uid = static_cast<size_t>(nid);
      const int32_t f_out = t.feature[uid];
      if (f_out < -1) {
        Log::Fatal("DeserializeFitManyModelSet: invalid feature index %d at tree %d node %d.", f_out, ti, nid);
      }
      if (t.default_left[uid] > 1u) {
        Log::Fatal("DeserializeFitManyModelSet: invalid default_left flag %u at tree %d node %d.",
                   static_cast<unsigned int>(t.default_left[uid]), ti, nid);
      }
      if (!std::isfinite(t.value[uid])) {
        Log::Fatal("DeserializeFitManyModelSet: non-finite node value at tree %d node %d.", ti, nid);
      }
      if (!std::isfinite(t.split_threshold[uid])) {
        Log::Fatal("DeserializeFitManyModelSet: non-finite split_threshold at tree %d node %d.", ti, nid);
      }
      if (t.leaf_count[uid] < 0) {
        Log::Fatal("DeserializeFitManyModelSet: negative leaf_count %d at tree %d node %d.",
                   t.leaf_count[uid], ti, nid);
      }
      if (f_out >= 0) {
        if (m->n_features <= 0 || static_cast<int64_t>(f_out) >= max_feat_out) {
          Log::Fatal("DeserializeFitManyModelSet: feature index %d out of range [0, %lld) at tree %d node %d.",
                     f_out, static_cast<long long>(max_feat_out), ti, nid);  // NOLINT(runtime/int)
        }
        if (static_cast<int64_t>(nid) * 2 + 2 >= static_cast<int64_t>(hsz)) {
          Log::Fatal("DeserializeFitManyModelSet: internal node %d lacks children in heap_size %d at tree %d.",
                     nid, hsz, ti);
        }
      }
    }
  }

  if (pos != payload_len) {
    Log::Fatal("DeserializeFitManyModelSet: unexpected trailing bytes (%zu != %zu).", pos, payload_len);
  }
  *out_model = std::move(m);
}

}  // namespace Falcata
