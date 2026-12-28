/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/catset_forest.h>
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
#include <string>
#include <utility>
#include <vector>

#include "catset_internal.hpp"
#include "../metal/specialized_device.hpp"

namespace Falcata {

namespace {

using namespace CatSetInternal;  // NOLINT(build/namespaces)

constexpr char kCatSetMagic[4] = {'F', 'L', 'C', 'S'};
constexpr uint32_t kCatSetFormatVersion = 1;

void ValidateConfig(const CatSetConfig& cfg) {
  if (cfg.objective < 0 || cfg.objective > 2) {
    Log::Fatal("CatSetForest: objective must be 0 (regression), 1 (binary), or 2 (multiclass), got %d.",
               cfg.objective);
  }
  if (cfg.boosting_type < 0 || cfg.boosting_type > 1) {
    Log::Fatal("CatSetForest: boosting_type must be 0 (gbdt) or 1 (rf), got %d.", cfg.boosting_type);
  }
  if (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass)) {
    if (cfg.num_class < 2 || cfg.num_class > 100000) {
      Log::Fatal("CatSetForest: multiclass requires num_class in [2, 100000], got %d.", cfg.num_class);
    }
  } else if (cfg.num_class != 1) {
    Log::Fatal("CatSetForest: regression/binary requires num_class == 1, got %d.", cfg.num_class);
  }
  if (cfg.num_trees < 1) Log::Fatal("CatSetForest: num_trees must be >= 1.");
  if (cfg.max_depth < 1 || cfg.max_depth > 32) {
    Log::Fatal("CatSetForest: max_depth must be in [1, 32], got %d.", cfg.max_depth);
  }
  if (cfg.max_leaves < 2) Log::Fatal("CatSetForest: max_leaves must be >= 2.");
  if (cfg.max_bins < 2 || cfg.max_bins > 255) {
    Log::Fatal("CatSetForest: max_bins must be in [2, 255], got %d.", cfg.max_bins);
  }
  if (cfg.min_samples_leaf < 1) Log::Fatal("CatSetForest: min_samples_leaf must be >= 1.");
  if (!std::isfinite(cfg.min_sum_hessian_leaf) || cfg.min_sum_hessian_leaf < 0.0) {
    Log::Fatal("CatSetForest: min_sum_hessian_leaf must be finite and >= 0.");
  }
  if (!std::isfinite(cfg.min_gain_to_split) || cfg.min_gain_to_split < 0.0) {
    Log::Fatal("CatSetForest: min_gain_to_split must be finite and >= 0.");
  }
  if (!std::isfinite(cfg.learning_rate) || cfg.learning_rate <= 0.0) {
    Log::Fatal("CatSetForest: learning_rate must be finite and > 0.");
  }
  if (!std::isfinite(cfg.lambda_l1) || cfg.lambda_l1 < 0.0) {
    Log::Fatal("CatSetForest: lambda_l1 must be finite and >= 0.");
  }
  if (!std::isfinite(cfg.lambda_l2) || cfg.lambda_l2 < 0.0) {
    Log::Fatal("CatSetForest: lambda_l2 must be finite and >= 0.");
  }
  if (!std::isfinite(cfg.subsample_fraction) || cfg.subsample_fraction <= 0.0 ||
      cfg.subsample_fraction > 1.0) {
    Log::Fatal("CatSetForest: subsample_fraction must be in (0, 1].");
  }
  if (!std::isfinite(cfg.colsample_fraction) || cfg.colsample_fraction <= 0.0 ||
      cfg.colsample_fraction > 1.0) {
    Log::Fatal("CatSetForest: colsample_fraction must be in (0, 1].");
  }
  if (cfg.min_token_count < 1) Log::Fatal("CatSetForest: min_token_count must be >= 1.");
  if (cfg.max_selected_items < 0) Log::Fatal("CatSetForest: max_selected_items must be >= 0.");
  if (!std::isfinite(cfg.item_sampling_ratio) || cfg.item_sampling_ratio <= 0.0 ||
      cfg.item_sampling_ratio > 1.0) {
    Log::Fatal("CatSetForest: item_sampling_ratio must be in (0, 1].");
  }
  if (!std::isfinite(cfg.min_item_frequency) || cfg.min_item_frequency < 0.0 ||
      cfg.min_item_frequency >= 1.0) {
    Log::Fatal("CatSetForest: min_item_frequency must be in [0, 1).");
  }
}

void ValidateSetColumns(const CatSetColumnView* set_columns,
                        int32_t num_set,
                        int64_t nrow,
                        bool strict_vocab) {
  if (num_set < 0) Log::Fatal("CatSetForest: num_set_features must be >= 0.");
  if (num_set > 0 && set_columns == nullptr) {
    Log::Fatal("CatSetForest: set_columns is null while num_set_features=%d.", num_set);
  }
  for (int32_t c = 0; c < num_set; ++c) {
    const CatSetColumnView& col = set_columns[c];
    if (col.vocab_size < 1 || col.vocab_size > kMaxCatSetVocab) {
      Log::Fatal("CatSetForest: set column %d vocab_size=%d must be in [1, %d].",
                 c, col.vocab_size, kMaxCatSetVocab);
    }
    if (col.offsets == nullptr) {
      Log::Fatal("CatSetForest: set column %d has null offsets.", c);
    }
    if (col.offsets[0] != 0) {
      Log::Fatal("CatSetForest: set column %d offsets[0] must be 0, got %" PRId64 ".",
                 c, col.offsets[0]);
    }
    for (int64_t i = 0; i < nrow; ++i) {
      if (col.offsets[i + 1] < col.offsets[i]) {
        Log::Fatal("CatSetForest: set column %d has decreasing offsets at row %" PRId64 ".",
                   c, i);
      }
    }
    const int64_t nnz = col.offsets[nrow];
    if (nnz > 0 && col.tokens == nullptr) {
      Log::Fatal("CatSetForest: set column %d has nnz=%" PRId64 " but null tokens.",
                 c, nnz);
    }
    if (strict_vocab) {
      for (int64_t p = 0; p < nnz; ++p) {
        const int32_t t = col.tokens[p];
        if (t < 0 || t >= col.vocab_size) {
          Log::Fatal("CatSetForest: set column %d token %d out of [0, %d).",
                     c, t, col.vocab_size);
        }
      }
    }
  }
}

// Sort and deduplicate tokens within every row of every set column so duplicate tokens
// inside a single set S_i never double-count in token statistics.
void BuildDeduplicatedCSR(const CatSetColumnView* set_columns,
                          int32_t num_set,
                          int64_t nrow,
                          std::vector<std::vector<int64_t>>* dedup_offsets,
                          std::vector<std::vector<int32_t>>* dedup_tokens,
                          std::vector<int32_t>* vocab_sizes) {
  dedup_offsets->resize(static_cast<size_t>(num_set));
  dedup_tokens->resize(static_cast<size_t>(num_set));
  vocab_sizes->resize(static_cast<size_t>(num_set));
  std::vector<int32_t> row_buf;
  for (int32_t c = 0; c < num_set; ++c) {
    const CatSetColumnView& col = set_columns[c];
    (*vocab_sizes)[static_cast<size_t>(c)] = col.vocab_size;
    auto& offs = (*dedup_offsets)[static_cast<size_t>(c)];
    auto& toks = (*dedup_tokens)[static_cast<size_t>(c)];
    offs.resize(static_cast<size_t>(nrow + 1), 0);
    toks.clear();
    toks.reserve(static_cast<size_t>(col.offsets[nrow]));
    for (int64_t i = 0; i < nrow; ++i) {
      const int64_t b = col.offsets[i];
      const int64_t e = col.offsets[i + 1];
      row_buf.assign(col.tokens + b, col.tokens + e);
      std::sort(row_buf.begin(), row_buf.end());
      row_buf.erase(std::unique(row_buf.begin(), row_buf.end()), row_buf.end());
      toks.insert(toks.end(), row_buf.begin(), row_buf.end());
      offs[static_cast<size_t>(i + 1)] = static_cast<int64_t>(toks.size());
    }
  }
}

// Quantile-bin dense numerical features into [0..n_bins-1], with NaN mapped to bin n_bins.
void BuildNumericalBins(const float* num_data,
                        int64_t nrow,
                        int32_t num_num,
                        int32_t max_bins,
                        std::vector<std::vector<double>>* bin_edges,
                        std::vector<uint8_t>* binned_col_major,
                        std::vector<int32_t>* num_bins_per_col) {
  bin_edges->resize(static_cast<size_t>(num_num));
  num_bins_per_col->assign(static_cast<size_t>(num_num), 0);
  binned_col_major->assign(static_cast<size_t>(num_num) * static_cast<size_t>(nrow), 0u);
  if (num_num == 0 || nrow == 0) return;

  std::vector<double> finite_vals;
  finite_vals.reserve(static_cast<size_t>(nrow));

  for (int32_t f = 0; f < num_num; ++f) {
    finite_vals.clear();
    for (int64_t i = 0; i < nrow; ++i) {
      const float v = num_data[static_cast<size_t>(i) * static_cast<size_t>(num_num) + static_cast<size_t>(f)];
      if (std::isinf(v)) {
        Log::Fatal("CatSetForest: infinite value found in numerical feature %d.", f);
      }
      if (!std::isnan(v)) finite_vals.push_back(static_cast<double>(v));
    }
    std::sort(finite_vals.begin(), finite_vals.end());
    auto& edges = (*bin_edges)[static_cast<size_t>(f)];
    edges.clear();
    if (finite_vals.size() >= 2 && finite_vals.front() < finite_vals.back()) {
      // Extract unique sorted values if <= max_bins, else quantile boundaries.
      std::vector<double> uniq = finite_vals;
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      if (static_cast<int32_t>(uniq.size()) <= max_bins) {
        edges.reserve(uniq.size() - 1);
        for (size_t k = 0; k + 1 < uniq.size(); ++k) {
          edges.push_back(0.5 * uniq[k] + 0.5 * uniq[k + 1]);
        }
      } else {
        edges.reserve(static_cast<size_t>(max_bins - 1));
        const size_t n_fin = finite_vals.size();
        for (int32_t b = 1; b < max_bins; ++b) {
          const size_t pos = (static_cast<size_t>(b) * n_fin) / static_cast<size_t>(max_bins);
          // Pick boundary between distinct values consistent with lower_bound (x <= edge -> left).
          const double v_lo = finite_vals[pos > 0 ? (pos - 1) : 0];
          const double v_hi = finite_vals[std::min(pos, n_fin - 1)];
          double edge = 0.0;
          bool found = false;
          if (v_lo < v_hi) {
            edge = 0.5 * v_lo + 0.5 * v_hi;
            found = true;
          } else {
            // Tied quantile value: pick midpoint to next distinct value (or previous if at max).
            auto it_u = std::lower_bound(uniq.begin(), uniq.end(), v_lo);
            if (it_u != uniq.end() && (it_u + 1) != uniq.end()) {
              edge = 0.5 * (*it_u) + 0.5 * (*(it_u + 1));
              found = true;
            } else if (it_u != uniq.begin()) {
              edge = 0.5 * (*(it_u - 1)) + 0.5 * (*it_u);
              found = true;
            }
          }
          if (found && (edges.empty() || edge > edges.back())) {
            edges.push_back(edge);
          }
        }
      }
    }
    const int32_t n_bins = static_cast<int32_t>(edges.size()) + 1;
    (*num_bins_per_col)[static_cast<size_t>(f)] = n_bins;
    uint8_t* col_dst = binned_col_major->data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
    for (int64_t i = 0; i < nrow; ++i) {
      const float v = num_data[static_cast<size_t>(i) * static_cast<size_t>(num_num) + static_cast<size_t>(f)];
      if (std::isnan(v)) {
        col_dst[i] = static_cast<uint8_t>(n_bins);  // NaN sentinel bin
      } else {
        const auto it = std::lower_bound(edges.begin(), edges.end(), static_cast<double>(v));
        col_dst[i] = static_cast<uint8_t>(it - edges.begin());
      }
    }
  }
}

void FitCatSetForestCPU(const float* num_data,
                        int64_t nrow,
                        int32_t num_num,
                        const std::vector<std::vector<int64_t>>& dedup_offsets,
                        const std::vector<std::vector<int32_t>>& dedup_tokens,
                        const std::vector<int32_t>& vocab_sizes,
                        const std::vector<std::vector<double>>& num_bin_edges,
                        const std::vector<uint8_t>& num_binned_col_major,
                        const std::vector<int32_t>& num_bins_per_col,
                        const double* label,
                        const std::vector<double>& weights,
                        const CatSetConfig& cfg,
                        CatSetForestModel* model) {
  const int32_t num_set = static_cast<int32_t>(vocab_sizes.size());
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  const int32_t n_threads = (cfg.num_threads > 0) ? cfg.num_threads : OMP_NUM_THREADS();
  (void)n_threads;

  std::vector<CatSetColumnView> dedup_views(static_cast<size_t>(num_set));
  for (int32_t c = 0; c < num_set; ++c) {
    dedup_views[static_cast<size_t>(c)] = CatSetColumnView{
        dedup_offsets[static_cast<size_t>(c)].data(),
        dedup_tokens[static_cast<size_t>(c)].data(),
        vocab_sizes[static_cast<size_t>(c)]};
  }

  std::vector<double> raw_preds;
  ComputeBaseScoresAndInitPreds(label, weights, nrow, cfg, &model->base_scores, &raw_preds);

  std::vector<double> grad;
  std::vector<double> hess;
  std::vector<double> eff_grad(static_cast<size_t>(nrow));
  std::vector<double> eff_hess(static_cast<size_t>(nrow));
  GradHessQuant qgh;

  int32_t max_vocab = 1;
  for (int32_t v : vocab_sizes) {
    if (v > max_vocab) max_vocab = v;
  }

  // Reusable scratch buffers for CPU tree growth.
  std::vector<int32_t> active_rows;
  std::vector<int32_t> row_mult;
  std::vector<int32_t> active_num;
  std::vector<int32_t> active_set;
  std::vector<int32_t> row_indices;
  std::vector<int32_t> row_indices_tmp;

  std::vector<int64_t> tok_qg(static_cast<size_t>(max_vocab));
  std::vector<int64_t> tok_qh(static_cast<size_t>(max_vocab));
  std::vector<int64_t> tok_cnt(static_cast<size_t>(max_vocab));
  std::vector<int32_t> ordered_desc;
  std::vector<int32_t> rank_desc;
  std::vector<int64_t> desc_qg(static_cast<size_t>(max_vocab));
  std::vector<int64_t> desc_qh(static_cast<size_t>(max_vocab));
  std::vector<int64_t> desc_cnt(static_cast<size_t>(max_vocab));
  std::vector<int64_t> asc_qg(static_cast<size_t>(max_vocab));
  std::vector<int64_t> asc_qh(static_cast<size_t>(max_vocab));
  std::vector<int64_t> asc_cnt(static_cast<size_t>(max_vocab));

  model->trees.clear();
  model->trees.reserve(static_cast<size_t>(cfg.num_trees) * static_cast<size_t>(n_out));
  model->feature_importances.assign(static_cast<size_t>(num_num + num_set), 0.0);
  model->num_leaves_total = 0;

  const double leaf_scale =
      (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF))
          ? (1.0 / static_cast<double>(cfg.num_trees))
          : cfg.learning_rate;

  struct NodeState {
    int32_t node_id = 0;
    int32_t begin = 0;
    int32_t count = 0;      // unique row indices in row_indices[begin..begin+count)
    int64_t eff_count = 0;  // sum of row_mult (equals count for GBDT; bootstrap count for RF)
    int32_t depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double gain = 0.0;
    bool evaluated = false;
    SplitCandidate best_split;
  };

  for (int32_t round = 0; round < cfg.num_trees; ++round) {
    // Compute per-class gradients & hessians once per round in O(nrow * num_class).
    std::vector<std::vector<double>> round_grads;
    std::vector<std::vector<double>> round_hess;
    ComputeRoundGradHess(label, weights, model->base_scores, raw_preds, nrow, cfg,
                         &round_grads, &round_hess);

    for (int32_t cls = 0; cls < n_out; ++cls) {
      const uint64_t tree_seed = cfg.seed ^ (static_cast<uint64_t>(round) * 0x9e3779b97f4a7c15ULL) ^
                                 (static_cast<uint64_t>(cls) * 0xbf58476d1ce4e5b9ULL);
      SampleTreeRows(nrow, cfg.boosting_type, cfg.subsample_fraction, tree_seed ^ 11ULL,
                     &active_rows, &row_mult);
      SampleTreeFeatures(num_num, num_set, cfg.colsample_fraction, tree_seed ^ 29ULL,
                         &active_num, &active_set);

      // Fold bootstrap multiplicity into effective per-row (g, h) so every unique row appears once.
      const auto& g_src = round_grads[static_cast<size_t>(cls)];
      const auto& h_src = round_hess[static_cast<size_t>(cls)];
      for (int64_t i = 0; i < nrow; ++i) {
        const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
        eff_grad[static_cast<size_t>(i)] = g_src[static_cast<size_t>(i)] * m;
        eff_hess[static_cast<size_t>(i)] = h_src[static_cast<size_t>(i)] * m;
      }
      QuantizeGradHess(eff_grad, eff_hess, nrow, &qgh);

      row_indices = active_rows;
      row_indices_tmp.resize(row_indices.size());

      int64_t root_qg = 0, root_qh = 0, root_cnt = 0;
      for (int32_t r : row_indices) {
        root_qg += qgh.qg[static_cast<size_t>(r)];
        root_qh += qgh.qh[static_cast<size_t>(r)];
        root_cnt += row_mult[static_cast<size_t>(r)];
      }
      const double root_g = static_cast<double>(root_qg) * qgh.inv_scale_g;
      const double root_h = static_cast<double>(root_qh) * qgh.inv_scale_h;

      CatSetTree tree;
      tree.class_idx = cls;
      CatSetNode root_node;
      root_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
      root_node.value = leaf_scale * LeafOutput(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
      tree.nodes.push_back(root_node);

      std::vector<NodeState> open_leaves;
      NodeState root_st;
      root_st.node_id = 0;
      root_st.begin = 0;
      root_st.count = static_cast<int32_t>(row_indices.size());
      root_st.eff_count = root_cnt;
      root_st.depth = 0;
      root_st.sum_g = root_g;
      root_st.sum_h = root_h;
      root_st.gain = LeafGain(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
      open_leaves.push_back(std::move(root_st));

      auto eval_node = [&](NodeState* ns) {
        ns->evaluated = true;
        ns->best_split = SplitCandidate{};
        if (ns->depth >= cfg.max_depth || ns->eff_count < 2 * static_cast<int64_t>(cfg.min_samples_leaf)) {
          return;
        }
        const int32_t beg = ns->begin;
        const int32_t end = ns->begin + ns->count;

        // 1. Evaluate active dense numerical features.
        int64_t h_qg[257];
        int64_t h_qh[257];
        int64_t h_cnt[257];
        for (int32_t f : active_num) {
          const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
          if (nb < 1) continue;
          std::memset(h_qg, 0, static_cast<size_t>(nb + 1) * sizeof(int64_t));
          std::memset(h_qh, 0, static_cast<size_t>(nb + 1) * sizeof(int64_t));
          std::memset(h_cnt, 0, static_cast<size_t>(nb + 1) * sizeof(int64_t));
          const uint8_t* col_bins = num_binned_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
          for (int32_t p = beg; p < end; ++p) {
            const int32_t r = row_indices[static_cast<size_t>(p)];
            const uint8_t b = col_bins[r];
            h_qg[b] += qgh.qg[static_cast<size_t>(r)];
            h_qh[b] += qgh.qh[static_cast<size_t>(r)];
            h_cnt[b] += row_mult[static_cast<size_t>(r)];
          }
          EvaluateNumHistogramBestSplit(f, nb, num_bin_edges[static_cast<size_t>(f)],
                                        h_qg, h_qh, h_cnt, qgh.inv_scale_g, qgh.inv_scale_h,
                                        ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                        cfg, &ns->best_split);
        }

        // 2. Evaluate active categorical-set features (arXiv:2009.09991 two-way min-rank reduction).
        for (int32_t sf : active_set) {
          const int32_t V = vocab_sizes[static_cast<size_t>(sf)];
          const int64_t* offs = dedup_offsets[static_cast<size_t>(sf)].data();
          const int32_t* toks = dedup_tokens[static_cast<size_t>(sf)].data();

          std::fill(tok_qg.begin(), tok_qg.begin() + V, 0);
          std::fill(tok_qh.begin(), tok_qh.begin() + V, 0);
          std::fill(tok_cnt.begin(), tok_cnt.begin() + V, 0);

          for (int32_t p = beg; p < end; ++p) {
            const int32_t r = row_indices[static_cast<size_t>(p)];
            const int64_t g_r = qgh.qg[static_cast<size_t>(r)];
            const int64_t h_r = qgh.qh[static_cast<size_t>(r)];
            const int64_t c_r = row_mult[static_cast<size_t>(r)];
            for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
              const int32_t v = toks[t];
              tok_qg[static_cast<size_t>(v)] += g_r;
              tok_qh[static_cast<size_t>(v)] += h_r;
              tok_cnt[static_cast<size_t>(v)] += c_r;
            }
          }

          const uint64_t tok_seed = tree_seed ^ (static_cast<uint64_t>(ns->node_id) << 20) ^
                                    static_cast<uint64_t>(sf * 1315423911U);
          const int32_t K = RankCandidateTokens(V, tok_qg.data(), tok_qh.data(), tok_cnt.data(),
                                                qgh.inv_scale_g, qgh.inv_scale_h, ns->eff_count,
                                                cfg, tok_seed, &ordered_desc, &rank_desc);
          if (K <= 0) continue;

          std::fill(desc_qg.begin(), desc_qg.begin() + K, 0);
          std::fill(desc_qh.begin(), desc_qh.begin() + K, 0);
          std::fill(desc_cnt.begin(), desc_cnt.begin() + K, 0);
          std::fill(asc_qg.begin(), asc_qg.begin() + K, 0);
          std::fill(asc_qh.begin(), asc_qh.begin() + K, 0);
          std::fill(asc_cnt.begin(), asc_cnt.begin() + K, 0);

          // Single CSR scan computes both min(rank_desc) and max(rank_desc) per row.
          for (int32_t p = beg; p < end; ++p) {
            const int32_t r = row_indices[static_cast<size_t>(p)];
            int32_t r_min = K;
            int32_t r_max = -1;
            for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
              const int32_t rk = rank_desc[static_cast<size_t>(toks[t])];
              if (rk < K) {
                if (rk < r_min) r_min = rk;
                if (rk > r_max) r_max = rk;
              }
            }
            if (r_min < K) {
              const int64_t g_r = qgh.qg[static_cast<size_t>(r)];
              const int64_t h_r = qgh.qh[static_cast<size_t>(r)];
              const int64_t c_r = row_mult[static_cast<size_t>(r)];
              desc_qg[static_cast<size_t>(r_min)] += g_r;
              desc_qh[static_cast<size_t>(r_min)] += h_r;
              desc_cnt[static_cast<size_t>(r_min)] += c_r;
              const int32_t r_asc = (K - 1) - r_max;
              asc_qg[static_cast<size_t>(r_asc)] += g_r;
              asc_qh[static_cast<size_t>(r_asc)] += h_r;
              asc_cnt[static_cast<size_t>(r_asc)] += c_r;
            }
          }

          EvaluateCatSetRankHistograms(sf, K, ordered_desc,
                                       desc_qg.data(), desc_qh.data(), desc_cnt.data(),
                                       asc_qg.data(), asc_qh.data(), asc_cnt.data(),
                                       qgh.inv_scale_g, qgh.inv_scale_h,
                                       ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                       cfg, &ns->best_split);
        }
      };

      eval_node(&open_leaves[0]);
      int32_t num_leaves = 1;

      while (num_leaves < cfg.max_leaves) {
        int best_idx = -1;
        SplitCandidate global_best;
        for (size_t i = 0; i < open_leaves.size(); ++i) {
          if (open_leaves[i].best_split.valid) {
            if (best_idx < 0 || IsBetterSplit(open_leaves[i].best_split, global_best)) {
              best_idx = static_cast<int>(i);
              global_best = open_leaves[i].best_split;
            }
          }
        }
        if (best_idx < 0) break;

        NodeState cur = std::move(open_leaves[static_cast<size_t>(best_idx)]);
        open_leaves.erase(open_leaves.begin() + best_idx);

        // Partition rows into left and right contiguous slices.
        const int32_t beg = cur.begin;
        const int32_t end = cur.begin + cur.count;
        int32_t l_pos = 0;
        int32_t r_pos = cur.count;
        int64_t l_qg = 0, l_qh = 0, l_cnt = 0;
        int64_t r_qg = 0, r_qh = 0, r_cnt = 0;

        int32_t mask_off = 0, mask_wc = 0;
        if (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kCatSet)) {
          AppendBitsetMask(cur.best_split.selected_tokens,
                           vocab_sizes[static_cast<size_t>(cur.best_split.feature_idx)],
                           &tree.mask_words, &mask_off, &mask_wc);
          const int64_t* offs = dedup_offsets[static_cast<size_t>(cur.best_split.feature_idx)].data();
          const int32_t* toks = dedup_tokens[static_cast<size_t>(cur.best_split.feature_idx)].data();
          const uint64_t* words = tree.mask_words.data() + mask_off;
          const int32_t max_tok = mask_wc * 64;
          for (int32_t p = beg; p < end; ++p) {
            const int32_t r = row_indices[static_cast<size_t>(p)];
            bool intersects = false;
            for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
              const int32_t tok = toks[t];
              if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ULL) != 0ULL) {
                intersects = true;
                break;
              }
            }
            if (!intersects) {
              row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
              l_qg += qgh.qg[static_cast<size_t>(r)];
              l_qh += qgh.qh[static_cast<size_t>(r)];
              l_cnt += row_mult[static_cast<size_t>(r)];
            } else {
              row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
              r_qg += qgh.qg[static_cast<size_t>(r)];
              r_qh += qgh.qh[static_cast<size_t>(r)];
              r_cnt += row_mult[static_cast<size_t>(r)];
            }
          }
        } else {
          const int32_t f = cur.best_split.feature_idx;
          const int32_t b_thr = cur.best_split.num_bin_threshold;
          const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
          const uint8_t* col_bins = num_binned_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
          for (int32_t p = beg; p < end; ++p) {
            const int32_t r = row_indices[static_cast<size_t>(p)];
            const uint8_t b = col_bins[r];
            const bool go_left = (b == static_cast<uint8_t>(nb))
                                     ? (cur.best_split.default_left != 0u)
                                     : (static_cast<int32_t>(b) <= b_thr);
            if (go_left) {
              row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
              l_qg += qgh.qg[static_cast<size_t>(r)];
              l_qh += qgh.qh[static_cast<size_t>(r)];
              l_cnt += row_mult[static_cast<size_t>(r)];
            } else {
              row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
              r_qg += qgh.qg[static_cast<size_t>(r)];
              r_qh += qgh.qh[static_cast<size_t>(r)];
              r_cnt += row_mult[static_cast<size_t>(r)];
            }
          }
        }

        // Preserve right-child ordering (reverse the tail written from cur.count downward).
        std::reverse(row_indices_tmp.begin() + l_pos, row_indices_tmp.begin() + cur.count);
        std::copy(row_indices_tmp.begin(), row_indices_tmp.begin() + cur.count,
                  row_indices.begin() + beg);

        const int32_t left_id = static_cast<int32_t>(tree.nodes.size());
        const int32_t right_id = left_id + 1;
        const double lg = static_cast<double>(l_qg) * qgh.inv_scale_g;
        const double lh = static_cast<double>(l_qh) * qgh.inv_scale_h;
        const double rg = static_cast<double>(r_qg) * qgh.inv_scale_g;
        const double rh = static_cast<double>(r_qh) * qgh.inv_scale_h;

        CatSetNode& parent_node = tree.nodes[static_cast<size_t>(cur.node_id)];
        parent_node.left_child = left_id;
        parent_node.right_child = right_id;
        parent_node.split_type = cur.best_split.split_type;
        parent_node.default_left = cur.best_split.default_left;
        parent_node.feature_idx = cur.best_split.feature_idx;
        parent_node.threshold = cur.best_split.threshold;
        parent_node.mask_word_offset = mask_off;
        parent_node.mask_word_count = mask_wc;
        parent_node.value = cur.best_split.gain;

        const int32_t imp_idx =
            (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical))
                ? cur.best_split.feature_idx
                : (num_num + cur.best_split.feature_idx);
        model->feature_importances[static_cast<size_t>(imp_idx)] += cur.best_split.gain;

        CatSetNode l_node;
        l_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        l_node.value = leaf_scale * LeafOutput(lg, lh, cfg.lambda_l1, cfg.lambda_l2);
        CatSetNode r_node;
        r_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        r_node.value = leaf_scale * LeafOutput(rg, rh, cfg.lambda_l1, cfg.lambda_l2);
        tree.nodes.push_back(l_node);
        tree.nodes.push_back(r_node);
        ++num_leaves;

        NodeState l_st;
        l_st.node_id = left_id;
        l_st.begin = beg;
        l_st.count = l_pos;
        l_st.eff_count = l_cnt;
        l_st.depth = cur.depth + 1;
        l_st.sum_g = lg;
        l_st.sum_h = lh;
        l_st.gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2);

        NodeState r_st;
        r_st.node_id = right_id;
        r_st.begin = beg + l_pos;
        r_st.count = cur.count - l_pos;
        r_st.eff_count = r_cnt;
        r_st.depth = cur.depth + 1;
        r_st.sum_g = rg;
        r_st.sum_h = rh;
        r_st.gain = LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2);

        if (num_leaves < cfg.max_leaves) {
          eval_node(&l_st);
          eval_node(&r_st);
        }
        open_leaves.push_back(std::move(l_st));
        open_leaves.push_back(std::move(r_st));
      }

      // Update running predictions for GBDT.
      if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
        {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < nrow; ++i) {
            OMP_LOOP_EX_BEGIN();
            const float* num_row = (num_num > 0)
                                       ? (num_data + static_cast<size_t>(i) * static_cast<size_t>(num_num))
                                       : nullptr;
            const double delta = TraverseTreeSingleRow(tree, num_row, num_num, dedup_views.data(), i);
            raw_preds[static_cast<size_t>(i) * static_cast<size_t>(n_out) + static_cast<size_t>(cls)] += delta;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }
      }

      model->num_leaves_total += num_leaves;
      model->trees.push_back(std::move(tree));
    }
  }

  // Normalize feature importances to sum to 1 if any splits occurred.
  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }
}

template <typename T>
void AppendPod(std::vector<char>* buf, const T& val) {
  char tmp[sizeof(T)];
  std::memcpy(tmp, &val, sizeof(T));
  for (size_t i = 0; i < sizeof(T); ++i) buf->push_back(tmp[i]);
}

template <typename T>
bool ReadPod(const char* data, size_t len, size_t* pos, T* out) {
  if (*pos > len || len - *pos < sizeof(T)) return false;
  std::memcpy(out, data + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

}  // namespace

void FitCatSetForest(const float* num_data_row_major,
                     int64_t nrow,
                     int32_t num_num_features,
                     const CatSetColumnView* set_columns,
                     int32_t num_set_features,
                     const double* label,
                     const double* sample_weight,
                     const CatSetConfig& cfg,
                     std::unique_ptr<CatSetForestModel>* out_model) {
  if (out_model == nullptr) Log::Fatal("FitCatSetForest: out_model is null.");
  ValidateConfig(cfg);
  if (nrow < 1 || nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FitCatSetForest: nrow must be in [1, %d], got %" PRId64 ".",
               std::numeric_limits<int32_t>::max(), nrow);
  }
  if (num_num_features < 0) Log::Fatal("FitCatSetForest: num_num_features must be >= 0.");
  if (static_cast<int64_t>(num_num_features) + static_cast<int64_t>(num_set_features) < 1) {
    Log::Fatal("FitCatSetForest: at least one numerical or categorical-set feature is required.");
  }
  if (num_num_features > 0 && num_data_row_major == nullptr) {
    Log::Fatal("FitCatSetForest: num_data_row_major is null while num_num_features=%d.", num_num_features);
  }
  if (label == nullptr) Log::Fatal("FitCatSetForest: label is null.");
  ValidateSetColumns(set_columns, num_set_features, nrow, /*strict_vocab=*/true);

  // Validate labels & weights.
  std::vector<double> weights(static_cast<size_t>(nrow), 1.0);
  double w_sum = 0.0;
  for (int64_t i = 0; i < nrow; ++i) {
    const double y = label[i];
    if (!std::isfinite(y)) Log::Fatal("FitCatSetForest: non-finite label at row %" PRId64 ".", i);
    if (cfg.objective == static_cast<int32_t>(CatSetObjective::kBinary)) {
      if (y != 0.0 && y != 1.0) {
        Log::Fatal("FitCatSetForest: binary label must be 0 or 1, got %.6g at row %" PRId64 ".",
                   y, i);
      }
    } else if (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass)) {
      const double r = std::round(y);
      if (std::fabs(y - r) > 1e-9 || r < 0.0 || r >= static_cast<double>(cfg.num_class)) {
        Log::Fatal("FitCatSetForest: multiclass label must be integer in [0, %d), got %.6g.",
                   cfg.num_class, y);
      }
    }
    if (sample_weight != nullptr) {
      const double w = sample_weight[i];
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("FitCatSetForest: invalid sample_weight %.6g at row %" PRId64 ".", w, i);
      }
      weights[static_cast<size_t>(i)] = w;
    }
    w_sum += weights[static_cast<size_t>(i)];
  }
  if (!(w_sum > 0.0)) Log::Fatal("FitCatSetForest: sum of sample weights must be > 0.");

  std::vector<std::vector<int64_t>> dedup_offsets;
  std::vector<std::vector<int32_t>> dedup_tokens;
  std::vector<int32_t> vocab_sizes;
  BuildDeduplicatedCSR(set_columns, num_set_features, nrow, &dedup_offsets, &dedup_tokens, &vocab_sizes);

  std::vector<std::vector<double>> num_bin_edges;
  std::vector<uint8_t> num_binned_col_major;
  std::vector<int32_t> num_bins_per_col;
  BuildNumericalBins(num_data_row_major, nrow, num_num_features, cfg.max_bins,
                     &num_bin_edges, &num_binned_col_major, &num_bins_per_col);

  auto model = std::make_unique<CatSetForestModel>();
  model->config = cfg;
  model->num_num_features = num_num_features;
  model->num_set_features = num_set_features;
  model->vocab_sizes = vocab_sizes;
  model->col_is_string.assign(static_cast<size_t>(num_set_features), 0u);
  model->vocab_tokens.resize(static_cast<size_t>(num_set_features));

  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(cfg.use_cuda, "FitCatSetForest");
#ifdef USE_METAL
  // Calibrated Apple Silicon crossover (#1222): for device="auto" (kAuto == 3),
  // per-leaf GPU synchronization outweighs parallelism below ~800k weighted row-features.
  // Explicit device="metal" (kMetal == 2) always runs on Metal.
  if (cfg.use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      resolved_dev == SpecializedDevice::kMetal) {
    const int64_t weighted_feats =
        static_cast<int64_t>(num_num_features) + 2 * static_cast<int64_t>(num_set_features);
    if (nrow * std::max<int64_t>(1, weighted_feats) < 800000) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif

  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    FitCatSetForestCUDA(num_data_row_major, nrow, num_num_features,
                        dedup_offsets, dedup_tokens, vocab_sizes,
                        num_bin_edges, num_binned_col_major, num_bins_per_col,
                        label, weights, cfg, model.get());
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    FitCatSetForestMetal(num_data_row_major, nrow, num_num_features,
                         dedup_offsets, dedup_tokens, vocab_sizes,
                         num_bin_edges, num_binned_col_major, num_bins_per_col,
                         label, weights, cfg, model.get());
#endif
  } else {
    FitCatSetForestCPU(num_data_row_major, nrow, num_num_features,
                       dedup_offsets, dedup_tokens, vocab_sizes,
                       num_bin_edges, num_binned_col_major, num_bins_per_col,
                       label, weights, cfg, model.get());
  }

  *out_model = std::move(model);
}

void PredictCatSetForest(const CatSetForestModel& model,
                         const float* num_data_row_major,
                         int64_t nrow,
                         int32_t num_num_features,
                         const CatSetColumnView* set_columns,
                         int32_t num_set_features,
                         int32_t raw_score,
                         int32_t use_cuda,
                         int32_t num_threads,
                         double* out_preds) {
  if (nrow < 0) Log::Fatal("PredictCatSetForest: nrow must be >= 0.");
  if (num_num_features != model.num_num_features) {
    Log::Fatal("PredictCatSetForest: expected %d numerical features, got %d.",
               model.num_num_features, num_num_features);
  }
  if (num_set_features != model.num_set_features) {
    Log::Fatal("PredictCatSetForest: expected %d categorical-set features, got %d.",
               model.num_set_features, num_set_features);
  }
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(use_cuda, "PredictCatSetForest");
#ifdef USE_METAL
  if (use_cuda == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      resolved_dev == SpecializedDevice::kMetal) {
    const int64_t pred_work = nrow * static_cast<int64_t>(model.trees.size());
    if (pred_work < 100000) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif
  if (nrow == 0) return;
  if (out_preds == nullptr) Log::Fatal("PredictCatSetForest: out_preds is null.");
  if (num_num_features > 0 && num_data_row_major == nullptr) {
    Log::Fatal("PredictCatSetForest: num_data_row_major is null.");
  }
  ValidateSetColumns(set_columns, num_set_features, nrow, /*strict_vocab=*/false);

  if (resolved_dev == SpecializedDevice::kCUDA) {
#ifdef USE_CUDA
    PredictCatSetForestCUDA(model, num_data_row_major, nrow, set_columns, raw_score, out_preds);
    return;
#endif
  } else if (resolved_dev == SpecializedDevice::kMetal) {
#ifdef USE_METAL
    PredictCatSetForestMetal(model, num_data_row_major, nrow, set_columns, raw_score, num_threads, out_preds);
    return;
#endif
  }

  const int32_t n_out = (model.config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;
  const int32_t n_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  (void)n_threads;

  {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      double* dst = out_preds + static_cast<size_t>(i) * static_cast<size_t>(n_out);
      for (int32_t k = 0; k < n_out; ++k) {
        dst[k] = (k < static_cast<int32_t>(model.base_scores.size())) ? model.base_scores[static_cast<size_t>(k)] : 0.0;
      }
      const float* num_row = (num_num_features > 0)
                                 ? (num_data_row_major + static_cast<size_t>(i) * static_cast<size_t>(num_num_features))
                                 : nullptr;
      for (const auto& tree : model.trees) {
        dst[tree.class_idx] += TraverseTreeSingleRow(tree, num_row, num_num_features, set_columns, i);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
}

void SerializeCatSetForest(const CatSetForestModel& model, std::vector<char>* out_bytes) {
  if (out_bytes == nullptr) Log::Fatal("SerializeCatSetForest: out_bytes is null.");
  out_bytes->clear();
  out_bytes->reserve(512);
  for (size_t i = 0; i < 4; ++i) out_bytes->push_back(kCatSetMagic[i]);
  AppendPod(out_bytes, kCatSetFormatVersion);

  // Config
  AppendPod(out_bytes, model.config.objective);
  AppendPod(out_bytes, model.config.boosting_type);
  AppendPod(out_bytes, model.config.num_class);
  AppendPod(out_bytes, model.config.num_trees);
  AppendPod(out_bytes, model.config.max_depth);
  AppendPod(out_bytes, model.config.max_leaves);
  AppendPod(out_bytes, model.config.max_bins);
  AppendPod(out_bytes, model.config.min_samples_leaf);
  AppendPod(out_bytes, model.config.min_sum_hessian_leaf);
  AppendPod(out_bytes, model.config.min_gain_to_split);
  AppendPod(out_bytes, model.config.learning_rate);
  AppendPod(out_bytes, model.config.lambda_l1);
  AppendPod(out_bytes, model.config.lambda_l2);
  AppendPod(out_bytes, model.config.subsample_fraction);
  AppendPod(out_bytes, model.config.colsample_fraction);
  AppendPod(out_bytes, model.config.min_token_count);
  AppendPod(out_bytes, model.config.max_selected_items);
  AppendPod(out_bytes, model.config.item_sampling_ratio);
  AppendPod(out_bytes, model.config.min_item_frequency);
  AppendPod(out_bytes, model.config.seed);

  AppendPod(out_bytes, model.num_num_features);
  AppendPod(out_bytes, model.num_set_features);
  AppendPod(out_bytes, model.num_leaves_total);

  for (int32_t v : model.vocab_sizes) AppendPod(out_bytes, v);
  for (int32_t c = 0; c < model.num_set_features; ++c) {
    const uint8_t is_str = (c < static_cast<int32_t>(model.col_is_string.size()))
                               ? model.col_is_string[static_cast<size_t>(c)]
                               : 0u;
    AppendPod(out_bytes, is_str);
    const int32_t n_tok = (c < static_cast<int32_t>(model.vocab_tokens.size()))
                              ? static_cast<int32_t>(model.vocab_tokens[static_cast<size_t>(c)].size())
                              : 0;
    AppendPod(out_bytes, n_tok);
    for (int32_t k = 0; k < n_tok; ++k) {
      const std::string& tok = model.vocab_tokens[static_cast<size_t>(c)][static_cast<size_t>(k)];
      const int32_t slen = static_cast<int32_t>(tok.size());
      AppendPod(out_bytes, slen);
      for (char ch : tok) out_bytes->push_back(ch);
    }
  }
  const int32_t n_base = static_cast<int32_t>(model.base_scores.size());
  AppendPod(out_bytes, n_base);
  for (double b : model.base_scores) AppendPod(out_bytes, b);

  const int32_t n_imp = static_cast<int32_t>(model.feature_importances.size());
  AppendPod(out_bytes, n_imp);
  for (double v : model.feature_importances) AppendPod(out_bytes, v);

  const int32_t n_names = static_cast<int32_t>(model.feature_names.size());
  AppendPod(out_bytes, n_names);
  for (const auto& nm : model.feature_names) {
    const int32_t slen = static_cast<int32_t>(nm.size());
    AppendPod(out_bytes, slen);
    for (char ch : nm) out_bytes->push_back(ch);
  }

  const int32_t n_trees = static_cast<int32_t>(model.trees.size());
  AppendPod(out_bytes, n_trees);
  for (const auto& t : model.trees) {
    AppendPod(out_bytes, t.class_idx);
    const int32_t n_nodes = static_cast<int32_t>(t.nodes.size());
    AppendPod(out_bytes, n_nodes);
    for (const auto& node : t.nodes) {
      AppendPod(out_bytes, node.left_child);
      AppendPod(out_bytes, node.right_child);
      AppendPod(out_bytes, node.split_type);
      AppendPod(out_bytes, node.default_left);
      AppendPod(out_bytes, node.feature_idx);
      AppendPod(out_bytes, node.mask_word_offset);
      AppendPod(out_bytes, node.mask_word_count);
      AppendPod(out_bytes, node.threshold);
      AppendPod(out_bytes, node.value);
    }
    const int32_t n_words = static_cast<int32_t>(t.mask_words.size());
    AppendPod(out_bytes, n_words);
    for (uint64_t w : t.mask_words) AppendPod(out_bytes, w);
  }
}

void DeserializeCatSetForest(const char* buffer,
                             int64_t buffer_len,
                             std::unique_ptr<CatSetForestModel>* out_model) {
  if (out_model == nullptr) Log::Fatal("DeserializeCatSetForest: out_model is null.");
  if (buffer == nullptr || buffer_len < 8) {
    Log::Fatal("DeserializeCatSetForest: buffer is null or truncated.");
  }
  const size_t len = static_cast<size_t>(buffer_len);
  if (std::memcmp(buffer, kCatSetMagic, 4) != 0) {
    Log::Fatal("DeserializeCatSetForest: invalid magic header (expected 'FLCS').");
  }
  size_t pos = 4;
  uint32_t ver = 0;
  if (!ReadPod(buffer, len, &pos, &ver) || ver != kCatSetFormatVersion) {
    Log::Fatal("DeserializeCatSetForest: unsupported format version %u.", ver);
  }

  auto m = std::make_unique<CatSetForestModel>();
  bool ok = true;
  ok &= ReadPod(buffer, len, &pos, &m->config.objective);
  ok &= ReadPod(buffer, len, &pos, &m->config.boosting_type);
  ok &= ReadPod(buffer, len, &pos, &m->config.num_class);
  ok &= ReadPod(buffer, len, &pos, &m->config.num_trees);
  ok &= ReadPod(buffer, len, &pos, &m->config.max_depth);
  ok &= ReadPod(buffer, len, &pos, &m->config.max_leaves);
  ok &= ReadPod(buffer, len, &pos, &m->config.max_bins);
  ok &= ReadPod(buffer, len, &pos, &m->config.min_samples_leaf);
  ok &= ReadPod(buffer, len, &pos, &m->config.min_sum_hessian_leaf);
  ok &= ReadPod(buffer, len, &pos, &m->config.min_gain_to_split);
  ok &= ReadPod(buffer, len, &pos, &m->config.learning_rate);
  ok &= ReadPod(buffer, len, &pos, &m->config.lambda_l1);
  ok &= ReadPod(buffer, len, &pos, &m->config.lambda_l2);
  ok &= ReadPod(buffer, len, &pos, &m->config.subsample_fraction);
  ok &= ReadPod(buffer, len, &pos, &m->config.colsample_fraction);
  ok &= ReadPod(buffer, len, &pos, &m->config.min_token_count);
  ok &= ReadPod(buffer, len, &pos, &m->config.max_selected_items);
  ok &= ReadPod(buffer, len, &pos, &m->config.item_sampling_ratio);
  ok &= ReadPod(buffer, len, &pos, &m->config.min_item_frequency);
  ok &= ReadPod(buffer, len, &pos, &m->config.seed);
  ok &= ReadPod(buffer, len, &pos, &m->num_num_features);
  ok &= ReadPod(buffer, len, &pos, &m->num_set_features);
  ok &= ReadPod(buffer, len, &pos, &m->num_leaves_total);
  if (!ok) Log::Fatal("DeserializeCatSetForest: truncated header.");
  ValidateConfig(m->config);
  const int64_t total_feats64 = static_cast<int64_t>(m->num_num_features) + static_cast<int64_t>(m->num_set_features);
  if (m->num_num_features < 0 || m->num_set_features < 0 ||
      total_feats64 < 1 || total_feats64 > 10000000LL) {
    Log::Fatal("DeserializeCatSetForest: invalid feature counts.");
  }
  if (static_cast<size_t>(m->num_set_features) > (len - pos) / sizeof(int32_t)) {
    Log::Fatal("DeserializeCatSetForest: truncated vocab_sizes.");
  }

  m->vocab_sizes.resize(static_cast<size_t>(m->num_set_features));
  for (int32_t c = 0; c < m->num_set_features; ++c) {
    if (!ReadPod(buffer, len, &pos, &m->vocab_sizes[static_cast<size_t>(c)]) ||
        m->vocab_sizes[static_cast<size_t>(c)] < 1 ||
        m->vocab_sizes[static_cast<size_t>(c)] > kMaxCatSetVocab) {
      Log::Fatal("DeserializeCatSetForest: invalid vocab size.");
    }
  }
  m->col_is_string.resize(static_cast<size_t>(m->num_set_features), 0u);
  m->vocab_tokens.resize(static_cast<size_t>(m->num_set_features));
  for (int32_t c = 0; c < m->num_set_features; ++c) {
    uint8_t is_str = 0u;
    int32_t n_tok = 0;
    if (!ReadPod(buffer, len, &pos, &is_str) || is_str > 1u ||
        !ReadPod(buffer, len, &pos, &n_tok) || n_tok < 0 ||
        n_tok > m->vocab_sizes[static_cast<size_t>(c)] ||
        static_cast<size_t>(n_tok) > (len - pos) / sizeof(int32_t)) {
      Log::Fatal("DeserializeCatSetForest: invalid vocab token table.");
    }
    m->col_is_string[static_cast<size_t>(c)] = is_str;
    m->vocab_tokens[static_cast<size_t>(c)].resize(static_cast<size_t>(n_tok));
    for (int32_t k = 0; k < n_tok; ++k) {
      int32_t slen = 0;
      if (!ReadPod(buffer, len, &pos, &slen) || slen < 0 || static_cast<size_t>(slen) > len - pos) {
        Log::Fatal("DeserializeCatSetForest: truncated vocab token string.");
      }
      m->vocab_tokens[static_cast<size_t>(c)][static_cast<size_t>(k)].assign(
          buffer + pos, static_cast<size_t>(slen));
      pos += static_cast<size_t>(slen);
    }
  }

  const int32_t expected_out =
      (m->config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
          ? m->config.num_class
          : 1;
  int32_t n_base = 0;
  if (!ReadPod(buffer, len, &pos, &n_base) || n_base != expected_out ||
      static_cast<size_t>(n_base) > (len - pos) / sizeof(double)) {
    Log::Fatal("DeserializeCatSetForest: invalid base_scores length.");
  }
  m->base_scores.resize(static_cast<size_t>(n_base));
  for (int32_t k = 0; k < n_base; ++k) {
    if (!ReadPod(buffer, len, &pos, &m->base_scores[static_cast<size_t>(k)]) ||
        !std::isfinite(m->base_scores[static_cast<size_t>(k)])) {
      Log::Fatal("DeserializeCatSetForest: invalid base_score.");
    }
  }

  int32_t n_imp = 0;
  if (!ReadPod(buffer, len, &pos, &n_imp) || static_cast<int64_t>(n_imp) != total_feats64 ||
      static_cast<size_t>(n_imp) > (len - pos) / sizeof(double)) {
    Log::Fatal("DeserializeCatSetForest: invalid feature_importances length.");
  }
  m->feature_importances.resize(static_cast<size_t>(n_imp));
  for (int32_t k = 0; k < n_imp; ++k) {
    if (!ReadPod(buffer, len, &pos, &m->feature_importances[static_cast<size_t>(k)]) ||
        !std::isfinite(m->feature_importances[static_cast<size_t>(k)])) {
      Log::Fatal("DeserializeCatSetForest: invalid feature importance.");
    }
  }

  int32_t n_names = 0;
  if (!ReadPod(buffer, len, &pos, &n_names) || n_names < 0 ||
      (n_names != 0 && static_cast<int64_t>(n_names) != total_feats64) ||
      static_cast<size_t>(n_names) > (len - pos) / sizeof(int32_t)) {
    Log::Fatal("DeserializeCatSetForest: invalid feature_names count.");
  }
  m->feature_names.resize(static_cast<size_t>(n_names));
  for (int32_t k = 0; k < n_names; ++k) {
    int32_t slen = 0;
    if (!ReadPod(buffer, len, &pos, &slen) || slen < 0 || static_cast<size_t>(slen) > len - pos) {
      Log::Fatal("DeserializeCatSetForest: truncated feature name.");
    }
    m->feature_names[static_cast<size_t>(k)].assign(buffer + pos, static_cast<size_t>(slen));
    pos += static_cast<size_t>(slen);
  }

  int32_t n_trees = 0;
  const int64_t expected_trees = static_cast<int64_t>(m->config.num_trees) * static_cast<int64_t>(expected_out);
  // Each serialized tree requires at least 3 int32 headers (12B) + 1 node (38B) = 50B.
  if (!ReadPod(buffer, len, &pos, &n_trees) || static_cast<int64_t>(n_trees) != expected_trees ||
      n_trees < 1 || n_trees > (1 << 22) ||
      static_cast<size_t>(n_trees) > (len - pos) / 50) {
    Log::Fatal("DeserializeCatSetForest: tree count mismatch or out of range.");
  }
  m->trees.resize(static_cast<size_t>(n_trees));
  for (int32_t t = 0; t < n_trees; ++t) {
    auto& tree = m->trees[static_cast<size_t>(t)];
    int32_t n_nodes = 0;
    if (!ReadPod(buffer, len, &pos, &tree.class_idx) ||
        tree.class_idx < 0 || tree.class_idx >= expected_out ||
        !ReadPod(buffer, len, &pos, &n_nodes) || n_nodes < 1 ||
        static_cast<size_t>(n_nodes) > (len - pos) / 38) {
      Log::Fatal("DeserializeCatSetForest: invalid tree header.");
    }
    tree.nodes.resize(static_cast<size_t>(n_nodes));
    for (int32_t ni = 0; ni < n_nodes; ++ni) {
      auto& node = tree.nodes[static_cast<size_t>(ni)];
      bool nok = true;
      nok &= ReadPod(buffer, len, &pos, &node.left_child);
      nok &= ReadPod(buffer, len, &pos, &node.right_child);
      nok &= ReadPod(buffer, len, &pos, &node.split_type);
      nok &= ReadPod(buffer, len, &pos, &node.default_left);
      nok &= ReadPod(buffer, len, &pos, &node.feature_idx);
      nok &= ReadPod(buffer, len, &pos, &node.mask_word_offset);
      nok &= ReadPod(buffer, len, &pos, &node.mask_word_count);
      nok &= ReadPod(buffer, len, &pos, &node.threshold);
      nok &= ReadPod(buffer, len, &pos, &node.value);
      if (!nok || !std::isfinite(node.threshold) || !std::isfinite(node.value) || node.split_type > 2) {
        Log::Fatal("DeserializeCatSetForest: corrupt node in tree %d.", t);
      }
    }
    int32_t n_words = 0;
    if (!ReadPod(buffer, len, &pos, &n_words) || n_words < 0 ||
        static_cast<size_t>(n_words) > (len - pos) / sizeof(uint64_t)) {
      Log::Fatal("DeserializeCatSetForest: invalid mask_words length.");
    }
    tree.mask_words.resize(static_cast<size_t>(n_words));
    for (int32_t wi = 0; wi < n_words; ++wi) {
      if (!ReadPod(buffer, len, &pos, &tree.mask_words[static_cast<size_t>(wi)])) {
        Log::Fatal("DeserializeCatSetForest: truncated mask_words.");
      }
    }
    // Validate internal node references and mask bounds (prevent cycles / out-of-bounds).
    for (int32_t ni = 0; ni < n_nodes; ++ni) {
      const auto& node = tree.nodes[static_cast<size_t>(ni)];
      if (node.split_type == static_cast<uint8_t>(CatSetSplitType::kLeaf)) continue;
      if (node.left_child <= ni || node.left_child >= n_nodes ||
          node.right_child <= ni || node.right_child >= n_nodes) {
        Log::Fatal("DeserializeCatSetForest: invalid child index in tree %d node %d.", t, ni);
      }
      if (node.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical)) {
        if (node.feature_idx < 0 || node.feature_idx >= m->num_num_features) {
          Log::Fatal("DeserializeCatSetForest: invalid numerical feature_idx.");
        }
      } else {
        if (node.feature_idx < 0 || node.feature_idx >= m->num_set_features) {
          Log::Fatal("DeserializeCatSetForest: invalid set feature_idx.");
        }
        if (node.mask_word_offset < 0 || node.mask_word_count < 0 ||
            static_cast<int64_t>(node.mask_word_offset) + static_cast<int64_t>(node.mask_word_count) > n_words) {
          Log::Fatal("DeserializeCatSetForest: mask slice out of bounds.");
        }
      }
    }
  }
  if (pos != len) {
    Log::Fatal("DeserializeCatSetForest: unexpected trailing bytes (%zu).", len - pos);
  }
  *out_model = std::move(m);
}

void SaveCatSetForestToFile(const CatSetForestModel& model, const char* filename) {
  if (filename == nullptr || filename[0] == '\0') {
    Log::Fatal("SaveCatSetForestToFile: filename is null or empty.");
  }
  std::vector<char> bytes;
  SerializeCatSetForest(model, &bytes);
  std::ofstream ofs(filename, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    Log::Fatal("SaveCatSetForestToFile: cannot open '%s' for writing.", filename);
  }
  ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!ofs.good()) {
    Log::Fatal("SaveCatSetForestToFile: write failed for '%s'.", filename);
  }
}

void LoadCatSetForestFromFile(const char* filename,
                              std::unique_ptr<CatSetForestModel>* out_model) {
  if (filename == nullptr || filename[0] == '\0') {
    Log::Fatal("LoadCatSetForestFromFile: filename is null or empty.");
  }
  std::ifstream ifs(filename, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    Log::Fatal("LoadCatSetForestFromFile: cannot open '%s' for reading.", filename);
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) Log::Fatal("LoadCatSetForestFromFile: file '%s' is empty.", filename);
  std::vector<char> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(buf.data(), sz)) {
    Log::Fatal("LoadCatSetForestFromFile: read failed for '%s'.", filename);
  }
  DeserializeCatSetForest(buf.data(), static_cast<int64_t>(sz), out_model);
}

}  // namespace Falcata
