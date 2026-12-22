/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include "piecewise_linear_tree.hpp"

#include <Falcata/bin.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

struct CPUCatSplitPayload {
  std::vector<uint32_t> sorted_bins;
  int num_left = 0;
};

void AccumulateBasisRow(int dim,
                        const double* z_row,
                        bool all_finite,
                        double g,
                        double h,
                        double* stats) {
  stats[0] += 1.0;
  stats[1] += g;
  stats[2] += h;
  if (!all_finite) return;
  stats[3] += 1.0;
  const int tri = PLTriSize(dim);
  double* xthx = stats + 4;
  double* xtg = xthx + tri;
  int idx = 0;
  for (int r = 0; r < dim; ++r) {
    const double zr = z_row[r];
    xtg[r] += zr * g;
    const double zrh = zr * h;
    for (int c = r; c < dim; ++c) {
      xthx[idx++] += zrh * z_row[c];
    }
  }
}

void AddStats(int stride, double* dst, const double* src) {
  for (int k = 0; k < stride; ++k) dst[k] += src[k];
}

void SubStats(int stride, double* out, const double* total, const double* left) {
  for (int k = 0; k < stride; ++k) out[k] = total[k] - left[k];
}

void BuildBasisForFeature(const std::vector<int>& ancestors,
                          int cand_feat,
                          bool is_num,
                          int max_basis,
                          std::vector<int>* out_basis) {
  out_basis->clear();
  const size_t recent_start = (static_cast<int>(ancestors.size()) > max_basis)
                                  ? (ancestors.size() - static_cast<size_t>(max_basis))
                                  : 0;
  if (is_num) {
    bool already_in = false;
    for (size_t i = recent_start; i < ancestors.size(); ++i) {
      if (ancestors[i] == cand_feat) {
        already_in = true;
        break;
      }
    }
    if (already_in) {
      for (size_t i = recent_start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
    } else {
      const int keep_ancestor = std::max(0, max_basis - 1);
      const size_t start = (static_cast<int>(ancestors.size()) > keep_ancestor)
                               ? (ancestors.size() - static_cast<size_t>(keep_ancestor))
                               : 0;
      for (size_t i = start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
      out_basis->push_back(cand_feat);
    }
  } else {
    for (size_t i = recent_start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
  }
}

}  // namespace

void PiecewiseLinearTreeCPU::EnsureFeatureStats(const Dataset* train_data) {
  if (cached_ds_ == train_data && cached_version_ == train_data->field_version() &&
      static_cast<int>(feat_mean_.size()) == train_data->num_features()) {
    return;
  }
  const int n_feats = train_data->num_features();
  const data_size_t n_rows = train_data->num_data();
  feat_mean_.assign(static_cast<size_t>(n_feats), 0.0);
  feat_inv_std_.assign(static_cast<size_t>(n_feats), 1.0);
  feat_bins_.assign(static_cast<size_t>(n_feats), std::vector<uint32_t>());

  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;
  #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
  for (int f = 0; f < n_feats; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr) continue;
    if (bm->bin_type() == BinType::NumericalBin) {
      const float* raw = train_data->raw_index(f);
      double v_min = std::numeric_limits<double>::infinity();
      double v_max = -std::numeric_limits<double>::infinity();
      double v_ref = 0.0;
      int64_t cnt = 0;
      for (data_size_t i = 0; i < n_rows; ++i) {
        const double v = static_cast<double>(raw[i]);
        if (!std::isfinite(v)) continue;
        if (cnt == 0) v_ref = v;
        if (v < v_min) v_min = v;
        if (v > v_max) v_max = v;
        ++cnt;
      }
      if (cnt >= 2) {
        double sum_d = 0.0;
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          if (std::isfinite(v)) sum_d += (v - v_ref);
        }
        const double mean = v_ref + sum_d / static_cast<double>(cnt);
        double var_acc = 0.0;
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          if (std::isfinite(v)) {
            const double d = v - mean;
            var_acc += d * d;
          }
        }
        const double std_v = std::sqrt(std::max<double>(0.0, var_acc / static_cast<double>(cnt)));
        const double scale = std::max<double>(1.0, std::max<double>(std::fabs(v_min), std::fabs(v_max)));
        feat_mean_[static_cast<size_t>(f)] = mean;
        feat_inv_std_[static_cast<size_t>(f)] = (std_v > 1e-12 * scale && std::isfinite(std_v)) ? (1.0 / std_v) : 1.0;
      }
    }
    if (bm->num_bin() >= 2) {
      std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
      if (iter != nullptr) {
        auto& col = feat_bins_[static_cast<size_t>(f)];
        col.resize(static_cast<size_t>(n_rows));
        for (data_size_t i = 0; i < n_rows; ++i) {
          col[static_cast<size_t>(i)] = iter->Get(i);
        }
      }
    }
  }

  cached_ds_ = train_data;
  cached_version_ = train_data->field_version();
}

void PiecewiseLinearTreeCPU::Train(const Dataset* train_data,
                                   const Config* config,
                                   ColSampler* col_sampler,
                                   const score_t* gradients,
                                   const score_t* hessians,
                                   bool is_constant_hessian,
                                   DataPartition* data_partition,
                                   Tree* tree) {
  if (!train_data->has_raw()) {
    Log::Fatal("linear_split_gain=true requires a Dataset constructed with linear_tree=true.");
  }
  EnsureFeatureStats(train_data);

  const int num_features = train_data->num_features();
  const int max_leaves = config->num_leaves;
  const int max_depth = config->max_depth;
  const int max_basis = std::max(1, std::min(kPLMaxBasisFeatures, config->linear_pl_max_features));
  const data_size_t min_data = static_cast<data_size_t>(std::max(1, config->min_data_in_leaf));
  const double min_hess = config->min_sum_hessian_in_leaf;
  const double linear_lambda = config->linear_lambda;
  const double lambda_l2 = config->lambda_l2;
  const double min_gain = config->min_gain_to_split;
  const double cat_smooth = config->cat_smooth;

  // Build active by-tree feature list.
  const auto& bytree_mask = col_sampler->is_feature_used_bytree();
  std::vector<int> bytree_feats;
  bytree_feats.reserve(static_cast<size_t>(num_features));
  for (int f = 0; f < num_features; ++f) {
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) continue;
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->num_bin() < 2 || feat_bins_[static_cast<size_t>(f)].empty()) continue;
    bytree_feats.push_back(f);
  }

  // Root leaf state.
  struct LeafNodeState {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double parent_score = 0.0;
    std::vector<int> ancestors;
    PLSplitCandidate best;
    CPUCatSplitPayload best_cat;
  };

  std::vector<LeafNodeState> leaves(1);
  {
    data_size_t root_cnt = 0;
    const data_size_t* root_idx = data_partition->GetIndexOnLeaf(0, &root_cnt);
    double rg = 0.0, rh = 0.0;
    for (data_size_t k = 0; k < root_cnt; ++k) {
      const data_size_t r = root_idx[k];
      rg += static_cast<double>(gradients[r]);
      rh += is_constant_hessian ? 1.0 : static_cast<double>(hessians[r]);
    }
    leaves[0].depth = 0;
    leaves[0].sum_g = rg;
    leaves[0].sum_h = rh;
    leaves[0].parent_score = PLConstantLeafScore(rg, rh, lambda_l2);
    tree->AsConstantTree(PLConstantLeafOutput(rg, rh, lambda_l2), root_cnt);
    tree->SetIsLinear(true);
  }

  const int n_threads = OMP_NUM_THREADS();
  (void)n_threads;

  auto evaluate_leaf = [&](int leaf_id) {
    auto& st = leaves[static_cast<size_t>(leaf_id)];
    st.best = PLSplitCandidate{};
    st.best_cat = CPUCatSplitPayload{};
    data_size_t leaf_cnt = 0;
    const data_size_t* leaf_rows = data_partition->GetIndexOnLeaf(leaf_id, &leaf_cnt);
    if (leaf_cnt < 2 * min_data) return;
    if (max_depth > 0 && st.depth >= max_depth) return;
    if (st.sum_h < 2.0 * min_hess) return;

    // st.parent_score is already exact (root uses PLConstantLeafScore; child leaves inherit
    // winning split's sc_l / sc_r computed over the exact same capped recent ancestor basis).
    // 1. Determine per-node sampled candidate features.
    std::vector<int> eval_feats;
    if (config->feature_fraction_bynode < 1.0) {
      const auto node_mask = col_sampler->GetByNode(tree, leaf_id);
      eval_feats.reserve(bytree_feats.size());
      for (int f : bytree_feats) {
        if (f < static_cast<int>(node_mask.size()) && node_mask[static_cast<size_t>(f)]) {
          eval_feats.push_back(f);
        }
      }
    } else {
      eval_feats = bytree_feats;
    }
    if (eval_feats.empty()) return;

    std::vector<PLSplitCandidate> feat_cands(eval_feats.size());
    std::vector<CPUCatSplitPayload> feat_cats(eval_feats.size());

    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int fi = 0; fi < static_cast<int>(eval_feats.size()); ++fi) {
      const int f = eval_feats[static_cast<size_t>(fi)];
      const BinMapper* bm = train_data->FeatureBinMapper(f);
      const bool is_cat = (bm->bin_type() == BinType::CategoricalBin);
      const int num_bins = bm->num_bin();
      const uint32_t* bins_col = feat_bins_[static_cast<size_t>(f)].data();

      std::vector<int> basis;
      BuildBasisForFeature(st.ancestors, f, !is_cat, max_basis, &basis);
      const int dim = static_cast<int>(basis.size()) + 1;
      const int stride = PLStrideForDim(dim);

      double b_mean[kPLMaxBasisFeatures];
      double b_inv_std[kPLMaxBasisFeatures];
      const float* b_raw[kPLMaxBasisFeatures];
      for (int r = 0; r < dim - 1; ++r) {
        const int bf = basis[static_cast<size_t>(r)];
        b_raw[r] = train_data->raw_index(bf);
        b_mean[r] = feat_mean_[static_cast<size_t>(bf)];
        b_inv_std[r] = feat_inv_std_[static_cast<size_t>(bf)];
      }

      std::vector<double> bin_hist(static_cast<size_t>(num_bins) * static_cast<size_t>(stride), 0.0);
      double total_stats[kPLMaxStats];
      std::fill(total_stats, total_stats + stride, 0.0);
      double z_local[kPLMaxDim];

      for (data_size_t k = 0; k < leaf_cnt; ++k) {
        const data_size_t row = leaf_rows[k];
        const uint32_t b = bins_col[row];
        if (b >= static_cast<uint32_t>(num_bins)) continue;
        bool fin = true;
        for (int r = 0; r < dim - 1; ++r) {
          const double v = static_cast<double>(b_raw[r][row]);
          if (!std::isfinite(v)) {
            fin = false;
            break;
          }
          z_local[r] = (v - b_mean[r]) * b_inv_std[r];
        }
        z_local[dim - 1] = 1.0;
        const double g = static_cast<double>(gradients[row]);
        const double h = is_constant_hessian ? 1.0 : static_cast<double>(hessians[row]);
        double* dst = bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride);
        AccumulateBasisRow(dim, z_local, fin, g, h, dst);
      }
      for (int b = 0; b < num_bins; ++b) {
        AddStats(stride, total_stats, bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride));
      }

      PLSplitCandidate best_f;
      best_f.inner_feature = f;
      best_f.is_categorical = is_cat ? 1u : 0u;

      if (!is_cat) {
        const MissingType mtype = bm->missing_type();
        int missing_bin = -1;
        if (mtype == MissingType::NaN) {
          missing_bin = num_bins - 1;
        } else if (mtype == MissingType::Zero) {
          missing_bin = static_cast<int>(bm->GetDefaultBin());
        }
        const int max_thresh = (mtype == MissingType::NaN) ? (num_bins - 2) : (num_bins - 1);
        const bool has_missing =
            (missing_bin >= 0 && missing_bin < num_bins &&
             bin_hist[static_cast<size_t>(missing_bin) * static_cast<size_t>(stride)] > 0.5);

        const int num_dirs = has_missing ? 2 : 1;
        for (int dir = 0; dir < num_dirs; ++dir) {
          const uint8_t default_left = (dir == 0) ? 1u : 0u;
          double left_stats[kPLMaxStats];
          double right_stats[kPLMaxStats];
          std::fill(left_stats, left_stats + stride, 0.0);
          if (has_missing && default_left == 1u) {
            AddStats(stride, left_stats,
                     bin_hist.data() + static_cast<size_t>(missing_bin) * static_cast<size_t>(stride));
          }
          for (int b = 0; b < max_thresh; ++b) {
            if (b != missing_bin) {
              AddStats(stride, left_stats,
                       bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride));
            }
            const int32_t lc = static_cast<int32_t>(left_stats[0] + 0.5);
            const int32_t rc = static_cast<int32_t>(total_stats[0] + 0.5) - lc;
            if (lc < min_data || rc < min_data) continue;
            const double lh = left_stats[2];
            const double rh = total_stats[2] - lh;
            if (lh < min_hess || rh < min_hess) continue;
            SubStats(stride, right_stats, total_stats, left_stats);
            const double sc_l = PLComputeLeafScore(dim, left_stats, b_inv_std, linear_lambda, lambda_l2);
            const double sc_r = PLComputeLeafScore(dim, right_stats, b_inv_std, linear_lambda, lambda_l2);
            const double gain = sc_l + sc_r - st.parent_score;
            if (gain > best_f.gain && gain > min_gain) {
              best_f.gain = gain;
              best_f.left_g = left_stats[1];
              best_f.left_h = lh;
              best_f.right_g = right_stats[1];
              best_f.right_h = rh;
              best_f.left_out = PLConstantLeafOutput(best_f.left_g, lh, lambda_l2);
              best_f.right_out = PLConstantLeafOutput(best_f.right_g, rh, lambda_l2);
              best_f.left_score = sc_l;
              best_f.right_score = sc_r;
              best_f.left_cnt = lc;
              best_f.right_cnt = rc;
              best_f.threshold_bin = static_cast<uint32_t>(b);
              best_f.default_left = default_left;
              best_f.valid = 1u;
            }
          }
        }
      } else {
        // Categorical split: sort non-empty bins by Fisher score all_g / (all_h + cat_smooth).
        std::vector<std::pair<double, uint32_t>> cat_order;
        cat_order.reserve(static_cast<size_t>(num_bins));
        for (int b = 0; b < num_bins; ++b) {
          const double* bs = bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride);
          if (bs[0] > 0.5) {
            const double key = bs[1] / (bs[2] + cat_smooth);
            cat_order.emplace_back(key, static_cast<uint32_t>(b));
          }
        }
        if (cat_order.size() >= 2) {
          std::stable_sort(cat_order.begin(), cat_order.end(),
                           [](const std::pair<double, uint32_t>& a, const std::pair<double, uint32_t>& b) {
                             return a.first < b.first;
                           });
          double left_stats[kPLMaxStats];
          double right_stats[kPLMaxStats];
          std::fill(left_stats, left_stats + stride, 0.0);
          for (size_t k = 0; k + 1 < cat_order.size(); ++k) {
            const uint32_t b = cat_order[k].second;
            AddStats(stride, left_stats,
                     bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride));
            const int32_t lc = static_cast<int32_t>(left_stats[0] + 0.5);
            const int32_t rc = static_cast<int32_t>(total_stats[0] + 0.5) - lc;
            if (lc < min_data || rc < min_data) continue;
            const double lh = left_stats[2];
            const double rh = total_stats[2] - lh;
            if (lh < min_hess || rh < min_hess) continue;
            SubStats(stride, right_stats, total_stats, left_stats);
            const double sc_l = PLComputeLeafScore(dim, left_stats, b_inv_std, linear_lambda, lambda_l2);
            const double sc_r = PLComputeLeafScore(dim, right_stats, b_inv_std, linear_lambda, lambda_l2);
            const double gain = sc_l + sc_r - st.parent_score;
            if (gain > best_f.gain && gain > min_gain) {
              best_f.gain = gain;
              best_f.left_g = left_stats[1];
              best_f.left_h = lh;
              best_f.right_g = right_stats[1];
              best_f.right_h = rh;
              best_f.left_out = PLConstantLeafOutput(best_f.left_g, lh, lambda_l2);
              best_f.right_out = PLConstantLeafOutput(best_f.right_g, rh, lambda_l2);
              best_f.left_score = sc_l;
              best_f.right_score = sc_r;
              best_f.left_cnt = lc;
              best_f.right_cnt = rc;
              best_f.cat_num_left = static_cast<int32_t>(k + 1);
              best_f.default_left = 0u;
              best_f.valid = 1u;
            }
          }
          if (best_f.valid) {
            auto& cp = feat_cats[static_cast<size_t>(fi)];
            cp.num_left = best_f.cat_num_left;
            cp.sorted_bins.reserve(static_cast<size_t>(best_f.cat_num_left));
            for (int k = 0; k < best_f.cat_num_left; ++k) {
              cp.sorted_bins.push_back(cat_order[static_cast<size_t>(k)].second);
            }
          }
        }
      }
      feat_cands[static_cast<size_t>(fi)] = best_f;
    }

    // Deterministic tie-breaking: strictly greater gain, or equal gain with smaller inner_feature.
    int best_fi = -1;
    for (int fi = 0; fi < static_cast<int>(feat_cands.size()); ++fi) {
      const auto& c = feat_cands[static_cast<size_t>(fi)];
      if (!c.valid) continue;
      if (best_fi < 0 || c.gain > st.best.gain ||
          (c.gain == st.best.gain && c.inner_feature < st.best.inner_feature)) {
        st.best = c;
        best_fi = fi;
      }
    }
    if (best_fi >= 0 && st.best.is_categorical) {
      st.best_cat = std::move(feat_cats[static_cast<size_t>(best_fi)]);
    }
  };

  evaluate_leaf(0);

  for (int split = 0; split < max_leaves - 1; ++split) {
    int best_leaf = -1;
    double best_gain = -1e30;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      const auto& c = leaves[static_cast<size_t>(l)].best;
      if (c.valid && c.gain > best_gain) {
        best_gain = c.gain;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !(best_gain > min_gain)) {
      break;
    }

    const LeafNodeState parent = leaves[static_cast<size_t>(best_leaf)];
    const PLSplitCandidate win = parent.best;
    const int inner_f = win.inner_feature;
    const int real_f = train_data->RealFeatureIndex(inner_f);
    const BinMapper* bm = train_data->FeatureBinMapper(inner_f);
    int right_leaf = -1;

    if (!win.is_categorical) {
      const double real_thresh = train_data->RealThreshold(inner_f, win.threshold_bin);
      right_leaf = tree->Split(best_leaf, inner_f, real_f, win.threshold_bin, real_thresh,
                               win.left_out, win.right_out, win.left_cnt, win.right_cnt,
                               win.left_h, win.right_h, static_cast<float>(win.gain),
                               bm->missing_type(), win.default_left != 0);
      data_partition->Split(best_leaf, train_data, inner_f, &win.threshold_bin, 1,
                            win.default_left != 0, right_leaf);
    } else {
      std::vector<uint32_t> cat_bins = parent.best_cat.sorted_bins;
      std::sort(cat_bins.begin(), cat_bins.end());
      std::vector<int> real_cats;
      real_cats.reserve(cat_bins.size());
      for (uint32_t b : cat_bins) {
        real_cats.push_back(static_cast<int>(bm->BinToValue(b)));
      }
      std::sort(real_cats.begin(), real_cats.end());
      const int max_real_cat = real_cats.empty() ? 0 : real_cats.back();
      const int max_bin_cat = cat_bins.empty() ? 0 : static_cast<int>(cat_bins.back());
      std::vector<uint32_t> bitset(static_cast<size_t>(max_real_cat / 32 + 1), 0u);
      for (int v : real_cats) {
        if (v >= 0) Common::InsertBitset(&bitset, v);
      }
      std::vector<uint32_t> bitset_inner(static_cast<size_t>(max_bin_cat / 32 + 1), 0u);
      for (uint32_t b : cat_bins) {
        Common::InsertBitset(&bitset_inner, static_cast<int>(b));
      }
      right_leaf = tree->SplitCategorical(
          best_leaf, inner_f, real_f,
          bitset_inner.data(), static_cast<int>(bitset_inner.size()),
          bitset.data(), static_cast<int>(bitset.size()),
          win.left_out, win.right_out, win.left_cnt, win.right_cnt,
          win.left_h, win.right_h, static_cast<float>(win.gain), bm->missing_type());
      data_partition->Split(best_leaf, train_data, inner_f,
                            bitset_inner.data(), static_cast<int>(bitset_inner.size()),
                            false, right_leaf);
    }

    std::vector<int> child_ancestor;
    BuildBasisForFeature(parent.ancestors, inner_f, !win.is_categorical, max_basis, &child_ancestor);

    leaves[static_cast<size_t>(best_leaf)] = LeafNodeState{
        parent.depth + 1, win.left_g, win.left_h, win.left_score, child_ancestor, PLSplitCandidate{}, CPUCatSplitPayload{}};
    leaves.push_back(LeafNodeState{
        parent.depth + 1, win.right_g, win.right_h, win.right_score, child_ancestor, PLSplitCandidate{}, CPUCatSplitPayload{}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      evaluate_leaf(best_leaf);
      evaluate_leaf(right_leaf);
    }
  }
}

}  // namespace Falcata
