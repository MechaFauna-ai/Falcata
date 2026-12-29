/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The CPU vector-leaf split search with lambda_l1, max_delta_step, path_smooth, extra_trees and monotone constraints. It scans the same
 * candidates under the same gates as vector_leaf_cpu::FindBestSplitForFeature, which stays the search when none of
 * these options is set.
 */
#ifndef FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_REG_HPP_
#define FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_REG_HPP_

#include <Falcata/utils/label_mask.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <utility>
#include <vector>

#include "serial_vector_leaf.hpp"
#include "vector_leaf_reg.hpp"

namespace Falcata {

namespace vector_leaf_cpu {

/*! \brief What the regularized search needs to know about the node, besides its histogram and sums. */
struct RegNode {
  VectorLeafReg reg;
  bool extra_trees = false;
  uint64_t extra_seed_key = 0;
  uint64_t node_key = 0;
  /*! \brief trees grown before this one (random_local_imputation) */
  uint64_t tree_id = 0;
  /*! \brief the node's output for each of the K searched planes (the root's own unsmoothed output at the root) */
  const double* parent_output = nullptr;
  /*! \brief monotone_constraints: the node's output bounds per plane (nullptr without constraints), and the factor of
   *  monotone_penalty on the gain of a split on a constrained feature */
  const VectorLeafBounds* bounds = nullptr;
  double monotone_gain_factor = 1.0;

  /*! \brief target_weights: the factor on each plane's gradients (PrepareSketch), or nullptr for 1 */
  const double* plane_scale = nullptr;

  /*! \brief missing labels: planes K, K + 1, ... of the histogram and of the gradient sums hold Hessians, and
   *  plane_hessian[k] >= 0 is the one of target k (PrepareSketch). nullptr: all targets use the shared Hessian. */
  const int* plane_hessian = nullptr;
  int num_hessian_planes = 0;

  VectorLeafReg PlaneReg(int k) const { return plane_scale == nullptr ? reg : reg.ForPlane(plane_scale[k]); }
  bool HasOwnHessian(int k) const { return plane_hessian != nullptr && plane_hessian[k] >= 0; }
  double PlaneHessian(const double* sums, int K, int k, double shared_hess) const {
    return HasOwnHessian(k) ? sums[K + plane_hessian[k]] : shared_hess;
  }
  bool OneChildUnlabelled(const double* sums, const double* other_sums, int K, int k, double floor) const {
    return HasOwnHessian(k) && (sums[K + plane_hessian[k]] <= floor) != (other_sums[K + plane_hessian[k]] <= floor);
  }
  /*! \brief one target's gain and output in a child with these K + num_hessian_planes sums */
  double PlaneGain(const VectorLeafReg& plane_reg, const double* sums, int K, int k, double shared_hess, double floor,
                   double l2, data_size_t count) const {
    if (!HasOwnHessian(k)) {
      return plane_reg.Gain(sums[k], shared_hess, l2, count, parent_output[k]);
    }
    return plane_reg.GainOrUnlabelled(sums[k], sums[K + plane_hessian[k]], floor, l2, count, parent_output[k]);
  }
  double PlaneOutput(const VectorLeafReg& plane_reg, const double* sums, int K, int k, double shared_hess, double floor,
                     double l2, data_size_t count, double parent) const {
    if (!HasOwnHessian(k)) {
      return plane_reg.Output(sums[k], shared_hess, l2, count, parent);
    }
    return plane_reg.OutputOrUnlabelled(sums[k], sums[K + plane_hessian[k]], floor, l2, count, parent);
  }
};

/*! \brief the direction the monotone constraints give a split on the feature; categorical splits have none */
inline int SplitMonotoneType(const Dataset* train_data, const Config* config, int inner_fidx) {
  const size_t real = static_cast<size_t>(train_data->RealFeatureIndex(inner_fidx));
  return real < config->monotone_constraints.size() &&
    train_data->FeatureBinMapper(inner_fidx)->bin_type() == BinType::NumericalBin ?
      config->monotone_constraints[real] : 0;
}

/*! \brief The search over K targets; an entry of feat_hist is [hess, grad_0, ..., grad_{K-1}, own Hessians...] */
inline void FindBestSplitForFeatureReg(
    const Dataset* train_data,
    const Config* config,
    const RegNode& node,
    int inner_fidx,
    int K,
    const double* feat_hist,
    const double* parent_grad,
    double parent_hess_raw,
    data_size_t num_data,
    VectorSplitCandidate* out,
    double extra_l2,
    double quant_hess_scale = 0.0) {
  out->gain = kMinScore;
  out->inner_feature = inner_fidx;
  out->real_feature = train_data->RealFeatureIndex(inner_fidx);
  const BinMapper* mapper = train_data->FeatureBinMapper(inner_fidx);
  const int num_bin = mapper->num_bin();
  if (num_bin <= 1) {
    return;
  }
  std::vector<VectorLeafReg> regs(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    regs[static_cast<size_t>(k)] = node.PlaneReg(k);
  }
  const int num_planes = K + node.num_hessian_planes;
  const double eps = static_cast<double>(kEpsilon);
  const bool quantized_int_hess = quant_hess_scale > 0.0;
  const double hess_scale = quantized_int_hess ? quant_hess_scale : 1.0;
  const double parent_hess_scaled = parent_hess_raw * hess_scale;
  const double sum_hessians = parent_hess_scaled + 2.0 * eps;
  const double floor = VectorLeafReg::UnlabelledHessian(sum_hessians);
  // With quantized gradients, feat_hist[][0] and parent_hess_raw hold exact integer quantized
  // Hessian sums (matching CUDA), so bin counts are computed from exact integer ratios without
  // float32 dequantization rounding noise at .5 tie-breaking boundaries.
  const double cnt_denom = (parent_hess_scaled > eps) ? parent_hess_scaled : sum_hessians;
  const double cnt_factor_units = quantized_int_hess
      ? (parent_hess_raw > 0.0 ? static_cast<double>(num_data) / parent_hess_raw : 0.0)
      : (static_cast<double>(num_data) / cnt_denom);
  const data_size_t min_data_in_leaf = config->min_data_in_leaf;
  const double min_sum_hessian_in_leaf = config->min_sum_hessian_in_leaf;
  const double lambda_l2 = config->lambda_l2 + extra_l2;
  const double feature_penalty =
      (!config->feature_contri.empty() &&
       static_cast<size_t>(out->real_feature) < config->feature_contri.size())
          ? config->feature_contri[static_cast<size_t>(out->real_feature)]
          : 1.0;
  const bool is_categorical = mapper->bin_type() == BinType::CategoricalBin;
  const int missing_policy = VectorMissingPolicyOf(config->missing_value_policy);

  const auto bin_row = [feat_hist, num_planes](int b) {
    return feat_hist + static_cast<size_t>(b) * static_cast<size_t>(num_planes + 1);
  };
  const auto bin_count = [cnt_factor_units](double h_units) {
    return static_cast<data_size_t>(Common::RoundInt(h_units * cnt_factor_units));
  };
  const auto draw = [&node, out](int n) {
    return vector_leaf_key::Draw(node.extra_seed_key, node.node_key, out->real_feature, n);
  };

  const int monotone_type = node.bounds != nullptr ? SplitMonotoneType(train_data, config, inner_fidx) : 0;
  std::vector<double> parent_gain(static_cast<size_t>(K));
  double min_gain_shift = config->min_gain_to_split;
  for (int k = 0; k < K; ++k) {
    const VectorLeafReg& reg = regs[static_cast<size_t>(k)];
    if (node.HasOwnHessian(k) && parent_grad[K + node.plane_hessian[k]] <= floor) {
      continue;  // no labels in this node
    }
    const double hess = node.HasOwnHessian(k) ? parent_grad[K + node.plane_hessian[k]] : sum_hessians;
    parent_gain[static_cast<size_t>(k)] = is_categorical ?
      reg.CategoricalParentGain(parent_grad[k], hess, lambda_l2, num_data, node.parent_output[k]) :
      reg.Gain(parent_grad[k], hess, lambda_l2, num_data, node.parent_output[k]);
    min_gain_shift += parent_gain[static_cast<size_t>(k)];
  }
  std::vector<double> other_grad(static_cast<size_t>(num_planes));
  // the split's gain summed over the targets, from one side's gradient sums; (h, count) are that side's
  const auto split_gain = [&](const double* side_grad, double side_hess, data_size_t side_count, double other_hess,
                              double l2, bool side_is_left) {
    double gain = 0.0;
    for (int p = 0; p < num_planes; ++p) {
      other_grad[static_cast<size_t>(p)] = parent_grad[p] - side_grad[p];
    }
    if (node.bounds != nullptr) {
      const data_size_t other_count = num_data - side_count;
      const double* left_grad = side_is_left ? side_grad : other_grad.data();
      const double* right_grad = side_is_left ? other_grad.data() : side_grad;
      bool any_free = false;
      for (int k = 0; k < K; ++k) {
        const bool own = node.HasOwnHessian(k);
        gain += regs[static_cast<size_t>(k)].ConstrainedGain(
          left_grad[k], node.PlaneHessian(left_grad, K, k, side_is_left ? side_hess : other_hess),
          side_is_left ? side_count : other_count,
          right_grad[k], node.PlaneHessian(right_grad, K, k, side_is_left ? other_hess : side_hess),
          side_is_left ? other_count : side_count,
          l2, node.parent_output[k], parent_gain[static_cast<size_t>(k)], own ? floor : -1.0, node.bounds[k],
          monotone_type, &any_free);
      }
      return any_free ? gain : kMinScore;
    }
    for (int k = 0; k < K; ++k) {
      const VectorLeafReg& reg = regs[static_cast<size_t>(k)];
      gain += node.PlaneGain(reg, side_grad, K, k, side_hess, floor, l2, side_count) +
              node.PlaneGain(reg, other_grad.data(), K, k, other_hess, floor, l2, num_data - side_count);
    }
    return gain;
  };

  // best candidate so far: the sums of the scanned side (scanned_left tells which child that is)
  double best_gain = min_gain_shift;
  bool found = false;
  bool scanned_left = true;
  double winner_l2 = lambda_l2;
  double best_side_hess = 0.0;   // with eps
  double best_other_hess = 0.0;  // with eps
  double best_side_units = 0.0;
  data_size_t best_side_count = 0;
  std::vector<double> best_grad(static_cast<size_t>(num_planes), 0.0);
  std::vector<double> side_grad(static_cast<size_t>(num_planes), 0.0);
  const auto take = [&](double gain, const double* grad, double side_hess, double other_hess, double side_units,
                        data_size_t count, bool is_left) {
    best_gain = gain;
    found = true;
    scanned_left = is_left;
    best_side_hess = side_hess;
    best_other_hess = other_hess;
    best_side_units = side_units;
    best_side_count = count;
    std::copy(grad, grad + num_planes, best_grad.begin());
  };

  if (is_categorical && num_bin <= config->max_cat_to_onehot) {
    const int rand_bin = node.extra_trees ? 1 + draw(num_bin - 1) : -1;
    int best_bin = -1;
    for (int b = 1; b < num_bin; ++b) {
      if (node.extra_trees && b != rand_bin) {
        continue;
      }
      const double* row = bin_row(b);
      const double hess_units = row[0];
      const double hess = hess_units * hess_scale;
      const data_size_t cnt = bin_count(hess_units);
      const double other_hess = sum_hessians - hess - eps;
      if (cnt < min_data_in_leaf || hess < min_sum_hessian_in_leaf || num_data - cnt < min_data_in_leaf ||
          other_hess < min_sum_hessian_in_leaf) {
        continue;
      }
      const double gain = split_gain(row + 1, hess + eps, cnt, other_hess, lambda_l2, true);
      if (gain > best_gain) {
        take(gain, row + 1, hess + eps, other_hess, hess_units, cnt, true);
        best_bin = b;
      }
    }
    if (found) {
      out->is_one_hot = true;
      out->cat_threshold.assign(1, static_cast<uint32_t>(best_bin));
    }
  } else if (is_categorical && config->cat_random_search > 0) {
    const double l2 = lambda_l2 + config->cat_l2;
    winner_l2 = l2;
    std::vector<int> candidates;
    for (int b = 1; b < num_bin; ++b) {
      const double hess_units = bin_row(b)[0];
      const double hess = hess_units * hess_scale;
      if (bin_count(hess_units) >= config->cat_smooth && hess + config->cat_smooth > 0.0) {
        candidates.push_back(b);
      }
    }
    const int num_candidates = static_cast<int>(candidates.size());
    const int max_size = std::min(config->max_cat_threshold, (num_candidates + 1) / 2);
    const auto subset_of = [&](int trial) {
      return vector_leaf_key::CategorySubset(node.extra_seed_key, node.node_key, out->real_feature, trial,
                                             num_candidates, max_size);
    };
    const data_size_t min_count = std::max(min_data_in_leaf, static_cast<data_size_t>(config->min_data_per_group));
    int best_trial = -1;
    for (int trial = 0; trial < config->cat_random_search && max_size > 0; ++trial) {
      auto subset = subset_of(trial);
      double sum_lh = eps;
      double sum_lh_units = 0.0;
      std::fill(side_grad.begin(), side_grad.end(), 0.0);
      for (int i = 0; !subset.Done(); ++i) {
        if (!subset.Take()) {
          continue;
        }
        const double* row = bin_row(candidates[static_cast<size_t>(i)]);
        sum_lh_units += row[0];
        sum_lh = quantized_int_hess ? (sum_lh_units * hess_scale + eps) : (sum_lh + row[0]);
        for (int p = 0; p < num_planes; ++p) {
          side_grad[static_cast<size_t>(p)] += row[1 + p];
        }
      }
      const data_size_t lc = bin_count(sum_lh_units);
      const double sum_rh = sum_hessians - sum_lh;
      if (lc < min_count || num_data - lc < min_count || sum_lh < min_sum_hessian_in_leaf ||
          sum_rh < min_sum_hessian_in_leaf) {
        continue;
      }
      const double gain = split_gain(side_grad.data(), sum_lh, lc, sum_rh, l2, true);
      if (gain > best_gain) {
        take(gain, side_grad.data(), sum_lh, sum_rh, sum_lh_units, lc, true);
        best_trial = trial;
      }
    }
    if (found) {
      out->is_one_hot = false;
      out->cat_threshold.clear();
      auto subset = subset_of(best_trial);
      for (int i = 0; !subset.Done(); ++i) {
        if (subset.Take()) {
          out->cat_threshold.push_back(static_cast<uint32_t>(candidates[static_cast<size_t>(i)]));
        }
      }
    }
  } else if (is_categorical) {
    // many-vs-many over the bins sorted by the first principal direction of per-category regularized mean gradients
    const double cat_smooth = config->cat_smooth;
    const double l2 = lambda_l2 + config->cat_l2;
    winner_l2 = l2;
    std::vector<std::pair<double, int>> sorted_bins;
    sorted_bins.reserve(static_cast<size_t>(num_bin));
    std::vector<double> bin_vals;
    bin_vals.reserve(static_cast<size_t>(num_bin) * static_cast<size_t>(K));
    for (int b = 1; b < num_bin; ++b) {
      const double* row = bin_row(b);
      const double hess_units = row[0];
      const double hess = hess_units * hess_scale;
      if (bin_count(hess_units) >= cat_smooth && (hess + cat_smooth) > 0.0) {
        const double shared_denom = hess + cat_smooth;
        for (int k = 0; k < K; ++k) {
          if (node.HasOwnHessian(k)) {
            bin_vals.push_back(row[1 + k] / (std::max(row[1 + K + node.plane_hessian[k]], 0.0) + cat_smooth + eps));
          } else {
            bin_vals.push_back(row[1 + k] / shared_denom);
          }
        }
        sorted_bins.emplace_back(0.0, b);
      }
    }
    const int used_bin = static_cast<int>(sorted_bins.size());
    if (used_bin == 0) {
      return;
    }
    ComputeVectorCatSortKeysCPU(bin_vals.data(), used_bin, K, &sorted_bins);
    std::stable_sort(sorted_bins.begin(), sorted_bins.end(),
                     [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                       const bool an = std::isnan(a.first);
                       const bool bn = std::isnan(b.first);
                       return (an || bn) ? (!an && bn) : (a.first < b.first);
                     });
    const int num_thresholds = std::min(used_bin, std::min(config->max_cat_threshold, (used_bin + 1) / 2));
    // as FeatureHistogram: one prefix length for both directions, and never the longest one
    const int rand_index = node.extra_trees ? draw(num_thresholds - 1) : -1;
    const auto sorted_bin = [&sorted_bins, used_bin](int dir, int j) {
      return sorted_bins[static_cast<size_t>(dir == 0 ? j : used_bin - 1 - j)].second;
    };
    int best_dir = 0;
    int best_idx = -1;
    for (int dir = 0; dir < 2; ++dir) {
      double sum_lh = eps;
      double sum_lh_units = 0.0;
      data_size_t last_accepted_lc = 0;
      std::fill(side_grad.begin(), side_grad.end(), 0.0);
      for (int j = 0; j < num_thresholds; ++j) {
        const double* row = bin_row(sorted_bin(dir, j));
        sum_lh_units += row[0];
        sum_lh = quantized_int_hess ? (sum_lh_units * hess_scale + eps) : (sum_lh + row[0]);
        const data_size_t lc = bin_count(sum_lh_units);
        for (int p = 0; p < num_planes; ++p) {
          side_grad[static_cast<size_t>(p)] += row[1 + p];
        }
        if (lc < min_data_in_leaf || sum_lh < min_sum_hessian_in_leaf) {
          continue;
        }
        const data_size_t rc = num_data - lc;
        const double sum_rh = sum_hessians - sum_lh;
        if (rc < min_data_in_leaf || rc < config->min_data_per_group || sum_rh < min_sum_hessian_in_leaf) {
          break;
        }
        if (lc - last_accepted_lc < config->min_data_per_group) {
          continue;
        }
        last_accepted_lc = lc;
        if (node.extra_trees && j != rand_index) {
          continue;
        }
        const double gain = split_gain(side_grad.data(), sum_lh, lc, sum_rh, l2, true);
        if (gain > best_gain) {
          take(gain, side_grad.data(), sum_lh, sum_rh, sum_lh_units, lc, true);
          best_dir = dir;
          best_idx = j;
        }
      }
    }
    if (found) {
      out->is_one_hot = false;
      out->cat_threshold.resize(static_cast<size_t>(best_idx + 1));
      for (int j = 0; j <= best_idx; ++j) {
        out->cat_threshold[static_cast<size_t>(j)] = static_cast<uint32_t>(sorted_bin(best_dir, j));
      }
    }
  } else if (missing_policy != kMissingDefaultDirection && mapper->missing_type() != MissingType::None) {
    if (num_bin <= 2) {
      return;
    }
    const bool nan_missing = mapper->missing_type() == MissingType::NaN;
    const int missing_bin = nan_missing ? num_bin - 1 : static_cast<int>(mapper->GetDefaultBin());
    double imputed_bin = 0.0;
    double observed_hess = 0.0;
    const auto bin_hess = [&bin_row, hess_scale](int b) { return bin_row(b)[0] * hess_scale; };
    if (!ImputedBin(bin_hess, num_bin, missing_bin, missing_policy, config->missing_imputation_seed, node.tree_id,
                    num_data, out->real_feature, config->use_quantized_grad, &imputed_bin, &observed_hess)) {
      return;
    }
    const int num_thresholds = num_bin - (nan_missing ? 2 : 1);
    const int rand_threshold = node.extra_trees ? draw(num_thresholds) : -1;
    const double* missing_row = bin_row(missing_bin);
    std::vector<double> observed(static_cast<size_t>(num_planes), 0.0);
    double left_observed_units = 0.0;
    for (int t = 0; t < num_thresholds; ++t) {
      if (t != missing_bin) {
        const double* row = bin_row(t);
        left_observed_units += row[0];
        for (int p = 0; p < num_planes; ++p) {
          observed[static_cast<size_t>(p)] += row[1 + p];
        }
      }
      const double left_observed = left_observed_units * hess_scale;
      if ((node.extra_trees && t != rand_threshold) || !(left_observed > eps) ||
          !(observed_hess - left_observed > eps)) {
        continue;
      }
      const bool missing_left = static_cast<double>(t) >= imputed_bin;
      const double left_units = missing_left ? (left_observed_units + missing_row[0]) : left_observed_units;
      const double left_hess = left_units * hess_scale + eps;
      const double right_hess = sum_hessians - left_hess;
      const data_size_t left_count = bin_count(left_units);
      if (left_count < min_data_in_leaf || num_data - left_count < min_data_in_leaf ||
          left_hess < min_sum_hessian_in_leaf || right_hess < min_sum_hessian_in_leaf) {
        continue;
      }
      for (int p = 0; p < num_planes; ++p) {
        side_grad[static_cast<size_t>(p)] =
          observed[static_cast<size_t>(p)] + (missing_left ? missing_row[1 + p] : 0.0);
      }
      const double gain = split_gain(side_grad.data(), left_hess, left_count, right_hess, lambda_l2, true);
      if (gain > best_gain) {
        take(gain, side_grad.data(), left_hess, right_hess, left_units, left_count, true);
        out->threshold = static_cast<uint32_t>(t);
        out->default_left = missing_left;
      }
    }
  } else {
    const MissingType missing_type = mapper->missing_type();
    const int default_bin = static_cast<int>(mapper->GetDefaultBin());
    const int rand_threshold = node.extra_trees ? draw(num_bin - 2) : -1;
    // reverse: accumulate the right child from the last bin down (missing values go left); forward: the left child
    const auto scan = [&](bool reverse, bool skip_default_bin, bool skip_nan_bin) {
      double side_hess = eps;
      double side_units = 0.0;
      std::fill(side_grad.begin(), side_grad.end(), 0.0);
      const int begin = reverse ? num_bin - 1 - (skip_nan_bin ? 1 : 0) : 0;
      const int end = reverse ? 0 : num_bin - 1;
      const int step = reverse ? -1 : 1;
      for (int b = begin; b != end; b += step) {
        if (skip_default_bin && b == default_bin) {
          continue;
        }
        const double* row = bin_row(b);
        side_units += row[0];
        side_hess = quantized_int_hess ? (side_units * hess_scale + eps) : (side_hess + row[0]);
        const data_size_t count = bin_count(side_units);
        for (int p = 0; p < num_planes; ++p) {
          side_grad[static_cast<size_t>(p)] += row[1 + p];
        }
        if (count < min_data_in_leaf || side_hess < min_sum_hessian_in_leaf) {
          continue;
        }
        const double other_hess = sum_hessians - side_hess;
        if (num_data - count < min_data_in_leaf || other_hess < min_sum_hessian_in_leaf) {
          break;
        }
        const int threshold = reverse ? b - 1 : b;
        if (node.extra_trees && threshold != rand_threshold) {
          continue;
        }
        const double gain = split_gain(side_grad.data(), side_hess, count, other_hess, lambda_l2, !reverse);
        if (gain > best_gain) {
          take(gain, side_grad.data(), side_hess, other_hess, side_units, count, !reverse);
          out->threshold = static_cast<uint32_t>(threshold);
          out->default_left = reverse;
        }
      }
    };
    if (missing_type == MissingType::None) {
      scan(/*reverse=*/true, /*skip_default_bin=*/false, /*skip_nan_bin=*/false);
    } else if (missing_type == MissingType::Zero) {
      scan(true, true, false);
      scan(false, true, false);
    } else if (num_bin == 2) {
      // one finite bin and the missing one: a single scan from the missing side, which stays right, as in the scalar
      // and the CUDA search
      scan(true, false, false);
      out->default_left = false;
    } else {
      scan(true, false, true);
      scan(false, false, false);
    }
  }
  if (found && (node.reg.max_delta_step > 0.0 || node.bounds != nullptr)) {
    // with all outputs at the cap or at a bound a split changes nothing, and only rounding made its gain positive
    found = false;
    for (int p = 0; p < num_planes; ++p) {
      other_grad[static_cast<size_t>(p)] = parent_grad[p] - best_grad[static_cast<size_t>(p)];
    }
    for (int k = 0; k < K && !found; ++k) {
      const VectorLeafReg& reg = regs[static_cast<size_t>(k)];
      double side_output = node.PlaneOutput(reg, best_grad.data(), K, k, best_side_hess, floor, winner_l2,
                                            best_side_count, node.parent_output[k]);
      double other_output = node.PlaneOutput(reg, other_grad.data(), K, k, best_other_hess, floor, winner_l2,
                                             num_data - best_side_count, node.parent_output[k]);
      if (node.bounds != nullptr) {
        const bool one_unlabelled = node.OneChildUnlabelled(best_grad.data(), other_grad.data(), K, k, floor);
        if (one_unlabelled && monotone_type != 0) {
          continue;  // the child without labels takes its output from the other one
        }
        node.bounds[k].Constrain(monotone_type, node.parent_output[k], scanned_left ? &side_output : &other_output,
                                 scanned_left ? &other_output : &side_output);
      }
      found = OutputsDiffer(side_output, other_output);
    }
  }
  if (!found) {
    return;
  }

  out->gain = (best_gain - min_gain_shift) * feature_penalty;
  if (monotone_type != 0) {
    out->gain *= node.monotone_gain_factor;
  }
  out->is_categorical = is_categorical;
  if (is_categorical) {
    out->default_left = false;
  }
  for (int p = 0; p < num_planes; ++p) {
    other_grad[static_cast<size_t>(p)] = parent_grad[p] - best_grad[static_cast<size_t>(p)];
  }
  const double side_hess = std::max(0.0, best_side_hess - eps);
  const double other_hess = std::max(0.0, best_other_hess - eps);
  const double other_units = std::max(0.0, parent_hess_raw - best_side_units);
  const data_size_t other_count = num_data - best_side_count;
  out->left_sum_hessian = scanned_left ? side_hess : other_hess;
  out->right_sum_hessian = scanned_left ? other_hess : side_hess;
  out->left_sum_hessian_int = scanned_left ? best_side_units : other_units;
  out->right_sum_hessian_int = scanned_left ? other_units : best_side_units;
  out->left_count = scanned_left ? best_side_count : other_count;
  out->right_count = scanned_left ? other_count : best_side_count;
  out->left_sum_grad = scanned_left ? best_grad : other_grad;
  out->right_sum_grad = scanned_left ? std::move(other_grad) : std::move(best_grad);
}

/*! \brief The tree structure VectorLeafSmoothRefit walks, as one int array: order, left children, right children, node
 *  counts (num_leaves - 1 each), the leaf counts (num_leaves), then with monotone constraints the direction of each
 *  node's split (num_leaves - 1). The tree may have been pruned. */
inline std::vector<int> SmoothRefitStructure(const Tree& tree, const std::vector<data_size_t>& leaf_count,
                                             const Dataset* train_data, const Config* config) {
  const int num_leaves = tree.num_leaves();
  const size_t num_nodes = static_cast<size_t>(num_leaves - 1);
  const bool monotone = config->HasMonotoneConstraint();
  std::vector<int> out(num_nodes * (monotone ? 5 : 4) + static_cast<size_t>(num_leaves), 0);
  int* order = out.data();
  int* left = order + num_nodes;
  int* right = left + num_nodes;
  int* node_count = right + num_nodes;
  std::copy_n(leaf_count.begin(), static_cast<size_t>(num_leaves), node_count + num_nodes);
  // parents before children, whatever the node numbering
  size_t size = num_nodes > 0 ? 1 : 0;
  for (size_t i = 0; i < size; ++i) {
    const int n = order[i];
    left[n] = tree.left_child(n);
    right[n] = tree.right_child(n);
    for (const int child : {left[n], right[n]}) {
      if (child >= 0) {
        order[size++] = child;
      }
    }
  }
  if (monotone) {
    int* node_monotone = node_count + num_nodes + num_leaves;
    for (size_t i = 0; i < num_nodes; ++i) {
      node_monotone[order[i]] = SplitMonotoneType(train_data, config, tree.split_feature_inner(order[i]));
    }
  }
  const auto count_of = [&](int child) { return child >= 0 ? node_count[child] : leaf_count[static_cast<size_t>(~child)]; };
  for (size_t i = num_nodes; i-- > 0;) {
    node_count[order[i]] = count_of(left[order[i]]) + count_of(right[order[i]]);
  }
  return out;
}

/*! \brief Whether the refit has to walk the tree instead of treating every leaf on its own */
inline bool UsesRefitWalk(const Config* config) {
  return config->path_smooth > static_cast<double>(kEpsilon) || config->HasMonotoneConstraint();
}

/*! \brief the doubles of MakeSmoothRefit's scratch */
inline size_t SmoothRefitScratchSize(const Config* config, int num_leaves, int num_targets) {
  return static_cast<size_t>(num_leaves - 1) * static_cast<size_t>(num_targets) *
    (config->HasMonotoneConstraint() ? 6 : 4);
}

/*! \brief Fill in what the CPU and the CUDA refit walk share; `structure` is SmoothRefitStructure's array and
 *  `scratch` holds SmoothRefitScratchSize values, both where the walk runs. min_sum_hessian is RefitMinSumHessian's
 *  floor; label_count holds the labelled rows [leaf][target], or is nullptr if none is missing. */
inline VectorLeafSmoothRefit MakeSmoothRefit(const Config* config, int num_leaves, int num_targets, const int* structure,
                                             const double* leaf_sums, const data_size_t* label_count, double* scratch,
                                             double* leaf_output, double min_sum_hessian) {
  const size_t num_nodes = static_cast<size_t>(num_leaves - 1);
  const size_t plane = num_nodes * static_cast<size_t>(num_targets);
  static_assert(sizeof(VectorLeafBounds) == 2 * sizeof(double), "the bounds take two doubles of the scratch");
  const bool monotone = config->HasMonotoneConstraint();
  return VectorLeafSmoothRefit{
      num_leaves, num_targets, structure, structure + num_nodes, structure + 2 * num_nodes, structure + 3 * num_nodes,
      structure + 4 * num_nodes, monotone ? structure + 4 * num_nodes + num_leaves : nullptr, leaf_sums, label_count,
      scratch, scratch + plane, scratch + 2 * plane, scratch + 3 * plane,
      monotone ? reinterpret_cast<VectorLeafBounds*>(scratch + 4 * plane) : nullptr, leaf_output,
      config->lambda_l1, config->lambda_l2, config->max_delta_step, config->path_smooth,
      std::max(min_sum_hessian, static_cast<double>(kEpsilon))};
}

/*! \brief Whether the missing-label mask has a bit per [target][row]. multi_quantile has one label per row, and its leaf
 *  outputs are replaced by quantiles after the refit, so the refit does not look at its mask. */
inline bool HasLabelMaskPerTarget(const Metadata& labels, int num_targets, data_size_t num_data) {
  return labels.label_missing() != nullptr &&
         labels.label_size() == static_cast<size_t>(num_targets) * static_cast<size_t>(num_data);
}

/*! \brief RefitFullVectorLeavesCPU with path_smooth or monotone constraints. label_missing: the missing-label mask of [target][row], or nullptr */
inline void RefitFullVectorLeavesSmoothCPU(
    Tree* tree,
    const Dataset* train_data,
    const DataPartition* data_partition,
    const Config* config,
    const score_t* full_gradients,
    const score_t* full_hessians,
    data_size_t num_data,
    int full_targets,
    double min_sum_hessian,
    const uint32_t* label_missing) {
  const int num_leaves = tree->num_leaves();
  const size_t T = static_cast<size_t>(full_targets);
  std::vector<data_size_t> leaf_count(static_cast<size_t>(num_leaves), 0);
  std::vector<double> leaf_sums(static_cast<size_t>(num_leaves) * T * 2, 0.0);
  std::vector<data_size_t> label_count(label_missing == nullptr ? 0 : static_cast<size_t>(num_leaves) * T, 0);
  const int64_t num_jobs = static_cast<int64_t>(num_leaves) * full_targets;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    data_partition->GetIndexOnLeaf(leaf, &leaf_count[static_cast<size_t>(leaf)]);
  }
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_jobs >= 4 && num_data >= 256)
  for (int64_t job = 0; job < num_jobs; ++job) {
    data_size_t cnt = 0;
    const data_size_t* idx = data_partition->GetIndexOnLeaf(static_cast<int>(job / full_targets), &cnt);
    const size_t offset = static_cast<size_t>(job % full_targets) * static_cast<size_t>(num_data);
    double sum_g = 0.0;
    double sum_h = 0.0;
    for (data_size_t j = 0; j < cnt; ++j) {
      sum_g += static_cast<double>(full_gradients[offset + static_cast<size_t>(idx[j])]);
      sum_h += static_cast<double>(full_hessians[offset + static_cast<size_t>(idx[j])]);
    }
    leaf_sums[static_cast<size_t>(job) * 2] = sum_g;
    leaf_sums[static_cast<size_t>(job) * 2 + 1] = sum_h;
    if (label_missing != nullptr) {
      data_size_t labelled = 0;
      for (data_size_t j = 0; j < cnt; ++j) {
        labelled += IsLabelMissing(label_missing, offset + static_cast<size_t>(idx[j])) ? 0 : 1;
      }
      label_count[static_cast<size_t>(job)] = labelled;
    }
  }
  const std::vector<int> structure = SmoothRefitStructure(*tree, leaf_count, train_data, config);
  std::vector<double> scratch(SmoothRefitScratchSize(config, num_leaves, full_targets), 0.0);
  std::vector<double> outputs(static_cast<size_t>(num_leaves) * T, 0.0);
  const VectorLeafSmoothRefit refit = MakeSmoothRefit(config, num_leaves, full_targets, structure.data(),
                                                      leaf_sums.data(), label_missing == nullptr ? nullptr : label_count.data(),
                                                      scratch.data(), outputs.data(), min_sum_hessian);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (outputs.size() >= 4096)
  for (int t = 0; t < full_targets; ++t) {
    refit.RunTarget(t);
  }
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int t = 0; t < full_targets; ++t) {
      tree->SetLeafOutput(leaf, t, outputs[static_cast<size_t>(leaf) * T + static_cast<size_t>(t)]);
    }
  }
}

}  // namespace vector_leaf_cpu

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_REG_HPP_
