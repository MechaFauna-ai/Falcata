/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_ERA_VECTOR_SPLIT_HPP_
#define FALCATA_SRC_TREELEARNER_ERA_VECTOR_SPLIT_HPP_

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/era_split_math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "vector_leaf_reg.hpp"

namespace Falcata {

/*!
 * \brief Input of a vector-leaf split search: ``num_planes`` column-major planes, the first ``num_targets`` of them
 *        gradients and the rest Hessians of single targets
 */
struct EraGradientPlanes {
  const score_t* gradients = nullptr;
  const score_t* hessians = nullptr;  // shared by the targets: row counts and gates, and targets without their own
  int num_planes = 1;
  size_t stride = 0;
  int num_targets = 1;
  const std::vector<int>* own_hessian = nullptr;  // per target num_targets + its Hessian plane, or -1; empty: all -1

  // with missing labels: the shared Hessians before quantization; a row counts if its one is not 0. nullptr: all count
  const score_t* row_hessians = nullptr;

  int hessian_plane(int target) const {
    return own_hessian->empty() ? -1 : (*own_hessian)[static_cast<size_t>(target)];
  }
};

/*!
 * \brief Primary and secondary score of a split from its per-era gains
 * \param egain_norm Per-era gain / per-era Hessian sum, read where ``era_act`` is set
 * \param agreement Directional agreement in (0, 1]; the directional modes reject a split without any
 * \return false if the split is rejected
 */
inline bool EraSplitScores(EraSplitMode mode, double beta, double directional_power,
                           const std::vector<double>& egain_norm, const std::vector<uint8_t>& era_act,
                           int act_cnt, double sum_gnorm, double node_h, double pool_gain, double agreement,
                           double* primary_score, double* secondary_score) {
  const double mean_gnorm = sum_gnorm / static_cast<double>(act_cnt);
  const double mean_era_gain = mean_gnorm * node_h;
  if (mode == EraSplitMode::kMean) {
    *primary_score = mean_era_gain;
    *secondary_score = pool_gain;
  } else if (mode == EraSplitMode::kBoltzmann) {
    if (mean_gnorm > 0.0) {
      const double scale = mean_gnorm;
      double max_u = -std::numeric_limits<double>::infinity();
      for (size_t e = 0; e < era_act.size(); ++e) {
        if (era_act[e]) {
          const double u = beta * (egain_norm[e] / scale);
          if (u > max_u) max_u = u;
        }
      }
      double sum_w = 0.0;
      double sum_wg = 0.0;
      for (size_t e = 0; e < era_act.size(); ++e) {
        if (era_act[e]) {
          const double u = beta * (egain_norm[e] / scale);
          const double w = std::exp(u - max_u);
          sum_w += w;
          sum_wg += w * egain_norm[e];
        }
      }
      *primary_score = (sum_w > 0.0) ? ((sum_wg / sum_w) * node_h) : mean_era_gain;
    } else {
      *primary_score = 0.0;
    }
    *secondary_score = pool_gain;
  } else {
    if (!(agreement > 0.0)) {
      return false;
    }
    if (mode == EraSplitMode::kDirectional) {
      *primary_score = agreement;
      *secondary_score = mean_era_gain;
    } else {
      *primary_score = mean_era_gain * std::pow(agreement, directional_power);
      *secondary_score = agreement;
    }
  }
  return std::isfinite(*primary_score);
}

/*!
 * \brief Best era-aware split of one numerical feature for a vector leaf. The gain of an era, and of all rows pooled,
 *        is the sum over the targets. An era counts for a target if both children have labels of it there.
 */
inline EraSplitCandidate FindEraVectorSplit(const Config* config, EraSplitMode mode, const BinMapper* bin_mapper,
                                            BinIterator* bins, int inner_feature, const data_size_t* rows,
                                            data_size_t num_rows, const std::vector<uint16_t>& era_bucket,
                                            int num_buckets, const EraGradientPlanes& planes, double l2) {
  const int num_bin = bin_mapper->num_bin();
  const size_t eras = static_cast<size_t>(num_buckets);
  const size_t width = static_cast<size_t>(planes.num_planes);
  const size_t targets = static_cast<size_t>(planes.num_targets);
  const MissingType missing_type = bin_mapper->missing_type();
  const int skip_bin = (missing_type == MissingType::None)
                           ? -1
                           : ((missing_type == MissingType::NaN) ? (num_bin - 1)
                                                                 : static_cast<int>(bin_mapper->GetDefaultBin()));

  // per (bin, era): num_planes sums, the shared Hessian sum and the row count
  const size_t cells = static_cast<size_t>(num_bin) * eras;
  std::vector<double> hist_g(cells * width, 0.0);
  std::vector<double> hist_h(cells, 0.0);
  std::vector<data_size_t> hist_c(cells, 0);
  for (data_size_t i = 0; i < num_rows; ++i) {
    const size_t row = static_cast<size_t>(rows[i]);
    const size_t cell = static_cast<size_t>(bins->Get(rows[i])) * eras + era_bucket[row];
    double* cell_g = hist_g.data() + cell * width;
    for (size_t k = 0; k < width; ++k) {
      cell_g[k] += static_cast<double>(planes.gradients[k * planes.stride + row]);
    }
    hist_h[cell] += static_cast<double>(planes.hessians[row]);
    hist_c[cell] += (planes.row_hessians == nullptr || planes.row_hessians[row] != 0.0f) ? 1 : 0;
  }

  std::vector<double> total_g(eras * width, 0.0);
  std::vector<double> total_h(eras, 0.0);
  std::vector<data_size_t> total_c(eras, 0);
  const auto add_bin = [&](int bin, std::vector<double>* sum_g, std::vector<double>* sum_h,
                           std::vector<data_size_t>* sum_c) {
    const size_t base = static_cast<size_t>(bin) * eras;
    for (size_t i = 0; i < eras * width; ++i) {
      (*sum_g)[i] += hist_g[base * width + i];
    }
    for (size_t e = 0; e < eras; ++e) {
      (*sum_h)[e] += hist_h[base + e];
      (*sum_c)[e] += hist_c[base + e];
    }
  };
  for (int b = 0; b < num_bin; ++b) {
    add_bin(b, &total_g, &total_h, &total_c);
  }
  std::vector<double> node_g(width, 0.0);
  double node_h = 0.0;
  data_size_t node_c = 0;
  for (size_t e = 0; e < eras; ++e) {
    for (size_t k = 0; k < width; ++k) {
      node_g[k] += total_g[e * width + k];
    }
    node_h += total_h[e];
    node_c += total_c[e];
  }
  const double unlabelled = VectorLeafReg::UnlabelledHessian(node_h);
  // Hessian sum of target k, given the sums of all planes and of the shared Hessian
  const auto hessian_of = [&](const double* plane_sums, double shared, size_t k) {
    const int plane = planes.hessian_plane(static_cast<int>(k));
    return plane < 0 ? shared : plane_sums[plane];
  };

  std::vector<double> left_g(eras * width);
  std::vector<double> left_h(eras);
  std::vector<data_size_t> left_c(eras);
  std::vector<double> pool_left_g(width);
  std::vector<int> sum_dir(targets);
  std::vector<int> target_eras(targets);
  std::vector<double> min_gap(targets);
  std::vector<double> target_gain(targets);
  std::vector<double> egain_norm(eras);
  std::vector<uint8_t> era_act(eras);
  EraSplitCandidate best;
  for (int sweep = 0; sweep < ((missing_type == MissingType::None) ? 1 : 2); ++sweep) {
    const bool default_left = (sweep == 0);
    std::fill(left_g.begin(), left_g.end(), 0.0);
    std::fill(left_h.begin(), left_h.end(), 0.0);
    std::fill(left_c.begin(), left_c.end(), 0);
    if (default_left && skip_bin >= 0 && skip_bin < num_bin) {
      add_bin(skip_bin, &left_g, &left_h, &left_c);
    }
    for (int b = 0; b <= num_bin - 2; ++b) {
      if (b != skip_bin) {
        add_bin(b, &left_g, &left_h, &left_c);
      }
      std::fill(pool_left_g.begin(), pool_left_g.end(), 0.0);
      double pool_left_h = 0.0;
      data_size_t pool_left_c = 0;
      for (size_t e = 0; e < eras; ++e) {
        for (size_t k = 0; k < width; ++k) {
          pool_left_g[k] += left_g[e * width + k];
        }
        pool_left_h += left_h[e];
        pool_left_c += left_c[e];
      }
      const double pool_right_h = node_h - pool_left_h;
      const data_size_t pool_right_c = node_c - pool_left_c;
      if (pool_left_c < config->min_data_in_leaf || pool_right_c < config->min_data_in_leaf ||
          pool_left_h < config->min_sum_hessian_in_leaf || pool_right_h < config->min_sum_hessian_in_leaf) {
        continue;
      }
      double pool_gain = 0.0;
      for (size_t k = 0; k < targets; ++k) {
        const double gl = pool_left_g[k];
        const double gr = node_g[k] - gl;
        const double hl = hessian_of(pool_left_g.data(), pool_left_h, k);
        const double hr = hessian_of(node_g.data(), node_h, k) - hl;
        target_gain[k] = EraTargetGain(gl, hl, gr, hr, l2, unlabelled);
        min_gap[k] = EraPlaneMinGap(gl, hl, gr, hr, l2);
        pool_gain += target_gain[k];
      }
      if (!(pool_gain > config->min_gain_to_split) || !(pool_gain > 0.0)) {
        continue;
      }

      int act_cnt = 0;
      double sum_gnorm = 0.0;
      std::fill(sum_dir.begin(), sum_dir.end(), 0);
      std::fill(target_eras.begin(), target_eras.end(), 0);
      for (size_t e = 0; e < eras; ++e) {
        const double right_h = total_h[e] - left_h[e];
        const data_size_t right_c = total_c[e] - left_c[e];
        const bool active = left_c[e] > 0 && right_c > 0 && left_h[e] > static_cast<double>(kEpsilon) &&
                            right_h > static_cast<double>(kEpsilon);
        era_act[e] = active ? 1u : 0u;
        egain_norm[e] = 0.0;
        if (!active) {
          continue;
        }
        double gain = 0.0;
        const double* era_left = left_g.data() + e * width;
        const double* era_total = total_g.data() + e * width;
        for (size_t k = 0; k < targets; ++k) {
          const double gl = era_left[k];
          const double gr = era_total[k] - gl;
          const double hl = hessian_of(era_left, left_h[e], k);
          const double hr = hessian_of(era_total, total_h[e], k) - hl;
          if (hl > unlabelled && hr > unlabelled) {
            gain += EraTargetGain(gl, hl, gr, hr, l2, unlabelled);
            sum_dir[k] += EraPlaneDirection(gl, hl, gr, hr, l2, min_gap[k]);
            ++target_eras[k];
          }
        }
        gain = std::max(0.0, gain);
        egain_norm[e] = gain / std::max(total_h[e], static_cast<double>(kEpsilon));
        sum_gnorm += egain_norm[e];
        ++act_cnt;
      }
      if (act_cnt < config->era_split_min_eras) {
        continue;
      }
      EraPlaneAgreement agreement;
      for (size_t k = 0; k < targets; ++k) {
        const double hl = hessian_of(pool_left_g.data(), pool_left_h, k);
        const double hr = hessian_of(node_g.data(), node_h, k) - hl;
        agreement.Add(target_gain[k], EraPlaneDirection(pool_left_g[k], hl, node_g[k] - pool_left_g[k], hr, l2, 0.0),
                      sum_dir[k], std::max(target_eras[k], config->era_split_min_eras));
      }

      EraSplitCandidate cand;
      if (!EraSplitScores(mode, config->era_split_beta, config->era_split_directional_power, egain_norm, era_act,
                          act_cnt, sum_gnorm, node_h, pool_gain, agreement.Value(),
                          &cand.primary_score, &cand.secondary_score)) {
        continue;
      }
      // the leaf values come from the refit over every target, so the candidate carries no gradients or outputs
      cand.pooled_gain = pool_gain - config->min_gain_to_split;
      cand.left_h = pool_left_h;
      cand.right_h = pool_right_h;
      cand.left_count = pool_left_c;
      cand.right_count = pool_right_c;
      cand.inner_feature = inner_feature;
      cand.threshold_bin = static_cast<uint32_t>(b);
      cand.default_left = default_left ? 1 : 0;
      cand.valid = 1;
      if (EraSplitIsBetter(cand, best)) {
        best = cand;
      }
    }
  }
  return best;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_ERA_VECTOR_SPLIT_HPP_
