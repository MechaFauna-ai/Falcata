/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The CPU grower of oblivious (symmetric) multi-target vector-leaf trees. CUDAObliviousVectorTrainer is its CUDA twin.
 */
#include "serial_vector_leaf_oblivious.hpp"

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "col_sampler.hpp"
#include "data_partition.hpp"
#include "vector_leaf_cat_sort.hpp"
#include "vector_leaf_histogram.hpp"
#include "vector_leaf_oblivious.hpp"
#include "vector_leaf_reg.hpp"

namespace Falcata {

namespace vector_leaf_cpu {

namespace {

/*! \brief What the search of a level needs besides the nodes and their histograms */
struct ObliviousVectorSearch {
  const Config* config;
  ObliviousPlaneRegs regs;
  double lambda_l2;  // with the quantized hessian ridge
  uint64_t tree_index;
  int depth;
};

/*!
 * \brief Best level split of one feature; `best` is replaced if this feature has a better one.
 * \param hists each node's histogram of the feature: [bin][hessian, gradient of plane 0, 1, ...]; unused for empty nodes
 * \param counts each node's exact row count per bin; unused for empty nodes
 */
void FindBestObliviousVectorSplit(const ObliviousVectorSearch& search, const Dataset* train_data, int feature,
                                  const ObliviousVectorLevel& level, const std::vector<const double*>& hists,
                                  const std::vector<const data_size_t*>& counts, double gain_weight,
                                  ObliviousVectorSplit* best) {
  const Config* config = search.config;
  const BinMapper* mapper = train_data->FeatureBinMapper(feature);
  const int num_bin = mapper->num_bin();
  const int K = level.num_planes;
  const int num_nodes = level.num_nodes;
  if (num_bin <= 1) {
    return;
  }
  ObliviousVectorSplit found;
  found.inner_feature = feature;
  found.real_feature = train_data->RealFeatureIndex(feature);
  const data_size_t min_data = config->min_data_in_leaf;
  const double min_hess = config->min_sum_hessian_in_leaf;
  const auto offer = [&](double gain) {
    if (!(gain > config->min_gain_to_split)) {
      return false;
    }
    found.gain = gain * gain_weight;
    return found.IsBetterThan(*best);
  };
  const auto row_of = [&hists, K](int u, int b) {
    return hists[static_cast<size_t>(u)] + static_cast<size_t>(b) * static_cast<size_t>(K + 1);
  };
  const auto bin_count = [&counts](int u, int b) {
    return counts[static_cast<size_t>(u)][static_cast<size_t>(b)];
  };
  std::vector<double> left(static_cast<size_t>(K));
  // one node's gain change for a given left side; *moves tells whether the outputs of its children differ
  const auto node_gain = [&](int u, double left_hess, data_size_t left_count, double l2, bool* moves) {
    return ObliviousNodeGain(search.regs, K, left.data(), level.grad(u), level.out(u), left_hess,
                             level.sum_hess[static_cast<size_t>(u)] - left_hess, l2, left_count,
                             level.count[static_cast<size_t>(u)] - left_count, level.gain[static_cast<size_t>(u)],
                             moves);
  };

  if (mapper->bin_type() != BinType::CategoricalBin) {
    const ObliviousNumericalScan scan(num_bin, mapper->missing_type() == MissingType::Zero,
                                      mapper->missing_type() == MissingType::NaN, mapper->GetDefaultBin());
    const int drawn = config->extra_trees ?
        ObliviousExtraThreshold(config->extra_seed, search.tree_index, search.depth, found.real_feature, num_bin) : -1;
    std::vector<double> gains(static_cast<size_t>(num_bin));
    std::vector<uint8_t> state(static_cast<size_t>(num_bin));
    for (int direction = 0; direction < scan.num_directions; ++direction) {
      const bool default_left = scan.DefaultLeft(direction);
      const int last = scan.LastThreshold(default_left);
      std::fill(gains.begin(), gains.end(), 0.0);
      std::fill(state.begin(), state.end(), static_cast<uint8_t>(0));
      for (int u = 0; u < num_nodes; ++u) {
        const data_size_t count = level.count[static_cast<size_t>(u)];
        if (count <= 0) {
          continue;
        }
        std::fill(left.begin(), left.end(), 0.0);
        double left_hess = 0.0;
        data_size_t left_count = 0;
        const auto add = [&](int b) {
          const double* row = row_of(u, b);
          left_hess += row[0];
          left_count += bin_count(u, b);
          for (int k = 0; k < K; ++k) {
            left[static_cast<size_t>(k)] += row[1 + k];
          }
        };
        const int missing_bin = scan.MissingBin(default_left);
        if (missing_bin >= 0) {
          add(missing_bin);
        }
        for (int t = 0; t <= last; ++t) {
          if (!scan.IsZeroBin(t)) {
            add(t);
          }
          if ((drawn >= 0 && t != drawn) || !scan.IsThreshold(t, default_left)) {
            continue;
          }
          const data_size_t right_count = count - left_count;
          if (left_count <= 0 || right_count <= 0) {
            continue;  // the node stays whole
          }
          if (left_count < min_data || right_count < min_data || left_hess < min_hess ||
              level.sum_hess[static_cast<size_t>(u)] - left_hess < min_hess) {
            state[static_cast<size_t>(t)] |= kObliviousInvalid;
            continue;
          }
          bool moves = false;
          gains[static_cast<size_t>(t)] += node_gain(u, left_hess, left_count, search.lambda_l2, &moves);
          state[static_cast<size_t>(t)] |= moves ? (kObliviousValid | kObliviousMoves) : kObliviousValid;
        }
      }
      for (int t = 0; t <= last; ++t) {
        if (state[static_cast<size_t>(t)] != (kObliviousValid | kObliviousMoves)) {
          continue;
        }
        // within a feature the first of equal gains wins
        const double gain = gains[static_cast<size_t>(t)];
        if (best->inner_feature == feature && !(gain * gain_weight > best->gain)) {
          continue;
        }
        if (offer(gain)) {
          found.threshold = static_cast<uint32_t>(t);
          found.default_left = default_left;
          *best = found;
        }
      }
    }
    return;
  }

  // Categorical: bin 0 holds unknown and missing categories and always goes right. A category set is scored on every
  // node; the many-vs-many order comes from the level's totals (ComputeVectorCatSortKeysCPU).
  found.is_categorical = true;
  found.default_left = false;
  bool has_other = false;
  std::vector<double> total_grad(static_cast<size_t>(num_bin) * static_cast<size_t>(K), 0.0);  // [bin][plane]
  std::vector<double> total_hess(static_cast<size_t>(num_bin), 0.0);
  std::vector<data_size_t> total_count(static_cast<size_t>(num_bin), 0);
  std::vector<int> cats;
  for (int b = 0; b < num_bin; ++b) {
    for (int u = 0; u < num_nodes; ++u) {
      if (level.count[static_cast<size_t>(u)] <= 0) {
        continue;
      }
      const double* row = row_of(u, b);
      total_hess[static_cast<size_t>(b)] += row[0];
      total_count[static_cast<size_t>(b)] += bin_count(u, b);
      for (int k = 0; k < K; ++k) {
        total_grad[static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(k)] += row[1 + k];
      }
    }
    if (total_count[static_cast<size_t>(b)] > 0) {
      if (b == 0) {
        has_other = true;
      } else {
        cats.push_back(b);
      }
    }
  }
  const int num_cats = static_cast<int>(cats.size());
  if (num_cats == 0 || (!has_other && num_cats < 2)) {
    return;
  }
  const bool one_hot = num_cats <= config->max_cat_to_onehot;
  const double l2 = search.lambda_l2 + (one_hot ? 0.0 : config->cat_l2);
  const data_size_t min_side = one_hot ? min_data : std::max<data_size_t>(min_data, config->min_data_per_group);
  found.use_cat_l2 = !one_hot;
  const auto score = [&](const std::vector<uint32_t>& bins) {
    if (!has_other && static_cast<int>(bins.size()) >= num_cats) {
      return;
    }
    double gain = 0.0;
    bool any_valid = false;
    bool any_moves = false;
    for (int u = 0; u < num_nodes; ++u) {
      const data_size_t count = level.count[static_cast<size_t>(u)];
      if (count <= 0) {
        continue;
      }
      std::fill(left.begin(), left.end(), 0.0);
      double left_hess = 0.0;
      data_size_t left_count = 0;
      for (const uint32_t b : bins) {
        const double* row = row_of(u, static_cast<int>(b));
        left_hess += row[0];
        left_count += bin_count(u, static_cast<int>(b));
        for (int k = 0; k < K; ++k) {
          left[static_cast<size_t>(k)] += row[1 + k];
        }
      }
      const data_size_t right_count = count - left_count;
      if (left_count <= 0 || right_count <= 0) {
        continue;
      }
      if (left_count < min_side || right_count < min_side || left_hess < min_hess ||
          level.sum_hess[static_cast<size_t>(u)] - left_hess < min_hess) {
        return;
      }
      bool moves = false;
      gain += node_gain(u, left_hess, left_count, l2, &moves);
      any_valid = true;
      any_moves |= moves;
    }
    if (!any_valid || !any_moves || (best->inner_feature == feature && !(gain * gain_weight > best->gain))) {
      return;
    }
    if (offer(gain)) {
      found.cat_bins = bins;
      *best = found;
    }
  };
  if (one_hot) {
    for (const int b : cats) {
      score({static_cast<uint32_t>(b)});
    }
    return;
  }
  // each category's gradient per hessian of every plane (may be non-finite if denom is subnormal/tiny)
  std::vector<double> ratios;
  ratios.reserve(static_cast<size_t>(num_cats) * static_cast<size_t>(K));
  std::vector<std::pair<double, int>> sorted_cats;
  sorted_cats.reserve(static_cast<size_t>(num_cats));
  for (const int b : cats) {
    const double denom = total_hess[static_cast<size_t>(b)] + config->cat_smooth;
    for (int k = 0; k < K; ++k) {
      const double grad = total_grad[static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      ratios.push_back(denom > 0.0 ? grad / denom : 0.0);
    }
    sorted_cats.emplace_back(0.0, b);
  }
  ComputeVectorCatSortKeysCPU(ratios.data(), num_cats, K, &sorted_cats);
  // Strict weak ordering even with NaN keys (non-finite category ratios sort after finite ones, ties by bin).
  std::sort(sorted_cats.begin(), sorted_cats.end(), VectorCatSortKeyLess);
  for (int i = 0; i < num_cats; ++i) {
    cats[static_cast<size_t>(i)] = sorted_cats[static_cast<size_t>(i)].second;
  }
  const int max_size = std::min(has_other ? num_cats : num_cats - 1, config->max_cat_threshold);
  for (int direction = 0; direction < 2; ++direction) {
    std::vector<uint32_t> bins;
    data_size_t group = 0;
    for (int j = 0; j < max_size; ++j) {
      const int b = cats[static_cast<size_t>(direction == 0 ? j : num_cats - 1 - j)];
      bins.push_back(static_cast<uint32_t>(b));
      group += total_count[static_cast<size_t>(b)];
      if (group >= config->min_data_per_group) {
        group = 0;
        score(bins);
      }
    }
  }
}

/*! \brief Split every leaf of `leaves` by `split` in the tree and set `leaves` to the next level's.
 *  `parent` and `children` are the two levels; set_outputs: the tree's leaves take the children's outputs. */
void ApplyObliviousVectorSplit(const Dataset* train_data, const ObliviousVectorSplit& split,
                                      const ObliviousPlaneRegs& regs, double split_l2, bool set_outputs,
                                      const ObliviousVectorLevel& parent, const ObliviousVectorLevel& children,
                                      Tree* tree, std::vector<int>* leaves) {
  const ObliviousSplitPayload payload(train_data, split);
  std::vector<int> next;
  next.reserve(leaves->size() * 2);
  for (int u = 0; u < parent.num_nodes; ++u) {
    const int leaf = (*leaves)[static_cast<size_t>(u)];
    const double* left_out = children.out(2 * u);
    const double* right_out = children.out(2 * u + 1);
    const size_t l = static_cast<size_t>(2 * u);
    const size_t r = l + 1;
    const float gain = static_cast<float>(ObliviousAppliedGain(regs, split_l2, parent, children, u));
    int right_leaf = 0;
    if (split.is_categorical) {
      right_leaf = tree->SplitCategorical(
          leaf, split.inner_feature, split.real_feature, payload.inner_bits.data(),
          static_cast<int>(payload.inner_bits.size()), payload.real_bits.data(),
          static_cast<int>(payload.real_bits.size()), left_out[0], right_out[0], children.count[l], children.count[r],
          children.sum_hess[l], children.sum_hess[r], gain, payload.missing_type);
    } else {
      right_leaf = tree->Split(
          leaf, split.inner_feature, split.real_feature, split.threshold, payload.threshold, left_out[0], right_out[0],
          children.count[l], children.count[r], children.sum_hess[l], children.sum_hess[r], gain, payload.missing_type,
          split.default_left);
    }
    if (set_outputs) {
      for (int k = 0; k < parent.num_planes; ++k) {
        tree->SetLeafOutput(leaf, k, left_out[k]);
        tree->SetLeafOutput(right_leaf, k, right_out[k]);
      }
    }
    next.push_back(leaf);
    next.push_back(right_leaf);
  }
  leaves->swap(next);
}

}  // namespace

void GrowObliviousVectorTree(const ObliviousVectorInput& in, const Dataset* train_data, const Config* config,
                             ColSampler* col_sampler, DataPartition* partition, VectorHistogramBuilder* builder,
                             const std::vector<double>& root_grad, double root_hess, data_size_t root_count,
                             Tree* tree) {
  const int K = in.num_planes;
  const int num_features = static_cast<int>(in.features->size());
  const size_t stride = static_cast<size_t>(train_data->num_data());
  const int num_threads = in.num_threads;
  ObliviousVectorLevel level;
  level.Resize(1, K);
  level.count[0] = root_count;
  level.sum_hess[0] = root_hess;
  std::copy(root_grad.begin(), root_grad.end(), level.sum_grad.begin());
  // nothing smooths the root, and its output does not see the quantized hessian ridge
  SetObliviousNodeValues(in.regs.Unsmoothed(), config->lambda_l2, in.lambda_l2,
                         std::vector<double>(static_cast<size_t>(K), 0.0), &level);

  std::vector<int> leaves = {0};
  std::vector<std::vector<double>> hists(1);  // per node of the level; empty for a node without rows
  std::vector<std::vector<data_size_t>> bin_counts(1);  // exact row count per bin for each node
  const auto build = [&](int leaf, std::vector<double>* hist, std::vector<data_size_t>* counts) {
    data_size_t count = 0;
    const data_size_t* rows = partition->GetIndexOnLeaf(leaf, &count);
    builder->Build(rows, count, in.hess, in.grad, stride, hist, counts);
  };
  uint64_t level_key = in.root_key;
  std::vector<int8_t> mask;

  for (int depth = 0; depth < config->max_depth; ++depth) {
    if (std::none_of(level.count.begin(), level.count.end(), [config](data_size_t count) {
          return static_cast<int64_t>(count) >= 2 * static_cast<int64_t>(config->min_data_in_leaf);
        })) {
      break;
    }
    if (depth == 0) {
      build(0, &hists[0], &bin_counts[0]);
    }
    SampleObliviousLevelFeatures(config, col_sampler, tree, leaves[0], level_key, train_data->num_features(), &mask);
    level_key = vector_leaf_key::Left(level_key);

    const ObliviousVectorSearch search{config, in.regs, in.lambda_l2, in.tree_index, depth};
    std::vector<ObliviousVectorSplit> thread_best(static_cast<size_t>(num_threads));
    OMP_INIT_EX();
#pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1) if (num_features > 1)
    for (int i = 0; i < num_features; ++i) {
      OMP_LOOP_EX_BEGIN();
      const int feature = (*in.features)[static_cast<size_t>(i)];
      if (mask[static_cast<size_t>(feature)] != 0) {
        const size_t bin_offset = (*in.bin_offsets)[static_cast<size_t>(i)];
        const size_t offset = bin_offset * static_cast<size_t>(K + 1);
        std::vector<const double*> feature_hists(hists.size(), nullptr);
        std::vector<const data_size_t*> feature_counts(bin_counts.size(), nullptr);
        for (size_t u = 0; u < hists.size(); ++u) {
          feature_hists[u] = hists[u].empty() ? nullptr : hists[u].data() + offset;
          feature_counts[u] = bin_counts[u].empty() ? nullptr : bin_counts[u].data() + bin_offset;
        }
        FindBestObliviousVectorSplit(search, train_data, feature, level, feature_hists, feature_counts,
                                     col_sampler->feature_group_gain_weight(feature),
                                     &thread_best[static_cast<size_t>(omp_get_thread_num())]);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    ObliviousVectorSplit best;
    for (auto& candidate : thread_best) {
      if (candidate.IsBetterThan(best)) {
        best = std::move(candidate);
      }
    }
    if (best.inner_feature < 0) {
      break;
    }

    // partition the rows of every leaf and sum the children exactly
    ObliviousVectorLevel children;
    children.Resize(level.num_nodes * 2, K);
    std::vector<int> child_leaves(static_cast<size_t>(level.num_nodes) * 2);
    std::vector<uint32_t> bits = best.is_categorical ?
        Common::ConstructBitset(best.cat_bins.data(), static_cast<int>(best.cat_bins.size())) :
        std::vector<uint32_t>(1, best.threshold);
    for (int u = 0; u < level.num_nodes; ++u) {
      const int leaf = leaves[static_cast<size_t>(u)];
      const int right_leaf = tree->num_leaves() + u;
      if (level.count[static_cast<size_t>(u)] == 0) {
        partition->SplitEmpty(leaf, right_leaf);
      } else {
        partition->Split(leaf, train_data, best.inner_feature, bits.data(), static_cast<int>(bits.size()),
                         best.default_left, right_leaf);
      }
      child_leaves[static_cast<size_t>(2 * u)] = leaf;
      child_leaves[static_cast<size_t>(2 * u + 1)] = right_leaf;
      children.count[static_cast<size_t>(2 * u)] = partition->leaf_count(leaf);
      children.count[static_cast<size_t>(2 * u + 1)] = partition->leaf_count(right_leaf);
    }
    const int num_sums = children.num_nodes * (K + 1);
#pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1) if (root_count >= 1024)
    for (int i = 0; i < num_sums; ++i) {
      // one thread sums a node's plane in row order, so the sums do not depend on the number of threads
      const int node = i / (K + 1);
      const int plane = i % (K + 1) - 1;
      const score_t* values = plane < 0 ? in.hess : in.grad + static_cast<size_t>(plane) * stride;
      data_size_t count = 0;
      const data_size_t* rows = partition->GetIndexOnLeaf(child_leaves[static_cast<size_t>(node)], &count);
      double sum = 0.0;
      for (data_size_t j = 0; j < count; ++j) {
        sum += static_cast<double>(values[rows[j]]);
      }
      (plane < 0 ? children.sum_hess[static_cast<size_t>(node)] :
                   children.sum_grad[static_cast<size_t>(node) * static_cast<size_t>(K) + static_cast<size_t>(plane)]) = sum;
    }
    // many-vs-many category sets add cat_l2 to the split's gain and outputs, as in leaf-wise trees
    const double split_l2 = in.lambda_l2 + (best.use_cat_l2 ? config->cat_l2 : 0.0);
    SetObliviousNodeValues(in.regs, split_l2, in.lambda_l2, ObliviousParentOutputs(level), &children);
    ApplyObliviousVectorSplit(train_data, best, in.regs, split_l2, in.set_outputs, level, children, tree, &leaves);

    // histograms of the next level: build the smaller child, subtract for the larger one
    std::vector<std::vector<double>> next_hists(static_cast<size_t>(children.num_nodes));
    std::vector<std::vector<data_size_t>> next_counts(static_cast<size_t>(children.num_nodes));
    if (depth + 1 < config->max_depth) {
      for (int u = 0; u < level.num_nodes; ++u) {
        const size_t l = static_cast<size_t>(2 * u);
        const size_t r = l + 1;
        std::vector<double>* parent_hist = &hists[static_cast<size_t>(u)];
        std::vector<data_size_t>* parent_counts = &bin_counts[static_cast<size_t>(u)];
        if (children.count[l] == 0 || children.count[r] == 0) {
          const size_t kept = children.count[l] == 0 ? r : l;
          next_hists[kept].swap(*parent_hist);
          next_counts[kept].swap(*parent_counts);
          continue;
        }
        const size_t smaller = children.count[l] < children.count[r] ? l : r;
        const size_t larger = smaller == l ? r : l;
        build(leaves[smaller], &next_hists[smaller], &next_counts[smaller]);
        next_hists[larger].swap(*parent_hist);
        next_counts[larger].swap(*parent_counts);
        double* dst = next_hists[larger].data();
        const double* src = next_hists[smaller].data();
        const int64_t size = static_cast<int64_t>(next_hists[larger].size());
#pragma omp parallel for num_threads(num_threads) schedule(static, 1024) if (size >= 4096)
        for (int64_t i = 0; i < size; ++i) {
          dst[i] -= src[i];
        }
        data_size_t* dst_cnt = next_counts[larger].data();
        const data_size_t* src_cnt = next_counts[smaller].data();
        const int64_t cnt_size = static_cast<int64_t>(next_counts[larger].size());
#pragma omp parallel for num_threads(num_threads) schedule(static, 1024) if (cnt_size >= 4096)
        for (int64_t i = 0; i < cnt_size; ++i) {
          dst_cnt[i] -= src_cnt[i];
        }
      }
    }
    for (auto& hist : hists) {
      builder->Release(&hist);
    }
    hists.swap(next_hists);
    bin_counts.swap(next_counts);
    level = std::move(children);
  }
  for (auto& hist : hists) {
    builder->Release(&hist);
  }
}

}  // namespace vector_leaf_cpu

}  // namespace Falcata
