/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "born_again.hpp"

#include <Falcata/tree.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../boosting/gbdt.h"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

struct CompactTree {
  int num_leaves = 0;
  int num_internal = 0;
  std::vector<int32_t> feat;       // compact active feature id [0..P-1]
  std::vector<int32_t> thr_idx;    // index into thresholds[feat]
  std::vector<int32_t> left;       // >= 0 internal, < 0 leaf (~idx)
  std::vector<int32_t> right;
  std::vector<uint8_t> def_left;
  std::vector<double> leaf_val;    // scaled by 1/T if average_output_
};

struct BornAgainNode {
  bool is_leaf = true;
  int32_t orig_feature = -1;
  double threshold = 0.0;
  uint8_t default_left = 1;
  int32_t left = -1;
  int32_t right = -1;
  double value = 0.0;
};

struct RegionKey {
  std::vector<int32_t> bounds;  // length 2*P: [zL_0, zR_0, zL_1, zR_1, ...]
  uint64_t hash = 0;

  void ComputeHash() {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t v : bounds) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
      h *= 1099511628211ULL;
    }
    hash = h;
  }

  bool operator==(const RegionKey& other) const {
    return hash == other.hash && bounds == other.bounds;
  }
};

struct RegionKeyHash {
  size_t operator()(const RegionKey& k) const noexcept {
    return static_cast<size_t>(k.hash);
  }
};

struct DpValue {
  int32_t depth = 0;
  int32_t leaves = 1;
  int32_t split_feat = -1;     // -1 => leaf
  int32_t split_thr_idx = -1;
  double leaf_val = 0.0;
  bool exact = true;
};

struct ActiveSplit {
  int32_t feat;
  int32_t thr_idx;
  int32_t count;
};

struct RegionAnalysis {
  double sum_min = 0.0;
  double sum_max = 0.0;
  std::vector<ActiveSplit> active_splits;
  RegionKey canon_key;
};

class BornAgainCompiler {
 public:
  BornAgainCompiler(const GBDT& gbdt, const BornAgainConfig& config)
      : gbdt_(gbdt), config_(config) {}

  std::unique_ptr<GBDT> Run(BornAgainStats* out_stats) {
    const auto t0 = std::chrono::steady_clock::now();
    t_start_ = t0;

    ValidateAndExtract();

    stats_.active_features = num_active_features_;
    int total_thr = 0;
    for (const auto& v : thresholds_) {
      total_thr += static_cast<int>(v.size());
    }
    stats_.total_unique_thresholds = total_thr;

    std::vector<int32_t> zL(static_cast<size_t>(num_active_features_), 0);
    std::vector<int32_t> zR(static_cast<size_t>(num_active_features_), 0);
    for (int f = 0; f < num_active_features_; ++f) {
      zR[static_cast<size_t>(f)] = static_cast<int32_t>(thresholds_[static_cast<size_t>(f)].size());
    }

    int32_t root_id = -1;
    if (trees_.empty()) {
      root_id = MakeLeafNode(0.0);
      stats_.exact_optimal = true;
      stats_.lossless = true;
    } else if (config_.objective == BornAgainObjective::kHeuristic) {
      root_id = BuildHeuristic(&zL, &zR);
      stats_.exact_optimal = false;
      stats_.lossless = !hit_leaf_cap_;
    } else {
      // Run exact DP with branch-and-bound upper bounds.
      constexpr int32_t kInf = std::numeric_limits<int32_t>::max() / 4;
      DpValue best = SolveDp(&zL, &zR, kInf, kInf);
      stats_.exact_optimal = best.exact && !hit_budget_;
      root_id = ReconstructFromDp(&zL, &zR);
      stats_.lossless = !hit_leaf_cap_;
    }

    if (config_.post_prune && root_id >= 0) {
      root_id = PostPrune(root_id);
    }

    std::unique_ptr<Tree> single_tree = EmitFalcataTree(root_id);
    stats_.compressed_num_leaves = TreeAccess::NumLeaves(*single_tree);
    stats_.compressed_num_nodes =
        std::max(0, stats_.compressed_num_leaves - 1) + stats_.compressed_num_leaves;
    stats_.compressed_max_depth = TreeAccess::ComputeTreeDepth(*single_tree);
    stats_.hit_budget = hit_budget_ || hit_leaf_cap_;

    const auto t1 = std::chrono::steady_clock::now();
    stats_.compress_time_s =
        std::chrono::duration<double>(t1 - t0).count();

    if (out_stats != nullptr) {
      *out_stats = stats_;
    }

    std::vector<std::unique_ptr<Tree>> out_trees;
    out_trees.push_back(std::move(single_tree));
    return GBDTAccess::BuildFromTrees(gbdt_, std::move(out_trees), /*average_output=*/false);
  }

 private:
  void ValidateAndExtract() {
    if (GBDTAccess::IsLinear(gbdt_)) {
      Log::Fatal("Born-Again compressor does not support linear_tree models.");
    }
    if (GBDTAccess::NumTreePerIteration(gbdt_) != 1 || GBDTAccess::LeafValueDim(gbdt_) != 1) {
      Log::Fatal(
          "Born-Again compressor currently supports single-output models "
          "(binary classification or regression), got num_tree_per_iteration=%d, leaf_value_dim=%d.",
          GBDTAccess::NumTreePerIteration(gbdt_), GBDTAccess::LeafValueDim(gbdt_));
    }

    const auto& models = GBDTAccess::Models(gbdt_);
    const int num_trees = static_cast<int>(models.size());
    stats_.original_num_trees = num_trees;
    if (num_trees == 0) {
      return;
    }

    const int num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt_) + 1);
    std::vector<std::vector<double>> raw_thresholds(static_cast<size_t>(num_features));

    int orig_nodes = 0;
    int orig_leaves = 0;
    int orig_max_depth = 0;

    for (int t = 0; t < num_trees; ++t) {
      const Tree& tree = *models[static_cast<size_t>(t)];
      if (TreeAccess::NumCat(tree) > 0) {
        Log::Fatal("Born-Again compressor does not support categorical splits (tree %d has %d).",
                   t, TreeAccess::NumCat(tree));
      }
      if (TreeAccess::NumOblique(tree) > 0) {
        Log::Fatal("Born-Again compressor does not support oblique splits (tree %d has %d).",
                   t, TreeAccess::NumOblique(tree));
      }
      const int nl = TreeAccess::NumLeaves(tree);
      const int ni = std::max(0, nl - 1);
      orig_leaves += nl;
      orig_nodes += nl + ni;
      orig_max_depth = std::max(orig_max_depth, TreeAccess::ComputeTreeDepth(tree));

      const auto& sf = TreeAccess::SplitFeature(tree);
      const auto& thr = TreeAccess::Threshold(tree);
      const auto& dt = TreeAccess::DecisionType(tree);
      for (int i = 0; i < ni; ++i) {
        const int f = sf[static_cast<size_t>(i)];
        if (f < 0 || f >= num_features) {
          Log::Fatal("Born-Again compressor: split feature %d out of range [0, %d).", f, num_features);
        }
        const uint8_t mt = Tree::GetMissingType(dt[static_cast<size_t>(i)]);
        const bool dl = (dt[static_cast<size_t>(i)] & kDefaultLeftMask) != 0;
        const double tval = thr[static_cast<size_t>(i)];
        if (mt == MissingType::Zero) {
          Log::Fatal(
              "Born-Again compressor does not support zero_as_missing splits (tree %d, node %d); "
              "use native Booster or QuickScorer/ADD instead.",
              t, i);
        }
        if (mt == MissingType::NaN && (dl != (0.0 <= tval))) {
          Log::Fatal(
              "Born-Again compressor cannot losslessly represent NaN routing that differs from "
              "0.0 <= threshold (tree %d, node %d); use QuickScorer/ADD/native instead.",
              t, i);
        }
        raw_thresholds[static_cast<size_t>(f)].push_back(tval);
      }
    }

    stats_.original_num_nodes = orig_nodes;
    stats_.original_num_leaves = orig_leaves;
    stats_.original_max_depth = orig_max_depth;

    // Compact active features and deduplicate/sort per-feature thresholds.
    orig_to_active_.assign(static_cast<size_t>(num_features), -1);
    for (int f = 0; f < num_features; ++f) {
      auto& vec = raw_thresholds[static_cast<size_t>(f)];
      if (vec.empty()) {
        continue;
      }
      std::sort(vec.begin(), vec.end());
      vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
      const int af = static_cast<int>(active_to_orig_.size());
      orig_to_active_[static_cast<size_t>(f)] = af;
      active_to_orig_.push_back(f);
      thresholds_.push_back(std::move(vec));
    }
    num_active_features_ = static_cast<int>(active_to_orig_.size());
    default_left_vote_.resize(static_cast<size_t>(num_active_features_));
    for (int af = 0; af < num_active_features_; ++af) {
      default_left_vote_[static_cast<size_t>(af)].assign(
          thresholds_[static_cast<size_t>(af)].size(), 0);
    }

    const double scale =
        GBDTAccess::AverageOutput(gbdt_) ? (1.0 / static_cast<double>(num_trees)) : 1.0;

    trees_.resize(static_cast<size_t>(num_trees));
    for (int t = 0; t < num_trees; ++t) {
      const Tree& tree = *models[static_cast<size_t>(t)];
      CompactTree& ct = trees_[static_cast<size_t>(t)];
      ct.num_leaves = TreeAccess::NumLeaves(tree);
      ct.num_internal = std::max(0, ct.num_leaves - 1);
      ct.leaf_val.resize(static_cast<size_t>(ct.num_leaves));
      const auto& lv = TreeAccess::LeafValues(tree);
      for (int l = 0; l < ct.num_leaves; ++l) {
        ct.leaf_val[static_cast<size_t>(l)] = lv[static_cast<size_t>(l)] * scale;
      }
      if (ct.num_internal > 0) {
        const auto& sf = TreeAccess::SplitFeature(tree);
        const auto& thr = TreeAccess::Threshold(tree);
        const auto& dt = TreeAccess::DecisionType(tree);
        const auto& lc = TreeAccess::LeftChild(tree);
        const auto& rc = TreeAccess::RightChild(tree);
        ct.feat.resize(static_cast<size_t>(ct.num_internal));
        ct.thr_idx.resize(static_cast<size_t>(ct.num_internal));
        ct.left.resize(static_cast<size_t>(ct.num_internal));
        ct.right.resize(static_cast<size_t>(ct.num_internal));
        ct.def_left.resize(static_cast<size_t>(ct.num_internal));
        for (int i = 0; i < ct.num_internal; ++i) {
          const int af = orig_to_active_[static_cast<size_t>(sf[static_cast<size_t>(i)])];
          const auto& tv = thresholds_[static_cast<size_t>(af)];
          auto it = std::lower_bound(tv.begin(), tv.end(), thr[static_cast<size_t>(i)]);
          const int32_t q = static_cast<int32_t>(it - tv.begin());
          ct.feat[static_cast<size_t>(i)] = af;
          ct.thr_idx[static_cast<size_t>(i)] = q;
          ct.left[static_cast<size_t>(i)] = lc[static_cast<size_t>(i)];
          ct.right[static_cast<size_t>(i)] = rc[static_cast<size_t>(i)];
          const uint8_t dl = (dt[static_cast<size_t>(i)] & kDefaultLeftMask) ? 1u : 0u;
          ct.def_left[static_cast<size_t>(i)] = dl;
          default_left_vote_[static_cast<size_t>(af)][static_cast<size_t>(q)] += (dl ? 1 : -1);
        }
      }
    }
  }

  bool BudgetExceeded() {
    if (hit_budget_) {
      return true;
    }
    if (stats_.dp_states_visited >= config_.max_dp_states) {
      hit_budget_ = true;
      return true;
    }
    if ((stats_.dp_states_visited & 255) == 0 && config_.time_limit_s > 0.0) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start_).count();
      if (elapsed >= config_.time_limit_s) {
        hit_budget_ = true;
        return true;
      }
    }
    return false;
  }

  bool IsUniformBounds(double lo, double hi) const {
    if (config_.mode == BornAgainMode::kSign) {
      return (lo > config_.decision_threshold) || (hi <= config_.decision_threshold);
    }
    return (hi - lo) <= config_.tolerance;
  }

  bool SameOutput(double a, double b) const {
    if (config_.mode == BornAgainMode::kSign) {
      return (a > config_.decision_threshold) == (b > config_.decision_threshold);
    }
    return std::fabs(a - b) <= config_.tolerance;
  }

  double MergeLeafValue(double lo, double hi) const {
    return 0.5 * (lo + hi);
  }

  void AnalyzeRegion(const std::vector<int32_t>& zL,
                     const std::vector<int32_t>& zR,
                     RegionAnalysis* out) const {
    const int P = num_active_features_;
    std::vector<int32_t> active_min(static_cast<size_t>(P), std::numeric_limits<int32_t>::max());
    std::vector<int32_t> active_max(static_cast<size_t>(P), -1);
    std::vector<int32_t> inactive_lo_lb(static_cast<size_t>(P), 0);
    std::vector<int32_t> inactive_hi_ub(static_cast<size_t>(P), 0);
    for (int f = 0; f < P; ++f) {
      inactive_hi_ub[static_cast<size_t>(f)] =
          static_cast<int32_t>(thresholds_[static_cast<size_t>(f)].size());
    }

    // Collect (feat, thr_idx) counts across all reachable ambiguous internal nodes.
    std::vector<uint64_t> raw_splits;
    raw_splits.reserve(64);
    std::vector<int32_t> stack;
    stack.reserve(64);

    double total_min = 0.0;
    double total_max = 0.0;

    for (const CompactTree& ct : trees_) {
      if (ct.num_leaves <= 1) {
        const double v = ct.leaf_val.empty() ? 0.0 : ct.leaf_val[0];
        total_min += v;
        total_max += v;
        continue;
      }
      double tmin = std::numeric_limits<double>::infinity();
      double tmax = -std::numeric_limits<double>::infinity();
      stack.clear();
      stack.push_back(0);
      while (!stack.empty()) {
        const int32_t node = stack.back();
        stack.pop_back();
        if (node < 0) {
          const double v = ct.leaf_val[static_cast<size_t>(~node)];
          if (v < tmin) tmin = v;
          if (v > tmax) tmax = v;
          continue;
        }
        const int32_t f = ct.feat[static_cast<size_t>(node)];
        const int32_t q = ct.thr_idx[static_cast<size_t>(node)];
        const bool can_left = (zL[static_cast<size_t>(f)] <= q);
        const bool can_right = (zR[static_cast<size_t>(f)] > q);
        if (can_left && can_right) {
          if (q < active_min[static_cast<size_t>(f)]) active_min[static_cast<size_t>(f)] = q;
          if (q > active_max[static_cast<size_t>(f)]) active_max[static_cast<size_t>(f)] = q;
          raw_splits.push_back((static_cast<uint64_t>(static_cast<uint32_t>(f)) << 32) |
                               static_cast<uint64_t>(static_cast<uint32_t>(q)));
          stack.push_back(ct.right[static_cast<size_t>(node)]);
          stack.push_back(ct.left[static_cast<size_t>(node)]);
        } else if (can_left) {
          if (q < inactive_hi_ub[static_cast<size_t>(f)]) {
            inactive_hi_ub[static_cast<size_t>(f)] = q;
          }
          stack.push_back(ct.left[static_cast<size_t>(node)]);
        } else {
          if (q + 1 > inactive_lo_lb[static_cast<size_t>(f)]) {
            inactive_lo_lb[static_cast<size_t>(f)] = q + 1;
          }
          stack.push_back(ct.right[static_cast<size_t>(node)]);
        }
      }
      total_min += tmin;
      total_max += tmax;
    }

    out->sum_min = total_min;
    out->sum_max = total_max;

    // Aggregate unique active splits with occurrence counts.
    out->active_splits.clear();
    if (!raw_splits.empty()) {
      std::sort(raw_splits.begin(), raw_splits.end());
      size_t i = 0;
      while (i < raw_splits.size()) {
        size_t j = i + 1;
        while (j < raw_splits.size() && raw_splits[j] == raw_splits[i]) {
          ++j;
        }
        const int32_t f = static_cast<int32_t>(raw_splits[i] >> 32);
        const int32_t q = static_cast<int32_t>(raw_splits[i] & 0xFFFFFFFFULL);
        out->active_splits.push_back(ActiveSplit{f, q, static_cast<int32_t>(j - i)});
        i = j;
      }
    }

    // Build exact canonicalized region key for DP memoization.
    out->canon_key.bounds.resize(static_cast<size_t>(2 * P));
    for (int f = 0; f < P; ++f) {
      int32_t cL, cR;
      if (active_max[static_cast<size_t>(f)] >= 0) {
        cL = active_min[static_cast<size_t>(f)];
        cR = active_max[static_cast<size_t>(f)] + 1;
      } else {
        cL = inactive_lo_lb[static_cast<size_t>(f)];
        cR = inactive_hi_ub[static_cast<size_t>(f)];
      }
      out->canon_key.bounds[static_cast<size_t>(2 * f)] = cL;
      out->canon_key.bounds[static_cast<size_t>(2 * f + 1)] = cR;
    }
    out->canon_key.ComputeHash();
  }

  // Order candidate splits to discover strong upper bounds early (center-balanced + high reuse).
  void OrderSplits(const std::vector<int32_t>& zL,
                   const std::vector<int32_t>& zR,
                   std::vector<ActiveSplit>* splits) const {
    if (splits->size() <= 1) {
      return;
    }
    std::sort(splits->begin(), splits->end(), [&](const ActiveSplit& a, const ActiveSplit& b) {
      const double span_a = static_cast<double>(
          std::max(1, zR[static_cast<size_t>(a.feat)] - zL[static_cast<size_t>(a.feat)]));
      const double bal_a =
          1.0 - std::fabs(static_cast<double>(a.thr_idx - zL[static_cast<size_t>(a.feat)] + 0.5) /
                              span_a -
                          0.5);
      const double span_b = static_cast<double>(
          std::max(1, zR[static_cast<size_t>(b.feat)] - zL[static_cast<size_t>(b.feat)]));
      const double bal_b =
          1.0 - std::fabs(static_cast<double>(b.thr_idx - zL[static_cast<size_t>(b.feat)] + 0.5) /
                              span_b -
                          0.5);
      const double score_a = static_cast<double>(a.count) * (0.5 + bal_a);
      const double score_b = static_cast<double>(b.count) * (0.5 + bal_b);
      if (score_a != score_b) {
        return score_a > score_b;
      }
      if (a.feat != b.feat) {
        return a.feat < b.feat;
      }
      return a.thr_idx < b.thr_idx;
    });
  }

  bool IsBetter(int32_t d1, int32_t l1, int32_t d2, int32_t l2) const {
    if (config_.objective == BornAgainObjective::kDepthLeaves) {
      return (d1 < d2) || (d1 == d2 && l1 < l2);
    }
    return (l1 < l2) || (l1 == l2 && d1 < d2);
  }

  DpValue SolveDp(std::vector<int32_t>* zL,
                  std::vector<int32_t>* zR,
                  int32_t depth_ub,
                  int32_t leaves_ub) {
    RegionAnalysis analysis;
    AnalyzeRegion(*zL, *zR, &analysis);

    if (IsUniformBounds(analysis.sum_min, analysis.sum_max) || analysis.active_splits.empty()) {
      DpValue leaf;
      leaf.depth = 0;
      leaf.leaves = 1;
      leaf.split_feat = -1;
      leaf.split_thr_idx = -1;
      leaf.leaf_val = MergeLeafValue(analysis.sum_min, analysis.sum_max);
      leaf.exact = true;
      return leaf;
    }

    auto it = memo_.find(analysis.canon_key);
    if (it != memo_.end()) {
      ++stats_.dp_cache_hits;
      return it->second;
    }

    if (depth_ub <= 0 || leaves_ub <= 1) {
      DpValue pruned;
      pruned.depth = std::numeric_limits<int32_t>::max() / 4;
      pruned.leaves = std::numeric_limits<int32_t>::max() / 4;
      pruned.exact = false;
      return pruned;
    }

    ++stats_.dp_states_visited;
    OrderSplits(*zL, *zR, &analysis.active_splits);

    if (BudgetExceeded()) {
      DpValue fallback;
      fallback.depth = 1;
      fallback.leaves = 2;
      fallback.split_feat = analysis.active_splits[0].feat;
      fallback.split_thr_idx = analysis.active_splits[0].thr_idx;
      fallback.exact = false;
      return fallback;
    }

    constexpr int32_t kInf = std::numeric_limits<int32_t>::max() / 4;
    DpValue best;
    best.depth = kInf;
    best.leaves = kInf;
    best.exact = true;

    int32_t cur_depth_ub = depth_ub;
    int32_t cur_leaves_ub = leaves_ub;

    // Evaluate candidate splits with Vidal & Schiffer branch-and-bound pruning.
    for (const ActiveSplit& sp : analysis.active_splits) {
      if (BudgetExceeded()) {
        best.exact = false;
        break;
      }
      const int32_t f = sp.feat;
      const int32_t q = sp.thr_idx;

      int32_t child_d_ub = (config_.objective == BornAgainObjective::kDepthLeaves)
                               ? (cur_depth_ub - 1)
                               : kInf;
      int32_t child_l_ub = (config_.objective == BornAgainObjective::kLeavesDepth)
                               ? (cur_leaves_ub - 1)
                               : kInf;

      // Left child: x_f <= h_{f, q}  =>  zR[f] = q
      const int32_t saved_r = (*zR)[static_cast<size_t>(f)];
      (*zR)[static_cast<size_t>(f)] = q;
      DpValue left_res = SolveDp(zL, zR, child_d_ub, child_l_ub);
      (*zR)[static_cast<size_t>(f)] = saved_r;

      if (left_res.depth >= kInf) {
        continue;
      }

      int32_t right_d_ub = child_d_ub;
      int32_t right_l_ub = child_l_ub;
      if (config_.objective == BornAgainObjective::kLeavesDepth) {
        right_l_ub = std::min(right_l_ub, cur_leaves_ub - left_res.leaves);
        if (right_l_ub < 1) {
          continue;
        }
      } else if (config_.objective == BornAgainObjective::kDepthLeaves) {
        if (left_res.depth + 1 > cur_depth_ub) {
          continue;
        }
      }

      // Right child: x_f > h_{f, q}  =>  zL[f] = q + 1
      const int32_t saved_l = (*zL)[static_cast<size_t>(f)];
      (*zL)[static_cast<size_t>(f)] = q + 1;
      DpValue right_res = SolveDp(zL, zR, right_d_ub, right_l_ub);
      (*zL)[static_cast<size_t>(f)] = saved_l;

      if (right_res.depth >= kInf) {
        continue;
      }

      // Bottom-up exact uniformity collapse: both children are uniform leaves with identical output!
      if (left_res.split_feat < 0 && right_res.split_feat < 0 &&
          SameOutput(left_res.leaf_val, right_res.leaf_val)) {
        DpValue collapsed;
        collapsed.depth = 0;
        collapsed.leaves = 1;
        collapsed.split_feat = -1;
        collapsed.split_thr_idx = -1;
        collapsed.leaf_val = 0.5 * (left_res.leaf_val + right_res.leaf_val);
        collapsed.exact = left_res.exact && right_res.exact;
        memo_[analysis.canon_key] = collapsed;
        return collapsed;
      }

      const int32_t cand_depth = 1 + std::max(left_res.depth, right_res.depth);
      const int32_t cand_leaves = left_res.leaves + right_res.leaves;
      if (cand_depth > cur_depth_ub || cand_leaves > cur_leaves_ub) {
        continue;
      }
      if (IsBetter(cand_depth, cand_leaves, best.depth, best.leaves)) {
        best.depth = cand_depth;
        best.leaves = cand_leaves;
        best.split_feat = f;
        best.split_thr_idx = q;
        best.exact = left_res.exact && right_res.exact;
        if (config_.objective == BornAgainObjective::kDepthLeaves) {
          cur_depth_ub = std::min(cur_depth_ub, best.depth);
        } else {
          cur_leaves_ub = std::min(cur_leaves_ub, best.leaves);
        }
        // Optimal lower bound for any non-uniform region is (depth=1, leaves=2).
        if (best.depth == 1 && best.leaves == 2) {
          break;
        }
      }
    }

    // Only cache globally exact entries (unconstrained on secondary objective).
    const bool safe_to_cache =
        (config_.objective == BornAgainObjective::kDepthLeaves)
            ? (leaves_ub >= kInf)
            : (depth_ub >= kInf);
    if (best.depth < kInf && safe_to_cache && (best.exact || config_.fallback_to_heuristic)) {
      memo_[analysis.canon_key] = best;
    }
    return best;
  }

  int32_t MakeLeafNode(double val) {
    const int32_t id = static_cast<int32_t>(nodes_.size());
    BornAgainNode n;
    n.is_leaf = true;
    n.value = val;
    nodes_.push_back(n);
    ++emitted_leaves_;
    return id;
  }

  int32_t MakeSplitNode(int32_t af, int32_t q, int32_t left_id, int32_t right_id) {
    const int32_t id = static_cast<int32_t>(nodes_.size());
    BornAgainNode n;
    n.is_leaf = false;
    n.orig_feature = active_to_orig_[static_cast<size_t>(af)];
    n.threshold = thresholds_[static_cast<size_t>(af)][static_cast<size_t>(q)];
    n.default_left =
        (default_left_vote_[static_cast<size_t>(af)][static_cast<size_t>(q)] >= 0) ? 1u : 0u;
    n.left = left_id;
    n.right = right_id;
    nodes_.push_back(n);
    return id;
  }

  int32_t BuildHeuristic(std::vector<int32_t>* zL, std::vector<int32_t>* zR) {
    RegionAnalysis analysis;
    AnalyzeRegion(*zL, *zR, &analysis);
    if (IsUniformBounds(analysis.sum_min, analysis.sum_max) || analysis.active_splits.empty()) {
      return MakeLeafNode(MergeLeafValue(analysis.sum_min, analysis.sum_max));
    }
    if (emitted_leaves_ >= config_.max_leaves) {
      hit_leaf_cap_ = true;
      return MakeLeafNode(MergeLeafValue(analysis.sum_min, analysis.sum_max));
    }

    OrderSplits(*zL, *zR, &analysis.active_splits);
    const ActiveSplit best_sp = analysis.active_splits[0];
    const int32_t f = best_sp.feat;
    const int32_t q = best_sp.thr_idx;

    const int32_t saved_r = (*zR)[static_cast<size_t>(f)];
    (*zR)[static_cast<size_t>(f)] = q;
    const int32_t left_id = BuildHeuristic(zL, zR);
    (*zR)[static_cast<size_t>(f)] = saved_r;

    const int32_t saved_l = (*zL)[static_cast<size_t>(f)];
    (*zL)[static_cast<size_t>(f)] = q + 1;
    const int32_t right_id = BuildHeuristic(zL, zR);
    (*zL)[static_cast<size_t>(f)] = saved_l;

    return MakeSplitNode(f, q, left_id, right_id);
  }

  int32_t ReconstructFromDp(std::vector<int32_t>* zL, std::vector<int32_t>* zR) {
    RegionAnalysis analysis;
    AnalyzeRegion(*zL, *zR, &analysis);
    if (IsUniformBounds(analysis.sum_min, analysis.sum_max) || analysis.active_splits.empty()) {
      return MakeLeafNode(MergeLeafValue(analysis.sum_min, analysis.sum_max));
    }
    if (emitted_leaves_ >= config_.max_leaves) {
      hit_leaf_cap_ = true;
      return MakeLeafNode(MergeLeafValue(analysis.sum_min, analysis.sum_max));
    }

    auto it = memo_.find(analysis.canon_key);
    if (it == memo_.end()) {
      return BuildHeuristic(zL, zR);
    }
    const DpValue& val = it->second;
    if (val.split_feat < 0) {
      return MakeLeafNode(val.leaf_val);
    }

    const int32_t f = val.split_feat;
    const int32_t q = val.split_thr_idx;

    const int32_t saved_r = (*zR)[static_cast<size_t>(f)];
    (*zR)[static_cast<size_t>(f)] = q;
    const int32_t left_id = ReconstructFromDp(zL, zR);
    (*zR)[static_cast<size_t>(f)] = saved_r;

    const int32_t saved_l = (*zL)[static_cast<size_t>(f)];
    (*zL)[static_cast<size_t>(f)] = q + 1;
    const int32_t right_id = ReconstructFromDp(zL, zR);
    (*zL)[static_cast<size_t>(f)] = saved_l;

    return MakeSplitNode(f, q, left_id, right_id);
  }

  int32_t PostPrune(int32_t node_id) {
    if (nodes_[static_cast<size_t>(node_id)].is_leaf) {
      return node_id;
    }
    const int32_t l_id = PostPrune(nodes_[static_cast<size_t>(node_id)].left);
    const int32_t r_id = PostPrune(nodes_[static_cast<size_t>(node_id)].right);
    nodes_[static_cast<size_t>(node_id)].left = l_id;
    nodes_[static_cast<size_t>(node_id)].right = r_id;
    if (nodes_[static_cast<size_t>(l_id)].is_leaf &&
        nodes_[static_cast<size_t>(r_id)].is_leaf &&
        SameOutput(nodes_[static_cast<size_t>(l_id)].value,
                   nodes_[static_cast<size_t>(r_id)].value)) {
      ++stats_.pruned_merges;
      nodes_[static_cast<size_t>(node_id)].is_leaf = true;
      nodes_[static_cast<size_t>(node_id)].value =
          0.5 * (nodes_[static_cast<size_t>(l_id)].value +
                 nodes_[static_cast<size_t>(r_id)].value);
      nodes_[static_cast<size_t>(node_id)].left = -1;
      nodes_[static_cast<size_t>(node_id)].right = -1;
    }
    return node_id;
  }

  std::unique_ptr<Tree> EmitFalcataTree(int32_t root_id) const {
    if (root_id < 0 || nodes_[static_cast<size_t>(root_id)].is_leaf) {
      const double v = (root_id < 0) ? 0.0 : nodes_[static_cast<size_t>(root_id)].value;
      return TreeAccess::MakeConstantTree(v);
    }

    // BFS numbering for cache-friendly level-order tree layout!
    std::vector<int> split_feature;
    std::vector<double> threshold;
    std::vector<int8_t> decision_type;
    std::vector<int> left_child;
    std::vector<int> right_child;
    std::vector<double> leaf_value;

    std::unordered_map<int32_t, int32_t> internal_idx;
    std::vector<int32_t> queue;
    queue.push_back(root_id);
    internal_idx[root_id] = 0;

    for (size_t qi = 0; qi < queue.size(); ++qi) {
      const int32_t nid = queue[qi];
      const BornAgainNode& n = nodes_[static_cast<size_t>(nid)];
      const int cur_i = static_cast<int>(qi);
      if (static_cast<size_t>(cur_i) >= split_feature.size()) {
        split_feature.resize(static_cast<size_t>(cur_i + 1));
        threshold.resize(static_cast<size_t>(cur_i + 1));
        decision_type.resize(static_cast<size_t>(cur_i + 1));
        left_child.resize(static_cast<size_t>(cur_i + 1));
        right_child.resize(static_cast<size_t>(cur_i + 1));
      }
      split_feature[static_cast<size_t>(cur_i)] = n.orig_feature;
      threshold[static_cast<size_t>(cur_i)] = n.threshold;
      // MissingType::None (0) + default_left bit
      decision_type[static_cast<size_t>(cur_i)] =
          static_cast<int8_t>(n.default_left ? kDefaultLeftMask : 0);

      auto map_child = [&](int32_t cid) -> int {
        const BornAgainNode& c = nodes_[static_cast<size_t>(cid)];
        if (c.is_leaf) {
          const int lidx = static_cast<int>(leaf_value.size());
          leaf_value.push_back(c.value);
          return ~lidx;
        }
        const int idx = static_cast<int>(queue.size());
        queue.push_back(cid);
        internal_idx[cid] = idx;
        return idx;
      };
      left_child[static_cast<size_t>(cur_i)] = map_child(n.left);
      right_child[static_cast<size_t>(cur_i)] = map_child(n.right);
    }

    const int num_leaves = static_cast<int>(leaf_value.size());
    return TreeAccess::MakeNumericalTree(
        num_leaves,
        std::move(split_feature),
        std::move(threshold),
        std::move(decision_type),
        std::move(left_child),
        std::move(right_child),
        std::move(leaf_value));
  }

  const GBDT& gbdt_;
  BornAgainConfig config_;
  BornAgainStats stats_;

  int num_active_features_ = 0;
  std::vector<int> orig_to_active_;
  std::vector<int> active_to_orig_;
  std::vector<std::vector<double>> thresholds_;
  std::vector<std::vector<int>> default_left_vote_;
  std::vector<CompactTree> trees_;

  std::unordered_map<RegionKey, DpValue, RegionKeyHash> memo_;
  std::vector<BornAgainNode> nodes_;
  int64_t emitted_leaves_ = 0;
  bool hit_budget_ = false;
  bool hit_leaf_cap_ = false;
  std::chrono::steady_clock::time_point t_start_;
};

}  // namespace

std::unique_ptr<GBDT> CompressBornAgain(
    const GBDT& gbdt,
    const BornAgainConfig& config,
    BornAgainStats* out_stats) {
  BornAgainCompiler compiler(gbdt, config);
  return compiler.Run(out_stats);
}

}  // namespace Compressor
}  // namespace Falcata
