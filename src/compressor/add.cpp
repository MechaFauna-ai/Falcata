/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "add.hpp"

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../boosting/gbdt.h"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

constexpr uint32_t kAddTerminalMarker = 0xFFFFFFFFu;
constexpr uint32_t kAddMagic = 0x44444146u;  // "FADD"
constexpr uint32_t kAddVersion = 2u;

// Largest float32 f such that (double)f <= t, matching double comparison bit-for-bit on float32 inputs.
inline float FloatThresholdBelow(double t) {
  if (std::isnan(t)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::infinity();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

inline uint64_t DoubleBits(double v) {
  if (v == 0.0) {
    v = 0.0;  // Canonicalize -0.0 to +0.0
  }
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

struct Predicate {
  int32_t feature = 0;
  double threshold = 0.0;
  // Packed flags: bits [2:1] = MissingType (0=None, 1=Zero, 2=NaN), bit 0 = default_left.
  uint8_t default_left = 1;
};

inline uint8_t PackSplitFlags(int8_t decision_type) {
  const uint8_t mt = Tree::GetMissingType(decision_type) & 3u;
  const uint8_t dl = (decision_type & kDefaultLeftMask) ? 1u : 0u;
  return static_cast<uint8_t>((mt << 1) | dl);
}

template <typename T>
inline int EvalAddSplitDecision(T v, T threshold, uint32_t feat_and_flags) {
  const uint32_t mt = (feat_and_flags >> 1) & 3u;
  const int dl = static_cast<int>(feat_and_flags & 1u);
  if (std::isnan(v)) {
    if (mt == static_cast<uint32_t>(MissingType::NaN)) {
      return dl;
    }
    v = static_cast<T>(0.0);
  }
  if (mt == static_cast<uint32_t>(MissingType::Zero) &&
      static_cast<double>(v) >= -kZeroThreshold && static_cast<double>(v) <= kZeroThreshold) {
    return dl;
  }
  return static_cast<int>(v <= threshold);
}

struct InternalKey {
  int32_t pred_id;
  int32_t lo;
  int32_t hi;
  bool operator==(const InternalKey& o) const noexcept {
    return pred_id == o.pred_id && lo == o.lo && hi == o.hi;
  }
};

struct InternalKeyHash {
  size_t operator()(const InternalKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.pred_id));
    h = (h * 11400714819323198485ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.lo));
    h = (h * 11400714819323198485ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.hi));
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

struct PairKey {
  int32_t a;
  int32_t b;
  bool operator==(const PairKey& o) const noexcept { return a == o.a && b == o.b; }
};

struct PairKeyHash {
  size_t operator()(const PairKey& k) const noexcept {
    uint64_t v = (static_cast<uint64_t>(static_cast<uint32_t>(k.a)) << 32) |
                 static_cast<uint64_t>(static_cast<uint32_t>(k.b));
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return static_cast<size_t>(v);
  }
};

struct RawAddNode {
  bool is_terminal = true;
  int32_t pred_id = -1;
  int32_t lo = -1;
  int32_t hi = -1;
  double value = 0.0;
};

class AddManager {
 public:
  AddManager(const std::vector<Predicate>& preds, const AddConfig& cfg)
      : preds_(preds), cfg_(cfg) {}

  void Reset() {
    nodes_.clear();
    terminal_table_.clear();
    unique_table_.clear();
    apply_cache_.clear();
    sign_collapse_cache_.clear();
    budget_hit_ = false;
  }

  void ClearApplyCache() {
    apply_cache_.clear();
    sign_collapse_cache_.clear();
  }

  int32_t MakeTerminal(double val) {
    if (cfg_.leaf_precision > 0.0) {
      val = std::round(val / cfg_.leaf_precision) * cfg_.leaf_precision;
    }
    const uint64_t bits = DoubleBits(val);
    auto it = terminal_table_.find(bits);
    if (it != terminal_table_.end()) {
      return it->second;
    }
    const int32_t id = static_cast<int32_t>(nodes_.size());
    RawAddNode n;
    n.is_terminal = true;
    n.value = val;
    nodes_.push_back(n);
    terminal_table_[bits] = id;
    return id;
  }

  // Canonical node creation with redundancy elimination, O(1) monotonic infeasible-path
  // elimination (since same-feature predicates are contiguous & sorted ascending in pred_id),
  // and hash-consing for isomorphic subgraph sharing.
  int32_t MakeInternal(int32_t pred_id, int32_t lo, int32_t hi) {
    if (budget_hit_) {
      return -1;
    }
    if (cfg_.eliminate_infeasible) {
      const Predicate& p = preds_[static_cast<size_t>(pred_id)];
      // Along lo (x_f <= t), any descendant testing the same feature f has threshold t' > t
      // (strictly greater pred_id in contiguous ascending block), so x_f <= t' is guaranteed true.
      while (lo >= 0 && !nodes_[static_cast<size_t>(lo)].is_terminal) {
        const Predicate& lp = preds_[static_cast<size_t>(nodes_[static_cast<size_t>(lo)].pred_id)];
        if (lp.feature != p.feature || lp.default_left != p.default_left) {
          break;
        }
        lo = nodes_[static_cast<size_t>(lo)].lo;
        ++infeasible_eliminated_;
      }
    }
    if (lo == hi) {
      ++redundant_eliminated_;
      return lo;
    }
    const InternalKey key{pred_id, lo, hi};
    auto it = unique_table_.find(key);
    if (it != unique_table_.end()) {
      ++isomorphic_shares_;
      return it->second;
    }
    if (static_cast<int64_t>(nodes_.size()) >= cfg_.max_nodes) {
      budget_hit_ = true;
      return -1;
    }
    const int32_t id = static_cast<int32_t>(nodes_.size());
    RawAddNode n;
    n.is_terminal = false;
    n.pred_id = pred_id;
    n.lo = lo;
    n.hi = hi;
    nodes_.push_back(n);
    unique_table_[key] = id;
    return id;
  }

  // Exact recursive ITE(pred_id, then_node, else_node) for converting arbitrary-order trees
  // into the canonical global predicate order.
  int32_t BuildIte(int32_t pred_id, int32_t lo_node, int32_t hi_node) {
    if (budget_hit_ || lo_node < 0 || hi_node < 0) {
      return -1;
    }
    if (lo_node == hi_node) {
      return lo_node;
    }
    const bool lo_term = nodes_[static_cast<size_t>(lo_node)].is_terminal;
    const bool hi_term = nodes_[static_cast<size_t>(hi_node)].is_terminal;
    const int32_t lo_p = lo_term ? std::numeric_limits<int32_t>::max()
                                 : nodes_[static_cast<size_t>(lo_node)].pred_id;
    const int32_t hi_p = hi_term ? std::numeric_limits<int32_t>::max()
                                 : nodes_[static_cast<size_t>(hi_node)].pred_id;

    if (pred_id < lo_p && pred_id < hi_p) {
      return MakeInternal(pred_id, lo_node, hi_node);
    }

    const int32_t top = std::min(pred_id, std::min(lo_p, hi_p));
    if (top == pred_id) {
      // Split ties when lo_p == pred_id or hi_p == pred_id.
      const int32_t n_lo = (lo_p == pred_id) ? nodes_[static_cast<size_t>(lo_node)].lo : lo_node;
      const int32_t n_hi = (hi_p == pred_id) ? nodes_[static_cast<size_t>(hi_node)].hi : hi_node;
      return MakeInternal(pred_id, n_lo, n_hi);
    }

    // top < pred_id: commute test `top` above `pred_id` respecting same-feature implications!
    const Predicate& tp = preds_[static_cast<size_t>(top)];
    const Predicate& pp = preds_[static_cast<size_t>(pred_id)];
    const int32_t lo_if_t = (lo_p == top) ? nodes_[static_cast<size_t>(lo_node)].lo : lo_node;
    const int32_t lo_if_f = (lo_p == top) ? nodes_[static_cast<size_t>(lo_node)].hi : lo_node;
    const int32_t hi_if_t = (hi_p == top) ? nodes_[static_cast<size_t>(hi_node)].lo : hi_node;
    const int32_t hi_if_f = (hi_p == top) ? nodes_[static_cast<size_t>(hi_node)].hi : hi_node;

    int32_t new_lo;
    if (cfg_.eliminate_infeasible && tp.feature == pp.feature && tp.default_left == pp.default_left) {
      // top < pred_id on same feature => top true implies pred_id true => pick lo_if_t directly!
      new_lo = lo_if_t;
      ++infeasible_eliminated_;
    } else {
      new_lo = BuildIte(pred_id, lo_if_t, hi_if_t);
    }
    const int32_t new_hi = BuildIte(pred_id, lo_if_f, hi_if_f);
    if (budget_hit_ || new_lo < 0 || new_hi < 0) {
      return -1;
    }
    return MakeInternal(top, new_lo, new_hi);
  }

  // Algebraic addition ApplySum(u, v) with memoization and sign-sentinel absorption.
  int32_t ApplySum(int32_t u, int32_t v) {
    if (budget_hit_ || u < 0 || v < 0) {
      return -1;
    }
    const RawAddNode& nu = nodes_[static_cast<size_t>(u)];
    const RawAddNode& nv = nodes_[static_cast<size_t>(v)];
    if (nu.is_terminal && nv.is_terminal) {
      // Preserve early-decided sign sentinels (+inf / -inf) in kSign mode.
      if (std::isinf(nu.value)) {
        return u;
      }
      if (std::isinf(nv.value)) {
        return v;
      }
      return MakeTerminal(nu.value + nv.value);
    }
    if (nu.is_terminal && std::isinf(nu.value)) {
      return u;
    }
    if (nv.is_terminal && std::isinf(nv.value)) {
      return v;
    }
    if (nu.is_terminal && nu.value == 0.0) {
      return v;
    }
    if (nv.is_terminal && nv.value == 0.0) {
      return u;
    }

    const PairKey key = (u <= v) ? PairKey{u, v} : PairKey{v, u};
    auto it = apply_cache_.find(key);
    if (it != apply_cache_.end()) {
      return it->second;
    }

    const int32_t pu = nu.is_terminal ? std::numeric_limits<int32_t>::max() : nu.pred_id;
    const int32_t pv = nv.is_terminal ? std::numeric_limits<int32_t>::max() : nv.pred_id;
    const int32_t top = std::min(pu, pv);

    const int32_t u_lo = (pu == top) ? nu.lo : u;
    const int32_t u_hi = (pu == top) ? nu.hi : u;
    const int32_t v_lo = (pv == top) ? nv.lo : v;
    const int32_t v_hi = (pv == top) ? nv.hi : v;

    const int32_t res_lo = ApplySum(u_lo, v_lo);
    if (budget_hit_ || res_lo < 0) {
      return -1;
    }
    const int32_t res_hi = ApplySum(u_hi, v_hi);
    if (budget_hit_ || res_hi < 0) {
      return -1;
    }
    const int32_t res = MakeInternal(top, res_lo, res_hi);
    if (!budget_hit_ && res >= 0) {
      apply_cache_[key] = res;
    }
    return res;
  }

  // Collapse terminals whose sign is already fixed given remaining swing [rem_min, rem_max].
  int32_t CollapseDecidedSign(int32_t u, double rem_min, double rem_max, bool is_final) {
    if (u < 0) {
      return -1;
    }
    auto it = sign_collapse_cache_.find(u);
    if (it != sign_collapse_cache_.end()) {
      return it->second;
    }
    // Copy node by value before recursive calls that may grow & reallocate nodes_.
    const RawAddNode n = nodes_[static_cast<size_t>(u)];
    if (n.is_terminal) {
      int32_t out = u;
      if (is_final) {
        const double cls_val = (n.value > cfg_.decision_threshold) ? 1.0 : -1.0;
        out = MakeTerminal(cls_val);
      } else if (!std::isinf(n.value)) {
        if (n.value + rem_min > cfg_.decision_threshold) {
          out = MakeTerminal(std::numeric_limits<double>::infinity());
          ++early_sign_collapses_;
        } else if (n.value + rem_max <= cfg_.decision_threshold) {
          out = MakeTerminal(-std::numeric_limits<double>::infinity());
          ++early_sign_collapses_;
        }
      }
      sign_collapse_cache_[u] = out;
      return out;
    }
    const int32_t new_lo = CollapseDecidedSign(n.lo, rem_min, rem_max, is_final);
    const int32_t new_hi = CollapseDecidedSign(n.hi, rem_min, rem_max, is_final);
    const int32_t out = MakeInternal(n.pred_id, new_lo, new_hi);
    sign_collapse_cache_[u] = out;
    return out;
  }

  bool budget_hit() const { return budget_hit_; }
  int64_t isomorphic_shares() const { return isomorphic_shares_; }
  int64_t redundant_eliminated() const { return redundant_eliminated_; }
  int64_t infeasible_eliminated() const { return infeasible_eliminated_; }
  int64_t early_sign_collapses() const { return early_sign_collapses_; }
  const std::vector<RawAddNode>& nodes() const { return nodes_; }

 private:
  const std::vector<Predicate>& preds_;
  AddConfig cfg_;
  std::vector<RawAddNode> nodes_;
  std::unordered_map<uint64_t, int32_t> terminal_table_;
  std::unordered_map<InternalKey, int32_t, InternalKeyHash> unique_table_;
  std::unordered_map<PairKey, int32_t, PairKeyHash> apply_cache_;
  std::unordered_map<int32_t, int32_t> sign_collapse_cache_;
  bool budget_hit_ = false;
  int64_t isomorphic_shares_ = 0;
  int64_t redundant_eliminated_ = 0;
  int64_t infeasible_eliminated_ = 0;
  int64_t early_sign_collapses_ = 0;
};

struct CompactTreeInfo {
  int num_leaves = 0;
  int num_internal = 0;
  std::vector<int32_t> pred_id;
  std::vector<int32_t> left;
  std::vector<int32_t> right;
  std::vector<double> leaf_val;
  double min_leaf = 0.0;
  double max_leaf = 0.0;
};

int32_t ConvertTreeToAdd(const CompactTreeInfo& ct, int node, AddManager* mgr) {
  if (ct.num_internal == 0) {
    return mgr->MakeTerminal(ct.leaf_val.empty() ? 0.0 : ct.leaf_val[0]);
  }
  if (node < 0) {
    return mgr->MakeTerminal(ct.leaf_val[static_cast<size_t>(~node)]);
  }
  const int32_t lo = ConvertTreeToAdd(ct, ct.left[static_cast<size_t>(node)], mgr);
  if (mgr->budget_hit() || lo < 0) {
    return -1;
  }
  const int32_t hi = ConvertTreeToAdd(ct, ct.right[static_cast<size_t>(node)], mgr);
  if (mgr->budget_hit() || hi < 0) {
    return -1;
  }
  return mgr->BuildIte(ct.pred_id[static_cast<size_t>(node)], lo, hi);
}

// Compact live reachable nodes from `root` in BFS order into the model's flat arrays.
int32_t AppendLiveDag(
    int32_t root,
    const std::vector<RawAddNode>& raw_nodes,
    const std::vector<Predicate>& preds,
    std::vector<EvalAddNodeF32>* out_f32,
    std::vector<EvalAddNodeF64>* out_f64,
    std::vector<double>* out_leaves,
    int* out_internal_cnt,
    int* out_terminal_cnt,
    int* out_max_depth) {
  std::unordered_map<int32_t, int32_t> raw_to_flat;
  std::unordered_map<int32_t, int> depth_map;
  std::vector<int32_t> queue;
  queue.push_back(root);
  const int32_t base_offset = static_cast<int32_t>(out_f32->size());
  raw_to_flat[root] = base_offset;
  depth_map[root] = 0;

  // BFS discovery so top DAG levels sit contiguously in L1 cache.
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const int32_t rid = queue[qi];
    const RawAddNode& rn = raw_nodes[static_cast<size_t>(rid)];
    const int d = depth_map[rid];
    if (d > *out_max_depth) {
      *out_max_depth = d;
    }
    if (!rn.is_terminal) {
      for (int32_t cid : {rn.lo, rn.hi}) {
        auto it = raw_to_flat.find(cid);
        if (it == raw_to_flat.end()) {
          const int32_t new_flat = base_offset + static_cast<int32_t>(queue.size());
          raw_to_flat[cid] = new_flat;
          depth_map[cid] = d + 1;
          queue.push_back(cid);
        } else {
          if (d + 1 > depth_map[cid]) {
            depth_map[cid] = d + 1;
          }
        }
      }
    }
  }

  out_f32->resize(static_cast<size_t>(base_offset) + queue.size());
  out_f64->resize(static_cast<size_t>(base_offset) + queue.size());

  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const int32_t rid = queue[qi];
    const RawAddNode& rn = raw_nodes[static_cast<size_t>(rid)];
    const size_t flat_idx = static_cast<size_t>(base_offset) + qi;
    if (rn.is_terminal) {
      ++(*out_terminal_cnt);
      const int32_t leaf_idx = static_cast<int32_t>(out_leaves->size());
      out_leaves->push_back(rn.value);
      EvalAddNodeF32 n32{};
      n32.threshold = static_cast<float>(rn.value);
      n32.feat_and_dl = kAddTerminalMarker;
      n32.child[0] = leaf_idx;
      n32.child[1] = leaf_idx;
      (*out_f32)[flat_idx] = n32;

      EvalAddNodeF64 n64{};
      n64.threshold = rn.value;
      n64.feat_and_dl = kAddTerminalMarker;
      n64.child[0] = leaf_idx;
      n64.child[1] = leaf_idx;
      (*out_f64)[flat_idx] = n64;
    } else {
      ++(*out_internal_cnt);
      const Predicate& p = preds[static_cast<size_t>(rn.pred_id)];
      const uint32_t fd = (static_cast<uint32_t>(p.feature) << 3) |
                          static_cast<uint32_t>(p.default_left & 7u);
      const int32_t flat_lo = raw_to_flat[rn.lo];
      const int32_t flat_hi = raw_to_flat[rn.hi];

      EvalAddNodeF32 n32{};
      n32.threshold = FloatThresholdBelow(p.threshold);
      n32.feat_and_dl = fd;
      n32.child[0] = flat_hi;
      n32.child[1] = flat_lo;
      (*out_f32)[flat_idx] = n32;

      EvalAddNodeF64 n64{};
      n64.threshold = p.threshold;
      n64.feat_and_dl = fd;
      n64.child[0] = flat_hi;
      n64.child[1] = flat_lo;
      (*out_f64)[flat_idx] = n64;
    }
  }

  return base_offset;
}

template <typename T>
inline void WritePod(std::string* buf, const T& v) {
  buf->append(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
inline bool ReadPod(const char* data, size_t len, size_t* pos, T* out) {
  if (*pos + sizeof(T) > len) {
    return false;
  }
  std::memcpy(out, data + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

}  // namespace

std::unique_ptr<AddModel> CompressAdd(
    const GBDT& gbdt,
    const AddConfig& config,
    AddStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();

  if (GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("ADD compressor does not support linear_tree models.");
  }
  if (GBDTAccess::NumTreePerIteration(gbdt) != 1 || GBDTAccess::LeafValueDim(gbdt) != 1 ||
      GBDTAccess::NumClass(gbdt) != 1) {
    Log::Fatal(
        "ADD compressor currently supports single-output models "
        "(binary classification or regression), got num_class=%d, num_tree_per_iteration=%d, leaf_value_dim=%d.",
        GBDTAccess::NumClass(gbdt), GBDTAccess::NumTreePerIteration(gbdt), GBDTAccess::LeafValueDim(gbdt));
  }

  const auto& models = GBDTAccess::Models(gbdt);
  const int num_trees = static_cast<int>(models.size());
  const int num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt) + 1);

  AddStats stats;
  stats.original_num_trees = num_trees;

  auto model = std::unique_ptr<AddModel>(new AddModel());
  model->num_features_ = num_features;
  if (GBDTAccess::Objective(gbdt) != nullptr) {
    model->objective_str_ = GBDTAccess::Objective(gbdt)->ToString();
    model->objective_.reset(ObjectiveFunction::CreateObjectiveFunction(model->objective_str_));
    if (model->objective_ != nullptr && model->objective_->NumPredictOneRow() != 1) {
      Log::Fatal("ADD compressor supports single-output objectives only; objective '%s' produces %d outputs.",
                 model->objective_str_.c_str(), model->objective_->NumPredictOneRow());
    }
  }

  if (num_trees == 0) {
    EvalAddNodeF32 n32{0.0f, kAddTerminalMarker, {0, 0}};
    EvalAddNodeF64 n64{0.0, kAddTerminalMarker, {0, 0}};
    model->nodes_f32_.push_back(n32);
    model->nodes_f64_.push_back(n64);
    model->leaf_values_.push_back(0.0);
    model->dag_roots_.push_back(0);
    stats.num_dags = 1;
    stats.dag_terminal_nodes = 1;
    stats.memory_bytes = model->MemoryBytes();
    stats.compress_time_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    model->stats_ = stats;
    if (out_stats != nullptr) *out_stats = stats;
    return model;
  }

  // Pass 1: validate trees and gather split frequency / depth stats + unique predicates.
  std::vector<int64_t> feat_freq(static_cast<size_t>(num_features), 0);
  std::vector<double> feat_depth_sum(static_cast<size_t>(num_features), 0.0);
  std::vector<std::vector<std::pair<double, uint8_t>>> feat_preds(
      static_cast<size_t>(num_features));

  int orig_nodes = 0;
  int orig_leaves = 0;
  int orig_max_depth = 0;

  for (int t = 0; t < num_trees; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    if (TreeAccess::NumCat(tree) > 0) {
      Log::Fatal("ADD compressor does not support categorical splits (tree %d).", t);
    }
    if (TreeAccess::NumOblique(tree) > 0) {
      Log::Fatal("ADD compressor does not support oblique splits (tree %d).", t);
    }
    const int nl = TreeAccess::NumLeaves(tree);
    const int ni = std::max(0, nl - 1);
    orig_leaves += nl;
    orig_nodes += nl + ni;
    orig_max_depth = std::max(orig_max_depth, TreeAccess::ComputeTreeDepth(tree));

    if (ni == 0) continue;
    const auto& sf = TreeAccess::SplitFeature(tree);
    const auto& thr = TreeAccess::Threshold(tree);
    const auto& dt = TreeAccess::DecisionType(tree);
    const auto& lc = TreeAccess::LeftChild(tree);
    const auto& rc = TreeAccess::RightChild(tree);

    std::vector<std::pair<int, int>> st;
    st.emplace_back(0, 0);
    while (!st.empty()) {
      auto cur = st.back();
      st.pop_back();
      const int idx = cur.first;
      const int d = cur.second;
      if (idx < 0) continue;
      const int f = sf[static_cast<size_t>(idx)];
      if (f < 0 || f >= num_features) {
        Log::Fatal("ADD compressor: feature %d out of range [0, %d).", f, num_features);
      }
      const uint8_t dl = PackSplitFlags(dt[static_cast<size_t>(idx)]);
      ++feat_freq[static_cast<size_t>(f)];
      feat_depth_sum[static_cast<size_t>(f)] += static_cast<double>(d);
      feat_preds[static_cast<size_t>(f)].emplace_back(thr[static_cast<size_t>(idx)], dl);
      st.emplace_back(rc[static_cast<size_t>(idx)], d + 1);
      st.emplace_back(lc[static_cast<size_t>(idx)], d + 1);
    }
  }

  stats.original_num_nodes = orig_nodes;
  stats.original_num_leaves = orig_leaves;
  stats.original_max_depth = orig_max_depth;

  // Build global feature ordering.
  std::vector<int> active_feats;
  for (int f = 0; f < num_features; ++f) {
    if (feat_freq[static_cast<size_t>(f)] > 0) {
      active_feats.push_back(f);
    }
  }
  stats.active_features = static_cast<int>(active_feats.size());

  if (config.var_order == AddVarOrder::kFrequency) {
    std::sort(active_feats.begin(), active_feats.end(), [&](int a, int b) {
      if (feat_freq[static_cast<size_t>(a)] != feat_freq[static_cast<size_t>(b)]) {
        return feat_freq[static_cast<size_t>(a)] > feat_freq[static_cast<size_t>(b)];
      }
      return a < b;
    });
  } else if (config.var_order == AddVarOrder::kTopDown) {
    std::sort(active_feats.begin(), active_feats.end(), [&](int a, int b) {
      const double da = feat_depth_sum[static_cast<size_t>(a)] /
                        static_cast<double>(feat_freq[static_cast<size_t>(a)]);
      const double db = feat_depth_sum[static_cast<size_t>(b)] /
                        static_cast<double>(feat_freq[static_cast<size_t>(b)]);
      if (da != db) return da < db;
      return feat_freq[static_cast<size_t>(a)] > feat_freq[static_cast<size_t>(b)];
    });
  }

  // Assign contiguous ascending predicate IDs per feature.
  std::vector<Predicate> preds;
  std::vector<std::unordered_map<uint64_t, int32_t>> feat_pred_lookup(
      static_cast<size_t>(num_features));

  for (int f : active_feats) {
    auto& pv = feat_preds[static_cast<size_t>(f)];
    std::sort(pv.begin(), pv.end(), [](const std::pair<double, uint8_t>& a,
                                       const std::pair<double, uint8_t>& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    pv.erase(std::unique(pv.begin(), pv.end()), pv.end());
    for (const auto& kv : pv) {
      const int32_t pid = static_cast<int32_t>(preds.size());
      preds.push_back(Predicate{f, kv.first, kv.second});
      const uint64_t key = DoubleBits(kv.first) ^ (static_cast<uint64_t>(kv.second) * 0x9e3779b97f4a7c15ULL);
      feat_pred_lookup[static_cast<size_t>(f)][key] = pid;
    }
  }
  stats.total_unique_predicates = static_cast<int>(preds.size());

  // Extract compact trees using global predicate IDs.
  model->average_divisor_ =
      GBDTAccess::AverageOutput(gbdt) ? static_cast<double>(num_trees) : 1.0;
  const double scale = 1.0;
  std::vector<CompactTreeInfo> ctrees(static_cast<size_t>(num_trees));
  for (int t = 0; t < num_trees; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    CompactTreeInfo& ct = ctrees[static_cast<size_t>(t)];
    ct.num_leaves = TreeAccess::NumLeaves(tree);
    ct.num_internal = std::max(0, ct.num_leaves - 1);
    ct.leaf_val.resize(static_cast<size_t>(ct.num_leaves));
    const auto& lv = TreeAccess::LeafValues(tree);
    ct.min_leaf = std::numeric_limits<double>::infinity();
    ct.max_leaf = -std::numeric_limits<double>::infinity();
    for (int l = 0; l < ct.num_leaves; ++l) {
      const double v = lv[static_cast<size_t>(l)] * scale;
      ct.leaf_val[static_cast<size_t>(l)] = v;
      if (v < ct.min_leaf) ct.min_leaf = v;
      if (v > ct.max_leaf) ct.max_leaf = v;
    }
    if (ct.num_internal > 0) {
      const auto& sf = TreeAccess::SplitFeature(tree);
      const auto& thr = TreeAccess::Threshold(tree);
      const auto& dt = TreeAccess::DecisionType(tree);
      const auto& lc = TreeAccess::LeftChild(tree);
      const auto& rc = TreeAccess::RightChild(tree);
      ct.pred_id.resize(static_cast<size_t>(ct.num_internal));
      ct.left.resize(static_cast<size_t>(ct.num_internal));
      ct.right.resize(static_cast<size_t>(ct.num_internal));
      for (int i = 0; i < ct.num_internal; ++i) {
        const int f = sf[static_cast<size_t>(i)];
        const uint8_t dl = PackSplitFlags(dt[static_cast<size_t>(i)]);
        const uint64_t key =
            DoubleBits(thr[static_cast<size_t>(i)]) ^ (static_cast<uint64_t>(dl) * 0x9e3779b97f4a7c15ULL);
        ct.pred_id[static_cast<size_t>(i)] = feat_pred_lookup[static_cast<size_t>(f)].at(key);
        ct.left[static_cast<size_t>(i)] = lc[static_cast<size_t>(i)];
        ct.right[static_cast<size_t>(i)] = rc[static_cast<size_t>(i)];
      }
    }
  }

  // Suffix min/max leaf bounds for early-decision sign collapse (only valid when 1 DAG covers all trees).
  std::vector<double> rem_min(static_cast<size_t>(num_trees), 0.0);
  std::vector<double> rem_max(static_cast<size_t>(num_trees), 0.0);
  for (int t = num_trees - 2; t >= 0; --t) {
    rem_min[static_cast<size_t>(t)] =
        rem_min[static_cast<size_t>(t + 1)] + ctrees[static_cast<size_t>(t + 1)].min_leaf;
    rem_max[static_cast<size_t>(t)] =
        rem_max[static_cast<size_t>(t + 1)] + ctrees[static_cast<size_t>(t + 1)].max_leaf;
  }

  // Aggregate trees into canonical ADD DAG(s). If a single DAG exceeds config.max_nodes,
  // flush the current lossless block and start a new ADD block so any ensemble stays 100% lossless!
  AddConfig eff_cfg = config;
  int64_t total_iso = 0;
  int64_t total_red = 0;
  int64_t total_inf = 0;
  int64_t total_early = 0;

  auto flush_block = [&](int32_t root, const AddManager& mgr) {
    const int32_t flat_root = AppendLiveDag(
        root,
        mgr.nodes(),
        preds,
        &model->nodes_f32_,
        &model->nodes_f64_,
        &model->leaf_values_,
        &stats.dag_internal_nodes,
        &stats.dag_terminal_nodes,
        &stats.dag_max_depth);
    model->dag_roots_.push_back(flat_root);
    total_iso += mgr.isomorphic_shares();
    total_red += mgr.redundant_eliminated();
    total_inf += mgr.infeasible_eliminated();
    total_early += mgr.early_sign_collapses();
  };

  // For kSign, early-decision collapse is only sound if all trees fit in 1 ADD.
  // Scale decision_threshold to match un-divided leaf sums.
  if (eff_cfg.mode == AddMode::kSign && model->average_divisor_ > 1.0) {
    eff_cfg.decision_threshold *= model->average_divisor_;
  }
  // If kSign overflows max_nodes, we cleanly restart in lossless kExact block mode.
  bool fell_back_to_exact_blocks = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt == 1) {
      model->nodes_f32_.clear();
      model->nodes_f64_.clear();
      model->leaf_values_.clear();
      model->dag_roots_.clear();
      stats.dag_internal_nodes = 0;
      stats.dag_terminal_nodes = 0;
      stats.dag_max_depth = 0;
      total_iso = total_red = total_inf = total_early = 0;
      eff_cfg.mode = AddMode::kExact;
    }

    AddManager mgr(preds, eff_cfg);
    int32_t acc = -1;
    int block_trees = 0;
    bool overflowed_sign = false;

    for (int t = 0; t < num_trees; ++t) {
      mgr.ClearApplyCache();
      int32_t t_root = ConvertTreeToAdd(ctrees[static_cast<size_t>(t)], 0, &mgr);
      int32_t next_acc = -1;
      if (!mgr.budget_hit() && t_root >= 0) {
        if (acc < 0) {
          next_acc = t_root;
        } else {
          next_acc = mgr.ApplySum(acc, t_root);
        }
      }
      if (!mgr.budget_hit() && next_acc >= 0 && eff_cfg.mode == AddMode::kSign) {
        next_acc = mgr.CollapseDecidedSign(
            next_acc,
            rem_min[static_cast<size_t>(t)],
            rem_max[static_cast<size_t>(t)],
            /*is_final=*/(t == num_trees - 1));
      }

      if (mgr.budget_hit() || next_acc < 0) {
        if (eff_cfg.mode == AddMode::kSign) {
          overflowed_sign = true;
          break;
        }
        if (acc >= 0 && block_trees > 0) {
          flush_block(acc, mgr);
          mgr.Reset();
          acc = -1;
          block_trees = 0;
          // Retry tree t in fresh block (guaranteed to fit unless single tree > max_nodes).
          t_root = ConvertTreeToAdd(ctrees[static_cast<size_t>(t)], 0, &mgr);
          if (mgr.budget_hit() || t_root < 0) {
            Log::Fatal(
                "ADD compressor: single tree %d alone exceeded max_nodes=%" PRId64
                "; increase max_nodes.",
                t, eff_cfg.max_nodes);
          }
          acc = t_root;
          block_trees = 1;
        } else {
          Log::Fatal(
              "ADD compressor: single tree %d exceeded max_nodes=%" PRId64 "; increase max_nodes.",
              t, eff_cfg.max_nodes);
        }
      } else {
        acc = next_acc;
        ++block_trees;
      }
    }

    if (overflowed_sign) {
      fell_back_to_exact_blocks = true;
      continue;
    }
    if (acc >= 0) {
      flush_block(acc, mgr);
    }
    break;
  }
  (void)fell_back_to_exact_blocks;

  stats.num_dags = static_cast<int>(model->dag_roots_.size());
  stats.isomorphic_shares = total_iso;
  stats.redundant_eliminated = total_red;
  stats.infeasible_eliminated = total_inf;
  stats.early_sign_collapses = total_early;
  stats.memory_bytes = model->MemoryBytes();
  stats.compress_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  model->stats_ = stats;

  if (out_stats != nullptr) {
    *out_stats = stats;
  }
  return model;
}

int64_t AddModel::MemoryBytes() const {
  return static_cast<int64_t>(nodes_f32_.size() * sizeof(EvalAddNodeF32) +
                              leaf_values_.size() * sizeof(double) +
                              dag_roots_.size() * sizeof(int32_t));
}

void AddModel::PredictFloat32(const float* data,
                              int64_t num_rows,
                              int num_cols,
                              bool raw_score,
                              int num_threads,
                              double* out) const {
  if (num_rows <= 0) return;
  if (num_cols < num_features_) {
    Log::Fatal("ADD predict: input has %d columns, expected at least %d.", num_cols, num_features_);
  }
  const EvalAddNodeF32* nodes = nodes_f32_.data();
  const double* leaves = leaf_values_.data();
  const int32_t* roots = dag_roots_.data();
  const int n_dags = static_cast<int>(dag_roots_.size());
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;

  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (nthreads <= 1 || num_rows < 256) {
    for (int64_t r = 0; r < num_rows; ++r) {
      const float* row = data + r * static_cast<int64_t>(num_cols);
      double sum = 0.0;
      for (int d = 0; d < n_dags; ++d) {
        int32_t idx = roots[d];
        for (;;) {
          const EvalAddNodeF32& n = nodes[idx];
          if (n.feat_and_dl == kAddTerminalMarker) {
            sum += leaves[n.child[0]];
            break;
          }
          const float v = row[n.feat_and_dl >> 3];
          const int go_left = EvalAddSplitDecision(v, n.threshold, n.feat_and_dl);
          idx = n.child[go_left];
        }
      }
      sum *= inv_avg;
      if (obj != nullptr) {
        double converted = 0.0;
        obj->ConvertOutput(&sum, &converted);
        out[r] = converted;
      } else {
        out[r] = sum;
      }
    }
    return;
  }

  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t r = 0; r < num_rows; ++r) {
    const float* row = data + r * static_cast<int64_t>(num_cols);
    double sum = 0.0;
    for (int d = 0; d < n_dags; ++d) {
      int32_t idx = roots[d];
      for (;;) {
        const EvalAddNodeF32& n = nodes[idx];
        if (n.feat_and_dl == kAddTerminalMarker) {
          sum += leaves[n.child[0]];
          break;
        }
        const float v = row[n.feat_and_dl >> 3];
        const int go_left = EvalAddSplitDecision(v, n.threshold, n.feat_and_dl);
        idx = n.child[go_left];
      }
    }
    sum *= inv_avg;
    if (obj != nullptr) {
      double converted = 0.0;
      obj->ConvertOutput(&sum, &converted);
      out[r] = converted;
    } else {
      out[r] = sum;
    }
  }
}

void AddModel::PredictFloat64(const double* data,
                              int64_t num_rows,
                              int num_cols,
                              bool raw_score,
                              int num_threads,
                              double* out) const {
  if (num_rows <= 0) return;
  if (num_cols < num_features_) {
    Log::Fatal("ADD predict: input has %d columns, expected at least %d.", num_cols, num_features_);
  }
  const EvalAddNodeF64* nodes = nodes_f64_.data();
  const double* leaves = leaf_values_.data();
  const int32_t* roots = dag_roots_.data();
  const int n_dags = static_cast<int>(dag_roots_.size());
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;

  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (nthreads <= 1 || num_rows < 256) {
    for (int64_t r = 0; r < num_rows; ++r) {
      const double* row = data + r * static_cast<int64_t>(num_cols);
      double sum = 0.0;
      for (int d = 0; d < n_dags; ++d) {
        int32_t idx = roots[d];
        for (;;) {
          const EvalAddNodeF64& n = nodes[idx];
          if (n.feat_and_dl == kAddTerminalMarker) {
            sum += leaves[n.child[0]];
            break;
          }
          const double v = row[n.feat_and_dl >> 3];
          const int go_left = EvalAddSplitDecision(v, n.threshold, n.feat_and_dl);
          idx = n.child[go_left];
        }
      }
      sum *= inv_avg;
      if (obj != nullptr) {
        double converted = 0.0;
        obj->ConvertOutput(&sum, &converted);
        out[r] = converted;
      } else {
        out[r] = sum;
      }
    }
    return;
  }

  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t r = 0; r < num_rows; ++r) {
    const double* row = data + r * static_cast<int64_t>(num_cols);
    double sum = 0.0;
    for (int d = 0; d < n_dags; ++d) {
      int32_t idx = roots[d];
      for (;;) {
        const EvalAddNodeF64& n = nodes[idx];
        if (n.feat_and_dl == kAddTerminalMarker) {
          sum += leaves[n.child[0]];
          break;
        }
        const double v = row[n.feat_and_dl >> 3];
        const int go_left = EvalAddSplitDecision(v, n.threshold, n.feat_and_dl);
        idx = n.child[go_left];
      }
    }
    sum *= inv_avg;
    if (obj != nullptr) {
      double converted = 0.0;
      obj->ConvertOutput(&sum, &converted);
      out[r] = converted;
    } else {
      out[r] = sum;
    }
  }
}

std::string AddModel::Serialize() const {
  std::string buf;
  WritePod(&buf, kAddMagic);
  WritePod(&buf, kAddVersion);
  WritePod(&buf, num_features_);
  WritePod(&buf, average_divisor_);
  const uint32_t obj_len = static_cast<uint32_t>(objective_str_.size());
  WritePod(&buf, obj_len);
  buf.append(objective_str_);
  const uint64_t n_dags = static_cast<uint64_t>(dag_roots_.size());
  const uint64_t n_nodes = static_cast<uint64_t>(nodes_f64_.size());
  const uint64_t n_leaves = static_cast<uint64_t>(leaf_values_.size());
  WritePod(&buf, n_dags);
  WritePod(&buf, n_nodes);
  WritePod(&buf, n_leaves);
  if (n_dags > 0) {
    buf.append(reinterpret_cast<const char*>(dag_roots_.data()), n_dags * sizeof(int32_t));
  }
  if (n_nodes > 0) {
    buf.append(reinterpret_cast<const char*>(nodes_f64_.data()), n_nodes * sizeof(EvalAddNodeF64));
  }
  if (n_leaves > 0) {
    buf.append(reinterpret_cast<const char*>(leaf_values_.data()), n_leaves * sizeof(double));
  }
  return buf;
}

std::unique_ptr<AddModel> AddModel::Deserialize(const std::string& bytes) {
  const char* p = bytes.data();
  const size_t len = bytes.size();
  size_t pos = 0;
  uint32_t magic = 0, version = 0, obj_len = 0;
  int num_features = 0;
  double avg_div = 1.0;
  if (!ReadPod(p, len, &pos, &magic) || magic != kAddMagic) {
    Log::Fatal("ADD Deserialize: invalid magic header.");
  }
  if (!ReadPod(p, len, &pos, &version) || (version != 1u && version != kAddVersion)) {
    Log::Fatal("ADD Deserialize: unsupported version %u.", version);
  }
  if (!ReadPod(p, len, &pos, &num_features) || !ReadPod(p, len, &pos, &avg_div) ||
      !ReadPod(p, len, &pos, &obj_len) || pos + obj_len > len) {
    Log::Fatal("ADD Deserialize: truncated header.");
  }
  if (num_features < 0) {
    Log::Fatal("ADD Deserialize: negative num_features %d.", num_features);
  }
  if (!std::isfinite(avg_div) || !(avg_div > 0.0)) {
    Log::Fatal("ADD Deserialize: invalid average_divisor %g (must be finite and > 0).", avg_div);
  }
  auto model = std::unique_ptr<AddModel>(new AddModel());
  model->num_features_ = num_features;
  model->average_divisor_ = avg_div;
  model->objective_str_.assign(p + pos, obj_len);
  pos += obj_len;
  if (!model->objective_str_.empty()) {
    model->objective_.reset(ObjectiveFunction::CreateObjectiveFunction(model->objective_str_));
    if (model->objective_ != nullptr && model->objective_->NumPredictOneRow() != 1) {
      Log::Fatal("ADD Deserialize: objective '%s' produces %d outputs per row, expected 1.",
                 model->objective_str_.c_str(), model->objective_->NumPredictOneRow());
    }
  }
  uint64_t n_dags = 0, n_nodes = 0, n_leaves = 0;
  if (!ReadPod(p, len, &pos, &n_dags) || !ReadPod(p, len, &pos, &n_nodes) ||
      !ReadPod(p, len, &pos, &n_leaves)) {
    Log::Fatal("ADD Deserialize: truncated array sizes.");
  }
  const uint64_t kMaxInt32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (n_dags > kMaxInt32 || n_nodes > kMaxInt32 || n_leaves > kMaxInt32) {
    Log::Fatal("ADD Deserialize: array size exceeds supported 32-bit index limit.");
  }
  const size_t rem = len - pos;
  if (n_dags > rem / sizeof(int32_t)) {
    Log::Fatal("ADD Deserialize: dag count exceeds payload size.");
  }
  const size_t dag_bytes = static_cast<size_t>(n_dags) * sizeof(int32_t);
  if (n_nodes > (rem - dag_bytes) / sizeof(EvalAddNodeF64)) {
    Log::Fatal("ADD Deserialize: node count exceeds payload size.");
  }
  const size_t node_bytes = static_cast<size_t>(n_nodes) * sizeof(EvalAddNodeF64);
  if (n_leaves > (rem - dag_bytes - node_bytes) / sizeof(double)) {
    Log::Fatal("ADD Deserialize: leaf count exceeds payload size.");
  }
  const size_t leaf_bytes = static_cast<size_t>(n_leaves) * sizeof(double);
  if (dag_bytes + node_bytes + leaf_bytes != rem) {
    Log::Fatal("ADD Deserialize: byte length mismatch.");
  }
  model->dag_roots_.resize(static_cast<size_t>(n_dags));
  model->nodes_f64_.resize(static_cast<size_t>(n_nodes));
  model->nodes_f32_.resize(static_cast<size_t>(n_nodes));
  model->leaf_values_.resize(static_cast<size_t>(n_leaves));
  if (n_dags > 0) {
    std::memcpy(model->dag_roots_.data(), p + pos, dag_bytes);
    pos += dag_bytes;
  }
  if (n_nodes > 0) {
    std::memcpy(model->nodes_f64_.data(), p + pos, node_bytes);
    pos += node_bytes;
    for (size_t i = 0; i < static_cast<size_t>(n_nodes); ++i) {
      EvalAddNodeF64& n64 = model->nodes_f64_[i];
      if (version == 1u && n64.feat_and_dl != kAddTerminalMarker) {
        // Legacy v1 packed (feature << 1) | default_left with MissingType::NaN semantics.
        const uint32_t feat = n64.feat_and_dl >> 1;
        if (feat > (std::numeric_limits<uint32_t>::max() >> 3)) {
          Log::Fatal("ADD Deserialize: v1 feature index %u exceeds 29-bit limit.", feat);
        }
        const uint32_t dl = n64.feat_and_dl & 1u;
        n64.feat_and_dl =
            (feat << 3) | (static_cast<uint32_t>(MissingType::NaN) << 1) | dl;
      }
      EvalAddNodeF32 n32{};
      n32.threshold = (n64.feat_and_dl == kAddTerminalMarker)
                          ? static_cast<float>(n64.threshold)
                          : FloatThresholdBelow(n64.threshold);
      n32.feat_and_dl = n64.feat_and_dl;
      n32.child[0] = n64.child[0];
      n32.child[1] = n64.child[1];
      model->nodes_f32_[i] = n32;
    }
  }
  if (n_leaves > 0) {
    std::memcpy(model->leaf_values_.data(), p + pos, leaf_bytes);
  }
  const int64_t n_nodes_i = static_cast<int64_t>(n_nodes);
  const int64_t n_leaves_i = static_cast<int64_t>(n_leaves);
  for (int32_t root : model->dag_roots_) {
    if (root < 0 || static_cast<int64_t>(root) >= n_nodes_i) {
      Log::Fatal("ADD Deserialize: root index %d out of range [0, %" PRId64 ").", root, n_nodes_i);
    }
  }
  for (size_t i = 0; i < static_cast<size_t>(n_nodes); ++i) {
    const EvalAddNodeF64& n64 = model->nodes_f64_[i];
    if (n64.feat_and_dl == kAddTerminalMarker) {
      if (n64.child[0] < 0 || static_cast<int64_t>(n64.child[0]) >= n_leaves_i) {
        Log::Fatal("ADD Deserialize: leaf index %d out of range.", n64.child[0]);
      }
    } else {
      const uint32_t mtype = (n64.feat_and_dl >> 1) & 3u;
      if (mtype > static_cast<uint32_t>(MissingType::NaN)) {
        Log::Fatal("ADD Deserialize: invalid missing type %u at node %zu.", mtype, i);
      }
      const int feat = static_cast<int>(n64.feat_and_dl >> 3);
      if (feat < 0 || feat >= num_features) {
        Log::Fatal("ADD Deserialize: feature index %d out of range [0, %d).", feat, num_features);
      }
      for (int c = 0; c < 2; ++c) {
        if (n64.child[c] < 0 || static_cast<int64_t>(n64.child[c]) >= n_nodes_i) {
          Log::Fatal("ADD Deserialize: child index %d out of range.", n64.child[c]);
        }
      }
    }
  }
  // Iterative 3-color DFS cycle check (0=unvisited, 1=on stack, 2=acyclic) so malicious
  // self-referential or cyclic ADD graphs cannot cause infinite loops at predict time.
  if (n_nodes > 0) {
    std::vector<uint8_t> color(static_cast<size_t>(n_nodes), 0);
    std::vector<std::pair<size_t, uint8_t>> stk;
    stk.reserve(64);
    for (size_t start = 0; start < static_cast<size_t>(n_nodes); ++start) {
      if (color[start] != 0) continue;
      if (model->nodes_f64_[start].feat_and_dl == kAddTerminalMarker) {
        color[start] = 2;
        continue;
      }
      color[start] = 1;
      stk.emplace_back(start, static_cast<uint8_t>(0));
      while (!stk.empty()) {
        auto& top = stk.back();
        const size_t u = top.first;
        const uint8_t ci = top.second;
        if (ci >= 2) {
          color[u] = 2;
          stk.pop_back();
          continue;
        }
        top.second = static_cast<uint8_t>(ci + 1);
        const size_t v = static_cast<size_t>(model->nodes_f64_[u].child[ci]);
        if (color[v] == 1) {
          Log::Fatal("ADD Deserialize: cycle detected in ADD graph (%zu -> %zu).", u, v);
        }
        if (color[v] == 0) {
          if (model->nodes_f64_[v].feat_and_dl == kAddTerminalMarker) {
            color[v] = 2;
          } else {
            color[v] = 1;
            stk.emplace_back(v, static_cast<uint8_t>(0));
          }
        }
      }
    }
  }
  model->stats_.num_dags = static_cast<int>(n_dags);
  model->stats_.memory_bytes = model->MemoryBytes();
  return model;
}

}  // namespace Compressor
}  // namespace Falcata
