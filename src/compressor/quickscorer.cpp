/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "quickscorer.hpp"

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FALCATA_QS_HAS_X86 1
#else
#define FALCATA_QS_HAS_X86 0
#endif

#include "../boosting/gbdt.h"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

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

inline int CountTrailingZeros64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int c = 0;
  while ((x & 1ULL) == 0ULL) {
    x >>= 1;
    ++c;
  }
  return c;
#endif
}

struct SplitEntry {
  int32_t feature;
  double thr_f64;
  float thr_f32;
  uint16_t word_id;
  uint64_t mask;
  uint8_t default_left;
  uint8_t missing_type;
};

// Recursively traverse tree in left-to-right DFS order so every internal node's left subtree
// covers a contiguous leaf index range [left_min, left_max].
void ExtractTreeDfs(const Tree& tree,
                    int node,
                    int word_offset,
                    std::vector<double>* out_leaves,
                    std::vector<SplitEntry>* out_splits,
                    int* out_min_leaf,
                    int* out_max_leaf) {
  if (node < 0) {
    const int local_leaf = static_cast<int>(out_leaves->size());
    out_leaves->push_back(TreeAccess::LeafValues(tree)[static_cast<size_t>(~node)]);
    *out_min_leaf = local_leaf;
    *out_max_leaf = local_leaf;
    return;
  }
  int lmin = 0, lmax = 0, rmin = 0, rmax = 0;
  ExtractTreeDfs(tree, TreeAccess::LeftChild(tree)[static_cast<size_t>(node)],
                 word_offset, out_leaves, out_splits, &lmin, &lmax);
  ExtractTreeDfs(tree, TreeAccess::RightChild(tree)[static_cast<size_t>(node)],
                 word_offset, out_leaves, out_splits, &rmin, &rmax);
  *out_min_leaf = lmin;
  *out_max_leaf = rmax;

  const int feat = TreeAccess::SplitFeature(tree)[static_cast<size_t>(node)];
  const double thr64 = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const float thr32 = FloatThresholdBelow(thr64);
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const uint8_t dl = (dt & kDefaultLeftMask) ? 1u : 0u;
  const uint8_t mt = Tree::GetMissingType(dt);

  // Emit epitome bitmasks only for the 64-bit words spanned by [lmin, lmax].
  const int w_begin = lmin >> 6;
  const int w_end = lmax >> 6;
  for (int w = w_begin; w <= w_end; ++w) {
    if (word_offset + w >= 65536) {
      Log::Fatal("QuickScorer block exceeds 65535 bitvector words; use a smaller block_size.");
    }
    const int bit_lo = (w == w_begin) ? (lmin & 63) : 0;
    const int bit_hi = (w == w_end) ? (lmax & 63) : 63;
    const int count = bit_hi - bit_lo + 1;
    uint64_t zero_bits = (count == 64) ? ~0ULL : (((1ULL << count) - 1ULL) << bit_lo);
    uint64_t mask = ~zero_bits;
    out_splits->push_back(SplitEntry{
        feat,
        thr64,
        thr32,
        static_cast<uint16_t>(word_offset + w),
        mask,
        dl,
        mt,
    });
  }
}

void BuildBlock(const std::vector<const Tree*>& block_trees,
                QuickScorerBlock* blk,
                int64_t* total_splits,
                int64_t* unique_thr_count,
                int64_t* total_updates) {
  const int T = static_cast<int>(block_trees.size());
  blk->num_trees = T;
  blk->tree_word_offset.resize(static_cast<size_t>(T));
  blk->tree_num_words.resize(static_cast<size_t>(T));
  blk->tree_leaf_offset.resize(static_cast<size_t>(T));
  blk->all_single_word = true;

  std::vector<SplitEntry> raw_splits;
  int cur_word = 0;

  for (int t = 0; t < T; ++t) {
    const Tree& tree = *block_trees[static_cast<size_t>(t)];
    const int nl = TreeAccess::NumLeaves(tree);
    const int nw = (nl + 63) / 64;
    if (nw > 1) {
      blk->all_single_word = false;
    }
    blk->tree_word_offset[static_cast<size_t>(t)] = cur_word;
    blk->tree_num_words[static_cast<size_t>(t)] = nw;
    blk->tree_leaf_offset[static_cast<size_t>(t)] = static_cast<int32_t>(blk->leaf_values.size());

    std::vector<double> t_leaves;
    t_leaves.reserve(static_cast<size_t>(nl));
    int mn = 0, mx = 0;
    ExtractTreeDfs(tree, 0, cur_word, &t_leaves, &raw_splits, &mn, &mx);
    blk->leaf_values.insert(blk->leaf_values.end(), t_leaves.begin(), t_leaves.end());
    cur_word += nw;
  }
  blk->total_words = cur_word;
  *total_splits += static_cast<int64_t>(raw_splits.size());

  // Group splits by feature, sorted ascending by threshold.
  std::sort(raw_splits.begin(), raw_splits.end(), [](const SplitEntry& a, const SplitEntry& b) {
    if (a.feature != b.feature) return a.feature < b.feature;
    if (a.thr_f64 != b.thr_f64) return a.thr_f64 < b.thr_f64;
    return a.word_id < b.word_id;
  });

  size_t i = 0;
  while (i < raw_splits.size()) {
    const int32_t f = raw_splits[i].feature;
    size_t j = i + 1;
    while (j < raw_splits.size() && raw_splits[j].feature == f) {
      ++j;
    }

    blk->active_features.push_back(f);

    // 1. Unmerged sorted threshold list (QuickScorer / v-QuickScorer), with +INF sentinel.
    blk->feat_entry_begin.push_back(static_cast<int32_t>(blk->thresholds_f32.size()));
    // Sort slice by thr_f32 for float32 scanning (consistent with f64 monotonicity).
    for (size_t k = i; k < j; ++k) {
      blk->thresholds_f32.push_back(raw_splits[k].thr_f32);
      blk->thresholds_f64.push_back(raw_splits[k].thr_f64);
      blk->entry_word_id.push_back(raw_splits[k].word_id);
      blk->entry_mask.push_back(raw_splits[k].mask);
    }
    blk->thresholds_f32.push_back(std::numeric_limits<float>::infinity());
    blk->thresholds_f64.push_back(std::numeric_limits<double>::infinity());
    blk->entry_word_id.push_back(0);
    blk->entry_mask.push_back(~0ULL);

    // 2. RapidScorer merged f32 thresholds: deduplicate identical float32 thresholds across trees
    //    and pre-AND duplicate word_id masks within the same threshold.
    blk->feat_merged_f32_begin.push_back(static_cast<int32_t>(blk->merged_thr_f32.size()));
    size_t k = i;
    while (k < j) {
      const float cur_t = raw_splits[k].thr_f32;
      size_t m = k + 1;
      while (m < j && raw_splits[m].thr_f32 == cur_t) {
        ++m;
      }
      blk->merged_thr_f32.push_back(cur_t);
      blk->merged_upd_f32_begin.push_back(static_cast<int32_t>(blk->merged_upd_f32_wid.size()));
      std::unordered_map<uint16_t, uint64_t> combined;
      std::vector<uint16_t> order;
      for (size_t u = k; u < m; ++u) {
        const uint16_t wid = raw_splits[u].word_id;
        auto it = combined.find(wid);
        if (it == combined.end()) {
          combined[wid] = raw_splits[u].mask;
          order.push_back(wid);
        } else {
          it->second &= raw_splits[u].mask;
        }
      }
      std::sort(order.begin(), order.end());
      for (uint16_t wid : order) {
        blk->merged_upd_f32_wid.push_back(wid);
        blk->merged_upd_f32_mask.push_back(combined[wid]);
      }
      ++(*unique_thr_count);
      *total_updates += static_cast<int64_t>(order.size());
      k = m;
    }
    blk->merged_thr_f32.push_back(std::numeric_limits<float>::infinity());
    blk->merged_upd_f32_begin.push_back(static_cast<int32_t>(blk->merged_upd_f32_wid.size()));

    // 3. RapidScorer merged f64 thresholds.
    blk->feat_merged_f64_begin.push_back(static_cast<int32_t>(blk->merged_thr_f64.size()));
    k = i;
    while (k < j) {
      const double cur_t = raw_splits[k].thr_f64;
      size_t m = k + 1;
      while (m < j && raw_splits[m].thr_f64 == cur_t) {
        ++m;
      }
      blk->merged_thr_f64.push_back(cur_t);
      blk->merged_upd_f64_begin.push_back(static_cast<int32_t>(blk->merged_upd_f64_wid.size()));
      std::unordered_map<uint16_t, uint64_t> combined;
      std::vector<uint16_t> order;
      for (size_t u = k; u < m; ++u) {
        const uint16_t wid = raw_splits[u].word_id;
        auto it = combined.find(wid);
        if (it == combined.end()) {
          combined[wid] = raw_splits[u].mask;
          order.push_back(wid);
        } else {
          it->second &= raw_splits[u].mask;
        }
      }
      std::sort(order.begin(), order.end());
      for (uint16_t wid : order) {
        blk->merged_upd_f64_wid.push_back(wid);
        blk->merged_upd_f64_mask.push_back(combined[wid]);
      }
      k = m;
    }
    blk->merged_thr_f64.push_back(std::numeric_limits<double>::infinity());
    blk->merged_upd_f64_begin.push_back(static_cast<int32_t>(blk->merged_upd_f64_wid.size()));

    // 4. Pre-combined NaN-goes-right masks for feature f (exact Tree::NumericalDecision semantics).
    blk->feat_nan_begin.push_back(static_cast<int32_t>(blk->nan_wid.size()));
    std::unordered_map<uint16_t, uint64_t> nan_comb;
    bool feat_has_zero = false;
    for (size_t u = i; u < j; ++u) {
      const SplitEntry& se = raw_splits[u];
      if (se.missing_type == MissingType::Zero) {
        feat_has_zero = true;
        blk->has_zero_missing = true;
      }
      bool nan_goes_right = false;
      if (se.missing_type == MissingType::NaN || se.missing_type == MissingType::Zero) {
        nan_goes_right = (se.default_left == 0);
      } else {
        // MissingType::None: NaN is mapped to 0.0 and compared against threshold.
        nan_goes_right = (0.0 > se.thr_f64);
      }
      if (nan_goes_right) {
        const uint16_t wid = se.word_id;
        auto it = nan_comb.find(wid);
        if (it == nan_comb.end()) {
          nan_comb[wid] = se.mask;
        } else {
          it->second &= se.mask;
        }
      }
    }
    for (const auto& kv : nan_comb) {
      blk->nan_wid.push_back(kv.first);
      blk->nan_mask.push_back(kv.second);
    }
    blk->feat_nan_end.push_back(static_cast<int32_t>(blk->nan_wid.size()));

    // 5. Pre-combined Zero-goes-right masks for feature f (active when any split uses MissingType::Zero).
    blk->feat_has_zero_missing.push_back(feat_has_zero ? 1u : 0u);
    blk->feat_zero_begin.push_back(static_cast<int32_t>(blk->zero_wid.size()));
    if (feat_has_zero) {
      std::unordered_map<uint16_t, uint64_t> zero_comb;
      for (size_t u = i; u < j; ++u) {
        const SplitEntry& se = raw_splits[u];
        const bool zero_goes_right =
            (se.missing_type == MissingType::Zero) ? (se.default_left == 0) : (0.0 > se.thr_f64);
        if (zero_goes_right) {
          const uint16_t wid = se.word_id;
          auto it = zero_comb.find(wid);
          if (it == zero_comb.end()) {
            zero_comb[wid] = se.mask;
          } else {
            it->second &= se.mask;
          }
        }
      }
      for (const auto& kv : zero_comb) {
        blk->zero_wid.push_back(kv.first);
        blk->zero_mask.push_back(kv.second);
      }
    }
    blk->feat_zero_end.push_back(static_cast<int32_t>(blk->zero_wid.size()));

    i = j;
  }
}

// Evaluate one block on a single float32 row (QuickScorer scalar path).
inline double EvalBlockScalarF32(const QuickScorerBlock& blk,
                                 const float* row,
                                 bool use_merged,
                                 uint64_t* bv) {
  const int W = blk.total_words;
  for (int w = 0; w < W; ++w) {
    bv[w] = ~0ULL;
  }
  const int n_af = static_cast<int>(blk.active_features.size());
  const int32_t* afs = blk.active_features.data();

  if (!use_merged) {
    const int32_t* fbeg = blk.feat_entry_begin.data();
    const float* thrs = blk.thresholds_f32.data();
    const uint16_t* wids = blk.entry_word_id.data();
    const uint64_t* masks = blk.entry_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const float v = row[afs[fi]];
      if (!(v == v)) {
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          bv[blk.nan_wid[static_cast<size_t>(u)]] &= blk.nan_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0 &&
          static_cast<double>(v) >= -kZeroThreshold &&
          static_cast<double>(v) <= kZeroThreshold) {
        const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
        const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
        for (int32_t u = zb; u < ze; ++u) {
          bv[blk.zero_wid[static_cast<size_t>(u)]] &= blk.zero_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      int32_t idx = fbeg[fi];
      while (v > thrs[idx]) {
        bv[wids[idx]] &= masks[idx];
        ++idx;
      }
    }
  } else {
    const int32_t* fbeg = blk.feat_merged_f32_begin.data();
    const float* thrs = blk.merged_thr_f32.data();
    const int32_t* ubeg = blk.merged_upd_f32_begin.data();
    const uint16_t* uwids = blk.merged_upd_f32_wid.data();
    const uint64_t* umasks = blk.merged_upd_f32_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const float v = row[afs[fi]];
      if (!(v == v)) {
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          bv[blk.nan_wid[static_cast<size_t>(u)]] &= blk.nan_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0 &&
          static_cast<double>(v) >= -kZeroThreshold &&
          static_cast<double>(v) <= kZeroThreshold) {
        const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
        const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
        for (int32_t u = zb; u < ze; ++u) {
          bv[blk.zero_wid[static_cast<size_t>(u)]] &= blk.zero_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      int32_t idx = fbeg[fi];
      while (v > thrs[idx]) {
        const int32_t u0 = ubeg[idx];
        const int32_t u1 = ubeg[idx + 1];
        for (int32_t u = u0; u < u1; ++u) {
          bv[uwids[u]] &= umasks[u];
        }
        ++idx;
      }
    }
  }

  double sum = 0.0;
  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    for (int t = 0; t < T; ++t) {
      sum += leaves[loff[t] + CountTrailingZeros64(bv[t])];
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    for (int t = 0; t < T; ++t) {
      const int base_w = woff[t];
      const int nw = nws[t];
      for (int w = 0; w < nw; ++w) {
        const uint64_t word = bv[base_w + w];
        if (word != 0ULL) {
          sum += leaves[loff[t] + (w << 6) + CountTrailingZeros64(word)];
          break;
        }
      }
    }
  }
  return sum;
}

inline double EvalBlockScalarF64(const QuickScorerBlock& blk,
                                 const double* row,
                                 bool use_merged,
                                 uint64_t* bv) {
  const int W = blk.total_words;
  for (int w = 0; w < W; ++w) {
    bv[w] = ~0ULL;
  }
  const int n_af = static_cast<int>(blk.active_features.size());
  const int32_t* afs = blk.active_features.data();

  if (!use_merged) {
    const int32_t* fbeg = blk.feat_entry_begin.data();
    const double* thrs = blk.thresholds_f64.data();
    const uint16_t* wids = blk.entry_word_id.data();
    const uint64_t* masks = blk.entry_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const double v = row[afs[fi]];
      if (!(v == v)) {
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          bv[blk.nan_wid[static_cast<size_t>(u)]] &= blk.nan_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0 &&
          v >= -kZeroThreshold && v <= kZeroThreshold) {
        const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
        const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
        for (int32_t u = zb; u < ze; ++u) {
          bv[blk.zero_wid[static_cast<size_t>(u)]] &= blk.zero_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      int32_t idx = fbeg[fi];
      while (v > thrs[idx]) {
        bv[wids[idx]] &= masks[idx];
        ++idx;
      }
    }
  } else {
    const int32_t* fbeg = blk.feat_merged_f64_begin.data();
    const double* thrs = blk.merged_thr_f64.data();
    const int32_t* ubeg = blk.merged_upd_f64_begin.data();
    const uint16_t* uwids = blk.merged_upd_f64_wid.data();
    const uint64_t* umasks = blk.merged_upd_f64_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const double v = row[afs[fi]];
      if (!(v == v)) {
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          bv[blk.nan_wid[static_cast<size_t>(u)]] &= blk.nan_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0 &&
          v >= -kZeroThreshold && v <= kZeroThreshold) {
        const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
        const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
        for (int32_t u = zb; u < ze; ++u) {
          bv[blk.zero_wid[static_cast<size_t>(u)]] &= blk.zero_mask[static_cast<size_t>(u)];
        }
        continue;
      }
      int32_t idx = fbeg[fi];
      while (v > thrs[idx]) {
        const int32_t u0 = ubeg[idx];
        const int32_t u1 = ubeg[idx + 1];
        for (int32_t u = u0; u < u1; ++u) {
          bv[uwids[u]] &= umasks[u];
        }
        ++idx;
      }
    }
  }

  double sum = 0.0;
  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    for (int t = 0; t < T; ++t) {
      sum += leaves[loff[t] + CountTrailingZeros64(bv[t])];
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    for (int t = 0; t < T; ++t) {
      const int base_w = woff[t];
      const int nw = nws[t];
      for (int w = 0; w < nw; ++w) {
        const uint64_t word = bv[base_w + w];
        if (word != 0ULL) {
          sum += leaves[loff[t] + (w << 6) + CountTrailingZeros64(word)];
          break;
        }
      }
    }
  }
  return sum;
}

#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))

struct Align64KeepTables {
  alignas(32) uint64_t lo[256][4];
  alignas(32) uint64_t hi[256][4];
  Align64KeepTables() {
    for (int m = 0; m < 256; ++m) {
      for (int l = 0; l < 4; ++l) {
        lo[m][l] = ((m >> l) & 1) ? 0ULL : ~0ULL;
        hi[m][l] = ((m >> (l + 4)) & 1) ? 0ULL : ~0ULL;
      }
    }
  }
};

const Align64KeepTables& GetKeepTables() {
  static const Align64KeepTables kTables;
  return kTables;
}

inline bool CpuSupportsAvx2() {
  static const bool supported = (__builtin_cpu_supports("avx2") != 0);
  return supported;
}

// Branchless 8-row AVX2 kernel for v-QuickScorer (use_merged=false) & RapidScorer (use_merged=true).
__attribute__((target("avx2")))
void EvalBlockAvx2Batch8F32(const QuickScorerBlock& blk,
                            const float* rows_base,
                            int num_cols,
                            bool use_merged,
                            uint64_t* bv8,
                            double* out_sums8) {
  const int W = blk.total_words;
  const __m256i all_ones = _mm256_set1_epi64x(-1LL);
  for (int w = 0; w < W; ++w) {
    uint64_t* dst = bv8 + static_cast<size_t>(w) * 8;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), all_ones);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), all_ones);
  }

  const float* r0 = rows_base;
  const float* r1 = rows_base + static_cast<int64_t>(num_cols);
  const float* r2 = rows_base + static_cast<int64_t>(num_cols) * 2;
  const float* r3 = rows_base + static_cast<int64_t>(num_cols) * 3;
  const float* r4 = rows_base + static_cast<int64_t>(num_cols) * 4;
  const float* r5 = rows_base + static_cast<int64_t>(num_cols) * 5;
  const float* r6 = rows_base + static_cast<int64_t>(num_cols) * 6;
  const float* r7 = rows_base + static_cast<int64_t>(num_cols) * 7;

  const Align64KeepTables& kt = GetKeepTables();
  const int n_af = static_cast<int>(blk.active_features.size());
  const int32_t* afs = blk.active_features.data();

  if (!use_merged) {
    const int32_t* fbeg = blk.feat_entry_begin.data();
    const float* thrs = blk.thresholds_f32.data();
    const uint16_t* wids = blk.entry_word_id.data();
    const uint64_t* masks = blk.entry_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const int32_t f = afs[fi];
      const __m256 xv_raw = _mm256_set_ps(r7[f], r6[f], r5[f], r4[f], r3[f], r2[f], r1[f], r0[f]);
      __m256 xv = xv_raw;
      const int nan_mask = _mm256_movemask_ps(_mm256_cmp_ps(xv, xv, _CMP_UNORD_Q));
      if (nan_mask != 0) {
        const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[nan_mask]));
        const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[nan_mask]));
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(blk.nan_mask[static_cast<size_t>(u)]));
          uint64_t* dst = bv8 + static_cast<size_t>(blk.nan_wid[static_cast<size_t>(u)]) * 8;
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                               _mm256_or_si256(mv, klo)));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst + 4),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                               _mm256_or_si256(mv, khi)));
        }
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0) {
        // meta.h defines kZeroThreshold = 1e-35f, which is exact in float32.
        static_assert(static_cast<double>(static_cast<float>(kZeroThreshold)) == kZeroThreshold,
                      "kZeroThreshold must be exactly representable in float32");
        const float z_lim = static_cast<float>(kZeroThreshold);
        const __m256 zt_pos = _mm256_set1_ps(z_lim);
        const __m256 zt_neg = _mm256_set1_ps(-z_lim);
        const __m256 is_zero = _mm256_and_ps(
            _mm256_cmp_ps(xv, zt_neg, _CMP_GE_OQ),
            _mm256_cmp_ps(xv, zt_pos, _CMP_LE_OQ));
        const int zero_mask = _mm256_movemask_ps(is_zero);
        if (zero_mask != 0) {
          const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[zero_mask]));
          const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[zero_mask]));
          const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
          const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
          for (int32_t u = zb; u < ze; ++u) {
            const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(blk.zero_mask[static_cast<size_t>(u)]));
            uint64_t* dst = bv8 + static_cast<size_t>(blk.zero_wid[static_cast<size_t>(u)]) * 8;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                                 _mm256_or_si256(mv, klo)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + 4),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                                 _mm256_or_si256(mv, khi)));
          }
          // Mask zero lanes to -INF so they do not re-trigger the threshold scan below.
          xv = _mm256_blendv_ps(xv, _mm256_set1_ps(-std::numeric_limits<float>::infinity()), is_zero);
        }
      }

      int32_t idx = fbeg[fi];
      for (;;) {
        const __m256 tv = _mm256_broadcast_ss(thrs + idx);
        const int cm = _mm256_movemask_ps(_mm256_cmp_ps(xv, tv, _CMP_GT_OQ));
        if (cm == 0) {
          break;
        }
        const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(masks[idx]));
        uint64_t* dst = bv8 + static_cast<size_t>(wids[idx]) * 8;
        if (cm == 0xFF) {
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), mv));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst + 4),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)), mv));
        } else {
          const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[cm]));
          const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[cm]));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                               _mm256_or_si256(mv, klo)));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst + 4),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                               _mm256_or_si256(mv, khi)));
        }
        ++idx;
      }
    }
  } else {
    // RapidScorer: one AVX2 comparison per unique threshold across all trees in the block!
    const int32_t* fbeg = blk.feat_merged_f32_begin.data();
    const float* thrs = blk.merged_thr_f32.data();
    const int32_t* ubeg = blk.merged_upd_f32_begin.data();
    const uint16_t* uwids = blk.merged_upd_f32_wid.data();
    const uint64_t* umasks = blk.merged_upd_f32_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const int32_t f = afs[fi];
      const __m256 xv_raw = _mm256_set_ps(r7[f], r6[f], r5[f], r4[f], r3[f], r2[f], r1[f], r0[f]);
      __m256 xv = xv_raw;
      const int nan_mask = _mm256_movemask_ps(_mm256_cmp_ps(xv, xv, _CMP_UNORD_Q));
      if (nan_mask != 0) {
        const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[nan_mask]));
        const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[nan_mask]));
        const int32_t nb = blk.feat_nan_begin[static_cast<size_t>(fi)];
        const int32_t ne = blk.feat_nan_end[static_cast<size_t>(fi)];
        for (int32_t u = nb; u < ne; ++u) {
          const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(blk.nan_mask[static_cast<size_t>(u)]));
          uint64_t* dst = bv8 + static_cast<size_t>(blk.nan_wid[static_cast<size_t>(u)]) * 8;
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                               _mm256_or_si256(mv, klo)));
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(dst + 4),
              _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                               _mm256_or_si256(mv, khi)));
        }
      }
      if (blk.has_zero_missing && blk.feat_has_zero_missing[static_cast<size_t>(fi)] != 0) {
        // meta.h defines kZeroThreshold = 1e-35f, which is exact in float32.
        static_assert(static_cast<double>(static_cast<float>(kZeroThreshold)) == kZeroThreshold,
                      "kZeroThreshold must be exactly representable in float32");
        const float z_lim = static_cast<float>(kZeroThreshold);
        const __m256 zt_pos = _mm256_set1_ps(z_lim);
        const __m256 zt_neg = _mm256_set1_ps(-z_lim);
        const __m256 is_zero = _mm256_and_ps(
            _mm256_cmp_ps(xv, zt_neg, _CMP_GE_OQ),
            _mm256_cmp_ps(xv, zt_pos, _CMP_LE_OQ));
        const int zero_mask = _mm256_movemask_ps(is_zero);
        if (zero_mask != 0) {
          const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[zero_mask]));
          const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[zero_mask]));
          const int32_t zb = blk.feat_zero_begin[static_cast<size_t>(fi)];
          const int32_t ze = blk.feat_zero_end[static_cast<size_t>(fi)];
          for (int32_t u = zb; u < ze; ++u) {
            const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(blk.zero_mask[static_cast<size_t>(u)]));
            uint64_t* dst = bv8 + static_cast<size_t>(blk.zero_wid[static_cast<size_t>(u)]) * 8;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                                 _mm256_or_si256(mv, klo)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + 4),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                                 _mm256_or_si256(mv, khi)));
          }
          // Mask zero lanes to -INF so they do not re-trigger the threshold scan below.
          xv = _mm256_blendv_ps(xv, _mm256_set1_ps(-std::numeric_limits<float>::infinity()), is_zero);
        }
      }

      int32_t idx = fbeg[fi];
      for (;;) {
        const __m256 tv = _mm256_broadcast_ss(thrs + idx);
        const int cm = _mm256_movemask_ps(_mm256_cmp_ps(xv, tv, _CMP_GT_OQ));
        if (cm == 0) {
          break;
        }
        const int32_t u0 = ubeg[idx];
        const int32_t u1 = ubeg[idx + 1];
        if (cm == 0xFF) {
          for (int32_t u = u0; u < u1; ++u) {
            const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(umasks[u]));
            uint64_t* dst = bv8 + static_cast<size_t>(uwids[u]) * 8;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), mv));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + 4),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)), mv));
          }
        } else {
          const __m256i klo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.lo[cm]));
          const __m256i khi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kt.hi[cm]));
          for (int32_t u = u0; u < u1; ++u) {
            const __m256i mv = _mm256_set1_epi64x(static_cast<int64_t>(umasks[u]));
            uint64_t* dst = bv8 + static_cast<size_t>(uwids[u]) * 8;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                                 _mm256_or_si256(mv, klo)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + 4),
                _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 4)),
                                 _mm256_or_si256(mv, khi)));
          }
        }
        ++idx;
      }
    }
  }

  // Accumulate 8 exit leaf outputs per tree.
  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const uint64_t* wptr = bv8 + static_cast<size_t>(t) * 8;
      out_sums8[0] += tl[CountTrailingZeros64(wptr[0])];
      out_sums8[1] += tl[CountTrailingZeros64(wptr[1])];
      out_sums8[2] += tl[CountTrailingZeros64(wptr[2])];
      out_sums8[3] += tl[CountTrailingZeros64(wptr[3])];
      out_sums8[4] += tl[CountTrailingZeros64(wptr[4])];
      out_sums8[5] += tl[CountTrailingZeros64(wptr[5])];
      out_sums8[6] += tl[CountTrailingZeros64(wptr[6])];
      out_sums8[7] += tl[CountTrailingZeros64(wptr[7])];
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const int base_w = woff[t];
      const int nw = nws[t];
      for (int lane = 0; lane < 8; ++lane) {
        for (int w = 0; w < nw; ++w) {
          const uint64_t word = bv8[static_cast<size_t>(base_w + w) * 8 + lane];
          if (word != 0ULL) {
            out_sums8[lane] += tl[(w << 6) + CountTrailingZeros64(word)];
            break;
          }
        }
      }
    }
  }
}

#else

inline bool CpuSupportsAvx2() { return false; }

#endif

}  // namespace

std::unique_ptr<QuickScorerModel> CompressQuickScorer(
    const GBDT& gbdt,
    const QuickScorerConfig& config,
    QuickScorerStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();

  if (GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("QuickScorer compressor does not support linear_tree models.");
  }
  if (GBDTAccess::NumTreePerIteration(gbdt) != 1 || GBDTAccess::LeafValueDim(gbdt) != 1) {
    Log::Fatal(
        "QuickScorer compressor currently supports single-output models "
        "(binary classification or regression), got num_tree_per_iteration=%d, leaf_value_dim=%d.",
        GBDTAccess::NumTreePerIteration(gbdt), GBDTAccess::LeafValueDim(gbdt));
  }

  const auto& models = GBDTAccess::Models(gbdt);
  const int num_trees = static_cast<int>(models.size());
  const int num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt) + 1);

  QuickScorerStats stats;
  stats.variant = static_cast<int>(config.variant);
  stats.original_num_trees = num_trees;

  auto model = std::unique_ptr<QuickScorerModel>(new QuickScorerModel());
  model->num_features_ = num_features;
  model->embedded_transform_.InitFromBoosting(gbdt, num_features);
  model->variant_ = config.variant;
  model->average_divisor_ =
      (GBDTAccess::AverageOutput(gbdt) && num_trees > 0) ? static_cast<double>(num_trees) : 1.0;
  if (GBDTAccess::Objective(gbdt) != nullptr) {
    model->objective_str_ = GBDTAccess::Objective(gbdt)->ToString();
    model->objective_.reset(ObjectiveFunction::CreateObjectiveFunction(model->objective_str_));
  }

  std::vector<const Tree*> active_trees;
  active_trees.reserve(static_cast<size_t>(num_trees));
  std::vector<uint8_t> feat_seen(static_cast<size_t>(num_features), 0);

  for (int t = 0; t < num_trees; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    if (TreeAccess::NumCat(tree) > 0) {
      Log::Fatal("QuickScorer compressor does not support categorical splits (tree %d).", t);
    }
    if (TreeAccess::NumOblique(tree) > 0) {
      Log::Fatal("QuickScorer compressor does not support oblique splits (tree %d).", t);
    }
    const int nl = TreeAccess::NumLeaves(tree);
    const int ni = std::max(0, nl - 1);
    stats.original_num_leaves += nl;
    stats.original_num_nodes += nl + ni;
    stats.original_max_depth = std::max(stats.original_max_depth, TreeAccess::ComputeTreeDepth(tree));

    if (nl <= 1) {
      model->constant_bias_ += TreeAccess::LeafValues(tree)[0];
      continue;
    }
    if (nl <= 64) {
      ++stats.num_single_word_trees;
    } else {
      ++stats.num_wide_trees;
    }
    const auto& sf = TreeAccess::SplitFeature(tree);
    for (int i = 0; i < ni; ++i) {
      const int f = sf[static_cast<size_t>(i)];
      if (f >= 0 && f < num_features) {
        feat_seen[static_cast<size_t>(f)] = 1;
      }
    }
    active_trees.push_back(&tree);
  }

  for (uint8_t s : feat_seen) {
    stats.active_features += static_cast<int>(s);
  }

  // Partition into cache-friendly blocks (single-word trees grouped separately from wide trees
  // so 64-bit trees always take the fastest single-word hot path!).
  std::vector<const Tree*> single_trees;
  std::vector<const Tree*> wide_trees;
  for (const Tree* tp : active_trees) {
    if (TreeAccess::NumLeaves(*tp) <= 64) {
      single_trees.push_back(tp);
    } else {
      wide_trees.push_back(tp);
    }
  }

  const int bs = std::max(1, config.block_size);
  auto emit_blocks = [&](const std::vector<const Tree*>& src, int max_per_block) {
    for (size_t pos = 0; pos < src.size(); pos += static_cast<size_t>(max_per_block)) {
      const size_t end = std::min(src.size(), pos + static_cast<size_t>(max_per_block));
      std::vector<const Tree*> slice(src.begin() + static_cast<ptrdiff_t>(pos),
                                     src.begin() + static_cast<ptrdiff_t>(end));
      QuickScorerBlock blk;
      BuildBlock(slice, &blk, &stats.total_splits, &stats.unique_thresholds,
                 &stats.total_mask_updates);
      model->blocks_.push_back(std::move(blk));
    }
  };
  emit_blocks(single_trees, bs);
  emit_blocks(wide_trees, std::max(1, bs / 4));

  stats.num_blocks = static_cast<int>(model->blocks_.size());
  stats.used_avx2 = (config.variant != QuickScorerVariant::kQuickScorer) && CpuSupportsAvx2();
  stats.memory_bytes = model->MemoryBytes();
  stats.compress_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  model->stats_ = stats;

  if (out_stats != nullptr) {
    *out_stats = stats;
  }
  return model;
}

int64_t QuickScorerModel::MemoryBytes() const {
  int64_t bytes = 0;
  for (const auto& b : blocks_) {
    bytes += static_cast<int64_t>(b.leaf_values.size() * sizeof(double));
    bytes += static_cast<int64_t>(b.active_features.size() * sizeof(int32_t));
    if (variant_ == QuickScorerVariant::kRapidScorer) {
      bytes += static_cast<int64_t>(b.merged_thr_f32.size() * sizeof(float));
      bytes += static_cast<int64_t>(b.merged_upd_f32_begin.size() * sizeof(int32_t));
      bytes += static_cast<int64_t>(b.merged_upd_f32_wid.size() * sizeof(uint16_t));
      bytes += static_cast<int64_t>(b.merged_upd_f32_mask.size() * sizeof(uint64_t));
    } else {
      bytes += static_cast<int64_t>(b.thresholds_f32.size() * sizeof(float));
      bytes += static_cast<int64_t>(b.entry_word_id.size() * sizeof(uint16_t));
      bytes += static_cast<int64_t>(b.entry_mask.size() * sizeof(uint64_t));
    }
  }
  return bytes;
}

void QuickScorerModel::PredictFloat32(const float* data,
                                      int64_t num_rows,
                                      int num_cols,
                                      bool raw_score,
                                      int num_threads,
                                      double* out) const {
  if (num_rows <= 0) return;
  std::vector<float> expanded;
  if (embedded_transform_.ResolveAndValidate(num_cols, "QuickScorer predict")) {
    embedded_transform_.ExpandMatrixFloat(data, num_rows, num_cols, num_threads, &expanded);
    data = expanded.data();
    num_cols = num_features_;
  }
  int max_words = 1;
  for (const auto& b : blocks_) {
    if (b.total_words > max_words) max_words = b.total_words;
  }

  const bool use_merged = (variant_ == QuickScorerVariant::kRapidScorer);
  const bool use_avx2 =
      (variant_ != QuickScorerVariant::kQuickScorer) && CpuSupportsAvx2();
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;
  const double bias = constant_bias_;
  const int n_blocks = static_cast<int>(blocks_.size());

  auto run_range = [&](int64_t r_begin, int64_t r_end) {
    std::vector<uint64_t> bv(static_cast<size_t>(max_words) * 8);
    int64_t r = r_begin;
#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (use_avx2) {
      for (; r + 8 <= r_end; r += 8) {
        double sums[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
        const float* base = data + r * static_cast<int64_t>(num_cols);
        for (int b = 0; b < n_blocks; ++b) {
          EvalBlockAvx2Batch8F32(blocks_[static_cast<size_t>(b)], base, num_cols,
                                 use_merged, bv.data(), sums);
        }
        for (int l = 0; l < 8; ++l) {
          double s = sums[l] * inv_avg;
          if (obj != nullptr) {
            double c = 0.0;
            obj->ConvertOutput(&s, &c);
            out[r + l] = c;
          } else {
            out[r + l] = s;
          }
        }
      }
    }
#else
    (void)use_avx2;
#endif
    for (; r < r_end; ++r) {
      const float* row = data + r * static_cast<int64_t>(num_cols);
      double s = bias;
      for (int b = 0; b < n_blocks; ++b) {
        s += EvalBlockScalarF32(blocks_[static_cast<size_t>(b)], row, use_merged, bv.data());
      }
      s *= inv_avg;
      if (obj != nullptr) {
        double c = 0.0;
        obj->ConvertOutput(&s, &c);
        out[r] = c;
      } else {
        out[r] = s;
      }
    }
  };

  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (nthreads <= 1 || num_rows < 256) {
    run_range(0, num_rows);
    return;
  }

  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int nt = omp_get_num_threads();
#else
    const int nt = 1;
#endif
    const int64_t chunk = (num_rows + nt - 1) / nt;
    const int64_t r0 = std::min(num_rows, static_cast<int64_t>(tid) * chunk);
    const int64_t r1 = std::min(num_rows, r0 + chunk);
    if (r0 < r1) {
      run_range(r0, r1);
    }
  }
}

void QuickScorerModel::PredictFloat64(const double* data,
                                      int64_t num_rows,
                                      int num_cols,
                                      bool raw_score,
                                      int num_threads,
                                      double* out) const {
  if (num_rows <= 0) return;
  std::vector<double> expanded;
  if (embedded_transform_.ResolveAndValidate(num_cols, "QuickScorer predict")) {
    embedded_transform_.ExpandMatrixDouble(data, num_rows, num_cols, num_threads, &expanded);
    data = expanded.data();
    num_cols = num_features_;
  }
  int max_words = 1;
  for (const auto& b : blocks_) {
    if (b.total_words > max_words) max_words = b.total_words;
  }
  const bool use_merged = (variant_ == QuickScorerVariant::kRapidScorer);
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;
  const double bias = constant_bias_;
  const int n_blocks = static_cast<int>(blocks_.size());

  auto run_range = [&](int64_t r_begin, int64_t r_end) {
    std::vector<uint64_t> bv(static_cast<size_t>(max_words));
    for (int64_t r = r_begin; r < r_end; ++r) {
      const double* row = data + r * static_cast<int64_t>(num_cols);
      double s = bias;
      for (int b = 0; b < n_blocks; ++b) {
        s += EvalBlockScalarF64(blocks_[static_cast<size_t>(b)], row, use_merged, bv.data());
      }
      s *= inv_avg;
      if (obj != nullptr) {
        double c = 0.0;
        obj->ConvertOutput(&s, &c);
        out[r] = c;
      } else {
        out[r] = s;
      }
    }
  };

  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (nthreads <= 1 || num_rows < 256) {
    run_range(0, num_rows);
    return;
  }

  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int nt = omp_get_num_threads();
#else
    const int nt = 1;
#endif
    const int64_t chunk = (num_rows + nt - 1) / nt;
    const int64_t r0 = std::min(num_rows, static_cast<int64_t>(tid) * chunk);
    const int64_t r1 = std::min(num_rows, r0 + chunk);
    if (r0 < r1) {
      run_range(r0, r1);
    }
  }
}

}  // namespace Compressor
}  // namespace Falcata
