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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#include <arm_sve.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#define FALCATA_QS_SVE_PROTOTYPE 1
#endif

#ifndef FALCATA_QS_HAS_X86
#if defined(__x86_64__) || defined(_M_X64)
#define FALCATA_QS_HAS_X86 1
#else
#define FALCATA_QS_HAS_X86 0
#endif
#endif
#if FALCATA_QS_HAS_X86
#include <immintrin.h>
#endif

#include "../boosting/gbdt.h"
#include "../c_api_predict_batch_threads.hpp"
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
  const double raw_thr64 = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const uint8_t dl = (dt & kDefaultLeftMask) ? 1u : 0u;
  const uint8_t mt = Tree::GetMissingType(dt);
  double thr64 = raw_thr64;
  float thr32 = FloatThresholdBelow(raw_thr64);
  if (std::fabs(raw_thr64) <= kZeroThreshold) {
    // Exact folding of PrepareDenseRow |x| <= kZeroThreshold sanitization into the
    // threshold itself (matching FlatForestF32 / FPGA IR) with zero runtime overhead.
    const bool zero_left = (mt == MissingType::Zero) ? (dl != 0) : (0.0 <= raw_thr64);
    thr64 = zero_left
                ? kZeroThreshold
                : std::nextafter(-kZeroThreshold, -std::numeric_limits<double>::infinity());
    thr32 = zero_left
                ? static_cast<float>(kZeroThreshold)
                : std::nextafter(-static_cast<float>(kZeroThreshold),
                                 -std::numeric_limits<float>::infinity());
  }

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

    if (nl <= 1) {
      // Constant (1-leaf) tree: no splits; bv[cur_word] stays ~0ULL so ctz == 0 selects leaf 0
      // at this tree's exact original position in the accumulation order.
      blk->leaf_values.push_back(TreeAccess::LeafValues(tree)[0]);
    } else {
      std::vector<double> t_leaves;
      t_leaves.reserve(static_cast<size_t>(nl));
      int mn = 0, mx = 0;
      ExtractTreeDfs(tree, 0, cur_word, &t_leaves, &raw_splits, &mn, &mx);
      blk->leaf_values.insert(blk->leaf_values.end(), t_leaves.begin(), t_leaves.end());
    }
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

#ifdef FALCATA_QS_SVE_PROTOTYPE
// Opt in before first prediction. The generic translation unit retains the baseline ISA.
bool UseSVEThresholds() {
  static const bool enabled = [] {
    const char* value = std::getenv("FALCATA_EXPERIMENTAL_QS_SVE");
    return value && std::strcmp(value, "1") == 0 && (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
  }();
  return enabled;
}

// Thresholds are sorted. Count only the leading matches and never read past this feature's sentinel.
__attribute__((target("+sve"), noinline))
int32_t ThresholdEndSVE(const float* thresholds, int32_t begin, int32_t end, float value) {
  while (begin < end) {
    const svbool_t active = svwhilelt_b32(begin, end);
    const svbool_t less = svcmplt_n_f32(active, svld1_f32(active, thresholds + begin), value);
    const svbool_t prefix = svbrkb_z(active, svnot_z(active, less));
    const int32_t count = static_cast<int32_t>(svcntp_b32(active, prefix));
    begin += count;
    if (count < static_cast<int32_t>(svcntw())) {
      break;
    }
  }
  return begin;
}
#endif

// Evaluate one block on a single float32 row (QuickScorer scalar path).
// When WritePerTree == false, accumulates directly into *out_ptr in exact tree order.
// When WritePerTree == true, stores per-tree leaf values into out_ptr[0..blk.num_trees-1].
template <bool WritePerTree>
inline void EvalBlockScalarF32Impl(const QuickScorerBlock& blk,
                                   const float* row,
                                   bool use_merged,
                                   [[maybe_unused]] bool use_sve,
                                   uint64_t* bv,
                                   double* out_ptr) {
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
#ifdef FALCATA_QS_SVE_PROTOTYPE
      if (use_sve) {
        const int32_t end = fi + 1 < n_af ? fbeg[fi + 1] : static_cast<int32_t>(blk.thresholds_f32.size());
        const int32_t stop = ThresholdEndSVE(thrs, fbeg[fi], end, v);
        for (int32_t idx = fbeg[fi]; idx < stop; ++idx) {
          bv[wids[idx]] &= masks[idx];
        }
        continue;
      }
#endif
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

  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    if constexpr (WritePerTree) {
      for (int t = 0; t < T; ++t) {
        out_ptr[t] = leaves[loff[t] + CountTrailingZeros64(bv[t])];
      }
    } else {
      double sum = *out_ptr;
      for (int t = 0; t < T; ++t) {
        sum += leaves[loff[t] + CountTrailingZeros64(bv[t])];
      }
      *out_ptr = sum;
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    if constexpr (WritePerTree) {
      for (int t = 0; t < T; ++t) {
        const int base_w = woff[t];
        const int nw = nws[t];
        double lv = 0.0;
        for (int w = 0; w < nw; ++w) {
          const uint64_t word = bv[base_w + w];
          if (word != 0ULL) {
            lv = leaves[loff[t] + (w << 6) + CountTrailingZeros64(word)];
            break;
          }
        }
        out_ptr[t] = lv;
      }
    } else {
      double sum = *out_ptr;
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
      *out_ptr = sum;
    }
  }
}

inline void EvalBlockScalarF64(const QuickScorerBlock& blk,
                               const double* row,
                               bool use_merged,
                               uint64_t* bv,
                               double* out_sum) {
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

  double sum = *out_sum;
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
  *out_sum = sum;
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

// Branchless 8-row AVX2 kernel reading from an L1-resident column-major feature tile
// x_t[compact_feat * tile_stride + row_offset .. +7].
// When WritePerTree == false, accumulates directly into out_ptr[0..7] in tree order.
// When WritePerTree == true, stores out_ptr[t * 8 + lane] for each tree t in the block.
template <bool WritePerTree>
__attribute__((target("avx2")))
void EvalBlockAvx2Batch8TransposedF32(const QuickScorerBlock& blk,
                                      const float* x_t,
                                      int tile_stride,
                                      int row_offset,
                                      bool use_merged,
                                      uint64_t* bv8,
                                      double* out_ptr) {
  const int W = blk.total_words;
  const __m256i all_ones = _mm256_set1_epi64x(-1LL);
  for (int w = 0; w < W; ++w) {
    uint64_t* dst = bv8 + static_cast<size_t>(w) * 8;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), all_ones);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), all_ones);
  }

  const Align64KeepTables& kt = GetKeepTables();
  const int n_af = static_cast<int>(blk.active_compact_features.size());
  const int32_t* compact_afs = blk.active_compact_features.data();

  if (!use_merged) {
    const int32_t* fbeg = blk.feat_entry_begin.data();
    const float* thrs = blk.thresholds_f32.data();
    const uint16_t* wids = blk.entry_word_id.data();
    const uint64_t* masks = blk.entry_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const float* col_ptr =
          x_t + static_cast<size_t>(compact_afs[fi]) * static_cast<size_t>(tile_stride) + row_offset;
      __m256 xv = _mm256_loadu_ps(col_ptr);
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
    const int32_t* fbeg = blk.feat_merged_f32_begin.data();
    const float* thrs = blk.merged_thr_f32.data();
    const int32_t* ubeg = blk.merged_upd_f32_begin.data();
    const uint16_t* uwids = blk.merged_upd_f32_wid.data();
    const uint64_t* umasks = blk.merged_upd_f32_mask.data();
    for (int fi = 0; fi < n_af; ++fi) {
      const float* col_ptr =
          x_t + static_cast<size_t>(compact_afs[fi]) * static_cast<size_t>(tile_stride) + row_offset;
      __m256 xv = _mm256_loadu_ps(col_ptr);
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

  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const uint64_t* wptr = bv8 + static_cast<size_t>(t) * 8;
      if constexpr (WritePerTree) {
        double* dst = out_ptr + static_cast<size_t>(t) * 8;
        dst[0] = tl[CountTrailingZeros64(wptr[0])];
        dst[1] = tl[CountTrailingZeros64(wptr[1])];
        dst[2] = tl[CountTrailingZeros64(wptr[2])];
        dst[3] = tl[CountTrailingZeros64(wptr[3])];
        dst[4] = tl[CountTrailingZeros64(wptr[4])];
        dst[5] = tl[CountTrailingZeros64(wptr[5])];
        dst[6] = tl[CountTrailingZeros64(wptr[6])];
        dst[7] = tl[CountTrailingZeros64(wptr[7])];
      } else {
        out_ptr[0] += tl[CountTrailingZeros64(wptr[0])];
        out_ptr[1] += tl[CountTrailingZeros64(wptr[1])];
        out_ptr[2] += tl[CountTrailingZeros64(wptr[2])];
        out_ptr[3] += tl[CountTrailingZeros64(wptr[3])];
        out_ptr[4] += tl[CountTrailingZeros64(wptr[4])];
        out_ptr[5] += tl[CountTrailingZeros64(wptr[5])];
        out_ptr[6] += tl[CountTrailingZeros64(wptr[6])];
        out_ptr[7] += tl[CountTrailingZeros64(wptr[7])];
      }
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const int base_w = woff[t];
      const int nw = nws[t];
      for (int lane = 0; lane < 8; ++lane) {
        double lv = 0.0;
        for (int w = 0; w < nw; ++w) {
          const uint64_t word = bv8[static_cast<size_t>(base_w + w) * 8 + lane];
          if (word != 0ULL) {
            lv = tl[(w << 6) + CountTrailingZeros64(word)];
            break;
          }
        }
        if constexpr (WritePerTree) {
          out_ptr[static_cast<size_t>(t) * 8 + lane] = lv;
        } else {
          out_ptr[lane] += lv;
        }
      }
    }
  }
}

// Branchless 8-row AVX2 kernel for v-QuickScorer (use_merged=false) & RapidScorer (use_merged=true).
template <bool WritePerTree>
__attribute__((target("avx2")))
void EvalBlockAvx2Batch8F32(const QuickScorerBlock& blk,
                            const float* rows_base,
                            int num_cols,
                            bool use_merged,
                            uint64_t* bv8,
                            double* out_ptr) {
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

  // Accumulate or emit 8 exit leaf outputs per tree.
  const int T = blk.num_trees;
  const double* leaves = blk.leaf_values.data();
  const int32_t* loff = blk.tree_leaf_offset.data();
  if (blk.all_single_word) {
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const uint64_t* wptr = bv8 + static_cast<size_t>(t) * 8;
      if constexpr (WritePerTree) {
        double* dst = out_ptr + static_cast<size_t>(t) * 8;
        dst[0] = tl[CountTrailingZeros64(wptr[0])];
        dst[1] = tl[CountTrailingZeros64(wptr[1])];
        dst[2] = tl[CountTrailingZeros64(wptr[2])];
        dst[3] = tl[CountTrailingZeros64(wptr[3])];
        dst[4] = tl[CountTrailingZeros64(wptr[4])];
        dst[5] = tl[CountTrailingZeros64(wptr[5])];
        dst[6] = tl[CountTrailingZeros64(wptr[6])];
        dst[7] = tl[CountTrailingZeros64(wptr[7])];
      } else {
        out_ptr[0] += tl[CountTrailingZeros64(wptr[0])];
        out_ptr[1] += tl[CountTrailingZeros64(wptr[1])];
        out_ptr[2] += tl[CountTrailingZeros64(wptr[2])];
        out_ptr[3] += tl[CountTrailingZeros64(wptr[3])];
        out_ptr[4] += tl[CountTrailingZeros64(wptr[4])];
        out_ptr[5] += tl[CountTrailingZeros64(wptr[5])];
        out_ptr[6] += tl[CountTrailingZeros64(wptr[6])];
        out_ptr[7] += tl[CountTrailingZeros64(wptr[7])];
      }
    }
  } else {
    const int32_t* woff = blk.tree_word_offset.data();
    const int32_t* nws = blk.tree_num_words.data();
    for (int t = 0; t < T; ++t) {
      const double* tl = leaves + loff[t];
      const int base_w = woff[t];
      const int nw = nws[t];
      for (int lane = 0; lane < 8; ++lane) {
        double lv = 0.0;
        for (int w = 0; w < nw; ++w) {
          const uint64_t word = bv8[static_cast<size_t>(base_w + w) * 8 + lane];
          if (word != 0ULL) {
            lv = tl[(w << 6) + CountTrailingZeros64(word)];
            break;
          }
        }
        if constexpr (WritePerTree) {
          out_ptr[static_cast<size_t>(t) * 8 + lane] = lv;
        } else {
          out_ptr[lane] += lv;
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

    if (nl <= 0) {
      continue;
    }
    if (nl <= 64) {
      ++stats.num_single_word_trees;
    } else {
      ++stats.num_wide_trees;
    }
    if (ni > 0) {
      const auto& sf = TreeAccess::SplitFeature(tree);
      for (int i = 0; i < ni; ++i) {
        const int f = sf[static_cast<size_t>(i)];
        if (f >= 0 && f < num_features) {
          feat_seen[static_cast<size_t>(f)] = 1;
        }
      }
    }
    active_trees.push_back(&tree);
  }

  std::vector<int32_t> feat_to_compact(static_cast<size_t>(num_features), -1);
  for (int f = 0; f < num_features; ++f) {
    if (feat_seen[static_cast<size_t>(f)] != 0) {
      feat_to_compact[static_cast<size_t>(f)] =
          static_cast<int32_t>(model->model_active_features_.size());
      model->model_active_features_.push_back(f);
      ++stats.active_features;
    }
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

  // When block_size <= 0 (auto), choose an L1/L2-friendly single-word tree chunk size
  // (64 default; 128 for >=512 trees & >=24 active features; 256 for >=1024 & >=48) to reduce
  // per-block feature-loop overhead on large wide forests. Explicit block_size > 0 is honored as-is.
  const bool auto_bs = (config.block_size <= 0);
  const int bs_base = auto_bs ? 64 : config.block_size;
  int bs = bs_base;
  if (auto_bs) {
    if (single_trees.size() >= 1024 && stats.active_features >= 48) {
      bs = 256;
    } else if (single_trees.size() >= 512 && stats.active_features >= 24) {
      bs = 128;
    }
  }
  auto emit_blocks = [&](const std::vector<const Tree*>& src, int max_per_block) {
    for (size_t pos = 0; pos < src.size(); pos += static_cast<size_t>(max_per_block)) {
      const size_t end = std::min(src.size(), pos + static_cast<size_t>(max_per_block));
      std::vector<const Tree*> slice(src.begin() + static_cast<ptrdiff_t>(pos),
                                     src.begin() + static_cast<ptrdiff_t>(end));
      QuickScorerBlock blk;
      BuildBlock(slice, &blk, &stats.total_splits, &stats.unique_thresholds,
                 &stats.total_mask_updates);
      blk.active_compact_features.resize(blk.active_features.size());
      for (size_t fi = 0; fi < blk.active_features.size(); ++fi) {
        blk.active_compact_features[fi] =
            feat_to_compact[static_cast<size_t>(blk.active_features[fi])];
      }
      model->blocks_.push_back(std::move(blk));
    }
  };
  emit_blocks(single_trees, bs);
  emit_blocks(wide_trees, std::max(1, bs_base / 4));
  model->BuildRoundingGroups();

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

void QuickScorerModel::BuildRoundingGroups() {
  std::vector<std::vector<double>> thresholds(model_active_features_.size());
  for (const auto& blk : blocks_) {
    for (size_t fi = 0; fi < blk.active_features.size(); ++fi) {
      auto& dst = thresholds[static_cast<size_t>(blk.active_compact_features[fi])];
      for (size_t k = static_cast<size_t>(blk.feat_entry_begin[fi]); std::isfinite(blk.thresholds_f64[k]); ++k) {
        dst.push_back(blk.thresholds_f64[k]);
      }
    }
  }
  rounding_groups_.clear();
  rounding_group_begin_.assign(1, 0);
  for (auto& feature_thresholds : thresholds) {
    std::sort(feature_thresholds.begin(), feature_thresholds.end());
    for (size_t i = 0; i < feature_thresholds.size();) {
      const float below = FloatThresholdBelow(feature_thresholds[i]);
      size_t j = i + 1;
      while (j < feature_thresholds.size() && FloatThresholdBelow(feature_thresholds[j]) == below) {
        ++j;
      }
      if (feature_thresholds[j - 1] > static_cast<double>(below)) {
        rounding_groups_.push_back({below, feature_thresholds[i], feature_thresholds[j - 1]});
      }
      i = j;
    }
    rounding_group_begin_.push_back(static_cast<int32_t>(rounding_groups_.size()));
  }
}

bool QuickScorerModel::RoundRowToFloat32(const double* row, float* out) const {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  for (size_t cf = 0; cf < model_active_features_.size(); ++cf) {
    const int32_t feature = model_active_features_[cf];
    const double v = row[feature];
    if (std::isnan(v)) {
      out[feature] = std::numeric_limits<float>::quiet_NaN();
      continue;
    }
    if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
      return false;
    }
    const float nearest = static_cast<float>(v);
    if (static_cast<double>(nearest) == v) {
      out[feature] = nearest;
      continue;
    }
    const bool rounded_up = static_cast<double>(nearest) > v;
    const float below = rounded_up ? std::nextafter(nearest, -kInf) : nearest;
    float rounded = rounded_up ? nearest : std::nextafter(nearest, kInf);
    const auto begin = rounding_groups_.begin() + rounding_group_begin_[cf];
    const auto end = rounding_groups_.begin() + rounding_group_begin_[cf + 1];
    const auto group = std::lower_bound(begin, end, below,
                                        [](const RoundingGroup& g, float value) { return g.below < value; });
    if (group != end && group->below == below && v <= group->max_threshold) {
      if (v > group->min_threshold) {
        return false;  // thresholds on both sides of v share one float32
      }
      rounded = below;
    }
    // the kernels treat |x| <= kZeroThreshold as zero: rounding must not move a value into that range
    if (std::fabs(static_cast<double>(rounded)) <= kZeroThreshold && std::fabs(v) > kZeroThreshold) {
      return false;
    }
    out[feature] = rounded;
  }
  return true;
}

int64_t QuickScorerModel::MemoryBytes() const {
  int64_t bytes = static_cast<int64_t>(model_active_features_.size() * sizeof(int32_t));
  bytes += static_cast<int64_t>(rounding_group_begin_.size() * sizeof(int32_t));
  bytes += static_cast<int64_t>(rounding_groups_.size() * sizeof(RoundingGroup));
  for (const auto& b : blocks_) {
    bytes += static_cast<int64_t>(b.leaf_values.size() * sizeof(double));
    bytes += static_cast<int64_t>(b.active_features.size() * sizeof(int32_t));
    bytes += static_cast<int64_t>(b.active_compact_features.size() * sizeof(int32_t));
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
  PredictFloat32Features(data, num_rows, num_cols, raw_score, num_threads, out);
}

void QuickScorerModel::PredictFloat32Features(const float* data,
                                              int64_t num_rows,
                                              int num_cols,
                                              bool raw_score,
                                              int num_threads,
                                              double* out) const {
  int max_words = 1;
  for (const auto& b : blocks_) {
    if (b.total_words > max_words) max_words = b.total_words;
  }

  const bool use_merged = (variant_ == QuickScorerVariant::kRapidScorer);
#ifdef FALCATA_QS_SVE_PROTOTYPE
  const bool use_sve = !use_merged && UseSVEThresholds();
  if (use_sve) {
    Log::Debug("QuickScorer float32: SVE threshold predicates");
  }
#else
  constexpr bool use_sve = false;
#endif
  const bool use_avx2 =
      (variant_ != QuickScorerVariant::kQuickScorer) && CpuSupportsAvx2();
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;
  const double bias = constant_bias_;
  const int n_blocks = static_cast<int>(blocks_.size());
  const int64_t stride = static_cast<int64_t>(num_cols);

#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
  const int n_active = static_cast<int>(model_active_features_.size());
  const int32_t* active_feats = model_active_features_.data();
  // Choose an L1-friendly super-tile row count (multiple of 8) so the transposed
  // active-feature buffer fits in ~32 KB L1D and each tree block stays L2-hot across
  // all 8-row AVX2 batches in the super-tile.
  const bool can_transpose = (n_active > 0 && n_active <= 1024 && n_blocks >= 2);
  int max_tile_rows = 64;
  if (can_transpose) {
    const int by_l1 = (32768 / (n_active * static_cast<int>(sizeof(float)))) & ~7;
    max_tile_rows = std::max(8, std::min(128, by_l1));
  }
#endif

  auto finalize_row = [&](int64_t r_idx, double raw_sum) {
    double s = raw_sum * inv_avg;
    if (obj != nullptr) {
      double c = 0.0;
      obj->ConvertOutput(&s, &c);
      out[r_idx] = c;
    } else {
      out[r_idx] = s;
    }
  };

  auto run_range = [&](int64_t r_begin, int64_t r_end) {
    std::vector<uint64_t> bv(static_cast<size_t>(max_words) * 8);
    int64_t r = r_begin;
#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (use_avx2) {
      const int64_t n_aligned = (r_end - r_begin) & ~int64_t{7};
      if (n_aligned > 0) {
        const int tile_cap = static_cast<int>(std::min<int64_t>(n_aligned, max_tile_rows));
        std::vector<double> tile_sums(static_cast<size_t>(tile_cap));
        std::vector<float> x_t;
        const bool use_transpose = can_transpose && (tile_cap >= 16 || n_blocks >= 4);
        if (use_transpose) {
          x_t.resize(static_cast<size_t>(n_active) * static_cast<size_t>(tile_cap));
        }

        for (int64_t tr = r_begin; tr < r_begin + n_aligned; tr += tile_cap) {
          const int tn = static_cast<int>(std::min<int64_t>(tile_cap, r_begin + n_aligned - tr));
          std::fill(tile_sums.begin(), tile_sums.begin() + tn, bias);

          if (use_transpose) {
            // Sequential row reads -> L1-resident column-major active-feature tile.
            for (int lr = 0; lr < tn; ++lr) {
              const float* row = data + (tr + lr) * stride;
              for (int cf = 0; cf < n_active; ++cf) {
                x_t[static_cast<size_t>(cf) * static_cast<size_t>(tn) + static_cast<size_t>(lr)] =
                    row[active_feats[cf]];
              }
            }
            // Block-outer / 8-row-inner: keep each tree block L2-hot across all tn/8 batches.
            for (int b = 0; b < n_blocks; ++b) {
              const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
              for (int off = 0; off < tn; off += 8) {
                EvalBlockAvx2Batch8TransposedF32<false>(
                    blk, x_t.data(), tn, off, use_merged, bv.data(), tile_sums.data() + off);
              }
            }
          } else {
            for (int b = 0; b < n_blocks; ++b) {
              const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
              for (int off = 0; off < tn; off += 8) {
                const float* base = data + (tr + off) * stride;
                EvalBlockAvx2Batch8F32<false>(
                    blk, base, num_cols, use_merged, bv.data(), tile_sums.data() + off);
              }
            }
          }

          for (int lr = 0; lr < tn; ++lr) {
            finalize_row(tr + lr, tile_sums[static_cast<size_t>(lr)]);
          }
        }
        r = r_begin + n_aligned;
      }
    }
#else
    (void)use_avx2;
#endif
    // Scalar tail (or non-AVX2): tile block-outer while preserving exact tree accumulation order.
    const int64_t rem = r_end - r;
    if (rem > 0) {
      const int kScalarTile = 32;
      double s_sums[kScalarTile];
      for (int64_t tr = r; tr < r_end; tr += kScalarTile) {
        const int tn = static_cast<int>(std::min<int64_t>(kScalarTile, r_end - tr));
        for (int lr = 0; lr < tn; ++lr) s_sums[lr] = bias;
        for (int b = 0; b < n_blocks; ++b) {
          const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
          for (int lr = 0; lr < tn; ++lr) {
            const float* row = data + (tr + lr) * stride;
            EvalBlockScalarF32Impl<false>(blk, row, use_merged, use_sve, bv.data(), &s_sums[lr]);
          }
        }
        for (int lr = 0; lr < tn; ++lr) {
          finalize_row(tr + lr, s_sums[lr]);
        }
      }
    }
  };

  const int nthreads = OMP_RESOLVE_THREADS(num_threads);
  const int64_t active_trees =
      std::max<int64_t>(1, static_cast<int64_t>(stats_.num_single_word_trees) +
                               static_cast<int64_t>(stats_.num_wide_trees));
  if (nthreads <= 1) {
    run_range(0, num_rows);
    return;
  }

  // QuickScorer AVX2 runs ~3x faster per (row x tree) than native scalar traversal.
  // Under futex-sleeping/passive libgomp (probed == kMaxSerialBatchWork), require
  // proportionally more work before waking the team so small batches never regress,
  // while spinning/active runtimes parallelize down to low row-tree counts.
  const bool is_avx2_batch = use_avx2 && (num_rows >= 8);
  const int64_t passive_threshold = is_avx2_batch ? int64_t{65536} : int64_t{32768};
  const bool below_min = (num_rows < kMinSerialBatchWork) &&
                         (num_rows * active_trees < kMinSerialBatchWork);
  if (below_min) {
    run_range(0, num_rows);
    return;
  }
  const bool above_passive =
      (num_rows >= passive_threshold) ||
      (num_rows >= (passive_threshold + active_trees - 1) / active_trees);
  if (!above_passive) {
    const int64_t probed = ProbeSerialBatchWorkThreshold(nthreads);
    const int64_t eff_threshold =
        (probed >= kMaxSerialBatchWork)
            ? passive_threshold
            : (is_avx2_batch ? std::min<int64_t>(passive_threshold, probed * 3) : probed);
    if (num_rows * active_trees < eff_threshold) {
      run_range(0, num_rows);
      return;
    }
  }

  // When block-parallelism can engage strictly more threads than row-tile parallelism
  // (min(nthreads, n_blocks) > n_tiles8), parallelize across tree blocks and reduce
  // per-tree leaf values in exact block/tree order so results are bit-for-bit identical
  // to single-threaded execution regardless of thread count or floating-point cancellation.
  const int64_t n_tiles8 = num_rows / 8;
  const int max_block_threads = std::min(nthreads, n_blocks);
  int32_t total_active_trees = 0;
  for (const auto& b : blocks_) {
    total_active_trees += b.num_trees;
  }
  const bool fits_leaf_buf =
      (total_active_trees > 0) && (num_rows <= int64_t{524288} / total_active_trees);
  const bool use_block_par =
      (n_blocks >= 4) && fits_leaf_buf &&
      ((use_avx2 && n_tiles8 < static_cast<int64_t>(max_block_threads)) ||
       (!use_avx2 && num_rows < static_cast<int64_t>(max_block_threads)));
  if (use_block_par) {
    std::vector<int32_t> block_tree_offset(static_cast<size_t>(n_blocks) + 1, 0);
    for (int b = 0; b < n_blocks; ++b) {
      block_tree_offset[static_cast<size_t>(b + 1)] =
          block_tree_offset[static_cast<size_t>(b)] + blocks_[static_cast<size_t>(b)].num_trees;
    }
#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
    const int64_t bp_tiles8 = use_avx2 ? n_tiles8 : 0;
    const int64_t n_aligned = bp_tiles8 * 8;
    const bool use_avx2_bp = use_avx2 && (n_aligned > 0);
    const bool use_t_bp =
        use_avx2_bp && can_transpose &&
        (n_aligned * static_cast<int64_t>(n_active) * static_cast<int64_t>(sizeof(float)) <= 65536);
    std::vector<float> x_t_small;
    if (use_t_bp) {
      x_t_small.resize(static_cast<size_t>(n_active) * static_cast<size_t>(n_aligned));
      for (int64_t lr = 0; lr < n_aligned; ++lr) {
        const float* row = data + lr * stride;
        for (int cf = 0; cf < n_active; ++cf) {
          x_t_small[static_cast<size_t>(cf) * static_cast<size_t>(n_aligned) + static_cast<size_t>(lr)] =
              row[active_feats[cf]];
        }
      }
    }
    std::vector<double> tile_tree_leaves(
        static_cast<size_t>(bp_tiles8) * static_cast<size_t>(total_active_trees) * 8);
    const int64_t r_scalar_start = n_aligned;
#else
    const int64_t bp_tiles8 = 0;
    const int64_t r_scalar_start = 0;
#endif
    const int64_t n_scalar = num_rows - r_scalar_start;
    std::vector<double> scalar_tree_leaves(
        static_cast<size_t>(n_scalar) * static_cast<size_t>(total_active_trees));
    const int64_t total_reduce_items = bp_tiles8 + n_scalar;

    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
#ifdef _OPENMP
      const int nt = omp_get_num_threads();
#else
      const int nt = 1;
#endif
      const int eff_nt = std::min(nt, n_blocks);
      if (tid < eff_nt) {
        const int b0 = (n_blocks * tid) / eff_nt;
        const int b1 = (n_blocks * (tid + 1)) / eff_nt;
#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
        if (use_avx2_bp) {
          std::vector<uint64_t> bv8(static_cast<size_t>(max_words) * 8);
          for (int b = b0; b < b1; ++b) {
            const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
            const size_t tree_off = static_cast<size_t>(block_tree_offset[static_cast<size_t>(b)]);
            for (int64_t ti = 0; ti < bp_tiles8; ++ti) {
              double* dst = tile_tree_leaves.data() +
                            (static_cast<size_t>(ti) * static_cast<size_t>(total_active_trees) +
                             tree_off) * 8;
              const int off = static_cast<int>(ti * 8);
              if (use_t_bp) {
                EvalBlockAvx2Batch8TransposedF32<true>(
                    blk, x_t_small.data(), static_cast<int>(n_aligned), off, use_merged,
                    bv8.data(), dst);
              } else {
                EvalBlockAvx2Batch8F32<true>(
                    blk, data + static_cast<int64_t>(off) * stride, num_cols, use_merged,
                    bv8.data(), dst);
              }
            }
          }
        }
#endif
        if (n_scalar > 0) {
          std::vector<uint64_t> bv(static_cast<size_t>(max_words));
          for (int b = b0; b < b1; ++b) {
            const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
            const size_t tree_off = static_cast<size_t>(block_tree_offset[static_cast<size_t>(b)]);
            for (int64_t si = 0; si < n_scalar; ++si) {
              double* dst = scalar_tree_leaves.data() +
                            static_cast<size_t>(si) * static_cast<size_t>(total_active_trees) +
                            tree_off;
              EvalBlockScalarF32Impl<true>(
                  blk, data + (r_scalar_start + si) * stride, use_merged, use_sve, bv.data(), dst);
            }
          }
        }
      }

      #pragma omp barrier

      // Phase 2: Reduce each tile / scalar row in exact sequential tree order [0..T-1].
      #pragma omp for schedule(static)
      for (int64_t item = 0; item < total_reduce_items; ++item) {
#if FALCATA_QS_HAS_X86 && (defined(__GNUC__) || defined(__clang__))
        if (item < bp_tiles8) {
          double sums8[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
          const double* base =
              tile_tree_leaves.data() +
              static_cast<size_t>(item) * static_cast<size_t>(total_active_trees) * 8;
          for (int32_t t = 0; t < total_active_trees; ++t) {
            const double* lv = base + static_cast<size_t>(t) * 8;
            sums8[0] += lv[0];
            sums8[1] += lv[1];
            sums8[2] += lv[2];
            sums8[3] += lv[3];
            sums8[4] += lv[4];
            sums8[5] += lv[5];
            sums8[6] += lv[6];
            sums8[7] += lv[7];
          }
          for (int lane = 0; lane < 8; ++lane) {
            finalize_row(item * 8 + lane, sums8[lane]);
          }
          continue;
        }
#endif
        const int64_t si = item - bp_tiles8;
        double s = bias;
        const double* base =
            scalar_tree_leaves.data() +
            static_cast<size_t>(si) * static_cast<size_t>(total_active_trees);
        for (int32_t t = 0; t < total_active_trees; ++t) {
          s += base[t];
        }
        finalize_row(r_scalar_start + si, s);
      }
    }
    return;
  }

  if (use_avx2) {
    // Partition full 8-row AVX2 tiles across threads so no thread gets an unnecessary scalar tail.
    // Floor-based (n_tiles8 * tid) / nt always assigns floor(n_tiles8 / nt) (the minimum tile
    // count) to tid == 0, so assign any trailing (< 8) scalar rows to tid == 0 for balance.
    const int64_t tail_begin = n_tiles8 * 8;
    const bool has_tail = (tail_begin < num_rows);
    if (n_tiles8 == 0) {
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
      const int64_t t0 = (n_tiles8 * tid) / nt;
      const int64_t t1 = (n_tiles8 * (tid + 1)) / nt;
      if (t0 < t1) {
        run_range(t0 * 8, t1 * 8);
      }
      if (has_tail && tid == 0) {
        run_range(tail_begin, num_rows);
      }
    }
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
    const int64_t r0 = (num_rows * tid) / nt;
    const int64_t r1 = (num_rows * (tid + 1)) / nt;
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
  if (variant_ == QuickScorerVariant::kQuickScorer || !CpuSupportsAvx2() || num_rows < 8) {
    PredictFloat64Scalar(data, num_rows, num_cols, raw_score, num_threads, out);
    return;
  }
  // Round the rows to float32 (see RoundingGroup) in chunks of at most 32 MB and run the float32 kernels.
  const int64_t stride = static_cast<int64_t>(num_cols);
  const int64_t max_chunk = (int64_t{32} << 20) / (stride * static_cast<int64_t>(sizeof(float)));
  const int64_t chunk = std::min(num_rows, std::max<int64_t>(1024, max_chunk & ~int64_t{7}));
  const std::unique_ptr<float[]> rounded(new float[static_cast<size_t>(chunk * stride)]);
  std::vector<uint8_t> row_ok(static_cast<size_t>(chunk));
  const int nthreads = OMP_RESOLVE_THREADS(num_threads);
  for (int64_t begin = 0; begin < num_rows; begin += chunk) {
    const int64_t n = std::min(chunk, num_rows - begin);
    const double* rows = data + begin * stride;
    const bool parallel = nthreads > 1 && n * static_cast<int64_t>(model_active_features_.size()) >= 4096;
    #pragma omp parallel for num_threads(nthreads) schedule(static) if (parallel)
    for (int64_t r = 0; r < n; ++r) {
      float* dst = rounded.get() + r * stride;
      row_ok[static_cast<size_t>(r)] = RoundRowToFloat32(rows + r * stride, dst) ? 1 : 0;
      if (row_ok[static_cast<size_t>(r)] == 0) {
        std::fill(dst, dst + stride, 0.0f);  // predicted below
      }
    }
    PredictFloat32Features(rounded.get(), n, num_cols, raw_score, num_threads, out + begin);
    for (int64_t r = 0; r < n; ++r) {
      if (row_ok[static_cast<size_t>(r)] == 0) {
        PredictFloat64Scalar(rows + r * stride, 1, num_cols, raw_score, 1, out + begin + r);
      }
    }
  }
}

void QuickScorerModel::PredictFloat64Scalar(const double* data,
                                            int64_t num_rows,
                                            int num_cols,
                                            bool raw_score,
                                            int num_threads,
                                            double* out) const {
  int max_words = 1;
  for (const auto& b : blocks_) {
    if (b.total_words > max_words) max_words = b.total_words;
  }
  const bool use_merged = (variant_ == QuickScorerVariant::kRapidScorer);
  const ObjectiveFunction* obj = (!raw_score && objective_ != nullptr) ? objective_.get() : nullptr;
  const double inv_avg = (!raw_score && average_divisor_ > 1.0) ? (1.0 / average_divisor_) : 1.0;
  const double bias = constant_bias_;
  const int n_blocks = static_cast<int>(blocks_.size());
  const int64_t stride = static_cast<int64_t>(num_cols);

  auto run_range = [&](int64_t r_begin, int64_t r_end) {
    std::vector<uint64_t> bv(static_cast<size_t>(max_words));
    constexpr int kTile = 32;
    double sums[kTile];
    for (int64_t tr = r_begin; tr < r_end; tr += kTile) {
      const int tn = static_cast<int>(std::min<int64_t>(kTile, r_end - tr));
      for (int lr = 0; lr < tn; ++lr) sums[lr] = bias;
      for (int b = 0; b < n_blocks; ++b) {
        const QuickScorerBlock& blk = blocks_[static_cast<size_t>(b)];
        for (int lr = 0; lr < tn; ++lr) {
          EvalBlockScalarF64(blk, data + (tr + lr) * stride, use_merged, bv.data(), &sums[lr]);
        }
      }
      for (int lr = 0; lr < tn; ++lr) {
        double s = sums[lr] * inv_avg;
        if (obj != nullptr) {
          double c = 0.0;
          obj->ConvertOutput(&s, &c);
          out[tr + lr] = c;
        } else {
          out[tr + lr] = s;
        }
      }
    }
  };

  const int nthreads = OMP_RESOLVE_THREADS(num_threads);
  const int64_t active_trees =
      std::max<int64_t>(1, static_cast<int64_t>(stats_.num_single_word_trees) +
                               static_cast<int64_t>(stats_.num_wide_trees));
  if (nthreads <= 1 || num_rows < 2) {
    run_range(0, num_rows);
    return;
  }
  constexpr int64_t kPassiveScalarThreshold = 32768;
  const bool below_min = (num_rows < kMinSerialBatchWork) &&
                         (num_rows * active_trees < kMinSerialBatchWork);
  if (below_min) {
    run_range(0, num_rows);
    return;
  }
  const bool above_passive =
      (num_rows >= kPassiveScalarThreshold) ||
      (num_rows >= (kPassiveScalarThreshold + active_trees - 1) / active_trees);
  if (!above_passive) {
    const int64_t probed = ProbeSerialBatchWorkThreshold(nthreads);
    const int64_t eff_threshold =
        (probed >= kMaxSerialBatchWork) ? kPassiveScalarThreshold : probed;
    if (num_rows * active_trees < eff_threshold) {
      run_range(0, num_rows);
      return;
    }
  }

  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int nt = omp_get_num_threads();
#else
    const int nt = 1;
#endif
    const int64_t r0 = (num_rows * tid) / nt;
    const int64_t r1 = (num_rows * (tid + 1)) / nt;
    if (r0 < r1) {
      run_range(r0, r1);
    }
  }
}

}  // namespace Compressor
}  // namespace Falcata
