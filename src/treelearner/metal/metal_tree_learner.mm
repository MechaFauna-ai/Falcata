/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_tree_learner.hpp"

#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <Falcata/bin.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../boosting/score_updater.hpp"
#include "../../metal/metal_context.hpp"
#include "../../metal/metal_kernel_profile.hpp"
#include "../cost_effective_gradient_boosting.hpp"
#include "../piecewise_linear_tree.hpp"
#include "metal_advanced_modes.hpp"
#include "metal_kernels.hpp"
#include "metal_leaf_ops.hpp"
#include "metal_oblivious_tree.hpp"
#include "metal_wide_tree_learner.hpp"

namespace Falcata {

namespace {

constexpr const char* kMetalTreeLibKey = "falcata_treelearner_v12";
constexpr size_t kMaxColBinsBytes = 256ULL * 1024ULL * 1024ULL;
// 32-bit histograms bound sum_i |q_i| by the int32 range, so more rows leave fewer integer levels per
// row. Rows are dithered (see kMinUnditheredLevels) before that costs accuracy; this many rows still
// leave about four levels on average.
constexpr data_size_t kMaxI32HistRows = 500000000;
// Below this many levels for the mean row, rounding to the nearest level would bias sums of similar
// rows, so rows round up or down at random with the right expectation.
constexpr double kMinUnditheredLevels = 256.0;
// Below this many levels even unbiased rounding is too coarse: use 64-bit histograms.
constexpr double kMinDitheredLevels = 4.0;
// Histograms skip the rows in a feature's most common bin if at least this share of the rows is there.
constexpr double kMinCommonBinShare = 0.5;
constexpr int kMaxSelectiveDeviceTreeLeaves = 1024;
// The planning kernel holds one level's leaves, at most 2048 (kMaxLevelLeaves), in threadgroup memory.
constexpr int kMaxCompleteDeviceTreeDepth = 12;
// Leaves that round_plan_scores can take (2 * kMaxLevelLeaves).
constexpr uint32_t kMaxPlannedScoreLeaves = 4096;
// Leaf-wise growth by levels may make this many times the splits that the tree keeps (usually less than twice).
constexpr int kBestFirstGrowth = 8;

// Whether num_leaves leaves room for every leaf of a tree of max_depth, so that the GPU can grow whole levels.
inline bool DeviceTreeIsComplete(const Config& config) {
  return config.max_depth > 0 && config.max_depth <= kMaxCompleteDeviceTreeDepth &&
         (1LL << config.max_depth) <= static_cast<int64_t>(config.num_leaves) + 1;
}

// Quantization scales keep 12 significant bits. The GPU rounds sum |gradient| in single precision and the host
// in double: without the last bits both pick the same scale, and so the same integers.
inline double ShortScale(double scale) {
  if (!std::isfinite(scale) || scale <= 0.0) return scale;
  int exponent = 0;
  const double mantissa = std::frexp(scale, &exponent);
  return std::ldexp(std::floor(std::ldexp(mantissa, 12)), exponent - 12);
}

inline double ElapsedUs(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

inline void DoubleToDD(double x, float* hi, float* lo) {
  float h = static_cast<float>(x);
  float l = static_cast<float>(x - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline uint64_t SplitMix64(uint64_t x) {
  uint64_t z = (x + 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Per-row, per-tree dither for int32 gradients with few levels. 32-bit, so that a Metal kernel can
// repeat it exactly.
inline uint32_t DitherHash(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x7FEB352DU;
  x = (x ^ (x >> 15)) * 0x846CA68BU;
  return x ^ (x >> 16);
}

inline uint32_t DitherTreeSeed(uint64_t tree_counter) {
  return DitherHash(static_cast<uint32_t>(tree_counter) + 0x9E3779B9U);
}

inline double SplitMixUnit(uint64_t x) {
  return static_cast<double>(SplitMix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

inline uint64_t HonestMix64Metal(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double HonestLeafOutputMetal(
    double sum_g, double sum_h, data_size_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps) {
  if (cnt <= 0) return parent_out;
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, cnt, parent_out) : 0.0;
  }
  const bool use_max = (max_delta > 0.0);
  const bool use_smooth = (ps > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
}

inline void EnsureSharedBuffer(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (buf == nil) {
      Log::Fatal("MetalTreeLearner: failed to allocate %zu bytes shared MTLBuffer.", need);
    }
  }
}

inline void EnsurePrivateBuffer(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
    if (buf == nil) {
      Log::Fatal("MetalTreeLearner: failed to allocate %zu bytes private MTLBuffer.", need);
    }
  }
}

template <typename VAL_T, bool IS_4BIT>
void DecodeDenseColumn(const void* raw_ptr, data_size_t num_data, uint32_t min_bin,
                       uint32_t max_bin, uint32_t most_freq_bin, uint8_t* dst) {
  const VAL_T* ptr = reinterpret_cast<const VAL_T*>(raw_ptr);
  const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
  for (data_size_t i = 0; i < num_data; ++i) {
    uint32_t raw;
    if constexpr (IS_4BIT) {
      raw = (static_cast<uint32_t>(ptr[i >> 1]) >> ((i & 1) << 2)) & 0xFu;
    } else {
      raw = static_cast<uint32_t>(ptr[i]);
    }
    if (raw >= min_bin && raw <= max_bin) {
      dst[i] = static_cast<uint8_t>(raw - min_bin + offset);
    } else {
      dst[i] = static_cast<uint8_t>(most_freq_bin);
    }
  }
}

void ExtractSingleFeatureU8(const Dataset* ds, int inner_feat, data_size_t num_data, uint8_t* dst) {
  uint8_t bit_type = 0;
  uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
  const void* ptr = ds->GetDenseFeatureData(inner_feat, &bit_type, &min_bin, &max_bin, &most_freq_bin);
  if (ptr != nullptr) {
    if (bit_type == 1) {
      const uint8_t* p1 = reinterpret_cast<const uint8_t*>(ptr);
      const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
      uint8_t lut[2];
      for (uint32_t r = 0; r < 2u; ++r) {
        lut[r] = (r >= min_bin && r <= max_bin) ? static_cast<uint8_t>(r - min_bin + offset)
                                                : static_cast<uint8_t>(most_freq_bin);
      }
      for (data_size_t i = 0; i < num_data; ++i) {
        dst[i] = lut[(p1[i >> 3] >> (i & 7)) & 1u];
      }
    } else if (bit_type == 2) {
      const uint8_t* p2 = reinterpret_cast<const uint8_t*>(ptr);
      const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
      uint8_t lut[4];
      for (uint32_t r = 0; r < 4u; ++r) {
        lut[r] = (r >= min_bin && r <= max_bin) ? static_cast<uint8_t>(r - min_bin + offset)
                                                : static_cast<uint8_t>(most_freq_bin);
      }
      for (data_size_t i = 0; i < num_data; ++i) {
        dst[i] = lut[(p2[i >> 2] >> ((i & 3) << 1)) & 3u];
      }
    } else if (bit_type == 4) {
      DecodeDenseColumn<uint8_t, true>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
    } else if (bit_type == 8) {
      DecodeDenseColumn<uint8_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
    } else if (bit_type == 16) {
      DecodeDenseColumn<uint16_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
    } else if (bit_type == 32) {
      DecodeDenseColumn<uint32_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
    } else {
      ptr = nullptr;
    }
  }
  if (ptr == nullptr) {
    std::unique_ptr<BinIterator> iter(ds->FeatureIterator(inner_feat));
    iter->Reset(0);
    for (data_size_t i = 0; i < num_data; ++i) {
      dst[i] = static_cast<uint8_t>(iter->Get(i));
    }
  }
}

void ExtractSingleFeatureU32(const Dataset* ds, int inner_feat, data_size_t num_data, uint32_t* dst) {
  uint8_t bit_type = 0;
  uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
  const void* ptr = ds->GetDenseFeatureData(inner_feat, &bit_type, &min_bin, &max_bin, &most_freq_bin);
  const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
  if (ptr != nullptr && bit_type == 16) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    for (data_size_t i = 0; i < num_data; ++i) {
      uint32_t raw = p16[i];
      dst[i] = (raw >= min_bin && raw <= max_bin) ? (raw - min_bin + offset) : most_freq_bin;
    }
    return;
  }
  if (ptr != nullptr && bit_type == 32) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
    for (data_size_t i = 0; i < num_data; ++i) {
      uint32_t raw = p32[i];
      dst[i] = (raw >= min_bin && raw <= max_bin) ? (raw - min_bin + offset) : most_freq_bin;
    }
    return;
  }
  std::unique_ptr<BinIterator> iter(ds->FeatureIterator(inner_feat));
  iter->Reset(0);
  for (data_size_t i = 0; i < num_data; ++i) {
    dst[i] = iter->Get(i);
  }
}

// The columns of a feature with more than 256 bins
inline std::vector<WideColumn> CutWideFeature(const BinMapper* bm) {
  const uint32_t nb = static_cast<uint32_t>(bm->num_bin());
  const uint32_t nan_bin = (bm->missing_type() == MissingType::NaN) ? nb - 1u : 0u;
  const uint32_t thresholds = nb - (nan_bin > 0u ? 2u : 1u);
  const uint32_t per_column = (nan_bin > 0u) ? 254u : 255u;
  std::vector<WideColumn> columns;
  for (uint32_t first = 0u; first < thresholds; first += per_column) {
    columns.push_back({first, std::min(per_column, thresholds - first), nan_bin});
  }
  return columns;
}

inline bool FindInBitsetU32(const uint32_t* bits, int n_words, uint32_t val) {
  int word = static_cast<int>(val >> 5);
  if (word >= n_words) return false;
  return (bits[word] & (1u << (val & 31u))) != 0u;
}

inline void BuildGoLeftLUT(const BinMapper* bm, uint32_t threshold,
                           const std::vector<uint32_t>& cat_bitset_inner,
                           bool is_numerical, bool default_left,
                           uint8_t lut[256]) {
  const int nb = std::min(256, bm->num_bin());
  if (is_numerical) {
    for (int b = 0; b < nb; ++b) {
      lut[b] = (static_cast<uint32_t>(b) <= threshold) ? 1u : 0u;
    }
    const MissingType mt = bm->missing_type();
    if (mt == MissingType::Zero) {
      const uint32_t def_bin = bm->GetDefaultBin();
      if (def_bin < 256u) lut[def_bin] = default_left ? 1u : 0u;
    } else if (mt == MissingType::NaN) {
      const uint32_t nan_bin = static_cast<uint32_t>(nb - 1);
      if (nan_bin < 256u) lut[nan_bin] = default_left ? 1u : 0u;
    }
  } else {
    const int n_words = static_cast<int>(cat_bitset_inner.size());
    const uint32_t* bits = cat_bitset_inner.data();
    for (int b = 0; b < nb; ++b) {
      lut[b] = FindInBitsetU32(bits, n_words, static_cast<uint32_t>(b)) ? 1u : 0u;
    }
  }
  for (int b = nb; b < 256; ++b) {
    lut[b] = 0u;
  }
}

template <typename Pred>
data_size_t InPlaceHoarePartition(data_size_t* idx, data_size_t cnt, Pred&& go_left) {
  data_size_t l = 0;
  data_size_t r = cnt - 1;
  while (l <= r) {
    while (l <= r && go_left(idx[l])) ++l;
    while (l <= r && !go_left(idx[r])) --r;
    if (l < r) {
      std::swap(idx[l], idx[r]);
      ++l;
      --r;
    }
  }
  return l;
}

template <typename Pred>
data_size_t ParallelOmpPartition(data_size_t* idx, data_size_t cnt,
                                 data_size_t* scratch, Pred&& go_left) {
  const int nthreads = std::max(1, OMP_NUM_THREADS());
  if (nthreads <= 1 || cnt < 32768) {
    return InPlaceHoarePartition(idx, cnt, std::forward<Pred>(go_left));
  }
  std::vector<data_size_t> counts(nthreads, 0);
  std::vector<data_size_t> offsets(nthreads + 1, 0);
  data_size_t total_left = 0;
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
    data_size_t lc = 0;
    for (data_size_t i = s; i < e; ++i) {
      lc += static_cast<data_size_t>(go_left(idx[i]) ? 1 : 0);
    }
    counts[tid] = lc;
    #pragma omp barrier
    #pragma omp single
    {
      for (int t = 0; t < nt; ++t) {
        offsets[t + 1] = offsets[t] + counts[t];
      }
      total_left = offsets[nt];
    }
    data_size_t lpos = offsets[tid];
    data_size_t rpos = total_left + (s - offsets[tid]);
    for (data_size_t i = s; i < e; ++i) {
      data_size_t row = idx[i];
      if (go_left(row)) {
        scratch[lpos++] = row;
      } else {
        scratch[rpos++] = row;
      }
    }
  }
  std::memcpy(idx, scratch, static_cast<size_t>(cnt) * sizeof(data_size_t));
  return total_left;
}

// Zero-iota direct scatter from implicit [0..N-1] directly into indices_ptr!
template <typename Pred>
data_size_t ParallelOmpPartitionImplicitRoot(data_size_t cnt, data_size_t* dst_idx, Pred&& go_left) {
  const int nthreads = std::max(1, OMP_NUM_THREADS());
  if (nthreads <= 1 || cnt < 16384) {
    data_size_t l = 0;
    data_size_t r = cnt;
    for (data_size_t i = 0; i < cnt; ++i) {
      if (go_left(i)) {
        dst_idx[l++] = i;
      } else {
        dst_idx[--r] = i;
      }
    }
    return l;
  }
  std::vector<data_size_t> counts(nthreads, 0);
  std::vector<data_size_t> offsets(nthreads + 1, 0);
  data_size_t total_left = 0;
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
    data_size_t lc = 0;
    for (data_size_t i = s; i < e; ++i) {
      lc += static_cast<data_size_t>(go_left(i) ? 1 : 0);
    }
    counts[tid] = lc;
    #pragma omp barrier
    #pragma omp single
    {
      for (int t = 0; t < nt; ++t) {
        offsets[t + 1] = offsets[t] + counts[t];
      }
      total_left = offsets[nt];
    }
    data_size_t lpos = offsets[tid];
    data_size_t rpos = total_left + (s - offsets[tid]);
    for (data_size_t i = s; i < e; ++i) {
      if (go_left(i)) {
        dst_idx[lpos++] = i;
      } else {
        dst_idx[rpos++] = i;
      }
    }
  }
  return total_left;
}

}  // namespace

struct ScopedComputeEncoder {
  id<MTLComputeCommandEncoder> enc = nil;
  explicit ScopedComputeEncoder(id<MTLComputeCommandEncoder> e) : enc(e) {}
  ~ScopedComputeEncoder() { end(); }
  void end() {
    if (enc != nil) {
      [enc endEncoding];
      enc = nil;
    }
  }
  ScopedComputeEncoder(const ScopedComputeEncoder&) = delete;
  ScopedComputeEncoder& operator=(const ScopedComputeEncoder&) = delete;
};

struct LazyMetalPSO {
  const char* fn_name = nullptr;
  mutable id<MTLComputePipelineState> cached = nil;

  LazyMetalPSO() = default;
  explicit LazyMetalPSO(const char* name) : fn_name(name) {}

  id<MTLComputePipelineState> get() const {
    if (cached == nil) {
      auto& ctx = metal::MetalContext::Instance();
      cached = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
          kMetalTreeLibKey, metal::GetTreeLearnerMetalSource(), fn_name);
      metal::KernelProfileName(cached, fn_name);
    }
    return cached;
  }

  operator id<MTLComputePipelineState>() const { return get(); }
};

struct MetalTreeLearner::MetalBuffers {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLCommandQueue> slot_queue = nil;
  LazyMetalPSO pso_gather_compact_col{"gather_compact_tiled_from_col"};
  LazyMetalPSO pso_gather_compact_tiled{"gather_compact_tiled_from_tiled"};
  // i32 fast-path pipelines
  LazyMetalPSO pso_hist_col_vec4_i32{"hist_col_vec4_i32"};
  LazyMetalPSO pso_hist_col_packed16_i32{"hist_col_vec4_packed16_i32"};
  LazyMetalPSO pso_hist_col_idx_i32{"hist_col_indexed_i32"};
  LazyMetalPSO pso_hist_tiled_8feat_i32{"hist_tiled_8feat_i32"};
  LazyMetalPSO pso_hist_tiled_8feat_p16_i32{"hist_tiled_8feat_packed16_i32"};
  LazyMetalPSO pso_hist_tiled_gather_i32{"hist_tiled_gather_8feat_i32"};
  LazyMetalPSO pso_reduce_partials_i32{"reduce_partials_i32"};
  LazyMetalPSO pso_hist_sub_i32{"hist_subtract_i32"};
  LazyMetalPSO pso_split_sg_i32{"split_find_numerical_simdgroup_i32"};
  LazyMetalPSO pso_hist_sub_and_split_pair_i32{"hist_sub_and_split_pair_i32"};
  LazyMetalPSO pso_split_cat_i32{"split_find_categorical_i32"};
  // i64 fallback pipelines (> 2M rows)
  LazyMetalPSO pso_hist_col_vec4_long{"hist_col_vec4_long"};
  LazyMetalPSO pso_hist_tiled_8feat_long{"hist_tiled_8feat_long"};
  LazyMetalPSO pso_reduce_partials_long{"reduce_partials_long"};
  LazyMetalPSO pso_hist_sub_long{"hist_subtract_long"};
  LazyMetalPSO pso_split_sg_long{"split_find_numerical_simdgroup_long"};
  // Shared argmax reduction + Complete & Selective Leaf-Wise Device Tree pipelines
  LazyMetalPSO pso_reduce_best_leaf{"reduce_best_split_per_leaf"};
  LazyMetalPSO pso_reduce_rescore_best_leaf{"reduce_and_rescore_best_split_per_leaf"};
  LazyMetalPSO pso_dev_part_plan{"dev_part_plan_level"};
  LazyMetalPSO pso_round_build_nodes{"round_build_nodes"};
  LazyMetalPSO pso_round_add_scores_by_row{"round_add_scores_by_row"};
  LazyMetalPSO pso_dev_clear_levels{"dev_clear_levels"};
  LazyMetalPSO pso_dev_select_best_first{"dev_select_best_first"};
  LazyMetalPSO pso_dev_finish_best_first{"dev_finish_best_first"};
  LazyMetalPSO pso_dev_part_count{"dev_part_count_level"};
  LazyMetalPSO pso_dev_part_scan{"dev_part_scan_and_advance"};
  LazyMetalPSO pso_dev_part_scatter{"dev_part_scatter_level"};
  LazyMetalPSO pso_hist_and_split_pair_i32{"hist_and_split_pair_i32"};
  LazyMetalPSO pso_sample_node_features{"sample_node_features"};
  LazyMetalPSO pso_dev_sync_terminal{"dev_sync_terminal_indices"};
  LazyMetalPSO pso_round_gradients_pointwise{"round_gradients_pointwise"};
  LazyMetalPSO pso_round_gradients_softmax{"round_gradients_softmax"};
  LazyMetalPSO pso_round_gradient_stats{"round_gradient_stats"};
  LazyMetalPSO pso_round_sum_gradients{"round_sum_gradients"};
  LazyMetalPSO pso_round_begin_tree{"round_begin_tree"};
  LazyMetalPSO pso_round_sample_bagging{"round_sample_bagging"};
  LazyMetalPSO pso_round_goss_histogram{"round_goss_histogram"};
  LazyMetalPSO pso_round_goss_select{"round_goss_select"};
  LazyMetalPSO pso_round_sample_goss{"round_sample_goss"};
  LazyMetalPSO pso_round_sample_offsets{"round_sample_offsets"};
  LazyMetalPSO pso_round_sample_list{"round_sample_list"};
  LazyMetalPSO pso_round_quantize{"round_quantize"};
  LazyMetalPSO pso_round_plan_scores{"round_plan_scores"};
  LazyMetalPSO pso_round_add_scores{"round_add_scores"};
  LazyMetalPSO pso_hist_tiled_8feat_lw_i32{"hist_tiled_8feat_lw_i32"};
  LazyMetalPSO pso_hist_tiled_8feat_p16_lw_i32{"hist_tiled_8feat_p16_lw_i32"};
  LazyMetalPSO pso_hist_tiled_gather_lw_i32{"hist_tiled_gather_lw_i32"};
  LazyMetalPSO pso_dev_lw_pick_plan{"dev_lw_pick_and_plan"};
  LazyMetalPSO pso_dev_part_count_lw{"dev_part_count_lw"};
  LazyMetalPSO pso_dev_lw_scan{"dev_lw_scan_and_advance"};
  LazyMetalPSO pso_dev_part_scatter_lw{"dev_part_scatter_lw"};
  LazyMetalPSO pso_hist_build_sub_and_split_lw_i32{"hist_build_sub_and_split_lw_i32"};
  LazyMetalPSO pso_dev_lw_pick_part_advance{"dev_lw_pick_part_and_advance"};
  LazyMetalPSO pso_hist_sparse_i32{"hist_sparse_cols_i32"};
  LazyMetalPSO pso_hist_sparse_long{"hist_sparse_cols_long"};
  LazyMetalPSO pso_hist_subbyte_i32{"hist_subbyte_cols_i32"};
  LazyMetalPSO pso_reduce_subbyte_i32{"reduce_subbyte_partials_i32"};
  LazyMetalPSO pso_hist_subbyte_long{"hist_subbyte_cols_long"};

  id<MTLBuffer> tiled_bins = nil;
  id<MTLBuffer> common_bins = nil;  // per GPU feature: its most common bin, + 256 if worth skipping
  id<MTLBuffer> col_bins = nil;
  id<MTLBuffer> compact_tiled_bins = nil;
  id<MTLBuffer> sparse_col_meta = nil;
  id<MTLBuffer> sparse_rows = nil;
  id<MTLBuffer> sparse_bins = nil;
  id<MTLBuffer> sparse_active_feats = nil;
  id<MTLBuffer> sparse_hist_leaves = nil;
  id<MTLBuffer> subbyte_col_meta = nil;
  id<MTLBuffer> subbyte_data = nil;
  id<MTLBuffer> subbyte_active_feats = nil;
  id<MTLBuffer> dense_active_feats = nil;
  id<MTLBuffer> row_leaf_id = nil;
  id<MTLBuffer> feat_meta = nil;
  id<MTLBuffer> indices_a = nil;
  id<MTLBuffer> indices_b = nil;
  id<MTLBuffer> gh_a = nil;
  id<MTLBuffer> gh_b = nil;
  id<MTLBuffer> packed_gh_a = nil;
  id<MTLBuffer> packed_gh_b = nil;
  id<MTLBuffer> hist_g = nil;
  id<MTLBuffer> hist_h = nil;
  id<MTLBuffer> partial_g = nil;
  id<MTLBuffer> partial_h = nil;
  id<MTLBuffer> active_feats = nil;
  id<MTLBuffer> cat_act_indices = nil;
  id<MTLBuffer> hist_leaves = nil;
  id<MTLBuffer> sub_pairs = nil;
  id<MTLBuffer> split_leaves = nil;
  id<MTLBuffer> split_out = nil;
  id<MTLBuffer> split_cat_bitsets = nil;
  id<MTLBuffer> best_leaf_out = nil;
  // Complete Device Tree buffers
  id<MTLBuffer> dev_leaf_state = nil;
  id<MTLBuffer> dev_tree_ctrl = nil;
  id<MTLBuffer> dev_level_state = nil;
  id<MTLBuffer> dev_frontier_a = nil;
  id<MTLBuffer> dev_frontier_b = nil;
  // Leaf-wise growth by levels: all splits that were made, before the tree keeps the best ones
  id<MTLBuffer> dev_grown_splits = nil;
  id<MTLBuffer> dev_grown_cat_bitsets = nil;
  id<MTLBuffer> dev_best_first_splits = nil;
  id<MTLBuffer> dev_best_first_leaves = nil;
  id<MTLBuffer> dev_best_first_heap = nil;
  id<MTLBuffer> round_nodes = nil;  // round_build_nodes
  id<MTLBuffer> round_leaf_out = nil;
  id<MTLBuffer> round_links = nil;
  id<MTLBuffer> dev_node_masks = nil;  // feature_fraction_bynode: one bit per leaf of a level and active feature
  id<MTLBuffer> dev_part_tasks = nil;
  id<MTLBuffer> dev_part_tiles = nil;
  id<MTLBuffer> dev_part_bitmask = nil;
  id<MTLBuffer> dev_tree_splits = nil;
  id<MTLBuffer> dev_tree_cat_bitsets = nil;
  id<MTLBuffer> dev_indirect_args = nil;
  id<MTLBuffer> dev_lw_leaf_best = nil;
  id<MTLBuffer> dev_lw_leaf_cat_bitsets = nil;
  id<MTLBuffer> dev_lw_eval_leaf_ids = nil;

  data_size_t* indices_a_ptr = nullptr;
  data_size_t* indices_b_ptr = nullptr;
  data_size_t* indices_ptr = nullptr;
  int32_t* gh_a_ptr = nullptr;
  uint32_t* packed_a_ptr = nullptr;
  uint8_t* tiled_bins_ptr = nullptr;
  uint8_t* col_bins_ptr = nullptr;
  metal::MetalSparseColMeta* sparse_col_meta_ptr = nullptr;
  uint32_t* sparse_rows_ptr = nullptr;
  uint8_t* sparse_bins_ptr = nullptr;
  metal::MetalSubByteColMeta* subbyte_col_meta_ptr = nullptr;
  uint8_t* subbyte_data_ptr = nullptr;
  int32_t* row_leaf_id_ptr = nullptr;
  int32_t* hist_g32_ptr = nullptr;
  int32_t* hist_h32_ptr = nullptr;
  int64_t* hist_g64_ptr = nullptr;
  int64_t* hist_h64_ptr = nullptr;
  metal::MetalSplitOut* split_out_ptr = nullptr;
  uint32_t* split_cat_bitsets_ptr = nullptr;
  metal::MetalBestLeafOut* best_leaf_out_ptr = nullptr;

  MetalBuffers() {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalTreeLearner requested, but no Metal device is available.");
    }
    dev = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    slot_queue = queue;
  }
};

MetalTreeLearner::MetalTreeLearner(const Config* config)
    : SerialTreeLearner(config),
      metal_(new MetalBuffers()),
      adv_(new metal::MetalAdvancedModes()),
      leaf_ops_(new metal::MetalLeafOps()) {
  const char* env = std::getenv("FALCATA_METAL_PROFILE");
  prof_.enabled = (env != nullptr && env[0] != '\0' && env[0] != '0');
}

bool MetalTreeLearner::ValidateAllPipelines() {
  if (!metal::MetalContext::Instance().IsAvailable()) {
    return false;
  }
  MetalBuffers bufs;
  try {
    return bufs.pso_gather_compact_col.get() != nil &&
           bufs.pso_gather_compact_tiled.get() != nil &&
           bufs.pso_hist_col_vec4_i32.get() != nil &&
           bufs.pso_hist_col_packed16_i32.get() != nil &&
           bufs.pso_hist_col_idx_i32.get() != nil &&
           bufs.pso_hist_tiled_8feat_i32.get() != nil &&
           bufs.pso_hist_tiled_8feat_p16_i32.get() != nil &&
           bufs.pso_hist_tiled_gather_i32.get() != nil &&
           bufs.pso_reduce_partials_i32.get() != nil &&
           bufs.pso_hist_sub_i32.get() != nil &&
           bufs.pso_split_sg_i32.get() != nil &&
           bufs.pso_hist_sub_and_split_pair_i32.get() != nil &&
           bufs.pso_split_cat_i32.get() != nil &&
           bufs.pso_hist_col_vec4_long.get() != nil &&
           bufs.pso_hist_tiled_8feat_long.get() != nil &&
           bufs.pso_reduce_partials_long.get() != nil &&
           bufs.pso_hist_sub_long.get() != nil &&
           bufs.pso_split_sg_long.get() != nil &&
           bufs.pso_reduce_best_leaf.get() != nil &&
           bufs.pso_dev_part_plan.get() != nil &&
           bufs.pso_dev_part_count.get() != nil &&
           bufs.pso_dev_part_scan.get() != nil &&
           bufs.pso_dev_part_scatter.get() != nil &&
           bufs.pso_dev_sync_terminal.get() != nil &&
           bufs.pso_hist_tiled_8feat_lw_i32.get() != nil &&
           bufs.pso_hist_tiled_8feat_p16_lw_i32.get() != nil &&
           bufs.pso_hist_tiled_gather_lw_i32.get() != nil &&
           bufs.pso_dev_lw_pick_plan.get() != nil &&
           bufs.pso_dev_part_count_lw.get() != nil &&
           bufs.pso_dev_lw_scan.get() != nil &&
           bufs.pso_dev_part_scatter_lw.get() != nil &&
           bufs.pso_hist_build_sub_and_split_lw_i32.get() != nil &&
           bufs.pso_dev_lw_pick_part_advance.get() != nil &&
           bufs.pso_hist_sparse_i32.get() != nil &&
           bufs.pso_hist_sparse_long.get() != nil &&
           bufs.pso_hist_subbyte_i32.get() != nil &&
           bufs.pso_reduce_subbyte_i32.get() != nil &&
           bufs.pso_hist_subbyte_long.get() != nil;
  } catch (const std::exception&) {
    return false;
  }
}

MetalTreeLearner::~MetalTreeLearner() {
  if (prof_.enabled && tree_counter_ > 0 && shared_dataset_src_ == nullptr) {
    double sum_ms = (prof_.prep_grad_us + prof_.gpu_cb_us + prof_.cpu_split_reduce_us +
                     prof_.partition_us + prof_.tree_commit_us + prof_.cpu_small_hist_us) / 1000.0;
    std::fprintf(stderr,
                 "[FALCATA_METAL_PROFILE] trees=%llu cbs=%llu init=%.2fms | "
                 "prep_grad=%.2fms gpu_cb=%.2fms split_red=%.2fms part=%.2fms "
                 "commit=%.2fms cpu_small=%.2fms add_pred=%.2fms (train_sum=%.2fms)\n",
                 static_cast<unsigned long long>(tree_counter_),
                 static_cast<unsigned long long>(prof_.cb_count),
                 prof_.init_extract_us / 1000.0,
                 prof_.prep_grad_us / 1000.0,
                 prof_.gpu_cb_us / 1000.0,
                 prof_.cpu_split_reduce_us / 1000.0,
                 prof_.partition_us / 1000.0,
                 prof_.tree_commit_us / 1000.0,
                 prof_.cpu_small_hist_us / 1000.0,
                 prof_.add_pred_us / 1000.0,
                 sum_ms);
  }
}

void MetalTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  train_data_ = train_data;
  full_train_data_ = train_data;
  is_constant_hessian_ = is_constant_hessian;
  num_data_ = train_data_->num_data();
  num_features_ = train_data_->num_features();
  use_i32_hist_ = (num_data_ <= kMaxI32HistRows);

  best_split_per_leaf_.resize(config_->num_leaves);
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, num_features_));
  constraints_->SetFeatureMeta(train_data_);
  col_sampler_.SetTrainingData(train_data_);
  wide_mode_requested_ = (shared_dataset_src_ == nullptr) &&
                         MetalWideTreeLearner::CanUse(train_data_, config_, col_sampler_);
  if (!wide_mode_requested_ && shared_dataset_src_ == nullptr &&
      (!config_->split_select_weights.empty() || !config_->always_split_variables.empty() ||
       !config_->feature_groups.empty() || !config_->feature_group_weights.empty())) {
    Log::Fatal("split_select_weights, always_split_variables, feature_groups and "
               "feature_group_weights on Metal need numerical features with at most 256 bins "
               "and none of the special tree modes or L1-type objectives; use device_type=cpu.");
  }
  if (wide_mode_requested_) {
    wide_learner_.reset(new MetalWideTreeLearner(config_));
    wide_learner_->Init(train_data_, config_, col_sampler_, is_constant_hessian);
    if (prof_.enabled) {
      prof_.init_extract_us += ElapsedUs(t0);
    }
    return;
  }
  wide_learner_.reset();
  if (config_->tree_growth != std::string("oblivious") && CostEfficientGradientBoosting::IsEnable(config_)) {
    cegb_.reset(new CostEfficientGradientBoosting(this));
    cegb_->Init();
  } else {
    cegb_.reset();
  }
  if (config_->tree_growth == std::string("oblivious") &&
      ObliviousCEGBState::HasPenaltyConfig(config_)) {
    oblivious_cegb_.Configure(config_, train_data_, /*preserve_history=*/false);
  } else {
    oblivious_cegb_.Reset();
  }
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;
  if (oblivious_trainer_ != nullptr) {
    oblivious_trainer_->InvalidateDatasetMeta();
  }

  leaf_begin_.assign(config_->num_leaves, 0);
  leaf_count_.assign(config_->num_leaves, 0);
  leaf_states_.resize(config_->num_leaves);
  used_data_indices_ = nullptr;
  used_data_count_ = num_data_;
  honest_orig_used_indices_ = nullptr;
  honest_orig_num_used_ = 0;
  honest_est_active_ = false;
  honest_fixed_cache_valid_ = false;
  data_partition_.reset();
  if (adv_ != nullptr) {
    adv_->ResetDataset();
  }
  if (leaf_ops_ != nullptr) {
    leaf_ops_->ResetDataset();
  }
  if (config_->linear_tree) {
    InitLinear(train_data_, config_->num_leaves);
  }

  if (shared_dataset_src_ != nullptr && shared_dataset_src_->splits_wide_features_ && !SplitsWideFeatures()) {
    shared_dataset_src_ = nullptr;  // this learner cannot use features that were cut into several columns
  }
  const bool donor_sparse_ok =
      (shared_dataset_src_ != nullptr) &&
      ((!shared_dataset_src_->has_sparse_cols_ && !shared_dataset_src_->has_subbyte_cols_) ||
       (config_->tree_growth != std::string("oblivious") &&
        config_->era_split_mode == std::string("none")));
  if (donor_sparse_ok) {
    AttachSharedDatasetFrom(shared_dataset_src_);
  } else {
    ExtractDatasetToMetal();
  }
  ResetErrorFeedbackBuffer();
  allocated_hist_leaves_ = 0;
  AllocateHistBuffers(config_->num_leaves);
  allocated_num_leaves_ = config_->num_leaves;
  last_config_oblivious_ = (config_->tree_growth == std::string("oblivious"));

  if (prof_.enabled) {
    prof_.init_extract_us += ElapsedUs(t0);
  }
  if (shared_dataset_src_ == nullptr) {
    Log::Info("Number of data points in the train set: %d, number of used features: %d (Metal GPU: %s)",
              num_data_, num_features_, metal::MetalDeviceName().c_str());
  }
}

void MetalTreeLearner::EnableSharedDatasetFrom(const MetalTreeLearner* src) {
  if (src != nullptr && (src->wide_learner_ != nullptr || src->wide_mode_requested_)) {
    shared_dataset_src_ = nullptr;
    return;
  }
  shared_dataset_src_ = src;
}

void MetalTreeLearner::AttachSharedDatasetFrom(const MetalTreeLearner* src) {
  CHECK_NOTNULL(src);
  gpu_num_features_ = src->gpu_num_features_;
  num_dense_gpu_features_ = src->num_dense_gpu_features_;
  num_sparse_gpu_features_ = src->num_sparse_gpu_features_;
  num_subbyte_gpu_features_ = src->num_subbyte_gpu_features_;
  has_sparse_cols_ = src->has_sparse_cols_;
  has_subbyte_cols_ = src->has_subbyte_cols_;
  f_pad_ = src->f_pad_;
  fg_count_ = src->fg_count_;
  n_pad_ = src->n_pad_;
  has_col_bins_ = src->has_col_bins_;
  use_i32_hist_ = src->use_i32_hist_;
  feat_to_gpu_ = src->feat_to_gpu_;
  gpu_to_feat_ = src->gpu_to_feat_;
  wide_feats_ = src->wide_feats_;
  wide_cols_ = src->wide_cols_;
  splits_wide_features_ = src->splits_wide_features_;
  wide_columns_ = src->wide_columns_;
  host_feat_metas_ = src->host_feat_metas_;

  metal_->tiled_bins = src->metal_->tiled_bins;
  metal_->common_bins = src->metal_->common_bins;
  skips_common_bins_ = src->skips_common_bins_;
  metal_->tiled_bins_ptr = src->metal_->tiled_bins_ptr;
  metal_->col_bins = src->metal_->col_bins;
  metal_->col_bins_ptr = src->metal_->col_bins_ptr;
  metal_->sparse_col_meta = src->metal_->sparse_col_meta;
  metal_->sparse_col_meta_ptr = src->metal_->sparse_col_meta_ptr;
  metal_->sparse_rows = src->metal_->sparse_rows;
  metal_->sparse_rows_ptr = src->metal_->sparse_rows_ptr;
  metal_->sparse_bins = src->metal_->sparse_bins;
  metal_->sparse_bins_ptr = src->metal_->sparse_bins_ptr;
  metal_->subbyte_col_meta = src->metal_->subbyte_col_meta;
  metal_->subbyte_col_meta_ptr = src->metal_->subbyte_col_meta_ptr;
  metal_->subbyte_data = src->metal_->subbyte_data;
  metal_->subbyte_data_ptr = src->metal_->subbyte_data_ptr;
  metal_->feat_meta = src->metal_->feat_meta;
  if (has_sparse_cols_ && num_data_ > 0) {
    EnsureSharedBuffer(metal_->dev, metal_->row_leaf_id,
                       static_cast<size_t>(num_data_) * sizeof(int32_t));
    metal_->row_leaf_id_ptr = reinterpret_cast<int32_t*>(metal_->row_leaf_id.contents);
    sparse_flip_mask_.assign(static_cast<size_t>(num_data_), 0u);
    sparse_col_nnz_ = src->sparse_col_nnz_;
  } else {
    metal_->row_leaf_id = nil;
    metal_->row_leaf_id_ptr = nullptr;
    sparse_flip_mask_.clear();
    sparse_col_nnz_.clear();
  }
  metal_->slot_queue = [metal_->dev newCommandQueue];
  if (metal_->slot_queue == nil) {
    metal_->slot_queue = metal_->queue;
  }

  EnsureSharedBuffer(metal_->dev, metal_->indices_a,
                     static_cast<size_t>(std::max(1, num_data_)) * sizeof(data_size_t));
  EnsureSharedBuffer(metal_->dev, metal_->indices_b,
                     static_cast<size_t>(std::max(1, num_data_)) * sizeof(data_size_t));
  metal_->indices_a_ptr = reinterpret_cast<data_size_t*>(metal_->indices_a.contents);
  metal_->indices_b_ptr = reinterpret_cast<data_size_t*>(metal_->indices_b.contents);
  metal_->indices_ptr = metal_->indices_a_ptr;
  scratch_indices_.resize(num_data_);

  EnsureSharedBuffer(metal_->dev, metal_->gh_a, static_cast<size_t>(n_pad_) * 2ULL * sizeof(int32_t));
  EnsureSharedBuffer(metal_->dev, metal_->packed_gh_a, static_cast<size_t>(n_pad_) * sizeof(uint32_t));
  metal_->gh_a_ptr = reinterpret_cast<int32_t*>(metal_->gh_a.contents);
  metal_->packed_a_ptr = reinterpret_cast<uint32_t*>(metal_->packed_gh_a.contents);
  EnsureSharedBuffer(metal_->dev, metal_->cat_act_indices,
                     static_cast<size_t>(std::max<uint32_t>(1u, gpu_num_features_)) * sizeof(uint32_t));
  if (gpu_num_features_ > 0) {
    EnsureSharedBuffer(metal_->dev, metal_->active_feats,
                       static_cast<size_t>(gpu_num_features_) * sizeof(uint32_t));
  }
}

void MetalTreeLearner::PresizeDeviceTreeBuffers() {
  AllocateDeviceTreeBuffers(config_->num_leaves, num_data_);
}

bool MetalTreeLearner::MulticlassConcurrentSupported() const {
  // Trees that turn out to need int64 histograms would need other columns; Train() can switch to those.
  return !splits_wide_features_ && GrowsConcurrently();
}

bool MetalTreeLearner::GrowsConcurrently() const {
  if (wide_mode_requested_ || wide_learner_ != nullptr ||
      num_data_ > kMaxI32HistRows || gpu_num_features_ == 0u ||
      !wide_feats_.empty() || has_sparse_cols_ || has_subbyte_cols_) {
    return false;
  }
  if (config_ == nullptr || config_->tree_growth != std::string("leaf_wise") ||
      cegb_ != nullptr || forced_split_json_ != nullptr ||
      config_->honest || config_->linear_tree || config_->pgbm_leaf_variance ||
      config_->era_split_mode != std::string("none") ||
      config_->split_axis != std::string("axis_aligned") ||
      config_->missing_value_policy != std::string("default_direction")) {
    return false;
  }
  if (!config_->monotone_constraints.empty() &&
      config_->monotone_constraints_method != std::string("basic")) {
    return false;
  }
  const bool complete_ok = DeviceTreeIsComplete(*config_);
  if (col_sampler_.samples_by_node() && !SamplesFeaturesByNode()) {
    return false;
  }
  // Enforce the per-slot GPU watchdog budget (250B / 4 concurrent slots) up front so
  // very large selective trees fall back to sequential single-CB device-tree growth
  // rather than hybrid CPU/GPU growth.
  constexpr uint64_t kMaxConcurrentSelectiveWork = 250000000000ULL / 4ULL;
  const uint64_t approx_act_feats = std::max<uint64_t>(
      1ULL, static_cast<uint64_t>(std::ceil(config_->feature_fraction * gpu_num_features_)));
  const uint64_t selective_per_split =
      static_cast<uint64_t>(std::max<data_size_t>(0, num_data_)) * approx_act_feats;
  const uint64_t selective_max_splits =
      static_cast<uint64_t>(std::max(1, config_->num_leaves - 1));
  const bool selective_within_concurrent_budget =
      (selective_per_split == 0ULL) ||
      (selective_max_splits <= kMaxConcurrentSelectiveWork / selective_per_split);
  const bool selective_ok =
      config_->num_leaves > 1 && config_->num_leaves <= kMaxSelectiveDeviceTreeLeaves &&
      selective_within_concurrent_budget;
  if (!complete_ok && !selective_ok) {
    return false;
  }
  return true;
}

bool MetalTreeLearner::RoundsSupported() const {
  // int64 histograms, error feedback, and leaf values that need more than the split's own sums stay with Train().
  return GrowsConcurrently() && config_->quant_mode == std::string("none") &&
         !config_->use_quantized_grad && config_->path_smooth <= kEpsilon && config_->num_leaves > 1 &&
         config_->post_prune_gamma <= 0.0 && num_data_ >= 2 * std::max(1, config_->min_data_in_leaf) &&
         full_train_data_ == train_data_;
}

bool MetalTreeLearner::ForestConcurrentSupported() const {
  if (wide_mode_requested_ || wide_learner_ != nullptr ||
      num_data_ > kMaxI32HistRows || gpu_num_features_ == 0u ||
      !wide_feats_.empty() || splits_wide_features_ || has_sparse_cols_ || has_subbyte_cols_) {
    return false;
  }
  if (config_ == nullptr || cegb_ != nullptr || forced_split_json_ != nullptr ||
      config_->honest || config_->linear_tree || config_->pgbm_leaf_variance ||
      config_->era_split_mode != std::string("none") ||
      config_->split_axis != std::string("axis_aligned") ||
      config_->missing_value_policy != std::string("default_direction") ||
      config_->tree_growth != std::string("leaf_wise")) {
    return false;
  }
  if (!config_->monotone_constraints.empty() &&
      config_->monotone_constraints_method != std::string("basic")) {
    return false;
  }
  const bool complete_ok = DeviceTreeIsComplete(*config_);
  if (col_sampler_.samples_by_node() && !SamplesFeaturesByNode()) {
    return false;
  }
  // Enforce the per-slot GPU watchdog budget (250B / 4 concurrent slots) up front so
  // very large selective trees fall back to sequential single-CB device-tree growth
  // rather than hybrid CPU/GPU growth.
  constexpr uint64_t kMaxConcurrentSelectiveWork = 250000000000ULL / 4ULL;
  const uint64_t approx_act_feats = std::max<uint64_t>(
      1ULL, static_cast<uint64_t>(std::ceil(config_->feature_fraction * gpu_num_features_)));
  const uint64_t selective_per_split =
      static_cast<uint64_t>(std::max<data_size_t>(0, num_data_)) * approx_act_feats;
  const uint64_t selective_max_splits =
      static_cast<uint64_t>(std::max(1, config_->num_leaves - 1));
  const bool selective_within_concurrent_budget =
      (selective_per_split == 0ULL) ||
      (selective_max_splits <= kMaxConcurrentSelectiveWork / selective_per_split);
  const bool selective_ok =
      config_->num_leaves > 1 && config_->num_leaves <= kMaxSelectiveDeviceTreeLeaves &&
      selective_within_concurrent_budget;
  if (!complete_ok && !selective_ok) {
    return false;
  }
  return true;
}

size_t MetalTreeLearner::EstimateMulticlassSlotBytes() const {
  const size_t ml = static_cast<size_t>(std::max(1, MaxLevelLeaves(GrowsBestFirstByLevels())));
  const size_t elem = use_i32_hist_ ? sizeof(int32_t) : sizeof(int64_t);
  const size_t n = static_cast<size_t>(std::max(1, num_data_));
  const size_t hist_b = 2ULL * ml * std::max<uint32_t>(1u, gpu_num_features_) * 256ULL * elem;
  const size_t partial_b = 2ULL * 32ULL * std::max<uint32_t>(1u, gpu_num_features_) * 256ULL * sizeof(int32_t);
  const size_t row_b = 2ULL * n * sizeof(data_size_t) +
                       static_cast<size_t>(n_pad_) * (4ULL * sizeof(int32_t) + 2ULL * sizeof(uint32_t));
  const size_t split_b = ml * std::max<uint32_t>(1u, gpu_num_features_) * sizeof(metal::MetalSplitOut);
  size_t compact_b = 0ULL;
  if ((config_->feature_fraction < 1.0 - 1e-9 || col_sampler_.has_allowed_features()) &&
      gpu_num_features_ > 0u) {
    const uint32_t approx_act = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::ceil(config_->feature_fraction * gpu_num_features_)));
    const uint32_t compact_fg = (approx_act + 7u) / 8u;
    compact_b = static_cast<size_t>(compact_fg) * static_cast<size_t>(n_pad_) * 8ULL;
  }
  return hist_b + partial_b + row_b + split_b + compact_b;
}

void MetalTreeLearner::SyncSharedErrorFeedbackFrom(const MetalTreeLearner* src) {
  CHECK_NOTNULL(src);
  ef_residuals_.clear();
  ef_residuals_ptr_ = src->ef_residuals_ptr_;
  ef_residuals_size_ = src->ef_residuals_size_;
  ef_gphase_.clear();
  ef_hphase_.clear();
  ef_gphase_ptr_ = src->ef_gphase_ptr_;
  ef_hphase_ptr_ = src->ef_hphase_ptr_;
  ef_num_slots_ = src->ef_num_slots_;
  ef_quant_mode_ = src->ef_quant_mode_;
  ef_qbins_ = src->ef_qbins_;
  ef_seed_ = src->ef_seed_;
}

void MetalTreeLearner::ResetErrorFeedbackBuffer() {
  ef_quant_mode_ = config_->quant_mode;
  ef_qbins_ = std::max(2, config_->num_grad_quant_bins);
  ef_seed_ = config_->seed;
  ef_num_slots_ = std::max(1, config_->num_class);
  if (shared_dataset_src_ != nullptr) {
    SyncSharedErrorFeedbackFrom(shared_dataset_src_);
    return;
  }
  const bool need_ef = (ef_quant_mode_ == "fixedpoint") && (num_data_ > 0);
  if (need_ef) {
    const size_t sz = static_cast<size_t>(ef_num_slots_) * static_cast<size_t>(num_data_) * 2ULL;
    ef_residuals_.assign(sz, 0);
    ef_residuals_ptr_ = ef_residuals_.data();
    ef_residuals_size_ = sz;
    // Precompute invariant per-row subtractive dither phases once per dataset/seed
    // (eliminates 64-bit SplitMix64 hashes from every tree's PrepareTreeGradients loop).
    ef_gphase_.resize(static_cast<size_t>(num_data_));
    ef_hphase_.resize(static_cast<size_t>(num_data_));
    const uint64_t phase_seed =
        static_cast<uint64_t>(ef_seed_) * 0x9E3779B97F4A7C15ULL ^ 0x243F6A8885A308D3ULL;
    float* gp = ef_gphase_.data();
    float* hp = ef_hphase_.data();
    const int nthreads = std::max(1, OMP_NUM_THREADS());
    #pragma omp parallel for num_threads(nthreads) schedule(static, 4096) if (num_data_ >= 8192)
    for (data_size_t row = 0; row < num_data_; ++row) {
      gp[row] = static_cast<float>(
                    SplitMixUnit(phase_seed ^ (static_cast<uint64_t>(row) * 0xD6E8FEB86659FD93ULL))) -
                0.5f;
      hp[row] = static_cast<float>(
                    SplitMixUnit((phase_seed + 1ULL) ^ (static_cast<uint64_t>(row) * 0xA5A3564E27F8862DULL))) -
                0.5f;
    }
    ef_gphase_ptr_ = gp;
    ef_hphase_ptr_ = hp;
  } else {
    ef_residuals_.clear();
    ef_residuals_ptr_ = nullptr;
    ef_residuals_size_ = 0;
    ef_gphase_.clear();
    ef_hphase_.clear();
    ef_gphase_ptr_ = nullptr;
    ef_hphase_ptr_ = nullptr;
  }
}

void MetalTreeLearner::ResetIsConstantHessian(bool is_constant_hessian) {
  if (is_constant_hessian_ != is_constant_hessian) {
    is_constant_hessian_ = is_constant_hessian;
    if (shared_dataset_src_ == nullptr && !ef_residuals_.empty()) {
      std::fill(ef_residuals_.begin(), ef_residuals_.end(), static_cast<int8_t>(0));
    }
  }
  if (wide_learner_ != nullptr) {
    wide_learner_->SetConstantHessian(is_constant_hessian);
  }
}

void MetalTreeLearner::ResetTrainingData(const Dataset* train_data, bool is_constant_hessian) {
  full_train_data_ = train_data;
  ResetTrainingDataInner(train_data, is_constant_hessian, true);
}

void MetalTreeLearner::ResetTrainingDataInner(const Dataset* train_data,
                                              bool is_constant_hessian,
                                              bool reset_multi_val_bin) {
  train_data_ = train_data;
  is_constant_hessian_ = is_constant_hessian;
  num_data_ = train_data_->num_data();
  use_i32_hist_ = (num_data_ <= kMaxI32HistRows);
  CHECK_EQ(num_features_, train_data_->num_features());
  honest_orig_used_indices_ = nullptr;
  honest_orig_num_used_ = 0;
  honest_est_active_ = false;
  data_partition_.reset();
  if (pl_trainer_ != nullptr) {
    pl_trainer_->InvalidateCache();
  }
  if (adv_ != nullptr) {
    adv_->ResetDataset();
  }
  if (leaf_ops_ != nullptr) {
    leaf_ops_->ResetDataset();
  }
  honest_fixed_cache_valid_ = false;
  if (reset_multi_val_bin) {
    col_sampler_.SetTrainingData(train_data_);
  }
  wide_mode_requested_ = (shared_dataset_src_ == nullptr) &&
                         MetalWideTreeLearner::CanUse(train_data_, config_, col_sampler_);
  if (wide_mode_requested_) {
    wide_learner_.reset(new MetalWideTreeLearner(config_));
    wide_learner_->Init(train_data_, config_, col_sampler_, is_constant_hessian);
    return;
  }
  if (wide_learner_ != nullptr) {
    wide_learner_.reset();
    best_split_per_leaf_.resize(config_->num_leaves);
    leaf_begin_.assign(config_->num_leaves, 0);
    leaf_count_.assign(config_->num_leaves, 0);
    leaf_states_.resize(config_->num_leaves);
    constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, num_features_));
    allocated_num_leaves_ = config_->num_leaves;
  }
  if (constraints_ != nullptr) {
    constraints_->SetFeatureMeta(train_data_);
  }
  if (shared_dataset_src_ != nullptr && shared_dataset_src_->splits_wide_features_ && !SplitsWideFeatures()) {
    shared_dataset_src_ = nullptr;  // this learner cannot use features that were cut into several columns
  }
  const bool donor_sparse_ok =
      (shared_dataset_src_ != nullptr) &&
      ((!shared_dataset_src_->has_sparse_cols_ && !shared_dataset_src_->has_subbyte_cols_) ||
       (config_->tree_growth != std::string("oblivious") &&
        config_->era_split_mode == std::string("none")));
  if (donor_sparse_ok) {
    AttachSharedDatasetFrom(shared_dataset_src_);
  } else {
    ExtractDatasetToMetal();
  }
  ResetErrorFeedbackBuffer();
  allocated_hist_leaves_ = 0;
  AllocateHistBuffers(config_->num_leaves);
  allocated_num_leaves_ = config_->num_leaves;
  last_config_oblivious_ = (config_->tree_growth == std::string("oblivious"));
  if (cegb_ != nullptr) {
    cegb_->ResetForNewData();
  }
  if (config_->linear_tree) {
    InitLinear(train_data_, config_->num_leaves);
  }
  if (config_->tree_growth == std::string("oblivious") &&
      ObliviousCEGBState::HasPenaltyConfig(config_)) {
    oblivious_cegb_.Configure(config_, train_data_, /*preserve_history=*/false);
  } else {
    oblivious_cegb_.Reset();
  }
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;
  if (oblivious_trainer_ != nullptr) {
    oblivious_trainer_->InvalidateDatasetMeta();
  }
}

void MetalTreeLearner::InitLinear(const Dataset* train_data, const int /*max_leaves*/) {
  if (adv_ != nullptr && train_data != nullptr) {
    adv_->InitLinearTree(train_data);
  }
}

void MetalTreeLearner::ResetConfig(const Config* config) {
  const bool prev_oblivious = last_config_oblivious_;
  const bool leaves_changed = (allocated_num_leaves_ != config->num_leaves);
  config_ = config;
  const bool now_oblivious = (config_->tree_growth == std::string("oblivious"));
  last_config_oblivious_ = now_oblivious;
  if (prev_oblivious && !now_oblivious) {
    last_tree_oblivious_ = false;
    oblivious_indices_materialized_ = false;
  }
  if (wide_learner_ != nullptr) {
    col_sampler_.SetConfig(config_);
    if (train_data_ != nullptr &&
        MetalWideTreeLearner::CanUse(train_data_, config_, col_sampler_)) {
      wide_learner_->ResetConfig(config_, col_sampler_);
      return;
    }
    if (!config_->split_select_weights.empty() || !config_->always_split_variables.empty() ||
        !config_->feature_groups.empty() || !config_->feature_group_weights.empty()) {
      Log::Fatal("split_select_weights, always_split_variables, feature_groups and "
                 "feature_group_weights on Metal need numerical features with at most 256 bins "
                 "and none of the special tree modes or L1-type objectives; use device_type=cpu.");
    }
    wide_learner_.reset();
    wide_mode_requested_ = false;
    best_split_per_leaf_.resize(config_->num_leaves);
    leaf_begin_.assign(config_->num_leaves, 0);
    leaf_count_.assign(config_->num_leaves, 0);
    leaf_states_.resize(config_->num_leaves);
    allocated_num_leaves_ = config_->num_leaves;
    if (train_data_ != nullptr) {
      ExtractDatasetToMetal();
      allocated_hist_leaves_ = 0;
    }
  } else if (shared_dataset_src_ == nullptr && train_data_ != nullptr) {
    col_sampler_.SetConfig(config_);
    if (MetalWideTreeLearner::CanUse(train_data_, config_, col_sampler_)) {
      wide_mode_requested_ = true;
      wide_learner_.reset(new MetalWideTreeLearner(config_));
      wide_learner_->Init(train_data_, config_, col_sampler_, is_constant_hessian_);
      if (used_data_indices_ != nullptr) {
        wide_learner_->SetBaggingData(used_data_indices_, used_data_count_);
      }
      return;
    }
    if (!config_->split_select_weights.empty() || !config_->always_split_variables.empty() ||
        !config_->feature_groups.empty() || !config_->feature_group_weights.empty()) {
      Log::Fatal("split_select_weights, always_split_variables, feature_groups and "
                 "feature_group_weights on Metal need numerical features with at most 256 bins "
                 "and none of the special tree modes or L1-type objectives; use device_type=cpu.");
    }
  }
  if ((has_sparse_cols_ || has_subbyte_cols_) && train_data_ != nullptr &&
      (now_oblivious || config_->era_split_mode != std::string("none"))) {
    shared_dataset_src_ = nullptr;
    ExtractDatasetToMetal();
  }
  if (splits_wide_features_ && train_data_ != nullptr && !SplitsWideFeatures()) {
    StopSplittingWideFeatures();
  }
  if (leaves_changed) {
    best_split_per_leaf_.resize(config_->num_leaves);
    leaf_begin_.assign(config_->num_leaves, 0);
    leaf_count_.assign(config_->num_leaves, 0);
    leaf_states_.resize(config_->num_leaves);
    allocated_num_leaves_ = config_->num_leaves;
  }
  if (!now_oblivious &&
      (leaves_changed || allocated_hist_leaves_ < config_->num_leaves || allocated_hist_i32_ != use_i32_hist_)) {
    AllocateHistBuffers(config_->num_leaves);
  }
  if (ef_quant_mode_ != config_->quant_mode ||
      ef_qbins_ != std::max(2, config_->num_grad_quant_bins) ||
      ef_seed_ != config_->seed ||
      ef_num_slots_ != std::max(1, config_->num_class)) {
    ResetErrorFeedbackBuffer();
  }
  col_sampler_.SetConfig(config_);
  if (num_features_ > 0) {
    HistogramPool::SetFeatureInfo<true, true>(train_data_, config_, &host_feat_metas_);
    for (int f = 0; f < num_features_; ++f) {
      host_feat_metas_[f].offset = 0;
    }
    if (shared_dataset_src_ == nullptr && metal_->feat_meta != nil && gpu_num_features_ > 0) {
      auto* metas = reinterpret_cast<metal::MetalFeatMeta*>(metal_->feat_meta.contents);
      for (uint32_t g = 0; g < gpu_num_features_; ++g) {
        int f = gpu_to_feat_[g];
        metas[g].penalty = static_cast<float>(host_feat_metas_[f].penalty);
        metas[g].monotone_type = static_cast<int32_t>(host_feat_metas_[f].monotone_type);
        metas[g].inner_feat = static_cast<uint32_t>(f);
      }
    }
  }
  if (config_->tree_growth != std::string("oblivious") && CostEfficientGradientBoosting::IsEnable(config_)) {
    if (cegb_ == nullptr) {
      cegb_.reset(new CostEfficientGradientBoosting(this));
    }
    cegb_->Init();
  } else {
    cegb_.reset();
  }
  if (config_->tree_growth == std::string("oblivious") &&
      (ObliviousCEGBState::HasPenaltyConfig(config_) || oblivious_cegb_.TrackLazyHistory())) {
    oblivious_cegb_.Configure(config_, train_data_, /*preserve_history=*/true);
  } else {
    oblivious_cegb_.Reset();
  }
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, num_features_));
  constraints_->SetFeatureMeta(train_data_);
  honest_fixed_cache_valid_ = false;
  if (!config_->honest && honest_est_active_) {
    honest_est_active_ = false;
    used_data_indices_ = honest_orig_used_indices_;
    used_data_count_ = (honest_orig_used_indices_ != nullptr) ? honest_orig_num_used_ : num_data_;
  }
  if (config_->linear_tree && train_data_ != nullptr) {
    InitLinear(train_data_, config_->num_leaves);
  }
}

void MetalTreeLearner::ExtractDatasetToMetal() {
  // Other learners may use these buffers too (AttachSharedDatasetFrom), and go on with the layout that they know.
  for (auto* buffer : {&metal_->tiled_bins, &metal_->common_bins, &metal_->col_bins, &metal_->sparse_col_meta,
                       &metal_->sparse_rows, &metal_->sparse_bins, &metal_->subbyte_col_meta, &metal_->subbyte_data,
                       &metal_->feat_meta}) {
    *buffer = nil;
  }
  feat_to_gpu_.assign(num_features_, -1);
  gpu_to_feat_.clear();
  wide_feats_.clear();
  wide_cols_.clear();

  const bool allow_subbyte_cols =
      (config_ == nullptr ||
       (config_->tree_growth != std::string("oblivious") &&
        config_->era_split_mode == std::string("none")));
  const bool allow_sparse_cols = (num_data_ >= 1024) && allow_subbyte_cols;
  const size_t max_sparse_nnz_per_col =
      (num_data_ > 0) ? (static_cast<size_t>(num_data_) * 3ULL) / 20ULL : 0ULL;

  const size_t dense_budget =
      std::max<size_t>(kMaxColBinsBytes, static_cast<size_t>([metal_->dev recommendedMaxWorkingSetSize]) / 8ULL);
  const char* compressed_env = std::getenv("FALCATA_METAL_COMPRESSED_COLUMNS");
  const bool force_compressed_cols = compressed_env != nullptr && std::strcmp(compressed_env, "1") == 0;

  struct SparseColExtract {
    int inner_feat = -1;
    uint32_t omitted_bin = 0u;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> bins;
  };
  struct SubByteColExtract {
    int inner_feat = -1;
    const uint8_t* raw_ptr = nullptr;
    uint8_t bit_type = 0u;
    uint8_t raw_to_bin[4]{0u, 0u, 0u, 0u};
    uint8_t num_bin = 0u;
    size_t raw_bytes = 0u;
    size_t aligned_bytes = 0u;
  };
  std::vector<int> dense_feats;
  std::vector<SparseColExtract> sparse_extracts;
  std::vector<SubByteColExtract> subbyte_extracts;
  dense_feats.reserve(num_features_);

  if (allow_subbyte_cols) {
    // Check sub-byte (1-bit / 2-bit) and sparse candidates without expanding sub-byte to 8-bit.
    std::vector<int> cand_feats;
    cand_feats.reserve(num_features_);
    for (int f = 0; f < num_features_; ++f) {
      const int nb = train_data_->FeatureNumBin(f);
      if (nb > 256) {
        wide_feats_.push_back(f);
        continue;
      }
      uint8_t bt = 0;
      uint32_t mb = 0, xb = 0, mfb = 0;
      const void* raw_ptr = train_data_->GetDenseFeatureData(f, &bt, &mb, &xb, &mfb);
      if (raw_ptr != nullptr && (bt == 1u || bt == 2u) && nb <= 4 && num_data_ > 0) {
        SubByteColExtract sb;
        sb.inner_feat = f;
        sb.raw_ptr = reinterpret_cast<const uint8_t*>(raw_ptr);
        sb.bit_type = bt;
        sb.num_bin = static_cast<uint8_t>(nb);
        const uint32_t offset = (mfb == 0u) ? 1u : 0u;
        const uint32_t n_raw = (bt == 1u) ? 2u : 4u;
        for (uint32_t r = 0u; r < n_raw; ++r) {
          uint32_t b = (r >= mb && r <= xb) ? (r - mb + offset) : mfb;
          sb.raw_to_bin[r] = static_cast<uint8_t>(std::min<uint32_t>(b, static_cast<uint32_t>(nb - 1)));
        }
        sb.raw_bytes = (bt == 1u) ? ((static_cast<size_t>(num_data_) + 7ULL) >> 3)
                                  : ((static_cast<size_t>(num_data_) + 3ULL) >> 2);
        sb.aligned_bytes = (sb.raw_bytes + 3ULL) & ~3ULL;
        subbyte_extracts.push_back(sb);
        continue;
      }
      const bool is_sparse_backing = (raw_ptr == nullptr);
      const BinMapper* bm = train_data_->FeatureBinMapper(f);
      if (allow_sparse_cols && (is_sparse_backing || bm->sparse_rate() >= 0.85)) {
        cand_feats.push_back(f);
      } else {
        dense_feats.push_back(f);
      }
    }

    if (!cand_feats.empty()) {
      std::vector<SparseColExtract> cand_res(cand_feats.size());
      std::vector<uint8_t> cand_ok(cand_feats.size(), 0u);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 4) if (cand_feats.size() >= 4)
      for (size_t ci = 0; ci < cand_feats.size(); ++ci) {
        const int f = cand_feats[ci];
        SparseColExtract ext;
        ext.inner_feat = f;
        bool exceeded = false;
        const bool visited = train_data_->ForEachFeatureNonDefault(
            f, &ext.omitted_bin, [&](data_size_t row, uint32_t bin) -> bool {
              if (ext.rows.size() >= max_sparse_nnz_per_col) {
                exceeded = true;
                return false;
              }
              ext.rows.push_back(static_cast<uint32_t>(row));
              ext.bins.push_back(static_cast<uint8_t>(bin));
              return true;
            });
        if (visited && !exceeded) {
          cand_res[ci] = std::move(ext);
          cand_ok[ci] = 1u;
        }
      }
      for (size_t ci = 0; ci < cand_feats.size(); ++ci) {
        if (cand_ok[ci] != 0u) {
          sparse_extracts.push_back(std::move(cand_res[ci]));
        } else {
          dense_feats.push_back(cand_feats[ci]);
        }
      }
      if (!sparse_extracts.empty()) {
        size_t total_sparse_nnz = 0;
        for (const auto& se : sparse_extracts) {
          total_sparse_nnz += se.rows.size();
        }
        const size_t max_u32_nnz = static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 256ULL;
        const size_t total_gpu_feats = dense_feats.size() + sparse_extracts.size();
        const size_t n_pad_est = (static_cast<size_t>(num_data_) + 3ULL) & ~3ULL;
        const size_t full_dense_f_pad = (total_gpu_feats + 7ULL) & ~7ULL;
        const size_t full_dense_col_bytes = total_gpu_feats * n_pad_est;
        const size_t full_dense_tiled_bytes = full_dense_f_pad * n_pad_est;
        const size_t sparse_bytes =
            total_sparse_nnz * (sizeof(uint32_t) + sizeof(uint8_t)) +
            static_cast<size_t>(num_data_) * sizeof(int32_t);
        const size_t dense_rem_f_pad = (dense_feats.size() + 7ULL) & ~7ULL;
        const size_t hybrid_bytes =
            dense_feats.size() * n_pad_est + dense_rem_f_pad * n_pad_est + sparse_bytes;
        const bool saves_large_mem =
            (full_dense_col_bytes + full_dense_tiled_bytes > dense_budget) &&
            (hybrid_bytes * 4ULL <= (full_dense_col_bytes + full_dense_tiled_bytes) * 3ULL);
        bool demote_sparse = false;
        if (total_sparse_nnz > max_u32_nnz) {
          Log::Warning("MetalTreeLearner: aggregate sparse non-default count (%zu) exceeds 32-bit "
                       "offset limit; demoting sparse columns to dense storage.",
                       total_sparse_nnz);
          demote_sparse = true;
        } else if (!force_compressed_cols && !saves_large_mem) {
          // Only dense columns can grow whole trees on the GPU (one command buffer per tree), so
          // compress only when the dense buffers would take a large share of memory.
          demote_sparse = true;
        }
        if (demote_sparse) {
          for (const auto& se : sparse_extracts) {
            dense_feats.push_back(se.inner_feat);
          }
          sparse_extracts.clear();
        }
      }
    }
  } else {
    for (int f = 0; f < num_features_; ++f) {
      if (train_data_->FeatureNumBin(f) <= 256) {
        dense_feats.push_back(f);
      } else {
        wide_feats_.push_back(f);
      }
    }
  }
  // Keep sub-byte storage when sub-byte columns are a majority or materially reduce memory
  // beyond kMaxColBinsBytes; otherwise demote minority 1/2-bit columns to dense so ordinary
  // datasets with a handful of binary flags keep single-CB device-tree and concurrent fast paths.
  if (!subbyte_extracts.empty()) {
    const size_t total_gpu_feats =
        dense_feats.size() + sparse_extracts.size() + subbyte_extracts.size();
    const size_t n_pad_est = (static_cast<size_t>(num_data_) + 3ULL) & ~3ULL;
    const size_t full_dense_f_pad = (total_gpu_feats + 7ULL) & ~7ULL;
    const size_t full_dense_bytes =
        total_gpu_feats * n_pad_est + full_dense_f_pad * n_pad_est;
    size_t sb_bytes = 0ULL;
    for (const auto& sb : subbyte_extracts) {
      sb_bytes += sb.aligned_bytes;
    }
    const size_t rem_dense = dense_feats.size();
    const size_t rem_f_pad = (rem_dense + 7ULL) & ~7ULL;
    const size_t hybrid_bytes = rem_dense * n_pad_est + rem_f_pad * n_pad_est + sb_bytes;
    const bool saves_large_mem =
        (full_dense_bytes > dense_budget) && (hybrid_bytes * 4ULL <= full_dense_bytes * 3ULL);
    if (!force_compressed_cols && !saves_large_mem) {
      for (const auto& sb : subbyte_extracts) {
        dense_feats.push_back(sb.inner_feat);
      }
      subbyte_extracts.clear();
    }
  }
  // Always keep dense_feats sorted in ascending inner-feature order so gpu_to_feat_ stays
  // strictly aligned with active_gpu_feats even when sparse or sub-byte candidates were demoted.
  std::sort(dense_feats.begin(), dense_feats.end());

  // Whole trees need every feature on the GPU, and no compressed columns.
  splits_wide_features_ = !wide_feats_.empty() && sparse_extracts.empty() && subbyte_extracts.empty() &&
                          SplitsWideFeatures();
  if (splits_wide_features_) {
    dense_feats.insert(dense_feats.end(), wide_feats_.begin(), wide_feats_.end());
    std::sort(dense_feats.begin(), dense_feats.end());
    wide_feats_.clear();
  } else if (!wide_feats_.empty() && num_data_ > 0) {
    Log::Warning("MetalTreeLearner: %d features have more than 256 bins and are searched on the CPU, which is "
                 "slower. max_bin=255 keeps them on the GPU.", static_cast<int>(wide_feats_.size()));
  }
  wide_columns_.clear();

  for (int f : dense_feats) {
    feat_to_gpu_[f] = static_cast<int32_t>(gpu_to_feat_.size());
    if (splits_wide_features_) {
      const BinMapper* bm = train_data_->FeatureBinMapper(f);
      const std::vector<WideColumn> cut =
          (bm->num_bin() > 256) ? CutWideFeature(bm) : std::vector<WideColumn>(1);  // cnt 0: the feature itself
      wide_columns_.insert(wide_columns_.end(), cut.begin(), cut.end());
      gpu_to_feat_.insert(gpu_to_feat_.end(), cut.size(), f);
    } else {
      gpu_to_feat_.push_back(f);
    }
  }
  num_dense_gpu_features_ = static_cast<uint32_t>(gpu_to_feat_.size());
  for (const auto& se : sparse_extracts) {
    feat_to_gpu_[se.inner_feat] = static_cast<int32_t>(gpu_to_feat_.size());
    gpu_to_feat_.push_back(se.inner_feat);
  }
  num_sparse_gpu_features_ = static_cast<uint32_t>(sparse_extracts.size());
  has_sparse_cols_ = (num_sparse_gpu_features_ > 0u);
  for (const auto& sb : subbyte_extracts) {
    feat_to_gpu_[sb.inner_feat] = static_cast<int32_t>(gpu_to_feat_.size());
    gpu_to_feat_.push_back(sb.inner_feat);
  }
  num_subbyte_gpu_features_ = static_cast<uint32_t>(subbyte_extracts.size());
  has_subbyte_cols_ = (num_subbyte_gpu_features_ > 0u);
  gpu_num_features_ = static_cast<uint32_t>(gpu_to_feat_.size());
  f_pad_ = (num_dense_gpu_features_ + 7u) & ~7u;
  if (f_pad_ == 0 && num_dense_gpu_features_ == 0 && !has_sparse_cols_ && !has_subbyte_cols_ && num_data_ > 0) {
    f_pad_ = 8u;
  }
  fg_count_ = f_pad_ / 8u;
  n_pad_ = (static_cast<uint32_t>(num_data_) + 3u) & ~3u;
  if (n_pad_ == 0) n_pad_ = 4u;

  if (num_features_ > 0) {
    HistogramPool::SetFeatureInfo<true, true>(train_data_, config_, &host_feat_metas_);
    for (int f = 0; f < num_features_; ++f) {
      host_feat_metas_[f].offset = 0;
    }
  }

  EnsureSharedBuffer(metal_->dev, metal_->indices_a, static_cast<size_t>(std::max(1, num_data_)) * sizeof(data_size_t));
  EnsureSharedBuffer(metal_->dev, metal_->indices_b, static_cast<size_t>(std::max(1, num_data_)) * sizeof(data_size_t));
  metal_->indices_a_ptr = reinterpret_cast<data_size_t*>(metal_->indices_a.contents);
  metal_->indices_b_ptr = reinterpret_cast<data_size_t*>(metal_->indices_b.contents);
  metal_->indices_ptr = metal_->indices_a_ptr;
  scratch_indices_.resize(num_data_);

  EnsureSharedBuffer(metal_->dev, metal_->gh_a, static_cast<size_t>(n_pad_) * 2ULL * sizeof(int32_t));
  EnsureSharedBuffer(metal_->dev, metal_->packed_gh_a, static_cast<size_t>(n_pad_) * sizeof(uint32_t));
  metal_->gh_a_ptr = reinterpret_cast<int32_t*>(metal_->gh_a.contents);
  metal_->packed_a_ptr = reinterpret_cast<uint32_t*>(metal_->packed_gh_a.contents);
  EnsureSharedBuffer(metal_->dev, metal_->cat_act_indices,
                     static_cast<size_t>(std::max<uint32_t>(1u, gpu_num_features_)) * sizeof(uint32_t));

  if (gpu_num_features_ > 0 && num_data_ > 0) {
    EnsureSharedBuffer(metal_->dev, metal_->feat_meta,
                       static_cast<size_t>(gpu_num_features_) * sizeof(metal::MetalFeatMeta));
    auto* metas = reinterpret_cast<metal::MetalFeatMeta*>(metal_->feat_meta.contents);
    EnsureSharedBuffer(metal_->dev, metal_->common_bins, static_cast<size_t>(gpu_num_features_) * sizeof(uint32_t));
    auto* common_bins = reinterpret_cast<uint32_t*>(metal_->common_bins.contents);
    uint32_t num_skipping = 0u;
    for (uint32_t g = 0; g < gpu_num_features_; ++g) {
      int f = gpu_to_feat_[g];
      const BinMapper* bm = train_data_->FeatureBinMapper(f);
      const bool skip = bm->sparse_rate() >= kMinCommonBinShare;
      common_bins[g] = (bm->GetMostFreqBin() & 0xFFu) | (skip ? 0x100u : 0u);
      num_skipping += skip ? 1u : 0u;
      int nb = bm->num_bin();
      MissingType mt = bm->missing_type();
      uint32_t mode = 2u;
      if (nb > 2 && mt != MissingType::None) {
        mode = (mt == MissingType::Zero) ? 0u : 1u;
      } else {
        mode = (mt != MissingType::NaN) ? 2u : 3u;
      }
      metas[g].num_bin = static_cast<uint32_t>(nb);
      metas[g].default_bin = bm->GetDefaultBin();
      metas[g].missing_mode = mode;
      metas[g].is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
      metas[g].penalty = static_cast<float>(host_feat_metas_[f].penalty);
      metas[g].real_feat = static_cast<uint32_t>(train_data_->RealFeatureIndex(f));
      metas[g].monotone_type = static_cast<int32_t>(host_feat_metas_[f].monotone_type);
      metas[g].inner_feat = static_cast<uint32_t>(f);
      if (IsWideColumn(g)) {
        metas[g].num_bin = wide_columns_[g].num_bin();
        metas[g].default_bin = 0u;
        common_bins[g] = 0u;
      }
    }
    skips_common_bins_ = 2u * num_skipping >= gpu_num_features_;

    EnsureSharedBuffer(metal_->dev, metal_->active_feats,
                       static_cast<size_t>(gpu_num_features_) * sizeof(uint32_t));

    if (num_dense_gpu_features_ > 0u) {
      size_t tiled_bytes = static_cast<size_t>(fg_count_) * n_pad_ * 8ULL;
      size_t col_bytes = static_cast<size_t>(num_dense_gpu_features_) * n_pad_;
      // A second copy by column makes partitioning cheaper, where memory allows it.
      has_col_bins_ = col_bytes <= std::max<size_t>(
          kMaxColBinsBytes, static_cast<size_t>([metal_->dev recommendedMaxWorkingSetSize]) / 32ULL);

      EnsureSharedBuffer(metal_->dev, metal_->tiled_bins, tiled_bytes);
      metal_->tiled_bins_ptr = reinterpret_cast<uint8_t*>(metal_->tiled_bins.contents);

      if (has_col_bins_) {
        EnsureSharedBuffer(metal_->dev, metal_->col_bins, col_bytes);
        metal_->col_bins_ptr = reinterpret_cast<uint8_t*>(metal_->col_bins.contents);
      } else {
        metal_->col_bins = nil;
        metal_->col_bins_ptr = nullptr;
      }

      auto* tiled64 = reinterpret_cast<uint64_t*>(metal_->tiled_bins_ptr);
      if (has_col_bins_) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
        for (uint32_t g = 0; g < num_dense_gpu_features_; ++g) {
          uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
          ExtractGpuColumn(g, col);
          for (uint32_t k = static_cast<uint32_t>(num_data_); k < n_pad_; ++k) {
            col[k] = 0u;
          }
        }
        if (splits_wide_features_) {
          // Most columns of a wide feature hold one of their two end values nearly everywhere.
          uint32_t num_wide_skipping = 0u;
          #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1) reduction(+:num_wide_skipping)
          for (uint32_t g = 0; g < num_dense_gpu_features_; ++g) {
            if (!IsWideColumn(g)) continue;
            const uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
            std::array<data_size_t, 256> count{};
            for (data_size_t r = 0; r < num_data_; ++r) ++count[col[r]];
            const auto most = std::max_element(count.begin(), count.end());
            if (static_cast<double>(*most) >= kMinCommonBinShare * num_data_) {
              common_bins[g] = static_cast<uint32_t>(most - count.begin()) | 0x100u;
              ++num_wide_skipping;
            }
          }
          skips_common_bins_ = 2u * (num_skipping + num_wide_skipping) >= gpu_num_features_;
        }
        constexpr data_size_t kRowTile = 4096;
        const uint32_t n_tiles = static_cast<uint32_t>((num_data_ + kRowTile - 1) / kRowTile);
        const uint32_t total_work = fg_count_ * n_tiles;
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (uint32_t wt = 0; wt < total_work; ++wt) {
          const uint32_t fg = wt / n_tiles;
          const uint32_t rt = wt % n_tiles;
          const data_size_t r0 = static_cast<data_size_t>(rt) * kRowTile;
          const data_size_t r1 = std::min(r0 + kRowTile, num_data_);
          const uint32_t g0 = fg * 8u;
          const uint32_t nfeat = std::min(8u, num_dense_gpu_features_ - g0);
          uint64_t* dst64 = tiled64 + static_cast<size_t>(fg) * n_pad_;
          if (nfeat == 8u) {
            const uint8_t* c0 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 0u) * n_pad_;
            const uint8_t* c1 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 1u) * n_pad_;
            const uint8_t* c2 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 2u) * n_pad_;
            const uint8_t* c3 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 3u) * n_pad_;
            const uint8_t* c4 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 4u) * n_pad_;
            const uint8_t* c5 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 5u) * n_pad_;
            const uint8_t* c6 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 6u) * n_pad_;
            const uint8_t* c7 = metal_->col_bins_ptr + static_cast<size_t>(g0 + 7u) * n_pad_;
            for (data_size_t r = r0; r < r1; ++r) {
              dst64[r] = static_cast<uint64_t>(c0[r]) |
                         (static_cast<uint64_t>(c1[r]) << 8) |
                         (static_cast<uint64_t>(c2[r]) << 16) |
                         (static_cast<uint64_t>(c3[r]) << 24) |
                         (static_cast<uint64_t>(c4[r]) << 32) |
                         (static_cast<uint64_t>(c5[r]) << 40) |
                         (static_cast<uint64_t>(c6[r]) << 48) |
                         (static_cast<uint64_t>(c7[r]) << 56);
            }
          } else {
            const uint8_t* cols[8]{};
            for (uint32_t df = 0u; df < nfeat; ++df) {
              cols[df] = metal_->col_bins_ptr + static_cast<size_t>(g0 + df) * n_pad_;
            }
            for (data_size_t r = r0; r < r1; ++r) {
              uint64_t val = 0ULL;
              for (uint32_t df = 0u; df < nfeat; ++df) {
                val |= static_cast<uint64_t>(cols[df][r]) << (df * 8u);
              }
              dst64[r] = val;
            }
          }
          if (rt + 1u == n_tiles) {
            for (uint32_t r = static_cast<uint32_t>(num_data_); r < n_pad_; ++r) {
              dst64[r] = 0ULL;
            }
          }
        }
      } else {
        std::memset(metal_->tiled_bins_ptr, 0, tiled_bytes);
        #pragma omp parallel num_threads(OMP_NUM_THREADS())
        {
          std::vector<uint8_t> tmp(static_cast<size_t>(num_data_) * 8ULL);
          #pragma omp for schedule(dynamic, 1)
          for (uint32_t fg = 0; fg < fg_count_; ++fg) {
            const uint32_t g0 = fg * 8u;
            const uint32_t nfeat = std::min(8u, num_dense_gpu_features_ - g0);
            for (uint32_t df = 0u; df < nfeat; ++df) {
              ExtractGpuColumn(g0 + df, tmp.data() + static_cast<size_t>(df) * num_data_);
            }
            uint64_t* dst64 = tiled64 + static_cast<size_t>(fg) * n_pad_;
            for (data_size_t r = 0; r < num_data_; ++r) {
              uint64_t val = 0ULL;
              for (uint32_t df = 0u; df < nfeat; ++df) {
                val |= static_cast<uint64_t>(tmp[static_cast<size_t>(df) * num_data_ + r]) << (df * 8u);
              }
              dst64[r] = val;
            }
          }
        }
      }
    } else {
      // All GPU features are sparse-compressed: skip allocating dense tiled_bins / col_bins!
      has_col_bins_ = false;
      metal_->col_bins = nil;
      metal_->col_bins_ptr = nullptr;
      EnsureSharedBuffer(metal_->dev, metal_->tiled_bins, 64u);
      metal_->tiled_bins_ptr = reinterpret_cast<uint8_t*>(metal_->tiled_bins.contents);
    }

    if (has_sparse_cols_) {
      size_t total_nnz = 0;
      for (const auto& se : sparse_extracts) {
        total_nnz += se.rows.size();
      }
      EnsureSharedBuffer(metal_->dev, metal_->sparse_col_meta,
                         static_cast<size_t>(num_sparse_gpu_features_) * sizeof(metal::MetalSparseColMeta));
      EnsureSharedBuffer(metal_->dev, metal_->sparse_rows,
                         std::max<size_t>(1u, total_nnz) * sizeof(uint32_t));
      EnsureSharedBuffer(metal_->dev, metal_->sparse_bins,
                         std::max<size_t>(1u, total_nnz) * sizeof(uint8_t));
      EnsureSharedBuffer(metal_->dev, metal_->row_leaf_id,
                         static_cast<size_t>(num_data_) * sizeof(int32_t));
      metal_->sparse_col_meta_ptr =
          reinterpret_cast<metal::MetalSparseColMeta*>(metal_->sparse_col_meta.contents);
      metal_->sparse_rows_ptr = reinterpret_cast<uint32_t*>(metal_->sparse_rows.contents);
      metal_->sparse_bins_ptr = reinterpret_cast<uint8_t*>(metal_->sparse_bins.contents);
      metal_->row_leaf_id_ptr = reinterpret_cast<int32_t*>(metal_->row_leaf_id.contents);
      sparse_flip_mask_.assign(static_cast<size_t>(num_data_), 0u);
      sparse_col_nnz_.resize(num_sparse_gpu_features_, 0u);

      uint32_t cursor = 0u;
      for (uint32_t sg = 0; sg < num_sparse_gpu_features_; ++sg) {
        const auto& se = sparse_extracts[sg];
        const uint32_t cnt = static_cast<uint32_t>(se.rows.size());
        sparse_col_nnz_[sg] = cnt;
        metal_->sparse_col_meta_ptr[sg].begin = cursor;
        metal_->sparse_col_meta_ptr[sg].end = cursor + cnt;
        metal_->sparse_col_meta_ptr[sg].omitted_bin = se.omitted_bin;
        metal_->sparse_col_meta_ptr[sg].pad0 = 0u;
        if (cnt > 0u) {
          std::memcpy(metal_->sparse_rows_ptr + cursor, se.rows.data(), cnt * sizeof(uint32_t));
          std::memcpy(metal_->sparse_bins_ptr + cursor, se.bins.data(), cnt * sizeof(uint8_t));
          cursor += cnt;
        }
      }
    } else {
      metal_->sparse_col_meta = nil;
      metal_->sparse_rows = nil;
      metal_->sparse_bins = nil;
      metal_->row_leaf_id = nil;
      metal_->sparse_col_meta_ptr = nullptr;
      metal_->sparse_rows_ptr = nullptr;
      metal_->sparse_bins_ptr = nullptr;
      metal_->row_leaf_id_ptr = nullptr;
      sparse_flip_mask_.clear();
      sparse_col_nnz_.clear();
    }

    if (has_subbyte_cols_) {
      size_t total_sb_bytes = 0ULL;
      for (const auto& sb : subbyte_extracts) {
        total_sb_bytes += sb.aligned_bytes;
      }
      EnsureSharedBuffer(metal_->dev, metal_->subbyte_col_meta,
                         static_cast<size_t>(num_subbyte_gpu_features_) *
                             sizeof(metal::MetalSubByteColMeta));
      EnsureSharedBuffer(metal_->dev, metal_->subbyte_data,
                         std::max<size_t>(64ULL, total_sb_bytes));
      metal_->subbyte_col_meta_ptr =
          reinterpret_cast<metal::MetalSubByteColMeta*>(metal_->subbyte_col_meta.contents);
      metal_->subbyte_data_ptr = reinterpret_cast<uint8_t*>(metal_->subbyte_data.contents);

      uint64_t sb_cursor = 0ULL;
      for (uint32_t si = 0; si < num_subbyte_gpu_features_; ++si) {
        const auto& sb = subbyte_extracts[si];
        auto& cm = metal_->subbyte_col_meta_ptr[si];
        cm.byte_offset = sb_cursor;
        cm.bit_type = sb.bit_type;
        cm.raw_to_bin[0] = sb.raw_to_bin[0];
        cm.raw_to_bin[1] = sb.raw_to_bin[1];
        cm.raw_to_bin[2] = sb.raw_to_bin[2];
        cm.raw_to_bin[3] = sb.raw_to_bin[3];
        cm.num_bin = sb.num_bin;
        cm.pad0 = 0u;
        uint8_t* dst = metal_->subbyte_data_ptr + sb_cursor;
        if (sb.raw_bytes > 0u) {
          std::memcpy(dst, sb.raw_ptr, sb.raw_bytes);
        }
        if (sb.aligned_bytes > sb.raw_bytes) {
          std::memset(dst + sb.raw_bytes, 0, sb.aligned_bytes - sb.raw_bytes);
        }
        sb_cursor += sb.aligned_bytes;
      }
    } else {
      metal_->subbyte_col_meta = nil;
      metal_->subbyte_data = nil;
      metal_->subbyte_col_meta_ptr = nullptr;
      metal_->subbyte_data_ptr = nullptr;
    }
  }

  if (!wide_feats_.empty() && num_data_ > 0) {
    wide_cols_.resize(wide_feats_.size());
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
    for (size_t wi = 0; wi < wide_feats_.size(); ++wi) {
      wide_cols_[wi].resize(static_cast<size_t>(num_data_));
      ExtractSingleFeatureU32(train_data_, wide_feats_[wi], num_data_, wide_cols_[wi].data());
    }
  }
}

bool MetalTreeLearner::IsWideColumn(uint32_t g) const {
  return splits_wide_features_ && wide_columns_[g].cnt > 0u;
}

void MetalTreeLearner::ExtractGpuColumn(uint32_t g, uint8_t* out) const {
  if (!IsWideColumn(g)) {
    ExtractSingleFeatureU8(train_data_, gpu_to_feat_[g], num_data_, out);
    return;
  }
  const WideColumn column = wide_columns_[g];
  std::vector<uint32_t> bins(static_cast<size_t>(num_data_));
  ExtractSingleFeatureU32(train_data_, gpu_to_feat_[g], num_data_, bins.data());
  for (data_size_t r = 0; r < num_data_; ++r) {
    const uint32_t bin = bins[r];
    out[r] = static_cast<uint8_t>(
        (column.nan_bin > 0u && bin == column.nan_bin) ? column.cnt + 1u
                                                       : std::min(bin - std::min(bin, column.first), column.cnt));
  }
}

void MetalTreeLearner::AllocateHistBuffers(int num_leaves) {
  if (config_ != nullptr && config_->tree_growth == std::string("oblivious")) {
    return;
  }
  if (gpu_num_features_ == 0 || num_leaves <= 0) return;
  allocated_hist_leaves_ = num_leaves;
  allocated_hist_i32_ = use_i32_hist_;
  const size_t elem_size = use_i32_hist_ ? sizeof(int32_t) : sizeof(int64_t);
  size_t hist_elems = static_cast<size_t>(num_leaves) * gpu_num_features_ * 256ULL;
  size_t hist_bytes = hist_elems * elem_size;
  EnsureSharedBuffer(metal_->dev, metal_->hist_g, hist_bytes);
  EnsureSharedBuffer(metal_->dev, metal_->hist_h, hist_bytes);
  if (use_i32_hist_) {
    metal_->hist_g32_ptr = reinterpret_cast<int32_t*>(metal_->hist_g.contents);
    metal_->hist_h32_ptr = reinterpret_cast<int32_t*>(metal_->hist_h.contents);
    metal_->hist_g64_ptr = nullptr;
    metal_->hist_h64_ptr = nullptr;
  } else {
    metal_->hist_g64_ptr = reinterpret_cast<int64_t*>(metal_->hist_g.contents);
    metal_->hist_h64_ptr = reinterpret_cast<int64_t*>(metal_->hist_h.contents);
    metal_->hist_g32_ptr = nullptr;
    metal_->hist_h32_ptr = nullptr;
  }

  EnsureSharedBuffer(metal_->dev, metal_->hist_leaves,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalHistLeafDesc));
  EnsureSharedBuffer(metal_->dev, metal_->sub_pairs,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalSubPair));
  EnsureSharedBuffer(metal_->dev, metal_->split_leaves,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalSplitLeafDesc));
  EnsureSharedBuffer(metal_->dev, metal_->split_out,
                     static_cast<size_t>(num_leaves) * gpu_num_features_ * sizeof(metal::MetalSplitOut));
  uint32_t num_cat_gpu = 0u;
  for (uint32_t g = 0; g < gpu_num_features_; ++g) {
    if (host_feat_metas_[gpu_to_feat_[g]].bin_type == BinType::CategoricalBin) {
      num_cat_gpu++;
    }
  }
  size_t cat_bs_bytes = static_cast<size_t>(num_leaves) * std::max<uint32_t>(1u, num_cat_gpu) *
                        8ULL * sizeof(uint32_t);
  EnsureSharedBuffer(metal_->dev, metal_->split_cat_bitsets, std::max<size_t>(64, cat_bs_bytes));
  EnsureSharedBuffer(metal_->dev, metal_->best_leaf_out,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalBestLeafOut));
  EnsureSharedBuffer(metal_->dev, metal_->dev_level_state,
                     16ULL * sizeof(metal::MetalDevLevelState));
  metal_->split_out_ptr = reinterpret_cast<metal::MetalSplitOut*>(metal_->split_out.contents);
  metal_->split_cat_bitsets_ptr = reinterpret_cast<uint32_t*>(metal_->split_cat_bitsets.contents);
  metal_->best_leaf_out_ptr = reinterpret_cast<metal::MetalBestLeafOut*>(metal_->best_leaf_out.contents);
}

void MetalTreeLearner::AllocateDeviceTreeBuffers(int max_leaves, data_size_t num_data) {
  if (gpu_num_features_ == 0 || max_leaves <= 0) return;
  const bool best_first = GrowsBestFirstByLevels();
  if (best_first && allocated_hist_leaves_ < MaxLevelLeaves(true)) {
    AllocateHistBuffers(MaxLevelLeaves(true));
  }
  const size_t ml = static_cast<size_t>(best_first ? kBestFirstGrowth * max_leaves : max_leaves);
  const size_t md = static_cast<size_t>(best_first ? MaxLevels() : std::max(1, config_->max_depth)) + 2;
  const size_t max_tiles = (static_cast<size_t>(std::max<data_size_t>(1, num_data)) + 2047ULL) / 2048ULL + ml + 8ULL;

  EnsurePrivateBuffer(metal_->dev, metal_->gh_b, static_cast<size_t>(n_pad_) * 2ULL * sizeof(int32_t));
  EnsurePrivateBuffer(metal_->dev, metal_->packed_gh_b, static_cast<size_t>(n_pad_) * sizeof(uint32_t));
  EnsureSharedBuffer(metal_->dev, metal_->dev_leaf_state, ml * sizeof(metal::MetalDevLeafState));
  EnsureSharedBuffer(metal_->dev, metal_->dev_tree_ctrl, sizeof(metal::MetalDevTreeCtrl));
  EnsureSharedBuffer(metal_->dev, metal_->dev_level_state, md * sizeof(metal::MetalDevLevelState));
  EnsureSharedBuffer(metal_->dev, metal_->dev_frontier_a, ml * sizeof(uint32_t));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_frontier_b, ml * sizeof(uint32_t));
  const size_t grown = best_first ? ml : 1ULL;
  EnsurePrivateBuffer(metal_->dev, metal_->dev_grown_splits, grown * sizeof(metal::MetalDevSplitRecord));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_grown_cat_bitsets, grown * 8ULL * sizeof(uint32_t));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_best_first_splits, grown * sizeof(metal::MetalBestFirstNode));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_best_first_leaves, grown * sizeof(metal::MetalBestFirstNode));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_best_first_heap, grown * 4ULL * sizeof(float));
  EnsurePrivateBuffer(metal_->dev, metal_->round_nodes, static_cast<size_t>(max_leaves) * 8ULL * sizeof(uint32_t));
  EnsurePrivateBuffer(metal_->dev, metal_->round_leaf_out, static_cast<size_t>(max_leaves) * 2ULL * sizeof(float));
  EnsurePrivateBuffer(metal_->dev, metal_->round_links, static_cast<size_t>(max_leaves) * sizeof(int32_t));
  const size_t mask_words = SamplesFeaturesByNode() ? ml * ((gpu_num_features_ + 31ULL) / 32ULL) : 1ULL;
  EnsurePrivateBuffer(metal_->dev, metal_->dev_node_masks, mask_words * sizeof(uint32_t));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_part_tasks, ml * sizeof(metal::MetalDevPartTask));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_part_tiles, max_tiles * sizeof(metal::MetalDevPartTile));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_part_bitmask, max_tiles * 64ULL * sizeof(uint32_t));
  EnsureSharedBuffer(metal_->dev, metal_->dev_tree_splits, ml * sizeof(metal::MetalDevSplitRecord));
  EnsureSharedBuffer(metal_->dev, metal_->dev_tree_cat_bitsets, ml * 8ULL * sizeof(uint32_t));
  EnsureSharedBuffer(metal_->dev, metal_->dev_indirect_args,
                     md * metal::kIndirectSlotsPerLevel * sizeof(metal::MetalIndirectEntry));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_lw_leaf_best, ml * sizeof(metal::MetalBestLeafOut));
  EnsurePrivateBuffer(metal_->dev, metal_->dev_lw_leaf_cat_bitsets, ml * 8ULL * sizeof(uint32_t));
  EnsureSharedBuffer(metal_->dev, metal_->dev_lw_eval_leaf_ids, 4ULL * sizeof(uint32_t));

  const size_t pbytes = 32ULL * gpu_num_features_ * 256ULL * sizeof(int32_t);
  EnsurePrivateBuffer(metal_->dev, metal_->partial_g, pbytes);
  EnsurePrivateBuffer(metal_->dev, metal_->partial_h, pbytes);
}

void MetalTreeLearner::SetBaggingData(const Dataset* subset,
                                      const data_size_t* used_indices,
                                      data_size_t num_data) {
  honest_est_active_ = false;
  if (subset == nullptr) {
    if (train_data_ != full_train_data_) {
      ResetTrainingDataInner(full_train_data_, is_constant_hessian_, false);
    }
    used_data_indices_ = used_indices;
    used_data_count_ = num_data;
    honest_orig_used_indices_ = used_indices;
    honest_orig_num_used_ = num_data;
    if (wide_learner_ != nullptr) {
      wide_learner_->SetBaggingData(used_indices, num_data);
    }
  } else {
    used_data_indices_ = nullptr;
    used_data_count_ = num_data;
    honest_orig_used_indices_ = nullptr;
    honest_orig_num_used_ = 0;
    ResetTrainingDataInner(subset, is_constant_hessian_, false);
    if (wide_learner_ != nullptr) {
      wide_learner_->SetBaggingData(nullptr, num_data);
    }
  }
}

void MetalTreeLearner::EnsureRootIndicesMaterialized() const {
  if (!root_implicit_iota_) return;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_data_ >= 2048)
  for (data_size_t i = 0; i < num_data_; ++i) {
    metal_->indices_ptr[i] = i;
  }
  root_implicit_iota_ = false;
}

const data_size_t* MetalTreeLearner::GetLeafDataIndices(int leaf, data_size_t* out_cnt) const {
  EnsureRootIndicesMaterialized();
  *out_cnt = leaf_count_[leaf];
  return metal_->indices_ptr + leaf_begin_[leaf];
}

void MetalTreeLearner::EnsureObliviousIndicesMaterialized(int num_leaves) const {
  if (!last_tree_oblivious_ || oblivious_indices_materialized_ || oblivious_trainer_ == nullptr) {
    return;
  }
  oblivious_trainer_->MaterializeLeafIndices(num_leaves, metal_->indices_ptr, &leaf_begin_, &leaf_count_);
  oblivious_indices_materialized_ = true;
  root_implicit_iota_ = false;
}

void MetalTreeLearner::PrepareTreeGradients(const score_t* gradients, const score_t* hessians,
                                            bool allow_device_tree, bool* out_use_device_tree) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const data_size_t n_used = leaf_count_[0];
  if (n_used <= 0) {
    leaf_states_[0].sum_grad = 0.0;
    leaf_states_[0].sum_hess = 0.0;
    if (out_use_device_tree != nullptr) {
      *out_use_device_tree = false;
    }
    return;
  }
  const bool has_bag = (used_data_indices_ != nullptr);
  const bool is_stoch = (config_->quant_mode == "stochastic");
  const bool is_fixed = (config_->quant_mode == "fixedpoint");
  const bool need_sum_abs = !(is_stoch || is_fixed);
  const int nthreads = std::max(1, OMP_NUM_THREADS());

  std::vector<double> t_sg(nthreads, 0.0);
  std::vector<double> t_sh(nthreads, 0.0);
  std::vector<double> t_mg(nthreads, 0.0);
  std::vector<double> t_mh(nthreads, 0.0);
  std::vector<double> t_ag(nthreads, 0.0);
  std::vector<double> t_ah(nthreads, 0.0);
  std::vector<uint8_t> t_sorted(nthreads, 1u);

  const double const_h0 = is_constant_hessian_
                              ? static_cast<double>(hessians[has_bag ? used_data_indices_[0] : 0])
                              : 0.0;

  int actual_threads = 1;
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    if (tid == 0) {
      actual_threads = nt;
    }
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * n_used) / nt);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * n_used) / nt);
    double sg = 0.0, sh = 0.0, mg = 0.0, mh = 0.0, sag = 0.0, sah = 0.0;
    uint8_t local_sorted = 1u;
    if (!has_bag) {
      data_size_t i = s;
#if defined(__ARM_NEON) || defined(__aarch64__)
      if (is_constant_hessian_) {
        float32x4_t vmax_g = vdupq_n_f32(0.0f);
        float64x2_t vsum_g0 = vdupq_n_f64(0.0);
        float64x2_t vsum_g1 = vdupq_n_f64(0.0);
        if (need_sum_abs) {
          float64x2_t vabs_g0 = vdupq_n_f64(0.0);
          float64x2_t vabs_g1 = vdupq_n_f64(0.0);
          for (; i + 4 <= e; i += 4) {
            float32x4_t vg = vld1q_f32(gradients + i);
            float32x4_t avg = vabsq_f32(vg);
            vmax_g = vmaxq_f32(vmax_g, avg);
            vsum_g0 = vaddq_f64(vsum_g0, vcvt_f64_f32(vget_low_f32(vg)));
            vsum_g1 = vaddq_f64(vsum_g1, vcvt_high_f64_f32(vg));
            vabs_g0 = vaddq_f64(vabs_g0, vcvt_f64_f32(vget_low_f32(avg)));
            vabs_g1 = vaddq_f64(vabs_g1, vcvt_high_f64_f32(avg));
          }
          sag = vaddvq_f64(vaddq_f64(vabs_g0, vabs_g1));
        } else {
          float32x4_t vmax_g2 = vdupq_n_f32(0.0f);
          float64x2_t vsum_g2 = vdupq_n_f64(0.0);
          float64x2_t vsum_g3 = vdupq_n_f64(0.0);
          for (; i + 8 <= e; i += 8) {
            float32x4_t vg0 = vld1q_f32(gradients + i);
            float32x4_t vg1 = vld1q_f32(gradients + i + 4);
            vmax_g = vmaxq_f32(vmax_g, vabsq_f32(vg0));
            vmax_g2 = vmaxq_f32(vmax_g2, vabsq_f32(vg1));
            vsum_g0 = vaddq_f64(vsum_g0, vcvt_f64_f32(vget_low_f32(vg0)));
            vsum_g1 = vaddq_f64(vsum_g1, vcvt_high_f64_f32(vg0));
            vsum_g2 = vaddq_f64(vsum_g2, vcvt_f64_f32(vget_low_f32(vg1)));
            vsum_g3 = vaddq_f64(vsum_g3, vcvt_high_f64_f32(vg1));
          }
          vmax_g = vmaxq_f32(vmax_g, vmax_g2);
          vsum_g0 = vaddq_f64(vsum_g0, vsum_g2);
          vsum_g1 = vaddq_f64(vsum_g1, vsum_g3);
        }
        mg = static_cast<double>(vmaxvq_f32(vmax_g));
        sg = vaddvq_f64(vaddq_f64(vsum_g0, vsum_g1));
      } else {
        float32x4_t vmax_g = vdupq_n_f32(0.0f);
        float32x4_t vmax_h = vdupq_n_f32(0.0f);
        float64x2_t vsum_g0 = vdupq_n_f64(0.0);
        float64x2_t vsum_g1 = vdupq_n_f64(0.0);
        float64x2_t vsum_h0 = vdupq_n_f64(0.0);
        float64x2_t vsum_h1 = vdupq_n_f64(0.0);
        if (need_sum_abs) {
          float64x2_t vabs_g0 = vdupq_n_f64(0.0);
          float64x2_t vabs_g1 = vdupq_n_f64(0.0);
          float64x2_t vabs_h0 = vdupq_n_f64(0.0);
          float64x2_t vabs_h1 = vdupq_n_f64(0.0);
          for (; i + 4 <= e; i += 4) {
            float32x4_t vg = vld1q_f32(gradients + i);
            float32x4_t vh = vld1q_f32(hessians + i);
            float32x4_t avg = vabsq_f32(vg);
            float32x4_t avh = vabsq_f32(vh);
            vmax_g = vmaxq_f32(vmax_g, avg);
            vmax_h = vmaxq_f32(vmax_h, avh);
            vsum_g0 = vaddq_f64(vsum_g0, vcvt_f64_f32(vget_low_f32(vg)));
            vsum_g1 = vaddq_f64(vsum_g1, vcvt_high_f64_f32(vg));
            vsum_h0 = vaddq_f64(vsum_h0, vcvt_f64_f32(vget_low_f32(vh)));
            vsum_h1 = vaddq_f64(vsum_h1, vcvt_high_f64_f32(vh));
            vabs_g0 = vaddq_f64(vabs_g0, vcvt_f64_f32(vget_low_f32(avg)));
            vabs_g1 = vaddq_f64(vabs_g1, vcvt_high_f64_f32(avg));
            vabs_h0 = vaddq_f64(vabs_h0, vcvt_f64_f32(vget_low_f32(avh)));
            vabs_h1 = vaddq_f64(vabs_h1, vcvt_high_f64_f32(avh));
          }
          sag = vaddvq_f64(vaddq_f64(vabs_g0, vabs_g1));
          sah = vaddvq_f64(vaddq_f64(vabs_h0, vabs_h1));
        } else {
          for (; i + 4 <= e; i += 4) {
            float32x4_t vg = vld1q_f32(gradients + i);
            float32x4_t vh = vld1q_f32(hessians + i);
            vmax_g = vmaxq_f32(vmax_g, vabsq_f32(vg));
            vmax_h = vmaxq_f32(vmax_h, vabsq_f32(vh));
            vsum_g0 = vaddq_f64(vsum_g0, vcvt_f64_f32(vget_low_f32(vg)));
            vsum_g1 = vaddq_f64(vsum_g1, vcvt_high_f64_f32(vg));
            vsum_h0 = vaddq_f64(vsum_h0, vcvt_f64_f32(vget_low_f32(vh)));
            vsum_h1 = vaddq_f64(vsum_h1, vcvt_high_f64_f32(vh));
          }
        }
        mg = static_cast<double>(vmaxvq_f32(vmax_g));
        mh = static_cast<double>(vmaxvq_f32(vmax_h));
        sg = vaddvq_f64(vaddq_f64(vsum_g0, vsum_g1));
        sh = vaddvq_f64(vaddq_f64(vsum_h0, vsum_h1));
      }
#endif
      if (is_constant_hessian_) {
        for (; i < e; ++i) {
          double g = static_cast<double>(gradients[i]);
          sg += g;
          double ag = std::fabs(g);
          sag += ag;
          if (ag > mg) mg = ag;
        }
        sh = const_h0 * static_cast<double>(e - s);
        mh = std::fabs(const_h0);
        sah = mh * static_cast<double>(e - s);
      } else {
        for (; i < e; ++i) {
          double g = static_cast<double>(gradients[i]);
          double h = static_cast<double>(hessians[i]);
          sg += g;
          sh += h;
          double ag = std::fabs(g);
          double ah = std::fabs(h);
          sag += ag;
          sah += ah;
          if (ag > mg) mg = ag;
          if (ah > mh) mh = ah;
        }
      }
    } else {
      data_size_t prev_row = (s > 0 && s < e) ? used_data_indices_[s - 1] : -1;
      if (is_constant_hessian_) {
        for (data_size_t i = s; i < e; ++i) {
          data_size_t row = used_data_indices_[i];
          if (row <= prev_row) local_sorted = 0u;
          prev_row = row;
          double g = static_cast<double>(gradients[row]);
          sg += g;
          double ag = std::fabs(g);
          sag += ag;
          if (ag > mg) mg = ag;
        }
        sh = const_h0 * static_cast<double>(e - s);
        mh = std::fabs(const_h0);
        sah = mh * static_cast<double>(e - s);
      } else {
        for (data_size_t i = s; i < e; ++i) {
          data_size_t row = used_data_indices_[i];
          if (row <= prev_row) local_sorted = 0u;
          prev_row = row;
          double g = static_cast<double>(gradients[row]);
          double h = static_cast<double>(hessians[row]);
          sg += g;
          sh += h;
          double ag = std::fabs(g);
          double ah = std::fabs(h);
          sag += ag;
          sah += ah;
          if (ag > mg) mg = ag;
          if (ah > mh) mh = ah;
        }
      }
    }
    t_sg[tid] = sg;
    t_sh[tid] = sh;
    t_mg[tid] = mg;
    t_mh[tid] = mh;
    t_ag[tid] = sag;
    t_ah[tid] = sah;
    t_sorted[tid] = local_sorted;
  }

  double sum_g = 0.0, sum_h = 0.0, max_abs_g = 0.0, max_abs_h = 0.0;
  double sum_abs_g = 0.0, sum_abs_h = 0.0;
  bool all_sorted = true;
  for (int t = 0; t < actual_threads; ++t) {
    sum_g += t_sg[t];
    sum_h += t_sh[t];
    sum_abs_g += t_ag[t];
    sum_abs_h += t_ah[t];
    if (t_mg[t] > max_abs_g) max_abs_g = t_mg[t];
    if (t_mh[t] > max_abs_h) max_abs_h = t_mh[t];
    if (t_sorted[t] == 0u) all_sorted = false;
  }
  indices_sorted_per_leaf_ = all_sorted;
  leaf_states_[0].sum_grad = sum_g;
  leaf_states_[0].sum_hess = sum_h;

  qbins_ = std::max(2, config_->num_grad_quant_bins);

  // Dynamically determine whether int32 histograms are overflow-free and accurate enough
  // for this tree. Quantized modes guard against n_used * (qbins + 2) >= INT32_MAX;
  // quant_mode="none" uses the mathematically tight L1 sum bound (sum_i |q_i| <= budget + 0.5*n_used < INT32_MAX)
  // so moderate outliers do NOT trigger a 64-bit histogram cliff (#1216).
  constexpr uint64_t kMaxI32Sum = (1ULL << 31) - 16777216ULL;
  const double i32_budget = std::max(1.0, static_cast<double>(kMaxI32Sum) - static_cast<double>(n_used));
  bool want_i32 = (n_used <= kMaxI32HistRows);
  double i32_scale_g = 1.0;
  double i32_scale_h = 1.0;
  // Fewest levels that ordinary (non-outlier) rows keep; decides between rounding, dithering and int64.
  double i32_levels = std::numeric_limits<double>::infinity();
  bool dither_g = false, dither_h = false;  // as round_scale() decides on the GPU
  if (want_i32 && (is_stoch || is_fixed)) {
    const uint64_t worst_q = static_cast<uint64_t>(qbins_) + 2ULL;
    if (static_cast<uint64_t>(n_used) * worst_q >= kMaxI32Sum) {
      want_i32 = false;
    }
  } else if (want_i32) {
    if (!std::isfinite(sum_abs_g) || !std::isfinite(max_abs_g) ||
        (!is_constant_hessian_ && (!std::isfinite(sum_abs_h) || !std::isfinite(max_abs_h)))) {
      want_i32 = false;
    } else {
      const double mean_abs_g = sum_abs_g / std::max<double>(1.0, static_cast<double>(n_used));
      if (sum_abs_g > 0.0 && mean_abs_g > 0.0) {
        i32_scale_g = ShortScale(std::min(i32_budget / sum_abs_g, 65536.0 / mean_abs_g));
        i32_levels = std::min(i32_levels, i32_scale_g * mean_abs_g);
        dither_g = i32_scale_g * mean_abs_g < kMinUnditheredLevels || max_abs_g > 16.0 * mean_abs_g;
        if (n_used > 1 && max_abs_g > 16.0 * mean_abs_g) {
          // Guard against 1 or more outliers crushing resolution of ordinary rows.
          const double small_thresh = 0.01 * max_abs_g;
          double sum_small_g = 0.0;
          data_size_t cnt_small_g = 0;
          for (data_size_t i = 0; i < n_used; ++i) {
            const data_size_t row = (used_data_indices_ == nullptr) ? i : used_data_indices_[i];
            const double ag = std::fabs(static_cast<double>(gradients[row]));
            if (ag > 0.0 && ag < small_thresh) {
              sum_small_g += ag;
              ++cnt_small_g;
            }
          }
          if (cnt_small_g > 0 && static_cast<double>(cnt_small_g) >= 0.01 * static_cast<double>(n_used)) {
            const double mean_small_g = sum_small_g / static_cast<double>(cnt_small_g);
            i32_levels = std::min(i32_levels, i32_scale_g * mean_small_g);
          } else {
            const double mean_non_out_g = std::max(0.0, sum_abs_g - max_abs_g) / static_cast<double>(n_used - 1);
            if (mean_non_out_g > 0.0) {
              i32_levels = std::min(i32_levels, i32_scale_g * mean_non_out_g);
            }
          }
        }
      }
      if (want_i32 && !is_constant_hessian_) {
        const double mean_abs_h = sum_abs_h / std::max<double>(1.0, static_cast<double>(n_used));
        if (sum_abs_h > 0.0 && mean_abs_h > 0.0) {
          i32_scale_h = ShortScale(std::min(i32_budget / sum_abs_h, 65536.0 / mean_abs_h));
          i32_levels = std::min(i32_levels, i32_scale_h * mean_abs_h);
          dither_h = i32_scale_h * mean_abs_h < kMinUnditheredLevels || max_abs_h > 16.0 * mean_abs_h;
          if (n_used > 1 && max_abs_h > 16.0 * mean_abs_h) {
            const double small_thresh = 0.01 * max_abs_h;
            double sum_small_h = 0.0;
            data_size_t cnt_small_h = 0;
            for (data_size_t i = 0; i < n_used; ++i) {
              const data_size_t row = (used_data_indices_ == nullptr) ? i : used_data_indices_[i];
              const double ah = std::fabs(static_cast<double>(hessians[row]));
              if (ah > 0.0 && ah < small_thresh) {
                sum_small_h += ah;
                ++cnt_small_h;
              }
            }
            if (cnt_small_h > 0 && static_cast<double>(cnt_small_h) >= 0.01 * static_cast<double>(n_used)) {
              const double mean_small_h = sum_small_h / static_cast<double>(cnt_small_h);
              i32_levels = std::min(i32_levels, i32_scale_h * mean_small_h);
            } else {
              const double mean_non_out_h = std::max(0.0, sum_abs_h - max_abs_h) / static_cast<double>(n_used - 1);
              if (mean_non_out_h > 0.0) {
                i32_levels = std::min(i32_levels, i32_scale_h * mean_non_out_h);
              }
            }
          }
        }
      }
    }
  }
  if (i32_levels < kMinDitheredLevels) {
    want_i32 = false;
  }
  const bool dither = want_i32 && (dither_g || dither_h);
  if (want_i32 != use_i32_hist_) {
    use_i32_hist_ = want_i32;
    AllocateHistBuffers(config_->num_leaves);
  }
  const bool gh_by_pos = allow_device_tree && use_i32_hist_;
  if (out_use_device_tree != nullptr) {
    *out_use_device_tree = gh_by_pos;
  }

  use_packed16_ = ((is_stoch || is_fixed) && qbins_ <= 128 && use_i32_hist_ &&
                   !has_sparse_cols_ && !(has_subbyte_cols_ && num_dense_gpu_features_ > 0u));

  int32_t* dst_gh = metal_->gh_a_ptr;
  uint32_t* dst_pk = metal_->packed_a_ptr;

  if (is_stoch || is_fixed) {
    const double g_step = (max_abs_g > 0.0) ? (max_abs_g / (static_cast<double>(qbins_) * 0.5)) : 1.0;
    const double h_step = is_constant_hessian_
                              ? (max_abs_h > 0.0 ? max_abs_h : 1.0)
                              : ((max_abs_h > 0.0) ? (max_abs_h / static_cast<double>(qbins_)) : 1.0);
    scale_g_ = 1.0 / g_step;
    inv_scale_g_ = g_step;
    scale_h_ = 1.0 / h_step;
    inv_scale_h_ = h_step;

    if (is_stoch) {
      const uint64_t tree_seed = static_cast<uint64_t>(config_->seed) +
                                 tree_counter_ * 0x9E3779B97F4A7C15ULL;
      const bool pack16 = use_packed16_;
      #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
      for (data_size_t i = 0; i < n_used; ++i) {
        data_size_t row = has_bag ? used_data_indices_[i] : i;
        data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
        double g = static_cast<double>(gradients[row]);
        double u_g = SplitMixUnit(tree_seed ^ (static_cast<uint64_t>(row) * 0xD6E8FEB86659FD93ULL));
        int qg = (g >= 0.0) ? static_cast<int>(g * scale_g_ + u_g)
                            : -static_cast<int>((-g) * scale_g_ + u_g);
        int qh = 1;
        if (!is_constant_hessian_) {
          double h = static_cast<double>(hessians[row]);
          double u_h = SplitMixUnit((tree_seed + 1ULL) ^ (static_cast<uint64_t>(row) * 0xA5A3564E27F8862DULL));
          qh = std::max(0, static_cast<int>(h * scale_h_ + u_h));
        }
        if (pack16) {
          dst_pk[dst_i] = static_cast<uint32_t>(qg) + (static_cast<uint32_t>(qh) << 16);
        } else {
          dst_gh[2 * dst_i] = qg;
          dst_gh[2 * dst_i + 1] = qh;
        }
      }
    } else {
      // Fixed-point quantization with sigma-delta error feedback and precomputed per-row
      // subtractive dither (ARM NEON vectorized on Apple Silicon, matching CUDA fixedpoint).
      const int ef_slot_idx =
          (ef_class_override_ >= 0 && ef_class_override_ < ef_num_slots_)
              ? ef_class_override_
              : static_cast<int>((tree_counter_ > 0 ? tree_counter_ - 1 : 0) %
                                 static_cast<uint64_t>(std::max(1, ef_num_slots_)));
      const size_t slot_stride = static_cast<size_t>(num_data_) * 2ULL;
      int8_t* const ef_slot =
          (ef_residuals_ptr_ != nullptr &&
           static_cast<size_t>(ef_slot_idx + 1) * slot_stride <= ef_residuals_size_)
              ? (ef_residuals_ptr_ + static_cast<size_t>(ef_slot_idx) * slot_stride)
              : nullptr;
      const float* const gphase_arr = ef_gphase_ptr_;
      const float* const hphase_arr = ef_hphase_ptr_;
      const float sg_f = static_cast<float>(scale_g_);
      const bool pack16 = use_packed16_;
      if (is_constant_hessian_) {
        if (!has_bag && ef_slot != nullptr && gphase_arr != nullptr) {
          #pragma omp parallel for num_threads(nthreads) schedule(static) if (n_used >= 4096)
          for (data_size_t chunk = 0; chunk < n_used; chunk += 2048) {
            const data_size_t end = std::min(chunk + 2048, n_used);
            data_size_t i = chunk;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t vsg = vdupq_n_f32(sg_f);
            const float32x4_t vinv128 = vdupq_n_f32(0.0078125f);
            const float32x4_t v128 = vdupq_n_f32(128.0f);
            const int32x4_t vmin127 = vdupq_n_s32(-127);
            const int32x4_t vmax127 = vdupq_n_s32(127);
            const uint32x4_t vpack_h1 = vdupq_n_u32(1u << 16);
            const int32x4_t vone = vdupq_n_s32(1);
            for (; i + 4 <= end; i += 4) {
              const float32x4_t gv = vmulq_f32(vld1q_f32(gradients + i), vsg);
              const int8x8_t ef8 = vld1_s8(ef_slot + 2 * i);
              const int16x8_t ef16 = vmovl_s8(ef8);
              const int16x4x2_t ef_uzp = vuzp_s16(vget_low_s16(ef16), vget_high_s16(ef16));
              const float32x4_t ge = vmulq_f32(vcvtq_f32_s32(vmovl_s16(ef_uzp.val[1])), vinv128);
              const float32x4_t gve = vaddq_f32(gv, ge);
              const float32x4_t gx = vaddq_f32(gve, vld1q_f32(gphase_arr + i));
              const int32x4_t qg = vcvtaq_s32_f32(gx);
              const float32x4_t rem = vmulq_f32(vsubq_f32(gve, vcvtq_f32_s32(qg)), v128);
              const int32x4_t rg = vminq_s32(vmax127, vmaxq_s32(vmin127, vcvtnq_s32_f32(rem)));
              const int16x4x2_t r_zip = vzip_s16(ef_uzp.val[0], vmovn_s32(rg));
              vst1_s8(ef_slot + 2 * i, vmovn_s16(vcombine_s16(r_zip.val[0], r_zip.val[1])));
              if (pack16) {
                const uint32x4_t pk = vaddq_u32(vreinterpretq_u32_s32(qg), vpack_h1);
                vst1q_u32(dst_pk + i, pk);
              } else {
                int32x4x2_t vgh;
                vgh.val[0] = qg;
                vgh.val[1] = vone;
                vst2q_s32(dst_gh + 2 * i, vgh);
              }
            }
#endif
            for (; i < end; ++i) {
              const float gv = gradients[i] * sg_f;
              const float ge = static_cast<float>(ef_slot[2 * i + 1]) * 0.0078125f;
              const float gx = gv + ge + gphase_arr[i];
              const int qg = (gx > 0.0f) ? static_cast<int>(static_cast<double>(gx) + 0.5)
                                         : static_cast<int>(static_cast<double>(gx) - 0.5);
              int rg = static_cast<int>(std::llrint(static_cast<double>((gv + ge) - static_cast<float>(qg)) * 128.0));
              rg = (rg > 127) ? 127 : ((rg < -127) ? -127 : rg);
              ef_slot[2 * i + 1] = static_cast<int8_t>(rg);
              if (pack16) {
                dst_pk[i] = static_cast<uint32_t>(qg) + (1u << 16);
              } else {
                dst_gh[2 * i] = qg;
                dst_gh[2 * i + 1] = 1;
              }
            }
          }
        } else {
          #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
          for (data_size_t i = 0; i < n_used; ++i) {
            const data_size_t row = has_bag ? used_data_indices_[i] : i;
            const data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
            const float gv = gradients[row] * sg_f;
            float ge = 0.0f;
            float gphase = 0.0f;
            if (ef_slot != nullptr && gphase_arr != nullptr) {
              ge = static_cast<float>(ef_slot[2 * row + 1]) * 0.0078125f;
              gphase = gphase_arr[row];
            }
            const float gx = gv + ge + gphase;
            const int qg = (gx > 0.0f) ? static_cast<int>(static_cast<double>(gx) + 0.5)
                                       : static_cast<int>(static_cast<double>(gx) - 0.5);
            if (ef_slot != nullptr) {
              int rg = static_cast<int>(std::llrint(static_cast<double>((gv + ge) - static_cast<float>(qg)) * 128.0));
              rg = (rg > 127) ? 127 : ((rg < -127) ? -127 : rg);
              ef_slot[2 * row + 1] = static_cast<int8_t>(rg);
            }
            if (pack16) {
              dst_pk[dst_i] = static_cast<uint32_t>(qg) + (1u << 16);
            } else {
              dst_gh[2 * dst_i] = qg;
              dst_gh[2 * dst_i + 1] = 1;
            }
          }
        }
      } else {
        const float sh_f = static_cast<float>(scale_h_);
        if (!has_bag && ef_slot != nullptr && gphase_arr != nullptr && hphase_arr != nullptr) {
          #pragma omp parallel for num_threads(nthreads) schedule(static) if (n_used >= 4096)
          for (data_size_t chunk = 0; chunk < n_used; chunk += 2048) {
            const data_size_t end = std::min(chunk + 2048, n_used);
            data_size_t i = chunk;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t vsg = vdupq_n_f32(sg_f);
            const float32x4_t vsh = vdupq_n_f32(sh_f);
            const float32x4_t vinv128 = vdupq_n_f32(0.0078125f);
            const float32x4_t v128 = vdupq_n_f32(128.0f);
            const float32x4_t vzero_f = vdupq_n_f32(0.0f);
            const int32x4_t vmin127 = vdupq_n_s32(-127);
            const int32x4_t vmax127 = vdupq_n_s32(127);
            for (; i + 4 <= end; i += 4) {
              const float32x4_t gv = vmulq_f32(vld1q_f32(gradients + i), vsg);
              const float32x4_t hv = vmulq_f32(vld1q_f32(hessians + i), vsh);
              const int8x8_t ef8 = vld1_s8(ef_slot + 2 * i);
              const int16x8_t ef16 = vmovl_s8(ef8);
              const int16x4x2_t ef_uzp = vuzp_s16(vget_low_s16(ef16), vget_high_s16(ef16));
              const float32x4_t he = vmulq_f32(vcvtq_f32_s32(vmovl_s16(ef_uzp.val[0])), vinv128);
              const float32x4_t ge = vmulq_f32(vcvtq_f32_s32(vmovl_s16(ef_uzp.val[1])), vinv128);
              const float32x4_t gve = vaddq_f32(gv, ge);
              const float32x4_t h_ve = vaddq_f32(hv, he);
              const float32x4_t gx = vaddq_f32(gve, vld1q_f32(gphase_arr + i));
              const float32x4_t hx = vmaxq_f32(vzero_f, vaddq_f32(h_ve, vld1q_f32(hphase_arr + i)));
              const int32x4_t qg = vcvtaq_s32_f32(gx);
              const int32x4_t qh = vcvtaq_s32_f32(hx);
              const int32x4_t rg = vminq_s32(
                  vmax127, vmaxq_s32(vmin127, vcvtnq_s32_f32(vmulq_f32(vsubq_f32(gve, vcvtq_f32_s32(qg)), v128))));
              const int32x4_t rh = vminq_s32(
                  vmax127, vmaxq_s32(vmin127, vcvtnq_s32_f32(vmulq_f32(vsubq_f32(h_ve, vcvtq_f32_s32(qh)), v128))));
              const int16x4x2_t r_zip = vzip_s16(vmovn_s32(rh), vmovn_s32(rg));
              const int8x8_t r8 = vmovn_s16(vcombine_s16(r_zip.val[0], r_zip.val[1]));
              vst1_s8(ef_slot + 2 * i, r8);
              if (pack16) {
                const uint32x4_t pk = vaddq_u32(
                    vreinterpretq_u32_s32(qg), vshlq_n_u32(vreinterpretq_u32_s32(qh), 16));
                vst1q_u32(dst_pk + i, pk);
              } else {
                int32x4x2_t vgh;
                vgh.val[0] = qg;
                vgh.val[1] = qh;
                vst2q_s32(dst_gh + 2 * i, vgh);
              }
            }
#endif
            for (; i < end; ++i) {
              const float gv = gradients[i] * sg_f;
              const float hv = hessians[i] * sh_f;
              const float he = static_cast<float>(ef_slot[2 * i]) * 0.0078125f;
              const float ge = static_cast<float>(ef_slot[2 * i + 1]) * 0.0078125f;
              const float gx = gv + ge + gphase_arr[i];
              const int qg = (gx > 0.0f) ? static_cast<int>(static_cast<double>(gx) + 0.5)
                                         : static_cast<int>(static_cast<double>(gx) - 0.5);
              const float hx = hv + he + hphase_arr[i];
              const int qh = (hx > 0.0f) ? static_cast<int>(static_cast<double>(hx) + 0.5) : 0;
              int rg = static_cast<int>(std::llrint(static_cast<double>((gv + ge) - static_cast<float>(qg)) * 128.0));
              rg = (rg > 127) ? 127 : ((rg < -127) ? -127 : rg);
              int rh = static_cast<int>(std::llrint(static_cast<double>((hv + he) - static_cast<float>(qh)) * 128.0));
              rh = (rh > 127) ? 127 : ((rh < -127) ? -127 : rh);
              ef_slot[2 * i] = static_cast<int8_t>(rh);
              ef_slot[2 * i + 1] = static_cast<int8_t>(rg);
              if (pack16) {
                dst_pk[i] = static_cast<uint32_t>(qg) + (static_cast<uint32_t>(qh) << 16);
              } else {
                dst_gh[2 * i] = qg;
                dst_gh[2 * i + 1] = qh;
              }
            }
          }
        } else {
          #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
          for (data_size_t i = 0; i < n_used; ++i) {
            const data_size_t row = has_bag ? used_data_indices_[i] : i;
            const data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
            const float gv = gradients[row] * sg_f;
            const float hv = hessians[row] * sh_f;
            float ge = 0.0f;
            float he = 0.0f;
            float gphase = 0.0f;
            float hphase = 0.0f;
            if (ef_slot != nullptr && gphase_arr != nullptr && hphase_arr != nullptr) {
              he = static_cast<float>(ef_slot[2 * row]) * 0.0078125f;
              ge = static_cast<float>(ef_slot[2 * row + 1]) * 0.0078125f;
              gphase = gphase_arr[row];
              hphase = hphase_arr[row];
            }
            const float gx = gv + ge + gphase;
            const int qg = (gx > 0.0f) ? static_cast<int>(static_cast<double>(gx) + 0.5)
                                       : static_cast<int>(static_cast<double>(gx) - 0.5);
            const float hx = hv + he + hphase;
            const int qh = (hx > 0.0f) ? static_cast<int>(static_cast<double>(hx) + 0.5) : 0;
            if (ef_slot != nullptr) {
              int rg = static_cast<int>(std::llrint(static_cast<double>((gv + ge) - static_cast<float>(qg)) * 128.0));
              rg = (rg > 127) ? 127 : ((rg < -127) ? -127 : rg);
              int rh = static_cast<int>(std::llrint(static_cast<double>((hv + he) - static_cast<float>(qh)) * 128.0));
              rh = (rh > 127) ? 127 : ((rh < -127) ? -127 : rh);
              ef_slot[2 * row] = static_cast<int8_t>(rh);
              ef_slot[2 * row + 1] = static_cast<int8_t>(rg);
            }
            if (pack16) {
              dst_pk[dst_i] = static_cast<uint32_t>(qg) + (static_cast<uint32_t>(qh) << 16);
            } else {
              dst_gh[2 * dst_i] = qg;
              dst_gh[2 * dst_i + 1] = qh;
            }
          }
        }
      }
    }
  } else {
    if (use_i32_hist_) {
      // Adaptive L1-sum-bounded scale guaranteeing sum_i |q_i| < 2^31 - 15M -> ZERO int32 overflow!
      scale_g_ = i32_scale_g;
      inv_scale_g_ = 1.0 / scale_g_;

      if (dither) {
        const double h0 = static_cast<double>(hessians[has_bag ? used_data_indices_[0] : 0]);
        scale_h_ = is_constant_hessian_ ? 1.0 : i32_scale_h;
        inv_scale_h_ = is_constant_hessian_ ? h0 : 1.0 / scale_h_;
        const float sg_f = static_cast<float>(scale_g_);
        const float sh_f = static_cast<float>(scale_h_);
        const uint32_t seed = DitherTreeSeed(tree_counter_);
        #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
        for (data_size_t i = 0; i < n_used; ++i) {
          const data_size_t row = has_bag ? used_data_indices_[i] : i;
          const data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
          const uint32_t u = DitherHash(static_cast<uint32_t>(row) ^ seed);
          const float g = gradients[row] * sg_f;
          dst_gh[2 * dst_i] = static_cast<int32_t>(
              dither_g ? std::floor(g + static_cast<float>(u >> 16) * 0x1p-16f) : std::nearbyint(g));
          if (is_constant_hessian_) {
            dst_gh[2 * dst_i + 1] = 1;
          } else {
            const float h = hessians[row] * sh_f;
            dst_gh[2 * dst_i + 1] = static_cast<int32_t>(
                dither_h ? std::floor(h + static_cast<float>(u & 0xFFFFu) * 0x1p-16f) : std::nearbyint(h));
          }
        }
      } else if (is_constant_hessian_) {
        double h0 = static_cast<double>(hessians[has_bag ? used_data_indices_[0] : 0]);
        scale_h_ = 1.0;
        inv_scale_h_ = h0;
        const float sg_f = static_cast<float>(scale_g_);
        if (!has_bag) {
          #pragma omp parallel for num_threads(nthreads) schedule(static) if (n_used >= 4096)
          for (data_size_t chunk = 0; chunk < n_used; chunk += 2048) {
            data_size_t end = std::min(chunk + 2048, n_used);
            data_size_t i = chunk;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vsg = vdupq_n_f32(sg_f);
            int32x4_t vone = vdupq_n_s32(1);
            for (; i + 4 <= end; i += 4) {
              int32x4_t qg = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gradients + i), vsg));
              int32x4x2_t vgh;
              vgh.val[0] = qg;
              vgh.val[1] = vone;
              vst2q_s32(dst_gh + 2 * i, vgh);
            }
#endif
            for (; i < end; ++i) {
              dst_gh[2 * i] = static_cast<int32_t>(std::lrint(gradients[i] * sg_f));
              dst_gh[2 * i + 1] = 1;
            }
          }
        } else {
          #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
          for (data_size_t i = 0; i < n_used; ++i) {
            data_size_t row = used_data_indices_[i];
            data_size_t dst_i = gh_by_pos ? i : row;
            dst_gh[2 * dst_i] = static_cast<int32_t>(std::lrint(gradients[row] * sg_f));
            dst_gh[2 * dst_i + 1] = 1;
          }
        }
      } else {
        scale_h_ = i32_scale_h;
        inv_scale_h_ = 1.0 / scale_h_;
        const float sg_f = static_cast<float>(scale_g_);
        const float sh_f = static_cast<float>(scale_h_);
        if (!has_bag) {
          #pragma omp parallel for num_threads(nthreads) schedule(static) if (n_used >= 4096)
          for (data_size_t chunk = 0; chunk < n_used; chunk += 2048) {
            data_size_t end = std::min(chunk + 2048, n_used);
            data_size_t i = chunk;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vsg = vdupq_n_f32(sg_f);
            float32x4_t vsh = vdupq_n_f32(sh_f);
            for (; i + 4 <= end; i += 4) {
              int32x4_t qg = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gradients + i), vsg));
              int32x4_t qh = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hessians + i), vsh));
              int32x4x2_t vgh;
              vgh.val[0] = qg;
              vgh.val[1] = qh;
              vst2q_s32(dst_gh + 2 * i, vgh);
            }
#endif
            for (; i < end; ++i) {
              dst_gh[2 * i] = static_cast<int32_t>(std::lrint(gradients[i] * sg_f));
              dst_gh[2 * i + 1] = static_cast<int32_t>(std::lrint(hessians[i] * sh_f));
            }
          }
        } else {
          #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
          for (data_size_t i = 0; i < n_used; ++i) {
            data_size_t row = used_data_indices_[i];
            data_size_t dst_i = gh_by_pos ? i : row;
            dst_gh[2 * dst_i] = static_cast<int32_t>(std::lrint(gradients[row] * sg_f));
            dst_gh[2 * dst_i + 1] = static_cast<int32_t>(std::lrint(hessians[row] * sh_f));
          }
        }
      }
    } else {
      // High-precision int64 histograms (>2M rows or outlier-heavy gradients):
      // 30-bit per-row signed integers (~1.07e9 levels) accumulated via exact 64-bit TG atomics!
      scale_g_ = (max_abs_g > 0.0) ? (std::ldexp(1.0, 30) / max_abs_g) : 1.0;
      inv_scale_g_ = 1.0 / scale_g_;
      if (is_constant_hessian_) {
        double h0 = static_cast<double>(hessians[has_bag ? used_data_indices_[0] : 0]);
        scale_h_ = 1.0;
        inv_scale_h_ = h0;
        #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
        for (data_size_t i = 0; i < n_used; ++i) {
          data_size_t row = has_bag ? used_data_indices_[i] : i;
          data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
          dst_gh[2 * dst_i] = static_cast<int32_t>(std::llround(static_cast<double>(gradients[row]) * scale_g_));
          dst_gh[2 * dst_i + 1] = 1;
        }
      } else {
        scale_h_ = (max_abs_h > 0.0) ? (std::ldexp(1.0, 30) / max_abs_h) : 1.0;
        inv_scale_h_ = 1.0 / scale_h_;
        #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
        for (data_size_t i = 0; i < n_used; ++i) {
          data_size_t row = has_bag ? used_data_indices_[i] : i;
          data_size_t dst_i = (has_bag && gh_by_pos) ? i : row;
          dst_gh[2 * dst_i] = static_cast<int32_t>(std::llround(static_cast<double>(gradients[row]) * scale_g_));
          dst_gh[2 * dst_i + 1] = static_cast<int32_t>(std::llround(static_cast<double>(hessians[row]) * scale_h_));
        }
      }
    }
  }
  if (has_bag && gh_by_pos) {
    uint32_t bag_tail_end = std::min<uint32_t>(n_pad_, static_cast<uint32_t>(n_used) + 8u);
    for (uint32_t k = static_cast<uint32_t>(n_used); k < bag_tail_end; ++k) {
      dst_gh[2 * k] = 0;
      dst_gh[2 * k + 1] = 0;
      dst_pk[k] = 0u;
    }
  }
  for (uint32_t k = static_cast<uint32_t>(num_data_); k < n_pad_; ++k) {
    dst_gh[2 * k] = 0;
    dst_gh[2 * k + 1] = 0;
    dst_pk[k] = 0u;
  }
  if (has_sparse_cols_) {
    int64_t root_gq = 0;
    int64_t root_hq = 0;
    if (!has_bag) {
      for (data_size_t i = 0; i < n_used; ++i) {
        root_gq += static_cast<int64_t>(dst_gh[2 * i]);
        root_hq += static_cast<int64_t>(dst_gh[2 * i + 1]);
      }
    } else {
      for (data_size_t i = 0; i < n_used; ++i) {
        const data_size_t row = used_data_indices_[i];
        const data_size_t src_i = gh_by_pos ? i : row;
        root_gq += static_cast<int64_t>(dst_gh[2 * src_i]);
        root_hq += static_cast<int64_t>(dst_gh[2 * src_i + 1]);
      }
    }
    leaf_states_[0].sum_grad_q = root_gq;
    leaf_states_[0].sum_hess_q = root_hq;
  }
  if (prof_.enabled) {
    prof_.prep_grad_us += ElapsedUs(t0);
  }
}

void MetalTreeLearner::RunGpuHistAndSplit(
    const std::vector<int>& compute_leaves,
    const std::vector<std::pair<int, int>>& sub_pairs,
    const std::vector<int>& eval_leaves,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<uint32_t>& cat_act_indices,
    bool gather_compact_first,
    bool skip_gpu_split,
    bool use_gpu_argmax) {
  if (active_gpu_feats.empty()) return;
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  const uint32_t num_active_cat = static_cast<uint32_t>(cat_act_indices.size());
  const size_t elem_size = use_i32_hist_ ? sizeof(int32_t) : sizeof(int64_t);
  const uint32_t flush_iters = 0u;
  const uint32_t const_hess_u = is_constant_hessian_ ? 1u : 0u;
  const bool is_contig_active = compact_active_ || (num_active == gpu_num_features_);
  if (compact_active_) {
    EnsurePrivateBuffer(metal_->dev, metal_->compact_tiled_bins,
                        static_cast<size_t>(compact_fg_count_) * n_pad_ * 8ULL);
  }
  id<MTLBuffer> tiled_bins_use = compact_active_ ? metal_->compact_tiled_bins : metal_->tiled_bins;

  const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
  bool sparse_pre_dispatched = false;
  if (has_sparse_cols_ && !compute_leaves.empty()) {
    std::vector<uint32_t> sp_act;
    sp_act.reserve(num_sparse_gpu_features_);
    uint64_t total_sp_nnz = 0ULL;
    for (uint32_t g : active_gpu_feats) {
      if (g >= num_dense_gpu_features_ && g < sparse_end) {
        sp_act.push_back(g);
        total_sp_nnz += sparse_col_nnz_[g - num_dense_gpu_features_];
      }
    }
    const uint32_t K_sp = static_cast<uint32_t>(compute_leaves.size());
    constexpr uint64_t kMaxSparseVisitsPerCB = 16000000ULL;
    if (!sp_act.empty() && K_sp > 1u &&
        static_cast<uint64_t>(K_sp) * total_sp_nnz > kMaxSparseVisitsPerCB) {
      const uint32_t num_sp_act = static_cast<uint32_t>(sp_act.size());
      EnsureSharedBuffer(metal_->dev, metal_->sparse_active_feats,
                         static_cast<size_t>(num_sp_act) * sizeof(uint32_t));
      std::memcpy(metal_->sparse_active_feats.contents, sp_act.data(),
                  static_cast<size_t>(num_sp_act) * sizeof(uint32_t));
      const uint32_t leaf_batch = std::max<uint32_t>(
          1u, static_cast<uint32_t>(kMaxSparseVisitsPerCB / std::max<uint64_t>(1ULL, total_sp_nnz)));
      EnsureSharedBuffer(metal_->dev, metal_->sparse_hist_leaves,
                         static_cast<size_t>(leaf_batch) * sizeof(metal::MetalSparseHistLeafDesc));
      for (uint32_t k0 = 0; k0 < K_sp; k0 += leaf_batch) {
        const uint32_t kc = std::min(leaf_batch, K_sp - k0);
        auto* sld = reinterpret_cast<metal::MetalSparseHistLeafDesc*>(metal_->sparse_hist_leaves.contents);
        for (uint32_t k = 0; k < kc; ++k) {
          const int lid = compute_leaves[k0 + k];
          sld[k].leaf_id = static_cast<uint32_t>(lid);
          sld[k].hist_slot = static_cast<uint32_t>(leaf_states_[lid].hist_slot);
          sld[k].pad0 = 0u;
          sld[k].pad1 = 0u;
          sld[k].sum_g_q = leaf_states_[lid].sum_grad_q;
          sld[k].sum_h_q = leaf_states_[lid].sum_hess_q;
        }
        metal::MetalSparseHistParams sp_hp{
            num_sp_act, kc, num_dense_gpu_features_, hist_feat_stride_,
            const_hess_u, use_packed16_ ? 1u : 0u, 0u, 0u};
        @autoreleasepool {
          id<MTLCommandBuffer> sp_cb = [metal_->queue commandBuffer];
          id<MTLComputeCommandEncoder> sp_enc = [sp_cb computeCommandEncoder];
          ScopedComputeEncoder sp_guard(sp_enc);
          if (use_i32_hist_) {
            [sp_enc setComputePipelineState:metal_->pso_hist_sparse_i32];
            [sp_enc setBuffer:metal_->sparse_col_meta offset:0 atIndex:0];
            [sp_enc setBuffer:metal_->sparse_rows offset:0 atIndex:1];
            [sp_enc setBuffer:metal_->sparse_bins offset:0 atIndex:2];
            [sp_enc setBuffer:metal_->row_leaf_id offset:0 atIndex:3];
            [sp_enc setBuffer:metal_->gh_a offset:0 atIndex:4];
            [sp_enc setBuffer:metal_->packed_gh_a offset:0 atIndex:5];
            [sp_enc setBuffer:metal_->sparse_active_feats offset:0 atIndex:6];
            [sp_enc setBuffer:metal_->sparse_hist_leaves offset:0 atIndex:7];
            [sp_enc setBuffer:metal_->hist_g offset:0 atIndex:8];
            [sp_enc setBuffer:metal_->hist_h offset:0 atIndex:9];
            [sp_enc setBytes:&sp_hp length:sizeof(sp_hp) atIndex:10];
          } else {
            [sp_enc setComputePipelineState:metal_->pso_hist_sparse_long];
            [sp_enc setBuffer:metal_->sparse_col_meta offset:0 atIndex:0];
            [sp_enc setBuffer:metal_->sparse_rows offset:0 atIndex:1];
            [sp_enc setBuffer:metal_->sparse_bins offset:0 atIndex:2];
            [sp_enc setBuffer:metal_->row_leaf_id offset:0 atIndex:3];
            [sp_enc setBuffer:metal_->gh_a offset:0 atIndex:4];
            [sp_enc setBuffer:metal_->sparse_active_feats offset:0 atIndex:5];
            [sp_enc setBuffer:metal_->sparse_hist_leaves offset:0 atIndex:6];
            [sp_enc setBuffer:metal_->hist_g offset:0 atIndex:7];
            [sp_enc setBuffer:metal_->hist_h offset:0 atIndex:8];
            [sp_enc setBytes:&sp_hp length:sizeof(sp_hp) atIndex:9];
          }
          [sp_enc dispatchThreadgroups:MTLSizeMake(num_sp_act, kc, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          sp_guard.end();
          [sp_cb commit];
          [sp_cb waitUntilCompleted];
          if ([sp_cb status] != MTLCommandBufferStatusCompleted) {
            Log::Fatal("Metal sparse histogram command buffer failed (status=%ld)",
                       static_cast<long>([sp_cb status]));
          }
        }
      }
      sparse_pre_dispatched = true;
    }
  }

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [metal_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = metal::NewComputeEncoder(cb, MTLDispatchTypeSerial);
    ScopedComputeEncoder enc_guard(enc);

    // 0. Optional per-tree compact striped-tile gather (reads ONLY active col_bins!)
    if (gather_compact_first && compact_active_) {
      uint32_t n_u = static_cast<uint32_t>(num_data_);
      uint32_t np_u = n_pad_;
      uint32_t na_u = num_active;
      if (has_col_bins_) {
        uint32_t n4 = (n_u + 3u) >> 2;
        uint32_t ntg_per_fg = (n4 + 255u) / 256u;
        [enc setComputePipelineState:metal_->pso_gather_compact_col];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
        [enc setBuffer:metal_->compact_tiled_bins offset:0 atIndex:2];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
        [enc setBytes:&np_u length:sizeof(np_u) atIndex:4];
        [enc setBytes:&na_u length:sizeof(na_u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(compact_fg_count_ * ntg_per_fg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        uint32_t ntg_per_fg = (n_u + 255u) / 256u;
        [enc setComputePipelineState:metal_->pso_gather_compact_tiled];
        [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
        [enc setBuffer:metal_->compact_tiled_bins offset:0 atIndex:2];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
        [enc setBytes:&np_u length:sizeof(np_u) atIndex:4];
        [enc setBytes:&na_u length:sizeof(na_u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(compact_fg_count_ * ntg_per_fg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }

    // 1. Histogram Construction for smaller children
    if (!compute_leaves.empty()) {
      const uint32_t K = static_cast<uint32_t>(compute_leaves.size());
      auto* hdesc = reinterpret_cast<metal::MetalHistLeafDesc*>(metal_->hist_leaves.contents);
      uint64_t total_rows = 0;
      for (uint32_t k = 0; k < K; ++k) {
        int lid = compute_leaves[k];
        hdesc[k].begin = static_cast<uint32_t>(leaf_begin_[lid]);
        hdesc[k].count = static_cast<uint32_t>(leaf_count_[lid]);
        hdesc[k].hist_slot = static_cast<uint32_t>(leaf_states_[lid].hist_slot);
        hdesc[k].buf_parity = 0u;
        total_rows += leaf_count_[lid];
      }

      uint32_t dense_num_active = num_active;
      id<MTLBuffer> dense_act_buf = metal_->active_feats;
      bool dense_is_contig = is_contig_active;
      std::vector<uint32_t> dense_act_vec;
      std::vector<uint32_t> sparse_act_vec;
      std::vector<uint32_t> subbyte_act_vec;
      if (has_sparse_cols_ || has_subbyte_cols_) {
        dense_act_vec.reserve(num_dense_gpu_features_);
        sparse_act_vec.reserve(num_sparse_gpu_features_);
        subbyte_act_vec.reserve(num_subbyte_gpu_features_);
        for (uint32_t g : active_gpu_feats) {
          if (g < num_dense_gpu_features_) {
            dense_act_vec.push_back(g);
          } else if (g < sparse_end) {
            sparse_act_vec.push_back(g);
          } else {
            subbyte_act_vec.push_back(g);
          }
        }
        dense_num_active = static_cast<uint32_t>(dense_act_vec.size());
        dense_is_contig = false;
        if (dense_num_active > 0u) {
          EnsureSharedBuffer(metal_->dev, metal_->dense_active_feats,
                             static_cast<size_t>(dense_num_active) * sizeof(uint32_t));
          std::memcpy(metal_->dense_active_feats.contents, dense_act_vec.data(),
                      static_cast<size_t>(dense_num_active) * sizeof(uint32_t));
          dense_act_buf = metal_->dense_active_feats;
        }
      }

      const bool is_contiguous_root =
          (K == 1u && compute_leaves[0] == 0 && used_data_indices_ == nullptr &&
           leaf_count_[0] == num_data_ && has_col_bins_);

      if (dense_num_active > 0u) {
      if (is_contiguous_root) {
        uint32_t B = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 200u / std::max(1u, dense_num_active)));
        if (num_data_ < 32768) B = 1u;
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
            dense_num_active, 1u, B, 1u, flush_iters, const_hess_u, 0u, 0u, 0u};
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(dense_num_active) * B * 256ULL * elem_size;
          EnsurePrivateBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsurePrivateBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
        id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;

        if (use_i32_hist_ && use_packed16_) {
          [enc setComputePipelineState:metal_->pso_hist_col_packed16_i32];
          [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:1];
          [enc setBuffer:dense_act_buf offset:0 atIndex:2];
          [enc setBuffer:dst_g offset:0 atIndex:3];
          [enc setBuffer:dst_h offset:0 atIndex:4];
          [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        } else {
          [enc setComputePipelineState:(use_i32_hist_ ? metal_->pso_hist_col_vec4_i32
                                                      : metal_->pso_hist_col_vec4_long)];
          [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
          [enc setBuffer:dense_act_buf offset:0 atIndex:2];
          [enc setBuffer:dst_g offset:0 atIndex:3];
          [enc setBuffer:dst_h offset:0 atIndex:4];
          [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(dense_num_active * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (B > 1u) {
          [enc setComputePipelineState:(use_i32_hist_ ? metal_->pso_reduce_partials_i32
                                                      : metal_->pso_reduce_partials_long)];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:dense_act_buf offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          if (use_i32_hist_) {
            [enc setBuffer:metal_->dev_level_state offset:0 atIndex:6];
            [enc setBytes:&hp length:sizeof(hp) atIndex:7];
          } else {
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
          }
          [enc dispatchThreadgroups:MTLSizeMake(dense_num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else if (use_i32_hist_ && !use_packed16_ && K == 1u && has_col_bins_ && total_rows >= 32768ULL && !root_implicit_iota_) {
        uint32_t B = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 160u / std::max(1u, dense_num_active)));
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
            dense_num_active, 1u, B, 0u, flush_iters, const_hess_u, 0u, 0u, 0u};
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(dense_num_active) * B * 256ULL * elem_size;
          EnsurePrivateBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsurePrivateBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
        id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;
        [enc setComputePipelineState:metal_->pso_hist_col_idx_i32];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
        [enc setBuffer:dense_act_buf offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
        [enc setBuffer:dst_g offset:0 atIndex:5];
        [enc setBuffer:dst_h offset:0 atIndex:6];
        [enc setBytes:&hp length:sizeof(hp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(dense_num_active * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (B > 1u) {
          [enc setComputePipelineState:metal_->pso_reduce_partials_i32];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:dense_act_buf offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBuffer:metal_->dev_level_state offset:0 atIndex:6];
          [enc setBytes:&hp length:sizeof(hp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(dense_num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else {
        // Level-batched 8-features-per-TG (striped-tile layout, fg outer / leaf inner for SLC!)
        const uint32_t fgroups = (dense_num_active + 7u) / 8u;
        const uint32_t tasks = K * fgroups;
        uint32_t B = 1u;
        if (tasks < 64u && total_rows >= 32768ULL) {
          B = std::min<uint32_t>(16u, std::max<uint32_t>(1u, 160u / std::max(1u, tasks)));
        }
        const uint32_t impl_iota = (root_implicit_iota_ && K == 1u && compute_leaves[0] == 0) ? 1u : 0u;
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
            dense_num_active, K, B, impl_iota, flush_iters, const_hess_u, 0u, 0u, 0u};
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(K) * dense_num_active * B * 256ULL * elem_size;
          EnsurePrivateBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsurePrivateBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        if (metal_->partial_g == nil) {
          EnsurePrivateBuffer(metal_->dev, metal_->partial_g, 256ULL * elem_size);
          EnsurePrivateBuffer(metal_->dev, metal_->partial_h, 256ULL * elem_size);
        }

        if (use_i32_hist_ && dense_is_contig && use_packed16_) {
          [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_p16_i32];
          [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
          [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
          [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
          [enc setBytes:&hp length:sizeof(hp) atIndex:9];
        } else if (use_i32_hist_ && dense_is_contig) {
          [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_i32];
          [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
          [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
          [enc setBytes:&hp length:sizeof(hp) atIndex:9];
          [enc setBuffer:metal_->common_bins offset:0 atIndex:10];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:11];
        } else if (use_i32_hist_) {
          [enc setComputePipelineState:metal_->pso_hist_tiled_gather_i32];
          [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:dense_act_buf offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:5];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:6];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:7];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:8];
          [enc setBuffer:metal_->dev_level_state offset:0 atIndex:9];
          [enc setBytes:&hp length:sizeof(hp) atIndex:10];
        } else {
          id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
          id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;
          [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_long];
          [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:dense_act_buf offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
          [enc setBuffer:dst_g offset:0 atIndex:5];
          [enc setBuffer:dst_h offset:0 atIndex:6];
          [enc setBytes:&hp length:sizeof(hp) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(tasks * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (B > 1u) {
          [enc setComputePipelineState:(use_i32_hist_ ? metal_->pso_reduce_partials_i32
                                                      : metal_->pso_reduce_partials_long)];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:dense_act_buf offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          if (use_i32_hist_) {
            [enc setBuffer:metal_->dev_level_state offset:0 atIndex:6];
            [enc setBytes:&hp length:sizeof(hp) atIndex:7];
          } else {
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
          }
          [enc dispatchThreadgroups:MTLSizeMake(K * dense_num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      }

      if (has_sparse_cols_ && !sparse_pre_dispatched && !sparse_act_vec.empty()) {
        const uint32_t num_sp_act = static_cast<uint32_t>(sparse_act_vec.size());
        EnsureSharedBuffer(metal_->dev, metal_->sparse_active_feats,
                           static_cast<size_t>(num_sp_act) * sizeof(uint32_t));
        std::memcpy(metal_->sparse_active_feats.contents, sparse_act_vec.data(),
                    static_cast<size_t>(num_sp_act) * sizeof(uint32_t));
        EnsureSharedBuffer(metal_->dev, metal_->sparse_hist_leaves,
                           static_cast<size_t>(K) * sizeof(metal::MetalSparseHistLeafDesc));
        auto* sld = reinterpret_cast<metal::MetalSparseHistLeafDesc*>(metal_->sparse_hist_leaves.contents);
        for (uint32_t k = 0; k < K; ++k) {
          const int lid = compute_leaves[k];
          sld[k].leaf_id = static_cast<uint32_t>(lid);
          sld[k].hist_slot = static_cast<uint32_t>(leaf_states_[lid].hist_slot);
          sld[k].pad0 = 0u;
          sld[k].pad1 = 0u;
          sld[k].sum_g_q = leaf_states_[lid].sum_grad_q;
          sld[k].sum_h_q = leaf_states_[lid].sum_hess_q;
        }
        const uint32_t is_unbagged_root_u =
            (K == 1u && compute_leaves[0] == 0 && used_data_indices_ == nullptr &&
             leaf_count_[0] == num_data_) ? 1u : 0u;
        metal::MetalSparseHistParams sp_hp{
            num_sp_act, K, num_dense_gpu_features_, hist_feat_stride_,
            const_hess_u, use_packed16_ ? 1u : 0u, is_unbagged_root_u, 0u};
        if (use_i32_hist_) {
          [enc setComputePipelineState:metal_->pso_hist_sparse_i32];
          [enc setBuffer:metal_->sparse_col_meta offset:0 atIndex:0];
          [enc setBuffer:metal_->sparse_rows offset:0 atIndex:1];
          [enc setBuffer:metal_->sparse_bins offset:0 atIndex:2];
          [enc setBuffer:metal_->row_leaf_id offset:0 atIndex:3];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:4];
          [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:5];
          [enc setBuffer:metal_->sparse_active_feats offset:0 atIndex:6];
          [enc setBuffer:metal_->sparse_hist_leaves offset:0 atIndex:7];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:8];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:9];
          [enc setBytes:&sp_hp length:sizeof(sp_hp) atIndex:10];
        } else {
          [enc setComputePipelineState:metal_->pso_hist_sparse_long];
          [enc setBuffer:metal_->sparse_col_meta offset:0 atIndex:0];
          [enc setBuffer:metal_->sparse_rows offset:0 atIndex:1];
          [enc setBuffer:metal_->sparse_bins offset:0 atIndex:2];
          [enc setBuffer:metal_->row_leaf_id offset:0 atIndex:3];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:4];
          [enc setBuffer:metal_->sparse_active_feats offset:0 atIndex:5];
          [enc setBuffer:metal_->sparse_hist_leaves offset:0 atIndex:6];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:7];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:8];
          [enc setBytes:&sp_hp length:sizeof(sp_hp) atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_sp_act, K, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      if (has_subbyte_cols_ && !subbyte_act_vec.empty()) {
        const uint32_t num_sb_act = static_cast<uint32_t>(subbyte_act_vec.size());
        EnsureSharedBuffer(metal_->dev, metal_->subbyte_active_feats,
                           static_cast<size_t>(num_sb_act) * sizeof(uint32_t));
        std::memcpy(metal_->subbyte_active_feats.contents, subbyte_act_vec.data(),
                    static_cast<size_t>(num_sb_act) * sizeof(uint32_t));
        const uint32_t sb_impl_iota =
            (root_implicit_iota_ && K == 1u && compute_leaves[0] == 0) ? 1u : 0u;
        uint32_t sb_B = 1u;
        if (use_i32_hist_ && total_rows >= 16384ULL && num_sb_act * K < 256u) {
          sb_B = std::min<uint32_t>(
              16u, std::max<uint32_t>(1u, 320u / std::max<uint32_t>(1u, num_sb_act * K)));
          const uint32_t max_b_by_rows =
              static_cast<uint32_t>(std::max<uint64_t>(1ULL, total_rows / 4096ULL));
          sb_B = std::min(sb_B, max_b_by_rows);
        }
        metal::MetalSubByteHistParams sb_hp{
            num_sb_act, K, sparse_end, hist_feat_stride_,
            const_hess_u, use_packed16_ ? 1u : 0u, sb_impl_iota, sb_B};
        if (use_i32_hist_) {
          if (sb_B > 1u) {
            const size_t pbytes =
                static_cast<size_t>(K) * num_sb_act * sb_B * 4ULL * sizeof(int32_t);
            EnsurePrivateBuffer(metal_->dev, metal_->partial_g, pbytes);
            EnsurePrivateBuffer(metal_->dev, metal_->partial_h, pbytes);
          }
          id<MTLBuffer> dst_g = (sb_B > 1u) ? metal_->partial_g : metal_->hist_g;
          id<MTLBuffer> dst_h = (sb_B > 1u) ? metal_->partial_h : metal_->hist_h;
          [enc setComputePipelineState:metal_->pso_hist_subbyte_i32];
          [enc setBuffer:metal_->subbyte_col_meta offset:0 atIndex:0];
          [enc setBuffer:metal_->subbyte_data offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:3];
          [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:4];
          [enc setBuffer:metal_->subbyte_active_feats offset:0 atIndex:5];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:6];
          [enc setBuffer:dst_g offset:0 atIndex:7];
          [enc setBuffer:dst_h offset:0 atIndex:8];
          [enc setBytes:&sb_hp length:sizeof(sb_hp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(num_sb_act * sb_B, K, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (sb_B > 1u) {
            [enc setComputePipelineState:metal_->pso_reduce_subbyte_i32];
            [enc setBuffer:metal_->subbyte_col_meta offset:0 atIndex:0];
            [enc setBuffer:metal_->partial_g offset:0 atIndex:1];
            [enc setBuffer:metal_->partial_h offset:0 atIndex:2];
            [enc setBuffer:metal_->subbyte_active_feats offset:0 atIndex:3];
            [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
            [enc setBuffer:metal_->hist_g offset:0 atIndex:5];
            [enc setBuffer:metal_->hist_h offset:0 atIndex:6];
            [enc setBytes:&sb_hp length:sizeof(sb_hp) atIndex:7];
            const NSUInteger tg_x = (num_sb_act + 63u) / 64u;
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, K, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          }
        } else {
          [enc setComputePipelineState:metal_->pso_hist_subbyte_long];
          [enc setBuffer:metal_->subbyte_col_meta offset:0 atIndex:0];
          [enc setBuffer:metal_->subbyte_data offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:3];
          [enc setBuffer:metal_->subbyte_active_feats offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:5];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:6];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:7];
          [enc setBytes:&sb_hp length:sizeof(sb_hp) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(num_sb_act, K, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
    }

    // 2. Sibling Histogram Subtraction (in-place parent_slot -= smaller_slot)
    if (!sub_pairs.empty()) {
      const uint32_t np = static_cast<uint32_t>(sub_pairs.size());
      auto* sp = reinterpret_cast<metal::MetalSubPair*>(metal_->sub_pairs.contents);
      for (uint32_t i = 0; i < np; ++i) {
        sp[i].parent_slot = static_cast<uint32_t>(sub_pairs[i].first);
        sp[i].smaller_slot = static_cast<uint32_t>(sub_pairs[i].second);
        sp[i].eval_idx_small = 0u;
        sp[i].eval_idx_large = 0u;
        sp[i].eval_mask = 0u;
        sp[i].pad[0] = sp[i].pad[1] = sp[i].pad[2] = 0u;
      }
      uint32_t n_act_u = num_active;
      uint32_t hs_u = hist_feat_stride_;
      [enc setComputePipelineState:(use_i32_hist_ ? metal_->pso_hist_sub_i32
                                                  : metal_->pso_hist_sub_long)];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
      [enc setBuffer:metal_->sub_pairs offset:0 atIndex:3];
      [enc setBytes:&n_act_u length:sizeof(n_act_u) atIndex:4];
      [enc setBytes:&hs_u length:sizeof(hs_u) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(np * num_active, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(use_i32_hist_ ? 64u : 256u, 1, 1)];
    }

    // 3. Numerical Best Split Finder + Optional GPU Argmax Reduction
    if (!skip_gpu_split && !eval_leaves.empty()) {
      const uint32_t Ke = static_cast<uint32_t>(eval_leaves.size());
      const bool use_mc_gpu = !config_->monotone_constraints.empty() &&
                              (config_->monotone_constraints_method != std::string("advanced"));
      auto calc_mono_pen = [&](int depth) -> float {
        if (!use_mc_gpu || config_->monotone_penalty <= 0.0) return 1.0f;
        const double pen = config_->monotone_penalty;
        if (pen >= depth + 1.0) return static_cast<float>(kEpsilon);
        if (pen <= 1.0) return static_cast<float>(1.0 - pen / std::pow(2.0, depth) + kEpsilon);
        return static_cast<float>(1.0 - std::pow(2.0, pen - 1.0 - depth) + kEpsilon);
      };
      auto* sld = reinterpret_cast<metal::MetalSplitLeafDesc*>(metal_->split_leaves.contents);
      for (uint32_t k = 0; k < Ke; ++k) {
        int lid = eval_leaves[k];
        const auto& st = leaf_states_[lid];
        sld[k].hist_slot = static_cast<uint32_t>(st.hist_slot);
        sld[k].num_data = static_cast<uint32_t>(leaf_count_[lid]);
        DoubleToDD(st.sum_grad, &sld[k].tot_g_hi, &sld[k].tot_g_lo);
        DoubleToDD(st.sum_hess, &sld[k].tot_h_hi, &sld[k].tot_h_lo);
        DoubleToDD(st.parent_output, &sld[k].parent_out_hi, &sld[k].parent_out_lo);
        if (use_mc_gpu && constraints_ != nullptr) {
          const auto* bce = dynamic_cast<const BasicConstraintEntry*>(constraints_->Get(lid));
          if (bce != nullptr && bce->min > -1e300) {
            DoubleToDD(bce->min, &sld[k].min_out_hi, &sld[k].min_out_lo);
          } else {
            sld[k].min_out_hi = -std::numeric_limits<float>::infinity();
            sld[k].min_out_lo = 0.0f;
          }
          if (bce != nullptr && bce->max < 1e300) {
            DoubleToDD(bce->max, &sld[k].max_out_hi, &sld[k].max_out_lo);
          } else {
            sld[k].max_out_hi = std::numeric_limits<float>::infinity();
            sld[k].max_out_lo = 0.0f;
          }
        } else {
          sld[k].min_out_hi = -std::numeric_limits<float>::infinity();
          sld[k].min_out_lo = 0.0f;
          sld[k].max_out_hi = std::numeric_limits<float>::infinity();
          sld[k].max_out_lo = 0.0f;
        }
        sld[k].mono_penalty = calc_mono_pen(st.depth);
        sld[k].leaf_id = static_cast<uint32_t>(lid);
        sld[k].pad0 = 0u;
        sld[k].pad1 = 0u;
      }
      metal::MetalSplitDispatchParams sp{};
      sp.num_leaves = Ke;
      sp.num_active = num_active;
      sp.hist_stride = hist_feat_stride_;
      sp.compact_active = (hist_feat_stride_ == num_active) ? 1u : 0u;
      sp.min_data_in_leaf = static_cast<uint32_t>(std::max(1, config_->min_data_in_leaf));
      sp.max_cat_to_onehot = static_cast<uint32_t>(std::max(0, config_->max_cat_to_onehot));
      sp.max_cat_threshold = static_cast<uint32_t>(std::max(1, config_->max_cat_threshold));
      sp.min_data_per_group = static_cast<uint32_t>(std::max(1, config_->min_data_per_group));
      DoubleToDD(inv_scale_g_, &sp.inv_scale_g_hi, &sp.inv_scale_g_lo);
      DoubleToDD(inv_scale_h_, &sp.inv_scale_h_hi, &sp.inv_scale_h_lo);
      sp.lambda_l1 = static_cast<float>(config_->lambda_l1);
      sp.lambda_l2 = static_cast<float>(config_->lambda_l2);
      sp.max_delta_step = static_cast<float>(config_->max_delta_step);
      sp.path_smooth = static_cast<float>(config_->path_smooth);
      sp.min_sum_hessian = static_cast<float>(config_->min_sum_hessian_in_leaf);
      sp.min_gain_to_split = static_cast<float>(config_->min_gain_to_split);
      sp.cat_smooth = static_cast<float>(config_->cat_smooth);
      sp.cat_l2 = static_cast<float>(config_->cat_l2);
      sp.use_monotone = use_mc_gpu ? 1u : 0u;
      sp.use_extra_trees = config_->extra_trees ? 1u : 0u;
      sp.extra_seed = static_cast<uint32_t>(config_->extra_seed);
      sp.tree_ctr_lo = static_cast<uint32_t>(tree_counter_ & 0xFFFFFFFFULL);
      sp.tree_ctr_hi = static_cast<uint32_t>((tree_counter_ >> 32) & 0xFFFFFFFFULL);
      sp.cat_random_search = static_cast<uint32_t>(std::max(0, config_->cat_random_search));
      sp.defer_gain = sp.sample_features = 0u;

      const bool use_local_imp = (config_->missing_value_policy != std::string("default_direction"));
      if (use_local_imp && adv_ != nullptr) {
        metal::MetalLocalImpParams lp{};
        lp.num_leaves = Ke;
        lp.num_active = num_active;
        lp.hist_stride = hist_feat_stride_;
        lp.compact_active = (hist_feat_stride_ == num_active) ? 1u : 0u;
        lp.min_data_in_leaf = static_cast<uint32_t>(std::max(1, config_->min_data_in_leaf));
        lp.is_random = (config_->missing_value_policy == std::string("random_local_imputation")) ? 1u : 0u;
        lp.missing_imputation_seed = static_cast<uint32_t>(config_->missing_imputation_seed);
        lp.use_monotone = use_mc_gpu ? 1u : 0u;
        lp.use_extra_trees = config_->extra_trees ? 1u : 0u;
        lp.extra_seed = static_cast<uint32_t>(config_->extra_seed);
        const uint64_t imp_tid = (missing_policy_tree_counter_ > 0) ? (missing_policy_tree_counter_ - 1) : 0ULL;
        lp.imp_tree_id_lo = static_cast<uint32_t>(imp_tid & 0xFFFFFFFFULL);
        lp.imp_tree_id_hi = static_cast<uint32_t>((imp_tid >> 32) & 0xFFFFFFFFULL);
        lp.tree_ctr_lo = static_cast<uint32_t>(tree_counter_ & 0xFFFFFFFFULL);
        lp.tree_ctr_hi = static_cast<uint32_t>((tree_counter_ >> 32) & 0xFFFFFFFFULL);
        DoubleToDD(inv_scale_g_, &lp.inv_scale_g_hi, &lp.inv_scale_g_lo);
        DoubleToDD(inv_scale_h_, &lp.inv_scale_h_hi, &lp.inv_scale_h_lo);
        lp.lambda_l1 = static_cast<float>(config_->lambda_l1);
        lp.lambda_l2 = static_cast<float>(config_->lambda_l2);
        lp.max_delta_step = static_cast<float>(config_->max_delta_step);
        lp.path_smooth = static_cast<float>(config_->path_smooth);
        lp.min_sum_hessian = static_cast<float>(config_->min_sum_hessian_in_leaf);
        lp.min_gain_to_split = static_cast<float>(config_->min_gain_to_split);
        adv_->EncodeLocalImputationSplit(
            (__bridge void*)enc,
            (__bridge void*)metal_->hist_g,
            (__bridge void*)metal_->hist_h,
            (__bridge void*)metal_->active_feats,
            (__bridge void*)metal_->feat_meta,
            (__bridge void*)metal_->split_leaves,
            (__bridge void*)metal_->split_out,
            lp,
            use_i32_hist_);
      } else {
        const uint32_t total_tasks = Ke * num_active;
        const uint32_t sg_per_tg = 4u;
        const uint32_t num_tgs = (total_tasks + sg_per_tg - 1u) / sg_per_tg;
        [enc setComputePipelineState:(use_i32_hist_ ? metal_->pso_split_sg_i32
                                                    : metal_->pso_split_sg_long)];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
        [enc setBuffer:metal_->split_leaves offset:0 atIndex:4];
        [enc setBuffer:metal_->split_out offset:0 atIndex:5];
        if (use_i32_hist_) {
          [enc setBuffer:metal_->dev_level_state offset:0 atIndex:6];
          [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        } else {
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sg_per_tg * 32u, 1, 1)];
      }

      if (use_i32_hist_ && num_active_cat > 0u) {
        uint32_t nac_u = num_active_cat;
        [enc setComputePipelineState:metal_->pso_split_cat_i32];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:metal_->cat_act_indices offset:0 atIndex:3];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:4];
        [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
        [enc setBuffer:metal_->split_out offset:0 atIndex:6];
        [enc setBuffer:metal_->split_cat_bitsets offset:0 atIndex:7];
        [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
        [enc setBytes:&nac_u length:sizeof(nac_u) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(Ke * num_active_cat, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      if (use_gpu_argmax) {
        uint32_t na_u = num_active;
        [enc setComputePipelineState:metal_->pso_reduce_best_leaf];
        [enc setBuffer:metal_->split_out offset:0 atIndex:0];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:2];
        [enc setBuffer:metal_->best_leaf_out offset:0 atIndex:3];
        [enc setBytes:&na_u length:sizeof(na_u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Ke, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    enc_guard.end();
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
      Log::Fatal("Metal hybrid command buffer failed: %s",
                 cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
    }
    if (prof_.enabled) {
      prof_.cb_count++;
    }
  }
  if (prof_.enabled) {
    prof_.gpu_cb_us += ElapsedUs(t0);
  }
}

/*! \brief What the encoders of one device tree need, fixed before the first dispatch. */
struct MetalTreeLearner::DeviceTreeLane {
  MetalTreeLearner* learner = nullptr;
  uint32_t num_active = 0u;
  uint32_t num_active_cat = 0u;
  uint32_t root_blocks = 1u;
  uint32_t n_used = 0u;
  uint32_t first_level = 0u;
  uint32_t num_levels = 0u;  // end of the levels to encode, for trees that grow by levels
  metal::MetalDevTreeConfig dev_cfg{};
  metal::MetalSplitDispatchParams sp_dev{};
  metal::MetalHistDispatchParams hp_dev{};
  /*! \brief GPU rounds: dev_cfg and sp_dev as a buffer, whose scales a kernel fills in. nil: bytes. */
  id<MTLBuffer> params = nil;

  void BindConfig(id<MTLComputeCommandEncoder> enc, NSUInteger index) const {
    if (params != nil) {
      [enc setBuffer:params offset:offsetof(metal::MetalRoundTreeParams, cfg) atIndex:index];
    } else {
      [enc setBytes:&dev_cfg length:sizeof(dev_cfg) atIndex:index];
    }
  }
  void BindSplit(id<MTLComputeCommandEncoder> enc, NSUInteger index) const {
    if (params != nil) {
      [enc setBuffer:params offset:offsetof(metal::MetalRoundTreeParams, sp) atIndex:index];
    } else {
      [enc setBytes:&sp_dev length:sizeof(sp_dev) atIndex:index];
    }
  }
};

bool MetalTreeLearner::EncodeSampleNodeFeatures(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                                NSInteger indirect_offset) {
  if (lane.sp_dev.sample_features == 0u) return false;
  const uint32_t seed = static_cast<uint32_t>(config_->feature_fraction_seed);
  const MTLSize one = MTLSizeMake(1, 1, 1);
  [enc setComputePipelineState:metal_->pso_sample_node_features];
  [enc setBuffer:metal_->split_leaves offset:0 atIndex:0];
  [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:1];
  lane.BindSplit(enc, 2);
  [enc setBytes:&seed length:sizeof(seed) atIndex:3];
  if (indirect_offset < 0) {
    [enc dispatchThreadgroups:one threadsPerThreadgroup:one];
  } else {
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:static_cast<NSUInteger>(indirect_offset)
                          threadsPerThreadgroup:one];
  }
  return true;
}

bool MetalTreeLearner::GrowsBestFirstByLevels() const {
  // The random numbers of extra_trees and cat_random_search depend on the order in which leaves are numbered.
  if (DeviceTreeIsComplete(*config_) || config_->num_leaves < 3 || config_->extra_trees ||
      config_->num_leaves > kMaxSelectiveDeviceTreeLeaves || config_->cat_random_search > 0) {
    return false;
  }
  const size_t hist_bytes = static_cast<size_t>(MaxLevelLeaves(true)) * gpu_num_features_ * 256ULL * 8ULL;
  return hist_bytes <= metal::MetalContext::Instance().RecommendedMaxWorkingSetSize() / 16;
}

bool MetalTreeLearner::GrowsByLevels() const {
  return DeviceTreeIsComplete(*config_) || GrowsBestFirstByLevels();
}

int MetalTreeLearner::MaxLevelLeaves(bool best_first) const {
  return best_first ? 2 * config_->num_leaves : config_->num_leaves;
}

uint32_t MetalTreeLearner::MaxLevels() const {
  const int deepest = std::max(1, config_->num_leaves - 1);
  return static_cast<uint32_t>(config_->max_depth > 0 ? std::min(config_->max_depth, deepest) : deepest);
}

bool MetalTreeLearner::SplitsWideFeatures() const {
  // Only the kernels that grow whole trees know these columns.
  if (!wide_columns_allowed_ || config_ == nullptr || num_data_ <= 0 || num_data_ > kMaxI32HistRows ||
      config_->tree_growth != std::string("leaf_wise") || !GrowsByLevels() ||
      CostEfficientGradientBoosting::IsEnable(config_) || forced_split_json_ != nullptr || config_->honest ||
      config_->linear_tree || config_->pgbm_leaf_variance || config_->extra_trees ||
      config_->era_split_mode != std::string("none") || config_->split_axis != std::string("axis_aligned") ||
      config_->missing_value_policy != std::string("default_direction") || col_sampler_.samples_by_node() ||
      (!config_->monotone_constraints.empty() &&
       config_->monotone_constraints_method != std::string("basic"))) {
    return false;
  }
  size_t columns = 0;
  for (int f = 0; f < num_features_; ++f) {
    const BinMapper* bm = train_data_->FeatureBinMapper(f);
    if (bm->num_bin() <= 256) {
      ++columns;
      continue;
    }
    if (bm->bin_type() != BinType::NumericalBin || bm->missing_type() == MissingType::Zero) return false;
    columns += CutWideFeature(bm).size();
  }
  const size_t memory = metal::MetalContext::Instance().RecommendedMaxWorkingSetSize();
  const size_t hist_bytes = static_cast<size_t>(MaxLevelLeaves(!DeviceTreeIsComplete(*config_))) * columns * 2048ULL;
  return 2ULL * columns * static_cast<size_t>(num_data_) <= memory / 8 && hist_bytes <= memory / 16;
}

void MetalTreeLearner::StopSplittingWideFeatures() {
  Log::Warning("MetalTreeLearner: features with more than 256 bins are searched on the CPU from here on, because "
               "this training no longer grows whole trees on the GPU.");
  wide_columns_allowed_ = false;
  shared_dataset_src_ = nullptr;
  ExtractDatasetToMetal();
  allocated_hist_leaves_ = 0;
  AllocateHistBuffers(config_->num_leaves);
}

bool MetalTreeLearner::TilesRoot(uint32_t num_active) const {
  const bool contiguous = compact_active_ || num_active == gpu_num_features_;
  return contiguous && (skips_common_bins_ ||
                        ((leaf_count_[0] >= 200000 || num_active >= 320u) && !use_packed16_));
}

bool MetalTreeLearner::SamplesFeaturesByNode() const {
  return config_->feature_fraction_bynode < 1.0 && !col_sampler_.level_sampling() &&
         !col_sampler_.has_interaction_constraints() && !col_sampler_.has_custom_bynode_sampling();
}

bool MetalTreeLearner::FusesSplit(uint32_t num_active) const {
  return !use_packed16_ && (compact_active_ || num_active == gpu_num_features_) &&
         config_->monotone_constraints.empty() && !config_->extra_trees && config_->path_smooth <= kEpsilon;
}

void MetalTreeLearner::SetupDeviceTreeLane(const std::vector<uint32_t>& active_gpu_feats,
                                           const std::vector<uint32_t>& cat_act_indices,
                                           DeviceTreeLane* lane) {
  AllocateDeviceTreeBuffers(config_->num_leaves, num_data_);

  const uint32_t max_d = (config_->max_depth > 0) ? static_cast<uint32_t>(config_->max_depth) : 0u;
  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  const uint32_t num_active_cat = static_cast<uint32_t>(cat_act_indices.size());
  const uint32_t flush_iters = 0u;
  const uint32_t const_hess_u = is_constant_hessian_ ? 1u : 0u;
  const uint32_t N_used = static_cast<uint32_t>(leaf_count_[0]);

  float tg_hi, tg_lo, th_hi, th_lo, ro_hi, ro_lo;
  DoubleToDD(leaf_states_[0].sum_grad, &tg_hi, &tg_lo);
  DoubleToDD(leaf_states_[0].sum_hess, &th_hi, &th_lo);
  DoubleToDD(leaf_states_[0].parent_output, &ro_hi, &ro_lo);

  const bool use_mc_basic = !config_->monotone_constraints.empty();
  const float root_mpen = [&]() -> float {
    if (!use_mc_basic || config_->monotone_penalty <= 0.0) return 1.0f;
    const double pen = config_->monotone_penalty;
    if (pen >= 1.0) return static_cast<float>(kEpsilon);
    return static_cast<float>(1.0 - pen + kEpsilon);
  }();
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float pos_inf = std::numeric_limits<float>::infinity();

  auto* ctrl_ptr = reinterpret_cast<metal::MetalDevTreeCtrl*>(metal_->dev_tree_ctrl.contents);
  const bool best_first = GrowsBestFirstByLevels();
  *ctrl_ptr = {1u, static_cast<uint32_t>(best_first ? kBestFirstGrowth * config_->num_leaves : config_->num_leaves),
               0u, 0u, 0u,
               root_implicit_iota_ ? 1u : 0u, 0u, 0u};

  auto* lstate0 = reinterpret_cast<metal::MetalDevLeafState*>(metal_->dev_leaf_state.contents);
  lstate0[0] = {0u, N_used, 0u, 0u, 0u, 0u, tg_hi, tg_lo, th_hi, th_lo, ro_hi, ro_lo,
                neg_inf, 0.0f, pos_inf, 0.0f};

  reinterpret_cast<uint32_t*>(metal_->dev_frontier_a.contents)[0] = 0u;
  reinterpret_cast<uint32_t*>(metal_->dev_lw_eval_leaf_ids.contents)[0] = 0u;
  reinterpret_cast<metal::MetalHistLeafDesc*>(metal_->hist_leaves.contents)[0] = {0u, N_used, 0u, 0u};
  reinterpret_cast<metal::MetalSplitLeafDesc*>(metal_->split_leaves.contents)[0] = {
      0u, N_used, tg_hi, tg_lo, th_hi, th_lo, ro_hi, ro_lo,
      neg_inf, 0.0f, pos_inf, 0.0f, root_mpen, 0u, 0u, 0u};

  uint32_t B0 = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 200u / std::max(1u, num_active)));
  // Much data: keep every GPU core busy. The tiled kernel takes eight features at once.
  if (TilesRoot(num_active)) B0 = std::max(1u, std::min(32u, 160u / ((num_active + 7u) / 8u)));
  if (leaf_count_[0] < 32768) B0 = 1u;

  auto* lvl0 = reinterpret_cast<metal::MetalDevLevelState*>(metal_->dev_level_state.contents);
  lvl0[0] = {1u, 0u, 1u, B0, root_implicit_iota_ ? 1u : 0u, 0u, 0u, 0u};

  metal::MetalDevTreeConfig& dev_cfg = lane->dev_cfg;
  dev_cfg = {};
  // By levels, no limit is a limit that no tree reaches.
  dev_cfg.max_depth = (best_first && max_d == 0u) ? std::numeric_limits<uint32_t>::max() : max_d;
  dev_cfg.best_first_splits = best_first ? static_cast<uint32_t>(config_->num_leaves - 1) : 0u;
  if (best_first_levels_ == 0u) {
    best_first_levels_ = 6u + 2u * static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(config_->num_leaves))));
  }
  lane->num_levels = best_first ? std::min(MaxLevels(), best_first_levels_) : max_d;
  dev_cfg.min_data_in_leaf = static_cast<uint32_t>(std::max(1, config_->min_data_in_leaf));
  dev_cfg.num_active = num_active;
  dev_cfg.hist_stride = hist_feat_stride_;
  dev_cfg.total_N = static_cast<uint32_t>(num_data_);
  dev_cfg.N_pad = n_pad_;
  dev_cfg.has_col_bins = has_col_bins_ ? 1u : 0u;
  dev_cfg.packed_flush_iters = flush_iters;
  dev_cfg.use_packed16 = use_packed16_ ? 1u : 0u;
  dev_cfg.num_active_cat = num_active_cat;
  dev_cfg.max_cat_to_onehot = static_cast<uint32_t>(std::max(0, config_->max_cat_to_onehot));
  dev_cfg.max_cat_threshold = static_cast<uint32_t>(std::max(1, config_->max_cat_threshold));
  dev_cfg.min_data_per_group = static_cast<uint32_t>(std::max(1, config_->min_data_per_group));
  dev_cfg.cat_random_search = static_cast<uint32_t>(std::max(0, config_->cat_random_search));
  DoubleToDD(inv_scale_g_, &dev_cfg.inv_scale_g_hi, &dev_cfg.inv_scale_g_lo);
  DoubleToDD(inv_scale_h_, &dev_cfg.inv_scale_h_hi, &dev_cfg.inv_scale_h_lo);
  dev_cfg.lambda_l1 = static_cast<float>(config_->lambda_l1);
  dev_cfg.lambda_l2 = static_cast<float>(config_->lambda_l2);
  dev_cfg.max_delta_step = static_cast<float>(config_->max_delta_step);
  dev_cfg.path_smooth = static_cast<float>(config_->path_smooth);
  dev_cfg.cat_smooth = static_cast<float>(config_->cat_smooth);
  dev_cfg.cat_l2 = static_cast<float>(config_->cat_l2);
  dev_cfg.min_sum_hessian = static_cast<float>(config_->min_sum_hessian_in_leaf);
  dev_cfg.min_gain_to_split = static_cast<float>(config_->min_gain_to_split);
  dev_cfg.use_monotone = use_mc_basic ? 1u : 0u;
  dev_cfg.use_extra_trees = config_->extra_trees ? 1u : 0u;
  dev_cfg.extra_seed = static_cast<uint32_t>(config_->extra_seed);
  dev_cfg.tree_ctr_lo = static_cast<uint32_t>(tree_counter_ & 0xFFFFFFFFULL);
  dev_cfg.tree_ctr_hi = static_cast<uint32_t>((tree_counter_ >> 32) & 0xFFFFFFFFULL);
  dev_cfg.monotone_penalty = static_cast<float>(config_->monotone_penalty);
  dev_cfg.fuse_split = FusesSplit(num_active) ? 1u : 0u;
  dev_cfg.sample_features = 0u;
  if (SamplesFeaturesByNode()) {
    const uint32_t per_node = static_cast<uint32_t>(
        ColSampler::GetCnt(static_cast<size_t>(num_active), config_->feature_fraction_bynode));
    dev_cfg.sample_features = (per_node < num_active) ? per_node : 0u;
  }
  dev_cfg.sample_seed = static_cast<uint32_t>(config_->feature_fraction_seed);

  lane->hp_dev = {
      static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
      num_active, 0u, 0u, 0u, flush_iters, const_hess_u, 1u, 0u, 0u};

  metal::MetalSplitDispatchParams& sp_dev = lane->sp_dev;
  sp_dev = {};
  sp_dev.num_leaves = 0u;  // read K_eval dynamically from dev_level_state[d]
  sp_dev.num_active = num_active;
  sp_dev.hist_stride = hist_feat_stride_;
  sp_dev.compact_active = (hist_feat_stride_ == num_active) ? 1u : 0u;
  sp_dev.min_data_in_leaf = dev_cfg.min_data_in_leaf;
  sp_dev.max_cat_to_onehot = dev_cfg.max_cat_to_onehot;
  sp_dev.max_cat_threshold = dev_cfg.max_cat_threshold;
  sp_dev.min_data_per_group = dev_cfg.min_data_per_group;
  sp_dev.inv_scale_g_hi = dev_cfg.inv_scale_g_hi;
  sp_dev.inv_scale_g_lo = dev_cfg.inv_scale_g_lo;
  sp_dev.inv_scale_h_hi = dev_cfg.inv_scale_h_hi;
  sp_dev.inv_scale_h_lo = dev_cfg.inv_scale_h_lo;
  sp_dev.lambda_l1 = dev_cfg.lambda_l1;
  sp_dev.lambda_l2 = dev_cfg.lambda_l2;
  sp_dev.max_delta_step = dev_cfg.max_delta_step;
  sp_dev.path_smooth = dev_cfg.path_smooth;
  sp_dev.min_sum_hessian = dev_cfg.min_sum_hessian;
  sp_dev.min_gain_to_split = dev_cfg.min_gain_to_split;
  sp_dev.cat_smooth = dev_cfg.cat_smooth;
  sp_dev.cat_l2 = dev_cfg.cat_l2;
  sp_dev.use_monotone = dev_cfg.use_monotone;
  sp_dev.use_extra_trees = dev_cfg.use_extra_trees;
  sp_dev.extra_seed = dev_cfg.extra_seed;
  sp_dev.tree_ctr_lo = dev_cfg.tree_ctr_lo;
  sp_dev.tree_ctr_hi = dev_cfg.tree_ctr_hi;
  sp_dev.cat_random_search = dev_cfg.cat_random_search;
  sp_dev.sample_features = dev_cfg.sample_features;
  // Only complete trees have the reduction that turns deferred gains into exact ones.
  sp_dev.defer_gain = (dev_cfg.fuse_split != 0u && config_->lambda_l1 <= 0.0 &&
                       config_->max_delta_step <= 0.0 && GrowsByLevels() &&
                       std::all_of(host_feat_metas_.begin(), host_feat_metas_.end(),
                                   [](const auto& meta) { return meta.penalty == 1.0; })) ? 1u : 0u;

  lane->learner = this;
  lane->num_active = num_active;
  lane->num_active_cat = num_active_cat;
  lane->root_blocks = B0;
  lane->n_used = N_used;
}

void MetalTreeLearner::EncodeCompactGather(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane) {
  const uint32_t na_u = lane.num_active;
  EnsurePrivateBuffer(metal_->dev, metal_->compact_tiled_bins,
                      static_cast<size_t>(compact_fg_count_) * n_pad_ * 8ULL);
  uint32_t n_u = static_cast<uint32_t>(num_data_);
  uint32_t np_u = n_pad_;
  if (has_col_bins_) {
    uint32_t n4 = (n_u + 3u) >> 2;
    uint32_t ntg_per_fg = (n4 + 255u) / 256u;
    [enc setComputePipelineState:metal_->pso_gather_compact_col];
    [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
    [enc setBuffer:metal_->compact_tiled_bins offset:0 atIndex:2];
    [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
    [enc setBytes:&np_u length:sizeof(np_u) atIndex:4];
    [enc setBytes:&na_u length:sizeof(na_u) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(compact_fg_count_ * ntg_per_fg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    uint32_t ntg_per_fg = (n_u + 255u) / 256u;
    [enc setComputePipelineState:metal_->pso_gather_compact_tiled];
    [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
    [enc setBuffer:metal_->compact_tiled_bins offset:0 atIndex:2];
    [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
    [enc setBytes:&np_u length:sizeof(np_u) atIndex:4];
    [enc setBytes:&na_u length:sizeof(na_u) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(compact_fg_count_ * ntg_per_fg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void MetalTreeLearner::EncodeReducePartials(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                            NSUInteger level_offset, NSInteger indirect_offset) {
  // hp_dev and the root's parameters agree in all that this kernel reads: it takes the blocks from the level state.
  [enc setComputePipelineState:metal_->pso_reduce_partials_i32];
  [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
  [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
  [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
  [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
  [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
  [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
  [enc setBuffer:metal_->dev_level_state offset:level_offset atIndex:6];
  [enc setBytes:&lane.hp_dev length:sizeof(lane.hp_dev) atIndex:7];
  if (indirect_offset < 0) {
    [enc dispatchThreadgroups:MTLSizeMake(lane.num_active, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:static_cast<NSUInteger>(indirect_offset)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

bool MetalTreeLearner::EncodeCompleteLevelStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                                uint32_t d, int stage) {
  const auto& hp_dev = lane.hp_dev;
  const uint32_t num_active = lane.num_active;
  const uint32_t num_active_cat = lane.num_active_cat;
  const uint32_t fgroups = (num_active + 7u) / 8u;
  const uint32_t flush_iters = 0u;
  const uint32_t const_hess_u = is_constant_hessian_ ? 1u : 0u;
  const uint32_t B0 = lane.root_blocks;
  const uint32_t na_u = num_active;
  const uint32_t nac_u = num_active_cat;
  const bool is_contig_active = compact_active_ || (num_active == gpu_num_features_);
  id<MTLBuffer> col_bins_safe = has_col_bins_ ? metal_->col_bins : metal_->tiled_bins;
  id<MTLBuffer> tiled_bins_use = compact_active_ ? metal_->compact_tiled_bins : metal_->tiled_bins;
  const uint32_t max_d = static_cast<uint32_t>(config_->max_depth);
  id<MTLBuffer> src_idx_buf = ((d & 1u) == 0u) ? metal_->indices_a : metal_->indices_b;
  id<MTLBuffer> dst_idx_buf = ((d & 1u) == 0u) ? metal_->indices_b : metal_->indices_a;
  id<MTLBuffer> src_gh_buf = ((d & 1u) == 0u) ? metal_->gh_a : metal_->gh_b;
  id<MTLBuffer> dst_gh_buf = ((d & 1u) == 0u) ? metal_->gh_b : metal_->gh_a;
  id<MTLBuffer> src_pk_buf = ((d & 1u) == 0u) ? metal_->packed_gh_a : metal_->packed_gh_b;
  id<MTLBuffer> dst_pk_buf = ((d & 1u) == 0u) ? metal_->packed_gh_b : metal_->packed_gh_a;
  id<MTLBuffer> frontier_cur = ((d & 1u) == 0u) ? metal_->dev_frontier_a : metal_->dev_frontier_b;
  id<MTLBuffer> frontier_next = ((d & 1u) == 0u) ? metal_->dev_frontier_b : metal_->dev_frontier_a;
  const NSUInteger lstate_off = static_cast<NSUInteger>(d) * sizeof(metal::MetalDevLevelState);
  const NSUInteger next_lstate_off = static_cast<NSUInteger>(d + 1u) * sizeof(metal::MetalDevLevelState);
  const NSUInteger ind_base = static_cast<NSUInteger>(d) * metal::kIndirectSlotsPerLevel *
                              sizeof(metal::MetalIndirectEntry);
  const NSUInteger next_ind_base = static_cast<NSUInteger>(d + 1u) * metal::kIndirectSlotsPerLevel *
                                   sizeof(metal::MetalIndirectEntry);

  const uint32_t is_last_lvl_u = (d + 1u == max_d) ? 1u : 0u;
  const bool best_first = lane.dev_cfg.best_first_splits > 0u;
  // dev_part_scan_and_advance splits no histogram of a level into pieces while the smaller children have fewer than
  // 32768 rows together, and then gives all work to hist_and_split_pair_i32.
  const bool always_fused = d > 0u && lane.dev_cfg.fuse_split != 0u && num_data_ < 65536;
  // Kernels that run once per level: not at all once a best-first tree has stopped growing
  const auto dispatch_level_kernel = [&]() {
    if (best_first && d > 0u) {
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:ind_base + metal::kIndirectLevel * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  };
  switch (stage) {
    case -1:
      return EncodeSampleNodeFeatures(enc, lane, (d == 0u) ? -1 : static_cast<NSInteger>(
          ind_base + metal::kIndirectArgmax * sizeof(metal::MetalIndirectEntry)));
    case 0: {
    if (d > 0u && FusesSplit(num_active)) {
      // The GPU gives the work to this kernel or to the separate ones; the other dispatches are empty.
      [enc setComputePipelineState:metal_->pso_hist_and_split_pair_i32];
      [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
      [enc setBuffer:src_gh_buf offset:0 atIndex:1];
      [enc setBuffer:src_idx_buf offset:0 atIndex:2];
      [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
      [enc setBuffer:metal_->feat_meta offset:0 atIndex:6];
      [enc setBuffer:metal_->sub_pairs offset:0 atIndex:7];
      [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:8];
      [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:9];
      [enc setBuffer:metal_->common_bins offset:0 atIndex:10];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:11];
      [enc setBuffer:metal_->split_leaves offset:0 atIndex:12];
      [enc setBuffer:metal_->split_out offset:0 atIndex:13];
      lane.BindSplit(enc, 14);
      [enc setBytes:&is_last_lvl_u length:sizeof(is_last_lvl_u) atIndex:15];
      [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:16];
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:ind_base + metal::kIndirectFused * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (always_fused) return true;
    // 1. Histogram + optional partial reduction
    if (d == 0u && root_implicit_iota_ && has_col_bins_ && !TilesRoot(num_active)) {
      metal::MetalHistDispatchParams hp0{
          static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
          num_active, 1u, B0, 1u, flush_iters, const_hess_u, 1u, 0u, 0u};
      id<MTLBuffer> dst_g = (B0 > 1u) ? metal_->partial_g : metal_->hist_g;
      id<MTLBuffer> dst_h = (B0 > 1u) ? metal_->partial_h : metal_->hist_h;
      if (use_packed16_) {
        [enc setComputePipelineState:metal_->pso_hist_col_packed16_i32];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:src_pk_buf offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:dst_g offset:0 atIndex:3];
        [enc setBuffer:dst_h offset:0 atIndex:4];
        [enc setBytes:&hp0 length:sizeof(hp0) atIndex:5];
      } else {
        [enc setComputePipelineState:metal_->pso_hist_col_vec4_i32];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:src_gh_buf offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:dst_g offset:0 atIndex:3];
        [enc setBuffer:dst_h offset:0 atIndex:4];
        [enc setBytes:&hp0 length:sizeof(hp0) atIndex:5];
      }
      [enc dispatchThreadgroups:MTLSizeMake(num_active * B0, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      if (is_contig_active && use_packed16_) {
        [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_p16_i32];
        [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
        [enc setBuffer:src_pk_buf offset:0 atIndex:1];
        [enc setBuffer:src_idx_buf offset:0 atIndex:2];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
        [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:8];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:9];
      } else if (is_contig_active) {
        [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_i32];
        [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
        [enc setBuffer:src_gh_buf offset:0 atIndex:1];
        [enc setBuffer:src_idx_buf offset:0 atIndex:2];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
        [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:8];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:9];
        [enc setBuffer:metal_->common_bins offset:0 atIndex:10];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:11];
      } else {
        [enc setComputePipelineState:metal_->pso_hist_tiled_gather_i32];
        [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
        [enc setBuffer:src_gh_buf offset:0 atIndex:1];
        [enc setBuffer:src_idx_buf offset:0 atIndex:2];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:5];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:7];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:8];
        [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:9];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:10];
      }
      if (d == 0u) {
        [enc dispatchThreadgroups:MTLSizeMake(fgroups * B0, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                               indirectBufferOffset:ind_base + metal::kIndirectHist * sizeof(metal::MetalIndirectEntry)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }
      return true;
    }
    case 1: {
      if (always_fused) return false;
      if (d == 0u) {
        if (B0 <= 1u) return false;
        EncodeReducePartials(enc, lane, lstate_off, -1);
      } else {
        EncodeReducePartials(enc, lane, lstate_off, static_cast<NSInteger>(
            ind_base + metal::kIndirectReducePartials * sizeof(metal::MetalIndirectEntry)));
      }
      return true;
    }
    case 2: {
    if (always_fused) return false;
    // 2 & 3. Sibling Subtraction + Numerical Split Find + GPU Argmax
    if (d == 0u) {
      [enc setComputePipelineState:metal_->pso_split_sg_i32];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
      [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
      [enc setBuffer:metal_->split_leaves offset:0 atIndex:4];
      [enc setBuffer:metal_->split_out offset:0 atIndex:5];
      [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:6];
      lane.BindSplit(enc, 7);
      [enc dispatchThreadgroups:MTLSizeMake((num_active + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc setComputePipelineState:metal_->pso_hist_sub_and_split_pair_i32];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
      [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
      [enc setBuffer:metal_->sub_pairs offset:0 atIndex:4];
      [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
      [enc setBuffer:metal_->split_out offset:0 atIndex:6];
      [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:7];
      lane.BindSplit(enc, 8);
      [enc setBytes:&is_last_lvl_u length:sizeof(is_last_lvl_u) atIndex:9];
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:ind_base + metal::kIndirectSub * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
      return true;
    }
    case 3: {
    if (num_active_cat == 0u) return false;
    [enc setComputePipelineState:metal_->pso_split_cat_i32];
    [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
    [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
    [enc setBuffer:metal_->cat_act_indices offset:0 atIndex:3];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:4];
    [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
    [enc setBuffer:metal_->split_out offset:0 atIndex:6];
    [enc setBuffer:metal_->split_cat_bitsets offset:0 atIndex:7];
    [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:8];
    lane.BindSplit(enc, 9);
    [enc setBytes:&nac_u length:sizeof(nac_u) atIndex:10];
    if (d == 0u) {
      [enc dispatchThreadgroups:MTLSizeMake(num_active_cat, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:ind_base + metal::kIndirectCatSplit * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
      return true;
    }
    case 4: {
    // Also without deferred gains, if nodes sample features: this one skips the features that a node did not draw.
    const bool rescore = lane.sp_dev.defer_gain != 0u || lane.sp_dev.sample_features > 0u;
    [enc setComputePipelineState:rescore ? metal_->pso_reduce_rescore_best_leaf.get()
                                         : metal_->pso_reduce_best_leaf.get()];
    if (rescore) {
      [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
      lane.BindSplit(enc, 6);
      [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:7];
    }
    [enc setBuffer:metal_->split_out offset:0 atIndex:0];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:2];
    [enc setBuffer:metal_->best_leaf_out offset:0 atIndex:3];
    [enc setBytes:&na_u length:sizeof(na_u) atIndex:4];
    if (d == 0u) {
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:ind_base + metal::kIndirectArgmax * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
      return true;
    }
    case 5: {
      if (!best_first) return false;
      [enc setComputePipelineState:metal_->pso_dev_select_best_first];
      [enc setBuffer:metal_->best_leaf_out offset:0 atIndex:0];
      [enc setBuffer:frontier_cur offset:0 atIndex:1];
      [enc setBuffer:metal_->dev_leaf_state offset:0 atIndex:2];
      [enc setBuffer:metal_->dev_tree_ctrl offset:0 atIndex:3];
      [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:4];
      [enc setBuffer:metal_->dev_best_first_splits offset:0 atIndex:5];
      [enc setBuffer:metal_->dev_best_first_leaves offset:0 atIndex:6];
      [enc setBuffer:metal_->dev_best_first_heap offset:0 atIndex:7];
      lane.BindConfig(enc, 8);
      dispatch_level_kernel();
      return true;
    }
    case 6: {
    // 4. Plan level partition (select splits, enforce num_leaves cap, build 2048-row tiles)
    [enc setComputePipelineState:metal_->pso_dev_part_plan];
    [enc setBuffer:metal_->best_leaf_out offset:0 atIndex:0];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:1];
    [enc setBuffer:frontier_cur offset:0 atIndex:2];
    [enc setBuffer:metal_->dev_leaf_state offset:0 atIndex:3];
    [enc setBuffer:metal_->dev_tree_ctrl offset:0 atIndex:4];
    [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:5];
    [enc setBuffer:metal_->dev_part_tasks offset:0 atIndex:6];
    [enc setBuffer:metal_->dev_part_tiles offset:0 atIndex:7];
    [enc setBuffer:metal_->dev_indirect_args offset:ind_base atIndex:8];
    [enc setBuffer:metal_->split_cat_bitsets offset:0 atIndex:9];
    lane.BindConfig(enc, 10);
    dispatch_level_kernel();
      return true;
    }
    case 7: {
    // 5. Count left/right per tile (2048 rows/TG) + write 1-bit simd_ballot mask
    [enc setComputePipelineState:metal_->pso_dev_part_count];
    [enc setBuffer:col_bins_safe offset:0 atIndex:0];
    [enc setBuffer:metal_->tiled_bins offset:0 atIndex:1];
    [enc setBuffer:src_idx_buf offset:0 atIndex:2];
    [enc setBuffer:metal_->dev_part_tasks offset:0 atIndex:3];
    [enc setBuffer:metal_->dev_part_tiles offset:0 atIndex:4];
    [enc setBuffer:metal_->dev_part_bitmask offset:0 atIndex:5];
    lane.BindConfig(enc, 6);
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:ind_base + metal::kIndirectPartTiles * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 8: {
    // 6. Scan tile offsets & advance tree/leaf state + next level indirect args
    uint32_t cur_d_u = d;
    [enc setComputePipelineState:metal_->pso_dev_part_scan];
    [enc setBuffer:metal_->dev_level_state offset:lstate_off atIndex:0];
    [enc setBuffer:metal_->dev_part_tasks offset:0 atIndex:1];
    [enc setBuffer:metal_->dev_part_tiles offset:0 atIndex:2];
    [enc setBuffer:metal_->dev_leaf_state offset:0 atIndex:3];
    [enc setBuffer:metal_->dev_tree_ctrl offset:0 atIndex:4];
    [enc setBuffer:best_first ? metal_->dev_grown_splits : metal_->dev_tree_splits offset:0 atIndex:5];
    [enc setBuffer:frontier_next offset:0 atIndex:6];
    [enc setBuffer:metal_->hist_leaves offset:0 atIndex:7];
    [enc setBuffer:metal_->sub_pairs offset:0 atIndex:8];
    [enc setBuffer:metal_->split_leaves offset:0 atIndex:9];
    [enc setBuffer:metal_->dev_level_state offset:next_lstate_off atIndex:10];
    [enc setBuffer:metal_->dev_indirect_args offset:next_ind_base atIndex:11];
    [enc setBuffer:best_first ? metal_->dev_grown_cat_bitsets : metal_->dev_tree_cat_bitsets offset:0 atIndex:12];
    lane.BindConfig(enc, 13);
    [enc setBytes:&cur_d_u length:sizeof(cur_d_u) atIndex:14];
    [enc setBuffer:metal_->dev_best_first_splits offset:0 atIndex:15];
    [enc setBuffer:metal_->dev_best_first_leaves offset:0 atIndex:16];
    dispatch_level_kernel();
      return true;
    }
    case 9: {
    // 7. Scatter indices + gh/packed_gh into ping-pong dst buffers using 1-bit mask
    [enc setComputePipelineState:metal_->pso_dev_part_scatter];
    [enc setBuffer:metal_->dev_part_bitmask offset:0 atIndex:0];
    [enc setBuffer:src_idx_buf offset:0 atIndex:1];
    [enc setBuffer:dst_idx_buf offset:0 atIndex:2];
    [enc setBuffer:src_gh_buf offset:0 atIndex:3];
    [enc setBuffer:dst_gh_buf offset:0 atIndex:4];
    [enc setBuffer:src_pk_buf offset:0 atIndex:5];
    [enc setBuffer:dst_pk_buf offset:0 atIndex:6];
    [enc setBuffer:metal_->dev_part_tasks offset:0 atIndex:7];
    [enc setBuffer:metal_->dev_part_tiles offset:0 atIndex:8];
    lane.BindConfig(enc, 9);
    [enc setBytes:&is_last_lvl_u length:sizeof(is_last_lvl_u) atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:ind_base + metal::kIndirectPartTiles * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    default:
      return false;
  }
}

bool MetalTreeLearner::SelectiveNeedsCompactGather(const DeviceTreeLane& lane) const {
  return compact_active_ &&
         (!root_implicit_iota_ || !has_col_bins_ || lane.num_active < 16u || TilesRoot(lane.num_active));
}

bool MetalTreeLearner::EncodeSelectiveRootStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                                int stage) {
  const auto& hp_dev = lane.hp_dev;
  const uint32_t num_active = lane.num_active;
  const uint32_t num_active_cat = lane.num_active_cat;
  const uint32_t fgroups = (num_active + 7u) / 8u;
  const uint32_t flush_iters = 0u;
  const uint32_t const_hess_u = is_constant_hessian_ ? 1u : 0u;
  const uint32_t B0 = lane.root_blocks;
  const uint32_t nac_u = num_active_cat;
  const bool is_contig_active = compact_active_ || (num_active == gpu_num_features_);
  id<MTLBuffer> tiled_bins_use =
      SelectiveNeedsCompactGather(lane) ? metal_->compact_tiled_bins : metal_->tiled_bins;
  switch (stage) {
    case 0: {
    // 1. Root histogram
    if (root_implicit_iota_ && has_col_bins_ && !TilesRoot(num_active)) {
      metal::MetalHistDispatchParams hp0{
          static_cast<uint32_t>(num_data_), n_pad_, hist_feat_stride_,
          num_active, 1u, B0, 1u, flush_iters, const_hess_u, 1u, 0u, 0u};
      id<MTLBuffer> dst_g = (B0 > 1u) ? metal_->partial_g : metal_->hist_g;
      id<MTLBuffer> dst_h = (B0 > 1u) ? metal_->partial_h : metal_->hist_h;
      if (use_packed16_) {
        [enc setComputePipelineState:metal_->pso_hist_col_packed16_i32];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:dst_g offset:0 atIndex:3];
        [enc setBuffer:dst_h offset:0 atIndex:4];
        [enc setBytes:&hp0 length:sizeof(hp0) atIndex:5];
      } else {
        [enc setComputePipelineState:metal_->pso_hist_col_vec4_i32];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:dst_g offset:0 atIndex:3];
        [enc setBuffer:dst_h offset:0 atIndex:4];
        [enc setBytes:&hp0 length:sizeof(hp0) atIndex:5];
      }
      [enc dispatchThreadgroups:MTLSizeMake(num_active * B0, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      if (is_contig_active && use_packed16_) {
        [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_p16_i32];
        [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
        [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
        [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:9];
      } else if (is_contig_active) {
        [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_i32];
        [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:7];
        [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:9];
        [enc setBuffer:metal_->common_bins offset:0 atIndex:10];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:11];
      } else {
        [enc setComputePipelineState:metal_->pso_hist_tiled_gather_i32];
        [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:3];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_g offset:0 atIndex:5];
        [enc setBuffer:metal_->hist_h offset:0 atIndex:6];
        [enc setBuffer:metal_->partial_g offset:0 atIndex:7];
        [enc setBuffer:metal_->partial_h offset:0 atIndex:8];
        [enc setBuffer:metal_->dev_level_state offset:0 atIndex:9];
        [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:10];
      }
      [enc dispatchThreadgroups:MTLSizeMake(fgroups * B0, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
      return true;
    }
    case 1: {
      if (B0 <= 1u) return false;
      EncodeReducePartials(enc, lane, 0, -1);
      return true;
    }
    case 2: {
    // 2. Root split find + argmax into lw_leaf_best[0]
    [enc setComputePipelineState:metal_->pso_split_sg_i32];
    [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
    [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
    [enc setBuffer:metal_->split_leaves offset:0 atIndex:4];
    [enc setBuffer:metal_->split_out offset:0 atIndex:5];
    [enc setBuffer:metal_->dev_level_state offset:0 atIndex:6];
    lane.BindSplit(enc, 7);
    [enc dispatchThreadgroups:MTLSizeMake((num_active + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return true;
    }
    case 3: {
    if (num_active_cat == 0u) return false;
    [enc setComputePipelineState:metal_->pso_split_cat_i32];
    [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
    [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
    [enc setBuffer:metal_->cat_act_indices offset:0 atIndex:3];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:4];
    [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
    [enc setBuffer:metal_->split_out offset:0 atIndex:6];
    [enc setBuffer:metal_->split_cat_bitsets offset:0 atIndex:7];
    [enc setBuffer:metal_->dev_level_state offset:0 atIndex:8];
    lane.BindSplit(enc, 9);
    [enc setBytes:&nac_u length:sizeof(nac_u) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(num_active_cat, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    default:
      return false;
  }
}

bool MetalTreeLearner::EncodeSelectiveStepStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                                uint32_t s, int stage) {
  const auto& hp_dev = lane.hp_dev;
  const uint32_t num_active = lane.num_active;
  const uint32_t num_active_cat = lane.num_active_cat;
  const uint32_t nac_u = num_active_cat;
  const bool is_contig_active = compact_active_ || (num_active == gpu_num_features_);
  id<MTLBuffer> col_bins_safe = has_col_bins_ ? metal_->col_bins : metal_->tiled_bins;
  const uint32_t max_leaves = static_cast<uint32_t>(config_->num_leaves);
  const uint32_t max_splits = (max_leaves > 1u) ? (max_leaves - 1u) : 0u;
  const bool use_fused_hist_split = (num_active >= 16u);
  id<MTLBuffer> tiled_bins_use =
      SelectiveNeedsCompactGather(lane) ? metal_->compact_tiled_bins : metal_->tiled_bins;
  // Small trees: one threadgroup picks, partitions and advances.
  const bool multi_tg = lane.n_used > 8192u;
  const NSUInteger zero_offs[24] = {};
  const uint32_t skip_gh_u = (s + 1u == max_splits) ? 1u : 0u;

  if (stage >= 4 && s + 1u >= max_splits) return false;
  switch (stage) {
    case 0: {
    if (multi_tg) {
      id<MTLBuffer> pick_bufs[13] = {
          metal_->split_out, metal_->active_feats, metal_->split_cat_bitsets,
          metal_->dev_lw_eval_leaf_ids, metal_->dev_lw_leaf_best, metal_->dev_lw_leaf_cat_bitsets,
          metal_->feat_meta, metal_->dev_leaf_state, metal_->dev_tree_ctrl,
          metal_->dev_level_state, metal_->dev_part_tasks, metal_->dev_part_tiles,
          metal_->dev_indirect_args};
      [enc setComputePipelineState:metal_->pso_dev_lw_pick_plan];
      [enc setBuffers:pick_bufs offsets:zero_offs withRange:NSMakeRange(0, 13)];
      lane.BindConfig(enc, 13);
      [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:14];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      id<MTLBuffer> pick_part_bufs[24] = {
          metal_->split_out, metal_->active_feats, metal_->split_cat_bitsets,
          metal_->dev_lw_eval_leaf_ids, metal_->dev_lw_leaf_best, metal_->dev_lw_leaf_cat_bitsets,
          metal_->feat_meta, metal_->dev_leaf_state, metal_->dev_tree_ctrl,
          metal_->dev_level_state, col_bins_safe, metal_->tiled_bins,
          metal_->indices_a, metal_->indices_b, metal_->gh_a, metal_->gh_b,
          metal_->packed_gh_a, metal_->packed_gh_b, metal_->dev_tree_splits,
          metal_->dev_tree_cat_bitsets, metal_->hist_leaves, metal_->sub_pairs,
          metal_->split_leaves, metal_->dev_indirect_args};
      [enc setComputePipelineState:metal_->pso_dev_lw_pick_part_advance];
      [enc setBuffers:pick_part_bufs offsets:zero_offs withRange:NSMakeRange(0, 24)];
      lane.BindConfig(enc, 24);
      [enc setBytes:&skip_gh_u length:sizeof(skip_gh_u) atIndex:25];
      [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:26];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
      return true;
    }
    case 1: {
    if (!multi_tg) return false;
    id<MTLBuffer> count_bufs[7] = {
        col_bins_safe, metal_->tiled_bins, metal_->indices_a, metal_->indices_b,
        metal_->dev_part_tasks, metal_->dev_part_tiles, metal_->dev_part_bitmask};
    [enc setComputePipelineState:metal_->pso_dev_part_count_lw];
    [enc setBuffers:count_bufs offsets:zero_offs withRange:NSMakeRange(0, 7)];
    lane.BindConfig(enc, 7);
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:metal::kIndirectPartTiles * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 2: {
    if (!multi_tg) return false;
    id<MTLBuffer> scan_bufs[13] = {
        metal_->dev_level_state, metal_->dev_part_tasks, metal_->dev_part_tiles,
        metal_->dev_leaf_state, metal_->dev_tree_ctrl, metal_->dev_tree_splits,
        metal_->dev_lw_leaf_best, metal_->hist_leaves, metal_->sub_pairs,
        metal_->split_leaves, metal_->dev_lw_eval_leaf_ids, metal_->dev_indirect_args,
        metal_->dev_tree_cat_bitsets};
    [enc setComputePipelineState:metal_->pso_dev_lw_scan];
    [enc setBuffers:scan_bufs offsets:zero_offs withRange:NSMakeRange(0, 13)];
    lane.BindConfig(enc, 13);
    [enc setBuffer:metal_->dev_node_masks offset:0 atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 3: {
    if (!multi_tg) return false;
    id<MTLBuffer> scatter_bufs[9] = {
        metal_->dev_part_bitmask, metal_->indices_a, metal_->indices_b,
        metal_->gh_a, metal_->gh_b, metal_->packed_gh_a, metal_->packed_gh_b,
        metal_->dev_part_tasks, metal_->dev_part_tiles};
    [enc setComputePipelineState:metal_->pso_dev_part_scatter_lw];
    [enc setBuffers:scatter_bufs offsets:zero_offs withRange:NSMakeRange(0, 9)];
    lane.BindConfig(enc, 9);
    [enc setBytes:&skip_gh_u length:sizeof(skip_gh_u) atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:metal::kIndirectPartTiles * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 4: {
    if (use_fused_hist_split) {
      const uint32_t fused_mode_flags =
          (has_col_bins_ ? 1u : 0u) | (use_packed16_ ? 2u : 0u) | (compact_active_ ? 4u : 0u);
      id<MTLBuffer> fused_hist_bufs[17] = {
          col_bins_safe, tiled_bins_use, metal_->gh_a, metal_->gh_b,
          metal_->packed_gh_a, metal_->packed_gh_b, metal_->indices_a, metal_->indices_b,
          metal_->active_feats, metal_->feat_meta, metal_->hist_leaves, metal_->sub_pairs,
          metal_->split_leaves, metal_->hist_g, metal_->hist_h, metal_->split_out,
          metal_->dev_level_state};
      [enc setComputePipelineState:metal_->pso_hist_build_sub_and_split_lw_i32];
      [enc setBuffers:fused_hist_bufs offsets:zero_offs withRange:NSMakeRange(0, 17)];
      [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:17];
      lane.BindSplit(enc, 18);
      [enc setBytes:&fused_mode_flags length:sizeof(fused_mode_flags) atIndex:19];
      [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                             indirectBufferOffset:metal::kIndirectSplit * sizeof(metal::MetalIndirectEntry)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    // Multi-block smaller child hist + reduce + fused sub/split (for low num_active or large early leaves)
    if (is_contig_active && use_packed16_) {
      [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_p16_lw_i32];
      [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
      [enc setBuffer:metal_->packed_gh_a offset:0 atIndex:1];
      [enc setBuffer:metal_->packed_gh_b offset:0 atIndex:2];
      [enc setBuffer:metal_->indices_a offset:0 atIndex:3];
      [enc setBuffer:metal_->indices_b offset:0 atIndex:4];
      [enc setBuffer:metal_->hist_leaves offset:0 atIndex:5];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:6];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:7];
      [enc setBuffer:metal_->partial_g offset:0 atIndex:8];
      [enc setBuffer:metal_->partial_h offset:0 atIndex:9];
      [enc setBuffer:metal_->dev_level_state offset:0 atIndex:10];
      [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:11];
    } else if (is_contig_active) {
      [enc setComputePipelineState:metal_->pso_hist_tiled_8feat_lw_i32];
      [enc setBuffer:tiled_bins_use offset:0 atIndex:0];
      [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
      [enc setBuffer:metal_->gh_b offset:0 atIndex:2];
      [enc setBuffer:metal_->indices_a offset:0 atIndex:3];
      [enc setBuffer:metal_->indices_b offset:0 atIndex:4];
      [enc setBuffer:metal_->hist_leaves offset:0 atIndex:5];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:6];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:7];
      [enc setBuffer:metal_->partial_g offset:0 atIndex:8];
      [enc setBuffer:metal_->partial_h offset:0 atIndex:9];
      [enc setBuffer:metal_->dev_level_state offset:0 atIndex:10];
      [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:11];
    } else {
      [enc setComputePipelineState:metal_->pso_hist_tiled_gather_lw_i32];
      [enc setBuffer:metal_->tiled_bins offset:0 atIndex:0];
      [enc setBuffer:metal_->gh_a offset:0 atIndex:1];
      [enc setBuffer:metal_->gh_b offset:0 atIndex:2];
      [enc setBuffer:metal_->indices_a offset:0 atIndex:3];
      [enc setBuffer:metal_->indices_b offset:0 atIndex:4];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:5];
      [enc setBuffer:metal_->hist_leaves offset:0 atIndex:6];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:7];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:8];
      [enc setBuffer:metal_->partial_g offset:0 atIndex:9];
      [enc setBuffer:metal_->partial_h offset:0 atIndex:10];
      [enc setBuffer:metal_->dev_level_state offset:0 atIndex:11];
      [enc setBytes:&hp_dev length:sizeof(hp_dev) atIndex:12];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:metal::kIndirectHist * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 5: {
      if (use_fused_hist_split) return false;
      EncodeReducePartials(enc, lane, 0, static_cast<NSInteger>(
          metal::kIndirectReducePartials * sizeof(metal::MetalIndirectEntry)));
      return true;
    }
    case 6: {
    if (use_fused_hist_split) return false;
    const uint32_t zero_u = 0u;
    [enc setComputePipelineState:metal_->pso_hist_sub_and_split_pair_i32];
    [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
    [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
    [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
    [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
    [enc setBuffer:metal_->sub_pairs offset:0 atIndex:4];
    [enc setBuffer:metal_->split_leaves offset:0 atIndex:5];
    [enc setBuffer:metal_->split_out offset:0 atIndex:6];
    [enc setBuffer:metal_->dev_level_state offset:0 atIndex:7];
    lane.BindSplit(enc, 8);
    [enc setBytes:&zero_u length:sizeof(zero_u) atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:metal::kIndirectSub * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return true;
    }
    case 7: {
    if (num_active_cat == 0u) return false;
    id<MTLBuffer> cat_bufs[9] = {
        metal_->hist_g, metal_->hist_h, metal_->active_feats, metal_->cat_act_indices,
        metal_->feat_meta, metal_->split_leaves, metal_->split_out, metal_->split_cat_bitsets,
        metal_->dev_level_state};
    [enc setComputePipelineState:metal_->pso_split_cat_i32];
    [enc setBuffers:cat_bufs offsets:zero_offs withRange:NSMakeRange(0, 9)];
    lane.BindSplit(enc, 9);
    [enc setBytes:&nac_u length:sizeof(nac_u) atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:metal_->dev_indirect_args
                           indirectBufferOffset:metal::kIndirectCatSplit * sizeof(metal::MetalIndirectEntry)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    default:
      return false;
  }
}

bool MetalTreeLearner::EncodeClearLevels(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane) {
  if (lane.dev_cfg.best_first_splits == 0u || lane.first_level > 0u) return false;
  const uint32_t slots = metal::kIndirectSlotsPerLevel;
  const NSUInteger levels = static_cast<NSUInteger>(MaxLevels()) + 1u;
  [enc setComputePipelineState:metal_->pso_dev_clear_levels];
  [enc setBuffer:metal_->dev_level_state offset:0 atIndex:0];
  [enc setBuffer:metal_->dev_indirect_args offset:0 atIndex:1];
  [enc setBytes:&slots length:sizeof(slots) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(levels, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  return true;
}

bool MetalTreeLearner::EncodeFinishBestFirst(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane) {
  if (lane.dev_cfg.best_first_splits == 0u) return false;
  const uint32_t is_last_level = (lane.num_levels >= MaxLevels()) ? 1u : 0u;
  [enc setComputePipelineState:metal_->pso_dev_finish_best_first];
  [enc setBuffer:metal_->dev_grown_splits offset:0 atIndex:0];
  [enc setBuffer:metal_->dev_grown_cat_bitsets offset:0 atIndex:1];
  [enc setBuffer:metal_->dev_best_first_splits offset:0 atIndex:2];
  [enc setBuffer:metal_->dev_best_first_leaves offset:0 atIndex:3];
  [enc setBuffer:metal_->dev_leaf_state offset:0 atIndex:4];
  [enc setBuffer:metal_->dev_tree_ctrl offset:0 atIndex:5];
  [enc setBuffer:metal_->dev_level_state offset:lane.num_levels * sizeof(metal::MetalDevLevelState) atIndex:6];
  [enc setBuffer:metal_->dev_tree_splits offset:0 atIndex:7];
  [enc setBuffer:metal_->dev_tree_cat_bitsets offset:0 atIndex:8];
  [enc setBuffer:metal_->dev_best_first_heap offset:0 atIndex:9];
  lane.BindConfig(enc, 10);
  [enc setBytes:&is_last_level length:sizeof(is_last_level) atIndex:11];
  [enc setBuffer:metal_->round_leaf_out offset:0 atIndex:12];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return true;
}

bool MetalTreeLearner::UpdateBestFirstLevels() {
  const auto* ctrl = reinterpret_cast<const metal::MetalDevTreeCtrl*>(metal_->dev_tree_ctrl.contents);
  const auto* levels = reinterpret_cast<const metal::MetalDevLevelState*>(metal_->dev_level_state.contents);
  if (ctrl->unfinished != 0u) {
    best_first_levels_ = std::min(MaxLevels(), best_first_levels_ + best_first_levels_ / 2u);
    return false;
  }
  // Leave a margin over what trees need, and give up unneeded levels slowly: an unused one costs a few empty
  // dispatches, a missing one another command buffer or, in a GPU round, the round.
  uint32_t used = 0u;
  while (used < best_first_levels_ && used < MaxLevels() && levels[used].K_eval > 0u) ++used;
  const uint32_t wanted = std::max<uint32_t>(4u, used + 3u);
  if (wanted > best_first_levels_) {
    best_first_levels_ = wanted;
    best_first_calm_trees_ = 0;
  } else if (wanted < best_first_levels_ && ++best_first_calm_trees_ >= 8) {
    --best_first_levels_;
    best_first_calm_trees_ = 0;
  }
  return true;
}

void MetalTreeLearner::EncodeSyncTerminal(id<MTLComputeCommandEncoder> enc) {
  [enc setComputePipelineState:metal_->pso_dev_sync_terminal];
  [enc setBuffer:metal_->indices_a offset:0 atIndex:0];
  [enc setBuffer:metal_->indices_b offset:0 atIndex:1];
  [enc setBuffer:metal_->dev_leaf_state offset:0 atIndex:2];
  [enc setBuffer:metal_->dev_tree_ctrl offset:0 atIndex:3];
  const NSUInteger max_leaves = reinterpret_cast<const metal::MetalDevTreeCtrl*>(metal_->dev_tree_ctrl.contents)->max_leaves;
  [enc dispatchThreadgroups:MTLSizeMake(max_leaves, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MetalTreeLearner::EncodeDeviceTrees(id<MTLComputeCommandEncoder> enc,
                                         const std::vector<DeviceTreeLane*>& lanes,
                                         bool complete, bool concurrent) {
  // A concurrent encoder runs the same stage of every lane at once, with a barrier before the next stage.
  const auto run = [&](const auto& encode_stage) {
    bool any = false;
    for (DeviceTreeLane* lane : lanes) {
      any = encode_stage(lane->learner, *lane) || any;
    }
    if (any && concurrent) {
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
  };
  using Lane = const DeviceTreeLane&;
  run([&](MetalTreeLearner* learner, Lane lane) {
    if (lane.first_level > 0u) return false;
    if (complete ? !learner->compact_active_ : !learner->SelectiveNeedsCompactGather(lane)) return false;
    learner->EncodeCompactGather(enc, lane);
    return true;
  });
  const MetalTreeLearner* first = lanes[0]->learner;
  if (complete) {
    // All lanes get the same levels; EncodeFinishBestFirst looks at what the last of them left.
    uint32_t num_levels = 0u;
    for (const DeviceTreeLane* lane : lanes) num_levels = std::max(num_levels, lane->num_levels);
    for (DeviceTreeLane* lane : lanes) lane->num_levels = num_levels;
    run([&](MetalTreeLearner* learner, Lane lane) { return learner->EncodeClearLevels(enc, lane); });
    for (uint32_t d = lanes[0]->first_level; d < lanes[0]->num_levels; ++d) {
      for (int stage = -1; stage < 10; ++stage) {
        run([&](MetalTreeLearner* learner, Lane lane) {
          return learner->EncodeCompleteLevelStage(enc, lane, d, stage);
        });
      }
    }
    run([&](MetalTreeLearner* learner, Lane lane) { return learner->EncodeFinishBestFirst(enc, lane); });
    return;
  }
  run([&](MetalTreeLearner* learner, Lane lane) { return learner->EncodeSampleNodeFeatures(enc, lane, -1); });
  for (int stage = 0; stage < 4; ++stage) {
    run([&](MetalTreeLearner* learner, Lane lane) { return learner->EncodeSelectiveRootStage(enc, lane, stage); });
  }
  const uint32_t max_splits = static_cast<uint32_t>(std::max(0, first->config_->num_leaves - 1));
  for (uint32_t s = 0u; s < max_splits; ++s) {
    for (int stage = 0; stage < 8; ++stage) {
      run([&](MetalTreeLearner* learner, Lane lane) {
        return learner->EncodeSelectiveStepStage(enc, lane, s, stage);
      });
    }
  }
}

void* MetalTreeLearner::EncodeDeviceTreeCB(const std::vector<uint32_t>& active_gpu_feats,
                                           const std::vector<uint32_t>& cat_act_indices,
                                           bool complete) {
  auto lane = std::make_shared<DeviceTreeLane>();
  SetupDeviceTreeLane(active_gpu_feats, cat_act_indices, lane.get());
  unfinished_lane_ = (complete && lane->dev_cfg.best_first_splits > 0u) ? lane : nullptr;
  return CommitDeviceTree(lane.get(), complete);
}

void* MetalTreeLearner::CommitDeviceTree(DeviceTreeLane* lane, bool complete) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [metal_->slot_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = metal::NewComputeEncoder(cb, MTLDispatchTypeSerial);
    ScopedComputeEncoder enc_guard(enc);
    EncodeDeviceTrees(enc, {lane}, complete, false);
    EncodeSyncTerminal(enc);
    enc_guard.end();
    [cb commit];
    return (__bridge_retained void*)cb;
  }
}

void MetalTreeLearner::WaitAndReleaseDeviceTreeCB(void* retained_cb) {
  if (retained_cb == nullptr) return;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)retained_cb;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      Log::Fatal("Metal CompleteDeviceTree command buffer failed: %s",
                 cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
    }
    if (prof_.enabled) {
      prof_.cb_count++;
    }
  }
  if (unfinished_lane_ != nullptr) {
    const std::shared_ptr<DeviceTreeLane> lane = std::move(unfinished_lane_);
    unfinished_lane_ = nullptr;
    if (!UpdateBestFirstLevels()) {
      lane->first_level = lane->num_levels;
      lane->num_levels = std::max(std::min(MaxLevels(), best_first_levels_), lane->first_level + 1u);
      unfinished_lane_ = lane;
      WaitAndReleaseDeviceTreeCB(CommitDeviceTree(lane.get(), true));
    }
  }
}

void MetalTreeLearner::CommitCompleteDeviceTreeSplits(Tree* tree_ptr, int* out_cur_depth) {
  auto t_cm0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto* ctrl_ptr = reinterpret_cast<const metal::MetalDevTreeCtrl*>(metal_->dev_tree_ctrl.contents);
  if (ctrl_ptr->did_any_split != 0u) {
    root_implicit_iota_ = false;
    metal_->indices_ptr = (ctrl_ptr->final_parity == 0u) ? metal_->indices_a_ptr : metal_->indices_b_ptr;
  } else {
    metal_->indices_ptr = metal_->indices_a_ptr;
  }

  const uint32_t nsplits = ctrl_ptr->num_splits_recorded;
  const auto* recs = reinterpret_cast<const metal::MetalDevSplitRecord*>(metal_->dev_tree_splits.contents);
  // A leaf may have been split further than the tree keeps: then its rows are in the order of those parts.
  if (ctrl_ptr->num_leaves != nsplits + 1u) {
    indices_sorted_per_leaf_ = false;
  }
  for (uint32_t s = 0u; s < nsplits; ++s) {
    const uint32_t parent = recs[s].parent_leaf;
    leaf_count_[parent] = static_cast<data_size_t>(recs[s].left_count);
    leaf_begin_[s + 1u] = leaf_begin_[parent] + leaf_count_[parent];
    leaf_count_[s + 1u] = static_cast<data_size_t>(recs[s].right_count);
  }
  const uint32_t* cat_bs_recs =
      reinterpret_cast<const uint32_t*>(metal_->dev_tree_cat_bitsets.contents);
  const bool use_smooth = (config_->path_smooth > kEpsilon);
  const bool use_max = (config_->max_delta_step > 0.0);
  const bool use_l1 = (config_->lambda_l1 > 0.0);
  const bool use_mc = !config_->monotone_constraints.empty();
  int cur_depth = *out_cur_depth;

  for (uint32_t s = 0u; s < nsplits; ++s) {
    const auto& rec = recs[s];
    const int parent_leaf = static_cast<int>(rec.parent_leaf);
    const int inner_f = gpu_to_feat_[rec.split_gpu_feat];
    const int real_f = train_data_->RealFeatureIndex(inner_f);
    const uint32_t threshold = IsWideColumn(rec.split_gpu_feat)
                                   ? wide_columns_[rec.split_gpu_feat].threshold(rec.threshold) : rec.threshold;
    const data_size_t lcnt = static_cast<data_size_t>(rec.left_count);
    const data_size_t rcnt = static_cast<data_size_t>(rec.right_count);
    const data_size_t pcnt = lcnt + rcnt;
    const double parent_out = static_cast<double>(tree_ptr->LeafOutput(parent_leaf));
    const bool is_cat = (host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin);
    const int8_t mono_type = is_cat ? static_cast<int8_t>(0) : host_feat_metas_[inner_f].monotone_type;
    const double eff_l2 = (is_cat && host_feat_metas_[inner_f].num_bin > config_->max_cat_to_onehot)
                              ? (config_->lambda_l2 + config_->cat_l2) : config_->lambda_l2;

    const double tot_g_d = static_cast<double>(rec.tot_g) * inv_scale_g_;
    const double tot_h_d = static_cast<double>(rec.tot_h) * inv_scale_h_ + 2.0 * kEpsilon;
    const double lg_d = static_cast<double>(rec.left_g) * inv_scale_g_;
    const double lh_d = static_cast<double>(rec.left_h) * inv_scale_h_ + kEpsilon;
    const double rg_d = tot_g_d - lg_d;
    const double rh_d = tot_h_d - lh_d;

    BasicConstraint bc;
    if (use_mc && constraints_ != nullptr) {
      const auto* bce = dynamic_cast<const BasicConstraintEntry*>(constraints_->Get(parent_leaf));
      if (bce != nullptr) {
        bc = static_cast<BasicConstraint>(*bce);
      }
    }

    double left_out = 0.0, right_out = 0.0;
    if (use_mc) {
      if (use_smooth) {
        left_out = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, true>(
            lg_d, lh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
            bc, config_->path_smooth, lcnt, parent_out);
        right_out = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, true>(
            rg_d, rh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
            bc, config_->path_smooth, rcnt, parent_out);
      } else {
        left_out = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
            lg_d, lh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
            bc, config_->path_smooth, lcnt, parent_out);
        right_out = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
            rg_d, rh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
            bc, config_->path_smooth, rcnt, parent_out);
      }
      if ((mono_type > 0 && left_out > right_out) || (mono_type < 0 && left_out < right_out)) {
        const double mid = std::min(std::max(0.5 * (left_out + right_out), bc.min), bc.max);
        left_out = mid;
        right_out = mid;
      }
    } else if (use_smooth) {
      left_out = FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, true>(
          lg_d, lh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
          BasicConstraint(), config_->path_smooth, lcnt, parent_out);
      right_out = FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, true>(
          rg_d, rh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
          BasicConstraint(), config_->path_smooth, rcnt, parent_out);
    } else {
      left_out = FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, false>(
          lg_d, lh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
          BasicConstraint(), config_->path_smooth, lcnt, parent_out);
      right_out = FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, false>(
          rg_d, rh_d, config_->lambda_l1, eff_l2, config_->max_delta_step,
          BasicConstraint(), config_->path_smooth, rcnt, parent_out);
    }

    auto leaf_gain_exact = [&](double sg, double sh, double l2_val, data_size_t cnt) {
      if (!use_max && !use_smooth) {
        return use_l1
            ? SplitGainMath::LeafGain<true, false, false>(
                  sg, sh, config_->lambda_l1, l2_val, 0.0, 0.0, cnt, parent_out)
            : SplitGainMath::LeafGain<false, false, false>(
                  sg, sh, 0.0, l2_val, 0.0, 0.0, cnt, parent_out);
      } else if (use_smooth) {
        return use_l1
            ? SplitGainMath::LeafGain<true, true, true>(
                  sg, sh, config_->lambda_l1, l2_val, config_->max_delta_step,
                  config_->path_smooth, cnt, parent_out)
            : SplitGainMath::LeafGain<false, true, true>(
                  sg, sh, 0.0, l2_val, config_->max_delta_step,
                  config_->path_smooth, cnt, parent_out);
      } else {
        return use_l1
            ? SplitGainMath::LeafGain<true, true, false>(
                  sg, sh, config_->lambda_l1, l2_val, config_->max_delta_step,
                  0.0, cnt, parent_out)
            : SplitGainMath::LeafGain<false, true, false>(
                  sg, sh, 0.0, l2_val, config_->max_delta_step,
                  0.0, cnt, parent_out);
      }
    };
    const double par_gain = (is_cat && use_smooth)
        ? (use_l1
              ? SplitGainMath::LeafGainGivenOutput<true>(tot_g_d, tot_h_d, config_->lambda_l1, config_->lambda_l2, parent_out)
              : SplitGainMath::LeafGainGivenOutput<false>(tot_g_d, tot_h_d, 0.0, config_->lambda_l2, parent_out))
        : leaf_gain_exact(tot_g_d, tot_h_d, config_->lambda_l2, pcnt);
    const double spl_gain = use_mc
        ? ((use_l1
                ? SplitGainMath::LeafGainGivenOutput<true>(lg_d, lh_d, config_->lambda_l1, eff_l2, left_out)
                : SplitGainMath::LeafGainGivenOutput<false>(lg_d, lh_d, 0.0, eff_l2, left_out)) +
           (use_l1
                ? SplitGainMath::LeafGainGivenOutput<true>(rg_d, rh_d, config_->lambda_l1, eff_l2, right_out)
                : SplitGainMath::LeafGainGivenOutput<false>(rg_d, rh_d, 0.0, eff_l2, right_out)))
        : (leaf_gain_exact(lg_d, lh_d, eff_l2, lcnt) +
           leaf_gain_exact(rg_d, rh_d, eff_l2, rcnt));
    double split_gain = (spl_gain - par_gain - config_->min_gain_to_split) *
                        host_feat_metas_[inner_f].penalty;
    if (use_mc && mono_type != 0 && constraints_ != nullptr) {
      split_gain *= constraints_->ComputeMonotoneSplitGainPenalty(
          parent_leaf, config_->monotone_penalty);
    }

    const int next_leaf_id = tree_ptr->NextLeafId();
    if (use_mc && constraints_ != nullptr) {
      constraints_->BeforeSplit(parent_leaf, next_leaf_id, mono_type);
    }

    int actual_right = -1;
    if (!is_cat) {
      actual_right = tree_ptr->Split(
          parent_leaf, inner_f, real_f, threshold,
          train_data_->RealThreshold(inner_f, threshold),
          left_out, right_out, lcnt, rcnt,
          lh_d - kEpsilon, rh_d - kEpsilon,
          static_cast<float>(split_gain + config_->min_gain_to_split),
          train_data_->FeatureBinMapper(inner_f)->missing_type(),
          rec.default_left != 0u);
    } else {
      const uint32_t* bs = cat_bs_recs + static_cast<size_t>(s) * 8ULL;
      std::vector<uint32_t> bins_inner;
      std::vector<int> cats_real;
      const int nb = host_feat_metas_[inner_f].num_bin;
      for (int w = 0; w < 8; ++w) {
        uint32_t word = bs[w];
        while (word != 0u) {
          int bit = __builtin_ctz(word);
          uint32_t b = static_cast<uint32_t>(w * 32 + bit);
          if (static_cast<int>(b) < nb) {
            bins_inner.push_back(b);
            cats_real.push_back(static_cast<int>(train_data_->RealThreshold(inner_f, b)));
          }
          word &= (word - 1u);
        }
      }
      std::vector<uint32_t> cat_bitset_inner =
          Common::ConstructBitset(bins_inner.data(), static_cast<int>(bins_inner.size()));
      std::vector<uint32_t> cat_bitset =
          Common::ConstructBitset(cats_real.data(), static_cast<int>(cats_real.size()));
      actual_right = tree_ptr->SplitCategorical(
          parent_leaf, inner_f, real_f,
          cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
          cat_bitset.data(), static_cast<int>(cat_bitset.size()),
          left_out, right_out, lcnt, rcnt,
          lh_d - kEpsilon, rh_d - kEpsilon,
          static_cast<float>(split_gain + config_->min_gain_to_split),
          train_data_->FeatureBinMapper(inner_f)->missing_type());
    }
    if (use_mc && constraints_ != nullptr) {
      SplitInfo dummy_si;
      constraints_->Update(!is_cat, parent_leaf, actual_right, mono_type,
                           right_out, left_out, inner_f, dummy_si, best_split_per_leaf_);
    }
    cur_depth = std::max(cur_depth, tree_ptr->leaf_depth(parent_leaf));
  }
  *out_cur_depth = cur_depth;
  if (prof_.enabled) {
    prof_.tree_commit_us += ElapsedUs(t_cm0);
  }
}

void MetalTreeLearner::RunCompleteDeviceTree(
    Tree* tree_ptr,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<uint32_t>& cat_act_indices,
    int* out_cur_depth) {
  auto t_gpu0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  void* retained_cb = EncodeDeviceTreeCB(active_gpu_feats, cat_act_indices, true);
  WaitAndReleaseDeviceTreeCB(retained_cb);
  if (prof_.enabled) {
    prof_.gpu_cb_us += ElapsedUs(t_gpu0);
  }
  CommitCompleteDeviceTreeSplits(tree_ptr, out_cur_depth);
}

void MetalTreeLearner::RunSelectiveDeviceTree(
    Tree* tree_ptr,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<uint32_t>& cat_act_indices,
    int* out_cur_depth) {
  auto t_gpu0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  void* retained_cb = EncodeDeviceTreeCB(active_gpu_feats, cat_act_indices, false);
  WaitAndReleaseDeviceTreeCB(retained_cb);
  if (prof_.enabled) {
    prof_.gpu_cb_us += ElapsedUs(t_gpu0);
  }
  CommitCompleteDeviceTreeSplits(tree_ptr, out_cur_depth);
}

void MetalTreeLearner::RunCpuHistAndSub(
    int smaller_leaf, int parent_slot, bool do_subtract,
    const std::vector<uint32_t>& active_gpu_feats) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  if (num_active == 0) return;
  const data_size_t begin = leaf_begin_[smaller_leaf];
  const data_size_t cnt = leaf_count_[smaller_leaf];
  const int small_slot = leaf_states_[smaller_leaf].hist_slot;
  const data_size_t* idx = metal_->indices_ptr + begin;
  const int32_t* gh = metal_->gh_a_ptr;
  const uint32_t* pk = metal_->packed_a_ptr;
  const bool up16 = use_packed16_;
  const bool dense_hist = (hist_feat_stride_ == num_active);

  const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
  uint64_t est_work = 0ULL;
  if (has_sparse_cols_) {
    const uint64_t bsearch_cap = static_cast<uint64_t>(cnt) * 16ULL;
    for (uint32_t a = 0; a < num_active; ++a) {
      const uint32_t g = active_gpu_feats[a];
      if (g >= num_dense_gpu_features_ && g < sparse_end) {
        est_work += std::min<uint64_t>(sparse_col_nnz_[g - num_dense_gpu_features_], bsearch_cap);
      } else {
        est_work += static_cast<uint64_t>(cnt);
      }
    }
  } else {
    est_work = static_cast<uint64_t>(cnt) * num_active;
  }

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1) if (est_work >= 16384ULL)
  for (uint32_t a = 0; a < num_active; ++a) {
    const uint32_t g = active_gpu_feats[a];
    const uint32_t hist_f = dense_hist ? a : g;
    const int nb = host_feat_metas_[gpu_to_feat_[g]].num_bin;

    if (use_i32_hist_) {
      int32_t* sg = metal_->hist_g32_ptr + (static_cast<size_t>(small_slot) * hist_feat_stride_ + hist_f) * 256ULL;
      int32_t* sh = metal_->hist_h32_ptr + (static_cast<size_t>(small_slot) * hist_feat_stride_ + hist_f) * 256ULL;
      std::memset(sg, 0, static_cast<size_t>(nb) * sizeof(int32_t));
      std::memset(sh, 0, static_cast<size_t>(nb) * sizeof(int32_t));
      if (has_subbyte_cols_ && g >= sparse_end) {
        const auto& cm = metal_->subbyte_col_meta_ptr[g - sparse_end];
        const uint8_t* col_ptr = metal_->subbyte_data_ptr + cm.byte_offset;
        int32_t rg[4] = {0, 0, 0, 0};
        int32_t rh[4] = {0, 0, 0, 0};
        if (cm.bit_type == 1u) {
          if (up16) {
            for (data_size_t i = 0; i < cnt; ++i) {
              const data_size_t r = idx[i];
              const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 3]) >> (r & 7)) & 1u;
              const uint32_t p = pk[r];
              const int32_t gv = static_cast<int16_t>(p & 0xFFFFu);
              const int32_t hv = is_constant_hessian_ ? 1 : (static_cast<int32_t>(p - static_cast<uint32_t>(gv)) >> 16);
              rg[raw] += gv;
              rh[raw] += hv;
            }
          } else {
            for (data_size_t i = 0; i < cnt; ++i) {
              const data_size_t r = idx[i];
              const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 3]) >> (r & 7)) & 1u;
              rg[raw] += gh[2 * r];
              rh[raw] += is_constant_hessian_ ? 1 : gh[2 * r + 1];
            }
          }
          for (uint32_t k = 0; k < 2u; ++k) {
            sg[cm.raw_to_bin[k]] += rg[k];
            sh[cm.raw_to_bin[k]] += rh[k];
          }
        } else {
          if (up16) {
            for (data_size_t i = 0; i < cnt; ++i) {
              const data_size_t r = idx[i];
              const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 2]) >> ((r & 3) << 1)) & 3u;
              const uint32_t p = pk[r];
              const int32_t gv = static_cast<int16_t>(p & 0xFFFFu);
              const int32_t hv = is_constant_hessian_ ? 1 : (static_cast<int32_t>(p - static_cast<uint32_t>(gv)) >> 16);
              rg[raw] += gv;
              rh[raw] += hv;
            }
          } else {
            for (data_size_t i = 0; i < cnt; ++i) {
              const data_size_t r = idx[i];
              const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 2]) >> ((r & 3) << 1)) & 3u;
              rg[raw] += gh[2 * r];
              rh[raw] += is_constant_hessian_ ? 1 : gh[2 * r + 1];
            }
          }
          for (uint32_t k = 0; k < 4u; ++k) {
            sg[cm.raw_to_bin[k]] += rg[k];
            sh[cm.raw_to_bin[k]] += rh[k];
          }
        }
      } else if (has_sparse_cols_ && g >= num_dense_gpu_features_ && g < sparse_end) {
        const auto& cm = metal_->sparse_col_meta_ptr[g - num_dense_gpu_features_];
        const uint32_t* srows = metal_->sparse_rows_ptr;
        const uint8_t* sbins = metal_->sparse_bins_ptr;
        const int32_t* rlid = metal_->row_leaf_id_ptr;
        const uint32_t col_nnz = cm.end - cm.begin;
        int64_t nondef_g = 0;
        int64_t nondef_h = 0;
        if (static_cast<uint64_t>(cnt) * 16ULL < static_cast<uint64_t>(col_nnz)) {
          const uint32_t* sr_begin = srows + cm.begin;
          const uint32_t* sr_end = srows + cm.end;
          for (data_size_t i = 0; i < cnt; ++i) {
            const uint32_t r = static_cast<uint32_t>(idx[i]);
            const uint32_t* it = std::lower_bound(sr_begin, sr_end, r);
            if (it != sr_end && *it == r) {
              const uint32_t p = cm.begin + static_cast<uint32_t>(it - sr_begin);
              const uint8_t b = sbins[p];
              const int32_t gv = gh[2 * r];
              const int32_t hv = is_constant_hessian_ ? 1 : gh[2 * r + 1];
              sg[b] += gv;
              sh[b] += hv;
              nondef_g += static_cast<int64_t>(gv);
              nondef_h += static_cast<int64_t>(hv);
            }
          }
        } else {
          for (uint32_t p = cm.begin; p < cm.end; ++p) {
            const uint32_t r = srows[p];
            if (rlid[r] == smaller_leaf) {
              const uint8_t b = sbins[p];
              const int32_t gv = gh[2 * r];
              const int32_t hv = is_constant_hessian_ ? 1 : gh[2 * r + 1];
              sg[b] += gv;
              sh[b] += hv;
              nondef_g += static_cast<int64_t>(gv);
              nondef_h += static_cast<int64_t>(hv);
            }
          }
        }
        sg[cm.omitted_bin] = static_cast<int32_t>(leaf_states_[smaller_leaf].sum_grad_q - nondef_g);
        sh[cm.omitted_bin] = static_cast<int32_t>(leaf_states_[smaller_leaf].sum_hess_q - nondef_h);
      } else if (has_col_bins_) {
        const uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
        if (up16) {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint8_t b = col[r];
            const uint32_t p = pk[r];
            const int32_t gv = static_cast<int16_t>(p & 0xFFFFu);
            const int32_t hv = static_cast<int32_t>(p - static_cast<uint32_t>(gv)) >> 16;
            sg[b] += gv;
            sh[b] += hv;
          }
        } else {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint8_t b = col[r];
            sg[b] += gh[2 * r];
            sh[b] += gh[2 * r + 1];
          }
        }
      } else {
        const uint8_t* tb = metal_->tiled_bins_ptr;
        const size_t sfg = static_cast<size_t>(g >> 3) * n_pad_;
        const uint32_t sdf = g & 7u;
        if (up16) {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint8_t b = tb[(sfg + static_cast<size_t>(r)) * 8ULL + sdf];
            const uint32_t p = pk[r];
            const int32_t gv = static_cast<int16_t>(p & 0xFFFFu);
            const int32_t hv = static_cast<int32_t>(p - static_cast<uint32_t>(gv)) >> 16;
            sg[b] += gv;
            sh[b] += hv;
          }
        } else {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint8_t b = tb[(sfg + static_cast<size_t>(r)) * 8ULL + sdf];
            sg[b] += gh[2 * r];
            sh[b] += gh[2 * r + 1];
          }
        }
      }
      if (do_subtract) {
        int32_t* pg = metal_->hist_g32_ptr + (static_cast<size_t>(parent_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        int32_t* ph = metal_->hist_h32_ptr + (static_cast<size_t>(parent_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        for (int b = 0; b < nb; ++b) {
          pg[b] -= sg[b];
          ph[b] -= sh[b];
        }
      }
    } else {
      int64_t* sg = metal_->hist_g64_ptr + (static_cast<size_t>(small_slot) * hist_feat_stride_ + hist_f) * 256ULL;
      int64_t* sh = metal_->hist_h64_ptr + (static_cast<size_t>(small_slot) * hist_feat_stride_ + hist_f) * 256ULL;
      std::memset(sg, 0, static_cast<size_t>(nb) * sizeof(int64_t));
      std::memset(sh, 0, static_cast<size_t>(nb) * sizeof(int64_t));
      if (has_subbyte_cols_ && g >= sparse_end) {
        const auto& cm = metal_->subbyte_col_meta_ptr[g - sparse_end];
        const uint8_t* col_ptr = metal_->subbyte_data_ptr + cm.byte_offset;
        int64_t rg[4] = {0, 0, 0, 0};
        int64_t rh[4] = {0, 0, 0, 0};
        if (cm.bit_type == 1u) {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 3]) >> (r & 7)) & 1u;
            rg[raw] += static_cast<int64_t>(gh[2 * r]);
            rh[raw] += is_constant_hessian_ ? 1 : static_cast<int64_t>(gh[2 * r + 1]);
          }
          for (uint32_t k = 0; k < 2u; ++k) {
            sg[cm.raw_to_bin[k]] += rg[k];
            sh[cm.raw_to_bin[k]] += rh[k];
          }
        } else {
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t r = idx[i];
            const uint32_t raw = (static_cast<uint32_t>(col_ptr[r >> 2]) >> ((r & 3) << 1)) & 3u;
            rg[raw] += static_cast<int64_t>(gh[2 * r]);
            rh[raw] += is_constant_hessian_ ? 1 : static_cast<int64_t>(gh[2 * r + 1]);
          }
          for (uint32_t k = 0; k < 4u; ++k) {
            sg[cm.raw_to_bin[k]] += rg[k];
            sh[cm.raw_to_bin[k]] += rh[k];
          }
        }
      } else if (has_sparse_cols_ && g >= num_dense_gpu_features_ && g < sparse_end) {
        const auto& cm = metal_->sparse_col_meta_ptr[g - num_dense_gpu_features_];
        const uint32_t* srows = metal_->sparse_rows_ptr;
        const uint8_t* sbins = metal_->sparse_bins_ptr;
        const int32_t* rlid = metal_->row_leaf_id_ptr;
        const uint32_t col_nnz = cm.end - cm.begin;
        int64_t nondef_g = 0;
        int64_t nondef_h = 0;
        if (static_cast<uint64_t>(cnt) * 16ULL < static_cast<uint64_t>(col_nnz)) {
          const uint32_t* sr_begin = srows + cm.begin;
          const uint32_t* sr_end = srows + cm.end;
          for (data_size_t i = 0; i < cnt; ++i) {
            const uint32_t r = static_cast<uint32_t>(idx[i]);
            const uint32_t* it = std::lower_bound(sr_begin, sr_end, r);
            if (it != sr_end && *it == r) {
              const uint32_t p = cm.begin + static_cast<uint32_t>(it - sr_begin);
              const uint8_t b = sbins[p];
              const int64_t gv = static_cast<int64_t>(gh[2 * r]);
              const int64_t hv = is_constant_hessian_ ? 1 : static_cast<int64_t>(gh[2 * r + 1]);
              sg[b] += gv;
              sh[b] += hv;
              nondef_g += gv;
              nondef_h += hv;
            }
          }
        } else {
          for (uint32_t p = cm.begin; p < cm.end; ++p) {
            const uint32_t r = srows[p];
            if (rlid[r] == smaller_leaf) {
              const uint8_t b = sbins[p];
              const int64_t gv = static_cast<int64_t>(gh[2 * r]);
              const int64_t hv = is_constant_hessian_ ? 1 : static_cast<int64_t>(gh[2 * r + 1]);
              sg[b] += gv;
              sh[b] += hv;
              nondef_g += gv;
              nondef_h += hv;
            }
          }
        }
        sg[cm.omitted_bin] = leaf_states_[smaller_leaf].sum_grad_q - nondef_g;
        sh[cm.omitted_bin] = leaf_states_[smaller_leaf].sum_hess_q - nondef_h;
      } else if (has_col_bins_) {
        const uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t r = idx[i];
          const uint8_t b = col[r];
          sg[b] += gh[2 * r];
          sh[b] += gh[2 * r + 1];
        }
      } else {
        const uint8_t* tb = metal_->tiled_bins_ptr;
        const size_t sfg = static_cast<size_t>(g >> 3) * n_pad_;
        const uint32_t sdf = g & 7u;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t r = idx[i];
          const uint8_t b = tb[(sfg + static_cast<size_t>(r)) * 8ULL + sdf];
          sg[b] += gh[2 * r];
          sh[b] += gh[2 * r + 1];
        }
      }
      if (do_subtract) {
        int64_t* pg = metal_->hist_g64_ptr + (static_cast<size_t>(parent_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        int64_t* ph = metal_->hist_h64_ptr + (static_cast<size_t>(parent_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        for (int b = 0; b < nb; ++b) {
          pg[b] -= sg[b];
          ph[b] -= sh[b];
        }
      }
    }
  }
  if (prof_.enabled) {
    prof_.cpu_small_hist_us += ElapsedUs(t0);
  }
}

void MetalTreeLearner::EvaluateCpuAndReduceSplits(
    const std::vector<int>& eval_leaves,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<int>& active_wide_feats,
    const Tree* tree,
    bool gpu_split_valid,
    bool gpu_cat_split_valid,
    bool gpu_argmax_valid) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const bool use_mc = !config_->monotone_constraints.empty();
  const bool use_mc_advanced = use_mc && (config_->monotone_constraints_method == std::string("advanced"));
  const bool use_mc_scalar = use_mc && !use_mc_advanced;
  const bool use_extra = config_->extra_trees;
  const bool use_cegb = (cegb_ != nullptr);
  const bool force_cpu_all_num = (use_mc_advanced || use_cegb);
  const uint32_t num_active_gpu = static_cast<uint32_t>(active_gpu_feats.size());
  const bool dense_hist = (hist_feat_stride_ == num_active_gpu);
  const size_t Ke = eval_leaves.size();

  uint32_t num_active_cat = 0u;
  std::vector<uint32_t> cpu_eval_gpu_indices;
  cpu_eval_gpu_indices.reserve(num_active_gpu);
  for (uint32_t a = 0; a < num_active_gpu; ++a) {
    int inner_f = gpu_to_feat_[active_gpu_feats[a]];
    const bool is_cat = (host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin);
    if (is_cat) num_active_cat++;
    if (force_cpu_all_num || !gpu_split_valid || (is_cat && !gpu_cat_split_valid)) {
      cpu_eval_gpu_indices.push_back(a);
    }
  }

  std::vector<SplitInfo> leaf_bests(Ke);
  for (auto& b : leaf_bests) b.ResetAll();
  std::vector<size_t> valid_lis;
  valid_lis.reserve(Ke);
  std::vector<std::vector<int8_t>> node_used_scratches(Ke);
  std::vector<const std::vector<int8_t>*> node_used_ptrs(Ke, nullptr);

  for (size_t li = 0; li < Ke; ++li) {
    const int leaf = eval_leaves[li];
    const auto& lst = leaf_states_[leaf];
    const data_size_t leaf_cnt = leaf_count_[leaf];
    best_split_per_leaf_[leaf].Reset();

    if ((config_->max_depth > 0 && lst.depth >= config_->max_depth) ||
        leaf_cnt < 2 * config_->min_data_in_leaf) {
      continue;
    }

    valid_lis.push_back(li);
    node_used_ptrs[li] = &col_sampler_.GetByNode(tree, leaf, &node_used_scratches[li]);
    const std::vector<int8_t>& node_used = *node_used_ptrs[li];
    SplitInfo& best = leaf_bests[li];

    // 1. Reduce GPU numerical split results
    if (gpu_split_valid && !force_cpu_all_num && num_active_gpu > 0u) {
      bool have_win = false;
      uint32_t win_g = 0;
      uint32_t win_bf = 0;
      uint32_t win_lcnt = 0;
      int64_t win_lg = 0, win_lh = 0, win_tg = 0, win_th = 0;

      if (gpu_argmax_valid && metal_->best_leaf_out_ptr != nullptr) {
        const metal::MetalBestLeafOut& blo = metal_->best_leaf_out_ptr[li];
        if ((blo.bin_and_flag & (1u << 17)) != 0u) {
          double gval = static_cast<double>(blo.gain_hi) + static_cast<double>(blo.gain_lo);
          if (!std::isnan(gval) && gval > 0.0) {
            have_win = true;
            win_g = blo.best_feat;
            win_bf = blo.bin_and_flag;
            win_lcnt = blo.left_count;
            win_lg = blo.left_g;
            win_lh = blo.left_h;
            win_tg = blo.tot_g;
            win_th = blo.tot_h;
          }
        }
      } else if (metal_->split_out_ptr != nullptr) {
        const metal::MetalSplitOut* row_out =
            metal_->split_out_ptr + li * static_cast<size_t>(num_active_gpu);
        double best_gain = kMinScore;
        int best_real_f = INT32_MAX;
        for (uint32_t a = 0; a < num_active_gpu; ++a) {
          const metal::MetalSplitOut& so = row_out[a];
          if ((so.bin_and_flag & (1u << 17)) == 0u) continue;
          uint32_t g = active_gpu_feats[a];
          int inner_f = gpu_to_feat_[g];
          if (!gpu_cat_split_valid && host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin) continue;
          if (!node_used[inner_f]) {
            if (cegb_ != nullptr) {
              SplitInfo empty_split;
              cegb_->CacheSplitForLeaf(inner_f, leaf, empty_split, false);
            }
            continue;
          }
          double cand_gain = static_cast<double>(so.gain_hi) + static_cast<double>(so.gain_lo);
          if (std::isnan(cand_gain) || cand_gain <= 0.0) continue;
          int real_f = train_data_->RealFeatureIndex(inner_f);
          if (cand_gain > best_gain || (cand_gain == best_gain && real_f < best_real_f)) {
            best_gain = cand_gain;
            have_win = true;
            win_g = g;
            win_bf = so.bin_and_flag;
            win_lcnt = so.left_count;
            win_lg = so.left_g;
            win_lh = so.left_h;
            win_tg = so.tot_g;
            win_th = so.tot_h;
            best_real_f = real_f;
          }
        }
      }

      if (have_win) {
        int inner_f = gpu_to_feat_[win_g];
        const bool is_cat = (host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin);
        const int8_t mono_type = is_cat ? static_cast<int8_t>(0) : host_feat_metas_[inner_f].monotone_type;
        const double eff_l2 = (is_cat && host_feat_metas_[inner_f].num_bin > config_->max_cat_to_onehot)
                                  ? (config_->lambda_l2 + config_->cat_l2) : config_->lambda_l2;
        const double tot_g_d = static_cast<double>(win_tg) * inv_scale_g_;
        const double tot_h_d = static_cast<double>(win_th) * inv_scale_h_ + 2.0 * kEpsilon;
        const double lg_d = static_cast<double>(win_lg) * inv_scale_g_;
        const double lh_d = static_cast<double>(win_lh) * inv_scale_h_ + kEpsilon;
        const double rg_d = tot_g_d - lg_d;
        const double rh_d = tot_h_d - lh_d;
        const data_size_t lcnt = static_cast<data_size_t>(win_lcnt);
        const data_size_t rcnt = leaf_cnt - lcnt;

        best.feature = train_data_->RealFeatureIndex(inner_f);
        best.monotone_type = mono_type;
        if (!is_cat) {
          best.threshold = win_bf & 0xFFFFu;
          best.default_left = ((win_bf >> 16) & 1u) != 0u;
          best.num_cat_threshold = 0;
        } else {
          best.threshold = 0u;
          best.default_left = false;
          const uint32_t cat_idx = win_bf & 0xFFFFu;
          const uint32_t* bs = metal_->split_cat_bitsets_ptr +
                               (li * static_cast<size_t>(num_active_cat) + cat_idx) * 8ULL;
          const int nb = host_feat_metas_[inner_f].num_bin;
          best.cat_threshold.clear();
          for (int w = 0; w < 8; ++w) {
            uint32_t word = bs[w];
            while (word != 0u) {
              int bit = __builtin_ctz(word);
              uint32_t b = static_cast<uint32_t>(w * 32 + bit);
              if (static_cast<int>(b) < nb) {
                best.cat_threshold.push_back(b);
              }
              word &= (word - 1u);
            }
          }
          best.num_cat_threshold = static_cast<int>(best.cat_threshold.size());
        }
        best.left_count = lcnt;
        best.right_count = rcnt;
        best.left_sum_gradient = lg_d;
        best.left_sum_hessian = lh_d - kEpsilon;
        best.right_sum_gradient = rg_d;
        best.right_sum_hessian = rh_d - kEpsilon;

        BasicConstraint bc;
        if (use_mc_scalar && constraints_ != nullptr) {
          const auto* bce = dynamic_cast<const BasicConstraintEntry*>(constraints_->Get(leaf));
          if (bce != nullptr) {
            bc = static_cast<BasicConstraint>(*bce);
          }
        }

        const bool use_smooth = (config_->path_smooth > kEpsilon);
        auto calc_out = [&](double sg, double sh, data_size_t cnt) {
          if (use_mc_scalar) {
            if (use_smooth) {
              return FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, true>(
                  sg, sh, config_->lambda_l1, eff_l2, config_->max_delta_step,
                  bc, config_->path_smooth, cnt, lst.parent_output);
            } else {
              return FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
                  sg, sh, config_->lambda_l1, eff_l2, config_->max_delta_step,
                  bc, config_->path_smooth, cnt, lst.parent_output);
            }
          } else if (use_smooth) {
            return FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, true>(
                sg, sh, config_->lambda_l1, eff_l2, config_->max_delta_step,
                BasicConstraint(), config_->path_smooth, cnt, lst.parent_output);
          } else {
            return FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, false>(
                sg, sh, config_->lambda_l1, eff_l2, config_->max_delta_step,
                BasicConstraint(), config_->path_smooth, cnt, lst.parent_output);
          }
        };
        best.left_output = calc_out(lg_d, lh_d, lcnt);
        best.right_output = calc_out(rg_d, rh_d, rcnt);
        if (use_mc_scalar &&
            ((mono_type > 0 && best.left_output > best.right_output) ||
             (mono_type < 0 && best.left_output < best.right_output))) {
          const double mid = std::min(std::max(0.5 * (best.left_output + best.right_output), bc.min), bc.max);
          best.left_output = mid;
          best.right_output = mid;
        }

        auto leaf_gain_exact = [&](double sg, double sh, double l2_val, data_size_t cnt) {
          const bool use_max = (config_->max_delta_step > 0.0);
          if (!use_max && !use_smooth) {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, false, false>(
                      sg, sh, config_->lambda_l1, l2_val, 0.0, 0.0, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, false, false>(
                      sg, sh, 0.0, l2_val, 0.0, 0.0, cnt, lst.parent_output);
          } else if (use_smooth) {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, true, true>(
                      sg, sh, config_->lambda_l1, l2_val, config_->max_delta_step,
                      config_->path_smooth, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, true, true>(
                      sg, sh, 0.0, l2_val, config_->max_delta_step,
                      config_->path_smooth, cnt, lst.parent_output);
          } else {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, true, false>(
                      sg, sh, config_->lambda_l1, l2_val, config_->max_delta_step,
                      0.0, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, true, false>(
                      sg, sh, 0.0, l2_val, config_->max_delta_step,
                      0.0, cnt, lst.parent_output);
          }
        };
        double par_gain = (is_cat && use_smooth)
            ? ((config_->lambda_l1 > 0.0)
                   ? SplitGainMath::LeafGainGivenOutput<true>(tot_g_d, tot_h_d, config_->lambda_l1, config_->lambda_l2, lst.parent_output)
                   : SplitGainMath::LeafGainGivenOutput<false>(tot_g_d, tot_h_d, 0.0, config_->lambda_l2, lst.parent_output))
            : leaf_gain_exact(tot_g_d, tot_h_d, config_->lambda_l2, leaf_cnt);
        double spl_gain = use_mc_scalar
            ? (((config_->lambda_l1 > 0.0)
                    ? SplitGainMath::LeafGainGivenOutput<true>(lg_d, lh_d, config_->lambda_l1, eff_l2, best.left_output)
                    : SplitGainMath::LeafGainGivenOutput<false>(lg_d, lh_d, 0.0, eff_l2, best.left_output)) +
               ((config_->lambda_l1 > 0.0)
                    ? SplitGainMath::LeafGainGivenOutput<true>(rg_d, rh_d, config_->lambda_l1, eff_l2, best.right_output)
                    : SplitGainMath::LeafGainGivenOutput<false>(rg_d, rh_d, 0.0, eff_l2, best.right_output)))
            : (leaf_gain_exact(lg_d, lh_d, eff_l2, lcnt) +
               leaf_gain_exact(rg_d, rh_d, eff_l2, rcnt));
        const double gain_shift = par_gain + config_->min_gain_to_split;
        double net_gain = spl_gain - gain_shift;
        if (std::fabs(net_gain) <= 0x1p-42 * std::fabs(gain_shift)) {
          net_gain = 0.0;  // rounding error, as in net_split_gain() on the GPU
        }
        best.gain = net_gain * host_feat_metas_[inner_f].penalty;
        if (use_mc_scalar && mono_type != 0 && constraints_ != nullptr) {
          best.gain *= constraints_->ComputeMonotoneSplitGainPenalty(
              leaf, config_->monotone_penalty);
        }
      }
    }
  }

  // 2. CPU evaluation for categorical / extra_trees / MC / CEGB features
  const bool need_det_rand = (use_extra || config_->cat_random_search > 0);
  auto make_leaf_feat_meta = [&](int leaf_id, int inner_f) -> FeatureMetainfo {
    FeatureMetainfo m = host_feat_metas_[inner_f];
    uint64_t h = static_cast<uint64_t>(config_->extra_seed) * 0x9E3779B97F4A7C15ULL;
    h ^= tree_counter_ * 0xBF58476D1CE4E5B9ULL;
    h ^= static_cast<uint64_t>(leaf_id + 1) * 0x94D049BB133111EBULL;
    h ^= static_cast<uint64_t>(inner_f + 1) * 0xD6E8FEB86659FD93ULL;
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    m.rand = Random(static_cast<int>(h & 0x7FFFFFFFULL));
    return m;
  };
  if (!cpu_eval_gpu_indices.empty() && !valid_lis.empty()) {
    const size_t n_valid = valid_lis.size();
    const size_t n_cpu = cpu_eval_gpu_indices.size();
    const size_t total_tasks = n_valid * n_cpu;
    const bool is_stoch = (config_->quant_mode == "stochastic");

    size_t total_bins = 0;
    for (uint32_t a : cpu_eval_gpu_indices) {
      total_bins += static_cast<size_t>(host_feat_metas_[gpu_to_feat_[active_gpu_feats[a]]].num_bin);
    }
    total_bins *= n_valid;

    if (!use_mc && !use_cegb && total_tasks >= 8 && total_bins >= 8192) {
      const int nthreads = std::min<int>(std::max(1, OMP_NUM_THREADS()), static_cast<int>(total_tasks));
      #pragma omp parallel num_threads(nthreads)
      {
        hist_t local_hist[512];
        FeatureHistogram fh;
        SplitInfo scratch;
        FeatureMetainfo local_meta;
        std::vector<SplitInfo> local_bests(n_valid);
        for (auto& sb : local_bests) sb.ResetAll();

        #pragma omp for schedule(dynamic, 1)
        for (size_t t = 0; t < total_tasks; ++t) {
          const size_t vi = t / n_cpu;
          const size_t ci = t % n_cpu;
          const size_t li = valid_lis[vi];
          const int leaf = eval_leaves[li];
          const auto& lst = leaf_states_[leaf];
          const data_size_t leaf_cnt = leaf_count_[leaf];
          const std::vector<int8_t>& node_used = *node_used_ptrs[li];

          uint32_t a = cpu_eval_gpu_indices[ci];
          uint32_t g = active_gpu_feats[a];
          int inner_f = gpu_to_feat_[g];
          if (!node_used[inner_f]) {
            if (cegb_ != nullptr) {
              SplitInfo empty_split;
              cegb_->CacheSplitForLeaf(inner_f, leaf, empty_split, false);
            }
            continue;
          }
          uint32_t hist_f = dense_hist ? a : g;
          int real_f = train_data_->RealFeatureIndex(inner_f);
          int nb = host_feat_metas_[inner_f].num_bin;

          double sum_g_hist = 0.0, sum_h_hist = 0.0;
          if (use_i32_hist_) {
            const int32_t* hg = metal_->hist_g32_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            const int32_t* hh = metal_->hist_h32_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            for (int b = 0; b < nb; ++b) {
              double vg = static_cast<double>(hg[b]) * inv_scale_g_;
              double vh = static_cast<double>(hh[b]) * inv_scale_h_;
              local_hist[2 * b] = vg;
              local_hist[2 * b + 1] = vh;
              sum_g_hist += vg;
              sum_h_hist += vh;
            }
          } else {
            const int64_t* hg = metal_->hist_g64_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            const int64_t* hh = metal_->hist_h64_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            for (int b = 0; b < nb; ++b) {
              double vg = static_cast<double>(hg[b]) * inv_scale_g_;
              double vh = static_cast<double>(hh[b]) * inv_scale_h_;
              local_hist[2 * b] = vg;
              local_hist[2 * b + 1] = vh;
              sum_g_hist += vg;
              sum_h_hist += vh;
            }
          }
          if (need_det_rand) {
            local_meta = make_leaf_feat_meta(leaf, inner_f);
            fh.Init(local_hist, &local_meta);
          } else {
            fh.Init(local_hist, &host_feat_metas_[inner_f]);
          }
          scratch.ResetAll();
          double sg_use = is_stoch ? sum_g_hist : lst.sum_grad;
          double sh_use = is_stoch ? sum_h_hist : lst.sum_hess;
          if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin &&
              config_->missing_value_policy != std::string("default_direction")) {
            const uint64_t imp_tid = (missing_policy_tree_counter_ > 0) ? (missing_policy_tree_counter_ - 1) : 0ULL;
            fh.FindBestThresholdLocalImputation(sg_use, sh_use, leaf_cnt,
                                                constraints_->GetFeatureConstraint(leaf, inner_f),
                                                lst.parent_output, imp_tid, leaf, real_f, &scratch);
          } else {
            fh.FindBestThreshold(sg_use, sh_use, leaf_cnt,
                                 constraints_->GetFeatureConstraint(leaf, inner_f),
                                 lst.parent_output, &scratch);
          }
          scratch.feature = real_f;
          if (scratch > local_bests[vi]) {
            local_bests[vi] = scratch;
          }
        }
        #pragma omp critical
        {
          for (size_t vi = 0; vi < n_valid; ++vi) {
            if (local_bests[vi] > leaf_bests[valid_lis[vi]]) {
              leaf_bests[valid_lis[vi]] = local_bests[vi];
            }
          }
        }
      }
    } else {
      hist_t local_hist[512];
      FeatureHistogram fh;
      SplitInfo scratch;
      FeatureMetainfo local_meta;
      for (size_t vi = 0; vi < n_valid; ++vi) {
        const size_t li = valid_lis[vi];
        const int leaf = eval_leaves[li];
        const auto& lst = leaf_states_[leaf];
        const data_size_t leaf_cnt = leaf_count_[leaf];
        const std::vector<int8_t>& node_used = *node_used_ptrs[li];
        for (size_t ci = 0; ci < n_cpu; ++ci) {
          uint32_t a = cpu_eval_gpu_indices[ci];
          uint32_t g = active_gpu_feats[a];
          int inner_f = gpu_to_feat_[g];
          if (!node_used[inner_f]) {
            if (cegb_ != nullptr) {
              SplitInfo empty_split;
              cegb_->CacheSplitForLeaf(inner_f, leaf, empty_split, false);
            }
            continue;
          }
          uint32_t hist_f = dense_hist ? a : g;
          int real_f = train_data_->RealFeatureIndex(inner_f);
          int nb = host_feat_metas_[inner_f].num_bin;

          double sum_g_hist = 0.0, sum_h_hist = 0.0;
          if (use_i32_hist_) {
            const int32_t* hg = metal_->hist_g32_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            const int32_t* hh = metal_->hist_h32_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            for (int b = 0; b < nb; ++b) {
              double vg = static_cast<double>(hg[b]) * inv_scale_g_;
              double vh = static_cast<double>(hh[b]) * inv_scale_h_;
              local_hist[2 * b] = vg;
              local_hist[2 * b + 1] = vh;
              sum_g_hist += vg;
              sum_h_hist += vh;
            }
          } else {
            const int64_t* hg = metal_->hist_g64_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            const int64_t* hh = metal_->hist_h64_ptr +
                                (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
            for (int b = 0; b < nb; ++b) {
              double vg = static_cast<double>(hg[b]) * inv_scale_g_;
              double vh = static_cast<double>(hh[b]) * inv_scale_h_;
              local_hist[2 * b] = vg;
              local_hist[2 * b + 1] = vh;
              sum_g_hist += vg;
              sum_h_hist += vh;
            }
          }
          if (need_det_rand) {
            local_meta = make_leaf_feat_meta(leaf, inner_f);
            fh.Init(local_hist, &local_meta);
          } else {
            fh.Init(local_hist, &host_feat_metas_[inner_f]);
          }

          if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin && use_mc) {
            constraints_->RecomputeConstraintsIfNeeded(
                constraints_.get(), inner_f, ~leaf, nb, host_feat_metas_[inner_f].missing_type);
          }
          scratch.ResetAll();
          double sg_use = is_stoch ? sum_g_hist : lst.sum_grad;
          double sh_use = is_stoch ? sum_h_hist : lst.sum_hess;
          if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin &&
              config_->missing_value_policy != std::string("default_direction")) {
            const uint64_t imp_tid = (missing_policy_tree_counter_ > 0) ? (missing_policy_tree_counter_ - 1) : 0ULL;
            fh.FindBestThresholdLocalImputation(sg_use, sh_use, leaf_cnt,
                                                constraints_->GetFeatureConstraint(leaf, inner_f),
                                                lst.parent_output, imp_tid, leaf, real_f, &scratch);
          } else {
            fh.FindBestThreshold(sg_use, sh_use, leaf_cnt,
                                 constraints_->GetFeatureConstraint(leaf, inner_f),
                                 lst.parent_output, &scratch);
          }
          scratch.feature = real_f;
          if (cegb_ != nullptr) {
            scratch.gain -= cegb_->DeltaGain(inner_f, real_f, leaf, leaf_cnt);
          }
          if (scratch.monotone_type != 0) {
            scratch.gain *= constraints_->ComputeMonotoneSplitGainPenalty(
                leaf, config_->monotone_penalty);
          }
          if (cegb_ != nullptr) {
            cegb_->CacheSplitForLeaf(inner_f, leaf, scratch, true);
          }
          if (scratch > leaf_bests[li]) {
            leaf_bests[li] = scratch;
          }
        }
      }
    }
  }

  // 3. CPU fallback for wide features (> 256 bins) + commit best split per leaf
  for (size_t vi = 0; vi < valid_lis.size(); ++vi) {
    const size_t li = valid_lis[vi];
    const int leaf = eval_leaves[li];
    const auto& lst = leaf_states_[leaf];
    const data_size_t leaf_cnt = leaf_count_[leaf];
    const std::vector<int8_t>& node_used = *node_used_ptrs[li];
    SplitInfo& best = leaf_bests[li];

    if (!active_wide_feats.empty()) {
      const data_size_t begin = leaf_begin_[leaf];
      const data_size_t* idx_ptr = metal_->indices_ptr + begin;
      for (size_t wi = 0; wi < wide_feats_.size(); ++wi) {
        int inner_f = wide_feats_[wi];
        if (std::find(active_wide_feats.begin(), active_wide_feats.end(), inner_f) ==
            active_wide_feats.end()) {
          continue;
        }
        int nb = host_feat_metas_[inner_f].num_bin;
        std::vector<hist_t> wide_hist(static_cast<size_t>(nb) * 2, 0.0);
        const uint32_t* wcol = wide_cols_[wi].data();
        if (root_implicit_iota_ && leaf == 0) {
          for (data_size_t i = 0; i < leaf_cnt; ++i) {
            uint32_t b = wcol[i];
            wide_hist[2 * b] += gradients_[i];
            wide_hist[2 * b + 1] += hessians_[i];
          }
        } else {
          for (data_size_t i = 0; i < leaf_cnt; ++i) {
            data_size_t r = idx_ptr[i];
            uint32_t b = wcol[r];
            wide_hist[2 * b] += gradients_[r];
            wide_hist[2 * b + 1] += hessians_[r];
          }
        }
        FeatureHistogram fh;
        FeatureMetainfo wide_meta;
        if (need_det_rand) {
          wide_meta = make_leaf_feat_meta(leaf, inner_f);
          fh.Init(wide_hist.data(), &wide_meta);
        } else {
          fh.Init(wide_hist.data(), &host_feat_metas_[inner_f]);
        }
        if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin && use_mc) {
          constraints_->RecomputeConstraintsIfNeeded(
              constraints_.get(), inner_f, ~leaf, nb, host_feat_metas_[inner_f].missing_type);
        }
        SplitInfo scratch;
        scratch.ResetAll();
        const int real_f_wide = train_data_->RealFeatureIndex(inner_f);
        if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin &&
            config_->missing_value_policy != std::string("default_direction")) {
          const uint64_t imp_tid = (missing_policy_tree_counter_ > 0) ? (missing_policy_tree_counter_ - 1) : 0ULL;
          fh.FindBestThresholdLocalImputation(lst.sum_grad, lst.sum_hess, leaf_cnt,
                                              constraints_->GetFeatureConstraint(leaf, inner_f),
                                              lst.parent_output, imp_tid, leaf, real_f_wide, &scratch);
        } else {
          fh.FindBestThreshold(lst.sum_grad, lst.sum_hess, leaf_cnt,
                               constraints_->GetFeatureConstraint(leaf, inner_f),
                               lst.parent_output, &scratch);
        }
        scratch.feature = real_f_wide;
        if (cegb_ != nullptr) {
          scratch.gain -= cegb_->DeltaGain(inner_f, scratch.feature, leaf, leaf_cnt);
        }
        if (scratch.monotone_type != 0) {
          scratch.gain *= constraints_->ComputeMonotoneSplitGainPenalty(
              leaf, config_->monotone_penalty);
        }
        if (cegb_ != nullptr) {
          cegb_->CacheSplitForLeaf(inner_f, leaf, scratch, node_used[inner_f] != 0);
        }
        if (scratch > best && node_used[inner_f]) {
          best = scratch;
        }
      }
    }

    best_split_per_leaf_[leaf] = best;
  }
  if (prof_.enabled) {
    prof_.cpu_split_reduce_us += ElapsedUs(t0);
  }
}

bool MetalTreeLearner::PartitionLeaf(int leaf, int inner_feat, uint32_t threshold,
                                     const std::vector<uint32_t>& cat_bitset_inner,
                                     bool is_numerical, bool default_left,
                                     int right_leaf, data_size_t* out_left_cnt,
                                     data_size_t* out_right_cnt) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const data_size_t begin = leaf_begin_[leaf];
  const data_size_t cnt = leaf_count_[leaf];
  data_size_t* idx = metal_->indices_ptr + begin;
  data_size_t left_cnt = 0;

  if (root_implicit_iota_ && leaf == 0) {
    // Track whether ParallelOmpPartitionImplicitRoot keeps sorted order (only parallel path is sorted;
    // small single-thread path places right indices in reverse order).
    if (std::max(1, OMP_NUM_THREADS()) <= 1 || cnt < 16384) {
      indices_sorted_per_leaf_ = false;
    }
  } else if (std::max(1, OMP_NUM_THREADS()) <= 1 || cnt < 32768) {
    indices_sorted_per_leaf_ = false;
  }

  const int32_t g = feat_to_gpu_[inner_feat];
  if (g >= 0) {
    uint8_t lut[256];
    BuildGoLeftLUT(train_data_->FeatureBinMapper(inner_feat), threshold,
                   cat_bitset_inner, is_numerical, default_left, lut);
    const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
    if (has_subbyte_cols_ && static_cast<uint32_t>(g) >= sparse_end) {
      const auto& cm = metal_->subbyte_col_meta_ptr[static_cast<uint32_t>(g) - sparse_end];
      const uint8_t* col_ptr = metal_->subbyte_data_ptr + cm.byte_offset;
      uint8_t sb_go[4] = {
          lut[cm.raw_to_bin[0]], lut[cm.raw_to_bin[1]],
          lut[cm.raw_to_bin[2]], lut[cm.raw_to_bin[3]]};
      if (cm.bit_type == 1u) {
        if (root_implicit_iota_ && leaf == 0) {
          left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, [&](data_size_t row) {
            return sb_go[(static_cast<uint32_t>(col_ptr[row >> 3]) >> (row & 7)) & 1u] != 0u;
          });
          root_implicit_iota_ = false;
        } else {
          left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
            return sb_go[(static_cast<uint32_t>(col_ptr[row >> 3]) >> (row & 7)) & 1u] != 0u;
          });
        }
      } else {
        if (root_implicit_iota_ && leaf == 0) {
          left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, [&](data_size_t row) {
            return sb_go[(static_cast<uint32_t>(col_ptr[row >> 2]) >> ((row & 3) << 1)) & 3u] != 0u;
          });
          root_implicit_iota_ = false;
        } else {
          left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
            return sb_go[(static_cast<uint32_t>(col_ptr[row >> 2]) >> ((row & 3) << 1)) & 3u] != 0u;
          });
        }
      }
    } else if (has_sparse_cols_ && static_cast<uint32_t>(g) >= num_dense_gpu_features_ &&
               static_cast<uint32_t>(g) < sparse_end) {
      const auto& cm = metal_->sparse_col_meta_ptr[static_cast<uint32_t>(g) - num_dense_gpu_features_];
      const uint32_t* srows = metal_->sparse_rows_ptr;
      const uint8_t* sbins = metal_->sparse_bins_ptr;
      const uint8_t def_go = lut[cm.omitted_bin];
      uint8_t* flip = sparse_flip_mask_.data();
      for (uint32_t p = cm.begin; p < cm.end; ++p) {
        if (lut[sbins[p]] != def_go) {
          flip[srows[p]] = 1u;
        }
      }
      if (root_implicit_iota_ && leaf == 0) {
        left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, [&](data_size_t row) {
          return (flip[row] ^ def_go) != 0u;
        });
        root_implicit_iota_ = false;
      } else {
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          return (flip[row] ^ def_go) != 0u;
        });
      }
      for (uint32_t p = cm.begin; p < cm.end; ++p) {
        flip[srows[p]] = 0u;
      }
    } else if (has_col_bins_) {
      const uint8_t* bins_col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
      if (root_implicit_iota_ && leaf == 0) {
        left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, [&](data_size_t row) {
          return lut[bins_col[row]] != 0u;
        });
        root_implicit_iota_ = false;
      } else {
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          return lut[bins_col[row]] != 0u;
        });
      }
    } else {
      const uint8_t* tb = metal_->tiled_bins_ptr;
      const size_t sfg = static_cast<size_t>(g >> 3) * n_pad_;
      const uint32_t sdf = g & 7u;
      if (root_implicit_iota_ && leaf == 0) {
        left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, [&](data_size_t row) {
          return lut[tb[(sfg + static_cast<size_t>(row)) * 8ULL + sdf]] != 0u;
        });
        root_implicit_iota_ = false;
      } else {
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          return lut[tb[(sfg + static_cast<size_t>(row)) * 8ULL + sdf]] != 0u;
        });
      }
    }
  } else {
    auto it = std::find(wide_feats_.begin(), wide_feats_.end(), inner_feat);
    size_t wi = static_cast<size_t>(it - wide_feats_.begin());
    const uint32_t* wcol = wide_cols_[wi].data();
    const BinMapper* bm = train_data_->FeatureBinMapper(inner_feat);
    const MissingType mt = bm->missing_type();
    const uint32_t def_bin = bm->GetDefaultBin();
    const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
    const int n_words = static_cast<int>(cat_bitset_inner.size());
    const uint32_t* bits = cat_bitset_inner.data();
    auto pred = [&](data_size_t row) -> bool {
      uint32_t b = wcol[row];
      if (!is_numerical) return FindInBitsetU32(bits, n_words, b);
      if (mt == MissingType::Zero && b == def_bin) return default_left;
      if (mt == MissingType::NaN && b == nan_bin) return default_left;
      return b <= threshold;
    };
    if (root_implicit_iota_ && leaf == 0) {
      left_cnt = ParallelOmpPartitionImplicitRoot(cnt, metal_->indices_ptr, pred);
      root_implicit_iota_ = false;
    } else {
      left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), pred);
    }
  }

  data_size_t right_cnt = cnt - left_cnt;
  *out_left_cnt = left_cnt;
  *out_right_cnt = right_cnt;
  if (prof_.enabled) {
    prof_.partition_us += ElapsedUs(t0);
  }
  if (left_cnt == 0 || right_cnt == 0) {
    return false;
  }
  if (has_sparse_cols_) {
    int32_t* rlid = metal_->row_leaf_id_ptr;
    const int32_t* gh = metal_->gh_a_ptr;
    const data_size_t* r_idx = metal_->indices_ptr + begin + left_cnt;
    int64_t right_gq = 0;
    int64_t right_hq = 0;
    for (data_size_t i = 0; i < right_cnt; ++i) {
      const data_size_t row = r_idx[i];
      rlid[row] = right_leaf;
      right_gq += static_cast<int64_t>(gh[2 * row]);
      right_hq += is_constant_hessian_ ? 1 : static_cast<int64_t>(gh[2 * row + 1]);
    }
    leaf_states_[right_leaf].sum_grad_q = right_gq;
    leaf_states_[right_leaf].sum_hess_q = right_hq;
    leaf_states_[leaf].sum_grad_q -= right_gq;
    leaf_states_[leaf].sum_hess_q -= right_hq;
  }
  leaf_count_[leaf] = left_cnt;
  leaf_begin_[right_leaf] = begin + left_cnt;
  leaf_count_[right_leaf] = right_cnt;
  return true;
}

void MetalTreeLearner::PartitionLevelBatch(const std::vector<int>& leaves_to_split,
                                           const std::vector<int>& right_leaves,
                                           std::vector<uint8_t>* split_ok) {
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const size_t K = leaves_to_split.size();
  split_ok->assign(K, 0u);
  if (K == 0) return;
  indices_sorted_per_leaf_ = false;

  std::vector<std::vector<uint32_t>> cat_bitsets(K);
  std::vector<int> inner_feats(K);
  std::vector<uint8_t> is_num(K);
  std::vector<size_t> large_idx;
  std::vector<size_t> small_idx;
  large_idx.reserve(K);
  small_idx.reserve(K);

  for (size_t i = 0; i < K; ++i) {
    const int leaf = leaves_to_split[i];
    const SplitInfo& si = best_split_per_leaf_[leaf];
    inner_feats[i] = train_data_->InnerFeatureIndex(si.feature);
    is_num[i] = (train_data_->FeatureBinMapper(inner_feats[i])->bin_type() == BinType::NumericalBin) ? 1u : 0u;
    if (!is_num[i]) {
      cat_bitsets[i] = Common::ConstructBitset(si.cat_threshold.data(), si.num_cat_threshold);
    }
    if (has_sparse_cols_ || leaf_count_[leaf] >= 48000 || (root_implicit_iota_ && leaf == 0)) {
      large_idx.push_back(i);
    } else {
      small_idx.push_back(i);
    }
  }

  // 1. Large leaves (>= 48K or root) use multi-threaded ParallelOmpPartition
  for (size_t i : large_idx) {
    const int leaf = leaves_to_split[i];
    const SplitInfo& si = best_split_per_leaf_[leaf];
    data_size_t lc = 0, rc = 0;
    if (PartitionLeaf(leaf, inner_feats[i], si.threshold, cat_bitsets[i],
                      is_num[i] != 0u, si.default_left, right_leaves[i], &lc, &rc)) {
      best_split_per_leaf_[leaf].left_count = lc;
      best_split_per_leaf_[leaf].right_count = rc;
      (*split_ok)[i] = 1u;
    }
  }

  // 2. Small leaves (< 48K) run in parallel across leaves with branchless LUT!
  if (!small_idx.empty()) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1) if (small_idx.size() >= 2)
    for (size_t si_pos = 0; si_pos < small_idx.size(); ++si_pos) {
      const size_t i = small_idx[si_pos];
      const int leaf = leaves_to_split[i];
      const SplitInfo& si = best_split_per_leaf_[leaf];
      const data_size_t begin = leaf_begin_[leaf];
      const data_size_t cnt = leaf_count_[leaf];
      data_size_t* idx = metal_->indices_ptr + begin;
      const int inner_f = inner_feats[i];
      const int32_t g = feat_to_gpu_[inner_f];
      data_size_t left_cnt = 0;

      if (g >= 0) {
        uint8_t lut[256];
        BuildGoLeftLUT(train_data_->FeatureBinMapper(inner_f), si.threshold,
                       cat_bitsets[i], is_num[i] != 0u, si.default_left, lut);
        const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
        if (has_subbyte_cols_ && static_cast<uint32_t>(g) >= sparse_end) {
          const auto& cm = metal_->subbyte_col_meta_ptr[static_cast<uint32_t>(g) - sparse_end];
          const uint8_t* col_ptr = metal_->subbyte_data_ptr + cm.byte_offset;
          uint8_t sb_go[4] = {
              lut[cm.raw_to_bin[0]], lut[cm.raw_to_bin[1]],
              lut[cm.raw_to_bin[2]], lut[cm.raw_to_bin[3]]};
          if (cm.bit_type == 1u) {
            left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
              return sb_go[(static_cast<uint32_t>(col_ptr[row >> 3]) >> (row & 7)) & 1u] != 0u;
            });
          } else {
            left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
              return sb_go[(static_cast<uint32_t>(col_ptr[row >> 2]) >> ((row & 3) << 1)) & 3u] != 0u;
            });
          }
        } else if (has_col_bins_) {
          const uint8_t* bins_col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            return lut[bins_col[row]] != 0u;
          });
        } else {
          const uint8_t* tb = metal_->tiled_bins_ptr;
          const size_t sfg = static_cast<size_t>(g >> 3) * n_pad_;
          const uint32_t sdf = g & 7u;
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            return lut[tb[(sfg + static_cast<size_t>(row)) * 8ULL + sdf]] != 0u;
          });
        }
      } else {
        auto it = std::find(wide_feats_.begin(), wide_feats_.end(), inner_f);
        size_t wi = static_cast<size_t>(it - wide_feats_.begin());
        const uint32_t* wcol = wide_cols_[wi].data();
        const BinMapper* bm = train_data_->FeatureBinMapper(inner_f);
        const MissingType mt = bm->missing_type();
        const uint32_t def_bin = bm->GetDefaultBin();
        const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
        const int n_words = static_cast<int>(cat_bitsets[i].size());
        const uint32_t* bits = cat_bitsets[i].data();
        left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
          uint32_t b = wcol[row];
          if (is_num[i] == 0u) return FindInBitsetU32(bits, n_words, b);
          if (mt == MissingType::Zero && b == def_bin) return si.default_left;
          if (mt == MissingType::NaN && b == nan_bin) return si.default_left;
          return b <= si.threshold;
        });
      }

      data_size_t right_cnt = cnt - left_cnt;
      if (left_cnt > 0 && right_cnt > 0) {
        best_split_per_leaf_[leaf].left_count = left_cnt;
        best_split_per_leaf_[leaf].right_count = right_cnt;
        leaf_count_[leaf] = left_cnt;
        leaf_begin_[right_leaves[i]] = begin + left_cnt;
        leaf_count_[right_leaves[i]] = right_cnt;
        (*split_ok)[i] = 1u;
      }
    }
  }
  if (prof_.enabled) {
    prof_.partition_us += ElapsedUs(t0);
  }
}

void MetalTreeLearner::ApplySingleLeafSplit(Tree* tree, int best_leaf,
                                            int* out_left, int* out_right,
                                            bool* out_did_split,
                                            std::vector<int>* out_leaves_need_update) {
  if (out_leaves_need_update != nullptr) {
    out_leaves_need_update->clear();
  }
  SplitInfo& si = best_split_per_leaf_[best_leaf];
  const int inner_f = train_data_->InnerFeatureIndex(si.feature);
  const int next_leaf_id = tree->NextLeafId();
  const bool is_num = (train_data_->FeatureBinMapper(inner_f)->bin_type() == BinType::NumericalBin);

  std::vector<uint32_t> cat_bitset_inner;
  if (!is_num) {
    cat_bitset_inner = Common::ConstructBitset(si.cat_threshold.data(), si.num_cat_threshold);
  }
  data_size_t lc = 0, rc = 0;
  if (!PartitionLeaf(best_leaf, inner_f, si.threshold, cat_bitset_inner,
                     is_num, si.default_left, next_leaf_id, &lc, &rc)) {
    si.gain = kMinScore;
    *out_did_split = false;
    return;
  }
  si.left_count = lc;
  si.right_count = rc;

  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (cegb_ != nullptr) {
    cegb_->UpdateLeafBestSplits(tree, best_leaf, &si, &best_split_per_leaf_, next_leaf_id);
  }
  constraints_->BeforeSplit(best_leaf, next_leaf_id, si.monotone_type);

  int rleaf = -1;
  if (is_num) {
    double threshold_double = train_data_->RealThreshold(inner_f, si.threshold);
    rleaf = tree->Split(
        best_leaf, inner_f, si.feature, si.threshold, threshold_double,
        si.left_output, si.right_output, lc, rc,
        si.left_sum_hessian, si.right_sum_hessian,
        static_cast<float>(si.gain + config_->min_gain_to_split),
        train_data_->FeatureBinMapper(inner_f)->missing_type(),
        si.default_left);
  } else {
    std::vector<int> threshold_int(si.num_cat_threshold);
    for (int i = 0; i < si.num_cat_threshold; ++i) {
      threshold_int[i] = static_cast<int>(train_data_->RealThreshold(inner_f, si.cat_threshold[i]));
    }
    std::vector<uint32_t> cat_bitset = Common::ConstructBitset(
        threshold_int.data(), si.num_cat_threshold);
    rleaf = tree->SplitCategorical(
        best_leaf, inner_f, si.feature,
        cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
        cat_bitset.data(), static_cast<int>(cat_bitset.size()),
        si.left_output, si.right_output, lc, rc,
        si.left_sum_hessian, si.right_sum_hessian,
        static_cast<float>(si.gain + config_->min_gain_to_split),
        train_data_->FeatureBinMapper(inner_f)->missing_type());
  }
  col_sampler_.SplitNode(best_leaf, rleaf);

  const int parent_slot = leaf_states_[best_leaf].hist_slot;
  const int parent_depth = leaf_states_[best_leaf].depth;
  const bool left_smaller = (lc < rc);

  leaf_states_[best_leaf].sum_grad = si.left_sum_gradient;
  leaf_states_[best_leaf].sum_hess = si.left_sum_hessian;
  leaf_states_[best_leaf].output = si.left_output;
  leaf_states_[best_leaf].parent_output = si.left_output;
  leaf_states_[best_leaf].depth = parent_depth + 1;

  leaf_states_[rleaf].sum_grad = si.right_sum_gradient;
  leaf_states_[rleaf].sum_hess = si.right_sum_hessian;
  leaf_states_[rleaf].output = si.right_output;
  leaf_states_[rleaf].parent_output = si.right_output;
  leaf_states_[rleaf].depth = parent_depth + 1;

  if (left_smaller) {
    leaf_states_[rleaf].hist_slot = parent_slot;
    leaf_states_[best_leaf].hist_slot = rleaf;
  } else {
    leaf_states_[best_leaf].hist_slot = parent_slot;
    leaf_states_[rleaf].hist_slot = rleaf;
  }

  auto leaves_need_update = constraints_->Update(
      is_num, best_leaf, rleaf, si.monotone_type, si.right_output,
      si.left_output, inner_f, si, best_split_per_leaf_);
  if (out_leaves_need_update != nullptr) {
    *out_leaves_need_update = std::move(leaves_need_update);
  }
  if (prof_.enabled) {
    prof_.tree_commit_us += ElapsedUs(t0);
  }

  *out_left = best_leaf;
  *out_right = rleaf;
  *out_did_split = true;
}

MetalTreeLearner::AsyncTreeJob::~AsyncTreeJob() {
  if (retained_cb != nullptr) {
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)retained_cb;
    retained_cb = nullptr;
    [cb waitUntilCompleted];
  }
}

MetalTreeLearner::AsyncTreeJob::AsyncTreeJob(AsyncTreeJob&& other) noexcept
    : tree(std::move(other.tree)),
      active_gpu_feats(std::move(other.active_gpu_feats)),
      cat_act_indices(std::move(other.cat_act_indices)),
      retained_cb(other.retained_cb) {
  other.retained_cb = nullptr;
}

MetalTreeLearner::AsyncTreeJob& MetalTreeLearner::AsyncTreeJob::operator=(
    AsyncTreeJob&& other) noexcept {
  if (this != &other) {
    if (retained_cb != nullptr) {
      id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)retained_cb;
      retained_cb = nullptr;
      [cb waitUntilCompleted];
    }
    tree = std::move(other.tree);
    active_gpu_feats = std::move(other.active_gpu_feats);
    cat_act_indices = std::move(other.cat_act_indices);
    retained_cb = other.retained_cb;
    other.retained_cb = nullptr;
  }
  return *this;
}

void MetalTreeLearner::PrepareTreeFeatureAndRootState(
    const std::vector<int8_t>& is_feat_used,
    std::vector<uint32_t>* active_gpu_feats,
    std::vector<uint32_t>* cat_act_indices,
    std::vector<int>* active_wide_feats) {
  active_gpu_feats->clear();
  cat_act_indices->clear();
  active_wide_feats->clear();
  active_gpu_feats->reserve(gpu_num_features_);
  for (int f = 0; f < num_features_; ++f) {
    if (!is_feat_used[f]) continue;
    int32_t g = feat_to_gpu_[f];
    if (g >= 0) {
      for (uint32_t c = static_cast<uint32_t>(g); c < gpu_num_features_ && gpu_to_feat_[c] == f; ++c) {
        active_gpu_feats->push_back(c);
      }
    } else {
      active_wide_feats->push_back(f);
    }
  }
  if (has_sparse_cols_ || has_subbyte_cols_) {
    std::sort(active_gpu_feats->begin(), active_gpu_feats->end());
  }

  for (uint32_t a = 0; a < static_cast<uint32_t>(active_gpu_feats->size()); ++a) {
    int inner_f = gpu_to_feat_[(*active_gpu_feats)[a]];
    if (host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin) {
      cat_act_indices->push_back(a);
    }
  }

  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats->size());
  const data_size_t n_used_root =
      (expected_device_bag_ > 0) ? expected_device_bag_ : (used_data_indices_ == nullptr) ? num_data_ : used_data_count_;
  const bool is_quant_mode = (config_->quant_mode == "stochastic" || config_->quant_mode == "fixedpoint");
  const int qbins_root = std::max(2, config_->num_grad_quant_bins);
  constexpr uint64_t kMaxI32SumRoot = (1ULL << 31) - 4194304ULL;
  const bool will_use_i32_quant =
      is_quant_mode && n_used_root <= kMaxI32HistRows &&
      static_cast<uint64_t>(std::max<data_size_t>(0, n_used_root)) *
              (static_cast<uint64_t>(qbins_root) + 2ULL) <
          kMaxI32SumRoot;
  const bool will_pack16 = is_quant_mode && qbins_root <= 128 && will_use_i32_quant;
  compact_active_ = (!has_sparse_cols_ && !has_subbyte_cols_ &&
                     num_active > 0u && gpu_num_features_ > 0u &&
                     num_active < gpu_num_features_ && num_data_ > 0 &&
                     (num_active * 100u < gpu_num_features_ * 95u || will_pack16));
  if (compact_active_) {
    compact_f_pad_ = (num_active + 7u) & ~7u;
    compact_fg_count_ = compact_f_pad_ / 8u;
    hist_feat_stride_ = num_active;
  } else {
    compact_f_pad_ = f_pad_;
    compact_fg_count_ = fg_count_;
    hist_feat_stride_ = gpu_num_features_;
  }
  if (num_active > 0u) {
    std::memcpy(metal_->active_feats.contents, active_gpu_feats->data(),
                num_active * sizeof(uint32_t));
  }
  if (!cat_act_indices->empty()) {
    std::memcpy(metal_->cat_act_indices.contents, cat_act_indices->data(),
                cat_act_indices->size() * sizeof(uint32_t));
  }

  metal_->indices_ptr = metal_->indices_a_ptr;
  std::fill(leaf_begin_.begin(), leaf_begin_.end(), 0);
  std::fill(leaf_count_.begin(), leaf_count_.end(), 0);
  if (expected_device_bag_ > 0) {
    leaf_count_[0] = expected_device_bag_;
    root_implicit_iota_ = false;
  } else if (used_data_indices_ == nullptr) {
    leaf_count_[0] = num_data_;
    root_implicit_iota_ = true;
    if (has_sparse_cols_ && num_data_ > 0) {
      std::memset(metal_->row_leaf_id_ptr, 0, static_cast<size_t>(num_data_) * sizeof(int32_t));
    }
  } else {
    leaf_count_[0] = used_data_count_;
    root_implicit_iota_ = false;
    std::memcpy(metal_->indices_ptr, used_data_indices_,
                static_cast<size_t>(used_data_count_) * sizeof(data_size_t));
    if (has_sparse_cols_ && num_data_ > 0) {
      std::fill_n(metal_->row_leaf_id_ptr, static_cast<size_t>(num_data_), -1);
      for (data_size_t i = 0; i < used_data_count_; ++i) {
        metal_->row_leaf_id_ptr[used_data_indices_[i]] = 0;
      }
    }
  }

  constraints_->Reset();
  for (int i = 0; i < config_->num_leaves; ++i) {
    best_split_per_leaf_[i].Reset();
    leaf_states_[i] = LeafState{};
  }
  if (cegb_ != nullptr) {
    if (!config_->cegb_penalty_feature_lazy.empty()) {
      EnsureRootIndicesMaterialized();
    }
    cegb_->BeforeTrain();
  }
}

std::unique_ptr<Tree> MetalTreeLearner::CreateInitializedRootTree() {
  bool track_branch_features =
      config_->linear_tree || !(config_->interaction_constraints_vector.empty());
  auto tree = std::unique_ptr<Tree>(
      new Tree(config_->num_leaves, track_branch_features, config_->linear_tree));
  Tree* tree_ptr = tree.get();
  constraints_->ShareTreePointer(tree_ptr);

  const double root_out = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
      leaf_states_[0].sum_grad, leaf_states_[0].sum_hess,
      config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
      BasicConstraint(), config_->path_smooth, leaf_count_[0], 0.0);
  tree->SetLeafOutput(0, root_out);
  leaf_states_[0].output = root_out;
  leaf_states_[0].parent_output = root_out;
  leaf_states_[0].hist_slot = 0;
  leaf_states_[0].depth = 0;
  return tree;
}

void MetalTreeLearner::RenewQuantizedLeafOutputsMetal(Tree* tree) const {
  if (tree == nullptr || tree->num_leaves() <= 1) return;
  const bool has_monotone = !config_->monotone_constraints.empty();
  if (has_monotone &&
      (config_->monotone_constraints_method != std::string("basic") ||
       config_->post_prune_gamma > 0.0 ||
       constraints_ == nullptr)) {
    Log::Warning("quant_train_renew_leaf=true is skipped on Metal when using non-basic "
                 "monotone constraints or monotone constraints with post_prune_gamma > 0.");
    return;
  }
  EnsureRootIndicesMaterialized();
  const int num_leaves = tree->num_leaves();
  const data_size_t* indices = metal_->indices_ptr;
  std::vector<double> sum_g(static_cast<size_t>(num_leaves), 0.0);
  std::vector<double> sum_h(static_cast<size_t>(num_leaves), 0.0);
  const int nthreads = std::max(1, OMP_NUM_THREADS());
  #pragma omp parallel for num_threads(nthreads) schedule(static) if (num_leaves >= 4)
  for (int leaf_id = 0; leaf_id < num_leaves; ++leaf_id) {
    const data_size_t cnt = leaf_count_[leaf_id];
    if (cnt <= 0) continue;
    const data_size_t* idx = indices + leaf_begin_[leaf_id];
    double sg = 0.0;
    double sh = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      const data_size_t row = idx[i];
      sg += static_cast<double>(gradients_[row]);
      sh += static_cast<double>(hessians_[row]);
    }
    sum_g[static_cast<size_t>(leaf_id)] = sg;
    sum_h[static_cast<size_t>(leaf_id)] = sh;
  }
  for (int leaf_id = 0; leaf_id < num_leaves; ++leaf_id) {
    const data_size_t cnt = leaf_count_[leaf_id];
    if (cnt <= 0) {
      tree->SetLeafOutput(leaf_id, 0.0);
      continue;
    }
    double output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
        sum_g[static_cast<size_t>(leaf_id)],
        sum_h[static_cast<size_t>(leaf_id)],
        config_->lambda_l1,
        config_->lambda_l2,
        config_->max_delta_step,
        0.0,
        cnt,
        0.0);
    if (has_monotone) {
      const auto* entry = dynamic_cast<const BasicConstraintEntry*>(constraints_->Get(leaf_id));
      if (entry != nullptr) {
        output = std::min(std::max(output, entry->min), entry->max);
      }
    }
    tree->SetLeafOutput(leaf_id, output);
  }
}

void MetalTreeLearner::ApplyPostPruneIfNeeded(Tree* tree, int* out_cur_depth) {
  if (tree == nullptr || config_->post_prune_gamma <= 0.0 || tree->num_leaves() <= 1) {
    return;
  }
  const int orig_num_leaves = tree->num_leaves();
  std::vector<int> old_to_new_leaf;
  const int pruned = tree->PostPrune(config_->post_prune_gamma, &old_to_new_leaf);
  if (pruned <= 0) {
    return;
  }
  EnsureRootIndicesMaterialized();
  const int new_num_leaves = tree->num_leaves();
  std::vector<data_size_t> new_counts(static_cast<size_t>(new_num_leaves), 0);
  for (int old_l = 0; old_l < orig_num_leaves; ++old_l) {
    const int new_l = old_to_new_leaf[static_cast<size_t>(old_l)];
    if (new_l >= 0 && new_l < new_num_leaves) {
      new_counts[static_cast<size_t>(new_l)] += leaf_count_[old_l];
    }
  }
  std::vector<data_size_t> new_begins(static_cast<size_t>(new_num_leaves), 0);
  data_size_t offset = 0;
  for (int nl = 0; nl < new_num_leaves; ++nl) {
    new_begins[static_cast<size_t>(nl)] = offset;
    offset += new_counts[static_cast<size_t>(nl)];
  }
  std::vector<data_size_t> write_pos = new_begins;
  const data_size_t* src_idx = metal_->indices_ptr;
  data_size_t* dst_idx = (metal_->indices_ptr == metal_->indices_a_ptr)
                             ? metal_->indices_b_ptr
                             : metal_->indices_a_ptr;
  for (int old_l = 0; old_l < orig_num_leaves; ++old_l) {
    const int new_l = old_to_new_leaf[static_cast<size_t>(old_l)];
    const data_size_t cnt = leaf_count_[old_l];
    if (cnt > 0 && new_l >= 0 && new_l < new_num_leaves) {
      std::memcpy(dst_idx + write_pos[static_cast<size_t>(new_l)],
                  src_idx + leaf_begin_[old_l],
                  static_cast<size_t>(cnt) * sizeof(data_size_t));
      write_pos[static_cast<size_t>(new_l)] += cnt;
    }
  }
  metal_->indices_ptr = dst_idx;
  indices_sorted_per_leaf_ = false;
  for (int nl = 0; nl < new_num_leaves; ++nl) {
    leaf_begin_[nl] = new_begins[static_cast<size_t>(nl)];
    leaf_count_[nl] = new_counts[static_cast<size_t>(nl)];
  }
  for (int l = new_num_leaves; l < orig_num_leaves; ++l) {
    leaf_begin_[l] = 0;
    leaf_count_[l] = 0;
  }
  int cur_d = 0;
  for (int nl = 0; nl < new_num_leaves; ++nl) {
    cur_d = std::max(cur_d, tree->leaf_depth(nl));
  }
  if (out_cur_depth != nullptr) {
    *out_cur_depth = cur_d;
  }
}

void MetalTreeLearner::ApplyForcedSplits(Tree* tree_ptr,
                                         const std::vector<uint32_t>& active_gpu_feats,
                                         const std::vector<uint32_t>& cat_act_indices,
                                         const std::vector<int>& active_wide_feats,
                                         bool skip_gpu_split,
                                         bool gpu_cat_split_valid,
                                         bool use_gpu_argmax,
                                         int* out_cur_depth) {
  if (forced_split_json_ == nullptr || tree_ptr == nullptr) return;
  const uint32_t num_active_gpu = static_cast<uint32_t>(active_gpu_feats.size());
  const bool dense_hist = (hist_feat_stride_ == num_active_gpu);
  const bool is_stoch = (config_->quant_mode == "stochastic");

  auto gather_forced_split = [&](int leaf, int real_f, double thr_double, SplitInfo* out_si) -> bool {
    const int inner_f = train_data_->InnerFeatureIndex(real_f);
    if (inner_f < 0) {
      Log::Warning("Forced split feature %d is not used in dataset; skipping forced split.", real_f);
      return false;
    }
    const auto& lst = leaf_states_[leaf];
    const data_size_t leaf_cnt = leaf_count_[leaf];
    if (leaf_cnt < 2 * config_->min_data_in_leaf) {
      return false;
    }
    if (config_->max_depth > 0 && lst.depth >= config_->max_depth) {
      return false;
    }
    const uint32_t bin_thr = train_data_->BinThreshold(inner_f, thr_double);
    const int nb = host_feat_metas_[inner_f].num_bin;
    std::vector<hist_t> local_hist(static_cast<size_t>(nb) * 2ULL, 0.0);
    double sum_g_hist = 0.0, sum_h_hist = 0.0;
    const int32_t g = feat_to_gpu_[inner_f];
    if (g >= 0) {
      uint32_t hist_f = static_cast<uint32_t>(g);
      if (dense_hist) {
        auto it = std::find(active_gpu_feats.begin(), active_gpu_feats.end(), static_cast<uint32_t>(g));
        if (it == active_gpu_feats.end()) return false;
        hist_f = static_cast<uint32_t>(it - active_gpu_feats.begin());
      }
      if (use_i32_hist_) {
        const int32_t* hg = metal_->hist_g32_ptr +
                            (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        const int32_t* hh = metal_->hist_h32_ptr +
                            (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        for (int b = 0; b < nb; ++b) {
          double vg = static_cast<double>(hg[b]) * inv_scale_g_;
          double vh = static_cast<double>(hh[b]) * inv_scale_h_;
          local_hist[2 * b] = vg;
          local_hist[2 * b + 1] = vh;
          sum_g_hist += vg;
          sum_h_hist += vh;
        }
      } else {
        const int64_t* hg = metal_->hist_g64_ptr +
                            (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        const int64_t* hh = metal_->hist_h64_ptr +
                            (static_cast<size_t>(lst.hist_slot) * hist_feat_stride_ + hist_f) * 256ULL;
        for (int b = 0; b < nb; ++b) {
          double vg = static_cast<double>(hg[b]) * inv_scale_g_;
          double vh = static_cast<double>(hh[b]) * inv_scale_h_;
          local_hist[2 * b] = vg;
          local_hist[2 * b + 1] = vh;
          sum_g_hist += vg;
          sum_h_hist += vh;
        }
      }
    } else {
      auto wit = std::find(wide_feats_.begin(), wide_feats_.end(), inner_f);
      if (wit == wide_feats_.end()) return false;
      const size_t wi = static_cast<size_t>(wit - wide_feats_.begin());
      const uint32_t* wcol = wide_cols_[wi].data();
      if (root_implicit_iota_ && leaf == 0) {
        for (data_size_t i = 0; i < leaf_cnt; ++i) {
          uint32_t b = wcol[i];
          local_hist[2 * b] += gradients_[i];
          local_hist[2 * b + 1] += hessians_[i];
        }
      } else {
        const data_size_t* idx_ptr = metal_->indices_ptr + leaf_begin_[leaf];
        for (data_size_t i = 0; i < leaf_cnt; ++i) {
          data_size_t r = idx_ptr[i];
          uint32_t b = wcol[r];
          local_hist[2 * b] += gradients_[r];
          local_hist[2 * b + 1] += hessians_[r];
        }
      }
      sum_g_hist = lst.sum_grad;
      sum_h_hist = lst.sum_hess;
    }
    const FeatureConstraint* feat_constraint = nullptr;
    if (!config_->monotone_constraints.empty() && constraints_ != nullptr) {
      if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin) {
        constraints_->RecomputeConstraintsIfNeeded(
            constraints_.get(), inner_f, ~leaf, static_cast<uint32_t>(nb),
            host_feat_metas_[inner_f].missing_type);
      }
      feat_constraint = constraints_->GetFeatureConstraint(leaf, inner_f);
    }
    FeatureHistogram fh;
    fh.Init(local_hist.data(), &host_feat_metas_[inner_f]);
    out_si->ResetAll();
    const double sg_use = is_stoch ? sum_g_hist : lst.sum_grad;
    const double sh_use = is_stoch ? sum_h_hist : lst.sum_hess;
    fh.GatherInfoForThreshold(sg_use, sh_use, bin_thr, leaf_cnt, lst.parent_output, out_si, feat_constraint);
    out_si->feature = real_f;
    return out_si->gain >= 0.0;
  };

  std::queue<std::pair<Json, int>> q;
  if (forced_split_json_->object_items().count("feature") > 0 &&
      forced_split_json_->object_items().count("threshold") > 0) {
    q.push(std::make_pair(*forced_split_json_, 0));
  }
  while (!q.empty() && tree_ptr->num_leaves() < config_->num_leaves) {
    auto pair = q.front();
    q.pop();
    const int current_leaf = pair.second;
    const int real_f = pair.first["feature"].int_value();
    const double thr_double = pair.first["threshold"].number_value();
    SplitInfo forced_si;
    if (!gather_forced_split(current_leaf, real_f, thr_double, &forced_si)) {
      break;
    }
    const SplitInfo ordinary_split = best_split_per_leaf_[current_leaf];
    best_split_per_leaf_[current_leaf] = forced_si;
    int left_leaf = -1, right_leaf = -1;
    bool did_split = false;
    std::vector<int> leaves_need_update;
    ApplySingleLeafSplit(tree_ptr, current_leaf, &left_leaf, &right_leaf, &did_split, &leaves_need_update);
    if (!did_split) {
      best_split_per_leaf_[current_leaf] = ordinary_split;
      break;
    }
    if (!leaves_need_update.empty()) {
      EvaluateCpuAndReduceSplits(leaves_need_update, active_gpu_feats, active_wide_feats,
                                 tree_ptr, false, false, false);
    }
    if (out_cur_depth != nullptr) {
      *out_cur_depth = std::max(*out_cur_depth, tree_ptr->leaf_depth(left_leaf));
    }
    if (tree_ptr->num_leaves() >= config_->num_leaves) {
      break;
    }
    const int d = leaf_states_[left_leaf].depth;
    if (config_->max_depth > 0 && d >= config_->max_depth) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }
    const bool lc_ok = (leaf_count_[left_leaf] >= 2 * config_->min_data_in_leaf);
    const bool rc_ok = (leaf_count_[right_leaf] >= 2 * config_->min_data_in_leaf);
    if (!lc_ok && !rc_ok) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }
    int smaller_leaf = (leaf_count_[left_leaf] < leaf_count_[right_leaf]) ? left_leaf : right_leaf;
    int larger_leaf = (smaller_leaf == left_leaf) ? right_leaf : left_leaf;
    const bool need_sub = (smaller_leaf == left_leaf) ? rc_ok : lc_ok;
    std::vector<int> eval_leaves;
    if (lc_ok) eval_leaves.push_back(left_leaf);
    else best_split_per_leaf_[left_leaf].gain = kMinScore;
    if (rc_ok) eval_leaves.push_back(right_leaf);
    else best_split_per_leaf_[right_leaf].gain = kMinScore;

    uint64_t work = 0ULL;
    if (has_sparse_cols_) {
      const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
      const uint64_t scnt = static_cast<uint64_t>(leaf_count_[smaller_leaf]);
      const uint64_t bsearch_cap = scnt * 16ULL;
      for (uint32_t g : active_gpu_feats) {
        if (g >= num_dense_gpu_features_ && g < sparse_end) {
          work += std::min<uint64_t>(sparse_col_nnz_[g - num_dense_gpu_features_], bsearch_cap);
        } else {
          work += scnt;
        }
      }
    } else {
      work = static_cast<uint64_t>(leaf_count_[smaller_leaf]) *
             static_cast<uint64_t>(active_gpu_feats.size());
    }
    if (work < 200000ULL) {
      RunCpuHistAndSub(smaller_leaf, leaf_states_[larger_leaf].hist_slot, need_sub, active_gpu_feats);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, false, false, false);
    } else {
      std::vector<int> compute_leaves = {smaller_leaf};
      std::vector<std::pair<int, int>> sub_pairs;
      if (need_sub) {
        sub_pairs.emplace_back(leaf_states_[larger_leaf].hist_slot, leaf_states_[smaller_leaf].hist_slot);
      }
      RunGpuHistAndSplit(compute_leaves, sub_pairs, eval_leaves, active_gpu_feats, cat_act_indices,
                         false, skip_gpu_split, use_gpu_argmax);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, !skip_gpu_split && !active_gpu_feats.empty(),
                                 gpu_cat_split_valid, use_gpu_argmax);
    }
    if (pair.first.object_items().count("left") > 0) {
      const Json& left_j = pair.first["left"];
      if (left_j.object_items().count("feature") > 0 && left_j.object_items().count("threshold") > 0) {
        q.push(std::make_pair(left_j, left_leaf));
      }
    }
    if (pair.first.object_items().count("right") > 0) {
      const Json& right_j = pair.first["right"];
      if (right_j.object_items().count("feature") > 0 && right_j.object_items().count("threshold") > 0) {
        q.push(std::make_pair(right_j, right_leaf));
      }
    }
  }
}

// Trees that grow side by side get the sample of their features from the main learner, and sample the features of
// their nodes on the GPU. One that has to grow on the host needs a sampler of its own, for as long as it grows.
class HybridNodeSampler {
 public:
  HybridNodeSampler(ColSampler* sampler, const Dataset* train_data, const std::vector<int8_t>& is_feature_used,
                    uint64_t tree_counter) {
    if (!sampler->samples_by_node()) return;
    sampler_ = sampler;
    before_.reset(new ColSampler(*sampler));
    const std::vector<int>& valid = sampler->valid_feature_indices();
    std::vector<int> used;
    for (size_t i = 0; i < valid.size(); ++i) {
      if (is_feature_used[train_data->InnerFeatureIndex(valid[i])] != 0) used.push_back(static_cast<int>(i));
    }
    sampler->SetByTreeSample(used);
    sampler->SetRandom(Random(static_cast<int>(DitherTreeSeed(tree_counter))));
  }
  ~HybridNodeSampler() {
    if (sampler_ != nullptr) *sampler_ = *before_;
  }
  HybridNodeSampler(const HybridNodeSampler&) = delete;
  HybridNodeSampler& operator=(const HybridNodeSampler&) = delete;

 private:
  ColSampler* sampler_ = nullptr;
  std::unique_ptr<ColSampler> before_;
};

MetalTreeLearner::AsyncTreeJob MetalTreeLearner::StartCompleteDeviceTreeAsync(
    const score_t* gradients,
    const score_t* hessians,
    const std::vector<int8_t>& is_feat_used) {
  gradients_ = gradients;
  hessians_ = hessians;
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;
  if (allocated_hist_leaves_ < config_->num_leaves || allocated_hist_i32_ != use_i32_hist_) {
    AllocateHistBuffers(config_->num_leaves);
  }
  AsyncTreeJob job;
  std::vector<int> active_wide_feats;
  PrepareTreeFeatureAndRootState(
      is_feat_used, &job.active_gpu_feats, &job.cat_act_indices, &active_wide_feats);
  const bool is_complete = GrowsByLevels();
  // Mirror Train()'s GPU command-buffer watchdog budget BEFORE PrepareTreeGradients so
  // bagged gh_by_pos layout always matches the actual execution path (#1216).
  constexpr uint64_t kMaxSelectiveDeviceTreeWork = 250000000000ULL;
  const uint64_t selective_per_split_work =
      static_cast<uint64_t>(std::max<data_size_t>(0, leaf_count_[0])) *
      static_cast<uint64_t>(job.active_gpu_feats.size());
  const uint64_t selective_max_splits =
      static_cast<uint64_t>(std::max(1, config_->num_leaves - 1));
  const bool selective_within_cb_budget =
      (selective_per_split_work == 0ULL) ||
      (selective_max_splits <= kMaxSelectiveDeviceTreeWork / selective_per_split_work);
  const bool allow_device_tree = is_complete || selective_within_cb_budget;
  bool can_device_tree = false;
  PrepareTreeGradients(gradients, hessians, allow_device_tree, &can_device_tree);
  job.tree = CreateInitializedRootTree();
  if (num_features_ == 0 || leaf_count_[0] < 2 * config_->min_data_in_leaf ||
      config_->num_leaves <= 1 || job.active_gpu_feats.empty()) {
    return job;
  }
  if (!can_device_tree) {
    // Dynamic int64 precision (e.g. outlier-heavy gradients or large quant_bins) or CB budget exceeded:
    // run hybrid synchronous growth matching Train()'s CPU/GPU child evaluation heuristic.
    const HybridNodeSampler node_sampler(&col_sampler_, train_data_, is_feat_used, tree_counter_);
    Tree* tree_ptr = job.tree.get();
    const bool gpu_cat_split_valid = use_i32_hist_;
    const bool use_gpu_argmax = !job.active_gpu_feats.empty() &&
                                (job.cat_act_indices.empty() || gpu_cat_split_valid) &&
                                !col_sampler_.samples_by_node();
    std::vector<int> frontier = {0};
    {
      std::vector<int> compute_leaves = {0};
      std::vector<std::pair<int, int>> no_sub;
      RunGpuHistAndSplit(compute_leaves, no_sub, frontier, job.active_gpu_feats, job.cat_act_indices,
                         compact_active_, false, use_gpu_argmax);
      EvaluateCpuAndReduceSplits(frontier, job.active_gpu_feats, active_wide_feats, tree_ptr,
                                 true, gpu_cat_split_valid, use_gpu_argmax);
    }
    while (tree_ptr->num_leaves() < config_->num_leaves) {
      int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
      if (best_leaf < 0 || !(best_split_per_leaf_[best_leaf].gain > 0.0)) break;
      int left_leaf = -1, right_leaf = -1;
      bool did_split = false;
      ApplySingleLeafSplit(tree_ptr, best_leaf, &left_leaf, &right_leaf, &did_split);
      if (!did_split) continue;
      if (tree_ptr->num_leaves() >= config_->num_leaves) break;
      const int d = leaf_states_[left_leaf].depth;
      if (config_->max_depth > 0 && d >= config_->max_depth) {
        best_split_per_leaf_[left_leaf].gain = kMinScore;
        best_split_per_leaf_[right_leaf].gain = kMinScore;
        continue;
      }
      const bool lc_ok = (leaf_count_[left_leaf] >= 2 * config_->min_data_in_leaf);
      const bool rc_ok = (leaf_count_[right_leaf] >= 2 * config_->min_data_in_leaf);
      if (!lc_ok && !rc_ok) {
        best_split_per_leaf_[left_leaf].gain = kMinScore;
        best_split_per_leaf_[right_leaf].gain = kMinScore;
        continue;
      }
      int smaller_leaf = (leaf_count_[left_leaf] < leaf_count_[right_leaf]) ? left_leaf : right_leaf;
      int larger_leaf = (smaller_leaf == left_leaf) ? right_leaf : left_leaf;
      const bool need_sub = (smaller_leaf == left_leaf) ? rc_ok : lc_ok;
      std::vector<int> eval_leaves;
      if (lc_ok) eval_leaves.push_back(left_leaf);
      else best_split_per_leaf_[left_leaf].gain = kMinScore;
      if (rc_ok) eval_leaves.push_back(right_leaf);
      else best_split_per_leaf_[right_leaf].gain = kMinScore;
      const uint64_t work = static_cast<uint64_t>(leaf_count_[smaller_leaf]) *
                            static_cast<uint64_t>(job.active_gpu_feats.size());
      if (work < 200000ULL && !(is_complete && config_->extra_trees)) {
        RunCpuHistAndSub(smaller_leaf, leaf_states_[larger_leaf].hist_slot, need_sub, job.active_gpu_feats);
        EvaluateCpuAndReduceSplits(eval_leaves, job.active_gpu_feats, active_wide_feats,
                                   tree_ptr, false, false, false);
      } else {
        std::vector<int> compute_leaves = {smaller_leaf};
        std::vector<std::pair<int, int>> sub_pairs;
        if (need_sub) {
          sub_pairs.emplace_back(leaf_states_[larger_leaf].hist_slot, leaf_states_[smaller_leaf].hist_slot);
        }
        RunGpuHistAndSplit(compute_leaves, sub_pairs, eval_leaves, job.active_gpu_feats, job.cat_act_indices,
                           false, false, use_gpu_argmax);
        EvaluateCpuAndReduceSplits(eval_leaves, job.active_gpu_feats, active_wide_feats,
                                   tree_ptr, true, gpu_cat_split_valid, use_gpu_argmax);
      }
    }
    return job;
  }
  if (is_complete) {
    job.retained_cb = EncodeDeviceTreeCB(job.active_gpu_feats, job.cat_act_indices, true);
  } else {
    job.retained_cb = EncodeDeviceTreeCB(job.active_gpu_feats, job.cat_act_indices, false);
  }
  return job;
}

MetalTreeLearner::AsyncTreeJob MetalTreeLearner::StartDeviceTreeAsync(
    const score_t* gradients,
    const score_t* hessians,
    const std::vector<int8_t>& is_feat_used,
    const data_size_t* bag_indices,
    data_size_t bag_cnt) {
  SetBaggingData(nullptr, bag_indices, bag_indices != nullptr ? bag_cnt : num_data_);
  gradients_ = gradients;
  hessians_ = hessians;
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;
  if (allocated_hist_leaves_ < config_->num_leaves || allocated_hist_i32_ != use_i32_hist_) {
    AllocateHistBuffers(config_->num_leaves);
  }
  AsyncTreeJob job;
  std::vector<int> active_wide_feats;
  PrepareTreeFeatureAndRootState(
      is_feat_used, &job.active_gpu_feats, &job.cat_act_indices, &active_wide_feats);
  const bool is_complete = GrowsByLevels();
  // Compute single-CB watchdog budget BEFORE PrepareTreeGradients so bagged gh_by_pos
  // layout always matches the actual execution path (#1216).
  constexpr uint64_t kMaxSelectiveDeviceTreeWork = 250000000000ULL;
  const uint64_t selective_per_split_work =
      static_cast<uint64_t>(std::max<data_size_t>(0, leaf_count_[0])) *
      static_cast<uint64_t>(job.active_gpu_feats.size());
  const uint64_t selective_max_splits =
      static_cast<uint64_t>(std::max(1, config_->num_leaves - 1));
  const bool selective_within_cb_budget =
      (selective_per_split_work == 0ULL) ||
      (selective_max_splits <= kMaxSelectiveDeviceTreeWork / selective_per_split_work);
  const bool allow_device_tree = is_complete || selective_within_cb_budget;
  bool can_device_tree = false;
  PrepareTreeGradients(gradients, hessians, allow_device_tree, &can_device_tree);
  job.tree = CreateInitializedRootTree();
  if (num_features_ == 0 || leaf_count_[0] < 2 * config_->min_data_in_leaf ||
      config_->num_leaves <= 1 || job.active_gpu_feats.empty()) {
    return job;
  }
  if (can_device_tree) {
    if (is_complete) {
      job.retained_cb = EncodeDeviceTreeCB(job.active_gpu_feats, job.cat_act_indices, true);
    } else {
      job.retained_cb = EncodeDeviceTreeCB(job.active_gpu_feats, job.cat_act_indices, false);
    }
    return job;
  }
  // Fallback to synchronous hybrid growth if dynamic int64 precision or CB budget cap was hit.
  const HybridNodeSampler node_sampler(&col_sampler_, train_data_, is_feat_used, tree_counter_);
  Tree* tree_ptr = job.tree.get();
  const bool gpu_cat_split_valid = use_i32_hist_;
  const bool use_gpu_argmax = !job.active_gpu_feats.empty() &&
                              (job.cat_act_indices.empty() || gpu_cat_split_valid) &&
                                !col_sampler_.samples_by_node();
  std::vector<int> frontier = {0};
  {
    std::vector<int> compute_leaves = {0};
    std::vector<std::pair<int, int>> no_sub;
    RunGpuHistAndSplit(compute_leaves, no_sub, frontier, job.active_gpu_feats, job.cat_act_indices,
                       compact_active_, false, use_gpu_argmax);
    EvaluateCpuAndReduceSplits(frontier, job.active_gpu_feats, active_wide_feats, tree_ptr,
                               true, gpu_cat_split_valid, use_gpu_argmax);
  }
  while (tree_ptr->num_leaves() < config_->num_leaves) {
    int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
    if (best_leaf < 0 || !(best_split_per_leaf_[best_leaf].gain > 0.0)) break;
    int left_leaf = -1, right_leaf = -1;
    bool did_split = false;
    ApplySingleLeafSplit(tree_ptr, best_leaf, &left_leaf, &right_leaf, &did_split);
    if (!did_split) continue;
    if (tree_ptr->num_leaves() >= config_->num_leaves) break;
    const int d = leaf_states_[left_leaf].depth;
    if (config_->max_depth > 0 && d >= config_->max_depth) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }
    const bool lc_ok = (leaf_count_[left_leaf] >= 2 * config_->min_data_in_leaf);
    const bool rc_ok = (leaf_count_[right_leaf] >= 2 * config_->min_data_in_leaf);
    if (!lc_ok && !rc_ok) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }
    int smaller_leaf = (leaf_count_[left_leaf] < leaf_count_[right_leaf]) ? left_leaf : right_leaf;
    int larger_leaf = (smaller_leaf == left_leaf) ? right_leaf : left_leaf;
    const bool need_sub = (smaller_leaf == left_leaf) ? rc_ok : lc_ok;
    std::vector<int> eval_leaves;
    if (lc_ok) eval_leaves.push_back(left_leaf);
    else best_split_per_leaf_[left_leaf].gain = kMinScore;
    if (rc_ok) eval_leaves.push_back(right_leaf);
    else best_split_per_leaf_[right_leaf].gain = kMinScore;
    std::vector<int> compute_leaves = {smaller_leaf};
    std::vector<std::pair<int, int>> sub_pairs;
    if (need_sub) {
      sub_pairs.emplace_back(leaf_states_[larger_leaf].hist_slot, leaf_states_[smaller_leaf].hist_slot);
    }
    RunGpuHistAndSplit(compute_leaves, sub_pairs, eval_leaves, job.active_gpu_feats, job.cat_act_indices,
                       false, false, use_gpu_argmax);
    EvaluateCpuAndReduceSplits(eval_leaves, job.active_gpu_feats, active_wide_feats,
                               tree_ptr, true, gpu_cat_split_valid, use_gpu_argmax);
  }
  return job;
}

std::unique_ptr<Tree> MetalTreeLearner::FinalizeCompleteDeviceTreeAsync(AsyncTreeJob* job) {
  if (job == nullptr) return nullptr;
  int cur_depth = 0;
  if (job->retained_cb != nullptr) {
    void* cb = job->retained_cb;
    job->retained_cb = nullptr;
    WaitAndReleaseDeviceTreeCB(cb);
    CommitCompleteDeviceTreeSplits(job->tree.get(), &cur_depth);
  }
  if (job->tree != nullptr) {
    ApplyPostPruneIfNeeded(job->tree.get(), &cur_depth);
    if (config_->use_quantized_grad && config_->quant_train_renew_leaf && job->tree->num_leaves() > 1) {
      RenewQuantizedLeafOutputsMetal(job->tree.get());
    }
  }
  return std::move(job->tree);
}

Tree* MetalTreeLearner::TrainObliviousMetal(
    const score_t* gradients,
    const score_t* hessians,
    const std::vector<int8_t>& is_feat_used,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<uint32_t>& cat_act_indices,
    const std::vector<int>& active_wide_feats) {
  bool gh_by_pos = false;
  PrepareTreeGradients(gradients, hessians, /*allow_device_tree=*/true, &gh_by_pos);

  auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, false, false));
  if (oblivious_trainer_ == nullptr) {
    oblivious_trainer_.reset(new MetalObliviousTreeTrainer());
  }

  MetalObliviousContext octx;
  octx.device = (__bridge void*)metal_->dev;
  octx.command_queue = (__bridge void*)metal_->queue;
  octx.tiled_bins_buf = (__bridge void*)metal_->tiled_bins;
  octx.col_bins_buf = has_col_bins_ ? (__bridge void*)metal_->col_bins : nullptr;
  octx.gh_buf = (__bridge void*)metal_->gh_a;
  octx.packed_gh_buf = (__bridge void*)metal_->packed_gh_a;
  octx.indices_buf = (used_data_indices_ != nullptr) ? (__bridge void*)metal_->indices_a : nullptr;

  octx.tiled_bins_ptr = metal_->tiled_bins_ptr;
  octx.col_bins_ptr = metal_->col_bins_ptr;
  octx.gh_ptr = metal_->gh_a_ptr;
  octx.packed_gh_ptr = metal_->packed_a_ptr;
  octx.indices_ptr = (used_data_indices_ != nullptr) ? metal_->indices_a_ptr : nullptr;

  octx.train_data = train_data_;
  octx.config = config_;
  octx.col_sampler = &col_sampler_;
  octx.oblivious_cegb = &oblivious_cegb_;

  octx.gradients = gradients;
  octx.hessians = hessians;

  octx.num_data = num_data_;
  octx.n_used = leaf_count_[0];
  octx.n_pad = n_pad_;
  octx.gpu_num_features = gpu_num_features_;
  octx.fg_count = fg_count_;
  octx.has_col_bins = has_col_bins_;
  octx.has_bag = (used_data_indices_ != nullptr);
  octx.is_constant_hessian = is_constant_hessian_;
  octx.use_i32_hist = use_i32_hist_;
  octx.use_packed16 = use_packed16_;
  octx.gh_by_pos = gh_by_pos;

  octx.inv_scale_g = inv_scale_g_;
  octx.inv_scale_h = inv_scale_h_;
  octx.root_sum_g = leaf_states_[0].sum_grad;
  octx.root_sum_h = leaf_states_[0].sum_hess;
  octx.tree_idx = oblivious_tree_counter_++;

  octx.gpu_to_feat = &gpu_to_feat_;
  octx.wide_feats = &wide_feats_;
  octx.wide_cols = &wide_cols_;
  octx.is_feat_used = &is_feat_used;
  octx.active_gpu_feats = &active_gpu_feats;
  octx.cat_act_indices = &cat_act_indices;
  octx.active_wide_feats = &active_wide_feats;

  octx.profile_enabled = prof_.enabled;
  octx.prof_gpu_cb_us = &prof_.gpu_cb_us;
  octx.prof_cb_count = &prof_.cb_count;

  int actual_depth = 0;
  oblivious_trainer_->Train(octx, tree.get(), &actual_depth);
  last_tree_oblivious_ = true;
  oblivious_indices_materialized_ = false;
  Log::Debug("MetalTreeLearner trained oblivious tree with leaves = %d and depth = %d",
             tree->num_leaves(), actual_depth);
  return tree.release();
}

Tree* MetalTreeLearner::Train(const score_t* gradients, const score_t* hessians, bool is_first_tree) {
  if (wide_learner_ != nullptr) {
    gradients_ = gradients;
    hessians_ = hessians;
    tree_counter_++;
    if (has_next_tree_feature_sample_) {
      col_sampler_.SetByTreeSample(next_tree_feature_sample_);
      has_next_tree_feature_sample_ = false;
    } else {
      col_sampler_.ResetByTree();
    }
    return wide_learner_->Train(gradients, hessians, &col_sampler_);
  }
  gradients_ = gradients;
  hessians_ = hessians;
  tree_counter_++;
  honest_est_active_ = false;
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;

  struct ResetEfOverrideGuard {
    int* slot;
    ~ResetEfOverrideGuard() { *slot = -1; }
  } ef_reset_guard{&ef_class_override_};

  const data_size_t* saved_used_indices = used_data_indices_;
  const data_size_t saved_used_count = used_data_count_;
  struct RestoreUsedGuard {
    const data_size_t** ptr_ref;
    data_size_t* cnt_ref;
    const data_size_t* orig_ptr;
    data_size_t orig_cnt;
    bool active = false;
    ~RestoreUsedGuard() {
      if (active) {
        *ptr_ref = orig_ptr;
        *cnt_ref = orig_cnt;
      }
    }
  } restore_used_guard{&used_data_indices_, &used_data_count_, saved_used_indices, saved_used_count, false};

  bool honest_for_this_tree = false;
  if (config_->honest) {
    const data_size_t active_cnt = (honest_orig_used_indices_ != nullptr) ? honest_orig_num_used_ : num_data_;
    const uint64_t sep_id = config_->honest_fixed_separation ? 0ULL : honest_tree_counter_;
    ++honest_tree_counter_;
    const bool use_fixed_cache =
        config_->honest_fixed_separation && (honest_orig_used_indices_ == nullptr) &&
        honest_fixed_cache_valid_ &&
        honest_fixed_cache_seed_ == config_->honest_seed &&
        honest_fixed_cache_ratio_ == config_->honest_ratio_leaf_examples;
    if (use_fixed_cache) {
      honest_struct_indices_ = honest_fixed_struct_;
      honest_est_indices_ = honest_fixed_est_;
    } else {
      honest_struct_indices_.clear();
      honest_est_indices_.clear();
      if (active_cnt >= 2) {
        const uint64_t key_base = HonestMix64Metal(
            (static_cast<uint64_t>(static_cast<uint32_t>(config_->honest_seed)) << 32) ^
            (sep_id * 0x517cc1b727220a95ULL) ^ 0x243f6a8885a308d3ULL);
        const long double scaled =
            static_cast<long double>(config_->honest_ratio_leaf_examples) * 18446744073709551616.0L;
        const uint64_t est_thresh = (scaled >= 18446744073709551615.0L)
                                        ? UINT64_MAX
                                        : static_cast<uint64_t>(scaled);
        const bool gpu_split_ok =
            (leaf_ops_ != nullptr) &&
            leaf_ops_->HonestSplitIndices(
                honest_orig_used_indices_, active_cnt, key_base, est_thresh,
                &honest_struct_indices_, &honest_est_indices_);
        if (!gpu_split_ok) {
          honest_struct_indices_.reserve(static_cast<size_t>(active_cnt));
          honest_est_indices_.reserve(static_cast<size_t>(active_cnt));
          for (data_size_t i = 0; i < active_cnt; ++i) {
            const data_size_t row = (honest_orig_used_indices_ != nullptr) ? honest_orig_used_indices_[i] : i;
            const uint64_t h = HonestMix64Metal(key_base ^ (static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL));
            if (h < est_thresh) {
              honest_est_indices_.push_back(row);
            } else {
              honest_struct_indices_.push_back(row);
            }
          }
        }
      }
      if (config_->honest_fixed_separation && honest_orig_used_indices_ == nullptr) {
        honest_fixed_struct_ = honest_struct_indices_;
        honest_fixed_est_ = honest_est_indices_;
        honest_fixed_cache_seed_ = config_->honest_seed;
        honest_fixed_cache_ratio_ = config_->honest_ratio_leaf_examples;
        honest_fixed_cache_valid_ = true;
      }
    }
    if (!honest_struct_indices_.empty() && !honest_est_indices_.empty()) {
      used_data_indices_ = honest_struct_indices_.data();
      used_data_count_ = static_cast<data_size_t>(honest_struct_indices_.size());
      restore_used_guard.active = true;
      honest_for_this_tree = true;
    }
  }

  ++missing_policy_tree_counter_;

  if (has_next_tree_feature_sample_) {
    col_sampler_.SetByTreeSample(next_tree_feature_sample_);
    has_next_tree_feature_sample_ = false;
  } else {
    col_sampler_.ResetByTree();
  }
  std::vector<int8_t> is_feat_used = col_sampler_.is_feature_used_bytree();
  if (forced_split_json_ != nullptr) {
    for (int f : FindAllForceFeatures(*forced_split_json_)) {
      if (f >= 0) is_feat_used[f] = 1;
    }
  }

  std::vector<uint32_t> active_gpu_feats;
  std::vector<uint32_t> cat_act_indices;
  std::vector<int> active_wide_feats;
  PrepareTreeFeatureAndRootState(
      is_feat_used, &active_gpu_feats, &cat_act_indices, &active_wide_feats);

  auto finalize_tree = [&](Tree* tree_ptr, int* cur_depth_ptr, bool allow_quant_renew) {
    ApplyPostPruneIfNeeded(tree_ptr, cur_depth_ptr);
    if (allow_quant_renew && config_->use_quantized_grad && config_->quant_train_renew_leaf &&
        !honest_for_this_tree && tree_ptr->num_leaves() > 1) {
      RenewQuantizedLeafOutputsMetal(tree_ptr);
    }
    if (honest_for_this_tree) {
      const data_size_t n_est = static_cast<data_size_t>(honest_est_indices_.size());
      const int n_leaves = tree_ptr->num_leaves();
      std::vector<double> lg(static_cast<size_t>(n_leaves), 0.0);
      std::vector<double> lh(static_cast<size_t>(n_leaves), 0.0);
      std::vector<data_size_t> lc(static_cast<size_t>(n_leaves), 0);
      const bool gpu_routed =
          (leaf_ops_ != nullptr && has_col_bins_ && metal_->col_bins != nil &&
           !has_sparse_cols_ && !has_subbyte_cols_) &&
          leaf_ops_->HonestRouteAndReduce(
              tree_ptr, train_data_, (__bridge void*)metal_->col_bins,
              feat_to_gpu_, n_pad_, honest_est_indices_.data(), n_est,
              gradients, hessians, num_data_, &honest_est_leaf_ids_, &lg, &lh, &lc);
      if (!gpu_routed) {
        honest_est_leaf_ids_.resize(static_cast<size_t>(n_est));
        tree_ptr->GetLeafIndices(train_data_, honest_est_indices_.data(), n_est, honest_est_leaf_ids_.data());
        for (data_size_t i = 0; i < n_est; ++i) {
          const data_size_t row = honest_est_indices_[static_cast<size_t>(i)];
          const int leaf = honest_est_leaf_ids_[static_cast<size_t>(i)];
          lg[static_cast<size_t>(leaf)] += static_cast<double>(gradients[row]);
          lh[static_cast<size_t>(leaf)] += (hessians != nullptr) ? static_cast<double>(hessians[row]) : 1.0;
          ++lc[static_cast<size_t>(leaf)];
        }
      }
      const double l1 = config_->lambda_l1;
      const double l2 = config_->lambda_l2;
      const double max_delta = config_->max_delta_step;
      const double ps = config_->path_smooth;
      if (n_leaves == 1) {
        if (lc[0] > 0) {
          tree_ptr->SetLeafOutput(0, HonestLeafOutputMetal(lg[0], lh[0], lc[0], 0.0, l1, l2, max_delta, 0.0));
        }
      } else {
        const int n_nodes = n_leaves - 1;
        std::vector<int> topo;
        topo.reserve(static_cast<size_t>(n_nodes));
        topo.push_back(0);
        for (size_t idx = 0; idx < topo.size(); ++idx) {
          const int u = topo[idx];
          const int left_c = tree_ptr->left_child(u);
          const int right_c = tree_ptr->right_child(u);
          if (left_c >= 0) topo.push_back(left_c);
          if (right_c >= 0) topo.push_back(right_c);
        }
        std::vector<double> node_g(static_cast<size_t>(n_nodes), 0.0);
        std::vector<double> node_h(static_cast<size_t>(n_nodes), 0.0);
        std::vector<data_size_t> node_c(static_cast<size_t>(n_nodes), 0);
        for (int idx = static_cast<int>(topo.size()) - 1; idx >= 0; --idx) {
          const int u = topo[static_cast<size_t>(idx)];
          const int left_c = tree_ptr->left_child(u);
          const int right_c = tree_ptr->right_child(u);
          const double l_g = (left_c < 0) ? lg[static_cast<size_t>(~left_c)] : node_g[static_cast<size_t>(left_c)];
          const double l_h = (left_c < 0) ? lh[static_cast<size_t>(~left_c)] : node_h[static_cast<size_t>(left_c)];
          const data_size_t l_n = (left_c < 0) ? lc[static_cast<size_t>(~left_c)] : node_c[static_cast<size_t>(left_c)];
          const double r_g = (right_c < 0) ? lg[static_cast<size_t>(~right_c)] : node_g[static_cast<size_t>(right_c)];
          const double r_h = (right_c < 0) ? lh[static_cast<size_t>(~right_c)] : node_h[static_cast<size_t>(right_c)];
          const data_size_t r_n = (right_c < 0) ? lc[static_cast<size_t>(~right_c)] : node_c[static_cast<size_t>(right_c)];
          node_g[static_cast<size_t>(u)] = l_g + r_g;
          node_h[static_cast<size_t>(u)] = l_h + r_h;
          node_c[static_cast<size_t>(u)] = l_n + r_n;
        }
        std::vector<double> node_out(static_cast<size_t>(n_nodes), 0.0);
        for (size_t idx = 0; idx < topo.size(); ++idx) {
          const int u = topo[idx];
          const double parent_out = (u == 0) ? 0.0 : node_out[static_cast<size_t>(u)];
          const double cur_out = (node_c[static_cast<size_t>(u)] > 0)
              ? HonestLeafOutputMetal(node_g[static_cast<size_t>(u)], node_h[static_cast<size_t>(u)],
                                      node_c[static_cast<size_t>(u)], parent_out, l1, l2, max_delta,
                                      (u == 0) ? 0.0 : ps)
              : parent_out;
          node_out[static_cast<size_t>(u)] = cur_out;
          const int left_c = tree_ptr->left_child(u);
          const int right_c = tree_ptr->right_child(u);
          if (left_c >= 0) {
            node_out[static_cast<size_t>(left_c)] = cur_out;
          } else {
            const int leaf = ~left_c;
            const double out = (lc[static_cast<size_t>(leaf)] > 0)
                ? HonestLeafOutputMetal(lg[static_cast<size_t>(leaf)], lh[static_cast<size_t>(leaf)],
                                        lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
                : cur_out;
            tree_ptr->SetLeafOutput(leaf, out);
          }
          if (right_c >= 0) {
            node_out[static_cast<size_t>(right_c)] = cur_out;
          } else {
            const int leaf = ~right_c;
            const double out = (lc[static_cast<size_t>(leaf)] > 0)
                ? HonestLeafOutputMetal(lg[static_cast<size_t>(leaf)], lh[static_cast<size_t>(leaf)],
                                        lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
                : cur_out;
            tree_ptr->SetLeafOutput(leaf, out);
          }
        }
      }
      honest_est_active_ = true;
    }
    if (config_->linear_tree && adv_ != nullptr) {
      EnsureRootIndicesMaterialized();
      EnsureObliviousIndicesMaterialized(tree_ptr->num_leaves());
      const bool skip_first_linear = is_first_tree && !config_->linear_split_gain;
      adv_->FitLinearLeaves(tree_ptr, train_data_, config_, /*old_tree=*/nullptr,
                            gradients, hessians, skip_first_linear,
                            metal_->indices_ptr, leaf_begin_, leaf_count_,
                            is_constant_hessian_);
    }
  };

  // Dedicated oblivious (symmetric) tree growth path
  if (config_->tree_growth == std::string("oblivious")) {
    std::unique_ptr<Tree> ob_tree(TrainObliviousMetal(
        gradients, hessians, is_feat_used, active_gpu_feats, cat_act_indices, active_wide_feats));
    if (honest_for_this_tree || config_->linear_tree) {
      int ob_depth = 0;
      for (int i = 0; i < ob_tree->num_leaves(); ++i) {
        ob_depth = std::max(ob_depth, ob_tree->leaf_depth(i));
      }
      finalize_tree(ob_tree.get(), &ob_depth, false);
    }
    return ob_tree.release();
  }

  // Dedicated advanced mode paths (sparse_oblique, era_split_mode, linear_split_gain)
  if (config_->linear_tree && config_->linear_split_gain) {
    auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, true, true));
    Tree* tree_ptr = tree.get();
    root_implicit_iota_ = false;
    indices_sorted_per_leaf_ = false;
    metal_->indices_ptr = metal_->indices_a_ptr;
    const ColSampler pl_col_sampler_backup = col_sampler_;
    const bool metal_pl_ok =
        (leaf_ops_ != nullptr) &&
        leaf_ops_->TrainPiecewiseLinearMetal(
            train_data_, config_, &col_sampler_,
            gradients, hessians, /*is_constant_hessian=*/(hessians == nullptr),
            used_data_indices_, used_data_count_,
            metal_->indices_ptr, &leaf_begin_, &leaf_count_, tree_ptr,
            (__bridge void*)metal_->indices_a);
    if (!metal_pl_ok) {
      Log::Warning("MetalTreeLearner: linear_split_gain falling back to CPU (wide >256-bin feature or memory limit).");
      col_sampler_ = pl_col_sampler_backup;
      tree.reset(new Tree(config_->num_leaves, true, true));
      tree_ptr = tree.get();
      if (pl_trainer_ == nullptr) {
        pl_trainer_.reset(new PiecewiseLinearTreeCPU());
      }
      if (data_partition_ == nullptr ||
          data_partition_->num_leaves() < config_->num_leaves) {
        data_partition_.reset(new DataPartition(num_data_, config_->num_leaves));
      } else {
        data_partition_->ResetLeaves(config_->num_leaves);
      }
      data_partition_->SetUsedDataIndices(used_data_indices_, used_data_count_);
      data_partition_->Init();
      pl_trainer_->Train(train_data_, config_, &col_sampler_,
                         gradients, hessians, /*is_constant_hessian=*/(hessians == nullptr),
                         data_partition_.get(), tree_ptr);
      const int n_leaves_cpu = tree_ptr->num_leaves();
      for (int l = 0; l < n_leaves_cpu; ++l) {
        leaf_begin_[l] = data_partition_->leaf_begin(l);
        leaf_count_[l] = data_partition_->leaf_count(l);
        if (leaf_count_[l] > 0) {
          std::memcpy(metal_->indices_ptr + leaf_begin_[l],
                      data_partition_->indices() + leaf_begin_[l],
                      static_cast<size_t>(leaf_count_[l]) * sizeof(data_size_t));
        }
      }
    }
    const int n_leaves = tree_ptr->num_leaves();
    int cur_depth = 0;
    for (int i = 0; i < n_leaves; ++i) {
      cur_depth = std::max(cur_depth, tree_ptr->leaf_depth(i));
    }
    finalize_tree(tree_ptr, &cur_depth, false);
    return tree.release();
  }

  if (config_->split_axis == std::string("sparse_oblique") ||
      config_->era_split_mode != std::string("none")) {
    // Compute exact root sums directly without quantized gradient prep overhead.
    double root_g = 0.0;
    double root_h = 0.0;
    const data_size_t n_used = leaf_count_[0];
    if (root_implicit_iota_) {
      indices_sorted_per_leaf_ = true;
      for (data_size_t i = 0; i < n_used; ++i) {
        root_g += static_cast<double>(gradients[i]);
        root_h += static_cast<double>(hessians[i]);
      }
    } else {
      bool sorted = true;
      data_size_t prev = -1;
      for (data_size_t i = 0; i < n_used; ++i) {
        const data_size_t r = metal_->indices_a_ptr[i];
        if (r <= prev) sorted = false;
        prev = r;
        root_g += static_cast<double>(gradients[r]);
        root_h += static_cast<double>(hessians[r]);
      }
      indices_sorted_per_leaf_ = sorted;
    }
    leaf_states_[0].sum_grad = root_g;
    leaf_states_[0].sum_hess = root_h;
    auto tree = CreateInitializedRootTree();
    Tree* tree_ptr = tree.get();
    int cur_depth = 0;
    if (num_features_ > 0 && leaf_count_[0] >= 2 * config_->min_data_in_leaf &&
        config_->num_leaves > 1) {
      if (config_->split_axis == std::string("sparse_oblique")) {
        const uint64_t ob_tc = sparse_oblique_tree_counter_++;
        adv_->TrainSparseObliqueMetal(
            tree_ptr, train_data_, config_, &col_sampler_, ob_tc,
            gradients, hessians, is_constant_hessian_, root_g, root_h,
            (__bridge void*)metal_->indices_a, metal_->indices_a_ptr,
            scratch_indices_.data(), &leaf_begin_, &leaf_count_,
            &root_implicit_iota_, &indices_sorted_per_leaf_, &cur_depth);
      } else {
        adv_->TrainEraSplitMetal(
            tree_ptr, train_data_, config_, &col_sampler_,
            gradients, hessians, is_constant_hessian_, root_g, root_h,
            gpu_num_features_, n_pad_, has_col_bins_,
            feat_to_gpu_, gpu_to_feat_, wide_feats_, wide_cols_,
            (__bridge void*)metal_->col_bins, metal_->col_bins_ptr,
            (__bridge void*)metal_->indices_a, metal_->indices_a_ptr,
            scratch_indices_.data(), &leaf_begin_, &leaf_count_,
            &root_implicit_iota_, &indices_sorted_per_leaf_, &cur_depth);
      }
    }
    finalize_tree(tree_ptr, &cur_depth, false);
    return tree.release();
  }

  if (allocated_hist_leaves_ < config_->num_leaves || allocated_hist_i32_ != use_i32_hist_) {
    AllocateHistBuffers(config_->num_leaves);
  }

  const bool use_mc = !config_->monotone_constraints.empty();
  const bool use_mc_basic = use_mc && (config_->monotone_constraints_method == std::string("basic"));
  const bool use_mc_advanced = use_mc && (config_->monotone_constraints_method == std::string("advanced"));
  const bool use_cegb = (cegb_ != nullptr);
  const bool use_local_imp = (config_->missing_value_policy != std::string("default_direction"));
  const bool has_per_node_col = col_sampler_.node_sampling() ||
                                !config_->interaction_constraints_vector.empty();
  // Trees grown whole on the GPU draw the features of each node there, other trees on the host.
  const bool host_samples_nodes = has_per_node_col && !SamplesFeaturesByNode();
  const bool is_complete_depth_budget =
      config_->max_depth > 0 && config_->max_depth <= 20 &&
      ((1ULL << config_->max_depth) <= static_cast<uint64_t>(config_->num_leaves) + 1ULL);
  const bool allow_level_batch =
      !use_mc && !use_cegb && (forced_split_json_ == nullptr) &&
      is_complete_depth_budget;
  const bool has_gpu_active = !active_gpu_feats.empty();
  const bool has_cat_active = !cat_act_indices.empty();

  const bool allow_complete_device_tree =
      !has_sparse_cols_ &&
      !has_subbyte_cols_ &&
      !use_local_imp &&
      (!use_mc || use_mc_basic) &&
      !use_cegb &&
      (forced_split_json_ == nullptr) &&
      !host_samples_nodes &&
      active_wide_feats.empty() &&
      has_gpu_active &&
      GrowsByLevels();

  // Guard single-CB selective leaf-wise growth against macOS GPU command-buffer
  // watchdog timeouts on extreme row * feature * leaf workloads (falls back to
  // short-CB hybrid growth above 250B row-feature-splits per tree).
  constexpr uint64_t kMaxSelectiveDeviceTreeWork = 250000000000ULL;
  const uint64_t selective_per_split_work =
      static_cast<uint64_t>(std::max<data_size_t>(0, leaf_count_[0])) *
      static_cast<uint64_t>(active_gpu_feats.size());
  const uint64_t selective_max_splits =
      static_cast<uint64_t>(std::max(1, config_->num_leaves - 1));
  const bool selective_within_cb_budget =
      (selective_per_split_work == 0ULL) ||
      (selective_max_splits <= kMaxSelectiveDeviceTreeWork / selective_per_split_work);

  const bool allow_selective_device_tree =
      !has_sparse_cols_ &&
      !has_subbyte_cols_ &&
      !use_local_imp &&
      !allow_complete_device_tree &&
      (!use_mc || use_mc_basic) &&
      !use_cegb &&
      (forced_split_json_ == nullptr) &&
      !host_samples_nodes &&
      active_wide_feats.empty() &&
      has_gpu_active &&
      config_->num_leaves > 1 &&
      config_->num_leaves <= kMaxSelectiveDeviceTreeLeaves &&
      selective_within_cb_budget;

  const bool allow_device_tree_base = allow_complete_device_tree || allow_selective_device_tree;

  bool use_device_tree = false;
  PrepareTreeGradients(gradients, hessians, allow_device_tree_base, &use_device_tree);
  if (splits_wide_features_ && !use_device_tree) {
    // int64 histograms, say. The tree starts over with the same features.
    StopSplittingWideFeatures();
    next_tree_feature_sample_ = col_sampler_.used_feature_indices();
    has_next_tree_feature_sample_ = true;
    --tree_counter_;
    return Train(gradients, hessians, is_first_tree);
  }
  const bool use_complete_device_tree = use_device_tree && allow_complete_device_tree;
  const bool use_selective_device_tree = use_device_tree && allow_selective_device_tree;

  const bool skip_gpu_split = use_mc_advanced || use_cegb;
  const bool gpu_cat_split_valid =
      (!skip_gpu_split && use_i32_hist_ && has_gpu_active);
  const bool use_gpu_argmax = !skip_gpu_split && !has_per_node_col && has_gpu_active &&
                              (!has_cat_active || gpu_cat_split_valid);

  auto tree = CreateInitializedRootTree();
  Tree* tree_ptr = tree.get();

  if (num_features_ == 0 || leaf_count_[0] < 2 * config_->min_data_in_leaf ||
      config_->num_leaves <= 1) {
    int cur_depth = 0;
    finalize_tree(tree_ptr, &cur_depth, true);
    return tree.release();
  }

  if (use_complete_device_tree || use_selective_device_tree) {
    int cur_depth = 0;
    if (use_complete_device_tree) {
      RunCompleteDeviceTree(tree_ptr, active_gpu_feats, cat_act_indices, &cur_depth);
    } else {
      RunSelectiveDeviceTree(tree_ptr, active_gpu_feats, cat_act_indices, &cur_depth);
    }
    finalize_tree(tree_ptr, &cur_depth, true);
    Log::Debug("MetalTreeLearner trained %s device tree with leaves = %d and depth = %d",
               use_complete_device_tree ? "complete" : "selective",
               tree_ptr->num_leaves(), cur_depth);
    return tree.release();
  }

  // Root histogram + compact gather + split evaluation in 1 CB
  std::vector<int> frontier = {0};
  {
    std::vector<int> compute_leaves = {0};
    std::vector<std::pair<int, int>> no_sub;
    RunGpuHistAndSplit(compute_leaves, no_sub, frontier, active_gpu_feats, cat_act_indices,
                       compact_active_, skip_gpu_split, use_gpu_argmax);
    EvaluateCpuAndReduceSplits(frontier, active_gpu_feats, active_wide_feats, tree_ptr,
                               !skip_gpu_split && has_gpu_active, gpu_cat_split_valid, use_gpu_argmax);
  }

  int cur_depth = 1;
  if (forced_split_json_ != nullptr) {
    ApplyForcedSplits(tree_ptr, active_gpu_feats, cat_act_indices, active_wide_feats,
                      skip_gpu_split, gpu_cat_split_valid, use_gpu_argmax, &cur_depth);
  }
  // Phase 1: Level-Batched GPU Growth (only when max_depth <= 20 and 2^max_depth <= num_leaves + 1)
  while (allow_level_batch && !frontier.empty() &&
         (tree_ptr->num_leaves() + static_cast<int>(frontier.size()) <= config_->num_leaves)) {
    std::vector<int> leaves_to_split;
    leaves_to_split.reserve(frontier.size());
    for (int lid : frontier) {
      const SplitInfo& si = best_split_per_leaf_[lid];
      if (si.gain > 0.0 && (config_->max_depth <= 0 || leaf_states_[lid].depth < config_->max_depth)) {
        leaves_to_split.push_back(lid);
      } else {
        best_split_per_leaf_[lid].gain = kMinScore;
      }
    }
    if (leaves_to_split.empty()) {
      frontier.clear();
      break;
    }

    const size_t K = leaves_to_split.size();
    std::vector<int> right_leaves(K);
    std::vector<uint8_t> split_ok;
    int base_next_id = tree_ptr->NextLeafId();
    for (size_t i = 0; i < K; ++i) {
      right_leaves[i] = base_next_id + static_cast<int>(i);
    }
    PartitionLevelBatch(leaves_to_split, right_leaves, &split_ok);

    std::vector<int> next_compute_leaves;
    std::vector<std::pair<int, int>> next_sub_pairs;
    std::vector<int> next_eval_leaves;
    next_compute_leaves.reserve(K);
    next_sub_pairs.reserve(K);
    next_eval_leaves.reserve(2 * K);

    auto t_cm0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (size_t i = 0; i < K; ++i) {
      int best_leaf = leaves_to_split[i];
      if (split_ok[i] == 0u) {
        best_split_per_leaf_[best_leaf].gain = kMinScore;
        continue;
      }
      int temp_right = right_leaves[i];
      data_size_t lc = leaf_count_[best_leaf];
      data_size_t rc = leaf_count_[temp_right];
      data_size_t r_begin = leaf_begin_[temp_right];

      SplitInfo& si = best_split_per_leaf_[best_leaf];
      int inner_f = train_data_->InnerFeatureIndex(si.feature);
      bool is_num = (train_data_->FeatureBinMapper(inner_f)->bin_type() == BinType::NumericalBin);
      int actual_right = -1;
      if (is_num) {
        double threshold_double = train_data_->RealThreshold(inner_f, si.threshold);
        actual_right = tree_ptr->Split(
            best_leaf, inner_f, si.feature, si.threshold, threshold_double,
            si.left_output, si.right_output, lc, rc,
            si.left_sum_hessian, si.right_sum_hessian,
            static_cast<float>(si.gain + config_->min_gain_to_split),
            train_data_->FeatureBinMapper(inner_f)->missing_type(),
            si.default_left);
      } else {
        std::vector<uint32_t> cat_bitset_inner =
            Common::ConstructBitset(si.cat_threshold.data(), si.num_cat_threshold);
        std::vector<int> threshold_int(si.num_cat_threshold);
        for (int c = 0; c < si.num_cat_threshold; ++c) {
          threshold_int[c] = static_cast<int>(train_data_->RealThreshold(inner_f, si.cat_threshold[c]));
        }
        std::vector<uint32_t> cat_bitset = Common::ConstructBitset(
            threshold_int.data(), si.num_cat_threshold);
        actual_right = tree_ptr->SplitCategorical(
            best_leaf, inner_f, si.feature,
            cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
            cat_bitset.data(), static_cast<int>(cat_bitset.size()),
            si.left_output, si.right_output, lc, rc,
            si.left_sum_hessian, si.right_sum_hessian,
            static_cast<float>(si.gain + config_->min_gain_to_split),
            train_data_->FeatureBinMapper(inner_f)->missing_type());
      }
      col_sampler_.SplitNode(best_leaf, actual_right);
      leaf_begin_[actual_right] = r_begin;
      leaf_count_[actual_right] = rc;
      if (has_sparse_cols_ && actual_right != temp_right) {
        const data_size_t* ridx = metal_->indices_ptr + r_begin;
        int32_t* rlid = metal_->row_leaf_id_ptr;
        for (data_size_t ri = 0; ri < rc; ++ri) {
          rlid[ridx[ri]] = actual_right;
        }
        leaf_states_[actual_right].sum_grad_q = leaf_states_[temp_right].sum_grad_q;
        leaf_states_[actual_right].sum_hess_q = leaf_states_[temp_right].sum_hess_q;
      }

      cur_depth = std::max(cur_depth, tree_ptr->leaf_depth(best_leaf));
      const int parent_slot = leaf_states_[best_leaf].hist_slot;
      const int parent_depth = leaf_states_[best_leaf].depth;

      leaf_states_[best_leaf].sum_grad = si.left_sum_gradient;
      leaf_states_[best_leaf].sum_hess = si.left_sum_hessian;
      leaf_states_[best_leaf].output = si.left_output;
      leaf_states_[best_leaf].parent_output = si.left_output;
      leaf_states_[best_leaf].depth = parent_depth + 1;

      leaf_states_[actual_right].sum_grad = si.right_sum_gradient;
      leaf_states_[actual_right].sum_hess = si.right_sum_hessian;
      leaf_states_[actual_right].output = si.right_output;
      leaf_states_[actual_right].parent_output = si.right_output;
      leaf_states_[actual_right].depth = parent_depth + 1;

      int smaller_leaf, larger_leaf;
      if (lc < rc) {
        smaller_leaf = best_leaf;
        larger_leaf = actual_right;
        leaf_states_[actual_right].hist_slot = parent_slot;
        leaf_states_[best_leaf].hist_slot = actual_right;
      } else {
        smaller_leaf = actual_right;
        larger_leaf = best_leaf;
        leaf_states_[best_leaf].hist_slot = parent_slot;
        leaf_states_[actual_right].hist_slot = actual_right;
      }

      if (config_->max_depth <= 0 || (parent_depth + 1) < config_->max_depth) {
        const bool small_splittable = (leaf_count_[smaller_leaf] >= 2 * config_->min_data_in_leaf);
        const bool large_splittable = (leaf_count_[larger_leaf] >= 2 * config_->min_data_in_leaf);
        if (small_splittable && large_splittable) {
          next_compute_leaves.push_back(smaller_leaf);
          next_sub_pairs.emplace_back(parent_slot, leaf_states_[smaller_leaf].hist_slot);
          next_eval_leaves.push_back(smaller_leaf);
          next_eval_leaves.push_back(larger_leaf);
        } else if (small_splittable) {
          next_compute_leaves.push_back(smaller_leaf);
          next_eval_leaves.push_back(smaller_leaf);
          best_split_per_leaf_[larger_leaf].gain = kMinScore;
        } else if (large_splittable) {
          next_compute_leaves.push_back(smaller_leaf);
          next_sub_pairs.emplace_back(parent_slot, leaf_states_[smaller_leaf].hist_slot);
          next_eval_leaves.push_back(larger_leaf);
          best_split_per_leaf_[smaller_leaf].gain = kMinScore;
        } else {
          best_split_per_leaf_[smaller_leaf].gain = kMinScore;
          best_split_per_leaf_[larger_leaf].gain = kMinScore;
        }
      } else {
        best_split_per_leaf_[smaller_leaf].gain = kMinScore;
        best_split_per_leaf_[larger_leaf].gain = kMinScore;
      }
    }
    if (prof_.enabled) {
      prof_.tree_commit_us += ElapsedUs(t_cm0);
    }

    if (!next_eval_leaves.empty()) {
      RunGpuHistAndSplit(next_compute_leaves, next_sub_pairs, next_eval_leaves,
                         active_gpu_feats, cat_act_indices, false, skip_gpu_split, use_gpu_argmax);
      EvaluateCpuAndReduceSplits(next_eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, !skip_gpu_split && has_gpu_active,
                                 gpu_cat_split_valid, use_gpu_argmax);
    }
    frontier = std::move(next_eval_leaves);
  }

  // Phase 2: Leaf-wise growth for remaining splits (or when MC / CEGB / extra_trees is active)
  while (tree_ptr->num_leaves() < config_->num_leaves) {
    int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
    if (best_leaf < 0 || !(best_split_per_leaf_[best_leaf].gain > 0.0)) {
      break;
    }
    int left_leaf = -1, right_leaf = -1;
    bool did_split = false;
    std::vector<int> leaves_need_update;
    ApplySingleLeafSplit(tree_ptr, best_leaf, &left_leaf, &right_leaf, &did_split, &leaves_need_update);
    if (!did_split) {
      continue;
    }
    if (use_mc && !leaves_need_update.empty()) {
      std::sort(leaves_need_update.begin(), leaves_need_update.end());
      leaves_need_update.erase(std::unique(leaves_need_update.begin(), leaves_need_update.end()),
                               leaves_need_update.end());
      std::vector<int> mc_leaves;
      mc_leaves.reserve(leaves_need_update.size());
      for (int l : leaves_need_update) {
        if (l >= 0 && l < tree_ptr->num_leaves() && l != left_leaf && l != right_leaf &&
            best_split_per_leaf_[l].gain > kMinScore) {
          mc_leaves.push_back(l);
        }
      }
      if (!mc_leaves.empty()) {
        if (!skip_gpu_split && has_gpu_active &&
            mc_leaves.size() * active_gpu_feats.size() >= 128) {
          std::vector<int> no_compute;
          std::vector<std::pair<int, int>> no_sub;
          RunGpuHistAndSplit(no_compute, no_sub, mc_leaves, active_gpu_feats, cat_act_indices,
                             false, false, use_gpu_argmax);
          EvaluateCpuAndReduceSplits(mc_leaves, active_gpu_feats, active_wide_feats,
                                     tree_ptr, true, gpu_cat_split_valid, use_gpu_argmax);
        } else {
          EvaluateCpuAndReduceSplits(mc_leaves, active_gpu_feats, active_wide_feats,
                                     tree_ptr, false, false, false);
        }
      }
    }
    cur_depth = std::max(cur_depth, tree_ptr->leaf_depth(left_leaf));

    if (tree_ptr->num_leaves() >= config_->num_leaves) {
      break;
    }

    const int d = leaf_states_[left_leaf].depth;
    if (config_->max_depth > 0 && d >= config_->max_depth) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }

    const bool lc_ok = (leaf_count_[left_leaf] >= 2 * config_->min_data_in_leaf);
    const bool rc_ok = (leaf_count_[right_leaf] >= 2 * config_->min_data_in_leaf);
    if (!lc_ok && !rc_ok) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      best_split_per_leaf_[right_leaf].gain = kMinScore;
      continue;
    }

    int smaller_leaf = (leaf_count_[left_leaf] < leaf_count_[right_leaf]) ? left_leaf : right_leaf;
    int larger_leaf = (smaller_leaf == left_leaf) ? right_leaf : left_leaf;
    const bool need_sub = (smaller_leaf == left_leaf) ? rc_ok : lc_ok;
    std::vector<int> eval_leaves;
    if (lc_ok) eval_leaves.push_back(left_leaf);
    else best_split_per_leaf_[left_leaf].gain = kMinScore;
    if (rc_ok) eval_leaves.push_back(right_leaf);
    else best_split_per_leaf_[right_leaf].gain = kMinScore;

    uint64_t work = 0ULL;
    if (has_sparse_cols_) {
      const uint32_t sparse_end = num_dense_gpu_features_ + num_sparse_gpu_features_;
      const uint64_t scnt = static_cast<uint64_t>(leaf_count_[smaller_leaf]);
      const uint64_t bsearch_cap = scnt * 16ULL;
      for (uint32_t g : active_gpu_feats) {
        if (g >= num_dense_gpu_features_ && g < sparse_end) {
          work += std::min<uint64_t>(sparse_col_nnz_[g - num_dense_gpu_features_], bsearch_cap);
        } else {
          work += scnt;
        }
      }
    } else {
      work = static_cast<uint64_t>(leaf_count_[smaller_leaf]) *
             static_cast<uint64_t>(active_gpu_feats.size());
    }
    if (work < 200000ULL) {
      RunCpuHistAndSub(smaller_leaf, leaf_states_[larger_leaf].hist_slot, need_sub, active_gpu_feats);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, false, false, false);
    } else {
      std::vector<int> compute_leaves = {smaller_leaf};
      std::vector<std::pair<int, int>> sub_pairs;
      if (need_sub) {
        sub_pairs.emplace_back(leaf_states_[larger_leaf].hist_slot, leaf_states_[smaller_leaf].hist_slot);
      }
      RunGpuHistAndSplit(compute_leaves, sub_pairs, eval_leaves, active_gpu_feats, cat_act_indices,
                         false, skip_gpu_split, use_gpu_argmax);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, !skip_gpu_split && has_gpu_active, gpu_cat_split_valid, use_gpu_argmax);
    }
  }

  finalize_tree(tree_ptr, &cur_depth, true);

  Log::Debug("MetalTreeLearner trained tree with leaves = %d and depth = %d",
             tree_ptr->num_leaves(), cur_depth);
  return tree.release();
}

void MetalTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score) const {
  if (wide_learner_ != nullptr) {
    wide_learner_->AddPredictionToScore(tree, out_score);
    return;
  }
  auto t0 = prof_.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (tree->is_linear() && adv_ != nullptr) {
    EnsureRootIndicesMaterialized();
    EnsureObliviousIndicesMaterialized(tree->num_leaves());
    adv_->AddLinearPredictionToScore(tree, train_data_, metal_->indices_ptr,
                                     leaf_begin_, leaf_count_, out_score);
    if (prof_.enabled) prof_.add_pred_us += ElapsedUs(t0);
    return;
  }

  auto add_honest_est = [&]() {
    if (!honest_est_active_ || honest_est_indices_.empty()) return;
    const data_size_t n_est = static_cast<data_size_t>(honest_est_indices_.size());
    const data_size_t* est_idx = honest_est_indices_.data();
    const int* est_leaf = honest_est_leaf_ids_.data();
    const int nthreads_est = std::max(1, OMP_NUM_THREADS());
    #pragma omp parallel for num_threads(nthreads_est) schedule(static, 2048) if (n_est >= 4096)
    for (data_size_t i = 0; i < n_est; ++i) {
      out_score[est_idx[i]] += static_cast<double>(tree->LeafOutput(est_leaf[i]));
    }
  };

  if (last_tree_oblivious_ && !oblivious_indices_materialized_ && oblivious_trainer_ != nullptr) {
    oblivious_trainer_->AddPredictionToScore(tree, out_score);
    add_honest_est();
    if (prof_.enabled) prof_.add_pred_us += ElapsedUs(t0);
    return;
  }
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 1) {
    const double val = static_cast<double>(tree->LeafOutput(0));
    if (used_data_indices_ == nullptr) {
      const int nthreads = std::max(1, OMP_NUM_THREADS());
      #pragma omp parallel for num_threads(nthreads) schedule(static) if (num_data_ >= 4096)
      for (data_size_t chunk = 0; chunk < num_data_; chunk += 2048) {
        const data_size_t end = std::min(chunk + 2048, num_data_);
        data_size_t i = chunk;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float64x2_t vval = vdupq_n_f64(val);
        for (; i + 8 <= end; i += 8) {
          vst1q_f64(out_score + i, vaddq_f64(vld1q_f64(out_score + i), vval));
          vst1q_f64(out_score + i + 2, vaddq_f64(vld1q_f64(out_score + i + 2), vval));
          vst1q_f64(out_score + i + 4, vaddq_f64(vld1q_f64(out_score + i + 4), vval));
          vst1q_f64(out_score + i + 6, vaddq_f64(vld1q_f64(out_score + i + 6), vval));
        }
#endif
        for (; i < end; ++i) {
          out_score[i] += val;
        }
      }
    } else {
      for (data_size_t i = 0; i < used_data_count_; ++i) {
        out_score[used_data_indices_[i]] += val;
      }
    }
    // Note: when honest_est_active_ is true, used_data_indices_ was restored to the full bag
    // (covering both struct and est rows), so we must NOT call add_honest_est() here.
    if (prof_.enabled) prof_.add_pred_us += ElapsedUs(t0);
    return;
  }

  data_size_t total_rows = 0;
  for (int i = 0; i < num_leaves; ++i) {
    total_rows += leaf_count_[i];
  }
  if (total_rows <= 0) {
    add_honest_est();
    if (prof_.enabled) prof_.add_pred_us += ElapsedUs(t0);
    return;
  }
  const data_size_t* indices = metal_->indices_ptr;
  auto add_leaf_chunk = [out_score](const data_size_t* idx, data_size_t cnt, double output) {
    constexpr data_size_t kPrefetchDist = 24;
    const data_size_t pf_end = (cnt > kPrefetchDist) ? (cnt - kPrefetchDist) : 0;
    data_size_t j = 0;
    for (; j + 4 <= pf_end; j += 4) {
#if defined(__clang__) || defined(__GNUC__)
      __builtin_prefetch(out_score + idx[j + kPrefetchDist], 1, 3);
      __builtin_prefetch(out_score + idx[j + kPrefetchDist + 1], 1, 3);
      __builtin_prefetch(out_score + idx[j + kPrefetchDist + 2], 1, 3);
      __builtin_prefetch(out_score + idx[j + kPrefetchDist + 3], 1, 3);
#endif
      out_score[idx[j]] += output;
      out_score[idx[j + 1]] += output;
      out_score[idx[j + 2]] += output;
      out_score[idx[j + 3]] += output;
    }
    for (; j < cnt; ++j) {
      out_score[idx[j]] += output;
    }
  };

  const int num_threads = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 1 || total_rows < 4096) {
    for (int i = 0; i < num_leaves; ++i) {
      if (leaf_count_[i] > 0) {
        add_leaf_chunk(indices + leaf_begin_[i], leaf_count_[i], static_cast<double>(tree->LeafOutput(i)));
      }
    }
    add_honest_est();
    if (prof_.enabled) prof_.add_pred_us += ElapsedUs(t0);
    return;
  }

  // Cache-line-disjoint row-range striped scatter when per-leaf indices are ascending:
  // each OpenMP thread exclusively owns a 128-byte-aligned slice of out_score[],
  // eliminating cross-core MESI cache-line ping-pong on large datasets (1M+ rows).
  if (indices_sorted_per_leaf_ && total_rows >= 8192 && num_leaves <= 1024) {
    std::vector<double> leaf_outputs(static_cast<size_t>(num_leaves));
    for (int i = 0; i < num_leaves; ++i) {
      leaf_outputs[static_cast<size_t>(i)] = static_cast<double>(tree->LeafOutput(i));
    }
    const data_size_t n_rows_space = num_data_;
    #pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      const data_size_t raw_lo = static_cast<data_size_t>((static_cast<int64_t>(tid) * n_rows_space) / nt);
      const data_size_t raw_hi = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * n_rows_space) / nt);
      // Align stripe boundaries to 16 doubles (128B Apple Silicon cache line).
      const data_size_t r_lo = (tid == 0) ? 0 : ((raw_lo + 15) & ~static_cast<data_size_t>(15));
      const data_size_t r_hi = (tid + 1 == nt) ? n_rows_space : ((raw_hi + 15) & ~static_cast<data_size_t>(15));
      if (r_lo < r_hi) {
        for (int l = 0; l < num_leaves; ++l) {
          const data_size_t cnt = leaf_count_[l];
          if (cnt <= 0) continue;
          const data_size_t* base = indices + leaf_begin_[l];
          const data_size_t* end_ptr = base + cnt;
          if (base[cnt - 1] < r_lo || base[0] >= r_hi) continue;
          const data_size_t* lo_ptr = std::lower_bound(base, end_ptr, r_lo);
          const data_size_t* hi_ptr = std::lower_bound(lo_ptr, end_ptr, r_hi);
          const data_size_t sub_cnt = static_cast<data_size_t>(hi_ptr - lo_ptr);
          if (sub_cnt > 0) {
            add_leaf_chunk(lo_ptr, sub_cnt, leaf_outputs[static_cast<size_t>(l)]);
          }
        }
      }
    }
    add_honest_est();
    if (prof_.enabled) {
      prof_.add_pred_us += ElapsedUs(t0);
    }
    return;
  }

  const int64_t target_chunks = static_cast<int64_t>(num_threads) * 4;
  const data_size_t chunk_size = static_cast<data_size_t>(
      std::max<int64_t>(512, std::min<int64_t>(4096, (total_rows + target_chunks - 1) / target_chunks)));
  struct LeafChunk {
    const data_size_t* idx;
    data_size_t cnt;
    double output;
  };
  std::vector<LeafChunk> chunks;
  chunks.reserve(static_cast<size_t>(num_leaves) * 2);
  for (int i = 0; i < num_leaves; ++i) {
    data_size_t cnt = leaf_count_[i];
    if (cnt <= 0) continue;
    const data_size_t* base = indices + leaf_begin_[i];
    const double output = static_cast<double>(tree->LeafOutput(i));
    if (cnt <= chunk_size) {
      chunks.push_back({base, cnt, output});
    } else {
      data_size_t n_sub = (cnt + chunk_size - 1) / chunk_size;
      data_size_t sub_size = (cnt + n_sub - 1) / n_sub;
      data_size_t rem = cnt;
      const data_size_t* ptr = base;
      while (rem > 0) {
        data_size_t step = std::min(sub_size, rem);
        chunks.push_back({ptr, step, output});
        ptr += step;
        rem -= step;
      }
    }
  }
  const int64_t nchunks = static_cast<int64_t>(chunks.size());
  #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
  for (int64_t c = 0; c < nchunks; ++c) {
    add_leaf_chunk(chunks[c].idx, chunks[c].cnt, chunks[c].output);
  }
  add_honest_est();
  if (prof_.enabled) {
    prof_.add_pred_us += ElapsedUs(t0);
  }
}

void MetalTreeLearner::RenewTreeOutput(
    Tree* tree, const ObjectiveFunction* obj,
    std::function<double(const label_t*, int)> residual_getter,
    data_size_t total_num_data, const data_size_t* bag_indices,
    data_size_t bag_cnt, const double* train_score) const {
  RenewTreeOutputForClass(0, tree, obj, residual_getter, total_num_data, bag_indices, bag_cnt, train_score);
}

void MetalTreeLearner::RenewTreeOutputForClass(
    int class_id, Tree* tree, const ObjectiveFunction* obj,
    std::function<double(const label_t*, int)> residual_getter,
    data_size_t total_num_data, const data_size_t* bag_indices,
    data_size_t bag_cnt, const double* train_score) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  if (obj != nullptr && obj->IsRenewTreeOutput()) {
    EnsureRootIndicesMaterialized();
    EnsureObliviousIndicesMaterialized(tree->num_leaves());
    const data_size_t* bag_mapper = nullptr;
    if (total_num_data != num_data_) {
      CHECK_EQ(bag_cnt, num_data_);
      bag_mapper = bag_indices;
    }
    if (honest_est_active_ && !honest_est_indices_.empty()) {
      const int n_leaves = tree->num_leaves();
      std::vector<std::vector<data_size_t>> est_by_leaf(static_cast<size_t>(n_leaves));
      for (size_t k = 0; k < honest_est_indices_.size(); ++k) {
        if (obj->HasLabelledRow(&honest_est_indices_[k], bag_mapper, 1)) {
          est_by_leaf[static_cast<size_t>(honest_est_leaf_ids_[k])].push_back(honest_est_indices_[k]);
        }
      }
      std::vector<double> renewed_outputs(static_cast<size_t>(n_leaves), 0.0);
      std::vector<uint8_t> has_est(static_cast<size_t>(n_leaves), 0u);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < n_leaves; ++i) {
        const auto& rows = est_by_leaf[static_cast<size_t>(i)];
        if (!rows.empty()) {
          const double output = static_cast<double>(tree->LeafOutput(i));
          renewed_outputs[static_cast<size_t>(i)] = obj->RenewTreeOutputForClass(
              class_id, output, residual_getter, rows.data(), bag_mapper, static_cast<data_size_t>(rows.size()));
          has_est[static_cast<size_t>(i)] = 1u;
        }
      }
      bool has_empty_leaf = false;
      for (int i = 0; i < n_leaves; ++i) {
        if (has_est[static_cast<size_t>(i)] != 0u) {
          tree->SetLeafOutput(i, renewed_outputs[static_cast<size_t>(i)]);
        } else {
          has_empty_leaf = true;
        }
      }
      if (has_empty_leaf && n_leaves > 1) {
        const int n_nodes = n_leaves - 1;
        std::vector<int> node_parent(static_cast<size_t>(n_nodes), -1);
        std::vector<int> leaf_parent_arr(static_cast<size_t>(n_leaves), -1);
        std::vector<int> bfs;
        bfs.reserve(static_cast<size_t>(n_nodes));
        bfs.push_back(0);
        for (size_t idx = 0; idx < bfs.size(); ++idx) {
          const int u = bfs[idx];
          const int lc = tree->left_child(u);
          const int rc = tree->right_child(u);
          if (lc >= 0) {
            node_parent[static_cast<size_t>(lc)] = u;
            bfs.push_back(lc);
          } else {
            leaf_parent_arr[static_cast<size_t>(~lc)] = u;
          }
          if (rc >= 0) {
            node_parent[static_cast<size_t>(rc)] = u;
            bfs.push_back(rc);
          } else {
            leaf_parent_arr[static_cast<size_t>(~rc)] = u;
          }
        }
        std::vector<std::vector<data_size_t>> node_rows(static_cast<size_t>(n_nodes));
        for (int idx = static_cast<int>(bfs.size()) - 1; idx >= 0; --idx) {
          const int u = bfs[static_cast<size_t>(idx)];
          const int lc = tree->left_child(u);
          const int rc = tree->right_child(u);
          const auto& l_rows = (lc < 0) ? est_by_leaf[static_cast<size_t>(~lc)] : node_rows[static_cast<size_t>(lc)];
          const auto& r_rows = (rc < 0) ? est_by_leaf[static_cast<size_t>(~rc)] : node_rows[static_cast<size_t>(rc)];
          auto& dst = node_rows[static_cast<size_t>(u)];
          dst.reserve(l_rows.size() + r_rows.size());
          dst.insert(dst.end(), l_rows.begin(), l_rows.end());
          dst.insert(dst.end(), r_rows.begin(), r_rows.end());
        }
        for (int i = 0; i < n_leaves; ++i) {
          if (has_est[static_cast<size_t>(i)] != 0u) continue;
          int u = leaf_parent_arr[static_cast<size_t>(i)];
          while (u >= 0 && node_rows[static_cast<size_t>(u)].empty()) {
            u = node_parent[static_cast<size_t>(u)];
          }
          if (u >= 0 && !node_rows[static_cast<size_t>(u)].empty()) {
            const auto& rows = node_rows[static_cast<size_t>(u)];
            const double new_output = obj->RenewTreeOutputForClass(
                class_id, static_cast<double>(tree->LeafOutput(i)), residual_getter,
                rows.data(), bag_mapper, static_cast<data_size_t>(rows.size()));
            tree->SetLeafOutput(i, new_output);
          } else {
            tree->SetLeafOutput(i, 0.0);
          }
        }
      }
      return;
    }

    EnsureRootIndicesMaterialized();
    const data_size_t* indices = metal_->indices_ptr;
    const int n_leaves = tree->num_leaves();

    // Native Metal GPU leaf renewal for built-in quantile/L1/MAPE/multi-quantile objectives (#1239).
    // Skip for RF (which subtracts init_scores_[class] in residual_getter rather than running train_score)
    // and for reg_sqrt=true (which operates on signed-sqrt transformed labels inside the objective).
    if (leaf_ops_ != nullptr && train_score != nullptr && train_data_ != nullptr &&
        config_->boosting != std::string("rf") && !config_->reg_sqrt && renewal_host_row_mult_ == nullptr) {
      const char* oname = obj->GetName();
      const bool is_l1 = (oname != nullptr && std::strcmp(oname, "regression_l1") == 0);
      const bool is_q = (oname != nullptr && std::strcmp(oname, "quantile") == 0);
      const bool is_mape = (oname != nullptr && std::strcmp(oname, "mape") == 0);
      const bool is_mq = (oname != nullptr && std::strcmp(oname, "multi_quantile") == 0);
      if (is_l1 || is_q || is_mape || is_mq) {
        double alpha_val = 0.5;
        bool alpha_ok = true;
        if (is_q) {
          alpha_val = static_cast<double>(static_cast<score_t>(config_->alpha));
        } else if (is_mq && LabelMetadata().label_missing() != nullptr) {
          alpha_ok = false;  // the kernel does not know about missing labels: the objective renews on the host
          static std::once_flag warn_once;
          std::call_once(warn_once, []() {
            Log::Warning("Metal multi_quantile leaf renewal with missing (NaN) labels runs on the CPU.");
          });
        } else if (is_mq) {
          if (class_id >= 0 && class_id < static_cast<int>(config_->quantile_alpha.size())) {
            alpha_val = config_->quantile_alpha[static_cast<size_t>(class_id)];
          } else {
            alpha_ok = false;
          }
        }
        const label_t* labels = train_data_->metadata().label();
        const label_t* weights = train_data_->metadata().weights();
        // GBDT::TrainOneIter already passes the class-offset score plane pointer.
        const double* class_score = train_score;
        std::vector<double> renewed_vals;
        const bool filter_nonpositive_weights = true;
        if (alpha_ok && labels != nullptr &&
            leaf_ops_->RenewLeafQuantiles(
                indices, leaf_begin_, leaf_count_, n_leaves, /*num_targets=*/1,
                &alpha_val, is_mape, labels, weights, class_score, total_num_data,
                bag_mapper, total_num_data, &renewed_vals, filter_nonpositive_weights)) {
          for (int i = 0; i < n_leaves; ++i) {
            if (leaf_count_[i] > 0) {
              tree->SetLeafOutput(i, renewed_vals[static_cast<size_t>(i)]);
            } else if (allow_empty_leaf_renewal_ || config_->tree_growth != std::string("oblivious")) {
              tree->SetLeafOutput(i, 0.0);
            }
          }
          return;
        }
      }
    }

    const uint8_t* row_mask = renewal_host_row_mult_;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < n_leaves; ++i) {
      const double output = static_cast<double>(tree->LeafOutput(i));
      const data_size_t* leaf_idx = indices + leaf_begin_[i];
      data_size_t cnt = leaf_count_[i];
      std::vector<data_size_t> masked_indices;
      if (row_mask != nullptr && cnt > 0) {
        masked_indices.reserve(static_cast<size_t>(cnt));
        for (data_size_t j = 0; j < cnt; ++j) {
          const data_size_t row = (bag_mapper != nullptr) ? bag_mapper[leaf_idx[j]] : leaf_idx[j];
          if (row_mask[row] != 0u) {
            masked_indices.push_back(leaf_idx[j]);
          }
        }
        leaf_idx = masked_indices.data();
        cnt = static_cast<data_size_t>(masked_indices.size());
      }
      if (cnt > 0 && (!allow_empty_leaf_renewal_ || obj->HasLabelledRow(leaf_idx, bag_mapper, cnt))) {
        const double new_output = obj->RenewTreeOutputForClass(
            class_id, output, residual_getter, leaf_idx, bag_mapper, cnt);
        tree->SetLeafOutput(i, new_output);
      } else if (allow_empty_leaf_renewal_ || config_->tree_growth != std::string("oblivious")) {
        tree->SetLeafOutput(i, 0.0);
      }
    }
  }
}

void MetalTreeLearner::RenewTreeOutputBreimanBinary(Tree* tree,
                                                    const label_t* labels,
                                                    const label_t* weights,
                                                    const uint8_t* row_mult,
                                                    const double prior,
                                                    const double alpha,
                                                    const double sigmoid,
                                                    const double label_w_neg,
                                                    const double label_w_pos,
                                                    const data_size_t total_num_data,
                                                    const data_size_t* bag_indices,
                                                    const data_size_t bag_cnt,
                                                    const uint8_t* /*cuda_row_mult*/,
                                                    const Metadata* /*label_meta_override*/) const {
  if (tree == nullptr || labels == nullptr || tree->num_leaves() <= 0) {
    return;
  }
  if (wide_learner_ != nullptr) {
    wide_learner_->RenewTreeOutputBreimanBinary(
        tree, labels, weights, row_mult, prior, alpha, sigmoid,
        label_w_neg, label_w_pos, total_num_data, bag_indices, bag_cnt, leaf_ops_.get());
    return;
  }
  EnsureRootIndicesMaterialized();
  EnsureObliviousIndicesMaterialized(tree->num_leaves());
  const int n_leaves = tree->num_leaves();
  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_ && bag_indices != nullptr) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;

  const data_size_t* indices = metal_->indices_ptr;
  std::vector<double> sum_wy(static_cast<size_t>(n_leaves), 0.0);
  std::vector<double> sum_w(static_cast<size_t>(n_leaves), 0.0);
  data_size_t total_rows = 0;
  for (int i = 0; i < n_leaves; ++i) {
    total_rows = std::max(total_rows, leaf_begin_[i] + leaf_count_[i]);
  }
  const bool gpu_breiman_ok =
      (leaf_ops_ != nullptr) &&
      leaf_ops_->RenewBreimanBinary(
          indices, leaf_begin_, leaf_count_, n_leaves, total_rows,
          labels, weights, row_mult, bag_mapper, total_num_data,
          label_w_neg, label_w_pos, &sum_wy, &sum_w);
  if (!gpu_breiman_ok) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < n_leaves; ++i) {
      const data_size_t cnt_leaf_data = leaf_count_[i];
      const data_size_t* rows = indices + leaf_begin_[i];
      double l_wy = 0.0;
      double l_w = 0.0;
      for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
        const data_size_t r = (bag_mapper != nullptr) ? bag_mapper[rows[j]] : rows[j];
        const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
        if (rm == 0u) {
          continue;
        }
        const bool is_pos = (labels[r] > 0);
        double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
        if (rm > 1u) {
          w *= static_cast<double>(rm);
        }
        w *= is_pos ? label_w_pos : label_w_neg;
        if (w <= 0.0) {
          continue;
        }
        l_w += w;
        if (is_pos) {
          l_wy += w;
        }
      }
      sum_wy[static_cast<size_t>(i)] = l_wy;
      sum_w[static_cast<size_t>(i)] = l_w;
    }
  }
  for (int i = 0; i < n_leaves; ++i) {
    const double denom = sum_w[static_cast<size_t>(i)] + safe_alpha;
    const double p_hat =
        (denom > 0.0) ? ((sum_wy[static_cast<size_t>(i)] + safe_alpha * safe_prior) / denom) : safe_prior;
    const double p_clamped = std::min(1.0 - 1e-6, std::max(1e-6, p_hat));
    tree->SetLeafOutput(i, std::log(p_clamped / (1.0 - p_clamped)) * inv_sig);
  }
}

void MetalTreeLearner::ComputePGBMLeafVariance(Tree* tree) const {
  if (tree == nullptr || tree->num_leaves() <= 0 || gradients_ == nullptr || hessians_ == nullptr) {
    return;
  }
  EnsureRootIndicesMaterialized();
  EnsureObliviousIndicesMaterialized(tree->num_leaves());
  const int n_leaves = tree->num_leaves();
  std::vector<double> leaf_var(static_cast<size_t>(n_leaves), 0.0);
  if (n_leaves <= 0 || n_leaves > static_cast<int>(leaf_count_.size())) {
    tree->SetLeafVar(std::move(leaf_var));
    return;
  }
  const double lambda_l2 = config_->lambda_l2;
  const label_t* weights = (train_data_ != nullptr) ? train_data_->metadata().weights() : nullptr;
  const data_size_t* indices = metal_->indices_ptr;
  data_size_t total_rows = 0;
  for (int leaf = 0; leaf < n_leaves; ++leaf) {
    total_rows = std::max(total_rows, leaf_begin_[leaf] + leaf_count_[leaf]);
  }
  if (leaf_ops_ != nullptr &&
      leaf_ops_->ComputePGBMLeafVariance(
          indices, leaf_begin_, leaf_count_, n_leaves, total_rows,
          gradients_, hessians_, weights, num_data_, lambda_l2, &leaf_var)) {
    tree->SetLeafVar(std::move(leaf_var));
    return;
  }
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int leaf = 0; leaf < n_leaves; ++leaf) {
    const data_size_t cnt = leaf_count_[leaf];
    if (cnt <= 1 || indices == nullptr) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    const data_size_t* rows = indices + leaf_begin_[leaf];
    double sum_g = 0.0;
    double sum_h = 0.0;
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    if (weights == nullptr) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        sum_g += static_cast<double>(gradients_[idx]);
        sum_h += static_cast<double>(hessians_[idx]);
      }
      sum_w = static_cast<double>(cnt);
      sum_w2 = static_cast<double>(cnt);
    } else {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double w = static_cast<double>(weights[idx]);
        if (w > 0.0 && std::isfinite(w)) {
          sum_g += static_cast<double>(gradients_[idx]);
          sum_h += static_cast<double>(hessians_[idx]);
          sum_w += w;
          sum_w2 += w * w;
        }
      }
    }
    const double denom_w = (sum_w > 0.0) ? (sum_w - sum_w2 / sum_w) : 0.0;
    if (!(sum_w > 0.0) || !(denom_w > kEpsilon)) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    const double inv_w = 1.0 / sum_w;
    const double mu_g = sum_g * inv_w;
    const double mu_h = sum_h * inv_w;
    const double h_hat = mu_h + lambda_l2 * inv_w;
    if (!(std::fabs(h_hat) > kEpsilon)) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    const double r = mu_g / h_hat;
    double sum_sq = 0.0;
    if (weights == nullptr) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double dg = static_cast<double>(gradients_[idx]) - mu_g;
        const double dh = static_cast<double>(hessians_[idx]) - mu_h;
        const double d = dg - r * dh;
        sum_sq += d * d;
      }
    } else {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double w = static_cast<double>(weights[idx]);
        if (w > 0.0 && std::isfinite(w)) {
          const double inv_wi = 1.0 / w;
          const double dg = static_cast<double>(gradients_[idx]) * inv_wi - mu_g;
          const double dh = static_cast<double>(hessians_[idx]) * inv_wi - mu_h;
          const double d = dg - r * dh;
          sum_sq += w * d * d;
        }
      }
    }
    const double denom = denom_w * h_hat * h_hat;
    const double v = (denom > 0.0 && std::isfinite(sum_sq)) ? (sum_sq / denom) : 0.0;
    leaf_var[static_cast<size_t>(leaf)] = (std::isfinite(v) && v > 0.0) ? v : 0.0;
  }
  tree->SetLeafVar(std::move(leaf_var));
}

Tree* MetalTreeLearner::FitByExistingTree(const Tree* old_tree,
                                          const score_t* gradients,
                                          const score_t* hessians) const {
  honest_est_active_ = false;
  EnsureRootIndicesMaterialized();
  EnsureObliviousIndicesMaterialized(old_tree->num_leaves());
  auto tree = std::unique_ptr<Tree>(new Tree(*old_tree));
  const int num_leaves = tree->num_leaves();
  std::vector<double> leaf_sum_grad(num_leaves, 0.0);
  std::vector<double> leaf_sum_hess(num_leaves, kEpsilon);
  std::vector<data_size_t> leaf_cnt(num_leaves, 0);
  const data_size_t* indices = metal_->indices_ptr;
  data_size_t total_rows = 0;
  for (int i = 0; i < num_leaves; ++i) {
    leaf_cnt[i] = leaf_count_[i];
    total_rows = std::max(total_rows, leaf_begin_[i] + leaf_count_[i]);
  }
  const bool gpu_refit_ok =
      (leaf_ops_ != nullptr) &&
      leaf_ops_->RefitReducePartitioned(
          indices, leaf_begin_, leaf_count_, num_leaves, total_rows,
          gradients, hessians, num_data_, &leaf_sum_grad, &leaf_sum_hess);
  if (!gpu_refit_ok) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < num_leaves; ++i) {
      const data_size_t cnt = leaf_count_[i];
      const data_size_t* idx = indices + leaf_begin_[i];
      double sg = 0.0;
      double sh = kEpsilon;
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t r = idx[j];
        sg += gradients[r];
        sh += hessians[r];
      }
      leaf_sum_grad[i] = sg;
      leaf_sum_hess[i] = sh;
      leaf_cnt[i] = cnt;
    }
  }
  SetRefitLeafOutputs(tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
  if (old_tree->is_linear() && adv_ != nullptr) {
    adv_->FitLinearLeaves(tree.get(), train_data_, config_, old_tree,
                          gradients, hessians, /*is_first_tree=*/false,
                          metal_->indices_ptr, leaf_begin_, leaf_count_,
                          is_constant_hessian_, refit_ignore_auto_max_delta_step_);
  }
  return tree.release();
}

Tree* MetalTreeLearner::FitByExistingTree(const Tree* old_tree,
                                          const std::vector<int>& leaf_pred,
                                          const score_t* gradients,
                                          const score_t* hessians) const {
  if (wide_learner_ != nullptr) {
    auto tree = std::unique_ptr<Tree>(new Tree(*old_tree));
    const int num_leaves = tree->num_leaves();
    CHECK_EQ(leaf_pred.size(), static_cast<size_t>(num_data_));
    std::vector<double> leaf_sum_grad(num_leaves, 0.0);
    std::vector<double> leaf_sum_hess(num_leaves, kEpsilon);
    std::vector<data_size_t> leaf_cnt(num_leaves, 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int lid = leaf_pred[i];
      if (lid >= 0 && lid < num_leaves) {
        leaf_sum_grad[lid] += gradients[i];
        leaf_sum_hess[lid] += hessians[i];
        leaf_cnt[lid] += 1;
      }
    }
    SetRefitLeafOutputs(tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
    wide_learner_->SetLeafPartitionFromPred(leaf_pred, num_leaves);
    return tree.release();
  }
  honest_est_active_ = false;
  root_implicit_iota_ = false;
  indices_sorted_per_leaf_ = true;
  last_tree_oblivious_ = false;
  oblivious_indices_materialized_ = false;
  const int num_leaves = old_tree->num_leaves();
  CHECK_EQ(leaf_pred.size(), static_cast<size_t>(num_data_));
  leaf_begin_.assign(std::max<int>(num_leaves, config_->num_leaves), 0);
  leaf_count_.assign(std::max<int>(num_leaves, config_->num_leaves), 0);
  metal_->indices_ptr = metal_->indices_a_ptr;

  std::vector<double> leaf_sum_grad;
  std::vector<double> leaf_sum_hess;
  if (leaf_ops_ != nullptr &&
      leaf_ops_->RefitPartitionAndReduceByLeafPred(
          leaf_pred.data(), num_data_, num_leaves, gradients, hessians,
          metal_->indices_ptr, &leaf_begin_, &leaf_count_, &leaf_sum_grad, &leaf_sum_hess,
          (__bridge void*)metal_->indices_a)) {
    auto tree = std::unique_ptr<Tree>(new Tree(*old_tree));
    std::vector<data_size_t> leaf_cnt(num_leaves, 0);
    for (int l = 0; l < num_leaves; ++l) leaf_cnt[l] = leaf_count_[l];
    SetRefitLeafOutputs(tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
    if (old_tree->is_linear() && adv_ != nullptr) {
      adv_->FitLinearLeaves(tree.get(), train_data_, config_, old_tree,
                            gradients, hessians, /*is_first_tree=*/false,
                            metal_->indices_ptr, leaf_begin_, leaf_count_,
                            is_constant_hessian_, refit_ignore_auto_max_delta_step_);
    }
    return tree.release();
  }

  std::vector<std::vector<data_size_t>> per_leaf(num_leaves);
  for (data_size_t i = 0; i < num_data_; ++i) {
    per_leaf[leaf_pred[i]].push_back(i);
  }
  data_size_t offset = 0;
  for (int l = 0; l < num_leaves; ++l) {
    leaf_begin_[l] = offset;
    leaf_count_[l] = static_cast<data_size_t>(per_leaf[l].size());
    if (!per_leaf[l].empty()) {
      std::memcpy(metal_->indices_ptr + offset, per_leaf[l].data(),
                  per_leaf[l].size() * sizeof(data_size_t));
    }
    offset += leaf_count_[l];
  }
  return FitByExistingTree(old_tree, gradients, hessians);
}

MetalMulticlassTrainer::MetalMulticlassTrainer(
    const Config* config, const Dataset* train_data,
    bool is_constant_hessian, TreeLearner* main_learner)
    : config_(config),
      train_data_(train_data),
      is_constant_hessian_(is_constant_hessian) {
  CHECK(Supports(main_learner));
  MetalTreeLearner* main = static_cast<MetalTreeLearner*>(main_learner);
  main->PresizeDeviceTreeBuffers();
  slots_.push_back(main);
}

MetalMulticlassTrainer::~MetalMulticlassTrainer() = default;

bool MetalMulticlassTrainer::Supports(TreeLearner* learner) {
  auto* metal = dynamic_cast<MetalTreeLearner*>(learner);
  return metal != nullptr && metal->MulticlassConcurrentSupported();
}

int MetalMulticlassTrainer::EnsureSlots(int wanted) {
  const int capped = std::min(wanted, kMaxConcurrentQueues);
  if (num_slots() >= capped) {
    return num_slots();
  }
  const size_t max_ws = metal::MetalContext::Instance().RecommendedMaxWorkingSetSize();
  const size_t slot_bytes = slots_[0]->EstimateMulticlassSlotBytes();
  while (num_slots() < capped) {
    if (max_ws > 0 && slot_bytes * static_cast<size_t>(num_slots() + 1) > max_ws / 2) {
      break;
    }
    std::unique_ptr<TreeLearner> created(
        TreeLearner::CreateTreeLearner(config_->tree_learner, config_->device_type, config_, false));
    MetalTreeLearner* slot = dynamic_cast<MetalTreeLearner*>(created.get());
    CHECK(slot != nullptr);
    slot->EnableSharedDatasetFrom(slots_[0]);
    slot->Init(train_data_, is_constant_hessian_);
    slot->PresizeDeviceTreeBuffers();
    slots_.push_back(slot);
    owned_.push_back(std::move(created));
  }
  return num_slots();
}

void MetalMulticlassTrainer::ResetConfig(const Config* config) {
  config_ = config;
  for (int slot = 1; slot < num_slots(); ++slot) {
    slots_[slot]->ResetConfig(config);
    slots_[slot]->SyncSharedErrorFeedbackFrom(slots_[0]);
  }
}

void MetalMulticlassTrainer::TrainRound(
    const score_t* gradients, const score_t* hessians,
    const std::vector<bool>& class_need_train,
    double shrinkage_rate, const std::vector<double>& init_scores,
    bool apply_bias_in_round, ScoreUpdater* train_score_updater,
    std::vector<std::unique_ptr<Tree>>* out_trees) {
  const int num_classes = static_cast<int>(class_need_train.size());
  out_trees->clear();
  out_trees->resize(num_classes);

  std::vector<int> active_classes;
  active_classes.reserve(num_classes);
  for (int c = 0; c < num_classes; ++c) {
    if (class_need_train[c]) {
      active_classes.push_back(c);
    }
  }
  const int num_active = static_cast<int>(active_classes.size());
  if (num_active == 0) {
    return;
  }

  MetalTreeLearner* const main = slots_[0];
  const int S = EnsureSlots(num_active);
  const data_size_t num_data = train_data_->num_data();
  const uint64_t base_tc = main->tree_counter();

  ColSampler* const sampler = main->mutable_col_sampler();
  std::vector<std::vector<int8_t>> feat_used_per_class(num_active);
  for (int idx = 0; idx < num_active; ++idx) {
    sampler->ResetByTree();
    feat_used_per_class[idx] = sampler->is_feature_used_bytree();
  }

  std::vector<MetalTreeLearner::AsyncTreeJob> jobs(S);
  std::vector<int> job_class(S, -1);

  auto finalize_slot = [&](int w) {
    const int class_id = job_class[w];
    if (class_id < 0) return;
    std::unique_ptr<Tree> tree = slots_[w]->FinalizeCompleteDeviceTreeAsync(&jobs[w]);
    if (tree != nullptr && tree->num_leaves() > 1) {
      tree->Shrinkage(shrinkage_rate);
      train_score_updater->AddScore(slots_[w], tree.get(), class_id);
      if (apply_bias_in_round && std::fabs(init_scores[class_id]) > kEpsilon) {
        tree->AddBias(init_scores[class_id]);
      }
    }
    (*out_trees)[class_id] = std::move(tree);
    job_class[w] = -1;
  };

  for (int idx = 0; idx < num_active; ++idx) {
    const int w = idx % S;
    if (idx >= S) {
      finalize_slot(w);
    }
    const int class_id = active_classes[idx];
    const size_t offset = static_cast<size_t>(class_id) * static_cast<size_t>(num_data);
    slots_[w]->SetTreeCounter(base_tc + static_cast<uint64_t>(idx) + 1ULL);
    slots_[w]->SetErrorFeedbackClass(class_id);
    jobs[w] = slots_[w]->StartCompleteDeviceTreeAsync(
        gradients + offset, hessians + offset, feat_used_per_class[idx]);
    job_class[w] = class_id;
  }

  const int drain_start = std::max(0, num_active - S);
  for (int idx = drain_start; idx < num_active; ++idx) {
    finalize_slot(idx % S);
  }

  main->SetErrorFeedbackClass(-1);
  main->SetTreeCounter(base_tc + static_cast<uint64_t>(num_active));
  main->AdvanceMissingPolicyTreeCounter(static_cast<uint64_t>(num_active));
}

// Everything below that a queued tree shares with the host: one set per class and queued round, because the
// host writes the next round's set, and reads the last round's, while the GPU works on another.
struct MetalRoundTreeIO {
  id<MTLBuffer> dev_leaf_state = nil;
  id<MTLBuffer> dev_tree_ctrl = nil;
  id<MTLBuffer> dev_level_state = nil;
  id<MTLBuffer> dev_frontier_a = nil;
  id<MTLBuffer> hist_leaves = nil;
  id<MTLBuffer> split_leaves = nil;
  id<MTLBuffer> dev_tree_splits = nil;
  id<MTLBuffer> dev_tree_cat_bitsets = nil;
  id<MTLBuffer> dev_lw_eval_leaf_ids = nil;
  id<MTLBuffer> active_feats = nil;
  id<MTLBuffer> cat_act_indices = nil;
  // Not part of the learner's buffers
  id<MTLBuffer> params = nil;
  id<MTLBuffer> stats = nil;
  id<MTLBuffer> blocks = nil;
};

struct MetalRoundTrainer::Impl {
  static constexpr int kScoreBuffers = kRoundsInFlight + 1;
  static constexpr data_size_t kBlockRows = 4096;
  static constexpr int kCalmRounds = 3;
  // From here on, memory in order is worth more steps per row (round_add_scores_by_row).
  static constexpr data_size_t kMinRowsToAddByRow = 1000000;
  // Rows x features x levels of one command buffer; macOS stops buffers that run for seconds.
  static constexpr double kMaxCommandBufferWork = 4e10;

  /*! \brief The newest finished scores, kept alive for a reader that comes after the trainer is gone. */
  class RoundScores : public ScoreUpdater::DeviceScores {
   public:
    RoundScores(id<MTLBuffer> buffer, size_t size) : buffer_(buffer), size_(size) {}
    void CopyToHost(double* out) override {
      const float* in = reinterpret_cast<const float*>(buffer_.contents);
      const int64_t n = static_cast<int64_t>(size_);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (n >= 4096)
      for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<double>(in[2 * i]) + static_cast<double>(in[2 * i + 1]);
      }
    }

   private:
    id<MTLBuffer> buffer_;
    size_t size_;
  };

  struct Round {
    std::vector<MetalRoundTreeIO> io;             // per class
    std::vector<uint64_t> tree_counter;           // per class
    std::vector<id<MTLCommandBuffer>> cbs;
    std::unique_ptr<ColSampler> sampler_before;   // set when trees sample their features
    uint64_t tree_index_before = 0;
    id<MTLBuffer> sum_abs = nil;  // see round_sum_gradients
  };

  const Config* config;
  const Dataset* train_data;
  bool is_constant_hessian;
  int num_class;
  data_size_t num_data;
  uint32_t num_blocks;
  std::vector<MetalTreeLearner*> slots;
  std::vector<std::unique_ptr<TreeLearner>> owned;
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLBuffer> score[kScoreBuffers];
  id<MTLBuffer> grad = nil;
  id<MTLBuffer> label = nil;
  id<MTLBuffer> weight = nil;
  // Row sampling
  id<MTLBuffer> bag_mask = nil;
  id<MTLBuffer> bag_offsets = nil;
  id<MTLBuffer> bag_rows = nil;
  id<MTLBuffer> bag_count = nil;
  id<MTLBuffer> bag_streams = nil;
  id<MTLBuffer> bag_steps = nil;
  id<MTLBuffer> bag_labels = nil;
  bool bag_has_labels = false;  // the bag that was current at streams_iter was drawn by other labels: bag_labels
  id<MTLBuffer> goss_keys = nil;
  id<MTLBuffer> goss_hist = nil;
  id<MTLBuffer> goss_state = nil;
  int streams_iter = 0;  // bag_streams is as before this round
  std::array<Round, kRoundsInFlight> rounds;
  // Rounds [next_collect, next_submit) are queued. Round r reads score[r % kScoreBuffers] and writes the next.
  uint64_t next_collect = 0;
  uint64_t next_submit = 0;
  uint64_t next_tree_counter = 0;
  const ScoreUpdater* score_owner = nullptr;
  uint64_t score_version = 0;
  uint64_t field_version = 0;
  bool uploaded = false;
  double queued_shrinkage = 0.0;
  // Rounds since queued work was last thrown away. Training that changes something every round (a learning
  // rate schedule, say) would throw all of it away, so queueing ahead waits for a calm stretch.
  int calm_rounds = kCalmRounds;

  MetalTreeLearner* main() const { return slots[0]; }
  size_t total_scores() const { return static_cast<size_t>(num_data) * static_cast<size_t>(num_class); }
  size_t gradient_stride() const { return std::max<size_t>(1, total_scores() / kGradientSampleCap); }
  size_t num_gradients_sampled() const { return (total_scores() + gradient_stride() - 1) / gradient_stride(); }

  /*! \brief Exchange a set with the learner's buffers of the same names. */
  static void Swap(MetalTreeLearner* learner, MetalRoundTreeIO* io) {
    auto& m = *learner->metal_;
    std::swap(m.dev_leaf_state, io->dev_leaf_state);
    std::swap(m.dev_tree_ctrl, io->dev_tree_ctrl);
    std::swap(m.dev_level_state, io->dev_level_state);
    std::swap(m.dev_frontier_a, io->dev_frontier_a);
    std::swap(m.hist_leaves, io->hist_leaves);
    std::swap(m.split_leaves, io->split_leaves);
    std::swap(m.dev_tree_splits, io->dev_tree_splits);
    std::swap(m.dev_tree_cat_bitsets, io->dev_tree_cat_bitsets);
    std::swap(m.dev_lw_eval_leaf_ids, io->dev_lw_eval_leaf_ids);
    std::swap(m.active_feats, io->active_feats);
    std::swap(m.cat_act_indices, io->cat_act_indices);
  }

  void AllocateIO(MetalRoundTreeIO* io) {
    const auto& m = *main()->metal_;
    const auto like = [&](id<MTLBuffer> buffer) {
      id<MTLBuffer> copy = nil;
      EnsureSharedBuffer(dev, copy, buffer.length);
      return copy;
    };
    io->dev_leaf_state = like(m.dev_leaf_state);
    io->dev_tree_ctrl = like(m.dev_tree_ctrl);
    io->dev_level_state = like(m.dev_level_state);
    io->dev_frontier_a = like(m.dev_frontier_a);
    io->hist_leaves = like(m.hist_leaves);
    io->split_leaves = like(m.split_leaves);
    io->dev_tree_splits = like(m.dev_tree_splits);
    io->dev_tree_cat_bitsets = like(m.dev_tree_cat_bitsets);
    io->dev_lw_eval_leaf_ids = like(m.dev_lw_eval_leaf_ids);
    io->active_feats = like(m.active_feats);
    io->cat_act_indices = like(m.cat_act_indices);
    EnsureSharedBuffer(dev, io->params, sizeof(metal::MetalRoundTreeParams));
    EnsureSharedBuffer(dev, io->stats, sizeof(metal::MetalRoundTreeStats));
    EnsureSharedBuffer(dev, io->blocks, num_blocks * sizeof(metal::MetalRoundBlockStats));
  }

  void Allocate() {
    for (MetalTreeLearner* slot : slots) {
      PrepareSlot(slot);
    }
    for (auto& buffer : score) {
      EnsureSharedBuffer(dev, buffer, total_scores() * 2 * sizeof(float));
    }
    EnsurePrivateBuffer(dev, grad, total_scores() * 2 * sizeof(float));
    EnsureSharedBuffer(dev, label, static_cast<size_t>(num_data) * sizeof(float));
    for (Round& round : rounds) {
      round.io.resize(static_cast<size_t>(num_class));
      round.tree_counter.resize(static_cast<size_t>(num_class));
      EnsureSharedBuffer(dev, round.sum_abs, sizeof(float));
      for (auto& io : round.io) {
        AllocateIO(&io);
      }
    }
  }

  static void PrepareSlot(MetalTreeLearner* slot) {
    const int num_leaves = slot->config_->num_leaves;
    slot->use_i32_hist_ = true;
    if (slot->allocated_hist_leaves_ < num_leaves || !slot->allocated_hist_i32_) {
      slot->AllocateHistBuffers(num_leaves);
    }
    slot->AllocateDeviceTreeBuffers(num_leaves, slot->num_data_);
  }

  void EnsureSlots() {
    // Every slot grows one class tree at a time. More than a few only help while trees are small.
    const int wanted = std::min(num_class, MetalMulticlassTrainer::kMaxConcurrentQueues * 4);
    const size_t budget = metal::MetalContext::Instance().RecommendedMaxWorkingSetSize() / 4;
    const size_t slot_bytes = std::max<size_t>(1, main()->EstimateMulticlassSlotBytes());
    const int affordable = static_cast<int>(std::min<size_t>(static_cast<size_t>(wanted), budget / slot_bytes));
    while (static_cast<int>(slots.size()) < affordable) {
      std::unique_ptr<TreeLearner> created(
          TreeLearner::CreateTreeLearner(config->tree_learner, config->device_type, config, false));
      auto* slot = dynamic_cast<MetalTreeLearner*>(created.get());
      CHECK_NOTNULL(slot);
      slot->EnableSharedDatasetFrom(main());
      slot->Init(train_data, is_constant_hessian);
      slots.push_back(slot);
      owned.push_back(std::move(created));
    }
  }

  void WaitAll() {
    for (Round& round : rounds) {
      for (id<MTLCommandBuffer> cb : round.cbs) {
        [cb waitUntilCompleted];
      }
      round.cbs.clear();
    }
  }

  /*! \brief Forget the queued rounds; the scores and the feature sampler go back to the last collected round. */
  void DropQueued() {
    if (next_collect == next_submit) return;
    WaitAll();
    Round& first = rounds[next_collect % rounds.size()];
    if (first.sampler_before != nullptr) {
      *main()->mutable_col_sampler() = *first.sampler_before;
    } else {
      main()->mutable_col_sampler()->BeginTree(first.tree_index_before);
    }
    next_submit = next_collect;
    next_tree_counter = main()->tree_counter();
    calm_rounds = 0;
  }

  /*! \brief The streams that the host's bags come from, as they are before round iter. */
  void UploadStreams(const SampleStrategy& sampler, int iter) {
    const std::vector<Random>& streams = sampler.bagging_rands();
    EnsureSharedBuffer(dev, bag_streams, std::max<size_t>(1, streams.size()) * sizeof(uint32_t));
    auto* out = reinterpret_cast<uint32_t*>(bag_streams.contents);
    for (size_t b = 0; b < streams.size(); ++b) {
      out[b] = streams[b].state();
    }
    if (bag_steps == nil) {
      EnsureSharedBuffer(dev, bag_steps, static_cast<size_t>(sampler.bagging_rand_block()) * 2 * sizeof(uint32_t));
      auto* steps = reinterpret_cast<uint32_t*>(bag_steps.contents);
      for (int i = 0; i < sampler.bagging_rand_block(); ++i) {
        const auto jump = Random::Jump(static_cast<uint32_t>(i + 1));
        steps[2 * i] = jump.first;
        steps[2 * i + 1] = jump.second;
      }
    }
    const label_t* labels = sampler.ReplacedDrawLabels();
    bag_has_labels = labels != nullptr;
    if (bag_has_labels) {
      const size_t bytes = static_cast<size_t>(num_data) * sizeof(float);
      EnsureSharedBuffer(dev, bag_labels, bytes);
      std::memcpy(bag_labels.contents, labels, bytes);
    }
    streams_iter = iter;
  }

  /*! \brief Draw the rows of round iter; they end up in bag_rows, and their number in bag_count. */
  template <typename Barrier>
  void EncodeSample(id<MTLComputeCommandEncoder> enc, const SampleStrategy::DeviceSampleSpec& sample, int iter,
                    const Barrier& barrier) {
    using Kind = SampleStrategy::DeviceSampleSpec::Kind;
    const auto& m = *main()->metal_;
    const MTLSize group = MTLSizeMake(256, 1, 1);
    const MTLSize blocks = MTLSizeMake(num_blocks, 1, 1);
    metal::MetalRoundSampleParams p{};
    p.num_data = static_cast<uint32_t>(num_data);
    p.num_class = static_cast<uint32_t>(num_class);
    p.num_blocks = num_blocks;
    if (sample.kind == Kind::kBagging) {
      // Draws are multiples of 2^-15, so that "below the fraction" is a comparison of integers.
      p.positive_below = static_cast<uint32_t>(std::ceil(std::min(1.0, sample.positive_fraction) * 32768.0));
      p.negative_below = static_cast<uint32_t>(std::ceil(std::min(1.0, sample.negative_fraction) * 32768.0));
      p.by_label = sample.by_label ? 1u : 0u;
      // A bag stays for freq rounds. Bags since the streams were uploaded; 0: the one that was current then.
      const int bags = iter / sample.freq - (streams_iter > 0 ? (streams_iter - 1) / sample.freq : -1);
      constexpr data_size_t kStreamRows = 1024;
      p.last_stream = static_cast<uint32_t>((num_data - 1) / kStreamRows);
      const uint32_t last_rows = static_cast<uint32_t>(num_data) - p.last_stream * kStreamRows;
      const uint32_t skip = static_cast<uint32_t>(bags - 1);
      std::tie(p.jump_factor, p.jump_summand) = Random::Jump(skip * kStreamRows);
      std::tie(p.last_factor, p.last_summand) = Random::Jump(skip * last_rows);
      [enc setComputePipelineState:m.pso_round_sample_bagging];
      [enc setBuffer:bag_streams offset:0 atIndex:0];
      [enc setBuffer:bag_steps offset:0 atIndex:1];
      [enc setBuffer:(bags == 0 && bag_has_labels) ? bag_labels : label offset:0 atIndex:2];
      [enc setBuffer:bag_mask offset:0 atIndex:3];
      [enc setBuffer:bag_offsets offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
    } else {
      p.top_k = static_cast<uint32_t>(sample.top_k);
      p.other_k = static_cast<uint32_t>(sample.other_k);
      p.seed = DitherHash(static_cast<uint32_t>(iter) * 0x9E3779B9u ^ static_cast<uint32_t>(sample.seed));
      for (uint32_t pass = 0u; pass < 3u; ++pass) {
        [enc setComputePipelineState:m.pso_round_goss_histogram];
        [enc setBuffer:grad offset:0 atIndex:0];
        [enc setBuffer:goss_keys offset:0 atIndex:1];
        [enc setBuffer:goss_state offset:0 atIndex:2];
        [enc setBuffer:goss_hist offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&pass length:sizeof(pass) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(num_data) + 16383) / 16384, 1, 1)
            threadsPerThreadgroup:group];
        barrier();
        [enc setComputePipelineState:m.pso_round_goss_select];
        [enc setBuffer:goss_state offset:0 atIndex:0];
        [enc setBuffer:goss_hist offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc setBytes:&pass length:sizeof(pass) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group];
        barrier();
      }
      [enc setComputePipelineState:m.pso_round_sample_goss];
      [enc setBuffer:grad offset:0 atIndex:0];
      [enc setBuffer:goss_keys offset:0 atIndex:1];
      [enc setBuffer:goss_state offset:0 atIndex:2];
      [enc setBuffer:bag_mask offset:0 atIndex:3];
      [enc setBuffer:bag_offsets offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
    }
    barrier();
    [enc setComputePipelineState:m.pso_round_sample_offsets];
    [enc setBuffer:bag_offsets offset:0 atIndex:0];
    [enc setBuffer:bag_count offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    barrier();
    [enc setComputePipelineState:m.pso_round_sample_list];
    [enc setBuffer:bag_mask offset:0 atIndex:0];
    [enc setBuffer:bag_offsets offset:0 atIndex:1];
    [enc setBuffer:bag_rows offset:0 atIndex:2];
    [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
    barrier();
  }

  void AllocateSampling(const SampleStrategy::DeviceSampleSpec& sample) {
    EnsurePrivateBuffer(dev, bag_rows, static_cast<size_t>(num_data) * sizeof(uint32_t));
    EnsurePrivateBuffer(dev, bag_mask, static_cast<size_t>(num_blocks) * kBlockRows / 8);
    EnsurePrivateBuffer(dev, bag_offsets, static_cast<size_t>(num_blocks) * sizeof(uint32_t));
    EnsurePrivateBuffer(dev, bag_count, sizeof(uint32_t));
    if (sample.kind == SampleStrategy::DeviceSampleSpec::Kind::kGOSS && goss_hist == nil) {
      EnsurePrivateBuffer(dev, goss_keys, static_cast<size_t>(num_data) * sizeof(uint32_t));
      EnsurePrivateBuffer(dev, goss_state, 4 * sizeof(uint32_t));
      EnsureSharedBuffer(dev, goss_hist, 2048 * sizeof(uint32_t));
      std::memset(goss_hist.contents, 0, 2048 * sizeof(uint32_t));
    }
  }

  void Upload(const ObjectiveFunction::DeviceGradientSpec& spec, ScoreUpdater* scores) {
    const double* host = scores->score();
    float* out = reinterpret_cast<float*>(score[next_collect % kScoreBuffers].contents);
    const int64_t total = static_cast<int64_t>(total_scores());
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (total >= 4096)
    for (int64_t i = 0; i < total; ++i) {
      DoubleToDD(host[i], &out[2 * i], &out[2 * i + 1]);
    }
    score_owner = scores;
    score_version = scores->host_version();
    if (!uploaded || field_version != train_data->field_version()) {
      const size_t bytes = static_cast<size_t>(num_data) * sizeof(float);
      std::memcpy(label.contents, spec.label, bytes);
      if (spec.weights != nullptr) {
        EnsureSharedBuffer(dev, weight, bytes);
        std::memcpy(weight.contents, spec.weights, bytes);
      }
      field_version = train_data->field_version();
      uploaded = true;
    }
  }

  void Submit(const ObjectiveFunction::DeviceGradientSpec& spec, const SampleStrategy::DeviceSampleSpec& sample,
              int iter, double shrinkage, bool sums_gradients) {
    using SampleKind = SampleStrategy::DeviceSampleSpec::Kind;
    const bool has_bag =
        sample.kind == SampleKind::kBagging || (sample.kind == SampleKind::kGOSS && iter >= sample.first_iter);
    data_size_t expected_rows = 0;
    if (has_bag) {
      AllocateSampling(sample);
      expected_rows = (sample.kind == SampleKind::kGOSS)
                          ? sample.top_k + sample.other_k
                          : static_cast<data_size_t>(num_data * std::max(sample.positive_fraction, sample.negative_fraction));
      expected_rows = std::max<data_size_t>(1, std::min(num_data, expected_rows));
    }
    const uint64_t r = next_submit++;
    Round& round = rounds[r % rounds.size()];
    round.cbs.clear();
    id<MTLBuffer> score_in = score[r % kScoreBuffers];
    id<MTLBuffer> score_out = score[(r + 1) % kScoreBuffers];
    id<MTLBuffer> weight_or_label = (spec.weights != nullptr) ? weight : label;
    const auto& m = *main()->metal_;
    const bool complete = main()->GrowsByLevels();

    metal::MetalRoundParams base{};
    base.num_data = static_cast<uint32_t>(num_data);
    base.num_class = static_cast<uint32_t>(num_class);
    base.kind = static_cast<uint32_t>(spec.kind);
    base.has_weight = (spec.weights != nullptr) ? 1u : 0u;
    base.const_hess = is_constant_hessian ? 1u : 0u;
    base.num_blocks = num_blocks;
    base.has_bag = has_bag ? 1u : 0u;
    // Kernels read these only for drawn rows, but every argument needs a buffer.
    id<MTLBuffer> rows_or_any = has_bag ? bag_rows : label;
    id<MTLBuffer> count_or_any = has_bag ? bag_count : label;
    base.sigmoid = static_cast<float>(spec.sigmoid);
    base.negative_weight = static_cast<float>(spec.negative_weight);
    base.positive_weight = static_cast<float>(spec.positive_weight);
    base.factor = static_cast<float>(spec.factor);
    base.param = static_cast<float>(spec.param);
    DoubleToDD(shrinkage, &base.rate_hi, &base.rate_lo);
    base.sum_budget = static_cast<float>(
        std::max(1.0, static_cast<double>((1ULL << 31) - 16777216ULL) - static_cast<double>(num_data)));

    ColSampler* sampler = main()->mutable_col_sampler();
    const bool samples_features = config->feature_fraction < 1.0 - 1e-9;
    round.sampler_before.reset(samples_features ? new ColSampler(*sampler) : nullptr);
    round.tree_index_before = sampler->tree_index();

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ScopedComputeEncoder enc_guard(metal::NewComputeEncoder(cb, MTLDispatchTypeConcurrent));
      const auto barrier = [&]() { [enc_guard.enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
      const MTLSize group = MTLSizeMake(256, 1, 1);
      const MTLSize blocks = MTLSizeMake(num_blocks, 1, 1);

      {
        id<MTLComputeCommandEncoder> enc = enc_guard.enc;
        const bool softmax = spec.kind == ObjectiveFunction::DeviceGradientSpec::Kind::kSoftmax;
        [enc setComputePipelineState:softmax ? m.pso_round_gradients_softmax.get()
                                             : m.pso_round_gradients_pointwise.get()];
        [enc setBuffer:score_in offset:0 atIndex:0];
        [enc setBuffer:label offset:0 atIndex:1];
        [enc setBuffer:weight_or_label offset:0 atIndex:2];
        [enc setBuffer:grad offset:0 atIndex:3];
        if (softmax) {
          [enc setBytes:&base length:sizeof(base) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(num_data), 1, 1) threadsPerThreadgroup:group];
        } else {
          for (int k = 0; k < num_class; ++k) {
            metal::MetalRoundParams p = base;
            p.class_id = static_cast<uint32_t>(k);
            if (!spec.class_weights.empty()) {
              p.negative_weight = static_cast<float>(spec.class_weights[k].first);
              p.positive_weight = static_cast<float>(spec.class_weights[k].second);
            }
            [enc setBuffer:round.io[k].blocks offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
          }
        }
        barrier();
        const auto encode_stats = [&](bool of_bag) {
          [enc setComputePipelineState:m.pso_round_gradient_stats];
          for (int k = 0; k < num_class; ++k) {
            metal::MetalRoundParams p = base;
            p.has_bag = of_bag ? 1u : 0u;
            p.class_id = static_cast<uint32_t>(k);
            [enc setBuffer:grad offset:0 atIndex:0];
            [enc setBuffer:round.io[k].blocks offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc setBuffer:rows_or_any offset:0 atIndex:3];
            [enc setBuffer:count_or_any offset:0 atIndex:4];
            [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
          }
          barrier();
        };
        if (softmax && !has_bag) {
          encode_stats(false);
        }
        if (sums_gradients) {
          const uint32_t stride_and_count[2] = {static_cast<uint32_t>(gradient_stride()),
                                                static_cast<uint32_t>(num_gradients_sampled())};
          [enc setComputePipelineState:m.pso_round_sum_gradients];
          [enc setBuffer:grad offset:0 atIndex:0];
          [enc setBuffer:round.sum_abs offset:0 atIndex:1];
          [enc setBytes:stride_and_count length:sizeof(stride_and_count) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group];
        }
        if (has_bag) {
          barrier();  // GOSS changes the gradients
          EncodeSample(enc, sample, iter, barrier);
          encode_stats(true);
        }
      }

      const int num_slots = static_cast<int>(slots.size());
      const double tree_work = static_cast<double>(num_data) * static_cast<double>(main()->gpu_num_features_) *
                               (DeviceTreeIsComplete(*config) ? static_cast<double>(config->max_depth)
                                         : std::log2(static_cast<double>(std::max(2, config->num_leaves))) + 2.0);
      double cb_work = 0.0;
      for (int first = 0; first < num_class; first += num_slots) {
        const int count = std::min(num_slots, num_class - first);
        if (cb_work > 0.0 && cb_work + tree_work * count > kMaxCommandBufferWork) {
          enc_guard.end();
          [cb commit];
          round.cbs.push_back(cb);
          cb = [queue commandBuffer];
          enc_guard.enc = metal::NewComputeEncoder(cb, MTLDispatchTypeConcurrent);
          cb_work = 0.0;
        }
        cb_work += tree_work * count;
        id<MTLComputeCommandEncoder> enc = enc_guard.enc;

        std::vector<MetalTreeLearner::DeviceTreeLane> lanes(static_cast<size_t>(count));
        std::vector<MetalTreeLearner::DeviceTreeLane*> lane_ptrs;
        std::vector<metal::MetalRoundParams> params(static_cast<size_t>(count), base);
        for (int i = 0; i < count; ++i) {
          const int k = first + i;
          MetalTreeLearner* learner = slots[i];
          MetalRoundTreeIO& io = round.io[k];
          const uint64_t counter = ++next_tree_counter;
          round.tree_counter[k] = counter;
          params[i].class_id = static_cast<uint32_t>(k);
          params[i].dither_seed = DitherTreeSeed(counter);
          Swap(learner, &io);
          sampler->ResetByTree();
          std::vector<uint32_t> active, cat_active;
          std::vector<int> wide;
          if (!has_bag && learner->used_data_indices_ != nullptr) {
            learner->SetBaggingData(nullptr, nullptr, num_data);  // the host's last bag
          }
          learner->best_first_levels_ = main()->best_first_levels_;
          learner->expected_device_bag_ = expected_rows;
          learner->PrepareTreeFeatureAndRootState(sampler->is_feature_used_bytree(), &active, &cat_active, &wide);
          learner->expected_device_bag_ = 0;
          learner->use_packed16_ = false;
          learner->inv_scale_g_ = 1.0;
          learner->inv_scale_h_ = 1.0;
          const uint64_t learner_counter = learner->tree_counter_;
          learner->tree_counter_ = counter;
          learner->SetupDeviceTreeLane(active, cat_active, &lanes[i]);
          learner->tree_counter_ = learner_counter;
          auto* host_params = reinterpret_cast<metal::MetalRoundTreeParams*>(io.params.contents);
          host_params->cfg = lanes[i].dev_cfg;
          host_params->sp = lanes[i].sp_dev;
          lanes[i].params = io.params;
          lane_ptrs.push_back(&lanes[i]);

          [enc setComputePipelineState:m.pso_round_begin_tree];
          [enc setBuffer:io.blocks offset:0 atIndex:0];
          [enc setBuffer:io.stats offset:0 atIndex:1];
          [enc setBuffer:io.params offset:0 atIndex:2];
          [enc setBuffer:learner->metal_->split_leaves offset:0 atIndex:3];
          [enc setBuffer:learner->metal_->dev_leaf_state offset:0 atIndex:4];
          [enc setBytes:&params[i] length:sizeof(params[i]) atIndex:5];
          [enc setBuffer:count_or_any offset:0 atIndex:6];
          [enc setBuffer:learner->metal_->hist_leaves offset:0 atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group];
        }
        barrier();
        [enc setComputePipelineState:m.pso_round_quantize];
        for (int i = 0; i < count; ++i) {
          [enc setBuffer:grad offset:0 atIndex:0];
          [enc setBuffer:slots[i]->metal_->gh_a offset:0 atIndex:1];
          [enc setBuffer:round.io[first + i].stats offset:0 atIndex:2];
          [enc setBuffer:round.io[first + i].blocks offset:0 atIndex:3];
          [enc setBytes:&params[i] length:sizeof(params[i]) atIndex:4];
          [enc setBuffer:rows_or_any offset:0 atIndex:5];
          [enc setBuffer:slots[i]->metal_->indices_a offset:0 atIndex:6];
          [enc dispatchThreadgroups:blocks threadsPerThreadgroup:group];
        }
        barrier();

        MetalTreeLearner::EncodeDeviceTrees(enc, lane_ptrs, complete, true);

        if (has_bag || (main()->has_col_bins_ && num_data >= kMinRowsToAddByRow)) {
          [enc setComputePipelineState:m.pso_round_build_nodes];
          for (int i = 0; i < count; ++i) {
            const auto& b = *slots[i]->metal_;
            [enc setBuffer:b.dev_tree_splits offset:0 atIndex:0];
            [enc setBuffer:b.dev_leaf_state offset:0 atIndex:1];
            [enc setBuffer:b.dev_tree_ctrl offset:0 atIndex:2];
            [enc setBuffer:b.feat_meta offset:0 atIndex:3];
            [enc setBuffer:b.round_nodes offset:0 atIndex:4];
            [enc setBuffer:b.round_leaf_out offset:0 atIndex:5];
            [enc setBuffer:b.round_links offset:0 atIndex:6];
            lanes[i].BindConfig(enc, 7);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          }
          barrier();
          [enc setComputePipelineState:m.pso_round_add_scores_by_row];
          for (int i = 0; i < count; ++i) {
            const auto& b = *slots[i]->metal_;
            [enc setBuffer:score_in offset:0 atIndex:0];
            [enc setBuffer:score_out offset:0 atIndex:1];
            [enc setBuffer:b.col_bins offset:0 atIndex:2];
            [enc setBuffer:b.round_nodes offset:0 atIndex:3];
            [enc setBuffer:b.round_leaf_out offset:0 atIndex:4];
            [enc setBuffer:b.dev_tree_cat_bitsets offset:0 atIndex:5];
            [enc setBuffer:b.dev_tree_ctrl offset:0 atIndex:6];
            [enc setBytes:&params[i] length:sizeof(params[i]) atIndex:7];
            [enc setBytes:&slots[i]->n_pad_ length:sizeof(uint32_t) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(num_data), 1, 1) threadsPerThreadgroup:group];
          }
        } else {
          [enc setComputePipelineState:m.pso_round_plan_scores];
          for (int i = 0; i < count; ++i) {
            const auto& b = *slots[i]->metal_;
            [enc setBuffer:b.dev_leaf_state offset:0 atIndex:0];
            [enc setBuffer:b.dev_tree_ctrl offset:0 atIndex:1];
            [enc setBuffer:b.dev_part_tiles offset:0 atIndex:2];
            [enc setBuffer:b.dev_indirect_args offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group];
          }
          barrier();
          [enc setComputePipelineState:m.pso_round_add_scores];
          for (int i = 0; i < count; ++i) {
            const auto& b = *slots[i]->metal_;
            [enc setBuffer:score_in offset:0 atIndex:0];
            [enc setBuffer:score_out offset:0 atIndex:1];
            [enc setBuffer:b.indices_a offset:0 atIndex:2];
            [enc setBuffer:b.indices_b offset:0 atIndex:3];
            [enc setBuffer:b.dev_leaf_state offset:0 atIndex:4];
            [enc setBuffer:b.dev_tree_ctrl offset:0 atIndex:5];
            [enc setBuffer:b.dev_part_tiles offset:0 atIndex:6];
            [enc setBytes:&params[i] length:sizeof(params[i]) atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:b.dev_indirect_args
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:group];
          }
        }
        barrier();
        for (int i = 0; i < count; ++i) {
          Swap(slots[i], &round.io[first + i]);
        }
      }
      enc_guard.end();
      [cb commit];
      round.cbs.push_back(cb);
    }
    queued_shrinkage = shrinkage;
  }

  /*! \brief Whether int32 histograms kept enough levels for ordinary rows (see PrepareTreeGradients). */
  bool EnoughLevels(const MetalRoundTreeIO& io) const {
    const auto& st = *reinterpret_cast<const metal::MetalRoundTreeStats*>(io.stats.contents);
    const auto* blocks = reinterpret_cast<const metal::MetalRoundBlockStats*>(io.blocks.contents);
    const double n = static_cast<double>(st.num_rows);
    const auto enough = [&](double sum_abs, double max_abs, double scale, bool dithered, double small_sum,
                            double small_cnt) {
      if (!std::isfinite(sum_abs) || !std::isfinite(max_abs)) return false;
      if (sum_abs <= 0.0 || !dithered) return true;
      double levels = scale * sum_abs / n;
      if (st.num_rows > 1u && max_abs > 16.0 * sum_abs / n) {
        levels = std::min(levels, scale * ((small_cnt >= 0.01 * n && small_cnt > 0.0)
                                               ? small_sum / small_cnt
                                               : std::max(0.0, sum_abs - max_abs) / (n - 1.0)));
      }
      return levels <= 0.0 || levels >= kMinDitheredLevels;
    };
    double sum_g = 0.0, sum_h = 0.0, cnt_g = 0.0, cnt_h = 0.0;
    if (st.dither_g != 0u || st.dither_h != 0u) {
      for (uint32_t b = 0; b < num_blocks; ++b) {
        sum_g += blocks[b].small_sum_g;
        sum_h += blocks[b].small_sum_h;
        cnt_g += blocks[b].small_cnt_g;
        cnt_h += blocks[b].small_cnt_h;
      }
    }
    return enough(st.sum_abs_g, st.max_abs_g, st.scale_g, st.dither_g != 0u, sum_g, cnt_g) &&
           (is_constant_hessian || enough(st.sum_abs_h, st.max_abs_h, st.scale_h, st.dither_h != 0u, sum_h, cnt_h));
  }

  std::unique_ptr<Tree> BuildTree(MetalRoundTreeIO* io) {
    MetalTreeLearner* learner = main();
    const auto& st = *reinterpret_cast<const metal::MetalRoundTreeStats*>(io->stats.contents);
    learner->constraints_->Reset();
    learner->leaf_count_[0] = static_cast<data_size_t>(st.num_rows);
    learner->leaf_states_[0] = {};
    learner->leaf_states_[0].sum_grad = static_cast<double>(st.sum_g_hi) + static_cast<double>(st.sum_g_lo);
    learner->leaf_states_[0].sum_hess = static_cast<double>(st.sum_h_hi) + static_cast<double>(st.sum_h_lo);
    learner->inv_scale_g_ = 1.0 / static_cast<double>(st.scale_g);
    learner->inv_scale_h_ = is_constant_hessian ? 1.0 : 1.0 / static_cast<double>(st.scale_h);
    Swap(learner, io);
    std::unique_ptr<Tree> tree = learner->CreateInitializedRootTree();
    int depth = 0;
    learner->CommitCompleteDeviceTreeSplits(tree.get(), &depth);
    if (learner->GrowsBestFirstByLevels()) {
      learner->UpdateBestFirstLevels();
    }
    Swap(learner, io);
    return tree;
  }
};

MetalRoundTrainer::MetalRoundTrainer(const Config* config, const Dataset* train_data, bool is_constant_hessian,
                                     int num_class, TreeLearner* main_learner)
    : impl_(new Impl()) {
  auto* main = dynamic_cast<MetalTreeLearner*>(main_learner);
  CHECK_NOTNULL(main);
  Impl& s = *impl_;
  s.config = config;
  s.train_data = train_data;
  s.is_constant_hessian = is_constant_hessian;
  s.num_class = num_class;
  s.num_data = train_data->num_data();
  s.num_blocks = static_cast<uint32_t>((s.num_data + Impl::kBlockRows - 1) / Impl::kBlockRows);
  s.slots.push_back(main);
  s.dev = main->metal_->dev;
  s.queue = main->metal_->queue;
  s.EnsureSlots();
  s.Allocate();
  s.next_tree_counter = main->tree_counter();
}

MetalRoundTrainer::~MetalRoundTrainer() {
  impl_->WaitAll();
}

void MetalRoundTrainer::DropQueued() {
  impl_->DropQueued();
}

bool MetalRoundTrainer::ResetConfig(const Config* config) {
  Impl& s = *impl_;
  s.DropQueued();
  if (!Supports(s.main(), s.num_class, {})) {
    return false;
  }
  for (const MetalTreeLearner* slot : s.slots) {
    if (slot->metal_->feat_meta != s.main()->metal_->feat_meta) return false;  // the main learner has new columns
  }
  s.config = config;
  for (size_t i = 1; i < s.slots.size(); ++i) {
    s.slots[i]->ResetConfig(config);
  }
  // num_leaves and max_depth set the buffer sizes
  for (Impl::Round& round : s.rounds) {
    round.io.clear();
  }
  s.Allocate();
  return true;
}

bool MetalRoundTrainer::Supports(TreeLearner* learner, int num_class,
                                 const SampleStrategy::DeviceSampleSpec& sample) {
  auto* metal = dynamic_cast<MetalTreeLearner*>(learner);
  if (metal == nullptr || !metal->RoundsSupported()) {
    return false;
  }
  // Rows that were not drawn get their scores from a walk down the tree, which reads the columns.
  if (sample.kind != SampleStrategy::DeviceSampleSpec::Kind::kAllRows && !metal->has_col_bins_) {
    return false;
  }
  // Scores and gradients: 8 bytes per row and class, in every score buffer and once for the gradients
  size_t bytes = static_cast<size_t>(metal->num_data_) * static_cast<size_t>(num_class) * 8ULL *
                 (Impl::kScoreBuffers + 1);
  // Records of the trees, for every class of every round in flight (AllocateIO)
  const size_t leaves = static_cast<size_t>(metal->config_->num_leaves) *
                        (metal->GrowsBestFirstByLevels() ? static_cast<size_t>(kBestFirstGrowth) : 1ULL);
  bytes += leaves * (sizeof(metal::MetalDevLeafState) + sizeof(metal::MetalDevSplitRecord) + 9ULL * sizeof(uint32_t)) *
           static_cast<size_t>(num_class) * kRoundsInFlight;
  return bytes < metal::MetalContext::Instance().RecommendedMaxWorkingSetSize() / 4;
}

bool MetalRoundTrainer::TrainRound(const ObjectiveFunction::DeviceGradientSpec& spec, const SampleStrategy& sampler,
                                   const SampleStrategy::DeviceSampleSpec& sample, int iter, double shrinkage,
                                   int rounds_left, ScoreUpdater* scores,
                                   const std::function<bool(int)>& checks_at,
                                   const std::function<void(double)>& check_gradients,
                                   std::vector<std::unique_ptr<Tree>>* trees, data_size_t* num_sampled) {
  Impl& s = *impl_;
  if (s.score_owner != scores || s.score_version != scores->host_version() || !s.uploaded ||
      s.field_version != s.train_data->field_version()) {
    s.DropQueued();
    s.Upload(spec, scores);
    s.next_tree_counter = s.main()->tree_counter();
  } else if (s.queued_shrinkage != shrinkage) {
    s.DropQueued();
  }
  const uint64_t first_round = s.next_collect;
  const auto submit = [&]() {
    const int at = iter + static_cast<int>(s.next_submit - first_round);
    s.Submit(spec, sample, at, shrinkage, checks_at(at));
  };
  if (s.next_collect == s.next_submit) {
    s.next_tree_counter = s.main()->tree_counter();  // the host may have grown trees that found no split
    if (sample.kind == SampleStrategy::DeviceSampleSpec::Kind::kBagging) {
      s.UploadStreams(sampler, iter);  // no round reads them now, and the host may have drawn since the last upload
    }
    submit();
  }
  const auto queue_ahead = [&]() {
    const int ahead = (s.calm_rounds >= Impl::kCalmRounds) ? kRoundsInFlight : 0;
    while (s.next_submit - s.next_collect < static_cast<uint64_t>(std::min(ahead, rounds_left))) {
      submit();
    }
  };
  queue_ahead();

  Impl::Round& round = s.rounds[s.next_collect % s.rounds.size()];
  for (id<MTLCommandBuffer> cb : round.cbs) {
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      Log::Fatal("A Metal training round failed: %s",
                 cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
    }
  }
  bool any_split = false;
  bool usable = true;
  bool unfinished = false;
  for (const auto& io : round.io) {
    const auto* ctrl = reinterpret_cast<const metal::MetalDevTreeCtrl*>(io.dev_tree_ctrl.contents);
    unfinished = unfinished || ctrl->unfinished != 0u;
    usable = usable && s.EnoughLevels(io) && ctrl->unfinished == 0u && ctrl->num_leaves <= kMaxPlannedScoreLeaves;
    any_split = any_split || ctrl->did_any_split != 0u;
  }
  if (!usable || !any_split) {
    s.DropQueued();
    if (unfinished) {
      // All classes take their number of levels from the main learner, which may not be the one that grows this tree.
      uint32_t& levels = s.main()->best_first_levels_;
      levels = std::min(s.main()->MaxLevels(), levels + levels / 2u);
    }
    return false;
  }
  *num_sampled = static_cast<data_size_t>(
      reinterpret_cast<const metal::MetalRoundTreeStats*>(round.io[0].stats.contents)->num_rows);
  // Of all rows, as on the host: whether an outlier is in the bag says nothing about divergence.
  if (checks_at(iter)) {
    const double mean_abs_gradient = static_cast<double>(*reinterpret_cast<const float*>(round.sum_abs.contents)) /
                                     static_cast<double>(s.num_gradients_sampled());
    try {
      check_gradients(mean_abs_gradient);
    } catch (...) {
      s.DropQueued();
      throw;
    }
  }
  round.cbs.clear();
  trees->clear();
  for (auto& io : round.io) {
    trees->push_back(s.BuildTree(&io));
  }
  s.main()->SetTreeCounter(round.tree_counter.back());
  s.main()->AdvanceMissingPolicyTreeCounter(static_cast<uint64_t>(s.num_class));
  ++s.next_collect;
  ++s.calm_rounds;
  --rounds_left;
  scores->SetDeviceScores(std::make_shared<Impl::RoundScores>(
      s.score[s.next_collect % Impl::kScoreBuffers], s.total_scores()));
  // The next round that is queued overwrites the scores from before this one, which nobody needs any more.
  queue_ahead();
  return true;
}

MetalForestTrainer::MetalForestTrainer(const Config* config,
                                       const Dataset* train_data,
                                       bool is_constant_hessian,
                                       TreeLearner* main_learner)
    : config_(config),
      train_data_(train_data),
      is_constant_hessian_(is_constant_hessian) {
  CHECK(Supports(main_learner));
  MetalTreeLearner* main = static_cast<MetalTreeLearner*>(main_learner);
  main->PresizeDeviceTreeBuffers();
  slots_.push_back(main);
}

MetalForestTrainer::~MetalForestTrainer() = default;

bool MetalForestTrainer::Supports(TreeLearner* learner) {
  auto* metal = dynamic_cast<MetalTreeLearner*>(learner);
  return metal != nullptr && metal->ForestConcurrentSupported();
}

int MetalForestTrainer::EnsureSlots(int wanted) {
  const int capped = std::max(1, std::min(wanted, kMaxConcurrentSlots));
  if (num_slots() >= capped) {
    return num_slots();
  }
  const size_t max_ws = metal::MetalContext::Instance().RecommendedMaxWorkingSetSize();
  const size_t slot_bytes = slots_[0]->EstimateMulticlassSlotBytes();
  while (num_slots() < capped) {
    if (max_ws > 0 && slot_bytes * static_cast<size_t>(num_slots() + 1) > max_ws / 2) {
      break;
    }
    std::unique_ptr<TreeLearner> created(
        TreeLearner::CreateTreeLearner(config_->tree_learner, config_->device_type, config_, false));
    MetalTreeLearner* slot = dynamic_cast<MetalTreeLearner*>(created.get());
    CHECK(slot != nullptr);
    slot->EnableSharedDatasetFrom(slots_[0]);
    slot->Init(train_data_, is_constant_hessian_);
    slot->PresizeDeviceTreeBuffers();
    slots_.push_back(slot);
    owned_.push_back(std::move(created));
  }
  return num_slots();
}

TreeLearner* MetalForestTrainer::learner(int slot) const {
  CHECK_GE(slot, 0);
  CHECK_LT(slot, num_slots());
  return slots_[static_cast<size_t>(slot)];
}

void MetalForestTrainer::ResetConfig(const Config* config) {
  config_ = config;
  for (int slot = 1; slot < num_slots(); ++slot) {
    slots_[static_cast<size_t>(slot)]->ResetConfig(config);
    slots_[static_cast<size_t>(slot)]->SyncSharedErrorFeedbackFrom(slots_[0]);
  }
}

void MetalForestTrainer::SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
  for (int slot = 1; slot < num_slots(); ++slot) {
    slots_[static_cast<size_t>(slot)]->SetAllowedFeatures(allowed_raw_mask);
  }
}

void MetalForestTrainer::RewindTo(int job_index) {
  if (job_index < 0 || job_index >= static_cast<int>(job_tree_counters_.size())) {
    return;
  }
  MetalTreeLearner* main = slots_[0];
  main->SetTreeCounter(job_tree_counters_[static_cast<size_t>(job_index)]);
  if (job_samplers_[static_cast<size_t>(job_index)] != nullptr) {
    *main->mutable_col_sampler() = *job_samplers_[static_cast<size_t>(job_index)];
  }
}

void MetalForestTrainer::Train(const std::vector<Job>& jobs,
                               std::vector<std::unique_ptr<Tree>>* trees) {
  trees->clear();
  const int n_jobs = static_cast<int>(jobs.size());
  trees->resize(static_cast<size_t>(n_jobs));
  if (n_jobs == 0) {
    job_tree_counters_.clear();
    job_samplers_.clear();
    return;
  }

  MetalTreeLearner* const main = slots_[0];
  const uint64_t base_tc = main->tree_counter();
  ColSampler* const sampler = main->mutable_col_sampler();

  job_tree_counters_.resize(static_cast<size_t>(n_jobs));
  job_samplers_.resize(static_cast<size_t>(n_jobs));
  std::vector<std::vector<int8_t>> feat_used_per_job(static_cast<size_t>(n_jobs));

  for (int j = 0; j < n_jobs; ++j) {
    job_tree_counters_[static_cast<size_t>(j)] = base_tc + static_cast<uint64_t>(j);
    job_samplers_[static_cast<size_t>(j)].reset(new ColSampler(*sampler));
    sampler->ResetByTree();
    feat_used_per_job[static_cast<size_t>(j)] = sampler->is_feature_used_bytree();
  }

  const int S = num_slots();
  std::vector<MetalTreeLearner::AsyncTreeJob> slot_jobs(static_cast<size_t>(S));
  std::vector<int> slot_job_idx(static_cast<size_t>(S), -1);

  auto finalize_slot = [&](int w) {
    const int j_done = slot_job_idx[static_cast<size_t>(w)];
    if (j_done < 0) return;
    MetalTreeLearner* const slot_learner = slots_[static_cast<size_t>(w)];
    (*trees)[static_cast<size_t>(j_done)] =
        slot_learner->FinalizeCompleteDeviceTreeAsync(&slot_jobs[static_cast<size_t>(w)]);
    slot_learner->SetErrorFeedbackClass(-1);
    slot_job_idx[static_cast<size_t>(w)] = -1;
  };

  try {
    // Ring-pipeline independent RF tree CBs across S concurrent Metal command queues so
    // the GPU stays continuously saturated without batch drain barriers!
    for (int j = 0; j < n_jobs; ++j) {
      const Job& jb = jobs[static_cast<size_t>(j)];
      const int w = (jb.slot >= 0) ? jb.slot : (j % S);
      CHECK_GE(w, 0);
      CHECK_LT(w, S);
      if (slot_job_idx[static_cast<size_t>(w)] >= 0) {
        finalize_slot(w);
      }
      MetalTreeLearner* const slot_learner = slots_[static_cast<size_t>(w)];
      slot_learner->SetTreeCounter(base_tc + static_cast<uint64_t>(j) + 1ULL);
      slot_learner->SetErrorFeedbackClass(jb.quant_ef_slot);
      slot_jobs[static_cast<size_t>(w)] = slot_learner->StartDeviceTreeAsync(
          jb.gradients, jb.hessians, feat_used_per_job[static_cast<size_t>(j)],
          jb.bag, jb.bag_cnt);
      slot_job_idx[static_cast<size_t>(w)] = j;
    }

    // Drain remaining in-flight slots in FIFO completion order.
    for (int j = std::max(0, n_jobs - S); j < n_jobs; ++j) {
      const Job& jb = jobs[static_cast<size_t>(j)];
      const int w = (jb.slot >= 0) ? jb.slot : (j % S);
      finalize_slot(w);
    }
    for (int w = 0; w < S; ++w) {
      finalize_slot(w);
    }
  } catch (...) {
    RewindTo(0);
    main->SetErrorFeedbackClass(-1);
    throw;
  }

  main->SetErrorFeedbackClass(-1);
  main->SetTreeCounter(base_tc + static_cast<uint64_t>(n_jobs));
}

}  // namespace Falcata

#endif  // USE_METAL
