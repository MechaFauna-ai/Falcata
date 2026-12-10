/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_tree_learner.hpp"

#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/bin.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../cost_effective_gradient_boosting.hpp"
#include "metal_kernels.hpp"

namespace Falcata {

namespace {

constexpr const char* kMetalTreeLibKey = "falcata_treelearner_v1";
constexpr size_t kMaxColBinsBytes = 256ULL * 1024ULL * 1024ULL;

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

inline double SplitMixUnit(uint64_t x) {
  // 53-bit uniform in [0, 1)
  return static_cast<double>(SplitMix64(x) >> 11) * (1.0 / 9007199254740992.0);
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
    if (bit_type == 4) {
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

void ExtractSingleFeatureU16(const Dataset* ds, int inner_feat, data_size_t num_data, uint16_t* dst) {
  uint8_t bit_type = 0;
  uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
  const void* ptr = ds->GetDenseFeatureData(inner_feat, &bit_type, &min_bin, &max_bin, &most_freq_bin);
  const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
  if (ptr != nullptr && bit_type == 16) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    for (data_size_t i = 0; i < num_data; ++i) {
      uint32_t raw = p16[i];
      dst[i] = static_cast<uint16_t>((raw >= min_bin && raw <= max_bin) ? (raw - min_bin + offset) : most_freq_bin);
    }
    return;
  }
  if (ptr != nullptr && bit_type == 32) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
    for (data_size_t i = 0; i < num_data; ++i) {
      uint32_t raw = p32[i];
      dst[i] = static_cast<uint16_t>((raw >= min_bin && raw <= max_bin) ? (raw - min_bin + offset) : most_freq_bin);
    }
    return;
  }
  std::unique_ptr<BinIterator> iter(ds->FeatureIterator(inner_feat));
  iter->Reset(0);
  for (data_size_t i = 0; i < num_data; ++i) {
    dst[i] = static_cast<uint16_t>(iter->Get(i));
  }
}

inline bool FindInBitsetU32(const uint32_t* bits, int n_words, uint32_t val) {
  int word = static_cast<int>(val >> 5);
  if (word >= n_words) return false;
  return (bits[word] & (1u << (val & 31u))) != 0u;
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
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nthreads);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nthreads);
    data_size_t lc = 0;
    for (data_size_t i = s; i < e; ++i) {
      if (go_left(idx[i])) ++lc;
    }
    counts[tid] = lc;
    #pragma omp barrier
    #pragma omp single
    {
      for (int t = 0; t < nthreads; ++t) {
        offsets[t + 1] = offsets[t] + counts[t];
      }
      total_left = offsets[nthreads];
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

}  // namespace

struct MetalTreeLearner::MetalBuffers {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso_hist_col_vec4 = nil;
  id<MTLComputePipelineState> pso_hist_col_packed16 = nil;
  id<MTLComputePipelineState> pso_hist_col_idx = nil;
  id<MTLComputePipelineState> pso_hist_row_8feat = nil;
  id<MTLComputePipelineState> pso_reduce_partials = nil;
  id<MTLComputePipelineState> pso_hist_sub = nil;
  id<MTLComputePipelineState> pso_split_sg = nil;

  id<MTLBuffer> row_bins = nil;
  id<MTLBuffer> col_bins = nil;
  id<MTLBuffer> feat_meta = nil;
  id<MTLBuffer> indices_buf = nil;
  id<MTLBuffer> grad_i32 = nil;
  id<MTLBuffer> hess_i32 = nil;
  id<MTLBuffer> packed_gh = nil;
  id<MTLBuffer> hist_g = nil;
  id<MTLBuffer> hist_h = nil;
  id<MTLBuffer> partial_g = nil;
  id<MTLBuffer> partial_h = nil;
  id<MTLBuffer> active_feats = nil;
  id<MTLBuffer> hist_leaves = nil;
  id<MTLBuffer> sub_pairs = nil;
  id<MTLBuffer> split_leaves = nil;
  id<MTLBuffer> split_out = nil;

  data_size_t* indices_ptr = nullptr;
  int32_t* grad_ptr = nullptr;
  int32_t* hess_ptr = nullptr;
  uint32_t* packed_ptr = nullptr;
  uint8_t* row_bins_ptr = nullptr;
  uint8_t* col_bins_ptr = nullptr;
  int64_t* hist_g_ptr = nullptr;
  int64_t* hist_h_ptr = nullptr;
  metal::MetalSplitOut* split_out_ptr = nullptr;

  MetalBuffers() {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalTreeLearner requested, but no Metal device is available.");
    }
    dev = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const char* src = metal::GetTreeLearnerMetalSource();
    pso_hist_col_vec4 = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "hist_col_vec4_long");
    pso_hist_col_packed16 = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "hist_col_vec4_packed16");
    pso_hist_col_idx = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "hist_col_indexed_long");
    pso_hist_row_8feat = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "hist_row_level_8feat_long");
    pso_reduce_partials = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "reduce_partials_long");
    pso_hist_sub = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "hist_subtract_long");
    pso_split_sg = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        kMetalTreeLibKey, src, "split_find_numerical_simdgroup");
  }
};

MetalTreeLearner::MetalTreeLearner(const Config* config)
    : SerialTreeLearner(config), metal_(new MetalBuffers()) {}

MetalTreeLearner::~MetalTreeLearner() = default;

void MetalTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  train_data_ = train_data;
  full_train_data_ = train_data;
  is_constant_hessian_ = is_constant_hessian;
  num_data_ = train_data_->num_data();
  num_features_ = train_data_->num_features();

  best_split_per_leaf_.resize(config_->num_leaves);
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, num_features_));
  col_sampler_.SetTrainingData(train_data_);
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    cegb_.reset(new CostEfficientGradientBoosting(this));
    cegb_->Init();
  }

  leaf_begin_.assign(config_->num_leaves, 0);
  leaf_count_.assign(config_->num_leaves, 0);
  leaf_states_.resize(config_->num_leaves);
  used_data_indices_ = nullptr;
  used_data_count_ = num_data_;

  ExtractDatasetToMetal();
  AllocateHistBuffers(config_->num_leaves);

  Log::Info("Number of data points in the train set: %d, number of used features: %d (Metal GPU: %s)",
            num_data_, num_features_, metal::MetalDeviceName().c_str());
}

void MetalTreeLearner::ResetIsConstantHessian(bool is_constant_hessian) {
  is_constant_hessian_ = is_constant_hessian;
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
  CHECK_EQ(num_features_, train_data_->num_features());
  if (reset_multi_val_bin) {
    col_sampler_.SetTrainingData(train_data_);
  }
  ExtractDatasetToMetal();
  if (cegb_ != nullptr) {
    cegb_->Init();
  }
}

void MetalTreeLearner::ResetConfig(const Config* config) {
  if (config_->num_leaves != config->num_leaves) {
    config_ = config;
    best_split_per_leaf_.resize(config_->num_leaves);
    leaf_begin_.assign(config_->num_leaves, 0);
    leaf_count_.assign(config_->num_leaves, 0);
    leaf_states_.resize(config_->num_leaves);
    AllocateHistBuffers(config_->num_leaves);
  } else {
    config_ = config;
  }
  col_sampler_.SetConfig(config_);
  if (num_features_ > 0) {
    HistogramPool::SetFeatureInfo<true, true>(train_data_, config_, &host_feat_metas_);
    for (int f = 0; f < num_features_; ++f) {
      host_feat_metas_[f].offset = 0;
    }
    if (metal_->feat_meta != nil && gpu_num_features_ > 0) {
      auto* metas = reinterpret_cast<metal::MetalFeatMeta*>(metal_->feat_meta.contents);
      for (uint32_t g = 0; g < gpu_num_features_; ++g) {
        int f = gpu_to_feat_[g];
        metas[g].penalty = static_cast<float>(host_feat_metas_[f].penalty);
      }
    }
  }
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    if (cegb_ == nullptr) {
      cegb_.reset(new CostEfficientGradientBoosting(this));
    }
    cegb_->Init();
  } else {
    cegb_.reset();
  }
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, num_features_));
}

void MetalTreeLearner::ExtractDatasetToMetal() {
  feat_to_gpu_.assign(num_features_, -1);
  gpu_to_feat_.clear();
  wide_feats_.clear();
  wide_cols_.clear();

  for (int f = 0; f < num_features_; ++f) {
    if (train_data_->FeatureNumBin(f) <= 256) {
      feat_to_gpu_[f] = static_cast<int32_t>(gpu_to_feat_.size());
      gpu_to_feat_.push_back(f);
    } else {
      wide_feats_.push_back(f);
    }
  }
  gpu_num_features_ = static_cast<uint32_t>(gpu_to_feat_.size());
  f_pad_ = (gpu_num_features_ + 7u) & ~7u;
  if (f_pad_ == 0 && num_data_ > 0) f_pad_ = 8u;
  n_pad_ = (static_cast<uint32_t>(num_data_) + 3u) & ~3u;
  if (n_pad_ == 0) n_pad_ = 4u;

  if (num_features_ > 0) {
    HistogramPool::SetFeatureInfo<true, true>(train_data_, config_, &host_feat_metas_);
    for (int f = 0; f < num_features_; ++f) {
      host_feat_metas_[f].offset = 0;
    }
  }

  EnsureSharedBuffer(metal_->dev, metal_->indices_buf, static_cast<size_t>(num_data_) * sizeof(data_size_t));
  metal_->indices_ptr = reinterpret_cast<data_size_t*>(metal_->indices_buf.contents);
  scratch_indices_.resize(num_data_);

  EnsureSharedBuffer(metal_->dev, metal_->grad_i32, static_cast<size_t>(n_pad_) * sizeof(int32_t));
  EnsureSharedBuffer(metal_->dev, metal_->hess_i32, static_cast<size_t>(n_pad_) * sizeof(int32_t));
  EnsureSharedBuffer(metal_->dev, metal_->packed_gh, static_cast<size_t>(n_pad_) * sizeof(uint32_t));
  metal_->grad_ptr = reinterpret_cast<int32_t*>(metal_->grad_i32.contents);
  metal_->hess_ptr = reinterpret_cast<int32_t*>(metal_->hess_i32.contents);
  metal_->packed_ptr = reinterpret_cast<uint32_t*>(metal_->packed_gh.contents);

  if (gpu_num_features_ > 0 && num_data_ > 0) {
    size_t row_bytes = static_cast<size_t>(num_data_) * f_pad_;
    size_t col_bytes = static_cast<size_t>(gpu_num_features_) * n_pad_;
    has_col_bins_ = (col_bytes <= kMaxColBinsBytes);

    EnsureSharedBuffer(metal_->dev, metal_->row_bins, row_bytes);
    metal_->row_bins_ptr = reinterpret_cast<uint8_t*>(metal_->row_bins.contents);

    if (has_col_bins_) {
      EnsureSharedBuffer(metal_->dev, metal_->col_bins, col_bytes);
      metal_->col_bins_ptr = reinterpret_cast<uint8_t*>(metal_->col_bins.contents);
    } else {
      metal_->col_bins = nil;
      metal_->col_bins_ptr = nullptr;
    }

    EnsureSharedBuffer(metal_->dev, metal_->feat_meta,
                       static_cast<size_t>(gpu_num_features_) * sizeof(metal::MetalFeatMeta));
    auto* metas = reinterpret_cast<metal::MetalFeatMeta*>(metal_->feat_meta.contents);
    for (uint32_t g = 0; g < gpu_num_features_; ++g) {
      int f = gpu_to_feat_[g];
      const BinMapper* bm = train_data_->FeatureBinMapper(f);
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
      metas[g].pad[0] = metas[g].pad[1] = metas[g].pad[2] = 0u;
    }

    EnsureSharedBuffer(metal_->dev, metal_->active_feats,
                       static_cast<size_t>(gpu_num_features_) * sizeof(uint32_t));

    if (has_col_bins_) {
      // Extract into column-major first, then cache-blocked transpose into row-major
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
      for (uint32_t g = 0; g < gpu_num_features_; ++g) {
        uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
        ExtractSingleFeatureU8(train_data_, gpu_to_feat_[g], num_data_, col);
        for (uint32_t k = static_cast<uint32_t>(num_data_); k < n_pad_; ++k) {
          col[k] = 0u;
        }
      }
      constexpr data_size_t kRowTile = 64;
      const data_size_t n_tiles = (num_data_ + kRowTile - 1) / kRowTile;
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t rt = 0; rt < n_tiles; ++rt) {
        const data_size_t r0 = rt * kRowTile;
        const data_size_t r1 = std::min(r0 + kRowTile, num_data_);
        for (uint32_t g0 = 0; g0 < gpu_num_features_; g0 += 16u) {
          const uint32_t g1 = std::min(g0 + 16u, gpu_num_features_);
          for (data_size_t r = r0; r < r1; ++r) {
            uint8_t* dst = metal_->row_bins_ptr + static_cast<size_t>(r) * f_pad_ + g0;
            for (uint32_t g = g0; g < g1; ++g) {
              dst[g - g0] = metal_->col_bins_ptr[static_cast<size_t>(g) * n_pad_ + r];
            }
          }
        }
        if (f_pad_ > gpu_num_features_) {
          for (data_size_t r = r0; r < r1; ++r) {
            std::memset(metal_->row_bins_ptr + static_cast<size_t>(r) * f_pad_ + gpu_num_features_,
                        0, f_pad_ - gpu_num_features_);
          }
        }
      }
    } else {
      // Large dataset: extract directly to row-major in feature-chunked OpenMP
      std::memset(metal_->row_bins_ptr, 0, row_bytes);
      #pragma omp parallel num_threads(OMP_NUM_THREADS())
      {
        std::vector<uint8_t> tmp(static_cast<size_t>(num_data_));
        #pragma omp for schedule(dynamic, 1)
        for (uint32_t g = 0; g < gpu_num_features_; ++g) {
          ExtractSingleFeatureU8(train_data_, gpu_to_feat_[g], num_data_, tmp.data());
          for (data_size_t r = 0; r < num_data_; ++r) {
            metal_->row_bins_ptr[static_cast<size_t>(r) * f_pad_ + g] = tmp[r];
          }
        }
      }
    }
  }

  if (!wide_feats_.empty() && num_data_ > 0) {
    wide_cols_.resize(wide_feats_.size());
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
    for (size_t wi = 0; wi < wide_feats_.size(); ++wi) {
      wide_cols_[wi].resize(static_cast<size_t>(num_data_));
      ExtractSingleFeatureU16(train_data_, wide_feats_[wi], num_data_, wide_cols_[wi].data());
    }
  }
}

void MetalTreeLearner::AllocateHistBuffers(int num_leaves) {
  if (gpu_num_features_ == 0 || num_leaves <= 0) return;
  size_t hist_elems = static_cast<size_t>(num_leaves) * gpu_num_features_ * 256ULL;
  size_t hist_bytes = hist_elems * sizeof(int64_t);
  EnsureSharedBuffer(metal_->dev, metal_->hist_g, hist_bytes);
  EnsureSharedBuffer(metal_->dev, metal_->hist_h, hist_bytes);
  metal_->hist_g_ptr = reinterpret_cast<int64_t*>(metal_->hist_g.contents);
  metal_->hist_h_ptr = reinterpret_cast<int64_t*>(metal_->hist_h.contents);

  EnsureSharedBuffer(metal_->dev, metal_->hist_leaves,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalHistLeafDesc));
  EnsureSharedBuffer(metal_->dev, metal_->sub_pairs,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalSubPair));
  EnsureSharedBuffer(metal_->dev, metal_->split_leaves,
                     static_cast<size_t>(num_leaves) * sizeof(metal::MetalSplitLeafDesc));
  EnsureSharedBuffer(metal_->dev, metal_->split_out,
                     static_cast<size_t>(num_leaves) * gpu_num_features_ * sizeof(metal::MetalSplitOut));
  metal_->split_out_ptr = reinterpret_cast<metal::MetalSplitOut*>(metal_->split_out.contents);
}

void MetalTreeLearner::SetBaggingData(const Dataset* subset,
                                      const data_size_t* used_indices,
                                      data_size_t num_data) {
  if (subset == nullptr) {
    if (train_data_ != full_train_data_) {
      ResetTrainingDataInner(full_train_data_, is_constant_hessian_, false);
    }
    used_data_indices_ = used_indices;
    used_data_count_ = num_data;
  } else {
    used_data_indices_ = nullptr;
    used_data_count_ = num_data;
    ResetTrainingDataInner(subset, is_constant_hessian_, false);
  }
}

void MetalTreeLearner::PrepareTreeGradients(const score_t* gradients, const score_t* hessians) {
  const data_size_t n_used = leaf_count_[0];
  if (n_used <= 0) {
    leaf_states_[0].sum_grad = 0.0;
    leaf_states_[0].sum_hess = 0.0;
    return;
  }
  const bool has_bag = (used_data_indices_ != nullptr);
  const int nthreads = std::max(1, OMP_NUM_THREADS());

  std::vector<double> t_sg(nthreads, 0.0);
  std::vector<double> t_sh(nthreads, 0.0);
  std::vector<double> t_mg(nthreads, 0.0);
  std::vector<double> t_mh(nthreads, 0.0);

  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * n_used) / nthreads);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * n_used) / nthreads);
    double sg = 0.0, sh = 0.0, mg = 0.0, mh = 0.0;
    if (!has_bag) {
      for (data_size_t i = s; i < e; ++i) {
        double g = static_cast<double>(gradients[i]);
        double h = static_cast<double>(hessians[i]);
        sg += g;
        sh += h;
        double ag = std::fabs(g);
        double ah = std::fabs(h);
        if (ag > mg) mg = ag;
        if (ah > mh) mh = ah;
      }
    } else {
      for (data_size_t i = s; i < e; ++i) {
        data_size_t row = used_data_indices_[i];
        double g = static_cast<double>(gradients[row]);
        double h = static_cast<double>(hessians[row]);
        sg += g;
        sh += h;
        double ag = std::fabs(g);
        double ah = std::fabs(h);
        if (ag > mg) mg = ag;
        if (ah > mh) mh = ah;
      }
    }
    t_sg[tid] = sg;
    t_sh[tid] = sh;
    t_mg[tid] = mg;
    t_mh[tid] = mh;
  }

  double sum_g = 0.0, sum_h = 0.0, max_abs_g = 0.0, max_abs_h = 0.0;
  for (int t = 0; t < nthreads; ++t) {
    sum_g += t_sg[t];
    sum_h += t_sh[t];
    if (t_mg[t] > max_abs_g) max_abs_g = t_mg[t];
    if (t_mh[t] > max_abs_h) max_abs_h = t_mh[t];
  }
  leaf_states_[0].sum_grad = sum_g;
  leaf_states_[0].sum_hess = sum_h;

  const bool is_stoch = (config_->quant_mode == "stochastic");
  if (is_stoch) {
    const int qbins = std::max(2, config_->num_grad_quant_bins);
    const double g_step = (max_abs_g > 0.0) ? (max_abs_g / (static_cast<double>(qbins) * 0.5)) : 1.0;
    const double h_step = is_constant_hessian_
                              ? (max_abs_h > 0.0 ? max_abs_h : 1.0)
                              : ((max_abs_h > 0.0) ? (max_abs_h / static_cast<double>(qbins)) : 1.0);
    scale_g_ = 1.0 / g_step;
    inv_scale_g_ = g_step;
    scale_h_ = 1.0 / h_step;
    inv_scale_h_ = h_step;
    use_packed16_ = (qbins <= 128);

    const uint64_t tree_seed = static_cast<uint64_t>(config_->seed) +
                               tree_counter_ * 0x9E3779B97F4A7C15ULL;
    #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
    for (data_size_t i = 0; i < n_used; ++i) {
      data_size_t row = has_bag ? used_data_indices_[i] : i;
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
      metal_->grad_ptr[row] = qg;
      metal_->hess_ptr[row] = qh;
      if (use_packed16_) {
        metal_->packed_ptr[row] = static_cast<uint32_t>(qg) + (static_cast<uint32_t>(qh) << 16);
      }
    }
  } else {
    // High-precision 18-bit fixed-point per row, flushed every 2048 rows to int64_t (0 overflow)
    scale_g_ = (max_abs_g > 0.0) ? (std::ldexp(1.0, 18) / max_abs_g) : 1.0;
    inv_scale_g_ = 1.0 / scale_g_;
    use_packed16_ = false;
    if (is_constant_hessian_) {
      double h0 = static_cast<double>(hessians[has_bag ? used_data_indices_[0] : 0]);
      scale_h_ = 1.0;
      inv_scale_h_ = h0;
      #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
      for (data_size_t i = 0; i < n_used; ++i) {
        data_size_t row = has_bag ? used_data_indices_[i] : i;
        metal_->grad_ptr[row] = static_cast<int32_t>(std::llround(static_cast<double>(gradients[row]) * scale_g_));
        metal_->hess_ptr[row] = 1;
      }
    } else {
      scale_h_ = (max_abs_h > 0.0) ? (std::ldexp(1.0, 18) / max_abs_h) : 1.0;
      inv_scale_h_ = 1.0 / scale_h_;
      #pragma omp parallel for num_threads(nthreads) schedule(static, 1024) if (n_used >= 2048)
      for (data_size_t i = 0; i < n_used; ++i) {
        data_size_t row = has_bag ? used_data_indices_[i] : i;
        metal_->grad_ptr[row] = static_cast<int32_t>(std::llround(static_cast<double>(gradients[row]) * scale_g_));
        metal_->hess_ptr[row] = static_cast<int32_t>(std::llround(static_cast<double>(hessians[row]) * scale_h_));
      }
    }
  }
  for (uint32_t k = static_cast<uint32_t>(num_data_); k < n_pad_; ++k) {
    metal_->grad_ptr[k] = 0;
    metal_->hess_ptr[k] = 0;
    metal_->packed_ptr[k] = 0u;
  }
}

void MetalTreeLearner::RunGpuHistAndSplit(
    const std::vector<int>& compute_leaves,
    const std::vector<std::pair<int, int>>& sub_pairs,
    const std::vector<int>& eval_leaves,
    const std::vector<uint32_t>& active_gpu_feats,
    const Tree* /*tree*/,
    bool skip_gpu_split) {
  if (active_gpu_feats.empty()) return;
  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  std::memcpy(metal_->active_feats.contents, active_gpu_feats.data(),
              num_active * sizeof(uint32_t));

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [metal_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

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
        hdesc[k].pad = 0u;
        total_rows += leaf_count_[lid];
      }

      const bool is_contiguous_root =
          (K == 1u && compute_leaves[0] == 0 && used_data_indices_ == nullptr &&
           leaf_count_[0] == num_data_ && has_col_bins_);

      if (is_contiguous_root) {
        uint32_t B = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 200u / std::max(1u, num_active)));
        if (num_data_ < 32768) B = 1u;
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, gpu_num_features_, f_pad_,
            num_active, 1u, B, 0u};

        bool need_reduce = (B > 1u) || (num_active != gpu_num_features_);
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(num_active) * B * 256ULL * sizeof(int64_t);
          EnsureSharedBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsureSharedBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
        id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;

        if (use_packed16_) {
          [enc setComputePipelineState:metal_->pso_hist_col_packed16];
          [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->packed_gh offset:0 atIndex:1];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
          [enc setBuffer:dst_g offset:0 atIndex:3];
          [enc setBuffer:dst_h offset:0 atIndex:4];
          [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        } else {
          [enc setComputePipelineState:metal_->pso_hist_col_vec4];
          [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->grad_i32 offset:0 atIndex:1];
          [enc setBuffer:metal_->hess_i32 offset:0 atIndex:2];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:3];
          [enc setBuffer:dst_g offset:0 atIndex:4];
          [enc setBuffer:dst_h offset:0 atIndex:5];
          [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_active * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (B > 1u && need_reduce) {
          [enc setComputePipelineState:metal_->pso_reduce_partials];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBytes:&hp length:sizeof(hp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else if (K == 1u && has_col_bins_ && total_rows >= 32768ULL) {
        // Single large indexed leaf (e.g. bagged root or large leaf-wise split)
        uint32_t B = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 160u / std::max(1u, num_active)));
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, gpu_num_features_, f_pad_,
            num_active, 1u, B, 0u};
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(num_active) * B * 256ULL * sizeof(int64_t);
          EnsureSharedBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsureSharedBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
        id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;
        [enc setComputePipelineState:metal_->pso_hist_col_idx];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->grad_i32 offset:0 atIndex:1];
        [enc setBuffer:metal_->hess_i32 offset:0 atIndex:2];
        [enc setBuffer:metal_->indices_buf offset:0 atIndex:3];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:5];
        [enc setBuffer:dst_g offset:0 atIndex:6];
        [enc setBuffer:dst_h offset:0 atIndex:7];
        [enc setBytes:&hp length:sizeof(hp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(num_active * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (B > 1u) {
          [enc setComputePipelineState:metal_->pso_reduce_partials];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBytes:&hp length:sizeof(hp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else {
        // Level-batched (or multi-leaf / row-major) 8-features-per-TG kernel
        const uint32_t fgroups = (num_active + 7u) / 8u;
        const uint32_t tasks = K * fgroups;
        uint32_t B = 1u;
        if (tasks < 40u && total_rows >= 32768ULL) {
          B = std::min<uint32_t>(8u, std::max<uint32_t>(1u, 120u / std::max(1u, tasks)));
        }
        metal::MetalHistDispatchParams hp{
            static_cast<uint32_t>(num_data_), n_pad_, gpu_num_features_, f_pad_,
            num_active, K, B, 0u};
        if (B > 1u) {
          size_t pbytes = static_cast<size_t>(K) * num_active * B * 256ULL * sizeof(int64_t);
          EnsureSharedBuffer(metal_->dev, metal_->partial_g, pbytes);
          EnsureSharedBuffer(metal_->dev, metal_->partial_h, pbytes);
        }
        id<MTLBuffer> dst_g = (B > 1u) ? metal_->partial_g : metal_->hist_g;
        id<MTLBuffer> dst_h = (B > 1u) ? metal_->partial_h : metal_->hist_h;
        [enc setComputePipelineState:metal_->pso_hist_row_8feat];
        [enc setBuffer:metal_->row_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->grad_i32 offset:0 atIndex:1];
        [enc setBuffer:metal_->hess_i32 offset:0 atIndex:2];
        [enc setBuffer:metal_->indices_buf offset:0 atIndex:3];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:4];
        [enc setBuffer:metal_->hist_leaves offset:0 atIndex:5];
        [enc setBuffer:dst_g offset:0 atIndex:6];
        [enc setBuffer:dst_h offset:0 atIndex:7];
        [enc setBytes:&hp length:sizeof(hp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(tasks * B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (B > 1u) {
          [enc setComputePipelineState:metal_->pso_reduce_partials];
          [enc setBuffer:metal_->partial_g offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_h offset:0 atIndex:1];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_leaves offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_g offset:0 atIndex:4];
          [enc setBuffer:metal_->hist_h offset:0 atIndex:5];
          [enc setBytes:&hp length:sizeof(hp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(K * num_active, 1, 1)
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
      }
      uint32_t n_act_u = num_active;
      uint32_t f_gpu_u = gpu_num_features_;
      [enc setComputePipelineState:metal_->pso_hist_sub];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
      [enc setBuffer:metal_->sub_pairs offset:0 atIndex:3];
      [enc setBytes:&n_act_u length:sizeof(n_act_u) atIndex:4];
      [enc setBytes:&f_gpu_u length:sizeof(f_gpu_u) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(np * num_active, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 3. Numerical Best Split Finder (1 simdgroup per (leaf, active_feat), 4 SG/TG)
    if (!skip_gpu_split && !eval_leaves.empty()) {
      const uint32_t Ke = static_cast<uint32_t>(eval_leaves.size());
      auto* sld = reinterpret_cast<metal::MetalSplitLeafDesc*>(metal_->split_leaves.contents);
      for (uint32_t k = 0; k < Ke; ++k) {
        int lid = eval_leaves[k];
        const auto& st = leaf_states_[lid];
        sld[k].hist_slot = static_cast<uint32_t>(st.hist_slot);
        sld[k].num_data = static_cast<uint32_t>(leaf_count_[lid]);
        DoubleToDD(st.sum_grad, &sld[k].tot_g_hi, &sld[k].tot_g_lo);
        DoubleToDD(st.sum_hess, &sld[k].tot_h_hi, &sld[k].tot_h_lo);
        DoubleToDD(st.parent_output, &sld[k].parent_out_hi, &sld[k].parent_out_lo);
      }
      metal::MetalSplitDispatchParams sp{};
      sp.num_leaves = Ke;
      sp.num_active = num_active;
      sp.F_gpu = gpu_num_features_;
      sp.min_data_in_leaf = static_cast<uint32_t>(std::max(1, config_->min_data_in_leaf));
      DoubleToDD(inv_scale_g_, &sp.inv_scale_g_hi, &sp.inv_scale_g_lo);
      DoubleToDD(inv_scale_h_, &sp.inv_scale_h_hi, &sp.inv_scale_h_lo);
      sp.lambda_l1 = static_cast<float>(config_->lambda_l1);
      sp.lambda_l2 = static_cast<float>(config_->lambda_l2);
      sp.max_delta_step = static_cast<float>(config_->max_delta_step);
      sp.path_smooth = static_cast<float>(config_->path_smooth);
      sp.min_sum_hessian = static_cast<float>(config_->min_sum_hessian_in_leaf);
      sp.min_gain_to_split = static_cast<float>(config_->min_gain_to_split);

      const uint32_t total_tasks = Ke * num_active;
      const uint32_t sg_per_tg = 4u;
      const uint32_t num_tgs = (total_tasks + sg_per_tg - 1u) / sg_per_tg;
      [enc setComputePipelineState:metal_->pso_split_sg];
      [enc setBuffer:metal_->hist_g offset:0 atIndex:0];
      [enc setBuffer:metal_->hist_h offset:0 atIndex:1];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
      [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
      [enc setBuffer:metal_->split_leaves offset:0 atIndex:4];
      [enc setBuffer:metal_->split_out offset:0 atIndex:5];
      [enc setBytes:&sp length:sizeof(sp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(sg_per_tg * 32u, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
  }
}

void MetalTreeLearner::RunCpuHistAndSub(
    int smaller_leaf, int parent_slot, bool do_subtract,
    const std::vector<uint32_t>& active_gpu_feats) {
  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  if (num_active == 0) return;
  const data_size_t begin = leaf_begin_[smaller_leaf];
  const data_size_t cnt = leaf_count_[smaller_leaf];
  const int small_slot = leaf_states_[smaller_leaf].hist_slot;
  const data_size_t* idx = metal_->indices_ptr + begin;
  const int32_t* gi = metal_->grad_ptr;
  const int32_t* hi = metal_->hess_ptr;

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1) if (static_cast<uint64_t>(cnt) * num_active >= 16384ULL)
  for (uint32_t a = 0; a < num_active; ++a) {
    const uint32_t g = active_gpu_feats[a];
    const int nb = host_feat_metas_[gpu_to_feat_[g]].num_bin;
    int64_t* sg = metal_->hist_g_ptr + (static_cast<size_t>(small_slot) * gpu_num_features_ + g) * 256ULL;
    int64_t* sh = metal_->hist_h_ptr + (static_cast<size_t>(small_slot) * gpu_num_features_ + g) * 256ULL;
    std::memset(sg, 0, static_cast<size_t>(nb) * sizeof(int64_t));
    std::memset(sh, 0, static_cast<size_t>(nb) * sizeof(int64_t));
    if (has_col_bins_) {
      const uint8_t* col = metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t r = idx[i];
        const uint8_t b = col[r];
        sg[b] += gi[r];
        sh[b] += hi[r];
      }
    } else {
      const uint8_t* rb = metal_->row_bins_ptr;
      const uint32_t f_pad = f_pad_;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t r = idx[i];
        const uint8_t b = rb[static_cast<size_t>(r) * f_pad + g];
        sg[b] += gi[r];
        sh[b] += hi[r];
      }
    }
    if (do_subtract) {
      int64_t* pg = metal_->hist_g_ptr + (static_cast<size_t>(parent_slot) * gpu_num_features_ + g) * 256ULL;
      int64_t* ph = metal_->hist_h_ptr + (static_cast<size_t>(parent_slot) * gpu_num_features_ + g) * 256ULL;
      for (int b = 0; b < nb; ++b) {
        pg[b] -= sg[b];
        ph[b] -= sh[b];
      }
    }
  }
}

void MetalTreeLearner::EvaluateCpuAndReduceSplits(
    const std::vector<int>& eval_leaves,
    const std::vector<uint32_t>& active_gpu_feats,
    const std::vector<int>& active_wide_feats,
    const Tree* tree,
    bool gpu_split_valid) {
  const bool use_mc = !config_->monotone_constraints.empty();
  const bool use_extra = config_->extra_trees;
  const bool use_cegb = (cegb_ != nullptr);
  const bool force_cpu_all_num = (use_mc || use_extra || use_cegb);
  const uint32_t num_active_gpu = static_cast<uint32_t>(active_gpu_feats.size());

  // Identify GPU features needing CPU evaluation (categorical, or all if MC/extra/CEGB)
  std::vector<uint32_t> cpu_eval_gpu_indices;
  cpu_eval_gpu_indices.reserve(num_active_gpu);
  for (uint32_t a = 0; a < num_active_gpu; ++a) {
    int inner_f = gpu_to_feat_[active_gpu_feats[a]];
    if (force_cpu_all_num || host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin || !gpu_split_valid) {
      cpu_eval_gpu_indices.push_back(a);
    }
  }

  for (size_t li = 0; li < eval_leaves.size(); ++li) {
    const int leaf = eval_leaves[li];
    const auto& lst = leaf_states_[leaf];
    const data_size_t leaf_cnt = leaf_count_[leaf];
    best_split_per_leaf_[leaf].Reset();

    if ((config_->max_depth > 0 && lst.depth >= config_->max_depth) ||
        leaf_cnt < 2 * config_->min_data_in_leaf) {
      continue;
    }

    std::vector<int8_t> node_used_scratch;
    const std::vector<int8_t>& node_used =
        col_sampler_.GetByNode(tree, leaf, &node_used_scratch);

    SplitInfo best;
    best.ResetAll();

    // 1. Reduce GPU numerical split results for this leaf
    if (gpu_split_valid && !force_cpu_all_num) {
      const metal::MetalSplitOut* row_out =
          metal_->split_out_ptr + li * static_cast<size_t>(num_active_gpu);
      int best_a = -1;
      double best_gain = kMinScore;
      int best_real_f = INT32_MAX;

      for (uint32_t a = 0; a < num_active_gpu; ++a) {
        const metal::MetalSplitOut& so = row_out[a];
        if ((so.bin_and_flag & (1u << 17)) == 0u) continue;
        uint32_t g = active_gpu_feats[a];
        int inner_f = gpu_to_feat_[g];
        if (host_feat_metas_[inner_f].bin_type == BinType::CategoricalBin) continue;
        if (!node_used[inner_f]) continue;

        double cand_gain = static_cast<double>(so.gain_hi) + static_cast<double>(so.gain_lo);
        if (std::isnan(cand_gain) || cand_gain <= 0.0) continue;
        int real_f = train_data_->RealFeatureIndex(inner_f);
        if (cand_gain > best_gain || (cand_gain == best_gain && real_f < best_real_f)) {
          best_gain = cand_gain;
          best_a = static_cast<int>(a);
          best_real_f = real_f;
        }
      }

      if (best_a >= 0) {
        const metal::MetalSplitOut& so = row_out[best_a];
        uint32_t g = active_gpu_feats[best_a];
        int inner_f = gpu_to_feat_[g];
        // Reconstruct exact bin sum from Metal histogram in unified memory
        const int64_t* hg = metal_->hist_g_ptr +
                            (static_cast<size_t>(lst.hist_slot) * gpu_num_features_ + g) * 256ULL;
        const int64_t* hh = metal_->hist_h_ptr +
                            (static_cast<size_t>(lst.hist_slot) * gpu_num_features_ + g) * 256ULL;
        int64_t tot_gi = 0, tot_hi = 0;
        int nb = host_feat_metas_[inner_f].num_bin;
        for (int b = 0; b < nb; ++b) {
          tot_gi += hg[b];
          tot_hi += hh[b];
        }
        const double tot_g_d = static_cast<double>(tot_gi) * inv_scale_g_;
        const double tot_h_d = static_cast<double>(tot_hi) * inv_scale_h_ + 2.0 * kEpsilon;
        const double lg_d = static_cast<double>(so.left_g) * inv_scale_g_;
        const double lh_d = static_cast<double>(so.left_h) * inv_scale_h_ + kEpsilon;
        const double rg_d = tot_g_d - lg_d;
        const double rh_d = tot_h_d - lh_d;
        const data_size_t lcnt = static_cast<data_size_t>(so.left_count);
        const data_size_t rcnt = leaf_cnt - lcnt;

        best.feature = best_real_f;
        best.threshold = so.bin_and_flag & 0xFFFFu;
        best.default_left = ((so.bin_and_flag >> 16) & 1u) != 0u;
        best.left_count = lcnt;
        best.right_count = rcnt;
        best.left_sum_gradient = lg_d;
        best.left_sum_hessian = lh_d - kEpsilon;
        best.right_sum_gradient = rg_d;
        best.right_sum_hessian = rh_d - kEpsilon;

        // Exact host SplitGainMath for leaf outputs and final gain
        const bool use_smooth = (config_->path_smooth > kEpsilon);
        auto calc_out = [&](double sg, double sh, data_size_t cnt) {
          if (use_smooth) {
            return FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, true>(
                sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
                BasicConstraint(), config_->path_smooth, cnt, lst.parent_output);
          } else {
            return FeatureHistogram::CalculateSplittedLeafOutput<false, true, true, false>(
                sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
                BasicConstraint(), config_->path_smooth, cnt, lst.parent_output);
          }
        };
        best.left_output = calc_out(lg_d, lh_d, lcnt);
        best.right_output = calc_out(rg_d, rh_d, rcnt);

        auto leaf_gain_exact = [&](double sg, double sh, data_size_t cnt) {
          const bool use_max = (config_->max_delta_step > 0.0);
          if (!use_max && !use_smooth) {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, false, false>(
                      sg, sh, config_->lambda_l1, config_->lambda_l2, 0.0, 0.0, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, false, false>(
                      sg, sh, 0.0, config_->lambda_l2, 0.0, 0.0, cnt, lst.parent_output);
          } else if (use_smooth) {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, true, true>(
                      sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
                      config_->path_smooth, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, true, true>(
                      sg, sh, 0.0, config_->lambda_l2, config_->max_delta_step,
                      config_->path_smooth, cnt, lst.parent_output);
          } else {
            return (config_->lambda_l1 > 0.0)
                ? SplitGainMath::LeafGain<true, true, false>(
                      sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
                      0.0, cnt, lst.parent_output)
                : SplitGainMath::LeafGain<false, true, false>(
                      sg, sh, 0.0, config_->lambda_l2, config_->max_delta_step,
                      0.0, cnt, lst.parent_output);
          }
        };
        double par_gain = leaf_gain_exact(tot_g_d, tot_h_d, leaf_cnt);
        double spl_gain = leaf_gain_exact(lg_d, lh_d, lcnt) + leaf_gain_exact(rg_d, rh_d, rcnt);
        best.gain = (spl_gain - par_gain - config_->min_gain_to_split) *
                    host_feat_metas_[inner_f].penalty;
      }
    }

    // 2. CPU evaluation for categorical features (and MC/extra/CEGB features) from unified GPU histograms
    if (!cpu_eval_gpu_indices.empty()) {
      const int nthreads = std::min<int>(OMP_NUM_THREADS(), static_cast<int>(cpu_eval_gpu_indices.size()));
      std::vector<SplitInfo> t_best(std::max(1, nthreads));
      for (auto& tb : t_best) tb.ResetAll();

      #pragma omp parallel num_threads(std::max(1, nthreads))
      {
        const int tid = omp_get_thread_num();
        std::vector<hist_t> local_hist(512, 0.0);
        FeatureHistogram fh;
        SplitInfo scratch;

        #pragma omp for schedule(dynamic, 1)
        for (size_t ci = 0; ci < cpu_eval_gpu_indices.size(); ++ci) {
          uint32_t a = cpu_eval_gpu_indices[ci];
          uint32_t g = active_gpu_feats[a];
          int inner_f = gpu_to_feat_[g];
          int real_f = train_data_->RealFeatureIndex(inner_f);
          int nb = host_feat_metas_[inner_f].num_bin;

          const int64_t* hg = metal_->hist_g_ptr +
                              (static_cast<size_t>(lst.hist_slot) * gpu_num_features_ + g) * 256ULL;
          const int64_t* hh = metal_->hist_h_ptr +
                              (static_cast<size_t>(lst.hist_slot) * gpu_num_features_ + g) * 256ULL;
          double sum_g_hist = 0.0, sum_h_hist = 0.0;
          for (int b = 0; b < nb; ++b) {
            double vg = static_cast<double>(hg[b]) * inv_scale_g_;
            double vh = static_cast<double>(hh[b]) * inv_scale_h_;
            local_hist[2 * b] = vg;
            local_hist[2 * b + 1] = vh;
            sum_g_hist += vg;
            sum_h_hist += vh;
          }
          fh.Init(local_hist.data(), &host_feat_metas_[inner_f]);

          if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin && use_mc) {
            constraints_->RecomputeConstraintsIfNeeded(
                constraints_.get(), inner_f, ~leaf, nb);
          }
          scratch.ResetAll();
          double sg_use = (config_->quant_mode == "stochastic") ? sum_g_hist : lst.sum_grad;
          double sh_use = (config_->quant_mode == "stochastic") ? sum_h_hist : lst.sum_hess;
          fh.FindBestThreshold(sg_use, sh_use, leaf_cnt,
                               constraints_->GetFeatureConstraint(leaf, inner_f),
                               lst.parent_output, &scratch);
          scratch.feature = real_f;
          if (cegb_ != nullptr) {
            scratch.gain -= cegb_->DeltaGain(inner_f, real_f, leaf, leaf_cnt, scratch);
          }
          if (scratch.monotone_type != 0) {
            scratch.gain *= constraints_->ComputeMonotoneSplitGainPenalty(
                leaf, config_->monotone_penalty);
          }
          if (scratch > t_best[tid] && node_used[inner_f]) {
            t_best[tid] = scratch;
          }
        }
      }
      for (const auto& tb : t_best) {
        if (tb > best) best = tb;
      }
    }

    // 3. CPU fallback for wide features (> 256 bins) if any exist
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
        const uint16_t* wcol = wide_cols_[wi].data();
        for (data_size_t i = 0; i < leaf_cnt; ++i) {
          data_size_t r = idx_ptr[i];
          uint16_t b = wcol[r];
          wide_hist[2 * b] += gradients_[r];
          wide_hist[2 * b + 1] += hessians_[r];
        }
        FeatureHistogram fh;
        fh.Init(wide_hist.data(), &host_feat_metas_[inner_f]);
        if (host_feat_metas_[inner_f].bin_type == BinType::NumericalBin && use_mc) {
          constraints_->RecomputeConstraintsIfNeeded(constraints_.get(), inner_f, ~leaf, nb);
        }
        SplitInfo scratch;
        scratch.ResetAll();
        fh.FindBestThreshold(lst.sum_grad, lst.sum_hess, leaf_cnt,
                             constraints_->GetFeatureConstraint(leaf, inner_f),
                             lst.parent_output, &scratch);
        scratch.feature = train_data_->RealFeatureIndex(inner_f);
        if (cegb_ != nullptr) {
          scratch.gain -= cegb_->DeltaGain(inner_f, scratch.feature, leaf, leaf_cnt, scratch);
        }
        if (scratch.monotone_type != 0) {
          scratch.gain *= constraints_->ComputeMonotoneSplitGainPenalty(
              leaf, config_->monotone_penalty);
        }
        if (scratch > best && node_used[inner_f]) {
          best = scratch;
        }
      }
    }

    best_split_per_leaf_[leaf] = best;
  }
}

bool MetalTreeLearner::PartitionLeaf(int leaf, int inner_feat, uint32_t threshold,
                                     const std::vector<uint32_t>& cat_bitset_inner,
                                     bool is_numerical, bool default_left,
                                     int right_leaf, data_size_t* out_left_cnt,
                                     data_size_t* out_right_cnt) {
  const data_size_t begin = leaf_begin_[leaf];
  const data_size_t cnt = leaf_count_[leaf];
  data_size_t* idx = metal_->indices_ptr + begin;
  data_size_t left_cnt = 0;

  const int32_t g = feat_to_gpu_[inner_feat];
  if (g >= 0) {
    const uint8_t* bins_col = has_col_bins_
                                  ? (metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_)
                                  : nullptr;
    const uint8_t* bins_row = metal_->row_bins_ptr;
    const uint32_t f_pad = f_pad_;
    auto get_bin = [=](data_size_t row) -> uint32_t {
      return bins_col != nullptr
                 ? static_cast<uint32_t>(bins_col[row])
                 : static_cast<uint32_t>(bins_row[static_cast<size_t>(row) * f_pad + g]);
    };
    if (is_numerical) {
      const BinMapper* bm = train_data_->FeatureBinMapper(inner_feat);
      const MissingType mt = bm->missing_type();
      const uint32_t def_bin = bm->GetDefaultBin();
      const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);

      if (mt == MissingType::None) {
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          return get_bin(row) <= threshold;
        });
      } else if (mt == MissingType::Zero) {
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          uint32_t b = get_bin(row);
          if (b == def_bin) return default_left;
          return b <= threshold;
        });
      } else {
        // MissingType::NaN
        left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
          uint32_t b = get_bin(row);
          if (b == nan_bin) return default_left;
          return b <= threshold;
        });
      }
    } else {
      const int n_words = static_cast<int>(cat_bitset_inner.size());
      const uint32_t* bits = cat_bitset_inner.data();
      left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
        uint32_t b = get_bin(row);
        return FindInBitsetU32(bits, n_words, b);
      });
    }
  } else {
    // Wide feature (> 256 bins)
    auto it = std::find(wide_feats_.begin(), wide_feats_.end(), inner_feat);
    size_t wi = static_cast<size_t>(it - wide_feats_.begin());
    const uint16_t* wcol = wide_cols_[wi].data();
    if (is_numerical) {
      const BinMapper* bm = train_data_->FeatureBinMapper(inner_feat);
      const MissingType mt = bm->missing_type();
      const uint32_t def_bin = bm->GetDefaultBin();
      const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
      left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
        uint32_t b = wcol[row];
        if (mt == MissingType::Zero && b == def_bin) return default_left;
        if (mt == MissingType::NaN && b == nan_bin) return default_left;
        return b <= threshold;
      });
    } else {
      const int n_words = static_cast<int>(cat_bitset_inner.size());
      const uint32_t* bits = cat_bitset_inner.data();
      left_cnt = ParallelOmpPartition(idx, cnt, scratch_indices_.data(), [&](data_size_t row) {
        return FindInBitsetU32(bits, n_words, wcol[row]);
      });
    }
  }

  data_size_t right_cnt = cnt - left_cnt;
  *out_left_cnt = left_cnt;
  *out_right_cnt = right_cnt;
  if (left_cnt == 0 || right_cnt == 0) {
    return false;
  }
  leaf_count_[leaf] = left_cnt;
  leaf_begin_[right_leaf] = begin + left_cnt;
  leaf_count_[right_leaf] = right_cnt;
  return true;
}

void MetalTreeLearner::PartitionLevelBatch(const std::vector<int>& leaves_to_split,
                                           const std::vector<int>& right_leaves,
                                           std::vector<uint8_t>* split_ok) {
  const size_t K = leaves_to_split.size();
  split_ok->assign(K, 0u);
  if (K == 0) return;

  // Prepare categorical bitsets sequentially first
  std::vector<std::vector<uint32_t>> cat_bitsets(K);
  std::vector<int> inner_feats(K);
  std::vector<uint8_t> is_num(K);
  for (size_t i = 0; i < K; ++i) {
    const SplitInfo& si = best_split_per_leaf_[leaves_to_split[i]];
    inner_feats[i] = train_data_->InnerFeatureIndex(si.feature);
    is_num[i] = (train_data_->FeatureBinMapper(inner_feats[i])->bin_type() == BinType::NumericalBin) ? 1u : 0u;
    if (!is_num[i]) {
      cat_bitsets[i] = Common::ConstructBitset(si.cat_threshold.data(), si.num_cat_threshold);
    }
  }

  // If few large leaves, partition sequentially using ParallelOmpPartition;
  // if many smaller leaves (K >= 4), partition across leaves in OpenMP parallel!
  if (K < 4 || leaf_count_[leaves_to_split[0]] >= 65536) {
    for (size_t i = 0; i < K; ++i) {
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
  } else {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
    for (size_t i = 0; i < K; ++i) {
      const int leaf = leaves_to_split[i];
      const SplitInfo& si = best_split_per_leaf_[leaf];
      const data_size_t begin = leaf_begin_[leaf];
      const data_size_t cnt = leaf_count_[leaf];
      data_size_t* idx = metal_->indices_ptr + begin;
      int inner_f = inner_feats[i];
      int32_t g = feat_to_gpu_[inner_f];
      data_size_t left_cnt = 0;

      if (g >= 0) {
        const uint8_t* bins_col = has_col_bins_
                                      ? (metal_->col_bins_ptr + static_cast<size_t>(g) * n_pad_)
                                      : nullptr;
        const uint8_t* bins_row = metal_->row_bins_ptr;
        const uint32_t f_pad = f_pad_;
        auto get_bin = [=](data_size_t row) -> uint32_t {
          return bins_col != nullptr
                     ? static_cast<uint32_t>(bins_col[row])
                     : static_cast<uint32_t>(bins_row[static_cast<size_t>(row) * f_pad + g]);
        };
        if (is_num[i] != 0u) {
          const BinMapper* bm = train_data_->FeatureBinMapper(inner_f);
          const MissingType mt = bm->missing_type();
          const uint32_t def_bin = bm->GetDefaultBin();
          const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
          const uint32_t thr = si.threshold;
          const bool dl = si.default_left;
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            uint32_t b = get_bin(row);
            if (mt == MissingType::Zero && b == def_bin) return dl;
            if (mt == MissingType::NaN && b == nan_bin) return dl;
            return b <= thr;
          });
        } else {
          const int n_words = static_cast<int>(cat_bitsets[i].size());
          const uint32_t* bits = cat_bitsets[i].data();
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            return FindInBitsetU32(bits, n_words, get_bin(row));
          });
        }
      } else {
        auto it = std::find(wide_feats_.begin(), wide_feats_.end(), inner_f);
        size_t wi = static_cast<size_t>(it - wide_feats_.begin());
        const uint16_t* wcol = wide_cols_[wi].data();
        if (is_num[i] != 0u) {
          const BinMapper* bm = train_data_->FeatureBinMapper(inner_f);
          const MissingType mt = bm->missing_type();
          const uint32_t def_bin = bm->GetDefaultBin();
          const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
          const uint32_t thr = si.threshold;
          const bool dl = si.default_left;
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            uint32_t b = wcol[row];
            if (mt == MissingType::Zero && b == def_bin) return dl;
            if (mt == MissingType::NaN && b == nan_bin) return dl;
            return b <= thr;
          });
        } else {
          const int n_words = static_cast<int>(cat_bitsets[i].size());
          const uint32_t* bits = cat_bitsets[i].data();
          left_cnt = InPlaceHoarePartition(idx, cnt, [&](data_size_t row) {
            return FindInBitsetU32(bits, n_words, wcol[row]);
          });
        }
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
}

void MetalTreeLearner::ApplySingleLeafSplit(Tree* tree, int best_leaf,
                                            int* out_left, int* out_right,
                                            bool* out_did_split) {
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

  // Update leaf_states_ and histogram slot inheritance
  const int parent_slot = leaf_states_[best_leaf].hist_slot;
  const int parent_depth = leaf_states_[best_leaf].depth;
  const bool left_smaller = (lc < rc);

  leaf_states_[best_leaf].sum_grad = si.left_sum_gradient;
  leaf_states_[best_leaf].sum_hess = si.left_sum_hessian;
  leaf_states_[best_leaf].output = si.left_output;
  leaf_states_[best_leaf].parent_output = si.left_output;
  leaf_states_[best_leaf].depth = parent_depth + 1;
  leaf_states_[best_leaf].splittable = true;

  leaf_states_[rleaf].sum_grad = si.right_sum_gradient;
  leaf_states_[rleaf].sum_hess = si.right_sum_hessian;
  leaf_states_[rleaf].output = si.right_output;
  leaf_states_[rleaf].parent_output = si.right_output;
  leaf_states_[rleaf].depth = parent_depth + 1;
  leaf_states_[rleaf].splittable = true;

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
  (void)leaves_need_update;

  *out_left = best_leaf;
  *out_right = rleaf;
  *out_did_split = true;
}

Tree* MetalTreeLearner::Train(const score_t* gradients, const score_t* hessians, bool /*is_first_tree*/) {
  gradients_ = gradients;
  hessians_ = hessians;
  tree_counter_++;

  col_sampler_.ResetByTree();
  std::vector<int8_t> is_feat_used = col_sampler_.is_feature_used_bytree();
  if (forced_split_json_ != nullptr) {
    for (int f : FindAllForceFeatures(*forced_split_json_)) {
      if (f >= 0) is_feat_used[f] = 1;
    }
  }

  std::vector<uint32_t> active_gpu_feats;
  std::vector<int> active_wide_feats;
  active_gpu_feats.reserve(gpu_num_features_);
  for (int f = 0; f < num_features_; ++f) {
    if (!is_feat_used[f]) continue;
    int32_t g = feat_to_gpu_[f];
    if (g >= 0) {
      active_gpu_feats.push_back(static_cast<uint32_t>(g));
    } else {
      active_wide_feats.push_back(f);
    }
  }

  // Initialize partition indices in unified MTLBuffer
  std::fill(leaf_begin_.begin(), leaf_begin_.end(), 0);
  std::fill(leaf_count_.begin(), leaf_count_.end(), 0);
  if (used_data_indices_ == nullptr) {
    leaf_count_[0] = num_data_;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_data_ >= 2048)
    for (data_size_t i = 0; i < num_data_; ++i) {
      metal_->indices_ptr[i] = i;
    }
  } else {
    leaf_count_[0] = used_data_count_;
    std::memcpy(metal_->indices_ptr, used_data_indices_,
                static_cast<size_t>(used_data_count_) * sizeof(data_size_t));
  }

  constraints_->Reset();
  for (int i = 0; i < config_->num_leaves; ++i) {
    best_split_per_leaf_[i].Reset();
    leaf_states_[i] = LeafState{};
  }
  if (cegb_ != nullptr) {
    cegb_->BeforeTrain();
  }

  PrepareTreeGradients(gradients, hessians);

  bool track_branch_features = !(config_->interaction_constraints_vector.empty());
  auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, track_branch_features, false));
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

  if (num_features_ == 0 || leaf_count_[0] < 2 * config_->min_data_in_leaf ||
      config_->num_leaves <= 1) {
    return tree.release();
  }

  const bool allow_level_batch =
      config_->monotone_constraints.empty() && (cegb_ == nullptr) &&
      !config_->extra_trees && (forced_split_json_ == nullptr);

  // Root histogram + split evaluation
  std::vector<int> frontier = {0};
  {
    std::vector<int> compute_leaves = {0};
    std::vector<std::pair<int, int>> no_sub;
    RunGpuHistAndSplit(compute_leaves, no_sub, frontier, active_gpu_feats, tree_ptr,
                       !config_->monotone_constraints.empty() || config_->extra_trees || (cegb_ != nullptr));
    EvaluateCpuAndReduceSplits(frontier, active_gpu_feats, active_wide_feats, tree_ptr,
                               config_->monotone_constraints.empty() && !config_->extra_trees && (cegb_ == nullptr));
  }

  int cur_depth = 1;

  // Phase 1: Level-Batched GPU Growth while frontier fits comfortably within num_leaves budget.
  // When max_depth <= 0 (unbounded leaf-wise), switch to best-first leaf-wise earlier (4x headroom)
  // so low-gain shallow leaves do not steal budget from high-gain deeper leaves.
  const int batch_mult = (config_->max_depth > 0) ? 1 : 4;
  while (allow_level_batch && !frontier.empty() &&
         (tree_ptr->num_leaves() + batch_mult * static_cast<int>(frontier.size()) <= config_->num_leaves)) {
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

    // Reserve sequential leaf IDs from tree before parallel partitioning
    const size_t K = leaves_to_split.size();
    std::vector<int> right_leaves(K);
    std::vector<uint8_t> split_ok;
    // Note: Tree::Split advances NextLeafId() by 1 per call, so assign IDs in exact loop order
    // ONLY for splits that succeed (partition first, then commit!).
    // Pre-assign temporary right-leaf slots into leaf_begin_/leaf_count_ using a scratch index offset,
    // or assign actual tree NextLeafId() sequentially after partitioning!
    // Even simpler: use temp slot `tree_ptr->NextLeafId() + i` for PartitionLevelBatch, then commit non-empty!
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
      // Rebind temp_right -> actual_right if any earlier leaf in this level was empty
      leaf_begin_[actual_right] = r_begin;
      leaf_count_[actual_right] = rc;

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
          // Larger already holds parent histogram; still need smaller to subtract!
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

    if (!next_eval_leaves.empty()) {
      RunGpuHistAndSplit(next_compute_leaves, next_sub_pairs, next_eval_leaves,
                         active_gpu_feats, tree_ptr, false);
      EvaluateCpuAndReduceSplits(next_eval_leaves, active_gpu_feats, active_wide_feats,
                                 tree_ptr, true);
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
    ApplySingleLeafSplit(tree_ptr, best_leaf, &left_leaf, &right_leaf, &did_split);
    if (!did_split) {
      continue;
    }
    if (!config_->monotone_constraints.empty()) {
      // Re-evaluate any existing leaves whose monotone bounds changed
      std::vector<int> mc_leaves;
      for (int l = 0; l < tree_ptr->num_leaves(); ++l) {
        if (l != left_leaf && l != right_leaf && best_split_per_leaf_[l].gain > 0.0) {
          mc_leaves.push_back(l);
        }
      }
      if (!mc_leaves.empty()) {
        EvaluateCpuAndReduceSplits(mc_leaves, active_gpu_feats, active_wide_feats, tree_ptr, false);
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

    const uint64_t work = static_cast<uint64_t>(leaf_count_[smaller_leaf]) *
                          static_cast<uint64_t>(active_gpu_feats.size());
    if (work < 200000ULL) {
      RunCpuHistAndSub(smaller_leaf, leaf_states_[larger_leaf].hist_slot, need_sub, active_gpu_feats);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats, tree_ptr, false);
    } else {
      std::vector<int> compute_leaves = {smaller_leaf};
      std::vector<std::pair<int, int>> sub_pairs;
      if (need_sub) {
        sub_pairs.emplace_back(leaf_states_[larger_leaf].hist_slot, leaf_states_[smaller_leaf].hist_slot);
      }
      const bool skip_gpu = !config_->monotone_constraints.empty() || config_->extra_trees || (cegb_ != nullptr);
      RunGpuHistAndSplit(compute_leaves, sub_pairs, eval_leaves, active_gpu_feats, tree_ptr, skip_gpu);
      EvaluateCpuAndReduceSplits(eval_leaves, active_gpu_feats, active_wide_feats, tree_ptr, !skip_gpu);
    }
  }

  Log::Debug("MetalTreeLearner trained tree with leaves = %d and depth = %d",
             tree_ptr->num_leaves(), cur_depth);
  return tree.release();
}

void MetalTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score) const {
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 1) {
    const double val = static_cast<double>(tree->LeafOutput(0));
    if (used_data_indices_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_data_ >= 4096)
      for (data_size_t i = 0; i < num_data_; ++i) {
        out_score[i] += val;
      }
    } else {
      for (data_size_t i = 0; i < used_data_count_; ++i) {
        out_score[used_data_indices_[i]] += val;
      }
    }
    return;
  }
  const data_size_t* indices = metal_->indices_ptr;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const data_size_t cnt = leaf_count_[leaf];
    if (cnt <= 0) continue;
    const data_size_t* idx = indices + leaf_begin_[leaf];
    const double output = static_cast<double>(tree->LeafOutput(leaf));
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (cnt >= 4096)
    for (data_size_t j = 0; j < cnt; ++j) {
      out_score[idx[j]] += output;
    }
  }
}

void MetalTreeLearner::RenewTreeOutput(
    Tree* tree, const ObjectiveFunction* obj,
    std::function<double(const label_t*, int)> residual_getter,
    data_size_t total_num_data, const data_size_t* bag_indices,
    data_size_t bag_cnt, const double* /*train_score*/) const {
  if (obj != nullptr && obj->IsRenewTreeOutput()) {
    const data_size_t* bag_mapper = nullptr;
    if (total_num_data != num_data_) {
      CHECK_EQ(bag_cnt, num_data_);
      bag_mapper = bag_indices;
    }
    const data_size_t* indices = metal_->indices_ptr;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < tree->num_leaves(); ++i) {
      const double output = static_cast<double>(tree->LeafOutput(i));
      const data_size_t cnt = leaf_count_[i];
      if (cnt > 0) {
        const double new_output = obj->RenewTreeOutput(
            output, residual_getter, indices + leaf_begin_[i], bag_mapper, cnt);
        tree->SetLeafOutput(i, new_output);
      } else {
        tree->SetLeafOutput(i, 0.0);
      }
    }
  }
}

Tree* MetalTreeLearner::FitByExistingTree(const Tree* old_tree,
                                          const score_t* gradients,
                                          const score_t* hessians) const {
  auto tree = std::unique_ptr<Tree>(new Tree(*old_tree));
  const int num_leaves = tree->num_leaves();
  std::vector<double> leaf_sum_grad(num_leaves, 0.0);
  std::vector<double> leaf_sum_hess(num_leaves, kEpsilon);
  std::vector<data_size_t> leaf_cnt(num_leaves, 0);
  const data_size_t* indices = metal_->indices_ptr;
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
  SetRefitLeafOutputs(tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
  return tree.release();
}

Tree* MetalTreeLearner::FitByExistingTree(const Tree* old_tree,
                                          const std::vector<int>& leaf_pred,
                                          const score_t* gradients,
                                          const score_t* hessians) const {
  const int num_leaves = old_tree->num_leaves();
  CHECK_EQ(leaf_pred.size(), static_cast<size_t>(num_data_));
  leaf_begin_.assign(std::max<int>(num_leaves, config_->num_leaves), 0);
  leaf_count_.assign(std::max<int>(num_leaves, config_->num_leaves), 0);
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

}  // namespace Falcata

#endif  // USE_METAL
