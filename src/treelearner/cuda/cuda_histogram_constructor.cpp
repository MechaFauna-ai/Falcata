/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_histogram_constructor.hpp"

#include <Falcata/cuda/cuda_column_data.hpp>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr bool RegisterHistogramEligible(bool enabled, bool has_features, uint32_t max_bins) {
  return enabled && has_features && max_bins <= 8;
}

static_assert(RegisterHistogramEligible(true, true, 8));
static_assert(!RegisterHistogramEligible(true, true, 9));
static_assert(!RegisterHistogramEligible(false, true, 8));
static_assert(!RegisterHistogramEligible(true, false, 0));

// FALCATA_CONSTRUCT_COMPACT_QUANT: enable the compact column view for quantized
// training (default ON). The compact view materializes ONLY the tree's sampled
// columns into a row-major-in-partition bin matrix and feeds the SAME discretized
// construct kernel with the compact metadata, so unused columns' zero/gather/merge
// work is skipped (numerai ff=0.1 -> ~90% of columns skipped). Integer-atomic
// accumulation is order-invariant and the per-used-column absolute hist offsets are
// preserved, so the histograms are BIT-IDENTICAL to the full-data path. Kill switch:
// FALCATA_CONSTRUCT_COMPACT_QUANT=0 -> quant falls back to the full-data kernel.
bool CompactQuantEnabled() {
  return FalcataPlan::Get().compact_quant;
}

constexpr size_t kMiB = size_t{1} << 20;

size_t ToMiB(const size_t bytes) { return (bytes + kMiB - 1) / kMiB; }

// colmajor_direct's diagnostic: Info under FALCATA_DEBUG=diag, Debug otherwise (as colmajor_fill's engagement line).
template <typename... Args>
void LogDirectView(const char* fmt, Args... args) {
  if (FalcataDebug().diag) {
    Log::Info(fmt, args...);
  } else {
    Log::Debug(fmt, args...);
  }
}

inline int MaxPartitionWidth(const std::vector<int>& part_col_offsets, const int num_partitions) {
  int max_w = 0;
  for (int p = 0; p < num_partitions; ++p) {
    max_w = std::max(max_w, part_col_offsets[p + 1] - part_col_offsets[p]);
  }
  return max_w;
}

}  // namespace

CUDAHistogramConstructor::CUDAHistogramConstructor(
  const Dataset* train_data,
  const int num_leaves,
  const int num_threads,
  const std::vector<uint32_t>& feature_hist_offsets,
  const int min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const int gpu_device_id,
  const bool gpu_use_dp,
  const bool use_quantized_grad,
  const int num_grad_quant_bins,
  const double feature_fraction,
  const bool fp32_hist_requested):
  num_data_(train_data->num_data()),
  num_features_(train_data->num_features()),
  num_leaves_(num_leaves),
  num_threads_(num_threads),
  min_data_in_leaf_(min_data_in_leaf),
  feature_fraction_(feature_fraction),
  min_sum_hessian_in_leaf_(min_sum_hessian_in_leaf),
  constructed_fp32_hist_requested_(fp32_hist_requested),
  fp32_hist_requested_(fp32_hist_requested),
  gpu_device_id_(gpu_device_id),
  gpu_use_dp_(gpu_use_dp),
  use_quantized_grad_(use_quantized_grad),
  num_grad_quant_bins_(num_grad_quant_bins) {
  num_compact_columns_ = 0;
  max_num_compact_cols_per_partition_ = 0;
  use_compact_view_ = false;
  InitFeatureMetaInfo(train_data, feature_hist_offsets);
  cuda_row_data_.reset();
}

CUDAHistogramConstructor::~CUDAHistogramConstructor() {
  // Drain any in-flight non-blocking prefill before destroying streams, events, or buffers it reads/writes.
  // Destructors must never throw: stack unwinding after a CUDA OOM or partial Init() would call std::terminate().
  const bool prefill_drained = DrainCompactPrefillNoThrow();
  // Init created every pipeline's stream and events; pipeline_streams_[0] is the stream it created as cuda_stream_
  // (cuda_stream_ itself may be on loan to the device levels, see ExchangeHistStream). Nothing to release when Init
  // never ran.
  for (int p = 0; p < kNumHistPipelines; ++p) {
    if (construct_done_events_[p] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(construct_done_events_[p]));
      construct_done_events_[p] = nullptr;
    }
    if (subtract_done_events_[p] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(subtract_done_events_[p]));
      subtract_done_events_[p] = nullptr;
    }
    cudaStream_t& to_destroy = exec_stream_active_ ? owned_pipeline_streams_[p] : pipeline_streams_[p];
    if (to_destroy != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(to_destroy));
      to_destroy = nullptr;
    }
  }
  if (pipeline_fanout_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(pipeline_fanout_event_));
    pipeline_fanout_event_ = nullptr;
  }
  if (prefetch_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(prefetch_stream_));
    prefetch_stream_ = nullptr;
  }
  if (fill_done_event_alt_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(fill_done_event_alt_));
    fill_done_event_alt_ = nullptr;
  }
  if (prefill_meta_done_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(prefill_meta_done_event_));
    prefill_meta_done_event_ = nullptr;
  }
  if (prev_tree_done_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(prev_tree_done_event_));
    prev_tree_done_event_ = nullptr;
  }
  if (prefill_pinned_ != nullptr) {
    if (prefill_drained) {
      CUDA_CLEANUP_NOTHROW(FreePinnedHost(prefill_pinned_));
    }
    prefill_pinned_ = nullptr;
  }
}

void CUDAHistogramConstructor::InitFeatureMetaInfo(const Dataset* train_data, const std::vector<uint32_t>& feature_hist_offsets) {
  need_fix_histogram_features_.clear();
  need_fix_histogram_features_num_bin_aligend_.clear();
  need_fix_by_feature_.clear();  // fix_subtract_fused's per-feature copy, rebuilt from the list below
  feature_num_bins_.clear();
  feature_most_freq_bins_.clear();
  has_categorical_feature_ = false;
  has_missing_numerical_feature_ = false;
  for (int feature_index = 0; feature_index < train_data->num_features(); ++feature_index) {
    const BinMapper* bin_mapper = train_data->FeatureBinMapper(feature_index);
    if (bin_mapper->bin_type() == BinType::CategoricalBin) {
      has_categorical_feature_ = true;
    } else if (bin_mapper->missing_type() != MissingType::None) {
      has_missing_numerical_feature_ = true;
    }
    const uint32_t most_freq_bin = bin_mapper->GetMostFreqBin();
    if (most_freq_bin != 0) {
      need_fix_histogram_features_.emplace_back(feature_index);
      uint32_t num_bin_ref = static_cast<uint32_t>(bin_mapper->num_bin()) - 1;
      uint32_t num_bin_aligned = 1;
      while (num_bin_ref > 0) {
        num_bin_aligned <<= 1;
        num_bin_ref >>= 1;
      }
      need_fix_histogram_features_num_bin_aligend_.emplace_back(num_bin_aligned);
    }
    feature_num_bins_.emplace_back(static_cast<uint32_t>(bin_mapper->num_bin()));
    feature_most_freq_bins_.emplace_back(most_freq_bin);
  }
  // CUDARowData's column numbering (DivideCUDAFeatureGroupsWithCap): one column per feature group, except a
  // multi-val group, whose every feature is a column of its own. With EFB a group bundles several features, so the
  // per-tree feature sample is translated to columns (ColumnsUsedByFeatures) before any column-level consumer.
  feature_to_column_.assign(static_cast<size_t>(train_data->num_features()), -1);
  for (int feature_index = 0, column = -1, prev_group = -1; feature_index < train_data->num_features();
       ++feature_index) {
    const int group = train_data->Feature2Group(feature_index);
    if (group != prev_group || train_data->IsMultiGroup(group)) {
      ++column;
    }
    prev_group = group;
    feature_to_column_[feature_index] = column;
  }
  feature_hist_offsets_.clear();
  for (size_t i = 0; i < feature_hist_offsets.size(); ++i) {
    feature_hist_offsets_.emplace_back(feature_hist_offsets[i]);
  }
  if (feature_hist_offsets.empty()) {
    num_total_bin_ = 0;
  } else {
    num_total_bin_ = static_cast<int>(feature_hist_offsets.back());
  }
  // register-accumulation construct body (batched compact path only): usable
  // when EVERY feature fits the register bin cap (see kRegHistMaxBins == 8);
  // FALCATA_BATCH_REGHIST=0 disables it
  const bool reg_hist_enabled = FalcataPlan::Get().batch_reghist;
  uint32_t max_num_bin = 0;
  for (const uint32_t num_bin : feature_num_bins_) {
    if (num_bin > max_num_bin) {
      max_num_bin = num_bin;
    }
  }
  construct_reg_bins_ = RegisterHistogramEligible(reg_hist_enabled, !feature_num_bins_.empty(), max_num_bin);
  fixed_hist_planes_ = GetCUDAHardware().integrated;
}

void LaunchInterleaveGradHessKernel(
  const score_t* gradients,
  const score_t* hessians,
  float2* gradients_hessians,
  data_size_t num_data,
  uint32_t* absmax_bits,
  cudaStream_t stream = nullptr);

void LaunchNonquantFixedScale(const score_t* gradients, const score_t* hessians, const data_size_t n,
                              const bool absmax_ready, uint32_t* absmax_bits, int* scale, double* inv_scale,
                              cudaStream_t stream = nullptr);

void LaunchPrescaleNonquantFixedGH(const score_t* gradients, const score_t* hessians, const int* fixed_scale,
                                   const data_size_t n, longlong2* fixed_gh, cudaStream_t stream = nullptr);

void CUDAHistogramConstructor::BeforeTrain(const score_t* gradients, const score_t* hessians) {
  cuda_gradients_ = gradients;
  cuda_hessians_ = hessians;
  count_codes_ = nullptr;  // cuda_plan key forest_count_hist: the learner sets this tree's codes (SetCountCodes)
  // every tree starts on plane 0, whose hessians are the ones every consumer reads
  grad_only_plane_ = false;
  // interleave (gradient, hessian) into float2 pairs for the dense construct
  // kernels (one scattered 32B sector per row instead of two). Launched on exec_stream_
  // (or legacy default stream), so it orders before the construct kernels; ~0.05ms at 5M rows.
  gh_interleave_valid_ = false;
  nq_fixed_prescale_valid_ = false;
  nq_vec_fixed_valid_ = false;
  nq_vec_prescale_valid_ = false;
  if ((use_quantized_grad_ || hist_fp32_ || num_hist_planes_ <= 1) && cuda_nq_vec_fixed_g_.Size() > 0) {
    cuda_nq_vec_fixed_g_.Clear();
  }
  // cuda_plan key nonquant_deterministic: the fixed-point batched construct scales this tree's gradients and
  // hessians by powers of two from their max |value| (the interleave pass below collects it when it runs, else
  // LaunchNonquantFixedScale does)
  const bool nq_fixed = !use_quantized_grad_ && (NonquantFixedActive() || SubByteNonquantFixedActive()) &&
                        gradients != nullptr && hessians != nullptr;
  bool nq_prescale = nq_fixed && FalcataPlan::Get().nonquant_fixed_prescale && num_data_ > 0;
  if (nq_prescale) {
    // Release the 8 B/row float2 interleave buffer before allocating the 16 B/row prescaled buffer so peak VRAM
    // never holds both simultaneously; gracefully fall back to per-row scaling if device memory is tight.
    cuda_gradients_hessians_.Clear();
    if (cuda_nonquant_fixed_gh_.Size() < static_cast<size_t>(num_data_)) {
      if (!cuda_nonquant_fixed_gh_.TryResizeDiscard(static_cast<size_t>(num_data_))) {
        if (!nq_fixed_prescale_oom_warned_) {
          nq_fixed_prescale_oom_warned_ = true;
          Log::Warning("nonquant_fixed_prescale: unable to allocate %zu MiB for prescaled gradients; "
                       "falling back to per-row scaling",
                       ToMiB(static_cast<size_t>(num_data_) * sizeof(longlong2)));
        }
        nq_prescale = false;
      }
    }
  } else if (cuda_nonquant_fixed_gh_.Size() > 0) {
    cuda_nonquant_fixed_gh_.Clear();
  }
  if (nq_fixed) {
    if (nq_scale_.Size() < 2) {
      nq_scale_.Resize(2);
      nq_inv_scale_.Resize(2);
      nq_absmax_bits_.Resize(2);
    }
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(nq_absmax_bits_.RawData(), 0, 2 * sizeof(uint32_t), exec_stream_));
  }
  // When nq_prescale is active, the fixed-point construct reads cuda_nonquant_fixed_gh_ instead of float2 pairs,
  // so skip writing cuda_gradients_hessians_ (LaunchNonquantFixedScale computes absmax directly from gradients/hessians).
  if (!use_quantized_grad_ && !nq_prescale && GHInterleaveEnabled() && num_hist_planes_ == 1 &&
      gradients != nullptr && hessians != nullptr) {
    if (cuda_gradients_hessians_.Size() < static_cast<size_t>(num_data_)) {
      cuda_gradients_hessians_.Resize(static_cast<size_t>(num_data_));
    }
    LaunchInterleaveGradHessKernel(gradients, hessians,
                                   cuda_gradients_hessians_.RawData(), num_data_,
                                   nq_fixed ? nq_absmax_bits_.RawData() : nullptr, exec_stream_);
    gh_interleave_valid_ = true;
  }
  if (nq_fixed) {
    LaunchNonquantFixedScale(gradients, hessians, num_data_, gh_interleave_valid_, nq_absmax_bits_.RawData(),
                             nq_scale_.RawData(), nq_inv_scale_.RawData(), exec_stream_);
    if (nq_prescale) {
      LaunchPrescaleNonquantFixedGH(gradients, hessians, nq_scale_.RawDataReadOnly(), num_data_,
                                    cuda_nonquant_fixed_gh_.RawData(), exec_stream_);
      nq_fixed_prescale_valid_ = true;
      if (FalcataDebug().diag && !nq_fixed_prescale_diag_logged_) {
        nq_fixed_prescale_diag_logged_ = true;
        fprintf(stderr, "[hybrid-diag] nonquant_fixed_prescale: active (%d rows, %zu MiB)\n",
                num_data_, ToMiB(static_cast<size_t>(num_data_) * sizeof(longlong2)));
      }
    }
  }
  const void* l2_target = nq_fixed_prescale_valid_
      ? static_cast<const void*>(cuda_nonquant_fixed_gh_.RawDataReadOnly())
      : static_cast<const void*>(gradients);
  const size_t l2_elem_bytes = use_quantized_grad_ ? sizeof(int32_t)
      : (nq_fixed_prescale_valid_ ? sizeof(longlong2) : 2 * sizeof(score_t));
  // quantized training reserves the persisting-L2 carve-out here, on the first tree partition_pack_gh did not
  // unpin, instead of in Init (non-quantized training reserved it there)
  if (FalcataPlan::Get().l2_policy && !skip_grad_l2_pin_ && !l2_limit_attempted_ &&
      l2_carveout_bytes_ == 0 && l2_persist_budget_ > 0 && l2_target != nullptr) {
    const size_t want = std::min(static_cast<size_t>(num_data_) * l2_elem_bytes, l2_persist_budget_);
    if (want > 0) {
      l2_limit_attempted_ = true;
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want) == cudaSuccess) {
        l2_carveout_bytes_ = want;
      }
    }
  }
  const size_t l2_window_bytes = std::min(l2_max_window_bytes_, static_cast<size_t>(num_data_) * l2_elem_bytes);
  if (l2_carveout_bytes_ > 0 && !skip_grad_l2_pin_ && l2_target != nullptr &&
      (l2_target != l2_window_base_ || l2_window_bytes != l2_window_bytes_)) {
    // Pin the per-row gradient buffer (quant: packed int32 grad/hess pairs, or nonquant_fixed_prescale: pre-scaled
    // longlong2 pairs read once per level per row through data_indices gather) as L2-persisting on
    // every construct stream. One window per stream is the API limit; the
    // gradient buffer is the highest-reuse scatter target. A stream keeps its window until it is set again, so it is
    // set only when the buffer changes (a forest's slot grows every tree of a class from the same column).
    l2_window_base_ = l2_target;
    l2_window_bytes_ = l2_window_bytes;
    cudaStreamAttrValue attr{};
    const size_t bytes = l2_window_bytes;
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(l2_target);
    attr.accessPolicyWindow.num_bytes = bytes;
    attr.accessPolicyWindow.hitRatio =
      bytes > l2_carveout_bytes_ ? static_cast<float>(l2_carveout_bytes_) / bytes : 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (exec_stream_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamSetAttribute(exec_stream_, cudaStreamAttributeAccessPolicyWindow, &attr));
    } else {
      for (int p = 0; p < kNumHistPipelines; ++p) {
        CUDASUCCESS_OR_FATAL(cudaStreamSetAttribute(pipeline_streams_[p], cudaStreamAttributeAccessPolicyWindow, &attr));
      }
    }
  }
  if (!keeps_leaf_histograms_) {
    return;
  }
  // async memset on exec_stream_ (or legacy default stream)
  const size_t num_slots_to_zero = num_dirty_leaves_ < 0 ?
    static_cast<size_t>(num_leaves_) :
    std::min(static_cast<size_t>(num_dirty_leaves_), static_cast<size_t>(num_leaves_));
  if (FalcataPlan::Get().hist_zero_quant_half && use_quantized_grad_ && num_hist_planes_ == 1 &&
      num_dirty_leaves_ >= 0) {
    CUDASUCCESS_OR_FATAL(cudaMemset2DAsync(reinterpret_cast<void*>(cuda_hist_.RawData()),
      static_cast<size_t>(2 * num_total_bin_) * sizeof(hist_t), 0,
      static_cast<size_t>(num_total_bin_) * sizeof(hist_t), num_slots_to_zero, exec_stream_));
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(reinterpret_cast<void*>(cuda_hist_.RawData()), 0,
    num_slots_to_zero * static_cast<size_t>(2 * num_total_bin_) *
    static_cast<size_t>(num_hist_planes_) * sizeof(hist_t), exec_stream_));
}

void CUDAHistogramConstructor::SelectGradientPlane(const score_t* gradients, const score_t* hessians,
                                                   const bool grad_only) {
  // vector-leaf plane switch: pointer swap only. The interleaved float2 copy is
  // disabled in plane mode (BeforeTrain) and the per-tree histogram zeroing
  // already covered every plane, so neither is redone here.
  cuda_gradients_ = gradients;
  cuda_hessians_ = hessians;
  grad_only_plane_ = grad_only;
}

void CUDAHistogramConstructor::FanOutPipelinesFromPrimary() {
  CUDASUCCESS_OR_FATAL(cudaEventRecord(pipeline_fanout_event_, pipeline_streams_[0]));
  for (int p = 1; p < kNumHistPipelines; ++p) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(pipeline_streams_[p], pipeline_fanout_event_, 0));
  }
}

void CUDAHistogramConstructor::JoinPipelinesToPrimary(const int used_pipelines) {
  const int n = std::min(used_pipelines, kNumHistPipelines);
  for (int p = 1; p < n; ++p) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(pipeline_streams_[0], subtract_done_events_[p], 0));
  }
  active_pipeline_ = 0;
  CUDASUCCESS_OR_FATAL(cudaEventRecord(construct_done_events_[0], pipeline_streams_[0]));
  CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[0], pipeline_streams_[0]));
}

void CUDAHistogramConstructor::ZeroHistForLeaf(int /*leaf_index*/) {
  // No-op: BeforeTrain zeroes the entire cuda_hist_ buffer.
}

void CUDAHistogramConstructor::ZeroHistSlots(const std::vector<int>& slots) {
  const size_t slot_size = static_cast<size_t>(2 * num_total_bin_) *
    static_cast<size_t>(num_hist_planes_);
  if (slots.size() >= 2 && FalcataPlan::Get().zero_slots_kernel) {
    LaunchZeroHistSlotsKernel(slots, slot_size);
    return;
  }
  for (const int slot : slots) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
      reinterpret_cast<void*>(cuda_hist_.RawData() + static_cast<size_t>(slot) * slot_size), 0,
      slot_size * sizeof(hist_t), exec_stream_));
  }
}

void CUDAHistogramConstructor::SetFeatureUsedBytree(const std::vector<int8_t>& is_feature_used_bytree) {
  if (cuda_is_feature_used_bytree_.Size() != is_feature_used_bytree.size()) {
    cuda_is_feature_used_bytree_.Resize(is_feature_used_bytree.size());
  }
  UploadTreeStartMeta<int8_t>(cuda_is_feature_used_bytree_.RawData(), is_feature_used_bytree.data(),
                              is_feature_used_bytree.size());
  // the construct kernels skip by column: a column is built when any of its features is sampled (the finder then
  // searches only the sampled features of it)
  ColumnsUsedByFeatures(is_feature_used_bytree, &host_column_used_bytree_);
  if (cuda_is_column_used_bytree_.Size() != host_column_used_bytree_.size()) {
    cuda_is_column_used_bytree_.Resize(host_column_used_bytree_.size());
  }
  UploadTreeStartMeta<int8_t>(cuda_is_column_used_bytree_.RawData(), host_column_used_bytree_.data(),
                              host_column_used_bytree_.size());
  // per-tree bin-level used mask for the batched fix/subtract/construct-merge
  // kernels: with feature_fraction sampling, ~ (1 - fraction) of every leaf
  // histogram belongs to features no kernel of this tree will ever read, so the
  // elementwise batched kernels skip them. nullptr (no sampling) keeps every
  // kernel byte-identical to the unmasked behavior.
  any_feature_unused_bytree_ = false;
  const int mask_features = std::min(num_features_, static_cast<int>(is_feature_used_bytree.size()));
  for (int f = 0; f < mask_features; ++f) {
    if (!is_feature_used_bytree[f]) {
      any_feature_unused_bytree_ = true;
      break;
    }
  }
  if (any_feature_unused_bytree_) {
    const size_t total_bins = static_cast<size_t>(num_total_bin_);
    host_bin_used_bytree_.resize(total_bins);
    if (total_bins > 0) {
      std::memset(host_bin_used_bytree_.data(), 0, total_bins);
    }
    for (int f = 0; f < mask_features; ++f) {
      if (!is_feature_used_bytree[f]) {
        continue;
      }
      const uint32_t bin_start = feature_hist_offsets_[f];
      const uint32_t bin_end = std::min(
        f + 1 < static_cast<int>(feature_hist_offsets_.size()) ?
          feature_hist_offsets_[f + 1] : static_cast<uint32_t>(num_total_bin_),
        static_cast<uint32_t>(num_total_bin_));
      if (bin_end > bin_start) {
        std::memset(host_bin_used_bytree_.data() + bin_start, 1, static_cast<size_t>(bin_end - bin_start));
      }
    }
    if (cuda_bin_used_bytree_.Size() < static_cast<size_t>(num_total_bin_)) {
      cuda_bin_used_bytree_.Resize(static_cast<size_t>(num_total_bin_));
    }
    UploadTreeStartMeta<uint8_t>(cuda_bin_used_bytree_.RawData(), host_bin_used_bytree_.data(),
                                 host_bin_used_bytree_.size());
  }
  // cuda_plan key fix_subtract_fused: the sampled features' bin ranges (exactly the bins of the mask above) and
  // most-frequent-bin fix data, for the quantized level fix + subtract with one thread per (pair, feature)
  used_feature_info_ok_ = false;
  num_used_feature_info_ = 0;
  if (any_feature_unused_bytree_ && use_quantized_grad_ && FalcataPlan::Get().fix_subtract_fused &&
      mask_features == num_features_ && static_cast<int>(feature_num_bins_.size()) == num_features_ &&
      static_cast<int>(feature_most_freq_bins_.size()) == num_features_) {
    if (static_cast<int>(need_fix_by_feature_.size()) != num_features_) {
      need_fix_by_feature_.assign(static_cast<size_t>(num_features_), 0);
      for (const int f : need_fix_histogram_features_) {
        if (f >= 0 && f < num_features_) need_fix_by_feature_[f] = 1;
      }
    }
    constexpr uint32_t kMaxSpan = 8;          // the fused kernel's per-thread bins (kFixSubtractMaxSpan)
    constexpr size_t kMaxUsedFeatures = 512;  // one thread per feature in a block of at most 512
    host_used_feature_info_.clear();
    bool ok = true;
    for (int f = 0; f < mask_features && ok; ++f) {
      if (!is_feature_used_bytree[f]) {
        continue;
      }
      const uint32_t bin_start = feature_hist_offsets_[f];
      uint32_t bin_end = f + 1 < static_cast<int>(feature_hist_offsets_.size()) ?
        feature_hist_offsets_[f + 1] : static_cast<uint32_t>(num_total_bin_);
      bin_end = std::min(bin_end, static_cast<uint32_t>(num_total_bin_));
      const uint32_t span = bin_end > bin_start ? bin_end - bin_start : 0;
      const bool need_fix = need_fix_by_feature_[f] != 0;
      const uint32_t num_bin = feature_num_bins_[f];
      const uint32_t mfb = feature_most_freq_bins_[f];
      if (span > kMaxSpan || (need_fix && (num_bin > span || mfb >= num_bin))) {
        ok = false;
        break;
      }
      host_used_feature_info_.push_back(bin_start);
      host_used_feature_info_.push_back(span | (need_fix ? ((num_bin << 8) | (mfb << 16) | (1u << 24)) : 0u));
    }
    if (ok && !host_used_feature_info_.empty() && host_used_feature_info_.size() / 2 <= kMaxUsedFeatures) {
      if (cuda_used_feature_info_.Size() < static_cast<size_t>(2 * num_features_)) {
        cuda_used_feature_info_.Resize(static_cast<size_t>(2 * num_features_));
      }
      UploadTreeStartMeta<uint32_t>(cuda_used_feature_info_.RawData(), host_used_feature_info_.data(),
                                    host_used_feature_info_.size());
      num_used_feature_info_ = static_cast<int>(host_used_feature_info_.size() / 2);
      used_feature_info_ok_ = true;
    }
  }
}

bool CUDAHistogramConstructor::PrecomputeSetFeatureUsedBytree(
    const std::vector<int8_t>& is_feature_used_bytree,
    PrefillMetaBatch* batch,
    PrecomputedFeatureState* out) const {
  if (batch == nullptr || out == nullptr || cuda_row_data_ == nullptr) {
    return false;
  }
  if (cuda_is_feature_used_bytree_.Size() != is_feature_used_bytree.size()) {
    return false;
  }
  if (!batch->AddTyped(const_cast<int8_t*>(cuda_is_feature_used_bytree_.RawDataReadOnly()),
                       is_feature_used_bytree.data(), is_feature_used_bytree.size())) {
    return false;
  }
  std::vector<int8_t> column_used;
  ColumnsUsedByFeatures(is_feature_used_bytree, &column_used);
  if (cuda_is_column_used_bytree_.Size() != column_used.size()) {
    return false;
  }
  if (!batch->AddTyped(const_cast<int8_t*>(cuda_is_column_used_bytree_.RawDataReadOnly()),
                       column_used.data(), column_used.size())) {
    return false;
  }
  bool any_unused = false;
  const int mask_features = std::min(num_features_, static_cast<int>(is_feature_used_bytree.size()));
  for (int f = 0; f < mask_features; ++f) {
    if (!is_feature_used_bytree[f]) {
      any_unused = true;
      break;
    }
  }
  out->any_feature_unused = any_unused;
  if (any_unused) {
    const size_t total_bins = static_cast<size_t>(num_total_bin_);
    if (cuda_bin_used_bytree_.Size() < total_bins) {
      return false;
    }
    if (total_bins > 0) {
      // Write bin mask directly into pinned PrefillMetaBatch staging (zero intermediate copy: saves 512 KB memcpy on epsilon).
      uint8_t* bin_dst = batch->ReserveDirect(
        const_cast<uint8_t*>(cuda_bin_used_bytree_.RawDataReadOnly()), total_bins);
      if (bin_dst == nullptr) {
        return false;
      }
      std::memset(bin_dst, 0, total_bins);
      for (int f = 0; f < mask_features; ++f) {
        if (!is_feature_used_bytree[f]) {
          continue;
        }
        const uint32_t bin_start = feature_hist_offsets_[f];
        const uint32_t bin_end = std::min(
          f + 1 < static_cast<int>(feature_hist_offsets_.size()) ?
            feature_hist_offsets_[f + 1] : static_cast<uint32_t>(num_total_bin_),
          static_cast<uint32_t>(num_total_bin_));
        if (bin_end > bin_start) {
          std::memset(bin_dst + bin_start, 1, static_cast<size_t>(bin_end - bin_start));
        }
      }
    }
  }
  out->used_feature_info_ok = false;
  out->num_used_feature_info = 0;
  if (any_unused && use_quantized_grad_ && FalcataPlan::Get().fix_subtract_fused &&
      mask_features == num_features_ && static_cast<int>(feature_num_bins_.size()) == num_features_ &&
      static_cast<int>(feature_most_freq_bins_.size()) == num_features_ &&
      static_cast<int>(need_fix_by_feature_.size()) == num_features_) {
    constexpr uint32_t kMaxSpan = 8;
    constexpr size_t kMaxUsedFeatures = 512;
    std::vector<uint32_t> info;
    info.reserve(std::min<size_t>(static_cast<size_t>(num_features_), kMaxUsedFeatures) * 2);
    bool ok = true;
    for (int f = 0; f < mask_features && ok; ++f) {
      if (!is_feature_used_bytree[f]) {
        continue;
      }
      const uint32_t bin_start = feature_hist_offsets_[f];
      uint32_t bin_end = f + 1 < static_cast<int>(feature_hist_offsets_.size()) ?
        feature_hist_offsets_[f + 1] : static_cast<uint32_t>(num_total_bin_);
      bin_end = std::min(bin_end, static_cast<uint32_t>(num_total_bin_));
      const uint32_t span = bin_end > bin_start ? bin_end - bin_start : 0;
      const bool need_fix = need_fix_by_feature_[f] != 0;
      const uint32_t num_bin = feature_num_bins_[f];
      const uint32_t mfb = feature_most_freq_bins_[f];
      if (span > kMaxSpan || (need_fix && (num_bin > span || mfb >= num_bin))) {
        ok = false;
        break;
      }
      info.push_back(bin_start);
      info.push_back(span | (need_fix ? ((num_bin << 8) | (mfb << 16) | (1u << 24)) : 0u));
    }
    if (ok && !info.empty() && info.size() / 2 <= kMaxUsedFeatures) {
      if (cuda_used_feature_info_.Size() < info.size()) {
        return false;
      }
      if (!batch->AddTyped(const_cast<uint32_t*>(cuda_used_feature_info_.RawDataReadOnly()),
                           info.data(), info.size())) {
        return false;
      }
      out->num_used_feature_info = static_cast<int>(info.size() / 2);
      out->used_feature_info_ok = true;
    }
  }
  return true;
}

void CUDAHistogramConstructor::ApplyPrecomputedSetFeatureUsedBytree(const PrecomputedFeatureState& pre) {
  any_feature_unused_bytree_ = pre.any_feature_unused;
  num_used_feature_info_ = pre.num_used_feature_info;
  used_feature_info_ok_ = pre.used_feature_info_ok;
}

// Implemented in cuda_histogram_constructor.cu — does the kernel launch.
void LaunchFillCompactDataKernel(
  cudaStream_t stream,
  const uint8_t* src_data,
  uint8_t* compact_data,
  const size_t* slot_src_byte,
  const int* slot_src_stride,
  const size_t* slot_dst_byte,
  const int* slot_dst_stride,
  int total_compact_cols,
  data_size_t num_data,
  uint8_t* colmajor_out);

void LaunchFillCompactDataFromColsKernel(
  cudaStream_t stream,
  const uint8_t* const* slot_src_col_ptr,
  const uint8_t* slot_src_bit_type,
  uint8_t* compact_data,
  const size_t* slot_dst_byte,
  const int* slot_dst_stride,
  const int* part_col_offsets,
  int num_partitions,
  int max_part_width,
  int total_compact_cols,
  data_size_t num_data);

// Implemented in cuda_histogram_constructor.cu — 4-bit packed source AND
// destination variant (one thread per destination byte = compact column pair).
void LaunchTransposeToColMajorNibbleKernel(
  const uint8_t* src_data,
  uint8_t* colmajor_data,
  const size_t* col_src_nib_base,
  const int* col_src_stride_nib,
  int num_columns,
  data_size_t num_data,
  size_t num_data_pad);

// Implemented in cuda_histogram_constructor.cu: zero the nibble past the last row of each column (odd row counts).
void LaunchClearColMajorPadNibbles(uint8_t* colmajor, int num_columns, size_t column_stride, size_t column_bytes);

// colmajor_direct's column-major store: the distance between its columns' starts. cuda_plan key colmajor_align:
// the column bytes rounded up to a whole 32-byte sector, so every column (and every 64-byte tile chunk the fused
// root-histogram fill reads) starts on a sector and on a 4-byte word, which the fill's word staging
// (root_hist_prefetch) requires; otherwise the columns are back to back ((num_data + 1) / 2 bytes apart).
static size_t ColMajorStoreStride(const size_t column_bytes) {
  return FalcataPlan::Get().colmajor_align ? (column_bytes + 31) / 32 * 32 : column_bytes;
}

void LaunchFillCompactCodecKernel(
  cudaStream_t stream,
  PackCodecId codec,
  const uint8_t* src_data,
  uint8_t* compact_data,
  const size_t* col_src_nib_base,
  const int* col_src_stride_nib,
  const size_t* ws_dst_byte,
  const int* ws_dst_stride,
  const int* ws_first_col,
  const uint8_t* ws_num_digits,
  int total_word_slots,
  data_size_t num_data);

void LaunchFillCompactData4BitKernel(
  cudaStream_t stream,
  const uint8_t* src_data,
  uint8_t* compact_data,
  const size_t* bs_src_nib0,
  const size_t* bs_src_nib1,
  const int* bs_src_stride_nib,
  const size_t* bs_dst_byte,
  const int* bs_dst_stride,
  int total_byte_slots,
  data_size_t num_data,
  bool tiled);

bool LaunchFillCompactData4BitTiledRootHistKernel(
  cudaStream_t stream,
  const uint8_t* src_data,
  uint8_t* compact_data,
  const size_t* bs_src_nib0,
  const size_t* bs_src_nib1,
  const size_t* bs_dst_byte,
  const int* bs_dst_stride,
  int total_byte_slots,
  data_size_t num_data,
  const int* slot_first_bin,
  const uint32_t* local_bin_hist_pos,
  int num_local_bins,
  int slot_major_span,
  bool strided_tiles,
  bool run_copy,
  bool word_prefetch,
  bool l2_lead,
  int max_rows_per_block,
  const int32_t* grad_and_hess,
  bool hist_16bit,
  hist_t* root_hist_scratch,
  size_t root_hist_scratch_bytes,
  uint32_t* code_view,
  const uint8_t* code_table,
  int code_row_words,
  int code_bits,
  bool* code_view_written);

bool LaunchFillCompactData4BitTiledCodeKernel(
  cudaStream_t stream,
  const uint8_t* src_data,
  uint8_t* compact_data,
  const size_t* bs_src_nib0,
  const size_t* bs_src_nib1,
  const size_t* bs_dst_byte,
  const int* bs_dst_stride,
  int total_byte_slots,
  data_size_t num_data,
  bool strided_tiles,
  bool run_copy,
  bool word_prefetch,
  bool l2_lead,
  uint32_t* code_view,
  const uint8_t* code_table,
  int code_row_words,
  int code_bits);

// The tiled 4-bit fill needs a column-major source (stride-1 nibble runs with even bases) and every partition laid
// out as a run of W consecutive byte slots whose destination bytes are contiguous with stride W.
static bool CompactFill4BitTiledEligible(const std::vector<size_t>& nib0, const std::vector<size_t>& nib1,
                                         const std::vector<int>& stride, const std::vector<size_t>& dst_byte,
                                         const std::vector<int>& dst_stride) {
  const int n = static_cast<int>(nib0.size());
  if (!FalcataPlan::Get().tiled_fill || n == 0 || n > kFill4BitTiledMaxSlots) return false;
  const size_t kNone = ~static_cast<size_t>(0);
  for (int i = 0; i < n; ++i) {
    if (stride[i] != 1 || (nib0[i] & 1) != 0 || (nib1[i] != kNone && (nib1[i] & 1) != 0)) return false;
  }
  for (int s = 0; s < n;) {
    const int width = dst_stride[s];
    if (width < 1 || s + width > n) return false;
    for (int m = 0; m < width; ++m) {
      if (dst_byte[s + m] != dst_byte[s] + static_cast<size_t>(m) || dst_stride[s + m] != width) return false;
    }
    s += width;
  }
  return true;
}

void CUDAHistogramConstructor::ColumnsUsedByFeatures(const std::vector<int8_t>& feature_mask,
                                                     std::vector<int8_t>* column_mask) const {
  const int num_columns = cuda_row_data_->host_feature_partition_column_index_offsets().back();
  column_mask->assign(static_cast<size_t>(num_columns), 0);
  const int num_features = std::min(static_cast<int>(feature_mask.size()), static_cast<int>(feature_to_column_.size()));
  for (int f = 0; f < num_features; ++f) {
    const int c = feature_to_column_[f];
    CHECK(c >= 0 && c < num_columns);
    if (feature_mask[f]) {
      (*column_mask)[c] = 1;
    }
  }
}

bool CUDAHistogramConstructor::ScanCompactLayout(
    const std::vector<int8_t>& is_feature_used_bytree, CompactLayout* layout) const {
  // Gate: only support the standard dense path (uint8 bins, no large-bin partitions, no sparse).
  // This is what our Numerai workload uses; other paths fall back to the full kernel.
  if (subbyte_col_direct_ || cuda_row_data_->is_sparse() || cuda_row_data_->bit_type() != 8 ||
      cuda_row_data_->NumLargeBinPartition() > 0 ||
      (use_quantized_grad_ && !CompactQuantEnabled())) {
    return false;
  }
  if (is_feature_used_bytree.empty()) return false;
  // the feature sample per column (EFB: a column bundles several features)
  std::vector<int8_t> column_used;
  ColumnsUsedByFeatures(is_feature_used_bytree, &column_used);

  // Read partition info from CUDARowData (host-side).
  const std::vector<int>& src_part_col_offsets = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<uint32_t>& src_col_hist_offsets = cuda_row_data_->host_column_hist_offsets();
  const int num_partitions = static_cast<int>(src_part_col_offsets.size()) - 1;
  if (num_partitions <= 0) return false;
  layout->num_partitions = num_partitions;

  // Per-partition: compute used columns and their local idx within source partition.
  layout->part_col_offsets.clear();
  layout->src_part_stride.clear();
  layout->src_local_col.clear();
  layout->partition_for_slot.clear();
  layout->col_hist_offsets.clear();
  layout->part_col_offsets.push_back(0);
  int total_compact = 0;
  for (int p = 0; p < num_partitions; ++p) {
    const int p_start = src_part_col_offsets[p];
    const int p_end = src_part_col_offsets[p + 1];
    layout->src_part_stride.push_back(cuda_row_data_->dense_partition_row_stride(p));
    for (int c = p_start; c < p_end; ++c) {
      if (column_used[c]) {
        layout->src_local_col.push_back(c - p_start);
        layout->partition_for_slot.push_back(p);
        layout->col_hist_offsets.push_back(src_col_hist_offsets[c]);
        ++total_compact;
      }
    }
    layout->part_col_offsets.push_back(total_compact);
  }
  layout->total_compact = total_compact;

  if (total_compact == 0 || total_compact == src_part_col_offsets.back()) {
    // No win: either no features or all features used. Fall back to full path.
    return false;
  }
  // cuda_plan key compact_dense_wide_skip: on 8-bit rows the per-tree fill (a gather of every sampled byte) costs
  // more than its narrower construct reads save once a tree samples more than ~40 % of the columns (RTX 5090,
  // 340k-680k rows x 300 continuous columns, max_bin 63: break-even 0.3-0.4, at 0.7 the view costs 1.3-1.7x the
  // GPU time of the full-matrix path). The 4-bit fill is cheap (and fused with the root histogram), so only 8-bit
  // rows skip it. Bit-identical: the construct reads the same bins either way.
  if (!cuda_row_data_->is_4bit_packed() && FalcataPlan::Get().compact_dense_wide_skip) {
    if (static_cast<int64_t>(total_compact) * 5 > static_cast<int64_t>(src_part_col_offsets.back()) * 2) {
      return false;
    }
  }

  // 4-bit mode: when the row matrix is packed, the compact matrix is packed the
  // same way (per-partition packed row width = ceil(used_columns / 2) bytes,
  // column j of a partition in byte (j >> 1), nibble (j & 1)).
  layout->is_4bit = cuda_row_data_->is_4bit_packed();

  // Experimental packing codecs (pack_radix5/pack_radix6/pack_bit3 plan keys):
  // a denser-than-nibble layout is eligible when the source is the 4-bit row
  // matrix and EVERY used feature's bin count fits the codec (uniform codec
  // per tree; mixed-codec partition grouping is future work). Bit-identical by
  // construction -- packing is lossless.
  layout->codec = PackCodecId::kNibble4;
  // quant-only in this cut: the non-quantized batched kernels read nibble
  // layout; codec eligibility therefore requires the discretized path
  if (layout->is_4bit && use_quantized_grad_) {
    // The stored value bound of a COLUMN is its hist-offset delta (the same
    // quantity the 4-bit row-data gate uses): with EFB, one column can carry
    // a multi-feature bundle whose values exceed any single feature's bin
    // count, so per-FEATURE bin counts are NOT a valid bound here (that
    // mistake corrupted radix words on bundled columns).
    const std::vector<uint32_t>& part_hist_offsets = cuda_row_data_->host_partition_hist_offsets();
    int max_bins_used = 0;
    for (int slot = 0; slot < total_compact; ++slot) {
      const int p = layout->partition_for_slot[slot];
      const int c = src_part_col_offsets[p] + layout->src_local_col[slot];
      const int part_end_col = src_part_col_offsets[p + 1];
      const uint32_t part_span = part_hist_offsets[p + 1] - part_hist_offsets[p];
      const uint32_t col_end = (c + 1 < part_end_col) ? src_col_hist_offsets[c + 1] : part_span;
      const int col_span = static_cast<int>(col_end - src_col_hist_offsets[c]);
      max_bins_used = std::max(max_bins_used, col_span);
    }
    const FalcataPlan& plan = FalcataPlan::Get();
    if (plan.pack_radix5 && max_bins_used <= PackRadix5x32::kMaxBins) {
      layout->codec = PackCodecId::kRadix5x32;
    } else if (plan.pack_radix6 && max_bins_used <= PackRadix6x32::kMaxBins) {
      layout->codec = PackCodecId::kRadix6x32;
    } else if (plan.pack_radix7 && max_bins_used <= PackRadix7x32::kMaxBins) {
      layout->codec = PackCodecId::kRadix7x32;
    } else if (plan.pack_bit3 && max_bins_used <= PackBit3x32::kMaxBins) {
      layout->codec = PackCodecId::kBit3x32;
    }
    if ((plan.pack_radix5 || plan.pack_radix6 || plan.pack_radix7 || plan.pack_bit3) && FalcataDebug().diag) {
      Log::Warning("[pack-codec] tree codec=%d (max column span among %d sampled columns = %d)",
                   static_cast<int>(layout->codec), total_compact, max_bins_used);
    }
  }

  layout->packed_part_offsets.clear();
  layout->packed_part_offsets.push_back(0);
  for (int p = 0; p < num_partitions; ++p) {
    const int used_in_p = layout->part_col_offsets[p + 1] - layout->part_col_offsets[p];
    layout->packed_part_offsets.push_back(
      layout->packed_part_offsets.back() + PackRowBytes(layout->codec, used_in_p));
  }
  // cuda_plan key compact_row_interleave: store each row's nibble bytes of all partitions contiguously. Below the
  // first levels a leaf's rows are sparse in the matrix, and a gathered row then costs the sectors of one
  // row-wide run instead of one partial run per partition.
  layout->row_interleave = layout->is_4bit && layout->codec == PackCodecId::kNibble4 && num_partitions > 1 &&
                           FalcataPlan::Get().compact_row_interleave;
  const data_size_t num_data = cuda_row_data_->num_data();
  layout->data_bytes = layout->is_4bit ?
    static_cast<size_t>(layout->packed_part_offsets.back()) * static_cast<size_t>(num_data) :
    static_cast<size_t>(total_compact) * static_cast<size_t>(num_data);
  return true;
}

size_t CUDAHistogramConstructor::CompactBufferUpperBound(const CompactLayout& layout) const {
  const size_t num_data = static_cast<size_t>(cuda_row_data_->num_data());
  if (!layout.is_4bit) {
    return std::max(layout.data_bytes, static_cast<size_t>(layout.total_compact) * num_data);
  }
  const size_t bound = (static_cast<size_t>(layout.total_compact) + static_cast<size_t>(layout.num_partitions) + 1) / 2 * num_data;
  const size_t dense_bytes = cuda_row_data_->dense_4bit_bytes();
  const size_t capped = dense_bytes > 0 ? std::min(bound, dense_bytes) : bound;
  return std::max(layout.data_bytes, capped);
}

void CUDAHistogramConstructor::EnsureCompactPartitionHistOffsets() {
  if (compact_partition_hist_offsets_uploaded_) {
    return;
  }
  // the row data's offsets: fixed for the dataset (re-uploaded only on Init / ResetTrainingData)
  const std::vector<uint32_t>& src_part_hist_offsets = cuda_row_data_->host_partition_hist_offsets();
  if (compact_partition_hist_offsets_.Size() < src_part_hist_offsets.size()) {
    compact_partition_hist_offsets_.Resize(src_part_hist_offsets.size());
  }
  UploadTreeStartMeta(compact_partition_hist_offsets_.RawData(), src_part_hist_offsets.data(),
                      src_part_hist_offsets.size());
  compact_partition_hist_offsets_uploaded_ = true;
}

void CUDAHistogramConstructor::BuildCompactMetaHost(
    const CompactLayout& layout,
    std::vector<int>* src_cols_host,
    std::vector<size_t>* slot_byte_host,
    std::vector<int>* slot_stride_host,
    std::vector<int>* slot_col_host,
    std::vector<uint32_t>* col_meta_h,
    int* pair_joint_max,
    int* pair_joint_total,
    int* max_compact_per_p) const {
  const std::vector<int>& src_part_col_offsets = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<int>& compact_part_col_offsets = layout.part_col_offsets;
  const std::vector<int>& src_local_col_for_compact_h = layout.src_local_col;
  const std::vector<int>& partition_for_compact_h = layout.partition_for_slot;
  const std::vector<int>& compact_packed_part_offsets = layout.packed_part_offsets;
  const int num_partitions = layout.num_partitions;
  const int total_compact = layout.total_compact;
  const data_size_t num_data = cuda_row_data_->num_data();

  src_cols_host->resize(total_compact);
  slot_byte_host->resize(total_compact);
  slot_stride_host->resize(total_compact);
  slot_col_host->resize(total_compact);
  for (int s = 0; s < total_compact; ++s) {
    const int p = partition_for_compact_h[s];
    (*src_cols_host)[s] = src_part_col_offsets[p] + src_local_col_for_compact_h[s];
    const int compact_part_start = compact_part_col_offsets[p];
    const int compact_col_in_p = s - compact_part_start;
    if (layout.is_4bit && layout.row_interleave) {
      (*slot_byte_host)[s] = static_cast<size_t>(compact_packed_part_offsets[p]);
      (*slot_stride_host)[s] = compact_packed_part_offsets[num_partitions];
      (*slot_col_host)[s] = compact_col_in_p;
    } else if (layout.is_4bit) {
      (*slot_byte_host)[s] = static_cast<size_t>(compact_packed_part_offsets[p]) * static_cast<size_t>(num_data);
      (*slot_stride_host)[s] = compact_packed_part_offsets[p + 1] - compact_packed_part_offsets[p];
      (*slot_col_host)[s] = compact_col_in_p;
    } else {
      const int compact_stride = compact_part_col_offsets[p + 1] - compact_part_start;
      (*slot_byte_host)[s] = static_cast<size_t>(compact_part_start) * static_cast<size_t>(num_data) +
        static_cast<size_t>(compact_col_in_p);
      (*slot_stride_host)[s] = compact_stride;
      (*slot_col_host)[s] = 0;
    }
  }

  *col_meta_h = layout.col_hist_offsets;
  *pair_joint_max = 0;
  *pair_joint_total = 0;
  if (layout.is_4bit && layout.codec == PackCodecId::kNibble4) {
    const std::vector<uint32_t>& src_col_hist_offsets = cuda_row_data_->host_column_hist_offsets();
    const std::vector<uint32_t>& part_hist_offsets = cuda_row_data_->host_partition_hist_offsets();
    col_meta_h->resize(4 * static_cast<size_t>(total_compact));
    uint32_t joint_max = 0;
    uint32_t joint_base = 0;
    bool spans_ok = true;
    for (int p = 0; p < num_partitions && spans_ok; ++p) {
      const int part_end_col = src_part_col_offsets[p + 1];
      const uint32_t part_span = part_hist_offsets[p + 1] - part_hist_offsets[p];
      uint32_t joint = 0;
      for (int s = compact_part_col_offsets[p]; s < compact_part_col_offsets[p + 1]; ++s) {
        const int c = src_part_col_offsets[p] + src_local_col_for_compact_h[s];
        const uint32_t col_end = (c + 1 < part_end_col) ? src_col_hist_offsets[c + 1] : part_span;
        const uint32_t span = col_end - src_col_hist_offsets[c];
        if (span == 0 || span > static_cast<uint32_t>(PackNibble4::kMaxBins)) {
          spans_ok = false;
          break;
        }
        (*col_meta_h)[total_compact + s] = span;
      }
      if (!spans_ok) break;
      for (int s = compact_part_col_offsets[p]; s < compact_part_col_offsets[p + 1]; s += 2) {
        const bool has_hi = s + 1 < compact_part_col_offsets[p + 1];
        const uint32_t lo_span = (*col_meta_h)[total_compact + s];
        const uint32_t hi_span = has_hi ? (*col_meta_h)[total_compact + s + 1] : 1u;
        (*col_meta_h)[2 * static_cast<size_t>(total_compact) + s] = joint;
        if (has_hi) {
          (*col_meta_h)[2 * static_cast<size_t>(total_compact) + s + 1] = joint;
        }
        const uint32_t stride = lo_span * hi_span;
        joint += stride + ((FalcataPlan::Get().pair_pad && (stride & 1u) == 0) ? 1u : 0u);
      }
      for (int s = compact_part_col_offsets[p]; s < compact_part_col_offsets[p + 1]; ++s) {
        (*col_meta_h)[3 * static_cast<size_t>(total_compact) + s] =
            joint_base + (*col_meta_h)[2 * static_cast<size_t>(total_compact) + s];
      }
      joint_base += joint;
      joint_max = std::max(joint_max, joint);
    }
    if (spans_ok) {
      *pair_joint_max = static_cast<int>(joint_max);
      *pair_joint_total = static_cast<int>(joint_base);
    } else {
      col_meta_h->resize(total_compact);
    }
  }

  int max_p = 0;
  for (int p = 0; p < num_partitions; ++p) {
    const int cnt = compact_part_col_offsets[p + 1] - compact_part_col_offsets[p];
    if (cnt > max_p) max_p = cnt;
  }
  *max_compact_per_p = max_p;
}

bool CUDAHistogramConstructor::BuildCompactView(const std::vector<int8_t>& is_feature_used_bytree) {
  use_compact_view_ = false;
  fused_root_ready_ = false;
  code5_valid_ = false;
  nibble_pending_ = false;
  full_view_used_ = false;
  compact_view_from_prefill_ = false;
  // cuda_plan key pair_code5_flat_table: no marginal table until the synchronous build below makes this tree's (a
  // prefill hit keeps 0: the table is one buffer the previous tree's constructs were still reading while the
  // prefill ran, so the prefill never builds it and the code-word epilogue takes its table-free mode)
  compact_pair_num_marginals_ = 0;
  if (view_mask_regime()) {
    // mask regime: no per-tree copy; every kernel reads the resident full view under this tree's column masks
    prefill_valid_ = false;
    EnsureFullView("the mask regime");
    return false;
  }
  // Fast path: prefill already computed host metadata, uploaded alt device metadata, and
  // filled compact_data_uint8_t_alt_ (nibble, 8-bit, codec, or pair_code5/6/radix) on
  // low-priority prefetch_stream_ during the previous tree. Swap in O(1) and wait on the
  // GPU via cudaStreamWaitEvent — zero ScanCompactLayout, zero H2D copies, zero host sync!
  if (prefill_valid_ && prefill_bitmap_ == is_feature_used_bytree &&
      (!prefill_host_.code5_valid || code5_allowed_)) {
    prefill_valid_ = false;
    compact_data_uint8_t_.Swap(&compact_data_uint8_t_alt_);
    compact_column_hist_offsets_.Swap(&compact_column_hist_offsets_alt_);
    compact_feature_partition_column_index_offsets_.Swap(&compact_feature_partition_column_index_offsets_alt_);
    if (prefill_host_.is_4bit) {
      compact_packed_partition_byte_offsets_.Swap(&compact_packed_partition_byte_offsets_alt_);
    }
    if (prefill_host_.code5_valid) {
      code5_table_.Swap(&code5_table_alt_);
      code5_bs_src_nib0_.Swap(&code5_bs_src_nib0_alt_);
      code5_bs_src_nib1_.Swap(&code5_bs_src_nib1_alt_);
      code5_bs_src_stride_nib_.Swap(&code5_bs_src_stride_nib_alt_);
      code5_bs_dst_byte_.Swap(&code5_bs_dst_byte_alt_);
      code5_bs_dst_stride_.Swap(&code5_bs_dst_stride_alt_);
    }
    compact_src_cols_host_.swap(prefill_host_.src_cols_host);
    compact_slot_byte_host_.swap(prefill_host_.slot_byte_host);
    compact_slot_stride_host_.swap(prefill_host_.slot_stride_host);
    compact_slot_col_host_.swap(prefill_host_.slot_col_host);
    compact_is_4bit_ = prefill_host_.is_4bit;
    compact_codec_ = prefill_host_.codec;
    compact_pair_joint_max_ = prefill_host_.pair_joint_max;
    compact_pair_joint_total_ = prefill_host_.pair_joint_total;
    compact_row_interleave_ = prefill_host_.row_interleave;
    compact_row_bytes_ = prefill_host_.row_bytes;
    max_num_compact_cols_per_partition_ = prefill_host_.max_compact_per_p;
    num_compact_columns_ = prefill_host_.total_compact;
    code5_valid_ = prefill_host_.code5_valid;
    code5_row_words_ = prefill_host_.code5_row_words;
    code5_bits_ = prefill_host_.code5_bits;
    nibble_pending_ = prefill_host_.nibble_pending;
    nibble_pending_slots_ = prefill_host_.nibble_pending_slots;
    nibble_pending_src_ = prefill_host_.nibble_pending_src;
    nibble_pending_stream_ = cuda_stream_;
    EnsureCompactPartitionHistOffsets();
    if (FalcataPlan::Get().compact_prefill_dt) {
      // GPU-side stream wait: zero host sync!
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_stream_, fill_done_event_alt_, 0));
    } else {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(fill_done_event_alt_));
      prefill_in_flight_ = false;
      prefill_meta_pending_ = false;
    }
    compact_view_from_prefill_ = true;
    use_compact_view_ = true;
    if (FalcataDebug().diag) {
      Log::Info("compact fill: prefill hit (%s, %d cols, code5=%d bits=%d)",
                compact_is_4bit_ ? "4-bit" : "8-bit", num_compact_columns_,
                code5_valid_ ? 1 : 0, code5_bits_);
      if (compact_is_4bit_) {
        // the same line LaunchCompactFill prints for a tree it fills, so each tree's fill kernel stays observable
        Log::Info("compact fill: %s 4-bit kernel, %d byte slots in %d partitions",
                  prefill_host_.fill_tiled ? "tiled" : "per-cell", prefill_host_.fill_byte_slots,
                  prefill_host_.fill_partitions);
      }
      if (fused_root_requested_ && compact_is_4bit_) {
        Log::Info("compact fill: pair_code5 %s (%d byte slots, %d words per row, prefill)",
                  code5_valid_ ? "on" : "off", compact_row_bytes_, code5_row_words_);
        if (!code5_valid_ && fused_root_code_view_only_) {
          Log::Info("compact fill: bagged tree without the code view: prefill tiled fill");
        }
      }
    }
    return true;
  }
  prefill_valid_ = false;
  CompactLayout layout;
  const bool eligible = ScanCompactLayout(is_feature_used_bytree, &layout);
  if (!eligible) {
    // every construct of this tree reads the whole matrix in the row-major layout: under colmajor_direct, the full
    // view (kept while trees keep needing it)
    if (colmajor_direct_) {
      EnsureFullView("a tree without a compact view");
    }
    return false;
  }

  const std::vector<int>& compact_part_col_offsets = layout.part_col_offsets;
  const std::vector<int>& compact_packed_part_offsets = layout.packed_part_offsets;
  const int num_partitions = layout.num_partitions;
  const int total_compact = layout.total_compact;
  compact_is_4bit_ = layout.is_4bit;
  compact_codec_ = layout.codec;

  std::vector<uint32_t> compact_col_meta_h;
  BuildCompactMetaHost(layout, &compact_src_cols_host_, &compact_slot_byte_host_,
                       &compact_slot_stride_host_, &compact_slot_col_host_,
                       &compact_col_meta_h, &compact_pair_joint_max_,
                       &compact_pair_joint_total_, &max_num_compact_cols_per_partition_);
  compact_row_interleave_ = layout.row_interleave;
  compact_row_bytes_ = layout.packed_part_offsets.empty() ? 0 : layout.packed_part_offsets.back();
  // (built here, on the synchronous path only, from the metadata BuildCompactMetaHost just produced: that function
  // also serves the next-tree prefill, which must not touch compact_pair_marginal_descs_)
  // the pair-joint layout was built (every span fits a nibble): col_meta carries its [T, 4T) sections
  const bool pair_spans_ok = compact_is_4bit_ && compact_codec_ == PackCodecId::kNibble4 && total_compact > 0 &&
                             compact_col_meta_h.size() == 4 * static_cast<size_t>(total_compact);
  if (pair_spans_ok) {
    const std::vector<uint32_t>& part_hist_offsets = cuda_row_data_->host_partition_hist_offsets();
    // cuda_plan key pair_code5_flat_table: precompute one 8-byte descriptor per (column, bin) marginal in
    // contiguous column/bin order so the code-word epilogue uses all threads with coalesced loads & atomics
    if (layout.row_interleave && FalcataPlan::Get().pair_code5_flat_table) {
      std::vector<PairJointMarginalDesc> marginals_h;
      marginals_h.reserve(static_cast<size_t>(total_compact) * 6);
      bool fits = true;
      for (int p = 0; p < num_partitions && fits; ++p) {
        const uint32_t part_hist_start = part_hist_offsets[p];
        const int p_end = compact_part_col_offsets[p + 1];
        for (int s = compact_part_col_offsets[p]; s < p_end; s += 2) {
          const bool has_hi = s + 1 < p_end;
          const uint32_t lo_span = compact_col_meta_h[total_compact + s];
          const uint32_t hi_span = has_hi ? compact_col_meta_h[total_compact + s + 1] : 1u;
          const uint32_t joint_off = compact_col_meta_h[3 * static_cast<size_t>(total_compact) + s];
          if (joint_off + lo_span * hi_span > 65535u) {
            fits = false;
            break;
          }
          const uint32_t lo_hist_base = part_hist_start + layout.col_hist_offsets[s];
          for (uint32_t b = 0; b < lo_span; ++b) {
            marginals_h.push_back(MakePairJointMarginalDesc(
                static_cast<uint16_t>(joint_off + b * hi_span),
                static_cast<uint8_t>(hi_span),
                static_cast<uint8_t>(1u),
                lo_hist_base + b));
          }
          if (has_hi) {
            const uint32_t hi_hist_base = part_hist_start + layout.col_hist_offsets[s + 1];
            for (uint32_t b = 0; b < hi_span; ++b) {
              marginals_h.push_back(MakePairJointMarginalDesc(
                  static_cast<uint16_t>(joint_off + b),
                  static_cast<uint8_t>(lo_span),
                  static_cast<uint8_t>(hi_span),
                  hi_hist_base + b));
            }
          }
        }
      }
      if (fits && !marginals_h.empty()) {
        if (compact_pair_marginal_descs_.Size() < marginals_h.size()) {
          // one descriptor per (sampled column, bin): at most the dataset's bins. Sized for all of them at once, so
          // the buffer the device-level graph key holds by pointer (cuda_plan key device_graph_indirect) does not
          // move every time a tree samples more bins than any tree before it
          compact_pair_marginal_descs_.Resize(
              std::max(marginals_h.size(), static_cast<size_t>(std::max(num_total_bin_, 0))));
        }
        tree_start_uploads_.Upload(compact_pair_marginal_descs_.RawData(), marginals_h.data(), marginals_h.size());
        compact_pair_num_marginals_ = static_cast<int>(marginals_h.size());
      }
    }
  }

  // Allocate / resize compact buffers to their upper bound once so device pointers stabilize on tree 0.
  // Never fatally OOM on speculative upper-bound sizing: fall back cleanly to layout.data_bytes under tight VRAM.
  const size_t compact_data_bytes = layout.data_bytes;
  if (compact_data_uint8_t_.Size() < compact_data_bytes) {
    const size_t upper_bound = FalcataPlan::Get().compact_prefill_dt ?
      CompactBufferUpperBound(layout) : compact_data_bytes;
    if (upper_bound <= compact_data_bytes || !compact_data_uint8_t_.TryResizeDiscard(upper_bound)) {
      compact_data_uint8_t_.ResizeDiscard(compact_data_bytes);
    }
  }
  if (compact_is_4bit_) {
    if (compact_packed_partition_byte_offsets_.Size() < compact_packed_part_offsets.size()) {
      compact_packed_partition_byte_offsets_.Resize(compact_packed_part_offsets.size());
    }
    // row-interleaved rows: the device copy carries the row width as offsets[0] = -width (PackedPartitionRows)
    std::vector<int> device_packed_offsets = compact_packed_part_offsets;
    if (layout.row_interleave) {
      device_packed_offsets[0] = -compact_packed_part_offsets[num_partitions];
    }
    tree_start_uploads_.Upload<int>(compact_packed_partition_byte_offsets_.RawData(), device_packed_offsets.data(),
                                    device_packed_offsets.size());
  }

  if (compact_feature_partition_column_index_offsets_.Size() < compact_part_col_offsets.size()) {
    compact_feature_partition_column_index_offsets_.Resize(compact_part_col_offsets.size());
  }
  tree_start_uploads_.Upload(compact_feature_partition_column_index_offsets_.RawData(), compact_part_col_offsets.data(),
                             compact_part_col_offsets.size());

  const size_t meta_cap = FalcataPlan::Get().compact_prefill_dt ?
    std::max(compact_col_meta_h.size(),
             4 * static_cast<size_t>(cuda_row_data_->host_feature_partition_column_index_offsets().back())) :
    compact_col_meta_h.size();
  if (compact_column_hist_offsets_.Size() < compact_col_meta_h.size()) {
    compact_column_hist_offsets_.Resize(meta_cap);
  }
  tree_start_uploads_.Upload(compact_column_hist_offsets_.RawData(), compact_col_meta_h.data(),
                             compact_col_meta_h.size());

  EnsureCompactPartitionHistOffsets();

  LaunchCompactFill(layout, compact_data_uint8_t_.RawData(), cuda_stream_, /*async_meta=*/false);
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(cuda_stream_));
  }

  num_compact_columns_ = total_compact;
  use_compact_view_ = true;
  return true;
}

void CUDAHistogramConstructor::LaunchCompactFill(
    const CompactLayout& layout, uint8_t* dst, cudaStream_t stream, bool async_meta) {
  const std::vector<int>& src_part_col_offsets = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<int>& compact_part_col_offsets = layout.part_col_offsets;
  const std::vector<int>& src_local_col_for_compact_h = layout.src_local_col;
  const std::vector<int>& partition_for_compact_h = layout.partition_for_slot;
  const std::vector<int>& compact_packed_part_offsets = layout.packed_part_offsets;
  const int num_partitions = layout.num_partitions;
  const int total_compact = layout.total_compact;
  const data_size_t num_data = cuda_row_data_->num_data();
  if (dst == compact_data_uint8_t_.RawData()) {
    // cuda_plan key pair_code5: the live view is rewritten; its code view is valid again (and its nibbles pending)
    // only if the fused fill below writes the code view instead
    code5_valid_ = false;
    nibble_pending_ = false;
  }

  // Async metadata upload path (prefill): stage through pinned memory and
  // cudaMemcpyAsync on `stream`. A plain cudaMemcpy here would enqueue on the
  // synchronizing default stream and stall behind the current tree's kernels.
  auto upload = [&](void* device_dst, const void* host_src, size_t bytes, size_t* pin_off) {
    if (!async_meta) {
      // cuda_plan key async_tree_start: the same default stream as cudaMemcpy, without the host wait; host_src is
      // local to this function, so the bytes are kept until the tree end (TreeStartUploads). Off: cudaMemcpy.
      // cuda_plan key tree_meta_batch: while the batch collects they are staged in it, flushed before the fill
      // launch below
      tree_start_uploads_.UploadBytes(device_dst, host_src, bytes);
      return;
    }
    if (*pin_off + bytes > prefill_pinned_bytes_) {
      // grow pinned staging (rare; sizes are KB-scale)
      const size_t need = ((*pin_off + bytes) * 2 + 4095) & ~static_cast<size_t>(4095);
      void* fresh = nullptr;
      CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&fresh, need));
      if (prefill_pinned_ != nullptr) {
        CUDASUCCESS_OR_FATAL(FreePinnedHost(prefill_pinned_));
      }
      prefill_pinned_ = fresh;
      prefill_pinned_bytes_ = need;
    }
    uint8_t* pin = static_cast<uint8_t*>(prefill_pinned_) + *pin_off;
    std::memcpy(pin, host_src, bytes);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(device_dst, pin, bytes, cudaMemcpyHostToDevice, stream));
    *pin_off += bytes;
  };
  size_t pin_off = 0;

  if (layout.codec != PackCodecId::kNibble4) {
    // Codec fill (pack_bit3/pack_radix5/pack_radix6): transcode the sampled
    // columns from the 4-bit source into codec-packed uint32 words. One
    // thread per (destination word slot, row group); per-column source
    // nibble metadata plus per-word-slot placement metadata.
    const std::vector<int>& src_packed_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
    const int D = PackValuesPerWord(layout.codec);
    std::vector<size_t> col_nib_h(total_compact);
    std::vector<int> col_stride_h(total_compact);
    for (int s = 0; s < total_compact; ++s) {
      const int p = partition_for_compact_h[s];
      if (colmajor_direct_) {
        // the source is the column-major store: column c is the nibble run at c * pad, per-row stride 1
        col_nib_h[s] = (static_cast<size_t>(src_part_col_offsets[p]) +
                        static_cast<size_t>(src_local_col_for_compact_h[s])) * colmajor_pad_;
        col_stride_h[s] = 1;
        continue;
      }
      col_nib_h[s] = static_cast<size_t>(src_packed_offsets[p]) * static_cast<size_t>(num_data) * 2 +
        static_cast<size_t>(src_local_col_for_compact_h[s]);
      col_stride_h[s] = (src_packed_offsets[p + 1] - src_packed_offsets[p]) * 2;
    }
    int total_word_slots = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_col_offsets[p];
      total_word_slots += (used_in_p + D - 1) / D;
    }
    std::vector<size_t> ws_dst_byte_h(total_word_slots);
    std::vector<int> ws_dst_stride_h(total_word_slots);
    std::vector<int> ws_first_col_h(total_word_slots);
    std::vector<uint8_t> ws_ndig_h(total_word_slots);
    int ws = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int part_start = compact_part_col_offsets[p];
      const int used_in_p = compact_part_col_offsets[p + 1] - part_start;
      const int width_p = compact_packed_part_offsets[p + 1] - compact_packed_part_offsets[p];
      const size_t dst_part_byte = static_cast<size_t>(compact_packed_part_offsets[p]) * static_cast<size_t>(num_data);
      const int num_words = (used_in_p + D - 1) / D;
      for (int w = 0; w < num_words; ++w) {
        ws_dst_byte_h[ws] = dst_part_byte + static_cast<size_t>(4 * w);
        ws_dst_stride_h[ws] = width_p;
        ws_first_col_h[ws] = part_start + w * D;
        ws_ndig_h[ws] = static_cast<uint8_t>(std::min(D, used_in_p - w * D));
        ++ws;
      }
    }
    CHECK_EQ(ws, total_word_slots);
    if (cuda_col_src_nib_base_.Size() < static_cast<size_t>(total_compact)) {
      cuda_col_src_nib_base_.Resize(total_compact);
      cuda_col_src_stride_nib_.Resize(total_compact);
    }
    if (cuda_ws_dst_byte_.Size() < static_cast<size_t>(total_word_slots)) {
      cuda_ws_dst_byte_.Resize(total_word_slots);
      cuda_ws_dst_stride_.Resize(total_word_slots);
      cuda_ws_first_col_.Resize(total_word_slots);
      cuda_ws_ndig_.Resize(total_word_slots);
    }
    upload(cuda_col_src_nib_base_.RawData(), col_nib_h.data(), sizeof(size_t) * total_compact, &pin_off);
    upload(cuda_col_src_stride_nib_.RawData(), col_stride_h.data(), sizeof(int) * total_compact, &pin_off);
    upload(cuda_ws_dst_byte_.RawData(), ws_dst_byte_h.data(), sizeof(size_t) * total_word_slots, &pin_off);
    upload(cuda_ws_dst_stride_.RawData(), ws_dst_stride_h.data(), sizeof(int) * total_word_slots, &pin_off);
    upload(cuda_ws_first_col_.RawData(), ws_first_col_h.data(), sizeof(int) * total_word_slots, &pin_off);
    upload(cuda_ws_ndig_.RawData(), ws_ndig_h.data(), sizeof(uint8_t) * total_word_slots, &pin_off);
    FlushTreeStartMetaBatch();  // cuda_plan key tree_meta_batch: the fill reads the batched metadata
    LaunchFillCompactCodecKernel(
      stream, layout.codec,
      colmajor_direct_ ? StoreBin() : RowMajorBin<uint8_t>(),
      dst,
      cuda_col_src_nib_base_.RawData(),
      cuda_col_src_stride_nib_.RawData(),
      cuda_ws_dst_byte_.RawData(),
      cuda_ws_dst_stride_.RawData(),
      cuda_ws_first_col_.RawData(),
      cuda_ws_ndig_.RawData(),
      total_word_slots,
      num_data);
    return;
  }

  if (layout.is_4bit) {
    // 4-bit fill: one thread per DESTINATION byte (a pair of adjacent compact
    // slots), so no two threads share an output byte. Source positions are
    // nibble indices: column c of a packed partition with byte base B and row
    // width W sits at nibble 2*B + c + row * (2*W).
    const std::vector<int>& src_packed_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
    int total_byte_slots = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_col_offsets[p];
      total_byte_slots += (used_in_p + 1) >> 1;
    }
    std::vector<size_t> bs_src_nib0_h(total_byte_slots);
    std::vector<size_t> bs_src_nib1_h(total_byte_slots);
    std::vector<int> bs_src_stride_nib_h(total_byte_slots);
    std::vector<size_t> bs_dst_byte_h(total_byte_slots);
    std::vector<int> bs_dst_stride_h(total_byte_slots);
    int byte_slot = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int compact_part_start = compact_part_col_offsets[p];
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_start;
      // row-interleaved: partition p's bytes sit at offset compact_packed_part_offsets[p] of a full-width row
      const int dst_packed_width = layout.row_interleave ? compact_packed_part_offsets[num_partitions] :
        compact_packed_part_offsets[p + 1] - compact_packed_part_offsets[p];
      const size_t dst_part_byte = layout.row_interleave ? static_cast<size_t>(compact_packed_part_offsets[p]) :
        static_cast<size_t>(compact_packed_part_offsets[p]) * static_cast<size_t>(num_data);
      const size_t src_part_nib = static_cast<size_t>(src_packed_offsets[p]) * static_cast<size_t>(num_data) * 2;
      const int src_stride_nib = (src_packed_offsets[p + 1] - src_packed_offsets[p]) * 2;
      for (int m = 0; m < ((used_in_p + 1) >> 1); ++m) {
        const int s0 = compact_part_start + 2 * m;
        if (colmajor_pad_ > 0) {
          // column-major source: column c is a contiguous nibble run at
          // c * colmajor_pad_, so the per-row stride is 1 -- the SAME fill
          // kernel then reads coalesced instead of gathering across rows
          const size_t c0 = static_cast<size_t>(src_part_col_offsets[p]) +
            static_cast<size_t>(src_local_col_for_compact_h[s0]);
          bs_src_nib0_h[byte_slot] = c0 * colmajor_pad_;
          bs_src_nib1_h[byte_slot] = (2 * m + 1) < used_in_p ?
            (static_cast<size_t>(src_part_col_offsets[p]) +
             static_cast<size_t>(src_local_col_for_compact_h[s0 + 1])) * colmajor_pad_ :
            ~static_cast<size_t>(0);
          bs_src_stride_nib_h[byte_slot] = 1;
        } else {
        bs_src_nib0_h[byte_slot] = src_part_nib + static_cast<size_t>(src_local_col_for_compact_h[s0]);
        bs_src_nib1_h[byte_slot] = (2 * m + 1) < used_in_p ?
          src_part_nib + static_cast<size_t>(src_local_col_for_compact_h[s0 + 1]) :
          ~static_cast<size_t>(0);
        bs_src_stride_nib_h[byte_slot] = src_stride_nib;
        }
        bs_dst_byte_h[byte_slot] = dst_part_byte + static_cast<size_t>(m);
        bs_dst_stride_h[byte_slot] = dst_packed_width;
        ++byte_slot;
      }
    }
    CHECK_EQ(byte_slot, total_byte_slots);
    const int num_total_cols = src_part_col_offsets.back();
    const size_t slot_cap = FalcataPlan::Get().compact_prefill_dt ?
      std::max<size_t>(total_byte_slots, (static_cast<size_t>(num_total_cols) + static_cast<size_t>(num_partitions) + 1) / 2) :
      static_cast<size_t>(total_byte_slots);
    if (cuda_bs_src_nib0_.Size() < static_cast<size_t>(total_byte_slots)) {
      cuda_bs_src_nib0_.Resize(slot_cap);
      cuda_bs_src_nib1_.Resize(slot_cap);
      cuda_bs_src_stride_nib_.Resize(slot_cap);
      cuda_bs_dst_byte_.Resize(slot_cap);
      cuda_bs_dst_stride_.Resize(slot_cap);
    }
    upload(cuda_bs_src_nib0_.RawData(), bs_src_nib0_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
    upload(cuda_bs_src_nib1_.RawData(), bs_src_nib1_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
    upload(cuda_bs_src_stride_nib_.RawData(), bs_src_stride_nib_h.data(), sizeof(int) * total_byte_slots, &pin_off);
    upload(cuda_bs_dst_byte_.RawData(), bs_dst_byte_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
    upload(cuda_bs_dst_stride_.RawData(), bs_dst_stride_h.data(), sizeof(int) * total_byte_slots, &pin_off);
    const bool tiled = CompactFill4BitTiledEligible(bs_src_nib0_h, bs_src_nib1_h, bs_src_stride_nib_h, bs_dst_byte_h,
                                                    bs_dst_stride_h);
    if (FalcataDebug().diag) {
      Log::Info("compact fill: %s 4-bit kernel, %d byte slots in %d partitions", tiled ? "tiled" : "per-cell",
                total_byte_slots, num_partitions);
    }
    // fused root histogram (cuda_plan key fused_root_hist): requested by the learner for this tree (root = every
    // row), synchronous fill of the live view, quantized gradients in place
    bool fused_root = false;
    if (tiled && fused_root_requested_ && !async_meta && use_quantized_grad_ && cuda_gradients_ != nullptr &&
        dst == compact_data_uint8_t_.RawData() && FalcataPlan::Get().fused_root_hist) {
      // local histogram: each compact column's bins in slot order; a column spans its hist-offset delta (as the
      // codec scan above), which a nibble always fits
      const std::vector<uint32_t>& src_col_hist_offsets = cuda_row_data_->host_column_hist_offsets();
      const std::vector<uint32_t>& part_hist_offsets = cuda_row_data_->host_partition_hist_offsets();
      std::vector<int> col_first_bin(total_compact);
      std::vector<int> col_span(total_compact);
      std::vector<int> meta(2 * static_cast<size_t>(total_byte_slots));
      std::vector<int> bin_pos;
      int num_local_bins = 0;
      int max_span = 0;
      bool spans_ok = true;
      for (int s = 0; s < total_compact && spans_ok; ++s) {
        const int p = partition_for_compact_h[s];
        const int c = src_part_col_offsets[p] + src_local_col_for_compact_h[s];
        const uint32_t part_span = part_hist_offsets[p + 1] - part_hist_offsets[p];
        const uint32_t col_end = (c + 1 < src_part_col_offsets[p + 1]) ? src_col_hist_offsets[c + 1] : part_span;
        const int span = static_cast<int>(col_end) - static_cast<int>(src_col_hist_offsets[c]);
        if (span <= 0 || span > 16) {
          spans_ok = false;
          break;
        }
        max_span = std::max(max_span, span);
        col_span[s] = span;
        col_first_bin[s] = static_cast<int>(bin_pos.size());
        for (int b = 0; b < span; ++b) {
          bin_pos.push_back(static_cast<int>(part_hist_offsets[p] + src_col_hist_offsets[c] + b));
        }
      }
      if (spans_ok) {
        int slot = 0;
        for (int p = 0; p < num_partitions; ++p) {
          const int compact_part_start = compact_part_col_offsets[p];
          const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_start;
          for (int m = 0; m < ((used_in_p + 1) >> 1); ++m) {
            meta[2 * slot] = col_first_bin[compact_part_start + 2 * m];
            meta[2 * slot + 1] = (2 * m + 1) < used_in_p ? col_first_bin[compact_part_start + 2 * m + 1] : -1;
            ++slot;
          }
        }
        CHECK_EQ(slot, total_byte_slots);
        num_local_bins = static_cast<int>(bin_pos.size());
        // the kernel packs two first-bin offsets of a slot into 16 bits each
        spans_ok = num_local_bins < 0xffff;
      }
      if (spans_ok) {
        meta.insert(meta.end(), bin_pos.begin(), bin_pos.end());
        if (fused_root_meta_.Size() < meta.size()) {
          const size_t meta_cap = FalcataPlan::Get().compact_prefill_dt ?
            std::max(meta.size(), 2 * slot_cap + static_cast<size_t>(num_total_bin_)) : meta.size();
          fused_root_meta_.Resize(meta_cap);
        }
        upload(fused_root_meta_.RawData(), meta.data(), sizeof(int) * meta.size(), &pin_off);
        // aligned 32-bit source words: the column-major store (column c at nibble c * colmajor_pad_) with every
        // column a multiple of 4 bytes long, so no word straddles a column end or the store's end
        bool word_prefetch = FalcataPlan::Get().root_hist_prefetch && colmajor_pad_ > 0 && colmajor_pad_ % 8 == 0 &&
                             reinterpret_cast<uintptr_t>(StoreBin()) % 4 == 0;
        for (int i = 0; word_prefetch && i < total_byte_slots; ++i) {
          word_prefetch = bs_src_nib0_h[i] % colmajor_pad_ == 0 &&
                          (bs_src_nib1_h[i] == ~static_cast<size_t>(0) || bs_src_nib1_h[i] % colmajor_pad_ == 0);
        }
        if (fused_root_scratch_.Size() < static_cast<size_t>(num_total_bin_)) {
          fused_root_scratch_.Resize(static_cast<size_t>(num_total_bin_));
        }
        // cuda_plan key pair_code5: the whole-row pair-joint construct's code view, written instead of the nibble
        // view, when byte slot k is byte k of the interleaved row (one run, as the construct's whole-row blocks
        // index it) and every byte's joint cell lo * span(hi) + hi fits 5 bits; per byte: span(hi) (1 without a
        // high column) | has-high << 5. The nibble view is then pending (EnsureNibbleView at its readers), so only
        // where the split reads do not take it (the column-major store serves them) and no prefill swaps the live
        // buffer
        const uint8_t* fill_src = colmajor_pad_ > 0 ? StoreBin() : RowMajorBin<uint8_t>();
        const DeviceLaunchLimits device_limits = CurrentDeviceLaunchLimits();
        bool code5 = code5_allowed_ && FalcataPlan::Get().pair_code5 && FalcataPlan::Get().pair_hist &&
                     FalcataPlan::Get().pair_hist_rows && FalcataPlan::Get().colmajor_split &&
                     colmajor_bin() != nullptr && fill_src == colmajor_bin() &&
                     !(FalcataPlan::Get().compact_prefill && !FalcataPlan::Get().compact_prefill_dt) &&
                     layout.row_interleave && compact_codec_ == PackCodecId::kNibble4 &&
                     compact_pair_joint_total_ > 0 && total_byte_slots > 0 && total_byte_slots == compact_row_bytes_ &&
                     // the whole-row construct's shape conditions known before a level (its joint tables fit a
                     // block's default shared memory, a row fits a block; the device's limits): otherwise no level
                     // could read the code view and every tree would refill
                     compact_pair_joint_total_ * sizeof(int32_t) <= device_limits.shared_bytes_per_block &&
                     total_byte_slots <= device_limits.max_threads_per_block;
        std::vector<uint8_t> code_table_h(code5 ? total_byte_slots : 0);
        for (int k = 0; code5 && k < total_byte_slots; ++k) {
          code5 = bs_dst_byte_h[k] == static_cast<size_t>(k) && bs_dst_stride_h[k] == total_byte_slots;
        }
        // cuda_plan key pair_code_wide: the largest joint cell count of any slot, and whether every odd slot's
        // span(hi) fits the 5-bit pack2/word-per-thread dp4a tricks' 8-bit factor (<= 7). code_bits is the
        // narrowest width that fits every slot: 5 (today's dp4a-eligible code) where both hold, else 6 (the fill's
        // generic scalar pack, gated by pair_code_wide) where every cell still fits 64, else the view is not taken
        // (nibble fallback, as before pair_code_wide existed).
        int max_cells = 0;
        bool odd_hi_ok = true;
        // cuda_plan key pair_code_radix: every slot's joint cell count (lo span x hi span)
        std::vector<uint8_t> slot_cells_h(code5 ? total_byte_slots : 0, 1);
        for (int p = 0, k = 0; code5 && p < num_partitions; ++p) {
          const int compact_part_start = compact_part_col_offsets[p];
          const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_start;
          for (int m = 0; m < ((used_in_p + 1) >> 1); ++m, ++k) {
            const bool has_hi = (2 * m + 1) < used_in_p;
            const int lo_span = col_span[compact_part_start + 2 * m];
            const int hi_span = has_hi ? col_span[compact_part_start + 2 * m + 1] : 1;
            max_cells = std::max(max_cells, lo_span * hi_span);
            if (k < total_byte_slots) {
              slot_cells_h[k] = static_cast<uint8_t>(std::min(255, lo_span * hi_span));
            }
            // the fill's dp4a pack2/word-per-thread paths pack an odd slot's span(hi) through a 32 * span(hi)
            // 8-bit factor, so it must stay below 8
            if (!((k % 6) % 2 == 0 || hi_span <= 7)) {
              odd_hi_ok = false;
            }
            code_table_h[k] = static_cast<uint8_t>(hi_span | (has_hi ? 32 : 0));
          }
        }
        int code_bits = 0;
        if (code5 && max_cells <= 32 && odd_hi_ok) {
          code_bits = 5;
        } else if (code5 && FalcataPlan::Get().pair_code_wide && max_cells <= 64) {
          code_bits = 6;
          // cuda_plan key pair_code_radix: six cells per word in mixed radix (kCodeRadix) where that takes fewer row
          // words than five 6-bit codes and every half's three slots' cell counts multiply to at most 2^16; only
          // in place of a 6-bit view the tree takes (its row smaller than the nibble row, the size rule below), so
          // the trees that keep the nibble view keep it
          if (FalcataPlan::Get().pair_code_radix &&
              4 * Code5RowWords(total_byte_slots, 6) < total_byte_slots &&
              Code5RowWords(total_byte_slots, kCodeRadix) < Code5RowWords(total_byte_slots, 6)) {
            bool halves_fit = true;
            for (int h = 0; halves_fit && 3 * h < total_byte_slots; ++h) {
              uint32_t cells = 1;
              for (int j = 3 * h; j < std::min(3 * h + 3, total_byte_slots); ++j) {
                cells *= slot_cells_h[j];
              }
              halves_fit = cells <= kCodeRadixHalfCells;
            }
            if (halves_fit) {
              code_bits = kCodeRadix;
            }
          }
        }
        code5 = code_bits > 0;
        // the code row's words (Code5RowWords; the construct derives the same count from the row bytes and width)
        const int code_row_words = Code5RowWords(total_byte_slots, code5 ? code_bits : 5);
        const size_t code_view_words = static_cast<size_t>(num_data) * static_cast<size_t>(code_row_words);
        // the code view is written into the live compact buffer itself (the nibble view is not written while the
        // code view is valid, and EnsureNibbleView overwrites it): only where it takes fewer bytes than the nibble
        // rows it replaces, so it fits and no second view of the rows is allocated
        code5 = code5 && code_view_words * sizeof(uint32_t) <
                         static_cast<size_t>(total_byte_slots) * static_cast<size_t>(num_data) &&
                code_view_words * sizeof(uint32_t) <= compact_data_uint8_t_.Size();
        if (code5) {
          // the code table, and the code fill's own copy of the byte-slot tables for EnsureNibbleView: the shared
          // cuda_bs_* tables are rewritten by any later fill (the full view's, a prefill) while the nibbles may
          // still be pending
          if (code_bits == kCodeRadix) {
            // cuda_plan key pair_code_radix: each slot's entry followed by its cell count (the fill's radix), one
            // 16-bit load per slot
            std::vector<uint8_t> interleaved(2 * static_cast<size_t>(total_byte_slots));
            for (int k = 0; k < total_byte_slots; ++k) {
              interleaved[2 * static_cast<size_t>(k)] = code_table_h[k];
              interleaved[2 * static_cast<size_t>(k) + 1] = slot_cells_h[k];
            }
            code_table_h.swap(interleaved);
          }
          if (code5_table_.Size() < code_table_h.size()) {
            const size_t table_cap = FalcataPlan::Get().compact_prefill_dt ?
              std::max(code_table_h.size(), 2 * slot_cap) : code_table_h.size();
            code5_table_.Resize(table_cap);
          }
          if (code5_bs_src_nib0_.Size() < static_cast<size_t>(total_byte_slots)) {
            code5_bs_src_nib0_.Resize(slot_cap);
            code5_bs_src_nib1_.Resize(slot_cap);
            code5_bs_src_stride_nib_.Resize(slot_cap);
            code5_bs_dst_byte_.Resize(slot_cap);
            code5_bs_dst_stride_.Resize(slot_cap);
          }
          upload(code5_table_.RawData(), code_table_h.data(), code_table_h.size(), &pin_off);
          upload(code5_bs_src_nib0_.RawData(), bs_src_nib0_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
          upload(code5_bs_src_nib1_.RawData(), bs_src_nib1_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
          upload(code5_bs_src_stride_nib_.RawData(), bs_src_stride_nib_h.data(), sizeof(int) * total_byte_slots,
                 &pin_off);
          upload(code5_bs_dst_byte_.RawData(), bs_dst_byte_h.data(), sizeof(size_t) * total_byte_slots, &pin_off);
          upload(code5_bs_dst_stride_.RawData(), bs_dst_stride_h.data(), sizeof(int) * total_byte_slots, &pin_off);
        }
        if (FalcataDebug().diag) {
          Log::Info("compact fill: pair_code5 %s (%d byte slots, %d words per row, %s)",
                    code5 ? "on" : "off", total_byte_slots, code_row_words,
                    !code5 ? "no code" : code_bits == kCodeRadix ? "mixed radix, 6 codes per word" :
                    code_bits == 6 ? "6 bits per code" : "5 bits per code");
        }
        // cuda_plan key bagged_code_view: a bagged tree runs the fused fill only for the code view (its all-rows
        // histogram is not the bagged root's); where the view is not taken, the plain tiled fill below writes the
        // same nibble view without the discarded histogram
        const bool fused_launch = code5 || !fused_root_code_view_only_;
        if (FalcataDebug().diag && !fused_launch) {
          Log::Info("compact fill: bagged tree without the code view: plain tiled fill");
        }
        if (fused_launch) {
          FlushTreeStartMetaBatch();  // cuda_plan key tree_meta_batch: the fill reads the batched metadata
          bool code5_written = false;
          fused_root = LaunchFillCompactData4BitTiledRootHistKernel(
            stream,
            // the same source as the plain tiled fill below: the column-major store (colmajor_direct's compact
            // regime, or colmajor_fill's copy), else the row-major matrix through the one accessor
            colmajor_pad_ > 0 ? StoreBin() : RowMajorBin<uint8_t>(),
            dst,
            cuda_bs_src_nib0_.RawData(),
            cuda_bs_src_nib1_.RawData(),
            cuda_bs_dst_byte_.RawData(),
            cuda_bs_dst_stride_.RawData(),
            total_byte_slots,
            num_data,
            fused_root_meta_.RawData(),
            reinterpret_cast<const uint32_t*>(fused_root_meta_.RawData() +
                                              2 * static_cast<size_t>(total_byte_slots)),
            num_local_bins,
            // slot-major block histogram rows: every column's nibbles lie below the widest span
            FalcataPlan::Get().root_hist_slot_major ? max_span : 0,
            // each block's tiles a grid apart, so the resident blocks stage neighbouring tiles of every column
            FalcataPlan::Get().root_hist_tile_stride,
            // one partition: stage the tile as a byte copy of its output run, written with aligned vector copies
            FalcataPlan::Get().root_hist_run_copy,
            word_prefetch,
            // L2 lead for the word path: the tile after the next one prefetched into L2
            word_prefetch && FalcataPlan::Get().root_hist_l2_prefetch,
            // the packed per-block row bound of the gradients as discretized (the effective quant bins, which the
            // learner may raise above the configured count), exactly the construct's 65534 / bins rule
            65534 / std::max(1, num_grad_quant_bins_),
            reinterpret_cast<const int32_t*>(cuda_gradients_),
            fused_root_request_16bit_,
            fused_root_scratch_.RawData(),
            static_cast<size_t>(num_total_bin_) * sizeof(hist_t),
            code5 ? reinterpret_cast<uint32_t*>(compact_data_uint8_t_.RawData()) : nullptr,
            code5 ? code5_table_.RawDataReadOnly() : nullptr,
            code_row_words,
            code5 ? code_bits : 0,
            &code5_written);
          // cuda_plan key bagged_code_view: the histogram of every row is not the bagged root's; only the code view
          // is kept
          fused_root_ready_ = fused_root && !fused_root_code_view_only_;
          fused_root_bits16_ = fused_root_request_16bit_;
          code5_valid_ = fused_root && code5_written;
          code5_row_words_ = code_row_words;
          // only a valid width is stored (code_bits is 0 where the view is not taken): every reader evaluates
          // Code5RowWords(row bytes, code5_bits_), which divides by Code5CodesPerWord(code5_bits_)
          code5_bits_ = code5 ? code_bits : 5;
          CHECK(code5_bits_ == 5 || code5_bits_ == 6 || code5_bits_ == kCodeRadix);
          nibble_pending_ = code5_valid_;
          nibble_pending_slots_ = total_byte_slots;
          nibble_pending_src_ = fill_src;
          nibble_pending_stream_ = stream;
        } else {
          fused_root_ready_ = false;
        }
      }
    }
    if (!fused_root) {
    FlushTreeStartMetaBatch();  // cuda_plan key tree_meta_batch
    LaunchFillCompactData4BitKernel(
      stream,
      colmajor_pad_ > 0 ? StoreBin() : RowMajorBin<uint8_t>(),
      dst,
      cuda_bs_src_nib0_.RawData(),
      cuda_bs_src_nib1_.RawData(),
      cuda_bs_src_stride_nib_.RawData(),
      cuda_bs_dst_byte_.RawData(),
      cuda_bs_dst_stride_.RawData(),
      total_byte_slots,
      num_data,
      tiled);
    }
  } else {
    // Build per-slot src/dst metadata host-side. Each compact slot has a fully
    // computed source byte offset and destination byte offset, so the kernel
    // does no per-thread partition lookups (massive win on this gather pattern).
    const bool use_cols = FalcataPlan::Get().colmajor_fill && !dense_8bit_col_ptrs_.empty();
    const int max_part_width = use_cols ? MaxPartitionWidth(compact_part_col_offsets, num_partitions) : 0;
    const int* part_offsets_d =
      (dst == compact_data_uint8_t_.RawData()) ? compact_feature_partition_column_index_offsets_.RawData() : nullptr;
    const bool use_run_cols = use_cols && part_offsets_d != nullptr && num_partitions > 0 &&
                              num_partitions <= 65535 && max_part_width > 0 && max_part_width <= 128;
    const std::vector<int>& src_part_stride_h = layout.src_part_stride;
    std::vector<const uint8_t*> slot_src_col_ptr_h;
    std::vector<uint8_t> slot_src_bit_type_h;
    std::vector<size_t> slot_src_byte_h;
    std::vector<int> slot_src_stride_h;
    std::vector<size_t> slot_dst_byte_h;
    std::vector<int> slot_dst_stride_h;
    if (use_cols) {
      slot_src_col_ptr_h.resize(total_compact);
      slot_src_bit_type_h.resize(total_compact);
    } else {
      slot_src_byte_h.resize(total_compact);
      slot_src_stride_h.resize(total_compact);
    }
    if (!use_run_cols) {
      slot_dst_byte_h.resize(total_compact);
      slot_dst_stride_h.resize(total_compact);
    }
    for (int s = 0; s < total_compact; ++s) {
      const int p = partition_for_compact_h[s];
      const int p_start = src_part_col_offsets[p];
      const int src_local = src_local_col_for_compact_h[s];
      if (use_cols) {
        slot_src_col_ptr_h[s] = dense_8bit_col_ptrs_[p_start + src_local];
        slot_src_bit_type_h[s] = dense_8bit_col_bit_types_[p_start + src_local];
      } else {
        const size_t src_p_byte = static_cast<size_t>(p_start) * static_cast<size_t>(num_data);
        slot_src_byte_h[s] = src_p_byte + static_cast<size_t>(src_local);
        slot_src_stride_h[s] = src_part_stride_h[p];
      }
      if (!use_run_cols) {
        const int compact_part_start = compact_part_col_offsets[p];
        const int compact_stride = compact_part_col_offsets[p + 1] - compact_part_start;
        const int compact_col_in_p = s - compact_part_start;
        const size_t compact_p_byte = static_cast<size_t>(compact_part_start) * static_cast<size_t>(num_data);
        slot_dst_byte_h[s] = compact_p_byte + static_cast<size_t>(compact_col_in_p);
        slot_dst_stride_h[s] = compact_stride;
      }
    }
    if (use_cols) {
      if (cuda_slot_src_col_ptr_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_src_col_ptr_.Resize(total_compact);
      }
      if (cuda_slot_src_bit_type_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_src_bit_type_.Resize(total_compact);
      }
      upload(cuda_slot_src_col_ptr_.RawData(), slot_src_col_ptr_h.data(),
             sizeof(const uint8_t*) * total_compact, &pin_off);
      upload(cuda_slot_src_bit_type_.RawData(), slot_src_bit_type_h.data(),
             sizeof(uint8_t) * total_compact, &pin_off);
      if (!use_run_cols) {
        if (cuda_slot_dst_byte_.Size() < static_cast<size_t>(total_compact)) {
          cuda_slot_dst_byte_.Resize(total_compact);
        }
        if (cuda_slot_dst_stride_.Size() < static_cast<size_t>(total_compact)) {
          cuda_slot_dst_stride_.Resize(total_compact);
        }
        upload(cuda_slot_dst_byte_.RawData(), slot_dst_byte_h.data(), sizeof(size_t) * total_compact, &pin_off);
        upload(cuda_slot_dst_stride_.RawData(), slot_dst_stride_h.data(), sizeof(int) * total_compact, &pin_off);
      }
      FlushTreeStartMetaBatch();  // cuda_plan key tree_meta_batch
      LaunchFillCompactDataFromColsKernel(
        stream,
        cuda_slot_src_col_ptr_.RawData(),
        cuda_slot_src_bit_type_.RawData(),
        dst,
        use_run_cols ? nullptr : cuda_slot_dst_byte_.RawData(),
        use_run_cols ? nullptr : cuda_slot_dst_stride_.RawData(),
        part_offsets_d,
        num_partitions,
        max_part_width,
        total_compact,
        num_data);
    } else {
      if (cuda_slot_src_byte_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_src_byte_.Resize(total_compact);
      }
      if (cuda_slot_src_stride_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_src_stride_.Resize(total_compact);
      }
      if (cuda_slot_dst_byte_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_dst_byte_.Resize(total_compact);
      }
      if (cuda_slot_dst_stride_.Size() < static_cast<size_t>(total_compact)) {
        cuda_slot_dst_stride_.Resize(total_compact);
      }
      upload(cuda_slot_src_byte_.RawData(), slot_src_byte_h.data(), sizeof(size_t) * total_compact, &pin_off);
      upload(cuda_slot_src_stride_.RawData(), slot_src_stride_h.data(), sizeof(int) * total_compact, &pin_off);
      upload(cuda_slot_dst_byte_.RawData(), slot_dst_byte_h.data(), sizeof(size_t) * total_compact, &pin_off);
      upload(cuda_slot_dst_stride_.RawData(), slot_dst_stride_h.data(), sizeof(int) * total_compact, &pin_off);
      FlushTreeStartMetaBatch();  // cuda_plan key tree_meta_batch
      // NOTE: a fused column-major second output here was measured SLOWER than
      // the tree learner's separate tile-transposed gather from the compact
      // matrix (the fill's slot-major warps write the column-major layout one
      // 32-byte sector per byte); keep the fill single-output.
      LaunchFillCompactDataKernel(
        stream,
        RowMajorBin<uint8_t>(),
        dst,
        cuda_slot_src_byte_.RawData(),
        cuda_slot_src_stride_.RawData(),
        cuda_slot_dst_byte_.RawData(),
        cuda_slot_dst_stride_.RawData(),
        total_compact,
        num_data,
        nullptr);
    }
  }
}

void CUDAHistogramConstructor::EnsureNibbleView() {
  if (!nibble_pending_) {
    return;
  }
  nibble_pending_ = false;
  // the nibble rows overwrite the code view in the same buffer: later constructs of this tree read the nibbles
  code5_valid_ = false;
  if (FalcataDebug().diag) {
    Log::Info("compact fill: pair_code5 nibble view materialized for another reader");
  }
  // the source the code fill read (the column-major store, kept for the whole tree)
  CHECK(nibble_pending_src_ == colmajor_bin());
  // the plain tiled fill the fused one replaced: same source and destination, the code fill's own byte-slot tables
  LaunchFillCompactData4BitKernel(
    nibble_pending_stream_,
    nibble_pending_src_,
    compact_data_uint8_t_.RawData(),
    code5_bs_src_nib0_.RawData(),
    code5_bs_src_nib1_.RawData(),
    code5_bs_src_stride_nib_.RawData(),
    code5_bs_dst_byte_.RawData(),
    code5_bs_dst_stride_.RawData(),
    nibble_pending_slots_,
    cuda_row_data_->num_data(),
    /*tiled=*/true);
}

void CUDAHistogramConstructor::PrefillNextCompactView(
    const std::vector<int8_t>& is_feature_used_bytree, const bool allow_code5) {
  prefill_valid_ = false;
  const FalcataPlan& plan = FalcataPlan::Get();
  if (!plan.compact_prefill_dt && !plan.compact_prefill) return;
  if (cuda_row_data_ == nullptr || view_mask_regime()) return;
  CompactLayout layout;
  if (!ScanCompactLayout(is_feature_used_bytree, &layout)) return;

  const std::vector<int>& src_part_col_offsets = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<int>& compact_part_col_offsets = layout.part_col_offsets;
  const std::vector<int>& src_local_col_for_compact_h = layout.src_local_col;
  const std::vector<int>& partition_for_compact_h = layout.partition_for_slot;
  const std::vector<int>& compact_packed_part_offsets = layout.packed_part_offsets;
  const int num_partitions = layout.num_partitions;
  const int total_compact = layout.total_compact;
  const int num_total_cols = src_part_col_offsets.back();
  const data_size_t num_data = cuda_row_data_->num_data();

  // Compute all next-tree host metadata while the current tree runs on the GPU!
  PrefillHostState next_host;
  next_host.is_4bit = layout.is_4bit;
  next_host.codec = layout.codec;
  next_host.row_interleave = layout.row_interleave;
  next_host.row_bytes = layout.packed_part_offsets.empty() ? 0 : layout.packed_part_offsets.back();
  next_host.total_compact = total_compact;
  std::vector<uint32_t> compact_col_meta_h;
  BuildCompactMetaHost(layout, &next_host.src_cols_host, &next_host.slot_byte_host,
                       &next_host.slot_stride_host, &next_host.slot_col_host,
                       &compact_col_meta_h, &next_host.pair_joint_max,
                       &next_host.pair_joint_total, &next_host.max_compact_per_p);

  std::vector<int> device_packed_offsets;
  if (layout.is_4bit) {
    device_packed_offsets = compact_packed_part_offsets;
    if (layout.row_interleave) {
      device_packed_offsets[0] = -compact_packed_part_offsets[num_partitions];
    }
  }

  // Helper to ensure both previous prefill and previous tree finished before reallocating any *_alt_ / prefill_* device buffer.
  auto sync_before_realloc = [&]() {
    if (prefill_in_flight_) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(fill_done_event_alt_));
      prefill_in_flight_ = false;
      prefill_meta_pending_ = false;
    }
    if (prev_tree_done_recorded_) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(prev_tree_done_event_));
      prev_tree_done_recorded_ = false;
    }
  };

  // Helper to query effective free VRAM (respecting UMA MemAvailable and FALCATA_DEBUG=vramfree=N test cap).
  auto get_free_vram = [&]() {
    size_t free_b = 0, total_b = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&free_b, &total_b));
    const int64_t cap_mib = FalcataDebug().vramfree_mib;
    if (cap_mib >= 0) {
      free_b = std::min(free_b, static_cast<size_t>(cap_mib) << 20);
    }
    return free_b;
  };
  constexpr size_t kPrefillHeadroom = size_t{128} << 20;

  // Ensure alt compact data buffer fits (opportunistic under tight VRAM so we never OOM or force mask fallback).
  const size_t alt_upper_bytes = CompactBufferUpperBound(layout);
  if (compact_data_uint8_t_alt_.Size() < layout.data_bytes) {
    const size_t free_b = get_free_vram();
    const size_t avail = free_b + compact_data_uint8_t_alt_.Size();
    size_t target_bytes = 0;
    if (avail >= alt_upper_bytes + kPrefillHeadroom) {
      target_bytes = alt_upper_bytes;
    } else if (avail >= layout.data_bytes + kPrefillHeadroom) {
      target_bytes = layout.data_bytes;
    } else {
      return;
    }
    sync_before_realloc();
    if (!compact_data_uint8_t_alt_.TryResizeDiscard(target_bytes)) {
      if (target_bytes == layout.data_bytes || !compact_data_uint8_t_alt_.TryResizeDiscard(layout.data_bytes)) {
        return;
      }
    }
  }

  // Ensure alt compact layout metadata buffers fit (non-fatal TryResizeDiscard; decline prefill cleanly on OOM).
  const size_t part_cap = static_cast<size_t>(num_partitions) + 1;
  const size_t meta_cap = std::max(compact_col_meta_h.size(), 4 * static_cast<size_t>(num_total_cols));
  if ((layout.is_4bit && compact_packed_partition_byte_offsets_alt_.Size() < device_packed_offsets.size()) ||
      compact_feature_partition_column_index_offsets_alt_.Size() < compact_part_col_offsets.size() ||
      compact_column_hist_offsets_alt_.Size() < compact_col_meta_h.size()) {
    const size_t need_meta_b =
      (layout.is_4bit ? part_cap * sizeof(int) : 0) + part_cap * sizeof(int) + meta_cap * sizeof(uint32_t);
    if (get_free_vram() < need_meta_b + kPrefillHeadroom) {
      return;
    }
    sync_before_realloc();
    if (layout.is_4bit && compact_packed_partition_byte_offsets_alt_.Size() < device_packed_offsets.size() &&
        !compact_packed_partition_byte_offsets_alt_.TryResizeDiscard(part_cap)) {
      return;
    }
    if (compact_feature_partition_column_index_offsets_alt_.Size() < compact_part_col_offsets.size() &&
        !compact_feature_partition_column_index_offsets_alt_.TryResizeDiscard(part_cap)) {
      return;
    }
    if (compact_column_hist_offsets_alt_.Size() < compact_col_meta_h.size() &&
        !compact_column_hist_offsets_alt_.TryResizeDiscard(meta_cap)) {
      return;
    }
  }

  // Build fill-specific host metadata and calculate exact pinned staging bytes needed BEFORE issuing any async copies.
  size_t total_pinned_bytes = 0;
  auto add_pin = [&](size_t bytes) {
    total_pinned_bytes = ((total_pinned_bytes + 15) & ~static_cast<size_t>(15)) + bytes;
  };
  if (layout.is_4bit) add_pin(sizeof(int) * device_packed_offsets.size());
  add_pin(sizeof(int) * compact_part_col_offsets.size());
  add_pin(sizeof(uint32_t) * compact_col_meta_h.size());

  // Codec fill vectors
  std::vector<size_t> col_nib_h, ws_dst_byte_h;
  std::vector<int> col_stride_h, ws_dst_stride_h, ws_first_col_h;
  std::vector<uint8_t> ws_ndig_h;
  int total_word_slots = 0;

  // 4-bit nibble / code5 fill vectors
  std::vector<size_t> bs_src_nib0_h, bs_src_nib1_h, bs_dst_byte_h;
  std::vector<int> bs_src_stride_nib_h, bs_dst_stride_h;
  std::vector<uint8_t> code_table_h;
  int total_byte_slots = 0;
  bool tiled = false;
  bool word_prefetch = false;
  bool code5 = false;
  int code_bits = 5;
  int code_row_words = 0;
  const uint8_t* fill_src_4bit = nullptr;

  // 8-bit fill vectors
  std::vector<const uint8_t*> slot_src_col_ptr_h;
  std::vector<uint8_t> slot_src_bit_type_h;
  std::vector<size_t> slot_src_byte_h, slot_dst_byte_h;
  std::vector<int> slot_src_stride_h, slot_dst_stride_h;
  const bool use_cols_8bit = FalcataPlan::Get().colmajor_fill && !dense_8bit_col_ptrs_.empty();
  const int prefill_max_part_width = use_cols_8bit ? MaxPartitionWidth(compact_part_col_offsets, num_partitions) : 0;
  const bool use_run_cols_8bit = use_cols_8bit && num_partitions > 0 && num_partitions <= 65535 &&
                                 prefill_max_part_width > 0 && prefill_max_part_width <= 128;

  if (layout.codec != PackCodecId::kNibble4) {
    const std::vector<int>& src_packed_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
    const int D = PackValuesPerWord(layout.codec);
    col_nib_h.resize(total_compact);
    col_stride_h.resize(total_compact);
    for (int s = 0; s < total_compact; ++s) {
      const int p = partition_for_compact_h[s];
      if (colmajor_direct_) {
        col_nib_h[s] = (static_cast<size_t>(src_part_col_offsets[p]) +
                        static_cast<size_t>(src_local_col_for_compact_h[s])) * colmajor_pad_;
        col_stride_h[s] = 1;
      } else {
        col_nib_h[s] = static_cast<size_t>(src_packed_offsets[p]) * static_cast<size_t>(num_data) * 2 +
          static_cast<size_t>(src_local_col_for_compact_h[s]);
        col_stride_h[s] = (src_packed_offsets[p + 1] - src_packed_offsets[p]) * 2;
      }
    }
    for (int p = 0; p < num_partitions; ++p) {
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_col_offsets[p];
      total_word_slots += (used_in_p + D - 1) / D;
    }
    ws_dst_byte_h.resize(total_word_slots);
    ws_dst_stride_h.resize(total_word_slots);
    ws_first_col_h.resize(total_word_slots);
    ws_ndig_h.resize(total_word_slots);
    int ws = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int part_start = compact_part_col_offsets[p];
      const int used_in_p = compact_part_col_offsets[p + 1] - part_start;
      const int width_p = compact_packed_part_offsets[p + 1] - compact_packed_part_offsets[p];
      const size_t dst_part_byte = static_cast<size_t>(compact_packed_part_offsets[p]) * static_cast<size_t>(num_data);
      const int num_words = (used_in_p + D - 1) / D;
      for (int w = 0; w < num_words; ++w) {
        ws_dst_byte_h[ws] = dst_part_byte + static_cast<size_t>(4 * w);
        ws_dst_stride_h[ws] = width_p;
        ws_first_col_h[ws] = part_start + w * D;
        ws_ndig_h[ws] = static_cast<uint8_t>(std::min(D, used_in_p - w * D));
        ++ws;
      }
    }
    CHECK_EQ(ws, total_word_slots);
    if (prefill_col_src_nib_base_.Size() < static_cast<size_t>(total_compact) ||
        prefill_ws_dst_byte_.Size() < static_cast<size_t>(total_word_slots)) {
      sync_before_realloc();
      if (prefill_col_src_nib_base_.Size() < static_cast<size_t>(total_compact)) {
        if (!prefill_col_src_nib_base_.TryResizeDiscard(num_total_cols) ||
            !prefill_col_src_stride_nib_.TryResizeDiscard(num_total_cols)) {
          return;
        }
      }
      if (prefill_ws_dst_byte_.Size() < static_cast<size_t>(total_word_slots)) {
        const size_t ws_cap = std::max<size_t>(total_word_slots, num_total_cols);
        if (!prefill_ws_dst_byte_.TryResizeDiscard(ws_cap) ||
            !prefill_ws_dst_stride_.TryResizeDiscard(ws_cap) ||
            !prefill_ws_first_col_.TryResizeDiscard(ws_cap) ||
            !prefill_ws_ndig_.TryResizeDiscard(ws_cap)) {
          return;
        }
      }
    }
    add_pin(sizeof(size_t) * total_compact);
    add_pin(sizeof(int) * total_compact);
    add_pin(sizeof(size_t) * total_word_slots);
    add_pin(sizeof(int) * total_word_slots);
    add_pin(sizeof(int) * total_word_slots);
    add_pin(sizeof(uint8_t) * total_word_slots);
  } else if (layout.is_4bit) {
    const std::vector<int>& src_packed_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
    for (int p = 0; p < num_partitions; ++p) {
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_col_offsets[p];
      total_byte_slots += (used_in_p + 1) >> 1;
    }
    bs_src_nib0_h.resize(total_byte_slots);
    bs_src_nib1_h.resize(total_byte_slots);
    bs_src_stride_nib_h.resize(total_byte_slots);
    bs_dst_byte_h.resize(total_byte_slots);
    bs_dst_stride_h.resize(total_byte_slots);
    int byte_slot = 0;
    for (int p = 0; p < num_partitions; ++p) {
      const int compact_part_start = compact_part_col_offsets[p];
      const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_start;
      const int dst_packed_width = layout.row_interleave ? compact_packed_part_offsets[num_partitions] :
        compact_packed_part_offsets[p + 1] - compact_packed_part_offsets[p];
      const size_t dst_part_byte = layout.row_interleave ? static_cast<size_t>(compact_packed_part_offsets[p]) :
        static_cast<size_t>(compact_packed_part_offsets[p]) * static_cast<size_t>(num_data);
      const size_t src_part_nib = static_cast<size_t>(src_packed_offsets[p]) * static_cast<size_t>(num_data) * 2;
      const int src_stride_nib = (src_packed_offsets[p + 1] - src_packed_offsets[p]) * 2;
      for (int m = 0; m < ((used_in_p + 1) >> 1); ++m) {
        const int s0 = compact_part_start + 2 * m;
        if (colmajor_pad_ > 0) {
          const size_t c0 = static_cast<size_t>(src_part_col_offsets[p]) +
            static_cast<size_t>(src_local_col_for_compact_h[s0]);
          bs_src_nib0_h[byte_slot] = c0 * colmajor_pad_;
          bs_src_nib1_h[byte_slot] = (2 * m + 1) < used_in_p ?
            (static_cast<size_t>(src_part_col_offsets[p]) +
             static_cast<size_t>(src_local_col_for_compact_h[s0 + 1])) * colmajor_pad_ :
            ~static_cast<size_t>(0);
          bs_src_stride_nib_h[byte_slot] = 1;
        } else {
          bs_src_nib0_h[byte_slot] = src_part_nib + static_cast<size_t>(src_local_col_for_compact_h[s0]);
          bs_src_nib1_h[byte_slot] = (2 * m + 1) < used_in_p ?
            src_part_nib + static_cast<size_t>(src_local_col_for_compact_h[s0 + 1]) :
            ~static_cast<size_t>(0);
          bs_src_stride_nib_h[byte_slot] = src_stride_nib;
        }
        bs_dst_byte_h[byte_slot] = dst_part_byte + static_cast<size_t>(m);
        bs_dst_stride_h[byte_slot] = dst_packed_width;
        ++byte_slot;
      }
    }
    CHECK_EQ(byte_slot, total_byte_slots);
    tiled = CompactFill4BitTiledEligible(bs_src_nib0_h, bs_src_nib1_h, bs_src_stride_nib_h,
                                         bs_dst_byte_h, bs_dst_stride_h);
    next_host.fill_tiled = tiled;
    next_host.fill_byte_slots = total_byte_slots;
    next_host.fill_partitions = num_partitions;
    fill_src_4bit = colmajor_pad_ > 0 ? StoreBin() : RowMajorBin<uint8_t>();

    // Check pair_code5 / pair_code_wide / pair_code_radix eligibility for prefilled code view
    // (kept aligned with live LaunchCompactFill's fused_root_hist + pair_code5 gate).
    if (plan.compact_prefill_dt && allow_code5 && tiled && use_quantized_grad_ &&
        plan.fused_root_hist && plan.pair_code5 && plan.pair_hist && plan.pair_hist_rows &&
        plan.colmajor_split && colmajor_bin() != nullptr && fill_src_4bit == colmajor_bin() &&
        layout.row_interleave && layout.codec == PackCodecId::kNibble4 &&
        next_host.pair_joint_total > 0 && total_byte_slots > 0 && total_byte_slots == next_host.row_bytes) {
      const DeviceLaunchLimits device_limits = CurrentDeviceLaunchLimits();
      code5 = static_cast<size_t>(next_host.pair_joint_total) * sizeof(int32_t) <= device_limits.shared_bytes_per_block &&
              total_byte_slots <= device_limits.max_threads_per_block;
      for (int k = 0; code5 && k < total_byte_slots; ++k) {
        code5 = bs_dst_byte_h[k] == static_cast<size_t>(k) && bs_dst_stride_h[k] == total_byte_slots;
      }
      if (code5) {
        code_table_h.resize(total_byte_slots);
        std::vector<uint8_t> slot_cells_h(total_byte_slots, 1);
        int max_cells = 0;
        bool odd_hi_ok = true;
        // Spans are already computed in compact_col_meta_h[total_compact .. 2*total_compact).
        for (int p = 0, k = 0; p < num_partitions; ++p) {
          const int compact_part_start = compact_part_col_offsets[p];
          const int used_in_p = compact_part_col_offsets[p + 1] - compact_part_start;
          for (int m = 0; m < ((used_in_p + 1) >> 1); ++m, ++k) {
            const bool has_hi = (2 * m + 1) < used_in_p;
            const int lo_span = static_cast<int>(compact_col_meta_h[total_compact + compact_part_start + 2 * m]);
            const int hi_span = has_hi ? static_cast<int>(compact_col_meta_h[total_compact + compact_part_start + 2 * m + 1]) : 1;
            max_cells = std::max(max_cells, lo_span * hi_span);
            slot_cells_h[k] = static_cast<uint8_t>(std::min(255, lo_span * hi_span));
            if (!((k % 6) % 2 == 0 || hi_span <= 7)) {
              odd_hi_ok = false;
            }
            code_table_h[k] = static_cast<uint8_t>(hi_span | (has_hi ? 32 : 0));
          }
        }
        int bits = 0;
        if (max_cells <= 32 && odd_hi_ok) {
          bits = 5;
        } else if (plan.pair_code_wide && max_cells <= 64) {
          bits = 6;
          if (plan.pair_code_radix &&
              4 * Code5RowWords(total_byte_slots, 6) < total_byte_slots &&
              Code5RowWords(total_byte_slots, kCodeRadix) < Code5RowWords(total_byte_slots, 6)) {
            bool halves_fit = true;
            for (int h = 0; halves_fit && 3 * h < total_byte_slots; ++h) {
              uint32_t cells = 1;
              for (int j = 3 * h; j < std::min(3 * h + 3, total_byte_slots); ++j) {
                cells *= slot_cells_h[j];
              }
              halves_fit = cells <= kCodeRadixHalfCells;
            }
            if (halves_fit) {
              bits = kCodeRadix;
            }
          }
        }
        code5 = bits > 0;
        code_bits = code5 ? bits : 5;
        code_row_words = Code5RowWords(total_byte_slots, code_bits);
        const size_t code_view_bytes = static_cast<size_t>(num_data) * static_cast<size_t>(code_row_words) * sizeof(uint32_t);
        code5 = code5 &&
                code_view_bytes < static_cast<size_t>(total_byte_slots) * static_cast<size_t>(num_data) &&
                code_view_bytes <= compact_data_uint8_t_alt_.Size();
        if (code5 && code_bits == kCodeRadix) {
          std::vector<uint8_t> interleaved(2 * static_cast<size_t>(total_byte_slots));
          for (int k = 0; k < total_byte_slots; ++k) {
            interleaved[2 * static_cast<size_t>(k)] = code_table_h[k];
            interleaved[2 * static_cast<size_t>(k) + 1] = slot_cells_h[k];
          }
          code_table_h.swap(interleaved);
        }
        if (code5) {
          word_prefetch = plan.root_hist_prefetch && colmajor_pad_ > 0 && colmajor_pad_ % 8 == 0 &&
                          reinterpret_cast<uintptr_t>(StoreBin()) % 4 == 0;
          for (int i = 0; word_prefetch && i < total_byte_slots; ++i) {
            word_prefetch = bs_src_nib0_h[i] % colmajor_pad_ == 0 &&
                            (bs_src_nib1_h[i] == ~static_cast<size_t>(0) || bs_src_nib1_h[i] % colmajor_pad_ == 0);
          }
        }
      }
    }

    const size_t slot_cap = std::max<size_t>(total_byte_slots, (num_total_cols + num_partitions + 1) / 2);
    const bool need_prefill_bs = prefill_bs_src_nib0_.Size() < static_cast<size_t>(total_byte_slots);
    const bool need_code5_alt = code5 &&
      (code5_table_alt_.Size() < code_table_h.size() ||
       code5_bs_src_nib0_alt_.Size() < static_cast<size_t>(total_byte_slots));
    if (need_prefill_bs || need_code5_alt) {
      sync_before_realloc();
      if (need_prefill_bs) {
        if (!prefill_bs_src_nib0_.TryResizeDiscard(slot_cap) ||
            !prefill_bs_src_nib1_.TryResizeDiscard(slot_cap) ||
            !prefill_bs_src_stride_nib_.TryResizeDiscard(slot_cap) ||
            !prefill_bs_dst_byte_.TryResizeDiscard(slot_cap) ||
            !prefill_bs_dst_stride_.TryResizeDiscard(slot_cap)) {
          return;
        }
      }
      if (need_code5_alt) {
        if (code5_table_alt_.Size() < code_table_h.size() &&
            !code5_table_alt_.TryResizeDiscard(std::max(code_table_h.size(), 2 * slot_cap))) {
          return;
        }
        if (code5_bs_src_nib0_alt_.Size() < static_cast<size_t>(total_byte_slots)) {
          if (!code5_bs_src_nib0_alt_.TryResizeDiscard(slot_cap) ||
              !code5_bs_src_nib1_alt_.TryResizeDiscard(slot_cap) ||
              !code5_bs_src_stride_nib_alt_.TryResizeDiscard(slot_cap) ||
              !code5_bs_dst_byte_alt_.TryResizeDiscard(slot_cap) ||
              !code5_bs_dst_stride_alt_.TryResizeDiscard(slot_cap)) {
            return;
          }
        }
      }
    }
    add_pin(sizeof(size_t) * total_byte_slots);
    add_pin(sizeof(size_t) * total_byte_slots);
    add_pin(sizeof(int) * total_byte_slots);
    add_pin(sizeof(size_t) * total_byte_slots);
    add_pin(sizeof(int) * total_byte_slots);
    if (code5) {
      add_pin(code_table_h.size());
      add_pin(sizeof(size_t) * total_byte_slots);
      add_pin(sizeof(size_t) * total_byte_slots);
      add_pin(sizeof(int) * total_byte_slots);
      add_pin(sizeof(size_t) * total_byte_slots);
      add_pin(sizeof(int) * total_byte_slots);
    }
  } else {
    const std::vector<int>& src_part_stride_h = layout.src_part_stride;
    if (use_cols_8bit) {
      slot_src_col_ptr_h.resize(total_compact);
      slot_src_bit_type_h.resize(total_compact);
    } else {
      slot_src_byte_h.resize(total_compact);
      slot_src_stride_h.resize(total_compact);
    }
    if (!use_run_cols_8bit) {
      slot_dst_byte_h.resize(total_compact);
      slot_dst_stride_h.resize(total_compact);
    }
    for (int s = 0; s < total_compact; ++s) {
      const int p = partition_for_compact_h[s];
      const int p_start = src_part_col_offsets[p];
      const int src_local = src_local_col_for_compact_h[s];
      if (use_cols_8bit) {
        slot_src_col_ptr_h[s] = dense_8bit_col_ptrs_[p_start + src_local];
        slot_src_bit_type_h[s] = dense_8bit_col_bit_types_[p_start + src_local];
      } else {
        const size_t src_p_byte = static_cast<size_t>(p_start) * static_cast<size_t>(num_data);
        slot_src_byte_h[s] = src_p_byte + static_cast<size_t>(src_local);
        slot_src_stride_h[s] = src_part_stride_h[p];
      }
      if (!use_run_cols_8bit) {
        const int compact_part_start = compact_part_col_offsets[p];
        const int compact_stride = compact_part_col_offsets[p + 1] - compact_part_start;
        const int compact_col_in_p = s - compact_part_start;
        const size_t compact_p_byte = static_cast<size_t>(compact_part_start) * static_cast<size_t>(num_data);
        slot_dst_byte_h[s] = compact_p_byte + static_cast<size_t>(compact_col_in_p);
        slot_dst_stride_h[s] = compact_stride;
      }
    }
    if (use_cols_8bit) {
      const bool need_cols_meta =
        prefill_slot_src_col_ptr_.Size() < static_cast<size_t>(total_compact) ||
        prefill_slot_src_bit_type_.Size() < static_cast<size_t>(total_compact) ||
        (!use_run_cols_8bit && (prefill_slot_dst_byte_.Size() < static_cast<size_t>(total_compact) ||
                                prefill_slot_dst_stride_.Size() < static_cast<size_t>(total_compact)));
      if (need_cols_meta) {
        sync_before_realloc();
        if (!prefill_slot_src_col_ptr_.TryResizeDiscard(num_total_cols) ||
            !prefill_slot_src_bit_type_.TryResizeDiscard(num_total_cols) ||
            (!use_run_cols_8bit && (!prefill_slot_dst_byte_.TryResizeDiscard(num_total_cols) ||
                                    !prefill_slot_dst_stride_.TryResizeDiscard(num_total_cols)))) {
          return;
        }
      }
      add_pin(sizeof(const uint8_t*) * total_compact);
      add_pin(sizeof(uint8_t) * total_compact);
      if (!use_run_cols_8bit) {
        add_pin(sizeof(size_t) * total_compact);
        add_pin(sizeof(int) * total_compact);
      }
    } else {
      if (prefill_slot_src_byte_.Size() < static_cast<size_t>(total_compact) ||
          prefill_slot_src_stride_.Size() < static_cast<size_t>(total_compact) ||
          prefill_slot_dst_byte_.Size() < static_cast<size_t>(total_compact) ||
          prefill_slot_dst_stride_.Size() < static_cast<size_t>(total_compact)) {
        sync_before_realloc();
        if (!prefill_slot_src_byte_.TryResizeDiscard(num_total_cols) ||
            !prefill_slot_src_stride_.TryResizeDiscard(num_total_cols) ||
            !prefill_slot_dst_byte_.TryResizeDiscard(num_total_cols) ||
            !prefill_slot_dst_stride_.TryResizeDiscard(num_total_cols)) {
          return;
        }
      }
      add_pin(sizeof(size_t) * total_compact);
      add_pin(sizeof(int) * total_compact);
      add_pin(sizeof(size_t) * total_compact);
      add_pin(sizeof(int) * total_compact);
    }
  }

  // Wait for any previous prefill's KB-scale metadata H2D copy before touching prefill_pinned_.
  if (prefill_meta_pending_) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(prefill_meta_done_event_));
    prefill_meta_pending_ = false;
  }
  if (total_pinned_bytes > prefill_pinned_bytes_) {
    const size_t need = (total_pinned_bytes * 2 + 4095) & ~static_cast<size_t>(4095);
    void* fresh = nullptr;
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&fresh, need));
    if (prefill_pinned_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(prefill_pinned_));
    }
    prefill_pinned_ = fresh;
    prefill_pinned_bytes_ = need;
  }

  // Order prefetch_stream_ after the previous tree's stream-0 / blocking-stream work
  // (which read the buffers that were just swapped into *_alt_).
  if (prev_tree_done_recorded_) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(prefetch_stream_, prev_tree_done_event_, 0));
  }

  size_t pin_off = 0;
  auto stage_upload = [&](void* device_dst, const void* host_src, size_t bytes) {
    if (bytes == 0) return;
    pin_off = (pin_off + 15) & ~static_cast<size_t>(15);
    uint8_t* pin = static_cast<uint8_t*>(prefill_pinned_) + pin_off;
    std::memcpy(pin, host_src, bytes);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(device_dst, pin, bytes, cudaMemcpyHostToDevice, prefetch_stream_));
    pin_off += bytes;
  };

  // Upload alt compact layout metadata on prefetch_stream_ (completely disjoint from live metadata).
  if (layout.is_4bit) {
    stage_upload(compact_packed_partition_byte_offsets_alt_.RawData(), device_packed_offsets.data(),
                 sizeof(int) * device_packed_offsets.size());
  }
  stage_upload(compact_feature_partition_column_index_offsets_alt_.RawData(), compact_part_col_offsets.data(),
               sizeof(int) * compact_part_col_offsets.size());
  stage_upload(compact_column_hist_offsets_alt_.RawData(), compact_col_meta_h.data(),
               sizeof(uint32_t) * compact_col_meta_h.size());

  // Upload fill tables and launch the fill kernel on low-priority prefetch_stream_.
  if (layout.codec != PackCodecId::kNibble4) {
    stage_upload(prefill_col_src_nib_base_.RawData(), col_nib_h.data(), sizeof(size_t) * total_compact);
    stage_upload(prefill_col_src_stride_nib_.RawData(), col_stride_h.data(), sizeof(int) * total_compact);
    stage_upload(prefill_ws_dst_byte_.RawData(), ws_dst_byte_h.data(), sizeof(size_t) * total_word_slots);
    stage_upload(prefill_ws_dst_stride_.RawData(), ws_dst_stride_h.data(), sizeof(int) * total_word_slots);
    stage_upload(prefill_ws_first_col_.RawData(), ws_first_col_h.data(), sizeof(int) * total_word_slots);
    stage_upload(prefill_ws_ndig_.RawData(), ws_ndig_h.data(), sizeof(uint8_t) * total_word_slots);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(prefill_meta_done_event_, prefetch_stream_));
    prefill_meta_pending_ = true;
    LaunchFillCompactCodecKernel(
      prefetch_stream_, layout.codec,
      colmajor_direct_ ? StoreBin() : RowMajorBin<uint8_t>(),
      compact_data_uint8_t_alt_.RawData(),
      prefill_col_src_nib_base_.RawData(),
      prefill_col_src_stride_nib_.RawData(),
      prefill_ws_dst_byte_.RawData(),
      prefill_ws_dst_stride_.RawData(),
      prefill_ws_first_col_.RawData(),
      prefill_ws_ndig_.RawData(),
      total_word_slots,
      num_data);
  } else if (layout.is_4bit) {
    stage_upload(prefill_bs_src_nib0_.RawData(), bs_src_nib0_h.data(), sizeof(size_t) * total_byte_slots);
    stage_upload(prefill_bs_src_nib1_.RawData(), bs_src_nib1_h.data(), sizeof(size_t) * total_byte_slots);
    stage_upload(prefill_bs_src_stride_nib_.RawData(), bs_src_stride_nib_h.data(), sizeof(int) * total_byte_slots);
    stage_upload(prefill_bs_dst_byte_.RawData(), bs_dst_byte_h.data(), sizeof(size_t) * total_byte_slots);
    stage_upload(prefill_bs_dst_stride_.RawData(), bs_dst_stride_h.data(), sizeof(int) * total_byte_slots);
    if (code5) {
      stage_upload(code5_table_alt_.RawData(), code_table_h.data(), code_table_h.size());
      stage_upload(code5_bs_src_nib0_alt_.RawData(), bs_src_nib0_h.data(), sizeof(size_t) * total_byte_slots);
      stage_upload(code5_bs_src_nib1_alt_.RawData(), bs_src_nib1_h.data(), sizeof(size_t) * total_byte_slots);
      stage_upload(code5_bs_src_stride_nib_alt_.RawData(), bs_src_stride_nib_h.data(), sizeof(int) * total_byte_slots);
      stage_upload(code5_bs_dst_byte_alt_.RawData(), bs_dst_byte_h.data(), sizeof(size_t) * total_byte_slots);
      stage_upload(code5_bs_dst_stride_alt_.RawData(), bs_dst_stride_h.data(), sizeof(int) * total_byte_slots);
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(prefill_meta_done_event_, prefetch_stream_));
    prefill_meta_pending_ = true;

    bool code5_written = false;
    if (code5) {
      code5_written = LaunchFillCompactData4BitTiledCodeKernel(
        prefetch_stream_,
        fill_src_4bit,
        compact_data_uint8_t_alt_.RawData(),
        prefill_bs_src_nib0_.RawData(),
        prefill_bs_src_nib1_.RawData(),
        prefill_bs_dst_byte_.RawData(),
        prefill_bs_dst_stride_.RawData(),
        total_byte_slots,
        num_data,
        plan.root_hist_tile_stride,
        plan.root_hist_run_copy,
        word_prefetch,
        word_prefetch && plan.root_hist_l2_prefetch,
        reinterpret_cast<uint32_t*>(compact_data_uint8_t_alt_.RawData()),
        code5_table_alt_.RawDataReadOnly(),
        code_row_words,
        code_bits);
    }
    if (code5_written) {
      next_host.code5_valid = true;
      next_host.code5_row_words = code_row_words;
      next_host.code5_bits = code_bits;
      next_host.nibble_pending = true;
      next_host.nibble_pending_slots = total_byte_slots;
      next_host.nibble_pending_src = fill_src_4bit;
    } else {
      LaunchFillCompactData4BitKernel(
        prefetch_stream_,
        fill_src_4bit,
        compact_data_uint8_t_alt_.RawData(),
        prefill_bs_src_nib0_.RawData(),
        prefill_bs_src_nib1_.RawData(),
        prefill_bs_src_stride_nib_.RawData(),
        prefill_bs_dst_byte_.RawData(),
        prefill_bs_dst_stride_.RawData(),
        total_byte_slots,
        num_data,
        tiled);
    }
  } else if (use_cols_8bit) {
    stage_upload(prefill_slot_src_col_ptr_.RawData(), slot_src_col_ptr_h.data(),
                 sizeof(const uint8_t*) * total_compact);
    stage_upload(prefill_slot_src_bit_type_.RawData(), slot_src_bit_type_h.data(),
                 sizeof(uint8_t) * total_compact);
    if (!use_run_cols_8bit) {
      stage_upload(prefill_slot_dst_byte_.RawData(), slot_dst_byte_h.data(), sizeof(size_t) * total_compact);
      stage_upload(prefill_slot_dst_stride_.RawData(), slot_dst_stride_h.data(), sizeof(int) * total_compact);
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(prefill_meta_done_event_, prefetch_stream_));
    prefill_meta_pending_ = true;
    LaunchFillCompactDataFromColsKernel(
      prefetch_stream_,
      prefill_slot_src_col_ptr_.RawData(),
      prefill_slot_src_bit_type_.RawData(),
      compact_data_uint8_t_alt_.RawData(),
      use_run_cols_8bit ? nullptr : prefill_slot_dst_byte_.RawData(),
      use_run_cols_8bit ? nullptr : prefill_slot_dst_stride_.RawData(),
      compact_feature_partition_column_index_offsets_alt_.RawData(),
      num_partitions,
      prefill_max_part_width,
      total_compact,
      num_data);
  } else {
    stage_upload(prefill_slot_src_byte_.RawData(), slot_src_byte_h.data(), sizeof(size_t) * total_compact);
    stage_upload(prefill_slot_src_stride_.RawData(), slot_src_stride_h.data(), sizeof(int) * total_compact);
    stage_upload(prefill_slot_dst_byte_.RawData(), slot_dst_byte_h.data(), sizeof(size_t) * total_compact);
    stage_upload(prefill_slot_dst_stride_.RawData(), slot_dst_stride_h.data(), sizeof(int) * total_compact);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(prefill_meta_done_event_, prefetch_stream_));
    prefill_meta_pending_ = true;
    LaunchFillCompactDataKernel(
      prefetch_stream_,
      RowMajorBin<uint8_t>(),
      compact_data_uint8_t_alt_.RawData(),
      prefill_slot_src_byte_.RawData(),
      prefill_slot_src_stride_.RawData(),
      prefill_slot_dst_byte_.RawData(),
      prefill_slot_dst_stride_.RawData(),
      total_compact,
      num_data,
      nullptr);
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(fill_done_event_alt_, prefetch_stream_));
  prefill_in_flight_ = true;
  prefill_bitmap_ = is_feature_used_bytree;
  prefill_host_ = std::move(next_host);
  prefill_valid_ = true;
}

bool CUDAHistogramConstructor::ShouldPrefillCompactData(
    const bool root_is_every_row, const bool fused_root_shape) const {
  const FalcataPlan& plan = FalcataPlan::Get();
  if (plan.compact_prefill) {
    return true;
  }
  if (!plan.compact_prefill_dt || cuda_row_data_ == nullptr || view_mask_regime() || !use_compact_view_) {
    return false;
  }
  // Never split a used unbagged fused_root_hist into two DRAM passes (+192 MB read on saturated device_tree);
  // those trees keep the single-pass fused fill+root-hist with zero cross-stream overhead.
  if (compact_is_4bit_ && compact_codec_ == PackCodecId::kNibble4 && use_quantized_grad_ &&
      fused_root_shape && root_is_every_row && colmajor_pad_ > 0) {
    return false;
  }
  return true;
}

void CUDAHistogramConstructor::InvalidateCompactPrefill() {
  if (prefill_in_flight_) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(fill_done_event_alt_));
    prefill_in_flight_ = false;
    prefill_meta_pending_ = false;
  } else if (prefill_meta_pending_) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(prefill_meta_done_event_));
    prefill_meta_pending_ = false;
  }
  prefill_valid_ = false;
  compact_view_from_prefill_ = false;
}

bool CUDAHistogramConstructor::DrainCompactPrefillNoThrow() noexcept {
  bool drained = true;
  if (prefetch_stream_ != nullptr &&
      (prefill_in_flight_ || prefill_meta_pending_ || prefill_pinned_ != nullptr)) {
    // Synchronize the owned prefetch stream directly so even a partially submitted prefill
    // (where metadata copies were queued before fill_done_event_alt_ was recorded) is drained.
    const cudaError_t err = cudaStreamSynchronize(prefetch_stream_);
    if (err != cudaSuccess) {
      drained = false;
      CUDA_CLEANUP_NOTHROW(err);
    }
  } else if (prefill_in_flight_ && fill_done_event_alt_ != nullptr) {
    const cudaError_t err = cudaEventSynchronize(fill_done_event_alt_);
    if (err != cudaSuccess) {
      drained = false;
      CUDA_CLEANUP_NOTHROW(err);
    }
  } else if (prefill_meta_pending_ && prefill_meta_done_event_ != nullptr) {
    const cudaError_t err = cudaEventSynchronize(prefill_meta_done_event_);
    if (err != cudaSuccess) {
      drained = false;
      CUDA_CLEANUP_NOTHROW(err);
    }
  }
  prefill_in_flight_ = false;
  prefill_meta_pending_ = false;
  prefill_valid_ = false;
  compact_view_from_prefill_ = false;
  return drained;
}

void CUDAHistogramConstructor::RecordPrevTreeDone() {
  if (prev_tree_done_event_ == nullptr) return;
  CUDASUCCESS_OR_FATAL(cudaEventRecord(prev_tree_done_event_, 0));
  prev_tree_done_recorded_ = true;
}

void CUDAHistogramConstructor::WaitForCompactPrefillOnStream(cudaStream_t stream) {
  if (compact_view_from_prefill_ && fill_done_event_alt_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(stream, fill_done_event_alt_, 0));
  }
}

// Per-row-tile partials of the deterministic float-mode SPARSE construct (CUDAConstructHistogramSparse[GM]Deterministic
// Kernel): [pipeline][tile][2 * num_total_bin_]. det_tile_alloc_ is kept for every dataset, because the dense
// deterministic construct clamps its tile grid with it, but the buffer is only allocated when a sparse
// deterministic construct can run: non-quantized training on sparse row data. Otherwise it would be dead memory of
// kNumHistPipelines * kDetTileCap * 2 * sizeof(hist_t) = 8 KB per histogram bin (issue #534).
// Where it is allocated, it is held within kDetSparseTileBudget per pipeline: under the budget the tile count is
// det_tile_alloc_ as before (identical launches); above it fewer tiles of more rows (det_sparse_tile_cap_), which
// every sparse deterministic launch clamps its grid to and strides its region by. Without the budget a wide sparse
// dataset took 8 KB per histogram bin here (14 GiB at 1.7 million bins).
void CUDAHistogramConstructor::InitDeterministicTileScratch(const data_size_t num_data) {
  det_tile_alloc_ = std::min(kDetTileCap, (num_data + kDetRowsPerThread - 1) / kDetRowsPerThread);
  if (!use_quantized_grad_ && cuda_row_data_->is_sparse() && det_tile_alloc_ > 0 && num_total_bin_ > 0) {
    size_t budget = kDetSparseTileBudget;
    const char* env = std::getenv("FALCATA_TEST_DET_TILE_BUDGET_MB");
    if (env != nullptr && env[0] != '\0') {
      budget = static_cast<size_t>(std::max(0.0, std::atof(env)) * 1024.0 * 1024.0);
    }
    const size_t per_tile = static_cast<size_t>(2) * static_cast<size_t>(num_total_bin_) * sizeof(hist_t);
    det_sparse_tile_cap_ = static_cast<int>(
      std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(det_tile_alloc_), budget / per_tile)));
    if (det_sparse_tile_cap_ < det_tile_alloc_) {
      Log::Info("Deterministic sparse histogram construct: %d row tiles instead of %d (tile partials of %d bins "
                "capped at %.0f MB per pipeline)", det_sparse_tile_cap_, det_tile_alloc_, num_total_bin_,
                budget / 1048576.0);
    }
    // One region per histogram pipeline: pipelined pair-constructs run on
    // different pipeline streams, so a shared region would let one construct's
    // tiles overwrite another's before its merge reads them. Launches clamp
    // their tile grid to det_sparse_tile_cap_, so the buffer can never be
    // written past its end.
    cuda_det_tile_partials_.ResizeDiscard(static_cast<size_t>(kNumHistPipelines) * det_sparse_tile_cap_ * 2 *
                                          num_total_bin_);
  } else {
    det_sparse_tile_cap_ = 0;
    cuda_det_tile_partials_.Clear();
  }
}

// Slots span the full histogram; each pipeline owns a disjoint scratch region.
void CUDAHistogramConstructor::InitDeterministicDenseScratch() {
  const std::vector<uint32_t>& dense_part_offsets = cuda_row_data_->host_partition_hist_offsets();
  const uint32_t dense_stride = dense_part_offsets.empty() ? 0u : (dense_part_offsets.back() << 1);
  det_dense_slot_stride_ = dense_stride;
  if (!use_quantized_grad_ && dense_stride > 0) {
    const size_t per_row = static_cast<size_t>(dense_stride) * sizeof(hist_t);
    det_dense_dy_ = std::max(1, std::min<int>(kDetDenseDyCap,
        static_cast<int>(kDetDenseSlotBudget / (static_cast<size_t>(kDetTileCap) * per_row))));
    // The dy formula floors at 1; ultra-wide strides then need the TILE
    // count to yield instead, or the slab exceeds the budget kDetTileCap-fold.
    det_dense_tile_cap_ = std::max(1, std::min<int>(kDetTileCap,
        static_cast<int>(kDetDenseSlotBudget / (static_cast<size_t>(det_dense_dy_) * per_row))));
    // One region per histogram pipeline: pipelined pair-constructs run on
    // different pipeline streams, so a shared region would let one
    // construct's slot rows overwrite another's before its merge reads them
    // (same failure mode the sparse tile partials needed per-pipeline
    // regions for). Worst case 4x the slot budget.
    cuda_det_dense_slots_.Resize(static_cast<size_t>(kNumHistPipelines) * det_dense_tile_cap_ * det_dense_dy_ * dense_stride);
  } else {
    det_dense_dy_ = 0;
    det_dense_tile_cap_ = 0;
  }
}

void CUDAHistogramConstructor::ResizeLeafHistograms() {
  if (!keeps_leaf_histograms_) {
    cuda_hist_.Clear();
    return;
  }
  cuda_hist_.Resize(CUDAHistSlabElements(num_total_bin_, num_leaves_, num_hist_planes_));
  cuda_hist_.SetValue(0);
}

void CUDAHistogramConstructor::Init(const Dataset* train_data, TrainingShareStates* share_state) {
  ResizeLeafHistograms();

  cuda_feature_num_bins_.InitFromHostVector(feature_num_bins_);
  cuda_feature_hist_offsets_.InitFromHostVector(feature_hist_offsets_);
  cuda_feature_most_freq_bins_.InitFromHostVector(feature_most_freq_bins_);

  if (shared_row_data_ != nullptr) {
    // a forest slot (cuda_plan key forest_batched): the booster learner's constructor built it for the same data
    cuda_row_data_ = shared_row_data_;
  } else {
    cuda_row_data_.reset(new CUDARowData(train_data, share_state, gpu_device_id_, gpu_use_dp_));
    // colmajor_direct: no row-major matrix when the Dataset's columns can serve (the tree learner then builds a view)
    cuda_row_data_->RequestDense4BitColumnsOnly(FalcataPlan::Get().colmajor_fill && FalcataPlan::Get().colmajor_direct);
    cuda_row_data_->SetFeatureFraction(feature_fraction_);
    cuda_row_data_->Init(train_data, share_state);
  }
  InitDense8BitColPtrs(train_data);

  // Deterministic float-mode construct scratch (see ResetTrainingData; both
  // entry points size it because either can be the only one a flow calls).
  InitDeterministicTileScratch(train_data->num_data());
  InitDeterministicDenseScratch();
  // whether the device holds the fixed-point table, then the non-quantized constructs (nonquant_deterministic, or
  // nonquant_hist_cost's choice), which the fp32 layout below depends on
  InitNonquantFixed();
  DecideNonquantHistograms();

  {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu_device_id_ < 0 ? 0 : gpu_device_id_) == cudaSuccess &&
        prop.persistingL2CacheMaxSize > 0) {
      l2_persist_budget_ = std::min(static_cast<size_t>(prop.persistingL2CacheMaxSize),
                                    static_cast<size_t>(prop.l2CacheSize) * 2 / 3);
      l2_max_window_bytes_ = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
      if (FalcataPlan::Get().l2_policy && !use_quantized_grad_ && !skip_grad_l2_pin_) {
        // Reserve a persisting-L2 carve-out once; quantized training defers this to the first BeforeTrain
        // once partition_pack_gh has decided whether cuda_gradients_ will be randomly gathered.
        const size_t needed = static_cast<size_t>(num_data_) * 2 * sizeof(score_t);
        const size_t want = std::min(needed, l2_persist_budget_);
        if (want > 0) {
          l2_limit_attempted_ = true;
          if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want) == cudaSuccess) {
            l2_carveout_bytes_ = want;
          }
        }
      }
    }
  }
  int low_prio = 0, high_prio = 0;
  CUDASUCCESS_OR_FATAL(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
  if (FalcataPlan::Get().compact_prefill_dt && low_prio > high_prio) {
    // Higher scheduling priority for active histogram constructs than low-priority background prefill.
    cuda_stream_ = CUDACreateStreamWithPriorityOrFatal(cudaStreamDefault, low_prio - 1, __FILE__, __LINE__);
  } else {
    cuda_stream_ = CUDACreateStreamOrFatal(__FILE__, __LINE__);
  }
  // Register pipeline_streams_[0] immediately so ~CUDAHistogramConstructor() owns and releases
  // cuda_stream_ even if a subsequent stream/event creation throws (e.g. CUDA OOM).
  pipeline_streams_[0] = cuda_stream_;
  // Low-priority non-blocking side stream for the next-tree compact-view prefill: must not
  // synchronize with the legacy default stream or starve active tree kernels.
  prefetch_stream_ = CUDACreateStreamWithPriorityOrFatal(cudaStreamNonBlocking, low_prio, __FILE__, __LINE__);
  fill_done_event_alt_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  prefill_meta_done_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  prev_tree_done_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  compact_partition_hist_offsets_uploaded_ = false;
  // Lightweight (timing-disabled) events used to order the best split finder's
  // per-leaf kernels after histogram construction/subtraction without a device sync.
  // One (stream, event-pair) pipeline per concurrently-processed sibling pair.
  for (int p = 1; p < kNumHistPipelines; ++p) {
    pipeline_streams_[p] = CUDACreateStreamOrFatal(__FILE__, __LINE__);
  }
  for (int p = 0; p < kNumHistPipelines; ++p) {
    construct_done_events_[p] = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
    subtract_done_events_[p] = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  }
  pipeline_fanout_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);

  cuda_need_fix_histogram_features_.InitFromHostVector(need_fix_histogram_features_);
  cuda_need_fix_histogram_features_num_bin_aligned_.InitFromHostVector(need_fix_histogram_features_num_bin_aligend_);
  cuda_hybrid_construct_dim_y_.Resize(1);
  InitFixMFBMask();

  if (cuda_row_data_->NumLargeBinPartition() > 0) {
    int grid_dim_x = 0, grid_dim_y = 0, block_dim_x = 0, block_dim_y = 0;
    CalcConstructHistogramKernelDim(&grid_dim_x, &grid_dim_y, &block_dim_x, &block_dim_y, num_data_);
    const size_t buffer_size = static_cast<size_t>(grid_dim_y) * static_cast<size_t>(num_total_bin_);
    if (!use_quantized_grad_) {
      if (gpu_use_dp_) {
        // need to double the size of histogram buffer in global memory when using double precision in histogram construction
        cuda_hist_buffer_.Resize(buffer_size * 4);
      } else {
        cuda_hist_buffer_.Resize(buffer_size * 2);
      }
    } else {
      // use only half the size of histogram buffer in global memory when quantized training since each gradient and hessian takes only 2 bytes
      cuda_hist_buffer_.Resize(buffer_size);
    }
  }
  // The column-major fill source (cuda_plan key colmajor_fill) is not made here. Under colmajor_direct the tree
  // learner chooses the regime and its view is built from the Dataset's columns (ChooseViewRegime) at the end of its
  // Init; otherwise the tree learner calls InitColMajorFill before its second tree.
  colmajor_bin_.Clear();
  colmajor_pad_ = 0;
  full_view_.Clear();
  colmajor_direct_ = cuda_row_data_->dense_4bit_columns_only();
  InitSubByteDirect(train_data, share_state);
  InitCountConstruct();

  // one 16-byte-aligned int32 region of BitChangePairStride(num_total_bin_) entries per histogram pipeline
  // (the pairs of a level run concurrently on different pipeline streams and must not share the 64->32-bit
  // compaction scratch space); sized in hist_t (8 byte) units
  hist_buffer_for_num_bit_change_.Resize(
    std::max<size_t>(static_cast<size_t>(num_total_bin_) * 2,
                     BitChangeScratchEntries(kNumHistPipelines)));
}

// colmajor_direct. The column-major store colmajor_fill gathers from holds, byte for byte, the Dataset's 4-bit
// columns laid end to end (column c from nibble c * pad, even row in the low nibble), so it is uploaded from them
// and there is no row-major matrix to transpose. The device keeps ONE copy of the bin matrix, in the layout the
// training regime reads:
//  - compact regime (low feature_fraction): the store; every tree fills its compact view of the sampled columns
//    from it. A reader that needs every column in the row-major layout (a tree that samples every column, a split
//    view the compact matrix cannot serve) gets the full view, filled from the store and kept while trees use it.
//  - mask regime (high feature_fraction): the full view, the compact view of every column (the row-major matrix's
//    bytes and layout), filled once from the Dataset's columns a staging chunk at a time, with no store; no tree
//    copies anything, the kernels apply the per-tree sample through their column masks.
// INVARIANT (quantized training): both regimes feed every kernel the same bin values for the same sampled columns,
// and the quantized histograms are integer sums (order-invariant), so a tree trains to the same bytes in either
// regime. Switching regimes between trees -- a feature_fraction change does -- is therefore legal at any tree and
// never changes the model (tests/cpp_tests/test_colmajor_direct.cpp
// checks it). Float histograms are not order-invariant: non-quantized training takes the mask regime only where every
// tree samples every column (the same kernels either way), see ViewMaskWanted.
// The tree learner chooses (ChooseViewRegime: FalcataPlan::view_mode / view_mask_ff / view_pair_rule, the memory
// check) at the end of its Init, on ResetTrainingData and when ResetConfig changes feature_fraction;
// the row data only says whether the direct build applies.
bool CUDAHistogramConstructor::ViewMaskWanted() const {
  const FalcataPlan& plan = FalcataPlan::Get();
  if (plan.view_mode == FalcataPlan::kViewModeCompact) {
    return false;
  }
  if (plan.view_mode == FalcataPlan::kViewModeMask) {
    return true;
  }
  if (!use_quantized_grad_) {
    // float histograms: the full-matrix kernels group rows by the partition's column count, so under a strict column
    // sample they sum in another order than the compact view's (the last bits of the model move); only a training in
    // which every tree samples every column runs the same kernels in both regimes
    return SampledColumns() >= static_cast<size_t>(cuda_row_data_->host_feature_partition_column_index_offsets().back());
  }
  if (!CompactQuantEnabled()) {
    return true;  // compact_quant:off: no tree builds a compact view, so the store would serve nothing
  }
  if (ViewFraction() < plan.view_mask_ff) {
    // cuda_plan key view_pair_rule below the threshold, from ff kViewPairRuleLowFF up: where the pair-joint
    // construct cannot serve the compact view, both regimes run the per-column construct, and what decides is whether
    // the masked full matrix fits one column per thread: with every partition at most NUM_THREADS_PER_BLOCK columns
    // it does, and the compact view only adds its per-tree fill, so mask (1M x 1500, 13 to 16 bins, whose bin budget
    // caps partitions at 384-472 columns: mask 4.8-5.5 vs compact 5.8-6.1 ms per round at 0.5, 6.1-6.9 vs 8.5-8.8 at
    // 0.7); with wider partitions the full matrix takes two columns per thread and the compact view's narrower rows
    // win (10 and 12 bins, 512-614-column partitions: compact 6.0 / 5.9 vs mask 9.2 / 10.7 at 0.5; the NaN Numerai
    // cell at 0.7: 114.6 vs 138.6), so compact as before. Below kViewPairRuleLowFF compact always wins.
    if (!plan.view_pair_rule || ViewFraction() < kViewPairRuleLowFF) {
      return false;
    }
    const std::vector<int>& part_cols = cuda_row_data_->host_feature_partition_column_index_offsets();
    int widest = 0;
    for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
      widest = std::max(widest, part_cols[p + 1] - part_cols[p]);
    }
    return widest <= NUM_THREADS_PER_BLOCK && !PairJointServesView();
  }
  // cuda_plan key view_pair_rule: above the threshold the compact regime still wins where the pair-joint construct
  // reads its view (numerai ff 0.95: 89 vs 125 ms per round) and loses where the trees fall back to the per-column
  // construct (ff 0.99: 166 vs 121); a training that samples every column builds no compact view at all
  const size_t num_columns = static_cast<size_t>(cuda_row_data_->host_feature_partition_column_index_offsets().back());
  return !(plan.view_pair_rule && SampledColumns() < num_columns && PairJointServesView());
}

size_t CUDAHistogramConstructor::SampledColumns() const {
  // ColSampler samples round(F x feature_fraction) of the F features (at least one); a column carries at least one
  const size_t num_columns = static_cast<size_t>(cuda_row_data_->host_feature_partition_column_index_offsets().back());
  const int sampled_features =
    std::max(std::min(1, num_features_), static_cast<int>(Common::RoundInt(num_features_ * ViewFraction())));
  return std::min(num_columns, static_cast<size_t>(sampled_features));
}

double CUDAHistogramConstructor::ViewFraction() const {
  return (feature_fraction_ > 0.0 && feature_fraction_ < 1.0) ? feature_fraction_ : 1.0;
}

CUDAHistogramConstructor::CompactRegimeBytes CUDAHistogramConstructor::CompactRegimeNeed(
    const bool one_byte_split_view) const {
  CompactRegimeBytes need;
  const std::vector<int>& part_cols = cuda_row_data_->host_feature_partition_column_index_offsets();
  const size_t num_data = static_cast<size_t>(num_data_);
  const size_t num_columns = static_cast<size_t>(part_cols.back());
  const size_t num_partitions = part_cols.size() - 1;
  need.store = num_columns * ColMajorStoreStride(cuda_row_data_->colmajor_column_bytes());
  // The compact view (ScanCompactLayout's arithmetic): a partition's s_p sampled columns take ceil(s_p / 2) bytes
  // per row, at most (S + P) / 2 rounded up over the P partitions for S sampled columns.
  const size_t sampled = SampledColumns();
  need.view = std::min(cuda_row_data_->dense_4bit_bytes(), (sampled + num_partitions + 1) / 2 * num_data);
  if (FalcataPlan::Get().compact_prefill) {
    need.view *= 2;  // the next tree's view, filled on the side
  }
  // the tree learner's one-byte-per-value split view of the sampled columns, when it builds one (its own predicate,
  // CUDASingleGPUTreeLearner::BuildsOneByteSplitView)
  if (one_byte_split_view) {
    need.column_view = sampled * num_data;
  }
  return need;
}

size_t CUDAHistogramConstructor::HeldViewBytes() const {
  return colmajor_bin_.Size() + full_view_.Size() + compact_data_uint8_t_.Size() + compact_data_uint8_t_alt_.Size();
}

void CUDAHistogramConstructor::ChooseViewRegime(const size_t reserve_bytes, const bool one_byte_split_view,
                                                const bool trees_read_full_matrix, const char* why) {
  if (!colmajor_direct_) {
    return;
  }
  if (view_source_ != nullptr) {
    AdoptSourceViews(why);
    return;
  }
  const bool initial = colmajor_bin_.Size() == 0 && full_view_.Size() == 0;
  // Does the compact regime fit? Compare its sizes against QueryAvailableGPUMemory (cudaMemGetInfo on discrete
  // GPUs, capped by Linux MemAvailable - 1 GiB on integrated UMA hosts), plus what the views hold now (a regime
  // change frees them first), plus the reserve the tree learner computed. FALCATA_DEBUG=vramfree=N caps it for tests.
  const CompactRegimeBytes need = CompactRegimeNeed(one_byte_split_view);
  size_t free_b = 0, total_b = 0;
  CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&free_b, &total_b));
  const int64_t cap_mib = FalcataDebug().vramfree_mib;
  if (cap_mib >= 0) {
    free_b = std::min(free_b, static_cast<size_t>(cap_mib) << 20);
  }
  const size_t available = free_b + HeldViewBytes();
  compact_fits_ = need.total() + reserve_bytes <= available;
  LogDirectView("colmajor_direct: the compact regime needs store %zu + compact view %zu + split view %zu + reserve %zu "
                "MiB, %zu MiB available", ToMiB(need.store), ToMiB(need.view), ToMiB(need.column_view),
                ToMiB(reserve_bytes), available / kMiB);
  bool mask = ViewMaskWanted();
  const char* reason = why;
  const bool forced_compact = FalcataPlan::Get().view_mode == FalcataPlan::kViewModeCompact;
  if (!use_quantized_grad_) {
    // float histograms: the regime is the static rule's (ViewMaskWanted), never the memory check's, since the mask
    // regime would change the model under a strict column sample. The compact regime holds the store and the views
    // the row-major matrix held them next to before, so it needs no more memory than colmajor_direct:off.
    compact_fits_ = false;
  } else if (trees_read_full_matrix && !forced_compact) {
    // every tree's per-leaf construct reads the whole matrix row-major: the compact regime would hold the store and
    // the full view and fill a compact view nothing reads
    compact_fits_ = false;
    if (!mask) {
      mask = true;
      reason = "the per-leaf quantized construct reads every column";
    }
  }
  if (!mask && !compact_fits_ && !forced_compact && use_quantized_grad_) {
    LogDirectView("colmajor_direct: the compact regime does not fit (store %zu + compact view %zu + split view %zu + "
                  "reserve %zu MiB > %zu MiB available): mask regime", ToMiB(need.store), ToMiB(need.view),
                  ToMiB(need.column_view), ToMiB(reserve_bytes), available / kMiB);
    mask = true;
    reason = "the compact regime does not fit";
  }
  if (initial || mask != view_mask_) {
    if (mask) {
      EnterMaskRegime(reason);
    } else {
      EnterCompactRegime(reason);
    }
  }
}

namespace {
const char* ViewModeName() {
  switch (FalcataPlan::Get().view_mode) {
    case FalcataPlan::kViewModeCompact: return "compact";
    case FalcataPlan::kViewModeMask: return "mask";
    default: return "auto";
  }
}
}  // namespace

// Both transitions free the old layout before building the new one, so a switch peaks at one matrix (plus the
// mask fill's 256 MiB staging chunk).
void CUDAHistogramConstructor::EnterCompactRegime(const char* why) {
  InvalidateCompactPrefill();
  view_mask_ = false;
  // cuda_plan key pair_code5: the column-major store a pending nibble view would be written from is replaced
  code5_valid_ = false;
  nibble_pending_ = false;
  const size_t view_bytes = full_view_.Size();
  full_view_.Clear();
  const int num_columns = cuda_row_data_->host_feature_partition_column_index_offsets().back();
  const size_t column_bytes = cuda_row_data_->colmajor_column_bytes();
  const size_t column_stride = ColMajorStoreStride(column_bytes);
  const size_t bytes = static_cast<size_t>(num_columns) * column_stride;
  colmajor_bin_.ResizeDiscard(bytes);
  cuda_row_data_->UploadDense4BitColumnsColMajor(colmajor_bin_.RawData(), 0, num_columns, column_stride);
  if ((num_data_ & 1) != 0) {
    // the nibble past the last row: the Dataset's byte may hold anything, the transpose this replaces wrote 0
    LaunchClearColMajorPadNibbles(colmajor_bin_.RawData(), num_columns, column_stride, column_bytes);
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  colmajor_pad_ = 2 * column_stride;
  if (FalcataVerifyEnabled()) {
    cuda_row_data_->VerifyDense4BitColMajor(colmajor_bin_.RawDataReadOnly(), column_stride);
  }
  LogDirectView("colmajor_direct: compact regime (%s; feature_fraction %g, view_mode %s, view_mask_ff %g): "
                "column-major store built from the Dataset's columns, %d columns (%zu MiB); no row-major matrix on "
                "the device%s", why, feature_fraction_, ViewModeName(), FalcataPlan::Get().view_mask_ff, num_columns,
                ToMiB(bytes), view_bytes > 0 ? "; full view released" : "");
}

void CUDAHistogramConstructor::EnterMaskRegime(const char* why) {
  InvalidateCompactPrefill();
  view_mask_ = true;
  const size_t store_bytes = colmajor_bin_.Size();
  colmajor_bin_.Clear();
  colmajor_pad_ = 0;
  // no tree builds a compact view in this regime: its buffers go too (with them any pair_code5 code view and its
  // pending nibble view, whose source store is released above)
  compact_data_uint8_t_.Clear();
  compact_data_uint8_t_alt_.Clear();
  code5_valid_ = false;
  nibble_pending_ = false;
  full_view_.Clear();
  FillFullViewFromColumns();
  if (FalcataVerifyEnabled()) {
    cuda_row_data_->VerifyDense4BitRowMajor(full_view_.RawDataReadOnly(), "full view filled from the Dataset's columns");
  }
  LogDirectView("colmajor_direct: mask regime (%s; feature_fraction %g, view_mode %s, view_mask_ff %g): full view "
                "filled from the Dataset's columns (%zu MiB); no column-major store on the device%s", why,
                feature_fraction_, ViewModeName(), FalcataPlan::Get().view_mask_ff, ToMiB(full_view_.Size()),
                store_bytes > 0 ? "; column-major store released" : "");
}

CUDAHistogramConstructor::CompactLayout CUDAHistogramConstructor::FullLayout() const {
  const std::vector<int>& part_cols = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<uint32_t>& col_hist_offsets = cuda_row_data_->host_column_hist_offsets();
  CompactLayout layout;
  layout.num_partitions = static_cast<int>(part_cols.size()) - 1;
  layout.part_col_offsets = part_cols;
  for (int p = 0; p < layout.num_partitions; ++p) {
    layout.src_part_stride.push_back(part_cols[p + 1] - part_cols[p]);
    for (int c = part_cols[p]; c < part_cols[p + 1]; ++c) {
      layout.src_local_col.push_back(c - part_cols[p]);
      layout.partition_for_slot.push_back(p);
      layout.col_hist_offsets.push_back(col_hist_offsets[c]);
    }
  }
  layout.total_compact = part_cols.back();
  layout.is_4bit = true;
  layout.codec = PackCodecId::kNibble4;
  layout.packed_part_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
  layout.data_bytes = cuda_row_data_->dense_4bit_bytes();
  return layout;
}

void CUDAHistogramConstructor::FillFullViewFromStore() {
  const CompactLayout layout = FullLayout();
  full_view_.ResizeDiscard(layout.data_bytes);
  // the compact fill of every column, reading the store (colmajor_pad_ > 0)
  LaunchCompactFill(layout, full_view_.RawData(), cuda_stream_, /*async_meta=*/false);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(cuda_stream_));
}

void CUDAHistogramConstructor::FillFullViewFromColumns() {
  // The same 4-bit fill kernel as the compact fill, reading a staging slice of the store instead of the whole
  // store: per partition, chunks of an even number of columns are uploaded column-major into the staging buffer
  // and their byte slots (column pairs 2m, 2m + 1) written into the full view. The full view and one staging
  // chunk are the only device allocations, so the mask regime never holds two copies of the matrix.
  const std::vector<int>& part_cols = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<int>& packed = cuda_row_data_->host_packed_partition_byte_offsets();
  const size_t column_bytes = cuda_row_data_->colmajor_column_bytes();
  const size_t pad = 2 * column_bytes;
  const size_t num_data = static_cast<size_t>(num_data_);
  full_view_.ResizeDiscard(cuda_row_data_->dense_4bit_bytes());
  constexpr size_t kStagingBytes = size_t{256} << 20;
  const int chunk_columns = std::max(2, static_cast<int>(kStagingBytes / column_bytes) & ~1);
  int widest = 0;
  for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
    widest = std::max(widest, part_cols[p + 1] - part_cols[p]);
  }
  const int staged_columns = std::min(chunk_columns, widest);
  CUDAVector<uint8_t> staging(static_cast<size_t>(staged_columns) * column_bytes);
  const size_t kNone = ~static_cast<size_t>(0);
  std::vector<size_t> nib0, nib1, dst_byte;
  std::vector<int> stride_nib, dst_stride;
  for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
    const int width = part_cols[p + 1] - part_cols[p];
    const int packed_width = packed[p + 1] - packed[p];
    for (int j0 = 0; j0 < width; j0 += chunk_columns) {
      const int j1 = std::min(width, j0 + chunk_columns);
      cuda_row_data_->UploadDense4BitColumnsColMajor(staging.RawData(), part_cols[p] + j0, part_cols[p] + j1);
      nib0.clear(); nib1.clear(); dst_byte.clear(); stride_nib.clear(); dst_stride.clear();
      // j0 is even and every chunk but a partition's last has an even width, so no byte slot straddles two chunks
      for (int m = j0 / 2; m < (j1 + 1) / 2; ++m) {
        nib0.push_back(static_cast<size_t>(2 * m - j0) * pad);
        nib1.push_back(2 * m + 1 < width ? static_cast<size_t>(2 * m + 1 - j0) * pad : kNone);
        stride_nib.push_back(1);
        dst_byte.push_back(static_cast<size_t>(packed[p]) * num_data + static_cast<size_t>(m));
        dst_stride.push_back(packed_width);
      }
      const int slots = static_cast<int>(nib0.size());
      if (cuda_bs_src_nib0_.Size() < static_cast<size_t>(slots)) {
        cuda_bs_src_nib0_.Resize(slots);
        cuda_bs_src_nib1_.Resize(slots);
        cuda_bs_src_stride_nib_.Resize(slots);
        cuda_bs_dst_byte_.Resize(slots);
        cuda_bs_dst_stride_.Resize(slots);
      }
      CopyFromHostToCUDADevice<size_t>(cuda_bs_src_nib0_.RawData(), nib0.data(), slots, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<size_t>(cuda_bs_src_nib1_.RawData(), nib1.data(), slots, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int>(cuda_bs_src_stride_nib_.RawData(), stride_nib.data(), slots, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<size_t>(cuda_bs_dst_byte_.RawData(), dst_byte.data(), slots, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int>(cuda_bs_dst_stride_.RawData(), dst_stride.data(), slots, __FILE__, __LINE__);
      LaunchFillCompactData4BitKernel(cuda_stream_, staging.RawDataReadOnly(), full_view_.RawData(),
                                      cuda_bs_src_nib0_.RawData(), cuda_bs_src_nib1_.RawData(),
                                      cuda_bs_src_stride_nib_.RawData(), cuda_bs_dst_byte_.RawData(),
                                      cuda_bs_dst_stride_.RawData(), slots, num_data_, /*tiled=*/false);
      // the next chunk overwrites the staging buffer and the slot metadata
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(cuda_stream_));
    }
  }
}

void CUDAHistogramConstructor::AdoptSourceViews(const char* why) {
  CHECK(view_source_->colmajor_direct_);
  InvalidateCompactPrefill();
  // cuda_plan key pair_code5: a pending nibble view refers to the store in force before
  code5_valid_ = false;
  nibble_pending_ = false;
  colmajor_bin_.Clear();
  full_view_.Clear();
  view_mask_ = view_source_->view_mask_;
  colmajor_pad_ = view_source_->colmajor_pad_;
  compact_fits_ = view_source_->compact_fits_;
  if (view_mask_) {
    // no tree builds a compact view in this regime (EnterMaskRegime)
    compact_data_uint8_t_.Clear();
    compact_data_uint8_t_alt_.Clear();
  }
  LogDirectView("colmajor_direct: the %s regime of the learner this one shares the views of (%s): its %s read in "
                "place", view_mask_ ? "mask" : "compact", why, view_mask_ ? "full view" : "column-major store");
}

void CUDAHistogramConstructor::FollowSourceViews() {
  if (BorrowsViews() &&
      (view_mask_ != view_source_->view_mask_ || colmajor_pad_ != view_source_->colmajor_pad_)) {
    AdoptSourceViews("the shared views changed");
  }
}

const uint8_t* CUDAHistogramConstructor::EnsureFullView(const char* reason) {
  if (!colmajor_direct_) {
    return RowMajorBin<uint8_t>();
  }
  full_view_used_ = true;
  if (BorrowsViews() && view_mask_) {
    return RowMajorBin<uint8_t>();  // the source's, resident in the mask regime
  }
  if (full_view_.Size() == 0) {
    if (colmajor_pad_ > 0) {
      FillFullViewFromStore();
    } else {
      FillFullViewFromColumns();
    }
    if (FalcataVerifyEnabled()) {
      cuda_row_data_->VerifyDense4BitRowMajor(full_view_.RawDataReadOnly(), "full view filled on demand");
    }
    LogDirectView("colmajor_direct: full view filled from the %s for %s (%zu MiB)",
                  colmajor_pad_ > 0 ? "column-major store" : "Dataset's columns", reason, ToMiB(full_view_.Size()));
  }
  return full_view_.RawDataReadOnly();
}

void CUDAHistogramConstructor::ReleaseUnusedFullView() {
  if (!colmajor_direct_ || view_mask_ || full_view_.Size() == 0 || full_view_used_) {
    return;
  }
  const size_t bytes = full_view_.Size();
  full_view_.Clear();
  LogDirectView("colmajor_direct: full view released (%zu MiB), this tree read only its compact view", ToMiB(bytes));
}

bool CUDAHistogramConstructor::ColMajorFillApplicable() const {
  return FalcataPlan::Get().colmajor_fill && cuda_row_data_ != nullptr && cuda_row_data_->is_4bit_packed() &&
         colmajor_pad_ == 0 && !colmajor_direct_;
}

// The column-major copy duplicates the 4-bit row matrix (one nibble per value) so the per-tree compact fill reads
// contiguous columns. It is optional: the fill reads the row-major matrix without it and writes the same bytes, so
// it must never be the allocation that makes training run out of memory. Three checks, each against free device
// memory as cudaMemGetInfo reports it (FALCATA_DEBUG=vramfree=N caps that figure, for tests):
//  1. before allocating, free >= copy + reserve, so an allocation that cannot fit is never asked for;
//  2. the allocation itself, through a non-fatal cudaMalloc (another process may have taken memory since);
//  3. after allocating, free >= reserve; otherwise the copy is released again.
// reserve_bytes is what training can still allocate after this point (the tree learner's
// ColMajorFillReserveBytes). A decline logs a warning with the figures; FALCATA_DEBUG=diag logs an engagement.
bool CUDAHistogramConstructor::InitColMajorFill(const size_t reserve_bytes) {
  if (!ColMajorFillApplicable()) {
    return false;
  }
  const std::vector<int>& part_cols = cuda_row_data_->host_feature_partition_column_index_offsets();
  const std::vector<int>& packed_offsets = cuda_row_data_->host_packed_partition_byte_offsets();
  const int num_columns = part_cols.back();
  const size_t pad = (static_cast<size_t>(num_data_) + 1) & ~static_cast<size_t>(1);
  const size_t bytes = static_cast<size_t>(num_columns) * (pad / 2);
  if (bytes == 0) {
    return false;
  }
  const int64_t cap_mib = FalcataDebug().vramfree_mib;
  const size_t cap = cap_mib >= 0 ? static_cast<size_t>(cap_mib) << 20 : std::numeric_limits<size_t>::max();
  auto free_bytes = [](size_t limit) {
    size_t free_b = 0, total_b = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&free_b, &total_b));
    return std::min(free_b, limit);
  };
  constexpr size_t kMiB = 1ULL << 20;
  const size_t free_before = free_bytes(cap);
  auto decline = [&](const char* reason) {
    Log::Warning("colmajor_fill: declined, %s (copy %zu MiB, reserve %zu MiB, free %zu MiB before the copy); "
                 "the per-tree fill reads the row-major matrix instead (same model, slower fill)",
                 reason, (bytes + kMiB - 1) / kMiB, (reserve_bytes + kMiB - 1) / kMiB, free_before / kMiB);
    return false;
  };
  if (free_before < bytes || free_before - bytes < reserve_bytes) {
    return decline("not enough free device memory");
  }
  if (!colmajor_bin_.TryResizeDiscard(bytes)) {
    return decline("the allocation failed");
  }
  const size_t free_after = free_bytes(cap > bytes ? cap - bytes : 0);
  if (free_after < reserve_bytes) {
    colmajor_bin_.Clear();
    return decline("free memory after the copy is below the reserve");
  }
  std::vector<size_t> base_h(num_columns);
  std::vector<int> stride_h(num_columns);
  for (int p = 0; p + 1 < static_cast<int>(part_cols.size()); ++p) {
    const size_t part_nib = static_cast<size_t>(packed_offsets[p]) * static_cast<size_t>(num_data_) * 2;
    const int stride_nib = (packed_offsets[p + 1] - packed_offsets[p]) * 2;
    for (int c = part_cols[p]; c < part_cols[p + 1]; ++c) {
      base_h[c] = part_nib + static_cast<size_t>(c - part_cols[p]);
      stride_h[c] = stride_nib;
    }
  }
  CUDAVector<size_t> d_base(num_columns);
  CUDAVector<int> d_stride(num_columns);
  CopyFromHostToCUDADevice<size_t>(d_base.RawData(), base_h.data(), num_columns, __FILE__, __LINE__);
  CopyFromHostToCUDADevice<int>(d_stride.RawData(), stride_h.data(), num_columns, __FILE__, __LINE__);
  // synchronizes: every later fill may read the copy
  LaunchTransposeToColMajorNibbleKernel(
    RowMajorBin<uint8_t>(), colmajor_bin_.RawData(),
    d_base.RawData(), d_stride.RawData(), num_columns, num_data_, pad);
  colmajor_pad_ = pad;
  const char* fmt = "colmajor_fill: engaged, %d columns (copy %zu MiB, reserve %zu MiB, free %zu MiB before the copy)";
  if (FalcataDebug().diag) {
    Log::Info(fmt, num_columns, (bytes + kMiB - 1) / kMiB, (reserve_bytes + kMiB - 1) / kMiB, free_before / kMiB);
  } else {
    Log::Debug(fmt, num_columns, (bytes + kMiB - 1) / kMiB, (reserve_bytes + kMiB - 1) / kMiB, free_before / kMiB);
  }
  return true;
}

// Upper bound on how much the compact view buffers can grow after the trees built so far. Every tree samples the
// same number of columns (num_compact_columns_), but how they fall into the feature partitions, and with the
// experimental pack codecs the codec, changes from tree to tree. The nibble layout is the widest 4-bit layout:
// ceil(c / 2) bytes per row for a partition's c sampled columns, at most (num_compact_columns_ + partitions) / 2
// over all partitions. ResizeDiscard frees a buffer before regrowing it, so the growth is that bound minus the
// current size, for the view and (compact_prefill) its double buffer.
size_t CUDAHistogramConstructor::CompactViewGrowthBytes() const {
  if (cuda_row_data_ == nullptr || !cuda_row_data_->is_4bit_packed() || num_compact_columns_ <= 0) {
    return 0;
  }
  const size_t num_partitions = cuda_row_data_->host_feature_partition_column_index_offsets().size() - 1;
  const size_t bound = (static_cast<size_t>(num_compact_columns_) + num_partitions + 1) / 2 *
                       static_cast<size_t>(num_data_);
  auto growth = [bound](size_t current) { return bound > current ? bound - current : 0; };
  const FalcataPlan& plan = FalcataPlan::Get();
  return growth(compact_data_uint8_t_.Size()) +
         ((plan.compact_prefill || plan.compact_prefill_dt) ? growth(compact_data_uint8_t_alt_.Size()) : 0);
}

size_t CUDAHistogramConstructor::BitChangeScratchGrowthBytes(const int max_pairs) const {
  if (!use_quantized_grad_) {
    return 0;
  }
  // ConstructHistogramsForLevel's Resize keeps the old block until the new one is allocated
  const size_t needed = BitChangeScratchEntries(max_pairs);
  return hist_buffer_for_num_bit_change_.Size() >= needed ? 0 : needed * sizeof(hist_t);
}

void CUDAHistogramConstructor::ConstructHistogramForLeaf(
  const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
  const CUDALeafSplitsStruct* /*cuda_larger_leaf_splits*/,
  const data_size_t global_num_data_in_smaller_leaf,
  const data_size_t global_num_data_in_larger_leaf,
  const data_size_t num_data_in_smaller_leaf,
  const data_size_t /*num_data_in_larger_leaf*/,
  const double sum_hessians_in_smaller_leaf,
  const double sum_hessians_in_larger_leaf,
  const uint8_t num_bits_in_histogram_bins) {
if ((global_num_data_in_smaller_leaf <= min_data_in_leaf_ || sum_hessians_in_smaller_leaf <= min_sum_hessian_in_leaf_) &&
    (global_num_data_in_larger_leaf <= min_data_in_leaf_ || sum_hessians_in_larger_leaf <= min_sum_hessian_in_leaf_)) {
    return;
  }
  if (num_data_in_smaller_leaf > 0) {
    LaunchConstructHistogramKernel(cuda_smaller_leaf_splits, num_data_in_smaller_leaf, num_bits_in_histogram_bins);
  }
  // Record completion on cuda_stream_ instead of a device-wide sync. The best split
  // finder (and NCCLReduceHistogram when multi-GPU is active) waits on this event
  // before reading the smaller-leaf histogram, so even a rank with 0 local rows
  // records the event cleanly and contributes its zeroed histogram slot.
  CUDASUCCESS_OR_FATAL(cudaEventRecord(construct_done_events_[active_pipeline_], current_stream()));
}

void CUDAHistogramConstructor::ConstructHistogramsForLevel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const data_size_t max_num_data_in_smaller_leaf,
  const bool any_pair_needs_bit_change_copy,
  const data_size_t* level_smaller_num_data,
  const bool defer_subtract,
  const bool use_fused_root) {
  // a fused root histogram serves only the root level, the first level construct of the tree
  fused_root_ready_ = false;
  if (num_pairs <= 0) {
    return;
  }
  if (use_quantized_grad_ && any_pair_needs_bit_change_copy) {
    // one 16-byte-aligned int32 region of BitChangePairStride(num_total_bin_) entries per pair
    // (BitChangeScratchEntries: hist_t storage units, half as many); only reached when a level
    // actually contains a >16-bit parent with a <=16-bit larger child
    const size_t needed = BitChangeScratchEntries(num_pairs);
    if (hist_buffer_for_num_bit_change_.Size() < needed) {
      hist_buffer_for_num_bit_change_.Resize(needed);
    }
  }
  global_timer.Start("CUDAHistogramConstructor::ConstructHistogramsForLevel");
  // The batched construct kernel routes each pair whose ACTUAL smaller leaf is
  // tiny (on-device check against SmallLeafRowThreshold(); non-quantized only)
  // to a direct global-atomic body that skips the shared-histogram zero+merge
  // dominating small leaves. The quantized path never takes it: its integer
  // shared-then-merge accumulation (and the covtype quant md5 lock) stays
  // byte-identical.
  if (use_fused_root) {
    // the root level, whose rows the fill already accumulated (ConsumeFusedRootHist)
    LaunchApplyFusedRootHistogram(pair_descs);
  } else {
    LaunchConstructHistogramBatchedKernel(pair_descs, num_pairs, max_num_data_in_smaller_leaf,
                                          level_smaller_num_data);
  }
  // (no construct_done event here: the batched find kernel only waits on the
  // subtract event below, and the per-pair path re-records its own events)
  if (defer_subtract) {
    // Multi-GPU: the caller all-reduces the smaller-leaf histograms and then
    // runs SubtractHistogramsForLevel. Record the construct completion so the
    // reduce stream can wait on it (the subtract event is NOT recorded yet).
    CUDASUCCESS_OR_FATAL(cudaEventRecord(construct_done_events_[0], cuda_stream_));
    global_timer.Stop("CUDAHistogramConstructor::ConstructHistogramsForLevel");
    return;
  }
  SubtractHistogramsForLevel(pair_descs, num_pairs, any_pair_needs_bit_change_copy);
  global_timer.Stop("CUDAHistogramConstructor::ConstructHistogramsForLevel");
}

void CUDAHistogramConstructor::ConstructHistogramsForLevelOnly(const CUDAHybridPairDescriptor* pair_descs,
                                                               const int num_pairs) {
  CHECK(device_level_state_ != nullptr);
  fused_root_ready_ = false;
  if (num_pairs <= 0) {
    return;
  }
  global_timer.Start("CUDAHistogramConstructor::ConstructHistogramsForLevel");
  LaunchConstructHistogramBatchedKernel(pair_descs, num_pairs, /*max_num_data_in_smaller_leaf=*/0,
                                        /*level_smaller_num_data=*/nullptr);
  global_timer.Stop("CUDAHistogramConstructor::ConstructHistogramsForLevel");
}

void CUDAHistogramConstructor::SubtractHistogramsForLevel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const bool any_pair_needs_bit_change_copy) {
  if (num_pairs <= 0) {
    return;
  }
  if (!use_quantized_grad_ && SmallLeafConstructEnabled()) {
    // fused fix + subtract: one launch, bit-identical to the sequential pair
    LaunchFixSubtractHistogramSmallLeafBatchedKernel(pair_descs, num_pairs);
  } else {
    LaunchSubtractHistogramBatchedKernel(pair_descs, num_pairs, any_pair_needs_bit_change_copy);
  }
  // the best split finder's batched find kernel waits on this event before reading
  // any of this level's histograms (construct/fix/subtract are stream-ordered here)
  CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[0], cuda_stream_));
}

void CUDAHistogramConstructor::FixOnlyHistogramsForLevel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs) {
  if (num_pairs <= 0) {
    return;
  }
  if (!need_fix_histogram_features_.empty()) {
    LaunchFixOnlyHistogramBatchedKernel(pair_descs, num_pairs);
  } else if (FalcataDebug().diag) {
    fprintf(stderr, "[hybrid-diag] final_level_sub_in_find: pairs=%d fix=none\n", num_pairs);
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[0], cuda_stream_));
}

void CUDAHistogramConstructor::InitFixMFBMask() {
  // mask over the 2 * num_total_bin_ histogram entries: 1 at the most-frequent-
  // bin gradient/hessian slots of the need-fix features (owned by the fused
  // small-leaf kernel's fix blocks), 0 everywhere else (subtract blocks)
  std::vector<uint8_t> host_mask(static_cast<size_t>(2 * num_total_bin_), 0);
  for (const int feature_index : need_fix_histogram_features_) {
    const size_t pos = (static_cast<size_t>(feature_hist_offsets_[feature_index]) +
                        static_cast<size_t>(feature_most_freq_bins_[feature_index])) << 1;
    host_mask[pos] = 1;
    host_mask[pos + 1] = 1;
  }
  cuda_fix_mfb_mask_.InitFromHostVector(host_mask);
  uint32_t widest_aligned = 0;
  for (const uint32_t num_bin_aligned : need_fix_histogram_features_num_bin_aligend_) {
    widest_aligned = std::max(widest_aligned, num_bin_aligned);
  }
  fix_subtract_masked_block_ = std::min<int>(FIX_HISTOGRAM_BLOCK_SIZE,
    std::max<int>(kFixSubtractMaskedMinBlock, static_cast<int>(widest_aligned)));

  all_feature_warp_fix_sub_ok_ = false;
  warp_fix_only_ok_ = false;
  if (use_quantized_grad_ && num_features_ > 0 && num_total_bin_ > 0) {
    int device = gpu_device_id_;
    if (device < 0) {
      if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        device = 0;
      }
    }
    int cc_major = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
      cudaGetLastError();
      cc_major = 0;
    }
    // On sm_80+ (L4, RTX 5090), large L2 makes 1-warp-per-feature win from 64+ features;
    // on sm < 80 (T4, 40 SMs), 256+ features are needed to fill SMs with 8-warp blocks.
    const int min_features = (cc_major >= 8) ? 64 : 256;
    warp_fix_only_ok_ = static_cast<int>(need_fix_histogram_features_.size()) >= min_features;
    if (num_features_ >= min_features &&
        static_cast<int>(feature_hist_offsets_.size()) >= num_features_ &&
        static_cast<int>(feature_num_bins_.size()) == num_features_ &&
        static_cast<int>(feature_most_freq_bins_.size()) == num_features_) {
      std::vector<uint8_t> need_fix_map(static_cast<size_t>(num_features_), 0);
      for (const int f : need_fix_histogram_features_) {
        if (f >= 0 && f < num_features_) {
          need_fix_map[static_cast<size_t>(f)] = 1;
        }
      }
      std::vector<uint32_t> host_info;
      host_info.reserve(static_cast<size_t>(num_features_) * 2);
      const uint32_t total_bins = static_cast<uint32_t>(num_total_bin_);
      uint32_t expected_start = feature_hist_offsets_[0];
      bool ok = expected_start <= 1u && expected_start <= total_bins;
      for (int f = 0; f < num_features_ && ok; ++f) {
        const uint32_t bin_start = feature_hist_offsets_[f];
        const uint32_t bin_end = (f + 1 < static_cast<int>(feature_hist_offsets_.size()))
            ? feature_hist_offsets_[f + 1]
            : total_bins;
        if (bin_start != expected_start || bin_end <= bin_start || bin_end > total_bins) {
          ok = false;
          break;
        }
        const uint32_t span = bin_end - bin_start;
        const uint32_t num_bin = feature_num_bins_[f];
        const uint32_t mfb = feature_most_freq_bins_[f];
        const bool nf = need_fix_map[static_cast<size_t>(f)] != 0;
        if (span > 256u || (nf && (num_bin == 0u || num_bin > span || mfb >= num_bin))) {
          ok = false;
          break;
        }
        host_info.push_back(bin_start);
        host_info.push_back((span - 1u) | (nf ? (((num_bin - 1u) << 8) | (mfb << 16) | (1u << 24)) : 0u));
        expected_start = bin_end;
      }
      if (ok && expected_start == total_bins) {
        cuda_all_feature_fix_sub_info_.InitFromHostVector(host_info);
        all_feature_warp_fix_sub_ok_ = true;
      }
    }
  }
  if (!all_feature_warp_fix_sub_ok_) {
    cuda_all_feature_fix_sub_info_.Clear();
  }
}

void CUDAHistogramConstructor::SubtractHistogramForLeaf(
  const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
  const CUDALeafSplitsStruct* cuda_larger_leaf_splits,
  const bool use_quantized_grad,
  const uint8_t parent_num_bits_in_histogram_bins,
  const uint8_t smaller_num_bits_in_histogram_bins,
  const uint8_t larger_num_bits_in_histogram_bins) {
  global_timer.Start("CUDAHistogramConstructor::ConstructHistogramForLeaf::LaunchSubtractHistogramKernel");
  LaunchSubtractHistogramKernel(cuda_smaller_leaf_splits, cuda_larger_leaf_splits, use_quantized_grad,
                                parent_num_bits_in_histogram_bins, smaller_num_bits_in_histogram_bins, larger_num_bits_in_histogram_bins);
  // Record completion on cuda_stream_; the best split finder waits on this
  // event before reading the larger-leaf (subtracted) histogram -- the only
  // ordering between the subtract and the FindBestSplits launches.
  CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[active_pipeline_], current_stream()));
  global_timer.Stop("CUDAHistogramConstructor::ConstructHistogramForLeaf::LaunchSubtractHistogramKernel");
}

// Quantized construct kernels accumulate a block's rows into PACKED int32
// shared-memory cells (hessian in the low 16 bits, gradient in the high 16;
// see ConstructDiscretizedHistogramDenseInner). A single bin of one block must
// therefore never receive more than 65534 / num_grad_quant_bins rows: the
// per-row quantized hessian is at most num_grad_quant_bins, so beyond that the
// hessian field overflows and carries into the gradient field (and the signed
// gradient field, at most num_grad_quant_bins / 2 per row, would overflow at
// the same row count). The historical sizing (NUM_DATA_PER_THREAD = 400 rows
// per thread) admits up to 400 * block_dim_y rows per block-bin, which is safe
// for the default 4 (and 8) gradient quantization bins but silently corrupts
// histograms at num_grad_quant_bins >= 16 on skewed features (observed as a
// catastrophic, scale-dependent AUC collapse on higgs at >= 2.2M rows).
// Returns the maximum safe rows-per-thread for the quantized path.
int CUDAHistogramConstructor::QuantConstructMaxRowsPerThread(const int block_dim_y) const {
  // single source shared with the graph controller and the device row-grouping
  // replica (cuda_histogram_constructor.hpp)
  return HybridQuantConstructMaxRowsPerThread(num_grad_quant_bins_, block_dim_y);
}

void CUDAHistogramConstructor::CalcConstructHistogramKernelDim(
  int* grid_dim_x,
  int* grid_dim_y,
  int* block_dim_x,
  int* block_dim_y,
  const data_size_t num_data_in_smaller_leaf) {
  // wide partitions (>504 cols): each thread covers two columns
  {
    const int cols = cuda_row_data_->max_num_column_per_partition();
    *block_dim_x = cols > NUM_THREADS_PER_BLOCK ? (cols + 1) / 2 : cols;
  }
  *block_dim_y = NUM_THREADS_PER_BLOCK / *block_dim_x;
  // packed-shared-hist row budget is per block (see HybridQuantConstructBlockDimY)
  *block_dim_y = HybridQuantConstructBlockDimY(
    *block_dim_y, use_quantized_grad_ ? num_grad_quant_bins_ : 0);
  *grid_dim_x = cuda_row_data_->num_feature_partitions();
  int rows_per_thread = NUM_DATA_PER_THREAD;
  if (use_quantized_grad_) {
    rows_per_thread = std::min(rows_per_thread, QuantConstructMaxRowsPerThread(*block_dim_y));
  }
  *grid_dim_y = std::max(min_grid_dim_y_,
    ((num_data_in_smaller_leaf + rows_per_thread - 1) / rows_per_thread + (*block_dim_y) - 1) / (*block_dim_y));
}

void CUDAHistogramConstructor::CalcConstructHistogramBatchedKernelDim(
  int* grid_dim_x,
  int* grid_dim_y,
  int* block_dim_x,
  int* block_dim_y,
  const data_size_t max_num_data_in_smaller_leaf,
  const int num_pairs) {
  // wide partitions (>504 cols): each thread covers two columns
  {
    const int cols = cuda_row_data_->max_num_column_per_partition();
    *block_dim_x = cols > NUM_THREADS_PER_BLOCK ? (cols + 1) / 2 : cols;
  }
  *block_dim_y = BatchedConstructThreads() / *block_dim_x;
  // packed-shared-hist row budget is per block (see HybridQuantConstructBlockDimY)
  *block_dim_y = HybridQuantConstructBlockDimY(
    *block_dim_y, use_quantized_grad_ ? num_grad_quant_bins_ : 0);
  *grid_dim_x = cuda_row_data_->num_feature_partitions();
  // The per-leaf sizing forces min_grid_dim_y_ y-blocks to saturate the device
  // for a SINGLE leaf; every active block, however, pays a fixed shared-hist
  // zero + global-merge cost, which dominates small leaves. In the batched
  // kernel the pair grid dimension already provides parallelism, so share the
  // saturation floor across pairs and otherwise cap the y-grid at
  // min_rows_per_thread rows per thread (identical to the per-leaf sizing for
  // single-pair levels and for leaves large enough that the cap is inactive).
  // The formula lives in HybridBatchedConstructGridDimY(Quant) so the device
  // replicas (speculative single-sync flow, quantized graph loop) and the graph
  // controller compute the identical value; the quantized variant includes the
  // packed int32 shared-histogram overflow guard (QuantConstructMaxRowsPerThread).
  *grid_dim_y = HybridBatchedConstructGridDimYQuant(
    max_num_data_in_smaller_leaf, num_pairs, *block_dim_y, min_grid_dim_y_,
    BatchConstructMinRowsPerThread(), BatchConstructSaturationFloor(),
    use_quantized_grad_ ? num_grad_quant_bins_ : 0);
}

void CUDAHistogramConstructor::ResetTrainingData(const Dataset* train_data, TrainingShareStates* share_states) {
  // an in-flight prefill reads the old row data and column-major store: it finishes before anything here changes
  InvalidateCompactPrefill();
  num_data_ = train_data->num_data();
  num_features_ = train_data->num_features();
  InitFeatureMetaInfo(train_data, share_states->feature_hist_offsets());

  ResizeLeafHistograms();
  num_dirty_leaves_ = -1;
  cuda_feature_num_bins_.InitFromHostVector(feature_num_bins_);
  cuda_feature_hist_offsets_.InitFromHostVector(feature_hist_offsets_);
  cuda_feature_most_freq_bins_.InitFromHostVector(feature_most_freq_bins_);

  // the column-major copy (and colmajor_direct's views) belong to the old row data; the tree learner decides on a
  // new copy (colmajor_fill) or chooses a regime for the new views (colmajor_direct).
  prev_tree_done_recorded_ = false;
  compact_partition_hist_offsets_uploaded_ = false;
  colmajor_bin_.Clear();
  colmajor_pad_ = 0;
  full_view_.Clear();
  colmajor_direct_ = false;
  cuda_row_data_.reset(new CUDARowData(train_data, share_states, gpu_device_id_, gpu_use_dp_));
  cuda_row_data_->RequestDense4BitColumnsOnly(FalcataPlan::Get().colmajor_fill && FalcataPlan::Get().colmajor_direct);
  cuda_row_data_->SetFeatureFraction(feature_fraction_);
  cuda_row_data_->Init(train_data, share_states);
  quant_dense_dyn_smem_bytes_ = 0;
  InitDense8BitColPtrs(train_data);

  InitDeterministicTileScratch(num_data_);
  InitDeterministicDenseScratch();
  InitNonquantFixed();
  DecideNonquantHistograms();

  cuda_need_fix_histogram_features_.InitFromHostVector(need_fix_histogram_features_);
  cuda_need_fix_histogram_features_num_bin_aligned_.InitFromHostVector(need_fix_histogram_features_num_bin_aligend_);
  InitFixMFBMask();
  // the tree learner chooses the regime for the new data (ChooseViewRegime)
  colmajor_direct_ = cuda_row_data_->dense_4bit_columns_only();
  InitSubByteDirect(train_data, share_states);
  InitCountConstruct();
}

void CUDAHistogramConstructor::InitSubByteDirect(const Dataset* train_data,
                                                 const TrainingShareStates* share_state) {
  subbyte_col_direct_ = false;
  sb_num_columns_ = 0;
  d_sb_col_ptrs_.Clear();
  d_sb_col_bt_.Clear();
  d_sb_col_hist_off_.Clear();
  d_sb_col_num_bin_.Clear();
  if (cuda_row_data_ == nullptr || train_data == nullptr || share_state == nullptr ||
      !cuda_row_data_->subbyte_columns_only() || !train_data->has_cuda_column_data()) {
    return;
  }
  const CUDAColumnData* col_data = train_data->cuda_column_data();
  const auto& col_hist_offsets = share_state->column_hist_offsets();
  const int num_cols = col_data->num_columns();
  if (num_cols <= 0 || static_cast<int>(col_hist_offsets.size()) < num_cols + 1) {
    return;
  }
  std::vector<const uint8_t*> ptrs(static_cast<size_t>(num_cols), nullptr);
  std::vector<uint8_t> bts(static_cast<size_t>(num_cols), 0u);
  std::vector<uint32_t> hoffs(static_cast<size_t>(num_cols), 0u);
  std::vector<uint32_t> nbins(static_cast<size_t>(num_cols), 0u);
  for (int c = 0; c < num_cols; ++c) {
    ptrs[static_cast<size_t>(c)] = col_data->OriginalColumnPointer(c);
    bts[static_cast<size_t>(c)] = col_data->original_column_bit_type(c);
    hoffs[static_cast<size_t>(c)] = col_hist_offsets[static_cast<size_t>(c)];
    nbins[static_cast<size_t>(c)] = col_hist_offsets[static_cast<size_t>(c) + 1] - col_hist_offsets[static_cast<size_t>(c)];
    if (ptrs[static_cast<size_t>(c)] == nullptr) {
      return;
    }
  }
  d_sb_col_ptrs_.InitFromHostVector(ptrs);
  d_sb_col_bt_.InitFromHostVector(bts);
  d_sb_col_hist_off_.InitFromHostVector(hoffs);
  d_sb_col_num_bin_.InitFromHostVector(nbins);
  sb_num_columns_ = num_cols;
  subbyte_col_direct_ = true;
}

void CUDAHistogramConstructor::InitDense8BitColPtrs(const Dataset* train_data) {
  dense_8bit_col_ptrs_.clear();
  dense_8bit_col_bit_types_.clear();
  if (cuda_row_data_ == nullptr || train_data == nullptr || cuda_row_data_->is_sparse() ||
      cuda_row_data_->subbyte_columns_only() ||
      cuda_row_data_->bit_type() != 8 || cuda_row_data_->is_4bit_packed() ||
      !train_data->has_cuda_column_data()) {
    return;
  }
  const auto& part_offsets = cuda_row_data_->host_feature_partition_column_index_offsets();
  if (part_offsets.empty()) {
    return;
  }
  const int num_total_cols = part_offsets.back();
  // Multi-value feature groups apply per-feature most_freq_bin remapping in the row-wise matrix,
  // so raw CUDAColumnData bytes do not match CUDARowData (same invariant as CollectDenseColumnData).
  if (train_data->num_feature_groups() != num_total_cols) {
    return;
  }
  for (int g = 0; g < num_total_cols; ++g) {
    if (train_data->IsMultiGroup(g)) {
      return;
    }
  }
  const int effective_gpu = gpu_device_id_ >= 0 ? gpu_device_id_ : 0;
  const CUDAColumnData* col_data = train_data->cuda_column_data();
  if (col_data == nullptr || col_data->gpu_device_id() != effective_gpu ||
      col_data->num_data() != num_data_ || !col_data->has_original_column_view() ||
      col_data->num_columns() != num_total_cols) {
    return;
  }
  std::vector<const uint8_t*> ptrs(num_total_cols, nullptr);
  std::vector<uint8_t> bit_types(num_total_cols, 0);
  for (int c = 0; c < num_total_cols; ++c) {
    const uint8_t bt = col_data->original_column_bit_type(c);
    if (col_data->column_is_sparse(c) || (bt != 8 && bt != kNibbleColumnBitType)) {
      return;
    }
    const uint8_t* ptr = col_data->OriginalColumnPointer(c);
    if (ptr == nullptr) {
      return;
    }
    ptrs[c] = ptr;
    bit_types[c] = bt;
  }
  dense_8bit_col_ptrs_ = std::move(ptrs);
  dense_8bit_col_bit_types_ = std::move(bit_types);
  if (FalcataDebug().diag) {
    Log::Info("compact fill (8-bit): enabled column-major fill from %d resident columns", num_total_cols);
  }
}

void CUDAHistogramConstructor::DecideNonquantHistograms(const FalcataPlan* plan_override) {
  nonquant_ordered_ = false;
  hist_fp32_ = false;
  if (use_quantized_grad_) {
    return;
  }
  const FalcataPlan& plan = (plan_override != nullptr) ? *plan_override : FalcataPlan::Get();
  // Float pairs are supported for dense, numerical shared-memory histograms
  // without missing_value_policy imputation on missing-valued features (fp32
  // atomicAdd and histogram subtraction can leave O(1e-7 * total_h) residue in
  // empty bins, which local_imputation / random_local_imputation can misread as
  // occupied observed bins).
  const bool fp32_layout = fp32_hist_requested_ && !gpu_use_dp_ &&
    !(missing_value_imputation_ && has_missing_numerical_feature_) &&
    !cuda_row_data_->is_sparse() && cuda_row_data_->NumLargeBinPartition() == 0 && !has_categorical_feature_;
  // On pre-Ampere GPUs (sm < 80, e.g. Turing T4 sm_75), shared-memory float atomicAdd is slower than
  // 64-bit integer shared atomics (nq_fixed_t) even at full occupancy; pass cc_major into FalcataPlan's
  // cost model so sm_80+ keeps the fp32 penalty while pre-Ampere uses the unpenalized threshold.
  int cc_major = 0;
  int device = gpu_device_id_;
  if (device < 0) {
    if (cudaGetDevice(&device) != cudaSuccess) {
      cudaGetLastError();
      device = 0;
    }
  }
  if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
    cudaGetLastError();
    cc_major = 0;
  }
  const double rho = FalcataPlan::NonquantHistRho(num_data_, num_features_, num_total_bin_, num_leaves_, max_depth_);
  const double cost = FalcataPlan::NonquantOrderedCost(rho, num_total_bin_, fp32_layout, cc_major);
  const double threshold = FalcataPlan::NonquantOrderedMaxCost(fp32_layout, cc_major);
  const char* why = "float-atomic kernels (nonquant_hist_cost:off)";
  if (plan.nonquant_deterministic) {
    nonquant_ordered_ = true;
    why = "deterministic constructs (nonquant_deterministic)";
    if (num_hist_planes_ == 1 && !nq_fixed_supported_) {
      static std::atomic<bool> warned{false};  // once per process, across datasets and resets
      if (!warned.exchange(true, std::memory_order_relaxed)) {
        Log::Warning("nonquant_deterministic: this GPU cannot give a block the fixed-point histogram construct's "
                     "shared memory (widest partition of this dataset): using the deterministic classic CUDA "
                     "training loop");
      }
    }
  } else if (plan.nonquant_hist_cost) {
    if (num_hist_planes_ != 1) {
      why = "float-atomic kernels (multi-plane vector leaves)";
    } else if (!nq_fixed_supported_) {
      why = "float-atomic kernels (fixed-point table does not fit this device)";
    } else if (cost <= threshold) {
      nonquant_ordered_ = true;
      why = "fixed-point construct (nonquant_hist_cost: cheaper here)";
    } else {
      why = "float-atomic kernels (nonquant_hist_cost: cheaper here)";
    }
  }
  hist_fp32_ = fp32_layout && !nonquant_ordered_;
  const bool fp32_cost_model = FalcataPlan::NonquantOrderedUseFp32CostModel(fp32_layout, cc_major);
  Log::Info("non-quantized histograms: %s; rho %.6g (rows %d, features %d, bins %d, leaves %d, max_depth %d), "
            "cost %.6g, threshold %.6g (%s layout)", why, rho, num_data_, num_features_, num_total_bin_, num_leaves_,
            max_depth_, cost, threshold,
            fp32_layout ? (fp32_cost_model ? "fp32" : "fp32/pre-sm80") : "fp64");
}

void CUDAHistogramConstructor::ResetConfig(const Config* config) {
  num_threads_ = OMP_NUM_THREADS();
  num_leaves_ = config->num_leaves;
  max_depth_ = config->max_depth;
  min_data_in_leaf_ = config->min_data_in_leaf;
  feature_fraction_ = config->feature_fraction;
  min_sum_hessian_in_leaf_ = config->min_sum_hessian_in_leaf;
  const bool new_missing_value_imputation = (config->missing_value_policy != std::string("default_direction"));
  const bool missing_value_imputation_changed = (new_missing_value_imputation != missing_value_imputation_);
  missing_value_imputation_ = new_missing_value_imputation;
  // Downgrading fp32 -> fp64 via reset_parameter takes effect immediately, and rolling back
  // (or switching back) to fp32 restores it when constructed in fp32 mode. Upgrading a learner
  // constructed in fp64 to fp32 keeps double-precision histograms (see SyncHistFP32 / VectorHistFP64Cause).
  const bool new_fp32_hist_requested =
      constructed_fp32_hist_requested_ && (config->ResolvedCudaPrecision() == CudaPrecision::kFP32);
  const bool fp32_hist_changed = (new_fp32_hist_requested != fp32_hist_requested_);
  fp32_hist_requested_ = new_fp32_hist_requested;
  ResizeLeafHistograms();
  num_dirty_leaves_ = -1;
  if ((missing_value_imputation_changed || fp32_hist_changed) && cuda_row_data_ != nullptr) {
    const FalcataPlan config_plan = FalcataPlan::FromConfig(*config);
    DecideNonquantHistograms(&config_plan);
    InitCountConstruct();
  }
  // (colmajor_direct: the tree learner re-chooses the regime when feature_fraction changed)
}

// ---- cuda_plan key forest_count_hist (docs/design/forest-count-histograms.md) ----

void CUDAHistogramConstructor::InitCountConstruct() {
  count_supported_ = false;
  count_codes_ = nullptr;
  count_scratch_dirty_ = true;
  count_max_partition_bins_ = 0;
  if (use_quantized_grad_ || det_dense_dy_ <= 0 || hist_fp32_ || num_hist_planes_ != 1 || num_total_bin_ <= 0 ||
      cuda_row_data_ == nullptr || cuda_row_data_->is_sparse() || cuda_row_data_->NumLargeBinPartition() > 0) {
    return;
  }
  const std::vector<uint32_t>& offsets = cuda_row_data_->host_partition_hist_offsets();
  for (size_t p = 0; p + 1 < offsets.size(); ++p) {
    count_max_partition_bins_ = std::max(count_max_partition_bins_, offsets[p + 1] - offsets[p]);
  }
  const int device = gpu_device_id_ < 0 ? 0 : gpu_device_id_;
  int shared_limit = 0;
  if (cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    shared_limit = 48 * 1024;
  }
  NumSMs();  // count_num_sms_
  const size_t slab_bytes = cuda_det_dense_slots_.Size() * sizeof(hist_t);
  // the wide layout is the larger in both: the shared table must fit a block, and the slab must hold a scratch row
  // per histogram pipeline (the per-leaf construct's rows)
  count_supported_ = CountSharedBytes(true) <= static_cast<size_t>(shared_limit) &&
                     slab_bytes / CountScratchRowBytes(true) >= static_cast<size_t>(kNumHistPipelines);
}

namespace {

/*! \brief v as M * 2^L with M an odd integer (M = 0 for v = 0); v a finite float widened to double */
void FloatAsScaledInteger(const double v, int64_t* m, int* l) {
  if (v == 0.0) {
    *m = 0;
    *l = 0;
    return;
  }
  int e = 0;
  const double frac = std::frexp(v, &e);  // v = frac * 2^e, |frac| in [0.5, 1)
  int64_t k = static_cast<int64_t>(std::ldexp(frac, 53));  // exact: a float's significand has 24 bits
  int shift = e - 53;
  while ((k & 1) == 0) {
    k /= 2;
    ++shift;
  }
  *m = k;
  *l = shift;
}

std::unique_ptr<CUDACountHistCodes> BuildCountHistCodes(const score_t* gradients, const score_t* hessians,
                                                        const data_size_t num_data, std::string* why) {
  if (num_data <= 0 || num_data >= (data_size_t{1} << 29)) {
    *why = "rows outside (0, 2^29)";
    return nullptr;
  }
  const size_t n = static_cast<size_t>(num_data);
  std::vector<score_t> grad(n), hess(n);
  CopyFromCUDADeviceToHost<score_t>(grad.data(), gradients, n, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(hess.data(), hessians, n, __FILE__, __LINE__);
  const score_t h0 = hess[0];
  if (!(std::isfinite(h0) && h0 > 0.0f)) {
    *why = "hessian not finite positive";
    return nullptr;
  }
  for (size_t i = 0; i < n; ++i) {
    if (hess[i] != h0) {
      *why = "hessian not constant";
      return nullptr;
    }
  }
  // distinct gradient values by their float bits (-0 as +0): an open-addressing table of 512 slots, at most 256 values
  constexpr int kMaxValues = 256;
  constexpr uint32_t kSlots = 512;
  std::vector<uint32_t> slot_key(kSlots, 0);
  std::vector<int> slot_index(kSlots, -1);
  std::vector<float> values;
  std::vector<uint8_t> first_index(n);
  for (size_t i = 0; i < n; ++i) {
    float g = grad[i];
    if (!std::isfinite(g)) {
      *why = "gradient not finite";
      return nullptr;
    }
    uint32_t bits;
    std::memcpy(&bits, &g, sizeof(bits));
    if (bits == 0x80000000u) {
      // Canonicalize -0.0f to +0.0f so both map to the same distinct-value slot.
      bits = 0u;
      g = 0.0f;
    }
    uint32_t h = (bits * 2654435761u) >> 23;  // 9 bits
    while (slot_index[h] >= 0 && slot_key[h] != bits) {
      h = (h + 1) & (kSlots - 1);
    }
    if (slot_index[h] < 0) {
      if (static_cast<int>(values.size()) == kMaxValues) {
        *why = "more than 256 gradient values";
        return nullptr;
      }
      slot_key[h] = bits;
      slot_index[h] = static_cast<int>(values.size());
      values.push_back(g);
    }
    first_index[i] = static_cast<uint8_t>(slot_index[h]);
  }
  const int m = static_cast<int>(values.size());
  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&values](int a, int b) { return values[a] < values[b]; });
  std::vector<uint8_t> rank(m);
  for (int r = 0; r < m; ++r) {
    rank[order[r]] = static_cast<uint8_t>(r);
  }
  // every value as an integer multiple of one power of two 2^L
  std::vector<int64_t> mant(m);
  std::vector<int> lsb(m);
  int low = std::numeric_limits<int>::max();
  for (int r = 0; r < m; ++r) {
    FloatAsScaledInteger(static_cast<double>(values[order[r]]), &mant[r], &lsb[r]);
    if (mant[r] != 0) {
      low = std::min(low, lsb[r]);
    }
  }
  if (low == std::numeric_limits<int>::max()) {
    low = 0;  // every gradient is zero
  }
  std::vector<int64_t> scaled(m);
  uint64_t max_abs = 0;
  for (int r = 0; r < m; ++r) {
    if (mant[r] == 0) {
      scaled[r] = 0;
      continue;
    }
    const int shift = lsb[r] - low;
    // a float spans at most 2^(127 + 149) of 2^L units; beyond 62 bits of magnitude the bound below fails anyway
    if (shift > 62 - 24) {
      *why = "gradient values span too many binades";
      return nullptr;
    }
    scaled[r] = mant[r] * (int64_t{1} << shift);
    max_abs = std::max(max_abs, static_cast<uint64_t>(scaled[r] < 0 ? -scaled[r] : scaled[r]));
  }
  // the exactness bound (design note section 4): 2 * max |M| * num_data < 2^53, i.e. max |M| <= (2^52 - 1) / num_data
  if (max_abs > ((uint64_t{1} << 52) - 1) / static_cast<uint64_t>(n)) {
    *why = "exactness bound (2 max|M| n >= 2^53)";
    return nullptr;
  }
  uint64_t g = 0;
  for (int r = 1; r < m; ++r) {
    g = std::gcd(g, static_cast<uint64_t>(scaled[r] - scaled[0]));
  }
  if (g == 0) {
    g = 1;  // one value
  }
  std::unique_ptr<CUDACountHistCodes> out(new CUDACountHistCodes());
  std::vector<uint64_t> table(m);
  uint64_t max_t = 0;
  bool identity = true;
  for (int r = 0; r < m; ++r) {
    table[r] = static_cast<uint64_t>(scaled[r] - scaled[0]) / g;
    max_t = std::max(max_t, table[r]);
    identity = identity && table[r] == static_cast<uint64_t>(r);
  }
  out->num_values = m;
  out->grad_base = static_cast<double>(values[order[0]]);
  out->grad_unit = std::ldexp(static_cast<double>(g), low);
  out->hessian = static_cast<double>(h0);
  out->wide = max_t > ((uint64_t{1} << 32) - 1) / static_cast<uint64_t>(n);  // max_t * num_data >= 2^32
  out->identity = identity && !out->wide;
  if (out->wide && m <= 6) {
    // per-value row counts in one word: 64 / m bits each; a tile of at most 2^bits - 1 rows, at most 65535 tiles
    const int bits = 64 / m;
    if (bits >= 30 || static_cast<uint64_t>(n) <= 65535ull * ((uint64_t{1} << bits) - 1)) {
      out->field_bits = bits;
    }
  }
  // every value is reproduced exactly by the affine form (a check of the arithmetic above)
  for (int r = 0; r < m; ++r) {
    const double v = out->grad_base + out->grad_unit * static_cast<double>(table[r]);
    if (v != static_cast<double>(values[order[r]])) {
      *why = "affine form not exact";
      return nullptr;
    }
  }
  std::vector<uint8_t> codes(n);
  for (size_t i = 0; i < n; ++i) {
    codes[i] = rank[first_index[i]];
  }
  out->codes.InitFromHostVector(codes);
  out->values.InitFromHostVector(table);
  if (FalcataDebug().diag) {
    fprintf(stderr, "[count-hist-diag] codes for gradients %p: %d values, base %.17g unit %.17g hessian %.9g, %s%s\n",
            static_cast<const void*>(gradients), m, out->grad_base, out->grad_unit, out->hessian,
            out->field_bits > 0 ? "per-value counts" : (out->wide ? "wide" : "packed"), out->identity ? " identity" : "");
  }
  return out;
}

}  // namespace

const CUDACountHistCodes* CUDACountHistCache::Get(const score_t* gradients, const score_t* hessians,
                                                  const data_size_t num_data, std::string* why) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto key = std::make_tuple(gradients, hessians, num_data);
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    Entry& entry = entries_[key];
    entry.codes = BuildCountHistCodes(gradients, hessians, num_data, &entry.why);
    if (entry.codes == nullptr && FalcataDebug().diag) {
      // once per gradient array (a class tree of a multiclass forest can fail while the others qualify)
      fprintf(stderr, "[count-hist-diag] gradients %p: deterministic construct: %s\n",
              static_cast<const void*>(gradients), entry.why.c_str());
    }
    it = entries_.find(key);
  }
  if (why != nullptr) {
    *why = it->second.why;
  }
  return it->second.codes.get();
}

void CUDACountHistCache::Clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.clear();
}

}  // namespace Falcata

#endif  // USE_CUDA
