/*!
 * Copyright (c) 2021 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <functional>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_best_split_finder.hpp"
#include "../vector_leaf_reg.hpp"
#include "cuda_leaf_splits.hpp"

namespace Falcata {

CUDABestSplitFinder::CUDABestSplitFinder(
  const hist_t* cuda_hist,
  const Dataset* train_data,
  const std::vector<uint32_t>& feature_hist_offsets,
  const bool select_features_by_node,
  const Config* config):
  num_features_(train_data->num_features()),
  num_leaves_(config->num_leaves),
  feature_hist_offsets_(feature_hist_offsets),
  lambda_l1_(config->lambda_l1),
  lambda_l2_(config->lambda_l2),
  min_data_in_leaf_(config->min_data_in_leaf),
  min_sum_hessian_in_leaf_(config->min_sum_hessian_in_leaf),
  min_gain_to_split_(config->min_gain_to_split),
  cat_smooth_(config->cat_smooth),
  cat_l2_(config->cat_l2),
  max_cat_threshold_(config->max_cat_threshold),
  min_data_per_group_(config->min_data_per_group),
  max_cat_to_onehot_(config->max_cat_to_onehot),
  cat_random_search_(config->cat_random_search),
  missing_value_policy_(
      config->missing_value_policy == std::string("local_imputation") ? 1 :
      (config->missing_value_policy == std::string("random_local_imputation") ? 2 : 0)),
  missing_imputation_seed_(config->missing_imputation_seed),
  extra_trees_(config->extra_trees),
  extra_seed_(config->extra_seed),
  use_smoothing_(config->path_smooth > 0),
  path_smooth_(config->path_smooth),
  max_delta_step_(config->max_delta_step),
  vec_search_max_delta_step_(VectorSearchMaxDeltaStep(config)),
  num_total_bin_(feature_hist_offsets.empty() ? 0 : static_cast<int>(feature_hist_offsets.back())),
  select_features_by_node_(select_features_by_node),
  cuda_hist_(cuda_hist),
  train_data_(train_data) {
  feature_contri_ = config->feature_contri;
  use_quantized_grad_ = config->use_quantized_grad;
  fp32_gain_enabled_ = (config->ResolvedCudaPrecision() == CudaPrecision::kFP32);
  InitFeatureMetaInfo(train_data);
  // Build a per-inner-feature monotone constraint vector. config->monotone_constraints
  // is indexed by REAL feature index (see FeatureHistogram feature-meta init), so map
  // each inner feature through RealFeatureIndex.
  use_monotone_constraints_ = !config->monotone_constraints.empty();
  monotone_constraints_.resize(num_features_, 0);
  if (use_monotone_constraints_) {
    for (int inner_feature_index = 0; inner_feature_index < num_features_; ++inner_feature_index) {
      const int real_feature_index = train_data->RealFeatureIndex(inner_feature_index);
      monotone_constraints_[inner_feature_index] =
        config->monotone_constraints[real_feature_index];
    }
  }
}

CUDABestSplitFinder::~CUDABestSplitFinder() {
  // Init creates the streams; if SetExecStream redirected cuda_streams_, destroy the saved owned streams.
  // Never throw from a destructor so stack unwinding after a CUDA OOM cannot terminate the process.
  std::vector<cudaStream_t>& to_destroy = owned_cuda_streams_.empty() ? cuda_streams_ : owned_cuda_streams_;
  for (cudaStream_t stream : to_destroy) {
    if (stream != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(stream));
    }
  }
  owned_cuda_streams_.clear();
  cuda_streams_.clear();
  cuda_streams_.shrink_to_fit();
  if (pinned_leaf_best_split_info_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(FreePinnedHost(pinned_leaf_best_split_info_));
    pinned_leaf_best_split_info_ = nullptr;
  }
  if (split_record_read_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(split_record_read_));
    split_record_read_ = nullptr;
  }
  bool masks_drained = true;
  if (level_node_masks_copied_ != nullptr) {
    const cudaError_t sync_err = cudaEventSynchronize(level_node_masks_copied_);
    if (sync_err != cudaSuccess) {
      masks_drained = false;
      CUDA_CLEANUP_NOTHROW(sync_err);
    }
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(level_node_masks_copied_));
    level_node_masks_copied_ = nullptr;
  }
  if (host_level_node_masks_ != nullptr) {
    if (masks_drained) {
      CUDA_CLEANUP_NOTHROW(FreePinnedHost(host_level_node_masks_));
    }
    host_level_node_masks_ = nullptr;
  }
  if (host_level_node_tasks_ != nullptr) {
    if (masks_drained) {
      CUDA_CLEANUP_NOTHROW(FreePinnedHost(host_level_node_tasks_));
    }
    host_level_node_tasks_ = nullptr;
  }
  for (int i = 0; i < 2; ++i) {
    if (cegb_nccl_ready_events_[i] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(cegb_nccl_ready_events_[i]));
      cegb_nccl_ready_events_[i] = nullptr;
    }
  }
  if (cegb_nccl_done_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(cegb_nccl_done_event_));
    cegb_nccl_done_event_ = nullptr;
  }
}

void CUDABestSplitFinder::InitFeatureMetaInfo(const Dataset* train_data) {
  feature_missing_type_.resize(num_features_);
  feature_mfb_offsets_.resize(num_features_);
  feature_default_bins_.resize(num_features_);
  feature_num_bins_.resize(num_features_);
  real_feature_index_.resize(num_features_);
  max_num_bin_in_feature_ = 0;
  max_raw_num_bin_ = 0;
  has_categorical_feature_ = false;
  max_num_categorical_bin_ = 0;
  max_num_categorical_bin_hist_ = 0;
  is_categorical_.assign(train_data->num_features(), 0);
  for (int inner_feature_index = 0; inner_feature_index < num_features_; ++inner_feature_index) {
    const BinMapper* bin_mapper = train_data->FeatureBinMapper(inner_feature_index);
    const MissingType missing_type = bin_mapper->missing_type();
    feature_missing_type_[inner_feature_index] = missing_type;
    feature_mfb_offsets_[inner_feature_index] = static_cast<int8_t>(bin_mapper->GetMostFreqBin() == 0);
    feature_default_bins_[inner_feature_index] = bin_mapper->GetDefaultBin();
    feature_num_bins_[inner_feature_index] = static_cast<uint32_t>(bin_mapper->num_bin());
    real_feature_index_[inner_feature_index] = train_data->RealFeatureIndex(inner_feature_index);
    const int num_bin_hist = bin_mapper->num_bin() - feature_mfb_offsets_[inner_feature_index];
    if (bin_mapper->num_bin() > max_raw_num_bin_) {
      max_raw_num_bin_ = bin_mapper->num_bin();
    }
    if (bin_mapper->bin_type() == BinType::CategoricalBin) {
      has_categorical_feature_ = true;
      is_categorical_[inner_feature_index] = 1;
      if (bin_mapper->num_bin() > max_num_categorical_bin_) {
        max_num_categorical_bin_ = bin_mapper->num_bin();
      }
      if (num_bin_hist > max_num_categorical_bin_hist_) {
        max_num_categorical_bin_hist_ = num_bin_hist;
      }
    }
    if (num_bin_hist > max_num_bin_in_feature_) {
      max_num_bin_in_feature_ = num_bin_hist;
    }
  }
  // Numerical features with > 256 bins are scanned natively via multi-chunk SMEM
  // passes in FindBestSplitsForLeafKernelInner / FindBestSplitsDiscretizedForLeafKernelInner
  // (and sequential per-thread scans in ScanNumericalTaskF64), keeping batched levels,
  // device trees, selective-R3, and quantized training enabled. Only categorical
  // features with > 256 stored histogram bins require global-memory staging for
  // the many-vs-many category sort.
  if (max_num_categorical_bin_hist_ > NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER) {
    use_global_memory_ = true;
  } else {
    use_global_memory_ = false;
  }
}

void CUDABestSplitFinder::Init() {
  InitCUDAFeatureMetaInfo();
  cuda_streams_.clear();
  cuda_streams_.reserve(2);
  int low_prio = 0, high_prio = 0;
  CUDASUCCESS_OR_FATAL(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
  if (FalcataPlan::Get().compact_prefill_dt && low_prio > high_prio) {
    // Higher priority than the low-priority non-blocking compact_prefill_dt stream so
    // device_tree / find kernels are never starved by background next-tree prefills.
    const int prio = low_prio - 1;
    cuda_streams_.push_back(CUDACreateStreamWithPriorityOrFatal(cudaStreamDefault, prio, __FILE__, __LINE__));
    cuda_streams_.push_back(CUDACreateStreamWithPriorityOrFatal(cudaStreamDefault, prio, __FILE__, __LINE__));
  } else {
    cuda_streams_.push_back(CUDACreateStreamOrFatal(__FILE__, __LINE__));
    cuda_streams_.push_back(CUDACreateStreamOrFatal(__FILE__, __LINE__));
  }
  cuda_best_split_info_buffer_.ResizeDiscard(8);
  SetCUDAMemory<int>(cuda_best_split_info_buffer_.RawData(), 0, 8, __FILE__, __LINE__);
  if (use_global_memory_) {
    // 2x: separate staging regions for the forward and reverse direction
    // tasks of a feature (they run as concurrent blocks of one launch)
    cuda_feature_hist_grad_buffer_.Resize(static_cast<size_t>(num_total_bin_) * 2);
    cuda_feature_hist_cnt_buffer_.Resize(static_cast<size_t>(num_total_bin_) * 2);
    cuda_feature_hist_hess_buffer_.Resize(static_cast<size_t>(num_total_bin_) * 2);
    if (has_categorical_feature_) {
      cuda_feature_hist_stat_buffer_.Resize(static_cast<size_t>(num_total_bin_));
      cuda_feature_hist_index_buffer_.Resize(static_cast<size_t>(num_total_bin_));
    }
  }

  if (select_features_by_node_) {
    is_feature_used_by_smaller_node_.Resize(num_features_);
    is_feature_used_by_larger_node_.Resize(num_features_);
  }
}

double CUDABestSplitFinder::GetFeaturePenalty(int inner_feature_index) const {
  // Mirror CPU FeatureMetainfo::penalty (feature_histogram.hpp): the
  // penalty defaults to 1.0 and otherwise equals config->feature_contri
  // indexed by the REAL feature index. The CPU code at this commit uses
  // the raw value (no max(0, .)), so we mirror that exactly.
  if (feature_contri_.empty()) {
    return 1.0;
  }
  const int real_feature_index = real_feature_index_[inner_feature_index];
  return feature_contri_[real_feature_index];
}

void CUDABestSplitFinder::SetTaskFeaturePenalties() {
  for (size_t task_index = 0; task_index < split_find_tasks_.size(); ++task_index) {
    split_find_tasks_[task_index].penalty =
        GetFeaturePenalty(split_find_tasks_[task_index].inner_feature_index);
  }
}

void CUDABestSplitFinder::SetTaskCountUnits() {
  // Exact halves round differently in the two units, and min_data_in_leaf sees it, so both quantized finders (regular
  // and warp) follow this flag. Integer quanta make every count independent of the weights' scale. Scaled hessians are
  // the CPU scan's unit, which unweighted data takes unless L1, path smoothing or a missing-value policy is on.
  const bool in_quanta = lambda_l1_ > 0.0 || use_smoothing_ || missing_value_policy_ != 0 || weighted_rows_;
  for (SplitFindTask& task : split_find_tasks_) {
    task.count_in_quanta = in_quanta;
  }
}

void CUDABestSplitFinder::SetWeightedRows(const bool weighted_rows) {
  if (weighted_rows == weighted_rows_) {
    return;
  }
  // an earlier upload from split_find_tasks_ may still be in flight
  SynchronizeCUDADevice(__FILE__, __LINE__);
  weighted_rows_ = weighted_rows;
  SetTaskCountUnits();
  // The kernels read the tasks on non-blocking streams under multiclass_concurrent, which do not wait for a copy on
  // another stream: copy on the finder's stream and wait until the copy has arrived.
  cudaStream_t stream = exec_stream_ != nullptr ? exec_stream_ : cuda_streams_[0];
  CopyFromHostToCUDADeviceAsync<SplitFindTask>(cuda_split_find_tasks_.RawData(), split_find_tasks_.data(),
                                               split_find_tasks_.size(), stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
}

void CUDABestSplitFinder::SetTaskOneHot() {
  for (SplitFindTask& task : split_find_tasks_) {
    task.is_one_hot = task.is_categorical && static_cast<int>(task.num_bin) <= max_cat_to_onehot_;
  }
}

namespace {
constexpr int ThreadSplitThreshold(int sm_count, bool integrated) {
  return std::max(1, sm_count * (integrated ? 2 : 1));
}

// Compare identical SM counts to isolate the device property from the host architecture.
static_assert(ThreadSplitThreshold(20, false) == 20);
static_assert(ThreadSplitThreshold(20, true) == 40);
static_assert(ThreadSplitThreshold(0, true) == 1);
static_assert(ThreadSplitThreshold(8, true) == 16);
}  // namespace

int CUDABestSplitFinder::NonquantThreadMinBlocks() {
  if (nonquant_thread_min_blocks_ < 0) {
    int device = 0;
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
    // The thread kernel's launch takes the time of one serial scan over a feature's bins until its blocks outnumber
    // what the SMs hold at once, while the block kernel's time grows with the launch. On an integrated GPU (Jetson
    // Thor: 20 SMs) the two meet near two blocks per SM, not one.
    nonquant_thread_min_blocks_ =
        ThreadSplitThreshold(FalcataDeviceSMCount(device, kSMSiteFindSplitCap), GetCUDAHardware(device).integrated);
  }
  return nonquant_thread_min_blocks_;
}

void CUDABestSplitFinder::BuildNonquantTaskLists(
    const std::vector<int>& source_tasks,
    std::vector<int>* num_order,
    std::vector<int>* cat_indices,
    int* num_numerical) const {
  num_order->clear();
  num_order->reserve(source_tasks.size() + static_cast<size_t>(nonquant_has_mixed_direction_ ? 2 * WARPSIZE : 0));
  if (cat_indices != nullptr) {
    cat_indices->clear();
  }
  int n_num = 0;
  if (nonquant_has_mixed_direction_) {
    for (int bucket = 0; bucket < 3; ++bucket) {
      if (bucket > 0 && !num_order->empty()) {
        while (num_order->size() % static_cast<size_t>(WARPSIZE) != 0) {
          num_order->push_back(-1);
        }
      }
      for (const int task_index : source_tasks) {
        const SplitFindTask& t = split_find_tasks_[task_index];
        if (t.is_categorical) continue;
        const int b = t.reverse ? 0 : ((t.na_as_missing && t.mfb_offset == 1) ? 1 : 2);
        if (b == bucket) {
          num_order->push_back(task_index);
          ++n_num;
        }
      }
    }
    while (!num_order->empty() && num_order->back() < 0) {
      num_order->pop_back();
    }
    if (has_categorical_feature_ && cat_indices != nullptr) {
      for (const int task_index : source_tasks) {
        if (split_find_tasks_[task_index].is_categorical) {
          cat_indices->push_back(task_index);
        }
      }
    }
  } else {
    for (const int task_index : source_tasks) {
      if (split_find_tasks_[task_index].is_categorical) {
        if (cat_indices != nullptr) {
          cat_indices->push_back(task_index);
        }
      } else {
        num_order->push_back(task_index);
        ++n_num;
      }
    }
  }
  *num_numerical = n_num;
}

void CUDABestSplitFinder::UpdateWarpFindEligibility() {
  // a launch order cached for the all-tasks tree describes the task list being (re)built here; the next all-tasks
  // tree rebuilds and uploads it
  warp_find_order_all_tasks_ = false;
  nonquant_task_order_all_tasks_ = false;
  int n_rev = 0;
  int n_fwd = 0;
  int n_cat = 0;
  vec_max_scan_len_ = 0;
  for (const SplitFindTask& t : split_find_tasks_) {
    if (!t.is_categorical) {
      if (t.reverse) {
        ++n_rev;
      } else {
        ++n_fwd;
      }
      const bool restore_mfb0 = (!t.reverse && t.mfb_offset == 1 &&
        (t.na_as_missing || (t.skip_default_bin && t.default_bin > 0)));
      const int scan_len = restore_mfb0 ? static_cast<int>(t.num_bin)
                                        : static_cast<int>(t.num_bin) - static_cast<int>(t.mfb_offset);
      vec_max_scan_len_ = std::max(vec_max_scan_len_, scan_len);
    } else {
      ++n_cat;
    }
  }
  nonquant_num_numerical_tasks_ = n_rev + n_fwd;
  nonquant_num_cat_tasks_ = n_cat;
  nonquant_has_mixed_direction_ = (n_rev > 0 && n_fwd > 0);
  nonquant_all_num_order_len_ = nonquant_num_numerical_tasks_;
  if (!use_quantized_grad_ && !use_global_memory_ &&
      FalcataPlan::Get().find_nonquant_thread && !fp32_gain_enabled_ &&
      (has_categorical_feature_ || nonquant_has_mixed_direction_)) {
    std::vector<int> all_tasks(static_cast<size_t>(num_tasks_));
    for (int task_index = 0; task_index < num_tasks_; ++task_index) {
      all_tasks[task_index] = task_index;
    }
    std::vector<int> all_num;
    std::vector<int> all_cat;
    int num_numerical = 0;
    BuildNonquantTaskLists(all_tasks, &all_num, has_categorical_feature_ ? &all_cat : nullptr, &num_numerical);
    nonquant_all_num_order_len_ = static_cast<int>(all_num.size());
    if (!all_num.empty()) {
      cuda_nonquant_all_num_task_indices_.Resize(all_num.size());
      CopyFromHostToCUDADevice<int>(cuda_nonquant_all_num_task_indices_.RawData(), all_num.data(),
                                    all_num.size(), __FILE__, __LINE__);
    }
    if (!all_cat.empty()) {
      cuda_nonquant_all_cat_task_indices_.Resize(all_cat.size());
      CopyFromHostToCUDADevice<int>(cuda_nonquant_all_cat_task_indices_.RawData(), all_cat.data(),
                                    all_cat.size(), __FILE__, __LINE__);
    }
  }
  // Per-task eligibility for the warp-per-task quantized level finder: a numerical scan of at most 256 positions
  // (reverse scans with or without NaN handling, forward scans with NaN handling, and under warp_find_mixed_cat
  // zero-as-missing skip_default_bin scans in both directions), with mfb_offset <= 1. The warp kernel's math has no
  // L1 or path-smoothing terms: those configs take the block kernel. Under warp_find_mixed_cat, datasets mixing
  // warp-eligible numerical tasks with categorical (or >256-bin) tasks run the numerical tasks on the warp kernel
  // and only the remaining tasks in a compact block launch; with warp_find_mixed_cat off, one ineligible task sends
  // the entire dataset to the block kernel (legacy all-or-nothing gate).
  const bool mixed_cat = FalcataPlan::Get().warp_find_mixed_cat;
  const bool config_ok = FalcataPlan::Get().warp_find && !split_find_tasks_.empty() && lambda_l1_ <= 0.0f &&
    !use_smoothing_ && missing_value_policy_ == 0;
  warp_find_task_eligible_.assign(split_find_tasks_.size(), 0);
  warp_find_task_narrow_.assign(split_find_tasks_.size(), 0);
  warp_find_max_positions_ = 0;
  warp_find_num_narrow_ = 0;
  int num_warp_tasks = 0;
  int num_block_tasks = 0;
  int narrow_reverse = 0;
  for (size_t k = 0; k < split_find_tasks_.size(); ++k) {
    const SplitFindTask& t = split_find_tasks_[k];
    const bool task_ok = config_ok && !t.is_categorical && t.num_bin <= 256 && t.mfb_offset <= 1 &&
      (t.skip_default_bin ? mixed_cat : (t.reverse || t.na_as_missing));
    if (task_ok) {
      warp_find_task_eligible_[k] = 1;
      ++num_warp_tasks;
      const int shift = (!t.reverse && t.na_as_missing && t.mfb_offset == 1) ? 1 : 0;
      const int positions = static_cast<int>(t.num_bin) - t.mfb_offset + shift;
      warp_find_max_positions_ = std::max(warp_find_max_positions_, positions);
      // the narrow tasks of a mixed dataset run as 4-lane groups (the kernel's tiers count positions the same way)
      if (positions <= 8) {
        warp_find_task_narrow_[k] = 1;
        ++warp_find_num_narrow_;
        narrow_reverse += t.reverse ? 1 : 0;
      }
    } else {
      ++num_block_tasks;
    }
  }
  warp_find_num_block_tasks_ = num_block_tasks;
  if (mixed_cat) {
    warp_find_eligible_ = config_ok && num_warp_tasks > 0;
    warp_find_has_block_tasks_ = warp_find_eligible_ && num_block_tasks > 0;
  } else {
    warp_find_eligible_ = config_ok && num_block_tasks == 0;
    warp_find_has_block_tasks_ = false;
  }
  warp_find_narrow_mixed_direction_ = narrow_reverse > 0 && narrow_reverse < warp_find_num_narrow_;
}

void CUDABestSplitFinder::InitCUDAFeatureMetaInfo() {
  cuda_is_feature_used_bytree_.Resize(static_cast<size_t>(num_features_));

  // initialize split find task information (a split find task is one pass through the histogram of a feature)
  num_tasks_ = 0;
  for (int inner_feature_index = 0; inner_feature_index < num_features_; ++inner_feature_index) {
    const uint32_t num_bin = feature_num_bins_[inner_feature_index];
    const MissingType missing_type = feature_missing_type_[inner_feature_index];
    if (num_bin > 2 && missing_type != MissingType::None && !is_categorical_[inner_feature_index]) {
      num_tasks_ += 2;
    } else {
      ++num_tasks_;
    }
  }
  split_find_tasks_.resize(num_tasks_);
  split_find_tasks_.shrink_to_fit();
  int cur_task_index = 0;
  for (int inner_feature_index = 0; inner_feature_index < num_features_; ++inner_feature_index) {
    const uint32_t num_bin = feature_num_bins_[inner_feature_index];
    const MissingType missing_type = feature_missing_type_[inner_feature_index];
    if (num_bin > 2 && missing_type != MissingType::None && !is_categorical_[inner_feature_index]) {
      if (missing_type == MissingType::Zero) {
        // REVERSE task first: CPU evaluates the reverse scan before the
        // forward one with a strict '>' update, so on a direction tie (both
        // scans find the same threshold at the same gain) CPU keeps the
        // REVERSE candidate and its default_left. Task order is the
        // tie-break order, so reverse must come first here too.
        SplitFindTask* new_task = &split_find_tasks_[cur_task_index];
        new_task->reverse = true;
        new_task->skip_default_bin = true;
        new_task->na_as_missing = false;
        new_task->has_missing = true;
        new_task->inner_feature_index = inner_feature_index;
        new_task->assume_out_default_left = true;
        new_task->is_categorical = false;
        uint32_t num_bin = feature_num_bins_[inner_feature_index];
        new_task->is_one_hot = false;
        new_task->hist_offset = feature_hist_offsets_[inner_feature_index];
        new_task->default_bin = feature_default_bins_[inner_feature_index];
        new_task->mfb_offset = feature_mfb_offsets_[inner_feature_index];
        new_task->num_bin = num_bin;
        new_task->monotone_type = use_monotone_constraints_ ?
          monotone_constraints_[inner_feature_index] : 0;
        ++cur_task_index;

        new_task = &split_find_tasks_[cur_task_index];
        new_task->reverse = false;
        new_task->skip_default_bin = true;
        new_task->na_as_missing = false;
        new_task->has_missing = true;
        new_task->inner_feature_index = inner_feature_index;
        new_task->assume_out_default_left = false;
        new_task->is_categorical = false;
        num_bin = feature_num_bins_[inner_feature_index];
        new_task->is_one_hot = false;
        new_task->hist_offset = feature_hist_offsets_[inner_feature_index];
        new_task->mfb_offset = feature_mfb_offsets_[inner_feature_index];
        new_task->default_bin = feature_default_bins_[inner_feature_index];
        new_task->num_bin = num_bin;
        new_task->monotone_type = use_monotone_constraints_ ?
          monotone_constraints_[inner_feature_index] : 0;
        ++cur_task_index;
      } else {
        // REVERSE first; see the Zero-missing pair above.
        SplitFindTask* new_task = &split_find_tasks_[cur_task_index];
        new_task->reverse = true;
        new_task->skip_default_bin = false;
        new_task->na_as_missing = true;
        new_task->has_missing = true;
        new_task->inner_feature_index = inner_feature_index;
        new_task->assume_out_default_left = true;
        new_task->is_categorical = false;
        uint32_t num_bin = feature_num_bins_[inner_feature_index];
        new_task->is_one_hot = false;
        new_task->hist_offset = feature_hist_offsets_[inner_feature_index];
        new_task->mfb_offset = feature_mfb_offsets_[inner_feature_index];
        new_task->default_bin = feature_default_bins_[inner_feature_index];
        new_task->num_bin = num_bin;
        new_task->monotone_type = use_monotone_constraints_ ?
          monotone_constraints_[inner_feature_index] : 0;
        ++cur_task_index;

        new_task = &split_find_tasks_[cur_task_index];
        new_task->reverse = false;
        new_task->skip_default_bin = false;
        new_task->na_as_missing = true;
        new_task->has_missing = true;
        new_task->inner_feature_index = inner_feature_index;
        new_task->assume_out_default_left = false;
        new_task->is_categorical = false;
        num_bin = feature_num_bins_[inner_feature_index];
        new_task->is_one_hot = false;
        new_task->hist_offset = feature_hist_offsets_[inner_feature_index];
        new_task->mfb_offset = feature_mfb_offsets_[inner_feature_index];
        new_task->default_bin = feature_default_bins_[inner_feature_index];
        new_task->num_bin = num_bin;
        new_task->monotone_type = use_monotone_constraints_ ?
          monotone_constraints_[inner_feature_index] : 0;
        ++cur_task_index;
      }
    } else {
      SplitFindTask& new_task = split_find_tasks_[cur_task_index];
      const uint32_t num_bin = feature_num_bins_[inner_feature_index];
      if (is_categorical_[inner_feature_index]) {
        new_task.reverse = false;
        new_task.is_categorical = true;
        new_task.is_one_hot = (static_cast<int>(num_bin) <= max_cat_to_onehot_);
      } else {
        new_task.reverse = true;
        new_task.is_categorical = false;
        new_task.is_one_hot = false;
      }
      new_task.skip_default_bin = false;
      new_task.na_as_missing = false;
      new_task.has_missing = (missing_type != MissingType::None && !is_categorical_[inner_feature_index]);
      new_task.inner_feature_index = inner_feature_index;
      if (missing_type != MissingType::NaN && !is_categorical_[inner_feature_index]) {
        new_task.assume_out_default_left = true;
      } else {
        new_task.assume_out_default_left = false;
      }
      new_task.hist_offset = feature_hist_offsets_[inner_feature_index];
      new_task.mfb_offset = feature_mfb_offsets_[inner_feature_index];
      new_task.default_bin = feature_default_bins_[inner_feature_index];
      new_task.num_bin = num_bin;
      // categorical features carry no monotone semantics (matching the CPU path,
      // where monotone constraints only affect numerical splits)
      new_task.monotone_type = (use_monotone_constraints_ && !new_task.is_categorical) ?
        monotone_constraints_[inner_feature_index] : 0;
      ++cur_task_index;
    }
  }
  CHECK_EQ(cur_task_index, static_cast<int>(split_find_tasks_.size()));
  for (auto& task : split_find_tasks_) {
    task.real_feature_index = real_feature_index_[task.inner_feature_index];
  }

  // Task order IS the tie-break order: every best-split reduction breaks exact
  // gain ties to the lower task index. The CUDA dataset's inner feature order
  // is a storage permutation (its grouping differs from the CPU dataset's), so
  // ordering tasks by REAL feature index makes cross-feature plateau ties
  // resolve like CPU's feature scan whenever CPU's scan order is the real
  // order (it is unless CPU bundled features). Stable: a feature's own tasks
  // keep their direction order, which already matches CPU's within-feature
  // evaluation order.
  std::stable_sort(split_find_tasks_.begin(), split_find_tasks_.end(),
    [this](const SplitFindTask& a, const SplitFindTask& b) {
      return real_feature_index_[a.inner_feature_index] <
             real_feature_index_[b.inner_feature_index];
    });

  SetTaskFeaturePenalties();
  SetTaskCountUnits();

  // Both consumers of the per-task RNG state: extra_trees draws one random
  // threshold per task, cat_random_search draws the categorical subsets.
  if (extra_trees_ || cat_random_search_ > 0) {
    cuda_randoms_.Resize(num_tasks_ * 2);
    LaunchInitCUDARandomKernel();
  }

  const int num_task_blocks = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  const size_t cuda_best_leaf_split_info_buffer_size = static_cast<size_t>(num_task_blocks) * static_cast<size_t>(num_leaves_);

  cuda_leaf_best_split_info_.Resize(cuda_best_leaf_split_info_buffer_size);
  // Invalid splits leave most fields untouched. Reductions speculatively load gains and mapped readbacks copy
  // complete structs, so initialize every byte once before assigning the categorical/vector side-band pointers.
  SetCUDAMemory<CUDASplitInfo>(cuda_leaf_best_split_info_.RawData(), 0, cuda_best_leaf_split_info_buffer_size,
                              __FILE__, __LINE__);

  cuda_split_find_tasks_.Resize(num_tasks_);
  CopyFromHostToCUDADevice<SplitFindTask>(cuda_split_find_tasks_.RawData(),
                                          split_find_tasks_.data(),
                                          split_find_tasks_.size(),
                                          __FILE__,
                                          __LINE__);
  UpdateWarpFindEligibility();
  // forced-split support: per-leaf output buffer + inner-feature -> task map
  cuda_forced_split_info_.Resize(static_cast<size_t>(num_leaves_));
  SetCUDAMemory<CUDASplitInfo>(cuda_forced_split_info_.RawData(), 0,
                               static_cast<size_t>(num_leaves_), __FILE__, __LINE__);
  if (has_categorical_feature_) {
    cuda_cat_threshold_forced_.ResizeDiscard(static_cast<size_t>(num_leaves_));
    cuda_cat_threshold_real_forced_.ResizeDiscard(static_cast<size_t>(num_leaves_));
    SetCUDAMemory<uint32_t>(cuda_cat_threshold_forced_.RawData(), 0,
                            static_cast<size_t>(num_leaves_), __FILE__, __LINE__);
    SetCUDAMemory<int>(cuda_cat_threshold_real_forced_.RawData(), 0,
                       static_cast<size_t>(num_leaves_), __FILE__, __LINE__);
    LaunchAllocateForcedCatVectorsKernel(cuda_forced_split_info_.RawData(),
                                         cuda_cat_threshold_forced_.RawData(),
                                         cuda_cat_threshold_real_forced_.RawData(),
                                         static_cast<size_t>(num_leaves_));
  }
  feature_to_task_index_.assign(num_features_, -1);
  // Forced splits pin the FORWARD task where one exists (its threshold
  // semantics are direction-agnostic metadata, but keep the choice stable
  // under task reordering); single-task features take their only task.
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    const int inner_feature_index = split_find_tasks_[task_index].inner_feature_index;
    if (feature_to_task_index_[inner_feature_index] < 0 ||
        !split_find_tasks_[task_index].reverse) {
      feature_to_task_index_[inner_feature_index] = task_index;
    }
  }
  // cuda_plan key level_bynode_masks: every feature's tasks (ascending task index), for the per-leaf task lists
  feature_task_begin_.assign(static_cast<size_t>(num_features_) + 1, 0);
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    ++feature_task_begin_[static_cast<size_t>(split_find_tasks_[task_index].inner_feature_index) + 1];
  }
  for (int f = 0; f < num_features_; ++f) {
    feature_task_begin_[f + 1] += feature_task_begin_[f];
  }
  feature_task_ids_.assign(static_cast<size_t>(num_tasks_), 0);
  {
    std::vector<int> fill(feature_task_begin_.begin(), feature_task_begin_.end() - 1);
    for (int task_index = 0; task_index < num_tasks_; ++task_index) {
      feature_task_ids_[fill[split_find_tasks_[task_index].inner_feature_index]++] = task_index;
    }
  }

  const size_t output_buffer_size = 2 * static_cast<size_t>(num_tasks_);
  cuda_best_split_info_.Resize(output_buffer_size);
  SetCUDAMemory<CUDASplitInfo>(cuda_best_split_info_.RawData(), 0, output_buffer_size, __FILE__, __LINE__);

  max_num_categories_in_split_ = std::min(max_cat_threshold_, max_num_categorical_bin_ / 2);
  cuda_cat_threshold_feature_.ResizeDiscard(max_num_categories_in_split_ * output_buffer_size);
  cuda_cat_threshold_real_feature_.ResizeDiscard(max_num_categories_in_split_ * output_buffer_size);
  cuda_cat_threshold_leaf_.ResizeDiscard(max_num_categories_in_split_ * cuda_best_leaf_split_info_buffer_size);
  cuda_cat_threshold_real_leaf_.ResizeDiscard(max_num_categories_in_split_ * cuda_best_leaf_split_info_buffer_size);
  if (cuda_cat_threshold_real_leaf_.Size() > 0) {
    SetCUDAMemory<int>(cuda_cat_threshold_real_leaf_.RawData(), 0, cuda_cat_threshold_real_leaf_.Size(), __FILE__, __LINE__);
  }
  AllocateCatVectors(cuda_leaf_best_split_info_.RawData(), cuda_cat_threshold_leaf_.RawData(), cuda_cat_threshold_real_leaf_.RawData(), cuda_best_leaf_split_info_buffer_size);
  AllocateCatVectors(cuda_best_split_info_.RawData(), cuda_cat_threshold_feature_.RawData(), nullptr, output_buffer_size);
}

void CUDABestSplitFinder::ResetTrainingData(
  const hist_t* cuda_hist,
  const Dataset* train_data,
  const std::vector<uint32_t>& feature_hist_offsets) {
  cuda_hist_ = cuda_hist;
  train_data_ = train_data;
  num_features_ = train_data->num_features();
  feature_hist_offsets_ = feature_hist_offsets;
  InitFeatureMetaInfo(train_data);
  if (use_global_memory_ && !feature_hist_offsets_.empty()) {
    const size_t total_bins = static_cast<size_t>(feature_hist_offsets_.back());
    cuda_feature_hist_grad_buffer_.Resize(total_bins * 2);
    cuda_feature_hist_cnt_buffer_.Resize(total_bins * 2);
    cuda_feature_hist_hess_buffer_.Resize(total_bins * 2);
    if (has_categorical_feature_) {
      cuda_feature_hist_stat_buffer_.Resize(total_bins);
      cuda_feature_hist_index_buffer_.Resize(total_bins);
    }
  }
  cuda_is_feature_used_bytree_.Clear();
  cuda_best_split_info_.Clear();
  InitCUDAFeatureMetaInfo();
  if (vec_num_targets_ > 1) {
    InitVectorMode(vec_num_targets_);
  }
}

void CUDABestSplitFinder::ResetConfig(const Config* config, const hist_t* cuda_hist) {
  num_leaves_ = config->num_leaves;
  lambda_l1_ = config->lambda_l1;
  lambda_l2_ = config->lambda_l2;
  min_data_in_leaf_ = config->min_data_in_leaf;
  min_sum_hessian_in_leaf_ = config->min_sum_hessian_in_leaf;
  min_gain_to_split_ = config->min_gain_to_split;
  cat_smooth_ = config->cat_smooth;
  cat_l2_ = config->cat_l2;
  max_cat_threshold_ = config->max_cat_threshold;
  min_data_per_group_ = config->min_data_per_group;
  max_cat_to_onehot_ = config->max_cat_to_onehot;
  cat_random_search_ = config->cat_random_search;
  missing_value_policy_ =
      config->missing_value_policy == std::string("local_imputation") ? 1 :
      (config->missing_value_policy == std::string("random_local_imputation") ? 2 : 0);
  const bool imp_seed_changed = (missing_imputation_seed_ != config->missing_imputation_seed);
  missing_imputation_seed_ = config->missing_imputation_seed;
  extra_trees_ = config->extra_trees;
  const bool extra_seed_changed = (extra_seed_ != config->extra_seed);
  if (extra_seed_changed || imp_seed_changed) {
    extra_tree_counter_ = 0;
  }
  extra_seed_ = config->extra_seed;
  use_smoothing_ = (config->path_smooth > 0.0f);
  use_quantized_grad_ = config->use_quantized_grad;
  fp32_gain_enabled_ = (config->ResolvedCudaPrecision() == CudaPrecision::kFP32);
  path_smooth_ = config->path_smooth;
  max_delta_step_ = config->max_delta_step;
  vec_search_max_delta_step_ = VectorSearchMaxDeltaStep(config);
  cuda_hist_ = cuda_hist;

  if (exec_stream_ != nullptr) {
    // Ensure all prior work on the non-blocking exec stream has completed before
    // resizing/freeing split-info or categorical-threshold buffers on this slot.
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  }
  feature_contri_ = config->feature_contri;
  SetTaskFeaturePenalties();
  SetTaskOneHot();
  SetTaskCountUnits();
  UpdateMonotoneConstraints(config);
  if (exec_stream_ != nullptr) {
    CopyFromHostToCUDADeviceAsync<SplitFindTask>(cuda_split_find_tasks_.RawData(),
                                                 split_find_tasks_.data(),
                                                 split_find_tasks_.size(),
                                                 exec_stream_,
                                                 __FILE__,
                                                 __LINE__);
  } else {
    CopyFromHostToCUDADevice<SplitFindTask>(cuda_split_find_tasks_.RawData(),
                                            split_find_tasks_.data(),
                                            split_find_tasks_.size(),
                                            __FILE__,
                                            __LINE__);
  }
  UpdateWarpFindEligibility();

  const int num_task_blocks = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  size_t cuda_best_leaf_split_info_buffer_size = static_cast<size_t>(num_task_blocks) * static_cast<size_t>(num_leaves_);
  const size_t old_leaf_capacity = cuda_leaf_best_split_info_.Size();
  cuda_leaf_best_split_info_.Resize(cuda_best_leaf_split_info_buffer_size);
  if (cuda_best_leaf_split_info_buffer_size > old_leaf_capacity) {
    SetCUDAMemoryAsync<CUDASplitInfo>(cuda_leaf_best_split_info_.RawData() + old_leaf_capacity, 0,
      cuda_best_leaf_split_info_buffer_size - old_leaf_capacity, exec_stream_, __FILE__, __LINE__);
  }
  if (cuda_forced_split_info_.Size() < static_cast<size_t>(num_leaves_)) {
    const size_t old_forced_cap = cuda_forced_split_info_.Size();
    cuda_forced_split_info_.Resize(static_cast<size_t>(num_leaves_));
    SetCUDAMemoryAsync<CUDASplitInfo>(cuda_forced_split_info_.RawData() + old_forced_cap, 0,
      static_cast<size_t>(num_leaves_) - old_forced_cap, exec_stream_, __FILE__, __LINE__);
  }
  if (has_categorical_feature_) {
    cuda_cat_threshold_forced_.ResizeDiscard(static_cast<size_t>(num_leaves_));
    cuda_cat_threshold_real_forced_.ResizeDiscard(static_cast<size_t>(num_leaves_));
    SetCUDAMemoryAsync<uint32_t>(cuda_cat_threshold_forced_.RawData(), 0,
      static_cast<size_t>(num_leaves_), exec_stream_, __FILE__, __LINE__);
    SetCUDAMemoryAsync<int>(cuda_cat_threshold_real_forced_.RawData(), 0,
      static_cast<size_t>(num_leaves_), exec_stream_, __FILE__, __LINE__);
    LaunchAllocateForcedCatVectorsKernel(cuda_forced_split_info_.RawData(),
                                         cuda_cat_threshold_forced_.RawData(),
                                         cuda_cat_threshold_real_forced_.RawData(),
                                         static_cast<size_t>(num_leaves_));
  }
  max_num_categories_in_split_ = std::min(max_cat_threshold_, max_num_categorical_bin_ / 2);
  size_t total_cat_threshold_size = max_num_categories_in_split_ * cuda_best_leaf_split_info_buffer_size;
  cuda_cat_threshold_leaf_.ResizeDiscard(total_cat_threshold_size);
  cuda_cat_threshold_real_leaf_.ResizeDiscard(total_cat_threshold_size);
  if (total_cat_threshold_size > 0) {
    SetCUDAMemoryAsync<int>(cuda_cat_threshold_real_leaf_.RawData(), 0,
      total_cat_threshold_size, exec_stream_, __FILE__, __LINE__);
  }
  AllocateCatVectors(cuda_leaf_best_split_info_.RawData(), cuda_cat_threshold_leaf_.RawData(), cuda_cat_threshold_real_leaf_.RawData(), cuda_best_leaf_split_info_buffer_size);

  const size_t task_split_info_buffer_size = cuda_best_split_info_.Size();
  total_cat_threshold_size = max_num_categories_in_split_ * task_split_info_buffer_size;
  cuda_cat_threshold_feature_.ResizeDiscard(total_cat_threshold_size);
  cuda_cat_threshold_real_feature_.ResizeDiscard(total_cat_threshold_size);
  AllocateCatVectors(cuda_best_split_info_.RawData(), cuda_cat_threshold_feature_.RawData(), nullptr, task_split_info_buffer_size);
  if (vec_num_targets_ > 1) {
    // AllocateCatVectors zeroes vec_payload and num_vec_targets on every slot, and
    // num_leaves_ (hence cuda_leaf_best_split_info_.Size()) may have changed.
    InitVectorMode(vec_num_targets_);
  }

  // A reset can turn on a consumer of the per-task RNG state that Init left
  // unallocated, or change extra_seed_ on an already-allocated state.
  if ((extra_trees_ || cat_random_search_ > 0) &&
      (cuda_randoms_.Size() == 0 || extra_seed_changed)) {
    if (cuda_randoms_.Size() == 0) {
      cuda_randoms_.Resize(num_tasks_ * 2);
    }
    LaunchInitCUDARandomKernel();
  }

  // Re-derive CEGB penalties from the reset config while preserving per-model
  // usage history (matching CPU CostEfficientGradientBoosting::Init, which keeps
  // feature_used_in_data_ and is_feature_used_in_split_ across parameter resets).
  // Skip leaf-wise CEGB allocation entirely when oblivious growth is active.
  if (config->tree_growth == std::string("oblivious")) {
    SetCEGB({}, {}, 0.0, 0.0, train_data_, /*preserve_history=*/false);
  } else {
    SetCEGB(config->cegb_penalty_feature_coupled, config->cegb_penalty_feature_lazy,
            config->cegb_tradeoff, config->cegb_penalty_split, train_data_,
            /*preserve_history=*/true);
  }
}

void CUDABestSplitFinder::UpdateMonotoneConstraints(const Config* config) {
  use_monotone_constraints_ = !config->monotone_constraints.empty();
  monotone_constraints_.assign(num_features_, 0);
  if (use_monotone_constraints_) {
    for (int inner_feature_index = 0; inner_feature_index < num_features_; ++inner_feature_index) {
      const int real_feature_index = train_data_->RealFeatureIndex(inner_feature_index);
      monotone_constraints_[inner_feature_index] =
          config->monotone_constraints[real_feature_index];
    }
  }
  for (size_t task_index = 0; task_index < split_find_tasks_.size(); ++task_index) {
    const int inner_fidx = split_find_tasks_[task_index].inner_feature_index;
    split_find_tasks_[task_index].monotone_type =
        (use_monotone_constraints_ && !split_find_tasks_[task_index].is_categorical)
            ? monotone_constraints_[inner_fidx]
            : 0;
  }
}

void CUDABestSplitFinder::SetCEGB(
  const std::vector<double>& cegb_penalty_feature_coupled,
  const std::vector<double>& cegb_penalty_feature_lazy,
  const double cegb_tradeoff,
  const double cegb_penalty_split,
  const Dataset* train_data,
  const bool preserve_history) {
  cegb_tradeoff_ = cegb_tradeoff;
  cegb_tradeoff_times_penalty_split_ =
      (cegb_tradeoff > 0.0 && cegb_penalty_split > 0.0) ? (cegb_tradeoff * cegb_penalty_split) : 0.0;
  cegb_penalty_feature_coupled_ = cegb_penalty_feature_coupled;
  cegb_penalty_feature_lazy_ = cegb_penalty_feature_lazy;
  if (!cegb_penalty_feature_coupled_.empty() &&
      cegb_penalty_feature_coupled_.size() != static_cast<size_t>(train_data->num_total_features())) {
    Log::Fatal("cegb_penalty_feature_coupled should be the same size as feature number.");
  }
  if (!cegb_penalty_feature_lazy_.empty() &&
      cegb_penalty_feature_lazy_.size() != static_cast<size_t>(train_data->num_total_features())) {
    Log::Fatal("cegb_penalty_feature_lazy should be the same size as feature number.");
  }
  const bool any_pos_coupled = std::any_of(
      cegb_penalty_feature_coupled_.begin(), cegb_penalty_feature_coupled_.end(),
      [](double v) { return v > 0.0; });
  const bool any_pos_lazy = std::any_of(
      cegb_penalty_feature_lazy_.begin(), cegb_penalty_feature_lazy_.end(),
      [](double v) { return v > 0.0; });
  cegb_has_lazy_ = (cegb_tradeoff > 0.0) && any_pos_lazy;
  // Active iff tradeoff > 0 and there is a positive split, coupled, or lazy penalty.
  cegb_use_ = (cegb_tradeoff > 0.0) &&
              ((cegb_tradeoff_times_penalty_split_ > 0.0) || any_pos_coupled || cegb_has_lazy_);
  if (!cegb_use_) {
    cegb_is_feature_used_in_split_.clear();
    cuda_cegb_lazy_bitset_.Clear();
    cuda_cegb_lazy_penalty_per_feature_.Clear();
    cuda_cegb_lazy_cost_smaller_.Clear();
    cuda_cegb_lazy_cost_larger_.Clear();
    cegb_lazy_words_per_feature_ = 0;
    return;
  }
  // real_fidx for each task (parallel to split_find_tasks_).
  cegb_task_real_fidx_.resize(num_tasks_);
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    const int inner_feature_index = split_find_tasks_[task_index].inner_feature_index;
    cegb_task_real_fidx_[task_index] = train_data->RealFeatureIndex(inner_feature_index);
  }
  // Preserve coupled-feature usage history across parameter resets when shapes match.
  const bool keep_coupled =
      preserve_history &&
      cegb_is_feature_used_in_split_.size() == static_cast<size_t>(num_features_);
  if (!keep_coupled) {
    cegb_is_feature_used_in_split_.assign(num_features_, 0);
  }
  cegb_host_task_penalty_.assign(num_tasks_, 0.0);
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    if (!cegb_penalty_feature_coupled_.empty()) {
      const int inner_fidx = split_find_tasks_[task_index].inner_feature_index;
      if (!cegb_is_feature_used_in_split_[inner_fidx]) {
        const int real_fidx = cegb_task_real_fidx_[task_index];
        cegb_host_task_penalty_[task_index] =
            cegb_tradeoff_ * cegb_penalty_feature_coupled_[real_fidx];
      }
    }
  }
  cuda_task_cegb_penalty_.Resize(static_cast<size_t>(num_tasks_));
  CopyFromHostToCUDADevice<double>(cuda_task_cegb_penalty_.RawData(),
                                   cegb_host_task_penalty_.data(),
                                   cegb_host_task_penalty_.size(), __FILE__, __LINE__);
  if (cegb_has_lazy_) {
    const data_size_t num_data = train_data->num_data();
    const size_t new_words_per_feature = (static_cast<size_t>(num_data) + 31u) / 32u;
    const size_t total_words = static_cast<size_t>(num_features_) * new_words_per_feature;
    const bool keep_lazy =
        preserve_history &&
        cegb_lazy_words_per_feature_ == new_words_per_feature &&
        cuda_cegb_lazy_bitset_.Size() == total_words;
    cegb_lazy_words_per_feature_ = new_words_per_feature;
    if (!keep_lazy) {
      cuda_cegb_lazy_bitset_.Resize(total_words);
      if (total_words > 0) {
        SetCUDAMemoryAsync<uint32_t>(cuda_cegb_lazy_bitset_.RawData(), 0, total_words,
                                     exec_stream_, __FILE__, __LINE__);
      }
    }
    std::vector<double> host_lazy_penalty(static_cast<size_t>(num_features_), 0.0);
    for (int f = 0; f < num_features_; ++f) {
      const int real_fidx = train_data->RealFeatureIndex(f);
      host_lazy_penalty[f] = cegb_tradeoff_ * cegb_penalty_feature_lazy_[real_fidx];
    }
    cuda_cegb_lazy_penalty_per_feature_.InitFromHostVector(host_lazy_penalty);
    cuda_cegb_lazy_cost_smaller_.Resize(static_cast<size_t>(num_features_));
    cuda_cegb_lazy_cost_larger_.Resize(static_cast<size_t>(num_features_));
  } else {
    cuda_cegb_lazy_bitset_.Clear();
    cuda_cegb_lazy_penalty_per_feature_.Clear();
    cuda_cegb_lazy_cost_smaller_.Clear();
    cuda_cegb_lazy_cost_larger_.Clear();
    cegb_lazy_words_per_feature_ = 0;
  }
}

void CUDABestSplitFinder::GetLeafBestSplitInfo(const int leaf_index, CUDASplitInfo* out) const {
  const CUDASplitInfo* src = cuda_leaf_best_split_info_.RawDataReadOnly() + leaf_index;
  if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToHostAsync<CUDASplitInfo>(out, src, 1, exec_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  } else {
    CopyFromCUDADeviceToHost<CUDASplitInfo>(out, src, 1, __FILE__, __LINE__);
  }
  out->ScrubDevicePointers();
}

void CUDABestSplitFinder::MarkFeatureUsedInSplit(const int inner_feature_index) {
  if (!cegb_use_ || cegb_penalty_feature_coupled_.empty()) {
    return;
  }
  if (inner_feature_index < 0 ||
      inner_feature_index >= static_cast<int>(cegb_is_feature_used_in_split_.size())) {
    return;
  }
  if (cegb_is_feature_used_in_split_[inner_feature_index]) {
    return;
  }
  cegb_is_feature_used_in_split_[inner_feature_index] = 1;
  // Zero the coupled penalty for every task belonging to this feature. The tasks
  // of one feature are contiguous in split_find_tasks_ (built in feature order),
  // so refresh them with a SINGLE H2D copy of the [first, last] span instead of
  // one 1-double copy per task. Any non-matching task that happens to fall inside
  // the span is copied with its unchanged host value, so the span copy is safe
  // even if the contiguity assumption is ever weakened.
  int first_task = -1;
  int last_task = -1;
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    if (split_find_tasks_[task_index].inner_feature_index == inner_feature_index) {
      if (first_task < 0) {
        first_task = task_index;
      }
      last_task = task_index;
      cegb_host_task_penalty_[task_index] = 0.0;
    }
  }
  if (first_task >= 0) {
    const size_t count = static_cast<size_t>(last_task - first_task + 1);
    if (exec_stream_ != nullptr) {
      CopyFromHostToCUDADeviceAsync<double>(cuda_task_cegb_penalty_.RawData() + first_task,
                                            cegb_host_task_penalty_.data() + first_task,
                                            count, exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromHostToCUDADevice<double>(cuda_task_cegb_penalty_.RawData() + first_task,
                                       cegb_host_task_penalty_.data() + first_task,
                                       count, __FILE__, __LINE__);
    }
  }
}

void CUDABestSplitFinder::SyncCEGBUsedFeatures(const std::vector<int>& used_real_features,
                                               bool reset_existing) {
  if (!cegb_use_ || cegb_penalty_feature_coupled_.empty() || train_data_ == nullptr) {
    return;
  }
  if (reset_existing ||
      cegb_is_feature_used_in_split_.size() != static_cast<size_t>(num_features_)) {
    cegb_is_feature_used_in_split_.assign(static_cast<size_t>(num_features_), 0);
  }
  for (int rf : used_real_features) {
    const int inner = train_data_->InnerFeatureIndex(rf);
    if (inner >= 0 && inner < num_features_) {
      cegb_is_feature_used_in_split_[static_cast<size_t>(inner)] = 1;
    }
  }
  cegb_host_task_penalty_.assign(num_tasks_, 0.0);
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    const int inner_fidx = split_find_tasks_[task_index].inner_feature_index;
    if (!cegb_is_feature_used_in_split_[static_cast<size_t>(inner_fidx)]) {
      const int real_fidx = cegb_task_real_fidx_[task_index];
      if (cegb_penalty_feature_coupled_[real_fidx] > 0.0) {
        cegb_host_task_penalty_[task_index] =
            cegb_tradeoff_ * cegb_penalty_feature_coupled_[real_fidx];
      }
    }
  }
  if (num_tasks_ > 0 && cuda_task_cegb_penalty_.Size() >= static_cast<size_t>(num_tasks_)) {
    if (exec_stream_ != nullptr) {
      CopyFromHostToCUDADeviceAsync<double>(cuda_task_cegb_penalty_.RawData(),
                                            cegb_host_task_penalty_.data(),
                                            static_cast<size_t>(num_tasks_), exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromHostToCUDADevice<double>(cuda_task_cegb_penalty_.RawData(),
                                       cegb_host_task_penalty_.data(),
                                       static_cast<size_t>(num_tasks_), __FILE__, __LINE__);
    }
  }
}

void CUDABestSplitFinder::SaveCEGBHistory(std::vector<int8_t>* out_used_features,
                                          std::vector<uint32_t>* out_lazy_bitset,
                                          cudaStream_t stream) const {
  out_used_features->clear();
  out_lazy_bitset->clear();
  if (!cegb_use_) {
    return;
  }
  if (!cegb_penalty_feature_coupled_.empty()) {
    *out_used_features = cegb_is_feature_used_in_split_;
  }
  if (cegb_has_lazy_ && cuda_cegb_lazy_bitset_.Size() > 0) {
    out_lazy_bitset->resize(cuda_cegb_lazy_bitset_.Size());
    cudaStream_t s = (stream != nullptr) ? stream : exec_stream_;
    if (s != nullptr) {
      CopyFromCUDADeviceToHostAsync<uint32_t>(out_lazy_bitset->data(),
                                              cuda_cegb_lazy_bitset_.RawDataReadOnly(),
                                              cuda_cegb_lazy_bitset_.Size(), s, __FILE__, __LINE__);
      SynchronizeCUDAStream(s, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<uint32_t>(out_lazy_bitset->data(),
                                         cuda_cegb_lazy_bitset_.RawDataReadOnly(),
                                         cuda_cegb_lazy_bitset_.Size(), __FILE__, __LINE__);
    }
  }
}

void CUDABestSplitFinder::RestoreCEGBHistory(const std::vector<int8_t>& used_features,
                                             const std::vector<uint32_t>& lazy_bitset,
                                             cudaStream_t stream) {
  if (!cegb_use_) {
    return;
  }
  cudaStream_t s = (stream != nullptr) ? stream : exec_stream_;
  if (!cegb_penalty_feature_coupled_.empty()) {
    if (used_features.size() == static_cast<size_t>(num_features_)) {
      cegb_is_feature_used_in_split_ = used_features;
    } else {
      cegb_is_feature_used_in_split_.assign(static_cast<size_t>(num_features_), 0);
    }
    cegb_host_task_penalty_.assign(num_tasks_, 0.0);
    for (int task_index = 0; task_index < num_tasks_; ++task_index) {
      const int inner_fidx = split_find_tasks_[task_index].inner_feature_index;
      if (!cegb_is_feature_used_in_split_[static_cast<size_t>(inner_fidx)]) {
        const int real_fidx = cegb_task_real_fidx_[task_index];
        if (cegb_penalty_feature_coupled_[real_fidx] > 0.0) {
          cegb_host_task_penalty_[task_index] =
              cegb_tradeoff_ * cegb_penalty_feature_coupled_[real_fidx];
        }
      }
    }
    if (num_tasks_ > 0 && cuda_task_cegb_penalty_.Size() >= static_cast<size_t>(num_tasks_)) {
      if (s != nullptr) {
        CopyFromHostToCUDADeviceAsync<double>(cuda_task_cegb_penalty_.RawData(),
                                              cegb_host_task_penalty_.data(),
                                              static_cast<size_t>(num_tasks_), s, __FILE__, __LINE__);
      } else {
        CopyFromHostToCUDADevice<double>(cuda_task_cegb_penalty_.RawData(),
                                         cegb_host_task_penalty_.data(),
                                         static_cast<size_t>(num_tasks_), __FILE__, __LINE__);
      }
    }
  }
  if (cegb_has_lazy_ && cuda_cegb_lazy_bitset_.Size() > 0) {
    if (lazy_bitset.size() == cuda_cegb_lazy_bitset_.Size()) {
      if (s != nullptr) {
        CopyFromHostToCUDADeviceAsync<uint32_t>(cuda_cegb_lazy_bitset_.RawData(),
                                                lazy_bitset.data(),
                                                lazy_bitset.size(), s, __FILE__, __LINE__);
      } else {
        CopyFromHostToCUDADevice<uint32_t>(cuda_cegb_lazy_bitset_.RawData(),
                                           lazy_bitset.data(),
                                           lazy_bitset.size(), __FILE__, __LINE__);
      }
    } else {
      SetCUDAMemoryAsync<uint32_t>(cuda_cegb_lazy_bitset_.RawData(), 0,
                                   cuda_cegb_lazy_bitset_.Size(), s, __FILE__, __LINE__);
    }
  }
}

void CUDABestSplitFinder::ClearCEGBHistory(cudaStream_t stream) {
  RestoreCEGBHistory({}, {}, stream);
}

void CUDABestSplitFinder::BeforeTrain(const std::vector<int8_t>& is_feature_used_bytree) {
  active_extra_tree_counter_ = extra_tree_counter_;
  if (extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ == 2) {
    ++extra_tree_counter_;
  }
  // NOTE: CEGB's is_feature_used_in_split_ is intentionally NOT reset here. On the
  // CPU path it accumulates across the whole model (cleared only once, at session
  // init), so the coupled penalty for a feature is paid once for the entire model.

  UploadTreeStartMeta<int8_t>(cuda_is_feature_used_bytree_.RawData(), is_feature_used_bytree.data(),
                              is_feature_used_bytree.size());
  // hybrid batched find: compact the task grid to this tree's feature sample
  // (see host_used_task_indices_); only rebuilt/uploaded when sampling is active
  host_used_task_indices_.clear();
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    if (is_feature_used_bytree[split_find_tasks_[task_index].inner_feature_index]) {
      host_used_task_indices_.push_back(task_index);
    }
  }
  num_used_tasks_ = static_cast<int>(host_used_task_indices_.size());
  if (num_used_tasks_ < num_tasks_ && num_used_tasks_ > 0) {
    if (cuda_used_task_indices_.Size() < static_cast<size_t>(num_tasks_)) {
      cuda_used_task_indices_.Resize(static_cast<size_t>(num_tasks_));
    }
    UploadTreeStartMeta<int>(cuda_used_task_indices_.RawData(), host_used_task_indices_.data(),
                             host_used_task_indices_.size());
  }
  // Direction-grouped numerical launch order and compact categorical task list for the non-quantized
  // 1-thread-per-task level finder (warps stay uniform across reverse, na_missing_head, and plain forward
  // scans; mixed categorical datasets run numerical tasks on the thread kernel and categorical tasks on the
  // block kernel).
  nonquant_task_order_used_ = false;
  nonquant_num_numerical_used_ = 0;
  nonquant_num_cat_used_ = 0;
  nonquant_task_order_len_ = 0;
  if (!use_quantized_grad_ && FalcataPlan::Get().find_nonquant_thread &&
      !fp32_gain_enabled_ && num_used_tasks_ > 0) {
    if (has_categorical_feature_ || nonquant_has_mixed_direction_) {
      const bool all_tasks = (num_used_tasks_ == num_tasks_);
      if (all_tasks && nonquant_task_order_all_tasks_) {
        nonquant_num_numerical_used_ = nonquant_all_num_numerical_;
        nonquant_num_cat_used_ = nonquant_all_num_cat_;
        nonquant_task_order_len_ = nonquant_all_order_len_;
      } else {
        int num_numerical = 0;
        BuildNonquantTaskLists(
            host_used_task_indices_, &host_nonquant_task_order_,
            has_categorical_feature_ ? &host_nonquant_cat_task_indices_ : nullptr,
            &num_numerical);
        nonquant_num_numerical_used_ = num_numerical;
        nonquant_num_cat_used_ = has_categorical_feature_ ?
          static_cast<int>(host_nonquant_cat_task_indices_.size()) : 0;
        nonquant_task_order_len_ = static_cast<int>(host_nonquant_task_order_.size());
        if (nonquant_task_order_len_ > 0) {
          const size_t max_order_cap = static_cast<size_t>(
              nonquant_num_numerical_tasks_ + (nonquant_has_mixed_direction_ ? 2 * WARPSIZE : 0));
          if (cuda_nonquant_task_order_.Size() < max_order_cap) {
            cuda_nonquant_task_order_.Resize(max_order_cap);
          }
          UploadTreeStartMeta<int>(cuda_nonquant_task_order_.RawData(), host_nonquant_task_order_.data(),
                                   host_nonquant_task_order_.size());
        }
        if (nonquant_num_cat_used_ > 0) {
          if (cuda_nonquant_cat_task_indices_.Size() < static_cast<size_t>(nonquant_num_cat_tasks_)) {
            cuda_nonquant_cat_task_indices_.Resize(static_cast<size_t>(nonquant_num_cat_tasks_));
          }
          UploadTreeStartMeta<int>(cuda_nonquant_cat_task_indices_.RawData(),
                                   host_nonquant_cat_task_indices_.data(),
                                   host_nonquant_cat_task_indices_.size());
        }
        nonquant_task_order_all_tasks_ = all_tasks;
        nonquant_all_num_numerical_ = nonquant_num_numerical_used_;
        nonquant_all_num_cat_ = nonquant_num_cat_used_;
        nonquant_all_order_len_ = nonquant_task_order_len_;
      }
      nonquant_task_order_used_ = (nonquant_task_order_len_ > 0);
    } else {
      nonquant_num_numerical_used_ = num_used_tasks_;
      nonquant_num_cat_used_ = 0;
      nonquant_task_order_len_ = num_used_tasks_;
    }
  }
  // the level warp finder's launch order on a dataset that mixes narrow (<= 8 scan positions) and wide tasks (or
  // warp-eligible numerical tasks and block-only categorical tasks): the used narrow tasks first (eight per warp as
  // 4-lane groups), then the used wide ones (a warp each). Every item still writes at its own task index. On a
  // pure-warp dataset of one kind the used-task list is already in launch order.
  // cuda_plan key find_group_direction: the narrow tasks in the order grouped by scan direction (a warp of eight
  // 4-lane groups then runs one WarpFindBest body), also on a dataset of narrow tasks only
  warp_find_num_narrow_used_ = 0;
  warp_find_num_wide_used_ = 0;
  warp_find_order_pad_ = 0;
  warp_find_order_used_ = false;
  num_block_only_used_ = 0;
  if (!warp_find_eligible_ || num_used_tasks_ == 0) {
    return;
  }
  const bool group_direction = warp_find_narrow_mixed_direction_ && FalcataPlan::Get().find_group_direction;
  const bool need_order = warp_find_has_block_tasks_ ||
    (warp_find_num_narrow_ > 0 && (warp_find_num_narrow_ < num_tasks_ || group_direction));
  if (!need_order) {
    if (warp_find_max_positions_ <= 8) {
      warp_find_num_narrow_used_ = num_used_tasks_;
    } else {
      warp_find_num_wide_used_ = num_used_tasks_;
    }
    return;
  }
  warp_find_order_used_ = true;
  if (num_used_tasks_ == num_tasks_ && warp_find_order_all_tasks_) {
    // every task used: the order (and block-only list in mixed mode) is a function of the task list alone (shape
    // metadata, like the tasks themselves) and was uploaded by an earlier tree
    warp_find_num_narrow_used_ = warp_find_all_num_narrow_;
    warp_find_order_pad_ = warp_find_all_pad_;
    warp_find_num_wide_used_ = warp_find_all_num_wide_;
    num_block_only_used_ = warp_find_all_num_block_;
    return;
  }
  warp_find_order_pad_ = 0;
  host_warp_find_order_.clear();
  host_block_only_task_indices_.clear();
  // (narrow, reverse) classes in launch order: narrow reverse, narrow forward, then the wide ones (either way)
  for (const int cls : {3, 2, 0}) {
    const int narrow = cls >> 1;
    for (int k = 0; k < num_used_tasks_; ++k) {
      const int task_index = host_used_task_indices_[k];
      if (!warp_find_task_eligible_[task_index]) continue;
      if (warp_find_task_narrow_[task_index] != narrow) continue;
      if (narrow && group_direction && static_cast<int>(split_find_tasks_[task_index].reverse) != (cls & 1)) {
        continue;
      }
      if (narrow && !group_direction && cls == 2) continue;  // the narrow tasks went out in the first pass
      host_warp_find_order_.push_back(task_index);
    }
    // the reverse group fills whole warps (eight items each): at a level of few leaves the launch takes as long
    // as its slowest warp, and one warp with both directions runs both bodies; the padding slots (-1) return
    while (cls == 3 && group_direction && host_warp_find_order_.size() % 8 != 0) {
      host_warp_find_order_.push_back(-1);
      ++warp_find_order_pad_;
    }
    if (narrow) warp_find_num_narrow_used_ = static_cast<int>(host_warp_find_order_.size());
  }
  warp_find_num_wide_used_ = static_cast<int>(host_warp_find_order_.size()) - warp_find_num_narrow_used_;
  if (!host_warp_find_order_.empty()) {
    if (cuda_warp_find_order_.Size() < host_warp_find_order_.size()) {
      cuda_warp_find_order_.Resize(static_cast<size_t>(num_tasks_) + 8);
    }
    UploadTreeStartMeta<int>(cuda_warp_find_order_.RawData(), host_warp_find_order_.data(),
                             host_warp_find_order_.size());
  }
  if (warp_find_has_block_tasks_) {
    for (int k = 0; k < num_used_tasks_; ++k) {
      const int task_index = host_used_task_indices_[k];
      if (!warp_find_task_eligible_[task_index]) {
        host_block_only_task_indices_.push_back(task_index);
      }
    }
    num_block_only_used_ = static_cast<int>(host_block_only_task_indices_.size());
    if (num_block_only_used_ > 0) {
      if (cuda_block_only_task_indices_.Size() < host_block_only_task_indices_.size()) {
        cuda_block_only_task_indices_.Resize(static_cast<size_t>(warp_find_num_block_tasks_));
      }
      UploadTreeStartMeta<int>(cuda_block_only_task_indices_.RawData(), host_block_only_task_indices_.data(),
                               host_block_only_task_indices_.size());
    }
  }
  warp_find_order_all_tasks_ = num_used_tasks_ == num_tasks_;
  warp_find_all_num_narrow_ = warp_find_num_narrow_used_;
  warp_find_all_pad_ = warp_find_order_pad_;
  warp_find_all_num_wide_ = warp_find_num_wide_used_;
  warp_find_all_num_block_ = num_block_only_used_;
}

bool CUDABestSplitFinder::PrecomputeBeforeTrain(
    const std::vector<int8_t>& is_feature_used_bytree,
    PrefillMetaBatch* batch,
    PrecomputedBeforeTrain* out) const {
  if (batch == nullptr || out == nullptr) {
    return false;
  }
  if (cuda_is_feature_used_bytree_.Size() != is_feature_used_bytree.size()) {
    return false;
  }
  if (!batch->AddTyped(const_cast<int8_t*>(cuda_is_feature_used_bytree_.RawDataReadOnly()),
                       is_feature_used_bytree.data(), is_feature_used_bytree.size())) {
    return false;
  }
  out->used_task_indices.clear();
  out->used_task_indices.reserve(static_cast<size_t>(num_tasks_));
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    if (is_feature_used_bytree[split_find_tasks_[task_index].inner_feature_index]) {
      out->used_task_indices.push_back(task_index);
    }
  }
  out->num_used_tasks = static_cast<int>(out->used_task_indices.size());
  if (out->num_used_tasks < num_tasks_ && out->num_used_tasks > 0) {
    if (cuda_used_task_indices_.Size() < static_cast<size_t>(num_tasks_)) {
      return false;
    }
    if (!batch->AddTyped(const_cast<int*>(cuda_used_task_indices_.RawDataReadOnly()),
                         out->used_task_indices.data(), out->used_task_indices.size())) {
      return false;
    }
  }
  out->nonquant_task_order_used = false;
  out->nonquant_num_numerical_used = 0;
  out->nonquant_num_cat_used = 0;
  out->nonquant_task_order_len = 0;
  out->update_nonquant_all_tasks_cache = false;
  out->nonquant_task_order_all_tasks = false;
  if (!use_quantized_grad_ && FalcataPlan::Get().find_nonquant_thread &&
      !fp32_gain_enabled_ && out->num_used_tasks > 0) {
    if (has_categorical_feature_ || nonquant_has_mixed_direction_) {
      const bool all_tasks = (out->num_used_tasks == num_tasks_);
      if (all_tasks && nonquant_task_order_all_tasks_) {
        out->nonquant_num_numerical_used = nonquant_all_num_numerical_;
        out->nonquant_num_cat_used = nonquant_all_num_cat_;
        out->nonquant_task_order_len = nonquant_all_order_len_;
      } else {
        int num_numerical = 0;
        BuildNonquantTaskLists(
            out->used_task_indices, &out->nonquant_task_order,
            has_categorical_feature_ ? &out->nonquant_cat_task_indices : nullptr,
            &num_numerical);
        out->nonquant_num_numerical_used = num_numerical;
        out->nonquant_num_cat_used = has_categorical_feature_ ?
          static_cast<int>(out->nonquant_cat_task_indices.size()) : 0;
        out->nonquant_task_order_len = static_cast<int>(out->nonquant_task_order.size());
        if (out->nonquant_task_order_len > 0) {
          if (cuda_nonquant_task_order_.Size() < out->nonquant_task_order.size()) {
            return false;
          }
          if (!batch->AddTyped(const_cast<int*>(cuda_nonquant_task_order_.RawDataReadOnly()),
                               out->nonquant_task_order.data(), out->nonquant_task_order.size())) {
            return false;
          }
        }
        if (out->nonquant_num_cat_used > 0) {
          if (cuda_nonquant_cat_task_indices_.Size() < out->nonquant_cat_task_indices.size()) {
            return false;
          }
          if (!batch->AddTyped(const_cast<int*>(cuda_nonquant_cat_task_indices_.RawDataReadOnly()),
                               out->nonquant_cat_task_indices.data(),
                               out->nonquant_cat_task_indices.size())) {
            return false;
          }
        }
        out->update_nonquant_all_tasks_cache = true;
        out->nonquant_task_order_all_tasks = all_tasks;
      }
      out->nonquant_task_order_used = (out->nonquant_task_order_len > 0);
    } else {
      out->nonquant_num_numerical_used = out->num_used_tasks;
      out->nonquant_num_cat_used = 0;
      out->nonquant_task_order_len = out->num_used_tasks;
    }
  }
  // The same launch order and block-only list as BeforeTrain (keep the two in step), with the uploads queued in the
  // batch; a device buffer BeforeTrain would have to grow declines the precompute instead.
  out->warp_find_num_narrow_used = 0;
  out->warp_find_num_wide_used = 0;
  out->warp_find_order_pad = 0;
  out->warp_find_order_used = false;
  out->num_block_only_used = 0;
  out->update_all_tasks_cache = false;
  out->warp_find_order_all_tasks = false;
  if (!warp_find_eligible_ || out->num_used_tasks == 0) {
    return true;
  }
  const bool group_direction = warp_find_narrow_mixed_direction_ && FalcataPlan::Get().find_group_direction;
  const bool need_order = warp_find_has_block_tasks_ ||
    (warp_find_num_narrow_ > 0 && (warp_find_num_narrow_ < num_tasks_ || group_direction));
  if (!need_order) {
    if (warp_find_max_positions_ <= 8) {
      out->warp_find_num_narrow_used = out->num_used_tasks;
    } else {
      out->warp_find_num_wide_used = out->num_used_tasks;
    }
    return true;
  }
  out->warp_find_order_used = true;
  if (out->num_used_tasks == num_tasks_ && warp_find_order_all_tasks_) {
    out->warp_find_num_narrow_used = warp_find_all_num_narrow_;
    out->warp_find_order_pad = warp_find_all_pad_;
    out->warp_find_num_wide_used = warp_find_all_num_wide_;
    out->num_block_only_used = warp_find_all_num_block_;
    return true;
  }
  out->warp_find_order.clear();
  out->warp_find_order.reserve(static_cast<size_t>(out->num_used_tasks) + 8);
  out->block_only_task_indices.clear();
  for (const int cls : {3, 2, 0}) {
    const int narrow = cls >> 1;
    for (int k = 0; k < out->num_used_tasks; ++k) {
      const int task_index = out->used_task_indices[k];
      if (!warp_find_task_eligible_[task_index]) continue;
      if (warp_find_task_narrow_[task_index] != narrow) continue;
      if (narrow && group_direction && static_cast<int>(split_find_tasks_[task_index].reverse) != (cls & 1)) {
        continue;
      }
      if (narrow && !group_direction && cls == 2) continue;
      out->warp_find_order.push_back(task_index);
    }
    while (cls == 3 && group_direction && out->warp_find_order.size() % 8 != 0) {
      out->warp_find_order.push_back(-1);
      ++out->warp_find_order_pad;
    }
    if (narrow) out->warp_find_num_narrow_used = static_cast<int>(out->warp_find_order.size());
  }
  out->warp_find_num_wide_used = static_cast<int>(out->warp_find_order.size()) - out->warp_find_num_narrow_used;
  if (!out->warp_find_order.empty()) {
    if (cuda_warp_find_order_.Size() < out->warp_find_order.size()) {
      return false;
    }
    if (!batch->AddTyped(const_cast<int*>(cuda_warp_find_order_.RawDataReadOnly()),
                         out->warp_find_order.data(), out->warp_find_order.size())) {
      return false;
    }
  }
  if (warp_find_has_block_tasks_) {
    for (int k = 0; k < out->num_used_tasks; ++k) {
      const int task_index = out->used_task_indices[k];
      if (!warp_find_task_eligible_[task_index]) {
        out->block_only_task_indices.push_back(task_index);
      }
    }
    out->num_block_only_used = static_cast<int>(out->block_only_task_indices.size());
    if (out->num_block_only_used > 0) {
      if (cuda_block_only_task_indices_.Size() < out->block_only_task_indices.size()) {
        return false;
      }
      if (!batch->AddTyped(const_cast<int*>(cuda_block_only_task_indices_.RawDataReadOnly()),
                           out->block_only_task_indices.data(), out->block_only_task_indices.size())) {
        return false;
      }
    }
  }
  out->update_all_tasks_cache = true;
  out->warp_find_order_all_tasks = out->num_used_tasks == num_tasks_;
  return true;
}

void CUDABestSplitFinder::ApplyPrecomputedBeforeTrain(PrecomputedBeforeTrain* pre) {
  active_extra_tree_counter_ = extra_tree_counter_;
  if (extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ == 2) {
    ++extra_tree_counter_;
  }
  host_used_task_indices_.swap(pre->used_task_indices);
  num_used_tasks_ = pre->num_used_tasks;
  nonquant_num_numerical_used_ = pre->nonquant_num_numerical_used;
  nonquant_num_cat_used_ = pre->nonquant_num_cat_used;
  nonquant_task_order_len_ = pre->nonquant_task_order_len;
  nonquant_task_order_used_ = pre->nonquant_task_order_used;
  if (pre->update_nonquant_all_tasks_cache) {
    host_nonquant_task_order_.swap(pre->nonquant_task_order);
    host_nonquant_cat_task_indices_.swap(pre->nonquant_cat_task_indices);
    nonquant_task_order_all_tasks_ = pre->nonquant_task_order_all_tasks;
    nonquant_all_num_numerical_ = nonquant_num_numerical_used_;
    nonquant_all_num_cat_ = nonquant_num_cat_used_;
    nonquant_all_order_len_ = nonquant_task_order_len_;
  }
  warp_find_num_narrow_used_ = pre->warp_find_num_narrow_used;
  warp_find_num_wide_used_ = pre->warp_find_num_wide_used;
  warp_find_order_pad_ = pre->warp_find_order_pad;
  warp_find_order_used_ = pre->warp_find_order_used;
  num_block_only_used_ = pre->num_block_only_used;
  if (pre->update_all_tasks_cache) {
    host_warp_find_order_.swap(pre->warp_find_order);
    host_block_only_task_indices_.swap(pre->block_only_task_indices);
    warp_find_order_all_tasks_ = pre->warp_find_order_all_tasks;
    warp_find_all_num_narrow_ = warp_find_num_narrow_used_;
    warp_find_all_pad_ = warp_find_order_pad_;
    warp_find_all_num_wide_ = warp_find_num_wide_used_;
    warp_find_all_num_block_ = num_block_only_used_;
  }
}

void CUDABestSplitFinder::FindBestSplitsForLeaf(
  const CUDALeafSplitsStruct* smaller_leaf_splits,
  const CUDALeafSplitsStruct* larger_leaf_splits,
  const int smaller_leaf_index,
  const int larger_leaf_index,
  const data_size_t num_data_in_smaller_leaf,
  const data_size_t num_data_in_larger_leaf,
  const double sum_hessians_in_smaller_leaf,
  const double sum_hessians_in_larger_leaf,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const uint8_t smaller_num_bits_in_histogram_bins,
  const uint8_t larger_num_bits_in_histogram_bins,
  const bool smaller_leaf_below_max_depth,
  const bool larger_leaf_below_max_depth,
  const double smaller_leaf_constraint_min,
  const double smaller_leaf_constraint_max,
  const double larger_leaf_constraint_min,
  const double larger_leaf_constraint_max,
  const bool synchronize,
  const double smaller_monotone_penalty_factor,
  const double larger_monotone_penalty_factor) {
  const bool is_smaller_leaf_valid = (num_data_in_smaller_leaf > min_data_in_leaf_ &&
    sum_hessians_in_smaller_leaf > min_sum_hessian_in_leaf_ &&
    smaller_leaf_below_max_depth);
  const bool is_larger_leaf_valid = (num_data_in_larger_leaf > min_data_in_leaf_ &&
    sum_hessians_in_larger_leaf > min_sum_hessian_in_leaf_ && larger_leaf_index >= 0 &&
    larger_leaf_below_max_depth);
  if (cegb_has_lazy_) {
    if (is_smaller_leaf_valid) {
      LaunchComputeCEGBLazyCostKernel(smaller_leaf_splits, num_data_in_smaller_leaf,
                                      cuda_cegb_lazy_cost_smaller_.RawData(), cuda_streams_[0]);
    }
    if (is_larger_leaf_valid) {
      LaunchComputeCEGBLazyCostKernel(larger_leaf_splits, num_data_in_larger_leaf,
                                      cuda_cegb_lazy_cost_larger_.RawData(), cuda_streams_[1]);
    }
    if (nccl_communicator_ != nullptr && num_features_ > 0 &&
        (is_smaller_leaf_valid || is_larger_leaf_valid)) {
      if (cegb_nccl_ready_events_[0] == nullptr) {
        cegb_nccl_ready_events_[0] = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
      }
      if (cegb_nccl_ready_events_[1] == nullptr) {
        cegb_nccl_ready_events_[1] = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
      }
      if (cegb_nccl_done_event_ == nullptr) {
        cegb_nccl_done_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
      }
      cudaStream_t reduce_stream = (nccl_stream_ != nullptr) ? nccl_stream_ : cuda_streams_[0];
      if (is_smaller_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaEventRecord(cegb_nccl_ready_events_[0], cuda_streams_[0]));
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(reduce_stream, cegb_nccl_ready_events_[0], 0));
      }
      if (is_larger_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaEventRecord(cegb_nccl_ready_events_[1], cuda_streams_[1]));
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(reduce_stream, cegb_nccl_ready_events_[1], 0));
      }
      const bool both_valid = is_smaller_leaf_valid && is_larger_leaf_valid;
      if (both_valid) {
        NCCLGroupStart();
      }
      if (is_smaller_leaf_valid) {
        NCCLAllReduce<double>(
            cuda_cegb_lazy_cost_smaller_.RawDataReadOnly(),
            cuda_cegb_lazy_cost_smaller_.RawData(),
            static_cast<size_t>(num_features_),
            ncclFloat64, ncclSum, nccl_communicator_, reduce_stream);
      }
      if (is_larger_leaf_valid) {
        NCCLAllReduce<double>(
            cuda_cegb_lazy_cost_larger_.RawDataReadOnly(),
            cuda_cegb_lazy_cost_larger_.RawData(),
            static_cast<size_t>(num_features_),
            ncclFloat64, ncclSum, nccl_communicator_, reduce_stream);
      }
      if (both_valid) {
        NCCLGroupEnd();
      }
      CUDASUCCESS_OR_FATAL(cudaEventRecord(cegb_nccl_done_event_, reduce_stream));
      if (is_smaller_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], cegb_nccl_done_event_, 0));
      }
      if (is_larger_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], cegb_nccl_done_event_, 0));
      }
    }
  }
  if (grad_scale != nullptr && hess_scale != nullptr) {
    LaunchFindBestSplitsDiscretizedForLeafKernel(smaller_leaf_splits, larger_leaf_splits,
      smaller_leaf_index, larger_leaf_index, is_smaller_leaf_valid, is_larger_leaf_valid,
      grad_scale, hess_scale, smaller_num_bits_in_histogram_bins, larger_num_bits_in_histogram_bins,
      num_data_in_smaller_leaf, num_data_in_larger_leaf,
      smaller_leaf_constraint_min, smaller_leaf_constraint_max,
      larger_leaf_constraint_min, larger_leaf_constraint_max,
      smaller_monotone_penalty_factor, larger_monotone_penalty_factor);
  } else {
    LaunchFindBestSplitsForLeafKernel(smaller_leaf_splits, larger_leaf_splits,
      smaller_leaf_index, larger_leaf_index, is_smaller_leaf_valid, is_larger_leaf_valid,
      num_data_in_smaller_leaf, num_data_in_larger_leaf,
      smaller_leaf_constraint_min, smaller_leaf_constraint_max,
      larger_leaf_constraint_min, larger_leaf_constraint_max,
      smaller_monotone_penalty_factor, larger_monotone_penalty_factor);
  }
  global_timer.Start("CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel");
  LaunchSyncBestSplitForLeafKernel(smaller_leaf_index, larger_leaf_index, is_smaller_leaf_valid, is_larger_leaf_valid);
  if (synchronize) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel");
}

void CUDABestSplitFinder::InitVectorMode(const int num_targets) {
  CHECK_GT(num_targets, 1);
  CHECK(!use_global_memory_);
  CHECK_LE(max_num_bin_in_feature_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER);
  vec_num_targets_ = num_targets;
  const size_t fields_per_slot =
    static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(num_targets);
  const size_t task_slots = cuda_best_split_info_.Size();
  const size_t leaf_slots = cuda_leaf_best_split_info_.Size();
  cuda_vec_payload_task_.Resize(task_slots * fields_per_slot);
  cuda_vec_payload_leaf_.Resize(leaf_slots * fields_per_slot);
  LaunchAssignVecPayloadKernel(cuda_best_split_info_.RawData(),
                               cuda_vec_payload_task_.RawData(), task_slots);
  LaunchAssignVecPayloadKernel(cuda_leaf_best_split_info_.RawData(),
                               cuda_vec_payload_leaf_.RawData(), leaf_slots);
}

void CUDABestSplitFinder::SetVectorLevelNodeKeys(const std::vector<uint64_t>& keys, cudaStream_t stream) {
  if (keys.empty()) {
    return;
  }
  if (cuda_vec_level_node_keys_.Size() < keys.size()) {
    cuda_vec_level_node_keys_.Resize(std::max(keys.size(), static_cast<size_t>(num_leaves_) + 4));
  }
  CopyFromHostToCUDADeviceAsync<uint64_t>(cuda_vec_level_node_keys_.RawData(), keys.data(), keys.size(), stream,
                                          __FILE__, __LINE__);
}

void CUDABestSplitFinder::FindBestSplitsForLeafVector(
  const CUDALeafSplitsStruct* smaller_leaf_splits_planes,
  const CUDALeafSplitsStruct* larger_leaf_splits_planes,
  const int smaller_leaf_index,
  const int larger_leaf_index,
  data_size_t num_data_in_smaller_leaf,
  data_size_t num_data_in_larger_leaf,
  const double sum_hessians_in_smaller_leaf,
  const double sum_hessians_in_larger_leaf,
  const bool smaller_leaf_below_max_depth,
  const bool larger_leaf_below_max_depth,
  const VectorQuantArgs& quant,
  const bool synchronize) {
  CHECK_GT(vec_num_targets_, 1);
  if (vec_row_hessians_ != nullptr) {
    CUDAHybridPairDescriptor desc{};
    desc.smaller_struct = smaller_leaf_splits_planes;
    desc.larger_struct = larger_leaf_splits_planes;
    desc.smaller_leaf_index = smaller_leaf_index;
    desc.larger_leaf_index = larger_leaf_index;
    desc.num_data_in_smaller_leaf = num_data_in_smaller_leaf;
    desc.num_data_in_larger_leaf = num_data_in_larger_leaf;
    if (cuda_vec_count_desc_.Size() < 1) {
      cuda_vec_count_desc_.Resize(1);
    }
    CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(cuda_vec_count_desc_.RawData(), &desc, 1, __FILE__, __LINE__);
    LaunchCountLabelledRowsKernel(cuda_vec_count_desc_.RawData(), 1, nullptr);
    CopyFromCUDADeviceToHost<CUDAHybridPairDescriptor>(&desc, cuda_vec_count_desc_.RawData(), 1, __FILE__, __LINE__);
    num_data_in_smaller_leaf = desc.num_data_in_smaller_leaf;
    num_data_in_larger_leaf = desc.num_data_in_larger_leaf;
  }
  const bool is_smaller_leaf_valid = (num_data_in_smaller_leaf > min_data_in_leaf_ &&
    sum_hessians_in_smaller_leaf > min_sum_hessian_in_leaf_ &&
    smaller_leaf_below_max_depth);
  const bool is_larger_leaf_valid = (num_data_in_larger_leaf > min_data_in_leaf_ &&
    sum_hessians_in_larger_leaf > min_sum_hessian_in_leaf_ && larger_leaf_index >= 0 &&
    larger_leaf_below_max_depth);
  LaunchFindBestSplitsForLeafKernelVector(
    smaller_leaf_splits_planes, larger_leaf_splits_planes,
    is_smaller_leaf_valid, is_larger_leaf_valid,
    num_data_in_smaller_leaf, num_data_in_larger_leaf, quant);
  global_timer.Start("CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel");
  LaunchSyncBestSplitForLeafKernel(smaller_leaf_index, larger_leaf_index, is_smaller_leaf_valid, is_larger_leaf_valid);
  if (synchronize) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel");
}

void CUDABestSplitFinder::EnsureHybridLevelCapacity(const int num_pairs) {
  const size_t needed = 2 * static_cast<size_t>(num_tasks_) * static_cast<size_t>(num_pairs);
  if (cuda_best_split_info_.Size() < needed) {
    if (exec_stream_ != nullptr) {
      // Wait for any in-flight work on the non-blocking exec stream before
      // reallocating/freeing split-info and categorical-threshold slabs.
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    }
    const size_t old_capacity = cuda_best_split_info_.Size();
    cuda_best_split_info_.Resize(needed);
    SetCUDAMemoryAsync<CUDASplitInfo>(cuda_best_split_info_.RawData() + old_capacity, 0, needed - old_capacity,
                                      exec_stream_, __FILE__, __LINE__);
    // (re)initialize the categorical-threshold slab of every slot: the batched
    // level find writes categorical thresholds into the per-slot slabs, so they
    // must grow with the output buffer (numerical-only datasets just get their
    // pointers nulled, keeping the sync kernel's wholesale struct copies safe)
    if (has_categorical_feature_) {
      cuda_cat_threshold_feature_.ResizeDiscard(static_cast<size_t>(max_num_categories_in_split_) * needed);
      cuda_cat_threshold_real_feature_.ResizeDiscard(static_cast<size_t>(max_num_categories_in_split_) * needed);
    }
    AllocateCatVectors(cuda_best_split_info_.RawData(), cuda_cat_threshold_feature_.RawData(),
                       nullptr, needed);
    if (vec_num_targets_ > 1) {
      // the vector payload slab is indexed by task slot, so it grows with the
      // output buffer and every slot's pointer is reassigned
      cuda_vec_payload_task_.ResizeDiscard(needed *
        static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_));
      LaunchAssignVecPayloadKernel(cuda_best_split_info_.RawData(),
                                   cuda_vec_payload_task_.RawData(), needed);
    }
  }
}

void CUDABestSplitFinder::FindBestSplitsForLevelVector(
  CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const CUDALeafSplitsStruct* plane_slab,
  const VectorQuantArgs& quant,
  const bool gate_on_desc_counts) {
  CHECK_GT(vec_num_targets_, 1);
  if (num_pairs <= 0) {
    return;
  }
  EnsureHybridLevelCapacity(num_pairs);
  // order the batched find after the whole batched histogram phase of this level
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[0], 0));
  if (vec_row_hessians_ != nullptr) {
    LaunchCountLabelledRowsKernel(pair_descs, num_pairs, cuda_streams_[0]);
  }
  LaunchFindBestSplitsForLevelKernelVector(pair_descs, num_pairs, plane_slab, quant);
  LaunchSyncBestSplitForLevelKernel(pair_descs, num_pairs, gate_on_desc_counts || vec_row_hessians_ != nullptr);
}

void CUDABestSplitFinder::FindBestSplitsForLevel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const bool gate_on_desc_counts,
  const bool subtract_on_fly) {
  if (num_pairs <= 0) {
    return;
  }
  EnsureHybridLevelCapacity(num_pairs);
  // order the batched find after the whole batched histogram phase of this level
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[0], 0));
  if (grad_scale != nullptr && hess_scale != nullptr) {
    LaunchFindBestSplitsDiscretizedForLevelKernel(pair_descs, num_pairs, grad_scale, hess_scale, subtract_on_fly);
  } else {
    CHECK(!subtract_on_fly);
    LaunchFindBestSplitsForLevelKernel(pair_descs, num_pairs, gate_on_desc_counts);
  }
  if (FalcataDebug().dump) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
    Log::Warning("[stage] level-find clean");
  }
  LaunchSyncBestSplitForLevelKernel(pair_descs, num_pairs, gate_on_desc_counts);
  if (FalcataDebug().dump) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
    Log::Warning("[stage] level-syncbest clean");
  }
}

void CUDABestSplitFinder::OrderSearchesAfter(cudaStream_t reader_stream) {
  if (split_record_read_ == nullptr) {
    split_record_read_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(split_record_read_, reader_stream));
  // the searches write the records from these streams (under SetExecStream every one is the exec stream) or, with no
  // exec stream, from the default stream, which waits for the tree's stream because that one is then a blocking stream
  // (the learner's cuda_tree_stream_; the non-blocking multiclass tree stream only comes with an exec stream)
  for (cudaStream_t stream : cuda_streams_) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(stream, split_record_read_, 0));
  }
}

const CUDASplitInfo* CUDABestSplitFinder::FindBestFromAllSplits(
    const int cur_num_leaves,
    const int smaller_leaf_index,
    const int larger_leaf_index,
    int* smaller_leaf_best_split_feature,
    uint32_t* smaller_leaf_best_split_threshold,
    uint8_t* smaller_leaf_best_split_default_left,
    int* larger_leaf_best_split_feature,
    uint32_t* larger_leaf_best_split_threshold,
    uint8_t* larger_leaf_best_split_default_left,
    int* best_leaf_index,
    int* num_cat_threshold) {
  LaunchFindBestFromAllSplitsKernel(
    cur_num_leaves,
    smaller_leaf_index,
    larger_leaf_index,
    smaller_leaf_best_split_feature,
    smaller_leaf_best_split_threshold,
    smaller_leaf_best_split_default_left,
    larger_leaf_best_split_feature,
    larger_leaf_best_split_threshold,
    larger_leaf_best_split_default_left,
    best_leaf_index,
    num_cat_threshold);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  return cuda_leaf_best_split_info_.RawData() + (*best_leaf_index);
}

void CUDABestSplitFinder::AllocateCatVectors(CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len) {
  LaunchAllocateCatVectorsKernel(cuda_split_infos, cat_threshold_vec, cat_threshold_real_vec, len);
}

const CUDASplitInfo* CUDABestSplitFinder::ComputeForcedSplit(
  const CUDALeafSplitsStruct* leaf_splits,
  const int inner_feature_index,
  const uint32_t threshold,
  const data_size_t num_data_in_leaf,
  const int leaf_slot,
  CUDASplitInfo* out_host,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const uint8_t num_bits_in_histogram_bins,
  const double left_constraint_min,
  const double left_constraint_max,
  const double right_constraint_min,
  const double right_constraint_max,
  const int8_t monotone_type) {
  if (inner_feature_index < 0 || inner_feature_index >= num_features_ ||
      feature_to_task_index_[inner_feature_index] < 0 ||
      leaf_slot < 0 || leaf_slot >= num_leaves_) {
    out_host->is_valid = false;
    out_host->gain = kMinScore;
    return nullptr;
  }
  const int task_index = feature_to_task_index_[inner_feature_index];
  CUDASplitInfo* device_slot = cuda_forced_split_info_.RawData() + leaf_slot;
  LaunchComputeForcedSplitKernel(leaf_splits,
                                 cuda_split_find_tasks_.RawDataReadOnly() + task_index,
                                 threshold,
                                 num_data_in_leaf,
                                 grad_scale,
                                 hess_scale,
                                 num_bits_in_histogram_bins,
                                 left_constraint_min,
                                 left_constraint_max,
                                 right_constraint_min,
                                 right_constraint_max,
                                 monotone_type,
                                 device_slot);
  if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToHostAsync<CUDASplitInfo>(out_host, device_slot, 1, exec_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
    CopyFromCUDADeviceToHost<CUDASplitInfo>(out_host, device_slot, 1, __FILE__, __LINE__);
  }
  out_host->ScrubDevicePointers();
  return device_slot;
}

const CUDASplitInfo* CUDABestSplitFinder::UploadForcedSplit(
  const int leaf_slot,
  const CUDASplitInfo& host_info) {
  CHECK_GE(leaf_slot, 0);
  CHECK_LT(leaf_slot, num_leaves_);
  CUDASplitInfo staged = host_info;
  staged.ScrubDevicePointers();
  if (has_categorical_feature_ && cuda_cat_threshold_forced_.Size() > static_cast<size_t>(leaf_slot)) {
    staged.cat_threshold = cuda_cat_threshold_forced_.RawData() + leaf_slot;
    staged.cat_threshold_real = cuda_cat_threshold_real_forced_.RawData() + leaf_slot;
    if (staged.num_cat_threshold > 0) {
      const uint32_t cat_bin = staged.threshold;
      CopyFromHostToCUDADevice<uint32_t>(staged.cat_threshold, &cat_bin, 1, __FILE__, __LINE__);
    }
  }
  CUDASplitInfo* device_slot = cuda_forced_split_info_.RawData() + leaf_slot;
  CopyFromHostToCUDADevice<CUDASplitInfo>(device_slot, &staged, 1, __FILE__, __LINE__);
  return device_slot;
}

void CUDABestSplitFinder::SetAdvancedMonotoneBounds(
    const int slot,
    const std::vector<CUDAAdvancedMonotoneBounds>& task_const_bounds,
    const std::vector<int>& task_bin_offset,
    const std::vector<CUDAAdvancedMonotoneBounds>& bin_bounds) {
  CHECK_GE(slot, 0);
  CHECK_LT(slot, 2);
  CHECK_EQ(task_const_bounds.size(), static_cast<size_t>(num_tasks_));
  CHECK_EQ(task_bin_offset.size(), static_cast<size_t>(num_tasks_));
  if (num_tasks_ <= 0) {
    has_adv_monotone_bounds_[slot] = false;
    return;
  }
  if (cuda_adv_task_const_bounds_[slot].Size() < task_const_bounds.size()) {
    cuda_adv_task_const_bounds_[slot].ResizeDiscard(task_const_bounds.size());
  }
  if (cuda_adv_task_bin_offset_[slot].Size() < task_bin_offset.size()) {
    cuda_adv_task_bin_offset_[slot].ResizeDiscard(task_bin_offset.size());
  }
  if (cuda_adv_bin_bounds_[slot].Size() < bin_bounds.size()) {
    cuda_adv_bin_bounds_[slot].ResizeDiscard(bin_bounds.size());
  }
  host_adv_task_const_bounds_[slot] = task_const_bounds;
  host_adv_task_bin_offset_[slot] = task_bin_offset;
  host_adv_bin_bounds_[slot] = bin_bounds;
  cudaStream_t upload_stream = cuda_streams_[slot];
  CopyFromHostToCUDADeviceAsync<CUDAAdvancedMonotoneBounds>(
      cuda_adv_task_const_bounds_[slot].RawData(), host_adv_task_const_bounds_[slot].data(),
      host_adv_task_const_bounds_[slot].size(), upload_stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<int>(
      cuda_adv_task_bin_offset_[slot].RawData(), host_adv_task_bin_offset_[slot].data(),
      host_adv_task_bin_offset_[slot].size(), upload_stream, __FILE__, __LINE__);
  if (!host_adv_bin_bounds_[slot].empty()) {
    CopyFromHostToCUDADeviceAsync<CUDAAdvancedMonotoneBounds>(
        cuda_adv_bin_bounds_[slot].RawData(), host_adv_bin_bounds_[slot].data(),
        host_adv_bin_bounds_[slot].size(), upload_stream, __FILE__, __LINE__);
  }
  has_adv_monotone_bounds_[slot] = true;
}

void CUDABestSplitFinder::ClearAdvancedMonotoneBounds() {
  has_adv_monotone_bounds_[0] = false;
  has_adv_monotone_bounds_[1] = false;
}

void CUDABestSplitFinder::InvalidateLeafBestSplit(const int left_leaf_index, const int right_leaf_index) {
  LaunchInvalidateLeafBestSplitKernel(left_leaf_index, right_leaf_index);
  if (exec_stream_ != nullptr) {
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
}

void CUDABestSplitFinder::EnsureLevelNodeMaskCapacity() {
  const size_t slots = static_cast<size_t>(num_leaves_) + 2;
  const size_t table_bytes = (slots * sizeof(int8_t*) + 255) / 256 * 256;
  const size_t bytes = table_bytes + slots * static_cast<size_t>(num_features_);
  if (level_node_masks_capacity_ >= bytes && level_node_masks_table_bytes_ == table_bytes) {
    return;
  }
  if (level_node_masks_copied_ == nullptr) {
    level_node_masks_copied_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  }
  if (level_node_masks_copy_pending_) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(level_node_masks_copied_));
    level_node_masks_copy_pending_ = false;
  }
  if (host_level_node_masks_ != nullptr) {
    CUDASUCCESS_OR_FATAL(FreePinnedHost(host_level_node_masks_));
    host_level_node_masks_ = nullptr;
    level_node_masks_capacity_ = 0;
    level_node_masks_table_bytes_ = 0;
  }
  CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&host_level_node_masks_), bytes));
  std::memset(host_level_node_masks_, 0, bytes);
  cuda_level_node_masks_.Resize(bytes);
  level_node_masks_capacity_ = bytes;
  level_node_masks_table_bytes_ = table_bytes;
}

int8_t* CUDABestSplitFinder::LevelNodeMaskRows(const int num_rows) {
  CHECK(level_node_masks_);
  EnsureLevelNodeMaskCapacity();
  CHECK_LE(static_cast<size_t>(num_rows), static_cast<size_t>(num_leaves_) + 2);
  if (level_node_masks_copy_pending_) {
    // the previous level's upload reads the same staging bytes (normally long done: a level's readback follows it)
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(level_node_masks_copied_));
    level_node_masks_copy_pending_ = false;
  }
  return host_level_node_masks_ + level_node_masks_table_bytes_;
}

void CUDABestSplitFinder::CommitLevelNodeMasks(const std::vector<int>& leaves,
                                               const std::vector<int>& row_feature_begin,
                                               const std::vector<int>& row_features, cudaStream_t stream) {
  CHECK(level_node_masks_);
  CHECK(!level_node_masks_copy_pending_);
  const int num_rows = static_cast<int>(leaves.size());
  if (num_rows <= 0) {
    return;
  }
  CHECK_EQ(row_feature_begin.size(), leaves.size() + 1);
  // the per-leaf task lists: (offset, count) per leaf slot, then each row's tasks in ascending task index (the
  // tasks of its sampled features, which the level finders launch instead of the whole task grid)
  const size_t slots = static_cast<size_t>(num_leaves_) + 2;
  size_t total_tasks = 0;
  for (int i = 0; i < num_rows; ++i) {
    for (int k = row_feature_begin[i]; k < row_feature_begin[i + 1]; ++k) {
      const int f = row_features[k];
      total_tasks += static_cast<size_t>(feature_task_begin_[f + 1] - feature_task_begin_[f]);
    }
  }
  const size_t task_ints = 2 * slots + total_tasks;
  if (level_node_tasks_capacity_ < task_ints) {
    const size_t capacity = std::max(task_ints, 2 * level_node_tasks_capacity_);
    if (host_level_node_tasks_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(host_level_node_tasks_));
      host_level_node_tasks_ = nullptr;
      level_node_tasks_capacity_ = 0;
    }
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&host_level_node_tasks_), capacity * sizeof(int)));
    std::memset(host_level_node_tasks_, 0, capacity * sizeof(int));
    cuda_level_node_tasks_.ResizeDiscard(capacity);
    level_node_tasks_capacity_ = capacity;
  }
  int* ranges = host_level_node_tasks_;
  int* list = host_level_node_tasks_ + 2 * slots;
  int fill = 0;
  level_node_max_tasks_ = 0;
  std::vector<int>& row_tasks = level_node_row_tasks_;
  for (int i = 0; i < num_rows; ++i) {
    row_tasks.clear();
    for (int k = row_feature_begin[i]; k < row_feature_begin[i + 1]; ++k) {
      const int f = row_features[k];
      for (int t = feature_task_begin_[f]; t < feature_task_begin_[f + 1]; ++t) {
        row_tasks.push_back(feature_task_ids_[t]);
      }
    }
    std::sort(row_tasks.begin(), row_tasks.end());
    const int leaf = leaves[i];
    ranges[2 * leaf] = static_cast<int>(2 * slots) + fill;
    ranges[2 * leaf + 1] = static_cast<int>(row_tasks.size());
    std::memcpy(list + fill, row_tasks.data(), row_tasks.size() * sizeof(int));
    fill += static_cast<int>(row_tasks.size());
    level_node_max_tasks_ = std::max(level_node_max_tasks_, static_cast<int>(row_tasks.size()));
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(cuda_level_node_tasks_.RawData(), host_level_node_tasks_,
                                       (2 * slots + static_cast<size_t>(fill)) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
  const int8_t** table = reinterpret_cast<const int8_t**>(host_level_node_masks_);
  const int8_t* device_rows = cuda_level_node_masks_.RawDataReadOnly() + level_node_masks_table_bytes_;
  for (int i = 0; i < num_rows; ++i) {
    const int leaf = leaves[i];
    CHECK(leaf >= 0 && leaf < num_leaves_ + 2);
    table[leaf] = device_rows + static_cast<size_t>(i) * static_cast<size_t>(num_features_);
  }
  const size_t bytes = level_node_masks_table_bytes_ + static_cast<size_t>(num_rows) * static_cast<size_t>(num_features_);
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(cuda_level_node_masks_.RawData(), host_level_node_masks_, bytes,
                                       cudaMemcpyHostToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaEventRecord(level_node_masks_copied_, stream));
  level_node_masks_copy_pending_ = true;
}

void CUDABestSplitFinder::NodeTaskTables(const int k, std::vector<int>* task_inner_feature, int* max_tasks) const {
  task_inner_feature->assign(static_cast<size_t>(num_tasks_), -1);
  for (int task_index = 0; task_index < num_tasks_; ++task_index) {
    (*task_inner_feature)[task_index] = split_find_tasks_[task_index].inner_feature_index;
  }
  std::vector<int> counts(static_cast<size_t>(num_features_), 0);
  for (int f = 0; f < num_features_; ++f) {
    counts[f] = feature_task_begin_[f + 1] - feature_task_begin_[f];
  }
  std::sort(counts.begin(), counts.end(), std::greater<int>());
  int total = 0;
  for (int i = 0; i < std::min(k, num_features_); ++i) {
    total += counts[i];
  }
  *max_tasks = total;
}

void CUDABestSplitFinder::SetUsedFeatureByNode(const std::vector<int8_t>& is_feature_used_by_smaller_node,
                                               const std::vector<int8_t>& is_feature_used_by_larger_node) {
  if (select_features_by_node_) {
    if (exec_stream_ != nullptr) {
      CopyFromHostToCUDADeviceAsync<int8_t>(is_feature_used_by_smaller_node_.RawData(),
                                            is_feature_used_by_smaller_node.data(),
                                            is_feature_used_by_smaller_node.size(),
                                            exec_stream_, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int8_t>(is_feature_used_by_larger_node_.RawData(),
                                            is_feature_used_by_larger_node.data(),
                                            is_feature_used_by_larger_node.size(),
                                            exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromHostToCUDADevice<int8_t>(is_feature_used_by_smaller_node_.RawData(),
                                       is_feature_used_by_smaller_node.data(),
                                       is_feature_used_by_smaller_node.size(), __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int8_t>(is_feature_used_by_larger_node_.RawData(),
                                       is_feature_used_by_larger_node.data(),
                                       is_feature_used_by_larger_node.size(), __FILE__, __LINE__);
    }
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
