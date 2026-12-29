/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "cuda_data_partition.hpp"

namespace Falcata {

CUDADataPartition::CUDADataPartition(
  const Dataset* train_data,
  const int num_total_bin,
  const int num_leaves,
  const int num_threads,
  const bool use_quantized_grad,
  hist_t* cuda_hist):

  num_data_(train_data->num_data()),
  num_features_(train_data->num_features()),
  num_total_bin_(num_total_bin),
  num_leaves_(num_leaves),
  num_threads_(num_threads),
  use_quantized_grad_(use_quantized_grad),
  cuda_hist_(cuda_hist) {
  CalcBlockDim(num_data_);
  max_num_split_indices_blocks_ = grid_dim_;
  cur_num_leaves_ = 1;
  cuda_column_data_ = train_data->cuda_column_data();

  is_categorical_feature_.resize(train_data->num_features(), false);
  is_single_feature_in_column_.resize(train_data->num_features(), false);
  for (int feature_index = 0; feature_index < train_data->num_features(); ++feature_index) {
    if (train_data->FeatureBinMapper(feature_index)->bin_type() == BinType::CategoricalBin) {
      is_categorical_feature_[feature_index] = true;
    }
    const int feature_group_index = train_data->Feature2Group(feature_index);
    if (!train_data->IsMultiGroup(feature_group_index)) {
      if ((feature_index == 0 || train_data->Feature2Group(feature_index - 1) != feature_group_index) &&
        (feature_index == train_data->num_features() - 1 || train_data->Feature2Group(feature_index + 1) != feature_group_index)) {
        is_single_feature_in_column_[feature_index] = true;
      }
    } else {
      is_single_feature_in_column_[feature_index] = true;
    }
  }
}

CUDADataPartition::~CUDADataPartition() {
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
  if (indices_copy_done_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(indices_copy_done_event_));
    indices_copy_done_event_ = nullptr;
  }
  if (aggregate_done_event_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaEventDestroy(aggregate_done_event_));
    aggregate_done_event_ = nullptr;
  }
  if (pinned_split_info_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(FreePinnedHost(pinned_split_info_));
    pinned_split_info_ = nullptr;
  }
  if (pinned_post_prune_map_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(FreePinnedHost(pinned_post_prune_map_));
    pinned_post_prune_map_ = nullptr;
  }
  ReleaseSeqEvalStagingNoThrow();
}

void CUDADataPartition::Init() {
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;  // cuda_plan key final_map_only
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  cuda_raw_quant_gh_ = nullptr;
  leaf_gh_valid_ = false;
  // allocate CUDA memory
  cuda_data_indices_.Resize(static_cast<size_t>(num_data_));
  cuda_leaf_data_start_.Resize(static_cast<size_t>(num_leaves_));
  cuda_leaf_data_end_.Resize(static_cast<size_t>(num_leaves_));
  cuda_leaf_num_data_.Resize(static_cast<size_t>(num_leaves_));
  // leave some space for alignment. Sized for the larger of its two roles:
  // per-row uint16 offsets, and the packed-bit warp-ballot words of the
  // widest possible level (see HybridBitWordUnitsWorstCase).
  cuda_block_to_left_offset_.Resize(std::max(static_cast<size_t>(num_data_),
                                             HybridBitWordUnitsWorstCase()));
  cuda_data_index_to_leaf_index_.Resize(static_cast<size_t>(num_data_));
  cuda_block_data_to_left_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
  cuda_block_data_to_right_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
  SetCUDAMemory<data_size_t>(cuda_block_data_to_left_offset_.RawData(), 0, static_cast<size_t>(max_num_split_indices_blocks_) + 1, __FILE__, __LINE__);
  SetCUDAMemory<data_size_t>(cuda_block_data_to_right_offset_.RawData(), 0, static_cast<size_t>(max_num_split_indices_blocks_) + 1, __FILE__, __LINE__);
  cuda_out_data_indices_in_leaf_.Resize(static_cast<size_t>(num_data_));
  cuda_hist_pool_.Resize(static_cast<size_t>(num_leaves_));
  CopyFromHostToCUDADevice<hist_t*>(cuda_hist_pool_.RawData(), &cuda_hist_, 1, __FILE__, __LINE__);

  // 18 ints per split; slot 0 serves the classic immediate mode, slots [0, num_leaves)
  // serve the hybrid level-batched mode's deferred readback
  cuda_split_info_buffer_.ResizeDiscard(18 * static_cast<size_t>(num_leaves_) + 18);
  SetCUDAMemory<int>(cuda_split_info_buffer_.RawData(), 0, cuda_split_info_buffer_.Size(), __FILE__, __LINE__);
  // one smaller-child count per split of a level (a level has < num_leaves splits)
  cuda_level_smaller_counts_.Resize(static_cast<size_t>(num_leaves_) + 1);

  cuda_leaf_output_.Resize(static_cast<size_t>(num_leaves_));
  EnsureGenBitOrderScratch();

  cuda_streams_.clear();
  cuda_streams_.reserve(4);
  for (int i = 0; i < 4; ++i) {
    cuda_streams_.push_back(CUDACreateStreamOrFatal(__FILE__, __LINE__));
  }
  indices_copy_done_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  aggregate_done_event_ = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);

  cuda_num_data_.InitFromHostVector(std::vector<data_size_t>{num_data_});
  use_bagging_ = false;
  used_indices_ = nullptr;
}

void CUDADataPartition::BeforeTrain() {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  if (use_bagging_) {
    EnsureLevelPartitioned();  // cuda_plan key final_map_only: the bagged tree starts from the index array as left
  } else if (level_partition_pending_ && pending_device_level_role_undo_) {
    // A full root replaces this validated DL assignment. Restore the ordinary completed-level buffer role before
    // filling identity, so identical even-depth trees reuse their exact pointer-keyed graph. No old rows are read.
    cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
    cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
  }
  pending_gap_block_dim_ = 0;
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;  // the index fill below rewrites the main array
  level_shared_gaps_valid_ = false;  // a new tree: the index fill writes the main buffer only
  leaf_gh_valid_ = false;
  if (!use_bagging_) {
    CanonicalizeIndexBuffers();  // cuda_plan key index_parity_canonical: the fill below rewrites the main array
    LaunchFillDataIndicesBeforeTrain();
  }
  if (FalcataPlan::Get().tree_meta_batch && AsyncTreeStart()) {
    // cuda_plan key tree_meta_batch: the memsets, root-count copies and pointer upload below as one kernel on the
    // same default stream (six copy-engine operations of 4 B .. 4 KB on a GPU-bound tree start)
    LaunchBeforeTrainLeafInit();
    return;
  }
  // async memsets on exec_stream_ (or default stream)
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(reinterpret_cast<void*>(cuda_leaf_num_data_.RawData()), 0,
    sizeof(data_size_t) * static_cast<size_t>(num_leaves_), exec_stream_));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(reinterpret_cast<void*>(cuda_leaf_data_start_.RawData()), 0,
    sizeof(data_size_t) * static_cast<size_t>(num_leaves_), exec_stream_));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(reinterpret_cast<void*>(cuda_leaf_data_end_.RawData()), 0,
    sizeof(data_size_t) * static_cast<size_t>(num_leaves_), exec_stream_));
  if (!use_bagging_) {
    if (exec_stream_ != nullptr) {
      CopyFromCUDADeviceToCUDADeviceAsync<data_size_t>(cuda_leaf_num_data_.RawData(), cuda_num_data_.RawData(), 1,
        exec_stream_, __FILE__, __LINE__);
      CopyFromCUDADeviceToCUDADeviceAsync<data_size_t>(cuda_leaf_data_end_.RawData(), cuda_num_data_.RawData(), 1,
        exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToCUDADevice<data_size_t>(cuda_leaf_num_data_.RawData(), cuda_num_data_.RawData(), 1, __FILE__, __LINE__);
      CopyFromCUDADeviceToCUDADevice<data_size_t>(cuda_leaf_data_end_.RawData(), cuda_num_data_.RawData(), 1, __FILE__, __LINE__);
    }
  } else {
    UploadTreeStartMeta<data_size_t>(cuda_leaf_num_data_.RawData(), &num_used_indices_, 1);
    UploadTreeStartMeta<data_size_t>(cuda_leaf_data_end_.RawData(), &num_used_indices_, 1);
  }
  // cuda_plan key async_tree_start: no host wait for the index fill above
  UploadTreeStartMeta<hist_t*>(cuda_hist_pool_.RawData(), &cuda_hist_, 1);
}

void CUDADataPartition::Split(
  // input best split info
  const CUDASplitInfo* best_split_info,
  const int left_leaf_index,
  const int right_leaf_index,
  const int leaf_best_split_feature,
  const uint32_t leaf_best_split_threshold,
  const uint32_t* categorical_bitset,
  const int categorical_bitset_len,
  const uint8_t leaf_best_split_default_left,
  const data_size_t num_data_in_leaf,
  const data_size_t leaf_data_start,
  // for leaf information update
  CUDALeafSplitsStruct* smaller_leaf_splits,
  CUDALeafSplitsStruct* larger_leaf_splits,
  // gather information for CPU, used for launching kernels
  data_size_t* left_leaf_num_data,
  data_size_t* right_leaf_num_data,
  data_size_t* left_leaf_start,
  data_size_t* right_leaf_start,
  double* left_leaf_sum_of_hessians,
  double* right_leaf_sum_of_hessians,
  double* left_leaf_sum_of_gradients,
  double* right_leaf_sum_of_gradients,
  data_size_t* global_left_leaf_num_data,
  data_size_t* global_right_leaf_num_data) {
  // cuda_plan key final_map_only: before GenDataToLeftBitVector reuses the offset buffers and direction bits a
  // pending map-only level's partition needs
  EnsureLevelPartitioned();
  CalcBlockDim(num_data_in_leaf);
  // CalcBlockDim is non-monotonic in num_data_in_leaf: the per-block data count is
  // rounded up to a power of two, so a *smaller* leaf can require *more* blocks than
  // the full dataset does (e.g. grid(200)=50 but grid(140)=70 with SPLIT=1024). The
  // per-block offset buffers, however, were sized once for the full-data grid
  // (max_num_split_indices_blocks_ = grid_dim_ at construction / ResetTrainingData).
  // A leaf whose grid_dim_ exceeds that capacity -- e.g. the bagged root
  // (~bagging_fraction * num_data), or any non-bagged leaf in the ~101-160 range on a
  // dataset whose full-data grid is smaller -- makes GenDataToLeftBitVectorKernel's
  // PrepareOffset write block_to_{left,right}_offset_buffer[blockIdx.x + 1] past the
  // end of cuda_block_data_to_{left,right}_offset_. compute-sanitizer flags this as an
  // out-of-bounds __global__ write; depending on the device allocation layout it
  // silently corrupts adjacent memory or faults outright. Grow the buffers on demand
  // here, mirroring the resize logic in ResetTrainingData.
  if (grid_dim_ > max_num_split_indices_blocks_) {
    max_num_split_indices_blocks_ = grid_dim_;
    // the batched level apply (SplitLevelBatched) may already have grown the
    // buffers past this size; never shrink them back
    if (cuda_block_data_to_left_offset_.Size() < static_cast<size_t>(max_num_split_indices_blocks_) + 1) {
      cuda_block_data_to_left_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
      cuda_block_data_to_right_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
      SetCUDAMemory<data_size_t>(cuda_block_data_to_left_offset_.RawData(), 0, cuda_block_data_to_left_offset_.Size(), __FILE__, __LINE__);
      SetCUDAMemory<data_size_t>(cuda_block_data_to_right_offset_.RawData(), 0, cuda_block_data_to_right_offset_.Size(), __FILE__, __LINE__);
    }
  }
  // the previous split's CopyDataIndicesKernel (stream 2) may still be reading the
  // shared scratch this split's kernels overwrite; order after it
  if (indices_copy_done_event_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], indices_copy_done_event_, 0));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], indices_copy_done_event_, 0));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[3], indices_copy_done_event_, 0));
  }
  global_timer.Start("GenDataToLeftBitVector");
  GenDataToLeftBitVector(num_data_in_leaf,
                         leaf_best_split_feature,
                         leaf_best_split_threshold,
                         categorical_bitset,
                         categorical_bitset_len,
                         leaf_best_split_default_left,
                         leaf_data_start,
                         left_leaf_index,
                         right_leaf_index);
  global_timer.Stop("GenDataToLeftBitVector");
  global_timer.Start("SplitInner");

  SplitInner(num_data_in_leaf,
             best_split_info,
             left_leaf_index,
             right_leaf_index,
             smaller_leaf_splits,
             larger_leaf_splits,
             left_leaf_num_data,
             right_leaf_num_data,
             left_leaf_start,
             right_leaf_start,
             left_leaf_sum_of_hessians,
             right_leaf_sum_of_hessians,
             left_leaf_sum_of_gradients,
             right_leaf_sum_of_gradients,
             global_left_leaf_num_data,
             global_right_leaf_num_data);
  global_timer.Stop("SplitInner");
}

void CUDADataPartition::GenDataToLeftBitVector(
    const data_size_t num_data_in_leaf,
    const int split_feature_index,
    const uint32_t split_threshold,
    const uint32_t* categorical_bitset,
    const int categorical_bitset_len,
    const uint8_t split_default_left,
    const data_size_t leaf_data_start,
    const int left_leaf_index,
    const int right_leaf_index) {
  if (is_categorical_feature_[split_feature_index]) {
    LaunchGenDataToLeftBitVectorCategoricalKernel(
      num_data_in_leaf,
      split_feature_index,
      categorical_bitset,
      categorical_bitset_len,
      split_default_left,
      leaf_data_start,
      left_leaf_index,
      right_leaf_index);
  } else {
    LaunchGenDataToLeftBitVectorKernel(
      num_data_in_leaf,
      split_feature_index,
      split_threshold,
      split_default_left,
      leaf_data_start,
      left_leaf_index,
      right_leaf_index);
  }
}

void CUDADataPartition::EnsurePinnedSplitInfoCapacity(const size_t num_ints) {
  if (pinned_split_info_size_ >= num_ints) {
    return;
  }
  if (pinned_split_info_ != nullptr) {
    CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_split_info_));
    pinned_split_info_ = nullptr;
    pinned_split_info_device_ = nullptr;
    pinned_split_info_size_ = 0;
  }
  const size_t capacity = std::max(num_ints, static_cast<size_t>(num_leaves_ / 2 + 2) * 18);
  AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_split_info_), capacity * sizeof(int), __FILE__, __LINE__);
  pinned_split_info_device_ = static_cast<int*>(MappedHostDevicePointer(pinned_split_info_));
  pinned_split_info_size_ = capacity;
}

void CUDADataPartition::FinishSplitBatch(const int num_splits, std::vector<int>* out) {
  out->resize(static_cast<size_t>(num_splits) * 18);
  // synchronous D2H on the legacy default stream: implicitly waits for all
  // preceding work on the (blocking) streams, so no explicit device sync
  // needed. Staged through a PINNED buffer (once-per-level critical path; a
  // pageable sync D2H pays an extra driver staging round trip).
  const size_t num_ints = static_cast<size_t>(num_splits) * 18;
  split_info_mirror_requested_ = false;
  split_info_early_requested_ = false;
  // an apply left in flight by an early level (split_counts_early) is consumed by the next level's search
  // (EnqueueLevelBestSplitSearch -> WaitForInFlightApply) before any later FinishSplitBatch; a flow reaching either
  // path with it still set would drop the apply_done and tree-record waits, so it is an error, not a reset
  CHECK(!apply_in_flight_);
  if (split_info_mirror_written_) {
    // cuda_plan key readback_fused: the level's tree-structure kernel wrote these ints into the mapped staging; one
    // device synchronize (every stream, as the default-stream copy waited for) and the host reads them
    split_info_mirror_written_ = false;
    CHECK_GE(pinned_split_info_size_, num_ints);
    if (split_info_early_written_) {
      // cuda_plan key split_counts_early: the aggregate kernel wrote them; wait for it alone (the partition kernel
      // behind it may still run: ApplyInFlight tells the next consumer to wait on apply_done_event())
      split_info_early_written_ = false;
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(aggregate_done_event_));
      apply_in_flight_ = true;
    } else if (exec_stream_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
    } else {
      SynchronizeCUDADevice(__FILE__, __LINE__);
    }
    std::memcpy(out->data(), pinned_split_info_, num_ints * sizeof(int));
    return;
  }
  split_info_early_written_ = false;
  EnsurePinnedSplitInfoCapacity(num_ints);
  if (FalcataPlan::Get().readback_kernel && pinned_split_info_device_ != nullptr) {
    // cuda_plan key readback_kernel: a copy kernel on exec_stream_ (or default stream), then that stream's sync
    CopyFromCUDADeviceToMappedHost(pinned_split_info_device_, pinned_split_info_, cuda_split_info_buffer_.RawData(),
                                   num_ints * sizeof(int), __FILE__, __LINE__, exec_stream_);
  } else if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToHostAsync<int>(pinned_split_info_, cuda_split_info_buffer_.RawData(),
      num_ints, exec_stream_, __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
  } else {
    CopyFromCUDADeviceToHost<int>(pinned_split_info_, cuda_split_info_buffer_.RawData(),
      num_ints, __FILE__, __LINE__);
  }
  std::memcpy(out->data(), pinned_split_info_, num_ints * sizeof(int));
}

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
void CUDADataPartition::PrefetchSplitBatchAsync(const int max_splits, cudaStream_t stream) {
  split_info_mirror_written_ = false;
  split_info_early_written_ = false;
  const size_t num_ints = static_cast<size_t>(max_splits) * 18;
  EnsurePinnedSplitInfoCapacity(num_ints);
  CopyFromCUDADeviceToHostAsync<int>(pinned_split_info_, cuda_split_info_buffer_.RawData(),
    num_ints, stream, __FILE__, __LINE__);
}

void CUDADataPartition::ReadPrefetchedSplitBatch(const int num_splits, std::vector<int>* out) const {
  const size_t num_ints = static_cast<size_t>(num_splits) * 18;
  out->resize(num_ints);
  std::memcpy(out->data(), pinned_split_info_, num_ints * sizeof(int));
}
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

void CUDADataPartition::SetLeafDataLayout(const std::vector<data_size_t>& leaf_num_data,
                                          const std::vector<data_size_t>& leaf_data_start,
                                          int num_leaves) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  if (num_leaves <= 0) {
    return;
  }
  if (exec_stream_ != nullptr) {
    layout_leaf_num_data_.assign(leaf_num_data.begin(), leaf_num_data.begin() + num_leaves);
    layout_leaf_data_start_.assign(leaf_data_start.begin(), leaf_data_start.begin() + num_leaves);
    layout_leaf_data_end_.resize(static_cast<size_t>(num_leaves));
    for (int i = 0; i < num_leaves; ++i) {
      layout_leaf_data_end_[i] = leaf_data_start[i] + leaf_num_data[i];
    }
    CopyFromHostToCUDADeviceAsync<data_size_t>(cuda_leaf_num_data_.RawData(), layout_leaf_num_data_.data(),
      static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<data_size_t>(cuda_leaf_data_start_.RawData(), layout_leaf_data_start_.data(),
      static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<data_size_t>(cuda_leaf_data_end_.RawData(), layout_leaf_data_end_.data(),
      static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
    return;
  }
  std::vector<data_size_t> leaf_data_end(num_leaves);
  for (int i = 0; i < num_leaves; ++i) {
    leaf_data_end[i] = leaf_data_start[i] + leaf_num_data[i];
  }
  CopyFromHostToCUDADevice<data_size_t>(cuda_leaf_num_data_.RawData(), leaf_num_data.data(),
    static_cast<size_t>(num_leaves), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(cuda_leaf_data_start_.RawData(), leaf_data_start.data(),
    static_cast<size_t>(num_leaves), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(cuda_leaf_data_end_.RawData(), leaf_data_end.data(),
    static_cast<size_t>(num_leaves), __FILE__, __LINE__);
}

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
void CUDADataPartition::BuildDeviceLevelFeatureMeta(
    std::vector<CUDAHybridGraphFeatureMeta>* meta) const {
  // static half of SplitLevelBatched's per-split host metadata math; the graph
  // controller replays the arithmetic on-device from these fields
  meta->resize(static_cast<size_t>(num_features_));
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    CUDAHybridGraphFeatureMeta& m = (*meta)[feature_index];
    const bool is_single_feature_in_column = is_single_feature_in_column_[feature_index];
    m.default_bin = cuda_column_data_->feature_default_bin(feature_index);
    m.most_freq_bin = cuda_column_data_->feature_most_freq_bin(feature_index);
    m.min_bin = is_single_feature_in_column ? 1 : cuda_column_data_->feature_min_bin(feature_index);
    m.max_bin = cuda_column_data_->feature_max_bin(feature_index);
    m.real_feature_index = 0;      // filled by the learner (train data view)
    m.missing_type = 0;            // filled by the learner
    m.real_threshold_offset = 0;   // filled by the learner
    m.missing_is_zero = cuda_column_data_->feature_missing_is_zero(feature_index);
    m.missing_is_na = cuda_column_data_->feature_missing_is_na(feature_index);
    m.mfb_is_zero = cuda_column_data_->feature_mfb_is_zero(feature_index);
    m.mfb_is_na = cuda_column_data_->feature_mfb_is_na(feature_index);
    m.use_min_bin = is_single_feature_in_column ? 0 : 1;
    m.is_categorical = is_categorical_feature_[feature_index] ? 1 : 0;
  }
}

void CUDADataPartition::BuildDeviceLevelFeatureSource(
    std::vector<CUDAHybridGraphFeatureSource>* source) const {
  // per-tree half: the column data source (the packed compact view is a
  // per-tree, double-buffered gather); mirrors SplitLevelBatched exactly
  source->resize(static_cast<size_t>(num_features_));
  const bool packed_view = cuda_column_data_->packed_column_view_active();
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    CUDAHybridGraphFeatureSource& s = (*source)[feature_index];
    const int column_index = cuda_column_data_->feature_to_column(feature_index);
    if (packed_view) {
      s.column_data = cuda_column_data_->packed_column_data(column_index);
      s.packed_row_stride = cuda_column_data_->packed_column_stride(column_index);
      s.packed_shift = cuda_column_data_->packed_column_shift(column_index);
      // dense: 4 (row-matrix nibble), kStrided8ColumnBitType (8-bit row byte) or
      // kNibbleColumnBitType (column-major nibbles); sparse: its real width (own buffer)
      s.bit_type = cuda_column_data_->packed_column_bit_type(column_index);
    } else {
      s.column_data = cuda_column_data_->GetColumnData(column_index);
      s.packed_row_stride = 0;
      s.packed_shift = 0;
      s.bit_type = cuda_column_data_->column_bit_type(column_index);
    }
  }
}
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

void CUDADataPartition::SplitLevelBatched(const std::vector<CUDAHybridApplySplitInput>& splits,
                                          const bool write_leaf_map, const bool map_only,
                                          const bool skip_gh_scatter) {
  const int num_splits = static_cast<int>(splits.size());
  if (num_splits <= 0) {
    return;
  }
  CHECK_LE(num_splits, 65535);  // grid y-dimension limit
  EnsureLevelPartitioned();  // cuda_plan key final_map_only: this level reads the previous level's windows
  global_timer.Start("CUDADataPartition::SplitLevelBatched");
  host_apply_descs_.resize(splits.size());
  data_size_t total_block_offset_slots = 0;
  int total_flat_blocks = 0;
  int max_num_blocks = 0;
  uint32_t cat_arena_cursor = 0;
  std::vector<int> cat_desc_indices;
  std::vector<uint32_t> cat_mfb_bins;
  std::vector<uint32_t> cat_word_offsets;
  for (int k = 0; k < num_splits; ++k) {
    const CUDAHybridApplySplitInput& in = splits[k];
    CUDAHybridApplyDescriptor& desc = host_apply_descs_[k];
    const int split_feature_index = in.split_feature;
    const bool is_cat = is_categorical_feature_[split_feature_index];
    // host-side split metadata math, mirroring LaunchGenDataToLeftBitVectorKernel
    const bool missing_is_zero = static_cast<bool>(cuda_column_data_->feature_missing_is_zero(split_feature_index));
    const bool missing_is_na = static_cast<bool>(cuda_column_data_->feature_missing_is_na(split_feature_index));
    const bool mfb_is_zero = static_cast<bool>(cuda_column_data_->feature_mfb_is_zero(split_feature_index));
    const bool mfb_is_na = static_cast<bool>(cuda_column_data_->feature_mfb_is_na(split_feature_index));
    const bool is_single_feature_in_column = is_single_feature_in_column_[split_feature_index];
    const uint32_t default_bin = cuda_column_data_->feature_default_bin(split_feature_index);
    const uint32_t most_freq_bin = cuda_column_data_->feature_most_freq_bin(split_feature_index);
    const uint32_t min_bin = is_single_feature_in_column ? 1 : cuda_column_data_->feature_min_bin(split_feature_index);
    const uint32_t max_bin = cuda_column_data_->feature_max_bin(split_feature_index);
    uint32_t th = in.split_threshold + min_bin;
    uint32_t t_zero_bin = min_bin + default_bin;
    if (most_freq_bin == 0) {
      --th;
      --t_zero_bin;
    }
    uint8_t split_default_to_left = 0;
    uint8_t split_missing_default_to_left = 0;
    int default_leaf_index = in.right_leaf_index;
    int missing_default_leaf_index = in.right_leaf_index;
    if (most_freq_bin <= in.split_threshold) {
      split_default_to_left = 1;
      default_leaf_index = in.left_leaf_index;
    }
    if (missing_is_zero || missing_is_na) {
      if (in.split_default_left) {
        split_missing_default_to_left = 1;
        missing_default_leaf_index = in.left_leaf_index;
      }
    }
    const int column_index = cuda_column_data_->feature_to_column(split_feature_index);
    if (cuda_column_data_->packed_column_view_active()) {
      // packed compact source (FALCATA_SPLIT_PACKED_READ): read the split
      // column straight from the histogram constructor's packed compact matrix
      // (dense: nibbles) or its own materialized buffer (sparse) instead of a
      // per-tree column-major gather
      desc.column_data = cuda_column_data_->packed_column_data(column_index);
      desc.packed_row_stride = cuda_column_data_->packed_column_stride(column_index);
      desc.packed_shift = cuda_column_data_->packed_column_shift(column_index);
      CHECK(desc.column_data != nullptr);
    } else {
      desc.column_data = cuda_column_data_->GetColumnData(column_index);
      desc.packed_row_stride = 0;
      desc.packed_shift = 0;
    }
    desc.best_split_info = in.best_split_info;
    desc.smaller_leaf_splits = in.smaller_leaf_splits;
    desc.larger_leaf_splits = in.larger_leaf_splits;
    desc.leaf_data_start = in.leaf_data_start;
    desc.num_data_in_leaf = in.num_data_in_leaf;
    desc.block_offset_start = total_block_offset_slots;
    desc.num_blocks = (in.num_data_in_leaf + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) /
      SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
    desc.flat_block_start = total_flat_blocks;
    total_flat_blocks += desc.num_blocks;
    desc.left_leaf_index = in.left_leaf_index;
    desc.right_leaf_index = in.right_leaf_index;
    desc.th = th;
    desc.t_zero_bin = t_zero_bin;
    desc.max_bin = max_bin;
    desc.min_bin = min_bin;
    desc.default_leaf_index = default_leaf_index;
    desc.missing_default_leaf_index = missing_default_leaf_index;
    desc.split_default_to_left = split_default_to_left;
    desc.split_missing_default_to_left = split_missing_default_to_left;
    desc.bit_type = cuda_column_data_->packed_column_view_active() ?
      cuda_column_data_->packed_column_bit_type(column_index) :
      cuda_column_data_->column_bit_type(column_index);
    desc.min_is_max = (min_bin < max_bin) ? 0 : 1;
    desc.missing_is_zero = missing_is_zero ? 1 : 0;
    desc.missing_is_na = missing_is_na ? 1 : 0;
    desc.mfb_is_zero = mfb_is_zero ? 1 : 0;
    desc.mfb_is_na = mfb_is_na ? 1 : 0;
    desc.max_bin_to_left = (max_bin <= th) ? 1 : 0;
    desc.use_min_bin = is_single_feature_in_column ? 0 : 1;
    if (is_cat) {
      // categorical split: region of the per-level inner-bitset arena, sized
      // by the bin-range cap (trailing zero words are inert for the bitset
      // test, so no device length is ever read back). The default-direction
      // fields are patched ON DEVICE by the arena-build kernel (MFB
      // membership needs the bitset; the classic flow pays a D2H here).
      CHECK(!cuda_column_data_->packed_column_view_active());
      const int8_t mfb_offset = static_cast<int8_t>(most_freq_bin == 0);
      const uint32_t max_pos = max_bin - min_bin + static_cast<uint32_t>(mfb_offset);
      desc.cat_bitset_len = static_cast<int>(max_pos / 32 + 1);
      desc.cat_bitset = nullptr;  // patched below once the arena is sized
      desc.cat_mfb_offset = mfb_offset;
      cat_word_offsets.push_back(cat_arena_cursor);
      cat_arena_cursor += static_cast<uint32_t>(desc.cat_bitset_len);
      cat_desc_indices.push_back(k);
      cat_mfb_bins.push_back(most_freq_bin);
    } else {
      desc.cat_bitset_len = 0;
      desc.cat_bitset = nullptr;
      desc.cat_mfb_offset = 0;
    }
    total_block_offset_slots += desc.num_blocks + 1;
    if (desc.num_blocks > max_num_blocks) {
      max_num_blocks = desc.num_blocks;
    }
  }
  // The split kernels write each split leaf's partitioned indices into the leaf's
  // own window of cuda_out_data_indices_in_leaf_ (mirroring the main array
  // layout); instead of copying every window back we SWAP the two buffers after
  // the launches, making the out buffer the new main index array. Regions owned
  // by leaves that are NOT split this level (terminal leaves) must be carried
  // over explicitly: append one copy descriptor per gap in the split regions'
  // coverage of [0, root_num_data()). Terminal regions are typically a small
  // fraction of the data, so this replaces a full-size copy with a sparse one.
  int num_gaps = 0;
  int max_gap_blocks = 0;
  int gap_flat_blocks = 0;
  {
    std::vector<std::pair<data_size_t, data_size_t>> regions;  // (start, num)
    regions.reserve(splits.size());
    for (const CUDAHybridApplySplitInput& in : splits) {
      regions.emplace_back(in.leaf_data_start, in.num_data_in_leaf);
    }
    std::sort(regions.begin(), regions.end());
    data_size_t cursor = 0;
    const data_size_t num_data_total = root_num_data();
    // cuda_plan key leaf_map_small_blocks: the gap copy runs gap_block_dim-thread blocks (see the launch)
    const int gap_block_dim = GapCopyBlockDim();
    auto append_gap = [this, &num_gaps, &max_gap_blocks, &gap_flat_blocks, total_flat_blocks,
                       gap_block_dim](const data_size_t start, const data_size_t num) {
      CUDAHybridApplyDescriptor desc;
      std::memset(&desc, 0, sizeof(desc));
      desc.leaf_data_start = start;
      desc.num_data_in_leaf = num;
      desc.num_blocks = (num + gap_block_dim - 1) / gap_block_dim;
      // the gap's chunks in the partition kernel's flat grid, after the splits'
      desc.flat_block_start = total_flat_blocks + gap_flat_blocks;
      gap_flat_blocks += (num + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
      if (desc.num_blocks > max_gap_blocks) {
        max_gap_blocks = desc.num_blocks;
      }
      host_apply_descs_.push_back(desc);
      ++num_gaps;
    };
    std::vector<std::pair<data_size_t, data_size_t>> gaps;  // (start, num), sorted
    gaps.reserve(regions.size() + 1);
    for (const std::pair<data_size_t, data_size_t>& region : regions) {
      if (region.first > cursor) {
        gaps.emplace_back(cursor, region.first - cursor);
      }
      cursor = region.first + region.second;
    }
    if (cursor < num_data_total) {
      gaps.emplace_back(cursor, num_data_total - cursor);
    }
    // cuda_plan key gap_copy_once: the out buffer is the previous batched level's main array, which kept that
    // level's gap ranges while the copy put them into the other buffer: copy only what was not a gap then
    const bool copy_new_only = FalcataPlan::Get().gap_copy_once && level_shared_gaps_valid_;
    size_t shared = 0;
    for (const std::pair<data_size_t, data_size_t>& gap : gaps) {
      data_size_t start = gap.first;
      const data_size_t end = gap.first + gap.second;
      if (copy_new_only) {
        while (shared < level_shared_gaps_.size() &&
               level_shared_gaps_[shared].first + level_shared_gaps_[shared].second <= start) {
          ++shared;
        }
        for (size_t j = shared; j < level_shared_gaps_.size() && level_shared_gaps_[j].first < end; ++j) {
          const data_size_t held_start = level_shared_gaps_[j].first;
          const data_size_t held_end = held_start + level_shared_gaps_[j].second;
          if (held_start > start) {
            append_gap(start, held_start - start);
          }
          start = std::max(start, held_end);
          if (start >= end) {
            break;
          }
        }
      }
      if (start < end) {
        append_gap(start, end - start);
      }
    }
    // after this level's copies both buffers hold every gap range of this level
    level_shared_gaps_.swap(gaps);
    level_shared_gaps_valid_ = true;
  }
  // The packed-bit hand-off reinterprets cuda_block_to_left_offset_ as uint32
  // warp-ballot words indexed by CHUNK SLOT: (block_offset_start + block) *
  // warps_per_block + warp. Every descriptor consumes a whole block slot's
  // worth of words no matter how few rows its leaf holds, so the requirement
  // scales with the SLOT count, not with num_data -- a level of many tiny
  // leaves (num_leaves >> num_data / block_size) needs more than the
  // num_data-sized allocation. Grow it here, where the real slot count is
  // known.
  const size_t required_bit_word_units = HybridBitWordUnits(total_block_offset_slots);
  if (cuda_block_to_left_offset_.Size() < required_bit_word_units) {
    cuda_block_to_left_offset_.Resize(required_bit_word_units);
  }
  // per-split regions of the level-sized block offset buffers
  if (cuda_block_data_to_left_offset_.Size() < static_cast<size_t>(total_block_offset_slots)) {
    cuda_block_data_to_left_offset_.Resize(static_cast<size_t>(total_block_offset_slots));
    cuda_block_data_to_right_offset_.Resize(static_cast<size_t>(total_block_offset_slots));
    SetCUDAMemory<data_size_t>(cuda_block_data_to_left_offset_.RawData(), 0, cuda_block_data_to_left_offset_.Size(), __FILE__, __LINE__);
    SetCUDAMemory<data_size_t>(cuda_block_data_to_right_offset_.RawData(), 0, cuda_block_data_to_right_offset_.Size(), __FILE__, __LINE__);
  }
  const int num_descs = num_splits + num_gaps;
  if (cuda_apply_descs_.Size() < static_cast<size_t>(num_descs)) {
    // preallocate for the deepest possible level (splits + as many gaps) so
    // this resizes at most once
    cuda_apply_descs_.Resize(static_cast<size_t>(std::max(num_descs, num_leaves_ + 4)));
    // zeroed slots are inert (num_blocks == 0); see CUDADataPartition::EnsureDeviceLevelCapacity
    SetCUDAMemory<CUDAHybridApplyDescriptor>(cuda_apply_descs_.RawData(),
      0, cuda_apply_descs_.Size(), __FILE__, __LINE__);
  }
  // single async H2D per level on cuda_streams_[0]: ordered after any batched
  // apply kernel of a previous level still reading the descriptor buffer (same
  // stream) and before the launches below. Reusing host_apply_descs_ next
  // level is safe because it is a pageable std::vector: a pageable async H2D
  // copies it into the driver's staging before it returns. No full sync is
  // needed for that (under split_counts_early a non-final level's
  // FinishSplitBatch waits for the aggregate kernel only, with this level's
  // partition still in flight); moving this buffer to pinned memory would need
  // an event wait before the rewrite.
  if (cat_arena_cursor > 0) {
    if (cuda_cat_bitset_arena_.Size() < static_cast<size_t>(cat_arena_cursor)) {
      cuda_cat_bitset_arena_.Resize(static_cast<size_t>(cat_arena_cursor) * 2);
    }
    for (size_t i = 0; i < cat_desc_indices.size(); ++i) {
      host_apply_descs_[cat_desc_indices[i]].cat_bitset =
        cuda_cat_bitset_arena_.RawData() + cat_word_offsets[i];
    }
  }
  CopyFromHostToCUDADeviceAsync<CUDAHybridApplyDescriptor>(
    cuda_apply_descs_.RawData(), host_apply_descs_.data(),
    static_cast<size_t>(num_descs), cuda_streams_[0], __FILE__, __LINE__);
  if (!cat_desc_indices.empty()) {
    // build the level's bitsets + patch descriptor default directions; on
    // stream 0, so ordered after the descriptor upload and before the
    // bit-vector kernels below
    LaunchBuildCatBitsetArenaKernel(static_cast<int>(cat_desc_indices.size()),
                                    cat_desc_indices, cat_mfb_bins);
  }
  const bool no_gh_scatter = write_leaf_map || skip_gh_scatter;
  const bool do_pack_gh = cuda_raw_quant_gh_ != nullptr && !map_only && !no_gh_scatter &&
    use_quantized_grad_;
  if (do_pack_gh && !leaf_gh_valid_ && num_gaps > 0) {
    // A GH_MODE=1 level (leaf_gh_valid_ == false) populates gaps from raw_quant_gh into out_leaf_gh
    // only (in_leaf_gh does not hold them), so clear level_shared_gaps_valid_ to force the next level
    // to copy every gap before gap_copy_once may skip them.
    level_shared_gaps_valid_ = false;
  }
  LaunchSplitLevelBatchedKernels(num_splits, max_num_blocks, num_gaps, max_gap_blocks,
                                 total_flat_blocks, gap_flat_blocks,
                                 write_leaf_map, map_only, nullptr, nullptr, false, false, 0,
                                 /*skip_gh_scatter=*/no_gh_scatter);
  if (map_only) {
    // cuda_plan key final_map_only: nothing was written to the out buffer; the main array keeps every unsplit
    // leaf's window and the split leaves' rows in their parents' ranges
    level_shared_gaps_valid_ = false;
    leaf_gh_valid_ = false;
    pending_device_level_role_undo_ = false;  // a HOST receipt never owns the extra DL role undo
    level_partition_pending_ = true;
    pending_num_splits_ = num_splits;
    pending_num_gaps_ = num_gaps;
    pending_max_gap_blocks_ = max_gap_blocks;
    pending_total_flat_blocks_ = total_flat_blocks;
    pending_gap_block_dim_ = 0;  // keep the existing ordinary host map-only route independent of any old DL receipt
  } else {
    // the out buffer now holds every leaf's indices at the main layout positions:
    // promote it to the main index array (the old main becomes the next scratch)
    cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
    cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
    leaf_gh_valid_ = do_pack_gh;
  }
  cur_num_leaves_ += num_splits;
  global_timer.Stop("CUDADataPartition::SplitLevelBatched");
}

void CUDADataPartition::SplitInner(
  const data_size_t num_data_in_leaf,
  const CUDASplitInfo* best_split_info,
  const int left_leaf_index,
  const int right_leaf_index,
  // for leaf splits information update
  CUDALeafSplitsStruct* smaller_leaf_splits,
  CUDALeafSplitsStruct* larger_leaf_splits,
  data_size_t* left_leaf_num_data,
  data_size_t* right_leaf_num_data,
  data_size_t* left_leaf_start,
  data_size_t* right_leaf_start,
  double* left_leaf_sum_of_hessians,
  double* right_leaf_sum_of_hessians,
  double* left_leaf_sum_of_gradients,
  double* right_leaf_sum_of_gradients,
  data_size_t* global_left_leaf_num_data,
  data_size_t* global_right_leaf_num_data) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only
  level_shared_gaps_valid_ = false;  // the per-split path writes both index buffers
  leaf_gh_valid_ = false;
  LaunchSplitInnerKernel(
    num_data_in_leaf,
    best_split_info,
    left_leaf_index,
    right_leaf_index,
    smaller_leaf_splits,
    larger_leaf_splits,
    left_leaf_num_data,
    right_leaf_num_data,
    left_leaf_start,
    right_leaf_start,
    left_leaf_sum_of_hessians,
    right_leaf_sum_of_hessians,
    left_leaf_sum_of_gradients,
    right_leaf_sum_of_gradients,
    global_left_leaf_num_data,
    global_right_leaf_num_data);
  ++cur_num_leaves_;
}

void CUDADataPartition::RestoreBagOrder() {
  if (use_bagging_) {
    leaf_gh_valid_ = false;
    // cuda_plan key index_parity_canonical: the copy below rewrites the main array (a pending deferred partition
    // still owns its buffer roles: leave them)
    if (!level_partition_pending_) {
      CanonicalizeIndexBuffers();
    }
    // we need restore the order of indices in cuda_data_indices_
    if (exec_stream_ != nullptr) {
      CopyFromCUDADeviceToCUDADeviceAsync<data_size_t>(
          cuda_data_indices_.RawData(), used_indices_, static_cast<size_t>(num_used_indices_),
          exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToCUDADevice<data_size_t>(
          cuda_data_indices_.RawData(), used_indices_, static_cast<size_t>(num_used_indices_),
          __FILE__, __LINE__);
    }
  }
}

void CUDADataPartition::UpdateTrainScore(const Tree* tree, double* scores) {
  const CUDATree* cuda_tree = nullptr;
  std::unique_ptr<CUDATree> cuda_tree_ptr;
  if (tree->is_cuda_tree()) {
    cuda_tree = reinterpret_cast<const CUDATree*>(tree);
  } else {
    cuda_tree_ptr.reset(new CUDATree(tree));
    cuda_tree = cuda_tree_ptr.get();
  }
  RestoreBagOrder();
  if (cuda_tree->leaf_value_dim() > 1) {
    LaunchAddPredictionToScoreVectorKernel(cuda_tree->cuda_leaf_values_vec(),
                                           cuda_tree->leaf_value_dim(), scores);
    if (cuda_tree_ptr != nullptr && AsyncTreeStart()) {
      // the temporary device tree is freed on return: let the kernel finish reading its leaf values first
      SynchronizeCUDADevice(__FILE__, __LINE__);
    }
  } else {
    LaunchAddPredictionToScoreKernel(cuda_tree->cuda_leaf_value(), scores);
    if (cuda_tree_ptr != nullptr && AsyncTreeStart()) {
      // the temporary device tree is freed on return: let the kernel finish reading its leaf values first
      SynchronizeCUDADevice(__FILE__, __LINE__);
    }
  }
}

void CUDADataPartition::CalcBlockDim(const data_size_t num_data_in_leaf) {
  if (num_data_in_leaf <= 1) {
    // An EMPTY leaf is normal under multi-GPU: splits are chosen from
    // ALL-REDUCED histograms, so a leaf that holds rows on one rank can hold
    // none on another. Single-GPU never sees it, which is why the arithmetic
    // below was allowed to assume otherwise -- at 0 rows it yields a block
    // size of -1, and at 1 row exactly 0, tripping the CHECK.
    // One block covers a leaf this small; with 0 rows every kernel's bounds
    // check simply retires the block immediately.
    grid_dim_ = 1;
    block_dim_ = SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
    return;
  }
  const int min_num_blocks = num_data_in_leaf <= 100 ? 1 : 80;
  const int num_blocks = std::max(min_num_blocks, (num_data_in_leaf + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION);
  int split_indices_block_size_data_partition = (num_data_in_leaf + num_blocks - 1) / num_blocks - 1;
  CHECK_GT(split_indices_block_size_data_partition, 0);
  int split_indices_block_size_data_partition_aligned = 1;
  while (split_indices_block_size_data_partition > 0) {
    split_indices_block_size_data_partition_aligned <<= 1;
    split_indices_block_size_data_partition >>= 1;
  }
  const int num_blocks_final = (num_data_in_leaf + split_indices_block_size_data_partition_aligned - 1) / split_indices_block_size_data_partition_aligned;
  grid_dim_ = num_blocks_final;
  block_dim_ = split_indices_block_size_data_partition_aligned;
}

void CUDADataPartition::SetUsedDataIndices(const data_size_t* used_indices, const data_size_t num_used_indices) {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  if (used_indices == nullptr) {
    // bagging turned off by a parameter reset: train on every row again (BeforeTrain refills the identity
    // indices) and forget the bag, whose buffer the sample strategy frees next
    EnsureLevelPartitioned();
    use_bagging_ = false;
    used_indices_ = nullptr;
    num_used_indices_ = 0;
    return;
  }
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;  // cuda_plan key final_map_only: the main array is rewritten below
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  leaf_gh_valid_ = false;
  use_bagging_ = true;
  num_used_indices_ = num_used_indices;
  used_indices_ = used_indices;
  CanonicalizeIndexBuffers();  // cuda_plan key index_parity_canonical: the copy below rewrites the main array
  if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToCUDADeviceAsync<data_size_t>(
        cuda_data_indices_.RawData(), used_indices, static_cast<size_t>(num_used_indices),
        exec_stream_, __FILE__, __LINE__);
  } else {
    CopyFromCUDADeviceToCUDADevice<data_size_t>(
        cuda_data_indices_.RawData(), used_indices, static_cast<size_t>(num_used_indices),
        __FILE__, __LINE__);
  }
  if (!leaf_map_zero_dead_) {  // cuda_plan key leaf_map_no_zero: see SetLeafMapZeroDead
    LaunchFillDataIndexToLeafIndex();
  }
}

void CUDADataPartition::ResetTrainingData(const Dataset* train_data, const int num_total_bin, hist_t* cuda_hist) {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;  // cuda_plan key final_map_only: the index arrays are rebuilt
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  leaf_gh_valid_ = false;
  const data_size_t old_num_data = num_data_;
  num_data_ = train_data->num_data();
  num_features_ = train_data->num_features();
  num_total_bin_ = num_total_bin;
  cuda_column_data_ = train_data->cuda_column_data();
  cuda_hist_ = cuda_hist;
  CopyFromHostToCUDADevice<hist_t*>(cuda_hist_pool_.RawData(), &cuda_hist_, 1, __FILE__, __LINE__);
  CopyFromHostToCUDADevice<int>(cuda_num_data_.RawData(), &num_data_, 1, __FILE__, __LINE__);
  if (num_data_ > old_num_data) {
    CalcBlockDim(num_data_);
    const int old_max_num_split_indices_blocks = max_num_split_indices_blocks_;
    max_num_split_indices_blocks_ = grid_dim_;
    if (max_num_split_indices_blocks_ > old_max_num_split_indices_blocks &&
        cuda_block_data_to_left_offset_.Size() < static_cast<size_t>(max_num_split_indices_blocks_) + 1) {
      cuda_block_data_to_left_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
      cuda_block_data_to_right_offset_.Resize(static_cast<size_t>(max_num_split_indices_blocks_) + 1);
      SetCUDAMemory<data_size_t>(cuda_block_data_to_left_offset_.RawData(), 0, cuda_block_data_to_left_offset_.Size(), __FILE__, __LINE__);
      SetCUDAMemory<data_size_t>(cuda_block_data_to_right_offset_.RawData(), 0, cuda_block_data_to_right_offset_.Size(), __FILE__, __LINE__);
    }
    cuda_data_indices_.Resize(static_cast<size_t>(num_data_));
    cuda_block_to_left_offset_.Resize(std::max(static_cast<size_t>(num_data_),
                                               HybridBitWordUnitsWorstCase()));
    cuda_data_index_to_leaf_index_.Resize(static_cast<size_t>(num_data_));
    cuda_out_data_indices_in_leaf_.Resize(static_cast<size_t>(num_data_));
    if (cuda_leaf_gh_.Size() > 0 || cuda_out_leaf_gh_.Size() > 0) {
      // Optional ping-pong gh buffers reallocate lazily via TryResizeDiscard in SetQuantizedGradHess.
      cuda_leaf_gh_.Clear();
      cuda_out_leaf_gh_.Clear();
    }
  }
  leaf_gh_valid_ = false;
  used_indices_ = nullptr;
  use_bagging_ = false;
  num_used_indices_ = 0;
  cur_num_leaves_ = 1;
  EnsureGenBitOrderScratch();
}

void CUDADataPartition::ResetConfig(const Config* config, hist_t* cuda_hist) {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  EnsureLevelPartitioned();  // consume saved scratch/creation-time repair geometry before any resize
  num_threads_ = OMP_NUM_THREADS();
  num_leaves_ = config->num_leaves;
  cuda_hist_ = cuda_hist;
  cuda_leaf_data_start_.Resize(static_cast<size_t>(num_leaves_));
  cuda_leaf_data_end_.Resize(static_cast<size_t>(num_leaves_));
  cuda_leaf_num_data_.Resize(static_cast<size_t>(num_leaves_));
  cuda_hist_pool_.Resize(static_cast<size_t>(num_leaves_));
  cuda_leaf_output_.Resize(static_cast<size_t>(num_leaves_));
  cuda_split_info_buffer_.ResizeDiscard(18 * static_cast<size_t>(num_leaves_) + 18);
  SetCUDAMemory<int>(cuda_split_info_buffer_.RawData(), 0, cuda_split_info_buffer_.Size(), __FILE__, __LINE__);
  cuda_level_smaller_counts_.Resize(static_cast<size_t>(num_leaves_) + 1);
}

void CUDADataPartition::PrepareLeafMapReplacement() {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  EnsureLevelPartitioned();  // map replacement does NOT reconstruct windows used by smoothed refit
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;  // the old assignment is now materialized before replacement
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  leaf_gh_valid_ = false;
}

void CUDADataPartition::ResetByLeafPred(const std::vector<int>& leaf_pred, int num_leaves) {
  PrepareLeafMapReplacement();
  if (leaf_pred.size() != static_cast<size_t>(num_data_)) {
    cuda_data_index_to_leaf_index_.Clear();
    cuda_data_index_to_leaf_index_.InitFromHostVector(leaf_pred);
    num_data_ = static_cast<data_size_t>(leaf_pred.size());
  } else {
    CopyFromHostToCUDADevice<int>(cuda_data_index_to_leaf_index_.RawData(), leaf_pred.data(), leaf_pred.size(), __FILE__, __LINE__);
  }
  use_bagging_ = false;
  num_used_indices_ = num_data_;
  num_leaves_ = num_leaves;
  cur_num_leaves_ = num_leaves;
}

void CUDADataPartition::ResetByDeviceLeafPred(const int* cuda_leaf_pred, size_t stride, data_size_t num_data, int num_leaves) {
  PrepareLeafMapReplacement();
  if (num_data != num_data_) {
    cuda_data_index_to_leaf_index_.Clear();
    cuda_data_index_to_leaf_index_.Resize(static_cast<size_t>(num_data));
    num_data_ = num_data;
  }
  LaunchGatherLeafPred(cuda_leaf_pred, stride, num_data);
  use_bagging_ = false;
  num_used_indices_ = num_data_;
  num_leaves_ = num_leaves;
  cur_num_leaves_ = num_leaves;
}

void CUDADataPartition::ReduceLeafGradStat(
  const score_t* gradients, const score_t* hessians,
  CUDATree* tree, double* leaf_grad_stat_buffer, double* leaf_hess_state_buffer,
  bool deterministic) const {
  LaunchReduceLeafGradStat(gradients, hessians, tree, leaf_grad_stat_buffer, leaf_hess_state_buffer, deterministic);
}

}  // namespace Falcata

#endif  // USE_CUDA
