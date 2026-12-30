/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_DATA_PARTITION_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_DATA_PARTITION_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_row_data.hpp>
#include <Falcata/cuda/cuda_split_info.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "cuda_leaf_splits.hpp"
#include "cuda_device_levels.hpp"

#define FILL_INDICES_BLOCK_SIZE_DATA_PARTITION (1024)
#define SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION (1024)
#define AGGREGATE_BLOCK_SIZE_DATA_PARTITION (1024)

namespace Falcata {

/*! \brief Compact 16-byte internal tree node for sequential dense-row score evaluation
 *  (cuda_plan key seq_eval_score): fits 1023 nodes (~16 KB) + 1024 leaf values (8 KB)
 *  in 24 KB of shared memory so each thread loads its dense row coalesced once into registers
 *  and walks root -> leaf with zero global memory traffic. */
struct alignas(16) CUDASeqEvalNode {
  int16_t left_child;     // >= 0: internal node, < 0: ~leaf_index
  int16_t right_child;    // >= 0: internal node, < 0: ~leaf_index
  uint8_t col;            // column index in [0, row_stride)
  uint8_t min_bin;
  uint8_t max_bin;
  uint8_t flags;          // bit 0: has_missing, bit 1: default_left
  uint16_t threshold;
  uint16_t missing_bin;
  uint16_t most_freq_bin;
  int16_t delta;          // static_cast<int16_t>(offset - min_bin)
};
static_assert(sizeof(CUDASeqEvalNode) == 16, "CUDASeqEvalNode must be 16 bytes");

/*! \brief Host-side per-split input for the batched (per-level) apply phase of the
 *  hybrid growth: everything the per-split Split() call receives, with the children's
 *  structs pointed at the main index array. The split-info slot of split k is k (18
 *  ints each, see FinishSplitBatch). */
struct CUDAHybridApplySplitInput {
  const CUDASplitInfo* best_split_info;
  int left_leaf_index;
  int right_leaf_index;
  int split_feature;
  uint32_t split_threshold;
  uint8_t split_default_left;
  /*! \brief >0 for a categorical split (host-known from the level readback);
   *  the batched apply then routes through the per-level bitset arena */
  int num_cat_threshold;
  data_size_t num_data_in_leaf;
  data_size_t leaf_data_start;
  CUDALeafSplitsStruct* smaller_leaf_splits;
  CUDALeafSplitsStruct* larger_leaf_splits;
};

/*! \brief Device-side per-split descriptor for the batched apply kernels. One
 *  entry per split of a level; built host-side by SplitLevelBatched (mirroring the
 *  host metadata math of LaunchGenDataToLeftBitVectorKernel) and uploaded in a
 *  single H2D copy. Data-parallel kernels index splits via a grid dimension and
 *  size themselves by the level's largest split region; blocks beyond a split's
 *  own num_blocks exit early. Per-split scratch lives in per-split regions:
 *  the bit vector and out-indices scratch use the split leaf's own
 *  [leaf_data_start, +num_data_in_leaf) window (mirroring the main index array
 *  layout), the block offset buffers use [block_offset_start, +num_blocks+1). */
struct CUDADeviceLevelState;
struct CUDADeviceLevelConfig;

struct CUDAHybridApplyDescriptor {
  const void* column_data;
  const CUDASplitInfo* best_split_info;
  CUDALeafSplitsStruct* smaller_leaf_splits;
  CUDALeafSplitsStruct* larger_leaf_splits;
  data_size_t leaf_data_start;
  data_size_t num_data_in_leaf;
  data_size_t block_offset_start;
  /*! \brief per-split grid size: ceil(num_data_in_leaf / 1024) (host-computed) */
  int num_blocks;
  /*! \brief prefix sum of num_blocks over the level's split descriptors
   *  (host-computed): the flat-grid apply kernels map a flat block id to
   *  (descriptor, local block) by binary search over this field, so skewed
   *  levels never launch the (max_blocks x num_splits) mostly-empty grid */
  int flat_block_start;
  int left_leaf_index;
  int right_leaf_index;
  /*! \brief split decision parameters (see LaunchGenDataToLeftBitVectorKernel) */
  uint32_t th;
  uint32_t t_zero_bin;
  uint32_t max_bin;
  uint32_t min_bin;
  int default_leaf_index;
  int missing_default_leaf_index;
  uint8_t split_default_to_left;
  uint8_t split_missing_default_to_left;
  /*! \brief per-row byte stride of the 4-bit packed compact source (bit_type 4) */
  int packed_row_stride;
  /*! \brief column storage width: 8, 16 or 32 bits, or 4 = 4-bit packed compact
   *  source (column_data points at the column's byte within the packed compact
   *  matrix; the bin is (byte >> packed_shift) & 0xf) */
  uint8_t bit_type;
  /*! \brief nibble shift (0 or 4) of the 4-bit packed compact source */
  uint8_t packed_shift;
  /*! \brief runtime versions of the GenDataToLeftBitVectorKernel template flags */
  uint8_t min_is_max;
  uint8_t missing_is_zero;
  uint8_t missing_is_na;
  uint8_t mfb_is_zero;
  uint8_t mfb_is_na;
  uint8_t max_bin_to_left;
  uint8_t use_min_bin;
  /*! \brief categorical split: words of this split's INNER bitset in the
   *  per-level arena (0 = numerical split). Trailing zero words beyond the
   *  real bitset are semantically inert for CUDAFindInBitset, so the host
   *  sizes regions by a bin-range cap and never reads device lengths back. */
  int cat_bitset_len;
  const uint32_t* cat_bitset;  // absolute arena pointer (host-patched post-resize)
  int8_t cat_mfb_offset;
};

/*! \brief One collapsed (pruned) subtree of the selective grow-then-prune hybrid
 *  growth: the window [start, start + count) of the main data index array holds
 *  exactly the subtree's rows (child regions nest inside the parent region), and
 *  every row's data-index-to-leaf-index entry is rewritten to target_leaf (the
 *  leaf index the collapsed node reverts to). */
struct CUDACollapseWindow {
  data_size_t start;
  data_size_t count;
  int target_leaf;
};

class CUDADataPartition: public NCCLInfo {
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  friend struct WholeMapOnlyFaultPeer;
#endif

 public:
  CUDADataPartition(
    const Dataset* train_data,
    const int num_total_bin,
    const int num_leaves,
    const int num_threads,
    const bool use_quantized_grad,
    hist_t* cuda_hist);

  ~CUDADataPartition();

  void Init();

  /*! \brief cuda_plan key forest_batched: read the columns through this view instead of the dataset's (a forest
   *  learner's private view, CUDAColumnData::InitViewOf); call before Init */
  void SetColumnData(const CUDAColumnData* column_data) { cuda_column_data_ = column_data; }

  const CUDAColumnData* cuda_column_data() const { return cuda_column_data_; }

  /*! \brief cuda_plan key forest_batched: size the batched level apply's block-offset and packed-bit buffers for
   *  the worst case of any level (as the device levels do), so they never grow during training: a growth is a device
   *  synchronize, which stalls every forest slot */
  void PresizeLevelBuffers() {
    EnsureLevelPartitioned();  // saved direction/offset buffers must survive until repair
    const data_size_t worst_slots =
      num_data_ / SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION + 2 * num_leaves_ + 2;
    if (cuda_block_to_left_offset_.Size() < HybridBitWordUnitsWorstCase()) {
      cuda_block_to_left_offset_.Resize(HybridBitWordUnitsWorstCase());
    }
    if (cuda_block_data_to_left_offset_.Size() < static_cast<size_t>(worst_slots)) {
      cuda_block_data_to_left_offset_.Resize(static_cast<size_t>(worst_slots));
      cuda_block_data_to_right_offset_.Resize(static_cast<size_t>(worst_slots));
      SetCUDAMemory<data_size_t>(cuda_block_data_to_left_offset_.RawData(), 0, cuda_block_data_to_left_offset_.Size(),
                                 __FILE__, __LINE__);
      SetCUDAMemory<data_size_t>(cuda_block_data_to_right_offset_.RawData(), 0,
                                 cuda_block_data_to_right_offset_.Size(), __FILE__, __LINE__);
    }
  }


  static constexpr int kGenBitOrderMaxSplits = 2048;

  /*! \brief Allocate per-instance feature-grouped gen-bit scheduling scratch when dataset columns exceed 2x L2. */
  void EnsureGenBitOrderScratch() {
    if (l2_cache_bytes_ == 0) {
      int device = 0;
      if (cudaGetDevice(&device) == cudaSuccess) {
        int l2_bytes = 0;
        if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device) == cudaSuccess && l2_bytes > 0) {
          l2_cache_bytes_ = l2_bytes;
        }
      }
    }
    if (l2_cache_bytes_ > 0 && num_features_ > 0 &&
        static_cast<int64_t>(num_data_) * static_cast<int64_t>(num_features_) >
          static_cast<int64_t>(l2_cache_bytes_) * 2 &&
        cuda_genbit_order_.Size() < static_cast<size_t>(kGenBitOrderMaxSplits)) {
      cuda_genbit_order_.Resize(static_cast<size_t>(kGenBitOrderMaxSplits));
      cuda_genbit_flat_prefix_.Resize(static_cast<size_t>(kGenBitOrderMaxSplits));
    }
  }

  /*! \brief cuda_plan key device_levels: size every buffer a device-driven level writes for its worst case (the
   *  host never learns a device level's real counts before the levels are read back) */
  void EnsureDeviceLevelCapacity(const int max_prefix_leaves) {
    PresizeLevelBuffers();
    const size_t desc_capacity = static_cast<size_t>(max_prefix_leaves) + 4;
    if (cuda_apply_descs_.Size() < desc_capacity) {
      cuda_apply_descs_.Resize(desc_capacity);
      SetCUDAMemory<CUDAHybridApplyDescriptor>(cuda_apply_descs_.RawData(), 0, cuda_apply_descs_.Size(),
                                               __FILE__, __LINE__);
    }
    EnsureGenBitOrderScratch();
  }

  /*! \brief cuda_plan key device_levels: the apply of one device-driven level of at most max_splits splits: the
   *  SplitLevelBatched kernels at the level's worst-case grids, reading the descriptors and live counts the select
   *  kernel wrote (DeviceLevelSelectKernel); the index buffers swap as after every host level */
  void LaunchDeviceLevelApply(const int max_splits, const CUDADeviceLevelState* dls,
                              const CUDADeviceLevelConfig* dl_cfg = nullptr, const bool write_leaf_map = false,
                              const bool dl_map_only = false, const bool whole_joint_grid_bound = false,
                              const int joint_leaves = 0, const bool skip_gh_scatter = false);

  /*! \brief cuda_plan key partition_pack_gh: set the tree's raw quantized (grad, hess) buffer (int32 per row), or
   *  nullptr to disable partition-ordered gh packing for this tree. Lazily allocates the ping-pong gh buffers with
   *  TryResizeDiscard (gracefully falling back to raw gh gathers on VRAM OOM), releases them when disabled,
   *  canonicalizes their parity at tree start, and returns whether packing is active. */
  /*! \brief Whether partition_pack_gh is active for this tree without having seeded the ping-pong gh buffers yet
   *  (i.e. next apply runs GH_MODE=1, writing only out_leaf_gh, so gap_copy_once must not skip gap copies). */
  bool quant_gh_unseeded() const { return cuda_raw_quant_gh_ != nullptr && !leaf_gh_valid_; }

  bool SetQuantizedGradHess(const int32_t* raw_quant_gh) {
    cuda_raw_quant_gh_ = raw_quant_gh;
    leaf_gh_valid_ = false;
    if (raw_quant_gh == nullptr) {
      cuda_leaf_gh_.Clear();
      cuda_out_leaf_gh_.Clear();
      return false;
    }
    const size_t want = static_cast<size_t>(num_data_);
    if (cuda_leaf_gh_.Size() < want || cuda_out_leaf_gh_.Size() < want) {
      if (!cuda_leaf_gh_.TryResizeDiscard(want) || !cuda_out_leaf_gh_.TryResizeDiscard(want)) {
        cuda_leaf_gh_.Clear();
        cuda_out_leaf_gh_.Clear();
        cuda_raw_quant_gh_ = nullptr;
        return false;
      }
    }
    if (FalcataPlan::Get().index_parity_canonical &&
        reinterpret_cast<uintptr_t>(cuda_leaf_gh_.RawData()) >
          reinterpret_cast<uintptr_t>(cuda_out_leaf_gh_.RawData())) {
      cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
    }
    return true;
  }

  /*! \brief cuda_plan key device_levels: after the device levels' readback: levels_applied of levels_enqueued
   *  enqueued levels applied total_splits splits (the host swapped the index buffers once per enqueued level) */
  void FinishDeviceLevels(const int levels_enqueued, const int levels_applied, const int total_splits) {
    cur_num_leaves_ += total_splits;
    if (((levels_enqueued - levels_applied) & 1) != 0) {
      cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
      cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
    }
    if (levels_applied == 0) {
      leaf_gh_valid_ = false;
    }
    level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: the device levels copied every gap
  }

  /*! \brief ONLY after a validated positive static-final DL completion and FinishDeviceLevels: one final
   *  apply wrote the complete map but deferred index stores. Own the four repair counts AND creation gap width, undo that apply's host
   *  role swap, and retain its descriptors/bits/offsets until Ensure or a full assignment/root replacement. */
  void DeferDeviceLevelPartition(const int splits, const int gaps, const int max_gap_blocks,
                                 const int total_flat_blocks, const int gap_block_dim) {
    CHECK(!level_partition_pending_);
    CHECK_GT(splits, 0);
    CHECK_GE(gaps, 0);
    CHECK_GE(max_gap_blocks, 0);
    CHECK_GT(total_flat_blocks, 0);
    CHECK(gap_block_dim == 256 || gap_block_dim == SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION);
    pending_num_splits_ = splits;
    pending_num_gaps_ = gaps;
    pending_max_gap_blocks_ = max_gap_blocks;
    pending_total_flat_blocks_ = total_flat_blocks;
    pending_gap_block_dim_ = gap_block_dim;  // creation-time cfg unit, never a later process-global plan
    pending_device_level_role_undo_ = true;  // ONLY this validated DL receipt has the extra role undo
    cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
    cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
    leaf_gh_valid_ = false;
    level_partition_pending_ = true;
    level_shared_gaps_valid_ = false;
  }

  CUDAHybridApplyDescriptor* device_level_apply_descs() { return cuda_apply_descs_.RawData(); }
  /*! \brief cuda_plan key device_level_graph: the pointers a captured device level apply bakes in */
  void DeviceLevelGraphKey(std::vector<const void*>* key) const {
    key->push_back(static_cast<const void*>(cuda_data_indices_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_out_data_indices_in_leaf_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_apply_descs_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_raw_quant_gh_));
    key->push_back(static_cast<const void*>(cuda_leaf_gh_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_out_leaf_gh_.RawDataReadOnly()));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(leaf_gh_valid_ ? 1 : 0)));
  }
  /*! \brief cuda_plan key device_level_graph: the host half of a replayed graph's levels (one swap per level).
   *  \p end_gh_valid is false when the final captured level skipped gh scatter (whole-tree device graphs). */
  void SwapIndexBuffers(const int times, const bool end_gh_valid = true) {
    for (int i = 0; i < times; ++i) {
      cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
      cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
    }
    if (times > 0) {
      leaf_gh_valid_ = end_gh_valid && cuda_raw_quant_gh_ != nullptr;
    }
  }
  /*! \brief cuda_plan key index_parity_canonical: the lower-address index buffer as the main array, before the main
   *  array is rewritten (the identity fill or a new bag), so every tree starts with the same graph key pointers */
  void CanonicalizeIndexBuffers() {
    if (FalcataPlan::Get().index_parity_canonical) {
      if (reinterpret_cast<uintptr_t>(cuda_data_indices_.RawData()) >
          reinterpret_cast<uintptr_t>(cuda_out_data_indices_in_leaf_.RawData())) {
        cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
      }
      if (reinterpret_cast<uintptr_t>(cuda_leaf_gh_.RawData()) >
          reinterpret_cast<uintptr_t>(cuda_out_leaf_gh_.RawData())) {
        cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
      }
    }
  }
  /*! \brief threads of the gap copy's blocks, the unit of a gap descriptor's num_blocks */
  static int DeviceLevelGapBlockDim() { return GapCopyBlockDim(); }

  void BeforeTrain();

  void Split(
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
    data_size_t* global_right_leaf_num_data);

  // Split-info readback for the hybrid level-batched growth: one device
  // synchronization + one transfer for all of a level's splits (18 ints per split,
  // slot k for the level's split k). Layout per slot: [0] left leaf,
  // [1] left count, [2] left start, [4] right count, [5] right start, [6] right leaf,
  // ints [8..15] reinterpreted as 4 doubles: left/right sum_hessians, left/right
  // sum_gradients.
  void FinishSplitBatch(const int num_splits, std::vector<int>* out);

  /*! \brief cuda_plan key readback_fused: the next batched level apply (SplitLevelBatched) writes the split info
   *  FinishSplitBatch reads straight into its mapped staging, and FinishSplitBatch then waits with one device
   *  synchronize instead of a copy kernel; needs the mapped staging (readback_kernel) */
  void RequestSplitInfoMirror() { split_info_mirror_requested_ = true; }
  /*! \brief cuda_plan key split_counts_early: like RequestSplitInfoMirror, but the aggregate kernel writes the
   *  staging and FinishSplitBatch waits only for it (an event recorded after the aggregate), leaving the partition
   *  kernel in flight: the caller must order every later reader of the partition's outputs after apply_done_event()
   *  (see ApplyInFlight), and every later writer of what the level's tree record reads after that record */
  void RequestSplitInfoEarly() { split_info_mirror_requested_ = true; split_info_early_requested_ = true; }
  /*! \brief whether the last FinishSplitBatch returned with the batched apply still in flight (split_counts_early):
   *  the next consumer of the partition's outputs on another stream waits on apply_done_event() and clears it */
  bool ApplyInFlight() const { return apply_in_flight_; }
  void ClearApplyInFlight() { apply_in_flight_ = false; }

  /*! \brief Batched apply phase for the hybrid level-batched growth: applies ALL
   *  numerical splits of a level with one launch per kernel family (gen bit
   *  vector, update data-index-to-leaf-index, aggregate block offsets, split
   *  inner, split tree structure, copy indices) and ZERO host synchronization.
   *  Equivalent to n per-split Split calls whose children's structs point at the
   *  main index array: split k writes split-info slot k, read back by the caller
   *  via FinishSplitBatch(n). Requires the level's splits to partition
   *  disjoint index regions (host-known leaf_data_start/num_data from the
   *  previous level's readback). */
  /*! \brief write_leaf_map: the level is known to be the tree's last (children
   *  at max_depth or leaf budget exhausted) -- the split-inner scatter writes
   *  data_index_to_leaf_index inline (the row index is already in registers),
   *  letting the tree-end materialize cover only earlier-finalized leaves */
  /*! \brief map_only (cuda_plan key final_map_only, implies write_leaf_map): the caller guarantees that nothing
   *  reads this level's child index windows (final level of a tree whose tail is known empty, no reader of the
   *  windows after the tree) and that the residual leaves' map pass follows: the map is cleared and the split-inner
   *  writes only the map; the windows are not partitioned (no gap copy, no buffer swap) until EnsureLevelPartitioned;
   *  the main index array keeps every row of the tree, the split leaves' rows in their parents' ranges */
  void SplitLevelBatched(const std::vector<CUDAHybridApplySplitInput>& splits,
                         const bool write_leaf_map = false, const bool map_only = false,
                         const bool skip_gh_scatter = false);

  /*! \brief cuda_plan key final_map_only: complete a map-only level's index partition (no-op if none is pending);
   *  every reader of leaf index windows after a batched level calls it first */
  void EnsureLevelPartitioned();

  /*! \brief Selective grow-then-prune: rewrite the data-index-to-leaf-index
   *  entries of the given collapsed subtree windows to their target leaves.
   *  Enqueued on cuda_streams_[0] (ordered before the next batched apply and,
   *  via the legacy-stream semantics, before subsequent histogram work); the
   *  caller guarantees the device is otherwise idle (post-readback). */
  void CollapseLeafWindows(const std::vector<CUDACollapseWindow>& windows);

  /*! \brief one tree-end pass writing the row -> leaf map from the final
   *  leaf windows; replaces the per-level map scatter of the batched apply */
  void MaterializeHybridLeafMap(const int num_leaves);

  /*! \brief materialize the map for an explicit subset of leaves (the leaves
   *  NOT covered by a write_leaf_map final level) */
  void MaterializeHybridLeafMapSubset(const std::vector<int>& leaves);

  /*! \brief Selective grow-then-prune finalize: upload the final per-leaf data
   *  layout (num_data / data_start / data_end) for the first num_leaves leaves,
   *  so post-training consumers (objective renewal, quantized leaf renewal)
   *  see the final classic numbering. */
  void SetLeafDataLayout(const std::vector<data_size_t>& leaf_num_data,
                         const std::vector<data_size_t>& leaf_data_start,
                         int num_leaves);

  /*! \brief Update device leaf_map and/or leaf windows after Tree::PostPrune().
   *  When remap_leaf_map is true and eager_remap_leaf_map is false (default), folds old_to_new directly
   *  into UpdateTrainScore's AddPredictionToScore kernel via shared memory (zero extra pass over num_data).
   *  When eager_remap_leaf_map is true (linear_tree), rewrites cuda_data_index_to_leaf_index_ in place.
   *  When level_partition_pending_ is true and merge_windows_now is false, defers merging
   *  cuda_leaf_data_{start,num,end}_ until EnsureLevelPartitioned() runs. */
  void RemapPostPrunedLeaves(const std::vector<int>& old_to_new_leaf,
                             int new_num_leaves,
                             bool remap_leaf_map,
                             bool merge_windows_now,
                             bool eager_remap_leaf_map = false);

  void UpdateTrainScore(const Tree* tree, double* cuda_scores);

  /*! \brief cuda_plan key seq_eval_score: update training scores directly by evaluating \p tree
   *  sequentially over the dense 8-bit single-partition row matrix without reading cuda_data_index_to_leaf_index_.
   *  Returns false if \p tree cannot be encoded (caller must fall back to MaterializeHybridLeafMap + UpdateTrainScore). */
  bool UpdateTrainScoreSeqEval(const Tree* tree, const CUDARowData* row_data,
                               const CUDAColumnData* column_data, double* cuda_scores);

  void ReleaseSeqEvalStagingNoThrow() noexcept;
  void QuarantinePinnedSplitInfoNoThrow() noexcept {
    pinned_split_info_ = nullptr;
    pinned_split_info_device_ = nullptr;
    pinned_split_info_size_ = 0;
  }

  /*! \brief The bag's rows back in bag order in the index array (the next bagged tree starts from that order) */
  void RestoreBagOrder();

  void SetUsedDataIndices(const data_size_t* used_indices, const data_size_t num_used_indices);


  void ResetTrainingData(const Dataset* train_data, const int num_total_bin, hist_t* cuda_hist);

  void ResetConfig(const Config* config, hist_t* cuda_hist);

  void ResetByLeafPred(const std::vector<int>& leaf_pred, int num_leaves);

  // the same with row r's leaf at cuda_leaf_pred[r * stride] in device memory
  void ResetByDeviceLeafPred(const int* cuda_leaf_pred, size_t stride, data_size_t num_data, int num_leaves);

  void LaunchGatherLeafPred(const int* cuda_leaf_pred, size_t stride, data_size_t num_data);

  void PrepareLeafMapReplacement();

  // Materialize contiguous per-leaf row index windows (cuda_data_indices_, cuda_leaf_num_data_,
  // cuda_leaf_data_start_, cuda_leaf_data_end_) from cuda_data_index_to_leaf_index_ on GPU,
  // and populate the host leaf_num_data / leaf_data_start vectors (for RenewTreeOutput / oblivious trees).
  // Without keep_row_order the order of a leaf's rows changes from run to run, and so does the last bit of a
  // floating-point sum over them; with it the rows keep the order they have in the data or in the bag.
  void PartitionFromLeafMap(int num_leaves, cudaStream_t stream,
                            std::vector<data_size_t>* host_leaf_num_data,
                            std::vector<data_size_t>* host_leaf_data_start,
                            bool keep_row_order = false);

  /*! \brief Sort `count` device row indices in ascending order in place (used for deterministic ancestor renewal). */
  void SortRowIndicesInPlace(data_size_t* device_indices, data_size_t count, cudaStream_t stream);

  /*! \brief Build temporary per-leaf row windows filtered to active rows (cuda_row_mult[row] != 0),
   *         preserving leaf and row order without mutating this partition. */
  void FilterPartitionByRowMask(int num_leaves, const uint8_t* cuda_row_mult,
                                CUDAVector<data_size_t>* out_indices,
                                CUDAVector<data_size_t>* out_counts,
                                CUDAVector<data_size_t>* out_starts,
                                cudaStream_t stream) const;

  void ReduceLeafGradStat(
    const score_t* gradients, const score_t* hessians,
    CUDATree* tree, double* leaf_grad_stat_buffer, double* leaf_hess_state_buffer,
    bool deterministic) const;

  data_size_t root_num_data() const {
    if (use_bagging_) {
      return num_used_indices_;
    } else {
      return num_data_;
    }
  }

  const data_size_t* cuda_data_indices() const { return cuda_data_indices_.RawData(); }
  data_size_t* mutable_cuda_data_indices() { return cuda_data_indices_.RawData(); }

  const data_size_t* cuda_leaf_num_data() const { return cuda_leaf_num_data_.RawData(); }

  const data_size_t* cuda_leaf_data_start() const { return cuda_leaf_data_start_.RawData(); }

  data_size_t* cuda_leaf_num_data_mut() { return cuda_leaf_num_data_.RawData(); }

  data_size_t* cuda_leaf_data_start_mut() { return cuda_leaf_data_start_.RawData(); }

  data_size_t* cuda_leaf_data_end_mut() { return cuda_leaf_data_end_.RawData(); }

  const int* cuda_split_info_buffer() const { return cuda_split_info_buffer_.RawDataReadOnly(); }

  const int* cuda_data_index_to_leaf_index() const { return cuda_data_index_to_leaf_index_.RawData(); }
  int* mutable_cuda_data_index_to_leaf_index() { return cuda_data_index_to_leaf_index_.RawData(); }

  bool use_bagging() const { return use_bagging_; }

  /*! \brief cuda_plan key leaf_map_no_zero: the tree learner's flow writes every in-bag row's leaf before any reader
   *  of the row -> leaf map (see CUDASingleGPUTreeLearner::LeafMapZeroDead), so the tree start's zero store of the
   *  map (the index fill's second store, the bagged scatter) is dead and skipped */
  void SetLeafMapZeroDead(const bool dead) { leaf_map_zero_dead_ = dead; }

  /*! \brief recorded on the apply stream after the last batched apply kernel of a
   *  level; the speculative single-sync search phase waits on it before reading
   *  the child leaf-splits structs the apply kernels write */
  cudaEvent_t apply_done_event() const { return indices_copy_done_event_; }

  /*! \brief device array of the current level's actual smaller-child sizes
   *  (min(left, right) count of split k), written by the batched aggregate
   *  kernel; consumed by the speculative batched construct kernel to derive its
   *  exact row grouping before the sizes are host-known */
  const data_size_t* level_smaller_leaf_counts() const { return cuda_level_smaller_counts_.RawDataReadOnly(); }

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  /*! \brief cuda_plan key device_levels: static per-feature split metadata of the batched apply descriptors
   *  (everything of SplitLevelBatched's host math that does not depend on the per-tree column view; real
   *  feature/threshold/missing-type fields are filled by the learner) */
  void BuildDeviceLevelFeatureMeta(std::vector<CUDAHybridGraphFeatureMeta>* meta) const;

  /*! \brief cuda_plan key device_levels: per-tree column source of every inner feature (the packed compact view is
   *  per-tree and double-buffered) */
  void BuildDeviceLevelFeatureSource(std::vector<CUDAHybridGraphFeatureSource>* source) const;

  /*! \brief current main / out index buffers (the standalone device level probes in tests/cpp_tests seed them) */
  data_size_t* device_level_main_indices() {
    EnsureLevelPartitioned();  // cuda_plan key final_map_only
    level_shared_gaps_valid_ = false;  // a writer outside the batched level apply
    leaf_gh_valid_ = false;
    return cuda_data_indices_.RawData();
  }
  data_size_t* device_level_out_indices() {
    EnsureLevelPartitioned();  // cuda_plan key final_map_only
    level_shared_gaps_valid_ = false;
    leaf_gh_valid_ = false;
    return cuda_out_data_indices_in_leaf_.RawData();
  }

  /*! \brief cuda_plan key device_levels: stream-ordered async prefetch of the deferred
   *  split-info slab (up to \p max_splits slots) into the pinned staging
   *  buffer, so the learner's single post-tree stream sync covers it;
   *  consume with ReadPrefetchedSplitBatch after synchronizing \p stream */
  void PrefetchSplitBatchAsync(const int max_splits, cudaStream_t stream);

  /*! \brief consume \p num_splits slots of a prefetched slab (host memcpy
   *  only; the caller already synchronized the prefetch stream). Values match
   *  FinishSplitBatch(num_splits) bit-for-bit */
  void ReadPrefetchedSplitBatch(const int num_splits, std::vector<int>* out) const;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

  /*! \brief Undo a classic per-split partition whose left or right child has 0 real rows.
   *  Restores leaf_num_data / leaf_data_start / leaf_data_end, histogram pool slot, leaf map,
   *  and decrements cur_num_leaves_ so the parent leaf remains intact without committing a split. */
  void UndoEmptySplit(int left_leaf_index,
                      int right_leaf_index,
                      data_size_t orig_num_data,
                      data_size_t orig_data_start,
                      bool restore_hist_from_right);

  /*! \brief Reset data partition back to the root leaf for a classic per-split retry
   *  (restoring bag order if bagging is active, and clearing any pending map-only state). */
  void ResetForClassicRetry();

  /*! \brief the stream the batched apply kernels run on */
  cudaStream_t apply_stream() const { return cuda_streams_[0]; }
  /*! \brief cuda_plan key device_levels: run the apply stream's launches on \p stream (the device levels' one
   *  stream) until restored; returns the stream it replaces */
  cudaStream_t ExchangeApplyStream(cudaStream_t stream) {
    cudaStream_t old = cuda_streams_[0];
    cuda_streams_[0] = stream;
    return old;
  }
  /*! \brief cuda_plan key multiclass_concurrent: route all partition launches, memsets, and copies through a
   *  caller-owned non-blocking stream (nullptr restores the owned streams created in Init). */
  void SetExecStream(cudaStream_t stream) {
    if (stream != nullptr) {
      if (owned_cuda_streams_.empty()) {
        owned_cuda_streams_ = cuda_streams_;
      }
      for (size_t i = 0; i < cuda_streams_.size(); ++i) {
        cuda_streams_[i] = stream;
      }
    } else if (!owned_cuda_streams_.empty()) {
      cuda_streams_ = owned_cuda_streams_;
      owned_cuda_streams_.clear();
    }
    exec_stream_ = stream;
  }

 private:
  void CalcBlockDim(const data_size_t num_data_in_leaf);

  /*! \brief uint16 units cuda_block_to_left_offset_ must hold to serve as the
   *  packed-bit hand-off buffer for a level with `total_slots` chunk slots:
   *  one uint32 ballot word per (slot, warp), expressed in uint16 units. */
  /*! \brief worst-case uint16 units for the packed-bit hand-off over ANY level.
   *  The device levels build their descriptors (and scan their block-offset
   *  slots) ON DEVICE, so the host never sees that level's real slot count
   *  before replay -- the buffer has to be big enough up front. A level holds
   *  at most one descriptor per split plus one per terminal gap, and each
   *  contributes ceil(rows / block) + 1 slots; summed, that is bounded by
   *  num_data / block + 2 * num_leaves (+ slack). */
  size_t HybridBitWordUnitsWorstCase() const {
    const data_size_t blocks_over_all_leaves =
      num_data_ / SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
    return HybridBitWordUnits(blocks_over_all_leaves + 2 * num_leaves_ + 2);
  }

  static size_t HybridBitWordUnits(const data_size_t total_slots) {
    // warp size is 32 on every supported target.
    const size_t warps_per_block =
      static_cast<size_t>(SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION) / 32;
    return static_cast<size_t>(total_slots) * warps_per_block * 2;
  }

  /*! \brief launch the batched apply kernels of one level, in dependency order
   *  on cuda_streams_[0] (fused gen-bit-vector+update-leaf-index, aggregate
   *  block offsets, split inner into the out buffer, split tree structure, and
   *  a sparse gap copy carrying terminal leaves' regions into the out buffer);
   *  descriptors (splits first, then gaps) already uploaded. The caller swaps
   *  the out buffer in as the new main index array afterwards. */
  /*! \brief one block per categorical split of the level: zero + build the
   *  split's arena region from best_split_info->cat_threshold, then patch the
   *  (already uploaded) descriptor's default-direction fields from on-device
   *  MFB-membership (the classic flow needs a host D2H for this) */
  void LaunchBuildCatBitsetArenaKernel(const int num_splits, const std::vector<int>& cat_desc_indices,
                                       const std::vector<uint32_t>& cat_mfb_bins);
  /*! \brief gap_flat_blocks > 0: the gap descriptors' 1024-row chunks, numbered by
   *  their flat_block_start from total_flat_blocks on, run in the partition kernel's flat grid instead of the separate
   *  gap copy kernel */
  void LaunchSplitLevelBatchedKernels(const int num_splits, const int max_num_blocks,
                                      const int num_gaps, const int max_gap_blocks,
                                      const int total_flat_blocks,
                                      const int gap_flat_blocks,
                                      const bool write_leaf_map,
                                      const bool map_only,
                                      const CUDADeviceLevelState* dls = nullptr,
                                      const CUDADeviceLevelConfig* dl_cfg = nullptr,
                                      const bool dl_map_only = false, const bool whole_joint_grid_bound = false,
                                      const int joint_leaves = 0, const bool skip_gh_scatter = false);
  /*! \brief the batched level's split-inner (index partition into the out buffer) and gap copy launches */
  void LaunchLevelSplitInnerKernel(const int num_splits, const int total_flat_blocks, const bool write_leaf_map,
                                   const bool map_only);
  void LaunchLevelGapCopyKernel(const int num_splits, const int num_gaps, const int max_gap_blocks,
                               const int saved_block_dim = 0);

  void GenDataToLeftBitVector(
    const data_size_t num_data_in_leaf,
    const int split_feature_index,
    const uint32_t split_threshold,
    const uint32_t* categorical_bitset,
    const int categorical_bitset_len,
    const uint8_t split_default_left,
    const data_size_t leaf_data_start,
    const int left_leaf_index,
    const int right_leaf_index);

  void SplitInner(
    // input best split info
    const data_size_t num_data_in_leaf,
    const CUDASplitInfo* best_split_info,
    const int left_leaf_index,
    const int right_leaf_index,
    // for leaf splits information update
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
    data_size_t* global_right_leaf_num_data);

  // kernel launch functions
  void LaunchFillDataIndicesBeforeTrain();

  void LaunchBeforeTrainLeafInit();

  void LaunchSplitInnerKernel(
    // input best split info
    const data_size_t num_data_in_leaf,
    const CUDASplitInfo* best_split_info,
    const int left_leaf_index,
    const int right_leaf_index,
    // for leaf splits information update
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
    data_size_t* global_right_leaf_num_data);

  void LaunchGenDataToLeftBitVectorKernel(
    const data_size_t num_data_in_leaf,
    const int split_feature_index,
    const uint32_t split_threshold,
    const uint8_t split_default_left,
    const data_size_t leaf_data_start,
    const int left_leaf_index,
    const int right_leaf_index);

  void LaunchGenDataToLeftBitVectorCategoricalKernel(
    const data_size_t num_data_in_leaf,
    const int split_feature_index,
    const uint32_t* bitset,
    const int bitset_len,
    const uint8_t split_default_left,
    const data_size_t leaf_data_start,
    const int left_leaf_index,
    const int right_leaf_index);

#define GenDataToLeftBitVectorKernel_PARAMS \
  const BIN_TYPE column_data, \
  const data_size_t num_data_in_leaf, \
  const data_size_t* data_indices_in_leaf, \
  const uint32_t th, \
  const uint32_t t_zero_bin, \
  const uint32_t max_bin, \
  const uint32_t min_bin, \
  const uint8_t split_default_to_left, \
  const uint8_t split_missing_default_to_left

  template <typename BIN_TYPE>
  void LaunchGenDataToLeftBitVectorKernelInner(
    GenDataToLeftBitVectorKernel_PARAMS,
    const uint8_t split_flags);

#undef GenDataToLeftBitVectorKernel_PARAMS

#define UpdateDataIndexToLeafIndexKernel_PARAMS \
  const BIN_TYPE column_data, \
  const data_size_t num_data_in_leaf, \
  const data_size_t* data_indices_in_leaf, \
  const uint32_t th, \
  const uint32_t t_zero_bin, \
  const uint32_t max_bin_ref, \
  const uint32_t min_bin_ref, \
  const int left_leaf_index, \
  const int right_leaf_index, \
  const int default_leaf_index, \
  const int missing_default_leaf_index

  template <typename BIN_TYPE>
  void LaunchUpdateDataIndexToLeafIndexKernel(
    UpdateDataIndexToLeafIndexKernel_PARAMS,
    const uint8_t split_flags);

#undef UpdateDataIndexToLeafIndexKernel_PARAMS

  void LaunchAddPredictionToScoreKernel(const double* leaf_value, double* cuda_scores);

  /*! \brief vector-leaf train-score update: one leaf-map lookup per row feeds
   *  all leaf_value_dim score planes (non-bagged only) */
  void LaunchAddPredictionToScoreVectorKernel(const double* leaf_values_vec,
    const int leaf_value_dim, double* cuda_scores);

  void LaunchFillDataIndexToLeafIndex();

  void LaunchReduceLeafGradStat(
    const score_t* gradients, const score_t* hessians,
    CUDATree* tree, double* leaf_grad_stat_buffer, double* leaf_hess_state_buffer,
    bool deterministic) const;

  // Host memory

  // dataset information
  /*! \brief number of training data */
  data_size_t num_data_;
  /*! \brief number of features in training data */
  int num_features_;
  /*! \brief number of total bins in training data */
  int num_total_bin_;
  /*! \brief bin data stored by column */
  const CUDAColumnData* cuda_column_data_;
  /*! \brief grid dimension when splitting one leaf */
  int grid_dim_;
  /*! \brief block dimension when splitting one leaf */
  int block_dim_;
  /*! \brief data indices used in this iteration */
  const data_size_t* used_indices_;
  /*! \brief marks whether a feature is a categorical feature */
  std::vector<bool> is_categorical_feature_;
  /*! \brief marks whether a feature is the only feature in its group */
  std::vector<bool> is_single_feature_in_column_;

  // config information
  /*! \brief maximum number of leaves in a tree */
  int num_leaves_;
  /*! \brief number of threads */
  int num_threads_;
  /*! \brief whether to use quantized gradients */
  bool use_quantized_grad_;

  // per iteration information
  /*! \brief whether bagging is used in this iteration */
  bool use_bagging_;
  /*! \brief number of used data indices in this iteration */
  data_size_t num_used_indices_;

  // tree structure information
  /*! \brief current number of leaves in tree */
  int cur_num_leaves_;

  // split algorithm related
  /*! \brief maximum number of blocks to aggregate after finding bit vector by blocks */
  int max_num_split_indices_blocks_;

  // CUDA streams
  /*! \brief cuda streams used for asynchronizing kernel computing and memory copy */
  std::vector<cudaStream_t> cuda_streams_;
  std::vector<cudaStream_t> owned_cuda_streams_;
  cudaStream_t exec_stream_ = nullptr;
  std::vector<data_size_t> layout_leaf_num_data_;
  std::vector<data_size_t> layout_leaf_data_start_;
  std::vector<data_size_t> layout_leaf_data_end_;
  // recorded on cuda_streams_[2] after CopyDataIndicesKernel; consumed at the next
  // Split() so back-to-back splits (hybrid level growth) don't race on the shared
  // cuda_out_data_indices_in_leaf_ scratch while the copy is still in flight
  cudaEvent_t indices_copy_done_event_ = nullptr;
  // host staging for the batched apply descriptors (one entry per split of a level)
  std::vector<CUDAHybridApplyDescriptor> host_apply_descs_;


  // CUDA memory, held by this object

  // tree structure information
  /*! \brief data indices by leaf */
  CUDAVector<data_size_t> cuda_data_indices_;
  /*! \brief start position of each leaf in cuda_data_indices_ */
  CUDAVector<data_size_t> cuda_leaf_data_start_;
  /*! \brief end position of each leaf in cuda_data_indices_ */
  CUDAVector<data_size_t> cuda_leaf_data_end_;
  /*! \brief number of data in each leaf */
  CUDAVector<data_size_t> cuda_leaf_num_data_;
  /*! \brief records the histogram of each leaf */
  CUDAVector<hist_t*> cuda_hist_pool_;
  /*! \brief records the value of each leaf */
  CUDAVector<double> cuda_leaf_output_;

  // split data algorithm related
  CUDAVector<uint16_t> cuda_block_to_left_offset_;
  /*! \brief maps data index to leaf index, for adding scores to training data set */
  CUDAVector<int> cuda_data_index_to_leaf_index_;
  /*! \brief staging for MaterializeHybridLeafMapSubset's leaf list */
  CUDAVector<int> cuda_materialize_leaf_list_;
  /*! \brief cuda_plan key seq_eval_score: 4-slot pinned host staging ring + device node buffer */
  static constexpr int kSeqEvalStagingSlots = 4;
  CUDASeqEvalNode* seq_eval_host_slots_[kSeqEvalStagingSlots] = {nullptr, nullptr, nullptr, nullptr};
  size_t seq_eval_host_caps_[kSeqEvalStagingSlots] = {0, 0, 0, 0};
  cudaEvent_t seq_eval_events_[kSeqEvalStagingSlots] = {nullptr, nullptr, nullptr, nullptr};
  bool seq_eval_event_pending_[kSeqEvalStagingSlots] = {false, false, false, false};
  int seq_eval_next_slot_ = 0;
  CUDAVector<CUDASeqEvalNode> cuda_seq_eval_nodes_;
  /*! \brief prefix sum of number of data going to left in all blocks */
  CUDAVector<data_size_t> cuda_block_data_to_left_offset_;
  /*! \brief prefix sum of number of data going to right in all blocks */
  CUDAVector<data_size_t> cuda_block_data_to_right_offset_;
  /*! \brief buffer for splitting data indices, will be copied back to cuda_data_indices_ after split */
  CUDAVector<data_size_t> cuda_out_data_indices_in_leaf_;
  /*! \brief PartitionFromLeafMap with keep_row_order: the leaf of each row, twice, and the sort's scratch */
  CUDAVector<uint16_t> cuda_leaf_sort_keys_;
  CUDAVector<char> cuda_leaf_sort_scratch_;
  /*! \brief cuda_plan key partition_pack_gh: parallel ping-pong partition-ordered quantized (grad, hess) buffers
   *  (lazily allocated only when quantized partition_pack_gh is active), swapped in lockstep with cuda_data_indices_ */
  CUDAVector<int32_t> cuda_leaf_gh_;
  CUDAVector<int32_t> cuda_out_leaf_gh_;
  const int32_t* cuda_raw_quant_gh_ = nullptr;
  bool leaf_gh_valid_ = false;
  /*! \brief cuda_plan key gap_copy_once: the last batched level's gap ranges (start, num), sorted, which both index
   *  buffers hold identically; valid only while nothing else has written either buffer since that level */
  std::vector<std::pair<data_size_t, data_size_t>> level_shared_gaps_;
  bool level_shared_gaps_valid_ = false;
  /*! \brief cuda_plan key final_map_only: the last batched level ran map-only; its partition (split-inner, gap
   *  copy, swap) is run by EnsureLevelPartitioned if a reader of its windows turns up before they are rewritten */
  bool level_partition_pending_ = false;
  /*! \brief Only a validated deferred DL final level needs an extra role correction when discarded. */
  bool pending_device_level_role_undo_ = false;
  /*! \brief cuda_plan key leaf_map_no_zero: see SetLeafMapZeroDead */
  bool leaf_map_zero_dead_ = false;
  int pending_num_splits_ = 0;
  int pending_num_gaps_ = 0;
  int pending_max_gap_blocks_ = 0;
  int pending_total_flat_blocks_ = 0;
  int pending_gap_block_dim_ = 0;  // >0 for DL receipts; 0 preserves the existing host/default launch route
  /*! \brief threads per block of the host-launched gap copy (cuda_plan key leaf_map_small_blocks) */
  static int GapCopyBlockDim() {
    return FalcataPlan::Get().leaf_map_small_blocks ? 256 : SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
  }
  /*! \brief device copy of one level's batched apply descriptors */
  CUDAVector<CUDAHybridApplyDescriptor> cuda_apply_descs_;
  /*! \brief feature-grouped schedule for HybridGenBitVectorFlatRowsKernel (up to kGenBitOrderMaxSplits splits) */
  int l2_cache_bytes_ = 0;
  CUDAVector<int> cuda_genbit_order_;
  CUDAVector<int> cuda_genbit_flat_prefix_;
  /*! \brief per-level INNER-bitset arena for batched categorical applies:
   *  regions sized by host bin-range caps, content built on-device from the
   *  finder's cat thresholds (no per-split D2H syncs, unlike the classic
   *  per-split flow) */
  CUDAVector<uint32_t> cuda_cat_bitset_arena_;
  CUDAVector<int> cuda_cat_desc_indices_;
  CUDAVector<uint32_t> cuda_cat_mfb_bins_;
  /*! \brief selective grow-then-prune: device copy of one level's collapsed
   *  subtree windows and host staging (see CollapseLeafWindows) */
  CUDAVector<CUDACollapseWindow> cuda_collapse_windows_;
  std::vector<CUDACollapseWindow> host_collapse_windows_;

  /*! \brief post-pruning leaf map remap & leaf window merge scratch (lazily allocated only when post_prune_gamma > 0) */
  CUDAVector<int> cuda_post_prune_map_;
  CUDAVector<data_size_t> cuda_post_prune_new_start_;
  CUDAVector<data_size_t> cuda_post_prune_new_count_;
  int* pinned_post_prune_map_ = nullptr;
  size_t pinned_post_prune_map_cap_ = 0;
  bool post_prune_leaf_map_active_ = false;
  int post_prune_orig_num_leaves_ = 0;
  std::vector<int> pending_post_prune_map_;
  int pending_post_prune_new_leaves_ = 0;

  void UploadPostPruneMapAsync(const std::vector<int>& old_to_new_leaf);
  void LaunchMergePostPrunedLeafWindows(const std::vector<int>& old_to_new_leaf, int new_num_leaves);

  // split tree structure algorithm related
  /*! \brief buffer to store split information, prepared to be copied to cpu */
  CUDAVector<int> cuda_split_info_buffer_;
  /*! \brief pinned staging buffer of FinishSplitBatch /
   *  PrefetchSplitBatchAsync */
  int* pinned_split_info_ = nullptr;
  size_t pinned_split_info_size_ = 0;
  /*! \brief device alias of pinned_split_info_ (mapped allocation; nullptr where the device cannot map it),
   *  written by FinishSplitBatch's copy kernel (cuda_plan key readback_kernel) */
  int* pinned_split_info_device_ = nullptr;
  /*! \brief cuda_plan key readback_fused: the next batched level apply writes its split info into the mapped staging
   *  too (set by RequestSplitInfoMirror, consumed by that launch), and whether the last one did (FinishSplitBatch) */
  bool split_info_mirror_requested_ = false;
  bool split_info_mirror_written_ = false;
  /*! \brief cuda_plan key split_counts_early: requested for the next batched apply / written by the last one's
   *  aggregate kernel (then FinishSplitBatch waits on aggregate_done_event_ only) */
  bool split_info_early_requested_ = false;
  bool split_info_early_written_ = false;
  bool apply_in_flight_ = false;
  /*! \brief recorded on the apply stream after the batched aggregate kernel (split_counts_early) */
  cudaEvent_t aggregate_done_event_ = nullptr;
  /*! \brief grow the pinned split-info staging buffer to >= num_ints ints */
  void EnsurePinnedSplitInfoCapacity(const size_t num_ints);
  /*! \brief per-split smaller-child size of the current level's batched apply
   *  (see level_smaller_leaf_counts()) */
  CUDAVector<data_size_t> cuda_level_smaller_counts_;

  /*! \brief per-leaf partial gradient and hessian sums for deterministic leaf renewal (lazily sized) */
  mutable CUDAVector<double> cuda_renew_leaf_partials_;

  // dataset information
  /*! \brief number of data in training set, for initialization of cuda_leaf_num_data_ and cuda_leaf_data_end_ */
  CUDAVector<data_size_t> cuda_num_data_;


  // CUDA memory, held by other object

  // dataset information
  /*! \brief beginning of histograms, for initialization of cuda_hist_pool_ */
  hist_t* cuda_hist_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_DATA_PARTITION_HPP_
